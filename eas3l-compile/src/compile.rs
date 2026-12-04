//! The register-tape compile.
//!
//! This is THE single canonical tape compiler (the dependency points
//! gpu→scene; `scene` must NOT depend on `renderer` —
//! clean-separation import rule 1: a `cargo tree` edge to wgpu is a build
//! failure). Every consumer — the live render delta path
//! (`resident_delta.rs`) and convert/bake (`lib.rs::build_chain`) —
//! compiles through this file.
//!
//! Emission is Sethi-Ullman scheduled SSA over an explicit register file
//! (`RegFile`): value-producing ops write `dst`, combines read
//! `src_a`/`src_b`, and the live peak is bounded by the boolean tree's
//! Strahler number — see `MAX_EVAL_REGISTERS` below. Parity with the
//! original v3 Python compiler (`engine/modifier_tree.py`, since removed) is
//! pinned by the FIXTURE test `tests/compile_parity.rs` (fixtures frozen
//! @ 2507ffd) — NOT by a dev-dependency on renderer (which would pull
//! wgpu into the test build graph and is fragile to cross-compile).

use std::collections::{HashMap, HashSet};

mod field_array;
pub(crate) use field_array::ENCODED_SMOOTH_FLOOR;
mod prefix;
mod profile;
use prefix::{PrefixArena, PrefixKey};

use eas3l_schema::booleans::BooleanOp;

use crate::ir::{ScopeEntry, ScopeKind};
use crate::layout::{InstructionEntry, PrimMirrorEntry};

/// Derive the canonical `ScopeEntry` (the bbox/render scope-table form) from the
/// modifier that allocated a mirror/array/deform slot. This is
/// what let `build_chain` STOP trusting the Python-marshalled `raw.scopes` and
/// own the scope table in Rust (which is what made the v3 Python compiler
/// deletable). The scope GEOMETRY rides on the `slot_entry` the bpy glue still
/// reads; `array_smooth` is the array modifier's `blend` (the marshal packs
/// array_smooth into the modifier's blend — scene_delta `_raw_modifier_from_dict`
/// ← chain_build's `"blend": array_entry["array_smooth"]`). Circle arrays carry a
/// non-zero `slot_entry.blend_radius` (the circle radius); linear arrays leave it
/// 0 — that's the linear-vs-circle discriminant (matches the Python
/// `_scope_kind_of_entry` `is_circle_array`). Mirror/deform leave `array_smooth=0`.
fn scope_from_modifier(modifier_type: i32, blend: f32, e: &PrimMirrorEntry) -> ScopeEntry {
    let kind = if modifier_type == MOD_MIRROR {
        ScopeKind::Mirror
    } else if modifier_type == MOD_ARRAY {
        if e.blend_radius > 0.0 {
            ScopeKind::CircleArray
        } else {
            ScopeKind::Array
        }
    } else if modifier_type == MOD_TAPER {
        ScopeKind::Taper
    } else if modifier_type == MOD_TWIST {
        ScopeKind::Twist
    } else if modifier_type == MOD_BISECT {
        ScopeKind::Bisect
    } else if modifier_type == MOD_INFILL {
        ScopeKind::Infill
    } else if modifier_type == MOD_REVOLVE {
        ScopeKind::Revolve
    } else if modifier_type == MOD_SWEEP && (e.flip_flags & 4) != 0 {
        // Path-sweep slots start as nodes. `allocate_slot` relabels the
        // modifier's one HOME slot so bounds can delimit each home+fence
        // group without guessing from the overloaded wire flags.
        ScopeKind::PathSweep
    } else if modifier_type == MOD_EXTRUDE || modifier_type == MOD_SWEEP {
        ScopeKind::Elongate
    } else if modifier_type == MOD_LATTICE {
        // Head AND payload entries both carry this kind; bounds only ever
        // walks the head (payload entries hold cage-local point data).
        ScopeKind::Lattice
    } else {
        debug_assert_eq!(
            modifier_type, MOD_BEND,
            "scope_from_modifier: unmapped slot-carrying modifier kind — \
             add an explicit branch before the Bend fallback",
        );
        ScopeKind::Bend
    };
    let array_smooth = if modifier_type == MOD_ARRAY {
        blend
    } else if modifier_type == MOD_EXTRUDE
        || modifier_type == MOD_SWEEP
        || modifier_type == MOD_LATTICE
        || modifier_type == MOD_BEND
        || modifier_type == MOD_TAPER
    {
        // Overload: the elongate taper — or the lattice head's max control
        // displacement, or a limited bend's lower limit — rides spare
        // `origin[3]` into the otherwise-unused deform `array_smooth` so the
        // bbox expansion and the CPU VM see it without a ScopeEntry wire
        // change. (Zero for an unlimited bend, as before.)
        e.origin[3]
    } else {
        0.0
    };
    ScopeEntry {
        kind,
        origin: [
            f64::from(e.origin[0]),
            f64::from(e.origin[1]),
            f64::from(e.origin[2]),
        ],
        axis_x: [
            f64::from(e.axis_x[0]),
            f64::from(e.axis_x[1]),
            f64::from(e.axis_x[2]),
        ],
        axis_y: [
            f64::from(e.axis_y[0]),
            f64::from(e.axis_y[1]),
            f64::from(e.axis_y[2]),
        ],
        axis_z: [
            f64::from(e.axis_z[0]),
            f64::from(e.axis_z[1]),
            f64::from(e.axis_z[2]),
        ],
        flags: e.flags,
        flip_flags: e.flip_flags,
        blend_radius: e.blend_radius,
        array_smooth,
        pad5: e._pad5,
    }
}

/// A SWEEP modifier with a resolved chain target AND a packed target-side
/// elongate (fence_entries[0]) compiles as a surface-to-surface LOFT fold;
/// anything less keeps the legacy stretch-toward-a-point scope behaviour.
fn sweep_is_loft(m: &RawModifier) -> bool {
    m.modifier_type == MOD_SWEEP
        && m.target_idx >= 0
        && m.slot_entry.is_some()
        && m.fence_entries.len() == 1
}

/// A SWEEP with a packed home frame and a polyline of >= 2 path nodes in
/// `fence_entries` is the CAD path sweep — a scope with `OP_CURVE_SWEEP`
/// (the modern form; the loft and legacy-stretch forms above are retired
/// from Python but stay compilable for wire stability).
fn sweep_is_path(m: &RawModifier) -> bool {
    m.modifier_type == MOD_SWEEP && m.slot_entry.is_some() && m.fence_entries.len() >= 2
}

/// A LATTICE with a packed cage head whose resolution (`flags` =
/// u|v<<8|w<<16) matches the control-point payload in `fence_entries`
/// (4 displacement vectors per entry, last entry zero-padded) compiles
/// as a scope with `OP_LATTICE`. Anything less — no/dead lattice object,
/// mismatched payload — emits NOTHING (the modifier is inert, never a
/// half-emitted scope: the is-scope predicates and `emit_scope_op` all
/// key on this same test so push/pop pairing can't skew).
fn lattice_is_valid(m: &RawModifier) -> bool {
    if m.modifier_type != MOD_LATTICE {
        return false;
    }
    let Some(e) = &m.slot_entry else {
        return false;
    };
    let f = e.flags as u32;
    let n = ((f & 0xff) * ((f >> 8) & 0xff) * ((f >> 16) & 0xff)) as usize;
    n > 0 && m.fence_entries.len() == n.div_ceil(4)
}

/// A CARVE fold — a Boolean modifier authored by the Carve UI rather than the
/// Boolean UI. TWO independent stamps mark one on the wire and EITHER alone is
/// enough:
///   * `material_blend < 0` — written by the native preparation
///     (`eas3l_kernel::modeling::preparation`) for EVERY carve, offset 0 included. The
///     Boolean UI's Material Blend is RNA-clamped `min = 0.0`
///     (properties/boolean_props/items.py), so a negative value can only mean
///     carve — that clamp is what makes this marker exclusive, and it is now
///     load-bearing for GEOMETRY, not just colour.
///   * `emboss_radius != 0` — the carve offset, which is also what routes
///     `emit_binary_after` to `OP_CARVE`. The preparation never writes this key
///     on a plain boolean, and `RawModifier::default()` leaves it 0.0.
///
/// Taking the OR is belt-and-braces on a HAND-BUILT tape. It is NOT the
/// vm_parity fixtures that need it: every carve tape there already stamps
/// BOTH marks (`emboss_radius` + `material_blend: -1.0` —
/// chis3l-renderer/tests/vm_parity.rs:666-667, 720-721, 788-789, 861-862),
/// and that file's own `tape_has_carve` helper (vm_parity.rs:3948-3950)
/// mirrors this same OR, so a strict `material_blend < 0` form would
/// classify all four identically. What the OR actually covers is a fixture
/// that stamps ONLY the offset and leaves `RawModifier::default()`'s
/// `material_blend` at 0.0 — `carve_chain` in
/// chis3l-renderer/src/brick_volume/fingerprint.rs:838-847 is one — where
/// the solid-hull rule and the opcode choice would otherwise disagree.
///
/// The OFFSET is deliberately NOT the discriminator: a carve at offset 0 is
/// still a carve, and it is exactly where the leftover-peg artefact is
/// LARGEST (measured leftover volume 0.180 at offset 0 vs 0.000 at 0.5).
fn is_carve(m: &RawModifier) -> bool {
    m.modifier_type == MOD_BOOLEAN && (m.material_blend < 0.0 || m.emboss_radius != 0.0)
}

/// Whether a FOLD can leave an ENCLOSED pocket of the accumulator's own
/// material behind when the folded object is used as a CARVE target — the
/// SOLID-HULL skip predicate used by the prefix planner and emitter.
///
/// The rule is the ARTEFACT, not "removes material". A carve removes
/// `{ d_target < offset }`, so for each fold shape:
///   * SUBTRACT / SMOOTH_SUBTRACT — `max(a, -b)` gives
///     `dilate(A) MINUS erode(B)`: the eroded cutter core survives as an
///     island of the CARVING object's material floating inside the pocket.
///     THAT is the reported bug. SKIPPED.
///   * SOLIDIFY — `op_solidify(d, t) = d.max(-(d + t))` (eas3l-sdf/src/
///     booleans.rs:385-387) with `thickness` RNA-clamped `min = 0.001`
///     (properties/boolean_props/items.py): it only ever hollows INWARD, so a
///     shell leaves a solid CORE peg. Same artefact one scale down. SKIPPED.
///   * INTERSECT / SMOOTH_INTERSECT — `max(a, b)` gives
///     `dilate(A) INTERSECT dilate(B)`: ONE connected region, no island.
///     Nothing to fix, and dropping it would carve with the UN-intersected
///     parent volume (a lens authored as Box(4 m) INTERSECT Sphere(0.3) would
///     carve the 4 m box). KEPT.
///   * BISECT / POLYLINE_BISECT — a half-space trim: same shape as intersect,
///     no island. Dropping it would turn every arc authored as a clipped
///     REVOLVE or CIRCLE array (neither has an angle limit) into a full 360°
///     ring. KEPT — which also means no scope slot is ever elided by the skip
///     itself.
///   * EMBOSS at any blend sign — the engrave arm depth-limits its tool by
///     `-(d_base + |strength|)` (`op_emboss`, eas3l-sdf/src/
///     booleans.rs:445-466, reached from the VM's DISTANCE arm at
///     eas3l-sdf/src/evaluator/vm.rs:645-658; the SHADE-only colour walk
///     mirrors the same expression at vm.rs:689-700), anchoring the cut to
///     the target's own surface, so it can never enclose a void. KEPT.
///   * UNION / SMOOTH_UNION, an UNRECOGNISED op code (with a live blend
///     `emit_binary_after` emits `OP_BOOLEAN` verbatim and the VM dispatcher's
///     catch-all is `_ => d1`, i.e. IDENTITY — eas3l-sdf/src/booleans.rs:374),
///     and the SWEEP loft (a self-contained value hard-UNIONed on) all add or
///     do nothing. KEPT.
///
/// Scope/deform kinds never reach here — `scope_positions` splits them out
/// before the fold loop — and a deform MOVES material rather than hollowing,
/// so they are all kept and the push/pop structure is untouched.
fn fold_hollows(m: &RawModifier) -> bool {
    match m.modifier_type {
        MOD_BOOLEAN => matches!(m.operation, BOOL_OP_SUBTRACT | BOOL_OP_SMOOTH_SUBTRACT),
        MOD_SOLIDIFY | MOD_INFILL => true,
        _ => false,
    }
}

// Opcodes (i32 mirrors of the schema u32 — `op_type` is i32 in std140).
pub const OP_EVAL_PRIM: i32 = eas3l_schema::opcodes::OP_EVAL_PRIM as i32;
pub const OP_MIRROR: i32 = eas3l_schema::opcodes::OP_MIRROR as i32;
pub const OP_BOOLEAN: i32 = eas3l_schema::opcodes::OP_BOOLEAN as i32;
pub const OP_SOLIDIFY: i32 = eas3l_schema::opcodes::OP_SOLIDIFY as i32;
pub const OP_PUSH_POINT: i32 = eas3l_schema::opcodes::OP_PUSH_POINT as i32;
pub const OP_POP_POINT: i32 = eas3l_schema::opcodes::OP_POP_POINT as i32;
pub const OP_ARRAY: i32 = eas3l_schema::opcodes::OP_ARRAY as i32;
pub const OP_EMBOSS: i32 = eas3l_schema::opcodes::OP_EMBOSS as i32;
pub const OP_HARD_BOOLEAN: i32 = eas3l_schema::opcodes::OP_HARD_BOOLEAN as i32;
pub const OP_BOOL_SCOPE: i32 = eas3l_schema::opcodes::OP_BOOL_SCOPE as i32;
pub const OP_TWIST: i32 = eas3l_schema::opcodes::OP_TWIST as i32;
pub const OP_TAPER: i32 = eas3l_schema::opcodes::OP_TAPER as i32;
pub const OP_BEND: i32 = eas3l_schema::opcodes::OP_BEND as i32;
pub const OP_BISECT: i32 = eas3l_schema::opcodes::OP_BISECT as i32;
pub const OP_POLYLINE_BISECT: i32 = eas3l_schema::opcodes::OP_POLYLINE_BISECT as i32;
pub const OP_REVOLVE: i32 = eas3l_schema::opcodes::OP_REVOLVE as i32;
pub const OP_ELONGATE: i32 = eas3l_schema::opcodes::OP_ELONGATE as i32;
pub const OP_LOFT: i32 = eas3l_schema::opcodes::OP_LOFT as i32;
pub const OP_LOFT_COLLAPSE: i32 = eas3l_schema::opcodes::OP_LOFT_COLLAPSE as i32;
pub const OP_CURVE_SWEEP: i32 = eas3l_schema::opcodes::OP_CURVE_SWEEP as i32;
pub const OP_SWEEP_CAP: i32 = eas3l_schema::opcodes::OP_SWEEP_CAP as i32;
pub const OP_CARVE: i32 = eas3l_schema::opcodes::OP_CARVE as i32;
pub const OP_LATTICE: i32 = eas3l_schema::opcodes::OP_LATTICE as i32;
pub const OP_INFILL: i32 = eas3l_schema::opcodes::OP_INFILL as i32;

const MOD_BOOLEAN: i32 = eas3l_schema::modifiers::MOD_BOOLEAN as i32;
const MOD_MIRROR: i32 = eas3l_schema::modifiers::MOD_MIRROR as i32;
const MOD_SOLIDIFY: i32 = eas3l_schema::modifiers::MOD_SOLIDIFY as i32;
const MOD_ARRAY: i32 = eas3l_schema::modifiers::MOD_ARRAY as i32;
const MOD_FIELD_ARRAY: i32 = eas3l_schema::modifiers::MOD_FIELD_ARRAY as i32;
const MOD_EMBOSS: i32 = eas3l_schema::modifiers::MOD_EMBOSS as i32;
const MOD_TWIST: i32 = eas3l_schema::modifiers::MOD_TWIST as i32;
const MOD_TAPER: i32 = eas3l_schema::modifiers::MOD_TAPER as i32;
const MOD_BEND: i32 = eas3l_schema::modifiers::MOD_BEND as i32;
const MOD_BISECT: i32 = eas3l_schema::modifiers::MOD_BISECT as i32;
const MOD_REVOLVE: i32 = eas3l_schema::modifiers::MOD_REVOLVE as i32;
const MOD_EXTRUDE: i32 = eas3l_schema::modifiers::MOD_EXTRUDE as i32;
const MOD_SWEEP: i32 = eas3l_schema::modifiers::MOD_SWEEP as i32;
const MOD_LATTICE: i32 = eas3l_schema::modifiers::MOD_LATTICE as i32;
const MOD_INFILL: i32 = eas3l_schema::modifiers::MOD_INFILL as i32;

const BOOL_OP_SUBTRACT: i32 = eas3l_schema::booleans::BOOL_OP_SUBTRACT as i32;
const BOOL_OP_SMOOTH_UNION: i32 = eas3l_schema::booleans::BOOL_OP_SMOOTH_UNION as i32;
const BOOL_OP_SMOOTH_SUBTRACT: i32 = eas3l_schema::booleans::BOOL_OP_SMOOTH_SUBTRACT as i32;

pub use eas3l_schema::limits::MAX_INSTRUCTIONS;

pub use eas3l_model::modifier::{ModifierRange, RawModifier};

/// Maximum live SDF registers. Mirrors the VM
/// register-file size; the Sethi-Ullman scheduler keeps the live peak at the
/// boolean tree's Strahler number (≤9 for 256 prims) for each object's FIRST
/// fold, but a later fold emits its target subtree while the accumulator stays
/// live, so deeply nested non-first boolean targets CAN reach it (SR-4, see
/// `RegFile::overflow`). [`RegFile::alloc`] then raises the tape's
/// truncation flag instead of panicking, and the boundaries refuse the
/// truncated tape loudly — a loud failure beats silent GPU corruption.
pub use eas3l_schema::limits::MAX_EVAL_REGISTERS;

/// Point-stack depth both VMs size their point file at. The compiler tracks
/// the depth its scope/bracket pushes will reach and refuses (a loud panic in
/// `note_point_push`; register exhaustion took the truncation flag instead) to
/// emit a tape that would exceed it — beyond this depth the CPU VM saturates
/// (no-op push) while the GPU VM clobbers its top slot, a silent divergence.
pub use eas3l_schema::limits::MAX_POINT_STACK;

/// SDF register free-list allocator. `alloc()` hands out the
/// lowest free slot; `free()` returns it. The Sethi-Ullman emission order
/// (heavier subtree first, free on last-use) bounds the live peak to the
/// Strahler number — so the resulting slot for a *postfix* emission equals the
/// position the old implicit SDF stack would have held the value at, which is
/// what keeps the register VM byte-identical to the retired stack VM for any
/// non-reordered tape and correct (via explicit `src_a`/`src_b`) for reordered
/// ones.
struct RegFile {
    /// Sorted-ascending free slots below `high`.
    free: Vec<i32>,
    /// Next never-yet-used slot.
    high: i32,
    /// Highest slot index ever live + 1 (the file size this tape needs).
    peak: i32,
    /// The tape asked for more than `MAX_EVAL_REGISTERS` live registers.
    ///
    /// SR-4: this used to be a hard `assert!` whose message said it "should be
    /// impossible for a legal chain", on the strength of the Sethi-Ullman
    /// bound. That bound does not hold — the reordering is applied only to the
    /// FIRST fold of each object (`acc == None`); every later fold calls
    /// the binary continuation, which emits the target while the accumulator
    /// stays live, so a heavy target in a non-first boolean costs one live
    /// register per nesting level instead of the Strahler number. Roughly
    /// sixteen levels of nested non-first boolean targets reach it, which is a
    /// legal chain, and the panic crossed the FFI as a pyo3 `PanicException`.
    ///
    /// Register exhaustion means exactly what `Compiler::truncated` already
    /// means — "this tape computes a DIFFERENT field than the scene describes,
    /// so fail loud instead of rendering it" — so it is routed there rather
    /// than given a second failure mode of its own.
    overflow: bool,
}

impl RegFile {
    fn new() -> Self {
        Self {
            free: Vec::new(),
            high: 0,
            peak: 0,
            overflow: false,
        }
    }

    fn alloc(&mut self) -> i32 {
        let r = if let Some(min_pos) = self
            .free
            .iter()
            .enumerate()
            .min_by_key(|(_, &v)| v)
            .map(|(i, _)| i)
        {
            self.free.swap_remove(min_pos)
        } else {
            let r = self.high;
            self.high += 1;
            r
        };
        if (r as usize) >= MAX_EVAL_REGISTERS {
            // SR-4 — reachable by a legal chain, so it must not panic. Mark
            // the tape unusable and hand back an in-range slot: `at_limit`
            // stops emission on the next check, and `truncated` makes the
            // caller refuse the tape (the PyO3 boundary raises
            // `ArmesherError`). The returned index is deliberately valid so
            // the partially-emitted tape stays inside both VMs' register
            // files — nothing renders it, but nothing reads out of bounds
            // either while the compile unwinds.
            self.overflow = true;
            self.high = MAX_EVAL_REGISTERS as i32;
            return MAX_EVAL_REGISTERS as i32 - 1;
        }
        let live = r + 1;
        if live > self.peak {
            self.peak = live;
        }
        r
    }

    fn free(&mut self, r: i32) {
        if r >= 0 {
            self.free.push(r);
        }
    }
}

struct Compiler<'a> {
    has_taper: bool,
    num_prims: i32,
    modifiers: &'a mut [RawModifier],
    ranges: &'a [ModifierRange],
    instructions: Vec<InstructionEntry>,
    mirrors: Vec<PrimMirrorEntry>,
    /// Canonical scope-table entries, parallel to `mirrors` (same slot index).
    /// Carries the kind + array_smooth the GPU `PrimMirrorEntry` drops, so
    /// `build_chain` can derive the render/bbox scope table without Python.
    scopes: Vec<ScopeEntry>,
    slot_map: HashMap<usize, i32>,
    /// LOFT target-side slot memo — separate from `slot_map` (which the
    /// A-side `allocate_slot` uses for the SAME modifier index).
    sweep_b_slots: HashMap<usize, i32>,
    visiting: HashSet<PrefixKey>,
    prefixes: PrefixArena,
    /// SDF register allocator.
    regs: RegFile,
    /// The tape hit `MAX_INSTRUCTIONS` and emission stopped: either a fold's
    /// worst-case reservation could not fit (the tape still ends on a completed
    /// combine — see `reserve_fold`) or `push_instr` dropped an instruction. A
    /// truncated tape computes a DIFFERENT field than the scene describes, so
    /// callers must fail loud (the PyO3 boundary raises `ArmesherError`)
    /// instead of rendering it.
    truncated: bool,
    /// Compile-time point-stack depth (slot 0 = the original point, so the
    /// starting depth is 1). Pushed by real scope ops + the `OP_BOOL_SCOPE`
    /// bracket, popped by `OP_POP_POINT` — the exact depth both VMs will see.
    /// `note_point_push` asserts it stays within `MAX_POINT_STACK`, making the
    /// silent CPU-no-op vs GPU-clobber divergence at depth > 16 unreachable.
    pt_depth: usize,
    /// Peak `pt_depth` over the whole emission (≥ 1 — slot 0 always exists).
    /// With `RegFile::peak` this is the tape's exact VM scratch demand — the
    /// C3 register ladder sizes the per-thread WGSL files from these.
    pt_peak: usize,
    /// Emit the object currently being walked — and EVERYTHING below it — as
    /// its SOLID HULL: the folds `fold_hollows` names are dropped.
    ///
    /// The work driver restores this from each continuation's PrefixKey before
    /// invoking a leaf/slot helper. It belongs to an evaluation edge rather
    /// than the source: a chain may evaluate one source under a Carve hull and
    /// again normally under a union. A completed child cannot leak hull mode
    /// into its parent or sibling continuation.
    solid_hull: bool,
    field_mode: bool,
    /// Capacity failures mark the tape truncated rather than panicking. Always
    /// true for a field tape, and for a fold candidate (`array_route`), whose
    /// failure only means the chain keeps its complete-field tape.
    checked: bool,
    field_slots: HashMap<(usize, usize), i32>,
    profile_plans: crate::profile::CheckedProfileInputs<'a>,
    profile_combine_bindings: Vec<crate::profile::ProfileCombineBinding>,
    profile_error: Option<crate::profile::ProfileError>,
    empty_prefixes: HashMap<PrefixKey, bool>,
    /// Original source edges survive legacy slot allocators rewriting targets.
    source_targets: Vec<i32>,
    profile_values: Vec<i32>,
}

impl<'a> Compiler<'a> {
    #[cfg(test)]
    fn new(num_prims: i32, modifiers: &'a mut [RawModifier], ranges: &'a [ModifierRange]) -> Self {
        Self::with_profiles(num_prims, modifiers, ranges, &[])
    }

    fn with_profiles(
        num_prims: i32,
        modifiers: &'a mut [RawModifier],
        ranges: &'a [ModifierRange],
        profiles: crate::profile::CheckedProfileInputs<'a>,
    ) -> Self {
        let field_mode =
            !profiles.is_empty() || modifiers.iter().any(|m| m.modifier_type == MOD_FIELD_ARRAY);
        let source_targets = if field_mode {
            modifiers.iter().map(|m| m.target_idx).collect()
        } else {
            vec![]
        };
        Self {
            num_prims,
            has_taper: false,
            modifiers,
            ranges,
            instructions: Vec::with_capacity(64),
            mirrors: Vec::new(),
            scopes: Vec::new(),
            slot_map: HashMap::new(),
            sweep_b_slots: HashMap::new(),
            visiting: HashSet::new(),
            prefixes: PrefixArena::default(),
            regs: RegFile::new(),
            truncated: false,
            pt_depth: 1,
            pt_peak: 1,
            solid_hull: false,
            field_mode,
            checked: field_mode,
            field_slots: HashMap::new(),
            profile_plans: profiles,
            profile_combine_bindings: vec![],
            profile_error: None,
            empty_prefixes: HashMap::new(),
            source_targets,
            profile_values: vec![],
        }
    }

    /// Canonical `modifier_ranges` emits one entry per source, including empty
    /// sources whose start equals the current cursor. In new mode every raw
    /// operation must be covered exactly once by that source's contiguous run.
    fn field_ranges_valid(&self) -> bool {
        if self.ranges.len() != self.num_prims as usize {
            return false;
        }
        let mut cursor = 0usize;
        for (source, &(start, count)) in self.ranges.iter().enumerate() {
            if start != cursor {
                return false;
            }
            let Some(end) = start
                .checked_add(count)
                .filter(|&end| end <= self.modifiers.len())
            else {
                return false;
            };
            if self.modifiers[start..end]
                .iter()
                .any(|m| m.source_idx != source as i32)
            {
                return false;
            }
            cursor = end;
        }
        cursor == self.modifiers.len()
    }

    /// Emission must stop: the tape is full, or a reservation already marked
    /// it truncated (so emitting any LATER, smaller fold would silently skip a
    /// middle fold — a different boolean tree than the scene describes).
    #[inline]
    fn at_limit(&self) -> bool {
        self.truncated || self.regs.overflow || self.instructions.len() >= MAX_INSTRUCTIONS
    }

    /// Track a point-stack push the tape just emitted (PUSH_POINT or the
    /// BOOL_SCOPE bracket). Fails loud like [`RegFile::alloc`]: a deeper nest
    /// would push past both VMs' `MAX_POINT_STACK` files, where the CPU
    /// saturates to a no-op but the GPU clobbers the top slot — a silent
    /// CPU/GPU divergence. Refusing to compile beats rendering it.
    fn note_point_push(&mut self) {
        if self.checked && self.pt_depth >= MAX_POINT_STACK {
            self.pt_peak = self.pt_peak.max(self.pt_depth + 1);
            self.truncated = true;
            return;
        }
        assert!(
            self.pt_depth < MAX_POINT_STACK,
            "point-stack overflow: scope nesting needs > {MAX_POINT_STACK} point slots \
             (mirror/array/twist/bend + subtract-bracket nesting too deep). \
             Refusing to silently corrupt the render."
        );
        self.pt_depth += 1;
        if self.pt_depth > self.pt_peak {
            self.pt_peak = self.pt_depth;
        }
    }

    /// Track a point-stack pop. Both VMs clamp pops at slot 0, so mirror that
    /// (a degenerate scope with no slot entry emits an unmatched pop).
    fn note_point_pop(&mut self) {
        self.pt_depth = self.pt_depth.saturating_sub(1).max(1);
    }

    fn allocate_slot(&mut self, mod_idx: usize) -> i32 {
        if let Some(&s) = self.slot_map.get(&mod_idx) {
            return s;
        }
        if self.checked && self.mirrors.len() >= eas3l_schema::limits::MAX_MIRRORS {
            self.truncated = true;
            return -1;
        }
        let entry = match self.modifiers[mod_idx].slot_entry.as_ref() {
            Some(e) => *e,
            None => return -1,
        };
        let modifier_type = self.modifiers[mod_idx].modifier_type;
        let blend = self.modifiers[mod_idx].blend;
        let slot = self.mirrors.len() as i32;
        self.mirrors.push(entry);
        // Canonical scope entry, same slot index — the bbox/render scope table.
        let mut scope = scope_from_modifier(modifier_type, blend, &entry);
        if modifier_type == MOD_SWEEP && (entry.flip_flags & 4) != 0 {
            scope.kind = ScopeKind::PathSweepHome;
        }
        self.scopes.push(scope);
        self.slot_map.insert(mod_idx, slot);
        self.modifiers[mod_idx].target_idx = slot;
        slot
    }

    /// Allocate CONTIGUOUS mirror slots for a polyline-bisect fence — one per
    /// plane, in draw order (the VM folds `idx..idx+count` left to right).
    /// Memoized like [`Self::allocate_slot`]; returns `(start, count)`, or
    /// `(-1, 0)` for an empty fence. Each plane also gets a canonical
    /// `ScopeKind::Bisect` scope entry (identity for bbox/replication — a cut
    /// only removes material), keeping the scope table aligned with the slots.
    fn allocate_fence_slots(&mut self, mod_idx: usize) -> (i32, i32) {
        let count = self.modifiers[mod_idx].fence_entries.len() as i32;
        if count == 0 {
            return (-1, 0);
        }
        if let Some(&s) = self.slot_map.get(&mod_idx) {
            return (s, count);
        }
        if self.checked
            && self.mirrors.len().saturating_add(count as usize) > eas3l_schema::limits::MAX_MIRRORS
        {
            self.truncated = true;
            return (-1, 0);
        }
        let start = self.mirrors.len() as i32;
        let modifier_type = self.modifiers[mod_idx].modifier_type;
        let blend = self.modifiers[mod_idx].blend;
        let entries = self.modifiers[mod_idx].fence_entries.clone();
        for e in &entries {
            self.mirrors.push(*e);
            self.scopes
                .push(scope_from_modifier(modifier_type, blend, e));
        }
        self.slot_map.insert(mod_idx, start);
        self.modifiers[mod_idx].target_idx = start;
        (start, count)
    }

    /// A SWEEP's auxiliary fence run: the loft's target-side slot
    /// (fence_entries[0]) or the path sweep's node polyline (all of
    /// them, contiguous). Unlike `allocate_fence_slots` this must NOT
    /// touch `slot_map` (shared with the home-side `allocate_slot` memo
    /// for the same modifier index) and must NOT repurpose `target_idx`.
    /// Returns (start, count); (-1, 0) for an empty fence.
    fn allocate_sweep_fence_slots(&mut self, mod_idx: usize) -> (i32, i32) {
        let count = self.modifiers[mod_idx].fence_entries.len() as i32;
        if count == 0 {
            return (-1, 0);
        }
        if let Some(&s) = self.sweep_b_slots.get(&mod_idx) {
            return (s, count);
        }
        if self.checked
            && self.mirrors.len().saturating_add(count as usize) > eas3l_schema::limits::MAX_MIRRORS
        {
            self.truncated = true;
            return (-1, 0);
        }
        let start = self.mirrors.len() as i32;
        let modifier_type = self.modifiers[mod_idx].modifier_type;
        let blend = self.modifiers[mod_idx].blend;
        let entries = self.modifiers[mod_idx].fence_entries.clone();
        for e in &entries {
            self.mirrors.push(*e);
            self.scopes
                .push(scope_from_modifier(modifier_type, blend, e));
        }
        self.sweep_b_slots.insert(mod_idx, start);
        (start, count)
    }

    /// Emit `OP_SWEEP_CAP` for a path sweep whose START or END node
    /// carries an end rounding (spare `origin.w`): a unary edge fillet
    /// cutting the extended side wall at the end plane(s). No-op for
    /// every other scope modifier.
    fn maybe_emit_sweep_cap(&mut self, mod_idx: usize, acc: i32) {
        let m = &self.modifiers[mod_idx];
        if !sweep_is_path(m) {
            return;
        }
        let rounded = m.fence_entries.first().is_some_and(|e| e.origin[3] > 1e-9)
            || m.fence_entries.last().is_some_and(|e| e.origin[3] > 1e-9);
        if !rounded {
            return;
        }
        let (start, count) = self.allocate_sweep_fence_slots(mod_idx);
        if start < 0 {
            return;
        }
        self.push_instr(InstructionEntry {
            op_type: OP_SWEEP_CAP,
            idx: start,
            pad0: count,
            dst: acc,
            src_a: acc,
            ..Default::default()
        });
    }

    fn is_leaf_target(&self, target_idx: i32) -> bool {
        let target_idx = target_idx as usize;
        if target_idx < self.ranges.len() {
            let (start, count) = self.ranges[target_idx];
            for j in start..start + count {
                if j >= self.modifiers.len() {
                    continue;
                }
                let mt = self.modifiers[j].modifier_type;
                if matches!(
                    mt,
                    MOD_BOOLEAN
                        | MOD_MIRROR
                        | MOD_ARRAY
                        | MOD_FIELD_ARRAY
                        | MOD_EMBOSS
                        | MOD_TWIST
                        | MOD_TAPER
                        | MOD_BEND
                        | MOD_REVOLVE
                        | MOD_EXTRUDE
                        | MOD_SWEEP
                        | MOD_LATTICE
                        | MOD_INFILL
                ) {
                    return false;
                }
            }
        }
        true
    }

    fn is_subtract_op(operation: i32) -> bool {
        matches!(operation, BOOL_OP_SUBTRACT | BOOL_OP_SMOOTH_SUBTRACT)
    }

    fn push_instr(&mut self, i: InstructionEntry) {
        if self.at_limit() {
            // Dropping an instruction silently corrupts the field — record it
            // so `compile_instructions` can surface the truncation loud.
            self.truncated = true;
        } else {
            self.instructions.push(i);
        }
    }

    fn push_push_point(&mut self) {
        self.note_point_push();
        self.push_instr(InstructionEntry {
            op_type: OP_PUSH_POINT,
            ..Default::default()
        });
    }

    fn push_pop_point(&mut self) {
        self.note_point_pop();
        self.push_instr(InstructionEntry {
            op_type: OP_POP_POINT,
            ..Default::default()
        });
    }

    /// Whether a modifier index, were it emitted, would be a no-op (degenerate
    /// boolean / emboss with an out-of-range target). Such modifiers are
    /// skipped by both the label pass and the emit pass so they agree on the
    /// fold-chain shape.
    fn modifier_is_noop(&self, mod_idx: usize) -> bool {
        let m = &self.modifiers[mod_idx];
        let target = self.source_target(mod_idx);
        match m.modifier_type {
            MOD_BOOLEAN | MOD_EMBOSS => target < 0 || target >= self.num_prims,
            MOD_SOLIDIFY => false,
            // Bisect is a unary fold; without a slot_entry there is no plane
            // (and without fence entries there is no polyline fence).
            MOD_BISECT => m.slot_entry.is_none() && m.fence_entries.is_empty(),
            MOD_INFILL => m.slot_entry.is_none(),
            // A loft-complete SWEEP is a binary fold; a legacy sweep is a
            // scope (and therefore "noop" as a fold).
            MOD_SWEEP => !(sweep_is_loft(m) && target < self.num_prims),
            _ => true, // scope ops aren't fold modifiers
        }
    }

    /// Sethi-Ullman register label for the value an object produces — the
    /// minimum number of live registers needed to evaluate its boolean tree
    /// A leaf prim is 1; a binary combine of operands with labels
    /// `la`, `lb` is `la + 1` if `la == lb` else `max(la, lb)`. The walk MIRRORS
    /// the emit walk (same scope/segment partition + the same no-op skips) and
    /// the solid-hull skip when `hull` is set, so
    /// the order decisions the emit pass makes match the labels computed here.
    /// Cycles (re-entry of an object already on the path) collapse to a bare
    /// leaf, exactly as `emit_object` emits a bare `OP_EVAL_PRIM`.
    fn label_object(&self, obj_idx: i32, on_path: &mut HashSet<i32>, hull: bool) -> i32 {
        self.prefix_label(obj_idx, on_path, hull)
    }

    /// Worst-case instruction count `emit_object(obj_idx)` could append —
    /// the reservation source for the atomic fold emission at the cap. The
    /// walk MIRRORS the emit walk (same segment partition, no-op skips and
    /// cycle fallback), counting per element:
    ///   * the prim leaf eval: 1
    ///   * each scope modifier: 3 (PUSH_POINT + op + the trailing POP_POINT;
    ///     a degenerate slot-less scope emits less — over-reserving is fine,
    ///     under-reserving never happens)
    ///   * solidify: 1
    ///   * each non-noop binary fold: the target subtree + 1 combine, +2 more
    ///     for the subtract-leaf `OP_BOOL_SCOPE` bracket (scope + pop)
    ///
    /// Cycles collapse to the bare `OP_EVAL_PRIM` exactly as `emit_object`
    /// emits them, so the estimate is exact-or-over, never under.
    fn object_cost(&self, obj_idx: i32, on_path: &mut HashSet<i32>, hull: bool) -> usize {
        self.prefix_cost(obj_idx, on_path, hull)
    }

    /// Instructions a fold's COMBINE part needs on top of its target subtree:
    /// 1 for the boolean/emboss itself, +2 (bracket + pop) when it takes the
    /// subtract-leaf `OP_BOOL_SCOPE` path.
    fn combine_cost(&self, mod_idx: usize) -> usize {
        let m = &self.modifiers[mod_idx];
        if m.modifier_type == MOD_BOOLEAN
            && Self::is_subtract_op(m.operation)
            && self.is_leaf_target(m.target_idx)
            && m.emboss_radius == 0.0
        {
            3
        } else {
            1
        }
    }

    /// Worst-case instruction count one fold continuation could
    /// append: the deferred prim eval it may materialise (`acc_pending`) plus
    /// the fold body. A hull-skipped fold never reaches `reserve_fold`, so this is
    /// never called for one — only the TARGET subtree can cross a carve edge.
    fn fold_cost(&self, obj_idx: i32, mod_idx: usize, acc_pending: bool) -> usize {
        let prim = if acc_pending {
            self.source_measure(obj_idx, false)
        } else {
            0
        };
        let m = &self.modifiers[mod_idx];
        let body = if matches!(m.modifier_type, MOD_SOLIDIFY | MOD_BISECT | MOD_INFILL) {
            1
        } else if self.modifier_is_noop(mod_idx) {
            0
        } else if m.modifier_type == MOD_SWEEP {
            // Loft: both profile subtrees, two brackets, LOFT, and a possible
            // union. The deferred host prim estimate remains a deliberate
            // over-reservation when the loft is the first fold.
            let mut path = HashSet::new();
            let _ = path.insert(obj_idx);
            let source_idx = if m.operation > 0 {
                m.operation - 1
            } else {
                obj_idx
            };
            let source_cost = self.object_cost(source_idx, &mut path, self.solid_hull);
            let target_cost =
                self.object_cost(self.source_target(mod_idx), &mut path, self.solid_hull);
            source_cost + target_cost + 8
        } else {
            // Mirror `label_object`'s path seeding: the source object itself
            // is on the path, so a target that re-enters it costs the bare
            // EVAL_PRIM the emit walk falls back to.
            let mut path = HashSet::new();
            let _ = path.insert(obj_idx);
            self.object_cost(m.target_idx, &mut path, self.solid_hull || is_carve(m))
                + self.combine_cost(mod_idx)
        };
        prim + body
    }

    fn emit_scope_op(&mut self, mod_idx: usize) {
        if self.field_mode && self.modifiers[mod_idx].modifier_type == MOD_ARRAY {
            // Pending-neighbour state belongs to the legacy point-fold VM.
            // Its correction semantics cannot be mixed with complete frames.
            self.truncated = true;
            return;
        }
        let mt = self.modifiers[mod_idx].modifier_type;
        match mt {
            MOD_MIRROR => {
                let slot = self.allocate_slot(mod_idx);
                if slot >= 0 {
                    self.push_push_point();
                    self.push_instr(InstructionEntry {
                        op_type: OP_MIRROR,
                        idx: slot,
                        ..Default::default()
                    });
                }
            }
            MOD_ARRAY => {
                let slot = self.allocate_slot(mod_idx);
                if slot >= 0 {
                    let blend = self.modifiers[mod_idx].blend;
                    self.push_push_point();
                    self.push_instr(InstructionEntry {
                        op_type: OP_ARRAY,
                        idx: slot,
                        blend,
                        ..Default::default()
                    });
                }
            }
            MOD_TAPER => {
                self.has_taper = true;
                // One source may be emitted normally and as a Carve solid
                // hull. Its taper window belongs to that source expression,
                // so each occurrence needs its own resolved slot.
                self.slot_map.remove(&mod_idx);
                let slot = self.allocate_slot(mod_idx);
                if slot >= 0 {
                    self.push_push_point();
                    self.push_instr(InstructionEntry {
                        op_type: OP_TAPER,
                        idx: slot,
                        ..Default::default()
                    });
                }
            }
            MOD_TWIST => {
                let slot = self.allocate_slot(mod_idx);
                if slot >= 0 {
                    self.push_push_point();
                    self.push_instr(InstructionEntry {
                        op_type: OP_TWIST,
                        idx: slot,
                        ..Default::default()
                    });
                }
            }
            MOD_BEND => {
                let slot = self.allocate_slot(mod_idx);
                if slot >= 0 {
                    self.push_push_point();
                    self.push_instr(InstructionEntry {
                        op_type: OP_BEND,
                        idx: slot,
                        ..Default::default()
                    });
                }
            }
            MOD_REVOLVE => {
                let slot = self.allocate_slot(mod_idx);
                if slot >= 0 {
                    self.push_push_point();
                    self.push_instr(InstructionEntry {
                        op_type: OP_REVOLVE,
                        idx: slot,
                        ..Default::default()
                    });
                }
            }
            MOD_EXTRUDE | MOD_SWEEP => {
                debug_assert!(
                    !sweep_is_loft(&self.modifiers[mod_idx]),
                    "loft sweeps are folds — excluded from scope_positions",
                );
                if sweep_is_path(&self.modifiers[mod_idx]) {
                    // CAD path sweep: home slot + the node fence run.
                    let home = self.allocate_slot(mod_idx);
                    let (start, count) = self.allocate_sweep_fence_slots(mod_idx);
                    if home >= 0 && start >= 0 {
                        self.push_push_point();
                        self.push_instr(InstructionEntry {
                            op_type: OP_CURVE_SWEEP,
                            idx: home,
                            pad0: start,
                            aux1: count as f32,
                            ..Default::default()
                        });
                    }
                    return;
                }
                let slot = self.allocate_slot(mod_idx);
                if slot >= 0 {
                    self.push_push_point();
                    self.push_instr(InstructionEntry {
                        op_type: OP_ELONGATE,
                        idx: slot,
                        ..Default::default()
                    });
                }
            }
            MOD_LATTICE => {
                debug_assert!(
                    lattice_is_valid(&self.modifiers[mod_idx]),
                    "invalid lattices are excluded from scope_positions",
                );
                // Cage head slot + the control-point payload run (the
                // path-sweep vehicle: 4 displacement vectors per entry).
                let head = self.allocate_slot(mod_idx);
                let (start, entry_count) = self.allocate_sweep_fence_slots(mod_idx);
                if head >= 0 && start >= 0 {
                    let f = self.mirrors[head as usize].flags as u32;
                    let n_points = (f & 0xff) * ((f >> 8) & 0xff) * ((f >> 16) & 0xff);
                    debug_assert_eq!(
                        (n_points as usize).div_ceil(4),
                        entry_count as usize,
                        "lattice_is_valid pinned payload length to resolution",
                    );
                    self.push_push_point();
                    self.push_instr(InstructionEntry {
                        op_type: OP_LATTICE,
                        idx: head,
                        pad0: start,
                        aux1: n_points as f32,
                        ..Default::default()
                    });
                }
            }
            _ => {}
        }
    }

    /// Reserve a whole fold before it can append any instructions. Costs
    /// above the cap saturate without affecting an under-cap decision.
    fn reserve_fold(&mut self, obj_idx: i32, mod_idx: usize, acc: Option<i32>) -> Option<i32> {
        // Atomic emission at the cap: RESERVE the fold's worst-case
        // instruction count up front. If it cannot fit inside
        // MAX_INSTRUCTIONS, stop BEFORE the fold starts — the tape then ends
        // on the last COMPLETED combine (a well-formed prefix of the chain),
        // never on a half-emitted bracket or a bare cutter EVAL_PRIM as the
        // result register. `truncated` makes the failure loud at the
        // boundary; `at_limit` folds it in so no later (smaller) fold can
        // sneak in behind a skipped one.
        let cost = self.fold_cost(obj_idx, mod_idx, acc.is_none());
        if self.instructions.len() + cost > MAX_INSTRUCTIONS {
            // The object must still yield a value — materialise the deferred
            // prim eval (the chain-root leaf) BEFORE flagging, since the flag
            // gates push_instr. Reservation refusals only ever happen at the
            // ROOT fold chain (a nested fold's subtree was covered by its
            // parent's reservation), so this leaf is the chain root, not a
            // cutter.
            let r = acc.unwrap_or_else(|| self.emit_eval_prim(obj_idx));
            self.truncated = true;
            return Some(r);
        }

        None
    }

    /// Emit a single fold modifier (boolean / emboss / solidify) onto the
    /// running accumulator register. Binary and loft continuations are driven
    /// by the explicit prefix work stack; this helper never enters a child.
    fn emit_leaf_fold(&mut self, obj_idx: i32, mod_idx: usize, acc: Option<i32>) -> i32 {
        if let Some(result) = self.reserve_fold(obj_idx, mod_idx, acc) {
            return result;
        }

        let mt = self.modifiers[mod_idx].modifier_type;

        if mt == MOD_SOLIDIFY {
            // Unary — needs the prim materialised first.
            let r = acc.unwrap_or_else(|| self.emit_eval_prim(obj_idx));
            self.push_instr(InstructionEntry {
                op_type: OP_SOLIDIFY,
                idx: 0,
                blend: self.modifiers[mod_idx].blend,
                profile: 0.0,
                smooth: 0.0,
                pad0: 0,
                aux1: 0.0,
                aux2: 0.0,
                dst: r,
                src_a: r,
                ..Default::default()
            });
            return r;
        }

        if self.modifier_is_noop(mod_idx) {
            // Degenerate boolean/emboss/bisect — emit nothing, but the prim
            // still needs materialising (so the object yields a value).
            return acc.unwrap_or_else(|| self.emit_eval_prim(obj_idx));
        }

        if mt == MOD_INFILL {
            let r = acc.unwrap_or_else(|| self.emit_eval_prim(obj_idx));
            let slot = self.allocate_slot(mod_idx);
            if slot >= 0 {
                let m = &self.modifiers[mod_idx];
                self.push_instr(InstructionEntry {
                    op_type: OP_INFILL,
                    idx: slot,
                    blend: m.blend.max(0.0),
                    profile: m.blend_profile.max(0.0),
                    smooth: m.blend_smooth,
                    dst: r,
                    src_a: r,
                    ..Default::default()
                });
            }
            return r;
        }

        if mt == MOD_BISECT {
            // Unary planar cut — needs the prim materialised first. The plane
            // frame rides the slot table (same SSBO as mirror/deform); the
            // blend/profile/smooth immediates carry the cut-edge profile.
            let r = acc.unwrap_or_else(|| self.emit_eval_prim(obj_idx));
            let m = &self.modifiers[mod_idx];
            let (blend, profile, smooth) = (m.blend, m.blend_profile, m.blend_smooth);
            if !m.fence_entries.is_empty() {
                // Polyline fence: ONE instruction folding the contiguous
                // slot run `idx..idx+pad0` (per-slot `flags` bit 0 picks
                // min vs max), then (smooth-)intersected with the operand.
                let (start, count) = self.allocate_fence_slots(mod_idx);
                if start >= 0 {
                    self.push_instr(InstructionEntry {
                        op_type: OP_POLYLINE_BISECT,
                        idx: start,
                        blend,
                        profile,
                        smooth,
                        pad0: count,
                        dst: r,
                        src_a: r,
                        ..Default::default()
                    });
                }
                return r;
            }
            let slot = self.allocate_slot(mod_idx);
            if slot >= 0 {
                self.push_instr(InstructionEntry {
                    op_type: OP_BISECT,
                    idx: slot,
                    blend,
                    profile,
                    smooth,
                    dst: r,
                    src_a: r,
                    ..Default::default()
                });
            }
            return r;
        }

        unreachable!("binary and loft folds use explicit continuations")
    }

    /// Emit the combining boolean / emboss of a combine whose operand
    /// registers (`src` = a, `target_reg` = b) are already produced — the ONE
    /// emission site shared by the explicit binary continuations.
    /// `default_hard_op` is the hard fallback for an unrecognised operation
    /// code (Union for plain combines, Subtract inside the subtract-leaf
    /// scope bracket); recognised codes map via `BooleanOp::to_hard`, which is
    /// the identity on the hard trio.
    fn emit_binary_after(
        &mut self,
        m: &RawModifier,
        src: i32,
        target_reg: i32,
        default_hard_op: BooleanOp,
    ) {
        if m.modifier_type == MOD_EMBOSS {
            // Colour only: the feature's edge takes the tool's colour when
            // the modifier's Material Blend lane says so (>= 0.5 — the
            // modifier's "Color Edge"; MOD_EMBOSS has no other use for the
            // lane). The flag rides the instruction's spare word, which no
            // distance arm reads.
            let colour_flags = if m.material_blend >= 0.5 {
                eas3l_schema::tape::EMBOSS_EDGE_TOOL_COLOUR
            } else {
                0
            };
            self.push_instr(InstructionEntry {
                op_type: OP_EMBOSS,
                idx: m.blend_profile as i32, // outer profile class
                blend: m.blend,
                profile: m.emboss_radius,
                smooth: m.blend_smooth,
                pad0: m.emboss_inner_profile as i32, // inner profile class
                aux1: m.emboss_inner_radius,
                aux2: m.emboss_inner_smooth,
                dst: src,
                src_a: src,
                src_b: target_reg,
                _pad1: colour_flags,
            });
            return;
        }
        if m.emboss_radius != 0.0 {
            // Carving boolean: the target field is shifted by the carve
            // offset before the boolean applies. ONE opcode covers hard
            // AND smooth codes (the profile dispatcher early-returns on
            // the hard trio), so an offset drag never flips the opcode.
            // The offset rides `aux2` (wire: the spare `emboss_radius`
            // float). Offset 0 falls through to the classic COMBINE
            // emission below, but its TARGET does not: a 0-offset carve is
            // still a carve (`is_carve` also keys on the Material Blend = -1
            // marker), so the target compiles as its SOLID HULL and the tape
            // differs from a pre-carve one whenever that subtree carries a
            // hollowing fold — with no such fold the hull is the identity and
            // the tape is byte-identical. A carve marshals
            // Material Blend = -1: OP_CARVE never reads `aux1`, and the
            // plain boolean arms treat `aux1 < 0` as "target carries no
            // material" — so a carve keeps the base colour at offset 0
            // too, on the same opcode/bracket/skip lists as a difference.
            self.push_instr(InstructionEntry {
                op_type: OP_CARVE,
                idx: m.operation,
                blend: m.blend,
                profile: m.blend_profile,
                smooth: m.blend_smooth,
                aux1: m.material_blend,
                aux2: m.emboss_radius,
                dst: src,
                src_a: src,
                src_b: target_reg,
                ..Default::default()
            });
            return;
        }
        let blend_val = m.blend;
        let operation = m.operation;
        let is_hard = blend_val < eas3l_schema::booleans::HARD_BLEND_FLOOR
            || operation < BOOL_OP_SMOOTH_UNION;
        if is_hard {
            let hard_op = match (operation as u32).try_into().ok() {
                Some(b) => BooleanOp::to_hard(b), // identity on the hard trio
                None => default_hard_op,
            };
            self.push_instr(InstructionEntry {
                op_type: OP_HARD_BOOLEAN,
                idx: hard_op as i32,
                aux1: m.material_blend,
                dst: src,
                src_a: src,
                src_b: target_reg,
                ..Default::default()
            });
        } else {
            self.push_instr(InstructionEntry {
                op_type: OP_BOOLEAN,
                idx: operation,
                blend: blend_val,
                profile: m.blend_profile,
                smooth: m.blend_smooth,
                aux1: m.material_blend,
                dst: src,
                src_a: src,
                src_b: target_reg,
                ..Default::default()
            });
        }
    }

    /// Emit `OP_EVAL_PRIM(obj_idx)` into a freshly allocated register and return
    /// it. The single point a prim leaf value enters the register file.
    fn emit_eval_prim(&mut self, obj_idx: i32) -> i32 {
        if let Some(plan) = self
            .profile_plans
            .get(obj_idx as usize)
            .and_then(Option::as_ref)
            .cloned()
        {
            return self.emit_profile_owner(obj_idx, &plan);
        }
        let dst = self.regs.alloc();
        self.push_instr(InstructionEntry {
            op_type: OP_EVAL_PRIM,
            idx: obj_idx,
            dst,
            ..Default::default()
        });
        dst
    }

    /// Compile a full source through the bounded prefix work stack.
    fn emit_object(&mut self, obj_idx: i32) -> i32 {
        self.emit_prefix(obj_idx)
    }
}

/// Compile the flat register-VM instruction tape + mirror slot table for a
/// chain. `modifiers` is mutated in place (slot
/// allocators write back `target_idx`).
///
/// The tape is a **register machine**: `emit_object` allocates SSA registers
/// from a free-list, schedules the boolean tree Sethi-Ullman (heavier subtree
/// first), and frees registers on last use, so the live peak is the Strahler
/// number of the tree (≤9 for 256 prims; 2 for any linear chain). The chain
/// root's value lands in the register written by the LAST value-producing
/// instruction in the tape (the root combine), which both VMs read in their
/// epilogue — the root is NOT necessarily `reg[0]` once Sethi-Ullman emits a
/// heavier target subtree before the source. The CPU/GPU VMs read
/// `dst`/`src_a`/`src_b` directly; there is no separate stack-position
/// assignment pass any more.
///
/// `truncated` is the TRUNCATION flag: `true` means the scene needs more
/// than `MAX_INSTRUCTIONS` tape slots and emission stopped early. The fold
/// reservation in `reserve_fold` keeps the truncated tape WELL-FORMED (it ends
/// on a completed combine — a correct prefix of the root fold chain, never a
/// bare cutter as the result register), but it still computes a different
/// field than the scene describes — callers MUST fail loud (`build_chain`
/// carries it onto `ChainIR.truncated`; the PyO3 boundary raises
/// `ArmesherError`) rather than render it.
///
/// `reg_peak` / `pt_peak` are the compiler's EXACT VM scratch demand for this
/// tape (C3 register ladder): the highest SDF register slot ever
/// live + 1 (`RegFile::peak` — the Sethi-Ullman/Strahler bound) and the peak
/// point-stack depth including slot 0. Any GPU register-file rung ≥
/// `max(reg_peak, pt_peak)` executes the tape byte-identically; the renderer
/// refuses to draw on a smaller one. A no-prim chain compiles to an empty
/// tape with `reg_peak == 0`, `pt_peak == 1`.
#[must_use]
pub struct CompiledTape {
    pub has_taper: bool,
    pub instructions: Vec<InstructionEntry>,
    pub output_kind: crate::ir::CompiledOutputKind,
    pub profile_combine_bindings: Vec<crate::profile::ProfileCombineBinding>,
    pub mirrors: Vec<PrimMirrorEntry>,
    pub scopes: Vec<ScopeEntry>,
    pub truncated: bool,
    /// Peak live SDF registers (highest slot index ever allocated + 1).
    pub reg_peak: u32,
    /// Peak point-stack depth, INCLUDING the always-present slot 0.
    pub pt_peak: u32,
}

pub fn compile_instructions(
    num_primitives: i32,
    modifiers: &mut [RawModifier],
    modifier_ranges: &[ModifierRange],
) -> CompiledTape {
    compile_instructions_with_profiles(num_primitives, modifiers, modifier_ranges, &[])
        .expect("ordinary compilation has no profile semantic errors")
}

/// Compile complete profile plans through the same scalar and point allocators.
/// A description must already have passed source ownership admission.
pub fn compile_instructions_with_profiles(
    num_primitives: i32,
    modifiers: &mut [RawModifier],
    modifier_ranges: &[ModifierRange],
    profiles: crate::profile::CheckedProfileInputs<'_>,
) -> Result<CompiledTape, crate::profile::ProfileError> {
    let mut c = Compiler::with_profiles(num_primitives, modifiers, modifier_ranges, profiles);
    if !profiles.is_empty() {
        c.validate_profile_graph()?;
    }
    if c.field_mode
        && (num_primitives as usize > eas3l_schema::limits::MAX_PRIMITIVES
            || !c.field_ranges_valid()
            || c.prefix_cost(0, &HashSet::new(), false) > MAX_INSTRUCTIONS
            || c.modifiers.iter().any(|m| {
                m.modifier_type == MOD_FIELD_ARRAY
                    && (m.source_idx < 0
                        || m.source_idx >= num_primitives
                        || field_array::ArraySpec::parse(m).is_none())
            }))
    {
        c.truncated = true;
    }
    let output_kind = if num_primitives > 0 && !c.truncated {
        if profiles.is_empty() {
            c.emit_object(0);
            crate::ir::CompiledOutputKind::Field
        } else {
            c.emit_profile_prefix(0)
        }
    } else {
        crate::ir::CompiledOutputKind::Field
    };
    if !c.field_mode && c.scopes.iter().any(|scope| scope.kind == ScopeKind::Infill) {
        // Arrays merge primitive neighbours at EVAL_PRIM. A later unary
        // periodic fold cannot recover the individual copies' phases when
        // those copies overlap. Refuse this ordering until whole-field
        // repetition exists, rather than silently rendering a nearest copy.
        // Repeating the source BEFORE Infill is supported: the pattern is
        // then evaluated once over the complete repeated host volume.
        let mut array_frames = vec![false];
        for ins in &c.instructions {
            match ins.op_type {
                OP_PUSH_POINT | OP_BOOL_SCOPE => {
                    array_frames.push(*array_frames.last().unwrap());
                }
                OP_POP_POINT => {
                    if array_frames.len() > 1 {
                        array_frames.pop();
                    }
                }
                OP_ARRAY => *array_frames.last_mut().unwrap() = true,
                OP_INFILL => assert!(
                    !*array_frames.last().unwrap(),
                    "Place Array before Infill; repeating an already filled shape is not yet supported"
                ),
                _ => {}
            }
        }
    }
    if c.field_mode && (c.truncated || c.regs.overflow) {
        c.instructions.clear();
        c.mirrors.clear();
        c.scopes.clear();
        c.profile_combine_bindings.clear();
    }
    if let Some(error) = c.profile_error {
        return Err(error);
    }
    Ok(CompiledTape {
        has_taper: c.has_taper,
        instructions: c.instructions,
        output_kind,
        profile_combine_bindings: c.profile_combine_bindings,
        mirrors: c.mirrors,
        scopes: c.scopes,
        // SR-4 — register exhaustion is a truncation: the emitted prefix
        // computes a different field than the scene describes, which is
        // exactly what this flag already means.
        truncated: c.truncated || c.regs.overflow,
        reg_peak: c.regs.peak.max(0) as u32,
        pt_peak: c.pt_peak as u32,
    })
}

/// One chain's complete-field Arrays lowered as point folds, for `array_route`
/// to judge, or `None` when the fold cannot express the chain: an Array the
/// fold has no form for, Infill (the fold cannot repeat an already filled shape)
/// or a tape over capacity.
pub(crate) fn compile_fold_candidate(
    num_primitives: i32,
    raw: &[RawModifier],
) -> Option<(Vec<RawModifier>, Vec<ModifierRange>, CompiledTape)> {
    let mut folded = Vec::with_capacity(raw.len());
    for modifier in raw {
        match modifier.modifier_type {
            MOD_ARRAY | MOD_INFILL => return None,
            MOD_FIELD_ARRAY => {
                if modifier.source_idx < 0 || modifier.source_idx >= num_primitives {
                    return None;
                }
                match field_array::ArraySpec::parse_for_fold(modifier)?.fold_form()? {
                    field_array::FoldForm::Identity => {}
                    field_array::FoldForm::Fold => {
                        let mut array = modifier.clone();
                        array.modifier_type = MOD_ARRAY;
                        folded.push(array);
                    }
                }
            }
            _ => folded.push(modifier.clone()),
        }
    }
    let (mut modifiers, ranges) = modifier_ranges(&folded, num_primitives as usize);
    let tape = {
        let mut c = Compiler::with_profiles(num_primitives, &mut modifiers, &ranges, &[]);
        c.checked = true;
        c.emit_object(0);
        if c.truncated || c.regs.overflow {
            return None;
        }
        CompiledTape {
            has_taper: c.has_taper,
            instructions: c.instructions,
            output_kind: crate::ir::CompiledOutputKind::Field,
            profile_combine_bindings: c.profile_combine_bindings,
            mirrors: c.mirrors,
            scopes: c.scopes,
            truncated: false,
            reg_peak: c.regs.peak.max(0) as u32,
            pt_peak: c.pt_peak as u32,
        }
    };
    Some((modifiers, ranges, tape))
}

/// Compute per-prim `(start, count)` ranges grouped contiguous-by-source,
/// returning the reordered modifier list + the ranges. Mirrors
/// `scene_collector._compute_modifier_ranges` — the modifiers are reordered so
/// each prim's modifiers are contiguous, and the range vector is indexed by
/// `source_idx`.
#[must_use]
pub fn modifier_ranges(
    modifiers: &[RawModifier],
    num_prims: usize,
) -> (Vec<RawModifier>, Vec<ModifierRange>) {
    let mut by_prim: Vec<Vec<RawModifier>> = vec![Vec::new(); num_prims];
    for m in modifiers {
        let s = m.source_idx;
        if s >= 0 && (s as usize) < num_prims {
            by_prim[s as usize].push(m.clone());
        }
    }
    let mut reordered: Vec<RawModifier> = Vec::with_capacity(modifiers.len());
    let mut ranges: Vec<ModifierRange> = Vec::with_capacity(num_prims);
    for mods in by_prim {
        let start = reordered.len();
        let count = mods.len();
        reordered.extend(mods);
        ranges.push((start, count));
    }
    (reordered, ranges)
}
