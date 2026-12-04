//! UBO / scene capacity constants — the ONE place a limit changes.
//!
//! Raising one of these is a one-edit change: the WGSL `const`s are
//! auto-emitted from these values via [`crate::wgsl_preamble`], and
//! Python reads them through `eas3l_native.SCHEMA` (no hardcoded copies
//! survive). The live mask `instr_live_mask_lo/hi` is a bounded 64-bit pair,
//! but the GPU no longer reads it: every producer writes all ones (the renderer
//! refuses anything else), so `texture_helpers/vm.wgsl::vmWalk` dropped its
//! test, and raising `MAX_INSTRUCTIONS` changes nothing there.

// Per-chain caps. These bound a single chain's element counts (the
// tape compiler stops at MAX_INSTRUCTIONS and reports `truncated`,
// which the PyO3 boundary raises as ArmesherError — fail-loud, never
// a silently shortened tape; the VM loop clamps; primMeta is sized
// MAX_PRIMITIVES × MAX_CHAINS) and the per-chain validation in the
// Python/PyO3 layer. The dense per-chain SSBOs that used to multiply
// these by MAX_CHAINS (~360 MiB of write-only padding at bindings
// 1-6) were DELETED — chain data lives only in the flat scene-wide
// SSBOs (bindings 27-32), sized by MAX_TOTAL_* below and grown on
// demand.
//
// ## The ONE-budget contract (2026-06-11)
//
// The user-facing budget model is a SINGLE wall: **MAX_PRIMITIVES = 256
// objects per connected expression**. That cap is hardware-real — the
// per-prim fixed-stride tables (the dense primMeta slot is
// MAX_PRIMITIVES × 48 B per chain, `upload.rs::upload_prim_meta`) and
// the 32-bit per-tile prim cull mask key off it. Every other per-chain
// cap below (MAX_MODIFIERS / MAX_MIRRORS / MAX_INSTRUCTIONS) is a
// SANITY bound: each sits on dynamically-grown flat storage (so the
// headroom is free) and is sized to be unreachable for any scene a user
// builds inside the 256-object wall, while genuinely pathological input
// still fails LOUD (`ChainIR::cap_violation` / `truncated` →
// `ApplyDeltaError` → `ArmesherError`) instead of silently corrupting
// the render. MAX_CURVE_VERTS bounds complete source rows and their connected
// expression aggregate. Compiler admission refuses overflow rather than
// resampling or whole-segment-truncating a source to fit remaining capacity.
pub const MAX_PRIMITIVES: usize = 256;
/// Per-chain mirror/array/twist/bend scope-SLOT cap — a sanity bound set
/// equal to [`MAX_MODIFIERS`] (128 → 4096, 2026-06-11).
///
/// Derivation: scope slots are allocated ONLY by
/// `scene/src/compile.rs::Emitter::allocate_slot`, which is
/// memoised per modifier index (`slot_map`) — a shared target subtree
/// re-emitted per boolean reference re-emits its scope INSTRUCTIONS but
/// reuses the already-allocated slot. So
/// `mirror_slots.len() ≤ #scope modifiers ≤ modifiers.len()`
/// unconditionally, and the equality makes this cap STRICTLY unreachable
/// before [`MAX_MODIFIERS`]. The old 128 was reachable by a caps-legal
/// scene (129 mirrored objects in one chain sat well inside the old 512
/// modifiers and 256 prims).
///
/// Cost of raising: ZERO fixed allocations key off this value. The
/// mirror flat SSBO (binding 31) is dynamically grown
/// (`resident.rs::ensure_flat_capacity`); the WGSL `MAX_MIRRORS` const
/// is emitted by the preamble but referenced by NO shader (slot reads go
/// through `getMirrorEntry`, trusting the compiler's `target_idx`
/// writeback); slot indices travel as i32 end to end.
pub const MAX_MIRRORS: usize = 4096;
/// Per-chain modifier-count cap — a sanity bound set equal to
/// [`MAX_INSTRUCTIONS`] (512 → 4096, 2026-06-11).
///
/// Derivation from the emit walk (`compile.rs`): every fully-wired
/// modifier emits at least one tape instruction —
///
/// * scope mods (mirror/array/twist/bend): 3 (`PUSH_POINT` + op +
///   `POP_POINT`), or 1 (the clamped unmatched pop) when degenerate
///   (no `slot_entry`);
/// * solidify: 1, unconditionally;
/// * boolean/emboss: ≥1 (the combine) unless DEGENERATE — no valid
///   target picked (`modifier_is_noop`), which emits 0.
///
/// So for any chain whose modifiers all DO something,
/// `modifiers.len() ≤ instructions.len()`: a >4096-modifier chain
/// already needs >4096 tape slots and the instruction wall reports
/// first (or simultaneously). Tripping THIS cap alone requires a flood
/// of thousands of no-op modifiers (booleans with no target) — exactly
/// the pathological input a sanity bound should refuse loud. Against
/// the one-wall model: 4096 = 16 modifiers per object on a full
/// 256-object chain, far past any real stack. The old 512 was reachable
/// by caps-legal scenes (513 modifiers across 256 objects ≈ 2 per
/// object).
///
/// Cost of raising: ZERO fixed allocations key off this value. The
/// modifier flat SSBO (binding 29) is dynamically grown
/// (`resident.rs::ensure_flat_capacity`); the WGSL `MAX_BOOLS` const is
/// bounds-check-only (`texture_helpers/accessors.wgsl::getModifierData` guard +
/// the `evalPrimWithMirror` loop clamp — both member-table indices,
/// loops dominated by the real `modEnd`); `prim_meta.mod_range` packs
/// (start, count) as f32 pairs — exact for integers through 2^24, so
/// 4096 is trivially exact; all modifier/slot indices travel as i32
/// (`ModifierEntry.source_idx`/`target_idx`, `InstructionEntry.idx`).
pub const MAX_MODIFIERS: usize = 4096;
/// Per-chain tape-slot cap — the REAL sanity wall of the one-budget model
/// (the modifier/mirror caps above are aligned to it), sized so the
/// fail-loud truncation error is UNREACHABLE for any scene a user builds
/// inside the 256-object wall (same doctrine as the 16-slot register
/// file). Per-element emission from the emit walk
/// (`scene/src/compile.rs`):
///
/// * each prim leaf evaluated once: `1` slot (`OP_EVAL_PRIM`);
/// * each scope modifier (mirror/array/twist/bend): `3` slots
///   (`PUSH_POINT` + op + `POP_POINT`);
/// * each boolean: at most `3` slots (the subtract-leaf
///   `OP_BOOL_SCOPE` bracket: scope + `POP_POINT` + combine);
/// * solidify: `1`.
///
/// Coverage at 4096 (raised from 512 on 2026-06-11; the historical
/// sizing — at the then-512 modifier cap the repeated-leaf-target bound
/// was `1 + 4 × 512 = 2049`, hence the next power of two): a full
/// 256-object TREE (every object targeted at most once, so every prim
/// and modifier emits exactly once) holds up to ~1280 worst-case 3-slot
/// modifiers on top of its 256 leaf evals — ~5 per object; and the
/// duplicated-cutter workflow (N booleans picking the SAME leaf cutter,
/// the target re-emitting per reference at 4 slots each) holds ~1023
/// repeated leaf subtracts onto one base. The 512 value this replaced
/// was reachable by legal scenes (~128 leaf subtracts into one base).
/// Truncation now requires repeated shared target SUBTREES
/// that re-emit per reference — either NON-leaf targets (the same
/// boolean/scope-laden object referenced by many booleans, each reference
/// re-emitting its whole subtree) or solidify-stacked "leaf" cutters
/// (`is_leaf_target` does not disqualify `MOD_SOLIDIFY`, so a shared
/// cutter carrying K solidifies costs `4 + K` slots per reference: e.g.
/// ~456 subtracts sharing one 5-solidify cutter crosses 4096 while
/// staying caps-legal) — pathological until tape CSE lands, and exactly
/// what the loud `ArmesherError` should refuse.
///
/// Cost of raising: ZERO fixed allocations key off this value (the
/// instruction SSBO is the dynamically-grown flat buffer sized by
/// `MAX_TOTAL_INSTRUCTIONS` / `ensure_flat_capacity`; the WGSL VM loop
/// bound `min(instrCount, MAX_INSTRUCTIONS)` is a const; the 64-bit
/// live mask is unread on the GPU — see the header note).
pub const MAX_INSTRUCTIONS: usize = 4096;
/// Per-chain complete curve-vert (vec4 row) capacity shared by every
/// curve-bearing prim in the chain. 1024 → 16384 with the TEXT prim
/// (2026-09-22): a line of text packs one rounded polygon PER GLYPH CONTOUR
/// (header + 3 rows per vertex each), and the old budget held about one
/// word. Complete curve construction now refuses output past this capacity;
/// it never resamples or truncates later occurrences to fit. Cost of raising:
/// ZERO fixed allocations key off this value (the
/// rows live in the dynamically-grown flat `MAX_TOTAL_POLY_VERTS` SSBO and a
/// per-chain `Vec`); the WGSL walks use it only as the static bound of
/// data-driven loops. A text prim additionally caps itself at
/// [`MAX_TEXT_ROWS`] so it never starves the prims packed after it.
pub const MAX_CURVE_VERTS: usize = 16384;
/// Row cap for ONE text prim's packed buffer (per contour: 1 header + 3 rows
/// per polygon vertex). Below [`MAX_CURVE_VERTS`] on purpose: `build_chain`
/// assigns occurrence ranges in prim order. Both this individual limit and
/// the aggregate complete-chain limit are checked before publication. The
/// low-level curve emitters still accept explicit fitting budgets; source
/// admission calls them with a nonbinding budget and refuses excessive output
/// (about 100 glyphs of a typical font).
pub const MAX_TEXT_ROWS: usize = 12288;
// Bumped from 512 to 4096 with the sparse-layout cutover.
// Sizes the per-chain SLOT arrays that remain dense: ChainDrawData (192 B),
// materials (4 KiB) and primMeta (12 KiB) per slot.
pub const MAX_CHAINS: usize = 4096;
pub const MAX_SINGLES: usize = 512;
// Bumped 128 → 256 to halve the silent-drop risk at
// MAX_CHAINS = 4096. For scenes where < 256 chains project to a
// single tile (the realistic case) the doubled cap covers without
// extra bind-group + shader complexity. Memory cost: tileLists
// buffer doubles (~4 MB → 8 MB at 1080p, ~16 MB → 32 MB at 4K).
// Acceptable.
pub const MAX_CHAINS_PER_TILE: usize = 256;
pub const MAX_SINGLES_PER_TILE: usize = 128;
pub const TILE_SIZE_PIXELS: u32 = 16;

/// Supertile dimension in tiles (per side). A
/// `SUPERTILE_SIZE × SUPERTILE_SIZE` block of tiles forms one supertile;
/// at `TILE_SIZE_PIXELS = 16` that's 64 × 64 px. Declared here (not just
/// in `renderer`) so the GPU compute supertile pass reads it from the
/// shared WGSL preamble via [`crate::wgsl_preamble`].
pub const SUPERTILE_SIZE: u32 = 4;

// Scene-wide caps for the sparse SSBO layout. Each chain
// claims a (start, count) range into one of these flat arrays at
// commit time; the shader indexes via ``entries[chain_base + i]``
// instead of the legacy ``entries[chainIdx].inner[i]`` two-level
// pattern. Sizing math:
//   * MAX_TOTAL_PRIMS = 65 536 covers 1000 chains × 60 prims with
//     comfortable headroom (chain_50p baseline avg is 25 prims).
//   * MAX_TOTAL_MODIFIERS / _INSTRUCTIONS ≈ 2× MAX_TOTAL_PRIMS to
//     fit the worst-case modifier-fanout from PRISM / ARRAY scopes.
//   * MAX_TOTAL_MIRRORS sized for ~5 mirrors per chain on average.
//   * MAX_TOTAL_POLY_VERTS replaces the per-chain MAX_CURVE_VERTS
//     budget; 256 K vec4 covers 4 K mesh prims × 64-vert polygons.
pub const MAX_TOTAL_PRIMS: usize = 65_536;
pub const MAX_TOTAL_MODIFIERS: usize = 131_072;
pub const MAX_TOTAL_INSTRUCTIONS: usize = 131_072;

pub const MAX_TOTAL_MIRRORS: usize = 32_768;
pub const MAX_TOTAL_POLY_VERTS: usize = 262_144;

// ---------------------------------------------------------------------------
// Renderer-v4 additions. Additive only —
// none of the frozen wire integers above move. These size the v4 cull/binning
// + compute-settle paths. (The ESDL wire-envelope version that used to sit
// here lives in `formats.rs` — a version is not a limit.)
// ---------------------------------------------------------------------------

/// Per-tile shared-memory primitive cap for the COMPUTE settle marcher.
/// Sized in the schema but NOT YET consumed by any shader/runtime. 256 is the
/// schema DEFAULT; context.rs may negotiate a SMALLER runtime cap from device
/// shared-mem, never larger (open question). Still exported via
/// `PY_EXPORTED_LIMITS` and pinned by the parity golden.
pub const WG_PRIM_CAP: usize = 256;

/// VOI world-grid resolution per axis for the blend-inflated binning pass.
/// Reserved, not yet consumed (the VOI-grid binner was never built). 64 = a
/// 64³ cell grid. Exported to Python + pinned by parity, so kept.
pub const VOI_GRID_DIM: u32 = 64;

/// Size of the SDF instruction VM's register file.
///
/// The tape is a **register machine**, not a stack machine: each
/// value-producing op (`OP_EVAL_PRIM`, `OP_BOOLEAN`, …) writes an explicit
/// `dst` register and each combining op reads explicit `src_a`/`src_b`
/// registers (see [`crate::tape::InstructionEntry`]). The compiler's
/// Sethi-Ullman scheduler (evaluate the heavier subtree first) keeps the
/// live-register peak at the Strahler number of the boolean tree —
/// ⌈log₂N⌉+1 ≤ 9 for 256 prims, and just 2 for any *linear* chain however
/// deeply nested — for each object's FIRST fold; a later fold keeps the
/// accumulator live while it emits its target, so roughly sixteen levels of
/// nested non-first boolean targets can still exhaust the file (SR-4). The CPU
/// and GPU VMs size the SAME file at this value — there is no longer a
/// CPU-vs-GPU asymmetry (the old `MAX_EVAL_STACK_GPU = 8` is what silently
/// corrupted deeply nested renders). If a compiled tape ever needs more than
/// this the compiler **fails loud** rather than clamping: it marks the tape
/// truncated (`compile.rs::RegFile::alloc`) and the boundaries refuse it.
pub const MAX_EVAL_REGISTERS: usize = 16;

/// Point-stack depth for the SDF instruction VM. The point stack is folded
/// only by real SCOPE ops (mirror/array/twist/bend) + the BOOL_SCOPE
/// subtract-leaf bracket — NOT by booleans — so its depth tracks scope
/// nesting (shallow, ≤3–5 in practice), independent of boolean nesting.
/// Both VMs size the point stack at this value.
pub const MAX_POINT_STACK: usize = 16;

/// Legacy alias kept for parity with the recursive (non-VM) path in
/// `eas3l_sdf::evaluator`.
pub const MAX_BOOL_DEPTH: usize = 32;

/// The limits exported to Python — the canonical table behind the wheel's
/// runtime `eas3l_native.SCHEMA["LIMITS"]` dict (bindings `register_schema`
/// iterates this; there is deliberately no Python literal fallback).
/// Append-only; the Python side treats these names as a stable API. Two
/// deliberate removals so far: the register/SSA VM switch retired
/// `MAX_EVAL_STACK_CPU`/`MAX_EVAL_STACK_GPU` for
/// `MAX_EVAL_REGISTERS`/`MAX_POINT_STACK`, and `SCENE_IR_FORMAT_VERSION`
/// Bottom-row tolerance for a matrix that came from Blender.
///
/// Sources are f64 copies of Blender's f32 object matrices, which compose a
/// parent's `matrix_world`, the member's `matrix_parent_inverse` and its
/// `matrix_basis`. Blender inverts by cofactors in f32, so an inverse's
/// bottom-right entry is routinely a few ulps off 1.0 (`0.99999976` in user
/// scenes) and every parent level multiplies another such factor in. Blender
/// ignores the bottom row when it transforms points, so the drift carries no
/// authored meaning: canonicalize it to `(0, 0, 0, 1)` rather than refuse the
/// matrix — a refusal rejects the whole chain, which is how a Metal Moon
/// Child hierarchy lost its entire delta (2026-08-22). 1e-4 leaves ~800 f32
/// ulps of headroom for deep hierarchies while staying far below any
/// meaningful perspective row.
///
/// Lives here so every consumer shares ONE number: `eas3l_compile::frame`,
/// `eas3l_compile::instance`, `eas3l_sdf::evaluator::types` and the Python gates in
/// `engine/scene_delta.py` (which name it `_AFFINE_BOTTOM_ROW_TOL`). Never
/// ulp-gate a matrix Blender produced.
pub const AFFINE_BOTTOM_ROW_TOLERANCE: f64 = 1.0e-4;

/// moved to `eas3l_native.SCHEMA["FORMATS"]["ESDL_VERSION"]`
/// ([`crate::formats::PY_EXPORTED_FORMATS`]) — a version is not a limit.
///
/// The renderer-v4 entries (`WG_PRIM_CAP`, `VOI_GRID_DIM`) are APPENDED
/// after the frozen first-13 ("export only what Python reads").
pub const PY_EXPORTED_LIMITS: [(&str, usize); 16] = [
    ("MAX_PRIMITIVES", MAX_PRIMITIVES),
    ("MAX_MIRRORS", MAX_MIRRORS),
    ("MAX_MODIFIERS", MAX_MODIFIERS),
    ("MAX_INSTRUCTIONS", MAX_INSTRUCTIONS),
    ("MAX_CURVE_VERTS", MAX_CURVE_VERTS),
    ("MAX_CHAINS", MAX_CHAINS),
    ("MAX_SINGLES", MAX_SINGLES),
    ("MAX_CHAINS_PER_TILE", MAX_CHAINS_PER_TILE),
    ("MAX_SINGLES_PER_TILE", MAX_SINGLES_PER_TILE),
    ("TILE_SIZE_PIXELS", TILE_SIZE_PIXELS as usize),
    // The stack VM became a register VM. The old
    // MAX_EVAL_STACK_CPU/GPU names are retired; the single register-file
    // size replaces them in the exported limits (append-only API otherwise).
    ("MAX_EVAL_REGISTERS", MAX_EVAL_REGISTERS),
    ("MAX_POINT_STACK", MAX_POINT_STACK),
    ("MAX_BOOL_DEPTH", MAX_BOOL_DEPTH),
    ("WG_PRIM_CAP", WG_PRIM_CAP),
    ("VOI_GRID_DIM", VOI_GRID_DIM as usize),
    ("MAX_TEXT_ROWS", MAX_TEXT_ROWS),
];
