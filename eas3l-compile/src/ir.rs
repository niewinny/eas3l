//! Compiled geometry, resident caches and derived spatial policy.
use crate::bounds::{Aabb32, BoundQuality, ChainBounds};
use crate::local::LocalShadow;
use crate::profile::{ProfileCombineBinding, ProfileError, ProfilePlan};
mod scope;
pub use eas3l_model::ir::*;
pub use eas3l_model::layout::{CurveVert, InstructionEntry, PrimMirrorEntry};
use eas3l_model::RawModifier;
pub use scope::{ScopeEntry, ScopeKind};
use std::collections::HashMap;
use std::sync::Arc;

/// `CHISEL_EXPR_BOUNDS=0`: chains present their loose `fallback_output`
/// instead of the expression output box. Only the exact value `0` counts.
/// A fresh read on every call; per-chain callers read it once per pass and
/// hand it to [`ChainIR::output_bbox_with`].
#[must_use]
pub fn expr_bounds_fallback() -> bool {
    std::env::var_os("CHISEL_EXPR_BOUNDS").is_some_and(|v| v == std::ffi::OsStr::new("0"))
}

/// Whether `CHISEL_PER_PRIM_INFLUENCE` allows per-primitive influence
/// culling: anything but the exact value `0`. A fresh read on every call;
/// per-chain callers read it once per pass and hand it to
/// [`ChainIR::influence_culling_with`].
#[must_use]
pub fn per_prim_influence_allowed() -> bool {
    std::env::var_os("CHISEL_PER_PRIM_INFLUENCE").is_none_or(|v| v != std::ffi::OsStr::new("0"))
}

/// One primitive as the IR holds it after transform/bbox.
#[derive(Clone, Debug, PartialEq)]
pub struct PrimIR {
    pub obj: ObjectId,
    pub inv_matrix: [f32; 16], // column-major; bbox-center pre-translate baked in
    pub prim_type: u32,        // PRIMITIVE_TYPES 0..11
    pub rounding: f32,
    pub profile: f32, // L-norm class 0..4
    pub chamfer_smooth: f32,
    pub shape_param: f32,
    pub bevel: f32,
    pub bevel_profile: f32,
    pub bevel_chamfer_smooth: f32,
    pub half_extents: [f32; 3],
    pub bbox_min: [f32; 3], // world AABB (abs-of-rotation-cols), DERIVED in transform.rs
    pub bbox_max: [f32; 3],
    pub min_scale: f32, // min world scale
    /// Conservative fidelity of the evaluated field against Euclidean world
    /// distance outside `bbox_min/max`:
    ///
    /// `eval(p) >= dist_fidelity * distance(p, bbox)`.
    ///
    /// Derived in `transform.rs` as the scalar actually applied to the local
    /// field (`min_scale`) divided by the effective transform's maximum
    /// singular value. `0` means the transform is singular/non-finite and no
    /// finite field-unit → world-unit culling expansion may be assumed.
    pub dist_fidelity: f32,
    pub curve_cyclic: bool,
    pub curve_vert_start: u32,
    pub curve_vert_count: u32,
    /// The Field's taper (0 = straight sides, 1 = pointed at the top) of a
    /// taper-capable prim; 0 on every other one. The wire slot that was
    /// `curve_offset`.
    pub taper: f32,
    pub material_color: [f32; 3],
    pub material_blend: f32,
    pub material_mix: f32,
    pub curve_plane_matrix: Option<[f32; 16]>, // None = identity (flat 2D CCW)
    pub grid: MeshGridRef,                     // PRIM_MESH metadata (v9)
}

/// A compiler-proved extended field result, never an untrusted DTO flag.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum CompiledOutputKind {
    #[default]
    Field,
    KnownEmpty,
}

/// One chain (a base object + everything its modifier stack pulls in).
#[derive(Clone, Debug, PartialEq)]
pub struct ChainIR {
    pub base: ObjectId,
    /// Chain vs Standalone, carried from `RawChainDelta.kind`.
    /// Carried on the wire for protocol compatibility (ESDL serialises it as a
    /// u32 kind field). The former occupancy bake that used this to skip
    /// Standalone chains was removed with resident_occupancy.rs.
    pub kind: ChainKind,
    pub prims: Vec<PrimIR>,
    pub modifiers: Vec<RawModifier>,
    pub modifier_ranges: Vec<(usize, usize)>,
    pub instructions: Vec<InstructionEntry>,
    pub output_kind: CompiledOutputKind,
    /// Source-indexed immutable numeric plans. Empty for ordinary chains.
    pub profile_plans: Vec<Option<Arc<ProfilePlan>>>,
    /// Source-indexed semantic f64 inverses, before GPU narrowing.
    pub profile_owner_inverses: Vec<Option<[f64; 16]>>,
    pub profile_combine_bindings: Vec<ProfileCombineBinding>,
    /// Preserved even when a complete expression reduces to KnownEmpty.
    pub profile_error: Option<ProfileError>,
    /// The compiler's GPU mirror-slot table (binding 31, 80-byte
    /// `PrimMirrorEntry` stream). Retained from the ONE
    /// `compile_instructions` run in `build_chain` so the GPU commit and
    /// the occupancy bake never re-run the compiler per chain per frame
    /// just to recover it.
    pub mirror_slots: Vec<PrimMirrorEntry>,
    pub scopes: Vec<ScopeEntry>, // == instruction_mirrors, outermost-first
    pub bbox_min: [f32; 3],      // chain AABB AFTER expansion
    pub bbox_max: [f32; 3],
    /// Expression-aware core/output/influence bounds derived from the
    /// canonical tape. During the shadow/migration phase `bbox_min/max` remain
    /// the active legacy consumer fields; consumers move to this authority in
    /// explicit increments.
    pub bounds: ChainBounds,
    pub curve_verts: Vec<CurveVert>,
    pub object_names: Vec<ObjectId>, // for dirty intersection (ids, not names)
    pub content_hash: u64,           // dirty-skip key (Python-supplied)
    pub mix: Option<MixField>,       // base-material Mix-Shader overlay
    /// The tape compile overflowed `MAX_INSTRUCTIONS` and stopped early
    /// (`compile::compile_instructions`' truncation flag). The tape is a
    /// well-formed PREFIX of the chain but not the chain itself — consumers
    /// must fail loud (the PyO3 boundary raises `ArmesherError`), never
    /// render it.
    pub truncated: bool,
    /// Invalid curve source geometry or an exceeded complete row budget.
    /// Every publication and CPU evaluator must reject this candidate.
    pub curve_error: Option<String>,
    /// Compiler-reported peak live SDF registers for `instructions`
    /// (`compile::CompiledTape::reg_peak` — the Sethi-Ullman/Strahler bound;
    /// 1 for a standalone's length-1 tape). The renderer maxes this over the
    /// resident scene to pick the smallest register-rung pipeline that
    /// executes every tape byte-identically.
    pub reg_peak: u32,
    /// Compiler-reported peak point-stack depth (incl. slot 0) for
    /// `instructions` (`compile::CompiledTape::pt_peak`).
    pub pt_peak: u32,
    /// LOCAL migration shadow. Source builds leave the active fields
    /// above in world space until `local::activate_local_geometry` promotes the
    /// complete spatial representation atomically. `None` marks a manual
    /// fixture or a primitive-patched stale shadow.
    pub local_shadow: Option<LocalShadow>,
}

impl ChainIR {
    /// Semantic profile inverse table matching the currently active renderer
    /// coordinate lanes. An inert LOCAL shadow does not replace WORLD authority.
    /// Consumers still validate alignment and numeric admission separately.
    pub fn active_profile_owner_inverses(&self) -> &[Option<[f64; 16]>] {
        if let Some(LocalShadow::Built(local)) = &self.local_shadow {
            if local.active {
                return &local.profile_owner_inverses;
            }
        }
        &self.profile_owner_inverses
    }

    /// Optional finite surface support. KnownEmpty is distinct from a point box.
    #[must_use]
    pub fn surface_bbox(&self) -> Option<Aabb32> {
        (self.output_kind == CompiledOutputKind::Field).then(|| self.output_bbox())
    }

    /// [`Self::surface_bbox`] with the `CHISEL_EXPR_BOUNDS` arm read by the
    /// caller ([`expr_bounds_fallback`]).
    #[must_use]
    pub fn surface_bbox_with(&self, fallback: bool) -> Option<Aabb32> {
        (self.output_kind == CompiledOutputKind::Field).then(|| self.output_bbox_with(fallback))
    }

    /// Final non-positive field support. Source-built chains use the
    /// expression analyzer; manually-constructed compatibility fixtures fall
    /// back to the legacy alias fields. `CHISEL_EXPR_BOUNDS=0` selects the
    /// loose `fallback_output` instead — only the exact value `0`; `off` /
    /// `false` / `no` do not count (the same rule in `scene_build.rs` and
    /// `local.rs`, which must agree).
    ///
    /// Reads the switch on every call. A caller that asks per chain reads
    /// [`expr_bounds_fallback`] once and calls [`Self::output_bbox_with`].
    #[must_use]
    pub fn output_bbox(&self) -> Aabb32 {
        self.output_bbox_with(expr_bounds_fallback())
    }

    /// [`Self::output_bbox`] with the `CHISEL_EXPR_BOUNDS` arm passed in.
    #[must_use]
    pub fn output_bbox_with(&self, fallback: bool) -> Aabb32 {
        assert!(
            self.output_kind == CompiledOutputKind::Field,
            "KnownEmpty has no output bbox; use surface_bbox"
        );
        if self.bounds.quality == BoundQuality::ExactRules {
            if fallback {
                self.bounds.fallback_output
            } else {
                self.bounds.output
            }
        } else {
            Aabb32 {
                min: self.bbox_min,
                max: self.bbox_max,
            }
        }
    }

    /// Proven world-space influence of one primitive over all of its tape
    /// occurrences. `None` means the optimization must remain all-active.
    #[must_use]
    pub fn prim_influence_bbox(&self, prim_idx: usize) -> Option<Aabb32> {
        (self.bounds.quality == BoundQuality::ExactRules)
            .then(|| {
                self.bounds
                    .per_prim_influence
                    .get(prim_idx)
                    .copied()
                    .flatten()
            })
            .flatten()
    }

    /// Whether path-specific primitive/eval kills are fully proven for this
    /// chain and not disabled by the exact-but-slower diagnostic arm,
    /// `CHISEL_PER_PRIM_INFLUENCE=0` — only the exact value `0`; `off` /
    /// `false` / `no` do not count (the bindings' evaluator reads it the same
    /// way and must agree).
    ///
    /// Reads the switch on every call. A caller that asks per chain reads
    /// [`per_prim_influence_allowed`] once and calls
    /// [`Self::influence_culling_with`].
    #[must_use]
    pub fn influence_culling_enabled(&self) -> bool {
        self.influence_culling_with(per_prim_influence_allowed())
    }

    /// [`Self::influence_culling_enabled`] with the `CHISEL_PER_PRIM_INFLUENCE`
    /// arm passed in.
    #[must_use]
    pub fn influence_culling_with(&self, allowed: bool) -> bool {
        self.output_kind == CompiledOutputKind::Field
            && self.profile_plans.is_empty()
            && self.bounds.occurrences.is_empty()
            && self.bounds.quality == BoundQuality::ExactRules
            && allowed
            && self.bounds.per_prim_influence.len() == self.prims.len()
            && self.bounds.per_prim_influence.iter().all(Option::is_some)
    }

    /// Per-chain cap validation — the fail-loud counterpart of the
    /// [`ChainIR::truncated`] tape flag for the OTHER per-chain limits.
    /// Returns a human-readable violation (naming the cap and the base
    /// object, mirroring the truncation error wording) when the chain's
    /// element counts exceed `MAX_PRIMITIVES` / `MAX_MODIFIERS` /
    /// `MAX_MIRRORS`. The PyO3 boundaries raise `ArmesherError` from this
    /// instead of letting an over-cap chain reach the GPU commit, where the
    /// dense `prim_meta` SSBO (stride `MAX_PRIMITIVES × 48 B` per chain
    /// slot — `upload.rs::upload_prim_meta`) would otherwise silently CLAMP
    /// the surplus prims' metadata — the same silent-corruption class the
    /// old silent tape truncation was.
    ///
    /// Complete curve output is checked before packing into the chain. A
    /// refusal is retained in `curve_error`; accepted rows are never coarsened
    /// or truncated to fit the remaining budget.
    #[must_use]
    pub fn cap_violation(&self) -> Option<String> {
        use eas3l_schema::limits::{MAX_MIRRORS, MAX_MODIFIERS, MAX_PRIMITIVES};
        if let Some(error) = &self.profile_error {
            return Some(format!(
                "chain for base object id {} has invalid profile source: {error}",
                self.base.0
            ));
        }
        if let Some(error) = &self.curve_error {
            return Some(format!(
                "chain for base object id {} has invalid curve source: {error}",
                self.base.0
            ));
        }
        let over = |what: &str, n: usize, cap_name: &str, cap: usize| {
            format!(
                "chain for base object id {} exceeds {cap_name} ({cap}): {n} {what} — \
                 the scene is too complex for one chain; split the modifier stack \
                 or reduce its element count (refusing to silently drop chain \
                 elements)",
                self.base.0,
            )
        };
        if self.prims.len() > MAX_PRIMITIVES {
            return Some(over(
                "primitives",
                self.prims.len(),
                "MAX_PRIMITIVES",
                MAX_PRIMITIVES,
            ));
        }
        if self.modifiers.len() > MAX_MODIFIERS {
            return Some(over(
                "modifiers",
                self.modifiers.len(),
                "MAX_MODIFIERS",
                MAX_MODIFIERS,
            ));
        }
        if self.mirror_slots.len() > MAX_MIRRORS {
            return Some(over(
                "mirror/array/deform scope slots",
                self.mirror_slots.len(),
                "MAX_MIRRORS",
                MAX_MIRRORS,
            ));
        }
        if self.output_kind == CompiledOutputKind::KnownEmpty {
            if self.truncated
                || !self.instructions.is_empty()
                || self.reg_peak != 0
                || !self.mirror_slots.is_empty()
                || !self.scopes.is_empty()
                || !self.profile_combine_bindings.is_empty()
            {
                return Some("KnownEmpty must retain a complete non-executable tape result".into());
            }
            return None;
        }
        if self.bounds.quality == BoundQuality::Invalid {
            return Some(format!(
                "chain for base object id {} has no provably finite expression bound: {} — \
                 refusing to render or mesh with a potentially clipping spatial domain",
                self.base.0,
                self.bounds
                    .stats
                    .invalid_reason
                    .unwrap_or("unknown bounds-analysis failure"),
            ));
        }
        None
    }
}

/// The resident scene model (lives in renderer's Renderer; built/patched
/// once per edit).
///
/// Slots are shared COPY-ON-WRITE: cloning a `SceneIR` (the staged candidate
/// [`crate::stage_scene_delta`] builds beside the published scene) copies one
/// pointer per slot instead of every chain, and a writer takes
/// `Arc::make_mut(&mut ir.chains[slot])`, which deep-copies that ONE chain
/// only while another scene still shares it.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct SceneIR {
    pub chains: Vec<Arc<ChainIR>>,
    index: HashMap<ObjectId, usize>, // base obj → chains[] slot, stable
    free_slots: Vec<usize>,          // reclaimed slots (free-list)
    /// Per-slot immutable-topology certificate for primitive value patches.
    /// Rebuilt only by `put` (full/upsert) and cleared by `remove`; primitive
    /// patches cannot change it. This turns the final native topology proof
    /// into one indexed lookup on every drag sample. Shared like the chains.
    pub(crate) primitive_patch_topology: Vec<Option<Arc<crate::PrimitivePatchTopology>>>,
    pub epoch: u64, // resync generation
}

impl SceneIR {
    /// Slot of a base object's chain, if resident.
    #[must_use]
    pub fn slot_of(&self, base: ObjectId) -> Option<usize> {
        self.index.get(&base).copied()
    }

    /// The chain for a base object, if resident.
    #[must_use]
    pub fn chain(&self, base: ObjectId) -> Option<&ChainIR> {
        self.slot_of(base).map(|s| &*self.chains[s])
    }

    pub(crate) fn primitive_patch_topology(
        &self,
        slot: usize,
    ) -> Option<&crate::PrimitivePatchTopology> {
        self.primitive_patch_topology.get(slot)?.as_deref()
    }
}

/// Which chain slots changed. Consumed by `renderer/resident.rs` to bound
/// the flat-SSBO scatter-write (G5).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DirtyRanges {
    pub chains: Vec<usize>,
}

impl SceneIR {
    pub(crate) fn alloc_slot(&mut self, base: ObjectId) -> usize {
        if let Some(&s) = self.index.get(&base) {
            return s;
        }
        let slot = if let Some(s) = self.free_slots.pop() {
            s
        } else {
            self.chains.push(Arc::new(ChainIR::empty(base)));
            self.primitive_patch_topology.push(None);
            self.chains.len() - 1
        };
        self.index.insert(base, slot);
        slot
    }

    pub(crate) fn remove(&mut self, base: ObjectId) -> Option<usize> {
        if let Some(slot) = self.index.remove(&base) {
            // Mark the slot reusable; keep the Vec stable (no shift → no
            // aliasing of other chains' slots).
            self.chains[slot] = Arc::new(ChainIR::empty(ObjectId(u32::MAX)));
            self.primitive_patch_topology[slot] = None;
            self.free_slots.push(slot);
            Some(slot)
        } else {
            None
        }
    }

    pub(crate) fn put(&mut self, slot: usize, chain: ChainIR) {
        self.primitive_patch_topology[slot] = crate::primitive_patch_topology(&chain).map(Arc::new);
        self.chains[slot] = Arc::new(chain);
    }
}

impl ChainIR {
    fn empty(base: ObjectId) -> Self {
        ChainIR {
            base,
            kind: ChainKind::Standalone,
            prims: Vec::new(),
            modifiers: Vec::new(),
            modifier_ranges: Vec::new(),
            instructions: Vec::new(),
            output_kind: CompiledOutputKind::Field,
            profile_plans: vec![],
            profile_owner_inverses: vec![],
            profile_combine_bindings: vec![],
            profile_error: None,
            mirror_slots: Vec::new(),
            scopes: Vec::new(),
            bbox_min: [0.0; 3],
            bbox_max: [0.0; 3],
            bounds: ChainBounds::default(),
            curve_verts: Vec::new(),
            object_names: Vec::new(),
            content_hash: 0,
            mix: None,
            truncated: false,
            curve_error: None,
            reg_peak: 0,
            pt_peak: 0,
            local_shadow: None,
        }
    }
}
