//! Field layouts and the default flat-buffer accessor contract.
//!
//! Resource declarations and addresses are provided by the consumer. Buffer
//! record layouts match `eas3l-schema` and the explicit GPU encoding boundary.

pub const WGSL_RECORD_DECLS: &str = concat!(include_str!("wgsl/abi/records.wgsl"), "\n");
pub const WGSL_FLAT_BUFFER_DECLS: &str = include_str!("wgsl/abi/flat_buffers.wgsl");
pub const WGSL_TABLE_BUFFER_DECLS: &str =
    concat!(include_str!("wgsl/abi/table_buffers.wgsl"), "\n");
pub const WGSL_DISPATCHERS: &str = include_str!("wgsl/abi/dispatchers.wgsl");
pub const WGSL_GET_INSTR_GLOBAL: &str = include_str!("wgsl/abi/instructions.wgsl");

pub const WGSL_QUERY_CHAIN: &str = include_str!("wgsl/abi/query_chain.wgsl");
pub const WGSL_QUERY_PRIMITIVE_COUNT: &str = include_str!("wgsl/abi/query_primitive_count.wgsl");
pub const WGSL_QUERY_ACTIVE_MASK: &str = include_str!("wgsl/abi/query_active_mask.wgsl");
pub const WGSL_QUERY_DIAGNOSTIC_KIND: &str = include_str!("wgsl/abi/query_diagnostic_kind.wgsl");
pub const WGSL_QUERY_MASK_SHIFT: &str = include_str!("wgsl/abi/query_mask_shift.wgsl");
pub const WGSL_QUERY_BASES: &str = include_str!("wgsl/abi/query_bases.wgsl");

/// Complete field query context; renderer-specific walk/pose state is absent.
pub const WGSL_QUERY_GLOBALS: &str = concat!(
    include_str!("wgsl/abi/query_chain.wgsl"),
    include_str!("wgsl/abi/query_primitive_count.wgsl"),
    include_str!("wgsl/abi/query_active_mask.wgsl"),
    include_str!("wgsl/abi/query_diagnostic_kind.wgsl"),
    include_str!("wgsl/abi/query_mask_shift.wgsl"),
    include_str!("wgsl/abi/query_bases.wgsl"),
);

use bytemuck::{Pod, Zeroable};

/// Per-chain primitive inverse matrices — 64 B × `MAX_PRIMITIVES` = 8 KB.
/// std140 byte layout pinned by `prim_matrix_entry_layout` in
/// `tests/scene_builder_layout.rs`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PrimMatrixEntry {
    pub flat_inv_matrix: [f32; 16],
}
const _: () = assert!(std::mem::size_of::<PrimMatrixEntry>() == 64);

/// Per-chain primitive parameters (rounding / bevel / type / curve range).
/// 64 B × `MAX_PRIMITIVES` = 8 KB.
/// std140 byte layout pinned by `prim_param_entry_layout` in
/// `tests/scene_builder_layout.rs`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PrimParamEntry {
    /// xyz=half_extents, w=profile (stored as f32).
    pub half_extents_profile: [f32; 4],
    pub rounding: f32,
    pub chamfer_smooth: f32,
    pub min_scale: f32,
    pub shape_param: f32,
    pub p_type: i32,
    pub curve_vert_start: i32,
    pub curve_vert_count: i32,
    pub bevel: f32,
    pub bevel_profile: f32,
    pub bevel_chamfer_smooth: f32,
    pub material_id: i32,
    /// The Field's taper (Chisel 6): 0 = straight sides, 1 = brought to a
    /// point at the top. Reserved for the taper-capable types; every prim
    /// carries 0 until a shape takes one. The slot was `curve_offset`
    /// (unused since the CURVE_REVOLVE polygon inset went, and before that
    /// ``_pad1``): same 4 bytes, same offset, so the struct and the wire
    /// keep their layout.
    pub taper: f32,
}
const _: () = assert!(std::mem::size_of::<PrimParamEntry>() == 64);

/// Instruction-level mirror entry — 80 B each, packed per-chain into the
/// dynamically-grown flat mirror SSBO (binding 31; the per-chain count is
/// capped by `MAX_MIRRORS` as a fail-loud sanity bound, not an allocation).
/// std140 byte layout pinned by `prim_mirror_entry_layout` in
/// `tests/scene_builder_layout.rs`.
///
/// The trailing 16 bytes are two i32 + one f32 + one i32 — kept as
/// separate named fields so the Rust side is self-documenting.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PrimMirrorEntry {
    /// xyz=origin, w=0.
    pub origin: [f32; 4],
    /// xyz=axis_x, w=0.
    pub axis_x: [f32; 4],
    /// xyz=axis_y, w=0.
    pub axis_y: [f32; 4],
    /// xyz=axis_z, w=0.
    pub axis_z: [f32; 4],
    pub flags: i32,
    pub flip_flags: i32,
    pub blend_radius: f32,
    pub _pad5: i32,
}
const _: () = assert!(std::mem::size_of::<PrimMirrorEntry>() == 80);

/// Modifier entry — 32 B each, packed per-chain into the dynamically-grown
/// flat modifier SSBO (binding 29; the per-chain count is capped by
/// `MAX_MODIFIERS` as a fail-loud sanity bound, not an allocation).
/// std140 byte layout pinned by `modifier_entry_layout` in
/// `tests/scene_builder_layout.rs`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ModifierEntry {
    pub source_idx: i32,
    pub target_idx: i32,
    pub operation: i32,
    pub blend: f32,
    pub blend_profile: f32,
    pub blend_smooth: f32,
    pub modifier_type: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<ModifierEntry>() == 32);

/// Instruction entry — 48 B (the SSA register-tape element),
/// single-sourced in `eas3l_schema::tape` and re-exported here (the
/// modularity hoist) so `chis3l_renderer::layout::InstructionEntry` and the
/// crate-root `chis3l_renderer::InstructionEntry` keep resolving. std140
/// byte layout pinned by `instruction_entry_layout` in
/// `tests/scene_builder_layout.rs`.
pub use eas3l_schema::tape::InstructionEntry;

/// One ``vec4`` slot in the curve-vertex UBO.  Curves pack 2 vec4s per
/// segment for 2D curves (depth / revolve), 4 vec4s per segment for 3D
/// tubes.  Python extracts the Bezier points (bpy-bound) and hands
/// Rust the already-packed slice — this type is the Rust-side view.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct CurveVert {
    pub data: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<CurveVert>() == 16);

/// Per-primitive metadata — world-space AABB + modifier range.
/// Previously carried in the shared ``primDataTex`` texture; promoted to
/// a chain-indexed SSBO so each chain reads its own data in the unified
/// draw path, which unblocks the ``OP_BOOL_SCOPE`` subtract-skip
/// optimisation across all chains in a frame.
///
/// 48 bytes per primitive (std140 vec4 alignment).  ``MAX_PRIMITIVES``
/// primitives per chain × ``MAX_CHAINS`` chains = 768 KB total.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PrimMetaEntry {
    /// xyz=bbox_min, w=pad.
    pub bbox_min: [f32; 4],
    /// xyz=bbox_max, w=pad.
    pub bbox_max: [f32; 4],
    /// x=mod_start, y=mod_count (stored as f32 for std140 parity with the
    /// old texture), zw=pad.
    pub mod_range: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<PrimMetaEntry>() == 48);

// One chain's material table (the WGSL `MaterialArrayInner` in
// shaders/decls.rs): a 16 B row per primitive — rgb colour, then the
// colour-blend reach — for all `MAX_PRIMITIVES`, then the chain's Mix Shader
// overlay as one 128 B `MaterialEntry` at `MATERIAL_MIX_OFFSET`.
pub const MATERIAL_PRIM_ROW_SIZE: u64 = 16;
pub const MATERIAL_MIX_OFFSET: u64 =
    eas3l_schema::limits::MAX_PRIMITIVES as u64 * MATERIAL_PRIM_ROW_SIZE;
pub const MATERIAL_UBO_SIZE: u64 = MATERIAL_MIX_OFFSET + 128;
