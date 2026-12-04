//! The compiled SDF VM tape element — the SINGLE source of the wire format.
//!
//! `InstructionEntry` is the per-instruction record of the macro-op tape that
//! `eas3l_compile::compile` produces, `renderer` uploads to the chain-VM
//! SSBO, and `sdf` consumes on the CPU. It used to be byte-duplicated
//! in `scene/src/layout.rs` AND `renderer/src/layout.rs`; both now
//! re-export THIS definition so a wire-format change edits one place. The
//! std140 byte layout is frozen and cross-checked by
//! `renderer/tests/scene_builder_layout.rs`.
//!
//! The register slots (`dst/src_a/src_b`) make the tape nesting-independent —
//! a register machine; keeping the type here
//! means a wire change touches schema + the two VMs, not every crate.

use bytemuck::{Pod, Zeroable};

/// Instruction entry — 48 B. One element of the compiled macro-op VM tape.
///
/// `pad0` doubles as the `OP_BOOL_SCOPE` target prim index / `OP_EMBOSS` inner
/// profile class / `OP_LOFT` target-side slot index (stored as i32,
/// reinterpretable as float GPU-side via `intBitsToFloat` when needed). Field
/// order is frozen.
///
/// ## Register slots
///
/// The first 32 B (op_type..aux2) are the per-op payload. The trailing
/// `dst`/`src_a`/`src_b` are the SSA register addresses that make the tape
/// nesting-independent: a value-producing op (`OP_EVAL_PRIM`, `OP_BOOLEAN`,
/// `OP_HARD_BOOLEAN`, `OP_SOLIDIFY`, `OP_EMBOSS`) writes register `dst`; a
/// combining op reads `src_a`/`src_b`. The Strahler-scheduled compiler keeps the
/// live-register peak ≤ ⌈log2 N⌉+1 (≤9 for 256 prims) for a first fold, so the
/// register file (sized `MAX_EVAL_REGISTERS = 16` on BOTH VMs) overflows only
/// on deeply nested non-first boolean targets, which the compiler refuses as a
/// truncated tape — replacing the retired stack VM's depth==nesting coupling.
/// Both VMs
/// (`eas3l_sdf::evaluator::run_vm`, `texture_helpers/vm.wgsl::vmWalk`) read
/// these slots on every value-producing/combining op.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct InstructionEntry {
    pub op_type: i32,
    pub idx: i32,
    /// Blend payload; on a constructed tapered Box leaf, its slice scale at z=0.
    pub blend: f32,
    /// Blend profile; on a constructed tapered Box leaf, its axial scale slope.
    pub profile: f32,
    /// Blend smooth; on a constructed tapered Box leaf, the taper origin's first transverse coordinate.
    pub smooth: f32,
    /// OP_EVAL_PRIM: 1..3 marks an initial Box taper's local axis; 0 is an ordinary leaf.
    /// OP_PROFILE_LEAF: leaf ordinal. OP_PROFILE_COMBINE: owning primitive.
    pub pad0: i32,
    /// `OP_BOOLEAN`/`OP_HARD_BOOLEAN`: per-boolean `material_blend` multiplier
    /// (1.0 = colour seam follows the geometric seam). `OP_EMBOSS`: inner radius.
    /// `OP_TAPER`: 1 means the bare Box leaf constructs taper before rounding.
    /// A constructed Box leaf carries the second transverse origin coordinate.
    pub aux1: f32,
    /// `OP_EMBOSS`: inner chamfer smooth. A constructed Box leaf carries its
    /// conservative exterior sublevel gain, applied after its Taper scope.
    /// Other ops: unused.
    pub aux2: f32,
    /// SSA output register (value-producing ops).
    pub dst: i32,
    /// SSA input register A (combining ops).
    pub src_a: i32,
    /// SSA input register B (binary combining ops).
    pub src_b: i32,
    /// The spare word of the std140 vec4 (3×16 B) stride. `OP_EMBOSS`: colour
    /// flags ([`EMBOSS_EDGE_TOOL_COLOUR`]) — read by the SHADE walks only,
    /// never by a distance arm. Other ops: 0.
    pub _pad1: i32,
}

/// `OP_EMBOSS` colour flag (bit 0 of `InstructionEntry::_pad1`): the feature's
/// EDGE takes the tool's colour, mixed through the outer stage's blend
/// factor. The edge is the step between the base face and the part the depth
/// limit shapes (an engrave's floor, an emboss's top): the wall on the tool's
/// own surface and its two fillets. Clear (the default), the edge keeps the
/// base colour and only the floor / top is the tool's. WGSL reads the bit as
/// the literal `1` (`texture_helpers/vm.wgsl`, `ins._pad6`).
pub const EMBOSS_EDGE_TOOL_COLOUR: i32 = 1;
const _: () = assert!(std::mem::size_of::<InstructionEntry>() == 48);
