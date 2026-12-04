//! Portable numeric records, without GPU byte-layout or Pod contracts.
pub use eas3l_schema::tape::InstructionEntry;

/// Portable scope numeric payload before device lowering.
/// Existing scalar lanes and overloaded bit payloads remain unchanged.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ScopeSlot {
    /// xyz origin or overloaded numeric payload; w preserves its exact bits.
    pub origin: [f32; 4],
    /// X frame/payload lanes, including overloaded w.
    pub axis_x: [f32; 4],
    /// Y frame/payload lanes, including overloaded w.
    pub axis_y: [f32; 4],
    /// Z frame/payload lanes, including overloaded w.
    pub axis_z: [f32; 4],
    pub flags: i32,
    pub flip_flags: i32,
    pub blend_radius: f32,
    pub _pad5: i32,
}

/// One portable curve field row. Per-type numeric encoding
/// (CURVE 3 vec4/vtx + header; TUBE 4 vec4/seg; REVOLVE 1 vec4/vtx).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct CurveSample {
    pub data: [f32; 4],
}

/// Transitional source name for the same plain scope value.
pub type PrimMirrorEntry = ScopeSlot;
/// Transitional source name for the same plain curve value.
pub type CurveVert = CurveSample;
