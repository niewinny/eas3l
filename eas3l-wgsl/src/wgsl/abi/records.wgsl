struct ModifierEntry {
    source_idx: i32,
    target_idx: i32,
    operation: i32,
    blend: f32,
    blend_profile: f32,
    blend_smooth: f32,
    modifier_type: i32,
    _pad: i32,
}

struct PrimParamEntry {
    halfExtents_profile: vec4<f32>,
    rounding: f32,
    chamferSmooth: f32,
    minScale: f32,
    shapeParam: f32,
    pType: i32,
    curveVertStart: i32,
    curveVertCount: i32,
    bevel: f32,
    bevelProfile: f32,
    bevelChamferSmooth: f32,
    materialID: i32,
    taper: f32,
}

struct PrimMirrorEntry {
    origin: vec4<f32>,
    axisX: vec4<f32>,
    axisY: vec4<f32>,
    axisZ: vec4<f32>,
    flags: i32,
    flipFlags: i32,
    blendRadius: f32,
    _pad5: i32,
}

struct InstructionEntry {
    // Field name `type` would collide with the WGSL reserved word;
    // renamed to `op_type` for the WGSL solid pipeline. CPU-side Rust
    // struct (`easel_schema::tape::InstructionEntry`) uses `op_type`
    // already so the byte layout stays identical.
    op_type: i32,
    idx: i32,
    blend: f32,
    profile: f32,
    smoothR: f32,
    _pad0: i32,
    aux1: f32,
    aux2: f32,
    // SSA register slots — the explicit dst/src
    // addresses the register VM (`vmWalk`) reads on every value-producing
    // / combining op.
    dst: i32,
    src_a: i32,
    src_b: i32,
    _pad6: i32,
}

struct MaterialEntry {
    color_alpha: vec4<f32>,
    color2_mode: vec4<f32>,
    mixRange: vec4<f32>,
    fieldParams: vec4<f32>,
    color3_stops: vec4<f32>,
    stopPositions: vec4<f32>,
    preOp: vec4<f32>,
    _pad1: vec4<f32>,
}
// One chain's material table: a vec4 per primitive (rgb = colour, w = the
// colour-blend reach), MAX_PRIMS rows so every primitive a chain can hold has
// its own, then the chain's Mix Shader overlay (`evalChainMaterial`).
struct MaterialArrayInner {
    prims: array<vec4<f32>, MAX_PRIMS>,
    mix: MaterialEntry,
}

struct PrimMetaEntry {
    bboxMin: vec4<f32>,
    bboxMax: vec4<f32>,
    modRange: vec4<f32>,
}
struct PrimMetaInner {
    entries: array<PrimMetaEntry, MAX_PRIMS>,
}
