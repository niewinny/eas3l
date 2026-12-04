struct PrimMatrixFlat {
    matrices: array<mat4x4<f32>>,
}
struct PrimParamFlat {
    entries: array<PrimParamEntry>,
}
struct ModifierFlat {
    entries: array<ModifierEntry>,
}
struct InstructionFlat {
    entries: array<InstructionEntry>,
}
struct PrimMirrorFlat {
    entries: array<PrimMirrorEntry>,
}
struct PolyVertsFlat {
    verts: array<vec4<f32>>,
}
