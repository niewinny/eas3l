
fn getPrimParamEntry(idx: i32) -> PrimParamEntry {
    return primParamsFlat.entries[chainPrimStart + u32(idx)];
}

fn getMirrorEntry(idx: i32) -> PrimMirrorEntry {
    return primMirrorsFlat.entries[chainMirrorStart + u32(idx)];
}

fn getCurveVert(idx: i32) -> vec4<f32> {
    return polyVertsFlat.verts[chainPolyVertStart + u32(idx)];
}
