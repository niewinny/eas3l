// The resident
// mesh-grid pool sampler. A PRIM_MESH leaf's SDF is a baked signed-distance
// grid uploaded once (hash-keyed) into one flat pool of f16 PAIRS (two
// samples per u32 word — half the VRAM of the f32 pool it replaced);
// `evalBasePrim` calls
// `sampleMeshGrid(slot, localP)` with the slot the resident delta resolved
// from the prim's grid hash.
//
// LINE-FOR-LINE port of the CPU `MeshSdfGrid::sample`
// (armesher-core/src/mesh_sdf.rs) — vm_parity holds both to 1e-5 because
// the bake quantizes its samples to the same binary16 at construction
// (`schema::grid_f16`, `MeshSdfGrid::new`): cell-centered trilinear inside
// the safe box; outside it returns
// `max(|p-q|, border - |p-q|)` (q = p clamped to the safe box) — both terms
// sound lower bounds of the true distance, so sphere tracing never
// overshoots in the far field.
//
// This block is composed ONLY when the pipeline key's mesh_grid axis is on
// (a scene has uploaded at least one grid); every other composition gets a
// binding-free stub, so mesh-less scenes carry zero extra code/registers.

struct MeshGridMetaEntry {
    // xyz = grid origin in the PRIM-LOCAL (bbox-centered) frame, w = spacing.
    originSpacing: vec4<f32>,
    // xyz = dims (cells per axis), w = SAMPLE (f16) offset of this grid in
    // the pool — always even (grids start on a word boundary).
    dimsOffset: vec4<u32>,
}
struct MeshGridMetaBlock {
    entries: array<MeshGridMetaEntry, MESH_GRID_MAX_SLOTS>,
}
{{EASEL_MESH_GRID_BINDINGS}}
// Sample i lives in word i >> 1: the low half when i is even
// (`unpack2x16float(...).x` is the low 16 bits on every backend), the high
// half otherwise. `select` rather than a dynamic vector index keeps the
// HLSL/MSL translations trivial.
fn meshGridAt(i: u32) -> f32 {
    let pair = unpack2x16float(meshGridData[i >> 1u]);
    return select(pair.x, pair.y, (i & 1u) == 1u);
}

fn sampleMeshGrid(slot: i32, p: vec3<f32>) -> f32 {
    // Unresolved slot (grid not uploaded yet) → void, the CURVE-with-no-
    // buffer contract. The resident pack logs the miss.
    if (slot < 0 || slot >= i32(MESH_GRID_MAX_SLOTS)) {
        return 1e10;
    }
    let m = meshGridMeta.entries[slot];
    let spacing = m.originSpacing.w;
    if (spacing <= 0.0) {
        return 1e10; // empty slot sentinel
    }
    let origin = m.originSpacing.xyz;
    let dims = vec3<i32>(m.dimsOffset.xyz);
    let fd = vec3<f32>(m.dimsOffset.xyz);
    // Safe box: where all 8 trilinear taps exist (cell CENTERS span it).
    let lo = origin + vec3<f32>(0.5 * spacing);
    let hi = origin + (fd - vec3<f32>(0.5)) * spacing;
    let q = clamp(p, lo, hi);
    let dq = p - q;
    let outside = length(dq);

    // Cell-centered trilinear at q — sampleBrickFine's lattice math over the
    // flat pool (x-fastest, idx = (z*ny + y)*nx + x).
    let vox = (q - origin) / spacing - vec3<f32>(0.5);
    let c = clamp(vec3<i32>(floor(vox)), vec3<i32>(0), dims - vec3<i32>(2));
    let fr = clamp(vox - vec3<f32>(c), vec3<f32>(0.0), vec3<f32>(1.0));
    let nx = u32(dims.x);
    let ny = u32(dims.y);
    let base = m.dimsOffset.w;
    let x0 = u32(c.x);
    let y0 = u32(c.y);
    let z0 = u32(c.z);
    let row0 = base + (z0 * ny + y0) * nx + x0;
    let row1 = base + (z0 * ny + y0 + 1u) * nx + x0;
    let row2 = base + ((z0 + 1u) * ny + y0) * nx + x0;
    let row3 = base + ((z0 + 1u) * ny + y0 + 1u) * nx + x0;
    let c000 = meshGridAt(row0);
    let c100 = meshGridAt(row0 + 1u);
    let c010 = meshGridAt(row1);
    let c110 = meshGridAt(row1 + 1u);
    let c001 = meshGridAt(row2);
    let c101 = meshGridAt(row2 + 1u);
    let c011 = meshGridAt(row3);
    let c111 = meshGridAt(row3 + 1u);
    let c00 = mix(c000, c100, fr.x);
    let c10 = mix(c010, c110, fr.x);
    let c01 = mix(c001, c101, fr.x);
    let c11 = mix(c011, c111, fr.x);
    let border = mix(mix(c00, c10, fr.y), mix(c01, c11, fr.y), fr.z);

    if (outside == 0.0) {
        return border;
    }
    // Smooth monotone continuation (see mesh_sdf.rs sample()): continuous
    // at the face, strictly increasing outward (no emboss fold-back), and
    // a tight overestimate (the plain sum tunneled grazing rays).
    return sqrt(border * border + outside * outside);
}
