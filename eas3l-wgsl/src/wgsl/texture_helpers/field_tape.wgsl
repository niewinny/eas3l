// [field-tape:begin]
// The host sets this once for an admitted chain, before its first query.
// A new tape cannot borrow coordinate-sensitive legacy skip/mask proofs.
var<private> fieldTapeOn: bool = false;

// An analytic primitive may have no direction at its centre/medial axis.
// In particular normalize(0) is indeterminate. The existing FD/ray fallback
// owns those cases; an indeterminate vector cannot be labelled exact.
// [analytic-normals:begin]
fn vmFieldPrimitiveNormalDefined(kind: i32, p: vec3<f32>, half: vec3<f32>) -> bool {
    var vector = p;
    if (kind == i32(PRIM_SPHERE)) {
        vector = p;
    } else if (kind == i32(PRIM_CAPSULE)) {
        let h = max(half.z - min(half.x, half.y), 0.0);
        vector.z = p.z - clamp(p.z, -h, h);
    } else if (kind == i32(PRIM_TORUS)) {
        let outer = min(half.x, half.z);
        let major = outer - min(half.y, outer * 0.5);
        let radial = length(p.xz);
        // The existing torus normal explicitly uses (1,q.y,0) here.
        if (radial <= 0.0001) { return true; }
        vector = vec3<f32>(radial - major, p.y, 0.0);
    } else {
        return true;
    }
    // Refuse the zero/subnormal squared vector before normalize is invoked,
    // so portable fallback does not depend on normalize(0)'s backend value.
    return dot(vector, vector) >= bitcast<f32>(0x00800000u);
}

fn vmFieldUsableNormal(value: vec3<f32>, minimum: f32) -> bool {
    let square = dot(value, value);
    return square > minimum && square <= bitcast<f32>(0x7f7fffffu);
}
// [analytic-normals:end]
// [field-tape:end]

// [field-union-n:begin]
// The 16-input tape join is independent of legacy Array-neighbor folding.
struct VmFieldProjection {
    value: f32,
    minimum: f32,
    threshold: f32,
    active_count: u32,
    first: u32,
}

fn vmFieldSelector(ins: InstructionEntry, index: u32) -> i32 {
    let word = select(bitcast<u32>(ins._pad0), bitcast<u32>(ins._pad6), index >= 8u);
    return i32((word >> (4u * (index & 7u))) & 15u);
}

fn vmFieldProject(inputs: array<f32, 16>, count: u32, width: f32) -> VmFieldProjection {
    var values = inputs;
    var out: VmFieldProjection;
    // Keep hard scalar bits independently from first-tie metadata. In
    // particular the CPU min fold preserves the last equal signed zero.
    var minimumBits = bitcast<u32>(values[0]);
    out.first = 0u;
    for (var i = 1u; i < count; i = i + 1u) {
        let minimum = bitcast<f32>(minimumBits);
        if (values[i] < minimum) { out.first = i; }
        if (values[i] <= minimum) { minimumBits = bitcast<u32>(values[i]); }
    }
    out.minimum = bitcast<f32>(minimumBits);
    out.value = out.minimum;
    out.threshold = 0.0;
    out.active_count = 1u;
    if (count < 2u || width < bitcast<f32>(0x38d1b717u)) { return out; }
    var threshold = width;
    var previous = 0u;
    for (var round = 0u; round < count; round = round + 1u) {
        var sum = 0.0;
        var active_count = 0u;
        for (var i = 0u; i < count; i = i + 1u) {
            let delta = values[i] - out.minimum;
            if (delta < threshold) { sum = sum + delta; active_count = active_count + 1u; }
        }
        if (active_count == previous) { break; }
        previous = active_count;
        threshold = (width + sum) / f32(active_count);
    }
    if (previous <= 1u) { return out; }
    var squares = 0.0;
    for (var i = 0u; i < count; i = i + 1u) {
        let weight = max(threshold - (values[i] - out.minimum), 0.0);
        squares = squares + weight * weight;
    }
    out.threshold = threshold;
    out.active_count = previous;
    out.value = out.minimum + (threshold - 0.5 * width - squares / (2.0 * width));
    return out;
}
// [field-union-n:end]

// [field-frame:begin]
fn vmFieldRotation(entry: PrimMirrorEntry) -> mat3x3<f32> {
    return mat3x3<f32>(entry.axisX.xyz, entry.axisY.xyz, entry.axisZ.xyz);
}

// Separate from semantic w: a conservative marcher certificate for the
// actual quantized query map, including its representational stretch.
fn vmFieldFrameSafety(entry: PrimMirrorEntry) -> f32 {
    let rotation = vmFieldRotation(entry);
    var permutation = true;
    var used = 0u;
    for (var c = 0u; c < 3u; c = c + 1u) {
        var column = 0u;
        for (var r = 0u; r < 3u; r = r + 1u) {
            let value = abs(rotation[c][r]);
            if (value == 1.0) { column = column | (1u << r); }
            else if (value != 0.0) { permutation = false; }
        }
        if (countOneBits(column) != 1u || (used & column) != 0u) { permutation = false; }
        used = used | column;
    }
    if (permutation) { return 1.0; }
    let gram = transpose(rotation) * rotation;
    let rowSums = abs(gram[0]) + abs(gram[1]) + abs(gram[2]);
    // Dot, sum, sqrt and reciprocal rounding are covered by the explicit
    // margin; the last next-down keeps a product from rounding upward.
    let bound = max(1.0, max(rowSums.x, max(rowSums.y, rowSums.z))) * (1.0 + 16.0 * 0x1p-23);
    let factor = 1.0 / sqrt(bound);
    return bitcast<f32>(bitcast<u32>(factor) - 1u);
}

fn vmFieldSafetyProduct(a: f32, b: f32) -> f32 {
    if (a == 1.0) { return b; }
    if (b == 1.0) { return a; }
    return bitcast<f32>(bitcast<u32>(a * b) - 1u);
}

// [analytic-normals:begin]
// OWNER retains a single occurrence index per live value. Reconstruct only
// that occurrence's rigid path, without another field/primitive evaluation.
fn vmFieldOwnerFrame(occurrence: i32) -> mat3x3<f32> {
    var slots: array<i32, MAX_POINT_STACK>;
    var depth = 0;
    for (var at = 0; at < occurrence; at = at + 1) {
        let ins = getInstructionEntry(at);
        if (ins.op_type == i32(OP_FRAME_ENTER)) {
            slots[depth] = ins.idx;
            depth = depth + 1;
        } else if (ins.op_type == i32(OP_FRAME_EXIT)) {
            depth = depth - 1;
        }
    }
    var rotation = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    for (var i = 0; i < depth; i = i + 1) {
        rotation = rotation * vmFieldRotation(getMirrorEntry(slots[i]));
    }
    return rotation;
}
// [analytic-normals:end]
// [field-frame:end]
