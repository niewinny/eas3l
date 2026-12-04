// [screw-axis:begin]
// Byte-mirror of sdf::primitives::screw: a threaded part with bevelled ends,
// two constant rows the host packs once (1/pitch, phase and 1/Lipschitz
// included). The root/helical min keeps this globally unit Lipschitz,
// including the axis; it never adds a VM or primitive walk.
fn sdScrew(p: vec3<f32>, halfExt: vec3<f32>, start: i32, count: i32) -> f32 {
    if (count != 2) { return 1e10; }
    let a = getCurveVert(start);
    let b = getCurveVert(start + 1);
    let core = a.x; let depth = a.y;
    let r = length(p.xy);
    var radial = r - core;
    // The root cylinder wins throughout this disk. Skipping atan2 also
    // avoids evaluating its indeterminate value at the axis itself.
    if (depth > 0.0 && r > core * 0.5) {
        let phase = p.z * a.z + a.w - atan2(p.y, p.x) / 6.283185307179586;
        let q = abs(phase - floor(phase + 0.5));
        let profile = u32(b.w);
        var h = 1.0 - 2.0 * q;
        if (profile == 1u) { h = clamp((0.375 - q) * 4.0, 0.0, 1.0); }
        else if (profile == 2u) { h = (1.0 + cos(6.283185307179586 * q)) * 0.5; }
        radial = min(radial, (r - core - depth * h) * b.z);
    }
    let z = abs(p.z);
    let d = max(max(radial, z - b.x), (r + z - b.y) * 0.7071067811865476);
    return max(d, sdBox(p, halfExt, 0.0, 0.0, 0.0));
}
// [screw-axis:end]
