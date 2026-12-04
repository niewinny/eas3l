use super::*;

/// Rounded-polygon buffer for the axis-aligned square `[-s,s]^2` with a
/// uniform 90deg corner fillet of radius `r` (mirrors what
/// `build_rounded_polygon_buffer_profiled` emits for this shape). Layout: header +
/// 3 slots per CCW vertex.
pub(super) fn round_box_buf(s: f64, r: f64) -> Vec<[f64; 4]> {
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let a = s - r;
    vec![
        [4.0, 0.0, 0.0, 0.0],
        // V0 (s,s): Tprev=(s,a) Tnext=(a,s) O=(a,a) amd=(h,h)
        [s, a, a, s],
        [a, a, r, 1.0],
        [h, h, h, 1.0],
        // V1 (-s,s): Tprev=(-a,s) Tnext=(-s,a) O=(-a,a) amd=(-h,h)
        [-a, s, -s, a],
        [-a, a, r, 1.0],
        [-h, h, h, 1.0],
        // V2 (-s,-s): Tprev=(-s,-a) Tnext=(-a,-s) O=(-a,-a) amd=(-h,-h)
        [-s, -a, -a, -s],
        [-a, -a, r, 1.0],
        [-h, -h, h, 1.0],
        // V3 (s,-s): Tprev=(a,-s) Tnext=(s,-a) O=(a,-a) amd=(h,-h)
        [a, -s, s, -a],
        [a, -a, r, 1.0],
        [h, -h, h, 1.0],
    ]
}

/// CW twin of `round_box_buf` — the same fillets traversed CLOCKWISE (V0, V3,
/// V2, V1: Tprev/Tnext swap roles, reflexSign = -1), exactly how
/// `text_faces_buffer` packs a counter (hole).
fn round_box_buf_cw(s: f64, r: f64) -> Vec<[f64; 4]> {
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let a = s - r;
    vec![
        [4.0, 0.0, 0.0, 0.0],
        // V0 (s,s): Tprev=(a,s) Tnext=(s,a) O=(a,a) amd=(h,h)
        [a, s, s, a],
        [a, a, r, -1.0],
        [h, h, h, 1.0],
        // V3 (s,-s): Tprev=(s,-a) Tnext=(a,-s) O=(a,-a) amd=(h,-h)
        [s, -a, a, -s],
        [a, -a, r, -1.0],
        [h, -h, h, 1.0],
        // V2 (-s,-s): Tprev=(-a,-s) Tnext=(-s,-a) O=(-a,-a) amd=(-h,-h)
        [-a, -s, -s, -a],
        [-a, -a, r, -1.0],
        [-h, -h, h, 1.0],
        // V1 (-s,s): Tprev=(-s,a) Tnext=(-a,s) O=(-a,a) amd=(-h,h)
        [-s, a, -a, s],
        [-a, a, r, -1.0],
        [-h, h, h, 1.0],
    ]
}

/// Translate a packed single-contour buffer along X (position lanes only).
fn shift_x(buf: &[[f64; 4]], dx: f64) -> Vec<[f64; 4]> {
    let mut out = buf.to_vec();
    let n = out[0][0] as usize;
    for i in 0..n {
        out[1 + 3 * i][0] += dx;
        out[1 + 3 * i][2] += dx;
        out[2 + 3 * i][0] += dx;
    }
    out
}

/// Stamp a `(n, cx, cy, r)` bounding-circle header on a single-contour buffer.
fn with_circle(mut buf: Vec<[f64; 4]>, cx: f64, cy: f64, r: f64) -> Vec<[f64; 4]> {
    buf[0] = [buf[0][0], cx, cy, r];
    buf
}

fn sample_grid(n: usize, lo: f64, hi: f64) -> Vec<[f64; 2]> {
    let mut v = Vec::with_capacity(n * n);
    for iy in 0..n {
        for ix in 0..n {
            v.push([
                lo + (hi - lo) * ix as f64 / (n - 1) as f64,
                lo + (hi - lo) * iy as f64 / (n - 1) as f64,
            ]);
        }
    }
    v
}

/// IQ analytic rounded box (half-extents `b`, corner radius `r`), centred.
fn sd_round_box(p: [f64; 2], b: [f64; 2], r: f64) -> f64 {
    let qx = p[0].abs() - b[0];
    let qy = p[1].abs() - b[1];
    let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
    let inside = qx.max(qy).min(0.0);
    outside + inside - r
}

/// The rounded-polygon SDF of a filleted square must equal IQ's analytic
/// rounded box (arcs land at centres (+-0.7,+-0.7), radius 0.3).
#[test]
fn rounded_square_matches_iq_round_box() {
    let data = round_box_buf(1.0, 0.3);
    let n = 61;
    let mut max_err = 0.0_f64;
    for iy in 0..n {
        for ix in 0..n {
            let x = -2.0 + 4.0 * ix as f64 / (n - 1) as f64;
            let y = -2.0 + 4.0 * iy as f64 / (n - 1) as f64;
            let f = sd_curve_faces_2d([x, y], &data);
            let g = sd_round_box([x, y], [0.7, 0.7], 0.3);
            max_err = max_err.max((f - g).abs());
        }
    }
    assert!(
        max_err < 1e-4,
        "rounded square vs IQ sdRoundBox err={max_err}"
    );
}

/// A square whose corner radius == half-edge (round_box_buf(1,1)) collapses
/// every arc to the SAME circle centred at the origin -> the SDF must be the
/// unit circle (a cylinder profile). Exercises the all-arcs-meet / winding
/// path that a real circle curve hits.
#[test]
fn circumscribed_square_is_circle() {
    let data = round_box_buf(1.0, 1.0);
    let n = 96;
    let mut max_err = 0.0_f64;
    for k in 0..n {
        let a = std::f64::consts::TAU * (k as f64 + 0.37) / n as f64;
        for &rad in &[0.3_f64, 0.9, 1.4] {
            let p = [rad * a.cos(), rad * a.sin()];
            let f = sd_curve_faces_2d(p, &data);
            let g = (p[0] * p[0] + p[1] * p[1]).sqrt() - 1.0;
            max_err = max_err.max((f - g).abs());
        }
    }
    assert!(
        max_err < 1e-4,
        "circumscribed square should be the unit circle, err={max_err}"
    );
}

/// Sign / inside / edge distance for the rounded square.
#[test]
fn rounded_square_sign_and_edge() {
    let data = round_box_buf(1.0, 0.3);
    assert!(
        sd_curve_faces_2d([0.0, 0.0], &data) < 0.0,
        "centre should be inside"
    );
    assert!(
        (sd_curve_faces_2d([1.5, 0.0], &data) - 0.5).abs() < 1e-4,
        "edge-perpendicular distance wrong"
    );
    // The sharp corner (1,1) is excluded by the 0.3 fillet -> outside.
    assert!(
        sd_curve_faces_2d([1.0, 1.0], &data) > 0.0,
        "fillet should exclude corner"
    );
}

/// MULTI-CONTOUR: an outer CCW rounded square with a CW rounded-square hole.
/// The exact SDF of a nested region is `max(d_outer, -d_hole)` (inside the
/// hole its edge is always the nearest boundary; in the ring the nearer of
/// the two; outside, the outer) — the walk's single parity + nearest-piece
/// sign must reproduce it, hole read as a hole.
#[test]
fn nested_hole_matches_max_of_round_boxes() {
    let mut data = round_box_buf(1.0, 0.3);
    data.extend(round_box_buf_cw(0.45, 0.1));
    let mut max_err = 0.0_f64;
    for p in sample_grid(81, -2.0, 2.0) {
        let f = sd_curve_faces_2d(p, &data);
        let g = sd_round_box(p, [0.7, 0.7], 0.3).max(-sd_round_box(p, [0.35, 0.35], 0.1));
        max_err = max_err.max((f - g).abs());
    }
    assert!(
        max_err < 1e-6,
        "nested hole vs max(outer, -hole) err={max_err}"
    );
    assert!(
        sd_curve_faces_2d([0.0, 0.0], &data) > 0.0,
        "hole centre is outside"
    );
    assert!(
        sd_curve_faces_2d([0.7, 0.0], &data) < 0.0,
        "the ring is inside"
    );
    assert!(
        sd_curve_faces_2d([1.5, 0.0], &data) > 0.0,
        "beyond the outer is outside"
    );
}

/// MULTI-CONTOUR: two disjoint outlines evaluate to the nearer one (a plain
/// union of solids — both CCW).
#[test]
fn disjoint_contours_take_the_nearest() {
    let mut data = shift_x(&round_box_buf(0.5, 0.1), -1.5);
    data.extend(shift_x(&round_box_buf(0.5, 0.1), 1.5));
    let mut max_err = 0.0_f64;
    for p in sample_grid(81, -3.0, 3.0) {
        let f = sd_curve_faces_2d(p, &data);
        let g = sd_round_box([p[0] + 1.5, p[1]], [0.4, 0.4], 0.1).min(sd_round_box(
            [p[0] - 1.5, p[1]],
            [0.4, 0.4],
            0.1,
        ));
        max_err = max_err.max((f - g).abs());
    }
    assert!(max_err < 1e-6, "disjoint union err={max_err}");
}

/// The per-contour bounding-circle cull is EXACT: the same geometry with and
/// without `(cx, cy, r)` headers returns identical bits everywhere (a culled
/// contour can neither win the nearest piece nor flip the parity).
#[test]
fn bounding_circle_cull_is_bit_exact() {
    let s2 = std::f64::consts::SQRT_2;
    let outer = round_box_buf(1.0, 0.3);
    let hole = round_box_buf_cw(0.45, 0.1);
    let far = shift_x(&round_box_buf(0.5, 0.1), 3.0);
    let mut plain = outer.clone();
    plain.extend(hole.clone());
    plain.extend(far.clone());
    let mut culled = with_circle(outer, 0.0, 0.0, 1.0 * s2 * 1.01);
    culled.extend(with_circle(hole, 0.0, 0.0, 0.45 * s2 * 1.01));
    culled.extend(with_circle(far, 3.0, 0.0, 0.5 * s2 * 1.01));
    for p in sample_grid(97, -2.5, 4.5) {
        let a = sd_curve_faces_2d(p, &plain);
        let b = sd_curve_faces_2d(p, &culled);
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "cull changed the field at {p:?}: {a} vs {b}"
        );
    }
}

/// A malformed header after a valid contour ENDS the walk: the buffer reads
/// exactly like the lone contour (single-contour buffers are unchanged).
#[test]
fn walk_ends_at_a_malformed_trailing_header() {
    let single = round_box_buf(1.0, 0.3);
    let mut trailing = single.clone();
    trailing.push([2.0, 0.0, 0.0, 0.0]);
    trailing.push([0.0; 4]);
    for p in sample_grid(41, -2.0, 2.0) {
        assert_eq!(
            sd_curve_faces_2d(p, &single).to_bits(),
            sd_curve_faces_2d(p, &trailing).to_bits(),
            "trailing rows changed the field at {p:?}"
        );
    }
}

/// Invalid / empty buffers return the 1e30 sentinel (so sd_curve_faces ->
/// 1e10 empty).
#[test]
fn empty_buffer_is_sentinel() {
    assert!(sd_curve_faces_2d([0.0, 0.0], &[]) >= 1e29);
    assert!(sd_curve_faces_2d([0.0, 0.0], &[[2.0, 0.0, 0.0, 0.0]]) >= 1e29);
}

/// 3D wrapper: the extrude tail combines the 2D field with the z-slab.
#[test]
fn extrude_wrapper_consistent() {
    let data = round_box_buf(1.0, 0.3);
    let he = [1.0, 1.0, 0.5];
    for &p in &[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 0.0, 0.9]] {
        let f = sd_curve_faces(p, he, 0.0, 0.0, 0.0, &data);
        let d2d = sd_curve_faces_2d([p[0], p[1]], &data);
        let g = extrude_2d_with_rounding(d2d, p[2], he[2], 0.0, 0.0, 0.0);
        assert!(
            (f - g).abs() < 1e-9,
            "extrude wrapper mismatch at {p:?}: {f} vs {g}"
        );
    }
    // Inside both the profile and the z-slab -> negative.
    assert!(sd_curve_faces([0.0, 0.0, 0.0], he, 0.0, 0.0, 0.0, &data) < 0.0);
    // Outside the z-slab -> positive.
    assert!(sd_curve_faces([0.0, 0.0, 2.0], he, 0.0, 0.0, 0.0, &data) > 0.0);
}
