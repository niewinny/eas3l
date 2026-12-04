//! `curve::text_faces_buffer` — the TEXT (14) packer: orientation by nesting
//! depth (outers CCW, holes CW — never the font's word), the `(n, cx, cy, r)`
//! headers, the row cap, degenerate contours, and the multi-contour walk's
//! exactness on the CPU oracle (`eas3l_sdf::primitives::sd_curve_faces_2d`, the
//! byte-lockstep twin of WGSL `sdCurveFaces2D`).

use eas3l_compile::curve::{
    build_rounded_polygon_buffer_oriented, faces_from_bezier_oriented, text_faces_buffer,
};
use eas3l_compile::ir::RawTextContour;
use eas3l_compile::schema::limits::MAX_TEXT_ROWS;
use eas3l_sdf::primitives::sd_curve_faces_2d;

type Seg = [[f64; 2]; 4];

/// Blender 5.3's Bfont "X" outline exactly as `to_curve()` hands it over:
/// straight VECTOR spans whose float32 handles sit ~1e-9 off the chord.
const BFONT_X: [Seg; 12] = [
    [
        [0.3330000340938568, 0.38200002908706665],
        [0.29366669058799744, 0.38200002908706665],
        [0.25433334708213806, 0.38200002908706665],
        [0.2150000035762787, 0.38200002908706665],
    ],
    [
        [0.2150000035762787, 0.38200002908706665],
        [0.14399999380111694, 0.2953333556652069],
        [0.07300000637769699, 0.20866668224334717],
        [0.0020000040531158447, 0.12200000882148743],
    ],
    [
        [0.0020000040531158447, 0.12200000882148743],
        [-0.06933332979679108, 0.20866668224334717],
        [-0.140666663646698, 0.2953333556652069],
        [-0.21199999749660492, 0.38200002908706665],
    ],
    [
        [-0.21199999749660492, 0.38200002908706665],
        [-0.2516666650772095, 0.38200002908706665],
        [-0.29133331775665283, 0.38200002908706665],
        [-0.3310000002384186, 0.38200002908706665],
    ],
    [
        [-0.3310000002384186, 0.38200002908706665],
        [-0.23999999463558197, 0.2723333537578583],
        [-0.14900000393390656, 0.1626666784286499],
        [-0.057999998331069946, 0.05300000309944153],
    ],
    [
        [-0.057999998331069946, 0.05300000309944153],
        [-0.15600000321865082, -0.06466667354106903],
        [-0.2540000081062317, -0.1823333352804184],
        [-0.35199999809265137, -0.30000001192092896],
    ],
    [
        [-0.35199999809265137, -0.30000001192092896],
        [-0.312333345413208, -0.30000001192092896],
        [-0.27266666293144226, -0.30000001192092896],
        [-0.2329999953508377, -0.30000001192092896],
    ],
    [
        [-0.2329999953508377, -0.30000001192092896],
        [-0.15466666221618652, -0.20600000023841858],
        [-0.07633332908153534, -0.11200001090765],
        [0.0020000040531158447, -0.018000006675720215],
    ],
    [
        [0.0020000040531158447, -0.018000006675720215],
        [0.0793333351612091, -0.11200001090765],
        [0.15666666626930237, -0.20600000023841858],
        [0.23399999737739563, -0.30000001192092896],
    ],
    [
        [0.23399999737739563, -0.30000001192092896],
        [0.273333340883255, -0.30000001192092896],
        [0.3126666843891144, -0.30000001192092896],
        [0.35200002789497375, -0.30000001192092896],
    ],
    [
        [0.35200002789497375, -0.30000001192092896],
        [0.2550000250339508, -0.1823333352804184],
        [0.15800002217292786, -0.06466667354106903],
        [0.06100001931190491, 0.05300000309944153],
    ],
    [
        [0.06100001931190491, 0.05300000309944153],
        [0.15166670083999634, 0.1626666784286499],
        [0.24233335256576538, 0.2723333537578583],
        [0.3330000340938568, 0.38200002908706665],
    ],
];

/// Axis-aligned square outline as 4 straight cubic segments, CCW or CW.
fn square(h: f64, cx: f64, cy: f64, ccw: bool) -> Vec<Seg> {
    let mut c = [
        [cx + h, cy + h],
        [cx - h, cy + h],
        [cx - h, cy - h],
        [cx + h, cy - h],
    ];
    if !ccw {
        c.reverse();
    }
    (0..4)
        .map(|i| {
            let a = c[i];
            let b = c[(i + 1) % 4];
            let lerp = |t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
            [a, lerp(1.0 / 3.0), lerp(2.0 / 3.0), b]
        })
        .collect()
}

fn contour(segments: Vec<Seg>) -> RawTextContour {
    RawTextContour {
        is_cyclic: true,
        segments,
    }
}

/// Walk the headers: `(row index, n, header)` per contour; the blocks must
/// tile the buffer exactly.
fn headers(rows: &[[f32; 4]]) -> Vec<(usize, usize, [f32; 4])> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while cursor < rows.len() {
        let n = rows[cursor][0] as usize;
        assert!(n >= 3, "header n < 3 at row {cursor}");
        out.push((cursor, n, rows[cursor]));
        cursor += 1 + 3 * n;
    }
    assert_eq!(cursor, rows.len(), "contour blocks must tile the buffer");
    out
}

/// Signed area of a contour's 2N tangent-point polygon (its packed orientation).
fn tangent_area(rows: &[[f32; 4]], start: usize, n: usize) -> f64 {
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(2 * n);
    for i in 0..n {
        let r = rows[start + 1 + 3 * i];
        pts.push([f64::from(r[0]), f64::from(r[1])]);
        pts.push([f64::from(r[2]), f64::from(r[3])]);
    }
    let m = pts.len();
    let mut s = 0.0;
    for k in 0..m {
        let [x0, y0] = pts[k];
        let [x1, y1] = pts[(k + 1) % m];
        s += x0 * y1 - x1 * y0;
    }
    0.5 * s
}

fn sd_square(p: [f64; 2], h: f64) -> f64 {
    let qx = p[0].abs() - h;
    let qy = p[1].abs() - h;
    (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0)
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

/// Both contours arrive CCW (a font's word is never trusted): nesting depth
/// packs the outer CCW and the hole CW, and the walk reads the hole as a
/// hole — exactly `max(d_outer, -d_hole)` for sharp squares.
#[test]
fn nesting_depth_orients_outers_ccw_and_holes_cw() {
    let contours = vec![
        contour(square(1.0, 0.0, 0.0, true)),
        contour(square(0.4, 0.0, 0.0, true)),
    ];
    let rows = text_faces_buffer(&contours, [0.0, 0.0], MAX_TEXT_ROWS, 0.0).expect("buffer");
    let hs = headers(&rows);
    assert_eq!(hs.len(), 2);
    assert!(
        tangent_area(&rows, hs[0].0, hs[0].1) > 0.0,
        "outer must pack CCW"
    );
    assert!(
        tangent_area(&rows, hs[1].0, hs[1].1) < 0.0,
        "hole must pack CW"
    );
    let data = text_faces_buffer(&contours, [0.0, 0.0], MAX_TEXT_ROWS, 0.0)
        .map(widen)
        .unwrap();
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
    let mut max_err = 0.0_f64;
    for p in sample_grid(81, -1.6, 1.6) {
        let f = sd_curve_faces_2d(p, &data);
        let g = sd_square(p, 1.0).max(-sd_square(p, 0.4));
        max_err = max_err.max((f - g).abs());
    }
    assert!(max_err < 1e-5, "nested squares vs analytic err={max_err}");
}

/// Three nested squares: solid, hole, solid again (depth 0 / 1 / 2).
#[test]
fn three_level_nesting_alternates() {
    let contours = vec![
        contour(square(1.0, 0.0, 0.0, true)),
        contour(square(0.6, 0.0, 0.0, false)),
        contour(square(0.25, 0.0, 0.0, false)),
    ];
    let data = text_faces_buffer(&contours, [0.0, 0.0], MAX_TEXT_ROWS, 0.0)
        .map(widen)
        .unwrap();
    assert!(
        sd_curve_faces_2d([0.0, 0.0], &data) < 0.0,
        "innermost is solid again"
    );
    assert!(
        sd_curve_faces_2d([0.42, 0.0], &data) > 0.0,
        "the middle ring is a hole"
    );
    assert!(
        sd_curve_faces_2d([0.8, 0.0], &data) < 0.0,
        "the outer ring is solid"
    );
    let rows = text_faces_buffer(&contours, [0.0, 0.0], MAX_TEXT_ROWS, 0.0).unwrap();
    let hs = headers(&rows);
    let signs: Vec<bool> = hs
        .iter()
        .map(|&(s, n, _)| tangent_area(&rows, s, n) > 0.0)
        .collect();
    assert_eq!(signs, vec![true, false, true], "CCW / CW / CCW by depth");
}

/// Every header's circle covers every point its contour's pieces can reach
/// (both tangent points and the vertex of every corner).
#[test]
fn headers_carry_a_circle_covering_every_row_point() {
    let circle: Vec<Seg> = vec![
        [[1.0, 0.0], [1.0, 0.55], [0.55, 1.0], [0.0, 1.0]],
        [[0.0, 1.0], [-0.55, 1.0], [-1.0, 0.55], [-1.0, 0.0]],
        [[-1.0, 0.0], [-1.0, -0.55], [-0.55, -1.0], [0.0, -1.0]],
        [[0.0, -1.0], [0.55, -1.0], [1.0, -0.55], [1.0, 0.0]],
    ];
    let contours = vec![
        contour(circle),
        contour(square(0.3, 0.0, 0.0, true)),
        contour(square(0.4, 2.5, 0.0, true)),
    ];
    let rows = text_faces_buffer(&contours, [0.5, 0.0], MAX_TEXT_ROWS, 0.08).expect("buffer");
    for (start, n, h) in headers(&rows) {
        assert!(h[3] > 0.0, "contour at {start} has no circle");
        let (cx, cy, r) = (f64::from(h[1]), f64::from(h[2]), f64::from(h[3]));
        for i in 0..n {
            let r1 = rows[start + 1 + 3 * i];
            let r2 = rows[start + 2 + 3 * i];
            let r3 = rows[start + 3 + 3 * i];
            let mut pts = vec![
                [f64::from(r1[0]), f64::from(r1[1])],
                [f64::from(r1[2]), f64::from(r1[3])],
            ];
            if r3[3] > 0.5 && r3[2] > 1e-9 {
                let off = f64::from(r2[2]) / f64::from(r3[2]);
                pts.push([
                    f64::from(r2[0]) + f64::from(r3[0]) * off,
                    f64::from(r2[1]) + f64::from(r3[1]) * off,
                ]);
            }
            for p in pts {
                let d = (p[0] - cx).hypot(p[1] - cy);
                assert!(d <= r, "row point {p:?} outside its circle (d={d}, r={r})");
            }
        }
    }
}

/// A lone contour packs exactly the rows of the fit under the packer
/// (`faces_from_bezier_oriented`: same fit, same floor) — only the header's circle
/// lanes differ.
#[test]
fn single_contour_rows_match_the_fit_except_the_header() {
    let circle: Vec<Seg> = vec![
        [[1.0, 0.0], [1.0, 0.55], [0.55, 1.0], [0.0, 1.0]],
        [[0.0, 1.0], [-0.55, 1.0], [-1.0, 0.55], [-1.0, 0.0]],
        [[-1.0, 0.0], [-1.0, -0.55], [-0.55, -1.0], [0.0, -1.0]],
        [[0.0, -1.0], [0.55, -1.0], [1.0, -0.55], [1.0, 0.0]],
    ];
    let text = text_faces_buffer(&[contour(circle.clone())], [0.1, 0.2], MAX_TEXT_ROWS, 0.1)
        .expect("text");
    // The text packer gives a lone contour its segments plus the whole surplus.
    let max_points = 4 + (MAX_TEXT_ROWS - (1 + 3 * 4)) / 3;
    let curve = faces_from_bezier_oriented(
        &circle,
        true,
        Some([0.1, 0.2]),
        max_points,
        None,
        7,
        0.1,
        false,
    )
    .expect("curve");
    assert_eq!(text.len(), curve.len());
    assert_eq!(text[0][0], curve[0][0], "vertex count");
    assert!(
        text[0][3] > 0.0 && curve[0][3] == 0.0,
        "only the text header carries a circle"
    );
    assert_eq!(&text[1..], &curve[1..], "vertex rows must be identical");
}

/// Holes pack only after the outline containing them, whatever the input
/// order, and a hole whose outline did not pack is skipped — a lone
/// clockwise polygon would invert the field.
#[test]
fn holes_pack_after_and_only_with_their_outline() {
    // Hole listed FIRST: it still packs second, clockwise.
    let contours = vec![
        contour(square(0.4, 0.0, 0.0, true)),
        contour(square(1.0, 0.0, 0.0, true)),
    ];
    let rows = text_faces_buffer(&contours, [0.0, 0.0], MAX_TEXT_ROWS, 0.0).expect("buffer");
    let hs = headers(&rows);
    assert_eq!(hs.len(), 2);
    assert!(
        tangent_area(&rows, hs[0].0, hs[0].1) > 0.0,
        "the outline packs first, CCW"
    );
    assert!(
        tangent_area(&rows, hs[1].0, hs[1].1) < 0.0,
        "the hole packs second, CW"
    );
    // A cap that fits the outline but not the hole leaves NO lone hole.
    let rows = text_faces_buffer(&contours, [0.0, 0.0], 20, 0.0).expect("buffer");
    let hs = headers(&rows);
    assert_eq!(hs.len(), 1);
    assert!(
        tangent_area(&rows, hs[0].0, hs[0].1) > 0.0,
        "only the outline survives"
    );
}

/// The exact budget rule: when every contour's minimal need
/// (1 + 3·segments) fits, every contour packs — even with no refinement
/// surplus at all.
#[test]
fn minimal_row_need_guarantees_every_contour_packs() {
    let circle = |cx: f64| -> Vec<Seg> {
        let (r, k) = (0.3, 0.3 * 0.5523);
        vec![
            [[cx + r, 0.0], [cx + r, k], [cx + k, r], [cx, r]],
            [[cx, r], [cx - k, r], [cx - r, k], [cx - r, 0.0]],
            [[cx - r, 0.0], [cx - r, -k], [cx - k, -r], [cx, -r]],
            [[cx, -r], [cx + k, -r], [cx + r, -k], [cx + r, 0.0]],
        ]
    };
    let contours: Vec<RawTextContour> = (0..10).map(|i| contour(circle(i as f64))).collect();
    let rows_min: usize = contours.iter().map(|c| 1 + 3 * c.segments.len()).sum();
    let rows = text_faces_buffer(&contours, [4.5, 0.0], rows_min, 0.0).expect("buffer");
    assert_eq!(
        headers(&rows).len(),
        10,
        "every contour packs at its minimal need"
    );
    assert_eq!(rows.len(), rows_min);
    // One row short: the last contour drops whole.
    let rows = text_faces_buffer(&contours, [4.5, 0.0], rows_min - 1, 0.0).expect("buffer");
    assert_eq!(headers(&rows).len(), 9);
}

/// Past the row cap, contours are dropped WHOLE (never truncated): the
/// surviving blocks still tile the buffer.
#[test]
fn row_cap_drops_whole_contours() {
    let contours: Vec<RawTextContour> = (0..12)
        .map(|i| contour(square(0.3, i as f64 * 1.0, 0.0, true)))
        .collect();
    let rows = text_faces_buffer(&contours, [0.0, 0.0], 40, 0.0).expect("buffer");
    assert!(rows.len() <= 40);
    let hs = headers(&rows);
    assert_eq!(hs.len(), 3, "three 13-row squares fit in 40 rows");
    assert_eq!(rows.len(), 39);
}

/// A degenerate contour (one collapsed segment) is skipped, not fatal.
#[test]
fn degenerate_contour_is_skipped() {
    let contours = vec![
        contour(square(1.0, 0.0, 0.0, true)),
        contour(vec![[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]]),
    ];
    let rows = text_faces_buffer(&contours, [0.0, 0.0], MAX_TEXT_ROWS, 0.0).expect("buffer");
    assert_eq!(headers(&rows).len(), 1);
    assert!(text_faces_buffer(&[contours[1].clone()], [0.0, 0.0], MAX_TEXT_ROWS, 0.0).is_none());
    assert!(text_faces_buffer(&[], [0.0, 0.0], MAX_TEXT_ROWS, 0.0).is_none());
}

/// The bounding-circle cull never changes a value: the packed buffer with
/// its circles vs the same rows with the circles zeroed are bit-identical.
#[test]
fn cull_is_bit_exact_on_the_cpu_walk() {
    let contours = vec![
        contour(square(1.0, 0.0, 0.0, true)),
        contour(square(0.4, 0.0, 0.0, true)),
        contour(square(0.5, 3.0, 0.0, true)),
    ];
    let culled = text_faces_buffer(&contours, [0.0, 0.0], MAX_TEXT_ROWS, 0.05)
        .map(widen)
        .unwrap();
    let mut plain = culled.clone();
    let mut cursor = 0usize;
    while cursor < plain.len() {
        let n = plain[cursor][0] as usize;
        plain[cursor] = [plain[cursor][0], 0.0, 0.0, 0.0];
        cursor += 1 + 3 * n;
    }
    assert!(
        culled.iter().any(|r| r[3] > 0.0 && r[0] >= 3.0),
        "no circle packed"
    );
    for p in sample_grid(97, -2.0, 4.5) {
        let a = sd_curve_faces_2d(p, &culled);
        let b = sd_curve_faces_2d(p, &plain);
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "cull changed the field at {p:?}: {a} vs {b}"
        );
    }
}

/// Blender's exact "X": float32 VECTOR handles ~1e-9 off the chord must fit
/// as the 12-gon it is — never as spans with million-unit fillet radii whose
/// arc sign band covers the plane (the "text explodes on X" report). Pins the
/// packed vertex count and a 1-Lipschitz, phantom-free field for the packer
/// and for the fit under it.
#[test]
fn bfont_x_fits_as_a_straight_twelve_gon() {
    let segs: Vec<Seg> = BFONT_X.to_vec();
    let text = text_faces_buffer(&[contour(segs.clone())], [0.0, 0.041], MAX_TEXT_ROWS, 0.0)
        .expect("text");
    let curve =
        faces_from_bezier_oriented(&segs, true, Some([0.0, 0.041]), 682, None, 7, 0.0, false)
            .expect("curve");
    assert_eq!(
        text[0][0], 12.0,
        "the X must pack its 12 corners, no spurious refinement"
    );
    assert_eq!(&text[1..], &curve[1..]);
    for i in 0..12 {
        let r = text[2 + 3 * i][2];
        assert!(r < 1.0, "vertex {i} carries a runaway fillet radius {r}");
    }
    let data = text_faces_buffer(&[contour(segs)], [0.0, 0.041], MAX_TEXT_ROWS, 0.0)
        .map(widen)
        .unwrap();
    let n = 121usize;
    let step = 2.8 / (n - 1) as f64;
    let mut prev_row: Vec<f64> = Vec::new();
    for iy in 0..n {
        let y = -1.4 + step * iy as f64;
        let mut row: Vec<f64> = Vec::with_capacity(n);
        for ix in 0..n {
            let x = -1.4 + step * ix as f64;
            let f = sd_curve_faces_2d([x, y], &data);
            assert!(
                f >= 0.0 || (x.abs() < 0.4 && (y - 0.04).abs() < 0.45),
                "phantom material at ({x:.3}, {y:.3}): {f}"
            );
            if ix > 0 {
                let lip = (f - row[ix - 1]).abs() / step;
                assert!(lip <= 1.0 + 1e-6, "Lipschitz {lip} at ({x:.3}, {y:.3})");
            }
            if let Some(&above) = prev_row.get(ix) {
                let lip = (f - above).abs() / step;
                assert!(lip <= 1.0 + 1e-6, "Lipschitz {lip} at ({x:.3}, {y:.3})");
            }
            row.push(f);
        }
        prev_row = row;
    }
    // The centre of the X is inside; a point past a stroke tip is outside by
    // its distance to that tip.
    assert!(sd_curve_faces_2d([0.0, 0.0], &data) < 0.0);
    let far = sd_curve_faces_2d([0.99, -1.04], &data);
    assert!(
        (far - 0.9471).abs() < 2e-3,
        "beyond the bottom-right tip: {far}"
    );
}

/// Orientation semantics of the shared builder: a CLOCKWISE square is all
/// right turns — reflex from the material-on-the-left view (the glyph wraps
/// around a square counter), so its corners keep the caller's radius; the
/// same square CCW is convex and takes the floor.
#[test]
fn clockwise_square_corners_are_reflex_and_unfloored() {
    let cw: Vec<[f64; 2]> = vec![[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0]];
    let radii = vec![0.1; 4];
    let hole = build_rounded_polygon_buffer_oriented(&cw, &radii, &[], &[], 4096, 0.3, true)
        .expect("cw buffer");
    let solid = build_rounded_polygon_buffer_oriented(&cw, &radii, &[], &[], 4096, 0.3, false)
        .expect("ccw buffer");
    for i in 0..4 {
        let h = hole[2 + 3 * i];
        let s = solid[2 + 3 * i];
        assert_eq!(h[3], -1.0, "cw corner {i} must be reflex");
        assert!(
            (h[2] - 0.1).abs() < 1e-6,
            "cw corner {i} keeps r=0.1, got {}",
            h[2]
        );
        assert_eq!(s[3], 1.0, "ccw corner {i} must be convex");
        assert!(
            (s[2] - 0.3).abs() < 1e-6,
            "ccw corner {i} takes the floor, got {}",
            s[2]
        );
    }
}

/// The f32 rows the GPU reads, as the f64 rows the CPU field reads.
fn widen(rows: Vec<[f32; 4]>) -> Vec<[f64; 4]> {
    rows.iter().map(|row| row.map(f64::from)).collect()
}
