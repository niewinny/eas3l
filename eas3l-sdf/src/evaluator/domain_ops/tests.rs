use super::cage::{
    ffd_basis, mat3_inverse, op_ffd_warp_full, FfdCage, FFD_BACKTRACK, FFD_FACTOR_FLOOR,
    FFD_NEWTON_ITERS,
};
use super::fold_guard::FFD_INJECTIVITY_BUDGET;
use super::*;

#[test]
fn taper_maps_source_boundary_and_clamps_window_on_all_axes() {
    for axis in 0..3 {
        let a = (axis + 1) % 3;
        for amount in [-1.0, -0.4, 0.0, 0.5, 0.99] {
            for height in [-3.0f64, -1.0, -0.2, 1.0, 3.0] {
                let t = ((height + 1.0) / 2.0).clamp(0.0, 1.0);
                let scale = 1.0 - amount * t;
                let mut surface = [0.0; 3];
                surface[axis] = height;
                surface[a] = 0.6 * scale;
                let q = op_taper(surface, amount, axis, -1.0, 1.0, 1.0);
                assert!(
                    (q[a] - 0.6).abs() < 1e-12,
                    "{axis} {amount} {height}: {q:?}"
                );
                assert_eq!(q[axis], height);
                assert_eq!(op_taper(surface, 0.0, axis, -1.0, 1.0, 1.0), surface);
            }
        }
    }
}

#[test]
fn taper_global_inverse_bound_covers_near_and_far_samples() {
    let distance =
        |p: [f64; 3], q: [f64; 3]| (0..3).map(|a| (p[a] - q[a]).powi(2)).sum::<f64>().sqrt();
    for axis in 0..3 {
        for amount in [-1.0, -0.4, 0.0, 0.5, 0.99] {
            for width in [0.02, 0.7, 8.0] {
                let lower = -width * 0.4;
                let upper = lower + width;
                let radius = 1.7;
                let w = taper_w(amount, lower, upper, radius);
                let mut points = Vec::new();
                for k in 0..50 {
                    let v = k as f64;
                    points.push([
                        (v * 1.713).sin() * 30.0,
                        (v * 0.973).cos() * 25.0,
                        (v * 0.311).sin() * 12.0,
                    ]);
                    let mut p = [0.13, 0.37, 0.71];
                    p[axis] = lower + (v / 49.0) * width;
                    points.push(p);
                }
                for (i, p) in points.iter().enumerate() {
                    for q in &points[i + 1..] {
                        let warped = distance(
                            op_taper(*p, amount, axis, lower, upper, radius),
                            op_taper(*q, amount, axis, lower, upper, radius),
                        );
                        assert!(
                            warped * w <= distance(*p, *q) + 1e-9,
                            "axis={axis} amount={amount} width={width}: {p:?} {q:?}"
                        );
                    }
                }
            }
        }
    }
}

/// Pin the revolve fold's axis conventions: keep the axis coordinate,
/// land (r − w) on the first non-axis coordinate in XYZ order, zero the
/// other. The WGSL `opRevolve` (booleans/) byte-mirrors these.
#[test]
fn op_revolve_axis_conventions() {
    // Axis Z: radial in XY → X, profile plane XZ (y zeroed).
    let q = op_revolve([3.0, 4.0, 7.0], 0.0, 2);
    assert!((q[0] - 5.0).abs() < 1e-12 && q[1] == 0.0 && (q[2] - 7.0).abs() < 1e-12);
    // Axis Y: radial in XZ → X, profile plane XY (z zeroed), offset 1.
    let q = op_revolve([3.0, 9.0, 4.0], 1.0, 1);
    assert!((q[0] - 4.0).abs() < 1e-12 && (q[1] - 9.0).abs() < 1e-12 && q[2] == 0.0);
    // Axis X: radial in YZ → Y, profile plane XY (z zeroed), offset 0.5.
    let q = op_revolve([2.0, 3.0, 4.0], 0.5, 0);
    assert!((q[0] - 2.0).abs() < 1e-12 && (q[1] - 4.5).abs() < 1e-12 && q[2] == 0.0);
}

/// The revolve fold is 1-Lipschitz — the property that lets `deformW`
/// pass `w` through unchanged (no march-step shrink). Dense pair sweep:
/// |fold(a) − fold(b)| ≤ |a − b| for every sampled pair, every axis,
/// positive and negative offsets.
#[test]
fn op_revolve_is_1_lipschitz() {
    let mut pts: Vec<[f64; 3]> = Vec::new();
    let mut t = 0.37f64;
    for _ in 0..40 {
        // Deterministic quasi-random points in [-4, 4]^3.
        t = (t * 9.73 + 0.113).fract();
        let a = t * 8.0 - 4.0;
        t = (t * 9.73 + 0.113).fract();
        let b = t * 8.0 - 4.0;
        t = (t * 9.73 + 0.113).fract();
        let c = t * 8.0 - 4.0;
        pts.push([a, b, c]);
    }
    let dist = |p: [f64; 3], q: [f64; 3]| -> f64 {
        ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
    };
    for axis in 0..3usize {
        for &w in &[0.0, 0.8, -1.3] {
            for i in 0..pts.len() {
                for j in (i + 1)..pts.len() {
                    let da = dist(op_revolve(pts[i], w, axis), op_revolve(pts[j], w, axis));
                    let db = dist(pts[i], pts[j]);
                    assert!(
                        da <= db + 1e-9,
                        "expansion at axis {axis} w {w}: |Δfold| {da} > |Δp| {db}",
                    );
                }
            }
        }
    }
}

/// The bend body before limits existed, verbatim — the reference the
/// unlimited path must reproduce bit for bit.
fn op_bend_reference(p: [f64; 3], k: f64, axis: usize) -> [f64; 3] {
    match axis {
        0 => {
            let t = k * p[0];
            let (s, c) = t.sin_cos();
            [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]
        }
        1 => {
            let t = k * p[1];
            let (s, c) = t.sin_cos();
            [p[0], c * p[1] - s * p[2], s * p[1] + c * p[2]]
        }
        _ => {
            let t = k * p[2];
            let (s, c) = t.sin_cos();
            [s * p[2] + c * p[0], p[1], c * p[2] - s * p[0]]
        }
    }
}

/// The bend's rotation at a FIXED angle `t` — what a limited bend applies
/// to everything past a limit (the rigid carry-on).
fn bend_rotation(p: [f64; 3], t: f64, axis: usize) -> [f64; 3] {
    let (s, c) = t.sin_cos();
    match axis {
        0 => [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]],
        1 => [p[0], c * p[1] - s * p[2], s * p[1] + c * p[2]],
        _ => [s * p[2] + c * p[0], p[1], c * p[2] - s * p[0]],
    }
}

fn bend_grid() -> Vec<[f64; 3]> {
    let mut pts = Vec::new();
    for i in 0..11 {
        for j in 0..11 {
            for l in 0..11 {
                let f = |n: i32| -3.0 + 0.6 * f64::from(n) + 0.013;
                pts.push([f(i), f(j), f(l)]);
            }
        }
    }
    pts
}

const BEND_KS: [f64; 7] = [-2.5, -0.7, 0.0, 0.3, 1.0, 1.7, 4.0];

/// Limits OFF is the pre-limits warp bit for bit — and so is a limit
/// window wider than every sample (the clamp is then the identity).
#[test]
fn op_bend_unlimited_is_the_old_warp_bit_for_bit() {
    for axis in 0..3 {
        for &k in &BEND_KS {
            for p in bend_grid() {
                let want = op_bend_reference(p, k, axis).map(f64::to_bits);
                let off = op_bend(p, k, axis, None).map(f64::to_bits);
                let wide = op_bend(p, k, axis, Some([-10.0, 10.0])).map(f64::to_bits);
                assert_eq!(off, want, "axis {axis} k {k} p {p:?}");
                assert_eq!(wide, want, "wide window, axis {axis} k {k} p {p:?}");
            }
        }
    }
}

/// Inside the window a limited bend is the plain bend; past a limit the
/// angle freezes at `k * limit` and the point is rotated rigidly by it.
#[test]
fn op_bend_limits_clamp_the_angle() {
    let (lo, hi) = (-0.8, 1.3);
    for axis in 0..3 {
        for &k in &BEND_KS {
            for p in bend_grid() {
                let got = op_bend(p, k, axis, Some([lo, hi]));
                let a = p[axis];
                let want = if a < lo {
                    bend_rotation(p, k * lo, axis)
                } else if a > hi {
                    bend_rotation(p, k * hi, axis)
                } else {
                    op_bend_reference(p, k, axis)
                };
                for c in 0..3 {
                    assert!(
                        (got[c] - want[c]).abs() <= 1e-12,
                        "axis {axis} k {k} p {p:?}: {got:?} vs {want:?}"
                    );
                }
            }
        }
    }
}

/// Still a rotation about the frame's perpendicular axis: |q| = |p| and the
/// perpendicular coordinate is untouched, limits on or off.
#[test]
fn op_bend_preserves_the_norm() {
    let perp = [2usize, 0, 1];
    for axis in 0..3 {
        for &k in &BEND_KS {
            for limits in [None, Some([-0.8, 1.3]), Some([0.0, 0.0]), Some([0.4, 2.2])] {
                for p in bend_grid() {
                    let q = op_bend(p, k, axis, limits);
                    let n2 = |v: [f64; 3]| v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                    assert!((n2(q) - n2(p)).abs() <= 1e-11, "axis {axis} k {k} p {p:?}");
                    assert_eq!(
                        q[perp[axis]], p[perp[axis]],
                        "axis {axis} perpendicular moved"
                    );
                }
            }
        }
    }
}

/// Continuous across each limit: the warp of points just either side of
/// a limit plane differs by no more than their own (tiny) separation
/// times the local stretch.
#[test]
fn op_bend_is_continuous_at_the_limits() {
    let (lo, hi) = (-0.8, 1.3);
    let eps = 1e-9;
    for axis in 0..3 {
        for &k in &BEND_KS {
            for &edge in &[lo, hi] {
                for &(u, v) in &[(0.0, 0.0), (0.7, -1.1), (-2.0, 0.4)] {
                    let mut a = [u, v, u - v];
                    let mut b = a;
                    a[axis] = edge - eps;
                    b[axis] = edge + eps;
                    let qa = op_bend(a, k, axis, Some([lo, hi]));
                    let qb = op_bend(b, k, axis, Some([lo, hi]));
                    let d = ((qa[0] - qb[0]).powi(2)
                        + (qa[1] - qb[1]).powi(2)
                        + (qa[2] - qb[2]).powi(2))
                    .sqrt();
                    // Lipschitz bound of the bend: 1 + |k| * |p|.
                    let reach = 1.0 + k.abs() * 4.0;
                    assert!(
                        d <= 2.0 * eps * reach + 1e-15,
                        "axis {axis} k {k} edge {edge}: {d}"
                    );
                }
            }
        }
    }
}

/// Pin the elongate clamp conventions: one-sided (`mode 0`) clamps the
/// axis coordinate to `[0, len]`, symmetric (`mode 1`) to `[-len, len]`;
/// the other two coordinates pass through untouched. The WGSL
/// `opElongate` (booleans/) byte-mirrors these.
#[test]
fn op_elongate_axis_conventions() {
    // Axis Z one-sided, len 2: below the anchor unchanged, window
    // collapses to the anchor plane, above shifts down by len.
    let q = op_elongate([3.0, 4.0, -1.0], 2.0, 2, 0, 0.0);
    assert_eq!(q, [3.0, 4.0, -1.0]);
    let q = op_elongate([3.0, 4.0, 1.5], 2.0, 2, 0, 0.0);
    assert_eq!(q, [3.0, 4.0, 0.0]);
    let q = op_elongate([3.0, 4.0, 5.0], 2.0, 2, 0, 0.0);
    assert_eq!(q, [3.0, 4.0, 3.0]);
    // Axis Z symmetric, len 2: window is [-2, 2].
    let q = op_elongate([3.0, 4.0, -5.0], 2.0, 2, 1, 0.0);
    assert_eq!(q, [3.0, 4.0, -3.0]);
    let q = op_elongate([3.0, 4.0, 1.0], 2.0, 2, 1, 0.0);
    assert_eq!(q, [3.0, 4.0, 0.0]);
    // Axis X and Y pick the right coordinate.
    let q = op_elongate([5.0, 7.0, 9.0], 2.0, 0, 0, 0.0);
    assert_eq!(q, [3.0, 7.0, 9.0]);
    let q = op_elongate([5.0, 7.0, 9.0], 2.0, 1, 0, 0.0);
    assert_eq!(q, [5.0, 5.0, 9.0]);
    // Negative length is clamped to zero → identity.
    let q = op_elongate([1.0, 2.0, 3.0], -4.0, 2, 0, 0.0);
    assert_eq!(q, [1.0, 2.0, 3.0]);
}

/// Pin the elongate taper: perpendicular coordinates divide by
/// `s(t) = 1 + (k − 1)·t` across the window; `t = 0` at the window
/// start (untouched), `t = 1` at and beyond the end. `taper <= 0`
/// means 1 — the zero-default slot value is bit-identical to the
/// untapered map (the property that keeps every pre-taper tape and
/// scene byte-exact).
#[test]
fn op_loft_collapse_recenters_sections() {
    // Straight co-axial loft: a = origin facing +Z, b = (0,0,2). A
    // mid-span sample keeps its LATERAL offset at both planes.
    let ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let ea = PrimitiveMirror {
        origin: [0.0, 0.0, 0.0],
        axes: ident,
        flags: 2,
        flip_flags: 0,
        blend_radius: 2.0,
        taper: 0.0,
        pad5: 0,
    };
    let eb = PrimitiveMirror {
        origin: [0.0, 0.0, 2.0],
        axes: ident,
        flags: 2,
        flip_flags: 2,
        blend_radius: 2.0,
        taper: 0.0,
        pad5: 0,
    };
    let q = op_loft_collapse([0.3, -0.2, 1.0], &ea, &eb, false);
    assert!(
        (q[0] - 0.3).abs() < 1e-12 && (q[1] + 0.2).abs() < 1e-12 && q[2].abs() < 1e-12,
        "{q:?}"
    );
    let q = op_loft_collapse([0.3, -0.2, 1.0], &ea, &eb, true);
    assert!(
        (q[0] - 0.3).abs() < 1e-12 && (q[1] + 0.2).abs() < 1e-12 && (q[2] - 2.0).abs() < 1e-12,
        "{q:?}"
    );
    // The endpoints map to themselves exactly.
    let q = op_loft_collapse([0.0, 0.0, 0.0], &ea, &eb, false);
    assert_eq!(q, [0.0, 0.0, 0.0]);
    let q = op_loft_collapse([0.0, 0.0, 2.0], &ea, &eb, true);
    assert_eq!(q, [0.0, 0.0, 2.0]);

    // LATERALLY OFFSET target — the case the plain elongate mix broke:
    // the centerline midpoint maps to BOTH plane centers, so offset
    // profiles connect through their own centers.
    let eb_off = PrimitiveMirror {
        origin: [1.0, 0.0, 2.0],
        axes: ident,
        flags: 2,
        flip_flags: 2,
        blend_radius: 2.0,
        taper: 0.0,
        pad5: 0,
    };
    // p = the eased-straight centerline's midpoint (t = 0.5).
    let q = op_loft_collapse([0.5, 0.0, 1.0], &ea, &eb_off, false);
    assert!(
        q[0].abs() < 1e-12 && q[1].abs() < 1e-12 && q[2].abs() < 1e-12,
        "{q:?}"
    );
    let q = op_loft_collapse([0.5, 0.0, 1.0], &ea, &eb_off, true);
    assert!(
        (q[0] - 1.0).abs() < 1e-12 && q[1].abs() < 1e-12 && (q[2] - 2.0).abs() < 1e-12,
        "{q:?}"
    );
}

/// Curved loft (curvature 1, angled A frame): the centerline leaves A
/// along A's facing and lands on B — the endpoints still map to
/// themselves, and a point on A's plane keeps its section coordinate.
#[test]
fn op_loft_collapse_curved_endpoints_are_exact() {
    // A faces +X (frame permutation: local z = world X), B faces +Z.
    let frame_a = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]];
    let ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let ea = PrimitiveMirror {
        origin: [0.0, 0.0, 0.0],
        axes: frame_a,
        flags: 2,
        flip_flags: 0,
        blend_radius: 2.0,
        taper: 1.0,
        pad5: 0,
    };
    let eb = PrimitiveMirror {
        origin: [0.0, 0.0, 2.0],
        axes: ident,
        flags: 2,
        flip_flags: 2,
        blend_radius: 2.0,
        taper: 1.0,
        pad5: 0,
    };
    // t = 0 ⇒ c = a exactly (every Hermite basis but h00 vanishes), so
    // a point ON A's plane keeps its section offset in A's frame.
    let q = op_loft_collapse([0.0, 0.3, -0.1], &ea, &eb, false);
    // Section coords of (0, .3, -.1) in A's frame (x=(0,1,0), y=(0,0,1)):
    // q2 = (.3, -.1) → endA out = a + x*.3 + y*(-.1) = (0, .3, -.1).
    assert!(
        q[0].abs() < 1e-9 && (q[1] - 0.3).abs() < 1e-9 && (q[2] + 0.1).abs() < 1e-9,
        "{q:?}"
    );
    // t = 1 ⇒ c = b exactly; B-plane points keep their offsets.
    let q = op_loft_collapse([0.4, 0.2, 2.0], &ea, &eb, true);
    assert!(
        (q[0] - 0.4).abs() < 1e-9 && (q[1] - 0.2).abs() < 1e-9 && (q[2] - 2.0).abs() < 1e-9,
        "{q:?}"
    );
}

/// Pin the path-sweep map's conventions on a straight 2-node path:
/// interior samples land on the home local-XY slice at their section
/// offset (w = 0), samples beyond an OPEN path's ends carry the signed
/// axial excess through on home local Z (natural caps), and degenerate
/// inputs are identity. The WGSL `curveSweep` (booleans/)
/// byte-mirrors these.
#[test]
fn op_curve_sweep_straight_path_conventions() {
    let ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    // Node frames: z = +X (the tangent); section axes x = +Y and
    // y = cross(z, x) = +Z, matching what the kernel re-derives.
    let node_frame = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]];
    let node = |ox: f64| PrimitiveMirror {
        origin: [ox, 0.0, 0.0],
        axes: node_frame,
        flags: 0,
        flip_flags: 4,
        blend_radius: 2.0,
        taper: 0.0,
        pad5: 0,
    };
    let home = PrimitiveMirror {
        origin: [10.0, 10.0, 10.0],
        axes: ident,
        flags: 2,
        flip_flags: 4, // path form, open (bit 0 clear)
        blend_radius: 0.0,
        taper: 0.0,
        pad5: 0,
    };
    let nodes = [node(0.0), node(4.0)];

    // Mid-span: section offset (u = Δy, v = Δz) lands on the home XY
    // slice; the axial coordinate is dropped (w = 0).
    let q = op_curve_sweep([2.0, 0.3, -0.4], &home, &nodes);
    assert!(
        (q[0] - 10.3).abs() < 1e-12 && (q[1] - 9.6).abs() < 1e-12 && (q[2] - 10.0).abs() < 1e-12,
        "{q:?}"
    );
    // Beyond the start: axial excess -1 rides home local Z (behind the
    // slice — the profile's own back half is the cap).
    let q = op_curve_sweep([-1.0, 0.2, 0.0], &home, &nodes);
    assert!(
        (q[0] - 10.2).abs() < 1e-12 && (q[1] - 10.0).abs() < 1e-12 && (q[2] - 9.0).abs() < 1e-12,
        "{q:?}"
    );
    // Beyond the end: axial excess +1.5 in front of the slice.
    let q = op_curve_sweep([5.5, 0.0, 0.1], &home, &nodes);
    assert!(
        (q[0] - 10.0).abs() < 1e-12 && (q[1] - 10.1).abs() < 1e-12 && (q[2] - 11.5).abs() < 1e-12,
        "{q:?}"
    );
    // Degenerate: fewer than 2 nodes, or all-zero-length segments —
    // pass-through point.
    assert_eq!(
        op_curve_sweep([1.0, 2.0, 3.0], &home, &nodes[..1]),
        [1.0, 2.0, 3.0]
    );
    let dup = [node(0.0), node(0.0)];
    assert_eq!(
        op_curve_sweep([1.0, 2.0, 3.0], &home, &dup),
        [1.0, 2.0, 3.0]
    );
}

/// Sharp middle points use a classic sweep miter: each straight leg keeps
/// one constant transported frame, and the plane normal to
/// `incoming + outgoing` switches ownership at the corner. In particular,
/// the outgoing node frame must not make the incoming leg rotate early.
#[test]
fn op_curve_sweep_sharp_corner_uses_classic_miter() {
    let ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let home = PrimitiveMirror {
        origin: [0.0, 0.0, 0.0],
        axes: ident,
        flags: 2,
        flip_flags: 4,
        blend_radius: 0.0,
        taper: 0.0,
        pad5: 0,
    };
    let node = |origin: [f64; 3], tangent: [f64; 3]| PrimitiveMirror {
        origin,
        // Transported section X stays +Z. Y = tangent x X.
        axes: [[0.0, 0.0, 1.0], [tangent[1], -tangent[0], 0.0], tangent],
        flags: 0,
        flip_flags: 4,
        blend_radius: 1.0,
        taper: 0.0,
        pad5: 0,
    };
    let nodes = [
        node([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        // A sharp node starts the outgoing +Y run.
        node([2.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        node([2.0, 2.0, 0.0], [0.0, 1.0, 0.0]),
    ];

    // Halfway along the incoming leg, its frame is still exactly +X:
    // u = world Z = .2; v = -world Y = -.3.
    let q = op_curve_sweep([1.0, 0.3, 0.2], &home, &nodes);
    assert!(
        (q[0] - 0.2).abs() < 1e-12 && (q[1] + 0.3).abs() < 1e-12 && q[2].abs() < 1e-12,
        "incoming frame rotated before the corner: {q:?}"
    );

    // Both samples project to the corner. The bisector plane is
    // dot(p-corner, (1,1,0)) = 0: negative selects incoming, positive
    // outgoing. Each side reads the expected leg's lateral coordinate.
    let incoming = op_curve_sweep([2.1, -0.4, 0.2], &home, &nodes);
    let outgoing = op_curve_sweep([2.4, -0.1, 0.2], &home, &nodes);
    for q in [incoming, outgoing] {
        assert!(
            (q[0] - 0.2).abs() < 1e-12 && (q[1] - 0.4).abs() < 1e-12 && q[2].abs() < 1e-12,
            "wrong miter-side frame: {q:?}"
        );
    }
}

/// Pin END ROUNDING's kernel half: a rounded end EXTENDS the side
/// wall past the end plane (w clamps to 0 — the separately-emitted
/// OP_SWEEP_CAP cuts it there with the edge fillet), while an
/// unrounded end keeps the passthrough cap. The two ends are
/// independent.
#[test]
fn op_curve_sweep_rounded_end_extends_the_body() {
    let ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let node_frame = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]];
    let node = |ox: f64, round: f64| PrimitiveMirror {
        origin: [ox, 0.0, 0.0],
        axes: node_frame,
        flags: 0,
        flip_flags: 4,
        blend_radius: 2.0,
        taper: round,
        pad5: 0,
    };
    let home = PrimitiveMirror {
        origin: [10.0, 10.0, 10.0],
        axes: ident,
        flags: 2,
        flip_flags: 4,
        blend_radius: 0.0,
        taper: 0.0,
        pad5: 0,
    };
    // End node carries rounding 1.0; the start stays passthrough.
    let nodes = [node(0.0, 0.0), node(4.0, 1.0)];

    // Beyond the ROUNDED end: the axial excess is dropped — the
    // sample reads the extended side wall's slice.
    let q = op_curve_sweep([5.5, 0.4, 0.0], &home, &nodes);
    assert!(
        (q[0] - 10.4).abs() < 1e-12 && (q[1] - 10.0).abs() < 1e-12 && (q[2] - 10.0).abs() < 1e-12,
        "{q:?}"
    );
    // The UNROUNDED start keeps the passthrough cap.
    let q = op_curve_sweep([-1.0, 0.2, 0.0], &home, &nodes);
    assert!(
        (q[0] - 10.2).abs() < 1e-12 && (q[1] - 10.0).abs() < 1e-12 && (q[2] - 9.0).abs() < 1e-12,
        "{q:?}"
    );
}

/// Pin the cap-bevel combine: zero radius is a hard cut, a nonzero
/// radius dispatches through the SAME profiled smooth-intersect
/// family the Ngon corners use (class bits 0-7 of the end node's
/// flags, chamfer smooth x4096 in bits 8+), and the classes are
/// actually distinguished.
#[test]
fn sweep_cap_bevel_uses_the_profile_family() {
    use crate::booleans::apply_boolean_with_profile;
    use eas3l_schema::booleans::BOOL_OP_SMOOTH_INTERSECT;

    // Zero/hard radius: exact max.
    assert!((sweep_cap_bevel(-0.3, 0.2, 0.0, 0) - 0.2).abs() < 1e-12);
    // ROUND class == the profiled smooth-intersect with class 0.
    let want = apply_boolean_with_profile(-0.1, -0.05, BOOL_OP_SMOOTH_INTERSECT, 0.5, 0.0, 0.0);
    assert!((sweep_cap_bevel(-0.1, -0.05, 0.5, 0) - want).abs() < 1e-12);
    // CHAMFER class (flags = 1) routes to the chamfer profile.
    let chamfer = apply_boolean_with_profile(-0.1, -0.05, BOOL_OP_SMOOTH_INTERSECT, 0.5, 1.0, 0.0);
    assert!((sweep_cap_bevel(-0.1, -0.05, 0.5, 1) - chamfer).abs() < 1e-12);
    assert!((want - chamfer).abs() > 1e-6, "classes indistinct");
    // The smooth lane decodes from bits 8+ (x4096).
    let smooth_flags = 1u32 | (((0.2f64 * 4096.0) as u32) << 8);
    let smoothed = apply_boolean_with_profile(
        -0.1,
        -0.05,
        BOOL_OP_SMOOTH_INTERSECT,
        0.5,
        1.0,
        f64::from(smooth_flags >> 8) / 4096.0,
    );
    assert!((sweep_cap_bevel(-0.1, -0.05, 0.5, smooth_flags) - smoothed).abs() < 1e-12);
    // Far from the corner: plain max regardless of class.
    assert!((sweep_cap_bevel(-10.0, 5.0, 0.5, 0) - 5.0).abs() < 1e-9);
}

/// Pin the EXACT fillet-arc entity: a rounded right-angle corner is
/// one arc entity (entry flip bit 3 + radius in taper; axis/span
/// derived from the tangents). A mid-arc sample's section offsets
/// survive exactly — the projection lands ON the arc and the frame
/// rotates analytically with it (no sampled steps).
#[test]
fn op_curve_sweep_arc_entity_is_exact() {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let home = PrimitiveMirror {
        origin: [10.0, 10.0, 10.0],
        axes: ident,
        flags: 2,
        flip_flags: 4,
        blend_radius: 0.0,
        taper: 0.0,
        pad5: 0,
    };
    // (0,0,0)->(2,0,0)->(2,2,0), corner filleted r=0.5: entry
    // (1.5,0,0) tangent +X, exit (2,0.5,0) tangent +Y, x = +Z
    // everywhere (planar transport).
    let mk = |o: [f64; 3], z: [f64; 3], flip: u32, r: f64| PrimitiveMirror {
        origin: o,
        axes: [
            [0.0, 0.0, 1.0],
            [z[1] * 1.0 - z[2] * 0.0, z[2] * 0.0 - z[0] * 1.0, 0.0],
            z,
        ],
        flags: 0,
        flip_flags: flip,
        blend_radius: 1.0,
        taper: r,
        pad5: 0,
    };
    let nodes = [
        mk([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 4, 0.0),
        mk([1.5, 0.0, 0.0], [1.0, 0.0, 0.0], 4 | 8, 0.5),
        mk([2.0, 0.5, 0.0], [0.0, 1.0, 0.0], 4, 0.0),
        mk([2.0, 2.0, 0.0], [0.0, 1.0, 0.0], 4, 0.0),
    ];
    // Mid-arc (theta = 45 deg): center (1.5, 0.5, 0), radial
    // direction (s, -s, 0). Sample = arc point + 0.2*radial +
    // 0.1*worldZ -> section coords u = 0.1 (x = +Z), v = 0.2
    // (y = radial).
    let arc_pt = [1.5 + 0.5 * s, 0.5 - 0.5 * s, 0.0];
    let p = [arc_pt[0] + 0.2 * s, arc_pt[1] - 0.2 * s, 0.1];
    let q = op_curve_sweep(p, &home, &nodes);
    assert!(
        (q[0] - 10.1).abs() < 1e-9 && (q[1] - 10.2).abs() < 1e-9 && (q[2] - 10.0).abs() < 1e-9,
        "{q:?}"
    );
    // The straight runs on both sides still project normally
    // (incoming frame: z = +X, x = +Z, y = z*x = -Y -> v = -0.3).
    let q = op_curve_sweep([0.5, 0.3, 0.0], &home, &nodes);
    assert!(
        (q[0] - 10.0).abs() < 1e-9 && (q[1] - 9.7).abs() < 1e-9,
        "{q:?}"
    );
    let q = op_curve_sweep([2.3, 1.5, 0.0], &home, &nodes);
    // Frame on the outgoing straight: z = +Y, x = +Z, y = z*x = +X:
    // lateral +0.3 along world X -> v = 0.3.
    assert!(
        (q[0] - 10.0).abs() < 1e-9 && (q[1] - 10.3).abs() < 1e-9,
        "{q:?}"
    );
}

/// A CYCLIC square loop: mid-edge samples read the geometric edge frame
/// exactly, and no point gets an end cap (w stays 0 everywhere).
#[test]
fn op_curve_sweep_cyclic_loop_has_no_caps() {
    let ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let s = std::f64::consts::FRAC_1_SQRT_2;
    // Planar square (0,0)→(4,0)→(4,4)→(0,4); node tangents average the
    // adjacent edges, x = +Z at every node (planar parallel transport).
    let mk = |o: [f64; 3], z: [f64; 3]| PrimitiveMirror {
        origin: o,
        axes: [[0.0, 0.0, 1.0], [z[1], -z[0], 0.0], z],
        flags: 0,
        flip_flags: 4,
        blend_radius: 2.0,
        taper: 0.0,
        pad5: 0,
    };
    let nodes = [
        mk([0.0, 0.0, 0.0], [s, -s, 0.0]),
        mk([4.0, 0.0, 0.0], [s, s, 0.0]),
        mk([4.0, 4.0, 0.0], [-s, s, 0.0]),
        mk([0.0, 4.0, 0.0], [-s, -s, 0.0]),
    ];
    let home = PrimitiveMirror {
        origin: [0.0, 0.0, 0.0],
        axes: ident,
        flags: 2,
        flip_flags: 4 | 1, // path form, CYCLIC
        blend_radius: 0.0,
        taper: 0.0,
        pad5: 0,
    };
    // Mid-bottom-edge, offset -0.5 outward and +0.2 along world Z. The
    // mid-edge frame is z=(1,0,0), x=(0,0,1), y=cross(z,x)=(0,-1,0):
    // u = 0.2, v = 0.5 → home + (0.2, 0.5, 0).
    let q = op_curve_sweep([2.0, -0.5, 0.2], &home, &nodes);
    assert!(
        (q[0] - 0.2).abs() < 1e-9 && (q[1] - 0.5).abs() < 1e-9 && q[2].abs() < 1e-9,
        "{q:?}"
    );
    // A point "past" the seam corner still projects onto the loop with
    // w = 0 — cyclic paths have no end caps.
    let q = op_curve_sweep([-1.0, -1.0, 0.0], &home, &nodes);
    assert!(q[2].abs() < 1e-9, "cyclic cap leaked axial excess: {q:?}");
}

#[test]
fn op_elongate_taper_scales_cross_section_along_window() {
    // One-sided window [0, 2] on Z, taper 2.
    let q = op_elongate([3.0, 4.0, 0.0], 2.0, 2, 0, 2.0);
    assert_eq!(q, [3.0, 4.0, 0.0]); // window start: s = 1
    let q = op_elongate([3.0, 4.0, 2.0], 2.0, 2, 0, 2.0);
    assert!(
        (q[0] - 1.5).abs() < 1e-12 && (q[1] - 2.0).abs() < 1e-12 && q[2] == 0.0,
        "{q:?}"
    );
    let q = op_elongate([3.0, 4.0, 5.0], 2.0, 2, 0, 2.0);
    assert!(
        (q[0] - 1.5).abs() < 1e-12 && (q[1] - 2.0).abs() < 1e-12 && (q[2] - 3.0).abs() < 1e-12,
        "{q:?}"
    );
    // Below the window: untouched.
    let q = op_elongate([3.0, 4.0, -1.0], 2.0, 2, 0, 2.0);
    assert_eq!(q, [3.0, 4.0, -1.0]);
    // Zero-default and explicit 1.0 are bit-identical.
    assert_eq!(
        op_elongate([3.0, 4.0, 1.0], 2.0, 2, 0, 0.0),
        op_elongate([3.0, 4.0, 1.0], 2.0, 2, 0, 1.0)
    );
    // Shrinking taper on the X axis picks the right perpendicular pair.
    let q = op_elongate([5.0, 4.0, 6.0], 2.0, 0, 0, 0.5);
    assert!(
        (q[0] - 3.0).abs() < 1e-12 && (q[1] - 8.0).abs() < 1e-12 && (q[2] - 12.0).abs() < 1e-12,
        "{q:?}"
    );
}

/// The elongate map is 1-Lipschitz — the property that lets `deformW`
/// pass `w` through unchanged (no march-step shrink). Same dense pair
/// sweep as the revolve pin, over both modes.
#[test]
fn op_elongate_is_1_lipschitz() {
    let mut pts: Vec<[f64; 3]> = Vec::new();
    let mut t = 0.37f64;
    for _ in 0..40 {
        t = (t * 9.73 + 0.113).fract();
        let a = t * 8.0 - 4.0;
        t = (t * 9.73 + 0.113).fract();
        let b = t * 8.0 - 4.0;
        t = (t * 9.73 + 0.113).fract();
        let c = t * 8.0 - 4.0;
        pts.push([a, b, c]);
    }
    let dist = |p: [f64; 3], q: [f64; 3]| -> f64 {
        ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
    };
    for axis in 0..3usize {
        for mode in [0u32, 1u32] {
            for &len in &[0.0, 0.8, 2.5] {
                for i in 0..pts.len() {
                    for j in (i + 1)..pts.len() {
                        let da = dist(
                            op_elongate(pts[i], len, axis, mode, 0.0),
                            op_elongate(pts[j], len, axis, mode, 0.0),
                        );
                        let db = dist(pts[i], pts[j]);
                        assert!(
                            da <= db + 1e-9,
                            "expansion at axis {axis} mode {mode} len {len}: \
                             |Δmap| {da} > |Δp| {db}",
                        );
                    }
                }
            }
        }
    }
}

// ==================== lattice / FFD cage warp =========================

/// Build a cage head + payload: axis-aligned frame at `origin` with
/// world edge lengths `size` (head axes = inverse rows = 1/size),
/// `n` control points per axis, one interp code for all axes, and a
/// displacement closure over (i, j, k).
fn ffd_fixture(
    origin: [f64; 3],
    size: [f64; 3],
    n: [usize; 3],
    interp: u32,
    band: f64,
    disp: impl Fn(usize, usize, usize) -> [f64; 3],
) -> (PrimitiveMirror, Vec<PrimitiveMirror>, usize) {
    let head = PrimitiveMirror {
        origin,
        axes: [
            [1.0 / size[0], 0.0, 0.0],
            [0.0, 1.0 / size[1], 0.0],
            [0.0, 0.0, 1.0 / size[2]],
        ],
        flags: (n[0] | (n[1] << 8) | (n[2] << 16)) as u32,
        flip_flags: interp | (interp << 2) | (interp << 4),
        blend_radius: band,
        taper: 0.0,
        pad5: 0,
    };
    let count = n[0] * n[1] * n[2];
    let mut lanes: Vec<[f64; 3]> = Vec::with_capacity(count);
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                lanes.push(disp(i, j, k));
            }
        }
    }
    while !lanes.len().is_multiple_of(4) {
        lanes.push([0.0; 3]);
    }
    let payload: Vec<PrimitiveMirror> = lanes
        .chunks(4)
        .map(|c4| PrimitiveMirror {
            origin: c4[0],
            axes: [c4[1], c4[2], c4[3]],
            flags: 0,
            flip_flags: 0,
            blend_radius: 0.0,
            taper: 0.0,
            pad5: 0,
        })
        .collect();
    (head, payload, count)
}

fn sample_points() -> Vec<[f64; 3]> {
    vec![
        [0.0, 0.0, 0.0],
        [0.3, -0.2, 0.4],
        [-0.45, 0.45, -0.1],
        [0.9, 0.0, 0.0],  // in the band of a unit cage with band 0.6
        [5.0, -3.0, 2.0], // far outside
        [0.499, 0.499, 0.499],
    ]
}

/// An at-rest cage (all displacements zero) is EXACTLY the identity
/// with factor exactly 1, for every interpolation family, including
/// boundary spans and band samples — the displacement formulation
/// needs no linear-precision caveats.
#[test]
fn ffd_at_rest_is_exact_identity() {
    for interp in 0..4u32 {
        let (head, payload, count) = ffd_fixture(
            [0.2, -0.1, 0.05],
            [1.0, 1.3, 0.8],
            [3, 3, 3],
            interp,
            0.6,
            |_, _, _| [0.0; 3],
        );
        for p in sample_points() {
            let (w, f, _) = op_ffd_warp(p, &head, &payload, count);
            for a in 0..3 {
                assert_eq!(
                    w[a], p[a],
                    "interp {interp}: rest cage moved {p:?} -> {w:?}"
                );
            }
            assert_eq!(f, 1.0, "interp {interp}: rest cage factor at {p:?}");
        }
    }
}

/// Newton inverse round-trip: for a genuinely displaced cage the
/// returned x satisfies W(x) ~= p well below the voxel scale, for
/// every interpolation family.
#[test]
fn ffd_newton_round_trip() {
    for interp in 0..4u32 {
        let (head, payload, count) = ffd_fixture(
            [0.0; 3],
            [2.0, 2.0, 2.0],
            [3, 3, 3],
            interp,
            0.5,
            |i, j, k| {
                // Smooth, modest displacement field (max ~0.22 world
                // units on a 2.0-unit cage; band 0.5 > 2 * 0.22).
                let s = (i as f64 - 1.0) * 0.12 + (j as f64 - 1.0) * 0.07;
                [s, (k as f64 - 1.0) * 0.1, -s * 0.5]
            },
        );
        let cage = FfdCage::decode(&head, &payload, count).unwrap();
        for p in sample_points() {
            let (x, f, _) = op_ffd_warp(p, &head, &payload, count);
            let (w, _) = cage.forward(x);
            let err =
                ((w[0] - p[0]).powi(2) + (w[1] - p[1]).powi(2) + (w[2] - p[2]).powi(2)).sqrt();
            assert!(
                err < 1e-9,
                "interp {interp}: |W(W^-1(p)) - p| = {err} at {p:?}"
            );
            assert!((0.0..=1.0).contains(&f), "factor {f} out of range");
            assert!(f >= FFD_FACTOR_FLOOR, "factor {f} under floor");
        }
    }
}

/// Outside cage + band the warp is EXACTLY the identity at factor
/// exactly 1 (the early-out is sound because the band law keeps every
/// moved point inside cage + band).
#[test]
fn ffd_identity_outside_band() {
    let (head, payload, count) = ffd_fixture([0.0; 3], [1.0; 3], [2, 2, 2], 2, 0.4, |i, _, _| {
        [i as f64 * 0.15, 0.0, 0.0]
    });
    for p in [[0.95, 0.0, 0.0], [0.0, -2.0, 0.0], [10.0, 10.0, 10.0]] {
        let (w, f, _) = op_ffd_warp(p, &head, &payload, count);
        assert_eq!(w, p, "band-exterior sample moved");
        assert_eq!(f, 1.0);
    }
}

/// A fold-over cage (control points crossed hard) must never produce
/// a NaN — the guard keeps the last finite iterate and floors the
/// factor instead.
#[test]
fn ffd_fold_over_never_nan() {
    let (head, payload, count) = ffd_fixture(
        [0.0; 3],
        [1.0; 3],
        [2, 2, 2],
        0,
        0.1,
        // Displacement bigger than the cage: the +x face crosses the
        // -x face — det J goes negative inside.
        |i, _, _| [if i == 0 { 1.6 } else { -1.6 }, 0.0, 0.0],
    );
    for p in sample_points() {
        let (w, f, _) = op_ffd_warp(p, &head, &payload, count);
        assert!(
            w.iter().all(|v| v.is_finite()),
            "fold-over produced non-finite warp at {p:?}: {w:?}"
        );
        assert!(f.is_finite() && (FFD_FACTOR_FLOOR..=1.0).contains(&f));
    }
}

/// Within the SANE deformation envelope — the marshal-time band law
/// (band = 2x the displacement bound, gradient-boosted) — the fixed
/// 4-iteration Newton must actually CONVERGE: |W(x4) - p| well under
/// any voxel scale. A non-converged inverse returns an overshooting
/// distance the march can tunnel with (no guard covers "stopped
/// short"), so this pin is what keeps the fixed count honest. If a
/// future cage family fails it, that family needs more iterations or
/// residual compensation — not a looser pin.
#[test]
fn ffd_newton_converges_across_sane_envelope() {
    for interp in 0..4u32 {
        for &amp in &[0.05, 0.12, 0.2] {
            let band = 2.0 * amp * 1.6; // gradient-boosted band
            let (head, payload, count) = ffd_fixture(
                [0.0; 3],
                [2.0, 2.0, 2.0],
                [3, 3, 3],
                interp,
                band,
                |i, j, k| {
                    // High-frequency-ish: alternating pushes.
                    let sx = if (i + j) % 2 == 0 { amp } else { -amp };
                    [sx, (k as f64 - 1.0) * amp * 0.5, -sx * 0.4]
                },
            );
            let cage = FfdCage::decode(&head, &payload, count).unwrap();
            let mut worst = 0.0f64;
            for &p in &sample_points() {
                let (x, _, _) = op_ffd_warp(p, &head, &payload, count);
                let (w, _) = cage.forward(x);
                let err =
                    ((w[0] - p[0]).powi(2) + (w[1] - p[1]).powi(2) + (w[2] - p[2]).powi(2)).sqrt();
                worst = worst.max(err);
            }
            assert!(
                worst < 1e-6,
                "interp {interp} amp {amp}: residual {worst} — 4 \
                 iterations stalled inside the sane envelope"
            );
        }
    }
}

/// Shared fixture: a "fan bend" cage — 3x3x5 controls spanning
/// [-1, 1]^3, each z-layer rigidly rotated about the x-axis line
/// through (y=0, z=-1) by a linear share of `deg`. Band follows the
/// marshal law (2 x d_max x the interpolation family's 3-axis L1
/// basis bound: 1.355^3 for Cardinal, 1.25^3 for Catmull-Rom).
/// The continuous fan is injective on the material for bends under
/// ~114 degrees, so up to 90 degrees the inverse is well-posed
/// everywhere on the object — exactly what a user bend needs.
fn ffd_bend_fixture(interp: u32, deg: f64) -> (PrimitiveMirror, Vec<PrimitiveMirror>, usize) {
    let n = [3usize, 3, 5];
    let size = [2.0f64, 2.0, 2.0];
    let cell = [
        size[0] / (n[0] - 1) as f64,
        size[1] / (n[1] - 1) as f64,
        size[2] / (n[2] - 1) as f64,
    ];
    let th_total = deg.to_radians();
    let disp = move |i: usize, j: usize, k: usize| -> [f64; 3] {
        let r = [
            -size[0] / 2.0 + i as f64 * cell[0],
            -size[1] / 2.0 + j as f64 * cell[1],
            -size[2] / 2.0 + k as f64 * cell[2],
        ];
        let th = th_total * k as f64 / (n[2] - 1) as f64;
        let (ry, rz) = (r[1], r[2] + 1.0);
        let ny = ry * th.cos() - rz * th.sin();
        let nz = ry * th.sin() + rz * th.cos();
        [0.0, ny - ry, nz - rz]
    };
    let mut d_max = 0.0f64;
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                let d = disp(i, j, k);
                d_max = d_max.max((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
            }
        }
    }
    let overshoot = match interp {
        1 => 1.355f64.powi(3),
        3 => 1.25f64.powi(3),
        _ => 1.0,
    };
    ffd_fixture([0.0; 3], size, n, interp, 2.0 * d_max * overshoot, disp)
}

/// The inverse must CONVERGE on the deformed surface of a real bend
/// — the visible geometry, sampled as the forward images of a box
/// spanning 80% of the cage plus march-approach offsets. This is
/// the pin for the two-seed damped Newton: with the plain
/// fixed-4-iteration inverse, 25-30% of these samples stalled from
/// 60 degrees up (the bent surface evaluated as empty space — the
/// "field fails on a bend" class). Thresholds carry ~30% headroom
/// over measured stalls; the B-spline default is pinned tight.
#[test]
fn ffd_bend_inverse_converges_on_surface() {
    for interp in 0..4u32 {
        for &deg in &[30.0f64, 60.0, 90.0] {
            let (head, payload, count) = ffd_bend_fixture(interp, deg);
            let cage = FfdCage::decode(&head, &payload, count).unwrap();
            let mut tot = 0usize;
            let mut stall = 0usize;
            let mut worst = 0.0f64;
            let mut worst_rep = 0.0f64;
            let gs = 8usize;
            for a in 0..=gs {
                for b in 0..=gs {
                    for face in 0..6 {
                        let (u, v) = (
                            -0.8 + 1.6 * a as f64 / gs as f64,
                            -0.8 + 1.6 * b as f64 / gs as f64,
                        );
                        let s = match face {
                            0 => [-0.8, u, v],
                            1 => [0.8, u, v],
                            2 => [u, -0.8, v],
                            3 => [u, 0.8, v],
                            4 => [u, v, -0.8],
                            _ => [u, v, 0.8],
                        };
                        let (img, jac) = cage.forward(s);
                        let axis = face / 2;
                        let sgn = if face % 2 == 0 { -1.0 } else { 1.0 };
                        let nrm = [jac[0][axis] * sgn, jac[1][axis] * sgn, jac[2][axis] * sgn];
                        let nl = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2])
                            .sqrt()
                            .max(1e-9);
                        for &off in &[0.0f64, 0.05, 0.2] {
                            let p = [
                                img[0] + off * nrm[0] / nl,
                                img[1] + off * nrm[1] / nl,
                                img[2] + off * nrm[2] / nl,
                            ];
                            tot += 1;
                            // Convergence is pinned on the TRUE
                            // iterate error; the REPORTED residual
                            // additionally folds the sheet-flip
                            // ambiguity gap (protection, not a
                            // stall) and gets its own band bound.
                            let (_, _, rep, res) = op_ffd_warp_full(p, &head, &payload, count);
                            worst = worst.max(res);
                            worst_rep = worst_rep.max(rep);
                            if res > 1e-3 {
                                stall += 1;
                            }
                        }
                    }
                }
            }
            // 30 degrees: exact everywhere, every family. Stronger
            // bends keep bounded stall pockets near the inner crease
            // (residual-compensated at march time), never more than
            // the measured fraction + headroom.
            let cap = if deg <= 30.0 {
                0
            } else if interp == 2 {
                // Blender's default family is the tight pin.
                if deg <= 60.0 {
                    tot / 100
                } else {
                    tot / 12
                }
            } else if deg <= 60.0 {
                tot / 12
            } else {
                tot / 9
            };
            assert!(
                stall <= cap,
                "interp {interp} bend {deg}: {stall}/{tot} on-surface stalls (cap {cap})"
            );
            assert!(
                worst < cage.band,
                "interp {interp} bend {deg}: residual {worst} at/above band {}",
                cage.band
            );
            assert!(
                worst_rep <= cage.band + 1e-12,
                "interp {interp} bend {deg}: reported residual {worst_rep} \
                 above band {} — the flip fold's cap leaked",
                cage.band
            );
        }
    }
}

/// The basis CLAMP restores the marshal-law displacement bound
/// GLOBALLY: |W(x) - x| <= d_max (taper lane, overshoot included)
/// for samples far outside the cage too. Unclamped basis
/// polynomials extrapolate cubically — band samples a few cage
/// units out saw displacements of 1000x the controls, and Newton
/// iterates that crossed a face rocketed off (every >= 60-degree
/// bend diverged). Guards the clamp against regression.
/// `forward_pos` must be BIT-equal to `forward().0`: the position-only
/// tap loop (`ffd_disp`) drops the gradient accumulators but keeps
/// every op feeding `disp` identical in kind and order. This is the
/// per-twin proof for the WGSL `ffdForwardPos` mirror (which cannot be
/// bit-asserted from here — the lattice vm_parity tapes and pixel
/// gates pin it end-to-end).
#[test]
fn forward_pos_bitwise() {
    for &(interp, deg) in &[(0u32, 30.0f64), (2, 60.0), (2, 90.0), (1, 45.0), (3, 90.0)] {
        let (head, payload, count) = ffd_bend_fixture(interp, deg);
        let cage = FfdCage::decode(&head, &payload, count).unwrap();
        let gs = 6usize;
        for a in 0..=gs {
            for b in 0..=gs {
                for c in 0..=gs {
                    let x = [
                        -1.5 + 3.0 * a as f64 / gs as f64,
                        -1.5 + 3.0 * b as f64 / gs as f64,
                        -1.5 + 3.0 * c as f64 / gs as f64,
                    ];
                    let full = cage.forward(x).0;
                    let pos = cage.forward_pos(x);
                    for r in 0..3 {
                        assert_eq!(
                            full[r].to_bits(),
                            pos[r].to_bits(),
                            "forward_pos diverged from forward at {x:?} \
                             (interp {interp}, bend {deg})"
                        );
                    }
                }
            }
        }
    }
}

/// The Newton-run rewrite (seed residual folded into iteration 0's
/// forward eval + stall-break when no backtracking candidate improves)
/// is a pure-function identity: both loop shapes, run side by side on
/// real bent cages, must return bit-identical (x, e, inv) state. This
/// pins the TRANSFORM's math; the shipped closure is the same shape by
/// review, and the lattice vm_parity tapes pin the shipped bits
/// end-to-end on both twins.
#[test]
fn newton_stall_break_is_identity() {
    for &(interp, deg) in &[(0u32, 90.0f64), (2, 60.0), (2, 90.0)] {
        let (head, payload, count) = ffd_bend_fixture(interp, deg);
        let cage = FfdCage::decode(&head, &payload, count).unwrap();
        let gs = 5usize;
        for a in 0..=gs {
            for b in 0..=gs {
                for c in 0..=gs {
                    let p = [
                        -1.4 + 2.8 * a as f64 / gs as f64,
                        -1.4 + 2.8 * b as f64 / gs as f64,
                        -1.4 + 2.8 * c as f64 / gs as f64,
                    ];
                    let err_at = |x: [f64; 3]| -> f64 {
                        let w = cage.forward_pos(x);
                        ((w[0] - p[0]).powi(2) + (w[1] - p[1]).powi(2) + (w[2] - p[2]).powi(2))
                            .sqrt()
                    };
                    // OLD shape: seed scored via err_at, unconditional
                    // FFD_NEWTON_ITERS iterations, no stall-break.
                    let reference = {
                        let mut x = p;
                        let mut e_now = err_at(p);
                        let mut last_inv: Option<[[f64; 3]; 3]> = None;
                        for _ in 0..FFD_NEWTON_ITERS {
                            let (w, jac) = cage.forward(x);
                            let e = [w[0] - p[0], w[1] - p[1], w[2] - p[2]];
                            let Some(inv) = mat3_inverse(&jac) else {
                                last_inv = None;
                                break;
                            };
                            last_inv = Some(inv);
                            let dx = [
                                inv[0][0] * e[0] + inv[0][1] * e[1] + inv[0][2] * e[2],
                                inv[1][0] * e[0] + inv[1][1] * e[1] + inv[1][2] * e[2],
                                inv[2][0] * e[0] + inv[2][1] * e[1] + inv[2][2] * e[2],
                            ];
                            for &sc in &FFD_BACKTRACK {
                                let xs = [x[0] - sc * dx[0], x[1] - sc * dx[1], x[2] - sc * dx[2]];
                                let es = err_at(xs);
                                if es < e_now {
                                    x = xs;
                                    e_now = es;
                                    break;
                                }
                            }
                        }
                        (x, e_now, last_inv)
                    };
                    // NEW shape: fold + stall-break (the shipped form).
                    let rewritten = {
                        let mut x = p;
                        let (mut w, mut jac) = cage.forward(p);
                        let mut e_now =
                            ((w[0] - p[0]).powi(2) + (w[1] - p[1]).powi(2) + (w[2] - p[2]).powi(2))
                                .sqrt();
                        let mut last_inv: Option<[[f64; 3]; 3]> = None;
                        for it in 0..FFD_NEWTON_ITERS {
                            if it > 0 {
                                let f = cage.forward(x);
                                w = f.0;
                                jac = f.1;
                            }
                            let e = [w[0] - p[0], w[1] - p[1], w[2] - p[2]];
                            let Some(inv) = mat3_inverse(&jac) else {
                                last_inv = None;
                                break;
                            };
                            last_inv = Some(inv);
                            let dx = [
                                inv[0][0] * e[0] + inv[0][1] * e[1] + inv[0][2] * e[2],
                                inv[1][0] * e[0] + inv[1][1] * e[1] + inv[1][2] * e[2],
                                inv[2][0] * e[0] + inv[2][1] * e[1] + inv[2][2] * e[2],
                            ];
                            let mut improved = false;
                            for &sc in &FFD_BACKTRACK {
                                let xs = [x[0] - sc * dx[0], x[1] - sc * dx[1], x[2] - sc * dx[2]];
                                let es = err_at(xs);
                                if es < e_now {
                                    x = xs;
                                    e_now = es;
                                    improved = true;
                                    break;
                                }
                            }
                            if !improved {
                                break;
                            }
                        }
                        (x, e_now, last_inv)
                    };
                    assert_eq!(
                        reference.0.map(f64::to_bits),
                        rewritten.0.map(f64::to_bits),
                        "iterate diverged at {p:?} (interp {interp}, bend {deg})"
                    );
                    assert_eq!(
                        reference.1.to_bits(),
                        rewritten.1.to_bits(),
                        "residual diverged at {p:?}"
                    );
                    assert_eq!(
                        reference.2.map(|m| m.map(|r| r.map(f64::to_bits))),
                        rewritten.2.map(|m| m.map(|r| r.map(f64::to_bits))),
                        "inverse diverged at {p:?}"
                    );
                }
            }
        }
    }
}

/// The sheet-flip fold: where BOTH Newton runs converge to preimages
/// farther apart than the 0.05-cell gate (the fold caustic's double
/// image — a strong bend provably has them), the REPORTED residual
/// must carry the ambiguity gap, bounded by the band; where the fold
/// does not fire, reported == true error exactly. The at-rest cage
/// never arms the second run, so the exact-identity pin (reported
/// residual 0.0) is untouched by construction.
#[test]
fn ffd_flip_fold_protects_and_stays_banded() {
    let (head, payload, count) = ffd_bend_fixture(0, 90.0);
    let cage = FfdCage::decode(&head, &payload, count).unwrap();
    let mut fired = 0usize;
    let gs = 10usize;
    for a in 0..=gs {
        for b in 0..=gs {
            for c in 0..=gs {
                let p = [
                    -1.4 + 2.8 * a as f64 / gs as f64,
                    -1.4 + 2.8 * b as f64 / gs as f64,
                    -1.4 + 2.8 * c as f64 / gs as f64,
                ];
                let (_, _, rep, res) = op_ffd_warp_full(p, &head, &payload, count);
                assert!(
                    rep + 1e-15 >= res,
                    "reported residual {rep} below true error {res} at {p:?}"
                );
                assert!(
                    rep <= cage.band + 1e-12,
                    "reported residual {rep} above band {} at {p:?}",
                    cage.band
                );
                if rep > res + 1e-9 {
                    fired += 1;
                }
            }
        }
    }
    assert!(
        fired > 0,
        "the 90-degree bend exposed no flip-fold samples — the \
         ambiguity protection is dead"
    );
}

/// LOCKSTEP with vm_parity's `tape_lattice_flip` (same constants, f64):
/// the tape's bend field must ARM the second Newton run and FIRE the
/// sheet-flip fold somewhere on the tape's own sample envelope —
/// otherwise the GPU tape's biased posture pins nothing (the first
/// tape had exactly that hole: every sample sat nearest an
/// undisplaced control and run_b never armed).
#[test]
fn lattice_flip_tape_geometry_arms_and_folds() {
    let n = [3usize, 3, 5];
    let size = [2.0f64, 2.0, 2.0];
    let cell = size[2] / 4.0;
    let th_total = 90.0f64.to_radians();
    let disp = move |_i: usize, j: usize, k: usize| -> [f64; 3] {
        let ry = -size[1] / 2.0 + j as f64 * (size[1] / 2.0);
        let rz = -size[2] / 2.0 + k as f64 * cell + 1.0;
        let th = th_total * k as f64 / 4.0;
        let ny = ry * th.cos() - rz * th.sin();
        let nz = ry * th.sin() + rz * th.cos();
        [0.0, ny - ry, nz - rz]
    };
    let (head, payload, count) = ffd_fixture([0.0; 3], size, n, 2, 3.06, disp);
    let mut fired = 0usize;
    let gs = 8usize;
    for a in 0..=gs {
        for b in 0..=gs {
            for c in 0..=gs {
                let p = [
                    -2.6 + 5.2 * a as f64 / gs as f64,
                    -2.6 + 5.2 * b as f64 / gs as f64,
                    -2.6 + 5.2 * c as f64 / gs as f64,
                ];
                let (_, _, rep, res) = op_ffd_warp_full(p, &head, &payload, count);
                if rep > res + 1e-9 {
                    fired += 1;
                }
            }
        }
    }
    assert!(
        fired > 0,
        "the lattice_flip tape geometry never fires the flip fold — \
         the GPU biased posture pins nothing"
    );
}

/// An at-rest cage is the identity, so every sampled determinant must be
/// exactly 1. Not "approximately": the marshal stores DISPLACEMENTS, so a
/// rest cage adds literal zeros and the Jacobian is the identity by
/// construction. Anything else means the probe is measuring the wrong map.
#[test]
fn injectivity_of_a_rest_cage_is_exactly_one() {
    for interp in 0..4u32 {
        let (head, payload, count) =
            ffd_fixture([0.0; 3], [1.6; 3], [3, 3, 3], interp, 0.0, |_, _, _| {
                [0.0; 3]
            });
        let v = ffd_cage_injectivity(&head, &payload, count, 4).expect("decodes");
        assert!(v.samples > 0, "probe evaluated nothing (interp {interp})");
        assert_eq!(
            v.min_det, 1.0,
            "rest cage is not the identity (interp {interp}, at {:?})",
            v.min_at
        );
        assert!(!v.folded(), "rest cage reported folded (interp {interp})");
    }
}

/// A displacement small against the control spacing stays invertible. This
/// is the regime the whole march-time inverse is built for, so if the
/// probe calls THIS folded it is useless as a guard.
#[test]
fn injectivity_survives_a_mild_pull() {
    // 3^3 cage of size 1.6 => cell 0.8. Pull one corner by 0.1 = 1/8 cell.
    let (head, payload, count) =
        ffd_fixture([0.0; 3], [1.6; 3], [3, 3, 3], 2, 2.0 * 0.1, |i, j, k| {
            if (i, j, k) == (2, 2, 2) {
                [0.1, 0.0, 0.0]
            } else {
                [0.0; 3]
            }
        });
    let v = ffd_cage_injectivity(&head, &payload, count, 4).expect("decodes");
    assert!(
        !v.folded(),
        "a 1/8-cell pull was called a fold (min_det {} at {:?})",
        v.min_det,
        v.min_at
    );
}

/// A curl-like cage that FOLDS while every neighbour difference is small —
/// the deterministic counterexample that retired the neighbour metric as a
/// safety test.
///
/// x-displacement varies along w, y along u, z along v, so the Jacobian is
/// almost purely OFF-DIAGONAL: `det(I + A) = 1 + abc`, which three modest
/// terms drive negative together. No single axis looks unusual, which is
/// precisely why a per-axis scalar cannot see it. Measured on the default
/// b-spline family at 1.10 cells: `min_det = -0.29`.
#[test]
fn a_curl_field_folds_and_the_jacobian_guard_sees_it() {
    let a = 1.1f64;
    let cell = 0.8f64;
    let (head, payload, count) = ffd_fixture([0.0; 3], [1.6; 3], [3, 3, 3], 2, 4.0, |i, j, k| {
        [
            -a * cell * (k as f64 - 1.0),
            -a * cell * (i as f64 - 1.0),
            -a * cell * (j as f64 - 1.0),
        ]
    });
    let probe = ffd_cage_injectivity(&head, &payload, count, 6).expect("decodes");
    assert!(
        probe.folded(),
        "the counterexample stopped folding (min_det {}) — re-derive it \
         before trusting any guard calibrated against it",
        probe.min_det
    );
    let margin = ffd_cage_fold_margin(&head, &payload, count).expect("decodes");
    assert!(
        margin > FFD_FOLD_MARGIN_LIMIT,
        "the Jacobian guard ACCEPTS a cage measured to fold (margin \
         {margin:.3} <= {FFD_FOLD_MARGIN_LIMIT}) — folds are authorable again"
    );
}

/// The guard must reject every cage the sampled probe calls folded, across
/// the shapes that actually fold: opposed neighbours, a lone pull, and the
/// curl field. Sampling is the diagnostic; this is the direction that has to
/// hold.
#[test]
fn the_jacobian_guard_rejects_every_shape_that_folds() {
    let cell = 0.8f64;
    let shapes: Vec<(&str, Box<dyn Fn(usize, usize, usize) -> [f64; 3]>, f64)> = vec![
        (
            "opposed",
            Box::new(|i, j, k| {
                if (i, j, k) == (1, 1, 1) {
                    [1.6, 0.0, 0.0]
                } else if (i, j, k) == (2, 1, 1) {
                    [-1.6, 0.0, 0.0]
                } else {
                    [0.0; 3]
                }
            }),
            6.4,
        ),
        (
            "curl",
            Box::new(move |i, j, k| {
                [
                    -1.1 * cell * (k as f64 - 1.0),
                    -1.1 * cell * (i as f64 - 1.0),
                    -1.1 * cell * (j as f64 - 1.0),
                ]
            }),
            4.0,
        ),
    ];
    for (name, f, band) in shapes {
        for interp in 0..4u32 {
            let (head, payload, count) =
                ffd_fixture([0.0; 3], [1.6; 3], [3, 3, 3], interp, band, &f);
            let probe = ffd_cage_injectivity(&head, &payload, count, 6).expect("decodes");
            if !probe.folded() {
                continue;
            }
            let margin = ffd_cage_fold_margin(&head, &payload, count).expect("decodes");
            assert!(
                margin > FFD_FOLD_MARGIN_LIMIT,
                "{name}/interp{interp}: folds (min_det {:.4}) but the guard \
                 allows it (margin {margin:.3})",
                probe.min_det
            );
        }
    }
}

/// What the Jacobian bound READS at each shape's measured fold point — the
/// number that decides whether it can be a clamp.
/// `cargo test -p eas3l-sdf --lib fold_bound_at_measured_folds -- --ignored --nocapture`
#[test]
#[ignore = "diagnostic"]
fn fold_bound_at_measured_folds() {
    let cell = 0.8f64;
    println!(
        "{:<10} {:>9} {:>10} {:>10}",
        "shape", "interp", "cells", "bound"
    );
    for interp in 0..4u32 {
        // lone pull: scan to its fold
        for step in 1..80 {
            let d = 0.05 * step as f64;
            let (h, p, c) =
                ffd_fixture([0.0; 3], [1.6; 3], [3, 3, 3], interp, 2.0 * d, |i, j, k| {
                    if (i, j, k) == (1, 1, 1) {
                        [d, 0.0, 0.0]
                    } else {
                        [0.0; 3]
                    }
                });
            if ffd_cage_injectivity(&h, &p, c, 6)
                .map(|v| v.folded())
                .unwrap_or(false)
            {
                let b = ffd_cage_fold_margin(&h, &p, c).unwrap();
                println!(
                    "{:<10} {:>9} {:>10.2} {:>10.2}",
                    "lone",
                    interp,
                    d / cell,
                    b
                );
                break;
            }
        }
        for step in 1..40 {
            let a = 0.1 * step as f64;
            let (h, p, c) = ffd_fixture([0.0; 3], [1.6; 3], [3, 3, 3], interp, 4.0, |i, j, k| {
                [
                    -a * cell * (k as f64 - 1.0),
                    -a * cell * (i as f64 - 1.0),
                    -a * cell * (j as f64 - 1.0),
                ]
            });
            if ffd_cage_injectivity(&h, &p, c, 6)
                .map(|v| v.folded())
                .unwrap_or(false)
            {
                let b = ffd_cage_fold_margin(&h, &p, c).unwrap();
                println!("{:<10} {:>9} {:>10.2} {:>10.2}", "curl", interp, a, b);
                break;
            }
        }
    }
}

/// A rest cage has no Jacobian to bound.
#[test]
fn fold_margin_of_a_rest_cage_is_zero() {
    let (head, payload, count) =
        ffd_fixture([0.0; 3], [1.6; 3], [3, 3, 3], 2, 0.0, |_, _, _| [0.0; 3]);
    assert_eq!(ffd_cage_fold_margin(&head, &payload, count), Some(0.0));
}

/// Rebuild a one-control-displaced cage so the clamp's answer can be fed
/// straight back through [`ffd_cage_fold_margin`] — the clamp is only
/// meaningful if the cage it produces is one that guard approves.
fn dragged(
    n: [usize; 3],
    size: [f64; 3],
    interp: u32,
    moved: (usize, usize, usize),
    d: [f64; 3],
    rest: impl Fn(usize, usize, usize) -> [f64; 3],
) -> (PrimitiveMirror, Vec<PrimitiveMirror>, usize) {
    ffd_fixture([0.0; 3], size, n, interp, 4.0, move |i, j, k| {
        if (i, j, k) == moved {
            d
        } else {
            rest(i, j, k)
        }
    })
}

/// A drag that stays inside the fold bound is not touched: the clamp must be
/// invisible for the edits that make up almost all authoring.
#[test]
fn a_drag_inside_the_fold_limit_is_not_clamped() {
    let (head, payload, count) = dragged([3, 3, 3], [1.6; 3], 2, (1, 1, 1), [0.0; 3], |_, _, _| {
        [0.0; 3]
    });
    let small = [0.1, 0.0, 0.0];
    // Self-consistent rather than against a hardcoded headroom: author the
    // candidate, confirm the guard is happy with it, then require the clamp
    // to leave that same drag alone. The two can never disagree.
    let (hc, pc, cc) = dragged([3, 3, 3], [1.6; 3], 2, (1, 1, 1), small, |_, _, _| [0.0; 3]);
    let margin = ffd_cage_fold_margin(&hc, &pc, cc).expect("decodes");
    assert!(
        margin <= FFD_FOLD_MARGIN_LIMIT,
        "fixture is not actually inside the bound (margin {margin:.3})"
    );
    let t = ffd_drag_clamp_t(&head, &payload, count, 13, [0.0; 3], small).expect("decodes");
    assert_eq!(t, 1.0, "a drag the guard approves was still clamped");
}

/// A drag PAST the bound lands ON it — and the cage that results is one the
/// guard approves. That round trip is the whole contract: clamp and guard
/// must agree, or the tool reports a fold in a cage it just authored.
#[test]
fn a_clamped_drag_lands_on_the_fold_bound() {
    let (head, payload, count) = dragged([3, 3, 3], [1.6; 3], 2, (1, 1, 1), [0.0; 3], |_, _, _| {
        [0.0; 3]
    });
    let far = [10.0, 0.0, 0.0];
    let t = ffd_drag_clamp_t(&head, &payload, count, 13, [0.0; 3], far).expect("decodes");
    assert!(t > 0.0 && t < 1.0, "a 10-unit pull was not clamped (t {t})");

    let landed = [far[0] * t, far[1] * t, far[2] * t];
    let (h2, p2, c2) = dragged([3, 3, 3], [1.6; 3], 2, (1, 1, 1), landed, |_, _, _| {
        [0.0; 3]
    });
    let margin = ffd_cage_fold_margin(&h2, &p2, c2).expect("decodes");
    assert!(
        margin <= FFD_FOLD_MARGIN_LIMIT + 1e-6,
        "clamped drag is still past the bound (margin {margin:.6})"
    );
    assert!(
        margin > FFD_FOLD_MARGIN_LIMIT - 1e-3,
        "clamped drag stopped well short of the bound (margin {margin:.6}) — \
         the bisection is not finding the endpoint"
    );
}

/// The clamp reads the cage's OWN per-axis cell, so a non-uniform box is
/// judged per axis rather than by some average — and a sheared frame (a
/// non-orthogonal owner matrix) is handled by construction, because the
/// metric compares world displacements against world cell lengths.
#[test]
fn the_clamp_respects_a_non_uniform_and_sheared_cage_frame() {
    let n = [3usize, 3, 3];
    let count = n[0] * n[1] * n[2];
    let head = PrimitiveMirror {
        origin: [0.0; 3],
        // Deliberately NOT orthogonal: row 1 carries a shear term.
        axes: [
            [1.0 / 0.4, 0.0, 0.0],
            [0.35, 1.0 / 2.0, 0.0],
            [0.0, 0.0, 1.0 / 1.2],
        ],
        flags: (n[0] | (n[1] << 8) | (n[2] << 16)) as u32,
        flip_flags: 2 | (2 << 2) | (2 << 4),
        blend_radius: 4.0,
        taper: 0.0,
        pad5: 0,
    };
    let payload: Vec<PrimitiveMirror> = (0..count.div_ceil(4))
        .map(|_| PrimitiveMirror {
            origin: [0.0; 3],
            axes: [[0.0; 3]; 3],
            flags: 0,
            flip_flags: 0,
            blend_radius: 0.0,
            taper: 0.0,
            pad5: 0,
        })
        .collect();
    let far = [0.0, 9.0, 0.0];
    let t = ffd_drag_clamp_t(&head, &payload, count, 13, [0.0; 3], far).expect("decodes");
    assert!(t > 0.0 && t < 1.0, "a 9-unit pull was not clamped (t {t})");

    // Feed the clamped cage back through the guard it must satisfy.
    let landed = [far[0] * t, far[1] * t, far[2] * t];
    let mut lanes = vec![[0.0f64; 3]; count];
    lanes[13] = landed;
    while !lanes.len().is_multiple_of(4) {
        lanes.push([0.0; 3]);
    }
    let p2: Vec<PrimitiveMirror> = lanes
        .chunks(4)
        .map(|c4| PrimitiveMirror {
            origin: c4[0],
            axes: [c4[1], c4[2], c4[3]],
            flags: 0,
            flip_flags: 0,
            blend_radius: 0.0,
            taper: 0.0,
            pad5: 0,
        })
        .collect();
    let margin = ffd_cage_fold_margin(&head, &p2, count).expect("decodes");
    assert!(
        margin <= FFD_FOLD_MARGIN_LIMIT + 1e-6,
        "clamped drag on a sheared frame is past the bound (margin {margin:.9})"
    );
}

/// An ALREADY-FOLDED cage — a saved scene, or one pushed over by an interp
/// switch — must stay editable. The clamp relaxes its bound to whatever the
/// cage already is, so a drag that improves the bound runs in full and one
/// that would worsen it is held. Freezing the control instead reads as a
/// hang; letting it through would make one enum click a permanent bypass.
#[test]
fn an_already_folded_cage_is_repaired_rather_than_frozen() {
    // Opposed neighbours far past the b-spline fold: ~3.9 cells apart.
    let big = 8.0;
    let rest = move |i: usize, j: usize, k: usize| {
        if (i, j, k) == (2, 1, 1) {
            [-big, 0.0, 0.0]
        } else {
            [0.0; 3]
        }
    };
    let (head, payload, count) = dragged([3, 3, 3], [1.6; 3], 2, (1, 1, 1), [big, 0.0, 0.0], rest);
    let start = [big, 0.0, 0.0];
    assert!(
        ffd_cage_injectivity(&head, &payload, count, 4)
            .expect("decodes")
            .folded(),
        "fixture is not actually folded"
    );
    assert!(
        ffd_cage_fold_margin(&head, &payload, count).expect("decodes") > FFD_FOLD_MARGIN_LIMIT,
        "fixture is not past the bound the clamp reads"
    );

    // Dragging back toward the neighbour reduces the bound: allowed whole.
    let better =
        ffd_drag_clamp_t(&head, &payload, count, 13, start, [0.0, 0.0, 0.0]).expect("decodes");
    assert_eq!(better, 1.0, "a repairing drag was clamped (t {better})");

    // Dragging further apart would worsen it: held, and strictly movable.
    let worse = ffd_drag_clamp_t(&head, &payload, count, 13, start, [big + 6.0, 0.0, 0.0])
        .expect("decodes");
    assert!(
        worse < 1.0,
        "a worsening drag on a folded cage was let through (t {worse})"
    );
}

/// Degenerate inputs must read as "do not clamp", never as "clamp to zero" —
/// a `None` the caller mistakes for 0.0 freezes every dot on the cage.
#[test]
fn the_clamp_declines_rather_than_freezing_on_bad_input() {
    let (head, payload, count) = dragged([3, 3, 3], [1.6; 3], 2, (1, 1, 1), [0.0; 3], |_, _, _| {
        [0.0; 3]
    });
    assert_eq!(
        ffd_drag_clamp_t(&head, &payload, count, count, [0.0; 3], [1.0, 0.0, 0.0]),
        None,
        "an out-of-range control index must decline"
    );
    assert_eq!(
        ffd_drag_clamp_t(&head, &payload, count, 13, [0.0; 3], [f64::NAN, 0.0, 0.0]),
        None,
        "a non-finite endpoint must decline"
    );
    assert_eq!(
        ffd_drag_clamp_t(&head, &payload, count, 13, [0.5, 0.0, 0.0], [0.5, 0.0, 0.0]),
        Some(1.0),
        "a zero-length drag has nothing to clamp"
    );
}

/// CALIBRATION — prints the fold threshold as a multiple of the cage cell, per
/// interpolation family and resolution.
/// `#[ignore]`d: it is a measuring instrument, not a gate. Run with
/// `cargo test -p eas3l-sdf --lib fold_threshold_table -- --ignored --nocapture`.
#[test]
#[ignore = "diagnostic: prints the fold-threshold table"]
fn fold_threshold_table() {
    let names = ["linear", "cardinal", "bspline", "catmull"];
    println!("interp     n  cell    fold_at  rel/cell");
    for interp in 0..4u32 {
        for &n in &[3usize, 4, 5, 6] {
            let size = 1.6f64;
            let cell = size / (n - 1) as f64;
            let mut found = None;
            // opposed adjacent pair: the measured fold mode
            for step in 0..200 {
                let d = 0.02 * (step + 1) as f64;
                let (head, payload, count) = ffd_fixture(
                    [0.0; 3],
                    [size; 3],
                    [n, n, n],
                    interp,
                    2.0 * d,
                    |i, j, k| {
                        let m = n / 2;
                        if (i, j, k) == (m, m, m) {
                            [d, 0.0, 0.0]
                        } else if i == m + 1 && j == m && k == m {
                            [-d, 0.0, 0.0]
                        } else {
                            [0.0; 3]
                        }
                    },
                );
                if let Some(v) = ffd_cage_injectivity(&head, &payload, count, 6) {
                    if v.folded() {
                        found = Some(d);
                        break;
                    }
                }
            }
            match found {
                Some(d) => println!(
                    "{:<10} {n}  {cell:.3}   {d:.3}    {:.2}",
                    names[interp as usize],
                    2.0 * d / cell
                ),
                None => println!("{:<10} {n}  {cell:.3}   none", names[interp as usize]),
            }
        }
    }
}

/// CALIBRATION for the DRAG shape specifically — the one the authoring clamp
/// actually meets. `fold_threshold_table` above measures the adversarial
/// shape (two controls pulled in OPPOSITE directions); a drag moves ONE
/// control against whatever its neighbours happen to be.
///
/// Prints, per family and resolution, the fold point of a lone pull and of a
/// one-sided pull against a STATIONARY displaced neighbour (the realistic
/// worst case for a drag: the user has already moved the neighbour and is now
/// dragging its partner away), both as a ratio in cells. `#[ignore]`d: a
/// measuring instrument, not a gate.
/// `cargo test -p eas3l-sdf --lib drag_shape_fold_threshold_table -- --ignored --nocapture`
#[test]
#[ignore = "diagnostic: prints the drag-shape fold-threshold table"]
fn drag_shape_fold_threshold_table() {
    let names = ["linear", "cardinal", "bspline", "catmull"];
    println!("interp     n  lone_folds_at  onesided_folds_at  (ratios in cells)");
    for interp in 0..4u32 {
        for &n in &[3usize, 4, 5, 6] {
            let size = 1.6f64;
            let cell = size / (n - 1) as f64;
            let m = n / 2;
            // Shape A: one control pulled, every neighbour at rest.
            let mut lone = None;
            for step in 0..200 {
                let d = 0.02 * (step + 1) as f64;
                let (head, payload, count) = ffd_fixture(
                    [0.0; 3],
                    [size; 3],
                    [n, n, n],
                    interp,
                    2.0 * d,
                    |i, j, k| {
                        if (i, j, k) == (m, m, m) {
                            [d, 0.0, 0.0]
                        } else {
                            [0.0; 3]
                        }
                    },
                );
                if let Some(v) = ffd_cage_injectivity(&head, &payload, count, 6) {
                    if v.folded() {
                        lone = Some(d / cell);
                        break;
                    }
                }
            }
            // Shape B: the dragged control moves away from a neighbour that
            // is already displaced and STAYS PUT — same relative shear as the
            // opposed pair, but only one control is under the cursor, so the
            // band grows with a single d_max rather than two.
            let mut onesided = None;
            for step in 0..200 {
                let d = 0.02 * (step + 1) as f64;
                let held = 0.4f64;
                let (head, payload, count) = ffd_fixture(
                    [0.0; 3],
                    [size; 3],
                    [n, n, n],
                    interp,
                    2.0 * d.max(held),
                    |i, j, k| {
                        if (i, j, k) == (m, m, m) {
                            [d, 0.0, 0.0]
                        } else if i == m + 1 && j == m && k == m {
                            [-held, 0.0, 0.0]
                        } else {
                            [0.0; 3]
                        }
                    },
                );
                if let Some(v) = ffd_cage_injectivity(&head, &payload, count, 6) {
                    if v.folded() {
                        onesided = Some((d + held) / cell);
                        break;
                    }
                }
            }
            let fmt = |r: Option<f64>| match r {
                Some(v) => format!("{v:.2}"),
                None => "none".to_string(),
            };
            println!(
                "{:<10} {n}  {:<14} {}",
                names[interp as usize],
                fmt(lone),
                fmt(onesided)
            );
        }
    }
}

/// The fold mode is a SHEAR between neighbours, not a big absolute pull.
///
/// Measured 2026-08-11 by scanning both shapes: a single control dragged in
/// one direction does NOT fold at any magnitude tried, because the marshal
/// grows the falloff band with `d_max` (`band = 2*d_max`) and the wider band
/// keeps the blend a diffeomorphism. Opposed ADJACENT controls do fold —
/// 3^3 (cell 0.8) at d = 1.35, 5^3 (cell 0.4) at d = 0.8, i.e. once the
/// RELATIVE displacement across one cell reaches roughly 3.4-4 cells.
///
/// This is the case the live report hit (a cage whose wireframe visibly
/// self-crosses).
#[test]
fn injectivity_detects_an_opposed_neighbour_fold() {
    let d = 1.6f64; // past the measured 1.35 threshold for this cage
    let (head, payload, count) =
        ffd_fixture([0.0; 3], [1.6; 3], [3, 3, 3], 2, 2.0 * d, |i, j, k| {
            if (i, j, k) == (1, 1, 1) {
                [d, 0.0, 0.0]
            } else if (i, j, k) == (2, 1, 1) {
                [-d, 0.0, 0.0]
            } else {
                [0.0; 3]
            }
        });
    let v = ffd_cage_injectivity(&head, &payload, count, 4).expect("decodes");
    assert!(
        v.folded(),
        "opposed neighbours at {d} did not register as a fold \
         (min_det {} at {:?}, {} samples)",
        v.min_det,
        v.min_at,
        v.samples
    );
}

/// The counterpart: on a B-SPLINE cage, pulling one control 2.5 cells is
/// safe — that family stays inside its control hull and does not fold until
/// ~3.4 cells (`drag_shape_fold_threshold_table`).
///
/// READ THE FAMILY QUALIFIER. This test was originally written as "pulling
/// ONE control hard is safe", and that generalisation is FALSE: cardinal and
/// Catmull-Rom fold a lone pull at ~0.75-0.8 cells, linear at ~1.0. What
/// survives is the design conclusion it was cited for — the fold tracks the
/// RELATIVE displacement across a cell. For a lone pull that difference IS the
/// magnitude, so this cage is safe at 2.5 cells only because a b-spline folds
/// past 3.4.
#[test]
fn injectivity_tolerates_a_large_single_control_pull() {
    let d = 2.0f64; // 2.5 cells on a 0.8 cell, one direction only
    let (head, payload, count) =
        ffd_fixture([0.0; 3], [1.6; 3], [3, 3, 3], 2, 2.0 * d, |i, j, k| {
            if (i, j, k) == (2, 2, 2) {
                [d, 0.0, 0.0]
            } else {
                [0.0; 3]
            }
        });
    let v = ffd_cage_injectivity(&head, &payload, count, 4).expect("decodes");
    assert!(
        !v.folded(),
        "a single-direction pull folded (min_det {}) - if this is now real, \
         the guard design in the plan needs revisiting",
        v.min_det
    );
}

/// The sampling rate is bounded, so a big cage answers instead of hanging.
#[test]
fn injectivity_stays_within_its_sample_budget() {
    let (head, payload, count) =
        ffd_fixture([0.0; 3], [1.6; 3], [8, 8, 8], 2, 0.0, |_, _, _| [0.0; 3]);
    let v = ffd_cage_injectivity(&head, &payload, count, 8).expect("decodes");
    assert!(
        v.samples <= FFD_INJECTIVITY_BUDGET,
        "probe ran {} samples, over the {FFD_INJECTIVITY_BUDGET} budget",
        v.samples
    );
}

#[test]
fn ffd_band_displacement_bounded() {
    for interp in 0..4u32 {
        let (head, payload, count) = ffd_bend_fixture(interp, 90.0);
        let cage = FfdCage::decode(&head, &payload, count).unwrap();
        let d_max = 0.5 * cage.band; // band = 2 x d_max by the law
        let g = 10usize;
        for gx in 0..=g {
            for gy in 0..=g {
                for gz in 0..=g {
                    let p = [
                        -6.0 + 12.0 * gx as f64 / g as f64,
                        -6.0 + 12.0 * gy as f64 / g as f64,
                        -6.0 + 12.0 * gz as f64 / g as f64,
                    ];
                    let (w, _) = cage.forward(p);
                    let d = ((w[0] - p[0]).powi(2) + (w[1] - p[1]).powi(2) + (w[2] - p[2]).powi(2))
                        .sqrt();
                    assert!(
                        d <= d_max * (1.0 + 1e-9),
                        "displacement {d} exceeds bound {d_max} at {p:?} (interp {interp})"
                    );
                }
            }
        }
    }
}

/// Degenerate 1-point axes (a 1 x 3 x 3 "plane" lattice) decode and
/// warp without touching the flat axis.
#[test]
fn ffd_degenerate_axis() {
    let (head, payload, count) = ffd_fixture([0.0; 3], [1.0; 3], [1, 3, 3], 3, 0.5, |_, j, _| {
        [0.0, (j as f64 - 1.0) * 0.1, 0.0]
    });
    let (w, f, _) = op_ffd_warp([0.1, 0.2, -0.3], &head, &payload, count);
    assert!(w.iter().all(|v| v.is_finite()));
    assert!(f > 0.0 && f <= 1.0);
}

/// Every basis family is a partition of unity (weights sum to exactly
/// 1 up to f64 rounding) and its derivative rows sum to 0 — the
/// property that makes displacement interpolation identity-at-rest.
#[test]
fn ffd_basis_partition_of_unity() {
    for interp in 0..4u32 {
        for step in 0..=20 {
            let t = step as f64 / 20.0;
            let (w, d) = ffd_basis(interp, t);
            let sw: f64 = w.iter().sum();
            let sd: f64 = d.iter().sum();
            assert!((sw - 1.0).abs() < 1e-12, "interp {interp} t {t}: sum {sw}");
            assert!(sd.abs() < 1e-12, "interp {interp} t {t}: dsum {sd}");
        }
    }
}

/// `deform_w` is the factor `proofs/ChiselProofs/StepFactors.lean` proves
/// safe: the inverse of `sqrt(1 + m^2/2 + m sqrt(1 + m^2/4))` for a twist and of
/// `1 + m` for a bend, `m = |k| * reach`.
#[test]
fn deform_w_is_the_proven_factor_of_the_reach() {
    for k in [-10.0f64, -1.0, -0.3, 0.0, 0.3, 1.0, 4.0, 10.0] {
        for reach in [1e-6f64, 0.05, 0.5, 1.0, 1.5, 3.0, 50.0] {
            let m = k.abs() * reach;
            let stretch2 = 1.0 + m * m / 2.0 + m * (1.0 + m * m / 4.0).sqrt();
            let twist = deform_w(true, k, reach);
            let bend = deform_w(false, k, reach);
            assert!(
                (twist * twist * stretch2 - 1.0).abs() < 1e-12,
                "k {k} reach {reach}"
            );
            assert!(
                (bend * (1.0 + m) - 1.0).abs() < 1e-12,
                "k {k} reach {reach}"
            );
            // The twist's stretch never exceeds the bend's simple cap.
            assert!(twist >= bend - 1e-15 && twist <= 1.0 && bend > 0.0);
            // It is the taper's formula at the same shear.
            assert!((twist - crate::primitives::taper_lipschitz(m)).abs() < 1e-15);
        }
    }
}

/// More reach never lengthens the step, and with no reach the factor is the
/// one used before reach existed.
#[test]
fn deform_w_shrinks_with_reach_and_falls_back_without_it() {
    for twist in [true, false] {
        let mut last = 1.0f64;
        for reach in [0.01f64, 0.1, 1.0, 2.0, 10.0, 100.0] {
            let w = deform_w(twist, 1.3, reach);
            assert!(w < last, "twist {twist} reach {reach}");
            last = w;
        }
        for reach in [0.0f64, -1.0, f64::NAN] {
            assert_eq!(deform_w(twist, -2.0, reach), 1.0 / 3.0);
        }
    }
    // Close to the axis the proven factor is longer than the old one; three
    // units out at one radian per unit it is shorter, which is the fix.
    assert!(deform_w(true, 10.0, 0.05) > 1.0 / 11.0);
    assert!(deform_w(true, 1.0, 3.0) < 0.5 && deform_w(false, 1.0, 3.0) < 0.5);
}
