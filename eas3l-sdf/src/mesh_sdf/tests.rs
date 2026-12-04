use super::*;
use crate::progress::NoProgress;

/// The flat-shaded bake with no progress reporting.
fn bake_mesh_sdf(
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
    params: &BakeParams,
) -> Result<MeshSdfGrid, MeshSdfError> {
    bake_mesh_sdf_smooth(verts, tris, None, params, &NoProgress)
}

/// Unit cube centered at the origin, CCW-from-outside (outward normals).
fn cube_mesh() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let h = 0.5f32;
    let verts = vec![
        [-h, -h, -h],
        [h, -h, -h],
        [h, h, -h],
        [-h, h, -h],
        [-h, -h, h],
        [h, -h, h],
        [h, h, h],
        [-h, h, h],
    ];
    let tris = vec![
        // -z (normal 0,0,-1)
        [0, 2, 1],
        [0, 3, 2],
        // +z
        [4, 5, 6],
        [4, 6, 7],
        // -y
        [0, 1, 5],
        [0, 5, 4],
        // +y
        [3, 7, 6],
        [3, 6, 2],
        // -x
        [0, 4, 7],
        [0, 7, 3],
        // +x
        [1, 2, 6],
        [1, 6, 5],
    ];
    (verts, tris)
}

fn cube_bvh() -> TriBvh {
    let (v, t) = cube_mesh();
    let v64: Vec<[f64; 3]> = v
        .iter()
        .map(|p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])
        .collect();
    TriBvh::build(&v64, &t)
}

/// WR-13: a collapsed-edge triangle must not return a NaN point.
///
/// `closest_point_triangle` divided by (d1 - d3) / (d2 - d6) /
/// ((d4-d3)+(d5-d6)) with no zero guard. A degenerate triangle makes
/// both halves zero, and the resulting NaN reached the caller's running
/// minimum, where `d_sq < NaN` is false for every later candidate — so
/// nothing could win again and every remaining voxel in that z-slice row
/// baked as NaN.
#[test]
fn degenerate_triangles_never_return_nan() {
    let probes = [
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [-2.0, 0.5, 0.25],
        [0.5, -3.0, 0.0],
        [0.25, 0.25, 4.0],
    ];
    let cases: [([f64; 3], [f64; 3], [f64; 3]); 5] = [
        // Collapsed edge ab.
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        // Collapsed edge ac.
        ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        // Collapsed edge bc.
        ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        // Fully collapsed to a point.
        ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        // Zero area, three distinct COLLINEAR vertices.
        ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]),
    ];
    for (a, b, c) in cases {
        for p in probes {
            let (q, bary) = closest_point_triangle(p, a, b, c);
            assert!(
                q.iter().all(|v| v.is_finite()),
                "non-finite closest point {q:?} for {a:?} {b:?} {c:?} from {p:?}"
            );
            assert!(
                bary.iter().all(|v| v.is_finite()),
                "non-finite barycentric {bary:?} for {a:?} {b:?} {c:?}"
            );
            // The answer must still lie on the (degenerate) triangle.
            let sum: f64 = bary.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-9,
                "barycentric {bary:?} does not sum to 1"
            );
        }
    }
}

/// The same defect end to end: one degenerate triangle in an otherwise
/// sound mesh used to poison whole rows of the baked grid.
#[test]
fn a_degenerate_triangle_does_not_poison_the_bake() {
    let (mut verts, mut tris) = cube_mesh();
    // Duplicate a vertex and add a zero-area triangle using it twice —
    // exactly what a collapsed edge looks like after a bad boolean.
    verts.push(verts[0]);
    let dup = (verts.len() - 1) as u32;
    tris.push([0, dup, 1]);
    let grid = bake_mesh_sdf(
        &verts,
        &tris,
        &BakeParams {
            resolution: 16,
            padding: MIN_PAD_VOXELS,
        },
    )
    .expect("bake");
    let nan = grid.data.iter().filter(|v| !v.is_finite()).count();
    assert_eq!(nan, 0, "{nan} non-finite voxels in the baked grid");
}

#[test]
fn closest_point_triangle_regions() {
    let a = [0.0, 0.0, 0.0];
    let b = [1.0, 0.0, 0.0];
    let c = [0.0, 1.0, 0.0];
    // Face region: projects straight down; barycentrics interior.
    let (q, w) = closest_point_triangle([0.25, 0.25, 1.0], a, b, c);
    assert!((q[0] - 0.25).abs() < 1e-12 && (q[1] - 0.25).abs() < 1e-12 && q[2].abs() < 1e-12);
    assert!((w[0] - 0.5).abs() < 1e-12 && (w[1] - 0.25).abs() < 1e-12);
    // Vertex region.
    let (q, w) = closest_point_triangle([-1.0, -1.0, 0.0], a, b, c);
    assert_eq!(q, a);
    assert_eq!(w, [1.0, 0.0, 0.0]);
    // Edge ab region.
    let (q, w) = closest_point_triangle([0.5, -1.0, 0.0], a, b, c);
    assert!((q[0] - 0.5).abs() < 1e-12 && q[1].abs() < 1e-12);
    assert!((w[0] - 0.5).abs() < 1e-12 && (w[1] - 0.5).abs() < 1e-12 && w[2].abs() < 1e-12);
    // Edge bc region (the diagonal).
    let (q, w) = closest_point_triangle([1.0, 1.0, 0.0], a, b, c);
    assert!((q[0] - 0.5).abs() < 1e-12 && (q[1] - 0.5).abs() < 1e-12);
    assert!(w[0].abs() < 1e-12 && (w[1] - 0.5).abs() < 1e-12 && (w[2] - 0.5).abs() < 1e-12);
}

#[test]
fn tetrahedron_solid_angle_is_4pi_inside() {
    // Regular-ish tetrahedron around the origin, outward-oriented.
    let v = [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];
    let tris = [[0usize, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]];
    let p = [0.05, -0.02, 0.03];
    let mut omega = 0.0;
    for t in tris {
        omega += triangle_solid_angle(p, v[t[0]], v[t[1]], v[t[2]]);
    }
    assert!(
        (omega - 4.0 * std::f64::consts::PI).abs() < 1e-9,
        "omega = {omega}"
    );
}

#[test]
fn cube_winding_inside_and_out() {
    let bvh = cube_bvh();
    assert!((bvh.winding([0.0, 0.0, 0.0]) - 1.0).abs() < 1e-9);
    assert!((bvh.winding([0.3, -0.2, 0.1]) - 1.0).abs() < 1e-6);
    assert!(bvh.winding([2.0, 0.0, 0.0]).abs() < 1e-6);
    assert!(bvh.winding([0.6, 0.6, 0.6]).abs() < 0.2);
}

#[test]
fn cube_closest_dist_matches_faces() {
    let bvh = cube_bvh();
    assert!((bvh.closest_surface_seeded([0.0, 0.0, 0.0], None).0 - 0.5).abs() < 1e-12);
    assert!((bvh.closest_surface_seeded([1.5, 0.0, 0.0], None).0 - 1.0).abs() < 1e-12);
    // Corner exterior: distance to the corner vertex.
    let d = bvh.closest_surface_seeded([1.0, 1.0, 1.0], None).0;
    assert!((d - (3.0f64.sqrt() * 0.5)).abs() < 1e-12, "d = {d}");
}

#[test]
fn holed_cube_keeps_interior_sign() {
    // Remove one face (2 tris) — the winding number stays > 0.5 at the
    // center (GWN robustness to holes; ~0.917 for a missing cube face).
    let (v, mut t) = cube_mesh();
    t.truncate(10);
    let grid = bake_mesh_sdf(
        &v,
        &t,
        &BakeParams {
            resolution: 16,
            padding: 8,
        },
    )
    .unwrap();
    assert!(grid.sample([0.0, 0.0, 0.0]) < 0.0);
    assert!(grid.sample([0.0, 0.0, 1.0]) > 0.0);
}

#[test]
fn flipped_cube_recovers_orientation() {
    let (v, t) = cube_mesh();
    let flipped: Vec<[u32; 3]> = t.iter().map(|tri| [tri[0], tri[2], tri[1]]).collect();
    let params = BakeParams {
        resolution: 16,
        padding: 8,
    };
    let grid = bake_mesh_sdf(&v, &flipped, &params).unwrap();
    assert!(grid.sample([0.0, 0.0, 0.0]) < 0.0);
    assert!(grid.winding_confidence > 0.9);
}

#[test]
fn baked_cube_matches_analytic_box() {
    let (v, t) = cube_mesh();
    let grid = bake_mesh_sdf(
        &v,
        &t,
        &BakeParams {
            resolution: 32,
            padding: 8,
        },
    )
    .unwrap();
    let h = grid.spacing;
    // Center: analytic box SDF = -0.5.
    assert!((grid.sample([0.0, 0.0, 0.0]) + 0.5).abs() < h);
    // Just outside the +x face but still inside the safe box (the
    // padded grid reaches ~0.547 at resolution 32): exact trilinear.
    assert!((grid.sample([0.53, 0.0, 0.0]) - 0.03).abs() < h);
    // Interior off-center: analytic box SDF = -(0.5 - 0.3) on the
    // dominant axis.
    assert!((grid.sample([0.3, 0.1, 0.0]) + 0.2).abs() < h);
    assert!(grid.winding_confidence > 0.95);
}

#[test]
fn far_field_is_monotone_and_bounded() {
    let (v, t) = cube_mesh();
    let grid = bake_mesh_sdf(
        &v,
        &t,
        &BakeParams {
            resolution: 16,
            padding: 8,
        },
    )
    .unwrap();
    let bvh = cube_bvh();
    for p in [
        [10.0, 0.0, 0.0],
        [0.0, -7.0, 3.0],
        [5.0, 5.0, 5.0],
        [0.0, 0.0, -2.0],
    ] {
        let d = grid.sample(p);
        let true_d = bvh.closest_surface_seeded(p, None).0;
        assert!(d > 0.0, "far field must be positive at {p:?}");
        // Overestimate bounded by border + outside <= 3x true.
        assert!(
            d <= 3.0 * true_d + 1e-9,
            "far field blew past the bound at {p:?}: {d} vs {true_d}"
        );
    }
    // Monotone outward along a ray leaving the box — the property whose
    // absence folded emboss bands backward near the face.
    let mut prev = 0.0f64;
    let mut x = 0.6f64;
    while x < 3.0 {
        let d = grid.sample([x, 0.2, 0.1]);
        assert!(d >= prev - 1e-9, "far field decreased at x={x}");
        prev = d;
        x += 0.05;
    }
}

#[test]
fn sample_is_continuous_across_the_safe_box_face() {
    let (v, t) = cube_mesh();
    let grid = bake_mesh_sdf(
        &v,
        &t,
        &BakeParams {
            resolution: 16,
            padding: 8,
        },
    )
    .unwrap();
    // Walk across the +x safe-box face; adjacent samples must not jump.
    let hi_x = grid.origin[0] + (f64::from(grid.dims[0]) - 0.5) * grid.spacing;
    let mut prev = grid.sample([hi_x - 0.01, 0.0, 0.0]);
    let mut x = hi_x - 0.008;
    while x < hi_x + 0.01 {
        let d = grid.sample([x, 0.0, 0.0]);
        assert!(
            (d - prev).abs() < 0.005,
            "jump at x={x}: {prev} -> {d} (face at {hi_x})"
        );
        prev = d;
        x += 0.002;
    }
}

/// Smooth shading = PN tessellation: spherified corner normals curve
/// the baked surface toward a sphere (bounded by the facet deviation);
/// flat corner normals pass through untouched (identical grid).
#[test]
fn smooth_normals_curve_the_surface() {
    let (v, t) = cube_mesh();
    let params = BakeParams {
        resolution: 16,
        padding: 8,
    };
    let flat = bake_mesh_sdf(&v, &t, &params).unwrap();

    let spherified: Vec<[f32; 3]> = t
        .iter()
        .flat_map(|tri| {
            tri.iter().map(|&ix| {
                let p = v[ix as usize];
                let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                [p[0] / l, p[1] / l, p[2] / l]
            })
        })
        .collect();
    let smooth = bake_mesh_sdf_smooth(&v, &t, Some(&spherified), &params, &NoProgress).unwrap();
    assert_ne!(flat.hash, smooth.hash);
    // The PN surface bulges OUTWARD at the facet center (toward the
    // sphere through the corners): the field at the old face point goes
    // negative-er / the surface crosses further out on the +x axis.
    let face_center = [0.5, 0.0, 0.0];
    assert!(
        smooth.sample(face_center) < flat.sample(face_center) - 1e-4,
        "PN bulge missing at the facet center: flat {} smooth {}",
        flat.sample(face_center),
        smooth.sample(face_center)
    );
    // Deviation bounded: everywhere within ~the facet deviation (the
    // cube corner-to-sphere gap is < 0.37 here; use a loose cap).
    assert!(flat
        .data
        .iter()
        .zip(&smooth.data)
        .all(|(a, b)| (a - b).abs() < 0.6));
    // Gradient interpolates near the surface: lateral probes on one
    // facet now yield rotating gradients (the user-visible smooth look).
    let eps = 1e-3;
    let grad = |g: &MeshSdfGrid, p: [f64; 3]| -> [f64; 3] {
        let d = |q: [f64; 3]| g.sample(q);
        let v = [
            d([p[0] + eps, p[1], p[2]]) - d([p[0] - eps, p[1], p[2]]),
            d([p[0], p[1] + eps, p[2]]) - d([p[0], p[1] - eps, p[2]]),
            d([p[0], p[1], p[2] + eps]) - d([p[0], p[1], p[2] - eps]),
        ];
        let l = norm(v);
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let g0 = grad(&smooth, [0.53, 0.0, 0.0]);
    let g1 = grad(&smooth, [0.53, 0.3, 0.3]);
    assert!(
        dot(g0, g1) < 0.99,
        "smooth gradients did not interpolate (cos = {})",
        dot(g0, g1)
    );

    // Flat corner normals = untouched geometry = identical bytes
    // (only the hash differs, by the normals' presence).
    let flat_normals: Vec<[f32; 3]> = t
        .iter()
        .flat_map(|tri| {
            let v64: Vec<[f64; 3]> = v
                .iter()
                .map(|p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])
                .collect();
            let (a, b, c) = tri_verts(&v64, tri);
            let n = cross(sub(b, a), sub(c, a));
            let l = norm(n);
            let nf = [(n[0] / l) as f32, (n[1] / l) as f32, (n[2] / l) as f32];
            [nf, nf, nf]
        })
        .collect();
    let flatn = bake_mesh_sdf_smooth(&v, &t, Some(&flat_normals), &params, &NoProgress).unwrap();
    assert_eq!(flat.data, flatn.data);
}

#[test]
fn hash_is_stable_and_input_sensitive() {
    let (v, t) = cube_mesh();
    let params = BakeParams::default();
    let h1 = content_hash(&v, &t, &params);
    let h2 = content_hash(&v, &t, &params);
    assert_eq!(h1, h2);
    let mut v2 = v.clone();
    v2[0][0] += 1e-6;
    assert_ne!(h1, content_hash(&v2, &t, &params));
    assert_ne!(
        h1,
        content_hash(
            &v,
            &t,
            &BakeParams {
                resolution: 64,
                padding: 2
            }
        )
    );
}

#[test]
fn validation_is_fail_loud() {
    let (v, t) = cube_mesh();
    assert_eq!(
        bake_mesh_sdf(&[], &t, &BakeParams::default()).unwrap_err(),
        MeshSdfError::EmptyMesh
    );
    assert_eq!(
        bake_mesh_sdf(&v, &[[0, 1, 99]], &BakeParams::default()).unwrap_err(),
        MeshSdfError::IndexOutOfRange {
            tri: 0,
            index: 99,
            verts: 8
        }
    );
    let mut bad = v.clone();
    bad[3][1] = f32::NAN;
    assert_eq!(
        bake_mesh_sdf(&bad, &t, &BakeParams::default()).unwrap_err(),
        MeshSdfError::NonFiniteVertex { vert: 3 }
    );
    assert_eq!(
        bake_mesh_sdf(
            &v,
            &t,
            &BakeParams {
                resolution: 2,
                padding: 2
            }
        )
        .unwrap_err(),
        MeshSdfError::ResolutionOutOfRange { resolution: 2 }
    );
    assert_eq!(
        bake_mesh_sdf(
            &[[0.0; 3], [0.0; 3], [0.0; 3]],
            &[[0, 1, 2]],
            &BakeParams::default()
        )
        .unwrap_err(),
        MeshSdfError::DegenerateBounds
    );
}
