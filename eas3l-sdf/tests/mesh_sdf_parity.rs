//! Mesh→SDF bake vs the analytic field it should reproduce.
//!
//! A UV-sphere mesh is the one shape where the baked grid has an exact
//! closed-form oracle (`|p| - r`, up to the mesh's own faceting error), so
//! it pins the whole pipeline end to end: BVH closest-point, winding-number
//! sign, grid layout, and trilinear sampling. The holed variant pins the
//! generalized-winding-number robustness claim that justified the FWN
//! design choice.

use eas3l_sdf::mesh_sdf::{bake_mesh_sdf_smooth, BakeParams, MeshSdfError, MeshSdfGrid};
use eas3l_sdf::progress::NoProgress;

/// The flat-shaded bake with no progress reporting.
fn bake_mesh_sdf(
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
    params: &BakeParams,
) -> Result<MeshSdfGrid, MeshSdfError> {
    bake_mesh_sdf_smooth(verts, tris, None, params, &NoProgress)
}

/// Procedural UV sphere, CCW-from-outside. `rings` latitude bands
/// (>= 2), `segments` longitude steps (>= 3).
fn uv_sphere(radius: f32, segments: u32, rings: u32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut verts: Vec<[f32; 3]> = Vec::new();
    // Poles + interior ring vertices.
    verts.push([0.0, 0.0, radius]); // north = 0
    for ring in 1..rings {
        let theta = std::f32::consts::PI * ring as f32 / rings as f32;
        let (st, ct) = theta.sin_cos();
        for seg in 0..segments {
            let phi = 2.0 * std::f32::consts::PI * seg as f32 / segments as f32;
            let (sp, cp) = phi.sin_cos();
            verts.push([radius * st * cp, radius * st * sp, radius * ct]);
        }
    }
    let south = verts.len() as u32;
    verts.push([0.0, 0.0, -radius]);

    let ring_start = |ring: u32| 1 + (ring - 1) * segments;
    let mut tris: Vec<[u32; 3]> = Vec::new();
    // North cap (viewed from +z, CCW in world = increasing phi).
    for seg in 0..segments {
        let a = ring_start(1) + seg;
        let b = ring_start(1) + (seg + 1) % segments;
        tris.push([0, a, b]);
    }
    // Quads between interior rings, split into two tris.
    for ring in 1..rings - 1 {
        for seg in 0..segments {
            let a = ring_start(ring) + seg;
            let b = ring_start(ring) + (seg + 1) % segments;
            let c = ring_start(ring + 1) + seg;
            let d = ring_start(ring + 1) + (seg + 1) % segments;
            tris.push([a, c, d]);
            tris.push([a, d, b]);
        }
    }
    // South cap.
    for seg in 0..segments {
        let a = ring_start(rings - 1) + seg;
        let b = ring_start(rings - 1) + (seg + 1) % segments;
        tris.push([a, south, b]);
    }
    (verts, tris)
}

#[test]
fn baked_sphere_matches_analytic_sdf() {
    let radius = 0.8f64;
    let (verts, tris) = uv_sphere(radius as f32, 32, 16);
    let params = BakeParams {
        resolution: 40,
        padding: 8,
    };
    let grid = bake_mesh_sdf(&verts, &tris, &params).unwrap();

    // Closed, consistently oriented mesh — the sign must be trustworthy.
    // (Not 1.0 exactly: the beta=2 dipole approximation contributes ~1%
    // winding error in the near band, which is precisely what this metric
    // is built to expose.)
    assert!(
        grid.winding_confidence > 0.95,
        "confidence = {}",
        grid.winding_confidence
    );

    // Faceting: the 32x16 UV sphere's surface sits up to
    // r·(1 - cos(pi/segments)-ish) inside the ideal sphere; fold that into
    // the tolerance along with one voxel of trilinear error.
    let facet = radius * 0.01;
    let tol = grid.spacing + facet;

    // Radial probes through varied directions, from deep inside up to (but
    // not past) the safe box — the grid reaches |x| = 0.86 here, and beyond
    // it the sample is deliberately a loose conservative bound (checked
    // separately below), not the exact distance.
    let dirs = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.577_350, 0.577_350, 0.577_350],
        [-0.267_261, 0.534_522, -0.801_784],
        [0.6, -0.8, 0.0],
    ];
    for dir in dirs {
        let mut t = 0.05f64;
        while t < 0.84 {
            let p = [dir[0] * t, dir[1] * t, dir[2] * t];
            let expected = t - radius;
            let got = grid.sample(p);
            assert!(
                (got - expected).abs() < tol,
                "dir {dir:?} t={t}: baked {got} vs analytic {expected} (tol {tol})"
            );
            t += 0.075;
        }
    }

    // The far field outside the grid: positive, monotone, boundedly above
    // the true distance (smooth continuation).
    let mut prev = 0.0f64;
    for t in [1.5f64, 3.0, 10.0] {
        let p = [t, 0.0, 0.0];
        let got = grid.sample(p);
        assert!(got > 0.0);
        assert!(got >= prev);
        assert!(
            got <= 3.0 * (t - radius) + 1e-9,
            "blew bound at t={t}: {got}"
        );
        prev = got;
    }
}

#[test]
fn holed_sphere_keeps_interior_sign() {
    let radius = 0.8f32;
    let (verts, tris) = uv_sphere(radius, 32, 16);
    // Punch a hole: drop the whole north cap (the first `segments` tris).
    let holed: Vec<[u32; 3]> = tris[32..].to_vec();
    let grid = bake_mesh_sdf(
        &verts,
        &holed,
        &BakeParams {
            resolution: 40,
            padding: 8,
        },
    )
    .unwrap();

    // Winding stays > 0.5 well inside despite the missing cap.
    assert!(grid.sample([0.0, 0.0, 0.0]) < 0.0);
    assert!(grid.sample([0.0, 0.0, -0.4]) < 0.0);
    // And the outside stays outside.
    assert!(grid.sample([0.0, 0.0, 1.2]) > 0.0);
    assert!(grid.sample([1.2, 0.0, 0.0]) > 0.0);
}
