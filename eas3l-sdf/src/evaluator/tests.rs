use super::*;
use crate::primitives::PRIM_BOX;

/// PRIM_MESH leaf: the baked grid IS the SDF — the register VM's
/// EvalPrim arm must return exactly `grid.sample(local)` (× min_scale),
/// including the world→local transform.
#[test]
fn mesh_prim_evaluates_through_vm() {
    use crate::mesh_sdf::{bake_mesh_sdf_smooth, BakeParams};
    use crate::primitives::PRIM_MESH;
    use crate::progress::NoProgress;
    use std::sync::Arc;

    // Unit cube mesh centered at the local origin (outward CCW).
    let h = 0.5f32;
    let verts: Vec<[f32; 3]> = vec![
        [-h, -h, -h],
        [h, -h, -h],
        [h, h, -h],
        [-h, h, -h],
        [-h, -h, h],
        [h, -h, h],
        [h, h, h],
        [-h, h, h],
    ];
    let tris: Vec<[u32; 3]> = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    let grid = Arc::new(
        bake_mesh_sdf_smooth(
            &verts,
            &tris,
            None,
            &BakeParams {
                resolution: 16,
                padding: 8,
            },
            &NoProgress,
        )
        .unwrap(),
    );

    // Prim placed at world +X: inv translates world → local by -1.
    let prim = Primitive {
        inv_matrix: [
            [1.0, 0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type: PRIM_MESH,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents: [0.5, 0.5, 0.5],
        bbox_min: [0.5, -0.5, -0.5],
        bbox_max: [1.5, 0.5, 0.5],
        min_scale: 1.0,
        curve_faces: None,
        precomp_r: 0.0,
        cone_n_x: 0.0,
        cone_n_y: 0.0,
        is_cyclic: false,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        taper: 0.0,
        grid: Some(grid.clone()),
        profile_payload: None,
    };
    let instructions = vec![Instruction {
        op: OP_EVAL_PRIM,
        idx: 0,
        ..Default::default()
    }];
    let eva = SDFEvaluator::new_with_instructions(vec![prim], instructions, Vec::new());

    // World probes → the exact grid sample at the transformed local point.
    for (world, local) in [
        ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]), // cube center (inside)
        ([1.4, 0.1, -0.2], [0.4, 0.1, -0.2]),
        ([2.0, 0.0, 0.0], [1.0, 0.0, 0.0]), // outside, grid far field
    ] {
        let got = eva.evaluate_single_exact(world);
        let want = grid.sample(local);
        assert!(
            (got - want).abs() < 1e-12,
            "world {world:?}: vm {got} vs grid {want}"
        );
    }
    // Sanity on signs: inside negative, outside positive.
    assert!(eva.evaluate_single_exact([1.0, 0.0, 0.0]) < 0.0);
    assert!(eva.evaluate_single_exact([2.0, 0.0, 0.0]) > 0.0);
}

/// Build a unit box at origin with a circle array (count=6, radius=2).
fn make_circle_array_evaluator() -> SDFEvaluator {
    let prim = Primitive {
        inv_matrix: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type: PRIM_BOX,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents: [0.5, 0.5, 0.5],
        bbox_min: [-0.5, -0.5, -0.5],
        bbox_max: [0.5, 0.5, 0.5],
        min_scale: 1.0,
        curve_faces: None,
        precomp_r: 0.0,
        cone_n_x: 0.0,
        cone_n_y: 0.0,
        is_cyclic: false,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        taper: 0.0,
        grid: None,
        profile_payload: None,
    };

    let circle_mirror = PrimitiveMirror {
        origin: [0.0, 0.0, 0.0],
        axes: [
            [0.0, 0.0, 1.0], // rotation axis = Z
            [1.0, 0.0, 0.0], // zero-angle dir = X
            [0.0, 1.0, 0.0], // bitangent = Y
        ],
        flags: 6,      // count
        flip_flags: 1, // circle discriminator
        blend_radius: 2.0,
        taper: 0.0,
        pad5: 0,
    };

    let instructions = vec![
        Instruction {
            op: OP_PUSH_POINT,
            idx: 0,
            blend: 0.0,
            profile: 0.0,
            smooth: 0.0,
            pad0: 0,
            aux1: 0.0,
            aux2: 0.0,
            ..Default::default()
        },
        Instruction {
            op: OP_ARRAY,
            idx: 0,
            blend: 0.0,
            profile: 0.0,
            smooth: 0.0,
            pad0: 0,
            aux1: 0.0,
            aux2: 0.0,
            ..Default::default()
        },
        Instruction {
            op: OP_EVAL_PRIM,
            idx: 0,
            blend: 0.0,
            profile: 0.0,
            smooth: 0.0,
            pad0: 0,
            aux1: 0.0,
            aux2: 0.0,
            ..Default::default()
        },
        Instruction {
            op: OP_POP_POINT,
            idx: 0,
            blend: 0.0,
            profile: 0.0,
            smooth: 0.0,
            pad0: 0,
            aux1: 0.0,
            aux2: 0.0,
            ..Default::default()
        },
    ];

    let mut prims = vec![prim];
    SDFEvaluator::precompute_primitives(&mut prims);
    let envelopes = EvalEnvelopes::build(&prims, &instructions);

    SDFEvaluator {
        primitives: prims,
        admitted_primitives: 1,
        instructions,
        instruction_mirrors: vec![circle_mirror],
        new_ops: false,
        known_empty: false,
        envelopes,
        prim_bboxes_preinflated: false,
        query_frame: RigidQueryFrame::IDENTITY,
        query_frame_is_identity: true,
    }
}

#[test]
fn circle_array_copy_centers_are_inside() {
    let eval = make_circle_array_evaluator();
    let tau = std::f64::consts::TAU;

    // All 6 copy centers should be inside (SDF < 0)
    for i in 0..6 {
        let angle = i as f64 * tau / 6.0;
        let p = [2.0 * angle.cos(), 2.0 * angle.sin(), 0.0];
        let d = eval.evaluate_single(p);
        assert!(
            d < -0.1,
            "Copy {i} center at ({:.2}, {:.2}) should be inside, got SDF={d:.4}",
            p[0],
            p[1]
        );
    }
}

#[test]
fn circle_array_center_is_outside() {
    let eval = make_circle_array_evaluator();
    // Center of circle should be far outside all copies
    let d = eval.evaluate_single([0.0, 0.0, 0.0]);
    assert!(d > 0.5, "Circle center should be outside, got SDF={d:.4}");
}

#[test]
fn circle_array_produces_six_surfaces() {
    let eval = make_circle_array_evaluator();
    let tau = std::f64::consts::TAU;

    // Sample radially outward from each copy center — should cross zero
    for i in 0..6 {
        let angle = i as f64 * tau / 6.0;
        let cx = 2.0 * angle.cos();
        let cy = 2.0 * angle.sin();

        let d_inside = eval.evaluate_single([cx, cy, 0.0]);
        let d_outside = eval.evaluate_single([cx * 1.5, cy * 1.5, 0.0]);
        assert!(
            d_inside < 0.0 && d_outside > 0.0,
            "Copy {i}: inside={d_inside:.4}, outside={d_outside:.4} — expected sign change"
        );
    }
}

/// Identical setup but LINE array for comparison.
#[test]
fn line_array_works() {
    let prim = Primitive {
        inv_matrix: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type: PRIM_BOX,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents: [0.5, 0.5, 0.5],
        bbox_min: [-0.5, -0.5, -0.5],
        bbox_max: [0.5, 0.5, 0.5],
        min_scale: 1.0,
        curve_faces: None,
        precomp_r: 0.0,
        cone_n_x: 0.0,
        cone_n_y: 0.0,
        is_cyclic: false,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        taper: 0.0,
        grid: None,
        profile_payload: None,
    };

    let line_mirror = PrimitiveMirror {
        origin: [0.0, 0.0, 0.0],
        axes: [
            [2.0, 0.0, 0.0], // offset = 2 along X
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        flags: 3,      // count=3
        flip_flags: 0, // line
        blend_radius: 0.0,
        taper: 0.0,
        pad5: 0,
    };

    let instructions = vec![
        Instruction {
            op: OP_PUSH_POINT,
            idx: 0,
            blend: 0.0,
            profile: 0.0,
            smooth: 0.0,
            pad0: 0,
            aux1: 0.0,
            aux2: 0.0,
            ..Default::default()
        },
        Instruction {
            op: OP_ARRAY,
            idx: 0,
            blend: 0.0,
            profile: 0.0,
            smooth: 0.0,
            pad0: 0,
            aux1: 0.0,
            aux2: 0.0,
            ..Default::default()
        },
        Instruction {
            op: OP_EVAL_PRIM,
            idx: 0,
            blend: 0.0,
            profile: 0.0,
            smooth: 0.0,
            pad0: 0,
            aux1: 0.0,
            aux2: 0.0,
            ..Default::default()
        },
        Instruction {
            op: OP_POP_POINT,
            idx: 0,
            blend: 0.0,
            profile: 0.0,
            smooth: 0.0,
            pad0: 0,
            aux1: 0.0,
            aux2: 0.0,
            ..Default::default()
        },
    ];

    let mut prims = vec![prim];
    SDFEvaluator::precompute_primitives(&mut prims);
    let envelopes = EvalEnvelopes::build(&prims, &instructions);

    let eval = SDFEvaluator {
        primitives: prims,
        admitted_primitives: 1,
        instructions,
        instruction_mirrors: vec![line_mirror],
        new_ops: false,
        known_empty: false,
        envelopes,
        prim_bboxes_preinflated: false,
        query_frame: RigidQueryFrame::IDENTITY,
        query_frame_is_identity: true,
    };

    // Copy 0 at (0,0,0), copy 1 at (2,0,0), copy 2 at (4,0,0)
    for &x in &[0.0, 2.0, 4.0] {
        let d = eval.evaluate_single([x, 0.0, 0.0]);
        assert!(
            d < -0.1,
            "Line copy at x={x} should be inside, got SDF={d:.4}"
        );
    }
    // Between copies should be outside
    let d = eval.evaluate_single([1.0, 0.0, 0.0]);
    assert!(d > 0.0, "Between copies should be outside, got SDF={d:.4}");
}

// -- QEF-normal envelope-cull regression --------------------------------

/// Build an axis-aligned box primitive at `center` with the given
/// half-extents. Identity rotation, so `inv_matrix` is just a negative
/// translation.
fn boxed_prim(center: [f64; 3], he: [f64; 3]) -> Primitive {
    Primitive {
        inv_matrix: [
            [1.0, 0.0, 0.0, -center[0]],
            [0.0, 1.0, 0.0, -center[1]],
            [0.0, 0.0, 1.0, -center[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type: PRIM_BOX,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents: he,
        bbox_min: [center[0] - he[0], center[1] - he[1], center[2] - he[2]],
        bbox_max: [center[0] + he[0], center[1] + he[1], center[2] + he[2]],
        min_scale: 1.0,
        curve_faces: None,
        precomp_r: 0.0,
        cone_n_x: 0.0,
        cone_n_y: 0.0,
        is_cyclic: false,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        taper: 0.0,
        grid: None,
        profile_payload: None,
    }
}

fn op(op: u32, idx: usize) -> Instruction {
    Instruction {
        op,
        idx,
        blend: 0.0,
        profile: 0.0,
        smooth: 0.0,
        pad0: 0,
        aux1: 0.0,
        aux2: 0.0,
        ..Default::default()
    }
}

/// Chamfer-subtract chain: big source box A minus a small box B, blended
/// with a chamfer profile (profile=1) and blend radius `k` (smooth=0).
/// The chamfer-subtract surface extends ~k beyond B's true surface, so it
/// runs right through B's envelope boundary (`B.bbox` inflated by
/// `global_padding = k`). Tape: PUSH_POINT, EVAL A, EVAL B,
/// SMOOTH_SUBTRACT(profile=1, blend=k), POP_POINT.
fn make_chamfer_subtract_evaluator(k: f64) -> SDFEvaluator {
    use eas3l_schema::booleans::BOOL_OP_SMOOTH_SUBTRACT;
    let a = boxed_prim([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = boxed_prim([1.0, 0.0, 0.0], [0.5, 0.5, 0.5]);

    let mut sub = op(OP_BOOLEAN, 0);
    sub.idx = BOOL_OP_SMOOTH_SUBTRACT as usize;
    sub.profile = 1.0; // chamfer (L1)
    sub.blend = k;
    sub.smooth = 0.0;

    let instructions = vec![
        op(OP_PUSH_POINT, 0),
        op(OP_EVAL_PRIM, 0), // A (minuend)
        op(OP_EVAL_PRIM, 1), // B (subtrahend)
        sub,
        op(OP_POP_POINT, 0),
    ];

    SDFEvaluator::new_with_instructions(vec![a, b], instructions, vec![])
}

/// Central-difference gradient via a chosen tape semantics. `cull=true`
/// reproduces the pre-fix culling path (`eval_instructions`, which
/// substitutes `SDF_CULL_VALUE` outside a prim's envelope); `cull=false`
/// is the cull-free reference (`evaluate_single_exact`). Kept independent
/// of `SDFEvaluator::gradient` so STEP 1 can demonstrate the bug whether
/// or not the production `gradient` has been routed cull-free.
fn central_diff_gradient(
    eval: &SDFEvaluator,
    pts: &[[f64; 3]],
    eps: f64,
    cull: bool,
) -> Vec<[f64; 3]> {
    let inv_2eps = 0.5 / eps;
    let tap = |p: [f64; 3]| -> f64 {
        if cull {
            eval.eval_instructions(p)
        } else {
            eval.evaluate_single_exact(p)
        }
    };
    pts.iter()
        .map(|&p| {
            let xp = tap([p[0] + eps, p[1], p[2]]);
            let xn = tap([p[0] - eps, p[1], p[2]]);
            let yp = tap([p[0], p[1] + eps, p[2]]);
            let yn = tap([p[0], p[1] - eps, p[2]]);
            let zp = tap([p[0], p[1], p[2] + eps]);
            let zn = tap([p[0], p[1], p[2] - eps]);
            [
                (xp - xn) * inv_2eps,
                (yp - yn) * inv_2eps,
                (zp - zn) * inv_2eps,
            ]
        })
        .collect()
}

/// Sample crossing points along the chamfer-subtract blend surface that
/// straddle the subtract-target's envelope boundary, and report the worst
/// divergence between the (current) cull gradient path and the cull-free
/// reference. The cull path returns garbage when a central-difference tap
/// lands outside B's envelope: B reads `SDF_CULL_VALUE` there, so
/// `max(a, -1e10) = a` and the difference quotient spikes to ~1e10/2eps.
struct GradDivergence {
    /// Largest |grad_cull - grad_free| over the whole scan.
    worst: f64,
    worst_pt: [f64; 3],
    worst_cull: [f64; 3],
    worst_free: [f64; 3],
    /// # of near-surface points whose gradient direction is materially
    /// wrong (divergence > 0.1) under culling.
    near_surf_bad: usize,
    /// Largest divergence restricted to near-surface points (|sdf| < 2eps).
    worst_near_surf: f64,
    worst_ns_pt: [f64; 3],
}

/// How the "test" gradient is computed in `worst_gradient_divergence`.
enum Probe {
    /// Pre-fix culling central differences (demonstrates the bug).
    Cull,
    /// The production `SDFEvaluator::gradient` (verifies the fix).
    Production,
}

fn worst_gradient_divergence(k: f64, eps: f64, probe: Probe) -> GradDivergence {
    let eval = make_chamfer_subtract_evaluator(k);

    // The chamfer-subtract carves B (center (1,0,0), he 0.5 → bbox
    // x∈[0.5,1.5], y,z∈[-0.5,0.5]) out of A (he 1 → x∈[-1,1]). B's
    // padded envelope is its bbox inflated by global_padding=k, so its
    // faces sit at x∈[0.5-k,1.5+k], y,z∈[-0.5-k,0.5+k]. The cull bug
    // bites where the meshed surface (result != A's SDF, i.e. B is
    // actually carving) is also within one `eps` tap of an envelope
    // face. Scan a dense 3D grid covering the carve region and all
    // envelope faces, and report the worst gradient divergence.
    let lo = [-0.5 - k - 0.05, -0.5 - k - 0.05, -0.5 - k - 0.05];
    let hi = [1.5 + k + 0.05, 0.5 + k + 0.05, 0.5 + k + 0.05];
    let n = 48usize;
    let mut pts = Vec::with_capacity((n + 1).pow(3));
    for ix in 0..=n {
        for iy in 0..=n {
            for iz in 0..=n {
                pts.push([
                    lo[0] + (hi[0] - lo[0]) * ix as f64 / n as f64,
                    lo[1] + (hi[1] - lo[1]) * iy as f64 / n as f64,
                    lo[2] + (hi[2] - lo[2]) * iz as f64 / n as f64,
                ]);
            }
        }
    }

    // "test" gradient under scrutiny vs the cull-free reference.
    let cull = match probe {
        Probe::Cull => central_diff_gradient(&eval, &pts, eps, true),
        Probe::Production => eval.gradient(&pts, eps),
    };
    let free = central_diff_gradient(&eval, &pts, eps, false);

    let mut worst = 0.0f64;
    let mut worst_cull = [0.0; 3];
    let mut worst_free = [0.0; 3];
    let mut worst_pt = [0.0; 3];
    // Count points where the gradient *direction* is materially wrong:
    // a divergence > 0.1 at a near-surface point means the QEF normal
    // for any crossing in that cell is misdirected. We restrict the
    // count to near-surface points (|sdf| < 2*eps) so it tracks the
    // normals the mesher actually consumes.
    let vals = eval.evaluate_exact(&pts);
    let mut near_surf_bad = 0usize;
    let mut worst_near_surf = 0.0f64;
    let mut worst_ns_pt = [0.0; 3];
    for (((g, f), &p), &v) in cull
        .iter()
        .zip(free.iter())
        .zip(pts.iter())
        .zip(vals.iter())
    {
        let d = ((g[0] - f[0]).powi(2) + (g[1] - f[1]).powi(2) + (g[2] - f[2]).powi(2)).sqrt();
        if d > worst {
            worst = d;
            worst_cull = *g;
            worst_free = *f;
            worst_pt = p;
        }
        if v.abs() < 2.0 * eps {
            if d > worst_near_surf {
                worst_near_surf = d;
                worst_ns_pt = p;
            }
            if d > 0.1 {
                near_surf_bad += 1;
            }
        }
    }
    GradDivergence {
        worst,
        worst_pt,
        worst_cull,
        worst_free,
        near_surf_bad,
        worst_near_surf,
        worst_ns_pt,
    }
}

/// STEP 1 confirmation: the culling gradient path diverges wildly from a
/// cull-free central-difference reference at points whose taps straddle a
/// subtract-target's envelope boundary.
///
/// This is the gradient-side analogue of the value-side discontinuity the
/// `dual_contouring.rs` comment (~L222) documents: corner VALUES were
/// already routed through `evaluate_exact`, but QEF NORMALS still came
/// from the culling `gradient`/`gradient_single` path.
///
/// Before the fix this asserts a large divergence: a central-difference
/// tap that crosses the envelope boundary reads the subtrahend as
/// `SDF_CULL_VALUE`, so `max(a, -1e10, …) = a` and the result snaps to
/// the minuend's SDF — flipping/zeroing the surface normal the QEF
/// consumes. After the fix the same comparison is exercised by
/// `gradient_is_cull_free_near_envelope_boundary`, which asserts the
/// divergence is gone.
#[test]
fn confirm_cull_gradient_diverges_near_envelope_boundary() {
    // k=0.05 / eps=0.05: a thin chamfer band, eps comparable to the
    // band width, so many crossing taps straddle B's envelope faces.
    // This is the regime a real mesher hits (eps scales with cell
    // size, which is large relative to a small blend radius).
    let k = 0.05;
    let eps = 0.05;
    let r = worst_gradient_divergence(k, eps, Probe::Cull);

    // Two distinct symptoms, both confirmed:
    //  - INTERIOR: a tap landing outside B's envelope reads
    //    SDF_CULL_VALUE; the difference quotient blows up to
    //    ~SDF_CULL_VALUE/(2 eps) ≈ 1e10/0.1 = 1e11.
    //  - NEAR-SURFACE: thousands of crossing points (the ones the QEF
    //    actually consumes as normals) come out materially wrong —
    //    flipped or astronomically large — mispositioning verts and
    //    producing the flat cuts at blend intersections.
    eprintln!(
        "[STEP1] chamfer-subtract k={k} eps={eps}: worst |grad_cull - grad_free| = {:.3e} \
         at p={:?}; cull grad = {:?}; free grad = {:?}; near-surface points with \
         materially-wrong direction = {}; worst near-surface divergence = {:.3e} at {:?}",
        r.worst,
        r.worst_pt,
        r.worst_cull,
        r.worst_free,
        r.near_surf_bad,
        r.worst_near_surf,
        r.worst_ns_pt,
    );
    assert!(
        r.worst > 1.0e6,
        "expected the culling gradient to blow up to ~SDF_CULL_VALUE/(2 eps) \
         near B's envelope boundary (the QEF-normal cull bug); worst \
         divergence was only {:.3e} — hypothesis NOT reproduced, STOP and \
         reassess",
        r.worst
    );
    assert!(
        r.near_surf_bad > 100,
        "expected many near-surface points with a materially-wrong cull \
         gradient direction; found only {} — hypothesis NOT reproduced",
        r.near_surf_bad
    );
}

/// STEP 2 verification: after routing the gradient batch through the
/// cull-free tape, the gradient must agree with the cull-free central
/// differences everywhere — including across the envelope boundary.
#[test]
fn gradient_is_cull_free_near_envelope_boundary() {
    // Same scene/regime as the STEP 1 confirmation, but now comparing the
    // PRODUCTION `gradient` against the cull-free reference.
    let k = 0.05;
    let eps = 0.05;
    let r = worst_gradient_divergence(k, eps, Probe::Production);
    eprintln!(
        "[STEP2] chamfer-subtract k={k} eps={eps}: worst |grad - grad_free| = {:.3e} \
         at p={:?}; near-surface materially-wrong = {}",
        r.worst, r.worst_pt, r.near_surf_bad,
    );
    // gradient() now runs the same cull-free tape as the reference, so
    // the two must match to floating-point round-off.
    assert!(
        r.worst < 1.0e-9,
        "gradient() should equal the cull-free reference after the fix, \
         but worst divergence was {:.3e} at p={:?}",
        r.worst,
        r.worst_pt
    );
    assert_eq!(
        r.near_surf_bad, 0,
        "no near-surface point should have a materially-wrong gradient \
         after the fix"
    );
}

/// Points marching through B's +x envelope face (x = 1.5 + k), where a
/// `±x` tap straddles the boundary. Used by the single/cancellable
/// cross-checks so they exercise the exact region the bug lived in.
fn envelope_straddle_points(k: f64, eps: f64) -> Vec<[f64; 3]> {
    let bound = 1.5 + k;
    (0..=50)
        .map(|i| {
            let x = bound - 3.0 * eps + (6.0 * eps) * (i as f64 / 50.0);
            [x, 0.0, 0.0]
        })
        .collect()
}

/// `gradient_single` must match both the batch `gradient` AND the
/// cull-free reference — the latter so a regression that reverts *all*
/// gradient paths to culling together is still caught.
#[test]
fn gradient_single_matches_batch_cull_free() {
    let k = 0.05;
    let eps = 0.05;
    let eval = make_chamfer_subtract_evaluator(k);
    let pts = envelope_straddle_points(k, eps);

    let batch = eval.gradient(&pts, eps);
    let reference = central_diff_gradient(&eval, &pts, eps, false);
    for ((p, gb), gr) in pts.iter().zip(batch.iter()).zip(reference.iter()) {
        let gs = eval.gradient_single(*p, eps);
        let db =
            ((gs[0] - gb[0]).powi(2) + (gs[1] - gb[1]).powi(2) + (gs[2] - gb[2]).powi(2)).sqrt();
        let dr =
            ((gs[0] - gr[0]).powi(2) + (gs[1] - gr[1]).powi(2) + (gs[2] - gr[2]).powi(2)).sqrt();
        assert!(
            db < 1.0e-9,
            "gradient_single != gradient at {p:?}: single={gs:?} batch={gb:?} (delta {db:.3e})"
        );
        assert!(
            dr < 1.0e-9,
            "gradient_single not cull-free at {p:?}: single={gs:?} ref={gr:?} (delta {dr:.3e})"
        );
    }
}

/// The batch gradient as it was first written: all 6N taps materialised
/// into one point batch, one `evaluate_exact`, then `(+ − −) · (0.5/eps)`.
/// Kept verbatim as the bit-level oracle for the in-place implementation.
fn gradient_6n_batch_oracle(eval: &SDFEvaluator, points: &[[f64; 3]], eps: f64) -> Vec<[f64; 3]> {
    let eps = eps.max(1e-20);
    let mut batch = Vec::with_capacity(6 * points.len());
    for &p in points {
        batch.push([p[0] + eps, p[1], p[2]]);
        batch.push([p[0] - eps, p[1], p[2]]);
        batch.push([p[0], p[1] + eps, p[2]]);
        batch.push([p[0], p[1] - eps, p[2]]);
        batch.push([p[0], p[1], p[2] + eps]);
        batch.push([p[0], p[1], p[2] - eps]);
    }
    let vals = eval.evaluate_exact(&batch);
    let inv_2eps = 0.5 / eps;
    (0..points.len())
        .map(|i| {
            let base = i * 6;
            [
                (vals[base] - vals[base + 1]) * inv_2eps,
                (vals[base + 2] - vals[base + 3]) * inv_2eps,
                (vals[base + 4] - vals[base + 5]) * inv_2eps,
            ]
        })
        .collect()
}

fn assert_gradients_bit_equal(label: &str, got: &[[f64; 3]], want: &[[f64; 3]]) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        for a in 0..3 {
            assert_eq!(
                g[a].to_bits(),
                w[a].to_bits(),
                "{label}: point {i} axis {a}: got {g:?}, oracle {w:?}"
            );
        }
    }
}

/// `gradient` must be BIT-equal to the 6N batch formulation — same taps, same
/// per-point VM, same
/// `0.5 / eps` — across rayon chunk seams (5000 points), and with `eps` below
/// its clamp.
#[test]
fn gradient_is_bit_identical_to_the_6n_batch_oracle() {
    let eval = make_chamfer_subtract_evaluator(0.05);
    // Deterministic scatter over [-1.6, 1.6]³ plus the envelope-straddle set.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64) * 3.2 - 1.6
    };
    let mut pts: Vec<[f64; 3]> = (0..5000).map(|_| [next(), next(), next()]).collect();
    pts.extend(envelope_straddle_points(0.05, 0.05));

    for eps in [1e-4, 0.05, 0.0] {
        let want = gradient_6n_batch_oracle(&eval, &pts, eps);
        let label = format!("eps={eps}");
        assert_gradients_bit_equal(&label, &eval.gradient(&pts, eps), &want);
    }
    assert!(eval.gradient(&[], 1e-4).is_empty());
}

/// Unit box arrayed by `mirror`, with the OP_ARRAY instruction carrying
/// smooth blend `k`. Same tape shape as make_circle_array_evaluator —
/// this is the smooth-path variant the original fixtures never covered
/// (they all used blend 0.0, which is why the bisector tear shipped).
fn make_array_evaluator_with_blend(
    mirror: PrimitiveMirror,
    k: f64,
    half_extents: [f64; 3],
) -> SDFEvaluator {
    let prim = Primitive {
        inv_matrix: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type: PRIM_BOX,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents,
        bbox_min: [-half_extents[0], -half_extents[1], -half_extents[2]],
        bbox_max: half_extents,
        min_scale: 1.0,
        curve_faces: None,
        precomp_r: 0.0,
        cone_n_x: 0.0,
        cone_n_y: 0.0,
        is_cyclic: false,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        taper: 0.0,
        grid: None,
        profile_payload: None,
    };

    let mk = |op: u32, blend: f64| Instruction {
        op,
        idx: 0,
        blend,
        profile: 0.0,
        smooth: 0.0,
        pad0: 0,
        aux1: 0.0,
        aux2: 0.0,
        ..Default::default()
    };
    let instructions = vec![
        mk(OP_PUSH_POINT, 0.0),
        mk(OP_ARRAY, k),
        mk(OP_EVAL_PRIM, 0.0),
        mk(OP_POP_POINT, 0.0),
    ];

    let mut prims = vec![prim];
    SDFEvaluator::precompute_primitives(&mut prims);
    let envelopes = EvalEnvelopes::build(&prims, &instructions);

    SDFEvaluator {
        primitives: prims,
        admitted_primitives: 1,
        instructions,
        instruction_mirrors: vec![mirror],
        new_ops: false,
        known_empty: false,
        envelopes,
        prim_bboxes_preinflated: false,
        query_frame: RigidQueryFrame::IDENTITY,
        query_frame_is_identity: true,
    }
}

/// Scan `eval` along the points of `path(s)` for s in [0,1] and assert
/// the field never jumps by more than `slope_margin` x the step length —
/// i.e. the field is continuous (no array-bisector tear).
fn assert_field_continuous(
    eval: &SDFEvaluator,
    path: impl Fn(f64) -> [f64; 3],
    steps: usize,
    slope_margin: f64,
    what: &str,
) {
    let mut prev: Option<([f64; 3], f64)> = None;
    for i in 0..=steps {
        let s = i as f64 / steps as f64;
        let p = path(s);
        let d = eval.evaluate_single(p);
        if let Some((pp, pd)) = prev {
            let step =
                ((p[0] - pp[0]).powi(2) + (p[1] - pp[1]).powi(2) + (p[2] - pp[2]).powi(2)).sqrt();
            let jump = (d - pd).abs();
            assert!(
                jump <= step * slope_margin + 1e-9,
                "{what}: field jump {jump:.6} over step {step:.6} at p={p:?} \
                 (allowed {:.6}) — array merge is discontinuous",
                step * slope_margin
            );
        }
        prev = Some((p, d));
    }
}

/// Regression test for the high-blend array tear: the old pairwise
/// smin(smin(center,left),right) merge was order-dependent, so the
/// field jumped by ~0.017*k where the circle fold relabels which
/// sector is "center" (every sector bisector). The symmetric N-way
/// merge must be continuous there at any blend.
#[test]
fn circle_array_blend_continuous_across_bisectors() {
    let tau = std::f64::consts::TAU;
    for &k in &[0.6f64, 1.5, 3.0] {
        let mirror = PrimitiveMirror {
            origin: [0.0, 0.0, 0.0],
            axes: [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            flags: 6,
            flip_flags: 1,
            blend_radius: 2.0,
            taper: 0.0,
            pad5: 0,
        };
        let eval = make_array_evaluator_with_blend(mirror, k, [0.5, 0.5, 0.5]);
        let sa = tau / 6.0;
        // Every bisector, including the wrap one between sectors 5 and 0.
        for bi in 0..6 {
            let bisector = (bi as f64 + 0.5) * sa;
            for &r in &[1.4f64, 2.0, 2.6] {
                let span = 0.02; // radians each side
                assert_field_continuous(
                    &eval,
                    |s| {
                        let a = bisector - span + 2.0 * span * s;
                        [r * a.cos(), r * a.sin(), 0.0]
                    },
                    2000,
                    3.0,
                    &format!("circle k={k} bisector {bi} r={r}"),
                );
            }
        }
    }
}

/// LINE arrays: continuity across interior cell boundaries AND the end
/// cells. The end cells are the sharp case — the candidate membership
/// is asymmetric there ({0,1} vs {0,1,2}) and a 3-cell window tears at
/// high blend even with the symmetric merge; the adaptive window must
/// pull cell 2 in from both sides.
#[test]
fn line_array_blend_continuous_at_cell_boundaries() {
    for &k in &[1.0f64, 2.0, 2.5] {
        let mirror = PrimitiveMirror {
            origin: [0.0, 0.0, 0.0],
            axes: [
                [2.0, 0.0, 0.0], // offset 2 along X => cells at x=0,2,4,6
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            flags: 4,
            flip_flags: 0,
            blend_radius: 0.0,
            taper: 0.0,
            pad5: 0,
        };
        // Slightly fat box (1.6 of the 2.0 spacing) so instances reach
        // across cells the way real overlapping-array scenes do.
        let eval = make_array_evaluator_with_blend(mirror, k, [0.8, 0.5, 0.5]);
        // Boundaries: 0/1 end (x=1), interior 1/2 (x=3), end 2/3 (x=5).
        for &bx in &[1.0f64, 3.0, 5.0] {
            for &y in &[0.45f64, 0.7, 1.2] {
                assert_field_continuous(
                    &eval,
                    |s| [bx - 0.05 + 0.1 * s, y, 0.0],
                    2000,
                    3.0,
                    &format!("line k={k} boundary x={bx} y={y}"),
                );
            }
        }
    }
}

/// Sanity at high blend: copy centers stay inside, far field stays
/// outside, and the field deepens (more material) at the joins rather
/// than thinning.
#[test]
fn circle_array_blend_field_sane() {
    let tau = std::f64::consts::TAU;
    let mirror = PrimitiveMirror {
        origin: [0.0, 0.0, 0.0],
        axes: [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        flags: 6,
        flip_flags: 1,
        blend_radius: 2.0,
        taper: 0.0,
        pad5: 0,
    };
    let blended = make_array_evaluator_with_blend(mirror.clone(), 1.5, [0.5, 0.5, 0.5]);
    let hard = make_array_evaluator_with_blend(mirror, 0.0, [0.5, 0.5, 0.5]);
    for i in 0..6 {
        let a = i as f64 * tau / 6.0;
        let p = [2.0 * a.cos(), 2.0 * a.sin(), 0.0];
        assert!(
            blended.evaluate_single(p) < -0.1,
            "copy {i} center not inside"
        );
    }
    assert!(
        blended.evaluate_single([10.0, 0.0, 0.0]) > 5.0,
        "far field broken"
    );
    // At a join midpoint the smooth union must have at least as much
    // material as the hard union (smin <= min, never thinner).
    let join = [2.0 * (tau / 12.0).cos(), 2.0 * (tau / 12.0).sin(), 0.0];
    assert!(
        blended.evaluate_single(join) <= hard.evaluate_single(join) + 1e-12,
        "smooth array thinner than hard array at the join"
    );
}

// --- Array: every copy that matters, and a smooth merge -----------------------
//
// The oracle below is the array's field by definition: the prim evaluated in
// the frame of EVERY copy, merged once. The fold must agree with it wherever
// the field is near the surface — with copies that overlap, that reach across
// the pivot of a circle, or that are turned against the array direction.

/// One prim at the world origin, turned `turn_z` radians about Z.
fn turned_prim(prim_type: u32, half_extents: [f64; 3], turn_z: f64) -> Primitive {
    let (s, c) = turn_z.sin_cos();
    // World AABB of the turned local box.
    let ex = (c * half_extents[0]).abs() + (s * half_extents[1]).abs();
    let ey = (s * half_extents[0]).abs() + (c * half_extents[1]).abs();
    Primitive {
        // world -> local: rotate by -turn_z.
        inv_matrix: [
            [c, s, 0.0, 0.0],
            [-s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents,
        bbox_min: [-ex, -ey, -half_extents[2]],
        bbox_max: [ex, ey, half_extents[2]],
        min_scale: 1.0,
        curve_faces: None,
        precomp_r: 0.0,
        cone_n_x: 0.0,
        cone_n_y: 0.0,
        is_cyclic: false,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        taper: 0.0,
        grid: None,
        profile_payload: None,
    }
}

fn evaluator_over(
    prim: Primitive,
    instructions: Vec<Instruction>,
    mirrors: Vec<PrimitiveMirror>,
) -> SDFEvaluator {
    let mut prims = vec![prim];
    SDFEvaluator::precompute_primitives(&mut prims);
    let envelopes = EvalEnvelopes::build(&prims, &instructions);
    SDFEvaluator {
        primitives: prims,
        admitted_primitives: 1,
        instructions,
        instruction_mirrors: mirrors,
        new_ops: false,
        known_empty: false,
        envelopes,
        prim_bboxes_preinflated: false,
        query_frame: RigidQueryFrame::IDENTITY,
        query_frame_is_identity: true,
    }
}

/// `prim` under one array with blend `k`. `stamp` puts the content's reach
/// on the OP_ARRAY as `eas3l_compile::array_reach` does for a built chain: the
/// bounding radius of its world box about the slot origin, the box's half
/// width across each slot direction, and fidelity 1.
fn array_evaluator(prim: Primitive, mirror: PrimitiveMirror, k: f64, stamp: bool) -> SDFEvaluator {
    let o = mirror.origin;
    let far = |a: usize| {
        (prim.bbox_min[a] - o[a])
            .abs()
            .max((prim.bbox_max[a] - o[a]).abs())
    };
    let reach = (far(0).powi(2) + far(1).powi(2) + far(2).powi(2)).sqrt();
    // Half width of the box across a unit direction, measured from the
    // slot origin.
    let across = |dir: [f64; 3]| {
        let mut best = 0.0f64;
        for corner in 0..8 {
            let c = |a: usize| {
                if corner >> a & 1 == 0 {
                    prim.bbox_min[a]
                } else {
                    prim.bbox_max[a]
                }
            };
            let d = (c(0) - o[0]) * dir[0] + (c(1) - o[1]) * dir[1] + (c(2) - o[2]) * dir[2];
            best = best.max(d.abs());
        }
        best
    };
    let mk = |op: u32| Instruction {
        op,
        ..Default::default()
    };
    let mut array = mk(OP_ARRAY);
    array.blend = k;
    if stamp {
        array.aux1 = reach;
        array.aux2 = 1.0;
        if mirror.flip_flags == 1 {
            array.profile = across(mirror.axes[1]);
            array.smooth = across(mirror.axes[2]);
        } else {
            let o = mirror.axes[0];
            let len = (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt();
            array.profile = across([o[0] / len, o[1] / len, o[2] / len]);
        }
    }
    evaluator_over(
        prim,
        vec![mk(OP_PUSH_POINT), array, mk(OP_EVAL_PRIM), mk(OP_POP_POINT)],
        vec![mirror],
    )
}

fn line_mirror(count: u32, offset: [f64; 3]) -> PrimitiveMirror {
    PrimitiveMirror {
        origin: [0.0, 0.0, 0.0],
        axes: [offset, [0.0; 3], [0.0; 3]],
        flags: count,
        flip_flags: 0,
        blend_radius: 0.0,
        taper: 0.0,
        pad5: 0,
    }
}

fn circle_mirror(count: u32, radius: f64) -> PrimitiveMirror {
    PrimitiveMirror {
        origin: [0.0, 0.0, 0.0],
        axes: [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        flags: count,
        flip_flags: 1,
        blend_radius: radius,
        taper: 0.0,
        pad5: 0,
    }
}

/// `p` in the frame of copy `j` — written out from the array's definition
/// (origin at 0, circle about Z), not through the fold under test.
fn copy_frame_point(mirror: &PrimitiveMirror, j: usize, p: [f64; 3]) -> [f64; 3] {
    let j = j as f64;
    if mirror.flip_flags == 1 {
        let a = j * std::f64::consts::TAU / mirror.flags as f64;
        let (s, c) = a.sin_cos();
        [
            p[0] * c + p[1] * s - mirror.blend_radius,
            -p[0] * s + p[1] * c,
            p[2],
        ]
    } else {
        let o = mirror.axes[0];
        [p[0] - j * o[0], p[1] - j * o[1], p[2] - j * o[2]]
    }
}

/// The array's field with every copy evaluated.
fn array_oracle(single: &SDFEvaluator, mirror: &PrimitiveMirror, k: f64, p: [f64; 3]) -> f64 {
    let vals: Vec<f64> = (0..mirror.flags as usize)
        .map(|j| single.evaluate_single_exact(copy_frame_point(mirror, j, p)))
        .collect();
    op_smooth_union_n(&vals, k)
}

struct ArrayCase {
    name: &'static str,
    prim: Primitive,
    mirror: PrimitiveMirror,
}

/// Copies that do not stay in their own cell: overlapping, turned against
/// the array direction, or reaching across the pivot. None has more than
/// seven copies, so the fold can list every one.
fn overlapping_array_cases() -> Vec<ArrayCase> {
    let deg = |d: f64| d.to_radians();
    vec![
        ArrayCase {
            name: "line, long box turned 40 degrees, 0.4 apart",
            prim: turned_prim(PRIM_BOX, [1.2, 0.2, 0.3], deg(40.0)),
            mirror: line_mirror(6, [0.4, 0.0, 0.0]),
        },
        ArrayCase {
            name: "line along the diagonal of a long box",
            prim: turned_prim(PRIM_BOX, [1.0, 0.3, 0.3], 0.0),
            mirror: line_mirror(6, [0.35, 0.35, 0.0]),
        },
        ArrayCase {
            name: "line, unit boxes 0.4 apart",
            prim: turned_prim(PRIM_BOX, [0.5, 0.5, 0.5], 0.0),
            mirror: line_mirror(7, [0.4, 0.0, 0.0]),
        },
        ArrayCase {
            name: "circle of 5 unit boxes over the pivot",
            prim: turned_prim(PRIM_BOX, [0.5, 0.5, 0.5], 0.0),
            mirror: circle_mirror(5, 0.3),
        },
        ArrayCase {
            name: "circle of 6 turned bars",
            prim: turned_prim(PRIM_BOX, [1.0, 0.25, 0.3], deg(35.0)),
            mirror: circle_mirror(6, 0.6),
        },
        ArrayCase {
            name: "circle of 5 spokes through the pivot",
            prim: turned_prim(PRIM_BOX, [2.0, 0.1, 0.3], 0.0),
            mirror: circle_mirror(5, 0.3),
        },
    ]
}

/// Grid of probe points over the array's footprint, on two heights.
fn array_probe_points(case: &ArrayCase) -> Vec<[f64; 3]> {
    let reach = case.prim.bbox_max.iter().fold(0.0f64, |a, &b| a.max(b)) + 0.6;
    let (lo, hi) = if case.mirror.flip_flags == 1 {
        let r = case.mirror.blend_radius + reach;
        ([-r, -r], [r, r])
    } else {
        let o = case.mirror.axes[0];
        let n = (case.mirror.flags - 1) as f64;
        (
            [(n * o[0]).min(0.0) - reach, (n * o[1]).min(0.0) - reach],
            [(n * o[0]).max(0.0) + reach, (n * o[1]).max(0.0) + reach],
        )
    };
    let steps = 61;
    let mut pts = Vec::new();
    for &z in &[0.0f64, 0.21] {
        for iy in 0..steps {
            for ix in 0..steps {
                // Irrational-ish offsets keep the probes off cell bisectors
                // and box faces, where two copies tie exactly.
                let x = lo[0] + (hi[0] - lo[0]) * (ix as f64 + 0.137) / steps as f64;
                let y = lo[1] + (hi[1] - lo[1]) * (iy as f64 + 0.291) / steps as f64;
                pts.push([x, y, z]);
            }
        }
    }
    pts
}

/// Symptom B, hard union: a copy is not cut off where it leaves its own
/// cell. With the reach on the instruction the fold agrees with every copy
/// evaluated; the old fold took the nearest copy and its closer neighbour
/// and dropped the rest (a turned bar lost everything past one cell, a ring
/// of boxes over its pivot lost its corners).
#[test]
fn array_hard_union_matches_every_copy_evaluated() {
    for case in overlapping_array_cases() {
        let single = evaluator_over(
            case.prim.clone(),
            vec![Instruction {
                op: OP_EVAL_PRIM,
                ..Default::default()
            }],
            vec![],
        );
        let eval = array_evaluator(case.prim.clone(), case.mirror.clone(), 0.0, true);
        let mut near = 0usize;
        for p in array_probe_points(&case) {
            let want = array_oracle(&single, &case.mirror, 0.0, p);
            let got = eval.evaluate_single_exact(p);
            assert!(
                (got - want).abs() < 1e-9,
                "{}: {got} vs every copy {want} at {p:?}",
                case.name
            );
            if want.abs() < 0.3 {
                near += 1;
            }
        }
        assert!(
            near > 200,
            "{}: only {near} probes near the surface",
            case.name
        );
    }
}

/// Symptom B with a blend: overlapping copies merge to the same value
/// whichever cell the point folds to, and it is the value of all copies
/// merged at once.
#[test]
fn array_blend_matches_every_copy_evaluated() {
    for case in overlapping_array_cases() {
        let single = evaluator_over(
            case.prim.clone(),
            vec![Instruction {
                op: OP_EVAL_PRIM,
                ..Default::default()
            }],
            vec![],
        );
        for &k in &[0.15f64, 0.4] {
            let eval = array_evaluator(case.prim.clone(), case.mirror.clone(), k, true);
            let mut near = 0usize;
            for p in array_probe_points(&case) {
                let want = array_oracle(&single, &case.mirror, k, p);
                let got = eval.evaluate_single_exact(p);
                assert!(
                    (got - want).abs() < 1e-9,
                    "{} k={k}: {got} vs every copy {want} at {p:?}",
                    case.name
                );
                if want.abs() < 0.3 {
                    near += 1;
                }
            }
            assert!(
                near > 200,
                "{} k={k}: only {near} probes near the surface",
                case.name
            );
        }
    }
}

/// Symptom A: raising the blend on a circle array must not crease the
/// surface along the sector bisectors. Spheres have no edges of their own,
/// so any jump of the angular slope across a bisector is the merge's. The
/// old merge jumped by up to half the third copy's weight as soon as the
/// blend reached the copy after next.
#[test]
fn circle_array_blend_is_smooth_across_bisectors() {
    let tau = std::f64::consts::TAU;
    for &(count, ring, r) in &[(6u32, 1.5f64, 0.6f64), (7, 1.5, 0.6), (5, 0.7, 0.6)] {
        for &k in &[0.5f64, 0.8, 1.2] {
            for &stamp in &[true] {
                let eval = array_evaluator(
                    turned_prim(crate::primitives::PRIM_SPHERE, [r, r, r], 0.0),
                    circle_mirror(count, ring),
                    k,
                    stamp,
                );
                let sa = tau / count as f64;
                let h = 1e-6;
                for bi in 0..count {
                    let bisector = (bi as f64 + 0.5) * sa;
                    for step in 0..24 {
                        let rho = 0.15 + 0.1 * step as f64;
                        let f = |a: f64| {
                            eval.evaluate_single_exact([rho * a.cos(), rho * a.sin(), 0.05])
                        };
                        let before = (f(bisector) - f(bisector - 2.0 * h)) / (2.0 * h);
                        let after = (f(bisector + 2.0 * h) - f(bisector)) / (2.0 * h);
                        assert!(
                            (before - after).abs() < 1e-3,
                            "count={count} ring={ring} k={k} stamp={stamp} bisector {bi} rho={rho:.2}: \
                             angular slope {before:.5} before, {after:.5} after"
                        );
                    }
                }
            }
        }
    }
}

/// More copies than the fold can list (twelve on a ring, all meeting at the
/// pivot): the value stays within a hair of every copy merged, where the
/// old merge was off by a multiple of the blend.
#[test]
fn circle_array_blend_stays_close_with_more_copies_than_the_list() {
    let k = 0.6;
    let prim = turned_prim(PRIM_BOX, [0.5, 0.5, 0.5], 0.0);
    let mirror = circle_mirror(12, 1.5);
    let single = evaluator_over(
        prim.clone(),
        vec![Instruction {
            op: OP_EVAL_PRIM,
            ..Default::default()
        }],
        vec![],
    );
    let eval = array_evaluator(prim, mirror.clone(), k, true);
    let case = ArrayCase {
        name: "ring of 12",
        prim: turned_prim(PRIM_BOX, [0.5, 0.5, 0.5], 0.0),
        mirror: mirror.clone(),
    };
    for p in array_probe_points(&case) {
        let want = array_oracle(&single, &mirror, k, p);
        let got = eval.evaluate_single_exact(p);
        if want.abs() < 0.3 {
            assert!(
                (got - want).abs() < 0.02 * k,
                "ring of 12: {got} vs every copy {want} at {p:?}"
            );
        }
    }
}

/// Copies that stay in their own cells, probed from the surface out to far
/// away: the bounds must never skip a copy that matters. A hard union is
/// exact everywhere. A blend is exact near the surface; far out, where the
/// copies' distances crowd together, more of them than the list holds fall
/// inside the blend, each with next to no weight.
#[test]
fn array_matches_every_copy_evaluated_at_any_distance() {
    let prim = turned_prim(PRIM_BOX, [0.5, 0.5, 0.5], 0.0);
    for &(k, ref mirror) in &[
        (0.0f64, line_mirror(20, [1.0, 0.0, 0.0])),
        (0.3, line_mirror(20, [1.0, 0.0, 0.0])),
        (0.0, line_mirror(20, [0.7, 0.4, 0.0])),
        (0.0, circle_mirror(16, 4.0)),
        (0.3, circle_mirror(16, 4.0)),
    ] {
        let single = evaluator_over(
            prim.clone(),
            vec![Instruction {
                op: OP_EVAL_PRIM,
                ..Default::default()
            }],
            vec![],
        );
        let eval = array_evaluator(prim.clone(), mirror.clone(), k, true);
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..20_000 {
            let p = [
                next() * 40.0 - 10.0,
                next() * 30.0 - 15.0,
                next() * 12.0 - 6.0,
            ];
            let want = array_oracle(&single, mirror, k, p);
            let got = eval.evaluate_single_exact(p);
            let tol = if want <= 1.0 { 1e-9 } else { 1e-9 + 0.02 * k };
            assert!(
                (got - want).abs() <= tol,
                "k={k}: {got} vs every copy {want} at {p:?}"
            );
        }
    }
}

/// The slab bound is what lets a row of slats — long across the array,
/// thin along it — skip its neighbours: the ball about one slat holds three
/// of them. Count the evaluations to prove the skip happens, and check the
/// value against every copy to prove it is allowed.
#[test]
fn array_slab_bound_skips_neighbours_a_ball_would_not() {
    use std::cell::Cell;
    let half = [0.05, 2.0, 0.3];
    let reach = ArrayReach {
        ball: (0.05f64 * 0.05 + 4.0 + 0.09).sqrt(),
        slab: [0.05, 0.0],
        fidelity: 1.0,
    };
    let mirror = line_mirror(9, [0.5, 0.0, 0.0]);
    let single = evaluator_over(
        turned_prim(PRIM_BOX, half, 0.0),
        vec![Instruction {
            op: OP_EVAL_PRIM,
            ..Default::default()
        }],
        vec![],
    );
    // On the face of the middle slat, a third of the way to the next one.
    for &p in &[
        [2.05 + 0.15, 0.4, 0.0],
        [2.0, 1.1, 0.3 + 0.1],
        [1.83, -1.7, 0.1],
    ] {
        for (slab, most) in [([0.05, 0.0], 0usize), ([0.0, 0.0], 6)] {
            let reach = ArrayReach { slab, ..reach };
            let fold = array_fold(&mirror, 0.0, &reach, p);
            let mut arr = ArrayNeighbors::none();
            arr.count = fold.count;
            arr.pts = fold.pts;
            arr.lb = fold.lb;
            arr.reach = reach.known();
            let evals = Cell::new(0usize);
            let got = array_merge(single.evaluate_single_exact(fold.folded), &arr, None, |q| {
                evals.set(evals.get() + 1);
                single.evaluate_single_exact(q)
            });
            let want = array_oracle(&single, &mirror, 0.0, p);
            assert!((got - want).abs() < 1e-12, "{got} vs {want} at {p:?}");
            if most == 0 {
                assert_eq!(
                    evals.get(),
                    0,
                    "the slab must clear every neighbour at {p:?}"
                );
            } else {
                assert!(
                    evals.get() >= 2,
                    "without the slab the ball alone cannot clear the neighbours at {p:?}"
                );
            }
        }
    }
}

/// No reach on the instruction: the content stays in its cell, and the
/// copy in the point's cell plus the neighbour it leans to are the whole
/// hard union — at any distance, not only near the surface.
#[test]
fn array_without_reach_keeps_the_cell_window() {
    let prim = turned_prim(PRIM_BOX, [0.4, 0.4, 0.4], 0.0);
    for mirror in [line_mirror(5, [1.0, 0.0, 0.0]), circle_mirror(6, 2.0)] {
        let single = evaluator_over(
            prim.clone(),
            vec![Instruction {
                op: OP_EVAL_PRIM,
                ..Default::default()
            }],
            vec![],
        );
        let eval = array_evaluator(prim.clone(), mirror.clone(), 0.0, false);
        let case = ArrayCase {
            name: "cells",
            prim: prim.clone(),
            mirror: mirror.clone(),
        };
        for p in array_probe_points(&case) {
            let want = array_oracle(&single, &mirror, 0.0, p);
            let got = eval.evaluate_single_exact(p);
            assert!((got - want).abs() < 1e-9, "{got} vs {want} at {p:?}");
        }
    }
}

/// Copy `j`'s content point for the source content point `x` — the inverse
/// of [`copy_frame_point`].
fn copy_of_point(mirror: &PrimitiveMirror, j: usize, x: [f64; 3]) -> [f64; 3] {
    let j = j as f64;
    if mirror.flip_flags == 1 {
        let a = j * std::f64::consts::TAU / mirror.flags as f64;
        let (s, c) = a.sin_cos();
        let u = x[0] + mirror.blend_radius;
        [u * c - x[1] * s, u * s + x[1] * c, x[2]]
    } else {
        let o = mirror.axes[0];
        [x[0] + j * o[0], x[1] + j * o[1], x[2] + j * o[2]]
    }
}

/// Reach lanes for content made of `corners` about `mirror`'s slot, as
/// `eas3l_compile::array_reach` stamps them (fidelity 1; `pad` widens the bounds
/// for an inner blend).
fn reach_lanes(corners: &[[f64; 3]], mirror: &PrimitiveMirror, pad: f64) -> (f64, f64, f64) {
    let o = mirror.origin;
    let rel = |c: &[f64; 3]| [c[0] - o[0], c[1] - o[1], c[2] - o[2]];
    let ball = corners
        .iter()
        .map(|c| {
            let r = rel(c);
            (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt()
        })
        .fold(0.0f64, f64::max);
    let across = |dir: [f64; 3]| {
        corners
            .iter()
            .map(|c| {
                let r = rel(c);
                (r[0] * dir[0] + r[1] * dir[1] + r[2] * dir[2]).abs()
            })
            .fold(0.0f64, f64::max)
    };
    if mirror.flip_flags == 1 {
        (
            ball + pad,
            across(mirror.axes[1]) + pad,
            across(mirror.axes[2]) + pad,
        )
    } else {
        let d = mirror.axes[0];
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        (
            ball + pad,
            across([d[0] / len, d[1] / len, d[2] / len]) + pad,
            0.0,
        )
    }
}

/// `prim` under two arrays: `inner` (the first modifier) inside `outer`
/// (the second), blends `k_in` / `k_out`. `stamp` puts each array's reach
/// on its OP_ARRAY — the outer one's measured over every inner copy.
fn stacked_evaluator(
    prim: Primitive,
    inner: PrimitiveMirror,
    outer: PrimitiveMirror,
    (k_in, k_out): (f64, f64),
    stamp: bool,
) -> SDFEvaluator {
    let mut corners = Vec::new();
    for c in 0..8 {
        corners.push(std::array::from_fn::<f64, 3, _>(|a| {
            if c >> a & 1 == 0 {
                prim.bbox_min[a]
            } else {
                prim.bbox_max[a]
            }
        }));
    }
    let row: Vec<[f64; 3]> = (0..inner.flags as usize)
        .flat_map(|j| corners.iter().map(move |&x| (j, x)))
        .map(|(j, x)| copy_of_point(&inner, j, x))
        .collect();
    let mk = |op: u32| Instruction {
        op,
        ..Default::default()
    };
    let array = |slot: usize, k: f64, lanes: Option<(f64, f64, f64)>| {
        let mut ins = mk(OP_ARRAY);
        ins.idx = slot;
        ins.blend = k;
        if let Some((ball, a, b)) = lanes {
            ins.aux1 = ball;
            ins.profile = a;
            ins.smooth = b;
            ins.aux2 = 1.0;
        }
        ins
    };
    let outer_lanes = stamp.then(|| reach_lanes(&row, &outer, 0.5 * k_in));
    let inner_lanes = stamp.then(|| reach_lanes(&corners, &inner, 0.0));
    evaluator_over(
        prim,
        vec![
            mk(OP_PUSH_POINT),
            array(1, k_out, outer_lanes),
            mk(OP_PUSH_POINT),
            array(0, k_in, inner_lanes),
            mk(OP_EVAL_PRIM),
            mk(OP_POP_POINT),
            mk(OP_POP_POINT),
        ],
        vec![inner, outer],
    )
}

/// Both arrays with every copy evaluated: the inner array's merge at every
/// outer copy, then the outer merge of those.
fn stacked_oracle(
    single: &SDFEvaluator,
    inner: &PrimitiveMirror,
    outer: &PrimitiveMirror,
    (k_in, k_out): (f64, f64),
    p: [f64; 3],
) -> f64 {
    let rows: Vec<f64> = (0..outer.flags as usize)
        .map(|j| array_oracle(single, inner, k_in, copy_frame_point(outer, j, p)))
        .collect();
    op_smooth_union_n(&rows, k_out)
}

struct StackCase {
    name: &'static str,
    prim: Primitive,
    inner: PrimitiveMirror,
    outer: PrimitiveMirror,
}

fn stacked_cases() -> Vec<StackCase> {
    let deg = |d: f64| d.to_radians();
    vec![
        StackCase {
            name: "grid of unit boxes side by side",
            prim: turned_prim(PRIM_BOX, [0.5, 0.5, 0.5], 0.0),
            inner: line_mirror(3, [1.0, 0.0, 0.0]),
            outer: line_mirror(3, [0.0, 1.0, 0.0]),
        },
        StackCase {
            name: "grid of spheres apart",
            prim: turned_prim(crate::primitives::PRIM_SPHERE, [0.5, 0.5, 0.5], 0.0),
            inner: line_mirror(3, [1.3, 0.0, 0.0]),
            outer: line_mirror(3, [0.0, 1.3, 0.0]),
        },
        StackCase {
            name: "grid of turned bars leaving both cells",
            prim: turned_prim(PRIM_BOX, [1.0, 0.2, 0.3], deg(40.0)),
            inner: line_mirror(4, [0.5, 0.0, 0.0]),
            outer: line_mirror(3, [0.0, 0.45, 0.0]),
        },
        StackCase {
            name: "rows of turned bars along a diagonal",
            prim: turned_prim(PRIM_BOX, [0.8, 0.2, 0.3], deg(-25.0)),
            inner: line_mirror(3, [0.0, 0.0, 0.4]),
            outer: line_mirror(4, [0.45, 0.3, 0.0]),
        },
        StackCase {
            name: "ring over its pivot, stacked",
            prim: turned_prim(PRIM_BOX, [0.5, 0.5, 0.25], 0.0),
            inner: circle_mirror(5, 0.3),
            outer: line_mirror(3, [0.0, 0.0, 0.4]),
        },
        // A reported scene: spheres apart, a row along Y
        // repeated along a diagonal — the row leaves the diagonal's cells,
        // and whole spheres went missing. Both modifier orders.
        StackCase {
            name: "spheres along Y, rows along a diagonal",
            prim: turned_prim(crate::primitives::PRIM_SPHERE, [1.0, 1.0, 1.0], 0.0),
            inner: line_mirror(3, [0.0, 2.4, 0.0]),
            outer: line_mirror(3, [2.6, -1.0, 0.0]),
        },
        StackCase {
            name: "spheres along a diagonal, rows along Y",
            prim: turned_prim(crate::primitives::PRIM_SPHERE, [1.0, 1.0, 1.0], 0.0),
            inner: line_mirror(3, [2.6, -1.0, 0.0]),
            outer: line_mirror(3, [0.0, 2.4, 0.0]),
        },
        StackCase {
            name: "a row of bars turned round a ring",
            prim: turned_prim(PRIM_BOX, [0.6, 0.15, 0.3], deg(30.0)),
            inner: line_mirror(3, [0.35, 0.0, 0.0]),
            outer: circle_mirror(5, 1.2),
        },
    ]
}

/// Probe grid over a stack's footprint (both arrays' copies of the box), on
/// three heights.
fn stacked_probe_points(case: &StackCase) -> Vec<[f64; 3]> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for i in 0..case.inner.flags as usize {
        for j in 0..case.outer.flags as usize {
            for c in 0..8 {
                let x = std::array::from_fn::<f64, 3, _>(|a| {
                    if c >> a & 1 == 0 {
                        case.prim.bbox_min[a]
                    } else {
                        case.prim.bbox_max[a]
                    }
                });
                let q = copy_of_point(&case.outer, j, copy_of_point(&case.inner, i, x));
                for a in 0..3 {
                    lo[a] = lo[a].min(q[a]);
                    hi[a] = hi[a].max(q[a]);
                }
            }
        }
    }
    let steps = 41;
    let mut pts = Vec::new();
    for &fz in &[0.31f64, 0.5, 0.77] {
        let z = lo[2] - 0.3 + (hi[2] - lo[2] + 0.6) * fz;
        for iy in 0..steps {
            for ix in 0..steps {
                let x = lo[0] - 0.4 + (hi[0] - lo[0] + 0.8) * (ix as f64 + 0.137) / steps as f64;
                let y = lo[1] - 0.4 + (hi[1] - lo[1] + 0.8) * (iy as f64 + 0.291) / steps as f64;
                pts.push([x, y, z]);
            }
        }
    }
    pts
}

/// Two arrays on one shape are the field of every copy of both: the inner
/// array's copies of each outer copy, hard or blended at either level. The
/// inner array used to take the outer array's list over — its copies were
/// cut where they left their cell and never blended.
#[test]
fn stacked_arrays_match_every_copy_evaluated() {
    for case in stacked_cases() {
        let single = evaluator_over(
            case.prim.clone(),
            vec![Instruction {
                op: OP_EVAL_PRIM,
                ..Default::default()
            }],
            vec![],
        );
        for ks in [(0.0, 0.0), (0.25, 0.0), (0.0, 0.25), (0.15, 0.3)] {
            let eval = stacked_evaluator(
                case.prim.clone(),
                case.inner.clone(),
                case.outer.clone(),
                ks,
                true,
            );
            let mut near = 0usize;
            for p in stacked_probe_points(&case) {
                let want = stacked_oracle(&single, &case.inner, &case.outer, ks, p);
                let got = eval.evaluate_single_exact(p);
                assert!(
                    (got - want).abs() < 1e-9,
                    "{} k={ks:?}: {got} vs every copy {want} at {p:?}",
                    case.name
                );
                if want.abs() < 0.2 {
                    near += 1;
                }
            }
            assert!(
                near > 300,
                "{} k={ks:?}: only {near} probes near the surface",
                case.name
            );
        }
    }
}

/// Copies that stay in their cells need no reach on either array: the cell
/// windows of both, crossed, are the whole stack.
#[test]
fn stacked_arrays_in_their_cells_need_no_reach() {
    let case = &stacked_cases()[0];
    let single = evaluator_over(
        case.prim.clone(),
        vec![Instruction {
            op: OP_EVAL_PRIM,
            ..Default::default()
        }],
        vec![],
    );
    for ks in [(0.0, 0.0), (0.2, 0.0), (0.0, 0.2), (0.2, 0.2)] {
        let eval = stacked_evaluator(
            case.prim.clone(),
            case.inner.clone(),
            case.outer.clone(),
            ks,
            false,
        );
        for p in stacked_probe_points(case) {
            let want = stacked_oracle(&single, &case.inner, &case.outer, ks, p);
            let got = eval.evaluate_single_exact(p);
            assert!(
                (got - want).abs() < 1e-9,
                "k={ks:?}: {got} vs {want} at {p:?}"
            );
        }
    }
}

/// Boxes overlapping more than three cells deep in both arrays (9 × 9 boxes
/// 0.3 apart, two wide): each fold lists its six nearest copies, which for
/// content symmetric about its copy is still the whole stack, and nothing
/// reads a slot it did not write.
#[test]
fn stacked_arrays_of_deeply_overlapping_copies_stay_exact() {
    let prim = turned_prim(PRIM_BOX, [1.0, 1.0, 0.3], 0.0);
    let inner = line_mirror(9, [0.3, 0.0, 0.0]);
    let outer = line_mirror(9, [0.0, 0.3, 0.0]);
    let single = evaluator_over(
        prim.clone(),
        vec![Instruction {
            op: OP_EVAL_PRIM,
            ..Default::default()
        }],
        vec![],
    );
    let eval = stacked_evaluator(prim, inner.clone(), outer.clone(), (0.0, 0.0), true);
    for p in [[1.2, 1.2, 0.0], [0.1, 2.5, 0.35], [3.5, 3.4, 0.0]] {
        let want = stacked_oracle(&single, &inner, &outer, (0.0, 0.0), p);
        let got = eval.evaluate_single_exact(p);
        assert!(got.is_finite());
        assert!((got - want).abs() < 1e-9, "{got} vs {want} at {p:?}");
    }
}

/// A one-box tape under OP_BEND around Z, with the slot entry as the GPU
/// packs it: `flip_flags` bit 0 = limits on, lower in the spare origin.w
/// (`taper`), upper's f32 bits in the spare `_pad5`.
fn bend_evaluator(k: f64, limits: Option<[f32; 2]>) -> SDFEvaluator {
    let (flip_flags, taper, pad5) = match limits {
        Some([lo, hi]) => (1, f64::from(lo), hi.to_bits()),
        None => (0, 0.0, 0),
    };
    let bend = PrimitiveMirror {
        origin: [0.25, -0.5, 0.1],
        axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        flags: 2,
        flip_flags,
        blend_radius: k,
        taper,
        pad5,
    };
    SDFEvaluator::new_with_instructions(
        vec![boxed_prim([0.25, -0.5, 0.6], [0.3, 0.2, 1.4])],
        vec![
            op(OP_PUSH_POINT, 0),
            op(OP_BEND, 0),
            op(OP_EVAL_PRIM, 0),
            op(OP_POP_POINT, 0),
        ],
        vec![bend],
    )
}

/// The VM reads a limited bend off the slot exactly as the WGSL does —
/// and an unlimited one (bit 0 clear) ignores whatever the spare lanes hold.
#[test]
fn bend_limits_ride_flip_flags_origin_w_and_pad5() {
    let k = 0.9;
    let (lo, hi) = (-0.4f32, 0.65f32);
    let limited = bend_evaluator(k, Some([lo, hi]));
    let plain = bend_evaluator(k, None);
    let straight = SDFEvaluator::new_with_instructions(
        vec![boxed_prim([0.25, -0.5, 0.6], [0.3, 0.2, 1.4])],
        vec![op(OP_EVAL_PRIM, 0)],
        Vec::new(),
    );
    let origin = [0.25, -0.5, 0.1];
    let mut differs = 0;
    for i in 0..9 {
        for j in 0..9 {
            let p = [
                origin[0] - 1.2 + 0.3 * f64::from(i),
                origin[1],
                origin[2] - 1.5 + 0.45 * f64::from(j),
            ];
            let local = [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]];
            let warp = |limits| {
                let q = domain_ops::op_bend(local, k, 2, limits);
                [q[0] + origin[0], q[1] + origin[1], q[2] + origin[2]]
            };
            let want = straight.evaluate_single_exact(warp(Some([f64::from(lo), f64::from(hi)])));
            let got = limited.evaluate_single_exact(p);
            assert!((got - want).abs() <= 1e-12, "p {p:?}: {got} vs {want}");
            let want_plain = straight.evaluate_single_exact(warp(None));
            assert!(
                (plain.evaluate_single_exact(p) - want_plain).abs() <= 1e-12,
                "p {p:?}"
            );
            if (got - plain.evaluate_single_exact(p)).abs() > 1e-6 {
                differs += 1;
            }
        }
    }
    // Points past the limits really took the clamped branch.
    assert!(differs > 10, "limits changed only {differs} samples");
}
