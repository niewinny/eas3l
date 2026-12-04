//! Every mesher must wind its faces the same way round.
//!
//! `DualContouringMesher::emit_face`
//! reversed the quad when the lower edge corner was OUTSIDE, the opposite of
//! the adaptive mesher's `if v_lo < 0.0 { quad.reverse() }` for the identical
//! cell ordering. Every face of the uniform-DC output therefore wound
//! inside-out — normals pointing into the solid — while Marching Cubes and
//! the adaptive DC agreed with each other.
//!
//! The oracle is the mesh's own signed volume (divergence theorem over the
//! triangle fan of each face): positive for an outward-oriented closed
//! surface, negative for an inverted one. Its MAGNITUDE is the enclosed
//! volume, so the three meshers also have to agree on that.

use std::sync::Arc;

use eas3l_meshing::mesher::{
    AdaptiveDualContouringMesher, DualContouringMesher, MarchingCubesMesher, MeshOutput, NoProgress,
};
use eas3l_sdf::evaluator::{Instruction, Primitive, SDFEvaluator, OP_EVAL_PRIM};
use eas3l_sdf::primitives::PRIM_SPHERE;

fn sphere(radius: f64) -> SDFEvaluator {
    let prim = Primitive {
        profile_payload: None,
        inv_matrix: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type: PRIM_SPHERE,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents: [radius; 3],
        bbox_min: [-radius; 3],
        bbox_max: [radius; 3],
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
    };
    SDFEvaluator::new_with_instructions(
        vec![prim],
        vec![Instruction {
            op: OP_EVAL_PRIM,
            ..Default::default()
        }],
        vec![],
    )
}

/// Signed volume of a closed mesh: sum over each face's triangle fan of
/// `dot(a, cross(b, c)) / 6`. Positive when faces wind CCW seen from outside.
fn signed_volume(out: &MeshOutput) -> f64 {
    let v = |i: i32| -> [f64; 3] {
        let b = i as usize * 3;
        [
            out.vertices[b] as f64,
            out.vertices[b + 1] as f64,
            out.vertices[b + 2] as f64,
        ]
    };
    let mut total = 0.0;
    for (f, &size) in out.face_sizes.iter().enumerate() {
        let start = out.loop_starts[f] as usize;
        let n = size as usize;
        if n < 3 {
            continue;
        }
        let a = v(out.face_indices[start]);
        for k in 1..n - 1 {
            let b = v(out.face_indices[start + k]);
            let c = v(out.face_indices[start + k + 1]);
            let cross = [
                b[1] * c[2] - b[2] * c[1],
                b[2] * c[0] - b[0] * c[2],
                b[0] * c[1] - b[1] * c[0],
            ];
            total += a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2];
        }
    }
    total / 6.0
}

#[test]
fn every_mesher_winds_faces_outward() {
    const R: f64 = 1.0;
    let exact = 4.0 / 3.0 * std::f64::consts::PI * R * R * R;

    let eval = Arc::new(sphere(R));
    let bmin = [-1.5, -1.5, -1.5];
    let bmax = [1.5, 1.5, 1.5];

    let mc = MarchingCubesMesher::new(Arc::clone(&eval), 32).generate(bmin, bmax, &NoProgress);
    let dc = DualContouringMesher::new(Arc::clone(&eval), 32).generate(bmin, bmax, &NoProgress);
    let adc = AdaptiveDualContouringMesher::new(Arc::clone(&eval), 32, 0, 30.0).generate(
        bmin,
        bmax,
        &NoProgress,
    );

    for (name, out) in [("mc", &mc), ("dc", &dc), ("adc", &adc)] {
        let vol = signed_volume(out);
        assert!(
            vol > 0.0,
            "{name}: signed volume {vol} is negative — faces wound inside-out"
        );
        assert!(
            (vol - exact).abs() < 0.25 * exact,
            "{name}: enclosed volume {vol} is nowhere near the sphere's {exact}"
        );
    }
}
