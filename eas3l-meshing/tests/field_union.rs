//! Several fields meshed as the one solid they make together.
//!
//! Two chains that both hold a shape each have it in their field, so meshing
//! them one by one puts it in two meshes, overlapping. `FieldUnion` is the
//! least of the parts' distances: every mesher takes it where it takes an
//! evaluator and the shared shape is in the result once. These cases hold
//! that, and that a union of one part is that part bit for bit, so the
//! meshers' own fingerprints do not move.

use std::collections::HashMap;
use std::sync::Arc;

use eas3l_meshing::mesher::{
    AdaptiveDualContouringMesher, DualContouringMesher, MarchingCubesMesher, MeshOutput, NoProgress,
};
use eas3l_meshing::{FieldUnion, MeshField};
use eas3l_sdf::evaluator::{Instruction, Primitive, SDFEvaluator, OP_EVAL_PRIM};
use eas3l_sdf::primitives::PRIM_SPHERE;

fn sphere_at(centre: [f64; 3], radius: f64) -> Arc<SDFEvaluator> {
    let prim = Primitive {
        profile_payload: None,
        // World to local: the point less the centre.
        inv_matrix: [
            [1.0, 0.0, 0.0, -centre[0]],
            [0.0, 1.0, 0.0, -centre[1]],
            [0.0, 0.0, 1.0, -centre[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        prim_type: PRIM_SPHERE,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        half_extents: [radius; 3],
        bbox_min: [centre[0] - radius, centre[1] - radius, centre[2] - radius],
        bbox_max: [centre[0] + radius, centre[1] + radius, centre[2] + radius],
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
    Arc::new(SDFEvaluator::new_with_instructions(
        vec![prim],
        vec![Instruction {
            op: OP_EVAL_PRIM,
            ..Default::default()
        }],
        vec![],
    ))
}

fn union(parts: &[&Arc<SDFEvaluator>]) -> Arc<dyn MeshField> {
    Arc::new(FieldUnion::new(
        parts.iter().map(|part| Arc::clone(part)).collect(),
    ))
}

const LOW: [f64; 3] = [-2.2, -1.6, -1.6];
const HIGH: [f64; 3] = [2.2, 1.6, 1.6];

/// The three meshers over one field, by name, the adaptive one a level deep.
fn meshes(field: &Arc<dyn MeshField>, resolution: usize) -> [(&'static str, MeshOutput); 3] {
    meshes_at(field, resolution, 1)
}

fn meshes_at(
    field: &Arc<dyn MeshField>,
    resolution: usize,
    depth: usize,
) -> [(&'static str, MeshOutput); 3] {
    [
        (
            "marching cubes",
            MarchingCubesMesher::for_field(Arc::clone(field), resolution).generate(
                LOW,
                HIGH,
                &NoProgress,
            ),
        ),
        (
            "dual contouring",
            DualContouringMesher::for_field(Arc::clone(field), resolution).generate(
                LOW,
                HIGH,
                &NoProgress,
            ),
        ),
        (
            "adaptive dual contouring",
            AdaptiveDualContouringMesher::for_field(Arc::clone(field), resolution, depth, 30.0)
                .generate(LOW, HIGH, &NoProgress),
        ),
    ]
}

fn signed_volume(out: &MeshOutput) -> f64 {
    let at = |i: i32| -> [f64; 3] {
        let b = i as usize * 3;
        [
            out.vertices[b] as f64,
            out.vertices[b + 1] as f64,
            out.vertices[b + 2] as f64,
        ]
    };
    let mut total = 0.0;
    for (face, &size) in out.face_sizes.iter().enumerate() {
        let start = out.loop_starts[face] as usize;
        let a = at(out.face_indices[start]);
        for k in 1..size as usize - 1 {
            let b = at(out.face_indices[start + k]);
            let c = at(out.face_indices[start + k + 1]);
            total += a[0] * (b[1] * c[2] - b[2] * c[1])
                + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0]);
        }
    }
    total / 6.0
}

/// Edges not walked exactly once each way: none on a closed, manifold,
/// consistently wound surface.
fn broken_edges(out: &MeshOutput) -> usize {
    let mut walks: HashMap<(i32, i32), (u32, u32)> = HashMap::new();
    for (face, &size) in out.face_sizes.iter().enumerate() {
        let start = out.loop_starts[face] as usize;
        let size = size as usize;
        for k in 0..size {
            let a = out.face_indices[start + k];
            let b = out.face_indices[start + (k + 1) % size];
            let entry = walks.entry((a.min(b), a.max(b))).or_default();
            if a < b {
                entry.0 += 1;
            } else {
                entry.1 += 1;
            }
        }
    }
    walks.values().filter(|&&walk| walk != (1, 1)).count()
}

/// The volume two unit spheres make together, their centres `d` apart.
fn two_spheres(d: f64) -> f64 {
    let one = 4.0 / 3.0 * std::f64::consts::PI;
    let lens = std::f64::consts::PI * (2.0 - d).powi(2) * (d * d + 4.0 * d) / (12.0 * d);
    2.0 * one - lens
}

#[test]
fn a_union_of_one_part_is_that_part_bit_for_bit() {
    let part = sphere_at([0.3, -0.1, 0.2], 1.0);
    let field = union(&[&part]);
    let own = [
        MarchingCubesMesher::new(Arc::clone(&part), 24).generate(LOW, HIGH, &NoProgress),
        DualContouringMesher::new(Arc::clone(&part), 24).generate(LOW, HIGH, &NoProgress),
        AdaptiveDualContouringMesher::new(Arc::clone(&part), 24, 1, 30.0).generate(
            LOW,
            HIGH,
            &NoProgress,
        ),
    ];
    for ((name, fused), own) in meshes(&field, 24).iter().zip(&own) {
        assert!(
            !own.vertices.is_empty(),
            "{name}: the part meshed to nothing"
        );
        assert_eq!(
            fused
                .vertices
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            own.vertices.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{name}: vertices moved"
        );
        assert_eq!(fused.face_indices, own.face_indices, "{name}: faces moved");
        assert_eq!(fused.face_sizes, own.face_sizes, "{name}: face sizes moved");
    }
    let points = [[0.9, 0.2, -0.4], [1.3, -0.1, 0.2], [-2.0, 0.5, 0.5]];
    assert_eq!(field.evaluate_exact(&points), part.evaluate_exact(&points));
    assert_eq!(
        field.gradient(&points, 1e-4),
        part.gradient(&points, 1e-4),
        "a single part's gradient is its own"
    );
    assert_eq!(
        field.gradient_single(points[0], 1e-4),
        part.gradient_single(points[0], 1e-4)
    );
}

#[test]
fn a_shape_two_parts_both_hold_is_in_the_union_once() {
    // The same sphere twice is the case of a shape two chains share. Meshed
    // one by one it is two coincident meshes; as a union it is one.
    let shared = sphere_at([0.0; 3], 1.0);
    let once = union(&[&shared]);
    let twice = union(&[&shared, &shared]);
    for ((name, a), (_, b)) in meshes(&once, 24).iter().zip(meshes(&twice, 24).iter()) {
        assert_eq!(
            a.face_sizes.len(),
            b.face_sizes.len(),
            "{name}: the shared shape was meshed twice"
        );
        assert_eq!(a.vertices, b.vertices, "{name}: the shared shape moved");
    }
}

#[test]
fn two_overlapping_parts_mesh_as_one_closed_solid() {
    let d = 1.2;
    let left = sphere_at([-0.5 * d, 0.0, 0.0], 1.0);
    let right = sphere_at([0.5 * d, 0.0, 0.0], 1.0);
    let field = union(&[&left, &right]);
    let expected = two_spheres(d);
    let apart = 2.0 * 4.0 / 3.0 * std::f64::consts::PI;
    // (The adaptive mesher at its base depth: a level deeper it leaves edges
    // with four faces on this shape whichever way the field is built, as one
    // evaluator too. That is the mesher's, not the union's.)
    for (name, out) in meshes_at(&field, 48, 0) {
        assert_eq!(broken_edges(&out), 0, "{name}: the union is open or folded");
        let volume = signed_volume(&out);
        assert!(
            (volume - expected).abs() < 0.03 * expected,
            "{name}: volume {volume}, the two spheres together hold {expected}"
        );
        assert!(
            volume < 0.9 * apart,
            "{name}: volume {volume} counts the overlap twice ({apart} apart)"
        );
    }
}

#[test]
fn the_union_is_the_least_distance_and_its_own_slope() {
    let left = sphere_at([-0.6, 0.0, 0.0], 1.0);
    let right = sphere_at([0.6, 0.0, 0.0], 1.0);
    let field = union(&[&left, &right]);
    let points = [[-1.9, 0.1, 0.0], [1.7, -0.2, 0.3], [0.0, 1.4, 0.2]];
    let fused = field.evaluate_exact(&points);
    let a = left.evaluate_exact(&points);
    let b = right.evaluate_exact(&points);
    for i in 0..points.len() {
        assert_eq!(fused[i], a[i].min(b[i]));
    }
    assert_eq!(fused, field.try_evaluate_exact(&points).unwrap());
    // Away from where the two meet, the slope is the nearer part's own.
    let slopes = field.gradient(&points[..2], 1e-4);
    let nearer = [
        left.gradient(&points[..1], 1e-4)[0],
        right.gradient(&points[1..2], 1e-4)[0],
    ];
    for (got, want) in slopes.iter().zip(&nearer) {
        for axis in 0..3 {
            assert!((got[axis] - want[axis]).abs() < 1e-9, "{got:?} != {want:?}");
        }
    }
    let single = field.gradient_single(points[0], 1e-4);
    for axis in 0..3 {
        assert!((single[axis] - nearer[0][axis]).abs() < 1e-9);
    }
    assert_eq!(slopes, field.try_gradient(&points[..2], 1e-4).unwrap());
}

#[test]
fn a_union_of_nothing_has_no_surface() {
    let field = union(&[]);
    assert!(field.is_known_empty());
    for (name, out) in meshes(&field, 16) {
        assert!(out.vertices.is_empty(), "{name}: a mesh of nothing");
        assert!(out.face_sizes.is_empty(), "{name}: faces of nothing");
    }
}
