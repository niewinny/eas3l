//! Geometric invariants of portable editing operations, independent of the
//! Blender event/publication layer and the frozen source migration fixtures.
use eas3l_kernel::modeling::point_edits::{self, PointEdit, PointEditReply, ScalarValue};
use eas3l_kernel::modeling::{
    bend::{self, Bend},
    dimensions::*,
};
use eas3l_kernel::modeling::{
    commands::{self, Attachment, Command},
    identity_matrix, AnalyticKind, BooleanKind, ModifierSpec, Node, Operation, PrimitiveSpec,
    Shape, ShapeDescription,
};

fn policy() -> DimensionPolicy {
    DimensionPolicy {
        min_half: 0.001,
        screw_min_half: 0.000001,
    }
}
fn boundary(kind: &str, axis: usize, side: i32) -> BoundaryInput {
    BoundaryInput {
        kind: kind.into(),
        axis,
        side,
        half_extents: [2.0, 3.0, 4.0],
        center: [7.0, -1.0, 8.0],
        profile: vec![],
        direction: None,
        policy: policy(),
    }
}
fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() < 2e-11 * a.abs().max(b.abs()).max(1.0),
        "{a} != {b}"
    );
}

fn scaled_input(kind: &str) -> ScaledDimensionsInput {
    ScaledDimensionsInput {
        kind: kind.into(),
        half_extents: [1.0, 2.0, 3.0],
        scale: [-2.0, 3.0, -4.0],
        prism_sides: 6,
        policy: ScaledDimensionPolicy {
            dimensions: policy(),
            minimum_size: 1e-6,
            minimum_scale: 1e-12,
        },
    }
}

#[test]
fn snapped_scalar_batches_use_ties_even_before_each_independent_limit() {
    let request = PointEdit::ShiftSnapped {
        delta: 0.0,
        step: 0.5,
        values: [0.25, 0.75, 1.25, 1.75]
            .into_iter()
            .enumerate()
            .map(|(id, value)| ScalarValue {
                id,
                value,
                maximum: (id == 3).then_some(1.6),
            })
            .collect(),
    };
    let PointEditReply::Scalars(values) = point_edits::apply(request).unwrap() else {
        panic!("scalar reply");
    };
    assert_eq!(values, vec![(0, 0.0), (1, 1.0), (2, 1.0), (3, 1.6)]);
    assert!(point_edits::apply(PointEdit::ShiftSnapped {
        delta: 1.0,
        step: -0.5,
        values: vec![]
    })
    .is_err());
    assert!(point_edits::apply(PointEdit::ShiftSnapped {
        delta: f64::NAN,
        step: 0.5,
        values: vec![]
    })
    .is_err());
}

#[test]
fn scaled_dimensions_preserve_sign_anisotropy_and_pattern_pitch() {
    let sphere = scaled_input("SPHERE");
    assert_eq!(read_scaled(&sphere, ScaledMeasure::Radius).unwrap(), 2.0);
    let writes = write_scaled(&sphere, ScaledMeasure::Radius, 4.0).unwrap();
    assert_eq!(writes.scales, vec![(0, -4.0), (1, 6.0), (2, -8.0)]);
    assert!(writes.half_extents.is_none());
    assert_eq!(
        read_scaled(&sphere, ScaledMeasure::Axis { axis: 0 }).unwrap(),
        4.0
    );
    assert_eq!(read_scaled(&sphere, ScaledMeasure::Height).unwrap(), 8.0);
    assert_eq!(
        write_scaled(&sphere, ScaledMeasure::Height, 12.0)
            .unwrap()
            .scales,
        vec![(2, -6.0)]
    );
    let mut capsule = scaled_input("CAPSULE");
    capsule.half_extents[2] = 0.25;
    assert_eq!(read_scaled(&capsule, ScaledMeasure::Height).unwrap(), 8.0);
    let mut pattern = scaled_input("GYROID");
    let writes = write_scaled(&pattern, ScaledMeasure::Axis { axis: 0 }, 8.0).unwrap();
    assert_eq!(writes.half_extents, Some([2.0, 2.0, 3.0]));
    assert!(writes.scales.is_empty());
    pattern.scale[0] = -0.0;
    let writes = write_scaled(&pattern, ScaledMeasure::Axis { axis: 0 }, 8.0).unwrap();
    assert!(writes.half_extents.is_none() && writes.scales.is_empty());
    let writes = write_scaled(&pattern, ScaledMeasure::Radius, 8.0).unwrap();
    assert!(writes.half_extents.is_none() && writes.scales.is_empty());
}

#[test]
fn prism_edits_preserve_inradius_and_explicit_degenerate_policy() {
    let dimensions = Dimensions {
        half_extents: [2.0, 3.0, 4.0],
        center: [0.3, -0.4, 0.8],
    };
    assert_eq!(
        prism_sides(6, 6, dimensions, 60.0, policy()).unwrap(),
        dimensions
    );
    let hexagon = prism_sides(3, 6, dimensions, 60.0, policy()).unwrap();
    close(hexagon.half_extents[0], 4.0 / 3.0f64.sqrt());
    assert_eq!(hexagon.center, [0.0, 0.0, 0.8]);
    let triangle = prism_sides(6, 3, hexagon, 60.0, policy()).unwrap();
    close(triangle.half_extents[0], 2.0);
    close(triangle.half_extents[1], 4.0 / 3.0f64.sqrt());
    close(triangle_angle(triangle.half_extents).unwrap(), 60.0);
    close(
        triangle_half_width(1e-5, 60.0, Some(1.0), policy()).unwrap(),
        2.0 / 3.0f64.sqrt(),
    );
    assert_eq!(
        triangle_half_width(1e-5, 60.0, None, policy()).unwrap(),
        0.001
    );
    assert!(prism_sides(2, 6, dimensions, 60.0, policy()).is_err());
    assert!(triangle_half_width(1.0, 180.0, None, policy()).is_err());
}

#[test]
fn scaled_dimension_policy_is_explicit_and_invalid_batches_return_no_writes() {
    let mut input = scaled_input("BOX");
    input.half_extents = [1e-7; 3];
    assert_eq!(
        read_scaled(&input, ScaledMeasure::Axis { axis: 0 }).unwrap(),
        0.004
    );
    input.policy = ScaledDimensionPolicy::default();
    assert_eq!(
        read_scaled(&input, ScaledMeasure::Axis { axis: 0 }).unwrap(),
        4e-7
    );
    assert!(read_scaled(&input, ScaledMeasure::Axis { axis: 3 }).is_err());
    assert!(write_scaled(&input, ScaledMeasure::Height, f64::NAN).is_err());
    input.scale[1] = f64::INFINITY;
    assert!(write_scaled(&input, ScaledMeasure::Axis { axis: 0 }, 2.0).is_err());
    input.scale[1] = 1.0;
    input.policy.minimum_scale = -1.0;
    assert!(read_scaled(&input, ScaledMeasure::Height).is_err());
}

#[test]
fn intrinsic_parameter_edits_keep_other_axes_and_explicit_rectangle_floor() {
    use eas3l_kernel::modeling::sources::{query, SourceQuery};
    let half = [0.5, 0.75, 0.25];
    assert_eq!(
        read_intrinsic("SECTION", half, ScaledMeasure::Radius, policy()).unwrap(),
        0.5
    );
    assert_eq!(
        read_intrinsic("PRISM", half, ScaledMeasure::Axis { axis: 2 }, policy()).unwrap(),
        0.5
    );
    assert_eq!(
        write_intrinsic("SECTION", half, ScaledMeasure::Radius, 0.2, policy()).unwrap(),
        [0.2, 0.2, 0.25]
    );
    assert_eq!(
        write_intrinsic(
            "PRISM",
            half,
            ScaledMeasure::Axis { axis: 2 },
            0.75,
            policy()
        )
        .unwrap(),
        [0.5, 0.75, 0.375]
    );
    let request = |minimum_radius| SourceQuery::RectangleSet {
        radius: 1e-5,
        aspect: 1.0,
        side: "width".into(),
        value: 1e-9,
        minimum_radius,
    };
    let portable = query(request(0.0)).unwrap();
    let viewport = query(request(0.001)).unwrap();
    assert!(portable[0].as_f64().unwrap() < 0.001);
    assert_eq!(viewport[0].as_f64().unwrap(), 0.001);
    assert_eq!(portable[1], viewport[1]);
    assert!(query(request(-1.0)).is_err());
}
#[test]
fn box_resize_anchors_opposite_boundary_even_after_clamp() {
    for axis in 0..3 {
        for side in [-1, 1] {
            for motion in [-100.0, -0.75, 1.5] {
                let original = boundary("BOX", axis, side);
                let resized = resize(&ResizeInput {
                    boundary: original.clone(),
                    motion,
                    symmetric: false,
                    minimum: None,
                })
                .unwrap();
                let fixed = original.center[axis] - f64::from(side) * original.half_extents[axis];
                close(
                    resized.center[axis] - f64::from(side) * resized.half_extents[axis],
                    fixed,
                );
                assert!(resized.half_extents[axis] >= policy().min_half);
                for other in 0..3 {
                    if other != axis {
                        assert_eq!(resized.center[other], original.center[other]);
                        assert_eq!(resized.half_extents[other], original.half_extents[other]);
                    }
                }
            }
        }
    }
}
#[test]
fn radius_resize_anchors_asymmetric_polygon_support() {
    let mut input = boundary("PRISM", 0, 1);
    input.half_extents = [2.0, 2.0, 4.0];
    input.profile = regular_profile(5).unwrap();
    input.direction = Some([0.6, 0.8, 0.0]);
    let dot = |p: [f64; 3]| 0.6 * p[0] + 0.8 * p[1];
    let low = input
        .profile
        .iter()
        .map(|p| 0.6 * p[0] + 0.8 * p[1])
        .fold(f64::INFINITY, f64::min);
    let high = input
        .profile
        .iter()
        .map(|p| 0.6 * p[0] + 0.8 * p[1])
        .fold(f64::NEG_INFINITY, f64::max);
    for symmetric in [false, true] {
        let result = resize(&ResizeInput {
            boundary: input.clone(),
            motion: 1.3,
            symmetric,
            minimum: None,
        })
        .unwrap();
        let initial = dot(input.center) + if symmetric { 0.5 * (low + high) } else { low } * 2.0;
        let final_value = dot(result.center)
            + if symmetric { 0.5 * (low + high) } else { low } * result.half_extents[0];
        close(initial, final_value);
        let change = (high - low) * (result.half_extents[0] - 2.0);
        close(change, if symmetric { 2.6 } else { 1.3 });
    }
}
#[test]
fn caller_policy_and_text_datum_are_explicit() {
    let mut input = boundary("TEXT", 2, 1);
    input.center[2] = 0.0005;
    input.half_extents[2] = 0.001;
    let result = resize(&ResizeInput {
        boundary: input,
        motion: -100.0,
        symmetric: true,
        minimum: None,
    })
    .unwrap();
    assert_eq!(result.half_extents[2], result.center[2]);
    assert_eq!(result.center[2], 0.001);
    let mut tiny = boundary("BOX", 0, 1);
    tiny.half_extents = [1e-7; 3];
    tiny.policy = DimensionPolicy::default();
    assert_eq!(
        extent("BOX", tiny.half_extents, 0, tiny.policy).unwrap(),
        1e-7
    );
    assert_eq!(
        minimum_extent("SCREW", 0, 0.02, policy()).unwrap(),
        0.020001
    );
}
#[test]
fn mesh_resize_preserves_opposite_surface_in_source_coordinates() {
    let input = MeshDimensionsInput {
        source_center: [2.0, -3.0, 0.5],
        source_half: [0.4, 2.0, 0.8],
        scales: [3.0, 0.5, 2.0],
        offset: [-8.0, 2.0, 7.0],
    };
    for axis in 0..3 {
        for side in [-1, 1] {
            let value = resize_mesh(&input, axis, side, -100.0, false, policy()).unwrap();
            let source_fixed =
                input.source_center[axis] - f64::from(side) * input.source_half[axis];
            close(
                source_fixed * input.scales[axis] + input.offset[axis],
                source_fixed * value.mesh_input_scale[axis] + value.mesh_input_offset[axis],
            );
        }
    }
    let flat = MeshDimensionsInput {
        source_half: [0.0, 2.0, 0.0],
        ..input
    };
    assert!(flat.dimensions().is_ok());
    assert!(resize_mesh(&flat, 1, 1, 1.0, true, policy()).is_err());
}
#[test]
fn native_bend_spine_maps_back_to_its_rest_axis() {
    for axis in 0..3 {
        for strength in [-0.8, 0.0, 0.6] {
            for limits in [None, Some([-0.2, 0.9]), Some([1.8, 2.1])] {
                for rest in [-2.0, -0.3, 0.0, 1.7] {
                    let bend = Bend { strength, limits };
                    let spine = bend.spine_point(rest).unwrap();
                    let mut point = [0.0; 3];
                    point[axis] = spine[0];
                    point[(axis + 1) % 3] = spine[1];
                    let mapped = bend.warp(point, axis).unwrap();
                    close(mapped[axis], rest);
                    close(mapped[(axis + 1) % 3], 0.0);
                    close(mapped.iter().map(|v| v * v).sum::<f64>(), rest * rest);
                }
            }
        }
    }
}
#[test]
fn bend_tip_inverse_and_limit_projection_use_same_field() {
    for limits in [None, Some([-0.8, 0.9])] {
        for rest in [-2.0, 1.0] {
            for angle in [-0.7, 0.1, 0.8] {
                let base = Bend {
                    strength: 0.0,
                    limits,
                };
                let strength = base.strength_for_tip(angle, rest).unwrap().unwrap();
                let bend = Bend { strength, limits };
                close(bend.tip_angle(rest).unwrap(), angle);
                let tip = bend.spine_point(rest).unwrap();
                let limit = bend.limit_point(tip[0], rest.abs()).unwrap();
                close(tip[0], limit[0]);
                close(tip[1], limit[1]);
            }
        }
    }
    assert_eq!(Bend::default().max_strength(0.0, 0.0).unwrap(), None);
    assert!(Bend {
        strength: 1.0,
        limits: Some([1.0, -1.0])
    }
    .reach(0.0)
    .is_err());
    assert!(Bend::default().spine_axial(1.0, 0).is_err());
    let frame = bend::Frame {
        origin: [1.0, 2.0, 3.0],
        axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };
    let changed = bend::shifted_frame(frame, 2, std::f64::consts::FRAC_PI_2, 4.0).unwrap();
    assert_eq!(changed.origin, [1.0, 2.0, 7.0]);
    close(changed.axes[0][1], 1.0);
}

fn graph() -> Shape {
    Shape::new(ShapeDescription {
        version: 1,
        output_id: "join".into(),
        nodes: vec![
            Node {
                id: "a".into(),
                op: Operation::Primitive {
                    primitive: PrimitiveSpec::from_half_extents(AnalyticKind::Box, [1.0; 3]),
                },
            },
            Node {
                id: "b".into(),
                op: Operation::Primitive {
                    primitive: PrimitiveSpec {
                        matrix: {
                            let mut m = identity_matrix();
                            m[12] = 4.0;
                            m
                        },
                        ..PrimitiveSpec::from_half_extents(AnalyticKind::Box, [1.0; 3])
                    },
                },
            },
            Node {
                id: "shell".into(),
                op: Operation::Modifier {
                    child: "a".into(),
                    modifier: ModifierSpec::Solidify { thickness: 0.2 },
                },
            },
            Node {
                id: "join".into(),
                op: Operation::Boolean {
                    left: "shell".into(),
                    right: "b".into(),
                    operation: BooleanKind::Union,
                    blend: 0.0,
                    profile: 0.0,
                    smooth: 0.0,
                },
            },
        ],
    })
    .unwrap()
}
fn at(shape: &Shape, point: [f64; 3]) -> f64 {
    shape
        .compile(Default::default(), Default::default())
        .unwrap()
        .evaluator
        .evaluate_exact(&[point])[0]
}
#[test]
fn graph_edit_is_atomic_and_transfer_wraps_the_complete_target() {
    let old = graph();
    let snapshot = old.description().clone();
    let new = commands::apply(
        &old,
        &[Command::Transfer {
            id: "shell".into(),
            destination: Attachment::Output,
        }],
    )
    .unwrap();
    assert!(at(&old, [4.0, 0.0, 0.0]) < 0.0);
    assert!(at(&new, [4.0, 0.0, 0.0]) > 0.0);
    assert_eq!(old.description(), &snapshot);
    assert_eq!(new.description().output_id, "shell");
    // Removing a referenced primitive must fail without publishing earlier edits.
    let failed = commands::apply(
        &old,
        &[
            Command::SetOutput { id: "b".into() },
            Command::Remove { id: "a".into() },
        ],
    );
    assert!(failed.is_err());
    assert_eq!(old.description(), &snapshot);
}
#[test]
fn reordered_operations_preserve_ids_and_change_composition_order() {
    let mut description = graph().description().clone();
    description.nodes.truncate(1);
    let mut matrix = identity_matrix();
    matrix[12] = 3.0;
    description.nodes.push(Node {
        id: "move".into(),
        op: Operation::Transform {
            child: "a".into(),
            matrix,
        },
    });
    description.nodes.push(Node {
        id: "mirror".into(),
        op: Operation::Modifier {
            child: "move".into(),
            modifier: ModifierSpec::Mirror {
                axes: [true, false, false],
                flipped: [false; 3],
                blend: 0.0,
                frame: identity_matrix(),
            },
        },
    });
    description.output_id = "mirror".into();
    let original = Shape::new(description).unwrap();
    let reordered = commands::apply(
        &original,
        &[Command::ReorderStack {
            outer_id: "mirror".into(),
            order: vec!["move".into(), "mirror".into()],
        }],
    )
    .unwrap();
    assert!(at(&original, [-3.0, 0.0, 0.0]) < 0.0);
    assert!(at(&reordered, [-3.0, 0.0, 0.0]) > 0.0);
    assert!(at(&reordered, [3.0, 0.0, 0.0]) < 0.0);
    let ids = |shape: &Shape| {
        shape
            .description()
            .nodes
            .iter()
            .map(|node| node.id.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(ids(&original), ids(&reordered));
    assert!(commands::apply(
        &original,
        &[Command::ReorderStack {
            outer_id: "mirror".into(),
            order: vec!["mirror".into(), "mirror".into()]
        }]
    )
    .is_err());
}

#[test]
fn source_graph_edits_retain_the_immutable_asset_table() {
    use eas3l_kernel::modeling::sources::*;
    use std::sync::Arc;
    let grid = Arc::new(
        GridAsset::new(
            42,
            [2; 3],
            [-2.0; 3],
            2.0,
            Arc::from(vec![-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]),
            SourceBounds {
                center: [0.0; 3],
                half_extents: [0.5; 3],
            },
        )
        .unwrap(),
    );
    let assets = SourceAssets::new([("grid".into(), grid.clone())]).unwrap();
    let shape = Shape::new_with_assets(
        ShapeDescription {
            version: 1,
            output_id: "source".into(),
            nodes: vec![Node {
                id: "source".into(),
                op: Operation::Source {
                    source: SourceSpec::new(SourceInput::Mesh {
                        asset_id: "grid".into(),
                        scale: [1.0; 3],
                        offset: [0.0; 3],
                    }),
                },
            }],
        },
        &assets,
    )
    .unwrap();
    let changed = commands::apply(
        &shape,
        &[Command::Rename {
            id: "source".into(),
            new_id: "renamed".into(),
        }],
    )
    .unwrap();
    assert!(Arc::ptr_eq(
        changed.source_assets().grid("grid").unwrap(),
        &grid
    ));
    assert_eq!(at(&changed, [0.25, 0.0, 0.0]), at(&shape, [0.25, 0.0, 0.0]));
    assert_eq!(shape.description().output_id, "source");
}
