use super::*;
use std::sync::Arc;

fn as_op(spec: &PlanarLeafSpec) -> Op2 {
    match spec {
        PlanarLeafSpec::Circle { center, radius } => Op2::Circle {
            center: *center,
            radius: *radius,
        },
        PlanarLeafSpec::Box {
            center,
            half_extents,
        } => Op2::Box {
            center: *center,
            half_extents: *half_extents,
        },
        PlanarLeafSpec::HalfPlane { origin, normal } => Op2::HalfPlane {
            origin: *origin,
            normal: *normal,
        },
        PlanarLeafSpec::Boundary(region) => Op2::Boundary(region.clone()),
    }
}

fn single_leaf_program(spec: &PlanarLeafSpec) -> Result2<Program2> {
    Program2::new(
        vec![Instruction2 {
            id: "leaf".into(),
            source_ids: vec![],
            op: as_op(spec),
        }],
        0,
    )
}

fn circle_loop(center: Vec2, radius: f64, clockwise: bool, source: &str) -> BoundaryLoop {
    let points = [
        [center[0] + radius, center[1]],
        [center[0], center[1] + radius],
        [center[0] - radius, center[1]],
        [center[0], center[1] - radius],
    ];
    let loop_ = BoundaryLoop::new(
        (0..4)
            .map(|i| {
                BoundarySpan::new(
                    Some(format!("{source}-{i}")),
                    "analytic arc".into(),
                    Span2::Arc(Arc2::new(points[i], points[(i + 1) % 4], center, false).unwrap()),
                    i as f64 / 4.0,
                    (i + 1) as f64 / 4.0,
                )
                .unwrap()
            })
            .collect(),
    )
    .unwrap();
    if clockwise {
        loop_.reversed()
    } else {
        loop_
    }
}

#[test]
fn checked_analytic_leaves_match_closed_forms_and_existing_program_bits() {
    for (spec, point, expected) in [
        (
            PlanarLeafSpec::Circle {
                center: [1.0, -2.0],
                radius: 2.0,
            },
            [4.0, 2.0],
            3.0_f64,
        ),
        (
            PlanarLeafSpec::Circle {
                center: [1.0, -2.0],
                radius: 2.0,
            },
            [1.0, -2.0],
            -2.0,
        ),
        (
            PlanarLeafSpec::Box {
                center: [1.0, -2.0],
                half_extents: [2.0, 1.0],
            },
            [6.0, 3.0],
            5.0,
        ),
        (
            PlanarLeafSpec::Box {
                center: [1.0, -2.0],
                half_extents: [2.0, 1.0],
            },
            [1.0, -2.0],
            -1.0,
        ),
        (
            PlanarLeafSpec::HalfPlane {
                origin: [1.0, -2.0],
                normal: [0.6, 0.8],
            },
            [4.0, 2.0],
            5.0,
        ),
    ] {
        let leaf = PlanarLeaf::new(spec.clone()).unwrap();
        let actual = leaf.evaluate(point).unwrap();
        assert_eq!(actual.to_bits(), expected.to_bits());
        assert_eq!(
            actual.to_bits(),
            single_leaf_program(&spec)
                .unwrap()
                .evaluate(point)
                .unwrap()
                .to_bits()
        );
        assert!(!leaf.is_known_empty());
    }
}

#[test]
fn exact_arc_boundaries_keep_holes_islands_and_nonzero_winding() {
    let region = Arc::new(
        BoundaryRegion::new(
            vec![
                circle_loop([0.0; 2], 3.0, false, "outer"),
                circle_loop([0.0; 2], 1.0, true, "hole"),
                circle_loop([7.0, 0.0], 0.5, false, "island"),
            ],
            "region-operation".into(),
        )
        .unwrap(),
    );
    let leaf = PlanarLeaf::new(PlanarLeafSpec::Boundary(region.clone())).unwrap();
    let program = single_leaf_program(leaf.spec()).unwrap();
    for (point, expected) in [
        ([0.0; 2], 1.0),
        ([2.0, 0.0], -1.0),
        ([3.5, 0.0], 0.5),
        ([7.0, 0.0], -0.5),
    ] {
        let value = leaf.evaluate(point).unwrap();
        assert_eq!(value, expected);
        assert_eq!(value.to_bits(), program.evaluate(point).unwrap().to_bits());
    }
    let PlanarLeafSpec::Boundary(retained) = leaf.spec() else {
        panic!("boundary expected")
    };
    assert!(Arc::ptr_eq(retained, &region));
    assert_eq!(retained.contributors(), region.contributors());
    assert_eq!(retained.loops[1].spans[0].parameter_start, 1.0);
    assert_eq!(retained.loops[1].spans[0].parameter_end, 0.75);

    // Two same-oriented nested loops give winding two, rather than an even/odd
    // hole. This remains the complete BoundaryRegion field contract.
    let nested = BoundaryRegion::new(
        vec![
            circle_loop([0.0; 2], 3.0, false, "outer"),
            circle_loop([0.0; 2], 1.0, false, "inner"),
        ],
        "nested".into(),
    )
    .unwrap();
    let leaf = PlanarLeaf::new(PlanarLeafSpec::Boundary(Arc::new(nested))).unwrap();
    assert_eq!(leaf.evaluate([0.0; 2]).unwrap(), -1.0);
}

#[test]
fn implicit_join_distances_survive_without_replacing_source_spans() {
    let gap = 5e-10;
    let segments = [
        ([0.0, 0.0], [4.0, 0.0]),
        ([4.0, gap], [4.0, 2.0]),
        ([4.0, 2.0], [0.0, 2.0]),
        ([0.0, 2.0], [0.0, 0.0]),
    ];
    let spans = segments
        .into_iter()
        .enumerate()
        .map(|(i, (start, end))| {
            BoundarySpan::new(
                Some(format!("edge-{i}")),
                "edge".into(),
                Span2::Line(Segment2::new(start, end).unwrap()),
                2.0,
                3.0,
            )
            .unwrap()
        })
        .collect();
    let region = Arc::new(
        BoundaryRegion::new(vec![BoundaryLoop::new(spans).unwrap()], "joined".into()).unwrap(),
    );
    let leaf = PlanarLeaf::new(PlanarLeafSpec::Boundary(region.clone())).unwrap();
    assert_eq!(
        leaf.evaluate([4.0, gap / 2.0]).unwrap().to_bits(),
        (-0.0f64).to_bits()
    );
    assert_eq!(leaf.evaluate([2.0, 1.0]).unwrap(), -1.0);
    assert_eq!(region.area(), 8.0);
    assert_eq!(region.loops[0].spans.len(), 4);
    assert_eq!(
        region.contributors(),
        ["edge-0", "edge-1", "edge-2", "edge-3"]
    );
}

#[test]
fn leaf_validation_matches_program_and_distinguishes_empty_from_overflow() {
    for spec in [
        PlanarLeafSpec::Circle {
            center: [0.0; 2],
            radius: 0.0,
        },
        PlanarLeafSpec::Box {
            center: [0.0; 2],
            half_extents: [1.0, -1.0],
        },
        PlanarLeafSpec::HalfPlane {
            origin: [0.0; 2],
            normal: [0.0; 2],
        },
        PlanarLeafSpec::Circle {
            center: [f64::NAN, 0.0],
            radius: 1.0,
        },
        PlanarLeafSpec::Boundary(Arc::new(BoundaryRegion {
            loops: vec![],
            operation_id: "".into(),
        })),
    ] {
        assert_eq!(
            PlanarLeaf::new(spec.clone()).unwrap_err(),
            single_leaf_program(&spec).unwrap_err()
        );
    }
    let empty = PlanarLeaf::new(PlanarLeafSpec::Boundary(Arc::new(
        BoundaryRegion::new(vec![], "empty".into()).unwrap(),
    )))
    .unwrap();
    assert!(empty.is_known_empty());
    assert_eq!(empty.evaluate([0.0; 2]).unwrap(), f64::INFINITY);
    assert_eq!(
        empty.evaluate([f64::INFINITY, 0.0]).unwrap_err().code,
        "NONFINITE_NUMBER"
    );

    let large = PlanarLeaf::new(PlanarLeafSpec::Circle {
        center: [-f64::MAX, 0.0],
        radius: 1.0,
    })
    .unwrap();
    assert!(!large.is_known_empty());
    assert_eq!(
        large.evaluate([f64::MAX, 0.0]).unwrap_err().code,
        "NONFINITE_RESULT"
    );
}

#[test]
fn immutable_payload_shares_semantic_f64_leaves_and_has_checked_lookup() {
    let center = [f64::from_bits(1.0f64.to_bits() + 1), -f64::from_bits(1)];
    let leaf = PlanarLeaf::new(PlanarLeafSpec::Circle {
        center,
        radius: 1e-300,
    })
    .unwrap();
    let extrusion = ExtrusionParameters::new(4.0, -3.0, 0.5).unwrap();
    let payload = ProfilePayload::new(vec![leaf], extrusion).unwrap();
    let clone = payload.clone();
    assert!(std::ptr::eq(
        payload.leaves().as_ptr(),
        clone.leaves().as_ptr()
    ));
    assert!(payload.leaf(1).is_none());
    let PlanarLeafSpec::Circle {
        center: retained,
        radius,
    } = payload.leaf(0).unwrap().spec()
    else {
        panic!("circle expected")
    };
    assert_eq!(retained.map(f64::to_bits), center.map(f64::to_bits));
    assert_eq!(radius.to_bits(), 1e-300f64.to_bits());
    assert_eq!(extrusion.depth(), 4.0);
    assert_eq!(extrusion.offset(), -3.0);
    assert_eq!(extrusion.cap_rounding(), 0.5);
    assert_eq!(
        payload.extrusion().unwrap().evaluate(3.0, 5.0),
        extrusion_distance(3.0, 5.0, 4.0, -3.0, 0.5)
    );
    assert!(ProfilePayload::new(vec![], extrusion)
        .unwrap()
        .leaves()
        .is_empty());
    let too_many =
        vec![payload.leaf(0).unwrap().clone(); eas3l_schema::limits::MAX_INSTRUCTIONS + 1];
    assert_eq!(
        ProfilePayload::new(too_many, extrusion).unwrap_err().code,
        "CAPACITY"
    );
}

#[test]
fn planar_smooth_combine_retains_zero_and_every_positive_width_policy() {
    for width in [1e-8, 1e-20, 1e-300] {
        assert_eq!(
            combine(Boolean2::SmoothUnion, 0.0, 0.0, width),
            -width / 4.0
        );
        assert_eq!(
            combine(Boolean2::SmoothIntersection, 0.0, 0.0, width),
            width / 4.0
        );
        assert_eq!(
            combine(Boolean2::SmoothDifference, 0.0, 0.0, width),
            width / 4.0
        );
    }
    for (hard, smooth) in [
        (Boolean2::Union, Boolean2::SmoothUnion),
        (Boolean2::Intersection, Boolean2::SmoothIntersection),
        (Boolean2::Difference, Boolean2::SmoothDifference),
    ] {
        assert_eq!(
            combine(hard, 2.0, -3.0, 0.0).to_bits(),
            combine(smooth, 2.0, -3.0, 0.0).to_bits()
        );
    }
}
