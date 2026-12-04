use eas3l_kernel::modeling::{point_edits::*, seeding::*, sources::GeneratedStorage};
fn policy() -> SeedPolicy {
    SeedPolicy {
        dimensions: eas3l_kernel::modeling::dimensions::DimensionPolicy {
            min_half: 0.001,
            screw_min_half: 0.000001,
        },
        collapsed_span: 1e-9,
        cage_floor: 0.1,
        triangle_angles: [5.0, 175.0],
    }
}
#[test]
fn box_maps_preserve_interval_endpoints_and_collapsed_source_size() {
    let [scale, offset] = axis_map([-2.0, 3.0], [4.0, 14.0], policy()).unwrap();
    assert_eq!(-2.0 * scale + offset, 4.0);
    assert_eq!(3.0 * scale + offset, 14.0);
    assert_eq!(
        axis_map([1.0, 1.0], [4.0, 8.0], policy()).unwrap(),
        [1.0, 5.0]
    );
}
#[test]
fn standalone_seeds_do_not_inherit_blender_minimum_size() {
    let result = prepare(SeedRequest::RectPoints {
        center: [0.0; 3],
        half: [1e-7, 2e-7, 0.0],
        policy: Default::default(),
    })
    .unwrap();
    match result {
        SeedReply::Outline(points) => assert_eq!(
            points,
            vec![[-1e-7, -2e-7], [1e-7, -2e-7], [1e-7, 2e-7], [-1e-7, 2e-7]]
        ),
        _ => panic!("wrong recipe result"),
    }
    let result = prepare(SeedRequest::StraightPath {
        center: [1.0, 2.0, 3.0],
        half: [0.4, 0.3, 2.0],
        round_ends: true,
        policy: policy(),
    })
    .unwrap();
    match result {
        SeedReply::Path(path) => {
            assert_eq!(path.radius, 0.3);
            assert_eq!(path.start[2] - path.radius, 1.0);
            assert_eq!(path.end[2] + path.radius, 5.0);
        }
        _ => panic!("wrong recipe result"),
    }
}
#[test]
fn drawn_cutter_extends_both_sides_of_the_requested_surface() {
    let result = prepare(SeedRequest::BoxBody {
        corner: [2.0, -4.0],
        symmetry: [false; 2],
        height: 2.0,
        offset: 0.1,
        is_add: false,
        symmetric: false,
        extension: 0.2,
        policy: policy(),
    })
    .unwrap();
    match result {
        SeedReply::Dimensions(value) => {
            assert_eq!(&value.half_extents[..2], &[1.0, 2.0]);
            assert_eq!(&value.center[..2], &[1.0, -2.0]);
            assert!((value.center[2] - value.half_extents[2] + 0.1).abs() < 1e-14);
            assert!((value.center[2] + value.half_extents[2] - 2.2).abs() < 1e-14);
        }
        _ => panic!("wrong recipe result"),
    }
    let round = prepare(SeedRequest::CapExtension {
        rounding: 3.0,
        height: 2.0,
    })
    .unwrap();
    match round {
        SeedReply::Number(value) => assert_eq!(value, 2.0),
        _ => panic!("wrong recipe result"),
    }
}
#[test]
fn cage_seed_uses_owner_local_coordinates_and_refuses_invalid_indices() {
    let request = SeedRequest::LatticeRest {
        center: [4.0, 5.0, 6.0],
        size: [2.0, 4.0, 6.0],
        resolution: [3; 3],
        indices: vec![[0; 3], [1; 3], [2; 3]],
    };
    match prepare(request).unwrap() {
        SeedReply::Points(points) => {
            assert_eq!(points, vec![[3.0; 3], [4.0, 5.0, 6.0], [5.0, 7.0, 9.0]])
        }
        _ => panic!("wrong recipe result"),
    }
    assert!(prepare(SeedRequest::LatticeRest {
        center: [0.0; 3],
        size: [1.0; 3],
        resolution: [3; 3],
        indices: vec![[3, 0, 0]]
    })
    .is_err());
}
#[test]
fn relative_scalar_edits_keep_ids_and_respect_limits_atomically() {
    let values = vec![
        ScalarValue {
            id: 7,
            value: 1.0,
            maximum: None,
        },
        ScalarValue {
            id: 3,
            value: 0.0,
            maximum: Some(0.25),
        },
    ];
    match apply(PointEdit::Shift {
        grabbed: 0.25,
        now: 0.75,
        values: values.clone(),
    })
    .unwrap()
    {
        PointEditReply::Scalars(values) => assert_eq!(values, vec![(7, 1.5), (3, 0.25)]),
        _ => panic!("wrong edit result"),
    }
    match apply(PointEdit::Scale {
        grabbed: 0.0,
        now: 0.2,
        values,
        ratio_epsilon: 1e-6,
    })
    .unwrap()
    {
        PointEditReply::Scalars(values) => assert_eq!(values, vec![(7, 1.2), (3, 0.2)]),
        _ => panic!("wrong edit result"),
    }
    let duplicate = vec![
        ScalarValue {
            id: 1,
            value: 1.0,
            maximum: None
        };
        2
    ];
    assert_eq!(
        apply(PointEdit::Shift {
            grabbed: 0.0,
            now: 0.1,
            values: duplicate
        })
        .unwrap_err()
        .code,
        "DUPLICATE_ID"
    );
}
#[test]
fn point_batches_preserve_plane_axis_and_storage_contracts() {
    let point = PointMotion {
        id: 8,
        position: [0.2, 0.0, 1.0],
        motion: [-0.5, 3.0, 0.75],
        allowed: [true, false, true],
        nonnegative: [true, false, false],
    };
    match apply(PointEdit::Move {
        points: vec![point],
        storage: GeneratedStorage::F64,
        share: 1.0,
    })
    .unwrap()
    {
        PointEditReply::Points(values) => assert_eq!(values, vec![(8, [0.0, 0.0, 1.75])]),
        _ => panic!("wrong edit result"),
    }
    let point = PointMotion {
        id: 3,
        position: [1.00000001; 3],
        motion: [0.0; 3],
        allowed: [true; 3],
        nonnegative: [false; 3],
    };
    for (storage, expected) in [
        (GeneratedStorage::F64, 1.00000001),
        (GeneratedStorage::BlenderF32, 1.0),
    ] {
        match apply(PointEdit::Move {
            points: vec![point.clone()],
            storage,
            share: 1.0,
        })
        .unwrap()
        {
            PointEditReply::Points(values) => assert_eq!(values[0].1, [expected; 3]),
            _ => panic!("wrong edit result"),
        }
    }
    assert!(apply(PointEdit::Move {
        points: vec![PointMotion {
            position: [f64::MAX; 3],
            ..point
        }],
        storage: GeneratedStorage::BlenderF32,
        share: 1.0
    })
    .is_err());
}
