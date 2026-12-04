//! Independent callback seed rules in caller-selected model units.
use eas3l_kernel::modeling::seeding::*;
use eas3l_kernel::modeling::sources::{SectionKind, SectionSpec};
use serde_json::json;

fn ngon_policy() -> NgonSeedPolicy {
    NgonSeedPolicy {
        minimum_half: 0.001,
        depth_threshold: 1e-6,
        default_depth: 1.0,
    }
}
fn infill_policy() -> InfillSeedPolicy {
    InfillSeedPolicy {
        minimum_cell: 0.0001,
        cell_fraction: 0.5,
        wall_fraction: 0.1,
    }
}

#[test]
fn square_seed_preserves_raw_coordinates_and_explicit_type_floors() {
    assert_eq!(
        square_points([2.0, 3.0]).unwrap(),
        vec![[-2.0, -3.0], [2.0, -3.0], [2.0, 3.0], [-2.0, 3.0]]
    );
    assert_eq!(
        square_points([-2.0, 3.0]).unwrap(),
        vec![[2.0, -3.0], [-2.0, -3.0], [-2.0, 3.0], [2.0, 3.0]]
    );
    let seeded = ngon_defaults([0.0, -2.0, 1e-6], ngon_policy()).unwrap();
    assert_eq!(
        seeded.points,
        vec![
            [-0.001, -0.001],
            [0.001, -0.001],
            [0.001, 0.001],
            [-0.001, 0.001]
        ]
    );
    assert_eq!(seeded.depth, 1.0);
    assert_eq!(
        ngon_defaults([1.0, 1.0, 1e-6f64.next_up()], ngon_policy())
            .unwrap()
            .depth,
        1e-6f64.next_up()
    );
    let no_editor_floor = NgonSeedPolicy {
        minimum_half: 0.0,
        depth_threshold: 0.0,
        default_depth: 0.0,
    };
    let tiny = ngon_defaults([1e-8, 2e-8, 3e-8], no_editor_floor).unwrap();
    assert_eq!(tiny.points[2], [1e-8, 2e-8]);
    assert_eq!(tiny.depth, 3e-8);
}

#[test]
fn periodic_seed_uses_requested_cell_floor_and_preserves_optional_wall_work() {
    let ordinary = infill_defaults([2.0, 0.4, 3.0], true, infill_policy()).unwrap();
    assert_eq!(ordinary.cell_size, [0.2; 3]);
    assert_eq!(ordinary.wall, Some(0.2 * 0.1));
    let floored = infill_defaults([0.0, 2.0, 3.0], true, infill_policy()).unwrap();
    assert_eq!(floored.cell_size, [0.0001; 3]);
    assert_eq!(floored.wall, Some(0.0001 * 0.1));
    let no_editor_floor = InfillSeedPolicy {
        minimum_cell: 0.0,
        cell_fraction: 0.5,
        wall_fraction: 0.1,
    };
    assert_eq!(
        infill_defaults([2e-9; 3], true, no_editor_floor)
            .unwrap()
            .cell_size,
        [1e-9; 3]
    );
    let optional_overflow = InfillSeedPolicy {
        wall_fraction: f64::MAX,
        ..infill_policy()
    };
    assert!(infill_defaults([4.0; 3], false, optional_overflow)
        .unwrap()
        .wall
        .is_none());
    assert!(infill_defaults([4.0; 3], true, optional_overflow).is_err());
}

#[test]
fn capsule_callback_bump_is_twice_the_radius_and_not_a_dimension_measurement() {
    assert_eq!(
        capsule_bump([2.0, 3.0, 2.0]).unwrap(),
        Some([2.0, 3.0, 4.0])
    );
    assert_eq!(
        capsule_bump([2.0, 1.0, 0.25]).unwrap(),
        Some([2.0, 1.0, 2.0])
    );
    assert_eq!(capsule_bump([2.0, 1.0, 1.0f64.next_up()]).unwrap(), None);
    assert_eq!(
        serde_json::to_value(
            prepare(SeedRequest::CapsuleBump {
                half: [2.0, 1.0, 3.0]
            })
            .unwrap()
        )
        .unwrap(),
        json!(null)
    );
    assert!(capsule_bump([f64::MAX; 3]).is_err());
}

#[test]
fn section_seed_translates_every_joint_and_retains_native_corner_metadata() {
    let section = SectionSpec {
        kind: SectionKind::Rectangle,
        aspect: 1.0,
        ..Default::default()
    };
    let result = ngon_from_section(
        &section,
        [2.0, 3.0, 4.0],
        [10.0, -3.0, 7.0],
        0.125,
        1,
        0.05,
        0.001,
    )
    .unwrap();
    assert_eq!(result.points.len(), 4);
    let coordinate = 2.0f64.sqrt();
    for point in &result.points {
        assert!(((point[0] - 10.0).abs() - coordinate).abs() < 1e-13);
        assert!(((point[1] + 3.0).abs() - coordinate).abs() < 1e-13);
    }
    assert_eq!(result.radii, [0.125; 4]);
    assert_eq!(result.profiles, [1; 4]);
    assert_eq!(result.smooths, [0.05; 4]);
    assert_eq!(result.place, [0.0, 0.0, 7.0]);
    assert_eq!(result.depth, Some(4.0));
    let reverse =
        ngon_from_section(&section, [2.0, 3.0, 4.0], [0.0; 3], 0.125, 1, 0.05, 0.001).unwrap();
    assert_eq!(reverse.radii, result.radii);
    assert_eq!(reverse.profiles, result.profiles);
}

#[test]
fn section_seed_preserves_shared_degenerate_profile_policy_and_refuses_excess_work() {
    let empty = SectionSpec {
        kind: SectionKind::Raw,
        line: vec![[0.0; 2]; 2],
        sides: 1,
        mirror: false,
        ..Default::default()
    };
    let result = ngon_from_section(&empty, [1.0; 3], [3.0, 4.0, 5.0], 0.1, 0, 0.0, 0.001).unwrap();
    // The canonical Section builder supplies its established profile fallback.
    // The callback must not reinterpret that shared result as empty geometry.
    assert!(result.points.len() >= 3);
    assert_eq!(result.radii.len(), result.points.len());
    assert_eq!(result.profiles.len(), result.points.len());
    assert_eq!(result.smooths.len(), result.points.len());
    assert_eq!(result.depth, Some(1.0));
    assert_eq!(result.place, [0.0, 0.0, 5.0]);
    let excessive = SectionSpec {
        kind: SectionKind::Raw,
        line: vec![[1.0, 0.0]; 4096],
        sides: 4096,
        ..Default::default()
    };
    assert_eq!(
        ngon_from_section(&excessive, [1.0; 3], [0.0; 3], 0.1, 0, 0.0, 0.001)
            .unwrap_err()
            .code,
        "CAPACITY"
    );
}

#[test]
fn seed_requests_reject_invalid_policy_types_and_nonfinite_geometry() {
    assert!(square_points([f64::NAN, 1.0]).is_err());
    assert!(ngon_defaults(
        [1.0; 3],
        NgonSeedPolicy {
            default_depth: -1.0,
            ..ngon_policy()
        }
    )
    .is_err());
    assert!(infill_defaults(
        [1.0; 3],
        true,
        InfillSeedPolicy {
            minimum_cell: f64::INFINITY,
            ..infill_policy()
        }
    )
    .is_err());
    assert!(ngon_from_section(
        &SectionSpec::default(),
        [1.0; 3],
        [f64::NAN, 0.0, 0.0],
        0.1,
        0,
        0.0,
        0.001
    )
    .is_err());
    for value in [
        json!({"kind":"SQUARE_POINTS","half":[true,1]}),
        json!({"kind":"CAPSULE_BUMP","half":[1,"2",3]}),
        json!({"kind":"NGON_DEFAULTS","half":[1,1,1],"policy":{"minimum_half":0.001,"depth_threshold":1e-6,"default_depth":true}}),
        json!({"kind":"INFILL_DEFAULTS","half":[1,1,1],"include_wall":true,"policy":{"minimum_cell":0.0001,"cell_fraction":0.5,"wall_fraction":0.1,"unknown":2}}),
    ] {
        assert!(serde_json::from_value::<SeedRequest>(value).is_err());
    }
}
