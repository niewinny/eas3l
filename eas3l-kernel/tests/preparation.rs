//! Standalone contracts and failure boundaries, independent of Blender's
//! captured legacy packets in preparation_parity.rs.
use eas3l_kernel::modeling::identity_matrix;
use eas3l_kernel::modeling::preparation::*;

fn scope(spec: ScopeSpec) -> ScopeInput {
    ScopeInput {
        world: identity_matrix(),
        pivot: None,
        half_extents: [1.0; 3],
        bbox_center: None,
        spec,
    }
}

#[test]
fn standalone_smoothing_has_no_chisel_floor_and_preserves_world_units() {
    let standalone = PreparationPolicy::default();
    assert_eq!(smooth_blend(true, 0.0, standalone).unwrap(), 0.0);
    let chisel = PreparationPolicy {
        smooth_blend_floor: 0.0002,
        ..standalone
    };
    assert_eq!(smooth_blend(true, 0.0, chisel).unwrap(), 0.0002);
    assert_eq!(smooth_blend(false, 7.0, chisel).unwrap(), 0.0);
    let context = Some(SmoothContext {
        blend: 0.8,
        profile: 1.0,
        chamfer: 0.2,
        override_all: false,
    });
    let overrides = primitive_smooth(context, "BOX", 0.0, 0.0, [2.0; 3], 4.0, standalone)
        .unwrap()
        .unwrap();
    assert_eq!(overrides.rounding, Some(0.2));
    let join = prepare_join(&JoinSource::default(), context, standalone).unwrap();
    assert_eq!(join.blend, 0.8);
}

#[test]
fn profile_lift_rounding_is_explicit_while_inherited_smooth_still_controls_joins() {
    let policy = PreparationPolicy::default();
    let context = SmoothContext {
        blend: 0.8,
        profile: 1.0,
        chamfer: 0.2,
        override_all: true,
    };
    assert!(
        primitive_smooth(Some(context), "PROFILE", 0.0, 0.0, [2.0; 3], 4.0, policy)
            .unwrap()
            .is_none()
    );
    assert_eq!(
        prepare_join(&JoinSource::default(), Some(context), policy)
            .unwrap()
            .blend,
        0.8
    );
    assert!(primitive_smooth(
        Some(context),
        "PROFILE",
        f64::NAN,
        0.0,
        [2.0; 3],
        4.0,
        policy
    )
    .is_err());
    let invalid_context = Some(SmoothContext {
        blend: f64::INFINITY,
        ..context
    });
    assert!(primitive_smooth(invalid_context, "PROFILE", 0.0, 0.0, [2.0; 3], 4.0, policy).is_err());
}

#[test]
fn last_positive_local_smooth_wins_and_zero_does_not_shield_inheritance() {
    let inherited = SmoothContext {
        blend: 0.3,
        profile: 0.0,
        chamfer: 0.0,
        override_all: false,
    };
    let declaration = |radius| SmoothDeclaration {
        radius,
        profile: 0.0,
        chamfer: 0.0,
        override_all: false,
    };
    let mut resolver = SmoothResolver::default();
    let first = resolver
        .enter(
            "a",
            &[declaration(0.0)],
            Some(inherited),
            PreparationPolicy::default(),
        )
        .unwrap();
    assert!(first.first_visit);
    assert_eq!(first.context, Some(inherited));
    let cached = resolver
        .enter(
            "a",
            &[declaration(10.0)],
            None,
            PreparationPolicy::default(),
        )
        .unwrap();
    assert!(!cached.first_visit);
    assert_eq!(cached.context, first.context);
    let local = resolver
        .enter(
            "b",
            &[declaration(0.5), declaration(0.25), declaration(0.0)],
            Some(inherited),
            PreparationPolicy::default(),
        )
        .unwrap();
    assert_eq!(local.context.unwrap().blend, 0.25);
}

#[test]
fn finite_source_values_cannot_produce_nonfinite_scope_lanes() {
    let mut input = scope(ScopeSpec::Mirror {
        axes: [true, false, false],
        flipped: [false; 3],
        blend_radius: 0.0,
    });
    input.world[0] = f64::MAX;
    assert_eq!(
        prepare_scope(&input, None, PreparationPolicy::default())
            .unwrap_err()
            .code,
        "PREPARATION_RANGE"
    );
    input.world = identity_matrix();
    input.world[12] = f64::MAX;
    assert_eq!(
        prepare_scope(&input, None, PreparationPolicy::default())
            .unwrap_err()
            .code,
        "PREPARATION_RANGE"
    );
    let infill = prepare_infill(
        &identity_matrix(),
        "GYROID",
        "SHEET",
        [0.5; 3],
        [0.0; 3],
        [0.0; 3],
        [f64::MAX, 0.0, 0.0],
    );
    assert_eq!(infill.unwrap_err().code, "PREPARATION_RANGE");
}

#[test]
fn bend_upper_limit_cannot_hide_infinity_in_the_integer_bit_payload() {
    for limits in [[0.0, f64::MAX], [f64::MAX, 0.0]] {
        let bend = scope(ScopeSpec::Deform {
            deform_type: "BEND".into(),
            axis: "Z".into(),
            strength: 0.4,
            direction: 0.0,
            center: 0.0,
            use_limits: true,
            limits: Some(limits),
        });
        assert_eq!(
            prepare_scope(&bend, None, PreparationPolicy::default())
                .unwrap_err()
                .code,
            "PREPARATION_RANGE"
        );
    }
}

#[test]
fn full_scope_payloads_are_refused_instead_of_shortened() {
    let plane = FencePlane {
        location: [0.0; 3],
        normal: [0.0, 0.0, 1.0],
        fold: "UNION".into(),
        blend_radius: 0.0,
        blend_profile: 0.0,
        blend_smooth: 0.0,
    };
    let fence = scope(ScopeSpec::Bisect {
        source: "OBJECT".into(),
        bisect_kind: "POLYLINE".into(),
        location: [0.0; 3],
        normal: [0.0, 0.0, 1.0],
        flip: false,
        planes: vec![plane; MAX_PREPARATION_POINTS + 1],
        join: JoinSource::default(),
    });
    assert_eq!(
        prepare_scope(&fence, None, PreparationPolicy::default())
            .unwrap_err()
            .code,
        "CAPACITY"
    );
    // Every interior right-angle corner expands to entry+exit nodes. The
    // source itself fits; the complete home+node payload does not.
    let points = (0..2050)
        .map(|i| SweepPoint {
            co: [f64::from(i / 2), f64::from(i % 2), 0.0],
            rounding: 0.1,
        })
        .collect();
    let sweep = scope(ScopeSpec::Sweep { points });
    assert_eq!(
        prepare_scope(&sweep, None, PreparationPolicy::default())
            .unwrap_err()
            .code,
        "CAPACITY"
    );
    // A large straight path remains complete rather than losing its tail.
    let points = (0..4000)
        .map(|i| SweepPoint {
            co: [f64::from(i), 0.0, 0.0],
            rounding: 0.0,
        })
        .collect();
    let prepared = prepare_scope(
        &scope(ScopeSpec::Sweep { points }),
        None,
        PreparationPolicy::default(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(prepared.fence.len(), 4000);
    assert_eq!(prepared.fence.last().unwrap().origin, [3999.0, 0.0, 0.0]);
}

#[test]
fn standalone_field_scale_reuses_full_affine_least_stretch() {
    let mut shear = identity_matrix();
    shear[4] = 1.0;
    let expected = ((3.0 - 5.0_f64.sqrt()) / 2.0).sqrt();
    assert!((field_scale(&shear).unwrap() - expected).abs() < 1e-12);
    assert!(!scale_moved(expected, None, &shear).unwrap());
    assert!(scale_moved(expected, Some([2.0; 3]), &shear).unwrap());
    let turn = euler_rotation([0.0, 0.0, std::f64::consts::FRAC_PI_2]).unwrap();
    assert!((turn[0][1] + 1.0).abs() < 1e-15);
    assert!((turn[1][0] - 1.0).abs() < 1e-15);
    assert!(euler_rotation([f64::NAN, 0.0, 0.0]).is_err());
}
