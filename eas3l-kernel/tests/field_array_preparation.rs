//! Independent descriptor contracts. These tests do not claim that FieldArray
//! is admitted by the compiler/VM or activate a Blender/SDK caller.
use eas3l_kernel::modeling::identity_matrix;
use eas3l_kernel::modeling::preparation::*;
use eas3l_schema::modifiers::{MOD_ARRAY, MOD_FIELD_ARRAY};
use serde_json::json;

fn input(kind: &str, count: i32, axis: &str) -> ScopeInput {
    ScopeInput {
        world: identity_matrix(),
        pivot: None,
        half_extents: [1.0; 3],
        bbox_center: None,
        spec: ScopeSpec::FieldArray {
            array_type: kind.into(),
            count,
            axis: axis.into(),
            use_relative: false,
            relative_offset: [1.0, 0.0, 0.0],
            offset: [2.0, -3.0, 5.0],
            radius: 4.0,
            smooth: 0.0,
        },
    }
}

fn prepared(input: &ScopeInput) -> PreparedScope {
    prepare_scope(input, None, PreparationPolicy::default())
        .unwrap()
        .expect("a positive FieldArray count always retains its descriptor")
}

fn reject(input: &ScopeInput, code: &str) {
    assert_eq!(
        prepare_scope(input, None, PreparationPolicy::default())
            .unwrap_err()
            .code,
        code
    );
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn proper(entry: &LegacyScope) {
    let axes = [entry.axis_x, entry.axis_y, entry.axis_z];
    for i in 0..3 {
        assert!((dot(axes[i], axes[i]) - 1.0).abs() < 8.0 * f64::EPSILON);
        for j in 0..i {
            assert!(dot(axes[i], axes[j]).abs() < 8.0 * f64::EPSILON);
        }
    }
    assert_eq!(entry.axis_z, cross(entry.axis_x, entry.axis_y));
    assert!((dot(axes[0], cross(axes[1], axes[2])) - 1.0).abs() < 8.0 * f64::EPSILON);
}

#[test]
fn line_keeps_count_one_and_routes_the_new_kind_through_array_transport() {
    for count in [1, 2, 50, i32::MAX] {
        let scope = prepared(&input("LINE", count, "Z"));
        assert_eq!(scope.modifier_type, MOD_FIELD_ARRAY as i32);
        assert_eq!(scope.target_idx, 0);
        assert!(scope.fence.is_empty());
        let entry = scope.entry.as_ref().unwrap();
        assert_eq!(entry.flags, count);
        assert_eq!(entry.flip_flags, 0);
        assert_eq!(entry.axis_x, [2.0, -3.0, 5.0]);
        assert_eq!(entry.axis_y, [0.0; 3]);
        assert_eq!(entry.axis_z, [0.0; 3]);
        assert_eq!(entry.blend_radius, Some(0.0));
        // Existing conversion shortcuts must not mistake this for a legacy
        // fold merely because it uses the same packed descriptor lanes.
        let packet = serde_json::to_value(entry).unwrap();
        assert!(packet.get("is_array").is_none());
        assert!(packet.get("is_circle_array").is_none());
        let modifier = scope.to_modifier(7);
        assert_eq!(modifier.array_entry.as_ref(), Some(entry));
        assert!(modifier.deform_entry.is_none());
        let raw = modifier.to_raw().unwrap();
        assert_eq!(raw.modifier_type, 14);
        assert_eq!(raw.source_idx, 7);
        assert_eq!(raw.slot_entry.unwrap().flags, count);
    }
}

#[test]
fn circle_counts_one_and_two_retain_radial_copy_zero_and_all_axis_choices() {
    let bases = [
        ("X", [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]),
        ("Y", [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ("Z", [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    ];
    for (axis, normal, zero, side) in bases {
        for count in [1, 2] {
            let scope = prepared(&input("CIRCLE", count, axis));
            let entry = scope.entry.unwrap();
            assert_eq!(entry.flags, count);
            assert_eq!(entry.flip_flags, 1);
            assert_eq!(entry.blend_radius, Some(4.0));
            assert_eq!(entry.axis_x, normal);
            assert_eq!(entry.axis_y, zero);
            assert_eq!(entry.axis_z, side);
            proper(&entry);
        }
    }
}

#[test]
fn zero_radius_circle_is_distinct_from_line_and_zero_spacing_line_is_valid() {
    let mut source = input("CIRCLE", 1, "Z");
    if let ScopeSpec::FieldArray { radius, .. } = &mut source.spec {
        *radius = 0.0;
    }
    let entry = prepared(&source).entry.unwrap();
    assert_eq!(entry.flip_flags, 1);
    assert_eq!(entry.flags, 1);
    assert_eq!(entry.blend_radius, Some(0.0));
    proper(&entry);
    source = input("LINE", 1, "Z");
    if let ScopeSpec::FieldArray { offset, .. } = &mut source.spec {
        *offset = [0.0; 3];
    }
    let entry = prepared(&source).entry.unwrap();
    assert_eq!(entry.flip_flags, 0);
    assert_eq!(entry.axis_x, [0.0; 3]);
}

#[test]
fn shear_is_projected_out_and_signed_owner_columns_form_a_proper_rotation() {
    let mut source = input("CIRCLE", 2, "Z");
    source.world = [
        4.0, 0.0, 7.0, 0.0, -3.0, 5.0, 8.0, 0.0, 0.0, 0.0, 2.0, 0.0, 9.0, -6.0, 3.0, 1.0,
    ];
    let entry = prepared(&source).entry.unwrap();
    assert_eq!(entry.origin, [9.0, -6.0, 3.0]);
    assert_eq!(entry.axis_x, [0.0, 0.0, 1.0]);
    assert_eq!(entry.axis_y, [1.0, 0.0, 0.0]);
    assert_eq!(entry.axis_z, [0.0, 1.0, 0.0]);
    proper(&entry);

    source.world = identity_matrix();
    source.world[0] = -2.0; // Reflected owner, proper copy frame.
    source.world[5] = 3.0;
    source.world[10] = 4.0;
    let entry = prepared(&source).entry.unwrap();
    assert_eq!(entry.axis_x, [0.0, 0.0, 1.0]);
    assert_eq!(entry.axis_y, [-1.0, 0.0, 0.0]);
    assert_eq!(entry.axis_z, [0.0, -1.0, 0.0]);
    proper(&entry);

    source.world[10] = -4.0;
    let entry = prepared(&source).entry.unwrap();
    assert_eq!(entry.axis_x, [0.0, 0.0, -1.0]);
    assert_eq!(entry.axis_y, [-1.0, 0.0, 0.0]);
    assert_eq!(entry.axis_z, [0.0, 1.0, 0.0]);
    proper(&entry);
}

#[test]
fn noncardinal_shear_preserves_the_selected_axis_and_projected_zero_direction() {
    let mut source = input("CIRCLE", 2, "Z");
    source.world = [
        3.0, 4.0, 9.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let entry = prepared(&source).entry.unwrap();
    // Closed-form projection of (3,4,9) off (1,2,3) is (2,-10,6)/7.
    let normal = [1.0, 2.0, 3.0].map(|v| v / 14.0f64.sqrt());
    let zero = [1.0, -5.0, 3.0].map(|v| v / 35.0f64.sqrt());
    let side = [3.0, 0.0, -1.0].map(|v| v / 10.0f64.sqrt());
    for (actual, expected) in [
        (entry.axis_x, normal),
        (entry.axis_y, zero),
        (entry.axis_z, side),
    ] {
        for i in 0..3 {
            assert!((actual[i] - expected[i]).abs() < 8.0 * f64::EPSILON);
        }
    }
    proper(&entry);
}

#[test]
fn pivot_controls_circle_frame_but_relative_line_spacing_uses_owner_dimensions() {
    let mut source = input("CIRCLE", 1, "Z");
    source.world = [
        2.0, 1.0, 0.0, 0.0, 3.0, -4.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 1.0, 2.0, 3.0, 1.0,
    ];
    source.pivot = Some([
        2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 5.0, 0.0, 0.0, 10.0, 20.0, 30.0, 1.0,
    ]);
    let entry = prepared(&source).entry.unwrap();
    assert_eq!(entry.origin, [10.0, 20.0, 30.0]);
    assert_eq!(entry.axis_x, [0.0, 1.0, 0.0]);
    assert_eq!(entry.axis_y, [1.0, 0.0, 0.0]);
    assert_eq!(entry.axis_z, [0.0, 0.0, -1.0]);
    proper(&entry);

    source.half_extents = [1.0, 2.0, 3.0];
    source.spec = ScopeSpec::FieldArray {
        array_type: "LINE".into(),
        count: 2,
        axis: "Y".into(),
        use_relative: true,
        relative_offset: [0.5, -0.25, 0.0],
        offset: [999.0; 3],
        radius: 0.0,
        smooth: 0.0,
    };
    let entry = prepared(&source).entry.unwrap();
    assert_eq!(entry.origin, [10.0, 20.0, 30.0]);
    // owner * [2*1*.5, 2*2*(-.25), 0] = column0 - column1.
    assert_eq!(entry.axis_x, [-1.0, 5.0, 0.0]);
}

#[test]
fn no_model_unit_floor_is_added_to_spacing_or_circle_frame_normalization() {
    let mut source = input("LINE", 16, "Z");
    if let ScopeSpec::FieldArray { offset, .. } = &mut source.spec {
        *offset = [0.00005, -0.00005, 0.0];
    }
    source.world[12] = 100.0;
    let entry = prepared(&source).entry.unwrap();
    assert_eq!(entry.axis_x, [0.00005, -0.00005, 0.0]);
    assert_eq!(entry.origin, [100.0, 0.0, 0.0]);
    assert_eq!(
        entry.to_slot().unwrap().axis_x[0].to_bits(),
        0.00005f32.to_bits()
    );
    for scale in [1e-200, 1e200] {
        let mut circle = input("CIRCLE", 1, "Z");
        circle.world[0] = scale;
        circle.world[5] = scale;
        circle.world[10] = scale;
        let entry = prepared(&circle).entry.unwrap();
        assert_eq!(entry.axis_x, [0.0, 0.0, 1.0]);
        assert_eq!(entry.axis_y, [1.0, 0.0, 0.0]);
        proper(&entry);
    }
}

#[test]
fn strict_modes_counts_dimensions_and_widths_refuse_without_clamping() {
    for source in [
        input("line", 1, "Z"),
        input("GRID", 1, "Z"),
        input("LINE", 1, "z"),
        input("LINE", 0, "Z"),
        input("LINE", -1, "Z"),
    ] {
        reject(&source, "PREPARATION_INPUT");
    }
    for field in ["radius", "smooth", "half"] {
        let mut source = input("CIRCLE", 1, "Z");
        match (&mut source.spec, field) {
            (ScopeSpec::FieldArray { radius, .. }, "radius") => *radius = -1.0,
            (ScopeSpec::FieldArray { smooth, .. }, "smooth") => *smooth = -1.0,
            (_, "half") => source.half_extents[1] = -1.0,
            _ => unreachable!(),
        }
        reject(&source, "PREPARATION_INPUT");
    }
    for field in ["world", "offset", "half", "radius", "smooth"] {
        let mut source = input("LINE", 2, "Z");
        match (&mut source.spec, field) {
            (_, "world") => source.world[0] = f64::NAN,
            (_, "half") => source.half_extents[0] = f64::INFINITY,
            (ScopeSpec::FieldArray { offset, .. }, "offset") => offset[1] = f64::NEG_INFINITY,
            (ScopeSpec::FieldArray { radius, .. }, "radius") => *radius = f64::NAN,
            (ScopeSpec::FieldArray { smooth, .. }, "smooth") => *smooth = f64::INFINITY,
            _ => unreachable!(),
        }
        reject(&source, "PREPARATION_INPUT");
    }
}

#[test]
fn collapsed_circle_frames_and_nonaffine_or_unrepresentable_slots_are_refused() {
    for count in [1, 2] {
        let mut source = input("CIRCLE", count, "Z");
        source.world[10] = 0.0;
        reject(&source, "PREPARATION_INPUT");
        source.world = [
            1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 4.0, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        reject(&source, "PREPARATION_INPUT");
    }
    for lane in [3, 7, 11, 15] {
        let mut source = input("LINE", 1, "Z");
        source.world[lane] = 0.5;
        reject(&source, "PREPARATION_INPUT");
        source.world = identity_matrix();
        let mut pivot = identity_matrix();
        pivot[lane] = 0.5;
        source.pivot = Some(pivot);
        reject(&source, "PREPARATION_INPUT");
    }
    let mut source = input("LINE", 2, "Z");
    source.world[12] = f64::MAX;
    reject(&source, "PREPARATION_RANGE");
    source.world = identity_matrix();
    if let ScopeSpec::FieldArray { smooth, .. } = &mut source.spec {
        *smooth = f64::MAX;
    }
    reject(&source, "PREPARATION_RANGE");
}

#[test]
fn inherited_smoothing_is_shared_but_no_caller_floor_is_invented() {
    let mut source = input("LINE", 2, "Z");
    if let ScopeSpec::FieldArray { smooth, .. } = &mut source.spec {
        *smooth = 0.00001;
    }
    let policy = PreparationPolicy {
        smooth_blend_floor: 1.0,
        ..PreparationPolicy::default()
    };
    let authored = prepare_scope(&source, None, policy).unwrap().unwrap();
    assert_eq!(authored.blend, 0.00001);
    let inherited = prepare_scope(
        &source,
        Some(SmoothContext {
            blend: 0.3,
            profile: 1.0,
            chamfer: 0.1,
            override_all: false,
        }),
        policy,
    )
    .unwrap()
    .unwrap();
    assert_eq!(inherited.blend, 0.3);
    assert_eq!(inherited.blend_profile, 0.0);
    assert_eq!(inherited.blend_smooth, 0.0);
}

#[test]
fn new_request_parses_strictly_and_does_not_change_legacy_array_count_one() {
    for (field, value) in [
        ("count", json!(true)),
        ("count", json!(1.5)),
        ("count", json!(2147483648u64)),
        ("radius", json!(false)),
        ("smooth", json!("0.1")),
        ("unexpected", json!(0)),
    ] {
        let mut request = json!({"op":"SCOPE","input":{"spec":{"kind":"FIELD_ARRAY"}}});
        request["input"]["spec"][field] = value;
        assert!(
            serde_json::from_value::<PreparationRequest>(request).is_err(),
            "{field}"
        );
    }
    let request = serde_json::from_value::<PreparationRequest>(json!({
        "op":"SCOPE", "input":{"spec":{"kind":"FIELD_ARRAY","array_type":"CIRCLE","count":1,"radius":0}}
    })).unwrap();
    let packet = serde_json::to_value(prepare(request).unwrap()).unwrap();
    assert_eq!(packet["modifier_type"], 14);
    assert_eq!(packet["entry"]["flags"], 1);
    assert_eq!(packet["entry"]["flip_flags"], 1);

    for count in [1, 2] {
        let mut source = input("CIRCLE", count, "X");
        source.spec = ScopeSpec::Array {
            array_type: "CIRCLE".into(),
            count,
            axis: "X".into(),
            use_relative: false,
            relative_offset: [1.0, 0.0, 0.0],
            offset: [0.0; 3],
            radius: 4.0,
            smooth: 0.0,
        };
        let legacy = prepare_scope(&source, None, PreparationPolicy::default()).unwrap();
        if count == 1 {
            assert!(legacy.is_none());
        } else {
            let legacy = legacy.unwrap();
            assert_eq!(legacy.modifier_type, MOD_ARRAY as i32);
            let entry = legacy.entry.unwrap();
            assert_eq!(entry.axis_z, [0.0, 1.0, 0.0]); // Existing reflected X ordering stays exact.
            assert_eq!(entry.is_array, Some(true));
            assert_eq!(entry.is_circle_array, Some(true));
        }
    }
}
