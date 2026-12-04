//! Text bounds use captured Blender Bfont data and the original NumPy f32
//! extrema/property-store oracle. These are source-construction tests; they do
//! not replace the lead's Blender/native renderer qualification.
use super::*;
use crate::modeling::{Node, Operation, Shape, ShapeDescription};
use crate::{CpuCompileOptions, CpuInputs};
use std::sync::Arc;

/// What source resolution runs on a Text's contours.
fn from_plane(
    input: &[TextContour],
    depth: f64,
    policy: TextBoundsPolicy,
) -> Result<text::TextBounds> {
    let contours = text::contours(input, policy.storage_f32)?;
    text::bounds_from_contours(&contours, depth, policy)
}

// Copied unchanged from eas3l-compile/tests/text_faces.rs: Blender 5.3
// Bfont "X", extracted via to_curve, including stored-f32 VECTOR handles.
const BFONT_X: [Segment2; 12] = [
    [
        [0.3330000340938568, 0.38200002908706665],
        [0.29366669058799744, 0.38200002908706665],
        [0.25433334708213806, 0.38200002908706665],
        [0.2150000035762787, 0.38200002908706665],
    ],
    [
        [0.2150000035762787, 0.38200002908706665],
        [0.14399999380111694, 0.2953333556652069],
        [0.07300000637769699, 0.20866668224334717],
        [0.0020000040531158447, 0.12200000882148743],
    ],
    [
        [0.0020000040531158447, 0.12200000882148743],
        [-0.06933332979679108, 0.20866668224334717],
        [-0.140666663646698, 0.2953333556652069],
        [-0.21199999749660492, 0.38200002908706665],
    ],
    [
        [-0.21199999749660492, 0.38200002908706665],
        [-0.2516666650772095, 0.38200002908706665],
        [-0.29133331775665283, 0.38200002908706665],
        [-0.3310000002384186, 0.38200002908706665],
    ],
    [
        [-0.3310000002384186, 0.38200002908706665],
        [-0.23999999463558197, 0.2723333537578583],
        [-0.14900000393390656, 0.1626666784286499],
        [-0.057999998331069946, 0.05300000309944153],
    ],
    [
        [-0.057999998331069946, 0.05300000309944153],
        [-0.15600000321865082, -0.06466667354106903],
        [-0.2540000081062317, -0.1823333352804184],
        [-0.35199999809265137, -0.30000001192092896],
    ],
    [
        [-0.35199999809265137, -0.30000001192092896],
        [-0.312333345413208, -0.30000001192092896],
        [-0.27266666293144226, -0.30000001192092896],
        [-0.2329999953508377, -0.30000001192092896],
    ],
    [
        [-0.2329999953508377, -0.30000001192092896],
        [-0.15466666221618652, -0.20600000023841858],
        [-0.07633332908153534, -0.11200001090765],
        [0.0020000040531158447, -0.018000006675720215],
    ],
    [
        [0.0020000040531158447, -0.018000006675720215],
        [0.0793333351612091, -0.11200001090765],
        [0.15666666626930237, -0.20600000023841858],
        [0.23399999737739563, -0.30000001192092896],
    ],
    [
        [0.23399999737739563, -0.30000001192092896],
        [0.273333340883255, -0.30000001192092896],
        [0.3126666843891144, -0.30000001192092896],
        [0.35200002789497375, -0.30000001192092896],
    ],
    [
        [0.35200002789497375, -0.30000001192092896],
        [0.2550000250339508, -0.1823333352804184],
        [0.15800002217292786, -0.06466667354106903],
        [0.06100001931190491, 0.05300000309944153],
    ],
    [
        [0.06100001931190491, 0.05300000309944153],
        [0.15166670083999634, 0.1626666784286499],
        [0.24233335256576538, 0.2723333537578583],
        [0.3330000340938568, 0.38200002908706665],
    ],
];

fn glyph(scale: f64, shift: Vec2) -> TextContour {
    TextContour {
        segments: BFONT_X
            .iter()
            .map(|segment| segment.map(|p| [p[0] * scale + shift[0], p[1] * scale + shift[1]]))
            .collect(),
        is_cyclic: true,
    }
}
fn policy() -> TextBoundsPolicy {
    TextBoundsPolicy {
        storage_f32: true,
        absolute_padding: 0.02,
        relative_padding: 0.01,
        minimum_depth: 0.001,
        minimum_half_extent: 0.001,
    }
}
fn words(values: Vec3) -> [u32; 3] {
    values.map(|value| (value as f32).to_bits())
}
fn plane(contours: Vec<TextContour>, depth: f64) -> SourceSpec {
    SourceSpec::new(SourceInput::TextFromPlane {
        contours,
        depth,
        bounds_policy: policy(),
    })
}
fn shape(source: SourceSpec) -> Shape {
    Shape::new(ShapeDescription {
        version: 1,
        output_id: "text".into(),
        nodes: vec![Node {
            id: "text".into(),
            op: Operation::Source { source },
        }],
    })
    .unwrap()
}

#[test]
fn stored_glyph_bounds_match_original_extrema_padding_and_rna_stores() {
    // Oracle: c8 curve_sdf.text_contours_bbox + bounds._compute_text_bbox
    // under NumPy 2.3.4. Expected words are final stored-f32 properties.
    for (contours, depth, center_words, half_words, legacy_words) in [
        (
            vec![glyph(1.0, [0.0; 2])],
            0.4,
            [847249408, 1026027424, 1045220557],
            [1052669641, 1052300543, 1045220557],
            [1053340730, 1052971632, 1046562734],
        ),
        (
            vec![glyph(1.0, [0.0; 2])],
            0.0,
            [847249408, 1026027424, 973279855],
            [1052669641, 1052300543, 981668463],
            [1053340730, 1052971632, 1017907249],
        ),
        (
            vec![glyph(25.0, [12.375, -8.125])],
            3.0,
            [1095106561, 3236115250, 1069547520],
            [1091614848, 1091326489, 1069547520],
            [1091635820, 1091347461, 1069715292],
        ),
        (
            vec![glyph(1.0, [0.0; 2]), glyph(1.0, [1.25, -0.25])],
            0.4,
            [1059061760, 3182168112, 1045220557],
            [1065330548, 1056550174, 1045220557],
            [1065509654, 1057092935, 1046562734],
        ),
    ] {
        let query = from_plane(&contours, depth, policy()).unwrap();
        let bounds = query.bounds.unwrap();
        assert_eq!(words(bounds.center), center_words);
        assert_eq!(words(bounds.half_extents), half_words);
        let source = resolve_source(&plane(contours, depth)).unwrap();
        assert_eq!(source.bounds, Some(bounds));
        assert_eq!(words(source.primitive.bbox_center), center_words);
        assert_eq!(source.primitive.half_extents.map(f32::to_bits), half_words);
        assert_eq!(words(source.legacy_half_extents()), legacy_words);
        assert!(source
            .checked_curve()
            .unwrap()
            .validate_context(&source.primitive, source.spline.as_ref().unwrap())
            .is_ok());
    }
}

#[test]
fn stored_curved_extrema_are_computed_in_f32_not_just_narrowed_afterwards() {
    let contours = vec![TextContour {
        segments: vec![
            [[-1.35, 0.12], [0.27, 2.53], [1.21, -0.81], [2.83, 0.36]],
            [[2.83, 0.36], [2.19, -1.49], [-1.23, -0.97], [-1.35, 0.12]],
        ],
        is_cyclic: true,
    }];
    let result = from_plane(&contours, 0.4, policy()).unwrap();
    let bounds = result.bounds.unwrap();
    assert_eq!(words(bounds.center), [1060991139, 1033628136, 1045220557]);
    assert_eq!(
        words(bounds.half_extents),
        [1074311588, 1065134242, 1045220557]
    );
    let segments = contours[0]
        .segments
        .iter()
        .map(|segment| segment.map(Vec::from))
        .collect();
    let query = query(SourceQuery::CurveBounds {
        segments,
        storage_f32: true,
    })
    .unwrap();
    assert_eq!(query, serde_json::to_value(result.raw_bounds).unwrap());
    let only_narrowed = contours[0]
        .segments
        .iter()
        .map(|segment| segment.map(|p| [f64::from(p[0] as f32), f64::from(p[1] as f32), 0.0]))
        .collect::<Vec<_>>();
    let wrong = math::curve_bounds(&only_narrowed).unwrap();
    assert_ne!(
        (wrong.1[1] as f32).to_bits(),
        (result.raw_bounds.unwrap().1[1] as f32).to_bits()
    );
}

#[test]
fn intrinsic_text_uses_packed_support_and_preserves_tiny_authored_half_depth() {
    let spec = SourceSpec::new(SourceInput::Text {
        contours: vec![glyph(1.0, [0.0; 2])],
        half_depth: 1e-7,
    });
    let source = resolve_source(&spec).unwrap();
    let bounds = source.bounds.unwrap();
    assert_eq!(bounds.half_extents[2], f64::from(1e-7f32));
    assert_eq!(
        source.primitive.half_extents[2].to_bits(),
        1e-7f32.to_bits()
    );
    let mut cursor = 0;
    while cursor < source.rows.len() {
        let [n, x, y, radius] = source.rows[cursor];
        assert!(f64::from(x).abs() + f64::from(radius) <= bounds.half_extents[0]);
        assert!(f64::from(y).abs() + f64::from(radius) <= bounds.half_extents[1]);
        cursor += 1 + 3 * n as usize;
    }
    let compiled = shape(spec)
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
    let values = compiled.evaluator.evaluate_exact(&[
        [0.0, 0.041, 0.0],
        [0.0, 0.041, 4e-7],
        [2.0 * bounds.half_extents[0], 0.041, 0.0],
    ]);
    assert!(values[0] < 0.0, "glyph stem is material");
    assert!(values[1] > 0.0, "authored cap has no editor depth floor");
    assert!(values[2] > 0.0, "outside the admitted support is void");
}

#[test]
fn multiple_glyph_contours_reach_the_same_compiled_field() {
    let spec = plane(vec![glyph(1.0, [0.0; 2]), glyph(1.0, [1.25, -0.25])], 0.4);
    let source = resolve_source(&spec).unwrap();
    assert_eq!(source.spline.as_ref().unwrap().contours.len(), 2);
    let mut cursor = 0;
    let mut contour_count = 0;
    while cursor < source.rows.len() {
        contour_count += 1;
        cursor += 1 + 3 * source.rows[cursor][0] as usize;
    }
    assert_eq!(contour_count, 2, "no glyph contour was dropped");
    let compiled = shape(spec)
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
    let values = compiled.evaluator.evaluate_exact(&[
        [0.0, 0.041, 0.2],
        [1.25, -0.209, 0.2],
        [0.625, -0.084, 0.2],
    ]);
    assert!(values[0] < 0.0 && values[1] < 0.0);
    assert!(values[2] > 0.0, "the gap is not filled");
}

#[test]
fn empty_text_retains_authoring_metadata_without_creating_physical_support() {
    let spec = plane(vec![], 0.0);
    let source = resolve_source(&spec).unwrap();
    assert!(source.bounds.is_none() && source.rows.is_empty());
    let authoring = SourceBounds {
        center: [3.0, -4.0, 5.0],
        half_extents: [6.0, 7.0, 8.0],
    };
    let derived = source.with_authoring_bounds(Some(authoring)).unwrap();
    assert_eq!(
        derived.packet()["authoring_bounds"],
        serde_json::to_value(authoring).unwrap()
    );
    assert_eq!(derived.primitive_packet(), source.primitive_packet());
    assert_eq!(derived.spline_packet(), source.spline_packet());
    assert!(derived.bounds.is_none() && derived.rows.is_empty());
    assert!(Arc::ptr_eq(&source.rows, &derived.rows));
    assert!(Arc::ptr_eq(
        &source.checked_curve().unwrap(),
        &derived.checked_curve().unwrap()
    ));
    let legacy = derived.legacy_packet().unwrap();
    assert_eq!(legacy["bbox_center"], serde_json::json!(authoring.center));
    assert!(legacy["bbox_min"][0].as_f64().unwrap() < -3.0);
    assert!(legacy["bbox_max"][0].as_f64().unwrap() > 9.0);
    let untouched = derived.with_authoring_bounds(None).unwrap();
    assert_eq!(
        untouched.legacy_packet().unwrap(),
        source.legacy_packet().unwrap()
    );
    let compiled = shape(spec)
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
    assert!(compiled.evaluator.evaluate_exact(&[[3.0, -4.0, 5.0]])[0] > 0.0);

    let real = resolve_source(&plane(vec![glyph(1.0, [0.0; 2])], 0.4)).unwrap();
    let hinted = real.with_authoring_bounds(Some(authoring)).unwrap();
    assert_eq!(real.bounds, hinted.bounds);
    assert_eq!(
        real.legacy_packet().unwrap(),
        hinted.legacy_packet().unwrap()
    );
    assert!(Arc::ptr_eq(&real.rows, &hinted.rows));
}

#[test]
fn text_bounds_policy_refuses_invalid_or_unrepresentable_input() {
    let contours = vec![glyph(1.0, [0.0; 2])];
    for policy in [
        TextBoundsPolicy {
            absolute_padding: -0.1,
            ..policy()
        },
        TextBoundsPolicy {
            relative_padding: f64::NAN,
            ..policy()
        },
        TextBoundsPolicy {
            minimum_depth: -0.1,
            ..policy()
        },
        TextBoundsPolicy {
            minimum_half_extent: -0.1,
            ..policy()
        },
    ] {
        assert!(from_plane(&contours, 0.1, policy).is_err());
    }
    assert!(from_plane(&contours, -0.1, TextBoundsPolicy::default()).is_err());
    assert_eq!(
        from_plane(&contours, -0.1, policy())
            .unwrap()
            .effective_depth,
        0.001
    );
    assert!(from_plane(&contours, 1e100, policy()).is_err());
    assert!(from_plane(&[glyph(1e100, [0.0; 2])], 0.1, policy()).is_err());
    let empty = resolve_source(&plane(vec![], 0.0)).unwrap();
    assert!(empty
        .with_authoring_bounds(Some(SourceBounds {
            center: [f64::INFINITY, 0.0, 0.0],
            half_extents: [1.0; 3],
        }))
        .is_err());
}

#[test]
fn insufficient_plane_padding_refuses_before_any_fitted_source_is_published() {
    let contours = vec![TextContour {
        segments: vec![
            [[-1.35, 0.12], [0.27, 2.53], [1.21, -0.81], [2.83, 0.36]],
            [[2.83, 0.36], [2.19, -1.49], [-1.23, -0.97], [-1.35, 0.12]],
        ],
        is_cyclic: true,
    }];
    let unsafe_spec = SourceSpec::new(SourceInput::TextFromPlane {
        contours: contours.clone(),
        depth: 0.4,
        bounds_policy: TextBoundsPolicy::default(),
    });
    assert_eq!(
        resolve_source(&unsafe_spec).unwrap_err().code,
        "INSUFFICIENT_TEXT_BOUNDS"
    );
    assert_eq!(
        Shape::new(ShapeDescription {
            version: 1,
            output_id: "text".into(),
            nodes: vec![Node {
                id: "text".into(),
                op: Operation::Source {
                    source: unsafe_spec
                },
            }],
        })
        .unwrap_err()
        .code,
        "INSUFFICIENT_TEXT_BOUNDS"
    );
    let intrinsic = resolve_source(&SourceSpec::new(SourceInput::Text {
        contours,
        half_depth: 0.2,
    }))
    .unwrap();
    assert!(intrinsic.bounds.is_some() && !intrinsic.rows.is_empty());
    // The ordinary captured glyph policy remains accepted, with its exact
    // stored bounds already asserted above; it is not expanded to a circle.
    assert!(resolve_source(&plane(vec![glyph(1.0, [0.0; 2])], 0.4)).is_ok());
}
