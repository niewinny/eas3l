//! Independent closed forms for production Ngon source queries.
use super::*;
use serde_json::json;

const SQUARE: [Vec2; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

#[test]
fn regular_polygon_counts_and_radii_are_resolved_natively() {
    for sides in [-9, 0, 1, 2, 3] {
        let answer = query(SourceQuery::RegularPolygon { sides, radius: 2.0 }).unwrap();
        assert_eq!(answer.as_array().unwrap().len(), 3);
        let p: Vec<Vec2> = serde_json::from_value(answer).unwrap();
        assert!(ngon::signed_area(&p).unwrap() > 0.0);
        for [x, y] in p {
            assert!((x.hypot(y) - 2.0).abs() < 1e-14);
        }
    }
    let hex = ngon::regular_polygon(6, 2.0).unwrap();
    assert!((hex[0][0] - 3.0f64.sqrt()).abs() < 1e-14);
    assert!((hex[0][1] + 1.0).abs() < 1e-14);
    assert!((hex[1][0] - hex[0][0]).abs() < 1e-14);
    assert_eq!(
        ngon::regular_polygon_signed(-3, -1.0).unwrap(),
        vec![[0.0; 2]; 3]
    );
    assert_eq!(
        ngon::regular_polygon_signed(i64::MAX, 1.0)
            .unwrap_err()
            .code,
        "CAPACITY"
    );
}

#[test]
fn exterior_normals_and_signed_area_keep_convex_reflex_and_winding_contracts() {
    assert_eq!(ngon::signed_area(&SQUARE).unwrap(), 1.0);
    let mut reversed = SQUARE;
    reversed.reverse();
    assert_eq!(ngon::signed_area(&reversed).unwrap(), -1.0);
    let want = std::f64::consts::FRAC_1_SQRT_2;
    for (points, index) in [(&SQUARE, 2), (&reversed, 1)] {
        let n = ngon::outward_normal(points, index, None).unwrap();
        assert!((n[0] - want).abs() < 1e-14 && (n[1] - want).abs() < 1e-14);
    }
    let flag = [
        [-0.6, -0.4],
        [0.6, -0.4],
        [0.6, 0.4],
        [0.0, 0.0],
        [-0.6, 0.4],
    ];
    assert_eq!(ngon::outward_normal(&flag, 3, None).unwrap(), [0.0, 1.0]);
    let straight = [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.0, 1.0]];
    assert_eq!(
        ngon::outward_normal(&straight, 1, None).unwrap(),
        [0.0, -1.0]
    );
}

#[test]
fn radius_limits_follow_closed_form_angles_and_degenerate_edges() {
    assert!((ngon::max_rounding(&SQUARE, 0).unwrap() - 0.5).abs() < 1e-14);
    let triangle = [[0.0, 0.0], [2.0, 0.0], [1.0, 3.0f64.sqrt()]];
    assert!((ngon::max_rounding(&triangle, 0).unwrap() - 1.0 / 3.0f64.sqrt()).abs() < 1e-14);
    let straight = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [2.0, 2.0]];
    assert!(ngon::max_rounding(&straight, 1).unwrap() > 1e6);
    let dead = [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
    assert_eq!(ngon::max_rounding(&dead, 0).unwrap(), 0.0);
    assert_eq!(ngon::max_rounding(&dead, 1).unwrap(), 0.0);
}

#[test]
fn batch_corner_limits_are_complete_ordered_and_fail_atomically() {
    let answer = query(SourceQuery::NgonMaxRoundings {
        vertices: SQUARE.to_vec(),
        indices: None,
    })
    .unwrap();
    let limits: Vec<f64> = serde_json::from_value(answer).unwrap();
    assert_eq!(limits.len(), 4);
    assert!(limits.iter().all(|limit| (limit - 0.5).abs() < 1e-14));
    assert!(ngon::max_roundings_at(&[], None).unwrap().is_empty());
    assert_eq!(ngon::max_roundings_at(&[[0.0, 0.0]], None).unwrap(), [0.0]);
    let with_dead_edge = [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
    let limits = ngon::max_roundings_at(&with_dead_edge, None).unwrap();
    assert_eq!(&limits[..2], &[0.0, 0.0]);
    assert!(ngon::max_roundings_at(&[[0.0, 0.0], [1.0, 0.0], [f64::NAN, 0.0]], None).is_err());
    assert_eq!(
        ngon::max_roundings_at(&vec![[0.0; 2]; 65537], None)
            .unwrap_err()
            .code,
        "CAPACITY"
    );
}

#[test]
fn selected_corner_batches_preserve_order_and_skip_unrequested_math() {
    let mut points = vec![[0.0; 2]; 4096];
    for index in [10, 20] {
        points[index - 1] = [0.0, 1.0];
        points[index] = [0.0, 0.0];
        points[index + 1] = [1.0, 0.0];
    }
    // These finite coordinates overflow only unrequested corners' intermediate
    // products. Computing every corner then slicing would incorrectly refuse.
    points[100] = [1e200, 1e200];
    let indices = [20, 10, 20];
    let limits = ngon::max_roundings_at(&points, Some(&indices)).unwrap();
    assert_eq!(limits.len(), indices.len());
    assert!(limits.iter().all(|value| (value - 0.5).abs() < 1e-14));
    let normals = ngon::outward_normals(&points, Some(&indices), Some(1.0)).unwrap();
    let expected = -std::f64::consts::FRAC_1_SQRT_2;
    assert_eq!(normals.len(), indices.len());
    assert!(
        normals
            .iter()
            .all(|normal| (normal[0] - expected).abs() < 1e-14
                && (normal[1] - expected).abs() < 1e-14)
    );
    assert!(ngon::max_roundings_at(&points, None).is_err());
    assert!(ngon::outward_normals(&points, None, Some(1.0)).is_err());
}

#[test]
fn normal_batches_share_orientation_and_match_independent_winding_geometry() {
    let q = std::f64::consts::FRAC_1_SQRT_2;
    let normals = ngon::outward_normals(&SQUARE, Some(&[3, 1, 3]), None).unwrap();
    for (normal, expected) in normals.iter().zip([[-q, q], [q, -q], [-q, q]]) {
        assert!((normal[0] - expected[0]).abs() < 1e-14);
        assert!((normal[1] - expected[1]).abs() < 1e-14);
    }
    let mut reversed = SQUARE;
    reversed.reverse();
    let all = ngon::outward_normals(&reversed, None, None).unwrap();
    for (index, value) in all.iter().enumerate() {
        assert_eq!(
            *value,
            ngon::outward_normal(&reversed, index, None).unwrap()
        );
    }
}

#[test]
fn optional_indices_validate_before_reply_and_empty_selection_has_no_corner_work() {
    let overflow_area = [[1e308, 1e308], [-1e308, 1e308], [0.0, -1e308]];
    assert!(ngon::outward_normals(&overflow_area, Some(&[]), None)
        .unwrap()
        .is_empty());
    assert!(ngon::max_roundings_at(&overflow_area, Some(&[]))
        .unwrap()
        .is_empty());
    assert!(ngon::outward_normals(&[], None, None).unwrap().is_empty());
    assert!(ngon::max_roundings_at(&SQUARE, Some(&[0, 4])).is_err());
    assert!(ngon::outward_normals(&SQUARE, Some(&[0, 4]), None).is_err());
    assert_eq!(
        ngon::max_roundings_at(&overflow_area, Some(&[0, 3]))
            .unwrap_err()
            .code,
        "INVALID_SOURCE"
    );
    assert_eq!(
        ngon::outward_normals(&overflow_area, Some(&[0, 3]), None)
            .unwrap_err()
            .code,
        "INVALID_SOURCE"
    );
    assert!(ngon::outward_normals(&SQUARE, Some(&[]), Some(f64::NAN)).is_err());
    assert!(ngon::max_roundings_at(&[[f64::NAN, 0.0]], Some(&[])).is_err());
    assert!(ngon::outward_normals(&[[f64::NAN, 0.0]], Some(&[]), None).is_err());
    assert_eq!(
        ngon::max_roundings_at(&SQUARE, Some(&vec![0; 65537]))
            .unwrap_err()
            .code,
        "CAPACITY"
    );
    assert_eq!(
        ngon::outward_normals(&SQUARE, Some(&vec![0; 65537]), None)
            .unwrap_err()
            .code,
        "CAPACITY"
    );
    for kind in ["NGON_MAX_ROUNDINGS", "NGON_OUTWARD_NORMALS"] {
        for index in [json!(true), json!(-1), json!(1.5)] {
            assert!(serde_json::from_value::<SourceQuery>(json!({
                "kind":kind,"vertices":SQUARE,"indices":[index]
            }))
            .is_err());
        }
    }
}

#[test]
fn proxy_arcs_chords_saturation_and_cap_separation_match_geometry() {
    let outline = ngon::rounded_outline(
        &SQUARE,
        &[0.0, 0.2, 0.0, 0.0],
        &[],
        std::f64::consts::PI / 12.0,
    )
    .unwrap();
    let arc = outline
        .iter()
        .filter(|point| !SQUARE.contains(point))
        .collect::<Vec<_>>();
    assert!(arc.len() >= 3);
    for point in arc {
        assert!(((point[0] - 0.8).hypot(point[1] - 0.2) - 0.2).abs() < 1e-14);
    }
    let chord =
        ngon::prism_side_outline(&SQUARE, &[0.0, 0.2, 0.0, 0.0], &[0, 1, 0, 0], 0.75).unwrap();
    assert_eq!(chord.len(), 5);
    let has = |point: Vec2| {
        chord
            .iter()
            .any(|p| (p[0] - point[0]).hypot(p[1] - point[1]) < 1e-14)
    };
    assert!(has([0.8, 0.0]) && has([1.0, 0.2]));
    assert_eq!(
        ngon::prism_side_outline(&SQUARE, &[0.0; 4], &[], 0.75).unwrap(),
        SQUARE
    );
    let saturated =
        ngon::rounded_outline(&SQUARE, &[0.0, 10.0, 0.0, 0.0], &[0, 1, 0, 0], 0.1).unwrap();
    assert!(saturated.contains(&[0.5, 0.0]) && saturated.contains(&[1.0, 0.5]));
    let duplicate = [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    assert_eq!(
        ngon::prism_side_outline(&duplicate, &[], &[], 0.75).unwrap(),
        duplicate
    );
}

#[test]
fn ngon_queries_refuse_nonfinite_overflow_and_excess_work() {
    assert_eq!(
        ngon::signed_area(&vec![[0.0; 2]; 65537]).unwrap_err().code,
        "CAPACITY"
    );
    assert!(ngon::outward_normal(&[[f64::NAN, 0.0], [0.0, 0.0]], 0, None).is_err());
    assert!(ngon::max_rounding(&[[0.0, 0.0], [f64::MAX, 0.0], [0.0, f64::MAX]], 0).is_err());
    assert!(ngon::outward_normal(&SQUARE, 4, None).is_err());
    assert!(ngon::rounded_outline(&SQUARE, &[f64::INFINITY], &[], 0.1).is_err());
    assert!(ngon::prism_side_outline(&SQUARE, &[0.0; 4], &[], f64::NAN).is_err());
    for request in [
        json!({"kind":"REGULAR_POLYGON", "sides":true, "radius":1.0}),
        json!({"kind":"REGULAR_POLYGON", "sides":3.5, "radius":1.0}),
        json!({"kind":"REGULAR_POLYGON", "sides":3, "radius":"1"}),
        json!({"kind":"REGULAR_POLYGON", "sides":3, "radius":true}),
    ] {
        assert!(serde_json::from_value::<SourceQuery>(request).is_err());
    }
}
