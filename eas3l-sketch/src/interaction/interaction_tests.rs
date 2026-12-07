use super::*;
use crate::document::{source_geometry, SourceGeometry};
use eas3l_model::sketch::Point;
use eas3l_sdf::field2::Arc2;
use std::sync::Arc;
fn document() -> Document {
    let mut d = Document::new("interact");
    d.revision = 4;
    d.points = vec![
        Point {
            id: "a".into(),
            position: [0.0, 0.0],
            role: "authored".into(),
        },
        Point {
            id: "b".into(),
            position: [10.0, 20.0],
            role: "authored".into(),
        },
    ];
    d.entities = vec![Entity::Line {
        id: "line".into(),
        start: "a".into(),
        end: "b".into(),
        construction: false,
        extension: "infinite_support".into(),
    }];
    d
}
#[test]
fn perspective_closest_span_uses_projected_minimum() {
    let d = document();
    let project =
        Projection::new([[10.0, 0.0, 100.0], [0.0, 10.0, 100.0], [0.0, 0.025, 1.0]]).unwrap();
    let a = project.project(d.points[0].position).unwrap();
    let b = project.project(d.points[1].position).unwrap();
    let expected = [a[0] + 0.37 * (b[0] - a[0]), a[1] + 0.37 * (b[1] - a[1])];
    let tangent = [b[0] - a[0], b[1] - a[1]];
    let norm = tangent[0].hypot(tangent[1]);
    let pointer = [
        expected[0] - 3.0 * tangent[1] / norm,
        expected[1] + 3.0 * tangent[0] / norm,
    ];
    let local = project.pointer_local(pointer).unwrap();
    let settings = SnapSettings {
        enabled_kinds: [SnapKind::Segment].into_iter().collect(),
        ..SnapSettings::default()
    };
    let hits = query_snaps(
        &d,
        local,
        &project,
        Some(pointer),
        &settings,
        None,
        &[],
        None,
        None,
    )
    .unwrap();
    assert_eq!(hits.len(), 1);
    let screen = project.project(hits[0].position).unwrap();
    assert!(
        distance(screen, expected) < 1e-6,
        "{screen:?} vs {expected:?}"
    );
    assert!((hits[0].distance_px - 3.0).abs() < 1e-9);
    assert!((hits[0].position[1] - 2.0 * hits[0].position[0]).abs() < 1e-10);
}
#[test]
fn snap_hysteresis_revision_exclusions_and_cycle_are_explicit() {
    let mut d = document();
    let project = Projection::affine([1.0; 2], [0.0; 2]).unwrap();
    let settings = SnapSettings {
        enabled_kinds: [SnapKind::Point].into_iter().collect(),
        ..SnapSettings::default()
    };
    // A point's own reach: acquired within 12 px, kept within 16.
    let hits = query_snaps(
        &d,
        [11.0, 0.0],
        &project,
        None,
        &settings,
        None,
        &[],
        None,
        None,
    )
    .unwrap();
    assert_eq!(hits[0].point_id.as_deref(), Some("a"));
    let acquired = hits[0].clone();
    assert!(query_snaps(
        &d,
        [14.0, 0.0],
        &project,
        None,
        &settings,
        None,
        &[],
        None,
        None
    )
    .unwrap()
    .is_empty());
    assert_eq!(
        query_snaps(
            &d,
            [14.0, 0.0],
            &project,
            None,
            &settings,
            None,
            &[],
            Some(&acquired),
            None
        )
        .unwrap()
        .len(),
        1
    );
    d.revision += 1;
    assert!(query_snaps(
        &d,
        [14.0, 0.0],
        &project,
        None,
        &settings,
        None,
        &[],
        Some(&acquired),
        None
    )
    .unwrap()
    .is_empty());
    // The line takes its points along. Where a stood, the sketch's origin is left, until
    // that is left out too.
    let left = |exclude: &[String]| {
        query_snaps(
            &d,
            [0.0, 0.0],
            &project,
            None,
            &settings,
            None,
            exclude,
            None,
            None,
        )
        .unwrap()
    };
    let origin = left(&["line".into()]);
    assert_eq!(origin.len(), 1, "{origin:?}");
    assert_eq!(
        origin[0].reference,
        SelectionRef::new("datum", SKETCH_ORIGIN, "")
    );
    assert!(left(&["line".into(), SKETCH_ORIGIN.into()]).is_empty());
    assert_eq!(
        cycle_candidate(&hits, Some(&acquired), 1).unwrap(),
        acquired
    );
}
#[test]
fn guides_reach_the_domain_they_are_drawn_to() {
    // The line runs along y = 2x and a post stands at x = 75: their guides cross at
    // (75, 150), past the document's domain and inside the one an edit has grown it to.
    let mut d = document();
    d.domain = eas3l_model::sketch::Domain {
        minimum: [-100.0; 2],
        maximum: [100.0; 2],
    };
    d.points.extend([
        Point {
            id: "c".into(),
            position: [75.0, 0.0],
            role: "authored".into(),
        },
        Point {
            id: "d".into(),
            position: [75.0, 10.0],
            role: "authored".into(),
        },
    ]);
    d.entities.push(Entity::Line {
        id: "post".into(),
        start: "c".into(),
        end: "d".into(),
        construction: false,
        extension: "infinite_support".into(),
    });
    let project = Projection::affine([1.0; 2], [0.0; 2]).unwrap();
    let settings = SnapSettings {
        enabled_kinds: [SnapKind::Extension, SnapKind::Intersection]
            .into_iter()
            .collect(),
        ..SnapSettings::default()
    };
    let snaps = |domain: Option<&eas3l_model::sketch::Domain>| {
        query_drawn_snaps(
            &d,
            None,
            &[],
            [70.0, 142.0],
            &project,
            None,
            &settings,
            None,
            &[],
            &[],
            None,
            None,
            domain,
        )
    };
    assert!(snaps(None).unwrap().is_empty());
    assert!(snaps(Some(&d.domain.clone())).unwrap().is_empty());
    let grown = eas3l_model::sketch::Domain {
        minimum: [-200.0; 2],
        maximum: [200.0; 2],
    };
    let hits = snaps(Some(&grown)).unwrap();
    // Each still belongs to the document the drawing session holds.
    assert!(hits
        .iter()
        .all(|hit| hit.document_id == "interact" && hit.revision == 4));
    let crossing = hits
        .iter()
        .find(|hit| hit.kind == SnapKind::Intersection)
        .expect("the guides' crossing");
    assert!(distance(crossing.position, [75.0, 150.0]) < 1e-9);
    for id in ["line", "post"] {
        let along = hits
            .iter()
            .find(|hit| hit.kind == SnapKind::Extension && hit.reference.id == id)
            .unwrap_or_else(|| panic!("{id}'s guide"));
        assert_eq!(along.reference.subpart, "end_extension");
        assert!(along.position[1] > 100.0, "{:?}", along.position);
    }
    let inverted = eas3l_model::sketch::Domain {
        minimum: [1.0; 2],
        maximum: [-1.0; 2],
    };
    assert!(snaps(Some(&inverted)).is_err());
}
#[test]
fn analytic_intersections_tangent_hints_and_rotated_grid() {
    let mut d = Document::new("round");
    d.points = vec![
        Point {
            id: "a".into(),
            position: [0.0, 0.0],
            role: "authored".into(),
        },
        Point {
            id: "b".into(),
            position: [1.0, 0.0],
            role: "authored".into(),
        },
    ];
    d.entities = vec![
        Entity::Circle {
            id: "c1".into(),
            center: "a".into(),
            radius: 1.0,
            construction: false,
        },
        Entity::Circle {
            id: "c2".into(),
            center: "b".into(),
            radius: 1.0,
            construction: false,
        },
    ];
    let project = Projection::affine([100.0; 2], [0.0; 2]).unwrap();
    let settings = SnapSettings {
        enabled_kinds: [SnapKind::Intersection].into_iter().collect(),
        ..SnapSettings::default()
    };
    let hit = query_snaps(
        &d,
        [0.5, 0.75_f64.sqrt()],
        &project,
        None,
        &settings,
        None,
        &[],
        None,
        None,
    )
    .unwrap();
    assert_eq!(hit.len(), 1);
    assert_eq!(hit[0].relation.as_deref(), Some("intersection"));
    assert!(hit[0].point_id.is_none());
    assert!(hit[0].secondary_reference.is_some());
    let settings = SnapSettings {
        enabled_kinds: [SnapKind::Tangent].into_iter().collect(),
        point_acquire_px: 200.0,
        point_release_px: 200.0,
        ..SnapSettings::default()
    };
    let hits = query_snaps(
        &d,
        [0.5, 0.75_f64.sqrt()],
        &project,
        None,
        &settings,
        None,
        &["c2".into()],
        None,
        Some([2.0, 0.0]),
    )
    .unwrap();
    assert_eq!(hits.len(), 2);
    for hit in hits {
        assert!(hit.branch_hint.is_some());
        assert!((hit.position[0] - 0.5).abs() < 1e-12);
    }
    d.drawing_axis_angle = std::f64::consts::FRAC_PI_2;
    let settings = SnapSettings {
        grid_step: Some(1.0),
        enabled_kinds: [SnapKind::Grid].into_iter().collect(),
        ..SnapSettings::default()
    };
    let hit = query_snaps(
        &d,
        [2.02, 3.02],
        &project,
        None,
        &settings,
        None,
        &[],
        None,
        None,
    )
    .unwrap();
    assert_eq!(hit.len(), 1);
    assert!(distance(hit[0].position, [2.0, 3.0]) < 1e-12);
}
#[test]
fn drawing_replay_keeps_endpoint_identity_and_numeric_override_drops_it() {
    let d = Arc::new(document());
    let mut drawing = DrawingSession::new(
        DrawingKind::Line,
        d.clone(),
        &[SelectionRef::new("point", "a", "")],
    )
    .unwrap();
    let snap = SnapCandidate {
        kind: SnapKind::Point,
        position: d.points[1].position,
        reference: SelectionRef::new("point", "b", ""),
        distance_px: 0.0,
        document_id: d.id.clone(),
        revision: d.revision,
        point_id: Some("b".into()),
        relation: None,
        secondary_reference: None,
        branch_hint: None,
        solution: 0,
    };
    drawing.update(snap.position, Some(snap.clone())).unwrap();
    assert_eq!(
        drawing.preview().intent.unwrap().points[1]
            .point_id
            .as_deref(),
        Some("b")
    );
    drawing.set_numeric("length", Some(2.0)).unwrap();
    let intent = drawing.confirm(None, None).unwrap().unwrap();
    assert_eq!(intent.points[0].point_id.as_deref(), Some("a"));
    assert!(intent.points[1].point_id.is_none());
    assert_eq!(d.revision, 4);
    let mut cancelled = DrawingSession::new(DrawingKind::Circle, d.clone(), &[]).unwrap();
    cancelled.confirm(Some([0.0, 0.0]), None).unwrap();
    cancelled.back().unwrap();
    assert_eq!(cancelled.stage(), "CENTER");
    cancelled.cancel().unwrap();
    assert!(cancelled.confirm(Some([1.0, 1.0]), None).is_err());
    let mut stale = DrawingSession::new(DrawingKind::Line, d.clone(), &[]).unwrap();
    let mut snap = snap;
    snap.revision += 1;
    assert_eq!(
        stale.update(snap.position, Some(snap)).unwrap_err().code,
        "STALE_SNAP"
    );
}
#[test]
fn selection_first_arc_and_rotated_rectangle_numeric_replay() {
    let mut d = document();
    d.points[0].position = [-20.0, 10.0];
    d.points[1].position = [20.0, 10.0];
    let mut arc = DrawingSession::new(
        DrawingKind::Arc,
        Arc::new(d),
        &[
            SelectionRef::new("point", "a", ""),
            SelectionRef::new("point", "b", ""),
        ],
    )
    .unwrap();
    assert_eq!(arc.stage(), "SAGITTA");
    arc.set_numeric("sagitta", Some(8.0)).unwrap();
    let intent = arc.confirm(None, None).unwrap().unwrap();
    assert_eq!(intent.points[0].point_id.as_deref(), Some("a"));
    assert_eq!(intent.points[1].point_id.as_deref(), Some("b"));
    assert!((intent.parameter("radius").unwrap() - 29.0).abs() < 1e-12);
    let mut d = Document::new("rectangle");
    d.drawing_axis_angle = std::f64::consts::FRAC_PI_2;
    let mut rect = DrawingSession::new(DrawingKind::Rectangle, Arc::new(d), &[]).unwrap();
    rect.confirm(Some([0.0, 0.0]), None).unwrap();
    rect.set_numeric("width", Some(4.0)).unwrap();
    rect.set_numeric("height", Some(2.0)).unwrap();
    let intent = rect.confirm(None, None).unwrap().unwrap();
    assert!(distance(intent.points[1].position, [-2.0, 4.0]) < 1e-12);
}
fn drawn(kind: DrawingKind, method: DrawingMethod) -> DrawingSession {
    DrawingSession::with_method(kind, Some(method), Arc::new(Document::new("method")), &[]).unwrap()
}
#[test]
fn every_kind_starts_with_its_first_method_and_refuses_another_kinds() {
    let document = Arc::new(Document::new("method"));
    for (kind, first) in [
        (DrawingKind::Line, DrawingMethod::TwoPoints),
        (DrawingKind::Rectangle, DrawingMethod::TwoPoints),
        (DrawingKind::Circle, DrawingMethod::Center),
        (DrawingKind::Arc, DrawingMethod::TwoPoints),
        (DrawingKind::Polygon, DrawingMethod::Center),
    ] {
        assert_eq!(DrawingMethod::of(kind)[0], first);
        let session = DrawingSession::new(kind, document.clone(), &[]).unwrap();
        assert_eq!(session.method, first);
        assert_eq!(session.preview().method, first);
    }
    for (kind, method) in [
        (DrawingKind::Line, DrawingMethod::Center),
        (DrawingKind::Rectangle, DrawingMethod::Center),
        (DrawingKind::Circle, DrawingMethod::ThreePoints),
        (DrawingKind::Arc, DrawingMethod::Center),
        (DrawingKind::Polygon, DrawingMethod::TwoPoints),
    ] {
        let refused = DrawingSession::with_method(kind, Some(method), document.clone(), &[]);
        assert_eq!(refused.unwrap_err().code, "INVALID_METHOD");
    }
}
#[test]
fn a_two_point_circle_spans_its_two_clicks() {
    let mut circle = drawn(DrawingKind::Circle, DrawingMethod::TwoPoints);
    assert_eq!(circle.stage(), "DIAMETER_START");
    assert!(circle.confirm(Some([2.0, 1.0]), None).unwrap().is_none());
    assert_eq!(circle.stage(), "DIAMETER_END");
    let preview = circle.update([10.0, 7.0], None).unwrap();
    let intent = preview.intent.unwrap();
    // The intent is a centre circle's: its centre, a point on it and the radius.
    assert_eq!(intent.points[0].position, [6.0, 4.0]);
    assert_eq!(intent.points[1].position, [10.0, 7.0]);
    assert_eq!(intent.parameter("radius"), Some(5.0));
    // The preview shows the first click, the centre and the cursor: the diameter.
    let shown: Vec<_> = preview.points.iter().map(|p| p.position).collect();
    assert_eq!(shown, [[2.0, 1.0], [6.0, 4.0], [10.0, 7.0]]);
    // A typed size keeps the first click and runs toward the cursor.
    let preview = circle.set_numeric("diameter", Some(20.0)).unwrap();
    let intent = preview.intent.unwrap();
    assert_eq!(intent.parameter("radius"), Some(10.0));
    assert!(distance(intent.points[0].position, [10.0, 7.0]) < 1e-12);
    assert!(distance(intent.points[1].position, [18.0, 13.0]) < 1e-12);
    assert_eq!(preview.points[0].position, [2.0, 1.0]);
    let done = circle.confirm(None, None).unwrap().unwrap();
    assert_eq!(done.parameter("radius"), Some(10.0));
    assert_eq!(circle.preview().points.len(), 3);
    // Both clicks on one spot make no circle.
    let mut flat = drawn(DrawingKind::Circle, DrawingMethod::TwoPoints);
    flat.confirm(Some([1.0, 1.0]), None).unwrap();
    assert!(flat.confirm(Some([1.0, 1.0]), None).is_err());
    assert_eq!(flat.stage(), "DIAMETER_END");
    // With only the first point and a typed size, the diameter runs along the drawing X.
    let mut typed = drawn(DrawingKind::Circle, DrawingMethod::TwoPoints);
    typed.confirm(Some([0.0, 0.0]), None).unwrap();
    typed.back().unwrap();
    typed.confirm(Some([1.0, 0.0]), None).unwrap();
    typed.set_numeric("radius", Some(3.0)).unwrap();
    let intent = typed.confirm(None, None).unwrap().unwrap();
    assert!(distance(intent.points[0].position, [4.0, 0.0]) < 1e-12);
}
#[test]
fn a_three_point_arc_passes_through_its_middle_click() {
    for (via, height) in [
        ([0.0, 5.0], 5.0),
        ([7.5, 2.5], 5.0),
        ([-7.5, 2.5], 5.0),
        ([7.5, -2.5], -5.0),
        ([0.0, 10.0], 10.0),
        ([6.0, -8.0], -10.0),
    ] {
        let mut arc = drawn(DrawingKind::Arc, DrawingMethod::ThreePoints);
        assert_eq!(arc.stage(), "FIRST_ENDPOINT");
        assert!(arc.confirm(Some([-10.0, 0.0]), None).unwrap().is_none());
        assert_eq!(arc.stage(), "THROUGH_POINT");
        assert!(arc.preview().intent.is_none());
        assert!(arc.confirm(Some(via), None).unwrap().is_none());
        assert_eq!(arc.stage(), "SECOND_ENDPOINT");
        // Without the end there is nothing to confirm.
        assert_eq!(arc.confirm(None, None).unwrap_err().code, "MISSING_INPUT");
        let preview = arc.update([10.0, 0.0], None).unwrap();
        let shown: Vec<_> = preview.points.iter().map(|p| p.position).collect();
        assert_eq!(shown, [[-10.0, 0.0], via, [10.0, 0.0]]);
        let intent = arc.confirm(None, None).unwrap().unwrap();
        // The intent is a two-point arc's: its ends and its height over the chord.
        assert_eq!(intent.points[0].position, [-10.0, 0.0]);
        assert_eq!(intent.points[1].position, [10.0, 0.0]);
        let sagitta = intent.parameter("sagitta").unwrap();
        assert!((sagitta - height).abs() < 1e-12, "{via:?}: {sagitta}");
        let built = Arc2::from_sagitta([-10.0, 0.0], [10.0, 0.0], sagitta).unwrap();
        assert!((distance(built.center, via) - built.radius()).abs() < 1e-12);
        assert_eq!(
            intent.parameter("clockwise"),
            Some(if built.clockwise { 1.0 } else { 0.0 })
        );
        assert_eq!(arc.stage(), "COMPLETE");
        assert_eq!(arc.preview().points.len(), 3);
    }
}
#[test]
fn a_three_point_arc_refuses_a_line_more_than_half_a_circle_and_typed_sizes() {
    let mut arc = drawn(DrawingKind::Arc, DrawingMethod::ThreePoints);
    assert_eq!(
        arc.set_numeric("radius", Some(4.0)).unwrap_err().code,
        "INVALID_NUMERIC_FIELD"
    );
    arc.confirm(Some([-10.0, 0.0]), None).unwrap();
    // The middle point on the start makes no arc and is not taken.
    assert!(arc.confirm(Some([-10.0, 0.0]), None).is_err());
    assert_eq!(arc.stage(), "THROUGH_POINT");
    arc.confirm(Some([0.0, 0.0]), None).unwrap();
    let preview = arc.update([10.0, 0.0], None).unwrap();
    assert!(!preview.valid);
    assert_eq!(preview.diagnostic, "the three points lie on one line");
    assert_eq!(preview.points.len(), 3);
    assert_eq!(arc.confirm(None, None).unwrap_err().code, "INVALID_ARC");
    assert_eq!(arc.stage(), "SECOND_ENDPOINT");
    // Back takes the middle point, and a new one is placed.
    arc.back().unwrap();
    assert_eq!(arc.stage(), "THROUGH_POINT");
    arc.confirm(Some([0.0, 15.0]), None).unwrap();
    let preview = arc.update([10.0, 0.0], None).unwrap();
    assert!(!preview.valid);
    assert!(preview.diagnostic.contains("at most a half circle"));
    // The end moved beyond the middle point: now it is less than half a circle.
    let preview = arc.update([20.0, 15.0], None).unwrap();
    assert!(preview.valid, "{}", preview.diagnostic);
}
fn positions(preview: &DrawingPreview) -> Vec<[f64; 2]> {
    preview.points.iter().map(|p| p.position).collect()
}
#[test]
fn a_centred_rectangle_grows_both_ways_from_its_first_click() {
    let mut rect = drawn(DrawingKind::Rectangle, DrawingMethod::TwoPoints);
    assert!(!rect.centered());
    assert!(!rect.preview().centered);
    assert!(rect.set_centered(true).unwrap().centered);
    assert_eq!(rect.stage(), "RECTANGLE_CENTER");
    assert!(rect.confirm(Some([1.0, 2.0]), None).unwrap().is_none());
    assert_eq!(rect.stage(), "CORNER");
    let preview = rect.update([4.0, 4.0], None).unwrap();
    let intent = preview.intent.clone().unwrap();
    // The intent is a two-corner rectangle's: the corner mirrored through the centre.
    assert_eq!(intent.points[0].position, [-2.0, 0.0]);
    assert_eq!(intent.points[1].position, [4.0, 4.0]);
    assert_eq!(intent.parameter("width"), Some(6.0));
    assert_eq!(intent.parameter("height"), Some(4.0));
    // The preview shows the far corner, the centre and the cursor's corner.
    assert_eq!(positions(&preview), [[-2.0, 0.0], [1.0, 2.0], [4.0, 4.0]]);
    // A typed size is the whole rectangle's, toward the cursor.
    let intent = rect
        .set_numeric("width", Some(10.0))
        .unwrap()
        .intent
        .unwrap();
    assert!(distance(intent.points[0].position, [-4.0, 0.0]) < 1e-12);
    assert!(distance(intent.points[1].position, [6.0, 4.0]) < 1e-12);
    assert_eq!(intent.parameter("width"), Some(10.0));
    assert!((intent.parameter("height").unwrap() - 4.0).abs() < 1e-12);
    rect.set_numeric("width", None).unwrap();
    // Not centred again, the first click is a corner.
    let preview = rect.set_centered(false).unwrap();
    assert_eq!(rect.stage(), "SECOND_POINT");
    let intent = preview.intent.clone().unwrap();
    assert_eq!(intent.points[0].position, [1.0, 2.0]);
    assert_eq!(intent.parameter("width"), Some(3.0));
    assert_eq!(preview.points.len(), 2);
    rect.set_centered(true).unwrap();
    let done = rect.confirm(None, None).unwrap().unwrap();
    assert_eq!(done.points[0].position, [-2.0, 0.0]);
    assert_eq!(rect.preview().points.len(), 3);
    assert_eq!(
        rect.set_centered(false).unwrap_err().code,
        "SESSION_FINISHED"
    );
    // Typed sizes and no cursor: the rectangle runs along the drawing axes from its centre.
    let mut typed = drawn(DrawingKind::Rectangle, DrawingMethod::TwoPoints);
    typed.set_centered(true).unwrap();
    typed.confirm(Some([0.0, 0.0]), None).unwrap();
    typed.set_numeric("width", Some(4.0)).unwrap();
    typed.set_numeric("height", Some(2.0)).unwrap();
    let intent = typed.confirm(None, None).unwrap().unwrap();
    assert!(distance(intent.points[0].position, [-2.0, -1.0]) < 1e-12);
    assert!(distance(intent.points[1].position, [2.0, 1.0]) < 1e-12);
    // A click on the centre again makes no rectangle and is not taken.
    let mut flat = drawn(DrawingKind::Rectangle, DrawingMethod::TwoPoints);
    flat.set_centered(true).unwrap();
    flat.confirm(Some([1.0, 1.0]), None).unwrap();
    assert_eq!(
        flat.confirm(Some([1.0, 1.0]), None).unwrap_err().code,
        "INVALID_SIZE"
    );
    assert_eq!(flat.stage(), "CORNER");
}
fn near(a: [f64; 2], b: [f64; 2]) -> bool {
    distance(a, b) < 1e-12
}
#[test]
fn a_side_first_rectangle_draws_a_side_at_any_angle_then_pulls_it_out() {
    let mut rect = drawn(DrawingKind::Rectangle, DrawingMethod::ThreePoints);
    assert_eq!(rect.stage(), "SIDE_START");
    assert!(rect.confirm(Some([0.0, 0.0]), None).unwrap().is_none());
    assert_eq!(rect.stage(), "SIDE_END");
    // Until the side has both ends there is no rectangle: the preview shows the side drawn.
    let preview = rect.update([4.0, 4.0], None).unwrap();
    assert!(preview.intent.is_none());
    assert_eq!(positions(&preview), [[0.0, 0.0], [4.0, 4.0]]);
    assert!(rect.confirm(None, None).unwrap().is_none());
    assert_eq!(rect.stage(), "EXPAND");
    // The cursor on the side's line makes no rectangle yet, and no error.
    let on_line = rect.update([6.0, 6.0], None).unwrap();
    assert!(on_line.intent.is_none());
    assert!(on_line.diagnostic.is_empty());
    // Off it, the rectangle reaches as far to that side as the cursor is from the line.
    let preview = rect.update([0.0, 4.0], None).unwrap();
    let intent = preview.intent.clone().unwrap();
    let root2 = std::f64::consts::SQRT_2;
    assert_eq!(intent.points[0].position, [0.0, 0.0]);
    assert!(near(intent.points[1].position, [2.0, 6.0]));
    assert!((intent.parameter("width").unwrap() - 4.0 * root2).abs() < 1e-12);
    assert!((intent.parameter("height").unwrap() - 2.0 * root2).abs() < 1e-12);
    assert_eq!(
        intent.parameter("axis_angle"),
        Some(std::f64::consts::FRAC_PI_4)
    );
    // The preview shows the start, the side's end and the far corner: the first and last are
    // what the sizes are measured between.
    let shown = positions(&preview);
    assert_eq!(shown.len(), 3);
    assert!(near(shown[1], [4.0, 4.0]) && near(shown[2], [2.0, 6.0]));
    // The other side of the line turns it the other way, still a positive height.
    let other = rect.update([4.0, 0.0], None).unwrap().intent.unwrap();
    assert!(near(other.points[1].position, [6.0, 2.0]));
    assert!((other.parameter("height").unwrap() - 2.0 * root2).abs() < 1e-12);
    // A typed height keeps the cursor's side; a typed width moves the side's end along it.
    rect.set_numeric("height", Some(root2)).unwrap();
    let typed = rect
        .set_numeric("width", Some(root2))
        .unwrap()
        .intent
        .unwrap();
    assert!(near(typed.points[1].position, [2.0, 0.0]));
    assert!((typed.parameter("width").unwrap() - root2).abs() < 1e-12);
    let done = rect.confirm(None, None).unwrap().unwrap();
    assert_eq!(done, typed);
    assert_eq!(rect.stage(), "COMPLETE");
}
#[test]
fn a_side_first_rectangle_takes_a_typed_side_before_its_end_and_refuses_a_flat_one() {
    // A width typed while the side is drawn sets how long it is, toward the cursor.
    let mut rect = drawn(DrawingKind::Rectangle, DrawingMethod::ThreePoints);
    rect.confirm(Some([1.0, 1.0]), None).unwrap();
    rect.set_numeric("width", Some(3.0)).unwrap();
    let shown = positions(&rect.update([1.0, 11.0], None).unwrap());
    assert_eq!(shown.len(), 2);
    assert!(near(shown[0], [1.0, 1.0]) && near(shown[1], [1.0, 4.0]));
    rect.confirm(None, None).unwrap();
    let intent = rect.update([-1.0, 2.0], None).unwrap().intent.unwrap();
    assert!(near(intent.points[1].position, [-1.0, 4.0]));
    assert!((intent.parameter("height").unwrap() - 2.0).abs() < 1e-12);
    // Both sizes typed and no cursor past the side: it reaches to the side's left.
    let mut typed = drawn(DrawingKind::Rectangle, DrawingMethod::ThreePoints);
    typed.confirm(Some([0.0, 0.0]), None).unwrap();
    typed.confirm(Some([2.0, 0.0]), None).unwrap();
    typed.set_numeric("height", Some(1.0)).unwrap();
    let intent = typed.confirm(None, None).unwrap().unwrap();
    assert!(near(intent.points[1].position, [2.0, 1.0]));
    // A side with no length is not taken, and the cursor still on the line is no rectangle.
    let mut flat = drawn(DrawingKind::Rectangle, DrawingMethod::ThreePoints);
    flat.confirm(Some([1.0, 1.0]), None).unwrap();
    assert!(flat.confirm(Some([1.0, 1.0]), None).is_err());
    assert_eq!(flat.stage(), "SIDE_END");
    flat.confirm(Some([3.0, 1.0]), None).unwrap();
    assert_eq!(
        flat.confirm(Some([5.0, 1.0]), None).unwrap_err().code,
        "MISSING_INPUT"
    );
    assert_eq!(flat.stage(), "EXPAND");
    // Back takes the side's end again.
    flat.back().unwrap();
    assert_eq!(flat.stage(), "SIDE_END");
}
#[test]
fn a_centred_side_first_rectangle_grows_from_its_middle_line() {
    let mut rect = drawn(DrawingKind::Rectangle, DrawingMethod::ThreePoints);
    rect.set_centered(true).unwrap();
    assert_eq!(rect.stage(), "RECTANGLE_CENTER");
    rect.confirm(Some([0.0, 0.0]), None).unwrap();
    assert_eq!(rect.stage(), "MIDDLE_LINE_END");
    // The middle line is drawn both ways from the centre.
    let preview = rect.update([0.0, 3.0], None).unwrap();
    assert_eq!(positions(&preview), [[0.0, -3.0], [0.0, 0.0], [0.0, 3.0]]);
    rect.confirm(None, None).unwrap();
    assert_eq!(rect.stage(), "EXPAND");
    let preview = rect.update([-2.0, 1.0], None).unwrap();
    let intent = preview.intent.clone().unwrap();
    assert!(near(intent.points[0].position, [2.0, -3.0]));
    assert!(near(intent.points[1].position, [-2.0, 3.0]));
    assert!((intent.parameter("width").unwrap() - 6.0).abs() < 1e-12);
    assert!((intent.parameter("height").unwrap() - 4.0).abs() < 1e-12);
    assert_eq!(positions(&preview).len(), 4);
    // Typed sizes are the whole rectangle's.
    rect.set_numeric("height", Some(2.0)).unwrap();
    let typed = rect
        .set_numeric("width", Some(4.0))
        .unwrap()
        .intent
        .unwrap();
    assert!(near(typed.points[0].position, [1.0, -2.0]));
    assert!(near(typed.points[1].position, [-1.0, 2.0]));
    // Not centred again, the first click is the side's start.
    let plain = rect.set_centered(false).unwrap().intent.unwrap();
    assert_eq!(plain.points[0].position, [0.0, 0.0]);
    assert!(near(plain.points[1].position, [-2.0, 4.0]));
}
#[test]
fn a_centred_line_grows_both_ways_and_back_takes_its_middle() {
    let mut line = drawn(DrawingKind::Line, DrawingMethod::TwoPoints);
    line.set_centered(true).unwrap();
    assert_eq!(line.stage(), "MIDDLE");
    line.confirm(Some([0.0, 0.0]), None).unwrap();
    assert_eq!(line.stage(), "LINE_END");
    let preview = line.update([3.0, 4.0], None).unwrap();
    let intent = preview.intent.clone().unwrap();
    assert_eq!(intent.points[0].position, [-3.0, -4.0]);
    assert_eq!(intent.points[1].position, [3.0, 4.0]);
    assert_eq!(intent.parameter("length"), Some(10.0));
    assert_eq!(positions(&preview), [[-3.0, -4.0], [0.0, 0.0], [3.0, 4.0]]);
    // A typed length is the whole line's.
    let intent = line
        .set_numeric("length", Some(20.0))
        .unwrap()
        .intent
        .unwrap();
    assert!(distance(intent.points[0].position, [-6.0, -8.0]) < 1e-12);
    assert!(distance(intent.points[1].position, [6.0, 8.0]) < 1e-12);
    assert!((intent.parameter("length").unwrap() - 20.0).abs() < 1e-12);
    line.set_numeric("length", None).unwrap();
    line.back().unwrap();
    assert_eq!(line.stage(), "MIDDLE");
    assert!(line.centered());
}
#[test]
fn a_centred_arc_mirrors_its_chord_and_a_circle_switches_reading() {
    let mut arc = drawn(DrawingKind::Arc, DrawingMethod::TwoPoints);
    arc.set_centered(true).unwrap();
    assert_eq!(arc.stage(), "CHORD_MIDDLE");
    arc.confirm(Some([0.0, 0.0]), None).unwrap();
    assert_eq!(arc.stage(), "ARC_ENDPOINT");
    // Before it has a height the whole chord shows: the mirrored start, the middle, the cursor.
    let preview = arc.update([10.0, 0.0], None).unwrap();
    assert!(preview.intent.is_none());
    assert_eq!(positions(&preview), [[-10.0, 0.0], [0.0, 0.0], [10.0, 0.0]]);
    assert!(arc.confirm(None, None).unwrap().is_none());
    assert_eq!(arc.stage(), "SAGITTA");
    let preview = arc.update([3.0, 5.0], None).unwrap();
    let intent = preview.intent.clone().unwrap();
    assert_eq!(intent.points[0].position, [-10.0, 0.0]);
    assert_eq!(intent.points[1].position, [10.0, 0.0]);
    assert_eq!(intent.parameter("sagitta"), Some(5.0));
    assert_eq!(positions(&preview), [[-10.0, 0.0], [0.0, 0.0], [10.0, 0.0]]);
    assert_eq!(arc.confirm(None, None).unwrap().unwrap(), intent);
    // A three-point arc has no middle input.
    let mut three = drawn(DrawingKind::Arc, DrawingMethod::ThreePoints);
    assert_eq!(three.set_centered(true).unwrap_err().code, "INVALID_METHOD");
    assert!(!three.centered());
    assert!(!three.set_centered(false).unwrap().centered);
    // A centre circle is centred from the start; not centred it is drawn across a diameter.
    let mut circle = drawn(DrawingKind::Circle, DrawingMethod::Center);
    assert!(circle.centered());
    circle.confirm(Some([2.0, 1.0]), None).unwrap();
    let intent = circle.update([5.0, 5.0], None).unwrap().intent.unwrap();
    assert_eq!(intent.points[0].position, [2.0, 1.0]);
    assert_eq!(intent.parameter("radius"), Some(5.0));
    let preview = circle.set_centered(false).unwrap();
    assert_eq!(circle.stage(), "DIAMETER_END");
    assert_eq!(preview.method, DrawingMethod::Center);
    let intent = preview.intent.clone().unwrap();
    assert_eq!(intent.points[0].position, [3.5, 3.0]);
    assert_eq!(intent.parameter("radius"), Some(2.5));
    assert_eq!(positions(&preview), [[2.0, 1.0], [3.5, 3.0], [5.0, 5.0]]);
    let mut two = drawn(DrawingKind::Circle, DrawingMethod::TwoPoints);
    assert!(!two.centered());
    two.set_centered(true).unwrap();
    assert_eq!(two.stage(), "CENTER");
    two.confirm(Some([2.0, 1.0]), None).unwrap();
    let intent = two.update([5.0, 5.0], None).unwrap().intent.unwrap();
    assert_eq!(intent.points[0].position, [2.0, 1.0]);
    assert_eq!(intent.parameter("radius"), Some(5.0));
}
#[test]
fn a_polygon_is_drawn_from_its_centre_to_a_corner_with_sides_from_three() {
    let mut polygon = drawn(DrawingKind::Polygon, DrawingMethod::Center);
    assert!(polygon.centered());
    assert_eq!(polygon.sides(), 3);
    assert_eq!(polygon.stage(), "POLYGON_CENTER");
    assert!(polygon.confirm(Some([1.0, 2.0]), None).unwrap().is_none());
    assert_eq!(polygon.stage(), "CORNER");
    let preview = polygon.update([4.0, 6.0], None).unwrap();
    let intent = preview.intent.clone().unwrap();
    // A centre circle's inputs: the centre, then the corner the others turn from.
    assert_eq!(intent.points[0].position, [1.0, 2.0]);
    assert_eq!(intent.points[1].position, [4.0, 6.0]);
    assert_eq!(intent.parameter("radius"), Some(5.0));
    assert_eq!(intent.parameter("sides"), Some(3.0));
    assert_eq!(positions(&preview), [[1.0, 2.0], [4.0, 6.0]]);
    // More sides, the same clicks.
    let intent = polygon.set_sides(6).unwrap().intent.unwrap();
    assert_eq!(polygon.sides(), 6);
    assert_eq!(intent.parameter("sides"), Some(6.0));
    assert_eq!(intent.points[1].position, [4.0, 6.0]);
    for sides in [2, 0, 257] {
        let refused = polygon.set_sides(sides).unwrap_err();
        assert_eq!(refused.code, "INVALID_SIDES", "{sides}");
        assert_eq!(polygon.sides(), 6);
    }
    assert!(polygon.set_sides(256).is_ok());
    polygon.set_sides(6).unwrap();
    // A typed size is the corners' circle's, toward the cursor.
    let intent = polygon
        .set_numeric("diameter", Some(20.0))
        .unwrap()
        .intent
        .unwrap();
    assert_eq!(intent.parameter("radius"), Some(10.0));
    assert!(distance(intent.points[1].position, [7.0, 10.0]) < 1e-12);
    polygon.set_numeric("diameter", None).unwrap();
    // Not centred, the first click is a corner and the cursor straight across the centre:
    // with an even count the far corner.
    let preview = polygon.set_centered(false).unwrap();
    assert_eq!(polygon.stage(), "ACROSS");
    assert_eq!(preview.method, DrawingMethod::Center);
    let intent = preview.intent.clone().unwrap();
    assert!(distance(intent.points[0].position, [2.5, 4.0]) < 1e-12);
    assert_eq!(intent.points[1].position, [1.0, 2.0]);
    assert_eq!(intent.parameter("radius"), Some(2.5));
    let shown = positions(&preview);
    assert_eq!(shown.len(), 3);
    assert_eq!([shown[0], shown[2]], [[1.0, 2.0], [4.0, 6.0]]);
    assert!(distance(shown[1], [2.5, 4.0]) < 1e-12);
    // With an odd count, the middle of the far side: a triangle reaches one and a half radii.
    let intent = polygon.set_sides(3).unwrap().intent.unwrap();
    let radius = intent.parameter("radius").unwrap();
    assert!((radius - 5.0 / 1.5).abs() < 1e-12, "{radius}");
    assert!(
        distance(
            intent.points[0].position,
            [1.0 + 0.6 * radius, 2.0 + 0.8 * radius]
        ) < 1e-12
    );
    // A typed size keeps the corner and moves the far side.
    let preview = polygon.set_numeric("radius", Some(4.0)).unwrap();
    let intent = preview.intent.clone().unwrap();
    assert_eq!(intent.points[1].position, [1.0, 2.0]);
    assert!(distance(intent.points[0].position, [3.4, 5.2]) < 1e-12);
    assert!(distance(preview.points[2].position, [4.6, 6.8]) < 1e-12);
    let done = polygon.confirm(None, None).unwrap().unwrap();
    assert_eq!(done.parameter("sides"), Some(3.0));
    assert_eq!(done.parameter("radius"), Some(4.0));
    assert_eq!(polygon.set_sides(4).unwrap_err().code, "SESSION_FINISHED");
    // The pointer on the centre makes no polygon.
    let mut flat = drawn(DrawingKind::Polygon, DrawingMethod::Center);
    flat.confirm(Some([1.0, 1.0]), None).unwrap();
    assert!(flat.confirm(Some([1.0, 1.0]), None).is_err());
    assert_eq!(flat.stage(), "CORNER");
    // Only a polygon has sides.
    for kind in [
        DrawingKind::Line,
        DrawingKind::Rectangle,
        DrawingKind::Circle,
        DrawingKind::Arc,
    ] {
        let mut other = DrawingSession::new(kind, Arc::new(Document::new("sides")), &[]).unwrap();
        assert_eq!(other.set_sides(4).unwrap_err().code, "INVALID_SIDES");
    }
}
#[test]
fn native_camera_mapping_has_inverse_and_rejects_back_plane() {
    let camera = [
        [1., 0., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 1., 0.],
        [0., 0., 0., 1.],
    ];
    let p = Projection::from_camera(camera, [800., 600.], &Plane::default(), 0.001).unwrap();
    let screen = p.project([10., 20.]).unwrap();
    assert!(distance(screen, [404., 306.]) < 1e-12);
    assert!(distance(p.pointer_local(screen).unwrap(), [10., 20.]) < 1e-10);
    let p = Projection::new([[1., 0., 0.], [0., 1., 0.], [0., 0., -1.]]).unwrap();
    assert_eq!(p.project([0., 0.]), None);
}

#[test]
fn source_hit_cycling_includes_final_operation_fill() {
    let hits = vec![
        HitResult {
            reference: SelectionRef::new("point", "point", ""),
            position: [0.0; 2],
            distance_px: 2.0,
        },
        HitResult {
            reference: SelectionRef::new("entity", "edge", "line_segment"),
            position: [0.0; 2],
            distance_px: 1.0,
        },
        HitResult {
            reference: SelectionRef::new("operation", "final", ""),
            position: [0.0; 2],
            distance_px: 0.0,
        },
    ];
    assert_eq!(
        cycle_hits(&hits, Some(&hits[0]), 1)
            .unwrap()
            .unwrap()
            .reference
            .id,
        "edge"
    );
    assert_eq!(
        cycle_hits(&hits, Some(&hits[1]), 1)
            .unwrap()
            .unwrap()
            .reference
            .id,
        "final"
    );
    assert_eq!(
        cycle_hits(&hits, Some(&hits[2]), 1)
            .unwrap()
            .unwrap()
            .reference
            .id,
        "point"
    );
    assert_eq!(
        cycle_hits(&hits, None, -1).unwrap().unwrap().reference.id,
        "final"
    );
    assert!(cycle_hits(&[], None, 1).unwrap().is_none());
}

fn point(id: &str, x: f64, y: f64) -> Point {
    Point {
        id: id.into(),
        position: [x, y],
        role: "authored".into(),
    }
}
fn line(id: &str, start: &str, end: &str, extension: &str) -> Entity {
    Entity::Line {
        id: id.into(),
        start: start.into(),
        end: end.into(),
        construction: false,
        extension: extension.into(),
    }
}
/// A slanted extended line a-b, an extended floor e-f, an unextended post c-d whose foot
/// shares b's height, and a half-round arc g-h about o whose tangent rays run upright.
fn guided() -> Document {
    let mut d = document();
    d.points.extend([
        point("c", 40.0, 20.0),
        point("d", 40.0, 60.0),
        point("e", -30.0, -50.0),
        point("f", 30.0, -50.0),
        point("g", 60.0, -20.0),
        point("h", 80.0, -20.0),
        point("o", 70.0, -20.0),
    ]);
    d.entities.extend([
        line("floor", "e", "f", "infinite_support"),
        line("post", "c", "d", "none"),
        Entity::Arc {
            id: "bow".into(),
            start: "g".into(),
            end: "h".into(),
            center: "o".into(),
            clockwise: true,
            construction: false,
            extension: "tangent_rays".into(),
        },
    ]);
    d
}
fn guide_owners(guides: &[PointGuide], axis: &str) -> Vec<String> {
    guides
        .iter()
        .filter(|g| g.axis == axis)
        .map(|g| g.point_id.clone())
        .collect()
}
#[test]
fn each_point_has_one_x_and_one_y_guide_unless_a_dashed_line_draws_it() {
    let d = guided();
    let none = BTreeSet::new();
    let guides = point_guides(&d, &d.domain, &none, &none).unwrap();
    // y = -50 is the floor's own dashed support; b and c share y = 20, g, h and o y = -20.
    assert_eq!(guide_owners(&guides, "horizontal"), ["g", "a", "b", "d"]);
    // c and d share the post's x: it has no dashes of its own, so the guide draws there.
    assert_eq!(
        guide_owners(&guides, "vertical"),
        ["e", "a", "b", "f", "c", "g", "o", "h"]
    );
    let across = guides
        .iter()
        .find(|g| g.point_id == "a" && g.axis == "horizontal")
        .unwrap();
    assert_eq!((across.start, across.end), ([-100.0, 0.0], [100.0, 0.0]));
    assert_eq!(across.subpart(), "horizontal_guide");
    // Through an arc's end the tangent ray draws one way; the guide runs only the other way.
    let SourceGeometry::Arc(arc) = source_geometry(&d, "bow").unwrap() else {
        panic!("an arc");
    };
    let rays = arc.tangent_extensions().unwrap();
    for (id, ray) in [("g", rays[0]), ("h", rays[1])] {
        let guide = guides
            .iter()
            .find(|g| g.point_id == id && g.axis == "vertical")
            .unwrap();
        let x = if id == "g" { 60.0 } else { 80.0 };
        let far = if ray.direction[1] > 0.0 {
            -100.0
        } else {
            100.0
        };
        let mut ends = [guide.start[1], guide.end[1]];
        ends.sort_by(f64::total_cmp);
        let mut expected = [far, -20.0];
        expected.sort_by(f64::total_cmp);
        assert_eq!(ends, expected, "{id}");
        assert!(guide.start[0] == x && guide.end[0] == x, "{guide:?}");
    }
    // A moving point owns no guide, and a moving line no longer draws one.
    let points: BTreeSet<&str> = ["b"].into_iter().collect();
    let entities: BTreeSet<&str> = ["floor"].into_iter().collect();
    let guides = point_guides(&d, &d.domain, &points, &entities).unwrap();
    assert_eq!(
        guide_owners(&guides, "horizontal"),
        ["e", "g", "a", "c", "d"]
    );
    // A guide reaches as far as the domain it is drawn to.
    let grown = eas3l_model::sketch::Domain {
        minimum: [-300.0; 2],
        maximum: [300.0; 2],
    };
    let guides = point_guides(&d, &grown, &none, &none).unwrap();
    assert!(guides
        .iter()
        .any(|g| g.point_id == "a" && g.start == [-300.0, 0.0] && g.end == [300.0, 0.0]));
}
/// A drawn base p-q; a small circle about k, whose upright guide crosses the base; a big
/// circle about o; and points whose guides cross near o and away from everything.
fn ranked() -> Document {
    let mut d = Document::new("ranked");
    d.revision = 1;
    d.domain = eas3l_model::sketch::Domain {
        minimum: [-500.0; 2],
        maximum: [500.0; 2],
    };
    d.points = vec![
        point("p", 0.0, 0.0),
        point("q", 80.0, 0.0),
        point("k", 60.0, -40.0),
        point("o", 100.0, 100.0),
        point("s1", 104.0, 300.0),
        point("t1", 300.0, 104.0),
        point("s2", 120.0, 300.0),
        point("t2", 300.0, 120.0),
    ];
    d.entities = vec![
        line("base", "p", "q", "none"),
        Entity::Circle {
            id: "dot".into(),
            center: "k".into(),
            radius: 3.0,
            construction: false,
        },
        Entity::Circle {
            id: "ring".into(),
            center: "o".into(),
            radius: 50.0,
            construction: false,
        },
    ];
    d
}
#[test]
fn snaps_rank_vertices_edge_points_edges_centres_crossings_then_guides() {
    let d = ranked();
    let project = Projection::affine([1.0; 2], [0.0; 2]).unwrap();
    let first = |pointer: [f64; 2], without: &[SnapKind]| {
        let mut settings = SnapSettings::default();
        for kind in without {
            settings.enabled_kinds.remove(kind);
        }
        let hits = query_snaps(
            &d,
            pointer,
            &project,
            None,
            &settings,
            None,
            &[],
            None,
            None,
        )
        .unwrap();
        (hits[0].kind, hits[0].position)
    };
    // A vertex, though the base passes nearer.
    assert_eq!(first([78.5, 1.0], &[]), (SnapKind::Point, [80.0, 0.0]));
    // The base's midpoint, though the base passes nearer.
    assert_eq!(first([41.0, 1.0], &[]), (SnapKind::Midpoint, [40.0, 0.0]));
    // Where k's upright guide crosses the base, though the base passes nearer.
    assert_eq!(
        first([62.0, 1.0], &[]),
        (SnapKind::Intersection, [60.0, 0.0])
    );
    // Along the base, though its guide runs there too.
    let (kind, position) = first([20.0, 1.0], &[]);
    assert_eq!(kind, SnapKind::Segment);
    assert!(distance(position, [20.0, 0.0]) < 1e-6, "{position:?}");
    // The small circle, though its centre is nearer.
    let (kind, _) = first([60.5, -39.5], &[SnapKind::Guide]);
    assert_eq!(kind, SnapKind::Circle);
    // o, a centre, though guides cross nearer.
    assert_eq!(
        first([103.0, 104.0], &[]),
        (SnapKind::Center, [100.0, 100.0])
    );
    // Where two guides cross, though each guide passes nearer.
    let (kind, position) = first([120.5, 121.0], &[]);
    assert_eq!(kind, SnapKind::Intersection);
    assert!(distance(position, [120.0, 120.0]) < 1e-9, "{position:?}");
}
#[test]
fn drawn_edges_offer_the_foot_of_a_perpendicular_from_the_anchor() {
    let d = ranked();
    let project = Projection::affine([1.0; 2], [0.0; 2]).unwrap();
    let settings = SnapSettings::default();
    let snaps = |pointer: [f64; 2], anchor: Option<[f64; 2]>| {
        query_snaps(
            &d,
            pointer,
            &project,
            None,
            &settings,
            None,
            &[],
            None,
            anchor,
        )
        .unwrap()
    };
    let square = |hits: Vec<SnapCandidate>| {
        hits.into_iter()
            .filter(|s| s.kind == SnapKind::Perpendicular)
            .collect::<Vec<_>>()
    };
    // Square onto the base from above, before its midpoint, which is in reach too.
    let hits = snaps([31.0, 1.0], Some([30.0, 50.0]));
    assert_eq!(hits[0].kind, SnapKind::Perpendicular);
    assert!(distance(hits[0].position, [30.0, 0.0]) < 1e-9);
    assert_eq!(
        hits[0].reference,
        SelectionRef::new("entity", "base", "line_segment")
    );
    assert_eq!(hits[0].relation.as_deref(), Some("perpendicular"));
    assert!(hits[0].point_id.is_none());
    assert!(hits.iter().any(|s| s.kind == SnapKind::Midpoint));
    // Without an anchor there is nothing to be square from.
    assert!(square(snaps([31.0, 1.0], None)).is_empty());
    // Past the base's end the foot is on no drawn edge: it is on the sketch's X axis, which
    // the base lies along.
    let past = square(snaps([99.0, 1.0], Some([100.0, 50.0])));
    assert_eq!(past.len(), 1, "{past:?}");
    assert_eq!(
        past[0].reference,
        SelectionRef::new("datum", SKETCH_AXES, "x_axis")
    );
    // From a point of the base, the foot is that point.
    assert!(square(snaps([31.0, 1.0], Some([30.0, 0.0]))).is_empty());
    // A circle is met square at both ends of the diameter through the anchor.
    let near = square(snaps([101.0, 151.0], Some([100.0, 200.0])));
    assert_eq!(near.len(), 1, "{near:?}");
    assert!(distance(near[0].position, [100.0, 150.0]) < 1e-9);
    assert_eq!(
        near[0].reference,
        SelectionRef::new("entity", "ring", "circle")
    );
    assert_eq!(near[0].solution, 0);
    let far = square(snaps([101.0, 51.0], Some([100.0, 200.0])));
    assert!(distance(far[0].position, [100.0, 50.0]) < 1e-9);
    assert_eq!(far[0].solution, 1);
}
/// A slanted line c-d that crosses the sketch's X axis at (50, 0), with its midpoint at
/// (70, 10); nothing stands at the origin.
fn slanted() -> Document {
    let mut d = Document::new("axes");
    d.revision = 1;
    d.domain = eas3l_model::sketch::Domain {
        minimum: [-100.0; 2],
        maximum: [100.0; 2],
    };
    d.points = vec![point("c", 30.0, -10.0), point("d", 110.0, 30.0)];
    d.entities = vec![line("slant", "c", "d", "none")];
    d
}
#[test]
fn the_sketch_origin_is_a_vertex_and_its_axes_are_lines() {
    let d = slanted();
    let project = Projection::affine([1.0; 2], [0.0; 2]).unwrap();
    let snaps = |pointer: [f64; 2], settings: &SnapSettings, exclude: &[String]| {
        query_snaps(
            &d, pointer, &project, None, settings, None, exclude, None, None,
        )
        .unwrap()
    };
    let all = SnapSettings::default();
    let x_axis = SelectionRef::new("datum", SKETCH_AXES, "x_axis");
    let y_axis = SelectionRef::new("datum", SKETCH_AXES, "y_axis");
    // The origin, before the two axes that pass nearer.
    let hits = snaps([3.0, 2.0], &all, &[]);
    assert_eq!(hits[0].kind, SnapKind::Point);
    assert_eq!(hits[0].position, [0.0, 0.0]);
    assert_eq!(
        hits[0].reference,
        SelectionRef::new("datum", SKETCH_ORIGIN, "")
    );
    assert_eq!(hits[0].relation.as_deref(), Some("origin"));
    assert!(hits[0].point_id.is_none());
    assert!(snaps([3.0, 2.0], &all, &[SKETCH_ORIGIN.into()])
        .iter()
        .all(|s| s.kind != SnapKind::Point));
    // Along each axis, at the place nearest the cursor, as far out as the cursor goes.
    for (pointer, reference, expected) in [
        ([15.0, 2.0], &x_axis, [15.0, 0.0]),
        ([-1.5, -65.0], &y_axis, [0.0, -65.0]),
        ([730.0, -3.0], &x_axis, [730.0, 0.0]),
    ] {
        let hits = snaps(pointer, &all, &[]);
        assert_eq!(hits[0].kind, SnapKind::Segment, "{pointer:?}");
        assert_eq!(&hits[0].reference, reference);
        assert_eq!(hits[0].relation.as_deref(), Some("point_on_axis"));
        assert!(
            distance(hits[0].position, expected) < 1e-6,
            "{:?}",
            hits[0].position
        );
        assert!(hits[0].point_id.is_none());
    }
    // Where the slanted line crosses the X axis, before the line and before the axis.
    let hits = snaps([51.0, 1.0], &all, &[]);
    assert_eq!(hits[0].kind, SnapKind::Intersection);
    assert!(distance(hits[0].position, [50.0, 0.0]) < 1e-9);
    let pair = [
        hits[0].reference.clone(),
        hits[0].secondary_reference.clone().unwrap(),
    ];
    assert!(pair.contains(&x_axis), "{pair:?}");
    assert!(pair.contains(&SelectionRef::new("entity", "slant", "line_segment")));
    // The axes cross each other at the origin, which is the target there: no crossing.
    let hits = snaps([1.0, 1.0], &all, &[]);
    assert!(
        hits.iter().all(|s| s
            .secondary_reference
            .as_ref()
            .is_none_or(|other| other.id != SKETCH_AXES || s.reference.id != SKETCH_AXES)),
        "{hits:?}"
    );
    // Left out, the axes offer nothing: the line alone is there.
    let hits = snaps([51.0, 1.0], &all, &[SKETCH_AXES.into()]);
    assert_eq!(hits[0].kind, SnapKind::Segment);
    assert_eq!(
        hits[0].reference,
        SelectionRef::new("entity", "slant", "line_segment")
    );
    assert!(hits.iter().all(|s| s.reference.kind != "datum"), "{hits:?}");
    // In perspective the place still lies exactly on the axis.
    let project =
        Projection::new([[10.0, 1.0, 500.0], [0.0, 10.0, 500.0], [0.002, 0.001, 1.0]]).unwrap();
    let on = project.project([25.0, 0.0]).unwrap();
    let pointer = [on[0], on[1] + 2.0];
    let hits = query_snaps(
        &d,
        project.pointer_local(pointer).unwrap(),
        &project,
        Some(pointer),
        &all,
        None,
        &[],
        None,
        None,
    )
    .unwrap();
    assert_eq!(hits[0].reference, x_axis);
    assert_eq!(hits[0].position[1], 0.0);
    assert!(hits[0].distance_px <= 2.0 + 1e-9);
}
#[test]
fn a_point_at_the_origin_is_the_target_there() {
    // a stands at the origin: it is the vertex, and the origin offers no second one.
    let d = document();
    let project = Projection::affine([1.0; 2], [0.0; 2]).unwrap();
    let settings = SnapSettings {
        enabled_kinds: [SnapKind::Point].into_iter().collect(),
        ..SnapSettings::default()
    };
    let hits = query_snaps(
        &d,
        [1.0, 1.0],
        &project,
        None,
        &settings,
        None,
        &[],
        None,
        None,
    )
    .unwrap();
    assert_eq!(hits.len(), 1, "{hits:?}");
    assert_eq!(hits[0].point_id.as_deref(), Some("a"));
}
#[test]
fn an_axis_goes_to_the_grid_and_takes_a_foot_and_turns_with_the_drawing_axes() {
    let mut d = slanted();
    let project = Projection::affine([1.0; 2], [0.0; 2]).unwrap();
    let x_axis = SelectionRef::new("datum", SKETCH_AXES, "x_axis");
    let snaps = |d: &Document, pointer: [f64; 2], step: Option<f64>, anchor| {
        let settings = SnapSettings {
            grid_step: step,
            ..SnapSettings::default()
        };
        query_snaps(
            d,
            pointer,
            &project,
            None,
            &settings,
            None,
            &[],
            None,
            anchor,
        )
        .unwrap()
    };
    // With the grid on, the grid's own point along the axis: on the axis and on the grid.
    let hits = snaps(&d, [83.0, 2.0], Some(10.0), None);
    assert_eq!(hits[0].kind, SnapKind::Segment);
    assert_eq!(hits[0].reference, x_axis);
    assert_eq!(hits[0].position, [80.0, 0.0]);
    let hits = snaps(&d, [87.0, 2.0], Some(10.0), None);
    assert_eq!(hits[0].position, [90.0, 0.0]);
    // Square onto the axis from the last placed point, before the axis itself.
    let hits = snaps(&d, [71.0, -1.0], None, Some([70.0, -40.0]));
    assert_eq!(hits[0].kind, SnapKind::Perpendicular);
    assert_eq!(hits[0].reference, x_axis);
    assert_eq!(hits[0].position, [70.0, 0.0]);
    assert_eq!(hits[0].relation.as_deref(), Some("perpendicular"));
    // From a point of the axis there is no foot.
    assert!(snaps(&d, [71.0, -1.0], None, Some([70.0, 0.0]))
        .iter()
        .all(|s| s.kind != SnapKind::Perpendicular || s.reference != x_axis));
    // The axes are the drawing axes: turned with them.
    d.drawing_axis_angle = std::f64::consts::FRAC_PI_6;
    let (c, s) = (
        std::f64::consts::FRAC_PI_6.cos(),
        std::f64::consts::FRAC_PI_6.sin(),
    );
    let hits = snaps(&d, [-40.0 * c - 2.0 * s, -40.0 * s + 2.0 * c], None, None);
    assert_eq!(hits[0].kind, SnapKind::Segment);
    assert_eq!(hits[0].reference, x_axis);
    assert!(distance(hits[0].position, [-40.0 * c, -40.0 * s]) < 1e-6);
    let hits = snaps(
        &d,
        [-43.0 * c - 2.0 * s, -43.0 * s + 2.0 * c],
        Some(10.0),
        None,
    );
    assert_eq!(hits[0].reference, x_axis);
    assert!(distance(hits[0].position, [-40.0 * c, -40.0 * s]) < 1e-9);
}
#[test]
fn an_axis_ranks_with_the_guide_lines_and_before_the_grid() {
    let d = slanted();
    let project = Projection::affine([1.0; 2], [0.0; 2]).unwrap();
    let x_axis = SelectionRef::new("datum", SKETCH_AXES, "x_axis");
    let level = SelectionRef::new("datum", "drawing_axes", "horizontal");
    let plumb = SelectionRef::new("datum", "drawing_axes", "vertical");
    let snaps = |pointer: [f64; 2], step: Option<f64>, anchor: [f64; 2]| {
        let settings = SnapSettings {
            grid_step: step,
            ..SnapSettings::default()
        };
        query_snaps(
            &d,
            pointer,
            &project,
            None,
            &settings,
            None,
            &[],
            None,
            Some(anchor),
        )
        .unwrap()
    };
    // Level with a last point that stands just off the axis: its own guide holds the
    // cursor where it is the nearer line, with the axis in reach too, and the axis where
    // that is nearer.
    let hits = snaps([-60.0, 2.0], None, [-80.0, 3.0]);
    assert_eq!(hits[0].kind, SnapKind::Guide);
    assert_eq!(hits[0].reference, level);
    assert_eq!(hits[0].position, [-60.0, 3.0]);
    assert!(hits.iter().any(|s| s.reference == x_axis), "{hits:?}");
    let hits = snaps([-60.0, 1.0], None, [-80.0, 3.0]);
    assert_eq!(hits[0].reference, x_axis);
    assert!(distance(hits[0].position, [-60.0, 0.0]) < 1e-6);
    assert!(
        hits[0].position[1].is_sign_positive(),
        "{:?}",
        hits[0].position
    );
    // From the origin the origin is no target: the line would end where it starts.
    let hits = snaps([-3.0, 2.0], None, [0.0, 0.0]);
    assert!(
        hits.iter().all(|s| s.reference.id != SKETCH_ORIGIN),
        "{hits:?}"
    );
    assert!(snaps([-3.0, 2.0], None, [-80.0, 3.0])
        .iter()
        .any(|s| s.reference.id == SKETCH_ORIGIN));
    // Plumb from a point of the axis, the axis is left at once.
    let hits = snaps([-79.0, 5.0], None, [-80.0, 0.0]);
    assert_eq!(hits[0].reference, plumb);
    assert_eq!(hits[0].position, [-80.0, 5.0]);
    // And along the axis from that point the level guide is the axis: as free along it as
    // it is anywhere, with the grid on too.
    let hits = snaps([-62.4, 1.0], Some(10.0), [-80.0, 0.0]);
    assert_eq!(hits[0].reference, level);
    assert_eq!(hits[0].position, [-62.4, 0.0]);
    // In a tilted view the two measure the cursor's distance differently, the axis to its
    // nearest place on screen and the guide to the cursor's place in the plane: the guide
    // stands for the axis all the same.
    let tilted =
        Projection::new([[10.0, 1.0, 500.0], [0.0, 10.0, 500.0], [0.002, 0.001, 1.0]]).unwrap();
    let on = tilted.project([-62.4, 0.0]).unwrap();
    let pointer = [on[0] + 1.0, on[1] + 3.0];
    let local = tilted.pointer_local(pointer).unwrap();
    let hits = query_snaps(
        &d,
        local,
        &tilted,
        Some(pointer),
        &SnapSettings {
            grid_step: Some(10.0),
            ..SnapSettings::default()
        },
        None,
        &[],
        None,
        Some([-80.0, 0.0]),
    )
    .unwrap();
    assert_eq!(hits[0].reference, level, "{hits:?}");
    assert_eq!(hits[0].position, [local[0], 0.0]);
    let behind = hits.iter().position(|s| s.reference == x_axis).unwrap();
    assert!(hits[..behind].iter().all(|s| s.kind != SnapKind::Grid));
    assert!(hits[behind].distance_px < hits[0].distance_px, "{hits:?}");
    // The dashed rest of a line drawn along the axis stands for the axis too.
    let mut along = slanted();
    along.points.push(point("e", 10.0, 0.0));
    along.points.push(point("f", 20.0, 0.0));
    along
        .entities
        .push(line("base", "e", "f", "infinite_support"));
    let hits = query_snaps(
        &along,
        [-62.4, 1.0],
        &project,
        None,
        &SnapSettings {
            grid_step: Some(10.0),
            ..SnapSettings::default()
        },
        None,
        &[],
        None,
        None,
    )
    .unwrap();
    assert_eq!(hits[0].reference.id, "base", "{hits:?}");
    assert!(distance(hits[0].position, [-62.4, 0.0]) < 1e-6);
    assert!(hits.iter().any(|s| s.reference == x_axis), "{hits:?}");
    // Past a guide's reach the axis is the line there, before the grid.
    let hits = snaps([-62.4, 5.0], Some(10.0), [-80.0, 40.0]);
    assert_eq!(hits[0].kind, SnapKind::Segment);
    assert_eq!(hits[0].reference, x_axis);
    assert_eq!(hits[0].position, [-60.0, 0.0]);
    assert_eq!(hits.last().unwrap().kind, SnapKind::Grid);
}
#[test]
fn point_guides_snap_and_cross_each_other_and_edges() {
    let d = guided();
    let project = Projection::affine([1.0; 2], [0.0; 2]).unwrap();
    let only = |kinds: &[SnapKind]| SnapSettings {
        enabled_kinds: kinds.iter().copied().collect(),
        ..SnapSettings::default()
    };
    let snaps = |pointer: [f64; 2], settings: &SnapSettings, exclude: &[String]| {
        query_snaps(
            &d, pointer, &project, None, settings, None, exclude, None, None,
        )
        .unwrap()
    };
    let guides = only(&[SnapKind::Guide]);
    let hits = snaps([25.0, 20.5], &guides, &[]);
    assert_eq!(hits[0].kind, SnapKind::Guide);
    assert_eq!(
        hits[0].reference,
        SelectionRef::new("point", "b", "horizontal_guide")
    );
    assert_eq!(hits[0].relation.as_deref(), Some("point_on_guide"));
    assert!(hits[0].point_id.is_none());
    assert!((hits[0].position[0] - 25.0).abs() < 1e-6);
    assert_eq!(hits[0].position[1], 20.0);
    assert!((hits[0].distance_px - 0.5).abs() < 1e-9);
    // Moving b: c still stands at that height.
    let hits = snaps([25.0, 20.5], &guides, &["b".into()]);
    assert_eq!(
        hits[0].reference,
        SelectionRef::new("point", "c", "horizontal_guide")
    );
    // Nothing near the cursor offers nothing.
    assert!(snaps([90.0, 90.0], &guides, &[]).is_empty());
    // Where b's height meets f's x, and where g's height meets the slanted line.
    let crossings = only(&[SnapKind::Guide, SnapKind::Intersection]);
    let hits = snaps([30.4, 20.3], &crossings, &[]);
    // b's height also crosses the drawn post, at its foot: a crossing on a drawn edge comes
    // before a crossing of two guides, however much nearer that one is.
    assert_eq!(hits[0].kind, SnapKind::Intersection);
    assert!(distance(hits[0].position, [40.0, 20.0]) < 1e-9);
    assert!([
        &hits[0].reference,
        hits[0].secondary_reference.as_ref().unwrap()
    ]
    .contains(&&SelectionRef::new("entity", "post", "line_segment")));
    assert_eq!(hits[1].kind, SnapKind::Intersection);
    assert!(distance(hits[1].position, [30.0, 20.0]) < 1e-9);
    let pair = [
        hits[1].reference.clone(),
        hits[1].secondary_reference.clone().unwrap(),
    ];
    assert!(pair.contains(&SelectionRef::new("point", "b", "horizontal_guide")));
    assert!(pair.contains(&SelectionRef::new("point", "f", "vertical_guide")));
    // The sketch's Y axis is a line too and g's height crosses it, at (0, -20): that crossing
    // comes first, as one on a drawn edge does. Without the axes, the guides' own.
    let hits = snaps([-10.3, -19.6], &crossings, &[]);
    assert_eq!(hits[0].kind, SnapKind::Intersection);
    assert!(distance(hits[0].position, [0.0, -20.0]) < 1e-9);
    let hits = snaps([-10.3, -19.6], &crossings, &[SKETCH_AXES.into()]);
    assert_eq!(hits[0].kind, SnapKind::Intersection);
    assert!(distance(hits[0].position, [-10.0, -20.0]) < 1e-9);
    let pair = [
        hits[0].reference.clone(),
        hits[0].secondary_reference.clone().unwrap(),
    ];
    assert!(pair.contains(&SelectionRef::new("entity", "line", "support_line")));
    assert!(pair.contains(&SelectionRef::new("point", "g", "horizontal_guide")));
    // Guides off: their crossings go with them.
    let hits = snaps([30.4, 20.3], &only(&[SnapKind::Intersection]), &[]);
    assert!(hits.is_empty(), "{hits:?}");
    // In perspective the snap still lies exactly on the guide, nearest the cursor on screen.
    let project =
        Projection::new([[10.0, 1.0, 500.0], [0.0, 10.0, 500.0], [0.002, 0.001, 1.0]]).unwrap();
    let on = project.project([25.0, 20.0]).unwrap();
    let pointer = [on[0], on[1] + 2.0];
    let local = project.pointer_local(pointer).unwrap();
    let hits = query_snaps(
        &d,
        local,
        &project,
        Some(pointer),
        &guides,
        None,
        &[],
        None,
        None,
    )
    .unwrap();
    let hit = hits
        .iter()
        .find(|h| h.reference == SelectionRef::new("point", "b", "horizontal_guide"))
        .expect("b's guide in perspective");
    assert_eq!(hit.position[1], 20.0);
    assert!(hit.distance_px <= 2.0 + 1e-9);
}
#[test]
fn point_guides_follow_rotated_drawing_axes() {
    let mut d = guided();
    d.drawing_axis_angle = std::f64::consts::FRAC_PI_6;
    let none = BTreeSet::new();
    let guides = point_guides(&d, &d.domain, &none, &none).unwrap();
    let (c, s) = (d.drawing_axis_angle.cos(), d.drawing_axis_angle.sin());
    // Nothing lines up any more: every point has both, and the floor is no X guide.
    assert_eq!(guides.len(), 2 * d.points.len());
    for guide in &guides {
        let along = if guide.axis == "horizontal" {
            [c, s]
        } else {
            [-s, c]
        };
        let delta = [guide.end[0] - guide.start[0], guide.end[1] - guide.start[1]];
        assert!(
            (delta[0] * along[1] - delta[1] * along[0]).abs() < 1e-9,
            "{guide:?}"
        );
        let owner = d.points.iter().find(|p| p.id == guide.point_id).unwrap();
        let off = [
            owner.position[0] - guide.start[0],
            owner.position[1] - guide.start[1],
        ];
        assert!(
            (off[0] * along[1] - off[1] * along[0]).abs() < 1e-9,
            "{guide:?}"
        );
    }
}
#[test]
fn a_stretched_source_offers_nothing_but_keeps_its_points_and_their_guides() {
    // Moving e stretches the floor from e to f. f stays put, and so does its level guide,
    // which the floor's dashed support covered while the floor stood still.
    let d = guided();
    let project = Projection::affine([1.0; 2], [0.0; 2]).unwrap();
    let settings = SnapSettings {
        enabled_kinds: [
            SnapKind::Point,
            SnapKind::Segment,
            SnapKind::Support,
            SnapKind::Extension,
            SnapKind::Guide,
        ]
        .into_iter()
        .collect(),
        ..SnapSettings::default()
    };
    let snaps = |pointer: [f64; 2], exclude: &[String], stretched: &[String]| {
        query_drawn_snaps(
            &d,
            None,
            &[],
            pointer,
            &project,
            None,
            &settings,
            None,
            exclude,
            stretched,
            None,
            None,
            None,
        )
        .unwrap()
    };
    let moved = ["e".to_string()];
    let floor = ["floor".to_string()];
    let carried = ["e".to_string(), "floor".to_string()];
    let names_floor = |snap: &SnapCandidate| {
        snap.reference.id == "floor"
            || snap
                .secondary_reference
                .as_ref()
                .is_some_and(|r| r.id == "floor")
    };
    // Excluded, the floor takes f along with it.
    let hits = snaps([30.3, -49.8], &carried, &[]);
    assert!(
        hits.iter().all(|s| s.point_id.as_deref() != Some("f")),
        "{hits:?}"
    );
    // Stretched, it offers nothing, and f is a target with its guide.
    let hits = snaps([30.3, -49.8], &moved, &floor);
    assert_eq!(hits[0].kind, SnapKind::Point);
    assert_eq!(hits[0].point_id.as_deref(), Some("f"));
    let hits = snaps([50.0, -49.6], &moved, &floor);
    assert_eq!(
        hits[0].reference,
        SelectionRef::new("point", "f", "horizontal_guide")
    );
    assert!((hits[0].position[1] + 50.0).abs() < 1e-9);
    assert!(!hits.iter().any(names_floor), "{hits:?}");
    // Left as it is, the floor's own dashed line is there instead of f's guide.
    let hits = snaps([50.0, -49.6], &moved, &[]);
    assert!(names_floor(&hits[0]), "{hits:?}");
}
