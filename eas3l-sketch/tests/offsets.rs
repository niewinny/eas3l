//! Offset: a new closed curve around chosen curves or a chosen face, new vertices either side of
//! a chosen vertex.
use eas3l_model::sketch::{ConstraintKind, Entity, Model, OperationKind, Workspace};
use eas3l_sdf::field2::{Arc2, BoundaryLoop, BoundarySpan, Segment2, Span2};
use eas3l_sketch::{
    blends::corners,
    commands,
    compiler::compile_profile,
    document::{source_geometry, SourceGeometry},
    faces::profile_faces,
    interaction::{DrawingIntent, DrawingKind, DrawingPoint},
    json,
    offsets::{
        curve_frame, face_frame, offset_around, offset_chain, vertex_frame, FaceRef, GapFill,
    },
};
use serde_json::json;
use std::collections::BTreeMap;
use std::f64::consts::PI;

fn model() -> Model {
    let mut model = Model::new("sketch");
    model.document.domain.minimum = [-100.0; 2];
    model.document.domain.maximum = [100.0; 2];
    model
}
fn command(
    model: &Model,
    packet: serde_json::Value,
) -> Result<(Model, BTreeMap<String, String>), commands::CommandError> {
    let command = serde_json::from_value(packet).expect("valid command packet");
    let workspace = Workspace::default().with_sketch(model.clone(), true);
    let (next, created, _) = commands::apply_command(&workspace, &command)?;
    Ok((next.sketch(Some(model.id())).unwrap().clone(), created))
}
fn draw(
    model: &Model,
    id: &str,
    kind: DrawingKind,
    a: [f64; 2],
    b: [f64; 2],
    parameter: Option<(&str, f64)>,
    boolean: &str,
    dimensions: serde_json::Value,
) -> Model {
    let intent = DrawingIntent {
        kind,
        points: [a, b]
            .into_iter()
            .map(|position| DrawingPoint {
                position,
                point_id: None,
                snap: None,
            })
            .collect(),
        parameters: parameter
            .map(|(name, value)| vec![(name.into(), value)])
            .unwrap_or_default(),
        observed_document_id: model.id().into(),
        observed_revision: model.revision(),
    };
    command(
        model,
        json!({"kind":"APPLY_DRAWING","sketch_id":model.id(),"intent":intent,"id_base":id,"boolean":boolean,"linear":true,"side":"MIDDLE","driving_dimensions":dimensions}),
    )
    .unwrap()
    .0
}
fn plate() -> Model {
    draw(
        &model(),
        "a",
        DrawingKind::Rectangle,
        [-20., -10.],
        [20., 10.],
        None,
        "UNION",
        json!({}),
    )
}
fn edges(model: &Model) -> Vec<String> {
    model
        .document
        .entities
        .iter()
        .map(|e| e.id().to_string())
        .collect()
}
fn area(model: &Model) -> f64 {
    compile_profile(model, None).unwrap().region.unwrap().area()
}
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}
fn new_entities<'a>(before: &Model, after: &'a Model) -> Vec<&'a Entity> {
    after
        .document
        .entities
        .iter()
        .filter(|e| before.document.entity(e.id()).is_none())
        .collect()
}
fn offset_curves(
    model: &Model,
    sources: &[String],
    distance: f64,
    both: bool,
    gap: &str,
    exact: bool,
) -> Result<(Model, BTreeMap<String, String>), commands::CommandError> {
    command(
        model,
        json!({"kind":"OFFSET_CURVES","sketch_id":model.id(),"sources":sources,"distance":distance,"both_sides":both,"gap_fill":gap,"id_base":"off","exact":exact}),
    )
}
/// The new curves' points, as a sorted list of rounded coordinates.
fn new_points(before: &Model, after: &Model) -> Vec<[i64; 2]> {
    let mut points: Vec<[i64; 2]> = after
        .document
        .points
        .iter()
        .filter(|p| before.document.point(&p.id).is_none() && p.role != "implicit_center")
        .map(|p| {
            [
                (p.position[0] * 1e6).round() as i64,
                (p.position[1] * 1e6).round() as i64,
            ]
        })
        .collect();
    points.sort();
    points
}
fn corner_set(points: &[[f64; 2]]) -> Vec<[i64; 2]> {
    let mut out: Vec<[i64; 2]> = points
        .iter()
        .map(|p| [(p[0] * 1e6).round() as i64, (p[1] * 1e6).round() as i64])
        .collect();
    out.sort();
    out
}

#[test]
fn natural_curves_around_a_rectangle_are_a_larger_rectangle_beside_it() {
    let plate = plate();
    let (after, created) =
        offset_curves(&plate, &edges(&plate), 5.0, false, "NATURAL", true).unwrap();
    let made = new_entities(&plate, &after);
    assert_eq!(made.len(), 4);
    assert!(made.iter().all(
        |e| matches!(e, Entity::Line { extension, construction: false, .. } if extension == "none")
    ));
    assert_eq!(
        new_points(&plate, &after),
        corner_set(&[[-25., -15.], [25., -15.], [25., 15.], [-25., 15.]])
    );
    // A closed chain stays closed: four lines on four points.
    assert_eq!(after.document.points.len(), plate.document.points.len() + 4);
    // The rectangle and its shape are as they were; the new curves are plain.
    assert_eq!(&after.document.entities[..4], &plate.document.entities[..]);
    assert_eq!(after.operations, plate.operations);
    assert_eq!(after.constraints, plate.constraints);
    assert!(close(area(&after), 800.0));
    assert_eq!(created["offset_distance"], "5.0");
    assert_eq!(
        created.keys().filter(|k| k.starts_with("entity:")).count(),
        4
    );
}

#[test]
fn round_fill_puts_an_arc_about_each_corner_and_linear_a_line() {
    let plate = plate();
    let (round, _) = offset_curves(&plate, &edges(&plate), 5.0, false, "ROUND", true).unwrap();
    let made = new_entities(&plate, &round);
    assert_eq!(made.len(), 8);
    let arcs: Vec<_> = made
        .iter()
        .filter_map(
            |e| match source_geometry(&round.document, e.id()).unwrap() {
                SourceGeometry::Arc(arc) => Some(arc),
                _ => None,
            },
        )
        .collect();
    assert_eq!(arcs.len(), 4);
    for arc in arcs {
        assert!(close(arc.radius(), 5.0) && close(arc.sweep().abs(), PI / 2.0));
        assert!(close(arc.center[0].abs(), 20.0) && close(arc.center[1].abs(), 10.0));
    }
    let (linear, _) = offset_curves(&plate, &edges(&plate), 5.0, false, "LINEAR", true).unwrap();
    let made = new_entities(&plate, &linear);
    assert_eq!(made.len(), 8);
    assert!(made.iter().all(|e| matches!(e, Entity::Line { .. })));
}

#[test]
fn both_sides_make_a_curve_inside_and_one_outside() {
    let plate = plate();
    let (after, _) = offset_curves(&plate, &edges(&plate), 5.0, true, "NATURAL", true).unwrap();
    assert_eq!(new_entities(&plate, &after).len(), 8);
    assert_eq!(
        new_points(&plate, &after),
        corner_set(&[
            [-25., -15.],
            [25., -15.],
            [25., 15.],
            [-25., 15.],
            [-15., -5.],
            [15., -5.],
            [15., 5.],
            [-15., 5.],
        ])
    );
}

/// Two lines end to end: along x from the origin, then up.
fn corner_chain() -> Model {
    let first = draw(
        &model(),
        "l1",
        DrawingKind::Line,
        [0., 0.],
        [10., 0.],
        None,
        "UNION",
        json!({}),
    );
    let end = first
        .document
        .points
        .iter()
        .find(|p| p.position == [10., 0.])
        .unwrap()
        .id
        .clone();
    let intent = DrawingIntent {
        kind: DrawingKind::Line,
        points: vec![
            DrawingPoint {
                position: [10., 0.],
                point_id: Some(end),
                snap: None,
            },
            DrawingPoint {
                position: [10., 10.],
                point_id: None,
                snap: None,
            },
        ],
        parameters: vec![],
        observed_document_id: first.id().into(),
        observed_revision: first.revision(),
    };
    command(
        &first,
        json!({"kind":"APPLY_DRAWING","sketch_id":"sketch","intent":intent,"id_base":"l2","boolean":"UNION","linear":true,"side":"MIDDLE"}),
    )
    .unwrap()
    .0
}

#[test]
fn an_open_chain_gets_one_closed_curve_around_it_its_ends_shaped_by_the_gap_fill() {
    let chain = corner_chain();
    let ids = edges(&chain);
    // The handle stands on the first chosen line, to its right: the right of +x is -y.
    let (anchor, normal) = curve_frame(&chain, &ids).unwrap().unwrap();
    assert!(close(anchor[0], 5.0) && close(anchor[1], 0.0));
    assert!(close(normal[0], 0.0) && close(normal[1], -1.0));
    // Linear: a line across the outer corner, and one straight across at each end.
    let (linear, created) = offset_curves(&chain, &ids, 2.0, false, "LINEAR", true).unwrap();
    let made = new_entities(&chain, &linear);
    assert_eq!(made.len(), 7);
    assert!(made.iter().all(
        |e| matches!(e, Entity::Line { extension, construction: false, .. } if extension == "none")
    ));
    assert_eq!(
        new_points(&chain, &linear),
        corner_set(&[
            [0., -2.],
            [10., -2.],
            [12., 0.],
            [12., 10.],
            [8., 10.],
            [8., 2.],
            [0., 2.],
        ])
    );
    // One closed curve: as many points as lines. The chain itself stays as drawn.
    assert_eq!(
        linear.document.points.len(),
        chain.document.points.len() + 7
    );
    assert_eq!(&linear.document.entities[..2], &chain.document.entities[..]);
    assert_eq!(created["offset_distance"], "2.0");
    // Natural: the chain carried on by the distance past each end, the corner met.
    let (natural, _) = offset_curves(&chain, &ids, 2.0, false, "NATURAL", true).unwrap();
    assert_eq!(new_entities(&chain, &natural).len(), 6);
    assert_eq!(
        new_points(&chain, &natural),
        corner_set(&[
            [-2., -2.],
            [12., -2.],
            [12., 12.],
            [8., 12.],
            [8., 2.],
            [-2., 2.],
        ])
    );
    // Round: a quarter arc about the outer corner and a half circle, two arcs, about each end.
    let (round, _) = offset_curves(&chain, &ids, 2.0, false, "ROUND", true).unwrap();
    let made = new_entities(&chain, &round);
    assert_eq!(made.len(), 9);
    let arcs: Vec<_> = made
        .iter()
        .filter_map(
            |e| match source_geometry(&round.document, e.id()).unwrap() {
                SourceGeometry::Arc(arc) => Some(arc),
                _ => None,
            },
        )
        .collect();
    assert_eq!(arcs.len(), 5);
    assert!(arcs
        .iter()
        .all(|arc| close(arc.radius(), 2.0) && close(arc.sweep().abs(), PI / 2.0)));
    // An open chain has no inside: a negative distance, or both sides, make the same one curve.
    let (inward, created) = offset_curves(&chain, &ids, -2.0, true, "LINEAR", true).unwrap();
    assert_eq!(new_points(&chain, &inward), new_points(&chain, &linear));
    assert_eq!(created["offset_distance"], "-2.0");
    // Chosen the other way round, the second line leads: its right is +x.
    let reversed = vec![ids[1].clone(), ids[0].clone()];
    let (_, normal) = curve_frame(&chain, &reversed).unwrap().unwrap();
    assert!(close(normal[0], 1.0) && close(normal[1], 0.0));
    // The inside of the corner has room only up to the lines' own length.
    let refused = offset_curves(&chain, &ids, 11.0, false, "LINEAR", true).unwrap_err();
    assert_eq!(refused.error.code, "OFFSET_TOO_LARGE");
}

fn outline_area(spans: &[Span2]) -> f64 {
    BoundaryLoop::new(
        spans
            .iter()
            .map(|span| BoundarySpan::new(None, "test".into(), *span, 0.0, 1.0).unwrap())
            .collect(),
    )
    .unwrap()
    .signed_area()
}

#[test]
fn the_curve_around_a_line_or_an_arc_has_the_area_its_ends_give_it() {
    let straight = [Span2::Line(Segment2::new([0., 0.], [10., 0.]).unwrap())];
    let around = |spans: &[Span2], gap| offset_around(spans, 2.0, gap).unwrap().unwrap();
    // A slot: two lines and two half circles, each of two arcs.
    let slot = around(&straight, GapFill::Round);
    assert_eq!(slot.len(), 6);
    assert!(close(outline_area(&slot), 40.0 + PI * 4.0));
    let flat = around(&straight, GapFill::Linear);
    assert_eq!(flat.len(), 4);
    assert!(close(outline_area(&flat), 40.0));
    let carried = around(&straight, GapFill::Natural);
    assert_eq!(carried.len(), 4);
    assert!(close(outline_area(&carried), 56.0));
    // A quarter circle of radius 10: a band between radius 8 and 12, a natural end carried on
    // along the circle by the distance, 0.2 of a radian at each end.
    let bend = [Span2::Arc(
        Arc2::new([10., 0.], [0., 10.], [0., 0.], false).unwrap(),
    )];
    assert!(close(
        outline_area(&around(&bend, GapFill::Linear)),
        40.0 * PI / 2.0
    ));
    assert!(close(
        outline_area(&around(&bend, GapFill::Round)),
        40.0 * PI / 2.0 + PI * 4.0
    ));
    assert!(close(
        outline_area(&around(&bend, GapFill::Natural)),
        40.0 * (PI / 2.0 + 0.4)
    ));
    // No room: the inner side of the bend shrinks to nothing at its radius.
    assert!(offset_around(&bend, 10.0, GapFill::Round)
        .unwrap()
        .is_none());
    assert!(offset_around(&straight, 0.0, GapFill::Round)
        .unwrap()
        .is_none());
}

#[test]
fn a_circle_offsets_to_a_circle_and_one_too_far_in_is_refused_or_stops_short() {
    let disc = draw(
        &model(),
        "c",
        DrawingKind::Circle,
        [0., 0.],
        [10., 0.],
        Some(("radius", 10.0)),
        "UNION",
        json!({}),
    );
    let id = edges(&disc);
    let (both, _) = offset_curves(&disc, &id, 3.0, true, "ROUND", true).unwrap();
    let mut radii: Vec<f64> = new_entities(&disc, &both)
        .iter()
        .map(|e| match e {
            Entity::Circle { radius, .. } => *radius,
            other => panic!("a circle offsets to a circle: {other:?}"),
        })
        .collect();
    radii.sort_by(f64::total_cmp);
    assert_eq!(radii, vec![7.0, 13.0]);
    let refused = offset_curves(&disc, &id, -12.0, false, "ROUND", true).unwrap_err();
    assert_eq!(refused.error.code, "OFFSET_TOO_LARGE");
    let (stopped, created) = offset_curves(&disc, &id, -12.0, false, "ROUND", false).unwrap();
    let used: f64 = created["offset_distance"].parse().unwrap();
    assert!(used > -10.0 && used < -9.99, "{used}");
    assert_eq!(new_entities(&disc, &stopped).len(), 1);
}

#[test]
fn too_far_into_a_rectangle_is_refused_or_stops_short() {
    let plate = plate();
    let refused = offset_curves(&plate, &edges(&plate), -12.0, false, "NATURAL", true).unwrap_err();
    assert_eq!(refused.error.code, "OFFSET_TOO_LARGE");
    let (_, created) =
        offset_curves(&plate, &edges(&plate), -12.0, false, "NATURAL", false).unwrap();
    let used: f64 = created["offset_distance"].parse().unwrap();
    assert!(used > -10.0 && used < -9.99, "{used}");
    // A zero distance changes nothing.
    let (same, _) = offset_curves(&plate, &edges(&plate), 0.0, false, "ROUND", true).unwrap();
    assert_eq!(same, plate);
}

#[test]
fn a_chain_offset_rounds_and_extends_as_asked() {
    let square: Vec<Span2> = [[0., 0.], [10., 0.], [10., 10.], [0., 10.]]
        .iter()
        .zip([[10., 0.], [10., 10.], [0., 10.], [0., 0.]].iter())
        .map(|(a, b)| Span2::Line(Segment2::new(*a, *b).unwrap()))
        .collect();
    let natural = offset_chain(&square, true, 1.0, GapFill::Natural)
        .unwrap()
        .unwrap();
    assert_eq!(natural.len(), 4);
    let round = offset_chain(&square, true, 1.0, GapFill::Round)
        .unwrap()
        .unwrap();
    assert_eq!(round.len(), 8);
    let inward = offset_chain(&square, true, -5.1, GapFill::Natural).unwrap();
    assert!(inward.is_none());
}

fn faces(model: &Model) -> Vec<FaceRef> {
    let profile = compile_profile(model, None).unwrap();
    profile_faces(&profile)
        .unwrap()
        .into_iter()
        .map(|face| FaceRef {
            operation_id: profile.output_id.clone(),
            key: face.key,
        })
        .collect()
}
fn offset_faces(
    model: &Model,
    faces: &[FaceRef],
    distance: f64,
    gap: &str,
    exact: bool,
) -> Result<(Model, BTreeMap<String, String>), commands::CommandError> {
    command(
        model,
        json!({"kind":"OFFSET_FACES","sketch_id":model.id(),"faces":faces,"distance":distance,"gap_fill":gap,"id_base":"grow","exact":exact}),
    )
}

#[test]
fn a_face_gets_a_closed_curve_around_it_and_stays_as_it_is() {
    let plate = plate();
    let found = faces(&plate);
    assert_eq!(found.len(), 1);
    let (frame_anchor, frame_normal) = face_frame(&plate, &found[0]).unwrap().unwrap();
    // The longest edge's middle, the way out of the plate.
    assert!(close(frame_anchor[0], 0.0) && close(frame_anchor[1].abs(), 10.0));
    assert!(close(frame_normal[1], frame_anchor[1].signum()));
    let (around, created) = offset_faces(&plate, &found, 5.0, "ROUND", true).unwrap();
    // Four lines and four corner arcs, plain curves: no face, no Boolean, the same output.
    assert_eq!(new_entities(&plate, &around).len(), 8);
    assert_eq!(
        created.keys().filter(|k| k.starts_with("entity:")).count(),
        8
    );
    assert!(!created.keys().any(|k| k.starts_with("face:")));
    assert_eq!(around.operations, plate.operations);
    assert_eq!(around.tape, plate.tape);
    assert_eq!(&around.document.entities[..4], &plate.document.entities[..]);
    assert!(close(area(&around), 800.0));
    // A negative distance draws it inside the face.
    let (inside, _) = offset_faces(&plate, &found, -5.0, "NATURAL", true).unwrap();
    assert_eq!(
        new_points(&plate, &inside),
        corner_set(&[[-15., -5.], [15., -5.], [15., 5.], [-15., 5.]])
    );
    assert!(close(area(&inside), 800.0));
}

#[test]
fn a_face_with_a_hole_takes_its_hole_along() {
    let plate = plate();
    let holed = draw(
        &plate,
        "h",
        DrawingKind::Circle,
        [0., 0.],
        [5., 0.],
        Some(("radius", 5.0)),
        "DIFFERENCE",
        json!({}),
    );
    let found = faces(&holed);
    let (around, _) = offset_faces(&holed, &found, 2.0, "ROUND", true).unwrap();
    // The outline out by 2 with round corners, and the hole closed in to one circle of radius 3.
    let made = new_entities(&holed, &around);
    assert_eq!(made.len(), 9);
    let circles: Vec<f64> = made
        .iter()
        .filter_map(|e| match e {
            Entity::Circle { radius, .. } => Some(*radius),
            _ => None,
        })
        .collect();
    assert_eq!(circles.len(), 1);
    assert!(close(circles[0], 3.0));
    assert!(close(area(&around), area(&holed)));
    // A hole cannot grow past its face.
    let refused = offset_faces(&holed, &found, -6.0, "ROUND", true).unwrap_err();
    assert_eq!(refused.error.code, "OFFSET_TOO_LARGE");
}

#[test]
fn a_smooth_face_has_no_outline_to_offset() {
    let mut smooth = plate();
    let disc = draw(
        &smooth,
        "c",
        DrawingKind::Circle,
        [20., 0.],
        [25., 0.],
        Some(("radius", 5.0)),
        "UNION",
        json!({}),
    );
    smooth = disc;
    let entry = smooth
        .tape
        .as_ref()
        .unwrap()
        .entries
        .last()
        .unwrap()
        .id
        .clone();
    let (smooth, _) = command(
        &smooth,
        json!({"kind":"CHANGE_TAPE_ENTRY","sketch_id":"sketch","entry_id":entry,"boolean":"SMOOTH_UNION","blend_width":2.0}),
    )
    .unwrap();
    let face = FaceRef {
        operation_id: smooth.output_id.clone().unwrap(),
        key: eas3l_sketch::faces::SMOOTH_FACE.into(),
    };
    let refused = offset_faces(&smooth, &[face], 2.0, "ROUND", true).unwrap_err();
    assert_eq!(refused.error.code, "OFFSET_SMOOTH_FACE");
}

fn offset_vertices(
    model: &Model,
    points: &[String],
    distance: f64,
    exact: bool,
) -> Result<(Model, BTreeMap<String, String>), commands::CommandError> {
    command(
        model,
        json!({"kind":"OFFSET_VERTICES","sketch_id":model.id(),"points":points,"distance":distance,"id_base":"cut","exact":exact}),
    )
}
fn corner_id(model: &Model, at: [f64; 2]) -> String {
    model
        .document
        .points
        .iter()
        .find(|p| p.position == at)
        .unwrap()
        .id
        .clone()
}

#[test]
fn a_vertex_offset_splits_both_edges_and_changes_no_shape() {
    let plate = draw(
        &model(),
        "a",
        DrawingKind::Rectangle,
        [-20., -10.],
        [20., 10.],
        None,
        "UNION",
        json!({"width": 40.0, "height": 20.0}),
    );
    let corner = corner_id(&plate, [-20., -10.]);
    // The handle stands on the vertex and drags along one of its edges.
    let (anchor, way) = vertex_frame(&plate, std::slice::from_ref(&corner))
        .unwrap()
        .unwrap();
    assert_eq!(anchor, [-20., -10.]);
    assert!(close(way[0].abs() + way[1].abs(), 1.0) && way[0] >= 0.0 && way[1] >= 0.0);
    let (cut, created) = offset_vertices(&plate, std::slice::from_ref(&corner), 3.0, true).unwrap();
    assert_eq!(cut.document.entities.len(), 6);
    let mut made: Vec<[f64; 2]> = created
        .iter()
        .filter(|(k, _)| k.starts_with("point:"))
        .map(|(_, id)| cut.document.point(id).unwrap().position)
        .collect();
    made.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(made.len(), 2);
    assert!(close(made[0][0], -20.0) && close(made[0][1], -7.0));
    assert!(close(made[1][0], -17.0) && close(made[1][1], -10.0));
    // Every old point stays put and the shape is the same rectangle, its ring six lines long.
    for point in &plate.document.points {
        assert_eq!(
            cut.document.point(&point.id).unwrap().position,
            point.position
        );
    }
    assert!(close(area(&cut), 800.0));
    let ring = cut
        .operations
        .iter()
        .find(|op| op.kind == OperationKind::Path)
        .unwrap();
    assert_eq!(ring.rings[0].len(), 6);
    // The width dimension now spans the edge's two old ends.
    let width = cut
        .constraints
        .iter()
        .find(|c| c.id.ends_with("dimension:width"))
        .unwrap();
    assert_eq!(width.kind, ConstraintKind::Distance);
    assert_eq!(width.value, Some(40.0));
    // The left edge is 20 long: a cut that far has no room, a pointer stops short of it.
    let refused = offset_vertices(&plate, std::slice::from_ref(&corner), 20.0, true).unwrap_err();
    assert_eq!(refused.error.code, "OFFSET_TOO_LARGE");
    let (_, created) = offset_vertices(&plate, &[corner], 25.0, false).unwrap();
    let used: f64 = created["offset_distance"].parse().unwrap();
    assert!(used < 20.0 && used > 19.99, "{used}");
}

#[test]
fn a_blend_on_the_split_corner_stays_on_it() {
    let plate = plate();
    let profile = compile_profile(&plate, None).unwrap();
    let found = corners(profile.sharp_region.as_ref().unwrap(), &plate.blends).unwrap();
    let corner = found
        .iter()
        .find(|c| close(c.position[0], -20.0) && close(c.position[1], -10.0))
        .unwrap();
    let (blended, _) = command(
        &plate,
        json!({"kind":"SET_BLENDS","sketch_id":"sketch","corners":[corner.key],"radius":2.0,"id_base":"b","exact":true}),
    )
    .unwrap();
    let point = corner_id(&blended, [-20., -10.]);
    let (cut, _) = offset_vertices(&blended, &[point], 5.0, true).unwrap();
    let profile = compile_profile(&cut, None).unwrap();
    let states: Vec<String> = corners(profile.sharp_region.as_ref().unwrap(), &cut.blends)
        .unwrap()
        .into_iter()
        .map(|c| c.state)
        .collect();
    assert!(states.contains(&"BLENDED".to_string()), "{states:?}");
    assert!(close(area(&cut), area(&blended)));
}

#[test]
fn a_filled_curve_around_a_line_can_be_dragged_past_the_domain() {
    // A line, the closed curve around it, and that curve filled: a reported sketch.
    let line = draw(
        &model(),
        "l",
        DrawingKind::Line,
        [0., 0.],
        [10., 0.],
        None,
        "UNION",
        json!({}),
    );
    let (slot, _) = offset_curves(&line, &edges(&line), 2.0, false, "ROUND", true).unwrap();
    let (filled, _) = command(
        &slot,
        json!({"kind":"CHOOSE_REGION","sketch_id":"sketch","point":[5., 1.],"id_base":"fill","boolean":"UNION"}),
    )
    .unwrap();
    assert!(close(area(&filled), 40.0 + PI * 4.0));
    // The cap about the line's far end: its two quarter arcs.
    let cap: Vec<String> = filled
        .document
        .entities
        .iter()
        .filter(|e| {
            matches!(source_geometry(&filled.document, e.id()).unwrap(),
                SourceGeometry::Arc(arc) if close(arc.center[0], 10.0))
        })
        .map(|e| e.id().to_string())
        .collect();
    assert_eq!(cap.len(), 2);
    // The domain reaches 100: the cap dragged 200 further leaves it. The region is still the
    // one its six curves bound, and the domain only clips what is drawn of it.
    let (dragged, _) = command(
        &filled,
        json!({"kind":"TRANSFORM_SOURCES","sketch_id":"sketch","references":cap,"translation":[200., 0.],"angle":0.0,"scale":1.0,"pivot":[0., 0.],"exact":false}),
    )
    .unwrap();
    assert!(close(area(&dragged), 4.0 * 100.0 + PI * 2.0));
    let (fitted, _) = command(&dragged, json!({"kind":"FIT_DOMAIN","sketch_id":"sketch"})).unwrap();
    assert!(fitted.document.domain.maximum[0] > 212.0);
    assert!(close(area(&fitted), 4.0 * 210.0 + PI * 4.0));
    // A region really gone is still refused: the far cap dragged back through the near one
    // turns the outline inside out.
    let refused = command(
        &filled,
        json!({"kind":"TRANSFORM_SOURCES","sketch_id":"sketch","references":cap,"translation":[-30., 0.],"angle":0.0,"scale":1.0,"pivot":[0., 0.],"exact":false}),
    );
    assert!(refused.is_err());
}

#[test]
fn a_sketch_saved_with_the_retired_edge_offsets_still_loads() {
    let plate = plate();
    let mut text: serde_json::Value =
        serde_json::from_str(&json::to_json(&plate).unwrap()).unwrap();
    text["version"] = json!(4);
    text["offsets"] = json!([{"id":"o","sources":["a:edge0"],"distance":5.0,"cap":"ROUND"}]);
    let loaded: Model = json::from_json(&text.to_string()).unwrap();
    eas3l_sketch::document::validate_model(&loaded).unwrap();
    assert!(close(area(&loaded), 800.0));
    assert!(!json::to_json(&loaded).unwrap().contains("offsets"));
}
