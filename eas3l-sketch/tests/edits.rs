//! Delete and Duplicate: geometry removed with what stands on it, or copied with it.
use eas3l_model::sketch::{Entity, Model, OperationKind, Workspace};
use eas3l_sketch::{
    blends::corners,
    commands,
    compiler::compile_profile,
    interaction::{DrawingIntent, DrawingKind, DrawingPoint},
};
use serde_json::json;
use std::collections::BTreeMap;
use std::f64::consts::PI;

fn model() -> Model {
    let mut model = Model::new("sketch");
    model.document.domain.minimum = [-200.0; 2];
    model.document.domain.maximum = [200.0; 2];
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
#[allow(clippy::too_many_arguments)]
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
/// A 40 by 20 rectangle about the origin, its width and height held.
fn plate() -> Model {
    draw(
        &model(),
        "a",
        DrawingKind::Rectangle,
        [-20., -10.],
        [20., 10.],
        None,
        "UNION",
        json!({"width": 40.0, "height": 20.0}),
    )
}
/// The plate with a round hole of radius 5 cut in its middle.
fn holed() -> Model {
    draw(
        &plate(),
        "h",
        DrawingKind::Circle,
        [0., 0.],
        [5., 0.],
        Some(("radius", 5.0)),
        "DIFFERENCE",
        json!({}),
    )
}
fn area(model: &Model) -> f64 {
    compile_profile(model, None).unwrap().region.unwrap().area()
}
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}
fn delete(
    model: &Model,
    points: &[String],
    sources: &[String],
    operations: &[String],
) -> Result<Model, commands::CommandError> {
    command(
        model,
        json!({"kind":"DELETE_SOURCES","sketch_id":model.id(),"points":points,"sources":sources,"operations":operations}),
    )
    .map(|(model, _)| model)
}
fn duplicate(
    model: &Model,
    sources: &[String],
    operations: &[String],
) -> Result<(Model, BTreeMap<String, String>), commands::CommandError> {
    command(
        model,
        json!({"kind":"DUPLICATE_SOURCES","sketch_id":model.id(),"sources":sources,"operations":operations,"id_base":"copy"}),
    )
}
fn moved(model: &Model, references: &[String], by: [f64; 2]) -> Model {
    command(
        model,
        json!({"kind":"TRANSFORM_SOURCES","sketch_id":model.id(),"references":references,"translation":by,"angle":0.0,"scale":1.0,"pivot":[0., 0.],"exact":false}),
    )
    .unwrap()
    .0
}
fn shape(model: &Model, kind: OperationKind) -> String {
    model
        .operations
        .iter()
        .find(|op| op.kind == kind)
        .unwrap()
        .id
        .clone()
}
fn point_at(model: &Model, at: [f64; 2]) -> String {
    model
        .document
        .points
        .iter()
        .find(|p| p.position == at)
        .unwrap()
        .id
        .clone()
}
/// The copies named in `created`, of the originals in `ids`.
fn copies(created: &BTreeMap<String, String>, ids: &[String]) -> Vec<String> {
    ids.iter()
        .map(|id| created[&format!("copy:{id}")].clone())
        .collect()
}
fn edge_ids(model: &Model) -> Vec<String> {
    model
        .document
        .entities
        .iter()
        .filter(|e| matches!(e, Entity::Line { .. }))
        .map(|e| e.id().to_string())
        .collect()
}

#[test]
fn a_deleted_face_takes_its_fill_its_outline_its_points_and_its_dimensions() {
    let plate = plate();
    assert!(!plate.constraints.is_empty());
    let gone = delete(&plate, &[], &[], &[shape(&plate, OperationKind::Path)]).unwrap();
    assert!(gone.document.entities.is_empty());
    assert!(gone.document.points.is_empty());
    assert!(gone.operations.is_empty());
    assert!(gone.constraints.is_empty());
    assert_eq!(gone.output_id, None);
    assert!(gone.tape.as_ref().unwrap().entries.is_empty());
    eas3l_sketch::document::validate_model(&gone).unwrap();
}

#[test]
fn a_deleted_face_leaves_the_shapes_beside_it_as_they_were() {
    let holed = holed();
    assert!(close(area(&holed), 800.0 - PI * 25.0));
    // The hole deleted: the plate is whole again, its own curves and dimensions untouched.
    let filled = delete(&holed, &[], &[], &[shape(&holed, OperationKind::Circle)]).unwrap();
    assert!(close(area(&filled), 800.0));
    assert_eq!(filled.document.entities.len(), 4);
    assert_eq!(filled.constraints, plate().constraints);
    // The plate deleted: the hole's circle stays, now the only shape, cutting nothing.
    let alone = delete(&holed, &[], &[], &[shape(&holed, OperationKind::Path)]).unwrap();
    assert_eq!(alone.document.entities.len(), 1);
    assert_eq!(
        alone
            .operations
            .iter()
            .filter(|op| op.kind.is_leaf())
            .count(),
        1
    );
    assert!(close(area(&alone), PI * 25.0));
}

#[test]
fn a_deleted_edge_takes_the_face_it_bounds_and_leaves_the_other_edges_loose() {
    let plate = plate();
    let edges = edge_ids(&plate);
    let open = delete(&plate, &[], std::slice::from_ref(&edges[0]), &[]).unwrap();
    // Three lines on the four corners: no face, no output, and each line listed as a loose one.
    assert_eq!(edge_ids(&open), edges[1..].to_vec());
    assert_eq!(open.document.points.len(), 4);
    assert_eq!(open.output_id, None);
    assert!(open.operations.is_empty());
    let entries = &open.tape.as_ref().unwrap().entries;
    assert_eq!(entries.len(), 3);
    assert!(entries
        .iter()
        .all(|e| e.operation_id.is_none() && e.kind == "LINE"));
    // What held the deleted edge is gone; what held the others stays.
    assert!(open
        .constraints
        .iter()
        .all(|c| !c.references.contains(&edges[0])));
    assert!(open.constraints.len() < plate.constraints.len());
    assert!(!open.constraints.is_empty());
}

#[test]
fn a_deleted_vertex_takes_the_edges_that_end_at_it() {
    let plate = plate();
    let corner = point_at(&plate, [-20., -10.]);
    let cut = delete(&plate, std::slice::from_ref(&corner), &[], &[]).unwrap();
    assert_eq!(cut.document.entities.len(), 2);
    assert_eq!(cut.document.points.len(), 3);
    assert!(cut.document.point(&corner).is_none());
    assert_eq!(cut.output_id, None);
    // All four corners take everything.
    let all: Vec<String> = plate.document.points.iter().map(|p| p.id.clone()).collect();
    let none = delete(&plate, &all, &[], &[]).unwrap();
    assert!(none.document.entities.is_empty() && none.document.points.is_empty());
}

#[test]
fn a_blend_goes_with_an_edge_of_its_corner() {
    let plate = plate();
    let profile = compile_profile(&plate, None).unwrap();
    let found = corners(profile.sharp_region.as_ref().unwrap(), &plate.blends).unwrap();
    let keys: Vec<_> = found.iter().map(|c| &c.key).collect();
    let (rounded, _) = command(
        &plate,
        json!({"kind":"SET_BLENDS","sketch_id":"sketch","corners":keys,"radius":2.0,"id_base":"b","exact":true}),
    )
    .unwrap();
    assert_eq!(rounded.blends.len(), 4);
    let edge = rounded.blends[0].corner.sides[0].source.clone();
    let open = delete(&rounded, &[], std::slice::from_ref(&edge), &[]).unwrap();
    // An edge is a side of two corners.
    assert_eq!(open.blends.len(), 2);
    assert!(open
        .blends
        .iter()
        .all(|b| b.corner.sides.iter().all(|s| s.source != edge)));
}

/// A line, the closed curve around it, and that curve filled.
fn filled_slot() -> Model {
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
    let (slot, _) = command(
        &line,
        json!({"kind":"OFFSET_CURVES","sketch_id":"sketch","sources":edge_ids(&line),"distance":2.0,"gap_fill":"ROUND","id_base":"off"}),
    )
    .unwrap();
    command(
        &slot,
        json!({"kind":"CHOOSE_REGION","sketch_id":"sketch","point":[5., 1.],"id_base":"fill","boolean":"UNION"}),
    )
    .unwrap()
    .0
}

#[test]
fn a_fill_keeps_its_cell_without_a_curve_that_only_stood_in_its_scope() {
    let slot = filled_slot();
    let fill = shape(&slot, OperationKind::Pick);
    assert_eq!(slot.operation(&fill).unwrap().sources.len(), 7);
    // The line inside the slot bounds nothing: deleted, the fill stays as it was.
    let line = edge_ids(&slot)[0].clone();
    let without = delete(&slot, &[], std::slice::from_ref(&line), &[]).unwrap();
    assert_eq!(without.operation(&fill).unwrap().sources.len(), 6);
    assert!(close(area(&without), 40.0 + PI * 4.0));
    // The fill deleted: its six curves go with it, and the line, which it never bounded, stays.
    let emptied = delete(&slot, &[], &[], std::slice::from_ref(&fill)).unwrap();
    assert_eq!(emptied.document.entities.len(), 1);
    assert_eq!(emptied.document.entities[0].id(), line);
    assert_eq!(emptied.output_id, None);
    // One of the six deleted: the fill goes, the other five stay as loose curves.
    let arc = slot
        .document
        .entities
        .iter()
        .find(|e| matches!(e, Entity::Arc { .. }))
        .unwrap()
        .id()
        .to_string();
    let broken = delete(&slot, &[], std::slice::from_ref(&arc), &[]).unwrap();
    assert_eq!(broken.document.entities.len(), 6);
    assert!(broken.operations.is_empty());
}

#[test]
fn nothing_named_or_a_missing_name_is_refused() {
    let plate = plate();
    let refused = delete(&plate, &[], &[], &[]).unwrap_err();
    assert_eq!(refused.error.code, "INVALID_DELETE");
    let refused = delete(&plate, &[], &["nope".into()], &[]).unwrap_err();
    assert_eq!(refused.error.code, "MISSING_SOURCE");
    let refused = duplicate(&plate, &[], &[]).unwrap_err();
    assert_eq!(refused.error.code, "INVALID_DUPLICATE");
    // A Boolean is not a shape to name: the tape's own output here.
    let output = plate.output_id.clone().unwrap();
    let refused = duplicate(&plate, &[], &[output]).unwrap_err();
    assert_eq!(refused.error.code, "INVALID_SHAPE");
}

#[test]
fn a_duplicated_face_is_a_shape_of_its_own_that_moves_away() {
    let plate = plate();
    let face = shape(&plate, OperationKind::Path);
    let (both, created) = duplicate(&plate, &[], std::slice::from_ref(&face)).unwrap();
    // Four new lines on four new points, a new face at the end of the tape, joined as the
    // original is; the copy lies on the original, so the output is the same rectangle.
    assert_eq!(both.document.entities.len(), 8);
    assert_eq!(both.document.points.len(), 8);
    assert_eq!(&both.document.entities[..4], &plate.document.entities[..]);
    let copy = both.operation(&created[&format!("copy:{face}")]).unwrap();
    assert_eq!(copy.kind, OperationKind::Path);
    assert_eq!(copy.rings[0].len(), 4);
    let entries = &both.tape.as_ref().unwrap().entries;
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[1].operation_id.as_deref(), Some(copy.id.as_str()));
    assert_eq!(entries[1].boolean, "UNION");
    assert!(close(area(&both), 800.0));
    // Its dimensions and relations came along: as many again.
    assert_eq!(both.constraints.len(), 2 * plate.constraints.len());
    // Moved clear of the original, there are two rectangles, and the original has not moved.
    let lines = copies(&created, &edge_ids(&plate));
    let apart = moved(&both, &lines, [100., 0.]);
    assert!(close(area(&apart), 1600.0));
    for point in &plate.document.points {
        assert_eq!(
            apart.document.point(&point.id).unwrap().position,
            point.position
        );
    }
    let copy_corner = &created[&format!("copy:{}", point_at(&plate, [-20., -10.]))];
    let at = apart.document.point(copy_corner).unwrap().position;
    assert!(close(at[0], 80.0) && close(at[1], -10.0), "{at:?}");
}

#[test]
fn duplicated_edges_share_their_copied_points_and_bring_a_face_only_whole() {
    let plate = plate();
    let edges = edge_ids(&plate);
    // Two edges that meet at a corner: two lines on three new points, and no face.
    let (pair, created) = duplicate(&plate, &edges[..2], &[]).unwrap();
    assert_eq!(pair.document.entities.len(), 6);
    assert_eq!(pair.document.points.len(), 7);
    assert_eq!(
        pair.operations
            .iter()
            .filter(|op| op.kind.is_leaf())
            .count(),
        1
    );
    assert_eq!(created.keys().filter(|k| k.starts_with("copy:")).count(), 5);
    // All four: the face comes with them.
    let (whole, created) = duplicate(&plate, &edges, &[]).unwrap();
    assert_eq!(
        whole
            .operations
            .iter()
            .filter(|op| op.kind.is_leaf())
            .count(),
        2
    );
    assert!(created.contains_key(&format!("copy:{}", shape(&plate, OperationKind::Path))));
}

#[test]
fn a_duplicated_cutter_cuts_and_a_duplicated_fill_fills() {
    // The hole's copy is a Difference too: moved aside inside the plate, it cuts a second hole.
    let holed = holed();
    let hole = shape(&holed, OperationKind::Circle);
    let circle = holed
        .document
        .entities
        .iter()
        .find(|e| matches!(e, Entity::Circle { .. }))
        .unwrap()
        .id()
        .to_string();
    let (twice, created) = duplicate(&holed, &[], std::slice::from_ref(&hole)).unwrap();
    assert_eq!(
        twice.tape.as_ref().unwrap().entries[2].boolean,
        "DIFFERENCE"
    );
    let aside = moved(&twice, &copies(&created, &[circle]), [12., 0.]);
    assert!(close(area(&aside), 800.0 - 2.0 * PI * 25.0));
    // A filled slot copied by its six curves: the copy has a fill of its own.
    let slot = filled_slot();
    let outline: Vec<String> = slot
        .document
        .entities
        .iter()
        .skip(1)
        .map(|e| e.id().to_string())
        .collect();
    let (two, created) = duplicate(&slot, &outline, &[]).unwrap();
    let fill = shape(&slot, OperationKind::Pick);
    let copy = two.operation(&created[&format!("copy:{fill}")]).unwrap();
    assert_eq!(copy.kind, OperationKind::Pick);
    assert_eq!(copy.sources.len(), 6);
    let apart = moved(&two, &copies(&created, &outline), [0., 50.]);
    assert!(close(area(&apart), 2.0 * (40.0 + PI * 4.0)));
}

#[test]
fn a_duplicated_face_keeps_its_corner_blends() {
    let plate = plate();
    let profile = compile_profile(&plate, None).unwrap();
    let found = corners(profile.sharp_region.as_ref().unwrap(), &plate.blends).unwrap();
    let keys: Vec<_> = found.iter().map(|c| &c.key).collect();
    let (rounded, _) = command(
        &plate,
        json!({"kind":"SET_BLENDS","sketch_id":"sketch","corners":keys,"radius":2.0,"id_base":"b","exact":true}),
    )
    .unwrap();
    let one = area(&rounded);
    assert!(close(one, 800.0 - (4.0 - PI) * 4.0));
    let face = shape(&rounded, OperationKind::Path);
    let (both, created) = duplicate(&rounded, &[], std::slice::from_ref(&face)).unwrap();
    assert_eq!(both.blends.len(), 8);
    let apart = moved(&both, &copies(&created, &edge_ids(&rounded)), [100., 0.]);
    assert!(close(area(&apart), 2.0 * one));
}
