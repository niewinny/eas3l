//! The three selection modes on real compiled sketches: what a press and a box can reach.
use eas3l_model::sketch::*;
use eas3l_sketch::commands::{apply_command, pick_faces, Command};
use eas3l_sketch::compiler::{compile_profile, CompiledProfile};
use eas3l_sketch::faces::{face_centers, face_contains, profile_faces, ProfileFace, SMOOTH_FACE};
use eas3l_sketch::interaction::{
    query_drawn_snaps, query_selection_box, query_selection_hits, query_snaps, selectable_refs,
    visible_stretches, Projection, SelectionMode, SelectionRef, SnapCandidate, SnapKind,
    SnapSettings, SKETCH_AXES, SKETCH_ORIGIN,
};
use std::collections::BTreeSet;
use std::f64::consts::PI;

const POINTS: SelectionMode = SelectionMode::Points;
const EDGES: SelectionMode = SelectionMode::Edges;
const FACES: SelectionMode = SelectionMode::Faces;

fn point(model: &mut Model, id: &str, position: [f64; 2]) {
    model.document.points.push(Point {
        id: id.into(),
        position,
        role: "authored".into(),
    });
}

fn line(model: &mut Model, id: &str, start: &str, end: &str) {
    model.document.entities.push(Entity::Line {
        id: id.into(),
        start: start.into(),
        end: end.into(),
        construction: false,
        extension: "none".into(),
    });
}

/// A rectangle's four lines, its corners named `{id}:0` to `{id}:3`, as one leaf.
fn rectangle(model: &mut Model, id: &str, low: [f64; 2], high: [f64; 2]) {
    let corners = [low, [high[0], low[1]], high, [low[0], high[1]]];
    for (index, corner) in corners.into_iter().enumerate() {
        point(model, &format!("{id}:{index}"), corner);
    }
    let mut edges = vec![];
    for index in 0..4 {
        let edge = format!("{id}:edge{index}");
        line(
            model,
            &edge,
            &format!("{id}:{index}"),
            &format!("{id}:{}", (index + 1) % 4),
        );
        edges.push(edge);
    }
    model.operations.push(Operation {
        id: id.into(),
        kind: OperationKind::Path,
        inputs: vec![],
        sources: vec![],
        rings: vec![edges],
        recipe: None,
        blend_width: 0.0,
    });
}

fn circle(model: &mut Model, id: &str, center: [f64; 2], radius: f64) {
    let center_id = format!("{id}:center");
    point(model, &center_id, center);
    model.document.entities.push(Entity::Circle {
        id: id.into(),
        center: center_id,
        radius,
        construction: false,
    });
    model.operations.push(Operation {
        id: id.into(),
        kind: OperationKind::Circle,
        inputs: vec![],
        sources: vec![id.into()],
        rings: vec![],
        recipe: None,
        blend_width: 0.0,
    });
}

fn combine(model: &mut Model, id: &str, kind: OperationKind, a: &str, b: &str, width: f64) {
    model.operations.push(Operation {
        id: id.into(),
        kind,
        inputs: vec![a.into(), b.into()],
        sources: vec![],
        rings: vec![],
        recipe: None,
        blend_width: width,
    });
    model.output_id = Some(id.into());
}

fn empty_model() -> Model {
    let mut model = Model::new("selection");
    model.document.domain = Domain {
        minimum: [-100.0; 2],
        maximum: [100.0; 2],
    };
    model
}

/// One screen pixel per millimetre, the sketch's origin at pixel (500, 500).
fn screen() -> Projection {
    Projection::affine([1.0; 2], [500.0; 2]).unwrap()
}

fn pixel(local: [f64; 2]) -> [f64; 2] {
    [local[0] + 500.0, local[1] + 500.0]
}

fn hits(mode: SelectionMode, model: &Model, local: [f64; 2]) -> Vec<SelectionRef> {
    let profile = compile_profile(model, None).ok();
    query_selection_hits(
        mode,
        &model.document,
        profile.as_ref(),
        local,
        &screen(),
        None,
        8.0,
    )
    .unwrap()
    .into_iter()
    .map(|hit| hit.reference)
    .collect()
}

fn boxed(mode: SelectionMode, model: &Model, low: [f64; 2], high: [f64; 2]) -> Vec<String> {
    let profile = compile_profile(model, None).ok();
    let refs = query_selection_box(
        mode,
        &model.document,
        profile.as_ref(),
        pixel(low),
        pixel(high),
        &screen(),
    )
    .unwrap();
    let mut ids: Vec<String> = refs
        .into_iter()
        .map(|reference| {
            if reference.kind == "operation" {
                reference.subpart
            } else {
                reference.id
            }
        })
        .collect();
    ids.sort();
    ids
}

fn entity_ref(id: &str) -> SelectionRef {
    SelectionRef::new("entity", id, "")
}

fn faces_of(model: &Model) -> (CompiledProfile, Vec<ProfileFace>) {
    let profile = compile_profile(model, None).unwrap();
    let faces = profile_faces(&profile).unwrap();
    (profile, faces)
}

/// A 60 by 40 plate with a circle cut from its middle.
fn plate_with_hole() -> Model {
    let mut model = empty_model();
    rectangle(&mut model, "plate", [-30.0, -20.0], [30.0, 20.0]);
    circle(&mut model, "hole", [0.0; 2], 8.0);
    combine(
        &mut model,
        "cut",
        OperationKind::Difference,
        "plate",
        "hole",
        0.0,
    );
    model
}

/// A rectangle with a band cut across it, which leaves two separate faces.
fn split_by_a_band() -> Model {
    let mut model = empty_model();
    rectangle(&mut model, "plate", [-30.0, -20.0], [30.0, 20.0]);
    rectangle(&mut model, "band", [-15.0, -40.0], [15.0, 40.0]);
    combine(
        &mut model,
        "cut",
        OperationKind::Difference,
        "plate",
        "band",
        0.0,
    );
    model
}

/// Two rectangles overlapping, joined: one face made of several arrangement cells.
fn overlapping_union() -> Model {
    let mut model = empty_model();
    rectangle(&mut model, "left", [-30.0, -10.0], [0.0, 10.0]);
    rectangle(&mut model, "right", [-10.0, -6.0], [30.0, 6.0]);
    combine(
        &mut model,
        "join",
        OperationKind::Union,
        "left",
        "right",
        0.0,
    );
    model
}

#[test]
fn a_press_in_points_mode_tests_points_alone() {
    let model = plate_with_hole();
    assert_eq!(
        hits(POINTS, &model, [-30.0, -20.0]),
        vec![SelectionRef::new("point", "plate:0", "")]
    );
    // On a line, and on the fill: neither is a point, so a drag starting there is a box.
    assert!(hits(POINTS, &model, [0.0, -20.0]).is_empty());
    assert!(hits(POINTS, &model, [20.0, 0.0]).is_empty());
}

#[test]
fn a_centre_point_needs_no_special_name() {
    let model = plate_with_hole();
    assert_eq!(
        hits(POINTS, &model, [0.0, 0.0]),
        vec![SelectionRef::new("point", "hole:center", "")]
    );
}

#[test]
fn the_nearest_element_comes_first() {
    let mut model = empty_model();
    point(&mut model, "far", [5.0, 0.0]);
    point(&mut model, "near", [1.0, 0.0]);
    assert_eq!(
        hits(POINTS, &model, [0.0, 0.0]),
        vec![
            SelectionRef::new("point", "near", ""),
            SelectionRef::new("point", "far", "")
        ]
    );
}

#[test]
fn a_press_in_edges_mode_tests_edges_alone() {
    let model = plate_with_hole();
    assert_eq!(
        hits(EDGES, &model, [10.0, -20.0]),
        vec![entity_ref("plate:edge0")]
    );
    assert_eq!(hits(EDGES, &model, [8.0, 0.0]), vec![entity_ref("hole")]);
    assert!(hits(EDGES, &model, [20.0, 0.0]).is_empty());
}

#[test]
fn a_stretch_a_boolean_cut_away_is_not_an_edge() {
    let model = split_by_a_band();
    // The plate's top edge: exposed either side of the band, cut away across it.
    assert_eq!(
        hits(EDGES, &model, [-22.0, 20.0])[0],
        entity_ref("plate:edge2")
    );
    assert_eq!(
        hits(EDGES, &model, [22.0, 20.0])[0],
        entity_ref("plate:edge2")
    );
    assert!(hits(EDGES, &model, [0.0, 20.0]).is_empty());
    // The band's sides: on show along the plate, cut away past it.
    assert_eq!(
        hits(EDGES, &model, [-15.0, 0.0]),
        vec![entity_ref("band:edge3")]
    );
    assert!(hits(EDGES, &model, [-15.0, 30.0]).is_empty());
    // The band's ends never touch the material at all.
    assert!(hits(EDGES, &model, [0.0, 40.0]).is_empty());
}

#[test]
fn a_shared_stretch_is_the_edge_and_the_snap_of_its_owner() {
    let mut model = empty_model();
    rectangle(&mut model, "left", [-40.0, -20.0], [10.0, 20.0]);
    rectangle(&mut model, "right", [-10.0, -20.0], [40.0, 15.0]);
    combine(
        &mut model,
        "join",
        OperationKind::Union,
        "left",
        "right",
        0.0,
    );
    // The bottoms share -10..10: the stretch is the left one's, whose id sorts first.
    assert_eq!(
        hits(EDGES, &model, [0.0, -20.5]),
        vec![entity_ref("left:edge0")]
    );
    // What only the right one has stays its own.
    assert_eq!(
        hits(EDGES, &model, [30.0, -20.5]),
        vec![entity_ref("right:edge0")]
    );
    let lines = |at| {
        drawn_snaps(&model, at, None)
            .into_iter()
            .filter(|snap| snap.kind == SnapKind::Segment)
            .map(|snap| snap.reference.id)
            .collect::<Vec<_>>()
    };
    assert_eq!(lines([0.0, -20.5]), ["left:edge0"]);
    assert_eq!(lines([30.0, -20.5]), ["right:edge0"]);
}

#[test]
fn a_part_with_nothing_on_show_has_no_edges_and_keeps_its_points() {
    let mut model = empty_model();
    rectangle(&mut model, "big", [-30.0, -30.0], [30.0, 30.0]);
    rectangle(&mut model, "inside", [-5.0, -5.0], [5.0, 5.0]);
    combine(
        &mut model,
        "join",
        OperationKind::Union,
        "big",
        "inside",
        0.0,
    );
    assert!(hits(EDGES, &model, [0.0, 5.0]).is_empty());
    assert_eq!(
        hits(POINTS, &model, [5.0, 5.0]),
        vec![SelectionRef::new("point", "inside:2", "")]
    );
    let profile = compile_profile(&model, None).unwrap();
    let shown: Vec<_> = visible_stretches(&model.document, Some(&profile))
        .unwrap()
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    assert_eq!(shown.len(), 4);
    assert!(shown.iter().all(|id| id.starts_with("big:")));
}

#[test]
fn a_loose_line_is_an_edge_whole_and_an_undrawn_one_is_too() {
    let mut model = plate_with_hole();
    point(&mut model, "a", [40.0, -30.0]);
    point(&mut model, "b", [40.0, 30.0]);
    line(&mut model, "loose", "a", "b");
    assert_eq!(hits(EDGES, &model, [40.0, 0.0]), vec![entity_ref("loose")]);
    // With no output at all, every entity is loose, whole.
    model.output_id = None;
    let refs = query_selection_hits(
        EDGES,
        &model.document,
        None,
        [0.0, -20.0],
        &screen(),
        None,
        8.0,
    )
    .unwrap();
    assert_eq!(refs[0].reference, entity_ref("plate:edge0"));
}

#[test]
fn a_face_is_an_outer_loop_with_its_holes() {
    let model = plate_with_hole();
    let (profile, faces) = faces_of(&model);
    assert_eq!(faces.len(), 1);
    let region = profile.region.as_ref().unwrap();
    assert_eq!(region.loops.len(), 2);
    let face = &faces[0];
    assert!(region.loops[face.outer.unwrap()].signed_area() > 0.0);
    assert_eq!(face.holes.len(), 1);
    assert!(region.loops[face.holes[0]].signed_area() < 0.0);
    assert!(face_contains(&profile, face, [20.0, 0.0]).unwrap());
    assert!(!face_contains(&profile, face, [0.0, 0.0]).unwrap());
    assert!(!face_contains(&profile, face, [50.0, 0.0]).unwrap());
    assert_eq!(face.bounds, Some(([-30.0, -20.0], [30.0, 20.0])));
    // The hole travels with the plate: it is on the face's boundary.
    assert!(face.source_ids.contains(&"hole".to_string()));
    assert!(face.source_ids.contains(&"plate:edge0".to_string()));
}

#[test]
fn a_press_in_faces_mode_tests_material_alone() {
    let model = plate_with_hole();
    let (_profile, faces) = faces_of(&model);
    let face = SelectionRef::new("operation", "cut", &faces[0].key);
    assert_eq!(hits(FACES, &model, [20.0, 0.0]), vec![face]);
    assert!(
        hits(FACES, &model, [0.0, 0.0]).is_empty(),
        "the hole is void"
    );
    assert!(hits(FACES, &model, [50.0, 0.0]).is_empty());
}

#[test]
fn a_band_cut_across_makes_two_faces_with_their_own_names() {
    let model = split_by_a_band();
    let (profile, faces) = faces_of(&model);
    assert_eq!(faces.len(), 2);
    assert_ne!(faces[0].key, faces[1].key);
    let left = hits(FACES, &model, [-20.0, 0.0]);
    let right = hits(FACES, &model, [20.0, 0.0]);
    assert_eq!(left.len(), 1);
    assert_eq!(right.len(), 1);
    assert_ne!(left, right);
    assert!(hits(FACES, &model, [0.0, 0.0]).is_empty());
    for face in &faces {
        let holds_left = face_contains(&profile, face, [-20.0, 0.0]).unwrap();
        let holds_right = face_contains(&profile, face, [20.0, 0.0]).unwrap();
        assert_ne!(holds_left, holds_right);
    }
}

#[test]
fn an_island_in_a_hole_is_its_own_face_and_keeps_the_hole_off_it() {
    let mut model = empty_model();
    rectangle(&mut model, "plate", [-40.0, -40.0], [40.0, 40.0]);
    circle(&mut model, "hole", [0.0; 2], 20.0);
    combine(
        &mut model,
        "cut",
        OperationKind::Difference,
        "plate",
        "hole",
        0.0,
    );
    circle(&mut model, "island", [0.0; 2], 5.0);
    combine(
        &mut model,
        "join",
        OperationKind::Union,
        "cut",
        "island",
        0.0,
    );
    let (profile, faces) = faces_of(&model);
    assert_eq!(faces.len(), 2);
    let plate = faces
        .iter()
        .find(|face| face_contains(&profile, face, [30.0, 30.0]).unwrap())
        .unwrap();
    let island = faces
        .iter()
        .find(|face| face_contains(&profile, face, [0.0, 0.0]).unwrap())
        .unwrap();
    assert_eq!(plate.holes.len(), 1);
    assert!(island.holes.is_empty());
    assert!(!face_contains(&profile, plate, [0.0, 0.0]).unwrap());
    assert!(!face_contains(&profile, island, [10.0, 0.0]).unwrap());
    // What moves with the island is the island, and the plate's own parts stay.
    assert_eq!(island.source_ids, vec!["island".to_string()]);
}

#[test]
fn a_part_buried_in_a_face_moves_with_it_and_a_far_cutter_does_not() {
    let mut model = empty_model();
    rectangle(&mut model, "big", [-30.0, -30.0], [30.0, 30.0]);
    rectangle(&mut model, "inside", [-5.0, -5.0], [5.0, 5.0]);
    combine(
        &mut model,
        "join",
        OperationKind::Union,
        "big",
        "inside",
        0.0,
    );
    circle(&mut model, "far", [70.0, 70.0], 5.0);
    combine(
        &mut model,
        "cut",
        OperationKind::Difference,
        "join",
        "far",
        0.0,
    );
    let (_profile, faces) = faces_of(&model);
    assert_eq!(faces.len(), 1);
    let moving = &faces[0].source_ids;
    assert!(moving.contains(&"inside:edge0".to_string()));
    assert!(moving.contains(&"big:edge0".to_string()));
    assert!(!moving.contains(&"far".to_string()));
}

#[test]
fn a_face_keeps_its_name_when_it_moves() {
    let model = split_by_a_band();
    let (_profile, before) = faces_of(&model);
    let mut moved = model.clone();
    for point in &mut moved.document.points {
        point.position[0] += 3.0;
        point.position[1] -= 2.0;
    }
    let (_profile, after) = faces_of(&moved);
    let names = |faces: &[ProfileFace]| {
        faces
            .iter()
            .map(|face| face.key.clone())
            .collect::<BTreeSet<_>>()
    };
    assert_eq!(names(&before), names(&after));
}

#[test]
fn a_smooth_output_is_one_face_with_no_loops() {
    let mut model = empty_model();
    rectangle(&mut model, "left", [-30.0, -10.0], [-5.0, 10.0]);
    rectangle(&mut model, "right", [5.0, -10.0], [30.0, 10.0]);
    combine(
        &mut model,
        "blend",
        OperationKind::SmoothUnion,
        "left",
        "right",
        2.0,
    );
    let (profile, faces) = faces_of(&model);
    assert!(profile.region.is_none());
    assert_eq!(faces.len(), 1);
    assert_eq!(faces[0].key, SMOOTH_FACE);
    assert_eq!(faces[0].outer, None);
    let face = SelectionRef::new("operation", "blend", SMOOTH_FACE);
    assert_eq!(hits(FACES, &model, [-20.0, 0.0]), vec![face.clone()]);
    assert!(hits(FACES, &model, [-20.0, 50.0]).is_empty());
    // Nothing is cut exactly, so every line counts whole.
    assert_eq!(
        hits(EDGES, &model, [-5.0, 0.0]),
        vec![entity_ref("left:edge1")]
    );
    assert_eq!(boxed(FACES, &model, [-25.0, -5.0], [-20.0, 5.0]), vec![""]);
    assert!(boxed(FACES, &model, [-25.0, 40.0], [-20.0, 50.0]).is_empty());
}

#[test]
fn a_sketch_with_no_material_has_no_faces() {
    let mut model = empty_model();
    rectangle(&mut model, "left", [-30.0, -10.0], [-20.0, 10.0]);
    rectangle(&mut model, "right", [20.0, -10.0], [30.0, 10.0]);
    combine(
        &mut model,
        "meet",
        OperationKind::Intersection,
        "left",
        "right",
        0.0,
    );
    let (_profile, faces) = faces_of(&model);
    assert!(faces.is_empty());
    assert!(hits(FACES, &model, [-25.0, 0.0]).is_empty());
    assert!(hits(EDGES, &model, [-20.0, 0.0]).is_empty());
    assert_eq!(hits(POINTS, &model, [-20.0, -10.0]).len(), 1);
}

#[test]
fn the_box_in_points_mode_takes_what_it_holds() {
    let model = plate_with_hole();
    assert_eq!(
        boxed(POINTS, &model, [-35.0, -25.0], [-25.0, -15.0]),
        vec!["plate:0"]
    );
    assert_eq!(
        boxed(POINTS, &model, [-5.0, -5.0], [5.0, 5.0]),
        vec!["hole:center"]
    );
    assert!(boxed(POINTS, &model, [10.0, -5.0], [20.0, 5.0]).is_empty());
}

#[test]
fn the_box_in_edges_mode_prefers_whole_edges_then_touches() {
    let model = plate_with_hole();
    // Holds the plate's lower edge whole, and touches its two sides: the whole edge alone.
    assert_eq!(
        boxed(EDGES, &model, [-35.0, -25.0], [35.0, -15.0]),
        vec!["plate:edge0"]
    );
    // Holds none whole: everything it touches.
    assert_eq!(
        boxed(EDGES, &model, [-35.0, -25.0], [-25.0, -15.0]),
        vec!["plate:edge0", "plate:edge3"]
    );
    // In the empty middle of the material: nothing.
    assert!(boxed(EDGES, &model, [15.0, -5.0], [20.0, 5.0]).is_empty());
    // Round the hole, which is whole on its own.
    assert_eq!(
        boxed(EDGES, &model, [-10.0, -10.0], [10.0, 10.0]),
        vec!["hole"]
    );
}

#[test]
fn the_box_ignores_stretches_a_boolean_cut_away() {
    let model = split_by_a_band();
    // Over the band, between the two faces, above the plate: only the band's cut-away ends.
    assert!(boxed(EDGES, &model, [-8.0, 25.0], [8.0, 45.0]).is_empty());
    // The plate's top edge, whole on show in two stretches, both in the box.
    assert_eq!(
        boxed(EDGES, &model, [-35.0, 15.0], [35.0, 25.0]),
        vec!["plate:edge2"]
    );
}

#[test]
fn the_box_in_faces_mode_takes_each_face_it_touches() {
    let model = split_by_a_band();
    let (profile, faces) = faces_of(&model);
    let left = faces
        .iter()
        .find(|face| face_contains(&profile, face, [-20.0, 0.0]).unwrap())
        .unwrap();
    let right = faces
        .iter()
        .find(|face| face_contains(&profile, face, [20.0, 0.0]).unwrap())
        .unwrap();
    // Wholly inside one face, touching no boundary.
    assert_eq!(
        boxed(FACES, &model, [-25.0, -5.0], [-20.0, 5.0]),
        vec![left.key.clone()]
    );
    // Across its edge, from outside.
    assert_eq!(
        boxed(FACES, &model, [15.0, 15.0], [25.0, 30.0]),
        vec![right.key.clone()]
    );
    // Over both, and over the void between them it touches neither.
    let mut both = vec![left.key.clone(), right.key.clone()];
    both.sort();
    assert_eq!(boxed(FACES, &model, [-20.0, -5.0], [20.0, 5.0]), both);
    assert!(boxed(FACES, &model, [-3.0, -5.0], [3.0, 5.0]).is_empty());
    assert!(boxed(FACES, &model, [-60.0, -60.0], [-50.0, -50.0]).is_empty());
}

#[test]
fn a_box_wholly_in_a_hole_takes_no_face() {
    let model = plate_with_hole();
    assert!(boxed(FACES, &model, [-3.0, -3.0], [3.0, 3.0]).is_empty());
    let (_profile, faces) = faces_of(&model);
    assert_eq!(
        boxed(FACES, &model, [-3.0, -3.0], [20.0, 3.0]),
        vec![faces[0].key.clone()]
    );
}

#[test]
fn a_box_reads_the_same_dragged_either_way() {
    let model = plate_with_hole();
    let profile = compile_profile(&model, None).unwrap();
    let forward = query_selection_box(
        EDGES,
        &model.document,
        Some(&profile),
        pixel([-35.0, -25.0]),
        pixel([35.0, -15.0]),
        &screen(),
    )
    .unwrap();
    let backward = query_selection_box(
        EDGES,
        &model.document,
        Some(&profile),
        pixel([35.0, -15.0]),
        pixel([-35.0, -25.0]),
        &screen(),
    )
    .unwrap();
    assert_eq!(forward, backward);
}

#[test]
fn a_view_in_perspective_reads_the_box_on_screen() {
    let model = plate_with_hole();
    let profile = compile_profile(&model, None).unwrap();
    let project =
        Projection::new([[10.0, 0.0, 500.0], [0.0, 10.0, 500.0], [0.0, 0.01, 1.0]]).unwrap();
    let corner = project.project([-30.0, -20.0]).unwrap();
    let refs = query_selection_box(
        POINTS,
        &model.document,
        Some(&profile),
        [corner[0] - 3.0, corner[1] - 3.0],
        [corner[0] + 3.0, corner[1] + 3.0],
        &project,
    )
    .unwrap();
    assert_eq!(refs, vec![SelectionRef::new("point", "plate:0", "")]);
    let middle = project.project([15.0, 0.0]).unwrap();
    let refs = query_selection_box(
        FACES,
        &model.document,
        Some(&profile),
        [middle[0] - 3.0, middle[1] - 3.0],
        [middle[0] + 3.0, middle[1] + 3.0],
        &project,
    )
    .unwrap();
    assert_eq!(refs.len(), 1);
}

#[test]
fn what_lies_behind_the_camera_is_not_selected() {
    let model = plate_with_hole();
    let profile = compile_profile(&model, None).unwrap();
    // The camera sees only y > 0: the plate's lower half is behind it.
    let project = Projection::new([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]).unwrap();
    let refs = query_selection_box(
        POINTS,
        &model.document,
        Some(&profile),
        [-1e6, -1e6],
        [1e6, 1e6],
        &project,
    )
    .unwrap();
    assert_eq!(refs.len(), 2);
    assert!(refs.iter().all(|r| r.id == "plate:2" || r.id == "plate:3"));
}

#[test]
fn select_all_takes_what_each_mode_can_reach() {
    let model = split_by_a_band();
    let profile = compile_profile(&model, None).unwrap();
    let all = |mode| selectable_refs(mode, &model.document, Some(&profile)).unwrap();
    assert_eq!(all(POINTS).len(), 8);
    let edges = all(EDGES);
    // The band's two ends lie off the plate and are cut away.
    assert_eq!(edges.len(), 6);
    assert!(!edges.contains(&entity_ref("band:edge0")));
    assert!(!edges.contains(&entity_ref("band:edge2")));
    assert_eq!(all(FACES).len(), 2);
}

#[test]
fn a_bad_hit_query_says_so() {
    let model = plate_with_hole();
    let project = screen();
    for (local, radius) in [
        ([f64::NAN, 0.0], 8.0),
        ([0.0, 0.0], 0.0),
        ([0.0, 0.0], f64::NAN),
    ] {
        assert!(
            query_selection_hits(POINTS, &model.document, None, local, &project, None, radius)
                .is_err()
        );
    }
    assert!(query_selection_box(
        POINTS,
        &model.document,
        None,
        [f64::INFINITY, 0.0],
        [0.0, 0.0],
        &project,
    )
    .is_err());
}

fn picked(model: &Model, keys: &[String]) -> Model {
    let outcome = pick_faces(model, keys, "picked").unwrap();
    assert_eq!(outcome.created["operation"], "picked");
    outcome.model
}

#[test]
fn picking_one_face_of_two_holds_that_face_and_leaves_the_output() {
    let model = split_by_a_band();
    let (profile, faces) = faces_of(&model);
    let left = faces
        .iter()
        .find(|face| face_contains(&profile, face, [-20.0, 0.0]).unwrap())
        .unwrap();
    let next = picked(&model, std::slice::from_ref(&left.key));
    assert_eq!(next.output_id.as_deref(), Some("cut"));
    assert!(next.revision() > model.revision());
    let part = compile_profile(&next, Some("picked")).unwrap();
    assert!(part.evaluate([-20.0, 0.0]).unwrap() < 0.0);
    assert!(part.evaluate([20.0, 0.0]).unwrap() > 0.0);
    assert!(part.evaluate([0.0, 0.0]).unwrap() > 0.0);
    let area = part.region.as_ref().unwrap().area();
    assert!((area - 15.0 * 40.0).abs() < 1e-9, "{area}");
}

#[test]
fn picking_a_face_of_several_cells_joins_them() {
    let model = overlapping_union();
    let (_profile, faces) = faces_of(&model);
    assert_eq!(faces.len(), 1);
    let next = picked(&model, std::slice::from_ref(&faces[0].key));
    let part = compile_profile(&next, Some("picked")).unwrap();
    let area = part.region.as_ref().unwrap().area();
    // The left rectangle, and what the right one adds past it.
    assert!((area - (30.0 * 20.0 + 30.0 * 12.0)).abs() < 1e-9, "{area}");
    for inside in [[-20.0, 0.0], [-5.0, 0.0], [20.0, 0.0]] {
        assert!(part.evaluate(inside).unwrap() < 0.0);
    }
    assert!(next.operations.len() > model.operations.len() + 1);
}

#[test]
fn picking_a_face_keeps_its_hole() {
    let model = plate_with_hole();
    let (_profile, faces) = faces_of(&model);
    let next = picked(&model, std::slice::from_ref(&faces[0].key));
    let part = compile_profile(&next, Some("picked")).unwrap();
    assert!(part.evaluate([0.0, 0.0]).unwrap() > 0.0);
    assert!(part.evaluate([20.0, 0.0]).unwrap() < 0.0);
}

#[test]
fn picking_two_faces_of_three_holds_both() {
    let mut model = split_by_a_band();
    circle(&mut model, "far", [70.0, 0.0], 5.0);
    combine(&mut model, "all", OperationKind::Union, "cut", "far", 0.0);
    let (profile, faces) = faces_of(&model);
    assert_eq!(faces.len(), 3);
    let keys: Vec<String> = faces
        .iter()
        .filter(|face| !face_contains(&profile, face, [70.0, 0.0]).unwrap())
        .map(|face| face.key.clone())
        .collect();
    let next = picked(&model, &keys);
    let part = compile_profile(&next, Some("picked")).unwrap();
    assert!(part.evaluate([-20.0, 0.0]).unwrap() < 0.0);
    assert!(part.evaluate([20.0, 0.0]).unwrap() < 0.0);
    assert!(part.evaluate([70.0, 0.0]).unwrap() > 0.0);
}

#[test]
fn a_face_that_is_gone_or_smooth_cannot_be_picked() {
    let model = split_by_a_band();
    let refused = pick_faces(&model, &["face:nothing".into()], "picked");
    assert_eq!(refused.unwrap_err().error.code, "MISSING_FACE");
    let mut smooth = empty_model();
    rectangle(&mut smooth, "left", [-30.0, -10.0], [-5.0, 10.0]);
    rectangle(&mut smooth, "right", [5.0, -10.0], [30.0, 10.0]);
    combine(
        &mut smooth,
        "blend",
        OperationKind::SmoothUnion,
        "left",
        "right",
        2.0,
    );
    let refused = pick_faces(&smooth, &[SMOOTH_FACE.into()], "picked");
    assert_eq!(refused.unwrap_err().error.code, "SMOOTH_FACE");
}

#[test]
fn the_command_publishes_a_sketch_that_compiles_every_operation() {
    let model = split_by_a_band();
    let (_profile, faces) = faces_of(&model);
    let workspace = Workspace {
        sketches: vec![model.clone()],
        active_sketch_id: Some(model.id().to_string()),
        ..Default::default()
    };
    let command = Command::PickFaces {
        sketch_id: model.id().to_string(),
        faces: vec![faces[0].key.clone()],
        id_base: "picked".into(),
    };
    let (next, created, _report) = apply_command(&workspace, &command).unwrap();
    assert_eq!(created["operation"], "picked");
    let model = next.sketch(Some(model.id())).unwrap();
    assert!(model.operation("picked").is_some());
    assert_eq!(model.output_id.as_deref(), Some("cut"));
}

// Snaps follow what is drawn: a stretch a Boolean cut away offers its points and no line.

/// Every line is drawn with its guide, as the tool draws them.
fn with_guides(mut model: Model) -> Model {
    for entity in &mut model.document.entities {
        if let Entity::Line { extension, .. } = entity {
            *extension = "infinite_support".into();
        }
    }
    model
}

/// Every target but guides. These tests are about what sources' own curves offer; each
/// point's X and Y guides cross them in many places, and `a_points_guide_crosses_only_what_is_drawn`
/// covers those.
fn source_settings() -> SnapSettings {
    let mut settings = SnapSettings::default();
    settings.enabled_kinds.remove(&SnapKind::Guide);
    settings
}

/// The sketch's own origin and axes, left out where a test asks what the drawn sources offer.
fn its_own() -> [String; 2] {
    [SKETCH_ORIGIN.into(), SKETCH_AXES.into()]
}

fn drawn_snaps(model: &Model, local: [f64; 2], anchor: Option<[f64; 2]>) -> Vec<SnapCandidate> {
    let profile = compile_profile(model, None).ok();
    query_drawn_snaps(
        &model.document,
        profile.as_ref(),
        &[],
        local,
        &screen(),
        None,
        &source_settings(),
        None,
        &its_own(),
        &[],
        None,
        anchor,
        None,
    )
    .unwrap()
}

fn all_snaps(model: &Model, local: [f64; 2], anchor: Option<[f64; 2]>) -> Vec<SnapCandidate> {
    query_snaps(
        &model.document,
        local,
        &screen(),
        None,
        &source_settings(),
        None,
        &its_own(),
        None,
        anchor,
    )
    .unwrap()
}

/// The kinds that name this source, in order.
fn kinds_on(snaps: &[SnapCandidate], id: &str) -> Vec<SnapKind> {
    let mut kinds: Vec<SnapKind> = snaps
        .iter()
        .filter(|snap| snap.reference.id == id)
        .map(|snap| snap.kind)
        .collect();
    kinds.sort();
    kinds
}

fn has_intersection_at(snaps: &[SnapCandidate], at: [f64; 2]) -> bool {
    snaps.iter().any(|snap| {
        snap.kind == SnapKind::Intersection
            && (snap.position[0] - at[0]).hypot(snap.position[1] - at[1]) < 1e-6
    })
}

#[test]
fn a_cut_stretch_offers_no_line() {
    let model = with_guides(split_by_a_band());
    // The plate's top edge, across the band: its middle, cut away.
    let on_it = [0.0, 20.0];
    let mut every = vec![SnapKind::Midpoint, SnapKind::Segment, SnapKind::Support];
    every.sort();
    assert_eq!(
        kinds_on(&all_snaps(&model, on_it, None), "plate:edge2"),
        every
    );
    assert!(kinds_on(&drawn_snaps(&model, on_it, None), "plate:edge2").is_empty());
}

#[test]
fn what_still_shows_of_a_cut_line_offers_itself() {
    let model = with_guides(split_by_a_band());
    let snaps = drawn_snaps(&model, [-22.0, 20.0], None);
    let kinds = kinds_on(&snaps, "plate:edge2");
    assert!(kinds.contains(&SnapKind::Segment) && kinds.contains(&SnapKind::Support));
    // Just past where it stops, the line's end is what is nearest.
    let snaps = drawn_snaps(&model, [-13.0, 20.0], None);
    let segment = snaps
        .iter()
        .find(|snap| snap.kind == SnapKind::Segment && snap.reference.id == "plate:edge2")
        .unwrap();
    assert!(
        (segment.position[0] + 15.0).abs() < 1e-6,
        "{:?}",
        segment.position
    );
    assert_eq!(segment.position[1], 20.0);
    assert!((segment.distance_px - 2.0).abs() < 1e-6);
}

#[test]
fn a_midpoint_offers_itself_only_where_it_shows() {
    let model = plate_with_hole();
    let snaps = drawn_snaps(&model, [0.0, -20.0], None);
    assert!(kinds_on(&snaps, "plate:edge0").contains(&SnapKind::Midpoint));
    let model = split_by_a_band();
    let snaps = drawn_snaps(&model, [0.0, -20.0], None);
    assert!(!kinds_on(&snaps, "plate:edge0").contains(&SnapKind::Midpoint));
}

#[test]
fn a_source_with_nothing_on_show_keeps_its_points_and_its_guide() {
    let mut model = empty_model();
    rectangle(&mut model, "big", [-30.0, -30.0], [30.0, 30.0]);
    rectangle(&mut model, "inside", [-15.0, -6.0], [15.0, 6.0]);
    combine(
        &mut model,
        "join",
        OperationKind::Union,
        "big",
        "inside",
        0.0,
    );
    let model = with_guides(model);
    let corner = drawn_snaps(&model, [15.0, 6.0], None);
    assert!(corner
        .iter()
        .any(|snap| snap.kind == SnapKind::Point && snap.reference.id == "inside:2"));
    let edge = drawn_snaps(&model, [0.0, 6.0], None);
    assert!(kinds_on(&edge, "inside:edge2").is_empty());
    // Its top edge's guide, past its end, is drawn.
    let guide = drawn_snaps(&model, [24.0, 6.0], None);
    let mut kinds = vec![SnapKind::Extension, SnapKind::Support];
    kinds.sort();
    assert_eq!(kinds_on(&guide, "inside:edge2"), kinds);
}

#[test]
fn an_intersection_on_a_cut_stretch_offers_nothing() {
    let mut model = empty_model();
    rectangle(&mut model, "big", [-30.0, -30.0], [30.0, 30.0]);
    rectangle(&mut model, "wide", [-10.0, -5.0], [10.0, 5.0]);
    rectangle(&mut model, "tall", [-6.0, -15.0], [6.0, 15.0]);
    combine(
        &mut model,
        "cross",
        OperationKind::Union,
        "wide",
        "tall",
        0.0,
    );
    combine(
        &mut model,
        "join",
        OperationKind::Union,
        "big",
        "cross",
        0.0,
    );
    // The two inner rectangles cross inside the material, where neither draws.
    let inside = [-6.0, 5.0];
    assert!(has_intersection_at(
        &all_snaps(&model, inside, None),
        inside
    ));
    assert!(!has_intersection_at(
        &drawn_snaps(&model, inside, None),
        inside
    ));

    // Where two outlines meet, both draw.
    let model = overlapping_union();
    let corner = [0.0, 6.0];
    assert!(has_intersection_at(
        &drawn_snaps(&model, corner, None),
        corner
    ));
}

#[test]
fn an_intersection_needs_both_curves_drawn_there() {
    let mut model = split_by_a_band();
    // Two loose lines down through the plate's top edge: one across the band, one past it.
    for (id, x) in [("over_the_cut", 0.0), ("over_the_edge", 22.0)] {
        point(&mut model, &format!("{id}:a"), [x, 10.0]);
        point(&mut model, &format!("{id}:b"), [x, 30.0]);
        line(&mut model, id, &format!("{id}:a"), &format!("{id}:b"));
    }
    let cut = [0.0, 20.0];
    assert!(has_intersection_at(&all_snaps(&model, cut, None), cut));
    assert!(!has_intersection_at(&drawn_snaps(&model, cut, None), cut));
    let shown = [22.0, 20.0];
    assert!(has_intersection_at(
        &drawn_snaps(&model, shown, None),
        shown
    ));
    // A loose line is drawn whole, across the cut or not.
    let kinds = kinds_on(&drawn_snaps(&model, [0.0, 15.0], None), "over_the_cut");
    assert!(kinds.contains(&SnapKind::Segment), "{kinds:?}");
}

#[test]
fn a_guide_meeting_what_is_drawn_still_offers_the_intersection() {
    let mut model = empty_model();
    rectangle(&mut model, "big", [-30.0, -30.0], [30.0, 30.0]);
    rectangle(&mut model, "inside", [-5.0, -6.0], [5.0, 6.0]);
    combine(
        &mut model,
        "join",
        OperationKind::Union,
        "big",
        "inside",
        0.0,
    );
    let model = with_guides(model);
    // The inner rectangle's top edge, past its end, reaches the plate's right edge.
    let at = [30.0, 6.0];
    assert!(has_intersection_at(&drawn_snaps(&model, at, None), at));
}

/// A rectangle with a circle joined to its right side: the circle's left half is inside it.
fn circle_on_a_plate() -> Model {
    let mut model = empty_model();
    rectangle(&mut model, "plate", [-20.0, -20.0], [20.0, 20.0]);
    circle(&mut model, "round", [20.0, 0.0], 10.0);
    combine(
        &mut model,
        "join",
        OperationKind::Union,
        "plate",
        "round",
        0.0,
    );
    model
}

#[test]
fn a_circle_offers_only_the_arc_it_draws() {
    let model = circle_on_a_plate();
    assert_eq!(
        kinds_on(&all_snaps(&model, [10.0, 0.0], None), "round"),
        vec![SnapKind::Circle]
    );
    assert!(kinds_on(&drawn_snaps(&model, [10.0, 0.0], None), "round").is_empty());
    assert_eq!(
        kinds_on(&drawn_snaps(&model, [30.0, 0.0], None), "round"),
        vec![SnapKind::Circle]
    );
}

#[test]
fn a_points_guide_crosses_only_what_is_drawn() {
    let model = circle_on_a_plate();
    let snaps = |local: [f64; 2], drawn: bool| {
        let profile = drawn.then(|| compile_profile(&model, None).unwrap());
        query_drawn_snaps(
            &model.document,
            profile.as_ref(),
            &[],
            local,
            &screen(),
            None,
            &SnapSettings::default(),
            None,
            &[],
            &[],
            None,
            None,
            None,
        )
        .unwrap()
    };
    let level = |snap: &SnapCandidate| {
        snap.reference.kind == "point" && snap.reference.subpart == "horizontal_guide"
    };
    // The circle's centre's level guide meets the circle at both sides.
    let meets = |snaps: &[SnapCandidate], at: [f64; 2]| {
        snaps.iter().any(|snap| {
            snap.kind == SnapKind::Intersection
                && snap.reference.id == "round"
                && snap.secondary_reference.as_ref().is_some_and(|other| {
                    other.kind == "point" && other.subpart == "horizontal_guide"
                })
                && (snap.position[0] - at[0]).hypot(snap.position[1] - at[1]) < 1e-9
        })
    };
    let (hidden, open) = ([10.0, 0.0], [30.0, 0.0]);
    assert!(meets(&snaps(hidden, false), hidden));
    // Inside the plate the circle draws nothing, so nothing meets it there; the guide itself
    // is drawn across the plate and still snaps.
    let drawn = snaps(hidden, true);
    assert!(!meets(&drawn, hidden), "{drawn:?}");
    assert!(drawn
        .iter()
        .any(|snap| snap.kind == SnapKind::Guide && level(snap)));
    assert!(meets(&snaps(open, true), open));
}

#[test]
fn a_tangent_offers_itself_only_where_the_circle_shows() {
    let model = circle_on_a_plate();
    // From above the circle: one tangent point on its open side, one inside the plate.
    let anchor = Some([20.0, 40.0]);
    let offset = (10.0_f64 / 40.0).acos();
    let at = |sign: f64| {
        let angle = std::f64::consts::FRAC_PI_2 + sign * offset;
        [20.0 + 10.0 * angle.cos(), 10.0 * angle.sin()]
    };
    let tangent = |snaps: &[SnapCandidate]| snaps.iter().any(|s| s.kind == SnapKind::Tangent);
    let (open, inside) = (at(-1.0), at(1.0));
    assert!(open[0] > 20.0 && inside[0] < 20.0);
    assert!(tangent(&drawn_snaps(&model, open, anchor)));
    assert!(tangent(&all_snaps(&model, inside, anchor)));
    assert!(!tangent(&drawn_snaps(&model, inside, anchor)));
}

/// A half disc, an arc over a line, with a band cut through the top of the arc.
fn half_disc_with_a_notch() -> Model {
    let mut model = empty_model();
    point(&mut model, "left", [-30.0, 0.0]);
    point(&mut model, "right", [30.0, 0.0]);
    point(&mut model, "middle", [0.0, 0.0]);
    line(&mut model, "chord", "left", "right");
    model.document.entities.push(Entity::Arc {
        id: "dome".into(),
        start: "right".into(),
        end: "left".into(),
        center: "middle".into(),
        clockwise: false,
        construction: false,
        extension: "none".into(),
    });
    model.operations.push(Operation {
        id: "disc".into(),
        kind: OperationKind::Path,
        inputs: vec![],
        sources: vec![],
        rings: vec![vec!["chord".into(), "dome".into()]],
        recipe: None,
        blend_width: 0.0,
    });
    rectangle(&mut model, "notch", [-12.0, 20.0], [12.0, 40.0]);
    combine(
        &mut model,
        "cut",
        OperationKind::Difference,
        "disc",
        "notch",
        0.0,
    );
    model
}

#[test]
fn an_arc_offers_only_what_it_draws_and_its_circle_beyond() {
    let model = half_disc_with_a_notch();
    let mut both = vec![SnapKind::Arc, SnapKind::Support];
    both.sort();
    // On top of the dome, in the notch.
    assert_eq!(
        kinds_on(&all_snaps(&model, [0.0, 30.0], None), "dome"),
        both
    );
    assert!(kinds_on(&drawn_snaps(&model, [0.0, 30.0], None), "dome").is_empty());
    // On the dome, to one side of it.
    let side = [-22.0, 20.4];
    assert_eq!(kinds_on(&drawn_snaps(&model, side, None), "dome"), both);
    // The circle under the chord is not the arc's own curve.
    assert_eq!(
        kinds_on(&drawn_snaps(&model, [0.0, -30.0], None), "dome"),
        vec![SnapKind::Support]
    );
}

#[test]
fn with_nothing_cut_every_snap_stays() {
    let mut loose = empty_model();
    point(&mut loose, "a", [-10.0, 0.0]);
    point(&mut loose, "b", [10.0, 0.0]);
    line(&mut loose, "alone", "a", "b");
    assert_eq!(
        drawn_snaps(&loose, [0.0, 0.0], None),
        all_snaps(&loose, [0.0, 0.0], None)
    );
}

/// Two discs a smooth union blends into one outline, overlapping in the middle.
fn blended_discs() -> Model {
    let mut model = empty_model();
    circle(&mut model, "left", [-27.0, 0.0], 30.0);
    circle(&mut model, "right", [27.0, 0.0], 30.0);
    combine(
        &mut model,
        "blob",
        OperationKind::SmoothUnion,
        "left",
        "right",
        18.0,
    );
    model
}

/// Where the outline crosses the vertical through `x`, above the middle.
fn outline_above(model: &Model, x: f64) -> [f64; 2] {
    let profile = compile_profile(model, None).unwrap();
    let (mut inside, mut outside) = (0.0, 60.0);
    for _ in 0..80 {
        let y = (inside + outside) / 2.0;
        if profile.evaluate([x, y]).unwrap() < 0.0 {
            inside = y;
        } else {
            outside = y;
        }
    }
    [x, inside]
}

#[test]
fn a_smooth_output_picks_its_drawn_outline_by_the_nearest_span() {
    let model = blended_discs();
    // Each disc's far side is its own outline.
    assert_eq!(hits(EDGES, &model, [-57.5, 0.0]), vec![entity_ref("left")]);
    assert_eq!(hits(EDGES, &model, [57.5, 0.0]), vec![entity_ref("right")]);
    // The neck is the blend's curve, no disc's: a press there takes the disc nearer to it.
    let neck = outline_above(&model, -2.0);
    assert_eq!(hits(EDGES, &model, neck), vec![entity_ref("left")]);
    let neck = outline_above(&model, 2.0);
    assert_eq!(hits(EDGES, &model, neck), vec![entity_ref("right")]);
    // A disc's rim inside the other draws nothing and picks nothing.
    assert!(hits(EDGES, &model, [3.0, 0.0]).is_empty());
    // A box takes a disc whole when it holds the outline drawn for it.
    assert_eq!(
        boxed(EDGES, &model, [-70.0, -45.0], [0.5, 45.0]),
        vec!["left"]
    );
    // Points draw whatever the output does.
    assert_eq!(
        hits(POINTS, &model, [-27.0, 0.0]),
        vec![SelectionRef::new("point", "left:center", "")]
    );
}

#[test]
fn a_smooth_output_offers_snaps_only_along_its_outline() {
    let model = blended_discs();
    let circles = |snaps: Vec<SnapCandidate>| -> Vec<String> {
        snaps
            .into_iter()
            .filter(|snap| snap.kind == SnapKind::Circle)
            .map(|snap| snap.reference.id)
            .collect()
    };
    // On the far side the outline is the disc's circle, which offers itself.
    assert_eq!(circles(drawn_snaps(&model, [-57.5, 0.0], None)), ["left"]);
    // Inside the other disc the circle is no outline: nothing to snap to there.
    assert!(circles(all_snaps(&model, [3.0, 0.0], None)).contains(&"left".to_string()));
    assert!(circles(drawn_snaps(&model, [3.0, 0.0], None)).is_empty());
    // A source wholly inside a smooth output offers no line at all, and its point stays.
    let mut buried = plate_with_hole();
    combine(
        &mut buried,
        "soft",
        OperationKind::SmoothUnion,
        "plate",
        "hole",
        2.0,
    );
    assert_eq!(circles(all_snaps(&buried, [0.0, 8.0], None)), ["hole"]);
    assert!(circles(drawn_snaps(&buried, [0.0, 8.0], None)).is_empty());
    // The plate's edge is the outline, so it offers what it always did.
    assert_eq!(
        drawn_snaps(&buried, [0.0, 20.0], None),
        all_snaps(&buried, [0.0, 20.0], None)
    );
}

#[test]
fn a_whole_outline_offers_all_it_did() {
    let mut model = empty_model();
    rectangle(&mut model, "alone", [-30.0, -20.0], [30.0, 20.0]);
    model.output_id = Some("alone".into());
    let model = with_guides(model);
    for at in [[0.0, 20.0], [-30.0, 20.0], [30.0, 5.0], [50.0, 20.0]] {
        let (drawn, all) = (drawn_snaps(&model, at, None), all_snaps(&model, at, None));
        assert_eq!(drawn.len(), all.len(), "{at:?}");
        for (a, b) in drawn.iter().zip(&all) {
            assert_eq!(a.key(), b.key());
            assert!((a.position[0] - b.position[0]).hypot(a.position[1] - b.position[1]) < 1e-6);
        }
    }
}

// The grid is a fallback: a point or a line in reach wins over it, held or not.

fn on_a_fine_grid() -> SnapSettings {
    SnapSettings {
        grid_step: Some(1.0),
        enabled_kinds: [
            SnapKind::Point,
            SnapKind::Center,
            SnapKind::Midpoint,
            SnapKind::Segment,
            SnapKind::Arc,
            SnapKind::Circle,
            SnapKind::Grid,
        ]
        .into_iter()
        .collect(),
        ..SnapSettings::default()
    }
}

/// Ten pixels to the millimetre: grid points 10 px apart, so one is always within 8 px of the
/// pointer, nearer than the geometry a few pixels off.
fn fine_screen() -> Projection {
    Projection::affine([10.0; 2], [500.0; 2]).unwrap()
}

fn grid_snaps(
    model: &Model,
    local: [f64; 2],
    acquired: Option<&SnapCandidate>,
) -> Vec<SnapCandidate> {
    query_snaps(
        &model.document,
        local,
        &fine_screen(),
        None,
        &on_a_fine_grid(),
        None,
        &its_own(),
        acquired,
        None,
    )
    .unwrap()
}

#[test]
fn a_corner_in_reach_beats_a_held_grid_point() {
    let mut model = empty_model();
    // A corner off the grid, 0.18 mm from a grid point each way.
    rectangle(&mut model, "plate", [-29.32, -19.32], [29.32, 19.32]);
    model.output_id = Some("plate".into());
    // In the open, the grid point under the pointer is all there is, and it is acquired.
    let open = grid_snaps(&model, [10.1, 10.1], None);
    assert_eq!(open[0].kind, SnapKind::Grid);
    let held = open[0].clone();
    // 1.3 px from the corner, and a grid point 1.2 px away: the held grid point used to win.
    let near = grid_snaps(&model, [29.42, 19.40], Some(&held));
    assert_eq!(near[0].kind, SnapKind::Point, "{:?}", near[0]);
    assert_eq!(near[0].reference.id, "plate:2");
    assert!(near.iter().any(|snap| snap.kind == SnapKind::Grid));
    // Not held either: the corner still comes first.
    assert_eq!(
        grid_snaps(&model, [29.42, 19.40], None)[0].kind,
        SnapKind::Point
    );
}

#[test]
fn a_line_in_reach_beats_a_held_grid_point() {
    let model = plate_with_hole();
    let held = grid_snaps(&model, [10.1, 10.1], None)[0].clone();
    // 0.3 mm under the plate's top edge, between grid points.
    let near = grid_snaps(&model, [12.5, 19.7], Some(&held));
    assert_eq!(near[0].kind, SnapKind::Segment, "{:?}", near[0]);
    assert_eq!(near[0].reference.id, "plate:edge2");
}

#[test]
fn with_nothing_in_reach_the_grid_still_snaps() {
    let model = plate_with_hole();
    let snaps = grid_snaps(&model, [60.2, 59.7], None);
    assert_eq!(snaps.len(), 1);
    assert_eq!(snaps[0].kind, SnapKind::Grid);
    assert_eq!(snaps[0].position, [60.0, 60.0]);
}

#[test]
fn a_nearer_point_wins_over_a_previously_acquired_point() {
    let mut model = empty_model();
    point(&mut model, "a", [0.0, 0.0]);
    point(&mut model, "b", [1.0, 0.0]);
    let held = grid_snaps(&model, [0.1, 0.0], None)[0].clone();
    assert_eq!(held.reference.id, "a");
    // Both remain available, but the point nearer the cursor now comes first.
    let snaps = grid_snaps(&model, [0.6, 0.0], Some(&held));
    assert_eq!(snaps[0].reference.id, "b");
    assert!(snaps.iter().any(|snap| snap.reference.id == "a"));
}

// Points come first: a point, centre, midpoint, intersection or tangent
// point in reach wins over any edge, however near the edge passes, and reaches a little farther.

#[test]
fn a_vertex_in_reach_beats_a_nearer_edge() {
    let mut model = empty_model();
    point(&mut model, "start", [-5.0, 0.0]);
    point(&mut model, "end", [5.0, 0.0]);
    point(&mut model, "near_vertex", [0.3, 0.1]);
    line(&mut model, "edge", "start", "end");
    let snaps = grid_snaps(&model, [0.2, 0.02], None);
    assert_eq!(snaps[0].kind, SnapKind::Point, "{:?}", snaps[0]);
    assert_eq!(snaps[0].reference.id, "near_vertex");
    // The edge's own midpoint, 2 px off, is the next point; the edge itself is still offered.
    assert_eq!(snaps[1].kind, SnapKind::Midpoint);
    let edge = snaps
        .iter()
        .find(|snap| snap.kind == SnapKind::Segment)
        .unwrap();
    assert!((edge.distance_px - 0.2).abs() < 1e-9);
    assert!(edge.distance_px < snaps[0].distance_px);
}

#[test]
fn a_line_end_wins_from_inside_its_line() {
    let mut model = empty_model();
    point(&mut model, "start", [-5.0, 0.0]);
    point(&mut model, "end", [5.0, 0.0]);
    line(&mut model, "edge", "start", "end");
    // Half a pixel above the line, 5 px short of its end: the line is ten times nearer.
    let snaps = grid_snaps(&model, [4.5, 0.05], None);
    assert_eq!(snaps[0].kind, SnapKind::Point, "{:?}", snaps[0]);
    assert_eq!(snaps[0].reference.id, "end");
    assert_eq!(snaps[0].position, [5.0, 0.0]);
    // Out of the end's reach the line takes over, and its nearest point follows the cursor.
    let along = grid_snaps(&model, [3.0, 0.05], None);
    assert_eq!(along[0].kind, SnapKind::Segment, "{:?}", along[0]);
    assert!((along[0].position[0] - 3.0).abs() < 1e-9);
}

#[test]
fn a_point_acquires_from_farther_than_an_edge() {
    let settings = on_a_fine_grid();
    assert!(settings.point_acquire_px > settings.acquire_px);
    assert!(settings.point_release_px > settings.release_px);
    let mut model = empty_model();
    point(&mut model, "lone", [0.0, 0.0]);
    point(&mut model, "a", [-5.0, 2.0]);
    point(&mut model, "b", [5.0, 2.0]);
    line(&mut model, "edge", "a", "b");
    // 10 px from the point and from the line: past an edge's reach, inside a point's.
    let snaps = grid_snaps(&model, [0.0, 1.0], None);
    assert_eq!(snaps[0].kind, SnapKind::Point, "{:?}", snaps[0]);
    assert_eq!(snaps[0].reference.id, "lone");
    assert!(!snaps.iter().any(|snap| snap.kind == SnapKind::Segment));
    // 13 px: out of the point's reach too, so the grid is the fallback.
    let past = grid_snaps(&model, [1.3, 0.0], None);
    assert_eq!(past[0].kind, SnapKind::Grid, "{:?}", past[0]);
}

#[test]
fn a_held_vertex_keeps_the_snap_until_its_release_reach() {
    let mut model = empty_model();
    point(&mut model, "start", [-5.0, 0.0]);
    point(&mut model, "end", [5.0, 0.0]);
    point(&mut model, "post", [2.0, 1.4]);
    line(&mut model, "edge", "start", "end");
    let held = grid_snaps(&model, [2.0, 1.4], None)[0].clone();
    assert_eq!(held.reference.id, "post");
    // On the line, 14 px from the post: past its acquire reach, inside its release reach.
    let free = grid_snaps(&model, [2.0, 0.0], None);
    assert_eq!(free[0].kind, SnapKind::Segment, "{:?}", free[0]);
    let kept = grid_snaps(&model, [2.0, 0.0], Some(&held));
    assert_eq!(kept[0].reference.id, "post", "{:?}", kept[0]);
    // 17 px: released, and the line under the cursor wins.
    let released = grid_snaps(&model, [2.0, -0.3], Some(&held));
    assert_eq!(released[0].kind, SnapKind::Segment, "{:?}", released[0]);
}

#[test]
fn geometry_uses_the_explicit_cursor_instead_of_the_moved_anchor() {
    let mut model = empty_model();
    point(&mut model, "at_anchor", [-20.0, -10.0]);
    point(&mut model, "at_cursor", [30.0, 10.0]);
    let screen = fine_screen();
    let snaps = query_snaps(
        &model.document,
        [-20.0, -10.0],
        &screen,
        screen.project([30.1, 10.0]),
        &on_a_fine_grid(),
        None,
        &[],
        None,
        None,
    )
    .unwrap();
    assert_eq!(snaps[0].reference.id, "at_cursor");
    assert!((snaps[0].distance_px - 1.0).abs() < 1e-9);
}

#[test]
fn a_coarse_rotated_grid_is_absolute_at_the_sketch_origin() {
    let mut model = empty_model();
    model.document.drawing_axis_angle = std::f64::consts::FRAC_PI_6;
    let (sin, cos) = model.document.drawing_axis_angle.sin_cos();
    let to_local = |p: [f64; 2]| [cos * p[0] - sin * p[1], sin * p[0] + cos * p[1]];
    let settings = SnapSettings {
        grid_step: Some(10.0),
        enabled_kinds: [SnapKind::Grid].into_iter().collect(),
        ..SnapSettings::default()
    };
    for anchor in [None, Some([17.3, -44.1])] {
        let snaps = query_snaps(
            &model.document,
            to_local([-14.0, 16.0]),
            &fine_screen(),
            None,
            &settings,
            None,
            &[],
            None,
            anchor,
        )
        .unwrap();
        assert_eq!(snaps.len(), 1);
        assert_eq!(snaps[0].kind, SnapKind::Grid);
        let expected = to_local([-10.0, 20.0]);
        assert!(
            (snaps[0].position[0] - expected[0]).hypot(snaps[0].position[1] - expected[1]) < 1e-10
        );
        assert!(snaps[0].distance_px > settings.release_px);
    }
}

#[test]
fn four_loose_lines_are_one_original_closed_face() {
    let mut model = empty_model();
    rectangle(&mut model, "wire", [-20.0, -10.0], [20.0, 10.0]);
    model.operations.clear();
    for entity in &mut model.document.entities {
        if let Entity::Line { extension, .. } = entity {
            *extension = "infinite_support".into();
        }
    }
    let selected = eas3l_sketch::faces::closed_shape_model(&model).unwrap();
    assert!(model.operations.is_empty());
    assert!(selected.output_id.is_none());
    assert_eq!(selected.operations.len(), 1);
    let operation = &selected.operations[0];
    assert_eq!(operation.kind, OperationKind::Path);
    let profile = compile_profile(&selected, Some(&operation.id)).unwrap();
    assert!(profile.evaluate([0.0, 0.0]).unwrap() < 0.0);
    assert_eq!(
        query_selection_hits(
            FACES,
            &selected.document,
            Some(&profile),
            [0.0; 2],
            &screen(),
            None,
            8.0
        )
        .unwrap()
        .len(),
        1
    );
    // Stable source identity through an edit, and no duplicate discovery after publication.
    let published = eas3l_sketch::faces::closed_shape_model(&selected).unwrap();
    assert_eq!(published.operations.len(), 1);
    let mut moved = model.clone();
    for point in &mut moved.document.points {
        point.position[0] += 7.0;
    }
    assert_eq!(
        eas3l_sketch::faces::closed_shape_model(&moved)
            .unwrap()
            .operations[0]
            .id,
        operation.id
    );
}

#[test]
fn open_lines_and_extended_supports_do_not_create_a_face() {
    let mut model = empty_model();
    rectangle(&mut model, "wire", [-20.0, -10.0], [20.0, 10.0]);
    model.operations.clear();
    model.document.entities.pop();
    for entity in &mut model.document.entities {
        if let Entity::Line { extension, .. } = entity {
            *extension = "infinite_support".into();
        }
    }
    assert!(eas3l_sketch::faces::closed_shape_operations(&model)
        .unwrap()
        .is_empty());
    point(&mut model, "gap", [-20.0, -9.999]);
    line(&mut model, "almost_closed", "wire:3", "gap");
    assert!(eas3l_sketch::faces::closed_shape_operations(&model)
        .unwrap()
        .is_empty());
}

#[test]
fn a_closed_outline_can_mix_an_arc_and_a_line() {
    let mut model = empty_model();
    point(&mut model, "a", [-10.0, 0.0]);
    point(&mut model, "b", [10.0, 0.0]);
    point(&mut model, "center", [0.0, 0.0]);
    line(&mut model, "bottom", "a", "b");
    model.document.entities.push(Entity::Arc {
        id: "rim".into(),
        start: "b".into(),
        end: "a".into(),
        center: "center".into(),
        clockwise: false,
        construction: false,
        extension: "tangent_rays".into(),
    });
    let selected = eas3l_sketch::faces::closed_shape_model(&model).unwrap();
    assert_eq!(selected.operations.len(), 1);
    let profile = compile_profile(&selected, Some(&selected.operations[0].id)).unwrap();
    assert!(profile.evaluate([0.0, 5.0]).unwrap() < 0.0);
    assert!(profile.evaluate([0.0, -5.0]).unwrap() > 0.0);
}

#[test]
fn a_dangling_branch_does_not_remove_a_closed_outline() {
    let mut model = empty_model();
    rectangle(&mut model, "wire", [-20.0, -10.0], [20.0, 10.0]);
    model.operations.clear();
    point(&mut model, "spur", [-30.0, -20.0]);
    line(&mut model, "branch", "wire:0", "spur");
    let operations = eas3l_sketch::faces::closed_shape_operations(&model).unwrap();
    assert_eq!(operations.len(), 1);
    assert!(!operations[0].source_ids().contains(&"branch".into()));
}

fn near(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-9
}

#[test]
fn a_face_centre_is_the_centroid_of_its_area_with_its_holes_taken_out() {
    let mut model = empty_model();
    rectangle(&mut model, "box", [-40.0, -20.0], [20.0, 10.0]);
    let centers = face_centers(&compile_profile(&model, Some("box")).unwrap()).unwrap();
    assert_eq!(centers.len(), 1);
    assert!(near(centers[0].1, [-10.0, -5.0]), "{centers:?}");
    // A half disc's lies 4r/3pi above its chord.
    let model = half_disc_with_a_notch();
    let centers = face_centers(&compile_profile(&model, Some("disc")).unwrap()).unwrap();
    assert!(near(centers[0].1, [0.0, 40.0 / PI]), "{centers:?}");
    // A hole away from a plate's middle moves the plate's the other way.
    let mut model = empty_model();
    rectangle(&mut model, "plate", [-30.0, -20.0], [30.0, 20.0]);
    circle(&mut model, "hole", [10.0, 0.0], 8.0);
    combine(
        &mut model,
        "cut",
        OperationKind::Difference,
        "plate",
        "hole",
        0.0,
    );
    let centers = face_centers(&compile_profile(&model, None).unwrap()).unwrap();
    let hole = PI * 64.0;
    assert_eq!(centers.len(), 1);
    assert!(
        near(centers[0].1, [-10.0 * hole / (2400.0 - hole), 0.0]),
        "{centers:?}"
    );
}

#[test]
fn a_closed_shape_offers_its_centre_unless_a_point_is_there_or_a_move_reshapes_it() {
    let mut model = empty_model();
    rectangle(&mut model, "box", [-40.0, -20.0], [20.0, 10.0]);
    circle(&mut model, "ring", [50.0, 50.0], 20.0);
    let shapes: Vec<_> = ["box", "ring"]
        .into_iter()
        .map(|id| compile_profile(&model, Some(id)).unwrap())
        .collect();
    let faces: Vec<&CompiledProfile> = shapes.iter().collect();
    let snaps = |local: [f64; 2], faces: &[&CompiledProfile], stretched: &[String]| {
        query_drawn_snaps(
            &model.document,
            None,
            faces,
            local,
            &screen(),
            None,
            &SnapSettings::default(),
            None,
            &its_own(),
            stretched,
            None,
            None,
            None,
        )
        .unwrap()
    };
    let centre = |snaps: Vec<SnapCandidate>| {
        snaps
            .into_iter()
            .filter(|s| s.kind == SnapKind::Center)
            .collect::<Vec<_>>()
    };
    let hits = snaps([-9.0, -4.0], &faces, &[]);
    assert_eq!(hits[0].kind, SnapKind::Center);
    assert!(near(hits[0].position, [-10.0, -5.0]), "{hits:?}");
    let key = &profile_faces(&shapes[0]).unwrap()[0].key;
    assert_eq!(
        hits[0].reference,
        SelectionRef::new("operation", "box", key)
    );
    assert_eq!(hits[0].relation.as_deref(), Some("face_center"));
    assert!(hits[0].point_id.is_none());
    // Without the shapes' own profiles there is no face to have a centre.
    assert!(centre(snaps([-9.0, -4.0], &[], &[])).is_empty());
    // The circle's centre is its point: one target, which shares that point.
    let on_ring = centre(snaps([51.0, 51.0], &faces, &[]));
    assert_eq!(on_ring.len(), 1, "{on_ring:?}");
    assert_eq!(on_ring[0].point_id.as_deref(), Some("ring:center"));
    // A move that stretches the box would leave its centre behind: it offers none.
    assert!(centre(snaps([-9.0, -4.0], &faces, &["box:edge0".into()])).is_empty());
}
