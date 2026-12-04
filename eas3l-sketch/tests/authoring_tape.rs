use eas3l_model::sketch::{
    Constraint, ConstraintKind, ConstraintProvenance, Entity, Model, OperationKind, Workspace,
};
use eas3l_sketch::{
    commands,
    compiler::compile_profile,
    document::validate_model,
    interaction::{DrawingIntent, DrawingKind, DrawingPoint},
    tape,
};
use serde_json::json;
use std::collections::BTreeMap;

fn model() -> Model {
    let mut model = Model::new("sketch");
    model.document.domain.minimum = [-100.0; 2];
    model.document.domain.maximum = [100.0; 2];
    model
}

fn intent(
    model: &Model,
    kind: DrawingKind,
    a: [f64; 2],
    b: [f64; 2],
    parameter: Option<(&str, f64)>,
) -> DrawingIntent {
    DrawingIntent {
        kind,
        points: vec![
            DrawingPoint {
                position: a,
                point_id: None,
                snap: None,
            },
            DrawingPoint {
                position: b,
                point_id: None,
                snap: None,
            },
        ],
        parameters: parameter
            .map(|(name, value)| vec![(name.into(), value)])
            .unwrap_or_default(),
        observed_document_id: model.id().into(),
        observed_revision: model.revision(),
    }
}
fn command(model: &Model, packet: serde_json::Value) -> Result<Model, commands::CommandError> {
    let command = serde_json::from_value(packet).expect("valid command packet");
    let workspace = Workspace::default().with_sketch(model.clone(), true);
    Ok(commands::apply_command(&workspace, &command)?
        .0
        .sketch(Some(model.id()))
        .unwrap()
        .clone())
}
fn draw(
    model: &Model,
    id: &str,
    kind: DrawingKind,
    a: [f64; 2],
    b: [f64; 2],
    parameter: Option<(&str, f64)>,
    boolean: &str,
    side: &str,
) -> Model {
    let intent = intent(model, kind, a, b, parameter);
    command(model, json!({"kind":"APPLY_DRAWING","sketch_id":model.id(),"intent":intent,"id_base":id,"boolean":boolean,"linear":true,"side":side})).unwrap()
}
fn field(model: &Model, point: [f64; 2]) -> f64 {
    compile_profile(model, None)
        .unwrap()
        .evaluate(point)
        .unwrap()
}
fn rectangle(model: &Model, id: &str, a: [f64; 2], b: [f64; 2], boolean: &str) -> Model {
    draw(
        model,
        id,
        DrawingKind::Rectangle,
        a,
        b,
        None,
        boolean,
        "MIDDLE",
    )
}
fn circle(model: &Model, id: &str, center: [f64; 2], radius: f64, boolean: &str) -> Model {
    draw(
        model,
        id,
        DrawingKind::Circle,
        center,
        [center[0] + radius, center[1]],
        Some(("radius", radius)),
        boolean,
        "MIDDLE",
    )
}

#[test]
fn ordered_boolean_moves_change_the_fold_and_preserve_ids() {
    let base = rectangle(&model(), "a", [-20., -20.], [20., 20.], "UNION");
    let cut = circle(&base, "b", [0., 0.], 10., "DIFFERENCE");
    let model = rectangle(&cut, "c", [-5., -5.], [5., 5.], "UNION");
    assert!(field(&model, [0., 0.]) < 0.);
    let output = model.output_id.clone();
    let moved = command(
        &model,
        json!({"kind":"MOVE_TAPE","sketch_id":"sketch","entries":["c"],"direction":"UP"}),
    )
    .unwrap();
    assert!(field(&moved, [0., 0.]) > 0.);
    assert_eq!(
        model.document,
        moved.document.clone().tap_revision(model.document.revision)
    );
    assert_eq!(moved.output_id, output);
    assert_eq!(
        tape::entries(&moved)
            .unwrap()
            .iter()
            .map(|e| e.id.as_str())
            .collect::<Vec<_>>(),
        ["a", "c", "b"]
    );
    assert_eq!(
        moved
            .operation(moved.output_id.as_deref().unwrap())
            .unwrap()
            .kind,
        OperationKind::Difference
    );
    let no_op = command(
        &moved,
        json!({"kind":"MOVE_TAPE","sketch_id":"sketch","entries":["a"],"direction":"TOP"}),
    )
    .unwrap();
    assert_eq!(no_op, moved);
    let lowered = command(
        &moved,
        json!({"kind":"MOVE_TAPE","sketch_id":"sketch","entries":["a","c"],"direction":"BOTTOM"}),
    )
    .unwrap();
    assert_eq!(
        tape::entries(&lowered)
            .unwrap()
            .iter()
            .map(|e| e.id.as_str())
            .collect::<Vec<_>>(),
        ["b", "a", "c"]
    );
    assert!(tape::entries(&lowered).unwrap()[0].is_base);
    assert_eq!(tape::entries(&lowered).unwrap()[0].boolean, "DIFFERENCE");
}

trait RevisionCopy {
    fn tap_revision(self, revision: u64) -> Self;
}
impl RevisionCopy for eas3l_model::sketch::Document {
    fn tap_revision(mut self, revision: u64) -> Self {
        self.revision = revision;
        self
    }
}

#[test]
fn separate_resets_material_without_losing_old_prefix() {
    let a = rectangle(&model(), "a", [-20., -20.], [20., 20.], "UNION");
    let old_prefix = tape::entries(&a).unwrap()[0].join_id.clone();
    let b = circle(&a, "b", [50., 0.], 5., "SEPARATE");
    assert!(field(&b, [0., 0.]) > 0.);
    assert!(field(&b, [50., 0.]) < 0.);
    assert!(
        compile_profile(&b, Some(&old_prefix))
            .unwrap()
            .evaluate([0., 0.])
            .unwrap()
            < 0.
    );
    let roundtrip: Model =
        eas3l_sketch::json::from_json(&eas3l_sketch::json::to_json(&b).unwrap()).unwrap();
    validate_model(&roundtrip).unwrap();
    assert_eq!(roundtrip, b);
}

#[test]
fn line_sides_cut_beyond_finite_endpoints_in_the_canonical_region() {
    let a = rectangle(&model(), "a", [-80., -80.], [80., 80.], "UNION");
    let b = draw(
        &a,
        "line",
        DrawingKind::Line,
        [-5., 0.],
        [5., 0.],
        None,
        "DIFFERENCE",
        "LEFT",
    );
    assert!(field(&b, [60., -50.]) < 0.);
    assert!(field(&b, [60., 50.]) > 0.);
    let profile = compile_profile(&b, None).unwrap();
    assert!(profile.region.is_some());
    let side_id = tape::entries(&b).unwrap()[1].operation_id.clone().unwrap();
    assert!(
        compile_profile(&b, Some(&side_id))
            .unwrap()
            .evaluate([60., 50.])
            .unwrap()
            < 0.
    );
    let right = command(
        &b,
        json!({"kind":"CHANGE_TAPE_ENTRY","sketch_id":"sketch","entry_id":"line","side":"RIGHT"}),
    )
    .unwrap();
    assert!(field(&right, [60., 50.]) < 0.);
    assert!(field(&right, [60., -50.]) > 0.);
}

#[test]
fn reversed_arc_direction_and_opposite_side_have_the_same_field() {
    let a = draw(
        &model(),
        "arc",
        DrawingKind::Arc,
        [-10., 0.],
        [10., 0.],
        Some(("sagitta", 5.)),
        "UNION",
        "LEFT",
    );
    let b = draw(
        &model(),
        "arc",
        DrawingKind::Arc,
        [10., 0.],
        [-10., 0.],
        Some(("sagitta", -5.)),
        "UNION",
        "RIGHT",
    );
    assert!(field(&a, [0., 50.]) < 0.);
    assert!(field(&a, [0., -50.]) > 0.);
    for x in [-70., -20., 0., 20., 70.] {
        for y in [-70., -30., 10., 30., 70.] {
            assert!(
                (field(&a, [x, y]) - field(&b, [x, y])).abs() < 1e-8,
                "{x},{y}"
            );
        }
    }
    let plate = rectangle(&model(), "plate", [-80., -90.], [80., 90.], "UNION");
    let cut = draw(
        &plate,
        "arc",
        DrawingKind::Arc,
        [-10., 0.],
        [10., 0.],
        Some(("sagitta", 5.)),
        "DIFFERENCE",
        "LEFT",
    );
    assert!(field(&cut, [-60., -40.]) > 0.);
    assert!(field(&cut, [-60., -80.]) < 0.);
}

#[test]
fn middle_needs_three_closed_finite_entities_and_preserves_shared_points() {
    let a = draw(
        &model(),
        "a",
        DrawingKind::Line,
        [-10., 0.],
        [10., 0.],
        None,
        "UNION",
        "MIDDLE",
    );
    let b = draw(
        &a,
        "b",
        DrawingKind::Line,
        [10., 0.],
        [0., 10.],
        None,
        "UNION",
        "MIDDLE",
    );
    assert!(b.output_id.is_none());
    let mut closing = intent(&b, DrawingKind::Line, [0., 10.], [-10., 0.], None);
    closing.points[0].point_id = Some("b:p1".into());
    closing.points[1].point_id = Some("a:p0".into());
    let c=command(&b,json!({"kind":"APPLY_DRAWING","sketch_id":"sketch","intent":closing,"id_base":"c","linear":true,"side":"MIDDLE"})).unwrap();
    let entries = tape::entries(&c).unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].kind, "PATH");
    assert_eq!(entries[0].source_ids.len(), 3);
    assert_eq!(c.document.points.len(), 4);
    assert!(field(&c, [0., 3.]) < 0.);
    let arc = draw(
        &model(),
        "arc",
        DrawingKind::Arc,
        [-10., 0.],
        [10., 0.],
        Some(("sagitta", 5.)),
        "UNION",
        "MIDDLE",
    );
    let lens = draw(
        &arc,
        "chord",
        DrawingKind::Line,
        [10., 0.],
        [-10., 0.],
        None,
        "UNION",
        "MIDDLE",
    );
    assert!(lens.output_id.is_none(), "two entities must not auto-fill");
    let line = draw(
        &arc,
        "line",
        DrawingKind::Line,
        [10., 0.],
        [0., -10.],
        None,
        "UNION",
        "MIDDLE",
    );
    let mixed = draw(
        &line,
        "back",
        DrawingKind::Line,
        [0., -10.],
        [-10., 0.],
        None,
        "UNION",
        "MIDDLE",
    );
    assert_eq!(tape::entries(&mixed).unwrap()[0].source_ids.len(), 3);
    assert!(field(&mixed, [0., 0.]) < 0.);
}

#[test]
fn make_face_can_reuse_a_whole_existing_finite_edge() {
    let plate = rectangle(&model(), "plate", [-10., -10.], [10., 10.], "UNION");
    let a = draw(
        &plate,
        "a",
        DrawingKind::Line,
        [-10., 10.],
        [0., 20.],
        None,
        "UNION",
        "MIDDLE",
    );
    let b = draw(
        &a,
        "b",
        DrawingKind::Line,
        [0., 20.],
        [10., 10.],
        None,
        "UNION",
        "MIDDLE",
    );
    let face=command(&b,json!({"kind":"MAKE_FACE","sketch_id":"sketch","references":["b:line","plate:edge2","a:line"],"id_base":"triangle","boolean":"UNION"})).unwrap();
    assert!(field(&face, [0., 15.]) < 0.);
    assert!(field(&face, [0., 0.]) < 0.);
    assert_eq!(tape::entries(&face).unwrap().len(), 2);
}

#[test]
fn ordinary_v1_fold_converts_to_individual_entries_and_keeps_old_roots() {
    let model = Model::new("sketch");
    let rect = commands::apply_drawing(
        &model,
        &intent(
            &model,
            DrawingKind::Rectangle,
            [-20., -20.],
            [20., 20.],
            None,
        ),
        "rect",
        "UNION",
        None,
        &BTreeMap::new(),
    )
    .unwrap()
    .model;
    let cut = commands::apply_drawing(
        &rect,
        &intent(
            &rect,
            DrawingKind::Circle,
            [0., 0.],
            [5., 0.],
            Some(("radius", 5.)),
        ),
        "circle",
        "DIFFERENCE",
        None,
        &BTreeMap::new(),
    )
    .unwrap()
    .model;
    let bytes = eas3l_sketch::json::to_json(&cut).unwrap();
    assert!(!bytes.contains("tape"));
    let entries = tape::entries(&cut).unwrap();
    assert_eq!(entries.len(), 2);
    let moved=command(&cut,json!({"kind":"MOVE_TAPE","sketch_id":"sketch","entries":[entries[1].id],"direction":"TOP"})).unwrap();
    assert_eq!(moved.version, 2);
    assert!(field(&moved, [0., 0.]) < 0.);
    for op in &cut.operations {
        assert_eq!(moved.operation(&op.id), Some(op));
    }
    assert!(
        compile_profile(&moved, cut.output_id.as_deref())
            .unwrap()
            .evaluate([0., 0.])
            .unwrap()
            > 0.
    );
    let mut invalid = moved.clone();
    invalid.version = 1;
    assert!(validate_model(&invalid).is_err());
}

#[test]
fn generated_output_editor_updates_tape_and_rotation_carries_intrinsic_axes_only() {
    let rect = rectangle(&model(), "rect", [-20., -10.], [20., 10.], "UNION");
    assert!(rect
        .constraints
        .iter()
        .all(|c| c.provenance == ConstraintProvenance::Intrinsic));
    let refs = rect
        .document
        .entities
        .iter()
        .map(|e| e.id().to_string())
        .collect::<Vec<_>>();
    let rotated = commands::transform_sources(
        &rect,
        &refs,
        [0., 0.],
        std::f64::consts::FRAC_PI_4,
        1.,
        [0., 0.],
        true,
    )
    .unwrap()
    .model;
    assert!((rotated.constraints[0].datum_angle - std::f64::consts::FRAC_PI_4).abs() < 1e-12);
    let partial = vec!["rect:edge0".into()];
    assert!(commands::transform_sources(
        &rect,
        &partial,
        [0., 0.],
        std::f64::consts::FRAC_PI_4,
        1.,
        [0., 0.],
        true
    )
    .is_err());
    let legacy = commands::apply_drawing(
        &Model::new("legacy"),
        &intent(
            &Model::new("legacy"),
            DrawingKind::Rectangle,
            [-20., -10.],
            [20., 10.],
            None,
        ),
        "rect",
        "UNION",
        None,
        &BTreeMap::new(),
    )
    .unwrap()
    .model;
    assert!(legacy
        .constraints
        .iter()
        .all(|c| c.provenance == ConstraintProvenance::Explicit));
    assert!(commands::transform_sources(
        &legacy,
        &partial,
        [0., 0.],
        std::f64::consts::FRAC_PI_4,
        1.,
        [0., 0.],
        true
    )
    .is_err());
    let turned_legacy = commands::transform_sources(
        &legacy,
        &refs,
        [0., 0.],
        std::f64::consts::FRAC_PI_4,
        1.,
        [0., 0.],
        true,
    )
    .unwrap()
    .model;
    assert!(turned_legacy
        .constraints
        .iter()
        .all(|c| (c.datum_angle - std::f64::consts::FRAC_PI_4).abs() < 1e-12));
    let mut manual = rect.clone();
    let c = Constraint::new(
        "manual",
        ConstraintKind::Horizontal,
        vec!["rect:edge0".into()],
    );
    manual.constraints.push(c);
    assert!(commands::transform_sources(
        &manual,
        &refs,
        [0., 0.],
        std::f64::consts::FRAC_PI_4,
        1.,
        [0., 0.],
        true
    )
    .is_err());
    let cut = circle(&rect, "circle", [0., 0.], 5., "DIFFERENCE");
    let output = cut.output_id.clone().unwrap();
    let smooth = commands::change_operation(
        &cut,
        &output,
        Some(OperationKind::SmoothDifference),
        None,
        Some(1.),
    )
    .unwrap()
    .model;
    assert_eq!(
        smooth.operation(&output).unwrap().kind,
        OperationKind::SmoothDifference
    );
    assert_eq!(
        tape::entries(&smooth).unwrap()[1].boolean,
        "SMOOTH_DIFFERENCE"
    );
    assert_eq!(
        compile_profile(&smooth, None)
            .unwrap()
            .program
            .instructions()
            .len(),
        compile_profile(&smooth, Some(&tape::entries(&smooth).unwrap()[1].join_id))
            .unwrap()
            .program
            .instructions()
            .len()
    );
}

#[test]
fn saved_tape_sources_and_public_side_extension_flags_are_checked() {
    let rect = rectangle(&model(), "rect", [-20., -10.], [20., 10.], "UNION");
    let combined = circle(&rect, "circle", [0., 0.], 5., "DIFFERENCE");
    let mut wrong_sources = combined.clone();
    wrong_sources.tape.as_mut().unwrap().entries[0].source_ids = vec!["circle:circle".into()];
    assert_eq!(
        validate_model(&wrong_sources).unwrap_err().code,
        "INVALID_TAPE"
    );
    for (kind, parameter) in [
        (DrawingKind::Line, None),
        (DrawingKind::Arc, Some(("sagitta", 5.))),
    ] {
        let mut public = draw(
            &model(),
            "side",
            kind,
            [-10., 0.],
            [10., 0.],
            parameter,
            "UNION",
            "LEFT",
        );
        public.tape = None;
        validate_model(&public).unwrap();
        for entity in &mut public.document.entities {
            match entity {
                eas3l_model::sketch::Entity::Line { extension, .. }
                | eas3l_model::sketch::Entity::Arc { extension, .. } => *extension = "none".into(),
                _ => {}
            }
        }
        assert_eq!(
            validate_model(&public).unwrap_err().code,
            "INVALID_EXTENSION"
        );
    }
}

fn pick(model: &Model, point: [f64; 2], boolean: &str) -> Result<Model, commands::CommandError> {
    command(
        model,
        json!({"kind":"CHOOSE_REGION","sketch_id":model.id(),"point":point,"id_base":"picked","boolean":boolean}),
    )
}

/// Two rectangles that overlap in x 10..20: `a` alone at the origin, `b` alone at x 30.
fn overlapping(second: &str) -> Model {
    let a = rectangle(&model(), "a", [-20., -20.], [20., 20.], "UNION");
    rectangle(&a, "b", [10., -10.], [40., 10.], second)
}

#[test]
fn a_chosen_region_joins_the_output_with_its_boolean() {
    // Union adds a region outside the output: what the cut left of `b`.
    let cut = overlapping("DIFFERENCE");
    assert!(field(&cut, [30., 0.]) > 0.);
    let added = pick(&cut, [30., 0.], "UNION").unwrap();
    assert!(field(&added, [30., 0.]) < 0.);
    assert!(field(&added, [15., 0.]) > 0.);
    assert!(field(&added, [0., 0.]) < 0.);
    let entry = tape::entries(&added).unwrap().pop().unwrap();
    assert_eq!(
        (entry.id.as_str(), entry.boolean.as_str()),
        ("picked", "UNION")
    );
    assert_eq!(
        cut.document,
        added.document.clone().tap_revision(cut.document.revision)
    );

    // Difference cuts a region out of it, Intersection keeps only it, Separate starts over.
    let joined = overlapping("UNION");
    let removed = pick(&joined, [15., 0.], "DIFFERENCE").unwrap();
    assert!(field(&removed, [15., 0.]) > 0.);
    assert!(field(&removed, [0., 0.]) < 0. && field(&removed, [30., 0.]) < 0.);
    let kept = pick(&joined, [30., 0.], "INTERSECTION").unwrap();
    assert!(field(&kept, [30., 0.]) < 0.);
    assert!(field(&kept, [15., 0.]) > 0. && field(&kept, [0., 0.]) > 0.);
    let alone = pick(&cut, [15., 0.], "SEPARATE").unwrap();
    assert!(field(&alone, [15., 0.]) < 0.);
    assert!(field(&alone, [0., 0.]) > 0. && field(&alone, [30., 0.]) > 0.);

    // The Boolean stays editable as any other entry's.
    let flipped = command(
        &added,
        json!({"kind":"CHANGE_TAPE_ENTRY","sketch_id":"sketch","entry_id":"picked","boolean":"SEPARATE"}),
    )
    .unwrap();
    assert!(field(&flipped, [30., 0.]) < 0. && field(&flipped, [0., 0.]) > 0.);
}

#[test]
fn a_chosen_region_that_would_change_nothing_refuses() {
    let cut = overlapping("DIFFERENCE");
    for (point, boolean, code) in [
        ([0., 0.], "UNION", "INSIDE_TARGET"),
        ([30., 0.], "DIFFERENCE", "OUTSIDE_TARGET"),
        ([30., 0.], "INTERSECTION", "OUTSIDE_TARGET"),
        ([0., 0.], "XOR", "INVALID_OPERATION"),
    ] {
        assert_eq!(pick(&cut, point, boolean).unwrap_err().error.code, code);
    }
    // Without the field the command still refines the output, as before.
    let refined = command(
        &cut,
        json!({"kind":"CHOOSE_REGION","sketch_id":"sketch","point":[0., 15.],"id_base":"picked"}),
    )
    .unwrap();
    assert_eq!(
        tape::entries(&refined).unwrap().pop().unwrap().boolean,
        "INTERSECTION"
    );
}

#[test]
fn a_chosen_region_with_a_boolean_orders_an_old_graph() {
    let model = Model::new("sketch");
    let rect = commands::apply_drawing(
        &model,
        &intent(
            &model,
            DrawingKind::Rectangle,
            [-20., -20.],
            [20., 20.],
            None,
        ),
        "rect",
        "UNION",
        None,
        &BTreeMap::new(),
    )
    .unwrap()
    .model;
    let cut = commands::apply_drawing(
        &rect,
        &intent(
            &rect,
            DrawingKind::Circle,
            [0., 0.],
            [5., 0.],
            Some(("radius", 5.)),
        ),
        "circle",
        "DIFFERENCE",
        None,
        &BTreeMap::new(),
    )
    .unwrap()
    .model;
    assert!(cut.tape.is_none());
    let filled = pick(&cut, [0., 0.], "UNION").unwrap();
    assert_eq!(filled.version, 2);
    assert!(field(&filled, [0., 0.]) < 0.);
    assert_eq!(tape::entries(&filled).unwrap().len(), 3);
    for op in &cut.operations {
        assert_eq!(filled.operation(&op.id), Some(op));
    }
}

/// An arc from (-10, 0) to (10, 0), 5 high, with material to its left: above it.
fn bulge() -> Model {
    draw(
        &model(),
        "arc",
        DrawingKind::Arc,
        [-10., 0.],
        [10., 0.],
        Some(("sagitta", 5.)),
        "UNION",
        "LEFT",
    )
}
/// The sketch's one arc: its id, its start, end and centre points, and its stored side.
fn arc_of(model: &Model) -> (String, [String; 3], bool) {
    model
        .document
        .entities
        .iter()
        .find_map(|entity| match entity {
            Entity::Arc {
                id,
                start,
                end,
                center,
                clockwise,
                ..
            } => Some((
                id.clone(),
                [start.clone(), end.clone(), center.clone()],
                *clockwise,
            )),
            _ => None,
        })
        .expect("an arc")
}
fn at(model: &Model, point: &str) -> [f64; 2] {
    model.document.point(point).expect("a point").position
}
fn bend(model: &Model, sagitta: f64, exact: bool) -> Result<Model, commands::CommandError> {
    let (arc, ..) = arc_of(model);
    command(
        model,
        json!({"kind":"SET_ARC_SAGITTA","sketch_id":model.id(),"arc_id":arc,"sagitta":sagitta,"exact":exact}),
    )
}

#[test]
fn an_arc_bends_between_its_ends_and_turns_to_the_other_side() {
    let drawn = bulge();
    let (arc, [start, end, center], clockwise) = arc_of(&drawn);
    assert!(clockwise);
    assert!(field(&drawn, [0., 1.]) > 0., "under the arc");
    let higher = bend(&drawn, 8., true).unwrap();
    assert_eq!(higher.revision(), drawn.revision() + 1);
    // The ends stay where they are, to the bit: a bend moves the centre alone.
    assert_eq!(at(&higher, &start), [-10., 0.]);
    assert_eq!(at(&higher, &end), [10., 0.]);
    // Half the chord is 10, so a height of 8 has the radius (100 + 64) / 16.
    let radius = 10.25;
    let middle = at(&higher, &center);
    assert!(
        middle[0].abs() < 1e-12 && (middle[1] - (8. - radius)).abs() < 1e-12,
        "{middle:?}"
    );
    assert!(arc_of(&higher).2);
    assert!(field(&higher, [0., 7.]) > 0., "under the higher arc");
    assert!(field(&higher, [0., 9.]) < 0.);

    // A height of the other sign: the centre crosses the chord and the arc turns over.
    let under = bend(&higher, -3., true).unwrap();
    assert_eq!(at(&under, &start), [-10., 0.]);
    assert_eq!(at(&under, &end), [10., 0.]);
    let radius = (100. + 9.) / 6.;
    let middle = at(&under, &center);
    assert!(
        middle[0].abs() < 1e-12 && (middle[1] - (radius - 3.)).abs() < 1e-12,
        "{middle:?}"
    );
    let (same, points, clockwise) = arc_of(&under);
    assert!(!clockwise);
    // The same arc, points, tape entry and output: only its shape changed.
    assert_eq!(same, arc);
    assert_eq!(points, [start, end, center]);
    assert_eq!(under.tape, drawn.tape);
    assert_eq!(under.operations, drawn.operations);
    assert_eq!(under.output_id, drawn.output_id);
    // Left of start to end is still above: the material now reaches down to the arc.
    assert!(field(&under, [0., 1.]) < 0.);
    assert!(field(&under, [0., -2.]) < 0.);
    assert!(field(&under, [0., -4.]) > 0.);
}

#[test]
fn an_arc_bend_refuses_what_is_no_minor_arc() {
    let drawn = bulge();
    let (arc, [start, end, center], _) = arc_of(&drawn);
    for sagitta in [0., 10.5, -10.5] {
        assert_eq!(
            bend(&drawn, sagitta, false).unwrap_err().error.code,
            "INVALID_GEOMETRY",
            "{sagitta}"
        );
    }
    for sagitta in [f64::NAN, f64::INFINITY] {
        assert!(commands::set_arc_sagitta(&drawn, &arc, sagitta, false).is_err());
    }
    // A half circle is the most a stored arc holds, on either side.
    for sagitta in [10., -10.] {
        let half = bend(&drawn, sagitta, true).unwrap();
        assert_eq!(at(&half, &start), [-10., 0.]);
        assert_eq!(at(&half, &end), [10., 0.]);
        let middle = at(&half, &center);
        assert!(
            middle[0].abs() < 1e-12 && middle[1].abs() < 1e-12,
            "{middle:?}"
        );
        assert_eq!(arc_of(&half).2, sagitta > 0.);
    }
    // Only an arc bends: a point or a missing source is refused.
    for id in [start.as_str(), "arc:missing"] {
        assert_eq!(
            commands::set_arc_sagitta(&drawn, id, 4., true)
                .unwrap_err()
                .error
                .code,
            "MISSING_SOURCE"
        );
    }
}

#[test]
fn a_driving_radius_holds_an_arc_against_a_bend() {
    let empty = model();
    let drawing = intent(
        &empty,
        DrawingKind::Arc,
        [-10., 0.],
        [10., 0.],
        Some(("sagitta", 5.)),
    );
    let driven = command(
        &empty,
        json!({"kind":"APPLY_DRAWING","sketch_id":"sketch","intent":drawing,"id_base":"arc","boolean":"UNION","linear":true,"side":"LEFT","driving_dimensions":{"radius":12.5}}),
    )
    .unwrap();
    let (_, [start, end, center], _) = arc_of(&driven);
    let radius = |model: &Model| {
        let (a, b) = (at(model, &start), at(model, &center));
        (a[0] - b[0]).hypot(a[1] - b[1])
    };
    assert!((radius(&driven) - 12.5).abs() < 1e-9);
    // An exact height the relation cannot hold is refused and nothing changes.
    assert_eq!(
        bend(&driven, 8., true).unwrap_err().error.code,
        "BLOCKED_BY_CONSTRAINTS"
    );
    // A pointer's height is limited instead. The ends are held, so the driven radius leaves
    // the arc where it is: the miss is never shared out between the centre and the ends.
    let limited = bend(&driven, 8., false).unwrap();
    assert_eq!(at(&limited, &start), [-10., 0.]);
    assert_eq!(at(&limited, &end), [10., 0.]);
    assert!(
        (radius(&limited) - 12.5).abs() < 1e-6,
        "{}",
        radius(&limited)
    );
    let middle = at(&limited, &center);
    assert!(
        middle[0].abs() < 1e-6 && (middle[1] + 7.5).abs() < 1e-6,
        "{middle:?}"
    );
    // Across the chord there is one arc of that radius between the same ends: its mirror.
    let turned = bend(&driven, -8., false).unwrap();
    assert_eq!(at(&turned, &start), [-10., 0.]);
    assert_eq!(at(&turned, &end), [10., 0.]);
    assert!(!arc_of(&turned).2);
    let middle = at(&turned, &center);
    assert!(
        middle[0].abs() < 1e-6 && (middle[1] - 7.5).abs() < 1e-6,
        "{middle:?}"
    );
    // The height the radius already gives is no conflict, and no relation is left behind.
    let same = bend(&driven, 5., true).unwrap();
    assert_eq!(same.document, driven.document);
    assert_eq!(turned.constraints, driven.constraints);
}

#[test]
fn a_bend_leaves_what_is_joined_to_the_arcs_end() {
    let drawn = bulge();
    let (_, [start, end, _], _) = arc_of(&drawn);
    let mut spoke = intent(&drawn, DrawingKind::Line, [10., 0.], [20., 5.], None);
    spoke.points[0].point_id = Some(end.clone());
    let joined = command(
        &drawn,
        json!({"kind":"APPLY_DRAWING","sketch_id":"sketch","intent":spoke,"id_base":"spoke","linear":true,"side":"MIDDLE"}),
    )
    .unwrap();
    let far = joined
        .document
        .points
        .iter()
        .find(|point| point.position == [20., 5.])
        .expect("the spoke's far end")
        .id
        .clone();
    assert_eq!(
        joined.document.points.len(),
        drawn.document.points.len() + 1
    );
    for sagitta in [9., -4.] {
        let bent = bend(&joined, sagitta, true).unwrap();
        assert_eq!(at(&bent, &start), [-10., 0.]);
        assert_eq!(at(&bent, &end), [10., 0.]);
        assert_eq!(at(&bent, &far), [20., 5.]);
        assert_eq!(arc_of(&bent).2, sagitta > 0.);
    }
}
