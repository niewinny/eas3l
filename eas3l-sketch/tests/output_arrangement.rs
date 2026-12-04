//! An output's region is read from an arrangement with no support past a closed ring, and it must
//! be the very region the full arrangement gives: the same spans, in the same order, byte for byte.
use eas3l_model::sketch::*;
use eas3l_sketch::commands::{apply_command, Command};
use eas3l_sketch::compiler::{compile_profile, region_packet};
use eas3l_sketch::faces::profile_faces;
use eas3l_sketch::topology::{build_arrangement, parameter, region_from_cells};

/// The region every source's supports would give, as the compiler used to read it, or why the
/// full arrangement refused.
fn full_arrangement_region(
    model: &Model,
    output: &str,
) -> Result<serde_json::Value, eas3l_sketch::SketchError> {
    let profile = compile_profile(model, Some(output)).unwrap();
    let arrangement = build_arrangement(&model.document, Some(&profile.source_ids))?;
    let mut kept = vec![];
    for cell in &arrangement.cells {
        if profile.fast_program.evaluate(cell.witness).unwrap() < 0.0 {
            kept.push(cell);
        }
    }
    Ok(region_packet(
        &region_from_cells(&arrangement, &kept, output).unwrap(),
    ))
}

/// The region holds exactly the program's material, off its boundary, on a lattice.
fn region_is_the_material(model: &Model, output: &str) {
    let profile = compile_profile(model, Some(output)).unwrap();
    let d = &model.document.domain;
    for i in 0..25 {
        for j in 0..25 {
            let p = [
                d.minimum[0] + (d.maximum[0] - d.minimum[0]) * (i as f64 + 0.31) / 25.0,
                d.minimum[1] + (d.maximum[1] - d.minimum[1]) * (j as f64 + 0.57) / 25.0,
            ];
            let program = profile.evaluate_fast(p).unwrap();
            if program.abs() < 1e-6 {
                continue;
            }
            assert_eq!(
                profile.evaluate(p).unwrap() < 0.0,
                program < 0.0,
                "operation {output} at {p:?}"
            );
        }
    }
}

/// Every operation compiled: its region is the full arrangement's, byte for byte, where that one
/// compiles too. Returns how many compared, and how many only the output arrangement compiles.
fn same_region(model: &Model) -> (usize, usize) {
    let (mut compared, mut rescued) = (0, 0);
    for op in &model.operations {
        let Ok(profile) = compile_profile(model, Some(&op.id)) else {
            continue;
        };
        let Some(region) = &profile.region else {
            continue;
        };
        region_is_the_material(model, &op.id);
        match full_arrangement_region(model, &op.id) {
            Ok(full) => {
                assert_eq!(region_packet(region), full, "operation {}", op.id);
                compared += 1;
            }
            Err(_) => rescued += 1,
        }
    }
    (compared, rescued)
}

/// A small generator: the crate takes no random dependency, and the seed is the case's name.
struct Numbers(u64);
impl Numbers {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as f64) / ((1_u64 << 31) as f64)
    }
    /// Never a round number, so no two lines of a case share a support by chance.
    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next()
    }
}

fn point(model: &mut Model, id: String, position: [f64; 2]) {
    model.document.points.push(Point {
        id,
        position,
        role: "authored".into(),
    });
}

fn line(model: &mut Model, id: &str, start: String, end: String) {
    model.document.entities.push(Entity::Line {
        id: id.into(),
        start,
        end,
        construction: false,
        extension: "infinite_support".into(),
    });
}

fn rectangle(model: &mut Model, id: &str, low: [f64; 2], high: [f64; 2]) {
    let corners = [low, [high[0], low[1]], high, [low[0], high[1]]];
    let mut ring = vec![];
    for (index, corner) in corners.into_iter().enumerate() {
        point(model, format!("{id}:{index}"), corner);
    }
    for index in 0..4 {
        let edge = format!("{id}:edge{index}");
        line(
            model,
            &edge,
            format!("{id}:{index}"),
            format!("{id}:{}", (index + 1) % 4),
        );
        ring.push(edge);
    }
    model.operations.push(Operation {
        id: id.into(),
        kind: OperationKind::Path,
        inputs: vec![],
        sources: vec![],
        rings: vec![ring],
        recipe: None,
        blend_width: 0.0,
    });
}

fn circle(model: &mut Model, id: &str, center: [f64; 2], radius: f64) {
    let center_id = format!("{id}:center");
    point(model, center_id.clone(), center);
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

/// A half disc: an arc over a chord, whose arc keeps tangent rays.
fn half_disc(model: &mut Model, id: &str, center: [f64; 2], radius: f64) {
    let (start, end, middle) = (
        format!("{id}:right"),
        format!("{id}:left"),
        format!("{id}:middle"),
    );
    point(model, start.clone(), [center[0] + radius, center[1]]);
    point(model, end.clone(), [center[0] - radius, center[1]]);
    point(model, middle.clone(), center);
    let chord = format!("{id}:chord");
    line(model, &chord, end.clone(), start.clone());
    let dome = format!("{id}:dome");
    model.document.entities.push(Entity::Arc {
        id: dome.clone(),
        start,
        end,
        center: middle,
        clockwise: false,
        construction: false,
        extension: "tangent_rays".into(),
    });
    model.operations.push(Operation {
        id: id.into(),
        kind: OperationKind::Path,
        inputs: vec![],
        sources: vec![],
        rings: vec![vec![chord, dome]],
        recipe: None,
        blend_width: 0.0,
    });
}

fn combine(model: &mut Model, id: String, kind: OperationKind, a: String, b: String) -> String {
    model.operations.push(Operation {
        id: id.clone(),
        kind,
        inputs: vec![a, b],
        sources: vec![],
        rings: vec![],
        recipe: None,
        blend_width: 0.0,
    });
    model.output_id = Some(id.clone());
    id
}

/// Shapes at random, joined in a chain with a random Boolean each.
fn random_model(seed: u64) -> Model {
    let mut numbers = Numbers(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut model = Model::new("random");
    model.document.domain = Domain {
        minimum: [-120.0; 2],
        maximum: [120.0; 2],
    };
    let shapes = 2 + (numbers.next() * 7.0) as usize;
    let mut output = None;
    for index in 0..shapes {
        let id = format!("shape{index}");
        let center = [numbers.between(-70.0, 70.0), numbers.between(-70.0, 70.0)];
        let size = numbers.between(6.0, 40.0);
        match (numbers.next() * 3.0) as u32 {
            0 => {
                let (width, height) = (size, numbers.between(6.0, 40.0));
                rectangle(
                    &mut model,
                    &id,
                    [center[0] - width, center[1] - height],
                    [center[0] + width, center[1] + height],
                );
                // The measuring corpus draws a relation set here; keep its sequence.
                numbers.next();
            }
            1 => circle(&mut model, &id, center, size),
            _ => half_disc(&mut model, &id, center, size),
        }
        output = Some(match output {
            None => id,
            Some(previous) => {
                let kind = match (numbers.next() * 3.0) as u32 {
                    0 => OperationKind::Union,
                    1 => OperationKind::Difference,
                    _ => OperationKind::Intersection,
                };
                combine(&mut model, format!("join{index}"), kind, previous, id)
            }
        });
    }
    model.output_id = output;
    model
}

#[test]
fn random_sketches_give_the_same_region_as_the_full_arrangement() {
    let (mut compared, mut rescued) = (0, 0);
    for seed in (0..80).chain([220]) {
        let (a, b) = same_region(&random_model(seed));
        compared += a;
        rescued += b;
    }
    assert!(compared > 200, "only {compared} operations compared");
    // Seed 220: supports crossing near each other leave the full arrangement a sliver of a cell,
    // and it refuses; the output arrangement has no such cell, and its region is the material.
    assert!(
        rescued > 0,
        "no operation that only the output arrangement compiles"
    );
}

#[test]
fn a_picked_region_keeps_the_supports_it_runs_along() {
    let mut model = Model::new("picked");
    model.document.domain = Domain {
        minimum: [-120.0; 2],
        maximum: [120.0; 2],
    };
    // A rectangle, and two free lines to cut a cell with.
    rectangle(&mut model, "plate", [-61.3, -47.1], [58.9, 44.7]);
    model.output_id = Some("plate".into());
    for (id, a, b) in [
        ("left", [-20.3, -90.1], [-13.7, 90.3]),
        ("right", [17.9, -91.2], [21.1, 88.8]),
    ] {
        point(&mut model, format!("{id}:a"), a);
        point(&mut model, format!("{id}:b"), b);
        line(&mut model, id, format!("{id}:a"), format!("{id}:b"));
    }
    let workspace = Workspace {
        sketches: vec![model.clone()],
        active_sketch_id: Some(model.id().to_string()),
        ..Default::default()
    };
    let command = Command::ChooseRegion {
        sketch_id: model.id().to_string(),
        point: [0.0, 0.0],
        id_base: "picked".into(),
        sources: None,
        restrict_to_output: true,
        boolean: None,
    };
    let (next, _created, _report) = apply_command(&workspace, &command).unwrap();
    let model = next.sketch(Some(model.id())).unwrap();
    assert!(model
        .operations
        .iter()
        .any(|op| op.kind == OperationKind::Pick));
    assert_eq!(same_region(model), (model.operations.len(), 0));
    // The band between the lines, within the plate.
    let profile = compile_profile(model, None).unwrap();
    assert!(profile.evaluate([0.0, 0.0]).unwrap() < 0.0);
    assert!(profile.evaluate([40.0, 0.0]).unwrap() > 0.0);
}

#[test]
fn far_apart_rectangles_on_one_line_are_no_overlap() {
    let mut model = Model::new("level");
    model.document.domain = Domain {
        minimum: [-120.0; 2],
        maximum: [120.0; 2],
    };
    rectangle(&mut model, "left", [-80.0, -20.0], [-40.0, 20.0]);
    rectangle(&mut model, "right", [40.0, -20.0], [80.0, 20.0]);
    combine(
        &mut model,
        "join".into(),
        OperationKind::Union,
        "left".into(),
        "right".into(),
    );
    let profile = compile_profile(&model, None).unwrap();
    assert!(profile.evaluate([-60.0, 0.0]).unwrap() < 0.0);
    assert!(profile.evaluate([60.0, 0.0]).unwrap() < 0.0);
    assert!(profile.evaluate([0.0, 0.0]).unwrap() > 0.0);
    assert_eq!(profile.region.as_ref().unwrap().loops.len(), 2);
}

fn wide(id: &str) -> Model {
    let mut model = Model::new(id);
    model.document.domain = Domain {
        minimum: [-120.0; 2],
        maximum: [120.0; 2],
    };
    model
}

/// The source whose edge the output's boundary runs along at this point, if the boundary does.
fn boundary_owner(model: &Model, p: [f64; 2]) -> Option<String> {
    let profile = compile_profile(model, None).unwrap();
    for boundary in &profile.region.as_ref().unwrap().loops {
        for span in &boundary.spans {
            if parameter(span, p, 1e-9).unwrap().is_some() {
                return span.source_id.clone();
            }
        }
    }
    None
}

/// Every operation compiles, and each region is the material and the full arrangement's.
fn every_region_agrees(model: &Model) {
    assert_eq!(same_region(model), (model.operations.len(), 0));
}

#[test]
fn a_shared_stretch_is_one_edge_owned_by_the_id_that_sorts_first() {
    // Drawn first or second, the id decides.
    for (first, second) in [("left", "right"), ("b_left", "a_right")] {
        let mut model = wide("shared");
        rectangle(&mut model, first, [-40.0, -20.0], [10.0, 20.0]);
        rectangle(&mut model, second, [-10.0, -20.0], [40.0, 15.0]);
        combine(
            &mut model,
            "join".into(),
            OperationKind::Union,
            first.into(),
            second.into(),
        );
        every_region_agrees(&model);
        let owner = |p| boundary_owner(&model, p).expect("a boundary there");
        let id = |source: String| source.split(':').next().unwrap().to_string();
        assert_eq!(id(owner([0.0, -20.0])), first.min(second));
        // What only one of them has stays its own.
        assert_eq!(id(owner([-30.0, -20.0])), first);
        assert_eq!(id(owner([30.0, -20.0])), second);
        assert_eq!(
            compile_profile(&model, None)
                .unwrap()
                .region
                .unwrap()
                .loops
                .len(),
            1
        );
    }
}

#[test]
fn a_notch_flush_with_an_edge_is_cut() {
    let mut model = wide("notch");
    rectangle(&mut model, "plate", [-40.0, -20.0], [40.0, 20.0]);
    rectangle(&mut model, "slot", [-10.0, -20.0], [10.0, 0.0]);
    combine(
        &mut model,
        "cut".into(),
        OperationKind::Difference,
        "plate".into(),
        "slot".into(),
    );
    every_region_agrees(&model);
    let profile = compile_profile(&model, None).unwrap();
    assert!(
        profile.evaluate([0.0, -10.0]).unwrap() > 0.0,
        "the notch is open"
    );
    assert!(profile.evaluate([0.0, 10.0]).unwrap() < 0.0);
    assert!(profile.evaluate([-30.0, -10.0]).unwrap() < 0.0);
    // The stretch both bottoms share has void on both sides: no edge.
    assert_eq!(boundary_owner(&model, [0.0, -20.0]), None);
    assert_eq!(
        boundary_owner(&model, [-30.0, -20.0]).as_deref(),
        Some("plate:edge0")
    );
    assert_eq!(
        boundary_owner(&model, [0.0, 0.0]).as_deref(),
        Some("slot:edge2")
    );
}

#[test]
fn a_band_flush_across_a_plate_leaves_two_faces_to_pick() {
    let mut model = wide("band");
    rectangle(&mut model, "plate", [-40.0, -20.0], [40.0, 20.0]);
    rectangle(&mut model, "band", [-10.0, -20.0], [10.0, 20.0]);
    combine(
        &mut model,
        "cut".into(),
        OperationKind::Difference,
        "plate".into(),
        "band".into(),
    );
    every_region_agrees(&model);
    let profile = compile_profile(&model, None).unwrap();
    let faces = profile_faces(&profile).unwrap();
    assert_eq!(faces.len(), 2);
    let right = faces
        .iter()
        .find(|face| face.bounds.is_some_and(|(low, _)| low[0] > 0.0))
        .unwrap();
    let workspace = Workspace {
        sketches: vec![model.clone()],
        active_sketch_id: Some(model.id().to_string()),
        ..Default::default()
    };
    let (next, _, _) = apply_command(
        &workspace,
        &Command::PickFaces {
            sketch_id: model.id().to_string(),
            faces: vec![right.key.clone()],
            id_base: "right".into(),
        },
    )
    .unwrap();
    let picked = next.sketch(Some(model.id())).unwrap();
    let part = compile_profile(picked, Some("right")).unwrap();
    assert!(part.evaluate([25.0, 0.0]).unwrap() < 0.0);
    assert!(part.evaluate([-25.0, 0.0]).unwrap() > 0.0);
}

#[test]
fn choose_region_reads_a_shared_stretch_too() {
    let mut model = wide("choose");
    rectangle(&mut model, "left", [-40.0, -20.0], [10.0, 20.0]);
    rectangle(&mut model, "right", [-10.0, -20.0], [40.0, 15.0]);
    combine(
        &mut model,
        "join".into(),
        OperationKind::Union,
        "left".into(),
        "right".into(),
    );
    let workspace = Workspace {
        sketches: vec![model.clone()],
        active_sketch_id: Some(model.id().to_string()),
        ..Default::default()
    };
    let (next, _, _) = apply_command(
        &workspace,
        &Command::ChooseRegion {
            sketch_id: model.id().to_string(),
            point: [25.0, 0.0],
            id_base: "picked".into(),
            sources: None,
            restrict_to_output: true,
            boolean: None,
        },
    )
    .unwrap();
    let model = next.sketch(Some(model.id())).unwrap();
    every_region_agrees(model);
    let profile = compile_profile(model, None).unwrap();
    assert!(profile.evaluate([25.0, 0.0]).unwrap() < 0.0);
    assert!(profile.evaluate([0.0, 0.0]).unwrap() > 0.0);
}

#[test]
fn circles_on_one_another_share_their_arcs() {
    let mut model = wide("rings");
    circle(&mut model, "a", [0.0, 0.0], 20.0);
    circle(&mut model, "b", [0.0, 0.0], 20.0);
    combine(
        &mut model,
        "both".into(),
        OperationKind::Union,
        "a".into(),
        "b".into(),
    );
    every_region_agrees(&model);
    assert_eq!(boundary_owner(&model, [0.0, 20.0]).as_deref(), Some("a"));
    // A half disc on the same circle: its dome is the circle's.
    let mut model = wide("dome");
    circle(&mut model, "a", [0.0, 0.0], 20.0);
    half_disc(&mut model, "b", [0.0, 0.0], 20.0);
    combine(
        &mut model,
        "both".into(),
        OperationKind::Union,
        "a".into(),
        "b".into(),
    );
    every_region_agrees(&model);
    assert_eq!(boundary_owner(&model, [0.0, 20.0]).as_deref(), Some("a"));
    assert_eq!(boundary_owner(&model, [0.0, -20.0]).as_deref(), Some("a"));
}
