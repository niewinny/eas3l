//! Corner blends: a saved radius at a named corner becomes a tangent arc in the hard output.
use eas3l_model::sketch::{CornerKey, Model, Workspace};
use eas3l_sdf::field2::{Arc2, DistanceGuarantee, Span2};
use eas3l_sketch::{
    blends::{corners, Corner, BLEND_ROLE, ROUNDING_ROLE},
    commands,
    compiler::{compile_profile, CompiledProfile},
    document::validate_model,
    interaction::{DrawingIntent, DrawingKind, DrawingPoint},
    json,
};
use serde_json::json;
use std::f64::consts::{FRAC_PI_2, PI, SQRT_2};

fn model() -> Model {
    let mut model = Model::new("sketch");
    model.document.domain.minimum = [-100.0; 2];
    model.document.domain.maximum = [100.0; 2];
    model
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
) -> Model {
    try_draw(model, id, kind, a, b, parameter, boolean).unwrap()
}
/// A drawing that may be refused, as a random one can be.
fn try_draw(
    model: &Model,
    id: &str,
    kind: DrawingKind,
    a: [f64; 2],
    b: [f64; 2],
    parameter: Option<(&str, f64)>,
    boolean: &str,
) -> Result<Model, commands::CommandError> {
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
        json!({"kind":"APPLY_DRAWING","sketch_id":model.id(),"intent":intent,"id_base":id,"boolean":boolean,"linear":true,"side":"MIDDLE"}),
    )
}
fn rectangle(model: &Model, id: &str, a: [f64; 2], b: [f64; 2], boolean: &str) -> Model {
    draw(model, id, DrawingKind::Rectangle, a, b, None, boolean)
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
    )
}
fn profile(model: &Model) -> CompiledProfile {
    compile_profile(model, None).unwrap()
}
fn found(model: &Model) -> Vec<Corner> {
    let profile = profile(model);
    corners(profile.sharp_region.as_ref().unwrap(), &model.blends).unwrap()
}
fn keys(model: &Model) -> Vec<CornerKey> {
    found(model).into_iter().map(|corner| corner.key).collect()
}
fn blend(
    model: &Model,
    corners: &[CornerKey],
    radius: f64,
    exact: bool,
) -> Result<Model, commands::CommandError> {
    command(
        model,
        json!({"kind":"SET_BLENDS","sketch_id":model.id(),"corners":corners,"radius":radius,"id_base":"blend","exact":exact}),
    )
}
fn area(model: &Model) -> f64 {
    profile(model).region.as_ref().unwrap().area()
}
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}
fn plate() -> Model {
    rectangle(&model(), "a", [-20., -10.], [20., 10.], "UNION")
}

#[test]
fn a_rectangle_has_four_square_corners() {
    let corners = found(&plate());
    assert_eq!(corners.len(), 4);
    for corner in &corners {
        assert_eq!(corner.state, "SHARP");
        assert_eq!(corner.key.branch, 0);
        assert!(close(corner.angle, FRAC_PI_2));
        assert!(close(corner.position[0].abs(), 20.0));
        assert!(close(corner.position[1].abs(), 10.0));
        // Between its two edges: toward the middle of the plate.
        assert!(close(
            corner.inward[0],
            -corner.position[0].signum() * SQRT_2 / 2.0
        ));
        assert!(close(
            corner.inward[1],
            -corner.position[1].signum() * SQRT_2 / 2.0
        ));
    }
    // A sketch with no blend compiles as it did: one region, shared.
    let profile = profile(&plate());
    assert!(std::sync::Arc::ptr_eq(
        profile.region.as_ref().unwrap(),
        profile.sharp_region.as_ref().unwrap()
    ));
}

#[test]
fn a_blend_is_a_tangent_arc_of_its_radius() {
    let plate = plate();
    let blended = blend(&plate, &keys(&plate), 4.0, true).unwrap();
    assert_eq!(blended.version, 3);
    assert_eq!(blended.blends.len(), 4);
    assert!(close(area(&blended), 800.0 - (4.0 - PI) * 16.0));
    let profile = profile(&blended);
    assert_eq!(profile.guarantee(), DistanceGuarantee::ExactDistance);
    // The sharp corner is now outside, by the arc's distance from it.
    assert!(close(
        profile.evaluate([20.0, 10.0]).unwrap(),
        4.0 * SQRT_2 - 4.0
    ));
    assert!(close(profile.evaluate([16.0, 6.0]).unwrap(), -4.0));
    let region = profile.region.as_ref().unwrap();
    assert_eq!(region.loops.len(), 1);
    let arcs: Vec<_> = region
        .boundary()
        .filter(|span| span.role.starts_with(BLEND_ROLE))
        .collect();
    assert_eq!(arcs.len(), 4);
    for span in arcs {
        assert_eq!(span.source_id, None);
        let Span2::Arc(arc) = span.geometry else {
            panic!("a blend is an arc")
        };
        assert!(close(arc.radius(), 4.0));
        assert!(close(arc.sweep(), FRAC_PI_2));
    }
    for corner in found(&blended) {
        assert_eq!(corner.state, "BLENDED");
        assert_eq!(corner.radius, 4.0);
        assert!(corner.blend_id.is_some());
        let [from, to, center] = corner.arc.unwrap();
        assert!(close((from[0] - center[0]).hypot(from[1] - center[1]), 4.0));
        assert!(close((to[0] - center[0]).hypot(to[1] - center[1]), 4.0));
    }
    // The same radius again changes nothing, and so adds no revision.
    let again = blend(&blended, &keys(&blended), 4.0, true).unwrap();
    assert_eq!(again, blended);
}

#[test]
fn two_blends_can_meet_and_take_the_whole_edge() {
    let plate = plate();
    let blended = blend(&plate, &keys(&plate), 10.0, true).unwrap();
    assert!(close(area(&blended), 800.0 - (4.0 - PI) * 100.0));
    let profile = profile(&blended);
    // The short sides are gone: two long sides and four arcs.
    assert_eq!(profile.region.as_ref().unwrap().boundary().count(), 6);
    assert!(close(profile.evaluate([20.0, 0.0]).unwrap(), 0.0));
}

#[test]
fn a_radius_with_no_room_is_refused_or_limited() {
    let plate = plate();
    let error = blend(&plate, &keys(&plate), 10.5, true).unwrap_err();
    assert_eq!(error.error.code, "BLEND_TOO_LARGE");
    let limited = blend(&plate, &keys(&plate), 25.0, false).unwrap();
    for saved in &limited.blends {
        assert!((saved.radius - 10.0).abs() < 1e-6);
    }
    for corner in found(&limited) {
        assert_eq!(corner.state, "BLENDED");
    }
    // A blend that had room keeps it: growing its neighbour stops where they meet.
    let one = keys(&plate)
        .into_iter()
        .zip(found(&plate))
        .filter(|(_, corner)| corner.position[0] > 0.0)
        .map(|(key, _)| key)
        .collect::<Vec<_>>();
    let first = blend(&plate, &one[..1], 6.0, true).unwrap();
    let error = blend(&first, &one[1..], 15.0, true).unwrap_err();
    assert_eq!(error.error.code, "BLEND_TOO_LARGE");
    let second = blend(&first, &one[1..], 15.0, false).unwrap();
    let radii: Vec<f64> = second.blends.iter().map(|saved| saved.radius).collect();
    assert_eq!(radii[0], 6.0);
    assert!((radii[1] - 14.0).abs() < 1e-6);
}

#[test]
fn zero_makes_a_corner_sharp_again() {
    let plate = plate();
    let all = keys(&plate);
    let blended = blend(&plate, &all, 3.0, true).unwrap();
    let fewer = blend(&blended, &all[..3], 0.0, true).unwrap();
    assert_eq!(fewer.blends.len(), 1);
    assert_eq!(fewer.blends[0].corner, all[3]);
    assert!(close(area(&fewer), 800.0 - (4.0 - PI) * 9.0 / 4.0));
    let none = blend(&fewer, &all, 0.0, true).unwrap();
    assert!(none.blends.is_empty());
    assert!(close(area(&none), 800.0));
}

/// A plate with a circle across its right edge: two corners between one line and the circle.
fn lobed(boolean: &str, height: f64) -> Model {
    circle(&plate(), "b", [20.0, height], 6.0, boolean)
}
fn crossings(model: &Model) -> Vec<Corner> {
    found(model)
        .into_iter()
        .filter(|corner| corner.key.branch != 0)
        .collect()
}

#[test]
fn a_crossing_blends_on_its_own_branch_and_follows_the_shapes() {
    let lobed_plate = lobed("UNION", 0.0);
    let pair = crossings(&lobed_plate);
    assert_eq!(pair.len(), 2);
    assert_eq!(pair[0].key.sides, pair[1].key.sides);
    assert_ne!(pair[0].key.branch, pair[1].key.branch);
    let upper = pair.iter().find(|corner| corner.position[1] > 0.0).unwrap();
    let blended = blend(&lobed_plate, std::slice::from_ref(&upper.key), 2.0, true).unwrap();
    // An inside corner: the arc adds material.
    assert!(area(&blended) > area(&lobed_plate));
    let states = |model: &Model| -> Vec<(bool, String)> {
        crossings(model)
            .into_iter()
            .map(|corner| (corner.position[1] > corner_height(model), corner.state))
            .collect()
    };
    let mut seen = states(&blended);
    seen.sort();
    assert_eq!(
        seen,
        vec![(false, "SHARP".into()), (true, "BLENDED".into())]
    );
    // The same sources drawn elsewhere: the blend is still the upper crossing's.
    let mut moved = lobed("UNION", 1.0);
    moved.blends = blended.blends.clone();
    moved.version = 3;
    validate_model(&moved).unwrap();
    let mut seen = states(&moved);
    seen.sort();
    assert_eq!(
        seen,
        vec![(false, "SHARP".into()), (true, "BLENDED".into())]
    );
    // Higher still the edge above the crossing is 1 mm long, too short for this arc: the
    // sketch still compiles, with that corner sharp.
    let mut tight = lobed("UNION", 3.0);
    tight.blends = blended.blends.clone();
    tight.version = 3;
    let mut seen = states(&tight);
    seen.sort();
    assert_eq!(seen, vec![(false, "SHARP".into()), (true, "UNFIT".into())]);
    assert!(close(area(&tight), area(&lobed("UNION", 3.0))));
    // As a cutter the same circle makes outside corners there, and the arc takes material.
    let mut cut = lobed("DIFFERENCE", 0.0);
    let sharp = area(&cut);
    cut.blends = blended.blends.clone();
    cut.version = 3;
    assert!(area(&cut) < sharp);
}
/// The circle's centre height: its crossings lie above and below it.
fn corner_height(model: &Model) -> f64 {
    let pair = crossings(model);
    (pair[0].position[1] + pair[1].position[1]) / 2.0
}

#[test]
fn an_arc_runs_past_the_joins_inside_one_edge() {
    // A circle is four quarter arcs. Centred just right of the plate's edge, its crossings fall
    // a hair past the quarter points, so the exposed circle starts with a sliver of a quarter.
    let model = circle(&plate(), "b", [20.01, 0.0], 6.0, "UNION");
    let pair = crossings(&model);
    assert_eq!(pair.len(), 2);
    let keys: Vec<CornerKey> = pair.iter().map(|corner| corner.key.clone()).collect();
    let blended = blend(&model, &keys, 2.0, true).unwrap();
    assert!(crossings(&blended)
        .iter()
        .all(|corner| corner.state == "BLENDED"));
    let profile = profile(&blended);
    let region = profile.region.as_ref().unwrap();
    assert_eq!(region.loops.len(), 1);
    // Each arc is tangent where it ends: the field is the arc's own distance at its centre.
    for corner in crossings(&blended) {
        let [_, _, center] = corner.arc.unwrap();
        assert!(close(profile.evaluate(center).unwrap(), 2.0));
    }
    // A circle across the top side leaves 16 mm of it beside each top corner: room for 9.
    let inner = circle(&plate(), "c", [0.0, 10.0], 4.0, "UNION");
    let top: Vec<CornerKey> = found(&inner)
        .into_iter()
        .filter(|corner| corner.key.branch == 0 && corner.position[1] > 0.0)
        .map(|corner| corner.key)
        .collect();
    assert_eq!(top.len(), 2);
    let rounded = blend(&inner, &top, 9.0, true).unwrap();
    assert!(found(&rounded)
        .iter()
        .filter(|corner| top.contains(&corner.key))
        .all(|corner| corner.state == "BLENDED"));
}

#[test]
fn a_blend_whose_corner_is_cut_away_does_nothing() {
    let plate = plate();
    let corner = found(&plate)
        .into_iter()
        .find(|corner| corner.position[0] > 0.0 && corner.position[1] > 0.0)
        .unwrap();
    let blended = blend(&plate, std::slice::from_ref(&corner.key), 4.0, true).unwrap();
    let cut = circle(&blended, "b", [20.0, 10.0], 5.0, "DIFFERENCE");
    assert_eq!(cut.blends, blended.blends);
    let profile = profile(&cut);
    assert!(profile
        .region
        .as_ref()
        .unwrap()
        .boundary()
        .all(|span| !span.role.starts_with(BLEND_ROLE)));
    assert!(found(&cut)
        .iter()
        .all(|corner| corner.state == "SHARP" && corner.blend_id.is_none()));
    // A corner the output does not have cannot be blended.
    let error = blend(&cut, std::slice::from_ref(&corner.key), 2.0, true).unwrap_err();
    assert_eq!(error.error.code, "BLEND_MISSING_CORNER");
}

#[test]
fn blends_save_with_version_three_and_older_versions_refuse_them() {
    let plate = plate();
    let blended = blend(&plate, &keys(&plate)[..2], 2.5, true).unwrap();
    let text = json::to_json(&blended).unwrap();
    let loaded: Model = json::from_json(&text).unwrap();
    validate_model(&loaded).unwrap();
    assert_eq!(loaded, blended);
    // A sketch with none saves as before.
    assert!(!json::to_json(&plate).unwrap().contains("blends"));
    let mut old = blended.clone();
    old.version = 2;
    assert_eq!(validate_model(&old).unwrap_err().code, "UNSUPPORTED_SCHEMA");
    let mut twice = blended.clone();
    twice.blends[1].corner = twice.blends[0].corner.clone();
    assert_eq!(validate_model(&twice).unwrap_err().code, "DUPLICATE_ID");
    let mut negative = blended.clone();
    negative.blends[0].radius = -1.0;
    assert_eq!(validate_model(&negative).unwrap_err().code, "INVALID_BLEND");
    let mut lost = blended.clone();
    lost.blends[0].corner.sides[0].source = "nothing".into();
    assert!(validate_model(&lost).is_err());
    // A later ordered edit keeps the blends and their version.
    let more = circle(&blended, "c", [0.0, 0.0], 3.0, "DIFFERENCE");
    assert_eq!(more.version, 3);
    assert_eq!(more.blends, blended.blends);
}

#[test]
fn a_smooth_output_has_no_corners() {
    let lobed_plate = lobed("UNION", 0.0);
    let entry = lobed_plate
        .tape
        .as_ref()
        .unwrap()
        .entries
        .last()
        .unwrap()
        .id
        .clone();
    let key = crossings(&lobed_plate)[0].key.clone();
    let smooth = command(
        &lobed_plate,
        json!({"kind":"CHANGE_TAPE_ENTRY","sketch_id":lobed_plate.id(),"entry_id":entry,"boolean":"SMOOTH_UNION","blend_width":2.0}),
    )
    .unwrap();
    assert!(profile(&smooth).sharp_region.is_none());
    let error = blend(&smooth, &[key], 1.0, true).unwrap_err();
    assert_eq!(error.error.code, "BLEND_SMOOTH_OUTPUT");
}

/// What a solid's Side Rounding lifts: the profile with every corner rounded.
fn rounded(model: &Model, radius: f64, axis_u: Option<f64>) -> CompiledProfile {
    profile(model).with_rounded_corners(radius, axis_u).unwrap()
}
fn rounding_arcs(profile: &CompiledProfile) -> Vec<Arc2> {
    profile
        .region
        .as_ref()
        .unwrap()
        .boundary()
        .filter(|span| span.role == ROUNDING_ROLE)
        .map(|span| match span.geometry {
            Span2::Arc(arc) => arc,
            Span2::Line(_) => panic!("a rounding is an arc"),
        })
        .collect()
}
fn region_area(profile: &CompiledProfile) -> f64 {
    profile.region.as_ref().unwrap().area()
}
/// The largest sine of a turn left at any join of the profile's outline.
fn sharpest(profile: &CompiledProfile) -> f64 {
    let mut worst = 0.0f64;
    for loop_ in &profile.region.as_ref().unwrap().loops {
        let count = loop_.spans.len();
        for index in 0..count {
            let a = loop_.spans[index].tangent_at(1.0).unwrap();
            let b = loop_.spans[(index + 1) % count].tangent_at(0.0).unwrap();
            worst = worst.max((a[0] * b[1] - a[1] * b[0]).abs());
        }
    }
    worst
}

#[test]
fn a_side_rounding_rounds_every_corner_and_leaves_the_sketch_alone() {
    let sharp = profile(&plate());
    let solid = sharp.with_rounded_corners(4.0, None).unwrap();
    assert!(close(region_area(&solid), 800.0 - (4.0 - PI) * 16.0));
    assert_eq!(solid.guarantee(), DistanceGuarantee::ExactDistance);
    assert!(close(
        solid.evaluate([20.0, 10.0]).unwrap(),
        4.0 * SQRT_2 - 4.0
    ));
    assert!(close(solid.evaluate([16.0, 6.0]).unwrap(), -4.0));
    let arcs = rounding_arcs(&solid);
    assert_eq!(arcs.len(), 4);
    for arc in arcs {
        assert!(close(arc.radius(), 4.0));
        assert!(close(arc.sweep(), FRAC_PI_2));
    }
    assert!(sharpest(&solid) < 1e-9);
    // Its box is the plate's: an arc stays inside the corner it replaces.
    let (low, high) = solid.bounds.unwrap();
    assert!(close(low[0], -20.0) && close(low[1], -10.0));
    assert!(close(high[0], 20.0) && close(high[1], 10.0));
    // The sketch's own profile is as it was, and so are its corners to blend.
    assert!(close(region_area(&sharp), 800.0));
    assert!(std::sync::Arc::ptr_eq(
        solid.sharp_region.as_ref().unwrap(),
        sharp.sharp_region.as_ref().unwrap()
    ));
    // What a solid reads is the rounded outline, as one exact region.
    let exported = solid.export_program().unwrap();
    assert_ne!(exported, sharp.export_program().unwrap());
    assert_eq!(exported.instructions.len(), 1);
    // Zero is the profile itself.
    let same = sharp.with_rounded_corners(0.0, None).unwrap();
    assert!(std::sync::Arc::ptr_eq(&same.program, &sharp.program));
}

#[test]
fn a_side_rounding_with_no_room_takes_half_of_each_edge() {
    // 40 by 20: a corner can take 10, half of its short side, whatever is asked for.
    let solid = rounded(&plate(), 25.0, None);
    let arcs = rounding_arcs(&solid);
    assert_eq!(arcs.len(), 4);
    for arc in &arcs {
        assert!((arc.radius() - 10.0).abs() < 1e-6);
    }
    assert!((region_area(&solid) - (800.0 - (4.0 - PI) * 100.0)).abs() < 1e-4);
    // The short sides are gone: two long sides and four arcs.
    assert_eq!(solid.region.as_ref().unwrap().boundary().count(), 6);
    assert!(solid.evaluate([20.0, 0.0]).unwrap().abs() < 1e-6);
    assert!(sharpest(&solid) < 1e-6);
    // A square's corners meet all round: a circle of four arcs.
    let square = rectangle(&model(), "a", [-10., -10.], [10., 10.], "UNION");
    let disc = rounded(&square, 50.0, None);
    assert_eq!(disc.region.as_ref().unwrap().boundary().count(), 4);
    assert!((region_area(&disc) - PI * 100.0).abs() < 1e-4);
    assert!((disc.evaluate([0.0, 0.0]).unwrap() + 10.0).abs() < 1e-6);
}

#[test]
fn a_side_rounding_keeps_a_blend_and_rounds_inside_corners() {
    let plate = plate();
    let corner = found(&plate)
        .into_iter()
        .find(|corner| corner.position[0] > 0.0 && corner.position[1] > 0.0)
        .unwrap();
    let blended = blend(&plate, std::slice::from_ref(&corner.key), 2.0, true).unwrap();
    let solid = rounded(&blended, 4.0, None);
    // The blended corner keeps its 2 mm; the other three take 4.
    assert_eq!(rounding_arcs(&solid).len(), 3);
    assert_eq!(
        solid
            .region
            .as_ref()
            .unwrap()
            .boundary()
            .filter(|span| span.role.starts_with(BLEND_ROLE))
            .count(),
        1
    );
    assert!(close(
        region_area(&solid),
        800.0 - (4.0 - PI) * (3.0 * 16.0 + 4.0) / 4.0
    ));
    assert!(sharpest(&solid) < 1e-9);
    // A notch out of the plate's corner: five outside corners lose material, and the inside
    // one gains what one of them loses.
    let notched = rectangle(&plate, "b", [0., 0.], [30., 20.], "DIFFERENCE");
    assert!(close(area(&notched), 600.0));
    let solid = rounded(&notched, 2.0, None);
    assert_eq!(rounding_arcs(&solid).len(), 6);
    assert!(close(region_area(&solid), 600.0 - (4.0 - PI) * 4.0));
    assert!(sharpest(&solid) < 1e-9);
    // The inside corner is filled: the corner itself is now in the material.
    assert!(close(
        solid.evaluate([0.0, 0.0]).unwrap(),
        2.0 - 2.0 * SQRT_2
    ));
}

#[test]
fn a_side_rounding_rounds_where_a_line_meets_a_circle_and_round_a_hole() {
    let lobed_plate = lobed("UNION", 0.0);
    let solid = rounded(&lobed_plate, 1.5, None);
    // The plate's four corners and the two crossings.
    let arcs = rounding_arcs(&solid);
    assert_eq!(arcs.len(), 6);
    for arc in &arcs {
        assert!(close(arc.radius(), 1.5));
    }
    assert!(sharpest(&solid) < 1e-7);
    assert_eq!(solid.guarantee(), DistanceGuarantee::ExactDistance);
    // The crossings are inside corners: their arcs add material, the plate's corners lose it.
    assert!(region_area(&solid) > area(&lobed_plate) - (4.0 - PI) * 2.25);
    // A hole's corners round as well, its loop walked the other way. They are inside corners
    // of the material, so the hole shrinks by what the plate's four corners lose.
    let holed = rectangle(&plate(), "b", [-5., -5.], [5., 5.], "DIFFERENCE");
    assert!(close(area(&holed), 700.0));
    let solid = rounded(&holed, 1.0, None);
    assert_eq!(solid.region.as_ref().unwrap().loops.len(), 2);
    assert_eq!(rounding_arcs(&solid).len(), 8);
    assert!(close(region_area(&solid), 700.0));
    assert!(sharpest(&solid) < 1e-9);
    assert!(close(solid.evaluate([5.0, 5.0]).unwrap(), 1.0 - SQRT_2));
}

#[test]
fn a_turn_keeps_the_corners_on_its_axis_sharp() {
    // A cylinder's half section, one side on the axis u = 0.
    let half = rectangle(&model(), "a", [0., -10.], [20., 10.], "UNION");
    let solid = rounded(&half, 4.0, Some(0.0));
    assert_eq!(rounding_arcs(&solid).len(), 2);
    assert!(close(region_area(&solid), 400.0 - (4.0 - PI) * 8.0));
    // The corners on the axis are still corners: the solid has no pit there.
    assert!(close(solid.evaluate([0.0, 10.0]).unwrap(), 0.0));
    assert!(close(solid.evaluate([0.0, -10.0]).unwrap(), 0.0));
    // The top and bottom sides have no corner to round at their far end, so an arc may take
    // them whole; the outer side is shared, half each.
    for arc in rounding_arcs(&rounded(&half, 100.0, Some(0.0))) {
        assert!((arc.radius() - 10.0).abs() < 1e-6);
    }
    // Off the axis all four round.
    assert_eq!(rounding_arcs(&rounded(&half, 4.0, Some(-1.0))).len(), 4);
    assert_eq!(rounding_arcs(&rounded(&half, 4.0, None)).len(), 4);
}

#[test]
fn a_side_rounding_with_nothing_to_round_changes_nothing() {
    let disc = circle(&model(), "a", [0., 0.], 5.0, "UNION");
    let sharp = profile(&disc);
    let solid = sharp.with_rounded_corners(2.0, None).unwrap();
    assert!(std::sync::Arc::ptr_eq(&solid.program, &sharp.program));
    // A smooth output has no outline to round.
    let lobed_plate = lobed("UNION", 0.0);
    let entry = lobed_plate
        .tape
        .as_ref()
        .unwrap()
        .entries
        .last()
        .unwrap()
        .id
        .clone();
    let smooth = command(
        &lobed_plate,
        json!({"kind":"CHANGE_TAPE_ENTRY","sketch_id":lobed_plate.id(),"entry_id":entry,"boolean":"SMOOTH_UNION","blend_width":2.0}),
    )
    .unwrap();
    let soft = profile(&smooth);
    let solid = soft.with_rounded_corners(2.0, None).unwrap();
    assert!(std::sync::Arc::ptr_eq(&solid.program, &soft.program));
    // A rounding is zero or a positive length, on either kind of output.
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            sharp.with_rounded_corners(bad, None).unwrap_err().code,
            "INVALID_ROUNDING"
        );
        assert_eq!(
            soft.with_rounded_corners(bad, None).unwrap_err().code,
            "INVALID_ROUNDING"
        );
    }
    assert_eq!(
        sharp
            .with_rounded_corners(1.0, Some(f64::NAN))
            .unwrap_err()
            .code,
        "INVALID_ROUNDING"
    );
}

#[test]
fn a_side_rounding_never_refuses_an_outline_and_every_arc_is_tangent() {
    // A fixed walk over plates with three more shapes joined to them or cut from them, at many
    // sizes and places: crossings beside corners, slivers, holes, islands, short edges. Whatever
    // the outline, a rounding of any size leaves a valid region and never refuses it, and each
    // arc it places is no larger than asked and tangent at both ends. (The walk first found an
    // arc that took an edge whole and ended a tolerance past it, which left its loop open.)
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut outlines, mut arcs_placed) = (0, 0);
    for walk in 0..240 {
        let mut sketch = plate();
        for id in ["b", "c", "d"] {
            let center = [44.0 * next() - 22.0, 28.0 * next() - 14.0];
            let size = 0.5 + 13.0 * next();
            let boolean = if next() < 0.5 { "UNION" } else { "DIFFERENCE" };
            let drawn = if next() < 0.5 {
                try_draw(
                    &sketch,
                    id,
                    DrawingKind::Circle,
                    center,
                    [center[0] + size, center[1]],
                    Some(("radius", size)),
                    boolean,
                )
            } else {
                let half = [size, 0.3 + size * next()];
                try_draw(
                    &sketch,
                    id,
                    DrawingKind::Rectangle,
                    [center[0] - half[0], center[1] - half[1]],
                    [center[0] + half[0], center[1] + half[1]],
                    None,
                    boolean,
                )
            };
            // A drawing the sketch refuses is skipped: the plate goes on without it.
            if let Ok(model) = drawn {
                sketch = model;
            }
        }
        let Ok(sharp) = compile_profile(&sketch, None) else {
            continue;
        };
        let Some(outline) = sharp.region.clone() else {
            continue;
        };
        if outline.is_empty() {
            continue;
        }
        outlines += 1;
        let (low, high) = sharp.bounds.unwrap();
        for radius in [0.02, 0.6, 3.0, 9.0, 80.0] {
            for axis_u in [None, Some(-20.0)] {
                let solid = sharp
                    .with_rounded_corners(radius, axis_u)
                    .unwrap_or_else(|issue| {
                        panic!("outline {walk}, {radius} mm, axis {axis_u:?}: {issue:?}")
                    });
                let region = solid.region.as_ref().unwrap();
                assert_eq!(region.loops.len(), outline.loops.len());
                assert!(region.area() > 0.0);
                // An arc stays inside the corner it replaces.
                let (rounded_low, rounded_high) = solid.bounds.unwrap();
                for axis in 0..2 {
                    assert!(rounded_low[axis] >= low[axis] - 1e-6);
                    assert!(rounded_high[axis] <= high[axis] + 1e-6);
                }
                assert!(solid.evaluate([0.0, 0.0]).unwrap().is_finite());
                assert!(solid.evaluate([20.0, 10.0]).unwrap().is_finite());
                for loop_ in &region.loops {
                    let count = loop_.spans.len();
                    for index in 0..count {
                        let span = &loop_.spans[index];
                        let after = &loop_.spans[(index + 1) % count];
                        if span.role != ROUNDING_ROLE && after.role != ROUNDING_ROLE {
                            continue;
                        }
                        // An arc may run right up to a corner a turn keeps sharp on its axis.
                        if axis_u.is_some_and(|u| (span.end()[0] - u).abs() < 1e-6) {
                            continue;
                        }
                        let a = span.tangent_at(1.0).unwrap();
                        let b = after.tangent_at(0.0).unwrap();
                        assert!(
                            (a[0] * b[1] - a[1] * b[0]).abs() < 1e-5
                                && a[0] * b[0] + a[1] * b[1] > 0.0,
                            "an arc of a {radius} mm rounding is not tangent where it ends"
                        );
                    }
                }
                for arc in rounding_arcs(&solid) {
                    assert!(arc.radius() <= radius + 1e-9);
                    arcs_placed += 1;
                }
            }
        }
    }
    // The walk really exercised the routine.
    assert!(outlines > 100, "{outlines} outlines");
    assert!(arcs_placed > 2000, "{arcs_placed} arcs");
}
