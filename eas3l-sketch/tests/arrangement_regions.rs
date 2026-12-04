//! Analytic arrangements, source rings and region recipes, against the Rust functions the Python
//! facade reaches through `NativeSketchArrangement`, `sketch_closed_source_region` and
//! `sketch_rebind_recipe`: the same documents, the same assertions, the same tolerances and the
//! same error codes as `tests/test_easel_regions.py`.
//!
//! `assertAlmostEqual(a, b, places=n)` is `almost(a, b, n)`: the difference rounds to zero at `n`
//! decimals, that is `|a - b| < 0.5e-n` (5e-8 at the default 7 places). `assertEqual` on a float
//! stays an exact `assert_eq!`.
use eas3l_model::sketch::{Document, Domain, Entity, Point, RegionRecipe};
use eas3l_sdf::field2::BoundaryRegion;
use eas3l_sketch::document::{moved_point, validate_recipe};
use eas3l_sketch::json::{from_json, to_json};
use eas3l_sketch::regions::{closed_source_region, make_recipe, rebind_recipe};
use eas3l_sketch::topology::{build_arrangement, region_from_cells, Arrangement, ArrangementCell};
use eas3l_sketch::SketchError;
use serde_json::{json, Value};
use std::f64::consts::PI;

/// `assertAlmostEqual(a, b, places=places)`.
fn almost(a: f64, b: f64, places: i32) {
    assert!(
        (a - b).abs() < 0.5 * 10f64.powi(-places),
        "{a} is not {b} to {places} places"
    );
}

/// The code of the error a call must have raised.
fn code<T: std::fmt::Debug>(result: Result<T, SketchError>) -> String {
    result.expect_err("the call must be refused").code
}

fn point(id: &str, x: f64, y: f64) -> Point {
    Point {
        id: id.into(),
        position: [x, y],
        role: "authored".into(),
    }
}

/// A line with the Python default extension, `infinite_support`.
fn line(id: &str, start: &str, end: &str) -> Entity {
    Entity::Line {
        id: id.into(),
        start: start.into(),
        end: end.into(),
        construction: false,
        extension: "infinite_support".into(),
    }
}

fn circle(id: &str, center: &str, radius: f64) -> Entity {
    Entity::Circle {
        id: id.into(),
        center: center.into(),
        radius,
        construction: false,
    }
}

/// An arc with the Python default extension, `tangent_rays`.
fn arc(id: &str, start: &str, end: &str, center: &str, clockwise: bool) -> Entity {
    Entity::Arc {
        id: id.into(),
        start: start.into(),
        end: end.into(),
        center: center.into(),
        clockwise,
        construction: false,
        extension: "tangent_rays".into(),
    }
}

/// `replace(entity, extension="none")`.
fn finite(entity: Entity) -> Entity {
    match entity {
        Entity::Line {
            id,
            start,
            end,
            construction,
            ..
        } => Entity::Line {
            id,
            start,
            end,
            construction,
            extension: "none".into(),
        },
        Entity::Arc {
            id,
            start,
            end,
            center,
            clockwise,
            construction,
            ..
        } => Entity::Arc {
            id,
            start,
            end,
            center,
            clockwise,
            construction,
            extension: "none".into(),
        },
        circle => circle,
    }
}

/// The Python `sketch()` fixture: document "sketch" on the default plane, domain (-4,-3)..(4,3).
fn sketch(points: Vec<Point>, entities: Vec<Entity>) -> Document {
    sketch_in(points, entities, [-4.0, -3.0], [4.0, 3.0])
}

fn sketch_in(
    points: Vec<Point>,
    entities: Vec<Entity>,
    minimum: [f64; 2],
    maximum: [f64; 2],
) -> Document {
    let mut document = Document::new("sketch");
    document.domain = Domain { minimum, maximum };
    document.points = points;
    document.entities = entities;
    document
}

/// Two lines meeting at A, optionally closed below by an arc cap, in domain (-50,0)..(50,60).
fn triangle(cap: bool) -> Document {
    let mut points = vec![
        point("A", 0.0, 35.0),
        point("B", -20.0, 10.0),
        point("C", 20.0, 10.0),
    ];
    let mut entities = vec![line("L1", "B", "A"), line("L2", "A", "C")];
    if cap {
        points.push(point("O", 0.0, -11.0));
        entities.push(arc("cap", "B", "C", "O", true));
    }
    sketch_in(points, entities, [-50.0, 0.0], [50.0, 60.0])
}

fn rings(rings: &[&[&str]]) -> Vec<Vec<String>> {
    rings
        .iter()
        .map(|ring| ring.iter().map(|id| id.to_string()).collect())
        .collect()
}

fn arranged(document: &Document) -> Arrangement {
    build_arrangement(document, None).expect("the document arranges")
}

/// `arrangement.pick(point)` where a cell must be found.
fn pick(arrangement: &Arrangement, p: [f64; 2]) -> &ArrangementCell {
    arrangement
        .pick(p)
        .expect("the pick is unambiguous")
        .expect("a cell there")
}

/// `closed_source_region(document, rings)` where the rings must close.
fn source_region(document: &Document, ring_ids: &[&[&str]]) -> BoundaryRegion {
    closed_source_region(document, &rings(ring_ids), "profile").expect("a closed region")
}

/// tests/test_easel_regions.py::ArrangementTests::test_unresolved_source_size_and_face_area_reject_instead_of_disappearing
#[test]
fn unresolved_source_size_and_face_area_reject_instead_of_disappearing() {
    for radius in [1e-300, 2e-7] {
        let document = sketch(
            vec![point("o", 0.0, 0.0)],
            vec![circle("tiny", "o", radius)],
        );
        assert_eq!(
            code(build_arrangement(&document, None)),
            "BelowTolerance",
            "radius {radius}"
        );
    }
    let document = sketch(
        vec![point("a", 0.0, 0.0), point("b", 1e-320, 0.0)],
        vec![line("tiny", "a", "b")],
    );
    assert_eq!(code(build_arrangement(&document, None)), "BelowTolerance");
}

/// tests/test_easel_regions.py::ArrangementTests::test_triangle_and_arc_cap_are_discovered_automatically
#[test]
fn triangle_and_arc_cap_are_discovered_automatically() {
    let initial = arranged(&triangle(false));
    almost(pick(&initial, [0.0, 15.0]).region.area(), 980.0, 7);
    let final_ = arranged(&triangle(true));
    let cap = pick(&final_, [0.0, 25.0]);
    almost(cap.region.area(), 279.988273697, 8);
    assert!(cap.region.contains([0.0, 25.0]).unwrap());
    assert!(!cap.region.contains([0.0, 15.0]).unwrap());
    almost(
        final_.cells.iter().map(|cell| cell.region.area()).sum(),
        6000.0,
        7,
    );
}

/// tests/test_easel_regions.py::ArrangementTests::test_dangling_finite_cut_has_no_internal_material_edge
#[test]
fn dangling_finite_cut_has_no_internal_material_edge() {
    let document = sketch(
        vec![point("a", -1.0, 0.0), point("b", 1.0, 0.0)],
        vec![finite(line("wire", "a", "b"))],
    );
    let arrangement = arranged(&document);
    assert_eq!(arrangement.cells.len(), 1);
    let region = &arrangement.cells[0].region;
    assert_eq!(region.evaluate([0.0, 0.0]).unwrap(), -3.0);
    assert_eq!(region.boundary().count(), 4);
}

/// tests/test_easel_regions.py::ArrangementTests::test_tangent_circles_do_not_create_a_phantom_cell
#[test]
fn tangent_circles_do_not_create_a_phantom_cell() {
    let document = sketch(
        vec![point("a", -1.0, 0.0), point("b", 1.0, 0.0)],
        vec![circle("left", "a", 1.0), circle("right", "b", 1.0)],
    );
    let arrangement = arranged(&document);
    assert_eq!(arrangement.cells.len(), 3);
    almost(pick(&arrangement, [-1.0, 0.0]).region.area(), PI, 7);
    almost(pick(&arrangement, [1.0, 0.0]).region.area(), PI, 7);
    assert!(!arrangement.contacts.is_empty());
}

/// tests/test_easel_regions.py::ArrangementTests::test_tangent_line_circle_and_circle_domain_contact
#[test]
fn tangent_line_circle_and_circle_domain_contact() {
    let document = sketch(
        vec![
            point("o", 0.0, 0.0),
            point("a", -2.0, 1.0),
            point("b", 2.0, 1.0),
        ],
        vec![circle("circle", "o", 1.0), line("tangent", "a", "b")],
    );
    let arrangement = arranged(&document);
    assert_eq!(arrangement.cells.len(), 3);
    almost(pick(&arrangement, [0.0, 0.0]).region.area(), PI, 7);
    let tangent_domain = arranged(&sketch_in(
        vec![point("o", 0.0, 0.0)],
        vec![circle("circle", "o", 1.0)],
        [-2.0, -2.0],
        [2.0, 1.0],
    ));
    assert_eq!(tangent_domain.cells.len(), 2);
    almost(pick(&tangent_domain, [0.0, 0.0]).region.area(), PI, 7);
}

/// tests/test_easel_regions.py::ArrangementTests::test_overlapping_supports_and_circles_are_one_edge
#[test]
fn overlapping_supports_and_circles_are_one_edge() {
    // Two lines on one support, and two circles on one another: what they share is one
    // edge, so the line halves the domain and the circles bound one disc.
    let lines = arranged(&sketch(
        vec![
            point("a", -1.0, 0.0),
            point("b", 1.0, 0.0),
            point("c", 2.0, 0.0),
        ],
        vec![line("first", "a", "b"), line("second", "b", "c")],
    ));
    assert_eq!(lines.cells.len(), 2);
    almost(pick(&lines, [0.0, 1.0]).region.area(), 24.0, 7);
    let circles = arranged(&sketch(
        vec![point("o", 0.0, 0.0)],
        vec![circle("first", "o", 1.0), circle("second", "o", 1.0)],
    ));
    assert_eq!(circles.cells.len(), 2);
    almost(pick(&circles, [0.0, 0.0]).region.area(), PI, 7);
}

/// tests/test_easel_regions.py::ArrangementTests::test_exact_union_removes_internal_edges
#[test]
fn exact_union_removes_internal_edges() {
    let document = sketch(
        vec![point("a", -0.5, 0.0), point("b", 0.5, 0.0)],
        vec![circle("left", "a", 1.0), circle("right", "b", 1.0)],
    );
    let arrangement = arranged(&document);
    let left = source_region(&document, &[&["left"]]);
    let right = source_region(&document, &[&["right"]]);
    let mut material = vec![];
    for cell in &arrangement.cells {
        if left.contains(cell.witness).unwrap() || right.contains(cell.witness).unwrap() {
            material.push(cell);
        }
    }
    let region = region_from_cells(&arrangement, &material, "union").unwrap();
    almost(region.area(), 4.0 * PI / 3.0 + 3f64.sqrt() / 2.0, 7);
    almost(region.evaluate([0.0, 0.0]).unwrap(), -(0.75f64).sqrt(), 7);
}

/// tests/test_easel_regions.py::ArrangementTests::test_empty_selection_and_boundary_pick
#[test]
fn empty_selection_and_boundary_pick() {
    let arrangement = arranged(&triangle(false));
    let empty = region_from_cells(&arrangement, &[], "empty").unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.boundary().count(), 0);
    assert_eq!(empty.evaluate([0.0, 0.0]).unwrap(), f64::INFINITY);
    assert_eq!(code(arrangement.pick([0.0, 35.0])), "RegionAmbiguous");
}

/// tests/test_easel_regions.py::ArrangementTests::test_recipe_rebinds_by_sources_and_detects_a_new_cut
#[test]
fn recipe_rebinds_by_sources_and_detects_a_new_cut() {
    let document = triangle(false);
    let arrangement = arranged(&document);
    let recipe = make_recipe(&arrangement, pick(&arrangement, [0.0, 15.0]), "kept").unwrap();
    let edited = moved_point(&document, "A", [0.0, 36.0]).unwrap();
    let moved = arranged(&edited);
    let rebound = rebind_recipe(&recipe, &moved).unwrap();
    almost(rebound.region.area(), 36.0 * (20.0 + 10.0 * 20.0 / 26.0), 7);
    let capped = arranged(&triangle(true));
    assert_eq!(code(rebind_recipe(&recipe, &capped)), "RegionAmbiguous");
}

/// tests/test_easel_regions.py::ArrangementTests::test_crossing_at_a_shared_vertex_and_domain_corners
#[test]
fn crossing_at_a_shared_vertex_and_domain_corners() {
    let document = sketch_in(
        vec![
            point("a", -1.0, 0.0),
            point("b", 1.0, 0.0),
            point("c", -1.0, -1.0),
            point("d", 1.0, 1.0),
            point("e", -1.0, 1.0),
            point("f", 1.0, -1.0),
        ],
        vec![
            line("horizontal", "a", "b"),
            line("up", "c", "d"),
            line("down", "e", "f"),
        ],
        [-3.0, -3.0],
        [3.0, 3.0],
    );
    let arrangement = arranged(&document);
    assert_eq!(arrangement.cells.len(), 6);
    almost(
        arrangement
            .cells
            .iter()
            .map(|cell| cell.region.area())
            .sum(),
        36.0,
        7,
    );
    for cell in &arrangement.cells {
        assert!(cell.region.evaluate(cell.witness).unwrap() < -arrangement.tolerance);
    }
}

/// tests/test_easel_regions.py::ArrangementTests::test_clipped_circle_and_external_control_center
#[test]
fn clipped_circle_and_external_control_center() {
    let document = sketch_in(
        vec![point("o", 0.0, 0.0)],
        vec![circle("circle", "o", 1.0)],
        [0.0, 0.0],
        [2.0, 2.0],
    );
    let arrangement = arranged(&document);
    assert_eq!(arrangement.cells.len(), 2);
    almost(pick(&arrangement, [0.2, 0.2]).region.area(), PI / 4.0, 7);
    let huge = Document {
        entities: vec![circle("circle", "o", 100.0)],
        ..document.clone()
    };
    let whole = arranged(&huge);
    assert_eq!(whole.cells.len(), 1);
    assert_eq!(whole.cells[0].region.area(), 4.0);
}

/// tests/test_easel_regions.py::ArrangementTests::test_nested_circle_holes_and_disconnected_outputs
#[test]
fn nested_circle_holes_and_disconnected_outputs() {
    let document = sketch(
        vec![point("o", 0.0, 0.0)],
        vec![circle("outer", "o", 2.0), circle("inner", "o", 1.0)],
    );
    let arrangement = arranged(&document);
    assert_eq!(arrangement.cells.len(), 3);
    let annulus = pick(&arrangement, [1.5, 0.0]);
    almost(annulus.region.area(), 3.0 * PI, 7);
    assert_eq!(annulus.region.evaluate([0.0, 0.0]).unwrap(), 1.0);
    almost(annulus.region.evaluate([1.5, 0.0]).unwrap(), -0.5, 7);
    assert_eq!(annulus.region.loops.len(), 2);
    let document = sketch(
        vec![point("a", -2.0, 0.0), point("b", 2.0, 0.0)],
        vec![circle("left", "a", 0.5), circle("right", "b", 0.5)],
    );
    let arrangement = arranged(&document);
    let output = region_from_cells(
        &arrangement,
        &[
            pick(&arrangement, [-2.0, 0.0]),
            pick(&arrangement, [2.0, 0.0]),
        ],
        "profile",
    )
    .unwrap();
    assert_eq!(output.loops.len(), 2);
    almost(output.area(), PI / 2.0, 7);
    assert!(output.evaluate([0.0, 0.0]).unwrap() > 0.0);
}

/// tests/test_easel_regions.py::ArrangementTests::test_internally_tangent_circles_preserve_three_faces
#[test]
fn internally_tangent_circles_preserve_three_faces() {
    let document = sketch(
        vec![point("a", 0.0, 0.0), point("b", 1.0, 0.0)],
        vec![circle("outer", "a", 2.0), circle("inner", "b", 1.0)],
    );
    let arrangement = arranged(&document);
    assert_eq!(arrangement.cells.len(), 3);
    almost(pick(&arrangement, [-1.0, 0.0]).region.area(), 3.0 * PI, 7);
    almost(pick(&arrangement, [1.0, 0.0]).region.area(), PI, 7);
}

/// tests/test_easel_regions.py::ArrangementTests::test_open_source_wedge_does_not_invent_a_closing_edge
#[test]
fn open_source_wedge_does_not_invent_a_closing_edge() {
    let document = triangle(false);
    let finite_wedge = Document {
        entities: document.entities.iter().cloned().map(finite).collect(),
        ..document
    };
    let arrangement = arranged(&finite_wedge);
    assert_eq!(arrangement.cells.len(), 1);
    assert_eq!(arrangement.cells[0].region.area(), 6000.0);
}

/// tests/test_easel_regions.py::ArrangementTests::test_full_cell_selection_exposes_only_the_domain
#[test]
fn full_cell_selection_exposes_only_the_domain() {
    let document = triangle(true);
    let arrangement = arranged(&document);
    let every: Vec<_> = arrangement.cells.iter().collect();
    let output = region_from_cells(&arrangement, &every, "profile").unwrap();
    assert_eq!(output.area(), 6000.0);
    assert!(output.boundary().all(|span| span.source_id.is_none()));
    assert_eq!(output.evaluate([0.0, 25.0]).unwrap(), -25.0);
    // A cell of another arrangement of the very same document is stale.
    let other = arranged(&document);
    assert_eq!(
        code(region_from_cells(
            &arrangement,
            &[&other.cells[0]],
            "profile"
        )),
        "StaleCell"
    );
}

/// tests/test_easel_regions.py::ArrangementTests::test_arc_and_line_fixture_survives_scale_and_translation
#[test]
fn arc_and_line_fixture_survives_scale_and_translation() {
    let original = triangle(true);
    for (scale, offset) in [(1e-3, [4.0, -5.0]), (1.0, [1e6, -1e6]), (1e6, [0.0, 0.0])] {
        let transformed = |p: [f64; 2]| [p[0] * scale + offset[0], p[1] * scale + offset[1]];
        let mut document = original.clone();
        for point in &mut document.points {
            point.position = transformed(point.position);
        }
        document.domain = Domain {
            minimum: transformed(original.domain.minimum),
            maximum: transformed(original.domain.maximum),
        };
        let arrangement = arranged(&document);
        almost(
            pick(&arrangement, transformed([0.0, 25.0])).region.area() / scale.powi(2),
            279.988273697,
            5,
        );
    }
}

/// The 32 draws of `random.Random(1923).uniform(-1, 1)` the Python test makes, in its order: for
/// each of 8 cases, the x and y of point "a" and then of point "b". Printed once from the Python
/// with `repr`, so each is the very float the Python test used.
const SEEDED_CENTERS: [[f64; 4]; 8] = [
    [
        -0.029834360564319873,
        0.42331740888228664,
        -0.4073923984290484,
        0.03689054933345437,
    ],
    [
        0.0018994589420036068,
        0.681334823713089,
        -0.8792718991281996,
        0.5287779492109779,
    ],
    [
        0.256892583071084,
        0.7455260995696553,
        0.34471068444275677,
        -0.13407560060816315,
    ],
    [
        0.7384132345687744,
        -0.4922095850638948,
        0.7167099084144128,
        -0.8210833025714179,
    ],
    [
        -0.7158494524971313,
        -0.9322255515116062,
        -0.8957708047219761,
        -0.2106049030531556,
    ],
    [
        -0.24114561493828113,
        0.5530286902017627,
        -0.0975097744143929,
        0.9291827997474404,
    ],
    [
        -0.4895555966255969,
        0.6164485610001476,
        0.6916711394930697,
        -0.07754759940688705,
    ],
    [
        -0.7276130073667697,
        0.755935626165585,
        0.680302702315327,
        0.7288398405362937,
    ],
];

/// tests/test_easel_regions.py::ArrangementTests::test_seeded_circle_arrangements_match_analytic_membership
#[test]
fn seeded_circle_arrangements_match_analytic_membership() {
    for (index, [ax, ay, bx, by]) in SEEDED_CENTERS.into_iter().enumerate() {
        let document = sketch(
            vec![point("a", ax, ay), point("b", bx, by)],
            vec![circle("first", "a", 1.0), circle("second", "b", 1.3)],
        );
        let arrangement = arranged(&document);
        let first = source_region(&document, &[&["first"]]);
        let second = source_region(&document, &[&["second"]]);
        let mut material = vec![];
        for cell in &arrangement.cells {
            if first.contains(cell.witness).unwrap() || second.contains(cell.witness).unwrap() {
                material.push(cell);
            }
        }
        let region = region_from_cells(&arrangement, &material, "profile").unwrap();
        for x in [-2.0, -0.3, 0.4, 2.0] {
            for y in [-2.0, -0.2, 0.7, 2.0] {
                assert_eq!(
                    region.contains([x, y]).unwrap(),
                    first.contains([x, y]).unwrap() || second.contains([x, y]).unwrap(),
                    "index {index} point ({x}, {y})"
                );
            }
        }
    }
}

/// tests/test_easel_regions.py::SourceRingTests::test_rectangle_reverses_source_spans_and_handles_nested_holes
#[test]
fn rectangle_reverses_source_spans_and_handles_nested_holes() {
    let points = vec![
        point("a", -2.0, -2.0),
        point("b", 2.0, -2.0),
        point("c", 2.0, 2.0),
        point("d", -2.0, 2.0),
        point("o", 0.0, 0.0),
    ];
    let entities = vec![
        line("bottom", "b", "a"),
        line("right", "b", "c"),
        line("top", "d", "c"),
        line("left", "a", "d"),
        circle("hole", "o", 1.0),
    ];
    let document = sketch(points, entities);
    let region = source_region(&document, &[&["bottom", "right", "top", "left"], &["hole"]]);
    almost(region.area(), 16.0 - PI, 7);
    assert_eq!(region.evaluate([0.0, 0.0]).unwrap(), 1.0);
    assert!(region.evaluate([1.5, 0.0]).unwrap() < 0.0);
    assert!(region.evaluate([3.0, 0.0]).unwrap() > 0.0);
}

/// tests/test_easel_regions.py::SourceRingTests::test_two_semicircles_form_one_analytic_circle
#[test]
fn two_semicircles_form_one_analytic_circle() {
    let document = sketch(
        vec![
            point("a", -1.0, 0.0),
            point("b", 1.0, 0.0),
            point("o", 0.0, 0.0),
        ],
        vec![
            finite(arc("upper", "a", "b", "o", true)),
            finite(arc("lower", "b", "a", "o", true)),
        ],
    );
    let region = source_region(&document, &[&["upper", "lower"]]);
    almost(region.area(), PI, 7);
    almost(region.evaluate([0.0, 0.0]).unwrap(), -1.0, 7);
    assert_eq!(arranged(&document).cells.len(), 2);
}

/// tests/test_easel_regions.py::SourceRingTests::test_open_and_self_crossing_paths_are_rejected
#[test]
fn open_and_self_crossing_paths_are_rejected() {
    assert_eq!(
        code(closed_source_region(
            &triangle(false),
            &rings(&[&["L1", "L2"]]),
            "profile"
        )),
        "OpenBoundary"
    );
    let document = sketch(
        vec![
            point("a", -1.0, -1.0),
            point("b", 1.0, 1.0),
            point("c", -1.0, 1.0),
            point("d", 1.0, -1.0),
        ],
        vec![
            line("ab", "a", "b"),
            line("bc", "b", "c"),
            line("cd", "c", "d"),
            line("da", "d", "a"),
        ],
    );
    assert_eq!(
        code(closed_source_region(
            &document,
            &rings(&[&["ab", "bc", "cd", "da"]]),
            "profile"
        )),
        "SelfCrossingBoundary"
    );
}

/// tests/test_easel_regions.py::RecipeTests::test_packet_round_trip_and_internal_reordering_preserve_region
#[test]
fn packet_round_trip_and_internal_reordering_preserve_region() {
    let document = triangle(true);
    let arrangement = arranged(&document);
    let recipe = make_recipe(&arrangement, pick(&arrangement, [0.0, 25.0]), "cap-output").unwrap();
    // `json.loads(json.dumps(recipe.to_packet()))`: the text, then the packet read back from it.
    let text = to_json(&recipe).unwrap();
    let mut packet: Value = from_json(&text).unwrap();
    assert!(packet.get("cell_id").is_none());
    assert!(packet["witness"].get("position").is_none());
    // `RegionRecipe.from_packet(packet)`: validated, then read.
    let restored: RegionRecipe = from_json(&text).unwrap();
    validate_recipe(&restored).unwrap();
    assert_eq!(restored, recipe);
    let mut reordered = document.clone();
    reordered.points.reverse();
    reordered.entities.reverse();
    reordered.revision = 1;
    let reordered = arranged(&reordered);
    almost(
        rebind_recipe(&restored, &reordered).unwrap().region.area(),
        279.988273697,
        8,
    );
    packet["version"] = json!(2);
    let unsupported: RegionRecipe = serde_json::from_value(packet).unwrap();
    assert_eq!(
        validate_recipe(&unsupported).unwrap_err().code,
        "UNSUPPORTED_SCHEMA"
    );
}

/// tests/test_easel_regions.py::RecipeTests::test_missing_source_and_disappearing_circle_are_diagnostics
#[test]
fn missing_source_and_disappearing_circle_are_diagnostics() {
    let document = sketch(vec![point("o", 0.0, 0.0)], vec![circle("circle", "o", 1.0)]);
    let arrangement = arranged(&document);
    let recipe = make_recipe(&arrangement, pick(&arrangement, [0.0, 0.0]), "disk").unwrap();
    let changed_documents = [
        Document {
            entities: vec![],
            ..document.clone()
        },
        moved_point(&document, "o", [100.0, 100.0]).unwrap(),
    ];
    for changed in &changed_documents {
        let changed = arranged(changed);
        assert_eq!(code(rebind_recipe(&recipe, &changed)), "RegionMissing");
    }
}

/// tests/test_easel_regions.py::RecipeTests::test_adding_an_interior_circle_is_an_ambiguous_split
#[test]
fn adding_an_interior_circle_is_an_ambiguous_split() {
    let original = arranged(&sketch(vec![], vec![]));
    let recipe = make_recipe(&original, pick(&original, [0.0, 0.0]), "whole").unwrap();
    let changed = arranged(&sketch(
        vec![point("o", 0.0, 0.0)],
        vec![circle("circle", "o", 1.0)],
    ));
    assert_eq!(code(rebind_recipe(&recipe, &changed)), "RegionAmbiguous");
}
