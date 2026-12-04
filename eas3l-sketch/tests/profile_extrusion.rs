//! Rust counterparts of `tests/test_easel_extrusion.py::ExtrusionTests`.
//!
//! The Python tests built a sketch with `draw` and `plate` from
//! `tests/test_easel_workflow.py`, compiled it with `compile_profile` and extruded it
//! through `ExtrudedProfile` and `NativeExtrusion2`. This file is in `eas3l-sketch`
//! because the fixtures need the sketch compiler (`compile_profile`) and the drawing
//! commands. It rebuilds the two fixtures through the same native path
//! (`DrawingSession` then `apply_drawing`) and extrudes the way the
//! `NativeSketchProfile.extrude` binding does: `Extrusion2::new` over the profile's
//! program, its exact region and its sketch plane. `assertAlmostEqual` (7 places) is
//! `< 5e-8` here.
use eas3l_model::sketch::{Model, Plane};
use eas3l_sdf::field2::{DistanceGuarantee, Error2, Extrusion2};
use eas3l_sketch::commands::{apply_drawing, create_sketch};
use eas3l_sketch::compiler::{compile_profile, CompiledProfile};
use eas3l_sketch::document::{placed, plane, revised_model};
use eas3l_sketch::interaction::{DrawingKind, DrawingSession};
use std::collections::BTreeMap;
use std::sync::Arc;

/// `draw` of `tests/test_easel_workflow.py`: the tool's two confirmed positions, then the command.
fn draw(
    model: &Model,
    kind: DrawingKind,
    positions: [[f64; 2]; 2],
    key: &str,
    boolean: &str,
) -> Model {
    let mut tool = DrawingSession::new(kind, Arc::new(model.document.clone()), &[]).unwrap();
    for position in positions {
        tool.confirm(Some(position), None).unwrap();
    }
    let intent = tool.intent.expect("actual drawing tool did not complete");
    apply_drawing(model, &intent, key, boolean, None, &BTreeMap::new())
        .unwrap()
        .model
}

/// `plate` of `tests/test_easel_workflow.py`: a rectangle from (-5, -5) to (5, 5).
fn plate() -> Model {
    draw(
        &create_sketch("front", "Sketch", None, None).unwrap(),
        DrawingKind::Rectangle,
        [[-5.0, -5.0], [5.0, 5.0]],
        "square",
        "UNION",
    )
}

/// `NativeSketchProfile.extrude`: the profile's program, exact region and sketch plane.
fn extrude(
    profile: &CompiledProfile,
    depth: f64,
    offset: f64,
    cap_rounding: f64,
) -> Result<Extrusion2, Error2> {
    Extrusion2::new(
        profile.program.clone(),
        profile.region.clone(),
        plane(&profile.model.document.plane).unwrap(),
        depth,
        offset,
        cap_rounding,
    )
}

fn assert_almost_equal(first: f64, second: f64) {
    assert!((first - second).abs() < 5e-8, "{first} != {second}");
}

/// `tests/test_easel_extrusion.py::ExtrusionTests::test_straight_caps_sides_and_outside_corner`
#[test]
fn straight_caps_sides_and_outside_corner() {
    let profile = compile_profile(&plate(), None).unwrap();
    let solid = extrude(&profile, 4.0, 0.0, 0.0).unwrap();
    for (point, expected) in [
        ([0.0, 0.0, 2.0], -2.0),
        ([0.0, 0.0, 0.0], 0.0),
        ([0.0, 0.0, 5.0], 1.0),
        ([6.0, 0.0, 2.0], 1.0),
        ([6.0, 0.0, 5.0], 2f64.sqrt()),
    ] {
        assert_almost_equal(solid.evaluate_local(point).unwrap(), expected);
        assert_eq!(
            solid.guarantee(),
            DistanceGuarantee::ExactDistance,
            "{point:?}"
        );
    }
}

/// `tests/test_easel_extrusion.py::ExtrusionTests::test_hole_wall_and_cap_do_not_fill_the_cut`
#[test]
fn hole_wall_and_cap_do_not_fill_the_cut() {
    let cut = draw(
        &plate(),
        DrawingKind::Circle,
        [[0.0, 0.0], [2.0, 0.0]],
        "hole",
        "DIFFERENCE",
    );
    let solid = extrude(&compile_profile(&cut, None).unwrap(), 4.0, 0.0, 0.0).unwrap();
    assert_almost_equal(solid.evaluate_local([0.0, 0.0, 2.0]).unwrap(), 2.0);
    assert_almost_equal(solid.evaluate_local([2.0, 0.0, 2.0]).unwrap(), 0.0);
    assert_almost_equal(solid.evaluate_local([3.0, 0.0, 2.0]).unwrap(), -1.0);
    assert_almost_equal(solid.evaluate_local([0.0, 0.0, 5.0]).unwrap(), 5f64.sqrt());
}

/// `tests/test_easel_extrusion.py::ExtrusionTests::test_rotated_plane_and_offset_preserve_local_distances`
#[test]
fn rotated_plane_and_offset_preserve_local_distances() {
    let model = plate();
    let target = Plane {
        origin: [10.0, 20.0, 30.0],
        x_axis: [0.0, 1.0, 0.0],
        y_axis: [0.0, 0.0, 1.0],
    };
    // `model.revised(document=model.document.placed(plane))`
    let mut candidate = model.clone();
    candidate.document = placed(&model.document, target.clone()).unwrap();
    let model = revised_model(&model, candidate).unwrap();
    let frame = plane(&target).unwrap();
    let solid = extrude(&compile_profile(&model, None).unwrap(), 4.0, 3.0, 0.0).unwrap();
    assert_almost_equal(
        solid
            .evaluate_world(frame.to_world([1.0, 2.0], 5.0).unwrap())
            .unwrap(),
        -2.0,
    );
    assert_almost_equal(
        solid
            .evaluate_world(frame.to_world([1.0, 2.0], 8.0).unwrap())
            .unwrap(),
        1.0,
    );
}

/// `tests/test_easel_extrusion.py::ExtrusionTests::test_rounding_retains_only_a_distance_bound`
///
/// The Python test also passes a non-`CompiledProfile` to `ExtrudedProfile`, which the
/// facade refuses with a `ValueError`: facade-only, nothing in Rust takes an untyped profile.
#[test]
fn rounding_retains_only_a_distance_bound() {
    let profile = compile_profile(&plate(), None).unwrap();
    let solid = extrude(&profile, 4.0, 0.0, 0.5).unwrap();
    assert_eq!(solid.guarantee(), DistanceGuarantee::DistanceBound);
    assert_almost_equal(solid.evaluate_local([0.0, 0.0, 0.0]).unwrap(), 0.0);
    assert!(solid.evaluate_local([5.0, 0.0, 0.0]).unwrap() > 0.0);
    // A cap rounding past half the depth, and a zero depth, are refused as `ValueError`.
    for (depth, rounding) in [(4.0, 3.0), (0.0, 0.0)] {
        let error = extrude(&profile, depth, 0.0, rounding).unwrap_err();
        assert_eq!(
            error.code, "INVALID_GEOMETRY",
            "depth {depth}, rounding {rounding}"
        );
        assert_eq!(
            error.message,
            "positive depth and cap rounding within half depth required"
        );
    }
}
