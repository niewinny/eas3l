//! Rust counterparts of the Python tests that held a sketch extrusion against an oracle:
//! `tests/test_easel_native.py::EaselNativeFieldTests` and the two tests of
//! `tests/test_easel_profile_sources_native.py::NativeProfileSourceTests` that used
//! `ExtrudedProfile` as their reference. Run with the `esdl,sketch` features (`meshing` adds the
//! mesher test).
//!
//! The Python built a sketch with the drawing commands, compiled a profile and compared two
//! fields point for point:
//!
//! * the reference, `ExtrudedProfile(profile, depth, cap_rounding=...)`: the `NativeExtrusion2`
//!   that `NativeSketchProfile.extrude` makes, that is `Extrusion2::new` over the profile's
//!   program, its exact region and its sketch plane (`reference` here);
//! * the candidate, `profile.source_spec(depth, units_to_model=scale, cap_rounding=...)` lifted
//!   by `eas3l.modeling.source(..).to_esdl()` and read back by
//!   `SDFEvaluator.from_esdl(..).evaluate_exact`. `lifted_source_spec` of the binding is
//!   `source_spec` here; `modeling_esdl` is `Shape::new(..).lower()` then
//!   `encode_scene_delta` with a full resync; `from_esdl` is `prepare_esdl(..).compile(..)`;
//!   `evaluate_exact` is `try_evaluate_exact` (`through_esdl`).
//!
//! `assertAlmostEqual` (7 places) is `< 5e-8` here; `assert_allclose(rtol=0, atol=a)` is
//! `<= a`.
#![cfg(all(feature = "sketch", feature = "esdl"))]

use eas3l_kernel::cpu::{prepare_esdl, CompiledCpuChain};
use eas3l_kernel::field::field2::{
    DistanceGuarantee, Extrusion2, ExtrusionParameters, RigidPlaneFrame, Span2,
};
use eas3l_kernel::model::profile::ProfileLift;
use eas3l_kernel::model::sketch::{
    Domain, Entity, Model, Operation as SketchOperation, OperationKind, Plane, Point,
};
use eas3l_kernel::model::SceneDelta;
use eas3l_kernel::modeling::sources::{resolve_source, SourceInput, SourceSpec};
use eas3l_kernel::modeling::{self, Node, Shape, ShapeDescription};
use eas3l_kernel::sketch::commands::{
    apply_drawing, change_operation, choose_region, create_sketch,
};
use eas3l_kernel::sketch::compiler::{compile_profile, CompiledProfile};
use eas3l_kernel::sketch::document::plane;
use eas3l_kernel::sketch::interaction::{DrawingKind, DrawingSession};
use eas3l_kernel::{CpuCompileOptions, CpuInputs};
use std::collections::BTreeMap;
use std::sync::Arc;

/// `_LOCAL_TOLERANCE`: a picometre in the local millimetre fixtures; a world-unit conversion
/// scales it once, just as it scales the distances.
const LOCAL_TOLERANCE: f64 = 1e-9;

/// `assertAlmostEqual(a, b)` at the default 7 places.
fn almost(a: f64, b: f64) {
    assert!((a - b).abs() < 5e-8, "{a} != {b}");
}

/// `np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)`.
fn assert_close(actual: &[f64], expected: &[f64], atol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= atol,
            "element {index}: {a} != {e} (atol {atol})"
        );
    }
}

/// `_draw`: the tool's confirmed positions, then the command.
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
    let intent = tool
        .intent
        .expect("the real Eas3l drawing session did not complete");
    apply_drawing(model, &intent, key, boolean, None, &BTreeMap::new())
        .unwrap()
        .model
}

/// `_rectangle_circle`: a rectangle (-5, -3)..(5, 3), then a circle centred (4, 0) of radius 4.
fn rectangle_circle(boolean: &str) -> Model {
    let model = draw(
        &create_sketch("plate", "Sketch", None, None).unwrap(),
        DrawingKind::Rectangle,
        [[-5.0, -3.0], [5.0, 3.0]],
        "rectangle",
        "UNION",
    );
    draw(
        &model,
        DrawingKind::Circle,
        [[4.0, 0.0], [8.0, 0.0]],
        "circle",
        boolean,
    )
}

/// `_islands`: two disjoint circles.
fn islands() -> Model {
    let first = draw(
        &create_sketch("islands", "Sketch", None, None).unwrap(),
        DrawingKind::Circle,
        [[-6.0, 0.0], [-4.0, 0.0]],
        "left",
        "UNION",
    );
    draw(
        &first,
        DrawingKind::Circle,
        [[6.0, 0.0], [9.0, 0.0]],
        "right",
        "UNION",
    )
}

/// `_annulus`: radius 10 minus radius 5, optionally with a radius 2 island, on `plane`.
fn annulus(island: bool, plane: Option<Plane>) -> Model {
    let model = draw(
        &create_sketch("nested", "Sketch", plane, None).unwrap(),
        DrawingKind::Circle,
        [[0.0, 0.0], [10.0, 0.0]],
        "outer",
        "UNION",
    );
    let model = draw(
        &model,
        DrawingKind::Circle,
        [[0.0, 0.0], [5.0, 0.0]],
        "hole",
        "DIFFERENCE",
    );
    if island {
        draw(
            &model,
            DrawingKind::Circle,
            [[0.0, 0.0], [2.0, 0.0]],
            "island",
            "UNION",
        )
    } else {
        model
    }
}

/// `_picked_cap`: the support-line/arc fixture. The pick retains the small region above the
/// circular cut, rather than a sampled outline of that region.
fn picked_cap() -> Model {
    let mut model = Model::new("picked-cap");
    model.document.domain = Domain {
        minimum: [-50.0, 0.0],
        maximum: [50.0, 60.0],
    };
    for (id, position, role) in [
        ("B", [-20.0, 10.0], "authored"),
        ("A", [0.0, 35.0], "authored"),
        ("C", [20.0, 10.0], "authored"),
        ("O", [0.0, -11.0], "implicit_center"),
    ] {
        model.document.points.push(Point {
            id: id.into(),
            position,
            role: role.into(),
        });
    }
    for (id, start, end) in [("left", "B", "A"), ("right", "A", "C")] {
        model.document.entities.push(Entity::Line {
            id: id.into(),
            start: start.into(),
            end: end.into(),
            construction: false,
            extension: "infinite_support".into(),
        });
    }
    // `ArcEntity("cut", "B", "C", "O", True)`: the fifth field is `clockwise`.
    model.document.entities.push(Entity::Arc {
        id: "cut".into(),
        start: "B".into(),
        end: "C".into(),
        center: "O".into(),
        clockwise: true,
        construction: false,
        extension: "tangent_rays".into(),
    });
    choose_region(&model, [0.0, 25.0], "cap", None, true)
        .unwrap()
        .model
}

/// `numpy.linspace(start, stop, count)`: `start + i * step`, the last element exactly `stop`.
fn linspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    let step = (stop - start) / (count - 1) as f64;
    (0..count)
        .map(|i| {
            if i == count - 1 {
                stop
            } else {
                start + i as f64 * step
            }
        })
        .collect()
}

/// `_grid`: five layers around the slab over the profile's bounds, with a margin.
fn grid(profile: &CompiledProfile, depth: f64) -> Vec<[f64; 3]> {
    let (lo, hi) = profile.bounds.expect("a non-empty profile has bounds");
    let margin = 1.0f64.max(0.1 * (hi[0] - lo[0]).hypot(hi[1] - lo[1]));
    let mut points = Vec::new();
    for z in [-1.0, 0.0, depth / 2.0, depth, depth + 1.0] {
        for x in linspace(lo[0] - margin, hi[0] + margin, 31) {
            for y in linspace(lo[1] - margin, hi[1] + margin, 29) {
                points.push([x, y, z]);
            }
        }
    }
    points
}

/// `NativeSketchProfile.extrude`: the profile's program, exact region and sketch plane. This is
/// what `ExtrudedProfile` held.
fn reference(profile: &CompiledProfile, depth: f64, offset: f64, cap_rounding: f64) -> Extrusion2 {
    Extrusion2::new(
        profile.program.clone(),
        profile.region.clone(),
        plane(&profile.model.document.plane).unwrap(),
        depth,
        offset,
        cap_rounding,
    )
    .unwrap()
}

/// `NativeSketchProfile.source_spec` (`lifted_source_spec`): the selected program on its native
/// plane, with the plane's origin scaled once.
fn source_spec(
    profile: &CompiledProfile,
    depth: f64,
    units_to_model: f64,
    offset: f64,
    cap_rounding: f64,
) -> SourceSpec {
    assert!(
        units_to_model > 0.0,
        "units-to-model scale must be positive"
    );
    ExtrusionParameters::new(depth, offset, cap_rounding).unwrap();
    let frame = plane(&profile.model.document.plane).unwrap();
    let normal = frame.normal();
    let origin = frame.origin.map(|coordinate| coordinate * units_to_model);
    assert!(origin.iter().all(|coordinate| coordinate.is_finite()));
    let mut source = SourceSpec::new(SourceInput::Profile {
        program: profile.export_program().unwrap(),
        units_to_model,
        lift: ProfileLift::Extrusion {
            depth,
            offset,
            cap_rounding,
            cap_profile: 0,
            cap_smooth: 0.0,
        },
    });
    source.matrix = [
        frame.x_axis[0],
        frame.x_axis[1],
        frame.x_axis[2],
        0.0,
        frame.y_axis[0],
        frame.y_axis[1],
        frame.y_axis[2],
        0.0,
        normal[0],
        normal[1],
        normal[2],
        0.0,
        origin[0],
        origin[1],
        origin[2],
        1.0,
    ];
    source
}

/// `eas3l.modeling.source(spec)`: one source node, "n0" as `Shape.description` names it.
fn source_shape(spec: SourceSpec) -> Shape {
    Shape::new(ShapeDescription {
        version: 1,
        output_id: "n0".into(),
        nodes: vec![Node {
            id: "n0".into(),
            op: modeling::Operation::Source { source: spec },
        }],
    })
    .unwrap()
}

/// `Shape.to_esdl()` then `SDFEvaluator.from_esdl(..)`.
fn through_esdl(spec: SourceSpec) -> CompiledCpuChain {
    let raw = source_shape(spec).lower().unwrap();
    let bytes = eas3l_kernel::esdl::encode_scene_delta(&SceneDelta {
        dirty: vec![raw],
        full_resync: true,
        ..SceneDelta::default()
    });
    prepare_esdl(&bytes, None, CpuCompileOptions::default())
        .unwrap()
        .compile(CpuInputs::default())
        .unwrap()
}

/// `EaselNativeFieldTests.assert_field_matches`: the reference extrusion and the ESDL lift of
/// the same profile agree at every sample, signs included. Returns the profile and the lifted
/// field's values.
fn assert_field_matches(
    model: &Model,
    depth: f64,
    rounding: f64,
    scale: f64,
    samples: Option<&[[f64; 3]]>,
) -> (CompiledProfile, Vec<f64>) {
    let profile = compile_profile(model, None).unwrap();
    assert_eq!(profile.guarantee(), DistanceGuarantee::ExactDistance);
    assert!(profile.region.is_some());
    assert!(!profile.is_empty());
    let local = samples.map_or_else(|| grid(&profile, depth), <[_]>::to_vec);
    let oracle = reference(&profile, depth, 0.0, rounding);
    let expected: Vec<f64> = local
        .iter()
        .map(|&point| oracle.evaluate_local(point).unwrap() * scale)
        .collect();
    let frame = plane(&model.document.plane).unwrap();
    let world: Vec<[f64; 3]> = local
        .iter()
        .map(|point| {
            frame
                .to_world([point[0], point[1]], point[2])
                .unwrap()
                .map(|coordinate| coordinate * scale)
        })
        .collect();
    let compiled = through_esdl(source_spec(&profile, depth, scale, 0.0, rounding));
    // The oracle queries outside the mesher's culling box too. The exact entry point evaluates
    // the actual field there, rather than the bounded fast path's far-away sentinel.
    let actual = compiled.evaluator.try_evaluate_exact(&world).unwrap();
    assert!(actual.iter().all(|value| value.is_finite()));
    let [bmin, bmax] = compiled.bounds.expect("a non-empty profile has bounds");
    assert!(bmin.iter().chain(&bmax).all(|value| value.is_finite()));
    let tolerance = LOCAL_TOLERANCE * scale;
    assert_close(&actual, &expected, tolerance);
    let clear: Vec<usize> = (0..expected.len())
        .filter(|&i| expected[i].abs() > tolerance)
        .collect();
    assert!(!clear.is_empty());
    for i in clear {
        assert_eq!(actual[i] < 0.0, expected[i] < 0.0, "sign at sample {i}");
    }
    (profile, actual)
}

/// `assert_field_matches` with the Python defaults: depth 8, no rounding, scale 1, the grid.
fn matches(model: &Model) -> (CompiledProfile, Vec<f64>) {
    assert_field_matches(model, 8.0, 0.0, 1.0, None)
}

/// `assert_field_matches(model, samples=...)`.
fn matches_at(model: &Model, samples: &[[f64; 3]]) -> Vec<f64> {
    assert_field_matches(model, 8.0, 0.0, 1.0, Some(samples)).1
}

/// `tests/test_easel_native.py::EaselNativeFieldTests::test_rectangle_circle_boolean_distances_and_signs`
#[test]
fn rectangle_circle_boolean_distances_and_signs() {
    for kind in ["UNION", "DIFFERENCE", "INTERSECTION"] {
        let (profile, _actual) = matches(&rectangle_circle(kind));
        assert!(
            profile
                .region
                .as_ref()
                .unwrap()
                .boundary()
                .any(|span| matches!(span.geometry, Span2::Arc(_))),
            "{kind}: no arc in the boundary"
        );
    }
}

/// `tests/test_easel_native.py::EaselNativeFieldTests::test_hole_stays_empty_inside_the_outer_boundary`
#[test]
fn hole_stays_empty_inside_the_outer_boundary() {
    let model = annulus(false, None);
    let (profile, _actual) = matches(&model);
    assert_eq!(profile.region.as_ref().unwrap().loops.len(), 2);
    let distances = matches_at(
        &model,
        &[[0.0, 0.0, 4.0], [7.0, 0.0, 4.0], [12.0, 0.0, 4.0]],
    );
    assert_close(&distances, &[5.0, -2.0, 2.0], 5e-5);
}

/// `tests/test_easel_native.py::EaselNativeFieldTests::test_disjoint_islands_have_no_bridge_or_dropped_contour`
#[test]
fn disjoint_islands_have_no_bridge_or_dropped_contour() {
    let model = islands();
    let (profile, _actual) = matches(&model);
    assert_eq!(profile.region.as_ref().unwrap().loops.len(), 2);
    let distances = matches_at(
        &model,
        &[[-6.0, 0.0, 4.0], [0.0, 0.0, 4.0], [6.0, 0.0, 4.0]],
    );
    assert_close(&distances, &[-2.0, 3.0, -3.0], 5e-5);
}

/// `tests/test_easel_native.py::EaselNativeFieldTests::test_island_inside_a_hole_uses_material_left_nesting`
#[test]
fn island_inside_a_hole_uses_material_left_nesting() {
    let model = annulus(true, None);
    let (profile, _actual) = matches(&model);
    assert_eq!(profile.region.as_ref().unwrap().loops.len(), 3);
    let distances = matches_at(&model, &[[0.0, 0.0, 4.0], [3.5, 0.0, 4.0], [7.0, 0.0, 4.0]]);
    assert_close(&distances, &[-2.0, 1.5, -2.0], 5e-5);
}

/// `tests/test_easel_native.py::EaselNativeFieldTests::test_union_uses_exposed_distance_across_hidden_source_edges`
#[test]
fn union_uses_exposed_distance_across_hidden_source_edges() {
    let first = draw(
        &create_sketch("overlap", "Sketch", None, None).unwrap(),
        DrawingKind::Circle,
        [[-1.0, 0.0], [1.0, 0.0]],
        "left",
        "UNION",
    );
    let both = draw(
        &first,
        DrawingKind::Circle,
        [[1.0, 0.0], [3.0, 0.0]],
        "right",
        "UNION",
    );
    matches(&both);
    let distances = matches_at(&both, &[[0.0, 0.0, 4.0], [-1.0, 0.0, 4.0], [1.0, 0.0, 4.0]]);
    assert!((distances[0] + 3f64.sqrt()).abs() <= 5e-5);
    assert!((distances[0] + 1.0).abs() > 0.5);
}

/// `tests/test_easel_native.py::EaselNativeFieldTests::test_picked_support_line_and_arc_cap_reaches_native_unchanged`
#[test]
fn picked_support_line_and_arc_cap_reaches_native_unchanged() {
    let model = picked_cap();
    let (profile, _actual) = matches(&model);
    almost(profile.region.as_ref().unwrap().area(), 279.988273697);
    let distances = matches_at(&model, &[[0.0, 25.0, 4.0], [0.0, 15.0, 4.0]]);
    assert!(distances[0] < 0.0);
    assert!(distances[1] > 0.0);
}

/// `tests/test_easel_native.py::EaselNativeFieldTests::test_rotation_mm_world_scale_depth_and_circular_cap_rounding`
#[test]
fn rotation_mm_world_scale_depth_and_circular_cap_rounding() {
    let axis = 0.5f64.sqrt();
    let rotated = Plane {
        origin: [120.0, -45.0, 70.0],
        x_axis: [axis, axis, 0.0],
        y_axis: [0.0, 0.0, 1.0],
    };
    let model = annulus(false, Some(rotated));
    let radius = 1.25;
    for scale in [1.0, 0.001] {
        assert_field_matches(&model, 8.0, radius, scale, None);
        let outer_edge = 10.0 - radius + radius / 2f64.sqrt();
        let inner_edge = 5.0 + radius - radius / 2f64.sqrt();
        let height = radius - radius / 2f64.sqrt();
        let (_profile, values) = assert_field_matches(
            &model,
            8.0,
            radius,
            scale,
            Some(&[
                [outer_edge, 0.0, height],
                [inner_edge, 0.0, height],
                [7.0, 0.0, 0.0],
                [7.0, 0.0, 8.0],
                [7.0, 0.0, -2.0],
                [7.0, 0.0, 10.0],
            ]),
        );
        let expected = [0.0, 0.0, 0.0, 0.0, 2.0, 2.0].map(|value| value * scale);
        assert_close(&values, &expected, LOCAL_TOLERANCE * scale);
    }
}

/// `tests/test_easel_native.py::EaselNativeFieldTests::test_operation_edit_recompiles_same_sources_to_a_new_native_field`
#[test]
fn operation_edit_recompiles_same_sources_to_a_new_native_field() {
    let difference = rectangle_circle("DIFFERENCE");
    let output = difference.output_id.clone().unwrap();
    let union = change_operation(&difference, &output, Some(OperationKind::Union), None, None)
        .unwrap()
        .model;
    assert_eq!(union.document.points, difference.document.points);
    assert_eq!(union.document.entities, difference.document.entities);
    let samples = [[4.0, 0.0, 4.0], [0.0, 0.0, 4.0], [7.0, 0.0, 4.0]];
    let cut = matches_at(&difference, &samples);
    let joined = matches_at(&union, &samples);
    assert!(cut[0] > 0.0);
    assert!(joined[0] < 0.0);
}

/// `selected` of `tests/test_easel_profile_sources_native.py`: an outer circle of radius 2 and an
/// inner one of radius `inner`, combined by `kind`. An inner radius of 2 aliases the outer entity
/// (A-A; distinct coincident authored spans are outside the sketch topology contract).
fn selected(
    kind: OperationKind,
    inner: f64,
    width: f64,
    domain: f64,
    plane: Option<Plane>,
) -> CompiledProfile {
    let mut model = Model::new("profile-source-consumer");
    if let Some(plane) = plane {
        model.document.plane = plane;
    }
    model.document.domain = Domain {
        minimum: [-domain; 2],
        maximum: [domain; 2],
    };
    model.document.drawing_axis_angle = 0.7;
    model.document.points.push(Point {
        id: "center".into(),
        position: [0.0, 0.0],
        role: "authored".into(),
    });
    for (id, radius) in [("outer", 2.0), ("inner", inner)] {
        if id == "inner" && inner == 2.0 {
            continue;
        }
        model.document.entities.push(Entity::Circle {
            id: id.into(),
            center: "center".into(),
            radius,
            construction: false,
        });
    }
    let leaf = |id: &str, source: &str| SketchOperation {
        id: id.into(),
        kind: OperationKind::Circle,
        inputs: Vec::new(),
        sources: vec![source.into()],
        rings: Vec::new(),
        recipe: None,
        blend_width: 0.0,
    };
    model.operations.push(leaf("outer", "outer"));
    model
        .operations
        .push(leaf("inner", if inner == 2.0 { "outer" } else { "inner" }));
    model.operations.push(SketchOperation {
        id: "selected".into(),
        kind,
        inputs: vec!["outer".into(), "inner".into()],
        sources: Vec::new(),
        rings: Vec::new(),
        recipe: None,
        blend_width: width,
    });
    model.output_id = Some("selected".into());
    compile_profile(&model, None).unwrap()
}

/// `tests/test_easel_profile_sources_native.py::NativeProfileSourceTests::test_selected_hard_and_smooth_field_on_plane_matches_extrusion_oracle`
///
/// The hard difference keeps its exact region, the smooth union has none (the Python only
/// labelled its subtests with that). The Python also read the cached `prepare_cpu` handle,
/// compared `shape.compile()` and `shape.compile(assets=SourceAssets({}))` and the ESDL path to
/// the oracle at `atol=1e-12`; the handle's caching, the mutable spatial dictionary and the
/// four-item reply of `from_esdl` are facade-only.
#[test]
fn selected_hard_and_smooth_field_on_plane_matches_extrusion_oracle() {
    let sketch_plane = Plane {
        origin: [750.0, -1250.0, 2500.0],
        x_axis: [0.0, 1.0, 0.0],
        y_axis: [0.0, 0.0, 1.0],
    };
    let frame: RigidPlaneFrame = plane(&sketch_plane).unwrap();
    let mut local = Vec::new();
    for x in linspace(-3.0, 3.0, 9) {
        for y in [-2.5, -0.5, 0.0, 1.0, 2.5] {
            for z in [-2.0, -1.0, 0.0, 1.0, 2.0] {
                local.push([x, y, z]);
            }
        }
    }
    let world: Vec<[f64; 3]> = local
        .iter()
        .map(|point| {
            frame
                .to_world([point[0], point[1]], point[2])
                .unwrap()
                .map(|coordinate| coordinate * 0.001)
        })
        .collect();
    for (profile, has_region) in [
        (
            selected(
                OperationKind::Difference,
                1.0,
                0.0,
                5.0,
                Some(sketch_plane.clone()),
            ),
            true,
        ),
        (
            selected(
                OperationKind::SmoothUnion,
                1.5,
                0.375,
                1.25,
                Some(sketch_plane.clone()),
            ),
            false,
        ),
    ] {
        assert_eq!(
            profile.region.is_some(),
            has_region,
            "{}",
            profile.output_id
        );
        let spec = source_spec(&profile, 2.0, 0.001, -1.0, 0.125);
        let oracle = reference(&profile, 2.0, -1.0, 0.125);
        let expected: Vec<f64> = local
            .iter()
            .map(|&point| oracle.evaluate_local(point).unwrap() * 0.001)
            .collect();
        let direct = source_shape(spec.clone())
            .compile(CpuCompileOptions::default(), CpuInputs::default())
            .unwrap();
        // `shape.compile(assets=sources.SourceAssets({}))`
        let with_assets = Shape::new_with_assets(
            source_shape(spec.clone()).description().clone(),
            &Default::default(),
        )
        .unwrap()
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
        // `eas3l_native.sources_resolve(..).prepare_cpu()`
        let prepared = resolve_source(&spec).unwrap().prepare_cpu().unwrap();
        assert!(!prepared.spatial.known_empty);
        assert_eq!(
            prepared.spatial.bbox_min,
            prepared.compiled.bounds.map(|bounds| bounds[0])
        );
        assert_eq!(
            prepared.spatial.bbox_max,
            prepared.compiled.bounds.map(|bounds| bounds[1])
        );
        let reply = through_esdl(spec);
        assert!(reply.bounds.is_some());
        for (name, compiled) in [
            ("prepared source", &prepared.compiled),
            ("direct", &direct),
            ("with assets", &with_assets),
            ("esdl", &reply),
        ] {
            let actual = compiled.evaluator.try_evaluate_exact(&world).unwrap();
            assert_eq!(actual.len(), expected.len(), "{name}");
            assert_close(&actual, &expected, 1e-12);
        }
    }
}

/// `tests/test_easel_profile_sources_native.py::NativeProfileSourceTests::test_annular_mesh_keeps_the_hole_for_all_meshers`
///
/// The oracle is the exact-region extrusion the Python held (the sibling test in
/// `profile_consumers.rs` reads the program alone), the adaptive mesher keeps its Python default
/// depth of 2, and the face centres are the mean of the faces' f32 vertices taken in f64.
#[cfg(feature = "meshing")]
#[test]
fn annular_mesh_keeps_the_hole_for_all_meshers() {
    use eas3l_kernel::meshing::{
        AdaptiveDualContouringMesher, DualContouringMesher, MarchingCubesMesher, NoProgress,
    };
    let profile = selected(OperationKind::Difference, 1.0, 0.0, 5.0, None);
    let compiled = source_shape(source_spec(&profile, 2.0, 1.0, -1.0, 0.0))
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .unwrap();
    let field = compiled.evaluator.core().clone();
    let [minimum, maximum] = compiled.bounds.unwrap();
    let oracle = reference(&profile, 2.0, -1.0, 0.0);
    let cell = (maximum[0] - minimum[0]) / 23.0;
    for method in [
        "MARCHING_CUBES",
        "DUAL_CONTOURING",
        "ADAPTIVE_DUAL_CONTOURING",
    ] {
        let mesh = match method {
            "MARCHING_CUBES" => MarchingCubesMesher::new(field.clone(), 24).try_generate(
                minimum,
                maximum,
                &NoProgress,
            ),
            "DUAL_CONTOURING" => DualContouringMesher::new(field.clone(), 24).try_generate(
                minimum,
                maximum,
                &NoProgress,
            ),
            _ => AdaptiveDualContouringMesher::new(field.clone(), 24, 2, 30.0).try_generate(
                minimum,
                maximum,
                &NoProgress,
            ),
        }
        .unwrap();
        let points: Vec<[f64; 3]> = mesh
            .vertices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|point| point.map(f64::from))
            .collect();
        assert!(!points.is_empty(), "{method}");
        assert!(!mesh.face_indices.is_empty(), "{method}");
        assert!(points.iter().flatten().all(|value| value.is_finite()));
        let worst = points
            .iter()
            .map(|&point| oracle.evaluate_local(point).unwrap().abs())
            .fold(0.0, f64::max);
        assert!(worst <= 1.5 * cell, "{method}: {worst} > {}", 1.5 * cell);
        for (&start, &count) in mesh.loop_starts.iter().zip(&mesh.face_sizes) {
            let (start, count) = (start as usize, count as usize);
            let mut center = [0.0; 3];
            for &index in &mesh.face_indices[start..start + count] {
                for (sum, coordinate) in center.iter_mut().zip(points[index as usize]) {
                    *sum += coordinate / count as f64;
                }
            }
            assert!(
                center[0].hypot(center[1]) >= 1.0 - 1.5 * cell,
                "{method}: a face centre inside the hole"
            );
        }
    }
}
