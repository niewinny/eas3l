use super::*;
use std::sync::Arc;
#[test]
fn native_display_buffers_preserve_counts_and_bulk_frames() {
    assert_eq!(
        Circle2::new([0.0; 2], 2.0)
            .unwrap()
            .polyline(None)
            .unwrap()
            .len(),
        129
    );
    let arc = Arc2::from_sagitta([-20.0, 10.0], [20.0, 10.0], 8.0).unwrap();
    assert_eq!(
        arc.polyline(None).unwrap().len(),
        12usize.max((arc.sweep().abs() * 32.0).ceil() as usize) + 1
    );
    let frame = RigidPlaneFrame::orthonormalized([1.0, 2.0, 3.0], [2.0, 0.0, 0.0], [1.0, 3.0, 0.0])
        .unwrap();
    assert_eq!(
        frame.to_world_many(&[[0.0; 2], [1.0, 2.0]], 0.0).unwrap(),
        vec![[1.0, 2.0, 3.0], [2.0, 4.0, 3.0]]
    );
    assert!(frame.to_world_many(&[], f64::INFINITY).is_err());
    let dashes = draw_dashes([0.0; 2], [8.0, 0.0], 8).unwrap();
    assert_eq!(dashes.len(), 4);
    assert_eq!(dashes[0], [[0.0; 2], [1.0, 0.0]]);
}
#[test]
fn tolerated_closed_seams_match_independent_circle_and_rectangle_oracles() {
    let radius = 4.0;
    let points = (0..=4)
        .map(|i| {
            let angle = i as f64 * std::f64::consts::FRAC_PI_2;
            [radius * angle.cos(), radius * angle.sin()]
        })
        .collect::<Vec<_>>();
    let spans = (0..4)
        .map(|i| {
            BoundarySpan::new(
                Some(format!("quarter{i}")),
                "arc".into(),
                Span2::Arc(Arc2::new(points[i], points[i + 1], [0.0; 2], false).unwrap()),
                0.0,
                1.0,
            )
            .unwrap()
        })
        .collect();
    let loop_ = BoundaryLoop::new(spans).unwrap();
    let point = [3.75, points[4][1] / 2.0];
    let region = BoundaryRegion::new(vec![loop_], "circle".into()).unwrap();
    near(
        region.evaluate(point).unwrap(),
        point[0].hypot(point[1]) - radius,
    );
    let packet = serde_json::to_string(&region).unwrap();
    let restored: BoundaryRegion = serde_json::from_str(&packet).unwrap();
    assert_eq!(restored.operation_id, region.operation_id);
    assert_eq!(restored.contributors(), region.contributors());
    assert_eq!(restored.loops[0].spans.len(), region.loops[0].spans.len());
    assert!(restored.contains(point).unwrap());
    near(restored.area(), region.area());
    near(
        restored.evaluate(point).unwrap(),
        point[0].hypot(point[1]) - radius,
    );
    let gap = 5e-10;
    let segments = [
        ([0.0, 0.0], [4.0, 0.0]),
        ([4.0, gap], [4.0, 4.0]),
        ([4.0, 4.0], [0.0, 4.0]),
        ([0.0, 4.0], [0.0, 0.0]),
    ];
    let spans = segments
        .into_iter()
        .enumerate()
        .map(|(i, (a, b))| {
            BoundarySpan::new(
                Some(i.to_string()),
                "line".into(),
                Span2::Line(Segment2::new(a, b).unwrap()),
                0.0,
                1.0,
            )
            .unwrap()
        })
        .collect();
    let loop_ = BoundaryLoop::new(spans).unwrap();
    assert_eq!(
        loop_.spans.len(),
        4,
        "derived closure must not create source identities"
    );
    assert!((loop_.signed_area() - 16.0).abs() < 1e-13);
    assert_eq!(loop_.distance([4.0, gap / 2.0]).unwrap(), 0.0);
    assert_eq!(loop_.reversed().distance([4.0, gap / 2.0]).unwrap(), 0.0);
    let packet = serde_json::to_string(&loop_).unwrap();
    let restored: BoundaryLoop = serde_json::from_str(&packet).unwrap();
    let provenance = |value: &BoundaryLoop| {
        value
            .spans
            .iter()
            .map(|span| {
                (
                    span.source_id.clone(),
                    span.role.clone(),
                    span.parameter_start,
                    span.parameter_end,
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(provenance(&restored), provenance(&loop_));
    assert_eq!(restored.spans.len(), 4);
    assert_eq!(restored.distance([4.0, gap / 2.0]).unwrap(), 0.0);
    assert!((restored.signed_area() - 16.0).abs() < 1e-13);
    assert!(restored.contains([2.0, 2.0]).unwrap());
    let region = BoundaryRegion::new(vec![loop_], "rectangle".into()).unwrap();
    assert_eq!(region.evaluate([4.0, gap / 2.0]).unwrap(), 0.0);
    assert_eq!(region.evaluate([-2.0, 2.0]).unwrap(), 2.0);
    let mut edited = rectangle(2.0, 2.0);
    if let Span2::Line(line) = &mut edited.spans[1].geometry {
        line.start[1] += gap;
    }
    assert_eq!(edited.distance([2.0, -2.0 + gap / 2.0]).unwrap(), 0.0);
    assert!((edited.signed_area() - 16.0).abs() < 1e-13);
}
fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} != {b}");
}
fn rectangle(x: f64, y: f64) -> BoundaryLoop {
    let p = [[-x, -y], [x, -y], [x, y], [-x, y]];
    BoundaryLoop::new(
        (0..4)
            .map(|i| {
                BoundarySpan::new(
                    Some(format!("edge{i}")),
                    "line".into(),
                    Span2::Line(Segment2::new(p[i], p[(i + 1) % 4]).unwrap()),
                    0.0,
                    1.0,
                )
                .unwrap()
            })
            .collect(),
    )
    .unwrap()
}
#[test]
fn sagitta_and_analytic_area_fixture() {
    let a = Arc2::from_sagitta([-20.0, 10.0], [20.0, 10.0], 8.0).unwrap();
    assert_eq!(a.center, [0.0, -11.0]);
    assert_eq!(a.radius(), 29.0);
    assert!(a.clockwise);
    let p = a.point_at(0.5).unwrap();
    near(p[0], 0.0);
    near(p[1], 18.0);
    near(
        500.0 - a.radius().powi(2) * (a.sweep().abs() - a.sweep().abs().sin()) / 2.0,
        279.988273697,
    );
    near(a.distance([0.0, -40.0]).unwrap(), 20.0f64.hypot(50.0));
}
#[test]
fn frame_subnormal_direction_and_parallel_translation_are_stable() {
    assert_eq!(
        Ray2::new([0.0; 2], [1e-320, 0.0]).unwrap().direction,
        [1.0, 0.0]
    );
    assert_eq!(
        RigidPlaneFrame::default()
            .ray_hit([3.0, 4.0, 1.0], [0.0, 0.0, -1e-310])
            .unwrap(),
        Some([3.0, 4.0])
    );
    let a = Segment2::new([0.0; 2], [1.0, 0.0]).unwrap();
    let b = Segment2::new([1e12, 1.0], [1e12 + 1.0, 1.0]).unwrap();
    assert_eq!(line_line(&a, &b).unwrap().kind, IntersectionKind::Parallel);
    let c = Circle2::new([1e12 + 0.5, 0.0], 1.0).unwrap();
    assert_eq!(
        line_circle(&a, &c).unwrap().points,
        vec![[1e12 - 0.5, 0.0], [1e12 + 1.5, 0.0]]
    );
}
#[test]
fn boundaries_holes_and_large_translation_retain_distance_and_area() {
    let outer = rectangle(4.0, 3.0);
    let hole = rectangle(1.0, 1.0).reversed();
    let r = BoundaryRegion::new(vec![outer, hole], "material".into()).unwrap();
    near(r.area(), 44.0);
    near(r.evaluate([0.0; 2]).unwrap(), 1.0);
    near(r.evaluate([2.0, 0.0]).unwrap(), -1.0);
    near(r.evaluate([5.0, 4.0]).unwrap(), 2.0f64.sqrt());
    let mut translated = rectangle(4.0, 3.0);
    for span in &mut translated.spans {
        if let Span2::Line(s) = &mut span.geometry {
            s.start = add(s.start, [1e12, -1e12]);
            s.end = add(s.end, [1e12, -1e12]);
        }
    }
    near(translated.signed_area(), 48.0);
}
#[test]
fn arc_loop_winding_and_unsigned_endpoints_are_analytic() {
    let upper = Arc2::from_sagitta([-1.0, 0.0], [1.0, 0.0], 1.0).unwrap();
    let lower = Arc2::from_sagitta([1.0, 0.0], [-1.0, 0.0], 1.0).unwrap();
    let spans = [upper, lower]
        .into_iter()
        .map(|a| {
            BoundarySpan::new(Some("circle".into()), "arc".into(), Span2::Arc(a), 0.0, 1.0).unwrap()
        })
        .collect();
    let loop_ = BoundaryLoop::new(spans).unwrap().reversed();
    near(loop_.signed_area(), std::f64::consts::PI);
    let r = BoundaryRegion::new(vec![loop_], "circle".into()).unwrap();
    near(r.evaluate([0.0; 2]).unwrap(), -1.0);
    near(r.evaluate([2.0, 0.0]).unwrap(), 1.0);
}
fn node(id: &str, kind: FieldKind2, inputs: &[&str], parameters: &[f64]) -> FieldNode2 {
    FieldNode2 {
        id: id.into(),
        kind,
        inputs: inputs.iter().map(|x| x.to_string()).collect(),
        parameters: parameters.to_vec(),
        source_ids: vec![],
    }
}
#[test]
fn typed_graph_dag_and_slot_rejections_are_checked() {
    let c = node("a", FieldKind2::Circle, &[], &[0.0, 0.0, 1.0]);
    let d = node("b", FieldKind2::Difference, &["a", "a"], &[]);
    let p = compile_graph(&[c.clone(), d], "b").unwrap();
    assert_eq!(p.guarantee(), DistanceGuarantee::DistanceBound);
    assert_eq!(p.evaluate([1.0, 0.0]).unwrap(), 0.0);
    let invalid = node("cycle", FieldKind2::Union, &["cycle", "a"], &[]);
    assert_eq!(
        compile_graph(&[c.clone(), invalid], "a").unwrap_err().code,
        "CYCLE"
    );
    assert_eq!(
        program_from_tape(std::slice::from_ref(&c), &[vec![0]], 0)
            .unwrap_err()
            .code,
        "INVALID_SLOT"
    );
    assert_eq!(
        Program2::new(
            vec![
                Instruction2 {
                    id: "a".into(),
                    source_ids: vec![],
                    op: Op2::Circle {
                        center: [0.0; 2],
                        radius: 1.0
                    }
                },
                Instruction2 {
                    id: "b".into(),
                    source_ids: vec![],
                    op: Op2::Circle {
                        center: [0.0; 2],
                        radius: 2.0
                    }
                }
            ],
            0
        )
        .unwrap_err()
        .code,
        "UNREACHABLE_INSTRUCTION"
    );
}
#[test]
fn deep_graph_is_iterative_and_unreachable_invalid_data_is_rejected() {
    let mut nodes = vec![node("leaf", FieldKind2::Circle, &[], &[0.0, 0.0, 1.0])];
    let mut last = "leaf".to_string();
    for i in 0..3000 {
        let id = format!("u{i}");
        nodes.push(node(&id, FieldKind2::Union, &[&last, "leaf"], &[]));
        last = id;
    }
    near(
        compile_graph(&nodes, &last)
            .unwrap()
            .evaluate([2.0, 0.0])
            .unwrap(),
        1.0,
    );
    nodes.push(node("invalid", FieldKind2::Circle, &[], &[0.0, 0.0, -1.0]));
    assert_eq!(
        compile_graph(&nodes, &last).unwrap_err().code,
        "INVALID_SIZE"
    );
}
#[test]
fn empty_exact_profile_does_not_retain_csg_contacts() {
    let empty = Arc::new(BoundaryRegion::new(vec![], "empty".into()).unwrap());
    let p = Arc::new(
        Program2::new(
            vec![Instruction2 {
                id: "empty".into(),
                source_ids: vec![],
                op: Op2::Boundary(empty.clone()),
            }],
            0,
        )
        .unwrap(),
    );
    assert_eq!(p.evaluate([0.0; 2]).unwrap(), f64::INFINITY);
    let e = Extrusion2::new(p, Some(empty), RigidPlaneFrame::default(), 4.0, 0.0, 0.0).unwrap();
    assert_eq!(e.evaluate_local([0.0; 3]).unwrap(), f64::INFINITY);
}
#[test]
fn extrusion_reference_matches_product_distance_and_rounding_guarantee() {
    let p = Arc::new(
        compile_graph(
            &[node("circle", FieldKind2::Circle, &[], &[0.0, 0.0, 2.0])],
            "circle",
        )
        .unwrap(),
    );
    let e = Extrusion2::new(p.clone(), None, RigidPlaneFrame::default(), 4.0, 1.0, 0.0).unwrap();
    near(e.evaluate_local([0.0, 0.0, 3.0]).unwrap(), -2.0);
    near(e.evaluate_local([5.0, 0.0, 9.0]).unwrap(), 5.0);
    assert_eq!(e.guarantee(), DistanceGuarantee::ExactDistance);
    assert_eq!(
        Extrusion2::new(p, None, RigidPlaneFrame::default(), 4.0, 1.0, 0.5)
            .unwrap()
            .guarantee(),
        DistanceGuarantee::DistanceBound
    );
}
