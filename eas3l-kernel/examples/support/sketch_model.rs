//! A downstream author/solve/compile/query/extrude flow using only the facade.
use eas3l_kernel::field::field2::{DistanceGuarantee, Extrusion2, RigidPlaneFrame};
use eas3l_kernel::model::sketch::{Model, OperationKind};
use eas3l_kernel::sketch::{
    commands::{apply_drawing, change_operation, create_sketch},
    compiler::compile_profile,
    interaction::{DrawingKind, DrawingSession},
};
use std::collections::BTreeMap;
use std::sync::Arc;

fn draw(
    model: &Model,
    kind: DrawingKind,
    a: [f64; 2],
    b: [f64; 2],
) -> eas3l_kernel::sketch::interaction::DrawingIntent {
    let mut session = DrawingSession::new(kind, Arc::new(model.document.clone()), &[]).unwrap();
    assert!(session.confirm(Some(a), None).unwrap().is_none());
    session.confirm(Some(b), None).unwrap().unwrap()
}

pub fn check_sketch() {
    let blank = create_sketch("plate", "Plate", None, None).unwrap();
    let rectangle = draw(&blank, DrawingKind::Rectangle, [-5.0, -4.0], [5.0, 4.0]);
    let result = apply_drawing(
        &blank,
        &rectangle,
        "outer",
        "UNION",
        None,
        &BTreeMap::from([("width".into(), 10.0), ("height".into(), 8.0)]),
    )
    .unwrap();
    assert!(result.report.as_ref().unwrap().success());
    assert_eq!(result.created["edge0"], "outer:edge0");
    let plate = result.model;
    let circle = draw(&plate, DrawingKind::Circle, [0.0, 0.0], [2.0, 0.0]);
    let cut = apply_drawing(
        &plate,
        &circle,
        "hole",
        "DIFFERENCE",
        None,
        &BTreeMap::new(),
    )
    .unwrap();
    let profile = compile_profile(&cut.model, None).unwrap();
    assert_eq!(profile.guarantee(), DistanceGuarantee::ExactDistance);
    assert!((profile.evaluate([0.0, 0.0]).unwrap() - 2.0).abs() < 1e-8);
    assert!(profile.evaluate([3.0, 0.0]).unwrap() < 0.0);
    let changed = change_operation(
        &cut.model,
        &cut.created["operation"],
        Some(OperationKind::Union),
        None,
        None,
    )
    .unwrap();
    assert_eq!(changed.model.document.points, cut.model.document.points);
    let united = compile_profile(&changed.model, None).unwrap();
    assert!(united.evaluate([0.0, 0.0]).unwrap() < 0.0);
    // The previously compiled immutable tape retains its cut and source IDs.
    assert!(profile.evaluate([0.0, 0.0]).unwrap() > 0.0);
    let solid = Extrusion2::new(
        united.program.clone(),
        united.region.clone(),
        RigidPlaneFrame::new([0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).unwrap(),
        6.0,
        0.0,
        0.0,
    )
    .unwrap();
    assert!((solid.evaluate_world([0.0, 0.0, -1.0]).unwrap() - 1.0).abs() < 1e-8);
    assert!((solid.evaluate_world([0.0, 0.0, 3.0]).unwrap() + 3.0).abs() < 1e-8);
    println!("EASEL_RUST_SKETCH: PASS");
}
