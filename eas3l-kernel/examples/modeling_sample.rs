//! Direct native authoring/CPU queries without transport, Python or rendering.
use eas3l_kernel::modeling::{
    commands::{apply, Command},
    preparation::{prepare, PreparationPolicy, PreparationReply, PreparationRequest},
    sources::{SourceInput, SourceSpec},
    BooleanKind, ModifierSpec, Node, Operation, PrimitiveSpec, Shape, ShapeDescription,
};
use eas3l_kernel::{CpuCompileOptions, CpuInputs};

fn main() {
    let exact = prepare(PreparationRequest::SmoothBlend {
        use_smooth: true,
        radius: 5e-5,
        policy: PreparationPolicy::default(),
    })
    .expect("standalone source preparation");
    assert!(matches!(exact, PreparationReply::Scalar(radius) if radius == 5e-5));
    let mut cutter = PrimitiveSpec::box_size([1.5, 1.5, 3.0]);
    cutter.matrix[12] = 1.0;
    let shape = Shape::new(ShapeDescription {
        version: 1,
        output_id: "copies".into(),
        nodes: vec![
            Node {
                id: "block".into(),
                op: Operation::Primitive {
                    primitive: PrimitiveSpec::box_size([2.0; 3]),
                },
            },
            Node {
                id: "cutter".into(),
                op: Operation::Primitive { primitive: cutter },
            },
            Node {
                id: "part".into(),
                op: Operation::Boolean {
                    left: "block".into(),
                    right: "cutter".into(),
                    operation: BooleanKind::Difference,
                    blend: 0.0,
                    profile: 0.0,
                    smooth: 0.0,
                },
            },
            Node {
                id: "copies".into(),
                op: Operation::Modifier {
                    child: "part".into(),
                    modifier: ModifierSpec::Array {
                        count: 3,
                        offset: [1.0, 0.0, 0.0],
                        blend: 0.0,
                    },
                },
            },
        ],
    })
    .expect("valid modeling instructions");
    let compiled = shape
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .expect("native modeling compilation");
    let values = compiled.evaluator.evaluate_exact(&[
        [0.0; 3],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
    ]);
    assert_eq!(values, vec![-0.25, -0.25, -0.25, 0.75]);
    source_authoring();
    println!("EASEL_NATIVE_MODELING_EXAMPLE: PASS");
}

fn source_authoring() {
    let mut cutter = PrimitiveSpec::box_size([1.5, 1.0, 2.0]);
    cutter.matrix[12] = 0.75;
    let shape = Shape::new(ShapeDescription {
        version: 1,
        output_id: "copies".into(),
        nodes: vec![
            Node {
                id: "profile".into(),
                op: Operation::Source {
                    source: SourceSpec::new(SourceInput::Ngon {
                        points: vec![[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
                        radii: vec![0.0; 4],
                        profiles: vec![],
                        smooths: vec![],
                        half_depth: 0.5,
                    }),
                },
            },
            Node {
                id: "cutter".into(),
                op: Operation::Primitive { primitive: cutter },
            },
            Node {
                id: "part".into(),
                op: Operation::Boolean {
                    left: "profile".into(),
                    right: "cutter".into(),
                    operation: BooleanKind::Difference,
                    blend: 0.0,
                    profile: 0.0,
                    smooth: 0.0,
                },
            },
            Node {
                id: "copies".into(),
                op: Operation::Modifier {
                    child: "part".into(),
                    modifier: ModifierSpec::Array {
                        count: 2,
                        offset: [3.0, 0.0, 0.0],
                        blend: 0.0,
                    },
                },
            },
        ],
    })
    .expect("native source construction");
    let edited = apply(
        &shape,
        &[Command::Rename {
            id: "profile".into(),
            new_id: "outline".into(),
        }],
    )
    .expect("atomic native source edit");
    assert!(shape.resolved_source("profile").is_some());
    assert!(shape.resolved_source("outline").is_none());
    assert!(edited.resolved_source("profile").is_none());
    assert!(edited.resolved_source("outline").is_some());
    let compiled = edited
        .compile(CpuCompileOptions::default(), CpuInputs::default())
        .expect("source/Boolean/Array compilation");
    let distances = compiled.evaluator.evaluate_exact(&[
        [-0.5, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [2.5, 0.0, 0.0],
        [3.5, 0.0, 0.0],
    ]);
    for (actual, expected) in distances.iter().zip([-0.5, 0.5, -0.5, 0.5]) {
        assert!((actual - expected).abs() < 1e-7);
    }
    println!("EASEL_NATIVE_SOURCE_EXAMPLE: PASS");
}
