use super::*;
use eas3l_sdf::field2::{
    Arc2, Boolean2, BoundaryLoop, BoundaryRegion, Instruction2, Segment2, Span2,
};
use std::sync::Arc;

const DISPLAY_RUN_FOR_TEST: usize = 8;

fn line(id: &str, start: [f64; 2], end: [f64; 2]) -> BoundarySpan {
    BoundarySpan::new(
        Some(id.into()),
        "source".into(),
        Span2::Line(Segment2::new(start, end).unwrap()),
        0.0,
        1.0,
    )
    .unwrap()
}

fn arc(id: &str, start: [f64; 2], end: [f64; 2], center: [f64; 2], cw: bool) -> BoundarySpan {
    BoundarySpan::new(
        Some(id.into()),
        "source".into(),
        Span2::Arc(Arc2::new(start, end, center, cw).unwrap()),
        0.0,
        1.0,
    )
    .unwrap()
}

fn square(prefix: &str, at: [f64; 2], half: f64) -> Arc<BoundaryRegion> {
    let [x, y] = at;
    let corners = [
        [x - half, y - half],
        [x + half, y - half],
        [x + half, y + half],
        [x - half, y + half],
    ];
    let spans = (0..4)
        .map(|i| line(&format!("{prefix}{i}"), corners[i], corners[(i + 1) % 4]))
        .collect();
    Arc::new(BoundaryRegion::new(vec![BoundaryLoop::new(spans).unwrap()], "out".into()).unwrap())
}

fn leaf_program(region: Arc<BoundaryRegion>) -> Program2 {
    Program2::new(
        vec![Instruction2 {
            id: "out".into(),
            source_ids: vec![],
            op: Op2::Boundary(region),
        }],
        0,
    )
    .unwrap()
}

/// The row a shader reads for a decoded span of the boundary at `data`.
fn span_entry(rows: &[[f32; 4]], data: usize, span: usize) -> [f32; 4] {
    rows[rows[data][3] as usize + span]
}

#[test]
fn a_hard_result_is_one_leaf_step_and_every_span_has_its_owner() {
    let program = leaf_program(square("edge", [0.0, 0.0], 10.0));
    let encoded = display_rows(Some(&program), &[]).unwrap();
    let rows = &encoded.rows;
    assert_eq!(rows[0][1], 1.0, "one leaf");
    assert_eq!(rows[0][2], 2.0, "the directory vmProfileLeaf reads");
    assert_eq!(rows[0][3] as usize, rows.len());
    assert_eq!(rows[1][1], 1.0, "one step");
    assert_eq!(rows[1][3], -1.0, "no lone sources");
    let step = rows[rows[1][0] as usize];
    assert_eq!(step[0] as u32 & 255, LEAF_STEP);
    assert_eq!(step[1], 0.0);
    assert_eq!(rows[2][0], 3.0, "a boundary leaf");
    assert_eq!(
        encoded.owners,
        ["edge0", "edge1", "edge2", "edge3"].map(|id| Some(id.to_string()))
    );
    assert_eq!(encoded.lone_start, 4);
    let data = rows[2][1] as usize;
    assert_eq!(rows[data][0], 1.0, "one loop");
    assert_eq!(rows[data][1], 4.0, "four spans");
    assert_eq!(rows[data + 1][2], 0.0, "colour base");
}

#[test]
fn each_loop_says_where_its_spans_start() {
    let outer = square("outer", [0.0, 0.0], 10.0);
    let hole = BoundaryLoop::new(
        [[-2.0, -2.0], [-2.0, 2.0], [2.0, 2.0], [2.0, -2.0]]
            .iter()
            .enumerate()
            .map(|(index, corner)| {
                let next = [[-2.0, 2.0], [2.0, 2.0], [2.0, -2.0], [-2.0, -2.0]][index];
                line(&format!("hole{index}"), *corner, next)
            })
            .collect(),
    )
    .unwrap();
    let region =
        Arc::new(BoundaryRegion::new(vec![outer.loops[0].clone(), hole], "out".into()).unwrap());
    let lone = [line("guide", [20.0, 0.0], [30.0, 0.0])];
    let encoded = display_rows(Some(&leaf_program(region)), &lone).unwrap();
    assert_eq!(encoded.loop_starts, [0, 4], "the lone sources are no loop");
    assert_eq!(encoded.owners[0].as_deref(), Some("outer0"));
    assert_eq!(encoded.owners[4].as_deref(), Some("hole0"));
}

#[test]
fn a_long_loop_is_still_one_loop_for_its_spans() {
    let region = Arc::new(
        BoundaryRegion::new(vec![ring("a", [3.0, -2.0], 30.0, 28, false)], "out".into()).unwrap(),
    );
    let encoded = display_rows(Some(&leaf_program(region)), &[]).unwrap();
    assert_eq!(encoded.loop_starts, [0]);
}

#[test]
fn lone_sources_follow_the_field_in_the_colour_table() {
    let program = leaf_program(square("edge", [0.0, 0.0], 10.0));
    let lone = [
        line("guide", [20.0, 0.0], [30.0, 0.0]),
        arc("bow", [40.0, 0.0], [50.0, 0.0], [45.0, 0.0], true),
    ];
    let encoded = display_rows(Some(&program), &lone).unwrap();
    let rows = &encoded.rows;
    assert_eq!(rows[0][1], 2.0, "the field's leaf and the lone one");
    assert_eq!(rows[1][3], 1.0, "the lone leaf");
    let data = rows[3][1] as usize;
    assert_eq!(
        rows[data + 1][2],
        4.0,
        "its spans follow the field's in the table"
    );
    assert_eq!(encoded.lone_start, 4);
    assert_eq!(encoded.owners[4].as_deref(), Some("guide"));
    assert!(encoded.owners[5..]
        .iter()
        .all(|o| o.as_deref() == Some("bow")));
    assert!(encoded.owners.len() >= 6);
}

#[test]
fn no_material_leaves_only_the_lone_sources() {
    let lone = [line("guide", [0.0, 0.0], [10.0, 0.0])];
    let encoded = display_rows(None, &lone).unwrap();
    assert_eq!(encoded.rows[1][1], 0.0, "no steps");
    assert_eq!(encoded.rows[1][3], 0.0);
    assert_eq!(encoded.lone_start, 0);
    assert_eq!(encoded.owners, [Some("guide".to_string())]);
    let empty = display_rows(None, &[]).unwrap();
    assert_eq!(empty.rows[1][1], 0.0);
    assert_eq!(empty.rows[1][3], -1.0);
    assert!(empty.owners.is_empty());
}

#[test]
fn a_half_turn_splits_at_its_pole_and_keeps_its_owner() {
    let half = arc("big", [10.0, 0.0], [-10.0, 0.0], [0.0, 0.0], false);
    let encoded = display_rows(None, &[half]).unwrap();
    let data = encoded.rows[2][1] as usize;
    let count = encoded.rows[data][1] as usize;
    assert!(count >= 2, "a half turn over a pole is two monotone arcs");
    assert!(encoded.owners.iter().all(|o| o.as_deref() == Some("big")));
    assert_eq!(encoded.owners.len(), count);
    assert_eq!(span_entry(&encoded.rows, data, 0)[0], 1.0, "still an arc");
}

#[test]
fn an_arc_too_shallow_for_f32_draws_as_its_chord() {
    let radius = 1.0e6;
    let drop = radius - (radius * radius - 0.0001f64 * 0.0001).sqrt();
    let shallow = arc(
        "flat",
        [-0.0001, radius - drop],
        [0.0001, radius - drop],
        [0.0, 0.0],
        true,
    );
    let encoded = display_rows(None, &[shallow]).unwrap();
    let data = encoded.rows[2][1] as usize;
    assert_eq!(encoded.owners, [Some("flat".to_string())]);
    assert_eq!(span_entry(&encoded.rows, data, 0)[0], 0.0, "a line");
}

#[test]
fn a_span_that_collapses_in_f32_goes_and_the_loop_still_closes() {
    let a = [1000.0, 0.0];
    let b = [1000.000000001, 0.0];
    let c = [1000.0, 10.0];
    let spans = vec![line("tiny", a, b), line("up", b, c), line("back", c, a)];
    let region = Arc::new(
        BoundaryRegion::new(vec![BoundaryLoop::new(spans).unwrap()], "out".into()).unwrap(),
    );
    let program = leaf_program(region);
    let encoded = display_rows(Some(&program), &[]).unwrap();
    assert!(encoded.owners.iter().all(|o| o.as_deref() != Some("tiny")));
    assert!(encoded.owners.iter().any(|o| o.as_deref() == Some("up")));
}

/// The shader's walk, in its order and with its skips: the distance, and the spans it read.
fn shader_walk(rows: &[[f32; 4]], data: usize, p: [f32; 2]) -> (f32, usize) {
    let header = rows[data];
    let vertices = rows[data + 1][1] as usize;
    let boxes = rows[data + 1][3] as usize;
    let vertex = |index: f32| {
        let row = rows[vertices + index as usize];
        if row[0] == 0.0 {
            return [row[1], row[2]];
        }
        let circle = rows[row[1] as usize];
        let directions = rows[row[1] as usize + 1];
        let d = if row[2] != 0.0 {
            [directions[2], directions[3]]
        } else {
            [directions[0], directions[1]]
        };
        let norm = (d[0] * d[0] + d[1] * d[1]).sqrt();
        [
            circle[0] + circle[2] * d[0] / norm,
            circle[1] + circle[2] * d[1] / norm,
        ]
    };
    let length = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    let cross = |a: [f32; 2], b: [f32; 2]| a[0] * b[1] - a[1] * b[0];
    let mut nearest = f32::MAX;
    let mut winding = 0;
    let mut read = 0;
    for run in 0..header[0] as usize {
        let range = rows[header[2] as usize + run];
        let bounds = rows[boxes + run];
        let outside = [
            (bounds[0] - p[0]).max(p[0] - bounds[2]).max(0.0),
            (bounds[1] - p[1]).max(p[1] - bounds[3]).max(0.0),
        ];
        if outside[0] * outside[0] + outside[1] * outside[1] >= nearest * nearest
            && (p[0] < bounds[0] || p[0] >= bounds[2] || p[1] < bounds[1] || p[1] >= bounds[3])
        {
            if p[0] < bounds[0] {
                if range[2] <= p[1] && p[1] < range[3] {
                    winding += 1;
                } else if range[3] <= p[1] && p[1] < range[2] {
                    winding -= 1;
                }
            }
            continue;
        }
        let first = range[0] as usize;
        for span in first..first + range[1] as usize {
            read += 1;
            let entry = rows[header[3] as usize + span];
            let offset = entry[1] as usize;
            let row = rows[offset];
            let ends = if entry[0] != 0.0 {
                rows[offset + 2]
            } else {
                row
            };
            let (a, b) = (vertex(ends[0]), vertex(ends[1]));
            let rising = a[1] <= p[1] && p[1] < b[1];
            let falling = b[1] <= p[1] && p[1] < a[1];
            let q = [p[0] - a[0], p[1] - a[1]];
            let mut crosses = false;
            if entry[0] == 0.0 {
                let delta = [b[0] - a[0], b[1] - a[1]];
                let along = ((q[0] * delta[0] + q[1] * delta[1])
                    / (delta[0] * delta[0] + delta[1] * delta[1]))
                    .clamp(0.0, 1.0);
                nearest = nearest.min(length(
                    p,
                    [a[0] + along * delta[0], a[1] + along * delta[1]],
                ));
                if rising || falling {
                    let side = cross(delta, q);
                    crosses = if a[1] < b[1] { side > 0.0 } else { side < 0.0 };
                }
            } else {
                let directions = rows[offset + 1];
                let from_centre = [p[0] - row[0], p[1] - row[1]];
                let mut distance = length(p, a).min(length(p, b));
                let after = row[3] * cross([directions[0], directions[1]], from_centre);
                let before = row[3] * cross(from_centre, [directions[2], directions[3]]);
                if after >= 0.0 && before >= 0.0 {
                    distance = distance.min((from_centre[0].hypot(from_centre[1]) - row[2]).abs());
                }
                nearest = nearest.min(distance);
                if rising || falling {
                    let h = (p[1] - row[1]) / row[2];
                    let root = row[2] * ((1.0 - h) * (1.0 + h)).max(0.0).sqrt();
                    crosses = row[0] + ends[2] * root > p[0];
                }
            }
            if crosses {
                winding += if rising { 1 } else { -1 };
            }
        }
    }
    (
        if winding != 0 || nearest == 0.0 {
            -nearest
        } else {
            nearest
        },
        read,
    )
}

fn star(prefix: &str, centre: [f64; 2], points: usize, clockwise: bool) -> BoundaryLoop {
    let corner = |index: usize| {
        let radius = if index.is_multiple_of(2) { 40.0 } else { 25.0 };
        let turn = std::f64::consts::TAU * index as f64 / (2 * points) as f64;
        let turn = if clockwise { -turn } else { turn };
        [
            centre[0] + radius * turn.cos(),
            centre[1] + radius * turn.sin(),
        ]
    };
    BoundaryLoop::new(
        (0..2 * points)
            .map(|index| {
                line(
                    &format!("{prefix}{index}"),
                    corner(index),
                    corner(index + 1),
                )
            })
            .collect(),
    )
    .unwrap()
}

fn ring(prefix: &str, centre: [f64; 2], radius: f64, arcs: usize, clockwise: bool) -> BoundaryLoop {
    let at = |index: usize| {
        let turn = std::f64::consts::TAU * (index as f64 + 0.3) / arcs as f64;
        let turn = if clockwise { -turn } else { turn };
        [
            centre[0] + radius * turn.cos(),
            centre[1] + radius * turn.sin(),
        ]
    };
    BoundaryLoop::new(
        (0..arcs)
            .map(|index| {
                arc(
                    &format!("{prefix}{index}"),
                    at(index),
                    at(index + 1),
                    centre,
                    clockwise,
                )
            })
            .collect(),
    )
    .unwrap()
}

#[test]
fn skipping_runs_changes_no_value_of_the_field() {
    let square_loop = |at: [f64; 2]| square("s", at, 6.0).loops[0].clone();
    for (label, loops) in [
        ("a long loop", vec![star("a", [0.0, 0.0], 40, false)]),
        (
            "a hole in it",
            vec![
                star("a", [0.0, 0.0], 40, false),
                ring("b", [0.0, 0.0], 10.0, 24, true),
            ],
        ),
        (
            "arcs that cross no pole",
            vec![ring("a", [3.0, -2.0], 30.0, 28, false)],
        ),
        (
            "separate shapes",
            vec![
                square_loop([-60.0, -60.0]),
                square_loop([60.0, -60.0]),
                ring("a", [-60.0, 60.0], 20.0, 6, false),
                star("b", [60.0, 60.0], 6, false),
                square_loop([0.0, 0.0]),
            ],
        ),
    ] {
        let region = Arc::new(BoundaryRegion::new(loops, "out".into()).unwrap());
        let program = leaf_program(region);
        let encoded = display_rows(Some(&program), &[]).unwrap();
        let data = encoded.rows[2][1] as usize;
        let total = encoded.rows[data][1] as usize;
        let mut samples = 0;
        let mut fewest = total;
        for x in -45..45 {
            for y in -45..45 {
                // Off every vertex and row of the shapes, then the same again on them.
                for offset in [0.137, 0.0] {
                    let p = [x as f64 * 2.0 + offset, y as f64 * 2.0 + offset];
                    let exact = program.evaluate(p).unwrap();
                    let (walked, read) =
                        shader_walk(&encoded.rows, data, [p[0] as f32, p[1] as f32]);
                    assert!(
                        (f64::from(walked.abs()) - exact.abs()).abs() < 1.0e-3,
                        "{label}: distance at {p:?}: {walked} against {exact}"
                    );
                    if exact.abs() > 1.0e-3 {
                        assert_eq!(walked < 0.0, exact < 0.0, "{label}: side at {p:?}");
                    }
                    samples += 1;
                    fewest = fewest.min(read);
                }
            }
        }
        assert!(samples > 1000);
        assert!(fewest < total, "{label}: no pixel skipped a run");
    }
}

#[test]
fn a_runs_box_holds_all_its_spans_and_its_ends_are_its_heights() {
    let region = Arc::new(
        BoundaryRegion::new(vec![ring("a", [3.0, -2.0], 30.0, 28, false)], "out".into()).unwrap(),
    );
    let encoded = display_rows(Some(&leaf_program(region)), &[]).unwrap();
    let rows = &encoded.rows;
    let data = rows[2][1] as usize;
    let boxes = rows[data + 1][3] as usize;
    let directory = rows[data][2] as usize;
    let runs = rows[data][0] as usize;
    assert!(runs > 1, "a long loop is cut into runs");
    assert!(rows[directory][1] as usize <= DISPLAY_RUN_FOR_TEST);
    let mut covered = 0;
    for run in 0..runs {
        let range = rows[directory + run];
        covered += range[1] as usize;
        let bounds = rows[boxes + run];
        assert!(bounds[0] < bounds[2] && bounds[1] < bounds[3]);
        assert!(
            range[2] >= bounds[1] && range[2] <= bounds[3],
            "start height"
        );
        assert!(range[3] >= bounds[1] && range[3] <= bounds[3], "end height");
        assert!(bounds[0] >= 3.0 - 30.0 - 0.01 && bounds[2] <= 3.0 + 30.0 + 0.01);
    }
    assert_eq!(covered, rows[data][1] as usize);
    // A run's end is the next one's start, so what a run crosses adds up round the loop.
    for run in 0..runs - 1 {
        assert_eq!(rows[directory + run][3], rows[directory + run + 1][2]);
    }
}

#[test]
fn a_solids_rows_have_no_runs() {
    let mut budget = crate::profile::Budget { used: 0 };
    let region = square("edge", [0.0, 0.0], 10.0);
    let plan = BoundaryPlan::new(&region, &mut budget).unwrap();
    let mut rows = vec![];
    plan.emit(&mut rows, 0);
    assert_eq!(rows[1][3], 0.0, "no box base");
    assert_eq!(rows[0][0], 1.0, "one loop");
    assert_eq!(rows[2], [0.0, 4.0, 0.0, 0.0], "no heights in the directory");
}

#[test]
fn pieces_of_one_source_draw_as_one_span() {
    let quarter = std::f64::consts::FRAC_PI_4;
    let (centre, radius) = ([5.0, 10.0], 5.0);
    let middle = [
        centre[0] + radius * quarter.cos(),
        centre[1] + radius * quarter.sin(),
    ];
    let spans = vec![
        // One edge, cut twice where other sources' lines would cross it.
        line("bottom", [0.0, 0.0], [3.0, 0.0]),
        line("bottom", [3.0, 0.0], [7.0, 0.0]),
        line("bottom", [7.0, 0.0], [10.0, 0.0]),
        // In line with it, and another source's.
        line("next", [10.0, 0.0], [12.0, 0.0]),
        line("back", [12.0, 0.0], [10.0, 10.0]),
        // One arc, cut once.
        arc("bow", [10.0, 10.0], middle, centre, false),
        arc("bow", middle, [5.0, 15.0], centre, false),
        // The same source round a corner stays two.
        line("corner", [5.0, 15.0], [0.0, 15.0]),
        line("corner", [0.0, 15.0], [0.0, 0.0]),
    ];
    let pieces = spans.len();
    let region = Arc::new(
        BoundaryRegion::new(vec![BoundaryLoop::new(spans).unwrap()], "out".into()).unwrap(),
    );
    let encoded = display_rows(Some(&leaf_program(region)), &[]).unwrap();
    let count = |id: &str| {
        encoded
            .owners
            .iter()
            .filter(|owner| owner.as_deref() == Some(id))
            .count()
    };
    assert_eq!(count("bottom"), 1);
    assert_eq!(count("next"), 1);
    assert_eq!(count("back"), 1);
    assert_eq!(count("corner"), 2);
    assert!(encoded.owners.len() < pieces);
    let data = encoded.rows[2][1] as usize;
    let arcs = (0..encoded.owners.len())
        .filter(|&span| span_entry(&encoded.rows, data, span)[0] == 1.0)
        .count();
    assert_eq!(arcs, 1, "the arc is whole");
    // The bottom edge's one span runs from its first piece's start to its last piece's end.
    let line_row = encoded.rows[span_entry(&encoded.rows, data, 0)[1] as usize];
    let vertex = |index: f32| {
        let base = encoded.rows[data + 1][1] as usize;
        let row = encoded.rows[base + index as usize];
        [row[1], row[2]]
    };
    assert_eq!(vertex(line_row[0]), [0.0, 0.0]);
    assert_eq!(vertex(line_row[1]), [10.0, 0.0]);
}

#[test]
fn a_smooth_chain_reuses_registers_and_encodes_its_booleans_as_the_field_reads_them() {
    let mut instructions = vec![];
    for i in 0..30 {
        instructions.push(Instruction2 {
            id: format!("leaf{i}"),
            source_ids: vec![],
            op: Op2::Boundary(square(&format!("s{i}:"), [3.0 * i as f64, 0.0], 1.0)),
        });
        if i > 0 {
            let a = if i == 1 { 0 } else { instructions.len() - 2 };
            instructions.push(Instruction2 {
                id: format!("join{i}"),
                source_ids: vec![],
                op: Op2::Combine {
                    kind: Boolean2::SmoothUnion,
                    a,
                    b: instructions.len() - 1,
                    width: 0.5,
                },
            });
        }
    }
    let output = instructions.len() - 1;
    let program = Program2::new(instructions, output).unwrap();
    let encoded = display_rows(Some(&program), &[]).unwrap();
    let rows = &encoded.rows;
    let base = rows[1][0] as usize;
    let count = rows[1][1] as usize;
    assert_eq!(count, 59);
    let mut highest = 0;
    for step in &rows[base..base + count] {
        let code = step[0] as u32;
        highest = highest.max(code >> 8);
        if code & 255 != LEAF_STEP {
            assert_eq!(code & 255, 3, "SmoothUnion on the wire");
            assert_eq!(step[3], 0.5);
        }
    }
    assert!(
        highest < 3,
        "a left-deep chain holds two values at once, got {highest}"
    );
    assert_eq!(rows[1][2] as u32, rows[base + count - 1][0] as u32 >> 8);
    assert_eq!(encoded.owners.len(), 120);
}

#[test]
fn a_program_past_the_rows_a_uniform_block_holds_is_refused() {
    let mut spans = vec![];
    for i in 0..1500 {
        spans.push(line("many", [i as f64, 0.0], [i as f64, 1.0]));
    }
    let error = display_rows(None, &spans).unwrap_err();
    assert!(error.message.contains("rows"), "{}", error.message);
}
