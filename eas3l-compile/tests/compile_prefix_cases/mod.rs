//! Inputs and word extraction shared with the private baseline capturer.
//! Expected outputs are recorded from the untouched b01a8e8e compiler.
use eas3l_compile::compile::RawModifier;
use eas3l_compile::ir::ScopeEntry;
use eas3l_compile::layout::{InstructionEntry, PrimMirrorEntry};
use eas3l_schema::{booleans::*, modifiers::*};
use serde_json::{json, Value};

pub struct Case {
    pub name: String,
    pub primitives: i32,
    pub modifiers: Vec<RawModifier>,
}

pub fn boolean(source: i32, target: i32, operation: u32) -> RawModifier {
    RawModifier {
        modifier_type: MOD_BOOLEAN as i32,
        source_idx: source,
        target_idx: target,
        operation: operation as i32,
        material_blend: 0.375,
        ..Default::default()
    }
}

pub fn solidify(source: i32) -> RawModifier {
    RawModifier {
        modifier_type: MOD_SOLIDIFY as i32,
        source_idx: source,
        blend: 0.125,
        ..Default::default()
    }
}

pub fn slot(seed: f32) -> PrimMirrorEntry {
    PrimMirrorEntry {
        origin: [seed, -seed, 0.25, -0.0],
        axis_x: [1.0, 0.0, 0.0, 0.125],
        axis_y: [0.0, 1.0, 0.0, -0.25],
        axis_z: [0.0, 0.0, 1.0, 0.5],
        flags: 1,
        flip_flags: 0,
        blend_radius: 0.0625,
        _pad5: 0x3f000000,
    }
}

pub fn scope(source: i32, kind: u32) -> RawModifier {
    RawModifier {
        modifier_type: kind as i32,
        source_idx: source,
        target_idx: -1,
        slot_entry: Some(slot(source as f32 + 0.125)),
        blend: 0.03125,
        ..Default::default()
    }
}

fn case(name: &str, primitives: i32, modifiers: Vec<RawModifier>) -> Case {
    Case {
        name: name.into(),
        primitives,
        modifiers,
    }
}

pub fn cases() -> Vec<Case> {
    let mut out = vec![
        case("empty", 0, vec![]),
        case("leaf", 1, vec![]),
        case(
            "leaf-subtract-bracket",
            2,
            vec![boolean(0, 1, BOOL_OP_SUBTRACT)],
        ),
        case(
            "heavy-target-first",
            4,
            vec![
                boolean(0, 1, BOOL_OP_SUBTRACT),
                boolean(1, 2, BOOL_OP_UNION),
                boolean(1, 3, BOOL_OP_INTERSECT),
            ],
        ),
        case(
            "interleaved-point-scopes",
            3,
            vec![
                solidify(0),
                scope(0, MOD_MIRROR),
                boolean(0, 1, BOOL_OP_SMOOTH_UNION),
                scope(0, MOD_TWIST),
                boolean(0, 2, BOOL_OP_SUBTRACT),
                solidify(1),
            ],
        ),
        case("self-cycle", 1, vec![boolean(0, 0, BOOL_OP_UNION)]),
        case(
            "two-object-cycle",
            2,
            vec![
                boolean(0, 1, BOOL_OP_SUBTRACT),
                boolean(1, 0, BOOL_OP_UNION),
            ],
        ),
        case(
            "degenerate-folds-and-inert-lattice",
            1,
            vec![
                boolean(0, -1, BOOL_OP_UNION),
                boolean(0, 99, BOOL_OP_SUBTRACT),
                RawModifier {
                    modifier_type: MOD_BISECT as i32,
                    ..Default::default()
                },
                RawModifier {
                    modifier_type: MOD_LATTICE as i32,
                    ..Default::default()
                },
                solidify(0),
            ],
        ),
        case(
            "unchanged-linear-array-scope",
            2,
            vec![scope(0, MOD_ARRAY), boolean(0, 1, BOOL_OP_UNION)],
        ),
        case(
            "deform-and-infill-slot-order",
            1,
            vec![
                scope(0, MOD_TAPER),
                scope(0, MOD_BEND),
                solidify(0),
                scope(0, MOD_REVOLVE),
                scope(0, MOD_EXTRUDE),
                scope(0, MOD_INFILL),
            ],
        ),
    ];
    let mut carve = boolean(0, 1, BOOL_OP_SMOOTH_SUBTRACT);
    carve.material_blend = -1.0;
    carve.blend = 0.25;
    carve.emboss_radius = 0.0625;
    out.push(case(
        "carve-hull-and-normal-reuse",
        5,
        vec![
            carve.clone(),
            boolean(0, 1, BOOL_OP_UNION),
            scope(1, MOD_MIRROR),
            solidify(1),
            boolean(1, 2, BOOL_OP_SUBTRACT),
            boolean(1, 3, BOOL_OP_INTERSECT),
            boolean(3, 4, BOOL_OP_UNION),
        ],
    ));
    carve.target_idx = 1;
    out.push(case(
        "cross-hull-cycle",
        2,
        vec![carve, boolean(1, 0, BOOL_OP_UNION), solidify(1)],
    ));
    let mut path = scope(0, MOD_SWEEP);
    path.slot_entry.as_mut().unwrap().flip_flags = 4;
    path.fence_entries = (0..3)
        .map(|i| {
            let mut entry = slot(i as f32);
            entry.flip_flags = 4;
            entry.origin[3] = if i == 2 { 0.125 } else { 0.0 };
            entry
        })
        .collect();
    out.push(case(
        "path-sweep-cap-and-later-fold",
        2,
        vec![path, solidify(0), boolean(0, 1, BOOL_OP_UNION)],
    ));
    let mut loft = scope(0, MOD_SWEEP);
    loft.target_idx = 1;
    loft.fence_entries = vec![slot(2.0)];
    out.push(case(
        "loft-owner-cycle-fallback",
        3,
        vec![loft.clone(), boolean(1, 2, BOOL_OP_SUBTRACT)],
    ));
    loft.operation = 3; // Dedicated Profile A = primitive 2, not its owner.
    out.push(case(
        "dedicated-loft-with-target-tree",
        4,
        vec![loft, solidify(0), boolean(1, 3, BOOL_OP_UNION), solidify(2)],
    ));
    let mut lattice = scope(0, MOD_LATTICE);
    lattice.slot_entry.as_mut().unwrap().flags = 1 | (1 << 8) | (1 << 16);
    lattice.fence_entries = vec![slot(0.5)];
    out.push(case(
        "valid-lattice-and-fence-slots",
        2,
        vec![
            lattice,
            RawModifier {
                modifier_type: MOD_BISECT as i32,
                source_idx: 0,
                fence_entries: vec![slot(1.0), slot(2.0)],
                ..Default::default()
            },
            boolean(0, 1, BOOL_OP_UNION),
        ],
    ));
    let mut emboss = RawModifier {
        modifier_type: MOD_EMBOSS as i32,
        source_idx: 0,
        target_idx: 1,
        blend: -0.25,
        blend_profile: 3.0,
        blend_smooth: 0.0625,
        emboss_radius: 0.125,
        emboss_inner_radius: 0.03125,
        emboss_inner_profile: 1.0,
        emboss_inner_smooth: 0.015625,
        material_blend: -2.0,
        ..Default::default()
    };
    out.push(case(
        "emboss-target-first",
        3,
        vec![emboss.clone(), boolean(1, 2, BOOL_OP_UNION)],
    ));
    emboss.blend = 0.0;
    out.push(case("colour-only-emboss", 2, vec![emboss]));
    // A deterministic set of shared cyclic/non-cyclic graphs supplements the
    // hand-authored cases without using the production planner as an oracle.
    for seed in 0..24 {
        let mut modifiers = vec![];
        for source in 0..7 {
            if (source + seed) % 3 == 0 {
                modifiers.push(solidify(source));
            }
            for edge in 0..2 {
                let target = (source * 3 + seed + edge + 1) % 8;
                let mut m = boolean(
                    source,
                    target,
                    [BOOL_OP_UNION, BOOL_OP_SUBTRACT, BOOL_OP_INTERSECT]
                        [(seed + edge) as usize % 3],
                );
                if (source + seed) % 5 == 0 {
                    m.material_blend = -1.0;
                }
                modifiers.push(m);
            }
        }
        out.push(case(&format!("graph-{seed:02}"), 8, modifiers));
    }
    let cap = eas3l_schema::limits::MAX_INSTRUCTIONS;
    out.push(case("exact-unary-cap", 1, vec![solidify(0); cap - 1]));
    out.push(case("refused-unary-tail", 1, vec![solidify(0); cap]));
    let mut exact_noops = vec![solidify(0); cap - 1];
    exact_noops.extend([
        boolean(0, -1, BOOL_OP_UNION),
        boolean(0, 8, BOOL_OP_SUBTRACT),
    ]);
    out.push(case("exact-cap-inert-tail", 1, exact_noops));
    out
}

pub fn snapshot(
    instructions: &[InstructionEntry],
    mirrors: &[PrimMirrorEntry],
    scopes: &[ScopeEntry],
    modifiers: &[RawModifier],
    summary: (bool, bool, u32, u32),
) -> Value {
    let (has_taper, truncated, reg_peak, pt_peak) = summary;
    let words = instructions.iter().map(|i| {
        [
            i.op_type as u32,
            i.idx as u32,
            i.blend.to_bits(),
            i.profile.to_bits(),
            i.smooth.to_bits(),
            i.pad0 as u32,
            i.aux1.to_bits(),
            i.aux2.to_bits(),
            i.dst as u32,
            i.src_a as u32,
            i.src_b as u32,
            i._pad1 as u32,
        ]
    });
    // Lossless run-length storage keeps exact-cap unary fixtures compact.
    let mut tape: Vec<(usize, [u32; 12])> = vec![];
    for word in words {
        if let Some(run) = tape.last_mut().filter(|run| run.1 == word) {
            run.0 += 1;
        } else {
            tape.push((1, word));
        }
    }
    let mirrors: Vec<Vec<u32>> = mirrors
        .iter()
        .map(|m| {
            let mut words: Vec<_> = m
                .origin
                .into_iter()
                .chain(m.axis_x)
                .chain(m.axis_y)
                .chain(m.axis_z)
                .map(f32::to_bits)
                .collect();
            words.extend([
                m.flags as u32,
                m.flip_flags as u32,
                m.blend_radius.to_bits(),
                m._pad5 as u32,
            ]);
            words
        })
        .collect();
    let scopes: Vec<_> = scopes
        .iter()
        .map(|s| {
            json!({
                "kind":format!("{:?}",s.kind),
                "frame":s.origin.into_iter().chain(s.axis_x).chain(s.axis_y).chain(s.axis_z)
                    .map(f64::to_bits).collect::<Vec<_>>(),
                "scalars":[s.flags as u32,s.flip_flags as u32,s.blend_radius.to_bits(),
                    s.array_smooth.to_bits(),s.pad5 as u32],
            })
        })
        .collect();
    json!({"instructions":tape,"mirrors":mirrors,"scopes":scopes,
        "targets":modifiers.iter().map(|m|m.target_idx).collect::<Vec<_>>(),
        "has_taper":has_taper,"truncated":truncated,"reg_peak":reg_peak,"pt_peak":pt_peak})
}
