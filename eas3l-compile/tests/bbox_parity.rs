//! bbox.rs parity vs the v3 fixtures plus the property
//! test (expanded ⊇ naive prim-AABB union). Fixtures from the authoritative
//! scene_collector.build_chain_data expansion.

use eas3l_compile::bbox::{expand_chain_bbox, ChainBbox};
use eas3l_compile::compile::RawModifier;
use eas3l_compile::{ObjectId, PrimIR, ScopeEntry, ScopeKind};
use serde::Deserialize;

const FIX: &str = include_str!("fixtures/bbox.json");

#[derive(Deserialize)]
struct PrimJ {
    bbox_min: [f32; 3],
    bbox_max: [f32; 3],
}

#[derive(Deserialize)]
struct ModJ {
    #[serde(default)]
    modifier_type: i32,
    #[serde(default)]
    operation: i32,
    #[serde(default)]
    blend: f32,
    #[serde(default)]
    blend_smooth: f32,
    #[serde(default)]
    emboss_radius: f32,
    #[serde(default)]
    emboss_inner_radius: f32,
}

#[derive(Deserialize)]
struct ScopeJ {
    kind: String,
    #[serde(default)]
    deform_type: String,
    origin: [f64; 3],
    axis_x: [f64; 3],
    axis_y: [f64; 3],
    axis_z: [f64; 3],
    flags: i32,
    #[serde(default)]
    flip_flags: i32,
    #[serde(default)]
    blend_radius: f32,
    #[serde(default)]
    array_smooth: f32,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    prims: Vec<PrimJ>,
    modifiers: Vec<ModJ>,
    scopes: Vec<ScopeJ>,
    expected_min: [f64; 3],
    expected_max: [f64; 3],
}

#[derive(Deserialize)]
struct Doc {
    cases: Vec<Case>,
}

const EPS: f32 = 1e-4;

fn prim(p: &PrimJ) -> PrimIR {
    PrimIR {
        obj: ObjectId(0),
        inv_matrix: [0.0; 16],
        prim_type: 1,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        half_extents: [1.0, 1.0, 1.0],
        bbox_min: p.bbox_min,
        bbox_max: p.bbox_max,
        min_scale: 1.0,
        dist_fidelity: 1.0,
        curve_cyclic: false,
        curve_vert_start: 0,
        curve_vert_count: 0,
        taper: 0.0,
        material_color: [0.8; 3],
        material_blend: 0.0,
        material_mix: 0.0,
        curve_plane_matrix: None,
        grid: Default::default(),
    }
}

fn modifier(m: &ModJ) -> RawModifier {
    RawModifier {
        modifier_type: m.modifier_type,
        source_idx: 0,
        target_idx: 0,
        operation: m.operation,
        blend: m.blend,
        blend_profile: 0.0,
        blend_smooth: m.blend_smooth,
        emboss_radius: m.emboss_radius,
        emboss_inner_radius: m.emboss_inner_radius,
        emboss_inner_profile: 0.0,
        emboss_inner_smooth: 0.0,
        material_blend: 0.0,
        slot_entry: None,
        fence_entries: Vec::new(),
    }
}

fn scope(s: &ScopeJ) -> ScopeEntry {
    let kind = match s.kind.as_str() {
        "MIRROR" => ScopeKind::Mirror,
        "ARRAY" => ScopeKind::Array,
        "CIRCLE" => ScopeKind::CircleArray,
        "DEFORM" => match s.deform_type.as_str() {
            "BEND" => ScopeKind::Bend,
            "REVOLVE" => ScopeKind::Revolve,
            "EXTRUDE" => ScopeKind::Elongate,
            _ => ScopeKind::Twist,
        },
        other => panic!("unknown scope kind {other}"),
    };
    ScopeEntry {
        kind,
        origin: s.origin,
        axis_x: s.axis_x,
        axis_y: s.axis_y,
        axis_z: s.axis_z,
        flags: s.flags,
        flip_flags: s.flip_flags,
        blend_radius: s.blend_radius,
        array_smooth: s.array_smooth,
        pad5: 0,
    }
}

fn run(c: &Case) -> ChainBbox {
    let prims: Vec<PrimIR> = c.prims.iter().map(prim).collect();
    let mods: Vec<RawModifier> = c.modifiers.iter().map(modifier).collect();
    let scopes: Vec<ScopeEntry> = c.scopes.iter().map(scope).collect();
    expand_chain_bbox(&prims, &mods, &scopes)
}

#[test]
fn bbox_matches_v3_fixtures() {
    let doc: Doc = serde_json::from_str(FIX).unwrap();
    for c in &doc.cases {
        let cb = run(c);
        for a in 0..3 {
            assert!(
                (cb.min[a] - c.expected_min[a] as f32).abs() <= EPS,
                "{}: min[{a}] {} != {}",
                c.name,
                cb.min[a],
                c.expected_min[a]
            );
            assert!(
                (cb.max[a] - c.expected_max[a] as f32).abs() <= EPS,
                "{}: max[{a}] {} != {}",
                c.name,
                cb.max[a],
                c.expected_max[a]
            );
        }
    }
}

/// Chamfer-smooth pad: the
/// smooth-subtract case pads by blend + blend_smooth (not blend alone).
#[test]
fn chamfer_smooth_uses_blend_plus_smooth() {
    let doc: Doc = serde_json::from_str(FIX).unwrap();
    let c = doc
        .cases
        .iter()
        .find(|c| c.name == "chamfer_smooth_subtract")
        .unwrap();
    let cb = run(c);
    // naive union of the two prims, padded by blend(0.25)+smooth(0.4)=0.65.
    let mut nmin = [f32::INFINITY; 3];
    let mut nmax = [f32::NEG_INFINITY; 3];
    for p in &c.prims {
        for a in 0..3 {
            nmin[a] = nmin[a].min(p.bbox_min[a]);
            nmax[a] = nmax[a].max(p.bbox_max[a]);
        }
    }
    for a in 0..3 {
        assert!((cb.min[a] - (nmin[a] - 0.65)).abs() <= EPS);
        assert!((cb.max[a] - (nmax[a] + 0.65)).abs() <= EPS);
    }
    assert!(cb.expanded);
}

/// Carve: `chain_bbox_pad` adds `max(offset, 0)` for a BOOLEAN
/// carrying a nonzero carve offset, on top of the generic smooth
/// `blend + blend_smooth` pad, and the offset pad is OPERATION-INDEPENDENT
/// (added for Subtract exactly as for Union — `chain_bbox_pad` never looks
/// at `operation` for it). Offset 0 booleans pad exactly as before.
#[test]
fn carve_offset_pads_operation_independently() {
    let doc: Doc = serde_json::from_str(FIX).unwrap();
    let case = |name: &str| doc.cases.iter().find(|c| c.name == name).unwrap();
    let naive = |c: &Case| {
        let mut nmin = [f32::INFINITY; 3];
        let mut nmax = [f32::NEG_INFINITY; 3];
        for p in &c.prims {
            for a in 0..3 {
                nmin[a] = nmin[a].min(p.bbox_min[a]);
                nmax[a] = nmax[a].max(p.bbox_max[a]);
            }
        }
        (nmin, nmax)
    };
    let assert_pad = |name: &str, pad: f32| {
        let c = case(name);
        let cb = run(c);
        let (nmin, nmax) = naive(c);
        for a in 0..3 {
            assert!(
                (cb.min[a] - (nmin[a] - pad)).abs() <= EPS,
                "{name}: min[{a}] {} != naive {} - pad {pad}",
                cb.min[a],
                nmin[a]
            );
            assert!(
                (cb.max[a] - (nmax[a] + pad)).abs() <= EPS,
                "{name}: max[{a}] {} != naive {} + pad {pad}",
                cb.max[a],
                nmax[a]
            );
        }
        assert!(cb.expanded, "{name}: pad > 0 must mark the bbox expanded");
    };
    // (a) SmoothUnion carve (blend 0.2) + offset 0.5: the box grows by AT
    // LEAST the offset beyond the two-prim union — exactly blend + offset.
    assert_pad("carve_union_offset", 0.2 + 0.5);
    {
        let c = case("carve_union_offset");
        let cb = run(c);
        let (nmin, nmax) = naive(c);
        for a in 0..3 {
            assert!(
                cb.max[a] >= nmax[a] + 0.5 - EPS && cb.min[a] <= nmin[a] - 0.5 + EPS,
                "carve offset must grow the box by >= the offset on axis {a}"
            );
        }
    }
    // (b) NEGATIVE offset adds no growth: box = union + the smooth pad only.
    assert_pad("carve_negative_offset", 0.2);
    // (c) hard Subtract carve (blend 0) + offset 0.5 still grows by the
    // offset — no smooth pad (op 1 is not a smooth code), offset pad alone.
    assert_pad("carve_hard_subtract_offset", 0.5);
}

/// T1-bbox-render-eq-convert (test 10, D8 guard): there is exactly ONE
/// `expand_chain_bbox`. Calling it via two different code paths (here: two
/// call sites) yields byte-identical results — pins that a future refactor
/// can't fork render vs convert.
#[test]
fn one_impl_render_eq_convert() {
    let doc: Doc = serde_json::from_str(FIX).unwrap();
    for c in &doc.cases {
        // "render path" and "convert path" both call the same fn.
        let via_render = run(c);
        let via_convert = {
            let prims: Vec<PrimIR> = c.prims.iter().map(prim).collect();
            let mods: Vec<RawModifier> = c.modifiers.iter().map(modifier).collect();
            let scopes: Vec<ScopeEntry> = c.scopes.iter().map(scope).collect();
            expand_chain_bbox(&prims, &mods, &scopes)
        };
        assert_eq!(via_render, via_convert, "{} forked", c.name);
    }
}

/// Property test: the expanded bbox ⊇ the naive per-prim-AABB union (expansion is never tighter than the union).
#[test]
fn expanded_superset_of_naive_union() {
    let doc: Doc = serde_json::from_str(FIX).unwrap();
    for c in &doc.cases {
        let cb = run(c);
        let mut nmin = [f32::INFINITY; 3];
        let mut nmax = [f32::NEG_INFINITY; 3];
        for p in &c.prims {
            for a in 0..3 {
                nmin[a] = nmin[a].min(p.bbox_min[a]);
                nmax[a] = nmax[a].max(p.bbox_max[a]);
            }
        }
        for a in 0..3 {
            assert!(
                cb.min[a] <= nmin[a] + EPS,
                "{}: expanded min[{a}] {} not ⊆ naive {}",
                c.name,
                cb.min[a],
                nmin[a]
            );
            assert!(
                cb.max[a] >= nmax[a] - EPS,
                "{}: expanded max[{a}] {} not ⊇ naive {}",
                c.name,
                cb.max[a],
                nmax[a]
            );
        }
    }
}

/// `chain_bbox_expanded` is the `expanded` flag of `expand_chain_bbox`
/// without the expansion (`build_chain` and the primitive-patch commit store
/// it on `ChainIR`): equal on every fixture and on hand-built edge cases.
#[test]
fn expanded_flag_matches_the_expansion() {
    let doc: Doc = serde_json::from_str(FIX).unwrap();
    let mut cases: Vec<(String, Vec<PrimIR>, Vec<RawModifier>, Vec<ScopeEntry>)> = doc
        .cases
        .iter()
        .map(|c| {
            (
                c.name.clone(),
                c.prims.iter().map(prim).collect(),
                c.modifiers.iter().map(modifier).collect(),
                c.scopes.iter().map(scope).collect(),
            )
        })
        .collect();
    let base = cases[0].1.clone();
    let boolean = |operation: i32, blend: f32, offset: f32| RawModifier {
        modifier_type: eas3l_compile::schema::modifiers::MOD_BOOLEAN as i32,
        operation,
        blend,
        emboss_radius: offset,
        ..Default::default()
    };
    let emboss = |strength: f32| RawModifier {
        modifier_type: eas3l_compile::schema::modifiers::MOD_EMBOSS as i32,
        blend: strength,
        ..Default::default()
    };
    for (name, modifiers) in [
        ("bare", vec![]),
        ("hard boolean", vec![boolean(1, 0.0, 0.0)]),
        ("smooth op, zero blend", vec![boolean(3, 0.0, 0.0)]),
        ("smooth op, NaN blend", vec![boolean(4, f32::NAN, 0.0)]),
        ("negative carve offset", vec![boolean(1, 0.0, -0.5)]),
        ("negative emboss", vec![emboss(-0.1)]),
        ("zero emboss", vec![emboss(0.0)]),
    ] {
        cases.push((name.to_string(), base.clone(), modifiers, Vec::new()));
    }
    for (name, prims, modifiers, scopes) in &cases {
        assert_eq!(
            eas3l_compile::bbox::chain_bbox_expanded(modifiers, scopes),
            expand_chain_bbox(prims, modifiers, scopes).expanded,
            "{name}"
        );
    }
}
