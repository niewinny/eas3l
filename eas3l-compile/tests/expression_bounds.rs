//! End-to-end gates for the expression-bound consumer aliases.

use eas3l_compile::bounds::BoundQuality;
use eas3l_compile::compile::RawModifier;
use eas3l_compile::{build_scene, ChainKind, ObjectId, RawChainDelta, RawPrim, SceneDelta};

fn sphere(obj: u32, x: f64, sx: f64) -> RawPrim {
    RawPrim {
        obj: ObjectId(obj),
        world_matrix: [
            sx, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, 0.0, 0.0, 1.0,
        ],
        bbox_center: [0.0; 3],
        prim_type: eas3l_schema::primitives::PRIM_SPHERE,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        half_extents: [1.0; 3],
        min_scale_unused: 0.0,
        curve_cyclic: false,
        curve_vert_start: 0,
        curve_vert_count: 0,
        taper: 0.0,
        material_color: [1.0; 3],
        material_blend: 0.0,
        material_mix: 0.0,
        curve_plane_matrix: None,
        grid: Default::default(),
    }
}

fn boolean(target: i32, op: eas3l_schema::booleans::BooleanOp, blend: f32) -> RawModifier {
    RawModifier {
        modifier_type: eas3l_schema::modifiers::MOD_BOOLEAN as i32,
        source_idx: 0,
        target_idx: target,
        operation: op as i32,
        blend,
        blend_profile: 0.0,
        material_blend: 1.0,
        ..Default::default()
    }
}

fn chain(prims: Vec<RawPrim>, modifiers: Vec<RawModifier>) -> eas3l_compile::ChainIR {
    let object_names = prims.iter().map(|p| p.obj).collect();
    let raw = RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: ChainKind::Chain,
        content_hash: 0,
        prims,
        modifiers,
        // build_chain deliberately re-derives this untrusted input.
        modifier_ranges: Vec::new(),
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        object_names,
        mix: None,
    };
    build_scene(&SceneDelta {
        dirty: vec![raw],
        removed: Vec::new(),
        full_resync: true,
    })
    .chains
    .into_iter()
    .next()
    .map(std::sync::Arc::unwrap_or_clone)
    .unwrap()
}

#[test]
fn spread_difference_output_alias_ignores_irrelevant_cutters() {
    let c = chain(
        vec![
            sphere(1, 0.0, 1.0),
            sphere(2, 100.0, 1.0),
            sphere(3, 200.0, 1.0),
        ],
        vec![
            boolean(1, eas3l_schema::booleans::BooleanOp::Subtract, 0.0),
            boolean(2, eas3l_schema::booleans::BooleanOp::Subtract, 0.0),
        ],
    );

    assert_eq!(c.bounds.quality, BoundQuality::ExactRules);
    assert_eq!(c.bbox_min, c.bounds.output.min);
    assert_eq!(c.bbox_max, c.bounds.output.max);
    assert!(c.bbox_min[0] <= -1.01 && c.bbox_max[0] <= 1.011);
    assert!(c.prim_influence_bbox(1).unwrap().min[0] >= 98.9);
    assert!(c.prim_influence_bbox(2).unwrap().min[0] >= 198.9);
}

#[test]
fn spread_union_output_alias_keeps_every_component() {
    let c = chain(
        vec![
            sphere(1, 0.0, 1.0),
            sphere(2, 100.0, 1.0),
            sphere(3, 200.0, 1.0),
        ],
        vec![
            boolean(1, eas3l_schema::booleans::BooleanOp::Union, 0.0),
            boolean(2, eas3l_schema::booleans::BooleanOp::Union, 0.0),
        ],
    );

    assert!(c.bbox_min[0] <= -1.01);
    assert!(c.bbox_max[0] >= 201.01);
}

#[test]
fn anisotropic_smooth_union_alias_contains_the_true_zero_crossing() {
    let c = chain(
        vec![sphere(1, 0.0, 8.0), sphere(2, 0.0, 8.0)],
        vec![boolean(
            1,
            eas3l_schema::booleans::BooleanOp::SmoothUnion,
            1.0,
        )],
    );

    assert_eq!(c.prims[0].dist_fidelity, 0.125);
    // Equal L2 operands lower by 1/4 field unit. Along X the evaluated
    // sphere field changes by only 1/8 per world unit, so the true crossing
    // is x=10; the transform bbox's 0.01 guard makes the stored bound wider.
    assert!(c.bbox_max[0] >= 10.01, "{:?}", c.bounds);
    assert!(c.bbox_min[0] <= -10.01, "{:?}", c.bounds);
}
