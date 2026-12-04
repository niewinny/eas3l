//! An authored box-minus-sphere and independent analytic distance oracle.

use eas3l_kernel::{
    model::{ChainKind, ObjectId, RawChainDelta, RawModifier, RawPrim},
    schema::{
        modifiers::MOD_BOOLEAN,
        primitives::{PRIM_BOX, PRIM_SPHERE},
    },
    CompiledCpuChain,
};

fn primitive(id: u32, kind: u32, half_extents: [f32; 3]) -> RawPrim {
    RawPrim {
        obj: ObjectId(id),
        world_matrix: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        bbox_center: [0.0; 3],
        prim_type: kind,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        half_extents,
        min_scale_unused: 0.0,
        curve_cyclic: false,
        curve_vert_start: 0,
        curve_vert_count: 0,
        taper: 0.0,
        material_color: [0.5; 3],
        material_blend: 1.0,
        material_mix: 0.0,
        curve_plane_matrix: None,
        grid: Default::default(),
    }
}

pub fn input() -> RawChainDelta {
    RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: ChainKind::Chain,
        content_hash: 1,
        prims: vec![
            primitive(1, PRIM_BOX, [1.0; 3]),
            primitive(2, PRIM_SPHERE, [0.6; 3]),
        ],
        modifiers: vec![RawModifier {
            modifier_type: MOD_BOOLEAN as i32,
            source_idx: 0,
            target_idx: 1,
            operation: 1,
            ..Default::default()
        }],
        modifier_ranges: Vec::new(),
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        object_names: vec![ObjectId(1), ObjectId(2)],
        mix: None,
    }
}

pub fn assert_distances(compiled: &CompiledCpuChain) {
    let points = [
        [0.0, 0.0, 0.0],
        [0.8, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 0.0, 0.75],
        [1.5, 1.5, 0.0],
        [-1.25, 0.0, 0.0],
        [0.3, 0.4, 0.0],
        [0.9, 0.9, 0.9],
    ];
    let expected = [0.6, -0.2, 1.0, -0.15, 0.5_f64.sqrt(), 0.25, 0.1, -0.1];
    let actual = compiled.evaluator.evaluate_exact(&points);
    assert_eq!(actual.len(), expected.len());
    for ((point, actual), expected) in points.iter().zip(actual).zip(expected) {
        // The authored sphere radius is f32; the query/oracle arithmetic is f64.
        assert!(
            (actual - expected).abs() <= 2e-7,
            "independent box-minus-sphere oracle at {point:?}: {actual} != {expected}",
        );
    }
}
