use super::*;
use crate::compile;
use crate::ir::{ChainKind, ObjectId, RawChainDelta, RawPrim};
use crate::layout::PrimMirrorEntry;

/// The expanded-lattice chain bbox MUST carry the displacement bound on
/// every consumer path: `bbox_min`/`bbox_max` (the brick grid derives
/// from these) and `output_bbox()` (tiles/hierarchy/partials). The live
/// clip: a +X cage expansion rendered without its tip once bricks
/// settled — the tip lived outside whichever box forgot the inflation.
#[test]
fn lattice_chain_bbox_carries_the_displacement_bound() {
    let d = 1.2f32;
    let mut lanes: Vec<[f32; 3]> = Vec::new();
    for _k in 0..3 {
        for _j in 0..3 {
            for i in 0..3 {
                lanes.push(if i == 2 { [d, 0.0, 0.0] } else { [0.0; 3] });
            }
        }
    }
    while !lanes.len().is_multiple_of(4) {
        lanes.push([0.0; 3]);
    }
    let payload: Vec<PrimMirrorEntry> = lanes
        .chunks(4)
        .map(|c4| PrimMirrorEntry {
            origin: [c4[0][0], c4[0][1], c4[0][2], 0.0],
            axis_x: [c4[1][0], c4[1][1], c4[1][2], 0.0],
            axis_y: [c4[2][0], c4[2][1], c4[2][2], 0.0],
            axis_z: [c4[3][0], c4[3][1], c4[3][2], 0.0],
            flags: 0,
            flip_flags: 64,
            blend_radius: 0.0,
            _pad5: 0,
        })
        .collect();
    let raw = RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: ChainKind::Chain,
        content_hash: 1,
        object_names: vec![ObjectId(1)],
        prims: vec![RawPrim {
            obj: ObjectId(1),
            world_matrix: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            bbox_center: [0.0; 3],
            prim_type: eas3l_schema::primitives::PRIM_BOX,
            rounding: 0.0,
            profile: 0.0,
            chamfer_smooth: 0.0,
            shape_param: 0.0,
            bevel: 0.0,
            bevel_profile: 0.0,
            bevel_chamfer_smooth: 0.0,
            half_extents: [0.8, 0.8, 0.8],
            min_scale_unused: 0.0,
            curve_cyclic: false,
            curve_vert_start: 0,
            curve_vert_count: 0,
            taper: 0.0,
            material_color: [0.8; 3],
            material_blend: 0.0,
            material_mix: 0.0,
            curve_plane_matrix: None,
            grid: Default::default(),
        }],
        modifiers: vec![compile::RawModifier {
            modifier_type: eas3l_schema::modifiers::MOD_LATTICE as i32,
            source_idx: 0,
            target_idx: -1,
            slot_entry: Some(PrimMirrorEntry {
                origin: [0.0, 0.0, 0.0, d],
                axis_x: [1.0 / 1.6, 0.0, 0.0, 0.0],
                axis_y: [0.0, 1.0 / 1.6, 0.0, 0.0],
                axis_z: [0.0, 0.0, 1.0 / 1.6, 0.0],
                flags: 3 | (3 << 8) | (3 << 16),
                flip_flags: 2 | (2 << 2) | (2 << 4),
                blend_radius: 2.0 * d,
                _pad5: 0,
            }),
            fence_entries: payload,
            ..Default::default()
        }],
        modifier_ranges: vec![(0, 1)],
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        mix: None,
    };
    let chain = build_chain(&raw);
    let ob = chain.output_bbox();
    assert!(
        chain.bbox_max[0] >= 0.8 + d - 1e-3,
        "chain.bbox_max misses the lattice displacement bound: {:?}",
        chain.bbox_max
    );
    assert!(
        ob.max[0] >= 0.8 + d - 1e-3,
        "output_bbox misses the lattice displacement bound: {:?}",
        ob.max
    );
    // The CULL path: per-prim influence boxes (the GPU binner /
    // classify consume these). A prim under a lattice scope must
    // carry the displacement bound or the binner culls the displaced
    // surface's bricks — the live "expanded parts clip" bug.
    for i in 0..chain.prims.len() {
        let v = chain
            .prim_influence_bbox(i)
            .expect("a lattice chain's prims have proven influence boxes");
        assert!(
            v.max[0] >= 0.8 + d - 1e-3,
            "prim {i}'s influence box misses the lattice displacement bound: {v:?}",
        );
    }
}
