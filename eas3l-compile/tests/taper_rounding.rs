//! Initial Box Taper constructs sloped faces before the Box's authored edges.

use eas3l_compile::compile::RawModifier;
use eas3l_compile::ir::{ChainKind, ObjectId, RawChainDelta, RawPrim};
use eas3l_compile::layout::PrimMirrorEntry;
use eas3l_schema::opcodes::{OP_EVAL_PRIM, OP_POP_POINT, OP_SOLIDIFY, OP_TAPER};
use nalgebra::{Matrix4, Rotation3, Vector3};

fn input(amount: f32, axis: usize, transformed: bool) -> RawChainDelta {
    let turn = Rotation3::from_euler_angles(0.31, -0.46, 0.73).to_homogeneous();
    let world = if transformed {
        Matrix4::new_translation(&Vector3::new(3.2, -2.7, 0.4))
            * turn
            * Matrix4::new_nonuniform_scaling(&Vector3::new(-1.7, 0.8, 1.3))
    } else {
        Matrix4::identity()
    };
    let mut world_matrix = [0.0; 16];
    world_matrix.copy_from_slice(world.as_slice());
    let mut axes = [[0.0; 4]; 3];
    for a in 0..3 {
        let v = world.fixed_view::<3, 1>(0, a).normalize();
        axes[a][..3].copy_from_slice(&[v[0] as f32, v[1] as f32, v[2] as f32]);
    }
    RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: ChainKind::Chain,
        content_hash: 1,
        prims: vec![RawPrim {
            obj: ObjectId(1),
            world_matrix,
            bbox_center: if transformed {
                [0.3, -0.2, 0.5]
            } else {
                [0.0; 3]
            },
            prim_type: eas3l_schema::primitives::PRIM_BOX,
            rounding: 0.2,
            profile: 0.0,
            chamfer_smooth: 0.0,
            shape_param: 0.0,
            bevel: 0.0,
            bevel_profile: 0.0,
            bevel_chamfer_smooth: 0.0,
            half_extents: [1.2, 0.9, 2.0],
            min_scale_unused: 0.0,
            curve_cyclic: false,
            curve_vert_start: 0,
            curve_vert_count: 0,
            taper: 0.0,
            material_color: [0.6, 0.7, 0.8],
            material_blend: 0.0,
            material_mix: 0.0,
            curve_plane_matrix: None,
            grid: Default::default(),
        }],
        modifiers: vec![RawModifier {
            modifier_type: eas3l_schema::modifiers::MOD_TAPER as i32,
            source_idx: 0,
            slot_entry: Some(PrimMirrorEntry {
                origin: [
                    world[(0, 3)] as f32,
                    world[(1, 3)] as f32,
                    world[(2, 3)] as f32,
                    0.0,
                ],
                axis_x: axes[0],
                axis_y: axes[1],
                axis_z: axes[2],
                flags: axis as i32,
                flip_flags: 1,
                blend_radius: amount,
                ..Default::default()
            }),
            ..Default::default()
        }],
        modifier_ranges: vec![(0, 1)],
        scopes: vec![],
        curve_splines: vec![],
        object_names: vec![ObjectId(1)],
        mix: None,
    }
}

#[test]
fn signed_tapers_on_each_axis_construct_box_faces_without_changing_source_settings() {
    for transformed in [false, true] {
        for axis in 0..3 {
            for amount in [-0.7, 0.6, 0.99] {
                let raw = input(amount, axis, transformed);
                let chain = eas3l_compile::build_chain(&raw);
                assert!(!chain.truncated);
                assert_eq!(
                    chain.prims[0],
                    eas3l_compile::transform::resolve_prim(&raw.prims[0])
                );
                assert_eq!(chain.instructions.len(), 4);
                assert_eq!(chain.instructions[1].op_type, OP_TAPER as i32);
                assert_eq!(chain.instructions[1].aux1, 1.0);
                let leaf = chain.instructions[2];
                assert_eq!(leaf.op_type, OP_EVAL_PRIM as i32);
                assert_eq!(leaf.pad0, axis as i32 + 1);
                let slot = chain.mirror_slots[chain.instructions[1].idx as usize];
                let along = [slot.axis_x, slot.axis_y, slot.axis_z][axis];
                let lower = f64::from(slot.origin[3]);
                let upper = f64::from(f32::from_bits(slot._pad5 as u32));
                let world = Matrix4::from_column_slice(&raw.prims[0].world_matrix);
                let inverse = Matrix4::from_column_slice(&chain.prims[0].inv_matrix.map(f64::from));
                let origin = Vector3::new(
                    f64::from(slot.origin[0]),
                    f64::from(slot.origin[1]),
                    f64::from(slot.origin[2]),
                );
                let direction = Vector3::new(
                    f64::from(along[0]),
                    f64::from(along[1]),
                    f64::from(along[2]),
                );
                let he = raw.prims[0].half_extents.map(f64::from);
                for height in [-0.7, 0.1, 0.8] {
                    for side in [-1.0, 1.0] {
                        let mut q = Vector3::zeros();
                        q[axis] = height * he[axis];
                        q[(axis + 1) % 3] = side * he[(axis + 1) % 3];
                        let c = Vector3::from(raw.prims[0].bbox_center);
                        let p = world * (q + c).push(1.0);
                        let relative = p.xyz() - origin;
                        let axial = direction * relative.dot(&direction);
                        let t =
                            ((relative.dot(&direction) - lower) / (upper - lower)).clamp(0.0, 1.0);
                        let tapered =
                            origin + axial + (relative - axial) * (1.0 - f64::from(amount) * t);
                        let at = inverse * tapered.push(1.0);
                        let d = eas3l_sdf::primitives::sd_tapered_box(
                            [at[0], at[1], at[2]],
                            he,
                            0.0,
                            0.0,
                            0.0,
                            axis,
                            [leaf.blend, leaf.profile, leaf.smooth, leaf.aux1].map(f64::from),
                        );
                        assert!(
                            d.abs() < 5e-6,
                            "axis{axis} amount{amount} transformed{transformed}: {d}"
                        );
                    }
                }
                assert!(chain.local_shadow.as_ref().unwrap().built().is_some());
                assert!(eas3l_compile::primitive_patch_topology_kind(&chain).is_none());
            }
        }
    }
}

#[test]
fn zero_taper_is_the_existing_box_and_profiles_retain_all_authored_values() {
    let zero = eas3l_compile::build_chain(&input(0.0, 2, false));
    assert_eq!(zero.instructions[1].aux1, 0.0);
    assert_eq!(zero.instructions[2].pad0, 0);
    for profile in (0..=13).chain(32..=63) {
        let mut raw = input(0.5, 1, false);
        raw.prims[0].profile = profile as f32;
        raw.prims[0].chamfer_smooth = 0.017;
        let chain = eas3l_compile::build_chain(&raw);
        assert_eq!(chain.instructions[2].pad0, 2);
        assert_eq!(chain.prims[0].profile, profile as f32);
        assert_eq!(chain.prims[0].rounding, 0.2);
        assert_eq!(chain.prims[0].chamfer_smooth, 0.017);
    }
}

#[test]
fn preceding_solidify_and_non_box_sources_retain_general_taper_order() {
    let solidify = RawModifier {
        modifier_type: eas3l_schema::modifiers::MOD_SOLIDIFY as i32,
        source_idx: 0,
        blend: 0.1,
        ..Default::default()
    };
    let mut preceding = input(0.6, 2, false);
    preceding.modifiers.insert(0, solidify.clone());
    let general = eas3l_compile::build_chain(&preceding);
    assert_eq!(general.instructions[1].aux1, 0.0);
    assert_eq!(general.instructions[2].pad0, 0);
    assert_eq!(general.instructions[3].op_type, OP_SOLIDIFY as i32);
    let mut subsequent = input(0.6, 2, false);
    subsequent.modifiers.push(solidify);
    let constructed = eas3l_compile::build_chain(&subsequent);
    assert_eq!(constructed.instructions[1].aux1, 1.0);
    assert_eq!(constructed.instructions[3].op_type, OP_POP_POINT as i32);
    assert_eq!(constructed.instructions[4].op_type, OP_SOLIDIFY as i32);
    let mut cylinder = input(0.6, 2, false);
    cylinder.prims[0].prim_type = eas3l_schema::primitives::PRIM_CYLINDER;
    let untouched = eas3l_compile::build_chain(&cylinder);
    assert_eq!(untouched.instructions[1].aux1, 0.0);
    assert_eq!(untouched.instructions[2].pad0, 0);
}

#[test]
fn sheared_or_noncontaining_explicit_windows_keep_the_generic_warp() {
    let mut sheared = input(0.5, 2, false);
    sheared.prims[0].world_matrix[4] = 0.3;
    let chain = eas3l_compile::build_chain(&sheared);
    assert_eq!(chain.instructions[1].aux1, 0.0);
    assert_eq!(chain.instructions[2].pad0, 0);
    let mut explicit = input(0.5, 2, false);
    let slot = explicit.modifiers[0].slot_entry.as_mut().unwrap();
    slot.origin[3] = -0.2;
    slot._pad5 = 0.2f32.to_bits() as i32;
    slot.flip_flags = 2.0f32.to_bits() as i32;
    let chain = eas3l_compile::build_chain(&explicit);
    assert_eq!(chain.instructions[1].aux1, 0.0);
    assert_eq!(chain.instructions[2].pad0, 0);
    assert!(!chain.truncated);
}
