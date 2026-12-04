//! LOCAL shadow IR parity seams. The active ChainIR remains the
//! world-space runtime authority; these tests pin only the inert migration data.

use eas3l_compile::compile::RawModifier;
use eas3l_compile::ir::{MixField, RawPrimPatch};
use eas3l_compile::layout::PrimMirrorEntry;
use eas3l_compile::local::{build_local_shadow, LocalBuildError, LocalChainIR, LocalShadow};
use eas3l_compile::{
    build_scene, commit_prepared_prim_patches, prepare_prim_patches, ChainKind, ObjectId,
    RawChainDelta, RawPrim, SceneDelta, ScopeEntry, ScopeKind, PRIM_PATCH_TRANSFORM,
};
use eas3l_model::SceneEdits;

fn source_root() -> [f64; 16] {
    // Canonical frame: Rz(+90 degrees) + translation. Authored nonuniform
    // scale, shear and reflection remain in the returned root member-local
    // matrix rather than contaminating the proper-rigid RootFrame.
    [
        0.0, 2.0, 0.0, 0.0, // source X
        -3.0, 0.4, 0.0, 0.0, // source Y (scale + shear)
        0.0, 0.0, -1.5, 0.0, // reflected source Z
        10.0, 20.0, 30.0, 1.0,
    ]
}

fn prim(obj: u32, world_matrix: [f64; 16], prim_type: u32) -> RawPrim {
    RawPrim {
        obj: ObjectId(obj),
        world_matrix,
        bbox_center: [0.2, -0.1, 0.3],
        prim_type,
        rounding: 0.05,
        profile: 1.0,
        chamfer_smooth: 0.02,
        shape_param: 0.25,
        bevel: 0.1,
        bevel_profile: 2.0,
        bevel_chamfer_smooth: 0.01,
        half_extents: [1.0, 0.75, 0.5],
        min_scale_unused: 0.0,
        curve_cyclic: false,
        curve_vert_start: 0,
        curve_vert_count: 0,
        taper: 0.0,
        material_color: [0.2, 0.4, 0.8],
        material_blend: 0.75,
        material_mix: 0.0,
        curve_plane_matrix: None,
        grid: Default::default(),
    }
}

fn raw_chain(
    prims: Vec<RawPrim>,
    modifiers: Vec<RawModifier>,
    mix: Option<MixField>,
) -> RawChainDelta {
    RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: if modifiers.is_empty() {
            ChainKind::Standalone
        } else {
            ChainKind::Chain
        },
        content_hash: 0x1234,
        object_names: prims.iter().map(|prim| prim.obj).collect(),
        prims,
        modifiers,
        modifier_ranges: Vec::new(),
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        mix,
    }
}

fn build(raw: RawChainDelta) -> eas3l_compile::ChainIR {
    build_scene(&SceneDelta {
        dirty: vec![raw],
        removed: Vec::new(),
        full_resync: true,
    })
    .chains
    .into_iter()
    .next()
    .map(std::sync::Arc::unwrap_or_clone)
    .expect("one chain")
}

fn built(shadow: &Option<LocalShadow>) -> &LocalChainIR {
    shadow
        .as_ref()
        .and_then(LocalShadow::built)
        .expect("built local shadow")
}

fn matrix_mul(a: [f64; 16], b: [f64; 16]) -> [f64; 16] {
    let a = nalgebra::Matrix4::from_column_slice(&a);
    let b = nalgebra::Matrix4::from_column_slice(&b);
    let product = a * b;
    let mut result = [0.0; 16];
    result.copy_from_slice(product.as_slice());
    result
}

fn matrix_point_f64(matrix: &[f64; 16], point: [f64; 3]) -> [f64; 3] {
    [
        matrix[0] * point[0] + matrix[4] * point[1] + matrix[8] * point[2] + matrix[12],
        matrix[1] * point[0] + matrix[5] * point[1] + matrix[9] * point[2] + matrix[13],
        matrix[2] * point[0] + matrix[6] * point[1] + matrix[10] * point[2] + matrix[14],
    ]
}

fn matrix_point_f32(matrix: &[f32; 16], point: [f64; 3]) -> [f64; 3] {
    [
        f64::from(matrix[0]) * point[0]
            + f64::from(matrix[4]) * point[1]
            + f64::from(matrix[8]) * point[2]
            + f64::from(matrix[12]),
        f64::from(matrix[1]) * point[0]
            + f64::from(matrix[5]) * point[1]
            + f64::from(matrix[9]) * point[2]
            + f64::from(matrix[13]),
        f64::from(matrix[2]) * point[0]
            + f64::from(matrix[6]) * point[1]
            + f64::from(matrix[10]) * point[2]
            + f64::from(matrix[14]),
    ]
}

fn xyz_f64(lane: [f32; 4]) -> [f64; 3] {
    [f64::from(lane[0]), f64::from(lane[1]), f64::from(lane[2])]
}

fn assert_vec_close(actual: [f64; 3], expected: [f64; 3], epsilon: f64) {
    for axis in 0..3 {
        assert!(
            (actual[axis] - expected[axis]).abs() <= epsilon,
            "axis {axis}: actual={} expected={} epsilon={epsilon}",
            actual[axis],
            expected[axis],
        );
    }
}

fn assert_f32_slice_close(actual: &[f32], expected: &[f32], epsilon: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= epsilon,
            "lane {index}: actual={actual} expected={expected} epsilon={epsilon}",
        );
    }
}

#[test]
fn primitive_query_composition_and_common_world_transform_invariance() {
    let child = [
        1.2, 0.1, 0.0, 0.0, // X
        -0.2, 0.8, 0.3, 0.0, // Y
        0.1, -0.4, 1.1, 0.0, // Z
        13.0, 18.0, 34.0, 1.0,
    ];
    let boolean = RawModifier {
        modifier_type: eas3l_schema::modifiers::MOD_BOOLEAN as i32,
        source_idx: 0,
        target_idx: 1,
        operation: eas3l_schema::booleans::BOOL_OP_UNION as i32,
        material_blend: 1.0,
        ..Default::default()
    };
    let mut child_prim = prim(2, child, eas3l_schema::primitives::PRIM_SPHERE);
    // Plane-framed curve members fold this authored member SDF frame
    // into their effective transform. Exercise that composition seam even
    // though the analytic test shape itself is a sphere.
    child_prim.curve_plane_matrix = Some([
        0.0, 1.0, 0.0, 0.0, // Rz(+90 degrees)
        -1.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.25, -0.5, 0.75, 1.0,
    ]);
    let raw = raw_chain(
        vec![
            prim(1, source_root(), eas3l_schema::primitives::PRIM_BOX),
            child_prim,
        ],
        vec![boolean],
        None,
    );
    let chain = build(raw.clone());
    let local = built(&chain.local_shadow);

    let point_local = [1.25, -0.75, 0.4];
    let point_world = matrix_point_f64(&local.root.world_matrix, point_local);
    for (index, live_prim) in chain.prims.iter().enumerate() {
        let from_world = matrix_point_f32(&live_prim.inv_matrix, point_world);
        let from_local = matrix_point_f32(&local.prims[index].local_to_member, point_local);
        assert_vec_close(from_local, from_world, 3.0e-5);
        assert_eq!(local.prims[index].world_min_scale, live_prim.min_scale);
        assert_eq!(
            local.prims[index].world_dist_fidelity,
            live_prim.dist_fidelity
        );
    }

    let world_transform = [
        0.0, 1.0, 0.0, 0.0, // Rz(+90)
        -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -7.0, 5.0, 11.0, 1.0,
    ];
    let mut moved = raw;
    for member in &mut moved.prims {
        member.world_matrix = matrix_mul(world_transform, member.world_matrix);
    }
    let moved_chain = build(moved);
    let moved_local = built(&moved_chain.local_shadow);
    for (before, after) in local.prims.iter().zip(&moved_local.prims) {
        assert_f32_slice_close(&before.local_to_member, &after.local_to_member, 2.0e-5);
        assert_f32_slice_close(&before.bbox_min, &after.bbox_min, 2.0e-5);
        assert_f32_slice_close(&before.bbox_max, &after.bbox_max, 2.0e-5);
    }
}

fn slot(kind: ScopeKind, payload: bool) -> (PrimMirrorEntry, ScopeEntry) {
    let flip_flags = if payload { 64 } else { 5 };
    let entry = PrimMirrorEntry {
        origin: [11.0, 22.0, 33.0, 0.75],
        axis_x: [1.0, 2.0, 3.0, 0.25],
        axis_y: [-2.0, 4.0, 1.0, 0.5],
        axis_z: [0.5, -1.0, 2.0, 0.125],
        flags: 7,
        flip_flags,
        blend_radius: 1.25,
        _pad5: 99,
    };
    let scope = ScopeEntry {
        kind,
        origin: xyz_f64(entry.origin),
        axis_x: xyz_f64(entry.axis_x),
        axis_y: xyz_f64(entry.axis_y),
        axis_z: xyz_f64(entry.axis_z),
        flags: entry.flags,
        flip_flags: entry.flip_flags,
        blend_radius: entry.blend_radius,
        array_smooth: 0.375,
        pad5: 0,
    };
    (entry, scope)
}

#[test]
fn every_scope_overload_uses_point_or_vector_semantics_without_touching_scalars() {
    let kinds = [
        ScopeKind::Mirror,
        ScopeKind::Array,
        ScopeKind::CircleArray,
        ScopeKind::Twist,
        ScopeKind::Bend,
        ScopeKind::Bisect,
        ScopeKind::Revolve,
        ScopeKind::Elongate,
        ScopeKind::PathSweep,
        ScopeKind::PathSweepHome,
        ScopeKind::Lattice,
    ];
    let mut slots = Vec::new();
    let mut scopes = Vec::new();
    for kind in kinds {
        let (entry, scope) = slot(kind, false);
        slots.push(entry);
        scopes.push(scope);
    }
    // Lattice control payload: every xyz lane is a displacement vector,
    // including origin.xyz. Bit 6 distinguishes it from the cage head.
    let (payload, payload_scope) = slot(ScopeKind::Lattice, true);
    slots.push(payload);
    scopes.push(payload_scope);

    let raw = raw_chain(
        vec![prim(1, source_root(), eas3l_schema::primitives::PRIM_BOX)],
        Vec::new(),
        None,
    );
    let live_prims = raw
        .prims
        .iter()
        .map(eas3l_compile::transform::resolve_prim)
        .collect::<Vec<_>>();
    let shadow = build_local_shadow(&raw, &live_prims, &slots, &scopes, &[]);
    let local = shadow
        .built()
        .expect("scaled/reflected source root is supported");

    for (index, ((before_slot, before_scope), after_slot)) in slots
        .iter()
        .zip(&scopes)
        .zip(&local.mirror_slots)
        .enumerate()
    {
        let payload =
            before_scope.kind == ScopeKind::Lattice && (before_scope.flip_flags & 64) != 0;
        let origin = xyz_f64(before_slot.origin);
        let expected_origin = if payload {
            local.root.world_vector_to_local(origin).unwrap()
        } else {
            local.root.world_point_to_local(origin).unwrap()
        };
        assert_vec_close(xyz_f64(after_slot.origin), expected_origin, 2.0e-6);
        for (before, after) in [before_slot.axis_x, before_slot.axis_y, before_slot.axis_z]
            .iter()
            .zip([after_slot.axis_x, after_slot.axis_y, after_slot.axis_z])
        {
            let expected = local.root.world_vector_to_local(xyz_f64(*before)).unwrap();
            assert_vec_close(xyz_f64(after), expected, 2.0e-6);
            assert_eq!(after[3], before[3], "slot {index} changed a spare w lane");
        }
        assert_eq!(after_slot.origin[3], before_slot.origin[3]);
        assert_eq!(after_slot.flags, before_slot.flags);
        assert_eq!(after_slot.flip_flags, before_slot.flip_flags);
        assert_eq!(after_slot.blend_radius, before_slot.blend_radius);
        assert_eq!(after_slot._pad5, before_slot._pad5);

        let after_scope = &local.scopes[index];
        assert_vec_close(after_scope.origin, expected_origin, 1.0e-12);
        assert_eq!(after_scope.kind, before_scope.kind);
        assert_eq!(after_scope.flags, before_scope.flags);
        assert_eq!(after_scope.flip_flags, before_scope.flip_flags);
        assert_eq!(after_scope.blend_radius, before_scope.blend_radius);
        assert_eq!(after_scope.array_smooth, before_scope.array_smooth);
    }
}

#[test]
fn external_mix_matrix_composes_from_local_through_world() {
    let mix = MixField {
        color: [0.8, 0.2, 0.1],
        smoothness: 0.2,
        field_type: eas3l_schema::primitives::PRIM_SPHERE,
        rounding: 0.0,
        min_scale: 1.0,
        shape_param: 0.0,
        half_extents: [1.0; 3],
        inv_matrix: [
            1.0, 0.0, 0.0, 0.0, // columns
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -3.0, 2.0, -1.0, 1.0,
        ],
    };
    let chain = build(raw_chain(
        vec![prim(1, source_root(), eas3l_schema::primitives::PRIM_BOX)],
        Vec::new(),
        Some(mix.clone()),
    ));
    let local = built(&chain.local_shadow);
    let local_mix = local.mix.as_ref().expect("localized mix");
    let point_local = [0.7, -1.2, 2.5];
    let point_world = matrix_point_f64(&local.root.world_matrix, point_local);
    assert_vec_close(
        matrix_point_f32(&local_mix.local_to_mix_field, point_local),
        matrix_point_f32(&mix.inv_matrix, point_world),
        3.0e-5,
    );
}

#[test]
fn unavailable_shadow_never_rejects_the_live_chain() {
    let raw = raw_chain(
        vec![prim(9, source_root(), eas3l_schema::primitives::PRIM_BOX)],
        Vec::new(),
        None,
    );
    let chain = build(raw);
    assert!(matches!(
        chain.local_shadow,
        Some(LocalShadow::Unavailable(LocalBuildError::MissingMainObject))
    ));
    assert_eq!(chain.prims.len(), 1, "live chain still built");
}

#[test]
fn primitive_patch_invalidates_only_the_inert_shadow() {
    let modifier = RawModifier {
        modifier_type: eas3l_schema::modifiers::MOD_BOOLEAN as i32,
        source_idx: 0,
        target_idx: 1,
        operation: eas3l_schema::booleans::BOOL_OP_SUBTRACT as i32,
        blend: 0.0,
        material_blend: 1.0,
        ..Default::default()
    };
    let raw = raw_chain(
        vec![
            prim(1, source_root(), eas3l_schema::primitives::PRIM_BOX),
            prim(
                2,
                [
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 11.0, 20.0, 30.0,
                    1.0,
                ],
                eas3l_schema::primitives::PRIM_SPHERE,
            ),
        ],
        vec![modifier],
        None,
    );
    let mut resident = build_scene(&SceneDelta {
        dirty: vec![raw.clone()],
        removed: Vec::new(),
        full_resync: true,
    });
    assert!(resident.chain(ObjectId(1)).unwrap().local_shadow.is_some());

    let mut moved = raw.prims[1].clone();
    moved.world_matrix[12] += 0.5;
    let envelope = SceneEdits {
        delta: SceneDelta::default(),
        prim_patches: vec![RawPrimPatch {
            base: ObjectId(1),
            prim_index: 1,
            expected_obj: ObjectId(2),
            expected_prim_count: 2,
            flags: PRIM_PATCH_TRANSFORM,
            expected_geometry_generation: 0,
            prim: moved,
        }],
        world_transform_patches: Vec::new(),
    };
    let prepared = prepare_prim_patches(&resident, &envelope).expect("valid cutter patch");
    commit_prepared_prim_patches(&mut resident, prepared);
    assert!(resident.chain(ObjectId(1)).unwrap().local_shadow.is_none());
}

#[test]
fn blender_parent_chain_bottom_row_drift_still_builds_the_shadow() {
    // Parented Blender members arrive with `matrix_world[3][3] = 0.99999976`
    // (f32 cofactor-inverse drift through `matrix_parent_inverse`). Blender
    // ignores that row, and it must not leave the chain without a LOCAL
    // shadow: the renderer refuses to publish a chain that has none.
    let child = [
        1.2, 0.1, 0.0, 0.0, // X
        -0.2, 0.8, 0.3, 0.0, // Y
        0.1, -0.4, 1.1, 0.0, // Z
        13.0, 18.0, 34.0, 1.0,
    ];
    let boolean = RawModifier {
        modifier_type: eas3l_schema::modifiers::MOD_BOOLEAN as i32,
        source_idx: 0,
        target_idx: 1,
        operation: eas3l_schema::booleans::BOOL_OP_UNION as i32,
        material_blend: 1.0,
        ..Default::default()
    };
    let clean = build(raw_chain(
        vec![
            prim(1, source_root(), eas3l_schema::primitives::PRIM_BOX),
            prim(2, child, eas3l_schema::primitives::PRIM_SPHERE),
        ],
        vec![boolean.clone()],
        None,
    ));
    let expected = built(&clean.local_shadow);

    let mut drifted_root = source_root();
    drifted_root[3] = -0.0;
    drifted_root[11] = -0.0;
    drifted_root[15] = f64::from(1.0_f32 - 2.0 * f32::EPSILON);
    let mut drifted_child = child;
    drifted_child[7] = -0.0;
    drifted_child[15] = f64::from(1.0_f32 - f32::EPSILON);
    let drifted = build(raw_chain(
        vec![
            prim(1, drifted_root, eas3l_schema::primitives::PRIM_BOX),
            prim(2, drifted_child, eas3l_schema::primitives::PRIM_SPHERE),
        ],
        vec![boolean],
        None,
    ));
    let actual = built(&drifted.local_shadow);

    assert_eq!(actual.root, expected.root);
    assert_eq!(actual.prims.len(), expected.prims.len());
    for (actual, expected) in actual.prims.iter().zip(&expected.prims) {
        assert_f32_slice_close(&actual.local_to_member, &expected.local_to_member, 1.0e-5);
        assert_f32_slice_close(&actual.bbox_min, &expected.bbox_min, 1.0e-5);
        assert_f32_slice_close(&actual.bbox_max, &expected.bbox_max, 1.0e-5);
    }
    assert_f32_slice_close(&actual.bbox_min, &expected.bbox_min, 1.0e-5);
    assert_f32_slice_close(&actual.bbox_max, &expected.bbox_max, 1.0e-5);
}
