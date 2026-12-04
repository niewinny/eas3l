//! Atomic promotion tests for the LOCAL spatial representation.

use eas3l_compile::compile::RawModifier;
use eas3l_compile::frame::{FrameError, FrameMatrix, RootFrame};
use eas3l_compile::ir::MixField;
use eas3l_compile::layout::PrimMirrorEntry;
use eas3l_compile::local::{
    activate_local_geometry, build_local_shadow, LocalActivationError, LocalBuildError,
    LocalChainIR, LocalShadow,
};
use eas3l_compile::{
    build_scene, ChainIR, ChainKind, ObjectId, RawChainDelta, RawPrim, SceneDelta, ScopeEntry,
    ScopeKind,
};

fn source_root() -> [f64; 16] {
    // Nonuniform scale, XY shear and Z reflection must remain in member-local
    // geometry when the proper-rigid presentation root is extracted.
    [
        0.0, 2.0, 0.0, 0.0, // source X
        -3.0, 0.4, 0.0, 0.0, // source Y
        0.0, 0.0, -1.5, 0.0, // reflected source Z
        10.0, 20.0, 30.0, 1.0,
    ]
}

fn child_matrix() -> [f64; 16] {
    [
        1.2, 0.1, 0.0, 0.0, // source X
        -0.2, 0.8, 0.3, 0.0, // source Y
        0.1, -0.4, 1.1, 0.0, // source Z
        13.0, 18.0, 34.0, 1.0,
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

fn external_mix() -> MixField {
    MixField {
        color: [0.8, 0.2, 0.1],
        smoothness: 0.2,
        field_type: eas3l_schema::primitives::PRIM_SPHERE,
        rounding: 0.03,
        min_scale: 0.75,
        shape_param: 0.4,
        half_extents: [1.0, 2.0, 3.0],
        inv_matrix: [
            1.0, 0.0, 0.0, 0.0, // columns
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            -3.0, 2.0, -1.0, 1.0,
        ],
    }
}

fn raw_chain() -> RawChainDelta {
    let prims = vec![
        prim(1, source_root(), eas3l_schema::primitives::PRIM_BOX),
        prim(2, child_matrix(), eas3l_schema::primitives::PRIM_SPHERE),
    ];
    RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: ChainKind::Chain,
        content_hash: 0x1234,
        object_names: prims.iter().map(|prim| prim.obj).collect(),
        prims,
        modifiers: vec![RawModifier {
            modifier_type: eas3l_schema::modifiers::MOD_BOOLEAN as i32,
            source_idx: 0,
            target_idx: 1,
            operation: eas3l_schema::booleans::BOOL_OP_UNION as i32,
            material_blend: 1.0,
            ..Default::default()
        }],
        modifier_ranges: Vec::new(),
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        mix: Some(external_mix()),
    }
}

fn world_slot_and_scope() -> (PrimMirrorEntry, ScopeEntry) {
    let slot = PrimMirrorEntry {
        origin: [11.0, 22.0, 33.0, 0.75],
        axis_x: [1.0, 2.0, 3.0, 0.25],
        axis_y: [-2.0, 4.0, 1.0, 0.5],
        axis_z: [0.5, -1.0, 2.0, 0.125],
        flags: 7,
        flip_flags: 5,
        blend_radius: 1.25,
        _pad5: 99,
    };
    let scope = ScopeEntry {
        kind: ScopeKind::Mirror,
        origin: [11.0, 22.0, 33.0],
        axis_x: [1.0, 2.0, 3.0],
        axis_y: [-2.0, 4.0, 1.0],
        axis_z: [0.5, -1.0, 2.0],
        flags: slot.flags,
        flip_flags: slot.flip_flags,
        blend_radius: slot.blend_radius,
        array_smooth: 0.375,
        pad5: 0,
    };
    (slot, scope)
}

fn activation_fixture() -> ChainIR {
    let raw = raw_chain();
    let mut chain = build_scene(&SceneDelta {
        dirty: vec![raw.clone()],
        removed: Vec::new(),
        full_resync: true,
    })
    .chains
    .into_iter()
    .next()
    .map(std::sync::Arc::unwrap_or_clone)
    .expect("one chain");

    // Supply a non-empty world-space slot/scope pair so activation must swap
    // both tables, not merely validate empty vectors.
    let (slot, scope) = world_slot_and_scope();
    chain.mirror_slots = vec![slot];
    chain.scopes = vec![scope];
    chain.local_shadow = Some(build_local_shadow(
        &raw,
        &chain.prims,
        &chain.mirror_slots,
        &chain.scopes,
        &chain.instructions,
    ));
    assert!(matches!(chain.local_shadow, Some(LocalShadow::Built(_))));
    chain
}

fn local(chain: &ChainIR) -> &LocalChainIR {
    chain
        .local_shadow
        .as_ref()
        .and_then(LocalShadow::built)
        .expect("built local shadow")
}

fn local_mut(chain: &mut ChainIR) -> &mut LocalChainIR {
    match chain.local_shadow.as_mut() {
        Some(LocalShadow::Built(local)) => local,
        _ => panic!("built local shadow"),
    }
}

fn expected_after_activation(before: &ChainIR) -> ChainIR {
    let local = local(before).clone();
    let mut expected = before.clone();
    for (prim, local_prim) in expected.prims.iter_mut().zip(&local.prims) {
        prim.inv_matrix = local_prim.local_to_member;
        prim.bbox_min = local_prim.bbox_min;
        prim.bbox_max = local_prim.bbox_max;
        prim.min_scale = local_prim.world_min_scale;
        prim.dist_fidelity = local_prim.world_dist_fidelity;
    }
    expected.mirror_slots = local.mirror_slots;
    expected.scopes = local.scopes;
    expected.bbox_min = local.bbox_min;
    expected.bbox_max = local.bbox_max;
    expected.bounds = local.bounds;
    expected.mix.as_mut().expect("active Mix field").inv_matrix = local
        .mix
        .expect("local Mix spatial lane")
        .local_to_mix_field;
    expected
}

#[test]
fn activation_promotes_every_spatial_lane_with_scale_shear_reflection_and_mix() {
    let mut chain = activation_fixture();
    // These world-unit lanes are normally byte-identical in the live and
    // local representations. Perturb the active copies to prove activation
    // writes them from the shadow too.
    chain.prims[0].min_scale = 91.0;
    chain.prims[0].dist_fidelity = 0.125;
    let before = chain.clone();
    let expected = expected_after_activation(&before);
    let (expected_root, _) = RootFrame::resolve(&source_root()).expect("valid source root");

    let root = activate_local_geometry(&mut chain).expect("complete local activation");

    assert_eq!(root, expected_root);
    assert_eq!(chain, expected);
    assert_eq!(
        chain.local_shadow, before.local_shadow,
        "activation retains the complete shadow and root",
    );
    assert_ne!(
        chain.prims[0].inv_matrix, before.prims[0].inv_matrix,
        "the scaled/sheared/reflected root member became LOCAL",
    );
    assert_ne!(chain.prims[0].min_scale, before.prims[0].min_scale);
    assert_ne!(chain.prims[0].dist_fidelity, before.prims[0].dist_fidelity,);
    assert_ne!(chain.mirror_slots, before.mirror_slots);
    assert_ne!(chain.scopes, before.scopes);
    assert_ne!(
        chain.mix.as_ref().unwrap().inv_matrix,
        before.mix.as_ref().unwrap().inv_matrix,
    );
    assert_eq!(
        chain.mix.as_ref().unwrap().color,
        before.mix.as_ref().unwrap().color,
        "Mix non-spatial lanes remain live and unchanged",
    );
}

#[test]
fn a_second_activation_is_an_exact_storage_preserving_no_op() {
    let mut chain = activation_fixture();
    let root = activate_local_geometry(&mut chain).expect("first activation");
    let before = chain.clone();
    let pointers = storage_pointers(&chain);

    let second_root = activate_local_geometry(&mut chain).expect("idempotent activation");

    assert_eq!(second_root, root);
    assert_eq!(chain, before);
    assert_eq!(storage_pointers(&chain), pointers);
}

fn storage_pointers(chain: &ChainIR) -> [usize; 10] {
    let local = local(chain);
    [
        chain.prims.as_ptr() as usize,
        chain.mirror_slots.as_ptr() as usize,
        chain.scopes.as_ptr() as usize,
        chain.bounds.per_prim_influence.as_ptr() as usize,
        chain.bounds.per_eval_influence.as_ptr() as usize,
        local as *const LocalChainIR as usize,
        local.prims.as_ptr() as usize,
        local.mirror_slots.as_ptr() as usize,
        local.scopes.as_ptr() as usize,
        local.bounds.per_eval_influence.as_ptr() as usize,
    ]
}

fn assert_atomic_failure(mut chain: ChainIR, expected: LocalActivationError) {
    let before = chain.clone();
    let pointers = chain
        .local_shadow
        .as_ref()
        .and_then(LocalShadow::built)
        .map(|_| storage_pointers(&chain));

    assert_eq!(activate_local_geometry(&mut chain), Err(expected));

    assert_eq!(chain, before, "an activation error changed the chain");
    if let Some(pointers) = pointers {
        assert_eq!(
            storage_pointers(&chain),
            pointers,
            "an activation error replaced owned storage",
        );
    }
}

#[test]
fn every_unavailable_or_misaligned_shadow_failure_is_atomic() {
    let fixture = activation_fixture();

    let mut missing = fixture.clone();
    missing.local_shadow = None;
    assert_atomic_failure(missing, LocalActivationError::MissingShadow);

    let mut unavailable = fixture.clone();
    unavailable.local_shadow = Some(LocalShadow::Unavailable(LocalBuildError::F32OutOfRange));
    assert_atomic_failure(
        unavailable,
        LocalActivationError::ShadowUnavailable(LocalBuildError::F32OutOfRange),
    );

    let mut prim_count = fixture.clone();
    local_mut(&mut prim_count).prims.pop();
    assert_atomic_failure(prim_count, LocalActivationError::PrimitiveCountMismatch);

    let mut object_order = fixture.clone();
    local_mut(&mut object_order).prims.swap(0, 1);
    assert_atomic_failure(object_order, LocalActivationError::PrimitiveObjectMismatch);

    let mut slot_scope_count = fixture.clone();
    local_mut(&mut slot_scope_count).mirror_slots.pop();
    assert_atomic_failure(
        slot_scope_count,
        LocalActivationError::SlotScopeCountMismatch,
    );

    let mut active_slot_scope_count = fixture.clone();
    active_slot_scope_count.scopes.pop();
    assert_atomic_failure(
        active_slot_scope_count,
        LocalActivationError::SlotScopeCountMismatch,
    );

    let mut primitive_bounds = fixture.clone();
    local_mut(&mut primitive_bounds)
        .bounds
        .per_prim_influence
        .pop();
    assert_atomic_failure(
        primitive_bounds,
        LocalActivationError::BoundPrimitiveCountMismatch,
    );

    let mut instruction_bounds = fixture.clone();
    local_mut(&mut instruction_bounds)
        .bounds
        .per_eval_influence
        .pop();
    assert_atomic_failure(
        instruction_bounds,
        LocalActivationError::BoundInstructionCountMismatch,
    );

    let mut presentation_bounds = fixture.clone();
    local_mut(&mut presentation_bounds).presentation_bounds.max[0] += 1.0;
    assert_atomic_failure(
        presentation_bounds,
        LocalActivationError::PresentationBoundsMismatch,
    );

    let mut mix_presence = fixture.clone();
    local_mut(&mut mix_presence).mix = None;
    assert_atomic_failure(mix_presence, LocalActivationError::MixPresenceMismatch);

    let mut active_mix_presence = fixture.clone();
    active_mix_presence.mix = None;
    assert_atomic_failure(
        active_mix_presence,
        LocalActivationError::MixPresenceMismatch,
    );

    let mut invalid_root = fixture;
    local_mut(&mut invalid_root).root.world_inverse[0] = f64::INFINITY;
    assert_atomic_failure(
        invalid_root,
        LocalActivationError::InvalidRoot(FrameError::NonFiniteMatrix(FrameMatrix::WorldInverse)),
    );

    let mut unnarrowable_root = activation_fixture();
    let root = &mut local_mut(&mut unnarrowable_root).root;
    root.world_matrix[12] = 1.0e40;
    root.world_inverse[13] = 1.0e40;
    assert_atomic_failure(
        unnarrowable_root,
        LocalActivationError::InvalidRoot(FrameError::F32OutOfRange(FrameMatrix::WorldMatrix)),
    );
}
