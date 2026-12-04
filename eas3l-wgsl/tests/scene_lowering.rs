//! Independent record-word and stream oracles for the GPU encoding boundary.
use eas3l_compile::compile::RawModifier;
use eas3l_compile::ir::{ChainIR, PrimIR};
use eas3l_model::bounds::{Aabb32, ChainBounds};
use eas3l_model::ir::{ChainKind, MeshGridRef, MixField, ObjectId};
use eas3l_model::layout::{CurveSample, ScopeSlot};
use eas3l_wgsl::{abi, encode};
use std::collections::HashMap;

// Thread-local counting isolates the six final stream allocations from the
// test runner and other tests. The allocator is test-binary-only.
struct CountAllocations;
thread_local! {
    static TRACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ALLOCATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
fn count_allocation() {
    if TRACK.try_with(std::cell::Cell::get).unwrap_or(false) {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
    }
}
unsafe impl std::alloc::GlobalAlloc for CountAllocations {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        count_allocation();
        unsafe { std::alloc::GlobalAlloc::alloc(&std::alloc::System, layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        count_allocation();
        unsafe { std::alloc::GlobalAlloc::alloc_zeroed(&std::alloc::System, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, size: usize) -> *mut u8 {
        count_allocation();
        unsafe { std::alloc::GlobalAlloc::realloc(&std::alloc::System, ptr, layout, size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::GlobalAlloc::dealloc(&std::alloc::System, ptr, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: CountAllocations = CountAllocations;

#[test]
fn full_lowering_allocates_only_the_six_final_nonempty_streams() {
    let chain = chain();
    let slots = HashMap::new();
    ALLOCATIONS.with(|count| count.set(0));
    TRACK.with(|track| track.set(true));
    let full = encode::chain_flat_bytes(&chain, &slots);
    TRACK.with(|track| track.set(false));
    assert_eq!(ALLOCATIONS.with(std::cell::Cell::get), 6);
    assert!(!full.prim_matrices.is_empty());
    assert!(!full.prim_params.is_empty());
    assert!(!full.modifiers.is_empty());
    assert!(!full.instructions.is_empty());
    assert!(!full.mirrors.is_empty());
    assert!(!full.curve_verts.is_empty());
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn floats(values: &[f32]) -> Vec<u8> {
    words(
        &values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
    )
}

fn prim() -> PrimIR {
    PrimIR {
        obj: ObjectId(17),
        inv_matrix: std::array::from_fn(|i| i as f32 * 0.25 - 1.0),
        prim_type: eas3l_schema::primitives::PRIM_TEXT,
        rounding: 0.125,
        profile: 2.0,
        chamfer_smooth: 0.25,
        shape_param: 7.0,
        bevel: 0.5,
        bevel_profile: 3.0,
        bevel_chamfer_smooth: 0.75,
        half_extents: [1.0, 2.0, 3.0],
        bbox_min: [-1.0, -2.0, -3.0],
        bbox_max: [1.0, 2.0, 3.0],
        min_scale: 0.875,
        dist_fidelity: 0.875,
        curve_cyclic: true,
        curve_vert_start: 19,
        curve_vert_count: 23,
        taper: 0.625,
        material_color: [0.2, 0.4, 0.8],
        material_blend: 0.75,
        material_mix: 0.0,
        curve_plane_matrix: None,
        grid: MeshGridRef::default(),
    }
}

fn slot() -> ScopeSlot {
    ScopeSlot {
        origin: [0.0, -0.0, 2.0, f32::from_bits(0x7fc0_1234)],
        axis_x: [3.0, 4.0, 5.0, 6.0],
        axis_y: [7.0, 8.0, 9.0, 10.0],
        axis_z: [11.0, 12.0, 13.0, 14.0],
        flags: -17,
        flip_flags: 0x4102,
        blend_radius: 0.5,
        _pad5: f32::NEG_INFINITY.to_bits() as i32,
    }
}

fn modifier() -> RawModifier {
    RawModifier {
        source_idx: 3,
        target_idx: 5,
        operation: 2,
        blend: 0.25,
        blend_profile: 2.0,
        blend_smooth: 0.5,
        modifier_type: 6,
        ..Default::default()
    }
}

fn instruction() -> eas3l_schema::tape::InstructionEntry {
    eas3l_schema::tape::InstructionEntry {
        op_type: 4,
        idx: 5,
        blend: 0.25,
        profile: 2.0,
        smooth: 0.5,
        pad0: 6,
        aux1: 0.75,
        aux2: -0.0,
        dst: 2,
        src_a: 1,
        src_b: 0,
        _pad1: 7,
    }
}

fn chain() -> ChainIR {
    ChainIR {
        output_kind: eas3l_compile::ir::CompiledOutputKind::Field,
        profile_plans: Vec::new(),
        profile_owner_inverses: Vec::new(),
        profile_combine_bindings: Vec::new(),
        profile_error: None,
        base: ObjectId(7),
        kind: ChainKind::Standalone,
        prims: vec![prim()],
        modifiers: vec![modifier()],
        modifier_ranges: vec![(0, 1)],
        instructions: vec![instruction()],
        mirror_slots: vec![slot()],
        scopes: Vec::new(),
        bbox_min: [-1.0, -2.0, -3.0],
        bbox_max: [1.0, 2.0, 3.0],
        bounds: ChainBounds::default(),
        curve_verts: vec![CurveSample {
            data: [0.0, -0.0, 2.0, 3.0],
        }],
        object_names: vec![ObjectId(7)],
        content_hash: 42,
        mix: None,
        truncated: false,
        curve_error: None,
        reg_peak: 3,
        pt_peak: 1,
        local_shadow: None,
    }
}

fn expected_param() -> Vec<u8> {
    words(&[
        1.0_f32.to_bits(),
        2.0_f32.to_bits(),
        3.0_f32.to_bits(),
        2.0_f32.to_bits(),
        0.125_f32.to_bits(),
        0.25_f32.to_bits(),
        0.875_f32.to_bits(),
        7.0_f32.to_bits(),
        14,
        19,
        23,
        0.5_f32.to_bits(),
        3.0_f32.to_bits(),
        0.75_f32.to_bits(),
        0,
        0.625_f32.to_bits(),
    ])
}

fn expected_modifier() -> Vec<u8> {
    words(&[
        3,
        5,
        2,
        0.25_f32.to_bits(),
        2.0_f32.to_bits(),
        0.5_f32.to_bits(),
        6,
        0,
    ])
}

fn expected_instruction() -> Vec<u8> {
    words(&[
        4,
        5,
        0.25_f32.to_bits(),
        2.0_f32.to_bits(),
        0.5_f32.to_bits(),
        6,
        0.75_f32.to_bits(),
        0x8000_0000,
        2,
        1,
        0,
        7,
    ])
}

fn expected_scope() -> Vec<u8> {
    words(&[
        0,
        0x8000_0000,
        2.0_f32.to_bits(),
        0x7fc0_1234,
        3.0_f32.to_bits(),
        4.0_f32.to_bits(),
        5.0_f32.to_bits(),
        6.0_f32.to_bits(),
        7.0_f32.to_bits(),
        8.0_f32.to_bits(),
        9.0_f32.to_bits(),
        10.0_f32.to_bits(),
        11.0_f32.to_bits(),
        12.0_f32.to_bits(),
        13.0_f32.to_bits(),
        14.0_f32.to_bits(),
        (-17_i32) as u32,
        0x4102,
        0.5_f32.to_bits(),
        0xff80_0000,
    ])
}

#[test]
fn every_fixed_record_matches_the_frozen_word_order() {
    let p = prim();
    assert_eq!(
        bytemuck::bytes_of(&encode::prim_matrix(&p)),
        floats(&p.inv_matrix)
    );
    assert_eq!(
        bytemuck::bytes_of(&encode::prim_param(&p, &HashMap::new())),
        expected_param()
    );
    assert_eq!(
        bytemuck::bytes_of(&encode::modifier(&modifier())),
        expected_modifier()
    );
    assert_eq!(
        bytemuck::bytes_of(&encode::instruction(&instruction())),
        expected_instruction()
    );
    assert_eq!(
        bytemuck::bytes_of(&encode::scope_slot(&slot())),
        expected_scope()
    );
    let sample = CurveSample {
        data: [0.0, -0.0, f32::from_bits(1), f32::from_bits(0x7fc0_0042)],
    };
    assert_eq!(
        bytemuck::bytes_of(&encode::curve_sample(&sample)),
        words(&[0, 0x8000_0000, 1, 0x7fc0_0042])
    );
}

#[test]
fn mesh_grid_resolution_is_an_explicit_host_input_and_missing_slots_fail() {
    let mut p = prim();
    p.prim_type = eas3l_schema::primitives::PRIM_MESH;
    p.grid.hash = 0x1234;
    let slots = HashMap::from([(0x1234, 37)]);
    let row = encode::prim_param(&p, &slots);
    assert_eq!(row.curve_vert_start, 37);
    assert_eq!(row.curve_vert_count, 23);
    assert!(std::panic::catch_unwind(|| encode::prim_param(&p, &HashMap::new())).is_err());
    assert_eq!(encode::prim_param(&prim(), &slots).curve_vert_start, 19);
}

#[test]
fn full_streams_and_sparse_primitive_rows_share_the_same_frozen_payload() {
    let chain = chain();
    let full = encode::chain_flat_bytes(&chain, &HashMap::new());
    assert_eq!(
        (
            full.pm_count,
            full.pp_count,
            full.md_count,
            full.ix_count,
            full.mr_count,
            full.pv_count
        ),
        (1, 1, 1, 1, 1, 1)
    );
    assert_eq!(full.prim_matrices, floats(&prim().inv_matrix));
    assert_eq!(full.prim_params, expected_param());
    assert_eq!(full.modifiers, expected_modifier());
    assert_eq!(full.instructions, expected_instruction());
    assert_eq!(full.mirrors, expected_scope());
    assert_eq!(
        full.curve_verts,
        words(&[0, 0x8000_0000, 2.0_f32.to_bits(), 3.0_f32.to_bits()])
    );
    assert_eq!(
        full.prim_matrices,
        bytemuck::bytes_of(&encode::prim_matrix(&chain.prims[0]))
    );
    assert_eq!(
        full.prim_params,
        bytemuck::bytes_of(&encode::prim_param(&chain.prims[0], &HashMap::new()))
    );
}

#[test]
fn influence_metadata_encodes_only_the_explicit_bounds_range_and_marker() {
    let bounds = Aabb32 {
        min: [-1.0, -2.0, -3.0],
        max: [4.0, 5.0, 6.0],
    };
    for preinflated in [false, true] {
        assert_eq!(
            bytemuck::bytes_of(&encode::prim_meta(bounds, (7, 9), preinflated)),
            floats(&[
                -1.0,
                -2.0,
                -3.0,
                if preinflated { 1.0 } else { 0.0 },
                4.0,
                5.0,
                6.0,
                0.0,
                7.0,
                9.0,
                0.0,
                0.0
            ])
        );
    }
}

#[test]
fn material_table_preserves_zero_padding_and_external_mix_layout() {
    let mut chain = chain();
    let bytes = encode::material_bytes(&chain);
    assert_eq!(bytes.len(), abi::MATERIAL_UBO_SIZE as usize);
    assert_eq!(&bytes[..16], floats(&[0.2, 0.4, 0.8, 0.75]));
    assert!(bytes[16..].iter().all(|&value| value == 0));
    chain.mix = Some(MixField {
        color: [0.1, 0.3, 0.6],
        smoothness: 0.25,
        field_type: 1,
        rounding: 0.125,
        min_scale: 0.5,
        shape_param: 7.0,
        half_extents: [2.0, 3.0, 4.0],
        inv_matrix: std::array::from_fn(|i| i as f32 * 0.125),
    });
    let bytes = encode::material_bytes(&chain);
    let offset = abi::MATERIAL_MIX_OFFSET as usize;
    assert!(bytes[16..offset].iter().all(|&value| value == 0));
    let mut expected = vec![
        0.1, 0.3, 0.6, 2.0, 0.1, 0.3, 0.6, 7.0, 0.25, 2.0, 3.0, 4.0, -1.0, 1.0, 0.125, 0.5,
    ];
    expected.extend((0..16).map(|i| i as f32 * 0.125));
    assert_eq!(&bytes[offset..], floats(&expected));
}
