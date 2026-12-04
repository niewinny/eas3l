//! Pure compiler-value to GPU ABI lowering, without device or resource ownership.
//!
//! The host selects geometry/culling policy and validates residency first. These
//! functions retain the compiler's scalar bits, ranges and ordering; they do not
//! compile geometry again or derive a second spatial authority.

use crate::abi;
use eas3l_compile::compile::RawModifier;
use eas3l_compile::ir::{ChainIR, PrimIR};
use eas3l_model::bounds::Aabb32;
use eas3l_model::layout::{CurveSample, ScopeSlot};
use std::collections::HashMap;

/// Owned final byte buffers for the six field streams. Counts are in records,
/// not bytes. Buffer allocation, resident offsets and uploads belong to the host.
pub struct ChainFlatBytes {
    pub prim_matrices: Vec<u8>,
    pub prim_params: Vec<u8>,
    pub modifiers: Vec<u8>,
    pub instructions: Vec<u8>,
    pub mirrors: Vec<u8>,
    pub curve_verts: Vec<u8>,
    pub pp_count: u32,
    pub pm_count: u32,
    pub md_count: u32,
    pub ix_count: u32,
    pub mr_count: u32,
    pub pv_count: u32,
}

/// Lower primitive parameters. A mesh's field payload reference is its
/// prevalidated resident grid slot; other primitives keep their curve-row start.
/// Missing mesh residency remains an invariant failure, never a void sentinel.
pub fn prim_param(prim: &PrimIR, mesh_slots: &HashMap<u64, u32>) -> abi::PrimParamEntry {
    let curve_vert_start = if prim.prim_type == eas3l_schema::primitives::PRIM_MESH {
        *mesh_slots
            .get(&prim.grid.hash)
            .expect("mesh-grid dependency prevalidated") as i32
    } else {
        prim.curve_vert_start as i32
    };
    abi::PrimParamEntry {
        half_extents_profile: [
            prim.half_extents[0],
            prim.half_extents[1],
            prim.half_extents[2],
            prim.profile,
        ],
        rounding: prim.rounding,
        chamfer_smooth: prim.chamfer_smooth,
        min_scale: prim.min_scale,
        shape_param: prim.shape_param,
        p_type: prim.prim_type as i32,
        curve_vert_start,
        curve_vert_count: prim.curve_vert_count as i32,
        bevel: prim.bevel,
        bevel_profile: prim.bevel_profile,
        bevel_chamfer_smooth: prim.bevel_chamfer_smooth,
        material_id: 0,
        taper: prim.taper,
    }
}

pub fn prim_matrix(prim: &PrimIR) -> abi::PrimMatrixEntry {
    abi::PrimMatrixEntry {
        flat_inv_matrix: prim.inv_matrix,
    }
}

pub fn modifier(value: &RawModifier) -> abi::ModifierEntry {
    abi::ModifierEntry {
        source_idx: value.source_idx,
        target_idx: value.target_idx,
        operation: value.operation,
        blend: value.blend,
        blend_profile: value.blend_profile,
        blend_smooth: value.blend_smooth,
        modifier_type: value.modifier_type,
        _pad: 0,
    }
}

/// The logical VM tape is already the schema's portable instruction format.
/// Still cross the explicit encoder boundary rather than casting compiler data.
pub fn instruction(value: &eas3l_schema::tape::InstructionEntry) -> abi::InstructionEntry {
    *value
}

/// Preserve all overloaded scalar lanes, including signed zeros and bit payloads.
pub fn scope_slot(value: &ScopeSlot) -> abi::PrimMirrorEntry {
    abi::PrimMirrorEntry {
        origin: value.origin,
        axis_x: value.axis_x,
        axis_y: value.axis_y,
        axis_z: value.axis_z,
        flags: value.flags,
        flip_flags: value.flip_flags,
        blend_radius: value.blend_radius,
        _pad5: value._pad5,
    }
}

pub fn curve_sample(value: &CurveSample) -> abi::CurveVert {
    abi::CurveVert { data: value.data }
}

/// Encode host-selected influence bounds and the compiler's modifier range.
/// This function deliberately makes no bounds, environment or normal-halo choice.
pub fn prim_meta(
    bounds: Aabb32,
    modifier_range: (usize, usize),
    preinflated: bool,
) -> abi::PrimMetaEntry {
    abi::PrimMetaEntry {
        bbox_min: [
            bounds.min[0],
            bounds.min[1],
            bounds.min[2],
            if preinflated { 1.0 } else { 0.0 },
        ],
        bbox_max: [bounds.max[0], bounds.max[1], bounds.max[2], 0.0],
        mod_range: [modifier_range.0 as f32, modifier_range.1 as f32, 0.0, 0.0],
    }
}

/// Write directly into one final stream allocation, without a temporary record
/// vector or per-record allocation. Only ABI values are exposed to bytemuck.
fn record_bytes<T: bytemuck::Pod>(records: impl ExactSizeIterator<Item = T>) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(records.len() * std::mem::size_of::<T>());
    for record in records {
        bytes.extend_from_slice(bytemuck::bytes_of(&record));
    }
    bytes
}

pub fn chain_flat_bytes(chain: &ChainIR, mesh_slots: &HashMap<u64, u32>) -> ChainFlatBytes {
    chain_flat_bytes_with_instructions(chain, mesh_slots, &chain.instructions)
}

/// Pack an explicitly selected physical instruction stream while leaving
/// canonical geometry and its five other GPU streams unchanged.
pub fn chain_flat_bytes_with_instructions(
    chain: &ChainIR,
    mesh_slots: &HashMap<u64, u32>,
    instructions: &[eas3l_schema::tape::InstructionEntry],
) -> ChainFlatBytes {
    chain_flat_bytes_with_source_streams(
        chain,
        record_bytes(chain.prims.iter().map(|prim| prim_param(prim, mesh_slots))),
        record_bytes(chain.curve_verts.iter().map(curve_sample)),
        chain.curve_verts.len() as u32,
        instructions,
    )
}

/// Encode the exact combined ordinary/profile rows and owner ranges retained
/// by one immutable receipt. The chain is obtained only from that receipt, so
/// a caller cannot pair these rows with another source or a later IR mutation.
/// This is byte encoding, not numeric query admission or GPU publication.
pub fn chain_flat_bytes_with_profiles(
    profiles: &crate::profile::ProfileRowsReceipt,
    mesh_slots: &HashMap<u64, u32>,
) -> ChainFlatBytes {
    let chain = profiles.chain_arc();
    let params = record_bytes(chain.prims.iter().enumerate().map(|(owner, primitive)| {
        profiles
            .profile_prim_param(owner)
            .unwrap_or_else(|| prim_param(primitive, mesh_slots))
    }));
    chain_flat_bytes_with_source_streams(
        chain,
        params,
        profiles.combined_bytes(),
        profiles.combined_row_count(),
        &chain.instructions,
    )
}

fn chain_flat_bytes_with_source_streams(
    chain: &ChainIR,
    prim_params: Vec<u8>,
    curve_verts: Vec<u8>,
    pv_count: u32,
    instructions: &[eas3l_schema::tape::InstructionEntry],
) -> ChainFlatBytes {
    ChainFlatBytes {
        prim_matrices: record_bytes(chain.prims.iter().map(prim_matrix)),
        prim_params,
        modifiers: record_bytes(chain.modifiers.iter().map(modifier)),
        instructions: record_bytes(instructions.iter().map(instruction)),
        mirrors: record_bytes(chain.mirror_slots.iter().map(scope_slot)),
        curve_verts,
        pm_count: chain.prims.len() as u32,
        pp_count: chain.prims.len() as u32,
        md_count: chain.modifiers.len() as u32,
        ix_count: instructions.len() as u32,
        mr_count: chain.mirror_slots.len() as u32,
        pv_count,
    }
}

pub const MATERIAL_PRIM_FLOATS: usize = (abi::MATERIAL_PRIM_ROW_SIZE / 4) as usize;
pub const MATERIAL_MIX_FLOAT: usize = (abi::MATERIAL_MIX_OFFSET / 4) as usize;
pub const MATERIAL_TABLE_FLOATS: usize = (abi::MATERIAL_UBO_SIZE / 4) as usize;

/// Encode the fixed material table, including the existing external Mix field.
/// Colours, selected Mix frame and blending policy are compiler/host inputs.
pub fn material_bytes(chain: &ChainIR) -> Vec<u8> {
    let mut data = vec![0.0_f32; MATERIAL_TABLE_FLOATS];
    let n = chain.prims.len().min(eas3l_schema::limits::MAX_PRIMITIVES);
    for (i, prim) in chain.prims.iter().take(n).enumerate() {
        let base = i * MATERIAL_PRIM_FLOATS;
        data[base] = prim.material_color[0];
        data[base + 1] = prim.material_color[1];
        data[base + 2] = prim.material_color[2];
        data[base + 3] = prim.material_blend;
    }
    if let Some(mix) = &chain.mix {
        let base = MATERIAL_MIX_FLOAT;
        data[base] = mix.color[0];
        data[base + 1] = mix.color[1];
        data[base + 2] = mix.color[2];
        data[base + 3] = 2.0;
        data[base + 4] = mix.color[0];
        data[base + 5] = mix.color[1];
        data[base + 6] = mix.color[2];
        data[base + 7] = mix.shape_param;
        data[base + 8] = mix.smoothness;
        data[base + 9] = mix.half_extents[0];
        data[base + 10] = mix.half_extents[1];
        data[base + 11] = mix.half_extents[2];
        data[base + 12] = -1.0;
        data[base + 13] = mix.field_type as f32;
        data[base + 14] = mix.rounding;
        data[base + 15] = mix.min_scale;
        for (k, &value) in mix.inv_matrix.iter().enumerate() {
            data[base + 16 + k] = value;
        }
    }
    bytemuck::cast_slice(&data).to_vec()
}
