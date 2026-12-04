//! Immutable profile-row encoding. This is not GPU query admission.
use crate::admission::{GpuTapeError, GpuTapeErrorKind};
use crate::{abi, encode};
use eas3l_compile::ir::ChainIR;
use eas3l_compile::profile::{ProfilePlan, ProfileStepOp};
use eas3l_schema::{limits::MAX_CURVE_VERTS, opcodes::*, primitives::PRIM_PROFILE};
use eas3l_sdf::field2::PlanarLeafSpec;
use std::{collections::BTreeMap, ops::Range, sync::Arc};

mod boundary;
pub mod display;
mod math;
use boundary::BoundaryPlan;

fn unsupported(message: impl Into<String>) -> GpuTapeError {
    GpuTapeError {
        kind: GpuTapeErrorKind::UnsupportedTape,
        instruction: None,
        message: message.into(),
    }
}
fn invalid(message: impl Into<String>) -> GpuTapeError {
    GpuTapeError {
        kind: GpuTapeErrorKind::InvalidTape,
        instruction: None,
        message: message.into(),
    }
}

/// The exact source snapshot, combined regular/profile row table and encoded
/// owner ranges. Merely constructing this object never enables GPU execution.
#[derive(Debug)]
pub struct ProfileRowsReceipt {
    chain: Arc<ChainIR>,
    rows: Arc<[[f32; 4]]>,
    owners: BTreeMap<usize, Range<u32>>,
}
impl ProfileRowsReceipt {
    pub fn chain_arc(&self) -> &Arc<ChainIR> {
        &self.chain
    }
    pub fn combined_rows(&self) -> &Arc<[[f32; 4]]> {
        &self.rows
    }
    pub fn combined_row_count(&self) -> u32 {
        self.rows.len() as u32
    }
    pub fn combined_bytes(&self) -> Vec<u8> {
        bytemuck::cast_slice(self.rows.as_ref()).to_vec()
    }
    pub fn owner_range(&self, owner: usize) -> Option<Range<u32>> {
        self.owners.get(&owner).cloned()
    }
    /// Parameters for the combined stream encoder, without mutating PrimIR.
    pub fn profile_prim_param(&self, owner: usize) -> Option<abi::PrimParamEntry> {
        let range = self.owner_range(owner)?;
        let mut value =
            encode::prim_param(&self.chain.prims[owner], &std::collections::HashMap::new());
        value.curve_vert_start = range.start as i32;
        value.curve_vert_count = (range.end - range.start) as i32;
        Some(value)
    }
}

struct Budget {
    used: usize,
}
impl Budget {
    fn charge(&mut self, rows: usize) -> Result<(), GpuTapeError> {
        let count = self
            .used
            .checked_add(rows)
            .ok_or_else(|| unsupported("profile row count overflow"))?;
        if count > MAX_CURVE_VERTS {
            return Err(unsupported(format!(
                "complete regular/profile rows exceed {MAX_CURVE_VERTS}"
            )));
        }
        self.used = count;
        Ok(())
    }
}

struct LeafPlan {
    kind: u32,
    data: LeafData,
}
enum LeafData {
    Analytic([f32; 4]),
    Boundary(BoundaryPlan),
}
struct OwnerPlan {
    owner: usize,
    leaves: Vec<LeafPlan>,
    lift: [f32; 4],
}

fn plan_owner(
    owner: usize,
    plan: &ProfilePlan,
    budget: &mut Budget,
) -> Result<OwnerPlan, GpuTapeError> {
    let payload = plan.payload();
    let count = payload.leaves().len();
    budget.charge(2 + count)?;
    // A revolved owner's instructions select its coordinate and skip the slab;
    // its lift row is present so every owner's layout stays the same.
    let lift_row = match payload.extrusion() {
        Some(e) => {
            let depth = math::positive(e.depth(), "profile depth")?;
            let offset = math::narrow(e.offset(), "profile offset")?;
            let cap = if e.cap_rounding() == 0.0 {
                0.0
            } else {
                math::positive(e.cap_rounding(), "profile cap rounding")?
            };
            if cap > depth / 2.0 {
                return Err(unsupported("encoded cap exceeds half depth"));
            }
            [depth, offset, cap, 0.0]
        }
        None => [0.0; 4],
    };
    let mut leaves = Vec::with_capacity(count);
    for leaf in payload.leaves() {
        let (kind, data) = match leaf.spec() {
            PlanarLeafSpec::Circle { center, radius } => {
                let c = math::point(*center, "circle center")?;
                let r = math::positive(*radius, "circle radius")?;
                budget.charge(1)?;
                (0, LeafData::Analytic([c[0], c[1], r, 0.0]))
            }
            PlanarLeafSpec::Box {
                center,
                half_extents,
            } => {
                let c = math::point(*center, "box center")?;
                let h = [
                    math::positive(half_extents[0], "box half extent")?,
                    math::positive(half_extents[1], "box half extent")?,
                ];
                budget.charge(1)?;
                (1, LeafData::Analytic([c[0], c[1], h[0], h[1]]))
            }
            PlanarLeafSpec::HalfPlane { origin, normal } => {
                let o = math::point(*origin, "half-plane origin")?;
                let n = math::direction(*normal)?;
                budget.charge(1)?;
                (2, LeafData::Analytic([o[0], o[1], n[0], n[1]]))
            }
            PlanarLeafSpec::Boundary(region) => {
                if region.is_empty() {
                    return Err(invalid("known-empty boundary emitted as a GPU leaf"));
                }
                (3, LeafData::Boundary(BoundaryPlan::new(region, budget)?))
            }
        };
        leaves.push(LeafPlan { kind, data });
    }
    // A Boolean is an instruction, not a row. Only its width is checked here,
    // for the f32 the instruction will carry.
    for step in plan.steps() {
        if let ProfileStepOp::Combine { width, .. } = step.op {
            if width != 0.0 {
                math::positive(width, "Phi width")?;
            }
        }
    }
    if plan.output_value().is_none() {
        return Err(invalid("empty profile owner has active instructions"));
    }
    Ok(OwnerPlan {
        owner,
        leaves,
        lift: lift_row,
    })
}

pub fn prepare_profile_rows(
    chain: Arc<ChainIR>,
) -> Result<Option<Arc<ProfileRowsReceipt>>, GpuTapeError> {
    if !chain.instructions.iter().any(|i| {
        matches!(
            i.op_type as u32,
            OP_PROFILE_LEAF | OP_PROFILE_COMBINE | OP_PROFILE_LIFT
        )
    }) {
        return Ok(None);
    }
    let active = eas3l_compile::cpu::validate_compiled_tape_with_profile_owners(&chain)
        .map_err(|e| invalid(e.to_string()))?;
    let mut budget = Budget { used: 0 };
    budget.charge(chain.curve_verts.len())?;
    let mut plans = Vec::with_capacity(active.len());
    for owner in active {
        let primitive = chain
            .prims
            .get(owner)
            .ok_or_else(|| invalid("profile owner out of range"))?;
        if primitive.prim_type != PRIM_PROFILE
            || primitive.curve_vert_start != 0
            || primitive.curve_vert_count != 0
        {
            return Err(invalid("profile source ranges must remain zero"));
        }
        let plan = chain.profile_plans[owner].as_ref().unwrap();
        plans.push(plan_owner(owner, plan, &mut budget)?);
    }
    for plan in &mut plans {
        for leaf in &mut plan.leaves {
            if let LeafData::Boundary(boundary) = &mut leaf.data {
                boundary.prepare_loop_culling(&mut budget);
            }
        }
    }
    let mut rows = Vec::with_capacity(budget.used);
    rows.extend(chain.curve_verts.iter().map(|v| v.data));
    let mut owners = BTreeMap::new();
    for plan in plans {
        let start = rows.len();
        rows.push([1.0, plan.leaves.len() as f32, 2.0, 0.0]);
        rows.push(plan.lift);
        rows.resize(rows.len() + plan.leaves.len(), [0.0; 4]);
        for (index, leaf) in plan.leaves.into_iter().enumerate() {
            let offset = rows.len() - start;
            match leaf.data {
                LeafData::Analytic(data) => rows.push(data),
                LeafData::Boundary(data) => data.emit(&mut rows, start),
            }
            rows[start + 2 + index] = [
                leaf.kind as f32,
                offset as f32,
                (rows.len() - start - offset) as f32,
                0.0,
            ];
        }
        rows[start][3] = (rows.len() - start) as f32;
        owners.insert(plan.owner, start as u32..rows.len() as u32);
    }
    assert_eq!(
        rows.len(),
        budget.used,
        "preflighted row accounting must match emission"
    );
    Ok(Some(Arc::new(ProfileRowsReceipt {
        chain,
        rows: rows.into(),
        owners,
    })))
}

#[cfg(test)]
#[path = "profile/encoding_tests.rs"]
mod tests;
