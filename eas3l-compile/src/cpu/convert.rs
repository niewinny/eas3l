//! Scene compiler to CPU field conversion. Geometry policy lives here, not in FFI.

use crate::bounds::{Aabb32, BoundQuality};
use crate::ir::{ChainIR, MixField, PrimIR, ScopeEntry};
use crate::layout::{InstructionEntry, PrimMirrorEntry};
use crate::local::{LocalChainIR, LocalPrimSpatial, LocalShadow};
use eas3l_sdf::evaluator::{
    Instruction, Primitive, PrimitiveMirror, ProfileOwnerRef, RigidQueryFrame,
    SDFEvaluator as CoreEvaluator,
};
use std::collections::BTreeSet;
use std::sync::Arc;

use super::{
    CompiledCpuChain, CpuCompileError, CpuEvaluator, CpuInputs, CurveInputs, MeshGridRequest,
};

/// `PrimIR` (f32, column-major flat inv-matrix) → core `Primitive` (f64,
/// row-major `[[f64;4];4]`). Curve buffers left `None` (injected by `from_esdl`
/// from the Python-extracted data); `precomp_r`/cone are filled by
/// `CoreEvaluator::precompute_primitives`.
fn flat_inverse_to_core(flat: &[f32; 16]) -> [[f64; 4]; 4] {
    // Scene matrices are column-major flat (GLSL):
    // flat[col*4+row] = M[row][col].
    // core inv_matrix is row-major [[f64;4];4]: inv[i][j] = M[i][j] = flat[j*4+i].
    let mut inv = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            inv[i][j] = f64::from(flat[j * 4 + i]);
        }
    }
    inv
}

fn prim_ir_to_core(p: &PrimIR) -> Primitive {
    Primitive {
        profile_payload: None,
        inv_matrix: flat_inverse_to_core(&p.inv_matrix),
        prim_type: p.prim_type,
        rounding: f64::from(p.rounding),
        profile: f64::from(p.profile),
        chamfer_smooth: f64::from(p.chamfer_smooth),
        shape_param: f64::from(p.shape_param),
        half_extents: [
            f64::from(p.half_extents[0]),
            f64::from(p.half_extents[1]),
            f64::from(p.half_extents[2]),
        ],
        bbox_min: [
            f64::from(p.bbox_min[0]),
            f64::from(p.bbox_min[1]),
            f64::from(p.bbox_min[2]),
        ],
        bbox_max: [
            f64::from(p.bbox_max[0]),
            f64::from(p.bbox_max[1]),
            f64::from(p.bbox_max[2]),
        ],
        min_scale: f64::from(p.min_scale),
        curve_faces: None,
        precomp_r: 0.0,
        cone_n_x: 0.0,
        cone_n_y: 0.0,
        is_cyclic: p.curve_cyclic,
        bevel: f64::from(p.bevel),
        bevel_profile: f64::from(p.bevel_profile),
        bevel_chamfer_smooth: f64::from(p.bevel_chamfer_smooth),
        taper: f64::from(p.taper),
        grid: None,
    }
}

/// Combine immutable live shape/curve/grid/material lanes with the canonical
/// local spatial lanes at the same primitive index. `dist_fidelity` has no
/// field on the core `Primitive`; it has already been consumed by the local
/// expression analyzer whose bounds/envelopes are selected with this record.
fn local_prim_ir_to_core(p: &PrimIR, spatial: &LocalPrimSpatial) -> Primitive {
    debug_assert_eq!(p.obj, spatial.obj);
    debug_assert_eq!(p.dist_fidelity, spatial.world_dist_fidelity);
    let mut core = prim_ir_to_core(p);
    core.inv_matrix = flat_inverse_to_core(&spatial.local_to_member);
    core.bbox_min = spatial.bbox_min.map(f64::from);
    core.bbox_max = spatial.bbox_max.map(f64::from);
    core.min_scale = f64::from(spatial.world_min_scale);
    core
}

/// One all-or-nothing selection of LOCAL spatial authority.
/// Any missing/misaligned lane or invalid query frame returns `None`, keeping
/// every downstream adapter on the complete legacy world-space path.
struct LocalSpatialSelection<'a> {
    local: &'a LocalChainIR,
    query_frame: RigidQueryFrame,
}

fn select_local_spatial(chain: &ChainIR) -> Option<LocalSpatialSelection<'_>> {
    let local = match chain.local_shadow.as_ref()? {
        LocalShadow::Built(local) => local.as_ref(),
        LocalShadow::Unavailable(_) => return None,
    };
    let aligned = local.prims.len() == chain.prims.len()
        && local.profile_owner_inverses.len() == chain.profile_owner_inverses.len()
        && local
            .profile_owner_inverses
            .iter()
            .zip(&chain.profile_owner_inverses)
            .all(|(local, world)| local.is_some() == world.is_some())
        && local.mirror_slots.len() == chain.mirror_slots.len()
        && local.scopes.len() == chain.scopes.len()
        && local.bounds.per_prim_influence.len() == chain.prims.len()
        && local.bounds.per_eval_influence.len() == chain.instructions.len()
        && local.mix.is_some() == chain.mix.is_some()
        && local
            .prims
            .iter()
            .zip(&chain.prims)
            .all(|(local_prim, live_prim)| local_prim.obj == live_prim.obj);
    if !aligned {
        return None;
    }
    let query_frame = RigidQueryFrame::try_new(local.root.world_matrix).ok()?;
    Some(LocalSpatialSelection { local, query_frame })
}

/// The LOCAL twin of `crate::ir::ChainIR::influence_culling_enabled`; the two
/// must agree, including that only the exact value `CHISEL_PER_PRIM_INFLUENCE=0`
/// disables culling (`off` / `false` / `no` do not).
fn local_influence_culling_enabled(local: &LocalChainIR) -> bool {
    local.bounds.quality == BoundQuality::ExactRules
        && std::env::var_os("CHISEL_PER_PRIM_INFLUENCE")
            .is_none_or(|value| value != std::ffi::OsStr::new("0"))
        && local.bounds.per_prim_influence.len() == local.prims.len()
        && local.bounds.per_prim_influence.iter().all(Option::is_some)
}

#[derive(Clone)]
pub(super) struct MixEvaluation {
    field: MixField,
    /// `None`: field matrix consumes world points. `Some`: field matrix is
    /// LOCAL and points cross this world->local frame first.
    world_to_evaluation: Option<[f64; 16]>,
}

fn select_mix_evaluation(
    chain: &ChainIR,
    local: Option<&LocalSpatialSelection<'_>>,
) -> Option<MixEvaluation> {
    let mut field = chain.mix.clone()?;
    let world_to_evaluation = if let Some(selection) = local {
        let local_mix = selection
            .local
            .mix
            .as_ref()
            .expect("local selection validated Mix lane presence");
        field.inv_matrix = local_mix.local_to_mix_field;
        // The constructor re-derives this inverse from the authoritative
        // LOCAL-to-WORLD transform. Reuse that exact boundary for Mix as well as
        // the SDF VM instead of introducing a second inverse authority.
        Some(selection.query_frame.world_to_local)
    } else {
        None
    };
    Some(MixEvaluation {
        field,
        world_to_evaluation,
    })
}

fn transform_points(points: &[[f64; 3]], world_to_evaluation: &[f64; 16]) -> Vec<[f64; 3]> {
    points
        .iter()
        .map(|point| {
            [
                world_to_evaluation[0] * point[0]
                    + world_to_evaluation[4] * point[1]
                    + world_to_evaluation[8] * point[2]
                    + world_to_evaluation[12],
                world_to_evaluation[1] * point[0]
                    + world_to_evaluation[5] * point[1]
                    + world_to_evaluation[9] * point[2]
                    + world_to_evaluation[13],
                world_to_evaluation[2] * point[0]
                    + world_to_evaluation[6] * point[1]
                    + world_to_evaluation[10] * point[2]
                    + world_to_evaluation[14],
            ]
        })
        .collect()
}

/// `InstructionEntry` (f32 tape element) → core `Instruction` (f64). Field-
/// positional, matching `py_types::extract_instructions` (the dict the old
/// convert path fed); `compile_parity.rs` pins both sides to the same values.
fn instr_entry_to_core(e: &InstructionEntry) -> Instruction {
    instr_entry_to_core_mode(e, false)
}

fn instr_entry_to_core_mode(e: &InstructionEntry, strict: bool) -> Instruction {
    // Clamp the SSA register slots into the VM's register file. The compiler
    // can't produce an out-of-range slot (RegFile::alloc fails loud first),
    // so this changes nothing for real tapes — it just keeps a corrupt tape
    // from indexing past the fixed `[_; MAX_EVAL_REGISTERS]` files in
    // `run_vm` (a panic) and degrades it to wrong-but-bounded reads instead.
    const REG_MAX: i32 = eas3l_schema::limits::MAX_EVAL_REGISTERS as i32 - 1;
    Instruction {
        op: e.op_type as u32,
        idx: e.idx.max(0) as usize,
        blend: f64::from(e.blend),
        profile: f64::from(e.profile),
        smooth: f64::from(e.smooth),
        pad0: if e.op_type == eas3l_schema::opcodes::OP_SMOOTH_UNION_N as i32 {
            e.pad0 as u32 as usize
        } else {
            e.pad0.max(0) as usize
        },
        aux1: f64::from(e.aux1),
        aux2: f64::from(e.aux2),
        // Carry the SSA register slots from the compiled (Sethi-Ullman) tape so
        // the convert CPU VM walks byte-identical operands.
        dst: if strict {
            e.dst as usize
        } else {
            e.dst.clamp(0, REG_MAX) as usize
        },
        src_a: if strict {
            e.src_a as usize
        } else {
            e.src_a.clamp(0, REG_MAX) as usize
        },
        src_b: if strict {
            e.src_b as usize
        } else {
            e.src_b.clamp(0, REG_MAX) as usize
        },
        pad1: if e.op_type == eas3l_schema::opcodes::OP_SMOOTH_UNION_N as i32 {
            e._pad1 as u32 as usize
        } else {
            e._pad1.max(0) as usize
        },
    }
}

fn validate_signed_addresses(instructions: &[InstructionEntry]) -> Result<(), CpuCompileError> {
    for (at, e) in instructions.iter().enumerate() {
        if e.idx < 0
            || [e.dst, e.src_a, e.src_b].iter().any(|r| *r < 0 || *r >= 16)
            || (e.op_type != eas3l_schema::opcodes::OP_SMOOTH_UNION_N as i32
                && (e.pad0 < 0 || e._pad1 < 0))
        {
            return Err(CpuCompileError::InvalidTape(format!(
                "instruction {at}: invalid signed address"
            )));
        }
    }
    Ok(())
}

fn encoded_slot_to_core(slot: &PrimMirrorEntry) -> PrimitiveMirror {
    let xyz = |v: [f32; 4]| [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])];
    PrimitiveMirror {
        origin: xyz(slot.origin),
        axes: [xyz(slot.axis_x), xyz(slot.axis_y), xyz(slot.axis_z)],
        flags: slot.flags as u32,
        flip_flags: slot.flip_flags as u32,
        blend_radius: f64::from(slot.blend_radius),
        taper: f64::from(slot.origin[3]),
        pad5: slot._pad5 as u32,
    }
}

/// Validate a canonical explicit-register tape against its actual encoded slot
/// stream. This structural boundary does not compile sources, pack curves or
/// attach grid payloads; GPU admission can reuse the CPU dataflow authority.
pub fn validate_compiled_tape(chain: &ChainIR) -> Result<(), CpuCompileError> {
    validate_compiled_tape_with_profile_owners(chain).map(|_| ())
}

/// The same shared tape/source-integrity validation, returning the complete
/// active profile owner set for immutable GPU row preparation. This does not
/// certify query arithmetic, spatial mapping or a GPU consumer's accuracy.
pub fn validate_compiled_tape_with_profile_owners(
    chain: &ChainIR,
) -> Result<BTreeSet<usize>, CpuCompileError> {
    if let Some(error) = &chain.profile_error {
        return Err(CpuCompileError::ProfileSource(error.clone()));
    }
    if chain.truncated {
        return Err(CpuCompileError::Truncated(chain.base));
    }
    if chain.output_kind == crate::ir::CompiledOutputKind::KnownEmpty {
        if let Some(error) = chain.cap_violation() {
            return Err(CpuCompileError::InvalidTape(error));
        }
        if !chain.profile_plans.is_empty() {
            profile_owners(chain)?;
        }
        return Ok(BTreeSet::new());
    }
    validate_signed_addresses(&chain.instructions)?;
    let mut tape: Vec<_> = chain
        .instructions
        .iter()
        .map(|e| instr_entry_to_core_mode(e, true))
        .collect();
    let active_owners = super::profile_tape::restore_widths(chain, &mut tape)?;
    let slots: Vec<_> = chain
        .mirror_slots
        .iter()
        .map(encoded_slot_to_core)
        .collect();
    if chain.profile_plans.is_empty() {
        eas3l_sdf::evaluator::validate_instruction_tape(&tape, &slots, chain.prims.len())
            .map_err(|error| CpuCompileError::InvalidTape(error.to_string()))?;
    } else {
        let owners = profile_owners(chain)?;
        eas3l_sdf::evaluator::validate_instruction_tape_with_profiles(&tape, &slots, &owners)
            .map_err(|error| CpuCompileError::InvalidTape(error.to_string()))?;
    }
    Ok(active_owners)
}

fn profile_owners(chain: &ChainIR) -> Result<Vec<ProfileOwnerRef<'_>>, CpuCompileError> {
    if chain.profile_plans.len() != chain.prims.len()
        || chain.profile_owner_inverses.len() != chain.prims.len()
    {
        return Err(CpuCompileError::InvalidTape(
            "profile owner table is misaligned".into(),
        ));
    }
    let selected_local = select_local_spatial(chain);
    let inverses = selected_local
        .as_ref()
        .map_or(chain.profile_owner_inverses.as_slice(), |selection| {
            selection.local.profile_owner_inverses.as_slice()
        });
    chain
        .prims
        .iter()
        .zip(&chain.profile_plans)
        .zip(inverses)
        .map(|((primitive, plan), inverse)| {
            let is_profile = primitive.prim_type == eas3l_schema::primitives::PRIM_PROFILE;
            if is_profile != plan.is_some()
                || is_profile != inverse.is_some()
                || inverse.iter().flatten().any(|v| !v.is_finite())
            {
                return Err(CpuCompileError::InvalidTape(
                    "profile owner payload or inverse is invalid".into(),
                ));
            }
            Ok(ProfileOwnerRef {
                prim_type: primitive.prim_type,
                payload: plan.as_ref().map(|p| p.payload().as_ref()),
            })
        })
        .collect()
}

/// `ScopeEntry` (f64 origin/axes) → core `PrimitiveMirror`. Matches
/// `py_types::extract_instruction_mirrors` exactly (`axes = [axis_x, axis_y,
/// axis_z]`).
fn scope_to_core(s: &ScopeEntry) -> PrimitiveMirror {
    PrimitiveMirror {
        origin: s.origin,
        axes: [s.axis_x, s.axis_y, s.axis_z],
        flags: s.flags as u32,
        flip_flags: s.flip_flags as u32,
        blend_radius: f64::from(s.blend_radius),
        // Elongate taper / limited-bend lower limit overload (array_smooth
        // is the array blend for array scopes — harmless there: only
        // op_elongate and a limited op_bend read taper).
        taper: f64::from(s.array_smooth),
        pad5: s.pad5 as u32,
    }
}

impl MixEvaluation {
    pub(super) fn apply(&self, rgba: &mut [[f32; 4]], world_points: &[[f64; 3]]) {
        if let Some(frame) = &self.world_to_evaluation {
            let local_points = transform_points(world_points, frame);
            crate::mix::apply_mix_overlay(rgba, &local_points, &self.field);
        } else {
            crate::mix::apply_mix_overlay(rgba, world_points, &self.field);
        }
    }
}

pub(super) fn compile(
    chain: &ChainIR,
    requests: &[MeshGridRequest],
    inputs: CpuInputs<'_>,
    checked_curves: crate::curve::CheckedCurveInputs<'_>,
) -> Result<CompiledCpuChain, CpuCompileError> {
    // Expression-derived final-output support. This is the same selected
    // bound used by render and brick placement.
    let output_bbox = chain.surface_bbox();
    let bounds = output_bbox.map(|b| [b.min.map(f64::from), b.max.map(f64::from)]);

    // Select the complete spatial authority once. A Built shadow with any
    // alignment/frame inconsistency is treated exactly like no shadow:
    // prim matrices, scopes, bounds/envelopes, query frame and Mix all
    // remain legacy world-space together.
    let local_spatial = select_local_spatial(chain);
    let mut prims: Vec<Primitive> = if let Some(selection) = &local_spatial {
        chain
            .prims
            .iter()
            .zip(&selection.local.prims)
            .map(|(live, local)| local_prim_ir_to_core(live, local))
            .collect()
    } else {
        chain.prims.iter().map(prim_ir_to_core).collect()
    };
    if !chain.profile_plans.is_empty() {
        profile_owners(chain)?;
        let inverses = local_spatial
            .as_ref()
            .map_or(chain.profile_owner_inverses.as_slice(), |selection| {
                selection.local.profile_owner_inverses.as_slice()
            });
        for (index, plan) in chain.profile_plans.iter().enumerate() {
            let Some(plan) = plan else { continue };
            let inverse = inverses[index]
                .as_ref()
                .ok_or_else(|| CpuCompileError::InvalidTape("profile inverse is absent".into()))?;
            prims[index].inv_matrix =
                std::array::from_fn(|i| std::array::from_fn(|j| inverse[j * 4 + i]));
            prims[index].profile_payload = Some(Arc::clone(plan.payload()));
        }
    }
    let evaluation_output_bbox = if let Some(selection) = &local_spatial {
        Aabb32 {
            min: selection.local.bbox_min,
            max: selection.local.bbox_max,
        }
    } else {
        // Empty has no spatial query domain; this value is never published or
        // passed to a spatial consumer, and the explicit empty core is below.
        output_bbox.unwrap_or_default()
    };
    let influence_enabled = chain.profile_plans.is_empty()
        && if let Some(selection) = &local_spatial {
            local_influence_culling_enabled(selection.local)
        } else {
            chain.influence_culling_enabled()
        };
    // The CPU VM's subtract-leaf short-circuit reads Primitive.bbox.
    // Seed it with the analyzer's fidelity- and path-aware influence
    // region; `with_precomputed_envelopes` marks these boxes preinflated
    // so the VM does not add the local threshold a second time.
    for (i, prim) in prims.iter_mut().enumerate() {
        if influence_enabled {
            let influence = if let Some(selection) = &local_spatial {
                selection
                    .local
                    .bounds
                    .per_prim_influence
                    .get(i)
                    .copied()
                    .flatten()
            } else {
                chain.prim_influence_bbox(i)
            };
            if let Some(influence) = influence {
                prim.bbox_min = influence.min.map(f64::from);
                prim.bbox_max = influence.max.map(f64::from);
            }
        } else {
            // Disable the subtract-leaf bbox skip too: every query in the
            // meshing domain lies inside this box, so `outside_bbox` is
            // false and the target remains eager.
            prim.bbox_min = evaluation_output_bbox.min.map(f64::from);
            prim.bbox_max = evaluation_output_bbox.max.map(f64::from);
        }
    }

    // Complete rows were admitted before chain construction. Default CPU
    // compilation uses those rows; no raw spline is fitted or packed again.
    // An explicit override list still suppresses absent/None entries exactly
    // as before and intentionally skips the Raw-only scalar finalizers.
    let raw_mode = matches!(inputs.curves, CurveInputs::RawSplines);
    let rows = match inputs.curves {
        CurveInputs::RawSplines => super::canonical_curve_rows(checked_curves),
        CurveInputs::Overrides(rows) => rows,
    };
    for (primitive, rows) in prims.iter_mut().zip(rows) {
        primitive.curve_faces = rows;
    }
    if raw_mode {
        use crate::schema::primitives::{PRIM_CURVE_RAIL, PRIM_CURVE_REVOLVE};
        for primitive in &mut prims {
            if primitive.prim_type == PRIM_CURVE_RAIL {
                if let Some(rows) = primitive.curve_faces.as_deref() {
                    if primitive.rounding > 0.0 {
                        primitive.rounding = crate::curve::rail_end_rounding(
                            primitive.rounding,
                            primitive.shape_param,
                            rows,
                        );
                    }
                }
            } else if primitive.prim_type == PRIM_CURVE_REVOLVE {
                let mut notch = 0.0;
                if let Some(rows) = primitive.curve_faces.as_deref() {
                    let held = crate::curve::revolve_side_rounding(
                        primitive.rounding,
                        primitive.shape_param,
                        rows,
                    );
                    notch = crate::curve::revolve_notch_rounding(held, primitive.shape_param, rows);
                    primitive.rounding = held;
                }
                primitive.chamfer_smooth = notch;
            }
        }
    }

    // Metadata is validated during preparation; payloads remain ordinary
    // borrowed f32 slices. The evaluator owns the shared, quantized grid.
    for request in requests {
        let data =
            inputs
                .mesh_grids
                .get(&request.hash)
                .copied()
                .ok_or(CpuCompileError::MissingGrid {
                    prim_index: request.prim_index,
                    hash: request.hash,
                })?;
        if data.len() != request.expected_len {
            return Err(CpuCompileError::GridLength {
                hash: request.hash,
                dims: request.dims,
                actual: data.len(),
                expected: request.expected_len,
            });
        }
        prims[request.prim_index].grid = Some(super::mesh_grid_share::shared_mesh_grid(
            request.hash,
            request.dims,
            request.origin,
            request.spacing,
            data,
        ));
    }

    if chain.output_kind == crate::ir::CompiledOutputKind::KnownEmpty {
        return Ok(CompiledCpuChain {
            base: chain.base,
            evaluator: CpuEvaluator::new(CoreEvaluator::new_known_empty()),
            bounds: None,
            world_scopes: vec![],
        });
    }

    let strict = chain.instructions.iter().any(|e| {
        matches!(e.op_type,
        x if x==eas3l_schema::opcodes::OP_FRAME_ENTER as i32
            || x==eas3l_schema::opcodes::OP_FRAME_EXIT as i32
            || x==eas3l_schema::opcodes::OP_SMOOTH_UNION_N as i32)
            || matches!(e.op_type, x if x == eas3l_schema::opcodes::OP_PROFILE_LEAF as i32
            || x == eas3l_schema::opcodes::OP_PROFILE_COMBINE as i32
            || x == eas3l_schema::opcodes::OP_PROFILE_LIFT as i32)
    });
    if strict {
        validate_signed_addresses(&chain.instructions)?;
    }
    let mut instrs: Vec<Instruction> = chain
        .instructions
        .iter()
        .map(|e| {
            if strict {
                instr_entry_to_core_mode(e, true)
            } else {
                instr_entry_to_core(e)
            }
        })
        .collect();
    super::profile_tape::restore_widths(chain, &mut instrs)?;
    // The scope table IS the instruction-mirror table, slot for slot
    // (the compiler pushes both together), and keeps the scope's f64
    // precision.
    let evaluation_scopes = local_spatial
        .as_ref()
        .map_or(chain.scopes.as_slice(), |selection| {
            selection.local.scopes.as_slice()
        });
    let mirrors: Vec<PrimitiveMirror> = evaluation_scopes.iter().map(scope_to_core).collect();
    // Modifiers are unused in instruction mode (the tape drives eval).
    let evaluation_bounds = local_spatial
        .as_ref()
        .map_or(&chain.bounds, |selection| &selection.local.bounds);
    let per_eval_envelopes = if influence_enabled && !strict {
        evaluation_bounds
            .per_eval_influence
            .iter()
            .map(|entry| {
                entry.map(|aabb| {
                    eas3l_sdf::bvh::Aabb::new(aabb.min.map(f64::from), aabb.max.map(f64::from))
                })
            })
            .collect()
    } else {
        vec![None; instrs.len()]
    };
    let core = CoreEvaluator::try_new_with_instructions(prims, instrs, mirrors)
        .map_err(|e| CpuCompileError::InvalidTape(e.to_string()))?
        .with_precomputed_envelopes(per_eval_envelopes);
    let mix = select_mix_evaluation(chain, local_spatial.as_ref());
    let core = if let Some(selection) = local_spatial {
        core.try_with_query_frame(selection.query_frame)
            .map_err(|error| CpuCompileError::InvalidQueryFrame(error.to_string()))?
    } else {
        core
    };
    Ok(CompiledCpuChain {
        base: chain.base,
        evaluator: CpuEvaluator {
            inner: Arc::new(core),
            mix,
        },
        bounds,
        world_scopes: chain.scopes.clone(),
    })
}

#[cfg(test)]
mod tests;
