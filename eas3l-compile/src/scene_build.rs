//! SceneIR construction: `build_chain` (one raw chain → its compiled ChainIR,
//! bounds and output box), `build_scene`, `apply_delta` and the staged form
//! `stage_scene_delta` the renderer submits through.

use crate::{bbox, bounds, compile, curve, ir, local, profile, transform};

use crate::ir::{ChainIR, DirtyRanges, PrimIR, RawChainDelta, SceneDelta, SceneIR};
use rayon::prelude::*;

/// A DIAGNOSTIC env switch documented as `0`/`1`.
///
/// `var_os(..).is_some()` reads PRESENCE, so `CHISEL_BOUNDS_AUDIT=0` — the
/// documented way to turn a diagnostic OFF, and what chisel.env's own
/// commented lines show — turned it ON. Absent, empty and every falsey
/// spelling are off. Twin of `chis3l_renderer::shaders::diagnostic_flag`; the two
/// crates do not depend on each other.
fn diagnostic_flag(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => {
            let v = v.trim().to_ascii_lowercase();
            !v.is_empty() && !matches!(v.as_str(), "off" | "0" | "false" | "no")
        }
        Err(_) => false,
    }
}

/// Select the same expression-aware output box for both a full chain build
/// and a topology-preserving primitive patch. Keeping this decision in one
/// place prevents the fast path from drifting from the full compiler when the
/// diagnostic fallback arm is enabled.
///
/// `legacy_bbox` (the [`bbox::expand_chain_bbox`] expansion) is the
/// compatibility answer for a chain the analyzer did not prove; it runs only
/// on that arm.
pub(crate) fn active_chain_bbox(
    derived_bounds: &bounds::ChainBounds,
    legacy_bbox: impl FnOnce() -> bbox::ChainBbox,
) -> bounds::Aabb32 {
    if derived_bounds.quality == bounds::BoundQuality::ExactRules {
        let fallback =
            std::env::var_os("CHISEL_EXPR_BOUNDS").is_some_and(|v| v == std::ffi::OsStr::new("0"));
        if fallback {
            derived_bounds.fallback_output
        } else {
            derived_bounds.output
        }
    } else {
        let legacy_bbox = legacy_bbox();
        bounds::Aabb32 {
            min: legacy_bbox.min,
            max: legacy_bbox.max,
        }
    }
}

/// The structural half of [`ir::ChainIR::influence_culling_with`], on bounds
/// not yet in a chain: every primitive has a proven influence box, covering
/// each of its tape occurrences.
fn bounds_prove_every_influence(bounds: &bounds::ChainBounds, prim_count: usize) -> bool {
    bounds.quality == bounds::BoundQuality::ExactRules
        && bounds.occurrences.is_empty()
        && bounds.per_prim_influence.len() == prim_count
        && bounds.per_prim_influence.iter().all(Option::is_some)
}

/// How a chain's complete-field Arrays reach the tape.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ArrayLowering {
    /// Every copy evaluated: the exact distance field CPU clients query.
    CompleteField,
    /// Every copy, unless the copies are what the complete field cannot hold:
    /// then the fold the renderer draws. For a mesh that must be the picture
    /// (`CpuCompileOptions::match_render`).
    CompleteFieldOrRenderFold,
    /// The point fold wherever it draws the same surface (`array_route`). For the
    /// renderer, which needs the surface, at the fold's cost of one copy.
    SameSurface,
}

/// Build one `ChainIR` from a raw chain delta: resolve prims, regroup +
/// compile the tape, derive the bounds, pack curve verts. Pure: the result
/// depends on `raw` (and the documented diagnostic env switches) alone, so a
/// caller that needs ONE chain of a delta may build just that chain.
#[must_use]
pub fn build_chain(raw: &RawChainDelta) -> ChainIR {
    build_chain_lowered(raw, ArrayLowering::CompleteField)
}

/// [`build_chain`] for the renderer: same surface, with the fold where it holds.
#[must_use]
pub fn build_chain_for_render(raw: &RawChainDelta) -> ChainIR {
    build_chain_lowered(raw, ArrayLowering::SameSurface)
}

fn build_chain_lowered(raw: &RawChainDelta, lowering: ArrayLowering) -> ChainIR {
    match curve::check_chain_curves(raw, &[]) {
        Ok(checked) => build_chain_prepared(raw, &checked, None, &[], lowering),
        Err(error) => build_chain_prepared(raw, &[], Some(error.to_string()), &[], lowering),
    }
}

/// Compile a complete chain using optional immutable checked curve payloads.
/// Admission precedes compilation; refusals cannot publish a partial row set.
pub fn build_chain_with_checked_curves(
    raw: &RawChainDelta,
    cached: curve::CheckedCurveInputs<'_>,
) -> Result<ChainIR, curve::CurveCheckError> {
    build_chain_and_checked_curves(raw, cached).map(|(chain, _)| chain)
}

pub(crate) fn build_chain_and_checked_curves(
    raw: &RawChainDelta,
    cached: curve::CheckedCurveInputs<'_>,
) -> Result<(ChainIR, curve::CheckedCurveTable), curve::CurveCheckError> {
    build_chain_and_checked_sources(raw, cached, &[])
}

/// Checked profiles retain complete f64 source authority, rather than borrowed
/// bounds or unrelated payloads. Ordinary entry points pass an empty table.
pub fn build_chain_with_checked_sources(
    raw: &RawChainDelta,
    curves: curve::CheckedCurveInputs<'_>,
    profiles: profile::CheckedProfileInputs<'_>,
) -> Result<ChainIR, curve::CurveCheckError> {
    build_chain_and_checked_sources(raw, curves, profiles).map(|(chain, _)| chain)
}

pub(crate) fn build_chain_and_checked_sources(
    raw: &RawChainDelta,
    cached: curve::CheckedCurveInputs<'_>,
    profiles: profile::CheckedProfileInputs<'_>,
) -> Result<(ChainIR, curve::CheckedCurveTable), curve::CurveCheckError> {
    build_chain_and_checked_sources_lowered(raw, cached, profiles, false)
}

/// [`build_chain_and_checked_sources`]; with `match_render`, a chain whose
/// copies the complete field cannot hold takes the renderer's fold.
pub(crate) fn build_chain_and_checked_sources_lowered(
    raw: &RawChainDelta,
    cached: curve::CheckedCurveInputs<'_>,
    profiles: profile::CheckedProfileInputs<'_>,
    match_render: bool,
) -> Result<(ChainIR, curve::CheckedCurveTable), curve::CurveCheckError> {
    let checked = curve::check_chain_curves(raw, cached)?;
    let lowering = if match_render {
        ArrayLowering::CompleteFieldOrRenderFold
    } else {
        ArrayLowering::CompleteField
    };
    let chain = build_chain_prepared(raw, &checked, None, profiles, lowering);
    Ok((chain, checked))
}

/// The checked builds a renderer transaction stages.
pub(crate) fn build_chain_checked_for_render(
    raw: &RawChainDelta,
    curves: curve::CheckedCurveInputs<'_>,
    profiles: profile::CheckedProfileInputs<'_>,
) -> Result<ChainIR, curve::CurveCheckError> {
    let checked = curve::check_chain_curves(raw, curves)?;
    Ok(build_chain_prepared(
        raw,
        &checked,
        None,
        profiles,
        ArrayLowering::SameSurface,
    ))
}

fn build_chain_prepared(
    raw: &RawChainDelta,
    checked: curve::CheckedCurveInputs<'_>,
    curve_error: Option<String>,
    cached_profiles: profile::CheckedProfileInputs<'_>,
    lowering: ArrayLowering,
) -> ChainIR {
    let (prepared_profiles, mut profile_error) =
        match profile::prepare_sources(raw, cached_profiles) {
            Ok(prepared) => (prepared, None),
            Err(error) => (None, Some(error)),
        };
    let profile_mode = prepared_profiles.is_some() || profile_error.is_some();
    let source_prims = prepared_profiles
        .as_ref()
        .map_or(raw.prims.as_slice(), |p| p.prims.as_slice());
    let profile_plans = prepared_profiles
        .as_ref()
        .map_or(&[][..], |p| p.plans.as_slice());
    let profile_owner_inverses = prepared_profiles
        .as_ref()
        .map_or(&[][..], |p| p.inverses.as_slice());
    if profile_plans
        .iter()
        .flatten()
        .any(|p| p.support() == profile::ProfileSupport::Unbounded)
    {
        profile_error = Some(profile::ProfileError::new(
            "PROFILE_UNBOUNDED",
            "finite scene compilation requires explicit planar clipping",
        ));
    }
    // 1. Resolve each prim's transform / AABB / min_scale.
    let prims: Vec<PrimIR> = source_prims
        .iter()
        .enumerate()
        .map(|(index, raw_primitive)| {
            let mut primitive =
                if let Some(inverse) = profile_owner_inverses.get(index).and_then(Option::as_ref) {
                    let primitive = transform::resolve_profile_owner(raw_primitive, inverse, None);
                    if let Err(error) = profile::validate_owner_storage(&primitive) {
                        profile_error.get_or_insert(error);
                    }
                    // Rejected metadata remains the actual narrowed metadata,
                    // never a fabricated finite box or identity substitute.
                    primitive
                } else {
                    transform::resolve_prim(raw_primitive)
                };
            if curve::is_curve_primitive(raw_primitive.prim_type) {
                // Wire slots are reserved, never trusted addresses. Even a
                // rejected candidate must not retain a hostile caller's ranges.
                primitive.curve_vert_start = 0;
                primitive.curve_vert_count = 0;
            }
            primitive
        })
        .collect();

    // 2. RE-DERIVE the per-prim ranges (group-by-source) before compiling, so
    //    ranges↔modifiers stay consistent regardless of what the marshal sent.
    //    NO topo sort: `emit_object` resolves cross-prim dependencies by
    //    recursing into each boolean's target subtree, and grouping by source
    //    preserves each prim's WITHIN-STACK modifier order — which is the
    //    user's boolean order and must never change. The old Kahn re-sort here
    //    was a flat-tape (v3 stack VM) relic: on the grouped-by-source array
    //    Python marshals, it hoisted a host's independent booleans ABOVE a
    //    sibling union whose target chain has its own booleans, so a subtract
    //    BELOW the union carved only the root prim and the union re-filled it
    //    (see tests/nested_chain_oracle.rs::sibling_subtract_below_nested_union).
    //
    // A chain whose complete-field Arrays all draw the same surface through the
    // point fold can take the fold (`array_route`), at about the cost of one copy.
    // The renderer takes it wherever it holds. Every other client keeps every
    // copy. A client that meshes the picture (`match_render`) also takes the
    // renderer's fold where the copies are what the complete field cannot hold
    // (a blended Array of more copies than one join reads, or copies that
    // overflow the registers or the instruction cap), so its mesh never differs
    // from the picture. Walls the copies do not make stay refusals: the
    // primitive wall, and a fold that repeats nothing (a lone Line copy)
    // standing in for a tape over another cap.
    let route = || {
        if profile_mode {
            None
        } else {
            crate::array_route::route(&prims, &raw.modifiers)
        }
    };
    let repeats = |route: &crate::array_route::FoldRoute| {
        prims.len() <= eas3l_schema::limits::MAX_PRIMITIVES
            && route
                .tape
                .instructions
                .iter()
                .any(|ins| ins.op_type == eas3l_schema::opcodes::Opcode::Array as i32)
    };
    let routed = if lowering == ArrayLowering::SameSurface {
        route()
    } else {
        None
    };
    // compile.rs also DERIVES the canonical scope table from the
    // modifiers (kind + array_smooth + geometry), so we no longer trust the
    // Python-marshalled `raw.scopes` — Rust owns the scope table, which is
    // what let the v3 Python compiler / the marshalled scopes section retire.
    let (modifiers, modifier_ranges, compiled, fold_routed) = match routed {
        Some(route) => (route.modifiers, route.ranges, Ok(route.tape), true),
        None => {
            let (mut modifiers, modifier_ranges) =
                compile::modifier_ranges(&raw.modifiers, prims.len());
            let compiled = if profile_error.is_none() {
                compile::compile_instructions_with_profiles(
                    prims.len() as i32,
                    &mut modifiers,
                    &modifier_ranges,
                    profile_plans,
                )
            } else {
                Err(profile_error.clone().unwrap())
            };
            let refused = matches!(&compiled, Ok(tape) if tape.truncated);
            match (lowering, refused) {
                (ArrayLowering::CompleteFieldOrRenderFold, true) => match route().filter(repeats) {
                    Some(route) => (route.modifiers, route.ranges, Ok(route.tape), true),
                    None => (modifiers, modifier_ranges, compiled, false),
                },
                _ => (modifiers, modifier_ranges, compiled, false),
            }
        }
    };
    let compiled = match compiled {
        Ok(compiled) => compiled,
        Err(error) => {
            profile_error = Some(error);
            compile::CompiledTape {
                has_taper: false,
                instructions: vec![],
                output_kind: ir::CompiledOutputKind::Field,
                profile_combine_bindings: vec![],
                mirrors: vec![],
                scopes: vec![],
                truncated: false,
                reg_peak: 0,
                pt_peak: 1,
            }
        }
    };
    let compile::CompiledTape {
        has_taper,
        mut instructions,
        output_kind,
        profile_combine_bindings,
        mirrors: mut mirror_slots,
        mut scopes,
        mut truncated,
        reg_peak,
        pt_peak,
    } = compiled;
    // Raw grouping intentionally drops invalid legacy source indices. A new
    // FieldArray may not disappear through that compatibility behavior.
    let field_array = !fold_routed
        && raw
            .modifiers
            .iter()
            .any(|m| m.modifier_type == eas3l_schema::modifiers::MOD_FIELD_ARRAY as i32);
    truncated |= raw.modifiers.iter().any(|m| {
        m.modifier_type == eas3l_schema::modifiers::MOD_FIELD_ARRAY as i32
            && (m.source_idx < 0 || m.source_idx as usize >= prims.len())
    });
    if has_taper {
        truncated |= !crate::taper::resolve_taper_bounds(
            &prims,
            &instructions,
            &mut mirror_slots,
            &mut scopes,
        );
        if !truncated {
            crate::taper::lower_box_rounding(&prims, &mut instructions, &mirror_slots);
        }
    }
    // The compiler sees no geometry; the prims are resolved here. Tell each
    // array fold how far its content reaches, so the VMs can tell which
    // copies matter at a point (see `array_reach`).
    if !field_array && !profile_mode {
        crate::array_reach::stamp_array_reach(&prims, &scopes, &mut instructions);
    }
    // Likewise each Twist and Bend learns how far its content reaches from its
    // axis: their step factor depends on it (see `deform_reach`).
    crate::deform_reach::stamp_deform_reach(&prims, &scopes, &mirror_slots, &mut instructions);

    // 3. Expression-aware bounds are derived from the canonical tape.
    let derived_bounds = bounds::analyze_bounds(&prims, &instructions, &scopes);
    if (field_array || profile_mode)
        && output_kind != ir::CompiledOutputKind::KnownEmpty
        && (truncated
            || (profile_error.is_none()
                && derived_bounds.quality != bounds::BoundQuality::ExactRules))
    {
        truncated = true;
        instructions.clear();
        mirror_slots.clear();
        scopes.clear();
    }

    // A cutter that carries an Array or a Mirror takes the per-point skip a
    // bare cutter already has (`cutter_scope`). Only where the bounds prove
    // every primitive's influence: the skip tests the point against that box,
    // and a legacy box holds one copy. The bounds read a scope as the push it
    // replaces, so they stand as derived.
    if output_kind == ir::CompiledOutputKind::Field
        && !field_array
        && !profile_mode
        && !truncated
        && bounds_prove_every_influence(&derived_bounds, prims.len())
        && crate::cutter_scope::array_cutter_scope_allowed()
    {
        crate::cutter_scope::bracket_replicated_cutters(&mut instructions, prims.len());
    }

    // 4. The legacy expansion stays as the unproven-chain fallback and the
    //    audit telemetry's comparison column; it runs only for those.
    let legacy_bbox = || bbox::expand_chain_bbox(&prims, &modifiers, &scopes);
    if diagnostic_flag("CHISEL_BOUNDS_AUDIT") {
        let cb = legacy_bbox();
        let influence = derived_bounds
            .per_prim_influence
            .iter()
            .flatten()
            .copied()
            .reduce(bounds::Aabb32::union);
        eprintln!(
            "[Chisel.bounds] base={} old={:?}..{:?} core={:?}..{:?} \
             output={:?}..{:?} fallback={:?}..{:?} influence={influence:?} \
             fidelity_min={} output_deficit={} influence_deficit={} \
             output_terms={} influence_terms={} quality={:?} reason={:?}",
            raw.base.0,
            cb.min,
            cb.max,
            derived_bounds.core.min,
            derived_bounds.core.max,
            derived_bounds.output.min,
            derived_bounds.output.max,
            derived_bounds.fallback_output.min,
            derived_bounds.fallback_output.max,
            derived_bounds.stats.min_fidelity,
            derived_bounds.stats.max_output_deficit,
            derived_bounds.stats.max_influence_deficit,
            derived_bounds.stats.output_terms,
            derived_bounds.stats.influence_terms,
            derived_bounds.quality,
            derived_bounds.stats.invalid_reason,
        );
    }
    let active_bbox = if output_kind == ir::CompiledOutputKind::KnownEmpty
        || profile_error.is_some()
        || ((field_array || profile_mode) && truncated)
    {
        // Refused candidates retain their source IR but cannot expose a
        // partially compiled tape or borrow sequential legacy scope bounds.
        bounds::Aabb32::default()
    } else {
        active_chain_bbox(&derived_bounds, legacy_bbox)
    };

    // 5. Every occurrence has already been completely packed or admitted.
    // The compiler owns offsets and the row-dependent primitive finalization;
    // cached source rows never carry chain-global addresses.
    let mut prims = prims;
    let mut curve_verts: Vec<ir::CurveVert> = Vec::new();
    for (pi, payload) in checked.iter().enumerate() {
        let Some(payload) = payload else { continue };
        let rp = &raw.prims[pi];
        let rows = payload.gpu_rows();
        if rows.is_empty() {
            prims[pi].curve_vert_start = 0;
            prims[pi].curve_vert_count = 0;
            continue;
        }
        let start = curve_verts.len() as u32;
        if rp.prim_type == eas3l_schema::primitives::PRIM_CURVE_RAIL && prims[pi].rounding > 0.0 {
            // The prim's rounding rounds the rims of a rail's two
            // flat ends (the kernel's extrude tail): held to what
            // the thinner end can take, 0 on a loop.
            let wide: Vec<[f64; 4]> = rows.iter().map(|row| row.map(f64::from)).collect();
            prims[pi].rounding = curve::rail_end_rounding(
                f64::from(prims[pi].rounding),
                f64::from(rp.shape_param),
                &wide,
            ) as f32;
        }
        if rp.prim_type == eas3l_schema::primitives::PRIM_CURVE_REVOLVE {
            // A revolve's `chamfer_smooth` is its NOTCH rounding, and
            // the build's alone to give: whatever the wire carried
            // there is another shape's setting.
            prims[pi].chamfer_smooth = 0.0;
            if prims[pi].rounding > 0.0 {
                // The prim's rounding is the revolve's SIDE rounding
                // (the kernel rounds the edges of a partial turn's
                // cut by it): held to the largest ball that fits the
                // slice, so that no setting takes the solid away.
                // Past half a turn the same radius fillets the notch
                // the two cut faces meet in, where the solid holds
                // its axis and so has that edge.
                let wide: Vec<[f64; 4]> = rows.iter().map(|row| row.map(f64::from)).collect();
                let angle = f64::from(rp.shape_param);
                let held =
                    curve::revolve_side_rounding(f64::from(prims[pi].rounding), angle, &wide);
                prims[pi].rounding = held as f32;
                prims[pi].chamfer_smooth = curve::revolve_notch_rounding(held, angle, &wide) as f32;
            }
        }
        let count = rows.len() as u32;
        curve_verts.extend(rows.iter().map(|row| ir::CurveVert { data: *row }));
        prims[pi].curve_vert_start = start;
        prims[pi].curve_vert_count = count;
    }

    // LOCAL migration shadow. The source build stays WORLD-active;
    // consumers may explicitly promote the complete local representation via
    // local::activate_local_geometry before publishing it.
    let local_shadow = if output_kind == ir::CompiledOutputKind::KnownEmpty
        || profile_error.is_some()
        || truncated
    {
        None
    } else {
        Some(local::build_local_shadow_with_profiles(
            raw,
            source_prims,
            &prims,
            &mirror_slots,
            &scopes,
            &instructions,
            profile_owner_inverses,
        ))
    };

    ChainIR {
        base: raw.base,
        kind: raw.kind,
        prims,
        modifiers,
        // The recomputed ranges (consistent with the regrouped `modifiers`
        // above), NOT raw.modifier_ranges — resident_delta.rs reads
        // ChainIR.modifier_ranges per prim, so a stale pair would mis-slot the
        // live render commit exactly as the compile desync did.
        modifier_ranges,
        instructions,
        output_kind,
        profile_plans: profile_plans.to_vec(),
        profile_owner_inverses: profile_owner_inverses.to_vec(),
        profile_combine_bindings,
        profile_error,
        mirror_slots,
        scopes,
        // Compatibility aliases during the migration: source-built chains
        // expose the selected proven output bound, never the known-unsound
        // legacy expansion. Manual test fixtures retain their explicit fields.
        bbox_min: active_bbox.min,
        bbox_max: active_bbox.max,
        bounds: derived_bounds,
        curve_verts,
        object_names: raw.object_names.clone(),
        content_hash: raw.content_hash,
        mix: raw.mix.clone(),
        // A2 fail-loud: carried so the PyO3 boundary can refuse the chain
        // (a truncated tape computes a different field than the scene).
        truncated,
        curve_error,
        // C3 register ladder: the compiler's exact VM scratch demand (NOT
        // re-derived) — the renderer maxes these over resident chains to
        // resolve the smallest byte-identical register-rung pipeline.
        reg_peak,
        pt_peak,
        local_shadow,
    }
}

/// Build every raw chain, in order. Several chains fan out over the rayon
/// pool; exactly one builds on the CALLING thread. Blender's main thread is
/// not a pool worker: a job it hands the pool is injected behind whatever the
/// pool is already running (the proxy mesher, Convert and the mesh-SDF bake
/// share the global pool) while the caller blocks on a latch, and a
/// single-chain edit has no parallelism to pay that back. (rayon 1.11 already
/// runs a one-element `par_iter` inline because its splitter refuses to split
/// one item; that is an implementation detail, so the match makes it a
/// guarantee — `tests/one_chain_build.rs` pins it against a saturated pool.)
fn build_chains<R>(raws: &[R]) -> Vec<ChainIR>
where
    R: std::borrow::Borrow<RawChainDelta> + Sync,
{
    match raws {
        [raw] => vec![build_chain_for_render(raw.borrow())],
        _ => raws
            .par_iter()
            .map(|raw| build_chain_for_render(raw.borrow()))
            .collect(),
    }
}

/// Full build (full-resync path). rayon-parallel over
/// chains (see `build_chains`). Returns a fresh `SceneIR`. `delta.removed` is
/// ignored on a full build (everything is rebuilt from `delta.dirty`).
#[must_use]
pub fn build_scene(delta: &SceneDelta) -> SceneIR {
    let chains = build_chains(&delta.dirty);
    let mut ir = SceneIR::default();
    ir.epoch = 1;
    for chain in chains {
        let slot = ir.alloc_slot(chain.base);
        ir.put(slot, chain);
    }
    ir
}

/// Delta-patch the resident IR in place (incremental delta path). Re-runs the
/// pipeline ONLY for `delta.dirty` chains whose `content_hash` changed; drops
/// `delta.removed`. Returns the chain slots whose ranges changed. Bumps epoch.
///
/// On `delta.full_resync` the caller should prefer `build_scene`; this still
/// honors it by rebuilding every dirty chain unconditionally.
pub fn apply_delta(ir: &mut SceneIR, delta: &SceneDelta) -> DirtyRanges {
    ir.epoch += 1;

    // Removals first (free the slots; a re-add in this same delta reuses one).
    for &id in &delta.removed {
        ir.remove(id);
    }

    // Which dirty chains actually need a rebuild (content_hash changed or new).
    // Build the rebuilt chains (in parallel when there are several), then
    // commit serially (slot alloc mutates the index map).
    let to_build: Vec<&RawChainDelta> = delta
        .dirty
        .iter()
        .filter(|raw| {
            if delta.full_resync {
                return true;
            }
            match ir.chain(raw.base) {
                // content_hash 0 = "unknown" (the live marshal sends 0: a
                // chain-faithful hash would have to cover member transforms,
                // modifier params AND external mirror-origin frames — an
                // under-covering hash silently skips a real edit, which is a
                // stale render). 0 therefore NEVER skips; only a real,
                // matching nonzero hash does.
                Some(existing) => {
                    raw.content_hash == 0 || existing.content_hash != raw.content_hash
                }
                None => true,
            }
        })
        .collect();

    let rebuilt = build_chains(&to_build);

    let mut dirty_slots: Vec<usize> = Vec::with_capacity(rebuilt.len());
    for chain in rebuilt {
        let base = chain.base;
        let slot = ir.alloc_slot(base);
        ir.put(slot, chain);
        dirty_slots.push(slot);
    }

    DirtyRanges {
        chains: dirty_slots,
    }
}

/// Build a candidate resident scene without mutating the currently published
/// [`SceneIR`]. The caller may validate the returned candidate (for example,
/// checking per-chain caps and tape truncation) and install it only after every
/// check succeeds.
///
/// An incremental delta clones the current scene and applies the existing
/// stable-slot/free-list patch semantics to that clone. A first build or a
/// `full_resync` starts from a fresh scene, matching the renderer's established
/// full-build path. Every populated slot is dirty after a fresh build; on an
/// incremental build the returned ranges are exactly those from
/// [`apply_delta`].
#[must_use]
pub fn stage_scene_delta(current: Option<&SceneIR>, delta: &SceneDelta) -> (SceneIR, DirtyRanges) {
    match current {
        Some(current) if !delta.full_resync => {
            let mut candidate = current.clone();
            let dirty = apply_delta(&mut candidate, delta);
            (candidate, dirty)
        }
        _ => {
            let candidate = build_scene(delta);
            let dirty = DirtyRanges {
                chains: candidate
                    .chains
                    .iter()
                    .enumerate()
                    .filter_map(|(slot, chain)| (!chain.prims.is_empty()).then_some(slot))
                    .collect(),
            };
            (candidate, dirty)
        }
    }
}

/// Stage complete source payloads aligned with the dirty-chain order, retaining
/// the ordinary epoch, stable-slot and content-hash semantics. An unchanged
/// chain still validates supplied certificates, but never packs skipped raw
/// curves merely to check an unused payload.
pub fn stage_scene_delta_with_checked_curves(
    current: Option<&SceneIR>,
    delta: &SceneDelta,
    checked: &[curve::CheckedCurveTable],
) -> Result<(SceneIR, DirtyRanges), curve::CurveCheckError> {
    if checked.len() != delta.dirty.len() {
        return Err(curve::CurveCheckError::CacheMismatch(format!(
            "{} checked chain tables for {} dirty chains",
            checked.len(),
            delta.dirty.len()
        )));
    }
    stage_checked_scene(
        current,
        delta,
        checked,
        |raw, curves| build_chain_checked_for_render(raw, curves, &[]),
        |raw, curves| validate_skipped_curve_inputs(raw, curves),
    )
}

/// Shared stable-slot transaction mechanics. Source-family entry points own
/// their validation and cache tables; no renderer or transport state is used.
pub(crate) fn stage_checked_scene<T: Sync, E: Send>(
    current: Option<&SceneIR>,
    delta: &SceneDelta,
    checked: &[T],
    build: impl Fn(&RawChainDelta, &T) -> Result<ChainIR, E> + Sync,
    validate_skipped: impl Fn(&RawChainDelta, &T) -> Result<(), E>,
) -> Result<(SceneIR, DirtyRanges), E> {
    debug_assert_eq!(checked.len(), delta.dirty.len());
    let fresh = current.is_none() || delta.full_resync;
    let mut candidate = match current {
        Some(current) if !fresh => current.clone(),
        _ => SceneIR::default(),
    };
    candidate.epoch = if fresh { 1 } else { candidate.epoch + 1 };
    if !fresh {
        for &base in &delta.removed {
            candidate.remove(base);
        }
    }
    let mut to_build = Vec::new();
    for (raw, sources) in delta.dirty.iter().zip(checked) {
        let rebuild = fresh
            || candidate.chain(raw.base).is_none_or(|chain| {
                raw.content_hash == 0 || chain.content_hash != raw.content_hash
            });
        if rebuild {
            to_build.push((raw, sources));
        } else {
            validate_skipped(raw, sources)?;
        }
    }
    let rebuilt: Result<Vec<ChainIR>, E> = match to_build.as_slice() {
        [(raw, sources)] => build(raw, sources).map(|chain| vec![chain]),
        _ => to_build
            .par_iter()
            .map(|(raw, sources)| build(raw, sources))
            .collect(),
    };
    let rebuilt = rebuilt?;
    let mut dirty_slots = Vec::with_capacity(rebuilt.len());
    for chain in rebuilt {
        let slot = candidate.alloc_slot(chain.base);
        candidate.put(slot, chain);
        dirty_slots.push(slot);
    }
    if fresh {
        // Duplicate base upserts remain last-wins; a fresh scene exposes each
        // final populated slot once, exactly like ordinary full staging.
        dirty_slots = candidate
            .chains
            .iter()
            .enumerate()
            .filter_map(|(slot, chain)| (!chain.prims.is_empty()).then_some(slot))
            .collect();
    }
    Ok((
        candidate,
        DirtyRanges {
            chains: dirty_slots,
        },
    ))
}

pub(crate) fn validate_skipped_curve_inputs(
    raw: &RawChainDelta,
    checked: curve::CheckedCurveInputs<'_>,
) -> Result<(), curve::CurveCheckError> {
    if checked.len() > raw.prims.len() {
        return Err(curve::CurveCheckError::CacheMismatch(
            "checked curve table exceeds skipped primitive count".into(),
        ));
    }
    if !checked.iter().any(Option::is_some) {
        return Ok(());
    }
    let mut next_spline = 0usize;
    for (index, primitive) in raw.prims.iter().enumerate() {
        let payload = checked.get(index).and_then(Option::as_ref);
        if !curve::is_curve_primitive(primitive.prim_type) {
            if payload.is_some() {
                return Err(curve::CurveCheckError::CacheMismatch(
                    "checked curve payload is attached to a non-curve skipped occurrence".into(),
                )
                .at(index, primitive.obj.0));
            }
            continue;
        }
        let spline = raw.curve_splines.get(next_spline).ok_or_else(|| {
            curve::CurveCheckError::InvalidInput(
                "skipped curve occurrence has no matching spline".into(),
            )
            .at(index, primitive.obj.0)
        })?;
        next_spline += 1;
        if let Some(payload) = payload {
            payload
                .validate_context(primitive, spline)
                .map_err(|error| error.at(index, primitive.obj.0))?;
        }
    }
    if next_spline != raw.curve_splines.len() {
        return Err(curve::CurveCheckError::InvalidInput(
            "skipped chain has unmatched spline records".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod lattice_bbox_tests;
