//! The register-VM body — `run_vm`, the f64 CPU byte-mirror of
//! `texture_helpers/vm.wgsl::vmWalk`.
//!
//! Extracted verbatim from `evaluator/mod.rs` when `run_vm` reached 800 lines:
//! a WHOLE-BODY move, not a decomposition.
//!
//! **Do not split the arms.** The 730-line `match ins.op` dispatch mutates 11
//! shared locals across 19 arms and is monomorphised over `const SHADE: bool`,
//! so extracting arms means threading those mutables through a signature. More
//! importantly the GPU side (`vmWalk`) is itself ONE function, and the
//! one-function-to-one-function correspondence is what makes
//! `renderer/tests/vm_parity.rs` auditable by reading. Keep both shapes matched.
//!
//! No inline test targets `run_vm` directly — its coverage is the public
//! evaluator API in `mod.rs`'s test module plus the per-opcode `vm_parity`
//! battery in the renderer crate — so no tests moved with it.

use super::checked::{selector, TapeError};
use super::checked_vm::{CheckedVm, LegacyVm, VmPolicy};
use super::*;

impl SDFEvaluator {
    /// Re-read the public primitive table for each owning operation. No
    /// payload pointer is cached across user mutations between queries.
    fn profile_query(
        &self,
        owner: usize,
        point: [f64; 3],
        at: usize,
    ) -> Result<(&Primitive, &crate::field2::ProfilePayload, [f64; 3]), TapeError> {
        let primitive = self
            .primitives
            .get(owner)
            .ok_or_else(|| TapeError::invalid(at, "profile owner is out of range"))?;
        if primitive.prim_type != PRIM_PROFILE {
            return Err(TapeError::invalid(
                at,
                "profile instruction owner is not PRIM_PROFILE",
            ));
        }
        let payload = primitive
            .profile_payload
            .as_deref()
            .ok_or_else(|| TapeError::invalid(at, "profile owner has no numeric payload"))?;
        let local = self.transform_to_local(point, owner);
        if local.iter().any(|v| !v.is_finite()) {
            return Err(TapeError::numeric(
                at,
                "profile owner coordinates are not representable",
            ));
        }
        Ok((primitive, payload, local))
    }

    /// The instruction VM body, parameterized over which tape to run and
    /// whether to apply envelope culling at each `OP_EVAL_PRIM`.
    /// `tape == &self.instructions` + `use_envelope_cull == true` reproduces
    /// the canonical path; a simplified tape passes the tape and `false`.
    /// `SHADE` selects the lockstep colour walk (the f64 byte-mirror of the
    /// GPU `vmWalk(VM_SHADE)`): when `true` the parallel colour/blend stacks
    /// are maintained and `.1` holds the surface colour; when `false` the
    /// colour arms + stacks are DCE'd by monomorphisation, so the distance
    /// result (`.0`) + cost are byte-identical to the pre-colour VM (this is
    /// the Rust analogue of the GPU's compile-time `VM_MODE` DCE — vm_parity
    /// DISTANCE/OWNER stay green). `prim_colors`/`prim_blends` are the per-prim
    /// RGB + colour-blend reach (the GPU's vmColorTable / vmBlendTable);
    /// ignored when `SHADE == false`.
    #[inline]
    pub(super) fn run_vm<const SHADE: bool>(
        &self,
        tape: &[Instruction],
        use_envelope_cull: bool,
        point: [f64; 3],
        prim_colors: &[[f32; 3]],
        prim_blends: &[f32],
    ) -> (f64, [f32; 3]) {
        self.run_vm_impl::<SHADE, LegacyVm>(
            tape,
            use_envelope_cull,
            point,
            prim_colors,
            prim_blends,
        )
    }

    pub(super) fn run_vm_checked<const SHADE: bool>(
        &self,
        tape: &[Instruction],
        point: [f64; 3],
        prim_colors: &[[f32; 3]],
        prim_blends: &[f32],
    ) -> Result<(f64, [f32; 3]), TapeError> {
        if self.primitives.len() != self.admitted_primitives {
            return Err(TapeError::invalid(
                0,
                "primitive table length changed after tape admission",
            ));
        }
        if point.iter().any(|v| !v.is_finite()) {
            return Err(TapeError::numeric(0, "query point is not finite"));
        }
        self.run_vm_impl::<SHADE, CheckedVm>(tape, false, point, prim_colors, prim_blends)
    }

    #[inline]
    fn run_vm_impl<const SHADE: bool, M: VmPolicy>(
        &self,
        tape: &[Instruction],
        use_envelope_cull: bool,
        point: [f64; 3],
        prim_colors: &[[f32; 3]],
        prim_blends: &[f32],
    ) -> M::Output {
        // Register files: each value-producing op writes
        // `reg[ins.dst]`; combines read `reg[ins.src_a]` / `reg[ins.src_b]`.
        // The Sethi-Ullman compiler bounds the live peak to the Strahler
        // number, so MAX_EVAL_REGISTERS slots never overflow for a legal chain.
        let mut sdf_reg = [0.0f64; MAX_EVAL_REGISTERS];
        // CPU distances stay RAW (the mesher wants the authored field rather
        // than the marcher's safe underestimate), but a live lattice Newton
        // residual must use the same point/register Lipschitz bookkeeping as
        // WGSL so both VMs preserve the same zero surface. See the epilogue.
        let mut w_reg = [1.0f64; MAX_EVAL_REGISTERS];
        // The point stack stays a STACK — folded only by real scopes
        // (mirror/array/twist/bend) + the BOOL_SCOPE bracket, so its depth
        // tracks scope nesting, not boolean nesting.
        let mut pt_stack = [[0.0f64; 3]; MAX_POINT_STACK];
        let mut pt_w_stack = [1.0f64; MAX_POINT_STACK];
        let mut pt_top: usize = 0;
        pt_stack[0] = point;
        // The register the most recent value-producing op wrote — the chain
        // root's value (the last combine) lands here, which the epilogue reads
        // (the root is NOT necessarily reg[0] once Sethi-Ullman emits a heavier
        // target subtree before its source). `produced` gates the empty-tape
        // fallback.
        let mut result_reg: usize = 0;
        let mut produced = false;
        // Summed FFD Newton residuals of every lattice warp this walk
        // crossed, weighted by the point factor accumulated ABOVE each op —
        // converted back to raw-distance scale once at the epilogue.
        let mut warp_bias: f64 = 0.0;
        let mut frame = M::State::default();

        // SHADE-only lockstep colour + blend register files (parallel to
        // sdf_reg). Never read when SHADE == false → the distance
        // monomorphisation DCEs these arrays and the closures below.
        let mut c_reg = [[0.8f32; 3]; MAX_EVAL_REGISTERS];
        let mut k_reg = [0.0f32; MAX_EVAL_REGISTERS];
        let get_prim_color =
            |idx: usize| -> [f32; 3] { prim_colors.get(idx).copied().unwrap_or([0.8, 0.8, 0.8]) };
        let get_prim_blend = |idx: usize| -> f32 { prim_blends.get(idx).copied().unwrap_or(0.0) };

        // Array neighbour state: the other copies an array fold listed, kept
        // until the next OP_EVAL_PRIM merges the ones that matter with the
        // nearest copy SYMMETRICALLY (`domain_ops::array`) — a candidate set
        // that changed at a cell bisector would tear the field there.
        let mut arr = ArrayNeighbors::none();

        let instr_len = tape.len();
        let mut i: usize = 0;
        while i < instr_len {
            let ins = &tape[i];
            match ins.op {
                OP_PROFILE_LEAF => {
                    if !M::CHECKED {
                        return M::fail(TapeError::unsupported(
                            i,
                            "profile instructions require checked admission",
                        ));
                    }
                    let (_, payload, local) = match self.profile_query(ins.idx, pt_stack[pt_top], i)
                    {
                        Ok(value) => value,
                        Err(error) => return M::fail(error),
                    };
                    let Some(leaf) = payload.leaf(ins.pad0) else {
                        return M::fail(TapeError::invalid(
                            i,
                            "profile leaf index is out of range",
                        ));
                    };
                    if leaf.is_known_empty() {
                        return M::fail(TapeError::invalid(
                            i,
                            "known-empty profile leaves must be reduced before emission",
                        ));
                    }
                    let value = match leaf.evaluate(payload.lift().plane_point(local)) {
                        Ok(value) => value,
                        Err(error) => {
                            return M::fail(TapeError::numeric(i, format!("planar leaf: {error}")))
                        }
                    };
                    sdf_reg[ins.dst] = value;
                    w_reg[ins.dst] = pt_w_stack[pt_top];
                    result_reg = ins.dst;
                    produced = true;
                }
                OP_PROFILE_COMBINE => {
                    if !M::CHECKED {
                        return M::fail(TapeError::unsupported(
                            i,
                            "profile instructions require checked admission",
                        ));
                    }
                    let a = sdf_reg[ins.src_a];
                    let b = sdf_reg[ins.src_b];
                    if !a.is_finite() || !b.is_finite() {
                        return M::fail(TapeError::numeric(
                            i,
                            "planar combine input is not finite",
                        ));
                    }
                    let kind = match ins.idx {
                        0 => crate::field2::Boolean2::Union,
                        1 => crate::field2::Boolean2::Difference,
                        2 => crate::field2::Boolean2::Intersection,
                        3 => crate::field2::Boolean2::SmoothUnion,
                        4 => crate::field2::Boolean2::SmoothDifference,
                        5 => crate::field2::Boolean2::SmoothIntersection,
                        _ => return M::fail(TapeError::invalid(i, "invalid planar Boolean kind")),
                    };
                    let value = crate::field2::combine(kind, a, b, ins.blend);
                    sdf_reg[ins.dst] = value;
                    w_reg[ins.dst] = w_reg[ins.src_a].min(w_reg[ins.src_b]);
                    result_reg = ins.dst;
                    produced = true;
                }
                OP_PROFILE_LIFT => {
                    if !M::CHECKED {
                        return M::fail(TapeError::unsupported(
                            i,
                            "profile instructions require checked admission",
                        ));
                    }
                    let (primitive, payload, local) =
                        match self.profile_query(ins.idx, pt_stack[pt_top], i) {
                            Ok(value) => value,
                            Err(error) => return M::fail(error),
                        };
                    let phi = sdf_reg[ins.src_a];
                    if !phi.is_finite()
                        || !primitive.min_scale.is_finite()
                        || primitive.min_scale <= 0.0
                    {
                        return M::fail(TapeError::numeric(
                            i,
                            "profile Phi or scale is not finite and valid",
                        ));
                    }
                    let value = payload.lift().evaluate(phi, local);
                    if !value.is_finite() {
                        return M::fail(TapeError::numeric(i, "profile lift is not representable"));
                    }
                    sdf_reg[ins.dst] = value * primitive.min_scale;
                    w_reg[ins.dst] = pt_w_stack[pt_top];
                    if SHADE {
                        c_reg[ins.dst] = get_prim_color(ins.idx);
                        k_reg[ins.dst] = get_prim_blend(ins.idx);
                    }
                    result_reg = ins.dst;
                    produced = true;
                }
                OP_FRAME_ENTER => {
                    let next = pt_top + 1;
                    if let Err(issue) = M::save(&mut frame, next, warp_bias, i) {
                        return M::fail(issue);
                    }
                    let slot = &self.instruction_mirrors[ins.idx];
                    let relative: [f64; 3] =
                        std::array::from_fn(|k| pt_stack[pt_top][k] - slot.origin[k]);
                    pt_stack[next] = slot
                        .axes
                        .map(|axis| (0..3).map(|k| axis[k] * relative[k]).sum());
                    pt_w_stack[next] = 1.0;
                    pt_top = next;
                    warp_bias = 0.0;
                }
                OP_FRAME_EXIT => {
                    if !M::CHECKED {
                        return M::fail(TapeError::unsupported(
                            i,
                            "frame exit requires checked tape",
                        ));
                    }
                    let raw = sdf_reg[ins.src_a];
                    let w = w_reg[ins.src_a];
                    if !w.is_finite() || w <= 0.0 || !warp_bias.is_finite() {
                        return M::fail(TapeError::numeric(
                            i,
                            "child factor or residual is not representable",
                        ));
                    }
                    let value = if warp_bias == 0.0 {
                        raw
                    } else {
                        raw - warp_bias / w
                    };
                    let factor = pt_w_stack[pt_top - 1] * w;
                    if !value.is_finite() || !factor.is_finite() || factor <= 0.0 {
                        return M::fail(TapeError::numeric(
                            i,
                            "child correction or propagated factor overflowed/underflowed",
                        ));
                    }
                    warp_bias = M::restore(&frame, pt_top);
                    pt_top -= 1;
                    sdf_reg[ins.dst] = value;
                    w_reg[ins.dst] = factor;
                    if SHADE {
                        c_reg[ins.dst] = c_reg[ins.src_a];
                        k_reg[ins.dst] = k_reg[ins.src_a];
                    }
                    result_reg = ins.dst;
                    produced = true;
                }
                OP_SMOOTH_UNION_N => {
                    if !M::CHECKED {
                        return M::fail(TapeError::unsupported(
                            i,
                            "N-way merge requires checked tape",
                        ));
                    }
                    let mut values = [0.0; MAX_EVAL_REGISTERS];
                    let mut factor = f64::INFINITY;
                    for (n, value) in values.iter_mut().enumerate().take(ins.idx) {
                        let source = selector(ins, n);
                        *value = sdf_reg[source];
                        factor = factor.min(w_reg[source]);
                    }
                    let values = &values[..ins.idx];
                    let value;
                    if SHADE {
                        let projection = crate::booleans::op_smooth_union_n_encoded_weights(
                            values,
                            ins.blend as f32,
                        );
                        value = projection.value;
                        let mut reach = 0.0f32;
                        let mut color = [0.0f64; 3];
                        let mut single = None;
                        for n in 0..ins.idx {
                            let source = selector(ins, n);
                            reach = reach.max(k_reg[source]);
                            let weight = projection.weights[n];
                            if weight > 0.0 {
                                if projection.active <= 1 {
                                    single = Some(c_reg[source]);
                                } else {
                                    for (out, c) in color.iter_mut().zip(c_reg[source]) {
                                        *out += weight * f64::from(c);
                                    }
                                }
                            }
                        }
                        c_reg[ins.dst] = single.unwrap_or_else(|| color.map(|v| v as f32));
                        k_reg[ins.dst] = reach;
                    } else {
                        value =
                            crate::booleans::op_smooth_union_n_encoded(values, ins.blend as f32);
                    }
                    sdf_reg[ins.dst] = value;
                    w_reg[ins.dst] = factor;
                    result_reg = ins.dst;
                    produced = true;
                }
                OP_BOOL_SCOPE => {
                    // Short-circuit scope for subtract on leaf targets.
                    // The distance check alone is NOT sufficient: at points
                    // outside the source but inside the target, the true
                    // result max(a, -b) is larger than `a`, so returning
                    // just `a` underestimates the SDF and breaks meshing
                    // (holes / spurious refinement).  Mirror the WGSL
                    // shader (texture_helpers/): only skip when the
                    // query point is also outside the target primitive's
                    // padded LOCAL bbox.
                    // The source distance is read from the EXPLICIT register
                    // `src_a` (explicit register field) — NOT the stack top.
                    let mut can_skip = false;
                    {
                        let a = sdf_reg[ins.src_a];
                        let threshold = ins.blend + 2.0 * ins.smooth;
                        if a > threshold && a > 0.0 {
                            let target_idx = ins.pad0;
                            if let Some(target) = self.primitives.get(target_idx) {
                                let pad = if self.prim_bboxes_preinflated {
                                    0.0
                                } else {
                                    threshold
                                };
                                let cp = pt_stack[pt_top];
                                let outside_bbox = cp[0] < target.bbox_min[0] - pad
                                    || cp[1] < target.bbox_min[1] - pad
                                    || cp[2] < target.bbox_min[2] - pad
                                    || cp[0] > target.bbox_max[0] + pad
                                    || cp[1] > target.bbox_max[1] + pad
                                    || cp[2] > target.bbox_max[2] + pad;
                                can_skip = outside_bbox;
                            }
                        }
                    }
                    if can_skip {
                        i += ins.idx; // skip past target eval scope
                    } else {
                        // Fall through: behave exactly like OP_PUSH_POINT
                        if pt_top < MAX_POINT_STACK - 1 {
                            pt_stack[pt_top + 1] = pt_stack[pt_top];
                            pt_w_stack[pt_top + 1] = pt_w_stack[pt_top];
                            pt_top += 1;
                        }
                    }
                }
                OP_PUSH_POINT => {
                    if pt_top < MAX_POINT_STACK - 1 {
                        pt_stack[pt_top + 1] = pt_stack[pt_top];
                        pt_w_stack[pt_top + 1] = pt_w_stack[pt_top];
                        pt_top += 1;
                    }
                }
                OP_POP_POINT => {
                    pt_top = pt_top.saturating_sub(1);
                }
                OP_MIRROR => {
                    pt_stack[pt_top] = self.apply_instruction_mirror(ins.idx, pt_stack[pt_top]);
                    for np in arr.pts.iter_mut().take(arr.count) {
                        *np = self.apply_instruction_mirror(ins.idx, *np);
                    }
                }
                OP_LOFT_COLLAPSE => {
                    // Loft section collapse (idx = A slot, pad0 = B slot,
                    // aux1 selects the end). f64 byte-mirror of the WGSL
                    // `loftCollapse` arm; array neighbours ride along like
                    // every other point op.
                    if let (Some(ea), Some(eb)) = (
                        self.instruction_mirrors.get(ins.idx),
                        self.instruction_mirrors.get(ins.pad0),
                    ) {
                        let end_b = ins.aux1 > 0.5;
                        pt_stack[pt_top] = op_loft_collapse(pt_stack[pt_top], ea, eb, end_b);
                        for np in arr.pts.iter_mut().take(arr.count) {
                            *np = op_loft_collapse(*np, ea, eb, end_b);
                        }
                    }
                }
                OP_CURVE_SWEEP => {
                    // CAD path sweep (idx = home slot, pad0 = fence run
                    // start, aux1 = node count). f64 byte-mirror of the
                    // WGSL arm; array neighbours ride along like every
                    // other point op. The kernel's fixed 0.7 march shrink
                    // is tracked for a possible downstream lattice residual,
                    // but never scales a residual-free CPU distance.
                    let count = ins.aux1.max(0.0) as usize;
                    let end = ins.pad0.saturating_add(count);
                    if let (Some(home), Some(nodes)) = (
                        self.instruction_mirrors.get(ins.idx),
                        self.instruction_mirrors.get(ins.pad0..end),
                    ) {
                        pt_stack[pt_top] = op_curve_sweep(pt_stack[pt_top], home, nodes);
                        for np in arr.pts.iter_mut().take(arr.count) {
                            *np = op_curve_sweep(*np, home, nodes);
                        }
                        pt_w_stack[pt_top] *= 0.7;
                    }
                }
                OP_LATTICE => {
                    // Lattice / FFD cage warp (idx = head slot, pad0 =
                    // payload run start, aux1 = control POINT count; the
                    // run holds ceil(count/4) entries, 4 displacement
                    // vectors per entry). f64 byte-mirror of the WGSL
                    // `ffdWarp` arm; array neighbours ride along. The CPU
                    // VM returns raw distance, but tracks the march factor so
                    // the Newton RESIDUAL folds into `warp_bias` exactly like
                    // the GPU's factor-weighted chain bias. The epilogue maps
                    // that live bias back to raw-distance scale, preserving
                    // the GPU zero surface without shrinking ordinary CPU
                    // distance magnitudes.
                    let count = ins.aux1.max(0.0) as usize;
                    let entries = count.div_ceil(4);
                    let end = ins.pad0.saturating_add(entries);
                    if let (Some(head), Some(payload)) = (
                        self.instruction_mirrors.get(ins.idx),
                        self.instruction_mirrors.get(ins.pad0..end),
                    ) {
                        let (wp, mut warp_w, res) =
                            op_ffd_warp(pt_stack[pt_top], head, payload, count);
                        pt_stack[pt_top] = wp;
                        let mut worst = res;
                        for np in arr.pts.iter_mut().take(arr.count) {
                            let (nwp, nw, nres) = op_ffd_warp(*np, head, payload, count);
                            *np = nwp;
                            warp_w = warp_w.min(nw);
                            worst = worst.max(nres);
                        }
                        warp_bias += pt_w_stack[pt_top] * worst;
                        pt_w_stack[pt_top] *= warp_w;
                    }
                }
                OP_TWIST | OP_BEND | OP_REVOLVE | OP_ELONGATE | OP_TAPER => {
                    if ins.op == OP_TAPER && ins.aux1 > 0.5 {
                        // This initial Box taper is constructed by its leaf
                        // before rounding; the bracket remains for bounds.
                    } else if let Some(entry) = self.instruction_mirrors.get(ins.idx) {
                        let origin = entry.origin;
                        let ax = entry.axes;
                        let strength = entry.blend_radius;
                        let axis = entry.flags as usize;
                        let mode = entry.flip_flags;
                        // A limited BEND (flip_flags bit 0): lower in the
                        // spare origin.w (`taper`), upper as f32 bits in
                        // `_pad5` — the WGSL `deformPoint` reads the same.
                        let bend_limits = (mode & 1 != 0)
                            .then(|| [entry.taper, f64::from(f32::from_bits(entry.pad5))]);

                        // Helper closure: world -> local -> deform -> world
                        let deform_point = |wp: [f64; 3]| -> [f64; 3] {
                            if ins.op == OP_TAPER
                                && (strength == 0.0
                                    || f64::from(f32::from_bits(entry.pad5)) - entry.taper <= 1e-9
                                    || f32::from_bits(mode) <= 0.0)
                            {
                                return wp;
                            }
                            let rel = [wp[0] - origin[0], wp[1] - origin[1], wp[2] - origin[2]];
                            let local = [
                                rel[0] * ax[0][0] + rel[1] * ax[0][1] + rel[2] * ax[0][2],
                                rel[0] * ax[1][0] + rel[1] * ax[1][1] + rel[2] * ax[1][2],
                                rel[0] * ax[2][0] + rel[1] * ax[2][1] + rel[2] * ax[2][2],
                            ];
                            let def = if ins.op == OP_TAPER {
                                op_taper(
                                    local,
                                    strength,
                                    axis,
                                    entry.taper,
                                    f64::from(f32::from_bits(entry.pad5)),
                                    f64::from(f32::from_bits(mode)),
                                )
                            } else if ins.op == OP_TWIST {
                                op_twist(local, strength, axis)
                            } else if ins.op == OP_REVOLVE {
                                op_revolve(local, strength, axis)
                            } else if ins.op == OP_ELONGATE {
                                op_elongate(local, strength, axis, mode, entry.taper)
                            } else {
                                op_bend(local, strength, axis, bend_limits)
                            };
                            [
                                origin[0]
                                    + def[0] * ax[0][0]
                                    + def[1] * ax[1][0]
                                    + def[2] * ax[2][0],
                                origin[1]
                                    + def[0] * ax[0][1]
                                    + def[1] * ax[1][1]
                                    + def[2] * ax[2][1],
                                origin[2]
                                    + def[0] * ax[0][2]
                                    + def[1] * ax[1][2]
                                    + def[2] * ax[2][2],
                            ]
                        };

                        // f64 mirror of WGSL `deformW`. REVOLVE and plain
                        // ELONGATE are 1-Lipschitz; tapered elongate and the
                        // twist/bend family tax the accumulated point factor
                        // (a LIMITED bend only flattens the angle's slope
                        // outside its window, so the same tax stays safe).
                        // Twist and Bend read their content's reach from the
                        // op's `aux1` (`deform_w`).
                        let prev_w = pt_w_stack[pt_top];
                        let factor = if ins.op == OP_TAPER {
                            taper_w(
                                strength,
                                entry.taper,
                                f64::from(f32::from_bits(entry.pad5)),
                                f64::from(f32::from_bits(mode)),
                            )
                        } else if ins.op == OP_REVOLVE || ins.op == OP_ELONGATE {
                            if ins.op == OP_ELONGATE && strength > 0.0 && entry.taper > 0.0 {
                                entry.taper.min(1.0) / (1.0 + (entry.taper - 1.0).abs())
                            } else {
                                1.0
                            }
                        } else {
                            deform_w(ins.op == OP_TWIST, strength, ins.aux1)
                        };
                        // Slot zero starts at1. A tiny positive factor is
                        // accumulated geometry, never uninitialized state.
                        pt_w_stack[pt_top] = prev_w * factor;

                        pt_stack[pt_top] = deform_point(pt_stack[pt_top]);
                        for np in arr.pts.iter_mut().take(arr.count) {
                            *np = deform_point(*np);
                        }
                    }
                }
                OP_EVAL_PRIM => {
                    if M::CHECKED
                        && self
                            .primitives
                            .get(ins.idx)
                            .is_none_or(|p| p.prim_type == PRIM_PROFILE)
                    {
                        return M::fail(TapeError::invalid(
                            i,
                            "EVAL_PRIM cannot read a missing or Profile primitive",
                        ));
                    }
                    // Spatial cull: consult the per-instruction envelope.
                    // Outside the envelope the primitive's contribution to
                    // any boolean is provably negligible, so we write the
                    // far-distance constant instead of running the expensive
                    // primitive eval. See `bvh::EvalEnvelopes` for the
                    // correctness argument.
                    let cur_pt = pt_stack[pt_top];
                    let env = if use_envelope_cull {
                        self.envelopes.per_instr.get(i).and_then(|e| e.as_ref())
                    } else {
                        None
                    };
                    let mut d = if let Some(e) = env {
                        if !e.contains_point(cur_pt) && arr.count == 0 {
                            SDF_CULL_VALUE
                        } else {
                            self.eval_instruction_primitive(ins, cur_pt)
                        }
                    } else {
                        self.eval_instruction_primitive(ins, cur_pt)
                    };
                    if arr.count > 0 || arr.inner.is_some() {
                        // One symmetric merge over the copies that matter:
                        // pairwise smin is non-associative, so chaining it
                        // tears at cell bisectors where the fold relabels
                        // centre vs neighbour. An array deferred to this
                        // prim (arrays stack) folds every listed outer copy.
                        let stack = arr.inner.and_then(|at| {
                            let inner = &tape[at];
                            Some(StackedArray {
                                mirror: self.instruction_mirrors.get(inner.idx)?,
                                smooth: inner.blend,
                                reach: ArrayReach::of(inner),
                                centre: pt_stack[pt_top - 1],
                            })
                        });
                        d = array_merge(d, &arr, stack.as_ref(), |q| {
                            self.eval_instruction_primitive(ins, q)
                        });
                        arr.count = 0;
                        arr.inner = None;
                    }
                    sdf_reg[ins.dst] = d;
                    w_reg[ins.dst] = pt_w_stack[pt_top];
                    result_reg = ins.dst;
                    produced = true;
                    if SHADE {
                        // Array copies share the prim's colour (no
                        // per-neighbour colour) — matches the GPU.
                        c_reg[ins.dst] = get_prim_color(ins.idx);
                        k_reg[ins.dst] = get_prim_blend(ins.idx);
                    }
                }
                OP_BOOLEAN => {
                    let a = sdf_reg[ins.src_a];
                    let b = sdf_reg[ins.src_b];
                    sdf_reg[ins.dst] = apply_boolean_with_profile(
                        a,
                        b,
                        ins.idx as u32,
                        ins.blend,
                        ins.profile,
                        ins.smooth,
                    );
                    w_reg[ins.dst] = w_reg[ins.src_a].min(w_reg[ins.src_b]);
                    result_reg = ins.dst;
                    produced = true;
                    if SHADE {
                        let (c_a, k_a) = (c_reg[ins.src_a], k_reg[ins.src_a]);
                        if ins.aux1 < 0.0 {
                            // Material Blend < 0 = the CARVE marker (a smooth
                            // carve at offset 0 compiles to this plain
                            // opcode; byte-mirror of the WGSL arm): the
                            // target carries no material, the carved face
                            // keeps the base colour + reach.
                            c_reg[ins.dst] = c_a;
                            k_reg[ins.dst] = k_a;
                        } else {
                            let (c_b, k_b) = (c_reg[ins.src_b], k_reg[ins.src_b]);
                            let k_col = (ins.blend * ins.aux1).max(k_a.min(k_b) as f64);
                            let h = blend_h(a, b, k_col, ins.idx as u32);
                            c_reg[ins.dst] = mix3(c_a, c_b, h as f32);
                            k_reg[ins.dst] = k_a.max(k_b);
                        }
                    }
                }
                OP_CARVE => {
                    // Carving boolean: profiled boolean against the target
                    // field shifted by the constant offset (aux2). The
                    // shifted operand `b'` feeds distance only — byte-mirror
                    // of the WGSL arm.
                    let a = sdf_reg[ins.src_a];
                    let b = sdf_reg[ins.src_b] - ins.aux2;
                    sdf_reg[ins.dst] = apply_boolean_with_profile(
                        a,
                        b,
                        ins.idx as u32,
                        ins.blend,
                        ins.profile,
                        ins.smooth,
                    );
                    w_reg[ins.dst] = w_reg[ins.src_a].min(w_reg[ins.src_b]);
                    result_reg = ins.dst;
                    produced = true;
                    if SHADE {
                        // Colour: the carve TARGET carries no material here
                        // (byte-mirror of the WGSL arm). Unlike a boolean
                        // cutter, a carve target stays a live object of its
                        // own sitting in the pocket it carves — so the pocket
                        // walls and their fillet keep the BASE object's colour
                        // and blend reach (the OP_BISECT fence rule), whatever
                        // BooleanOp code or offset sign the opcode carries.
                        // The distance arm above still consumes the shifted
                        // target; only the colour stack ignores it.
                        // Unconditional — this opcode never reads aux1 (a
                        // carve marshals Material Blend = -1, the marker the
                        // plain boolean arms honour at offset 0).
                        c_reg[ins.dst] = c_reg[ins.src_a];
                        k_reg[ins.dst] = k_reg[ins.src_a];
                    }
                }
                OP_LOFT => {
                    // Surface-to-surface loft: mix the two elongate-bracketed
                    // operand fields by the smoothstepped straight segment
                    // between their slot origins. The two elongate slots keep
                    // independent local-Z frames (+Z from A, -Z into B), so
                    // the mix weight must not reuse either profile axis.
                    // f64 byte-mirror of the WGSL arm.
                    let a = sdf_reg[ins.src_a];
                    let b = sdf_reg[ins.src_b];
                    let mut s_mix = 0.0f64;
                    let mut cap = f64::NEG_INFINITY;
                    if let (Some(ea), Some(eb)) = (
                        self.instruction_mirrors.get(ins.idx),
                        self.instruction_mirrors.get(ins.pad0),
                    ) {
                        let p = pt_stack[pt_top];
                        let seg = [
                            eb.origin[0] - ea.origin[0],
                            eb.origin[1] - ea.origin[1],
                            eb.origin[2] - ea.origin[2],
                        ];
                        let denom =
                            (seg[0] * seg[0] + seg[1] * seg[1] + seg[2] * seg[2]).max(1e-18);
                        let c = (p[0] - ea.origin[0]) * seg[0]
                            + (p[1] - ea.origin[1]) * seg[1]
                            + (p[2] - ea.origin[2]) * seg[2];
                        let t = (c / denom).clamp(0.0, 1.0);
                        s_mix = t * t * (3.0 - 2.0 * t);
                        // End caps: the collapses drop the axial coordinate,
                        // so bound the connector by the chord's end planes
                        // (the union with the real profiles hides the seam).
                        let l = denom.sqrt();
                        let u = c / l;
                        cap = (-u).max(u - l);
                    }
                    sdf_reg[ins.dst] = (a + (b - a) * s_mix).max(cap);
                    w_reg[ins.dst] = w_reg[ins.src_a].min(w_reg[ins.src_b]) * 0.7;
                    result_reg = ins.dst;
                    produced = true;
                    if SHADE {
                        let c_a = c_reg[ins.src_a];
                        let c_b = c_reg[ins.src_b];
                        c_reg[ins.dst] = mix3(c_a, c_b, s_mix as f32);
                        k_reg[ins.dst] = k_reg[ins.src_a].max(k_reg[ins.src_b]);
                    }
                }
                OP_SOLIDIFY => {
                    sdf_reg[ins.dst] = op_solidify(sdf_reg[ins.src_a], ins.blend);
                    w_reg[ins.dst] = w_reg[ins.src_a];
                    result_reg = ins.dst;
                    produced = true;
                    if SHADE {
                        // Unary: the shell inherits the operand's material.
                        c_reg[ins.dst] = c_reg[ins.src_a];
                        k_reg[ins.dst] = k_reg[ins.src_a];
                    }
                }
                OP_INFILL => {
                    let source = sdf_reg[ins.src_a];
                    sdf_reg[ins.dst] =
                        self.instruction_mirrors
                            .get(ins.idx)
                            .map_or(source, |frame| {
                                infill::infill_field(
                                    source,
                                    pt_stack[pt_top],
                                    frame,
                                    ins.blend,
                                    ins.profile,
                                    ins.smooth,
                                )
                            });
                    w_reg[ins.dst] = w_reg[ins.src_a].min(pt_w_stack[pt_top]);
                    result_reg = ins.dst;
                    produced = true;
                    if SHADE {
                        c_reg[ins.dst] = c_reg[ins.src_a];
                        k_reg[ins.dst] = k_reg[ins.src_a];
                    }
                }
                OP_SWEEP_CAP => {
                    // Sweep end-cap edge fillet (idx = fence start, pad0 =
                    // node count): cut the extended side wall at each
                    // ROUNDED end plane with the exact circular fillet,
                    // at the current (outer) point. f64 byte-mirror of
                    // the WGSL arm.
                    let count = ins.pad0;
                    let cur = pt_stack[pt_top];
                    let mut d = sdf_reg[ins.src_a];
                    if count >= 2 {
                        if let (Some(e0), Some(e1)) = (
                            self.instruction_mirrors.get(ins.idx),
                            self.instruction_mirrors.get(ins.idx + count - 1),
                        ) {
                            if e0.taper > 1e-9 {
                                let b = (e0.origin[0] - cur[0]) * e0.axes[2][0]
                                    + (e0.origin[1] - cur[1]) * e0.axes[2][1]
                                    + (e0.origin[2] - cur[2]) * e0.axes[2][2];
                                d = sweep_cap_bevel(d, b, e0.taper, e0.flags);
                            }
                            if e1.taper > 1e-9 {
                                let b = (cur[0] - e1.origin[0]) * e1.axes[2][0]
                                    + (cur[1] - e1.origin[1]) * e1.axes[2][1]
                                    + (cur[2] - e1.origin[2]) * e1.axes[2][2];
                                d = sweep_cap_bevel(d, b, e1.taper, e1.flags);
                            }
                        }
                    }
                    sdf_reg[ins.dst] = d;
                    w_reg[ins.dst] = w_reg[ins.src_a];
                    result_reg = ins.dst;
                    produced = true;
                    if SHADE {
                        // Unary: the cap keeps the operand's material.
                        c_reg[ins.dst] = c_reg[ins.src_a];
                        k_reg[ins.dst] = k_reg[ins.src_a];
                    }
                }
                OP_BISECT => {
                    // Unary planar cut — f64 byte-mirror of the WGSL OP_BISECT
                    // arm: smooth-intersect the operand with the slot's
                    // half-space (origin + axes[2] normal; flip_flags bit 0
                    // keeps the other side), evaluated at the current
                    // (possibly folded) walk point.
                    let a = sdf_reg[ins.src_a];
                    let mut d = a;
                    if let Some(e) = self.instruction_mirrors.get(ins.idx) {
                        let p = pt_stack[pt_top];
                        let mut n = e.axes[2];
                        if e.flip_flags & 1 != 0 {
                            n = [-n[0], -n[1], -n[2]];
                        }
                        let dp = (p[0] - e.origin[0]) * n[0]
                            + (p[1] - e.origin[1]) * n[1]
                            + (p[2] - e.origin[2]) * n[2];
                        d = if ins.blend < eas3l_schema::booleans::HARD_BLEND_FLOOR_F64 {
                            a.max(dp)
                        } else {
                            use eas3l_schema::booleans::BOOL_OP_SMOOTH_INTERSECT;
                            apply_boolean_with_profile(
                                a,
                                dp,
                                BOOL_OP_SMOOTH_INTERSECT,
                                ins.blend,
                                ins.profile,
                                ins.smooth,
                            )
                        };
                    }
                    sdf_reg[ins.dst] = d;
                    w_reg[ins.dst] = w_reg[ins.src_a];
                    result_reg = ins.dst;
                    produced = true;
                    if SHADE {
                        // Unary: the cut face keeps the base object's colour.
                        c_reg[ins.dst] = c_reg[ins.src_a];
                        k_reg[ins.dst] = k_reg[ins.src_a];
                    }
                }
                OP_POLYLINE_BISECT => {
                    // Unary fence cut — f64 byte-mirror of the WGSL
                    // OP_POLYLINE_BISECT arm: fold the contiguous slot run
                    // `idx..idx+pad0` left to right (each slot's origin +
                    // axes[2] half-space; `flags` bit 0 → min/intersect with
                    // the fold so far, else max/union — the drawn corner's
                    // convexity), then (smooth-)intersect the fence with the
                    // operand. Per-corner rounding rides the slot's spare
                    // fields (see the opcode doc): blend_radius = corner
                    // radius, flip_flags bits 0-7 = profile class, bits 8+ =
                    // chamfer smooth ×4096 fixed-point. The kept-side flip is
                    // baked into the plane normals + fold flags upstream.
                    use eas3l_schema::booleans::BOOL_OP_SMOOTH_UNION;
                    let a = sdf_reg[ins.src_a];
                    let mut d = a;
                    let p = pt_stack[pt_top];
                    let mut fence = 0.0f64;
                    let mut have_fence = false;
                    for k in 0..ins.pad0 {
                        let Some(e) = self.instruction_mirrors.get(ins.idx + k) else {
                            break;
                        };
                        let n = e.axes[2];
                        let dp = (p[0] - e.origin[0]) * n[0]
                            + (p[1] - e.origin[1]) * n[1]
                            + (p[2] - e.origin[2]) * n[2];
                        fence = if !have_fence {
                            dp
                        } else {
                            let is_min = e.flags & 1 != 0;
                            let r = e.blend_radius;
                            if r < eas3l_schema::booleans::HARD_BLEND_FLOOR_F64 {
                                if is_min {
                                    fence.min(dp)
                                } else {
                                    fence.max(dp)
                                }
                            } else {
                                use eas3l_schema::booleans::BOOL_OP_SMOOTH_INTERSECT;
                                let profile = f64::from(e.flip_flags & 0xff);
                                let smooth = f64::from(e.flip_flags >> 8) / 4096.0;
                                apply_boolean_with_profile(
                                    fence,
                                    dp,
                                    if is_min {
                                        BOOL_OP_SMOOTH_UNION
                                    } else {
                                        BOOL_OP_SMOOTH_INTERSECT
                                    },
                                    r,
                                    profile,
                                    smooth,
                                )
                            }
                        };
                        have_fence = true;
                    }
                    if have_fence {
                        d = if ins.blend < eas3l_schema::booleans::HARD_BLEND_FLOOR_F64 {
                            a.max(fence)
                        } else {
                            use eas3l_schema::booleans::BOOL_OP_SMOOTH_INTERSECT;
                            apply_boolean_with_profile(
                                a,
                                fence,
                                BOOL_OP_SMOOTH_INTERSECT,
                                ins.blend,
                                ins.profile,
                                ins.smooth,
                            )
                        };
                    }
                    sdf_reg[ins.dst] = d;
                    w_reg[ins.dst] = w_reg[ins.src_a];
                    result_reg = ins.dst;
                    produced = true;
                    if SHADE {
                        // Unary: the cut face keeps the base object's colour.
                        c_reg[ins.dst] = c_reg[ins.src_a];
                        k_reg[ins.dst] = k_reg[ins.src_a];
                    }
                }
                OP_EMBOSS => {
                    let a = sdf_reg[ins.src_a];
                    let b = sdf_reg[ins.src_b];
                    sdf_reg[ins.dst] = op_emboss(
                        a,
                        b,
                        ins.blend,       // strength
                        ins.profile,     // outer radius
                        ins.idx as u32,  // outer profile class
                        ins.smooth,      // outer chamfer smooth
                        ins.aux1,        // inner radius
                        ins.pad0 as u32, // inner profile class
                        ins.aux2,        // inner chamfer smooth
                    );
                    w_reg[ins.dst] = w_reg[ins.src_a].min(w_reg[ins.src_b]);
                    result_reg = ins.dst;
                    produced = true;
                    if SHADE {
                        use eas3l_schema::booleans::{
                            BOOL_OP_SMOOTH_INTERSECT, BOOL_OP_SUBTRACT, BOOL_OP_UNION,
                        };
                        use eas3l_schema::tape::EMBOSS_EDGE_TOOL_COLOUR;
                        let (c_a, k_a) = (c_reg[ins.src_a], k_reg[ins.src_a]);
                        let (c_b, k_b) = (c_reg[ins.src_b], k_reg[ins.src_b]);
                        // Lockstep colour (mirror of the WGSL). ins.blend is
                        // the SIGNED STRENGTH, not a radius; ins.profile is
                        // the OUTER RADIUS. The inner stage needs no colour
                        // mix of its own: both its operands carry the tool's
                        // single material.
                        let edge_tool = ins.pad1 & EMBOSS_EDGE_TOOL_COLOUR as usize != 0;
                        let h = if ins.blend == 0.0 {
                            // strength == 0: distance arm returned d_base.
                            0.0
                        } else if !edge_tool {
                            // The feature's EDGE keeps the BASE colour; the
                            // tool's paints only the part the depth limit
                            // shapes — an engrave's floor, an emboss's top.
                            // u < 0 is where that limit, not the tool's own
                            // surface, wins the inner stage. That stage
                            // rounds the corner over |u| < inner (a smoothed
                            // chamfer over a further 2 * smooth) and the
                            // fillet is edge too, so the seam sits where it
                            // lands on the floor / top. Soft only by the
                            // per-prim pair, and only INWARD.
                            let mut inner = 0.0;
                            if ins.aux1 >= eas3l_schema::booleans::HARD_BLEND_FLOOR_F64 {
                                inner = ins.aux1;
                                if ins.pad0 == 1 && ins.aux2 > 0.001 {
                                    inner += 2.0 * ins.aux2;
                                }
                            }
                            // The limit is a - strength for an emboss,
                            // -(a + strength) for an engrave; u = tool - limit.
                            let u = b + ins.blend.abs() + if ins.blend > 0.0 { -a } else { a };
                            let w = k_a.min(k_b) as f64;
                            if w < eas3l_schema::booleans::HARD_BLEND_FLOOR_F64 {
                                if u < -inner {
                                    1.0
                                } else {
                                    0.0
                                }
                            } else {
                                ((-inner - u) / w).clamp(0.0, 1.0)
                            }
                        } else {
                            // The edge takes the tool's colour too. Reproduce
                            // the OUTER stage exactly — recompute the
                            // inner-stage operand the outer boolean consumed
                            // (d_shape / depth-limited d_tool), NOT the raw
                            // target — and mix through its blend factor.
                            // Colour band = outer radius, widened by the
                            // per-prim pair.
                            let k_col = ins.profile.max(k_a.min(k_b) as f64);
                            if ins.blend > 0.0 {
                                // Emboss outer stage = smooth_union(a, d_shape).
                                let d_shape = apply_boolean_with_profile(
                                    a - ins.blend,
                                    b,
                                    BOOL_OP_SMOOTH_INTERSECT,
                                    ins.aux1,
                                    ins.pad0 as f64,
                                    ins.aux2,
                                );
                                blend_h(a, d_shape, k_col, BOOL_OP_UNION)
                            } else {
                                // Engrave outer stage = smooth_subtract(a, d_tool).
                                let d_tool = apply_boolean_with_profile(
                                    b,
                                    -(a + ins.blend.abs()),
                                    BOOL_OP_SMOOTH_INTERSECT,
                                    ins.aux1,
                                    ins.pad0 as f64,
                                    ins.aux2,
                                );
                                blend_h(a, d_tool, k_col, BOOL_OP_SUBTRACT)
                            }
                        };
                        c_reg[ins.dst] = mix3(c_a, c_b, h as f32);
                        k_reg[ins.dst] = k_a.max(k_b);
                    }
                }
                OP_ARRAY => {
                    // Domain repetition: fold the point to the nearest copy
                    // and list the others for the merge at the next
                    // OP_EVAL_PRIM. The instruction's spare lanes carry how
                    // far the content reaches from the slot origin when the
                    // builder could prove it (`ArrayReach`; zero = unknown).
                    // Resets the neighbour state of any previous array,
                    // unless arrays stack here (`stacks_here`): then the
                    // centre alone folds, the outer copies stay listed and
                    // the prim's merge folds them through this array.
                    let reach = ArrayReach::of(ins);
                    if let Some(ae) = self.instruction_mirrors.get(ins.idx) {
                        if stacks_here(&arr, tape, i, pt_top) {
                            pt_stack[pt_top] =
                                array_fold(ae, ins.blend, &reach, pt_stack[pt_top]).folded;
                            arr.inner = Some(i);
                        } else {
                            let fold = array_fold(ae, ins.blend, &reach, pt_stack[pt_top]);
                            arr = ArrayNeighbors::none();
                            arr.smooth = ins.blend;
                            pt_stack[pt_top] = fold.folded;
                            arr.count = fold.count;
                            arr.pts = fold.pts;
                            arr.lb = fold.lb;
                            arr.reach = reach.known();
                        }
                    } else {
                        arr = ArrayNeighbors::none();
                        arr.smooth = ins.blend;
                    }
                }
                OP_HARD_BOOLEAN => {
                    let a = sdf_reg[ins.src_a];
                    let b = sdf_reg[ins.src_b];
                    sdf_reg[ins.dst] = match ins.idx as u32 {
                        0 => a.min(b),  // union
                        1 => a.max(-b), // subtract
                        _ => a.max(b),  // intersect
                    };
                    w_reg[ins.dst] = w_reg[ins.src_a].min(w_reg[ins.src_b]);
                    result_reg = ins.dst;
                    produced = true;
                    if SHADE {
                        let (c_a, k_a) = (c_reg[ins.src_a], k_reg[ins.src_a]);
                        if ins.aux1 < 0.0 {
                            // Material Blend < 0 = the CARVE marker (a hard
                            // carve at offset 0 compiles to this plain
                            // opcode; byte-mirror of the WGSL arm): the
                            // target carries no material, the carved face
                            // keeps the base colour + reach.
                            c_reg[ins.dst] = c_a;
                            k_reg[ins.dst] = k_a;
                        } else {
                            let (c_b, k_b) = (c_reg[ins.src_b], k_reg[ins.src_b]);
                            let k_col = k_a.min(k_b) as f64;
                            let h = blend_h(a, b, k_col, ins.idx as u32);
                            c_reg[ins.dst] = mix3(c_a, c_b, h as f32);
                            k_reg[ins.dst] = k_a.max(k_b);
                        }
                    }
                }
                _ => {}
            }
            if M::CHECKED
                && (pt_stack[pt_top].iter().any(|v| !v.is_finite())
                    || !pt_w_stack[pt_top].is_finite()
                    || pt_w_stack[pt_top] <= 0.0
                    || !warp_bias.is_finite()
                    || (produced
                        && (!sdf_reg[result_reg].is_finite()
                            || !w_reg[result_reg].is_finite()
                            || w_reg[result_reg] <= 0.0)))
            {
                return M::fail(TapeError::numeric(
                    i,
                    "query field, point, residual or factor is not representable",
                ));
            }
            i += 1;
        }

        // Epilogue: the chain root's value lives in the register written by the
        // LAST value-producing op (`result_reg`) — NOT necessarily reg[0], once
        // Sethi-Ullman emits a heavier target subtree before its source.
        // The GPU returns `raw * final_w - warp_bias`. The CPU deliberately
        // keeps raw distance magnitudes, so a LIVE bias is divided by the
        // root register's same propagated factor: both expressions then have
        // exactly the same zero surface. Keep the zero-bias branch literal so
        // every ordinary/no-residual CPU result remains bit-for-bit unchanged.
        let dist = if produced {
            let raw = sdf_reg[result_reg];
            if warp_bias > 0.0 {
                raw - warp_bias / w_reg[result_reg]
            } else {
                raw
            }
        } else {
            1e10
        };
        // SHADE epilogue (mirror of the WGSL): the chain root's colour, or the
        // first prim's colour / a neutral 0.8 fallback when nothing produced.
        let color = if SHADE {
            if produced {
                c_reg[result_reg]
            } else {
                get_prim_color(0)
            }
        } else {
            [0.8, 0.8, 0.8]
        };
        if M::CHECKED && (!dist.is_finite() || (SHADE && color.iter().any(|v| !v.is_finite()))) {
            return M::fail(TapeError::numeric(
                instr_len,
                "query result is not representable",
            ));
        }
        M::finish((dist, color))
    }
}
