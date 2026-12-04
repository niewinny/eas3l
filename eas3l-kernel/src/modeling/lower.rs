use super::validate::{dimensions, matrix, number, Graph};
use super::*;
use eas3l_model::{ChainKind, ObjectId, RawChainDelta, RawModifier, RawPrim, ScopeSlot};
use nalgebra::Matrix4 as Mat4;
use std::hash::{Hash, Hasher};

/// Raw object IDs are deterministic one-based depth-first occurrence indices.
/// Reusing a source node creates fresh occurrence IDs; source_id retains the
/// authored identity. ESDL carries raw occurrence IDs, not these source labels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Occurrence {
    pub primitive_index: usize,
    pub object_id: ObjectId,
    pub source_id: String,
}
#[derive(Clone, Debug)]
pub struct LoweredShape {
    pub raw: RawChainDelta,
    pub occurrences: Vec<Occurrence>,
    /// Shared out-of-band assets; ESDL alone never embeds these samples.
    pub required_grids: std::collections::BTreeMap<u64, std::sync::Arc<[f32]>>,
    /// Immutable compiler certificates aligned to primitive occurrence indices.
    /// Analytic-only descriptions keep this empty.
    pub checked_curves: eas3l_compile::curve::CheckedCurveTable,
    /// Admitted complete profile plans used by direct compilation.
    /// Ordinary-only descriptions keep this empty.
    pub checked_profiles: eas3l_compile::profile::CheckedProfileTable,
}

fn product(a: &Matrix4, b: &Matrix4) -> Matrix4 {
    let m = Mat4::from_column_slice(a) * Mat4::from_column_slice(b);
    let mut values = [0.0; 16];
    values.copy_from_slice(m.as_slice());
    values
}
fn frame_slot(context: &Matrix4, frame: &Matrix4) -> Result<ScopeSlot> {
    frame_slot_scaled(context, frame, [1.0; 3])
}
fn frame_slot_scaled(context: &Matrix4, frame: &Matrix4, scales: [f64; 3]) -> Result<ScopeSlot> {
    let m = product(context, frame);
    matrix(&m, true)?;
    preparation::LegacyScope::from_numeric(
        [m[12], m[13], m[14]],
        [
            [m[0], m[1], m[2]].map(|v| v * scales[0]),
            [m[4], m[5], m[6]].map(|v| v * scales[1]),
            [m[8], m[9], m[10]].map(|v| v * scales[2]),
        ],
    )
    .to_slot()
}
fn primitive(spec: &PrimitiveSpec, context: &Matrix4, id: ObjectId) -> Result<RawPrim> {
    let world = product(context, &spec.matrix);
    matrix(&world, false)?;
    let half = dimensions(spec)?;
    // Reject ingestion that the older raw path would substitute with a visible
    // fallback box. New authoring must fail, rather than create another shape.
    for i in 0..3 {
        let reach: f64 = (0..3).map(|j| world[j * 4 + i].abs() * half[j]).sum();
        number(
            world[12 + i] - reach - eas3l_compile::transform::BBOX_PADDING,
            "primitive lower bound",
        )?;
        number(
            world[12 + i] + reach + eas3l_compile::transform::BBOX_PADDING,
            "primitive upper bound",
        )?;
    }
    let linear = Mat4::from_column_slice(&world)
        .fixed_view::<3, 3>(0, 0)
        .into_owned();
    let least = linear.svd(false, false).singular_values.min();
    if number(least, "primitive least scale")? <= 0.0 {
        return Err(ModelingError::new(
            "INVALID_TRANSFORM",
            "primitive transform has no positive representable least scale",
        ));
    }
    Ok(RawPrim {
        obj: id,
        world_matrix: world,
        bbox_center: [0.0; 3],
        prim_type: spec.kind.primitive_id(),
        rounding: number(spec.rounding, "rounding")?,
        profile: number(spec.profile, "profile")?,
        chamfer_smooth: number(spec.chamfer_smooth, "chamfer_smooth")?,
        shape_param: number(spec.shape_param, "shape_param")?,
        bevel: number(spec.bevel, "bevel")?,
        bevel_profile: number(spec.bevel_profile, "bevel_profile")?,
        bevel_chamfer_smooth: number(spec.bevel_chamfer_smooth, "bevel_chamfer_smooth")?,
        half_extents: [
            number(half[0], "half extent")?,
            number(half[1], "half extent")?,
            number(half[2], "half extent")?,
        ],
        min_scale_unused: 0.0,
        curve_cyclic: false,
        curve_vert_start: 0,
        curve_vert_count: 0,
        taper: number(spec.taper, "taper")?,
        material_color: [0.8; 3],
        material_blend: 1.0,
        material_mix: 0.0,
        curve_plane_matrix: None,
        grid: Default::default(),
    })
}
pub(super) fn modifier(spec: &ModifierSpec, context: &Matrix4, root: usize) -> Result<RawModifier> {
    use eas3l_schema::modifiers::*;
    // AUTO_BOUNDS resolves the taper window from a world-axis-aligned box.
    // An arbitrary group rotation changes that intermediate box, even when
    // both geometry and taper frame move together. Preserve the existing
    // direct-taper semantics and refuse this unimplemented authoring adapter.
    // Check accumulated context so cancelling nested rotations remain valid.
    if matches!(spec, ModifierSpec::Taper { .. }) {
        let identity = identity_matrix();
        if [0, 1, 2, 4, 5, 6, 8, 9, 10]
            .into_iter()
            .any(|i| (context[i] - identity[i]).abs() > 2e-12)
        {
            return Err(ModelingError::new(
                "UNSUPPORTED_TRANSFORM",
                "Taper supports group translation only; a rotated group needs pre-transform taper window resolution",
            ));
        }
    }
    let mut raw = RawModifier {
        source_idx: root as i32,
        target_idx: -1,
        material_blend: 1.0,
        ..Default::default()
    };
    let mut slot = match spec {
        ModifierSpec::Solidify { thickness } => {
            raw.modifier_type = MOD_SOLIDIFY as i32;
            raw.blend = number(*thickness, "thickness")?;
            return Ok(raw);
        }
        ModifierSpec::Array {
            count,
            offset,
            blend,
        } => {
            let count = i32::try_from(*count).map_err(|_| {
                ModelingError::new("CAPACITY", "array count exceeds the field descriptor range")
            })?;
            let input = preparation::ScopeInput {
                world: *context,
                pivot: None,
                half_extents: [0.0; 3],
                bbox_center: None,
                spec: preparation::ScopeSpec::FieldArray {
                    array_type: "LINE".into(),
                    count,
                    axis: "Z".into(),
                    use_relative: false,
                    relative_offset: [0.0; 3],
                    offset: *offset,
                    radius: 0.0,
                    smooth: *blend,
                },
            };
            // The source context already places the complete child. Preparation
            // maps the parent's local spacing into a world translation; no copy
            // changes the child's authored IDs, assets or checked curve rows.
            return preparation::prepare_scope(
                &input,
                None,
                preparation::PreparationPolicy::default(),
            )?
            .ok_or_else(|| ModelingError::new("BUILD_FAILURE", "missing field Array descriptor"))?
            .to_modifier(root as i32)
            .to_raw();
        }
        ModifierSpec::Mirror { frame, .. }
        | ModifierSpec::Twist { frame, .. }
        | ModifierSpec::Bend { frame, .. }
        | ModifierSpec::Taper { frame, .. }
        | ModifierSpec::Bisect { frame, .. }
        | ModifierSpec::Revolve { frame, .. } => frame_slot(context, frame)?,
        ModifierSpec::Infill {
            frame, cell_size, ..
        } => frame_slot_scaled(
            context,
            frame,
            cell_size.map(|size| std::f64::consts::TAU / size),
        )?,
    };
    match spec {
        ModifierSpec::Mirror {
            axes,
            flipped,
            blend,
            ..
        } => {
            raw.modifier_type = MOD_MIRROR as i32;
            for i in 0..3 {
                slot.flags |= i32::from(axes[i]) << i;
                slot.flip_flags |= i32::from(flipped[i]) << i;
            }
            slot.blend_radius = number(*blend, "mirror blend")?;
        }
        ModifierSpec::Twist { strength, axis, .. } => {
            raw.modifier_type = MOD_TWIST as i32;
            slot.flags = axis.index();
            slot.blend_radius = number(*strength, "twist strength")?;
        }
        ModifierSpec::Bend {
            strength,
            axis,
            limits,
            ..
        } => {
            raw.modifier_type = MOD_BEND as i32;
            slot.flags = axis.index();
            slot.blend_radius = number(*strength, "bend strength")?;
            if let Some([lo, hi]) = limits {
                slot.flip_flags = 1;
                slot.origin[3] = number(*lo, "bend lower limit")?;
                slot._pad5 = number(*hi, "bend upper limit")?.to_bits() as i32;
            }
        }
        ModifierSpec::Taper { amount, axis, .. } => {
            raw.modifier_type = MOD_TAPER as i32;
            slot.flags = axis.index();
            slot.blend_radius = number(*amount, "taper amount")?;
            slot.flip_flags = 1; // Existing compiler resolves the source window.
        }
        ModifierSpec::Bisect {
            blend,
            profile,
            smooth,
            ..
        } => {
            raw.modifier_type = MOD_BISECT as i32;
            raw.blend = number(*blend, "bisect blend")?;
            raw.blend_profile = number(*profile, "bisect profile")?;
            raw.blend_smooth = number(*smooth, "bisect smooth")?;
        }
        ModifierSpec::Revolve { radius, axis, .. } => {
            raw.modifier_type = MOD_REVOLVE as i32;
            slot.flags = axis.index();
            slot.blend_radius = number(*radius, "revolve radius")?;
        }
        ModifierSpec::Infill {
            pattern,
            mode,
            wall,
            shell,
            offset,
            ..
        } => {
            raw.modifier_type = MOD_INFILL as i32;
            raw.blend = number(*wall, "infill wall")?;
            raw.blend_profile = number(*shell, "infill shell")?;
            raw.blend_smooth = number(*offset, "infill offset")?;
            slot.flags = match pattern {
                InfillPattern::Gyroid => 0,
                InfillPattern::Diamond => 1,
                InfillPattern::SchwarzP => 2,
            };
            slot.flip_flags = match mode {
                InfillMode::Sheet => 0,
                InfillMode::Positive => 1,
                InfillMode::Negative => 2,
            };
            // The slot already contains inverse pattern covectors formed in
            // f64 and narrowed once; these are not plain rigid frame axes.
        }
        ModifierSpec::Solidify { .. } | ModifierSpec::Array { .. } => unreachable!(),
    }
    raw.slot_entry = Some(slot);
    Ok(raw)
}

enum Work {
    Visit(usize, Matrix4),
    Finish(usize, Matrix4),
}
pub(super) fn lower(description: &ShapeDescription, graph: &Graph) -> Result<LoweredShape> {
    let mut prims = Vec::new();
    let mut modifiers = Vec::new();
    let mut occurrences = Vec::new();
    let mut curve_splines = Vec::new();
    let mut profile_sources = Vec::new();
    let mut checked_curves = Vec::new();
    let mut checked_profiles = Vec::new();
    let mut required_grids = std::collections::BTreeMap::new();
    let mut roots = Vec::new();
    let mut work = vec![Work::Visit(graph.root, identity_matrix())];
    while let Some(task) = work.pop() {
        match task {
            Work::Visit(i, context) => {
                let node = &description.nodes[i];
                match &node.op {
                    Operation::Source { .. } => {
                        if prims.len() >= eas3l_schema::limits::MAX_PRIMITIVES {
                            return Err(ModelingError::new(
                                "CAPACITY",
                                "expanded source primitive capacity exceeded",
                            ));
                        }
                        let resolved = &graph.sources[&i];
                        let placed = resolved.with_parent_transform(context)?;
                        let index = prims.len();
                        let id = ObjectId(index as u32 + 1);
                        let mut p = placed.primitive.clone();
                        p.obj = id;
                        prims.push(p);
                        if let Some(spline) = &placed.spline {
                            curve_splines.push(spline.clone());
                        }
                        if let Some(profile) = placed.profile_source() {
                            let mut occurrence = (*profile).clone();
                            occurrence.prim_index = index as u32;
                            profile_sources.push(occurrence);
                        }
                        if let Some(profile) = placed.checked_profile() {
                            checked_profiles.resize_with(index + 1, || None);
                            checked_profiles[index] = Some(profile);
                        }
                        if let Some(curve) = placed.checked_curve() {
                            checked_curves.resize_with(index + 1, || None);
                            checked_curves[index] = Some(curve);
                        }
                        for a in &placed.assets {
                            required_grids.insert(a.hash, a.samples.clone());
                        }
                        for m in &placed.modifiers {
                            let mut m = m.clone();
                            m.source_idx = index as i32;
                            modifiers.push(m);
                        }
                        occurrences.push(Occurrence {
                            primitive_index: index,
                            object_id: id,
                            source_id: node.id.clone(),
                        });
                        roots.push(index);
                    }
                    Operation::Primitive { primitive: spec } => {
                        if prims.len() >= eas3l_schema::limits::MAX_PRIMITIVES {
                            return Err(ModelingError::new(
                                "CAPACITY",
                                "expanded primitive capacity exceeded",
                            ));
                        }
                        let index = prims.len();
                        let id = ObjectId(index as u32 + 1);
                        prims.push(primitive(spec, &context, id)?);
                        occurrences.push(Occurrence {
                            primitive_index: index,
                            object_id: id,
                            source_id: node.id.clone(),
                        });
                        roots.push(index);
                    }
                    Operation::Boolean { left, right, .. } => {
                        work.push(Work::Finish(i, context));
                        work.push(Work::Visit(graph.indices[right], context));
                        work.push(Work::Visit(graph.indices[left], context));
                    }
                    Operation::Modifier { child, .. } => {
                        work.push(Work::Finish(i, context));
                        work.push(Work::Visit(graph.indices[child], context));
                    }
                    Operation::Transform { child, matrix: m } => {
                        let combined = product(&context, m);
                        matrix(&combined, true)?;
                        work.push(Work::Visit(graph.indices[child], combined));
                    }
                }
            }
            Work::Finish(i, context) => {
                if modifiers.len() >= eas3l_schema::limits::MAX_MODIFIERS {
                    return Err(ModelingError::new(
                        "CAPACITY",
                        "expanded modifier capacity exceeded",
                    ));
                }
                match &description.nodes[i].op {
                    Operation::Boolean {
                        operation,
                        blend,
                        profile,
                        smooth,
                        ..
                    } => {
                        let right = roots.pop().expect("validated right operand");
                        let left = roots.pop().expect("validated left operand");
                        modifiers.push(RawModifier {
                            modifier_type: eas3l_schema::modifiers::MOD_BOOLEAN as i32,
                            source_idx: left as i32,
                            target_idx: right as i32,
                            operation: operation.operation_id(),
                            blend: number(*blend, "blend")?,
                            blend_profile: number(*profile, "profile")?,
                            blend_smooth: number(*smooth, "smooth")?,
                            material_blend: 1.0,
                            ..Default::default()
                        });
                        roots.push(left);
                    }
                    Operation::Modifier { modifier: spec, .. } => {
                        let root = *roots.last().expect("validated modifier operand");
                        modifiers.push(modifier(spec, &context, root)?);
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
    debug_assert_eq!(roots, vec![0]);
    let (modifiers, modifier_ranges) =
        eas3l_compile::compile::modifier_ranges(&modifiers, prims.len());
    let raw = RawChainDelta {
        base: ObjectId(1),
        kind: if modifiers.is_empty() {
            ChainKind::Standalone
        } else {
            ChainKind::Chain
        },
        content_hash: fingerprint(
            &prims,
            &modifiers,
            &curve_splines,
            &profile_sources,
            &checked_profiles,
        ),
        object_names: prims.iter().map(|p| p.obj).collect(),
        prims,
        modifiers,
        modifier_ranges,
        scopes: Vec::new(),
        curve_splines,
        profile_sources,
        mix: None,
    };
    let row_count = checked_curves
        .iter()
        .flatten()
        .try_fold(0usize, |n, curve| n.checked_add(curve.gpu_rows().len()))
        .ok_or_else(|| ModelingError::new("CAPACITY", "source row count overflow"))?;
    if row_count > eas3l_schema::limits::MAX_CURVE_VERTS {
        return Err(ModelingError::new(
            "CAPACITY",
            "complete source rows exceed connected expression budget",
        ));
    }
    Ok(LoweredShape {
        raw,
        occurrences,
        required_grids,
        checked_curves,
        checked_profiles,
    })
}

fn fingerprint(
    prims: &[RawPrim],
    modifiers: &[RawModifier],
    splines: &[eas3l_model::RawCurveSpline],
    profiles: &[eas3l_model::profile::RawProfileSource],
    checked_profiles: eas3l_compile::profile::CheckedProfileInputs<'_>,
) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for p in prims {
        p.obj.hash(&mut h);
        p.prim_type.hash(&mut h);
        p.world_matrix.map(f64::to_bits).hash(&mut h);
        p.half_extents.map(f32::to_bits).hash(&mut h);
        p.bbox_center.map(f64::to_bits).hash(&mut h);
        p.grid.hash.hash(&mut h);
        p.grid.dims.hash(&mut h);
        p.grid.origin.map(f32::to_bits).hash(&mut h);
        p.grid.spacing.to_bits().hash(&mut h);
        p.curve_plane_matrix
            .map(|m| m.map(f64::to_bits))
            .hash(&mut h);
        [
            p.rounding,
            p.profile,
            p.chamfer_smooth,
            p.shape_param,
            p.bevel,
            p.bevel_profile,
            p.bevel_chamfer_smooth,
            p.taper,
        ]
        .map(f32::to_bits)
        .hash(&mut h);
    }
    for s in splines {
        [
            s.segments.len(),
            s.segments_3d.len(),
            s.seg_radii.len(),
            s.seg_twists.len(),
            s.poly_verts.len(),
            s.poly_radii.len(),
            s.poly_profiles.len(),
            s.poly_smooths.len(),
            s.section_line.len(),
            s.section_joints.len(),
            s.contours.len(),
        ]
        .hash(&mut h);
        std::mem::discriminant(&s.kind).hash(&mut h);
        s.is_cyclic.hash(&mut h);
        s.resolution_u.hash(&mut h);
        s.rounding.to_bits().hash(&mut h);
        for seg in &s.segments {
            seg.map(|p| p.map(f64::to_bits)).hash(&mut h)
        }
        for seg in &s.segments_3d {
            seg.map(|p| p.map(f64::to_bits)).hash(&mut h)
        }
        for values in [&s.seg_radii, &s.seg_twists, &s.poly_verts, &s.section_line] {
            for p in values {
                p.map(f64::to_bits).hash(&mut h)
            }
        }
        for values in [&s.poly_radii, &s.poly_smooths] {
            for v in values {
                v.to_bits().hash(&mut h)
            }
        }
        s.poly_profiles.hash(&mut h);
        s.section_sides.hash(&mut h);
        s.section_inner.to_bits().hash(&mut h);
        s.section_mirror.hash(&mut h);
        s.section_joints.hash(&mut h);
        if s.section_keep_height {
            s.section_keep_height.hash(&mut h);
        }
        for c in &s.contours {
            c.segments.len().hash(&mut h);
            c.is_cyclic.hash(&mut h);
            for seg in &c.segments {
                seg.map(|p| p.map(f64::to_bits)).hash(&mut h)
            }
        }
    }
    for m in modifiers {
        [m.source_idx, m.target_idx, m.modifier_type, m.operation].hash(&mut h);
        [m.blend, m.blend_profile, m.blend_smooth]
            .map(f32::to_bits)
            .hash(&mut h);
        if let Some(s) = m.slot_entry {
            for v in [s.origin, s.axis_x, s.axis_y, s.axis_z] {
                v.map(f32::to_bits).hash(&mut h);
            }
            [s.flags, s.flip_flags, s._pad5].hash(&mut h);
            s.blend_radius.to_bits().hash(&mut h);
        }
    }
    if !profiles.is_empty() {
        "easel.profile-source.v2".hash(&mut h);
        profiles.len().hash(&mut h);
        for source in profiles {
            source.prim_index.hash(&mut h);
            checked_profiles[source.prim_index as usize]
                .as_ref()
                .expect("resolved profile source retains its admitted plan")
                .content_key()
                .hash(&mut h);
        }
    }
    h.finish()
}
