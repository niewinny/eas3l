//! Source ownership admission, before transforms or any empty reduction.
//! Finite-scene owner metadata has f32 range limits even if the expression
//! later eliminates that owner. This is separate from valid f64 geometry and
//! the absence of any surface bound on a known-empty result.
use super::*;
use crate::ir::{MeshGridRef, PrimIR, RawChainDelta, RawPrim};
use crate::rounding::ceil_to_f32;
use eas3l_schema::primitives::PRIM_PROFILE;
use nalgebra::Matrix4;

/// Immutable admitted plans, aligned with source primitive indices.
pub type CheckedProfileTable = Vec<Option<Arc<ProfilePlan>>>;
pub type CheckedProfileInputs<'a> = &'a [Option<Arc<ProfilePlan>>];

pub(crate) struct PreparedProfiles {
    /// Only fixed-size primitive snapshots need normalized hints. The full
    /// program, spans, modifiers and curve assets remain borrowed from raw.
    pub prims: Vec<RawPrim>,
    pub plans: CheckedProfileTable,
    pub inverses: Vec<Option<[f64; 16]>>,
}

pub(crate) fn prepare_sources(
    raw: &RawChainDelta,
    cached: CheckedProfileInputs<'_>,
) -> Result<Option<PreparedProfiles>> {
    let has_profiles = raw.prims.iter().any(|p| p.prim_type == PRIM_PROFILE);
    if !has_profiles && raw.profile_sources.is_empty() {
        if cached.iter().any(Option::is_some) {
            return Err(ProfileError::new(
                "PROFILE_ATTACHMENT",
                "cached profile has no owner",
            ));
        }
        return Ok(None);
    }
    if cached.len() > raw.prims.len() {
        return Err(ProfileError::new(
            "PROFILE_ATTACHMENT",
            "cached profile table is too long",
        ));
    }
    if raw
        .modifiers
        .iter()
        .any(|m| m.source_idx < 0 || m.source_idx as usize >= raw.prims.len())
    {
        return Err(ProfileError::new(
            "PROFILE_SOURCE_GRAPH",
            "modifier source is out of range",
        ));
    }
    for primitive in &raw.prims {
        let values = [
            primitive.rounding,
            primitive.profile,
            primitive.chamfer_smooth,
            primitive.shape_param,
            primitive.bevel,
            primitive.bevel_profile,
            primitive.bevel_chamfer_smooth,
            primitive.taper,
            primitive.material_blend,
            primitive.material_mix,
        ];
        let matrix = &primitive.world_matrix;
        if values
            .iter()
            .chain(&primitive.material_color)
            .any(|v| !v.is_finite())
            || matrix.iter().any(|v| !v.is_finite())
            || matrix[3] != 0.0
            || matrix[7] != 0.0
            || matrix[11] != 0.0
            || matrix[15] != 1.0
            || Matrix4::from_column_slice(matrix).try_inverse().is_none()
            || (primitive.prim_type != PRIM_PROFILE
                && (primitive.bbox_center.iter().any(|v| !v.is_finite())
                    || primitive
                        .half_extents
                        .iter()
                        .any(|v| !v.is_finite() || *v < 0.0)))
        {
            return Err(ProfileError::new(
                "PROFILE_SOURCE_GRAPH",
                "source primitive has invalid numeric geometry or pose",
            ));
        }
    }
    let mut plans = vec![None; raw.prims.len()];
    for source in &raw.profile_sources {
        let owner = source.prim_index as usize;
        let primitive = raw.prims.get(owner).ok_or_else(|| {
            ProfileError::new("PROFILE_ATTACHMENT", "profile owner is out of range")
        })?;
        if primitive.prim_type != PRIM_PROFILE || plans[owner].is_some() {
            return Err(ProfileError::new(
                "PROFILE_ATTACHMENT",
                "profile owner is duplicated or has a different primitive kind",
            ));
        }
        validate_owner(primitive)?;
        let lift = ProfilePlanLift::new(source.units_to_model, source.lift);
        let plan = if let Some(plan) = cached.get(owner).and_then(Option::as_ref) {
            if !exact_program(plan.program().source(), &source.program)
                || !exact_lift(plan.lift(), lift)
            {
                return Err(ProfileError::new(
                    "PROFILE_ATTACHMENT",
                    "cached profile does not match the complete source description",
                ));
            }
            Arc::clone(plan)
        } else {
            ProfilePlan::lifted(&CheckedProfileProgram::import(&source.program)?, lift)?
        };
        plans[owner] = Some(plan);
    }
    for (index, primitive) in raw.prims.iter().enumerate() {
        if primitive.prim_type == PRIM_PROFILE && plans[index].is_none() {
            return Err(ProfileError::new(
                "PROFILE_ATTACHMENT",
                "profile owner has no program",
            ));
        }
        if cached.get(index).is_some_and(Option::is_some) && plans[index].is_none() {
            return Err(ProfileError::new(
                "PROFILE_ATTACHMENT",
                "cached profile has no matching attachment",
            ));
        }
    }
    let mut prepared = raw.prims.clone();
    let mut inverses = vec![None; raw.prims.len()];
    for (index, plan) in plans.iter().enumerate() {
        let Some(plan) = plan else { continue };
        let primitive = &mut prepared[index];
        let center = plan.center();
        let half = match plan.support() {
            ProfileSupport::Finite(bounds) => std::array::from_fn(|i| {
                ceil_to_f32((center[i] - bounds.minimum[i]).max(bounds.maximum[i] - center[i]))
            }),
            // Neither value is inferred from these unused transport hints.
            ProfileSupport::KnownEmpty | ProfileSupport::Unbounded => [0.0; 3],
        };
        if half.iter().any(|v| !v.is_finite()) {
            return Err(ProfileError::new(
                "PROFILE_SCENE_RANGE",
                "profile owner half extents exceed the finite scene metadata range",
            ));
        }
        primitive.bbox_center = center;
        primitive.half_extents = half;
        let world = Matrix4::from_column_slice(&primitive.world_matrix);
        let inverse = world.try_inverse().ok_or_else(|| {
            ProfileError::new("PROFILE_TRANSFORM", "profile owner transform is singular")
        })?;
        let mut centered = Matrix4::identity();
        for i in 0..3 {
            centered[(i, 3)] = -center[i];
        }
        let inverse = centered * inverse;
        if inverse.iter().any(|v| !v.is_finite()) {
            return Err(ProfileError::new(
                "PROFILE_TRANSFORM",
                "profile owner inverse is not finite",
            ));
        }
        inverses[index] = Some(std::array::from_fn(|i| inverse.as_slice()[i]));
    }
    Ok(Some(PreparedProfiles {
        prims: prepared,
        plans,
        inverses,
    }))
}

fn exact_lift(a: ProfilePlanLift, b: ProfilePlanLift) -> bool {
    match (a, b) {
        (ProfilePlanLift::Extrusion(a), ProfilePlanLift::Extrusion(b)) => {
            [
                a.units_to_model,
                a.depth,
                a.offset,
                a.cap_rounding,
                a.cap_smooth,
            ]
            .map(f64::to_bits)
                == [
                    b.units_to_model,
                    b.depth,
                    b.offset,
                    b.cap_rounding,
                    b.cap_smooth,
                ]
                .map(f64::to_bits)
                && a.cap_profile == b.cap_profile
        }
        (ProfilePlanLift::Revolution(a), ProfilePlanLift::Revolution(b)) => {
            [a.units_to_model, a.axis_u].map(f64::to_bits)
                == [b.units_to_model, b.axis_u].map(f64::to_bits)
                && a.closure == b.closure
        }
        _ => false,
    }
}

// Structural equality covers every ID, branch, ordering, role and header.
// Numeric token identity additionally distinguishes signed zero, preserving
// the exact immutable source/provenance packet rather than only its field.
fn exact_program(a: &ProfileProgramV1, b: &ProfileProgramV1) -> bool {
    fn pair(a: [f64; 2], b: [f64; 2]) -> bool {
        a.map(f64::to_bits) == b.map(f64::to_bits)
    }
    if a != b {
        return false;
    }
    a.instructions
        .iter()
        .zip(&b.instructions)
        .all(|(a, b)| match (&a.op, &b.op) {
            (
                ProfileOp::Circle {
                    center: a,
                    radius: ar,
                },
                ProfileOp::Circle {
                    center: b,
                    radius: br,
                },
            ) => pair(*a, *b) && ar.to_bits() == br.to_bits(),
            (
                ProfileOp::Box {
                    center: a,
                    half_extents: ah,
                },
                ProfileOp::Box {
                    center: b,
                    half_extents: bh,
                },
            ) => pair(*a, *b) && pair(*ah, *bh),
            (
                ProfileOp::HalfPlane {
                    origin: a,
                    normal: an,
                },
                ProfileOp::HalfPlane {
                    origin: b,
                    normal: bn,
                },
            ) => pair(*a, *b) && pair(*an, *bn),
            (ProfileOp::Combine { width: a, .. }, ProfileOp::Combine { width: b, .. }) => {
                a.to_bits() == b.to_bits()
            }
            (ProfileOp::Boundary { loops: a, .. }, ProfileOp::Boundary { loops: b, .. }) => {
                a.iter().zip(b).all(|(a, b)| {
                    a.spans.iter().zip(&b.spans).all(|(a, b)| {
                        if a.parameter_start.to_bits() != b.parameter_start.to_bits()
                            || a.parameter_end.to_bits() != b.parameter_end.to_bits()
                        {
                            return false;
                        }
                        match (&a.geometry, &b.geometry) {
                            (
                                ProfileSpanGeometry::Line { start: a, end: ae },
                                ProfileSpanGeometry::Line { start: b, end: be },
                            ) => pair(*a, *b) && pair(*ae, *be),
                            (
                                ProfileSpanGeometry::Arc {
                                    start: a,
                                    end: ae,
                                    center: ac,
                                    ..
                                },
                                ProfileSpanGeometry::Arc {
                                    start: b,
                                    end: be,
                                    center: bc,
                                    ..
                                },
                            ) => pair(*a, *b) && pair(*ae, *be) && pair(*ac, *bc),
                            _ => false,
                        }
                    })
                })
            }
            _ => false,
        })
}

fn validate_owner(primitive: &RawPrim) -> Result<()> {
    let geometry = [
        primitive.rounding,
        primitive.profile,
        primitive.chamfer_smooth,
        primitive.shape_param,
        primitive.bevel,
        primitive.bevel_profile,
        primitive.bevel_chamfer_smooth,
        primitive.taper,
    ];
    if geometry.iter().any(|&v| v != 0.0)
        || primitive.curve_plane_matrix.is_some()
        || primitive.curve_cyclic
        || primitive.curve_vert_start != 0
        || primitive.curve_vert_count != 0
        || primitive.grid != MeshGridRef::default()
    {
        return Err(ProfileError::new(
            "PROFILE_OWNER",
            "profile geometry is defined only by its program and explicit lift",
        ));
    }
    if primitive
        .material_color
        .iter()
        .chain([&primitive.material_blend, &primitive.material_mix])
        .any(|v| !v.is_finite())
    {
        return Err(ProfileError::new(
            "PROFILE_OWNER",
            "profile material lanes are not finite",
        ));
    }
    let matrix = &primitive.world_matrix;
    if matrix.iter().any(|v| !v.is_finite())
        || matrix[3] != 0.0
        || matrix[7] != 0.0
        || matrix[11] != 0.0
        || matrix[15] != 1.0
    {
        return Err(ProfileError::new(
            "PROFILE_TRANSFORM",
            "profile owner transform must be finite affine",
        ));
    }
    Ok(())
}

/// Reuse ordinary distance lanes, but never its legacy identity fallback.
/// The semantic inverse is retained separately; the GPU adapter validates its
/// own narrowing rather than making f32 geometry authoritative on the CPU.
pub(crate) fn resolve_owner(
    raw: &RawPrim,
    inverse: &[f64; 16],
    distance: Option<(f32, f32)>,
) -> Result<PrimIR> {
    let primitive = crate::transform::resolve_profile_owner(raw, inverse, distance);
    validate_owner_storage(&primitive)?;
    Ok(primitive)
}

pub(crate) fn validate_owner_storage(primitive: &PrimIR) -> Result<()> {
    if primitive
        .bbox_min
        .iter()
        .chain(&primitive.bbox_max)
        .any(|v| !v.is_finite())
    {
        return Err(ProfileError::new(
            "PROFILE_SCENE_RANGE",
            "profile owner bounds exceed the finite scene metadata range, including eliminated owners",
        ));
    }
    if !primitive.min_scale.is_finite()
        || primitive.min_scale <= 0.0
        || !primitive.dist_fidelity.is_finite()
        || primitive.dist_fidelity <= 0.0
    {
        return Err(ProfileError::new(
            "PROFILE_TRANSFORM",
            "profile owner distance scale is not representable by the scene",
        ));
    }
    Ok(())
}
