//! Profile construction delegates all field import, lifting and support to the
//! common compiler. Source packets retain the unmodified authored description.
use super::{SourceBounds, SourceControls, SourceInput, SourceSpec};
use crate::modeling::{ModelingError, Result};
use eas3l_compile::profile::{CheckedProfileProgram, ProfilePlan, ProfilePlanLift, ProfileSupport};
use eas3l_model::{profile::*, RawPrim};
use std::sync::Arc;

pub(super) struct BuiltProfileSource {
    pub attachment: Arc<RawProfileSource>,
    pub plan: Arc<ProfilePlan>,
    pub primitive: RawPrim,
    pub bounds: Option<SourceBounds>,
}

pub(super) fn validate_controls(controls: &SourceControls) -> Result<()> {
    if *controls != SourceControls::default() {
        return Err(ModelingError::new(
            "PROFILE_CONTROLS",
            "profile geometry controls must be default; use the program and explicit lift cap rounding",
        ));
    }
    Ok(())
}

pub(super) fn build(spec: &SourceSpec, mut primitive: RawPrim) -> Result<BuiltProfileSource> {
    validate_controls(&spec.controls)?;
    if spec.datum != [0.0; 3] || spec.place != [0.0; 3] {
        return Err(ModelingError::new(
            "PROFILE_PLACEMENT",
            "profile placement uses matrix; datum and place must be zero",
        ));
    }
    let SourceInput::Profile {
        program,
        units_to_model,
        lift,
    } = &spec.input
    else {
        unreachable!()
    };
    let checked = CheckedProfileProgram::import(program)
        .map_err(|e| ModelingError::new(&e.code, e.message))?;
    let plan = ProfilePlan::lifted(&checked, ProfilePlanLift::new(*units_to_model, *lift))
        .map_err(|e| ModelingError::new(&e.code, e.message))?;
    let bounds = match plan.support() {
        ProfileSupport::Finite(bounds) => {
            let center = plan.center();
            Some(SourceBounds {
                center,
                half_extents: std::array::from_fn(|i| {
                    (bounds.maximum[i] - center[i]).max(center[i] - bounds.minimum[i])
                }),
            })
        }
        ProfileSupport::KnownEmpty | ProfileSupport::Unbounded => None,
    };
    primitive.prim_type = eas3l_schema::primitives::PRIM_PROFILE;
    primitive.bbox_center = plan.center();
    primitive.half_extents = [0.0; 3];
    if let Some(bounds) = bounds {
        for (axis, value) in bounds.half_extents.into_iter().enumerate() {
            // These lanes are hints, not the support certificate. In particular
            // a finite f64 slab may have a zero f32 half hint; the common
            // compiler rederives its real support from the retained plan.
            primitive.half_extents[axis] =
                crate::modeling::validate::number(value, "profile bounds hint")?;
        }
    }
    // Geometry lives exclusively in the attachment. In particular, cap rounding
    // must not enter the old generic primitive-rounding or curve-packing paths.
    primitive.rounding = 0.0;
    primitive.profile = 0.0;
    primitive.chamfer_smooth = 0.0;
    primitive.bevel = 0.0;
    primitive.bevel_profile = 0.0;
    primitive.bevel_chamfer_smooth = 0.0;
    primitive.taper = 0.0;
    primitive.shape_param = 0.0;
    primitive.min_scale_unused = 0.0;
    primitive.curve_cyclic = false;
    primitive.curve_vert_start = 0;
    primitive.curve_vert_count = 0;
    primitive.curve_plane_matrix = None;
    primitive.grid = eas3l_model::MeshGridRef::default();
    validate_placement(&primitive, bounds)?;
    Ok(BuiltProfileSource {
        attachment: Arc::new(RawProfileSource {
            prim_index: 0,
            program: program.clone(),
            units_to_model: *units_to_model,
            lift: *lift,
        }),
        plan,
        primitive,
        bounds,
    })
}

pub(super) fn validate_placement(primitive: &RawPrim, bounds: Option<SourceBounds>) -> Result<()> {
    crate::modeling::validate::matrix(&primitive.world_matrix, false)?;
    if let Some(bounds) = bounds {
        for row in 0..3 {
            let center = (0..3)
                .map(|col| primitive.world_matrix[col * 4 + row] * bounds.center[col])
                .sum::<f64>()
                + primitive.world_matrix[12 + row];
            let reach = (0..3)
                .map(|col| primitive.world_matrix[col * 4 + row].abs() * bounds.half_extents[col])
                .sum::<f64>();
            for value in [
                center - reach - eas3l_compile::transform::BBOX_PADDING,
                center + reach + eas3l_compile::transform::BBOX_PADDING,
            ] {
                crate::modeling::validate::number(value, "profile world bounds")?;
            }
        }
    }
    Ok(())
}
