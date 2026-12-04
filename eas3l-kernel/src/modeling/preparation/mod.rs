//! Reusable source modifier preparation. The caller extracts source properties
//! and resolved matrices; these services own smoothing, units, frames and lane
//! preparation. Chisel's sticky smoothing floor is an explicit caller policy.
//! The legacy raw array remains separate from authored whole-field hard arrays.
mod field_array;
mod lattice;
pub(crate) mod math;
mod scopes;
mod smooth;
mod sweep;
mod types;

use crate::modeling::{Matrix4, ModelingError, Result};
pub use scopes::{euler_rotation, prepare_infill, prepare_scope, shifted_bend_frame};
pub use smooth::*;
pub use types::*;

/// Maximum authored points accepted by one preparation request. Generated
/// output is also checked against the compiler's scope-slot budget. Inputs are
/// never shortened to fit either bound.
pub const MAX_PREPARATION_POINTS: usize = eas3l_schema::limits::MAX_MIRRORS;

pub(super) fn finite(values: &[f64]) -> Result<()> {
    if values.iter().any(|v| !v.is_finite()) {
        Err(ModelingError::new(
            "PREPARATION_INPUT",
            "preparation values must be finite",
        ))
    } else {
        Ok(())
    }
}
fn narrow_lane(v: f64) -> Result<f32> {
    let narrowed = v as f32;
    if v.is_finite() && narrowed.is_finite() {
        Ok(narrowed)
    } else {
        Err(ModelingError::new(
            "PREPARATION_RANGE",
            "prepared lane is outside finite f32 range",
        ))
    }
}
pub fn field_scale(matrix: &Matrix4) -> Result<f64> {
    finite(matrix)?;
    let value = eas3l_compile::transform::source_field_scale(matrix);
    finite(&[value])?;
    Ok(value)
}
pub fn scale_moved(recorded: f64, diagonal: Option<Vec3>, matrix: &Matrix4) -> Result<bool> {
    finite(&[recorded])?;
    finite(matrix)?;
    let mut effective = *matrix;
    if let Some(diagonal) = diagonal {
        finite(&diagonal)?;
        for c in 0..3 {
            for r in 0..3 {
                effective[c * 4 + r] *= diagonal[c];
            }
        }
    }
    let live = field_scale(&effective)?;
    Ok((live - recorded).abs() > 1e-6 * recorded.abs().max(live.abs()))
}
impl LegacyScope {
    /// Shared final numeric-to-field lane conversion. No frame normalization or
    /// width policy is implicit at this boundary.
    pub fn to_slot(&self) -> Result<eas3l_model::ScopeSlot> {
        let row = |v: Vec3, w: f64| -> Result<[f32; 4]> {
            Ok([
                narrow_lane(v[0])?,
                narrow_lane(v[1])?,
                narrow_lane(v[2])?,
                narrow_lane(w)?,
            ])
        };
        Ok(eas3l_model::ScopeSlot {
            origin: row(self.origin, self.taper.unwrap_or(0.0))?,
            axis_x: row(self.axis_x, 0.0)?,
            axis_y: row(self.axis_y, 0.0)?,
            axis_z: row(self.axis_z, 0.0)?,
            flags: self.flags,
            flip_flags: self.flip_flags,
            blend_radius: narrow_lane(self.blend_radius.unwrap_or(0.0))?,
            _pad5: self.pad5.unwrap_or(0),
        })
    }
    pub fn from_numeric(origin: Vec3, axes: [Vec3; 3]) -> Self {
        math::slot(origin, axes)
    }
}
impl PreparedScope {
    fn validate(&self) -> Result<()> {
        if self.fence.len() + usize::from(self.entry.is_some()) > eas3l_schema::limits::MAX_MIRRORS
        {
            return Err(ModelingError::new(
                "CAPACITY",
                "complete prepared scope exceeds MAX_MIRRORS",
            ));
        }
        for entry in self.entry.iter().chain(&self.fence) {
            entry.to_slot()?;
            if let Some(value) = entry.array_smooth {
                narrow_lane(value)?;
            }
        }
        for value in [self.blend, self.blend_profile, self.blend_smooth] {
            narrow_lane(value)?;
        }
        Ok(())
    }
    pub fn to_modifier(&self, source_idx: i32) -> LegacyModifier {
        use eas3l_schema::modifiers::*;
        let mut raw = LegacyModifier {
            modifier_type: self.modifier_type,
            source_idx,
            target_idx: self.target_idx,
            blend: self.blend,
            blend_profile: self.blend_profile,
            blend_smooth: self.blend_smooth,
            ..Default::default()
        };
        match self.modifier_type as u32 {
            MOD_MIRROR => raw.mirror_entry = self.entry.clone(),
            MOD_ARRAY | MOD_FIELD_ARRAY => raw.array_entry = self.entry.clone(),
            MOD_BISECT => raw.bisect_entry = self.entry.clone(),
            MOD_INFILL => raw.infill_entry = self.entry.clone(),
            _ => raw.deform_entry = self.entry.clone(),
        }
        if !self.fence.is_empty() {
            raw.bisect_fence = Some(self.fence.clone());
        }
        raw
    }
}
impl LegacyModifier {
    pub fn to_raw(&self) -> Result<eas3l_model::RawModifier> {
        let narrow = |v: f64| -> Result<f32> {
            let n = v as f32;
            if v.is_finite() && n.is_finite() {
                Ok(n)
            } else {
                Err(ModelingError::new(
                    "PREPARATION_RANGE",
                    "modifier lane is outside finite f32 range",
                ))
            }
        };
        let entry = self
            .mirror_entry
            .as_ref()
            .or(self.array_entry.as_ref())
            .or(self.deform_entry.as_ref())
            .or(self.bisect_entry.as_ref())
            .or(self.infill_entry.as_ref());
        Ok(eas3l_model::RawModifier {
            modifier_type: self.modifier_type,
            source_idx: self.source_idx,
            target_idx: self.target_idx,
            operation: self.operation,
            blend: narrow(self.blend)?,
            blend_profile: narrow(self.blend_profile)?,
            blend_smooth: narrow(self.blend_smooth)?,
            material_blend: narrow(self.material_blend.unwrap_or(1.0))?,
            emboss_radius: narrow(self.emboss_radius.unwrap_or(0.0))?,
            emboss_inner_radius: narrow(self.emboss_inner_radius.unwrap_or(0.0))?,
            emboss_inner_profile: narrow(self.emboss_inner_profile.unwrap_or(0.0))?,
            emboss_inner_smooth: narrow(self.emboss_inner_smooth.unwrap_or(0.0))?,
            slot_entry: entry.map(LegacyScope::to_slot).transpose()?,
            fence_entries: self
                .bisect_fence
                .as_deref()
                .unwrap_or(&[])
                .iter()
                .map(LegacyScope::to_slot)
                .collect::<Result<Vec<_>>>()?,
        })
    }
}
pub fn prepare(request: PreparationRequest) -> Result<PreparationReply> {
    use PreparationRequest::*;
    Ok(match request {
        ResolveSmooth {
            declarations,
            policy,
        } => PreparationReply::Context(resolve_smooth(&declarations, policy)?),
        SmoothBlend {
            use_smooth,
            radius,
            policy,
        } => PreparationReply::Scalar(smooth_blend(use_smooth, radius, policy)?),
        SmoothTakes {
            context,
            authored,
            value,
        } => PreparationReply::Bool(smooth_takes(context, authored, value)?),
        PrimitiveSmooth {
            context,
            primitive_type,
            rounding,
            bevel,
            half_extents,
            min_scale,
            policy,
        } => PreparationReply::Primitive(primitive_smooth(
            context,
            &primitive_type,
            rounding,
            bevel,
            half_extents,
            min_scale,
            policy,
        )?),
        Join {
            context,
            operation,
            use_smooth,
            blend_radius,
            blend_profile,
            blend_smooth,
            floor_authored,
            policy,
        } => PreparationReply::Join(prepare_join(
            &JoinSource {
                operation,
                use_smooth,
                blend_radius,
                blend_profile,
                blend_smooth,
                floor_authored,
            },
            context,
            policy,
        )?),
        Displace {
            context,
            strength,
            mode,
            outer,
            inner,
            color_edge,
            policy,
        } => PreparationReply::Modifier(Some(Box::new(prepare_fold(
            0,
            0,
            &ModifierInput::Displace {
                strength,
                mode,
                outer,
                inner,
                color_edge,
            },
            context,
            policy,
        )?))),
        FieldScale { matrix } => PreparationReply::Scalar(field_scale(&matrix)?),
        EulerRotation { angles } => PreparationReply::EulerRotation(types::EulerRotation {
            rows: euler_rotation(angles)?,
        }),
        ScaleMoved {
            recorded_scale,
            diagonal,
            matrix,
        } => PreparationReply::Bool(scale_moved(recorded_scale, diagonal, &matrix)?),
        Scope {
            input,
            context,
            policy,
        } => PreparationReply::Scope(prepare_scope(&input, context, policy)?),
        Modifier {
            source_idx,
            target_idx,
            context,
            policy,
            input,
        } => PreparationReply::Modifier(match input {
            ModifierInput::Scope { input } => prepare_scope(&input, context, policy)?
                .map(|scope| Box::new(scope.to_modifier(source_idx))),
            input => Some(Box::new(prepare_fold(
                source_idx, target_idx, &input, context, policy,
            )?)),
        }),
    })
}
