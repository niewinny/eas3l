use super::*;
use std::collections::BTreeMap;

pub fn check_policy(policy: PreparationPolicy) -> Result<()> {
    finite(&[policy.smooth_blend_floor, policy.primitive_round_limit])?;
    if policy.smooth_blend_floor < 0.0 || !(0.0..=1.0).contains(&policy.primitive_round_limit) {
        return Err(ModelingError::new(
            "PREPARATION_POLICY",
            "invalid smoothing preparation policy",
        ));
    }
    Ok(())
}
pub fn resolve_smooth(
    declarations: &[SmoothDeclaration],
    policy: PreparationPolicy,
) -> Result<Option<SmoothContext>> {
    check_policy(policy)?;
    let mut result = None;
    for d in declarations {
        finite(&[d.radius, d.profile, d.chamfer])?;
        if d.radius <= 0.0 {
            continue;
        }
        result = Some(SmoothContext {
            blend: d.radius.max(policy.smooth_blend_floor),
            profile: d.profile,
            chamfer: d.chamfer,
            override_all: d.override_all,
        });
    }
    Ok(result)
}
#[derive(Default, Debug)]
pub struct SmoothResolver {
    seen: BTreeMap<String, Option<SmoothContext>>,
}
impl SmoothResolver {
    pub fn enter(
        &mut self,
        source_id: &str,
        declarations: &[SmoothDeclaration],
        inherited: Option<SmoothContext>,
        policy: PreparationPolicy,
    ) -> Result<SmoothVisit> {
        if let Some(context) = self.seen.get(source_id) {
            return Ok(SmoothVisit {
                first_visit: false,
                context: *context,
            });
        }
        let context = resolve_smooth(declarations, policy)?.or(inherited);
        check_context(context)?;
        self.seen.insert(source_id.to_owned(), context);
        Ok(SmoothVisit {
            first_visit: true,
            context,
        })
    }
}
pub fn check_context(context: Option<SmoothContext>) -> Result<()> {
    if let Some(c) = context {
        finite(&[c.blend, c.profile, c.chamfer])?;
    }
    Ok(())
}
pub fn smooth_blend(use_smooth: bool, radius: f64, policy: PreparationPolicy) -> Result<f64> {
    check_policy(policy)?;
    finite(&[radius])?;
    Ok(if use_smooth {
        radius.max(policy.smooth_blend_floor)
    } else {
        0.0
    })
}
pub fn smooth_takes(
    context: Option<SmoothContext>,
    authored: f64,
    value: Option<f64>,
) -> Result<bool> {
    check_context(context)?;
    finite(&[authored])?;
    if let Some(v) = value {
        finite(&[v])?;
    }
    Ok(context.is_some_and(|c| c.override_all || authored < value.unwrap_or(c.blend)))
}
pub fn operation_code(operation: Option<&str>, smooth: bool) -> i32 {
    use eas3l_schema::booleans::*;
    let Some(operation) = operation else {
        return 0;
    };
    match (operation, smooth) {
        ("DIFFERENCE", false) => BOOL_OP_SUBTRACT as i32,
        ("DIFFERENCE", true) => BOOL_OP_SMOOTH_SUBTRACT as i32,
        ("INTERSECT", false) => BOOL_OP_INTERSECT as i32,
        ("INTERSECT", true) => BOOL_OP_SMOOTH_INTERSECT as i32,
        ("UNION", true) => BOOL_OP_SMOOTH_UNION as i32,
        _ => BOOL_OP_UNION as i32,
    }
}
pub fn prepare_join(
    input: &JoinSource,
    context: Option<SmoothContext>,
    policy: PreparationPolicy,
) -> Result<JoinParams> {
    check_policy(policy)?;
    finite(&[input.blend_radius, input.blend_profile, input.blend_smooth])?;
    let authored = if input.use_smooth {
        input.blend_radius
    } else {
        0.0
    };
    if smooth_takes(context, authored, None)? {
        let c = context.expect("smooth context took radius");
        return Ok(JoinParams {
            operation: operation_code(input.operation.as_deref(), true),
            blend: c.blend,
            blend_profile: c.profile,
            blend_smooth: c.chamfer,
        });
    }
    let blend = if input.floor_authored {
        smooth_blend(input.use_smooth, input.blend_radius, policy)?
    } else {
        authored
    };
    Ok(JoinParams {
        operation: operation_code(input.operation.as_deref(), input.use_smooth),
        blend,
        blend_profile: input.blend_profile,
        blend_smooth: if input.use_smooth {
            input.blend_smooth
        } else {
            0.0
        },
    })
}
pub fn primitive_smooth(
    context: Option<SmoothContext>,
    primitive_type: &str,
    rounding: f64,
    bevel: f64,
    half_extents: Vec3,
    min_scale: f64,
    policy: PreparationPolicy,
) -> Result<Option<PrimitiveOverrides>> {
    check_policy(policy)?;
    check_context(context)?;
    finite(&[rounding, bevel, min_scale])?;
    finite(&half_extents)?;
    // A profile's cap is an explicit authored-unit lift parameter. Inherited
    // Smooth still prepares Boolean joins, but cannot rewrite that source
    // through ordinary primitive rounding/bevel transport lanes.
    if primitive_type == "PROFILE" {
        return Ok(None);
    }
    let Some(ctx) = context else {
        return Ok(None);
    };
    let local = if min_scale > 1e-6 {
        ctx.blend / min_scale
    } else {
        ctx.blend
    };
    let radius = local.min(
        policy.primitive_round_limit
            * half_extents
                .map(f64::abs)
                .into_iter()
                .fold(f64::INFINITY, f64::min),
    );
    let mut out = PrimitiveOverrides::default();
    if smooth_takes(context, rounding, Some(radius))? {
        out.rounding = Some(radius);
        out.profile = Some(ctx.profile);
        out.chamfer_smooth = Some(ctx.chamfer);
    }
    if smooth_takes(context, bevel, Some(radius))? {
        out.bevel = Some(radius);
        out.bevel_profile = Some(ctx.profile);
        out.bevel_chamfer_smooth = Some(ctx.chamfer);
    }
    if primitive_type == "LATHE" {
        out.profile_rounding = Some(radius);
    }
    Ok(if out == PrimitiveOverrides::default() {
        None
    } else {
        Some(out)
    })
}
pub fn prepare_fold(
    source_idx: i32,
    target_idx: i32,
    input: &ModifierInput,
    context: Option<SmoothContext>,
    policy: PreparationPolicy,
) -> Result<LegacyModifier> {
    use eas3l_schema::modifiers::*;
    check_policy(policy)?;
    check_context(context)?;
    let mut raw = LegacyModifier {
        source_idx,
        target_idx,
        ..Default::default()
    };
    match input {
        ModifierInput::Boolean {
            join,
            material_blend,
        }
        | ModifierInput::Carve {
            join,
            offset: material_blend,
        } => {
            finite(&[*material_blend])?;
            let mut join = join.clone();
            if matches!(input, ModifierInput::Carve { .. }) {
                join.operation = Some("DIFFERENCE".into());
            }
            let p = prepare_join(&join, context, policy)?;
            raw.modifier_type = MOD_BOOLEAN as i32;
            raw.operation = p.operation;
            raw.blend = p.blend;
            raw.blend_profile = p.blend_profile;
            raw.blend_smooth = p.blend_smooth;
            if matches!(input, ModifierInput::Carve { .. }) {
                raw.emboss_radius = Some(*material_blend);
                raw.material_blend = Some(-1.0);
            } else {
                raw.material_blend = Some(*material_blend);
            }
        }
        ModifierInput::Solidify { thickness } => {
            finite(&[*thickness])?;
            raw.modifier_type = MOD_SOLIDIFY as i32;
            raw.target_idx = 0;
            raw.operation = 6;
            raw.blend = *thickness;
        }
        ModifierInput::Displace {
            strength,
            mode,
            outer,
            inner,
            color_edge,
        } => {
            finite(&[
                *strength,
                outer.radius,
                outer.profile,
                outer.smooth,
                inner.radius,
                inner.profile,
                inner.smooth,
            ])?;
            let edge = |e: &EdgeInput| -> Result<EdgeInput> {
                Ok(if smooth_takes(context, e.radius, None)? {
                    let c = context.unwrap();
                    EdgeInput {
                        radius: c.blend,
                        profile: c.profile,
                        smooth: c.chamfer,
                    }
                } else {
                    e.clone()
                })
            };
            let outer = edge(outer)?;
            let inner = edge(inner)?;
            raw.modifier_type = MOD_EMBOSS as i32;
            raw.blend = if mode == "EMBOSS" {
                *strength
            } else {
                -strength
            };
            raw.blend_profile = outer.profile;
            raw.blend_smooth = outer.smooth;
            raw.emboss_radius = Some(outer.radius);
            raw.emboss_inner_radius = Some(inner.radius);
            raw.emboss_inner_profile = Some(inner.profile);
            raw.emboss_inner_smooth = Some(inner.smooth);
            raw.material_blend = Some(if *color_edge { 1.0 } else { 0.0 });
        }
        ModifierInput::Scope { .. } => {
            return Err(ModelingError::new(
                "PREPARATION_INPUT",
                "scope modifier requires scope preparation",
            ))
        }
    }
    raw.to_raw()?;
    Ok(raw)
}
