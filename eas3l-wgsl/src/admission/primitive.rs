//! Numeric range proofs follow the selected WGSL formula, not a source box
//! guess. Payload families are admitted only when their own proof is present.

use super::{numeric, point_bound, rounded_bound, scalar_bound, GpuTapeError, GpuTapeErrorKind};
use eas3l_compile::ir::{ChainIR, PrimIR};
use eas3l_schema::{primitives::*, tape::InstructionEntry};

fn unsupported(primitive: &PrimIR, at: usize, detail: &str) -> GpuTapeError {
    GpuTapeError {
        kind: GpuTapeErrorKind::UnsupportedTape,
        instruction: Some(at),
        message: format!(
            "primitive {} has no admitted {detail} range proof",
            primitive.prim_type
        ),
    }
}

fn norm(absolute: [f64; 3], at: usize) -> Result<f64, GpuTapeError> {
    let _ = point_bound(absolute, at)?;
    Ok(rounded_bound(
        absolute.into_iter().map(|x| x * x).sum::<f64>().sqrt(),
    ))
}

fn extended(profile: f32) -> bool {
    (4.5..13.5).contains(&profile) || (31.5..63.5).contains(&profile)
}

fn profile_power(positive: &[f64], profile: f32, at: usize) -> Result<(), GpuTapeError> {
    let power = if profile > 3.5 {
        8
    } else if profile > 2.5 {
        3
    } else if profile > 1.5 {
        4
    } else {
        2
    };
    scalar_bound(
        positive.iter().map(|x| x.powi(power)).sum(),
        at,
        "primitive profile power",
    )?;
    Ok(())
}

fn channels(
    values: &[f64],
    profile: f32,
    radius: f32,
    smoothing: f32,
    factor: f64,
    at: usize,
) -> Result<f64, GpuTapeError> {
    let largest = values.iter().copied().fold(0.0, f64::max);
    if radius >= 0.0001 && extended(profile) {
        return super::operations::combine(largest, largest, radius, profile, smoothing, at);
    }
    profile_power(values, profile, at)?;
    // Every standard Lp norm is <=L1. A chamfer plane multiplies the
    // component sum by its bounded angle factor; at most four smoothing
    // maxima each add <=s/4. The interior term is accounted for separately.
    scalar_bound(
        rounded_bound(values.iter().sum::<f64>() * factor.max(1.0) + f64::from(smoothing.max(0.0))),
        at,
        "profile channel range",
    )
}

fn cone(primitive: &PrimIR, local: [f64; 3], at: usize) -> Result<f64, GpuTapeError> {
    let [x, y, h] = primitive.half_extents.map(f64::from);
    let r = x.min(y);
    let r2 = scalar_bound(
        (r * f64::from(primitive.shape_param)).abs(),
        at,
        "Cone top radius",
    )?;
    if primitive.shape_param < 0.0 {
        return Err(unsupported(primitive, at, "negative Cone cap"));
    }
    let radial = norm([local[0], local[1], 0.0], at)?;
    if h < 0.001 {
        return Ok(radial + r.max(r2) + local[2] + 0.001);
    }
    let direction = [(r2 - r).abs(), 2.0 * h, 0.0];
    let length = norm(direction, at)?;
    let denominator = f64::from(2.0_f32 * primitive.half_extents[2]).powi(2)
        * (1.0 - 16.0 * f64::from(f32::EPSILON));
    let numerator = scalar_bound(
        (r2 + radial) * direction[0] + (h + local[2]) * direction[1],
        at,
        "Cone projection numerator",
    )?;
    scalar_bound(numerator / denominator, at, "Cone projection quotient")?;
    if primitive.rounding < 0.0001 {
        return norm(
            [radial + r2 + direction[0], local[2] + h + direction[1], 0.0],
            at,
        );
    }
    let rounding = f64::from(primitive.rounding);
    let wall = radial + r + h + local[2] + rounding;
    if extended(primitive.profile) {
        return super::operations::combine(
            wall,
            wall,
            primitive.rounding,
            primitive.profile,
            primitive.chamfer_smooth,
            at,
        );
    }
    // Shrunk radii use rounding*(L+/-r1-/+r2)/(2*h). The projection
    // quotient executes before clamp, and must be finite independently.
    let shift = scalar_bound(
        rounding * (length + r + r2) / (2.0 * h),
        at,
        "Cone shrunk radius shift",
    )?;
    let r1s = r + shift + 0.001;
    let r2s = r2 + shift;
    let hr = h + rounding + 0.001;
    let projection = scalar_bound(
        (r2s + radial) * (r1s + r2s) + (hr + local[2]) * (2.0 * hr),
        at,
        "rounded Cone projection numerator",
    )?;
    scalar_bound(projection / 4e-6, at, "rounded Cone projection quotient")?;
    let iq = norm([radial + r1s + 2.0 * r2s, local[2] + 3.0 * hr, 0.0], at)?;
    let profiled = channels(
        &[wall, wall],
        primitive.profile,
        primitive.rounding,
        primitive.chamfer_smooth,
        500.0,
        at,
    )?;
    scalar_bound(iq.max(profiled) + rounding, at, "Cone field range")
}

fn bevel_family(primitive: &PrimIR, local: [f64; 3], at: usize) -> Result<f64, GpuTapeError> {
    let half = primitive.half_extents.map(f64::from);
    let bevel = f64::from(primitive.bevel.max(0.0));
    let cap = f64::from(primitive.rounding.max(0.0));
    let mut point = local;
    if primitive.prim_type == PRIM_PRISM {
        if primitive.taper < 0.0 {
            return Err(unsupported(primitive, at, "negative Prism own-Taper"));
        }
        let radius = norm([half[0], half[1], 0.0], at)?;
        let numerator = scalar_bound(
            f64::from(primitive.taper) * (2.0 * radius + 3.0 * bevel),
            at,
            "Prism Taper numerator",
        )?;
        let slope = scalar_bound(
            numerator / (2.0 * half[2]).max(1e-6),
            at,
            "Prism Taper slope",
        )?;
        scalar_bound(
            1.0 + 0.5 * slope * slope + slope * (1.0 + 0.25 * slope * slope).sqrt(),
            at,
            "Prism Taper correction",
        )?;
        // taperSlice is explicitly floored at the encoded .001. The
        // division executes even when select later chooses plain p.xy.
        let minimum = if primitive.taper == 0.0 {
            1.0
        } else {
            f64::from((1.0_f32 - primitive.taper).max(0.001).next_down())
        };
        point[0] = rounded_bound(point[0] / minimum);
        point[1] = rounded_bound(point[1] / minimum);
        let _ = point_bound(point, at)?;
        if !(primitive.shape_param + 0.5).is_finite()
            || primitive.shape_param + 0.5 >= i32::MAX as f32
        {
            return Err(numeric(at, "Prism side count cannot be converted to i32"));
        }
    }
    if primitive.prim_type == PRIM_TRAPEZOID {
        let ratio = f64::from(primitive.shape_param);
        let dx = scalar_bound((half[0] * (1.0 - ratio)).abs(), at, "Trapezoid wall width")?;
        let dy = scalar_bound((half[1] * (1.0 - ratio)).abs(), at, "Trapezoid wall width")?;
        let z = (2.0 * half[2]).max(0.0001);
        let _ = norm([dx, dy, z], at)?;
        scalar_bound(
            (point[0] + half[0]) * z + (point[2] + half[2]) * dx,
            at,
            "Trapezoid wall numerator",
        )?;
        scalar_bound(
            (point[1] + half[1]) * z + (point[2] + half[2]) * dy,
            at,
            "Trapezoid wall numerator",
        )?;
        if !(0.0..=1.0).contains(&ratio) {
            return Err(unsupported(
                primitive,
                at,
                "non-conservative Trapezoid cap ratio",
            ));
        }
    }
    let extent = half.into_iter().sum::<f64>();
    let raw = scalar_bound(
        point.into_iter().sum::<f64>() + extent,
        at,
        "bevel-family wall distance",
    )?;
    let exterior = channels(
        &[raw + bevel; 3],
        primitive.bevel_profile,
        primitive.bevel,
        primitive.bevel_chamfer_smooth,
        2.0,
        at,
    )?;
    let side = scalar_bound(
        raw + bevel + exterior + bevel,
        at,
        "bevel-family side range",
    )?;
    let axial = point[2] + half[2];
    let cap_exterior = channels(
        &[side + cap, axial + cap],
        primitive.profile,
        primitive.rounding,
        primitive.chamfer_smooth,
        2.0,
        at,
    )?;
    scalar_bound(
        side.max(axial) + cap + cap_exterior + cap,
        at,
        "bevel-family cap range",
    )
}

fn constructed_box(
    primitive: &PrimIR,
    local: [f64; 3],
    ins: &InstructionEntry,
    at: usize,
) -> Result<f64, GpuTapeError> {
    let axis = (ins.pad0 - 1) as usize;
    let half = primitive.half_extents.map(f64::from);
    let h = [half[(axis + 1) % 3], half[(axis + 2) % 3], half[axis]];
    let p = [local[(axis + 1) % 3], local[(axis + 2) % 3], local[axis]];
    let s0 = f64::from(ins.blend);
    let k = f64::from(ins.profile);
    let origins = [f64::from(ins.smooth), f64::from(ins.aux1)];
    let _ = scalar_bound(s0.abs() + k.abs() * h[2], at, "constructed Box axial scale")?;
    if s0 - k.abs() * h[2] <= 0.0 {
        return Err(unsupported(
            primitive,
            at,
            "nonpositive constructed Box scale",
        ));
    }
    let rounding = f64::from(primitive.rounding.max(0.0));
    let mut z_bound = h[2] + rounding;
    let mut side = [0.0; 2];
    let mut coordinate = [0.0; 2];
    let mut slope_bound = [0.0; 2];
    for i in 0..2 {
        let base = scalar_bound(
            origins[i].abs() * (1.0 - s0).abs() + h[i] * s0.abs(),
            at,
            "constructed Box face offset",
        )?;
        let slope = scalar_bound(
            (h[i] + origins[i].abs()) * k.abs(),
            at,
            "constructed Box face slope",
        )?;
        let norm = (1.0 + scalar_bound(slope * slope, at, "constructed Box slope norm")?).sqrt();
        let _ = scalar_bound(
            2.0 * h[i] * (s0 + k.abs() * h[2]),
            at,
            "constructed Box inradius numerator",
        )?;
        let width_scale = scalar_bound(
            2.0 * h[i] * s0.abs() + 2.0 * rounding * norm,
            at,
            "constructed Box width",
        )?;
        let width_slope = 2.0 * h[i] * k;
        if width_slope != 0.0 {
            scalar_bound(
                width_scale / width_slope.abs(),
                at,
                "constructed Box slice-limit quotient",
            )?;
            // Only a negative width with a positive width slope can push
            // the lower slice beyond the authored interval. Other limits
            // are clipped by upper=max(upper,lower).
            let width_lower = 2.0 * h[i] * s0
                - 2.0 * rounding * norm
                - (rounded_bound(width_scale) - width_scale);
            if width_slope > 0.0 && width_lower < 0.0 {
                z_bound = z_bound.max(-width_lower / width_slope);
            }
        }
        side[i] = scalar_bound(
            base + slope * p[2] + p[i],
            at,
            "constructed Box wall numerator",
        )?;
        coordinate[i] = base + rounding * norm;
        slope_bound[i] = slope;
    }
    let z = scalar_bound(z_bound, at, "constructed Box slice interval")?;
    let delta = [
        p[0] + coordinate[0] + slope_bound[0] * z,
        p[1] + coordinate[1] + slope_bound[1] * z,
        p[2] + z,
    ];
    let exterior = norm(delta, at)?;
    scalar_bound(
        p[2] + slope_bound[0] * (p[0] + coordinate[0]) + slope_bound[1] * (p[1] + coordinate[1]),
        at,
        "constructed Box stationary numerator",
    )?;
    let profile = channels(
        &[
            side[0] + rounding,
            side[1] + rounding,
            p[2] + h[2] + rounding,
        ],
        primitive.profile,
        primitive.rounding,
        primitive.chamfer_smooth,
        1.0,
        at,
    )?;
    scalar_bound(
        exterior.max(profile) + rounding + h.into_iter().sum::<f64>(),
        at,
        "constructed Box field range",
    )
}

pub(super) fn magnitude(
    chain: &ChainIR,
    primitive: &PrimIR,
    local: [f64; 3],
    instruction: &InstructionEntry,
    at: usize,
) -> Result<f64, GpuTapeError> {
    let half = primitive.half_extents.map(f64::from);
    let scaled = |value| {
        scalar_bound(
            rounded_bound(value * f64::from(primitive.min_scale)),
            at,
            "primitive scaled value",
        )
    };
    let radius = half[0].min(half[1]);
    match primitive.prim_type {
        PRIM_SPHERE => {
            // sdSphere = length(local)-min(half); triangle inequality.
            scaled(norm(local, at)? + radius.min(half[2]))
        }
        PRIM_CAPSULE => {
            // Clamping z to [-h,h] cannot increase its absolute remainder.
            scaled(norm(local, at)? + radius)
        }
        PRIM_TORUS => {
            let outer = half[0].min(half[2]);
            let minor = half[1].min(outer * 0.5);
            let major = outer - minor;
            let q = [norm([local[0], 0.0, local[2]], at)? + major, local[1], 0.0];
            scaled(norm(q, at)? + minor)
        }
        PRIM_BOX | PRIM_CYLINDER => {
            if primitive.prim_type == PRIM_BOX && (1..=3).contains(&instruction.pad0) {
                return scaled(constructed_box(primitive, local, instruction, at)?);
            }
            let rounding = f64::from(primitive.rounding).max(0.0);
            let rounded = primitive.rounding >= 0.0001;
            let local = if primitive.prim_type == PRIM_CYLINDER {
                [norm([local[0], local[1], 0.0], at)?, local[2], 0.0]
            } else {
                local
            };
            let dimensions = if primitive.prim_type == PRIM_CYLINDER {
                [radius, half[2], 0.0]
            } else {
                half
            };
            if !rounded {
                // q+=max(abs(p)-half,0) <= abs(p); |interior|<=max(half).
                return scaled(norm(local, at)? + dimensions.into_iter().fold(0.0, f64::max));
            }
            let positive = local.map(|x| rounded_bound(x + rounding));
            if extended(primitive.profile) {
                let channel = channels(
                    &positive,
                    primitive.profile,
                    primitive.rounding,
                    primitive.chamfer_smooth,
                    1.0,
                    at,
                )?;
                return scaled(channel + dimensions.into_iter().sum::<f64>() + rounding);
            }
            profile_power(&positive, primitive.profile, at)?;
            // Every Lp exterior (p>=1) is bounded by L1. Chamfer plane
            // coefficients INV_SQRT2 and CHAMFER_CORNER are both below1.
            // Box uses at most4 smax calls, each adding <=smooth/4;
            // cylinder uses at most2. The L1 bound covers all those planes.
            let smoothing = if (0.5..=1.5).contains(&primitive.profile)
                && primitive.chamfer_smooth >= 0.001
                && f64::from(primitive.chamfer_smooth) < rounding * 0.5
            {
                f64::from(primitive.chamfer_smooth)
            } else {
                0.0
            };
            let interior = dimensions.into_iter().fold(0.0, f64::max) + rounding;
            scaled(interior + positive.into_iter().sum::<f64>() + smoothing + rounding)
        }
        PRIM_MESH | PRIM_SCREW | PRIM_CURVE | PRIM_CURVE_TUBE | PRIM_CURVE_RAIL
        | PRIM_CURVE_REVOLVE | PRIM_NGON | PRIM_TEXT => {
            super::payload::magnitude(chain, primitive, local, at)
        }
        PRIM_CONE => scaled(cone(primitive, local, at)?),
        PRIM_PRISM | PRIM_TRAPEZOID | PRIM_OBLONG => scaled(bevel_family(primitive, local, at)?),
        _ => Err(unsupported(primitive, at, "encoded analytic family")),
    }
    .and_then(|value| {
        if value.is_finite() {
            Ok(value)
        } else {
            Err(numeric(at, "primitive value range is nonfinite"))
        }
    })
}
