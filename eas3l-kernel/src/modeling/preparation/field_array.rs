//! Preparation of the finite complete-field source descriptor only. Its
//! compiler/VM activation is a separate contract; this module emits no tape.
use super::math::{cross, dot, scale, slot, sub};
use super::*;
use eas3l_schema::modifiers::MOD_FIELD_ARRAY;

fn invalid(message: &str) -> ModelingError {
    ModelingError::new("PREPARATION_INPUT", message)
}

fn affine(matrix: &Matrix4) -> Result<()> {
    if matrix[3] != 0.0 || matrix[7] != 0.0 || matrix[11] != 0.0 || matrix[15] != 1.0 {
        return Err(invalid(
            "FieldArray requires affine owner and pivot matrices",
        ));
    }
    Ok(())
}

/// Scaling before the length avoids overflow/underflow and introduces no
/// model-unit floor. A collapsed direction has no substitute/default axis.
fn unit(vector: Vec3) -> Result<Vec3> {
    finite(&vector)?;
    let magnitude = vector.iter().map(|v| v.abs()).fold(0.0, f64::max);
    if magnitude == 0.0 {
        return Err(invalid("FieldArray Circle frame has a collapsed direction"));
    }
    let scaled = vector.map(|v| v / magnitude);
    let length = dot(scaled, scaled).sqrt();
    Ok(scaled.map(|v| v / length))
}

fn column(matrix: &Matrix4, index: usize) -> Vec3 {
    std::array::from_fn(|row| matrix[4 * index + row])
}

fn circle_basis(frame: &Matrix4, axis: usize) -> Result<[Vec3; 3]> {
    let normal = unit(column(frame, axis))?;
    let zero_index = if axis == 2 { 0 } else { 2 };
    let candidate = unit(column(frame, zero_index))?;
    // The cross check also rejects exactly parallel normalized inputs when
    // dot-product rounding would otherwise leave a spurious residual.
    unit(cross(normal, candidate))?;
    let projected = unit(sub(candidate, scale(normal, dot(candidate, normal))))?;
    // Reorthogonalize the Gram-Schmidt result, preserving its zero direction
    // and the selected normal even for a signed/sheared owner frame. These
    // are proper rotations; the unused owner column cannot add reflection.
    let side = unit(cross(normal, projected))?;
    let zero = unit(cross(side, normal))?;
    Ok([normal, zero, cross(normal, zero)])
}

pub(super) fn prepare(input: &ScopeInput, context: Option<SmoothContext>) -> Result<PreparedScope> {
    let ScopeSpec::FieldArray {
        array_type,
        count,
        axis,
        use_relative,
        relative_offset,
        offset,
        radius,
        smooth,
    } = &input.spec
    else {
        unreachable!("FieldArray dispatcher must select the matching source descriptor")
    };
    affine(&input.world)?;
    if let Some(pivot) = &input.pivot {
        affine(pivot)?;
    }
    finite(relative_offset)?;
    finite(offset)?;
    finite(&[*radius, *smooth])?;
    if *count < 1 || *radius < 0.0 || *smooth < 0.0 || input.half_extents.iter().any(|v| *v < 0.0) {
        return Err(invalid(
            "FieldArray requires a positive count and nonnegative dimensions and widths",
        ));
    }
    let axis = match axis.as_str() {
        "X" => 0,
        "Y" => 1,
        "Z" => 2,
        _ => return Err(invalid("FieldArray axis must be X, Y or Z")),
    };
    let circle = match array_type.as_str() {
        "LINE" => false,
        "CIRCLE" => true,
        _ => return Err(invalid("FieldArray type must be LINE or CIRCLE")),
    };
    let frame = input.pivot.as_ref().unwrap_or(&input.world);
    let origin = [frame[12], frame[13], frame[14]];
    let axes = if circle {
        circle_basis(frame, axis)?
    } else {
        // Spacing always uses the owner's dimensions/linear transform. A
        // separate pivot affects placement, never the relative step size.
        let local = if *use_relative {
            std::array::from_fn(|i| relative_offset[i] * 2.0 * input.half_extents[i])
        } else {
            *offset
        };
        finite(&local)?;
        let step = std::array::from_fn(|row| {
            (0..3).fold(0.0, |sum, col| {
                sum + input.world[col * 4 + row] * local[col]
            })
        });
        finite(&step)?;
        [step, [0.0; 3], [0.0; 3]]
    };
    let mut entry = slot(origin, axes);
    entry.flags = *count;
    entry.flip_flags = i32::from(circle);
    entry.blend_radius = Some(if circle { *radius } else { 0.0 });
    // Count one is kept explicitly. For Line it is identity; for Circle its
    // sole copy is translated by radius * U, including the radius-zero case.
    // Do not emit legacy is_array/is_circle_array optimization hints.
    let blend = if smooth_takes(context, *smooth, None)? {
        context.unwrap().blend
    } else {
        *smooth
    };
    if blend < 0.0 {
        return Err(invalid(
            "FieldArray effective smoothing width must be nonnegative",
        ));
    }
    Ok(PreparedScope {
        modifier_type: MOD_FIELD_ARRAY as i32,
        target_idx: 0,
        blend,
        blend_profile: 0.0,
        blend_smooth: 0.0,
        entry: Some(entry),
        fence: vec![],
    })
}
