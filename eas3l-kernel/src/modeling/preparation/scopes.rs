use super::math::*;
use super::*;
use eas3l_schema::modifiers::*;

fn axis_index(axis: &str) -> usize {
    match axis {
        "X" => 0,
        "Z" => 2,
        _ => 1,
    }
}
fn prepared(kind: u32, entry: Option<LegacyScope>, fence: Vec<LegacyScope>) -> PreparedScope {
    PreparedScope {
        modifier_type: kind as i32,
        target_idx: if matches!(kind, MOD_SWEEP | MOD_LATTICE) {
            -1
        } else {
            0
        },
        blend: 0.0,
        blend_profile: 0.0,
        blend_smooth: 0.0,
        entry,
        fence,
    }
}
fn taper_frame(mut axes: [Vec3; 3], axis: usize) -> [Vec3; 3] {
    let along = f32v(axes[axis]);
    let next = (axis + 1) % 3;
    let last = (axis + 2) % 3;
    let mut side = vsub(axes[next], vscale(along, vdot(axes[next], along)));
    if vlength(side) <= 1e-8 {
        side = orthogonal(along);
    }
    side = vnorm(side);
    let mut other = vnorm(vcross(along, side));
    if vdot(other, axes[last]) < 0.0 {
        other = vscale(other, -1.0);
    }
    axes[axis] = along;
    axes[next] = side;
    axes[last] = other;
    axes
}
pub fn shifted_bend_frame(
    mut origin: Vec3,
    mut axes: [Vec3; 3],
    axis: usize,
    direction: f64,
    center: f64,
) -> (Vec3, [Vec3; 3]) {
    if direction == 0.0 && center == 0.0 {
        return (origin, axes);
    }
    let a = axes[axis];
    if center != 0.0 {
        origin = add(origin, scale(a, center));
    }
    if direction == 0.0 {
        return (origin, axes);
    }
    let c = direction.cos();
    let s = direction.sin();
    for (i, v) in axes.iter_mut().enumerate() {
        if i == axis {
            continue;
        }
        let product = cross(a, *v);
        let d = dot(a, *v);
        *v = std::array::from_fn(|j| v[j] * c + product[j] * s + a[j] * d * (1.0 - c));
    }
    (origin, axes)
}
pub fn prepare_scope(
    input: &ScopeInput,
    context: Option<SmoothContext>,
    policy: PreparationPolicy,
) -> Result<Option<PreparedScope>> {
    check_policy(policy)?;
    check_context(context)?;
    finite(&input.world)?;
    finite(&input.half_extents)?;
    if let Some(m) = input.pivot {
        finite(&m)?;
    }
    if let Some(c) = input.bbox_center {
        finite(&c)?;
    }
    let world = &input.world;
    let result = match &input.spec {
        ScopeSpec::Mirror {
            axes: enabled,
            flipped,
            blend_radius,
        } => {
            finite(&[*blend_radius])?;
            if !enabled.iter().any(|v| *v) {
                return Ok(None);
            }
            let frame = input.pivot.as_ref().unwrap_or(world);
            let mut entry = slot(origin(frame), axes(frame));
            for i in 0..3 {
                entry.flags |= i32::from(enabled[i]) << i;
                entry.flip_flags |= i32::from(flipped[i]) << i;
            }
            entry.blend_radius = Some(if smooth_takes(context, *blend_radius, None)? {
                context.unwrap().blend
            } else {
                *blend_radius
            });
            prepared(MOD_MIRROR, Some(entry), vec![])
        }
        ScopeSpec::Bisect {
            source,
            bisect_kind,
            location,
            normal,
            flip,
            planes,
            join,
        } => {
            let mut result;
            if bisect_kind == "POLYLINE" {
                if planes.len() > MAX_PREPARATION_POINTS {
                    return Err(ModelingError::new(
                        "CAPACITY",
                        "bisect plane capacity exceeded",
                    ));
                }
                if planes.len() < 2 {
                    return Ok(None);
                }
                let mut fence = Vec::with_capacity(planes.len());
                for (i, p) in planes.iter().enumerate() {
                    finite(&p.location)?;
                    finite(&p.normal)?;
                    finite(&[p.blend_radius, p.blend_profile, p.blend_smooth])?;
                    let n = if vlength(p.normal) == 0.0 {
                        [0.0, 0.0, 1.0]
                    } else {
                        f32v(p.normal)
                    };
                    let az = matvec(world, n, false);
                    let mut n = if vlength(az) > 0.0 {
                        vnorm(az)
                    } else {
                        [0.0, 0.0, 1.0]
                    };
                    if *flip {
                        n = vscale(n, -1.0);
                    }
                    let x = vnorm(orthogonal(n));
                    let mut entry =
                        slot(matvec(world, p.location, true), [x, vnorm(vcross(n, x)), n]);
                    entry.flags = i32::from(i > 0 && ((p.fold == "INTERSECT") != *flip));
                    let fixed = (p.blend_smooth * 4096.0)
                        .round_ties_even()
                        .clamp(0.0, 0x3fffff as f64) as i32;
                    entry.flip_flags = p.blend_profile as i32 | (fixed << 8);
                    entry.blend_radius = Some(if i > 0 { p.blend_radius } else { 0.0 });
                    fence.push(entry);
                }
                result = prepared(MOD_BISECT, None, fence);
            } else {
                finite(location)?;
                finite(normal)?;
                let mut entry = if source == "CUSTOM" {
                    let n = if vlength(*normal) == 0.0 {
                        [0.0, 0.0, 1.0]
                    } else {
                        f32v(*normal)
                    };
                    let az = matvec(world, n, false);
                    let az = if vlength(az) > 0.0 {
                        vnorm(az)
                    } else {
                        [0.0, 0.0, 1.0]
                    };
                    let x = vnorm(orthogonal(az));
                    slot(
                        matvec(world, *location, true),
                        [x, vnorm(vcross(az, x)), az],
                    )
                } else {
                    let frame = input.pivot.as_ref().unwrap_or(world);
                    slot(origin(frame), axes(frame))
                };
                entry.flip_flags = i32::from(*flip);
                result = prepared(MOD_BISECT, Some(entry), vec![]);
            }
            let mut join = join.clone();
            join.operation = None;
            join.floor_authored = false;
            let p = prepare_join(&join, context, policy)?;
            result.blend = p.blend;
            result.blend_profile = p.blend_profile;
            result.blend_smooth = p.blend_smooth;
            result
        }
        ScopeSpec::Array {
            array_type,
            count,
            axis,
            use_relative,
            relative_offset,
            offset,
            radius,
            smooth,
        } => {
            finite(relative_offset)?;
            finite(offset)?;
            finite(&[*radius, *smooth])?;
            if *count <= 1 {
                return Ok(None);
            }
            let mut entry = if array_type == "CIRCLE" {
                let columns: [Vec3; 3] =
                    std::array::from_fn(|i| [world[i * 4], world[i * 4 + 1], world[i * 4 + 2]]);
                let order = match axis.as_str() {
                    "X" => [0, 2, 1],
                    "Y" => [1, 2, 0],
                    _ => [2, 0, 1],
                };
                let fallback = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
                let a = std::array::from_fn(|i| {
                    let v = columns[order[i]];
                    if vlength(v) > 0.0 {
                        vnorm(v)
                    } else {
                        fallback[i]
                    }
                });
                let mut entry = slot(origin(world), a);
                entry.flip_flags = 1;
                entry.blend_radius = Some(*radius);
                entry.is_circle_array = Some(true);
                entry
            } else {
                let local = if *use_relative {
                    std::array::from_fn(|i| relative_offset[i] * 2.0 * input.half_extents[i])
                } else {
                    *offset
                };
                slot(
                    origin(world),
                    [matvec(world, local, false), [0.0; 3], [0.0; 3]],
                )
            };
            entry.flags = *count;
            entry.is_array = Some(true);
            entry.array_smooth = Some(*smooth);
            let mut result = prepared(MOD_ARRAY, Some(entry), vec![]);
            result.blend = if smooth_takes(context, *smooth, None)? {
                context.unwrap().blend
            } else {
                *smooth
            };
            result
        }
        ScopeSpec::FieldArray { .. } => super::field_array::prepare(input, context)?,
        ScopeSpec::Deform {
            deform_type,
            axis,
            strength,
            direction,
            center,
            use_limits,
            limits,
        } => {
            finite(&[*strength, *direction, *center])?;
            let index = axis_index(axis);
            let mut a = axes(world);
            let mut o = origin(world);
            let (kind, k) = match deform_type.as_str() {
                "TWIST" => (MOD_TWIST, *strength),
                "TAPER" => (MOD_TAPER, strength.clamp(-1.0, 0.99)),
                "REVOLVE" => (MOD_REVOLVE, *strength),
                _ => (MOD_BEND, *strength),
            };
            if kind == MOD_TAPER {
                a = taper_frame(a, index);
            }
            if kind == MOD_BEND {
                (o, a) = shifted_bend_frame(o, a, index, *direction, *center);
            }
            if kind == MOD_REVOLVE {
                if let Some(c) = input.bbox_center {
                    let rel = vsub(matvec(world, c, true), o);
                    let radial = vsub(rel, vscale(a[index], vdot(rel, a[index])));
                    if vlength(radial) > 1e-9 {
                        let r = vnorm(radial);
                        let along = a[index];
                        match index {
                            2 => {
                                a[0] = r;
                                a[1] = vcross(along, r);
                            }
                            1 => {
                                a[0] = r;
                                a[2] = vcross(r, along);
                            }
                            _ => {
                                a[1] = r;
                                a[2] = vcross(along, r);
                            }
                        }
                    }
                }
            }
            let mut entry = slot(o, a);
            entry.flags = index as i32;
            entry.blend_radius = Some(k);
            entry.flip_flags = if kind == MOD_TAPER { 1 } else { 0 };
            entry.taper = Some(0.0);
            entry.is_deform = Some(true);
            entry.deform_type = Some(deform_type.clone());
            if kind == MOD_BEND && *use_limits {
                if let Some([lo, hi]) = limits.filter(|v| v.iter().all(|x| x.is_finite())) {
                    entry.flip_flags = 1;
                    entry.taper = Some(lo.min(hi));
                    // The high limit is carried as opaque integer bits, so
                    // validate its float lane before that representation
                    // would hide a nonfinite narrowing from `to_slot`.
                    entry.pad5 = Some(narrow_lane(lo.max(hi))?.to_bits() as i32);
                }
            }
            prepared(kind, Some(entry), vec![])
        }
        ScopeSpec::Sweep { points } => {
            let Some((home, nodes)) = super::sweep::prepare_sweep(world, points)? else {
                return Ok(None);
            };
            prepared(MOD_SWEEP, Some(home), nodes)
        }
        ScopeSpec::Lattice {
            resolution,
            center,
            size,
            interpolation,
            offsets,
        } => {
            let Some((head, payload)) = super::lattice::prepare_lattice(
                world,
                *resolution,
                *center,
                *size,
                interpolation,
                offsets,
            )?
            else {
                return Ok(None);
            };
            prepared(MOD_LATTICE, Some(head), payload)
        }
        ScopeSpec::Infill {
            pattern,
            mode,
            cell_size,
            rotation,
            phase,
            origin: reference,
            wall,
            shell,
            use_shell,
            include_shell,
            offset,
        } => {
            finite(cell_size)?;
            finite(rotation)?;
            finite(phase)?;
            finite(reference)?;
            finite(&[*wall, *shell, *offset])?;
            let entry = prepare_infill(
                world, pattern, mode, *cell_size, *rotation, *phase, *reference,
            )?;
            let mut result = prepared(MOD_INFILL, Some(entry), vec![]);
            result.blend = wall.max(0.0);
            result.blend_profile = if *include_shell && *use_shell {
                shell.max(0.0)
            } else {
                0.0
            };
            result.blend_smooth = *offset;
            result
        }
    };
    result.validate()?;
    Ok(Some(result))
}

/// XYZ Euler rotation as rows of Rz Ry Rx. Shared by periodic frames and
/// authoring consumers which need their axes without packing a source record.
pub fn euler_rotation(rotation: Vec3) -> Result<[Vec3; 3]> {
    finite(&rotation)?;
    let [x, y, z] = rotation;
    let (sx, cx) = (x.sin(), x.cos());
    let (sy, cy) = (y.sin(), y.cos());
    let (sz, cz) = (z.sin(), z.cos());
    Ok([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ])
}

pub fn prepare_infill(
    world: &Matrix4,
    pattern: &str,
    mode: &str,
    cell_size: Vec3,
    rotation: Vec3,
    phase: Vec3,
    reference: Vec3,
) -> Result<LegacyScope> {
    finite(world)?;
    for input in [cell_size, rotation, phase, reference] {
        finite(&input)?;
    }
    let m: [Vec3; 3] = std::array::from_fn(|r| [world[r], world[4 + r], world[8 + r]]);
    let [[a, b, c], [d, e, f], [g, h, i]] = m;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if !det.is_finite() || det.abs() < 1e-30 {
        return Err(ModelingError::new(
            "PREPARATION_INPUT",
            "Infill requires an invertible object transform",
        ));
    }
    let inverse = [
        [e * i - f * h, c * h - b * i, b * f - c * e],
        [f * g - d * i, a * i - c * g, c * d - a * f],
        [d * h - e * g, b * g - a * h, a * e - b * d],
    ];
    let rot = euler_rotation(rotation)?;
    let cell = cell_size.map(|v| v.max(0.0001));
    let rows: [Vec3; 3] = std::array::from_fn(|axis| {
        std::array::from_fn(|j| {
            let s = (0..3).fold(0.0, |sum, k| sum + rot[k][axis] * inverse[k][j]);
            s * (std::f64::consts::TAU / cell[axis]) / det
        })
    });
    let local: Vec3 = std::array::from_fn(|j| {
        reference[j] + (0..3).fold(0.0, |sum, k| sum + rot[j][k] * cell[k] * phase[k])
    });
    let o = std::array::from_fn(|j| {
        (0..3).fold(0.0, |sum, k| sum + m[j][k] * local[k]) + world[12 + j]
    });
    for row in rows {
        finite(&row)?;
    }
    finite(&o)?;
    let mut entry = slot(o, rows);
    // Periodic source records have no geometric radius lane; the marshal
    // supplies zero while the descriptive dictionary preserves that absence.
    entry.blend_radius = None;
    entry.flags = match pattern {
        "GYROID" => 0,
        "DIAMOND" => 1,
        "SCHWARZ_P" => 2,
        _ => {
            return Err(ModelingError::new(
                "PREPARATION_INPUT",
                "unknown infill pattern",
            ))
        }
    };
    entry.flip_flags = match mode {
        "SHEET" => 0,
        "POSITIVE" => 1,
        "NEGATIVE" => 2,
        _ => {
            return Err(ModelingError::new(
                "PREPARATION_INPUT",
                "unknown infill mode",
            ))
        }
    };
    entry.to_slot()?;
    Ok(entry)
}
