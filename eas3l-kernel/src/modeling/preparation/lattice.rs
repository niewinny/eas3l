use super::math::*;
use super::*;

pub fn prepare_lattice(
    world: &Matrix4,
    resolution: [i32; 3],
    center: Vec3,
    size: Vec3,
    interpolation: &str,
    offsets: &[Vec3],
) -> Result<Option<(LegacyScope, Vec<LegacyScope>)>> {
    finite(&center)?;
    finite(&size)?;
    if resolution.iter().any(|v| !(2..=8).contains(v)) || size.iter().any(|v| *v < 1e-6) {
        return Ok(None);
    }
    let count = resolution.iter().fold(1usize, |n, v| n * (*v as usize));
    if offsets.len() != count {
        return Ok(None);
    }
    let Some(inverse) = inverse_f32(world) else {
        return Ok(None);
    };
    let code = match interpolation {
        "LINEAR" => 0,
        "CARDINAL" => 1,
        "CATMULL_ROM" => 3,
        _ => 2,
    };
    let factor: f64 = match code {
        1 => 1.355,
        3 => 1.25,
        _ => 1.0,
    };
    let overshoot = factor.powf(3.0);
    let mut lanes = Vec::with_capacity(count + 3);
    let mut max_squared = 0.0_f64;
    for p in offsets {
        finite(p)?;
        let displacement = matvec(world, *p, false);
        finite(&displacement)?;
        max_squared = max_squared.max(vdot(displacement, displacement));
        lanes.push(displacement);
    }
    let maximum = max_squared.sqrt() * overshoot;
    if maximum < 1e-9 {
        return Ok(None);
    }
    while lanes.len() % 4 != 0 {
        lanes.push([0.0; 3]);
    }
    let mut payload = Vec::with_capacity(lanes.len() / 4);
    for values in lanes.as_chunks::<4>().0 {
        let mut entry = slot(values[0], [values[1], values[2], values[3]]);
        entry.flip_flags = 64;
        entry.taper = Some(0.0);
        payload.push(entry);
    }
    let rows = std::array::from_fn(|r| std::array::from_fn(|c| inverse[c * 4 + r] / size[r]));
    let mut head = slot(matvec(world, center, true), rows);
    head.flags = resolution[0] | (resolution[1] << 8) | (resolution[2] << 16);
    head.flip_flags = code | (code << 2) | (code << 4);
    head.blend_radius = Some(2.0 * maximum);
    head.taper = Some(maximum);
    head.is_deform = Some(true);
    head.deform_type = Some("LATTICE".into());
    Ok(Some((head, payload)))
}
