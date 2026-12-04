//! Bounded native helical source construction; no tolerance/count relaxation.
use super::*;
use std::f64::consts::{PI, TAU};
pub fn ulp(value: f64) -> f64 {
    let v = value.abs();
    if v == 0.0 {
        return f64::from_bits(1);
    }
    if !v.is_finite() {
        return f64::INFINITY;
    }
    f64::from_bits(v.to_bits() + 1) - v
}
fn positive(v: f64, label: &str) -> Result<()> {
    finite([v])?;
    if v <= 0.0 {
        return Err(invalid(format!("{label} must be positive")));
    }
    Ok(())
}
fn extent(pitch: f64, turns: f64, centered: bool) -> Result<(f64, f64, f64)> {
    finite([pitch, turns])?;
    positive(turns, "turns")?;
    if pitch == 0.0 {
        return Err(invalid("pitch must be nonzero"));
    }
    let height = pitch.abs() * turns;
    positive(height, "pitch * turns")?;
    let z0 = if centered { -height * 0.5 } else { 0.0 };
    let z1 = if centered { height * 0.5 } else { height };
    if z1 <= z0 {
        return Err(invalid("end cap datums are below coordinate precision"));
    }
    Ok((height, z0, pitch.signum()))
}
pub fn helix_path(
    radius: f64,
    pitch: f64,
    turns: f64,
    centered: bool,
    tolerance: f64,
    max_segments: usize,
) -> Result<PathSpec> {
    positive(radius, "radius")?;
    positive(tolerance, "tolerance")?;
    if max_segments == 0 || max_segments > 65536 {
        return Err(capacity("helix segment safety bound exceeded"));
    }
    let (height, z0, hand) = extent(pitch, turns, centered)?;
    if turns > max_segments as f64 / 4.0 {
        return Err(capacity("helix exceeds quarter-turn span budget"));
    }
    let angle = TAU * turns;
    let absolute = radius * tolerance;
    let reserve = 64.0 * ulp(radius.max(height)).max(radius * ulp(angle));
    if !absolute.is_finite() || absolute <= reserve {
        return Err(invalid(
            "tolerance cannot be represented safely at these dimensions",
        ));
    }
    let relative = (absolute - reserve) / radius;
    let limit = (PI * 0.5).min((384.0 * relative / 2.0f64.sqrt()).powf(0.25));
    if turns > max_segments as f64 * limit / TAU {
        return Err(capacity("helix exceeds segments at this tolerance"));
    }
    let n = (angle / limit).ceil().max(1.0) as usize;
    if n > max_segments {
        return Err(capacity("complete helix exceeds segment budget"));
    }
    let dtheta = hand * angle / n as f64;
    let dz = height / n as f64;
    let z1 = if centered { height * 0.5 } else { height };
    let mut out = PathSpec::default();
    let mut incoming = Vec::with_capacity(n + 1);
    let mut outgoing = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let t = i as f64 / n as f64;
        let theta = hand * angle * t;
        let (s, c) = (theta.sin(), theta.cos());
        let z = if i == 0 {
            z0
        } else if i == n {
            z1
        } else {
            z0 + height * t
        };
        let co = [radius * c, radius * s, z];
        let h = [
            -radius * s * (dtheta / 3.0),
            radius * c * (dtheta / 3.0),
            dz / 3.0,
        ];
        let a = if i == 0 { [0.0; 3] } else { h.map(|v| -v) };
        let b = if i == n { [0.0; 3] } else { h };
        finite(
            co.into_iter()
                .zip(a)
                .chain(co.into_iter().zip(b))
                .map(|(a, b)| a + b),
        )?;
        out.points.push(co);
        out.radii.push(1.0);
        out.kinds.push(2);
        incoming.push(a);
        outgoing.push(b)
    }
    out.handles = Some([incoming, outgoing]);
    Ok(out)
}
pub fn helix_rows(p: &PathSpec) -> serde_json::Value {
    serde_json::json!((0..p.points.len())
        .map(|i| serde_json::json!([
            p.points[i],
            1.0,
            2,
            p.handles.as_ref().expect("helix handles")[0][i],
            p.handles.as_ref().expect("helix handles")[1][i]
        ]))
        .collect::<Vec<_>>())
}
pub fn screw_envelope(crest: f64, half: f64, bevel: f64) -> Vec<Vec2> {
    let b = bevel.min(crest).min(half).max(0.0);
    vec![
        [crest - b, -half],
        [crest, b - half],
        [crest, half - b],
        [crest - b, half],
    ]
}
