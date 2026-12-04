use super::*;
use serde_json::{json, Value};
pub fn effective_turned(s: &TurnedSpec) -> Result<(Vec<Vec2>, Value)> {
    let clamp = |v: f64, lo: f64, hi: f64| v.clamp(lo, hi);
    let gap = |v: f64| 1e-6f64.max(v * 1e-6);
    let (points, effective) = match *s {
        TurnedSpec::Ring {
            outer_radius,
            wall_thickness,
            height,
        } => {
            finite([outer_radius, wall_thickness, height])?;
            let outer = clamp(outer_radius, 2e-6, 1e6);
            let wall = clamp(wall_thickness, gap(outer), outer - gap(outer));
            let height = clamp(height, 1e-6, 1e6);
            let inner = outer - wall;
            let h = height * 0.5;
            (
                vec![[inner, -h], [outer, -h], [outer, h], [inner, h]],
                json!({"outer_radius":outer,"wall_thickness":wall,"height":height,"inner_radius":inner}),
            )
        }
        TurnedSpec::Countersink {
            head_radius,
            hole_radius,
            depth,
            included_angle,
            clearance,
        } => {
            finite([head_radius, hole_radius, depth, included_angle, clearance])?;
            let hole = clamp(hole_radius, 1e-6, 1e6);
            let head = clamp(head_radius, 1e-6, 1e6).max(hole);
            let depth = clamp(depth, 2e-6, 1e6);
            let clearance = clamp(clearance, 0.0, 1e6);
            let hole = hole + clearance;
            let head = head + clearance;
            let a = clamp(included_angle, 1f64.to_radians(), 179f64.to_radians());
            let slope = (a * 0.5).tan();
            let mut span = (head - hole).min((depth - gap(depth)) * slope);
            if span < gap(hole) {
                span = 0.0
            }
            let head = hole + span;
            let hd = span / slope;
            (
                vec![
                    [0.0, -depth],
                    [hole, -depth],
                    [hole, -hd],
                    [head, 0.0],
                    [0.0, 0.0],
                ],
                json!({"head_radius":head,"hole_radius":hole,"depth":depth,"included_angle":a,"head_depth":hd,"clearance":clearance}),
            )
        }
        TurnedSpec::Counterbore {
            head_radius,
            hole_radius,
            depth,
            head_depth,
            clearance,
        } => {
            finite([head_radius, hole_radius, depth, head_depth, clearance])?;
            let hole = clamp(hole_radius, 1e-6, 1e6);
            let head = clamp(head_radius, 1e-6, 1e6).max(hole);
            let depth = clamp(depth, 2e-6, 1e6);
            let clearance = clamp(clearance, 0.0, 1e6);
            let hole = hole + clearance;
            let mut head = head + clearance;
            let mut hd = clamp(head_depth, 0.0, depth - gap(depth));
            if head - hole < gap(hole) || hd < gap(depth) {
                head = hole;
                hd = 0.0
            }
            (
                vec![
                    [0.0, -depth],
                    [hole, -depth],
                    [hole, -hd],
                    [head, -hd],
                    [head, 0.0],
                    [0.0, 0.0],
                ],
                json!({"head_radius":head,"hole_radius":hole,"depth":depth,"head_depth":hd,"clearance":clearance}),
            )
        }
    };
    Ok((closed(points), effective))
}
fn closed(points: Vec<Vec2>) -> Vec<Vec2> {
    let mut p = vec![];
    for v in points {
        if p.last() != Some(&v) {
            p.push(v)
        }
    }
    if p.first() == p.last() {
        p.pop();
    }
    let mut changed = true;
    while changed && p.len() > 3 {
        changed = false;
        for i in 0..p.len() {
            let a = p[(i + p.len() - 1) % p.len()];
            let b = p[i];
            let c = p[(i + 1) % p.len()];
            let ab = [b[0] - a[0], b[1] - a[1]];
            let bc = [c[0] - b[0], c[1] - b[1]];
            if ab[0] * bc[1] == ab[1] * bc[0] && ab[0] * bc[0] + ab[1] * bc[1] >= 0.0 {
                p.remove(i);
                changed = true;
                break;
            }
        }
    }
    p
}
pub fn ellipsoid_scale(half: Vec3) -> (Vec3, f64) {
    let half = half.map(|v| v.max(0.001));
    let radius = half.into_iter().fold(f64::INFINITY, f64::min);
    (half.map(|v| v / radius), radius)
}
#[allow(clippy::too_many_arguments)]
pub fn screw_dimensions(
    core: f64,
    depth: f64,
    pitch: f64,
    length: f64,
    bevel: f64,
    profile: ThreadProfile,
    left: bool,
    centered: bool,
    datum: Vec3,
) -> Result<serde_json::Value> {
    finite([core, depth, pitch, length, bevel])?;
    finite(datum)?;
    let core = core.max(1e-6);
    let depth = depth.max(0.0);
    let pitch = pitch.max(1e-6);
    let length = length.max(2e-6);
    let crest = core + depth;
    let bevel = bevel.max(0.0).min(crest).min(length * 0.5);
    let center = [
        datum[0],
        datum[1],
        datum[2] + if centered { 0.0 } else { length * 0.5 },
    ];
    let profile = match profile {
        ThreadProfile::Triangle => "TRIANGLE",
        ThreadProfile::Trapezoid => "TRAPEZOID",
        ThreadProfile::Round => "ROUND",
    };
    Ok(
        json!({"core_radius":core,"thread_depth":depth,"pitch":pitch,"length":length,"bevel":bevel,"thread_profile":profile,"left_handed":left,"bbox_center":center,"half_extents":[crest,crest,length*0.5],"crest_radius":crest,"datum":datum}),
    )
}
