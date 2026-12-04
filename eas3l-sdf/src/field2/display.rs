//! Numeric display buffers and vector helpers, independent of host drawing APIs.
use super::*;

fn count(value: Option<usize>, default: usize) -> Result2<usize> {
    let n = value.unwrap_or(default);
    if !(2..=1_000_000).contains(&n) {
        return Err(Error2::new(
            "INVALID_SIZE",
            "polyline count must be between 2 and 1000000",
        ));
    }
    Ok(n)
}
impl Segment2 {
    pub fn polyline(&self, n: Option<usize>) -> Result2<Vec<Vec2>> {
        let n = count(n, 2)?;
        (0..n)
            .map(|i| self.point_at(i as f64 / (n - 1) as f64))
            .collect()
    }
}
impl Circle2 {
    pub fn polyline(&self, n: Option<usize>) -> Result2<Vec<Vec2>> {
        let n = count(n, 129)?;
        (0..n)
            .map(|i| self.point_at(std::f64::consts::TAU * i as f64 / (n - 1) as f64))
            .collect()
    }
}
impl Arc2 {
    pub fn polyline(&self, n: Option<usize>) -> Result2<Vec<Vec2>> {
        let default = 12usize.max((self.sweep().abs() * 32.0).ceil() as usize) + 1;
        let n = count(n, default)?;
        (0..n)
            .map(|i| self.point_at(i as f64 / (n - 1) as f64))
            .collect()
    }
}
impl RigidPlaneFrame {
    pub fn to_world_many(&self, points: &[Vec2], depth: f64) -> Result2<Vec<Vec3>> {
        scalar(depth, "depth")?;
        points.iter().map(|&p| self.to_world(p, depth)).collect()
    }
}
pub fn draw_dashes(a: Vec2, b: Vec2, count: usize) -> Result2<Vec<[Vec2; 2]>> {
    if count == 0 || count > 1_000_000 {
        return Err(Error2::new(
            "INVALID_SIZE",
            "dash count must be between 1 and 1000000",
        ));
    }
    let line = Segment2::new(a, b)?;
    (0..count)
        .step_by(2)
        .map(|i| {
            Ok([
                line.point_at(i as f64 / count as f64)?,
                line.point_at((i + 1) as f64 / count as f64)?,
            ])
        })
        .collect()
}
pub fn axis_segments(angle: f64, length: f64) -> Result2<[[Vec2; 2]; 2]> {
    scalar(angle, "axis angle")?;
    scalar(length, "axis length")?;
    if length <= 0.0 {
        return Err(Error2::new("INVALID_SIZE", "axis length must be positive"));
    }
    Ok([
        [[0.0; 2], [length * angle.cos(), length * angle.sin()]],
        [[0.0; 2], [-length * angle.sin(), length * angle.cos()]],
    ])
}
