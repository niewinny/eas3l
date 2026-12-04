use super::{invalid, scalar, vector, Result2};
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};
pub type Vec2 = [f64; 2];
pub type Vec3 = [f64; 3];
pub const ANGLE_TOL: f64 = 1e-10;
pub fn add<const N: usize>(a: [f64; N], b: [f64; N]) -> [f64; N] {
    std::array::from_fn(|i| a[i] + b[i])
}
pub fn sub<const N: usize>(a: [f64; N], b: [f64; N]) -> [f64; N] {
    std::array::from_fn(|i| a[i] - b[i])
}
pub fn mul<const N: usize>(a: [f64; N], s: f64) -> [f64; N] {
    a.map(|x| x * s)
}
pub fn dot<const N: usize>(a: [f64; N], b: [f64; N]) -> f64 {
    compensated_sum(a.iter().zip(b).map(|(x, y)| x * y))
}
pub fn cross(a: Vec2, b: Vec2) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}
pub fn cross3(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub fn compensated_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    // Error-free partial sums, matching the reference's cancellation policy.
    let mut partials = Vec::<f64>::new();
    for mut x in values {
        let mut i = 0;
        for j in 0..partials.len() {
            let mut y = partials[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[i] = lo;
                i += 1;
            }
            x = hi;
        }
        partials.truncate(i);
        partials.push(x);
    }
    partials.into_iter().rev().sum()
}
pub fn length<const N: usize>(a: [f64; N]) -> Result2<f64> {
    let value = a.into_iter().fold(0.0f64, f64::hypot);
    if !value.is_finite() {
        return Err(invalid("geometry exceeds the finite numeric range"));
    }
    Ok(value)
}
pub fn unit<const N: usize>(a: [f64; N]) -> Result2<[f64; N]> {
    vector(a, "direction")?;
    let scale = a.into_iter().map(f64::abs).fold(0.0f64, f64::max);
    if scale == 0.0 {
        return Err(invalid("direction must be nonzero"));
    }
    let scaled = a.map(|x| x / scale);
    let norm = length(scaled)?;
    vector(scaled.map(|x| x / norm), "unit direction")
}
pub fn length_tol(values: &[f64]) -> f64 {
    1e-12f64.max(1e-10 * values.iter().map(|x| x.abs()).fold(0.0f64, f64::max))
}
pub fn fraction(x: f64) -> Result2<f64> {
    scalar(x, "curve fraction")?;
    if !(0.0..=1.0).contains(&x) {
        return Err(invalid("curve fraction must be between zero and one"));
    }
    Ok(x)
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigidPlaneFrame {
    pub origin: Vec3,
    pub x_axis: Vec3,
    pub y_axis: Vec3,
}
impl Default for RigidPlaneFrame {
    fn default() -> Self {
        Self {
            origin: [0.0; 3],
            x_axis: [1.0, 0.0, 0.0],
            y_axis: [0.0, 1.0, 0.0],
        }
    }
}
impl RigidPlaneFrame {
    pub fn orthonormalized(origin: Vec3, x_axis: Vec3, y_axis: Vec3) -> Result2<Self> {
        let x = unit(vector(x_axis, "x_axis")?)?;
        let y = unit(sub(vector(y_axis, "y_axis")?, mul(x, dot(y_axis, x))))?;
        Self::new(origin, x, y)
    }
    pub fn new(origin: Vec3, x_axis: Vec3, y_axis: Vec3) -> Result2<Self> {
        vector(origin, "origin")?;
        vector(x_axis, "x_axis")?;
        vector(y_axis, "y_axis")?;
        if (length(x_axis)? - 1.0).abs() > ANGLE_TOL
            || (length(y_axis)? - 1.0).abs() > ANGLE_TOL
            || dot(x_axis, y_axis).abs() > ANGLE_TOL
        {
            return Err(invalid("plane axes must be orthonormal"));
        }
        Ok(Self {
            origin,
            x_axis,
            y_axis,
        })
    }
    pub fn normal(&self) -> Vec3 {
        cross3(self.x_axis, self.y_axis)
    }
    pub fn to_world(&self, p: Vec2, depth: f64) -> Result2<Vec3> {
        vector(p, "local point")?;
        scalar(depth, "depth")?;
        vector(
            add(
                self.origin,
                add(
                    mul(self.x_axis, p[0]),
                    add(mul(self.y_axis, p[1]), mul(self.normal(), depth)),
                ),
            ),
            "world point",
        )
    }
    pub fn to_local(&self, p: Vec3) -> Result2<Vec3> {
        let delta = sub(vector(p, "world point")?, self.origin);
        vector(
            [
                dot(delta, self.x_axis),
                dot(delta, self.y_axis),
                dot(delta, self.normal()),
            ],
            "local point",
        )
    }
    pub fn ray_hit(&self, origin: Vec3, direction: Vec3) -> Result2<Option<Vec2>> {
        vector(origin, "ray origin")?;
        let direction = unit(vector(direction, "ray direction")?)?;
        let denominator = dot(direction, self.normal());
        if denominator.abs() <= ANGLE_TOL {
            return Ok(None);
        }
        let distance = dot(sub(self.origin, origin), self.normal()) / denominator;
        if distance < 0.0 {
            return Ok(None);
        }
        let p = self.to_local(add(origin, mul(direction, distance)))?;
        Ok(Some([p[0], p[1]]))
    }
}
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RectDomain {
    pub minimum: Vec2,
    pub maximum: Vec2,
}
impl RectDomain {
    pub fn new(minimum: Vec2, maximum: Vec2) -> Result2<Self> {
        vector(minimum, "domain minimum")?;
        vector(maximum, "domain maximum")?;
        if (0..2).any(|i| maximum[i] <= minimum[i]) {
            return Err(invalid("domain must have positive width and height"));
        }
        length(sub(maximum, minimum))?;
        Ok(Self { minimum, maximum })
    }
    pub fn diagonal(&self) -> f64 {
        length(sub(self.maximum, self.minimum)).expect("validated domain")
    }
    pub fn contains(&self, p: Vec2) -> Result2<bool> {
        vector(p, "query point")?;
        Ok((0..2).all(|i| self.minimum[i] <= p[i] && p[i] <= self.maximum[i]))
    }
}
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Segment2 {
    pub start: Vec2,
    pub end: Vec2,
}
impl Segment2 {
    pub fn new(start: Vec2, end: Vec2) -> Result2<Self> {
        vector(start, "segment start")?;
        vector(end, "segment end")?;
        if length(sub(end, start))? == 0.0 {
            return Err(invalid("segment endpoints must be distinct"));
        }
        Ok(Self { start, end })
    }
    pub fn length(&self) -> f64 {
        length(sub(self.end, self.start)).expect("validated segment")
    }
    pub fn direction(&self) -> Vec2 {
        unit(sub(self.end, self.start)).expect("validated segment")
    }
    pub fn point_at(&self, f: f64) -> Result2<Vec2> {
        Ok(add(
            self.start,
            mul(sub(self.end, self.start), fraction(f)?),
        ))
    }
    pub fn closest_point(&self, p: Vec2, support: bool) -> Result2<Vec2> {
        vector(p, "query point")?;
        let direction = self.direction();
        let mut d = dot(sub(p, self.start), direction);
        if !support {
            d = d.max(0.0).min(self.length());
        }
        vector(add(self.start, mul(direction, d)), "projection")
    }
    pub fn distance(&self, p: Vec2, support: bool) -> Result2<f64> {
        vector(p, "query point")?;
        length(sub(p, self.closest_point(p, support)?))
    }
}
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Circle2 {
    pub center: Vec2,
    pub radius: f64,
}
impl Circle2 {
    pub fn new(center: Vec2, radius: f64) -> Result2<Self> {
        vector(center, "circle center")?;
        scalar(radius, "circle radius")?;
        if radius <= 0.0 {
            return Err(invalid("circle radius must be positive"));
        }
        Ok(Self { center, radius })
    }
    pub fn point_at(&self, angle: f64) -> Result2<Vec2> {
        scalar(angle, "circle angle")?;
        vector(
            add(
                self.center,
                [self.radius * angle.cos(), self.radius * angle.sin()],
            ),
            "circle point",
        )
    }
    pub fn distance(&self, p: Vec2) -> Result2<f64> {
        vector(p, "query point")?;
        Ok((length(sub(p, self.center))? - self.radius).abs())
    }
}
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ray2 {
    pub origin: Vec2,
    pub direction: Vec2,
}
impl Ray2 {
    pub fn new(origin: Vec2, direction: Vec2) -> Result2<Self> {
        Ok(Self {
            origin: vector(origin, "ray origin")?,
            direction: unit(vector(direction, "ray direction")?)?,
        })
    }
    pub fn point_at(&self, distance: f64) -> Result2<Vec2> {
        scalar(distance, "ray distance")?;
        if distance < 0.0 {
            return Err(invalid("ray distance must be nonnegative"));
        }
        vector(add(self.origin, mul(self.direction, distance)), "ray point")
    }
}
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Arc2 {
    pub start: Vec2,
    pub end: Vec2,
    pub center: Vec2,
    pub clockwise: bool,
}
impl Arc2 {
    pub fn new(start: Vec2, end: Vec2, center: Vec2, clockwise: bool) -> Result2<Self> {
        vector(start, "arc start")?;
        vector(end, "arc end")?;
        vector(center, "arc center")?;
        let r = length(sub(start, center))?;
        let e = length(sub(end, center))?;
        if r == 0.0 || e == 0.0 {
            return Err(invalid("arc radius must be positive"));
        }
        if (r - e).abs() > length_tol(&[r, e]) {
            return Err(invalid("arc endpoints must lie on the same circle"));
        }
        let arc = Self {
            start,
            end,
            center,
            clockwise,
        };
        if start == end || arc.sweep() == 0.0 {
            return Err(invalid("arc endpoints must be distinct"));
        }
        if arc.sweep().abs() > PI + ANGLE_TOL {
            return Err(invalid("arc branch must be minor or a semicircle"));
        }
        Ok(arc)
    }
    pub fn from_sagitta(start: Vec2, end: Vec2, height: f64) -> Result2<Self> {
        let chord = Segment2::new(start, end)?;
        scalar(height, "arc sagitta")?;
        if height == 0.0 || height.abs() > 0.5 * chord.length() {
            return Err(invalid(
                "minor-arc sagitta must be nonzero and at most half the chord",
            ));
        }
        let d = chord.direction();
        let offset = 0.5 * height - (chord.length() / 8.0) * (chord.length() / height);
        let center = add(chord.point_at(0.5)?, mul([-d[1], d[0]], offset));
        Self::new(start, end, center, height > 0.0)
    }
    pub fn radius(&self) -> f64 {
        length(sub(self.start, self.center)).expect("validated arc")
    }
    pub fn start_angle(&self) -> f64 {
        let r = sub(self.start, self.center);
        r[1].atan2(r[0])
    }
    pub fn sweep(&self) -> f64 {
        let a = unit(sub(self.start, self.center)).expect("validated arc");
        let b = unit(sub(self.end, self.center)).expect("validated arc");
        let mut sweep = cross(a, b).atan2(dot(a, b));
        if self.clockwise && sweep > 0.0 {
            sweep -= TAU;
        } else if !self.clockwise && sweep < 0.0 {
            sweep += TAU;
        }
        sweep
    }
    pub fn point_at(&self, f: f64) -> Result2<Vec2> {
        let f = fraction(f)?;
        if f == 0.0 {
            return Ok(self.start);
        }
        if f == 1.0 {
            return Ok(self.end);
        }
        Circle2::new(self.center, self.radius())?.point_at(self.start_angle() + f * self.sweep())
    }
    pub fn tangent_at(&self, f: f64) -> Result2<Vec2> {
        let r = unit(sub(self.point_at(f)?, self.center))?;
        let s = if self.clockwise { -1.0 } else { 1.0 };
        Ok([-s * r[1], s * r[0]])
    }
    pub fn contains_angle(&self, angle: f64) -> Result2<bool> {
        scalar(angle, "query angle")?;
        let p = if self.clockwise {
            self.start_angle() - angle
        } else {
            angle - self.start_angle()
        }
        .rem_euclid(TAU);
        Ok(p <= self.sweep().abs() + ANGLE_TOL || TAU - p <= ANGLE_TOL)
    }
    pub fn contains_point(&self, p: Vec2) -> Result2<bool> {
        vector(p, "query point")?;
        let r = sub(p, self.center);
        let d = length(r)?;
        Ok((d - self.radius()).abs() <= length_tol(&[d, self.radius()])
            && d > 0.0
            && self.contains_angle(r[1].atan2(r[0]))?)
    }
    pub fn distance(&self, p: Vec2) -> Result2<f64> {
        vector(p, "query point")?;
        let r = sub(p, self.center);
        let d = length(r)?;
        if d == 0.0 {
            return Ok(self.radius());
        }
        if self.contains_angle(r[1].atan2(r[0]))? {
            return Ok((d - self.radius()).abs());
        }
        Ok(length(sub(p, self.start))?.min(length(sub(p, self.end))?))
    }
    pub fn tangent_extensions(&self) -> Result2<[Ray2; 2]> {
        Ok([
            Ray2::new(self.start, mul(self.tangent_at(0.0)?, -1.0))?,
            Ray2::new(self.end, self.tangent_at(1.0)?)?,
        ])
    }
}
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntersectionKind {
    None,
    Point,
    Tangent,
    TwoPoints,
    Parallel,
    Coincident,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IntersectionResult {
    pub kind: IntersectionKind,
    pub points: Vec<Vec2>,
}
fn result(kind: IntersectionKind, points: Vec<Vec2>) -> Result2<IntersectionResult> {
    Ok(IntersectionResult { kind, points })
}
pub fn line_line(first: &Segment2, second: &Segment2) -> Result2<IntersectionResult> {
    let a = first.direction();
    let b = second.direction();
    let delta = sub(second.start, first.start);
    let det = cross(a, b);
    if det.abs() <= ANGLE_TOL {
        return result(
            if cross(delta, a).abs() <= length_tol(&[first.length(), second.length()]) {
                IntersectionKind::Coincident
            } else {
                IntersectionKind::Parallel
            },
            vec![],
        );
    }
    let p = vector(
        add(first.start, mul(a, cross(delta, b) / det)),
        "line intersection",
    )?;
    result(IntersectionKind::Point, vec![p])
}
pub fn line_circle(line: &Segment2, circle: &Circle2) -> Result2<IntersectionResult> {
    let d = line.direction();
    let delta = sub(circle.center, line.start);
    let signed = cross(delta, d);
    let perpendicular = signed.abs();
    let tol = length_tol(&[circle.radius, perpendicular]);
    if perpendicular > circle.radius + tol {
        return result(IntersectionKind::None, vec![]);
    }
    let base = add(circle.center, mul([-d[1], d[0]], signed));
    if (perpendicular - circle.radius).abs() <= tol {
        return result(
            IntersectionKind::Tangent,
            vec![vector(base, "tangent intersection")?],
        );
    }
    let ratio = perpendicular / circle.radius;
    let offset = circle.radius * ((1.0 - ratio) * (1.0 + ratio)).max(0.0).sqrt();
    result(
        IntersectionKind::TwoPoints,
        vec![
            vector(add(base, mul(d, -offset)), "circle intersection")?,
            vector(add(base, mul(d, offset)), "circle intersection")?,
        ],
    )
}
pub fn circle_circle(first: &Circle2, second: &Circle2) -> Result2<IntersectionResult> {
    let delta = sub(second.center, first.center);
    let distance = length(delta)?;
    let tol = length_tol(&[first.radius, second.radius, distance]);
    if distance <= tol && (first.radius - second.radius).abs() <= tol {
        return result(IntersectionKind::Coincident, vec![]);
    }
    if distance == 0.0
        || distance > first.radius + second.radius + tol
        || distance < (first.radius - second.radius).abs() - tol
    {
        return result(IntersectionKind::None, vec![]);
    }
    let direction = unit(delta)?;
    let scale = first.radius.max(second.radius).max(distance);
    let a = first.radius / scale;
    let b = second.radius / scale;
    let d = distance / scale;
    let along = ((a - b) * (a + b) + d * d) / (2.0 * d);
    let base = add(first.center, mul(direction, along * scale));
    if (distance - (first.radius + second.radius)).abs() <= tol
        || (distance - (first.radius - second.radius).abs()).abs() <= tol
    {
        return result(
            IntersectionKind::Tangent,
            vec![vector(base, "tangent intersection")?],
        );
    }
    let h = scale * (a * a - along * along).max(0.0).sqrt();
    let left = [-direction[1], direction[0]];
    let mut points = vec![
        vector(add(base, mul(left, -h)), "circle intersection")?,
        vector(add(base, mul(left, h)), "circle intersection")?,
    ];
    points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    result(IntersectionKind::TwoPoints, points)
}
