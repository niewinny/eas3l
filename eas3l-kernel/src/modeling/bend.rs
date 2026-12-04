//! Bend authoring queries using the evaluator's canonical point mapping.
//! Solves the continuous spine branch through the origin; UI events and view
//! projection remain in the client.
use super::{preparation::shifted_bend_frame, ModelingError, Result};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

pub const MAX_TIP_ANGLE: f64 = 89.0 * PI / 180.0;
pub const WRAP_FRACTION: f64 = 0.8;
pub const FOLD_LIMIT: f64 = 1.2;

fn finite(values: &[f64]) -> Result<()> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(ModelingError::new(
            "INVALID_BEND",
            "bend inputs and results must be finite",
        ))
    }
}
#[derive(Copy, Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bend {
    pub strength: f64,
    #[serde(default)]
    pub limits: Option<[f64; 2]>,
}
impl Bend {
    fn validate(self) -> Result<()> {
        finite(&[self.strength])?;
        if let Some([low, high]) = self.limits {
            finite(&[low, high])?;
            if low > high {
                return Err(ModelingError::new(
                    "INVALID_BEND",
                    "bend limits must be sorted",
                ));
            }
        }
        Ok(())
    }
    pub fn reach(self, coordinate: f64) -> Result<f64> {
        self.validate()?;
        finite(&[coordinate])?;
        Ok(self
            .limits
            .map_or(coordinate, |[low, high]| coordinate.max(low).min(high)))
    }
    fn angle(self, coordinate: f64) -> Result<f64> {
        let angle = self.strength * self.reach(coordinate)?;
        finite(&[angle])?;
        Ok(angle)
    }
    pub fn warp(self, point: [f64; 3], axis: usize) -> Result<[f64; 3]> {
        self.validate()?;
        finite(&point)?;
        if axis > 2 {
            return Err(ModelingError::new("INVALID_AXIS", "bend axis must be 0..2"));
        }
        self.angle(point[axis])?;
        let result = eas3l_sdf::evaluator::bend_warp_point(point, self.strength, axis, self.limits);
        finite(&result)?;
        Ok(result)
    }
    pub fn spine_axial(self, rest: f64, iterations: usize) -> Result<f64> {
        self.validate()?;
        finite(&[rest])?;
        if !(1..=1024).contains(&iterations) {
            return Err(ModelingError::new(
                "CAPACITY",
                "bend solve needs 1..1024 iterations",
            ));
        }
        if rest == 0.0 || self.strength == 0.0 {
            return Ok(rest);
        }
        let sign = if rest > 0.0 { 1.0 } else { -1.0 };
        let magnitude = rest.abs();
        let g = |u: f64| -> Result<f64> { Ok(u - magnitude * self.angle(sign * u)?.cos()) };
        let (mut low, mut high) = if g(0.0)? < 0.0 {
            let quarter = 0.5 * PI / self.strength.abs();
            (
                0.0,
                if quarter < magnitude && g(quarter)? >= 0.0 {
                    quarter
                } else {
                    magnitude
                },
            )
        } else {
            (-magnitude, 0.0)
        };
        for _ in 0..iterations {
            let middle = 0.5 * low + 0.5 * high;
            if g(middle)? < 0.0 {
                low = middle;
            } else {
                high = middle;
            }
            if high - low <= 1e-15 * magnitude {
                break;
            }
        }
        let result = sign * (0.5 * low + 0.5 * high);
        finite(&[result])?;
        Ok(result)
    }
    pub fn spine_point(self, rest: f64) -> Result<[f64; 2]> {
        let axial = self.spine_axial(rest, 64)?;
        let result = [axial, -rest * self.angle(axial)?.sin()];
        finite(&result)?;
        Ok(result)
    }
    pub fn tip_angle(self, rest: f64) -> Result<f64> {
        self.angle(self.spine_axial(rest, 64)?)
    }
    pub fn strength_for_tip(self, angle: f64, rest: f64) -> Result<Option<f64>> {
        finite(&[angle, rest])?;
        let angle = angle.clamp(-MAX_TIP_ANGLE, MAX_TIP_ANGLE);
        let reach = self.reach(rest * angle.cos())?;
        if reach.abs() < 1e-12 {
            return Ok(None);
        }
        let strength = angle / reach;
        finite(&[strength])?;
        Ok(Some(strength))
    }
    /// None denotes an unbounded strength, rather than a nonfinite JSON value.
    pub fn max_strength(self, length: f64, across: f64) -> Result<Option<f64>> {
        self.validate()?;
        finite(&[length, across])?;
        let reach = self.limits.map_or(length.abs(), |[low, high]| {
            length.abs().min(low.abs().max(high.abs()))
        });
        let wrap = if reach > 1e-12 {
            Some(WRAP_FRACTION * PI / reach)
        } else {
            None
        };
        let fold = if across > 1e-12 {
            Some(FOLD_LIMIT / across)
        } else {
            None
        };
        Ok(match (wrap, fold) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        })
    }
    pub fn max_tip_angle(self, length: f64, across: f64) -> Result<f64> {
        match self.max_strength(length, across)? {
            None => Ok(MAX_TIP_ANGLE),
            Some(strength) => Ok(Self {
                strength,
                limits: self.limits,
            }
            .tip_angle(length.abs())?
            .abs()
            .min(MAX_TIP_ANGLE)),
        }
    }
    pub fn limit_on_shape(self, axial: f64, length: f64) -> Result<bool> {
        finite(&[length])?;
        let cosine = self.angle(axial)?.cos();
        Ok(cosine > 1e-9 && axial.abs() <= length.abs() * cosine)
    }
    pub fn limit_point(self, axial: f64, length: f64) -> Result<[f64; 2]> {
        let result = if self.limit_on_shape(axial, length)? {
            [axial, -axial * self.angle(axial)?.tan()]
        } else {
            self.spine_point(if axial >= 0.0 {
                length.abs()
            } else {
                -length.abs()
            })?
        };
        finite(&result)?;
        Ok(result)
    }
}

#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    pub origin: [f64; 3],
    pub axes: [[f64; 3]; 3],
}
pub fn shifted_frame(frame: Frame, axis: usize, direction: f64, center: f64) -> Result<Frame> {
    if axis > 2 {
        return Err(ModelingError::new("INVALID_AXIS", "bend axis must be 0..2"));
    }
    finite(&frame.origin)?;
    for vector in frame.axes {
        finite(&vector)?;
    }
    finite(&[direction, center])?;
    let (origin, axes) = shifted_bend_frame(frame.origin, frame.axes, axis, direction, center);
    let result = Frame { origin, axes };
    finite(&result.origin)?;
    for vector in result.axes {
        finite(&vector)?;
    }
    Ok(result)
}
