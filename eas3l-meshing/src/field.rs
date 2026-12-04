//! What the meshers ask of a field, and several fields meshed as one solid.
//!
//! A compiled chain is one evaluator. Two chains that both hold a shape (a
//! rod blended into the part at each of its ends) each have that shape in
//! their field, so meshing them one by one puts it in two meshes. Their
//! union has it once: the least of the chains' distances is negative exactly
//! inside one of them, so its zero set is the surface of the solids taken
//! together. [`FieldUnion`] is that field, and every mesher takes it where it
//! takes an evaluator.

use std::sync::Arc;

use eas3l_sdf::evaluator::{SDFEvaluator, TapeError};

/// The queries a mesher makes of the field it meshes.
pub trait MeshField: Send + Sync {
    /// Whether a query can fail, so that the `try_` forms must be used.
    fn has_checked_tape_ops(&self) -> bool;
    /// A field certified to have no surface anywhere.
    fn is_known_empty(&self) -> bool;
    /// Distances with no envelope cull, one per point.
    fn evaluate_exact(&self, points: &[[f64; 3]]) -> Vec<f64>;
    fn try_evaluate_exact(&self, points: &[[f64; 3]]) -> Result<Vec<f64>, TapeError>;
    /// Central-difference gradients, not normalised.
    fn gradient(&self, points: &[[f64; 3]], epsilon: f64) -> Vec<[f64; 3]>;
    fn try_gradient(&self, points: &[[f64; 3]], epsilon: f64) -> Result<Vec<[f64; 3]>, TapeError>;
    fn gradient_single(&self, point: [f64; 3], epsilon: f64) -> [f64; 3];
}

impl MeshField for SDFEvaluator {
    fn has_checked_tape_ops(&self) -> bool {
        SDFEvaluator::has_checked_tape_ops(self)
    }

    fn is_known_empty(&self) -> bool {
        SDFEvaluator::is_known_empty(self)
    }

    fn evaluate_exact(&self, points: &[[f64; 3]]) -> Vec<f64> {
        SDFEvaluator::evaluate_exact(self, points)
    }

    fn try_evaluate_exact(&self, points: &[[f64; 3]]) -> Result<Vec<f64>, TapeError> {
        SDFEvaluator::try_evaluate_exact(self, points)
    }

    fn gradient(&self, points: &[[f64; 3]], epsilon: f64) -> Vec<[f64; 3]> {
        SDFEvaluator::gradient(self, points, epsilon)
    }

    fn try_gradient(&self, points: &[[f64; 3]], epsilon: f64) -> Result<Vec<[f64; 3]>, TapeError> {
        SDFEvaluator::try_gradient(self, points, epsilon)
    }

    fn gradient_single(&self, point: [f64; 3], epsilon: f64) -> [f64; 3] {
        SDFEvaluator::gradient_single(self, point, epsilon)
    }
}

/// Points per batch of gradient taps (six taps each): bounds the tap buffer
/// while the parts still get batches worth their thread pool.
const GRADIENT_CHUNK: usize = 16_384;

/// Several compiled fields as the one solid they make together.
///
/// Its distance at a point is the least of the parts' distances there. A
/// part's value that is not a number is passed over, so it cannot hide the
/// other parts. With one part that can have a surface, every query is that
/// part's own, bit for bit.
pub struct FieldUnion {
    parts: Vec<Arc<SDFEvaluator>>,
}

impl FieldUnion {
    #[must_use]
    pub fn new(parts: Vec<Arc<SDFEvaluator>>) -> Self {
        Self { parts }
    }

    #[must_use]
    pub fn parts(&self) -> &[Arc<SDFEvaluator>] {
        &self.parts
    }

    /// The parts that can have a surface.
    fn live(&self) -> impl Iterator<Item = &Arc<SDFEvaluator>> {
        self.parts.iter().filter(|part| !part.is_known_empty())
    }

    /// The part whose own answer is the union's: the one part that can have
    /// a surface when there is exactly one, and the first part when none
    /// can, so that a field with no surface answers as one evaluator does.
    fn only(&self) -> Option<&Arc<SDFEvaluator>> {
        let mut live = self.live();
        let Some(first) = live.next() else {
            return self.parts.first();
        };
        live.next().is_none().then_some(first)
    }

    fn least(
        &self,
        points: &[[f64; 3]],
        mut values: impl FnMut(&SDFEvaluator, &[[f64; 3]]) -> Result<Vec<f64>, TapeError>,
    ) -> Result<Vec<f64>, TapeError> {
        let mut out = vec![f64::INFINITY; points.len()];
        for part in self.live() {
            for (least, value) in out.iter_mut().zip(values(part.as_ref(), points)?) {
                if value < *least {
                    *least = value;
                }
            }
        }
        Ok(out)
    }

    /// Central differences of the union itself: the same taps and the same
    /// arithmetic as one evaluator's own gradient, over the least distance.
    fn central(
        &self,
        points: &[[f64; 3]],
        epsilon: f64,
        mut values: impl FnMut(&SDFEvaluator, &[[f64; 3]]) -> Result<Vec<f64>, TapeError>,
    ) -> Result<Vec<[f64; 3]>, TapeError> {
        let eps = epsilon.max(1e-20);
        let inv_2eps = 0.5 / eps;
        let mut out = vec![[0.0f64; 3]; points.len()];
        let mut taps: Vec<[f64; 3]> = Vec::with_capacity(6 * points.len().min(GRADIENT_CHUNK));
        for (chunk, gradients) in points
            .chunks(GRADIENT_CHUNK)
            .zip(out.chunks_mut(GRADIENT_CHUNK))
        {
            taps.clear();
            for point in chunk {
                for axis in 0..3 {
                    let mut ahead = *point;
                    let mut behind = *point;
                    ahead[axis] += eps;
                    behind[axis] -= eps;
                    taps.push(ahead);
                    taps.push(behind);
                }
            }
            let sampled = self.least(&taps, &mut values)?;
            for (gradient, six) in gradients.iter_mut().zip(sampled.as_chunks::<6>().0) {
                for axis in 0..3 {
                    gradient[axis] = (six[2 * axis] - six[2 * axis + 1]) * inv_2eps;
                }
            }
        }
        Ok(out)
    }
}

impl MeshField for FieldUnion {
    fn has_checked_tape_ops(&self) -> bool {
        self.parts.iter().any(|part| part.has_checked_tape_ops())
    }

    /// No part can have a surface. A union of nothing has none either.
    fn is_known_empty(&self) -> bool {
        self.live().next().is_none()
    }

    fn evaluate_exact(&self, points: &[[f64; 3]]) -> Vec<f64> {
        self.least(points, |part, points| Ok(part.evaluate_exact(points)))
            .expect("ordinary queries are infallible")
    }

    fn try_evaluate_exact(&self, points: &[[f64; 3]]) -> Result<Vec<f64>, TapeError> {
        self.least(points, |part, points| part.try_evaluate_exact(points))
    }

    fn gradient(&self, points: &[[f64; 3]], epsilon: f64) -> Vec<[f64; 3]> {
        if let Some(part) = self.only() {
            return part.gradient(points, epsilon);
        }
        self.central(points, epsilon, |part, taps| Ok(part.evaluate_exact(taps)))
            .expect("ordinary queries are infallible")
    }

    fn try_gradient(&self, points: &[[f64; 3]], epsilon: f64) -> Result<Vec<[f64; 3]>, TapeError> {
        if let Some(part) = self.only() {
            return part.try_gradient(points, epsilon);
        }
        // A part with checked operations refuses a step that is not finite
        // and positive: ask one for that answer before any tap is taken.
        if let Some(part) = self.parts.iter().find(|part| part.has_checked_tape_ops()) {
            part.try_gradient(&[], epsilon)?;
        }
        self.central(points, epsilon, |part, taps| part.try_evaluate_exact(taps))
    }

    fn gradient_single(&self, point: [f64; 3], epsilon: f64) -> [f64; 3] {
        if let Some(part) = self.only() {
            return part.gradient_single(point, epsilon);
        }
        let eps = epsilon.max(1e-20);
        let inv_2eps = 1.0 / (2.0 * eps);
        let least = |at: [f64; 3]| {
            self.live().map(|part| part.evaluate_single_exact(at)).fold(
                f64::INFINITY,
                |least, value| {
                    if value < least {
                        value
                    } else {
                        least
                    }
                },
            )
        };
        let mut gradient = [0.0f64; 3];
        for (axis, slot) in gradient.iter_mut().enumerate() {
            let mut ahead = point;
            let mut behind = point;
            ahead[axis] += eps;
            behind[axis] -= eps;
            *slot = (least(ahead) - least(behind)) * inv_2eps;
        }
        gradient
    }
}
