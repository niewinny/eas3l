use super::{BoundaryRegion, Error2, ExtrusionParameters, Result2, Vec2};
use std::sync::Arc;

/// A planar leaf description in semantic f64 coordinates. This is numeric
/// input, independent of transport, model records and a compiled instruction
/// schedule. In particular, it carries no caller-supplied support guarantee.
#[derive(Clone, Debug, PartialEq)]
pub enum PlanarLeafSpec {
    Circle { center: Vec2, radius: f64 },
    Box { center: Vec2, half_extents: Vec2 },
    HalfPlane { origin: Vec2, normal: Vec2 },
    Boundary(Arc<BoundaryRegion>),
}

#[derive(Copy, Clone)]
pub(super) enum LeafRef<'a> {
    Circle { center: Vec2, radius: f64 },
    Box { center: Vec2, half_extents: Vec2 },
    HalfPlane { origin: Vec2, normal: Vec2 },
    Boundary(&'a BoundaryRegion),
}

fn parameter(value: f64) -> Result2<()> {
    if !value.is_finite() {
        return Err(Error2::new("NONFINITE_NUMBER", "parameter must be finite"));
    }
    Ok(())
}

fn pair(value: Vec2) -> Result2<()> {
    parameter(value[0])?;
    parameter(value[1])
}

impl LeafRef<'_> {
    pub(super) fn validate(self) -> Result2<()> {
        match self {
            Self::Circle { center, radius } => {
                pair(center)?;
                parameter(radius)?;
                if radius <= 0.0 {
                    return Err(Error2::new(
                        "INVALID_SIZE",
                        "circle radius must be positive",
                    ));
                }
            }
            Self::Box {
                center,
                half_extents,
            } => {
                pair(center)?;
                pair(half_extents)?;
                if half_extents.iter().any(|&v| v <= 0.0) {
                    return Err(Error2::new(
                        "INVALID_SIZE",
                        "box half extents must be positive",
                    ));
                }
            }
            Self::HalfPlane { origin, normal } => {
                pair(origin)?;
                pair(normal)?;
                if (normal[0].hypot(normal[1]) - 1.0).abs() > 1e-12 {
                    return Err(Error2::new(
                        "INVALID_NORMAL",
                        "half-plane normal must be unit length",
                    ));
                }
            }
            Self::Boundary(region) => {
                BoundaryRegion::new(region.loops.clone(), region.operation_id.clone())?;
            }
        }
        Ok(())
    }

    /// Shared arithmetic with Program2. Its public caller supplies finite
    /// query validation and the appropriate nonfinite-result policy.
    #[inline]
    pub(super) fn evaluate(self, point: Vec2) -> Result2<f64> {
        Ok(match self {
            Self::Circle { center, radius } => {
                (point[0] - center[0]).hypot(point[1] - center[1]) - radius
            }
            Self::Box {
                center,
                half_extents,
            } => {
                let x = (point[0] - center[0]).abs() - half_extents[0];
                let y = (point[1] - center[1]).abs() - half_extents[1];
                x.max(0.0).hypot(y.max(0.0)) + x.max(y).min(0.0)
            }
            Self::HalfPlane { origin, normal } => {
                ((point[0] - origin[0]) * normal[0] + (point[1] - origin[1]) * normal[1])
                    / normal[0].hypot(normal[1])
            }
            Self::Boundary(region) => region.evaluate(point)?,
        })
    }
}

impl PlanarLeafSpec {
    fn as_leaf(&self) -> LeafRef<'_> {
        match self {
            Self::Circle { center, radius } => LeafRef::Circle {
                center: *center,
                radius: *radius,
            },
            Self::Box {
                center,
                half_extents,
            } => LeafRef::Box {
                center: *center,
                half_extents: *half_extents,
            },
            Self::HalfPlane { origin, normal } => LeafRef::HalfPlane {
                origin: *origin,
                normal: *normal,
            },
            Self::Boundary(region) => LeafRef::Boundary(region),
        }
    }
}

/// A checked leaf. Fields stay private so validation survives sharing and pose
/// changes; a borrowed spec exposes semantic geometry and span provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanarLeaf {
    spec: PlanarLeafSpec,
}

impl PlanarLeaf {
    pub fn new(spec: PlanarLeafSpec) -> Result2<Self> {
        spec.as_leaf().validate()?;
        Ok(Self { spec })
    }

    pub fn spec(&self) -> &PlanarLeafSpec {
        &self.spec
    }

    /// Only an explicitly validated boundary with no loops proves this fact.
    /// Other zeros, contacts and support-box relationships do not prove empty.
    pub fn is_known_empty(&self) -> bool {
        matches!(&self.spec, PlanarLeafSpec::Boundary(region) if region.is_empty())
    }

    pub fn evaluate(&self, point: Vec2) -> Result2<f64> {
        if !point.iter().all(|v| v.is_finite()) {
            return Err(Error2::new(
                "NONFINITE_NUMBER",
                "query coordinate must be finite",
            ));
        }
        let value = self.spec.as_leaf().evaluate(point)?;
        if value.is_nan() || (!self.is_known_empty() && !value.is_finite()) {
            return Err(Error2::new(
                "NONFINITE_RESULT",
                "planar leaf evaluation overflow",
            ));
        }
        Ok(value)
    }
}

/// How the complete planar field becomes a solid, in owner-local coordinates.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum PlanarLift {
    Extrusion(ExtrusionParameters),
    /// A complete turn about the local y axis, which is the drawing axis once
    /// the owner is recentered on it.
    Revolution,
}

impl PlanarLift {
    /// The planar coordinate every leaf of this owner reads at `local`.
    #[inline]
    pub fn plane_point(self, local: [f64; 3]) -> Vec2 {
        match self {
            Self::Extrusion(_) => [local[0], local[1]],
            Self::Revolution => [local[0].hypot(local[2]), local[1]],
        }
    }

    /// The solid's field from the complete planar value at `local`.
    #[inline]
    pub fn evaluate(self, phi: f64, local: [f64; 3]) -> f64 {
        match self {
            Self::Extrusion(extrusion) => extrusion.evaluate(phi, local[2]),
            Self::Revolution => phi,
        }
    }
}

impl From<ExtrusionParameters> for PlanarLift {
    fn from(extrusion: ExtrusionParameters) -> Self {
        Self::Extrusion(extrusion)
    }
}

/// Immutable numeric table for one profile-owning primitive. It holds no
/// executable Program2, register allocation, support box or output slot.
///
/// Coordinates and lift lengths already share one semantic unit system
/// and one owner-local recentering. A compiler separately proves empty outputs
/// and must not emit a runtime leaf evaluation for a known-empty boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct ProfilePayload {
    leaves: Arc<[PlanarLeaf]>,
    lift: PlanarLift,
}

impl ProfilePayload {
    pub fn new(leaves: Vec<PlanarLeaf>, lift: impl Into<PlanarLift>) -> Result2<Self> {
        if leaves.len() > eas3l_schema::limits::MAX_INSTRUCTIONS {
            return Err(Error2::new(
                "CAPACITY",
                "profile leaf table exceeds flat instruction capacity",
            ));
        }
        Ok(Self {
            leaves: leaves.into(),
            lift: lift.into(),
        })
    }

    pub fn leaves(&self) -> &[PlanarLeaf] {
        &self.leaves
    }

    pub fn leaf(&self, index: usize) -> Option<&PlanarLeaf> {
        self.leaves.get(index)
    }

    pub fn lift(&self) -> PlanarLift {
        self.lift
    }

    /// The slab of an extruded owner; `None` for any other lift.
    pub fn extrusion(&self) -> Option<ExtrusionParameters> {
        match self.lift {
            PlanarLift::Extrusion(extrusion) => Some(extrusion),
            PlanarLift::Revolution => None,
        }
    }
}
