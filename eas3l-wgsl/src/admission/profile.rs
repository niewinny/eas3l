//! Finite-range arms for the flat profile instructions, in the same style as
//! the other complete-field operations: every value the selected WGSL computes
//! stays finite for every point in the admitted domain. Sign and distance
//! accuracy are qualified by native/GPU parity gates, as for the other fields.
use super::{numeric, rounded_bound, scalar_bound, GpuTapeError};
use eas3l_compile::ir::{ChainIR, PrimIR};
use eas3l_compile::profile::ProfilePlan;
use eas3l_sdf::field2::{PlanarLeafSpec, Span2};

fn length(v: [f64; 2]) -> f64 {
    v[0].hypot(v[1])
}

/// Largest distance from the owner origin to the geometry a leaf reads. A
/// signed distance to that geometry is then at most `|uv| + extent`.
fn leaf_extent(spec: &PlanarLeafSpec) -> f64 {
    match spec {
        PlanarLeafSpec::Circle { center, radius } => length(*center) + radius.abs(),
        PlanarLeafSpec::Box {
            center,
            half_extents,
        } => length(*center) + length(*half_extents),
        PlanarLeafSpec::HalfPlane { origin, .. } => length(*origin),
        PlanarLeafSpec::Boundary(region) => region
            .loops
            .iter()
            .flat_map(|loop_| &loop_.spans)
            .map(|span| {
                let endpoints = length(span.start()).max(length(span.end()));
                match span.geometry {
                    Span2::Line(_) => endpoints,
                    Span2::Arc(arc) => {
                        let start = [arc.start[0] - arc.center[0], arc.start[1] - arc.center[1]];
                        endpoints.max(length(arc.center) + length(start))
                    }
                }
            })
            .fold(0.0, f64::max),
    }
}

fn plan(chain: &ChainIR, owner: usize, at: usize) -> Result<&ProfilePlan, GpuTapeError> {
    chain
        .profile_plans
        .get(owner)
        .and_then(|plan| plan.as_deref())
        .ok_or_else(|| numeric(at, "profile instruction has no checked owner program"))
}

/// Unscaled Phi of one leaf at owner-local `local`.
pub(super) fn leaf(
    chain: &ChainIR,
    owner: usize,
    leaf: usize,
    local: [f64; 3],
    at: usize,
) -> Result<f64, GpuTapeError> {
    let payload = plan(chain, owner, at)?.payload();
    let spec = payload
        .leaves()
        .get(leaf)
        .ok_or_else(|| numeric(at, "profile leaf is outside its owner table"))?
        .spec();
    scalar_bound(
        rounded_bound(length(payload.lift().plane_point(local)) + leaf_extent(spec)),
        at,
        "profile leaf field",
    )
}

/// All six Phi Booleans return one operand, up to the smooth term width/4.
pub(super) fn combine(a: f64, b: f64, width: f32, at: usize) -> Result<f64, GpuTapeError> {
    scalar_bound(
        rounded_bound(a.max(b) + f64::from(width.max(0.0)) / 4.0),
        at,
        "profile Phi combine",
    )
}

/// The literal extrusion equation, including its owner scale.
pub(super) fn lift(
    chain: &ChainIR,
    owner: usize,
    primitive: &PrimIR,
    phi: f64,
    local: [f64; 3],
    at: usize,
) -> Result<f64, GpuTapeError> {
    let scale = f64::from(primitive.min_scale);
    let Some(extrusion) = plan(chain, owner, at)?.payload().extrusion() else {
        return scalar_bound(rounded_bound(phi * scale), at, "profile revolved field");
    };
    // (A shaped rim's tail reaches no further than its rounding and Smooth together.)
    let cap = extrusion.cap_rounding().abs() + extrusion.cap_smooth().abs();
    let a = scalar_bound(rounded_bound(phi + cap), at, "profile lift width term")?;
    let b = scalar_bound(
        rounded_bound(local[2] + extrusion.offset().abs() + extrusion.depth().abs() + cap),
        at,
        "profile lift slab term",
    )?;
    scalar_bound(
        rounded_bound((2.0 * (a + b) + cap) * scale),
        at,
        "profile lifted field",
    )
}
