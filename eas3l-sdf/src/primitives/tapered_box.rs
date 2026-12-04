//! A Box constructed with planar tapered walls before its edge rounding.
//!
//! Round is the exact signed distance to the six-plane inward offset plus a
//! sphere of the held radius. Other Box profiles read the normalized wall
//! distances, retaining the Box's three-component corner algebra. Nothing in
//! this module changes modifier ordering or the query/member transform.

use super::{is_custom_profile, profile_max, sd_box, smax, CHAMFER_CORNER, INV_SQRT2};

/// Construct a tapered Box and then apply its original Box rounding.
///
/// `data` is `(s0, k, ox, oy)`, with cross-section scale `s0 + k*z` and the
/// taper origin `(ox, oy)` in the two cyclic transverse member coordinates.
/// For `axis`, transverse x/y are `(axis+1)%3` / `(axis+2)%3`. Scale must be
/// positive throughout the original Box's axial interval. Rounding is held
/// constant until its inward-offset polyhedron collapses at the inradius.
/// Authored nonuniform object scale retains the existing member-space
/// rounding contract; this function adds no taper scaling to that rounding.
#[inline]
#[must_use]
pub fn sd_tapered_box(
    p: [f64; 3],
    half_ext: [f64; 3],
    rounding: f64,
    profile: f64,
    smooth: f64,
    axis: usize,
    data: [f64; 4],
) -> f64 {
    let [s0, k, ox, oy] = data;
    // Identity never enters the new arithmetic, including old overrounding
    // values and every Box profile's exact three-face corner convention.
    if k == 0.0 && s0 == 1.0 {
        return sd_box(p, half_ext, rounding, profile, smooth);
    }
    let axis = axis.min(2);
    let x = (axis + 1) % 3;
    let y = (axis + 2) % 3;
    let p = [p[x], p[y], p[axis]];
    let h = [half_ext[x], half_ext[y], half_ext[axis]];
    let origin = [ox, oy];
    // xLeft(z) = ox + (-hx-ox)*(s0+k*z), and similarly for
    // xRight/yLeft/yRight. This form avoids cancellation at unit scale.
    let lo: [f64; 2] = std::array::from_fn(|a| origin[a] * (1.0 - s0) - h[a] * s0);
    let hi: [f64; 2] = std::array::from_fn(|a| origin[a] * (1.0 - s0) + h[a] * s0);
    let lo_slope: [f64; 2] = std::array::from_fn(|a| (-h[a] - origin[a]) * k);
    let hi_slope: [f64; 2] = std::array::from_fn(|a| (h[a] - origin[a]) * k);
    let lo_len: [f64; 2] = std::array::from_fn(|a| (1.0 + lo_slope[a].powi(2)).sqrt());
    let hi_len: [f64; 2] = std::array::from_fn(|a| (1.0 + hi_slope[a].powi(2)).sqrt());

    // At a fixed z, an inscribed sphere fits between each opposing pair
    // iff r <= 2*h[a]*(s0+k*z)/(lo_len[a]+hi_len[a]). Maximizing the lesser
    // of those bounds and h.z-|z| gives this closed-form inradius.
    let q = (2.0 * h[0] / (lo_len[0] + hi_len[0])).min(2.0 * h[1] / (lo_len[1] + hi_len[1]));
    let inradius = h[2].min(q * (s0 + k.abs() * h[2]) / (1.0 + q * k.abs()));
    let r = if rounding < 0.0001 {
        0.0
    } else {
        rounding.min(inradius.max(0.0))
    };
    let d: [f64; 3] = [
        ((lo[0] + lo_slope[0] * p[2] - p[0]) / lo_len[0])
            .max((p[0] - hi[0] - hi_slope[0] * p[2]) / hi_len[0]),
        ((lo[1] + lo_slope[1] * p[2] - p[1]) / lo_len[1])
            .max((p[1] - hi[1] - hi_slope[1] * p[2]) / hi_len[1]),
        p[2].abs() - h[2],
    ];
    if rounding >= 0.0001 && profile >= 0.5 {
        // Each channel is a max of unit-normal plane distances. The
        // three-channel Jacobian's Gram matrix has row sums <= 1+zx+zy,
        // where zx/zy bound the absolute axial normal components. The Box
        // profile algebra is 1-Lipschitz in orthogonal channel coordinates,
        // so this continuous factor bounds the composed field as well.
        let zx = (lo_slope[0].abs() / lo_len[0]).max(hi_slope[0].abs() / hi_len[0]);
        let zy = (lo_slope[1].abs() / lo_len[1]).max(hi_slope[1].abs() / hi_len[1]);
        return box_profile_channels(d, r, profile, smooth) / (1.0 + zx + zy).sqrt();
    }

    let inner = d[0].max(d[1]).max(d[2]) + r;
    if inner <= 0.0 {
        return inner - r;
    }
    let inner_lo: [f64; 2] = std::array::from_fn(|a| lo[a] + r * lo_len[a]);
    let inner_hi: [f64; 2] = std::array::from_fn(|a| hi[a] - r * hi_len[a]);
    let mut lower = -h[2] + r;
    let mut upper = h[2] - r;
    // Opposing side planes can meet before an inward-offset cap. Clip the
    // axial interval at those meetings so every slice is a real rectangle.
    for a in 0..2 {
        let width = 2.0 * h[a] * s0 - r * (lo_len[a] + hi_len[a]);
        let slope = 2.0 * h[a] * k;
        if slope > 0.0 {
            lower = lower.max(-width / slope);
        } else if slope < 0.0 {
            upper = upper.min(-width / slope);
        }
    }
    // At the inradius the interval may collapse; absorb final-ULP crossing.
    upper = upper.max(lower);
    let mut best = slice_distance_sq(
        p,
        inner_lo,
        inner_hi,
        lo_slope,
        hi_slope,
        p[2].clamp(lower, upper),
    );
    let sx = [0.0, lo_slope[0], hi_slope[0]];
    let sy = [0.0, lo_slope[1], hi_slope[1]];
    let dx = [0.0, p[0] - inner_lo[0], p[0] - inner_hi[0]];
    let dy = [0.0, p[1] - inner_lo[1], p[1] - inner_hi[1]];
    // For each coordinate the closest slice point is left/inside/right.
    // On each of the nine active states the squared distance is quadratic
    // in z. The true optimum is one state's stationary point or a cap;
    // evaluating every stationary candidate against the actual clamped
    // slice makes invalid-state candidates harmless. No iterative solver.
    for ix in 0..3 {
        for iy in 0..3 {
            if ix == 0 && iy == 0 {
                continue;
            }
            let z = ((p[2] + sx[ix] * dx[ix] + sy[iy] * dy[iy])
                / (1.0 + sx[ix] * sx[ix] + sy[iy] * sy[iy]))
                .clamp(lower, upper);
            best = best.min(slice_distance_sq(
                p, inner_lo, inner_hi, lo_slope, hi_slope, z,
            ));
        }
    }
    best.sqrt() - r
}

#[inline]
fn slice_distance_sq(
    p: [f64; 3],
    lo: [f64; 2],
    hi: [f64; 2],
    lo_slope: [f64; 2],
    hi_slope: [f64; 2],
    z: f64,
) -> f64 {
    let lx = lo[0] + lo_slope[0] * z;
    let ly = lo[1] + lo_slope[1] * z;
    let hx = (hi[0] + hi_slope[0] * z).max(lx);
    let hy = (hi[1] + hi_slope[1] * z).max(ly);
    let dx = p[0] - p[0].clamp(lx, hx);
    let dy = p[1] - p[1].clamp(ly, hy);
    let dz = p[2] - z;
    dx * dx + dy * dy + dz * dz
}

/// The existing sd_box three-face profile algebra, with normalized signed
/// wall distances in place of abs(p)-half_ext. Keep its corner coefficient,
/// smooth-chamfer order and custom-profile three-pair max intact.
#[inline]
fn box_profile_channels(d: [f64; 3], r: f64, profile: f64, smooth: f64) -> f64 {
    if is_custom_profile(profile) {
        let xy = profile_max(d[0], d[1], r, profile, smooth);
        let yz = profile_max(d[1], d[2], r, profile, smooth);
        let xz = profile_max(d[0], d[2], r, profile, smooth);
        return xy.max(yz).max(xz);
    }
    let q = [d[0] + r, d[1] + r, d[2] + r];
    let interior = q[0].max(q[1]).max(q[2]).min(0.0);
    let e = [q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)];
    if profile > 3.5 {
        let e2 = [e[0] * e[0], e[1] * e[1], e[2] * e[2]];
        let e4 = [e2[0] * e2[0], e2[1] * e2[1], e2[2] * e2[2]];
        return interior
            + (e4[0] * e4[0] + e4[1] * e4[1] + e4[2] * e4[2])
                .sqrt()
                .sqrt()
                .sqrt()
            - r;
    }
    if profile > 2.5 {
        return interior + (e[0] * e[0] * e[0] + e[1] * e[1] * e[1] + e[2] * e[2] * e[2]).cbrt()
            - r;
    }
    if profile > 1.5 {
        let e2 = [e[0] * e[0], e[1] * e[1], e[2] * e[2]];
        return interior
            + (e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2])
                .sqrt()
                .sqrt()
            - r;
    }
    let a = e[0].min(e[1]).min(e[2]);
    let c = e[0].max(e[1]).max(e[2]);
    let m = e[0] + e[1] + e[2] - a - c;
    let corner3 = (a + m + c) * CHAMFER_CORNER;
    if smooth < 0.001 {
        return interior + c.max(((c + m) * INV_SQRT2).max(corner3)) - r;
    }
    if smooth >= r * 0.5 {
        return interior + (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt() - r;
    }
    let xy = (e[0] + e[1]) * INV_SQRT2;
    let yz = (e[1] + e[2]) * INV_SQRT2;
    let xz = (e[0] + e[2]) * INV_SQRT2;
    let edge2 = smax(xy, smax(yz, xz, smooth), smooth);
    let exterior = smax(c, smax(edge2, corner3, smooth), smooth);
    interior + exterior - r
}

#[cfg(test)]
#[path = "tapered_box_tests.rs"]
mod tests;
