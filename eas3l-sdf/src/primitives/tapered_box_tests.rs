use super::*;
use nalgebra::{Matrix3, Matrix4, Vector3, Vector4};

type Plane = (Vector3<f64>, f64);

fn permute(p: [f64; 3], axis: usize) -> [f64; 3] {
    let mut out = [0.0; 3];
    out[(axis + 1) % 3] = p[0];
    out[(axis + 2) % 3] = p[1];
    out[axis] = p[2];
    out
}

fn planes_from_vertices(h: [f64; 3], data: [f64; 4]) -> [Plane; 6] {
    let [s0, k, ox, oy] = data;
    let vertices: [Vector3<f64>; 8] = std::array::from_fn(|i| {
        let z = if i & 4 == 0 { -h[2] } else { h[2] };
        let scale = s0 + k * z;
        Vector3::new(
            ox + ((if i & 1 == 0 { -h[0] } else { h[0] }) - ox) * scale,
            oy + ((if i & 2 == 0 { -h[1] } else { h[1] }) - oy) * scale,
            z,
        )
    });
    let center = vertices.iter().copied().sum::<Vector3<f64>>() / 8.0;
    let faces = [
        [0, 2, 4],
        [1, 5, 3],
        [0, 4, 1],
        [2, 3, 6],
        [0, 1, 2],
        [4, 6, 5],
    ];
    std::array::from_fn(|f| {
        let [a, b, c] = faces[f];
        let mut n = (vertices[b] - vertices[a])
            .cross(&(vertices[c] - vertices[a]))
            .normalize();
        let mut bound = n.dot(&vertices[a]);
        if n.dot(&center) > bound {
            n = -n;
            bound = -bound;
        }
        (n, bound)
    })
}

/// Independent four-variable LP vertex enumeration, not the production
/// inradius formula or one-dimensional projection-state enumeration.
fn oracle_inradius(planes: &[Plane; 6]) -> f64 {
    let mut best = 0.0f64;
    for mask in 0u32..64 {
        if mask.count_ones() != 4 {
            continue;
        }
        let active: Vec<usize> = (0..6).filter(|i| mask & (1 << i) != 0).collect();
        let a = Matrix4::from_fn(|row, col| {
            if col < 3 {
                planes[active[row]].0[col]
            } else {
                1.0
            }
        });
        let b = Vector4::from_fn(|row, _| planes[active[row]].1);
        let Some(solution) = a.lu().solve(&b) else {
            continue;
        };
        let center = Vector3::new(solution[0], solution[1], solution[2]);
        let radius = solution[3];
        if radius >= 0.0
            && planes
                .iter()
                .all(|(n, b)| n.dot(&center) + radius <= b + 1e-10)
        {
            best = best.max(radius);
        }
    }
    best
}

/// Independent 3D KKT projection onto all six offset planes. Every
/// admissible one/two/three-face active set is solved and checked.
fn oracle_round(p: [f64; 3], planes: &[Plane; 6], requested: f64) -> f64 {
    let radius = if requested < 0.0001 {
        0.0
    } else {
        requested.min(oracle_inradius(planes))
    };
    let p = Vector3::from(p);
    let inside = planes
        .iter()
        .map(|(n, b)| n.dot(&p) - b + radius)
        .fold(f64::NEG_INFINITY, f64::max);
    if inside <= 0.0 {
        return inside - radius;
    }
    let mut best = f64::INFINITY;
    for mask in 1u32..64 {
        let count = mask.count_ones() as usize;
        if count > 3 {
            continue;
        }
        let active: Vec<usize> = (0..6).filter(|i| mask & (1 << i) != 0).collect();
        let mut gram = Matrix3::identity();
        let mut rhs = Vector3::zeros();
        for i in 0..count {
            rhs[i] = planes[active[i]].0.dot(&p) - planes[active[i]].1 + radius;
            for j in 0..count {
                gram[(i, j)] = planes[active[i]].0.dot(&planes[active[j]].0);
            }
        }
        let Some(lambda) = gram.lu().solve(&rhs) else {
            continue;
        };
        if (0..count).any(|i| lambda[i] < -1e-9) {
            continue;
        }
        let mut closest = p;
        for i in 0..count {
            closest -= lambda[i] * planes[active[i]].0;
        }
        if planes
            .iter()
            .all(|(n, b)| n.dot(&closest) <= b - radius + 1e-9)
        {
            best = best.min((p - closest).norm());
        }
    }
    assert!(
        best.is_finite(),
        "independent projection had no feasible active set"
    );
    best - radius
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / ((1u64 << 53) as f64)
    }
    fn point(&mut self, span: f64) -> [f64; 3] {
        std::array::from_fn(|_| (self.next() * 2.0 - 1.0) * span)
    }
}

#[test]
fn zero_taper_keeps_every_box_profile_and_corner_bit_for_bit() {
    let mut rng = Rng(7943);
    let h = [0.8, 0.6, 0.9];
    for axis in 0..3 {
        for profile in (0..=13).chain(32..=63) {
            for rounding in [0.0, 0.12, 2.0] {
                for smooth in [0.0, 0.02, 0.25] {
                    for _ in 0..25 {
                        let p = rng.point(1.5);
                        let expected = sd_box(p, h, rounding, f64::from(profile), smooth);
                        for origin in [[0.0, 0.0], [3.4, -2.7]] {
                            let actual = sd_tapered_box(
                                p,
                                h,
                                rounding,
                                f64::from(profile),
                                smooth,
                                axis,
                                [1.0, 0.0, origin[0], origin[1]],
                            );
                            assert_eq!(actual.to_bits(), expected.to_bits());
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn round_matches_independent_six_plane_projection_and_inradius() {
    let mut rng = Rng(991367);
    let h = [0.8, 0.6, 0.9];
    for data in [
        [1.0, -0.4, 0.0, 0.0],
        [0.7, 0.6, 2.1, -1.7],
        [0.55, -0.6, -2.8, 1.3],
        [1.4, 0.2, 0.17, 2.8],
    ] {
        let planes = planes_from_vertices(h, data);
        for rounding in [0.0, 0.07, 0.2, 10.0] {
            for _ in 0..20 {
                let p = rng.point(3.0);
                let expected = oracle_round(p, &planes, rounding);
                for axis in 0..3 {
                    let actual = sd_tapered_box(
                        permute(p, axis),
                        permute(h, axis),
                        rounding,
                        0.0,
                        0.0,
                        axis,
                        data,
                    );
                    assert!(
                        (actual - expected).abs() < 2e-9,
                        "axis{axis}, data{data:?}, r{rounding}, p{p:?}: {actual} != {expected}"
                    );
                }
            }
        }
    }
}

fn eroded_intersection(planes: &[Plane; 6], indices: [usize; 3], radius: f64) -> Vector3<f64> {
    let a = Matrix3::from_fn(|row, col| planes[indices[row]].0[col]);
    let b = Vector3::from_fn(|row, _| planes[indices[row]].1 - radius);
    a.lu().solve(&b).unwrap()
}

#[test]
fn round_radius_is_constant_at_slanted_edges_caps_and_three_face_corners() {
    let h = [1.2, 0.7, 1.0];
    let data = [0.8, -0.35, 2.3, -1.4];
    let radius = 0.075;
    let planes = planes_from_vertices(h, data);
    for axis in 0..3 {
        for cap in [4, 5] {
            let vertex = eroded_intersection(&planes, [1, 3, cap], radius);
            for normal in [
                planes[1].0 + planes[3].0 + planes[cap].0,
                planes[1].0 * 0.3 + planes[3].0 * 1.7 + planes[cap].0,
            ] {
                let p = vertex + normal.normalize() * radius;
                let actual = sd_tapered_box(
                    permute(p.into(), axis),
                    permute(h, axis),
                    radius,
                    0.0,
                    0.0,
                    axis,
                    data,
                );
                assert!(actual.abs() < 1e-12, "axis{axis} cap{cap}: {actual}");
            }
            let mut edge_center = vertex;
            // Move off the Y wall into the middle of this X/cap edge.
            let z = vertex[2];
            let ylo = (planes[2].1 - radius - planes[2].0[2] * z) / planes[2].0[1];
            let yhi = (planes[3].1 - radius - planes[3].0[2] * z) / planes[3].0[1];
            edge_center[1] = (ylo + yhi) * 0.5;
            let p = edge_center + (planes[1].0 + planes[cap].0).normalize() * radius;
            assert!(
                sd_tapered_box(
                    permute(p.into(), axis),
                    permute(h, axis),
                    radius,
                    0.0,
                    0.0,
                    axis,
                    data
                )
                .abs()
                    < 1e-12
            );
        }
        for z in [-0.5, 0.0, 0.4] {
            let mut side_planes = planes;
            side_planes[4] = (Vector3::new(0.0, 0.0, 1.0), z + radius);
            let edge = eroded_intersection(&side_planes, [1, 3, 4], radius);
            let p = edge + (planes[1].0 + planes[3].0).normalize() * radius;
            assert!(
                sd_tapered_box(
                    permute(p.into(), axis),
                    permute(h, axis),
                    radius,
                    0.0,
                    0.0,
                    axis,
                    data
                )
                .abs()
                    < 1e-12
            );
        }
    }
}

#[test]
fn all_profiles_approach_the_existing_three_face_box_as_taper_vanishes() {
    let mut rng = Rng(1996);
    let h = [0.8, 0.6, 0.9];
    for profile in (0..=13).chain(32..=63) {
        for smooth in [0.0, 0.02, 0.25] {
            for _ in 0..50 {
                let p = rng.point(1.5);
                let expected = sd_box(p, h, 0.12, f64::from(profile), smooth);
                for k in [-1e-9, 1e-9] {
                    let actual = sd_tapered_box(
                        p,
                        h,
                        0.12,
                        f64::from(profile),
                        smooth,
                        2,
                        [1.0, k, 2.7, -3.2],
                    );
                    assert!(
                        (actual - expected).abs() < 1e-7,
                        "profile{profile}, smooth{smooth}, p{p:?}: {actual} != {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn all_profiles_keep_a_unit_lipschitz_bound_with_offset_origins_and_radius_collapse() {
    let mut rng = Rng(387);
    let h = [0.8, 0.6, 0.9];
    let step = 1e-5;
    for profile in (0..=13).chain(32..=63) {
        for data in [[0.55, -0.6, -2.8, 1.3], [1.3, 0.4, 2.7, -1.4]] {
            for radius in [0.075, 10.0] {
                for smooth in [0.0, 0.02, 0.3] {
                    for _ in 0..64 {
                        let p = rng.point(2.0);
                        let f =
                            |p| sd_tapered_box(p, h, radius, f64::from(profile), smooth, 2, data);
                        let mut gradient2 = 0.0;
                        for axis in 0..3 {
                            let mut a = p;
                            let mut b = p;
                            a[axis] += step;
                            b[axis] -= step;
                            gradient2 += ((f(a) - f(b)) / (2.0 * step)).powi(2);
                        }
                        assert!(gradient2 <= 1.00001,
                            "p{profile}, data{data:?}, r{radius}, smooth{smooth}, p{p:?}: grad2{gradient2}");
                    }
                }
            }
        }
    }
}

#[test]
fn pointed_tips_and_large_requested_rounding_remain_finite() {
    for axis in 0..3 {
        for sign in [-1.0, 1.0] {
            let h = [1.2, 0.4, 0.001];
            let data = [0.50005, sign * 499.95, 4.0, -3.0];
            for profile in (0..=13).chain(32..=63) {
                for radius in [0.0, 0.0002, 100.0] {
                    for z in -12..=12 {
                        let p = [0.1, -0.03, f64::from(z) * 0.0001];
                        assert!(sd_tapered_box(
                            permute(p, axis),
                            permute(h, axis),
                            radius,
                            f64::from(profile),
                            0.0001,
                            axis,
                            data
                        )
                        .is_finite());
                    }
                }
            }
        }
    }
}
