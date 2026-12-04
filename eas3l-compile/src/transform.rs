//! Per-prim transform resolution — the UNIFIED port of
//! `engine/prim_data.py::get_prim_data` linalg + `chain_transforms.py` refit.
//! One `resolve_prim` replaces both v3 paths (the audit verdict:
//! "unify the slow and fast paths into one transform-from-snapshot function").
//!
//! Precision discipline: the 4×4 inversion is done
//! in **f64** (matching CPython `mathutils.Matrix.inverted()`), then downcast
//! to f32 for the GPU-consumed `inv_matrix`. The world-AABB and min_scale are
//! computed in f64 and stored f32.

use nalgebra::{Matrix3, Matrix4};

use crate::ir::{PrimIR, RawPrim};
use crate::rounding::{ceil_to_f32, floor_to_f32};

/// Ray-box test padding.
pub const BBOX_PADDING: f64 = 0.01;

/// Column-major 16-float → nalgebra Matrix4 (column-major native).
#[inline]
fn mat4_from_col_major(m: &[f64; 16]) -> Matrix4<f64> {
    Matrix4::from_column_slice(m)
}

#[inline]
fn mat4_to_col_major_f32(m: &Matrix4<f64>) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for (i, v) in m.as_slice().iter().enumerate() {
        out[i] = *v as f32;
    }
    out
}

/// Extract per-axis world scale as the L2 norm of each rotation column (column
/// 0/1/2 of the 3×3).
fn matrix_scale(world: &Matrix4<f64>) -> (f64, f64, f64) {
    let sx = (world[(0, 0)].powi(2) + world[(1, 0)].powi(2) + world[(2, 0)].powi(2)).sqrt();
    let sy = (world[(0, 1)].powi(2) + world[(1, 1)].powi(2) + world[(2, 1)].powi(2)).sqrt();
    let sz = (world[(0, 2)].powi(2) + world[(1, 2)].powi(2) + world[(2, 2)].powi(2)).sqrt();
    (sx, sy, sz)
}

/// The singular values of the 3×3 linear part of `m`.
fn singular_values(m: &Matrix4<f64>) -> nalgebra::Vector3<f64> {
    let linear = Matrix3::new(
        m[(0, 0)],
        m[(0, 1)],
        m[(0, 2)],
        m[(1, 0)],
        m[(1, 1)],
        m[(1, 2)],
        m[(2, 0)],
        m[(2, 1)],
        m[(2, 2)],
    );
    linear.svd(false, false).singular_values
}

/// Maximum singular value of the effective 3×3 linear transform.
///
/// Column lengths are exact for orthogonal TRS but not for shear. The largest
/// singular value is the actual maximum world stretch, which is the
/// denominator required by the distance-fidelity lower bound.
fn max_singular_value(m: &Matrix4<f64>) -> f64 {
    singular_values(m).iter().copied().fold(0.0_f64, f64::max)
}

/// Columns whose cosine stays under this are orthogonal — a float matrix of
/// moves, turns and scales is off by about 1e-7.
const SHEAR_COSINE: f64 = 1.0e-6;

/// The factor a prim's local field is multiplied by to read world distance:
/// the least stretch of `world`, its smallest singular value. The local field
/// is 1-Lipschitz, so scaled by that it bounds the world distance.
///
/// While the three columns are orthogonal (any move, turn and scale, a mirror
/// included) the least stretch is the shortest column, and that is returned
/// there, bit for bit what it always was. A shear — a shape turned inside a
/// parent scaled unevenly — squeezes some direction more than any column
/// shows: under a parent scaled (1, 0.25, 1) a child turned 45 degrees has
/// columns of 0.73 but world Y squeezed to 0.25. Scaled by the column the
/// field read 2.9 times the distance there and the march stepped through the
/// shape: most of it did not draw. A column that is not finite, or zero,
/// keeps the shortest column too (the fidelity lane fails conservative on
/// it). Python sizes what must match the field by asking for this one,
/// `engine/chain_build/transform.py::_field_scale`.
fn field_scale(world: &Matrix4<f64>) -> f64 {
    let (sx, sy, sz) = matrix_scale(world);
    let shortest = sx.min(sy).min(sz);
    if !shortest.is_finite() || shortest <= 0.0 {
        return shortest;
    }
    let col = |k: usize| world.fixed_view::<3, 1>(0, k);
    let sheared =
        |i: usize, j: usize, li: f64, lj: f64| col(i).dot(&col(j)).abs() > SHEAR_COSINE * li * lj;
    if !(sheared(0, 1, sx, sy) || sheared(0, 2, sx, sz) || sheared(1, 2, sy, sz)) {
        return shortest;
    }
    singular_values(world).min().min(shortest)
}

/// The canonical field scale of a column-major source matrix, shared by
/// authoring preparation and the compiled primitive transform.
pub fn source_field_scale(world: &[f64; 16]) -> f64 {
    field_scale(&mat4_from_col_major(world))
}

/// The world-unit distance lanes `(min_scale, dist_fidelity)`, stored f32.
fn distance_lanes(world: &Matrix4<f64>, eff: &Matrix4<f64>) -> (f32, f32) {
    // min_scale from the WORLD matrix (not eff: a plane frame is a turn).
    // Every primitive field is 1-Lipschitz in its own units — the curve tube
    // (a min of sphere distances) and the revolve (a folded polygon distance)
    // included — so the least stretch is all there is.
    let min_scale = field_scale(world);
    let sigma_max = max_singular_value(eff);
    let dist_fidelity =
        if min_scale.is_finite() && min_scale > 0.0 && sigma_max.is_finite() && sigma_max > 0.0 {
            (min_scale / sigma_max).clamp(0.0, 1.0)
        } else {
            // Fail conservative: a later bounds/culling consumer must disable
            // the optimization or fail the chain loudly. Treating an unknown
            // transform as fidelity 1 would under-expand smooth operations.
            0.0
        };
    (min_scale as f32, dist_fidelity as f32)
}

/// Translation 4×4 (column-major), for the `-bbox_center` pre-translate.
fn translation(t: [f64; 3]) -> Matrix4<f64> {
    let mut m = Matrix4::identity();
    m[(0, 3)] = t[0];
    m[(1, 3)] = t[1];
    m[(2, 3)] = t[2];
    m
}

/// Resolve one raw prim into a `PrimIR` (inv_matrix + world AABB + min_scale).
///
/// `raw.world_matrix` and `raw.curve_plane_matrix` are column-major f64.
/// `curve_plane_matrix` is `Some` only when the prim carries a non-identity
/// best-fit plane frame (3D planar CURVE / CURVE_REVOLVE); when `Some` it is
/// folded into the effective frame `eff = world * plane` exactly as
/// `get_prim_data` does, so the AABB hugs the tilted extrude.
#[must_use]
pub fn resolve_prim(raw: &RawPrim) -> PrimIR {
    resolve(raw, None)
}

/// [`resolve_prim`] with the world-unit distance lanes (`min_scale`,
/// `dist_fidelity`) taken from the caller instead of derived from `raw`'s
/// matrix. The LOCAL shadow resolves members in the root frame but keeps the
/// live chain's WORLD lanes; deriving them here would be a 3×3 SVD per member
/// whose result is immediately overwritten. Every other field is computed
/// exactly as [`resolve_prim`] computes it.
#[must_use]
pub(crate) fn resolve_prim_with_distance(
    raw: &RawPrim,
    min_scale: f32,
    dist_fidelity: f32,
) -> PrimIR {
    resolve(raw, Some((min_scale, dist_fidelity)))
}

fn resolve(raw: &RawPrim, distance: Option<(f32, f32)>) -> PrimIR {
    resolve_with_inverse(raw, distance, None)
}

/// Reuse canonical box/scale math with a checked, already-centered semantic
/// profile inverse. Its GPU narrowing is validated by the GPU adapter.
pub(crate) fn resolve_profile_owner(
    raw: &RawPrim,
    inverse: &[f64; 16],
    distance: Option<(f32, f32)>,
) -> PrimIR {
    resolve_with_inverse(raw, distance, Some(inverse))
}

fn resolve_with_inverse(
    raw: &RawPrim,
    distance: Option<(f32, f32)>,
    profile_inverse: Option<&[f64; 16]>,
) -> PrimIR {
    let world = mat4_from_col_major(&raw.world_matrix);

    // Effective frame: world @ plane_frame for plane-framed curves (else world).
    let eff = match raw.curve_plane_matrix {
        Some(ref pf) => world * mat4_from_col_major(pf),
        None => world,
    };

    let c = raw.bbox_center;
    let inv = if let Some(inverse) = profile_inverse {
        mat4_from_col_major(inverse)
    } else {
        // The ordinary legacy path keeps its singular identity fallback.
        let mut inv = eff.try_inverse().unwrap_or_else(Matrix4::identity);
        if c[0] != 0.0 || c[1] != 0.0 || c[2] != 0.0 {
            inv = translation([-c[0], -c[1], -c[2]]) * inv;
        }
        inv
    };
    let inv_matrix = mat4_to_col_major_f32(&inv);

    let (min_scale, dist_fidelity) = distance.unwrap_or_else(|| distance_lanes(&world, &eff));

    // World AABB via abs-of-rotation-columns (NO 8-corner expansion). The
    // center is transformed by eff (translation included); half-extents fold
    // through |eff rotation cols|. ±BBOX_PADDING.
    let (cx, cy, cz) = (c[0], c[1], c[2]);
    let (hx, hy, hz) = (
        raw.half_extents[0] as f64,
        raw.half_extents[1] as f64,
        raw.half_extents[2] as f64,
    );
    let wcx = eff[(0, 0)] * cx + eff[(0, 1)] * cy + eff[(0, 2)] * cz + eff[(0, 3)];
    let wcy = eff[(1, 0)] * cx + eff[(1, 1)] * cy + eff[(1, 2)] * cz + eff[(1, 3)];
    let wcz = eff[(2, 0)] * cx + eff[(2, 1)] * cy + eff[(2, 2)] * cz + eff[(2, 3)];
    let ex = eff[(0, 0)].abs() * hx + eff[(0, 1)].abs() * hy + eff[(0, 2)].abs() * hz;
    let ey = eff[(1, 0)].abs() * hx + eff[(1, 1)].abs() * hy + eff[(1, 2)].abs() * hz;
    let ez = eff[(2, 0)].abs() * hx + eff[(2, 1)].abs() * hy + eff[(2, 2)].abs() * hz;

    let mut bbox_min = [
        floor_to_f32(wcx - ex - BBOX_PADDING),
        floor_to_f32(wcy - ey - BBOX_PADDING),
        floor_to_f32(wcz - ez - BBOX_PADDING),
    ];
    let mut bbox_max = [
        ceil_to_f32(wcx + ex + BBOX_PADDING),
        ceil_to_f32(wcy + ey + BBOX_PADDING),
        ceil_to_f32(wcz + ez + BBOX_PADDING),
    ];

    // Non-finite ingestion gate — THE chokepoint where hostile transforms
    // enter the pipeline. A NaN world matrix passes nalgebra's try_inverse
    // (it gates on `determinant.is_zero()`, which is FALSE for NaN), and a
    // prim scale ≲ 2.9e-39 overflows the f64→f32 downcast above to ±inf.
    // Downstream nothing re-detects it: fingerprints hash NaN as 0, the
    // renderer's rigid-bake path used to PANIC on it (localize.rs pivot
    // search), and a NaN AABB silently un-bins the chain. Substitute the
    // identity inverse + a unit box at the origin: degenerate but finite and
    // VISIBLE, with one stderr line naming the object.
    let mut inv_matrix = inv_matrix;
    if profile_inverse.is_none()
        && (inv_matrix.iter().any(|v| !v.is_finite())
            || bbox_min
                .iter()
                .chain(bbox_max.iter())
                .any(|v| !v.is_finite()))
    {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "chisel: prim on object {:?} has a non-finite transform (NaN or \
                 overflowed scale) — substituting the identity so the session \
                 survives. Fix the object's transform. (warns once/session)",
                raw.obj,
            );
        }
        inv_matrix = [0.0; 16];
        inv_matrix[0] = 1.0;
        inv_matrix[5] = 1.0;
        inv_matrix[10] = 1.0;
        inv_matrix[15] = 1.0;
        bbox_min = [-1.0, -1.0, -1.0];
        bbox_max = [1.0, 1.0, 1.0];
    }

    PrimIR {
        obj: raw.obj,
        inv_matrix,
        prim_type: raw.prim_type,
        rounding: raw.rounding,
        profile: raw.profile,
        chamfer_smooth: raw.chamfer_smooth,
        shape_param: raw.shape_param,
        bevel: raw.bevel,
        bevel_profile: raw.bevel_profile,
        bevel_chamfer_smooth: raw.bevel_chamfer_smooth,
        half_extents: raw.half_extents,
        bbox_min,
        bbox_max,
        min_scale,
        dist_fidelity,
        curve_cyclic: raw.curve_cyclic,
        curve_vert_start: raw.curve_vert_start,
        curve_vert_count: raw.curve_vert_count,
        taper: raw.taper,
        material_color: raw.material_color,
        material_blend: raw.material_blend,
        material_mix: raw.material_mix,
        grid: raw.grid,
        curve_plane_matrix: raw.curve_plane_matrix.map(|pf| {
            let mut out = [0.0f32; 16];
            for (i, v) in pf.iter().enumerate() {
                out[i] = *v as f32;
            }
            out
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{MeshGridRef, ObjectId};

    fn translated_sphere(x: f64, radius: f32) -> RawPrim {
        RawPrim {
            obj: ObjectId(1),
            world_matrix: [
                1.0, 0.0, 0.0, 0.0, // column 0
                0.0, 1.0, 0.0, 0.0, // column 1
                0.0, 0.0, 1.0, 0.0, // column 2
                x, 0.0, 0.0, 1.0, // translation column
            ],
            bbox_center: [0.0; 3],
            prim_type: eas3l_schema::primitives::PRIM_SPHERE,
            rounding: 0.0,
            profile: 0.0,
            chamfer_smooth: 0.0,
            shape_param: 0.0,
            bevel: 0.0,
            bevel_profile: 0.0,
            bevel_chamfer_smooth: 0.0,
            half_extents: [radius; 3],
            min_scale_unused: 1.0,
            curve_cyclic: false,
            curve_vert_start: 0,
            curve_vert_count: 0,
            taper: 0.0,
            material_color: [1.0; 3],
            material_blend: 0.0,
            material_mix: 0.0,
            curve_plane_matrix: None,
            grid: MeshGridRef::default(),
        }
    }

    /// `raw` with the 3×3 of its world matrix replaced by `linear`.
    fn with_linear(mut raw: RawPrim, linear: &Matrix3<f64>) -> RawPrim {
        for col in 0..3 {
            for row in 0..3 {
                raw.world_matrix[4 * col + row] = linear[(row, col)];
            }
        }
        raw
    }

    /// The non-finite ingestion gate. A NaN world
    /// matrix passes nalgebra's `try_inverse` (det-is-zero test is false for
    /// NaN), and a scale ≲ 2.9e-39 overflows the f64→f32 downcast to ±inf —
    /// both used to flow downstream unfiltered (the renderer's rigid-bake
    /// path panicked on them). `resolve_prim` must now emit a finite
    /// identity inverse + a finite unit box instead.
    #[test]
    fn nonfinite_transform_sanitized() {
        let assert_sane = |prim: &PrimIR, label: &str| {
            assert!(
                prim.inv_matrix.iter().all(|v| v.is_finite()),
                "{label}: non-finite inv_matrix leaked: {:?}",
                prim.inv_matrix,
            );
            assert!(
                prim.bbox_min
                    .iter()
                    .chain(prim.bbox_max.iter())
                    .all(|v| v.is_finite()),
                "{label}: non-finite bbox leaked: {:?}/{:?}",
                prim.bbox_min,
                prim.bbox_max,
            );
        };

        let mut nan_world = translated_sphere(0.0, 1.0);
        nan_world.world_matrix[0] = f64::NAN;
        assert_sane(&resolve_prim(&nan_world), "nan world");

        // Tiny scale: the f64 inverse is ~1e39, which overflows the f32
        // downcast to inf.
        let mut tiny_scale = translated_sphere(0.0, 1.0);
        tiny_scale.world_matrix[0] = 1.0e-39;
        tiny_scale.world_matrix[5] = 1.0e-39;
        tiny_scale.world_matrix[10] = 1.0e-39;
        assert_sane(&resolve_prim(&tiny_scale), "tiny scale");
    }

    #[test]
    fn large_coordinate_primitive_bbox_rounds_outward() {
        let x = 1_000_000.0;
        let radius = 0.02;
        let prim = resolve_prim(&translated_sphere(x, radius));
        let true_min = x - f64::from(radius) - BBOX_PADDING;
        let true_max = x + f64::from(radius) + BBOX_PADDING;
        assert!(
            f64::from(prim.bbox_min[0]) <= true_min,
            "stored lower AABB clipped inward: {:?} > {true_min}",
            prim.bbox_min,
        );
        assert!(
            f64::from(prim.bbox_max[0]) >= true_max,
            "stored upper AABB clipped inward: {:?} < {true_max}",
            prim.bbox_max,
        );
    }

    #[test]
    fn distance_fidelity_tracks_non_uniform_scale() {
        let mut raw = translated_sphere(0.0, 1.0);
        raw.world_matrix[0] = 8.0;
        raw.world_matrix[5] = 2.0;
        raw.world_matrix[10] = 1.0;
        let prim = resolve_prim(&raw);
        assert_eq!(prim.min_scale, 1.0);
        assert!(
            (prim.dist_fidelity - 0.125).abs() <= 1.0e-6,
            "fidelity={}",
            prim.dist_fidelity
        );
    }

    #[test]
    fn distance_fidelity_uses_singular_value_for_shear() {
        let mut raw = translated_sphere(0.0, 1.0);
        // Column-major [[1, 1, 0], [0, 1, 0], [0, 0, 1]]: columns of 1 and
        // sqrt(2), singular values phi and 1/phi. The fidelity is the least
        // stretch over the most, 1/phi^2 (column lengths would say 1/phi
        // for the least and 1/sqrt(2) for the fidelity).
        raw.world_matrix[4] = 1.0;
        let prim = resolve_prim(&raw);
        let phi = (1.0 + 5.0_f64.sqrt()) * 0.5;
        assert!(
            (f64::from(prim.min_scale) - 1.0 / phi).abs() <= 1.0e-6,
            "min_scale={} expected={}",
            prim.min_scale,
            1.0 / phi
        );
        let expected = 1.0 / (phi * phi);
        assert!(
            (f64::from(prim.dist_fidelity) - expected).abs() <= 1.0e-6,
            "fidelity={} expected={expected}",
            prim.dist_fidelity
        );
    }

    /// A child turned 45 degrees about Z under a parent scaled (1, 0.25, 1):
    /// world = diag(1, 0.25, 1) · Rz(45°). Its columns are 0.73 long but it
    /// squeezes world Y to 0.25, and the field may be scaled by no more —
    /// along Y a point `d` past the surface is `d / 0.25` past it locally.
    #[test]
    fn sheared_min_scale_is_the_least_stretch() {
        let squeeze = Matrix3::from_diagonal(&nalgebra::Vector3::new(1.0, 0.25, 1.0));
        let turn = nalgebra::Rotation3::from_axis_angle(
            &nalgebra::Vector3::z_axis(),
            std::f64::consts::FRAC_PI_4,
        );
        let raw = with_linear(translated_sphere(0.0, 1.0), &(squeeze * turn.matrix()));
        let prim = resolve_prim(&raw);
        assert!(
            (f64::from(prim.min_scale) - 0.25).abs() <= 1.0e-6,
            "min_scale={} expected 0.25",
            prim.min_scale
        );
        assert!(
            (f64::from(prim.dist_fidelity) - 0.25).abs() <= 1.0e-6,
            "fidelity={} expected 0.25",
            prim.dist_fidelity
        );
        // Along world Y the sphere's surface is at 0.25; a point 0.1 past
        // it is 0.4 past the unit sphere locally. Scaled, that must not read
        // more than its 0.1.
        let inv = Matrix4::from_column_slice(&raw.world_matrix)
            .try_inverse()
            .unwrap();
        let local = inv.transform_point(&nalgebra::Point3::new(0.0, 0.35, 0.0));
        let field = f64::from(prim.min_scale) * (local.coords.norm() - 1.0);
        assert!(
            field <= 0.1 + 1.0e-6,
            "field {field} over-reads the distance 0.1"
        );
    }

    /// A matrix of moves, turns and scales — mirrored, non-uniform, f32
    /// rounded like Blender's — keeps the shortest column bit for bit.
    #[test]
    fn unsheared_min_scale_is_the_shortest_column_bit_for_bit() {
        let turns = [(0.0_f64, 0.0_f64), (0.3, 1.1), (2.0, -0.7), (1.3, 0.25)];
        let scales = [
            [1.0, 1.0, 1.0],
            [8.0, 2.0, 1.0],
            [-0.5, 3.0, 0.02],
            [1e-3, 1e3, 7.0],
        ];
        for (yaw, pitch) in turns {
            for scale in scales {
                let rot = nalgebra::Rotation3::from_euler_angles(pitch, 0.4, yaw);
                let linear = (rot.matrix() * Matrix3::from_diagonal(&scale.into()))
                    .map(|v| f64::from(v as f32));
                let raw = with_linear(translated_sphere(0.0, 1.0), &linear);
                let world = Matrix4::from_column_slice(&raw.world_matrix);
                let (sx, sy, sz) = matrix_scale(&world);
                let shortest = sx.min(sy).min(sz) as f32;
                let prim = resolve_prim(&raw);
                assert_eq!(
                    prim.min_scale.to_bits(),
                    shortest.to_bits(),
                    "turn ({yaw}, {pitch}) scale {scale:?}: {} vs {shortest}",
                    prim.min_scale
                );
            }
        }
    }

    #[test]
    fn singular_transform_has_zero_distance_fidelity() {
        let mut raw = translated_sphere(0.0, 1.0);
        raw.world_matrix[0] = 0.0;
        assert_eq!(resolve_prim(&raw).dist_fidelity, 0.0);
    }

    /// The LOCAL shadow's resolver is `resolve_prim` with the distance lanes
    /// overwritten afterwards — field for field, bit for bit (`{:?}` spells
    /// `-0.0` and NaN), across sheared, plane-framed, Lipschitz-curve,
    /// singular, NaN and overflowing transforms.
    #[test]
    fn given_distance_lanes_change_nothing_else() {
        let mut cases = Vec::new();
        cases.push(translated_sphere(3.0, 0.5));
        let mut sheared = translated_sphere(-2.0, 1.0);
        sheared.world_matrix[4] = 0.7;
        sheared.world_matrix[9] = -1.3;
        sheared.world_matrix[0] = -2.5;
        sheared.bbox_center = [0.25, -0.5, 1.0];
        cases.push(sheared.clone());
        let mut planed = sheared.clone();
        planed.prim_type = eas3l_schema::primitives::PRIM_CURVE_REVOLVE;
        planed.curve_plane_matrix = Some([
            0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 0.5, 1.0,
        ]);
        cases.push(planed);
        let mut tube = translated_sphere(1.0, 2.0);
        tube.prim_type = eas3l_schema::primitives::PRIM_CURVE_TUBE;
        cases.push(tube);
        let mut singular = translated_sphere(0.0, 1.0);
        singular.world_matrix[0] = 0.0;
        cases.push(singular);
        let mut nan_world = translated_sphere(0.0, 1.0);
        nan_world.world_matrix[5] = f64::NAN;
        cases.push(nan_world);
        let mut tiny = translated_sphere(0.0, 1.0);
        tiny.world_matrix[0] = 1.0e-39;
        cases.push(tiny);

        for raw in &cases {
            for (min_scale, dist_fidelity) in [(1.0, 1.0), (0.25, 0.0), (-0.0, f32::NAN)] {
                let mut expected = resolve_prim(raw);
                expected.min_scale = min_scale;
                expected.dist_fidelity = dist_fidelity;
                let got = resolve_prim_with_distance(raw, min_scale, dist_fidelity);
                assert_eq!(format!("{got:?}"), format!("{expected:?}"));
            }
        }
    }
}
