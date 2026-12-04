// Common mesher types and re-exports.

use rustc_hash::FxHashSet;

use crate::field::MeshField;
use eas3l_sdf::evaluator::TapeError;

/// Output from any mesh generation algorithm.
#[derive(Default)]
pub struct MeshOutput {
    /// Vertex positions (world space), flat xyz interleaved as f32.
    /// Stored as f32 to avoid a separate conversion pass for Blender.
    pub vertices: Vec<f32>,
    /// Flat vertex indices for all faces (concatenated).
    pub face_indices: Vec<i32>,
    /// Number of vertices per face (3 = triangle, 4 = quad, etc.).
    pub face_sizes: Vec<i32>,
    /// Cumulative start index of each face's loops in face_indices.
    pub loop_starts: Vec<i32>,
}

pub use eas3l_sdf::progress::{NoProgress, ProgressCallback};

/// Filter duplicate and degenerate faces from DC output, then compact
/// unused vertices.  Called by both uniform and adaptive DC after face
/// generation but before the f32 vertex conversion.
///
/// - Removes faces with < 3 unique vertex indices
/// - Removes faces with near-zero area (< `min_face_area`)
/// - Removes sliver faces (max_edge_len² / area > `max_face_aspect`)
/// - Removes duplicate faces (same sorted vertex set)
/// - Removes unreferenced vertices and remaps indices
pub fn finalize_mesh(
    vertices: Vec<[f64; 3]>,
    face_indices: Vec<i32>,
    face_sizes: Vec<i32>,
    loop_starts: Vec<i32>,
    min_face_area: f64,
    max_face_aspect: f64,
) -> (Vec<[f64; 3]>, Vec<i32>, Vec<i32>, Vec<i32>) {
    if vertices.is_empty() || face_sizes.is_empty() {
        return (vertices, face_indices, face_sizes, loop_starts);
    }

    let mut new_fi: Vec<i32> = Vec::with_capacity(face_indices.len());
    let mut new_fs: Vec<i32> = Vec::with_capacity(face_sizes.len());
    let mut new_ls: Vec<i32> = Vec::with_capacity(loop_starts.len());
    let mut loop_start: i32 = 0;
    // Membership only (`insert`'s bool) — never iterated, so the hasher
    // cannot reach the output; Fx instead of SipHash (std's default was
    // randomly seeded per process anyway).
    let mut seen: FxHashSet<[i32; 4]> =
        FxHashSet::with_capacity_and_hasher(face_sizes.len(), Default::default());

    for fi in 0..face_sizes.len() {
        let start = loop_starts[fi] as usize;
        let size = face_sizes[fi] as usize;

        // Deduplicate vertex indices within face
        let mut unique = [i32::MAX; 4];
        let mut count = 0usize;
        for j in 0..size.min(4) {
            let vi = face_indices[start + j];
            if !unique[..count].contains(&vi) {
                unique[count] = vi;
                count += 1;
            }
        }
        if count < 3 {
            continue;
        }

        // Face deduplication: canonical rotation (rotate so smallest
        // vertex is first, preserving winding order).  Using a sorted
        // key would collapse faces with different winding into
        // duplicates, creating holes.
        let mut key = [i32::MAX; 4];
        key[..count].copy_from_slice(&unique[..count]);
        // Rotate to canonical form (smallest element first)
        if count >= 3 {
            let min_pos = key[..count]
                .iter()
                .enumerate()
                .min_by_key(|&(_, &v)| v)
                .map(|(i, _)| i)
                .unwrap_or(0);
            if min_pos > 0 {
                let mut rotated = [i32::MAX; 4];
                for i in 0..count {
                    rotated[i] = key[(i + min_pos) % count];
                }
                key = rotated;
            }
        }
        if !seen.insert(key) {
            continue;
        }

        // Compute face area (handles both tris and quads)
        let area = face_area(&vertices, &unique[..count]);
        if area < min_face_area {
            continue;
        }

        // Sliver check: longest edge² / area — catches super-long thin faces
        let max_e_sq = max_edge_len_sq(&vertices, &unique[..count]);
        if max_e_sq / area > max_face_aspect {
            continue;
        }

        // Emit cleaned face
        new_fi.extend_from_slice(&unique[..count]);
        new_ls.push(loop_start);
        new_fs.push(count as i32);
        loop_start += count as i32;
    }

    // Compact unused vertices
    let n = vertices.len();
    let mut used = vec![false; n];
    for &vi in &new_fi {
        used[vi as usize] = true;
    }
    let mut remap = vec![0i32; n];
    let mut compact: Vec<[f64; 3]> = Vec::new();
    let mut next = 0i32;
    for i in 0..n {
        if used[i] {
            remap[i] = next;
            compact.push(vertices[i]);
            next += 1;
        }
    }
    for vi in new_fi.iter_mut() {
        *vi = remap[*vi as usize];
    }

    (compact, new_fi, new_fs, new_ls)
}

/// Compute face area for a triangle or quad.
fn face_area(verts: &[[f64; 3]], indices: &[i32]) -> f64 {
    if indices.len() < 3 {
        return 0.0;
    }
    let a = verts[indices[0] as usize];
    let b = verts[indices[1] as usize];
    let c = verts[indices[2] as usize];
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cx = ab[1] * ac[2] - ab[2] * ac[1];
    let cy = ab[2] * ac[0] - ab[0] * ac[2];
    let cz = ab[0] * ac[1] - ab[1] * ac[0];
    let mut area = 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
    if indices.len() >= 4 {
        let d = verts[indices[3] as usize];
        let ad = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        let cx2 = ac[1] * ad[2] - ac[2] * ad[1];
        let cy2 = ac[2] * ad[0] - ac[0] * ad[2];
        let cz2 = ac[0] * ad[1] - ac[1] * ad[0];
        area += 0.5 * (cx2 * cx2 + cy2 * cy2 + cz2 * cz2).sqrt();
    }
    area
}

/// Longest edge length squared for a face (edges only, not diagonals).
fn max_edge_len_sq(verts: &[[f64; 3]], indices: &[i32]) -> f64 {
    let n = indices.len();
    let mut max_sq = 0.0f64;
    for e in 0..n {
        let va = verts[indices[e] as usize];
        let vb = verts[indices[(e + 1) % n] as usize];
        let dx = vb[0] - va[0];
        let dy = vb[1] - va[1];
        let dz = vb[2] - va[2];
        let sq = dx * dx + dy * dy + dz * dz;
        if sq > max_sq {
            max_sq = sq;
        }
    }
    max_sq
}

// Re-export all meshers for convenient access as `eas3l_meshing::mesher::*`.
/// Trilinear interpolation at parametric (u,v,w) in [0,1]^3.
///
/// Corner values `vals[i]` correspond to the meshers' `CORNER_OFFSETS[i]`.
#[inline]
pub(crate) fn trilinear_value(vals: &[f64; 8], u: f64, v: f64, w: f64) -> f64 {
    let ou = 1.0 - u;
    let ov = 1.0 - v;
    let ow = 1.0 - w;
    ou * ov * ow * vals[0]
        + u * ov * ow * vals[1]
        + ou * v * ow * vals[2]
        + u * v * ow * vals[3]
        + ou * ov * w * vals[4]
        + u * ov * w * vals[5]
        + ou * v * w * vals[6]
        + u * v * w * vals[7]
}

/// Points per `evaluate_exact` call while sampling a uniform lattice — also
/// the cancellation granularity of the sampling loop.
pub(crate) const SAMPLE_BATCH: usize = 100_000;

/// Sample the SDF at every vertex of the `(res+1)^3` grid over
/// `bmin..bmax` (x-major, z-fastest), in 100k-point batches with cancel
/// checks. Coordinates are generated per batch into one reusable buffer, so
/// only the 8 B/sample value grid is resident. Progress is reported as
/// `progress_span * fraction` under "Sampling SDF grid..." (DC owns 0–30 % of
/// its bar).
/// Returns `None` when cancelled.
///
/// Uses `evaluate_exact` (no envelope cull): the per-prim envelope
/// cull substitutes `SDF_CULL_VALUE` (1e10) for points outside a
/// primitive's static envelope.  For pure union / smooth-union that's
/// invisible (the sentinel always loses min), but for SUBTRACT
/// (`max(a, -b)`) it creates a sharp SDF discontinuity at the subtract
/// target's envelope boundary: voxels just inside the envelope carry the
/// real (small) target SDF, voxels just outside carry 1e10.  MC and DC
/// interpolate linearly between adjacent voxels to find the zero
/// crossing, and the cull-induced asymmetry snaps the surface to the cull
/// boundary — spurious geometry that follows the target's bbox instead of
/// its actual surface.  `evaluate_exact` runs the tape with
/// `use_envelope_cull = false`, which is exactly what mesh extraction
/// needs.  Exact zeros are nudged to ±1e-10 so sign tests stay defined.
pub(crate) fn sample_sdf_grid(
    evaluator: &dyn MeshField,
    bmin: [f64; 3],
    bmax: [f64; 3],
    res: usize,
    progress: &dyn ProgressCallback,
    progress_span: f64,
) -> Option<Vec<f64>> {
    try_sample_sdf_grid::<false>(evaluator, bmin, bmax, res, progress, progress_span)
        .expect("ordinary meshing queries are infallible")
}

pub(crate) fn try_sample_sdf_grid<const CHECKED: bool>(
    evaluator: &dyn MeshField,
    bmin: [f64; 3],
    bmax: [f64; 3],
    res: usize,
    progress: &dyn ProgressCallback,
    progress_span: f64,
) -> Result<Option<Vec<f64>>, TapeError> {
    let n = res + 1;
    let mut values = vec![0.0f64; n * n * n];
    let completed = try_stream_sdf_lattice::<CHECKED>(
        evaluator,
        bmin,
        bmax,
        res,
        SAMPLE_BATCH,
        progress,
        progress_span,
        |offset, batch| {
            values[offset..offset + batch.len()].copy_from_slice(batch);
            true
        },
    )?;
    Ok(completed.then_some(values))
}

/// The one lattice sampler behind [`sample_sdf_grid`] (whole grid resident)
/// and Marching Cubes (two planes resident): visits the `(res+1)^3` lattice
/// in flat order, `batch_size` points per `evaluate_exact` call, and hands
/// each batch's nudged values to `sink(offset, values)` — flat indices
/// `offset..offset + values.len()`, consecutive, in order. Before every
/// batch it checks for cancellation; after `sink` it reports
/// `progress_span * fraction` under "Sampling SDF grid...". Returns `false`
/// if cancelled, or if `sink` returns `false` (its own cancel).
pub(crate) fn query_exact<const CHECKED: bool>(
    evaluator: &dyn MeshField,
    points: &[[f64; 3]],
) -> Result<Vec<f64>, TapeError> {
    if CHECKED {
        evaluator.try_evaluate_exact(points)
    } else {
        Ok(evaluator.evaluate_exact(points))
    }
}

pub(crate) fn try_stream_sdf_lattice<const CHECKED: bool>(
    evaluator: &dyn MeshField,
    bmin: [f64; 3],
    bmax: [f64; 3],
    res: usize,
    batch_size: usize,
    progress: &dyn ProgressCallback,
    progress_span: f64,
    mut sink: impl FnMut(usize, &[f64]) -> bool,
) -> Result<bool, TapeError> {
    let n = res + 1;
    let total = n * n * n;

    // Coordinates are generated INTO one reusable batch instead of being
    // materialised for the whole lattice first. The old prebuild cost
    // 24 B/sample on top of the 8 B/sample value grid — ~388 MiB at 257³ and
    // ~24 GiB at MC's res-1024 cap — purely to hold points that are used
    // once, in order, and thrown away.
    //
    // Two things here are load-bearing and must not be "simplified":
    //   * the per-axis expression stays `bmin + (bmax - bmin) * (i / res)`,
    //     division FIRST. `bmin + i * step` is a different f64 and moves
    //     interpolated vertices in the last ulp.
    //   * the index decomposition reproduces x-major / z-fastest, which is
    //     the order both consumers index by (`i*n*n + j*n + k`,
    //     marching_cubes.rs). `adaptive.rs` decomposes the OTHER way round
    //     for its own lattice — copying that here silently transposes the
    //     grid.
    //
    // x and y are hoisted exactly as the old triple loop hoisted them (once
    // per i-plane and once per j-row) rather than recomputed per sample. That
    // is not a micro-optimization: doing all three divisions per point costs
    // ~12 % of the mesher's wall time at a 193³ lattice, which would have
    // spent the memory win on arithmetic. Each coordinate is still the same
    // expression of the same index, so the samples stay bit-identical.
    //
    // Every value depends only on its own point (`evaluate_exact` runs each
    // point through the VM independently), so how the lattice is cut into
    // batches cannot move a sample.
    let axis_coord =
        |a: usize, index: usize| bmin[a] + (bmax[a] - bmin[a]) * (index as f64 / res as f64);
    let mut batch: Vec<[f64; 3]> = Vec::with_capacity(batch_size.min(total));
    let mut offset = 0;
    while offset < total {
        if progress.is_cancelled() {
            return Ok(false);
        }
        let end = (offset + batch_size).min(total);
        batch.clear();
        let (mut i, mut j, mut k) = (offset / (n * n), (offset / n) % n, offset % n);
        let mut x = axis_coord(0, i);
        let mut y = axis_coord(1, j);
        for _ in offset..end {
            batch.push([x, y, axis_coord(2, k)]);
            k += 1;
            if k == n {
                k = 0;
                j += 1;
                if j == n {
                    j = 0;
                    i += 1;
                    x = axis_coord(0, i);
                }
                y = axis_coord(1, j);
            }
        }
        let mut batch_vals = query_exact::<CHECKED>(evaluator, &batch)?;
        for v in batch_vals.iter_mut() {
            if v.abs() < 1e-10 {
                *v = 1e-10_f64.copysign(if *v < 0.0 { -1.0 } else { 1.0 });
            }
        }
        if !sink(offset, &batch_vals) {
            return Ok(false);
        }
        let pct = progress_span * (end as f64 / total as f64);
        progress.report(pct, "Sampling SDF grid...");
        offset = end;
    }
    Ok(true)
}

pub use crate::adaptive::AdaptiveDualContouringMesher;
pub use crate::dual_contouring::DualContouringMesher;
pub use crate::marching_cubes::{marching_cubes_from_grid, MarchingCubesMesher};
pub use crate::marching_cubes_chunk::{marching_cubes_chunk, ChunkLayout, ChunkMeshOutput};

#[cfg(test)]
mod tests {
    use super::*;
    use eas3l_sdf::evaluator::{Instruction, Primitive, SDFEvaluator, OP_EVAL_PRIM};
    use eas3l_sdf::primitives::{PRIM_BOX, PRIM_SPHERE};

    /// One primitive's field: the smallest tape.
    fn one_prim(prim: Primitive) -> SDFEvaluator {
        SDFEvaluator::new_with_instructions(
            vec![prim],
            vec![Instruction {
                op: OP_EVAL_PRIM,
                ..Default::default()
            }],
            vec![],
        )
    }

    fn identity_prim(prim_type: u32, half_ext: [f64; 3]) -> Primitive {
        Primitive {
            profile_payload: None,
            inv_matrix: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            prim_type,
            rounding: 0.0,
            profile: 0.0,
            chamfer_smooth: 0.0,
            shape_param: 0.0,
            half_extents: half_ext,
            bbox_min: [-half_ext[0], -half_ext[1], -half_ext[2]],
            bbox_max: half_ext,
            min_scale: 1.0,
            curve_faces: None,
            precomp_r: 0.0,
            cone_n_x: 0.0,
            cone_n_y: 0.0,
            is_cyclic: false,
            bevel: 0.0,
            bevel_profile: 0.0,
            bevel_chamfer_smooth: 0.0,
            taper: 0.0,
            grid: None,
        }
    }

    /// FNV-1a over the raw f64 bits of every sample, in order.
    ///
    /// The integration-level mesh fingerprints round through f32 vertices and
    /// can hide a last-ulp coordinate change (say a `bmin + i * step` that
    /// "simplifies" the division-first formula). This one cannot: it hashes
    /// exactly what the evaluator was asked about, in exactly the order the
    /// consumers index by.
    fn grid_bits_fingerprint(values: &[f64]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut eat = |bytes: &[u8]| {
            for b in bytes {
                h ^= *b as u64;
                h = h.wrapping_mul(0x1000_0000_01b3);
            }
        };
        eat(&(values.len() as u64).to_le_bytes());
        for v in values {
            eat(&v.to_bits().to_le_bytes());
        }
        h
    }

    fn sample(prim_type: u32, half: [f64; 3], res: usize) -> Vec<f64> {
        let eval = one_prim(identity_prim(prim_type, half));
        sample_sdf_grid(
            &eval,
            [-1.3, -0.9, -1.1],
            [1.1, 1.2, 0.7],
            res,
            &NoProgress,
            0.4,
        )
        .expect("NoProgress never cancels")
    }

    // Recorded from this function's own output. Res 47 (48³ = 110,592) puts
    // the 100k batch seam mid-row; res 64 (65³) needs three batches.
    const BIT_CASES: &[(&str, u32, usize, u64)] = &[
        ("sphere", PRIM_SPHERE, 8, 0x1850_5a9f_0751_ac97),
        ("box", PRIM_BOX, 13, 0xfdc1_f10c_c97b_5f5f),
        ("sphere", PRIM_SPHERE, 47, 0x35b3_b063_c091_755b),
        ("box", PRIM_BOX, 64, 0x8814_40d9_8bbd_15ff),
    ];

    #[test]
    fn sampled_grid_bits_are_stable() {
        let mut mismatches = Vec::new();
        for (name, prim_type, res, expected) in BIT_CASES {
            let half = if *prim_type == PRIM_SPHERE {
                [1.0, 1.0, 1.0]
            } else {
                [0.8, 0.5, 0.6]
            };
            let got = grid_bits_fingerprint(&sample(*prim_type, half, *res));
            if got != *expected {
                mismatches.push(format!(
                    "    (\"{name}\", PRIM_{}, {res}, 0x{got:016x}),   // was 0x{expected:016x}",
                    if *prim_type == PRIM_SPHERE {
                        "SPHERE"
                    } else {
                        "BOX"
                    }
                ));
            }
        }
        assert!(
            mismatches.is_empty(),
            "sampled grid values moved:\n{}",
            mismatches.join("\n")
        );
    }

    #[test]
    fn sample_order_is_x_major_z_fastest() {
        // The consumers index this grid as `i*n*n + j*n + k`
        // (marching_cubes.rs) — so z must vary fastest. Pinned directly on
        // the coordinates rather than on a mesh, because a transposed
        // decomposition is the exact failure a streaming rewrite risks.
        let res = 4usize;
        let n = res + 1;
        let bmin = [-1.3, -0.9, -1.1];
        let bmax = [1.1, 1.2, 0.7];
        // A plane through x only: the value must depend on i alone.
        let eval = one_prim(identity_prim(PRIM_BOX, [0.05, 100.0, 100.0]));
        let values = sample_sdf_grid(&eval, bmin, bmax, res, &NoProgress, 0.4).unwrap();
        assert_eq!(values.len(), n * n * n);
        for i in 0..n {
            let expected = values[i * n * n];
            for j in 0..n {
                for k in 0..n {
                    assert!(
                        (values[i * n * n + j * n + k] - expected).abs() < 1e-12,
                        "value at (i={i}, j={j}, k={k}) differs from the row \
                         start — the grid is not x-major/z-fastest"
                    );
                }
            }
        }
    }

    #[test]
    fn exact_zeros_are_nudged_off_the_sign_boundary() {
        // A plane exactly on a lattice coordinate: MC/DC sign tests must
        // never see a literal 0.0.
        let eval = one_prim(identity_prim(PRIM_BOX, [1.0, 100.0, 100.0]));
        // x runs -2..2 over res=4, so i=1 lands exactly on the -1.0 face.
        let values = sample_sdf_grid(
            &eval,
            [-2.0, -2.0, -2.0],
            [2.0, 2.0, 2.0],
            4,
            &NoProgress,
            0.4,
        )
        .unwrap();
        assert!(values.iter().all(|v| *v != 0.0), "an exact zero survived");
        let n = 5usize;
        assert_eq!(values[n * n], 1e-10, "the face sample must nudge to +1e-10");
    }
}
