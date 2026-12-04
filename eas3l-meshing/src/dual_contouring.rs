// Uniform Dual Contouring mesh generator from SDF.
// Ported from Python (convert/dual_contouring/mesher.py, deleted in e52b0ee)
//
// Optimization: normals are estimated from grid values via central differences,
// eliminating the expensive evaluator.gradient() call (which needed 6 SDF evals
// per crossing point).  QEF solving is parallelized with rayon.

use crate::field::MeshField;
use crate::mesher::{
    finalize_mesh, sample_sdf_grid, trilinear_value, try_sample_sdf_grid, MeshOutput,
    ProgressCallback,
};
use crate::qef::QEFSolver;
use eas3l_sdf::evaluator::{SDFEvaluator, TapeError};
use rayon::prelude::*;
use smallvec::SmallVec;
use std::sync::Arc;

// par_chunks_mut used by compute_grid_gradients

/// Record of an edge crossing for face building (Step 27: avoids re-scanning grid).
struct EdgeCrossing {
    i: usize,
    j: usize,
    k: usize,
    axis: u8,
    v0_inside: bool,
}

/// Uniform-grid Dual Contouring mesher.
pub struct DualContouringMesher {
    evaluator: Arc<dyn MeshField>,
    resolution: usize,
}

impl DualContouringMesher {
    pub fn new(evaluator: Arc<SDFEvaluator>, resolution: usize) -> Self {
        Self::for_field(evaluator, resolution)
    }

    /// Mesh any field: several chains as one solid ([`crate::field::FieldUnion`]).
    pub fn for_field(evaluator: Arc<dyn MeshField>, resolution: usize) -> Self {
        Self {
            evaluator,
            resolution,
        }
    }

    pub fn resolution(&self) -> usize {
        self.resolution
    }

    /// Generate mesh from SDF using Dual Contouring.
    pub fn generate(
        &self,
        bbox_min: [f64; 3],
        bbox_max: [f64; 3],
        progress: &dyn ProgressCallback,
    ) -> MeshOutput {
        self.try_generate(bbox_min, bbox_max, progress)
            .expect("field query failed during meshing; use try_generate to handle the error")
    }

    /// Discard incomplete output and return the original checked-query error.
    pub fn try_generate(
        &self,
        bbox_min: [f64; 3],
        bbox_max: [f64; 3],
        progress: &dyn ProgressCallback,
    ) -> Result<MeshOutput, TapeError> {
        if self.evaluator.has_checked_tape_ops() {
            if self.evaluator.is_known_empty() {
                if !progress.is_cancelled() {
                    progress.report(1.0, "No surface");
                }
                return Ok(MeshOutput::default());
            }
            self.generate_impl::<true>(bbox_min, bbox_max, progress)
        } else {
            self.generate_impl::<false>(bbox_min, bbox_max, progress)
        }
    }

    fn generate_impl<const CHECKED: bool>(
        &self,
        bbox_min: [f64; 3],
        bbox_max: [f64; 3],
        progress: &dyn ProgressCallback,
    ) -> Result<MeshOutput, TapeError> {
        let empty = MeshOutput {
            vertices: Vec::new(),
            face_indices: Vec::new(),
            face_sizes: Vec::new(),
            loop_starts: Vec::new(),
        };

        // Auto-expand: add 1-cell margin on each side so boundary edges
        // always have room for sign-change detection.
        let raw_size = [
            bbox_max[0] - bbox_min[0],
            bbox_max[1] - bbox_min[1],
            bbox_max[2] - bbox_min[2],
        ];
        let res = self.resolution;
        let margin = [
            raw_size[0] / res as f64,
            raw_size[1] / res as f64,
            raw_size[2] / res as f64,
        ];
        let bmin = [
            bbox_min[0] - margin[0],
            bbox_min[1] - margin[1],
            bbox_min[2] - margin[2],
        ];
        let bmax = [
            bbox_max[0] + margin[0],
            bbox_max[1] + margin[1],
            bbox_max[2] + margin[2],
        ];

        // Guard: degenerate bounding box produces zero cell_size → NaN/Inf
        let domain = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
        if domain[0] <= 0.0 || domain[1] <= 0.0 || domain[2] <= 0.0 || res == 0 {
            return Ok(empty);
        }

        progress.report(0.0, "Sampling SDF grid...");

        // Step 1: Sample SDF at (res+1)^3 grid vertices
        let sampled = if CHECKED {
            try_sample_sdf_grid::<true>(self.evaluator.as_ref(), bmin, bmax, res, progress, 0.3)?
        } else {
            sample_sdf_grid(self.evaluator.as_ref(), bmin, bmax, res, progress, 0.3)
        };
        let grid_values = match sampled {
            Some(v) => v,
            None => return Ok(empty),
        };
        if progress.is_cancelled() {
            return Ok(empty);
        }

        let cell_size = [
            (bmax[0] - bmin[0]) / res as f64,
            (bmax[1] - bmin[1]) / res as f64,
            (bmax[2] - bmin[2]) / res as f64,
        ];

        progress.report(0.3, "Computing grid gradients...");

        // Step 2: Compute gradients at grid vertices from grid values (zero SDF calls)
        let grid_gradients = Self::compute_grid_gradients(&grid_values, res, cell_size);

        progress.report(0.35, "Finding edge crossings...");

        // Step 3: Find edges with sign changes, interpolate normals from grid gradients
        let (cell_crossings, all_positions, all_normals, edge_crossings) =
            Self::find_edge_crossings(&grid_values, &grid_gradients, bmin, cell_size, res);

        if all_positions.is_empty() {
            return Ok(empty);
        }
        if progress.is_cancelled() {
            return Ok(empty);
        }

        progress.report(0.5, "Computing vertex positions...");

        // Step 4: Compute optimal vertex per cell via QEF (parallel with rayon)
        let (mut vertices, cell_to_vertex) = Self::compute_cell_vertices(
            &cell_crossings,
            &all_positions,
            &all_normals,
            bmin,
            cell_size,
            res,
        );

        if vertices.is_empty() {
            return Ok(empty);
        }
        if progress.is_cancelled() {
            return Ok(empty);
        }

        progress.report(0.7, "Projecting vertices to surface...");

        // Step 5: Snap QEF vertices to the trilinear SDF=0 isosurface.
        // Uses only cached grid values (no evaluator calls).
        Self::project_vertices_to_surface(
            &mut vertices,
            &grid_values,
            bmin,
            cell_size,
            res,
            &cell_to_vertex,
        );

        progress.report(0.8, "Building faces...");

        // Step 6: Build faces from stored edge crossings (no grid re-scan)
        let (face_indices, face_sizes, loop_starts) =
            Self::build_faces(&edge_crossings, &cell_to_vertex, res);

        progress.report(0.9, "Cleaning up mesh...");

        // Step 7: Remove degenerate/duplicate faces, compact unused vertices
        let min_cell = cell_size[0].min(cell_size[1]).min(cell_size[2]);
        let (vertices, face_indices, face_sizes, loop_starts) = finalize_mesh(
            vertices,
            face_indices,
            face_sizes,
            loop_starts,
            min_cell * min_cell * 1e-4,
            500.0,
        );

        progress.report(1.0, "Done");

        // Flatten vertices to interleaved f32 for Blender (Step 30)
        let flat_verts: Vec<f32> = vertices
            .iter()
            .flat_map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
            .collect();
        Ok(MeshOutput {
            vertices: flat_verts,
            face_indices,
            face_sizes,
            loop_starts,
        })
    }

    // -- internal methods ---------------------------------------------------

    /// Compute gradient at every grid vertex from grid values using central
    /// differences.  Uses forward/backward differences at boundaries.
    ///
    /// This replaces the expensive `evaluator.gradient()` call that required
    /// 6 SDF evaluations per crossing point.
    fn compute_grid_gradients(grid: &[f64], res: usize, cell_size: [f64; 3]) -> Vec<[f64; 3]> {
        let n = res + 1;
        let total = n * n * n;
        let mut gradients = vec![[0.0; 3]; total];

        // Guard against zero cell_size (degenerate bbox handled earlier,
        // but clamp here defensively to avoid Inf/NaN)
        let safe = |v: f64| v.max(1e-20);
        let inv_2dx = 1.0 / (2.0 * safe(cell_size[0]));
        let inv_2dy = 1.0 / (2.0 * safe(cell_size[1]));
        let inv_2dz = 1.0 / (2.0 * safe(cell_size[2]));
        let inv_dx = 1.0 / safe(cell_size[0]);
        let inv_dy = 1.0 / safe(cell_size[1]);
        let inv_dz = 1.0 / safe(cell_size[2]);

        // Parallelize by XY-plane (one plane per rayon task)
        let nn = n * n;
        gradients
            .par_chunks_mut(nn)
            .enumerate()
            .for_each(|(i, plane)| {
                for j in 0..n {
                    for k in 0..n {
                        let gi = j * n + k;
                        let grid_idx =
                            |ii: usize, jj: usize, kk: usize| -> usize { ii * nn + jj * n + kk };

                        // X gradient
                        plane[gi][0] = if i == 0 {
                            (grid[grid_idx(1, j, k)] - grid[grid_idx(0, j, k)]) * inv_dx
                        } else if i == res {
                            (grid[grid_idx(res, j, k)] - grid[grid_idx(res - 1, j, k)]) * inv_dx
                        } else {
                            (grid[grid_idx(i + 1, j, k)] - grid[grid_idx(i - 1, j, k)]) * inv_2dx
                        };

                        // Y gradient
                        plane[gi][1] = if j == 0 {
                            (grid[grid_idx(i, 1, k)] - grid[grid_idx(i, 0, k)]) * inv_dy
                        } else if j == res {
                            (grid[grid_idx(i, res, k)] - grid[grid_idx(i, res - 1, k)]) * inv_dy
                        } else {
                            (grid[grid_idx(i, j + 1, k)] - grid[grid_idx(i, j - 1, k)]) * inv_2dy
                        };

                        // Z gradient
                        plane[gi][2] = if k == 0 {
                            (grid[grid_idx(i, j, 1)] - grid[grid_idx(i, j, 0)]) * inv_dz
                        } else if k == res {
                            (grid[grid_idx(i, j, res)] - grid[grid_idx(i, j, res - 1)]) * inv_dz
                        } else {
                            (grid[grid_idx(i, j, k + 1)] - grid[grid_idx(i, j, k - 1)]) * inv_2dz
                        };
                    }
                }
            });

        gradients
    }

    /// Find edge crossings, interpolate normals, and record crossing metadata.
    ///
    /// Returns:
    /// - `cell_crossings`: flat `res³` array mapping each cell to its crossing indices
    /// - `all_positions`, `all_normals`: crossing point data for QEF
    /// - `edge_crossings`: compact records for `build_faces` (avoids re-scanning grid)
    ///
    /// Each axis is parallelized over its outer loop using rayon, with thread-local
    /// accumulation and a merge step that adjusts global crossing indices.
    fn find_edge_crossings(
        grid: &[f64],
        grid_gradients: &[[f64; 3]],
        bmin: [f64; 3],
        cell_size: [f64; 3],
        res: usize,
    ) -> (
        Vec<SmallVec<[usize; 6]>>,
        Vec<[f64; 3]>,
        Vec<[f64; 3]>,
        Vec<EdgeCrossing>,
    ) {
        let n = res + 1;
        let nn = n * n;
        let res_sq = res * res;
        let res_cubed = res * res_sq;

        let mut cell_crossings: Vec<SmallVec<[usize; 6]>> = Vec::with_capacity(res_cubed);
        cell_crossings.resize_with(res_cubed, SmallVec::new);
        let mut all_positions: Vec<[f64; 3]> = Vec::new();
        let mut all_normals: Vec<[f64; 3]> = Vec::new();
        let mut edge_crossings: Vec<EdgeCrossing> = Vec::new();

        #[inline]
        fn interp_normal(grads: &[[f64; 3]], g0: usize, g1: usize, t: f64) -> [f64; 3] {
            let omt = 1.0 - t;
            [
                omt * grads[g0][0] + t * grads[g1][0],
                omt * grads[g0][1] + t * grads[g1][1],
                omt * grads[g0][2] + t * grads[g1][2],
            ]
        }

        /// Per-slice result from parallel edge scan (local indices starting at 0).
        struct SliceResult {
            positions: Vec<[f64; 3]>,
            normals: Vec<[f64; 3]>,
            crossings: Vec<EdgeCrossing>,
            /// (cell_flat_idx, local_crossing_idx) pairs for cell_crossings fixup.
            cell_refs: Vec<(usize, usize)>,
        }

        // ---- X edges (parallel over i) ----
        let x_slices: Vec<SliceResult> = (0..res)
            .into_par_iter()
            .map(|i| {
                let mut sr = SliceResult {
                    positions: Vec::new(),
                    normals: Vec::new(),
                    crossings: Vec::new(),
                    cell_refs: Vec::new(),
                };
                for j in 0..n {
                    for k in 0..n {
                        let g0 = i * nn + j * n + k;
                        let g1 = (i + 1) * nn + j * n + k;
                        let v0 = grid[g0];
                        let v1 = grid[g1];
                        if (v0 < 0.0) != (v1 < 0.0) {
                            let denom = v0 - v1;
                            let t = if denom.abs() > 1e-10 { v0 / denom } else { 0.5 };
                            let local_ci = sr.positions.len();
                            sr.positions.push([
                                bmin[0] + (i as f64 + t) * cell_size[0],
                                bmin[1] + j as f64 * cell_size[1],
                                bmin[2] + k as f64 * cell_size[2],
                            ]);
                            sr.normals.push(interp_normal(grid_gradients, g0, g1, t));
                            sr.crossings.push(EdgeCrossing {
                                i,
                                j,
                                k,
                                axis: 0,
                                v0_inside: v0 < 0.0,
                            });
                            for dj in [-1i64, 0] {
                                for dk in [-1i64, 0] {
                                    let cj = j as i64 + dj;
                                    let ck = k as i64 + dk;
                                    if cj >= 0
                                        && (cj as usize) < res
                                        && ck >= 0
                                        && (ck as usize) < res
                                        && i < res
                                    {
                                        let flat = i * res_sq + cj as usize * res + ck as usize;
                                        sr.cell_refs.push((flat, local_ci));
                                    }
                                }
                            }
                        }
                    }
                }
                sr
            })
            .collect();

        // Merge X slices
        for sr in x_slices {
            let offset = all_positions.len();
            all_positions.extend(sr.positions);
            all_normals.extend(sr.normals);
            edge_crossings.extend(sr.crossings);
            for (flat, local) in sr.cell_refs {
                cell_crossings[flat].push(offset + local);
            }
        }

        // ---- Y edges (parallel over i) ----
        let y_slices: Vec<SliceResult> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut sr = SliceResult {
                    positions: Vec::new(),
                    normals: Vec::new(),
                    crossings: Vec::new(),
                    cell_refs: Vec::new(),
                };
                for j in 0..res {
                    for k in 0..n {
                        let g0 = i * nn + j * n + k;
                        let g1 = i * nn + (j + 1) * n + k;
                        let v0 = grid[g0];
                        let v1 = grid[g1];
                        if (v0 < 0.0) != (v1 < 0.0) {
                            let denom = v0 - v1;
                            let t = if denom.abs() > 1e-10 { v0 / denom } else { 0.5 };
                            let local_ci = sr.positions.len();
                            sr.positions.push([
                                bmin[0] + i as f64 * cell_size[0],
                                bmin[1] + (j as f64 + t) * cell_size[1],
                                bmin[2] + k as f64 * cell_size[2],
                            ]);
                            sr.normals.push(interp_normal(grid_gradients, g0, g1, t));
                            sr.crossings.push(EdgeCrossing {
                                i,
                                j,
                                k,
                                axis: 1,
                                v0_inside: v0 < 0.0,
                            });
                            for di in [-1i64, 0] {
                                for dk in [-1i64, 0] {
                                    let ci2 = i as i64 + di;
                                    let ck = k as i64 + dk;
                                    if ci2 >= 0
                                        && (ci2 as usize) < res
                                        && ck >= 0
                                        && (ck as usize) < res
                                        && j < res
                                    {
                                        let flat = ci2 as usize * res_sq + j * res + ck as usize;
                                        sr.cell_refs.push((flat, local_ci));
                                    }
                                }
                            }
                        }
                    }
                }
                sr
            })
            .collect();

        for sr in y_slices {
            let offset = all_positions.len();
            all_positions.extend(sr.positions);
            all_normals.extend(sr.normals);
            edge_crossings.extend(sr.crossings);
            for (flat, local) in sr.cell_refs {
                cell_crossings[flat].push(offset + local);
            }
        }

        // ---- Z edges (parallel over i) ----
        let z_slices: Vec<SliceResult> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut sr = SliceResult {
                    positions: Vec::new(),
                    normals: Vec::new(),
                    crossings: Vec::new(),
                    cell_refs: Vec::new(),
                };
                for j in 0..n {
                    for k in 0..res {
                        let g0 = i * nn + j * n + k;
                        let g1 = i * nn + j * n + k + 1;
                        let v0 = grid[g0];
                        let v1 = grid[g1];
                        if (v0 < 0.0) != (v1 < 0.0) {
                            let denom = v0 - v1;
                            let t = if denom.abs() > 1e-10 { v0 / denom } else { 0.5 };
                            let local_ci = sr.positions.len();
                            sr.positions.push([
                                bmin[0] + i as f64 * cell_size[0],
                                bmin[1] + j as f64 * cell_size[1],
                                bmin[2] + (k as f64 + t) * cell_size[2],
                            ]);
                            sr.normals.push(interp_normal(grid_gradients, g0, g1, t));
                            sr.crossings.push(EdgeCrossing {
                                i,
                                j,
                                k,
                                axis: 2,
                                v0_inside: v0 < 0.0,
                            });
                            for di in [-1i64, 0] {
                                for dj in [-1i64, 0] {
                                    let ci2 = i as i64 + di;
                                    let cj = j as i64 + dj;
                                    if ci2 >= 0
                                        && (ci2 as usize) < res
                                        && cj >= 0
                                        && (cj as usize) < res
                                        && k < res
                                    {
                                        let flat = ci2 as usize * res_sq + cj as usize * res + k;
                                        sr.cell_refs.push((flat, local_ci));
                                    }
                                }
                            }
                        }
                    }
                }
                sr
            })
            .collect();

        for sr in z_slices {
            let offset = all_positions.len();
            all_positions.extend(sr.positions);
            all_normals.extend(sr.normals);
            edge_crossings.extend(sr.crossings);
            for (flat, local) in sr.cell_refs {
                cell_crossings[flat].push(offset + local);
            }
        }

        (cell_crossings, all_positions, all_normals, edge_crossings)
    }

    /// Compute optimal vertex for each cell using QEF, parallelized with rayon.
    ///
    /// Uses flat `Vec<u32>` for cell_to_vertex (Step 25b): O(1) lookup, u32::MAX = no vertex.
    fn compute_cell_vertices(
        cell_crossings: &[SmallVec<[usize; 6]>],
        all_positions: &[[f64; 3]],
        all_normals: &[[f64; 3]],
        bmin: [f64; 3],
        cell_size: [f64; 3],
        res: usize,
    ) -> (Vec<[f64; 3]>, Vec<u32>) {
        let res_sq = res * res;

        // Collect non-empty cells for parallel iteration
        let cells: Vec<(usize, &SmallVec<[usize; 6]>)> = cell_crossings
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_empty())
            .collect();

        // Solve QEF for each cell in parallel
        let results: Vec<(usize, [f64; 3])> = cells
            .par_iter()
            .map(|&(flat_idx, crossing_indices)| {
                let i = flat_idx / res_sq;
                let rem = flat_idx % res_sq;
                let j = rem / res;
                let k = rem % res;

                let mut qef = QEFSolver::new();

                let cell_min = [
                    bmin[0] + i as f64 * cell_size[0],
                    bmin[1] + j as f64 * cell_size[1],
                    bmin[2] + k as f64 * cell_size[2],
                ];
                let cell_max = [
                    cell_min[0] + cell_size[0],
                    cell_min[1] + cell_size[1],
                    cell_min[2] + cell_size[2],
                ];

                for &idx in crossing_indices.iter() {
                    qef.add(all_positions[idx], all_normals[idx]);
                }

                let (mut vertex, _error) = qef.solve(0.1);

                // If QEF solution is outside cell, fall back to mass point
                let inside = vertex[0] >= cell_min[0]
                    && vertex[0] <= cell_max[0]
                    && vertex[1] >= cell_min[1]
                    && vertex[1] <= cell_max[1]
                    && vertex[2] >= cell_min[2]
                    && vertex[2] <= cell_max[2];

                if !inside {
                    let c = qef.count.max(1) as f64;
                    vertex = [
                        qef.mass_point[0] / c,
                        qef.mass_point[1] / c,
                        qef.mass_point[2] / c,
                    ];
                }

                // Clip to cell bounds
                for a in 0..3 {
                    vertex[a] = vertex[a].clamp(cell_min[a], cell_max[a]);
                }

                (flat_idx, vertex)
            })
            .collect();

        // Build output with flat cell_to_vertex array
        let mut vertices = Vec::with_capacity(results.len());
        let mut cell_to_vertex: Vec<u32> = vec![u32::MAX; res * res_sq];
        for (flat_idx, vertex) in results {
            cell_to_vertex[flat_idx] = vertices.len() as u32;
            vertices.push(vertex);
        }

        (vertices, cell_to_vertex)
    }

    /// Build quad/triangle faces from stored edge crossings (Step 27).
    ///
    /// Iterates pre-collected `EdgeCrossing` records instead of re-scanning the
    /// entire grid for sign changes.
    fn build_faces(
        edge_crossings: &[EdgeCrossing],
        cell_to_vertex: &[u32],
        res: usize,
    ) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
        let mut face_indices: Vec<i32> = Vec::with_capacity(edge_crossings.len() * 4);
        let mut face_sizes: Vec<i32> = Vec::with_capacity(edge_crossings.len());
        let mut loop_starts: Vec<i32> = Vec::with_capacity(edge_crossings.len());
        let mut loop_start: i32 = 0;

        for ec in edge_crossings {
            let (ei, ej, ek) = (ec.i as i64, ec.j as i64, ec.k as i64);
            let cells = match ec.axis {
                0 => [
                    (ei, ej - 1, ek - 1),
                    (ei, ej - 1, ek),
                    (ei, ej, ek),
                    (ei, ej, ek - 1),
                ],
                1 => [
                    (ei - 1, ej, ek - 1),
                    (ei, ej, ek - 1),
                    (ei, ej, ek),
                    (ei - 1, ej, ek),
                ],
                _ => [
                    (ei - 1, ej - 1, ek),
                    (ei - 1, ej, ek),
                    (ei, ej, ek),
                    (ei, ej - 1, ek),
                ],
            };
            Self::emit_face(
                &cells,
                ec.v0_inside,
                res,
                cell_to_vertex,
                &mut face_indices,
                &mut face_sizes,
                &mut loop_starts,
                &mut loop_start,
            );
        }

        (face_indices, face_sizes, loop_starts)
    }

    /// Helper: emit a face from 4 candidate cells using flat cell_to_vertex array.
    fn emit_face(
        cells: &[(i64, i64, i64); 4],
        v0_inside: bool,
        res: usize,
        cell_to_vertex: &[u32],
        face_indices: &mut Vec<i32>,
        face_sizes: &mut Vec<i32>,
        loop_starts: &mut Vec<i32>,
        loop_start: &mut i32,
    ) {
        let res_sq = res * res;
        let mut vert_indices = [0i32; 4];
        let mut count = 0;
        for &(ci, cj, ck) in cells.iter() {
            if ci >= 0
                && (ci as usize) < res
                && cj >= 0
                && (cj as usize) < res
                && ck >= 0
                && (ck as usize) < res
            {
                let flat_idx = ci as usize * res_sq + cj as usize * res + ck as usize;
                let vi = cell_to_vertex[flat_idx];
                if vi != u32::MAX {
                    vert_indices[count] = vi as i32;
                    count += 1;
                }
            }
        }

        // Deduplicate vertex indices (matches adaptive DC behaviour)
        let mut unique = [0i32; 4];
        let mut ucount = 0;
        for &v in &vert_indices[..count] {
            if !unique[..ucount].contains(&v) {
                unique[ucount] = v;
                ucount += 1;
            }
        }

        if ucount >= 3 {
            // Winding: reverse when the LOWER edge corner is inside
            // (negative) — the same rule the adaptive mesher applies to the
            // identical cell ordering (`adaptive.rs`: `if v_lo < 0.0 {
            // quad.reverse() }`). This tested the OPPOSITE, so every face of
            // the uniform-DC output wound inside-out and its normals pointed
            // into the solid (signed volume negative where MC and adaptive DC
            // agree on positive).
            if v0_inside {
                unique[..ucount].reverse();
            }
            face_indices.extend_from_slice(&unique[..ucount]);
            loop_starts.push(*loop_start);
            face_sizes.push(ucount as i32);
            *loop_start += ucount as i32;
        }
    }

    /// Snap QEF vertices to the trilinear SDF=0 isosurface within each cell.
    ///
    /// Uses 3 Newton iterations on the trilinear interpolant of the cached
    /// grid values — zero evaluator calls.  This fixes vertices that the QEF
    /// solver or cell-bound clamping pushed away from the actual surface.
    fn project_vertices_to_surface(
        vertices: &mut [[f64; 3]],
        grid: &[f64],
        bmin: [f64; 3],
        cell_size: [f64; 3],
        res: usize,
        cell_to_vertex: &[u32],
    ) {
        let n = res + 1;
        let nn = n * n;
        let res_sq = res * res;
        let inv_cs = [
            1.0 / cell_size[0].max(1e-20),
            1.0 / cell_size[1].max(1e-20),
            1.0 / cell_size[2].max(1e-20),
        ];

        for (flat_idx, &vi) in cell_to_vertex.iter().enumerate() {
            if vi == u32::MAX {
                continue;
            }
            let vi = vi as usize;
            let i = flat_idx / res_sq;
            let rem = flat_idx % res_sq;
            let j = rem / res;
            let k = rem % res;

            // 8 corner SDF values (CORNER_OFFSETS order)
            let vals = [
                grid[i * nn + j * n + k],
                grid[(i + 1) * nn + j * n + k],
                grid[i * nn + (j + 1) * n + k],
                grid[(i + 1) * nn + (j + 1) * n + k],
                grid[i * nn + j * n + (k + 1)],
                grid[(i + 1) * nn + j * n + (k + 1)],
                grid[i * nn + (j + 1) * n + (k + 1)],
                grid[(i + 1) * nn + (j + 1) * n + (k + 1)],
            ];

            let cell_min = [
                bmin[0] + i as f64 * cell_size[0],
                bmin[1] + j as f64 * cell_size[1],
                bmin[2] + k as f64 * cell_size[2],
            ];
            let cell_max = [
                cell_min[0] + cell_size[0],
                cell_min[1] + cell_size[1],
                cell_min[2] + cell_size[2],
            ];

            let v = &mut vertices[vi];

            for _ in 0..3 {
                let u = ((v[0] - cell_min[0]) * inv_cs[0]).clamp(0.0, 1.0);
                let vp = ((v[1] - cell_min[1]) * inv_cs[1]).clamp(0.0, 1.0);
                let w = ((v[2] - cell_min[2]) * inv_cs[2]).clamp(0.0, 1.0);

                let sdf = trilinear_value(&vals, u, vp, w);
                if sdf.abs() < 1e-8 {
                    break;
                }

                let grad = trilinear_grad(&vals, u, vp, w, inv_cs);
                let mag_sq = grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2];
                if mag_sq < 1e-20 {
                    break;
                }

                let step = sdf / mag_sq;
                v[0] -= grad[0] * step;
                v[1] -= grad[1] * step;
                v[2] -= grad[2] * step;
            }

            // Re-clamp to cell bounds
            for a in 0..3 {
                v[a] = v[a].clamp(cell_min[a], cell_max[a]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Trilinear helpers (non-uniform cell sizes)
// ---------------------------------------------------------------------------

/// Gradient of trilinear interpolation in world space (per-axis cell sizes).
#[inline]
fn trilinear_grad(vals: &[f64; 8], u: f64, v: f64, w: f64, inv_cs: [f64; 3]) -> [f64; 3] {
    let ou = 1.0 - u;
    let ov = 1.0 - v;
    let ow = 1.0 - w;
    [
        (ov * ow * (vals[1] - vals[0])
            + v * ow * (vals[3] - vals[2])
            + ov * w * (vals[5] - vals[4])
            + v * w * (vals[7] - vals[6]))
            * inv_cs[0],
        (ou * ow * (vals[2] - vals[0])
            + u * ow * (vals[3] - vals[1])
            + ou * w * (vals[6] - vals[4])
            + u * w * (vals[7] - vals[5]))
            * inv_cs[1],
        (ou * ov * (vals[4] - vals[0])
            + u * ov * (vals[5] - vals[1])
            + ou * v * (vals[6] - vals[2])
            + u * v * (vals[7] - vals[3]))
            * inv_cs[2],
    ]
}
