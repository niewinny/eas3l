// Adaptive Dual Contouring mesh generator with octree refinement.
// (Ported from an earlier Python prototype; original file removed.)
//
// Six phases:
//   1. Build base octree -- sample grid, recursively build tree
//   2. Refine octree -- feature-angle-based subdivision
//   3. Balance octree -- 2:1 constraint
//   3.5. Revalidate surface flags -- clear false-positive has_surface from balancing
//   4. Compute vertices -- QEF per surface leaf
//   5. Crack-free contouring -- Ju et al. 2002

use crate::field::MeshField;
use crate::mesher::{finalize_mesh, query_exact, trilinear_value, MeshOutput, ProgressCallback};
use crate::octree::*;
use crate::qef::QEFSolver;
use eas3l_sdf::evaluator::{SDFEvaluator, TapeError};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::sync::Arc;

/// Batch size for SDF evaluation.
const EVAL_BATCH: usize = 100_000;

/// Ceiling on the dense base lattice, in corners. Past this the store falls
/// back to hash-only (the pre-existing behaviour): slower, but it keeps a
/// direct Rust caller that asks for an enormous resolution from turning one
/// eager `Vec` allocation into an abort. 64 Mi corners is 512 MiB of `f64`,
/// and covers every resolution the addon can request (`DC_MAX_RESOLUTION`
/// = 256 in `utils/mesher_limits.py` gives a 257³ = 17 M lattice).
const MAX_DENSE_CORNERS: usize = 64 << 20;

/// Storage for sampled SDF values at grid corner keys.
///
/// Phase 1 samples a DENSE `(n+1)³` lattice at `base_depth`; phases 2-3 then
/// subdivide and introduce corners that are NOT base-aligned (including keys
/// outside the base range). Holding the dense majority in a flat array and
/// only the refined minority in a hash map drops ~24 bytes of tuple key plus
/// the hash/probe cost per base corner — at the shipped default (res 128 →
/// a 129³ lattice) that is 2.1 M entries, and the lattice size is a STEP
/// function of resolution, so res 129 alone would be 17 M.
///
/// Presence is a bitset, deliberately NOT a sentinel value: callers branch
/// on `contains_key` to choose between a real sign test and a conservative
/// "assume this node has surface" arm, and `run_vm` can legitimately return
/// NaN for a degenerate transform. A NaN sentinel would silently flip those
/// nodes and change the mesh.
struct CornerStore {
    /// Dense base lattice, indexed `(iz * row + iy) * row + ix`, `row = n+1`.
    /// Empty when the lattice exceeds `MAX_DENSE_CORNERS`.
    base: Vec<f64>,
    /// One bit per base slot: has it been sampled?
    present: Vec<u64>,
    /// Corners introduced by refinement, or outside the base lattice.
    refined: FxHashMap<(i64, i64, i64), f64>,
    /// Cells per axis at base depth.
    n: i64,
    /// `max_depth - base_depth`: key shift between adjacent base corners.
    shift: u32,
    /// `(1 << shift) - 1`: nonzero bits mean the key is not base-aligned.
    mask: i64,
}

impl CornerStore {
    fn new(n: i64, shift: u32) -> Self {
        let row = (n + 1) as usize;
        let total = row.saturating_mul(row).saturating_mul(row);
        let dense = total <= MAX_DENSE_CORNERS;
        Self {
            base: if dense { vec![0.0; total] } else { Vec::new() },
            present: if dense {
                vec![0u64; total.div_ceil(64)]
            } else {
                Vec::new()
            },
            refined: FxHashMap::default(),
            n,
            shift,
            mask: (1i64 << shift) - 1,
        }
    }

    /// Flat index of a base-aligned, in-range key.
    ///
    /// Returns `None` for the three cases refinement produces: negative
    /// components, keys that are not a multiple of the base stride, and keys
    /// past the lattice edge. Each must fall through to `refined` rather than
    /// wrapping into a neighbour's slot.
    #[inline]
    fn base_index(&self, k: &(i64, i64, i64)) -> Option<usize> {
        if self.base.is_empty() {
            return None;
        }
        let (x, y, z) = *k;
        if (x | y | z) < 0 {
            return None;
        }
        if ((x | y | z) & self.mask) != 0 {
            return None;
        }
        let (ix, iy, iz) = (x >> self.shift, y >> self.shift, z >> self.shift);
        if ix > self.n || iy > self.n || iz > self.n {
            return None;
        }
        let row = self.n + 1;
        Some(((iz * row + iy) * row + ix) as usize)
    }

    #[inline]
    fn is_present(&self, idx: usize) -> bool {
        self.present[idx / 64] & (1u64 << (idx % 64)) != 0
    }

    #[inline]
    fn contains_key(&self, k: &(i64, i64, i64)) -> bool {
        match self.base_index(k) {
            Some(idx) => self.is_present(idx),
            None => self.refined.contains_key(k),
        }
    }

    /// Mirrors `HashMap::get` so call sites keep using `.copied()`.
    #[inline]
    fn get(&self, k: &(i64, i64, i64)) -> Option<&f64> {
        match self.base_index(k) {
            Some(idx) => {
                if self.is_present(idx) {
                    Some(&self.base[idx])
                } else {
                    None
                }
            }
            None => self.refined.get(k),
        }
    }

    #[inline]
    fn insert(&mut self, k: (i64, i64, i64), v: f64) {
        match self.base_index(&k) {
            Some(idx) => {
                self.base[idx] = v;
                self.present[idx / 64] |= 1u64 << (idx % 64);
            }
            None => {
                self.refined.insert(k, v);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public mesher
// ---------------------------------------------------------------------------

/// Adaptive Dual Contouring mesher with octree refinement.
pub struct AdaptiveDualContouringMesher {
    evaluator: Arc<dyn MeshField>,
    resolution: usize,
    adaptive_depth: usize,
    feature_angle_deg: f64,
}

impl AdaptiveDualContouringMesher {
    pub fn new(
        evaluator: Arc<SDFEvaluator>,
        resolution: usize,
        adaptive_depth: usize,
        feature_angle_deg: f64,
    ) -> Self {
        Self::for_field(evaluator, resolution, adaptive_depth, feature_angle_deg)
    }

    /// Mesh any field: several chains as one solid ([`crate::field::FieldUnion`]).
    pub fn for_field(
        evaluator: Arc<dyn MeshField>,
        resolution: usize,
        adaptive_depth: usize,
        feature_angle_deg: f64,
    ) -> Self {
        Self {
            evaluator,
            resolution,
            adaptive_depth,
            feature_angle_deg,
        }
    }

    pub fn resolution(&self) -> usize {
        self.resolution
    }

    /// Generate mesh from SDF using Adaptive Dual Contouring.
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

        // Expand to cubic domain from raw bbox (no padding).
        let sz = [
            bbox_max[0] - bbox_min[0],
            bbox_max[1] - bbox_min[1],
            bbox_max[2] - bbox_min[2],
        ];
        let max_dim = sz[0].max(sz[1]).max(sz[2]);
        let center = [
            (bbox_min[0] + bbox_max[0]) * 0.5,
            (bbox_min[1] + bbox_max[1]) * 0.5,
            (bbox_min[2] + bbox_max[2]) * 0.5,
        ];

        // Auto-expand: scale domain so the user's bbox fits within
        // cells [1..N-1], leaving cell 0 and cell N-1 as automatic
        // boundary margin.  This replaces the old padding parameter.
        let base_depth = if self.resolution > 1 {
            (self.resolution as f64).log2().ceil() as usize
        } else {
            1
        }
        .max(1);
        let max_depth = base_depth + self.adaptive_depth;
        let n = 1i64 << max_depth;
        let domain_size = if n > 2 {
            max_dim * n as f64 / (n - 2) as f64
        } else {
            max_dim * 2.0
        };
        let domain_origin = [
            center[0] - domain_size * 0.5,
            center[1] - domain_size * 0.5,
            center[2] - domain_size * 0.5,
        ];

        // Guard: degenerate bounding box → zero domain → division by zero
        if domain_size <= 0.0 {
            return Ok(empty);
        }

        // The dense base lattice below is allocated eagerly, before any
        // surface is known, so give a cancel the chance to land first.
        if progress.is_cancelled() {
            return Ok(empty);
        }

        let cell_step = domain_size / (1i64 << max_depth) as f64;
        let mut state = MesherState::<CHECKED> {
            evaluator: self.evaluator.as_ref(),
            domain_origin,
            domain_size,
            base_depth,
            max_depth,
            feature_angle_deg: self.feature_angle_deg,
            cell_step,
            corner_values: CornerStore::new(1i64 << base_depth, (max_depth - base_depth) as u32),
            vertices: Vec::new(),
            vertex_map: FxHashMap::default(),
        };

        // Phase 1: Build base octree
        let mut root = match state.build_base_octree(progress)? {
            Some(r) => r,
            None => return Ok(empty),
        };
        if progress.is_cancelled() {
            return Ok(empty);
        }

        // Phase 2: Refine octree (feature-angle based)
        state.refine_octree(&mut root, progress)?;
        if progress.is_cancelled() {
            return Ok(empty);
        }

        // Phase 3: Balance octree (2:1 constraint, face + edge neighbors)
        state.balance_octree(&mut root, progress)?;
        if progress.is_cancelled() {
            return Ok(empty);
        }

        // Phase 3.5: Revalidate surface flags — conservative subdivision
        // during balancing may have marked cells as surface when they have
        // no actual sign change.  Batch-eval any missing corners and clear
        // false-positive has_surface flags.
        state.revalidate_surface_flags(&mut root)?;

        // Phase 4: Compute vertices (QEF per surface leaf)
        state.compute_all_vertices(&mut root, progress)?;
        if progress.is_cancelled() || state.vertices.is_empty() {
            return Ok(empty);
        }

        // Phase 5: Crack-free contouring
        progress.report(0.7, "Building faces...");
        let mut face_indices: Vec<i32> = Vec::new();
        let mut face_sizes: Vec<i32> = Vec::new();
        let mut loop_starts: Vec<i32> = Vec::new();
        let mut loop_start: i32 = 0;
        state.contour_cell(
            &root,
            &mut face_indices,
            &mut face_sizes,
            &mut loop_starts,
            &mut loop_start,
        )?;

        progress.report(0.9, "Cleaning up mesh...");

        // Remove degenerate/duplicate faces, compact unused vertices.
        // Aspect ratio filtering disabled (f64::INFINITY) — thin faces at
        // depth transitions are geometrically valid and topologically necessary.
        let min_area = state.cell_step * state.cell_step * 1e-4;
        let (vertices, face_indices, face_sizes, loop_starts) = finalize_mesh(
            state.vertices,
            face_indices,
            face_sizes,
            loop_starts,
            min_area,
            f64::INFINITY,
        );

        progress.report(1.0, "Done");

        // Flatten vertices to interleaved f32 for Blender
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
}

// ---------------------------------------------------------------------------
// Internal mesher state
// ---------------------------------------------------------------------------

/// Mutable state carried through all six meshing phases.
struct MesherState<'a, const CHECKED: bool = false> {
    evaluator: &'a dyn MeshField,
    domain_origin: [f64; 3],
    domain_size: f64,
    base_depth: usize,
    max_depth: usize,
    feature_angle_deg: f64,
    /// Grid cell size at max depth: domain_size / (1 << max_depth).
    cell_step: f64,
    /// Cached SDF values at grid corner keys.
    corner_values: CornerStore,
    /// Final vertex positions (appended during phase 4 & lazy assignment in phase 5).
    vertices: Vec<[f64; 3]>,
    /// Maps leaf min-corner-key -> vertex index (phase 4 and lazy phase-5
    /// vertices), so the tree stays immutable during contouring.
    vertex_map: FxHashMap<(i64, i64, i64), usize>,
}

/// Compact info about a leaf (used during balancing).
struct LeafInfo {
    min_key: (i64, i64, i64),
    depth: usize,
}

impl<'a, const CHECKED: bool> MesherState<'a, CHECKED> {
    #[inline]
    fn gradients(&self, points: &[[f64; 3]], epsilon: f64) -> Result<Vec<[f64; 3]>, TapeError> {
        if CHECKED {
            self.evaluator.try_gradient(points, epsilon)
        } else {
            Ok(self.evaluator.gradient(points, epsilon))
        }
    }

    #[inline]
    fn gradient_single(&self, point: [f64; 3], epsilon: f64) -> Result<[f64; 3], TapeError> {
        if CHECKED {
            self.evaluator
                .try_gradient(&[point], epsilon)
                .map(|normals| normals[0])
        } else {
            Ok(self.evaluator.gradient_single(point, epsilon))
        }
    }

    // -----------------------------------------------------------------------
    // Coordinate helpers
    // -----------------------------------------------------------------------

    /// Convert max-depth grid key to world position.
    #[inline]
    fn world_pos(&self, gx: i64, gy: i64, gz: i64) -> [f64; 3] {
        let o = &self.domain_origin;
        [
            o[0] + gx as f64 * self.cell_step,
            o[1] + gy as f64 * self.cell_step,
            o[2] + gz as f64 * self.cell_step,
        ]
    }

    /// Return 8 corner keys for a node whose min-corner key is `origin_key`.
    #[inline]
    fn node_corner_keys(&self, origin_key: (i64, i64, i64), depth: usize) -> [(i64, i64, i64); 8] {
        compute_corner_keys(origin_key, depth, self.max_depth)
    }

    // -----------------------------------------------------------------------
    // SDF helpers
    // -----------------------------------------------------------------------

    /// Perturb a near-zero SDF value so no grid corner sits exactly on
    /// the isosurface.  Without this, adjacent cells can disagree on
    /// sign changes, creating small holes in the mesh.
    #[inline]
    fn perturb(v: f64) -> f64 {
        if v.abs() < 1e-10 {
            1e-10_f64.copysign(if v < 0.0 { -1.0 } else { 1.0 })
        } else {
            v
        }
    }

    /// Ensure all 8 corner keys are present in corner_values.
    /// Batch-evaluates any that are missing.
    fn ensure_corners(&mut self, keys: &[(i64, i64, i64); 8]) -> Result<(), TapeError> {
        let missing: SmallVec<[(i64, i64, i64); 8]> = keys
            .iter()
            .copied()
            .filter(|k| !self.corner_values.contains_key(k))
            .collect();
        if !missing.is_empty() {
            self.eval_corners(&missing)?;
        }
        Ok(())
    }

    /// Batch-evaluate SDF for keys not yet in corner_values.
    fn eval_corners(&mut self, keys: &[(i64, i64, i64)]) -> Result<(), TapeError> {
        let missing: Vec<(i64, i64, i64)> = keys
            .iter()
            .copied()
            .filter(|k| !self.corner_values.contains_key(k))
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let pts: Vec<[f64; 3]> = missing
            .iter()
            .map(|&(x, y, z)| self.world_pos(x, y, z))
            .collect();
        for start in (0..pts.len()).step_by(EVAL_BATCH) {
            let end = (start + EVAL_BATCH).min(pts.len());
            // evaluate_exact — no envelope-cull (see dual_contouring.rs
            // for the subtract-bleed-through rationale).
            let vals = query_exact::<CHECKED>(self.evaluator, &pts[start..end])?;
            for (k, v) in missing[start..end].iter().zip(vals.iter()) {
                self.corner_values.insert(*k, Self::perturb(*v));
            }
        }
        Ok(())
    }

    /// True if any edge of the 8-corner cell has a sign change.
    /// Uses sign byte: 8 lookups instead of up to 24.
    #[inline]
    fn has_sign_change(&self, corner_keys: &[(i64, i64, i64); 8]) -> bool {
        let mut sign_mask = 0u8;
        for i in 0..8 {
            if self
                .corner_values
                .get(&corner_keys[i])
                .copied()
                .unwrap_or(1e-10)
                < 0.0
            {
                sign_mask |= 1 << i;
            }
        }
        sign_mask != 0 && sign_mask != 0xFF
    }

    // ===================================================================
    // Phase 1: Build base octree
    // ===================================================================

    fn build_base_octree(
        &mut self,
        progress: &dyn ProgressCallback,
    ) -> Result<Option<OctreeNode>, TapeError> {
        progress.report(0.0, "Building base octree...");
        let bd = self.base_depth;
        let md = self.max_depth;
        let n = 1usize << bd; // cells per axis at base depth
        let scale_factor = 1i64 << (md - bd);

        // Sample the (n+1)^3 grid one EVAL_BATCH at a time. The lattice
        // index decomposes back to (ix, iy, iz) by pure arithmetic, so the
        // full point + key lists never have to exist at once — they used to
        // be two eagerly-built Vecs of 24 B each per corner, i.e. ~815 MB
        // before the first sample at a 257³ lattice.
        let row = n + 1;
        let total = row * row * row;
        let mut pts: Vec<[f64; 3]> = Vec::with_capacity(EVAL_BATCH.min(total));
        let mut start = 0usize;
        while start < total {
            if progress.is_cancelled() {
                return Ok(None);
            }
            let end = (start + EVAL_BATCH).min(total);
            pts.clear();
            for idx in start..end {
                let ix = (idx % row) as i64;
                let iy = ((idx / row) % row) as i64;
                let iz = (idx / (row * row)) as i64;
                pts.push(self.world_pos(ix * scale_factor, iy * scale_factor, iz * scale_factor));
            }
            // evaluate_exact (no envelope-cull) — required for correct
            // subtract surfaces. Loses Phase 2's per-region tape pruning
            // on this batch, but that's the right trade: envelope-culled
            // values break MC/DC interpolation near subtract-target bbox
            // edges.
            let vals = query_exact::<CHECKED>(self.evaluator, &pts)?;
            for (off, v) in vals.iter().enumerate() {
                let idx = start + off;
                let ix = (idx % row) as i64;
                let iy = ((idx / row) % row) as i64;
                let iz = (idx / (row * row)) as i64;
                self.corner_values.insert(
                    (ix * scale_factor, iy * scale_factor, iz * scale_factor),
                    Self::perturb(*v),
                );
            }
            start = end;
        }

        // Recursively build tree
        let root_key = (0i64, 0i64, 0i64);
        Ok(Some(self.build_node(root_key, 0, bd)))
    }

    /// Recursively construct octree down to `target_depth`.
    fn build_node(
        &self,
        origin_key: (i64, i64, i64),
        depth: usize,
        target_depth: usize,
    ) -> OctreeNode {
        let (ox, oy, oz) = origin_key;
        let mut node = OctreeNode::new(origin_key, depth);

        if depth == target_depth {
            // Leaf
            let ckeys = self.node_corner_keys(origin_key, depth);
            node.has_surface = self.has_sign_change(&ckeys);
            return node;
        }

        // Internal: create 8 children
        let child_step = 1i64 << (self.max_depth - depth - 1);
        let mut children: [Option<OctreeNode>; 8] = Default::default();
        let mut any_surface = false;
        for ci in 0..8 {
            let (dx, dy, dz) = CHILD_OFFSETS[ci];
            let ck = (
                ox + dx * child_step,
                oy + dy * child_step,
                oz + dz * child_step,
            );
            let child = self.build_node(ck, depth + 1, target_depth);
            if child.has_surface {
                any_surface = true;
            }
            children[ci] = Some(child);
        }
        node.has_surface = any_surface;
        node.children = Some(Box::new(children));
        node
    }

    // ===================================================================
    // Phase 2: Refine octree (feature-angle subdivision)
    // ===================================================================

    fn refine_octree(
        &mut self,
        root: &mut OctreeNode,
        progress: &dyn ProgressCallback,
    ) -> Result<(), TapeError> {
        progress.report(0.15, "Refining octree...");
        let cos_threshold = (self.feature_angle_deg * std::f64::consts::PI / 180.0).cos();
        // Gentler threshold for inter-cell curvature (1/3 of feature angle).
        // Catches smooth curvature spanning cell boundaries without over-refining.
        let curvature_cos = ((self.feature_angle_deg / 3.0) * std::f64::consts::PI / 180.0).cos();

        // Pre-allocate once, reuse across depth iterations
        let mut leaf_keys: Vec<(i64, i64, i64)> = Vec::new();
        let mut all_crossing_pts: Vec<[f64; 3]> = Vec::new();
        let mut leaf_ranges: Vec<(usize, usize)> = Vec::new();
        let mut to_subdivide: Vec<(i64, i64, i64)> = Vec::new();

        for current_depth in self.base_depth..self.max_depth {
            if progress.is_cancelled() {
                return Ok(());
            }

            let step = 1i64 << (self.max_depth - current_depth);
            let cell_size = self.domain_size / (1usize << current_depth) as f64;

            // ===== SUB-PHASE 2A: Near-surface blank cell detection =====
            leaf_keys.clear();
            collect_leaf_keys_at_depth(root, current_depth, &mut leaf_keys);

            if !leaf_keys.is_empty() {
                let surface_set: FxHashSet<(i64, i64, i64)> = leaf_keys.iter().copied().collect();
                let max_blank = leaf_keys.len() * 2;
                let mut blank_to_subdivide: Vec<(i64, i64, i64)> = Vec::new();

                // Only surface-free leaves at this depth that share a face
                // with a surface leaf can qualify, so they are gathered from
                // the surface leaves' 6 neighbours instead of by scanning
                // every leaf at the depth (all 2^(3·base) base cells — 16.7 M
                // keys, 400 MB, at res 256 — with up to 7 hash probes each).
                // `blank_candidates` returns them in the tree's depth-first
                // order, the order the full scan visited them in, so the
                // `max_blank` cap still cuts the scan at the same cell and
                // `ensure_corners` runs on exactly the same cells.
                let candidates = blank_candidates(
                    root,
                    &leaf_keys,
                    &surface_set,
                    current_depth,
                    self.max_depth,
                );
                for &lk in &candidates {
                    if blank_to_subdivide.len() >= max_blank {
                        break;
                    }

                    let ckeys = self.node_corner_keys(lk, current_depth);
                    self.ensure_corners(&ckeys)?;
                    let min_abs: f64 = (0..8)
                        .map(|i| {
                            self.corner_values
                                .get(&ckeys[i])
                                .copied()
                                .unwrap_or(f64::MAX)
                                .abs()
                        })
                        .fold(f64::MAX, f64::min);

                    if min_abs < 0.5 * cell_size {
                        blank_to_subdivide.push(lk);
                    }
                }

                if !blank_to_subdivide.is_empty() {
                    self.eval_children_corners(&blank_to_subdivide, current_depth)?;
                    for &lk in &blank_to_subdivide {
                        subdivide_leaf_in_tree(
                            root,
                            lk,
                            current_depth,
                            self.max_depth,
                            &self.corner_values,
                        );
                    }
                    leaf_keys.clear();
                    collect_leaf_keys_at_depth(root, current_depth, &mut leaf_keys);
                }
            }

            if leaf_keys.is_empty() {
                continue;
            }

            // ===== SUB-PHASE 2B: Threshold-based curvature test =====
            // Each surface cell is tested for intra-cell normal divergence (test A)
            // and for curvature disagreement with each adjacent surface cell (test B).
            // Both cells in a disagreeing pair are subdivided; there is no cascade
            // beyond the direct neighbors.

            all_crossing_pts.clear();
            leaf_ranges.clear();

            for &lk in &leaf_keys {
                let ckeys = self.node_corner_keys(lk, current_depth);
                self.ensure_corners(&ckeys)?;
                let vals: [f64; 8] = std::array::from_fn(|i| {
                    self.corner_values.get(&ckeys[i]).copied().unwrap_or(1e-10)
                });
                let start = all_crossing_pts.len();
                let mut count = 0usize;
                for &(c0, c1) in CELL_EDGE_CORNERS.iter() {
                    if (vals[c0] < 0.0) != (vals[c1] < 0.0) {
                        let denom = vals[c0] - vals[c1];
                        let t = if denom.abs() > 1e-10 {
                            vals[c0] / denom
                        } else {
                            0.5
                        };
                        let p0 = self.world_pos(ckeys[c0].0, ckeys[c0].1, ckeys[c0].2);
                        let p1 = self.world_pos(ckeys[c1].0, ckeys[c1].1, ckeys[c1].2);
                        all_crossing_pts.push([
                            p0[0] + t * (p1[0] - p0[0]),
                            p0[1] + t * (p1[1] - p0[1]),
                            p0[2] + t * (p1[2] - p0[2]),
                        ]);
                        count += 1;
                    }
                }
                leaf_ranges.push((start, count));
            }

            if all_crossing_pts.is_empty() {
                continue;
            }

            let refine_eps = (cell_size * 0.01).max(1e-4);
            let normals = self.gradients(&all_crossing_pts, refine_eps)?;

            // Build per-leaf average normals for inter-cell comparison
            let leaf_idx_map: FxHashMap<(i64, i64, i64), usize> =
                leaf_keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();

            let mut leaf_avg: Vec<[f64; 3]> = Vec::with_capacity(leaf_keys.len());
            to_subdivide.clear();

            for (li, &lk) in leaf_keys.iter().enumerate() {
                let (start, count) = leaf_ranges[li];

                let mut norm_buf = [[0.0f64; 3]; 12];
                let mut avg = [0.0f64; 3];
                for i in 0..count {
                    let n = normals[start + i];
                    let mag = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    let inv = if mag < 1e-10 { 1.0 } else { 1.0 / mag };
                    let nn = [n[0] * inv, n[1] * inv, n[2] * inv];
                    norm_buf[i] = nn;
                    avg[0] += nn[0];
                    avg[1] += nn[1];
                    avg[2] += nn[2];
                }
                let mag = (avg[0] * avg[0] + avg[1] * avg[1] + avg[2] * avg[2]).sqrt();
                if mag > 1e-10 {
                    let inv = 1.0 / mag;
                    avg = [avg[0] * inv, avg[1] * inv, avg[2] * inv];
                }
                leaf_avg.push(avg);

                // (A) Within-cell: normals diverge beyond feature angle
                if count >= 2 {
                    let mut min_cos = 1.0f64;
                    for a in 0..count {
                        for b in (a + 1)..count {
                            let c = norm_buf[a][0] * norm_buf[b][0]
                                + norm_buf[a][1] * norm_buf[b][1]
                                + norm_buf[a][2] * norm_buf[b][2];
                            if c < min_cos {
                                min_cos = c;
                            }
                        }
                    }
                    if min_cos < cos_threshold {
                        to_subdivide.push(lk);
                    }
                }
            }

            // (B) Inter-cell: average normals of adjacent surface leaves
            // diverge beyond curvature threshold (feature_angle / 3).
            // Only check +dir to avoid duplicate pair checks.
            {
                let mut extra: Vec<(i64, i64, i64)> = Vec::new();
                for (li, &lk) in leaf_keys.iter().enumerate() {
                    let avg = leaf_avg[li];
                    if avg[0] == 0.0 && avg[1] == 0.0 && avg[2] == 0.0 {
                        continue;
                    }
                    for axis in 0..3 {
                        let nk = offset_key(lk, axis, step);
                        if let Some(&ni) = leaf_idx_map.get(&nk) {
                            let nb = leaf_avg[ni];
                            if nb[0] == 0.0 && nb[1] == 0.0 && nb[2] == 0.0 {
                                continue;
                            }
                            let dot = avg[0] * nb[0] + avg[1] * nb[1] + avg[2] * nb[2];
                            if dot < curvature_cos {
                                extra.push(lk);
                                extra.push(nk);
                            }
                        }
                    }
                }
                to_subdivide.extend(extra);
            }

            // Deduplicate
            let subdivide_set: FxHashSet<(i64, i64, i64)> = to_subdivide.drain(..).collect();
            to_subdivide.extend(subdivide_set);

            if to_subdivide.is_empty() {
                continue;
            }

            // Batch-eval new corners and subdivide
            self.eval_children_corners(&to_subdivide, current_depth)?;
            for &lk in &to_subdivide {
                subdivide_leaf_in_tree(
                    root,
                    lk,
                    current_depth,
                    self.max_depth,
                    &self.corner_values,
                );
            }
        }
        Ok(())
    }

    /// Batch-evaluate corner values needed for subdividing cells at the given depth.
    fn eval_children_corners(
        &mut self,
        cells: &[(i64, i64, i64)],
        depth: usize,
    ) -> Result<(), TapeError> {
        let mut new_keys_set: FxHashSet<(i64, i64, i64)> = FxHashSet::default();
        let child_step = 1i64 << (self.max_depth - depth - 1);
        for &lk in cells {
            for ci in 0..8 {
                let (dx, dy, dz) = CHILD_OFFSETS[ci];
                let ck = (
                    lk.0 + dx * child_step,
                    lk.1 + dy * child_step,
                    lk.2 + dz * child_step,
                );
                let ckeys = self.node_corner_keys(ck, depth + 1);
                for &k in &ckeys {
                    if !self.corner_values.contains_key(&k) {
                        new_keys_set.insert(k);
                    }
                }
            }
        }
        let new_keys: Vec<(i64, i64, i64)> = new_keys_set.into_iter().collect();
        self.eval_corners(&new_keys)?;
        Ok(())
    }

    // ===================================================================
    // Phase 3.5: Revalidate surface flags
    // ===================================================================

    /// Batch-eval any missing corners for surface leaves, then clear
    /// false-positive `has_surface` flags created by conservative
    /// subdivision during balancing.
    fn revalidate_surface_flags(&mut self, root: &mut OctreeNode) -> Result<(), TapeError> {
        // Collect all surface leaves and find missing corners
        let mut surface_leaves: Vec<SurfaceLeafData> = Vec::new();
        collect_surface_leaf_data(root as &OctreeNode, &mut surface_leaves);
        let mut missing: FxHashSet<(i64, i64, i64)> = FxHashSet::default();
        for leaf in &surface_leaves {
            let ckeys = compute_corner_keys(leaf.min_key, leaf.depth, self.max_depth);
            for &k in &ckeys {
                if !self.corner_values.contains_key(&k) {
                    missing.insert(k);
                }
            }
        }
        if !missing.is_empty() {
            let missing_vec: Vec<_> = missing.into_iter().collect();
            self.eval_corners(&missing_vec)?;
        }
        // Clear false-positive has_surface flags
        revalidate_leaf_surface_flags(root, self.max_depth, &self.corner_values);
        Ok(())
    }

    // ===================================================================
    // Phase 3: Balance octree (2:1 constraint, face + edge neighbors)
    // ===================================================================

    fn balance_octree(
        &mut self,
        root: &mut OctreeNode,
        progress: &dyn ProgressCallback,
    ) -> Result<(), TapeError> {
        progress.report(0.35, "Balancing octree...");

        // Pre-allocate once, reuse across balance iterations (Vec pooling)
        let mut leaf_infos: Vec<LeafInfo> = Vec::new();

        loop {
            if progress.is_cancelled() {
                return Ok(());
            }

            // Index every leaf by min-corner key for O(1) neighbour lookups
            // (min keys are unique among leaves: leaves partition the
            // domain), and collect the leaves that can VIOLATE 2:1. A push
            // needs `nb_depth + 1 < li.depth` and no leaf is coarser than
            // the base, so only leaves at base+2 or deeper can push; the
            // rest of the tree (all of it when `adaptive_depth` is 0) is
            // only ever looked up. Base leaves go in a dense bitset, deeper
            // ones in a hash map: the same answers a map of ALL leaves gave
            // (plus a 32 B `LeafInfo` per leaf — together ~1.4 GB of peak at
            // a 257³ lattice) for 1 bit per base cell plus the refined
            // minority.
            // `leaf_infos` keeps the depth-first order of the old all-leaf
            // list, so `to_subdivide` comes out element-for-element the same.
            leaf_infos.clear();
            let mut leaf_map = LeafDepthIndex::new(self.base_depth, self.max_depth);
            collect_balance_leaves(
                root as &OctreeNode,
                self.base_depth + 2,
                &mut leaf_infos,
                &mut leaf_map,
            );

            // Find leaves that violate the 2:1 constraint using spatial hash.
            // Checks 18 neighbors (6 face + 12 edge) to prevent holes at
            // edge-sharing depth transitions.
            let md = self.max_depth;

            let to_subdivide: Vec<((i64, i64, i64), usize)> = leaf_infos
                .par_iter()
                .flat_map_iter(|li| {
                    let mut local = SmallVec::<[((i64, i64, i64), usize); 18]>::new();
                    let step = 1i64 << (md - li.depth);

                    // 6 face neighbors
                    let face_offsets: [(i64, i64, i64); 6] = [
                        (step, 0, 0),
                        (-step, 0, 0),
                        (0, step, 0),
                        (0, -step, 0),
                        (0, 0, step),
                        (0, 0, -step),
                    ];
                    // 12 edge neighbors
                    let edge_offsets: [(i64, i64, i64); 12] = [
                        (step, step, 0),
                        (step, -step, 0),
                        (-step, step, 0),
                        (-step, -step, 0),
                        (step, 0, step),
                        (step, 0, -step),
                        (-step, 0, step),
                        (-step, 0, -step),
                        (0, step, step),
                        (0, step, -step),
                        (0, -step, step),
                        (0, -step, -step),
                    ];

                    for offsets in [face_offsets.as_slice(), edge_offsets.as_slice()] {
                        for &(dx, dy, dz) in offsets {
                            let nk = (li.min_key.0 + dx, li.min_key.1 + dy, li.min_key.2 + dz);
                            for d in (0..=li.depth).rev() {
                                let align = 1i64 << (md - d);
                                let mask = !(align - 1);
                                let aligned = (nk.0 & mask, nk.1 & mask, nk.2 & mask);
                                if let Some(nb_depth) = leaf_map.get(&aligned) {
                                    if nb_depth == d && nb_depth + 1 < li.depth {
                                        local.push((aligned, nb_depth));
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    local.into_iter()
                })
                .collect();

            if to_subdivide.is_empty() {
                break;
            }

            // Deduplicate (same node may be flagged by multiple neighbors)
            let subdivide_info: FxHashMap<(i64, i64, i64), usize> =
                to_subdivide.into_iter().collect();

            // Collect new corner keys needed
            let mut new_keys_set: FxHashSet<(i64, i64, i64)> = FxHashSet::default();
            for (&ok, &depth) in &subdivide_info {
                let child_step = 1i64 << (self.max_depth - depth - 1);
                for ci in 0..8 {
                    let (dx, dy, dz) = CHILD_OFFSETS[ci];
                    let ck = (
                        ok.0 + dx * child_step,
                        ok.1 + dy * child_step,
                        ok.2 + dz * child_step,
                    );
                    let ckeys = self.node_corner_keys(ck, depth + 1);
                    for &k in &ckeys {
                        if !self.corner_values.contains_key(&k) {
                            new_keys_set.insert(k);
                        }
                    }
                }
            }
            let new_keys: Vec<(i64, i64, i64)> = new_keys_set.into_iter().collect();
            self.eval_corners(&new_keys)?;

            // Subdivide
            for (&key, &depth) in &subdivide_info {
                subdivide_leaf_in_tree(root, key, depth, self.max_depth, &self.corner_values);
            }
        }
        Ok(())
    }

    // ===================================================================
    // Phase 4: Compute all vertices
    // ===================================================================

    fn compute_all_vertices(
        &mut self,
        root: &mut OctreeNode,
        progress: &dyn ProgressCallback,
    ) -> Result<(), TapeError> {
        progress.report(0.45, "Computing vertex positions...");

        // Collect surface leaf data in a single tree walk (no find_leaf_by_key needed)
        let mut surface_leaves: Vec<SurfaceLeafData> = Vec::new();
        collect_surface_leaf_data(root as &OctreeNode, &mut surface_leaves);

        if surface_leaves.is_empty() {
            return Ok(());
        }

        // Per-leaf QEF input. A leaf's crossings are the contiguous run
        // `qef_pts[start..start + count]` (pushed in leaf order) and its
        // normals the same run of the batched gradient below, so they are
        // read in place rather than copied into fixed 12-slot arrays (112 B
        // per surface leaf, was 704 B, plus a 16 B/crossing back-reference).
        // The cell box is re-derived from `min_key` + `depth`.
        struct LeafQEFInput {
            min_key: (i64, i64, i64),
            depth: usize,
            start: usize,
            count: usize,
            corner_vals: [f64; 8],
        }

        let mut leaf_inputs: Vec<LeafQEFInput> = Vec::with_capacity(surface_leaves.len());

        // Pass 1: gather edge crossings per surface leaf. Normals are
        // filled in Pass 2 from the EXACT SDF gradient at each crossing.
        // The leaf-corner trilinear gradient is cell-scale, so across a
        // tight chamfer-smooth band it straddled onto the two flat faces
        // either side and reported two distinct face normals; the QEF then
        // placed the vertex at their intersection (a false crease), which
        // is the "sharp line cut" seen only on chamfer-with-smoothing.
        let mut qef_pts: Vec<[f64; 3]> = Vec::new();

        for leaf in &surface_leaves {
            let ckeys = compute_corner_keys(leaf.min_key, leaf.depth, self.max_depth);
            self.ensure_corners(&ckeys)?;
            let vals: [f64; 8] = std::array::from_fn(|i| {
                self.corner_values.get(&ckeys[i]).copied().unwrap_or(1e-10)
            });

            let start = qef_pts.len();
            for &(c0, c1) in CELL_EDGE_CORNERS.iter() {
                if (vals[c0] < 0.0) != (vals[c1] < 0.0) {
                    let denom = vals[c0] - vals[c1];
                    let t = if denom.abs() > 1e-10 {
                        vals[c0] / denom
                    } else {
                        0.5
                    };
                    let p0 = self.world_pos(ckeys[c0].0, ckeys[c0].1, ckeys[c0].2);
                    let p1 = self.world_pos(ckeys[c1].0, ckeys[c1].1, ckeys[c1].2);
                    qef_pts.push([
                        p0[0] + t * (p1[0] - p0[0]),
                        p0[1] + t * (p1[1] - p0[1]),
                        p0[2] + t * (p1[2] - p0[2]),
                    ]);
                }
            }

            let count = qef_pts.len() - start;
            if count > 0 {
                leaf_inputs.push(LeafQEFInput {
                    min_key: leaf.min_key,
                    depth: leaf.depth,
                    start,
                    count,
                    corner_vals: vals,
                });
            }
        }

        if leaf_inputs.is_empty() {
            return Ok(());
        }

        // Pass 2: accurate Hermite normals — one batched (rayon) gradient
        // call at all crossings, with a fine eps so the taps stay INSIDE a
        // chamfer-smooth band instead of straddling it. (`qef.add`
        // normalises, so the raw gradient is fine.) Mirrors the
        // subdivision phase, which already uses the exact gradient.
        let qef_eps = (self.domain_size / 2f64.powi(self.max_depth as i32) * 0.01).max(1e-4);
        let qef_normals = self.gradients(&qef_pts, qef_eps)?;

        // Parallel QEF solve per leaf
        let (domain_origin, domain_size, cell_step) =
            (self.domain_origin, self.domain_size, self.cell_step);
        let results: Vec<((i64, i64, i64), [f64; 3])> = leaf_inputs
            .par_iter()
            .map(|info| {
                let mut qef = QEFSolver::new();
                for j in info.start..info.start + info.count {
                    qef.add(qef_pts[j], qef_normals[j]);
                }

                // Bias toward the mass point a bit more (0.1 -> 0.25): with
                // accurate normals a real sharp edge still resolves, but any
                // under-resolved smooth band leans to a smooth vertex rather
                // than creasing.
                let (mut vertex, _) = qef.solve(0.25);

                // Cell bounds
                let size = node_size(domain_size, info.depth);
                let lo = node_origin(&domain_origin, cell_step, info.min_key);
                let hi = [lo[0] + size, lo[1] + size, lo[2] + size];

                let inside = vertex[0] >= lo[0]
                    && vertex[0] <= hi[0]
                    && vertex[1] >= lo[1]
                    && vertex[1] <= hi[1]
                    && vertex[2] >= lo[2]
                    && vertex[2] <= hi[2];

                if !inside {
                    let c = qef.count.max(1) as f64;
                    vertex = [
                        qef.mass_point[0] / c,
                        qef.mass_point[1] / c,
                        qef.mass_point[2] / c,
                    ];
                }

                for a in 0..3 {
                    vertex[a] = vertex[a].clamp(lo[a], hi[a]);
                }

                // Snap to trilinear SDF=0 surface (3 Newton iterations,
                // zero evaluator calls — uses cached corner values only)
                let inv_size = 1.0 / size.max(1e-20);
                for _ in 0..3 {
                    let u = ((vertex[0] - lo[0]) * inv_size).clamp(0.0, 1.0);
                    let v = ((vertex[1] - lo[1]) * inv_size).clamp(0.0, 1.0);
                    let w = ((vertex[2] - lo[2]) * inv_size).clamp(0.0, 1.0);

                    let sdf = trilinear_value(&info.corner_vals, u, v, w);
                    if sdf.abs() < 1e-8 {
                        break;
                    }

                    let grad = trilinear_gradient(&info.corner_vals, u, v, w, inv_size);
                    let mag_sq = grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2];
                    if mag_sq < 1e-20 {
                        break;
                    }

                    let step = sdf / mag_sq;
                    vertex[0] -= grad[0] * step;
                    vertex[1] -= grad[1] * step;
                    vertex[2] -= grad[2] * step;
                }

                // Re-clamp to cell bounds after projection
                for a in 0..3 {
                    vertex[a] = vertex[a].clamp(lo[a], hi[a]);
                }

                (info.min_key, vertex)
            })
            .collect();

        // Apply results sequentially
        for (min_key, vertex) in results {
            let vi = self.vertices.len();
            self.vertex_map.insert(min_key, vi);
            self.vertices.push(vertex);
        }
        Ok(())
    }

    // ===================================================================
    // Phase 5: Crack-free contouring (Ju et al. 2002)
    // ===================================================================
    //
    // Surface-free pruning. After phase 3.5 every leaf's `has_surface` is
    // exactly "its own 8 corners change sign" (a `false` flag is only ever
    // written with all corners present — `build_node`, `do_subdivide` — and
    // `revalidate_surface_flags` evaluates every missing corner of a `true`
    // leaf before re-testing it), and every internal flag is the OR of its
    // children. A quad needs a sign change on its shared edge, and that edge
    // (`compute_shared_edge_keys`: the overlap of four dyadic cells) is a
    // full edge of the SMALLEST of the four cells, so both endpoints are that
    // leaf's corners and its flag is set. A cell/face/edge call whose
    // participants are all surface-free therefore reaches no quad, assigns
    // no lazy vertex (that only follows a sign change) and its only side
    // effect is lazily caching corner values — per-point deterministic
    // (`evaluate_exact` is batch-independent) and re-evaluated on demand by
    // whoever needs them — so returning early leaves faces, vertices and
    // their order untouched. Mixed calls (a surface leaf beside a coarse
    // surface-free one, the lazy-vertex case) are never pruned. This skips
    // ~96 % of the cell/face/edge recursion (55 M of 57 M edge calls on a
    // 50-prim chain at a 257³ base lattice).

    /// Recursively contour an internal node.
    fn contour_cell(
        &mut self,
        node: &OctreeNode,
        face_indices: &mut Vec<i32>,
        face_sizes: &mut Vec<i32>,
        loop_starts: &mut Vec<i32>,
        loop_start: &mut i32,
    ) -> Result<(), TapeError> {
        // Surface-free subtree: no quad can be emitted inside it (see above).
        if node.children.is_none() || !node.has_surface {
            return Ok(());
        }

        let children = node.children.as_ref().unwrap();

        for c in children.iter().flatten() {
            self.contour_cell(c, face_indices, face_sizes, loop_starts, loop_start)?;
        }

        for &(ca, cb, axis) in CELL_FACE_PAIRS.iter() {
            let child_a = children[ca].as_ref().unwrap();
            let child_b = children[cb].as_ref().unwrap();
            self.contour_face(
                child_a,
                child_b,
                axis,
                face_indices,
                face_sizes,
                loop_starts,
                loop_start,
            )?;
        }

        for &(c0, c1, c2, c3, axis) in CELL_EDGE_GROUPS.iter() {
            let n0 = children[c0].as_ref().unwrap();
            let n1 = children[c1].as_ref().unwrap();
            let n2 = children[c2].as_ref().unwrap();
            let n3 = children[c3].as_ref().unwrap();
            self.contour_edge(
                n0,
                n1,
                n2,
                n3,
                axis,
                face_indices,
                face_sizes,
                loop_starts,
                loop_start,
            )?;
        }
        Ok(())
    }

    /// Process a face between nodes n0 (lower) and n1 (higher) along `axis`.
    fn contour_face(
        &mut self,
        n0: &OctreeNode,
        n1: &OctreeNode,
        axis: usize,
        face_indices: &mut Vec<i32>,
        face_sizes: &mut Vec<i32>,
        loop_starts: &mut Vec<i32>,
        loop_start: &mut i32,
    ) -> Result<(), TapeError> {
        if n0.children.is_none() && n1.children.is_none() {
            return Ok(());
        }
        // Neither side holds a sign change: every sub-face and sub-edge
        // group below is built from surface-free leaves (see Phase 5 note).
        if !n0.has_surface && !n1.has_surface {
            return Ok(());
        }

        for &(n0c, n1c) in FACE_SUB_FACES[axis].iter() {
            let sub_n0 = match n0.children.as_deref() {
                Some(children) => children[n0c]
                    .as_ref()
                    .expect("subdivided child slot populated"),
                None => n0,
            };
            let sub_n1 = match n1.children.as_deref() {
                Some(children) => children[n1c]
                    .as_ref()
                    .expect("subdivided child slot populated"),
                None => n1,
            };
            self.contour_face(
                sub_n0,
                sub_n1,
                axis,
                face_indices,
                face_sizes,
                loop_starts,
                loop_start,
            )?;
        }

        let nodes_src: [&OctreeNode; 2] = [n0, n1];
        for &((s0, c0), (s1, c1), (s2, c2), (s3, c3), eaxis) in FACE_SUB_EDGES[axis].iter() {
            let get_sub = |src: usize, ci: usize| -> &OctreeNode {
                match nodes_src[src].children.as_deref() {
                    Some(children) => children[ci]
                        .as_ref()
                        .expect("subdivided child slot populated"),
                    None => nodes_src[src],
                }
            };
            let e0 = get_sub(s0, c0);
            let e1 = get_sub(s1, c1);
            let e2 = get_sub(s2, c2);
            let e3 = get_sub(s3, c3);
            self.contour_edge(
                e0,
                e1,
                e2,
                e3,
                eaxis,
                face_indices,
                face_sizes,
                loop_starts,
                loop_start,
            )?;
        }
        Ok(())
    }

    /// Process an edge shared by 4 nodes.  Emit a quad when all are leaves.
    fn contour_edge(
        &mut self,
        n0: &OctreeNode,
        n1: &OctreeNode,
        n2: &OctreeNode,
        n3: &OctreeNode,
        axis: usize,
        face_indices: &mut Vec<i32>,
        face_sizes: &mut Vec<i32>,
        loop_starts: &mut Vec<i32>,
        loop_start: &mut i32,
    ) -> Result<(), TapeError> {
        // A quad needs its smallest cell to change sign (see Phase 5 note).
        if !(n0.has_surface || n1.has_surface || n2.has_surface || n3.has_surface) {
            return Ok(());
        }

        let all_leaf = n0.is_leaf() && n1.is_leaf() && n2.is_leaf() && n3.is_leaf();

        if all_leaf {
            // Compute shared edge keys from geometry
            let shared_keys = self.compute_shared_edge_keys(n0, n1, n2, n3, axis);
            let (k_lo, k_hi) = match shared_keys {
                Some(pair) => pair,
                None => return Ok(()),
            };

            // Lazy-evaluate missing corner values instead of skipping
            // the face — refinement/balancing may not have populated
            // all keys needed by the contouring phase.
            if !self.corner_values.contains_key(&k_lo) {
                self.eval_corners(&[k_lo])?;
            }
            if !self.corner_values.contains_key(&k_hi) {
                self.eval_corners(&[k_hi])?;
            }
            let v_lo = match self.corner_values.get(&k_lo) {
                Some(&v) => v,
                None => return Ok(()),
            };
            let v_hi = match self.corner_values.get(&k_hi) {
                Some(&v) => v,
                None => return Ok(()),
            };

            if (v_lo < 0.0) == (v_hi < 0.0) {
                return Ok(()); // no sign change
            }

            // Ensure all 4 cells have vertices; coarse cells may lack one
            // when their own corners miss a fine-resolution sign change.
            let nodes = [n0, n1, n2, n3];
            for n in &nodes {
                if self.get_vertex_idx(n.min_key) == -1 {
                    self.assign_lazy_vertex(n, k_lo, k_hi, v_lo, v_hi)?;
                }
            }

            let vi0 = self.get_vertex_idx(n0.min_key);
            let vi1 = self.get_vertex_idx(n1.min_key);
            let vi2 = self.get_vertex_idx(n2.min_key);
            let vi3 = self.get_vertex_idx(n3.min_key);

            if vi0 == -1 || vi1 == -1 || vi2 == -1 || vi3 == -1 {
                return Ok(());
            }

            let mut quad = [vi0, vi1, vi2, vi3];

            // Winding: if lower corner is inside (negative), reverse
            if v_lo < 0.0 {
                quad.reverse();
            }

            // Deduplicate: coarse cells appear multiple times at depth
            // boundaries, producing degenerate quads with repeated vertices.
            let mut unique = [0i32; 4];
            let mut count = 0;
            for &v in &quad {
                if !unique[..count].contains(&v) {
                    unique[count] = v;
                    count += 1;
                }
            }
            if count >= 3 {
                face_indices.extend_from_slice(&unique[..count]);
                loop_starts.push(*loop_start);
                face_sizes.push(count as i32);
                *loop_start += count as i32;
            }
            return Ok(());
        }

        // Not all leaves: subdivide via EDGE_SUB_TABLE
        let lo_sub = EDGE_SUB_TABLE[axis][0];
        let hi_sub = EDGE_SUB_TABLE[axis][1];

        fn get_child(node: &OctreeNode, ci: usize) -> &OctreeNode {
            match node.children.as_deref() {
                Some(children) => children[ci]
                    .as_ref()
                    .expect("subdivided child slot populated"),
                None => node,
            }
        }

        self.contour_edge(
            get_child(n0, lo_sub.0),
            get_child(n1, lo_sub.1),
            get_child(n2, lo_sub.2),
            get_child(n3, lo_sub.3),
            axis,
            face_indices,
            face_sizes,
            loop_starts,
            loop_start,
        )?;
        self.contour_edge(
            get_child(n0, hi_sub.0),
            get_child(n1, hi_sub.1),
            get_child(n2, hi_sub.2),
            get_child(n3, hi_sub.3),
            axis,
            face_indices,
            face_sizes,
            loop_starts,
            loop_start,
        )?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Vertex helpers for contouring
    // -----------------------------------------------------------------------

    /// Vertex index of the leaf at `min_key` — phase 4's QEF vertex or a
    /// lazy one assigned during contouring — or -1.
    #[inline]
    fn get_vertex_idx(&self, min_key: (i64, i64, i64)) -> i32 {
        match self.vertex_map.get(&min_key) {
            Some(&vi) => vi as i32,
            None => -1,
        }
    }

    /// Compute shared edge keys from cell geometry using integer grid math.
    ///
    /// Uses the overlap (intersection) of all 4 cells' extents on each axis.
    /// Works correctly across different depth levels.
    fn compute_shared_edge_keys(
        &self,
        n0: &OctreeNode,
        n1: &OctreeNode,
        n2: &OctreeNode,
        n3: &OctreeNode,
        axis: usize,
    ) -> Option<((i64, i64, i64), (i64, i64, i64))> {
        let a1 = (axis + 1) % 3;
        let a2 = (axis + 2) % 3;
        let nodes = [n0, n1, n2, n3];
        let md = self.max_depth;

        let min_keys: [(i64, i64, i64); 4] = [
            nodes[0].min_key,
            nodes[1].min_key,
            nodes[2].min_key,
            nodes[3].min_key,
        ];
        let steps: [i64; 4] = [
            1i64 << (md - nodes[0].depth()),
            1i64 << (md - nodes[1].depth()),
            1i64 << (md - nodes[2].depth()),
            1i64 << (md - nodes[3].depth()),
        ];

        // Helper to get component of a tuple by axis index
        #[inline]
        fn get_comp(k: (i64, i64, i64), a: usize) -> i64 {
            match a {
                0 => k.0,
                1 => k.1,
                _ => k.2,
            }
        }

        // Single-pass min/max across all 4 nodes for all 3 axes
        let k0 = min_keys[0];
        let s0 = steps[0];
        let mut a1_lo = get_comp(k0, a1);
        let mut a1_hi = a1_lo + s0;
        let mut a2_lo = get_comp(k0, a2);
        let mut a2_hi = a2_lo + s0;
        let mut ax_lo = get_comp(k0, axis);
        let mut ax_hi = ax_lo + s0;
        for i in 1..4 {
            let k = min_keys[i];
            let s = steps[i];
            let c1 = get_comp(k, a1);
            a1_lo = a1_lo.max(c1);
            a1_hi = a1_hi.min(c1 + s);
            let c2 = get_comp(k, a2);
            a2_lo = a2_lo.max(c2);
            a2_hi = a2_hi.min(c2 + s);
            let ca = get_comp(k, axis);
            ax_lo = ax_lo.max(ca);
            ax_hi = ax_hi.min(ca + s);
        }

        if a1_lo > a1_hi || a2_lo > a2_hi || ax_hi <= ax_lo {
            return None;
        }

        let (meet_a1_lo, meet_a2_lo, axis_lo, axis_hi) = (a1_lo, a2_lo, ax_lo, ax_hi);

        let mut k_lo = [0i64; 3];
        let mut k_hi = [0i64; 3];
        k_lo[axis] = axis_lo;
        k_lo[a1] = meet_a1_lo;
        k_lo[a2] = meet_a2_lo;
        k_hi[axis] = axis_hi;
        k_hi[a1] = meet_a1_lo;
        k_hi[a2] = meet_a2_lo;

        Some(((k_lo[0], k_lo[1], k_lo[2]), (k_hi[0], k_hi[1], k_hi[2])))
    }

    /// Compute and assign a vertex for a coarse cell that missed the sign
    /// change in its own corners but is needed for a quad at the boundary.
    ///
    /// Gathers cell-edge crossings with cached trilinear normals. The shared
    /// edge fallback queries an actual field gradient when no crossing exists.
    fn assign_lazy_vertex(
        &mut self,
        node: &OctreeNode,
        k_lo: (i64, i64, i64),
        k_hi: (i64, i64, i64),
        v_lo: f64,
        v_hi: f64,
    ) -> Result<(), TapeError> {
        let min_key = node.min_key;
        if self.vertex_map.contains_key(&min_key) {
            return Ok(());
        }

        let ckeys = compute_corner_keys(node.min_key, node.depth(), self.max_depth);
        self.ensure_corners(&ckeys)?;
        let vals: [f64; 8] =
            std::array::from_fn(|i| self.corner_values.get(&ckeys[i]).copied().unwrap_or(1e-10));
        let size = node_size(self.domain_size, node.depth());
        let inv_size = 1.0 / size;

        // Gather all edge crossings within this cell's corners
        let mut qef = QEFSolver::new();
        for &(c0, c1) in CELL_EDGE_CORNERS.iter() {
            if (vals[c0] < 0.0) != (vals[c1] < 0.0) {
                let denom = vals[c0] - vals[c1];
                let t = if denom.abs() > 1e-10 {
                    vals[c0] / denom
                } else {
                    0.5
                };
                let p0 = self.world_pos(ckeys[c0].0, ckeys[c0].1, ckeys[c0].2);
                let p1 = self.world_pos(ckeys[c1].0, ckeys[c1].1, ckeys[c1].2);
                let crossing = [
                    p0[0] + t * (p1[0] - p0[0]),
                    p0[1] + t * (p1[1] - p0[1]),
                    p0[2] + t * (p1[2] - p0[2]),
                ];

                let off0 = CORNER_OFFSETS[c0];
                let off1 = CORNER_OFFSETS[c1];
                let u = off0.0 as f64 + t * (off1.0 - off0.0) as f64;
                let v = off0.1 as f64 + t * (off1.1 - off0.1) as f64;
                let w = off0.2 as f64 + t * (off1.2 - off0.2) as f64;
                let normal = trilinear_gradient(&vals, u, v, w, inv_size);

                qef.add(crossing, normal);
            }
        }

        // If no crossings found from cell corners, fall back to the shared
        // edge and use the actual SDF gradient for a proper normal (RC2 fix).
        if qef.count == 0 {
            let denom = v_lo - v_hi;
            let t = if denom.abs() > 1e-10 {
                v_lo / denom
            } else {
                0.5
            };
            let p0 = self.world_pos(k_lo.0, k_lo.1, k_lo.2);
            let p1 = self.world_pos(k_hi.0, k_hi.1, k_hi.2);
            let crossing = [
                p0[0] + t * (p1[0] - p0[0]),
                p0[1] + t * (p1[1] - p0[1]),
                p0[2] + t * (p1[2] - p0[2]),
            ];
            // Use actual SDF gradient for a proper normal
            let eps = (size * 0.01).max(1e-4);
            let normal = self.gradient_single(crossing, eps)?;
            qef.add(crossing, normal);
        }

        // Same bias bump as the main per-leaf solve (LOD-boundary cells).
        let (mut vertex, _) = qef.solve(0.25);

        // Cell bounds — fall back to mass point if outside
        let lo = node_origin(&self.domain_origin, self.cell_step, min_key);
        let hi = [lo[0] + size, lo[1] + size, lo[2] + size];

        let inside = vertex[0] >= lo[0]
            && vertex[0] <= hi[0]
            && vertex[1] >= lo[1]
            && vertex[1] <= hi[1]
            && vertex[2] >= lo[2]
            && vertex[2] <= hi[2];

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
            vertex[a] = vertex[a].clamp(lo[a], hi[a]);
        }

        let vi = self.vertices.len();
        self.vertex_map.insert(min_key, vi);
        self.vertices.push(vertex);
        Ok(())
    }
}

// ===========================================================================
// Free helper functions (tree traversal with no &self requirement)
// ===========================================================================

/// Collect min-corner-keys of surface leaves at exactly `depth`.
fn collect_leaf_keys_at_depth(node: &OctreeNode, depth: usize, result: &mut Vec<(i64, i64, i64)>) {
    if node.is_leaf() {
        if node.depth() == depth && node.has_surface {
            result.push(node.min_key);
        }
        return;
    }
    if let Some(ref children) = node.children {
        for c in children.iter().flatten() {
            collect_leaf_keys_at_depth(c, depth, result);
        }
    }
}

/// Compact data about a surface leaf, collected in a single tree walk.
/// Corner keys and the world box are computed on demand from `min_key` +
/// `depth`.
struct SurfaceLeafData {
    min_key: (i64, i64, i64),
    depth: usize,
}

/// Collect full data for all surface leaves in a single tree walk.
fn collect_surface_leaf_data(node: &OctreeNode, result: &mut Vec<SurfaceLeafData>) {
    if node.is_leaf() {
        if node.has_surface {
            result.push(SurfaceLeafData {
                min_key: node.min_key,
                depth: node.depth(),
            });
        }
        return;
    }
    if let Some(ref children) = node.children {
        for c in children.iter().flatten() {
            collect_surface_leaf_data(c, result);
        }
    }
}

/// Depth of the leaf whose min-corner key is `k`, for 2:1 balancing.
///
/// Answers exactly what a `FxHashMap<min_key, depth>` over every leaf did,
/// stored as one bit per base cell ("this base cell is still a leaf") plus a
/// map of the leaves below the base. The tree is complete down to the base
/// depth and only ever subdivided further, so a leaf is either an unsplit
/// base cell or deeper; min keys are unique among leaves, so at most one of
/// the two stores can answer.
struct LeafDepthIndex {
    /// Bit `(iz·cells + iy)·cells + ix`: base cell `(ix, iy, iz)` is a leaf.
    base_leaf: Vec<u64>,
    /// Leaves below the base depth: min key → depth.
    deeper: FxHashMap<(i64, i64, i64), usize>,
    base_depth: usize,
    /// `max_depth - base_depth`: key shift of one base cell.
    shift: u32,
    /// Base cells per axis.
    cells: i64,
}

impl LeafDepthIndex {
    fn new(base_depth: usize, max_depth: usize) -> Self {
        let cells = 1i64 << base_depth;
        let total = (cells * cells * cells) as usize;
        Self {
            base_leaf: vec![0u64; total.div_ceil(64)],
            deeper: FxHashMap::default(),
            base_depth,
            shift: (max_depth - base_depth) as u32,
            cells,
        }
    }

    #[inline]
    fn base_bit(&self, k: (i64, i64, i64)) -> Option<usize> {
        let mask = (1i64 << self.shift) - 1;
        if (k.0 | k.1 | k.2) < 0 || ((k.0 | k.1 | k.2) & mask) != 0 {
            return None;
        }
        let (ix, iy, iz) = (k.0 >> self.shift, k.1 >> self.shift, k.2 >> self.shift);
        if ix >= self.cells || iy >= self.cells || iz >= self.cells {
            return None;
        }
        Some(((iz * self.cells + iy) * self.cells + ix) as usize)
    }

    fn insert(&mut self, k: (i64, i64, i64), depth: usize) {
        if depth == self.base_depth {
            let bit = self
                .base_bit(k)
                .expect("a base-depth leaf key is base-aligned and in range");
            self.base_leaf[bit / 64] |= 1u64 << (bit % 64);
        } else {
            self.deeper.insert(k, depth);
        }
    }

    #[inline]
    fn get(&self, k: &(i64, i64, i64)) -> Option<usize> {
        if let Some(&d) = self.deeper.get(k) {
            return Some(d);
        }
        let bit = self.base_bit(*k)?;
        (self.base_leaf[bit / 64] & (1u64 << (bit % 64)) != 0).then_some(self.base_depth)
    }
}

/// One depth-first walk for a balance pass: index every leaf in `index`, and
/// list (in walk order) the leaves at `min_push_depth` or deeper — the only
/// ones whose neighbours can be two or more levels coarser.
fn collect_balance_leaves(
    node: &OctreeNode,
    min_push_depth: usize,
    pushers: &mut Vec<LeafInfo>,
    index: &mut LeafDepthIndex,
) {
    if node.is_leaf() {
        index.insert(node.min_key, node.depth());
        if node.depth() >= min_push_depth {
            pushers.push(LeafInfo {
                min_key: node.min_key,
                depth: node.depth(),
            });
        }
        return;
    }
    if let Some(ref children) = node.children {
        for c in children.iter().flatten() {
            collect_balance_leaves(c, min_push_depth, pushers, index);
        }
    }
}

/// Refinement 2A's candidates at `depth`: surface-free leaves at exactly
/// `depth` that share a face with a surface leaf (`surface`, at `depth`),
/// deduplicated and sorted into the tree's depth-first order.
///
/// That order is what the full scan this replaces walked
/// (`children.iter()` over `CHILD_OFFSETS`, child index
/// `x | y << 1 | z << 2`): two distinct nodes of one depth are visited in
/// the lexicographic order of their root paths, i.e. by the highest
/// key bit in which they differ, z before y before x at equal bit — Morton
/// order, `morton_cmp`.
fn blank_candidates(
    root: &OctreeNode,
    surface: &[(i64, i64, i64)],
    surface_set: &FxHashSet<(i64, i64, i64)>,
    depth: usize,
    max_depth: usize,
) -> Vec<(i64, i64, i64)> {
    let step = 1i64 << (max_depth - depth);
    let mut out = Vec::with_capacity(surface.len() * 6);
    for &s in surface {
        for axis in 0..3 {
            for dir in [-step, step] {
                let k = offset_key(s, axis, dir);
                if !surface_set.contains(&k) && is_leaf_at(root, k, depth, max_depth) {
                    out.push(k);
                }
            }
        }
    }
    out.sort_unstable_by(|a, b| morton_cmp(*a, *b));
    out.dedup();
    out
}

/// Depth-first (Morton) order of two non-negative keys: the dimension
/// holding the highest differing bit decides; at the same bit z outranks y
/// outranks x, matching the child index `x | y << 1 | z << 2`.
fn morton_cmp(a: (i64, i64, i64), b: (i64, i64, i64)) -> std::cmp::Ordering {
    // `msb(p) < msb(q)` without counting bits.
    let msb_less = |p: u64, q: u64| p < q && p < (p ^ q);
    let (dx, dy, dz) = ((a.0 ^ b.0) as u64, (a.1 ^ b.1) as u64, (a.2 ^ b.2) as u64);
    let (mut axis, mut top) = (2, dz);
    if msb_less(top, dy) {
        axis = 1;
        top = dy;
    }
    if msb_less(top, dx) {
        axis = 0;
    }
    match axis {
        0 => a.0.cmp(&b.0),
        1 => a.1.cmp(&b.1),
        _ => a.2.cmp(&b.2),
    }
}

/// True if the node at `key` (aligned to `depth`) exists and is a leaf of
/// exactly that depth — not inside a coarser leaf, not subdivided, not
/// outside the domain.
fn is_leaf_at(root: &OctreeNode, key: (i64, i64, i64), depth: usize, max_depth: usize) -> bool {
    let n = 1i64 << max_depth;
    if key.0 < 0 || key.1 < 0 || key.2 < 0 || key.0 >= n || key.1 >= n || key.2 >= n {
        return false;
    }
    let mut node = root;
    while node.depth() < depth {
        let Some(children) = node.children.as_deref() else {
            return false; // `key` lies inside a coarser leaf
        };
        let half = 1i64 << (max_depth - node.depth() - 1);
        let ok = node.min_key;
        let ci = usize::from(key.0 >= ok.0 + half)
            | usize::from(key.1 >= ok.1 + half) << 1
            | usize::from(key.2 >= ok.2 + half) << 2;
        node = children[ci]
            .as_ref()
            .expect("subdivided child slot populated");
    }
    node.is_leaf() && node.min_key == key
}

/// Offset a grid key along an axis.
#[inline]
fn offset_key(k: (i64, i64, i64), axis: usize, delta: i64) -> (i64, i64, i64) {
    match axis {
        0 => (k.0 + delta, k.1, k.2),
        1 => (k.0, k.1 + delta, k.2),
        _ => (k.0, k.1, k.2 + delta),
    }
}

/// Revalidate surface flags: clear `has_surface` on leaves that have
/// no actual sign change (all corners evaluated and same sign).
fn revalidate_leaf_surface_flags(
    node: &mut OctreeNode,
    max_depth: usize,
    corner_values: &CornerStore,
) {
    if node.is_leaf() {
        if node.has_surface {
            let ckeys = compute_corner_keys(node.min_key, node.depth(), max_depth);
            let mut sign_mask = 0u8;
            let mut all_present = true;
            for (i, ck) in ckeys.iter().enumerate() {
                match corner_values.get(ck) {
                    Some(&v) => {
                        if v < 0.0 {
                            sign_mask |= 1 << i;
                        }
                    }
                    None => {
                        all_present = false;
                    }
                }
            }
            if all_present {
                node.has_surface = sign_mask != 0 && sign_mask != 0xFF;
            }
        }
        return;
    }
    let mut any_surface = false;
    if let Some(ref mut children) = node.children {
        for ref mut c in children.iter_mut().flatten() {
            revalidate_leaf_surface_flags(c, max_depth, corner_values);
            if c.has_surface {
                any_surface = true;
            }
        }
    }
    node.has_surface = any_surface;
}

/// Find and subdivide a leaf node in-place, identified by its min-corner key
/// at the given depth.
fn subdivide_leaf_in_tree(
    node: &mut OctreeNode,
    target_key: (i64, i64, i64),
    target_depth: usize,
    max_depth: usize,
    corner_values: &CornerStore,
) {
    if node.is_leaf() {
        if node.depth() == target_depth && node.min_key == target_key {
            do_subdivide(node, max_depth, corner_values);
        }
        return;
    }
    // Navigate to correct child
    let ok = node.min_key;
    let half = 1i64 << (max_depth - node.depth() - 1);
    let mut ci = 0usize;
    if target_key.0 >= ok.0 + half {
        ci |= 1;
    }
    if target_key.1 >= ok.1 + half {
        ci |= 2;
    }
    if target_key.2 >= ok.2 + half {
        ci |= 4;
    }
    if let Some(ref mut children) = node.children {
        if let Some(ref mut child) = children[ci] {
            subdivide_leaf_in_tree(child, target_key, target_depth, max_depth, corner_values);
        }
    }
}

/// Actually subdivide a leaf into 8 children.
fn do_subdivide(node: &mut OctreeNode, max_depth: usize, corner_values: &CornerStore) {
    let ok = node.min_key;
    let child_depth = node.depth() + 1;
    let child_step = 1i64 << (max_depth - child_depth);

    let mut children: [Option<OctreeNode>; 8] = Default::default();
    let mut any_surface = false;

    for ci in 0..8 {
        let (dx, dy, dz) = CHILD_OFFSETS[ci];
        let ck = (
            ok.0 + dx * child_step,
            ok.1 + dy * child_step,
            ok.2 + dz * child_step,
        );
        let mut child = OctreeNode::new(ck, child_depth);

        // Compute corner keys on demand for sign change check
        let ckeys = compute_corner_keys(ck, child_depth, max_depth);

        // Check sign change via bitmask (same as has_sign_change).
        // Skip corners not yet evaluated — if any corner is missing
        // we conservatively mark the child as having surface so it
        // isn't silently discarded.
        let mut sign_mask = 0u8;
        let mut all_present = true;
        for (i, ck) in ckeys.iter().enumerate() {
            match corner_values.get(ck) {
                Some(&v) => {
                    if v < 0.0 {
                        sign_mask |= 1 << i;
                    }
                }
                None => {
                    all_present = false;
                }
            }
        }
        let has_surface = if all_present {
            sign_mask != 0 && sign_mask != 0xFF
        } else {
            true // conservatively assume surface if data incomplete
        };
        child.has_surface = has_surface;
        if has_surface {
            any_surface = true;
        }
        children[ci] = Some(child);
    }

    node.has_surface = any_surface;
    node.children = Some(Box::new(children));
}

// ---------------------------------------------------------------------------
// Trilinear helpers
// ---------------------------------------------------------------------------

/// Compute gradient of trilinear interpolation at parametric (u,v,w) in [0,1]^3.
///
/// Corner values `vals[i]` correspond to `CORNER_OFFSETS[i]`:
///   0=(0,0,0), 1=(1,0,0), 2=(0,1,0), 3=(1,1,0),
///   4=(0,0,1), 5=(1,0,1), 6=(0,1,1), 7=(1,1,1).
///
/// Returns the gradient scaled by `inv_size` (= 1 / cell_size) to convert
/// from parametric to world-space units.
#[inline]
fn trilinear_gradient(vals: &[f64; 8], u: f64, v: f64, w: f64, inv_size: f64) -> [f64; 3] {
    let ou = 1.0 - u;
    let ov = 1.0 - v;
    let ow = 1.0 - w;

    [
        (ov * ow * (vals[1] - vals[0])
            + v * ow * (vals[3] - vals[2])
            + ov * w * (vals[5] - vals[4])
            + v * w * (vals[7] - vals[6]))
            * inv_size,
        (ou * ow * (vals[2] - vals[0])
            + u * ow * (vals[3] - vals[1])
            + ou * w * (vals[6] - vals[4])
            + u * w * (vals[7] - vals[5]))
            * inv_size,
        (ou * ov * (vals[4] - vals[0])
            + u * ov * (vals[5] - vals[1])
            + ou * v * (vals[6] - vals[2])
            + u * v * (vals[7] - vals[3]))
            * inv_size,
    ]
}
