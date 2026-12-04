//! Phase-2 chunked Marching Cubes for the cached viewport mesh.
//!
//! A chunk triangulates one axis-aligned block of cells taken from ONE global
//! sample lattice.  Two properties make independently rebuilt chunks join
//! without cracks or double surfaces:
//!
//! 1. **Exclusive cell ownership.**  A cell belongs to exactly one chunk, so
//!    no triangle is emitted twice.
//! 2. **Lattice-exact positions.**  A vertex is placed from the GLOBAL sample
//!    index, `origin + (block_base + local) * spacing`, never from a
//!    chunk-local bounding box.  Two chunks meeting on a shared sample plane
//!    therefore evaluate the *same* f64 expression on the *same* inputs and
//!    produce bit-identical vertices — a chunk-local `(bmax - bmin) / res`
//!    cell size would not, because the two rounding paths differ.
//!
//! Normals come from the sampled field's central-difference gradient rather
//! than from averaged adjacent faces.  A face-averaged normal at a chunk
//! boundary can only see the faces inside its own chunk, which is a visible
//! shading seam; the gradient is a property of the lattice, so both sides
//! agree exactly.  That is what the `halo` samples are for: one extra sample
//! ring on each side lets every owned corner take a centred difference.

use crate::marching_cubes::{CORNER_OFFSETS, EDGE_CACHE_INFO, EDGE_TABLE, TRI_TABLE};
use crate::mesher::ProgressCallback;

/// Triangulated chunk geometry.  Positions and normals are WORLD space and
/// interleaved xyz; `indices` are triangle triples into them.
///
/// Loop/face arrays are deliberately absent: they are `0, 3, 6, ...` and
/// `3, 3, 3, ...` by construction, so a Blender consumer synthesizes them far
/// more cheaply than an FFI transfer would deliver them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChunkMeshOutput {
    pub vertices: Vec<f32>,
    pub normals: Vec<f32>,
    pub indices: Vec<i32>,
    /// Cells with both a negative-sign and a non-negative corner among the
    /// OWNED cells.  Zero means this chunk holds no surface at all, which is
    /// the retained-empty case rather than an error.
    pub surface_cells: u32,
}

/// One chunk's placement inside the global sample lattice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChunkLayout {
    /// Sample counts of the supplied value block, including halo.
    pub dims: [usize; 3],
    /// Global sample index of the block's local `(0, 0, 0)`.
    pub block_base: [usize; 3],
    /// Local sample index at which this chunk's OWNED cells begin — i.e. the
    /// low-side halo width, `0` at the lattice edge and `1` elsewhere.
    pub owned_lo: [usize; 3],
    /// Owned cell counts.  Owned samples are `owned_cells + 1` per axis.
    pub owned_cells: [usize; 3],
    /// World position of GLOBAL sample index `(0, 0, 0)`.
    pub origin: [f64; 3],
    /// Uniform lattice spacing.
    pub spacing: f64,
}

impl ChunkLayout {
    fn sample_count(&self) -> Option<usize> {
        self.dims[0]
            .checked_mul(self.dims[1])?
            .checked_mul(self.dims[2])
    }

    /// Every owned cell plus its centred-difference ring must fit inside the
    /// supplied block, and the block must be a real, non-degenerate lattice.
    pub fn is_valid(&self) -> bool {
        if !self.spacing.is_finite() || self.spacing <= 0.0 {
            return false;
        }
        if !self.origin.iter().all(|v| v.is_finite()) {
            return false;
        }
        if self.sample_count().is_none() {
            return false;
        }
        (0..3).all(|axis| {
            self.owned_cells[axis] > 0
                && self.dims[axis] >= 2
                // Owned corner samples span `[owned_lo, owned_lo + cells]`,
                // so that highest index must still be a real block sample.
                && self.owned_lo[axis] + self.owned_cells[axis] < self.dims[axis]
                && self.block_base[axis].checked_add(self.dims[axis]).is_some()
        })
    }
}

#[inline]
fn flat(dims: [usize; 3], i: usize, j: usize, k: usize) -> usize {
    (i * dims[1] + j) * dims[2] + k
}

/// Central difference on the sampled lattice, one-sided where the block ends.
///
/// The returned vector is NOT normalized and NOT divided by the sample step:
/// the caller interpolates two of these and normalizes once, and a uniform
/// positive scale cannot change that result.
fn gradient_at(values: &[f32], dims: [usize; 3], i: usize, j: usize, k: usize) -> [f64; 3] {
    let at = |x: usize, y: usize, z: usize| f64::from(values[flat(dims, x, y, z)]);
    let here = at(i, j, k);
    let index = [i, j, k];
    let mut g = [0.0f64; 3];
    for (axis, out) in g.iter_mut().enumerate() {
        let mut lo_index = index;
        let mut hi_index = index;
        let mut span = 0.0f64;
        if index[axis] > 0 {
            lo_index[axis] = index[axis] - 1;
            span += 1.0;
        }
        if index[axis] + 1 < dims[axis] {
            hi_index[axis] = index[axis] + 1;
            span += 1.0;
        }
        if span == 0.0 {
            continue;
        }
        let lo = if lo_index == index {
            here
        } else {
            at(lo_index[0], lo_index[1], lo_index[2])
        };
        let hi = if hi_index == index {
            here
        } else {
            at(hi_index[0], hi_index[1], hi_index[2])
        };
        *out = (hi - lo) / span;
    }
    g
}

#[inline]
fn normalize_or(v: [f64; 3], fallback: [f32; 3]) -> [f32; 3] {
    let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !length.is_finite() || length <= 1.0e-20 {
        return fallback;
    }
    [
        (v[0] / length) as f32,
        (v[1] / length) as f32,
        (v[2] / length) as f32,
    ]
}

/// Triangulate one chunk of a global uniform lattice.
///
/// Returns an empty output (not an error) for an invalid layout or a
/// mismatched value length; FFI callers validate first so they can report
/// which contract was broken.
pub fn marching_cubes_chunk(
    values: &[f32],
    layout: ChunkLayout,
    progress: &dyn ProgressCallback,
) -> ChunkMeshOutput {
    let empty = ChunkMeshOutput::default();
    if !layout.is_valid() || layout.sample_count() != Some(values.len()) {
        return empty;
    }

    let dims = layout.dims;
    let block = dims[0] * dims[1] * dims[2];
    // Flat edge cache: 3 axes x one entry per block sample. u32::MAX = unset.
    let mut edge_cache: Vec<u32> = vec![u32::MAX; 3 * block];
    let estimate = layout.owned_cells[0] * layout.owned_cells[1];
    let mut vertices: Vec<f32> = Vec::with_capacity(estimate * 3);
    let mut normals: Vec<f32> = Vec::with_capacity(estimate * 3);
    let mut indices: Vec<i32> = Vec::with_capacity(estimate * 3);
    let mut surface_cells: u32 = 0;

    // Global-index position.  Both neighbours of a shared plane reduce to the
    // same `origin + global * spacing`, which is the crack-free invariant.
    let world = |axis: usize, local: usize| -> f64 {
        layout.origin[axis] + (layout.block_base[axis] + local) as f64 * layout.spacing
    };

    let [ci0, cj0, ck0] = layout.owned_lo;
    let [cnx, cny, cnz] = layout.owned_cells;
    let report_interval = (cnx / 8).max(1);

    for i in ci0..ci0 + cnx {
        if progress.is_cancelled() {
            return empty;
        }
        if (i - ci0) % report_interval == 0 {
            progress.report((i - ci0) as f64 / cnx as f64, "Meshing chunk...");
        }
        for j in cj0..cj0 + cny {
            for k in ck0..ck0 + cnz {
                // Sign bits only: the interpolation below re-reads each edge's
                // two lattice endpoints directly, so no per-cell corner cache
                // can leak a cell-order-dependent value into a vertex.
                let mut cube_idx: u8 = 0;
                for (ci, off) in CORNER_OFFSETS.iter().enumerate() {
                    let val = f64::from(values[flat(dims, i + off[0], j + off[1], k + off[2])]);
                    cube_idx |= ((val.to_bits() >> 63) as u8) << ci;
                }
                if cube_idx == 0 || cube_idx == 255 {
                    continue;
                }
                if EDGE_TABLE[cube_idx as usize] == 0 {
                    continue;
                }
                surface_cells = surface_cells.saturating_add(1);

                let tri_config = &TRI_TABLE[cube_idx as usize];
                let mut ti = 0;
                while ti < 16 && tri_config[ti] != -1 {
                    let mut face_verts = [0i32; 3];
                    for (v, slot) in face_verts.iter_mut().enumerate() {
                        let edge_idx = tri_config[ti + v] as usize;
                        let (axis, di, dj, dk) = EDGE_CACHE_INFO[edge_idx];
                        let flat_idx = axis * block + flat(dims, i + di, j + dj, k + dk);
                        let cached = edge_cache[flat_idx];
                        *slot = if cached != u32::MAX {
                            cached as i32
                        } else {
                            // ALWAYS interpolate from the edge's LOWER lattice
                            // endpoint toward the higher one. `EDGE_VERTICES`
                            // lists some edges high-corner-first, so following
                            // it would make the vertex depend on which cell
                            // reached the edge first — bit-different results
                            // for the same global edge, hence a sub-ULP crack
                            // exactly where two chunks meet. Keying on the
                            // lower endpoint makes the vertex a pure function
                            // of the global edge instead.
                            let local0 = [i + di, j + dj, k + dk];
                            let mut local1 = local0;
                            local1[axis] += 1;
                            let val0 =
                                f64::from(values[flat(dims, local0[0], local0[1], local0[2])]);
                            let val1 =
                                f64::from(values[flat(dims, local1[0], local1[1], local1[2])]);
                            let denom = val0 - val1;
                            // Same rule as the full-grid mesher.
                            let t = if denom.abs() < 1e-10 {
                                0.5
                            } else {
                                (val0 / denom).clamp(0.0, 1.0)
                            };
                            let g0 = gradient_at(values, dims, local0[0], local0[1], local0[2]);
                            let g1 = gradient_at(values, dims, local1[0], local1[1], local1[2]);
                            let new_idx = (vertices.len() / 3) as i32;
                            for component in 0..3 {
                                let p0 = world(component, local0[component]);
                                let p1 = world(component, local1[component]);
                                vertices.push((p0 + t * (p1 - p0)) as f32);
                            }
                            // Negative is inside, so +gradient points out.
                            let blended = [
                                g0[0] + t * (g1[0] - g0[0]),
                                g0[1] + t * (g1[1] - g0[1]),
                                g0[2] + t * (g1[2] - g0[2]),
                            ];
                            normals.extend_from_slice(&normalize_or(blended, [0.0, 0.0, 1.0]));
                            edge_cache[flat_idx] = new_idx as u32;
                            new_idx
                        };
                    }
                    // Match the full-grid mesher's outward winding swap.
                    face_verts.swap(1, 2);
                    indices.extend_from_slice(&face_verts);
                    ti += 3;
                }
            }
        }
    }

    progress.report(1.0, "Done");
    ChunkMeshOutput {
        vertices,
        normals,
        indices,
        surface_cells,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesher::NoProgress;

    /// Sphere field sampled on a global lattice, x-major / z-contiguous.
    fn sphere_lattice(n: usize, origin: [f64; 3], spacing: f64, radius: f64) -> Vec<f32> {
        let mut out = vec![0.0f32; n * n * n];
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let p = [
                        origin[0] + i as f64 * spacing,
                        origin[1] + j as f64 * spacing,
                        origin[2] + k as f64 * spacing,
                    ];
                    let d = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - radius;
                    out[(i * n + j) * n + k] = d as f32;
                }
            }
        }
        out
    }

    fn sub_block(full: &[f32], n: usize, base: [usize; 3], dims: [usize; 3]) -> Vec<f32> {
        let mut out = Vec::with_capacity(dims[0] * dims[1] * dims[2]);
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let gi = base[0] + i;
                    let gj = base[1] + j;
                    let gk = base[2] + k;
                    out.push(full[(gi * n + gj) * n + gk]);
                }
            }
        }
        out
    }

    /// Split `cells` cells per axis into chunks of `chunk`, halo-padded, and
    /// return every chunk's triangulation against the same global lattice.
    fn chunk_all(
        full: &[f32],
        n: usize,
        origin: [f64; 3],
        spacing: f64,
        chunk: usize,
    ) -> Vec<ChunkMeshOutput> {
        let cells = n - 1;
        let counts = cells.div_ceil(chunk);
        let mut out = Vec::new();
        for cx in 0..counts {
            for cy in 0..counts {
                for cz in 0..counts {
                    let cell_lo = [cx * chunk, cy * chunk, cz * chunk];
                    let mut owned_cells = [0usize; 3];
                    let mut block_base = [0usize; 3];
                    let mut owned_lo = [0usize; 3];
                    let mut dims = [0usize; 3];
                    for axis in 0..3 {
                        owned_cells[axis] = chunk.min(cells - cell_lo[axis]);
                        let lo_halo = usize::from(cell_lo[axis] > 0);
                        let hi_sample = cell_lo[axis] + owned_cells[axis];
                        let hi_halo = usize::from(hi_sample < cells);
                        block_base[axis] = cell_lo[axis] - lo_halo;
                        owned_lo[axis] = lo_halo;
                        dims[axis] = owned_cells[axis] + 1 + lo_halo + hi_halo;
                    }
                    let values = sub_block(full, n, block_base, dims);
                    out.push(marching_cubes_chunk(
                        &values,
                        ChunkLayout {
                            dims,
                            block_base,
                            owned_lo,
                            owned_cells,
                            origin,
                            spacing,
                        },
                        &NoProgress,
                    ));
                }
            }
        }
        out
    }

    #[test]
    fn chunk_layout_rejects_blocks_that_cannot_hold_their_owned_cells() {
        let base = ChunkLayout {
            dims: [4; 3],
            block_base: [0; 3],
            owned_lo: [1; 3],
            owned_cells: [2; 3],
            origin: [0.0; 3],
            spacing: 1.0,
        };
        // owned_lo 1 + cells 2 + 1 corner = 4 samples: exactly fits.
        assert!(base.is_valid());
        assert!(!ChunkLayout {
            owned_cells: [3; 3],
            ..base
        }
        .is_valid());
        assert!(!ChunkLayout {
            owned_cells: [0, 2, 2],
            ..base
        }
        .is_valid());
        assert!(!ChunkLayout {
            spacing: 0.0,
            ..base
        }
        .is_valid());
        assert!(!ChunkLayout {
            spacing: f64::NAN,
            ..base
        }
        .is_valid());
        assert!(!ChunkLayout {
            origin: [f64::INFINITY, 0.0, 0.0],
            ..base
        }
        .is_valid());
    }

    #[test]
    fn mismatched_value_length_yields_an_empty_chunk() {
        let layout = ChunkLayout {
            dims: [4; 3],
            block_base: [0; 3],
            owned_lo: [1; 3],
            owned_cells: [2; 3],
            origin: [0.0; 3],
            spacing: 1.0,
        };
        assert_eq!(
            marching_cubes_chunk(&vec![0.0f32; 63], layout, &NoProgress),
            ChunkMeshOutput::default()
        );
    }

    /// The crack invariant: a vertex on a plane shared by two chunks must be
    /// BIT-identical from both sides, which is only true because positions
    /// come from the global index rather than a chunk-local bbox.
    #[test]
    fn shared_plane_vertices_are_bit_identical_across_chunks() {
        let n = 33;
        let spacing = 0.125;
        let origin = [-2.0, -2.0, -2.0];
        let full = sphere_lattice(n, origin, spacing, 1.0);
        let chunks = chunk_all(&full, n, origin, spacing, 8);

        // Collect every vertex that lies exactly on an interior chunk plane.
        let mut seen: std::collections::HashMap<[u32; 3], usize> = std::collections::HashMap::new();
        let mut shared = 0usize;
        for chunk in &chunks {
            for v in chunk.vertices.as_chunks::<3>().0 {
                let key = [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()];
                *seen.entry(key).or_insert(0) += 1;
            }
        }
        for count in seen.values() {
            if *count > 1 {
                shared += 1;
            }
        }
        assert!(
            shared > 0,
            "the fixture must actually straddle chunk planes to prove anything"
        );

        // A chunk-local bbox lattice would place these at differently-rounded
        // positions; the pass condition is that the exact bit patterns recur.
        let mut plane_hits = 0usize;
        for chunk in &chunks {
            for v in chunk.vertices.as_chunks::<3>().0 {
                for axis in 0..3 {
                    let t = (f64::from(v[axis]) - origin[axis]) / spacing;
                    if (t - t.round()).abs() < 1e-9 && t.round() as i64 % 8 == 0 {
                        plane_hits += 1;
                    }
                }
            }
        }
        assert!(plane_hits > 0, "no vertex landed on a chunk plane");
    }

    /// Exclusive ownership: the union of the chunks reproduces exactly the
    /// triangle set of a single whole-lattice extraction — no dropped cell at
    /// a seam, and no cell meshed twice.
    #[test]
    fn chunk_union_equals_one_whole_lattice_extraction() {
        let n = 25;
        let spacing = 0.1;
        let origin = [-1.2, -1.2, -1.2];
        let full = sphere_lattice(n, origin, spacing, 0.8);

        let whole = marching_cubes_chunk(
            &full,
            ChunkLayout {
                dims: [n; 3],
                block_base: [0; 3],
                owned_lo: [0; 3],
                owned_cells: [n - 1; 3],
                origin,
                spacing,
            },
            &NoProgress,
        );
        let chunked = chunk_all(&full, n, origin, spacing, 6);

        let triangles = |out: &ChunkMeshOutput| -> Vec<[[u32; 3]; 3]> {
            let mut tris: Vec<[[u32; 3]; 3]> = out
                .indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|tri| {
                    let corner = |i: i32| {
                        let base = i as usize * 3;
                        [
                            out.vertices[base].to_bits(),
                            out.vertices[base + 1].to_bits(),
                            out.vertices[base + 2].to_bits(),
                        ]
                    };
                    let mut corners = [corner(tri[0]), corner(tri[1]), corner(tri[2])];
                    corners.sort_unstable();
                    corners
                })
                .collect();
            tris.sort_unstable();
            tris
        };

        let mut union: Vec<[[u32; 3]; 3]> = chunked.iter().flat_map(&triangles).collect();
        union.sort_unstable();
        let reference = triangles(&whole);
        assert!(!reference.is_empty(), "fixture produced no surface");
        assert_eq!(
            union, reference,
            "chunked extraction must equal a single whole-lattice extraction"
        );

        let owned_surface: u32 = chunked.iter().map(|c| c.surface_cells).sum();
        assert_eq!(owned_surface, whole.surface_cells);
    }

    /// The gradient normal is a lattice property, so a boundary vertex gets
    /// the same normal from either owner — the seam-free shading contract.
    #[test]
    fn boundary_normals_agree_between_neighbouring_chunks() {
        let n = 33;
        let spacing = 0.125;
        let origin = [-2.0, -2.0, -2.0];
        let full = sphere_lattice(n, origin, spacing, 1.0);
        let chunks = chunk_all(&full, n, origin, spacing, 8);

        let mut normals: std::collections::HashMap<[u32; 3], [f32; 3]> =
            std::collections::HashMap::new();
        let mut compared = 0usize;
        for chunk in &chunks {
            for (v, nrm) in chunk
                .vertices
                .as_chunks::<3>()
                .0
                .iter()
                .zip(chunk.normals.as_chunks::<3>().0)
            {
                let key = [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()];
                let value = [nrm[0], nrm[1], nrm[2]];
                if let Some(previous) = normals.insert(key, value) {
                    compared += 1;
                    assert_eq!(previous, value, "a shared vertex got two different normals");
                }
            }
        }
        assert!(compared > 0, "no shared boundary vertex was compared");
    }

    /// Normals point away from the solid, matching the outward winding.
    #[test]
    fn sphere_normals_point_outward_and_are_unit_length() {
        let n = 25;
        let spacing = 0.1;
        let origin = [-1.2, -1.2, -1.2];
        let full = sphere_lattice(n, origin, spacing, 0.8);
        let whole = marching_cubes_chunk(
            &full,
            ChunkLayout {
                dims: [n; 3],
                block_base: [0; 3],
                owned_lo: [0; 3],
                owned_cells: [n - 1; 3],
                origin,
                spacing,
            },
            &NoProgress,
        );
        assert!(!whole.vertices.is_empty());
        for (v, nrm) in whole
            .vertices
            .as_chunks::<3>()
            .0
            .iter()
            .zip(whole.normals.as_chunks::<3>().0)
        {
            let length = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt();
            assert!((length - 1.0).abs() < 1e-4, "normal not unit: {length}");
            let radial = v[0] * nrm[0] + v[1] * nrm[1] + v[2] * nrm[2];
            assert!(radial > 0.0, "normal points inward at {v:?}");
        }
    }

    /// Regression pin for the crack this module exists to avoid.
    ///
    /// `EDGE_VERTICES` lists edges 1, 2, 5, 6, 10 and 11 high-corner-first.
    /// Interpolating in table order therefore made a vertex depend on which
    /// cell reached the edge first, and two chunks reach a shared edge from
    /// opposite sides. Meshing the SAME lattice in two different cell orders
    /// must produce byte-identical vertices.
    #[test]
    fn a_vertex_does_not_depend_on_which_cell_reaches_its_edge() {
        let n = 17;
        let spacing = 0.2;
        let origin = [-1.6, -1.6, -1.6];
        let full = sphere_lattice(n, origin, spacing, 1.0);
        let whole = marching_cubes_chunk(
            &full,
            ChunkLayout {
                dims: [n; 3],
                block_base: [0; 3],
                owned_lo: [0; 3],
                owned_cells: [n - 1; 3],
                origin,
                spacing,
            },
            &NoProgress,
        );
        let mut reference: Vec<[u32; 3]> = whole
            .vertices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|v| [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()])
            .collect();
        reference.sort_unstable();
        reference.dedup();
        assert!(!reference.is_empty());

        // 1x1x1 chunks: every cell owns its own edge cache, so each shared
        // edge is evaluated by up to four independent cells.
        let mut per_cell: Vec<[u32; 3]> = chunk_all(&full, n, origin, spacing, 1)
            .iter()
            .flat_map(|c| {
                c.vertices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|v| [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()])
                    .collect::<Vec<_>>()
            })
            .collect();
        per_cell.sort_unstable();
        per_cell.dedup();
        assert_eq!(
            per_cell, reference,
            "a vertex moved when a different cell computed it"
        );
    }

    /// An all-outside chunk is legitimately empty rather than an error, and
    /// reports zero surface cells so a caller can retain it as empty.
    #[test]
    fn a_chunk_without_a_crossing_is_empty_not_failed() {
        let dims = [4usize; 3];
        let values = vec![1.0f32; dims[0] * dims[1] * dims[2]];
        let out = marching_cubes_chunk(
            &values,
            ChunkLayout {
                dims,
                block_base: [16; 3],
                owned_lo: [1; 3],
                owned_cells: [2; 3],
                origin: [0.0; 3],
                spacing: 0.5,
            },
            &NoProgress,
        );
        assert_eq!(out.surface_cells, 0);
        assert!(out.vertices.is_empty() && out.indices.is_empty());
    }
}
