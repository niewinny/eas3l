//! Mesh → SDF baking: turn an arbitrary triangle mesh into a signed
//! distance grid (`MeshSdfGrid`) that the evaluator (and later the GPU
//! marcher) samples trilinearly like any other SDF leaf.
//!
//! Design:
//!
//! - **Unsigned distance** = exact closest-point-on-triangle through a
//!   dedicated triangle BVH (best-first traversal, node AABB pruning).
//! - **Sign** = generalized winding number, accelerated Barill-2018 style:
//!   each BVH node carries a first-order dipole (area-weighted normal +
//!   area centroid); far nodes evaluate the dipole, near nodes recurse to
//!   exact per-triangle solid angles (Van Oosterom–Strackee). `w > 0.5` is
//!   inside. Robust to holes and self-intersections; a *uniformly* flipped
//!   mesh is fixed up front by a signed-volume pre-pass, and *mixed*
//!   orientation is reported through `winding_confidence` instead of
//!   silently baking garbage.
//! - **Sampling convention** matches the GPU brick sampler
//!   (`brick_sampler.wgsl::sampleBrickFine`): values live at CELL CENTERS,
//!   continuous voxel coords are `(p - origin) / spacing - 0.5`, and the
//!   future WGSL twin must be a line-for-line port of [`MeshSdfGrid::sample`]
//!   so vm_parity can hold it to the shared 1e-5 tolerance.
//! - Outside the grid the sample is a CONSERVATIVE lower bound
//!   (`max(dist_to_safe_box, border - dist)`), never an overshoot — sphere
//!   tracing stays sound in the far field.
//!
//! Everything is f64 internally (evaluator precision). The baked samples are
//! CARRIED as f32 — [`MeshSdfGrid::data`], one f32 per cell on the host — but
//! their VALUES are binary16: [`MeshSdfGrid::new`] quantizes every sample
//! through `eas3l_schema::grid_f16`, the same rule the GPU mesh-grid pool packs
//! with (`chis3l_renderer::mesh_grid_pool`, `BYTES_PER_SAMPLE = 2`, f16 pairs). That
//! pool has no format choice — it is f16 unconditionally; the env/adapter
//! gated `pool_f16` in `chis3l_renderer::context` is the BRICK texture pool, a
//! different pool. So host and pool disagree about BYTES per sample (4 vs 2)
//! and agree exactly about the numbers, which is what keeps CPU/GPU parity
//! honest.

use crate::bvh::Aabb;
use crate::progress::ProgressCallback;
use rayon::prelude::*;
use std::fmt;

/// Opening criterion for the winding-number dipole approximation: a node
/// whose bounding radius subtends less than ~1/BETA of the query distance
/// is far enough for its first-order dipole. 2.0 is Barill et al.'s
/// recommended default (max observed error well below the 0.5 threshold).
const WINDING_BETA: f64 = 2.0;

/// Leaf size for the triangle BVH. Larger than the envelope BVH's 4: leaf
/// work here is a handful of fused closest-point/solid-angle evals, and a
/// slightly fatter leaf keeps the tree (and the per-query stack) shorter.
const MAX_LEAF_TRIS: usize = 8;

/// Voxels within this many spacings of the surface contribute to
/// `winding_confidence` — the sign only matters where the field can flip.
const CONFIDENCE_BAND_VOXELS: f64 = 3.0;

/// Minimum bake padding (voxels). The far-field sampler's FLOOR term
/// depends on it: any point outside the SAFE box is provably at least
/// `(MIN_PAD_VOXELS - 0.5) · spacing` from the surface (the surface lies
/// `padding` voxels inside the grid face). Without the floor, the
/// conservative far field dips to ~border/2 with a gradient kink — and a
/// modifier band subtracting a height from it (emboss!) finds phantom
/// zero-crossings there: flat box-shaped junk geometry near the grid face.
pub const MIN_PAD_VOXELS: u32 = 6;

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Bake parameters. `resolution` = cell count along the mesh AABB's longest
/// axis; `padding` = extra voxel layers on every side so border samples are
/// strictly positive and trilinear stays valid over the whole mesh box.
#[derive(Clone, Copy, Debug)]
pub struct BakeParams {
    pub resolution: u32,
    pub padding: u32,
}

impl Default for BakeParams {
    fn default() -> Self {
        Self {
            resolution: 128,
            padding: 8,
        }
    }
}

/// The lattice a bake of `params` lays over an object-local bounding box.
///
/// TWO different byte figures follow from its cell count and they are NOT
/// the same number: the bake's payload is f32, four bytes a cell (what
/// [`MeshSdfGrid::data`] holds, what the host cache stores and what the blob
/// estimate compresses from — the VALUES are already f16-rounded by
/// [`MeshSdfGrid::new`], but the host carries them one per f32), while the
/// GPU pool stores binary16 pairs, two bytes a cell — the exported
/// `MESH_GRID_POOL_BYTES_PER_SAMPLE`
/// (`chis3l_renderer::mesh_grid_pool::BYTES_PER_SAMPLE`), which Python's
/// admission reads off the wheel so the two sides cannot drift
/// (`convert/sdf_cache.py`'s `GPU_BYTES_PER_VOXEL`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridGeometry {
    pub dims: [u32; 3],
    pub origin: [f64; 3],
    pub spacing: f64,
}

/// The ONE formula for a bake's lattice: `resolution` cells across the
/// longest axis of the box, `ceil(extent / spacing)` (at least 1) cells on
/// the others, plus `padding` layers on every side; the origin sits
/// `padding` cells below the box minimum.
///
/// Public and bpy-free so the admission code can price a bake BEFORE it
/// runs (`eas3l_native.mesh_grid_dims`) from the same arithmetic the bake
/// uses — a re-derived Python copy of it is the drift this
/// rules out. Two copies
/// of the arithmetic do survive in the addon, neither of them silent:
/// `sdf_cache._grid_dims_py`, the fallback for a wheel that does not export
/// `mesh_grid_dims`, held equal to this function by
/// `tests/test_mesh_grid_dims_native.py`; and the field bake in
/// `ops/apply_modifiers.py`, which PRICES through this formula and then
/// lays its own lattice (third bullet below).
/// Validates what the bake validates about its parameters: resolution in
/// `4..=1024`, padding `>= MIN_PAD_VOXELS`, a non-degenerate box.
///
/// HOW EXACT the priced dims are depends on WHICH BOX the caller passes as
/// well as on shading. The callers pass three different KINDS of box —
/// enumerated by grepping `admit_grid` / `grid_dims` over the addon (tests
/// aside), so re-run that grep before trusting the list closed:
///
/// * The admission that actually GATES a bake prices from the EVALUATED
///   VERTICES it is about to hand the bake: each `execute` in
///   `convert/to_sdf.py` (convert, rebake, rebake-to-fit) calls
///   `sdf_cache.extract_mesh_arrays` (modifier stack applied) and takes the
///   min/max of the very array it passes on. For a FLAT bake
///   (`normals == None`) those dims are EXACT — [`bake_mesh_sdf_smooth`]
///   passes the input vertices through untouched, so the box here is the box
///   priced. For a SMOOTH bake they are a close ESTIMATE, not a ceiling: the
///   bake PN-tessellates first (`tessellate_pn`) and prices the curved
///   result; PN control points bulge off the original hull, per-axis and
///   non-uniformly, and the tessellation keeps every original vertex, so the
///   box seen here CONTAINS the one priced. Since
///   `dims[k] = ceil(extent[k] / spacing) + 2 * padding` that is normally a
///   cell or two more per axis, though an individual axis can also come out
///   SMALLER when the longest axis (which sets `spacing`) bulges
///   proportionally more than that axis did. So a smooth bake can land
///   slightly over the size the admission admitted; HOW FAR over has not
///   been measured.
///
/// * The dialog and panel estimates price from Blender's `obj.bound_box`
///   (`sdf_cache.bound_box_bounds`): the to-SDF dialog's per-object rows
///   (`to_sdf.py::_estimate_rows`), `sdf_cache.placeholder_panel` (the "max
///   Resolution" the object panel offers) and the pre-bake gate in
///   `sdf_cache.request_async_bake`, which does not re-price after
///   extracting. `bound_box` DOES track the evaluated mesh for the
///   generative modifiers — probed headless on this project's Blender 5.3
///   (2026-09-01): mirror, array, bevel and solidify all matched the
///   evaluated vertex bounds exactly (array `-1..3` on both sides). The one
///   exception found is SUBSURF, where `bound_box` keeps the pre-subdivision
///   cage and is therefore LARGER than the bake sees (a 2-level cube:
///   `+-1.0` vs `+-0.8395`), i.e. it OVER-prices — the safe direction. So
///   for these callers the dims are still an estimate for either shading,
///   flat included, but the known error is one-way, not both. Hence
///   `bound_box_bounds` calling itself the dialog-time estimate that
///   `execute` re-checks — a plain rebake can be refused at a Resolution
///   the panel priced as fitting, and `CHISEL_OT_rebake_mesh_sdf_fit`
///   re-derives its own target from the evaluated bounds rather than
///   trusting the panel's number.
///
/// * Apply Modifiers prices from a LOCAL-FRAME DOMAIN of its own making,
///   and bakes no mesh at all. `ops/apply_modifiers.py`'s
///   `field_grid_domain` re-axis-aligns the chain's WORLD AABB into the
///   base object's local frame and clamps it (never grows it) to the
///   dual-contoured surface bounds; the operator hands that box to
///   `sdf_cache.admit_grid`, so the PRICE comes from this formula. What
///   then runs is `bake_field_grid`, which samples the composed SDF
///   evaluator — not [`bake_mesh_sdf_smooth`] — on a lattice it lays out
///   with its own numpy transcription of the expressions above (`spacing`,
///   `dims`, `origin` recomputed locally; `grid_dims` never called), and
///   hashes the result with blake2b over grid + dims + spacing + origin
///   rather than with [`content_hash_smooth`]. The two derivations agree on
///   any box with a positive extent on all three axes; they part on a box
///   that is FLAT on an axis, where this function's `.max(1.0)` floor keeps
///   a cell the plain `np.ceil` drops — the admission prices one cell more
///   per flat axis than the bake makes.
///
/// Deriving the bake's geometry from the PRE-TESSELLATION vertex bounds
/// instead is deliberately NOT done here — but NOT because it would move
/// the stored grid hashes. It would not move one:
/// [`bake_mesh_sdf_smooth`] takes its hash from [`content_hash_smooth`]
/// BEFORE `tessellate_pn` and before this function, over the input vertex
/// bits, the index triples, the optional corner-normal bits, `resolution`
/// and `padding` — nothing derived reaches it. That is the reason for
/// care, not a licence: the change would be INVISIBLE to every key the
/// system has. `convert/sdf_cache.py`'s `serialize_grid` writes the grid's
/// own dims/origin/spacing into the blob header alongside that hash,
/// `load_blob_into_cache` accepts a blob on a hash match alone, and both
/// the session cache (`sdf_cache.put`/`get`) and the GPU pool's
/// resident-slot table (`chis3l_renderer::mesh_grid_pool`, `slots: HashMap<u64,
/// u32>`) key on the hash. One guard does exist and should not be
/// overlooked: `sdf_cache._put_frozen` runs `_same_asset` on a same-hash
/// put (`convert/sdf_cache.py:115`, called at `:166`), which compares
/// `dims` and — bit-exactly, through `struct.pack('<d', ...)` —
/// `origin`/`spacing`/`winding_confidence` plus the frozen payload
/// fingerprint, so two different lattices meeting under one hash IN THE
/// SESSION CACHE surface as an error rather than silently. What that guard
/// does not cover is the persistence boundary and the resident-slot table,
/// which match on the hash. So grids baked under the old rule could still
/// load and render under the new one, and nothing forces a re-bake
/// (changing `resolution`/`padding` re-keys; changing this code does not). On top of that it is not established that the padding band
/// always covers the tessellation bulge. So it wants a measurement and a
/// migration decision, not a drive-by change.
pub fn grid_geometry(
    box_min: [f64; 3],
    box_max: [f64; 3],
    params: &BakeParams,
) -> Result<GridGeometry, MeshSdfError> {
    if !(4..=1024).contains(&params.resolution) {
        return Err(MeshSdfError::ResolutionOutOfRange {
            resolution: params.resolution,
        });
    }
    if params.padding < MIN_PAD_VOXELS {
        return Err(MeshSdfError::PaddingTooSmall {
            padding: params.padding,
        });
    }
    let extent = [
        box_max[0] - box_min[0],
        box_max[1] - box_min[1],
        box_max[2] - box_min[2],
    ];
    let longest = extent[0].max(extent[1]).max(extent[2]);
    // NaN is caught by `is_finite`; a zero or negative extent by the compare.
    if !longest.is_finite() || longest <= 0.0 {
        return Err(MeshSdfError::DegenerateBounds);
    }
    let spacing = longest / f64::from(params.resolution);
    let pad = params.padding as usize;
    let mut dims = [0u32; 3];
    for k in 0..3 {
        let cells = (extent[k] / spacing).ceil().max(1.0) as usize + 2 * pad;
        dims[k] = cells as u32;
    }
    let origin = [
        box_min[0] - pad as f64 * spacing,
        box_min[1] - pad as f64 * spacing,
        box_min[2] - pad as f64 * spacing,
    ];
    Ok(GridGeometry {
        dims,
        origin,
        spacing,
    })
}

/// Everything a bake can reject loudly. The FFI maps these onto
/// `PyValueError`; nothing here is recoverable by retrying.
#[derive(Clone, Debug, PartialEq)]
pub enum MeshSdfError {
    /// The progress callback requested cancellation mid-bake.
    Cancelled,
    EmptyMesh,
    IndexOutOfRange {
        tri: usize,
        index: u32,
        verts: usize,
    },
    NonFiniteVertex {
        vert: usize,
    },
    NormalsLengthMismatch {
        normals: usize,
        expected: usize,
    },
    PaddingTooSmall {
        padding: u32,
    },
    DegenerateBounds,
    ResolutionOutOfRange {
        resolution: u32,
    },
}

impl fmt::Display for MeshSdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "bake cancelled"),
            Self::EmptyMesh => write!(f, "mesh has no vertices or no triangles"),
            Self::IndexOutOfRange { tri, index, verts } => write!(
                f,
                "triangle {tri} references vertex {index} but the mesh has {verts} vertices"
            ),
            Self::NonFiniteVertex { vert } => {
                write!(f, "vertex {vert} has a non-finite coordinate")
            }
            Self::NormalsLengthMismatch { normals, expected } => write!(
                f,
                "corner normals length {normals} != 3 x triangle count ({expected})"
            ),
            Self::PaddingTooSmall { padding } => write!(
                f,
                "padding {padding} below the minimum {MIN_PAD_VOXELS} the far-field floor assumes"
            ),
            Self::DegenerateBounds => {
                write!(f, "mesh bounds are degenerate (zero extent on every axis)")
            }
            Self::ResolutionOutOfRange { resolution } => write!(
                f,
                "resolution {resolution} outside the supported 4..=1024 range"
            ),
        }
    }
}

impl std::error::Error for MeshSdfError {}

/// A baked signed-distance grid in the source mesh's LOCAL space.
///
/// `data` is x-fastest (`idx = (z * ny + y) * nx + x` — the page-table
/// convention), one f32 per cell, sampled at the cell CENTER
/// `origin + (i + 0.5) * spacing`.
#[derive(Clone, Debug)]
pub struct MeshSdfGrid {
    pub dims: [u32; 3],
    pub origin: [f64; 3],
    pub spacing: f64,
    /// Samples, already quantized to the GPU pool's binary16
    /// (`eas3l_schema::grid_f16`; see [`MeshSdfGrid::new`]).
    pub data: Vec<f32>,
    /// FNV-1a over the raw input verts/tris bytes + bake params — the
    /// identity the resident GPU pool and the brick-reuse gates key on.
    pub hash: u64,
    /// Mean sign confidence (`min(1, 2·|w - 0.5|)`) over near-surface
    /// voxels. ~1.0 = trustworthy sign everywhere it matters; low values
    /// mean mixed-orientation faces — surface a "Recalculate Normals"
    /// warning instead of trusting the bake.
    pub winding_confidence: f32,
}

impl MeshSdfGrid {
    /// The one constructor. `data` is quantized to what the GPU pool stores
    /// (binary16 pairs — `eas3l_schema::grid_f16`, plan §3e), so the bake result,
    /// the host cache, the .blend blob, the CPU evaluator and the pool's
    /// pack all carry the SAME numbers and `vm_parity` holds without any
    /// consumer remembering to round. Idempotent on quantized data.
    pub fn new(
        dims: [u32; 3],
        origin: [f64; 3],
        spacing: f64,
        mut data: Vec<f32>,
        hash: u64,
        winding_confidence: f32,
    ) -> Self {
        eas3l_schema::grid_f16::quantize_in_place(&mut data);
        Self {
            dims,
            origin,
            spacing,
            data,
            hash,
            winding_confidence,
        }
    }

    /// [`MeshSdfGrid::new`] over a BORROWED payload: the copy and the
    /// binary16 quantization are one pass (`eas3l_schema::grid_f16::quantized`)
    /// instead of `to_vec` followed by an in-place walk. Same samples.
    pub fn from_samples(
        dims: [u32; 3],
        origin: [f64; 3],
        spacing: f64,
        samples: &[f32],
        hash: u64,
        winding_confidence: f32,
    ) -> Self {
        Self {
            dims,
            origin,
            spacing,
            data: eas3l_schema::grid_f16::quantized(samples),
            hash,
            winding_confidence,
        }
    }

    /// Sample the field at local-space `p`.
    ///
    /// Inside the safe box (where all 8 trilinear taps exist) this is plain
    /// cell-centered trilinear interpolation. Outside it returns
    /// `max(|p - q|, sample(q) - |p - q|)` for `q` = `p` clamped to the
    /// safe box: both terms are sound lower bounds of the true distance
    /// (the surface lies inside the safe box; the true field is
    /// 1-Lipschitz), so the far field never overshoots and converges to
    /// the border value at the box face.
    pub fn sample(&self, p: [f64; 3]) -> f64 {
        let lo = [
            self.origin[0] + 0.5 * self.spacing,
            self.origin[1] + 0.5 * self.spacing,
            self.origin[2] + 0.5 * self.spacing,
        ];
        let hi = [
            self.origin[0] + (f64::from(self.dims[0]) - 0.5) * self.spacing,
            self.origin[1] + (f64::from(self.dims[1]) - 0.5) * self.spacing,
            self.origin[2] + (f64::from(self.dims[2]) - 0.5) * self.spacing,
        ];
        let q = [
            p[0].clamp(lo[0], hi[0]),
            p[1].clamp(lo[1], hi[1]),
            p[2].clamp(lo[2], hi[2]),
        ];
        let dx = p[0] - q[0];
        let dy = p[1] - q[1];
        let dz = p[2] - q[2];
        let outside = (dx * dx + dy * dy + dz * dz).sqrt();
        let border = self.sample_interior(q);
        if outside == 0.0 {
            return border;
        }
        // Smooth MONOTONE continuation: hypot(border, |p - q|).
        // Requirements learned the hard way: (a) strictly increasing
        // outward — every conservative lower-bound form had a decreasing
        // branch past the face that folded emboss bands backward; (b) a
        // TIGHT overestimate — the plain sum border + outside stepped rays
        // up to 2·min(border, outside) past the true distance and TUNNELED
        // through the surface at grazing view angles (view-dependent
        // clipping). hypot keeps both: continuous at the face (= border),
        // strictly increasing, and within ~0.41·min(border, outside) of the
        // sound bound — inside what the marcher's hit refinement absorbs.
        (border * border + outside * outside).sqrt()
    }

    /// Trilinear interpolation at `p`, which MUST lie inside the safe box
    /// (all 8 taps in range). Mirrors `sampleBrickFine`'s lattice math.
    fn sample_interior(&self, p: [f64; 3]) -> f64 {
        let vx = (p[0] - self.origin[0]) / self.spacing - 0.5;
        let vy = (p[1] - self.origin[1]) / self.spacing - 0.5;
        let vz = (p[2] - self.origin[2]) / self.spacing - 0.5;
        // Clamp the base cell so a point exactly on the safe-box face still
        // has its +1 tap in range (fraction becomes exactly 1.0 there).
        let cx = (vx.floor() as i64).clamp(0, i64::from(self.dims[0]) - 2) as usize;
        let cy = (vy.floor() as i64).clamp(0, i64::from(self.dims[1]) - 2) as usize;
        let cz = (vz.floor() as i64).clamp(0, i64::from(self.dims[2]) - 2) as usize;
        let fx = (vx - cx as f64).clamp(0.0, 1.0);
        let fy = (vy - cy as f64).clamp(0.0, 1.0);
        let fz = (vz - cz as f64).clamp(0.0, 1.0);

        let nx = self.dims[0] as usize;
        let ny = self.dims[1] as usize;
        let at = |x: usize, y: usize, z: usize| f64::from(self.data[(z * ny + y) * nx + x]);

        let c000 = at(cx, cy, cz);
        let c100 = at(cx + 1, cy, cz);
        let c010 = at(cx, cy + 1, cz);
        let c110 = at(cx + 1, cy + 1, cz);
        let c001 = at(cx, cy, cz + 1);
        let c101 = at(cx + 1, cy, cz + 1);
        let c011 = at(cx, cy + 1, cz + 1);
        let c111 = at(cx + 1, cy + 1, cz + 1);

        let c00 = c000 + (c100 - c000) * fx;
        let c10 = c010 + (c110 - c010) * fx;
        let c01 = c001 + (c101 - c001) * fx;
        let c11 = c011 + (c111 - c011) * fx;
        let c0 = c00 + (c10 - c00) * fy;
        let c1 = c01 + (c11 - c01) * fy;
        c0 + (c1 - c0) * fz
    }
}

/// Bake `verts`/`tris` (Blender `loop_triangles` layout: f32 positions,
/// u32 index triples) into a signed-distance grid in the mesh's local
/// space. One-time cost — rayon-parallel over z-slices; every voxel gets an
/// exact BVH closest-point distance and a fast-winding-number sign.
///
/// Reports per-z-slice progress (0.0..=1.0) through
/// the meshers' [`ProgressCallback`] and honors its cancellation flag
/// (cancel ⇒ [`MeshSdfError::Cancelled`]; already-computed slices are
/// discarded). Progress order is rayon-nondeterministic per slice but the
/// completed COUNT is monotonic, which is what the fraction reports.
///
/// Honors SMOOTH SHADING: `normals` carries one shading normal per triangle
/// CORNER (len = 3 × tris, the Blender `loop_triangles.split_normals` layout
/// — flat-shaded faces repeat the face normal, smooth corners carry
/// averaged/custom normals).
///
/// Within a near-surface band (2 voxels) the field magnitude is measured
/// ALONG the barycentric-interpolated corner normal, `|(p − c) · n̂|`, and
/// blended back to the exact Euclidean distance at the band edge. The zero
/// set is unchanged (`p = c` ⇒ 0) — geometry stays put, exactly like smooth
/// shading in a rasterizer — but the grid's GRADIENT (what the renderer
/// shades with) follows the interpolated normals, so a smooth-shaded
/// low-poly mesh renders smooth instead of faceted. `|(p−c)·n̂| ≤ |p−c|`
/// keeps sphere-tracing steps conservative; the FWN sign stays
/// authoritative (a projection whose sign disagrees falls back to exact).
pub fn bake_mesh_sdf_smooth(
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
    normals: Option<&[[f32; 3]]>,
    params: &BakeParams,
    progress: &dyn ProgressCallback,
) -> Result<MeshSdfGrid, MeshSdfError> {
    if verts.is_empty() || tris.is_empty() {
        return Err(MeshSdfError::EmptyMesh);
    }
    if !(4..=1024).contains(&params.resolution) {
        return Err(MeshSdfError::ResolutionOutOfRange {
            resolution: params.resolution,
        });
    }
    if params.padding < MIN_PAD_VOXELS {
        return Err(MeshSdfError::PaddingTooSmall {
            padding: params.padding,
        });
    }
    for (i, v) in verts.iter().enumerate() {
        if !(v[0].is_finite() && v[1].is_finite() && v[2].is_finite()) {
            return Err(MeshSdfError::NonFiniteVertex { vert: i });
        }
    }
    for (t, tri) in tris.iter().enumerate() {
        for &ix in tri {
            if ix as usize >= verts.len() {
                return Err(MeshSdfError::IndexOutOfRange {
                    tri: t,
                    index: ix,
                    verts: verts.len(),
                });
            }
        }
    }
    if let Some(n) = normals {
        if n.len() != tris.len() * 3 {
            return Err(MeshSdfError::NormalsLengthMismatch {
                normals: n.len(),
                expected: tris.len() * 3,
            });
        }
    }

    let hash = content_hash_smooth(verts, tris, normals, params);

    let verts64: Vec<[f64; 3]> = verts
        .iter()
        .map(|v| [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])])
        .collect();

    // Uniformly inverted meshes (negative signed volume) are a trivial,
    // common defect — fix the orientation up front so the winding number
    // reports +1 inside. Mixed orientation is NOT fixable this way; it
    // degrades `winding_confidence` instead.
    let mut tris_oriented: Vec<[u32; 3]> = tris.to_vec();
    let mut normals_oriented: Option<Vec<[f64; 3]>> = normals.map(|n| {
        n.iter()
            .map(|v| [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])])
            .collect()
    });
    if signed_volume(&verts64, &tris_oriented) < 0.0 {
        for t in &mut tris_oriented {
            t.swap(1, 2);
        }
        // Corner normals ride per (tri, corner): swap in lockstep.
        if let Some(n) = &mut normals_oriented {
            for t in 0..tris_oriented.len() {
                n.swap(t * 3 + 1, t * 3 + 2);
            }
        }
    }

    // Smooth shading = PN-TRIANGLE (Phong) tessellation: curve each
    // smooth-shaded triangle toward its corner normals BEFORE baking, so
    // smooth normals emerge from genuinely smooth geometry. (A field whose
    // zero set stays faceted has facet-perpendicular gradients AT the
    // surface no matter how its off-surface values bend — the gradient of
    // a level set is normal to the set. Rasterizers interpolate a separate
    // normal attribute; an SDF renderer's normals ARE the field gradient,
    // so the geometry itself must curve.)
    let (verts64, tris_oriented) = match &normals_oriented {
        Some(n) => tessellate_pn(&verts64, &tris_oriented, n),
        None => (verts64, tris_oriented),
    };

    let bvh = TriBvh::build(&verts64, &tris_oriented);

    // Grid geometry: `resolution` cells across the longest mesh-AABB axis,
    // plus `padding` voxel layers each side.
    let (mesh_min, mesh_max) = vertex_bounds(&verts64);
    let GridGeometry {
        dims,
        origin,
        spacing,
    } = grid_geometry(mesh_min, mesh_max, params)?;

    let nx = dims[0] as usize;
    let ny = dims[1] as usize;
    let nz = dims[2] as usize;
    let plane = nx * ny;
    let mut data = vec![0.0f32; plane * nz];
    let band = CONFIDENCE_BAND_VOXELS * spacing;

    // One rayon task per z-slice; each returns its (confidence sum, count)
    // so the reduction stays allocation-free. `done` drives the progress
    // fraction; a cancelled bake skips remaining slices and errors out.
    let done = std::sync::atomic::AtomicUsize::new(0);
    let (conf_sum, conf_n) = data
        .par_chunks_mut(plane)
        .enumerate()
        .map(|(z, slice)| {
            if progress.is_cancelled() {
                return (0.0, 0);
            }
            let mut sum = 0.0f64;
            let mut n = 0u64;
            // Warm start: seed each closest-point query with the previous
            // voxel's winning triangle. Carried across row transitions too —
            // a poor seed only costs the one candidate evaluation.
            let mut prev_tri: Option<u32> = None;
            let pz = origin[2] + (z as f64 + 0.5) * spacing;
            for y in 0..ny {
                let py = origin[1] + (y as f64 + 0.5) * spacing;
                for x in 0..nx {
                    let px = origin[0] + (x as f64 + 0.5) * spacing;
                    let p = [px, py, pz];
                    let (ud, tri, _cpoint, _bary) = bvh.closest_surface_seeded(p, prev_tri);
                    prev_tri = Some(tri);
                    let w = bvh.winding(p);
                    let sign = if w > 0.5 { -1.0f64 } else { 1.0 };
                    let d = sign * ud;
                    slice[y * nx + x] = d as f32;
                    if ud < band {
                        sum += (2.0 * (w - 0.5).abs()).min(1.0);
                        n += 1;
                    }
                }
            }
            let d = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            progress.report(d as f64 / nz as f64, "bake");
            (sum, n)
        })
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    if progress.is_cancelled() {
        return Err(MeshSdfError::Cancelled);
    }

    let winding_confidence = if conf_n == 0 {
        // No voxel within the band of the surface — resolution far too
        // coarse for the mesh; report zero confidence rather than a fake 1.
        0.0
    } else {
        (conf_sum / conf_n as f64) as f32
    };

    Ok(MeshSdfGrid::new(
        dims,
        origin,
        spacing,
        data,
        hash,
        winding_confidence,
    ))
}

/// Stable identity of a bake: FNV-1a 64 over the raw vertex bits, index
/// triples, and the bake params. Python stores this as the prim's grid key;
/// the GPU pool and the brick-reuse hashes compare it — so it must never
/// depend on anything derived (dims/origin fall out of verts + params).
pub fn content_hash(verts: &[[f32; 3]], tris: &[[u32; 3]], params: &BakeParams) -> u64 {
    content_hash_smooth(verts, tris, None, params)
}

/// As [`content_hash`], covering the smooth-shading corner normals (a
/// shading change re-bakes to a NEW grid identity). `None` hashes exactly
/// like the pre-smooth-shading bake, so existing hashes stay stable.
pub fn content_hash_smooth(
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
    normals: Option<&[[f32; 3]]>,
    params: &BakeParams,
) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = FNV_OFFSET;
    let mut eat = |word: u32| {
        for byte in word.to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(FNV_PRIME);
        }
    };
    for v in verts {
        for c in v {
            eat(c.to_bits());
        }
    }
    for t in tris {
        for &ix in t {
            eat(ix);
        }
    }
    if let Some(ns) = normals {
        for v in ns {
            for c in v {
                eat(c.to_bits());
            }
        }
    }
    eat(params.resolution);
    eat(params.padding);
    h
}

// ---------------------------------------------------------------------------
// Triangle BVH with fast-winding-number aggregates
// ---------------------------------------------------------------------------

struct TriBvhNode {
    bounds: Aabb,
    /// Area-weighted centroid of the node's triangles (the dipole origin).
    centroid: [f64; 3],
    /// Σ area_i · n̂_i — the node's dipole moment (0.5 · Σ e1 × e2).
    area_normal: [f64; 3],
    /// Max distance from `centroid` to any vertex under the node; the
    /// dipole is valid when the query is > BETA · radius away.
    radius: f64,
    /// Child node indices, or -1 for a leaf.
    left: i32,
    right: i32,
    /// Leaf range into `TriBvh::tri_order`.
    tri_start: u32,
    tri_count: u32,
}

struct TriBvh {
    nodes: Vec<TriBvhNode>,
    tri_order: Vec<u32>,
    verts: Vec<[f64; 3]>,
    tris: Vec<[u32; 3]>,
    root: u32,
}

impl TriBvh {
    fn build(verts: &[[f64; 3]], tris: &[[u32; 3]]) -> Self {
        // (triangle index, its AABB, its centroid) working set.
        let mut items: Vec<(u32, Aabb, [f64; 3])> = tris
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let (a, b, c) = tri_verts(verts, t);
                let bounds = Aabb::new(
                    [
                        a[0].min(b[0]).min(c[0]),
                        a[1].min(b[1]).min(c[1]),
                        a[2].min(b[2]).min(c[2]),
                    ],
                    [
                        a[0].max(b[0]).max(c[0]),
                        a[1].max(b[1]).max(c[1]),
                        a[2].max(b[2]).max(c[2]),
                    ],
                );
                let centroid = [
                    (a[0] + b[0] + c[0]) / 3.0,
                    (a[1] + b[1] + c[1]) / 3.0,
                    (a[2] + b[2] + c[2]) / 3.0,
                ];
                (i as u32, bounds, centroid)
            })
            .collect();

        let mut nodes = Vec::new();
        let mut tri_order = Vec::with_capacity(tris.len());
        let root = Self::build_recursive(verts, tris, &mut items[..], &mut nodes, &mut tri_order);
        Self {
            nodes,
            tri_order,
            verts: verts.to_vec(),
            tris: tris.to_vec(),
            root,
        }
    }

    fn build_recursive(
        verts: &[[f64; 3]],
        tris: &[[u32; 3]],
        items: &mut [(u32, Aabb, [f64; 3])],
        nodes: &mut Vec<TriBvhNode>,
        tri_order: &mut Vec<u32>,
    ) -> u32 {
        // Node bounds + dipole aggregates over the whole item range.
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for (_, b, _) in items.iter() {
            for k in 0..3 {
                bmin[k] = bmin[k].min(b.min[k]);
                bmax[k] = bmax[k].max(b.max[k]);
            }
        }
        let mut area_normal = [0.0f64; 3];
        let mut weighted = [0.0f64; 3];
        let mut area_sum = 0.0f64;
        for (t, _, _) in items.iter() {
            let (a, b, c) = tri_verts(verts, &tris[*t as usize]);
            let n = cross(sub(b, a), sub(c, a)); // 2·area · n̂
            let area = 0.5 * norm(n);
            for k in 0..3 {
                area_normal[k] += 0.5 * n[k];
                weighted[k] += area * (a[k] + b[k] + c[k]) / 3.0;
            }
            area_sum += area;
        }
        let centroid = if area_sum > 0.0 {
            [
                weighted[0] / area_sum,
                weighted[1] / area_sum,
                weighted[2] / area_sum,
            ]
        } else {
            // Degenerate (zero-area) cluster: fall back to the box center so
            // radius stays meaningful and the dipole (a zero vector) is inert.
            [
                0.5 * (bmin[0] + bmax[0]),
                0.5 * (bmin[1] + bmax[1]),
                0.5 * (bmin[2] + bmax[2]),
            ]
        };
        let mut radius: f64 = 0.0;
        for (t, _, _) in items.iter() {
            let (a, b, c) = tri_verts(verts, &tris[*t as usize]);
            for v in [a, b, c] {
                radius = radius.max(norm(sub(v, centroid)));
            }
        }
        let bounds = Aabb::new(bmin, bmax);

        if items.len() <= MAX_LEAF_TRIS {
            let tri_start = tri_order.len() as u32;
            tri_order.extend(items.iter().map(|(t, _, _)| *t));
            let idx = nodes.len() as u32;
            nodes.push(TriBvhNode {
                bounds,
                centroid,
                area_normal,
                radius,
                left: -1,
                right: -1,
                tri_start,
                tri_count: items.len() as u32,
            });
            return idx;
        }

        // Median split along the longest centroid extent (the envelope
        // BVH's scheme); degenerate spreads fall back to a fat leaf.
        let mut c_min = [f64::INFINITY; 3];
        let mut c_max = [f64::NEG_INFINITY; 3];
        for (_, _, c) in items.iter() {
            for k in 0..3 {
                c_min[k] = c_min[k].min(c[k]);
                c_max[k] = c_max[k].max(c[k]);
            }
        }
        let extent = [
            c_max[0] - c_min[0],
            c_max[1] - c_min[1],
            c_max[2] - c_min[2],
        ];
        let axis = if extent[0] >= extent[1] && extent[0] >= extent[2] {
            0
        } else if extent[1] >= extent[2] {
            1
        } else {
            2
        };
        if extent[axis] < 1e-20 {
            let tri_start = tri_order.len() as u32;
            tri_order.extend(items.iter().map(|(t, _, _)| *t));
            let idx = nodes.len() as u32;
            nodes.push(TriBvhNode {
                bounds,
                centroid,
                area_normal,
                radius,
                left: -1,
                right: -1,
                tri_start,
                tri_count: items.len() as u32,
            });
            return idx;
        }

        let mid = items.len() / 2;
        items.select_nth_unstable_by(mid, |a, b| {
            a.2[axis]
                .partial_cmp(&b.2[axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let (left_items, right_items) = items.split_at_mut(mid);

        let self_idx = nodes.len() as u32;
        nodes.push(TriBvhNode {
            bounds,
            centroid,
            area_normal,
            radius,
            left: 0,
            right: 0,
            tri_start: 0,
            tri_count: 0,
        });
        let left = Self::build_recursive(verts, tris, left_items, nodes, tri_order);
        let right = Self::build_recursive(verts, tris, right_items, nodes, tri_order);
        let node = &mut nodes[self_idx as usize];
        node.left = left as i32;
        node.right = right as i32;
        self_idx
    }

    /// Exact distance from `p` to the mesh surface (best-first, node-AABB
    /// pruned), also reporting WHERE: the winning triangle index + closest
    /// point + its barycentrics (the smooth-shading normal lerp).
    ///
    /// `seed` warm-starts the search from a triangle, the previous voxel's
    /// winner. Scanline neighbors are one `spacing` apart, so the seed's
    /// distance is within `spacing` of optimal (Lipschitz); evaluating it first
    /// gives a tight `best_sq` that prunes most of the tree. The seed is a real
    /// CANDIDATE, not just a bound, so the result stays exact even when nothing
    /// beats it.
    fn closest_surface_seeded(
        &self,
        p: [f64; 3],
        seed: Option<u32>,
    ) -> (f64, u32, [f64; 3], [f64; 3]) {
        let mut best_sq = f64::INFINITY;
        let mut best_tri = 0u32;
        let mut best_point = [0.0f64; 3];
        let mut best_bary = [1.0f64, 0.0, 0.0];
        if let Some(t) = seed {
            let (a, b, c) = tri_verts(&self.verts, &self.tris[t as usize]);
            let (q, bary) = closest_point_triangle(p, a, b, c);
            let d = sub(p, q);
            best_sq = dot(d, d);
            best_tri = t;
            best_point = q;
            best_bary = bary;
        }
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        stack.push(self.root);
        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx as usize];
            let box_d = node.bounds.dist_to_point(p);
            if box_d * box_d >= best_sq {
                continue;
            }
            if node.left < 0 {
                let s = node.tri_start as usize;
                let e = s + node.tri_count as usize;
                for &t in &self.tri_order[s..e] {
                    let (a, b, c) = tri_verts(&self.verts, &self.tris[t as usize]);
                    let (q, bary) = closest_point_triangle(p, a, b, c);
                    let d = sub(p, q);
                    let d_sq = dot(d, d);
                    if d_sq < best_sq {
                        best_sq = d_sq;
                        best_tri = t;
                        best_point = q;
                        best_bary = bary;
                    }
                }
            } else {
                // Visit the nearer child first so `best_sq` tightens early.
                let l = node.left as u32;
                let r = node.right as u32;
                let dl = self.nodes[l as usize].bounds.dist_to_point(p);
                let dr = self.nodes[r as usize].bounds.dist_to_point(p);
                if dl <= dr {
                    stack.push(r);
                    stack.push(l);
                } else {
                    stack.push(l);
                    stack.push(r);
                }
            }
        }
        (best_sq.sqrt(), best_tri, best_point, best_bary)
    }

    /// Generalized winding number of the mesh at `p` (≈1 deep inside a
    /// consistently-oriented closed surface, ≈0 outside, continuous across
    /// holes).
    fn winding(&self, p: [f64; 3]) -> f64 {
        let mut omega = 0.0f64;
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        stack.push(self.root);
        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx as usize];
            let r = sub(node.centroid, p);
            let dist = norm(r);
            if dist > WINDING_BETA * node.radius && dist > 0.0 {
                // First-order dipole: Ω ≈ (Σ aᵢn̂ᵢ) · r̂ / |r|².
                let d3 = dist * dist * dist;
                omega += dot(node.area_normal, r) / d3;
            } else if node.left < 0 {
                let s = node.tri_start as usize;
                let e = s + node.tri_count as usize;
                for &t in &self.tri_order[s..e] {
                    let (a, b, c) = tri_verts(&self.verts, &self.tris[t as usize]);
                    omega += triangle_solid_angle(p, a, b, c);
                }
            } else {
                stack.push(node.left as u32);
                stack.push(node.right as u32);
            }
        }
        omega / (4.0 * std::f64::consts::PI)
    }
}

/// PN-triangle tessellation (Vlachos et al. 2001): each triangle whose
/// corner normals deviate from its geometric normal becomes a cubic Bezier
/// patch sampled on a 4-level barycentric lattice (16 sub-triangles); flat
/// triangles pass through untouched. Output winding follows the input.
fn tessellate_pn(
    verts: &[[f64; 3]],
    tris: &[[u32; 3]],
    normals: &[[f64; 3]],
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    const L: usize = 4; // lattice level → L² sub-tris per smooth tri
    let mut out_v: Vec<[f64; 3]> = verts.to_vec();
    let mut out_t: Vec<[u32; 3]> = Vec::with_capacity(tris.len());
    let nrm = |i: usize| -> [f64; 3] {
        let n = normals[i];
        let l = norm(n);
        if l > 1e-12 {
            [n[0] / l, n[1] / l, n[2] / l]
        } else {
            [0.0, 0.0, 0.0]
        }
    };
    for (t, tri) in tris.iter().enumerate() {
        let (p1, p2, p3) = tri_verts(verts, tri);
        let n1 = nrm(t * 3);
        let n2 = nrm(t * 3 + 1);
        let n3 = nrm(t * 3 + 2);
        let geo = cross(sub(p2, p1), sub(p3, p1));
        let gl = norm(geo);
        let flat = gl <= 1e-18
            || [n1, n2, n3]
                .iter()
                .all(|n| norm(*n) < 0.5 || dot(*n, geo) / gl > 0.9995);
        if flat {
            out_t.push(*tri);
            continue;
        }
        // Cubic control points: edge points pulled onto the corner-normal
        // tangent planes, center point past the control average.
        let ctrl = |pa: [f64; 3], pb: [f64; 3], na: [f64; 3]| -> [f64; 3] {
            let w = dot(sub(pb, pa), na);
            [
                (2.0 * pa[0] + pb[0] - w * na[0]) / 3.0,
                (2.0 * pa[1] + pb[1] - w * na[1]) / 3.0,
                (2.0 * pa[2] + pb[2] - w * na[2]) / 3.0,
            ]
        };
        let b210 = ctrl(p1, p2, n1);
        let b120 = ctrl(p2, p1, n2);
        let b021 = ctrl(p2, p3, n2);
        let b012 = ctrl(p3, p2, n3);
        let b102 = ctrl(p3, p1, n3);
        let b201 = ctrl(p1, p3, n1);
        let mut e = [0.0f64; 3];
        let mut vv = [0.0f64; 3];
        for k in 0..3 {
            e[k] = (b210[k] + b120[k] + b021[k] + b012[k] + b102[k] + b201[k]) / 6.0;
            vv[k] = (p1[k] + p2[k] + p3[k]) / 3.0;
        }
        let b111 = [
            e[0] + (e[0] - vv[0]) * 0.5,
            e[1] + (e[1] - vv[1]) * 0.5,
            e[2] + (e[2] - vv[2]) * 0.5,
        ];
        let eval = |u: f64, v: f64| -> [f64; 3] {
            let w = 1.0 - u - v;
            let (u2, v2, w2) = (u * u, v * v, w * w);
            let mut p = [0.0f64; 3];
            for k in 0..3 {
                p[k] = p1[k] * w2 * w
                    + p2[k] * u2 * u
                    + p3[k] * v2 * v
                    + 3.0
                        * (b210[k] * w2 * u
                            + b120[k] * w * u2
                            + b201[k] * w2 * v
                            + b021[k] * u2 * v
                            + b102[k] * w * v2
                            + b012[k] * u * v2)
                    + 6.0 * b111[k] * w * u * v;
            }
            p
        };
        // Barycentric lattice: rows i=0..=L, verts (u = i/L, v = j/L).
        let base = out_v.len() as u32;
        for i in 0..=L {
            for j in 0..=(L - i) {
                out_v.push(eval(i as f64 / L as f64, j as f64 / L as f64));
            }
        }
        let row = |i: usize| -> u32 {
            // start index of row i in the lattice block
            let mut acc = 0usize;
            for r in 0..i {
                acc += L - r + 1;
            }
            base + acc as u32
        };
        for i in 0..L {
            for j in 0..(L - i) {
                let a = row(i) + j as u32;
                let b = row(i + 1) + j as u32;
                out_t.push([a, b, a + 1]);
                if j < L - i - 1 {
                    out_t.push([a + 1, b, b + 1]);
                }
            }
        }
    }
    (out_v, out_t)
}

// ---------------------------------------------------------------------------
// Geometry helpers (f64, hand-written — the primitives.rs convention)
// ---------------------------------------------------------------------------

#[inline]
fn tri_verts(verts: &[[f64; 3]], t: &[u32; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    (
        verts[t[0] as usize],
        verts[t[1] as usize],
        verts[t[2] as usize],
    )
}

#[inline]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// Signed volume via the divergence theorem: positive for a closed,
/// outward-oriented (CCW-from-outside) mesh.
fn signed_volume(verts: &[[f64; 3]], tris: &[[u32; 3]]) -> f64 {
    let mut v6 = 0.0f64;
    for t in tris {
        let (a, b, c) = tri_verts(verts, t);
        v6 += dot(a, cross(b, c));
    }
    v6 / 6.0
}

fn vertex_bounds(verts: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for v in verts {
        for k in 0..3 {
            min[k] = min[k].min(v[k]);
            max[k] = max[k].max(v[k]);
        }
    }
    (min, max)
}

/// Closest point on triangle `abc` to `p` — Ericson, *Real-Time Collision
/// Detection* §5.1.5 (the standard 7-region Voronoi walk). Also returns the
/// closest point's barycentrics `(u, v, w)` w.r.t. `(a, b, c)` — the smooth-
/// shading bake interpolates corner normals with them.
/// Edge parameter for a `closest_point_triangle` Voronoi region.
///
/// Clamped to [0, 1] and 0 for a zero denominator: a collapsed edge makes
/// both numerator and denominator zero, and the resulting NaN propagates
/// into the caller's running minimum where it silences every later
/// candidate (`d_sq < NaN` is false).
#[inline]
fn edge_t(num: f64, den: f64) -> f64 {
    if den == 0.0 || !den.is_finite() {
        return 0.0;
    }
    (num / den).clamp(0.0, 1.0)
}

fn closest_point_triangle(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }

    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        // A COLLAPSED edge (a == b) makes both d1 and d3 zero and this a
        // 0/0 = NaN. The NaN then travelled all the way into the caller's
        // running minimum, where `d_sq < NaN` is false for every later
        // candidate — so no triangle could ever win again and every
        // remaining voxel in that z-slice row baked as NaN. A degenerate
        // edge has no interior: the endpoint IS the closest point.
        let t = edge_t(d1, d1 - d3);
        return (
            [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]],
            [1.0 - t, t, 0.0],
        );
    }

    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let t = edge_t(d2, d2 - d6);
        return (
            [a[0] + t * ac[0], a[1] + t * ac[1], a[2] + t * ac[2]],
            [1.0 - t, 0.0, t],
        );
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let t = edge_t(d4 - d3, (d4 - d3) + (d5 - d6));
        return (
            [
                b[0] + t * (c[0] - b[0]),
                b[1] + t * (c[1] - b[1]),
                b[2] + t * (c[2] - b[2]),
            ],
            [0.0, 1.0 - t, t],
        );
    }

    // A fully degenerate triangle (zero area) leaves va+vb+vc == 0 and the
    // reciprocal infinite, so the barycentric point below comes out
    // inf/NaN — same poisoning as the edge cases above.
    let area = va + vb + vc;
    if area == 0.0 || !area.is_finite() {
        return (a, [1.0, 0.0, 0.0]);
    }
    let denom = 1.0 / area;
    let v = vb * denom;
    let w = vc * denom;
    (
        [
            a[0] + ab[0] * v + ac[0] * w,
            a[1] + ab[1] * v + ac[1] * w,
            a[2] + ab[2] * v + ac[2] * w,
        ],
        [1.0 - v - w, v, w],
    )
}

/// Signed solid angle of triangle `abc` seen from `p` — Van Oosterom &
/// Strackee 1983. Positive when the triangle's CCW normal faces away from
/// `p`, so a closed outward-oriented surface sums to 4π for interior points.
fn triangle_solid_angle(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ra = sub(a, p);
    let rb = sub(b, p);
    let rc = sub(c, p);
    let la = norm(ra);
    let lb = norm(rb);
    let lc = norm(rc);
    let numerator = dot(ra, cross(rb, rc));
    let denominator = la * lb * lc + dot(ra, rb) * lc + dot(rb, rc) * la + dot(rc, ra) * lb;
    2.0 * numerator.atan2(denominator)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests;
