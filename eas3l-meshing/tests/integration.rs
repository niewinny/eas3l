//! Public meshing, QEF and octree integration contracts moved with their owner.

use eas3l_meshing::adaptive::AdaptiveDualContouringMesher;
use eas3l_meshing::dual_contouring::DualContouringMesher;
use eas3l_meshing::mesher::{
    marching_cubes_chunk, marching_cubes_from_grid, ChunkLayout, ChunkMeshOutput,
    MarchingCubesMesher, NoProgress,
};
use eas3l_meshing::octree::compute_corner_keys;
use eas3l_meshing::qef::QEFSolver;
use eas3l_sdf::evaluator::{Instruction, Primitive, SDFEvaluator, OP_EVAL_PRIM};
use eas3l_sdf::primitives::PRIM_SPHERE;
use std::sync::Arc;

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

// ---------------------------------------------------------------------------
// Meshers — smoke tests on a unit sphere
// ---------------------------------------------------------------------------

fn sphere_evaluator() -> Arc<SDFEvaluator> {
    Arc::new(SDFEvaluator::new_with_instructions(
        vec![identity_prim(PRIM_SPHERE, [1.0, 1.0, 1.0])],
        vec![Instruction {
            op: OP_EVAL_PRIM,
            ..Default::default()
        }],
        vec![],
    ))
}

#[test]
fn marching_cubes_sphere_emits_mesh() {
    let mesher = MarchingCubesMesher::new(sphere_evaluator(), 16);
    let out = mesher.generate([-1.2, -1.2, -1.2], [1.2, 1.2, 1.2], &NoProgress);
    assert!(!out.vertices.is_empty(), "MC produced no vertices");
    assert!(!out.face_indices.is_empty(), "MC produced no faces");
    // Every face size is 3 (triangles) for MC.
    for &n in &out.face_sizes {
        assert_eq!(n, 3, "MC face not a triangle: size={n}");
    }
    // Vertices come as flat f32 xyz — length must divide by 3.
    assert_eq!(out.vertices.len() % 3, 0);
}

#[test]
fn marching_cubes_degenerate_bbox_returns_empty() {
    let mesher = MarchingCubesMesher::new(sphere_evaluator(), 16);
    // Zero-size bbox → degenerate domain → empty output.
    let out = mesher.generate([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], &NoProgress);
    assert!(out.vertices.is_empty());
    assert!(out.face_indices.is_empty());
}

#[test]
fn marching_cubes_sampled_sphere_matches_evaluator_path() {
    let resolution = 16;
    let requested_min = [-1.2, -1.2, -1.2];
    let requested_max = [1.2, 1.2, 1.2];
    let evaluator = sphere_evaluator();
    let expected = MarchingCubesMesher::new(evaluator.clone(), resolution).generate(
        requested_min,
        requested_max,
        &NoProgress,
    );

    // MarchingCubesMesher adds one requested-cell margin before sampling.
    // Reconstruct that exact grid to compare the new pre-sampled entry point
    // against the established evaluator-backed path.
    let margin = (requested_max[0] - requested_min[0]) / resolution as f64;
    let grid_min = [
        requested_min[0] - margin,
        requested_min[1] - margin,
        requested_min[2] - margin,
    ];
    let grid_max = [
        requested_max[0] + margin,
        requested_max[1] + margin,
        requested_max[2] + margin,
    ];
    let n = resolution + 1;
    let mut points = Vec::with_capacity(n * n * n);
    for i in 0..n {
        let x = grid_min[0] + (grid_max[0] - grid_min[0]) * (i as f64 / resolution as f64);
        for j in 0..n {
            let y = grid_min[1] + (grid_max[1] - grid_min[1]) * (j as f64 / resolution as f64);
            for k in 0..n {
                let z = grid_min[2] + (grid_max[2] - grid_min[2]) * (k as f64 / resolution as f64);
                points.push([x, y, z]);
            }
        }
    }
    let values: Vec<f32> = evaluator
        .evaluate_exact(&points)
        .into_iter()
        .map(|v| {
            let stable = if v.abs() < 1e-10 {
                1e-10_f64.copysign(if v < 0.0 { -1.0 } else { 1.0 })
            } else {
                v
            };
            stable as f32
        })
        .collect();

    let actual = marching_cubes_from_grid(&values, grid_min, grid_max, resolution, &NoProgress);

    // Quantising the resident R32Float field can move an interpolated vertex
    // by a few ULPs, but it must not change topology or Blender loop layout.
    assert_eq!(actual.face_indices, expected.face_indices);
    assert_eq!(actual.loop_starts, expected.loop_starts);
    assert_eq!(actual.face_sizes, expected.face_sizes);
    assert_eq!(actual.vertices.len(), expected.vertices.len());
    for (actual, expected) in actual.vertices.iter().zip(&expected.vertices) {
        assert!(
            (actual - expected).abs() <= 2.0e-7,
            "grid vertex drifted: actual={actual}, expected={expected}"
        );
    }
}

#[test]
fn marching_cubes_grid_rejects_invalid_shape_or_domain() {
    let values = vec![1.0f32; 8];

    let wrong_shape = marching_cubes_from_grid(&values[..7], [0.0; 3], [1.0; 3], 1, &NoProgress);
    assert!(wrong_shape.vertices.is_empty());

    let zero_resolution = marching_cubes_from_grid(&values, [0.0; 3], [1.0; 3], 0, &NoProgress);
    assert!(zero_resolution.vertices.is_empty());

    let reversed =
        marching_cubes_from_grid(&values, [0.0, 0.0, 1.0], [1.0, 1.0, 0.0], 1, &NoProgress);
    assert!(reversed.vertices.is_empty());

    let non_finite =
        marching_cubes_from_grid(&values, [0.0, 0.0, f64::NAN], [1.0; 3], 1, &NoProgress);
    assert!(non_finite.vertices.is_empty());

    let infinite_extent = marching_cubes_from_grid(
        &values,
        [-f64::MAX, 0.0, 0.0],
        [f64::MAX, 1.0, 1.0],
        1,
        &NoProgress,
    );
    assert!(infinite_extent.vertices.is_empty());
}

#[test]
fn marching_cubes_grid_uses_exact_bounds_and_x_major_samples() {
    // x=10 plane is inside, x=12 plane is outside. With one cell, every
    // interpolated surface vertex must land exactly halfway at x=11. An
    // implicit one-cell bbox expansion would put it somewhere else.
    let values = [-1.0f32, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0];
    let out = marching_cubes_from_grid(
        &values,
        [10.0, 20.0, 30.0],
        [12.0, 22.0, 32.0],
        1,
        &NoProgress,
    );

    assert_eq!(out.vertices.len(), 4 * 3);
    assert_eq!(out.face_sizes, [3, 3]);
    for vertex in out.vertices.as_chunks::<3>().0 {
        assert_eq!(vertex[0], 11.0);
        assert!((20.0..=22.0).contains(&vertex[1]));
        assert!((30.0..=32.0).contains(&vertex[2]));
    }
}

#[test]
fn dual_contouring_sphere_emits_mesh() {
    let mesher = DualContouringMesher::new(sphere_evaluator(), 16);
    let out = mesher.generate([-1.2, -1.2, -1.2], [1.2, 1.2, 1.2], &NoProgress);
    assert!(!out.vertices.is_empty(), "DC produced no vertices");
    assert!(!out.face_indices.is_empty(), "DC produced no faces");
    assert_eq!(out.vertices.len() % 3, 0);
    // DC emits quads by default (plus potential triangles in degenerate cases).
    for &n in &out.face_sizes {
        assert!(n == 3 || n == 4, "unexpected face size: {n}");
    }
}

#[test]
fn adaptive_dc_sphere_emits_mesh() {
    let mesher = AdaptiveDualContouringMesher::new(sphere_evaluator(), 16, 2, 30.0);
    let out = mesher.generate([-1.2, -1.2, -1.2], [1.2, 1.2, 1.2], &NoProgress);
    assert!(!out.vertices.is_empty(), "adaptive DC produced no vertices");
    assert!(!out.face_indices.is_empty());
    assert_eq!(out.vertices.len() % 3, 0);
}

#[test]
fn mesher_vertex_counts_are_sensible() {
    // Sphere at res=16 should give roughly O(res^2) vertices, not zero and not O(res^3).
    let mesher = MarchingCubesMesher::new(sphere_evaluator(), 16);
    let out = mesher.generate([-1.2, -1.2, -1.2], [1.2, 1.2, 1.2], &NoProgress);
    let vcount = out.vertices.len() / 3;
    assert!(vcount >= 64, "too few verts for res=16 sphere: {vcount}");
    assert!(
        vcount <= 16 * 16 * 16,
        "vertex count exploded past O(res^3): {vcount}"
    );
}

// ---------------------------------------------------------------------------
// QEF solver
// ---------------------------------------------------------------------------

#[test]
fn qef_empty_returns_infinity_error() {
    let q = QEFSolver::new();
    let (pos, err) = q.solve(0.0);
    assert_eq!(pos, [0.0; 3]);
    assert!(err.is_infinite());
}

#[test]
fn qef_single_plane_constraint_minimises_on_plane() {
    // One constraint at x=1.0 with normal +X → any x on the plane should be a valid solution.
    let mut q = QEFSolver::new();
    q.add([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    let (pos, err) = q.solve(1e-6);
    // Residual (n·(x - p))^2 should be ~0 at the solution.
    assert!(err < 1e-6, "residual too large: {err}");
    // The mass point is (1,0,0); with tiny reg the solution should stay near it in x.
    assert!((pos[0] - 1.0).abs() < 1e-3, "x drifted: {pos:?}");
}

#[test]
fn qef_three_orthogonal_planes_converge_to_intersection() {
    // Three planes meeting at (1, 2, 3) with unit normals.
    let mut q = QEFSolver::new();
    q.add([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    q.add([0.0, 2.0, 0.0], [0.0, 1.0, 0.0]);
    q.add([0.0, 0.0, 3.0], [0.0, 0.0, 1.0]);
    let (pos, err) = q.solve(1e-6);
    assert!(err < 1e-6, "residual too large: {err}");
    assert!((pos[0] - 1.0).abs() < 1e-3);
    assert!((pos[1] - 2.0).abs() < 1e-3);
    assert!((pos[2] - 3.0).abs() < 1e-3);
}

#[test]
fn qef_reset_clears_state() {
    let mut q = QEFSolver::new();
    q.add([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    assert_eq!(q.count, 1);
    q.reset();
    assert_eq!(q.count, 0);
    let (_pos, err) = q.solve(0.0);
    assert!(err.is_infinite(), "solve after reset should be infinite");
}

// ---------------------------------------------------------------------------
// Octree helpers
// ---------------------------------------------------------------------------

#[test]
fn octree_corner_keys_cover_unit_cube() {
    // At depth==max_depth, a leaf spans one grid cell.  The 8 corner keys
    // should enclose a unit cube in Morton-key coordinates.
    let keys = compute_corner_keys((0, 0, 0), 4, 4);
    // All 8 corners present and distinct.
    let unique: std::collections::HashSet<_> = keys.iter().collect();
    assert_eq!(unique.len(), 8);
    // Each coord component is either 0 or 1 at leaf level.
    for k in &keys {
        assert!(k.0 == 0 || k.0 == 1);
        assert!(k.1 == 0 || k.1 == 1);
        assert!(k.2 == 0 || k.2 == 1);
    }
}

#[test]
fn octree_corner_keys_scale_with_depth() {
    // At depth 0 under max_depth=4, a "leaf" spans 2^4 = 16 cells → corner
    // offset is 16, not 1.
    let keys = compute_corner_keys((0, 0, 0), 0, 4);
    let span = keys.iter().map(|k| k.0.max(k.1).max(k.2)).max().unwrap();
    assert_eq!(span, 16, "expected 2^4=16 span, got {span}");
}

// ---------------------------------------------------------------------------
// Cached viewport mesh: incremental chunk extraction
// ---------------------------------------------------------------------------

/// Lattice geometry shared by the chunk integration tests.
const CHUNK_LATTICE_N: usize = 33;
const CHUNK_LATTICE_ORIGIN: [f64; 3] = [-2.0, -2.0, -2.0];
const CHUNK_LATTICE_SPACING: f64 = 0.125;

fn chunk_lattice_index(i: usize, j: usize, k: usize) -> usize {
    (i * CHUNK_LATTICE_N + j) * CHUNK_LATTICE_N + k
}

/// Sample the evaluator on the whole lattice, matching the addon's sampling.
fn chunk_lattice_samples(evaluator: &Arc<SDFEvaluator>, offset: [f64; 3]) -> Vec<f32> {
    let n = CHUNK_LATTICE_N;
    let mut points = Vec::with_capacity(n * n * n);
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                points.push([
                    CHUNK_LATTICE_ORIGIN[0] + i as f64 * CHUNK_LATTICE_SPACING - offset[0],
                    CHUNK_LATTICE_ORIGIN[1] + j as f64 * CHUNK_LATTICE_SPACING - offset[1],
                    CHUNK_LATTICE_ORIGIN[2] + k as f64 * CHUNK_LATTICE_SPACING - offset[2],
                ]);
            }
        }
    }
    evaluator
        .evaluate_exact(&points)
        .into_iter()
        .map(|v| v as f32)
        .collect()
}

fn chunk_block(index: [usize; 3], cells: usize) -> ChunkLayout {
    let lattice_cells = CHUNK_LATTICE_N - 1;
    let mut layout = ChunkLayout {
        dims: [0; 3],
        block_base: [0; 3],
        owned_lo: [0; 3],
        owned_cells: [0; 3],
        origin: CHUNK_LATTICE_ORIGIN,
        spacing: CHUNK_LATTICE_SPACING,
    };
    for axis in 0..3 {
        let cell_lo = index[axis] * cells;
        let owned = cells.min(lattice_cells - cell_lo);
        let lo_halo = usize::from(cell_lo > 0);
        let hi_halo = usize::from(cell_lo + owned < lattice_cells);
        layout.block_base[axis] = cell_lo - lo_halo;
        layout.owned_lo[axis] = lo_halo;
        layout.owned_cells[axis] = owned;
        layout.dims[axis] = owned + 1 + lo_halo + hi_halo;
    }
    layout
}

fn chunk_values(values: &[f32], layout: &ChunkLayout) -> Vec<f32> {
    let mut out = Vec::with_capacity(layout.dims[0] * layout.dims[1] * layout.dims[2]);
    for i in 0..layout.dims[0] {
        for j in 0..layout.dims[1] {
            for k in 0..layout.dims[2] {
                out.push(
                    values[chunk_lattice_index(
                        layout.block_base[0] + i,
                        layout.block_base[1] + j,
                        layout.block_base[2] + k,
                    )],
                );
            }
        }
    }
    out
}

fn chunk_indices(cells: usize) -> Vec<[usize; 3]> {
    let counts = (CHUNK_LATTICE_N - 1).div_ceil(cells);
    let mut out = Vec::new();
    for x in 0..counts {
        for y in 0..counts {
            for z in 0..counts {
                out.push([x, y, z]);
            }
        }
    }
    out
}

/// Canonical triangle multiset: corner positions AND their normals, so a
/// comparison catches a moved vertex and a differently-shaded seam alike.
fn chunk_triangles(mesh: &ChunkMeshOutput) -> Vec<[[u32; 6]; 3]> {
    let mut out: Vec<[[u32; 6]; 3]> = mesh
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|tri| {
            let corner = |index: i32| {
                let base = index as usize * 3;
                [
                    mesh.vertices[base].to_bits(),
                    mesh.vertices[base + 1].to_bits(),
                    mesh.vertices[base + 2].to_bits(),
                    mesh.normals[base].to_bits(),
                    mesh.normals[base + 1].to_bits(),
                    mesh.normals[base + 2].to_bits(),
                ]
            };
            let mut corners = [corner(tri[0]), corner(tri[1]), corner(tri[2])];
            corners.sort_unstable();
            corners
        })
        .collect();
    out.sort_unstable();
    out
}

fn chunk_all(values: &[f32], cells: usize) -> Vec<ChunkMeshOutput> {
    chunk_indices(cells)
        .into_iter()
        .map(|index| {
            let layout = chunk_block(index, cells);
            marching_cubes_chunk(&chunk_values(values, &layout), layout, &NoProgress)
        })
        .collect()
}

fn chunk_whole(values: &[f32]) -> ChunkMeshOutput {
    let layout = ChunkLayout {
        dims: [CHUNK_LATTICE_N; 3],
        block_base: [0; 3],
        owned_lo: [0; 3],
        owned_cells: [CHUNK_LATTICE_N - 1; 3],
        origin: CHUNK_LATTICE_ORIGIN,
        spacing: CHUNK_LATTICE_SPACING,
    };
    marching_cubes_chunk(values, layout, &NoProgress)
}

#[test]
fn chunked_extraction_of_a_real_evaluator_field_equals_the_whole_lattice() {
    let evaluator = sphere_evaluator();
    let values = chunk_lattice_samples(&evaluator, [0.0; 3]);
    let whole = chunk_whole(&values);
    assert!(!whole.indices.is_empty(), "fixture produced no surface");

    for cells in [4usize, 8, 16] {
        let chunked = chunk_all(&values, cells);
        let mut union: Vec<_> = chunked.iter().flat_map(chunk_triangles).collect();
        union.sort_unstable();
        assert_eq!(
            union,
            chunk_triangles(&whole),
            "chunk size {cells} did not reproduce the whole-lattice extraction"
        );
        assert_eq!(
            chunked.iter().map(|c| c.surface_cells).sum::<u32>(),
            whole.surface_cells
        );
    }
}

/// The Phase-2 acceptance property: after a LOCAL field change, re-extracting
/// only the chunks that overlap the change and keeping the rest produces the
/// same mesh as a complete fresh extraction of the changed field.
#[test]
fn rebuilding_only_the_dirty_chunks_matches_a_fresh_full_extraction() {
    let cells = 8usize;
    let evaluator = sphere_evaluator();
    let before = chunk_lattice_samples(&evaluator, [0.0; 3]);
    // A local edit: union a small ball near the sphere's +x surface. The
    // union only changes samples where the ball is the closer surface, so most
    // of the lattice keeps byte-identical values -- exactly the shape of edit
    // the renderer's dirty-region record reports.
    let ball_center = [0.9f64, 0.0, 0.0];
    let ball_radius = 0.3f64;
    let mut after = before.clone();
    for i in 0..CHUNK_LATTICE_N {
        for j in 0..CHUNK_LATTICE_N {
            for k in 0..CHUNK_LATTICE_N {
                let p = [
                    CHUNK_LATTICE_ORIGIN[0] + i as f64 * CHUNK_LATTICE_SPACING,
                    CHUNK_LATTICE_ORIGIN[1] + j as f64 * CHUNK_LATTICE_SPACING,
                    CHUNK_LATTICE_ORIGIN[2] + k as f64 * CHUNK_LATTICE_SPACING,
                ];
                let d = ((p[0] - ball_center[0]).powi(2)
                    + (p[1] - ball_center[1]).powi(2)
                    + (p[2] - ball_center[2]).powi(2))
                .sqrt()
                    - ball_radius;
                let index = chunk_lattice_index(i, j, k);
                after[index] = after[index].min(d as f32);
            }
        }
    }

    let mut retained: std::collections::HashMap<[usize; 3], ChunkMeshOutput> = chunk_indices(cells)
        .into_iter()
        .map(|index| {
            let layout = chunk_block(index, cells);
            (
                index,
                marching_cubes_chunk(&chunk_values(&before, &layout), layout, &NoProgress),
            )
        })
        .collect();

    // Derive the dirty chunk set the way the renderer's record would: any
    // chunk whose OWNED cells or halo read a sample that changed.
    let mut dirty: std::collections::HashSet<[usize; 3]> = std::collections::HashSet::new();
    for index in chunk_indices(cells) {
        let layout = chunk_block(index, cells);
        if chunk_values(&before, &layout) != chunk_values(&after, &layout) {
            dirty.insert(index);
        }
    }
    assert!(
        !dirty.is_empty(),
        "the fixture must actually change something"
    );
    assert!(
        dirty.len() < chunk_indices(cells).len(),
        "a local change must leave chunks untouched, otherwise this proves nothing"
    );

    for index in &dirty {
        let layout = chunk_block(*index, cells);
        retained.insert(
            *index,
            marching_cubes_chunk(&chunk_values(&after, &layout), layout, &NoProgress),
        );
    }

    let mut incremental: Vec<_> = retained.values().flat_map(chunk_triangles).collect();
    incremental.sort_unstable();
    let mut fresh: Vec<_> = chunk_all(&after, cells)
        .iter()
        .flat_map(chunk_triangles)
        .collect();
    fresh.sort_unstable();
    assert_eq!(
        incremental, fresh,
        "an incremental rebuild diverged from a fresh full extraction"
    );
    assert_eq!(incremental, chunk_triangles(&chunk_whole(&after)));
}
