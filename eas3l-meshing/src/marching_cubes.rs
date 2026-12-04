// Marching Cubes mesh generator from SDF with embedded lookup tables.
// Ported from Python: convert/marching_cubes/mesher.py + tables.py

use crate::field::MeshField;
use crate::mesher::{try_stream_sdf_lattice, MeshOutput, ProgressCallback, SAMPLE_BATCH};
use eas3l_sdf::evaluator::{SDFEvaluator, TapeError};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Lookup tables (copied verbatim from tables.py)
// ---------------------------------------------------------------------------

/// Cube corner offsets in (x, y, z) order.
pub(crate) const CORNER_OFFSETS: [[usize; 3]; 8] = [
    [0, 0, 0], // 0
    [1, 0, 0], // 1
    [1, 1, 0], // 2
    [0, 1, 0], // 3
    [0, 0, 1], // 4
    [1, 0, 1], // 5
    [1, 1, 1], // 6
    [0, 1, 1], // 7
];

/// Edge vertex indices — each edge connects two cube corners.
pub(crate) const EDGE_VERTICES: [[usize; 2]; 12] = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0], // Bottom face (z=0)
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 4], // Top face (z=1)
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7], // Vertical edges
];

/// For each of 12 MC edges: (axis, di, dj, dk) identifying the lower
/// grid vertex of the edge relative to cell (i, j, k). An edge cache keys on
/// `(axis, i+di, j+dj, k+dk)`; note `di` is 0 for every X edge and 0 or 1
/// for Y/Z edges, so a cell in layer `i` only reaches lattice planes `i` and
/// `i+1` (what lets `triangulate_grid` keep just two planes resident).
pub(crate) const EDGE_CACHE_INFO: [(usize, usize, usize, usize); 12] = [
    (0, 0, 0, 0), // edge 0:  X-axis, lower at (i, j, k)
    (1, 1, 0, 0), // edge 1:  Y-axis, lower at (i+1, j, k)
    (0, 0, 1, 0), // edge 2:  X-axis, lower at (i, j+1, k)
    (1, 0, 0, 0), // edge 3:  Y-axis, lower at (i, j, k)
    (0, 0, 0, 1), // edge 4:  X-axis, lower at (i, j, k+1)
    (1, 1, 0, 1), // edge 5:  Y-axis, lower at (i+1, j, k+1)
    (0, 0, 1, 1), // edge 6:  X-axis, lower at (i, j+1, k+1)
    (1, 0, 0, 1), // edge 7:  Y-axis, lower at (i, j, k+1)
    (2, 0, 0, 0), // edge 8:  Z-axis, lower at (i, j, k)
    (2, 1, 0, 0), // edge 9:  Z-axis, lower at (i+1, j, k)
    (2, 1, 1, 0), // edge 10: Z-axis, lower at (i+1, j+1, k)
    (2, 0, 1, 0), // edge 11: Z-axis, lower at (i, j+1, k)
];

/// Edge table — for each of 256 cube configs, a 12-bit mask of active edges.
pub(crate) const EDGE_TABLE: [u16; 256] = [
    0x000, 0x109, 0x203, 0x30a, 0x406, 0x50f, 0x605, 0x70c, 0x80c, 0x905, 0xa0f, 0xb06, 0xc0a,
    0xd03, 0xe09, 0xf00, 0x190, 0x099, 0x393, 0x29a, 0x596, 0x49f, 0x795, 0x69c, 0x99c, 0x895,
    0xb9f, 0xa96, 0xd9a, 0xc93, 0xf99, 0xe90, 0x230, 0x339, 0x033, 0x13a, 0x636, 0x73f, 0x435,
    0x53c, 0xa3c, 0xb35, 0x83f, 0x936, 0xe3a, 0xf33, 0xc39, 0xd30, 0x3a0, 0x2a9, 0x1a3, 0x0aa,
    0x7a6, 0x6af, 0x5a5, 0x4ac, 0xbac, 0xaa5, 0x9af, 0x8a6, 0xfaa, 0xea3, 0xda9, 0xca0, 0x460,
    0x569, 0x663, 0x76a, 0x066, 0x16f, 0x265, 0x36c, 0xc6c, 0xd65, 0xe6f, 0xf66, 0x86a, 0x963,
    0xa69, 0xb60, 0x5f0, 0x4f9, 0x7f3, 0x6fa, 0x1f6, 0x0ff, 0x3f5, 0x2fc, 0xdfc, 0xcf5, 0xfff,
    0xef6, 0x9fa, 0x8f3, 0xbf9, 0xaf0, 0x650, 0x759, 0x453, 0x55a, 0x256, 0x35f, 0x055, 0x15c,
    0xe5c, 0xf55, 0xc5f, 0xd56, 0xa5a, 0xb53, 0x859, 0x950, 0x7c0, 0x6c9, 0x5c3, 0x4ca, 0x3c6,
    0x2cf, 0x1c5, 0x0cc, 0xfcc, 0xec5, 0xdcf, 0xcc6, 0xbca, 0xac3, 0x9c9, 0x8c0, 0x8c0, 0x9c9,
    0xac3, 0xbca, 0xcc6, 0xdcf, 0xec5, 0xfcc, 0x0cc, 0x1c5, 0x2cf, 0x3c6, 0x4ca, 0x5c3, 0x6c9,
    0x7c0, 0x950, 0x859, 0xb53, 0xa5a, 0xd56, 0xc5f, 0xf55, 0xe5c, 0x15c, 0x055, 0x35f, 0x256,
    0x55a, 0x453, 0x759, 0x650, 0xaf0, 0xbf9, 0x8f3, 0x9fa, 0xef6, 0xfff, 0xcf5, 0xdfc, 0x2fc,
    0x3f5, 0x0ff, 0x1f6, 0x6fa, 0x7f3, 0x4f9, 0x5f0, 0xb60, 0xa69, 0x963, 0x86a, 0xf66, 0xe6f,
    0xd65, 0xc6c, 0x36c, 0x265, 0x16f, 0x066, 0x76a, 0x663, 0x569, 0x460, 0xca0, 0xda9, 0xea3,
    0xfaa, 0x8a6, 0x9af, 0xaa5, 0xbac, 0x4ac, 0x5a5, 0x6af, 0x7a6, 0x0aa, 0x1a3, 0x2a9, 0x3a0,
    0xd30, 0xc39, 0xf33, 0xe3a, 0x936, 0x83f, 0xb35, 0xa3c, 0x53c, 0x435, 0x73f, 0x636, 0x13a,
    0x033, 0x339, 0x230, 0xe90, 0xf99, 0xc93, 0xd9a, 0xa96, 0xb9f, 0x895, 0x99c, 0x69c, 0x795,
    0x49f, 0x596, 0x29a, 0x393, 0x099, 0x190, 0xf00, 0xe09, 0xd03, 0xc0a, 0xb06, 0xa0f, 0x905,
    0x80c, 0x70c, 0x605, 0x50f, 0x406, 0x30a, 0x203, 0x109, 0x000,
];

/// Triangle table — for each of 256 cube configs, up to 5 triangles
/// (edge indices forming triangles, -1 terminates).
pub(crate) const TRI_TABLE: [[i8; 16]; 256] = [
    [
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    ],
    [0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 8, 3, 9, 8, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 2, 10, 0, 2, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 8, 3, 2, 10, 8, 10, 9, 8, -1, -1, -1, -1, -1, -1, -1],
    [3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 11, 2, 8, 11, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 9, 0, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 11, 2, 1, 9, 11, 9, 8, 11, -1, -1, -1, -1, -1, -1, -1],
    [3, 10, 1, 11, 10, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 10, 1, 0, 8, 10, 8, 11, 10, -1, -1, -1, -1, -1, -1, -1],
    [3, 9, 0, 3, 11, 9, 11, 10, 9, -1, -1, -1, -1, -1, -1, -1],
    [9, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 3, 0, 7, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 9, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 1, 9, 4, 7, 1, 7, 3, 1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 4, 7, 3, 0, 4, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1],
    [9, 2, 10, 9, 0, 2, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1],
    [2, 10, 9, 2, 9, 7, 2, 7, 3, 7, 9, 4, -1, -1, -1, -1],
    [8, 4, 7, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [11, 4, 7, 11, 2, 4, 2, 0, 4, -1, -1, -1, -1, -1, -1, -1],
    [9, 0, 1, 8, 4, 7, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1],
    [4, 7, 11, 9, 4, 11, 9, 11, 2, 9, 2, 1, -1, -1, -1, -1],
    [3, 10, 1, 3, 11, 10, 7, 8, 4, -1, -1, -1, -1, -1, -1, -1],
    [1, 11, 10, 1, 4, 11, 1, 0, 4, 7, 11, 4, -1, -1, -1, -1],
    [4, 7, 8, 9, 0, 11, 9, 11, 10, 11, 0, 3, -1, -1, -1, -1],
    [4, 7, 11, 4, 11, 9, 9, 11, 10, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 4, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 5, 4, 1, 5, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [8, 5, 4, 8, 3, 5, 3, 1, 5, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 8, 1, 2, 10, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1],
    [5, 2, 10, 5, 4, 2, 4, 0, 2, -1, -1, -1, -1, -1, -1, -1],
    [2, 10, 5, 3, 2, 5, 3, 5, 4, 3, 4, 8, -1, -1, -1, -1],
    [9, 5, 4, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 11, 2, 0, 8, 11, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1],
    [0, 5, 4, 0, 1, 5, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1],
    [2, 1, 5, 2, 5, 8, 2, 8, 11, 4, 8, 5, -1, -1, -1, -1],
    [10, 3, 11, 10, 1, 3, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1],
    [4, 9, 5, 0, 8, 1, 8, 10, 1, 8, 11, 10, -1, -1, -1, -1],
    [5, 4, 0, 5, 0, 11, 5, 11, 10, 11, 0, 3, -1, -1, -1, -1],
    [5, 4, 8, 5, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1],
    [9, 7, 8, 5, 7, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 3, 0, 9, 5, 3, 5, 7, 3, -1, -1, -1, -1, -1, -1, -1],
    [0, 7, 8, 0, 1, 7, 1, 5, 7, -1, -1, -1, -1, -1, -1, -1],
    [1, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 7, 8, 9, 5, 7, 10, 1, 2, -1, -1, -1, -1, -1, -1, -1],
    [10, 1, 2, 9, 5, 0, 5, 3, 0, 5, 7, 3, -1, -1, -1, -1],
    [8, 0, 2, 8, 2, 5, 8, 5, 7, 10, 5, 2, -1, -1, -1, -1],
    [2, 10, 5, 2, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1],
    [7, 9, 5, 7, 8, 9, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 7, 9, 7, 2, 9, 2, 0, 2, 7, 11, -1, -1, -1, -1],
    [2, 3, 11, 0, 1, 8, 1, 7, 8, 1, 5, 7, -1, -1, -1, -1],
    [11, 2, 1, 11, 1, 7, 7, 1, 5, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 8, 8, 5, 7, 10, 1, 3, 10, 3, 11, -1, -1, -1, -1],
    [5, 7, 0, 5, 0, 9, 7, 11, 0, 1, 0, 10, 11, 10, 0, -1],
    [11, 10, 0, 11, 0, 3, 10, 5, 0, 8, 0, 7, 5, 7, 0, -1],
    [11, 10, 5, 7, 11, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 0, 1, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 8, 3, 1, 9, 8, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1],
    [1, 6, 5, 2, 6, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 6, 5, 1, 2, 6, 3, 0, 8, -1, -1, -1, -1, -1, -1, -1],
    [9, 6, 5, 9, 0, 6, 0, 2, 6, -1, -1, -1, -1, -1, -1, -1],
    [5, 9, 8, 5, 8, 2, 5, 2, 6, 3, 2, 8, -1, -1, -1, -1],
    [2, 3, 11, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [11, 0, 8, 11, 2, 0, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 9, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1],
    [5, 10, 6, 1, 9, 2, 9, 11, 2, 9, 8, 11, -1, -1, -1, -1],
    [6, 3, 11, 6, 5, 3, 5, 1, 3, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 11, 0, 11, 5, 0, 5, 1, 5, 11, 6, -1, -1, -1, -1],
    [3, 11, 6, 0, 3, 6, 0, 6, 5, 0, 5, 9, -1, -1, -1, -1],
    [6, 5, 9, 6, 9, 11, 11, 9, 8, -1, -1, -1, -1, -1, -1, -1],
    [5, 10, 6, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 3, 0, 4, 7, 3, 6, 5, 10, -1, -1, -1, -1, -1, -1, -1],
    [1, 9, 0, 5, 10, 6, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1],
    [10, 6, 5, 1, 9, 7, 1, 7, 3, 7, 9, 4, -1, -1, -1, -1],
    [6, 1, 2, 6, 5, 1, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 5, 5, 2, 6, 3, 0, 4, 3, 4, 7, -1, -1, -1, -1],
    [8, 4, 7, 9, 0, 5, 0, 6, 5, 0, 2, 6, -1, -1, -1, -1],
    [7, 3, 9, 7, 9, 4, 3, 2, 9, 5, 9, 6, 2, 6, 9, -1],
    [3, 11, 2, 7, 8, 4, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1],
    [5, 10, 6, 4, 7, 2, 4, 2, 0, 2, 7, 11, -1, -1, -1, -1],
    [0, 1, 9, 4, 7, 8, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1],
    [9, 2, 1, 9, 11, 2, 9, 4, 11, 7, 11, 4, 5, 10, 6, -1],
    [8, 4, 7, 3, 11, 5, 3, 5, 1, 5, 11, 6, -1, -1, -1, -1],
    [5, 1, 11, 5, 11, 6, 1, 0, 11, 7, 11, 4, 0, 4, 11, -1],
    [0, 5, 9, 0, 6, 5, 0, 3, 6, 11, 6, 3, 8, 4, 7, -1],
    [6, 5, 9, 6, 9, 11, 4, 7, 9, 7, 11, 9, -1, -1, -1, -1],
    [10, 4, 9, 6, 4, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 10, 6, 4, 9, 10, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1],
    [10, 0, 1, 10, 6, 0, 6, 4, 0, -1, -1, -1, -1, -1, -1, -1],
    [8, 3, 1, 8, 1, 6, 8, 6, 4, 6, 1, 10, -1, -1, -1, -1],
    [1, 4, 9, 1, 2, 4, 2, 6, 4, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 8, 1, 2, 9, 2, 4, 9, 2, 6, 4, -1, -1, -1, -1],
    [0, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [8, 3, 2, 8, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1],
    [10, 4, 9, 10, 6, 4, 11, 2, 3, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 2, 2, 8, 11, 4, 9, 10, 4, 10, 6, -1, -1, -1, -1],
    [3, 11, 2, 0, 1, 6, 0, 6, 4, 6, 1, 10, -1, -1, -1, -1],
    [6, 4, 1, 6, 1, 10, 4, 8, 1, 2, 1, 11, 8, 11, 1, -1],
    [9, 6, 4, 9, 3, 6, 9, 1, 3, 11, 6, 3, -1, -1, -1, -1],
    [8, 11, 1, 8, 1, 0, 11, 6, 1, 9, 1, 4, 6, 4, 1, -1],
    [3, 11, 6, 3, 6, 0, 0, 6, 4, -1, -1, -1, -1, -1, -1, -1],
    [6, 4, 8, 11, 6, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [7, 10, 6, 7, 8, 10, 8, 9, 10, -1, -1, -1, -1, -1, -1, -1],
    [0, 7, 3, 0, 10, 7, 0, 9, 10, 6, 7, 10, -1, -1, -1, -1],
    [10, 6, 7, 1, 10, 7, 1, 7, 8, 1, 8, 0, -1, -1, -1, -1],
    [10, 6, 7, 10, 7, 1, 1, 7, 3, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 6, 1, 6, 8, 1, 8, 9, 8, 6, 7, -1, -1, -1, -1],
    [2, 6, 9, 2, 9, 1, 6, 7, 9, 0, 9, 3, 7, 3, 9, -1],
    [7, 8, 0, 7, 0, 6, 6, 0, 2, -1, -1, -1, -1, -1, -1, -1],
    [7, 3, 2, 6, 7, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 3, 11, 10, 6, 8, 10, 8, 9, 8, 6, 7, -1, -1, -1, -1],
    [2, 0, 7, 2, 7, 11, 0, 9, 7, 6, 7, 10, 9, 10, 7, -1],
    [1, 8, 0, 1, 7, 8, 1, 10, 7, 6, 7, 10, 2, 3, 11, -1],
    [11, 2, 1, 11, 1, 7, 10, 6, 1, 6, 7, 1, -1, -1, -1, -1],
    [8, 9, 6, 8, 6, 7, 9, 1, 6, 11, 6, 3, 1, 3, 6, -1],
    [0, 9, 1, 11, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [7, 8, 0, 7, 0, 6, 3, 11, 0, 11, 6, 0, -1, -1, -1, -1],
    [7, 11, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 8, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 9, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [8, 1, 9, 8, 3, 1, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1],
    [10, 1, 2, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 3, 0, 8, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1],
    [2, 9, 0, 2, 10, 9, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1],
    [6, 11, 7, 2, 10, 3, 10, 8, 3, 10, 9, 8, -1, -1, -1, -1],
    [7, 2, 3, 6, 2, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [7, 0, 8, 7, 6, 0, 6, 2, 0, -1, -1, -1, -1, -1, -1, -1],
    [2, 7, 6, 2, 3, 7, 0, 1, 9, -1, -1, -1, -1, -1, -1, -1],
    [1, 6, 2, 1, 8, 6, 1, 9, 8, 8, 7, 6, -1, -1, -1, -1],
    [10, 7, 6, 10, 1, 7, 1, 3, 7, -1, -1, -1, -1, -1, -1, -1],
    [10, 7, 6, 1, 7, 10, 1, 8, 7, 1, 0, 8, -1, -1, -1, -1],
    [0, 3, 7, 0, 7, 10, 0, 10, 9, 6, 10, 7, -1, -1, -1, -1],
    [7, 6, 10, 7, 10, 8, 8, 10, 9, -1, -1, -1, -1, -1, -1, -1],
    [6, 8, 4, 11, 8, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 6, 11, 3, 0, 6, 0, 4, 6, -1, -1, -1, -1, -1, -1, -1],
    [8, 6, 11, 8, 4, 6, 9, 0, 1, -1, -1, -1, -1, -1, -1, -1],
    [9, 4, 6, 9, 6, 3, 9, 3, 1, 11, 3, 6, -1, -1, -1, -1],
    [6, 8, 4, 6, 11, 8, 2, 10, 1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 3, 0, 11, 0, 6, 11, 0, 4, 6, -1, -1, -1, -1],
    [4, 11, 8, 4, 6, 11, 0, 2, 9, 2, 10, 9, -1, -1, -1, -1],
    [10, 9, 3, 10, 3, 2, 9, 4, 3, 11, 3, 6, 4, 6, 3, -1],
    [8, 2, 3, 8, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1],
    [0, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 9, 0, 2, 3, 4, 2, 4, 6, 4, 3, 8, -1, -1, -1, -1],
    [1, 9, 4, 1, 4, 2, 2, 4, 6, -1, -1, -1, -1, -1, -1, -1],
    [8, 1, 3, 8, 6, 1, 8, 4, 6, 6, 10, 1, -1, -1, -1, -1],
    [10, 1, 0, 10, 0, 6, 6, 0, 4, -1, -1, -1, -1, -1, -1, -1],
    [4, 6, 3, 4, 3, 8, 6, 10, 3, 0, 3, 9, 10, 9, 3, -1],
    [10, 9, 4, 6, 10, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 9, 5, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 4, 9, 5, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1],
    [5, 0, 1, 5, 4, 0, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1],
    [11, 7, 6, 8, 3, 4, 3, 5, 4, 3, 1, 5, -1, -1, -1, -1],
    [9, 5, 4, 10, 1, 2, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1],
    [6, 11, 7, 1, 2, 10, 0, 8, 3, 4, 9, 5, -1, -1, -1, -1],
    [7, 6, 11, 5, 4, 10, 4, 2, 10, 4, 0, 2, -1, -1, -1, -1],
    [3, 4, 8, 3, 5, 4, 3, 2, 5, 10, 5, 2, 11, 7, 6, -1],
    [7, 2, 3, 7, 6, 2, 5, 4, 9, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 4, 0, 8, 6, 0, 6, 2, 6, 8, 7, -1, -1, -1, -1],
    [3, 6, 2, 3, 7, 6, 1, 5, 0, 5, 4, 0, -1, -1, -1, -1],
    [6, 2, 8, 6, 8, 7, 2, 1, 8, 4, 8, 5, 1, 5, 8, -1],
    [9, 5, 4, 10, 1, 6, 1, 7, 6, 1, 3, 7, -1, -1, -1, -1],
    [1, 6, 10, 1, 7, 6, 1, 0, 7, 8, 7, 0, 9, 5, 4, -1],
    [4, 0, 10, 4, 10, 5, 0, 3, 10, 6, 10, 7, 3, 7, 10, -1],
    [7, 6, 10, 7, 10, 8, 5, 4, 10, 4, 8, 10, -1, -1, -1, -1],
    [6, 9, 5, 6, 11, 9, 11, 8, 9, -1, -1, -1, -1, -1, -1, -1],
    [3, 6, 11, 0, 6, 3, 0, 5, 6, 0, 9, 5, -1, -1, -1, -1],
    [0, 11, 8, 0, 5, 11, 0, 1, 5, 5, 6, 11, -1, -1, -1, -1],
    [6, 11, 3, 6, 3, 5, 5, 3, 1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 9, 5, 11, 9, 11, 8, 11, 5, 6, -1, -1, -1, -1],
    [0, 11, 3, 0, 6, 11, 0, 9, 6, 5, 6, 9, 1, 2, 10, -1],
    [11, 8, 5, 11, 5, 6, 8, 0, 5, 10, 5, 2, 0, 2, 5, -1],
    [6, 11, 3, 6, 3, 5, 2, 10, 3, 10, 5, 3, -1, -1, -1, -1],
    [5, 8, 9, 5, 2, 8, 5, 6, 2, 3, 8, 2, -1, -1, -1, -1],
    [9, 5, 6, 9, 6, 0, 0, 6, 2, -1, -1, -1, -1, -1, -1, -1],
    [1, 5, 8, 1, 8, 0, 5, 6, 8, 3, 8, 2, 6, 2, 8, -1],
    [1, 5, 6, 2, 1, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 3, 6, 1, 6, 10, 3, 8, 6, 5, 6, 9, 8, 9, 6, -1],
    [10, 1, 0, 10, 0, 6, 9, 5, 0, 5, 6, 0, -1, -1, -1, -1],
    [0, 3, 8, 5, 6, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [10, 5, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [11, 5, 10, 7, 5, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [11, 5, 10, 11, 7, 5, 8, 3, 0, -1, -1, -1, -1, -1, -1, -1],
    [5, 11, 7, 5, 10, 11, 1, 9, 0, -1, -1, -1, -1, -1, -1, -1],
    [10, 7, 5, 10, 11, 7, 9, 8, 1, 8, 3, 1, -1, -1, -1, -1],
    [11, 1, 2, 11, 7, 1, 7, 5, 1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 1, 2, 7, 1, 7, 5, 7, 2, 11, -1, -1, -1, -1],
    [9, 7, 5, 9, 2, 7, 9, 0, 2, 2, 11, 7, -1, -1, -1, -1],
    [7, 5, 2, 7, 2, 11, 5, 9, 2, 3, 2, 8, 9, 8, 2, -1],
    [2, 5, 10, 2, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1],
    [8, 2, 0, 8, 5, 2, 8, 7, 5, 10, 2, 5, -1, -1, -1, -1],
    [9, 0, 1, 5, 10, 3, 5, 3, 7, 3, 10, 2, -1, -1, -1, -1],
    [9, 8, 2, 9, 2, 1, 8, 7, 2, 10, 2, 5, 7, 5, 2, -1],
    [1, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 7, 0, 7, 1, 1, 7, 5, -1, -1, -1, -1, -1, -1, -1],
    [9, 0, 3, 9, 3, 5, 5, 3, 7, -1, -1, -1, -1, -1, -1, -1],
    [9, 8, 7, 5, 9, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [5, 8, 4, 5, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1],
    [5, 0, 4, 5, 11, 0, 5, 10, 11, 11, 3, 0, -1, -1, -1, -1],
    [0, 1, 9, 8, 4, 10, 8, 10, 11, 10, 4, 5, -1, -1, -1, -1],
    [10, 11, 4, 10, 4, 5, 11, 3, 4, 9, 4, 1, 3, 1, 4, -1],
    [2, 5, 1, 2, 8, 5, 2, 11, 8, 4, 5, 8, -1, -1, -1, -1],
    [0, 4, 11, 0, 11, 3, 4, 5, 11, 2, 11, 1, 5, 1, 11, -1],
    [0, 2, 5, 0, 5, 9, 2, 11, 5, 4, 5, 8, 11, 8, 5, -1],
    [9, 4, 5, 2, 11, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 5, 10, 3, 5, 2, 3, 4, 5, 3, 8, 4, -1, -1, -1, -1],
    [5, 10, 2, 5, 2, 4, 4, 2, 0, -1, -1, -1, -1, -1, -1, -1],
    [3, 10, 2, 3, 5, 10, 3, 8, 5, 4, 5, 8, 0, 1, 9, -1],
    [5, 10, 2, 5, 2, 4, 1, 9, 2, 9, 4, 2, -1, -1, -1, -1],
    [8, 4, 5, 8, 5, 3, 3, 5, 1, -1, -1, -1, -1, -1, -1, -1],
    [0, 4, 5, 1, 0, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [8, 4, 5, 8, 5, 3, 9, 0, 5, 0, 3, 5, -1, -1, -1, -1],
    [9, 4, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 11, 7, 4, 9, 11, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 4, 9, 7, 9, 11, 7, 9, 10, 11, -1, -1, -1, -1],
    [1, 10, 11, 1, 11, 4, 1, 4, 0, 7, 4, 11, -1, -1, -1, -1],
    [3, 1, 4, 3, 4, 8, 1, 10, 4, 7, 4, 11, 10, 11, 4, -1],
    [4, 11, 7, 9, 11, 4, 9, 2, 11, 9, 1, 2, -1, -1, -1, -1],
    [9, 7, 4, 9, 11, 7, 9, 1, 11, 2, 11, 1, 0, 8, 3, -1],
    [11, 7, 4, 11, 4, 2, 2, 4, 0, -1, -1, -1, -1, -1, -1, -1],
    [11, 7, 4, 11, 4, 2, 8, 3, 4, 3, 2, 4, -1, -1, -1, -1],
    [2, 9, 10, 2, 7, 9, 2, 3, 7, 7, 4, 9, -1, -1, -1, -1],
    [9, 10, 7, 9, 7, 4, 10, 2, 7, 8, 7, 0, 2, 0, 7, -1],
    [3, 7, 10, 3, 10, 2, 7, 4, 10, 1, 10, 0, 4, 0, 10, -1],
    [1, 10, 2, 8, 7, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 9, 1, 4, 1, 7, 7, 1, 3, -1, -1, -1, -1, -1, -1, -1],
    [4, 9, 1, 4, 1, 7, 0, 8, 1, 8, 7, 1, -1, -1, -1, -1],
    [4, 0, 3, 7, 4, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 8, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 9, 3, 9, 11, 11, 9, 10, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 10, 0, 10, 8, 8, 10, 11, -1, -1, -1, -1, -1, -1, -1],
    [3, 1, 10, 11, 3, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 11, 1, 11, 9, 9, 11, 8, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 9, 3, 9, 11, 1, 2, 9, 2, 11, 9, -1, -1, -1, -1],
    [0, 2, 11, 8, 0, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 2, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 3, 8, 2, 8, 10, 10, 8, 9, -1, -1, -1, -1, -1, -1, -1],
    [9, 10, 2, 0, 9, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 3, 8, 2, 8, 10, 0, 1, 8, 1, 10, 8, -1, -1, -1, -1],
    [1, 10, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 3, 8, 9, 1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 9, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 3, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    ],
];

// ---------------------------------------------------------------------------
// Mesher
// ---------------------------------------------------------------------------

fn empty_mesh() -> MeshOutput {
    MeshOutput {
        vertices: Vec::new(),
        face_indices: Vec::new(),
        face_sizes: Vec::new(),
        loop_starts: Vec::new(),
    }
}

fn grid_point_count(resolution: usize) -> Option<usize> {
    let n = resolution.checked_add(1)?;
    n.checked_mul(n)?.checked_mul(n)
}

fn valid_grid_domain(bbox_min: &[f64; 3], bbox_max: &[f64; 3]) -> bool {
    bbox_min.iter().zip(bbox_max).all(|(&lo, &hi)| {
        let extent = hi - lo;
        lo.is_finite() && hi.is_finite() && extent.is_finite() && extent > 0.0
    })
}

/// Triangulate an already-sampled uniform scalar grid with Marching Cubes.
///
/// `values` contains `(resolution + 1)^3` samples in x-major order:
/// `i * n * n + j * n + k`, where `n = resolution + 1`. `bbox_min` and
/// `bbox_max` are the exact positions of the first and last sample; unlike
/// [`MarchingCubesMesher::generate`], this function does not expand them.
///
/// Invalid dimensions or a non-finite/degenerate domain return an empty mesh.
/// Callers crossing an FFI boundary should validate inputs first so they can
/// report a useful error instead of treating an empty mesh as valid output.
pub fn marching_cubes_from_grid(
    values: &[f32],
    bbox_min: [f64; 3],
    bbox_max: [f64; 3],
    resolution: usize,
    progress: &dyn ProgressCallback,
) -> MeshOutput {
    if resolution == 0
        || grid_point_count(resolution) != Some(values.len())
        || !valid_grid_domain(&bbox_min, &bbox_max)
    {
        return empty_mesh();
    }

    triangulate_grid(values, &bbox_min, &bbox_max, resolution, progress)
}

/// Triangulate a whole resident grid (the resident-brick path), one cell
/// layer at a time through [`Triangulator`]. `f32` brick samples widen to
/// `f64` per corner read exactly as before.
fn triangulate_grid<T>(
    grid: &[T],
    bmin: &[f64; 3],
    bmax: &[f64; 3],
    res: usize,
    progress: &dyn ProgressCallback,
) -> MeshOutput
where
    T: Copy + Into<f64>,
{
    let nn = (res + 1) * (res + 1);
    let mut tri = Triangulator::new(bmin, bmax, res);

    progress.report(0.0, "Generating triangles...");
    let report_interval = (res / 20).max(1);
    for i in 0..res {
        if progress.is_cancelled() {
            return empty_mesh();
        }
        if i % report_interval == 0 {
            progress.report(i as f64 / res as f64, "Generating triangles...");
        }
        let lo = &grid[i * nn..(i + 1) * nn];
        let hi = &grid[(i + 1) * nn..(i + 2) * nn];
        tri.layer(i, lo, hi);
    }

    progress.report(1.0, "Done");
    tri.finish()
}

/// The Marching Cubes triangle loop, fed one cell layer at a time.
///
/// Layer `i` (cells `i..i+1` along x) reads exactly two lattice planes —
/// `i` and `i + 1`, each `n²` samples indexed `j * n + k` — so neither the
/// grid nor the edge cache needs more than two planes resident. Layers must
/// arrive in order `0, 1, …, res - 1`; vertices are numbered by the first
/// cell in i/j/k order to reach their edge, faces in cell order.
struct Triangulator {
    bmin: [f64; 3],
    cell_size: [f64; 3],
    res: usize,
    n: usize,
    plane_len: usize,
    /// Rolling edge cache, two lattice planes deep. u32::MAX = no vertex.
    /// A cell in layer i only reaches planes i and i+1 (`EDGE_CACHE_INFO`:
    /// X edges have di = 0, Y/Z edges di ∈ {0, 1}), so plane p is touched by
    /// layers p-1 and p alone. Plane p lives in half `p & 1` and that half is
    /// wiped as layer p-1 starts — the moment plane p-2, its previous tenant,
    /// went dead. Every lookup therefore sees exactly what a full `3 * n³`
    /// cache would hold, and vertex numbering ("first cell in i/j/k order to
    /// reach an edge") is unchanged — at 6·n² u32 instead of 3·n³ (25.8 MB →
    /// 0.4 MB at res 128, 1.6 GB → 6.3 MB at res 512).
    /// Index: (plane & 1) * 3n² + axis * n² + j*n + k (lower vertex of edge).
    edge_cache: Vec<u32>,
    vertices: Vec<[f64; 3]>,
    face_indices: Vec<i32>,
    face_sizes: Vec<i32>,
    loop_starts: Vec<i32>,
    loop_start: i32,
}

impl Triangulator {
    fn new(bmin: &[f64; 3], bmax: &[f64; 3], res: usize) -> Self {
        let n = res + 1;
        let plane_len = 3 * n * n;
        let estimated_surface = res * res;
        Self {
            bmin: *bmin,
            cell_size: [
                (bmax[0] - bmin[0]) / res as f64,
                (bmax[1] - bmin[1]) / res as f64,
                (bmax[2] - bmin[2]) / res as f64,
            ],
            res,
            n,
            plane_len,
            edge_cache: vec![u32::MAX; 2 * plane_len],
            vertices: Vec::with_capacity(estimated_surface),
            face_indices: Vec::with_capacity(estimated_surface * 3),
            face_sizes: Vec::with_capacity(estimated_surface),
            loop_starts: Vec::with_capacity(estimated_surface),
            loop_start: 0,
        }
    }

    /// Emit the triangles of cell layer `i` from lattice plane `i` (`lo`)
    /// and plane `i + 1` (`hi`).
    fn layer<T: Copy + Into<f64>>(&mut self, i: usize, lo: &[T], hi: &[T]) {
        let (n, res, plane_len) = (self.n, self.res, self.plane_len);
        let nn = n * n;
        let (bmin, cell_size) = (self.bmin, self.cell_size);

        // Plane i+1 is about to be reached for the first time; its half last
        // held plane i-1, which no cell from here on can touch.
        let next = ((i + 1) & 1) * plane_len;
        self.edge_cache[next..next + plane_len].fill(u32::MAX);

        for j in 0..res {
            for k in 0..res {
                // Compute cube index from 8 corner sign bits (branchless).
                let mut cube_idx: u8 = 0;
                let mut corner_vals = [0.0f64; 8];
                for (ci, off) in CORNER_OFFSETS.iter().enumerate() {
                    let plane = if off[0] == 0 { lo } else { hi };
                    let val = plane[(j + off[1]) * n + k + off[2]].into();
                    corner_vals[ci] = val;
                    cube_idx |= ((val.to_bits() >> 63) as u8) << ci;
                }

                // Skip trivial configs (all inside or all outside).
                if cube_idx == 0 || cube_idx == 255 {
                    continue;
                }

                let edge_mask = EDGE_TABLE[cube_idx as usize];
                if edge_mask == 0 {
                    continue;
                }

                let tri_config = &TRI_TABLE[cube_idx as usize];

                // Process triangles for this cube.
                let mut ti = 0;
                while ti < 16 && tri_config[ti] != -1 {
                    let mut face_verts = [0i32; 3];
                    for v in 0..3 {
                        let edge_idx = tri_config[ti + v] as usize;

                        // Flat edge cache lookup: (axis, lower vertex offset).
                        let (axis, di, dj, dk) = EDGE_CACHE_INFO[edge_idx];
                        let flat_idx =
                            ((i + di) & 1) * plane_len + axis * nn + (j + dj) * n + (k + dk);
                        let cached = self.edge_cache[flat_idx];

                        let vi = if cached != u32::MAX {
                            cached as i32
                        } else {
                            let [c0, c1] = EDGE_VERTICES[edge_idx];
                            let val0 = corner_vals[c0];
                            let val1 = corner_vals[c1];
                            let denom = val0 - val1;
                            let t = if denom.abs() < 1e-10 {
                                0.5
                            } else {
                                (val0 / denom).clamp(0.0, 1.0)
                            };

                            let off0 = CORNER_OFFSETS[c0];
                            let off1 = CORNER_OFFSETS[c1];
                            let p0 = [
                                bmin[0] + (i + off0[0]) as f64 * cell_size[0],
                                bmin[1] + (j + off0[1]) as f64 * cell_size[1],
                                bmin[2] + (k + off0[2]) as f64 * cell_size[2],
                            ];
                            let p1 = [
                                bmin[0] + (i + off1[0]) as f64 * cell_size[0],
                                bmin[1] + (j + off1[1]) as f64 * cell_size[1],
                                bmin[2] + (k + off1[2]) as f64 * cell_size[2],
                            ];

                            let vert = [
                                p0[0] + t * (p1[0] - p0[0]),
                                p0[1] + t * (p1[1] - p0[1]),
                                p0[2] + t * (p1[2] - p0[2]),
                            ];
                            let new_idx = self.vertices.len() as i32;
                            self.vertices.push(vert);
                            self.edge_cache[flat_idx] = new_idx as u32;
                            new_idx
                        };

                        face_verts[v] = vi;
                    }
                    // Swap winding (1<->2) so face normals point outward,
                    // matching the SDF gradient direction. The standard
                    // Bourke TRI_TABLE produces inward-facing triangles with
                    // our sign convention (negative = inside).
                    face_verts.swap(1, 2);
                    self.face_indices.extend_from_slice(&face_verts);
                    self.loop_starts.push(self.loop_start);
                    self.face_sizes.push(3);
                    self.loop_start += 3;
                    ti += 3;
                }
            }
        }
    }

    fn finish(self) -> MeshOutput {
        // Flatten vertices to interleaved f32 for Blender (Step 30).
        let flat_verts: Vec<f32> = self
            .vertices
            .iter()
            .flat_map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
            .collect();
        MeshOutput {
            vertices: flat_verts,
            face_indices: self.face_indices,
            face_sizes: self.face_sizes,
            loop_starts: self.loop_starts,
        }
    }
}

/// Marching Cubes mesh generator from SDF.
pub struct MarchingCubesMesher {
    evaluator: Arc<dyn MeshField>,
    resolution: usize,
}

impl MarchingCubesMesher {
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

    /// The sampled lattice: the caller's box grown by one cell on every
    /// side, so boundary edges always have room for a sign change. `None`
    /// for a degenerate box (zero cell size → NaN/Inf) or `res == 0`.
    fn lattice_box(&self, bbox_min: [f64; 3], bbox_max: [f64; 3]) -> Option<([f64; 3], [f64; 3])> {
        let res = self.resolution;
        let raw_size = [
            bbox_max[0] - bbox_min[0],
            bbox_max[1] - bbox_min[1],
            bbox_max[2] - bbox_min[2],
        ];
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
        let domain = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
        if domain[0] <= 0.0 || domain[1] <= 0.0 || domain[2] <= 0.0 || res == 0 {
            return None;
        }
        Some((bmin, bmax))
    }

    /// Generate mesh from SDF using Marching Cubes.
    ///
    /// Returns `MeshOutput` with vertices and faces (triangles).
    ///
    /// The `(res+1)³` lattice is sampled and triangulated in one pass: cell
    /// layer `i` is triangulated as soon as lattice plane `i + 1` has been
    /// sampled, and planes below the next layer are dropped, so only ~two
    /// planes of `f64` samples (plus one sampling batch) are ever resident
    /// instead of the whole grid — 8.6 GB → ~17 MB of samples at res 1024.
    /// Every sample is the same point through the same per-point
    /// `evaluate_exact` as a whole-grid sample, and layers are triangulated
    /// in the same order, so the mesh is bit-identical, vertex and face
    /// order included. Progress is ONE bar: "Sampling SDF grid..." at the
    /// sampled fraction of the lattice (layers are triangulated in between),
    /// then "Done"; cancellation is checked before every 100k-point batch and
    /// before every layer, as the separate passes did.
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
            self.try_generate_batched::<true>(bbox_min, bbox_max, progress, SAMPLE_BATCH)
        } else {
            self.try_generate_batched::<false>(bbox_min, bbox_max, progress, SAMPLE_BATCH)
        }
    }

    /// [`Self::generate`] with an explicit sampling batch size (tests drive
    /// batches smaller than a plane without sampling a 316³ lattice).
    #[cfg(test)]
    fn generate_batched(
        &self,
        bbox_min: [f64; 3],
        bbox_max: [f64; 3],
        progress: &dyn ProgressCallback,
        batch_size: usize,
    ) -> MeshOutput {
        self.try_generate_batched::<false>(bbox_min, bbox_max, progress, batch_size)
            .expect("ordinary meshing queries are infallible")
    }

    fn try_generate_batched<const CHECKED: bool>(
        &self,
        bbox_min: [f64; 3],
        bbox_max: [f64; 3],
        progress: &dyn ProgressCallback,
        batch_size: usize,
    ) -> Result<MeshOutput, TapeError> {
        let Some((bmin, bmax)) = self.lattice_box(bbox_min, bbox_max) else {
            return Ok(empty_mesh());
        };
        let res = self.resolution;
        let nn = (res + 1) * (res + 1);

        progress.report(0.0, "Sampling SDF grid...");

        let mut tri = Triangulator::new(&bmin, &bmax, res);
        // Samples of flat lattice indices `window_start..`, always starting
        // on a plane boundary: the lower plane of the next layer to
        // triangulate, then whatever has been sampled past it.
        let mut window: Vec<f64> = Vec::with_capacity(2 * nn + batch_size);
        let mut window_start = 0usize;
        let mut next_layer = 0usize;
        let completed = try_stream_sdf_lattice::<CHECKED>(
            self.evaluator.as_ref(),
            bmin,
            bmax,
            res,
            batch_size,
            progress,
            1.0,
            |offset, batch| {
                debug_assert_eq!(offset, window_start + window.len());
                window.extend_from_slice(batch);
                let sampled_planes = (offset + batch.len()) / nn;
                while next_layer + 1 < sampled_planes {
                    if progress.is_cancelled() {
                        return false;
                    }
                    let lo = next_layer * nn - window_start;
                    tri.layer(
                        next_layer,
                        &window[lo..lo + nn],
                        &window[lo + nn..lo + 2 * nn],
                    );
                    next_layer += 1;
                }
                let keep_from = next_layer * nn;
                if keep_from > window_start {
                    window.drain(..keep_from - window_start);
                    window_start = keep_from;
                }
                true
            },
        )?;
        if !completed {
            return Ok(empty_mesh());
        }
        debug_assert_eq!(next_layer, res);

        progress.report(1.0, "Done");
        Ok(tri.finish())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesher::{sample_sdf_grid, NoProgress};
    use eas3l_sdf::evaluator::{Instruction, Primitive, OP_EVAL_PRIM};
    use eas3l_sdf::primitives::{PRIM_BOX, PRIM_TORUS};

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

    fn prim(prim_type: u32, half_ext: [f64; 3], shape_param: f64) -> Primitive {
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
            shape_param,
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

    fn assert_same_mesh(label: &str, got: &MeshOutput, want: &MeshOutput) {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&got.vertices),
            bits(&want.vertices),
            "{label}: vertices"
        );
        assert_eq!(got.face_indices, want.face_indices, "{label}: face_indices");
        assert_eq!(got.face_sizes, want.face_sizes, "{label}: face_sizes");
        assert_eq!(got.loop_starts, want.loop_starts, "{label}: loop_starts");
    }

    /// The streamed mesher must equal the whole-grid composition it
    /// replaced — `sample_sdf_grid` of the full lattice, then the triangle
    /// loop over it — bit for bit and in order, for batches that end
    /// mid-row, exactly on a plane, and several to a plane (the res >= 316
    /// regime, where a 100k batch is smaller than one plane).
    #[test]
    fn streamed_slabs_match_the_whole_grid() {
        let (bmin, bmax) = ([-1.3, -0.9, -1.1], [1.1, 1.2, 0.7]);
        let scenes = [
            ("box", prim(PRIM_BOX, [0.8, 0.5, 0.6], 0.0)),
            ("torus", prim(PRIM_TORUS, [1.0, 1.0, 0.35], 0.35)),
        ];
        for (name, p) in scenes {
            let eval = Arc::new(one_prim(p));
            for res in [1usize, 2, 9, 20, 31] {
                let mesher = MarchingCubesMesher::new(eval.clone(), res);
                let (lo, hi) = mesher.lattice_box(bmin, bmax).unwrap();
                let grid = sample_sdf_grid(eval.as_ref(), lo, hi, res, &NoProgress, 0.4).unwrap();
                let want = triangulate_grid(&grid, &lo, &hi, res, &NoProgress);
                let nn = (res + 1) * (res + 1);
                for batch in [1, 7, nn - 1, nn, nn + 1, 3 * nn + 5, SAMPLE_BATCH] {
                    let got = mesher.generate_batched(bmin, bmax, &NoProgress, batch.max(1));
                    assert_same_mesh(&format!("{name} res {res} batch {batch}"), &got, &want);
                }
                if res > 2 {
                    assert!(!want.vertices.is_empty(), "{name} res {res} is vacuous");
                }
            }
        }
    }
}
