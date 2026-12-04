// Octree data structures and lookup tables for adaptive dual contouring.
// Ported from Python: convert/dual_contouring/octree.py

// ---------------------------------------------------------------------------
// OctreeNode
// ---------------------------------------------------------------------------

/// Single node in the adaptive octree (40 bytes).
///
/// `min_key` replaces the old `corner_keys: Option<[(i64,i64,i64); 8]>` (~200 bytes)
/// with a single 24-byte tuple.  Full corner keys are computed on demand via
/// `compute_corner_keys(min_key, depth, max_depth)`.
///
/// The world-space box is not stored either: it is a pure function of
/// `min_key` and `depth` — [`node_origin`] and [`node_size`] — computed with
/// the very expressions the tree builder used to fill the old `origin` /
/// `size` fields, so every consumer reads the same bits (80 → 40 B per node;
/// the base level of the tree is FULL, ~2.4 M nodes at res 128).
#[derive(Clone)]
pub struct OctreeNode {
    /// `None` = leaf, `Some(...)` = internal node with 8 children.
    pub children: Option<Box<[Option<OctreeNode>; 8]>>,
    /// Min-corner grid key at max-depth resolution.
    pub min_key: (i64, i64, i64),
    /// Depth in the octree (0 = root). Read through [`Self::depth`].
    depth: u8,
    /// Whether the cell contains a sign change (surface crossing).
    pub has_surface: bool,
}

impl OctreeNode {
    /// A surface-free leaf at `min_key`, `depth`.
    pub fn new(min_key: (i64, i64, i64), depth: usize) -> Self {
        Self {
            children: None,
            min_key,
            depth: u8::try_from(depth).expect("octree depth fits in u8"),
            has_surface: false,
        }
    }

    /// Depth in the octree (0 = root).
    #[inline]
    pub fn depth(&self) -> usize {
        self.depth as usize
    }

    /// Returns true if this is a leaf node (no children).
    #[inline]
    pub fn is_leaf(&self) -> bool {
        self.children.is_none()
    }
}

/// World-space min corner of the node whose min-corner key is `min_key`:
/// `domain_origin + key · cell_step`, `cell_step = domain_size / 2^max_depth`
/// — the exact expression both the base build (`world_pos`) and subdivision
/// used for the old stored `origin`.
#[inline]
pub fn node_origin(domain_origin: &[f64; 3], cell_step: f64, min_key: (i64, i64, i64)) -> [f64; 3] {
    [
        domain_origin[0] + min_key.0 as f64 * cell_step,
        domain_origin[1] + min_key.1 as f64 * cell_step,
        domain_origin[2] + min_key.2 as f64 * cell_step,
    ]
}

/// World-space side length of a node at `depth`: `domain_size / 2^depth`.
///
/// The old stored `size` was this at the base level and `parent.size / 2.0`
/// below it. Halving and dividing by a power of two only move the exponent,
/// so both are exactly `domain_size · 2^-depth` while that stays a normal
/// f64 — any domain above ~1e-290 at the depths a `1i64 << max_depth` key
/// space allows — i.e. the same bits.
#[inline]
pub fn node_size(domain_size: f64, depth: usize) -> f64 {
    domain_size / (1usize << depth) as f64
}

// ---------------------------------------------------------------------------
// Lookup tables
// ---------------------------------------------------------------------------

// Corner index: x_bit | (y_bit << 1) | (z_bit << 2)
// 0=(0,0,0) 1=(1,0,0) 2=(0,1,0) 3=(1,1,0)
// 4=(0,0,1) 5=(1,0,1) 6=(0,1,1) 7=(1,1,1)

/// 12 cell edges: which two corners form each edge.
/// X-edges (axis 0), Y-edges (axis 1), Z-edges (axis 2).
pub const CELL_EDGE_CORNERS: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7), // X
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7), // Y
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7), // Z
];

/// 12 internal faces of subdivided cell: (child_a, child_b, axis).
pub const CELL_FACE_PAIRS: [(usize, usize, usize); 12] = [
    (0, 1, 0),
    (2, 3, 0),
    (4, 5, 0),
    (6, 7, 0), // X
    (0, 2, 1),
    (1, 3, 1),
    (4, 6, 1),
    (5, 7, 1), // Y
    (0, 4, 2),
    (1, 5, 2),
    (2, 6, 2),
    (3, 7, 2), // Z
];

/// 6 internal edges: (c0, c1, c2, c3, axis) CCW from +axis.
pub const CELL_EDGE_GROUPS: [(usize, usize, usize, usize, usize); 6] = [
    (0, 4, 6, 2, 0), // X lo
    (1, 5, 7, 3, 0), // X hi
    (0, 1, 5, 4, 1), // Y lo
    (2, 3, 7, 6, 1), // Y hi
    (0, 2, 3, 1, 2), // Z lo
    (4, 6, 7, 5, 2), // Z hi
];

/// Offsets for the 8 children: index -> (dx, dy, dz).
pub const CHILD_OFFSETS: [(i64, i64, i64); 8] = [
    (0, 0, 0),
    (1, 0, 0),
    (0, 1, 0),
    (1, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (0, 1, 1),
    (1, 1, 1),
];

/// Corner offsets (same layout as CHILD_OFFSETS).
pub const CORNER_OFFSETS: [(i64, i64, i64); 8] = CHILD_OFFSETS;

/// Compute 8 corner keys for a node given its min-corner key and depth.
///
/// This replaces the old `node.corner_keys` field, computing on demand
/// to reduce `OctreeNode` size from ~256 to ~80 bytes (40 since the world
/// box and the never-written `vertex_idx` went too).
#[inline]
pub fn compute_corner_keys(
    min_key: (i64, i64, i64),
    depth: usize,
    max_depth: usize,
) -> [(i64, i64, i64); 8] {
    let step = 1i64 << (max_depth - depth);
    let (ox, oy, oz) = min_key;
    let mut keys = [(0i64, 0i64, 0i64); 8];
    for (i, &(dx, dy, dz)) in CORNER_OFFSETS.iter().enumerate() {
        keys[i] = (ox + dx * step, oy + dy * step, oz + dz * step);
    }
    keys
}

// ---------------------------------------------------------------------------
// Sub-face recursion tables
// ---------------------------------------------------------------------------

/// Sub-face recursion: for each face axis, 4 pairs `(n0_child, n1_child)`.
///
/// Index by axis (0=X, 1=Y, 2=Z), returns array of 4 `(n0_child, n1_child)` pairs.
pub const FACE_SUB_FACES: [[(usize, usize); 4]; 3] = [
    // axis 0 (X)
    [(1, 0), (3, 2), (5, 4), (7, 6)],
    // axis 1 (Y)
    [(2, 0), (3, 1), (6, 4), (7, 5)],
    // axis 2 (Z)
    [(4, 0), (5, 1), (6, 2), (7, 3)],
];

/// Sub-edges spawned from faces.
/// Each entry: `[(src, child); 4]` + edge_axis.
/// `src`: 0 = n0, 1 = n1. `child`: child index within that node.
///
/// Indexed by face axis. Each axis has 4 sub-edge entries.
pub const FACE_SUB_EDGES: [[(
    (usize, usize),
    (usize, usize),
    (usize, usize),
    (usize, usize),
    usize,
); 4]; 3] = [
    // axis 0 (X)
    [
        ((0, 1), (1, 0), (1, 4), (0, 5), 1),
        ((0, 3), (1, 2), (1, 6), (0, 7), 1),
        ((0, 1), (0, 3), (1, 2), (1, 0), 2),
        ((0, 5), (0, 7), (1, 6), (1, 4), 2),
    ],
    // axis 1 (Y)
    [
        ((0, 2), (0, 6), (1, 4), (1, 0), 0),
        ((0, 3), (0, 7), (1, 5), (1, 1), 0),
        ((0, 2), (1, 0), (1, 1), (0, 3), 2),
        ((0, 6), (1, 4), (1, 5), (0, 7), 2),
    ],
    // axis 2 (Z)
    [
        ((0, 4), (1, 0), (1, 2), (0, 6), 0),
        ((0, 5), (1, 1), (1, 3), (0, 7), 0),
        ((0, 4), (0, 5), (1, 1), (1, 0), 1),
        ((0, 6), (0, 7), (1, 3), (1, 2), 1),
    ],
];

/// Edge subdivision: `[lo_children, hi_children]` per axis.
/// Each sub-array has 4 child indices (n0, n1, n2, n3) forming the sub-edge.
pub const EDGE_SUB_TABLE: [[(usize, usize, usize, usize); 2]; 3] = [
    // axis 0 (X)
    [(6, 2, 0, 4), (7, 3, 1, 5)],
    // axis 1 (Y)
    [(5, 4, 0, 1), (7, 6, 2, 3)],
    // axis 2 (Z)
    [(3, 1, 0, 2), (7, 5, 4, 6)],
];

#[cfg(test)]
mod tests {
    use super::*;

    /// The base level of the tree is FULL (~2.4 M nodes at res 128, ~19 M at
    /// res 256), so the node size is the adaptive mesher's dominant memory
    /// term. `Option` must ride the `has_surface` niche, not add a tag.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn octree_node_stays_forty_bytes() {
        assert_eq!(std::mem::size_of::<OctreeNode>(), 40);
        assert_eq!(std::mem::size_of::<Option<OctreeNode>>(), 40);
    }

    #[test]
    fn derived_box_matches_the_halving_the_builder_used() {
        // The removed `size` field was `domain_size / 2^base` at the base
        // level and `parent.size / 2.0` below it; both must equal
        // `node_size` bit-for-bit, for awkward domain sizes too.
        for domain_size in [2.8, 1.0 / 3.0, 1234.5678, 7.3e-5, 0.1 + 0.2] {
            for base in 0..10usize {
                let mut halved = domain_size / (1usize << base) as f64;
                for depth in base..base + 12 {
                    assert_eq!(
                        node_size(domain_size, depth).to_bits(),
                        halved.to_bits(),
                        "domain {domain_size} base {base} depth {depth}"
                    );
                    halved /= 2.0;
                }
            }
        }
    }
}
