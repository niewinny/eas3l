//! CPU field-to-mesh algorithms with no Python, Blender or GPU dependencies.
//!
//! Meshers consume an analytic evaluator or explicit sampled grids and emit
//! ordinary vertex/index/face arrays. Mesh-input SDF baking stays in eas3l-sdf.

pub mod adaptive;
pub mod dual_contouring;
pub mod field;
pub mod marching_cubes;
pub mod marching_cubes_chunk;
pub mod mesher;
pub mod octree;
pub mod qef;

pub use field::{FieldUnion, MeshField};
pub use mesher::*;
