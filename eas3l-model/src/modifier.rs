//! Raw geometry modifiers before compilation or device lowering.
use crate::layout::ScopeSlot as PrimMirrorEntry;

/// Per-modifier data fed to the compiler (mirrors the Python modifier dict +
/// renderer's `RawModifier`). Fields that don't apply to a modifier type
/// are left at their defaults.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RawModifier {
    /// 0=boolean 1=mirror 2=solidify 3=array 4=emboss 5=twist 6=bend
    /// 7=bisect 8=revolve 9=extrude 10=sweep.
    pub modifier_type: i32,
    pub source_idx: i32,
    pub target_idx: i32,
    pub operation: i32,
    pub blend: f32,
    pub blend_profile: f32,
    pub blend_smooth: f32,
    pub emboss_radius: f32,
    pub emboss_inner_radius: f32,
    pub emboss_inner_profile: f32,
    pub emboss_inner_smooth: f32,
    /// Boolean: the colour seam's width multiplier; negative marks a carve
    /// (`is_carve`). Emboss / engrave: >= 0.5 lets the feature's edge take
    /// the tool's colour (`eas3l_schema::tape::EMBOSS_EDGE_TOOL_COLOUR`).
    pub material_blend: f32,
    /// Mirror/array/deform scope payload (types 1/3/5/6/8). `None` otherwise.
    pub slot_entry: Option<PrimMirrorEntry>,
    /// Polyline-bisect fence: one plane per drawn segment, in draw order
    /// (`origin` + `axis_z` normal toward the cut side; `flags` bit 0 folds
    /// the plane with its predecessors — 1 = min/intersect, 0 = max/union).
    /// Non-empty only for a BISECT carrying a fence; a plain planar bisect
    /// keeps using `slot_entry`.
    pub fence_entries: Vec<PrimMirrorEntry>,
}

/// `(start, count)` into `modifiers[]` — the contiguous modifier run for each
/// primitive (the Python `modifier_ranges` list of tuples).
pub type ModifierRange = (usize, usize);
