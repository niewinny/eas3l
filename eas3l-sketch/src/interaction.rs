//! Native drawing, selection and analytic screen-space interaction services.
use crate::{Result, SketchError};
use eas3l_model::sketch::{Document, Entity, Plane};
use nalgebra::{Matrix3, Vector3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

mod drawing;
mod selection;
mod snapping;
pub use drawing::*;
pub use selection::*;
pub use snapping::*;
#[cfg(test)]
#[path = "interaction/interaction_tests.rs"]
mod tests;

pub(crate) fn numeric<T>(result: eas3l_sdf::field2::Result2<T>) -> Result<T> {
    result.map_err(|e| SketchError::new(e.code, e.message))
}
pub(crate) fn finite(point: [f64; 2]) -> Result<[f64; 2]> {
    if point.iter().all(|x| x.is_finite()) {
        Ok(point)
    } else {
        Err(SketchError::new(
            "INVALID_POINT",
            "expected two finite coordinates",
        ))
    }
}
pub(crate) fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}
pub(crate) fn local_to_drawing(p: [f64; 2], angle: f64) -> [f64; 2] {
    let (c, s) = (angle.cos(), angle.sin());
    [c * p[0] + s * p[1], -s * p[0] + c * p[1]]
}
pub(crate) fn drawing_to_local(p: [f64; 2], angle: f64) -> [f64; 2] {
    let (c, s) = (angle.cos(), angle.sin());
    [c * p[0] - s * p[1], s * p[0] + c * p[1]]
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectionRef {
    pub kind: String,
    pub id: String,
    #[serde(default)]
    pub subpart: String,
}
impl SelectionRef {
    pub fn new(kind: &str, id: &str, subpart: &str) -> Self {
        Self {
            kind: kind.into(),
            id: id.into(),
            subpart: subpart.into(),
        }
    }
    pub fn validate(&self) -> Result<()> {
        if ![
            "point",
            "entity",
            "operation",
            "constraint",
            "dimension",
            "boundary",
            "cell",
            "datum",
        ]
        .contains(&self.kind.as_str())
        {
            return Err(SketchError::new(
                "INVALID_REFERENCE",
                "unsupported selection reference kind",
            ));
        }
        if self.id.trim().is_empty() {
            return Err(SketchError::new(
                "INVALID_ID",
                "expected a nonempty source ID",
            ));
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrderedSelection {
    pub refs: Vec<SelectionRef>,
}
impl OrderedSelection {
    pub fn new(refs: Vec<SelectionRef>) -> Result<Self> {
        let mut result = vec![];
        for r in refs {
            r.validate()?;
            if !result.contains(&r) {
                result.push(r);
            }
        }
        Ok(Self { refs: result })
    }
    pub fn updated(&self, refs: Vec<SelectionRef>, mode: &str) -> Result<Self> {
        let incoming = Self::new(refs)?;
        if mode == "replace" {
            return Ok(incoming);
        }
        if !["add", "toggle", "remove"].contains(&mode) {
            return Err(SketchError::new(
                "INVALID_SELECTION_MODE",
                "unknown selection mode",
            ));
        }
        let mut result = self.refs.clone();
        for r in incoming.refs {
            if let Some(i) = result.iter().position(|old| old == &r) {
                if mode != "add" {
                    result.remove(i);
                }
            } else if mode != "remove" {
                result.push(r);
            }
        }
        Ok(Self { refs: result })
    }
    pub fn pruned(&self, document: &Document) -> Self {
        Self {
            refs: self
                .refs
                .iter()
                .filter(|r| {
                    (r.kind != "point" || document.point(&r.id).is_some())
                        && (r.kind != "entity" || document.entity(&r.id).is_some())
                })
                .cloned()
                .collect(),
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionAvailability {
    pub id: String,
    pub enabled: bool,
    pub reason: String,
}
pub fn available_actions(
    document: &Document,
    selection: &OrderedSelection,
) -> Vec<ActionAvailability> {
    let refs = &selection.refs;
    let total = refs.len();
    let points = refs.iter().filter(|r| r.kind == "point").count();
    let entities: Vec<_> = refs
        .iter()
        .filter(|r| r.kind == "entity")
        .filter_map(|r| document.entity(&r.id))
        .collect();
    let lines = entities
        .iter()
        .filter(|e| matches!(e, Entity::Line { .. }))
        .count();
    let rounds = entities
        .iter()
        .filter(|e| matches!(e, Entity::Circle { .. } | Entity::Arc { .. }))
        .count();
    let ops = refs.iter().filter(|r| r.kind == "operation").count();
    let missing = refs.iter().any(|r| {
        r.kind == "point" && document.point(&r.id).is_none()
            || r.kind == "entity" && document.entity(&r.id).is_none()
    });
    let sources = total > 0 && points + entities.len() == total;
    let pair_points = points == total && total == 2;
    let one_line = lines == total && total == 1;
    let pair_lines = lines == total && total == 2;
    let one_round = rounds == total && total == 1;
    let pair_rounds = rounds == total && total == 2;
    let tangent = entities.len() == 2
        && total == 2
        && entities
            .iter()
            .all(|e| matches!(e, Entity::Line { .. } | Entity::Arc { .. }))
        && entities.iter().any(|e| matches!(e, Entity::Arc { .. }))
        && {
            let ends = |e: &Entity| match e {
                Entity::Line { start, end, .. } | Entity::Arc { start, end, .. } => {
                    vec![start.clone(), end.clone()]
                }
                _ => vec![],
            };
            let a = ends(entities[0]);
            let b = ends(entities[1]);
            a.iter().any(|id| b.contains(id))
        };
    [
        ("MOVE", sources),
        ("ROTATE", sources),
        ("SCALE", sources),
        ("FIX", points == total && points > 0),
        ("COINCIDENT", pair_points),
        ("DISTANCE", pair_points),
        ("HORIZONTAL", pair_points || one_line),
        ("VERTICAL", pair_points || one_line),
        ("LINE", pair_points),
        ("ARC", pair_points),
        ("LENGTH", one_line),
        ("ANGLE", one_line || pair_lines),
        ("PARALLEL", pair_lines),
        ("PERPENDICULAR", pair_lines),
        ("COLLINEAR", pair_lines),
        ("EQUAL_LENGTH", pair_lines),
        ("RADIUS", one_round),
        ("DIAMETER", one_round),
        ("CONCENTRIC", pair_rounds),
        ("EQUAL_RADIUS", pair_rounds),
        ("TANGENT", tangent),
        ("EDIT_OPERATION", ops == total && total == 1),
        ("UNION", ops == total && total == 2),
        ("INTERSECTION", ops == total && total == 2),
        ("DIFFERENCE", ops == total && total == 2),
    ]
    .into_iter()
    .map(|(id, flag)| ActionAvailability {
        id: id.into(),
        enabled: flag && !missing,
        reason: if flag && !missing {
            String::new()
        } else if missing {
            "Selection contains a missing source".into()
        } else {
            "Choose compatible source geometry".into()
        },
    })
    .collect()
}

/// Homogeneous local-plane to logical-pixel projection. No host callback.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Projection {
    pub matrix: [[f64; 3]; 3],
}
impl Projection {
    pub fn new(matrix: [[f64; 3]; 3]) -> Result<Self> {
        if matrix.iter().flatten().any(|x| !x.is_finite()) {
            return Err(SketchError::new(
                "INVALID_PROJECTION",
                "projection coefficients must be finite",
            ));
        }
        Ok(Self { matrix })
    }
    pub fn affine(scale: [f64; 2], offset: [f64; 2]) -> Result<Self> {
        Self::new([
            [scale[0], 0.0, offset[0]],
            [0.0, scale[1], offset[1]],
            [0.0, 0.0, 1.0],
        ])
    }
    pub fn from_camera(
        camera: [[f64; 4]; 4],
        viewport: [f64; 2],
        plane: &Plane,
        world_scale: f64,
    ) -> Result<Self> {
        if camera.iter().flatten().any(|x| !x.is_finite())
            || viewport.iter().any(|x| !x.is_finite() || *x <= 0.0)
            || !world_scale.is_finite()
            || world_scale <= 0.0
        {
            return Err(SketchError::new(
                "INVALID_PROJECTION",
                "camera, viewport and world scale must be finite and usable",
            ));
        }
        numeric(eas3l_sdf::field2::RigidPlaneFrame::new(
            plane.origin,
            plane.x_axis,
            plane.y_axis,
        ))?;
        let columns = [
            [
                plane.x_axis[0] * world_scale,
                plane.x_axis[1] * world_scale,
                plane.x_axis[2] * world_scale,
                0.0,
            ],
            [
                plane.y_axis[0] * world_scale,
                plane.y_axis[1] * world_scale,
                plane.y_axis[2] * world_scale,
                0.0,
            ],
            [
                plane.origin[0] * world_scale,
                plane.origin[1] * world_scale,
                plane.origin[2] * world_scale,
                1.0,
            ],
        ];
        let clip: [[f64; 3]; 4] = std::array::from_fn(|row| {
            std::array::from_fn(|column| (0..4).map(|i| camera[row][i] * columns[column][i]).sum())
        });
        Self::new([
            std::array::from_fn(|i| viewport[0] * 0.5 * (clip[0][i] + clip[3][i])),
            std::array::from_fn(|i| viewport[1] * 0.5 * (clip[1][i] + clip[3][i])),
            clip[3],
        ])
    }
    pub fn project(&self, point: [f64; 2]) -> Option<[f64; 2]> {
        if point.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let p: [f64; 3] = std::array::from_fn(|i| {
            self.matrix[i][0] * point[0] + self.matrix[i][1] * point[1] + self.matrix[i][2]
        });
        if p[2] <= 0.0 || p.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let out = [p[0] / p[2], p[1] / p[2]];
        out.iter().all(|x| x.is_finite()).then_some(out)
    }
    pub fn pointer_local(&self, pointer: [f64; 2]) -> Option<[f64; 2]> {
        let m = Matrix3::from_fn(|i, j| self.matrix[i][j]);
        let inverse = m.try_inverse()?;
        let local = inverse * Vector3::new(pointer[0], pointer[1], 1.0);
        if local[2] == 0.0 {
            return None;
        }
        let p = [local[0] / local[2], local[1] / local[2]];
        self.project(p).map(|_| p)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SnapKind {
    Point,
    Center,
    Midpoint,
    Segment,
    Support,
    Arc,
    Circle,
    Extension,
    Intersection,
    Grid,
    Tangent,
    Guide,
    /// The foot of the perpendicular from the last placed point onto a drawn edge.
    Perpendicular,
}
impl SnapKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Point => "POINT",
            Self::Center => "CENTER",
            Self::Midpoint => "MIDPOINT",
            Self::Segment => "SEGMENT",
            Self::Support => "SUPPORT",
            Self::Arc => "ARC",
            Self::Circle => "CIRCLE",
            Self::Extension => "EXTENSION",
            Self::Intersection => "INTERSECTION",
            Self::Grid => "GRID",
            Self::Tangent => "TANGENT",
            Self::Guide => "GUIDE",
            Self::Perpendicular => "PERPENDICULAR",
        }
    }
    pub fn all() -> BTreeSet<Self> {
        [
            Self::Point,
            Self::Center,
            Self::Midpoint,
            Self::Segment,
            Self::Support,
            Self::Arc,
            Self::Circle,
            Self::Extension,
            Self::Intersection,
            Self::Grid,
            Self::Tangent,
            Self::Guide,
            Self::Perpendicular,
        ]
        .into_iter()
        .collect()
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SnapSettings {
    pub acquire_px: f64,
    pub release_px: f64,
    pub grid_step: Option<f64>,
    pub enabled_kinds: BTreeSet<SnapKind>,
    pub priority_band_px: f64,
    /// A point target's reach: points, centres, midpoints, intersections, tangent points
    /// and perpendicular feet acquire from a little farther than an edge does.
    pub point_acquire_px: f64,
    pub point_release_px: f64,
}
impl Default for SnapSettings {
    fn default() -> Self {
        Self {
            acquire_px: 8.0,
            release_px: 12.0,
            grid_step: None,
            enabled_kinds: SnapKind::all(),
            priority_band_px: 2.0,
            point_acquire_px: 12.0,
            point_release_px: 16.0,
        }
    }
}
impl SnapKind {
    /// A target at one point, not along a curve. It reaches a little farther than a curve
    /// does; which target wins is the snap query's ranking.
    pub fn is_point(self) -> bool {
        matches!(
            self,
            Self::Point
                | Self::Center
                | Self::Midpoint
                | Self::Intersection
                | Self::Tangent
                | Self::Perpendicular
        )
    }
}
impl SnapSettings {
    /// How far the cursor may be from a target of this kind: to acquire it, and once
    /// acquired, to keep it.
    pub fn reach(&self, kind: SnapKind, retained: bool) -> f64 {
        match (kind.is_point(), retained) {
            (true, true) => self.point_release_px,
            (true, false) => self.point_acquire_px,
            (false, true) => self.release_px,
            (false, false) => self.acquire_px,
        }
    }
    pub fn validate(&self) -> Result<()> {
        if !self.acquire_px.is_finite()
            || self.acquire_px <= 0.0
            || !self.release_px.is_finite()
            || self.release_px < self.acquire_px
            || !self.point_acquire_px.is_finite()
            || self.point_acquire_px <= 0.0
            || !self.point_release_px.is_finite()
            || self.point_release_px < self.point_acquire_px
            || !self.priority_band_px.is_finite()
            || self.priority_band_px <= 0.0
            || self.grid_step.is_some_and(|v| !v.is_finite() || v <= 0.0)
        {
            return Err(SketchError::new(
                "INVALID_SNAP_SETTINGS",
                "invalid acquisition/release/grid settings",
            ));
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapCandidate {
    pub kind: SnapKind,
    pub position: [f64; 2],
    pub reference: SelectionRef,
    pub distance_px: f64,
    pub document_id: String,
    pub revision: u64,
    #[serde(default)]
    pub point_id: Option<String>,
    #[serde(default)]
    pub relation: Option<String>,
    #[serde(default)]
    pub secondary_reference: Option<SelectionRef>,
    #[serde(default)]
    pub branch_hint: Option<[f64; 2]>,
    #[serde(default)]
    pub solution: usize,
}
impl SnapCandidate {
    pub fn key(&self) -> (SnapKind, &SelectionRef, Option<&SelectionRef>, usize) {
        (
            self.kind,
            &self.reference,
            self.secondary_reference.as_ref(),
            self.solution,
        )
    }
    pub fn validate(&self) -> Result<()> {
        finite(self.position)?;
        self.reference.validate()?;
        if self.document_id.trim().is_empty()
            || self.point_id.as_ref().is_some_and(|p| p.trim().is_empty())
            || !self.distance_px.is_finite()
            || self.distance_px < 0.0
        {
            return Err(SketchError::new(
                "INVALID_SNAP",
                "invalid snap identity or screen distance",
            ));
        }
        if let Some(s) = &self.secondary_reference {
            s.validate()?;
        }
        if let Some(p) = self.branch_hint {
            finite(p)?;
        }
        Ok(())
    }
}
pub fn cycle_candidate(
    candidates: &[SnapCandidate],
    current: Option<&SnapCandidate>,
    step: i64,
) -> Option<SnapCandidate> {
    if candidates.is_empty() {
        return None;
    }
    let index = current.and_then(|c| candidates.iter().position(|v| v.key() == c.key()));
    let target = index.map_or(if step >= 0 { 0 } else { candidates.len() - 1 }, |i| {
        (i as i64 + step).rem_euclid(candidates.len() as i64) as usize
    });
    Some(candidates[target].clone())
}
