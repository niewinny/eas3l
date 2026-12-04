//! Complete curve packing and immutable, context-checked reuse.
//!
//! A checked payload owns intrinsic rows, never chain offsets. Placement and
//! material changes may share it; the compiler still assigns every occurrence
//! its own range and validates the connected expression's complete row count.

use std::fmt;
use std::sync::Arc;

use crate::ir::{CurveKind, RawChainDelta, RawCurveSpline, RawPrim};
use eas3l_schema::limits::{MAX_CURVE_VERTS, MAX_TEXT_ROWS};
use eas3l_schema::primitives::{
    PRIM_CURVE, PRIM_CURVE_RAIL, PRIM_CURVE_REVOLVE, PRIM_CURVE_TUBE, PRIM_NGON, PRIM_SCREW,
    PRIM_TEXT,
};

// These are source-work bounds, not a permission to fit or truncate geometry.
// They match the portable source input policy and bound temporary fitting work.
const MAX_SOURCE_ITEMS: usize = 65_536;
const MAX_SECTION_ITEMS: usize = 4096;
const MAX_PATH_SEGMENTS: usize = 256;
// Packers use this only for comparisons/refinement, never as an allocation
// size. Input guards bound their actual allocations. Leaving headroom also
// keeps their additions/divisions safe on 32-bit consumers.
const COMPLETE_PACKING_BUDGET: usize = usize::MAX / 64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CurveCheckError {
    Capacity(String),
    InvalidInput(String),
    InvalidGeometry(String),
    CacheMismatch(String),
}

impl CurveCheckError {
    pub(crate) fn at(self, primitive_index: usize, object_id: u32) -> Self {
        let message = format!("curve primitive {primitive_index} (object {object_id}): {self}");
        match self {
            Self::Capacity(_) => Self::Capacity(message),
            Self::InvalidInput(_) => Self::InvalidInput(message),
            Self::InvalidGeometry(_) => Self::InvalidGeometry(message),
            Self::CacheMismatch(_) => Self::CacheMismatch(message),
        }
    }
}

impl fmt::Display for CurveCheckError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::Capacity(message)
            | Self::InvalidInput(message)
            | Self::InvalidGeometry(message)
            | Self::CacheMismatch(message) => message,
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for CurveCheckError {}

/// Complete intrinsic curve data. Fields and the exact packing key are private;
/// callers cannot certify arbitrary rows by constructing or mutating a record.
#[derive(Clone, Debug)]
pub struct CheckedCurve {
    context: PackingContext,
    gpu_rows: Arc<[[f32; 4]]>,
    screw_cpu_rows: Option<Arc<[[f64; 4]]>>,
}

impl CheckedCurve {
    #[must_use]
    pub fn gpu_rows(&self) -> &Arc<[[f32; 4]]> {
        &self.gpu_rows
    }

    /// Screw's established CPU descriptor retains its original f64 values.
    /// Other curve families use their GPU rows widened to f64.
    #[must_use]
    pub fn screw_cpu_rows(&self) -> Option<&Arc<[[f64; 4]]>> {
        self.screw_cpu_rows.as_ref()
    }

    /// Compare exact relevant IEEE words, rather than a collision-prone hash
    /// or floating equality (which would conflate positive and negative zero).
    pub fn validate_context(
        &self,
        primitive: &RawPrim,
        spline: &RawCurveSpline,
    ) -> Result<(), CurveCheckError> {
        if self.context == PackingContext::new(primitive, spline)? {
            Ok(())
        } else {
            Err(CurveCheckError::CacheMismatch(
                "checked rows do not match the primitive's current packing context".into(),
            ))
        }
    }
}

/// Optional payloads aligned with primitive occurrence order. Missing/None
/// entries request canonical complete packing, unlike CPU row overrides where
/// None intentionally suppresses geometry. Extra or misplaced entries refuse.
pub type CheckedCurveInputs<'a> = &'a [Option<Arc<CheckedCurve>>];
pub type CheckedCurveTable = Vec<Option<Arc<CheckedCurve>>>;

/// Resolve and validate complete rows for every curve occurrence before any
/// result can be installed. A cached payload never reserves a global offset.
pub fn check_chain_curves(
    raw: &RawChainDelta,
    cached: CheckedCurveInputs<'_>,
) -> Result<CheckedCurveTable, CurveCheckError> {
    if cached.len() > raw.prims.len() {
        return Err(CurveCheckError::CacheMismatch(format!(
            "{} checked curve entries for {} primitive occurrences",
            cached.len(),
            raw.prims.len()
        )));
    }
    // Analytic-only scenes need no payload allocation or retained sidecar.
    let mut result = Vec::new();
    let mut next_spline = 0usize;
    let mut row_count = 0usize;
    for (index, primitive) in raw.prims.iter().enumerate() {
        let payload = cached.get(index).and_then(Option::as_ref);
        if !is_curve_primitive(primitive.prim_type) {
            if payload.is_some() {
                return Err(CurveCheckError::CacheMismatch(
                    "checked curve payload is attached to a non-curve occurrence".into(),
                )
                .at(index, primitive.obj.0));
            }
            continue;
        }
        let spline = raw.curve_splines.get(next_spline).ok_or_else(|| {
            CurveCheckError::InvalidInput(
                "missing spline; empty geometry needs an explicit kind-correct empty spline".into(),
            )
            .at(index, primitive.obj.0)
        })?;
        next_spline += 1;
        let checked = if let Some(payload) = payload {
            payload
                .validate_context(primitive, spline)
                .map_err(|error| error.at(index, primitive.obj.0))?;
            payload.clone()
        } else {
            check_curve(primitive, spline).map_err(|error| error.at(index, primitive.obj.0))?
        };
        row_count = row_count
            .checked_add(checked.gpu_rows.len())
            .ok_or_else(|| {
                CurveCheckError::Capacity("complete connected curve row count overflow".into())
            })?;
        if row_count > MAX_CURVE_VERTS {
            return Err(CurveCheckError::Capacity(format!(
                "complete connected expression needs {row_count} curve rows; MAX_CURVE_VERTS is {MAX_CURVE_VERTS}"
            )).at(index, primitive.obj.0));
        }
        if result.is_empty() {
            result.resize(raw.prims.len(), None);
        }
        result[index] = Some(checked);
    }
    if next_spline != raw.curve_splines.len() {
        return Err(CurveCheckError::InvalidInput(format!(
            "{} spline records have no matching curve occurrence",
            raw.curve_splines.len() - next_spline
        )));
    }
    Ok(result)
}

#[must_use]
pub fn is_curve_primitive(primitive_type: u32) -> bool {
    matches!(
        primitive_type,
        PRIM_CURVE
            | PRIM_CURVE_TUBE
            | PRIM_CURVE_REVOLVE
            | PRIM_NGON
            | PRIM_TEXT
            | PRIM_CURVE_RAIL
            | PRIM_SCREW
    )
}

/// Pack once at the normal geometric tolerance and maximum split depth, then
/// refuse excess output. The remaining chain budget never changes the shape.
pub fn check_curve(
    primitive: &RawPrim,
    spline: &RawCurveSpline,
) -> Result<Arc<CheckedCurve>, CurveCheckError> {
    let context = PackingContext::new(primitive, spline)?;
    let center = primitive.bbox_center;
    let mut screw_cpu_rows = None;
    let rows = match primitive.prim_type {
        PRIM_CURVE => super::outline_buffer(
            &spline.segments,
            spline.is_cyclic,
            Some([center[0], center[1]]),
            (COMPLETE_PACKING_BUDGET - 1) / 3,
            None,
            f64::from(primitive.rounding.max(0.0)),
        ),
        PRIM_TEXT => super::text_faces_buffer(
            &spline.contours,
            [center[0], center[1]],
            COMPLETE_PACKING_BUDGET,
            f64::from(primitive.rounding.max(0.0)),
        ),
        PRIM_CURVE_TUBE => super::tube_buffer(
            &spline.segments_3d,
            &spline.seg_radii,
            spline.is_cyclic,
            center,
            f64::from(primitive.shape_param),
            COMPLETE_PACKING_BUDGET,
        ),
        PRIM_CURVE_RAIL => super::rail_buffer(
            &spline.segments_3d,
            &spline.seg_radii,
            &spline.seg_twists,
            spline.is_cyclic,
            center,
            f64::from(primitive.shape_param),
            &super::RailSection {
                keep_height: spline.section_keep_height,
                smooth: super::rail_section_round(
                    f64::from(primitive.chamfer_smooth),
                    f64::from(primitive.shape_param),
                ),
                line: &spline.section_line,
                sides: spline.section_sides,
                inner: spline.section_inner,
                mirror: spline.section_mirror,
                round: super::rail_section_round(
                    f64::from(primitive.rounding),
                    f64::from(primitive.shape_param),
                ),
                profile: primitive.profile.max(0.0) as u32,
                joints: &spline.section_joints,
            },
            COMPLETE_PACKING_BUDGET,
        ),
        PRIM_CURVE_REVOLVE if spline.kind == CurveKind::Ngon => super::revolve_polygon_buffer(
            &spline.poly_verts,
            &spline.poly_radii,
            &spline.poly_profiles,
            &spline.poly_smooths,
            center[2],
            COMPLETE_PACKING_BUDGET,
        ),
        PRIM_CURVE_REVOLVE => super::revolve_buffer(
            &spline.segments,
            spline.is_cyclic,
            center[2],
            (COMPLETE_PACKING_BUDGET - 1) / 3,
            None,
            f64::from(spline.rounding.max(0.0)),
        ),
        PRIM_NGON => super::build_rounded_polygon_buffer_profiled(
            &spline.poly_verts,
            &spline.poly_radii,
            &spline.poly_profiles,
            &spline.poly_smooths,
            COMPLETE_PACKING_BUDGET,
            0.0,
        ),
        PRIM_SCREW => {
            let rows =
                eas3l_sdf::primitives::screw_rows_f64(&spline.poly_verts).ok_or_else(|| {
                    CurveCheckError::InvalidGeometry("Screw descriptor is not representable".into())
                })?;
            let gpu = rows
                .iter()
                .map(|row| row.map(|value| value as f32))
                .collect();
            screw_cpu_rows = Some(Arc::from(rows));
            Some(gpu)
        }
        _ => unreachable!("packing context validates the curve primitive kind"),
    }
    .unwrap_or_default();
    let limit = if primitive.prim_type == PRIM_TEXT {
        MAX_CURVE_VERTS.min(MAX_TEXT_ROWS)
    } else {
        MAX_CURVE_VERTS
    };
    if rows.len() > limit {
        return Err(CurveCheckError::Capacity(format!(
            "complete curve needs {} rows; row capacity is {limit}",
            rows.len()
        )));
    }
    if rows.iter().flatten().any(|value| !value.is_finite()) {
        return Err(CurveCheckError::InvalidGeometry(
            "complete curve rows contain nonfinite f32 values".into(),
        ));
    }
    Ok(Arc::new(CheckedCurve {
        context,
        gpu_rows: rows.into(),
        screw_cpu_rows,
    }))
}

// A tagged sequence of exact scalar words is deliberately not a hash. Length
// prefixes distinguish every nested shape and keep signed zero significant.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PackingContext(Vec<u64>);

impl PackingContext {
    fn new(primitive: &RawPrim, spline: &RawCurveSpline) -> Result<Self, CurveCheckError> {
        let expected = match primitive.prim_type {
            PRIM_CURVE => spline.kind == CurveKind::Faces,
            PRIM_TEXT => spline.kind == CurveKind::Text,
            PRIM_CURVE_TUBE => spline.kind == CurveKind::Tube,
            PRIM_CURVE_RAIL => spline.kind == CurveKind::Rail,
            PRIM_CURVE_REVOLVE => matches!(spline.kind, CurveKind::Revolve | CurveKind::Ngon),
            PRIM_NGON => spline.kind == CurveKind::Ngon,
            PRIM_SCREW => spline.kind == CurveKind::Screw,
            _ => false,
        };
        if !expected {
            return Err(CurveCheckError::InvalidInput(format!(
                "spline kind {:?} does not match curve primitive type {}",
                spline.kind, primitive.prim_type
            )));
        }
        let mut key = Self(vec![u64::from(primitive.prim_type), spline.kind as u64]);
        match primitive.prim_type {
            PRIM_CURVE => {
                key.floats(&primitive.bbox_center[..2])?;
                key.narrow(primitive.rounding)?;
                key.segments(spline)?;
            }
            PRIM_TEXT => {
                key.floats(&primitive.bbox_center[..2])?;
                key.narrow(primitive.rounding)?;
                key.count(spline.contours.len())?;
                let mut segments = 0usize;
                for contour in &spline.contours {
                    segments = segments
                        .checked_add(contour.segments.len())
                        .ok_or_else(work_capacity)?;
                    check_items(segments)?;
                    key.0.push(u64::from(contour.is_cyclic));
                    key.count(contour.segments.len())?;
                    for segment in &contour.segments {
                        for point in segment {
                            key.floats(point)?;
                        }
                    }
                }
            }
            PRIM_CURVE_TUBE | PRIM_CURVE_RAIL => {
                if spline.segments_3d.len() > MAX_PATH_SEGMENTS {
                    return Err(CurveCheckError::Capacity(format!(
                        "complete path exceeds {MAX_PATH_SEGMENTS} source segments"
                    )));
                }
                if spline.seg_radii.len() != spline.segments_3d.len() {
                    return Err(CurveCheckError::InvalidInput(
                        "path needs one radius/scale pair per segment; refusing to drop segments"
                            .into(),
                    ));
                }
                key.floats(&primitive.bbox_center)?;
                key.narrow(primitive.shape_param)?;
                key.0.push(u64::from(spline.is_cyclic));
                key.count(spline.segments_3d.len())?;
                for segment in &spline.segments_3d {
                    for point in segment {
                        key.floats(point)?;
                    }
                }
                for radii in &spline.seg_radii {
                    key.floats(radii)?;
                }
                if primitive.prim_type == PRIM_CURVE_RAIL {
                    key.narrow(primitive.rounding)?;
                    key.narrow(primitive.profile)?;
                    key.narrow(primitive.chamfer_smooth)?;
                    if spline.seg_twists.len() > spline.segments_3d.len() {
                        return Err(CurveCheckError::InvalidInput(
                            "path has excess twist pairs".into(),
                        ));
                    }
                    // A missing twist pair is the documented zero-twist tail.
                    for index in 0..spline.segments_3d.len() {
                        key.floats(&spline.seg_twists.get(index).copied().unwrap_or([0.0; 2]))?;
                    }
                    if spline.section_line.len() > MAX_SECTION_ITEMS
                        || spline.section_joints.len() > MAX_SECTION_ITEMS
                    {
                        return Err(CurveCheckError::Capacity(format!(
                            "rail section work exceeds {MAX_SECTION_ITEMS} controls"
                        )));
                    }
                    key.count(spline.section_line.len())?;
                    for point in &spline.section_line {
                        key.floats(point)?;
                    }
                    key.0.push(u64::from(spline.section_sides));
                    key.float(spline.section_inner)?;
                    key.0.push(u64::from(spline.section_mirror));
                    key.count(spline.section_joints.len())?;
                    key.0
                        .extend(spline.section_joints.iter().map(|value| u64::from(*value)));
                    // (Only a section that keeps its height adds to the key:
                    // every other Rail keeps the key it had.)
                    if spline.section_keep_height {
                        key.0.push(1);
                    }
                }
            }
            PRIM_CURVE_REVOLVE => {
                key.float(primitive.bbox_center[2])?;
                if spline.kind == CurveKind::Ngon {
                    key.polygon(spline)?;
                } else {
                    key.narrow(spline.rounding)?;
                    key.segments(spline)?;
                }
            }
            PRIM_NGON => key.polygon(spline)?,
            PRIM_SCREW => {
                key.count(spline.poly_verts.len())?;
                for point in &spline.poly_verts {
                    key.floats(point)?;
                }
            }
            _ => unreachable!(),
        }
        Ok(key)
    }

    fn count(&mut self, count: usize) -> Result<(), CurveCheckError> {
        check_items(count)?;
        self.0.push(count as u64);
        Ok(())
    }

    fn float(&mut self, value: f64) -> Result<(), CurveCheckError> {
        if !value.is_finite() {
            return Err(CurveCheckError::InvalidInput(
                "curve input must be finite".into(),
            ));
        }
        self.0.push(value.to_bits());
        Ok(())
    }

    fn floats(&mut self, values: &[f64]) -> Result<(), CurveCheckError> {
        for &value in values {
            self.float(value)?;
        }
        Ok(())
    }

    fn narrow(&mut self, value: f32) -> Result<(), CurveCheckError> {
        if !value.is_finite() {
            return Err(CurveCheckError::InvalidInput(
                "curve control must be finite".into(),
            ));
        }
        self.0.push(u64::from(value.to_bits()));
        Ok(())
    }

    fn segments(&mut self, spline: &RawCurveSpline) -> Result<(), CurveCheckError> {
        self.0.push(u64::from(spline.is_cyclic));
        self.count(spline.segments.len())?;
        for segment in &spline.segments {
            for point in segment {
                self.floats(point)?;
            }
        }
        Ok(())
    }

    fn polygon(&mut self, spline: &RawCurveSpline) -> Result<(), CurveCheckError> {
        self.count(spline.poly_verts.len())?;
        if spline.poly_verts.len() >= 3 && spline.poly_radii.len() != spline.poly_verts.len() {
            return Err(CurveCheckError::InvalidInput(
                "polygon needs one fillet radius per vertex".into(),
            ));
        }
        for point in &spline.poly_verts {
            self.floats(point)?;
        }
        self.count(spline.poly_radii.len())?;
        self.floats(&spline.poly_radii)?;
        self.count(spline.poly_profiles.len())?;
        self.0
            .extend(spline.poly_profiles.iter().map(|value| u64::from(*value)));
        self.count(spline.poly_smooths.len())?;
        self.floats(&spline.poly_smooths)
    }
}

fn check_items(count: usize) -> Result<(), CurveCheckError> {
    if count > MAX_SOURCE_ITEMS {
        Err(work_capacity())
    } else {
        Ok(())
    }
}

fn work_capacity() -> CurveCheckError {
    CurveCheckError::Capacity(format!(
        "curve source work exceeds {MAX_SOURCE_ITEMS} items"
    ))
}
