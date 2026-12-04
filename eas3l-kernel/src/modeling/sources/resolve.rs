use super::math::*;
use super::*;
use eas3l_compile::curve::{check_curve, is_curve_primitive, CheckedCurve, CurveCheckError};
use eas3l_model::{
    CurveKind, MeshGridRef, ObjectId, RawCurveSpline, RawModifier, RawPrim, RawTextContour,
};
use eas3l_schema::primitives::*;
use serde_json::{json, Value};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct ResolvedSourceData {
    pub primitive: RawPrim,
    pub spline: Option<RawCurveSpline>,
    pub bounds: Option<SourceBounds>,
    pub effective: Value,
    pub path: Option<Arc<BuiltPath>>,
    pub rows: Arc<[[f32; 4]]>,
    /// Screw's established CPU descriptor is f64; other row families widen
    /// GPU rows. Retain that distinction instead of silently requantizing it.
    pub cpu_rows: Option<Arc<[[f64; 4]]>>,
    pub modifiers: Vec<RawModifier>,
    pub assets: Vec<Arc<GridAsset>>,
    checked: Option<Arc<CheckedCurve>>,
    profile_source: Option<Arc<eas3l_model::profile::RawProfileSource>>,
    checked_profile: Option<Arc<eas3l_compile::profile::ProfilePlan>>,
    spec: Arc<SourceSpec>,
}
/// Shared validated source. Source/row invariants cannot be invalidated by
/// mutating a uniquely-held Arc through public fields.
#[derive(Clone, Debug)]
pub struct ResolvedSource {
    data: ResolvedSourceData,
}
impl std::ops::Deref for ResolvedSource {
    type Target = ResolvedSourceData;
    fn deref(&self) -> &ResolvedSourceData {
        &self.data
    }
}
impl ResolvedSource {
    fn source_matrix(&self) -> Matrix4 {
        if self.profile_source.is_some() {
            self.primitive.world_matrix
        } else {
            self.spec.matrix
        }
    }
    pub fn with_parent_transform(&self, parent: Matrix4) -> Result<Arc<Self>> {
        let a = nalgebra::Matrix4::from_column_slice(&parent)
            * nalgebra::Matrix4::from_column_slice(&self.source_matrix());
        let mut m = [0.0; 16];
        m.copy_from_slice(a.as_slice());
        self.with_matrix(m)
    }
    pub fn with_matrix(&self, matrix: Matrix4) -> Result<Arc<Self>> {
        super::super::validate::matrix(&matrix, false)?;
        if self.profile_source.is_some() {
            let mut out = self.data.clone();
            out.primitive.world_matrix = matrix;
            super::profile::validate_placement(&out.primitive, out.bounds)?;
            // The complete source description and checked plan remain shared;
            // a pose edit must not deep-clone its program/span metadata.
            return Ok(Arc::new(Self { data: out }));
        }
        if matches!(self.spec.input, SourceInput::Infill { .. }) {
            let mut s = (*self.spec).clone();
            s.matrix = matrix;
            return resolve_inner(&s, &SourceAssets::default(), self.path.clone(), None);
        }
        let mut out = self.data.clone();
        out.primitive.world_matrix = matrix;
        if let Some(values) = self
            .effective
            .get("primitive_extra")
            .and_then(|v| v.get("_intrinsic_frame_scale"))
            .and_then(Value::as_array)
        {
            for (col, v) in values.iter().enumerate() {
                let scale = v.as_f64().expect("validated intrinsic scale");
                for row in 0..4 {
                    out.primitive.world_matrix[col * 4 + row] *= scale;
                }
            }
        }
        validate_source_primitive(&out.primitive)?;
        let mut spec = (*self.spec).clone();
        spec.matrix = matrix;
        out.spec = Arc::new(spec);
        Ok(Arc::new(Self { data: out }))
    }
    pub fn path(&self) -> Option<Arc<BuiltPath>> {
        self.path.clone()
    }
    pub fn bounds(&self) -> Option<SourceBounds> {
        self.bounds
    }
    /// Derive editor-only bounds without rebuilding intrinsic geometry. The
    /// hint is consulted only by an empty source's legacy authoring view.
    pub fn with_authoring_bounds(&self, bounds: Option<SourceBounds>) -> Result<Arc<Self>> {
        if let Some(bounds) = bounds {
            text::validate_bounds(bounds)?;
        }
        let mut out = self.data.clone();
        let mut spec = (*self.spec).clone();
        spec.authoring_bounds = bounds;
        out.spec = Arc::new(spec);
        Ok(Arc::new(Self { data: out }))
    }
    fn empty_authoring_bounds(&self) -> Option<SourceBounds> {
        (self.profile_source.is_none() && self.bounds.is_none() && self.rows.is_empty())
            .then_some(self.spec.authoring_bounds)
            .flatten()
    }
    /// Complete admitted intrinsic rows. Pose, material and occurrence identity
    /// do not belong to the packing context and may share this immutable owner.
    #[must_use]
    pub fn checked_curve(&self) -> Option<Arc<CheckedCurve>> {
        self.checked.clone()
    }
    /// Complete authored field, independent of occurrence identity or pose.
    #[must_use]
    pub fn profile_source(&self) -> Option<Arc<eas3l_model::profile::RawProfileSource>> {
        self.profile_source.clone()
    }
    /// Immutable compiler plan retained for support and later direct consumers.
    #[must_use]
    pub fn checked_profile(&self) -> Option<Arc<eas3l_compile::profile::ProfilePlan>> {
        self.checked_profile.clone()
    }
    /// Cached exact intrinsic content identity; pose and occurrence are excluded.
    #[must_use]
    pub fn profile_content_key(&self) -> Option<eas3l_compile::profile::ProfileContentKey> {
        self.checked_profile.as_ref().map(|plan| plan.content_key())
    }
    pub fn with_controls(&self, controls: SourceControls) -> Result<Arc<Self>> {
        if self.profile_source.is_some() {
            super::profile::validate_controls(&controls)?;
            return Ok(Arc::new(Self {
                data: self.data.clone(),
            }));
        }
        let mut spec = (*self.spec).clone();
        spec.controls = controls;
        let entries = match &spec.input {
            SourceInput::Mesh { asset_id, .. } => self
                .assets
                .iter()
                .map(|a| (asset_id.clone(), a.clone()))
                .collect::<Vec<_>>(),
            _ => vec![],
        };
        let assets = SourceAssets::new(entries)?;
        let path_changed = matches!(spec.input, SourceInput::Turned { .. })
            && (spec.controls.rounding != self.spec.controls.rounding
                || spec.controls.profile != self.spec.controls.profile
                || spec.controls.chamfer_smooth != self.spec.controls.chamfer_smooth);
        resolve_inner(
            &spec,
            &assets,
            if path_changed {
                None
            } else {
                self.path.clone()
            },
            self.checked.clone(),
        )
    }
    pub fn primitive_packet(&self) -> Value {
        let p = &self.primitive;
        let mut out = json!({"obj":p.obj.0,"prim_type":p.prim_type,"world_matrix":p.world_matrix,"bbox_center":p.bbox_center,"rounding":p.rounding,"profile":p.profile,"chamfer_smooth":p.chamfer_smooth,"shape_param":p.shape_param,"bevel":p.bevel,"bevel_profile":p.bevel_profile,"bevel_chamfer_smooth":p.bevel_chamfer_smooth,"half_extents":p.half_extents,"min_scale_unused":p.min_scale_unused,"curve_cyclic":p.curve_cyclic,"curve_vert_start":p.curve_vert_start,"curve_vert_count":p.curve_vert_count,"taper":p.taper,"material_color":p.material_color,"material_blend":p.material_blend,"material_mix":p.material_mix,"curve_plane_matrix":p.curve_plane_matrix,"grid_hash":p.grid.hash,"grid_dims":p.grid.dims,"grid_origin":p.grid.origin,"grid_spacing":p.grid.spacing});
        if let Some(extra) = self
            .effective
            .get("primitive_extra")
            .and_then(Value::as_object)
        {
            out.as_object_mut().expect("packet").extend(extra.clone())
        }
        out
    }
    pub fn spline_packet(&self) -> Value {
        self.spline.as_ref().map_or(Value::Null, spline_packet)
    }
    pub fn legacy_half_extents(&self) -> Vec3 {
        let mut h = self.empty_authoring_bounds().map_or_else(
            || self.primitive.half_extents.map(f64::from),
            |bounds| bounds.half_extents.map(|value| f64::from(value as f32)),
        );
        // These are the old host preparation margins, separate from source
        // geometry and from the canonical compiler's outward-rounded bounds.
        if let SourceInput::Ngon {
            points, half_depth, ..
        } = &self.spec.input
        {
            let mut x = 0.001f64;
            let mut y = 0.001f64;
            for p in points {
                x = x.max(p[0].abs());
                y = y.max(p[1].abs())
            }
            h = [x + 0.1, y + 0.1, half_depth.max(0.001)].map(|v| f64::from(v as f32));
        }
        let tube = matches!(
            self.spec.input,
            SourceInput::Tube { .. } | SourceInput::Spring { .. }
        );
        if tube {
            let radius = f64::from(self.primitive.shape_param);
            let factor = self
                .path
                .as_ref()
                .map_or(1.0, |p| p.max_radius_factor().max(1.0));
            let pad = radius * factor + 0.02;
            h = h.map(|v| f64::from((v + pad) as f32));
        }
        if matches!(
            self.spec.input,
            SourceInput::Outline { .. }
                | SourceInput::Lathe { .. }
                | SourceInput::Turned { .. }
                | SourceInput::Text { .. }
                | SourceInput::TextFromPlane { .. }
        ) {
            h = h.map(|v| f64::from((v + 0.02) as f32));
        }
        h
    }
    pub fn legacy_packet(&self) -> Result<Value> {
        use super::super::preparation::math as legacy;
        let mut matrix = self.source_matrix().map(|v| f64::from(v as f32));
        if let Some(values) = self
            .effective
            .get("primitive_extra")
            .and_then(|v| v.get("_intrinsic_frame_scale"))
            .and_then(Value::as_array)
        {
            for (col, v) in values.iter().enumerate() {
                let scale = v.as_f64().expect("intrinsic scale") as f32;
                for row in 0..4 {
                    matrix[col * 4 + row] = f64::from(matrix[col * 4 + row] as f32 * scale);
                }
            }
        }
        let mut inverse = legacy::inverse_f32(&matrix).ok_or_else(|| {
            ModelingError::new(
                "UNSUPPORTED_LEGACY_FRAME",
                "legacy source frame is not invertible in stored-f32 arithmetic",
            )
        })?;
        let mut center = self
            .empty_authoring_bounds()
            .map_or(self.primitive.bbox_center, |bounds| {
                bounds.center.map(|value| f64::from(value as f32))
            });
        if matches!(self.spec.input, SourceInput::Ngon { .. }) {
            center = [0.0, 0.0, self.spec.place[2]];
        }
        if center.iter().any(|v| *v != 0.0) {
            let mut translation = super::super::identity_matrix();
            for i in 0..3 {
                translation[12 + i] = f64::from(-center[i] as f32);
            }
            // Stored-f32 products accumulated in f64, then stored once. This
            // reproduces the host matrix product, including signed-zero lanes.
            let before = inverse;
            inverse = std::array::from_fn(|i| {
                let (col, row) = (i / 4, i % 4);
                f64::from((0..4).fold(0.0, |sum, k| {
                    sum + f64::from(translation[k * 4 + row] as f32 * before[col * 4 + k] as f32)
                }) as f32)
            });
        }
        finite(inverse)?;
        let half = self.legacy_half_extents();
        finite(half)?;
        let wc: Vec3 = std::array::from_fn(|r| {
            matrix[r] * center[0]
                + matrix[4 + r] * center[1]
                + matrix[8 + r] * center[2]
                + matrix[12 + r]
        });
        let reach: Vec3 = std::array::from_fn(|r| {
            matrix[r].abs() * half[0]
                + matrix[4 + r].abs() * half[1]
                + matrix[8 + r].abs() * half[2]
        });
        let lo: Vec3 =
            std::array::from_fn(|i| wc[i] - reach[i] - eas3l_compile::transform::BBOX_PADDING);
        let hi: Vec3 =
            std::array::from_fn(|i| wc[i] + reach[i] + eas3l_compile::transform::BBOX_PADDING);
        finite(lo.into_iter().chain(hi))?;
        let mut out = self.primitive_packet();
        let map = out.as_object_mut().expect("primitive packet");
        if self.empty_authoring_bounds().is_some() {
            map.insert("bbox_center".into(), json!(center));
        }
        map.insert("flat_inv".into(), json!(inverse));
        map.insert("flat_inv_matrix".into(), json!(inverse));
        map.insert(
            "inv_matrix".into(),
            json!((0..4)
                .map(|r| (0..4).map(|c| inverse[c * 4 + r]).collect::<Vec<_>>())
                .collect::<Vec<_>>()),
        );
        map.insert("half_extents".into(), json!(half));
        map.insert(
            "min_scale".into(),
            json!(super::super::preparation::field_scale(&matrix)?),
        );
        map.insert("bbox_min".into(), json!(lo));
        map.insert("bbox_max".into(), json!(hi));
        let c = &self.spec.controls;
        for (key, value) in [
            ("rounding", c.rounding),
            ("profile", c.profile),
            ("chamfer_smooth", c.chamfer_smooth),
            ("bevel", c.bevel),
            ("bevel_profile", c.bevel_profile),
            ("bevel_chamfer_smooth", c.bevel_chamfer_smooth),
        ] {
            let value = if matches!(self.spec.input, SourceInput::Infill { .. })
                && matches!(
                    key,
                    "rounding" | "chamfer_smooth" | "bevel" | "bevel_chamfer_smooth"
                ) {
                0.0
            } else {
                value
            };
            map.insert(key.into(), json!(value));
        }
        let kind = if matches!(self.spec.input, SourceInput::Lathe { .. }) {
            PRIM_CURVE_REVOLVE
        } else {
            self.primitive.prim_type
        };
        map.insert("type".into(), json!(kind));
        map.insert("prim_type".into(), json!(kind));
        if let SourceInput::Lathe { angle, .. } = &self.spec.input {
            map.insert("shape_param".into(), json!(angle));
        }
        if matches!(self.spec.input, SourceInput::Screw { .. }) {
            map.insert(
                "screw_params".into(),
                json!(
                    self.spline
                        .as_ref()
                        .expect("resolved Screw descriptor")
                        .poly_verts
                ),
            );
        }
        Ok(out)
    }
    pub fn packet(&self) -> Value {
        let mut packet = json!({"format":"easel.source","version":SOURCE_API_VERSION,"primitive":self.primitive_packet(),"spline":self.spline_packet(),"bounds":self.bounds,"authoring_bounds":self.spec.authoring_bounds,"effective":self.effective,"path":self.path.as_ref().map(|p|p.packet()),"row_count":self.rows.len(),"required_assets":self.assets.iter().map(|a|json!({"hash":a.hash,"dims":a.dims,"origin":a.origin,"spacing":a.spacing})).collect::<Vec<_>>()});
        if let Some(profile) = self.profile_source.as_deref() {
            packet["profile_source"] = json!(profile);
        }
        packet
    }
}
pub fn spline_packet(s: &RawCurveSpline) -> Value {
    match s.kind {
        CurveKind::Faces => json!({"kind":"faces","is_cyclic":s.is_cyclic,"segments":s.segments}),
        CurveKind::Revolve => {
            json!({"kind":"revolve","is_cyclic":s.is_cyclic,"segments":s.segments,"resolution_u":s.resolution_u,"rounding":s.rounding})
        }
        CurveKind::Tube => {
            json!({"kind":"tube","is_cyclic":s.is_cyclic,"segments_3d":s.segments_3d,"seg_radii":s.seg_radii})
        }
        CurveKind::Rail => {
            let mut packet = json!({"kind":"rail","is_cyclic":s.is_cyclic,"segments_3d":s.segments_3d,"seg_radii":s.seg_radii,"seg_twists":s.seg_twists,"section_line":s.section_line,"section_sides":s.section_sides,"section_inner":s.section_inner,"section_mirror":s.section_mirror,"section_joints":s.section_joints});
            // (Only a Line carries it: every other Rail's packet is as it was.)
            if s.section_keep_height {
                packet["section_keep_height"] = json!(true);
            }
            packet
        }
        CurveKind::Ngon => {
            json!({"kind":"ngon","is_cyclic":s.is_cyclic,"poly_verts":s.poly_verts,"poly_radii":s.poly_radii,"poly_profiles":s.poly_profiles,"poly_smooths":s.poly_smooths})
        }
        CurveKind::Screw => json!({"kind":"screw","is_cyclic":false,"poly_verts":s.poly_verts}),
        CurveKind::Text => {
            json!({"kind":"text","is_cyclic":true,"contours":s.contours.iter().map(|c|json!({"segments":c.segments,"is_cyclic":c.is_cyclic})).collect::<Vec<_>>()})
        }
    }
}
fn raw(spec: &SourceSpec) -> Result<RawPrim> {
    let c = &spec.controls;
    super::super::validate::matrix(&spec.matrix, false)?;
    finite(spec.bbox_center)?;
    finite(spec.datum)?;
    finite(spec.place)?;
    if let Some(bounds) = spec.authoring_bounds {
        text::validate_bounds(bounds)?;
    }
    finite([
        c.rounding,
        c.profile,
        c.chamfer_smooth,
        c.bevel,
        c.bevel_profile,
        c.bevel_chamfer_smooth,
        c.taper,
        c.profile_rounding,
    ])?;
    if let Some(a) = c.draft_angle {
        finite([a])?
    }
    let n = super::super::validate::number;
    Ok(RawPrim {
        obj: ObjectId(0),
        world_matrix: spec.matrix,
        bbox_center: spec.bbox_center,
        prim_type: PRIM_BOX,
        rounding: n(c.rounding, "rounding")?,
        profile: n(c.profile, "profile")?,
        chamfer_smooth: n(c.chamfer_smooth, "chamfer smooth")?,
        shape_param: 0.0,
        bevel: n(c.bevel, "bevel")?,
        bevel_profile: n(c.bevel_profile, "bevel profile")?,
        bevel_chamfer_smooth: n(c.bevel_chamfer_smooth, "bevel smooth")?,
        half_extents: [0.001; 3],
        min_scale_unused: 0.0,
        curve_cyclic: false,
        curve_vert_start: 0,
        curve_vert_count: 0,
        taper: 0.0,
        material_color: [0.8; 3],
        material_blend: 0.0,
        material_mix: 0.0,
        curve_plane_matrix: None,
        grid: MeshGridRef::default(),
    })
}
fn narrow(v: f64) -> Result<f32> {
    super::super::validate::number(v, "source parameter")
}
fn validate_source_primitive(p: &RawPrim) -> Result<()> {
    super::super::validate::matrix(&p.world_matrix, false)?;
    finite(p.bbox_center)?;
    for v in p.half_extents {
        if !v.is_finite() || v <= 0.0 {
            return Err(invalid(
                "source dimensions exceed finite f32 representation",
            ));
        }
    }
    for row in 0..3 {
        let center = (0..3)
            .map(|col| p.world_matrix[col * 4 + row] * p.bbox_center[col])
            .sum::<f64>()
            + p.world_matrix[12 + row];
        let reach = (0..3)
            .map(|col| p.world_matrix[col * 4 + row].abs() * f64::from(p.half_extents[col]))
            .sum::<f64>();
        narrow(center - reach - eas3l_compile::transform::BBOX_PADDING)?;
        narrow(center + reach + eas3l_compile::transform::BBOX_PADDING)?;
    }
    Ok(())
}
fn set_bounds(p: &mut RawPrim, b: Option<SourceBounds>) -> Result<()> {
    if let Some(b) = b {
        finite(b.center)?;
        finite(b.half_extents)?;
        p.bbox_center = b.center;
        p.half_extents = [
            narrow(b.half_extents[0].max(0.001))?,
            narrow(b.half_extents[1].max(0.001))?,
            narrow(b.half_extents[2].max(0.001))?,
        ]
    }
    Ok(())
}
pub fn generated_storage(path: &mut PathSpec, storage: GeneratedStorage) {
    if storage == GeneratedStorage::BlenderF32 {
        for p in &mut path.points {
            *p = p.map(|v| f64::from(v as f32))
        }
        if let Some(h) = &mut path.handles {
            for p in h.iter_mut().flatten() {
                *p = p.map(|v| f64::from(v as f32))
            }
        }
        for v in path
            .radii
            .iter_mut()
            .chain(&mut path.roundings)
            .chain(&mut path.smooths)
        {
            *v = f64::from(*v as f32)
        }
    }
}
pub fn generated_turned_path(
    profile: &TurnedSpec,
    datum: Vec3,
    controls: &SourceControls,
    storage: GeneratedStorage,
) -> Result<(PathSpec, Value)> {
    finite(datum)?;
    finite([controls.rounding, controls.profile, controls.chamfer_smooth])?;
    let (points, effective) = turned::effective_turned(profile)?;
    let count = points.len();
    let profile_id = controls.profile.round_ties_even() as u32;
    let mut path = PathSpec {
        points: points
            .iter()
            .map(|p| [p[0], 0.0, p[1] + datum[2]])
            .collect(),
        kinds: vec![CORNER; count],
        roundings: vec![controls.rounding; count],
        profiles: vec![profile_id; count],
        smooths: vec![controls.chamfer_smooth; count],
        cyclic: true,
        ..Default::default()
    };
    generated_storage(&mut path, storage);
    Ok((path, effective))
}
pub fn generated_spring_path(
    input: &SourceInput,
    datum: Vec3,
    storage: GeneratedStorage,
) -> Result<PathSpec> {
    finite(datum)?;
    let SourceInput::Spring {
        radius,
        pitch,
        turns,
        left_handed,
        centered,
        tolerance,
        max_segments,
        ..
    } = input
    else {
        return Err(invalid(
            "Spring path generation requires Spring source input",
        ));
    };
    let pitch = if *left_handed { -pitch.abs() } else { *pitch };
    let mut path =
        helical::helix_path(*radius, pitch, *turns, *centered, *tolerance, *max_segments)?;
    for p in &mut path.points {
        *p = add(*p, datum)
    }
    generated_storage(&mut path, storage);
    Ok(path)
}
pub fn resolve_source(spec: &SourceSpec) -> Result<Arc<ResolvedSource>> {
    resolve_source_with_assets(spec, &SourceAssets::default())
}
pub fn resolve_source_with_assets(
    spec: &SourceSpec,
    assets: &SourceAssets,
) -> Result<Arc<ResolvedSource>> {
    resolve_inner(spec, assets, None, None)
}
fn resolve_inner(
    spec: &SourceSpec,
    assets: &SourceAssets,
    reuse: Option<Arc<BuiltPath>>,
    reuse_checked: Option<Arc<CheckedCurve>>,
) -> Result<Arc<ResolvedSource>> {
    let mut p = raw(spec)?;
    if matches!(spec.input, SourceInput::Profile { .. }) {
        let profile = super::profile::build(spec, p)?;
        return Ok(Arc::new(ResolvedSource {
            data: ResolvedSourceData {
                primitive: profile.primitive,
                spline: None,
                bounds: profile.bounds,
                effective: json!({}),
                path: None,
                rows: Arc::from([]),
                cpu_rows: None,
                modifiers: Vec::new(),
                assets: Vec::new(),
                checked: None,
                profile_source: Some(profile.attachment),
                checked_profile: Some(profile.plan),
                spec: Arc::new(spec.clone()),
            },
        }));
    }
    let c = &spec.controls;
    let mut spline = None;
    let mut path = None;
    let mut bounds = None;
    let mut effective = json!({});
    let mut modifiers = vec![];
    let mut owned_assets = vec![];
    let mut extra = json!({});
    let built = |input: &PathSpec, family, hollow| -> Result<Arc<BuiltPath>> {
        if let Some(p) = &reuse {
            return Ok(p.clone());
        }
        build_path(&normalize_path(input, family, hollow)?)
    };
    match &spec.input {
        SourceInput::Profile { .. } => {
            unreachable!("profile source resolves before the legacy curve path")
        }
        SourceInput::Analytic {
            primitive_kind,
            half_extents,
            shape_param,
        } => {
            finite(*half_extents)?;
            finite([*shape_param])?;
            p.prim_type = primitive_kind.primitive_id();
            if *primitive_kind == super::super::AnalyticKind::Capsule
                && half_extents[2] < half_extents[0].min(half_extents[1])
            {
                return Err(ModelingError::new(
                    "INVALID_DIMENSIONS",
                    "capsule half-height must contain its intrinsic radius",
                ));
            }
            if matches!(
                primitive_kind,
                super::super::AnalyticKind::Cone | super::super::AnalyticKind::Trapezoid
            ) && !(0.0..=1.0).contains(shape_param)
            {
                return Err(ModelingError::new(
                    "INVALID_DIMENSIONS",
                    "cone/trapezoid cap ratio must be in0..=1",
                ));
            }
            p.half_extents = half_extents.map(|v| v.max(0.001) as f32);
            p.shape_param = narrow(if *primitive_kind == super::super::AnalyticKind::Prism {
                shape_param.max(3.0)
            } else {
                *shape_param
            })?;
            if *primitive_kind == super::super::AnalyticKind::Prism {
                p.taper = narrow(c.taper)?;
            }
        }
        SourceInput::Ellipsoid { half_extents } => {
            finite(*half_extents)?;
            let (scale, r) = turned::ellipsoid_scale(*half_extents);
            p.prim_type = PRIM_SPHERE;
            p.half_extents = [narrow(r)?; 3];
            for col in 0..3 {
                for row in 0..4 {
                    p.world_matrix[col * 4 + row] *= scale[col]
                }
            }
            p.bbox_center = std::array::from_fn(|i| p.bbox_center[i] / scale[i]);
            extra = json!({"_intrinsic_frame_scale":scale});
            effective["ellipsoid_scale"] = json!(scale)
        }
        SourceInput::Torus {
            major_radius,
            minor_radius,
        } => {
            finite([*major_radius, *minor_radius])?;
            let a = major_radius.max(0.001);
            let b = minor_radius.max(0.001);
            p.prim_type = PRIM_TORUS;
            p.half_extents = [narrow(a + b)?, narrow(b)?, narrow(a + b)?]
        }
        SourceInput::Tube {
            path: input,
            radius,
        } => {
            let b = built(input, PathFamily::Tube, None)?;
            bounds = b.tube_bounds(*radius)?;
            p.prim_type = PRIM_CURVE_TUBE;
            p.shape_param = narrow(*radius)?;
            spline = Some(RawCurveSpline {
                kind: CurveKind::Tube,
                is_cyclic: b.cyclic,
                segments_3d: b.segments.clone(),
                seg_radii: b.seg_radii.clone(),
                ..Default::default()
            });
            path = Some(b)
        }
        SourceInput::Outline { path: input, depth } => {
            let b = built(input, PathFamily::Outline, None)?;
            bounds = b.outline_bounds(*depth)?;
            p.prim_type = PRIM_CURVE;
            p.taper = narrow(
                c.draft_angle
                    .map_or(c.taper, |a| -a.clamp(0.0, 60f64.to_radians()).tan()),
            )?;
            spline = Some(RawCurveSpline::faces(
                b.cyclic && !b.segments.is_empty(),
                if b.cyclic {
                    b.segments.iter().map(|s| s.map(|p| [p[0], p[1]])).collect()
                } else {
                    vec![]
                },
            ));
            path = Some(b)
        }
        SourceInput::Rail {
            path: input,
            section,
            radius,
            twists,
        } => {
            let b = built(input, PathFamily::Rail, None)?;
            let radius = if section.kind == SectionKind::Points {
                section::points_section(&section.points).map_or(*radius, |v| v.1)
            } else {
                *radius
            };
            let twists = if input.twists.len() >= 2 {
                [input.twists[0], *input.twists.last().expect("twists")]
            } else {
                *twists
            };
            let st = b.seg_twists(twists);
            let section = section::plain_section(section)?;
            bounds = b.rail_bounds(radius, twists, section.keep_height)?;
            p.prim_type = PRIM_CURVE_RAIL;
            p.shape_param = narrow(radius)?;
            spline = Some(RawCurveSpline {
                kind: CurveKind::Rail,
                is_cyclic: b.cyclic,
                segments_3d: b.segments.clone(),
                seg_radii: b.seg_radii.clone(),
                seg_twists: st,
                section_line: section.line,
                section_sides: section.sides,
                section_inner: section.inner,
                section_mirror: section.mirror,
                section_joints: section.joints,
                section_keep_height: section.keep_height,
                ..Default::default()
            });
            path = Some(b)
        }
        SourceInput::Section {
            section,
            half_extents,
        } => {
            finite(*half_extents)?;
            let radius = half_extents[0].min(half_extents[1]).max(0.001);
            let polygon = section::section_polygon(
                section,
                radius,
                c.bevel,
                c.bevel_profile.round_ties_even() as u32,
                c.bevel_chamfer_smooth,
            )?;
            let outline = section::section_joints(section)?.0;
            let reach = outline
                .iter()
                .flatten()
                .map(|v| v.abs() * radius)
                .fold(radius, f64::max);
            bounds = Some(SourceBounds {
                center: spec.bbox_center,
                half_extents: [reach, reach, half_extents[2].max(0.001)],
            });
            p.prim_type = PRIM_NGON;
            p.taper = narrow(c.taper)?;
            extra = json!({"section_side":c.bevel,"section_side_profile":c.bevel_profile.round_ties_even()as u32,"section_side_smooth":c.bevel_chamfer_smooth});
            p.bevel = 0.0;
            p.bevel_profile = 0.0;
            p.bevel_chamfer_smooth = 0.0;
            spline = Some(polygon_spline(polygon));
        }
        SourceInput::Lathe {
            path: input,
            source,
            section,
            radius,
            major_radius,
            angle,
            legacy_hollow,
        } => {
            finite([*radius, *major_radius, *angle])?;
            p.prim_type = PRIM_CURVE_REVOLVE;
            p.shape_param = narrow(*angle)?;
            extra = json!({"profile_rounding":c.profile_rounding});
            if *source == LatheSource::Points {
                let b = built(input, PathFamily::Lathe, *legacy_hollow)?;
                bounds = b.lathe_bounds()?;
                spline = Some(RawCurveSpline {
                    kind: CurveKind::Revolve,
                    is_cyclic: !b.segments.is_empty(),
                    segments: b.profile_segments(),
                    resolution_u: if b.segments.is_empty() { 0 } else { 12 },
                    rounding: if b.segments.is_empty() {
                        0.0
                    } else {
                        narrow(c.profile_rounding)?
                    },
                    ..Default::default()
                });
                path = Some(b)
            } else {
                let r = if section.kind == SectionKind::Points {
                    section::points_section(&section.points).map_or(*radius, |v| v.1)
                } else {
                    *radius
                };
                let mut poly = lathe::section_polygon(
                    section,
                    r.max(0.001),
                    c.bevel,
                    c.bevel_profile.round_ties_even() as u32,
                    c.bevel_chamfer_smooth,
                )?;
                if *source == LatheSource::Ring {
                    let shift = lathe::place_ring(*major_radius, &mut poly.0)?;
                    effective["major_radius"] = json!(shift)
                }
                if !poly.0.is_empty() {
                    let r = poly.0.iter().map(|v| v[0]).fold(0.001, f64::max);
                    let lo = poly.0.iter().map(|v| v[1]).fold(f64::INFINITY, f64::min);
                    let hi = poly
                        .0
                        .iter()
                        .map(|v| v[1])
                        .fold(f64::NEG_INFINITY, f64::max);
                    bounds = Some(SourceBounds {
                        center: [0.0, 0.0, (lo + hi) * 0.5],
                        half_extents: [r, r, ((hi - lo) * 0.5).max(0.001)],
                    });
                }
                extra["lathe_side"] = json!(c.bevel);
                extra["lathe_side_profile"] = json!(c.bevel_profile.round_ties_even() as u32);
                extra["lathe_side_smooth"] = json!(c.bevel_chamfer_smooth);
                p.bevel = 0.0;
                p.bevel_profile = 0.0;
                p.bevel_chamfer_smooth = 0.0;
                if *source == LatheSource::Ball
                    && section.kind == SectionKind::Rectangle
                    && *angle >= 62_831.0 / 10_000.0
                    && (c.bevel <= 0.0
                        || (c.bevel_profile.round_ties_even() == 0.0 && c.bevel >= 1e-4))
                {
                    p.prim_type = PRIM_CYLINDER;
                    p.shape_param = 0.0;
                    let h = bounds.expect("rectangle bounds").half_extents;
                    p.rounding = narrow(c.bevel.max(0.0).min(h[0]).min(h[2]))?;
                    p.profile = narrow(c.bevel_profile)?;
                    p.chamfer_smooth = narrow(c.bevel_chamfer_smooth)?;
                    extra = json!({});
                    effective["route"] = json!("RECTANGLE_BALL_CYLINDER")
                } else {
                    lathe::place_height(spec.place[2], &mut poly.0)?;
                    spline = Some(polygon_spline(poly));
                }
            }
        }
        SourceInput::Turned { profile, angle } => {
            let (input, e) = generated_turned_path(profile, spec.datum, c, spec.generated_storage)?;
            effective = e;
            let b = built(&input, PathFamily::Lathe, None)?;
            bounds = b.lathe_bounds()?;
            p.prim_type = PRIM_CURVE_REVOLVE;
            p.shape_param = narrow(*angle)?;
            spline = Some(RawCurveSpline {
                kind: CurveKind::Revolve,
                is_cyclic: true,
                segments: b.profile_segments(),
                resolution_u: 12,
                rounding: narrow(c.profile_rounding)?,
                ..Default::default()
            });
            path = Some(b);
            extra = json!({"profile_rounding":c.profile_rounding})
        }
        SourceInput::Spring {
            pitch,
            wire_radius,
            left_handed,
            tolerance,
            ..
        } => {
            let pitch = if *left_handed { -pitch.abs() } else { *pitch };
            let input = generated_spring_path(&spec.input, spec.datum, spec.generated_storage)?;
            let b = built(&input, PathFamily::Tube, None)?;
            bounds = b.tube_bounds(*wire_radius)?;
            p.prim_type = PRIM_CURVE_TUBE;
            p.shape_param = narrow(*wire_radius)?;
            spline = Some(RawCurveSpline {
                kind: CurveKind::Tube,
                is_cyclic: false,
                segments_3d: b.segments.clone(),
                seg_radii: b.seg_radii.clone(),
                ..Default::default()
            });
            path = Some(b);
            effective = json!({"segments":input.points.len()-1,"pitch":pitch,"tolerance":tolerance})
        }
        SourceInput::Screw {
            core_radius,
            thread_depth,
            pitch,
            length,
            bevel,
            thread_profile,
            left_handed,
            centered,
        } => {
            effective = turned::screw_dimensions(
                *core_radius,
                *thread_depth,
                *pitch,
                *length,
                *bevel,
                *thread_profile,
                *left_handed,
                *centered,
                spec.datum,
            )?;
            let get = |k: &str| effective[k].as_f64().expect("effective screw number");
            let core = get("core_radius");
            let depth = get("thread_depth");
            let pitch = get("pitch") * if *left_handed { -1.0 } else { 1.0 };
            let len = get("length");
            let b = get("bevel");
            let profile = match thread_profile {
                ThreadProfile::Triangle => 0.0,
                ThreadProfile::Trapezoid => 1.0,
                ThreadProfile::Round => 2.0,
            };
            p.prim_type = PRIM_SCREW;
            bounds = Some(SourceBounds {
                center: serde_json::from_value(effective["bbox_center"].clone())
                    .expect("effective center"),
                half_extents: [core + depth, core + depth, len * 0.5],
            });
            spline = Some(RawCurveSpline {
                kind: CurveKind::Screw,
                poly_verts: vec![[core, depth], [pitch, len], [b, profile]],
                ..Default::default()
            })
        }
        SourceInput::Ngon {
            points,
            radii,
            profiles,
            smooths,
            half_depth,
        } => {
            finite(points.iter().flatten().chain(radii).chain(smooths).copied())?;
            if points.len() > 4096 {
                return Err(capacity("polygon source capacity exceeded"));
            }
            let mut center = [0.0; 3];
            let (mut hx, mut hy, pad) = (0.001f64, 0.001f64, 0.1f64);
            for v in points {
                hx = hx.max(v[0].abs());
                hy = hy.max(v[1].abs())
            }
            let mut pad = pad;
            if c.taper > 0.0 && !points.is_empty() {
                let lo = [
                    points.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min),
                    points.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min),
                ];
                let hi = [
                    points
                        .iter()
                        .map(|p| p[0])
                        .fold(f64::NEG_INFINITY, f64::max),
                    points
                        .iter()
                        .map(|p| p[1])
                        .fold(f64::NEG_INFINITY, f64::max),
                ];
                center = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, 0.0];
                hx = ((hi[0] - lo[0]) * 0.5).max(0.001);
                hy = ((hi[1] - lo[1]) * 0.5).max(0.001);
                pad = 0.02 * hx.max(hy)
            }
            bounds = Some(SourceBounds {
                center,
                half_extents: [hx + pad, hy + pad, half_depth.max(0.001)],
            });
            p.prim_type = PRIM_NGON;
            p.taper = narrow(c.taper)?;
            spline = Some(RawCurveSpline {
                kind: CurveKind::Ngon,
                is_cyclic: true,
                poly_verts: points
                    .iter()
                    .map(|v| [v[0] - center[0], v[1] - center[1]])
                    .collect(),
                poly_radii: radii.clone(),
                poly_profiles: profiles.clone(),
                poly_smooths: smooths.clone(),
                ..Default::default()
            });
        }
        SourceInput::Text {
            contours,
            half_depth,
        } => {
            finite([*half_depth])?;
            if *half_depth < 0.0 {
                return Err(invalid("Text half_depth must be nonnegative"));
            }
            p.prim_type = PRIM_TEXT;
            p.taper = narrow(
                c.draft_angle
                    .map_or(c.taper, |a| -a.clamp(0.0, 60f64.to_radians()).tan()),
            )?;
            let contours = text::contours(contours, false)?;
            let segs = contours
                .iter()
                .flat_map(|c| c.segments.iter().map(|s| s.map(|p| [p[0], p[1], 0.0])))
                .collect::<Vec<_>>();
            if let Some((lo, hi)) = curve_bounds(&segs) {
                bounds = Some(SourceBounds {
                    center: [
                        (lo[0] + hi[0]) * 0.5,
                        (lo[1] + hi[1]) * 0.5,
                        spec.bbox_center[2],
                    ],
                    half_extents: [(hi[0] - lo[0]) * 0.5, (hi[1] - lo[1]) * 0.5, *half_depth],
                });
            }
            spline = Some(RawCurveSpline::text(
                contours
                    .iter()
                    .map(|c| RawTextContour {
                        segments: c.segments.clone(),
                        is_cyclic: c.is_cyclic,
                    })
                    .collect(),
            ));
        }
        SourceInput::TextFromPlane {
            contours,
            depth,
            bounds_policy,
        } => {
            p.prim_type = PRIM_TEXT;
            p.taper = narrow(
                c.draft_angle
                    .map_or(c.taper, |a| -a.clamp(0.0, 60f64.to_radians()).tan()),
            )?;
            let contours = text::contours(contours, bounds_policy.storage_f32)?;
            let result = text::bounds_from_contours(&contours, *depth, *bounds_policy)?;
            bounds = result.bounds;
            effective["text_bounds"] = serde_json::to_value(result)
                .expect("finite Text bounds have a native numeric representation");
            spline = Some(RawCurveSpline::text(
                contours
                    .into_iter()
                    .map(|c| RawTextContour {
                        segments: c.segments,
                        is_cyclic: c.is_cyclic,
                    })
                    .collect(),
            ));
        }
        SourceInput::Curve {
            splines,
            body,
            depth,
            radius,
            angle,
        } => {
            if splines.len() > 4096 {
                return Err(capacity("curve spline capacity exceeded"));
            }
            let mut segments = vec![];
            let mut radii = vec![];
            let mut cyclic = false;
            for s in splines {
                let ex = curve_input::extract_curve(
                    s,
                    *body == CurveBody::Tube,
                    *body == CurveBody::Lathe,
                    None,
                )?;
                if ex.segments_3d.is_empty() {
                    continue;
                }
                if !segments.is_empty() {
                    return Err(ModelingError::new("UNSUPPORTED_MULTIPART_SOURCE","one Curve source cannot join disconnected active splines; author distinct Curve nodes and combine them, or use a Text contour source"));
                }
                segments = ex.segments_3d;
                radii = ex.seg_radii;
                cyclic = ex.is_cyclic;
            }
            let b = Arc::new(BuiltPath::from_data(PathData {
                segments,
                seg_radii: radii,
                cyclic,
                ..Default::default()
            }));
            match body {
                CurveBody::Tube => {
                    p.prim_type = PRIM_CURVE_TUBE;
                    p.shape_param = narrow(*radius)?;
                    bounds = b.tube_bounds(*radius)?;
                    spline = Some(RawCurveSpline {
                        kind: CurveKind::Tube,
                        is_cyclic: cyclic,
                        segments_3d: b.segments.clone(),
                        seg_radii: b.seg_radii.clone(),
                        ..Default::default()
                    })
                }
                CurveBody::Outline => {
                    p.prim_type = PRIM_CURVE;
                    let mut closed = b.data_copy();
                    closed.cyclic = true;
                    bounds = BuiltPath::from_data(closed).outline_bounds(*depth)?;
                    spline = Some(RawCurveSpline::faces(
                        cyclic,
                        b.segments.iter().map(|s| s.map(|p| [p[0], p[1]])).collect(),
                    ))
                }
                CurveBody::Lathe => {
                    p.prim_type = PRIM_CURVE_REVOLVE;
                    p.shape_param = narrow(*angle)?;
                    let mut lathe = b.data_copy();
                    lathe.segments = lathe
                        .segments
                        .iter()
                        .map(|s| s.map(|p| [p[0], 0.0, p[1]]))
                        .collect();
                    bounds = BuiltPath::from_data(lathe).lathe_bounds()?;
                    spline = Some(RawCurveSpline {
                        kind: CurveKind::Revolve,
                        is_cyclic: cyclic,
                        segments: b.segments.iter().map(|s| s.map(|p| [p[0], p[1]])).collect(),
                        resolution_u: 12,
                        rounding: narrow(c.profile_rounding)?,
                        ..Default::default()
                    })
                }
            }
            path = Some(b)
        }
        SourceInput::Mesh {
            asset_id,
            scale,
            offset,
        } => {
            finite(*scale)?;
            finite(*offset)?;
            if scale.iter().any(|v| *v <= 0.0) {
                return Err(invalid("mesh intrinsic scale must be positive"));
            }
            let a = assets.grid(asset_id)?.clone();
            p.prim_type = PRIM_MESH;
            p.bbox_center = std::array::from_fn(|i| a.surface.center[i] + offset[i] / scale[i]);
            p.half_extents = a.surface.half_extents.map(|v| v as f32);
            for col in 0..3 {
                for row in 0..4 {
                    p.world_matrix[col * 4 + row] *= scale[col]
                }
            }
            p.grid = MeshGridRef {
                hash: a.hash,
                dims: a.dims,
                origin: std::array::from_fn(|i| (a.origin[i] - a.surface.center[i]) as f32),
                spacing: narrow(a.spacing)?,
            };
            if *scale != [1.0; 3] {
                // Pose patches need only the nonidentity diagonal. Offset
                // already lives in bbox_center and in the authored spec.
                extra = json!({"_intrinsic_frame_scale":scale});
            }
            bounds = Some(SourceBounds {
                center: std::array::from_fn(|i| a.surface.center[i] * scale[i] + offset[i]),
                half_extents: std::array::from_fn(|i| a.surface.half_extents[i] * scale[i]),
            });
            owned_assets.push(a)
        }
        SourceInput::Infill {
            half_extents,
            pattern,
            mode,
            cell_size,
            wall,
            shell,
            offset,
            frame,
            rotation,
            phase,
            origin,
            use_shell,
            include_shell,
        } => {
            p.prim_type = PRIM_BOX;
            p.half_extents = half_extents.map(|v| v.max(0.001) as f32);
            p.rounding = 0.0;
            p.bevel = 0.0;
            p.chamfer_smooth = 0.0;
            p.bevel_chamfer_smooth = 0.0;
            finite(
                half_extents
                    .iter()
                    .chain(cell_size)
                    .chain(rotation)
                    .chain(phase)
                    .chain(origin)
                    .copied()
                    .chain([*wall, *shell, *offset]),
            )?;
            let combined = nalgebra::Matrix4::from_column_slice(&spec.matrix)
                * nalgebra::Matrix4::from_column_slice(frame);
            let mut matrix = [0.0; 16];
            matrix.copy_from_slice(combined.as_slice());
            let pattern = match pattern {
                super::super::InfillPattern::Gyroid => "GYROID",
                super::super::InfillPattern::Diamond => "DIAMOND",
                super::super::InfillPattern::SchwarzP => "SCHWARZ_P",
            };
            let mode = match mode {
                super::super::InfillMode::Sheet => "SHEET",
                super::super::InfillMode::Positive => "POSITIVE",
                super::super::InfillMode::Negative => "NEGATIVE",
            };
            let slot = super::super::preparation::prepare_infill(
                &matrix, pattern, mode, *cell_size, *rotation, *phase, *origin,
            )?
            .to_slot()?;
            modifiers.push(RawModifier {
                modifier_type: eas3l_schema::modifiers::MOD_INFILL as i32,
                source_idx: 0,
                target_idx: -1,
                blend: narrow(*wall)?,
                blend_profile: narrow(if *include_shell && *use_shell {
                    *shell
                } else {
                    0.0
                })?,
                blend_smooth: narrow(*offset)?,
                slot_entry: Some(slot),
                ..Default::default()
            });
        }
    }
    if matches!(
        spec.input,
        SourceInput::Text { .. } | SourceInput::TextFromPlane { .. }
    ) {
        if let Some(bounds) = bounds {
            finite(bounds.center)?;
            p.bbox_center = bounds.center;
            p.half_extents = [
                narrow(bounds.half_extents[0])?,
                narrow(bounds.half_extents[1])?,
                narrow(bounds.half_extents[2])?,
            ];
        }
    } else if !matches!(spec.input, SourceInput::Mesh { .. }) {
        set_bounds(&mut p, bounds)?;
    }
    let place = match &spec.input {
        SourceInput::Outline { .. } | SourceInput::Ngon { .. } => [0.0, 0.0, spec.place[2]],
        SourceInput::Lathe {
            source: LatheSource::Points,
            ..
        } => [spec.place[0], spec.place[1], 0.0],
        SourceInput::Lathe { .. } => spec.place,
        _ => [0.0; 3],
    };
    if place != [0.0; 3] {
        p.bbox_center = add(p.bbox_center, place);
        if let Some(b) = &mut bounds {
            b.center = add(b.center, place)
        }
    }
    if matches!(p.prim_type, PRIM_CURVE | PRIM_CURVE_REVOLVE) {
        p.curve_plane_matrix = Some(super::super::identity_matrix())
    }
    // No f64 source may silently narrow into a malformed GPU transform/bound.
    validate_source_primitive(&p)?;
    let checked = admitted_curve(&p, spline.as_ref(), reuse_checked.as_ref())?;
    let rows = checked
        .as_ref()
        .map_or_else(|| Arc::from([]), |c| c.gpu_rows().clone());
    if matches!(spec.input, SourceInput::Text { .. }) {
        if let Some(reach) = text::packed_reach(&rows)? {
            // The certificate excludes half extents: expanding this culling
            // support does not alter a row or trigger a second geometric pack.
            for (axis, reach) in reach.into_iter().enumerate() {
                let value = narrow(reach)?;
                p.half_extents[axis] = if f64::from(value) < reach {
                    value.next_up()
                } else {
                    value
                };
            }
            bounds = Some(SourceBounds {
                center: p.bbox_center,
                half_extents: p.half_extents.map(f64::from),
            });
            validate_source_primitive(&p)?;
        } else {
            bounds = None;
        }
    } else if matches!(spec.input, SourceInput::TextFromPlane { .. }) {
        if rows.is_empty() {
            bounds = None;
        } else {
            text::prove_plane_bounds(&rows, p.half_extents)?;
        }
    }
    let cpu_rows = checked.as_ref().and_then(|c| c.screw_cpu_rows().cloned());
    effective["primitive_extra"] = extra;
    if bounds.is_none()
        && !matches!(
            spec.input,
            SourceInput::Tube { .. }
                | SourceInput::Outline { .. }
                | SourceInput::Lathe { .. }
                | SourceInput::Rail { .. }
                | SourceInput::Curve { .. }
                | SourceInput::Text { .. }
                | SourceInput::TextFromPlane { .. }
        )
    {
        bounds = Some(SourceBounds {
            center: p.bbox_center,
            half_extents: p.half_extents.map(f64::from),
        })
    }
    Ok(Arc::new(ResolvedSource {
        data: ResolvedSourceData {
            primitive: p,
            spline,
            bounds,
            effective,
            path,
            rows,
            cpu_rows,
            modifiers,
            assets: owned_assets,
            checked,
            profile_source: None,
            checked_profile: None,
            spec: Arc::new(spec.clone()),
        },
    }))
}
fn polygon_spline(poly: (Vec<Vec2>, Vec<f64>, Vec<u32>, Vec<f64>)) -> RawCurveSpline {
    RawCurveSpline {
        kind: CurveKind::Ngon,
        is_cyclic: true,
        poly_verts: poly.0,
        poly_radii: poly.1,
        poly_profiles: poly.2,
        poly_smooths: poly.3,
        ..Default::default()
    }
}

fn curve_error(error: CurveCheckError) -> ModelingError {
    match error {
        CurveCheckError::Capacity(message) => capacity(message),
        CurveCheckError::InvalidInput(message) | CurveCheckError::InvalidGeometry(message) => {
            invalid(message)
        }
        CurveCheckError::CacheMismatch(message) => {
            ModelingError::new("CURVE_CACHE_MISMATCH", message)
        }
    }
}
fn admitted_curve(
    primitive: &RawPrim,
    spline: Option<&RawCurveSpline>,
    cached: Option<&Arc<CheckedCurve>>,
) -> Result<Option<Arc<CheckedCurve>>> {
    let Some(spline) = spline else {
        if is_curve_primitive(primitive.prim_type) {
            return Err(invalid(
                "curve source requires an explicit kind-correct spline, including empty geometry",
            ));
        }
        return Ok(None);
    };
    if let Some(cached) = cached {
        match cached.validate_context(primitive, spline) {
            Ok(()) => return Ok(Some(cached.clone())),
            Err(CurveCheckError::CacheMismatch(_)) => {}
            Err(error) => return Err(curve_error(error)),
        }
    }
    check_curve(primitive, spline)
        .map(Some)
        .map_err(curve_error)
}
