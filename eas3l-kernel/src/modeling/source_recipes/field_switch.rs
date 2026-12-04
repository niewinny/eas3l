//! Portable field-switch measurements and complete numeric write transactions.
//! History, resource ownership and property publication remain client concerns.

use super::{finite, invalid, stored};
use crate::modeling::dimensions::Dimensions;
use crate::modeling::seeding::{self, InfillSeedPolicy, SeedPolicy, SeedRequest};
use crate::modeling::sources::{
    self, BuiltPath, GeneratedStorage, LatheSource, PathFamily, PathQuery, PathSpec, SectionKind,
    SectionSpec, SourceBounds, SourceQuery, Vec2, Vec3,
};
use crate::modeling::Result;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::sync::Arc;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RawArrayTypes {
    pub top: std::collections::BTreeMap<String, String>,
    pub points: Vec<std::collections::BTreeMap<String, String>>,
    pub polygon: Vec<std::collections::BTreeMap<String, String>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NgonPoint {
    pub co: Vec2,
    pub rounding: f64,
    pub profile: u32,
    pub smooth: f64,
    #[serde(default)]
    pub raw: Map<String, Value>,
}

/// Resolved scalar/point values and their original stored point records.
/// Values are already in the caller's units; storage controls read-after-write
/// rounding only, with no implicit viewport floors in the reusable service.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldState {
    #[serde(default)]
    pub raw_geometry: Map<String, Value>,
    #[serde(default)]
    pub raw_array_types: RawArrayTypes,
    pub primitive_type: String,
    #[serde(default)]
    pub function_variant: String,
    pub half_extents: Vec3,
    pub bbox_center: Vec3,
    pub place: Vec3,
    pub cone_cap: f64,
    pub taper: f64,
    pub rounding: f64,
    pub profile: u32,
    pub chamfer_smooth: f64,
    pub bevel: f64,
    pub bevel_profile: u32,
    pub bevel_chamfer_smooth: f64,
    pub prism_sides: u32,
    pub major_radius: f64,
    pub minor_radius: f64,
    pub ngon_depth: f64,
    pub tube_radius: f64,
    pub curve_depth: f64,
    pub revolve_angle: f64,
    pub twists: [f64; 2],
    pub section: SectionSpec,
    pub lathe_source: LatheSource,
    pub path: PathSpec,
    pub path_raw: Vec<Map<String, Value>>,
    pub ngon: Vec<NgonPoint>,
    #[serde(default)]
    pub legacy_hollow: Option<bool>,
    #[serde(default)]
    pub infill_cell_size: Option<Vec3>,
    #[serde(default)]
    pub infill_wall: Option<f64>,
    #[serde(default)]
    pub mesh_box: Option<Dimensions>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum FieldSwitch {
    Taper {
        state: Box<FieldState>,
    },
    EdgesEqual {
        state: Box<FieldState>,
    },
    TaperTarget {
        primitive_type: String,
        value: f64,
        edges_equal: bool,
    },
    Box {
        state: Box<FieldState>,
        policy: SeedPolicy,
    },
    TurnBox {
        state: Box<FieldState>,
        drawn: Dimensions,
        policy: SeedPolicy,
    },
    Fill {
        state: Box<FieldState>,
        source: String,
        source_section: SectionKind,
        destination: Dimensions,
        /// Reuse/refit the supplied path; false creates the target's seed.
        reuse_path: bool,
        #[serde(default)]
        restored: Option<RestoredPath>,
        policy: SeedPolicy,
        #[serde(default)]
        infill_policy: Option<InfillSeedPolicy>,
        #[serde(default)]
        storage: GeneratedStorage,
    },
    Carry {
        state: Box<FieldState>,
        source: String,
        target: String,
        source_bevel: bool,
        target_bevel: bool,
        source_polygon: bool,
        target_polygon: bool,
        #[serde(default)]
        taper: Option<f64>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RestoredPath {
    pub points: Vec<Map<String, Value>>,
    pub cyclic: bool,
    #[serde(default)]
    pub radius: Option<f64>,
}

fn is_path(kind: &str) -> bool {
    matches!(kind, "TUBE" | "OUTLINE" | "LATHE" | "RAIL")
}
fn sweep(kind: &str) -> bool {
    matches!(kind, "TUBE" | "RAIL")
}
fn split_edge(kind: &str) -> bool {
    matches!(kind, "OBLONG" | "TRAPEZOID" | "PRISM" | "SECTION")
}
fn known_kind(kind: &str) -> bool {
    matches!(
        kind,
        "BOX"
            | "OBLONG"
            | "TRAPEZOID"
            | "CYLINDER"
            | "CONE"
            | "CAPSULE"
            | "SPHERE"
            | "PRISM"
            | "SECTION"
            | "TORUS"
            | "NGON"
            | "TUBE"
            | "OUTLINE"
            | "LATHE"
            | "RAIL"
            | "TEXT"
            | "MESH"
            | "INFILL"
            | "GYROID"
            | "DIAMOND"
            | "SCHWARZ_P"
            | "SCREW"
            | "PROFILE"
    )
}
fn profile_valid(profile: u32) -> bool {
    profile <= 13 || (32..=63).contains(&profile)
}
fn read<T: for<'de> Deserialize<'de>>(value: Value) -> Result<T> {
    serde_json::from_value(value).map_err(|e| invalid(&format!("native field-switch result: {e}")))
}
fn dimensions(center: Vec3, half_extents: Vec3) -> Dimensions {
    Dimensions {
        center,
        half_extents,
    }
}
fn seed(request: SeedRequest) -> Result<Value> {
    Ok(json!(seeding::prepare(request)?))
}
fn box_map(
    a: Dimensions,
    b: Dimensions,
    axes: [bool; 3],
    policy: SeedPolicy,
) -> Result<[[f64; 2]; 3]> {
    read(seed(SeedRequest::BoxMap {
        source: a,
        destination: b,
        axes,
        policy,
    })?)
}
fn bounds(points: &[Vec3], floor: f64) -> Option<Dimensions> {
    if points.is_empty() {
        return None;
    }
    let lo: Vec3 =
        std::array::from_fn(|i| points.iter().map(|p| p[i]).fold(f64::INFINITY, f64::min));
    let hi: Vec3 = std::array::from_fn(|i| {
        points
            .iter()
            .map(|p| p[i])
            .fold(f64::NEG_INFINITY, f64::max)
    });
    Some(dimensions(
        std::array::from_fn(|i| 0.5 * (lo[i] + hi[i])),
        std::array::from_fn(|i| (0.5 * (hi[i] - lo[i])).max(floor)),
    ))
}
fn validate(state: &FieldState, policy: SeedPolicy) -> Result<()> {
    // Reuse policy validation without inventing a separate floor contract.
    seeding::axis_map([0.0, 1.0], [0.0, 1.0], policy)?;
    for (key, value) in &state.raw_geometry {
        match key.as_str() {
            "half_extents" | "bbox_center" | "place" | "infill_cell_size" => {
                finite(read::<Vec3>(value.clone())?)?
            }
            "profile" | "bevel_profile" => {
                if !profile_valid(read(value.clone())?) {
                    return Err(invalid("unknown stored profile identifier"));
                }
            }
            "prism_sides" | "rail_sides" => {
                let _: u32 = read(value.clone())?;
            }
            "cone_cap"
            | "taper"
            | "rounding"
            | "chamfer_smooth"
            | "bevel"
            | "bevel_chamfer_smooth"
            | "major_radius"
            | "minor_radius"
            | "ngon_depth"
            | "tube_radius"
            | "curve_depth"
            | "revolve_angle"
            | "rail_inner"
            | "rail_aspect"
            | "infill_wall" => finite([read::<f64>(value.clone())?])?,
            _ => {}
        }
    }
    if !state.function_variant.is_empty() {
        serde_json::from_value::<super::Variant>(json!(state.function_variant))
            .map_err(|_| invalid("unknown named source variant"))?;
    }
    if !known_kind(&state.primitive_type)
        || !profile_valid(state.profile)
        || !profile_valid(state.bevel_profile)
        || state.path.profiles.iter().any(|p| !profile_valid(*p))
        || state.ngon.iter().any(|p| !profile_valid(p.profile))
    {
        return Err(invalid(
            "unknown field-switch primitive or profile identifier",
        ));
    }
    finite(
        state
            .half_extents
            .into_iter()
            .chain(state.bbox_center)
            .chain(state.place)
            .chain([
                state.cone_cap,
                state.taper,
                state.rounding,
                state.chamfer_smooth,
                state.bevel,
                state.bevel_chamfer_smooth,
                state.major_radius,
                state.minor_radius,
                state.ngon_depth,
                state.tube_radius,
                state.curve_depth,
                state.revolve_angle,
            ])
            .chain(state.twists),
    )?;
    if let Some(v) = state.infill_cell_size {
        finite(v)?;
    }
    if let Some(v) = state.infill_wall {
        finite([v])?;
    }
    if let Some(v) = state.mesh_box {
        finite(v.center.into_iter().chain(v.half_extents))?;
    }
    if state.path_raw.len() != state.path.points.len()
        || state.ngon.len() > 4096
        || state.path_raw.len() > 4096
        || (!state.raw_array_types.points.is_empty()
            && state.raw_array_types.points.len() != state.path_raw.len())
        || (!state.raw_array_types.polygon.is_empty()
            && state.raw_array_types.polygon.len() != state.ngon.len())
    {
        return Err(invalid(
            "field-switch point records must align and remain within capacity",
        ));
    }
    sources::validate_path(&state.path)?;
    for p in &state.ngon {
        finite(p.co.into_iter().chain([p.rounding, p.smooth]))?;
    }
    sources::section::plain_section(&state.section)?;
    // Validate direct Rust callers too; JSON serialization must not turn NaN
    // into a successful null-valued write packet.
    super::reject_null(&json!(state.path_raw))?;
    for (i, row) in state.path_raw.iter().enumerate() {
        validate_raw_point(row, 3)?;
        if let Some(handles) = &state.path.handles {
            for (side, name) in [(0, "handle_in"), (1, "handle_out")] {
                if row.contains_key(name) && handles[side].get(i).is_none() {
                    return Err(invalid(
                        "field-switch raw handles lack corresponding typed slots",
                    ));
                }
            }
        }
    }
    for map in std::iter::once(&state.raw_array_types.top)
        .chain(&state.raw_array_types.points)
        .chain(&state.raw_array_types.polygon)
    {
        for (key, code) in map {
            if matches!(
                key.as_str(),
                "half_extents" | "bbox_center" | "place" | "co" | "handle_in" | "handle_out"
            ) && !matches!(code.as_str(), "f" | "d")
            {
                return Err(invalid("unsupported numeric array storage"));
            }
        }
    }
    for p in &state.ngon {
        super::reject_null(&json!(p.raw))?;
        validate_raw_point(&p.raw, 2)?;
    }
    Ok(())
}
fn validate_raw_point(row: &Map<String, Value>, width: usize) -> Result<()> {
    if let Some(v) = row.get("co") {
        let p: Vec<f64> = read(v.clone())?;
        if p.len() != width {
            return Err(invalid("stored point coordinates have the wrong dimension"));
        }
        finite(p)?;
    }
    for key in ["radius", "rounding", "smooth", "twist"] {
        if let Some(v) = row.get(key) {
            finite([read::<f64>(v.clone())?])?;
        }
    }
    if let Some(v) = row.get("profile") {
        if !profile_valid(read(v.clone())?) {
            return Err(invalid("unknown stored profile"));
        }
    }
    if let Some(v) = row.get("kind") {
        let k: u8 = read(v.clone())?;
        if k > 3 {
            return Err(invalid("unknown stored point kind"));
        }
    }
    for key in ["handle_in", "handle_out"] {
        if let Some(v) = row.get(key) {
            finite(read::<Vec3>(v.clone())?)?;
        }
    }
    Ok(())
}

struct Transaction {
    state: FieldState,
    writes: Map<String, Value>,
    policy: SeedPolicy,
    storage: GeneratedStorage,
    path_dirty: bool,
    ngon_dirty: bool,
    remove: Vec<String>,
    replace: Vec<String>,
    infill_policy: Option<InfillSeedPolicy>,
}
impl Transaction {
    fn new(state: FieldState, policy: SeedPolicy, storage: GeneratedStorage) -> Result<Self> {
        validate(&state, policy)?;
        Ok(Self {
            state,
            writes: Map::new(),
            policy,
            storage,
            path_dirty: false,
            ngon_dirty: false,
            remove: vec![],
            replace: vec![],
            infill_policy: None,
        })
    }
    fn floor(&self) -> f64 {
        self.policy.dimensions.min_half
    }
    fn number(&mut self, key: &str, value: f64) -> Result<()> {
        finite([value])?;
        let value_read = stored(value, self.storage)?;
        match key {
            "tube_radius" => self.state.tube_radius = value_read,
            "curve_depth" => self.state.curve_depth = value_read,
            "major_radius" => self.state.major_radius = value_read,
            "minor_radius" => self.state.minor_radius = value_read,
            "ngon_depth" => self.state.ngon_depth = value_read,
            "rail_aspect" => self.state.section.aspect = value_read,
            _ => {}
        }
        self.writes.insert(key.into(), json!(value));
        Ok(())
    }
    fn vector(&mut self, key: &str, value: Vec3) -> Result<()> {
        finite(value)?;
        let value = if self
            .state
            .raw_array_types
            .top
            .get(key)
            .is_some_and(|v| v == "f")
        {
            value.map(|v| f64::from(v as f32))
        } else {
            value
        };
        finite(value)?;
        let v = value
            .map(|n| stored(n, self.storage))
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let v: Vec3 = v.try_into().expect("three coordinates");
        match key {
            "half_extents" => self.state.half_extents = v,
            "bbox_center" => self.state.bbox_center = v,
            "place" => self.state.place = v,
            _ => {}
        }
        self.writes.insert(key.into(), json!(value));
        Ok(())
    }
    fn path_point(&mut self, i: usize, p: Vec3) -> Result<()> {
        finite(p)?;
        let p = if self
            .state
            .raw_array_types
            .points
            .get(i)
            .and_then(|m| m.get("co"))
            .is_some_and(|v| v == "f")
        {
            p.map(|v| f64::from(v as f32))
        } else {
            p
        };
        finite(p)?;
        self.state.path_raw[i].insert("co".into(), json!(p));
        self.state.path.points[i] = p
            .map(|n| stored(n, self.storage))
            .into_iter()
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .expect("3D point");
        self.path_dirty = true;
        Ok(())
    }
    fn ngon_point(&mut self, i: usize, p: Vec2) -> Result<()> {
        finite(p)?;
        let p = if self
            .state
            .raw_array_types
            .polygon
            .get(i)
            .and_then(|m| m.get("co"))
            .is_some_and(|v| v == "f")
        {
            p.map(|v| f64::from(v as f32))
        } else {
            p
        };
        finite(p)?;
        self.state.ngon[i].raw.insert("co".into(), json!(p));
        self.state.ngon[i].co = [stored(p[0], self.storage)?, stored(p[1], self.storage)?];
        self.sync_ngon();
        Ok(())
    }
    fn sync_ngon(&mut self) {
        self.ngon_dirty = true;
    }
    fn finish(mut self) -> Result<Value> {
        if self.path_dirty {
            self.writes
                .insert("tube_points".into(), json!(self.state.path_raw));
        }
        if self.ngon_dirty {
            self.writes.insert(
                "ngon_verts".into(),
                json!(self.state.ngon.iter().map(|p| &p.raw).collect::<Vec<_>>()),
            );
        }
        let packet = json!({"writes":self.writes,"remove":self.remove,"replace":self.replace});
        super::reject_null(&packet)?;
        Ok(packet)
    }
    fn place(&self) -> Vec3 {
        match self.state.primitive_type.as_str() {
            "OUTLINE" | "NGON" => [0.0, 0.0, self.state.place[2]],
            "LATHE" if self.state.lathe_source != LatheSource::Points => self.state.place,
            "LATHE" => [self.state.place[0], self.state.place[1], 0.0],
            _ => [0.0; 3],
        }
    }
    fn path(&self) -> Result<Arc<BuiltPath>> {
        let family = match self.state.primitive_type.as_str() {
            "OUTLINE" => PathFamily::Outline,
            "LATHE" => PathFamily::Lathe,
            "RAIL" => PathFamily::Rail,
            _ => PathFamily::Tube,
        };
        sources::build_path(&sources::normalize_path(
            &self.state.path,
            family,
            self.state.legacy_hollow,
        )?)
    }
    fn section_radius(&self) -> f64 {
        if self.state.section.kind == SectionKind::Points {
            sources::section::points_section(&self.section().points)
                .map_or(self.state.tube_radius, |p| p.1)
        } else {
            self.state.tube_radius.max(self.floor())
        }
    }
    fn section(&self) -> SectionSpec {
        let mut section = self.state.section.clone();
        section.points = self.state.ngon.iter().map(|p| p.co).collect();
        section
    }
    fn mesh_vertices(&self, placed: bool) -> Result<Vec<Vec3>> {
        let query = match self.state.primitive_type.as_str() {
            "OUTLINE" => self.path()?.query(PathQuery::OutlineMesh {
                depth: self.state.curve_depth,
                per_segment: 6,
            })?,
            "TUBE" => {
                let path = self.path()?;
                let per_segment: usize = read(path.query(PathQuery::TurnSteps {
                    per_segment: 6,
                    budget: 512,
                })?)?;
                let radii = read(path.query(PathQuery::BuiltRadii {
                    radius: self.state.tube_radius,
                    per_segment,
                })?)?;
                path.query(PathQuery::TubeMesh {
                    radius: self.state.tube_radius,
                    sides: 12,
                    per_segment,
                    cap_rings: 2,
                    radii: Some(radii),
                })?
            }
            "RAIL" => {
                let values = sources::query(SourceQuery::ReadSection {
                    section: self.section(),
                    radius: self.state.tube_radius,
                    rounding: self.state.rounding,
                    profile: self.state.profile,
                    smooth: self.state.chamfer_smooth,
                })?;
                let section = SectionSpec {
                    kind: SectionKind::Raw,
                    line: read(values[0].clone())?,
                    sides: read(values[1].clone())?,
                    inner: read(values[2].clone())?,
                    mirror: read(values[3].clone())?,
                    joints: read(values[4].clone())?,
                    keep_height: self.state.section.keep_height,
                    ..Default::default()
                };
                self.path()?.query(PathQuery::RailMesh {
                    radius: self.section_radius(),
                    twists: self.state.twists,
                    section,
                    per_piece: 4,
                    rounding: values
                        .get(5)
                        .map(|v| read(v.clone()))
                        .transpose()?
                        .unwrap_or(0.0),
                    profile: values
                        .get(6)
                        .map(|v| read(v.clone()))
                        .transpose()?
                        .unwrap_or(0),
                    smooth: values
                        .get(7)
                        .map(|v| read(v.clone()))
                        .transpose()?
                        .unwrap_or(0.0),
                })?
            }
            "LATHE" if self.state.lathe_source != LatheSource::Points => {
                let profile = sources::lathe::section_profile(
                    self.state.lathe_source,
                    &self.section(),
                    self.section_radius(),
                    self.state.major_radius,
                    self.state.bevel,
                    self.state.bevel_profile,
                    self.state.bevel_chamfer_smooth,
                )?;
                let points = match profile {
                    Some(p) => sources::lathe::key_loop(self.state.lathe_source, &p.0, &p.1, &p.2)?,
                    None => vec![],
                };
                sources::query(SourceQuery::RevolveMesh {
                    points,
                    angle: self.state.revolve_angle,
                    around: 32,
                })?
            }
            "LATHE" => self.path()?.query(PathQuery::LatheMesh {
                angle: self.state.revolve_angle,
                around: 32,
                per_segment: 8,
            })?,
            _ => return Ok(vec![]),
        };
        let mesh: (Vec<Vec3>, Vec<Vec<usize>>) = read(query)?;
        let mut vertices = mesh.0;
        if placed {
            let p = self.place();
            for v in &mut vertices {
                for i in 0..3 {
                    v[i] += p[i];
                }
            }
        }
        finite(vertices.iter().flatten().copied())?;
        Ok(vertices)
    }

    fn frame_bounds(&self) -> Result<Option<Dimensions>> {
        let b = match self.state.primitive_type.as_str() {
            "TUBE" => self.path()?.tube_bounds(self.state.tube_radius)?,
            "OUTLINE" => self.path()?.outline_bounds(self.state.curve_depth)?,
            "RAIL" => self.path()?.rail_bounds(
                self.section_radius(),
                self.state.twists,
                self.state.section.keep_height,
            )?,
            "LATHE" if self.state.lathe_source == LatheSource::Points => {
                self.path()?.lathe_bounds()?
            }
            "LATHE" => {
                let p = sources::lathe::section_profile(
                    self.state.lathe_source,
                    &self.section(),
                    self.section_radius(),
                    self.state.major_radius,
                    self.state.bevel,
                    self.state.bevel_profile,
                    self.state.bevel_chamfer_smooth,
                )?;
                let Some(p) = p else { return Ok(None) };
                let r =
                    p.0.iter()
                        .map(|p| p[0])
                        .fold(f64::NEG_INFINITY, f64::max)
                        .max(self.floor());
                let lo = p.0.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
                let hi = p.0.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
                Some(SourceBounds {
                    center: [0.0, 0.0, 0.5 * (lo + hi)],
                    half_extents: [r, r, (0.5 * (hi - lo)).max(self.floor())],
                })
            }
            _ => None,
        };
        Ok(b.map(|b| dimensions(b.center, b.half_extents)))
    }
    fn polygon_box(&self, radius: f64, sharp: bool) -> Result<Option<(Vec2, Vec2)>> {
        let points = match self.state.primitive_type.as_str() {
            "SECTION" => {
                let poly = sources::section::section_polygon(
                    &self.section(),
                    radius,
                    self.state.bevel,
                    self.state.bevel_profile,
                    0.0,
                )?;
                if sharp {
                    poly.0
                } else {
                    read(sources::query(SourceQuery::PrismSideOutline {
                        vertices: poly.0,
                        radii: poly.1,
                        profiles: poly.2,
                        cap_rounding: 0.0,
                    })?)?
                }
            }
            "PRISM" if self.state.prism_sides >= 4 => {
                sources::ngon::regular_polygon(self.state.prism_sides as usize, radius)?
            }
            _ => return Ok(None),
        };
        if points.len() < 3 {
            return Ok(None);
        };
        let b = bounds(
            &points.iter().map(|p| [p[0], p[1], 0.0]).collect::<Vec<_>>(),
            0.0,
        )
        .expect("polygon");
        if b.half_extents[0].min(b.half_extents[1]) <= 1e-9 {
            return Ok(None);
        };
        Ok(Some((
            [b.center[0], b.center[1]],
            [b.half_extents[0], b.half_extents[1]],
        )))
    }
    fn box_of(&self) -> Result<Dimensions> {
        let s = &self.state;
        let kind = s.primitive_type.as_str();
        if is_path(kind) {
            if let Some(b) = bounds(&self.mesh_vertices(true)?, self.floor()) {
                return Ok(b);
            }
            if let Some(mut b) = self.frame_bounds()? {
                let place = self.place();
                for (c, p) in b.center.iter_mut().zip(place) {
                    *c += p;
                }
                return Ok(b);
            }
        }
        if kind == "NGON" && s.ngon.len() >= 3 {
            let points = s
                .ngon
                .iter()
                .map(|p| [p.co[0], p.co[1], 0.0])
                .collect::<Vec<_>>();
            let mut b = bounds(&points, 0.0).expect("nonempty polygon");
            b.center[2] = self.place()[2];
            b.half_extents[2] = s.ngon_depth;
            return Ok(b);
        }
        if let Some(b) = s.mesh_box {
            if kind == "MESH" {
                return Ok(b);
            }
        }
        if kind == "TORUS" {
            return Ok(dimensions(
                s.bbox_center,
                [
                    s.major_radius + s.minor_radius,
                    s.minor_radius,
                    s.major_radius + s.minor_radius,
                ],
            ));
        }
        let mut half = s.half_extents;
        let mut center = s.bbox_center;
        if let Some((c, h)) = self.polygon_box(half[0].min(half[1]), false)? {
            center[0] += c[0];
            center[1] += c[1];
            half[0] = h[0];
            half[1] = h[1];
        } else if kind == "SPHERE" && s.function_variant != "ELLIPSOID" {
            half = [half[0].min(half[1]).min(half[2]); 3];
        } else if matches!(kind, "CYLINDER" | "CONE" | "CAPSULE") {
            let r = half[0].min(half[1]);
            half = [
                r,
                r,
                if kind == "CAPSULE" {
                    half[2].max(r)
                } else {
                    half[2]
                },
            ];
        }
        Ok(dimensions(center, half))
    }
    fn stand_frame(&mut self, b: Dimensions) -> Result<Dimensions> {
        let place = match self.state.primitive_type.as_str() {
            "OUTLINE" => [0.0, 0.0, b.center[2] - b.half_extents[2]],
            "LATHE" => [b.center[0], b.center[1], 0.0],
            _ => return Ok(b),
        };
        self.vector("place", place)?;
        Ok(dimensions(
            std::array::from_fn(|i| b.center[i] - place[i]),
            b.half_extents,
        ))
    }
    fn refit_path(&mut self, b: Dimensions, from: Option<Dimensions>) -> Result<()> {
        let kind = self.state.primitive_type.clone();
        if kind == "OUTLINE" {
            self.number("curve_depth", 2.0 * b.half_extents[2].max(self.floor()))?;
        }
        let from = match from {
            Some(from) => Some(from),
            None => self.frame_bounds()?,
        };
        let Some(from) = from else { return Ok(()) };
        let maps = if kind == "LATHE" {
            read(seed(SeedRequest::LatheMap {
                source: from,
                destination: b,
                policy: self.policy,
            })?)?
        } else {
            box_map(
                from,
                b,
                if kind == "OUTLINE" {
                    [true, true, false]
                } else {
                    [true; 3]
                },
                self.policy,
            )?
        };
        if sweep(&kind) {
            let scale = maps
                .iter()
                .map(|m| m[0].abs())
                .fold(f64::INFINITY, f64::min);
            self.number(
                "tube_radius",
                (self.state.tube_radius * scale).max(self.floor()),
            )?;
        }
        for i in 0..self.state.path.points.len() {
            let p = self.state.path.points[i];
            self.path_point(i, std::array::from_fn(|k| p[k] * maps[k][0] + maps[k][1]))?;
            for (side, name) in [(0, "handle_in"), (1, "handle_out")] {
                if let Some(raw) = self.state.path_raw[i].get(name) {
                    let h: Vec3 = read(raw.clone())?;
                    let value: Vec3 = std::array::from_fn(|k| h[k] * maps[k][0]);
                    let value = if self
                        .state
                        .raw_array_types
                        .points
                        .get(i)
                        .and_then(|m| m.get(name))
                        .is_some_and(|v| v == "f")
                    {
                        value.map(|v| f64::from(v as f32))
                    } else {
                        value
                    };
                    finite(value)?;
                    self.state.path_raw[i].insert(name.into(), json!(value));
                    if let Some(h) = self.state.path.handles.as_mut() {
                        h[side][i] = value
                            .map(|v| stored(v, self.storage))
                            .into_iter()
                            .collect::<Result<Vec<_>>>()?
                            .try_into()
                            .expect("3D handle");
                    }
                }
            }
        }
        self.path_dirty = true;
        Ok(())
    }
    fn fit_drawn(&mut self, b: Dimensions) -> Result<()> {
        let kind = self.state.primitive_type.clone();
        let axes = if kind == "OUTLINE" {
            &[0, 1][..]
        } else {
            &[0, 1, 2][..]
        };
        let goal = if kind == "LATHE" {
            let r = b.half_extents[0].min(b.half_extents[1]).max(self.floor());
            dimensions([0.0, 0.0, b.center[2]], [r, r, b.half_extents[2]])
        } else {
            b
        };
        let mut last = None;
        for _ in 0..4 {
            let v = self.mesh_vertices(false)?;
            let Some(mut drawn) = bounds(&v, self.floor()) else {
                return Ok(());
            };
            if kind == "LATHE" {
                let r = v.iter().map(|p| p[0].hypot(p[1])).fold(0.0, f64::max);
                drawn.center[0] = 0.0;
                drawn.center[1] = 0.0;
                drawn.half_extents[0] = r;
                drawn.half_extents[1] = r;
            }
            if close(drawn, goal, axes) || last.is_some_and(|old| close(drawn, old, &[0, 1, 2])) {
                return Ok(());
            }
            last = Some(drawn);
            self.refit_path(b, Some(drawn))?;
        }
        Ok(())
    }
    fn fill_polygon(&mut self, source: &str, b: Dimensions) -> Result<()> {
        let sharp = source == "NGON";
        let mut radius = if source == "RAIL" {
            self.state.tube_radius.max(self.floor())
        } else {
            1.0
        };
        if source != "RAIL" {
            for _ in 0..4 {
                let Some((_, h)) = self.polygon_box(radius, sharp)? else {
                    return Err(invalid("polygon has no fitting support"));
                };
                let scale =
                    (b.half_extents[0] / h[0].max(1e-12)).min(b.half_extents[1] / h[1].max(1e-12));
                radius = (radius * scale).max(self.floor());
                if (scale - 1.0).abs() <= 1e-9 {
                    break;
                }
            }
        }
        let (c, _) = self
            .polygon_box(radius, sharp)?
            .ok_or_else(|| invalid("polygon has no fitting support"))?;
        self.vector(
            "half_extents",
            [radius, radius, b.half_extents[2].max(self.floor())],
        )?;
        self.vector(
            "bbox_center",
            [b.center[0] - c[0], b.center[1] - c[1], b.center[2]],
        )
    }
    fn fill_section_lathe(&mut self, b: Dimensions) -> Result<()> {
        let reach = b.half_extents[0].min(b.half_extents[1]).max(self.floor());
        let hz = b.half_extents[2].max(self.floor());
        let ring = self.state.lathe_source == LatheSource::Ring;
        let (radius, aspect, x1, zc) = if self.state.section.kind == SectionKind::Rectangle {
            let a = if ring { 0.25 * reach } else { reach };
            let aspect = (hz / a).clamp(0.01, 100.0);
            let radius = a.hypot(a * aspect);
            (radius, Some(aspect), a / radius, 0.0)
        } else {
            let Some([x0, x1, z0, z1]) =
                sources::lathe::section_extent(self.state.lathe_source, &self.section())?
            else {
                return Ok(());
            };
            let zr = (0.5 * (z1 - z0)).max(1e-9);
            let radius = if ring {
                (hz / zr).min(0.5 * reach / (x1 - x0).max(1e-9))
            } else {
                (reach / x1.max(1e-9)).min(hz / zr)
            };
            (radius, None, x1, 0.5 * (z0 + z1))
        };
        let radius = radius.max(self.floor());
        self.number("tube_radius", radius)?;
        if let Some(aspect) = aspect {
            self.number("rail_aspect", aspect)?;
        }
        if ring {
            self.number("major_radius", (reach - radius * x1).max(self.floor()))?;
        }
        self.vector(
            "place",
            [b.center[0], b.center[1], b.center[2] - radius * zc],
        )
    }
    fn seed_ngon(&mut self, points: Vec<Vec2>) -> Result<()> {
        self.replace.push("ngon_verts".into());
        self.state.raw_array_types.polygon.clear();
        self.state.ngon = points
            .into_iter()
            .map(|p| {
                Ok(NgonPoint {
                    co: [stored(p[0], self.storage)?, stored(p[1], self.storage)?],
                    rounding: 0.0,
                    profile: 0,
                    smooth: 0.0,
                    raw: read(json!({"co":p,"rounding":0.0}))?,
                })
            })
            .collect::<Result<_>>()?;
        self.sync_ngon();
        Ok(())
    }
    fn fill_ngon(&mut self, source: &str, profile: &str, b: Dimensions) -> Result<()> {
        if source == "SECTION" {
            let seed = seeding::ngon_from_section(
                &self.section(),
                self.state.half_extents,
                self.state.bbox_center,
                self.state.bevel,
                self.state.bevel_profile,
                self.state.bevel_chamfer_smooth,
                self.floor(),
            )?;
            self.vector("place", seed.place)?;
            let Some(depth) = seed.depth else {
                return Ok(());
            };
            self.seed_ngon(seed.points)?;
            for (i, point) in self.state.ngon.iter_mut().enumerate() {
                point.rounding = stored(seed.radii[i], self.storage)?;
                point.profile = seed.profiles[i];
                point.smooth = stored(seed.smooths[i], self.storage)?;
                point.raw.insert("rounding".into(), json!(seed.radii[i]));
                point.raw.insert("profile".into(), json!(seed.profiles[i]));
                point.raw.insert("smooth".into(), json!(seed.smooths[i]));
            }
            self.number("ngon_depth", depth)?;
            self.vector("bbox_center", self.state.place)?;
            self.writes.insert("ngon_active_vertex".into(), json!(0));
            return Ok(());
        }
        if self.state.ngon.len() >= 3 {
            let points = self
                .state
                .ngon
                .iter()
                .map(|p| [p.co[0], p.co[1], 0.0])
                .collect::<Vec<_>>();
            let mut own = bounds(&points, 0.0).expect("nonempty");
            own.half_extents[2] = 1.0;
            let maps = box_map(own, b, [true, true, false], self.policy)?;
            for (i, p) in points.iter().enumerate() {
                self.ngon_point(
                    i,
                    [
                        p[0] * maps[0][0] + maps[0][1],
                        p[1] * maps[1][0] + maps[1][1],
                    ],
                )?;
            }
        } else {
            let request = if profile == "CIRCLE" {
                SeedRequest::RegularPoints {
                    center: b.center,
                    half: b.half_extents,
                    sides: 8,
                    edge_centered: false,
                    policy: self.policy,
                }
            } else {
                SeedRequest::RectPoints {
                    center: b.center,
                    half: b.half_extents,
                    policy: self.policy,
                }
            };
            self.seed_ngon(read(seed(request)?)?)?;
            let side = if split_edge(source) {
                Some((
                    self.state.bevel,
                    self.state.bevel_profile,
                    self.state.bevel_chamfer_smooth,
                ))
            } else if source == "BOX" {
                Some((
                    self.state.rounding,
                    self.state.profile,
                    self.state.chamfer_smooth,
                ))
            } else {
                None
            };
            if let Some((r, p, s)) = side {
                if r > 0.0 {
                    for point in &mut self.state.ngon {
                        point.rounding = stored(r, self.storage)?;
                        point.profile = p;
                        point.smooth = stored(s, self.storage)?;
                        point.raw.insert("rounding".into(), json!(r));
                        point.raw.insert("profile".into(), json!(p));
                        point.raw.insert("smooth".into(), json!(s));
                    }
                }
            }
        }
        let depth = b.half_extents[2].max(self.floor());
        self.number("ngon_depth", depth)?;
        self.vector(
            "half_extents",
            [b.half_extents[0], b.half_extents[1], depth],
        )?;
        self.vector("place", [0.0, 0.0, b.center[2]])?;
        self.vector("bbox_center", self.state.place)
    }
    fn source_section_points(
        &self,
        source: &str,
        source_section: SectionKind,
    ) -> Result<Option<Vec<Vec2>>> {
        let radius = if source == "SECTION" {
            self.state.half_extents[0]
                .min(self.state.half_extents[1])
                .max(self.floor())
        } else if (source == "RAIL" && source_section != SectionKind::Points)
            || (source == "LATHE" && self.state.lathe_source != LatheSource::Points)
        {
            self.section_radius()
        } else {
            return Ok(None);
        };
        let mut section = self.section();
        section.kind = source_section;
        let points = sources::section::section_polygon(&section, radius, 0.0, 0, 0.0)?.0;
        Ok(if points.len() >= 3 {
            Some(points)
        } else {
            None
        })
    }
    fn ready_section(
        &mut self,
        source: &str,
        source_section: SectionKind,
        profile: &str,
        b: Dimensions,
    ) -> Result<()> {
        let kept = sweep(source);
        if self.state.section.kind == SectionKind::Rectangle && !kept {
            self.number(
                "rail_aspect",
                (b.half_extents[1].max(self.floor()) / b.half_extents[0].max(self.floor()))
                    .clamp(0.01, 100.0),
            )?;
        }
        if self.state.section.kind != SectionKind::Points {
            return Ok(());
        }
        let half = if kept {
            let reach = if source == "RAIL" && source_section == SectionKind::Points {
                sources::section::points_section(&self.section().points)
                    .map_or(self.state.tube_radius.max(self.floor()), |p| p.1)
            } else {
                self.state.tube_radius.max(self.floor())
            };
            [reach, reach, 1.0]
        } else {
            [b.half_extents[0], b.half_extents[1], 1.0]
        };
        let face = dimensions([0.0; 3], half);
        let points = if let Some(points) = self.source_section_points(source, source_section)? {
            points
        } else if self.state.ngon.len() >= 3 {
            self.state.ngon.iter().map(|p| p.co).collect()
        } else {
            read(seed(if profile == "CIRCLE" {
                SeedRequest::RegularPoints {
                    center: face.center,
                    half: face.half_extents,
                    sides: 8,
                    edge_centered: false,
                    policy: self.policy,
                }
            } else {
                SeedRequest::RectPoints {
                    center: face.center,
                    half: face.half_extents,
                    policy: self.policy,
                }
            })?)?
        };
        let v = points.iter().map(|p| [p[0], p[1], 0.0]).collect::<Vec<_>>();
        let mut own = bounds(&v, 0.0).ok_or_else(|| invalid("section points are empty"))?;
        own.half_extents[2] = 1.0;
        let maps = box_map(own, face, [true, true, false], self.policy)?;
        let points = points
            .iter()
            .map(|p| {
                [
                    p[0] * maps[0][0] + maps[0][1],
                    p[1] * maps[1][0] + maps[1][1],
                ]
            })
            .collect::<Vec<_>>();
        if self.state.ngon.len() == points.len() {
            for (i, p) in points.into_iter().enumerate() {
                self.ngon_point(i, p)?;
            }
        } else {
            self.seed_ngon(points)?;
        }
        Ok(())
    }
    fn scale_section(&mut self, scale: f64) -> Result<()> {
        if self.state.section.kind == SectionKind::Points {
            for i in 0..self.state.ngon.len() {
                let p = self.state.ngon[i].co;
                self.ngon_point(i, [p[0] * scale, p[1] * scale])?;
            }
        } else {
            self.number(
                "tube_radius",
                (self.state.tube_radius * scale).max(self.floor()),
            )?;
        }
        Ok(())
    }
    fn fit_rail_section(&mut self, b: Dimensions) -> Result<()> {
        let first = self.box_of()?;
        self.scale_section(1.5)?;
        let second = self.box_of()?;
        self.scale_section(1.0 / 1.5)?;
        let sizes = (0..3)
            .filter_map(|i| {
                let rate = (second.half_extents[i] - first.half_extents[i]) / 0.5;
                if rate <= 1e-9 {
                    None
                } else {
                    Some((b.half_extents[i] - (first.half_extents[i] - rate)) / rate)
                }
            })
            .collect::<Vec<_>>();
        if sizes.is_empty() {
            return Ok(());
        }
        let scale = sizes.into_iter().fold(f64::INFINITY, f64::min).max(1e-3);
        if (scale - 1.0).abs() > 1e-9 {
            self.scale_section(scale)?;
        }
        let drawn = self.box_of()?;
        let shift: Vec3 = std::array::from_fn(|i| b.center[i] - drawn.center[i]);
        if shift.iter().any(|v| v.abs() > 1e-9) {
            for i in 0..self.state.path.points.len() {
                let p = self.state.path.points[i];
                self.path_point(i, std::array::from_fn(|k| p[k] + shift[k]))?;
            }
        }
        Ok(())
    }
    fn replace_path(
        &mut self,
        raw: Vec<Map<String, Value>>,
        cyclic: bool,
        write_cyclic: bool,
    ) -> Result<()> {
        if raw.len() > 4096 {
            return Err(invalid("restored path exceeds capacity"));
        }
        for row in &raw {
            validate_raw_point(row, 3)?;
        }
        let flags = (
            self.state.path.profiles_enabled,
            self.state.path.smooths_enabled,
        );
        let mut path = PathSpec {
            cyclic,
            profiles_enabled: flags.0,
            smooths_enabled: flags.1,
            ..Default::default()
        };
        let handles = raw
            .iter()
            .any(|r| r.contains_key("handle_in") || r.contains_key("handle_out"));
        let mut incoming = vec![];
        let mut outgoing = vec![];
        for row in &raw {
            let co: Vec3 = read(
                row.get("co")
                    .cloned()
                    .ok_or_else(|| invalid("restored point lacks coordinates"))?,
            )?;
            path.points.push(
                co.map(|n| stored(n, self.storage))
                    .into_iter()
                    .collect::<Result<Vec<_>>>()?
                    .try_into()
                    .expect("3D point"),
            );
            let number = |key: &str, default: f64| -> Result<f64> {
                stored(
                    match row.get(key) {
                        Some(v) => read(v.clone())?,
                        None => default,
                    },
                    self.storage,
                )
            };
            path.radii.push(number("radius", 1.0)?);
            path.roundings.push(number("rounding", 0.0)?);
            path.kinds
                .push(read(row.get("kind").cloned().unwrap_or(json!(0)))?);
            path.profiles
                .push(read(row.get("profile").cloned().unwrap_or(json!(0)))?);
            path.smooths.push(number("smooth", 0.0)?);
            if handles {
                for (name, out) in [("handle_in", &mut incoming), ("handle_out", &mut outgoing)] {
                    let p: Vec3 = read(row.get(name).cloned().unwrap_or(json!([0, 0, 0])))?;
                    out.push(
                        p.map(|n| stored(n, self.storage))
                            .into_iter()
                            .collect::<Result<Vec<_>>>()?
                            .try_into()
                            .expect("3D handle"),
                    );
                }
            }
        }
        if handles {
            path.handles = Some([incoming, outgoing]);
        }
        sources::validate_path(&path)?;
        self.state.path = path;
        self.state.path_raw = raw;
        self.state.raw_array_types.points.clear();
        self.replace.push("tube_points".into());
        self.state.twists = if self.state.path_raw.len() >= 2 {
            let last = self.state.path_raw.len() - 1;
            [0, last]
                .map(|i| {
                    stored(
                        read(
                            self.state.path_raw[i]
                                .get("twist")
                                .cloned()
                                .unwrap_or(json!(0.0)),
                        )?,
                        self.storage,
                    )
                })
                .into_iter()
                .collect::<Result<Vec<_>>>()?
                .try_into()
                .expect("two end twists")
        } else {
            [0.0; 2]
        };
        self.path_dirty = true;
        if write_cyclic {
            self.writes.insert("tube_cyclic".into(), json!(cyclic));
        }
        Ok(())
    }
    fn seed_path(&mut self, source: &str, b: Dimensions) -> Result<bool> {
        let kind = self.state.primitive_type.clone();
        let (points, cyclic, exact) = if kind == "OUTLINE" {
            let p: Vec<Vec2> = read(seed(SeedRequest::EllipsePoints {
                center: b.center,
                half: b.half_extents,
                policy: self.policy,
            })?)?;
            (
                p.into_iter()
                    .map(|p| json!({"co":[p[0],p[1],0.0],"radius":1.0,"kind":0,"rounding":0.0}))
                    .collect::<Vec<_>>(),
                true,
                false,
            )
        } else if kind == "LATHE" {
            // The existing editor's stock post, as a reusable native seed.
            let rows = [
                ([0.0, 0.0, -1.0], 1, 0.0),
                ([0.7, 0.0, -1.0], 1, 0.2),
                ([0.3, 0.0, -0.25], 0, 0.0),
                ([0.6, 0.0, 0.5], 0, 0.0),
                ([0.3, 0.0, 0.94], 0, 0.0),
                ([0.0, 0.0, 1.0], 1, 0.0),
            ];
            (
                rows.into_iter()
                    .map(|(co, kind, r)| json!({"co":co,"radius":1.0,"kind":kind,"rounding":r}))
                    .collect(),
                false,
                false,
            )
        } else if kind == "RAIL" && source == "SECTION" {
            let [cx, cy, _] = self.state.bbox_center;
            let hz = b.half_extents[2].max(self.floor());
            let points = [[cx, cy, b.center[2] - hz], [cx, cy, b.center[2] + hz]];
            self.number(
                "tube_radius",
                self.state.half_extents[0]
                    .min(self.state.half_extents[1])
                    .max(self.floor()),
            )?;
            (
                points
                    .into_iter()
                    .map(|co| json!({"co":co,"radius":1.0,"kind":0,"rounding":0.0}))
                    .collect(),
                self.state.path.cyclic,
                true,
            )
        } else {
            let value = seed(SeedRequest::StraightPath {
                center: b.center,
                half: b.half_extents,
                round_ends: kind == "TUBE",
                policy: self.policy,
            })?;
            let start: Vec3 = read(value["start"].clone())?;
            let end: Vec3 = read(value["end"].clone())?;
            self.number("tube_radius", read(value["radius"].clone())?)?;
            (
                [start, end]
                    .into_iter()
                    .map(|co| json!({"co":co,"radius":1.0,"kind":0,"rounding":0.0}))
                    .collect(),
                self.state.path.cyclic,
                true,
            )
        };
        self.replace_path(
            points.into_iter().map(read).collect::<Result<_>>()?,
            cyclic,
            matches!(kind.as_str(), "OUTLINE" | "LATHE"),
        )?;
        self.state.path.profiles_enabled = false;
        self.state.path.smooths_enabled = false;
        self.remove
            .extend(["tube_profiles".into(), "tube_smooths".into()]);
        if kind == "OUTLINE" || kind == "LATHE" {
            self.refit_path(b, None)?;
        } else if kind == "RAIL" && source != "SECTION" {
            self.fit_rail_face(b)?;
        }
        self.writes.insert("tube_active_point".into(), json!(0));
        Ok(exact)
    }
    fn fit_rail_face(&mut self, b: Dimensions) -> Result<()> {
        let Some(drawn) = bounds(&self.mesh_vertices(true)?, self.floor()) else {
            return Ok(());
        };
        if drawn.half_extents[0].min(drawn.half_extents[1]) <= 1e-9 {
            return Ok(());
        }
        let scale = (b.half_extents[0] / drawn.half_extents[0])
            .min(b.half_extents[1] / drawn.half_extents[1]);
        for i in 0..self.state.path.points.len() {
            let [x, y, z] = self.state.path.points[i];
            self.path_point(
                i,
                [
                    b.center[0] - scale * (drawn.center[0] - x),
                    b.center[1] - scale * (drawn.center[1] - y),
                    z,
                ],
            )?;
        }
        self.number(
            "tube_radius",
            (self.state.tube_radius * scale).max(self.floor()),
        )
    }
    fn fill_path(
        &mut self,
        source: &str,
        b: Dimensions,
        reuse: bool,
        restored: Option<RestoredPath>,
    ) -> Result<()> {
        let b = self.stand_frame(b)?;
        let seeded = if let Some(restored) = restored {
            self.replace_path(restored.points, restored.cyclic, true)?;
            if sweep(&self.state.primitive_type) {
                if let Some(r) = restored.radius {
                    self.number("tube_radius", r)?;
                }
            }
            self.writes.insert("tube_active_point".into(), json!(0));
            self.refit_path(b, None)?;
            false
        } else if reuse {
            self.refit_path(b, None)?;
            false
        } else {
            self.seed_path(source, b)?
        };
        if !seeded {
            self.fit_drawn(b)?;
        }
        Ok(())
    }
    fn fill(
        &mut self,
        source: &str,
        source_section: SectionKind,
        profile: &str,
        b: Dimensions,
        reuse: bool,
        restored: Option<RestoredPath>,
    ) -> Result<()> {
        finite(b.center.into_iter().chain(b.half_extents))?;
        let target = self.state.primitive_type.clone();
        if target == "TEXT" {
            return self.number(
                "curve_depth",
                (2.0 * b.half_extents[2]).max(2.0 * self.floor()),
            );
        }
        if target == "MESH" {
            return Ok(());
        } // External asset extraction is a client step.
        if target == "LATHE" {
            let turned = self.state.lathe_source;
            if turned == LatheSource::Points {
                return self.fill_path(source, b, reuse, restored);
            }
            if source != "LATHE" {
                self.state.lathe_source = LatheSource::Points;
                self.fill_path(source, b, reuse, restored)?;
                self.state.lathe_source = turned;
                self.writes.insert("lathe_source".into(), json!(turned));
            }
            return self.fill_section_lathe(b);
        }
        if target == "RAIL" {
            self.ready_section(source, source_section, profile, b)?;
            return if sweep(source) {
                self.fit_rail_section(b)
            } else {
                self.fill_path(source, b, reuse, restored)
            };
        }
        if target == "NGON" {
            return self.fill_ngon(source, profile, b);
        }
        if target == "OUTLINE" || target == "TUBE" {
            return self.fill_path(source, b, reuse, restored);
        }
        if target == "TORUS" {
            let radii: Vec2 = read(seed(SeedRequest::TorusRadii {
                half: b.half_extents,
                policy: self.policy,
            })?)?;
            self.number("major_radius", radii[0])?;
            self.number("minor_radius", radii[1])?;
            self.vector(
                "half_extents",
                [radii[0] + radii[1], radii[1], radii[0] + radii[1]],
            )?;
            return self.vector("bbox_center", b.center);
        }
        if !matches!(
            target.as_str(),
            "BOX"
                | "OBLONG"
                | "TRAPEZOID"
                | "CYLINDER"
                | "CONE"
                | "CAPSULE"
                | "SPHERE"
                | "PRISM"
                | "SECTION"
                | "INFILL"
                | "GYROID"
                | "DIAMOND"
                | "SCHWARZ_P"
        ) {
            return Err(invalid("unsupported field-switch target"));
        }
        if self.polygon_box(1.0, false)?.is_some() {
            return self.fill_polygon(source, b);
        }
        self.vector("half_extents", b.half_extents)?;
        self.vector("bbox_center", b.center)?;
        if matches!(
            target.as_str(),
            "INFILL" | "GYROID" | "DIAMOND" | "SCHWARZ_P"
        ) && self.state.infill_cell_size.is_none()
        {
            let policy = self.infill_policy.ok_or_else(|| {
                invalid("periodic default fitting requires an explicit infill policy")
            })?;
            let defaults =
                seeding::infill_defaults(b.half_extents, self.state.infill_wall.is_none(), policy)?;
            self.writes
                .insert("infill_cell_size".into(), json!(defaults.cell_size));
            if let Some(wall) = defaults.wall {
                self.number("infill_wall", wall)?;
            }
        }
        if target == "PRISM" && self.state.prism_sides == 3 {
            self.number(
                "prism_angle",
                read(seed(SeedRequest::TriangleAngle {
                    half: b.half_extents,
                    policy: self.policy,
                })?)?,
            )?;
        }
        Ok(())
    }
}
fn close(a: Dimensions, b: Dimensions, axes: &[usize]) -> bool {
    axes.iter().all(|&i| {
        (a.center[i] - b.center[i]).abs() <= 1e-6 * b.half_extents[i].abs().max(1.0)
            && (a.half_extents[i] - b.half_extents[i]).abs()
                <= 1e-6 * b.half_extents[i].abs().max(1.0)
    })
}

pub fn apply(request: FieldSwitch) -> Result<Value> {
    match request {
        FieldSwitch::Taper { state } => {
            validate(&state, SeedPolicy::default())?;
            let kind = state.primitive_type.as_str();
            let taper = if matches!(kind, "PRISM" | "NGON" | "OUTLINE" | "TEXT" | "SECTION") {
                state.taper.clamp(0.0, 1.0)
            } else if matches!(kind, "CONE" | "TRAPEZOID") {
                (1.0 - state.cone_cap).clamp(0.0, 1.0)
            } else {
                0.0
            };
            Ok(json!(taper))
        }
        FieldSwitch::EdgesEqual { state } => {
            validate(&state, SeedPolicy::default())?;
            Ok(json!(
                (state.bevel - state.rounding).abs() <= 1e-9
                    && state.bevel_profile == state.profile
                    && (state.bevel_chamfer_smooth - state.chamfer_smooth).abs() <= 1e-9
            ))
        }
        FieldSwitch::TaperTarget {
            primitive_type,
            value,
            edges_equal,
        } => {
            if !known_kind(&primitive_type) {
                return Err(invalid("unknown taper target type"));
            }
            finite([value])?;
            let straight = value <= 1e-6;
            let mut out = Map::new();
            let kind = match primitive_type.as_str() {
                "BOX" | "OBLONG" if !straight => "TRAPEZOID",
                "TRAPEZOID" if straight => {
                    if edges_equal {
                        "BOX"
                    } else {
                        "OBLONG"
                    }
                }
                "CYLINDER" if !straight => "CONE",
                "CONE" if straight => "CYLINDER",
                _ => primitive_type.as_str(),
            };
            if !straight
                && matches!(
                    primitive_type.as_str(),
                    "BOX" | "OBLONG" | "TRAPEZOID" | "CYLINDER" | "CONE"
                )
            {
                out.insert("cone_cap".into(), json!(1.0 - value));
            }
            out.insert("primitive_type".into(), json!(kind));
            Ok(Value::Object(out))
        }
        FieldSwitch::Box { state, policy } => Ok(json!(Transaction::new(
            *state,
            policy,
            GeneratedStorage::F64
        )?
        .box_of()?)),
        FieldSwitch::TurnBox {
            state,
            drawn,
            policy,
        } => {
            let transaction = Transaction::new(*state, policy, GeneratedStorage::F64)?;
            let mut value = drawn;
            if transaction.state.revolve_angle < 62_831.0 / 10_000.0 {
                if let Some(mut b) = transaction.frame_bounds()? {
                    let p = transaction.place();
                    for i in 0..3 {
                        b.center[i] += p[i];
                    }
                    value = b;
                }
            }
            Ok(json!(value))
        }
        FieldSwitch::Fill {
            state,
            source,
            source_section,
            destination,
            reuse_path,
            restored,
            policy,
            infill_policy,
            storage,
        } => {
            if !known_kind(&source) {
                return Err(invalid("unknown field-switch source"));
            }
            if let Some(p) = infill_policy {
                finite([p.minimum_cell, p.cell_fraction, p.wall_fraction])?;
                if p.minimum_cell < 0.0 || p.cell_fraction < 0.0 || p.wall_fraction < 0.0 {
                    return Err(invalid("infill seed policy must be nonnegative"));
                }
            }
            let mut transaction = Transaction::new(*state, policy, storage)?;
            transaction.infill_policy = infill_policy;
            let profile = if matches!(
                source.as_str(),
                "CYLINDER" | "CONE" | "CAPSULE" | "TORUS" | "TUBE"
            ) {
                "CIRCLE"
            } else {
                "OTHER"
            };
            transaction.fill(
                &source,
                source_section,
                profile,
                destination,
                reuse_path,
                restored,
            )?;
            transaction.finish()
        }
        FieldSwitch::Carry {
            state,
            source,
            target,
            source_bevel,
            target_bevel,
            source_polygon,
            target_polygon,
            taper,
        } => {
            validate(&state, SeedPolicy::default())?;
            if !known_kind(&source) || !known_kind(&target) {
                return Err(invalid("unknown field-switch source or target"));
            }
            let mut out = Map::new();
            if !source_bevel && target_bevel && source != "LATHE" {
                out.insert("bevel_profile".into(), json!(state.profile));
                out.insert("bevel_chamfer_smooth".into(), json!(state.chamfer_smooth));
                out.insert("bevel".into(), json!(state.rounding));
            }
            if source_bevel && target == "RAIL" {
                out.insert("profile".into(), json!(state.bevel_profile));
                out.insert("chamfer_smooth".into(), json!(state.bevel_chamfer_smooth));
                out.insert("rounding".into(), json!(state.bevel));
            }
            if source == "NGON" && target_bevel {
                let r = state.ngon.iter().map(|p| p.rounding).fold(0.0, f64::max);
                if r > 0.0 {
                    out.insert("bevel".into(), json!(r));
                }
            }
            if target == "PRISM" && source != "PRISM" && source_polygon {
                out.insert(
                    "prism_sides".into(),
                    json!(state.section.sides.clamp(3, 64)),
                );
            }
            if source == "PRISM" && target_polygon {
                out.insert("rail_sides".into(), json!(state.prism_sides));
            }
            if let Some(t) = taper {
                finite([t])?;
                if matches!(target.as_str(), "TRAPEZOID" | "CONE") {
                    out.insert("cone_cap".into(), json!(1.0 - t));
                } else if matches!(
                    target.as_str(),
                    "PRISM" | "NGON" | "OUTLINE" | "TEXT" | "SECTION"
                ) {
                    out.insert("taper".into(), json!(t));
                }
            }
            let result = json!({"writes":out,"remove":[]});
            super::reject_null(&result)?;
            Ok(result)
        }
    }
}
