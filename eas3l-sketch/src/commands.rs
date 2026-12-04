//! Native atomic commands and revision/owner-checked preview transactions.
use crate::compiler::compile_profile;
use crate::document::{
    curve_reach, domain_holding, operation_order, source_geometry, validate_model,
    validate_workspace,
};
use crate::faces::{face_contains, profile_faces};
use crate::interaction::{distance, finite, numeric, DrawingIntent, DrawingKind, POLYGON_SIDES};
use crate::solver::{self, SolveReport, SolverOptions};
use crate::{Result, SketchError};
use eas3l_model::sketch::*;
use eas3l_sdf::field2::Arc2;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::f64::consts::TAU;
use std::hash::{Hash, Hasher};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, LazyLock, Mutex,
};

#[derive(Clone, Debug)]
pub struct CommandError {
    pub error: SketchError,
    pub report: Option<Box<SolveReport>>,
}
impl From<SketchError> for CommandError {
    fn from(error: SketchError) -> Self {
        Self {
            error,
            report: None,
        }
    }
}
impl From<eas3l_sdf::field2::Error2> for CommandError {
    fn from(e: eas3l_sdf::field2::Error2) -> Self {
        SketchError::new(e.code, e.message).into()
    }
}
impl std::fmt::Display for CommandError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.error.fmt(f)
    }
}
impl std::error::Error for CommandError {}
pub type CommandResult<T> = std::result::Result<T, CommandError>;
pub(crate) fn reject(code: &str, message: &str) -> CommandError {
    SketchError::new(code, message).into()
}
#[derive(Clone, Debug)]
pub struct CommandOutcome {
    pub model: Model,
    pub created: BTreeMap<String, String>,
    pub report: Option<SolveReport>,
}
fn solve(
    document: &Document,
    constraints: &[Constraint],
    targets: Option<&BTreeMap<String, [f64; 2]>>,
    exact: bool,
) -> CommandResult<(Document, SolveReport)> {
    let result = solver::solve_constraints(
        document,
        constraints,
        targets,
        SolverOptions::default(),
        exact,
    );
    if !result.success() {
        let error = result.report.capacity_error().unwrap_or_else(|| {
            let code = serde_json::to_value(result.report.status)
                .expect("status enum")
                .as_str()
                .expect("string")
                .to_string();
            SketchError::new(code, "the edit cannot satisfy the sketch constraints")
        });
        return Err(CommandError {
            error,
            report: Some(Box::new(result.report)),
        });
    }
    Ok((result.document, result.report))
}
pub(crate) fn finish(
    original: &Model,
    mut candidate: Model,
    solve_geometry: bool,
    created: BTreeMap<String, String>,
    mut report: Option<SolveReport>,
) -> CommandResult<CommandOutcome> {
    if solve_geometry
        && (!candidate.constraints.is_empty()
            || candidate
                .document
                .entities
                .iter()
                .any(|e| matches!(e, Entity::Arc { .. })))
    {
        let (doc, r) = solve(&candidate.document, &candidate.constraints, None, false)?;
        candidate.document = doc;
        report = Some(r);
    }
    candidate.document.revision = original.revision();
    validate_model(&candidate)?;
    if candidate != *original {
        candidate.document.revision = original
            .revision()
            .checked_add(1)
            .ok_or_else(|| reject("REVISION_EXHAUSTED", "sketch revision exceeded its range"))?;
    }
    Ok(CommandOutcome {
        model: candidate,
        created,
        report,
    })
}
pub fn create_sketch(
    id: &str,
    name: &str,
    plane: Option<Plane>,
    domain: Option<Domain>,
) -> Result<Model> {
    let mut model = Model::new(id);
    model.name = name.into();
    if let Some(p) = plane {
        model.document.plane = p;
    }
    if let Some(d) = domain {
        model.document.domain = d;
    }
    validate_model(&model)?;
    Ok(model)
}
/// Grow the domain around the sources, never shrinking it. The domain clips material, so a
/// source past it draws no fill and cuts nothing. A tool that never asks for a domain sends
/// this after each edit; a caller that chose its domain to clip with does not.
pub fn fit_domain(model: &Model) -> CommandResult<CommandOutcome> {
    let document = &model.document;
    let (mut low, mut high) = (document.domain.minimum, document.domain.maximum);
    let mut include = |at: [f64; 2], reach: f64| {
        for axis in 0..2 {
            low[axis] = low[axis].min(at[axis] - reach);
            high[axis] = high[axis].max(at[axis] + reach);
        }
    };
    for point in &document.points {
        include(point.position, 0.0);
    }
    for entity in &document.entities {
        curve_reach(&source_geometry(document, entity.id())?, &mut include);
    }
    let mut next = model.clone();
    next.document.domain = domain_holding(&document.domain, low, high);
    finish(model, next, false, BTreeMap::new(), None)
}
fn fresh(
    base: &str,
    suffix: &str,
    used: &mut BTreeSet<String>,
    created: &mut BTreeMap<String, String>,
) -> CommandResult<String> {
    let id = format!("{base}:{suffix}");
    if !used.insert(id.clone()) {
        return Err(reject("DUPLICATE_ID", "drawing IDs already exist"));
    }
    created.insert(suffix.into(), id.clone());
    Ok(id)
}
fn point(
    document: &Document,
    points: &mut Vec<Point>,
    position: [f64; 2],
    reference: Option<&str>,
    base: &str,
    suffix: &str,
    role: &str,
    used: &mut BTreeSet<String>,
    created: &mut BTreeMap<String, String>,
) -> CommandResult<String> {
    finite(position)?;
    if let Some(id) = reference {
        let p = points
            .iter()
            .find(|p| p.id == id)
            .ok_or_else(|| reject("MISSING_SOURCE", "snapped point no longer exists"))?;
        let tolerance =
            (1e-10 * distance(document.domain.minimum, document.domain.maximum)).max(1e-7);
        if distance(p.position, position) > tolerance {
            return Err(reject(
                "INVALID_SNAP",
                "point reference does not match its source position",
            ));
        }
        created.insert(suffix.into(), id.into());
        return Ok(id.into());
    }
    let id = fresh(base, suffix, used, created)?;
    points.push(Point {
        id: id.clone(),
        position,
        role: role.into(),
    });
    Ok(id)
}
fn leaf(
    id: String,
    kind: OperationKind,
    sources: Vec<String>,
    rings: Vec<Vec<String>>,
) -> Operation {
    Operation {
        id,
        kind,
        inputs: vec![],
        sources,
        rings,
        recipe: None,
        blend_width: 0.0,
    }
}
fn boolean(id: String, kind: OperationKind, inputs: Vec<String>) -> Operation {
    Operation {
        id,
        kind,
        inputs,
        sources: vec![],
        rings: vec![],
        recipe: None,
        blend_width: 0.0,
    }
}
pub fn apply_drawing(
    model: &Model,
    intent: &DrawingIntent,
    id_base: &str,
    boolean_kind: &str,
    target_id: Option<&str>,
    driving_dimensions: &BTreeMap<String, f64>,
) -> CommandResult<CommandOutcome> {
    crate::document::id(id_base)?;
    intent.validate()?;
    if intent.observed_document_id != model.id() || intent.observed_revision != model.revision() {
        return Err(reject(
            "STALE_PREVIEW",
            "drawing was started from another sketch revision",
        ));
    }
    let mut candidate = model.clone();
    let mut points = candidate.document.points.clone();
    let mut used: BTreeSet<_> = points
        .iter()
        .map(|p| p.id.clone())
        .chain(
            candidate
                .document
                .entities
                .iter()
                .map(|e| e.id().to_string()),
        )
        .chain(candidate.operations.iter().map(|op| op.id.clone()))
        .collect();
    let mut created = BTreeMap::new();
    let mut material = None;
    let a = &intent.points[0];
    let b = &intent.points[1];
    let parameter = |name: &str| {
        intent
            .parameter(name)
            .ok_or_else(|| reject("INVALID_INTENT", "required drawing parameter is missing"))
    };
    match intent.kind {
        DrawingKind::Line => {
            let start = point(
                &model.document,
                &mut points,
                a.position,
                a.point_id.as_deref(),
                id_base,
                "p0",
                "authored",
                &mut used,
                &mut created,
            )?;
            let end = point(
                &model.document,
                &mut points,
                b.position,
                b.point_id.as_deref(),
                id_base,
                "p1",
                "authored",
                &mut used,
                &mut created,
            )?;
            created.insert("start".into(), start.clone());
            created.insert("end".into(), end.clone());
            candidate.document.entities.push(Entity::Line {
                id: fresh(id_base, "line", &mut used, &mut created)?,
                start,
                end,
                construction: false,
                extension: "infinite_support".into(),
            });
        }
        DrawingKind::Circle => {
            let center = point(
                &model.document,
                &mut points,
                a.position,
                a.point_id.as_deref(),
                id_base,
                "center",
                "authored",
                &mut used,
                &mut created,
            )?;
            let id = fresh(id_base, "circle", &mut used, &mut created)?;
            candidate.document.entities.push(Entity::Circle {
                id: id.clone(),
                center,
                radius: parameter("radius")?,
                construction: false,
            });
            material = Some(leaf(
                fresh(id_base, "profile", &mut used, &mut created)?,
                OperationKind::Circle,
                vec![id],
                vec![],
            ));
        }
        DrawingKind::Arc => {
            let arc = numeric(Arc2::from_sagitta(
                a.position,
                b.position,
                parameter("sagitta")?,
            ))?;
            let start = point(
                &model.document,
                &mut points,
                arc.start,
                a.point_id.as_deref(),
                id_base,
                "p0",
                "authored",
                &mut used,
                &mut created,
            )?;
            let end = point(
                &model.document,
                &mut points,
                arc.end,
                b.point_id.as_deref(),
                id_base,
                "p1",
                "authored",
                &mut used,
                &mut created,
            )?;
            let center = point(
                &model.document,
                &mut points,
                arc.center,
                None,
                id_base,
                "center",
                "implicit_center",
                &mut used,
                &mut created,
            )?;
            created.insert("start".into(), start.clone());
            created.insert("end".into(), end.clone());
            candidate.document.entities.push(Entity::Arc {
                id: fresh(id_base, "arc", &mut used, &mut created)?,
                start,
                end,
                center,
                clockwise: arc.clockwise,
                construction: false,
                extension: "tangent_rays".into(),
            });
        }
        DrawingKind::Rectangle => {
            let angle = intent
                .parameter("axis_angle")
                .unwrap_or(model.document.drawing_axis_angle);
            let (c, s) = (angle.cos(), angle.sin());
            let delta = [b.position[0] - a.position[0], b.position[1] - a.position[1]];
            let width = c * delta[0] + s * delta[1];
            let height = -s * delta[0] + c * delta[1];
            if width == 0.0 || height == 0.0 {
                return Err(reject(
                    "INVALID_GEOMETRY",
                    "rectangle needs nonzero width and height",
                ));
            }
            let corners = [
                a.position,
                [a.position[0] + c * width, a.position[1] + s * width],
                b.position,
                [a.position[0] - s * height, a.position[1] + c * height],
            ];
            let mut ids = vec![];
            for (i, p) in corners.into_iter().enumerate() {
                let reference = if i == 0 {
                    a.point_id.as_deref()
                } else if i == 2 {
                    b.point_id.as_deref()
                } else {
                    None
                };
                ids.push(point(
                    &model.document,
                    &mut points,
                    p,
                    reference,
                    id_base,
                    &format!("p{i}"),
                    "authored",
                    &mut used,
                    &mut created,
                )?);
            }
            created.insert("start".into(), ids[0].clone());
            created.insert("end".into(), ids[2].clone());
            let mut lines = vec![];
            for i in 0..4 {
                let id = fresh(id_base, &format!("edge{i}"), &mut used, &mut created)?;
                candidate.document.entities.push(Entity::Line {
                    id: id.clone(),
                    start: ids[i].clone(),
                    end: ids[(i + 1) % 4].clone(),
                    construction: false,
                    extension: "infinite_support".into(),
                });
                let mut constraint = Constraint::new(
                    fresh(id_base, &format!("rectangle{i}"), &mut used, &mut created)?,
                    if i % 2 == 0 {
                        ConstraintKind::Horizontal
                    } else {
                        ConstraintKind::Vertical
                    },
                    vec![id.clone()],
                );
                constraint.datum_angle = angle;
                candidate.constraints.push(constraint);
                lines.push(id);
            }
            material = Some(leaf(
                fresh(id_base, "profile", &mut used, &mut created)?,
                OperationKind::Path,
                vec![],
                vec![lines],
            ));
        }
        DrawingKind::Polygon => {
            // Corners at equal turns on the circle through the second input, from it on
            // counter-clockwise; that one keeps the point it was placed on. Free lines, as if
            // drawn one by one: nothing holds the polygon regular once drawn.
            let sides = parameter("sides")?;
            let range = f64::from(*POLYGON_SIDES.start())..=f64::from(*POLYGON_SIDES.end());
            if sides.fract() != 0.0 || !range.contains(&sides) {
                return Err(SketchError::new(
                    "INVALID_GEOMETRY",
                    format!(
                        "a polygon has a whole number of sides, {} to {}",
                        POLYGON_SIDES.start(),
                        POLYGON_SIDES.end()
                    ),
                )
                .into());
            }
            let sides = sides as usize;
            let radius = parameter("radius")?;
            let offset = [b.position[0] - a.position[0], b.position[1] - a.position[1]];
            // The corner's own distance, which its radius names within rounding.
            let d = offset[0].hypot(offset[1]);
            if radius <= 0.0 || d == 0.0 || (d - radius).abs() > 1e-9 * radius.max(1.0) {
                return Err(reject(
                    "INVALID_GEOMETRY",
                    "a polygon's corner must lie on its radius from the centre",
                ));
            }
            let start = offset[1].atan2(offset[0]);
            let mut ids = vec![];
            for i in 0..sides {
                let turn = start + TAU * i as f64 / sides as f64;
                let p = if i == 0 {
                    b.position
                } else {
                    [
                        a.position[0] + d * turn.cos(),
                        a.position[1] + d * turn.sin(),
                    ]
                };
                ids.push(point(
                    &model.document,
                    &mut points,
                    p,
                    if i == 0 { b.point_id.as_deref() } else { None },
                    id_base,
                    &format!("p{i}"),
                    "authored",
                    &mut used,
                    &mut created,
                )?);
            }
            created.insert("start".into(), ids[0].clone());
            created.insert("end".into(), ids[sides / 2].clone());
            let mut lines = vec![];
            for i in 0..sides {
                let id = fresh(id_base, &format!("edge{i}"), &mut used, &mut created)?;
                candidate.document.entities.push(Entity::Line {
                    id: id.clone(),
                    start: ids[i].clone(),
                    end: ids[(i + 1) % sides].clone(),
                    construction: false,
                    extension: "infinite_support".into(),
                });
                lines.push(id);
            }
            material = Some(leaf(
                fresh(id_base, "profile", &mut used, &mut created)?,
                OperationKind::Path,
                vec![],
                vec![lines],
            ));
        }
    }
    candidate.document.points = points;
    let materials = if let Some(material) = material {
        vec![material]
    } else if matches!(intent.kind, DrawingKind::Line | DrawingKind::Arc) {
        crate::faces::closed_shape_operations(&candidate)?
    } else {
        vec![]
    };
    for (material_index, material) in materials.into_iter().enumerate() {
        let target = if material_index == 0 {
            target_id
                .map(str::to_string)
                .or_else(|| candidate.output_id.clone())
        } else {
            candidate.output_id.clone()
        };
        let material_id = material.id.clone();
        used.insert(material_id.clone());
        candidate.operations.push(material);
        if let Some(target) = target.filter(|_| boolean_kind != "SEPARATE") {
            let kind = match boolean_kind {
                "UNION" => OperationKind::Union,
                "DIFFERENCE" => OperationKind::Difference,
                "INTERSECTION" => OperationKind::Intersection,
                _ => {
                    return Err(reject(
                        "INVALID_OPERATION",
                        "choose a hard drawing operation",
                    ))
                }
            };
            let suffix = if material_index == 0 {
                "join".to_string()
            } else {
                format!("join{material_index}")
            };
            let id = fresh(id_base, &suffix, &mut used, &mut created)?;
            candidate
                .operations
                .push(boolean(id.clone(), kind, vec![target, material_id]));
            candidate.output_id = Some(id);
        } else {
            candidate.output_id = Some(material_id);
        }
    }
    if let Some(output) = &candidate.output_id {
        created.insert("operation".into(), output.clone());
    }
    for (field, value) in driving_dimensions {
        if !value.is_finite() {
            return Err(reject("INVALID_NUMBER", "driving dimension must be finite"));
        }
        let (kind, role) = match (intent.kind, field.as_str()) {
            (DrawingKind::Line, "length") => (ConstraintKind::Length, "line"),
            (DrawingKind::Line, "angle") => (ConstraintKind::Angle, "line"),
            (DrawingKind::Rectangle, "width") => (ConstraintKind::Length, "edge0"),
            (DrawingKind::Rectangle, "height") => (ConstraintKind::Length, "edge1"),
            (DrawingKind::Circle, "radius") => (ConstraintKind::Radius, "circle"),
            (DrawingKind::Circle, "diameter") => (ConstraintKind::Diameter, "circle"),
            (DrawingKind::Arc, "radius") => (ConstraintKind::Radius, "arc"),
            (DrawingKind::Arc, "sagitta") => {
                return Err(reject(
                    "UNSUPPORTED_DIMENSION",
                    "Sagitta is placement only; use Radius to create a driving arc dimension",
                ))
            }
            _ => {
                return Err(reject(
                    "UNSUPPORTED_DIMENSION",
                    "numeric dimension does not belong to this drawing tool",
                ))
            }
        };
        let mut c = Constraint::new(
            format!("{id_base}:dimension:{field}"),
            kind,
            vec![created[role].clone()],
        );
        c.value = Some(if kind == ConstraintKind::Angle {
            value - (value / std::f64::consts::TAU).round_ties_even() * std::f64::consts::TAU
        } else {
            *value
        });
        c.datum_angle = model.document.drawing_axis_angle;
        candidate.constraints.push(c);
    }
    finish(model, candidate, true, created, None)
}
pub fn add_constraint(model: &Model, constraint: Constraint) -> CommandResult<CommandOutcome> {
    let mut candidate = model.clone();
    candidate.constraints.push(constraint);
    finish(model, candidate, true, BTreeMap::new(), None)
}
pub fn remove_constraint(model: &Model, constraint_id: &str) -> CommandResult<CommandOutcome> {
    if !model.constraints.iter().any(|c| c.id == constraint_id) {
        return Err(reject("MISSING_CONSTRAINT", "constraint does not exist"));
    }
    let mut candidate = model.clone();
    candidate.constraints.retain(|c| c.id != constraint_id);
    finish(model, candidate, true, BTreeMap::new(), None)
}
pub fn change_operation(
    model: &Model,
    operation_id: &str,
    kind: Option<OperationKind>,
    inputs: Option<Vec<String>>,
    blend_width: Option<f64>,
) -> CommandResult<CommandOutcome> {
    if let Some(outcome) =
        crate::tape::change_generated(model, operation_id, kind, inputs.as_deref(), blend_width)
    {
        return outcome;
    }
    let mut candidate = model.clone();
    let operation = candidate
        .operations
        .iter_mut()
        .find(|op| op.id == operation_id)
        .ok_or_else(|| reject("MISSING_INPUT", "operation does not exist"))?;
    if let Some(kind) = kind {
        operation.kind = kind;
    }
    if let Some(inputs) = inputs {
        operation.inputs = inputs;
    }
    if let Some(width) = blend_width {
        operation.blend_width = width;
    }
    finish(model, candidate, false, BTreeMap::new(), None)
}
pub fn set_output(model: &Model, operation_id: &str) -> CommandResult<CommandOutcome> {
    let mut candidate = model.clone();
    candidate.output_id = Some(operation_id.into());
    finish(model, candidate, false, BTreeMap::new(), None)
}
pub fn choose_region(
    model: &Model,
    point: [f64; 2],
    id_base: &str,
    sources: Option<&[String]>,
    restrict_to_output: bool,
) -> CommandResult<CommandOutcome> {
    if model.tape.is_some() {
        return crate::tape::choose_region(model, point, id_base, sources, restrict_to_output);
    }
    let arrangement = crate::topology::build_arrangement(&model.document, sources)?;
    let cell = arrangement
        .pick(point)?
        .ok_or_else(|| reject("REGION_MISSING", "no region at that point"))?;
    let target = if restrict_to_output {
        model.output_id.as_deref()
    } else {
        None
    };
    if let Some(target) = target {
        if compile_profile(model, Some(target))?.evaluate(point)? >= 0.0 {
            return Err(reject(
                "OUTSIDE_TARGET",
                "choose a region inside the current target",
            ));
        }
    }
    let picked_id = if target.is_some() {
        format!("{id_base}:cell")
    } else {
        id_base.into()
    };
    let recipe = crate::regions::make_recipe(&arrangement, cell, &picked_id)?;
    let mut candidate = model.clone();
    candidate.operations.push(Operation {
        id: picked_id.clone(),
        kind: OperationKind::Pick,
        inputs: vec![],
        sources: arrangement.source_ids.clone(),
        rings: vec![],
        recipe: Some(recipe),
        blend_width: 0.0,
    });
    let mut created = BTreeMap::from([("cell".into(), picked_id.clone())]);
    candidate.output_id = Some(picked_id.clone());
    if let Some(target) = target {
        candidate.operations.push(boolean(
            id_base.into(),
            OperationKind::Intersection,
            vec![target.into(), picked_id],
        ));
        candidate.output_id = Some(id_base.into());
    }
    created.insert(
        "operation".into(),
        candidate.output_id.clone().expect("output"),
    );
    finish(model, candidate, false, created, None)
}
/// One operation holding just these faces of the output, for a solid limited to them. The
/// output stays as it is. A face can span several arrangement cells, and each cell is a Pick,
/// so several join in a Union: an exact region with the same rebinding as a chosen region.
pub fn pick_faces(model: &Model, keys: &[String], id_base: &str) -> CommandResult<CommandOutcome> {
    crate::document::id(id_base)?;
    let profile = compile_profile(model, None)?;
    if profile.region.is_none() {
        return Err(reject(
            "SMOOTH_FACE",
            "a smooth output has no separate faces to pick",
        ));
    }
    let faces = profile_faces(&profile)?;
    let mut chosen = vec![];
    for key in keys {
        chosen.push(
            faces
                .iter()
                .find(|face| face.key == *key)
                .ok_or_else(|| reject("MISSING_FACE", "the selected face no longer exists"))?,
        );
    }
    let arrangement =
        crate::topology::build_arrangement(&model.document, Some(&profile.source_ids))?;
    let mut cells = vec![];
    for cell in &arrangement.cells {
        for face in &chosen {
            if face_contains(&profile, face, cell.witness)? {
                cells.push(cell);
                break;
            }
        }
    }
    if cells.is_empty() {
        return Err(reject("REGION_MISSING", "no selected face to pick"));
    }
    let mut candidate = model.clone();
    let mut joined: Option<String> = None;
    for (index, cell) in cells.iter().enumerate() {
        let last = index + 1 == cells.len();
        let id = if last && cells.len() == 1 {
            id_base.to_string()
        } else {
            format!("{id_base}:cell{index}")
        };
        candidate.operations.push(Operation {
            id: id.clone(),
            kind: OperationKind::Pick,
            inputs: vec![],
            sources: arrangement.source_ids.clone(),
            rings: vec![],
            recipe: Some(crate::regions::make_recipe(&arrangement, cell, &id)?),
            blend_width: 0.0,
        });
        joined = Some(match joined {
            None => id,
            Some(previous) => {
                let join = if last {
                    id_base.to_string()
                } else {
                    format!("{id_base}:join{index}")
                };
                candidate.operations.push(boolean(
                    join.clone(),
                    OperationKind::Union,
                    vec![previous, id],
                ));
                join
            }
        });
    }
    let created = BTreeMap::from([("operation".into(), id_base.to_string())]);
    finish(model, candidate, false, created, None)
}
pub fn transform_sources(
    model: &Model,
    references: &[String],
    translation: [f64; 2],
    angle: f64,
    scale: f64,
    pivot: [f64; 2],
    exact: bool,
) -> CommandResult<CommandOutcome> {
    transform_sources_along(
        model,
        references,
        translation,
        angle,
        scale,
        None,
        pivot,
        exact,
    )
}
/// [`transform_sources`] whose scale may run along one plane direction alone, as Blender's S
/// then X does.
///
/// With a `scale_axis`, `scale` stretches the selection from the pivot along that direction and
/// leaves it as it was across it, before the turn and the move. Zero is allowed there: it lines
/// every selected point up across the axis. A circle keeps its radius, which has no direction. An
/// arc whose ends and centre all move keeps its bend: its centre goes where the arc between its
/// new ends turns as far as it did, so the solver is asked for an arc it can keep. Without an axis
/// this is [`transform_sources`], to the bit.
#[allow(clippy::too_many_arguments)]
pub fn transform_sources_along(
    model: &Model,
    references: &[String],
    translation: [f64; 2],
    angle: f64,
    scale: f64,
    scale_axis: Option<[f64; 2]>,
    pivot: [f64; 2],
    exact: bool,
) -> CommandResult<CommandOutcome> {
    finite(translation)?;
    finite(pivot)?;
    let along = match scale_axis {
        None => None,
        Some(axis) => {
            let [x, y] = finite(axis)?;
            let length = x.hypot(y);
            if !(length.is_finite() && length > 0.0) {
                return Err(reject(
                    "INVALID_SCALE",
                    "a scale axis needs a direction in the plane",
                ));
            }
            Some([x / length, y / length])
        }
    };
    if along.is_none() && (!angle.is_finite() || !scale.is_finite() || scale <= 0.0) {
        return Err(reject(
            "INVALID_SCALE",
            "scale must be positive and uniform; angle finite",
        ));
    }
    if along.is_some() && (!angle.is_finite() || !scale.is_finite() || scale < 0.0) {
        return Err(reject(
            "INVALID_SCALE",
            "a scale along an axis must be zero or more; angle finite",
        ));
    }
    // A circle's radius scales with a uniform scale only.
    let radius_scale = if along.is_some() { 1.0 } else { scale };
    let mut selected = BTreeSet::new();
    let mut circles = BTreeSet::new();
    for id in references {
        if model.document.point(id).is_some() {
            selected.insert(id.as_str());
        } else if let Some(entity) = model.document.entity(id) {
            selected.extend(entity.point_ids());
            if matches!(entity, Entity::Circle { .. }) {
                circles.insert(id.as_str());
            }
        } else {
            return Err(reject("MISSING_SOURCE", "selected source no longer exists"));
        }
    }
    let (c, s) = (angle.cos(), angle.sin());
    let mut targets = BTreeMap::new();
    for p in &model.document.points {
        if selected.contains(p.id.as_str()) {
            let (mut x, mut y) = (p.position[0] - pivot[0], p.position[1] - pivot[1]);
            let factor = match along {
                None => scale,
                Some([u, v]) => {
                    let stretch = (scale - 1.0) * (x * u + y * v);
                    (x, y) = (x + stretch * u, y + stretch * v);
                    1.0
                }
            };
            targets.insert(
                p.id.clone(),
                finite([
                    pivot[0] + translation[0] + factor * (c * x - s * y),
                    pivot[1] + translation[1] + factor * (s * x + c * y),
                ])?,
            );
        }
    }
    if along.is_some() {
        for entity in &model.document.entities {
            let Entity::Arc {
                start, end, center, ..
            } = entity
            else {
                continue;
            };
            let (Some(&from), Some(&to), true) = (
                targets.get(start),
                targets.get(end),
                targets.contains_key(center),
            ) else {
                continue;
            };
            let position = |id: &str| model.document.point(id).map(|point| point.position);
            let (Some(a), Some(b), Some(o)) = (position(start), position(end), position(center))
            else {
                continue;
            };
            // As complex numbers, the old chord times q is the new one; the centre goes with it.
            let (chord, next) = (
                [b[0] - a[0], b[1] - a[1]],
                [to[0] - from[0], to[1] - from[1]],
            );
            let length = chord[0] * chord[0] + chord[1] * chord[1];
            if !(length.is_finite() && length > 0.0) {
                continue;
            }
            let q = [
                (next[0] * chord[0] + next[1] * chord[1]) / length,
                (next[1] * chord[0] - next[0] * chord[1]) / length,
            ];
            let r = [o[0] - a[0], o[1] - a[1]];
            targets.insert(
                center.clone(),
                finite([
                    from[0] + q[0] * r[0] - q[1] * r[1],
                    from[1] + q[1] * r[0] + q[0] * r[1],
                ])?,
            );
        }
    }
    let mut candidate = model.clone();
    if angle != 0.0 {
        for constraint in &mut candidate.constraints {
            if !matches!(
                constraint.kind,
                ConstraintKind::Horizontal | ConstraintKind::Vertical
            ) {
                continue;
            }
            let intrinsic = constraint.provenance == ConstraintProvenance::Intrinsic;
            let rectangle = constraint
                .id
                .rsplit_once(":rectangle")
                .filter(|(_, corner)| ["0", "1", "2", "3"].contains(corner));
            let selected_reference = |id: &str| {
                model
                    .document
                    .entity(id)
                    .is_some_and(|entity| entity.point_ids().iter().all(|p| selected.contains(p)))
            };
            let carry_datum = if let Some((base, _)) = rectangle {
                // Rectangle orientation belongs to all four sides together. A partial
                // edge/point selection must not turn one structural axis by itself.
                (0..4).all(|i| {
                    model.constraints.iter().any(|c| {
                        c.id == format!("{base}:rectangle{i}")
                            && c.references == vec![format!("{base}:edge{i}")]
                            && c.kind
                                == if i % 2 == 0 {
                                    ConstraintKind::Horizontal
                                } else {
                                    ConstraintKind::Vertical
                                }
                    })
                }) && (0..4).all(|i| selected_reference(&format!("{base}:edge{i}")))
            } else {
                intrinsic
                    && constraint
                        .references
                        .iter()
                        .all(|id| selected_reference(id))
            };
            if carry_datum {
                constraint.datum_angle += angle;
            }
        }
    }
    for entity in &mut candidate.document.entities {
        if let Entity::Circle { id, radius, .. } = entity {
            if circles.contains(id.as_str()) {
                *radius *= radius_scale;
            }
        }
    }
    let mut report = None;
    if !model.constraints.is_empty()
        || candidate
            .document
            .entities
            .iter()
            .any(|e| matches!(e, Entity::Arc { .. }))
    {
        let (doc, r) = solve(
            &candidate.document,
            &candidate.constraints,
            Some(&targets),
            exact,
        )?;
        candidate.document = doc;
        report = Some(r);
    } else {
        for p in &mut candidate.document.points {
            if let Some(position) = targets.get(&p.id) {
                p.position = *position;
            }
        }
    }
    if let Some(report) = &mut report {
        for before in &model.document.entities {
            if let Entity::Circle { id, radius, .. } = before {
                if circles.contains(id.as_str()) {
                    if let Some(Entity::Circle { radius: actual, .. }) =
                        candidate.document.entity(id)
                    {
                        report.target_error = report
                            .target_error
                            .max((actual - radius * radius_scale).abs());
                    }
                }
            }
        }
    }
    if exact {
        for before in &model.document.entities {
            if let Entity::Circle { id, radius, .. } = before {
                if circles.contains(id.as_str()) {
                    let Entity::Circle { radius: actual, .. } =
                        candidate.document.entity(id).expect("source")
                    else {
                        unreachable!()
                    };
                    let target = radius * radius_scale;
                    if (actual - target).abs() > 1e-6_f64.max(1e-8 * actual.abs().max(target.abs()))
                    {
                        return Err(reject(
                            "BLOCKED_BY_CONSTRAINTS",
                            "a driving radius blocks the scale",
                        ));
                    }
                }
            }
        }
    }
    finish(model, candidate, false, BTreeMap::new(), report)
}
/// Bends an arc between its two ends. `sagitta` is the signed height of the arc's middle over
/// its chord, left of start to end when positive, as a drawn arc's is: a height of the other
/// sign turns the arc to the other side of its chord.
///
/// The ends are held where they are and the centre is asked to go where that height puts it. A
/// height of zero or of more than half the chord is no minor arc and is refused. Relations that
/// hold the arc limit how far it bends, and with `exact` they refuse a height they cannot
/// reach. They never move the ends to meet it: a bend is between the ends it found.
pub fn set_arc_sagitta(
    model: &Model,
    arc_id: &str,
    sagitta: f64,
    exact: bool,
) -> CommandResult<CommandOutcome> {
    let Some(Entity::Arc {
        start, end, center, ..
    }) = model.document.entity(arc_id)
    else {
        return Err(reject("MISSING_SOURCE", "choose an arc to bend"));
    };
    let position = |id: &str| {
        model
            .document
            .point(id)
            .map(|point| point.position)
            .ok_or_else(|| reject("MISSING_SOURCE", "selected source no longer exists"))
    };
    let (from, to) = (position(start)?, position(end)?);
    let bent = numeric(Arc2::from_sagitta(from, to, sagitta))?;
    let mut candidate = model.clone();
    // The solve starts from the bent arc: the stored side and the old centre together would
    // be a major arc, which the solver's branch guard refuses before it moves anything.
    for point in &mut candidate.document.points {
        if point.id == *center {
            point.position = bent.center;
        }
    }
    for entity in &mut candidate.document.entities {
        if let Entity::Arc { id, clockwise, .. } = entity {
            if id == arc_id {
                *clockwise = bent.clockwise;
            }
        }
    }
    // The ends are pinned for this solve alone. As targets beside the centre's, a relation
    // that will not let the arc bend, a driving radius for one, would be met by moving all
    // three a part of the way, and the chord would change under the pointer.
    let mut constraints = candidate.constraints.clone();
    for (role, point, position) in [("start", start, from), ("end", end, to)] {
        let mut id = format!("{arc_id}:bend:{role}");
        while constraints.iter().any(|constraint| constraint.id == id) {
            id.push('_');
        }
        let mut pin = Constraint::new(id, ConstraintKind::FixedPoint, vec![point.clone()]);
        pin.datum = position.to_vec();
        constraints.push(pin);
    }
    let targets = BTreeMap::from([(center.clone(), bent.center)]);
    let (document, report) = solve(&candidate.document, &constraints, Some(&targets), exact)?;
    candidate.document = document;
    finish(model, candidate, false, BTreeMap::new(), Some(report))
}
/// Operations known to compile, by [`compile_key`]. Only successes are kept, so a refusal is
/// found again every time.
static COMPILED: LazyLock<Mutex<HashSet<u128>>> = LazyLock::new(|| Mutex::new(HashSet::new()));
/// More than any session keeps alive; past it the set starts again.
const COMPILED_LIMIT: usize = 1 << 16;
thread_local! {
    /// How many operations this thread's publication checks compiled, for tests.
    static COMPILES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
pub(crate) fn compiles() -> usize {
    COMPILES.with(std::cell::Cell::get)
}

/// How many halvings a pointer's limited blend takes to find the room there is.
const BLEND_SEARCH_STEPS: usize = 40;

/// Rounds `corners` of the output with `radius`, or makes them sharp again with 0.
///
/// A corner has to be one the output has. With `exact` a radius that finds no room there, or
/// takes the room of a blend that had it, is refused. Without it, as for a pointer, the largest
/// radius that fits all of them is used, and `created["blend_radius"]` says which.
pub fn set_blends(
    model: &Model,
    corners: &[CornerKey],
    radius: f64,
    id_base: &str,
    exact: bool,
) -> CommandResult<CommandOutcome> {
    if !radius.is_finite() || radius < 0.0 {
        return Err(reject(
            "INVALID_BLEND",
            "a blend radius is zero or a positive length",
        ));
    }
    if corners.is_empty() {
        return Err(reject("INVALID_BLEND", "choose corners to blend"));
    }
    let chosen: BTreeSet<&CornerKey> = corners.iter().collect();
    for key in &chosen {
        crate::blends::validate_key(key)?;
    }
    let mut candidate = model.clone();
    if radius == 0.0 {
        candidate
            .blends
            .retain(|blend| !chosen.contains(&blend.corner));
        return finish(model, candidate, false, BTreeMap::new(), None);
    }
    crate::document::id(id_base)?;
    let mut created = BTreeMap::new();
    let mut taken: BTreeSet<String> = model.blends.iter().map(|blend| blend.id.clone()).collect();
    for (index, key) in chosen.iter().enumerate() {
        if candidate.blends.iter().any(|blend| blend.corner == **key) {
            continue;
        }
        let mut id = format!("{id_base}-{index}");
        while !taken.insert(id.clone()) {
            id.push('_');
        }
        created.insert(format!("blend-{index}"), id.clone());
        candidate.blends.push(CornerBlend {
            id,
            corner: (*key).clone(),
            radius,
        });
    }
    candidate.version = candidate.version.max(3);
    let mut bare = model.clone();
    bare.blends.clear();
    let sharp = compile_profile(&bare, None)?.region.ok_or_else(|| {
        reject(
            "BLEND_SMOOTH_OUTPUT",
            "a smooth output has no corners to blend",
        )
    })?;
    let before = crate::blends::apply(&sharp, &model.blends)?;
    let held: BTreeSet<&str> = before
        .placed
        .iter()
        .filter(|place| place.fillet.is_some())
        .map(|place| model.blends[place.blend].id.as_str())
        .collect();
    // Whether every chosen corner is there, and whether all of them and every blend that had
    // room still have it with the chosen ones at `radius`.
    let mut fits = |radius: f64| -> Result<(bool, bool)> {
        for blend in &mut candidate.blends {
            if chosen.contains(&blend.corner) {
                blend.radius = radius;
            }
        }
        let applied = crate::blends::apply(&sharp, &candidate.blends)?;
        let mut present = BTreeSet::new();
        let mut room = true;
        for place in &applied.placed {
            let blend = &candidate.blends[place.blend];
            let wanted = chosen.contains(&blend.corner);
            if wanted {
                present.insert(&blend.corner);
            }
            if place.fillet.is_none() && (wanted || held.contains(blend.id.as_str())) {
                room = false;
            }
        }
        Ok((present.len() == chosen.len(), room))
    };
    let (present, room) = fits(radius)?;
    if !present {
        return Err(reject(
            "BLEND_MISSING_CORNER",
            "the output has no such corner to blend",
        ));
    }
    let mut applied = radius;
    if !room {
        if exact {
            return Err(reject(
                "BLEND_TOO_LARGE",
                "the corner has no room for a blend of this radius",
            ));
        }
        let (mut low, mut high) = (0.0, radius);
        for _ in 0..BLEND_SEARCH_STEPS {
            let middle = 0.5 * (low + high);
            if fits(middle)?.1 {
                low = middle;
            } else {
                high = middle;
            }
        }
        if low <= 0.0 || !fits(low)?.1 {
            return Err(reject(
                "BLEND_TOO_LARGE",
                "the corner has no room for a blend",
            ));
        }
        applied = low;
    }
    fits(applied)?;
    created.insert("blend_radius".into(), format!("{applied:?}"));
    finish(model, candidate, false, created, None)
}

/// Everything compiling one operation reads once the whole model validates: the sketch's
/// identity and domain, the operations it is made of, and their sources with their points.
fn compile_key(model: &Model, operation_id: &str) -> Result<u128> {
    let ordered = operation_order(&model.operations, Some(operation_id))?;
    let operations: Vec<&Operation> = ordered
        .iter()
        .filter_map(|id| model.operation(id))
        .collect();
    let sources: BTreeSet<String> = operations.iter().flat_map(|op| op.source_ids()).collect();
    let entities: Vec<&Entity> = model
        .document
        .entities
        .iter()
        .filter(|entity| sources.contains(entity.id()))
        .collect();
    let points: BTreeSet<&str> = entities.iter().flat_map(|e| e.point_ids()).collect();
    let points: Vec<&Point> = model
        .document
        .points
        .iter()
        .filter(|point| points.contains(point.id.as_str()))
        .collect();
    let text = serde_json::to_string(&(
        &model.document.id,
        &model.document.domain,
        operation_id,
        &operations,
        &entities,
        &points,
        &model.blends,
    ))
    .map_err(|error| SketchError::new("INVALID_JSON", error.to_string()))?;
    let half = |salt: u64| {
        let mut hasher = std::hash::DefaultHasher::new();
        salt.hash(&mut hasher);
        text.hash(&mut hasher);
        hasher.finish()
    };
    Ok((u128::from(half(1)) << 64) | u128::from(half(2)))
}

pub fn validate_for_publication(model: &Model) -> CommandResult<()> {
    validate_model(model)?;
    if !model.constraints.is_empty() {
        solver::validate_saved_constraints(&model.document, &model.constraints)?;
    }
    compile_every_operation(model)?;
    Ok(())
}

/// What a preview checks: the model, its saved relations, its output and every leaf, which is
/// all a drag shows. A join that makes no output waits for the commit, because a move recompiles
/// every join built on what moved. A refusal there shows on release.
pub fn validate_for_preview(model: &Model) -> CommandResult<()> {
    validate_model(model)?;
    if !model.constraints.is_empty() {
        solver::validate_saved_constraints(&model.document, &model.constraints)?;
    }
    for op in &model.operations {
        if op.inputs.is_empty() || model.output_id.as_deref() == Some(op.id.as_str()) {
            compile_once(model, &op.id)?;
        }
    }
    Ok(())
}

/// Compiles every operation of a model that validates, but those known to compile already.
pub fn compile_every_operation(model: &Model) -> Result<()> {
    for op in &model.operations {
        compile_once(model, &op.id)?;
    }
    Ok(())
}

fn compile_once(model: &Model, operation_id: &str) -> Result<()> {
    let key = compile_key(model, operation_id)?;
    if COMPILED.lock().expect("compiled set").contains(&key) {
        return Ok(());
    }
    compile_profile(model, Some(operation_id))?;
    COMPILES.with(|count| count.set(count.get() + 1));
    let mut compiled = COMPILED.lock().expect("compiled set");
    if compiled.len() >= COMPILED_LIMIT {
        compiled.clear();
    }
    compiled.insert(key);
    Ok(())
}

fn one() -> f64 {
    1.0
}
fn yes() -> bool {
    true
}
fn union() -> String {
    "UNION".into()
}
fn middle() -> String {
    "MIDDLE".into()
}
fn sketch_name() -> String {
    "Sketch".into()
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE", deny_unknown_fields)]
pub enum Command {
    CreateSketch {
        id: String,
        #[serde(default = "sketch_name")]
        name: String,
        #[serde(default)]
        plane: Option<Plane>,
        #[serde(default)]
        domain: Option<Domain>,
        #[serde(default = "yes")]
        activate: bool,
    },
    ActivateSketch {
        sketch_id: Option<String>,
    },
    PlacePlane {
        sketch_id: String,
        plane: Plane,
    },
    SetDrawingAxes {
        sketch_id: String,
        angle: f64,
    },
    ApplyDrawing {
        sketch_id: String,
        intent: DrawingIntent,
        id_base: String,
        #[serde(default = "union")]
        boolean: String,
        #[serde(default)]
        target_id: Option<String>,
        #[serde(default)]
        driving_dimensions: BTreeMap<String, f64>,
        #[serde(default)]
        linear: bool,
        #[serde(default = "middle")]
        side: String,
    },
    MoveTape {
        sketch_id: String,
        entries: Vec<String>,
        direction: String,
    },
    ChangeTapeEntry {
        sketch_id: String,
        entry_id: String,
        #[serde(default)]
        boolean: Option<String>,
        #[serde(default)]
        side: Option<String>,
        #[serde(default)]
        blend_width: Option<f64>,
    },
    MakeFace {
        sketch_id: String,
        references: Vec<String>,
        id_base: String,
        #[serde(default = "union")]
        boolean: String,
    },
    AddConstraint {
        sketch_id: String,
        constraint: Constraint,
    },
    RemoveConstraint {
        sketch_id: String,
        constraint_id: String,
    },
    SetConstraintsEnabled {
        sketch_id: String,
        enabled: bool,
    },
    ChangeOperation {
        sketch_id: String,
        operation_id: String,
        #[serde(default)]
        operation_kind: Option<OperationKind>,
        #[serde(default)]
        inputs: Option<Vec<String>>,
        #[serde(default)]
        blend_width: Option<f64>,
    },
    SetOutput {
        sketch_id: String,
        operation_id: String,
    },
    ChooseRegion {
        sketch_id: String,
        point: [f64; 2],
        id_base: String,
        #[serde(default)]
        sources: Option<Vec<String>>,
        #[serde(default = "yes")]
        restrict_to_output: bool,
        /// Join the picked region to the output with this Boolean instead of refining it.
        #[serde(default)]
        boolean: Option<String>,
    },
    PickFaces {
        sketch_id: String,
        faces: Vec<String>,
        id_base: String,
    },
    TransformSources {
        sketch_id: String,
        references: Vec<String>,
        #[serde(default)]
        translation: [f64; 2],
        #[serde(default)]
        angle: f64,
        #[serde(default = "one")]
        scale: f64,
        /// Scale along this plane direction alone, see [`transform_sources_along`]. Left out of
        /// a uniform command's wire, which an older kernel then still reads.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scale_axis: Option<[f64; 2]>,
        #[serde(default)]
        pivot: [f64; 2],
        #[serde(default)]
        exact: bool,
    },
    FitDomain {
        sketch_id: String,
    },
    /// See [`set_arc_sagitta`].
    SetArcSagitta {
        sketch_id: String,
        arc_id: String,
        sagitta: f64,
        #[serde(default)]
        exact: bool,
    },
    SetBlends {
        sketch_id: String,
        corners: Vec<CornerKey>,
        radius: f64,
        id_base: String,
        #[serde(default = "yes")]
        exact: bool,
    },
    /// See [`crate::offsets::offset_curves`].
    OffsetCurves {
        sketch_id: String,
        sources: Vec<String>,
        distance: f64,
        #[serde(default)]
        both_sides: bool,
        #[serde(default)]
        gap_fill: crate::offsets::GapFill,
        id_base: String,
        #[serde(default = "yes")]
        exact: bool,
    },
    /// See [`crate::offsets::offset_faces`].
    OffsetFaces {
        sketch_id: String,
        faces: Vec<crate::offsets::FaceRef>,
        distance: f64,
        #[serde(default)]
        gap_fill: crate::offsets::GapFill,
        id_base: String,
        #[serde(default = "yes")]
        exact: bool,
    },
    /// See [`crate::offsets::offset_vertices`].
    OffsetVertices {
        sketch_id: String,
        points: Vec<String>,
        distance: f64,
        id_base: String,
        #[serde(default = "yes")]
        exact: bool,
    },
    /// See [`crate::edits::delete_sources`].
    DeleteSources {
        sketch_id: String,
        #[serde(default)]
        points: Vec<String>,
        #[serde(default)]
        sources: Vec<String>,
        #[serde(default)]
        operations: Vec<String>,
    },
    /// See [`crate::edits::duplicate_sources`].
    DuplicateSources {
        sketch_id: String,
        #[serde(default)]
        sources: Vec<String>,
        #[serde(default)]
        operations: Vec<String>,
        id_base: String,
    },
}
/// How much of an edited sketch a command checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Check {
    /// Every operation compiles: what a saved sketch meets.
    Publication,
    /// See [`validate_for_preview`]. A preview made so is checked in full when it is committed.
    Preview,
}
pub fn apply_command(
    workspace: &Workspace,
    command: &Command,
) -> CommandResult<(Workspace, BTreeMap<String, String>, Option<SolveReport>)> {
    apply_command_checked(workspace, command, Check::Publication)
}
pub fn apply_command_checked(
    workspace: &Workspace,
    command: &Command,
    check: Check,
) -> CommandResult<(Workspace, BTreeMap<String, String>, Option<SolveReport>)> {
    match command {
        Command::CreateSketch {
            id,
            name,
            plane,
            domain,
            activate,
        } => {
            if workspace.sketch(Some(id)).is_some() {
                return Err(reject("DUPLICATE_ID", "sketch already exists"));
            }
            let model = create_sketch(id, name, plane.clone(), domain.clone())?;
            return Ok((
                workspace.with_sketch(model, *activate),
                BTreeMap::from([("sketch".into(), id.clone())]),
                None,
            ));
        }
        Command::ActivateSketch { sketch_id } => {
            if sketch_id
                .as_ref()
                .is_some_and(|id| workspace.sketch(Some(id)).is_none())
            {
                return Err(reject("MISSING_SKETCH", "choose a saved sketch"));
            }
            let mut next = workspace.clone();
            next.active_sketch_id = sketch_id.clone();
            return Ok((next, BTreeMap::new(), None));
        }
        _ => {}
    }
    let sketch_id = match command {
        Command::PlacePlane { sketch_id, .. }
        | Command::SetDrawingAxes { sketch_id, .. }
        | Command::ApplyDrawing { sketch_id, .. }
        | Command::MoveTape { sketch_id, .. }
        | Command::ChangeTapeEntry { sketch_id, .. }
        | Command::MakeFace { sketch_id, .. }
        | Command::AddConstraint { sketch_id, .. }
        | Command::RemoveConstraint { sketch_id, .. }
        | Command::SetConstraintsEnabled { sketch_id, .. }
        | Command::ChangeOperation { sketch_id, .. }
        | Command::SetOutput { sketch_id, .. }
        | Command::ChooseRegion { sketch_id, .. }
        | Command::PickFaces { sketch_id, .. }
        | Command::TransformSources { sketch_id, .. }
        | Command::SetArcSagitta { sketch_id, .. }
        | Command::SetBlends { sketch_id, .. }
        | Command::OffsetCurves { sketch_id, .. }
        | Command::OffsetFaces { sketch_id, .. }
        | Command::OffsetVertices { sketch_id, .. }
        | Command::DeleteSources { sketch_id, .. }
        | Command::DuplicateSources { sketch_id, .. }
        | Command::FitDomain { sketch_id } => sketch_id,
        _ => unreachable!(),
    };
    let model = workspace
        .sketch(Some(sketch_id))
        .ok_or_else(|| reject("MISSING_SKETCH", "choose a sketch first"))?;
    let outcome = match command {
        Command::PlacePlane { plane, .. } => {
            let mut next = model.clone();
            next.document.plane = plane.clone();
            finish(model, next, false, BTreeMap::new(), None)?
        }
        Command::SetDrawingAxes { angle, .. } => {
            if !angle.is_finite() {
                return Err(reject(
                    "INVALID_NUMBER",
                    "drawing axis angle must be finite",
                ));
            }
            let mut next = model.clone();
            next.document.drawing_axis_angle = *angle;
            finish(model, next, false, BTreeMap::new(), None)?
        }
        Command::ApplyDrawing {
            intent,
            id_base,
            boolean,
            target_id,
            driving_dimensions,
            linear,
            side,
            ..
        } if *linear => {
            if target_id.is_some() {
                return Err(reject(
                    "LINEAR_TAPE",
                    "ordered tape does not take an arbitrary target",
                ));
            }
            crate::tape::apply(model, intent, id_base, boolean, side, driving_dimensions)?
        }
        Command::ApplyDrawing {
            intent,
            id_base,
            boolean,
            target_id,
            driving_dimensions,
            ..
        } => apply_drawing(
            model,
            intent,
            id_base,
            boolean,
            target_id.as_deref(),
            driving_dimensions,
        )?,
        Command::MoveTape {
            entries, direction, ..
        } => crate::tape::move_entries(model, entries, direction)?,
        Command::ChangeTapeEntry {
            entry_id,
            boolean,
            side,
            blend_width,
            ..
        } => crate::tape::change_entry(
            model,
            entry_id,
            boolean.as_deref(),
            side.as_deref(),
            *blend_width,
        )?,
        Command::MakeFace {
            references,
            id_base,
            boolean,
            ..
        } => crate::tape::make_face(model, references, id_base, boolean)?,
        Command::AddConstraint { constraint, .. } => add_constraint(model, constraint.clone())?,
        Command::RemoveConstraint { constraint_id, .. } => remove_constraint(model, constraint_id)?,
        Command::SetConstraintsEnabled { enabled, .. } => {
            let mut candidate = model.clone();
            for constraint in &mut candidate.constraints {
                constraint.enabled = *enabled;
            }
            finish(model, candidate, *enabled, BTreeMap::new(), None)?
        }
        Command::ChangeOperation {
            operation_id,
            operation_kind,
            inputs,
            blend_width,
            ..
        } => change_operation(
            model,
            operation_id,
            *operation_kind,
            inputs.clone(),
            *blend_width,
        )?,
        Command::SetOutput { operation_id, .. } => set_output(model, operation_id)?,
        Command::ChooseRegion {
            point,
            id_base,
            sources,
            restrict_to_output,
            boolean,
            ..
        } => match boolean {
            Some(boolean) => {
                crate::tape::choose_region_as(model, *point, id_base, sources.as_deref(), boolean)?
            }
            None => choose_region(
                model,
                *point,
                id_base,
                sources.as_deref(),
                *restrict_to_output,
            )?,
        },
        Command::PickFaces { faces, id_base, .. } => pick_faces(model, faces, id_base)?,
        Command::TransformSources {
            references,
            translation,
            angle,
            scale,
            scale_axis,
            pivot,
            exact,
            ..
        } => transform_sources_along(
            model,
            references,
            *translation,
            *angle,
            *scale,
            *scale_axis,
            *pivot,
            *exact,
        )?,
        Command::SetArcSagitta {
            arc_id,
            sagitta,
            exact,
            ..
        } => set_arc_sagitta(model, arc_id, *sagitta, *exact)?,
        Command::SetBlends {
            corners,
            radius,
            id_base,
            exact,
            ..
        } => set_blends(model, corners, *radius, id_base, *exact)?,
        Command::OffsetCurves {
            sources,
            distance,
            both_sides,
            gap_fill,
            id_base,
            exact,
            ..
        } => crate::offsets::offset_curves(
            model,
            sources,
            *distance,
            *both_sides,
            *gap_fill,
            id_base,
            *exact,
        )?,
        Command::OffsetFaces {
            faces,
            distance,
            gap_fill,
            id_base,
            exact,
            ..
        } => crate::offsets::offset_faces(model, faces, *distance, *gap_fill, id_base, *exact)?,
        Command::OffsetVertices {
            points,
            distance,
            id_base,
            exact,
            ..
        } => crate::offsets::offset_vertices(model, points, *distance, id_base, *exact)?,
        Command::DeleteSources {
            points,
            sources,
            operations,
            ..
        } => crate::edits::delete_sources(model, points, sources, operations)?,
        Command::DuplicateSources {
            sources,
            operations,
            id_base,
            ..
        } => crate::edits::duplicate_sources(model, sources, operations, id_base)?,
        Command::FitDomain { .. } => {
            let outcome = fit_domain(model)?;
            if outcome.model == *model {
                // A drawing sends this per pointer move, and usually nothing grew.
                return Ok((workspace.clone(), outcome.created, outcome.report));
            }
            outcome
        }
        _ => unreachable!(),
    };
    match check {
        Check::Publication => validate_for_publication(&outcome.model)?,
        Check::Preview => validate_for_preview(&outcome.model)?,
    }
    Ok((
        workspace.with_sketch(outcome.model, false),
        outcome.created,
        outcome.report,
    ))
}

#[derive(Clone, Debug)]
pub struct CommandPreview {
    pub generation: u64,
    pub workspace: Option<Arc<Workspace>>,
    pub code: String,
    pub message: String,
    pub report: Option<SolveReport>,
    pub created: BTreeMap<String, String>,
    owner: u64,
    /// Checked only as a preview: the commit checks the sketches it changed in full.
    deferred: bool,
}
impl CommandPreview {
    pub fn valid(&self) -> bool {
        self.workspace.is_some() && self.code == "OK"
    }
}
static SESSION_OWNER: AtomicU64 = AtomicU64::new(1);
pub struct Eas3lSession {
    pub workspace: Arc<Workspace>,
    pub generation: u64,
    owner: u64,
    pending: Option<Arc<CommandPreview>>,
    history: Vec<Arc<Workspace>>,
    cursor: usize,
}
impl Eas3lSession {
    pub fn snapshot_identities(&self) -> BTreeSet<usize> {
        self.history
            .iter()
            .map(|value| Arc::as_ptr(value) as usize)
            .collect()
    }
    pub fn new(workspace: Arc<Workspace>) -> CommandResult<Self> {
        validate_workspace(&workspace)?;
        for model in &workspace.sketches {
            validate_for_publication(model)?;
        }
        Ok(Self {
            workspace: workspace.clone(),
            generation: 0,
            owner: SESSION_OWNER.fetch_add(1, Ordering::Relaxed),
            pending: None,
            history: vec![workspace],
            cursor: 0,
        })
    }
    pub fn from_json(text: &str) -> CommandResult<Self> {
        Self::new(Arc::new(crate::json::from_json(text)?))
    }
    pub fn preview_commands(&mut self, commands: &[Command]) -> Arc<CommandPreview> {
        self.generation += 1;
        let result = (|| {
            let mut next = (*self.workspace).clone();
            let mut created = BTreeMap::new();
            let mut report = None;
            for command in commands {
                let (candidate, ids, r) = apply_command_checked(&next, command, Check::Preview)?;
                next = candidate;
                created.extend(ids);
                if r.is_some() {
                    report = r;
                }
            }
            validate_workspace(&next)?;
            Ok::<_, CommandError>((next, created, report))
        })();
        self.record_preview(result, true)
    }
    /// Compatibility source snapshot admission; still validates in Rust.
    pub fn preview_workspace(&mut self, candidate: Arc<Workspace>) -> Arc<CommandPreview> {
        self.generation += 1;
        let result = (|| {
            validate_workspace(&candidate)?;
            for model in &candidate.sketches {
                if self.workspace.sketch(Some(model.id())) != Some(model) {
                    validate_for_publication(model)?;
                }
            }
            Ok::<_, CommandError>(((*candidate).clone(), BTreeMap::new(), None))
        })();
        self.record_preview(result, false)
    }
    fn record_preview(
        &mut self,
        result: CommandResult<(Workspace, BTreeMap<String, String>, Option<SolveReport>)>,
        deferred: bool,
    ) -> Arc<CommandPreview> {
        let preview = match result {
            Ok((candidate, created, report)) => CommandPreview {
                generation: self.generation,
                workspace: Some(if candidate == *self.workspace {
                    self.workspace.clone()
                } else {
                    Arc::new(candidate)
                }),
                code: "OK".into(),
                message: String::new(),
                report,
                created,
                owner: self.owner,
                deferred,
            },
            Err(error) => CommandPreview {
                generation: self.generation,
                workspace: None,
                code: error.error.code,
                message: error.error.message,
                report: error.report.map(|report| *report),
                created: BTreeMap::new(),
                owner: self.owner,
                deferred,
            },
        };
        let preview = Arc::new(preview);
        self.pending = Some(preview.clone());
        preview
    }
    pub fn commit(&mut self, preview: &Arc<CommandPreview>) -> CommandResult<Arc<Workspace>> {
        if self
            .pending
            .as_ref()
            .is_none_or(|pending| !Arc::ptr_eq(pending, preview))
            || preview.owner != self.owner
            || preview.generation != self.generation
        {
            return Err(reject(
                "STALE_PREVIEW",
                "preview was superseded, undone or cancelled",
            ));
        }
        if !preview.valid() {
            return Err(CommandError {
                error: SketchError::new(&preview.code, &preview.message),
                report: preview.report.clone().map(Box::new),
            });
        }
        let workspace = preview.workspace.as_ref().expect("valid preview");
        if preview.deferred {
            // The joins the preview left; it checked the rest of these very models. A refusal
            // here leaves the session as it was.
            for model in &workspace.sketches {
                if self.workspace.sketch(Some(model.id())) != Some(model) {
                    compile_every_operation(model)?;
                }
            }
        }
        if **workspace != *self.workspace {
            self.history.truncate(self.cursor + 1);
            self.history.push(workspace.clone());
            self.cursor += 1;
            self.workspace = workspace.clone();
        }
        self.cancel();
        Ok(self.workspace.clone())
    }
    pub fn cancel(&mut self) {
        self.generation += 1;
        self.pending = None;
    }
    pub fn activate(&mut self, sketch_id: Option<String>) -> CommandResult<()> {
        if sketch_id
            .as_ref()
            .is_some_and(|id| self.workspace.sketch(Some(id)).is_none())
        {
            return Err(reject("MISSING_SKETCH", "choose a saved sketch"));
        }
        let mut value = (*self.workspace).clone();
        value.active_sketch_id = sketch_id;
        self.workspace = Arc::new(value);
        self.history[self.cursor] = self.workspace.clone();
        self.cancel();
        Ok(())
    }
    pub fn undo(&mut self) -> Arc<Workspace> {
        if self.cursor > 0 {
            self.cursor -= 1;
            self.workspace = self.history[self.cursor].clone();
        }
        self.cancel();
        self.workspace.clone()
    }
    pub fn redo(&mut self) -> Arc<Workspace> {
        if self.cursor + 1 < self.history.len() {
            self.cursor += 1;
            self.workspace = self.history[self.cursor].clone();
        }
        self.cancel();
        self.workspace.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::SourceGeometry;
    use crate::interaction::DrawingSession;
    fn drawing(model: &Model, kind: DrawingKind, a: [f64; 2], b: [f64; 2]) -> DrawingIntent {
        let mut tool = DrawingSession::new(kind, Arc::new(model.document.clone()), &[]).unwrap();
        tool.confirm(Some(a), None).unwrap();
        tool.confirm(Some(b), None).unwrap().unwrap()
    }
    fn plate() -> Model {
        let m = create_sketch("plate", "Plate", None, None).unwrap();
        let intent = drawing(&m, DrawingKind::Rectangle, [-5., -3.], [5., 3.]);
        apply_drawing(&m, &intent, "rectangle", "UNION", None, &BTreeMap::new())
            .unwrap()
            .model
    }
    #[test]
    fn a_side_first_rectangle_is_built_turned_to_its_first_side() {
        use crate::interaction::DrawingMethod;
        let m = create_sketch("turned", "Turned", None, None).unwrap();
        let mut tool = DrawingSession::with_method(
            DrawingKind::Rectangle,
            Some(DrawingMethod::ThreePoints),
            Arc::new(m.document.clone()),
            &[],
        )
        .unwrap();
        tool.confirm(Some([0., 0.]), None).unwrap();
        tool.confirm(Some([4., 3.]), None).unwrap();
        let intent = tool.confirm(Some([-3., 4.]), None).unwrap().unwrap();
        let dimensions = BTreeMap::from([("width".to_string(), 5.0), ("height".to_string(), 5.0)]);
        let built = apply_drawing(&m, &intent, "turned", "UNION", None, &dimensions)
            .unwrap()
            .model;
        // The four corners: the side as drawn, then out to the cursor's side of it.
        let corners: Vec<[f64; 2]> = (0..4)
            .map(|i| {
                built
                    .document
                    .point(&format!("turned:p{i}"))
                    .unwrap()
                    .position
            })
            .collect();
        for (corner, expected) in corners
            .iter()
            .zip([[0., 0.], [4., 3.], [1., 7.], [-3., 4.]])
        {
            assert!(
                distance(*corner, expected) < 1e-9,
                "{corner:?} != {expected:?}"
            );
        }
        // Its sides stay square to the drawn one, and the typed sizes drive its first two.
        let angle = 3f64.atan2(4.);
        let square: Vec<_> = built
            .constraints
            .iter()
            .filter(|c| c.id.starts_with("turned:rectangle"))
            .collect();
        assert_eq!(square.len(), 4);
        assert!(square.iter().all(|c| (c.datum_angle - angle).abs() < 1e-12));
        assert!(built
            .constraints
            .iter()
            .any(|c| c.id == "turned:dimension:width" && c.value == Some(5.0)));
    }
    /// A plate with a circle cut from it and a second one beside it: four leaves, three joins.
    fn plate_with_circles(name: &str) -> Model {
        let mut m = create_sketch(name, "Plate", None, None).unwrap();
        let rectangle = drawing(&m, DrawingKind::Rectangle, [-30., -20.], [30., 20.]);
        m = apply_drawing(&m, &rectangle, "plate", "UNION", None, &BTreeMap::new())
            .unwrap()
            .model;
        for (id, centre, rim, kind) in [
            ("hole", [-10., 0.], [-4., 0.], "DIFFERENCE"),
            ("boss", [30., 0.], [37., 0.], "UNION"),
        ] {
            let circle = drawing(&m, DrawingKind::Circle, centre, rim);
            m = apply_drawing(&m, &circle, id, kind, None, &BTreeMap::new())
                .unwrap()
                .model;
        }
        m
    }
    #[test]
    fn a_publication_check_compiles_only_what_changed() {
        let m = plate_with_circles("remembered");
        let before = compiles();
        validate_for_publication(&m).unwrap();
        assert_eq!(compiles() - before, m.operations.len());
        let before = compiles();
        validate_for_publication(&m).unwrap();
        assert_eq!(compiles() - before, 0, "nothing changed");
        // Moving the second circle reaches only its own leaf and the join that takes it.
        let boss = m
            .document
            .points
            .iter()
            .find(|p| p.id.starts_with("boss"))
            .unwrap()
            .id
            .clone();
        let moved = transform_sources(&m, &[boss], [2.0, 1.0], 0.0, 1.0, [0.0, 0.0], false)
            .unwrap()
            .model;
        let before = compiles();
        validate_for_publication(&moved).unwrap();
        assert_eq!(compiles() - before, 2);
        // The same again compiles nothing.
        let before = compiles();
        validate_for_publication(&moved).unwrap();
        assert_eq!(compiles() - before, 0);
    }
    /// A rectangle a and a circle b joined, then c drawn as Separate: the join is no output.
    fn a_join_beside_the_output() -> Model {
        let mut m = create_sketch("deferred", "Deferred", None, None).unwrap();
        for (id, kind, first, second, operation) in [
            (
                "a",
                DrawingKind::Rectangle,
                [-40., -20.],
                [-10., 20.],
                "UNION",
            ),
            ("b", DrawingKind::Circle, [25., 0.], [35., 0.], "UNION"),
            (
                "c",
                DrawingKind::Rectangle,
                [20., -45.],
                [40., -30.],
                "SEPARATE",
            ),
        ] {
            let intent = drawing(&m, kind, first, second);
            m = apply_drawing(&m, &intent, id, operation, None, &BTreeMap::new())
                .unwrap()
                .model;
        }
        assert_eq!(m.output_id.as_deref(), Some("c:profile"));
        m
    }
    /// The circle onto a's top edge, 50 nm into it: between them a face of no supported area,
    /// which only the join of the two meets.
    fn into_a(m: &Model) -> Command {
        Command::TransformSources {
            sketch_id: m.id().into(),
            references: m
                .document
                .entities
                .iter()
                .filter(|entity| entity.id().starts_with("b:"))
                .map(|entity| entity.id().to_string())
                .collect(),
            translation: [-50.0, 30.0 - 5e-8],
            angle: 0.0,
            scale: 1.0,
            scale_axis: None,
            pivot: [0.0, 0.0],
            exact: false,
        }
    }
    #[test]
    fn a_preview_leaves_a_join_beside_the_output_to_the_commit() {
        let m = a_join_beside_the_output();
        let workspace = Arc::new(Workspace::default().with_sketch(m.clone(), true));
        // Checked in full, the move is refused at once.
        let refused = apply_command(&workspace, &into_a(&m)).unwrap_err();
        // A preview shows it: the output and every leaf compile.
        let mut session = Eas3lSession::new(workspace.clone()).unwrap();
        let preview = session.preview_commands(&[into_a(&m)]);
        assert!(preview.valid(), "{}", preview.message);
        // Its commit checks the rest, refuses as the full check did, and leaves the session as
        // it was.
        let on_commit = session.commit(&preview).unwrap_err();
        assert_eq!(on_commit.error.code, refused.error.code);
        assert!(Arc::ptr_eq(&session.workspace, &workspace));
    }
    #[test]
    fn a_preview_still_refuses_what_its_output_refuses() {
        let mut m = a_join_beside_the_output();
        // Make the join the output again.
        m = set_output(&m, "b:join").unwrap().model;
        let workspace = Arc::new(Workspace::default().with_sketch(m.clone(), true));
        let refused = apply_command(&workspace, &into_a(&m)).unwrap_err();
        let mut session = Eas3lSession::new(workspace).unwrap();
        let preview = session.preview_commands(&[into_a(&m)]);
        assert!(!preview.valid());
        assert_eq!(preview.code, refused.error.code);
    }
    #[test]
    fn a_preview_compiles_what_it_shows_and_its_commit_the_rest() {
        let m = a_join_beside_the_output();
        let workspace = Arc::new(Workspace::default().with_sketch(m.clone(), true));
        let mut session = Eas3lSession::new(workspace).unwrap();
        // The circle moves somewhere free.
        let away = Command::TransformSources {
            sketch_id: m.id().into(),
            references: vec!["b:circle".into()],
            translation: [1.25, -0.75],
            angle: 0.0,
            scale: 1.0,
            scale_axis: None,
            pivot: [0.0, 0.0],
            exact: false,
        };
        let before = compiles();
        let preview = session.preview_commands(&[away]);
        assert!(preview.valid(), "{}", preview.message);
        assert_eq!(
            compiles() - before,
            1,
            "the moved circle only: the output did not move"
        );
        let before = compiles();
        session.commit(&preview).unwrap();
        assert_eq!(compiles() - before, 1, "the join beside the output");
    }
    #[test]
    fn a_refusal_is_never_remembered() {
        let m = plate_with_circles("refused");
        // A ring with an edge missing: its leaf cannot compile.
        let mut broken = m.clone();
        let op = broken
            .operations
            .iter_mut()
            .find(|op| op.kind == OperationKind::Path)
            .unwrap();
        op.rings[0].pop();
        for _ in 0..2 {
            assert!(validate_for_publication(&broken).is_err());
        }
        validate_for_publication(&m).unwrap();
    }
    #[test]
    fn a_source_past_the_domain_has_material_only_once_the_domain_fits_it() {
        let m = plate();
        assert_eq!(
            fit_domain(&m).unwrap().model,
            m,
            "it fits: not even a revision"
        );
        // Blender's default view draws metres on a domain of millimetres.
        let intent = drawing(&m, DrawingKind::Rectangle, [200., 200.], [400., 300.]);
        let far = apply_drawing(&m, &intent, "far", "SEPARATE", None, &BTreeMap::new())
            .unwrap()
            .model;
        let far = set_output(&far, "far:profile").unwrap().model;
        let clipped = compile_profile(&far, None).unwrap();
        assert!(
            clipped.evaluate([300., 250.]).unwrap() > 0.0,
            "clipped away"
        );
        let fitted = fit_domain(&far).unwrap().model;
        assert_eq!(fitted.revision(), far.revision() + 1);
        let profile = compile_profile(&fitted, None).unwrap();
        assert!(
            profile.evaluate([300., 250.]).unwrap() < 0.0,
            "drawn is kept"
        );
        // Only the sides it passed move, by a quarter of the larger span: -100..400.
        let domain = &fitted.document.domain;
        assert_eq!(domain.minimum, [-100., -100.]);
        assert_eq!(domain.maximum, [525., 425.]);
        assert_eq!(fit_domain(&fitted).unwrap().model, fitted);
    }
    #[test]
    fn fit_domain_reaches_an_arc_where_it_bulges_past_its_points() {
        // Both ends inside the default domain of 100, the top of the arc past it.
        for side in [1.0_f64, -1.0] {
            let m = create_sketch("arc", "Arc", None, None).unwrap();
            let mut tool =
                DrawingSession::new(DrawingKind::Arc, Arc::new(m.document.clone()), &[]).unwrap();
            tool.confirm(Some([-90., 95. * side]), None).unwrap();
            tool.confirm(Some([90., 95. * side]), None).unwrap();
            let intent = tool
                .confirm(Some([0., 155. * side]), None)
                .unwrap()
                .unwrap();
            let drawn = apply_drawing(&m, &intent, "arc", "UNION", None, &BTreeMap::new())
                .unwrap()
                .model;
            let bulge = drawn
                .document
                .entities
                .iter()
                .find_map(
                    |entity| match source_geometry(&drawn.document, entity.id()) {
                        Ok(SourceGeometry::Arc(arc)) => Some(arc),
                        _ => None,
                    },
                )
                .expect("the arc");
            let reach = (bulge.center[1] + side * bulge.radius()).abs();
            assert!(reach > 100.0, "only its bulge passes the domain: {reach}");
            let domain = fit_domain(&drawn).unwrap().model.document.domain;
            let edge = if side > 0.0 {
                domain.maximum[1]
            } else {
                -domain.minimum[1]
            };
            assert!(edge > reach, "{edge} holds {reach}");
        }
    }
    #[test]
    fn a_fitted_drawing_is_one_preview_keeping_its_ids_and_its_report() {
        let m = plate();
        let mut session =
            Eas3lSession::new(Arc::new(Workspace::default().with_sketch(m.clone(), true))).unwrap();
        let before = session.workspace.clone();
        let intent = drawing(&m, DrawingKind::Circle, [300., 0.], [340., 0.]);
        let preview = session.preview_commands(&[
            Command::ApplyDrawing {
                sketch_id: "plate".into(),
                intent,
                id_base: "circle".into(),
                boolean: "UNION".into(),
                target_id: None,
                driving_dimensions: BTreeMap::from([("radius".into(), 40.)]),
                linear: false,
                side: "MIDDLE".into(),
            },
            Command::FitDomain {
                sketch_id: "plate".into(),
            },
        ]);
        assert!(preview.valid(), "{}", preview.message);
        assert_eq!(preview.created["operation"], "circle:join");
        assert!(preview.report.is_some(), "the drawing's solve report stays");
        let accepted = session.commit(&preview).unwrap();
        let model = accepted.sketch(Some("plate")).unwrap();
        assert_eq!(model.document.domain.maximum[0], 340. + 0.25 * 440.);
        assert_eq!(model.revision(), m.revision() + 2);
        assert_eq!(*session.undo(), *before, "one undo step");
        // Nothing to grow: the same workspace, so nothing was compiled again.
        let again = session.preview_commands(&[Command::FitDomain {
            sketch_id: "plate".into(),
        }]);
        assert!(Arc::ptr_eq(
            again.workspace.as_ref().unwrap(),
            &session.workspace
        ));
    }
    #[test]
    fn drawing_boolean_reorder_and_created_roles_preserve_sources() {
        let m = plate();
        let intent = drawing(&m, DrawingKind::Circle, [4., 0.], [8., 0.]);
        let out =
            apply_drawing(&m, &intent, "circle", "DIFFERENCE", None, &BTreeMap::new()).unwrap();
        assert_eq!(out.created["circle"], "circle:circle");
        assert_eq!(out.created["operation"], "circle:join");
        assert_eq!(out.model.document.entities.len(), 5);
        let profile = compile_profile(&out.model, None).unwrap();
        assert!(profile.evaluate([4., 0.]).unwrap() > 0.0);
        let changed = change_operation(
            &out.model,
            "circle:join",
            Some(OperationKind::Union),
            None,
            None,
        )
        .unwrap();
        assert_eq!(changed.model.document.points, out.model.document.points);
        assert!(
            compile_profile(&changed.model, None)
                .unwrap()
                .evaluate([4., 0.])
                .unwrap()
                < 0.0
        );
        assert_eq!(changed.model.revision(), out.model.revision() + 1);
    }
    #[test]
    fn rectangle_shared_points_transform_once_and_numeric_driving_dimensions_are_atomic() {
        let mut m = plate();
        let before = m.document.points.clone();
        let moved = transform_sources(
            &m,
            &["rectangle:edge0".into(), "rectangle:edge1".into()],
            [2., 3.],
            0.,
            1.,
            [0.; 2],
            false,
        )
        .unwrap();
        for p in &moved.model.document.points {
            let old = before.iter().find(|q| q.id == p.id).unwrap();
            let dx = p.position[0] - old.position[0];
            let dy = p.position[1] - old.position[1];
            assert!(dx.abs() <= 2.0 + 1e-6 && dy.abs() <= 3.0 + 1e-6);
        }
        m = create_sketch("dimension", "Dimension", None, None).unwrap();
        let intent = drawing(&m, DrawingKind::Rectangle, [0., 0.], [4., 3.]);
        let out = apply_drawing(
            &m,
            &intent,
            "rect",
            "UNION",
            None,
            &BTreeMap::from([("width".into(), 4.), ("height".into(), 3.)]),
        )
        .unwrap();
        assert_eq!(out.model.revision(), 1);
        assert_eq!(out.model.constraints.len(), 6);
        assert_eq!(out.created["edge0"], "rect:edge0");
        assert!(out.report.as_ref().unwrap().success());
    }
    #[test]
    fn preview_token_identity_history_and_failure_are_atomic() {
        let mut session = Eas3lSession::new(Arc::new(Workspace::default())).unwrap();
        let command = Command::CreateSketch {
            id: "plate".into(),
            name: "Plate".into(),
            plane: None,
            domain: None,
            activate: true,
        };
        let old = session.preview_commands(std::slice::from_ref(&command));
        let next = session.preview_commands(&[command]);
        assert_eq!(
            session.commit(&old).unwrap_err().error.code,
            "STALE_PREVIEW"
        );
        let forged = Arc::new((*next).clone());
        assert_eq!(
            session.commit(&forged).unwrap_err().error.code,
            "STALE_PREVIEW"
        );
        let accepted = session.commit(&next).unwrap();
        assert_eq!(accepted.sketches.len(), 1);
        let original = accepted.clone();
        let bad = session.preview_commands(&[Command::TransformSources {
            sketch_id: "plate".into(),
            references: vec!["missing".into()],
            translation: [1., 0.],
            angle: 0.,
            scale: 1.,
            scale_axis: None,
            pivot: [0.; 2],
            exact: false,
        }]);
        assert!(!bad.valid());
        assert!(session.commit(&bad).is_err());
        assert!(Arc::ptr_eq(&session.workspace, &original));
        assert!(session.undo().sketches.is_empty());
        assert!(Arc::ptr_eq(&session.redo(), &accepted));
        session.cancel();
        assert!(session.commit(&next).is_err());
    }
    #[test]
    fn stale_drawing_and_invalid_cycles_do_not_change_model() {
        let m = plate();
        let mut intent = drawing(&m, DrawingKind::Circle, [0., 0.], [1., 0.]);
        intent.observed_revision -= 1;
        assert_eq!(
            apply_drawing(&m, &intent, "circle", "UNION", None, &BTreeMap::new())
                .unwrap_err()
                .error
                .code,
            "STALE_PREVIEW"
        );
        let intent = drawing(&m, DrawingKind::Circle, [0., 0.], [1., 0.]);
        let out = apply_drawing(&m, &intent, "circle", "UNION", None, &BTreeMap::new()).unwrap();
        let original = out.model.clone();
        assert!(change_operation(
            &out.model,
            "circle:join",
            None,
            Some(vec!["circle:join".into(), "circle:profile".into()]),
            None
        )
        .is_err());
        assert_eq!(out.model, original);
    }
    #[test]
    fn no_op_commands_and_saved_geometry_validation() {
        let m = plate();
        let next = transform_sources(
            &m,
            &["rectangle:edge0".into()],
            [0.; 2],
            0.,
            1.,
            [0.; 2],
            false,
        )
        .unwrap();
        assert_eq!(next.model, m);
        let mut invalid = m.clone();
        invalid.constraints.push(Constraint {
            value: Some(100.0),
            ..Constraint::new(
                "bad-length",
                ConstraintKind::Length,
                vec!["rectangle:edge0".into()],
            )
        });
        let workspace = Workspace::default().with_sketch(invalid, true);
        assert!(Eas3lSession::new(Arc::new(workspace)).is_err());
    }
    fn positions(m: &Model) -> BTreeMap<String, [f64; 2]> {
        m.document
            .points
            .iter()
            .map(|p| (p.id.clone(), p.position))
            .collect()
    }
    fn entity_ids(m: &Model) -> Vec<String> {
        m.document
            .entities
            .iter()
            .map(|e| e.id().to_string())
            .collect()
    }
    /// Within the solver's own tolerance: a constrained sketch's points come back from a solve.
    fn close(a: [f64; 2], b: [f64; 2]) {
        assert!(
            (a[0] - b[0]).abs() < 1e-7 && (a[1] - b[1]).abs() < 1e-7,
            "{a:?} != {b:?}"
        );
    }
    #[test]
    fn an_axis_scale_stretches_along_its_axis_alone() {
        let m = plate();
        let (refs, before, pivot) = (entity_ids(&m), positions(&m), [1.0, 0.0]);
        // Drawing X, then the plane's Y given at another length.
        for (axis, stretched) in [([1.0, 0.0], 0), ([0.0, 3.0], 1)] {
            let out = transform_sources_along(&m, &refs, [0.; 2], 0., 2., Some(axis), pivot, true)
                .unwrap();
            for (id, p) in positions(&out.model) {
                let mut expected = before[&id];
                expected[stretched] =
                    pivot[stretched] + 2.0 * (expected[stretched] - pivot[stretched]);
                close(p, expected);
            }
            // The rectangle's own relations hold as they were: exact asked for all of it.
            assert!(out.report.unwrap().target_error < 1e-6);
        }
    }
    #[test]
    fn zero_along_an_axis_lines_points_up_and_circles_keep_their_radius() {
        let m = plate_with_circles("aligned");
        let circles: Vec<String> = m
            .document
            .entities
            .iter()
            .filter(|e| matches!(e, Entity::Circle { .. }))
            .map(|e| e.id().to_string())
            .collect();
        let out = transform_sources_along(
            &m,
            &circles,
            [0.; 2],
            0.,
            0.,
            Some([1., 0.]),
            [10., 0.],
            true,
        )
        .unwrap();
        for (before, after) in m.document.entities.iter().zip(&out.model.document.entities) {
            if let (
                Entity::Circle { center, radius, .. },
                Entity::Circle {
                    center: moved,
                    radius: kept,
                    ..
                },
            ) = (before, after)
            {
                assert_eq!(radius, kept);
                let (from, to) = (positions(&m)[center], positions(&out.model)[moved]);
                close(to, [10.0, from[1]]);
            }
        }
        // Zero, or less, is no uniform scale; less than zero is none along an axis either.
        let refuse = |scale: f64, axis: Option<[f64; 2]>| {
            transform_sources_along(&m, &circles, [0.; 2], 0., scale, axis, [0.; 2], false)
                .unwrap_err()
                .error
                .code
        };
        assert_eq!(refuse(0.0, None), "INVALID_SCALE");
        assert_eq!(refuse(-1.0, Some([1., 0.])), "INVALID_SCALE");
        assert_eq!(refuse(2.0, Some([0., 0.])), "INVALID_SCALE");
        assert_eq!(refuse(2.0, Some([f64::NAN, 1.])), "INVALID_POINT");
    }
    #[test]
    fn an_arc_keeps_its_bend_along_an_axis() {
        let m = create_sketch("bent", "Bent", None, None).unwrap();
        let mut tool =
            DrawingSession::new(DrawingKind::Arc, Arc::new(m.document.clone()), &[]).unwrap();
        tool.confirm(Some([-10., 0.]), None).unwrap();
        tool.confirm(Some([10., 0.]), None).unwrap();
        let intent = tool.confirm(Some([0., 4.]), None).unwrap().unwrap();
        let m = apply_drawing(&m, &intent, "arc", "UNION", None, &BTreeMap::new())
            .unwrap()
            .model;
        let id = m
            .document
            .entities
            .iter()
            .find(|e| matches!(e, Entity::Arc { .. }))
            .unwrap()
            .id()
            .to_string();
        let arc = |m: &Model| match source_geometry(&m.document, &id).unwrap() {
            SourceGeometry::Arc(arc) => arc,
            _ => unreachable!(),
        };
        let before = arc(&m);
        // Exact: a centre left where the stretch alone puts it is no arc, and would refuse.
        let out = transform_sources_along(
            &m,
            std::slice::from_ref(&id),
            [0.; 2],
            0.,
            2.,
            Some([1., 0.]),
            [0.; 2],
            true,
        )
        .unwrap();
        let after = arc(&out.model);
        close(after.start, [-20., 0.]);
        close(after.end, [20., 0.]);
        // The same turn on a chord twice as long: twice the radius, the centre twice as far.
        assert!((after.sweep() - before.sweep()).abs() < 1e-12);
        assert!((after.radius() - 2.0 * before.radius()).abs() < 1e-9);
        close(
            after.center,
            [2.0 * before.center[0], 2.0 * before.center[1]],
        );
    }
    #[test]
    fn a_uniform_scale_keeps_its_arithmetic() {
        // Circles alone take their targets with no solve, so every bit shows.
        let mut m = create_sketch("loose", "Loose", None, None).unwrap();
        for (id, centre, rim) in [
            ("a", [-7.25, 3.5], [-5., 3.5]),
            ("b", [6.125, -1.75], [9., -1.75]),
        ] {
            let circle = drawing(&m, DrawingKind::Circle, centre, rim);
            m = apply_drawing(&m, &circle, id, "UNION", None, &BTreeMap::new())
                .unwrap()
                .model;
        }
        assert!(m.constraints.is_empty());
        let (t, angle, scale, pivot) = ([1.5, -2.25], 0.3_f64, 1.7, [2.0, 1.0]);
        let out = transform_sources(&m, &entity_ids(&m), t, angle, scale, pivot, false).unwrap();
        let (c, s) = (angle.cos(), angle.sin());
        for (id, p) in positions(&m) {
            let (x, y) = (p[0] - pivot[0], p[1] - pivot[1]);
            assert_eq!(
                positions(&out.model)[&id],
                [
                    pivot[0] + t[0] + scale * (c * x - s * y),
                    pivot[1] + t[1] + scale * (s * x + c * y),
                ]
            );
        }
    }
    #[test]
    fn a_scale_axis_comes_over_the_wire_and_a_uniform_command_leaves_it_out() {
        let m = plate();
        let command: Command = serde_json::from_value(serde_json::json!({
            "kind": "TRANSFORM_SOURCES",
            "sketch_id": "plate",
            "references": entity_ids(&m),
            "scale": 0.5,
            "scale_axis": [0.0, 1.0],
        }))
        .unwrap();
        let workspace = Workspace::default().with_sketch(m.clone(), true);
        let (next, _, _) = apply_command(&workspace, &command).unwrap();
        let before = positions(&m);
        for (id, p) in positions(next.sketch(Some("plate")).unwrap()) {
            close(p, [before[&id][0], 0.5 * before[&id][1]]);
        }
        let uniform = serde_json::to_value(Command::TransformSources {
            sketch_id: "plate".into(),
            references: vec![],
            translation: [0.; 2],
            angle: 0.,
            scale: 2.,
            scale_axis: None,
            pivot: [0.; 2],
            exact: false,
        })
        .unwrap();
        assert!(uniform.get("scale_axis").is_none());
    }
    fn polygon(model: &Model, sides: u32, centre: [f64; 2], corner: [f64; 2]) -> DrawingIntent {
        let document = Arc::new(model.document.clone());
        let mut tool = DrawingSession::new(DrawingKind::Polygon, document, &[]).unwrap();
        tool.set_sides(sides).unwrap();
        tool.confirm(Some(centre), None).unwrap();
        tool.confirm(Some(corner), None).unwrap().unwrap()
    }
    #[test]
    fn a_polygon_is_one_closed_ring_of_lines_with_its_corners_on_a_circle() {
        let blank = create_sketch("hex", "Hex", None, None).unwrap();
        for sides in [3, 6, 7] {
            let intent = polygon(&blank, sides, [2., 1.], [7., 1.]);
            assert_eq!(intent.parameter("sides"), Some(f64::from(sides)));
            let out =
                apply_drawing(&blank, &intent, "hex", "UNION", None, &BTreeMap::new()).unwrap();
            let m = &out.model;
            let corners: Vec<_> = m
                .document
                .points
                .iter()
                .filter(|p| p.id.starts_with("hex:"))
                .collect();
            assert_eq!(corners.len(), sides as usize);
            // Counter-clockwise at equal turns from the clicked corner, on the radius.
            assert_eq!(corners[0].position, [7., 1.]);
            for (i, p) in corners.iter().enumerate() {
                assert_eq!(p.id, format!("hex:p{i}"));
                let turn = TAU * i as f64 / f64::from(sides);
                let expected = [2. + 5. * turn.cos(), 1. + 5. * turn.sin()];
                assert!(distance(p.position, expected) < 1e-12, "{sides}: {i}");
            }
            let lines: Vec<_> = m
                .document
                .entities
                .iter()
                .filter_map(|e| match e {
                    Entity::Line { id, start, end, .. } => Some((id, start, end)),
                    _ => None,
                })
                .collect();
            assert_eq!(lines.len(), sides as usize);
            for (i, (_, start, end)) in lines.iter().enumerate() {
                assert_eq!(**start, corners[i].id);
                assert_eq!(**end, corners[(i + 1) % corners.len()].id);
            }
            let ring = &m.operation("hex:profile").unwrap().rings;
            assert_eq!(ring.len(), 1);
            assert_eq!(ring[0].len(), sides as usize);
            // Nothing holds it regular: its lines are free, as if drawn one by one.
            assert!(m.constraints.is_empty());
            assert_eq!(out.created["start"], "hex:p0");
            let profile = compile_profile(m, None).unwrap();
            assert!(profile.evaluate([2., 1.]).unwrap() < 0.0);
            assert!(profile.evaluate([2., 6.5]).unwrap() > 0.0);
            assert!(profile.evaluate([6.9, 1.]).unwrap() < 0.0);
        }
    }
    #[test]
    fn a_polygon_shares_its_snapped_corner_and_refuses_a_bent_intent() {
        use crate::interaction::{SelectionRef, SnapCandidate, SnapKind};
        let m = plate();
        let corner = m.document.point("rectangle:p2").unwrap().clone();
        let mut tool =
            DrawingSession::new(DrawingKind::Polygon, Arc::new(m.document.clone()), &[]).unwrap();
        tool.set_sides(5).unwrap();
        tool.confirm(Some([0., 0.]), None).unwrap();
        let snap = SnapCandidate {
            kind: SnapKind::Point,
            position: corner.position,
            reference: SelectionRef::new("point", &corner.id, ""),
            distance_px: 0.0,
            document_id: m.document.id.clone(),
            revision: m.document.revision,
            point_id: Some(corner.id.clone()),
            relation: None,
            secondary_reference: None,
            branch_hint: None,
            solution: 0,
        };
        let intent = tool.confirm(None, Some(snap)).unwrap().unwrap();
        let out = apply_drawing(&m, &intent, "star", "UNION", None, &BTreeMap::new()).unwrap();
        // The plate's corner is the pentagon's first: one point, two shapes.
        assert_eq!(out.created["start"], corner.id);
        assert!(!out.model.document.points.iter().any(|p| p.id == "star:p0"));
        let points = out.model.document.points.len();
        assert_eq!(points, m.document.points.len() + 4);
        for (name, value) in [
            ("sides", 2.0),
            ("sides", 4.5),
            ("sides", 257.0),
            ("radius", 3.0),
        ] {
            let mut bent = intent.clone();
            for (key, v) in &mut bent.parameters {
                if key == name {
                    *v = value;
                }
            }
            let refused = apply_drawing(&m, &bent, "bent", "UNION", None, &BTreeMap::new());
            assert_eq!(
                refused.unwrap_err().error.code,
                "INVALID_GEOMETRY",
                "{name} {value}"
            );
        }
        // Its sizes are placement only: no dimension holds a polygon.
        let typed = BTreeMap::from([("radius".to_string(), 5.0)]);
        let refused = apply_drawing(&m, &intent, "typed", "UNION", None, &typed);
        assert_eq!(refused.unwrap_err().error.code, "UNSUPPORTED_DIMENSION");
        // On the ordered tape it is one closed path, as a rectangle is.
        let blank = create_sketch("tape", "Tape", None, None).unwrap();
        let intent = polygon(&blank, 5, [0., 0.], [3., 4.]);
        let out = crate::tape::apply(
            &blank,
            &intent,
            "pentagon",
            "UNION",
            "MIDDLE",
            &BTreeMap::new(),
        )
        .unwrap();
        let tape = out.model.tape.as_ref().unwrap();
        assert_eq!(tape.entries.len(), 1);
        assert_eq!(tape.entries[0].kind, "PATH");
        assert_eq!(tape.entries[0].source_ids.len(), 5);
        assert!(
            compile_profile(&out.model, None)
                .unwrap()
                .evaluate([0., 0.])
                .unwrap()
                < 0.0
        );
    }
}
