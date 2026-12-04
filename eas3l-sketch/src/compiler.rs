//! Solved source to checked native field programs and exposed analytic boundaries.
use crate::document::{holding, operation_order, validate_model};
use crate::regions::{closed_source_region, rebind_recipe};
use crate::topology::{build_arrangement, build_output_arrangement, region_from_cells};
use crate::{Result, SketchError};
use eas3l_model::sketch::{Document, Model, OperationKind, RegionRecipe};
use eas3l_sdf::field2::{
    Boolean2, BoundaryRegion, BoundarySpan, DistanceGuarantee, Instruction2, Op2, Program2, Span2,
    Vec2,
};
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct CompiledProfile {
    pub model: Arc<Model>,
    pub output_id: String,
    pub program: Arc<Program2>,
    pub fast_program: Arc<Program2>,
    pub region: Option<Arc<BoundaryRegion>>,
    /// `region` before the model's corner blends: the same region when none applies.
    pub sharp_region: Option<Arc<BoundaryRegion>>,
    pub source_ids: Vec<String>,
    pub bounds: Option<(Vec2, Vec2)>,
}
impl CompiledProfile {
    pub fn evaluate(&self, point: Vec2) -> Result<f64> {
        Ok(self.program.evaluate(point)?)
    }
    pub fn evaluate_fast(&self, point: Vec2) -> Result<f64> {
        Ok(self.fast_program.evaluate(point)?)
    }
    pub fn evaluate_many(&self, points: &[Vec2]) -> Result<Vec<f64>> {
        Ok(self.program.evaluate_many(points)?)
    }
    pub fn guarantee(&self) -> DistanceGuarantee {
        self.program.guarantee()
    }
    pub fn is_empty(&self) -> bool {
        self.region.as_ref().is_some_and(|r| r.is_empty())
    }
    /// This profile with every corner of its hard output rounded by `radius`, for a solid's Side
    /// Rounding (`blends::round_corners`). The sketch keeps its own outline: only what a solid is
    /// lifted from changes. A smooth output has no corners and comes back as it is, and so does
    /// an output with no corner that has room.
    pub fn with_rounded_corners(&self, radius: f64, axis_u: Option<f64>) -> Result<Self> {
        let Some(region) = &self.region else {
            crate::blends::validate_rounding(radius, axis_u)?;
            return Ok(self.clone());
        };
        let rounded = crate::blends::round_corners(region, radius, axis_u)?;
        if Arc::ptr_eq(&rounded, region) {
            return Ok(self.clone());
        }
        let mut profile = self.clone();
        profile.program = Arc::new(Program2::new(
            vec![Instruction2 {
                id: self.output_id.clone(),
                source_ids: self.source_ids.clone(),
                op: Op2::Boundary(rounded.clone()),
            }],
            0,
        )?);
        profile.bounds = region_bounds(&rounded)?;
        profile.region = Some(rounded);
        Ok(profile)
    }
}
fn boolean(kind: OperationKind) -> Result<Boolean2> {
    Ok(match kind {
        OperationKind::Union => Boolean2::Union,
        OperationKind::Intersection => Boolean2::Intersection,
        OperationKind::Difference => Boolean2::Difference,
        OperationKind::SmoothUnion => Boolean2::SmoothUnion,
        OperationKind::SmoothIntersection => Boolean2::SmoothIntersection,
        OperationKind::SmoothDifference => Boolean2::SmoothDifference,
        _ => {
            return Err(SketchError::new(
                "INVALID_OPERATION",
                "leaf operation cannot combine fields",
            ))
        }
    })
}
pub fn region_bounds(region: &BoundaryRegion) -> Result<Option<(Vec2, Vec2)>> {
    spans_bounds(region.boundary())
}
/// The box round `spans`, an arc's extreme points included.
pub fn spans_bounds<'a>(
    spans: impl Iterator<Item = &'a BoundarySpan>,
) -> Result<Option<(Vec2, Vec2)>> {
    let mut points = vec![];
    for span in spans {
        points.push(span.geometry.start());
        points.push(span.geometry.end());
        if let Span2::Arc(arc) = &span.geometry {
            let radius = (arc.start[0] - arc.center[0]).hypot(arc.start[1] - arc.center[1]);
            for angle in [
                0.0,
                std::f64::consts::FRAC_PI_2,
                std::f64::consts::PI,
                3.0 * std::f64::consts::FRAC_PI_2,
            ] {
                if arc.contains_angle(angle)? {
                    points.push([
                        arc.center[0] + radius * angle.cos(),
                        arc.center[1] + radius * angle.sin(),
                    ]);
                }
            }
        }
    }
    if points.is_empty() {
        return Ok(None);
    }
    let mut lo = points[0];
    let mut hi = lo;
    for p in points {
        for axis in 0..2 {
            lo[axis] = lo[axis].min(p[axis]);
            hi[axis] = hi[axis].max(p[axis]);
        }
    }
    Ok(Some((lo, hi)))
}
/// The cell `recipe` picks among `sources`. The domain clips what a sketch draws, not what a
/// region is: when curves carried past the domain, as a move carries them before the domain is
/// fitted to them, leave the recipe without its cell there, the cell is read in a domain that
/// holds them. The output is clipped by the document's own domain as ever.
fn picked_region(
    document: &Document,
    sources: &[String],
    recipe: &RegionRecipe,
) -> Result<Arc<BoundaryRegion>> {
    let read = |document: &Document| -> Result<Arc<BoundaryRegion>> {
        let local = build_arrangement(document, Some(sources))?;
        Ok(rebind_recipe(recipe, &local)?.region.clone())
    };
    let error = match read(document) {
        Ok(region) => return Ok(region),
        Err(error) => error,
    };
    // What a clipped boundary reads as: a cell with the domain's edge in it, cut in two, or
    // with a sliver left at the edge.
    if !matches!(
        error.code.as_str(),
        "RegionMissing" | "RegionAmbiguous" | "BelowTolerance"
    ) {
        return Err(error);
    }
    match holding(document, sources)? {
        Some(wider) => read(&wider),
        None => Err(error),
    }
}
pub fn compile_profile(model: &Model, output_id: Option<&str>) -> Result<CompiledProfile> {
    validate_model(model)?;
    let output = output_id
        .or(model.output_id.as_deref())
        .ok_or_else(|| SketchError::new("MISSING_OUTPUT", "sketch has no material output"))?;
    let ordered = operation_order(&model.operations, Some(output))?;
    let mut slots = BTreeMap::new();
    let mut instructions = vec![];
    let mut smooth = false;
    for key in &ordered {
        let op = model
            .operation(key)
            .ok_or_else(|| SketchError::new("MISSING_INPUT", "missing operation"))?;
        let source_ids = op.source_ids();
        // A stable tape output is a zero-width self union. Alias its existing slot;
        // there is no extra field instruction or evaluation in smooth programs.
        let tape_alias = model.tape.as_ref().is_some_and(|tape| {
            op.id == tape.output_id || tape.entries.iter().any(|entry| op.id == entry.join_id)
        });
        if tape_alias
            && op.kind == OperationKind::Union
            && op.inputs.len() == 2
            && op.inputs[0] == op.inputs[1]
        {
            let slot = *slots
                .get(&op.inputs[0])
                .ok_or_else(|| SketchError::new("MISSING_INPUT", "missing alias input"))?;
            slots.insert(op.id.clone(), slot);
            continue;
        }
        let raw = match op.kind {
            OperationKind::Circle => Op2::Boundary(Arc::new(closed_source_region(
                &model.document,
                std::slice::from_ref(&op.sources),
                &op.id,
            )?)),
            OperationKind::Path => Op2::Boundary(Arc::new(closed_source_region(
                &model.document,
                &op.rings,
                &op.id,
            )?)),
            OperationKind::Pick => {
                let recipe = op
                    .recipe
                    .as_ref()
                    .ok_or_else(|| SketchError::new("INVALID_RECIPE", "missing region recipe"))?;
                Op2::Boundary(picked_region(&model.document, &op.sources, recipe)?)
            }
            OperationKind::Left | OperationKind::Right => {
                Op2::Boundary(Arc::new(crate::tape::side_region(
                    &model.document,
                    &op.sources[0],
                    op.kind == OperationKind::Left,
                    &op.id,
                )?))
            }
            _ => {
                smooth |= op.kind.is_smooth() && op.blend_width > 0.0;
                Op2::Combine {
                    kind: boolean(op.kind)?,
                    a: *slots.get(&op.inputs[0]).ok_or_else(|| {
                        SketchError::new("MISSING_INPUT", "missing compiled input")
                    })?,
                    b: *slots.get(&op.inputs[1]).ok_or_else(|| {
                        SketchError::new("MISSING_INPUT", "missing compiled input")
                    })?,
                    width: op.blend_width,
                }
            }
        };
        slots.insert(op.id.clone(), instructions.len());
        instructions.push(Instruction2 {
            id: op.id.clone(),
            source_ids,
            op: raw,
        });
    }
    let output_slot = *slots
        .get(output)
        .ok_or_else(|| SketchError::new("MISSING_OUTPUT", "missing compiled output"))?;
    let raw_program = Program2::new(instructions.clone(), output_slot)?;
    let sources = raw_program.contributors().to_vec();
    let mut region = None;
    if !smooth {
        // A picked cell's boundary runs along its sources' supports. A closed ring's does not.
        let supported = instructions
            .iter()
            .filter(|instruction| {
                model.operation(&instruction.id).is_some_and(|op| {
                    matches!(
                        op.kind,
                        OperationKind::Pick | OperationKind::Left | OperationKind::Right
                    )
                })
            })
            .flat_map(|instruction| instruction.source_ids.iter().cloned())
            .collect();
        let arrangement = build_output_arrangement(&model.document, &sources, &supported)?;
        let mut kept = vec![];
        for cell in &arrangement.cells {
            if raw_program.evaluate(cell.witness)? < 0.0 {
                kept.push(cell);
            }
        }
        region = Some(Arc::new(region_from_cells(&arrangement, &kept, output)?));
    }
    let sharp_region = region.clone();
    if let (Some(sharp), false) = (&sharp_region, model.blends.is_empty()) {
        region = Some(crate::blends::apply(sharp, &model.blends)?.region);
    }
    let d = &model.document.domain;
    let domain_slot = instructions.len();
    let mut domain_id = format!("{output}:domain");
    while slots.contains_key(&domain_id) {
        domain_id.push('_');
    }
    instructions.push(Instruction2 {
        id: domain_id.clone(),
        source_ids: vec![],
        op: Op2::Box {
            center: [
                d.minimum[0] / 2.0 + d.maximum[0] / 2.0,
                d.minimum[1] / 2.0 + d.maximum[1] / 2.0,
            ],
            half_extents: [
                (d.maximum[0] - d.minimum[0]) / 2.0,
                (d.maximum[1] - d.minimum[1]) / 2.0,
            ],
        },
    });
    let mut clipped_id = format!("{output}:clipped");
    while slots.contains_key(&clipped_id) || clipped_id == domain_id {
        clipped_id.push('_');
    }
    instructions.push(Instruction2 {
        id: clipped_id,
        source_ids: sources.clone(),
        op: Op2::Combine {
            kind: Boolean2::Intersection,
            a: output_slot,
            b: domain_slot,
            width: 0.0,
        },
    });
    let fast_program = Arc::new(Program2::new(instructions, domain_slot + 1)?);
    let program = if let Some(boundary) = &region {
        Arc::new(Program2::new(
            vec![Instruction2 {
                id: output.into(),
                source_ids: sources.clone(),
                op: Op2::Boundary(boundary.clone()),
            }],
            0,
        )?)
    } else {
        fast_program.clone()
    };
    let bounds = if let Some(boundary) = &region {
        region_bounds(boundary)?
    } else {
        Some((d.minimum, d.maximum))
    };
    Ok(CompiledProfile {
        model: Arc::new(model.clone()),
        output_id: output.into(),
        program,
        fast_program,
        region,
        sharp_region,
        source_ids: sources,
        bounds,
    })
}

pub fn region_packet(region: &BoundaryRegion) -> serde_json::Value {
    serde_json::json!({"loops":region.loops.iter().map(|loop_|loop_.spans.iter().map(|span|{
        let geometry=match &span.geometry{
            Span2::Line(g)=>serde_json::json!({"kind":"LINE","start":g.start,"end":g.end}),
            Span2::Arc(g)=>serde_json::json!({"kind":"ARC","start":g.start,"end":g.end,"center":g.center,"clockwise":g.clockwise}),
        };
        serde_json::json!({"geometry":geometry,"source_id":span.source_id,"role":span.role,"parameter_start":span.parameter_start,"parameter_end":span.parameter_end})
    }).collect::<Vec<_>>()).collect::<Vec<_>>(),"fill_rule":"even_odd"})
}
pub fn profile_packet(profile: &CompiledProfile) -> Result<serde_json::Value> {
    let ordered = operation_order(&profile.model.operations, Some(&profile.output_id))?;
    let slots: BTreeMap<_, _> = ordered
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i))
        .collect();
    let mut instructions = vec![];
    for id in &ordered {
        let op = profile
            .model
            .operation(id)
            .ok_or_else(|| SketchError::new("MISSING_INPUT", "missing profile operation"))?;
        instructions.push(serde_json::json!({"id":op.id,"kind":op.kind,"inputs":op.inputs.iter().map(|key|slots[key.as_str()]).collect::<Vec<_>>(),"blend_width":op.blend_width}));
    }
    Ok(
        serde_json::json!({"format":"easel.profile","version":1,"units":"mm","sketch_id":profile.model.id(),"revision":profile.model.revision(),"output_id":profile.output_id,"guarantee":profile.guarantee(),"bounds":profile.bounds,"source_ids":profile.source_ids,"domain":profile.model.document.domain,"instructions":instructions,"exposed_region":profile.region.as_ref().map(|r|region_packet(r))}),
    )
}
