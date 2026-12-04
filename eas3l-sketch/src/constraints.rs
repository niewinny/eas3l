//! Typed reference and authored-datum validation, without a solver dependency.
use crate::{Result, SketchError};
use eas3l_model::sketch::{Constraint, ConstraintKind as K, ConstraintMode, Document, Entity};
use std::collections::BTreeSet;

fn reject(code: &str, message: impl Into<String>) -> SketchError {
    SketchError::new(code, message)
}

pub fn validate_constraint(c: &Constraint) -> Result<()> {
    if c.id.trim().is_empty() || c.references.iter().any(|id| id.trim().is_empty()) {
        return Err(reject(
            "INVALID_ID",
            "constraint references require nonempty string IDs",
        ));
    }
    if !c.kind.arity_valid(c.references.len()) {
        return Err(reject("INVALID_ARITY", "wrong constraint reference count"));
    }
    if !c.datum_angle.is_finite()
        || c.value.is_some_and(|x| !x.is_finite())
        || c.datum.iter().any(|x| !x.is_finite())
    {
        return Err(reject(
            "INVALID_NUMBER",
            "constraint parameters must be finite",
        ));
    }
    if c.mode == ConstraintMode::Reference && !c.kind.is_dimension() {
        return Err(reject(
            "INVALID_MODE",
            "only dimensions support reference mode",
        ));
    }
    if c.kind.is_dimension() {
        if c.mode == ConstraintMode::Driving && c.value.is_none() {
            return Err(reject("MISSING_VALUE", "driving dimensions need a value"));
        }
    } else if c.value.is_some() {
        return Err(reject(
            "UNEXPECTED_VALUE",
            "this relation has no scalar dimension",
        ));
    }
    if let Some(value) = c.value {
        if matches!(c.kind, K::Length | K::Radius | K::Diameter) && value <= 0.0 {
            return Err(reject(
                "INVALID_SIZE",
                "length, radius and diameter must be positive",
            ));
        }
        if c.kind == K::Distance && value < 0.0 {
            return Err(reject("INVALID_SIZE", "point distance cannot be negative"));
        }
        if c.kind == K::Angle && !(-std::f64::consts::PI..=std::f64::consts::PI).contains(&value) {
            return Err(reject(
                "INVALID_BRANCH",
                "oriented angle must be between -pi and pi",
            ));
        }
    }
    match c.kind {
        K::FixedPoint if c.datum.len() != 2 => {
            return Err(reject("INVALID_DATUM", "fixed point needs datum=(x,y)"))
        }
        K::Tangent
            if !c.datum.is_empty()
                && (c.datum.len() != 1 || ![-1.0, 1.0].contains(&c.datum[0])) =>
        {
            return Err(reject(
                "INVALID_DATUM",
                "arc tangency branch must be +1 or -1",
            ));
        }
        K::FixedPoint | K::Tangent => {}
        _ if !c.datum.is_empty() => {
            return Err(reject("INVALID_DATUM", "unexpected constraint datum"))
        }
        _ => {}
    }
    Ok(())
}

pub fn shared_tangent_point<'a>(document: &'a Document, c: &'a Constraint) -> Result<&'a str> {
    let ends = |entity: &'a Entity| match entity {
        Entity::Line { start, end, .. } | Entity::Arc { start, end, .. } => {
            Some([start.as_str(), end.as_str()])
        }
        _ => None,
    };
    let a = document
        .entity(&c.references[0])
        .ok_or_else(|| reject("INVALID_REFERENCE", "missing tangent entity"))?;
    let b = document
        .entity(&c.references[1])
        .ok_or_else(|| reject("INVALID_REFERENCE", "missing tangent entity"))?;
    let Some(a_ends) = ends(a) else {
        return Err(reject(
            "UNSUPPORTED_TANGENCY",
            "tangency requires line/arc or arc/arc with a shared endpoint",
        ));
    };
    let Some(b_ends) = ends(b) else {
        return Err(reject(
            "UNSUPPORTED_TANGENCY",
            "tangency requires line/arc or arc/arc with a shared endpoint",
        ));
    };
    if !matches!(a, Entity::Arc { .. }) && !matches!(b, Entity::Arc { .. }) {
        return Err(reject(
            "UNSUPPORTED_TANGENCY",
            "tangency requires line/arc or arc/arc with a shared endpoint",
        ));
    }
    let shared: BTreeSet<_> = a_ends
        .into_iter()
        .filter(|id| b_ends.contains(id))
        .collect();
    if let Some(point) = c.references.get(2) {
        if !shared.contains(point.as_str()) {
            return Err(reject(
                "MISSING_SHARED_ENDPOINT",
                "tangent point must be shared by both entities",
            ));
        }
        return Ok(point);
    }
    if shared.len() != 1 {
        return Err(reject(
            "AMBIGUOUS_TANGENCY",
            "select exactly one shared tangent endpoint",
        ));
    }
    Ok(*shared.first().expect("one shared endpoint"))
}

pub fn validate_constraints(document: &Document, constraints: &[Constraint]) -> Result<()> {
    let mut ids = BTreeSet::new();
    for c in constraints {
        validate_constraint(c)?;
        if !ids.insert(&c.id) {
            return Err(reject("DUPLICATE_ID", "duplicate constraint ID"));
        }
        for reference in &c.references {
            if document.point(reference).is_none() && document.entity(reference).is_none() {
                return Err(reject(
                    "MISSING_REFERENCE",
                    format!("missing source {reference:?}"),
                ));
            }
        }
        let require = |id: &str, kind: &str| -> Result<()> {
            let entity = document.entity(id);
            let valid = match kind {
                "point" => document.point(id).is_some(),
                "line" => matches!(entity, Some(Entity::Line { .. })),
                "round" => matches!(entity, Some(Entity::Circle { .. } | Entity::Arc { .. })),
                "arc" => matches!(entity, Some(Entity::Arc { .. })),
                _ => entity.is_some(),
            };
            if valid {
                Ok(())
            } else {
                Err(reject(
                    "INVALID_REFERENCE",
                    format!("{id:?} must reference a {kind}"),
                ))
            }
        };
        let r = &c.references;
        match c.kind {
            K::FixedPoint
            | K::Coincident
            | K::Distance
            | K::HorizontalDistance
            | K::VerticalDistance => {
                for id in r {
                    require(id, "point")?;
                }
            }
            K::Horizontal | K::Vertical => {
                for id in r {
                    require(id, if r.len() == 1 { "line" } else { "point" })?;
                }
            }
            K::Parallel
            | K::Perpendicular
            | K::Collinear
            | K::EqualLength
            | K::Length
            | K::Angle => {
                for id in r {
                    require(id, "line")?;
                }
            }
            K::PointOnLine | K::PointOnSegment => {
                require(&r[0], "point")?;
                require(&r[1], "line")?;
            }
            K::PointOnCircle | K::PointOnArc => {
                require(&r[0], "point")?;
                require(
                    &r[1],
                    if c.kind == K::PointOnArc {
                        "arc"
                    } else {
                        "round"
                    },
                )?;
            }
            K::Radius | K::Diameter | K::EqualRadius | K::Concentric => {
                for id in r {
                    require(id, "round")?;
                }
            }
            K::Midpoint => {
                require(&r[0], "point")?;
                for id in &r[1..] {
                    require(id, if r.len() == 2 { "line" } else { "point" })?;
                }
            }
            K::SignedOffset => {
                require(
                    &r[0],
                    if document.point(&r[0]).is_some() {
                        "point"
                    } else {
                        "line"
                    },
                )?;
                require(&r[1], "line")?;
            }
            K::Tangent => {
                require(&r[0], "entity")?;
                require(&r[1], "entity")?;
                shared_tangent_point(document, c)?;
                if r.len() == 3 {
                    require(&r[2], "point")?;
                }
            }
        }
    }
    Ok(())
}
