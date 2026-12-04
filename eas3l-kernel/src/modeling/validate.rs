use super::*;
use nalgebra::Matrix4 as Mat4;
use std::collections::BTreeMap;

#[derive(Debug)]
pub(super) struct Graph {
    pub indices: BTreeMap<String, usize>,
    pub root: usize,
    pub sources: BTreeMap<usize, std::sync::Arc<super::sources::ResolvedSource>>,
}

pub(super) fn number(value: f64, label: &str) -> Result<f32> {
    let narrow = value as f32;
    if !value.is_finite() || !narrow.is_finite() {
        return Err(ModelingError::new(
            "NUMBER_RANGE",
            format!("{label} must be finite and representable as f32"),
        ));
    }
    Ok(narrow)
}
fn nonnegative(value: f64, label: &str) -> Result<()> {
    number(value, label)?;
    if value < 0.0 {
        return Err(ModelingError::new(
            "INVALID_PARAMETER",
            format!("{label} must be nonnegative"),
        ));
    }
    Ok(())
}
fn positive(value: f64, label: &str) -> Result<()> {
    if number(value, label)? <= 0.0 {
        return Err(ModelingError::new(
            "INVALID_DIMENSIONS",
            format!("{label} must be positive in f32"),
        ));
    }
    Ok(())
}
pub(super) fn matrix(value: &Matrix4, rigid: bool) -> Result<()> {
    if value.iter().any(|v| !v.is_finite()) {
        return Err(ModelingError::new(
            "INVALID_TRANSFORM",
            "matrix must be finite",
        ));
    }
    let tolerance = eas3l_schema::limits::AFFINE_BOTTOM_ROW_TOLERANCE;
    if value[3].abs() > tolerance
        || value[7].abs() > tolerance
        || value[11].abs() > tolerance
        || (value[15] - 1.0).abs() > tolerance
    {
        return Err(ModelingError::new(
            "INVALID_TRANSFORM",
            "matrix must be affine and column-major",
        ));
    }
    let inverse = Mat4::from_column_slice(value)
        .try_inverse()
        .ok_or_else(|| ModelingError::new("INVALID_TRANSFORM", "matrix must be invertible"))?;
    for v in inverse.as_slice() {
        number(*v, "inverse matrix")?;
    }
    let narrowed = inverse.map(|v| f64::from(v as f32));
    if narrowed.try_inverse().is_none() {
        return Err(ModelingError::new(
            "INVALID_TRANSFORM",
            "matrix inverse loses invertibility in the existing f32 field representation",
        ));
    }
    let linear = Mat4::from_column_slice(value)
        .fixed_view::<3, 3>(0, 0)
        .into_owned();
    let inverse_linear = narrowed.fixed_view::<3, 3>(0, 0).into_owned();
    let identity = nalgebra::Matrix3::identity();
    if (linear * inverse_linear - identity)
        .iter()
        .chain((inverse_linear * linear - identity).iter())
        .any(|v| !v.is_finite() || v.abs() > 64.0 * f64::from(f32::EPSILON))
    {
        return Err(ModelingError::new(
            "INVALID_TRANSFORM",
            "matrix inverse is unstable in the existing f32 field representation",
        ));
    }
    if rigid {
        eas3l_compile::frame::WorldTransform::from_world_matrix(value)
            .map_err(|e| ModelingError::new("UNSUPPORTED_TRANSFORM", e.to_string()))?;
    }
    Ok(())
}
pub(super) fn dimensions(value: &PrimitiveSpec) -> Result<[f64; 3]> {
    let half = match (value.half_extents, value.size, value.radius, value.height) {
        (Some(half), None, None, None) => half,
        (None, Some(size), None, None) => size.map(|v| v / 2.0),
        (None, None, Some(radius), None) if value.kind == AnalyticKind::Sphere => [radius; 3],
        (None, None, Some(radius), Some(height)) if value.kind == AnalyticKind::Cylinder => [radius, radius, height / 2.0],
        _ => return Err(ModelingError::new("INVALID_DIMENSIONS", "supply exactly one dimensional mode: half_extents, size, sphere radius, or cylinder radius and height")),
    };
    for v in half {
        positive(v, "half extent")?;
    }
    Ok(half)
}
fn primitive(value: &PrimitiveSpec) -> Result<()> {
    let half = dimensions(value)?;
    if value.kind == AnalyticKind::Capsule && half[2] < half[0].min(half[1]) {
        return Err(ModelingError::new(
            "INVALID_DIMENSIONS",
            "capsule half-height must be at least its radius min(half_extents.x, half_extents.y)",
        ));
    }
    if matches!(value.kind, AnalyticKind::Cone | AnalyticKind::Trapezoid)
        && !(0.0..=1.0).contains(&value.shape_param)
    {
        return Err(ModelingError::new(
            "INVALID_DIMENSIONS",
            "cone and trapezoid cap ratios must be in 0..=1",
        ));
    }
    matrix(&value.matrix, false)?;
    for (label, v) in [
        ("rounding", value.rounding),
        ("profile", value.profile),
        ("chamfer_smooth", value.chamfer_smooth),
        ("shape_param", value.shape_param),
        ("bevel", value.bevel),
        ("bevel_profile", value.bevel_profile),
        ("bevel_chamfer_smooth", value.bevel_chamfer_smooth),
    ] {
        nonnegative(v, label)?;
    }
    number(value.taper, "taper")?;
    Ok(())
}
fn join(blend: f64, profile: f64, smooth: f64) -> Result<()> {
    nonnegative(blend, "blend")?;
    nonnegative(profile, "profile")?;
    nonnegative(smooth, "smooth")
}
fn modifier(value: &ModifierSpec) -> Result<()> {
    match value {
        ModifierSpec::Solidify { thickness } => positive(*thickness, "thickness")?,
        ModifierSpec::Mirror {
            axes,
            flipped,
            blend,
            frame,
        } => {
            matrix(frame, true)?;
            nonnegative(*blend, "mirror blend")?;
            if !axes.iter().any(|v| *v)
                || flipped.iter().zip(axes).any(|(flip, axis)| *flip && !*axis)
            {
                return Err(ModelingError::new(
                    "INVALID_MODIFIER",
                    "mirror needs an enabled axis and flips only on enabled axes",
                ));
            }
        }
        ModifierSpec::Array {
            count,
            offset,
            blend,
        } => {
            if *count == 0 {
                return Err(ModelingError::new(
                    "INVALID_MODIFIER",
                    "array count must be positive and includes the original copy",
                ));
            }
            if i32::try_from(*count).is_err() {
                return Err(ModelingError::new(
                    "CAPACITY",
                    "array count exceeds the field descriptor range",
                ));
            }
            nonnegative(*blend, "array blend")?;
            let mut nonzero = false;
            for v in offset {
                nonzero |= number(*v, "array offset")? != 0.0;
            }
            if !nonzero {
                return Err(ModelingError::new(
                    "INVALID_MODIFIER",
                    "array offset must be nonzero",
                ));
            }
        }
        ModifierSpec::Twist {
            strength, frame, ..
        } => {
            number(*strength, "twist strength")?;
            matrix(frame, true)?;
        }
        ModifierSpec::Bend {
            strength,
            limits,
            frame,
            ..
        } => {
            number(*strength, "bend strength")?;
            matrix(frame, true)?;
            if let Some([lo, hi]) = limits {
                number(*lo, "bend lower limit")?;
                number(*hi, "bend upper limit")?;
                if lo > hi {
                    return Err(ModelingError::new(
                        "INVALID_MODIFIER",
                        "bend limits must be ordered",
                    ));
                }
            }
        }
        ModifierSpec::Taper { amount, frame, .. } => {
            number(*amount, "taper amount")?;
            matrix(frame, true)?;
            if !(-1.0..=0.99).contains(amount) {
                return Err(ModelingError::new(
                    "INVALID_MODIFIER",
                    "taper amount must be in -1..=0.99",
                ));
            }
        }
        ModifierSpec::Bisect {
            frame,
            blend,
            profile,
            smooth,
        } => {
            matrix(frame, true)?;
            join(*blend, *profile, *smooth)?;
        }
        ModifierSpec::Revolve { radius, frame, .. } => {
            nonnegative(*radius, "revolve radius")?;
            matrix(frame, true)?;
        }
        ModifierSpec::Infill {
            cell_size,
            wall,
            shell,
            offset,
            frame,
            ..
        } => {
            matrix(frame, true)?;
            for v in cell_size {
                positive(*v, "infill cell size")?;
                number(std::f64::consts::TAU / v, "infill frequency")?;
            }
            nonnegative(*wall, "infill wall")?;
            nonnegative(*shell, "infill shell")?;
            number(*offset, "infill offset")?;
        }
    }
    Ok(())
}

#[derive(Copy, Clone, Default)]
struct Size {
    depth: usize,
    expanded: usize,
    prims: usize,
    modifiers: usize,
}
pub(super) fn validate(description: &ShapeDescription) -> Result<Graph> {
    validate_with_assets(description, &super::sources::SourceAssets::default())
}
pub(super) fn validate_with_assets(
    description: &ShapeDescription,
    assets: &super::sources::SourceAssets,
) -> Result<Graph> {
    if description.version != MODELING_DESCRIPTION_VERSION {
        return Err(ModelingError::new(
            "UNSUPPORTED_VERSION",
            "unsupported modeling description version",
        ));
    }
    if description.nodes.len() > MAX_DESCRIPTION_NODES {
        return Err(ModelingError::new(
            "CAPACITY",
            "modeling description node capacity exceeded",
        ));
    }
    let mut indices = BTreeMap::new();
    let mut sources = BTreeMap::new();
    for (i, node) in description.nodes.iter().enumerate() {
        if node.id.trim().is_empty() || node.id.len() > 1024 {
            return Err(ModelingError::new(
                "INVALID_ID",
                "node IDs must be nonempty strings up to 1024 bytes",
            ));
        }
        if indices.insert(node.id.clone(), i).is_some() {
            return Err(ModelingError::new(
                "DUPLICATE_ID",
                format!("duplicate modeling node {:?}", node.id),
            ));
        }
        match &node.op {
            Operation::Source { source } => {
                sources.insert(
                    i,
                    super::sources::resolve_source_with_assets(source, assets)?,
                );
            }
            Operation::Primitive { primitive: p } => primitive(p)?,
            Operation::Boolean {
                operation,
                blend,
                profile,
                smooth,
                ..
            } => {
                join(*blend, *profile, *smooth)?;
                if !operation.smooth() && (*blend != 0.0 || *profile != 0.0 || *smooth != 0.0) {
                    return Err(ModelingError::new(
                        "INVALID_PARAMETER",
                        "hard boolean join controls must be zero",
                    ));
                }
            }
            Operation::Modifier { modifier: m, .. } => modifier(m)?,
            Operation::Transform { matrix: m, .. } => matrix(m, true)?,
        }
    }
    let root = *indices
        .get(&description.output_id)
        .ok_or_else(|| ModelingError::new("MISSING_OUTPUT", "modeling output node is missing"))?;
    for node in &description.nodes {
        for input in node.op.inputs() {
            if !indices.contains_key(input) {
                return Err(ModelingError::new(
                    "MISSING_INPUT",
                    format!("node {:?} references missing input {input:?}", node.id),
                ));
            }
        }
    }
    let mut states = vec![0u8; description.nodes.len()];
    let mut sizes = vec![Size::default(); description.nodes.len()];
    for start in 0..description.nodes.len() {
        let mut stack = vec![(start, false)];
        while let Some((i, exit)) = stack.pop() {
            if exit {
                let node = &description.nodes[i];
                let children = node
                    .op
                    .inputs()
                    .iter()
                    .map(|key| sizes[indices[*key]])
                    .collect::<Vec<_>>();
                let mut size = Size {
                    depth: 1,
                    expanded: 1,
                    prims: 0,
                    modifiers: 0,
                };
                for child in &children {
                    size.depth = size.depth.max(child.depth.saturating_add(1));
                    size.expanded = size.expanded.saturating_add(child.expanded);
                    size.prims = size.prims.saturating_add(child.prims);
                    size.modifiers = size.modifiers.saturating_add(child.modifiers);
                }
                match &node.op {
                    Operation::Primitive { .. } => size.prims = 1,
                    Operation::Source { .. } => {
                        size.prims = 1;
                        size.modifiers = sources[&i].modifiers.len();
                    }
                    Operation::Boolean { .. } | Operation::Modifier { .. } => {
                        size.modifiers = size.modifiers.saturating_add(1)
                    }
                    _ => {}
                }
                if size.depth > MAX_DESCRIPTION_DEPTH
                    || size.prims > eas3l_schema::limits::MAX_PRIMITIVES
                    || size.modifiers > eas3l_schema::limits::MAX_MODIFIERS
                    || size.expanded > MAX_EXPANDED_NODES
                {
                    return Err(ModelingError::new(
                        "CAPACITY",
                        "modeling graph depth or expanded primitive/modifier/node capacity exceeded",
                    ));
                }
                sizes[i] = size;
                states[i] = 2;
                continue;
            }
            if states[i] == 2 {
                continue;
            }
            if states[i] == 1 {
                return Err(ModelingError::new(
                    "CYCLE",
                    format!("modeling cycle reaches {:?}", description.nodes[i].id),
                ));
            }
            states[i] = 1;
            stack.push((i, true));
            for input in description.nodes[i].op.inputs().into_iter().rev() {
                stack.push((indices[input], false));
            }
        }
    }
    Ok(Graph {
        indices,
        root,
        sources,
    })
}
