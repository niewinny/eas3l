//! Text construction policies. The intrinsic source uses its packed profile's
//! support; a host may explicitly request stored-f32 fitting bounds and floors.
use super::{finite, invalid, Result, SourceBounds, TextBoundsPolicy, TextContour, Vec2};
use serde::Serialize;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TextBounds {
    /// Bounds after the explicitly selected storage boundary.
    pub bounds: Option<SourceBounds>,
    /// The same calculation before a final stored-f32 property assignment.
    pub computed_bounds: Option<SourceBounds>,
    pub raw_bounds: Option<(Vec2, Vec2)>,
    pub effective_depth: f64,
    pub empty: bool,
}

pub fn validate_bounds(bounds: SourceBounds) -> Result<()> {
    finite(bounds.center.into_iter().chain(bounds.half_extents))?;
    if bounds.half_extents.iter().any(|value| *value < 0.0) {
        return Err(invalid(
            "authoring bounds cannot have negative half extents",
        ));
    }
    finite(
        bounds
            .center
            .into_iter()
            .chain(bounds.half_extents)
            .map(|value| f64::from(value as f32)),
    )
}

/// Own and validate one complete contour collection. A storage policy applies
/// to the geometry as well as its bounds, instead of bounding different points.
pub fn contours(input: &[TextContour], storage_f32: bool) -> Result<Vec<TextContour>> {
    let count = input.iter().try_fold(0usize, |count, contour| {
        count.checked_add(contour.segments.len())
    });
    if input.len() > 65536 || count.is_none_or(|count| count > 65536) {
        return Err(super::capacity("Text input exceeds 65536 source segments"));
    }
    let mut output = input.to_vec();
    for coordinate in output
        .iter_mut()
        .flat_map(|contour| &mut contour.segments)
        .flatten()
        .flatten()
    {
        finite([*coordinate])?;
        if storage_f32 {
            *coordinate = f64::from(*coordinate as f32);
            finite([*coordinate])?;
        }
    }
    Ok(output)
}

/// Bounds calculation for text extruded forward from its input plane, for an
/// already validated and storage-normalized collection. All editor-unit
/// padding/floors are explicit. Empty input returns no bounds. Source resolution
/// additionally proves these bounds contain the fitted profile; a too-small
/// custom policy is refused before it can be published.
pub(super) fn bounds_from_contours(
    contours: &[TextContour],
    depth: f64,
    policy: TextBoundsPolicy,
) -> Result<TextBounds> {
    finite([
        depth,
        policy.absolute_padding,
        policy.relative_padding,
        policy.minimum_depth,
        policy.minimum_half_extent,
    ])?;
    if [
        policy.absolute_padding,
        policy.relative_padding,
        policy.minimum_depth,
        policy.minimum_half_extent,
    ]
    .iter()
    .any(|value| *value < 0.0)
        || (depth < 0.0 && policy.minimum_depth == 0.0)
    {
        return Err(invalid(
            "Text bounds padding and floors must be nonnegative",
        ));
    }
    let segments = contours
        .iter()
        .flat_map(|contour| &contour.segments)
        .map(|segment| segment.map(|point| [point[0], point[1], 0.0]))
        .collect::<Vec<_>>();
    let raw = if policy.storage_f32 {
        super::math::curve_bounds_storage_f32(&segments)?
    } else {
        super::math::curve_bounds(&segments)
    };
    let effective_depth = depth.max(policy.minimum_depth);
    let computed_bounds = raw.map(|(lo, hi)| {
        let ex = hi[0] - lo[0];
        let ey = hi[1] - lo[1];
        // The declared host contract uses this expression order after f32
        // extrema have been widened, followed by one RNA property store.
        let padding = policy
            .absolute_padding
            .max(policy.relative_padding * (ex * ex + ey * ey).sqrt());
        SourceBounds {
            center: [
                (lo[0] + hi[0]) * 0.5,
                (lo[1] + hi[1]) * 0.5,
                effective_depth * 0.5,
            ],
            half_extents: [
                (ex * 0.5 + padding).max(policy.minimum_half_extent),
                (ey * 0.5 + padding).max(policy.minimum_half_extent),
                (effective_depth * 0.5).max(policy.minimum_half_extent),
            ],
        }
    });
    if let Some(bounds) = computed_bounds {
        finite(bounds.center.into_iter().chain(bounds.half_extents))?;
    }
    let bounds = computed_bounds.map(|bounds| {
        if policy.storage_f32 {
            SourceBounds {
                center: bounds.center.map(|value| f64::from(value as f32)),
                half_extents: bounds.half_extents.map(|value| f64::from(value as f32)),
            }
        } else {
            bounds
        }
    });
    if let Some(bounds) = bounds {
        finite(bounds.center.into_iter().chain(bounds.half_extents))?;
    }
    Ok(TextBounds {
        bounds,
        computed_bounds,
        raw_bounds: raw.map(|(lo, hi)| ([lo[0], lo[1]], [hi[0], hi[1]])),
        effective_depth,
        empty: raw.is_none(),
    })
}

/// Conservative XY reach from the existing checked TEXT contour headers.
/// Those headers enclose every fitted arc/face candidate, including the f32
/// packing slack. Keep the primitive's center unchanged so no repack is needed.
pub(super) fn packed_reach(rows: &[[f32; 4]]) -> Result<Option<Vec2>> {
    if rows.is_empty() {
        return Ok(None);
    }
    let mut reach = [0.0f64; 2];
    let mut cursor = 0usize;
    while cursor < rows.len() {
        let [count, x, y, radius] = rows[cursor];
        finite([count, x, y, radius].map(f64::from))?;
        if count < 3.0 || count.fract() != 0.0 || radius <= 0.0 {
            return Err(invalid("Text profile has no conservative packed support"));
        }
        let next = (count as usize)
            .checked_mul(3)
            .and_then(|count| count.checked_add(1))
            .and_then(|count| cursor.checked_add(count))
            .filter(|next| *next <= rows.len())
            .ok_or_else(|| invalid("Text profile has incomplete contour rows"))?;
        reach[0] = reach[0].max(f64::from(x).abs() + f64::from(radius));
        reach[1] = reach[1].max(f64::from(y).abs() + f64::from(radius));
        cursor = next;
    }
    finite(reach)?;
    Ok(Some(reach))
}

/// Prove a caller-selected TextFromPlane box against the same packed
/// tangent/vertex triangles used by the compiler's contour-header certificate.
/// This is tighter than using its bounding circle: ordinary glyph boxes keep
/// their declared padding. Every line and circular fillet lies in its triangle.
pub(super) fn prove_plane_bounds(rows: &[[f32; 4]], half: [f32; 3]) -> Result<()> {
    let mut reach = [0.0f64; 2];
    let mut cursor = 0usize;
    while cursor < rows.len() {
        let count = rows[cursor][0] as usize;
        let next = count
            .checked_mul(3)
            .and_then(|count| count.checked_add(1))
            .and_then(|count| cursor.checked_add(count))
            .filter(|next| *next <= rows.len())
            .ok_or_else(|| invalid("Text profile has incomplete contour rows"))?;
        for index in 0..count {
            let base = cursor + 1 + 3 * index;
            let tangent = rows[base].map(f64::from);
            let circle = rows[base + 1].map(f64::from);
            let wedge = rows[base + 2].map(f64::from);
            if wedge[3] > 2.5 {
                return Err(invalid("Text support proof requires line/circular corners"));
            }
            let mut points = [[tangent[0], tangent[1]], [tangent[2], tangent[3]], [0.0; 2]];
            let point_count = if wedge[3] > 0.5 {
                if wedge[2] <= 0.0 {
                    return Err(invalid(
                        "Text support proof requires a finite corner vertex",
                    ));
                }
                let distance = circle[2] / wedge[2];
                points[2] = [
                    circle[0] + wedge[0] * distance,
                    circle[1] + wedge[1] * distance,
                ];
                3
            } else {
                2
            };
            for point in &points[..point_count] {
                finite(*point)?;
                for axis in 0..2 {
                    reach[axis] = reach[axis].max(point[axis].abs());
                }
            }
        }
        cursor = next;
    }
    if (0..2).any(|axis| reach[axis] > f64::from(half[axis])) {
        return Err(super::ModelingError::new(
            "INSUFFICIENT_TEXT_BOUNDS",
            "TextFromPlane bounds policy does not contain the complete fitted profile; increase its explicit padding or use intrinsic Text",
        ));
    }
    Ok(())
}
