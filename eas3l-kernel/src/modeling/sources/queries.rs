use super::math::*;
use super::*;
use serde_json::{json, Value};
pub fn smooth_points(path: &PathSpec) -> usize {
    let mut count = if path.smooths_enabled {
        path.smooths.iter().filter(|v| **v > 0.0).count()
    } else {
        0
    };
    if path.profiles_enabled {
        count += path
            .profiles
            .iter()
            .filter(|p| eas3l_sdf::profiles::is_custom_profile(f64::from(**p)))
            .map(|p| custom_profile_pieces(*p) - 2)
            .sum::<usize>()
    }
    count
}
pub fn worst_segments(kinds: &[u8], smooths: usize) -> usize {
    kinds
        .iter()
        .map(|k| if *k == FREE { 1usize } else { 3usize })
        .fold(smooths, usize::saturating_add)
}
pub fn normalize_path(
    input: &PathSpec,
    family: PathFamily,
    hollow: Option<bool>,
) -> Result<PathSpec> {
    validate_path(input)?;
    let mut s = input.clone();
    let n = s.points.len();
    s.kinds.resize(n, SMOOTH);
    if !s.profiles_enabled || !s.profiles.iter().any(|p| *p != 0) {
        s.profiles.clear()
    }
    if !s.smooths_enabled || s.profiles.is_empty() {
        s.smooths.clear()
    } else {
        for (i, v) in s.smooths.iter_mut().enumerate() {
            let p = s.profiles.get(i).copied().unwrap_or(0);
            let smooth = p == 1
                || (5..=13).contains(&p)
                || eas3l_schema::booleans::counted_steps(f64::from(p))
                    .is_some_and(|(_, inward)| inward);
            if !smooth || *v <= 0.0 {
                *v = 0.0
            }
        }
        if !s.smooths.iter().any(|v| *v > 0.0) {
            s.smooths.clear()
        }
    }
    if matches!(family, PathFamily::Outline) {
        for p in &mut s.points {
            p[2] = 0.0
        }
        if let Some(h) = &mut s.handles {
            for p in h.iter_mut().flatten() {
                p[2] = 0.0
            }
        }
        s.cyclic = true;
        s.radii.clear();
    }
    if matches!(family, PathFamily::Lathe) {
        for p in &mut s.points {
            p[1] = 0.0
        }
        if let Some(h) = &mut s.handles {
            for p in h.iter_mut().flatten() {
                p[1] = 0.0
            }
        }
        if !s.cyclic && n >= 2 {
            let wall =
                hollow.unwrap_or(s.points[0][0].abs() > 1e-6 || s.points[n - 1][0].abs() > 1e-6);
            for i in [0, n - 1] {
                if s.kinds[i] != FREE {
                    s.kinds[i] = if wall { CORNER } else { END_AXIS }
                }
            }
            if wall {
                s.cyclic = true;
                if let Some(h) = &mut s.handles {
                    if let Some(p) = h[0].first_mut() {
                        *p = [0.0; 3]
                    }
                    if let Some(p) = h[1].last_mut() {
                        *p = [0.0; 3]
                    }
                }
            }
        }
    }
    Ok(s)
}
fn normalized_packet(
    original: &PathSpec,
    p: &PathSpec,
    family: PathFamily,
    hollow: Option<bool>,
) -> Value {
    let flat = |p: &[Vec3]| p.iter().flatten().copied().collect::<Vec<_>>();
    let n = p.points.len();
    let radii = (0..n)
        .map(|i| p.radii.get(i).copied().unwrap_or(1.0))
        .collect::<Vec<_>>();
    let roundings = (0..n)
        .map(|i| p.roundings.get(i).copied().unwrap_or(0.0))
        .collect::<Vec<_>>();
    let mut data = vec![
        json!(flat(&p.points)),
        json!(radii),
        json!(p.kinds),
        json!(roundings),
        json!(p.cyclic),
    ];
    let free = p.kinds.contains(&FREE);
    if free || !p.profiles.is_empty() {
        data.push(if free {
            json!(p
                .handles
                .as_ref()
                .map(|h| [flat(&h[0]), flat(&h[1])])
                .unwrap_or_else(|| [vec![0.0; n * 3], vec![0.0; n * 3]]))
        } else {
            json!([])
        })
    }
    if !p.profiles.is_empty() {
        data.push(json!(p.profiles));
        if !p.smooths.is_empty() {
            data.push(json!(p.smooths))
        }
    }
    let wall = matches!(family, PathFamily::Lathe) && !original.cyclic && p.cyclic;
    let end = if matches!(family, PathFamily::Lathe) && !p.cyclic && hollow != Some(true) {
        Some(END_AXIS)
    } else {
        None
    };
    json!({"path":p,"data":data,"end_rule":end,"closed":p.cyclic,"closes_by_wall":wall})
}
pub fn query(request: SourceQuery) -> Result<Value> {
    let is_tangent = matches!(&request, SourceQuery::BezierTangent { .. });
    Ok(match request {
        SourceQuery::MixField {
            primitive_kind,
            matrix,
            half_extents,
            rounding,
            shape_param,
            major_radius,
            minor_radius,
        } => {
            finite(matrix)?;
            finite(half_extents)?;
            finite([rounding, shape_param, major_radius, minor_radius])?;
            let wire = match primitive_kind.as_str() {
                "OUTLINE" => "CURVE",
                "TUBE" => "CURVE_TUBE",
                "RAIL" => "CURVE_RAIL",
                "LATHE" => "CURVE_REVOLVE",
                "SECTION" => "NGON",
                "INFILL" | "GYROID" | "DIAMOND" | "SCHWARZ_P" => "BOX",
                name => name,
            };
            let kind = eas3l_schema::primitives::PrimitiveType::ALL
                .into_iter()
                .find(|v| v.py_name() == wire)
                .ok_or_else(|| invalid("unknown Mix field primitive kind"))?;
            let inverse =
                super::super::preparation::math::inverse_f32(&matrix).ok_or_else(|| {
                    ModelingError::new(
                        "UNSUPPORTED_LEGACY_FRAME",
                        "Mix field frame is not invertible in stored-f32 arithmetic",
                    )
                })?;
            finite(inverse)?;
            let half = if wire == "TORUS" {
                let major = major_radius.max(0.001);
                let minor = minor_radius.max(0.001);
                [major + minor, minor, major + minor]
            } else {
                half_extents.map(|v| v.max(0.001))
            };
            finite(half)?;
            json!({"field_inv_matrix":inverse,"field_type":kind as u32,"field_rounding":rounding,
                "field_min_scale":super::super::preparation::field_scale(&matrix)?,"field_half_extents":half,
                "field_shape_param":if wire=="PRISM"{shape_param.max(3.0)}else{shape_param}})
        }
        SourceQuery::LineJoints { line, widget } => {
            if widget.len() > 4 * 65536 {
                return Err(capacity("section widget capacity exceeded"));
            }
            finite(widget.iter().copied())?;
            json!(section::line_joints(&line, widget.as_chunks::<4>().0)?)
        }
        SourceQuery::RailJoints {
            joints,
            smooth_arcs,
        } => {
            json!(section::rail_joints(&joints, smooth_arcs)?)
        }
        SourceQuery::LatheDefaultBore { radii } => {
            json!(lathe::default_bore(&radii)?)
        }
        SourceQuery::LatheOpenBore { radii } => json!(lathe::open_bore(&radii)?),
        SourceQuery::LatheOpeningSpan { radii } => {
            finite(radii.iter().copied())?;
            if radii.len() < 2 {
                json!(radii.len() as i64 - 1)
            } else {
                let n = radii.len();
                let reach = |i: usize| {
                    let a = radii[i].abs();
                    let b = radii[(i + 1) % n].abs();
                    (a.max(b), a.min(b))
                };
                let mut best = n - 1;
                let (mut far, mut near) = reach(best);
                for k in 0..n - 1 {
                    let (a, b) = reach(k);
                    if a < far - lathe::ON_AXIS
                        || ((a - far).abs() <= lathe::ON_AXIS && b < near - lathe::ON_AXIS)
                    {
                        best = k;
                        far = a;
                        near = b;
                    }
                }
                json!(best)
            }
        }
        SourceQuery::LatheSideRoundingState { angle } => {
            finite([angle])?;
            json!(if angle >= 62_831.0 / 10_000.0 {
                "none"
            } else if angle > std::f64::consts::TAU - std::f64::consts::PI / 6.0 {
                "fading"
            } else if angle > std::f64::consts::PI {
                "rims"
            } else {
                "all"
            })
        }
        SourceQuery::LatheOpenAtAxis { segments, cyclic } => {
            finite(segments.iter().flatten().flatten().copied())?;
            let on_axis = segments
                .iter()
                .enumerate()
                .filter(|(_, s)| s.iter().all(|p| p[0].abs() <= lathe::ON_AXIS))
                .map(|(i, _)| i)
                .collect::<Vec<_>>();
            if cyclic && segments.len() >= 3 && on_axis.len() == 1 {
                let k = on_axis[0];
                json!((
                    segments[k + 1..]
                        .iter()
                        .chain(&segments[..k])
                        .collect::<Vec<_>>(),
                    false
                ))
            } else {
                json!((segments, cyclic))
            }
        }
        SourceQuery::LatheKeyLoop {
            source,
            vertices,
            radii,
            profiles,
        } => json!(lathe::key_loop(source, &vertices, &radii, &profiles)?),
        SourceQuery::LatheRingOffset {
            major_radius,
            vertices,
        } => json!(lathe::ring_offset(major_radius, &vertices)?),
        SourceQuery::LatheSectionProfile {
            source,
            section,
            radius,
            major_radius,
            side,
            profile,
            smooth,
            height,
        } => {
            finite([height])?;
            let mut result = lathe::section_profile(
                source,
                &section,
                radius,
                major_radius,
                side,
                profile,
                smooth,
            )?;
            if let Some(poly) = &mut result {
                lathe::place_height(height, &mut poly.0)?;
            }
            json!(result)
        }
        SourceQuery::GridAssetMetadata {
            hash,
            dims,
            origin,
            spacing,
            bbox_center,
            half_extents,
            placement,
        } => {
            finite(
                origin
                    .into_iter()
                    .chain(bbox_center)
                    .chain(half_extents)
                    .chain(placement)
                    .chain([spacing]),
            )?;
            if hash == 0
                || dims.iter().any(|v| *v < 2)
                || spacing <= 0.0
                || half_extents.iter().any(|v| *v <= 0.0)
            {
                return Err(invalid("invalid source grid metadata"));
            }
            json!({"hash":hash,"dims":dims,"origin":origin,"spacing":spacing,"surface":{"center":std::array::from_fn::<_,3,_>(|i|bbox_center[i]-placement[i]),"half_extents":half_extents}})
        }
        SourceQuery::ConvertCurvePoints {
            shape,
            segments,
            radii,
            cyclic,
        } => json!(super::curve_points::convert(
            shape, segments, radii, cyclic
        )?),
        SourceQuery::CurveJoints {
            segments,
            radii,
            cyclic,
        } => {
            finite(segments.iter().flatten().flatten().copied())?;
            if let Some(r) = &radii {
                finite(r.iter().flatten().copied())?
            }
            json!(super::curve_points::joints(
                &segments,
                radii.as_deref(),
                cyclic
            )?)
        }
        SourceQuery::CurveSize { segments } => {
            let (s, _) = super::curve_points::dynamic_segments(segments)?;
            json!(super::curve_points::curve_size(&s))
        }
        SourceQuery::IsStraight { segment } => {
            let (s, _) = super::curve_points::dynamic_segments(vec![segment])?;
            json!(super::curve_points::is_straight(&s[0]))
        }
        SourceQuery::IsEdge { segment } => {
            let (s, _) = super::curve_points::dynamic_segments(vec![segment])?;
            json!(super::curve_points::is_edge(&s[0]))
        }
        SourceQuery::TubeSelfBlend {
            segments,
            radii,
            cyclic,
            radius,
        } => {
            finite(
                segments
                    .iter()
                    .flatten()
                    .flatten()
                    .copied()
                    .chain(radii.iter().flatten().copied())
                    .chain([radius]),
            )?;
            if segments.len() > 256 || radii.len() != segments.len() {
                return Err(capacity(
                    "complete Tube query requires matching segments/radii within256 segments",
                ));
            }
            json!(eas3l_compile::curve::tube_self_blend(
                &segments, &radii, cyclic, radius
            ))
        }
        SourceQuery::RegularPolygon { sides, radius } => {
            json!(super::ngon::regular_polygon_signed(sides, radius)?)
        }
        SourceQuery::NgonOutwardNormal {
            vertices,
            index,
            orientation,
        } => json!(super::ngon::outward_normal(&vertices, index, orientation)?),
        SourceQuery::NgonOutwardNormals {
            vertices,
            indices,
            orientation,
        } => {
            json!(super::ngon::outward_normals(
                &vertices,
                indices.as_deref(),
                orientation
            )?)
        }
        SourceQuery::NgonMaxRounding { vertices, index } => {
            json!(super::ngon::max_rounding(&vertices, index)?)
        }
        SourceQuery::NgonMaxRoundings { vertices, indices } => {
            json!(super::ngon::max_roundings_at(
                &vertices,
                indices.as_deref()
            )?)
        }
        SourceQuery::RoundedNgon {
            vertices,
            radii,
            profiles,
            segment_angle,
        } => json!(super::ngon::rounded_outline(
            &vertices,
            &radii,
            &profiles,
            segment_angle
        )?),
        SourceQuery::PrismSideOutline {
            vertices,
            radii,
            profiles,
            cap_rounding,
        } => {
            json!(super::ngon::prism_side_outline(
                &vertices,
                &radii,
                &profiles,
                cap_rounding
            )?)
        }
        SourceQuery::RadiusOf { half_extents } => {
            finite(half_extents)?;
            json!(half_extents[0].min(half_extents[1]).max(0.001))
        }
        SourceQuery::HalfDepthOf { half_extents } => {
            finite(half_extents)?;
            json!(half_extents[2].max(0.001))
        }
        SourceQuery::SectionRadius { section, radius } => {
            finite([radius])?;
            json!(if section.kind == SectionKind::Points {
                section::points_section(&section.points).map_or(radius, |v| v.1)
            } else {
                radius
            })
        }
        SourceQuery::SectionUnitJointData { section } => {
            json!(section::section_joint_data(&section)?)
        }
        SourceQuery::SectionWireHalfExtents {
            section,
            half_extents,
        } => {
            finite(half_extents)?;
            let r = half_extents[0].min(half_extents[1]).max(0.001);
            let outline = section::section_joints(&section)?.0;
            let reach = outline
                .iter()
                .flatten()
                .map(|v| v.abs() * r)
                .fold(r, f64::max);
            json!([reach, reach, half_extents[2].max(0.001)])
        }
        SourceQuery::ReadSection {
            section,
            radius,
            rounding,
            profile,
            smooth,
        } => {
            finite([radius, rounding, smooth])?;
            let p = section::plain_section(&section)?;
            let joints = section::rail_joints(&p.joints, true)?;
            let mut out = vec![
                json!(p.line),
                json!(p.sides),
                json!(p.inner),
                json!(p.mirror),
                json!(joints),
            ];
            let r = if section.kind == SectionKind::Points {
                section::points_section(&section.points).map_or(radius, |v| v.1)
            } else {
                radius
            };
            if rounding > 0.0 && r > 1e-9 {
                out.extend([
                    json!(((rounding / r) * 1e6).round_ties_even() / 1e6),
                    json!(profile),
                ]);
                if eas3l_sdf::profiles::is_custom_profile(f64::from(profile)) {
                    out.push(json!(((smooth.max(0.0) / r) * 1e6).round_ties_even() / 1e6));
                }
            }
            json!(out)
        }
        SourceQuery::RoundedPolyline {
            points,
            roundings,
            max_nodes,
            arc_step,
        } => {
            finite(points.iter().flatten().chain(&roundings).copied())?;
            finite([arc_step])?;
            if points.len() > 4096 || max_nodes > 1_000_000 {
                return Err(capacity("polyline display capacity exceeded"));
            }
            let mut out = if points.len() < 2 {
                points.clone()
            } else {
                let mut out = vec![points[0]];
                for i in 1..points.len() - 1 {
                    let r = roundings.get(i).copied().unwrap_or(0.0);
                    if let Some(a) = fillet_corner(points[i - 1], points[i], points[i + 1], r) {
                        let steps = ((a.span / arc_step.max(0.001)).ceil() as usize).clamp(2, 16);
                        for step in 0..=steps {
                            out.push(arc_point(
                                a.center,
                                sub(a.entry, a.center),
                                a.axis,
                                a.span * step as f64 / steps as f64,
                            ))
                        }
                    } else {
                        out.push(points[i])
                    }
                }
                out.push(*points.last().expect("points"));
                out
            };
            out.dedup_by(|b, a| dot(sub(*b, *a), sub(*b, *a)) <= 1e-18);
            if out.len() > max_nodes {
                out = if max_nodes <= 1 {
                    out[..max_nodes].to_vec()
                } else {
                    (0..max_nodes)
                        .map(|i| out[i * (out.len() - 1) / (max_nodes - 1)])
                        .collect()
                }
            }
            json!(out)
        }
        SourceQuery::OffAxis { point } => {
            finite(point)?;
            json!(point[0].abs() > 1e-6)
        }
        SourceQuery::HeldKinds { mut kinds, rule } => {
            if kinds.len() >= 2 {
                if let Some(rule) = rule {
                    let last = kinds.len() - 1;
                    for i in [0, last] {
                        if kinds[i] != FREE {
                            kinds[i] = rule
                        }
                    }
                }
            }
            json!(kinds)
        }
        SourceQuery::SmoothPoints { path } => json!(smooth_points(&path)),
        SourceQuery::WorstSegments { kinds, smooths } => json!(worst_segments(&kinds, smooths)),
        SourceQuery::LeavingFreeFits {
            kinds,
            smooths,
            max_segments,
        } => json!(worst_segments(&kinds, smooths).saturating_add(2) <= max_segments),
        SourceQuery::SmoothFits {
            kinds,
            smooths,
            max_segments,
        } => json!(worst_segments(&kinds, smooths).saturating_add(1) <= max_segments),
        SourceQuery::ProfileFits {
            path,
            choices,
            max_segments,
        } => {
            validate_path(&path)?;
            let mut extras = smooth_points(&path) as i64;
            let choices = choices
                .into_iter()
                .collect::<std::collections::BTreeMap<_, _>>();
            for (index, new) in choices {
                if index >= path.points.len() {
                    continue;
                }
                let old = path.profiles.get(index).copied().unwrap_or(0);
                let cost = |p| {
                    if eas3l_sdf::profiles::is_custom_profile(f64::from(p)) {
                        custom_profile_pieces(p) as i64 - 2
                    } else {
                        0
                    }
                };
                extras += cost(new) - cost(old)
            }
            json!(worst_segments(&path.kinds, extras.max(0) as usize) <= max_segments)
        }
        SourceQuery::PlaneFrame { points } => {
            finite(points.iter().flatten().copied())?;
            json!(eas3l_compile::curve::plane_frame(&points)
                .map(|f| [f.origin, f.x_axis, f.y_axis, f.z_axis]))
        }
        SourceQuery::PlaneDeviation {
            points,
            origin,
            normal,
        } => {
            finite(points.iter().flatten().copied().chain(origin).chain(normal))?;
            json!(points
                .iter()
                .map(|p| dot(sub(*p, origin), normal).abs())
                .fold(0.0, f64::max))
        }
        SourceQuery::PlaneFrameToFlat { frame, revolve } => {
            if let Some([o, u, v, w]) = frame {
                finite(o.into_iter().chain(u).chain(v).chain(w))?;
                let (a, b, c) = if revolve {
                    (u, w.map(|v| -v), v)
                } else {
                    (u, v, w)
                };
                json!([
                    a[0], b[0], c[0], o[0], a[1], b[1], c[1], o[1], a[2], b[2], c[2], o[2], 0.0,
                    0.0, 0.0, 1.0
                ])
            } else {
                json!(super::super::identity_matrix())
            }
        }
        SourceQuery::PlaneFrameFromFlat { matrix, revolve } => {
            if let Some(m) = matrix {
                finite(m)?;
                if m.iter()
                    .zip(super::super::identity_matrix())
                    .all(|(a, b)| (a - b).abs() < 1e-9)
                {
                    Value::Null
                } else {
                    let v = if revolve {
                        [m[2], m[6], m[10]]
                    } else {
                        [m[1], m[5], m[9]]
                    };
                    json!([[m[3], m[7], m[11]], [m[0], m[4], m[8]], v])
                }
            } else {
                Value::Null
            }
        }
        SourceQuery::BezierPoint { segment, t } | SourceQuery::BezierTangent { segment, t } => {
            finite([t])?;
            let n = segment[0].len();
            if !(2..=3).contains(&n) || segment.iter().any(|p| p.len() != n) {
                return Err(invalid("Bezier points must share dimension2 or3"));
            }
            finite(segment.iter().flatten().copied())?;
            let mut s = [[0.0; 3]; 4];
            for i in 0..4 {
                for j in 0..n {
                    s[i][j] = segment[i][j]
                }
            }
            let p = if is_tangent {
                bezier_tangent(&s, t)
            } else {
                bezier(&s, t)
            };
            json!(p[..n].to_vec())
        }
        SourceQuery::SplitSegment { segment, t } => {
            finite(segment.iter().flatten().copied())?;
            finite([t])?;
            json!(split_segment(&segment, t))
        }
        SourceQuery::SegmentTurn { segment } => {
            finite(segment.iter().flatten().copied())?;
            json!(segment_turn(&segment))
        }
        SourceQuery::SegmentLength { segment } => {
            finite(segment.iter().flatten().copied())?;
            json!(segment_length(&segment))
        }
        SourceQuery::CurveBounds {
            segments,
            storage_f32,
        } => {
            let n = segments.first().map_or(3, |s| s[0].len());
            if !(2..=3).contains(&n) || segments.iter().flatten().any(|p| p.len() != n) {
                return Err(invalid("curve points must share dimension2 or3"));
            }
            if segments.len() > 65536 {
                return Err(capacity("curve bounds segment capacity exceeded"));
            }
            finite(segments.iter().flatten().flatten().copied())?;
            let s = segments
                .iter()
                .map(|s| {
                    s.each_ref()
                        .map(|p| std::array::from_fn(|i| if i < n { p[i] } else { 0.0 }))
                })
                .collect::<Vec<_>>();
            let result = if storage_f32 {
                curve_bounds_storage_f32(&s)?
            } else {
                let bounds = curve_bounds(&s);
                if let Some((lo, hi)) = bounds {
                    finite(lo.into_iter().chain(hi))?;
                }
                bounds
            };
            json!(result.map(|(a, b)| (a[..n].to_vec(), b[..n].to_vec())))
        }
        SourceQuery::SignedArea { points } => {
            json!(super::ngon::signed_area(&points)?)
        }
        SourceQuery::FilletCorner {
            previous,
            corner,
            next,
            radius,
        } => {
            finite(
                previous
                    .into_iter()
                    .chain(corner)
                    .chain(next)
                    .chain([radius]),
            )?;
            json!(fillet_corner(previous, corner, next, radius))
        }
        SourceQuery::FilletSegments { arc } => json!(fillet_segments(&arc)),
        SourceQuery::Profiled {
            arc,
            corner,
            profile,
            smooth,
        } => json!(profiled(arc, corner, profile, smooth)),
        SourceQuery::CustomProfileMin {
            x,
            y,
            radius,
            profile,
            smooth,
        } => {
            finite([x, y, radius, smooth])?;
            json!(eas3l_sdf::profiles::profile_min_authoring(
                x,
                y,
                radius,
                f64::from(profile),
                custom_profile_smooth(radius, profile, smooth)
            ))
        }
        SourceQuery::CustomProfileKnots {
            radius,
            profile,
            smooth,
        } => {
            finite([radius, smooth])?;
            json!(custom_profile_knots(radius, profile, smooth))
        }
        SourceQuery::CustomProfilePieces { profile } => json!(custom_profile_pieces(profile)),
        SourceQuery::NormalizePath {
            path,
            family,
            legacy_hollow,
        } => {
            let p = normalize_path(&path, family, legacy_hollow)?;
            normalized_packet(&path, &p, family, legacy_hollow)
        }
        SourceQuery::RadiusTangents { radii, cyclic } => {
            finite(radii.iter().flatten().copied())?;
            json!(radius_tangents(&radii, cyclic))
        }
        SourceQuery::HermiteRadius {
            start,
            end,
            tangent_start,
            tangent_end,
            t,
        } => {
            finite([start, end, tangent_start, tangent_end, t])?;
            json!(hermite_radius(start, end, tangent_start, tangent_end, t))
        }
        SourceQuery::SectionPlain { section } => {
            let s = section::plain_section(&section)?;
            json!((s.line, s.sides, s.inner, s.mirror, s.joints))
        }
        SourceQuery::SectionJoints { section } => json!(section::section_joints(&section)?),
        SourceQuery::SectionPolygon {
            section,
            radius,
            side,
            profile,
            smooth,
        } => json!(section::section_polygon(
            &section, radius, side, profile, smooth
        )?),
        SourceQuery::SectionOutline {
            section,
            rounding,
            profile,
            smooth,
        } => json!(section::section_outline(
            &section, rounding, profile, smooth
        )?),
        SourceQuery::RectangleOutline { aspect } => {
            finite([aspect])?;
            json!(section::rectangle_outline(aspect))
        }
        SourceQuery::RectangleSize { radius, aspect } => {
            finite([radius, aspect])?;
            json!(section::rectangle_size(radius, aspect))
        }
        SourceQuery::RectangleOfSize {
            width,
            height,
            keep,
        } => {
            finite([width, height])?;
            json!(section::rectangle_of_size(width, height, &keep))
        }
        SourceQuery::RectangleSet {
            radius,
            aspect,
            side,
            value,
            minimum_radius,
        } => {
            finite([radius, aspect, value, minimum_radius])?;
            if minimum_radius < 0.0 {
                return Err(invalid("rectangle minimum radius must be nonnegative"));
            }
            let mut sizes = section::rectangle_size(radius, aspect);
            let keep = if side == "width" {
                sizes[0] = value;
                "height"
            } else {
                sizes[1] = value;
                "width"
            };
            let mut result = section::rectangle_of_size(sizes[0], sizes[1], keep);
            result[0] = result[0].max(minimum_radius);
            finite(result)?;
            json!(result)
        }
        SourceQuery::CrossOutline { span, arm_width } => {
            finite([span, arm_width])?;
            json!(section::cross_outline(span, arm_width))
        }
        SourceQuery::PointsSection { points } => {
            finite(points.iter().flatten().copied())?;
            json!(section::points_section(&points))
        }
        SourceQuery::Turned { profile } => {
            let (p, e) = turned::effective_turned(&profile)?;
            json!({"points":p,"effective":e})
        }
        SourceQuery::HelixPath {
            radius,
            pitch,
            turns,
            centered,
            tolerance,
            max_segments,
        } => helical::helix_rows(&helical::helix_path(
            radius,
            pitch,
            turns,
            centered,
            tolerance,
            max_segments,
        )?),
        SourceQuery::ScrewDimensions {
            core_radius,
            thread_depth,
            pitch,
            length,
            bevel,
            thread_profile,
            left_handed,
            centered,
            datum,
        } => turned::screw_dimensions(
            core_radius,
            thread_depth,
            pitch,
            length,
            bevel,
            thread_profile,
            left_handed,
            centered,
            datum,
        )?,
        SourceQuery::ScrewEnvelope {
            crest,
            half_length,
            bevel,
        } => {
            finite([crest, half_length, bevel])?;
            json!(helical::screw_envelope(crest, half_length, bevel))
        }
        SourceQuery::EllipsoidScale { half_extents } => {
            finite(half_extents)?;
            json!(turned::ellipsoid_scale(half_extents))
        }
        SourceQuery::MeshDimensions {
            source_center,
            source_half,
            scale,
            offset,
        } => {
            finite(
                source_center
                    .into_iter()
                    .chain(source_half)
                    .chain(scale)
                    .chain(offset),
            )?;
            if scale.iter().any(|v| *v <= 0.0) {
                return Err(invalid("mesh scales must be positive"));
            }
            json!((
                std::array::from_fn::<_, 3, _>(|i| source_half[i] * scale[i]),
                std::array::from_fn::<_, 3, _>(|i| source_center[i] * scale[i] + offset[i])
            ))
        }
        SourceQuery::ExtractCurve {
            splines,
            three_dimensional,
            profile_xz,
            plane,
            projection,
        } => {
            let ex = splines
                .iter()
                .map(|s| {
                    curve_input::extract_curve_projected(
                        s,
                        three_dimensional,
                        profile_xz,
                        plane.as_ref(),
                        projection.as_ref(),
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            if three_dimensional {
                json!(ex)
            } else {
                json!(ex.iter().map(|c|json!({"segments":c.segments_3d.iter().map(|s|s.map(|p|[p[0],p[1]])).collect::<Vec<_>>(),"seg_radii":c.seg_radii,"is_cyclic":c.is_cyclic})).collect::<Vec<_>>())
            }
        }
        SourceQuery::NurbsKnots {
            count,
            order,
            cyclic,
            endpoint,
            bezier,
        } => json!(curve_input::nurbs_knots(
            count, order, cyclic, endpoint, bezier
        )?),
        SourceQuery::NurbsSample { spline } => {
            let (p, r, c, _) = curve_input::sample_nurbs(&spline)?;
            json!((p, r, c))
        }
        SourceQuery::CloseChain { segments, cyclic } => {
            finite(segments.iter().flatten().flatten().copied())?;
            let mut s = segments;
            if !cyclic && !s.is_empty() {
                let a = s.last().expect("chain")[3];
                let b = s[0][0];
                if (a[0] - b[0]).hypot(a[1] - b[1]) > EPS {
                    let d = [(b[0] - a[0]) / 3.0, (b[1] - a[1]) / 3.0];
                    s.push([
                        a,
                        [a[0] + d[0], a[1] + d[1]],
                        [a[0] + 2.0 * d[0], a[1] + 2.0 * d[1]],
                        b,
                    ])
                }
            }
            json!(s)
        }
        SourceQuery::RevolveMesh {
            points,
            angle,
            around,
        } => json!(super::display::revolve_mesh(&points, angle, around)?),
    })
}
