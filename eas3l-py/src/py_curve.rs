//! Curve authoring helpers exposed to Python.

use pyo3::prelude::*;

/// The radius a tube is BUILT with along its path.
///
/// ``segments`` are the path's cubic Béziers (four xyz each), ``seg_radii``
/// each one's ``(start, end)`` point radius, ``radius`` the tube radius they
/// multiply. Returns, per segment, the radius multiplier at
/// ``per_segment + 1`` even steps of the segment's own parameter — the asked
/// radius where it stands, more where the builder fills a neck between close
/// points or rounds an end (``eas3l_compile::curve::tube_radius_profile``, the SAME
/// profile ``tube_buffer`` packs). The Tube's display mesh follows it.
#[pyfunction]
pub fn tube_radius_profile(
    segments: Vec<[[f64; 3]; 4]>,
    seg_radii: Vec<[f64; 2]>,
    is_cyclic: bool,
    radius: f64,
    per_segment: usize,
) -> Vec<Vec<f64>> {
    eas3l_compile::curve::tube_radius_profile(&segments, &seg_radii, is_cyclic, radius, per_segment)
}

/// How far a tube's surface may stand off the plain tube, as a share of its
/// local radius (same arguments as ``tube_radius_profile``).
///
/// A tube fatter than its own bend, or folded back against itself, is joined
/// to itself with a fillet by the kernel; the builder marks such a tube
/// (``eas3l_compile::curve::tube_self_blend``, read off the SAME rows ``tube_buffer``
/// packs). Returns the blend's reach for a marked tube and ``0.0`` for one
/// that never overlaps itself — what a bounding box round the tube must add
/// to the radius.
#[pyfunction]
pub fn tube_self_blend(
    segments: Vec<[[f64; 3]; 4]>,
    seg_radii: Vec<[f64; 2]>,
    is_cyclic: bool,
    radius: f64,
) -> f64 {
    eas3l_compile::curve::tube_self_blend(&segments, &seg_radii, is_cyclic, radius)
}

/// How far a rail reaches from its centre line, as a multiple of its radius.
///
/// ``segments`` are the path's cubic Béziers (four xyz each), ``seg_scales``
/// each one's ``(start, end)`` point scale, ``seg_twists`` its twists
/// (radians). Returns the largest bound the builder can pack for a piece of
/// the path at any split depth (``eas3l_compile::curve::rail_reach``): the largest
/// scale times what a corner's miter adds — what a box round the path must be
/// padded by, times the radius, for the kernel's promise to it to hold.
/// ``0.0`` for a path of no length.
/// ``keep_height``: the section keeps its height (a Line), so it reaches a
/// section radius out whatever the scale under 1.
#[pyfunction]
#[pyo3(signature = (segments, seg_scales, seg_twists, is_cyclic, keep_height=false))]
pub fn rail_reach(
    segments: Vec<[[f64; 3]; 4]>,
    seg_scales: Vec<[f64; 2]>,
    seg_twists: Vec<[f64; 2]>,
    is_cyclic: bool,
    keep_height: bool,
) -> f64 {
    eas3l_compile::curve::rail_reach(&segments, &seg_scales, &seg_twists, is_cyclic, keep_height)
}

/// The outline of a rail's section at unit radius.
///
/// ``line`` is the section's line in the unit square (``(x, y)`` each: how
/// far across a sector and the radius between ``inner`` and 1, the square's
/// diagonal a star's straight side — ``eas3l_compile::curve::RailSection``), ``sides``
/// the number of lobes, ``mirror`` whether a lobe is mirrored about its own
/// axis. Returns ``(outline, coarse)``: the closed outline the field is built
/// with, counter-clockwise from the first lobe's axis (``+x``), and whether
/// the line had to be thinned past its fit to hold the kernel's cap of
/// points a sector (``eas3l_compile::curve::rail_section_outline``).
///
/// ``round`` rounds the outline's corners by that radius, in section radii
/// (the shape's rounding over its radius), with ``profile`` (0 round, 1
/// chamfer, 2 / 3 / 4 sharp / soft / tight): an arc comes back as chords.
/// ``joints`` says per point of ``line`` what the outline does there (0 a
/// corner, 1 a point of a curved stretch — drawn as its widest arc — 2 none:
/// ``eas3l_compile::curve::JOINT_*``); empty, every point a corner.
#[pyfunction]
#[pyo3(signature = (line, sides, inner, mirror, round=0.0, profile=0, joints=Vec::new(), smooth=0.0))]
#[allow(clippy::too_many_arguments)]
pub fn rail_section_outline(
    line: Vec<[f64; 2]>,
    sides: u32,
    inner: f64,
    mirror: bool,
    round: f64,
    profile: u32,
    joints: Vec<u8>,
    smooth: f64,
) -> (Vec<(f64, f64)>, bool) {
    let (outline, coarse) =
        eas3l_compile::curve::rail_section_outline(&eas3l_compile::curve::RailSection {
            keep_height: false,
            smooth,
            line: &line,
            sides,
            inner,
            mirror,
            round,
            profile,
            joints: &joints,
        });
    (outline.iter().map(|p| (p[0], p[1])).collect(), coarse)
}

/// The joints of a rail's section at unit radius: its outline before any
/// rounding, counter-clockwise from the first lobe's axis (``+x``), and per
/// point what it is (``eas3l_compile::curve::rail_section_joints``: 0 a corner, 1 a
/// point of a curved stretch, 2 none — on its axis, in the middle of the
/// straight run across it). The section as for ``rail_section_outline``.
/// What a Section draws its polygon from.
#[pyfunction]
#[pyo3(signature = (line, sides, inner, mirror, joints=Vec::new()))]
pub fn rail_section_joints(
    line: Vec<[f64; 2]>,
    sides: u32,
    inner: f64,
    mirror: bool,
    joints: Vec<u8>,
) -> (Vec<(f64, f64)>, Vec<u8>) {
    let (points, kinds) =
        eas3l_compile::curve::rail_section_joints(&eas3l_compile::curve::RailSection {
            keep_height: false,
            smooth: 0.0,
            line: &line,
            sides,
            inner,
            mirror,
            round: 0.0,
            profile: 0,
            joints: &joints,
        });
    (points.iter().map(|p| (p[0], p[1])).collect(), kinds)
}

/// The rings of a rail's display mesh.
///
/// The section's outline carried along the path with the frames, scales and
/// twists the field is built with (``eas3l_compile::curve::rail_rings``; the path and
/// the section as for ``rail_reach`` / ``rail_section_outline``, ``radius``
/// the rail's radius, ``steps`` the rings of a piece that bends, twists or
/// changes scale unevenly). Returns ``(rings, closed)``: every ring the same
/// number of xyz points, in path order, a corner's ring in its miter plane;
/// ``closed`` when they close into a loop (no end faces then). ``round``,
/// ``profile`` and ``joints`` as for ``rail_section_outline``.
#[pyfunction]
#[pyo3(signature = (segments, seg_scales, seg_twists, is_cyclic, radius, line, sides, inner, mirror, steps, round=0.0, profile=0, joints=Vec::new(), smooth=0.0))]
#[allow(clippy::too_many_arguments)]
pub fn rail_rings(
    segments: Vec<[[f64; 3]; 4]>,
    seg_scales: Vec<[f64; 2]>,
    seg_twists: Vec<[f64; 2]>,
    is_cyclic: bool,
    radius: f64,
    line: Vec<[f64; 2]>,
    sides: u32,
    inner: f64,
    mirror: bool,
    steps: usize,
    round: f64,
    profile: u32,
    joints: Vec<u8>,
    smooth: f64,
) -> (Vec<Vec<(f64, f64, f64)>>, bool) {
    let (rings, closed) = eas3l_compile::curve::rail_rings(
        &segments,
        &seg_scales,
        &seg_twists,
        is_cyclic,
        radius,
        &eas3l_compile::curve::RailSection {
            keep_height: false,
            smooth,
            line: &line,
            sides,
            inner,
            mirror,
            round,
            profile,
            joints: &joints,
        },
        steps,
    );
    (
        rings
            .iter()
            .map(|ring| ring.iter().map(|p| (p[0], p[1], p[2])).collect())
            .collect(),
        closed,
    )
}
