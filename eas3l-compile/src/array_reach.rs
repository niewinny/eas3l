//! How far an array's content reaches from its cell — stamped on `OP_ARRAY`
//! when a copy does not stay inside its own cell, so the fold can find the
//! copies that matter.
//!
//! Both VMs fold a point to the nearest copy and hand other copies to the
//! next `OP_EVAL_PRIM`. By default they take the copy in the point's cell
//! plus the neighbour the point leans to (and a few more for a blend). That
//! is the whole array exactly while every copy stays in its own cell — the
//! slab half a spacing either side of it on a LINE array, the wedge half a
//! sector either side on a CIRCLE array. A copy that leaves its cell used to
//! be cut off there: overlapping copies, a bar leaning across the array
//! direction, a ring of shapes over its own pivot.
//!
//! The compiler sees no geometry; the builder does. Where the prim that
//! consumes the neighbours follows its array directly and can leave its
//! cell, four spare lanes of the instruction say where one copy of it lies,
//! measured from the slot origin in the source copy's frame:
//!
//! * `aux1` — the radius of the ball that holds the prim's box;
//! * `profile`, `smooth` — the half width of the slab that holds it across
//!   each of the slot's own directions: the offset direction of a LINE
//!   array (`smooth` stays 0), `u` (radial) and `v` (tangential) of a CIRCLE
//!   array;
//! * `aux2` — the prim's distance fidelity.
//!
//! Together they make `fidelity × (distance to the ball or a slab)` a lower
//! bound on a copy's value at a point, which is what lets the VMs list more
//! copies and still evaluate only the ones that can matter (`eas3l_sdf::evaluator`
//! `domain_ops::array`, `mirror.wgsl::applyArrayFold`). The box is the
//! prim's own oriented box (its half extents through its transform), not
//! the world-axis box around it, so a turned object is measured as tightly
//! as a straight one; `PrimIR::dist_fidelity` holds against it for the same
//! reason it holds against the world box. All four are scalars along
//! directions the slot carries, so a rigid re-pose of the chain keeps them
//! true.
//!
//! The lanes stay zero — the VMs keep the per-cell window — when
//!
//! * the content stays in its cell (the common case, and the cheap one) —
//!   and, on a blended circle, the per-cell window still covers every copy
//!   the blend reaches ([`circle_window_covers`]);
//! * a point fold sits between the array and the prim (mirror, twist, bend,
//!   lattice, …): the bound would have to go through it;
//! * the prim is singular (fidelity 0, or a transform that does not invert).
//!
//! Arrays stack: with a second array between this one and the prim, every
//! copy this array lists carries a whole copy of the other (the VMs fold
//! each one through it, `domain_ops::array::array_step`). The content is
//! then the prim's box at every copy the inner arrays make, measured the
//! same way, and as much wider as an inner blend can sink the field under
//! its copies' (less than half its radius). A mirrored line between them,
//! or more copies than [`MAX_STACK_BOXES`], leaves the reach unknown.
//!
//! The lanes are derived data: they change with the prim's size, which the
//! prim fingerprints already track, so the brick planner's structural hash
//! leaves them out (`fingerprint.rs`) and a resize of an arrayed prim stays
//! a localized edit.

use eas3l_schema::opcodes::Opcode;
use nalgebra::{Matrix4, Vector3};

use crate::ir::{PrimIR, ScopeEntry, ScopeKind};
use crate::layout::InstructionEntry;
use crate::rounding::{ceil_to_f32, floor_to_f32};
use crate::transform::BBOX_PADDING;

/// How far past half a cell the content may reach and still count as inside
/// it (a fraction of the cell's half width). Copies set exactly side by
/// side must land on the cheap path whatever the last bit of their offset
/// says; a copy that pokes this far into its neighbour's cell moves the
/// field by no more than the poke.
const CELL_TOLERANCE: f64 = 1.0e-3;

/// Most prim boxes a stack of arrays is measured over (the inner arrays'
/// copy counts multiplied); past it the outer reach stays unknown.
const MAX_STACK_BOXES: usize = 4096;

/// What [`stamp_array_reach`] writes on one `OP_ARRAY`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Reach {
    ball: f32,
    slab: [f32; 2],
    fidelity: f32,
}

/// Stamp every `OP_ARRAY` of a compiled tape with its content's reach and
/// fidelity — zeros where the content stays in its cell, or where the reach
/// cannot be proven.
pub fn stamp_array_reach(
    prims: &[PrimIR],
    scopes: &[ScopeEntry],
    instructions: &mut [InstructionEntry],
) {
    for at in 0..instructions.len() {
        if instructions[at].op_type != Opcode::Array as i32 {
            continue;
        }
        let slot = |idx: i32| usize::try_from(idx).ok().and_then(|s| scopes.get(s));
        let reach = consumer(instructions, at)
            .and_then(|(prim_idx, inner)| {
                let prim = prims.get(prim_idx)?;
                let scope = slot(instructions[at].idx)?;
                let inner = inner
                    .iter()
                    .map(|&idx| slot(idx))
                    .collect::<Option<Vec<_>>>()?;
                content_reach(prim, scope, &inner)
            })
            .unwrap_or_default();
        let ins = &mut instructions[at];
        ins.aux1 = reach.ball;
        ins.profile = reach.slab[0];
        ins.smooth = reach.slab[1];
        ins.aux2 = reach.fidelity;
    }
}

/// The prim whose `OP_EVAL_PRIM` takes the array's neighbour list, and the
/// slots of the arrays stacked between them (outermost first), when nothing
/// but point pushes and those arrays follow the `OP_ARRAY` at `at`.
fn consumer(instructions: &[InstructionEntry], at: usize) -> Option<(usize, Vec<i32>)> {
    let mut inner = Vec::new();
    for ins in &instructions[at + 1..] {
        match Opcode::try_from(ins.op_type as u32).ok()? {
            Opcode::PushPoint => {}
            Opcode::Array => inner.push(ins.idx),
            Opcode::EvalPrim => return Some((usize::try_from(ins.idx).ok()?, inner)),
            _ => return None,
        }
    }
    None
}

/// A box: its centre and its three half-extent vectors.
type OrientedBox = (Vector3<f64>, [Vector3<f64>; 3]);

/// The prim's oriented box: its centre and its three half-extent vectors in
/// world space, from the inverse the prim carries (which has the box-centre
/// pre-translate baked in, so the local origin IS the box centre).
fn oriented_box(prim: &PrimIR) -> Option<OrientedBox> {
    let inv = Matrix4::from_iterator(prim.inv_matrix.iter().map(|&v| f64::from(v)));
    let world = inv.try_inverse()?;
    if world.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let centre = Vector3::new(world[(0, 3)], world[(1, 3)], world[(2, 3)]);
    let half = |a: usize| {
        Vector3::new(world[(0, a)], world[(1, a)], world[(2, a)]) * f64::from(prim.half_extents[a])
    };
    Some((centre, [half(0), half(1), half(2)]))
}

/// Whether the per-cell blend window of a CIRCLE array reaches every copy
/// the blend can. The VMs take `±w` sectors, `w` from the blend over the
/// chord between neighbouring copies: right out on the ring, too few towards
/// the pivot, where the sectors narrow. The nearest copy outside the window
/// sits at least `w` sectors round from the point, and content that stays in
/// its wedge, `inner` or more out from the pivot, is then at least
/// `inner·sin(w sectors)` away. While that clears the blend (and half of it
/// again, for a point just off the surface) the window is the whole blend;
/// past it the array takes the reach path, which lists by bound instead of
/// by sector.
fn circle_window_covers(blend: f64, fidelity: f64, inner: f64, ring: f64, count: i32) -> bool {
    if blend <= eas3l_schema::booleans::HARD_BLEND_FLOOR_F64 {
        return true;
    }
    let n = f64::from(count);
    let chord = 2.0 * ring.abs() * (std::f64::consts::PI / n).sin();
    // The VMs' window (`cell_window` / `applyArrayFold`).
    let w = if chord > 1e-9 {
        (blend / chord + 0.5).ceil().clamp(1.0, 3.0)
    } else {
        3.0
    };
    if 2.0 * w >= n - 1.0 {
        return true; // the window is the whole ring
    }
    let gap = (w * std::f64::consts::TAU / n).min(std::f64::consts::FRAC_PI_2);
    fidelity * inner * gap.sin() >= 1.5 * blend
}

/// `boxes` at every copy an inner array makes of them, in the frame its
/// fold receives the point in (the copy of a source point `x` is
/// `x + j·offset` on a LINE, `origin + R(j·sector)·(x − origin + radius·u)`
/// on a CIRCLE). `None` for a slot the bounds do not follow (a mirrored
/// line) or a stack past [`MAX_STACK_BOXES`].
fn replicate(boxes: &[OrientedBox], scope: &ScopeEntry) -> Option<Vec<OrientedBox>> {
    let count = usize::try_from(scope.flags).ok()?;
    if count <= 1 {
        return Some(boxes.to_vec());
    }
    if boxes.len() * count > MAX_STACK_BOXES {
        return None;
    }
    let mut out = Vec::with_capacity(boxes.len() * count);
    match scope.kind {
        ScopeKind::Array if scope.flip_flags == 0 => {
            let offset = Vector3::from(scope.axis_x);
            for j in 0..count {
                let shift = offset * j as f64;
                out.extend(boxes.iter().map(|&(centre, half)| (centre + shift, half)));
            }
        }
        ScopeKind::CircleArray if scope.flip_flags == 1 => {
            let origin = Vector3::from(scope.origin);
            let axis = Vector3::from(scope.axis_x);
            let u = Vector3::from(scope.axis_y);
            let v = Vector3::from(scope.axis_z);
            let radius = f64::from(scope.blend_radius);
            for j in 0..count {
                let (s, c) = (j as f64 * std::f64::consts::TAU / count as f64).sin_cos();
                let turn = |w: Vector3<f64>| {
                    let (wu, wv) = (w.dot(&u), w.dot(&v));
                    u * (wu * c - wv * s) + v * (wu * s + wv * c) + axis * w.dot(&axis)
                };
                out.extend(boxes.iter().map(|&(centre, half)| {
                    (origin + turn(centre - origin + u * radius), half.map(turn))
                }));
            }
        }
        _ => return None,
    }
    Some(out)
}

/// One prim's oriented box at every copy its stacked arrays make, the padding an
/// inner blend adds, and the prim's distance fidelity.
fn stacked_boxes(prim: &PrimIR, inner: &[&ScopeEntry]) -> Option<(Vec<OrientedBox>, f64, f32)> {
    let fidelity = floor_to_f32(f64::from(prim.dist_fidelity).min(1.0));
    if !(fidelity.is_finite() && fidelity > 0.0) {
        return None;
    }
    let mut boxes = vec![oriented_box(prim)?];
    let mut blend = 0.0f64;
    for stacked in inner.iter().rev() {
        boxes = replicate(&boxes, stacked)?;
        blend += f64::from(stacked.array_smooth.max(0.0));
    }
    // An inner blend sinks the field under its copies' by less than half its
    // radius: the content is measured that much (in distance) wider.
    Some((boxes, 0.5 * blend / f64::from(fidelity), fidelity))
}

/// Whether the prim the `OP_ARRAY` at `at` hands its neighbours to stays in its
/// cell, measured on its own oriented box exactly as the stamp measures it. A
/// world box around a turned shape can read as leaving a cell it stays inside.
/// `None` when no point push and stacked arrays alone lead to a prim.
pub(crate) fn consumer_stays_in_cell(
    prims: &[PrimIR],
    scopes: &[ScopeEntry],
    instructions: &[InstructionEntry],
    at: usize,
) -> Option<bool> {
    let (prim, inner) = consumer(instructions, at)?;
    let slot = |idx: i32| usize::try_from(idx).ok().and_then(|s| scopes.get(s));
    let scope = slot(instructions[at].idx)?;
    let inner = inner
        .iter()
        .map(|&idx| slot(idx))
        .collect::<Option<Vec<_>>>()?;
    let (boxes, pad, fidelity) = stacked_boxes(prims.get(prim)?, &inner)?;
    Some(cell_fit(&boxes, pad, scope, f64::from(fidelity))?.1)
}

/// `inner` holds the slots of the arrays stacked between this one and its
/// prim, outermost first.
fn content_reach(prim: &PrimIR, scope: &ScopeEntry, inner: &[&ScopeEntry]) -> Option<Reach> {
    let (boxes, pad, fidelity) = stacked_boxes(prim, inner)?;
    let origin = Vector3::from(scope.origin);
    let (slab, in_cell) = cell_fit(&boxes, pad, scope, f64::from(fidelity))?;
    if in_cell {
        return None;
    }

    // Farthest box corner from the slot origin.
    let mut ball = 0.0f64;
    for (centre, half) in &boxes {
        for corner in 0..8 {
            let mut p = centre - origin;
            for (a, h) in half.iter().enumerate() {
                p += if corner >> a & 1 == 0 { -*h } else { *h };
            }
            ball = ball.max(p.norm());
        }
    }
    let ball = ball + pad;
    // The prim's world box carries BBOX_PADDING, and the fidelity promise is
    // made against that box: pad the same way. Round the reach up (and the
    // fidelity was rounded down): both directions only make the bound
    // smaller.
    let pad = |v: f64| ceil_to_f32(v + BBOX_PADDING);
    let reach = Reach {
        ball: ceil_to_f32(ball + BBOX_PADDING * 3.0f64.sqrt()),
        slab: [pad(slab[0]), if slab[1] > 0.0 { pad(slab[1]) } else { 0.0 }],
        fidelity,
    };
    (reach.ball.is_finite() && reach.ball > 0.0 && reach.slab.iter().all(|s| s.is_finite()))
        .then_some(reach)
}

/// How far a world box reaches from `scope`'s origin across its first direction,
/// and whether it stays inside one copy's own cell. `fidelity` only matters to a
/// blended circle's window. `None` for a slot with no cell.
pub(crate) fn aabb_cell_fit(
    min: [f64; 3],
    max: [f64; 3],
    scope: &ScopeEntry,
    fidelity: f64,
) -> Option<(f64, bool)> {
    let centre = Vector3::new(
        0.5 * (min[0] + max[0]),
        0.5 * (min[1] + max[1]),
        0.5 * (min[2] + max[2]),
    );
    let half = [
        Vector3::new(0.5 * (max[0] - min[0]), 0.0, 0.0),
        Vector3::new(0.0, 0.5 * (max[1] - min[1]), 0.0),
        Vector3::new(0.0, 0.0, 0.5 * (max[2] - min[2])),
    ];
    let (slab, in_cell) = cell_fit(&[(centre, half)], 0.0, scope, fidelity)?;
    Some((slab[0], in_cell))
}

/// The prim an array frame's content evaluates, when that is all it does: only
/// point pushes and pops, stacked arrays and mirrors surround it. The bool says
/// whether a mirror does, which the reach stamp cannot measure through.
pub(crate) fn lone_prim(content: &[InstructionEntry]) -> Option<(usize, bool)> {
    let mut prim = None;
    let mut mirrored = false;
    for ins in content {
        match Opcode::try_from(ins.op_type as u32).ok()? {
            Opcode::PushPoint | Opcode::PopPoint | Opcode::Array => {}
            Opcode::Mirror => mirrored = true,
            Opcode::EvalPrim if prim.is_none() => prim = Some(usize::try_from(ins.idx).ok()?),
            _ => return None,
        }
    }
    prim.map(|prim| (prim, mirrored))
}

/// The half widths of the slabs that hold `boxes` from the slot origin, and
/// whether they stay in one copy's own cell. `None` for a slot with no cell.
fn cell_fit(
    boxes: &[OrientedBox],
    pad: f64,
    scope: &ScopeEntry,
    fidelity: f64,
) -> Option<([f64; 2], bool)> {
    let origin = Vector3::from(scope.origin);
    // Each box's centre and half width across a direction, from the slot
    // origin (the direction is normalized here; `None` for a null one).
    let across = |dir: [f64; 3]| -> Option<Vec<(f64, f64)>> {
        let dir = Vector3::from(dir);
        let len = dir.norm();
        (len.is_finite() && len > 1e-9).then(|| {
            let unit = dir / len;
            boxes
                .iter()
                .map(|(centre, half)| {
                    (
                        (centre - origin).dot(&unit),
                        half.iter().map(|h| h.dot(&unit).abs()).sum::<f64>(),
                    )
                })
                .collect()
        })
    };
    // Half width of the slab about the origin that holds every box.
    let widest = |spans: &[(f64, f64)]| {
        spans
            .iter()
            .map(|(mid, wide)| mid.abs() + wide)
            .fold(0.0f64, f64::max)
            + pad
    };

    let count = scope.flags;
    match scope.kind {
        ScopeKind::Array => {
            // One slab, across the offset direction; the offset's length is
            // the spacing. In its cell: within half a spacing of the origin.
            let reach = widest(&across(scope.axis_x)?);
            let spacing = Vector3::from(scope.axis_x).norm();
            Some((
                [reach, 0.0],
                reach <= 0.5 * spacing * (1.0 + CELL_TOLERANCE),
            ))
        }
        ScopeKind::CircleArray => {
            // (rotation axis, u, v); the pivot is `radius` back along u. In
            // its cell: inside the wedge half a sector either side of u,
            // which the box is when its inner face is past the pivot and its
            // widest v, seen from there, stays under the half-sector angle.
            let along_u = across(scope.axis_y)?;
            let along_v = across(scope.axis_z)?;
            let radius = f64::from(scope.blend_radius);
            let inner = along_u
                .iter()
                .map(|(mid_u, wide_u)| radius + mid_u - wide_u)
                .fold(f64::INFINITY, f64::min)
                - pad;
            let widest_v = widest(&along_v);
            let half_sector = std::f64::consts::PI / f64::from(count.max(2));
            let in_cell = inner > 0.0
                && (count <= 2 || widest_v <= inner * half_sector.tan() * (1.0 + CELL_TOLERANCE));
            let in_cell = in_cell
                && circle_window_covers(
                    f64::from(scope.array_smooth),
                    fidelity,
                    inner,
                    f64::from(scope.blend_radius),
                    count,
                );
            Some(([widest(&along_u), widest_v], in_cell))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eas3l_schema::opcodes::{
        OP_ARRAY, OP_BOOLEAN, OP_EVAL_PRIM, OP_MIRROR, OP_POP_POINT, OP_PUSH_POINT, OP_TWIST,
    };

    fn ins(op: u32, idx: i32) -> InstructionEntry {
        InstructionEntry {
            op_type: op as i32,
            idx,
            ..Default::default()
        }
    }

    /// A box of half size `half` centred on `centre`, turned `turn` radians
    /// about Z, as `transform::resolve_prim` hands it over (column-major
    /// world → local inverse; the world box is not read here).
    fn prim(centre: [f64; 3], half: [f32; 3], turn: f64, fidelity: f32) -> PrimIR {
        let (s, c) = turn.sin_cos();
        // local = R(-turn) · (world − centre)
        let tx = -(c * centre[0] + s * centre[1]);
        let ty = -(-s * centre[0] + c * centre[1]);
        let inv = [
            c, -s, 0.0, 0.0, // column 0
            s, c, 0.0, 0.0, // column 1
            0.0, 0.0, 1.0, 0.0, // column 2
            tx, ty, -centre[2], 1.0, // column 3
        ];
        PrimIR {
            obj: crate::ir::ObjectId(0),
            inv_matrix: inv.map(|v| v as f32),
            prim_type: eas3l_schema::primitives::PRIM_BOX,
            rounding: 0.0,
            profile: 0.0,
            chamfer_smooth: 0.0,
            shape_param: 0.0,
            bevel: 0.0,
            bevel_profile: 0.0,
            bevel_chamfer_smooth: 0.0,
            half_extents: half,
            bbox_min: [-9.0; 3],
            bbox_max: [9.0; 3],
            min_scale: 1.0,
            dist_fidelity: fidelity,
            curve_cyclic: false,
            curve_vert_start: 0,
            curve_vert_count: 0,
            taper: 0.0,
            material_color: [1.0; 3],
            material_blend: 0.0,
            material_mix: 0.0,
            curve_plane_matrix: None,
            grid: crate::ir::MeshGridRef::default(),
        }
    }

    /// A LINE scope of `count` copies stepping `step` along x.
    fn line(step: f64, count: i32) -> ScopeEntry {
        ScopeEntry {
            kind: ScopeKind::Array,
            origin: [0.0; 3],
            axis_x: [step, 0.0, 0.0],
            axis_y: [0.0; 3],
            axis_z: [0.0; 3],
            flags: count,
            flip_flags: 0,
            blend_radius: 0.0,
            array_smooth: 0.0,
            pad5: 0,
        }
    }

    /// A CIRCLE scope about z (u = x, v = y) of `count` copies on a ring of
    /// `radius`.
    fn circle(radius: f32, count: i32) -> ScopeEntry {
        ScopeEntry {
            kind: ScopeKind::CircleArray,
            origin: [0.0; 3],
            axis_x: [0.0, 0.0, 1.0],
            axis_y: [1.0, 0.0, 0.0],
            axis_z: [0.0, 1.0, 0.0],
            flags: count,
            flip_flags: 1,
            blend_radius: radius,
            array_smooth: 0.0,
            pad5: 0,
        }
    }

    fn stamped(prim: &PrimIR, scope: ScopeEntry) -> InstructionEntry {
        let mut tape = [
            ins(OP_PUSH_POINT, 0),
            ins(OP_ARRAY, 0),
            ins(OP_EVAL_PRIM, 0),
            ins(OP_POP_POINT, 0),
        ];
        stamp_array_reach(std::slice::from_ref(prim), &[scope], &mut tape);
        // Nothing but the array is touched.
        for other in [tape[0], tape[2], tape[3]] {
            assert_eq!(
                (other.aux1, other.aux2, other.profile, other.smooth),
                (0.0, 0.0, 0.0, 0.0)
            );
        }
        tape[1]
    }

    fn lanes(ins: InstructionEntry) -> (f32, f32, f32, f32) {
        (ins.aux1, ins.profile, ins.smooth, ins.aux2)
    }

    const NONE: (f32, f32, f32, f32) = (0.0, 0.0, 0.0, 0.0);

    #[test]
    fn copies_that_stay_in_their_cells_are_not_stamped() {
        let unit = prim([0.0; 3], [0.5; 3], 0.0, 1.0);
        // Apart, and exactly side by side (the default relative offset).
        assert_eq!(lanes(stamped(&unit, line(1.5, 6))), NONE);
        assert_eq!(lanes(stamped(&unit, line(1.0, 6))), NONE);
        // Side by side with the last bit of the offset on the short side.
        assert_eq!(
            lanes(stamped(&unit, line(f64::from(1.0f32 - f32::EPSILON), 6))),
            NONE
        );
        // A ring wide enough that every box stays in its wedge.
        assert_eq!(lanes(stamped(&unit, circle(3.0, 8))), NONE);
        // Two copies: each has a half plane to itself.
        assert_eq!(lanes(stamped(&unit, circle(0.6, 2))), NONE);
    }

    #[test]
    fn overlapping_line_copies_get_the_ball_and_the_offset_slab() {
        let unit = prim([0.0; 3], [0.5; 3], 0.0, 0.5);
        let (ball, slab, none, fidelity) = lanes(stamped(&unit, line(0.4, 6)));
        let pad = BBOX_PADDING;
        let want_ball = 0.75f64.sqrt() + pad * 3.0f64.sqrt();
        assert!(f64::from(ball) >= want_ball && f64::from(ball) - want_ball < 1e-6);
        assert!(f64::from(slab) >= 0.5 + pad && f64::from(slab) - (0.5 + pad) < 1e-6);
        assert_eq!((none, fidelity), (0.0, 0.5));
    }

    #[test]
    fn a_turned_box_is_measured_along_its_own_axes() {
        // A slat, long across the array and thin along it, on an object
        // turned 30 degrees with its array: the slab is the slat's thickness,
        // not the width of the world box around the turned slat.
        let turn = 30f64.to_radians();
        let (s, c) = turn.sin_cos();
        let slat = prim([0.0; 3], [0.05, 2.0, 0.3], turn, 1.0);
        let mut along = line(0.5, 9);
        along.axis_x = [0.5 * c, 0.5 * s, 0.0];
        assert_eq!(
            lanes(stamped(&slat, along.clone())),
            NONE,
            "slats 0.5 apart do not overlap"
        );
        // Pulled closer than they are thick, they do — and the slab is still
        // the thickness.
        along.axis_x = [0.08 * c, 0.08 * s, 0.0];
        let (_ball, slab, _none, _fidelity) = lanes(stamped(&slat, along));
        let want = 0.05 + BBOX_PADDING;
        assert!(
            f64::from(slab) >= want - 1e-6 && f64::from(slab) - want < 1e-5,
            "slab {slab}"
        );
    }

    #[test]
    fn a_ring_over_its_pivot_or_out_of_its_wedge_gets_both_slabs() {
        let unit = prim([0.0; 3], [0.5; 3], 0.0, 1.0);
        let pad = BBOX_PADDING;
        // The box reaches back over the pivot (0.3 < 0.5).
        let (ball, across_u, across_v, fidelity) = lanes(stamped(&unit, circle(0.3, 5)));
        assert!(f64::from(ball) >= 0.75f64.sqrt());
        assert!((f64::from(across_u) - (0.5 + pad)).abs() < 1e-6);
        assert!((f64::from(across_v) - (0.5 + pad)).abs() < 1e-6);
        assert_eq!(fidelity, 1.0);
        // Clear of the pivot, but wider than its wedge: 0.5 across at 1.0
        // from the pivot is 26.6 degrees, a sector of eight is 22.5 either
        // side.
        assert_ne!(lanes(stamped(&unit, circle(1.5, 8))), NONE);
        assert_eq!(lanes(stamped(&unit, circle(1.5, 6))), NONE);
    }

    #[test]
    fn a_blend_past_the_sector_window_takes_the_reach_path() {
        // Eight unit boxes on a ring of 3: each stays in its wedge, 2.5 out
        // from the pivot. A blend the ±w sector window covers leaves the
        // array on the per-cell path; one that reaches copies outside it
        // (towards the pivot the sectors narrow) is stamped.
        let unit = prim([0.0; 3], [0.5; 3], 0.0, 1.0);
        let blended = |k: f32| {
            let mut scope = circle(3.0, 8);
            scope.array_smooth = k;
            lanes(stamped(&unit, scope))
        };
        assert_eq!(blended(0.3), NONE);
        assert_eq!(blended(1.5), NONE);
        assert_ne!(blended(2.0), NONE);
        // Six copies and a blend wide enough for ±3: the window is the ring.
        let mut all = circle(3.0, 6);
        all.array_smooth = 8.0;
        assert_eq!(lanes(stamped(&unit, all)), NONE);
    }

    #[test]
    fn an_off_centre_prim_is_measured_from_the_slot_origin() {
        // The prim sits 0.3 along the offset from the slot origin: it leaves
        // the cell on that side well before it is as wide as the spacing.
        let off = prim([0.3, 0.0, 0.0], [0.3, 0.3, 0.3], 0.0, 1.0);
        assert_eq!(lanes(stamped(&off, line(1.25, 4))), NONE);
        let (ball, slab, _none, _fidelity) = lanes(stamped(&off, line(1.0, 4)));
        assert!((f64::from(slab) - (0.6 + BBOX_PADDING)).abs() < 1e-6);
        let corner = (0.6f64 * 0.6 + 0.09 + 0.09).sqrt() + BBOX_PADDING * 3.0f64.sqrt();
        assert!((f64::from(ball) - corner).abs() < 1e-6);
    }

    #[test]
    fn a_fold_between_the_array_and_its_prim_leaves_the_reach_unknown() {
        let unit = prim([0.0; 3], [0.5; 3], 0.0, 1.0);
        let mut mirror = line(0.4, 6);
        mirror.kind = ScopeKind::Mirror;
        let scopes = [line(0.4, 6), mirror];
        for between in [OP_MIRROR, OP_TWIST] {
            let mut tape = [
                ins(OP_ARRAY, 0),
                ins(OP_PUSH_POINT, 0),
                ins(between, 1),
                ins(OP_EVAL_PRIM, 0),
            ];
            // A stale stamp must be cleared, not kept.
            tape[0].aux1 = 9.0;
            tape[0].aux2 = 1.0;
            tape[0].profile = 3.0;
            tape[0].smooth = 3.0;
            stamp_array_reach(std::slice::from_ref(&unit), &scopes, &mut tape);
            assert_eq!(lanes(tape[0]), NONE, "op {between}");
        }
    }

    /// The lanes of a two-array stack `[outer, inner, prim]`: (outer, inner).
    fn stacked(
        prim: &PrimIR,
        inner: ScopeEntry,
        outer: ScopeEntry,
    ) -> ((f32, f32, f32, f32), (f32, f32, f32, f32)) {
        let mut tape = [
            ins(OP_PUSH_POINT, 0),
            ins(OP_ARRAY, 1),
            ins(OP_PUSH_POINT, 0),
            ins(OP_ARRAY, 0),
            ins(OP_EVAL_PRIM, 0),
            ins(OP_POP_POINT, 0),
            ins(OP_POP_POINT, 0),
        ];
        stamp_array_reach(std::slice::from_ref(prim), &[inner, outer], &mut tape);
        (lanes(tape[1]), lanes(tape[3]))
    }

    /// `step` along y instead of x.
    fn line_y(step: f64, count: i32) -> ScopeEntry {
        let mut scope = line(step, count);
        scope.axis_x = [0.0, step, 0.0];
        scope
    }

    #[test]
    fn a_stacked_array_is_measured_over_every_inner_copy() {
        // Three unit boxes along x, the row repeated along y.
        let unit = prim([0.0; 3], [0.5; 3], 0.0, 1.0);
        let pad = BBOX_PADDING;
        // Rows side by side stay in their cells; so do the boxes in a row.
        assert_eq!(stacked(&unit, line(1.0, 3), line_y(1.0, 4)), (NONE, NONE));
        // Rows 0.8 apart overlap: the outer slab is the row's half height,
        // the ball reaches the row's far corner. The inner array is not
        // touched by it.
        let ((ball, slab, none, fidelity), inner) = stacked(&unit, line(1.0, 3), line_y(0.8, 4));
        assert_eq!(inner, NONE);
        assert!((f64::from(slab) - (0.5 + pad)).abs() < 1e-6, "slab {slab}");
        let corner = 6.75f64.sqrt() + pad * 3.0f64.sqrt();
        assert!((f64::from(ball) - corner).abs() < 1e-6, "ball {ball}");
        assert_eq!((none, fidelity), (0.0, 1.0));
        // Both overlapping: each array gets its own lanes.
        let (outer, inner) = stacked(&unit, line(0.6, 3), line_y(0.8, 4));
        assert_ne!(outer, NONE);
        assert_ne!(inner, NONE);
    }

    #[test]
    fn an_inner_blend_widens_the_stacked_content() {
        let unit = prim([0.0; 3], [0.5; 3], 0.0, 1.0);
        // Rows 1.1 apart stay in their cells (0.5 of 0.55)...
        assert_eq!(stacked(&unit, line(1.0, 3), line_y(1.1, 4)).0, NONE);
        // ...until a blend between the row's boxes can sink the field 0.1
        // under them: the row is measured 0.6 high.
        let mut blended = line(1.0, 3);
        blended.array_smooth = 0.2;
        let ((_ball, slab, _none, _fidelity), _inner) = stacked(&unit, blended, line_y(1.1, 4));
        assert!(
            (f64::from(slab) - (0.6 + BBOX_PADDING)).abs() < 1e-6,
            "slab {slab}"
        );
    }

    #[test]
    fn a_stacked_ring_is_measured_at_every_turn() {
        // Five unit boxes on a ring of 0.3 (over the pivot), the ring
        // repeated 0.4 apart along its own axis: every turned box is inside
        // the ball, and the slab along z is the boxes' half height.
        let unit = prim([0.0; 3], [0.5, 0.5, 0.25], 0.0, 1.0);
        let mut along_z = line(0.4, 3);
        along_z.axis_x = [0.0, 0.0, 0.4];
        let ((ball, slab, none, _fidelity), inner) = stacked(&unit, circle(0.3, 5), along_z);
        assert_ne!(inner, NONE);
        assert!(
            (f64::from(slab) - (0.25 + BBOX_PADDING)).abs() < 1e-6,
            "slab {slab}"
        );
        assert_eq!(none, 0.0);
        // The far corner of the box at angle 0 (centre 0.3 out along x).
        let far = (0.8f64 * 0.8 + 0.25 + 0.0625).sqrt();
        assert!(f64::from(ball) >= far, "ball {ball} under {far}");
    }

    #[test]
    fn a_mirrored_line_inside_leaves_the_outer_reach_unknown() {
        let unit = prim([0.0; 3], [0.5; 3], 0.0, 1.0);
        let mut mirrored = line(1.0, 3);
        mirrored.flip_flags = 2;
        assert_eq!(stacked(&unit, mirrored, line_y(0.8, 4)).0, NONE);
    }

    #[test]
    fn a_singular_prim_or_a_missing_one_leaves_the_reach_unknown() {
        let scopes = [line(0.4, 6)];
        let unit = prim([0.0; 3], [0.5; 3], 0.0, 1.0);
        // No fidelity.
        assert_eq!(
            lanes(stamped(&prim([0.0; 3], [0.5; 3], 0.0, 0.0), line(0.4, 6))),
            NONE
        );
        // A transform that does not invert.
        let mut flat = unit.clone();
        flat.inv_matrix = [0.0; 16];
        assert_eq!(lanes(stamped(&flat, line(0.4, 6))), NONE);
        // Prim index past the list, slot index past the table, tape ends.
        let mut tape = [ins(OP_ARRAY, 0), ins(OP_EVAL_PRIM, 3)];
        stamp_array_reach(std::slice::from_ref(&unit), &scopes, &mut tape);
        assert_eq!(lanes(tape[0]), NONE);
        let mut tape = [ins(OP_ARRAY, 2), ins(OP_EVAL_PRIM, 0)];
        stamp_array_reach(std::slice::from_ref(&unit), &scopes, &mut tape);
        assert_eq!(lanes(tape[0]), NONE);
        let mut tape = [ins(OP_EVAL_PRIM, 0), ins(OP_BOOLEAN, 0), ins(OP_ARRAY, 0)];
        stamp_array_reach(std::slice::from_ref(&unit), &scopes, &mut tape);
        assert_eq!(lanes(tape[2]), NONE);
    }

    #[test]
    fn a_fidelity_above_one_is_not_trusted_past_one() {
        let unit = prim([0.0; 3], [0.5; 3], 0.0, 3.0);
        assert_eq!(stamped(&unit, line(0.4, 6)).aux2, 1.0);
    }
}
