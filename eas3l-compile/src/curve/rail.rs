//! CURVE_RAIL (15) — the rail buffer: a closed section swept along a path.
//!
//! The rail is the UNION of the path's pieces, each the section carried along
//! one piece and held between the two planes at its ends — the plane square
//! to the path at a smooth joint, the bisector plane at a corner (a miter),
//! a flat cap at an open path's end. `sd_curve_rail` (sdf) and `sdCurveRail`
//! (WGSL) walk the rows packed here; see the kernel's doc for the field.
//!
//! What happens at build time:
//!
//! * **The section.** A lobe pattern round the path, given as a LINE in the
//!   unit square ([`RailSection`]): `x` runs across a sector — half a lobe
//!   with the mirror, a whole one without — and `y` is the radius, from
//!   `inner` (0) to 1. The square's diagonal is the STAR's edge, the
//!   straight line from a lobe's tip to the valley beside it, and a point
//!   is placed on that edge at `x` and moved along its own radius by its
//!   height over the diagonal ([`Section::place`]): on the two axes `y` is
//!   the radius itself, the line from corner to corner is a star's straight
//!   side whatever the sides and the inner radius, and a smooth line stays
//!   smooth. The placed points are thinned
//!   to the few a tolerance needs (a straight stretch keeps its two ends)
//!   and packed as EDGES of the unit section in that sector, run on into the
//!   neighbouring sectors as far as a sample folded into this one can need:
//!   one mirrored edge at either end with the mirror; the sectors before and
//!   after without it. A sample then costs the sector's own edges, whatever
//!   the number of lobes.
//! * **A free outline.** One lobe without the mirror is no lobe pattern but
//!   an OUTLINE of the user's own ([`RailSection::is_outline`]: a rectangle,
//!   a Points section): the line is the closed outline itself, in section
//!   radii, and the whole turn is the one sector — nothing repeated, nothing
//!   folded (the kernels turn a sample by whole turns only). Its edges are
//!   the outline's, every corner its own.
//! * **The rounding.** The shape's rounding rounds the section's corners —
//!   the edges that run ALONG the rail ([`RailSection::round`]): every
//!   corner of the outline is cut back by a fillet's setback, `r *
//!   tan(turn / 2)` held to half of each edge it sits on (the Ngon's rule),
//!   and replaced by an ARC the kernels measure as the circle it is — a
//!   chamfer by its chord. An arc is one edge, round at any distance.
//! * **The joints.** Not every point of the line is a corner
//!   ([`RailSection::joints`]): a point of a curved stretch — a flower's
//!   petal, a Custom line's smooth handle — is drawn as the widest arc it
//!   can take (the rounding's rule at [`ROUND_MAX`]), rounding or not, so
//!   the stretch is one smooth run of arcs; a mirrored line's end on its
//!   axis in the middle of one straight run across it — a gear's tooth tip
//!   and root — is left out of the walk, so the corners at the run's ends
//!   have all of it. A Section draws the same joints ([`rail_section_joints`]).
//! * **Scale and twist by arc length.** A point's scale and twist become one
//!   slope per point (the tube's monotone Fritsch-Carlson rule) and each
//!   segment's asked value the cubic Hermite through them in arc length —
//!   never past its two points, an even turn between two points.
//! * **Tame pieces.** Every segment is split until a piece turns less than
//!   45 degrees, its control legs are alike (the tube's test) and one cubic
//!   in the piece's own parameter carries its scale and its twist.
//! * **Frames.** The path's rotation-minimising frame is carried along the
//!   SEGMENTS in fine steps (double reflection), whatever pieces they are
//!   split into, and across a corner by the rotation that takes one tangent
//!   to the other — which moves the section's own two axes exactly as the
//!   mirror in the bisector plane does. A piece ships that frame's normal at
//!   its start. Along the piece the kernel carries it by ONE rotation, from
//!   the start tangent to the tangent at hand; what that leaves it short of
//!   the fine frame at the piece's end (nothing on a piece that stays in a
//!   plane) is added to the piece's twist, so neighbours agree at their
//!   joint and the section does not move when a split changes. On a loop the
//!   frame does not come home: the angle it is out by is spread evenly round
//!   the loop as twist.
//! * **Joints.** Where two pieces meet at an angle each ships the lean of
//!   their shared plane: the sine of half the turn times the direction of
//!   the corner's outer side in that end's frame. An open path's two ends
//!   are marked as caps.
//! * **Bounds.** A piece's `bound` is its largest scale times what its
//!   miters add (a miter's tip stands `1 / cos(half turn)` out, cut at
//!   `sqrt(1 + MITER_LIMIT^2)` past a turn of 120 degrees): the radius of
//!   the tube round its centre line that holds all of it. The kernel prunes
//!   on it and never reads less than the distance to a tube that much wide
//!   and, on a rail that twists or changes scale, a little more (the
//!   kernel's `RAIL_TUBE_PAD`: the tube's distance must not take over from
//!   the scaled section at the surface itself) — which is what the
//!   shape's box must hold ([`rail_reach`]).
//! * **The stretch.** The section at the closest point of the centre line is
//!   the distance to a straight prism. A twist turns the solid's surface at
//!   up to `radius * twist rate`, a changing scale moves it at up to the
//!   scale's slope, and a bend divides both by `1 - curvature * distance`:
//!   the field's gradient is at most `sqrt(1 + (slope^2 + (radius * rate)^2)
//!   / (1 - curvature * distance)^2)`. The builder takes that over the whole
//!   path, at twice a piece's bound from its centre line (as far as the
//!   kernel trusts the section), and ships its inverse. A rail with neither
//!   twist nor scale change ships exactly 1.
//!
//! Row layout (`[f32; 4]` each, positions centred on the prim `bbox_center`):
//!
//! ```text
//! 0                      (n_pieces, n_groups, group_size, bound_max)   header
//! 1                      (n_edges, sides, inv_lip, centre)
//!                        n_edges = the edge ROWS: the straight edges, then
//!                                 two rows an arc
//!                        sides  = the lobe count, NEGATIVE without the mirror
//!                        centre = the unit section's distance at its own
//!                                 centre: negative (a depth) for a section
//!                                 that holds the path
//! then 1 row per edge:   (a.xy, b.xy)        the unit section, one sector
//! then 2 rows per arc:   (a.xy, b.xy) (c.xy, r, 0)   the minor arc from a
//!                        to b round c: a rounded corner
//! then 2 rows per group: (lo.xyz, 0) (hi.xyz, 0)                    group box
//!                        the FIRST group's lo row ends in the width of the
//!                        section's thinnest lobe or gap, in section radii
//!                        (for whoever sizes the bake's cells, through
//!                        [`rail_extent`] — the kernels do not read it);
//!                        its hi row ends in the number of arcs (0 for a
//!                        section with no rounding: the rows it always had)
//! then 8 rows per piece:
//!   +0  (P0.xyz, dev)    dev   = how far the piece strays from its chord
//!   +1  (e.xyz,  bound)  e     = P3 - P0
//!   +2  (c1.xyz, s0)     C(t)  = P0 + t(c1 + t(c2 + t c3)),  c3 = e - c1 - c2
//!   +3  (c2.xyz, s1)     S(t)  = s0 + t(s1 + t(s2 + t s3))        the scale
//!   +4  (s2, s3, w0, w1) W(t)  = w0 + t(w1 + t(w2 + t w3))        the twist
//!   +5  (w2, w3, ends, keep)   ends = start + 2 * end: 0 a joint, 1 a cap
//!                        keep = half the section's width (section radii)
//!                               when the scale moves the width alone
//!                               ([`RailSection::keep_height`]), else 0
//!   +6  (N0.xyz, 0)      the frame's normal at t = 0
//!   +7  (h0.xy, h1.xy)   the joint plane's lean at the start / at the end
//! ```
//!
//! Scales and bounds in the rows are RELATIVE; the prim's `tube_radius`
//! multiplies them at evaluation. Twists are radians.
//!
//! * **Keeping the height.** A Line's section keeps its height
//!   ([`RailSection::keep_height`]): a point's scale `S` moves its width
//!   alone. The kernels read the section at `tube_radius`, not `tube_radius *
//!   S`, and slide a sample's binormal coordinate `y` (in the section's own
//!   frame, past the twist) to `sign(y) * max(|y| + keep * (1 - S), 0)`:
//!   the section cut along its normal axis, its two halves moved together
//!   (or apart, a straight band put between them). Exact while the slide
//!   leaves the corners whole; past them (a rounded Line thinner than its
//!   corners) the corners' outer parts meet at the axis, a bound. A piece's
//!   `bound` reaches at least one section radius, and a miter is cut at
//!   `MITER_LIMIT * max(S, 1)`.

use eas3l_sdf::primitives::RAIL_TUBE_PAD;

use super::tube::{
    arc_between, dist_to_chord, dot, group_size, halves, is_tame, len, lerp, radius_slopes,
    straighten, sub, velocity, Seg3,
};

/// Segments past this are dropped (the tube's cap).
const MAX_RAIL_SEGMENTS: usize = 256;

/// Splits per segment are capped at `2^MAX_SPLIT_DEPTH` pieces.
const MAX_SPLIT_DEPTH: u32 = 3;

/// Steps of the fine frame per segment: eight to the smallest piece.
const FRAME_STEPS: usize = 8 << MAX_SPLIT_DEPTH;

/// Rows before the section's edges, per group box and per piece.
pub const RAIL_HEAD_ROWS: usize = 2;
pub const RAIL_GROUP_ROWS: usize = 2;
pub const RAIL_PIECE_ROWS: usize = 8;

/// A piece's scale may miss the asked one by this fraction of it (of
/// [`FIT_FLOOR`] times the largest point scale, where it is smaller than
/// that), its twist by [`TWIST_FIT`] radians, before the piece is split.
const SCALE_FIT: f64 = 0.02;
const FIT_FLOOR: f64 = 0.05;
const TWIST_FIT: f64 = 0.005;

/// A joint whose squared sine of half its turn is under this is smooth.
const SMOOTH_SIN2: f64 = 1e-10;

/// The kernels' miter limit: past this squared sine of half the turn (60
/// degrees) a miter's tip is cut square, `MITER_LIMIT` section radii out.
const MITER_SIN2: f64 = 0.75;
const MITER_LIMIT: f64 = 2.0;

/// The most points the section's line keeps for one sector
/// ([`rail_section_outline`] says when a line had to be thinned further to
/// fit), and how far the kept points may stray from the line, in section
/// radii, before that.
pub const RAIL_SECTION_POINTS: usize = 24;
const SECTION_FIT: f64 = 1.5e-3;
/// The most points a free outline keeps ([`RailSection::is_outline`]): each
/// of its corners is an edge and an arc of the walk, and the kernels walk
/// 160 at most (`RAIL_MAX_EDGES`). One with more is thinned to that many,
/// and says so ([`rail_section_outline`]).
pub const RAIL_OUTLINE_POINTS: usize = 64;

/// A rounding under this many section radii rounds nothing, and a corner
/// whose fillet would be smaller than it stays sharp.
const ROUND_MIN: f64 = 1e-5;
/// The widest arc a corner is given, in section radii: past it a corner
/// that takes one at all is all but straight, and the rows' f32 would
/// measure a wider circle no better than a line.
const ROUND_MAX: f64 = 4.0;
/// A corner that turns less than this (radians) is none, and one folded
/// back to within it of a half turn has no fillet.
const TURN_MIN: f64 = 1e-3;
/// A line's END meets its mirror image (or the next sector's line) there:
/// it is a point of a curve ([`JOINT_SMOOTH`]) or the middle of a straight
/// run ([`JOINT_NONE`]) only where the outline turns less than this there,
/// 30 degrees — a gear of few teeth has tips too round to flatten (a
/// Section's rule), and a star's tip stays a tip whatever the handle of a
/// Custom line's end; anything more is a corner.
const END_TURN_MAX: f64 = std::f64::consts::FRAC_PI_6;
/// The display outline's arcs: a chord strays this far from its arc at
/// most, in section radii, and turns no more than `OUTLINE_STEP`.
const OUTLINE_FIT: f64 = 5e-4;
const OUTLINE_STEP: f64 = std::f64::consts::PI / 12.0;
const OUTLINE_STEPS_MAX: usize = 48;

/// The stretch bound is taken with at least this much of `1 - curvature *
/// distance` left, and capped: past either the section is wider than the
/// bend it turns through and the inside of the bend folds.
const BEND_ROOM_MIN: f64 = 0.25;
const LIP_MAX: f64 = 4.0;

/// The widest the tube the kernel holds the field over can be, in piece
/// bounds: `RAIL_TUBE_PAD * (1 - inv_lip)` over the bound, at the smallest
/// `inv_lip` the builder ships.
const TUBE_FAT_MAX: f64 = 1.0 + RAIL_TUBE_PAD * (1.0 - 1.0 / LIP_MAX);
/// Control values of a piece's scale or twist this close are the same: the
/// piece is plain, and stretches nothing.
const PLAIN_EPS: f64 = 1e-9;

const EPS: f64 = 1e-12;

/// The section of a rail: `sides` lobes round the path, each the `line` in
/// the unit square — `(x, y)` with `x` across a sector (0 on a lobe's axis;
/// 1 on the valley's axis with `mirror`, on the next lobe's axis without)
/// and `y` the radius, from `inner` (0) to the outer radius (1), measured
/// so that the square's diagonal is a star's straight side
/// ([`Section::place`]). Fewer than two points is that diagonal, from `(0,
/// 1)` to `(1, 0)`: a star.
///
/// `round` rounds the corners of the outline that makes — the edges that
/// run along the rail — by that radius, in SECTION radii (the prim's
/// `rounding` over its `tube_radius`: a point's scale scales the section,
/// its rounded corners with it); 0 rounds nothing. `profile` is the prim's
/// rounding profile: 0 the arc, 1 a chamfer (the arc's chord), 2 / 3 / 4
/// (sharp / soft / tight) a tighter arc — the setback the Ngon's corner of
/// that name has (`BLEND_C`).
///
/// `joints` says, per point of `line`, what the outline does there
/// ([`JOINT_CORNER`], [`JOINT_SMOOTH`], [`JOINT_NONE`]): a flower's petal
/// and a Custom line's smooth handles are curved stretches, drawn as arcs,
/// and a gear's tooth tip and root, cut in two by their axes, are one
/// straight run each. Not one per point (empty): every point a corner, the
/// section as it always was.
///
/// One lobe without the mirror is a free OUTLINE instead ([`Self::
/// is_outline`]): `line` is the closed outline itself, in section radii —
/// `x` along the path frame's normal (where a lobe's axis points), `y` along
/// its binormal — held inside the unit circle by its farthest point, and
/// `inner` is not read. Its points are corners but where `joints` says a
/// curved stretch's.
///
/// `keep_height` makes a point's scale move the section's WIDTH alone — its
/// extent along the frame's binormal — and keep its height along the
/// normal: a Line's stroke gets thinner or wider, never lower. The section
/// is cut along its own normal axis and its two halves slid apart or
/// together by the scale ([`rail_keep_width`]), so a straight side stays
/// straight and a rounded corner keeps its radius. Only a free outline
/// symmetric about that axis keeps its height (a rectangle); any other
/// section ignores the flag.
#[derive(Clone, Copy, Debug)]
pub struct RailSection<'a> {
    pub line: &'a [[f64; 2]],
    pub sides: u32,
    pub inner: f64,
    pub mirror: bool,
    pub round: f64,
    pub profile: u32,
    pub smooth: f64,
    pub joints: &'a [u8],
    pub keep_height: bool,
}

impl RailSection<'_> {
    /// The star a new Rail shows: five lobes, the valleys at half the radius.
    pub const STAR: RailSection<'static> = RailSection {
        keep_height: false,
        smooth: 0.0,
        line: &[],
        sides: 5,
        inner: 0.5,
        mirror: true,
        round: 0.0,
        profile: 0,
        joints: &[],
    };

    /// Whether the section is a free outline: one lobe and no mirror, so the
    /// whole turn is its one sector. (A lobe pattern without the mirror has
    /// two lobes at least.)
    #[must_use]
    pub fn is_outline(&self) -> bool {
        !self.mirror && self.sides == 1
    }
}

/// A point of the section's line where the outline turns a CORNER: the
/// shape's rounding rounds it ([`RailSection::round`]).
pub const JOINT_CORNER: u8 = 0;
/// A point of a curved stretch — a flower's petal, a Custom line's smooth
/// handle: the line was sampled there, and the joint is drawn as the
/// widest arc it can take ([`ROUND_MAX`], held to half of each of its two
/// edges), so the stretch is one smooth run of arcs, never facets.
pub const JOINT_SMOOTH: u8 = 1;
/// No joint: an end of a MIRRORED line on its axis that is the middle of
/// one straight run across it — a gear's tooth tip, its root. The run is
/// one edge, and the corners at its two ends have the whole of it. (A
/// Section draws them so: `engine/section_path.py`.) Anywhere else, and
/// where the run turns [`END_TURN_MAX`] or more there, a corner.
pub const JOINT_NONE: u8 = 2;

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let l = len(a).max(EPS);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// `normal` (square to the unit tangent `from`) carried to the unit tangent
/// `to` by the rotation that takes one to the other — the kernels'
/// `rail_carry`. A full reversal has no such rotation: the normal stays.
fn carry(normal: [f64; 3], from: [f64; 3], to: [f64; 3]) -> [f64; 3] {
    let k = dot(normal, to) / (1.0 + dot(from, to)).max(1e-6);
    [
        normal[0] - k * (from[0] + to[0]),
        normal[1] - k * (from[1] + to[1]),
        normal[2] - k * (from[2] + to[2]),
    ]
}

/// `normal` made square to the unit tangent `tan`, and unit.
fn squared(normal: [f64; 3], tan: [f64; 3]) -> [f64; 3] {
    let k = dot(normal, tan);
    unit([
        normal[0] - k * tan[0],
        normal[1] - k * tan[1],
        normal[2] - k * tan[2],
    ])
}

/// The frame normal a path starts with: local Z brought square to the
/// tangent — a lobe points up from a path that runs level — and local X for
/// a path that starts straight up or down.
fn first_normal(tan: [f64; 3]) -> [f64; 3] {
    let up = if tan[2].abs() > 0.999 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    squared(up, tan)
}

// --- the section ---------------------------------------------------------------

/// The built section: the kernel's edges, and the whole outline.
struct Section {
    /// `(a.xy, b.xy)` per straight edge, in the sector the kernels fold into.
    edges: Vec<[f64; 4]>,
    /// `(a.xy, b.xy)`, `(c.xy, r, 0)` per arc — a rounded corner — there.
    arcs: Vec<[[f64; 4]; 2]>,
    /// The lobe count, negative without the mirror.
    sides: f64,
    /// The closed outline of the unit section, counter-clockwise from the
    /// first lobe's axis; an arc as the chords [`OUTLINE_FIT`] allows.
    outline: Vec<[f64; 2]>,
    /// That outline before any rounding — its joints — and what each is
    /// ([`JOINT_CORNER`] ...): a joint that is none sits on its axis, in
    /// the middle of the straight run across it.
    joints: Vec<[f64; 2]>,
    joint_kinds: Vec<u8>,
    /// The section's distance at its own centre: negative, its depth, when
    /// it holds it.
    centre: f64,
    /// How wide the thinnest thing of the section is at half its depth — a
    /// lobe, or the gap between two — in section radii.
    thin: f64,
    /// The line had to be thinned past [`SECTION_FIT`] to fit
    /// [`RAIL_SECTION_POINTS`].
    coarse: bool,
}

fn rotated(p: [f64; 2], angle: f64) -> [f64; 2] {
    let (s, c) = angle.sin_cos();
    [p[0] * c - p[1] * s, p[0] * s + p[1] * c]
}

/// Where the line through the origin at `angle` crosses the run from `p`
/// to its mirror image in that line: `p`'s foot on it.
fn on_axis(p: [f64; 2], angle: f64) -> [f64; 2] {
    let (s, c) = angle.sin_cos();
    let t = p[0] * c + p[1] * s;
    [t * c, t * s]
}

/// How far (radians, unsigned) an outline turns at `at`, coming from
/// `before` and going on to `after`; none for an edge of no length.
fn turn_at(before: [f64; 2], at: [f64; 2], after: [f64; 2]) -> f64 {
    let (ix, iy) = (at[0] - before[0], at[1] - before[1]);
    let (ox, oy) = (after[0] - at[0], after[1] - at[1]);
    if ix.hypot(iy) < 1e-12 || ox.hypot(oy) < 1e-12 {
        return 0.0;
    }
    (ix * oy - iy * ox).abs().atan2(ix * ox + iy * oy)
}

/// `p` mirrored in the line through the origin at `angle`.
fn mirrored(p: [f64; 2], angle: f64) -> [f64; 2] {
    let (s, c) = (2.0 * angle).sin_cos();
    [p[0] * c + p[1] * s, p[0] * s - p[1] * c]
}

fn dist_to_edge(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
    let (px, py) = (p[0] - a[0], p[1] - a[1]);
    let h = ((px * ex + py * ey) / (ex * ex + ey * ey).max(1e-24)).clamp(0.0, 1.0);
    (px - ex * h).hypot(py - ey * h)
}

/// Douglas-Peucker: the indices of the points of the open line `pts` to keep
/// so that none strays more than `tol` from the kept line.
fn thinned(pts: &[[f64; 2]], tol: f64) -> Vec<usize> {
    let n = pts.len();
    if n <= 2 {
        return (0..n).collect();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack = vec![(0usize, n - 1)];
    while let Some((a, b)) = stack.pop() {
        let (mut worst, mut at) = (tol, None);
        for k in a + 1..b {
            let d = dist_to_edge(pts[k], pts[a], pts[b]);
            if d > worst {
                worst = d;
                at = Some(k);
            }
        }
        if let Some(k) = at {
            keep[k] = true;
            stack.push((a, k));
            stack.push((k, b));
        }
    }
    (0..n).filter(|&k| keep[k]).collect()
}

/// Signed distance from `p` to the closed polygon `outline` (even-odd fill)
/// — the section's reference distance: what the kernels' folded walk must
/// read.
#[must_use]
pub fn rail_outline_distance(p: [f64; 2], outline: &[[f64; 2]]) -> f64 {
    let n = outline.len();
    let mut best = f64::INFINITY;
    let mut inside = false;
    for i in 0..n {
        let (a, b) = (outline[i], outline[(i + 1) % n]);
        best = best.min(dist_to_edge(p, a, b));
        if (a[1] > p[1]) != (b[1] > p[1])
            && p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
        {
            inside = !inside;
        }
    }
    if inside {
        -best
    } else {
        best
    }
}

/// What the rounding makes of one corner of an outline.
#[derive(Clone, Debug)]
enum Cut {
    /// Nothing to round: the corner itself.
    Sharp,
    /// A chamfer: the straight cut between the fillet's two ends.
    Chord([f64; 2], [f64; 2]),
    Polyline(Vec<[f64; 2]>),
    /// The minor arc from `a` to `b` round `c`, of radius `r`.
    Arc {
        a: [f64; 2],
        b: [f64; 2],
        c: [f64; 2],
        r: f64,
    },
}

impl Cut {
    /// Where the outline arrives at the corner `at`, and where it leaves.
    fn ends(&self, at: [f64; 2]) -> ([f64; 2], [f64; 2]) {
        match self {
            Cut::Sharp => (at, at),
            Cut::Chord(a, b) | Cut::Arc { a, b, .. } => (*a, *b),
            Cut::Polyline(points) => (points[0], points[points.len() - 1]),
        }
    }
}

/// Lower a spherical/step section corner into the line rows shared by the
/// native field and display. Only a section using a new profile allocates
/// these points; legacy corners retain their analytic arc/chord path.
fn profile_cut(
    at: [f64; 2],
    incoming: [f64; 2],
    outgoing: [f64; 2],
    setback: f64,
    turn: f64,
    profile: u32,
    smooth: f64,
) -> Cut {
    let cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0];
    let side = if cross >= 0.0 { 1.0 } else { -1.0 };
    let na = [side * incoming[1], -side * incoming[0]];
    let nb = [side * outgoing[1], -side * outgoing[0]];
    let det = na[0] * nb[1] - na[1] * nb[0];
    let k = 0.25 * setback * turn.sin();
    if k < 0.0001 || det.abs() < 1e-12 {
        return Cut::Sharp;
    }
    let steps = eas3l_schema::booleans::counted_steps(f64::from(profile));
    let sm = if let Some((count, inward)) = steps {
        if inward {
            smooth.max(0.0).min(k / f64::from(2 * count + 1) * 0.5)
        } else {
            0.0
        }
    } else {
        smooth.max(0.0).min(k * 0.5)
    };
    let point = |difference: f64| {
        let drop = -eas3l_sdf::profiles::profile_min(
            difference * 0.5,
            -difference * 0.5,
            k,
            f64::from(profile),
            sm,
        );
        let a = difference * 0.5 - drop;
        let b = -difference * 0.5 - drop;
        [
            at[0] + (a * nb[1] - na[1] * b) / det,
            at[1] + (na[0] * b - a * nb[0]) / det,
        ]
    };
    if sm < 0.0001 && profile == 7 {
        return Cut::Polyline([k, k * 0.5, 0.0, -k * 0.5, -k].map(point).to_vec());
    }
    if sm < 0.0001 && profile == 8 {
        return Cut::Polyline([k, 0.0, -k].map(point).to_vec());
    }
    let support = k + 2.0 * sm;
    let mut knots = if let Some((count, _)) = steps {
        let n = 2 * count + 1;
        let h = k / f64::from(n);
        let mut knots = vec![-support, 0.0, support];
        for j in 0..=n {
            let at = f64::from(j) * h;
            if sm == 0.0 {
                knots.extend([-at, at]);
            } else {
                knots.extend([-at - sm, -at + sm, at - sm, at + sm]);
            }
        }
        // Keep the exact support seeds before dedup: j*h can round just
        // outside the band and otherwise replace, then drop, an endpoint.
        knots.retain(|v| *v >= -support && *v <= support);
        knots.sort_by(|a, b| b.total_cmp(a));
        knots.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
        knots
    } else {
        (0..=16)
            .map(|span| support * (1.0 - f64::from(span) / 8.0))
            .collect()
    };
    knots.retain(|v| *v >= -support && *v <= support);
    if steps.is_some() && sm == 0.0 {
        return Cut::Polyline(knots.into_iter().map(point).collect());
    }
    let tolerance = OUTLINE_FIT.min(k * 1e-4);
    let mut points = vec![point(support)];
    // Seed sign/band boundaries, then refine curvature and softened knees.
    for span in knots.windows(2) {
        let a = span[0];
        let b = span[1];
        let mut stack = vec![(a, point(a), b, point(b), 0_u32)];
        while let Some((a, pa, b, pb, depth)) = stack.pop() {
            let middle = (a + b) * 0.5;
            let pm = point(middle);
            let err = dist_to_edge(pm, pa, pb)
                .max(dist_to_edge(point(a * 0.75 + b * 0.25), pa, pb))
                .max(dist_to_edge(point(a * 0.25 + b * 0.75), pa, pb));
            if err <= tolerance * 0.5 || depth >= 16 {
                points.push(pb);
            } else {
                stack.push((middle, pm, b, pb, depth + 1));
                stack.push((a, pa, middle, pm, depth + 1));
            }
        }
    }
    Cut::Polyline(points)
}

/// The corner `at` of an outline that comes from `before` and goes on to
/// `after`, rounded by `round` with `profile` ([`RailSection`]).
///
/// The setback is the fillet's, `round * tan(turn / 2)`, held to half of
/// each of the corner's two edges — two corners share an edge half and
/// half, so no two cuts meet. A straight corner, one folded back and one
/// on an edge of no length stay as they are.
fn cut_corner(
    before: [f64; 2],
    at: [f64; 2],
    after: [f64; 2],
    round: f64,
    profile: u32,
    smooth: f64,
) -> Cut {
    let (ix, iy) = (at[0] - before[0], at[1] - before[1]);
    let (ox, oy) = (after[0] - at[0], after[1] - at[1]);
    let (il, ol) = (ix.hypot(iy), ox.hypot(oy));
    if il < 1e-9 || ol < 1e-9 {
        return Cut::Sharp;
    }
    let (ix, iy, ox, oy) = (ix / il, iy / il, ox / ol, oy / ol);
    let cross = ix * oy - iy * ox;
    let turn = cross.abs().atan2(ix * ox + iy * oy);
    if !(TURN_MIN..=std::f64::consts::PI - TURN_MIN).contains(&turn) {
        return Cut::Sharp;
    }
    let half = (0.5 * turn).tan();
    let mut setback = (round * half).min(0.5 * il).min(0.5 * ol);
    if (2..=4).contains(&profile) {
        setback *= super::BLEND_C[(profile - 2) as usize];
    }
    let r = setback / half;
    if r < ROUND_MIN {
        return Cut::Sharp;
    }
    if eas3l_sdf::profiles::is_custom_profile(f64::from(profile)) {
        return profile_cut(at, [ix, iy], [ox, oy], setback, turn, profile, smooth);
    }
    let a = [at[0] - ix * setback, at[1] - iy * setback];
    let b = [at[0] + ox * setback, at[1] + oy * setback];
    if profile == 1 {
        return Cut::Chord(a, b);
    }
    // The centre: square to the incoming edge at `a`, on the corner's
    // inner side.
    let side = if cross >= 0.0 { 1.0 } else { -1.0 };
    Cut::Arc {
        a,
        b,
        c: [a[0] - iy * side * r, a[1] + ix * side * r],
        r,
    }
}

/// `pts` without the points that sit on the one before them (closed: nor
/// the last on the first).
fn distinct(pts: &[[f64; 2]], closed: bool) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    for p in pts {
        if out
            .last()
            .is_none_or(|l| (l[0] - p[0]).hypot(l[1] - p[1]) > 1e-9)
        {
            out.push(*p);
        }
    }
    if closed && out.len() > 1 {
        let (first, last) = (out[0], out[out.len() - 1]);
        if (first[0] - last[0]).hypot(first[1] - last[1]) <= 1e-9 {
            out.pop();
        }
    }
    out
}

/// [`distinct`] of the points `pts` and their joints `kinds`, one each: a
/// point that goes takes its joint with it.
fn distinct_joints(pts: &[[f64; 2]], kinds: &[u8], closed: bool) -> (Vec<[f64; 2]>, Vec<u8>) {
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    let mut out_kinds: Vec<u8> = Vec::with_capacity(pts.len());
    for (p, &kind) in pts.iter().zip(kinds) {
        if out
            .last()
            .is_none_or(|l| (l[0] - p[0]).hypot(l[1] - p[1]) > 1e-9)
        {
            out.push(*p);
            out_kinds.push(kind);
        }
    }
    if closed && out.len() > 1 {
        let (first, last) = (out[0], out[out.len() - 1]);
        if (first[0] - last[0]).hypot(first[1] - last[1]) <= 1e-9 {
            out.pop();
            out_kinds.pop();
        }
    }
    (out, out_kinds)
}

/// The rounding a joint of `kind` takes: a curved stretch's point the
/// widest Round arc it can take, a corner the shape's own `round` and
/// `profile`.
fn joint_rounding(kind: u8, round: f64, profile: u32) -> (f64, u32) {
    if kind == JOINT_SMOOTH {
        (ROUND_MAX, 0)
    } else {
        (round, profile)
    }
}

/// The cut of every corner of the chain `pts` (its joints `kinds`, one
/// each): all of a closed one's points, an open one's but its two ends.
fn cuts(
    pts: &[[f64; 2]],
    kinds: &[u8],
    closed: bool,
    round: f64,
    profile: u32,
    smooth: f64,
) -> Vec<Cut> {
    let n = pts.len();
    (0..n)
        .map(|j| {
            if n < 3 || (!closed && (j == 0 || j + 1 == n)) {
                return Cut::Sharp;
            }
            let (round, profile) = joint_rounding(kinds[j], round, profile);
            cut_corner(
                pts[(j + n - 1) % n],
                pts[j],
                pts[(j + 1) % n],
                round,
                profile,
                smooth,
            )
        })
        .collect()
}

/// The kernel's edges of the chain `walk` (its joints `kinds`, one each)
/// with its corners rounded: the straight edges — what the cuts leave of
/// the chain's own, and the chamfers — and the arcs.
///
/// An open walk's two end points are corners of the outline too, each with
/// the point of the outline beyond it (`far`): theirs are cut as well, so
/// the walk's first and last edge end where those cuts begin — no sharp
/// corner the outline does not have stands at either end — but the cuts
/// themselves are the neighbouring sectors' and are not packed. A walk that
/// comes back to its first point is the whole outline: a loop, every corner
/// its own.
fn rounded_edges(
    walk: &[[f64; 2]],
    kinds: &[u8],
    far: [[f64; 2]; 2],
    round: f64,
    profile: u32,
    smooth: f64,
) -> (Vec<[f64; 4]>, Vec<[[f64; 4]; 2]>) {
    let (open, open_kinds) = distinct_joints(walk, kinds, false);
    let closed = open.len() > 2 && {
        let (first, last) = (open[0], open[open.len() - 1]);
        (first[0] - last[0]).hypot(first[1] - last[1]) <= 1e-9
    };
    let (pts, kinds) = if closed {
        distinct_joints(walk, kinds, true)
    } else {
        (open, open_kinds)
    };
    let n = pts.len();
    let mut cuts = cuts(&pts, &kinds, closed, round, profile, smooth);
    if !closed && n >= 2 {
        let (first_round, first_profile) = joint_rounding(kinds[0], round, profile);
        cuts[0] = cut_corner(far[0], pts[0], pts[1], first_round, first_profile, smooth);
        let (last_round, last_profile) = joint_rounding(kinds[n - 1], round, profile);
        cuts[n - 1] = cut_corner(
            pts[n - 2],
            pts[n - 1],
            far[1],
            last_round,
            last_profile,
            smooth,
        );
    }
    let (mut lines, mut arcs) = (Vec::new(), Vec::new());
    for j in 0..n {
        if closed || (j != 0 && j + 1 != n) {
            match cuts[j].clone() {
                Cut::Sharp => {}
                Cut::Chord(a, b) => lines.push([a[0], a[1], b[0], b[1]]),
                Cut::Polyline(points) => {
                    for pair in points.windows(2) {
                        lines.push([pair[0][0], pair[0][1], pair[1][0], pair[1][1]]);
                    }
                }
                Cut::Arc { a, b, c, r } => {
                    arcs.push([[a[0], a[1], b[0], b[1]], [c[0], c[1], r, 0.0]]);
                }
            }
        }
        if j + 1 == n && !closed {
            break;
        }
        let next = (j + 1) % n;
        let (from, to) = (cuts[j].ends(pts[j]).1, cuts[next].ends(pts[next]).0);
        if (from[0] - to[0]).hypot(from[1] - to[1]) > 1e-9 {
            lines.push([from[0], from[1], to[0], to[1]]);
        }
    }
    (lines, arcs)
}

/// The points of the arc from `a` to `b` round `c`, both ends included:
/// as few chords as [`OUTLINE_FIT`] and [`OUTLINE_STEP`] allow.
fn arc_points(a: [f64; 2], b: [f64; 2], c: [f64; 2], r: f64) -> Vec<[f64; 2]> {
    let (ux, uy) = (a[0] - c[0], a[1] - c[1]);
    let (wx, wy) = (b[0] - c[0], b[1] - c[1]);
    let sweep = (ux * wy - uy * wx).atan2(ux * wx + uy * wy);
    let step = (2.0 * (1.0 - OUTLINE_FIT / r.max(OUTLINE_FIT)).acos()).clamp(1e-3, OUTLINE_STEP);
    let count = ((sweep.abs() / step).ceil() as usize).clamp(1, OUTLINE_STEPS_MAX);
    let mut out = Vec::with_capacity(count + 1);
    out.push(a);
    for k in 1..count {
        let p = rotated([ux, uy], sweep * k as f64 / count as f64);
        out.push([c[0] + p[0], c[1] + p[1]]);
    }
    out.push(b);
    out
}

/// The closed outline `sharp` (counter-clockwise from the first lobe's
/// axis, `+x`; its joints `kinds`, one each) with its corners rounded, for
/// a display: the arcs as chords. It still begins ON that axis: where the
/// first corner's cut starts under it — a mirrored lobe's tip, whose arc
/// the axis halves — the outline begins where the cut crosses the axis,
/// and ends with what of the cut lies under it.
///
/// A joint that is none cuts nothing and holds no cut short: its two
/// neighbours are cut on the whole run across it, as the walk cuts them,
/// and it stays where it is, on that run.
fn rounded_outline(
    sharp: &[[f64; 2]],
    kinds: &[u8],
    round: f64,
    profile: u32,
    smooth: f64,
) -> Vec<[f64; 2]> {
    let (pts, kinds) = distinct_joints(sharp, kinds, true);
    let joints: Vec<usize> = (0..pts.len()).filter(|&j| kinds[j] != JOINT_NONE).collect();
    let joint_pts: Vec<[f64; 2]> = joints.iter().map(|&j| pts[j]).collect();
    let joint_kinds: Vec<u8> = joints.iter().map(|&j| kinds[j]).collect();
    let joint_cuts = cuts(&joint_pts, &joint_kinds, true, round, profile, smooth);
    let mut cuts = vec![Cut::Sharp; pts.len()];
    for (&j, cut) in joints.iter().zip(joint_cuts) {
        cuts[j] = cut;
    }
    let mut out: Vec<[f64; 2]> = Vec::new();
    let mut under: Vec<[f64; 2]> = Vec::new();
    for (j, cut) in cuts.iter().enumerate() {
        let mut run = match cut.clone() {
            Cut::Sharp => vec![pts[j]],
            Cut::Chord(a, b) => vec![a, b],
            Cut::Polyline(points) => points,
            Cut::Arc { a, b, c, r } => arc_points(a, b, c, r),
        };
        if j == 0 && run.len() > 1 && run[0][1] < -1e-12 {
            if let Some(k) = (0..run.len() - 1).find(|&k| run[k][1] < 0.0 && run[k + 1][1] >= 0.0) {
                let (p, q) = (run[k], run[k + 1]);
                let t = -p[1] / (q[1] - p[1]);
                let mut on = [p[0] + (q[0] - p[0]) * t, 0.0];
                if let Cut::Arc { c, r, .. } = cut {
                    // On the arc itself: the root of its circle on the
                    // axis that is by the chord's crossing.
                    let reach = (r * r - c[1] * c[1]).max(0.0).sqrt();
                    on[0] = if (c[0] + reach - on[0]).abs() <= (c[0] - reach - on[0]).abs() {
                        c[0] + reach
                    } else {
                        c[0] - reach
                    };
                }
                under = run[..=k].to_vec();
                let mut head = vec![on];
                head.extend_from_slice(&run[k + 1..]);
                run = head;
            }
        }
        out.extend(run);
    }
    out.extend(under);
    distinct(&out, true)
}

impl Section {
    /// Where the point `p` of the line's unit square sits in a sector
    /// `span` wide, its valleys at `inner`.
    ///
    /// The square's diagonal — from `(0, 1)`, the lobe's tip, to `(1, 0)`,
    /// the valley — is the star's edge: the straight line between those two
    /// points of the sector. A point is placed on that edge at `x` and
    /// moved along the edge point's own radius by its height over the
    /// diagonal, `y - (1 - x)`, of the way from `inner` to 1. So on the
    /// lobe's axis and on the valley's `y` is the radius itself, the
    /// diagonal is a straight side at any `sides` and `inner` (a regular
    /// polygon's at `inner = cos(pi / sides)`), the square's top and bottom
    /// run close to the outer and the inner circle, the map is smooth, and
    /// nothing leaves the sector or the unit circle.
    ///
    /// A sector wider than a quarter turn (one mirrored lobe; two or three
    /// unmirrored ones) has no such edge to measure from — it would pass
    /// by the centre, or through it: there `x` is the angle and `y` the
    /// radius, plainly.
    fn place(p: [f64; 2], span: f64, inner: f64) -> [f64; 2] {
        let rise = 1.0 - inner;
        if span > std::f64::consts::FRAC_PI_2 + 1e-9 {
            return rotated([inner + p[1] * rise, 0.0], p[0] * span);
        }
        let valley = rotated([inner, 0.0], span);
        let edge = [1.0 - p[0] + p[0] * valley[0], p[0] * valley[1]];
        let reach = edge[0].hypot(edge[1]);
        if reach <= EPS {
            return [0.0, 0.0];
        }
        let k = ((reach + (p[1] - (1.0 - p[0])) * rise) / reach).max(0.0);
        [edge[0] * k, edge[1] * k]
    }

    fn new(spec: &RailSection) -> Self {
        if spec.is_outline() {
            // (An outline with no area to speak of: the star, as for a
            // line of no points.)
            return Self::outline(spec).unwrap_or_else(|| {
                Self::new(&RailSection {
                    keep_height: false,
                    smooth: spec.smooth,
                    round: spec.round,
                    profile: spec.profile,
                    ..RailSection::STAR
                })
            });
        }
        let mirror = spec.mirror;
        let sides = spec.sides.clamp(if mirror { 1 } else { 2 }, 256);
        let inner = if spec.inner.is_finite() {
            spec.inner.clamp(0.0, 1.0)
        } else {
            0.5
        };
        // The line, from the lobe's axis (x = 0) to the sector's far side,
        // each point with its joint: what the spec gives, one a point, or a
        // corner.
        let given = spec.joints.len() == spec.line.len();
        let mut line: Vec<([f64; 2], u8)> = spec
            .line
            .iter()
            .enumerate()
            .filter(|(_, p)| p[0].is_finite() && p[1].is_finite())
            .map(|(i, p)| {
                let kind = if given { spec.joints[i] } else { JOINT_CORNER };
                ([p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0)], kind)
            })
            .collect();
        if line.len() < 2 {
            line = vec![([0.0, 1.0], JOINT_CORNER), ([1.0, 0.0], JOINT_CORNER)];
        }
        if line[0].0[0] > line[line.len() - 1].0[0] {
            line.reverse();
        }
        let last = line.len() - 1;
        line[0].0[0] = 0.0;
        line[last].0[0] = 1.0;

        let span = if mirror {
            std::f64::consts::PI / f64::from(sides)
        } else {
            std::f64::consts::TAU / f64::from(sides)
        };
        let mut placed: Vec<[f64; 2]> = Vec::with_capacity(line.len());
        let mut placed_kinds: Vec<u8> = Vec::with_capacity(line.len());
        for (p, kind) in &line {
            let q = Self::place(*p, span, inner);
            if placed
                .last()
                .is_none_or(|l| (l[0] - q[0]).hypot(l[1] - q[1]) > 1e-7)
            {
                placed.push(q);
                placed_kinds.push(*kind);
            }
        }
        if placed.len() < 2 {
            // Every point in one place (a line of no length at the centre).
            placed = vec![placed[0], placed[0]];
            placed_kinds = vec![JOINT_CORNER; 2];
        }
        let mut tol = SECTION_FIT;
        let mut kept = thinned(&placed, tol);
        let mut coarse = false;
        while kept.len() > RAIL_SECTION_POINTS {
            tol *= 2.0;
            coarse = true;
            kept = thinned(&placed, tol);
        }
        let pts: Vec<[f64; 2]> = kept.iter().map(|&i| placed[i]).collect();
        let k = pts.len();
        // The line's two ends meet its mirror image there, or the next
        // sector's line: a point of a curve, or the middle of a straight run
        // across an axis, only where the outline turns less than
        // `END_TURN_MAX` there (a gear of few teeth keeps its tip's middle,
        // a star its tip). A joint that is none stands only at a mirrored
        // line's ends, with a point between them. Anything else is a
        // corner, as is a joint of no kind this builder knows.
        let gentle = |j: usize| {
            let turn = match (mirror, j == 0) {
                (true, true) => turn_at(mirrored(pts[1], 0.0), pts[0], pts[1]),
                (true, false) => turn_at(pts[k - 2], pts[k - 1], mirrored(pts[k - 2], span)),
                (false, true) => turn_at(rotated(pts[k - 1], -span), pts[0], pts[1]),
                (false, false) => turn_at(pts[k - 2], pts[k - 1], rotated(pts[0], span)),
            };
            turn < END_TURN_MAX
        };
        let kinds: Vec<u8> = kept
            .iter()
            .enumerate()
            .map(|(j, &i)| {
                let end = j == 0 || j + 1 == k;
                match placed_kinds[i] {
                    JOINT_SMOOTH if !end || gentle(j) => JOINT_SMOOTH,
                    JOINT_NONE if mirror && k >= 3 && end && gentle(j) => JOINT_NONE,
                    _ => JOINT_CORNER,
                }
            })
            .collect();
        let (drop_first, drop_last) = (kinds[0] == JOINT_NONE, kinds[k - 1] == JOINT_NONE);

        // The sector's outline as the kernels walk it, and the whole one,
        // each point with its joint.
        let mut walk: Vec<[f64; 2]> = Vec::with_capacity(3 * k + 2);
        let mut walk_kinds: Vec<u8> = Vec::with_capacity(3 * k + 2);
        let mut outline: Vec<[f64; 2]> = Vec::new();
        let mut outline_kinds: Vec<u8> = Vec::new();
        // The outline's point before the walk's first and the one after its
        // last: what the corners at the walk's two ends are corners with
        // (`rounded_edges`).
        let far;
        if mirror {
            // A joint that is none is left out of the walk: the run across
            // its axis is one edge, from the point beside it to that point's
            // mirror image. The outline keeps it where that run crosses the
            // axis — a point on a straight run, no corner — so it still
            // begins on the first lobe's axis.
            let from = usize::from(drop_first);
            let to = if drop_last { k - 1 } else { k };
            walk.push(mirrored(pts[1], 0.0));
            walk_kinds.push(kinds[1]);
            walk.extend_from_slice(&pts[from..to]);
            walk_kinds.extend_from_slice(&kinds[from..to]);
            walk.push(mirrored(pts[k - 2], span));
            walk_kinds.push(kinds[k - 2]);
            far = if k >= 3 {
                [mirrored(pts[2], 0.0), mirrored(pts[k - 3], span)]
            } else {
                // A straight side: the lobe before, the valley after.
                [rotated(pts[0], -2.0 * span), rotated(pts[1], 2.0 * span)]
            };
            let mut lobe_pts = pts.clone();
            if drop_first {
                lobe_pts[0] = on_axis(pts[1], 0.0);
            }
            if drop_last {
                lobe_pts[k - 1] = on_axis(pts[k - 2], span);
            }
            for lobe in 0..sides {
                let turn = 2.0 * span * f64::from(lobe);
                for (p, kind) in lobe_pts.iter().zip(&kinds) {
                    outline.push(rotated(*p, turn));
                    outline_kinds.push(*kind);
                }
                for (p, kind) in pts[1..k - 1].iter().zip(&kinds[1..k - 1]).rev() {
                    outline.push(rotated(mirrored(*p, span), turn));
                    outline_kinds.push(*kind);
                }
            }
        } else {
            if sides == 2 {
                // Two sectors are the whole outline.
                walk.extend_from_slice(&pts);
                walk.extend(pts.iter().map(|p| rotated(*p, span)));
                walk.push(pts[0]);
                walk_kinds.extend_from_slice(&kinds);
                walk_kinds.extend_from_slice(&kinds);
                walk_kinds.push(kinds[0]);
            } else {
                walk.push(rotated(pts[k - 1], -2.0 * span));
                walk_kinds.push(kinds[k - 1]);
                for turn in [-span, 0.0, span] {
                    walk.extend(pts.iter().map(|p| rotated(*p, turn)));
                    walk_kinds.extend_from_slice(&kinds);
                }
                walk.push(rotated(pts[0], 2.0 * span));
                walk_kinds.push(kinds[0]);
            }
            far = [
                rotated(pts[k - 2], -2.0 * span),
                rotated(pts[1], 2.0 * span),
            ];
            for lobe in 0..sides {
                let turn = span * f64::from(lobe);
                outline.extend(pts.iter().map(|p| rotated(*p, turn)));
                outline_kinds.extend_from_slice(&kinds);
            }
        }
        // The shape's rounding: every corner of the walk — which runs on
        // far enough for each of the sector's own to have both its edges
        // — and of the outline; and a curved stretch's every point, as its
        // widest arc. No rounding and no curved stretch: the edges and the
        // outline a section always had, to the row.
        let round = if spec.round.is_finite() {
            spec.round.min(ROUND_MAX)
        } else {
            0.0
        };
        let rounds = round > ROUND_MIN || kinds.contains(&JOINT_SMOOTH);
        let (edges, arcs) = if rounds {
            rounded_edges(&walk, &walk_kinds, far, round, spec.profile, spec.smooth)
        } else {
            let edges = walk
                .windows(2)
                .map(|w| [w[0][0], w[0][1], w[1][0], w[1][1]])
                .collect();
            (edges, Vec::new())
        };
        let (joints, joint_kinds) = (outline.clone(), outline_kinds.clone());
        if rounds {
            outline = rounded_outline(&outline, &outline_kinds, round, spec.profile, spec.smooth);
        }
        let centre = rail_outline_distance([0.0, 0.0], &outline);
        let thin = Self::thin(&pts, span, mirror);
        Section {
            edges,
            arcs,
            sides: if mirror {
                f64::from(sides)
            } else {
                -f64::from(sides)
            },
            outline,
            joints,
            joint_kinds,
            centre,
            thin,
            coarse,
        }
    }

    /// The section of a free outline ([`RailSection::is_outline`]): its
    /// points as given, each a corner unless `joints` makes it a curved
    /// stretch's — held inside the unit circle by the farthest of them,
    /// counter-clockwise, none on the one before it, thinned only past
    /// [`RAIL_OUTLINE_POINTS`] — and walked whole: one sector, the walk a
    /// loop, every corner its own. `None` for fewer than three points or an
    /// outline with no area.
    fn outline(spec: &RailSection) -> Option<Self> {
        let given = spec.joints.len() == spec.line.len();
        let mut pts: Vec<[f64; 2]> = Vec::with_capacity(spec.line.len());
        let mut kinds: Vec<u8> = Vec::with_capacity(spec.line.len());
        for (i, p) in spec.line.iter().enumerate() {
            if p[0].is_finite() && p[1].is_finite() {
                pts.push(*p);
                // (No point of an outline is none: that is a mirrored line's
                // end on its axis.)
                let smooth = given && spec.joints[i] == JOINT_SMOOTH;
                kinds.push(if smooth { JOINT_SMOOTH } else { JOINT_CORNER });
            }
        }
        let reach = pts.iter().map(|p| p[0].hypot(p[1])).fold(0.0f64, f64::max);
        if reach.partial_cmp(&EPS) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        if reach > 1.0 {
            for p in &mut pts {
                *p = [p[0] / reach, p[1] / reach];
            }
        }
        let (mut pts, mut kinds) = distinct_joints(&pts, &kinds, true);
        let n = pts.len();
        let twice_area: f64 = (0..n)
            .map(|i| {
                let (a, b) = (pts[i], pts[(i + 1) % n]);
                a[0] * b[1] - b[0] * a[1]
            })
            .sum();
        if n < 3 || twice_area.abs() <= 1e-12 {
            return None;
        }
        if twice_area < 0.0 {
            pts.reverse();
            kinds.reverse();
        }
        let mut coarse = false;
        if pts.len() > RAIL_OUTLINE_POINTS {
            // The loop opened at its first point, which it ends on again.
            let mut ring = pts.clone();
            ring.push(pts[0]);
            let mut tol = SECTION_FIT;
            let mut kept = thinned(&ring, tol);
            while kept.len() > RAIL_OUTLINE_POINTS + 1 {
                tol *= 2.0;
                kept = thinned(&ring, tol);
            }
            kept.pop();
            if kept.len() < 3 {
                return None;
            }
            kinds = kept.iter().map(|&i| kinds[i]).collect();
            pts = kept.iter().map(|&i| pts[i]).collect();
            coarse = true;
        }
        let n = pts.len();
        let mut walk = pts.clone();
        walk.push(pts[0]);
        let mut walk_kinds = kinds.clone();
        walk_kinds.push(kinds[0]);
        let round = if spec.round.is_finite() {
            spec.round.min(ROUND_MAX)
        } else {
            0.0
        };
        let rounds = round > ROUND_MIN || kinds.contains(&JOINT_SMOOTH);
        let (edges, arcs) = if rounds {
            // (A loop: what lies beyond its ends is not read.)
            rounded_edges(
                &walk,
                &walk_kinds,
                [pts[n - 1], pts[1]],
                round,
                spec.profile,
                spec.smooth,
            )
        } else {
            let edges = walk
                .windows(2)
                .map(|w| [w[0][0], w[0][1], w[1][0], w[1][1]])
                .collect();
            (edges, Vec::new())
        };
        let outline = if rounds {
            rounded_outline(&pts, &kinds, round, spec.profile, spec.smooth)
        } else {
            pts.clone()
        };
        let centre = rail_outline_distance([0.0, 0.0], &outline);
        let thin = Self::outline_thin(&pts);
        Some(Section {
            edges,
            arcs,
            sides: -1.0,
            outline,
            joints: pts,
            joint_kinds: kinds,
            centre,
            thin,
            coarse,
        })
    }

    /// How wide the thinnest thing of a free outline `pts` is, in section
    /// radii: the narrowest the shape is straight in from the middle of one
    /// of its edges, to where that ray leaves it, or the narrowest gap it
    /// wraps round, straight out from an edge's middle to where the ray
    /// meets it again. Never more than the outline across, never under a
    /// thousandth.
    fn outline_thin(pts: &[[f64; 2]]) -> f64 {
        let n = pts.len();
        let across = 2.0 * pts.iter().map(|p| p[0].hypot(p[1])).fold(0.0f64, f64::max);
        let mut thin = across;
        for i in 0..n {
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
            let l = ex.hypot(ey);
            if l <= 1e-12 {
                continue;
            }
            let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
            // Counter-clockwise: the inside is on the edge's left.
            let inward = [-ey / l, ex / l];
            for dir in [inward, [-inward[0], -inward[1]]] {
                let mut nearest = f64::INFINITY;
                for j in (0..n).filter(|&j| j != i) {
                    let (c, d) = (pts[j], pts[(j + 1) % n]);
                    let (fx, fy) = (d[0] - c[0], d[1] - c[1]);
                    let den = dir[0] * fy - dir[1] * fx;
                    if den.abs() <= 1e-15 {
                        continue;
                    }
                    let (gx, gy) = (c[0] - mid[0], c[1] - mid[1]);
                    let t = (gx * fy - gy * fx) / den;
                    let s = (gx * dir[1] - gy * dir[0]) / den;
                    if t > 1e-12 && (0.0..=1.0).contains(&s) {
                        nearest = nearest.min(t);
                    }
                }
                if nearest.is_finite() {
                    thin = thin.min(nearest);
                }
            }
        }
        thin.min(across).max(1e-3)
    }

    /// How wide the thinnest thing of a section is, in section radii: where
    /// the sector's line `pts` crosses the radius half way between its
    /// innermost and outermost point, the lobe on one side of the crossing
    /// and the gap on the other (a lobe mirrored about its axis is twice
    /// what the sector shows of it). Never more than the section across;
    /// that, for a line that stays at one radius.
    fn thin(pts: &[[f64; 2]], span: f64, mirror: bool) -> f64 {
        let radius = |p: &[f64; 2]| p[0].hypot(p[1]);
        let hi = pts.iter().map(radius).fold(0.0f64, f64::max);
        let lo = pts.iter().map(radius).fold(f64::INFINITY, f64::min);
        let across = 2.0 * hi;
        let mid = 0.5 * (hi + lo);
        if hi - lo <= 1e-6 * hi.max(EPS) {
            return across;
        }
        for w in pts.windows(2) {
            let (a, b) = (radius(&w[0]) - mid, radius(&w[1]) - mid);
            if (a > 0.0) == (b > 0.0) {
                continue;
            }
            // Where the edge itself meets the circle: the one root of
            // |w0 + t d| = mid between its two ends.
            let d = [w[1][0] - w[0][0], w[1][1] - w[0][1]];
            let qa = d[0] * d[0] + d[1] * d[1];
            let qb = 2.0 * (w[0][0] * d[0] + w[0][1] * d[1]);
            let qc = w[0][0] * w[0][0] + w[0][1] * w[0][1] - mid * mid;
            let root = (qb * qb - 4.0 * qa * qc).max(0.0).sqrt();
            let t = [(-qb - root) / (2.0 * qa), (-qb + root) / (2.0 * qa)]
                .into_iter()
                .find(|t| (0.0..=1.0).contains(t))
                .unwrap_or(a / (a - b));
            let x = [w[0][0] + t * d[0], w[0][1] + t * d[1]];
            let at = x[1].atan2(x[0]).clamp(0.0, span);
            // A chord of the mid circle: over twice the angle from a
            // mirror's axis, over the angle itself from a radial edge.
            let chord =
                |angle: f64| 2.0 * mid * (0.5 * angle).min(0.5 * std::f64::consts::PI).sin();
            let (lobe, gap) = if mirror {
                (chord(2.0 * at), chord(2.0 * (span - at)))
            } else {
                (chord(at), chord(span - at))
            };
            return lobe.min(gap).min(across).max(1e-3);
        }
        across
    }
}

/// The closed outline of `section` at unit radius, counter-clockwise from
/// the first lobe's axis (`+x`), and whether its line had to be thinned past
/// the fit to hold [`RAIL_SECTION_POINTS`] points a sector. What a display
/// mesh carries along the path.
#[must_use]
pub fn rail_section_outline(section: &RailSection) -> (Vec<[f64; 2]>, bool) {
    let built = Section::new(section);
    (built.outline, built.coarse)
}

impl Section {
    /// Half the section's width along the frame's binormal, in section
    /// radii, when a point's scale is to move that width alone
    /// ([`RailSection::keep_height`]); 0 when it scales the whole section.
    /// Only a free outline mirrored in its own normal axis (`y -> -y`) can:
    /// the kernels cut it along that axis and slide the halves, and the two
    /// halves of any other outline would not meet.
    fn keep_width(&self, spec: &RailSection) -> f64 {
        if !spec.keep_height || self.sides != -1.0 || self.outline.len() < 3 {
            return 0.0;
        }
        let symmetric = self.outline.iter().all(|p| {
            self.outline
                .iter()
                .any(|q| (q[0] - p[0]).abs() <= 1e-6 && (q[1] + p[1]).abs() <= 1e-6)
        });
        if !symmetric {
            return 0.0;
        }
        let width = self
            .outline
            .iter()
            .map(|p| p[1].abs())
            .fold(0.0f64, f64::max);
        if width > ROUND_MIN {
            width
        } else {
            0.0
        }
    }
}

/// Half the width of `section` along the frame's binormal, in section
/// radii, when a point's scale moves that width alone
/// ([`RailSection::keep_height`]): what the builder packs in each piece's
/// `+5` row. 0 for a section that scales whole.
#[must_use]
pub fn rail_keep_width(section: &RailSection) -> f64 {
    Section::new(section).keep_width(section)
}

/// The slide that narrows a section `width` half-wide (section radii) to
/// `scale` of it — negative: the halves move apart — as the kernels apply
/// it to a sample's binormal coordinate `y`: `sign(y) * max(|y| + slide,
/// 0)`, the sign of `0` taken as `+`.
#[must_use]
pub fn rail_keep_slide(width: f64, scale: f64) -> f64 {
    width * (1.0 - scale)
}

/// The outline `outline` (section radii) of a section that keeps its height,
/// narrowed (or widened) by `slide` ([`rail_keep_slide`]): what the field
/// draws. Each point of a half moves toward the normal axis by the slide;
/// a point the slide carries past it — the band the narrowing takes out —
/// lands where the outline crosses the band's edge on its own side, so a
/// ring keeps its number of points and never leaves the surface.
fn keep_narrowed(outline: &[[f64; 2]], slide: f64) -> Vec<[f64; 2]> {
    if slide == 0.0 {
        return outline.to_vec();
    }
    // Where the outline crosses `y = slide` (the band's upper edge; the
    // lower one is its mirror image): the outermost crossing on either side.
    let (mut right, mut left) = (f64::NEG_INFINITY, f64::INFINITY);
    if slide > 0.0 {
        let n = outline.len();
        for i in 0..n {
            let (a, b) = (outline[i], outline[(i + 1) % n]);
            if (a[1] - slide) * (b[1] - slide) <= 0.0 && (a[1] - b[1]).abs() > 1e-12 {
                let x = a[0] + (slide - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
                right = right.max(x);
                left = left.min(x);
            }
        }
    }
    outline
        .iter()
        .map(|p| {
            let side = if p[1] >= 0.0 { 1.0 } else { -1.0 };
            let y = p[1].abs() - slide;
            if y >= 0.0 {
                [p[0], side * y]
            } else if p[0] >= 0.0 && right.is_finite() {
                [right, 0.0]
            } else if left.is_finite() {
                [left, 0.0]
            } else {
                [p[0], 0.0]
            }
        })
        .collect()
}

/// The joints of `section` at unit radius — its outline before any
/// rounding, counter-clockwise from the first lobe's axis (`+x`) — and
/// what each is ([`JOINT_CORNER`], [`JOINT_SMOOTH`], [`JOINT_NONE`]: one
/// that is none sits on its axis, in the middle of the straight run across
/// it). What a Section draws its polygon from.
#[must_use]
pub fn rail_section_joints(section: &RailSection) -> (Vec<[f64; 2]>, Vec<u8>) {
    let built = Section::new(section);
    (built.joints, built.joint_kinds)
}

// --- the path ------------------------------------------------------------------

/// A cubic whose two end legs have a length: its tangent at either end is a
/// control leg, which the kernels read as the end's frame. A POLY edge is
/// re-spaced at thirds; a handle that sits on its point is moved a
/// thousandth of the way to the next control point.
fn sound(p: &Seg3) -> Option<Seg3> {
    let mut q = straighten(p);
    let scale = len(sub(q[1], q[0]))
        .max(len(sub(q[2], q[1])))
        .max(len(sub(q[3], q[2])))
        .max(len(sub(q[3], q[0])));
    if scale.partial_cmp(&1e-9) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let tight = 1e-6 * scale;
    if len(sub(q[1], q[0])) <= tight {
        let toward = if len(sub(q[2], q[0])) > tight {
            q[2]
        } else {
            q[3]
        };
        q[1] = lerp(q[0], toward, 1e-3);
    }
    if len(sub(q[2], q[3])) <= tight {
        let toward = if len(sub(q[1], q[3])) > tight {
            q[1]
        } else {
            q[0]
        };
        q[2] = lerp(q[3], toward, 1e-3);
    }
    Some(q)
}

/// The cubic Hermite through the values `v` with the slopes `m` over a
/// stretch `length` long, at `s` from its start: `(value, slope)`.
fn hermite(length: f64, v: [f64; 2], m: [f64; 2], s: f64) -> (f64, f64) {
    if length <= EPS {
        return (v[0], 0.0);
    }
    let h = (s / length).clamp(0.0, 1.0);
    let (h2, h3) = (h * h, h * h * h);
    let value = (2.0 * h3 - 3.0 * h2 + 1.0) * v[0]
        + (h3 - 2.0 * h2 + h) * length * m[0]
        + (3.0 * h2 - 2.0 * h3) * v[1]
        + (h3 - h2) * length * m[1];
    let slope = (6.0 * h2 - 6.0 * h) * (v[0] - v[1]) / length
        + (3.0 * h2 - 4.0 * h + 1.0) * m[0]
        + (3.0 * h2 - 2.0 * h) * m[1];
    (value, slope)
}

/// A source segment with the scale and the twist its two points ask for, as
/// functions of arc length.
struct Span {
    p: Seg3,
    length: f64,
    scale: [f64; 2],
    scale_slope: [f64; 2],
    twist: [f64; 2],
    twist_slope: [f64; 2],
}

fn bezier(c: &[f64; 4], u: f64) -> f64 {
    let v = 1.0 - u;
    v * v * v * c[0] + 3.0 * v * v * u * c[1] + 3.0 * v * u * u * c[2] + u * u * u * c[3]
}

fn bezier_slope(c: &[f64; 4], u: f64) -> f64 {
    let v = 1.0 - u;
    3.0 * (v * v * (c[1] - c[0]) + 2.0 * v * u * (c[2] - c[1]) + u * u * (c[3] - c[2]))
}

/// One built piece: a cubic with its scale and its twist as cubic Béziers in
/// the same parameter, the normal of its frame at its start, and what its
/// two ends are.
#[derive(Clone, Copy, Debug)]
struct Piece {
    /// The span it is a stretch of, and the stretch.
    span: usize,
    on: [f64; 2],
    p: Seg3,
    scale: [f64; 4],
    twist: [f64; 4],
    normal: [f64; 3],
    /// The joint plane's lean at the start / at the end (zero: square).
    lean: [[f64; 2]; 2],
    /// A flat cap at the start / at the end.
    cap: [bool; 2],
    /// The section keeps its height ([`RailSection::keep_height`]): the
    /// scale moves its width alone, so it reaches a section radius out
    /// whatever the scale under 1.
    keep: bool,
}

impl Piece {
    /// The most of a section radius the section reaches at the scale `s`:
    /// `s`, or at least 1 where the scale moves the width alone.
    fn reach_at(&self, s: f64) -> f64 {
        if self.keep {
            s.max(1.0)
        } else {
            s
        }
    }

    fn tangent(&self, end: usize) -> [f64; 3] {
        if end == 0 {
            unit(sub(self.p[1], self.p[0]))
        } else {
            unit(sub(self.p[3], self.p[2]))
        }
    }

    /// The frame's normal at the piece's end, as the kernels carry it.
    fn normal_at_end(&self) -> [f64; 3] {
        carry(self.normal, self.tangent(0), self.tangent(1))
    }

    /// What the piece's miters add to its radius: a miter's tip stands `1 /
    /// cos(half turn)` out from the corner, a cut one at most `sqrt(1 +
    /// MITER_LIMIT^2)`.
    fn miter_pad(&self) -> f64 {
        self.lean
            .iter()
            .map(|h| {
                let s2 = h[0] * h[0] + h[1] * h[1];
                if s2 > MITER_SIN2 {
                    (1.0 + MITER_LIMIT * MITER_LIMIT).sqrt()
                } else {
                    1.0 / (1.0 - s2).sqrt()
                }
            })
            .fold(1.0, f64::max)
    }

    /// The radius, relative to the rail's, of the tube round the piece's
    /// centre line that holds all of it. (Bernstein coefficients bound the
    /// scale.)
    fn bound(&self) -> f64 {
        let s = &self.scale;
        self.reach_at(s[0].max(s[1]).max(s[2]).max(s[3]).max(0.0)) * self.miter_pad() * (1.0 + 1e-6)
    }

    /// Whether the piece neither twists nor changes its scale: the section
    /// at its closest point is then the distance itself, at any radius.
    fn plain(&self) -> bool {
        let same = |c: &[f64; 4]| c.iter().all(|v| (v - c[0]).abs() <= PLAIN_EPS);
        same(&self.scale) && same(&self.twist)
    }

    /// The largest `1 + (scale slope^2 + (scale * twist rate)^2) / (1 -
    /// curvature * 2 bound)^2` on the piece, by arc length and in real
    /// units: the square of the field's stretch there. 1 for a plain
    /// piece, whatever the radius (what [`rail_reach`] counts on).
    fn stretch(&self, radius: f64) -> f64 {
        if self.plain() {
            return 1.0;
        }
        let reach = 2.0 * radius * self.bound();
        let p = &self.p;
        let mut worst = 1.0f64;
        for k in 0..=8 {
            let u = f64::from(k) / 8.0;
            let v = 1.0 - u;
            let vel = velocity(p, u);
            let vv = dot(vel, vel);
            if vv <= EPS {
                continue;
            }
            let speed = vv.sqrt();
            let slope = radius * bezier_slope(&self.scale, u) / speed;
            let turn = radius
                * self.reach_at(bezier(&self.scale, u).max(0.0))
                * bezier_slope(&self.twist, u)
                / speed;
            let moved = slope * slope + turn * turn;
            if moved <= 1e-18 {
                continue;
            }
            let mut acc = [0.0; 3];
            for (a, out) in acc.iter_mut().enumerate() {
                *out = 6.0
                    * (v * (p[2][a] - 2.0 * p[1][a] + p[0][a])
                        + u * (p[3][a] - 2.0 * p[2][a] + p[1][a]));
            }
            let bend = len(cross(vel, acc)) / (vv * speed);
            let room = (1.0 - bend * reach).max(BEND_ROOM_MIN);
            worst = worst.max(1.0 + moved / (room * room));
        }
        worst
    }
}

/// The rail under construction: the source segments with what their points
/// ask for.
struct Path {
    spans: Vec<Span>,
    is_cyclic: bool,
    /// The smallest scale a piece's fit is measured against.
    fit_floor: f64,
    /// The section keeps its height ([`RailSection::keep_height`]).
    keep: bool,
}

impl Path {
    /// The path of `segments` with per-segment endpoint scales `seg_scales`
    /// and twists `seg_twists` (radians; a missing entry is no twist).
    /// `None` when no segment has a length.
    fn new(
        segments: &[Seg3],
        seg_scales: &[[f64; 2]],
        seg_twists: &[[f64; 2]],
        is_cyclic: bool,
    ) -> Option<Self> {
        let n_all = segments.len().min(seg_scales.len());
        let n_in = n_all.min(MAX_RAIL_SEGMENTS);
        // A truncated loop is no longer a loop; nor is one that lost a
        // segment of no length.
        let mut is_cyclic = is_cyclic && n_in == n_all;
        let mut segs: Vec<Seg3> = Vec::with_capacity(n_in);
        let mut scales: Vec<[f64; 2]> = Vec::with_capacity(n_in);
        let mut twists: Vec<[f64; 2]> = Vec::with_capacity(n_in);
        let finite = |v: f64| if v.is_finite() { v } else { 0.0 };
        for i in 0..n_in {
            let Some(p) = sound(&segments[i]) else {
                continue;
            };
            segs.push(p);
            scales.push([
                finite(seg_scales[i][0]).max(0.0),
                finite(seg_scales[i][1]).max(0.0),
            ]);
            let w = seg_twists.get(i).copied().unwrap_or([0.0, 0.0]);
            twists.push([finite(w[0]), finite(w[1])]);
        }
        let n = segs.len();
        if n == 0 {
            return None;
        }
        if is_cyclic
            && len(sub(segs[n - 1][3], segs[0][0]))
                > 1e-6 * len(sub(segs[0][3], segs[0][0])).max(1e-9)
        {
            is_cyclic = false;
        }

        // Values per POINT: each segment's start value, plus the last end
        // value on an open path (the wire's shared endpoints agree).
        let per_point = |values: &[[f64; 2]]| -> Vec<f64> {
            let mut out: Vec<f64> = values.iter().map(|v| v[0]).collect();
            if !is_cyclic {
                out.push(values[n - 1][1]);
            }
            out
        };
        let (node_s, node_w) = (per_point(&scales), per_point(&twists));
        let lengths: Vec<f64> = segs.iter().map(|p| arc_between(p, 0.0, 1.0)).collect();
        let slope_s = radius_slopes(&node_s, &lengths, is_cyclic);
        let slope_w = radius_slopes(&node_w, &lengths, is_cyclic);
        let spans = (0..n)
            .map(|i| {
                let j = if is_cyclic { (i + 1) % n } else { i + 1 };
                Span {
                    p: segs[i],
                    length: lengths[i],
                    scale: [node_s[i], node_s[j]],
                    scale_slope: [slope_s[i], slope_s[j]],
                    twist: [node_w[i], node_w[j]],
                    twist_slope: [slope_w[i], slope_w[j]],
                }
            })
            .collect();
        let fit_floor = FIT_FLOOR * node_s.iter().fold(0.0f64, |a, &b| a.max(b));
        Some(Path {
            spans,
            is_cyclic,
            fit_floor,
            keep: false,
        })
    }

    /// `(scale, twist)` asked at parameter `t` of span `i`.
    fn asked(&self, i: usize, t: f64) -> (f64, f64) {
        let span = &self.spans[i];
        let s = arc_between(&span.p, 0.0, t);
        (
            hermite(span.length, span.scale, span.scale_slope, s).0,
            hermite(span.length, span.twist, span.twist_slope, s).0,
        )
    }

    /// The piece of span `i` on `[ta, tb]` (`p` is that stretch of the
    /// cubic): its scale and twist the Hermites through the asked values and
    /// slopes at its two ends, in the piece's own parameter.
    fn piece(&self, i: usize, p: Seg3, ta: f64, tb: f64) -> Piece {
        let span = &self.spans[i];
        let width = tb - ta;
        let coefs = |v: [f64; 2], m: [f64; 2]| -> [f64; 4] {
            let (va, ma) = hermite(span.length, v, m, arc_between(&span.p, 0.0, ta));
            let (vb, mb) = hermite(span.length, v, m, arc_between(&span.p, 0.0, tb));
            let (da, db) = (
                ma * len(velocity(&span.p, ta)) * width,
                mb * len(velocity(&span.p, tb)) * width,
            );
            [va, va + da / 3.0, vb - db / 3.0, vb]
        };
        Piece {
            span: i,
            on: [ta, tb],
            p,
            scale: coefs(span.scale, span.scale_slope),
            twist: coefs(span.twist, span.twist_slope),
            normal: [0.0; 3],
            lean: [[0.0; 2]; 2],
            cap: [false; 2],
            keep: self.keep,
        }
    }

    /// Whether `piece` carries the asked scale and twist on `[ta, tb]`.
    fn fits(&self, i: usize, piece: &Piece, ta: f64, tb: f64) -> bool {
        [0.25, 0.5, 0.75].iter().all(|&u| {
            let (scale, twist) = self.asked(i, ta + u * (tb - ta));
            (bezier(&piece.scale, u) - scale).abs() <= SCALE_FIT * scale.max(self.fit_floor)
                && (bezier(&piece.twist, u) - twist).abs() <= TWIST_FIT
        })
    }

    /// Split `[ta, tb]` of span `i` until every piece is tame and one cubic
    /// carries its scale and twist.
    fn split_into(&self, i: usize, p: Seg3, ta: f64, tb: f64, depth: u32, out: &mut Vec<Piece>) {
        let piece = self.piece(i, p, ta, tb);
        if depth == 0 || (is_tame(&p) && self.fits(i, &piece, ta, tb)) {
            out.push(piece);
            return;
        }
        let (a, b) = halves(&p);
        let tm = 0.5 * (ta + tb);
        self.split_into(i, a, ta, tm, depth - 1, out);
        self.split_into(i, b, tm, tb, depth - 1, out);
    }

    /// The pieces of the first `keep` spans at split depth `depth`, framed
    /// and joined. `looped` says whether they still close.
    fn pieces(&self, keep: usize, depth: u32) -> (Vec<Piece>, bool) {
        let mut pieces: Vec<Piece> = Vec::new();
        for (i, span) in self.spans[..keep].iter().enumerate() {
            self.split_into(i, span.p, 0.0, 1.0, depth, &mut pieces);
        }
        let looped = self.is_cyclic && keep == self.spans.len();
        self.frame(&mut pieces, keep, looped);
        (pieces, looped)
    }

    /// The rotation-minimising frame's normal at `FRAME_STEPS + 1` even
    /// steps of each of the first `keep` spans' parameter: double
    /// reflection (Wang et al.) along a span, the turn of the tangent
    /// across a corner.
    fn fine_frames(&self, keep: usize) -> Vec<Vec<[f64; 3]>> {
        let mut frames: Vec<Vec<[f64; 3]>> = Vec::with_capacity(keep);
        let mut carried: Option<([f64; 3], [f64; 3])> = None;
        for span in &self.spans[..keep] {
            let p = &span.p;
            let tangent = |k: usize| -> [f64; 3] {
                if k == 0 {
                    unit(sub(p[1], p[0]))
                } else if k == FRAME_STEPS {
                    unit(sub(p[3], p[2]))
                } else {
                    unit(velocity(p, k as f64 / FRAME_STEPS as f64))
                }
            };
            let point = |k: usize| -> [f64; 3] { point_at(p, k as f64 / FRAME_STEPS as f64) };
            let mut tan = tangent(0);
            let mut normal = match carried {
                Some((normal, from)) => squared(carry(normal, from, tan), tan),
                None => first_normal(tan),
            };
            let mut at = point(0);
            let mut row = Vec::with_capacity(FRAME_STEPS + 1);
            row.push(normal);
            for k in 1..=FRAME_STEPS {
                let (next, next_tan) = (point(k), tangent(k));
                let v1 = sub(next, at);
                let c1 = dot(v1, v1);
                let (mut rl, mut tl) = (normal, tan);
                if c1 > EPS * EPS {
                    let (kr, kt) = (2.0 / c1 * dot(v1, normal), 2.0 / c1 * dot(v1, tan));
                    for a in 0..3 {
                        rl[a] = normal[a] - kr * v1[a];
                        tl[a] = tan[a] - kt * v1[a];
                    }
                }
                let v2 = sub(next_tan, tl);
                let c2 = dot(v2, v2);
                if c2 > EPS * EPS {
                    let kr = 2.0 / c2 * dot(v2, rl);
                    for a in 0..3 {
                        rl[a] -= kr * v2[a];
                    }
                }
                normal = squared(rl, next_tan);
                (at, tan) = (next, next_tan);
                row.push(normal);
            }
            carried = Some((normal, tan));
            frames.push(row);
        }
        frames
    }

    /// Give every piece its frame, its joints and its caps.
    fn frame(&self, pieces: &mut [Piece], keep: usize, looped: bool) {
        if pieces.is_empty() {
            return;
        }
        let frames = self.fine_frames(keep);
        let step = |t: f64| (t * FRAME_STEPS as f64).round() as usize;
        for pc in pieces.iter_mut() {
            pc.normal = frames[pc.span][step(pc.on[0])];
            // What one rotation leaves the piece short of the fine frame at
            // its end goes into its twist, evenly.
            let (tan, fine) = (pc.tangent(1), frames[pc.span][step(pc.on[1])]);
            let end = pc.normal_at_end();
            let short = dot(fine, cross(tan, end)).atan2(dot(fine, end));
            for (k, w) in pc.twist.iter_mut().enumerate() {
                *w += short * k as f64 / 3.0;
            }
        }
        self.join(pieces, &frames, looped);
    }

    /// The joints between `pieces`, a loop's way home, an open path's caps.
    fn join(&self, pieces: &mut [Piece], frames: &[Vec<[f64; 3]>], looped: bool) {
        let n = pieces.len();
        for i in 0..n {
            let j = if i + 1 < n {
                i + 1
            } else if looped {
                0
            } else {
                break;
            };
            let (t1, t2) = (pieces[i].tangent(1), pieces[j].tangent(0));
            let c = dot(t1, t2).clamp(-1.0, 1.0);
            let sin2 = 0.5 * (1.0 - c);
            if sin2 < SMOOTH_SIN2 {
                continue;
            }
            // The corner's outer side: the path turns away from it. Square
            // to the arriving tangent it is `out1`, to the leaving one
            // `out2` — each the other's mirror image in the joint's plane. A
            // full reversal has no side: any will do, and its mirror image.
            let sin = sin2.sqrt().min(0.9999);
            let n1 = pieces[i].normal_at_end();
            let n2 = pieces[j].normal;
            let (b1, b2) = (cross(t1, n1), cross(t2, n2));
            let across = [c * t1[0] - t2[0], c * t1[1] - t2[1], c * t1[2] - t2[2]];
            let back = [t1[0] - c * t2[0], t1[1] - c * t2[1], t1[2] - c * t2[2]];
            let (out1, out2) = if len(across) > 1e-9 {
                (unit(across), unit(back))
            } else {
                (n1, [-n1[0], -n1[1], -n1[2]])
            };
            pieces[i].lean[1] = [sin * dot(out1, n1), sin * dot(out1, b1)];
            pieces[j].lean[0] = [sin * dot(out2, n2), sin * dot(out2, b2)];
        }
        if looped {
            // The fine frame carried once round comes home turned by `gap`:
            // spread the way back evenly round the loop, by length.
            let (first, last) = (pieces[0], pieces[n - 1]);
            let t0 = first.tangent(0);
            let end = frames[last.span][FRAME_STEPS];
            let home = carry(end, last.tangent(1), t0);
            let gap = dot(home, cross(t0, first.normal)).atan2(dot(home, first.normal));
            let total: f64 = self.spans[..frames.len()].iter().map(|s| s.length).sum();
            if gap.abs() > 1e-12 && total > EPS {
                let mut starts = Vec::with_capacity(frames.len());
                let mut before = 0.0;
                for span in &self.spans[..frames.len()] {
                    starts.push(before);
                    before += span.length;
                }
                for pc in pieces.iter_mut() {
                    let span = &self.spans[pc.span];
                    let at = |t: f64| starts[pc.span] + arc_between(&span.p, 0.0, t);
                    let (a, b) = (-gap * at(pc.on[0]) / total, -gap * at(pc.on[1]) / total);
                    for (k, w) in pc.twist.iter_mut().enumerate() {
                        *w += a + (b - a) * k as f64 / 3.0;
                    }
                }
            }
        } else {
            pieces[0].cap[0] = true;
            pieces[n - 1].cap[1] = true;
        }
    }
}

/// The point of the cubic `p` at `u`.
fn point_at(p: &Seg3, u: f64) -> [f64; 3] {
    let (p01, p12, p23) = (
        lerp(p[0], p[1], u),
        lerp(p[1], p[2], u),
        lerp(p[2], p[3], u),
    );
    lerp(lerp(p01, p12, u), lerp(p12, p23, u), u)
}

fn rows_for(n: usize, n_edges: usize) -> usize {
    RAIL_HEAD_ROWS + n_edges + RAIL_GROUP_ROWS * n.div_ceil(group_size(n)) + RAIL_PIECE_ROWS * n
}

/// Build the rail rows from 3D cubic-Bézier `segments`, per-segment endpoint
/// scales `seg_scales` (`[start, end]`, relative to `radius`, the prim's
/// tube radius) and twists `seg_twists` (radians), and the `section`.
/// `center` is the prim `bbox_center`; `max_slots` the remaining curve-row
/// budget — the split depth drops first, then whole segments, until the rows
/// fit. `None` when nothing survives.
#[must_use]
pub fn rail_buffer(
    segments: &[Seg3],
    seg_scales: &[[f64; 2]],
    seg_twists: &[[f64; 2]],
    is_cyclic: bool,
    center: [f64; 3],
    radius: f64,
    section: &RailSection,
    max_slots: usize,
) -> Option<Vec<[f32; 4]>> {
    let mut path = Path::new(segments, seg_scales, seg_twists, is_cyclic)?;
    let spec = section;
    let section = Section::new(spec);
    // A section that keeps its height: half its width, packed in every
    // piece (0: the scale scales the whole section).
    let keep_width = section.keep_width(spec);
    path.keep = keep_width > 0.0;
    // (Edge ROWS: a straight edge is one, an arc two.)
    let n_edges = section.edges.len() + 2 * section.arcs.len();

    // Split to pieces within the row budget: shallower splits first, then
    // fewer segments.
    let mut keep = path.spans.len();
    let mut depth = MAX_SPLIT_DEPTH;
    let pieces = loop {
        let (pieces, _) = path.pieces(keep, depth);
        if rows_for(pieces.len(), n_edges) <= max_slots {
            break pieces;
        }
        if depth > 0 {
            depth -= 1;
        } else {
            keep -= 1;
            if keep == 0 {
                return None;
            }
        }
    };
    let n = pieces.len();
    let gsz = group_size(n);
    let n_groups = n.div_ceil(gsz);

    let radius = radius.abs();
    let bound_max = pieces.iter().map(Piece::bound).fold(0.0f64, f64::max);
    let mut lip = pieces
        .iter()
        .map(|pc| pc.stretch(radius))
        .fold(1.0f64, f64::max)
        .sqrt();
    if lip > 1.0 + 1e-9 {
        // The stretch is sampled: a little room over what the samples saw.
        lip = (1.0 + 1.05 * (lip - 1.0)).min(LIP_MAX);
    }

    let mut rows: Vec<[f32; 4]> = Vec::with_capacity(rows_for(n, n_edges));
    rows.push([n as f32, n_groups as f32, gsz as f32, bound_max as f32]);
    rows.push([
        n_edges as f32,
        section.sides as f32,
        (1.0 / lip) as f32,
        section.centre as f32,
    ]);
    for e in section.edges.iter().chain(section.arcs.iter().flatten()) {
        rows.push([e[0] as f32, e[1] as f32, e[2] as f32, e[3] as f32]);
    }
    let group_base = rows.len();

    // Group boxes: the bounds of the group's control points (the curve lies
    // inside its control hull), widened a hair for the f32 store.
    for group in pieces.chunks(gsz) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for pc in group {
            for q in &pc.p {
                for k in 0..3 {
                    lo[k] = lo[k].min(q[k] - center[k]);
                    hi[k] = hi[k].max(q[k] - center[k]);
                }
            }
        }
        let slack = |v: f64| 1e-6 + 1e-6 * v.abs();
        rows.push([
            (lo[0] - slack(lo[0])) as f32,
            (lo[1] - slack(lo[1])) as f32,
            (lo[2] - slack(lo[2])) as f32,
            0.0,
        ]);
        rows.push([
            (hi[0] + slack(hi[0])) as f32,
            (hi[1] + slack(hi[1])) as f32,
            (hi[2] + slack(hi[2])) as f32,
            0.0,
        ]);
    }
    // For whoever sizes the bake's cells ([`rail_extent`]); no kernel reads
    // this fourth value. The kernels read the next row's: how many of the
    // edge rows' last are arcs (0, as it always was, with no rounding).
    rows[group_base][3] = section.thin as f32;
    rows[group_base + 1][3] = section.arcs.len() as f32;

    for pc in &pieces {
        let p = &pc.p;
        let e = sub(p[3], p[0]);
        let c1 = [
            3.0 * (p[1][0] - p[0][0]),
            3.0 * (p[1][1] - p[0][1]),
            3.0 * (p[1][2] - p[0][2]),
        ];
        let c2 = [
            3.0 * (p[2][0] - 2.0 * p[1][0] + p[0][0]),
            3.0 * (p[2][1] - 2.0 * p[1][1] + p[0][1]),
            3.0 * (p[2][2] - 2.0 * p[1][2] + p[0][2]),
        ];
        // The curve stays inside its control hull and distance-to-a-segment is
        // convex, so the two inner control points bound the stray.
        let dev = dist_to_chord(p[1], p[0], e).max(dist_to_chord(p[2], p[0], e));
        let dev = dev * (1.0 + 1e-5) + 1e-6;
        // Power-basis coefficients of a cubic Bézier.
        let power = |c: &[f64; 4]| -> [f64; 4] {
            [
                c[0],
                3.0 * (c[1] - c[0]),
                3.0 * (c[2] - 2.0 * c[1] + c[0]),
                c[3] - 3.0 * c[2] + 3.0 * c[1] - c[0],
            ]
        };
        let (s, w) = (power(&pc.scale), power(&pc.twist));
        let ends = f32::from(u8::from(pc.cap[0])) + 2.0 * f32::from(u8::from(pc.cap[1]));
        rows.push([
            (p[0][0] - center[0]) as f32,
            (p[0][1] - center[1]) as f32,
            (p[0][2] - center[2]) as f32,
            dev as f32,
        ]);
        rows.push([e[0] as f32, e[1] as f32, e[2] as f32, pc.bound() as f32]);
        rows.push([c1[0] as f32, c1[1] as f32, c1[2] as f32, s[0] as f32]);
        rows.push([c2[0] as f32, c2[1] as f32, c2[2] as f32, s[1] as f32]);
        rows.push([s[2] as f32, s[3] as f32, w[0] as f32, w[1] as f32]);
        rows.push([w[2] as f32, w[3] as f32, ends, keep_width as f32]);
        rows.push([
            pc.normal[0] as f32,
            pc.normal[1] as f32,
            pc.normal[2] as f32,
            0.0,
        ]);
        rows.push([
            pc.lean[0][0] as f32,
            pc.lean[0][1] as f32,
            pc.lean[1][0] as f32,
            pc.lean[1][1] as f32,
        ]);
    }
    Some(rows)
}

/// A packed rail's size as `(path length, half the width of its section's
/// thinnest lobe or gap)` — the width RELATIVE (the prim's `tube_radius`
/// multiplies it) and scaled by the points' mean scale, weighted by length:
/// the "radius" a rail is as thin as, where a tube's is its own. Lengths are
/// chords, as for [`super::tube_extent`]. `row(i)` reads row `i` of the
/// rail's own `n_rows`; `None` for an empty or malformed buffer.
#[must_use]
pub fn rail_extent(n_rows: usize, row: impl Fn(usize) -> [f32; 4]) -> Option<(f32, f32)> {
    if n_rows < RAIL_HEAD_ROWS + 1 + RAIL_GROUP_ROWS + RAIL_PIECE_ROWS {
        return None;
    }
    let header = row(0);
    let (n_pieces, n_groups) = (header[0] as usize, header[1] as usize);
    let group_base = RAIL_HEAD_ROWS + row(1)[0] as usize;
    let base = group_base + RAIL_GROUP_ROWS * n_groups;
    if n_pieces == 0 || n_groups == 0 || n_rows < base + RAIL_PIECE_ROWS * n_pieces {
        return None;
    }
    let thin = row(group_base)[3];
    let (mut length, mut weighted) = (0.0f32, 0.0f32);
    for i in 0..n_pieces {
        let b = base + RAIL_PIECE_ROWS * i;
        let e = row(b + 1);
        let chord = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt();
        let (s0, s1, tail) = (row(b + 2)[3], row(b + 3)[3], row(b + 4));
        let s_end = s0 + s1 + tail[0] + tail[1];
        // A section that keeps its height thins with its width alone, never
        // past what it is at scale 1: its thinnest at no more than 1.
        let held = if row(b + 5)[3] > 0.0 {
            1.0
        } else {
            f32::INFINITY
        };
        length += chord;
        weighted += chord * 0.5 * (s0.clamp(0.0, held) + s_end.clamp(0.0, held));
    }
    (length > 0.0 && length.is_finite() && weighted.is_finite() && thin > 0.0)
        .then(|| (length, 0.5 * thin * weighted / length))
}

/// The prim's `rounding` as the section's ([`RailSection::round`]): in
/// section radii, the prim's `radius` (its `tube_radius`) being one. 0 for a
/// prim with no rounding or no radius.
#[must_use]
pub fn rail_section_round(rounding: f64, radius: f64) -> f64 {
    if rounding.is_finite() && rounding > 0.0 && radius.abs() > 1e-9 {
        rounding / radius.abs()
    } else {
        0.0
    }
}

/// How close two depths of a section are, in section radii, for the search
/// of its deepest point ([`deepest_point`]) not to tell them apart.
const DEEPEST_PRECISION: f64 = 1e-4;

/// The deepest point of the unit section that `depth` reads (positive
/// inside, 1-Lipschitz, the section inside the unit circle) — the centre of
/// the largest circle inside it — and its depth: the pole of
/// inaccessibility, to within [`DEEPEST_PRECISION`]. Square cells of the
/// unit square are split, deepest bound first, while a cell's bound (its
/// centre's depth and its half diagonal) can still beat the best point by
/// more than the precision (polylabel's search). `seed` is the first
/// candidate and stays unless a point deeper by more than the precision
/// turns up: a section round its path keeps its centre, to the bit.
fn deepest_point(depth: impl Fn([f64; 2]) -> f64, seed: [f64; 2]) -> ([f64; 2], f64) {
    struct Cell {
        at: [f64; 2],
        half: f64,
        depth: f64,
        bound: f64,
    }
    impl PartialEq for Cell {
        fn eq(&self, other: &Self) -> bool {
            self.bound.total_cmp(&other.bound) == std::cmp::Ordering::Equal
        }
    }
    impl Eq for Cell {}
    impl PartialOrd for Cell {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for Cell {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.bound.total_cmp(&other.bound)
        }
    }
    let cell = |at: [f64; 2], half: f64| {
        let d = depth(at);
        Cell {
            at,
            half,
            depth: d,
            bound: d + half * std::f64::consts::SQRT_2,
        }
    };
    let mut best = (seed, depth(seed));
    let mut cells = std::collections::BinaryHeap::new();
    cells.push(cell([0.0, 0.0], 1.0));
    // (A cap on the splits, far past what any section asks for.)
    let mut splits = 0usize;
    while let Some(c) = cells.pop() {
        if c.depth > best.1 + DEEPEST_PRECISION {
            best = (c.at, c.depth);
        }
        if c.bound - best.1 <= DEEPEST_PRECISION || splits >= 50_000 {
            continue;
        }
        splits += 1;
        let half = 0.5 * c.half;
        for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            cells.push(cell([c.at[0] + dx * half, c.at[1] + dy * half], half));
        }
    }
    best
}

/// The rounding a rail's flat ends can take: `rounding` held to the depth of
/// the section's own deepest point — the centre of the largest circle inside
/// it — at the thinner of the two ends: the fillet that brings the end's rim
/// to a point there. A section round its path is deepest at its centre, and
/// the rows carry that depth; only a rounding past it has the section
/// searched ([`deepest_point`], seeded at the centre, which it keeps unless a
/// deeper point turns up), so a section off its path rounds its rims as one
/// round it does. 0 for a loop, which has no ends. `rows` is the packed
/// buffer, `radius` the prim's tube radius.
#[must_use]
pub fn rail_end_rounding(rounding: f64, radius: f64, rows: &[[f64; 4]]) -> f64 {
    if rows.len() < RAIL_HEAD_ROWS {
        return 0.0;
    }
    let n = rows[0][0] as usize;
    let base = RAIL_HEAD_ROWS + rows[1][0] as usize + RAIL_GROUP_ROWS * rows[0][1] as usize;
    if n == 0 || rows.len() < base + RAIL_PIECE_ROWS * n {
        return 0.0;
    }
    let (first, last) = (&rows[base..], &rows[base + RAIL_PIECE_ROWS * (n - 1)..]);
    if first[5][2] as usize & 1 == 0 || last[5][2] as usize & 2 == 0 {
        return 0.0;
    }
    // The centre's depth at scale 1, and the scale at either end.
    let depth = (-rows[1][3]).max(0.0);
    let start = first[2][3];
    let end = last[2][3] + last[3][3] + last[4][0] + last[4][1];
    let keep = first[5][3];
    if keep > 0.0 {
        // A section that keeps its height: the thinner end is the one whose
        // width the scale took in most, read at the tube radius.
        let slide = rail_keep_slide(keep, start.min(end).max(0.0));
        let at = |p: [f64; 2]| {
            -eas3l_sdf::primitives::rail_section_distance_slid(p[0], p[1], rows, slide)
        };
        let held = (radius.abs() * at([0.0, 0.0])).max(0.0);
        if rounding.partial_cmp(&held) != Some(std::cmp::Ordering::Greater) {
            return rounding.clamp(0.0, held);
        }
        let (spot, deepest) = deepest_point(at, [0.0, 0.0]);
        if spot == [0.0, 0.0] {
            return held;
        }
        return rounding.min((radius.abs() * deepest).max(held));
    }
    let thinner = radius.abs() * start.min(end);
    let held = (thinner * depth).max(0.0);
    if rounding.partial_cmp(&held) != Some(std::cmp::Ordering::Greater) {
        return rounding.clamp(0.0, held);
    }
    // More than the centre's depth: the section's own deepest point, if the
    // centre is not it.
    let (at, deepest) = deepest_point(
        |p| -eas3l_sdf::primitives::rail_section_distance(p[0], p[1], rows),
        [0.0, 0.0],
    );
    if at == [0.0, 0.0] {
        return held;
    }
    rounding.min((thinner * deepest).max(held))
}

/// How far a rail reaches from its centre line, as a multiple of its radius:
/// the largest piece `bound` the builder can pack for the path — its largest
/// scale times what its miters add — at ANY split depth, so the answer
/// holds whatever row budget the chain leaves the shape; and, for a rail
/// that twists or changes scale anywhere, the most the kernel's tube can
/// stand off that bound ([`TUBE_FAT_MAX`]: the field reads no less than the
/// distance to THAT tube, at any radius). What a bounding box round the
/// path must be padded by; 0 for a path of no length. `keep_height`: the
/// section keeps its height ([`RailSection::keep_height`], as
/// [`rail_keep_width`] finds it), so it reaches a section radius out
/// whatever the scale under 1.
#[must_use]
pub fn rail_reach(
    segments: &[Seg3],
    seg_scales: &[[f64; 2]],
    seg_twists: &[[f64; 2]],
    is_cyclic: bool,
    keep_height: bool,
) -> f64 {
    let Some(mut path) = Path::new(segments, seg_scales, seg_twists, is_cyclic) else {
        return 0.0;
    };
    path.keep = keep_height;
    // (A hair over, for the f32 the rows store a bound in.)
    (0..=MAX_SPLIT_DEPTH)
        .map(|depth| {
            let (pieces, _) = path.pieces(path.spans.len(), depth);
            let bound = pieces.iter().map(Piece::bound).fold(0.0, f64::max);
            if pieces.iter().all(Piece::plain) {
                bound
            } else {
                bound * TUBE_FAT_MAX
            }
        })
        .fold(0.0, f64::max)
        * (1.0 + 1e-6)
}

/// The rings of a display mesh of the rail: the section's outline
/// ([`rail_section_outline`]) carried along the path with the frames, scales
/// and twists the field is built with, in path order — every ring the same
/// number of points, in the caller's units (nothing is centred). A corner's
/// ring lies in its miter plane; a miter cut at the limit gets a ring on
/// either side of the cut. `steps` rings go to a piece that bends, twists or
/// changes scale unevenly; a straight plain one has its two ends only.
/// Returns the rings and whether they close into a loop (no caps then).
#[must_use]
pub fn rail_rings(
    segments: &[Seg3],
    seg_scales: &[[f64; 2]],
    seg_twists: &[[f64; 2]],
    is_cyclic: bool,
    radius: f64,
    section: &RailSection,
    steps: usize,
) -> (Vec<Vec<[f64; 3]>>, bool) {
    let Some(mut path) = Path::new(segments, seg_scales, seg_twists, is_cyclic) else {
        return (Vec::new(), false);
    };
    let built = Section::new(section);
    // A section that keeps its height is drawn at the tube radius, its
    // width slid by the scale as the field slides it.
    let keep_width = built.keep_width(section);
    path.keep = keep_width > 0.0;
    let (pieces, looped) = path.pieces(path.spans.len(), MAX_SPLIT_DEPTH);
    let outline = built.outline;
    let radius = radius.abs();
    let steps = steps.max(1);
    let mut rings: Vec<Vec<[f64; 3]>> = Vec::new();

    for (i, pc) in pieces.iter().enumerate() {
        let p = &pc.p;
        let (tan0, tan1) = (pc.tangent(0), pc.tangent(1));
        let e = sub(p[3], p[0]);
        let plain = dist_to_chord(p[1], p[0], e).max(dist_to_chord(p[2], p[0], e)) <= 1e-6 * len(e)
            && pc.twist.iter().all(|w| (w - pc.twist[0]).abs() <= 1e-6)
            && (0..4).all(|k| {
                let even = pc.scale[0] + (pc.scale[3] - pc.scale[0]) * k as f64 / 3.0;
                (pc.scale[k] - even).abs() <= 1e-6
            });
        let count = if plain { 1 } else { steps };
        // The ring at a piece's start is its neighbour's last one, but for
        // the path's first piece and across a cut miter; a loop's last ring
        // is its first.
        let cut = |h: [f64; 2]| h[0] * h[0] + h[1] * h[1] > MITER_SIN2;
        let first = usize::from(i != 0 && !cut(pc.lean[0]));
        let closes = i + 1 == pieces.len() && looped && !cut(pc.lean[1]);
        for k in first..count + usize::from(!closes) {
            let u = k as f64 / count as f64;
            let v = 1.0 - u;
            let at = [
                v * v * v * p[0][0]
                    + 3.0 * v * v * u * p[1][0]
                    + 3.0 * v * u * u * p[2][0]
                    + u * u * u * p[3][0],
                v * v * v * p[0][1]
                    + 3.0 * v * v * u * p[1][1]
                    + 3.0 * v * u * u * p[2][1]
                    + u * u * u * p[3][1],
                v * v * v * p[0][2]
                    + 3.0 * v * v * u * p[1][2]
                    + 3.0 * v * u * u * p[2][2]
                    + u * u * u * p[3][2],
            ];
            let tan = if k == 0 {
                tan0
            } else if k == count {
                tan1
            } else {
                unit(velocity(p, u))
            };
            let nrm = carry(pc.normal, tan0, tan);
            let bin = cross(tan, nrm);
            let s = bezier(&pc.scale, u).max(0.0);
            let (scale, shape) = if keep_width > 0.0 {
                (
                    radius,
                    std::borrow::Cow::Owned(keep_narrowed(
                        &outline,
                        rail_keep_slide(keep_width, s),
                    )),
                )
            } else {
                (radius * s, std::borrow::Cow::Borrowed(&outline[..]))
            };
            // Where a sharp miter is cut: as far out as the section reaches.
            let miter = MITER_LIMIT * (radius * pc.reach_at(s));
            let (sin, cos) = bezier(&pc.twist, u).sin_cos();
            // A ring on a joint is slid along the tangent onto the joint's
            // plane (and back to a cut miter's face).
            let end = if k == 0 {
                Some(0)
            } else if k == count {
                Some(1)
            } else {
                None
            };
            let ring = shape
                .iter()
                .map(|o| {
                    let (x, y) = (
                        scale * (o[0] * cos - o[1] * sin),
                        scale * (o[0] * sin + o[1] * cos),
                    );
                    let mut slide = 0.0;
                    if let Some(end) = end {
                        let h = pc.lean[end];
                        let s2 = h[0] * h[0] + h[1] * h[1];
                        if s2 > 0.0 {
                            let lean = x * h[0] + y * h[1];
                            let c = (1.0 - s2).sqrt();
                            slide = lean / c;
                            if s2 > MITER_SIN2 {
                                let s = s2.sqrt();
                                slide = slide.min((miter - lean / s * c) / s);
                            }
                            if end == 0 {
                                slide = -slide;
                            }
                        }
                    }
                    [
                        at[0] + x * nrm[0] + y * bin[0] + slide * tan[0],
                        at[1] + x * nrm[1] + y * bin[1] + slide * tan[1],
                        at[2] + x * nrm[2] + y * bin[2] + slide * tan[2],
                    ]
                })
                .collect();
            rings.push(ring);
        }
    }
    (rings, looped)
}

#[cfg(test)]
mod new_profile_tests {
    use super::*;

    #[test]
    fn counted_sections_keep_small_smoothing_knees() {
        for k in [0.004_f64, 0.0004] {
            for count in [1_u32, 4, 16] {
                let profile = 33 + 2 * (count - 1);
                let pitch = k / f64::from(2 * count + 1);
                let smooth = pitch * 0.5;
                let cut = |s| {
                    profile_cut(
                        [0.0, 0.0],
                        [1.0, 0.0],
                        [0.0, 1.0],
                        k * 4.0,
                        std::f64::consts::FRAC_PI_2,
                        profile,
                        s,
                    )
                };
                let Cut::Polyline(hard) = cut(0.0) else {
                    panic!("hard contour missing")
                };
                let Cut::Polyline(softened) = cut(smooth) else {
                    panic!("soft contour missing")
                };
                assert_ne!(hard, softened, "k{k} count{count}: Smooth did nothing");
                assert!(
                    softened.len() > hard.len(),
                    "smoothed knees must be represented"
                );
                for point in &softened {
                    let field = eas3l_sdf::profiles::profile_max(
                        -point[1],
                        point[0],
                        k,
                        f64::from(profile),
                        smooth,
                    );
                    assert!(field.abs() < k * 1e-10);
                }
                let support = k + 2.0 * smooth;
                assert!((softened[0][0] + support).abs() < k * 1e-10);
                assert!(softened[0][1].abs() < k * 1e-10);
            }
        }
    }

    #[test]
    fn spherical_and_step_sections_follow_the_zero_contour_and_smooth_knees() {
        let incoming = [1.0, 0.0];
        for degrees in [30.0_f64, 90.0, 150.0, -90.0] {
            let angle = degrees.to_radians();
            let outgoing = [angle.cos(), angle.sin()];
            let side = angle.signum();
            let na = [0.0, -side];
            let nb = [side * outgoing[1], -side * outgoing[0]];
            let k = 0.25 * 0.5 * angle.abs().sin();
            for profile in (5_u32..=13).chain([32, 33, 38, 39, 62, 63]) {
                let mut first = None;
                for fraction in [0.0_f64, 0.1, 0.5, 2.0] {
                    let smooth = k * fraction;
                    let cut = profile_cut(
                        [0.0, 0.0],
                        incoming,
                        outgoing,
                        0.5,
                        angle.abs(),
                        profile,
                        smooth,
                    );
                    let Cut::Polyline(points) = cut else {
                        panic!("new profile did not lower");
                    };
                    assert!(points.len() >= 3);
                    for point in &points {
                        let ea = point[0] * na[0] + point[1] * na[1];
                        let eb = point[0] * nb[0] + point[1] * nb[1];
                        let field =
                            eas3l_sdf::profiles::profile_max(ea, eb, k, f64::from(profile), smooth);
                        assert!(
                            field.abs() < 1e-12,
                            "p={profile} theta={degrees} s={smooth}: {field}"
                        );
                    }
                    if fraction == 0.0 {
                        if profile == 7 {
                            assert_eq!(points.len(), 5);
                        }
                        if profile == 8 {
                            assert_eq!(points.len(), 3);
                        }
                        first = Some(points.clone());
                    } else if eas3l_schema::booleans::counted_steps(f64::from(profile))
                        .is_some_and(|(_, inward)| !inward)
                    {
                        assert_eq!(first.as_ref().unwrap(), &points, "Steps Out ignores Smooth");
                    } else {
                        assert_ne!(
                            first.as_ref().unwrap(),
                            &points,
                            "p{profile} Smooth did nothing"
                        );
                    }
                    let det = na[0] * nb[1] - na[1] * nb[0];
                    let sm = if let Some((count, inward)) =
                        eas3l_schema::booleans::counted_steps(f64::from(profile))
                    {
                        if inward {
                            smooth.min(k / f64::from(2 * count + 1) * 0.5)
                        } else {
                            0.0
                        }
                    } else {
                        smooth.min(k * 0.5)
                    };
                    let support = k + 2.0 * sm;
                    let tolerance = OUTLINE_FIT.min(k * 1e-4);
                    for sample in 0..=1000 {
                        let d = support * (1.0 - f64::from(sample) / 500.0);
                        let drop = -eas3l_sdf::profiles::profile_min(
                            d * 0.5,
                            -d * 0.5,
                            k,
                            f64::from(profile),
                            smooth,
                        );
                        let a = d * 0.5 - drop;
                        let b = -d * 0.5 - drop;
                        let point = [(a * nb[1] - na[1] * b) / det, (na[0] * b - a * nb[0]) / det];
                        let fit = points
                            .windows(2)
                            .map(|pair| dist_to_edge(point, pair[0], pair[1]))
                            .fold(f64::INFINITY, f64::min);
                        assert!(
                            fit <= tolerance * 1.05 + 1e-12,
                            "p={profile} theta={degrees} s={smooth} d={d} at {point:?}: fit {fit}, tol {tolerance}; points={points:?}"
                        );
                    }
                }
            }
        }
    }
}
