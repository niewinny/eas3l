//! CURVE (8) — the outline as circular arcs and straight runs.
//!
//! The rows `sd_curve_faces_2d` (sdf) / `sdCurveFaces2D` (WGSL) walk describe a
//! closed chain of ARCS joined by straight FACES: per vertex an arc from
//! `Tprev` to `Tnext` (centre, radius, turning sign, wedge), and from one
//! vertex's `Tnext` to the next one's `Tprev` a straight face — or nothing
//! at all when the two coincide. So an arc may end exactly where the next
//! one starts, tangent to it or not; a straight run between two arcs costs
//! no row; and a corner needs a row of its own only where two straight
//! faces meet.
//!
//! [`outline_buffer`] builds that chain from the outline's cubic Béziers
//! directly, instead of rounding the corners of a tangent polygon
//! (`faces_from_bezier_oriented`, which TEXT still uses):
//!
//! * **Corners are the path's.** Where two segments join with a tangent
//!   break, a piece ends and the next one starts at that very point.
//! * **One arc a span.** A smooth run of curve is cut into spans, and each
//!   span that turns gets the arc through its two ends that turns as far
//!   as the curve does there ([`Reach::round`]) — it crosses the curve
//!   mid-span and strays to either side alike, about as close as one arc
//!   gets.
//! * **Arcs meet tangent to tangent.** Two neighbouring arcs either touch
//!   at the point they share (after turning a little further, where they
//!   would otherwise make a bump there; a bump too big for that is eased by
//!   a small arc of its own) or are joined by the straight run that is
//!   tangent to both ([`assemble`]). A span that does not turn — an
//!   inflection, a straight stretch — is that straight run and nothing
//!   else.
//! * **As few arcs as the tolerance allows.** The spans of a segment are
//!   as long as keeps the curve within [`FIT_SHARE`] of the outline's
//!   diagonal, and share that error evenly ([`partition`]).
//! * **The cap rounding rounds what bends tighter than it.** With a
//!   rounding, every convex corner, and every convex stretch of curve that
//!   bends tighter than the rounding, is replaced by a fillet of that radius
//!   tangent to the pieces on both sides, as far as half the run to the
//!   next one allows ([`round_convex`]). The extrude tail rolls the cap
//!   along the outline's interior offsets, and those crease inside anything
//!   convex and tighter than the roll (see `vertex_fillet`); a smooth tip
//!   is a corner spread out and is treated as one.
//! * **It blunts a point; it does not eat an arm.** The rounding is the
//!   radius of the cap's edge, so in plan it may move a corner or a tip no
//!   further than it moves a right angle ([`MOVE_SHARE`] of itself). A
//!   right angle and anything blunter gets the whole radius; a sharper
//!   point gets the largest fillet that keeps to that, and keeps a ridge in
//!   the roll past it. What a point's own rounding took off already is the
//!   path's, and is not counted.
//!
//! Positions are packed centred on the prim `bbox_center`, like every other
//! curve buffer.
//!
//! CURVE_REVOLVE (10) is the same rows read at (distance from the axis,
//! height): [`revolve_buffer`] builds a PROFILE the same way, after closing
//! it round the far side of the axis where it closes along or beyond it —
//! a stretch on the axis is no surface, and the walk must not measure to it.
//! A profile's rounding is the shape's own, as a rounded cylinder's is: its
//! fillets take the whole radius wherever that fits, however far it moves a
//! point.

use super::{cubic_deriv, cubic_eval, Pt, Seg};
use eas3l_sdf::primitives::sd_curve_faces_2d;

/// The fit tolerance, as a share of the outline's diagonal: how far the
/// built outline may stand off the curve.
const FIT_SHARE: f64 = 5.0e-4;
/// The fit keeps the SAMPLED deviation within this share of the tolerance —
/// the true peak sits a little above the largest sample.
const FIT_MARGIN: f64 = 0.9;
/// The spans are planned for arcs that, each on its own, keep this share of
/// what the fit allows; the rest is room for what fitting an arc to its
/// neighbours costs.
const PLAN_SHARE: f64 = 0.8;
/// A stretch that stays this close to its chord (share of the diagonal) is
/// a straight line.
const FLAT_SHARE: f64 = 2.0e-6;
/// An arc turning less than this is packed as its chord. The kernel tells an
/// arc's ends by the cosine of half its turn, stored in f32: below about
/// half a degree that cosine is too close to 1 to say where the arc ends.
const FLAT_TURN: f64 = 0.01;
/// The most one arc may turn (a third of a circle), so the chords the
/// kernel's winding fallback reads stay a fair picture of the outline.
const ARC_TURN_MAX: f64 = 2.0 * std::f64::consts::FRAC_PI_3 + 1.0e-6;
/// Two segments whose tangents differ by less than this where they join run
/// on as one smooth run.
const SMOOTH_KINK: f64 = 1.0e-3;
/// Two directions closer than this are one.
const JOIN_KINK: f64 = 1.0e-4;
/// A tangent break of at least this is a corner: it bounds the room a
/// neighbouring corner's fillet may take, and gets one itself when convex.
const CORNER_MIN: f64 = 0.02;
/// Points of the curve a span's deviation is sampled at, per segment: while
/// the spans are planned, and when the laid pieces are checked.
const PLAN_SAMPLES: usize = 8;
const SPAN_SAMPLES: usize = 16;
/// How many segments one arc may span.
const LOOKAHEAD: usize = 8;
/// The shortest span, as a share of its segment's parameter: one that still
/// cannot be followed is taken as it comes.
const MIN_SPAN: f64 = 1.0 / 128.0;
/// Tries at how far one arc reaches along a segment.
const REACH_STEPS: usize = 6;
/// How far above the level that would share the error evenly a segment's
/// spans are cut again, in the order tried.
const BALANCE_SLACK: [f64; 3] = [1.05, 1.2, 1.45];
/// How often the arcs' turns are evened out over the joints.
const JOINT_SWEEPS: usize = 4;
/// How far an arc strays further, per unit of chord, for each radian its
/// half turn grows by: at its quarter points (where it strays most
/// already) and at its middle (where it did not stray at all).
const SWEEP_MOVES: (f64, f64) = (0.17, 0.25);
/// The radius of the small arc that eases a bump two arcs cannot take up
/// themselves, as a share of the tighter of the two.
const EASE_SHARE: f64 = 0.5;
/// Where two straight pieces of a smooth run meet at an angle, the share of
/// the shorter one the arc that eases the corner takes, and the widest
/// angle that is eased.
const EASE_LINE: f64 = 0.25;
const EASE_TURN_MAX: f64 = 0.5;
/// How often the segments whose arcs the curve strays from are planned
/// again, finer, and the run laid again — the first few times with the
/// whole segment's spans kept even, then by halving the spans that stray.
const REFINE_PASSES: usize = 8;
const EVEN_PASSES: usize = 2;
/// An inflection this close to a segment's end (in its parameter) gets no
/// span of its own.
const INFLECTION_MARGIN: f64 = 1.0e-3;
/// A stretch left between an inflection's straight span and its segment's
/// end is a sliver when shorter than this share of half the span.
const SLIVER: f64 = 0.3;
/// What a segment's level is lowered by, and how often, until it takes one
/// more span.
const LEVEL_DROP: f64 = 0.8;
const LEVEL_DROPS: usize = 4;
/// How many pieces on either side of a corner or tip its fillet is tried
/// on, counting those it could end on.
const FILLET_REACH: usize = 6;
/// A convex arc bends tighter than the cap rounding when its radius falls
/// this share short of it. An arc any closer creases the roll by a degree
/// at most, in the last hundredth of its depth.
const TIGHT_SLACK: f64 = 0.01;
/// How far inside a fillet's circle the outline it replaces may stand, as a
/// share of the radius, and still count as outside it.
const CLEAR_SLACK: f64 = 1.0e-6;
/// The furthest the cap rounding may move a corner or a tip, as a share of
/// the rounding: what it moves a right angle, sqrt(2) - 1.
const MOVE_SHARE: f64 = std::f64::consts::SQRT_2 - 1.0;
/// A stretch between two tight arcs no longer than this share of the longer
/// of the two is part of their tip: the fit bridges two arcs with a straight
/// run of a twentieth of an arc as a rule, and a seventh at the outside.
const TIP_GAP: f64 = 0.25;
/// How often a fit that needs more vertices than the budget is redone at
/// twice the tolerance.
const BUDGET_TRIES: usize = 12;
/// A point of a profile within this share of the profile's radius of the
/// axis is on it.
const AXIS_SHARE: f64 = 1.0e-6;
/// How far beyond the axis a profile is closed, in profile sizes: further
/// than any point the field is asked about stands from the surface.
const AXIS_FAR: f64 = 8.0;

fn sub(a: Pt, b: Pt) -> Pt {
    [a[0] - b[0], a[1] - b[1]]
}

fn add(a: Pt, b: Pt) -> Pt {
    [a[0] + b[0], a[1] + b[1]]
}

fn mul(a: Pt, s: f64) -> Pt {
    [a[0] * s, a[1] * s]
}

fn dot(a: Pt, b: Pt) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn cross(a: Pt, b: Pt) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn len(a: Pt) -> f64 {
    a[0].hypot(a[1])
}

fn dist(a: Pt, b: Pt) -> f64 {
    len(sub(a, b))
}

/// `a` turned a quarter turn to the left.
fn left(a: Pt) -> Pt {
    [-a[1], a[0]]
}

fn unit(a: Pt) -> Option<Pt> {
    let l = len(a);
    (l > 0.0 && l.is_finite()).then(|| [a[0] / l, a[1] / l])
}

/// The signed angle from `a` to `b` (positive = to the left), in (-pi, pi].
fn angle(a: Pt, b: Pt) -> f64 {
    cross(a, b).atan2(dot(a, b))
}

/// One piece of the built outline, travelled from `a` to `b` with the
/// material on the left.
#[derive(Clone, Copy, Debug)]
enum Piece {
    Line {
        a: Pt,
        b: Pt,
    },
    /// `turn` is the signed angle the arc sweeps about `o`: positive turns
    /// left (the centre is inside the outline), negative right.
    Arc {
        a: Pt,
        b: Pt,
        o: Pt,
        r: f64,
        turn: f64,
    },
}

impl Piece {
    fn start(&self) -> Pt {
        match *self {
            Piece::Line { a, .. } | Piece::Arc { a, .. } => a,
        }
    }

    fn end(&self) -> Pt {
        match *self {
            Piece::Line { b, .. } | Piece::Arc { b, .. } => b,
        }
    }

    fn length(&self) -> f64 {
        match *self {
            Piece::Line { a, b } => dist(a, b),
            Piece::Arc { r, turn, .. } => r * turn.abs(),
        }
    }

    /// Unit direction of travel at the piece's start (`at_end` false) or end.
    fn tangent(&self, at_end: bool) -> Pt {
        match *self {
            Piece::Line { a, b } => unit(sub(b, a)).unwrap_or([1.0, 0.0]),
            Piece::Arc { a, b, o, turn, .. } => {
                let spoke = unit(sub(if at_end { b } else { a }, o)).unwrap_or([1.0, 0.0]);
                mul(left(spoke), turn.signum())
            }
        }
    }

    /// Distance from `p` to the piece.
    fn distance(&self, p: Pt) -> f64 {
        match *self {
            Piece::Line { a, b } => {
                let d = sub(b, a);
                let l2 = dot(d, d);
                if l2 <= 0.0 {
                    return dist(p, a);
                }
                let t = (dot(sub(p, a), d) / l2).clamp(0.0, 1.0);
                dist(p, add(a, mul(d, t)))
            }
            Piece::Arc { a, b, o, r, turn } => {
                // Between the spokes to the arc's two ends (an arc turns
                // less than half a circle): the nearest point is on it.
                let (spoke, side) = (sub(p, o), turn.signum());
                if cross(sub(a, o), spoke) * side >= 0.0 && cross(spoke, sub(b, o)) * side >= 0.0 {
                    (len(spoke) - r).abs()
                } else {
                    dist(p, a).min(dist(p, b))
                }
            }
        }
    }

    /// Distance from `p` to the point of the piece furthest from it.
    fn farthest(&self, p: Pt) -> f64 {
        match *self {
            Piece::Line { a, b } => dist(p, a).max(dist(p, b)),
            Piece::Arc { a, b, o, r, turn } => {
                // Beyond the centre, where that lies between the spokes to
                // the arc's two ends; else at one of the ends.
                let (spoke, side) = (sub(o, p), turn.signum());
                if cross(sub(a, o), spoke) * side >= 0.0 && cross(spoke, sub(b, o)) * side >= 0.0 {
                    len(spoke) + r
                } else {
                    dist(p, a).max(dist(p, b))
                }
            }
        }
    }

    /// The piece cut short to end at `at` (a point on it).
    fn ending_at(&self, at: Pt) -> Piece {
        match *self {
            Piece::Line { a, .. } => Piece::Line { a, b: at },
            Piece::Arc { a, o, r, turn, .. } => Piece::Arc {
                a,
                b: at,
                o,
                r,
                turn: (angle(sub(a, o), sub(at, o)) * turn.signum()).max(0.0) * turn.signum(),
            },
        }
    }

    /// The piece cut short to start at `at` (a point on it).
    fn starting_at(&self, at: Pt) -> Piece {
        match *self {
            Piece::Line { b, .. } => Piece::Line { a: at, b },
            Piece::Arc { b, o, r, turn, .. } => Piece::Arc {
                a: at,
                b,
                o,
                r,
                turn: (angle(sub(at, o), sub(b, o)) * turn.signum()).max(0.0) * turn.signum(),
            },
        }
    }

    /// A piece the kernel can tell the ends of: an arc that turns too
    /// little is its chord.
    fn settled(self) -> Piece {
        match self {
            Piece::Arc { a, b, turn, .. } if turn.abs() < FLAT_TURN => Piece::Line { a, b },
            other => other,
        }
    }
}

/// The arc that leaves `s` toward `q` and reaches `e` coming from `q`, where
/// `q` is as far from `s` as from `e`: the fillet of the corner `s, q, e`.
fn arc_through(s: Pt, q: Pt, e: Pt) -> Option<Piece> {
    let arrive = unit(sub(q, s))?;
    let turn = angle(arrive, unit(sub(e, q))?);
    let r = dist(q, s) / (0.5 * turn.abs()).tan();
    (r.is_finite() && r > 0.0).then(|| Piece::Arc {
        a: s,
        b: e,
        o: add(s, mul(left(arrive), r * turn.signum())),
        r,
        turn,
    })
}

/// Unit tangent of `seg` at `t`; at an end whose handle sits on its point,
/// the direction to the next control point that does not.
fn seg_tangent(seg: &Seg, t: f64) -> Option<Pt> {
    let floor = 1.0e-9 * (dist(seg[0], seg[1]) + dist(seg[1], seg[2]) + dist(seg[2], seg[3]));
    let (d, _) = cubic_deriv(seg, t);
    if len(d) > floor {
        return unit(d);
    }
    let order: [(usize, usize); 3] = if t < 0.5 {
        [(0, 1), (0, 2), (0, 3)]
    } else {
        [(2, 3), (1, 3), (0, 3)]
    };
    order
        .iter()
        .map(|&(a, b)| sub(seg[b], seg[a]))
        .find(|d| len(*d) > floor)
        .and_then(unit)
}

/// Whether a cubic is a straight line from its first point to its last:
/// both handles on the chord.
fn is_line(seg: &Seg, floor: f64) -> bool {
    let chord = sub(seg[3], seg[0]);
    let l = len(chord);
    if l <= floor {
        return false;
    }
    let slack = 1.0e-5 * l + floor;
    [seg[1], seg[2]]
        .iter()
        .all(|h| (cross(chord, sub(*h, seg[0])) / l).abs() <= slack)
}

/// A stretch of a smooth run: from segment `i` at `t0` to segment `j` at `t1`.
#[derive(Clone, Copy)]
struct Span {
    i: usize,
    t0: f64,
    j: usize,
    t1: f64,
    /// Planned to go without an arc whatever it turns (an inflection).
    straight: bool,
}

/// A circle an arc lies on, and which way the arc goes round it: `side` +1
/// turns left (the centre is on the left of travel), -1 right. A point is a
/// circle of no radius.
#[derive(Clone, Copy)]
struct Round {
    o: Pt,
    r: f64,
    side: f64,
}

/// Where the straight run from `a` on to `b` leaves the one and lands on
/// the other: the two circles' common tangent that suits the way each is
/// travelled (outer for two that turn alike, crossing for two that do not).
/// `None` when they have none — one inside the other, or two that turn
/// opposite ways and overlap.
fn tangent(a: &Round, b: &Round) -> Option<(Pt, Pt)> {
    let between = sub(b.o, a.o);
    let d = len(between);
    if d <= 1.0e-12 * (a.r + b.r) || d <= 0.0 {
        return None;
    }
    let cos = (b.side * b.r - a.side * a.r) / d;
    if cos.abs() > 1.0 {
        return None;
    }
    let along = mul(between, 1.0 / d);
    // The tangent's left normal: both centres lie off it by their radius.
    let normal = add(mul(along, cos), mul(left(along), (1.0 - cos * cos).sqrt()));
    Some((
        sub(a.o, mul(normal, a.side * a.r)),
        sub(b.o, mul(normal, b.side * b.r)),
    ))
}

/// What the fit reads off the curve along one span.
struct Reach {
    p0: Pt,
    p1: Pt,
    /// Unit chord, and its length.
    chord: Pt,
    length: f64,
    /// Points of the curve after the span's start, up to its end.
    samples: Vec<Pt>,
    /// Half the angle the curve's tangent turns by over the span (positive
    /// = to the left): the half turn of the span's arc. `None` for a span
    /// that gets no arc — it stays on its chord, or hardly turns.
    half: Option<f64>,
    /// The curve turns too far along the span for one arc.
    wild: bool,
}

impl Reach {
    /// Read span `s` of `run`, sampling the curve `per_seg` times a segment.
    fn read(run: &[Seg], s: Span, per_seg: usize, flat: f64) -> Option<Reach> {
        let p0 = cubic_eval(&run[s.i], s.t0);
        let p1 = cubic_eval(&run[s.j], s.t1);
        let chord = unit(sub(p1, p0))?;
        let t0 = seg_tangent(&run[s.i], s.t0)?;
        let t1 = seg_tangent(&run[s.j], s.t1)?;
        let mut samples: Vec<Pt> = Vec::with_capacity(per_seg * (s.j - s.i + 1));
        for (k, seg) in run.iter().enumerate().take(s.j + 1).skip(s.i) {
            let lo = if k == s.i { s.t0 } else { 0.0 };
            let hi = if k == s.j { s.t1 } else { 1.0 };
            for step in 1..per_seg {
                samples.push(cubic_eval(
                    seg,
                    lo + (hi - lo) * step as f64 / per_seg as f64,
                ));
            }
            if k < s.j {
                samples.push(seg[3]);
            }
        }
        samples.push(p1);
        let mut reach = Reach {
            p0,
            p1,
            chord,
            length: dist(p0, p1),
            samples,
            half: None,
            wild: false,
        };
        let (lead, trail) = (angle(t0, chord), angle(chord, t1));
        let half = 0.5 * (lead + trail);
        let quarter = std::f64::consts::FRAC_PI_2;
        reach.wild =
            2.0 * half.abs() > ARC_TURN_MAX || lead.abs() > quarter || trail.abs() > quarter;
        if s.straight {
            reach.wild = false;
        } else if !reach.wild && 2.0 * half.abs() >= FLAT_TURN && reach.off_chord() > flat {
            reach.half = Some(half);
        }
        Some(reach)
    }

    /// The circle through the span's two ends whose arc between them turns
    /// by twice `half`.
    fn round(&self, half: f64) -> Round {
        let r = self.length / (2.0 * half.abs().sin());
        let mid = mul(add(self.p0, self.p1), 0.5);
        Round {
            o: add(
                mid,
                mul(left(self.chord), half.signum() * r * half.abs().cos()),
            ),
            r,
            side: half.signum(),
        }
    }

    /// How far the curve strays from the span's chord.
    fn off_chord(&self) -> f64 {
        self.samples
            .iter()
            .map(|p| cross(self.chord, sub(*p, self.p0)).abs())
            .fold(0.0, f64::max)
    }

    /// How far the curve strays from the span's own piece when no neighbour
    /// has a say: the arc through its ends that turns as far as the curve
    /// does, or the chord.
    fn natural(&self) -> f64 {
        if self.wild {
            return f64::INFINITY;
        }
        match self.half {
            None => self.off_chord(),
            Some(half) => {
                let round = self.round(half);
                self.samples
                    .iter()
                    .map(|p| (dist(*p, round.o) - round.r).abs())
                    .fold(0.0, f64::max)
            }
        }
    }
}

/// How far the curve strays from the piece of span `s` on its own
/// (`Reach::natural`); infinitely for a span one piece cannot follow.
fn natural(run: &[Seg], s: Span, flat: f64) -> f64 {
    Reach::read(run, s, PLAN_SAMPLES, flat).map_or(f64::INFINITY, |r| r.natural())
}

/// Where `seg` stops bending one way and starts bending the other: the
/// parameters of its inflections, in order (a cubic has at most two).
fn inflections(seg: &Seg) -> ([f64; 2], usize) {
    let (a, b, c) = (
        sub(seg[1], seg[0]),
        sub(seg[2], seg[1]),
        sub(seg[3], seg[2]),
    );
    // cross(B', B'') is, up to a factor, this quadratic in t.
    let (ab, ac, bc) = (cross(a, b), cross(a, c), cross(b, c));
    let (qa, qb, qc) = (ab - ac + bc, ac - 2.0 * ab, ab);
    let mut roots = [0.0; 2];
    let mut count = 0;
    let mut keep = |t: f64| {
        if t > INFLECTION_MARGIN && t < 1.0 - INFLECTION_MARGIN {
            roots[count] = t;
            count += 1;
        }
    };
    if qa.abs() > 1.0e-9 * (qb.abs() + qc.abs()) {
        let disc = qb * qb - 4.0 * qa * qc;
        if disc > 0.0 {
            let root = disc.sqrt();
            let (lo, hi) = ((-qb - root) / (2.0 * qa), (-qb + root) / (2.0 * qa));
            keep(lo.min(hi));
            keep(lo.max(hi));
        }
    } else if qb.abs() > 0.0 {
        keep(-qc / qb);
    }
    (roots, count)
}

/// The stretch `from..to` of segment `i` cut into spans one arc each can
/// follow within `level`, every span reaching about as far as it can.
/// Returns where the spans end and how far the curve strays from each.
fn march(run: &[Seg], i: usize, (from, to): (f64, f64), level: f64, flat: f64) -> Vec<(f64, f64)> {
    let stray = |t0: f64, t1: f64| {
        natural(
            run,
            Span {
                i,
                t0,
                j: i,
                t1,
                straight: false,
            },
            flat,
        )
    };
    let mut cuts: Vec<(f64, f64)> = Vec::new();
    let mut t = from;
    while to - t > MIN_SPAN {
        let mut far = to - t;
        let mut dev = stray(t, to);
        if dev <= level {
            cuts.push((to, dev));
            break;
        }
        // The error grows with the cube of the span: step down by the cube
        // root of the overshoot until the span fits, then back up once or
        // twice toward the last one that did not.
        let mut reached: Option<(f64, f64)> = None;
        let mut step = far;
        for _ in 0..REACH_STEPS {
            if let Some((ok, ok_dev)) = reached {
                let guess = if ok_dev > 0.5 * level {
                    ok * (0.95 * level / ok_dev).cbrt()
                } else {
                    0.5 * (ok + far)
                };
                step = guess.min(0.5 * (ok + far));
                if step < 1.03 * ok {
                    break;
                }
            } else {
                let shrink = if dev.is_finite() {
                    (0.9 * level / dev).cbrt().clamp(0.25, 0.95)
                } else {
                    0.5
                };
                step = (far * shrink).max(MIN_SPAN);
            }
            dev = stray(t, t + step);
            if dev <= level {
                reached = Some((step, dev));
            } else {
                far = step;
                if step <= MIN_SPAN {
                    break;
                }
            }
        }
        // Nothing fits however short: take the shortest step anyway.
        let (step, dev) = reached.unwrap_or((step, dev));
        t += step;
        cuts.push((t, dev));
    }
    // A sliver left over joins the last span.
    match cuts.last_mut() {
        Some(tail) => tail.0 = to,
        None => cuts.push((to, stray(from, to))),
    }
    cuts
}

/// The stretch `from..to` of segment `i`, which bends one way only, cut
/// into the fewest spans one arc each can follow within `level` (`march`),
/// then cut again with the level lowered until that number only just
/// suffices: the spans then share the error evenly, and a stretch that is
/// its own mirror image is cut that way too.
fn even_cuts(
    run: &[Seg],
    i: usize,
    stretch: (f64, f64),
    level: f64,
    flat: f64,
    out: &mut Vec<(f64, bool)>,
) {
    let mut cuts = march(run, i, stretch, level, flat);
    let count = cuts.len();
    if count > 1 {
        // The level at which that many spans stray alike is, to the cube
        // law, the cube of their mean cube root. Try a little above it.
        let mean = cuts.iter().map(|c| c.1.cbrt()).sum::<f64>() / count as f64;
        for slack in BALANCE_SLACK {
            let lower = slack * mean.powi(3);
            if lower >= level {
                break;
            }
            let even = march(run, i, stretch, lower, flat);
            if even.len() <= count {
                cuts = even;
                break;
            }
        }
    }
    out.extend(cuts.iter().map(|c| (c.0, false)));
}

/// Segment `i` cut into spans: where each ends, and whether it is a
/// straight one.
///
/// An arc cannot follow a curve through an inflection, and near one the
/// curve hardly bends: each inflection gets a STRAIGHT span centred on it,
/// as wide as keeps the curve within `level` of its chord — the outline
/// crosses there on the straight run between the arcs on either side. The
/// stretches between bend one way each and are cut for arcs (`even_cuts`).
fn partition(run: &[Seg], i: usize, level: f64, flat: f64) -> Vec<(f64, bool)> {
    let (at, count) = inflections(&run[i]);
    let fits = |t0: f64, t1: f64| {
        let span = Span {
            i,
            t0,
            j: i,
            t1,
            straight: true,
        };
        natural(run, span, flat) <= level
    };
    // The widest `w` up to `most` that `fit` takes, by halving.
    let widest = |most: f64, fit: &dyn Fn(f64) -> bool| {
        if fit(most) {
            return most;
        }
        let (mut lo, mut hi) = (0.0, most);
        for _ in 0..REACH_STEPS {
            let mid = 0.5 * (lo + hi);
            if fit(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    let mut cuts: Vec<(f64, bool)> = Vec::new();
    let mut from = 0.0;
    for k in 0..count {
        // As wide as fits, and no wider than half-way to what bounds it:
        // the segment's ends, the next inflection.
        let floor = if k == 0 {
            0.0
        } else {
            0.5 * (at[k - 1] + at[k])
        };
        let ceil = if k + 1 == count {
            1.0
        } else {
            0.5 * (at[k] + at[k + 1])
        };
        let wide = widest((at[k] - floor).min(ceil - at[k]), &|w| {
            fits(at[k] - w, at[k] + w)
        });
        let (mut lo, mut hi) = (at[k] - wide, at[k] + wide);
        // What little of the segment is left before the span (or after it)
        // would be a sliver of an arc turning against its neighbours: the
        // span starts at the segment's start instead, and is as long from
        // there as fits.
        if k == 0 && lo > 0.0 && lo < SLIVER * wide {
            lo = 0.0;
            hi = at[k] + widest(wide, &|w| fits(0.0, at[k] + w));
        } else if k + 1 == count && hi < 1.0 && 1.0 - hi < SLIVER * wide {
            hi = 1.0;
            lo = at[k] - widest(wide, &|w| fits(at[k] - w, 1.0));
        }
        if hi - lo <= MIN_SPAN {
            continue;
        }
        if lo - from > MIN_SPAN {
            even_cuts(run, i, (from, lo), level, flat, &mut cuts);
        } else if let Some(tail) = cuts.last_mut() {
            tail.0 = lo;
        }
        cuts.push((hi, true));
        from = hi;
    }
    if 1.0 - from > MIN_SPAN || cuts.is_empty() {
        even_cuts(run, i, (from, 1.0), level, flat, &mut cuts);
    } else if let Some(tail) = cuts.last_mut() {
        tail.0 = 1.0;
    }
    cuts
}

/// A stretch of a run planned as a unit: segments `i..=j` under one arc
/// (`cuts` empty), or the one segment `i` cut into spans (`partition`).
struct Stage {
    i: usize,
    j: usize,
    /// How far the curve may stray from each span's piece on its own.
    level: f64,
    cuts: Vec<(f64, bool)>,
}

impl Stage {
    fn cut(run: &[Seg], i: usize, level: f64, flat: f64) -> Stage {
        Stage {
            i,
            j: i,
            level,
            cuts: partition(run, i, level, flat),
        }
    }

    fn spans(&self, out: &mut Vec<Span>) {
        if self.cuts.is_empty() {
            out.push(Span {
                i: self.i,
                t0: 0.0,
                j: self.j,
                t1: 1.0,
                straight: false,
            });
        }
        let mut t0 = 0.0;
        for &(t1, straight) in &self.cuts {
            out.push(Span {
                i: self.i,
                t0,
                j: self.i,
                t1,
                straight,
            });
            t0 = t1;
        }
    }

    /// The stage planned finer, after the curve strayed from the pieces of
    /// its spans `strayed`: one arc over several segments becomes a stage a
    /// segment. A segment's level drops until it takes one more span, which
    /// keeps its spans even — or, `evenly` off (that did not help, or the
    /// level has dropped far enough), just the spans that strayed are
    /// halved.
    fn finer(self, run: &[Seg], flat: f64, strayed: &[usize], evenly: bool, out: &mut Vec<Stage>) {
        if self.j > self.i {
            out.extend((self.i..=self.j).map(|i| Stage::cut(run, i, self.level, flat)));
            return;
        }
        let mut level = self.level;
        for _ in 0..if evenly { LEVEL_DROPS } else { 0 } {
            level *= LEVEL_DROP;
            let cuts = partition(run, self.i, level, flat);
            if cuts.len() > self.cuts.len() {
                out.push(Stage {
                    level,
                    cuts,
                    ..self
                });
                return;
            }
        }
        let mut cuts: Vec<(f64, bool)> = Vec::with_capacity(self.cuts.len() + strayed.len());
        let mut t0 = 0.0;
        for (at, &(t1, straight)) in self.cuts.iter().enumerate() {
            if strayed.contains(&at) && t1 - t0 > 2.0 * MIN_SPAN {
                cuts.push((0.5 * (t0 + t1), straight));
            }
            cuts.push((t1, straight));
            t0 = t1;
        }
        out.push(Stage {
            level,
            cuts,
            ..self
        });
    }
}

/// The stages of a smooth run: an arc reaches from a segment's start to the
/// farthest segment end it can follow within `level`; a segment too curved
/// for one arc is cut into spans (`partition`).
fn plan_run(run: &[Seg], level: f64, flat: f64) -> Vec<Stage> {
    let mut stages: Vec<Stage> = Vec::with_capacity(run.len());
    let mut i = 0;
    while i < run.len() {
        let mut reached: Option<usize> = None;
        for j in i..run.len().min(i + LOOKAHEAD) {
            let whole = Span {
                i,
                t0: 0.0,
                j,
                t1: 1.0,
                straight: false,
            };
            if natural(run, whole, flat) > level {
                break;
            }
            reached = Some(j);
        }
        match reached {
            Some(j) => {
                stages.push(Stage {
                    i,
                    j,
                    level,
                    cuts: Vec::new(),
                });
                i = j + 1;
            }
            None => {
                stages.push(Stage::cut(run, i, level, flat));
                i += 1;
            }
        }
    }
    stages
}

/// Make the arc of span `k` turn by twice `want` and keep to it — its end
/// has to point one way. An arc that then hardly turns is no arc; one that
/// cannot serve (pinned already to something else, or too far round) is
/// reported `unfit`.
fn pin(k: usize, want: f64, half: &mut [Option<f64>], fixed: &mut [bool], unfit: &mut Vec<usize>) {
    let Some(now) = half[k] else { return };
    if fixed[k] && (want - now).abs() > JOIN_KINK || 2.0 * want.abs() > ARC_TURN_MAX {
        if !unfit.contains(&k) {
            unfit.push(k);
        }
    } else if 2.0 * want.abs() < FLAT_TURN {
        half[k] = None;
    } else {
        half[k] = Some(want);
        fixed[k] = true;
    }
}

/// Lay the straight piece `a -> b` after `pieces`. Where it follows another
/// straight piece at an angle an arc can show, the corner between the two
/// is eased with a small arc — the vertex the kernel needs there anyway.
fn lay_line(pieces: &mut Vec<Piece>, a: Pt, b: Pt) {
    if let Some(Piece::Line { a: from, b: at }) = pieces.last().copied() {
        if let (Some(arrive), Some(leave)) = (unit(sub(at, from)), unit(sub(b, a))) {
            let turn = angle(arrive, leave).abs();
            if dist(at, a) <= 0.0 && (FLAT_TURN..=EASE_TURN_MAX).contains(&turn) {
                let reach = EASE_LINE * dist(from, at).min(dist(a, b));
                let (start, end) = (sub(at, mul(arrive, reach)), add(a, mul(leave, reach)));
                if let Some(ease) = arc_through(start, at, end) {
                    pieces.pop();
                    pieces.extend([Piece::Line { a: from, b: start }, ease]);
                    pieces.push(Piece::Line { a: end, b });
                    return;
                }
            }
        }
    }
    pieces.push(Piece::Line { a, b });
}

/// What `assemble` made of a run.
struct Laid {
    pieces: Vec<Piece>,
    /// Per span, the range of pieces laid while it was walked.
    owned: Vec<(usize, usize)>,
    /// Spans whose arc could not be made to fit its neighbours.
    unfit: Vec<usize>,
    /// Spans whose arc the straight runs on either side used up.
    spent: Vec<usize>,
}

/// The pieces of a smooth run whose spans were read as `reaches`.
///
/// Every span that turns gets ONE arc, on the circle through its two ends
/// that turns as far as the curve does there (`Reach::round`). Two such
/// arcs do not quite agree on the tangent at the point they share, and what
/// happens there depends on which way they disagree:
///
/// * the outline DENTS at the point (the second arc sets off turned back
///   against the bend): the two circles' common tangent bridges the dent —
///   a straight run from one arc onto the other, tangent to both, standing
///   off the point by a hair. It costs the kernel nothing: it is the face
///   between two vertices;
/// * the outline BUMPS there (the second arc sets off turned further into
///   the bend), or the two arcs turn opposite ways: the arcs are made to
///   turn a little further until they meet tangent to tangent at the point.
///   Turning further never makes a bump of a neighbouring dent, so the fix
///   stays where it is needed;
/// * a bump too big for that — turning further would carry an arc off the
///   curve by more than it can `afford` — is eased by a small arc of its
///   own instead, tangent to both from the inside. That one costs a vertex.
///
/// A span that does not turn gets no arc: the straight run between the arcs
/// on either side spans it (their common tangent, again), which is also how
/// an inflection is crossed. Where the two circles have no such run near
/// the span, the span is its chord and the arcs on either side are made to
/// arrive and leave along it.
///
/// `pins` are the directions the run must leave / arrive along at its ends
/// (a straight piece runs on from there); `None` leaves an end free (a
/// corner). A `looped` run closes on itself. `straight` holds, per span,
/// whether it goes without an arc whatever it turns; `afford`, by how much
/// its arc's half turn may grow.
fn assemble(
    reaches: &[Option<Reach>],
    pins: [Option<Pt>; 2],
    looped: bool,
    straight: &[bool],
    afford: &[f64],
) -> Laid {
    let n = reaches.len();
    let mut half: Vec<Option<f64>> = (0..n)
        .map(|k| {
            reaches[k]
                .as_ref()
                .and_then(|r| r.half)
                .filter(|_| !straight[k])
        })
        .collect();
    let mut fixed = vec![false; n];
    let mut unfit: Vec<usize> = Vec::new();
    // A pinned end: the arc there leaves (arrives) along the pin.
    for (end, dir) in pins.iter().enumerate() {
        let k = if end == 0 { 0 } else { n - 1 };
        if let (Some(dir), Some(reach), false) = (dir, &reaches[k], looped) {
            let want = if end == 0 {
                angle(*dir, reach.chord)
            } else {
                angle(reach.chord, *dir)
            };
            pin(k, want, &mut half, &mut fixed, &mut unfit);
        }
    }
    let before = |k: usize| (k > 0 || looped).then(|| (k + n - 1) % n);
    let after = |k: usize| (k + 1 < n || looped).then(|| (k + 1) % n);
    let round = |half: &[Option<f64>], k: usize| {
        half[k].and_then(|a| reaches[k].as_ref().map(|r| r.round(a)))
    };
    // The straight run that spans a span with no arc: from the arc before
    // it (or the run's free end) onto the arc after it, tangent to both —
    // if they have one that stays near the span and leaves each arc most
    // of itself.
    let bridge = |half: &[Option<f64>], k: usize| -> Option<(Pt, Pt)> {
        let reach = reaches[k].as_ref()?;
        if half[k].is_some() || n < 2 {
            return None;
        }
        let (b, a) = (before(k), after(k));
        if b.is_none() && pins[0].is_some() || a.is_none() && pins[1].is_some() {
            return None;
        }
        let point = |o: Pt| Round {
            o,
            r: 0.0,
            side: 1.0,
        };
        let from = match b {
            Some(b) => round(half, b)?,
            None => point(reach.p0),
        };
        let to = match a {
            Some(a) => round(half, a)?,
            None => point(reach.p1),
        };
        let (leave, land) = tangent(&from, &to)?;
        let near = |at: Pt, node: Pt, other: Option<usize>| {
            dist(at, node) < 0.5 * reach.length
                && other.is_none_or(|o| {
                    reaches[o]
                        .as_ref()
                        .is_some_and(|r| dist(at, node) < 0.5 * r.length)
                })
        };
        (near(leave, reach.p0, b)
            && near(land, reach.p1, a)
            && dot(sub(land, leave), reach.chord) > 0.0)
            .then_some((leave, land))
    };
    // A span with no arc and no such run is its chord: the arcs on either
    // side arrive and leave along it. (An arc that hardly turns once it
    // does is no arc either, and its other neighbour gets the same.)
    for _ in 0..2 {
        for k in 0..n {
            let Some(reach) = &reaches[k] else { continue };
            if half[k].is_some() || bridge(&half, k).is_some() {
                continue;
            }
            if let Some((b, other)) = before(k).and_then(|b| Some((b, reaches[b].as_ref()?))) {
                let want = angle(other.chord, reach.chord);
                pin(b, want, &mut half, &mut fixed, &mut unfit);
            }
            if let Some((a, other)) = after(k).and_then(|a| Some((a, reaches[a].as_ref()?))) {
                let want = angle(reach.chord, other.chord);
                pin(a, want, &mut half, &mut fixed, &mut unfit);
            }
        }
    }
    // The joints: `(k, m)` for the point span `k` hands over to span `m` at.
    let joints: Vec<(usize, usize)> = (if looped && n > 1 { 0 } else { 1 }..n)
        .map(|m| ((m + n - 1) % n, m))
        .collect();
    // How far the outline turns at a joint as the arcs stand.
    let kink = |half: &[Option<f64>], k: usize, m: usize| match (
        half[k],
        half[m],
        &reaches[k],
        &reaches[m],
    ) {
        (Some(ak), Some(am), Some(rk), Some(rm)) => {
            Some((ak, am, angle(rk.chord, rm.chord) - ak - am))
        }
        _ => None,
    };
    // What each of a joint's two arcs would have to turn further by to take
    // up its kink, and whether the joint is a bump. An arc that turns the
    // kink's way can take it up; where neither does, the joint is a dent.
    // Shared so the longer arc, which a turn moves further, takes the
    // smaller part.
    let shares = |half: &[Option<f64>], k: usize, m: usize| {
        let (ak, am, kink) = kink(half, k, m)?;
        let takes_k = ak.signum() == kink.signum() && !fixed[k];
        let takes_m = am.signum() == kink.signum() && !fixed[m];
        let (lk, lm) = match (&reaches[k], &reaches[m]) {
            (Some(rk), Some(rm)) => (rk.length, rm.length),
            _ => (1.0, 1.0),
        };
        let bump = ak.signum() == am.signum() && ak.signum() == kink.signum();
        Some(match (takes_k, takes_m) {
            (true, true) => (kink * lm / (lk + lm), kink * lk / (lk + lm), bump),
            (true, false) => (kink, 0.0, bump),
            (false, true) => (0.0, kink, bump),
            (false, false) => (0.0, 0.0, bump && kink.abs() > JOIN_KINK),
        })
    };
    // The bumps to ease with an arc of their own: more than their arcs can
    // afford, or between two arcs that are both pinned.
    let eased: Vec<bool> = joints
        .iter()
        .map(|&(k, m)| {
            shares(&half, k, m).is_some_and(|(to_k, to_m, bump)| {
                let pinned = to_k == 0.0 && to_m == 0.0;
                bump && (to_k.abs() > afford[k] || to_m.abs() > afford[m] || pinned)
            })
        })
        .collect();
    for _ in 0..JOINT_SWEEPS {
        let mut more = vec![0.0_f64; n];
        for (&(k, m), _) in joints.iter().zip(&eased).filter(|(_, eased)| !**eased) {
            let Some((to_k, to_m, _)) = shares(&half, k, m) else {
                continue;
            };
            if to_k.abs() > more[k].abs() {
                more[k] = to_k;
            }
            if to_m.abs() > more[m].abs() {
                more[m] = to_m;
            }
        }
        if more.iter().all(|v| *v == 0.0) {
            break;
        }
        for k in 0..n {
            if let Some(a) = half[k].as_mut() {
                *a += more[k];
            }
        }
    }
    for k in 0..n {
        if half[k].is_some_and(|a| 2.0 * a.abs() > ARC_TURN_MAX) && !unfit.contains(&k) {
            unfit.push(k);
        }
    }
    let rounds: Vec<Option<Round>> = (0..n).map(|k| round(&half, k)).collect();
    // Where each arc starts and ends: its span's ends, unless a straight
    // run takes over a little before or after.
    let mut starts: Vec<Option<Pt>> = reaches.iter().map(|r| r.as_ref().map(|r| r.p0)).collect();
    let mut ends: Vec<Option<Pt>> = reaches.iter().map(|r| r.as_ref().map(|r| r.p1)).collect();
    for &(k, m) in &joints {
        let (Some((ak, am, kink)), Some(rk), Some(rm), Some(ck), Some(cm)) = (
            kink(&half, k, m),
            &reaches[k],
            &reaches[m],
            &rounds[k],
            &rounds[m],
        ) else {
            continue;
        };
        let dent =
            ak.signum() == am.signum() && kink.signum() != ak.signum() && kink.abs() > 1.0e-9;
        if !dent {
            continue;
        }
        if let Some((leave, land)) = tangent(ck, cm) {
            // The bridge of a dent stays near it.
            if dist(leave, rk.p1) < 0.5 * rk.length && dist(land, rm.p0) < 0.5 * rm.length {
                ends[k] = Some(leave);
                starts[m] = Some(land);
            }
        }
    }
    // The arcs that ease bumps: inside both circles, touching each.
    let mut eases: Vec<Option<Piece>> = vec![None; n];
    for (&(k, m), _) in joints.iter().zip(&eased).filter(|(_, eased)| **eased) {
        let (Some(rk), Some(rm), Some(ck), Some(cm)) =
            (&reaches[k], &reaches[m], &rounds[k], &rounds[m])
        else {
            continue;
        };
        let rho = EASE_SHARE * ck.r.min(cm.r);
        let inner = |c: &Round| Inset::Circle {
            o: c.o,
            r: c.r - rho,
        };
        let (found, count) = crossings(&inner(ck), &inner(cm));
        let Some(centre) = found[..count]
            .iter()
            .copied()
            .min_by(|a, b| dist(*a, rk.p1).total_cmp(&dist(*b, rk.p1)))
        else {
            continue;
        };
        let (Some(to_k), Some(to_m)) = (unit(sub(centre, ck.o)), unit(sub(centre, cm.o))) else {
            continue;
        };
        let leave = add(ck.o, mul(to_k, ck.r));
        let land = add(cm.o, mul(to_m, cm.r));
        let turn = angle(sub(leave, centre), sub(land, centre)) * ck.side;
        if turn > 0.0 && dist(leave, rk.p1) < 0.5 * rk.length && dist(land, rm.p0) < 0.5 * rm.length
        {
            ends[k] = Some(leave);
            starts[m] = Some(land);
            let ease = Piece::Arc {
                a: leave,
                b: land,
                o: centre,
                r: rho,
                turn: turn * ck.side,
            };
            eases[k] = Some(ease.settled());
        }
    }
    // The straight runs that span the spans with no arc.
    let mut bridged = vec![false; n];
    for k in 0..n {
        if let Some((leave, land)) = bridge(&half, k) {
            bridged[k] = true;
            if let Some(b) = before(k) {
                ends[b] = Some(leave);
            }
            if let Some(a) = after(k) {
                starts[a] = Some(land);
            }
        }
    }
    let mut laid = Laid {
        pieces: Vec::with_capacity(2 * n + 1),
        owned: Vec::with_capacity(n),
        unfit,
        spent: Vec::new(),
    };
    let first = reaches.iter().flatten().next().map(|r| r.p0);
    let last = reaches.iter().rev().flatten().next().map(|r| r.p1);
    let mut cursor: Option<Pt> = if looped { None } else { first };
    let mut origin: Option<Pt> = cursor;
    for k in 0..n {
        let from = laid.pieces.len();
        if let (Some(reach), false) = (&reaches[k], bridged[k]) {
            let arc = rounds[k].and_then(|round| {
                let (a, b) = (starts[k]?, ends[k]?);
                let turn = angle(sub(a, round.o), sub(b, round.o)) * round.side;
                if turn <= 0.0 {
                    laid.spent.push(k);
                    return None;
                }
                let arc = Piece::Arc {
                    a,
                    b,
                    o: round.o,
                    r: round.r,
                    turn: turn * round.side,
                };
                Some(arc.settled())
            });
            // A span with no arc is a straight run to its end point.
            let (to, then) = match arc {
                Some(arc) => (arc.start(), arc.end()),
                None => (reach.p1, reach.p1),
            };
            let at = cursor.unwrap_or(if arc.is_some() { to } else { reach.p0 });
            origin.get_or_insert(at);
            if dist(at, to) > 0.0 {
                lay_line(&mut laid.pieces, at, to);
            }
            if let Some(arc) = arc {
                laid.pieces.push(arc);
            }
            cursor = Some(then);
            if let (Some(_), Some(ease)) = (arc, eases[k]) {
                laid.pieces.push(ease);
                cursor = Some(ease.end());
            }
        }
        laid.owned.push((from, laid.pieces.len()));
    }
    // An open run ends on the curve's end point; a loop where it began.
    let close = if looped { origin } else { last };
    if let (Some(at), Some(to), Some(tail)) = (cursor, close, laid.owned.last_mut()) {
        if dist(at, to) > 0.0 {
            lay_line(&mut laid.pieces, at, to);
            tail.1 = laid.pieces.len();
        }
    }
    laid
}

/// Lay arcs along a smooth run: plan its spans, `assemble` them, and where
/// the curve strays from the laid pieces by more than `tol` — fitting an
/// arc to its neighbours cost more than the plan left room for — plan those
/// segments finer and lay the run again (`REFINE_PASSES` times at most; a
/// run that still strays then is taken as laid).
fn lay_run(
    run: &[Seg],
    pins: [Option<Pt>; 2],
    looped: bool,
    tol: f64,
    flat: f64,
    out: &mut Vec<Piece>,
) {
    let mut stages = plan_run(run, PLAN_SHARE * tol, flat);
    for pass in 0..=REFINE_PASSES {
        let mut spans: Vec<Span> = Vec::with_capacity(2 * stages.len());
        // Per span: its stage, and which of the stage's spans it is.
        let mut home: Vec<(usize, usize)> = Vec::with_capacity(2 * stages.len());
        for (s, stage) in stages.iter().enumerate() {
            let before = spans.len();
            stage.spans(&mut spans);
            home.extend((before..spans.len()).map(|k| (s, k - before)));
        }
        let n = spans.len();
        let reaches: Vec<Option<Reach>> = spans
            .iter()
            .map(|s| Reach::read(run, *s, SPAN_SAMPLES, flat))
            .collect();
        // By how much an arc's half turn may grow before the curve strays
        // from it by more than `tol`.
        let afford: Vec<f64> = reaches
            .iter()
            .map(|r| {
                r.as_ref().map_or(0.0, |r| {
                    let room = (tol - r.natural()) / (SWEEP_MOVES.0 * r.length);
                    room.min(tol / (SWEEP_MOVES.1 * r.length)).max(0.0)
                })
            })
            .collect();
        // An arc the straight runs beside it used up goes without one.
        let mut straight = vec![false; n];
        let mut laid = assemble(&reaches, pins, looped, &straight, &afford);
        for _ in 0..2 {
            if laid.spent.is_empty() {
                break;
            }
            for &k in &laid.spent {
                straight[k] = true;
            }
            laid = assemble(&reaches, pins, looped, &straight, &afford);
        }
        let mut strayed: Vec<Vec<usize>> = vec![Vec::new(); stages.len()];
        if pass < REFINE_PASSES {
            for k in 0..n {
                let Some(reach) = &reaches[k] else { continue };
                // The pieces of the span and of its neighbours — and of the
                // span beyond a neighbour that has none (the straight run
                // that spans it is laid with the arc beyond) — round the
                // loop's seam too.
                let bare = |at: isize| {
                    let (from, to) = laid.owned[at.rem_euclid(n as isize) as usize];
                    from == to
                };
                let lo = k as isize - if bare(k as isize - 1) { 2 } else { 1 };
                let hi = k as isize + if bare(k as isize + 1) { 2 } else { 1 };
                let (near, seam) = if !looped {
                    let first = laid.owned[lo.max(0) as usize].0;
                    let last = laid.owned[(hi as usize).min(n - 1)].1;
                    ((first, last), (0, 0))
                } else if n <= 5 {
                    ((0, laid.pieces.len()), (0, 0))
                } else {
                    let first = laid.owned[lo.rem_euclid(n as isize) as usize].0;
                    let last = laid.owned[hi.rem_euclid(n as isize) as usize].1;
                    if lo >= 0 && hi < n as isize {
                        ((first, last), (0, 0))
                    } else {
                        ((first, laid.pieces.len()), (0, last))
                    }
                };
                let stray = reach
                    .samples
                    .iter()
                    .map(|p| {
                        laid.pieces[near.0..near.1]
                            .iter()
                            .chain(&laid.pieces[seam.0..seam.1])
                            .map(|piece| piece.distance(*p))
                            .fold(f64::INFINITY, f64::min)
                    })
                    .fold(0.0, f64::max);
                if stray > tol || laid.unfit.contains(&k) {
                    strayed[home[k].0].push(home[k].1);
                }
            }
        }
        if strayed.iter().all(Vec::is_empty) {
            out.extend(laid.pieces);
            return;
        }
        let mut finer: Vec<Stage> = Vec::with_capacity(stages.len() + 4);
        for (stage, strayed) in stages.into_iter().zip(&strayed) {
            if strayed.is_empty() {
                finer.push(stage);
            } else {
                stage.finer(run, flat, strayed, pass < EVEN_PASSES, &mut finer);
            }
        }
        stages = finer;
    }
}

/// The closed chain of segments an outline is built from: an open spline
/// closed with a chord, points dropped, and travelled counter-clockwise.
fn closed_chain(segments: &[Seg], is_cyclic: bool, floor: f64) -> Vec<Seg> {
    let mut segs: Vec<Seg> = segments.to_vec();
    if !is_cyclic {
        if let (Some(last), Some(first)) = (segs.last(), segs.first()) {
            let (a, b) = (last[3], first[0]);
            if dist(a, b) > floor {
                let step = mul(sub(b, a), 1.0 / 3.0);
                segs.push([a, add(a, step), add(a, mul(step, 2.0)), b]);
            }
        }
    }
    segs.retain(|s| dist(s[0], s[1]) + dist(s[1], s[2]) + dist(s[2], s[3]) > floor);
    // Twice the signed area, from the curve sampled 8 times a segment.
    let mut area = 0.0;
    let mut prev: Option<Pt> = None;
    let mut first: Option<Pt> = None;
    for seg in &segs {
        for k in 0..8 {
            let p = cubic_eval(seg, f64::from(k) / 8.0);
            if let Some(q) = prev {
                area += cross(q, p);
            }
            first.get_or_insert(p);
            prev = Some(p);
        }
    }
    if let (Some(q), Some(p)) = (prev, first) {
        area += cross(q, p);
    }
    if area < 0.0 {
        segs.reverse();
        for s in &mut segs {
            s.reverse();
        }
    }
    segs
}

/// The outline's pieces, before any corner is rounded: straight segments as
/// lines, every smooth run of curved ones laid with arcs.
fn fit_chain(segs: &[Seg], tol: f64, flat: f64, floor: f64) -> Vec<Piece> {
    let n = segs.len();
    let straight: Vec<bool> = segs.iter().map(|s| is_line(s, floor)).collect();
    // Whether the path runs on smoothly into segment `k`: no gap, no
    // tangent break.
    let smooth: Vec<bool> = (0..n)
        .map(|k| {
            let before = (k + n - 1) % n;
            if dist(segs[before][3], segs[k][0]) > floor {
                return false;
            }
            match (seg_tangent(&segs[before], 1.0), seg_tangent(&segs[k], 0.0)) {
                (Some(a), Some(b)) => angle(a, b).abs() < SMOOTH_KINK,
                _ => false,
            }
        })
        .collect();
    // Whether a new run starts at segment `k`.
    let breaks: Vec<bool> = (0..n)
        .map(|k| straight[k] || straight[(k + n - 1) % n] || !smooth[k])
        .collect();
    let first = breaks.iter().position(|b| *b);
    let looped = first.is_none();
    let first = first.unwrap_or(0);
    let heading = |k: usize| unit(sub(segs[k][3], segs[k][0]));
    let mut pieces: Vec<Piece> = Vec::with_capacity(2 * n);
    let mut m = 0;
    while m < n {
        let k = (first + m) % n;
        if straight[k] {
            pieces.push(Piece::Line {
                a: segs[k][0],
                b: segs[k][3],
            });
            m += 1;
            continue;
        }
        let mut count = 1;
        while m + count < n && !breaks[(first + m + count) % n] {
            count += 1;
        }
        let run: Vec<Seg> = (0..count).map(|c| segs[(k + c) % n]).collect();
        // A straight neighbour the run flows out of or into pins its end
        // tangent there; a corner leaves it free.
        let (before, after) = ((k + n - 1) % n, (k + count) % n);
        let pins = [
            (!looped && straight[before] && smooth[k])
                .then(|| heading(before))
                .flatten(),
            (!looped && straight[after] && smooth[after])
                .then(|| heading(after))
                .flatten(),
        ];
        lay_run(&run, pins, looped, FIT_MARGIN * tol, flat, &mut pieces);
        m += count;
    }
    pieces.retain(|p| p.length() > floor);
    merge(&mut pieces);
    pieces
}

/// Join neighbours that are one piece: two lines in a line, two arcs of the
/// same circle.
fn merge(pieces: &mut Vec<Piece>) {
    fn joined(a: &Piece, b: &Piece) -> Option<Piece> {
        match (*a, *b) {
            (Piece::Line { a: a0, b: a1 }, Piece::Line { a: b0, b: b1 }) => {
                let (ua, ub) = (unit(sub(a1, a0))?, unit(sub(b1, b0))?);
                let reach = dist(a0, a1) + dist(b0, b1);
                (dist(a1, b0) <= 1.0e-9 * reach
                    && cross(ua, ub).abs() <= 1.0e-7
                    && dot(ua, ub) > 0.0)
                    .then_some(Piece::Line { a: a0, b: b1 })
            }
            (
                Piece::Arc {
                    a: a0,
                    b: a1,
                    o: oa,
                    r: ra,
                    turn: ta,
                },
                Piece::Arc {
                    a: b0,
                    b: b1,
                    o: ob,
                    r: rb,
                    turn: tb,
                },
            ) => {
                let same = ta.signum() == tb.signum()
                    && dist(oa, ob) <= 1.0e-7 * ra
                    && (ra - rb).abs() <= 1.0e-7 * ra
                    && dist(a1, b0) <= 1.0e-7 * ra
                    && (ta + tb).abs() <= ARC_TURN_MAX;
                same.then_some(Piece::Arc {
                    a: a0,
                    b: b1,
                    o: mul(add(oa, ob), 0.5),
                    r: 0.5 * (ra + rb),
                    turn: ta + tb,
                })
            }
            _ => None,
        }
    }
    let mut out: Vec<Piece> = Vec::with_capacity(pieces.len());
    for piece in pieces.iter() {
        match out.last().and_then(|last| joined(last, piece)) {
            Some(one) => *out.last_mut().unwrap() = one,
            None => out.push(*piece),
        }
    }
    while out.len() > 2 {
        match joined(&out[out.len() - 1], &out[0]) {
            Some(one) => {
                out[0] = one;
                out.pop();
            }
            None => break,
        }
    }
    *pieces = out;
}

/// A piece moved `rho` to its left: where the centre of a circle of that
/// radius touching it from the inside may sit.
#[derive(Clone, Copy)]
enum Inset {
    Line { p: Pt, u: Pt },
    Circle { o: Pt, r: f64 },
}

fn inset(piece: &Piece, rho: f64) -> Option<Inset> {
    match *piece {
        Piece::Line { a, b } => {
            let u = unit(sub(b, a))?;
            Some(Inset::Line {
                p: add(a, mul(left(u), rho)),
                u,
            })
        }
        Piece::Arc { o, r, turn, .. } => {
            let r = r - rho * turn.signum();
            (r > 1.0e-9 * rho).then_some(Inset::Circle { o, r })
        }
    }
}

/// Where two insets cross: none, one or two points.
fn crossings(a: &Inset, b: &Inset) -> ([Pt; 2], usize) {
    let none = ([[0.0; 2]; 2], 0);
    let line_circle = |p: Pt, u: Pt, o: Pt, r: f64| {
        let along = dot(sub(o, p), u);
        let foot = add(p, mul(u, along));
        let h2 = r * r - dot(sub(o, foot), sub(o, foot));
        if h2 < 0.0 {
            return none;
        }
        let h = h2.sqrt();
        ([add(foot, mul(u, h)), sub(foot, mul(u, h))], 2)
    };
    match (*a, *b) {
        (Inset::Line { p, u }, Inset::Line { p: q, u: w }) => {
            let den = cross(u, w);
            if den.abs() < 1.0e-12 {
                return none;
            }
            let t = cross(sub(q, p), w) / den;
            ([add(p, mul(u, t)), [0.0; 2]], 1)
        }
        (Inset::Line { p, u }, Inset::Circle { o, r })
        | (Inset::Circle { o, r }, Inset::Line { p, u }) => line_circle(p, u, o, r),
        (Inset::Circle { o: oa, r: ra }, Inset::Circle { o: ob, r: rb }) => {
            let between = sub(ob, oa);
            let d = len(between);
            if d <= 1.0e-12 * (ra + rb) {
                return none;
            }
            let along = (d * d + ra * ra - rb * rb) / (2.0 * d);
            let h2 = ra * ra - along * along;
            if h2 < 0.0 {
                return none;
            }
            let u = mul(between, 1.0 / d);
            let foot = add(oa, mul(u, along));
            let side = mul(left(u), h2.sqrt());
            ([add(foot, side), sub(foot, side)], 2)
        }
    }
}

/// Where a circle centred on `c` touches `piece`, and how far along the
/// piece that is from its start — `None` when it touches the piece's circle
/// or line beyond the piece's ends.
fn touch(piece: &Piece, c: Pt, slack: f64) -> Option<(Pt, f64)> {
    match *piece {
        Piece::Line { a, b } => {
            let l = dist(a, b);
            let u = unit(sub(b, a))?;
            let along = dot(sub(c, a), u);
            (along >= -slack && along <= l + slack).then(|| {
                let along = along.clamp(0.0, l);
                (add(a, mul(u, along)), along)
            })
        }
        Piece::Arc { a, o, r, turn, .. } => {
            let spoke = unit(sub(c, o))?;
            let along = angle(sub(a, o), spoke) * turn.signum() * r;
            (along >= -slack && along <= r * turn.abs() + slack).then(|| {
                let along = along.clamp(0.0, r * turn.abs());
                (add(o, mul(spoke, r)), along)
            })
        }
    }
}

/// A corner's fillet: the arc, the pieces it ends on (counted away from the
/// corner, 0 = the piece that meets it) and where.
#[derive(Clone, Copy)]
struct Fillet {
    arc: Piece,
    back: usize,
    from: Pt,
    ahead: usize,
    to: Pt,
}

/// A rounding: how the convex corners and tight bends of a chain are
/// rounded ([`round_sites`]).
#[derive(Clone, Copy)]
struct Rounding {
    /// The radius of its fillets.
    radius: f64,
    /// The furthest a fillet may move the corner or tip it rounds
    /// (`f64::INFINITY`: as far as the radius takes it).
    reach: f64,
    /// Set for a profile turned round the axis x = 0: the distance a point
    /// may stand from the axis and still be on it. What lies on or beyond
    /// the axis is the profile's closure, not surface: a corner there is
    /// left as it is, and no fillet ends there — the room a corner next to
    /// the axis has ends at the axis, as its mirror image's begins there.
    axis: Option<f64>,
}

/// The fillet of radius `rho` in the corner where `before` (walked back from
/// the corner) meets `after` (walked on from it), using no more than
/// `room.0` of the way back and `room.1` of the way on. It ends on pieces
/// flagged open only — on the profile's own side of the `rounding`'s axis —
/// and what it takes the place of — `own`, and the pieces between its two
/// ends — lies outside its circle (a circle that reaches past a piece to
/// touch the next one would add to the outline) and no further outside it
/// than `rounding.reach`.
fn fillet(
    own: &[Piece],
    before: &[(Piece, bool)],
    after: &[(Piece, bool)],
    rho: f64,
    room: (f64, f64),
    slack: f64,
    rounding: &Rounding,
) -> Option<Fillet> {
    let mut best: Option<(f64, Fillet)> = None;
    let mut gone_back = 0.0;
    for (i, (pa, open_a)) in before.iter().enumerate() {
        if gone_back > room.0 {
            break;
        }
        let mut gone_on = 0.0;
        for (j, (pb, open_b)) in after.iter().enumerate() {
            if gone_on > room.1 {
                break;
            }
            let insets = if *open_a && *open_b {
                inset(pa, rho).zip(inset(pb, rho))
            } else {
                None
            };
            if let Some((ia, ib)) = insets {
                let (found, count) = crossings(&ia, &ib);
                for c in &found[..count] {
                    let (Some((from, along_a)), Some((to, along_b))) =
                        (touch(pa, *c, slack), touch(pb, *c, slack))
                    else {
                        continue;
                    };
                    let used = (gone_back + pa.length() - along_a, gone_on + along_b);
                    if used.0 > room.0 + slack || used.1 > room.1 + slack {
                        continue;
                    }
                    if rounding
                        .axis
                        .is_some_and(|near| from[0] < -near || to[0] < -near)
                    {
                        continue;
                    }
                    let turn = angle(sub(from, *c), sub(to, *c));
                    if turn <= 0.0 || turn >= std::f64::consts::PI - 1.0e-6 {
                        continue;
                    }
                    let clear =
                        |piece: &Piece| piece.distance(*c) >= (1.0 - CLEAR_SLACK) * rho - slack;
                    if !(own.iter().all(clear)
                        && before[..i].iter().all(|(piece, _)| clear(piece))
                        && after[..j].iter().all(|(piece, _)| clear(piece)))
                    {
                        continue;
                    }
                    // How far the fillet moves the outline: the furthest
                    // point of what it replaces, off its circle.
                    if rounding.reach.is_finite() {
                        let ends = [pa.starting_at(from), pb.ending_at(to)];
                        let moved = own
                            .iter()
                            .chain(before[..i].iter().map(|(piece, _)| piece))
                            .chain(after[..j].iter().map(|(piece, _)| piece))
                            .chain(&ends)
                            .map(|piece| piece.farthest(*c))
                            .fold(rho, f64::max)
                            - rho;
                        if moved > (1.0 + 1.0e-9) * rounding.reach + slack {
                            continue;
                        }
                    }
                    if best
                        .as_ref()
                        .is_none_or(|(least, _)| used.0 + used.1 < *least)
                    {
                        let arc = Piece::Arc {
                            a: from,
                            b: to,
                            o: *c,
                            r: rho,
                            turn,
                        };
                        best = Some((
                            used.0 + used.1,
                            Fillet {
                                arc,
                                back: i,
                                from,
                                ahead: j,
                                to,
                            },
                        ));
                    }
                }
            }
            gone_on += pb.length();
        }
        gone_back += pa.length();
    }
    best.map(|(_, f)| f)
}

/// Round what bends outward tighter than the rounding's radius: every such
/// stretch of curve, then every convex corner.
fn round_convex(pieces: &[Piece], rounding: Rounding, floor: f64) -> Vec<Piece> {
    let eased = round_sites(pieces, rounding, floor, true);
    round_sites(&eased, rounding, floor, false)
}

/// The tips of `pieces`: the stretches that bend outward tighter than
/// `radius`. A tip is a run of tight convex arcs — through smooth joins,
/// convex corners and the short bridges the fit lays between two arcs
/// ([`TIP_GAP`]); a reflex corner ends it.
struct Tips {
    /// The tightest arc of each tip.
    tightest: Vec<usize>,
    /// Which tip a piece is part of (`usize::MAX`: none).
    of: Vec<usize>,
    /// A piece that is part of a tip without being tight: a bridge.
    bridge: Vec<bool>,
}

fn tips(pieces: &[Piece], kink: &[f64], radius: f64) -> Tips {
    let n = pieces.len();
    let tight: Vec<Option<f64>> = pieces
        .iter()
        .map(|piece| match *piece {
            Piece::Arc { r, turn, .. } if turn > 0.0 && r < (1.0 - TIGHT_SLACK) * radius => Some(r),
            _ => None,
        })
        .collect();
    let mut out = Tips {
        tightest: Vec::new(),
        of: vec![usize::MAX; n],
        bridge: vec![false; n],
    };
    // The runs of tight arcs, as (first piece, how many).
    let runs_on =
        |k: usize| tight[k].is_some() && tight[(k + 1) % n].is_some() && kink[k] > -CORNER_MIN;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for first in 0..n {
        if tight[first].is_some() && !runs_on((first + n - 1) % n) {
            let mut count = 1;
            while count < n && runs_on((first + count - 1) % n) {
                count += 1;
            }
            runs.push((first, count));
        }
    }
    // Two runs a short bridge apart are one tip. `Some`: the pieces between.
    let bridged = |a: (usize, usize), b: (usize, usize)| -> Option<usize> {
        let (last, from) = ((a.0 + a.1 + n - 1) % n, (a.0 + a.1) % n);
        let between = (b.0 + n - from) % n;
        if between == 0 || a.1 + between + b.1 > n {
            return None;
        }
        let length: f64 = (0..between).map(|i| pieces[(from + i) % n].length()).sum();
        let smooth = (0..=between).all(|i| kink[(last + i) % n] > -CORNER_MIN);
        let longer = pieces[last].length().max(pieces[b.0].length());
        (smooth && length <= TIP_GAP * longer).then_some(between)
    };
    let mut joined: Vec<(usize, usize)> = Vec::new();
    for run in runs {
        match joined.last_mut() {
            Some(prev) => match bridged(*prev, run) {
                Some(between) => prev.1 += between + run.1,
                None => joined.push(run),
            },
            None => joined.push(run),
        }
    }
    while joined.len() > 1 {
        let (last, first) = (joined[joined.len() - 1], joined[0]);
        match bridged(last, first) {
            Some(between) => {
                joined[0] = (last.0, last.1 + between + first.1);
                joined.pop();
            }
            None => break,
        }
    }
    for (first, count) in joined {
        // Tight all the way round: nothing for a fillet to end on.
        if count >= n {
            continue;
        }
        let id = out.tightest.len();
        let mut tightest = (first, f64::INFINITY);
        for k in (0..count).map(|i| (first + i) % n) {
            out.of[k] = id;
            match tight[k] {
                Some(r) if r < tightest.1 => tightest = (k, r),
                Some(_) => {}
                None => out.bridge[k] = true,
            }
        }
        out.tightest.push(tightest.0);
    }
    out
}

/// One pass of [`round_convex`]: a fillet of the rounding's radius, tangent to the pieces
/// on both sides, in place of every convex corner — or, with `tight`, of the
/// tightest arc of every tip ([`Tips`]). A tip is a corner spread out: the
/// fillet cannot end on an arc tighter than itself, nor on a bridge of its
/// tip, so it takes the rest of the tip with it.
///
/// A fillet may use up to half the run to the next corner or tip on either
/// side (the rounded polygon's rule: neighbours share an edge evenly), and
/// move the corner or tip it rounds by the rounding's reach at most; where
/// the full radius does not fit or would move it further, the largest that
/// does. A tip whose tightest arc ends in a reflex corner has nothing for a
/// fillet to end on and is left as it is; so is whatever lies on or beyond
/// a profile's axis ([`Rounding::axis`]).
fn round_sites(pieces: &[Piece], rounding: Rounding, floor: f64, tight: bool) -> Vec<Piece> {
    let (radius, axis) = (rounding.radius, rounding.axis);
    let n = pieces.len();
    if n < 2 {
        return pieces.to_vec();
    }
    // The tangent break after each piece.
    let kink: Vec<f64> = (0..n)
        .map(|k| angle(pieces[k].tangent(true), pieces[(k + 1) % n].tangent(false)))
        .collect();
    let is_corner = |k: usize| kink[k].abs() >= CORNER_MIN;
    // What each fillet takes the place of: the piece `first` when `whole`,
    // else the corner before it.
    let (sites, tip): (Vec<(usize, bool)>, Option<Tips>) = if tight {
        let tip = tips(pieces, &kink, radius);
        (tip.tightest.iter().map(|&k| (k, true)).collect(), Some(tip))
    } else {
        let corners = (0..n).filter(|&k| {
            kink[k] >= CORNER_MIN && !axis.is_some_and(|near| pieces[k].end()[0] <= near)
        });
        (corners.map(|k| ((k + 1) % n, false)).collect(), None)
    };
    let mut is_tip = vec![false; n];
    for &(first, whole) in &sites {
        is_tip[first] |= whole;
    }
    let mut ends: Vec<Option<Pt>> = vec![None; n];
    let mut starts: Vec<Option<Pt>> = vec![None; n];
    let mut dead = vec![false; n];
    let mut fillets: Vec<Option<Piece>> = vec![None; n];
    for (first, whole) in sites {
        // The piece before the site, the piece the fillet follows, and the
        // piece after the site.
        let back = (first + n - 1) % n;
        let (last, on) = if whole {
            (first, (first + 1) % n)
        } else {
            (back, first)
        };
        let mut least = 0.0;
        if whole {
            if kink[back] <= -CORNER_MIN || kink[last] <= -CORNER_MIN {
                continue;
            }
            if let Piece::Arc { r, .. } = pieces[first] {
                least = r;
            }
        }
        // Inside the site's own tip: a corner does not end the run, and a
        // bridge is no piece to end a fillet on.
        let mine = |k: usize| tip.as_ref().is_some_and(|t| t.of[k] == t.of[first]);
        let open = |k: usize| !(mine(k) && tip.as_ref().is_some_and(|t| t.bridge[k]));
        // The pieces back to the previous corner or tip and on to the next
        // one, as far as `FILLET_REACH` of them could take the fillet.
        let others = if whole { n - 1 } else { n };
        let mut before: Vec<(Piece, bool)> = Vec::new();
        let (mut run_back, mut reach) = (0.0, 0);
        for step in 0..others {
            let idx = (back + n - step) % n;
            if reach < FILLET_REACH {
                before.push((pieces[idx], open(idx)));
                reach += usize::from(open(idx) && inset(&pieces[idx], radius).is_some());
            }
            run_back += pieces[idx].length();
            let prev = (idx + n - 1) % n;
            if is_tip[prev] || (is_corner(prev) && !(mine(prev) && mine(idx))) {
                break;
            }
        }
        let mut after: Vec<(Piece, bool)> = Vec::new();
        let (mut run_on, mut reach) = (0.0, 0);
        for step in 0..others {
            let idx = (on + step) % n;
            if reach < FILLET_REACH {
                after.push((pieces[idx], open(idx)));
                reach += usize::from(open(idx) && inset(&pieces[idx], radius).is_some());
            }
            run_on += pieces[idx].length();
            let next = (idx + 1) % n;
            if is_tip[next] || (is_corner(idx) && !(mine(idx) && mine(next))) {
                break;
            }
        }
        let room = (0.5 * run_back, 0.5 * run_on);
        let own: &[Piece] = if whole { &pieces[first..=first] } else { &[] };
        let mut found = fillet(own, &before, &after, radius, room, floor, &rounding);
        if found.is_none() {
            // The largest radius that fits and moves the point no further
            // than it may: any smaller one does too, down to the tip's own.
            let (mut lo, mut hi) = (least, radius);
            for _ in 0..48 {
                let mid = 0.5 * (lo + hi);
                match fillet(own, &before, &after, mid, room, floor, &rounding) {
                    Some(f) => {
                        found = Some(f);
                        lo = mid;
                    }
                    None => hi = mid,
                }
            }
        }
        let Some(f) = found else { continue };
        if f.arc.length() <= floor {
            continue;
        }
        if whole {
            dead[first] = true;
        }
        for step in 0..f.back {
            dead[(back + n - step) % n] = true;
        }
        ends[(back + n - f.back) % n] = Some(f.from);
        for step in 0..f.ahead {
            dead[(on + step) % n] = true;
        }
        starts[(on + f.ahead) % n] = Some(f.to);
        fillets[last] = Some(f.arc);
    }
    let mut out: Vec<Piece> = Vec::with_capacity(n + 4);
    for k in 0..n {
        if !dead[k] {
            let mut piece = pieces[k];
            if let Some(at) = starts[k] {
                piece = piece.starting_at(at);
            }
            if let Some(at) = ends[k] {
                piece = piece.ending_at(at);
            }
            if piece.length() > floor {
                out.push(piece);
            }
        }
        if let Some(arc) = fillets[k] {
            out.push(arc);
        }
    }
    out
}

/// How many vertices the kernel walks for `pieces`: one per arc, and one for
/// every corner two lines meet in.
fn vertex_count(pieces: &[Piece]) -> usize {
    let n = pieces.len();
    (0..n)
        .filter(|&k| match pieces[k] {
            Piece::Arc { .. } => true,
            Piece::Line { .. } => n > 1 && matches!(pieces[(k + 1) % n], Piece::Line { .. }),
        })
        .count()
}

/// The kernel needs three vertices: halve the widest arc until there are.
fn at_least_three(pieces: &mut Vec<Piece>) -> bool {
    while vertex_count(pieces) < 3 {
        let widest = pieces
            .iter()
            .enumerate()
            .filter_map(|(k, p)| match p {
                Piece::Arc { turn, .. } => Some((k, turn.abs())),
                Piece::Line { .. } => None,
            })
            .max_by(|a, b| a.1.total_cmp(&b.1));
        let Some((k, width)) = widest else {
            return false;
        };
        if width < 4.0 * FLAT_TURN {
            return false;
        }
        let Piece::Arc { a, b, o, r, turn } = pieces[k] else {
            return false;
        };
        let (sin, cos) = (0.5 * turn).sin_cos();
        let spoke = sub(a, o);
        let mid = add(
            o,
            [
                spoke[0] * cos - spoke[1] * sin,
                spoke[0] * sin + spoke[1] * cos,
            ],
        );
        pieces[k] = Piece::Arc {
            a,
            b: mid,
            o,
            r,
            turn: 0.5 * turn,
        };
        pieces.insert(
            k + 1,
            Piece::Arc {
                a: mid,
                b,
                o,
                r,
                turn: 0.5 * turn,
            },
        );
    }
    true
}

/// The `(1 + 3N) x 4` rows of `pieces`, centred on `cen`: an arc is a round
/// vertex whose tangent points are its ends; a corner between two lines a
/// sharp one. Every other join is the face the kernel draws from one
/// vertex's `Tnext` to the next one's `Tprev` — a line piece, or no length
/// at all.
fn pack(pieces: &[Piece], cen: Pt) -> Vec<[f32; 4]> {
    let n = pieces.len();
    let mut rows: Vec<[f32; 4]> = Vec::with_capacity(1 + 3 * n);
    rows.push([0.0; 4]);
    for (k, piece) in pieces.iter().enumerate() {
        match *piece {
            Piece::Arc { a, b, o, r, turn } => {
                let (a, b, o) = (sub(a, cen), sub(b, cen), sub(o, cen));
                let (sin, cos) = (0.5 * turn).sin_cos();
                let spoke = mul(sub(a, o), 1.0 / r);
                let mid = [
                    spoke[0] * cos - spoke[1] * sin,
                    spoke[0] * sin + spoke[1] * cos,
                ];
                rows.push([a[0] as f32, a[1] as f32, b[0] as f32, b[1] as f32]);
                rows.push([o[0] as f32, o[1] as f32, r as f32, turn.signum() as f32]);
                rows.push([mid[0] as f32, mid[1] as f32, cos as f32, 1.0]);
            }
            Piece::Line { b, .. } => {
                if matches!(pieces[(k + 1) % n], Piece::Line { .. }) {
                    let v = sub(b, cen);
                    rows.push([v[0] as f32, v[1] as f32, v[0] as f32, v[1] as f32]);
                    rows.push([v[0] as f32, v[1] as f32, 0.0, 0.0]);
                    rows.push([1.0, 0.0, 1.0, 0.0]);
                }
            }
        }
    }
    rows[0][0] = ((rows.len() - 1) / 3) as f32;
    rows
}

/// The box of `segments`: the curves sampled, not their control points.
fn sampled_box<'a>(segments: impl IntoIterator<Item = &'a Seg>) -> Option<(Pt, Pt)> {
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for seg in segments {
        for k in 0..=16 {
            let p = cubic_eval(seg, f64::from(k) / 16.0);
            for axis in 0..2 {
                lo[axis] = lo[axis].min(p[axis]);
                hi[axis] = hi[axis].max(p[axis]);
            }
        }
    }
    let diag = dist(lo, hi);
    (diag.is_finite() && diag > 0.0).then_some((lo, hi))
}

/// The rows of the closed chain `segs` (travelled counter-clockwise),
/// centred on `cen`: fitted to `tol` (`None` = [`FIT_SHARE`] of `diag`, the
/// size of what the chain outlines), rounded by `rounding` (a radius of 0:
/// not at all), within `max_points` vertices.
fn rows_of(
    segs: &[Seg],
    cen: Pt,
    diag: f64,
    max_points: usize,
    tol: Option<f64>,
    rounding: Rounding,
) -> Option<Vec<[f32; 4]>> {
    if segs.is_empty() {
        return None;
    }
    let floor = 1.0e-12 * diag;
    let flat = FLAT_SHARE * diag;
    let mut tol = tol.unwrap_or(FIT_SHARE * diag).max(flat);
    let mut pieces: Vec<Piece> = Vec::new();
    for _ in 0..BUDGET_TRIES {
        pieces = fit_chain(segs, tol, flat, floor);
        if rounding.radius > 0.0 {
            pieces = round_convex(&pieces, rounding, floor);
            pieces = pieces.into_iter().map(Piece::settled).collect();
            merge(&mut pieces);
        }
        if vertex_count(&pieces) <= max_points {
            break;
        }
        tol *= 2.0;
    }
    if !at_least_three(&mut pieces) {
        return None;
    }
    let rows = pack(&pieces, cen);
    rows.iter().flatten().all(|v| v.is_finite()).then_some(rows)
}

/// Pack a CURVE (8) outline: the closed loop of 2D cubic Bézier `segments`
/// as arcs and straight runs (module docs), in the `(1 + 3N) x 4` rows
/// `sd_curve_faces_2d` reads. `None` for an outline with no area to speak of.
///
/// * `is_cyclic` false closes an open spline with a straight chord.
/// * `center` is subtracted from every position (the prim `bbox_center`);
///   `None` centres on the outline's box.
/// * `max_points` is the vertex budget. A fit that needs more is redone
///   coarser; an outline with more corners than the budget still packs them
///   all, as `faces_from_bezier_oriented` packs a vertex per segment.
/// * `tol` is how far the outline may stand off the curve (`None` =
///   [`FIT_SHARE`] of the outline's diagonal).
/// * `min_convex_radius` (the prim's cap rounding, 0 = off) is the tightest
///   the outline may bend outward: every convex corner, and every convex
///   stretch of curve tighter than it, gets a fillet of that radius
///   ([`round_convex`]) — or, at a point sharper than a right angle, the
///   largest fillet that moves the point no further than a right angle
///   would be moved ([`MOVE_SHARE`]). Reflex corners and wider curves are
///   left as fitted.
#[must_use]
pub fn outline_buffer(
    segments: &[Seg],
    is_cyclic: bool,
    center: Option<Pt>,
    max_points: usize,
    tol: Option<f64>,
    min_convex_radius: f64,
) -> Option<Vec<[f32; 4]>> {
    let (lo, hi) = sampled_box(segments)?;
    let diag = dist(lo, hi);
    let cen = center.unwrap_or(mul(add(lo, hi), 0.5));
    let segs = closed_chain(segments, is_cyclic, 1.0e-9 * diag);
    let rounding = Rounding {
        radius: min_convex_radius,
        reach: MOVE_SHARE * min_convex_radius,
        axis: None,
    };
    rows_of(&segs, cen, diag, max_points, tol, rounding)
}

/// A straight cubic from `a` to `b`.
fn line_seg(a: Pt, b: Pt) -> Seg {
    let step = mul(sub(b, a), 1.0 / 3.0);
    [a, add(a, step), add(a, mul(step, 2.0)), b]
}

/// Pack a CURVE_REVOLVE (10) profile: the 2D cubic Bézier `segments` in the
/// revolve plane (x the distance from the axis, y the height) as the rows
/// `sd_curve_faces_2d` reads at (distance from the axis, height) — the
/// outline [`outline_buffer`] builds, of the solid's cross-section on one
/// side of the axis. `None` for a profile with nothing on that side.
///
/// A profile is a closed chain (`is_cyclic` false closes it with the chord
/// from its last point to its first). Where it runs ALONG the axis, or
/// beyond it, it bounds nothing: turning a stretch of the axis sweeps no
/// surface. Those segments are dropped — a chord on the axis, the far
/// closure a sender may have added itself — and each gap they leave is
/// closed square: straight out from the profile's end at its own height to
/// [`AXIS_FAR`] profile sizes beyond the axis, along to the height of the
/// next start, and straight back. From the profile's side of the axis
/// nothing on such a detour is nearer than the profile's own end, so the
/// field is the distance to the surface all the way to the axis, and a
/// profile that meets the axis level leaves it level (the arc there is
/// tangent to the detour, which is what its mirror image would ask).
///
/// * `center_y` is subtracted from every height (the prim `bbox_center`'s);
///   the axis stays at x = 0.
/// * `max_points`, `tol`: as [`outline_buffer`], the tolerance from the
///   profile's own size.
/// * `rounding` (the profile's, 0 = off) is the floor a chain-wide Smooth
///   puts under the profile's corners — a Lathe's own Rounding is not this
///   one: it rounds the edges a partial turn's cut makes, in the kernel
///   (`sd_curve_revolve`), and the profile is rounded where its points are.
///   Like a rounded cylinder's: every convex corner of the profile, and every
///   bend tighter than it, gets a fillet of the WHOLE radius wherever that
///   fits — the cap rounding's bound on how far a point may move
///   ([`MOVE_SHARE`]) is the extrude's, not this one's — and half the run
///   to the next corner where it does not. On the profile's side of the
///   axis only: a corner ON the axis — a cone's tip — stays the point it
///   is. Reflex corners stay sharp.
#[must_use]
pub fn revolve_buffer(
    segments: &[Seg],
    is_cyclic: bool,
    center_y: f64,
    max_points: usize,
    tol: Option<f64>,
    rounding: f64,
) -> Option<Vec<[f32; 4]>> {
    let (lo, hi) = sampled_box(segments)?;
    let chain = closed_chain(segments, is_cyclic, 1.0e-9 * dist(lo, hi));
    let near = AXIS_SHARE * hi[0];
    if near.is_nan() || near <= 0.0 {
        return None;
    }
    // The profile itself: every segment not wholly on or beyond the axis.
    let own: Vec<bool> = chain
        .iter()
        .map(|seg| seg.iter().any(|p| p[0] > near))
        .collect();
    let (lo, hi) = sampled_box(chain.iter().zip(&own).filter_map(|(s, o)| o.then_some(s)))?;
    let diag = dist(lo, hi);
    let far = AXIS_FAR * hi[0].max(hi[1] - lo[1]);
    let n = chain.len();
    let first = (0..n)
        .find(|&k| own[k] && !own[(k + n - 1) % n])
        .unwrap_or(0);
    let mut segs: Vec<Seg> = Vec::with_capacity(n + 3);
    let (mut k, mut detours) = (0, 0);
    while k < n {
        let i = (first + k) % n;
        if own[i] {
            segs.push(chain[i]);
            k += 1;
            continue;
        }
        // A stretch on or beyond the axis: from the profile's end before it
        // to its next start, round the far side.
        let from = chain[(i + n - 1) % n][3];
        while k < n && !own[(first + k) % n] {
            k += 1;
        }
        let to = chain[(first + k) % n][0];
        if (from[1] - to[1]).abs() <= 1.0e-9 * diag {
            if dist(from, to) > 1.0e-9 * diag {
                segs.push(line_seg(from, to));
            }
            continue;
        }
        // Each detour a little further out than the last, so no two share
        // an edge.
        let x = -far * (1.0 + 0.25 * f64::from(detours));
        detours += 1;
        segs.push(line_seg(from, [x, from[1]]));
        segs.push(line_seg([x, from[1]], [x, to[1]]));
        segs.push(line_seg([x, to[1]], to));
    }
    let rounding = Rounding {
        radius: rounding,
        reach: f64::INFINITY,
        axis: Some(near),
    };
    rows_of(&segs, [0.0, center_y], diag, max_points, tol, rounding)
}

/// The box of a revolve's profile on its own side of the axis (the closure
/// round the far side is no part of it), from its `rows`: its vertices'
/// tangent points and its arcs' middles. `None` for rows that hold no
/// profile with a width and a height.
fn revolve_own_box(rows: &[[f64; 4]]) -> Option<(Pt, Pt)> {
    let count = rows.first().map_or(0, |header| header[0] as usize);
    if count == 0 || rows.len() < 1 + 3 * count {
        return None;
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    let mut take = |p: Pt| {
        if p[0] >= 0.0 {
            for axis in 0..2 {
                lo[axis] = lo[axis].min(p[axis]);
                hi[axis] = hi[axis].max(p[axis]);
            }
        }
    };
    for vertex in 0..count {
        let (ends, arc, shape) = (
            rows[1 + 3 * vertex],
            rows[2 + 3 * vertex],
            rows[3 + 3 * vertex],
        );
        take([ends[0], ends[1]]);
        take([ends[2], ends[3]]);
        if shape[3] > 0.5 {
            take([arc[0] + arc[2] * shape[0], arc[1] + arc[2] * shape[1]]);
        }
    }
    (hi[0] > 0.0 && hi[1] > lo[1]).then_some((lo, hi))
}

/// Heights at which [`revolve_holds_axis`] reads a profile on its axis, and
/// how deep in the solid the axis must be at one of them, as a share of the
/// profile's size.
const AXIS_SAMPLES: usize = 64;
const AXIS_INSIDE: f64 = 1.0e-5;

/// Whether the solid a turned profile makes holds a stretch of its own axis:
/// `rows` (a revolve's, widened — [`revolve_rows_f64`]) read ON the axis at
/// heights across the profile's.
///
/// A profile that runs along the axis does — a solid Lathe's two ends sit
/// on it, and [`revolve_buffer`] closes such a stretch round the far side,
/// which puts the axis inside. One that stays off the axis (a Hollow
/// Lathe's, with the bore between its ends, or a closed loop) does not,
/// however narrow the bore. Past half a turn the first has an edge on the
/// axis, where its two cut faces meet in a notch, and the second has none.
#[must_use]
pub fn revolve_holds_axis(rows: &[[f64; 4]]) -> bool {
    let Some((lo, hi)) = revolve_own_box(rows) else {
        return false;
    };
    let height = hi[1] - lo[1];
    let inside = -AXIS_INSIDE * hi[0].max(height);
    (0..AXIS_SAMPLES).any(|k| {
        let y = lo[1] + (k as f64 + 0.5) * height / AXIS_SAMPLES as f64;
        sd_curve_faces_2d([0.0, y], rows) < inside
    })
}

/// Cells to a side of the grid [`revolve_side_fit`] looks for a slice's
/// deepest point on, and how often it halves its step round the best one.
const SIDE_FIT_GRID: usize = 24;
const SIDE_FIT_STEPS: usize = 4;

/// The radius of the largest ball that fits inside the slice a turned
/// profile makes: `rows` (a revolve's, widened — [`revolve_rows_f64`])
/// turned through `angle` and cut by its two faces.
///
/// A point of the profile's half-plane `x` from the axis and as deep in the
/// profile as `-field` says is, on the slice's mid plane, `x * sin(angle /
/// 2)` from either cut face — and `x` from the notch past half a turn — so
/// the ball there is the smaller of the two; the largest is looked for on a
/// grid of the profile's own box and then nearer round the best cell. It
/// errs low (the deepest point lies between samples) by a small share of
/// the profile's size.
#[must_use]
pub fn revolve_side_fit(rows: &[[f64; 4]], angle: f64) -> f64 {
    let Some((lo, hi)) = revolve_own_box(rows) else {
        return 0.0;
    };
    let share = if angle > std::f64::consts::PI {
        1.0
    } else {
        (0.5 * angle).sin()
    };
    let ball = |x: f64, y: f64| (-sd_curve_faces_2d([x, y], rows)).min(x * share);
    let mut step = [
        hi[0] / SIDE_FIT_GRID as f64,
        (hi[1] - lo[1]) / SIDE_FIT_GRID as f64,
    ];
    let mut best = (f64::NEG_INFINITY, [0.0, 0.0]);
    for j in 0..SIDE_FIT_GRID {
        for i in 0..SIDE_FIT_GRID {
            let at = [
                (i as f64 + 0.5) * step[0],
                lo[1] + (j as f64 + 0.5) * step[1],
            ];
            let found = ball(at[0], at[1]);
            if found > best.0 {
                best = (found, at);
            }
        }
    }
    for _ in 0..SIDE_FIT_STEPS {
        step = [0.5 * step[0], 0.5 * step[1]];
        let centre = best.1;
        for j in -1..=1 {
            for i in -1..=1 {
                let at = [
                    (centre[0] + f64::from(i) * step[0]).clamp(0.0, hi[0]),
                    (centre[1] + f64::from(j) * step[1]).clamp(lo[1], hi[1]),
                ];
                let found = ball(at[0], at[1]);
                if found > best.0 {
                    best = (found, at);
                }
            }
        }
    }
    best.0.max(0.0)
}

/// A revolve's side rounding as its kernel is to take it
/// (`eas3l_sdf::primitives::sd_curve_revolve`): `rounding` — the shape's own —
/// held to the largest ball that fits the slice ([`revolve_side_fit`]).
///
/// The kernel rounds whatever it is told: a radius past what fits goes on
/// taking the solid away, and one a few times the slice's size leaves
/// nothing of it. Held to the ball, the largest rounding is the one a ball
/// rolled round the whole slice would give, and a wider setting changes
/// nothing more. A full turn has no cut and nothing is held (or looked for).
#[must_use]
pub fn revolve_side_rounding(rounding: f64, angle: f64, rows: &[[f64; 4]]) -> f64 {
    // The kernel's own sweep thresholds: no solid under the first, a full
    // turn from the second.
    let cut = (1.0e-3..eas3l_schema::primitives::REVOLVE_FULL_TURN_F64).contains(&angle);
    if !(cut && rounding > 0.0) {
        return rounding.max(0.0);
    }
    rounding.min(revolve_side_fit(rows, angle))
}

/// A revolve's notch rounding as its kernel is to take it: the rounding of
/// the edge the two cut faces share on the axis PAST half a turn, where they
/// meet in a notch. It is `rounding` — the side rounding AS HELD
/// ([`revolve_side_rounding`]) — where there is such an edge: the turn is
/// past half and short of full, and the solid holds its axis
/// ([`revolve_holds_axis`]). 0 everywhere else, which leaves the kernel's
/// field what it is without one.
#[must_use]
pub fn revolve_notch_rounding(rounding: f64, angle: f64, rows: &[[f64; 4]]) -> f64 {
    // The kernel's own thresholds: a notch past half a turn, a full turn
    // from the second.
    let notched =
        angle > std::f64::consts::PI && angle < eas3l_schema::primitives::REVOLVE_FULL_TURN_F64;
    if notched && rounding > 0.0 && revolve_holds_axis(rows) {
        rounding
    } else {
        0.0
    }
}
