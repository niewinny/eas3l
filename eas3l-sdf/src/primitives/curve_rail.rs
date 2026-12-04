// --- CURVE_RAIL (15) — a closed section swept along a path --------------------
//
// The rail is the UNION of the path's pieces, each piece the section carried
// along it and held between the two planes at its ends: the plane square to
// the path at a smooth joint, the bisector plane at a corner (a miter), a
// flat cap at an open end. Inside its two planes a piece reads its plain
// section distance; past one it reads the larger of that and the distance to
// the plane. Two neighbours share their plane, their frame and their section
// there, so the union has no sheet inside and a corner has no tear. Past a
// SMOOTH joint the section a piece is cut against is read with the scale and
// the twist carried ON along the path at the end's own rates — to where the
// sample's foot would be on the piece's cubic carried on, as far as the
// piece's bound — as the neighbour reads its own there: the two values then
// agree across the plane to first order. Read frozen at the end, a twisted
// rail's field had a crease along every joint's plane — off the surface,
// touching it at the joint — and a normal taken with a finite step (a baked
// grid's, a renderer's) showed it as a line across the surface. A cap is
// the extrusion's end: the section and the distance past the cap go through
// the tail every extruded shape ends in (`extrude_2d_with_rounding`), so the
// prim's rounding rounds the rim of a flat end and nothing else.
//
// On a piece the sample's foot is the closest point of the centre line, the
// frame there is the piece's start normal carried by the turn of the tangent
// (the rotation that takes one tangent to the other — no roll about the
// path), and the section is read at the sample's two coordinates in that
// frame, turned back by the twist and divided by the scale. The section
// itself is a lobe pattern: the sample is folded into one sector (and, with
// the mirror, into half of it) and measured against the few edges the
// builder packed for that sector — straight ones, and ARCS: the corners the
// shape's rounding rounds, each an arc of a circle measured as that circle,
// so a rounded ridge is round at any distance and costs one edge.
//
// That is the distance to the straight prism through the foot, not to the
// swept solid: a twist, a changing scale and a bend stretch it. The builder
// bounds the stretch (`inv_lip`) and the kernel scales by it, trusts the
// scaled section only up to a piece's own bounding radius and takes the
// swept-sphere bound `|p - C(t)| - tube` from there on, so the field never
// reads more than the true distance and reads at least the distance to a
// tube that holds the rail (what a bounding box relies on).
//
// That tube stands OFF the surface: its radius is the piece's bound and
// `RAIL_TUBE_PAD * (1 - inv_lip)` of it more. Round the bound itself the
// tube's distance (slope 1) took over from the scaled section (slope
// `inv_lip`, down to a quarter) right at the surface wherever a ridge of
// the section touches the bound — on a tapered rail in each piece's fattest
// stretch, just before a joint. A baked grid finds the surface on the
// straight line between an inside and an outside sample, so it drew the
// ridge a quarter of a cell low there and nowhere else: a nick on every
// ridge at every joint. With the pad the tube takes over no nearer the
// surface than `RAIL_TUBE_PAD` bounds, whatever the twist — a quarter: a
// whole cell wherever a grid has the four cells across a bound that resolve
// a lobe at all. A plain rail (`inv_lip` 1) has no pad.
// `eas3l_compile::curve::rail_reach` holds the padded tube.
//
// Past a flat cap the tube alone read a whole bound short on the axis — the
// distance to a round end, not a flat one: from one bound out the section
// was held at the tube's value two bounds out, a flat stretch, and the tube
// took over a bound under the truth. A smooth join reads its operands as far
// out as its blend reaches, so a blend wider than the rail drew a flat
// terrace with a sharp rim off every flat end. So past a cap the tube is
// capped too, by the LID: the piece lies behind the cap's plane (a piece
// turns less than the bend its section fits in) and inside its tube, so
// inside the cylinder round the end's tangent as wide as the tube and what
// the centre line strays from that tangent (the control points bound it);
// past the plane the distance to that capped cylinder is a bound, and on
// the axis it is the distance itself. By the surface the lid reads as the
// section does, scaled by `inv_lip`, and from `RAIL_TUBE_PAD` bounds out
// the distance less the tube's pad: on a twisted rail too nothing switches
// slope at the cap's face. Behind the cap's plane nothing changes.
//
// The section hands over to the tube (or the lid) on a RAMP, not a clamp.
// Held at the tube's value two bounds out, the section read flat from one
// bound to where the tube took over, and the round tube is short of a
// polygon's face by the bound less the face's distance (a tenth of a radius
// for seven sides, more in a star's valley): a smooth join wider than the
// rail read the flat stretch and its two kinks, a crease ring round the
// foot of a rail standing on its end, a line along a lying one's sides.
// Now the two lower bounds are mixed, `RAIL_RAMP_FROM` bounds to two, by a
// smoothstep: a convex mix of two bounds is a bound, the shortfall is let
// out over the ramp instead of at once, and the field stays 1-Lipschitz
// (the ramp's pull toward the tube points out along the centre line's
// radius, as the section's own gradient does out there). It starts the
// tube's pad past the bound, so a ridge touching the bound meets no change
// of slope within that pad of the surface, as before; started at one bound,
// a twisted and tapered rail's ridges nicked again in a baked grid, and
// started at one and a half a three-lobed star's valleys read steeper than
// 1. Nothing past two bounds is read differently, so nothing costs more.
//
// That pull points out along the radius only for a section round its centre
// line. A section OFF its path — a Rectangle or Points section placed away
// from the centre line, the centre outside it (its depth slot reads
// positive) — reads, on the side away from it, the bound and the centre's
// distance farther than the tube does, and the ramp let all of that out
// over three quarters of a bound: steeper than 1 (1.6 sampled). Such a
// piece hands over under a CEILING instead: the tube's distance plus twice
// what is left to two bounds (a slope of 1 - 2), its last `RAIL_OFF_FOOT`
// bounds a parabola, so that it meets the tube's distance flat where the
// section stops being read. The value is the tube's distance plus a smooth
// min of the two excesses over it, the section's and the ceiling's,
// `RAIL_OFF_BLEND` of their sum wide: its gradient is a convex mix of the
// tube's, the section's and the ceiling's, so the field is 1-Lipschitz by
// construction wherever the scaled section is, whatever the section reads.
// A width that shrinks with the two keeps the value at or above the tube's
// distance (what the pruning relies on), and wherever the ceiling stands
// clear above the section the value IS the section's: the whole surface,
// and on the far side out to 0.72 bounds for the off-centre triangle the
// tests use. The foot is as short as keeps the hand-over no sharper than the
// ramp it replaces (along a radius the value bends at most as the ramp did,
// 14 per square bound on that triangle); half a bound bent it half as much
// and read a third lower in the quarter bound past 1.25, where a smooth
// join wider than the section reads it. Past a flat end the lid holds it,
// as before. A section that
// holds its path keeps the ramp, untouched, and the GPU composes this arm
// only once a scene commits such a section (`PrimAxes::off_path`).
//
// A section that KEEPS ITS HEIGHT (a Line's rectangle: the piece's `+5`
// row ends in half its width, in section radii) takes a point's scale in
// its width alone. Such a piece reads its section at the prim's radius, not
// the radius times the scale, and in the section's own frame (past the
// twist) slides the sample's `y`, across the width, to `sign(y) * max(|y| +
// keep * (1 - scale), 0)`: the section is cut along its normal axis and its
// two halves pushed together (or, past scale 1, apart with the straight run
// between them carried on). For a section mirrored in that axis this is
// the distance to the narrowed section while the slide leaves its corners
// whole, and 1-Lipschitz past that (the halves' outer parts then meet at
// the axis: a bound, the corners' arcs cut). The slide moves the surface
// along the path at `keep * scale'`, inside the stretch the builder already
// bounds. A sharp miter is cut `RAIL_MITER_LIMIT` times the larger of the
// scale and 1 out. The GPU composes this only once a scene commits such a
// section (`PrimAxes::keep_height`).
//
// `eas3l_compile::curve::rail` packs the rows (see its module doc); WGSL
// `sdCurveRail` is the byte-mirror, pinned by `vm_parity`.

use super::{extrude_2d_with_rounding, tube_box_dist, tube_chord, tube_dot};
use crate::math_helpers::clamp;

/// Rows before the section's edges, per group box and per piece.
const RAIL_HEAD_ROWS: usize = 2;
const RAIL_GROUP_ROWS: usize = 2;
const RAIL_PIECE_ROWS: usize = 8;
/// Newton steps on the closest point of a piece.
const RAIL_FOOT_STEPS: usize = 3;
/// A Newton step is taken only where the function is this convex relative to
/// the squared speed (the tube's rule).
const RAIL_CONVEX_MIN: f64 = 1e-4;
/// The thinnest a point's scale counts for: a section scaled to nothing is
/// the centre line.
const RAIL_SCALE_MIN: f64 = 1e-6;
/// A miter sharper than this (the squared sine of half its turn: 60 degrees,
/// a turn of 120) has its tip cut square, `RAIL_MITER_LIMIT` section radii
/// out from the corner — where a miter of exactly that turn ends.
const RAIL_MITER_SIN2: f64 = 0.75;
const RAIL_MITER_LIMIT: f64 = 2.0;
/// How far off the surface the bounding tube's distance may take over from
/// the scaled section, in piece bounds (see the head of the file). The
/// builder pads the shape's box by it (`eas3l_compile::curve::rail_reach`).
pub const RAIL_TUBE_PAD: f64 = 0.25;
/// Where the section starts handing over to the tube, in piece bounds from
/// the centre line: the tube's pad past the bound (see the head of the file).
const RAIL_RAMP_FROM: f64 = 1.0 + RAIL_TUBE_PAD;
/// A section off its path (see the head of the file): how much of the
/// ceiling's last stretch, in piece bounds, is rounded into the tube's
/// distance, and the width of the smooth min under it, as a share of what it
/// mixes.
const RAIL_OFF_FOOT: f64 = 0.3;
const RAIL_OFF_BLEND: f64 = 0.25;

#[inline]
fn rail_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn rail_unit(a: [f64; 3]) -> [f64; 3] {
    let inv = 1.0 / tube_dot(a, a).sqrt().max(1e-12);
    [a[0] * inv, a[1] * inv, a[2] * inv]
}

/// How far `v` (from a point of a line) lies off that line, `dir` its unit
/// direction: the length of what is left of `v` square to it (not the root
/// of a difference of squares, which a point near the line cancels).
#[inline]
fn rail_off_line(v: [f64; 3], dir: [f64; 3]) -> f64 {
    let along = tube_dot(v, dir);
    let off = [
        v[0] - dir[0] * along,
        v[1] - dir[1] * along,
        v[2] - dir[2] * along,
    ];
    tube_dot(off, off).sqrt()
}

/// `normal` (square to the unit tangent `from`) carried to the unit tangent
/// `to` by the rotation that takes one to the other.
#[inline]
fn rail_carry(normal: [f64; 3], from: [f64; 3], to: [f64; 3]) -> [f64; 3] {
    let k = tube_dot(normal, to) / (1.0 + tube_dot(from, to)).max(1e-6);
    [
        normal[0] - k * (from[0] + to[0]),
        normal[1] - k * (from[1] + to[1]),
        normal[2] - k * (from[2] + to[2]),
    ]
}

/// Signed distance to the unit section at `(u, v)`, the section turned by
/// `twist`.
///
/// `sides` lobes go round; its sign says whether a lobe is mirrored about
/// its own axis (positive) or not. The sample is turned into the sector its
/// angle falls in — with the mirror, folded across the lobe's axis too — and
/// measured against `edges`, `(a.xy, b.xy)` each: the sector's own outline,
/// run on by the builder into the neighbouring sectors as far as a sample in
/// this one can need. The sign is the parity of the edges the ray from the
/// sample outward crosses (the origin's own ray starts along the sector's
/// middle).
///
/// The last `2 * arcs` rows are ARCS, two rows each: the arc's chord `(a.xy,
/// b.xy)` and `(c.xy, r, 0)`, its centre and radius — the minor arc from `a`
/// to `b`. Its distance is the circle's between its two spokes and an end's
/// past either. Its crossings are its chord's, but for a sample in the lens
/// between the two: a ray that starts there leaves through the arc alone,
/// so the parity of the arc's crossings is the chord's, flipped inside the
/// lens — no ray is ever cut with a circle.
///
/// `slide` narrows a section that keeps its height (see the head of the
/// file): in the section's own frame the sample's `y` becomes `sign(y) *
/// max(|y| + slide, 0)` (the sign of 0 is `+`) before it is measured. 0 for
/// every other section, which is then read as it always was.
#[inline]
fn rail_section(
    u: f64,
    v: f64,
    twist: f64,
    sides: f64,
    edges: &[[f64; 4]],
    arcs: usize,
    slide: f64,
) -> f64 {
    let mirror = sides > 0.0;
    let step = std::f64::consts::TAU / sides.abs();
    let mut rr = u * u + v * v;
    let phi = if rr > 1e-24 { v.atan2(u) - twist } else { 0.0 };
    let sector = if mirror {
        (phi / step + 0.5).floor()
    } else {
        (phi / step).floor()
    };
    let (s, c) = (twist + sector * step).sin_cos();
    let x = u * c + v * s;
    let mut y = v * c - u * s;
    if slide != 0.0 {
        // (The parity ray runs from the centre through the sample where it
        // is now; one the slide carries onto the centre takes the centre's.)
        let side = if y >= 0.0 { 1.0 } else { -1.0 };
        y = side * (y.abs() + slide).max(0.0);
        rr = x * x + y * y;
    }
    if mirror {
        y = y.abs();
    }
    let (mut rx, mut ry) = (x, y);
    if rr <= 1e-24 {
        let mid = if mirror { 0.25 * step } else { 0.5 * step };
        rx = mid.cos();
        ry = mid.sin();
    }
    let along = x * rx + y * ry;
    let mut best = f64::MAX;
    let mut inside = false;
    let lines = edges.len().saturating_sub(2 * arcs);
    for k in 0..lines + arcs {
        let row = if k < lines {
            k
        } else {
            lines + 2 * (k - lines)
        };
        let edge = &edges[row];
        let (ax, ay) = (edge[0], edge[1]);
        let (ex, ey) = (edge[2] - ax, edge[3] - ay);
        let (px, py) = (x - ax, y - ay);
        if k < lines {
            let h = clamp(
                (px * ex + py * ey) / (ex * ex + ey * ey).max(1e-24),
                0.0,
                1.0,
            );
            let (dx, dy) = (px - ex * h, py - ey * h);
            best = best.min(dx * dx + dy * dy);
        } else {
            let arc = &edges[row + 1];
            let (vx, vy) = (x - arc[0], y - arc[1]);
            let (ux, uy) = (ax - arc[0], ay - arc[1]);
            let (wx, wy) = (edge[2] - arc[0], edge[3] - arc[1]);
            // Between the arc's two spokes the circle is the nearest of
            // it; past either, that end.
            let way = if ux * wy - uy * wx >= 0.0 { 1.0 } else { -1.0 };
            let vl = (vx * vx + vy * vy).sqrt();
            if way * (ux * vy - uy * vx) >= 0.0 && way * (vx * wy - vy * wx) >= 0.0 {
                let d = vl - arc[2];
                best = best.min(d * d);
            } else {
                let (qx, qy) = (x - edge[2], y - edge[3]);
                best = best.min(px * px + py * py).min(qx * qx + qy * qy);
            }
            // The lens between the chord and the arc: inside the circle,
            // on the chord's side away from the centre (the chord itself
            // with it: a crossing AT the sample is not counted below).
            if vl < arc[2] && (ex * py - ey * px) * (ex * uy - ey * ux) >= 0.0 {
                inside = !inside;
            }
        }
        let sa = rx * ay - ry * ax;
        let sb = rx * edge[3] - ry * edge[2];
        if (sa > 0.0) != (sb > 0.0) {
            let f = sa / (sa - sb);
            if (ax + f * ex) * rx + (ay + f * ey) * ry > along {
                inside = !inside;
            }
        }
    }
    let dist = best.sqrt();
    if inside {
        -dist
    } else {
        dist
    }
}

/// A joint's plane at one end of a piece: `g` raised to the distance past
/// it. `w` is the sample's distance past the end along the end's tangent,
/// `(u, v)` its place in the end's frame, `h` the plane's lean — the sine of
/// half the corner's turn times the unit direction of the corner's OUTER
/// side in that frame (zero at a smooth joint, whose plane is square to the
/// path). Past the end on the piece's own side of a sharp miter the tip is
/// cut square, `reach` out from the corner.
#[inline]
fn rail_joint(g: f64, w: f64, u: f64, v: f64, h: [f64; 2], reach: f64) -> f64 {
    let lean = u * h[0] + v * h[1];
    let s2 = h[0] * h[0] + h[1] * h[1];
    let c = (1.0 - s2).max(0.0).sqrt();
    let mut g = g;
    let past = w * c - lean;
    if past > 0.0 {
        g = g.max(past);
    }
    if s2 > RAIL_MITER_SIN2 && w > 0.0 {
        let s = s2.sqrt();
        g = g.max(w * s + lean / s * c - reach);
    }
    g
}

/// One piece's value at the sample `q` (relative to the piece's `P0`; `e` its
/// chord, `t` the chord projection): the section at the closest point of the
/// centre line, cut by the piece's two ends, scaled by `inv_lip` and bounded
/// by the piece's tube, `fat` times its bound. `pc` is the piece's eight
/// rows, `round` the prim's `(rounding, rounding_type, chamfer_smooth)`,
/// `arcs` how many of the section's `edges` are arcs, `off_path` whether
/// the section lies off its path (it hands over under the ceiling: see the
/// head of the file).
#[inline]
fn rail_piece(
    q: [f64; 3],
    e: [f64; 3],
    mut t: f64,
    pc: &[[f64; 4]],
    radius: f64,
    round: [f64; 3],
    sides: f64,
    inv_lip: f64,
    fat: f64,
    edges: &[[f64; 4]],
    arcs: usize,
    off_path: bool,
) -> f64 {
    let (a2, a3, a4, a5) = (pc[2], pc[3], pc[4], pc[5]);
    let c1 = [a2[0], a2[1], a2[2]];
    let c2 = [a3[0], a3[1], a3[2]];
    let c3 = [
        e[0] - c1[0] - c2[0],
        e[1] - c1[1] - c2[1],
        e[2] - c1[2] - c2[2],
    ];
    let at = |t: f64| -> ([f64; 3], [f64; 3], [f64; 3]) {
        let mut d = [0.0; 3];
        let mut v1 = [0.0; 3];
        let mut v2 = [0.0; 3];
        for k in 0..3 {
            d[k] = q[k] - t * (c1[k] + t * (c2[k] + t * c3[k]));
            v1[k] = c1[k] + t * (2.0 * c2[k] + 3.0 * t * c3[k]);
            v2[k] = 2.0 * c2[k] + 6.0 * t * c3[k];
        }
        (d, v1, v2)
    };
    for _ in 0..RAIL_FOOT_STEPS {
        let (d, v1, v2) = at(t);
        let vv = tube_dot(v1, v1);
        let den = vv - tube_dot(d, v2);
        if den > RAIL_CONVEX_MIN * vv {
            t = clamp(t + tube_dot(d, v1) / den, 0.0, 1.0);
        }
    }
    // Half the section's width when it keeps its height (0: the scale
    // scales the whole section; see the head of the file).
    let keep = a5[3];
    // How far out the section reaches at `t`, for a sharp miter's cut: the
    // scale's section radii, at least one where the scale moves the width
    // alone.
    let scale_at = |t: f64| -> f64 {
        let s = (a2[3] + t * (a3[3] + t * (a4[0] + t * a4[1]))).max(RAIL_SCALE_MIN);
        radius * if keep > 0.0 { s.max(1.0) } else { s }
    };
    let (d, v1, v2) = at(t);
    let d1 = [q[0] - e[0], q[1] - e[1], q[2] - e[2]];

    // Twice the piece's bound from its centre line and beyond, the section
    // is not read (see the last line): the value is the tube's, with the
    // piece's two ends as candidates — out there the closest point need not
    // be where the steps stopped.
    let bound = radius * pc[1][3];
    let tube = bound * fat;
    let dd = tube_dot(d, d);
    let far = dd.min(tube_dot(q, q)).min(tube_dot(d1, d1));

    // The two ends. `ends` is the start's kind plus twice the end's: 0 a
    // joint, 1 a flat cap. A cap holds the whole piece; a joint only cuts
    // what is past it.
    let tan0 = rail_unit(c1);
    let ends = a5[2];
    let start_cap = (0.5 * ends).fract() > 0.25;
    let end_cap = ends > 1.5;

    // Past a flat cap the tube's distance is short by a whole bound on the
    // axis: the lid (see the head of the file). The piece lies behind the
    // cap's plane and inside its tube, so inside the cylinder round the
    // end's tangent as wide as the tube and what the centre line strays from
    // that tangent (its control points bound it).
    let mut lid = f64::MIN;
    if start_cap {
        let w = -tube_dot(q, tan0);
        if w > 0.0 {
            let p2 = [
                (c2[0] + 2.0 * c1[0]) / 3.0,
                (c2[1] + 2.0 * c1[1]) / 3.0,
                (c2[2] + 2.0 * c1[2]) / 3.0,
            ];
            let stray = rail_off_line(e, tan0).max(rail_off_line(p2, tan0));
            lid = w.hypot((rail_off_line(q, tan0) - tube - stray).max(0.0));
        }
    }
    if end_cap {
        let tan_end = rail_unit([
            c1[0] + 2.0 * c2[0] + 3.0 * c3[0],
            c1[1] + 2.0 * c2[1] + 3.0 * c3[1],
            c1[2] + 2.0 * c2[2] + 3.0 * c3[2],
        ]);
        let w = tube_dot(d1, tan_end);
        if w > 0.0 {
            let p1 = [c1[0] / 3.0 - e[0], c1[1] / 3.0 - e[1], c1[2] / 3.0 - e[2]];
            let stray = rail_off_line(e, tan_end).max(rail_off_line(p1, tan_end));
            lid = lid.max(w.hypot((rail_off_line(d1, tan_end) - tube - stray).max(0.0)));
        }
    }
    // By the surface the lid reads as the section does, scaled by
    // `inv_lip`; from `RAIL_TUBE_PAD` bounds out it is the distance less the
    // tube's pad — no slope switches at the cap's face.
    let lid = lid.min((lid * inv_lip).max(lid - (tube - bound)));
    let to_line = far.sqrt();
    let held = (to_line - tube).max(lid);
    if far >= 4.0 * bound * bound {
        return held;
    }

    let tan = rail_unit(v1);
    let h0 = [pc[7][0], pc[7][1]];
    let h1 = [pc[7][2], pc[7][3]];
    let leaning0 = h0[0] != 0.0 || h0[1] != 0.0;
    let leaning1 = h1[0] != 0.0 || h1[1] != 0.0;
    let tan1 = if end_cap || leaning1 {
        rail_unit([
            c1[0] + 2.0 * c2[0] + 3.0 * c3[0],
            c1[1] + 2.0 * c2[1] + 3.0 * c3[1],
            c1[2] + 2.0 * c2[2] + 3.0 * c3[2],
        ])
    } else {
        tan
    };
    let w0 = -tube_dot(q, tan0);
    let w1 = tube_dot(d1, tan1);

    // Past a smooth joint the sample is the neighbour's, which reads its
    // section with the scale and the twist carried on along the path. So
    // does this piece: `on` is how far past its end the sample's foot would
    // be on the piece's own cubic carried on — the Newton step the clamp
    // refused, with a bend's `1 - curvature * distance` in it as it is in
    // the neighbour's foot — held to the piece's bound along the path.
    let vv = tube_dot(v1, v1);
    let den = vv - tube_dot(d, v2);
    let mut on = 0.0;
    if den > RAIL_CONVEX_MIN * vv {
        let reach = bound / vv.sqrt().max(1e-12);
        let step = tube_dot(d, v1) / den;
        if !start_cap && !leaning0 && t <= 0.0 && w0 > 0.0 {
            on = step.max(-reach).min(0.0);
        }
        if !end_cap && !leaning1 && t >= 1.0 && w1 > 0.0 {
            on = step.min(reach).max(0.0);
        }
    }

    // The frame at the foot, and the section there.
    let n0 = [pc[6][0], pc[6][1], pc[6][2]];
    let nrm = rail_carry(n0, tan0, tan);
    let bin = rail_cross(tan, nrm);
    let rel = (a2[3]
        + t * (a3[3] + t * (a4[0] + t * a4[1]))
        + on * (a3[3] + t * (2.0 * a4[0] + 3.0 * t * a4[1])))
        .max(RAIL_SCALE_MIN);
    // A section that keeps its height is read at the tube radius, its width
    // slid by the scale; any other at the scale.
    let (scale, slide) = if keep > 0.0 {
        (radius, keep * (1.0 - rel))
    } else {
        (radius * rel, 0.0)
    };
    let twist = a4[2]
        + t * (a4[3] + t * (a5[0] + t * a5[1]))
        + on * (a4[3] + t * (2.0 * a5[0] + 3.0 * t * a5[1]));
    let mut g = scale
        * rail_section(
            tube_dot(d, nrm) / scale,
            tube_dot(d, bin) / scale,
            twist,
            sides,
            edges,
            arcs,
            slide,
        );

    if start_cap || end_cap {
        // A cap's plane cuts a sample whose foot is short of that end only
        // from inside: past it such a sample is beyond the bend's own
        // centre, where the plane is not the solid's any more.
        let mut w = f64::MIN;
        if start_cap {
            w = if t > 0.0 { w0.min(0.0) } else { w0 };
        }
        if end_cap {
            w = w.max(if t < 1.0 { w1.min(0.0) } else { w1 });
        }
        // The shared tail measures a slab `|z| - h`: the cap's plane is its
        // top face. (Deeper than the section can be, the plane is not read.)
        let h = 2.0 * bound;
        g = extrude_2d_with_rounding(g, w.max(-h) + h, h, round[0], round[1], round[2]);
    }
    if !start_cap {
        if leaning0 {
            let bin0 = rail_cross(tan0, n0);
            g = rail_joint(
                g,
                w0,
                tube_dot(q, n0),
                tube_dot(q, bin0),
                h0,
                RAIL_MITER_LIMIT * scale_at(0.0),
            );
        } else if t <= 0.0 && w0 > 0.0 {
            g = g.max(w0);
        }
    }
    if !end_cap {
        if leaning1 {
            let n1 = rail_carry(n0, tan0, tan1);
            let bin1 = rail_cross(tan1, n1);
            g = rail_joint(
                g,
                w1,
                tube_dot(d1, n1),
                tube_dot(d1, bin1),
                h1,
                RAIL_MITER_LIMIT * scale_at(1.0),
            );
        } else if t >= 1.0 && w1 > 0.0 {
            g = g.max(w1);
        }
    }

    // A section off its path hands over under the ceiling (see the head of
    // the file): the tube's distance plus the smooth min of the section's
    // excess over it and the ceiling's, `RAIL_OFF_BLEND` of their sum wide;
    // past a flat end the lid holds it.
    if off_path {
        let tube_d = to_line - tube;
        let over = (g * inv_lip - tube_d).max(0.0);
        let left = 2.0 * bound - to_line;
        let foot = RAIL_OFF_FOOT * bound;
        let room = if left < foot {
            left * left / foot
        } else {
            2.0 * left - foot
        };
        let band = RAIL_OFF_BLEND * (over + room);
        let gap = (over - room).abs();
        let soft = if gap < band {
            (band - gap) * (band - gap) / (4.0 * band)
        } else {
            0.0
        };
        return lid.max(tube_d + over.min(room) - soft);
    }

    // The section hands over to the tube — or the lid — on a smooth ramp
    // from `RAIL_RAMP_FROM` bounds to two, where the section stops being
    // read and the two meet (see the head of the file). WGSL's
    // `smoothstep` and `mix`, written out.
    let (edge0, edge1) = (RAIL_RAMP_FROM * bound, 2.0 * bound);
    let x = clamp((to_line - edge0) / (edge1 - edge0), 0.0, 1.0);
    let ramp = x * x * (3.0 - 2.0 * x);
    held.max((g * inv_lip) * (1.0 - ramp) + held * ramp)
}

/// Signed distance to the unit section the packed rail `rows` hold, at
/// `(u, v)` in the section's own frame (untwisted, at scale 1), read as
/// every piece reads it. For the builder's questions about the section
/// itself — how deep it is (`eas3l_compile::curve::rail_end_rounding`) — not for
/// the field. `1e10` for rows that hold no section.
pub fn rail_section_distance(u: f64, v: f64, rows: &[[f64; 4]]) -> f64 {
    rail_section_distance_slid(u, v, rows, 0.0)
}

/// [`rail_section_distance`] of a section that keeps its height, narrowed by
/// `slide` as a piece narrows it (see the head of the file): how deep a
/// Line's end is where its scale took its width in.
pub fn rail_section_distance_slid(u: f64, v: f64, rows: &[[f64; 4]], slide: f64) -> f64 {
    if rows.len() < RAIL_HEAD_ROWS {
        return 1e10;
    }
    let n_edges = rows[1][0] as usize;
    let sides = rows[1][1];
    let group_base = RAIL_HEAD_ROWS + n_edges;
    if n_edges == 0 || sides == 0.0 || rows.len() < group_base + RAIL_GROUP_ROWS {
        return 1e10;
    }
    let arcs = (rows[group_base + 1][3].max(0.0) as usize).min(n_edges / 2);
    rail_section(
        u,
        v,
        0.0,
        sides,
        &rows[RAIL_HEAD_ROWS..group_base],
        arcs,
        slide,
    )
}

/// Signed distance to a rail: a closed section swept along a path. `rows` is
/// the packed rail buffer (`eas3l_compile::curve::rail_buffer`), `radius` the
/// prim's `tube_radius` — the section's outer radius where a point's scale
/// is 1. `rounding` (with its `rounding_type` / `chamfer_smooth`) rounds the
/// rim of an open path's two flat ends, as it does every extruded shape's
/// caps; it is taken as given (`eas3l_compile::curve::rail_end_rounding` holds it to
/// what the ends can take).
///
/// The walk is the tube's: the group whose box is nearest first, then inside
/// a group each piece's capsule UPPER bound and a solve of only the pieces
/// whose capsule LOWER bound still beats it. Both bounds hold for a piece's
/// value as [`rail_piece`] returns it, so the result is the full minimum.
pub fn sd_curve_rail(
    p: [f64; 3],
    radius: f64,
    rounding: f64,
    rounding_type: f64,
    chamfer_smooth: f64,
    rows: &[[f64; 4]],
) -> f64 {
    if rows.len() < RAIL_HEAD_ROWS + 1 + RAIL_GROUP_ROWS + RAIL_PIECE_ROWS {
        return 1e10;
    }
    let n_pieces = rows[0][0] as usize;
    let n_groups = rows[0][1] as usize;
    let group_size = rows[0][2] as usize;
    let pad_all = radius * rows[0][3];
    let n_edges = rows[1][0] as usize;
    let sides = rows[1][1];
    let inv_lip = rows[1][2];
    // How far a piece's value may read above its distance to the centre
    // line: how far OUTSIDE the section its own centre is (the slot is
    // negative, the centre's depth, for every section that holds the path).
    let slack = pad_all * rows[1][3].max(0.0);
    // Such a section's pieces hand over under the ceiling (see the head of
    // the file).
    let off_path = rows[1][3] > 0.0;
    // The tube a piece's value is held over, in bounds (see the head of the
    // file): what a piece and a group are pruned on.
    let fat = 1.0 + RAIL_TUBE_PAD * (1.0 - inv_lip).max(0.0);
    let group_base = RAIL_HEAD_ROWS + n_edges;
    let piece_base = group_base + RAIL_GROUP_ROWS * n_groups;
    if n_pieces == 0
        || group_size == 0
        || n_edges == 0
        || sides == 0.0
        || rows.len() < piece_base + RAIL_PIECE_ROWS * n_pieces
    {
        return 1e10;
    }
    let edges = &rows[RAIL_HEAD_ROWS..group_base];
    // How many of them are arcs (two rows each, after the straight ones):
    // the fourth value of the first group's upper row.
    let arcs = (rows[group_base + 1][3].max(0.0) as usize).min(n_edges / 2);

    let box_dist = |g: usize| -> f64 {
        tube_box_dist(p, rows[group_base + 2 * g], rows[group_base + 2 * g + 1])
    };
    let mut nearest = 0;
    let mut nearest_d = f64::MAX;
    for g in 0..n_groups {
        let d = box_dist(g);
        if d < nearest_d {
            nearest_d = d;
            nearest = g;
        }
    }

    let mut best = f64::MAX;
    // `n_groups + 1` turns: the nearest group, then every group in order
    // (the nearest one skipped the second time).
    for turn in 0..=n_groups {
        let g = if turn == 0 { nearest } else { turn - 1 };
        if turn > 0 && (g == nearest || box_dist(g) - pad_all * fat > best) {
            continue;
        }
        let first = g * group_size;
        let last = (first + group_size).min(n_pieces);
        for i in first..last {
            let b = piece_base + RAIL_PIECE_ROWS * i;
            let (_, _, _, cap) = tube_chord(p, rows[b], rows[b + 1]);
            best = best.min(cap + rows[b][3] + slack);
        }
        for i in first..last {
            let b = piece_base + RAIL_PIECE_ROWS * i;
            let (a0, a1) = (rows[b], rows[b + 1]);
            let (q, e, t0, cap) = tube_chord(p, a0, a1);
            if cap - a0[3] - radius * a1[3] * fat > best {
                continue;
            }
            let d = rail_piece(
                q,
                e,
                t0,
                &rows[b..b + RAIL_PIECE_ROWS],
                radius,
                [rounding, rounding_type, chamfer_smooth],
                sides,
                inv_lip,
                fat,
                edges,
                arcs,
                off_path,
            );
            if d < best {
                best = d;
            }
        }
    }
    best
}
