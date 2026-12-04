//! Scope replication for the brick planner: the per-scope image lists
//! (mirror octants, array translations, circle frames) that let the
//! hierarchy plan a chain as copies of one box instead of the padded
//! union (`replicate_box_images` and the `scopes_replicable` admission
//! test).

use super::*;

/// Whether every scope is RIGID and position-provably replicable, so a brick
/// sub-box localized inside the source region can be REPLICATED to cover all
/// scope images (`replicate_box_for_scopes`): mirror octants (exact corner
/// reflection through the scope frame — position-correct for any box) and pure
/// translation-swept line arrays, and circle arrays (rigid rotation about the
/// scope pivot — `expand_for_circle_array` has always measured every corner
/// relative to that pivot, so the old "anchored on the box's own center"
/// rationale for excluding them was wrong). NOT replicable: flip-arrays (`flip_flags != 0`: the per-copy flip is
/// about the PERIOD frame, which the sub-box sweep can't express), and
/// twist/bend/revolve/elongate deformers (non-isometric — a later uniform
/// `reach` pad would not commute with the warp). Callers fall back to a full
/// rebake.
#[must_use]
pub fn scopes_replicable(scopes: &[ScopeEntry]) -> bool {
    scopes.iter().all(|e| match e.kind {
        ScopeKind::Mirror => true,
        ScopeKind::Array => e.flip_flags == 0,
        // Circle arrays rotate rigidly about the scope pivot. The per-copy
        // map is exact for ANY box (`circle_array_copy_box`); only a sheared
        // frame is refused, and that falls back to the union cylinder rather
        // than to a whole-chain rebake.
        ScopeKind::CircleArray => true,
        // A bisect neither replicates nor deforms — identity for replication.
        ScopeKind::Bisect | ScopeKind::Infill => true,
        _ => false,
    })
}

/// Replicate a world AABB through the chain's scopes: the returned box covers
/// the input box AND every scope image of it (all enabled mirror octants /
/// array copies), plus the inter-copy smooth pad (`apply_array_smooth`) — a
/// sound superset of everywhere an edit inside the input box can influence the
/// scoped field. Scopes apply innermost-first, the same composition order as
/// `expand_chain_bbox`. All accepted scopes are isometries, so a later uniform
/// `reach` pad commutes with the replication (pad-then-replicate ==
/// replicate-then-pad). `None` when any scope fails `scopes_replicable`.
#[must_use]
pub fn replicate_box_for_scopes(
    bmin: [f64; 3],
    bmax: [f64; 3],
    scopes: &[ScopeEntry],
) -> Option<([f64; 3], [f64; 3])> {
    if !scopes_replicable(scopes) {
        return None;
    }
    let (mut lo, mut hi) = (bmin, bmax);
    for e in scopes.iter().rev() {
        match e.kind {
            ScopeKind::Mirror => expand_for_mirror(&mut lo, &mut hi, e),
            ScopeKind::Array => expand_for_array(&mut lo, &mut hi, e),
            ScopeKind::CircleArray => expand_for_circle_array(&mut lo, &mut hi, e),
            // Bisect is replication-identity: the box maps to itself.
            ScopeKind::Bisect | ScopeKind::Infill => {}
            // scopes_replicable admits Mirror / translation Array / circle
            // array / Bisect.
            _ => return None,
        }
        apply_array_smooth(&mut lo, &mut hi, e);
    }
    Some((lo, hi))
}

/// Cap on the image-list size [`replicate_box_images`] may return; past it the
/// caller gets the single swept/reflected union box instead (an 8-octant mirror
/// x a long array explodes combinatorially — one bounding box is then cheaper
/// than many classify regions anyway).
pub const MAX_REPLICATE_IMAGES: usize = 16;

/// Like [`replicate_box_for_scopes`], but returns the scope IMAGES as SEPARATE
/// boxes — a mirror pair localizes to two tight boxes
/// instead of the slab spanning them. Mirror octants reflect the box per
/// enabled octant (exact corner math, position-correct for any box); a line
/// array emits one box per copy for small counts. Falls back to the single
/// union box (still a correct superset) when the image count would exceed
/// [`MAX_REPLICATE_IMAGES`]. `None` iff the scopes are not replicable — same
/// predicate as [`replicate_box_for_scopes`].
#[must_use]
pub fn replicate_box_images(
    bmin: [f64; 3],
    bmax: [f64; 3],
    scopes: &[ScopeEntry],
) -> Option<Vec<([f64; 3], [f64; 3])>> {
    if !scopes_replicable(scopes) {
        return None;
    }
    let mut images: Vec<([f64; 3], [f64; 3])> = vec![(bmin, bmax)];
    for e in scopes.iter().rev() {
        let mut next: Vec<([f64; 3], [f64; 3])> = Vec::new();
        let mut exploded = false;
        match e.kind {
            ScopeKind::Mirror => {
                for (lo, hi) in &images {
                    match mirror_octant_images(*lo, *hi, e) {
                        Some(imgs) if images.len() * imgs.len() <= MAX_REPLICATE_IMAGES => {
                            next.extend(imgs);
                        }
                        _ => {
                            exploded = true;
                            break;
                        }
                    }
                }
            }
            ScopeKind::Array => {
                let count = e.flags.max(1) as usize;
                if images.len() * count > MAX_REPLICATE_IMAGES {
                    exploded = true;
                } else {
                    for (lo, hi) in &images {
                        for k in 0..count {
                            let s = k as f64;
                            next.push((
                                [
                                    lo[0] + s * e.axis_x[0] - BBOX_PADDING,
                                    lo[1] + s * e.axis_x[1] - BBOX_PADDING,
                                    lo[2] + s * e.axis_x[2] - BBOX_PADDING,
                                ],
                                [
                                    hi[0] + s * e.axis_x[0] + BBOX_PADDING,
                                    hi[1] + s * e.axis_x[1] + BBOX_PADDING,
                                    hi[2] + s * e.axis_x[2] + BBOX_PADDING,
                                ],
                            ));
                        }
                    }
                }
            }
            ScopeKind::CircleArray => {
                let count = e.flags.max(1) as usize;
                if images.len() * count > MAX_REPLICATE_IMAGES || !circle_frame_orthonormal(e) {
                    // Too many copies, or a sheared frame whose rotation is
                    // not an isometry: take the union cylinder instead.
                    exploded = true;
                } else {
                    for (lo, hi) in &images {
                        for k in 0..count {
                            next.push(circle_array_copy_box(*lo, *hi, e, k, count));
                        }
                    }
                }
            }
            // Bisect is replication-identity: every image maps to itself.
            ScopeKind::Bisect | ScopeKind::Infill => {
                next = images.clone();
            }
            // scopes_replicable admits Mirror / translation Array / circle
            // array / Bisect.
            _ => return None,
        }
        if exploded {
            // Too many images — fall back to ONE union box of the ORIGINAL
            // input through ALL scopes (a correct superset; past the cap a
            // bounding box beats many classify regions anyway).
            let (l, h) = replicate_box_for_scopes(bmin, bmax, scopes)?;
            return Some(vec![(l, h)]);
        }
        // Inter-copy smooth pad, per image (mirrors expand_chain_bbox's order).
        for (lo, hi) in &mut next {
            apply_array_smooth(lo, hi, e);
        }
        images = next;
    }
    Some(images)
}

/// The reflections of a box through each ENABLED mirror octant, incl. the
/// identity octant — the per-image half of [`expand_for_mirror`] (same frame
/// math; that function unions these). `None` on a singular frame (caller
/// falls back to the union path, which also no-ops on singular frames —
/// conservative both ways is fine because a singular frame means the scope is
/// effectively inert).
fn mirror_octant_images(
    bmin: [f64; 3],
    bmax: [f64; 3],
    e: &ScopeEntry,
) -> Option<Vec<([f64; 3], [f64; 3])>> {
    let mirror_x = (e.flags & 1) != 0;
    let mirror_y = (e.flags & 2) != 0;
    let mirror_z = (e.flags & 4) != 0;
    if !(mirror_x || mirror_y || mirror_z) {
        return Some(vec![(bmin, bmax)]);
    }
    let om = origin_matrix(e);
    let oi = invert4(&om)?;
    let base = corners(bmin, bmax);
    let mut out: Vec<([f64; 3], [f64; 3])> = vec![(bmin, bmax)];
    for octant in 1..8u32 {
        let flip_x = (octant & 1) != 0 && mirror_x;
        let flip_y = (octant & 2) != 0 && mirror_y;
        let flip_z = (octant & 4) != 0 && mirror_z;
        if !(flip_x || flip_y || flip_z) {
            continue;
        }
        // Skip octant combos whose flips aren't all enabled (they'd duplicate
        // a lower octant's image).
        if (octant & 1) != 0 && !mirror_x {
            continue;
        }
        if (octant & 2) != 0 && !mirror_y {
            continue;
        }
        if (octant & 4) != 0 && !mirror_z {
            continue;
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for c in &base {
            let mut local = mul_point(&oi, c);
            if flip_x {
                local[0] = -local[0];
            }
            if flip_y {
                local[1] = -local[1];
            }
            if flip_z {
                local[2] = -local[2];
            }
            let w = mul_point(&om, &local);
            for a in 0..3 {
                lo[a] = lo[a].min(w[a]);
                hi[a] = hi[a].max(w[a]);
            }
        }
        out.push((lo, hi));
    }
    Some(out)
}
