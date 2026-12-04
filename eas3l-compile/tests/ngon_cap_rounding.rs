//! NGon primitive cap rounding must not round the full-height side outline.

use eas3l_compile::curve::build_rounded_polygon_buffer_profiled;
use eas3l_sdf::primitives::sd_curve_faces;

fn sharp_square() -> Vec<[f64; 4]> {
    let vertices = vec![[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    build_rounded_polygon_buffer_profiled(&vertices, &[0.0; 4], &[], &[], usize::MAX, 0.0)
        .expect("sharp square buffer")
        .into_iter()
        .map(|row| row.map(f64::from))
        .collect()
}

#[test]
fn cap_rounding_keeps_the_vertical_corner_sharp() {
    let faces = sharp_square();
    let half_extents = [1.0, 1.0, 1.0];
    let cap = 0.25;

    let side_corner = sd_curve_faces([1.0, 1.0, 0.0], half_extents, cap, 0.0, 0.0, &faces);
    assert!(
        side_corner.abs() < 1.0e-9,
        "cap rounding moved the full-height side corner: d={side_corner}"
    );
}

#[test]
fn cap_rounding_still_rounds_the_top_and_bottom_rims() {
    let faces = sharp_square();
    let half_extents = [1.0, 1.0, 1.0];
    let cap = 0.25;

    let top_face = sd_curve_faces([0.0, 0.0, 1.0], half_extents, cap, 0.0, 0.0, &faces);
    let top_corner = sd_curve_faces([1.0, 1.0, 1.0], half_extents, cap, 0.0, 0.0, &faces);
    let bottom_corner = sd_curve_faces([1.0, 1.0, -1.0], half_extents, cap, 0.0, 0.0, &faces);

    assert!(top_face.abs() < 1.0e-9, "top face moved: d={top_face}");
    assert!(
        top_corner > 0.05,
        "top rim corner was not rounded away: d={top_corner}"
    );
    assert!(
        (top_corner - bottom_corner).abs() < 1.0e-9,
        "top/bottom cap rounding diverged: {top_corner} vs {bottom_corner}"
    );
}
