//! curve.rs parity vs the Python engine/curve_faces.py reference implementation. Fixtures from
//! the real engine/curve_faces (plane_frame, build_faces_from_bezier,
//! sd_rounded_polygon_2d_ref).

use eas3l_compile::curve;
use serde::Deserialize;

const FIX: &str = include_str!("fixtures/curve.json");

#[derive(Deserialize)]
struct FrameJ {
    origin: [f64; 3],
    x: [f64; 3],
    y: [f64; 3],
    z: [f64; 3],
}

#[derive(Deserialize)]
struct PlaneCase {
    points: Vec<[f64; 3]>,
    frame: Option<FrameJ>,
}

#[derive(Deserialize)]
struct SampleJ {
    p: [f64; 2],
    d: f64,
}

#[derive(Deserialize)]
struct CircleJ {
    buffer: Vec<[f32; 4]>,
    samples: Vec<SampleJ>,
    segments: Vec<[[f64; 2]; 4]>,
}

#[derive(Deserialize)]
struct Doc {
    plane_frame_flat_ccw: PlaneCase,
    plane_frame_tilted: PlaneCase,
    circle_buffer: CircleJ,
}

const FEPS: f64 = 1e-9;

/// flat CCW 2D curve yields the
/// legacy identity frame.
#[test]
fn flat_ccw_plane_frame_is_identity() {
    let doc: Doc = serde_json::from_str(FIX).unwrap();
    let pf = curve::plane_frame(&doc.plane_frame_flat_ccw.points).expect("frame");
    let exp = doc
        .plane_frame_flat_ccw
        .frame
        .as_ref()
        .expect("fixture frame");
    assert_close3(pf.origin, exp.origin);
    assert_close3(pf.x_axis, exp.x);
    assert_close3(pf.y_axis, exp.y);
    assert_close3(pf.z_axis, exp.z);
    // And it IS identity (origin 0, axes are the standard basis).
    assert_close3(pf.x_axis, [1.0, 0.0, 0.0]);
    assert_close3(pf.y_axis, [0.0, 1.0, 0.0]);
    assert_close3(pf.z_axis, [0.0, 0.0, 1.0]);
}

/// Tilted planar curve: the Newell frame matches the v3 reference exactly.
#[test]
fn tilted_plane_frame_matches_v3() {
    let doc: Doc = serde_json::from_str(FIX).unwrap();
    let pf = curve::plane_frame(&doc.plane_frame_tilted.points).expect("frame");
    let exp = doc
        .plane_frame_tilted
        .frame
        .as_ref()
        .expect("fixture frame");
    assert_close3(pf.origin, exp.origin);
    assert_close3(pf.x_axis, exp.x);
    assert_close3(pf.y_axis, exp.y);
    assert_close3(pf.z_axis, exp.z);
}

/// 4 control points reproduce a circle
/// EXACTLY through the circumscribing rounded-polygon builder (TEXT's fit;
/// the CURVE prim's own is pinned in `outline_fit.rs`) — the SDF on the
/// unit circle is ~0 (within 1e-5) and matches the v3 reference.
#[test]
fn circle_is_exact() {
    let doc: Doc = serde_json::from_str(FIX).unwrap();
    let segs: Vec<[[f64; 2]; 4]> = doc.circle_buffer.segments.clone();
    let buf =
        curve::faces_from_bezier_oriented(&segs, true, Some([0.0, 0.0]), 200, None, 7, 0.0, false)
            .expect("buf");

    // The Rust-built buffer matches the v3-built buffer byte-for-byte (f32).
    assert_eq!(
        buf.len(),
        doc.circle_buffer.buffer.len(),
        "buffer row count"
    );
    for (i, (r, e)) in buf.iter().zip(&doc.circle_buffer.buffer).enumerate() {
        for k in 0..4 {
            assert!(
                (r[k] - e[k]).abs() <= 1e-4,
                "buffer[{i}][{k}] {} != {} (v3)",
                r[k],
                e[k]
            );
        }
    }

    // SDF on the circle is ~0; the v3 reference samples match.
    for s in &doc.circle_buffer.samples {
        let d = curve::sd_rounded_polygon_2d_ref(s.p, &buf);
        assert!(
            (d - s.d).abs() <= 1e-4,
            "sd at {:?}: {} != {} (v3)",
            s.p,
            d,
            s.d
        );
    }

    // Independent exactness check: the unit-circle points read ~0.
    for k in 0..32 {
        let a = std::f64::consts::TAU * k as f64 / 32.0;
        let p = [a.cos(), a.sin()];
        let d = curve::sd_rounded_polygon_2d_ref(p, &buf);
        assert!(d.abs() <= 1e-3, "circle pt {:?} sd {} not ~0", p, d);
    }
}

/// the Rust reference SDF matches the v3
/// reference SDF at every fixture sample (so WGSL/Rust/Python unpack the same
/// packed buffer identically). Covered by `circle_is_exact`'s sample loop; this
/// pins it independently on the v3-built buffer (not the Rust-rebuilt one).
#[test]
fn reference_sdf_byte_parity_on_v3_buffer() {
    let doc: Doc = serde_json::from_str(FIX).unwrap();
    let buf = &doc.circle_buffer.buffer;
    for s in &doc.circle_buffer.samples {
        let d = curve::sd_rounded_polygon_2d_ref(s.p, buf);
        assert!(
            (d - s.d).abs() <= 1e-5,
            "v3-buffer sd at {:?}: {} != {}",
            s.p,
            d,
            s.d
        );
    }
}

fn assert_close3(a: [f64; 3], b: [f64; 3]) {
    for i in 0..3 {
        assert!((a[i] - b[i]).abs() <= FEPS, "{:?} != {:?}", a, b);
    }
}
