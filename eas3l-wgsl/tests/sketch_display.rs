//! The sketch display's WGSL against the field every other composition walks. A host
//! that turns this module into another shading language checks its own output.
use eas3l_wgsl::{source, QueryHost};

#[test]
fn only_the_display_keeps_the_nearest_span_lines() {
    let display = source::sketch_display();
    assert!(display.contains("sketchNearest = nearest;"));
    assert!(display.contains("SKETCH_CONTEXT"));
    assert!(display.contains("SKETCH_DASHED_CONTEXT"));
    assert!(display.contains("sketchPriority"));
    let field = source::texture_helpers(QueryHost {
        owner_crease_tolerance_expression: "0.0003",
    });
    assert!(field.contains("fn vmProfileBoundary("));
    assert!(!field.contains("sketchNearest"));
    assert!(!field.contains("sketchSpan"));
    assert!(!field.contains("sketchColourBase"));
    assert!(!field.contains("sketchPriority"));
    assert!(!field.contains("SKETCH_CONTEXT"));
    assert!(!field.contains("SKETCH_DASHED_CONTEXT"));
    assert!(!field.contains("sketch-display"));
}

#[test]
fn only_the_solid_walk_keeps_whole_closed_loop_culling() {
    let display = source::sketch_display();
    assert!(!display.contains("profile-loop-cull"));
    assert!(!display.contains("loopCull"));
    let field = source::texture_helpers(QueryHost {
        owner_crease_tolerance_expression: "0.0003",
    });
    assert!(field.contains("// [profile-loop-cull:begin]"));
    assert!(field.contains("p.y + reach < loopBox.y || p.y - reach > loopBox.w"));
}

#[test]
fn only_the_display_keeps_decoded_vertex_reuse() {
    let display = source::sketch_display();
    assert!(display.contains("// [sketch-vertex-cache:begin]"));
    assert!(display.contains("sketchVertexIndex = -1;"));
    let field = source::texture_helpers(QueryHost {
        owner_crease_tolerance_expression: "0.0003",
    });
    assert!(!field.contains("sketchVertex"));
    assert!(!field.contains("sketch-vertex-cache"));
}
