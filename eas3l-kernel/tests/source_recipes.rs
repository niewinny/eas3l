use eas3l_kernel::modeling::source_recipes::{apply, SourceRecipe, VariantState};
use eas3l_kernel::modeling::sources::GeneratedStorage;
use serde_json::{json, Value};

fn state(variant: &str) -> VariantState {
    serde_json::from_value(json!({
        "variant":variant,"shape_width":2.0,"shape_length":4.0,"shape_height":2.0,
        "shape_outer_radius":1.0,"shape_wall_thickness":0.2,"shape_head_radius":1.0,
        "shape_hole_radius":0.5,"shape_angle":std::f64::consts::FRAC_PI_2,
        "shape_clearance":0.0,"shape_head_depth":0.5,"shape_wire_radius":0.12,
        "shape_pitch":0.6,"shape_turns":1.0,"shape_thread_depth":0.2,"shape_bevel":0.2,
        "shape_thread_profile":"TRIANGLE","shape_centered":true,"shape_left_handed":false,
        "shape_flip":false,"shape_datum":[0.0,0.0,0.0],"rounding":0.0,"profile":0,"chamfer_smooth":0.0
    })).unwrap()
}

#[test]
fn plane_conversion_preserves_the_box_and_flip_uses_the_other_face() {
    let s = state("PLANE");
    let writes = apply(SourceRecipe::FillBox {
        state: s.clone(),
        center: [2.0, -1.0, 7.0],
        half: [2.0, 3.0, 0.5],
        storage: GeneratedStorage::BlenderF32,
    })
    .unwrap();
    assert_eq!(writes["half_extents"], json!([2.0, 3.0, 0.5]));
    assert_eq!(writes["bbox_center"], json!([2.0, -1.0, 7.0]));
    assert_eq!(writes["shape_datum"], json!([2.0, -1.0, 7.5]));
    let mut s = s;
    s.shape_flip = true;
    s.shape_datum = [2.0, -1.0, 7.5];
    s.shape_width = 4.0;
    s.shape_length = 6.0;
    s.shape_height = 1.0;
    assert_eq!(
        apply(SourceRecipe::WriteGeometry {
            state: s,
            storage: GeneratedStorage::BlenderF32
        })
        .unwrap()["bbox_center"],
        json!([2.0, -1.0, 8.0])
    );
}

#[test]
fn line_conversion_writes_both_endpoints_and_preserves_section_dimensions() {
    let writes = apply(SourceRecipe::FillBox {
        state: state("LINE"),
        center: [4.0, 5.0, 6.0],
        half: [3.0, 2.0, 1.0],
        storage: GeneratedStorage::F64,
    })
    .unwrap();
    assert_eq!(writes["tube_points"][0]["co"], json!([1.0, 5.0, 6.0]));
    assert_eq!(writes["tube_points"][1]["co"], json!([7.0, 5.0, 6.0]));
    // Frozen c8 Python rectangle_of_size -> rectangle_size returns this
    // exact f64 after atan/cos, before Blender stores the value as f32.
    assert_eq!(
        writes["shape_height"],
        f64::from_bits(0x4000_0000_0000_0001)
    );
    assert_eq!(writes["shape_width"], 4.0);
    assert_eq!(writes["tube_cyclic"], false);
}

#[test]
fn countersink_reuses_the_generated_source_profile_and_authored_controls() {
    let mut s = state("COUNTERSINK");
    s.shape_datum = [0.0, 0.0, 10.0];
    s.rounding = 0.125;
    s.profile = 1;
    s.chamfer_smooth = 0.25;
    let writes = apply(SourceRecipe::WriteGeometry {
        state: s,
        storage: GeneratedStorage::F64,
    })
    .unwrap();
    let rows = writes["tube_points"].as_array().unwrap();
    assert_eq!(rows.first().unwrap()["co"], json!([0.0, 0.0, 8.0]));
    assert_eq!(rows.last().unwrap()["co"], json!([0.0, 0.0, 10.0]));
    for point in rows {
        assert_eq!(point["rounding"], 0.125);
        assert_eq!(point["profile"], 1);
        assert_eq!(point["smooth"], 0.25);
    }
    assert_eq!(writes["tube_cyclic"], true);
}

#[test]
fn placement_is_native_and_invalid_batches_return_no_write_packet() {
    assert_eq!(
        apply(SourceRecipe::Place {
            value: [2.0, 3.0, 4.0],
            axes: [false, false, true]
        })
        .unwrap(),
        json!([0.0, 0.0, 4.0])
    );
    assert_eq!(
        apply(SourceRecipe::Move {
            center: [2.0, 3.0, 4.0],
            place: [1.0, 0.0, 2.0],
            share: -1.0
        })
        .unwrap(),
        json!([1.0, 3.0, 2.0])
    );
    let mut s = state("SPRING");
    s.shape_pitch = f64::NAN;
    assert!(apply(SourceRecipe::WriteGeometry {
        state: s,
        storage: GeneratedStorage::F64
    })
    .is_err());
    assert!(apply(SourceRecipe::FillBox {
        state: state("PLANE"),
        center: [0.0; 3],
        half: [1.0, -1.0, 1.0],
        storage: GeneratedStorage::F64
    })
    .is_err());
    let invalid: Value = json!({"kind":"PLACE","value":[true,0,0],"axes":[true,true,true]});
    assert!(serde_json::from_value::<SourceRecipe>(invalid).is_err());
}
