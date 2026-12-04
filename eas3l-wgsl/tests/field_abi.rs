use eas3l_wgsl::abi;
use std::mem::{offset_of, size_of};

#[path = "../examples/support/query.rs"]
mod query;

fn assert_record(module: &naga::Module, name: &str, size: usize, fields: &[(&str, usize)]) {
    let record = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some(name))
        .unwrap()
        .1;
    let naga::TypeInner::Struct { members, span } = &record.inner else {
        panic!("not a record: {name}")
    };
    assert_eq!(*span as usize, size, "{name} stride");
    assert_eq!(members.len(), fields.len(), "{name} member count");
    for (member, (field_name, offset)) in members.iter().zip(fields) {
        assert_eq!(member.name.as_deref(), Some(*field_name), "{name} member");
        assert_eq!(member.offset as usize, *offset, "{name}.{field_name}");
    }
}

#[test]
fn native_field_records_match_wgsl_member_offsets_and_strides() {
    let module = naga::front::wgsl::parse_str(&query::compose(16, true)).unwrap();
    macro_rules! record {
        ($ty:ident, $( $wgsl:literal => $field:ident ),+ $(,)?) => {
            assert_record(&module, stringify!($ty), size_of::<abi::$ty>(), &[
                $(($wgsl, offset_of!(abi::$ty, $field))),+
            ]);
        };
    }
    record!(ModifierEntry,
        "source_idx" => source_idx, "target_idx" => target_idx, "operation" => operation,
        "blend" => blend, "blend_profile" => blend_profile, "blend_smooth" => blend_smooth,
        "modifier_type" => modifier_type, "_pad" => _pad,
    );
    record!(PrimParamEntry,
        "halfExtents_profile" => half_extents_profile, "rounding" => rounding,
        "chamferSmooth" => chamfer_smooth, "minScale" => min_scale, "shapeParam" => shape_param,
        "pType" => p_type, "curveVertStart" => curve_vert_start, "curveVertCount" => curve_vert_count,
        "bevel" => bevel, "bevelProfile" => bevel_profile, "bevelChamferSmooth" => bevel_chamfer_smooth,
        "materialID" => material_id, "taper" => taper,
    );
    record!(PrimMirrorEntry,
        "origin" => origin, "axisX" => axis_x, "axisY" => axis_y, "axisZ" => axis_z,
        "flags" => flags, "flipFlags" => flip_flags, "blendRadius" => blend_radius, "_pad5" => _pad5,
    );
    record!(InstructionEntry,
        "op_type" => op_type, "idx" => idx, "blend" => blend, "profile" => profile,
        "smoothR" => smooth, "_pad0" => pad0, "aux1" => aux1, "aux2" => aux2,
        "dst" => dst, "src_a" => src_a, "src_b" => src_b, "_pad6" => _pad1,
    );
    record!(PrimMetaEntry, "bboxMin" => bbox_min, "bboxMax" => bbox_max, "modRange" => mod_range);
    for (name, expected) in [
        ("PrimMatrixFlat", size_of::<abi::PrimMatrixEntry>()),
        ("PolyVertsFlat", size_of::<abi::CurveVert>()),
    ] {
        let ty = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some(name))
            .unwrap()
            .1;
        let naga::TypeInner::Struct { members, .. } = &ty.inner else {
            unreachable!()
        };
        let naga::TypeInner::Array { stride, .. } = module.types[members[0].ty].inner else {
            unreachable!()
        };
        assert_eq!(stride as usize, expected, "{name} array stride");
    }
    let table = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some("MaterialArrayInner"))
        .unwrap()
        .1;
    let naga::TypeInner::Struct { members, span } = &table.inner else {
        unreachable!()
    };
    assert_eq!(members[1].offset as u64, abi::MATERIAL_MIX_OFFSET);
    assert_eq!(*span as u64, abi::MATERIAL_UBO_SIZE);
    assert_eq!(abi::MATERIAL_PRIM_ROW_SIZE, 16);
}
