#[path = "../examples/support/query.rs"]
mod query;

#[test]
fn independent_query_host_validates_without_renderer_declarations() {
    for registers in [4, 8, 16] {
        for mesh_grid in [false, true] {
            let source = query::compose(registers, mesh_grid);
            assert!(!source.contains("struct FrameEntry"));
            assert!(!source.contains("frame.entries"));
            assert!(!source.contains("@group(0)"));
            assert!(!source.contains("{{EASEL_"));
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
            assert_eq!(module.entry_points.len(), 1);
            assert_eq!(module.entry_points[0].name, "query_points");
        }
    }
}

#[test]
fn templates_expose_only_explicit_host_substitutions() {
    use eas3l_wgsl::{abi, source, QueryHost};
    assert_eq!(
        source::WGSL_VM_TEMPLATE
            .matches("{{EASEL_OWNER_CREASE_TOLERANCE}}")
            .count(),
        1
    );
    assert_eq!(
        source::WGSL_MESH_GRID_TEMPLATE
            .matches("{{EASEL_MESH_GRID_BINDINGS}}")
            .count(),
        1
    );
    let field = source::texture_helpers(QueryHost {
        owner_crease_tolerance_expression: "query_tolerance * 3.0",
    });
    assert!(field.contains("let creaseEps = query_tolerance * 3.0;"));
    for pure in [
        abi::WGSL_RECORD_DECLS,
        abi::WGSL_FLAT_BUFFER_DECLS,
        abi::WGSL_TABLE_BUFFER_DECLS,
        abi::WGSL_QUERY_GLOBALS,
        abi::WGSL_DISPATCHERS,
        abi::WGSL_GET_INSTR_GLOBAL,
        source::WGSL_PRIMITIVES_HEAD,
        source::WGSL_PRIMITIVES_TAIL,
        source::WGSL_BOOLEANS,
        source::WGSL_MIRROR,
        source::WGSL_ACCESSORS,
        source::WGSL_VM_TEMPLATE,
        source::WGSL_PROFILE,
        source::WGSL_MESH_GRID_TEMPLATE,
        source::WGSL_MATERIAL_BLEND,
    ] {
        assert!(!pure.contains("@binding("));
        assert!(!pure.contains("frame.entries"));
        assert!(!pure.contains("struct FrameEntry"));
    }
}

#[test]
fn flat_profile_query_compositions_validate_every_rung_and_frame_channel() {
    use eas3l_wgsl::{schema, source, source::FieldAxes};
    for registers in [4, 8, 16] {
        for bits in 0..8 {
            let axes = FieldAxes {
                frames: bits & 1 != 0,
                union_n: bits & 2 != 0,
                framed_lattice: bits & 4 != 0,
                profiles: true,
            };
            let composed = query::compose_with_field_axes(registers, false, axes);
            let module = naga::front::wgsl::parse_str(&composed)
                .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&composed)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&composed)));
            for name in [
                "PRIM_PROFILE",
                "OP_PROFILE_LEAF",
                "OP_PROFILE_COMBINE",
                "OP_PROFILE_LIFT",
            ] {
                assert_eq!(composed.matches(&format!("const {name}:")).count(), 1);
            }
            assert_eq!(composed.matches("fn vmWalk(").count(), 1);
            assert_eq!(composed.matches("d = evalBasePrim(").count(), 1);
            assert!(
                !source::strip_field_regions(source::WGSL_PROFILE, FieldAxes::NONE)
                    .contains("fn vmProfile")
            );
            assert!(schema::wgsl_preamble().find("PRIM_PROFILE").is_none());
            assert!(composed.contains("gBad = vmSetBit(gBad, dst, true);"));
        }
    }
}

#[test]
fn ordinary_profile_cuts_remove_all_new_helpers_arms_and_schema_definitions() {
    use eas3l_wgsl::source::FieldAxes;
    for registers in [4, 8, 16] {
        let source = query::compose_with_field_axes(registers, false, FieldAxes::NONE);
        for token in [
            "vmProfile",
            "OP_PROFILE_",
            "PRIM_PROFILE",
            "profile-program:begin",
        ] {
            assert!(!source.contains(token), "idle composition retained {token}");
        }
        assert_eq!(source.matches("fn vmWalk(").count(), 1);
        assert_eq!(source.matches("d = evalBasePrim(").count(), 1);
    }
}

#[test]
fn independent_field_frame_and_nway_compositions_validate() {
    use eas3l_wgsl::source::FieldAxes;
    for axes in [
        FieldAxes::NONE,
        FieldAxes {
            framed_lattice: true,
            ..FieldAxes::NONE
        },
        FieldAxes {
            frames: true,
            ..FieldAxes::NONE
        },
        FieldAxes {
            union_n: true,
            ..FieldAxes::NONE
        },
        FieldAxes {
            frames: true,
            union_n: true,
            ..FieldAxes::NONE
        },
        FieldAxes {
            frames: false,
            union_n: true,
            framed_lattice: true,
            profiles: false,
        },
        FieldAxes {
            profiles: false,
            ..FieldAxes::ALL
        },
    ] {
        let source = query::compose_with_field_axes(16, false, axes);
        let axes = axes.normalized();
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
        assert_eq!(source.contains("fn vmFieldProject("), axes.union_n);
        assert_eq!(source.contains("var frameSafetyReg:"), axes.frames);
        assert_eq!(source.contains("var fieldMetaReg:"), axes.framed_lattice);
        assert_eq!(
            source.contains("var fieldParentMeta:"),
            axes.frames && axes.framed_lattice
        );
        assert_eq!(
            source.contains("var fieldBiasReg:"),
            axes.frames && axes.framed_lattice
        );
        assert_eq!(source.matches("fn vmWalk(").count(), 1);
    }
}
