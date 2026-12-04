//! Parity assertions for `schema`.
//!
//! These tests enforce that the enum discriminants, free-standing
//! `u32` constants, and the WGSL preamble stay numerically aligned
//! with the wire format. A failure here means somebody renumbered a
//! variant — almost always a mistake, because the values are stored
//! in `.blend` files and GPU UBOs.

use eas3l_schema::*;

/// Pin every variant's wire value literally. The `*_round_trip` tests
/// below only check that `i == variant as u32` for items present in
/// `ALL` — reordering enum and `ALL` together (e.g. swapping
/// `Cylinder` and `Cone`) passes through. This snapshot catches that:
/// every `.blend` file and cached GPU pipeline depends on these exact
/// integers, so any change here is a wire-format break.
#[test]
fn golden_discriminants() {
    assert_eq!(PrimitiveType::Sphere as u32, 0);
    assert_eq!(PrimitiveType::Box as u32, 1);
    assert_eq!(PrimitiveType::Cylinder as u32, 2);
    assert_eq!(PrimitiveType::Cone as u32, 3);
    assert_eq!(PrimitiveType::Torus as u32, 4);
    assert_eq!(PrimitiveType::Capsule as u32, 5);
    assert_eq!(PrimitiveType::Prism as u32, 6);
    assert_eq!(PrimitiveType::Trapezoid as u32, 7);
    assert_eq!(PrimitiveType::Curve as u32, 8);
    assert_eq!(PrimitiveType::CurveTube as u32, 9);
    assert_eq!(PrimitiveType::CurveRevolve as u32, 10);
    assert_eq!(PrimitiveType::Oblong as u32, 11);
    assert_eq!(PrimitiveType::Ngon as u32, 12);
    assert_eq!(PrimitiveType::Mesh as u32, 13);
    assert_eq!(PrimitiveType::Text as u32, 14);
    assert_eq!(PrimitiveType::CurveRail as u32, 15);
    assert_eq!(PrimitiveType::Screw as u32, 16);
    assert_eq!(PrimitiveType::Profile as u32, 17);

    assert_eq!(Opcode::EvalPrim as u32, 0);
    assert_eq!(Opcode::Mirror as u32, 1);
    assert_eq!(Opcode::Boolean as u32, 2);
    assert_eq!(Opcode::Solidify as u32, 3);
    assert_eq!(Opcode::PushPoint as u32, 4);
    assert_eq!(Opcode::PopPoint as u32, 5);
    assert_eq!(Opcode::Array as u32, 6);
    assert_eq!(Opcode::Emboss as u32, 7);
    assert_eq!(Opcode::HardBoolean as u32, 8);
    assert_eq!(Opcode::BoolScope as u32, 9);
    assert_eq!(Opcode::Twist as u32, 10);
    assert_eq!(Opcode::Bend as u32, 11);
    assert_eq!(Opcode::Bisect as u32, 12);
    assert_eq!(Opcode::PolylineBisect as u32, 13);
    assert_eq!(Opcode::Revolve as u32, 14);
    assert_eq!(Opcode::Elongate as u32, 15);
    assert_eq!(Opcode::Loft as u32, 16);
    assert_eq!(Opcode::LoftCollapse as u32, 17);
    assert_eq!(Opcode::CurveSweep as u32, 18);
    assert_eq!(Opcode::SweepCap as u32, 19);
    assert_eq!(Opcode::Carve as u32, 20);
    assert_eq!(Opcode::Lattice as u32, 21);
    assert_eq!(Opcode::Infill as u32, 22);
    assert_eq!(Opcode::Taper as u32, 23);
    assert_eq!(Opcode::FrameEnter as u32, 24);
    assert_eq!(Opcode::SmoothUnionN as u32, 25);
    assert_eq!(Opcode::FrameExit as u32, 26);
    assert_eq!(Opcode::ProfileLeaf as u32, 27);
    assert_eq!(Opcode::ProfileCombine as u32, 28);
    assert_eq!(Opcode::ProfileLift as u32, 29);
    assert_eq!(ModifierType::Lattice as u32, 11);
    assert_eq!(ModifierType::Infill as u32, 12);
    assert_eq!(ModifierType::Taper as u32, 13);
    assert_eq!(ModifierType::FieldArray as u32, 14);

    assert_eq!(ModifierType::Boolean as u32, 0);
    assert_eq!(ModifierType::Mirror as u32, 1);
    assert_eq!(ModifierType::Solidify as u32, 2);
    assert_eq!(ModifierType::Array as u32, 3);
    assert_eq!(ModifierType::Emboss as u32, 4);
    assert_eq!(ModifierType::Twist as u32, 5);
    assert_eq!(ModifierType::Bend as u32, 6);
    assert_eq!(ModifierType::Bisect as u32, 7);
    assert_eq!(ModifierType::Revolve as u32, 8);
    assert_eq!(ModifierType::Extrude as u32, 9);
    assert_eq!(ModifierType::Sweep as u32, 10);

    assert_eq!(BooleanOp::Union as u32, 0);
    assert_eq!(BooleanOp::Subtract as u32, 1);
    assert_eq!(BooleanOp::Intersect as u32, 2);
    assert_eq!(BooleanOp::SmoothUnion as u32, 3);
    assert_eq!(BooleanOp::SmoothSubtract as u32, 4);
    assert_eq!(BooleanOp::SmoothIntersect as u32, 5);
}

#[test]
fn primitive_ids_round_trip() {
    for (i, p) in PrimitiveType::ALL.iter().enumerate() {
        assert_eq!(
            i as u32, *p as u32,
            "primitive {p:?} discriminant != position"
        );
    }
    assert_eq!(PrimitiveType::ALL.len(), PrimitiveType::COUNT);
}

#[test]
fn opcode_ids_round_trip() {
    for (i, op) in Opcode::ALL.iter().enumerate() {
        assert_eq!(
            i as u32, *op as u32,
            "opcode {op:?} discriminant != position"
        );
    }
    assert_eq!(Opcode::ALL.len(), Opcode::COUNT);
}

#[test]
fn opcode_py_name_matches_shader_token() {
    // Python and the WGSL preamble use the same `OP_*` identifier so
    // register_schema can iterate `Opcode::ALL` uniformly with the
    // other three enums.
    assert_eq!(Opcode::EvalPrim.py_name(), "OP_EVAL_PRIM");
    assert_eq!(Opcode::Boolean.py_name(), "OP_BOOLEAN");
    assert_eq!(Opcode::HardBoolean.py_name(), "OP_HARD_BOOLEAN");
    assert_eq!(Opcode::Bend.py_name(), "OP_BEND");
}

#[test]
fn opcode_const_aliases_match_enum() {
    use eas3l_schema::opcodes::*;
    assert_eq!(OP_EVAL_PRIM, Opcode::EvalPrim as u32);
    assert_eq!(OP_MIRROR, Opcode::Mirror as u32);
    assert_eq!(OP_BOOLEAN, Opcode::Boolean as u32);
    assert_eq!(OP_SOLIDIFY, Opcode::Solidify as u32);
    assert_eq!(OP_PUSH_POINT, Opcode::PushPoint as u32);
    assert_eq!(OP_POP_POINT, Opcode::PopPoint as u32);
    assert_eq!(OP_ARRAY, Opcode::Array as u32);
    assert_eq!(OP_EMBOSS, Opcode::Emboss as u32);
    assert_eq!(OP_HARD_BOOLEAN, Opcode::HardBoolean as u32);
    assert_eq!(OP_BOOL_SCOPE, Opcode::BoolScope as u32);
    assert_eq!(OP_TWIST, Opcode::Twist as u32);
    assert_eq!(OP_BEND, Opcode::Bend as u32);
    assert_eq!(OP_BISECT, Opcode::Bisect as u32);
    assert_eq!(OP_POLYLINE_BISECT, Opcode::PolylineBisect as u32);
    assert_eq!(OP_REVOLVE, Opcode::Revolve as u32);
    assert_eq!(OP_ELONGATE, Opcode::Elongate as u32);
    assert_eq!(OP_LOFT, Opcode::Loft as u32);
    assert_eq!(OP_LOFT_COLLAPSE, Opcode::LoftCollapse as u32);
    assert_eq!(OP_CURVE_SWEEP, Opcode::CurveSweep as u32);
    assert_eq!(OP_SWEEP_CAP, Opcode::SweepCap as u32);
    assert_eq!(OP_CARVE, Opcode::Carve as u32);
    assert_eq!(OP_LATTICE, Opcode::Lattice as u32);
    assert_eq!(OP_PROFILE_LEAF, Opcode::ProfileLeaf as u32);
    assert_eq!(OP_PROFILE_COMBINE, Opcode::ProfileCombine as u32);
    assert_eq!(OP_PROFILE_LIFT, Opcode::ProfileLift as u32);
    // Frozen wire values — never renumber (append-only space).
    assert_eq!(Opcode::Lattice as u32, 21);
}

#[test]
fn primitive_const_aliases_match_enum() {
    use eas3l_schema::primitives::*;
    assert_eq!(PRIM_SPHERE, PrimitiveType::Sphere as u32);
    assert_eq!(PRIM_BOX, PrimitiveType::Box as u32);
    assert_eq!(PRIM_CYLINDER, PrimitiveType::Cylinder as u32);
    assert_eq!(PRIM_CONE, PrimitiveType::Cone as u32);
    assert_eq!(PRIM_TORUS, PrimitiveType::Torus as u32);
    assert_eq!(PRIM_CAPSULE, PrimitiveType::Capsule as u32);
    assert_eq!(PRIM_PRISM, PrimitiveType::Prism as u32);
    assert_eq!(PRIM_TRAPEZOID, PrimitiveType::Trapezoid as u32);
    assert_eq!(PRIM_CURVE, PrimitiveType::Curve as u32);
    assert_eq!(PRIM_CURVE_TUBE, PrimitiveType::CurveTube as u32);
    assert_eq!(PRIM_CURVE_REVOLVE, PrimitiveType::CurveRevolve as u32);
    assert_eq!(PRIM_OBLONG, PrimitiveType::Oblong as u32);
    assert_eq!(PRIM_NGON, PrimitiveType::Ngon as u32);
    assert_eq!(PRIM_MESH, PrimitiveType::Mesh as u32);
    assert_eq!(PRIM_TEXT, PrimitiveType::Text as u32);
    assert_eq!(PRIM_CURVE_RAIL, PrimitiveType::CurveRail as u32);
    assert_eq!(PRIM_SCREW, PrimitiveType::Screw as u32);
    assert_eq!(PRIM_PROFILE, PrimitiveType::Profile as u32);
}

#[test]
fn modifier_type_const_aliases_match_enum() {
    use eas3l_schema::modifiers::*;
    assert_eq!(MOD_BOOLEAN, ModifierType::Boolean as u32);
    assert_eq!(MOD_MIRROR, ModifierType::Mirror as u32);
    assert_eq!(MOD_SOLIDIFY, ModifierType::Solidify as u32);
    assert_eq!(MOD_ARRAY, ModifierType::Array as u32);
    assert_eq!(MOD_EMBOSS, ModifierType::Emboss as u32);
    assert_eq!(MOD_TWIST, ModifierType::Twist as u32);
    assert_eq!(MOD_BEND, ModifierType::Bend as u32);
    assert_eq!(MOD_BISECT, ModifierType::Bisect as u32);
    assert_eq!(MOD_REVOLVE, ModifierType::Revolve as u32);
    assert_eq!(MOD_EXTRUDE, ModifierType::Extrude as u32);
    assert_eq!(MOD_SWEEP, ModifierType::Sweep as u32);
    assert_eq!(MOD_LATTICE, ModifierType::Lattice as u32);
    assert_eq!(MOD_FIELD_ARRAY, 14);
    assert_eq!(ModifierType::FieldArray.py_name(), "FIELD_ARRAY");
    assert_eq!(
        ModifierType::FieldArray.wgsl_define(),
        "const MOD_FIELD_ARRAY: u32 = 14u;"
    );
    // Frozen wire value — never renumber (append-only space).
    assert_eq!(ModifierType::Lattice as u32, 11);
}

#[test]
fn boolean_op_const_aliases_match_enum() {
    use eas3l_schema::booleans::*;
    assert_eq!(BOOL_OP_UNION, BooleanOp::Union as u32);
    assert_eq!(BOOL_OP_SUBTRACT, BooleanOp::Subtract as u32);
    assert_eq!(BOOL_OP_INTERSECT, BooleanOp::Intersect as u32);
    assert_eq!(BOOL_OP_SMOOTH_UNION, BooleanOp::SmoothUnion as u32);
    assert_eq!(BOOL_OP_SMOOTH_SUBTRACT, BooleanOp::SmoothSubtract as u32);
    assert_eq!(BOOL_OP_SMOOTH_INTERSECT, BooleanOp::SmoothIntersect as u32);
}

#[test]
fn register_file_large_enough_for_strahler_worst_case() {
    // The stack VM was replaced by a register machine. The CPU and GPU
    // share ONE register-file size (no more CPU-deeper-than-GPU asymmetry —
    // that asymmetry is exactly what silently corrupted deep renders). The
    // file must comfortably exceed the Strahler worst case for MAX_PRIMITIVES
    // (⌈log2 256⌉+1 = 9). Checked at compile time.
    const _: () = assert!(
        MAX_EVAL_REGISTERS >= 9,
        "register file must cover the Strahler worst case (9) for 256 prims",
    );
    const _: () = assert!(
        MAX_POINT_STACK >= 8,
        "point stack must cover realistic scope nesting",
    );
}

/// Pin every limit constant literally. Same rationale as
/// `golden_discriminants`: every cached pipeline binary and pre-allocated
/// Python-side buffer depends on these exact values, so any change is a
/// wire-format break the test should require an explicit edit for.
#[test]
fn golden_limits() {
    // Per-chain caps — bumped in 2026-06-11 one-budget collapse.
    // MAX_PRIMITIVES = 256 is THE user-facing wall of the one-budget model
    // (hardware-real: per-prim fixed-stride tables + the 32-bit per-tile
    // cull mask). It does NOT move.
    assert_eq!(MAX_PRIMITIVES, 256);
    // 128 / 512 → 4096 (2026-06-11, the one-budget collapse): both are
    // sanity bounds aligned to MAX_INSTRUCTIONS — mirror slots ≤ modifiers
    // (the compiler's slot_map memoisation) and every fully-wired modifier
    // emits ≥1 instruction, so neither cap can trip before the instruction
    // wall for a wired scene. Both sit on dynamically-grown flat SSBOs
    // (zero fixed cost) — see the derivation notes in limits.rs.
    assert_eq!(MAX_MIRRORS, 4096);
    assert_eq!(MAX_MODIFIERS, 4096);
    // 512 → 4096 (2026-06-11): the old cap was reachable by LEGAL scenes
    // (~128 leaf subtracts into one base — the duplicated-cutter workflow
    // hit the fail-loud truncation error). 4096 is the next power of two
    // above the repeated-leaf-target bound at the THEN-512 modifier cap
    // (1 + 4 × 512 = 2049) — see the derivation note on
    // `limits::MAX_INSTRUCTIONS`.
    assert_eq!(MAX_INSTRUCTIONS, 4096);
    // 1024 → 16384 (2026-09-22): the TEXT prim packs one rounded polygon per
    // glyph contour; see the derivation note on `limits::MAX_CURVE_VERTS`.
    assert_eq!(MAX_CURVE_VERTS, 16384);
    assert_eq!(MAX_TEXT_ROWS, 12288);
    assert_eq!(MAX_CHAINS, 4096);
    assert_eq!(MAX_SINGLES, 512);
    assert_eq!(MAX_CHAINS_PER_TILE, 256);
    assert_eq!(MAX_SINGLES_PER_TILE, 128);
    assert_eq!(TILE_SIZE_PIXELS, 16);
    assert_eq!(MAX_EVAL_REGISTERS, 16);
    assert_eq!(MAX_POINT_STACK, 16);
    assert_eq!(MAX_BOOL_DEPTH, 32);
}

/// Schema version is the workspace package version (`CARGO_PKG_VERSION`),
/// so this test mostly proves the `env!` macro resolved to a non-empty
/// string. The actual bump-discipline check lives on the Python side
/// (`SchemaParityWhenWheelLoadableTests::test_schema_version_handshake`)
/// where `_EXPECTED_VERSION` is compared to the wheel's published
/// string.
#[test]
fn schema_version_is_workspace_package_version() {
    assert_eq!(SCHEMA_VERSION, env!("CARGO_PKG_VERSION"));
    assert!(
        !SCHEMA_VERSION.is_empty(),
        "SCHEMA_VERSION must not be empty"
    );
    // Format check: workspace version should look like X.Y.Z (semver).
    let dots = SCHEMA_VERSION.chars().filter(|c| *c == '.').count();
    assert!(
        dots >= 2,
        "SCHEMA_VERSION ({SCHEMA_VERSION}) should be semver-shaped (X.Y.Z)",
    );
}

/// Build-time hash format check. ``SCHEMA_BUILD_HASH`` is set by
/// ``build.rs`` from a SHA-256 of the schema source files; this test
/// asserts the emitted string is the right shape (64 lowercase hex
/// chars). The handshake-correctness check — that the addon's
/// ``_EXPECTED_HASH`` matches the wheel's compiled-in value — fires
/// on the Python side at addon load.
#[test]
fn schema_build_hash_is_sha256_hex() {
    assert_eq!(
        SCHEMA_BUILD_HASH.len(),
        64,
        "SCHEMA_BUILD_HASH ({SCHEMA_BUILD_HASH}) should be 64 hex chars (SHA-256)",
    );
    assert!(
        SCHEMA_BUILD_HASH
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
        "SCHEMA_BUILD_HASH ({SCHEMA_BUILD_HASH}) should be lowercase hex",
    );
}

/// Same format check for the wheel-staleness stamp (workspace-wide
/// source hash, see ``build.rs``). Also asserts it DIFFERS from the
/// schema-only hash — identical values would mean the two hashes
/// collapsed to one input set and the staleness stamp no longer covers
/// the gpu/scene/py crates.
#[test]
#[cfg(feature = "native-provenance")]
fn wheel_state_hash_is_sha256_hex_and_distinct() {
    use eas3l_schema::formats::WHEEL_STATE_HASH;
    assert_eq!(
        WHEEL_STATE_HASH.len(),
        64,
        "WHEEL_STATE_HASH ({WHEEL_STATE_HASH}) should be 64 hex chars (SHA-256)",
    );
    assert!(
        WHEEL_STATE_HASH
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
        "WHEEL_STATE_HASH ({WHEEL_STATE_HASH}) should be lowercase hex",
    );
    assert_ne!(
        WHEEL_STATE_HASH, SCHEMA_BUILD_HASH,
        "WHEEL_STATE_HASH must hash a wider input set than SCHEMA_BUILD_HASH",
    );
}

#[test]
fn schema_hash_cli_reports_the_compiled_schema_hash() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_print-hash"))
        .arg("schema")
        .output()
        .expect("run schema hash CLI");
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, SCHEMA_BUILD_HASH.as_bytes());
    assert!(output.stderr.is_empty());
}

#[test]
#[cfg(not(feature = "native-provenance"))]
fn wheel_hash_cli_refuses_without_native_provenance() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_print-hash"))
        .arg("wheel")
        .output()
        .expect("run unqualified wheel hash CLI");
    assert_eq!(output.status.code(), Some(2));
    assert!(
        output.stdout.is_empty(),
        "a default build must not print a placeholder hash"
    );
    let message = String::from_utf8(output.stderr).expect("UTF-8 diagnostic");
    assert!(message.contains("requires --features native-provenance"));
    assert!(message.contains("no whole-workspace hash was computed"));
}

#[test]
#[cfg(feature = "native-provenance")]
fn wheel_hash_cli_reports_the_compiled_workspace_hash() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_print-hash"))
        .arg("wheel")
        .output()
        .expect("run qualified wheel hash CLI");
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        output.stdout,
        eas3l_schema::formats::WHEEL_STATE_HASH.as_bytes()
    );
    assert!(output.stderr.is_empty());
}

/// Golden pins for new IR constants. Pin each NEW
/// constant literally — same A08 discipline as `golden_limits`: a cached
/// pipeline binary and the SceneDelta wire envelope depend on these exact
/// values, so any change is an explicit wire-format edit.
#[test]
fn golden_new_constants() {
    assert_eq!(WG_PRIM_CAP, 256);
    assert_eq!(VOI_GRID_DIM, 64);
    // v2: RawCurveSpline gained the tagged tube/revolve wire payloads.
    // v3: each chain's data record gained the trailing MixField overlay.
    // v4: RawCurveSpline gained the CurveKind::Ngon polygon payload.
    // v5: the Ngon payload gained the per-vertex corner-profile list.
    // v6: the Ngon payload gained the shared corner chamfer smooth.
    // v8: RawModifier gained the polyline-bisect fence_entries list.
    // v9: RawPrim gained the trailing mesh-SDF grid reference (PRIM_MESH).
    // v10: the envelope gained topology-preserving primitive patches.
    // v11 added rigid chain-pose patches. v12 retains both 32-byte table
    // strides, adds O(1) geometry generations, and permits mixed transactions.
    // v13: RawCurveSpline gained the CurveKind::Text multi-contour payload.
    // v14: RawCurveSpline gained the CurveKind::Rail payload.
    // v15: the Rail payload's section gained its line's joints.
    // v16: fixed-size analytic Screw parameters use appended kind6.
    // v20: the Rail payload gained its section's keep-height flag.
    // v21: an extrusion profile lift gained cap_profile and cap_smooth.
    assert_eq!(ESDL_FORMAT_VERSION, 21);
}

/// `PY_EXPORTED_LIMITS` is append-only: the
/// first 13 entries must be byte-identical to the v3 list and the two v4
/// entries follow in order (`SCENE_IR_FORMAT_VERSION` left this table for
/// `PY_EXPORTED_FORMATS` as `ESDL_VERSION` — a version is not a limit). A
/// reorder or a dropped entry breaks the Python `eas3l_native.SCHEMA["LIMITS"]`
/// API.
#[test]
fn py_exported_limits_append_only() {
    let v3_first_13: [(&str, usize); 13] = [
        ("MAX_PRIMITIVES", MAX_PRIMITIVES),
        ("MAX_MIRRORS", MAX_MIRRORS),
        ("MAX_MODIFIERS", MAX_MODIFIERS),
        ("MAX_INSTRUCTIONS", MAX_INSTRUCTIONS),
        ("MAX_CURVE_VERTS", MAX_CURVE_VERTS),
        ("MAX_CHAINS", MAX_CHAINS),
        ("MAX_SINGLES", MAX_SINGLES),
        ("MAX_CHAINS_PER_TILE", MAX_CHAINS_PER_TILE),
        ("MAX_SINGLES_PER_TILE", MAX_SINGLES_PER_TILE),
        ("TILE_SIZE_PIXELS", TILE_SIZE_PIXELS as usize),
        // The register-machine refactor retired MAX_EVAL_STACK_CPU/GPU in favour of the single
        // register-file size + the point-stack depth.
        ("MAX_EVAL_REGISTERS", MAX_EVAL_REGISTERS),
        ("MAX_POINT_STACK", MAX_POINT_STACK),
        ("MAX_BOOL_DEPTH", MAX_BOOL_DEPTH),
    ];
    assert_eq!(PY_EXPORTED_LIMITS.len(), 16);
    assert_eq!(&PY_EXPORTED_LIMITS[..13], &v3_first_13[..]);
    assert_eq!(
        &PY_EXPORTED_LIMITS[13..],
        &[
            ("WG_PRIM_CAP", WG_PRIM_CAP),
            ("VOI_GRID_DIM", VOI_GRID_DIM as usize),
            ("MAX_TEXT_ROWS", MAX_TEXT_ROWS),
        ][..]
    );
}

/// `PY_EXPORTED_FORMATS` is the `eas3l_native.SCHEMA["FORMATS"]` table — the
/// protocol versions Python handshakes against at addon load
/// (`engine/_schema.py` reads `ESDL_VERSION` by name). The table advertises only the current
/// ESDL identity; removed formats are not capabilities.
#[test]
fn py_exported_formats_is_esdl_only() {
    assert_eq!(
        &PY_EXPORTED_FORMATS[..],
        &[("ESDL_VERSION", ESDL_FORMAT_VERSION)][..]
    );
}

#[test]
fn boolean_smooth_to_hard_mapping() {
    use BooleanOp::*;
    assert_eq!(SmoothUnion.to_hard(), Union);
    assert_eq!(SmoothSubtract.to_hard(), Subtract);
    assert_eq!(SmoothIntersect.to_hard(), Intersect);
    assert_eq!(Union.to_hard(), Union);
    assert_eq!(Subtract.to_hard(), Subtract);
    assert_eq!(Intersect.to_hard(), Intersect);
}

#[test]
fn boolean_op_try_from_u32_round_trip() {
    for b in BooleanOp::ALL {
        let v = b as u32;
        assert_eq!(BooleanOp::try_from(v), Ok(b));
    }
    assert_eq!(BooleanOp::try_from(99), Err(()));
}

#[test]
fn primitive_type_try_from_u32_round_trip() {
    for p in PrimitiveType::ALL {
        let v = p as u32;
        assert_eq!(PrimitiveType::try_from(v), Ok(p));
    }
    assert_eq!(PrimitiveType::try_from(99), Err(()));
}

#[test]
fn opcode_try_from_u32_round_trip() {
    for op in Opcode::ALL {
        let v = op as u32;
        assert_eq!(Opcode::try_from(v), Ok(op));
    }
    assert_eq!(Opcode::try_from(99), Err(()));
}

#[test]
fn modifier_type_try_from_u32_round_trip() {
    for m in ModifierType::ALL {
        let v = m as u32;
        assert_eq!(ModifierType::try_from(v), Ok(m));
    }
    assert_eq!(ModifierType::try_from(99), Err(()));
    assert_eq!(ModifierType::try_from(15), Err(()));
}

/// Every limit the GPU shaders consume must appear in the preamble.
/// Locks the emission set to a literal list so adding a new limit
/// constant (without updating `wgsl_preamble`) breaks this test
/// instead of failing silently at shader-compile time.
#[test]
fn wgsl_preamble_emits_every_gpu_limit() {
    let s = eas3l_schema::wgsl_preamble();
    let required = [
        "MAX_PRIMS",
        "MAX_BOOLS",
        "MAX_MIRRORS",
        "MAX_CURVE_VERTS",
        "MAX_INSTRUCTIONS",
        "MAX_CHAINS",
        "MAX_SINGLES",
        "MAX_CHAINS_PER_TILE",
        "MAX_SINGLES_PER_TILE",
        "TILE_SIZE",
    ];
    for name in required {
        assert!(
            s.contains(&format!("const {name}: u32 =")),
            "WGSL preamble missing `const {name}: u32 = ...`; got:\n{s}",
        );
    }
    // C3 register ladder: the register-file consts are PER-RUNG, emitted by
    // `wgsl_register_file_consts` — the shared preamble must NOT declare them
    // (a double const declaration is a WGSL compile error in every composed
    // solid module).
    for name in ["MAX_EVAL_REGISTERS", "MAX_POINT_STACK"] {
        assert!(
            !s.contains(&format!("const {name}:")),
            "WGSL preamble must not emit `{name}` (per-rung const — \
             wgsl_register_file_consts owns it); got:\n{s}",
        );
    }
}

/// C3 register ladder — the per-rung const block. Emits exactly the two
/// scratch-sizing consts, accepts the full [1, cap] range, and refuses
/// (panics) outside it: a rung above the cap would let a GPU file exceed the
/// compiler's fail-loud bound; 0 would declare zero-size WGSL arrays.
#[test]
fn wgsl_register_file_consts_emits_and_bounds() {
    let s = eas3l_schema::wgsl_register_file_consts(4, 4);
    assert!(s.contains("const MAX_EVAL_REGISTERS: u32 = 4u;"), "{s}");
    assert!(s.contains("const MAX_POINT_STACK: u32 = 4u;"), "{s}");
    let s = eas3l_schema::wgsl_register_file_consts(MAX_EVAL_REGISTERS, MAX_POINT_STACK);
    assert!(
        s.contains(&format!(
            "const MAX_EVAL_REGISTERS: u32 = {MAX_EVAL_REGISTERS}u;"
        )),
        "{s}"
    );
    assert!(
        std::panic::catch_unwind(|| eas3l_schema::wgsl_register_file_consts(
            MAX_EVAL_REGISTERS + 1,
            MAX_POINT_STACK
        ))
        .is_err(),
        "a rung above the hard cap must refuse loud"
    );
    assert!(
        std::panic::catch_unwind(|| eas3l_schema::wgsl_register_file_consts(0, 1)).is_err(),
        "a zero-register rung must refuse loud"
    );
}

#[test]
fn wgsl_preamble_contains_every_constant() {
    let s = eas3l_schema::wgsl_preamble_with_profiles(true);
    for p in PrimitiveType::ALL {
        assert!(
            s.contains(&p.wgsl_define()),
            "WGSL preamble missing {}",
            p.wgsl_define(),
        );
    }
    for op in Opcode::ALL {
        assert!(
            s.contains(&op.wgsl_define()),
            "WGSL preamble missing {}",
            op.wgsl_define(),
        );
    }
    for b in BooleanOp::ALL {
        assert!(
            s.contains(&b.wgsl_define()),
            "WGSL preamble missing {}",
            b.wgsl_define(),
        );
    }
    for m in ModifierType::ALL {
        assert!(
            s.contains(&m.wgsl_define()),
            "WGSL preamble missing {}",
            m.wgsl_define(),
        );
    }
    // Microbench gate. False on default builds, true on
    // `--features microbench` — both are valid WGSL `const bool`.
    assert!(
        s.contains("const ENABLE_MICROBENCH: bool ="),
        "WGSL preamble missing ENABLE_MICROBENCH bool",
    );
}

#[test]
fn ordinary_preamble_excludes_profile_program_declarations() {
    let full = eas3l_schema::wgsl_preamble_with_profiles(true);
    let lean = eas3l_schema::wgsl_preamble();
    let profile_defines = [
        PrimitiveType::Profile.wgsl_define(),
        Opcode::ProfileLeaf.wgsl_define(),
        Opcode::ProfileCombine.wgsl_define(),
        Opcode::ProfileLift.wgsl_define(),
    ];
    for definition in &profile_defines {
        assert!(!lean.contains(definition));
    }
    let without_profiles: String = full
        .lines()
        .filter(|line| !profile_defines.iter().any(|definition| line == definition))
        .map(|line| format!("{line}\n"))
        .collect();
    assert_eq!(lean, without_profiles);
    assert_eq!(std::mem::size_of::<InstructionEntry>(), 48);
}

#[test]
fn wgsl_define_round_trip_primitives() {
    for p in PrimitiveType::ALL {
        let d = p.wgsl_define();
        assert!(d.starts_with("const "), "got {}", d);
        assert!(d.contains(": u32 ="), "got {}", d);
        assert!(d.ends_with(&format!("= {}u;", p as u32)), "got {}", d);
    }
}

#[test]
fn wgsl_define_round_trip_opcodes() {
    for op in Opcode::ALL {
        let d = op.wgsl_define();
        assert!(d.starts_with("const "), "got {}", d);
        assert!(d.contains(": u32 ="), "got {}", d);
        assert!(d.ends_with(&format!("= {}u;", op as u32)), "got {}", d);
    }
}

#[test]
fn modifier_type_round_trip() {
    for (i, m) in ModifierType::ALL.iter().enumerate() {
        assert_eq!(i as u32, *m as u32);
    }
    assert_eq!(ModifierType::ALL.len(), ModifierType::COUNT);
    assert_eq!(ModifierType::Boolean.py_name(), "BOOLEAN");
    assert_eq!(ModifierType::Bend.py_name(), "BEND");
}

#[test]
fn boolean_op_round_trip() {
    for (i, b) in BooleanOp::ALL.iter().enumerate() {
        assert_eq!(i as u32, *b as u32);
    }
    assert_eq!(BooleanOp::ALL.len(), BooleanOp::COUNT);
}
