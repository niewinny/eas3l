use super::*;

#[test]
fn row_extraction_reads_an_array_stored_by_columns_by_its_elements() {
    Python::attach(|py| {
        let rows = vec![vec![1.0, 2.0, 3.0, 4.0], vec![5.0, 6.0, 7.0, 8.0]];
        let columns = py
            .import("numpy")
            .unwrap()
            .call_method1("asfortranarray", (rows,))
            .unwrap();
        let dict = PyDict::new(py);
        dict.set_item("curve_faces", columns).unwrap();
        assert_eq!(
            extract_curve_faces(&dict).unwrap().unwrap(),
            vec![[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
        );
    });
}

#[test]
fn compiled_field_frames_have_explicit_copy_provenance_without_legacy_fold_flags() {
    Python::attach(|py| {
        let mut scope = ScopeEntry {
            kind: ScopeKind::FieldFrame {
                modifier_index: 5,
                copy_index: 2,
            },
            origin: [1.0, 2.0, 3.0],
            axis_x: [1.0, 0.0, 0.0],
            axis_y: [0.0, 1.0, 0.0],
            axis_z: [0.0, 0.0, 1.0],
            flags: 0,
            flip_flags: 0,
            blend_radius: 0.0,
            array_smooth: 0.0,
            pad5: 0,
        };
        let frame = scope_to_pydict(py, &scope).unwrap();
        assert!(frame
            .get_item("is_field_frame")
            .unwrap()
            .unwrap()
            .extract::<bool>()
            .unwrap());
        assert_eq!(
            frame
                .get_item("modifier_index")
                .unwrap()
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            5
        );
        assert_eq!(
            frame
                .get_item("copy_index")
                .unwrap()
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            2
        );
        for flag in ["is_array", "is_circle_array", "is_deform", "is_bisect"] {
            assert!(!frame
                .get_item(flag)
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap());
        }
        scope.kind = ScopeKind::Array;
        let legacy = scope_to_pydict(py, &scope).unwrap();
        assert!(legacy
            .get_item("is_array")
            .unwrap()
            .unwrap()
            .extract::<bool>()
            .unwrap());
        for key in ["is_field_frame", "modifier_index", "copy_index"] {
            assert!(legacy.get_item(key).unwrap().is_none());
        }
    });
}

fn checked_test_primitives(py: Python<'_>, count: usize) -> Bound<'_, PyList> {
    let list = PyList::empty(py);
    for _ in 0..count {
        let p = PyDict::new(py);
        p.set_item("type", eas3l_schema::primitives::PRIM_SPHERE)
            .unwrap();
        p.set_item(
            "inv_matrix",
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        )
        .unwrap();
        p.set_item("half_extents", [1.0; 3]).unwrap();
        list.append(p).unwrap();
    }
    list
}

fn checked_test_instruction(py: Python<'_>, op: u32) -> Bound<'_, PyDict> {
    let row = PyDict::new(py);
    row.set_item("type", op).unwrap();
    row
}

#[test]
fn blend_midpoint_python_query_returns_two_float64_columns_and_classified_errors() {
    use eas3l_schema::booleans::BOOL_OP_SMOOTH_UNION;
    use eas3l_schema::opcodes::{OP_BOOLEAN, OP_EVAL_PRIM};
    Python::attach(|py| {
        let prims = checked_test_primitives(py, 2);
        prims
            .get_item(1)
            .unwrap()
            .cast::<PyDict>()
            .unwrap()
            .set_item(
                "inv_matrix",
                [
                    [1.0, 0.0, 0.0, -1.2],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            )
            .unwrap();
        let first = checked_test_instruction(py, OP_EVAL_PRIM);
        first.set_item("idx", 0).unwrap();
        first.set_item("dst", 3).unwrap();
        let second = checked_test_instruction(py, OP_EVAL_PRIM);
        second.set_item("idx", 1).unwrap();
        second.set_item("dst", 7).unwrap();
        let join = checked_test_instruction(py, OP_BOOLEAN);
        join.set_item("idx", BOOL_OP_SMOOTH_UNION).unwrap();
        join.set_item("blend", 0.4).unwrap();
        join.set_item("dst", 5).unwrap();
        join.set_item("src_a", 3).unwrap();
        join.set_item("src_b", 7).unwrap();
        let tape = PyList::new(py, [&first, &second, &join]).unwrap();
        let evaluator = py
            .get_type::<SDFEvaluator>()
            .call1((&prims, &tape))
            .unwrap();
        let points = PyArray2::from_vec2(py, &[vec![0.6, 0.8, 0.0], vec![0.9, 0.8, 0.0]]).unwrap();
        let values = evaluator
            .call_method1("evaluate_blend_midpoint", (&points,))
            .unwrap();
        let values = values.cast::<PyArray2<f64>>().unwrap();
        assert_eq!(values.shape(), &[2, 2]);
        let rows = values.readonly();
        let rows = rows.as_slice().unwrap();
        assert!(rows[1].abs() < 1e-12);
        assert!(rows[3] > 0.0);
        let exact = evaluator
            .call_method1("evaluate_exact", (&points,))
            .unwrap();
        let exact = exact.cast::<PyArray1<f64>>().unwrap().readonly();
        assert_eq!(rows[0], exact.as_slice().unwrap()[0]);
        let standalone = py
            .get_type::<SDFEvaluator>()
            .call1((&prims, PyList::new(py, [&first]).unwrap()))
            .unwrap();
        let issue = standalone
            .call_method1("evaluate_blend_midpoint", (&points,))
            .unwrap_err();
        assert_checked_py_error(py, issue, "UNSUPPORTED_TAPE");
    });
}

#[test]
fn profile_dictionary_constructor_misuse_is_recoverable_without_legacy_fallback() {
    use eas3l_schema::opcodes::{OP_PROFILE_COMBINE, OP_PROFILE_LEAF, OP_PROFILE_LIFT};
    Python::attach(|py| {
        let prims = checked_test_primitives(py, 1);
        for opcode in [OP_PROFILE_LEAF, OP_PROFILE_COMBINE, OP_PROFILE_LIFT] {
            let row = checked_test_instruction(py, opcode);
            let tape = PyList::new(py, [&row]).unwrap();
            // Omitted scope tables must not discard the explicit program.
            let issue = py
                .get_type::<SDFEvaluator>()
                .call1((&prims, &tape))
                .unwrap_err();
            assert_checked_py_error(py, issue, "INVALID_TAPE");
        }
        prims
            .get_item(0)
            .unwrap()
            .cast::<PyDict>()
            .unwrap()
            .set_item("type", eas3l_schema::primitives::PRIM_PROFILE)
            .unwrap();
        let issue = py
            .get_type::<SDFEvaluator>()
            .call1((&prims, PyList::empty(py)))
            .unwrap_err();
        assert_checked_py_error(py, issue, "PROFILE_SOURCE_REQUIRED");
    });
}

#[test]
fn malformed_new_opcode_cannot_hide_an_explicit_tape_behind_omitted_mirrors() {
    use eas3l_schema::opcodes::*;
    Python::attach(|py| {
        let prims = checked_test_primitives(py, 1);
        for opcode in [
            OP_FRAME_ENTER,
            OP_SMOOTH_UNION_N,
            OP_FRAME_EXIT,
            OP_PROFILE_LEAF,
            OP_PROFILE_COMBINE,
            OP_PROFILE_LIFT,
        ] {
            let row = checked_test_instruction(py, opcode);
            row.set_item("type", f64::from(opcode)).unwrap();
            let tape = PyList::new(py, [&row]).unwrap();
            let issue = py
                .get_type::<SDFEvaluator>()
                .call1((&prims, &tape))
                .unwrap_err();
            assert_checked_py_error(py, issue, "INVALID_TAPE");
        }
    });
}

fn assert_checked_py_error(py: Python<'_>, issue: PyErr, code: &str) {
    assert!(issue.is_instance_of::<PyValueError>(py), "{issue}");
    assert_eq!(
        issue
            .value(py)
            .getattr("code")
            .unwrap()
            .extract::<String>()
            .unwrap(),
        code
    );
}

#[test]
fn checked_instruction_native_constructor_retains_unsigned_selectors_and_query_arrays() {
    use eas3l_schema::opcodes::{OP_EVAL_PRIM, OP_SMOOTH_UNION_N};
    Python::attach(|py| {
        let prims = checked_test_primitives(py, 16);
        for high_word in [0xfedc_ba98_u32 as i64, 0xfedc_ba98_u32 as i32 as i64] {
            let tape = PyList::empty(py);
            for n in 0..16 {
                let row = checked_test_instruction(py, OP_EVAL_PRIM);
                row.set_item("idx", n).unwrap();
                row.set_item("dst", n).unwrap();
                tape.append(row).unwrap();
            }
            let n = checked_test_instruction(py, OP_SMOOTH_UNION_N);
            n.set_item("idx", 16).unwrap();
            n.set_item("blend", 0.25).unwrap();
            n.set_item("_pad0", 0x7654_3210_u32).unwrap();
            n.set_item("_pad1", high_word).unwrap();
            n.set_item("dst", 15).unwrap();
            tape.append(n).unwrap();
            // No mirrors are needed by an N-only tape. This must not select
            // the historical no-instruction fallback when the table is None.
            let value = py
                .get_type::<SDFEvaluator>()
                .call1((&prims, &tape))
                .unwrap();
            assert_eq!(
                value
                    .call_method1("evaluate_single", ([0.0; 3],))
                    .unwrap()
                    .extract::<f64>()
                    .unwrap(),
                -1.1171875
            );
            let points = PyArray2::from_vec2(py, &[vec![0.0; 3], vec![3.0, 0.0, 0.0]]).unwrap();
            let result = value.call_method1("evaluate_exact", (&points,)).unwrap();
            let result: numpy::PyReadonlyArray1<'_, f64> = result.extract().unwrap();
            assert_eq!(result.as_slice().unwrap(), &[-1.1171875, 1.8828125]);
        }
    });
}

#[test]
fn checked_instruction_native_boundary_rejects_missing_slots_bool_and_bad_registers() {
    use eas3l_schema::opcodes::{OP_EVAL_PRIM, OP_FRAME_ENTER, OP_FRAME_EXIT, OP_SMOOTH_UNION_N};
    Python::attach(|py| {
        let prims = checked_test_primitives(py, 1);
        let tape = PyList::empty(py);
        let enter = checked_test_instruction(py, OP_FRAME_ENTER);
        enter.set_item("_pad0", 2).unwrap();
        let eval = checked_test_instruction(py, OP_EVAL_PRIM);
        let exit = checked_test_instruction(py, OP_FRAME_EXIT);
        exit.set_item("_pad0", 2).unwrap();
        for row in [&enter, &eval, &exit] {
            tape.append(row).unwrap();
        }
        let error = py
            .get_type::<SDFEvaluator>()
            .call1((&prims, &tape))
            .unwrap_err();
        assert_checked_py_error(py, error, "INVALID_TAPE");
        let n = checked_test_instruction(py, OP_SMOOTH_UNION_N);
        n.set_item("idx", 1).unwrap();
        let tape = PyList::new(py, [&eval, &n]).unwrap();
        eval.set_item("dst", true).unwrap();
        assert_checked_py_error(
            py,
            py.get_type::<SDFEvaluator>()
                .call1((&prims, &tape))
                .unwrap_err(),
            "INVALID_TAPE",
        );
        eval.set_item("dst", 16).unwrap();
        assert_checked_py_error(
            py,
            py.get_type::<SDFEvaluator>()
                .call1((&prims, &tape))
                .unwrap_err(),
            "INVALID_TAPE",
        );
        eval.set_item("dst", 0).unwrap();
        eval.set_item("type", "0").unwrap();
        assert_checked_py_error(
            py,
            py.get_type::<SDFEvaluator>()
                .call1((&prims, &tape))
                .unwrap_err(),
            "INVALID_TAPE",
        );
        eval.set_item("type", OP_EVAL_PRIM).unwrap();
        n.set_item("blend", "0.25").unwrap();
        assert_checked_py_error(
            py,
            py.get_type::<SDFEvaluator>()
                .call1((&prims, &tape))
                .unwrap_err(),
            "INVALID_TAPE",
        );
    });
}

#[test]
fn checked_instruction_query_underflow_is_python_value_error_not_panic_or_sentinel() {
    use eas3l_schema::opcodes::{OP_EVAL_PRIM, OP_FRAME_ENTER, OP_FRAME_EXIT, OP_TWIST};
    Python::attach(|py| {
        let prims = checked_test_primitives(py, 1);
        let slots = PyList::empty(py);
        for is_twist in [false, true] {
            let row = PyDict::new(py);
            row.set_item("origin", [0.0; 3]).unwrap();
            row.set_item("axis_x", [1.0, 0.0, 0.0]).unwrap();
            row.set_item("axis_y", [0.0, 1.0, 0.0]).unwrap();
            row.set_item("axis_z", [0.0, 0.0, 1.0]).unwrap();
            if is_twist {
                row.set_item("blend_radius", 1.0e300).unwrap();
                row.set_item("flags", 2).unwrap();
            }
            slots.append(row).unwrap();
        }
        let tape = PyList::empty(py);
        let enter = checked_test_instruction(py, OP_FRAME_ENTER);
        enter.set_item("_pad0", 4).unwrap();
        tape.append(enter).unwrap();
        for _ in 0..2 {
            let twist = checked_test_instruction(py, OP_TWIST);
            twist.set_item("idx", 1).unwrap();
            tape.append(twist).unwrap();
        }
        tape.append(checked_test_instruction(py, OP_EVAL_PRIM))
            .unwrap();
        let exit = checked_test_instruction(py, OP_FRAME_EXIT);
        exit.set_item("_pad0", 4).unwrap();
        tape.append(exit).unwrap();
        let value = py
            .get_type::<SDFEvaluator>()
            .call1((&prims, &tape, &slots))
            .unwrap();
        let issue = value
            .call_method1("evaluate_single", ([1.0, 0.0, 0.0],))
            .unwrap_err();
        assert_checked_py_error(py, issue, "UNREPRESENTABLE_TAPE_QUERY");
        let points = PyArray2::from_vec2(py, &[vec![1.0, 0.0, 0.0]]).unwrap();
        for method in ["evaluate", "evaluate_exact", "gradient"] {
            let issue = value.call_method1(method, (&points,)).unwrap_err();
            assert_checked_py_error(py, issue, "UNREPRESENTABLE_TAPE_QUERY");
        }
    });
}
fn mesh_scene_bytes() -> Vec<u8> {
    use eas3l_kernel::model::{ChainKind, ObjectId, RawChainDelta, RawPrim, SceneDelta};
    let raw = RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(1),
        kind: ChainKind::Standalone,
        content_hash: 1,
        prims: vec![RawPrim {
            obj: ObjectId(1),
            world_matrix: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            bbox_center: [0.0; 3],
            prim_type: eas3l_schema::primitives::PRIM_MESH,
            rounding: 0.0,
            profile: 0.0,
            chamfer_smooth: 0.0,
            shape_param: 0.0,
            bevel: 0.0,
            bevel_profile: 0.0,
            bevel_chamfer_smooth: 0.0,
            half_extents: [1.0; 3],
            min_scale_unused: 0.0,
            curve_cyclic: false,
            curve_vert_start: 0,
            curve_vert_count: 0,
            taper: 0.0,
            material_color: [0.5; 3],
            material_blend: 1.0,
            material_mix: 0.0,
            curve_plane_matrix: None,
            grid: eas3l_kernel::model::MeshGridRef {
                hash: 17,
                dims: [2; 3],
                origin: [-1.0; 3],
                spacing: 1.0,
            },
        }],
        modifiers: Vec::new(),
        modifier_ranges: Vec::new(),
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        object_names: vec![ObjectId(1)],
        mix: None,
    };
    let delta = SceneDelta {
        dirty: vec![raw],
        removed: Vec::new(),
        full_resync: true,
    };
    let bytes = eas3l_kernel::esdl::encode_scene_delta_envelope(&delta, &[]);
    assert_eq!(&bytes[..4], b"ESDL");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 21);
    bytes
}

#[test]
fn esdl_empty_profile_reply_has_no_bounds_and_keeps_the_empty_field_contract() {
    use eas3l_model::profile::{
        ProfileInstruction, ProfileLift, ProfileOp, ProfileProgramV1, RawProfileSource,
    };
    let mut scene = eas3l_kernel::esdl::decode_scene_delta(&mesh_scene_bytes()).unwrap();
    let chain = &mut scene.dirty[0];
    chain.prims[0].prim_type = eas3l_schema::primitives::PRIM_PROFILE;
    chain.prims[0].grid = Default::default();
    chain.profile_sources.push(RawProfileSource {
        prim_index: 0,
        units_to_model: 1.0,
        lift: ProfileLift::Extrusion {
            depth: 2.0,
            offset: 0.0,
            cap_rounding: 0.0,
            cap_profile: 0,
            cap_smooth: 0.0,
        },
        program: ProfileProgramV1::new(
            "model",
            vec![ProfileInstruction {
                id: "empty".into(),
                source_ids: vec!["selected-empty".into()],
                op: ProfileOp::Boundary {
                    loops: vec![],
                    operation_id: "empty".into(),
                },
            }],
            0,
            "empty",
        ),
    });
    let blob = eas3l_kernel::esdl::encode_scene_delta(&scene);
    Python::attach(|py| {
        let blob = pyo3::types::PyBytes::new(py, &blob);
        let reply = py
            .get_type::<SDFEvaluator>()
            .call_method1("from_esdl", (&blob,))
            .unwrap();
        let reply = reply.cast::<pyo3::types::PyTuple>().unwrap();
        assert_eq!(reply.len(), 4);
        assert!(reply.get_item(1).unwrap().is_none());
        assert!(reply.get_item(2).unwrap().is_none());
        assert!(reply
            .get_item(3)
            .unwrap()
            .cast::<PyList>()
            .unwrap()
            .is_empty());
        let field = reply.get_item(0).unwrap();
        assert_eq!(
            field
                .call_method1("evaluate_single", ([f64::MAX, 0.0, 0.0],))
                .unwrap()
                .extract::<f64>()
                .unwrap(),
            f64::INFINITY
        );
        let issue = field
            .call_method1("evaluate_single", ([f64::NAN, 0.0, 0.0],))
            .unwrap_err();
        assert_checked_py_error(py, issue, "UNREPRESENTABLE_TAPE_QUERY");
    });
}

#[test]
fn numpy_mesh_payloads_reach_shared_cpu_compiler_with_existing_categories() {
    Python::attach(|py| {
        let bytes = mesh_scene_bytes();
        let grids = PyDict::new(py);
        grids
            .set_item(17, PyArray1::from_vec(py, vec![3.0f32; 8]))
            .unwrap();
        let (evaluator, _, _, _) =
            SDFEvaluator::from_esdl(py, &bytes, None, None, false, Some(&grids), false)
                .expect("borrowed NumPy payload compiles while detached");
        assert_eq!(evaluator.evaluate_single(py, [0.0; 3]).unwrap(), 3.0);
        grids
            .set_item(17, PyArray1::from_vec(py, vec![3.0f32; 7]))
            .unwrap();
        let error = SDFEvaluator::from_esdl(py, &bytes, None, None, false, Some(&grids), false)
            .err()
            .unwrap();
        assert!(error.is_instance_of::<PyValueError>(py));
        assert!(error.value(py).to_string().contains("has 7 values"));
        grids
            .set_item(17, PyArray1::from_vec(py, vec![3.0f64; 8]))
            .unwrap();
        let error = SDFEvaluator::from_esdl(py, &bytes, None, None, false, Some(&grids), false)
            .err()
            .unwrap();
        assert!(error.is_instance_of::<PyValueError>(py));
        assert!(error.value(py).to_string().contains("float32 array"));
    });
}

#[test]
fn esdl_constructor_preserves_selection_overrides_and_array_stripping_keywords() {
    Python::attach(|py| {
        let bytes = mesh_scene_bytes();
        let grids = PyDict::new(py);
        grids
            .set_item(17, PyArray1::from_vec(py, vec![3.0f32; 8]))
            .unwrap();
        let overrides = PyList::empty(py);
        let (selected, min, max, scopes) = SDFEvaluator::from_esdl(
            py,
            &bytes,
            Some(1),
            Some(&overrides),
            true,
            Some(&grids),
            false,
        )
        .unwrap();
        let (reference, expected_min, expected_max, expected_scopes) =
            SDFEvaluator::from_esdl(py, &bytes, None, None, false, Some(&grids), false).unwrap();
        assert_eq!(min, expected_min);
        assert_eq!(max, expected_max);
        assert_eq!(scopes.len(), expected_scopes.len());
        assert_eq!(
            selected.evaluate_single(py, [0.0; 3]).unwrap(),
            reference.evaluate_single(py, [0.0; 3]).unwrap()
        );
    });
}

#[test]
fn registered_python_surface_has_only_the_canonical_constructor() {
    Python::attach(|py| {
        let class = py.get_type::<SDFEvaluator>();
        assert!(!class.hasattr("from_csdl").unwrap());
        let grids = PyDict::new(py);
        grids
            .set_item(17, PyArray1::from_vec(py, vec![3.0f32; 8]))
            .unwrap();
        let kwargs = PyDict::new(py);
        kwargs.set_item("base_id", 1).unwrap();
        kwargs.set_item("curve_data", PyList::empty(py)).unwrap();
        kwargs.set_item("strip_arrays", true).unwrap();
        kwargs.set_item("mesh_grids", grids).unwrap();
        let packet = pyo3::types::PyBytes::new(py, &mesh_scene_bytes());
        let result = class
            .call_method("from_esdl", (&packet,), Some(&kwargs))
            .unwrap();
        let instance = result.get_item(0).unwrap();
        assert!(instance.get_type().is(&class));
        assert_eq!(
            instance
                .call_method1("evaluate_single", ([0.0f64; 3],))
                .unwrap()
                .extract::<f64>()
                .unwrap(),
            3.0
        );
    });
}

#[test]
fn python_rejects_old_magic_and_wrong_versions_before_numpy_extraction() {
    Python::attach(|py| {
        let class = py.get_type::<SDFEvaluator>();
        let grids = PyDict::new(py);
        grids.set_item(17, "not a NumPy array").unwrap();
        let kwargs = PyDict::new(py);
        kwargs.set_item("mesh_grids", grids).unwrap();
        for (magic, version) in [
            (b"CSDL", 17u32),
            (b"CSDL", 19),
            (b"ESDL", 17),
            (b"ESDL", 18),
            (b"ESDL", 19),
            (b"ESDL", 20),
            (b"ESDL", 22),
        ] {
            let mut bytes = mesh_scene_bytes();
            bytes[..4].copy_from_slice(magic);
            bytes[4..8].copy_from_slice(&version.to_le_bytes());
            let bytes = pyo3::types::PyBytes::new(py, &bytes);
            let error = class
                .call_method("from_esdl", (&bytes,), Some(&kwargs))
                .unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
            let message = error.value(py).to_string();
            assert!(message.starts_with("from_esdl: decode failed:"));
            assert!(message.contains(if magic == b"ESDL" {
                "format_version"
            } else {
                "bad magic"
            }));
        }
    });
}

#[test]
fn shared_cpu_input_failures_remain_python_value_errors() {
    Python::attach(|py| {
        for error in [
            CpuCompileError::EmptyDelta,
            CpuCompileError::MissingGrid {
                prim_index: 0,
                hash: 17,
            },
            CpuCompileError::GridLength {
                hash: 17,
                dims: [2; 3],
                actual: 7,
                expected: 8,
            },
        ] {
            let message = error.to_string();
            let error = cpu_error_to_py(error);
            assert!(error.is_instance_of::<PyValueError>(py));
            assert_eq!(error.value(py).to_string(), message);
        }
    });
}

#[test]
fn shared_cpu_geometry_and_capacity_failures_remain_native_errors() {
    Python::attach(|py| {
        for error in [
            CpuCompileError::InvalidProfile("unsupported contact".to_owned()),
            CpuCompileError::Truncated(ObjectId(7)),
            CpuCompileError::BuildPanic("point-stack overflow".to_owned()),
        ] {
            let message = error.to_string();
            let error = cpu_error_to_py(error);
            assert!(error.is_instance_of::<crate::ArmesherError>(py));
            assert_eq!(error.value(py).to_string(), message);
        }
    });
}

#[test]
fn transport_decode_failures_preserve_python_value_error_and_message() {
    Python::attach(|py| {
        let error = SDFEvaluator::from_esdl(py, b"bad", None, None, false, None, false)
            .err()
            .expect("malformed ESDL fails through the IO adapter");
        assert!(error.is_instance_of::<PyValueError>(py));
        assert_eq!(
            error.value(py).to_string(),
            "from_esdl: decode failed: SceneDelta blob too short for header",
        );
    });
}

#[test]
fn esdl_wrapped_compilation_errors_preserve_python_categories_and_messages() {
    Python::attach(|py| {
        for (error, is_native) in [
            (CpuCompileError::EmptyDelta, false),
            (
                CpuCompileError::MissingGrid {
                    prim_index: 0,
                    hash: 17,
                },
                false,
            ),
            (
                CpuCompileError::InvalidProfile("unsupported contact".to_owned()),
                true,
            ),
            (
                CpuCompileError::Capacity("row budget exceeded".to_owned()),
                true,
            ),
            (
                CpuCompileError::BuildPanic("point-stack overflow".to_owned()),
                true,
            ),
        ] {
            let message = error.to_string();
            let error = cpu_esdl_error_to_py(CpuEsdlError::Compile(error));
            if is_native {
                assert!(error.is_instance_of::<crate::ArmesherError>(py));
            } else {
                assert!(error.is_instance_of::<PyValueError>(py));
            }
            assert_eq!(error.value(py).to_string(), message);
        }
    });
}
