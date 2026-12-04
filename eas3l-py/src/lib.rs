// PyO3's ``create_exception!`` macro expands to code with cfg
// checks (``gil-refs``) that aren't valid features in our build —
// pure cosmetic noise from a generated boilerplate impl, silenced
// at module scope here (matches the same allow on py_evaluator /
// py_gpu / py_mesher).
#![allow(unexpected_cfgs)]

use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3::wrap_pyfunction;

mod py_curve;
mod py_drift_guard;
mod py_esdl_profiles;
mod py_esdl_writer;
#[cfg(test)]
mod py_esdl_writer_tests;
mod py_evaluator;

mod py_authoring;
mod py_lattice;
mod py_mesh_sdf;
mod py_mesher;
mod py_modeling;
mod py_preparation;
mod py_progress;
mod py_sketch_common;
mod py_sketch_compiled;
#[cfg(test)]
mod py_sketch_contract_tests;
mod py_sketch_document;
mod py_sketch_errors;
mod py_sketch_geometry;
mod py_sketch_interaction;
mod py_sketch_module;
mod py_sketch_records;
mod py_sketch_session;
mod py_sketch_solver;
#[cfg(test)]
mod py_sketch_tests;
mod py_sketch_values;
mod py_sources;
mod py_types;

// Custom Python exception type so callers can `except eas3l_native.ArmesherError`
// to recover from internal failures (mutex poisoning, missing scene state,
// GPU init errors, tape-compile panics). It subclasses RuntimeError, so every
// existing `except Exception` handler catches it. Without it, a Rust panic
// crosses the boundary as `pyo3_runtime.PanicException` — a BaseException
// that ESCAPES `except Exception` (it doesn't crash Blender, but no addon
// handler catches it, so e.g. a failed scene submit re-raises on every
// redraw). The panic-prone boundaries (`from_esdl`, `scene_submit_delta`,
// the pipeline builds) therefore wrap their Rust work in
// `catch_unwind` and map panics onto this type.
pyo3::create_exception!(
    eas3l_native,
    ArmesherError,
    pyo3::exceptions::PyRuntimeError
);
// A recoverable semantic refusal for the small resident primitive-patch
// protocol. It remains an ArmesherError subtype for compatibility with broad
// addon handlers, while allowing the delta producer to catch this expected
// race/precondition failure and retry full upserts in the same submit.
pyo3::create_exception!(eas3l_native, PrimitivePatchRejectedError, ArmesherError);
// A validated candidate was refused before accepted scene/flat-buffer
// publication. This is distinct from unexpected renderer/runtime failures.
pyo3::create_exception!(eas3l_native, SceneAdmissionRejectedError, ArmesherError);
// The compute pipeline a submit needs is still compiling on a background
// thread: an expected, transient state (nothing marched, retry later), not a
// failure. Its own type so the draw path tells it apart from real errors by
// class instead of by searching the message for "building".
pyo3::create_exception!(eas3l_native, PipelineBuildingError, ArmesherError);
// WORLD-transform records have their own semantic refusal so Python can retry
// the affected main object as a full upsert without conflating it with
// member-value patch eligibility.
pyo3::create_exception!(
    eas3l_native,
    WorldTransformPatchRejectedError,
    ArmesherError
);

/// Install a process-wide panic hook at module import. Panics in Chisel
/// (PyO3 boundaries aside) mostly happen inside `view_draw` ->
/// a compute submit -> wgpu with the renderer mutex held, but convert-only /
/// no-gpu sessions panic too (e.g. a compile assert under `from_esdl`) —
/// installing in `register`, which every module init runs, rather than at
/// first-GPURenderer construction tags those as well. Without a custom hook
/// the panic message
/// lands on stderr (Rust's default), but Blender's stderr can be hard to
/// find (especially on Windows where the console window may be hidden).
///
/// Our hook chains the original handler (so the default print still fires)
/// and ALSO prefixes the message with a stable `[Chisel.panic]` tag the user
/// can grep for, plus the captured payload + location. This makes "find the
/// original panic that poisoned the mutex" a one-grep job.
fn install_panic_hook_once() {
    use std::sync::Once;
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            // Don't lock anything here — we may be running inside a
            // poisoned mutex's holder thread. Just collect the
            // message + location into a String and eprintln it.
            let msg = info
                .payload()
                .downcast_ref::<&'static str>()
                .copied()
                .or_else(|| info.payload().downcast_ref::<String>().map(|s| s.as_str()))
                .unwrap_or("<non-string panic payload>");
            let loc = info
                .location()
                .map(|l| format!("{}:{}", l.file(), l.line()))
                .unwrap_or_else(|| "<unknown>".to_string());
            let thread = std::thread::current()
                .name()
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("{:?}", std::thread::current().id()));
            eprintln!(
                "[Chisel.panic] thread '{thread}' panicked at {loc}: {msg}\n\
                 [Chisel.panic] Set RUST_BACKTRACE=1 in Blender's environment before \
                 launch for the full backtrace. The wrapped FFI boundaries catch this \
                 and raise eas3l_native.ArmesherError; if it escaped through a held lock \
                 instead, the next .lock() recovers via PoisonError::into_inner — \
                 either way the addon should keep working, but the panic above is \
                 the root cause."
            );
            prev(info);
        }));
    });
}

/// Coerce a `catch_unwind` payload into a printable string for the
/// `ArmesherError` the boundary raises. Most Rust panics carry either a
/// `&'static str` or a `String`; anything else falls back to a fixed note so
/// we still get *some* signal in the exception text.
pub fn panic_payload_to_string(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&'static str>() {
        return (*s).to_string();
    }
    if let Some(s) = payload.downcast_ref::<String>() {
        return s.clone();
    }
    "panic payload of unknown type — run with RUST_BACKTRACE=1 for native stack".to_string()
}

/// What a host module reads of these bindings to add its own classes beside
/// them in one binary: Chisel's renderer takes the same strict records and the
/// same resolved-source handles the kernel half hands to Python.
pub mod host {
    pub use crate::py_sketch_common::from_python;
    pub use crate::py_sources::register as register_sources;
    pub use crate::py_sources::NativeResolvedSource;
}

/// The standalone module: the kernel's surface and the markers of a build
/// without a renderer. A host that links this crate in writes its own entry
/// (see the `embedded` feature).
#[cfg(not(feature = "embedded"))]
#[pymodule]
fn eas3l_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Feature selection is not encoded in the source hash. The Chisel bootstrap
    // checks the compiled marker before importing a native module, so this
    // same-source kernel-only wheel cannot stand in for a renderer-capable one.
    m.add("BUILD_FEATURES", "EAS3L_NATIVE_CPU_ONLY_V1")?;
    m.add("HAS_GPU_RENDERER", false)?;
    // No renderer, so no microbench wiring. Surface the constant as false so
    // callers don't need to special-case this wheel's layout.
    m.add("MICROBENCH_BUILD", false)?;
    register(m)
}

/// Add the kernel's whole Python surface to `m`: every class, function,
/// exception and `SCHEMA`. The standalone module above calls it, and so does a
/// host's own module init. The build markers (`BUILD_FEATURES`,
/// `HAS_GPU_RENDERER`, `MICROBENCH_BUILD`) are the caller's to add.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Tag panics from the module's first import on — see the fn doc (the
    // hook used to be installed lazily by GPURenderer::new, leaving
    // convert-only sessions untagged).
    install_panic_hook_once();
    py_modeling::register(m)?;
    py_authoring::register(m)?;
    py_preparation::register(m)?;
    py_esdl_writer::register(m)?;
    // Complete-prefix compilation and checked CPU evaluation are available in
    // both wheels; a host's GPU renderer implements the same tape ops.
    m.add("HAS_NATIVE_FIELD_ARRAY", true)?;
    m.add("FIELD_ARRAY_API_VERSION", 1u32)?;
    m.add("FIELD_ARRAY_BUILD_FEATURES", "EAS3L_NATIVE_FIELD_ARRAY_V1")?;
    py_sources::register(m)?;
    py_sketch_module::register(m)?;
    m.add("HAS_NATIVE_SKETCH", true)?;
    m.add("SKETCH_API_VERSION", 1u32)?;
    m.add("SKETCH_BUILD_FEATURES", "EAS3L_NATIVE_SKETCH_V1")?;
    m.add_class::<py_evaluator::SDFEvaluator>()?;
    m.add_class::<py_evaluator::FieldUnion>()?;
    m.add_class::<py_mesher::MarchingCubes>()?;
    m.add_class::<py_mesher::DualContouring>()?;
    m.add_class::<py_mesher::AdaptiveDualContouring>()?;
    m.add_function(wrap_pyfunction!(py_mesher::marching_cubes_from_grid, m)?)?;
    m.add_function(wrap_pyfunction!(py_mesher::marching_cubes_chunk, m)?)?;

    m.add_function(wrap_pyfunction!(py_curve::tube_radius_profile, m)?)?;
    m.add_function(wrap_pyfunction!(py_curve::tube_self_blend, m)?)?;
    m.add_function(wrap_pyfunction!(py_curve::rail_reach, m)?)?;
    m.add_function(wrap_pyfunction!(py_curve::rail_section_outline, m)?)?;
    m.add_function(wrap_pyfunction!(py_curve::rail_section_joints, m)?)?;
    m.add_function(wrap_pyfunction!(py_curve::rail_rings, m)?)?;
    m.add_function(wrap_pyfunction!(py_mesh_sdf::bake_mesh_sdf, m)?)?;
    m.add_function(wrap_pyfunction!(py_mesh_sdf::mesh_grid_dims, m)?)?;
    // FFD cage authoring guards — the addon's only way to ask whether a cage
    // edit is about to fold the map (see py_lattice).
    m.add_function(wrap_pyfunction!(py_lattice::lattice_fold_margin, m)?)?;

    m.add_function(wrap_pyfunction!(py_lattice::lattice_drag_clamp, m)?)?;
    m.add_function(wrap_pyfunction!(py_lattice::lattice_cage_probe, m)?)?;
    // Test-only drift guard: the Rust decisions engine/scene_delta re-derives
    // in Python, for tests/test_frame_drift_native.py (see py_drift_guard).
    m.add_function(wrap_pyfunction!(py_drift_guard::_canonical_root, m)?)?;
    m.add_function(wrap_pyfunction!(py_drift_guard::_ordered_object_digest, m)?)?;
    m.add_function(wrap_pyfunction!(
        py_drift_guard::_world_transform_patch_admits,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        py_drift_guard::_primitive_patch_topology,
        m
    )?)?;
    m.add("ArmesherError", m.py().get_type::<ArmesherError>())?;
    m.add(
        "SceneAdmissionRejectedError",
        m.py().get_type::<SceneAdmissionRejectedError>(),
    )?;
    m.add(
        "PrimitivePatchRejectedError",
        m.py().get_type::<PrimitivePatchRejectedError>(),
    )?;
    m.add(
        "PipelineBuildingError",
        m.py().get_type::<PipelineBuildingError>(),
    )?;
    m.add(
        "WorldTransformPatchRejectedError",
        m.py().get_type::<WorldTransformPatchRejectedError>(),
    )?;
    register_schema(m)?;
    Ok(())
}

/// Expose `eas3l_native.SCHEMA` — the single source of truth for cross-
/// language enums and capacity constants. The Python sites that
/// previously declared their own hardcoded copies are deleted; the
/// survivors (`engine/_schema.py` consumers) lazy-import these values
/// and fall back to literals only when the wheel isn't loadable
/// (e.g. in the bpy-stub unit-test harness).
fn register_schema(m: &Bound<'_, PyModule>) -> PyResult<()> {
    use eas3l_schema::{booleans, formats, limits, modifiers, opcodes, primitives};

    let py = m.py();
    let schema = PyDict::new(py);

    let prims = PyDict::new(py);
    for p in primitives::PrimitiveType::ALL {
        prims.set_item(p.py_name(), p as u32)?;
    }
    schema.set_item("PRIMITIVE_TYPES", prims)?;

    let ops = PyDict::new(py);
    for op in opcodes::Opcode::ALL {
        ops.set_item(op.py_name(), op as u32)?;
    }
    schema.set_item("OPCODES", ops)?;

    // Boolean operation kinds — the in-modifier op selector.
    let bool_ops = PyDict::new(py);
    for op in booleans::BooleanOp::ALL {
        bool_ops.set_item(op.py_name(), op as u32)?;
    }
    schema.set_item("BOOLEAN_OPS", bool_ops)?;

    // Modifier slot kinds — distinct from BOOLEAN_OPS (the op selector
    // *inside* a Boolean modifier). Python consumers read these to know
    // which slot kind a modifier dict carries (1=Mirror, 2=Solidify, etc.).
    let mod_kinds = PyDict::new(py);
    for m in modifiers::ModifierType::ALL {
        mod_kinds.set_item(m.py_name(), m as u32)?;
    }
    schema.set_item("MODIFIER_TYPES", mod_kinds)?;

    // Capacities — the canonical export table in `eas3l_schema::limits`
    // (`engine/_schema.py` mirrors this dict, no literal fallback).
    let lim = PyDict::new(py);
    for (name, value) in limits::PY_EXPORTED_LIMITS {
        lim.set_item(name, value)?;
    }
    schema.set_item("LIMITS", lim)?;

    // Protocol versions — `SCHEMA["FORMATS"]["ESDL_VERSION"]` is the
    // SceneIR/SceneDelta wire-layout version the decoder accepts;
    // `engine/_schema.py` cross-checks the Python packer's copy against it
    // at addon load. Separate from LIMITS: a version is not a capacity.
    let fmts = PyDict::new(py);
    for (name, value) in formats::PY_EXPORTED_FORMATS {
        fmts.set_item(name, value)?;
    }
    schema.set_item("FORMATS", fmts)?;

    // Shared numeric thresholds whose Python mirrors the native tier checks
    // (`engine/scene_delta/prim_patches.py`'s hard-blend test on the wire f32,
    // `properties/primitive_props/tables.py`'s Lathe full turn). An f32
    // constant arrives as its exact widened value.
    let thresholds = PyDict::new(py);
    thresholds.set_item("HARD_BLEND_FLOOR", f64::from(booleans::HARD_BLEND_FLOOR))?;
    thresholds.set_item("HARD_BLEND_FLOOR_F64", booleans::HARD_BLEND_FLOOR_F64)?;
    thresholds.set_item(
        "REVOLVE_FULL_TURN",
        f64::from(primitives::REVOLVE_FULL_TURN),
    )?;
    thresholds.set_item("REVOLVE_FULL_TURN_F64", primitives::REVOLVE_FULL_TURN_F64)?;
    schema.set_item("THRESHOLDS", thresholds)?;

    // Wire-format version handshake. ``SCHEMA_VERSION`` is the
    // human-readable semver for release identification (shown in
    // Blender's extension manager). ``SCHEMA_BUILD_HASH`` is the
    // strict identity used by the addon ↔ wheel load-time check —
    // a SHA-256 of the schema source files computed by
    // ``schema/build.rs`` at compile time. The addon
    // stores its expected hash in ``engine/_build_hash.py``
    // (regenerated by ``scripts/build_wheels.sh``); a mismatch
    // means the loaded wheel was built from different schema
    // source than the addon expects.
    schema.set_item("VERSION", formats::SCHEMA_VERSION)?;
    schema.set_item("BUILD_HASH", formats::SCHEMA_BUILD_HASH)?;
    // Wheel-staleness stamp: hash of EVERY workspace crate's source
    // (not just the schema crate), checked against the addon's pinned
    // ``engine/_wheel_state.py``. Catches a wheel built from older
    // gpu/scene/py source that BUILD_HASH (wire-format-only) lets
    // through — the gap behind a stale-wheel
    // move-patch bug on macOS.
    schema.set_item("WHEEL_STATE_HASH", formats::WHEEL_STATE_HASH)?;

    m.add("SCHEMA", schema)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn armesher_error_constructs() {
        pyo3::Python::initialize();
        Python::attach(|_py| {
            let _e = ArmesherError::new_err("test");
            let _patch = PrimitivePatchRejectedError::new_err("test patch rejection");
            let _world =
                WorldTransformPatchRejectedError::new_err("test WORLD-transform rejection");
        });
    }
}
