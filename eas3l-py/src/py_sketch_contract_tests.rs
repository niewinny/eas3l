//! Run the migrated public contracts through real PyO3 methods before packaging.
use pyo3::prelude::*;
use std::ffi::CString;

#[test]
fn public_sketch_contracts_execute_the_actual_native_kernel() {
    Python::attach(|py| {
        let module = PyModule::new(py, "eas3l_native").unwrap();
        crate::register(&module).unwrap();
        module
            .add("__file__", "<embedded Rust sketch contract module>")
            .unwrap();
        let sys = py.import("sys").unwrap();
        sys.getattr("modules")
            .unwrap()
            .set_item("eas3l_native", &module)
            .unwrap();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        sys.getattr("path")
            .unwrap()
            .call_method1("insert", (0, root.to_str().unwrap()))
            .unwrap();
        let source = CString::new(
            r#"
import unittest
suite = unittest.defaultTestLoader.loadTestsFromNames((
    'tests.test_easel_geometry', 'tests.test_easel_sources',
    'tests.test_easel_constraints', 'tests.test_easel_solver_contracts',
    'tests.test_easel_interaction', 'tests.test_easel_workflow',
    'tests.test_easel_rust2d',
))
result = unittest.TextTestRunner(verbosity=2).run(suite)
assert result.wasSuccessful(), 'native sketch public contract regressions'
assert not result.skipped, 'native sketch contracts must not skip'
print('EASEL_NATIVE_SKETCH_CONTRACTS: PASS', result.testsRun, flush=True)
"#,
        )
        .unwrap();
        py.run(&source, None, None).unwrap();
    });
}
