//! Run the host-transport contract against the bindings without a GPU runtime.
use pyo3::prelude::*;
use std::ffi::CString;

#[test]
fn raw_esdl_writer_preserves_the_host_wire_contract() {
    Python::initialize();
    Python::attach(|py| {
        let module = PyModule::new(py, "eas3l_native").unwrap();
        crate::register(&module).unwrap();
        module
            .add("__file__", "<embedded Rust ESDL writer contract>")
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
        py.run(&CString::new(r#"
import unittest
suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_easel_esdl_writer_native')
result = unittest.TextTestRunner(verbosity=2).run(suite)
assert result.testsRun > 10, result.testsRun
assert result.wasSuccessful() and not result.skipped, (result.failures, result.errors, result.skipped)
print('ESDL_NATIVE_WRITER_CONTRACTS: PASS', result.testsRun, flush=True)
"#).unwrap(), None, None).unwrap();
    });
}
