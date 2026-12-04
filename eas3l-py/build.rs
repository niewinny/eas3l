/// Embed the resolved Python's lib dir as an rpath when tests link a
/// real libpython.
///
/// `cargo test` links libpython (the default-on `test-runtime` feature
/// -> `pyo3/auto-initialize`), and on macOS the interpreter's
/// dylib/framework lives outside the default dyld search path — without
/// an LC_RPATH the test binary aborts at load with "Library not loaded:
/// @rpath/...". Linux distro pythons sit on the default search path, so
/// the extra rpath is harmless there.
///
/// Gating on `test-runtime` keeps the host-machine absolute path out of
/// the wheel: maturin builds with `no-default-features` +
/// `pyo3/extension-module` (no libpython linkage at all — see
/// pyproject.toml), so this emits nothing there.
fn main() {
    if std::env::var_os("CARGO_FEATURE_TEST_RUNTIME").is_none() {
        return;
    }
    if let Some(lib_dir) = pyo3_build_config::get().lib_dir() {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
    }
}
