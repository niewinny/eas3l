//! Compiler normal dependencies exclude transport, devices and bindings.

use std::collections::BTreeSet;

#[test]
fn normal_deps_are_the_clean_set() {
    let manifest = include_str!("../Cargo.toml");

    // Parse the `[dependencies]` section (stop at the next `[...]` header).
    let mut in_deps = false;
    let mut deps: BTreeSet<String> = BTreeSet::new();
    for line in manifest.lines() {
        let t = line.trim();
        if t.starts_with('[') {
            in_deps = t == "[dependencies]";
            continue;
        }
        if !in_deps || t.is_empty() || t.starts_with('#') {
            continue;
        }
        // crate name is the token before `=`.
        if let Some((name, _)) = t.split_once('=') {
            deps.insert(name.trim().to_string());
        }
    }

    let allowed: BTreeSet<String> = [
        "eas3l-model",
        "eas3l-schema",
        "eas3l-sdf",
        "nalgebra",
        "rayon",
        "bytemuck",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();

    assert_eq!(
        deps, allowed,
        "compiler dependencies must be exactly geometry and CPU utilities; got {deps:?}"
    );

    // Belt-and-braces: the forbidden crates must not appear ANYWHERE in the
    // manifest's normal deps (they may be transitive of schema/nalgebra, but
    // those crates don't pull them — this guards a direct add).
    assert!(
        !deps.contains("eas3l-esdl"),
        "codec must not be a normal dep"
    );
    assert!(!deps.contains("pyo3"), "pyo3 must not be a normal dep");
    assert!(!deps.contains("wgpu"), "wgpu must not be a normal dep");
    assert!(
        !deps.contains("chis3l-renderer"),
        "renderer must not be a normal dep (would pull wgpu)"
    );
}
