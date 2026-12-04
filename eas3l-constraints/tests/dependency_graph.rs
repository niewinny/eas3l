//! The crate reaches nalgebra and std only, and nothing below the sketch reaches it.
use std::collections::{BTreeMap, BTreeSet};

/// Everything the numerical core must never link, directly or transitively.
const FORBIDDEN: &[&str] = &[
    "chis3l-py",
    "chis3l-renderer",
    "eas3l-compile",
    "eas3l-esdl",
    "eas3l-wgsl",
    "eas3l-kernel",
    "eas3l-meshing",
    "eas3l-model",
    "eas3l-py",
    "eas3l-schema",
    "eas3l-sdf",
    "eas3l-sketch",
    "naga",
    "numpy",
    "pyo3",
    "pythonize",
    "serde",
    "wgpu",
];

fn section<'a>(manifest: &'a str, header: &str) -> Vec<&'a str> {
    let mut inside = false;
    let mut names = vec![];
    for line in manifest.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            inside = line == header;
        } else if inside && !line.is_empty() && !line.starts_with('#') {
            if let Some((name, _)) = line.split_once('=') {
                names.push(name.trim());
            }
        }
    }
    names
}

/// Package name to direct dependency names, from the workspace lockfile.
fn lock_graph() -> BTreeMap<String, BTreeSet<String>> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../Cargo.lock");
    let lock = std::fs::read_to_string(path).expect("the workspace lockfile");
    let mut graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut name = String::new();
    let mut in_dependencies = false;
    for line in lock.lines() {
        let line = line.trim();
        if line == "[[package]]" {
            name.clear();
            in_dependencies = false;
        } else if let Some(value) = line.strip_prefix("name = ") {
            name = value.trim_matches('"').to_string();
            graph.entry(name.clone()).or_default();
        } else if line.starts_with("dependencies = [") {
            in_dependencies = true;
        } else if line == "]" {
            in_dependencies = false;
        } else if in_dependencies {
            // An entry is `"name"` or `"name version"` when several versions exist.
            let entry = line.trim_matches(|c| c == '"' || c == ',');
            let dependency = entry.split(' ').next().expect("a dependency name");
            graph
                .get_mut(&name)
                .expect("a package name precedes its dependencies")
                .insert(dependency.to_string());
        }
    }
    graph
}

fn closure(graph: &BTreeMap<String, BTreeSet<String>>, root: &str) -> BTreeSet<String> {
    let mut seen = BTreeSet::new();
    let mut stack = vec![root.to_string()];
    while let Some(package) = stack.pop() {
        if seen.insert(package.clone()) {
            stack.extend(graph.get(&package).into_iter().flatten().cloned());
        }
    }
    seen
}

fn is_forbidden(package: &str) -> bool {
    FORBIDDEN
        .iter()
        .any(|name| package == *name || package.starts_with(&format!("{name}-")))
}

#[test]
fn the_manifest_names_nalgebra_alone() {
    let manifest = include_str!("../Cargo.toml");
    assert_eq!(section(manifest, "[dependencies]"), ["nalgebra"]);
    assert!(section(manifest, "[build-dependencies]").is_empty());
    assert!(section(manifest, "[dev-dependencies]").is_empty());
    assert!(section(manifest, "[features]").is_empty());
}

#[test]
fn the_locked_graph_reaches_no_forbidden_package() {
    let graph = lock_graph();
    assert_eq!(
        graph["eas3l-constraints"],
        BTreeSet::from(["nalgebra".to_string()])
    );
    let reached = closure(&graph, "eas3l-constraints");
    let leaks: Vec<_> = reached.iter().filter(|name| is_forbidden(name)).collect();
    assert!(leaks.is_empty(), "forbidden packages reached: {leaks:?}");
}

#[test]
fn nothing_below_the_sketch_reaches_the_solver() {
    let graph = lock_graph();
    assert!(graph["eas3l-sketch"].contains("eas3l-constraints"));
    for lower in ["eas3l-model", "eas3l-schema", "eas3l-sdf", "eas3l-compile"] {
        let reached = closure(&graph, lower);
        assert!(
            !reached.contains("eas3l-constraints") && !reached.contains("eas3l-sketch"),
            "{lower} must not depend on the solver"
        );
    }
}

#[test]
fn the_sources_import_no_other_easel_crate() {
    for (name, source) in [
        ("lib.rs", include_str!("../src/lib.rs")),
        ("problem.rs", include_str!("../src/problem.rs")),
        ("linear.rs", include_str!("../src/linear.rs")),
        ("solve.rs", include_str!("../src/solve.rs")),
        ("diagnostics.rs", include_str!("../src/diagnostics.rs")),
    ] {
        for word in ["easel_", "chisel", "chis3l", "bpy", "pyo3", "wgpu"] {
            assert!(!source.contains(word), "{name} mentions {word}");
        }
    }
}
