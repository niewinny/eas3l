//! An application using only Eas3l's public Rust facade.
//!
//! Run with `cargo run -p eas3l-kernel --features meshing --example compile_mesh`.
//! The same source and support module can be copied into an external crate with
//! an eas3l-kernel dependency explicitly selecting the meshing feature.

#[path = "support/boolean_model.rs"]
mod boolean_model;

use eas3l_kernel::{
    compile_chain,
    meshing::{
        AdaptiveDualContouringMesher, DualContouringMesher, MarchingCubesMesher, NoProgress,
    },
    CpuCompileOptions, CpuInputs,
};

fn main() {
    let raw = boolean_model::input();
    let compiled = compile_chain(&raw, CpuCompileOptions::default(), CpuInputs::default())
        .expect("ordinary Rust scene compiles");
    boolean_model::assert_distances(&compiled);

    let field = compiled.evaluator.core().clone();
    let [minimum, maximum] = compiled.bounds.expect("this example has a finite surface");
    let min = minimum.map(|value| value - 0.1);
    let max = maximum.map(|value| value + 0.1);
    let meshes = [
        MarchingCubesMesher::new(field.clone(), 16).generate(min, max, &NoProgress),
        DualContouringMesher::new(field.clone(), 16).generate(min, max, &NoProgress),
        AdaptiveDualContouringMesher::new(field, 12, 1, 30.0).generate(min, max, &NoProgress),
    ];
    for mesh in &meshes {
        assert!(!mesh.vertices.is_empty() && !mesh.face_indices.is_empty());
        assert!(mesh.vertices.iter().all(|value| value.is_finite()));
        assert_eq!(mesh.vertices.len() % 3, 0);
        assert_eq!(mesh.face_sizes.len(), mesh.loop_starts.len());
        assert!(mesh
            .face_indices
            .iter()
            .all(|&index| { index >= 0 && (index as usize) < mesh.vertices.len() / 3 }));
    }
    println!("EASEL_RUST_CONSUMER: PASS (compile, exact evaluation, MC/DC/adaptive DC)");
}

#[cfg(test)]
mod tests {
    #[test]
    fn public_facade_compiles_evaluates_and_meshes() {
        super::main();
    }
}
