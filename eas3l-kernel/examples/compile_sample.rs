//! Compile/sample with default capabilities and independently exercise opt-ins.
//!
//! The external consumer probe copies this source and its support module into
//! a separate Cargo project whose only dependency is eas3l-kernel.

#[path = "support/boolean_model.rs"]
mod boolean_model;
#[cfg(feature = "sketch")]
#[path = "support/sketch_model.rs"]
mod sketch_model;

use eas3l_kernel::{compile_chain, CpuCompileOptions, CpuInputs};

#[cfg(feature = "meshing")]
fn check_meshing(compiled: &eas3l_kernel::CompiledCpuChain) {
    use eas3l_kernel::meshing::{MarchingCubesMesher, NoProgress};

    let [minimum, maximum] = compiled.bounds.expect("this example has a finite surface");
    let min = minimum.map(|value| value - 0.1);
    let max = maximum.map(|value| value + 0.1);
    let mesh = MarchingCubesMesher::new(compiled.evaluator.core().clone(), 16).generate(
        min,
        max,
        &NoProgress,
    );
    assert!(!mesh.vertices.is_empty() && !mesh.face_indices.is_empty());
    assert!(mesh.vertices.iter().all(|value| value.is_finite()));
    assert_eq!(mesh.vertices.len() % 3, 0);
    assert_eq!(mesh.face_sizes.len(), mesh.loop_starts.len());
    assert!(mesh
        .face_indices
        .iter()
        .all(|&index| { index >= 0 && (index as usize) < mesh.vertices.len() / 3 }));
    println!("EASEL_RUST_MESHING: PASS");
}

#[cfg(feature = "esdl")]
fn check_esdl(raw: eas3l_kernel::model::RawChainDelta) {
    use eas3l_kernel::{compile_esdl, esdl};
    let delta = eas3l_kernel::model::SceneDelta {
        dirty: vec![raw],
        full_resync: true,
        ..Default::default()
    };
    let bytes = esdl::encode_scene_delta_envelope(&delta, &[]);
    assert_eq!(&bytes[..4], b"ESDL");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 21);
    assert_eq!(
        esdl::decode_scene_delta(&bytes).expect("ESDL decode"),
        delta
    );
    let compiled = compile_esdl(
        &bytes,
        None,
        CpuCompileOptions::default(),
        CpuInputs::default(),
    )
    .expect("ESDL compiles");
    boolean_model::assert_distances(&compiled);
    let mut crossed = bytes;
    crossed[4..8].copy_from_slice(&17u32.to_le_bytes());
    assert!(matches!(
        esdl::decode_scene_delta(&crossed),
        Err(esdl::DecodeError::BadVersion(17))
    ));
    println!("EASEL_RUST_ESDL: PASS");
}

#[cfg(feature = "gpu-source")]
fn check_gpu_source() {
    use eas3l_kernel::gpu::{abi, source, QueryHost};

    assert_eq!(std::mem::size_of::<abi::PrimParamEntry>(), 64);
    let vm = source::texture_helpers(QueryHost {
        owner_crease_tolerance_expression: "9.876e-5",
    });
    assert!(vm.contains("vmWalk") && vm.contains("9.876e-5"));
    assert!(!vm.contains("{{EASEL_OWNER_CREASE_TOLERANCE}}"));
    let declarations = "@group(2) @binding(12) var<storage, read> meshGridData: array<u32>;\n\
        @group(2) @binding(13) var<uniform> meshGridMeta: MeshGridMetaBlock;\n";
    let grid = source::mesh_grid_sampler(declarations);
    assert!(grid.contains(declarations));
    assert!(!grid.contains("{{EASEL_MESH_GRID_BINDINGS}}"));
    println!("EASEL_RUST_GPU_SOURCE: PASS");
}

fn main() {
    let raw = boolean_model::input();
    let compiled = compile_chain(&raw, CpuCompileOptions::default(), CpuInputs::default())
        .expect("ordinary Rust input compiles without optional services");
    boolean_model::assert_distances(&compiled);
    println!("EASEL_RUST_ANALYTIC: PASS");
    #[cfg(feature = "meshing")]
    check_meshing(&compiled);
    #[cfg(feature = "esdl")]
    check_esdl(raw.clone());
    #[cfg(feature = "sketch")]
    sketch_model::check_sketch();
    #[cfg(feature = "gpu-source")]
    check_gpu_source();
}

#[cfg(test)]
mod tests {
    #[test]
    fn public_capabilities_match_enabled_features() {
        super::main();
    }
}
