//! Process-wide sharing of the CPU evaluators' PRIM_MESH distance grids.
//!
//! The CPU compilation adapter used to copy (`to_vec`) and re-quantize every
//! MESH grid payload on every call — about 12 MB and several milliseconds per
//! 144³ grid, paid again by the stripped-arrays evaluator of the same chain
//! and once per evaluator Convert holds. A grid is immutable once built, so
//! evaluators of the same payload can share one.
//!
//! Exactness does not rest on the content hash: an entry is reused only when
//! the incoming samples are BIT-IDENTICAL to the live grid's (already
//! quantized) samples. Quantization is idempotent, so quantizing those
//! samples would rebuild exactly that grid; anything else — a different
//! payload under the same descriptor, or an unquantized one — builds a fresh
//! grid. The registry holds only `Weak` references: a grid is freed when the
//! last evaluator using it is dropped, and the dead entry is pruned on the
//! next insert.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use eas3l_sdf::mesh_sdf::MeshSdfGrid;

/// The wire descriptor of one grid (f32 values by bits) plus its length.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GridKey {
    hash: u64,
    dims: [u32; 3],
    origin: [u32; 3],
    spacing: u32,
    len: usize,
}

fn registry() -> &'static Mutex<HashMap<GridKey, Weak<MeshSdfGrid>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<GridKey, Weak<MeshSdfGrid>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The evaluator grid for one wire descriptor and payload — exactly what
/// `MeshSdfGrid::new(dims, origin, spacing, samples.to_vec(), hash, 1.0)`
/// builds, shared with every live evaluator that already holds a grid built
/// from the same samples.
pub(crate) fn shared_mesh_grid(
    hash: u64,
    dims: [u32; 3],
    origin: [f32; 3],
    spacing: f32,
    samples: &[f32],
) -> Arc<MeshSdfGrid> {
    let key = GridKey {
        hash,
        dims,
        origin: origin.map(f32::to_bits),
        spacing: spacing.to_bits(),
        len: samples.len(),
    };
    // A poisoned lock only means another thread panicked mid-lookup; the map
    // of weak pointers is still well-formed.
    let live = registry()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&key)
        .and_then(Weak::upgrade);
    if let Some(grid) = live {
        if bytemuck::cast_slice::<f32, u8>(&grid.data) == bytemuck::cast_slice::<f32, u8>(samples) {
            return grid;
        }
    }
    let grid = Arc::new(MeshSdfGrid::from_samples(
        dims,
        origin.map(f64::from),
        f64::from(spacing),
        samples,
        hash,
        1.0,
    ));
    let mut map = registry().lock().unwrap_or_else(PoisonError::into_inner);
    map.retain(|_, entry| entry.strong_count() > 0);
    map.insert(key, Arc::downgrade(&grid));
    grid
}

#[cfg(test)]
mod tests {
    use super::*;

    fn built(hash: u64, dims: [u32; 3], origin: [f32; 3], spacing: f32, samples: &[f32]) -> String {
        format!(
            "{:?}",
            MeshSdfGrid::new(
                dims,
                origin.map(f64::from),
                f64::from(spacing),
                samples.to_vec(),
                hash,
                1.0
            )
        )
    }

    #[test]
    fn identical_samples_share_and_anything_else_rebuilds_exactly() {
        let dims = [2, 2, 2];
        let origin = [0.5, -1.0, 2.0];
        let quantized: Vec<f32> = [0.0, -0.0, 0.25, 1.5, -3.0, 65504.0, 0.125, 7.0].to_vec();
        let a = shared_mesh_grid(0xA11CE, dims, origin, 0.5, &quantized);
        let b = shared_mesh_grid(0xA11CE, dims, origin, 0.5, &quantized);
        assert!(Arc::ptr_eq(&a, &b), "a bit-identical payload must share");
        assert_eq!(
            format!("{a:?}"),
            built(0xA11CE, dims, origin, 0.5, &quantized)
        );

        // Same descriptor, different bits (one unquantized sample, one NaN
        // payload): never the cached grid; exactly what `new` builds.
        for changed in [0.1f32, f32::from_bits(0x7FC0_0001)] {
            let mut samples = quantized.clone();
            samples[3] = changed;
            let c = shared_mesh_grid(0xA11CE, dims, origin, 0.5, &samples);
            assert!(!Arc::ptr_eq(&a, &c));
            assert_eq!(
                format!("{c:?}"),
                built(0xA11CE, dims, origin, 0.5, &samples)
            );
        }

        // Another descriptor never aliases, even with the same samples.
        let d = shared_mesh_grid(0xA11CE, dims, [0.5, -1.0, 2.5], 0.5, &quantized);
        assert!(!Arc::ptr_eq(&a, &d));
        assert_eq!(
            format!("{d:?}"),
            built(0xA11CE, dims, [0.5, -1.0, 2.5], 0.5, &quantized)
        );
    }

    #[test]
    fn a_dropped_grid_is_freed_not_retained() {
        let samples = [1.0f32; 8];
        let grid = shared_mesh_grid(0xD0D0, [2, 2, 2], [0.0; 3], 1.0, &samples);
        let weak = Arc::downgrade(&grid);
        drop(grid);
        assert!(weak.upgrade().is_none(), "the registry must not own grids");
        let again = shared_mesh_grid(0xD0D0, [2, 2, 2], [0.0; 3], 1.0, &samples);
        assert_eq!(again.data, samples.to_vec());
    }
}
