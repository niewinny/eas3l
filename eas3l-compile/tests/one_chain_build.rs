//! A one-chain build or upsert runs on the calling thread and never waits on
//! the rayon pool. Blender's main thread is not a pool worker, and the global
//! pool is shared with the proxy mesher, Convert and the mesh-SDF bake: a job
//! injected behind them waits until a worker runs dry. Here every worker is
//! parked first; a build that needed one would time out.
//!
//! Its own test binary, because parking the global pool would stall any
//! concurrently running test that fans out over it.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

use eas3l_compile::compile::RawModifier;
use eas3l_compile::{
    apply_delta, build_scene, stage_scene_delta, ChainKind, ObjectId, RawChainDelta, RawPrim,
    SceneDelta,
};

fn sphere(obj: u32, x: f64) -> RawPrim {
    RawPrim {
        obj: ObjectId(obj),
        world_matrix: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, 0.0, 0.0, 1.0,
        ],
        bbox_center: [0.0; 3],
        prim_type: eas3l_schema::primitives::PRIM_SPHERE,
        rounding: 0.0,
        profile: 0.0,
        chamfer_smooth: 0.0,
        shape_param: 0.0,
        bevel: 0.0,
        bevel_profile: 0.0,
        bevel_chamfer_smooth: 0.0,
        half_extents: [0.5; 3],
        min_scale_unused: 0.0,
        curve_cyclic: false,
        curve_vert_start: 0,
        curve_vert_count: 0,
        taper: 0.0,
        material_color: [0.8; 3],
        material_blend: 0.0,
        material_mix: 0.0,
        curve_plane_matrix: None,
        grid: Default::default(),
    }
}

fn chain(base: u32, x: f64, hash: u64) -> RawChainDelta {
    RawChainDelta {
        profile_sources: Vec::new(),
        base: ObjectId(base),
        kind: ChainKind::Chain,
        content_hash: hash,
        prims: vec![sphere(base, x), sphere(base + 1, x + 0.6)],
        modifiers: vec![RawModifier {
            modifier_type: eas3l_schema::modifiers::MOD_BOOLEAN as i32,
            source_idx: 0,
            target_idx: 1,
            operation: eas3l_schema::booleans::BOOL_OP_SMOOTH_UNION as i32,
            blend: 0.25,
            material_blend: 1.0,
            ..Default::default()
        }],
        modifier_ranges: Vec::new(),
        scopes: Vec::new(),
        curve_splines: Vec::new(),
        object_names: vec![ObjectId(base), ObjectId(base + 1)],
        mix: None,
    }
}

fn delta(dirty: Vec<RawChainDelta>, full_resync: bool) -> SceneDelta {
    SceneDelta {
        dirty,
        removed: Vec::new(),
        full_resync,
    }
}

/// Park every worker of the global pool, run `work` on a fresh non-worker
/// thread, then release the pool. Returns `work`'s result, or `None` when it
/// did not finish while the pool was parked.
fn with_parked_pool<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    let workers = rayon::current_num_threads();
    let parked = Arc::new(AtomicUsize::new(0));
    let release = Arc::new(AtomicBool::new(false));
    for _ in 0..workers {
        let (parked, release) = (parked.clone(), release.clone());
        rayon::spawn(move || {
            parked.fetch_add(1, Ordering::SeqCst);
            while !release.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        });
    }
    while parked.load(Ordering::SeqCst) < workers {
        std::thread::sleep(Duration::from_millis(1));
    }

    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(work());
    });
    let outcome = rx.recv_timeout(Duration::from_secs(20)).ok();
    release.store(true, Ordering::SeqCst);
    outcome
}

#[test]
fn one_chain_builds_and_upserts_finish_while_the_pool_is_parked() {
    let resident = build_scene(&delta(vec![chain(1, 0.0, 1)], true));
    let expected_upsert = {
        let mut ir = resident.clone();
        apply_delta(&mut ir, &delta(vec![chain(1, 0.3, 2)], false));
        ir
    };

    let (built, upserted, staged) = with_parked_pool(move || {
        let built = build_scene(&delta(vec![chain(1, 0.0, 1)], true));
        let mut upserted = resident.clone();
        let dirty = apply_delta(&mut upserted, &delta(vec![chain(1, 0.3, 2)], false));
        let staged = stage_scene_delta(Some(&resident), &delta(vec![chain(1, 0.3, 2)], false));
        assert_eq!(dirty.chains.len(), 1);
        (built, upserted, staged)
    })
    .expect("a one-chain build waited on the parked rayon pool");

    // Same results as the unparked builds.
    let fresh = build_scene(&delta(vec![chain(1, 0.0, 1)], true));
    assert_eq!(built.chain(ObjectId(1)), fresh.chain(ObjectId(1)));
    assert_eq!(
        upserted.chain(ObjectId(1)),
        expected_upsert.chain(ObjectId(1))
    );
    assert_eq!(
        staged.0.chain(ObjectId(1)),
        expected_upsert.chain(ObjectId(1))
    );
}
