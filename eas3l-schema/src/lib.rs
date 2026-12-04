//! Single source of truth for cross-language enums, UBO capacities, and
//! the wire-format / handshake versions.
//!
//! Every constant that appears in more than one place in the project
//! (Rust core, Rust GPU, WGSL shaders, Python addon, PyO3 bindings)
//! is declared here exactly once. Other crates `use` these — never
//! re-declare. The WGSL preamble is emitted at runtime by
//! [`wgsl_preamble`] and prepended to every shader stage.
//!
//! Editing rule: to add a new opcode or primitive type, edit one file
//! in this crate and run `cargo test -p schema`. Parity tests
//! catch any stale duplicate that didn't get migrated.

pub mod booleans;
pub mod formats;
pub mod grid_f16;
pub mod limits;
pub mod modifiers;
pub mod opcodes;
pub mod primitives;
pub mod tape;

pub use booleans::BooleanOp;
pub use formats::*;
pub use limits::*;
pub use modifiers::ModifierType;
pub use opcodes::Opcode;
pub use primitives::PrimitiveType;
pub use tape::InstructionEntry;

use std::fmt::Write;

/// Whether the schema crate was compiled with the `microbench` feature.
/// Mirrored in renderer as `MICROBENCH_BUILD` and exposed to Python
/// as `eas3l_native.MICROBENCH_BUILD` so test harnesses can pick the right
/// wheel branch without trying a probe call.
pub const MICROBENCH: bool = cfg!(feature = "microbench");

/// WGSL `const` preamble covering every shared constant.
///
/// Prepended by `renderer` to each shader stage's source before
/// compilation. WGSL has no preprocessor, so shared values are emitted
/// as module-level `const` declarations here. The schema crate is the
/// single source of truth for every shader-visible numeric constant.
#[must_use]
pub fn wgsl_preamble() -> String {
    wgsl_preamble_with_profiles(false)
}

/// Emit profile-program constants only when the consumer composes that axis.
/// The default preamble keeps ordinary shader sources unchanged.
#[must_use]
pub fn wgsl_preamble_with_profiles(profiles: bool) -> String {
    let mut s = String::with_capacity(1024);
    s.push_str("// === Auto-generated from eas3l_schema::wgsl_preamble. DO NOT EDIT. ===\n");

    for p in primitives::PrimitiveType::ALL {
        if profiles || p != PrimitiveType::Profile {
            writeln!(s, "{}", p.wgsl_define()).unwrap();
        }
    }
    for op in opcodes::Opcode::ALL {
        if profiles || (op as u32) < Opcode::ProfileLeaf as u32 {
            writeln!(s, "{}", op.wgsl_define()).unwrap();
        }
    }
    for b in booleans::BooleanOp::ALL {
        writeln!(s, "{}", b.wgsl_define()).unwrap();
    }
    for m in modifiers::ModifierType::ALL {
        writeln!(s, "{}", m.wgsl_define()).unwrap();
    }

    writeln!(s, "const MAX_PRIMS: u32 = {}u;", limits::MAX_PRIMITIVES).unwrap();
    writeln!(s, "const MAX_BOOLS: u32 = {}u;", limits::MAX_MODIFIERS).unwrap();
    writeln!(s, "const MAX_MIRRORS: u32 = {}u;", limits::MAX_MIRRORS).unwrap();
    writeln!(
        s,
        "const MAX_CURVE_VERTS: u32 = {}u;",
        limits::MAX_CURVE_VERTS
    )
    .unwrap();
    writeln!(
        s,
        "const MAX_INSTRUCTIONS: u32 = {}u;",
        limits::MAX_INSTRUCTIONS
    )
    .unwrap();
    // NOTE (C3 register ladder): `MAX_EVAL_REGISTERS` / `MAX_POINT_STACK` are
    // deliberately NOT emitted here. They size the per-thread WGSL scratch
    // (`sdfReg`/`wReg`/`ptStack` + the SHADE/OWNER register arrays in
    // texture_helpers/), and that footprint is a measured 5-32% of frame
    // time on real hardware — so the COMPUTE march pipeline emits them PER RUNG
    // via [`wgsl_register_file_consts`] (a shader-side specialization, like the
    // per-variant OUTPUT_MODE consts in renderer/shaders.rs). The Rust
    // constants in `limits.rs` remain the HARD CAP (compiler bound, CPU VM
    // array sizes, SCHEMA export) — unchanged at 16.
    writeln!(s, "const MAX_CHAINS: u32 = {}u;", limits::MAX_CHAINS).unwrap();
    writeln!(s, "const MAX_SINGLES: u32 = {}u;", limits::MAX_SINGLES).unwrap();
    writeln!(s, "const TILE_SIZE: u32 = {}u;", limits::TILE_SIZE_PIXELS).unwrap();
    writeln!(
        s,
        "const MAX_CHAINS_PER_TILE: u32 = {}u;",
        limits::MAX_CHAINS_PER_TILE
    )
    .unwrap();
    writeln!(
        s,
        "const MAX_SINGLES_PER_TILE: u32 = {}u;",
        limits::MAX_SINGLES_PER_TILE
    )
    .unwrap();
    writeln!(
        s,
        "const SUPERTILE_SIZE: u32 = {}u;",
        limits::SUPERTILE_SIZE
    )
    .unwrap();

    // Scene-wide caps for the sparse layout. Emitted as `const u32` so the
    // compute march pipeline's WGSL composition can size storage-buffer
    // arrays via the same names.
    writeln!(
        s,
        "const MAX_TOTAL_PRIMS: u32 = {}u;",
        limits::MAX_TOTAL_PRIMS
    )
    .unwrap();
    writeln!(
        s,
        "const MAX_TOTAL_MODIFIERS: u32 = {}u;",
        limits::MAX_TOTAL_MODIFIERS
    )
    .unwrap();
    writeln!(
        s,
        "const MAX_TOTAL_INSTRUCTIONS: u32 = {}u;",
        limits::MAX_TOTAL_INSTRUCTIONS
    )
    .unwrap();
    writeln!(
        s,
        "const MAX_TOTAL_MIRRORS: u32 = {}u;",
        limits::MAX_TOTAL_MIRRORS
    )
    .unwrap();
    writeln!(
        s,
        "const MAX_TOTAL_POLY_VERTS: u32 = {}u;",
        limits::MAX_TOTAL_POLY_VERTS
    )
    .unwrap();

    // Microbench gate. When the schema crate is built with the
    // `microbench` feature this constant is `true` and the chain
    // compute march shader's atomic increment sites (in solid_shade_common/) compile in.
    // Otherwise the WGSL `if (ENABLE_MICROBENCH) { ... }` blocks are
    // unreachable, but naga does not fold a branch on a false const: the
    // renderer cuts them as `microbench` regions (`MICROBENCH_AXIS` in
    // chis3l-renderer's shaders.rs), and other hosts keep them for their
    // driver to fold.
    #[cfg(feature = "microbench")]
    writeln!(s, "const ENABLE_MICROBENCH: bool = true;").unwrap();
    #[cfg(not(feature = "microbench"))]
    writeln!(s, "const ENABLE_MICROBENCH: bool = false;").unwrap();

    s.push_str("// === End auto-generated preamble ===\n");
    s
}

/// Per-rung WGSL register-file consts (renderer-v4 C3 register ladder).
///
/// Emits the two consts that size the SDF VM's per-thread scratch arrays in
/// `texture_helpers/` (`sdfReg`/`wReg`/`ptStack` + the SHADE `cReg`/`kReg`
/// and OWNER `ownReg`/`ownLP`/`ownSgn` files). They are emitted PER PIPELINE
/// RUNG rather than by [`wgsl_preamble`]: shrinking the scratch from 16 to a
/// scene-fitted 4/8 registers measured −5.4% … −32.1% frame time on an
/// RTX 2080 SUPER, pixel-identical. Any rung
/// ≥ a tape's compiled register/point peak executes byte-identically — the
/// compiler's `dst`/`src_a`/`src_b` indices and point pushes never touch a
/// slot ≥ the peak, so the smaller arrays are pure dead capacity removed.
///
/// The Rust-side [`limits::MAX_EVAL_REGISTERS`] / [`limits::MAX_POINT_STACK`]
/// remain the HARD CAP: the compiler fails loud past them
/// (`compile.rs::RegFile::alloc` / `note_point_push`), the CPU VM sizes its
/// files at them, and this function refuses (assert) to emit a rung above
/// them or below 1.
#[must_use]
pub fn wgsl_register_file_consts(eval_registers: usize, point_stack: usize) -> String {
    assert!(
        (1..=limits::MAX_EVAL_REGISTERS).contains(&eval_registers),
        "register rung {eval_registers} outside [1, {}]",
        limits::MAX_EVAL_REGISTERS
    );
    assert!(
        (1..=limits::MAX_POINT_STACK).contains(&point_stack),
        "point-stack rung {point_stack} outside [1, {}]",
        limits::MAX_POINT_STACK
    );
    let mut s = String::with_capacity(128);
    writeln!(s, "const MAX_EVAL_REGISTERS: u32 = {eval_registers}u;").unwrap();
    writeln!(s, "const MAX_POINT_STACK: u32 = {point_stack}u;").unwrap();
    s
}
