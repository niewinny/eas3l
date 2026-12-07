# eas3l-schema

The one declaration of every constant that crosses a language boundary in Eas3l: primitive type IDs,
instruction-VM opcodes, modifier kinds, boolean operations, capacities and format versions. Rust re-exports
them, Python reads them from `eas3l_native.SCHEMA`, and WGSL gets them from `wgsl_preamble()`.

## What lives here

| Module | Owns |
| --- | --- |
| `primitives` | Stable primitive type IDs |
| `opcodes` | Register-VM instruction IDs |
| `modifiers` | Modifier kind IDs |
| `booleans` | `BooleanOp` |
| `limits` | `MAX_PRIMITIVES`, `MAX_CHAINS` and the rest; `PY_EXPORTED_LIMITS` |
| `formats` | `ESDL_FORMAT_VERSION`, the source hashes |
| `grid_f16` | The mesh-grid pool's f16 storage rule, shared by the CPU bake and the GPU pool |
| `tape` | `InstructionEntry`, the register-VM tape instruction |

`wgsl_preamble()` at the crate root emits every constant as `const FOO: u32 = Nu;`. `chis3l_renderer::shaders`
prepends it to its shader stages, and `tests/parity.rs` holds the emission to the Rust values.

## Adding a primitive type

1. Append a variant to `PrimitiveType` in `src/primitives.rs` with the next free discriminant.
2. Extend `COUNT`, `ALL`, `py_name()`, `shader_name()` and `TryFrom<u32>`, and add the `PRIM_FOO` constant.
3. Run `cargo test -p eas3l-schema` in the repository root. The parity tests catch a forgotten entry.
4. Implement the CPU field in `eas3l-sdf`, the GPU field in `eas3l-wgsl` and the compiler and bounds rules in
   `eas3l-compile`. Blender properties and UI stay in Chisel.

The WGSL constant is emitted for you, so write no copy in a shader. An opcode, modifier or boolean follows the
same pattern: edit one file here, run the parity tests, implement the behaviour where it is consumed.

## What this crate does not own

- Distance functions: `eas3l-sdf` and `eas3l-wgsl`.
- Physical GPU records and parameter encoding: `eas3l_wgsl::abi` and `eas3l_wgsl::encode`. Resource addresses,
  grid residency and frame policy belong to the host.

## Stability

Discriminants are wire format. They appear in ESDL scene bytes, GPU records and compiled shaders, and
`tests/parity.rs` pins every value. Chisel's `.blend` files do not store them: the add-on keeps a
separate frozen table for a shape's saved number and maps it to the wire name when it packs a scene.

Never renumber. Only append.

## Versions and hashes

The kernel carries no version number. `SCHEMA_BUILD_HASH` and `WHEEL_STATE_HASH` tie a wheel to the
sources it was built from.

`ESDL_FORMAT_VERSION` identifies the geometry and edit format. The `eas3l-esdl` codec accepts only this
version and refuses other identities before reading a section. Chisel's Python packer mirrors the payload layout. A
layout change needs a coordinated version, codec, packer and contract update; it must never reinterpret an
existing identity.

`SCHEMA_BUILD_HASH` covers this crate's sources, its manifest and Cargo's fixed package number, and reads nothing else. The
`native-provenance` feature adds `WHEEL_STATE_HASH`, which fingerprints the whole workspace. Native bindings
always enable it, CPU wheels included. Without the feature, a wheel-hash request exits 2 with empty stdout:

```bash
cargo run -p eas3l-schema --bin print-hash -- schema
cargo run -p eas3l-schema --features native-provenance --bin print-hash -- wheel
```

Geometry builds need no Chisel source. Chisel's wheel packaging uses its whole workspace, the renderer's
crates included.

## Tests

```bash
cargo test -p eas3l-schema --lib --tests
cargo test -p eas3l-schema --features native-provenance --lib --tests
```

Chisel mirrors the wheel's `SCHEMA` exactly and has no Python fallback: a missing or stale wheel fails
add-on registration.
