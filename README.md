# Eas3l

## The kernel powering Chisel

Eas3l is the kernel powering **Chisel**, the SDF modeling add-on for Blender.
[Get Chisel on Superhive](https://superhivemarket.com/products/chisel).

## What Eas3l is

Eas3l is a Rust signed distance field kernel. Python and Rust clients can build 3D fields, solve 2D
sketches and constraints, evaluate distances and generate meshes. Its GPU field mathematics are also
available to renderers. The project domain is [eas3l.com](https://eas3l.com).

This repository is the whole kernel. It has its own Cargo workspace, lock file, toolchain file and
tests. No crate here depends on a crate outside it, and neither its Rust nor its Python tests
read a file outside it.

## What is here

| Path | What |
| --- | --- |
| `eas3l-schema` ... `eas3l-kernel` | The ten kernel crates. `eas3l-kernel` is the Rust facade |
| `eas3l-py` | The Python bindings: the native module `eas3l_native` and its wheel |
| `eas3lpy/eas3l` | The Python modeling API shipped in the wheel. Import shapes with `from eas3l import Box, Cylinder`. |
| `tests` | The Python tests of `eas3l` and `eas3l_native`, the frozen 2D oracles and the golden wire files |
| [proofs](proofs/README.md) | Lean proofs of field bounds, safe march steps and hierarchy pruning |
| `docs/api.md` | The guide to scripting shapes from Python; a test runs every example in it |

## Crates

Cargo packages are `eas3l-*` and Rust imports are `eas3l_*`.

| Crate | Holds |
| --- | --- |
| [`eas3l-schema`](eas3l-schema/README.md) | IDs, opcodes, layouts, limits and format versions |
| `eas3l-model` | Plain records: geometry, modifiers, curves, profiles and sketches |
| `eas3l-sdf` | CPU fields: primitives, Booleans, the tape VM, mesh-to-SDF and 2D fields |
| [`eas3l-constraints`](eas3l-constraints/README.md) | Numerical constraint solving: rank, restoration, drag targets and diagnostics |
| `eas3l-sketch` | 2D authoring: equations, arrangements, commands and profiles |
| `eas3l-compile` | The compiled scene and its tape, bounds and curves |
| `eas3l-esdl` | The ESDL scene codec |
| `eas3l-meshing` | Marching Cubes, dual and adaptive contouring, octrees and QEF |
| [`eas3l-wgsl`](eas3l-wgsl/README.md) | WGSL field mathematics, the query ABI and record encoding, with no device |
| `eas3l-kernel` | The public Rust facade and the modeling service |
| `eas3l-py` | The native Python module `eas3l_native` |

## Python modules

Scripts import `eas3l`. Importing it loads no native code; the compiled kernel loads when a shape is
first compiled.

| Module | Holds |
| --- | --- |
| `eas3l`, `eas3l.shapes` | The front door: `Box`, `Cylinder`, `Pos`, `GridLocations` and the rest |
| `eas3l.modeling` | `Shape` instructions, `primitive()`, `source()`, `CompiledShape`, `Mesh` |
| `eas3l.sources` | Tubes, lathes, springs, screws, profiles and grid assets |
| `eas3l.sketch` | Editable 2D sketches: drawing, constraints, the compiled 2D field and the solid made from it |
| `eas3l.native` | A lazy CPU view of `eas3l_native`: evaluators and meshers |
| `eas3l.schema` | A lazy view of the schema tables |
| `eas3l.examples`, `eas3l.modeling_examples` | Runnable checks of an installed wheel |

## No version

Eas3l has no version number and no releases. A program that builds on it names the commit it uses:
a git submodule, as Chisel does, or `rev = "..."` on a Cargo git dependency. Cargo and the wheel
metadata need a number in the field, so both hold a fixed `0.0.0` that nothing reads. A host that
ships the wheel gives it the host's own version: Chisel's wheel file carries Chisel's number.

`eas3l_native.SCHEMA["BUILD_HASH"]` and `SCHEMA["WHEEL_STATE_HASH"]` identify the sources a wheel was
built from.

## Names

Use `from eas3l import Box` in scripts and `from eas3l.sketch import create_sketch` for sketches.
`eas3l_native` is the compiled module both load, and `eas3l-kernel` is the Rust dependency. Older
scripts used `easelpy`, `easel_native` and `easel-kernel` respectively.

Every name of `eas3l.sketch` is the compiled module's own, so `eas3l.sketch.SketchModel` and
`eas3l_native.sketch.SketchModel` are one class.

## Build and test

From this folder:

```bash
cargo test                                   # the kernel crates
cargo test -p eas3l-py --no-default-features --features test-runtime -- --test-threads=1
cd eas3l-py && EASEL_HOST_WORKSPACE= maturin build --release  # the standalone eas3l wheel
```

The bindings' tests embed Python and run the suites in `tests/` against the module they just compiled,
so they need NumPy and the interpreter's library on the path. With a wheel installed, the same suites
run as plain Python:

```bash
python -m unittest discover -s tests -t .
```

## Licence

MIT; see [LICENSE](LICENSE).
