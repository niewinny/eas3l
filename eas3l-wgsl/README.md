# Eas3l WGSL field sources

`eas3l-wgsl` provides device-independent WGSL field mathematics and its plain-data query ABI. It depends on
`eas3l-schema` and `bytemuck`, with no graphics API, device, renderer, Python or Blender dependency. Naga is a
development dependency for source validation. The crate supplies source, not GPU execution or resource
management.

The field sources cover analytic primitives, packed curve spans, boolean and domain operations, mirror and
array folds, the register-tape VM, distance, owner and colour channels, lockstep material blending, field
tapes, profile programs and mesh-SDF grid sampling. Chisel owns its resources, binding addresses, query
scheduling, frame and pose state, brick hierarchy, raymarching, normals policy, lighting and presentation.

The optional `scene-lowering` feature adds `eas3l-compile`, `eas3l-model` and `eas3l-sdf` to the graph, for
three modules:

- `encode` translates compiled values into the GPU ABI. `chain_flat_bytes` produces the six final field
  streams in compiler order. `prim_matrix` and `prim_param` also serve primitive updates, `prim_meta` takes
  host-selected bounds, and `material_bytes` builds the fixed colour and Mix table. Mesh hashes resolve
  through a host-provided slot map; a missing grid fails instead of encoding a void primitive. Lowering never
  chooses frames, culling, normal halos, capacities or generations.
- `admission` certifies a field tape's GPU arithmetic over a finite query domain.
- `profile` prepares immutable profile rows. That is encoding, not admission.

## Compose a query

`source` exports the primitive head and tail, the single and multi-contour arms, booleans, mirror, material
blending, accessors, the field-tape and profile sources and the two templates. `abi` exports the record,
buffer and query declarations. A consumer emits schema constants and the register-file sizes, declares the ABI
records and its own resources, selects field arms and adds its own entry point. `examples/support/query.rs` is
the shortest whole host.

`source::strip_regions` removes tagged regions before shader validation, and `source::strip_field_regions`
does it for the arms a `FieldAxes` rules out. Unused VM branches then never reach a driver.

Two source substitutions are explicit host input:

```rust
use eas3l_wgsl::{source, QueryHost};

let vm = source::texture_helpers(QueryHost {
    owner_crease_tolerance_expression: "0.0003",
});
let grid = source::mesh_grid_sampler(
    "@group(2) @binding(12) var<storage, read> meshGridData: array<u32>;\n\
     @group(2) @binding(13) var<uniform> meshGridMeta: MeshGridMetaBlock;\n",
);
```

These are trusted WGSL source, not user expression evaluation. The owner tolerance must be finite and
nonnegative in the query's local distance units; it controls the owner and crease classification. Chisel
supplies `frame.entries[0].renderParams.x * 3.0` and its own grid bindings.

`cargo run -p eas3l-wgsl --example query_source`, run in the repository root, prints a complete point-query module with
its own group-2 bindings and no renderer frame or brick pool. `tests/query_host.rs` parses and validates that
module at register sizes 4, 8 and 16, with and without grids. The example emits source; it creates no device.

## Required field ABI

`abi` exports these `#[repr(C)]`, `Pod` records and matching WGSL declarations. Matrices are column-major.
Scalars are IEEE binary32 or 32-bit integers, and vec4 rows have a 16-byte stride. Host buffer offsets must
meet the host graphics API's alignment rules. `tests/field_abi.rs` checks member offsets and strides against
Naga's parsed layouts.

| Element | Byte stride | Meaning |
| --- | ---: | --- |
| `PrimMatrixEntry` | 64 | Primitive inverse matrix |
| `PrimParamEntry` | 64 | Shape, extents, rounding, curve range and taper |
| `PrimMirrorEntry` | 80 | Mirror, array or domain scope frame and parameters |
| `ModifierEntry` | 32 | Modifier operands, operation and blend |
| `InstructionEntry` | 48 | Schema-owned register tape instruction |
| `CurveVert` | 16 | One packed analytic curve or field payload row |
| `PrimMetaEntry` | 48 | Primitive bounds and modifier range |
| Material primitive row | 16 | RGB and colour-blend reach |
| Material Mix record | 128 | External field and colour overlay |

`MATERIAL_PRIM_ROW_SIZE`, `MATERIAL_MIX_OFFSET` and `MATERIAL_UBO_SIZE` define the material table.

`WGSL_DISPATCHERS` and `WGSL_GET_INSTR_GLOBAL` expect the host to declare these named resources. Binding
groups and indices belong entirely to the host:

| Resource | WGSL layout |
| --- | --- |
| `primMatricesFlat` | `PrimMatrixFlat` |
| `primParamsFlat` | `PrimParamFlat` |
| `modifiersFlat` | `ModifierFlat` |
| `instrDataFlat` | `InstructionFlat` |
| `primMirrorsFlat` | `PrimMirrorFlat` |
| `polyVertsFlat` | `PolyVertsFlat` |
| `primMeta` | `PrimMetaBlock` |
| `materials` | `MaterialBlock`, when the direct-colour or material arm is selected |

## The host's duties

- Before each walk, set `chainIdx`, `instrCount`, `numPrimitives` and the five `chain*Start` offsets for the
  chain. Query coordinates are in that chain's local frame. A host keeping the field-tape arm also sets
  `fieldTapeOn`, once the tape is admitted.
- Register and point-stack capacities must cover the compiler's proven live peaks. Counts, references, payload
  bounds, finite values and resource ranges are validated at the compilation and upload boundary.
- `activePrimMask` and `primMaskShift` default to the full primitive walk. Mask only with a valid conservative
  certificate for the query domain.
- `bakeTapeSkip(i32) -> bool` and `hierarchyScopeSkip(i32) -> bool` are required hooks. `false` is the
  complete evaluation; `true` needs a compiler or region proof and is no acceleration hint. `FFD_EXACT_C` is
  required too.
- The VM's instrumentation references `microbench` counter fields and `marchSkipSlot`, so declare them even
  when `ENABLE_MICROBENCH` is false. `examples/support/query.rs` gives the exact names in a small layout.
- For grids, supply `MESH_GRID_ENABLED`, `MESH_GRID_MAX_SLOTS`, packed binary16 sample pairs (`meshGridData`)
  and `MeshGridMetaBlock` (`meshGridMeta`). The field owns interpolation, decoding and conservative exterior
  extension; the host owns residency and capacity. A grid-free source supplies a `sampleMeshGrid` stub
  returning a far value and sets the constant false.

Source families have mutually exclusive tagged arms. Keep exactly one of `color-table` or `color-direct`,
`grad-walk` or `lean-grad`, `lipschitz-w` or `lean-w`, `array-single` or `array-stack`, `taper-axis` or
`lean-taper`, `off-path-axis` or `lean-off-path`, and `edge-profile-axis` or `lean-edge-profile`. Optional
feature-family cuts must match the compiled
scene; they do not make an unsupported tape operation valid.
