# scene_delta_fixture — shared CSDL wire golden

`scene_delta_fixture_input.json` is the **single source fixture** for the
cross-language CSDL wire-format pin. Both sides read it:

* Rust — `crates/scene/tests/golden_wire.rs` builds a `SceneDelta`
  from this JSON, calls `.encode()`, and (with `CHISEL_REGEN_GOLDEN=1`) writes
  the bytes to `scene_delta_fixture.bin`, else asserts `encode() == bin`.
* Python — `tests/test_scene_delta_layout.py` builds the same raw-dict list
  from this JSON, calls `engine.scene_delta.pack_scene_delta(...)`, and asserts
  it equals the committed `scene_delta_fixture.bin`.

Rust is the byte authority (`crates/scene/src/ir.rs` `SceneDelta::encode`).
If Python diverges, fix the Python packer — never the `.bin`.

## JSON schema

Top object:

| key          | type        | meaning                                          |
|--------------|-------------|--------------------------------------------------|
| `full_resync`| bool        | header `kind` field (1 if true, else 0)          |
| `removed`    | [u32]       | removed object ids                               |
| `chains`     | [chain]     | dirty upserts, in emission order                 |

`chain`:

| key              | type            | meaning                                       |
|------------------|-----------------|-----------------------------------------------|
| `base`           | u32             | base object id                                |
| `kind`           | "chain"\|"standalone" | upsert-header `kind` (0=chain, 1=standalone) |
| `content_hash`   | u64             | opaque dirty-skip key (decimal int in JSON)   |
| `object_names`   | [u32]           | member object ids (dirty intersection)        |
| `modifier_ranges`| [[start,count]] | per-prim (start,count) into `modifiers`       |
| `prims`          | [prim]          | RawPrim records                               |
| `modifiers`      | [modifier]      | RawModifier records                           |
| `scopes`         | [scope]         | ScopeEntry records (== instruction_mirrors)   |
| `curve_splines`  | [spline]        | RawCurveSpline records                        |

`prim` (RawPrim — exact `ir.rs::encode_raw_prim` field order):
`obj` u32, `prim_type` u32, `world_matrix` [f64;16] (column-major),
`bbox_center` [f64;3], then f32s `rounding`, `profile`, `chamfer_smooth`,
`shape_param`, `bevel`, `bevel_profile`, `bevel_chamfer_smooth`,
`half_extents` [f32;3], `min_scale_unused` f32, `curve_cyclic` bool (JSON) / u32 (wire: cast as u32 by encode_raw_prim),
`curve_vert_start` u32, `curve_vert_count` u32, `taper` f32,
`material_color` [f32;3], `material_blend` f32, `material_mix` f32,
`curve_plane_matrix` [f64;16] or null (null -> present-flag 0 + 16 zero f64).

`modifier` (RawModifier — `ir.rs::encode_raw_modifier`):
i32s `modifier_type`, `source_idx`, `target_idx`, `operation`, then f32s
`blend`, `blend_profile`, `blend_smooth`, `emboss_radius`,
`emboss_inner_radius`, `emboss_inner_profile`, `emboss_inner_smooth`,
`material_blend`, then `slot_entry`: a PrimMirrorEntry object or null.
PrimMirrorEntry: `origin`/`axis_x`/`axis_y`/`axis_z` each [f32;4],
`flags` i32, `flip_flags` i32, `blend_radius` f32, `pad5` i32. null ->
present-flag 0 + 20 zero f32.

`scope` (ScopeEntry — `ir.rs::encode_scope`):
`kind` one of "mirror"|"array"|"circle_array"|"twist"|"bend" (wire: u32 0..4),
`origin`/`axis_x`/`axis_y`/`axis_z` each [f64;3], `flags` i32,
`flip_flags` i32, `blend_radius` f32, `array_smooth` f32.

`spline` (RawCurveSpline — `ir.rs::encode_spline`; kind-tagged splines were introduced in format v2):
Tagged by `kind` (default "faces" if absent). Wire = `kind` u32 (faces=0,
tube=1, revolve=2, ngon=3, text=4, rail=5) + `is_cyclic` u32, then the kind
payload:

* `kind:"faces"` (CURVE 8) — `segments` [[ [x,y]x4 ]] f64 (4 cubic control
  points [P0,P1,P2,P3] per segment). Wire: n_seg u32 + the segments.
* `kind:"tube"` (CURVE_TUBE 9) — `segments_3d` [[ [x,y,z]x4 ]] f64 + `seg_radii`
  [[r_start,r_end]] f64 (one pair per segment). Wire: n_seg u32 + the 3D
  segments + the radii pairs (n_seg of them).
* `kind:"revolve"` (CURVE_REVOLVE 10) — `resolution_u` u32 + `rounding` f32 +
  `segments` [[ [x,y]x4 ]] f64 (the 2D profile in the revolve plane frame).
  Wire: resolution_u u32 + rounding f32 + n_seg u32 + the segments.
* `kind:"ngon"` (NGON 12, format v4) — `poly_verts` [[x,y]] f64 (the direct
  polygon, object-origin frame) + `poly_radii` [f64] (per-vertex fillet radius)
  + `poly_profiles` [u32] (per-vertex corner profile 0..4 =
  round/chamfer/sharp/soft/tight; own count, 0 = all-round, since v5) +
  `poly_smooths` [f64] (per-vertex chamfer smooth; own count, since v7 — it
  replaced the v6 shared `corner_smooth` f32). Wire: n u32 + n verts + n radii +
  n_prof u32 + the profiles + n_sm u32 + the smooths.
* `kind:"text"` (TEXT 14, format v13) — `contours` [{`is_cyclic` bool,
  `segments` [[ [x,y]x4 ]] f64}] (one closed 2D cubic loop per glyph contour,
  counters included, local XY). Wire: n_contours u32 + per contour
  (is_cyclic u32 + n_seg u32 + the segments).
* `kind:"rail"` (CURVE_RAIL 15, format v14; not in this fixture — its bytes
  are pinned by `scene/tests/ir_delta.rs` and decoded off the Python packer
  by `tests/test_rail_native.py`) — the tube's `segments_3d` + `seg_radii`
  (the section's scale at each segment's two ends), `seg_twists`
  [[start,end]] f64 radians, and the section: `section_sides` u32,
  `section_mirror` bool, `section_inner` f64, `section_line` [[x,y]] f64.
  Wire: n_seg u32 + the 3D segments + the scale pairs + the twist pairs +
  sides u32 + mirror u32 + inner f64 + n_line u32 + the line.

The wire `format_version` (header offset 4) is **14**
(`schema::formats::CSDL_FORMAT_VERSION`; its doc comment carries the full
per-version history). Layout added after this fixture was written is encoded at
its default by both packers, so the fixture bytes still pin it: every
`RawModifier` ends with a count-prefixed `fence_entries` list (v8, count 0
here), every `RawPrim` ends with a mesh-SDF grid reference (v9, all zero here),
and the header carries `prim_patch_count` / `world_transform_patch_count`
(v10/v11, both 0 here) whose 32-byte record tables precede the chain-upsert
table (v12 gave both records an expected geometry generation). The patch
records themselves are pinned by `crates/scene/tests/ir_delta.rs` and
`tests/test_scene_delta_layout.py`, not by this fixture.
