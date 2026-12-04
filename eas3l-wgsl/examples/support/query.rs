use eas3l_wgsl::{abi, schema, source, QueryHost};

/// A host with its own bind group, query configuration and point-query entry.
/// The resource records come from the Eas3l ABI, not a renderer preamble.
pub fn compose(registers: usize, mesh_grid: bool) -> String {
    compose_with_field_axes(registers, mesh_grid, source::FieldAxes::NONE)
}

pub fn compose_with_field_axes(
    registers: usize,
    mesh_grid: bool,
    field: source::FieldAxes,
) -> String {
    let mut result = schema::wgsl_preamble_with_profiles(field.profiles);
    result.push_str(&schema::wgsl_register_file_consts(registers, registers));
    result.push_str(abi::WGSL_RECORD_DECLS);
    result.push_str(abi::WGSL_FLAT_BUFFER_DECLS);
    result.push_str(abi::WGSL_TABLE_BUFFER_DECLS);
    result.push_str(abi::WGSL_QUERY_GLOBALS);
    result.push_str(HOST);
    result.push_str(abi::WGSL_DISPATCHERS);
    result.push_str(abi::WGSL_GET_INSTR_GLOBAL);
    result.push_str(source::WGSL_PRIMITIVES_HEAD);
    result.push_str(source::WGSL_CURVE_FACES_MULTI);
    result.push_str(source::WGSL_PRIMITIVES_TAIL);
    result.push_str(source::WGSL_BOOLEANS);
    result.push_str(source::WGSL_MIRROR);
    result.push_str(&source::texture_helpers(QueryHost {
        owner_crease_tolerance_expression: "0.0003",
    }));
    result.push_str(source::WGSL_MATERIAL_BLEND);
    if mesh_grid {
        result.push_str(
            "const MESH_GRID_ENABLED: bool = true;\nconst MESH_GRID_MAX_SLOTS: u32 = 4u;\n",
        );
        result.push_str(&source::mesh_grid_sampler(
            "@group(2) @binding(12) var<storage, read> meshGridData: array<u32>;\n\
             @group(2) @binding(13) var<uniform> meshGridMeta: MeshGridMetaBlock;\n",
        ));
    } else {
        result.push_str("const MESH_GRID_ENABLED: bool = false;\nfn sampleMeshGrid(slot: i32, p: vec3<f32>) -> f32 { return 1e10; }\n");
    }
    result.push_str(ENTRY);
    // Retain all shape/op families, with exactly one of each alternative arm.
    // These are source cuts, not extra VM wrappers or runtime branches.
    for tag in [
        "array-single",
        "color-table",
        "lean-grad",
        "lean-w",
        "lean-taper",
        "lean-off-path",
        "lean-keep-height",
        "lean-edge-profile",
    ] {
        result = source::strip_regions(&result, tag);
    }
    source::strip_field_regions(&result, field)
}

const HOST: &str = r#"
// Independent host resources: no FrameEntry, screen, material lighting or brick pool.
@group(2) @binding(0) var<storage, read> primMatricesFlat: PrimMatrixFlat;
@group(2) @binding(1) var<storage, read> primParamsFlat: PrimParamFlat;
@group(2) @binding(2) var<storage, read> modifiersFlat: ModifierFlat;
@group(2) @binding(3) var<storage, read> instrDataFlat: InstructionFlat;
@group(2) @binding(4) var<storage, read> primMirrorsFlat: PrimMirrorFlat;
@group(2) @binding(5) var<storage, read> polyVertsFlat: PolyVertsFlat;
@group(2) @binding(6) var<storage, read> primMeta: PrimMetaBlock;
@group(2) @binding(7) var<storage, read> materials: MaterialBlock;

struct QueryConfig {
    // chain, instruction count, primitive count, primitive-mask shift
    counts: vec4<u32>,
    // primitive, instruction, mirror and modifier start offsets
    bases: vec4<u32>,
    // curve-row start, sample count, admitted field-tape flag, unused
    samples: vec4<u32>,
}
@group(2) @binding(8) var<uniform> query: QueryConfig;
@group(2) @binding(9) var<storage, read> points: array<vec4<f32>>;
struct QueryAnswer { distance: f32, owner: i32, _pad: vec2<u32>, color: vec4<f32> }
@group(2) @binding(10) var<storage, read_write> answers: array<QueryAnswer>;

// The VM's optional diagnostic fields have no renderer layout requirement.
struct QueryCounters {
    bool_scope_checked: atomic<u32>,
    bool_scope_skipped: atomic<u32>,
    distance_prim_evals: atomic<u32>,
    shade_prim_evals: atomic<u32>,
    instr_evals: atomic<u32>,
    shade_instr_evals: atomic<u32>,
    winner_normal_masked_walks: atomic<u32>,
    winner_normal_skip_walks: atomic<u32>,
    winner_material_masked_walks: atomic<u32>,
    winner_material_skip_walks: atomic<u32>,
}
@group(2) @binding(11) var<storage, read_write> microbench: QueryCounters;
var<private> marchSkipSlot: i32 = -1;
const FFD_EXACT_C: bool = false;
fn bakeTapeSkip(instruction: i32) -> bool { return false; }
fn hierarchyScopeSkip(targetPrimitive: i32) -> bool { return false; }
"#;

const ENTRY: &str = r#"
@compute @workgroup_size(64)
fn query_points(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= query.samples.y) { return; }
    chainIdx = i32(query.counts.x);
    instrCount = i32(query.counts.y);
    numPrimitives = i32(query.counts.z);
    // [field-tape:begin]
    fieldTapeOn = query.samples.z != 0u;
    // [field-tape:end]
    primMaskShift = query.counts.w;
    chainPrimStart = query.bases.x;
    chainInstrStart = query.bases.y;
    chainMirrorStart = query.bases.z;
    chainModStart = query.bases.w;
    chainPolyVertStart = query.samples.x;
    let p = points[id.x].xyz;
    answers[id.x].distance = evalInstructions(p);
    answers[id.x].owner = evalOwnerAtHit(p).ownerIdx;
    answers[id.x].color = vec4<f32>(evalChainMaterial(p), 1.0);
}
"#;
