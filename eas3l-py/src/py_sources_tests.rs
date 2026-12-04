use super::*;

#[test]
fn public_sdk_profile_sources_compile_query_and_mesh_the_selected_field() {
    Python::attach(|py| {
        let module = PyModule::new(py, "eas3l_native").unwrap();
        crate::register(&module).unwrap();
        module
            .add("__file__", "<embedded actual Rust profile consumer module>")
            .unwrap();
        let sys = py.import("sys").unwrap();
        sys.getattr("modules")
            .unwrap()
            .set_item("eas3l_native", &module)
            .unwrap();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        sys.getattr("path")
            .unwrap()
            .call_method1("insert", (0, root.to_str().unwrap()))
            .unwrap();
        let source = std::ffi::CString::new(r#"
import unittest
suite=unittest.defaultTestLoader.loadTestsFromName('tests.test_easel_profile_sources_native.NativeProfileSourceTests')
result=unittest.TextTestRunner(verbosity=2).run(suite)
assert result.wasSuccessful(), 'actual native profile SDK consumer contracts failed'
assert result.testsRun==4, 'profile source contracts did not execute all four cases'
"#).unwrap();
        py.run(&source, None, None).unwrap();
    });
}
use std::ffi::CString;

fn execute(source: &str) {
    Python::attach(|py| {
        let module = PyModule::new(py, "native_sources_contract").unwrap();
        register(&module).unwrap();
        module
            .add_class::<crate::py_mesher::MarchingCubes>()
            .unwrap();
        py.run(&CString::new(source).unwrap(), Some(&module.dict()), None)
            .unwrap();
    });
}

#[test]
fn prepared_source_reply_uses_optional_bounds_and_the_selected_native_field() {
    execute(
        r#"
import numpy as np
program = {'format':'easel.profile_program', 'version':1, 'units':'mm',
           'instructions':[{'id':'circle','source_ids':['source'],
             'op':{'kind':'CIRCLE','center':[0.,0.], 'radius':1.}}],
           'output_slot':0, 'output_id':'circle', 'origin':None}
spec = {'input':{'kind':'PROFILE', 'program':program, 'units_to_model':1.,
                'lift':{'kind':'EXTRUSION','depth':2.,'offset':-1.,'cap_rounding':0.}}}
source = sources_resolve(spec)
prepared = source.prepare_cpu()
assert source.prepare_cpu() is prepared
assert prepared.compiled is not None and prepared.compiled.evaluator is prepared.compiled.evaluator
minimum, maximum = prepared.compiled.bounds
assert type(minimum) is tuple and type(maximum) is tuple
assert prepared.compiled.is_known_empty is False
spatial = prepared.spatial_packet()
assert spatial['type'] == 17 and spatial['known_empty'] is False
assert tuple(spatial['bbox_min']) == minimum
assert tuple(spatial['bbox_max']) == maximum
spatial['known_empty'] = True
assert prepared.spatial_packet()['known_empty'] is False
assert np.array_equal(prepared.compiled.evaluator.evaluate_exact(np.array([[0.,0.,0.],[2.,0.,0.]])),[-1.,1.])
mesh = prepared.compiled.mesh()
expected = MarchingCubes(prepared.compiled.evaluator, 64).generate_mesh(np.array(minimum), np.array(maximum))
assert len(mesh) == 4 and len(mesh[3]) > 0
assert all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(mesh, expected))
coarser = MarchingCubes(prepared.compiled.evaluator, 16).generate_mesh(np.array(minimum), np.array(maximum))
assert all(np.array_equal(a, b) for a, b in zip(prepared.compiled.mesh(resolution=16), coarser))
moved = source.with_matrix([1.,0.,0.,0., 0.,1.,0.,0., 0.,0.,1.,0., 5.,0.,0.,1.])
assert moved.prepare_cpu() is not prepared
assert moved.prepare_cpu() is moved.prepare_cpu()
program['instructions'] = [{'id':'empty','source_ids':['source'],
    'op':{'kind':'BOUNDARY','loops':[],'operation_id':'selected-empty'}}]
program['output_slot'], program['output_id'] = 0, 'empty'
empty = sources_resolve(spec)
prepared = empty.prepare_cpu()
spatial = prepared.spatial_packet()
assert prepared.compiled.bounds is None and prepared.compiled.is_known_empty is True
assert spatial['known_empty'] is True
assert spatial['bbox_min'] is None and spatial['bbox_max'] is None
assert np.isposinf(prepared.compiled.evaluator.evaluate_exact(np.array([[0.,0.,0.],[1e100,0.,0.]]))).all()
mesh = prepared.compiled.mesh()
assert [array.size for array in mesh] == [0, 0, 0, 0]
assert [array.dtype.name for array in mesh] == ['float32', 'int32', 'int32', 'int32']
"#,
    );
}

#[test]
fn profile_pose_packets_are_strict_and_content_keys_ignore_pose() {
    execute(
        r#"
import copy
identity = [1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.]
request = {'target_plane':identity, 'units_to_model':.001,
           'previous':{'kind':'FRESH'}}
before = copy.deepcopy(request)
result = sources_profile_consumer_pose(request)
assert request == before
assert result['representation'] == 2
assert result['owner_matrix'] == tuple(identity)
assert result['plane_matrix'] == tuple(identity)
assert result['units_to_model'] == .001
for invalid in (True, '0.001', 0., float('nan')):
    changed = copy.deepcopy(request)
    changed['units_to_model'] = invalid
    try:
        sources_profile_consumer_pose(changed)
    except ValueError:
        pass
    else:
        raise AssertionError('invalid profile pose units accepted')
program = {'format':'easel.profile_program', 'version':1, 'units':'mm',
           'instructions':[{'id':'circle','source_ids':['source'],
             'op':{'kind':'CIRCLE','center':[0.,0.], 'radius':1.0000000001}}],
           'output_slot':0, 'output_id':'circle', 'origin':None}
spec = {'input':{'kind':'PROFILE', 'program':program, 'units_to_model':1.,
                'lift':{'kind':'EXTRUSION','depth':2.,'offset':-1.,'cap_rounding':0.}}}
source = sources_resolve(spec)
key = source.profile_content_key
assert isinstance(key,str) and len(key)==32
assert bytes.fromhex(key).hex() == key
moved = identity.copy()
moved[12:15] = [2.,3.,4.]
assert source.with_matrix(moved).profile_content_key == key
changed = copy.deepcopy(spec)
changed['input']['program']['instructions'][0]['op']['radius'] = 1.0000000002
other = sources_resolve(changed)
assert other.primitive_packet()['half_extents'] == source.primitive_packet()['half_extents']
assert other.profile_content_key != key
assert source.profile_content_key == key
"#,
    );
}

#[test]
fn source_recipe_packets_reject_coercible_numbers_and_return_native_placement() {
    execute(
        r#"
assert sources_recipe({'kind':'PLACE', 'value':[2,3,4], 'axes':[False,False,True]}) == [0,0,4]
assert sources_recipe({'kind':'MOVE', 'center':[2,3,4], 'place':[1,0,2], 'share':-1}) == [1,3,2]
for value in (True, '2', float('inf')):
    try:
        sources_recipe({'kind':'PLACE', 'value':[value,0,0], 'axes':[True,True,True]})
    except ValueError as issue:
        assert issue.code == 'SOURCE_INPUT'
    else:
        raise AssertionError('coercible/nonfinite source recipe was accepted')
"#,
    );
}

#[test]
fn field_switch_packets_keep_strict_numeric_state_and_complete_writes() {
    execute(
        r#"
import copy
state = {
    'primitive_type':'BOX', 'function_variant':'', 'half_extents':[1,1,1],
    'bbox_center':[0,0,0], 'place':[0,0,0], 'cone_cap':1, 'taper':0,
    'rounding':0, 'profile':0, 'chamfer_smooth':0, 'bevel':0,
    'bevel_profile':0, 'bevel_chamfer_smooth':0, 'prism_sides':6,
    'major_radius':.7, 'minor_radius':.3, 'ngon_depth':1, 'tube_radius':.2,
    'curve_depth':1, 'revolve_angle':6.283185307179586, 'twists':[0,0],
    'section':{'kind':'POLYGON','sides':6}, 'lathe_source':'POINTS',
    'path':{'points':[]}, 'path_raw':[], 'ngon':[]}
request = {'kind':'FIELD_SWITCH', 'request':{'op':'FILL', 'state':state,
    'source':'BOX', 'source_section':'POLYGON',
    'destination':{'center':[1,2,3], 'half_extents':[2,3,4]},
    'reuse_path':False, 'storage':'BLENDER_F32', 'policy':{}}}
expected = copy.deepcopy(request)
packet = sources_recipe(request)
assert packet['writes'] == {'bbox_center':[1,2,3], 'half_extents':[2,3,4]}
assert request == expected
for bad in (True, '2', float('nan'), float('inf')):
    changed = copy.deepcopy(request)
    changed['request']['state']['tube_radius'] = bad
    try:
        sources_recipe(changed)
    except ValueError as issue:
        assert issue.code == 'SOURCE_INPUT'
    else:
        raise AssertionError('invalid geometry descriptor was accepted')
failed = copy.deepcopy(request)
failed['request']['destination']['half_extents'][0] = 1e100
try:
    sources_recipe(failed)
except ValueError as issue:
    assert issue.code == 'INVALID_SOURCE_RECIPE'
else:
    raise AssertionError('unrepresentable conversion returned partial writes')
assert request == expected
"#,
    );
}

#[test]
fn empty_source_ui_bounds_retain_zero_rows_and_never_change_physical_packets() {
    execute(
        r#"
policy = {'storage_f32': True, 'absolute_padding': .02, 'relative_padding': .01,
          'minimum_depth': .001, 'minimum_half_extent': .001}
source = sources_resolve({'input': {'kind': 'TEXT_FROM_PLANE', 'contours': [],
                                   'depth': 2.0, 'bounds_policy': policy}})
before = source.primitive_packet()
assert source.bounds is None and source.row_count == 0
hinted = source.with_authoring_bounds({'center': [1,2,3], 'half_extents': [4,5,6]})
assert hinted.bounds is None and hinted.row_count == 0
assert hinted.primitive_packet() == before
assert hinted.legacy_packet()['bbox_center'] == [1,2,3]
assert source.packet().get('authoring_bounds') is None
try:
    source.with_authoring_bounds({'center': [True,0,0], 'half_extents': [1,1,1]})
except ValueError as issue:
    assert issue.code == 'SOURCE_INPUT'
else:
    raise AssertionError('boolean authoring bound was accepted')
"#,
    );
}

#[test]
fn source_handles_share_identity_and_keep_the_native_path_immutable() {
    execute(
        r#"
assert HAS_NATIVE_SOURCES is True
assert SOURCES_API_VERSION == 1
assert SOURCES_BUILD_FEATURES == 'EAS3L_NATIVE_SOURCES_V1'
path = sources_build_path({'points': [[0,0,0], [3,0,0]], 'kinds': [1,1]})
first = path.packet()
assert len(first['segments']) == 1
assert first['segments'][0][0] == [0,0,0]
assert first['segments'][0][3] == [3,0,0]
first['segments'][0][0][0] = 100
assert path.packet()['segments'][0][0] == [0,0,0]
assert path.identity == path.identity
tube = sources_resolve({'input':{'kind':'TUBE', 'path':{'points':[[0,0,0],[3,0,0]], 'kinds':[1,1]}, 'radius':0.2}})
first_view, second_view = tube.path, tube.path
assert first_view is not second_view
assert first_view == second_view and hash(first_view) == hash(second_view)
assert first_view != path and first_view != 'a path'
moved = tube.with_matrix([1.,0.,0.,0., 0.,1.,0.,0., 0.,0.,1.,0., 5.,0.,0.,1.])
assert moved.path == first_view and hash(moved.path) == hash(first_view)
try:
    path.identity = 8
except AttributeError:
    pass
else:
    raise AssertionError('native path handle became mutable')
requests = [{'kind':'SPAN_MIDPOINT', 'span':0}, {'kind':'END_DIRECTION', 'end':0}]
assert path.query_many(requests) == [path.query(value) for value in requests]
assert sources_query_many([{'kind':'SIGNED_AREA','points':[[0,0],[1,0],[1,1],[0,1]]}]) == [1.0]
"#,
    );
}

#[test]
fn source_bridge_retains_the_analytic_screw_descriptor_and_batches_resolution() {
    execute(
        r#"
spec = {'input': {'kind':'SCREW', 'core_radius':.8, 'thread_depth':.2,
    'pitch':.6, 'length':2.4, 'bevel':.2}}
source = sources_resolve(spec)
assert source.primitive_packet()['prim_type'] == 16
assert source.path is None
spline = source.spline_packet()
assert spline['kind'] == 'screw'
assert spline['poly_verts'] == [[.8,.2],[.6,2.4],[.2,0.0]]
batch = sources_resolve_many([spec, spec])
assert len(batch) == 2
assert [entry.primitive_packet() for entry in batch] == [source.primitive_packet()] * 2
assert [entry.spline_packet() for entry in batch] == [spline, spline]
assert sources_resolve_many([]) == []
assert sources_query_many([]) == []
"#,
    );
}

#[test]
fn source_bridge_rejects_coercible_numbers_and_invalid_batches_without_partial_results() {
    execute(
        r#"
bad_paths = [
    {'points': [[True,0,0],[1,0,0]]},
    {'points': [[float('nan'),0,0],[1,0,0]]},
    {'points': [[0,0,0],[1,0,0]], 'cyclic': 1},
    {'points': [[0,0,0],[1,0,0]], 'unexpected': 1},
]
for spec in bad_paths:
    try:
        sources_build_path(spec)
    except ValueError as issue:
        assert issue.code == 'SOURCE_INPUT', (spec, issue.code)
    else:
        raise AssertionError(('invalid source accepted', spec))
path = sources_build_path({'points': [[0,0,0],[1,0,0]]})
for request in ({'kind':'SPLIT_SPAN','span':0,'t':True},
                {'kind':'SAMPLE_PATH','per_segment':True}):
    try:
        path.query(request)
    except ValueError as issue:
        assert issue.code == 'SOURCE_INPUT'
    else:
        raise AssertionError(('coerced path query', request))
try:
    sources_resolve_many([
        {'input':{'kind':'ELLIPSOID','half_extents':[1,1,1]}},
        {'input':{'kind':'ELLIPSOID','half_extents':[True,1,1]}},
    ])
except ValueError as issue:
    assert issue.code == 'SOURCE_INPUT'
else:
    raise AssertionError('invalid batch returned a partial source list')
"#,
    );
}

#[test]
fn source_assets_keep_owned_samples_and_export_explicit_shared_payloads() {
    execute(
        r#"
import numpy as np
samples = np.arange(8, dtype=np.float32)
metadata = {'hash': 319, 'dims': [2,2,2], 'origin': [-1,-1,-1], 'spacing': 2.0,
    'surface': {'center': [0,0,0], 'half_extents': [.5,.5,.5]}}
asset = NativeGridAsset.from_samples(samples, metadata)
samples[0] = 100
assert asset.samples()[0] == 0
copied = asset.samples()
copied[0] = 200
assert asset.samples()[0] == 0
table = NativeSourceAssets([('grid', asset), ('alias', asset)])
assert table.grid('grid').identity == asset.identity == table.grid('alias').identity
spec = {'input': {'kind': 'MESH', 'asset_id': 'grid'}}
source = sources_resolve(spec, table)
assert source.primitive_packet()['prim_type'] == 13
assert source.with_controls({}).packet()['required_assets'] == source.packet()['required_assets']
description = {'version':1, 'output_id':'mesh', 'nodes':[
    {'id':'mesh', 'op':{'kind':'SOURCE', 'source':spec}}]}
evaluator, minimum, maximum = sources_compile(description, table)
# Grid origin is the lower cell corner: spacing2 puts samples at0 and2.
# The unchanged cpu_compile grid contract checks these same two positions.
assert evaluator.evaluate_single((0,0,0)) == 0.0
# The midpoint lies outside the deliberately small authored surface bounds;
# use the cull-free API, as the independent CPU grid interpolation oracle does.
points = np.asarray([[0,0,0], [1,1,1]], dtype=np.float64)
assert evaluator.evaluate_exact(points).tolist() == [0.0, 3.5]
data, required = sources_export(description, table)
assert data[:8] == b'ESDL\x15\x00\x00\x00'
assert len(required) == 1 and required[0].identity == asset.identity
assert required[0].metadata() == metadata
try:
    sources_resolve(spec)
except ValueError as issue:
    assert issue.code == 'MISSING_PAYLOAD'
else:
    raise AssertionError('missing grid substituted geometry')
bad = {**metadata, 'hash': True}
try:
    NativeGridAsset.from_samples(samples, bad)
except ValueError as issue:
    assert issue.code == 'SOURCE_INPUT'
else:
    raise AssertionError('boolean grid hash was coerced')
"#,
    );
}
