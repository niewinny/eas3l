//! Python run against `eas3l_native.sketch` inside the bindings' Rust tests: the
//! geometry against the frozen oracle, a profile's solid specification as the
//! source resolver reads it, the classes' identity and immutability, and an
//! editing session from an empty workspace through undo and redo.
use pyo3::prelude::*;
use std::ffi::CString;

#[test]
fn ordered_authoring_metadata_is_detached_and_preserved_by_value_operations() {
    run(
        r#"
import copy
from eas3l_native import sketch as g
blank = g.create_sketch('tape')
legacy = blank.to_json()
assert 'tape' not in blank.to_packet()
assert copy.replace(blank).to_json() == legacy
tool = g.DrawingSession('RECTANGLE', blank.document)
tool.confirm((-10., -5.))
intent = tool.confirm((10., 5.))
model = g.apply_drawing(blank, intent, 'rectangle', linear=True)
assert model.version == 2
entries = g.tape_entries(model)
assert isinstance(entries, tuple) and isinstance(entries[0]['source_ids'], tuple)
assert entries[0]['id'] == 'rectangle' and entries[0]['is_base']
assert entries[0]['join_id']
original = model.to_json()
detached = model.tape
detached['entries'][0]['boolean'] = 'DIFFERENCE'
entries[0]['side'] = 'RIGHT'
assert model.to_json() == original
assert g.tape_entries(model)[0]['side'] == 'MIDDLE'
cloned = copy.replace(model)
assert cloned == model and hash(cloned) == hash(model)
assert cloned.tape == model.tape and cloned.version == 2
assert model.revised() is model
rebuilt = g.SketchModel(model.document, model.operations, model.output_id, model.constraints, model.name, tape=model.tape, version=model.version)
assert rebuilt == model and hash(rebuilt) == hash(model)
inferred = g.SketchModel(model.document, model.operations, model.output_id, model.constraints, model.name, tape=model.tape)
assert inferred == model and inferred.version == 2
for version in (0, 1, 99):
    try:
        g.SketchModel(model.document, model.operations, model.output_id, model.constraints, model.name, tape=model.tape, version=version)
    except ValueError as error:
        assert error.code == 'UNSUPPORTED_SCHEMA'
    else:
        raise AssertionError(f'explicit version {version} was overwritten by inference')
for invalid in (None, True, 2.0):
    try:
        g.SketchModel(model.document, model.operations, model.output_id, model.constraints, model.name, tape=model.tape, version=invalid)
    except ValueError as error:
        assert error.code == 'INVALID_SCHEMA'
    else:
        raise AssertionError(f'accepted invalid model version {invalid!r}')
packet = model.to_packet()
packet['tape']['entries'][0]['blend_width'] = -0.0
negative_zero = g.SketchModel.from_packet(packet)
assert negative_zero == model and hash(negative_zero) == hash(model)
packet['version'] = 1
try:
    g.SketchModel.from_packet(packet)
except ValueError as error:
    assert error.code == 'UNSUPPORTED_SCHEMA'
else:
    raise AssertionError('v1 accepted v2 authoring metadata')
print('EASEL_SKETCH_ORDERED_TAPE_VALUES: PASS', flush=True)
"#,
        "<embedded Rust sketch ordered authoring contract>",
    );
}

/// The module as a wheel would load it, with the repository on the path.
fn run(source: &str, file: &str) {
    Python::initialize();
    Python::attach(|py| {
        let module = PyModule::new(py, "eas3l_native").unwrap();
        crate::register(&module).unwrap();
        module.add("__file__", file).unwrap();
        let sys = py.import("sys").unwrap();
        let modules = sys.getattr("modules").unwrap();
        modules.set_item("eas3l_native", &module).unwrap();
        modules
            .set_item("eas3l_native.sketch", module.getattr("sketch").unwrap())
            .unwrap();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        sys.getattr("path")
            .unwrap()
            .call_method1("insert", (0, root.to_str().unwrap()))
            .unwrap();
        py.run(&CString::new(source).unwrap(), None, None).unwrap();
    });
}

#[test]
fn geometry_refuses_bad_numbers_and_matches_the_frozen_oracle() {
    run(
        r#"
import math
import numpy as np
from eas3l_native import sketch as g
from tests.oracles.easel2d import geometry as oracle
def rejected(operation):
    try:
        operation()
    except ValueError:
        return
    raise AssertionError('geometry accepted an invalid number')
circle = g.Circle2((0., 0.), 2.)
frame = g.RigidPlaneFrame()
for invalid in (True, np.bool_(True), '1', float('nan'), float('inf')):
    rejected(lambda: g.Circle2((0., 0.), invalid))
    rejected(lambda: g.Arc2.from_sagitta((-1., 0.), (1., 0.), invalid))
    rejected(lambda: g.RigidPlaneFrame.orthonormalized((invalid, 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    rejected(lambda: circle.distance((invalid, 0.)))
    rejected(lambda: frame.to_world_many(((invalid, 0.),)))
rejected(lambda: g.Arc2((1., 0.), (0., 1.), (0., 0.), 0))
rejected(lambda: circle.polyline(True))
for scale in (1e-3, 1., 1e6):
    a = g.Arc2.from_sagitta((-20 * scale, 10 * scale), (20 * scale, 10 * scale), 8 * scale)
    o = oracle.Arc2.from_sagitta((-20 * scale, 10 * scale), (20 * scale, 10 * scale), 8 * scale)
    for i in range(21):
        p = (i * 2.5 * scale - 25 * scale, i * .3 * scale)
        assert math.isclose(a.distance(p), o.distance(p), rel_tol=1e-12, abs_tol=1e-9 * scale)
    assert a == g.Arc2(a.start, a.end, a.center, a.clockwise) and hash(a) == hash(g.Arc2(a.start, a.end, a.center, a.clockwise))
frame = g.RigidPlaneFrame.orthonormalized((1., 2., 3.), (2., 0., 0.), (1., 3., 0.))
assert frame.to_world_many(((0., 0.), (1., 2.))) == ((1., 2., 3.), (2., 4., 3.))
assert len(g.Circle2((0., 0.), 2.).polyline(65)) == 65
assert len(g.draw_dashes((0., 0.), (8., 0.), 8)) == 4
print('EASEL_SKETCH_GEOMETRY_PARITY: PASS', flush=True)
"#,
        "<embedded Rust sketch geometry contract module>",
    );
}

#[test]
fn a_profile_source_specification_keeps_plane_units_and_authoring_data() {
    run(
        r#"
from eas3l_native import sources_resolve
from eas3l_native.sketch import (
    CircleEntity, Point, RectDomain, RigidPlaneFrame, SketchDocument, SketchModel, SketchOperation,
    compile_profile,
)
def packet_data(value):
    # Shape descriptions normalize sequence containers; scalar values and bits
    # are left untouched, matching the detached DTO contract.
    if isinstance(value, dict): return {key: packet_data(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)): return [packet_data(item) for item in value]
    return value
plane = RigidPlaneFrame((1000, -2000, 3000), (0, 1, 0), (0, 0, 1))
doc = SketchDocument('placed', plane, RectDomain((-20, -20), (20, 20)), (Point('o', (3, -4)),), (CircleEntity('circle', 'o', 2),), drawing_axis_angle=.7)
model = SketchModel(doc, (SketchOperation('disk', 'CIRCLE', sources=('circle',)),), 'disk')
profile = compile_profile(model)
program = packet_data(profile.export_program())
spec = packet_data(profile.source_spec(4, units_to_model=.001, offset=-1, cap_rounding=.25))
assert spec['matrix'] == [0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, -2, 3, 1]
assert spec['input']['kind'] == 'PROFILE'
assert spec['input']['program'] == program
assert spec['input']['units_to_model'] == .001
assert spec['input']['lift'] == dict(kind='EXTRUSION', depth=4, offset=-1, cap_rounding=.25)
resolved = sources_resolve(spec)
raw = resolved.primitive_packet()
assert raw['prim_type'] == 17 and raw['curve_plane_matrix'] is None
assert raw['curve_vert_count'] == 0 and raw['rounding'] == 0
assert resolved.spline_packet() is None and resolved.path is None
assert resolved.packet()['row_count'] == 0
assert resolved.packet()['profile_source']['program'] == program
assert packet_data(resolved.profile_source_packet()['program']) == program
assert resolved.bounds is not None
copied = resolved.profile_source_packet()
copied['program']['instructions'][0]['id'] = 'tampered'
assert packet_data(resolved.profile_source_packet()['program']) == program
assert packet_data(profile.export_program()) == program
spec['input']['program']['instructions'][0]['id'] = 'tampered'
assert packet_data(profile.source_spec(4, units_to_model=.001, offset=-1, cap_rounding=.25))['input']['program'] == program
for bad in (True, False, float('nan'), float('inf'), '1'):
    for key in ('depth', 'units_to_model', 'offset', 'cap_rounding'):
        kwargs = dict(depth=4, units_to_model=.001, offset=-1, cap_rounding=.25)
        kwargs[key] = bad
        try: profile.source_spec(**kwargs)
        except ValueError: pass
        else: raise AssertionError('source_spec accepted invalid ' + key)
for kwargs in (dict(depth=-1, units_to_model=.001), dict(depth=4, units_to_model=0), dict(depth=4, units_to_model=.001, cap_rounding=3)):
    try: profile.source_spec(**kwargs)
    except ValueError: pass
    else: raise AssertionError('source_spec accepted invalid lift or units')
"#,
        "<embedded Rust profile source adapter module>",
    );
}

#[test]
fn a_profile_source_specification_rounds_its_corners_for_one_solid() {
    run(
        r#"
from eas3l_native import sources_resolve
from eas3l_native import sketch as g
blank = g.create_sketch('plate')
tool = g.DrawingSession('RECTANGLE', blank.document)
tool.confirm((-20., -10.))
model = g.apply_drawing(blank, tool.confirm((20., 10.)), 'rectangle', linear=True)
profile = g.compile_profile(model)
def spans(spec):
    (instruction,) = spec['input']['program']['instructions']
    return [span for loop in instruction['op']['loops'] for span in loop['spans']]
def arcs(spec):
    return [span for span in spans(spec) if span['role'] == 'side_rounding']
sharp = profile.source_spec(4, units_to_model=.001)
assert len(spans(sharp)) == 4 and not arcs(sharp)
# Zero is the outline itself.
assert profile.source_spec(4, units_to_model=.001, corner_rounding=0)['input']['program'] == sharp['input']['program']
rounded = profile.source_spec(4, units_to_model=.001, cap_rounding=.5, corner_rounding=3)
assert len(spans(rounded)) == 8 and len(arcs(rounded)) == 4
for span in arcs(rounded):
    assert span['source_id'] is None and span['geometry']['kind'] == 'ARC'
    start, center = span['geometry']['start'], span['geometry']['center']
    assert abs(((start[0] - center[0]) ** 2 + (start[1] - center[1]) ** 2) ** .5 - 3) < 1e-9
# Only the outline changes: the lift, the plane and the units are the solid's own.
assert rounded['input']['lift'] == dict(kind='EXTRUSION', depth=4, offset=0, cap_rounding=.5)
assert rounded['matrix'] == sharp['matrix'] and rounded['input']['units_to_model'] == .001
resolved = sources_resolve(rounded)
assert resolved.bounds is not None and resolved.prepare_cpu() is not None
# The sketch keeps its corners: what it draws and what Blend mode offers are as they were.
assert profile.source_spec(4, units_to_model=.001)['input']['program'] == sharp['input']['program']
assert [corner['state'] for corner in g.blend_corners(profile)] == ['SHARP'] * 4
# A corner with no room takes half of its shorter side.
wide = arcs(profile.source_spec(4, units_to_model=.001, corner_rounding=25))
assert len(wide) == 4
for span in wide:
    start, center = span['geometry']['start'], span['geometry']['center']
    assert abs(((start[0] - center[0]) ** 2 + (start[1] - center[1]) ** 2) ** .5 - 10) < 1e-6
# A turn leaves the corners on its axis sharp, and rounds them all off it.
turned = profile.revolved_source_spec(units_to_model=.001, axis_u=-20, corner_rounding=3)
assert len(arcs(turned)) == 2 and turned['input']['lift'] == dict(kind='REVOLUTION', axis_u=-20, closure='MATERIAL')
assert all(span['geometry']['center'][0] > 0 for span in arcs(turned))
assert len(arcs(profile.revolved_source_spec(units_to_model=.001, axis_u=-25, corner_rounding=3))) == 4
assert not arcs(profile.revolved_source_spec(units_to_model=.001, axis_u=-20))
assert sources_resolve(turned).prepare_cpu() is not None
for bad in (True, False, float('nan'), float('inf'), '1', -1, -.5):
    for lift in (
        lambda **kw: profile.source_spec(4, units_to_model=.001, **kw),
        lambda **kw: profile.revolved_source_spec(units_to_model=.001, **kw),
    ):
        try: lift(corner_rounding=bad)
        except ValueError: pass
        else: raise AssertionError(f'a lift accepted the corner rounding {bad!r}')
"#,
        "<embedded Rust profile corner rounding module>",
    );
}

#[test]
fn sketch_values_keep_their_objects_stay_frozen_and_query_strictly() {
    run(
        r#"
import gc
import weakref
import numpy as np
from eas3l_native.sketch import (
    CircleEntity, Point, RectDomain, RigidPlaneFrame, SketchDocument, SketchModel, SketchOperation,
    Workspace, compile_profile,
)
doc = SketchDocument('native', RigidPlaneFrame(), RectDomain((-10, -10), (10, 10)), (Point('o', (0, 0)),), (CircleEntity('circle', 'o', 2),))
model = SketchModel(doc, (SketchOperation('disk', 'CIRCLE', sources=('circle',)),), 'disk')
workspace = Workspace((model,), 'native')
assert workspace.sketches[0] is model and model.document is doc
assert Workspace(workspace.sketches, None).sketch('native') is model
assert workspace.with_sketch(model).sketch('native') is model
assert workspace.sketch() is model and workspace.sketches is workspace.sketches
assert doc.points is doc.points and doc.moved_point('o', (0, 0)) is doc
assert model.revised() is model and model.revised(name='disk') is not model
profile = compile_profile(model)
assert profile.model is model
temporary = model.revised(name='temporary')
reference = weakref.ref(temporary)
del temporary
gc.collect()
assert reference() is None, 'something retains an otherwise unused model'
for obj, attribute, value in ((profile, 'output_id', 'changed'), (doc, 'id', 'x'), (model, 'name', 'x'), (workspace, 'sketches', ())):
    try: setattr(obj, attribute, value)
    except AttributeError: pass
    else: raise AssertionError('a sketch value is mutable')
np.testing.assert_allclose(profile.values(((0, 0), (3, 0))), (-2, 1))
np.testing.assert_allclose(profile.values(np.array(((0, 0), (3, 0)), dtype=np.float64)), (-2, 1))
for points in (((True, 0),), ((0, '0'),), ((float('nan'), 0),), ((0, float('inf')),), np.array(((True, False),)), np.array((('0', '1'),))):
    try: profile.values(points)
    except (ValueError, TypeError): pass
    else: raise AssertionError('profile accepted invalid query coordinates')
for packet in (dict(doc.to_packet(), revision=True), dict(doc.to_packet(), drawing_axis_angle=True)):
    try: SketchDocument.from_packet(packet)
    except ValueError: pass
    else: raise AssertionError('source accepted bool as a number')
for bad in (True, np.bool_(True), '1', float('nan'), float('inf')):
    try: profile.display_outlines(chord_error=bad)
    except ValueError: pass
    else: raise AssertionError('profile accepted an invalid numeric descriptor')
for bad in (True, False, 1.0, -1, '3'):
    try: profile.display_outlines(smooth_resolution=bad)
    except ValueError: pass
    else: raise AssertionError('profile accepted an invalid integer descriptor')
try: profile.display_outlines(chord_error=0)
except ValueError: pass
else: raise AssertionError('profile accepted an invalid chord error')
outlines = profile.display_outlines()
assert outlines
outlines.clear()
assert profile.display_outlines(), 'caller mutated a native outline'
field = model.display_field(profile)
assert field['has_field'] and field['owners'] and field['row_count'] * 16 == len(field['rows'])
assert field['bounds'] is not None and field['lone_start'] == len(field['owners'])
assert field['loop_starts'] == [0], field['loop_starts']
no_result = model.display_field(None, sources=False)
assert not no_result['has_field'] and not no_result['owners'] and no_result['bounds'] is None
assert profile.identity == profile.identity and profile.model.identity == model.identity
print('EASEL_SKETCH_VALUES_PASS')
"#,
        "<embedded Rust sketch value contract module>",
    );
}

#[test]
fn equal_sketch_values_hash_equally_across_signed_zero() {
    run(
        r#"
from eas3l_native.sketch import (
    CircleEntity, Point, RectDomain, RigidPlaneFrame, SketchDocument,
    SketchModel, SketchOperation, Workspace, compile_profile,
)

def values(zero):
    document = SketchDocument(
        'zero', RigidPlaneFrame((zero, 0., 0.)), RectDomain((-10., -10.), (10., 10.)),
        (Point('center', (zero, zero)),), (CircleEntity('circle', 'center', 2.),),
        drawing_axis_angle=zero,
    )
    model = SketchModel(document, (SketchOperation('disk', 'CIRCLE', sources=('circle',)),), 'disk')
    return document, model, Workspace((model,), 'zero'), compile_profile(model)

positive = values(0.0)
negative = values(-0.0)
for left, right in zip(positive, negative):
    assert left == right, type(left).__name__
    assert hash(left) == hash(right), type(left).__name__
    assert {left: 'found'}[right] == 'found', type(left).__name__
    assert len({left, right}) == 1, type(left).__name__
assert positive[0].to_json() != negative[0].to_json(), 'hashing changed the saved values'

def picked(zero):
    recipe = {
        'format': 'easel.region-recipe', 'version': 1, 'document_id': 'zero',
        'operation_id': 'pick', 'source_ids': ['circle'],
        'boundary_signature': [[['circle', 'circle', 1]]],
        'intervals': [{'source_id': 'circle', 'role': 'circle',
                       'parameter_start': zero, 'parameter_end': 1.0}],
        'witness': {'source_id': 'circle', 'role': 'circle',
                    'parameter': zero, 'normal_offset': 0.1},
    }
    return SketchOperation('pick', 'PICK', sources=('circle',), recipe=recipe)

left, right = picked(0.0), picked(-0.0)
assert left == right and hash(left) == hash(right)
assert {left: 'found'}[right] == 'found'
"#,
        "<embedded Rust sketch hash contract module>",
    );
}

#[test]
fn a_session_draws_constrains_snaps_and_walks_its_history() {
    run(
        r#"
from eas3l_native.sketch import (
    DrawingSession, Eas3lSession, HitResult, Projection, SelectionRef, cycle_candidate,
    guide_segments, query_snaps, solve_constraints,
)
session = Eas3lSession()
initial = session.workspace
preview = session.preview_commands([{'kind': 'CREATE_SKETCH', 'id': 'plate'}])
assert preview.valid
empty = session.commit(preview)
assert empty is preview.workspace and session.workspace is empty
document = empty.sketch().document
tool = DrawingSession('RECTANGLE', document)
assert tool.confirm((0.0, 0.0)) is None
intent = tool.confirm((4.0, 3.0))
preview = session.preview_commands([{
    'kind': 'APPLY_DRAWING', 'sketch_id': 'plate', 'id_base': 'rectangle',
    'intent': intent.to_packet(), 'driving_dimensions': {'width': 4.0, 'height': 3.0},
}])
assert preview.valid, (preview.code, preview.message)
assert preview.created['edge0'] == 'rectangle:edge0'
assert preview.report.target_error == 0.0
assert preview.report.max_residual <= 1.0
accepted = session.commit(preview)
assert accepted is not empty
model = accepted.sketch()
assert len(model.constraints) == 6
assert len(model.document.entities) == 4
projection = Projection.affine((100.0, 100.0), (0.0, 0.0))
pointer = projection.pointer_local((0.0, 0.0))
snaps = query_snaps(model.document, pointer, projection)
assert snaps[0].point_id == 'rectangle:p0'
assert snaps[0].revision == model.revision
from eas3l_native.sketch import compile_profile
middle = projection.pointer_local((200.0, 150.0))
face = compile_profile(model, model.output_id)
centre = query_snaps(model.document, middle, projection, face_profiles=[face])
assert centre[0].kind == 'CENTER' and centre[0].relation == 'face_center', centre
assert centre[0].point_id is None and centre[0].reference.kind == 'operation'
assert max(abs(a - b) for a, b in zip(centre[0].position, (2.0, 1.5))) < 1e-9, centre
assert not query_snaps(model.document, middle, projection)
try:
    query_snaps(model.document, middle, projection, face_profiles=[model])
except TypeError:
    pass
else:
    raise AssertionError('a face profile must be a CompiledProfile')
assert guide_segments(model.document, 'rectangle:edge0')
hits = (
    HitResult(SelectionRef('point', 'rectangle:p0'), (0.0, 0.0), 1.0),
    HitResult(SelectionRef('operation', 'rectangle:profile'), (0.0, 0.0), 0.0),
)
assert cycle_candidate(hits, hits[0]).reference.kind == 'operation'
assert cycle_candidate(hits, hits[1]).reference.kind == 'point'
report = solve_constraints(model.document, model.constraints).report
assert report.remaining_dof == 2, report
assert report.max_residual <= 1.0
assert session.undo() is empty
assert session.undo() is initial
assert session.redo() is empty
assert session.redo() is accepted
old = session.preview_commands([{'kind': 'SET_DRAWING_AXES', 'sketch_id': 'plate', 'angle': 0.2}])
refused = session.preview_commands([{'kind': 'SET_DRAWING_AXES', 'sketch_id': 'plate', 'angle': True}])
assert not refused.valid and refused.code == 'INVALID_SCHEMA', (refused.code, refused.message)
try:
    session.commit(old)
except ValueError as error:
    assert error.code == 'STALE_PREVIEW', error
else:
    raise AssertionError('a refused preview left an old preview committable')
assert session.workspace is accepted
print('EASEL_SKETCH_SESSION_PASS')
"#,
        "<embedded Rust sketch session contract module>",
    );
}

#[test]
fn explicit_none_is_not_a_default_for_required_sketch_values() {
    run(
        r#"
from eas3l_native.sketch import (
    ArcEntity, CircleEntity, Constraint, DrawingSession, Eas3lSession,
    LineEntity, OrderedSelection, Point, Projection, RectDomain, RigidPlaneFrame,
    Segment2, SelectionRef, SketchDocument, SketchModel, SketchOperation,
    SnapCandidate, SnapSettings, SolverOptions, Workspace, apply_drawing,
    choose_region, compile_profile, create_sketch, cycle_candidate, draw_dashes,
    query_hits, query_snaps, solve_constraints, transform_sources,
)

checks = 0
def strict_defaults(operation, fields):
    global checks
    # This call proves that failures below come from explicit None, not from
    # an otherwise invalid fixture or an omitted argument becoming required.
    operation()
    for field in fields:
        try:
            operation(**{field: None})
        except (TypeError, ValueError):
            checks += 1
        else:
            raise AssertionError(f'{operation}: accepted None for {field}')

frame = RigidPlaneFrame()
domain = RectDomain((-10, -10), (10, 10))
strict_defaults(RigidPlaneFrame, ('origin', 'x_axis', 'y_axis'))
strict_defaults(lambda **kw: frame.to_world((0, 0), **kw), ('depth',))
strict_defaults(lambda **kw: frame.to_world_many(((0, 0),), **kw), ('depth',))
segment = Segment2((0, 0), (1, 0))

strict_defaults(lambda **kw: Point('p', (0, 0), **kw), ('role',))
strict_defaults(lambda **kw: LineEntity('line', 'a', 'b', **kw), ('construction', 'extension'))
strict_defaults(lambda **kw: CircleEntity('circle', 'p', 2, **kw), ('construction',))
strict_defaults(lambda **kw: ArcEntity('arc', 'a', 'b', 'p', True, **kw), ('construction', 'extension'))
strict_defaults(lambda **kw: SketchOperation('disk', 'CIRCLE', sources=('circle',), **kw), ('inputs', 'rings', 'blend_width'))
strict_defaults(lambda **kw: SketchOperation('path', 'PATH', rings=(('line',),), **kw), ('sources',))
strict_defaults(lambda **kw: Constraint('horizontal', 'HORIZONTAL', ('line',), **kw), ('mode', 'provenance', 'datum', 'datum_angle'))

strict_defaults(lambda **kw: SketchDocument('empty', frame, domain, **kw), ('points', 'entities', 'drawing_axis_angle', 'revision'))
document = SketchDocument('s', frame, domain, (Point('p', (0, 0)),), (CircleEntity('circle', 'p', 2),))
strict_defaults(lambda **kw: SketchModel(document, **kw), ('operations', 'constraints', 'name'))
strict_defaults(Workspace, ('sketches',))
strict_defaults(SolverOptions, ('length_tolerance', 'angle_tolerance', 'rank_tolerance', 'max_iterations', 'target_iterations'))
strict_defaults(lambda **kw: solve_constraints(document, **kw), ('constraints', 'exact_targets'))

reference = SelectionRef('point', 'p')
strict_defaults(lambda **kw: SelectionRef('point', 'p', **kw), ('subpart',))
strict_defaults(OrderedSelection, ('refs',))
strict_defaults(lambda **kw: OrderedSelection().updated((), **kw), ('mode',))
strict_defaults(SnapSettings, ('acquire_px', 'release_px', 'enabled_kinds', 'priority_band_px', 'point_acquire_px', 'point_release_px'))
strict_defaults(lambda **kw: SnapCandidate('POINT', (0, 0), reference, 0, 's', 0, **kw), ('solution',))
projection = Projection.affine()
strict_defaults(lambda **kw: query_snaps(document, (0, 0), projection, **kw), ('exclude_ids', 'stretched_ids'))
strict_defaults(lambda **kw: query_hits(document, (0, 0), projection, **kw), ('exclude_ids', 'allowed_kinds'))
strict_defaults(lambda **kw: cycle_candidate((), **kw), ('step',))
strict_defaults(lambda **kw: DrawingSession('LINE', document, **kw), ('preselection',))

blank = create_sketch('draw')
tool = DrawingSession('RECTANGLE', blank.document)
assert tool.confirm((0, 0)) is None
intent = tool.confirm((4, 3))
strict_defaults(lambda **kw: apply_drawing(blank, intent, 'rectangle', **kw), ('boolean',))
rectangle = apply_drawing(blank, intent, 'rectangle')
strict_defaults(lambda **kw: choose_region(rectangle, (1, 1), 'region', **kw), ('restrict_to_output',))
strict_defaults(lambda **kw: transform_sources(rectangle, (), **kw), ('translation', 'angle', 'scale', 'pivot', 'exact'))
profile = compile_profile(rectangle)
strict_defaults(lambda **kw: profile.source_spec(4, units_to_model=.001, **kw), ('offset', 'cap_rounding', 'corner_rounding'))
strict_defaults(lambda **kw: profile.revolved_source_spec(units_to_model=.001, **kw), ('axis_u', 'corner_rounding'))
assert checks == 62, checks

# These six arguments already treated None as their default in v6.
assert segment.closest_point((0, 1), support=None) == segment.closest_point((0, 1))
assert segment.distance((0, 1), support=None) == segment.distance((0, 1))
assert draw_dashes((0, 0), (8, 0), count=None) == draw_dashes((0, 0), (8, 0))
assert Projection.affine(scale=None).project((2, 3)) == projection.project((2, 3))
assert Projection.affine(offset=None).project((2, 3)) == projection.project((2, 3))
assert query_hits(document, (0, 0), projection, radius_px=None) == query_hits(document, (0, 0), projection)

# None remains meaningful for optional fields, automatic polyline size,
# source/profile selection, and clearing a drawing's typed number.
assert Constraint('horizontal', 'HORIZONTAL', ('line',), value=None).value is None
assert SketchOperation('circle', 'CIRCLE', sources=('circle',), recipe=None).recipe is None
assert SketchModel(document, output_id=None).output_id is None
assert Workspace(active_sketch_id=None).active_sketch_id is None
assert SnapSettings(grid_step=None).grid_step is None
assert segment.polyline(count=None)
assert solve_constraints(document, point_targets=None, options=None).success
assert compile_profile(rectangle, output_id=None).output_id == rectangle.output_id
assert Eas3lSession(workspace=None).workspace.active_sketch_id is None
line = DrawingSession('LINE', document)
line.set_numeric('length', None)
print('EASEL_SKETCH_EXPLICIT_NONE: PASS', checks)
"#,
        "<embedded Rust sketch argument default contract module>",
    );
}

#[test]
fn offsets_make_closed_curves_and_vertices_with_their_handles() {
    run(
        r#"
import math
from eas3l_native.sketch import (
    DrawingSession, Eas3lSession, compile_profile, offset_curve_frame, offset_face_frame,
    offset_vertex_frame, profile_faces,
)
session = Eas3lSession()
session.commit(session.preview_commands([{'kind': 'CREATE_SKETCH', 'id': 'plate'}]))
tool = DrawingSession('RECTANGLE', session.workspace.sketch().document)
tool.confirm((0.0, 0.0))
intent = tool.confirm((4.0, 2.0))
session.commit(session.preview_commands([{
    'kind': 'APPLY_DRAWING', 'sketch_id': 'plate', 'id_base': 'r', 'intent': intent.to_packet(),
}]))
model = session.workspace.sketch()
edges = [entity.id for entity in model.document.entities]
anchor, normal = offset_curve_frame(model, edges)
assert math.isclose(abs(normal[0]) + abs(normal[1]), 1.0), normal
assert offset_curve_frame(model, []) is None
preview = session.preview_commands([{
    'kind': 'OFFSET_CURVES', 'sketch_id': 'plate', 'sources': edges, 'distance': 0.5,
    'both_sides': True, 'gap_fill': 'ROUND', 'id_base': 'o',
}])
assert preview.valid, (preview.code, preview.message)
assert float(preview.created['offset_distance']) == 0.5
assert len(preview.workspace.sketch().document.entities) == 4 + 8 + 4
refused = session.preview_commands([{
    'kind': 'OFFSET_CURVES', 'sketch_id': 'plate', 'sources': edges, 'distance': -1.5,
    'gap_fill': 'NATURAL', 'id_base': 'o',
}])
assert not refused.valid and refused.code == 'OFFSET_TOO_LARGE', (refused.code, refused.message)
stopped = session.preview_commands([{
    'kind': 'OFFSET_CURVES', 'sketch_id': 'plate', 'sources': edges, 'distance': -1.5,
    'gap_fill': 'NATURAL', 'id_base': 'o', 'exact': False,
}])
assert stopped.valid and -1.0 < float(stopped.created['offset_distance']) < -0.99
profile = compile_profile(model)
face = profile_faces(profile)[0]
anchor, normal = offset_face_frame(model, profile.output_id, face['key'])
assert math.isclose(anchor[0], 2.0) and math.isclose(abs(normal[1]), 1.0), (anchor, normal)
around = session.preview_commands([{
    'kind': 'OFFSET_FACES', 'sketch_id': 'plate',
    'faces': [{'operation_id': profile.output_id, 'key': face['key']}],
    'distance': 1.0, 'gap_fill': 'NATURAL', 'id_base': 'g',
}])
assert around.valid, (around.code, around.message)
# A face gets plain curves around it: four lines, and the sketch's operations as they were.
made = around.workspace.sketch()
assert len(made.document.entities) == 4 + 4 and made.operations == model.operations
assert sorted(name for name in around.created if name.startswith('entity:')) == [
    'entity:0', 'entity:1', 'entity:2', 'entity:3',
]
# One edge is an open chain: a closed slot around it, two lines and two half circles of two arcs.
slot = session.preview_commands([{
    'kind': 'OFFSET_CURVES', 'sketch_id': 'plate', 'sources': edges[:1], 'distance': 0.5,
    'gap_fill': 'ROUND', 'id_base': 's',
}])
assert slot.valid, (slot.code, slot.message)
assert len(slot.workspace.sketch().document.entities) == 4 + 6
corner = model.document.points[0].id
anchor, way = offset_vertex_frame(model, [corner])
assert math.isclose(math.hypot(*way), 1.0)
cut = session.preview_commands([{
    'kind': 'OFFSET_VERTICES', 'sketch_id': 'plate', 'points': [corner], 'distance': 0.5,
    'id_base': 'v',
}])
assert cut.valid, (cut.code, cut.message)
assert len(cut.workspace.sketch().document.entities) == 6
print('EASEL_SKETCH_OFFSETS: PASS', flush=True)
"#,
        "<embedded Rust sketch offset contract module>",
    );
}

#[test]
fn sketch_geometry_is_duplicated_and_deleted() {
    run(
        r#"
from eas3l_native.sketch import DrawingSession, Eas3lSession
session = Eas3lSession()
session.commit(session.preview_commands([{'kind': 'CREATE_SKETCH', 'id': 'plate'}]))
tool = DrawingSession('RECTANGLE', session.workspace.sketch().document)
tool.confirm((0.0, 0.0))
intent = tool.confirm((4.0, 2.0))
session.commit(session.preview_commands([{
    'kind': 'APPLY_DRAWING', 'sketch_id': 'plate', 'id_base': 'r', 'intent': intent.to_packet(),
}]))
model = session.workspace.sketch()
edges = [entity.id for entity in model.document.entities]
face = next(op.id for op in model.operations if op.kind == 'PATH')
# A copy and its move are one preview: the copy's ids are known from the command's id base.
copy = session.preview_commands([{
    'kind': 'DUPLICATE_SOURCES', 'sketch_id': 'plate', 'operations': [face], 'id_base': 'c',
}])
assert copy.valid, (copy.code, copy.message)
moved = [copy.created['copy:' + edge] for edge in edges]
both = session.preview_commands([
    {'kind': 'DUPLICATE_SOURCES', 'sketch_id': 'plate', 'operations': [face], 'id_base': 'c'},
    {'kind': 'TRANSFORM_SOURCES', 'sketch_id': 'plate', 'references': moved,
     'translation': (10.0, 0.0), 'angle': 0.0, 'scale': 1.0, 'pivot': (0.0, 0.0), 'exact': False},
])
assert both.valid, (both.code, both.message)
assert both.created['copy:' + face] == copy.created['copy:' + face]
two = session.commit(both).sketch()
assert len(two.document.entities) == 8 and len(two.document.points) == 8
assert sorted(round(p.position[0], 9) for p in two.document.points) == [0.0, 0.0, 4.0, 4.0, 10.0, 10.0, 14.0, 14.0]
# The copy deleted by its face: the original stays as it was.
gone = session.preview_commands([{
    'kind': 'DELETE_SOURCES', 'sketch_id': 'plate', 'operations': [both.created['copy:' + face]],
}])
assert gone.valid, (gone.code, gone.message)
one = gone.workspace.sketch()
assert [entity.id for entity in one.document.entities] == edges
# A vertex takes its two edges; nothing named is refused.
corner = model.document.points[0].id
cut = session.preview_commands([{'kind': 'DELETE_SOURCES', 'sketch_id': 'plate', 'points': [corner]}])
assert cut.valid and len(cut.workspace.sketch().document.entities) == 6
refused = session.preview_commands([{'kind': 'DELETE_SOURCES', 'sketch_id': 'plate'}])
assert not refused.valid and refused.code == 'INVALID_DELETE', (refused.code, refused.message)
print('EASEL_SKETCH_EDITS: PASS', flush=True)
"#,
        "<embedded Rust sketch delete and duplicate contract module>",
    );
}
