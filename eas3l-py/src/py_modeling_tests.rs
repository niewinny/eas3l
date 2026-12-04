use super::*;
use std::ffi::CString;

fn execute(source: &str) {
    Python::attach(|py| {
        let module = PyModule::new(py, "native_modeling_contract").unwrap();
        register(&module).unwrap();
        module.add_class::<SDFEvaluator>().unwrap();
        py.run(&CString::new(source).unwrap(), Some(&module.dict()), None)
            .unwrap();
    });
}

#[test]
fn typed_modeling_direct_compile_matches_native_esdl_and_keeps_sources_immutable() {
    execute(
        r#"
import copy
import struct
import numpy as np

assert HAS_NATIVE_MODELING is True
assert MODELING_API_VERSION == 1
assert MODELING_BUILD_FEATURES == 'EAS3L_NATIVE_MODELING_V1'

description = {'version': 1, 'output_id': 'result', 'nodes': [
    {'id': 'block', 'op': {'kind': 'PRIMITIVE', 'primitive': {
        'kind': 'BOX', 'size': [4.0, 4.0, 4.0]}}},
    {'id': 'cutter', 'op': {'kind': 'PRIMITIVE', 'primitive': {
        'kind': 'SPHERE', 'radius': 1.0}}},
    {'id': 'result', 'op': {'kind': 'BOOLEAN', 'left': 'block',
        'right': 'cutter', 'operation': 'DIFFERENCE'}},
]}
original = copy.deepcopy(description)
direct, minimum, maximum = modeling_compile(description)
assert isinstance(direct, SDFEvaluator)
packet = modeling_esdl(description)
assert type(packet) is bytes
assert packet[:4] == b'ESDL'
assert struct.unpack_from('<I', packet, 4)[0] == 21
assert packet == modeling_esdl(description)
decoded, low, high, scopes = SDFEvaluator.from_esdl(packet)
assert low == minimum and high == maximum
assert all(low <= -2.0 for low in minimum)
assert all(high >= 2.0 for high in maximum)
points = np.array(((0.0, 0.0, 0.0), (1.5, 0.0, 0.0),
                   (3.0, 0.0, 0.0)), dtype=np.float64)
for point, expected, a, b in zip(points, (1.0, -0.5, 1.0),
        direct.evaluate_exact(points), decoded.evaluate_exact(points)):
    assert abs(a - expected) < 1e-6, (point, a, expected)
    assert abs(a - b) < 1e-12, (point, a, b)
assert original == description
"#,
    );
}

#[test]
fn typed_modeling_preserves_modifier_order_on_accumulated_boolean_results() {
    execute(
        r#"
import numpy as np

source = [
    {'id': 'block', 'op': {'kind': 'PRIMITIVE', 'primitive': {
        'kind': 'BOX', 'half_extents': [2.0, 2.0, 2.0]}}},
    {'id': 'cutter', 'op': {'kind': 'PRIMITIVE', 'primitive': {
        'kind': 'SPHERE', 'half_extents': [1.0, 1.0, 1.0]}}},
]
after = {'version': 1, 'output_id': 'shell', 'nodes': source + [
    {'id': 'cut', 'op': {'kind': 'BOOLEAN', 'left': 'block',
        'right': 'cutter', 'operation': 'DIFFERENCE'}},
    {'id': 'shell', 'op': {'kind': 'MODIFIER', 'child': 'cut',
        'modifier': {'kind': 'SOLIDIFY', 'thickness': 0.2}}},
]}
before = {'version': 1, 'output_id': 'cut', 'nodes': source + [
    {'id': 'shell', 'op': {'kind': 'MODIFIER', 'child': 'block',
        'modifier': {'kind': 'SOLIDIFY', 'thickness': 0.2}}},
    {'id': 'cut', 'op': {'kind': 'BOOLEAN', 'left': 'shell',
        'right': 'cutter', 'operation': 'DIFFERENCE'}},
]}
after_field = modeling_compile(after)[0]
before_field = modeling_compile(before)[0]
surface = np.array(((1.05, 0.0, 0.0),), dtype=np.float64)
# Native Solidify keeps the source surface and extends inward by thickness.
assert abs(after_field.evaluate_exact(surface)[0] - (-0.05)) < 1e-6
assert abs(before_field.evaluate_exact(surface)[0] - 0.75) < 1e-6
points = np.array(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                   (1.95, 0.0, 0.0), (4.0, 0.0, 0.0)), dtype=np.float64)
for description, field in ((after, after_field), (before, before_field)):
    decoded = SDFEvaluator.from_esdl(modeling_esdl(description))[0]
    np.testing.assert_array_equal(field.evaluate_exact(points),
                                  decoded.evaluate_exact(points))
"#,
    );
}

#[test]
fn typed_modeling_rejects_coercible_numbers_and_invalid_source_graphs() {
    execute(
        r#"
import copy
import numpy as np

valid = {'version': 1, 'output_id': 'body', 'nodes': [
    {'id': 'body', 'op': {'kind': 'PRIMITIVE', 'primitive': {
        'kind': 'BOX', 'half_extents': [2.0, 2.0, 2.0]}}},
]}
invalid = []
for value in (True, np.bool_(True), '2', float('nan'), float('inf')):
    item = copy.deepcopy(valid)
    item['nodes'][0]['op']['primitive']['half_extents'][0] = value
    invalid.append((item, 'MODELING_DESCRIPTION'))
for value in (True, 2, 1.5):
    item = copy.deepcopy(valid)
    item['version'] = value
    invalid.append((item, 'UNSUPPORTED_VERSION' if value == 2 else 'MODELING_DESCRIPTION'))
item = copy.deepcopy(valid)
item['nodes'].append(copy.deepcopy(item['nodes'][0]))
invalid.append((item, 'DUPLICATE_ID'))
item = copy.deepcopy(valid)
item['output_id'] = 'absent'
invalid.append((item, 'MISSING_OUTPUT'))
item = copy.deepcopy(valid)
item['nodes'][0]['op']['primitive']['size'] = [4.0, 4.0, 4.0]
invalid.append((item, 'INVALID_DIMENSIONS'))
item = copy.deepcopy(valid)
item['nodes'].append({'id': 'disconnected', 'op': {
    'kind': 'MODIFIER', 'child': 'absent',
    'modifier': {'kind': 'SOLIDIFY', 'thickness': 0.2}}})
invalid.append((item, 'MISSING_INPUT'))
item = copy.deepcopy(valid)
item['nodes'].append({'id': 'disconnected', 'op': {
    'kind': 'MODIFIER', 'child': 'disconnected',
    'modifier': {'kind': 'SOLIDIFY', 'thickness': 0.2}}})
invalid.append((item, 'CYCLE'))
for call in (modeling_compile, modeling_esdl):
    for description, expected_code in invalid:
        try:
            call(description)
        except ValueError as issue:
            assert issue.code == expected_code, (issue.code, expected_code)
        else:
            raise AssertionError(('invalid description accepted', call, description))
# Failed calls have no resident mutable state and cannot poison a valid source.
assert modeling_compile(valid)[0].evaluate_single((0.0, 0.0, 0.0)) < 0.0
"#,
    );
}

#[test]
fn typed_modeling_rejects_cyclic_and_excessively_nested_python_containers() {
    execute(
        r#"
list_cycle = []
list_cycle.append(list_cycle)
dict_cycle = {}
dict_cycle['self'] = dict_cycle
mutual_list = []
mutual_list.append({'next': mutual_list})
deep_list = 0
deep_dict = 0
for _ in range(129):
    deep_list = [deep_list]
    deep_dict = {'next': deep_dict}
for call in (modeling_compile, modeling_esdl):
    for container in (list_cycle, dict_cycle, mutual_list, deep_list, deep_dict):
        try:
            call(container)
        except ValueError as issue:
            assert issue.code == 'MODELING_DESCRIPTION'
            assert 'nesting exceeds 128 levels' in str(issue)
        else:
            raise AssertionError('unbounded source container accepted')
valid = {'version': 1, 'output_id': 'body', 'nodes': [
    {'id': 'body', 'op': {'kind': 'PRIMITIVE', 'primitive': {
        'kind': 'BOX', 'size': [4.0, 4.0, 4.0]}}},
]}
assert modeling_compile(valid)[0].evaluate_single((0.0, 0.0, 0.0)) < 0.0
"#,
    );
}

#[test]
fn strict_source_value_retains_valid_nesting_and_scalar_types() {
    let duplicate = serde_json::from_str::<eas3l_kernel::sketch::json::StrictValue>(
        r#"{"nested":{"same":1,"same":2}}"#,
    )
    .err()
    .unwrap();
    assert!(duplicate.to_string().contains("duplicate JSON key: same"));
    Python::attach(|py| {
        let globals = pyo3::types::PyDict::new(py);
        py.run(
                c"value = {'nested': [True, {'zero': -0.0, 'count': 3, 'data': [1.25, None]}]}\nlimit = 7\nfor _ in range(128):\n    limit = [limit]",
                Some(&globals),
                None,
            )
            .unwrap();
        let value: serde_json::Value =
            from_python(&globals.get_item("value").unwrap().unwrap(), "SOURCE_VALUE").unwrap();
        assert_eq!(value["nested"][0], serde_json::Value::Bool(true));
        assert_eq!(
            value["nested"][1]["zero"].as_f64().unwrap().to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(value["nested"][1]["count"].as_u64(), Some(3));
        assert_eq!(value["nested"][1]["data"][0].as_f64(), Some(1.25));
        assert!(value["nested"][1]["data"][1].is_null());
        let nested: serde_json::Value =
            from_python(&globals.get_item("limit").unwrap().unwrap(), "SOURCE_VALUE").unwrap();
        let mut leaf = &nested;
        for _ in 0..128 {
            leaf = &leaf[0];
        }
        assert_eq!(leaf.as_u64(), Some(7));
    });
}
