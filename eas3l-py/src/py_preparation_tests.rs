use super::*;
use std::ffi::CString;

fn execute(source: &str) {
    Python::attach(|py| {
        let module = PyModule::new(py, "native_preparation_contract").unwrap();
        register(&module).unwrap();
        py.run(&CString::new(source).unwrap(), Some(&module.dict()), None)
            .unwrap();
    });
}

#[test]
fn native_preparation_keeps_viewport_floor_an_explicit_policy() {
    execute(
        r#"
assert HAS_NATIVE_PREPARATION is True
assert PREPARATION_API_VERSION == 1
assert PREPARATION_BUILD_FEATURES == 'EAS3L_NATIVE_PREPARATION_V1'
source = {'op': 'SMOOTH_BLEND', 'use_smooth': True, 'radius': 5e-5}
assert preparation_prepare(source) == 5e-5
assert preparation_prepare({**source, 'policy': {'smooth_blend_floor': 2e-4}}) == 2e-4
assert preparation_prepare({**source, 'use_smooth': False,
    'policy': {'smooth_blend_floor': 2e-4}}) == 0.0
requests = [source, {**source, 'use_smooth': False},
    {**source, 'policy': {'smooth_blend_floor': 2e-4}}]
assert preparation_prepare_many(requests) == [5e-5, 0.0, 2e-4]
assert preparation_prepare_many([]) == []
"#,
    );
}

#[test]
fn native_smooth_resolver_keeps_first_visit_and_local_inheritance() {
    execute(
        r#"
resolver = NativeSmoothResolver()
root = resolver.enter('root', [{'radius': 0.3, 'profile': 2.0,
    'chamfer': 0.01, 'override_all': False}])
assert root['first_visit'] is True
assert root['context']['blend'] == 0.3
child = resolver.enter('child', [], root['context'])
assert child['first_visit'] is True and child['context'] == root['context']
again = resolver.enter('child', [{'radius': 1.0}], None)
assert again['first_visit'] is False and again['context'] == root['context']
local = resolver.enter('local', [{'radius': 0.2}, {'radius': 0.0}], root['context'])
assert local['context']['blend'] == 0.2
disabled = resolver.enter('disabled', [{'radius': 0.0}], root['context'])
assert disabled['context'] == root['context']
"#,
    );
}

#[test]
fn native_preparation_rejects_coercible_numbers_and_unbounded_containers() {
    execute(
        r#"
import numpy as np

cycle = []
cycle.append(cycle)
for source in [cycle, {'op': 'UNKNOWN'}] + [
    {'op': 'SMOOTH_BLEND', 'use_smooth': True, 'radius': value}
    for value in (True, np.bool_(True), '0.1', float('nan'), float('inf'))
]:
    try:
        preparation_prepare(source)
    except ValueError as issue:
        assert issue.code == 'PREPARATION_INPUT'
    else:
        raise AssertionError(('invalid preparation request accepted', source))
resolver = NativeSmoothResolver()
try:
    resolver.enter('bad', [{'radius': True}])
except ValueError as issue:
    assert issue.code == 'PREPARATION_INPUT'
else:
    raise AssertionError('coerced smoothing declaration accepted')
assert resolver.enter('bad', [{'radius': 0.2}])['first_visit'] is True
"#,
    );
}
