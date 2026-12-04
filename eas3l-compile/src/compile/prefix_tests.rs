use super::*;

fn boolean(source: i32, target: i32, operation: i32) -> RawModifier {
    RawModifier {
        modifier_type: MOD_BOOLEAN,
        source_idx: source,
        target_idx: target,
        operation,
        ..Default::default()
    }
}

#[test]
fn labels_and_costs_keep_the_independent_balanced_fold_counts() {
    // Five primitive leaves and four joins; the second heavy target is
    // evaluated while the root accumulator is live: label 3, cost 9.
    let input = [
        boolean(0, 1, 0),
        boolean(0, 2, 0),
        boolean(1, 3, 0),
        boolean(2, 4, 0),
    ];
    let (mut modifiers, ranges) = modifier_ranges(&input, 5);
    let compiler = Compiler::new(5, &mut modifiers, &ranges);
    assert_eq!(compiler.prefix_label(0, &HashSet::new(), false), 3);
    assert_eq!(compiler.prefix_cost(0, &HashSet::new(), false), 9);
    assert_eq!(
        compiler.measure_prefix(
            PrefixKey {
                source: 0,
                end_exclusive: 1,
                hull: false
            },
            &HashSet::new(),
            Metric::Label
        ),
        2
    );
    assert_eq!(
        compiler.measure_prefix(
            PrefixKey {
                source: 0,
                end_exclusive: 1,
                hull: false
            },
            &HashSet::new(),
            Metric::Cost
        ),
        5
    );
}

#[test]
fn hull_cycle_cost_and_leaf_fallback_remain_distinct_from_normal_reuse() {
    let mut carve = boolean(0, 1, BOOL_OP_SUBTRACT);
    carve.material_blend = -1.0;
    let input = [
        carve,
        boolean(1, 0, 0),
        RawModifier {
            modifier_type: MOD_SOLIDIFY,
            source_idx: 1,
            blend: 0.125,
            ..Default::default()
        },
    ];
    let (mut modifiers, ranges) = modifier_ranges(&input, 2);
    let compiler = Compiler::new(2, &mut modifiers, &ranges);
    assert_eq!(compiler.prefix_label(0, &HashSet::new(), false), 2);
    assert_eq!(compiler.prefix_cost(0, &HashSet::new(), false), 5);
    assert_eq!(compiler.prefix_label(0, &HashSet::new(), true), 1);
    assert_eq!(compiler.prefix_cost(0, &HashSet::new(), true), 1);
    assert_eq!(compiler.prefix_cost(0, &HashSet::from([0]), false), 1);
}

#[test]
fn a_shorter_source_prefix_is_not_an_active_whole_source_cycle() {
    let whole = PrefixKey {
        source: 3,
        end_exclusive: 12,
        hull: false,
    };
    let path = HashSet::from([whole]);
    assert!(active(
        &path,
        PrefixKey {
            hull: true,
            ..whole
        }
    ));
    assert!(!active(
        &path,
        PrefixKey {
            end_exclusive: 11,
            ..whole
        }
    ));
    assert!(!active(&path, PrefixKey { source: 4, ..whole }));
}
