//! Internal source-prefix plans. Neither planning nor emission uses the native
//! call stack for a modifier prefix or a chain of Boolean targets.
use super::*;
use std::ops::Range;

#[cfg(test)]
#[path = "prefix_tests.rs"]
mod tests;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct PrefixKey {
    pub source: i32,
    /// Number of authored modifier positions in this source's prefix.
    pub end_exclusive: usize,
    pub hull: bool,
}

impl PrefixKey {
    pub(super) fn full(source: i32, hull: bool, ranges: &[ModifierRange]) -> Self {
        Self {
            source,
            end_exclusive: ranges.get(source as usize).map_or(0, |r| r.1),
            hull,
        }
    }

    pub(super) fn range(self, ranges: &[ModifierRange], modifiers: usize) -> Range<usize> {
        let start = ranges.get(self.source as usize).map_or(0, |r| r.0);
        start.min(modifiers)..start.saturating_add(self.end_exclusive).min(modifiers)
    }
}

/// Current full-object cycles fall back across either hull mode. Retaining
/// this alias preserves Carve cycles exactly; an earlier prefix remains a
/// distinct key rather than being mistaken for a recursive whole object.
fn active(path: &HashSet<PrefixKey>, key: PrefixKey) -> bool {
    path.contains(&key)
        || path.contains(&PrefixKey {
            hull: !key.hull,
            ..key
        })
}

fn is_scope(m: &RawModifier) -> bool {
    (matches!(
        m.modifier_type,
        MOD_MIRROR
            | MOD_ARRAY
            | MOD_TWIST
            | MOD_TAPER
            | MOD_BEND
            | MOD_REVOLVE
            | MOD_EXTRUDE
            | MOD_SWEEP
    ) && !sweep_is_loft(m))
        || lattice_is_valid(m)
}

pub(super) struct PrefixPlan {
    pub(super) replay: Option<usize>,
    /// Source order; emission opens these scopes in reverse order.
    pub(super) scopes: Vec<usize>,
    pub(super) folds: Vec<usize>,
    pub(super) segments: Vec<Range<usize>>,
}

#[derive(Default)]
pub(super) struct PrefixArena {
    ids: HashMap<PrefixKey, usize>,
    pub(super) plans: Vec<PrefixPlan>,
}

impl PrefixArena {
    pub(super) fn plan(
        &mut self,
        key: PrefixKey,
        modifiers: &[RawModifier],
        ranges: &[ModifierRange],
    ) -> usize {
        // Hull mode changes fold selection, not the structural scope layout.
        let layout_key = PrefixKey { hull: false, ..key };
        if let Some(id) = self.ids.get(&layout_key) {
            return *id;
        }
        let mut plan = PrefixPlan {
            replay: None,
            scopes: vec![],
            folds: vec![],
            segments: vec![],
        };
        let mut segment_start = 0;
        let range = key.range(ranges, modifiers.len());
        plan.replay = range
            .clone()
            .rfind(|&index| modifiers[index].modifier_type == MOD_FIELD_ARRAY);
        let start = plan.replay.map_or(range.start, |index| index + 1);
        for index in start..range.end {
            if is_scope(&modifiers[index]) {
                plan.scopes.push(index);
                plan.segments.push(segment_start..plan.folds.len());
                segment_start = plan.folds.len();
            } else {
                plan.folds.push(index);
            }
        }
        plan.segments.push(segment_start..plan.folds.len());
        let id = self.plans.len();
        self.plans.push(plan);
        self.ids.insert(layout_key, id);
        id
    }
}

#[derive(Clone, Copy)]
enum Metric {
    Label,
    Cost,
}

struct MeasureFrame {
    key: PrefixKey,
    remaining: Range<usize>,
    value: usize,
}

enum MeasureJoin {
    Label,
    Cost(usize),
    LoftSource { target: PrefixKey },
    LoftTarget { source_cost: usize },
}

enum MeasureWork {
    Visit(PrefixKey),
    Scan(MeasureFrame),
    Join(MeasureFrame, MeasureJoin),
}

/// Any cost above the tape cap has the same reservation outcome. Saturation
/// stops expanding an already refused DAG; every under-cap count stays exact.
fn add_cost(a: usize, b: usize) -> usize {
    a.saturating_add(b).min(MAX_INSTRUCTIONS + 1)
}

impl Compiler<'_> {
    fn measure_prefix(&self, key: PrefixKey, seeds: &HashSet<i32>, metric: Metric) -> usize {
        let mut path: HashSet<_> = seeds
            .iter()
            .map(|&source| PrefixKey::full(source, false, self.ranges))
            .collect();
        let mut work = vec![MeasureWork::Visit(key)];
        let mut values = Vec::new();
        while let Some(task) = work.pop() {
            match task {
                MeasureWork::Visit(key) => {
                    if !self.profile_plans.is_empty() && self.profile_prefix_empty(key) {
                        values.push(0);
                        continue;
                    }
                    if active(&path, key) {
                        values
                            .push(self.source_measure(key.source, matches!(metric, Metric::Label)));
                    } else {
                        path.insert(key);
                        work.push(MeasureWork::Scan(MeasureFrame {
                            key,
                            remaining: key.range(self.ranges, self.modifiers.len()),
                            value: self.source_measure(key.source, matches!(metric, Metric::Label)),
                        }));
                    }
                }
                MeasureWork::Join(mut frame, join) => {
                    let child = values.pop().expect("one completed prefix measure");
                    match join {
                        MeasureJoin::Label => {
                            frame.value = if frame.value == child {
                                child + 1
                            } else {
                                frame.value.max(child)
                            };
                        }
                        MeasureJoin::Cost(extra) => {
                            frame.value = add_cost(frame.value, add_cost(child, extra));
                        }
                        MeasureJoin::LoftSource { target } => {
                            work.push(MeasureWork::Join(
                                frame,
                                MeasureJoin::LoftTarget { source_cost: child },
                            ));
                            work.push(MeasureWork::Visit(target));
                            continue;
                        }
                        MeasureJoin::LoftTarget { source_cost } => {
                            frame.value =
                                add_cost(frame.value, add_cost(add_cost(source_cost, child), 8));
                        }
                    }
                    work.push(MeasureWork::Scan(frame));
                }
                MeasureWork::Scan(mut frame) => {
                    let mut child = None;
                    while !matches!(metric, Metric::Cost) || frame.value <= MAX_INSTRUCTIONS {
                        let Some(index) = frame.remaining.next() else {
                            break;
                        };
                        let m = &self.modifiers[index];
                        if frame.key.hull && fold_hollows(m) {
                            continue;
                        }
                        let full = |source, hull| PrefixKey::full(source, hull, self.ranges);
                        if m.modifier_type == MOD_FIELD_ARRAY {
                            frame.value = match field_array::ArraySpec::parse(m) {
                                None => MAX_INSTRUCTIONS + 1,
                                Some(spec) => match metric {
                                    Metric::Label => frame.value.saturating_add(if spec.smooth() {
                                        spec.count - 1
                                    } else {
                                        usize::from(spec.count > 1)
                                    }),
                                    Metric::Cost => add_cost(
                                        add_cost(frame.value, 2).saturating_mul(spec.count),
                                        if spec.smooth() { 1 } else { spec.count - 1 },
                                    ),
                                },
                            };
                            continue;
                        }
                        match metric {
                            Metric::Label => {
                                if (matches!(m.modifier_type, MOD_BOOLEAN | MOD_EMBOSS)
                                    || sweep_is_loft(m))
                                    && !self.modifier_is_noop(index)
                                {
                                    child = Some((
                                        full(
                                            self.source_target(index),
                                            frame.key.hull || is_carve(m),
                                        ),
                                        MeasureJoin::Label,
                                    ));
                                }
                            }
                            Metric::Cost => match m.modifier_type {
                                MOD_MIRROR | MOD_ARRAY | MOD_TWIST | MOD_TAPER | MOD_BEND
                                | MOD_REVOLVE | MOD_EXTRUDE | MOD_LATTICE => {
                                    frame.value = add_cost(frame.value, 3);
                                }
                                MOD_SWEEP if !self.modifier_is_noop(index) => {
                                    let source = if m.operation > 0 {
                                        m.operation - 1
                                    } else {
                                        frame.key.source
                                    };
                                    child = Some((
                                        full(source, frame.key.hull),
                                        MeasureJoin::LoftSource {
                                            target: full(self.source_target(index), frame.key.hull),
                                        },
                                    ));
                                }
                                MOD_SWEEP => frame.value = add_cost(frame.value, 4),
                                MOD_SOLIDIFY | MOD_BISECT | MOD_INFILL => {
                                    frame.value = add_cost(frame.value, 1);
                                }
                                MOD_BOOLEAN | MOD_EMBOSS if !self.modifier_is_noop(index) => {
                                    child = Some((
                                        full(
                                            self.source_target(index),
                                            frame.key.hull || is_carve(m),
                                        ),
                                        MeasureJoin::Cost(self.combine_cost(index)),
                                    ));
                                }
                                _ => {}
                            },
                        }
                        if child.is_some() {
                            break;
                        }
                    }
                    if let Some((key, join)) = child {
                        work.push(MeasureWork::Join(frame, join));
                        work.push(MeasureWork::Visit(key));
                    } else {
                        path.remove(&frame.key);
                        values.push(frame.value);
                    }
                }
            }
        }
        debug_assert_eq!(values.len(), 1);
        values.pop().expect("one root prefix measure")
    }

    pub(super) fn prefix_label(&self, source: i32, seeds: &HashSet<i32>, hull: bool) -> i32 {
        self.measure_prefix(
            PrefixKey::full(source, hull, self.ranges),
            seeds,
            Metric::Label,
        ) as i32
    }

    pub(super) fn prefix_cost(&self, source: i32, seeds: &HashSet<i32>, hull: bool) -> usize {
        self.measure_prefix(
            PrefixKey::full(source, hull, self.ranges),
            seeds,
            Metric::Cost,
        )
    }
}

#[derive(Clone, Copy)]
struct Cursor {
    key: PrefixKey,
    plan: usize,
    segment: usize,
    next_fold: usize,
    acc: Option<i32>,
}

struct BinaryResume {
    cursor: Cursor,
    modifier: RawModifier,
    source: Option<i32>,
    scope_position: Option<usize>,
}

struct ArrayResume {
    cursor: Cursor,
    child: PrefixKey,
    modifier: usize,
    spec: field_array::ArraySpec,
    next_copy: usize,
    inputs: Vec<i32>,
    enter: usize,
}

enum EmitWork {
    Enter(PrefixKey),
    Resume(Cursor),
    Binary(Box<BinaryResume>),
    ArrayCopy(Box<ArrayResume>),
    LoftSource {
        cursor: Cursor,
        target: i32,
        slot_a: i32,
        slot_b: i32,
    },
    LoftTarget {
        cursor: Cursor,
        source_reg: i32,
        slot_a: i32,
        slot_b: i32,
    },
}

impl Compiler<'_> {
    /// Drive the existing emission order with explicit continuations. Flat
    /// prefix length is a cursor, not a recursive expression nesting depth.
    pub(super) fn emit_prefix(&mut self, source: i32) -> i32 {
        let saved_hull = self.solid_hull;
        let root = PrefixKey::full(source, saved_hull, self.ranges);
        let mut work = vec![EmitWork::Enter(root)];
        let mut values = Vec::new();
        while let Some(task) = work.pop() {
            match task {
                EmitWork::Enter(key) => {
                    self.solid_hull = key.hull;
                    if self.at_limit() {
                        self.truncated = true;
                        values.push(self.regs.alloc());
                        continue;
                    }
                    if active(&self.visiting, key) {
                        if self.field_mode {
                            self.truncated = true;
                        }
                        values.push(self.emit_eval_prim(key.source));
                        continue;
                    }
                    self.visiting.insert(key);
                    let plan = self.prefixes.plan(key, self.modifiers, self.ranges);
                    for i in (0..self.prefixes.plans[plan].scopes.len()).rev() {
                        if self.at_limit() {
                            self.truncated = true;
                            break;
                        }
                        let modifier = self.prefixes.plans[plan].scopes[i];
                        self.emit_scope_op(modifier);
                    }
                    let cursor = Cursor {
                        key,
                        plan,
                        segment: 0,
                        next_fold: 0,
                        acc: None,
                    };
                    if let Some(modifier) = self.prefixes.plans[plan].replay {
                        let Some(spec) = field_array::ArraySpec::parse(&self.modifiers[modifier])
                        else {
                            self.truncated = true;
                            let refusal = self.regs.alloc();
                            self.finish_prefix(cursor, refusal, &mut values);
                            continue;
                        };
                        let start = self.ranges.get(key.source as usize).map_or(0, |r| r.0);
                        let child = PrefixKey {
                            end_exclusive: modifier - start,
                            ..key
                        };
                        let Some(enter) = self.field_frame_enter(modifier, 0, spec) else {
                            let refusal = self.regs.alloc();
                            self.finish_prefix(cursor, refusal, &mut values);
                            continue;
                        };
                        work.push(EmitWork::ArrayCopy(Box::new(ArrayResume {
                            cursor,
                            child,
                            modifier,
                            spec,
                            next_copy: 1,
                            inputs: Vec::with_capacity(if spec.smooth() { spec.count } else { 1 }),
                            enter,
                        })));
                        work.push(EmitWork::Enter(child));
                    } else {
                        work.push(EmitWork::Resume(cursor));
                    }
                }
                EmitWork::ArrayCopy(mut state) => {
                    let child = values.pop().expect("completed repeated child prefix");
                    self.field_frame_exit(state.enter, child);
                    if !state.spec.smooth() && !state.inputs.is_empty() {
                        let acc = state.inputs[0];
                        self.push_instr(InstructionEntry {
                            op_type: OP_HARD_BOOLEAN,
                            idx: BooleanOp::Union as i32,
                            aux1: 1.0,
                            dst: acc,
                            src_a: acc,
                            src_b: child,
                            ..Default::default()
                        });
                        self.regs.free(child);
                    } else {
                        state.inputs.push(child);
                    }
                    if state.next_copy < state.spec.count && !self.at_limit() {
                        let copy = state.next_copy;
                        state.next_copy += 1;
                        if let Some(enter) =
                            self.field_frame_enter(state.modifier, copy, state.spec)
                        {
                            state.enter = enter;
                            let child = state.child;
                            work.push(EmitWork::ArrayCopy(state));
                            work.push(EmitWork::Enter(child));
                            continue;
                        }
                    } else if state.next_copy < state.spec.count {
                        self.truncated = true;
                    }
                    let acc = if state.spec.smooth() {
                        self.field_array_merge(&state.inputs, state.spec.blend)
                    } else {
                        state.inputs[0]
                    };
                    state.cursor.acc = Some(acc);
                    work.push(EmitWork::Resume(state.cursor));
                }
                EmitWork::Resume(mut cursor) => {
                    self.solid_hull = cursor.key.hull;
                    'prefix: loop {
                        let segment_end =
                            self.prefixes.plans[cursor.plan].segments[cursor.segment].end;
                        while cursor.next_fold < segment_end {
                            let modifier = self.prefixes.plans[cursor.plan].folds[cursor.next_fold];
                            cursor.next_fold += 1;
                            if cursor.key.hull && fold_hollows(&self.modifiers[modifier]) {
                                continue;
                            }
                            if self.at_limit() {
                                if self.modifier_is_noop(modifier) {
                                    continue;
                                }
                                self.truncated = true;
                                break;
                            }
                            let kind = self.modifiers[modifier].modifier_type;
                            if kind == MOD_SOLIDIFY
                                || self.modifier_is_noop(modifier)
                                || matches!(kind, MOD_INFILL | MOD_BISECT)
                            {
                                cursor.acc = Some(self.emit_leaf_fold(
                                    cursor.key.source,
                                    modifier,
                                    cursor.acc,
                                ));
                                continue;
                            }
                            if let Some(result) =
                                self.reserve_fold(cursor.key.source, modifier, cursor.acc)
                            {
                                cursor.acc = Some(result);
                                continue;
                            }
                            if kind == MOD_SWEEP {
                                // Capture both primitive references before slot allocation
                                // repurposes the modifier's target_idx on the wire.
                                let target = self.source_target(modifier);
                                let encoded_source = self.modifiers[modifier].operation;
                                let source = if encoded_source > 0 {
                                    encoded_source - 1
                                } else {
                                    cursor.key.source
                                };
                                let slot_a = self.allocate_slot(modifier);
                                let (slot_b, _) = self.allocate_sweep_fence_slots(modifier);
                                self.push_loft_branch(slot_a, slot_b, 0.0);
                                work.push(EmitWork::LoftSource {
                                    cursor,
                                    target,
                                    slot_a,
                                    slot_b,
                                });
                                work.push(EmitWork::Enter(PrefixKey::full(
                                    source,
                                    cursor.key.hull,
                                    self.ranges,
                                )));
                            } else {
                                self.start_binary(cursor, modifier, &mut work);
                            }
                            break 'prefix;
                        }
                        let acc = *cursor
                            .acc
                            .get_or_insert_with(|| self.emit_eval_prim(cursor.key.source));
                        if cursor.segment == self.prefixes.plans[cursor.plan].scopes.len() {
                            self.finish_prefix(cursor, acc, &mut values);
                            break;
                        }
                        if self.at_limit() {
                            self.truncated = true;
                            self.finish_prefix(cursor, acc, &mut values);
                            break;
                        }
                        self.push_pop_point();
                        let scope = self.prefixes.plans[cursor.plan].scopes[cursor.segment];
                        self.maybe_emit_sweep_cap(scope, acc);
                        cursor.segment += 1;
                        cursor.next_fold =
                            self.prefixes.plans[cursor.plan].segments[cursor.segment].start;
                    }
                }
                EmitWork::Binary(resume) => {
                    let BinaryResume {
                        mut cursor,
                        modifier,
                        source,
                        scope_position,
                    } = *resume;
                    self.solid_hull = cursor.key.hull;
                    let target_reg = values.pop().expect("completed binary target prefix");
                    let source_reg =
                        source.unwrap_or_else(|| self.emit_eval_prim(cursor.key.source));
                    if scope_position.is_some() {
                        self.push_pop_point();
                    }
                    self.regs.free(target_reg);
                    self.emit_binary_after(
                        &modifier,
                        source_reg,
                        target_reg,
                        if scope_position.is_some() {
                            BooleanOp::Subtract
                        } else {
                            BooleanOp::Union
                        },
                    );
                    if let Some(position) = scope_position {
                        let skip = self.instructions.len().saturating_sub(position + 1) as i32;
                        if let Some(scope) = self.instructions.get_mut(position) {
                            scope.idx = skip;
                        }
                    }
                    cursor.acc = Some(source_reg);
                    work.push(EmitWork::Resume(cursor));
                }
                EmitWork::LoftSource {
                    cursor,
                    target,
                    slot_a,
                    slot_b,
                } => {
                    self.solid_hull = cursor.key.hull;
                    let source_reg = values.pop().expect("completed loft source prefix");
                    self.push_pop_point();
                    self.push_loft_branch(slot_a, slot_b, 1.0);
                    work.push(EmitWork::LoftTarget {
                        cursor,
                        source_reg,
                        slot_a,
                        slot_b,
                    });
                    work.push(EmitWork::Enter(PrefixKey::full(
                        target,
                        cursor.key.hull,
                        self.ranges,
                    )));
                }
                EmitWork::LoftTarget {
                    mut cursor,
                    source_reg,
                    slot_a,
                    slot_b,
                } => {
                    self.solid_hull = cursor.key.hull;
                    let target_reg = values.pop().expect("completed loft target prefix");
                    self.push_pop_point();
                    self.regs.free(target_reg);
                    self.push_instr(InstructionEntry {
                        op_type: OP_LOFT,
                        idx: slot_a,
                        pad0: slot_b,
                        dst: source_reg,
                        src_a: source_reg,
                        src_b: target_reg,
                        ..Default::default()
                    });
                    cursor.acc = Some(match cursor.acc {
                        None => source_reg,
                        Some(acc) => {
                            self.regs.free(source_reg);
                            self.push_instr(InstructionEntry {
                                op_type: OP_HARD_BOOLEAN,
                                idx: BooleanOp::Union as i32,
                                aux1: 1.0,
                                dst: acc,
                                src_a: acc,
                                src_b: source_reg,
                                ..Default::default()
                            });
                            acc
                        }
                    });
                    work.push(EmitWork::Resume(cursor));
                }
            }
        }
        self.solid_hull = saved_hull;
        debug_assert_eq!(values.len(), 1);
        values.pop().expect("one compiled root prefix")
    }

    fn finish_prefix(&mut self, cursor: Cursor, acc: i32, values: &mut Vec<i32>) {
        self.visiting.remove(&cursor.key);
        values.push(acc);
    }

    fn push_loft_branch(&mut self, slot_a: i32, slot_b: i32, end: f32) {
        self.push_push_point();
        if slot_a >= 0 && slot_b >= 0 {
            self.push_instr(InstructionEntry {
                op_type: OP_LOFT_COLLAPSE,
                idx: slot_a,
                pad0: slot_b,
                aux1: end,
                ..Default::default()
            });
        }
    }

    fn start_binary(&mut self, cursor: Cursor, index: usize, work: &mut Vec<EmitWork>) {
        let m = self.modifiers[index].clone();
        let target_hull = cursor.key.hull || is_carve(&m);
        let target_first = cursor.acc.is_none() && {
            let mut path = HashSet::new();
            path.insert(cursor.key.source);
            self.label_object(m.target_idx, &mut path, target_hull) > 1
        };
        let (source, scope_position) = if target_first {
            debug_assert!(
                !(m.modifier_type == MOD_BOOLEAN
                    && Self::is_subtract_op(m.operation)
                    && self.is_leaf_target(m.target_idx)),
                "target-first reorder only applies to non-leaf targets"
            );
            (None, None)
        } else {
            let source = cursor
                .acc
                .unwrap_or_else(|| self.emit_eval_prim(cursor.key.source));
            let bracket = !self.field_mode
                && m.modifier_type == MOD_BOOLEAN
                && Self::is_subtract_op(m.operation)
                && self.is_leaf_target(m.target_idx)
                && m.emboss_radius == 0.0;
            let position = bracket.then(|| {
                let position = self.instructions.len();
                let hard = m.blend < eas3l_schema::booleans::HARD_BLEND_FLOOR
                    || m.operation < BOOL_OP_SMOOTH_UNION;
                self.note_point_push();
                self.push_instr(InstructionEntry {
                    op_type: OP_BOOL_SCOPE,
                    blend: if hard { 0.0 } else { m.blend },
                    profile: 1.0,
                    smooth: m.blend_smooth,
                    pad0: m.target_idx,
                    src_a: source,
                    ..Default::default()
                });
                position
            });
            (Some(source), position)
        };
        let target = PrefixKey::full(m.target_idx, target_hull, self.ranges);
        work.push(EmitWork::Binary(Box::new(BinaryResume {
            cursor,
            modifier: m,
            source,
            scope_position,
        })));
        work.push(EmitWork::Enter(target));
    }
}
