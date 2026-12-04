//! Profile leaves use the existing allocators and prefix continuations.
//! Empty is a compiler value, never a dummy register or runtime infinity.
use super::*;
use crate::profile::{DestinationReuse, ProfileError, ProfilePlan, ProfileStepOp};
use eas3l_schema::opcodes::{OP_PROFILE_COMBINE, OP_PROFILE_LEAF, OP_PROFILE_LIFT};

#[derive(Clone, Copy)]
enum Value {
    Empty,
    Register(i32),
}

impl Value {
    fn register(self) -> Option<i32> {
        match self {
            Self::Empty => None,
            Self::Register(r) => Some(r),
        }
    }
}

#[derive(Clone, Copy)]
struct Cursor {
    key: PrefixKey,
    plan: usize,
    segment: usize,
    next_fold: usize,
    acc: Option<Value>,
}

struct Binary {
    cursor: Cursor,
    modifier: RawModifier,
    source: Option<Value>,
}
struct Array {
    cursor: Cursor,
    child: PrefixKey,
    modifier: usize,
    spec: field_array::ArraySpec,
    next_copy: usize,
    inputs: Vec<i32>,
    enter: usize,
}
enum Work {
    Enter(PrefixKey),
    Resume(Cursor),
    Binary(Box<Binary>),
    Array(Box<Array>),
    LoftSource {
        cursor: Cursor,
        target: i32,
        a: i32,
        b: i32,
    },
    LoftTarget {
        cursor: Cursor,
        source: i32,
        a: i32,
        b: i32,
    },
}

impl Compiler<'_> {
    pub(super) fn source_target(&self, modifier: usize) -> i32 {
        self.source_targets
            .get(modifier)
            .copied()
            .unwrap_or(self.modifiers[modifier].target_idx)
    }
    pub(super) fn source_measure(&self, source: i32, registers: bool) -> usize {
        self.profile_plans
            .get(source as usize)
            .and_then(Option::as_ref)
            .map_or(1, |p| {
                if registers {
                    p.demand().registers
                } else {
                    p.demand().instructions
                }
            })
    }

    pub(super) fn emit_profile_owner(&mut self, owner: i32, plan: &ProfilePlan) -> i32 {
        // Which coordinate the owner's leaves read, without a row fetch per leaf.
        let revolved = if plan.is_revolution() { 1.0 } else { 0.0 };
        // Replays share compilation scratch; no allocation per occurrence.
        let mut values = std::mem::take(&mut self.profile_values);
        values.clear();
        values.reserve(plan.steps().len());
        for (step_index, step) in plan.steps().iter().enumerate() {
            let (dst, instruction) = match step.op {
                ProfileStepOp::Leaf { leaf_index } => {
                    let dst = self.regs.alloc();
                    (
                        dst,
                        InstructionEntry {
                            op_type: OP_PROFILE_LEAF as i32,
                            idx: owner,
                            pad0: leaf_index as i32,
                            dst,
                            aux1: revolved,
                            ..Default::default()
                        },
                    )
                }
                ProfileStepOp::Combine {
                    boolean,
                    a,
                    b,
                    width,
                } => {
                    let (left, right) = (values[a], values[b]);
                    let dst = match step.destination {
                        DestinationReuse::New => self.regs.alloc(),
                        DestinationReuse::Left => left,
                        DestinationReuse::Right => right,
                    };
                    self.profile_combine_bindings
                        .push(crate::profile::ProfileCombineBinding {
                            instruction_index: self.instructions.len(),
                            primitive_index: owner as usize,
                            plan_step: step_index,
                        });
                    if step.release_a && left != dst {
                        self.regs.free(left);
                    }
                    if step.release_b && right != dst && right != left {
                        self.regs.free(right);
                    }
                    (
                        dst,
                        InstructionEntry {
                            op_type: OP_PROFILE_COMBINE as i32,
                            idx: crate::profile::encoded_boolean(boolean) as i32,
                            pad0: owner,
                            dst,
                            src_a: left,
                            src_b: right,
                            blend: width as f32,
                            ..Default::default()
                        },
                    )
                }
            };
            values.push(dst);
            self.push_instr(instruction);
        }
        let dst = values[plan.output_value().expect("nonempty profile leaf")];
        // The rims' shape rides on the lift, in model units as its slab row's rounding:
        // Round (0) leaves both slots zero, as every lift had them.
        let (cap_profile, cap_smooth) = plan.payload().extrusion().map_or((0.0, 0.0), |e| {
            (e.cap_profile() as f32, e.cap_smooth() as f32)
        });
        self.push_instr(InstructionEntry {
            op_type: OP_PROFILE_LIFT as i32,
            idx: owner,
            src_a: dst,
            dst,
            aux1: revolved,
            profile: cap_profile,
            smooth: cap_smooth,
            ..Default::default()
        });
        self.profile_values = values;
        dst
    }

    fn owner_empty(&self, source: i32) -> bool {
        self.profile_plans
            .get(source as usize)
            .and_then(Option::as_ref)
            .is_some_and(|p| p.output_value().is_none())
    }

    /// Full graph validation precedes all extended-value identities, including
    /// nodes unused by the selected result and modifiers on an empty source.
    pub(super) fn validate_profile_graph(&mut self) -> Result<(), ProfileError> {
        if !self.field_ranges_valid() || self.profile_plans.len() != self.num_prims as usize {
            return Err(ProfileError::new(
                "PROFILE_SOURCE_GRAPH",
                "source ranges or profile ownership are misaligned",
            ));
        }
        let mut edges = vec![Vec::new(); self.num_prims as usize];
        for m in self.modifiers.iter() {
            if eas3l_schema::modifiers::ModifierType::try_from(m.modifier_type as u32).is_err()
                || m.modifier_type == MOD_ARRAY
            {
                return Err(ProfileError::new(
                    "PROFILE_OPERATION",
                    "unknown or legacy point-fold Array in a profile tape",
                ));
            }
            if [
                m.blend,
                m.blend_profile,
                m.blend_smooth,
                m.emboss_radius,
                m.emboss_inner_radius,
                m.emboss_inner_profile,
                m.emboss_inner_smooth,
                m.material_blend,
            ]
            .iter()
            .any(|v| !v.is_finite())
                || m.slot_entry.iter().chain(&m.fence_entries).any(|e| {
                    e.origin
                        .iter()
                        .chain(&e.axis_x)
                        .chain(&e.axis_y)
                        .chain(&e.axis_z)
                        .chain([&e.blend_radius])
                        .any(|v| !v.is_finite())
                })
            {
                return Err(ProfileError::new(
                    "PROFILE_SOURCE_GRAPH",
                    "modifier parameters are not finite",
                ));
            }
            if m.modifier_type == MOD_FIELD_ARRAY {
                let spec = field_array::ArraySpec::parse(m).ok_or_else(|| {
                    ProfileError::new(
                        "PROFILE_SOURCE_GRAPH",
                        "invalid complete-field Array descriptor",
                    )
                })?;
                if spec.count > MAX_INSTRUCTIONS {
                    return Err(ProfileError::new(
                        "CAPACITY",
                        "Array occurrence count exceeds the complete tape budget",
                    ));
                }
                if (0..spec.count).any(|i| spec.frame(i).is_none()) {
                    return Err(ProfileError::new(
                        "PROFILE_SOURCE_GRAPH",
                        "Array copy frame is not finite",
                    ));
                }
            }
            let binary = matches!(m.modifier_type, MOD_BOOLEAN | MOD_EMBOSS);
            let loft = sweep_is_loft(m);
            if m.modifier_type == MOD_BOOLEAN && BooleanOp::try_from(m.operation as u32).is_err() {
                return Err(ProfileError::new(
                    "PROFILE_SOURCE_GRAPH",
                    "unknown Boolean operation",
                ));
            }
            if binary || loft {
                if m.target_idx < 0 || m.target_idx >= self.num_prims {
                    return Err(ProfileError::new(
                        "PROFILE_SOURCE_GRAPH",
                        "binary target is out of range",
                    ));
                }
                edges[m.source_idx as usize].push(m.target_idx as usize);
            }
            if loft && m.operation > 0 {
                let source = m.operation - 1;
                if source < 0 || source >= self.num_prims {
                    return Err(ProfileError::new(
                        "PROFILE_SOURCE_GRAPH",
                        "Loft source is out of range",
                    ));
                }
                if source != m.source_idx {
                    edges[m.source_idx as usize].push(source as usize);
                }
            }
        }
        // Explicit DFS: a long Boolean chain never consumes the native stack.
        let mut marks = vec![0u8; edges.len()];
        let mut order = Vec::with_capacity(edges.len());
        for root in 0..edges.len() {
            if marks[root] != 0 {
                continue;
            }
            let mut work = vec![(root, 0usize)];
            marks[root] = 1;
            while let Some((source, next)) = work.last_mut() {
                if let Some(&target) = edges[*source].get(*next) {
                    *next += 1;
                    if marks[target] == 1 {
                        return Err(ProfileError::new(
                            "PROFILE_SOURCE_GRAPH",
                            "source graph contains a cycle",
                        ));
                    }
                    if marks[target] == 0 {
                        marks[target] = 1;
                        work.push((target, 0));
                    }
                } else {
                    marks[*source] = 2;
                    order.push(*source);
                    work.pop();
                }
            }
        }
        for source in order {
            for hull in [false, true] {
                let key = PrefixKey::full(source as i32, hull, self.ranges);
                let empty = self.checked_prefix_empty(key)?;
                self.empty_prefixes.insert(key, empty);
                // Slot allocation rewrites mutable legacy modifier targets.
                // Freeze every possible replay/Loft leaf prefix beforehand;
                // no later emptiness decision may re-read rewritten operands.
                let start = self.ranges[source].0;
                let ends = std::iter::once(0)
                    .chain(
                        key.range(self.ranges, self.modifiers.len())
                            .filter(|&i| self.modifiers[i].modifier_type == MOD_FIELD_ARRAY)
                            .map(|i| i - start),
                    )
                    .collect::<Vec<_>>();
                for end_exclusive in ends {
                    let prefix = PrefixKey {
                        end_exclusive,
                        ..key
                    };
                    let empty = self.checked_prefix_empty(prefix)?;
                    self.empty_prefixes.insert(prefix, empty);
                }
            }
        }
        Ok(())
    }

    fn checked_prefix_empty(&self, key: PrefixKey) -> Result<bool, ProfileError> {
        let mut empty = self.owner_empty(key.source);
        for index in key.range(self.ranges, self.modifiers.len()) {
            let m = &self.modifiers[index];
            if key.hull && fold_hollows(m) {
                continue;
            }
            let target_empty = |source, hull| {
                self.empty_prefixes
                    .get(&PrefixKey::full(source, hull, self.ranges))
                    .copied()
                    .expect("targets visited before their dependent source")
            };
            if m.modifier_type == MOD_BOOLEAN {
                let target = target_empty(m.target_idx, key.hull || is_carve(m));
                empty = match BooleanOp::try_from(m.operation as u32).unwrap().to_hard() {
                    BooleanOp::Union => empty && target,
                    BooleanOp::Subtract => empty,
                    BooleanOp::Intersect => empty || target,
                    _ => unreachable!(),
                };
            } else if sweep_is_loft(m) {
                let source = if m.operation > 0 {
                    m.operation - 1
                } else {
                    key.source
                };
                let source_empty = if source == key.source {
                    self.owner_empty(source)
                } else {
                    target_empty(source, key.hull)
                };
                if source_empty || target_empty(m.target_idx, key.hull) {
                    return Err(ProfileError::new(
                        "PROFILE_EMPTY_OPERATION",
                        "Loft cannot consume a known-empty field",
                    ));
                }
                empty = false;
            }
            // Finite unary operations and Emboss cannot create material from
            // an everywhere-positive-infinite host. Emboss with an empty tool
            // is likewise the identity; its full graph was still validated.
        }
        Ok(empty)
    }

    pub(super) fn profile_prefix_empty(&self, key: PrefixKey) -> bool {
        *self
            .empty_prefixes
            .get(&key)
            .expect("all replay prefixes frozen before slot allocation")
    }

    fn profile_leaf(&mut self, source: i32) -> Value {
        if self.owner_empty(source) {
            Value::Empty
        } else {
            Value::Register(self.emit_eval_prim(source))
        }
    }

    fn profile_binary(&mut self, modifier: &RawModifier, a: Value, b: Value) -> Value {
        match (a, b) {
            (Value::Register(a), Value::Register(b)) => {
                self.emit_binary_after(modifier, a, b, BooleanOp::Union);
                self.regs.free(b);
                Value::Register(a)
            }
            (Value::Empty, Value::Empty) => Value::Empty,
            (Value::Empty, Value::Register(b)) => {
                if modifier.modifier_type == MOD_BOOLEAN
                    && BooleanOp::try_from(modifier.operation as u32)
                        .unwrap()
                        .to_hard()
                        == BooleanOp::Union
                {
                    Value::Register(b)
                } else {
                    self.regs.free(b);
                    Value::Empty
                }
            }
            (Value::Register(a), Value::Empty) => {
                if modifier.modifier_type == MOD_BOOLEAN
                    && BooleanOp::try_from(modifier.operation as u32)
                        .unwrap()
                        .to_hard()
                        == BooleanOp::Intersect
                {
                    self.regs.free(a);
                    Value::Empty
                } else {
                    Value::Register(a)
                }
            }
        }
    }

    pub(super) fn emit_profile_prefix(&mut self, source: i32) -> crate::ir::CompiledOutputKind {
        let root = PrefixKey::full(source, self.solid_hull, self.ranges);
        let saved_hull = self.solid_hull;
        let mut work = vec![Work::Enter(root)];
        let mut values = Vec::new();
        while let Some(task) = work.pop() {
            match task {
                Work::Enter(key) => {
                    self.solid_hull = key.hull;
                    if self.at_limit() {
                        self.truncated = true;
                        values.push(Value::Empty);
                        continue;
                    }
                    if self.profile_prefix_empty(key) {
                        values.push(Value::Empty);
                        continue;
                    }
                    if !self.visiting.insert(key) {
                        self.profile_error = Some(ProfileError::new(
                            "PROFILE_SOURCE_GRAPH",
                            "recursive source prefix",
                        ));
                        values.push(Value::Empty);
                        continue;
                    }
                    let plan = self.prefixes.plan(key, self.modifiers, self.ranges);
                    for i in (0..self.prefixes.plans[plan].scopes.len()).rev() {
                        self.emit_scope_op(self.prefixes.plans[plan].scopes[i]);
                    }
                    let mut cursor = Cursor {
                        key,
                        plan,
                        segment: 0,
                        next_fold: 0,
                        acc: None,
                    };
                    if let Some(modifier) = self.prefixes.plans[plan].replay {
                        let spec =
                            field_array::ArraySpec::parse(&self.modifiers[modifier]).unwrap();
                        let start = self.ranges[key.source as usize].0;
                        let child = PrefixKey {
                            end_exclusive: modifier - start,
                            ..key
                        };
                        if self.profile_prefix_empty(child) {
                            cursor.acc = Some(Value::Empty);
                            work.push(Work::Resume(cursor));
                        } else if let Some(enter) = self.field_frame_enter(modifier, 0, spec) {
                            work.push(Work::Array(Box::new(Array {
                                cursor,
                                child,
                                modifier,
                                spec,
                                next_copy: 1,
                                inputs: Vec::with_capacity(if spec.smooth() {
                                    spec.count
                                } else {
                                    1
                                }),
                                enter,
                            })));
                            work.push(Work::Enter(child));
                        } else {
                            self.finish_profile(cursor, Value::Empty, &mut values);
                        }
                    } else {
                        work.push(Work::Resume(cursor));
                    }
                }
                Work::Array(mut state) => {
                    let child = values.pop().expect("one repeated child").register();
                    let Some(child) = child else {
                        self.truncated = true;
                        self.finish_profile(state.cursor, Value::Empty, &mut values);
                        continue;
                    };
                    self.field_frame_exit(state.enter, child);
                    if !state.spec.smooth() && !state.inputs.is_empty() {
                        let dst = state.inputs[0];
                        self.push_instr(InstructionEntry {
                            op_type: OP_HARD_BOOLEAN,
                            idx: BooleanOp::Union as i32,
                            aux1: 1.0,
                            dst,
                            src_a: dst,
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
                            work.push(Work::Array(state));
                            work.push(Work::Enter(child));
                            continue;
                        }
                    } else if state.next_copy < state.spec.count {
                        self.truncated = true;
                    }
                    let result = if state.spec.smooth() {
                        self.field_array_merge(&state.inputs, state.spec.blend)
                    } else {
                        state.inputs[0]
                    };
                    state.cursor.acc = Some(Value::Register(result));
                    work.push(Work::Resume(state.cursor));
                }
                Work::Resume(mut cursor) => {
                    self.solid_hull = cursor.key.hull;
                    'resume: loop {
                        let end = self.prefixes.plans[cursor.plan].segments[cursor.segment].end;
                        while cursor.next_fold < end {
                            let index = self.prefixes.plans[cursor.plan].folds[cursor.next_fold];
                            cursor.next_fold += 1;
                            if cursor.key.hull && fold_hollows(&self.modifiers[index]) {
                                continue;
                            }
                            if self.at_limit() {
                                self.truncated = true;
                                break;
                            }
                            let mut modifier = self.modifiers[index].clone();
                            modifier.target_idx = self.source_target(index);
                            if matches!(
                                modifier.modifier_type,
                                MOD_SOLIDIFY | MOD_INFILL | MOD_BISECT
                            ) || self.modifier_is_noop(index)
                            {
                                let value = cursor
                                    .acc
                                    .unwrap_or_else(|| self.profile_leaf(cursor.key.source));
                                cursor.acc = Some(match value {
                                    Value::Empty => Value::Empty,
                                    Value::Register(r) => Value::Register(self.emit_leaf_fold(
                                        cursor.key.source,
                                        index,
                                        Some(r),
                                    )),
                                });
                                continue;
                            }
                            if sweep_is_loft(&modifier) {
                                let source = if modifier.operation > 0 {
                                    modifier.operation - 1
                                } else {
                                    cursor.key.source
                                };
                                let a = self.allocate_slot(index);
                                let (b, _) = self.allocate_sweep_fence_slots(index);
                                self.profile_loft_branch(a, b, 0.0);
                                work.push(Work::LoftSource {
                                    cursor,
                                    target: modifier.target_idx,
                                    a,
                                    b,
                                });
                                let mut child =
                                    PrefixKey::full(source, cursor.key.hull, self.ranges);
                                // The old active-walk fallback for the host's
                                // own Loft operand is now an explicit leaf.
                                if source == cursor.key.source {
                                    child.end_exclusive = 0;
                                }
                                work.push(Work::Enter(child));
                            } else {
                                let target_hull = cursor.key.hull || is_carve(&modifier);
                                let target_first = cursor.acc.is_none() && {
                                    let mut path = HashSet::from([cursor.key.source]);
                                    self.label_object(modifier.target_idx, &mut path, target_hull)
                                        > self.source_measure(cursor.key.source, true) as i32
                                };
                                let source =
                                    if target_first {
                                        None
                                    } else {
                                        Some(cursor.acc.unwrap_or_else(|| {
                                            self.profile_leaf(cursor.key.source)
                                        }))
                                    };
                                let target =
                                    PrefixKey::full(modifier.target_idx, target_hull, self.ranges);
                                work.push(Work::Binary(Box::new(Binary {
                                    cursor,
                                    modifier,
                                    source,
                                })));
                                work.push(Work::Enter(target));
                            }
                            break 'resume;
                        }
                        let result = cursor
                            .acc
                            .unwrap_or_else(|| self.profile_leaf(cursor.key.source));
                        cursor.acc = Some(result);
                        if cursor.segment == self.prefixes.plans[cursor.plan].scopes.len()
                            || self.at_limit()
                        {
                            self.finish_profile(cursor, result, &mut values);
                            break;
                        }
                        self.push_pop_point();
                        if let Value::Register(r) = result {
                            self.maybe_emit_sweep_cap(
                                self.prefixes.plans[cursor.plan].scopes[cursor.segment],
                                r,
                            );
                        }
                        cursor.segment += 1;
                        cursor.next_fold =
                            self.prefixes.plans[cursor.plan].segments[cursor.segment].start;
                    }
                }
                Work::Binary(state) => {
                    self.solid_hull = state.cursor.key.hull;
                    let b = values.pop().expect("one binary target");
                    let a = state
                        .source
                        .unwrap_or_else(|| self.profile_leaf(state.cursor.key.source));
                    let result = self.profile_binary(&state.modifier, a, b);
                    let mut cursor = state.cursor;
                    cursor.acc = Some(result);
                    work.push(Work::Resume(cursor));
                }
                Work::LoftSource {
                    cursor,
                    target,
                    a,
                    b,
                } => {
                    let source = values.pop().and_then(Value::register);
                    let Some(source) = source else {
                        self.profile_error = Some(ProfileError::new(
                            "PROFILE_EMPTY_OPERATION",
                            "Loft source is empty",
                        ));
                        self.finish_profile(cursor, Value::Empty, &mut values);
                        continue;
                    };
                    self.push_pop_point();
                    self.profile_loft_branch(a, b, 1.0);
                    work.push(Work::LoftTarget {
                        cursor,
                        source,
                        a,
                        b,
                    });
                    work.push(Work::Enter(PrefixKey::full(
                        target,
                        cursor.key.hull,
                        self.ranges,
                    )));
                }
                Work::LoftTarget {
                    mut cursor,
                    source,
                    a,
                    b,
                } => {
                    let target = values.pop().and_then(Value::register);
                    let Some(target) = target else {
                        self.profile_error = Some(ProfileError::new(
                            "PROFILE_EMPTY_OPERATION",
                            "Loft target is empty",
                        ));
                        self.finish_profile(cursor, Value::Empty, &mut values);
                        continue;
                    };
                    self.push_pop_point();
                    self.regs.free(target);
                    self.push_instr(InstructionEntry {
                        op_type: OP_LOFT,
                        idx: a,
                        pad0: b,
                        dst: source,
                        src_a: source,
                        src_b: target,
                        ..Default::default()
                    });
                    cursor.acc = Some(match cursor.acc.and_then(Value::register) {
                        None => Value::Register(source),
                        Some(acc) => {
                            self.regs.free(source);
                            self.push_instr(InstructionEntry {
                                op_type: OP_HARD_BOOLEAN,
                                idx: BooleanOp::Union as i32,
                                aux1: 1.0,
                                dst: acc,
                                src_a: acc,
                                src_b: source,
                                ..Default::default()
                            });
                            Value::Register(acc)
                        }
                    });
                    work.push(Work::Resume(cursor));
                }
            }
        }
        self.solid_hull = saved_hull;
        match values.pop().expect("one profile root") {
            Value::Empty if self.truncated || self.regs.overflow => {
                self.truncated = true;
                crate::ir::CompiledOutputKind::Field
            }
            Value::Empty => {
                self.instructions.clear();
                self.mirrors.clear();
                self.scopes.clear();
                self.profile_combine_bindings.clear();
                self.regs = RegFile::new();
                self.pt_depth = 1;
                self.pt_peak = 1;
                crate::ir::CompiledOutputKind::KnownEmpty
            }
            Value::Register(_) => crate::ir::CompiledOutputKind::Field,
        }
    }

    fn finish_profile(&mut self, cursor: Cursor, value: Value, values: &mut Vec<Value>) {
        self.visiting.remove(&cursor.key);
        values.push(value);
    }
    fn profile_loft_branch(&mut self, a: i32, b: i32, end: f32) {
        self.push_push_point();
        if a >= 0 && b >= 0 {
            self.push_instr(InstructionEntry {
                op_type: OP_LOFT_COLLAPSE,
                idx: a,
                pad0: b,
                aux1: end,
                ..Default::default()
            });
        }
    }
}
