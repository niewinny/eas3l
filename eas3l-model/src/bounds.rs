//! Plain derived bounds values shared by geometry clients.

/// Stored conservative AABB. `min <= max` on every axis for a non-empty box.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Aabb32 {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb32 {
    #[must_use]
    pub fn is_valid(self) -> bool {
        (0..3).all(|a| {
            self.min[a].is_finite() && self.max[a].is_finite() && self.min[a] <= self.max[a]
        })
    }

    #[must_use]
    pub fn union(self, other: Self) -> Self {
        if !self.is_valid() {
            return other;
        }
        if !other.is_valid() {
            return self;
        }
        let mut out = self;
        for a in 0..3 {
            out.min[a] = out.min[a].min(other.min[a]);
            out.max[a] = out.max[a].max(other.max[a]);
        }
        out
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum BoundQuality {
    /// Manually-constructed/test `ChainIR` that has not run the analyzer.
    #[default]
    Uninitialized,
    /// Every instruction and term was handled by a proven transfer rule.
    ExactRules,
    /// The expression is finite but an input made a finite inflation
    /// unprovable. Consumers must fail loud or use an all-active path.
    Invalid,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BoundStats {
    pub min_fidelity: f32,
    pub max_output_deficit: f32,
    pub max_influence_deficit: f32,
    pub output_terms: u32,
    pub influence_terms: u32,
    pub invalid_reason: Option<&'static str>,
}

/// All derived spatial contracts for one compiled chain.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EvaluationOccurrence {
    pub primitive_index: usize,
    pub instruction_index: usize,
    /// Compiled scope indices in outermost-first order.
    pub scope_path: Vec<usize>,
    /// Authored modifier index and its zero-based copy index, outermost first.
    pub copy_path: Vec<(usize, usize)>,
}

/// All derived spatial contracts for one compiled chain.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChainBounds {
    pub core: Aabb32,
    pub output: Aabb32,
    pub fallback_output: Aabb32,
    /// One entry per primitive index (union of all its tape occurrences).
    pub per_prim_influence: Vec<Option<Aabb32>>,
    /// One entry per tape instruction; only `OP_EVAL_PRIM` entries are Some.
    pub per_eval_influence: Vec<Option<Aabb32>>,
    /// Populated only for complete-field tapes; source records remain unique.
    pub occurrences: Vec<EvaluationOccurrence>,
    pub quality: BoundQuality,
    pub stats: BoundStats,
}
