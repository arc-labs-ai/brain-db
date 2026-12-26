//! Per-space limits for derived question vectors, with HyPE reserved first.

const QUESTION_VECTOR_BYTES: u64 = core::mem::size_of::<[f32; brain_core::VECTOR_DIM]>() as u64;

const QUESTIONS_PER_STATEMENT_CAP: u32 = (u8::MAX as u32).saturating_add(1);

/// What a space may spend on derived question vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AidBudget {
    /// Multiple of the space's own source vector bytes the aids may occupy.
    pub multiple_of_source: u32,
    /// Floor, so a space with almost no rows still gets a usable aid set.
    pub floor_bytes: u64,
}

impl Default for AidBudget {
    /// Twice the source vector bytes, floored at 1 MiB.
    fn default() -> Self {
        Self {
            multiple_of_source: 2,
            floor_bytes: 1_048_576,
        }
    }
}

impl AidBudget {
    /// Bytes a space holding `source_rows` rows may spend.
    ///
    /// The floor applies even to an empty space. Allowances exceeding the byte
    /// counter's range saturate at `u64::MAX`.
    #[must_use]
    pub fn allowance_bytes(&self, source_rows: u64) -> u64 {
        source_rows
            .saturating_mul(QUESTION_VECTOR_BYTES)
            .saturating_mul(u64::from(self.multiple_of_source))
            .max(self.floor_bytes)
    }

    /// Questions per statement afforded after reserving every HyPE vector.
    ///
    /// Memories and statements each contribute one source vector. A HyPE set
    /// consuming the allowance leaves no statement questions; an empty statement
    /// set also receives zero. HyPE is never trimmed to fund statement questions.
    /// The answer is capped at 256, the addressable slot space of
    /// [`super::sealed::AidRow::slot`], rather than a policy limit.
    #[must_use]
    pub fn questions_per_statement(
        &self,
        memories: u64,
        statements: u64,
        hype_per_memory: u32,
    ) -> u32 {
        if statements == 0 {
            return 0;
        }

        let allowance = self.allowance_bytes(memories.saturating_add(statements));
        let hype_bytes = memories
            .saturating_mul(u64::from(hype_per_memory))
            .saturating_mul(QUESTION_VECTOR_BYTES);
        let remaining_bytes = allowance.saturating_sub(hype_bytes);
        let questions = remaining_bytes / QUESTION_VECTOR_BYTES / statements;
        questions.min(u64::from(QUESTIONS_PER_STATEMENT_CAP)) as u32
    }
}

/// What a space currently holds, and what must go to get inside the budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AidPressure {
    pub held_bytes: u64,
    pub allowance_bytes: u64,
    pub over_bytes: u64,
}

/// Report excess bytes, with zero excess for holdings within the allowance.
#[must_use]
pub fn pressure(held_bytes: u64, budget: AidBudget, source_rows: u64) -> AidPressure {
    let allowance_bytes = budget.allowance_bytes(source_rows);
    AidPressure {
        held_bytes,
        allowance_bytes,
        over_bytes: held_bytes.saturating_sub(allowance_bytes),
    }
}

/// The number of questions a statement currently holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Held(pub u32);

/// The number of questions a statement must retain after trimming.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrimTo(pub u32);

/// Find the lowest question ceiling whose reductions do not exceed the demand,
/// and report the number of ceiling-search steps.
#[must_use]
fn question_ceiling(
    mut lower: u32,
    mut upper: u32,
    required_questions: u128,
    removed_at: impl Fn(u32) -> u128,
) -> (u32, u32) {
    let mut steps = 0_u32;
    while lower < upper {
        let ceiling = lower.saturating_add(upper.saturating_sub(lower) / 2);
        if removed_at(ceiling) > required_questions {
            lower = ceiling.saturating_add(1);
        } else {
            upper = ceiling;
        }
        steps = steps.saturating_add(1);
    }
    (lower, steps)
}

/// Which statements' question sets to trim, largest first.
///
/// Each statement must appear once. Larger sets are lowered toward the next
/// largest sets before those smaller sets lose questions. Ties use statement
/// bytes in ascending order, and the returned targets contain only reductions.
/// No target falls below `floor_per_statement`; sets already below it are left
/// untouched. HyPE sets are never inputs to this policy.
///
/// A partial vector's excess requires removing one whole vector. If the floors
/// prevent freeing enough bytes, every eligible set is reduced to its floor.
/// Zero excess or zero bytes per vector yields an empty plan. Planning takes at
/// most 32 ceiling-search steps regardless of the number of questions removed.
/// Targets are not current holdings and cannot be fed back into this policy.
///
/// ```compile_fail,E0308
/// use brain_metadata::aids::budget::{trim_plan, Held};
///
/// let statements = [([1; 16], Held(4))];
/// let plan = trim_plan(&statements, 4096, 4096, 1);
/// let _ = trim_plan(&plan, 4096, 4096, 1);
/// ```
#[must_use]
pub fn trim_plan(
    statements: &[([u8; 16], Held)],
    over_bytes: u64,
    vector_bytes: u64,
    floor_per_statement: u32,
) -> Vec<([u8; 16], TrimTo)> {
    if over_bytes == 0 || vector_bytes == 0 {
        return Vec::new();
    }

    let mut eligible: Vec<_> = statements
        .iter()
        .copied()
        .filter(|(_, Held(questions))| *questions > floor_per_statement)
        .collect();
    eligible
        .sort_unstable_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    let Some(&(_, Held(largest))) = eligible.first() else {
        return Vec::new();
    };

    let required_questions = u128::from(over_bytes / vector_bytes)
        .saturating_add(u128::from(!over_bytes.is_multiple_of(vector_bytes)));
    let removed_at = |ceiling: u32| {
        eligible
            .iter()
            .fold(0_u128, |removed, (_, Held(questions))| {
                removed.saturating_add(u128::from(questions.saturating_sub(ceiling)))
            })
    };

    let (ceiling, _) =
        question_ceiling(floor_per_statement, largest, required_questions, removed_at);
    let mut remaining_questions = required_questions.saturating_sub(removed_at(ceiling));
    let mut plan = Vec::new();
    for (statement, Held(questions)) in eligible {
        let mut target = questions.min(ceiling);
        if remaining_questions > 0 && questions >= ceiling && target > floor_per_statement {
            target = target.saturating_sub(1);
            remaining_questions = remaining_questions.saturating_sub(1);
        }
        if target < questions {
            plan.push((statement, TrimTo(target)));
        }
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;

    fn freed_bytes(
        statements: &[([u8; 16], Held)],
        plan: &[([u8; 16], TrimTo)],
        vector_bytes: u64,
    ) -> u128 {
        plan.iter()
            .fold(0_u128, |freed, (statement, TrimTo(target))| {
                let Held(original) = statements
                    .iter()
                    .find(|(candidate, _)| candidate == statement)
                    .expect("every target belongs to a supplied statement")
                    .1;
                assert!(*target < original);
                freed.saturating_add(
                    u128::from(original.saturating_sub(*target))
                        .saturating_mul(u128::from(vector_bytes)),
                )
            })
    }

    #[test]
    fn allowance_honors_the_floor_and_source_multiple() {
        let budget = AidBudget::default();
        assert_eq!(budget.multiple_of_source, 2);
        assert_eq!(budget.floor_bytes, 1_048_576);
        assert_eq!(budget.allowance_bytes(0), budget.floor_bytes);
        assert_eq!(budget.allowance_bytes(1), budget.floor_bytes);
        assert_eq!(budget.allowance_bytes(256), 2_097_152);
    }

    #[test]
    fn allowance_saturates_without_wrapping_and_supports_a_zero_multiple() {
        let budget = AidBudget {
            multiple_of_source: u32::MAX,
            floor_bytes: 0,
        };
        assert_eq!(budget.allowance_bytes(u64::MAX), u64::MAX);
        let floor_only = AidBudget {
            multiple_of_source: 0,
            floor_bytes: 123,
        };
        assert_eq!(floor_only.allowance_bytes(u64::MAX), 123);
    }

    #[test]
    fn hype_at_or_above_allowance_leaves_no_statement_questions() {
        let budget = AidBudget {
            multiple_of_source: 0,
            floor_bytes: 4096,
        };
        assert_eq!(budget.questions_per_statement(1, 1, 1), 0);
        assert_eq!(budget.questions_per_statement(1, 1, 2), 0);
        assert_eq!(budget.questions_per_statement(u64::MAX, 1, u32::MAX), 0);
    }

    #[test]
    fn measured_corpus_affords_one_statement_question_instead_of_ten() {
        let budget = AidBudget::default();
        let memories = 208_u64;
        let statements = 909_u64;
        let hype_per_memory = 6_u32;
        assert_eq!(QUESTION_VECTOR_BYTES, 4096);

        let allowance = budget.allowance_bytes(memories.saturating_add(statements));
        let questions = budget.questions_per_statement(memories, statements, hype_per_memory);
        assert_eq!(allowance, 9_150_464);
        assert_eq!(questions, 1);
        assert!(questions < 3);

        let hype_questions = memories.saturating_mul(u64::from(hype_per_memory));
        let held_bytes = hype_questions
            .saturating_add(statements.saturating_mul(u64::from(questions)))
            .saturating_mul(QUESTION_VECTOR_BYTES);
        assert_eq!(held_bytes, 8_835_072);
        assert!(held_bytes <= allowance);
        assert!(held_bytes.saturating_add(statements.saturating_mul(4096)) > allowance);
        assert!(
            hype_questions
                .saturating_add(statements.saturating_mul(10))
                .saturating_mul(4096)
                > allowance
        );
    }

    #[test]
    fn question_allocation_handles_empty_and_extreme_counts() {
        let budget = AidBudget::default();
        assert_eq!(budget.questions_per_statement(0, 0, 6), 0);
        assert_eq!(budget.questions_per_statement(0, 1, 0), 256);
        assert_eq!(budget.questions_per_statement(0, u64::MAX, 0), 0);
        assert_eq!(
            budget.questions_per_statement(u64::MAX, u64::MAX, u32::MAX),
            0
        );
        let unlimited = AidBudget {
            multiple_of_source: 0,
            floor_bytes: u64::MAX,
        };
        assert_eq!(unlimited.questions_per_statement(0, 1, 0), 256);
    }

    #[test]
    fn question_cap_matches_the_sealed_row_slot_space() {
        let row = super::super::sealed::AidRow {
            owner: [0; 16],
            slot: 0,
        };
        let addressable_slots = u32::from(!row.slot).saturating_add(1);
        assert_eq!(addressable_slots, 256);
        assert_eq!(QUESTIONS_PER_STATEMENT_CAP, addressable_slots);

        for available_questions in [0_u64, 1, 255, 256, 257, 300, u64::MAX] {
            let budget = AidBudget {
                multiple_of_source: 0,
                floor_bytes: available_questions.saturating_mul(QUESTION_VECTOR_BYTES),
            };
            assert_eq!(
                budget.questions_per_statement(0, 1, 0),
                available_questions.min(u64::from(addressable_slots)) as u32,
            );
        }
    }

    #[test]
    fn pressure_reports_holdings_allowance_and_nonnegative_excess() {
        let budget = AidBudget::default();
        assert_eq!(
            pressure(4096, budget, 1),
            AidPressure {
                held_bytes: 4096,
                allowance_bytes: 1_048_576,
                over_bytes: 0,
            }
        );
        assert_eq!(pressure(1_048_576, budget, 1).over_bytes, 0);
        assert_eq!(pressure(1_048_583, budget, 1).over_bytes, 7);
        assert_eq!(pressure(u64::MAX, budget, u64::MAX).over_bytes, 0);
    }

    #[test]
    fn trimming_starts_with_the_largest_set_without_erasing_its_bridge() {
        let statements = [([1; 16], Held(4)), ([2; 16], Held(10)), ([3; 16], Held(6))];
        let plan = trim_plan(&statements, 6_u64.saturating_mul(4096), 4096, 1);
        assert_eq!(plan.first(), Some(&([2; 16], TrimTo(5))));
        assert_eq!(plan, vec![([2; 16], TrimTo(5)), ([3; 16], TrimTo(5))]);
        assert_eq!(
            freed_bytes(&statements, &plan, 4096),
            6_u128.saturating_mul(4096)
        );
    }

    #[test]
    fn trimming_equal_sets_preserves_an_even_distribution() {
        let statements = [([3; 16], Held(5)), ([1; 16], Held(5)), ([2; 16], Held(5))];
        let plan = trim_plan(&statements, 4_u64.saturating_mul(4096), 4096, 1);
        assert_eq!(
            plan,
            vec![
                ([1; 16], TrimTo(3)),
                ([2; 16], TrimTo(4)),
                ([3; 16], TrimTo(4))
            ],
        );
        assert_eq!(
            freed_bytes(&statements, &plan, 4096),
            4_u128.saturating_mul(4096)
        );
    }

    #[test]
    fn partial_vector_excess_requires_a_whole_vector() {
        let statements = [([1; 16], Held(4))];
        let plan = trim_plan(&statements, 4097, 4096, 1);
        assert_eq!(plan, vec![([1; 16], TrimTo(2))]);
        let freed = freed_bytes(&statements, &plan, 4096);
        assert_eq!(freed, 8192);
        assert!(freed >= 4097);
    }

    #[test]
    fn unattainable_budget_returns_every_permitted_reduction_and_a_shortfall() {
        let statements = [
            ([1; 16], Held(1)),
            ([2; 16], Held(4)),
            ([3; 16], Held(8)),
            ([4; 16], Held(2)),
        ];
        let over_bytes = 20_u64.saturating_mul(4096);
        let plan = trim_plan(&statements, over_bytes, 4096, 2);
        assert_eq!(plan, vec![([3; 16], TrimTo(2)), ([2; 16], TrimTo(2))]);
        assert!(plan.iter().all(|(_, TrimTo(target))| *target >= 2));
        let freed = freed_bytes(&statements, &plan, 4096);
        assert_eq!(freed, 32_768);
        assert!(freed < u128::from(over_bytes));
    }

    #[test]
    fn no_excess_no_vectors_and_no_eligible_statements_have_empty_plans() {
        let statements = [([1; 16], Held(10))];
        assert_eq!(trim_plan(&statements, 0, 4096, 1), vec![]);
        assert_eq!(trim_plan(&statements, 4096, 0, 1), vec![]);
        assert_eq!(trim_plan(&[], 4096, 4096, 1), vec![]);
        assert_eq!(trim_plan(&statements, 4096, 4096, 10), vec![]);
        assert_eq!(trim_plan(&statements, 4096, 4096, 11), vec![]);
    }

    #[test]
    fn extreme_counts_trim_in_bounded_steps_without_byte_overflow() {
        let statements = [([2; 16], Held(u32::MAX)), ([1; 16], Held(u32::MAX))];
        let plan = trim_plan(&statements, u64::MAX, u64::MAX, 0);
        assert_eq!(plan, vec![([1; 16], TrimTo(u32::MAX.saturating_sub(1)))]);
        assert_eq!(
            freed_bytes(&statements, &plan, u64::MAX),
            u128::from(u64::MAX)
        );

        let plan = trim_plan(&statements, u64::MAX, 1, 0);
        assert_eq!(plan, vec![([1; 16], TrimTo(0)), ([2; 16], TrimTo(0))]);
        assert_eq!(freed_bytes(&statements, &plan, 1), 8_589_934_590);
        assert!(freed_bytes(&statements, &plan, 1) < u128::from(u64::MAX));
    }

    #[test]
    fn held_counts_and_trim_targets_are_distinct_types() {
        use core::any::TypeId;

        assert_ne!(TypeId::of::<Held>(), TypeId::of::<TrimTo>());
        assert_ne!(
            TypeId::of::<Vec<([u8; 16], Held)>>(),
            TypeId::of::<Vec<([u8; 16], TrimTo)>>(),
        );
        let statements = [([1; 16], Held(4))];
        assert_eq!(
            trim_plan(&statements, 4096, 4096, 1),
            vec![([1; 16], TrimTo(3))],
        );
        let plan = trim_plan(&statements, 4096, 4096, 1);
        let execution = super::super::trim::execute(&plan, &statements, 4096).unwrap();
        assert_eq!(execution.rows_removed, 1);
        assert_eq!(execution.bytes_freed, 4096);
        assert_eq!(
            super::super::trim::kept_slots(execution.ranges[0]),
            TrimTo(3)
        );

        let reversed_meanings =
            super::super::trim::execute(&[([1; 16], TrimTo(4))], &[([1; 16], Held(3))], 4096)
                .unwrap();
        assert!(reversed_meanings.ranges.is_empty());
        assert_eq!(reversed_meanings.rows_removed, 0);
        assert_eq!(reversed_meanings.bytes_freed, 0);
        assert_ne!(execution, reversed_meanings);
    }

    #[test]
    fn ceiling_search_reports_at_most_32_steps_across_the_full_count_range() {
        let removed_at =
            |ceiling: u32| u128::from(u32::MAX.saturating_sub(ceiling)).saturating_mul(2);
        let maximum_reduction = removed_at(0);

        assert_eq!(question_ceiling(0, u32::MAX, 1, removed_at), (u32::MAX, 32));
        assert_eq!(
            question_ceiling(0, u32::MAX, maximum_reduction, removed_at),
            (0, 32),
        );
        assert_eq!(
            question_ceiling(0, u32::MAX, u128::MAX, removed_at),
            (0, 32),
        );
        assert_eq!(question_ceiling(7, 7, 0, |_| 0), (7, 0));

        for floor in [0, 1, 2, 17, u32::MAX.saturating_sub(1), u32::MAX] {
            for required in [0, 1, 2, 17, maximum_reduction, u128::MAX] {
                let (ceiling, steps) = question_ceiling(floor, u32::MAX, required, removed_at);
                assert!(steps <= 32);
                assert!(ceiling >= floor);
                assert!(removed_at(ceiling) <= required);
                if ceiling > floor {
                    assert!(removed_at(ceiling.saturating_sub(1)) > required);
                }
            }
        }
    }
}
