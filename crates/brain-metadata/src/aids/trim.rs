//! Pure deletion ranges and accounting for statement-question trims.

use std::collections::BTreeMap;

use super::budget::{Held, TrimTo};

/// A requested deletion must start at an addressable question slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TrimError {
    #[error("statement {statement:?} cannot start deletion at {target:?} questions; maximum slot is {maximum_slot}")]
    UnaddressableTarget {
        statement: [u8; 16],
        target: TrimTo,
        maximum_slot: u8,
    },
}

/// One contiguous run of question rows to delete: every slot at or above
/// `from_slot` for this statement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotRange {
    pub statement: [u8; 16],
    pub from_slot: u8,
}

impl TryFrom<([u8; 16], TrimTo)> for SlotRange {
    type Error = TrimError;

    fn try_from((statement, target): ([u8; 16], TrimTo)) -> Result<Self, Self::Error> {
        let from_slot = u8::try_from(target.0).map_err(|_| TrimError::UnaddressableTarget {
            statement,
            target,
            maximum_slot: u8::MAX,
        })?;
        Ok(Self {
            statement,
            from_slot,
        })
    }
}

/// What applying a plan removes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrimExecution {
    /// Ranges to delete, ordered by statement for a forward keyspace walk.
    pub ranges: Vec<SlotRange>,
    pub rows_removed: u64,
    pub bytes_freed: u64,
}

/// Turn a plan into deletions against densely numbered question rows.
///
/// `held` contains current question counts, with slots starting at zero.
/// Absent statements and targets already met contribute nothing. The one-byte
/// question index limits each statement to 256 rows; larger supplied holdings
/// account for only those representable rows. Repeated holdings use the largest
/// count, and repeated requests use the smallest target, without counting any
/// deleted row twice. Byte accounting saturates at `u64::MAX`.
///
/// `vector_bytes` is the caller's accounting unit per removed question. It may
/// describe vector payload bytes or the complete persisted value size.
/// A deletion starting outside the question slot space is refused.
///
/// Current holdings and retention targets cannot exchange positions.
///
/// ```compile_fail,E0308
/// use brain_metadata::aids::budget::{Held, TrimTo};
/// use brain_metadata::aids::trim::execute;
///
/// let plan = [([1; 16], TrimTo(2))];
/// let held = [([1; 16], Held(10))];
/// let _ = execute(&held, &plan, 4096);
/// ```
pub fn execute(
    plan: &[([u8; 16], TrimTo)],
    held: &[([u8; 16], Held)],
    vector_bytes: u64,
) -> Result<TrimExecution, TrimError> {
    let maximum_rows = u32::from(u8::MAX).saturating_add(1);
    let mut holdings = BTreeMap::<[u8; 16], Held>::new();
    for &(statement, Held(count)) in held {
        let rows = Held(count.min(maximum_rows));
        holdings
            .entry(statement)
            .and_modify(|current| *current = (*current).max(rows))
            .or_insert(rows);
    }

    let mut targets = BTreeMap::<[u8; 16], TrimTo>::new();
    for &(statement, trim_to) in plan {
        targets
            .entry(statement)
            .and_modify(|current| current.0 = current.0.min(trim_to.0))
            .or_insert(trim_to);
    }

    let mut ranges = Vec::new();
    let mut rows_removed = 0_u64;
    for (statement, trim_to) in targets {
        let Some(&Held(rows)) = holdings.get(&statement) else {
            continue;
        };
        if trim_to.0 >= rows {
            continue;
        }

        ranges.push(SlotRange::try_from((statement, trim_to))?);
        rows_removed = rows_removed.saturating_add(u64::from(rows.saturating_sub(trim_to.0)));
    }

    Ok(TrimExecution {
        ranges,
        rows_removed,
        bytes_freed: rows_removed.saturating_mul(vector_bytes),
    })
}

/// Whether the execution frees at least the bytes demanded by pressure.
#[must_use]
pub fn clears_pressure(execution: &TrimExecution, over_bytes: u64) -> bool {
    execution.bytes_freed >= over_bytes
}

/// Number of slots retained below the deletion range's starting slot.
#[must_use]
pub fn kept_slots(range: SlotRange) -> TrimTo {
    TrimTo(u32::from(range.from_slot))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn types_prevent_swapping_plan_and_holdings_at_compile_time() {
        let plan = [([1; 16], TrimTo(2))];
        let held = [([1; 16], Held(10))];
        let correct = execute(&plan, &held, 4096).unwrap();
        assert_eq!(
            correct.ranges,
            vec![SlotRange {
                statement: [1; 16],
                from_slot: 2,
            }]
        );
        assert_eq!(correct.rows_removed, 8);
        assert_eq!(correct.bytes_freed, 32_768);

        let transposed_plan = held.map(|(statement, Held(count))| (statement, TrimTo(count)));
        let transposed_held = plan.map(|(statement, TrimTo(count))| (statement, Held(count)));
        let transposed = execute(&transposed_plan, &transposed_held, 4096).unwrap();
        assert_eq!(
            transposed,
            TrimExecution {
                ranges: Vec::new(),
                rows_removed: 0,
                bytes_freed: 0,
            }
        );
        assert_ne!(correct, transposed);
    }

    #[test]
    fn deletion_ranges_refuse_targets_above_the_last_question_slot() {
        assert_eq!(
            SlotRange::try_from(([1; 16], TrimTo(255))),
            Ok(SlotRange {
                statement: [1; 16],
                from_slot: 255,
            })
        );
        for target in [256, 257, 512, u32::MAX] {
            assert_eq!(
                SlotRange::try_from(([1; 16], TrimTo(target))),
                Err(TrimError::UnaddressableTarget {
                    statement: [1; 16],
                    target: TrimTo(target),
                    maximum_slot: 255,
                }),
            );
            let execution = execute(
                &[([1; 16], TrimTo(target))],
                &[([1; 16], Held(u32::MAX))],
                4096,
            )
            .unwrap();
            assert_eq!(
                execution,
                TrimExecution {
                    ranges: Vec::new(),
                    rows_removed: 0,
                    bytes_freed: 0,
                }
            );
        }
    }

    #[test]
    fn ten_questions_trimmed_to_two_remove_eight_vectors() {
        let execution = execute(&[([1; 16], TrimTo(2))], &[([1; 16], Held(10))], 4096).unwrap();

        assert_eq!(
            execution.ranges,
            vec![SlotRange {
                statement: [1; 16],
                from_slot: 2,
            }]
        );
        assert_eq!(kept_slots(execution.ranges[0]), TrimTo(2));
        assert_eq!(execution.rows_removed, 8);
        assert_eq!(execution.bytes_freed, 32_768);
    }

    #[test]
    fn targets_already_met_produce_no_ranges() {
        let execution = execute(
            &[([1; 16], TrimTo(10)), ([2; 16], TrimTo(11))],
            &[([1; 16], Held(10)), ([2; 16], Held(10))],
            4096,
        )
        .unwrap();

        assert!(execution.ranges.is_empty());
        assert_eq!(execution.rows_removed, 0);
        assert_eq!(execution.bytes_freed, 0);
    }

    #[test]
    fn absent_statements_owe_no_deletions() {
        let execution = execute(&[([1; 16], TrimTo(0))], &[([2; 16], Held(10))], 4096).unwrap();

        assert!(execution.ranges.is_empty());
        assert_eq!(execution.rows_removed, 0);
        assert_eq!(execution.bytes_freed, 0);
    }

    #[test]
    fn shuffled_plan_returns_ranges_in_statement_order() {
        let execution = execute(
            &[
                ([3; 16], TrimTo(3)),
                ([1; 16], TrimTo(1)),
                ([2; 16], TrimTo(2)),
            ],
            &[([2; 16], Held(6)), ([3; 16], Held(7)), ([1; 16], Held(5))],
            4096,
        )
        .unwrap();

        assert_eq!(
            execution.ranges,
            vec![
                SlotRange {
                    statement: [1; 16],
                    from_slot: 1,
                },
                SlotRange {
                    statement: [2; 16],
                    from_slot: 2,
                },
                SlotRange {
                    statement: [3; 16],
                    from_slot: 3,
                },
            ]
        );
        assert_eq!(execution.rows_removed, 12);
        assert_eq!(execution.bytes_freed, 49_152);
    }

    #[test]
    fn zero_target_removes_every_held_row() {
        let execution = execute(&[([1; 16], TrimTo(0))], &[([1; 16], Held(10))], 4096).unwrap();

        assert_eq!(
            execution.ranges,
            vec![SlotRange {
                statement: [1; 16],
                from_slot: 0,
            }]
        );
        assert_eq!(kept_slots(execution.ranges[0]), TrimTo(0));
        assert_eq!(execution.rows_removed, 10);
        assert_eq!(execution.bytes_freed, 40_960);
    }

    #[test]
    fn empty_holdings_produce_no_range() {
        let execution = execute(&[([1; 16], TrimTo(0))], &[([1; 16], Held(0))], 4096).unwrap();

        assert!(execution.ranges.is_empty());
        assert_eq!(execution.rows_removed, 0);
        assert_eq!(execution.bytes_freed, 0);
    }

    #[test]
    fn pressure_requires_enough_freed_bytes() {
        let execution = execute(&[([1; 16], TrimTo(2))], &[([1; 16], Held(10))], 4096).unwrap();

        assert!(!clears_pressure(&execution, 32_769));
        assert!(clears_pressure(&execution, 32_768));
        assert!(clears_pressure(&execution, 32_767));
        assert!(clears_pressure(&execution, 0));
    }

    #[test]
    fn empty_plan_frees_nothing_and_cannot_clear_positive_pressure() {
        let execution = execute(&[], &[([1; 16], Held(10))], 4096).unwrap();

        assert_eq!(
            execution,
            TrimExecution {
                ranges: Vec::new(),
                rows_removed: 0,
                bytes_freed: 0,
            }
        );
        assert!(!clears_pressure(&execution, 1));
        assert!(clears_pressure(&execution, 0));
    }

    #[test]
    fn last_slot_is_removable_and_large_targets_do_not_wrap() {
        let execution = execute(&[([1; 16], TrimTo(255))], &[([1; 16], Held(256))], 4096).unwrap();

        assert_eq!(
            execution.ranges,
            vec![SlotRange {
                statement: [1; 16],
                from_slot: 255,
            }]
        );
        assert_eq!(kept_slots(execution.ranges[0]), TrimTo(255));
        assert_eq!(execution.rows_removed, 1);
        assert_eq!(execution.bytes_freed, 4096);

        let execution = execute(
            &[([1; 16], TrimTo(u32::MAX))],
            &[([1; 16], Held(u32::MAX))],
            4096,
        )
        .unwrap();
        assert!(execution.ranges.is_empty());
        assert_eq!(execution.rows_removed, 0);
        assert_eq!(execution.bytes_freed, 0);
    }

    #[test]
    fn holdings_cannot_claim_more_rows_than_the_keyspace_contains() {
        let execution =
            execute(&[([1; 16], TrimTo(0))], &[([1; 16], Held(u32::MAX))], 4096).unwrap();

        assert_eq!(
            execution.ranges,
            vec![SlotRange {
                statement: [1; 16],
                from_slot: 0,
            }]
        );
        assert_eq!(execution.rows_removed, 256);
        assert_eq!(execution.bytes_freed, 1_048_576);
        assert!(!clears_pressure(&execution, 1_048_577));
    }

    #[test]
    fn repeated_requests_count_each_deleted_row_once() {
        let execution = execute(
            &[
                ([1; 16], TrimTo(5)),
                ([1; 16], TrimTo(2)),
                ([1; 16], TrimTo(7)),
            ],
            &[([1; 16], Held(10)), ([1; 16], Held(8))],
            4096,
        )
        .unwrap();

        assert_eq!(
            execution.ranges,
            vec![SlotRange {
                statement: [1; 16],
                from_slot: 2,
            }]
        );
        assert_eq!(execution.rows_removed, 8);
        assert_eq!(execution.bytes_freed, 32_768);
    }

    #[test]
    fn byte_accounting_uses_the_supplied_unit_and_saturates() {
        let plan = [([1; 16], TrimTo(0))];
        let held = [([1; 16], Held(2))];
        let value_bytes = super::super::tables::STATEMENT_QUESTION_VALUE_BYTES as u64;
        assert_eq!(value_bytes, 4097);
        assert_eq!(
            execute(&plan, &held, value_bytes).unwrap().bytes_freed,
            8194
        );

        let execution = execute(&plan, &held, u64::MAX).unwrap();
        assert_eq!(execution.rows_removed, 2);
        assert_eq!(execution.bytes_freed, u64::MAX);
        assert!(clears_pressure(&execution, u64::MAX));

        let execution = execute(&plan, &held, 0).unwrap();
        assert_eq!(execution.rows_removed, 2);
        assert_eq!(execution.bytes_freed, 0);
        assert!(!clears_pressure(&execution, 1));
    }
}
