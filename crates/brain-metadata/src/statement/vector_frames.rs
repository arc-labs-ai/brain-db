//! Erasure obligations for plaintext statement-vector frames.
//!
//! Sealed classes erase by key destruction and may compact lazily. A
//! statement's vector is outside every key, so its compaction is the erasure:
//! every plaintext copy must be physically removed before completion.
//!
//! Planning performs no I/O or sealing. A caller records evidence only after
//! physically overwriting every obliged vector's plaintext copies, including
//! the original frames. Replacement frames or an index deletion alone leave
//! the original vectors readable. A claim's row, object and chain position
//! survive subject erasure; its vector can reconstruct its source text.
//!
//! A storage `CompactionReport` counts rows and bodies, not distinct statements
//! or physical overwrites. Its `rows_dropped` is not a statement-erasure receipt.

use std::collections::BTreeSet;

use brain_storage::frames::compact::CompactionIntent;

/// Why a statement's vector must be physically removed.
///
/// A claim is not sealed, so none of these is discharged by destroying a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatementVectorRemoval {
    /// Retracted outright.
    Retracted,
    /// Superseded, and the chain no longer answers from it.
    Superseded,
    /// Its last evidence memory was forgotten.
    EvidenceGone,
    /// Subject erasure removed its source memories. The claim's own row
    /// survives; its vector must go because it approximates its source text.
    SubjectErased,
}

/// Which statement vectors must be gone, and where they sit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatementErasure {
    /// Statements whose plaintext vectors must be physically gone, once each.
    pub statements: Vec<([u8; 16], StatementVectorRemoval)>,
    /// Frames holding at least one obliged statement, ordered by segment and offset.
    pub frames: Vec<(u64, u64)>,
}

/// Why a complete statement-vector erasure plan cannot be issued.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StatementErasurePlanError {
    /// A statement was obliged more than once, making accounting ambiguous.
    #[error("statement {statement:?} appears more than once in the erasure obligation")]
    DuplicateStatement {
        /// The repeated statement id.
        statement: [u8; 16],
    },
    /// These statements have no known frame, so their absence cannot be proven.
    #[error("obliged statements have no frame placement: {statements:?}")]
    MissingPlacements {
        /// All unplaced statement ids, ordered by id and without duplicates.
        statements: Vec<[u8; 16]>,
    },
}

impl StatementErasure {
    /// Plan the full obligation against a caller's complete placement inventory.
    ///
    /// Every occurrence of each statement must be included in `placement`,
    /// even when several frames hold the same statement. Missing placements
    /// must be recovered before retrying; unresolved statements remain obliged.
    ///
    /// # Errors
    /// Returns [`StatementErasurePlanError::DuplicateStatement`] for repeated
    /// obligations, or [`StatementErasurePlanError::MissingPlacements`] naming
    /// every unplaced statement. No partial obligation is returned.
    pub fn plan(
        statements: Vec<([u8; 16], StatementVectorRemoval)>,
        placement: &[([u8; 16], u64, u64)],
    ) -> Result<Self, StatementErasurePlanError> {
        let mut obliged = BTreeSet::new();
        for (statement, _) in &statements {
            if !obliged.insert(*statement) {
                return Err(StatementErasurePlanError::DuplicateStatement {
                    statement: *statement,
                });
            }
        }

        let placed: BTreeSet<_> = placement
            .iter()
            .map(|(statement, _, _)| *statement)
            .collect();
        let missing: Vec<_> = obliged.difference(&placed).copied().collect();
        if !missing.is_empty() {
            return Err(StatementErasurePlanError::MissingPlacements {
                statements: missing,
            });
        }

        let ids: Vec<_> = obliged.into_iter().collect();
        Ok(Self {
            frames: frames_to_rewrite(&ids, placement),
            statements,
        })
    }
}

/// What a rewrite actually achieved, which is the receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StatementErasureEvidence {
    /// Distinct statements the rewrite was obliged to erase.
    pub obliged: u64,
    /// Obliged statements whose every plaintext vector copy was overwritten.
    pub removed: u64,
    /// Original frames whose obliged plaintext was physically overwritten.
    pub frames_rewritten: u64,
}

/// Complete only when every obliged vector is gone.
///
/// Both statement counts and the original frame count must exactly match the
/// obligation. Partial removal, missing frame overwrites, overcounting and
/// evidence for a smaller obligation refuse completion.
/// Frame counts alone prove no statement's absence: one statement may span
/// frames and one frame may hold several statements. A caller counts a
/// statement as removed only after physically overwriting all its vector copies.
#[must_use]
pub fn is_discharged(o: &StatementErasure, e: StatementErasureEvidence) -> bool {
    let Ok(obliged) = u64::try_from(o.statements.len()) else {
        return false;
    };
    let Ok(frames_obliged) = u64::try_from(o.frames.len()) else {
        return false;
    };
    e.obliged == obliged && e.removed == obliged && e.frames_rewritten == frames_obliged
}

/// The unconditional compaction policy for plaintext statement-vector erasure.
/// A deferred `Reclaim` pass leaves obliged plaintext readable.
#[must_use]
pub const fn required_intent() -> CompactionIntent {
    CompactionIntent::Erase
}

/// Frames holding at least one obliged statement, ordered `(segment, offset)`.
///
/// This address selector does not certify placement coverage. An obliged
/// statement without a placement remains obliged and cannot be proven gone.
/// Use [`StatementErasure::plan`] to refuse missing placements rather than
/// treating the selected addresses as a complete erasure plan.
#[must_use]
pub fn frames_to_rewrite(
    obliged: &[[u8; 16]],
    placement: &[([u8; 16], u64, u64)],
) -> Vec<(u64, u64)> {
    let obliged: BTreeSet<_> = obliged.iter().copied().collect();
    placement
        .iter()
        .filter(|(statement, _, _)| obliged.contains(statement))
        .map(|(_, segment, offset)| (*segment, *offset))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Whether a removal reason is reached by destroying a subject key.
///
/// Always false: every statement-vector removal requires physical compaction.
#[must_use]
pub fn reached_by_key_destruction(reason: StatementVectorRemoval) -> bool {
    match reason {
        StatementVectorRemoval::Retracted => false,
        StatementVectorRemoval::Superseded => false,
        StatementVectorRemoval::EvidenceGone => false,
        StatementVectorRemoval::SubjectErased => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obligation() -> StatementErasure {
        StatementErasure::plan(
            vec![
                ([1; 16], StatementVectorRemoval::Retracted),
                ([2; 16], StatementVectorRemoval::Superseded),
                ([3; 16], StatementVectorRemoval::EvidenceGone),
                ([4; 16], StatementVectorRemoval::SubjectErased),
            ],
            &[
                ([1; 16], 4, 10),
                ([2; 16], 4, 10),
                ([3; 16], 4, 20),
                ([4; 16], 4, 20),
            ],
        )
        .unwrap()
    }

    #[test]
    fn no_statement_removal_reason_is_reached_by_key_destruction() {
        assert!(!reached_by_key_destruction(
            StatementVectorRemoval::Retracted
        ));
        assert!(!reached_by_key_destruction(
            StatementVectorRemoval::Superseded
        ));
        assert!(!reached_by_key_destruction(
            StatementVectorRemoval::EvidenceGone
        ));
        assert!(!reached_by_key_destruction(
            StatementVectorRemoval::SubjectErased
        ));
    }

    #[test]
    fn partial_erasure_even_one_statement_short_is_not_a_receipt() {
        let obligation = obligation();
        for removed in [0, 1, 2, 3] {
            assert!(!is_discharged(
                &obligation,
                StatementErasureEvidence {
                    obliged: 4,
                    removed,
                    frames_rewritten: 2,
                }
            ));
        }
    }

    #[test]
    fn only_exact_statement_accounting_discharges_the_obligation() {
        let obligation = obligation();
        let complete = StatementErasureEvidence {
            obliged: 4,
            removed: 4,
            frames_rewritten: 2,
        };
        assert!(is_discharged(&obligation, complete));
        for removed in [5, u64::MAX] {
            assert!(!is_discharged(
                &obligation,
                StatementErasureEvidence {
                    removed,
                    ..complete
                }
            ));
        }
        for obliged in [0, 3, 5, u64::MAX] {
            assert!(!is_discharged(
                &obligation,
                StatementErasureEvidence {
                    obliged,
                    removed: obliged,
                    ..complete
                }
            ));
            assert!(!is_discharged(
                &obligation,
                StatementErasureEvidence {
                    obliged,
                    ..complete
                }
            ));
        }
        for frames_rewritten in [0, 1, 3, u64::MAX] {
            assert!(!is_discharged(
                &obligation,
                StatementErasureEvidence {
                    frames_rewritten,
                    ..complete
                }
            ));
        }
    }

    #[test]
    fn empty_obligation_is_discharged_by_empty_evidence() {
        let obligation = StatementErasure::plan(vec![], &[]).unwrap();
        assert_eq!(
            obligation,
            StatementErasure {
                statements: vec![],
                frames: vec![]
            }
        );
        assert!(is_discharged(
            &obligation,
            StatementErasureEvidence::default()
        ));
        assert!(!is_discharged(
            &obligation,
            StatementErasureEvidence {
                obliged: 1,
                removed: 1,
                frames_rewritten: 0,
            }
        ));
        for frames_rewritten in [1, u64::MAX] {
            assert!(!is_discharged(
                &obligation,
                StatementErasureEvidence {
                    frames_rewritten,
                    ..StatementErasureEvidence::default()
                }
            ));
        }
    }

    #[test]
    fn plaintext_erasure_policy_is_unconditionally_erase() {
        const INTENT: CompactionIntent = required_intent();
        assert_eq!(INTENT, CompactionIntent::Erase);
    }

    #[test]
    fn discharge_tracks_frame_placements_independently_of_statement_count() {
        let statements = vec![([1; 16], StatementVectorRemoval::SubjectErased)];
        let one_frame = StatementErasure::plan(statements.clone(), &[([1; 16], 0, 0)]).unwrap();
        let two_frames =
            StatementErasure::plan(statements, &[([1; 16], 0, 0), ([1; 16], 0, 10)]).unwrap();
        let evidence = StatementErasureEvidence {
            obliged: 1,
            removed: 1,
            frames_rewritten: 1,
        };
        assert!(is_discharged(&one_frame, evidence));
        assert!(!is_discharged(&two_frames, evidence));
        assert!(is_discharged(
            &two_frames,
            StatementErasureEvidence {
                frames_rewritten: 2,
                ..evidence
            }
        ));
    }

    #[test]
    fn statements_sharing_one_frame_require_one_rewrite() {
        assert_eq!(
            frames_to_rewrite(
                &[[1; 16], [2; 16], [3; 16], [1; 16]],
                &[
                    ([1; 16], 5, 9),
                    ([2; 16], 5, 9),
                    ([3; 16], 5, 9),
                    ([1; 16], 5, 9),
                ],
            ),
            vec![(5, 9)]
        );
    }

    #[test]
    fn selection_omits_unobliged_frames_and_orders_every_statement_occurrence() {
        let placement = [
            ([1; 16], u64::MAX, u64::MAX),
            ([9; 16], 0, 0),
            ([2; 16], 2, 20),
            ([1; 16], 1, 30),
            ([2; 16], 1, 10),
            ([1; 16], 2, 20),
        ];
        assert_eq!(
            frames_to_rewrite(&[[1; 16], [2; 16]], &placement),
            vec![(1, 10), (1, 30), (2, 20), (u64::MAX, u64::MAX),]
        );
        assert_eq!(frames_to_rewrite(&[], &placement), vec![]);
        assert_eq!(frames_to_rewrite(&[[9; 16]], &[]), vec![]);
    }

    #[test]
    fn obligation_preserves_statements_reasons_and_all_selected_frames() {
        let obligation = obligation();
        assert_eq!(
            obligation.statements,
            vec![
                ([1; 16], StatementVectorRemoval::Retracted),
                ([2; 16], StatementVectorRemoval::Superseded),
                ([3; 16], StatementVectorRemoval::EvidenceGone),
                ([4; 16], StatementVectorRemoval::SubjectErased),
            ]
        );
        assert_eq!(obligation.frames, vec![(4, 10), (4, 20)]);
    }

    #[test]
    fn unplaced_statements_are_named_instead_of_vanishing_from_the_plan() {
        let placement = [([1; 16], 4, 10), ([9; 16], 7, 20)];
        assert_eq!(
            StatementErasure::plan(
                vec![
                    ([3; 16], StatementVectorRemoval::SubjectErased),
                    ([1; 16], StatementVectorRemoval::Retracted),
                    ([2; 16], StatementVectorRemoval::EvidenceGone),
                ],
                &placement,
            ),
            Err(StatementErasurePlanError::MissingPlacements {
                statements: vec![[2; 16], [3; 16]],
            })
        );
        assert_eq!(
            StatementErasure::plan(vec![([8; 16], StatementVectorRemoval::SubjectErased)], &[],),
            Err(StatementErasurePlanError::MissingPlacements {
                statements: vec![[8; 16]],
            })
        );
    }

    #[test]
    fn repeated_statement_obligations_refuse_ambiguous_accounting() {
        assert_eq!(
            StatementErasure::plan(
                vec![
                    ([1; 16], StatementVectorRemoval::Retracted),
                    ([1; 16], StatementVectorRemoval::Superseded),
                ],
                &[([1; 16], 0, 0)],
            ),
            Err(StatementErasurePlanError::DuplicateStatement { statement: [1; 16] })
        );
    }
}
