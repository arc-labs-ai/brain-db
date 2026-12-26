//! Erasure obligations for plaintext entity-vector frames.
//!
//! Sealed classes are erased by destroying a key, so their compaction may be
//! lazy. Entity vectors are unsealed: key destruction cannot reach them, so
//! their physical overwrite is on the erasure critical path. A vector can
//! reconstruct its source text and must be removed when its entity loses its
//! last readable mention, is tombstoned, or loses its source to subject erasure.
//!
//! Planning performs no I/O. A caller records evidence only after every copy
//! of an obliged entity's plaintext vector has been physically overwritten,
//! including the original frames. Installing replacement frames or removing
//! a B-tree entry alone does not destroy the original plaintext bytes.
//!
//! A storage `CompactionReport` counts rows and bodies, not distinct entities
//! or physical overwrites. Its `rows_dropped` is not an entity-erasure receipt.

use std::collections::BTreeSet;

use brain_storage::frames::compact::CompactionIntent;

/// Why an entity's vector must go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorRemoval {
    /// The entity lost its last readable mention.
    LastMentionGone,
    /// The entity was tombstoned.
    Tombstoned,
    /// A subject erasure removed the mentions this vector was derived from.
    SubjectErased,
}

/// What must be true before an erasure may be reported as complete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErasureObligation {
    /// Entities whose plaintext vectors must be physically gone, once per entity.
    pub entities: Vec<([u8; 16], VectorRemoval)>,
    /// Frames that hold at least one of them, ordered by segment and offset.
    pub frames: Vec<(u64, u64)>,
}

/// Why a complete entity-vector erasure plan cannot be issued.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ErasurePlanError {
    /// An entity was obliged more than once, making entity accounting ambiguous.
    #[error("entity {entity:?} appears more than once in the erasure obligation")]
    DuplicateEntity {
        /// The repeated entity id.
        entity: [u8; 16],
    },
    /// These entities have no known frame, so their absence cannot be proven.
    #[error("obliged entities have no frame placement: {entities:?}")]
    MissingPlacements {
        /// All unplaced entity ids, ordered by id and without duplicates.
        entities: Vec<[u8; 16]>,
    },
}

impl ErasureObligation {
    /// Plan the full obligation against a caller's complete placement inventory.
    ///
    /// Every occurrence of each entity must be included in `placement`, even
    /// when several frames hold the same entity. An entity with no placement
    /// cannot be proven gone: the caller must recover its placement before
    /// retrying and must not discharge the obligation while it is unresolved.
    ///
    /// # Errors
    /// Returns [`ErasurePlanError::DuplicateEntity`] for repeated obligations,
    /// or [`ErasurePlanError::MissingPlacements`] naming every unplaced entity.
    /// No partial obligation is returned.
    pub fn plan(
        entities: Vec<([u8; 16], VectorRemoval)>,
        placement: &[([u8; 16], u64, u64)],
    ) -> Result<Self, ErasurePlanError> {
        let mut obliged = BTreeSet::new();
        for (entity, _) in &entities {
            if !obliged.insert(*entity) {
                return Err(ErasurePlanError::DuplicateEntity { entity: *entity });
            }
        }

        let placed: BTreeSet<_> = placement.iter().map(|(entity, _, _)| *entity).collect();
        let missing: Vec<_> = obliged.difference(&placed).copied().collect();
        if !missing.is_empty() {
            return Err(ErasurePlanError::MissingPlacements { entities: missing });
        }

        let ids: Vec<_> = obliged.into_iter().collect();
        Ok(Self {
            frames: frames_to_rewrite(&ids, placement),
            entities,
        })
    }
}

/// What a rewrite actually achieved, which is the receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ErasureEvidence {
    /// Distinct entities the rewrite was obliged to erase.
    pub entities_obliged: u64,
    /// Obliged entities whose every plaintext copy was physically overwritten.
    pub entities_removed: u64,
    /// Original frames whose obliged plaintext was physically overwritten.
    pub frames_rewritten: u64,
}

/// Whether the obligation is discharged.
///
/// Both entity counts and the original frame count must exactly match the
/// obligation. Partial removal, missing frame overwrites, overcounting, and
/// evidence for a smaller obligation all refuse completion.
/// Frame counts alone prove no entity's absence: one entity may span frames
/// and one frame may hold several entities. The caller must count an entity
/// as removed only after physically overwriting all its plaintext copies.
#[must_use]
pub fn is_discharged(o: &ErasureObligation, e: ErasureEvidence) -> bool {
    let Ok(entities_obliged) = u64::try_from(o.entities.len()) else {
        return false;
    };
    let Ok(frames_obliged) = u64::try_from(o.frames.len()) else {
        return false;
    };
    e.entities_obliged == entities_obliged
        && e.entities_removed == entities_obliged
        && e.frames_rewritten == frames_obliged
}

/// The unconditional compaction policy for plaintext entity-vector erasure.
///
/// Erasure always requires `Erase`. A `Reclaim` pass may be deferred or
/// interrupted while obliged plaintext remains readable.
#[must_use]
pub const fn required_intent() -> CompactionIntent {
    CompactionIntent::Erase
}

/// Select known frames holding obliged entities, deduplicated and ordered by
/// `(segment, offset)` so a rewrite walks forward.
///
/// This address selector does not certify placement coverage. An obliged
/// entity without a placement cannot be proven gone; the caller must retain
/// that entity's obligation and resolve its placement before discharge. Use
/// [`ErasureObligation::plan`] to report missing placements as a refusal
/// rather than treating this address list as a complete erasure plan.
#[must_use]
pub fn frames_to_rewrite(
    obliged: &[[u8; 16]],
    placement: &[([u8; 16], u64, u64)],
) -> Vec<(u64, u64)> {
    let obliged: BTreeSet<_> = obliged.iter().copied().collect();
    placement
        .iter()
        .filter(|(entity, _, _)| obliged.contains(entity))
        .map(|(_, segment, offset)| (*segment, *offset))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obligation() -> ErasureObligation {
        ErasureObligation::plan(
            vec![
                ([1; 16], VectorRemoval::LastMentionGone),
                ([2; 16], VectorRemoval::Tombstoned),
                ([3; 16], VectorRemoval::SubjectErased),
            ],
            &[([1; 16], 4, 10), ([2; 16], 4, 10), ([3; 16], 4, 20)],
        )
        .unwrap()
    }

    #[test]
    fn partial_erasure_even_one_entity_short_is_not_a_receipt() {
        let obligation = obligation();
        for entities_removed in [0, 1, 2] {
            assert!(!is_discharged(
                &obligation,
                ErasureEvidence {
                    entities_obliged: 3,
                    entities_removed,
                    frames_rewritten: 2,
                }
            ));
        }
    }

    #[test]
    fn only_exact_entity_accounting_discharges_the_obligation() {
        let obligation = obligation();
        let complete = ErasureEvidence {
            entities_obliged: 3,
            entities_removed: 3,
            frames_rewritten: 2,
        };
        assert!(is_discharged(&obligation, complete));
        for entities_removed in [4, u64::MAX] {
            assert!(!is_discharged(
                &obligation,
                ErasureEvidence {
                    entities_removed,
                    ..complete
                }
            ));
        }
        for entities_obliged in [0, 2, 4, u64::MAX] {
            assert!(!is_discharged(
                &obligation,
                ErasureEvidence {
                    entities_obliged,
                    entities_removed: entities_obliged,
                    ..complete
                }
            ));
        }
        assert!(!is_discharged(
            &obligation,
            ErasureEvidence {
                entities_obliged: 2,
                ..complete
            }
        ));
        for frames_rewritten in [0, 1, 3, u64::MAX] {
            assert!(!is_discharged(
                &obligation,
                ErasureEvidence {
                    frames_rewritten,
                    ..complete
                }
            ));
        }
    }

    #[test]
    fn empty_obligation_is_discharged_by_empty_evidence() {
        let obligation = ErasureObligation::plan(vec![], &[]).unwrap();
        assert_eq!(
            obligation,
            ErasureObligation {
                entities: vec![],
                frames: vec![]
            }
        );
        assert!(is_discharged(&obligation, ErasureEvidence::default()));
        assert!(!is_discharged(
            &obligation,
            ErasureEvidence {
                entities_obliged: 1,
                entities_removed: 1,
                frames_rewritten: 0,
            }
        ));
        for frames_rewritten in [1, u64::MAX] {
            assert!(!is_discharged(
                &obligation,
                ErasureEvidence {
                    frames_rewritten,
                    ..ErasureEvidence::default()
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
    fn discharge_tracks_frame_placements_independently_of_entity_count() {
        let entities = vec![([1; 16], VectorRemoval::SubjectErased)];
        let one_frame = ErasureObligation::plan(entities.clone(), &[([1; 16], 0, 0)]).unwrap();
        let two_frames =
            ErasureObligation::plan(entities, &[([1; 16], 0, 0), ([1; 16], 0, 10)]).unwrap();
        let evidence = ErasureEvidence {
            entities_obliged: 1,
            entities_removed: 1,
            frames_rewritten: 1,
        };
        assert!(is_discharged(&one_frame, evidence));
        assert!(!is_discharged(&two_frames, evidence));
        assert!(is_discharged(
            &two_frames,
            ErasureEvidence {
                frames_rewritten: 2,
                ..evidence
            }
        ));
    }

    #[test]
    fn three_entities_sharing_one_frame_require_one_rewrite() {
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
    fn selection_omits_unobliged_frames_and_orders_every_entity_occurrence() {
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
    fn obligation_preserves_entities_reasons_and_all_selected_frames() {
        let obligation = obligation();
        assert_eq!(
            obligation.entities,
            vec![
                ([1; 16], VectorRemoval::LastMentionGone),
                ([2; 16], VectorRemoval::Tombstoned),
                ([3; 16], VectorRemoval::SubjectErased),
            ]
        );
        assert_eq!(obligation.frames, vec![(4, 10), (4, 20)]);
    }

    #[test]
    fn unplaced_entities_are_named_instead_of_vanishing_from_the_plan() {
        let placement = [([1; 16], 4, 10), ([9; 16], 7, 20)];
        assert_eq!(
            ErasureObligation::plan(
                vec![
                    ([3; 16], VectorRemoval::SubjectErased),
                    ([1; 16], VectorRemoval::LastMentionGone),
                    ([2; 16], VectorRemoval::Tombstoned),
                ],
                &placement,
            ),
            Err(ErasurePlanError::MissingPlacements {
                entities: vec![[2; 16], [3; 16]],
            })
        );
        assert_eq!(
            ErasureObligation::plan(vec![([8; 16], VectorRemoval::SubjectErased)], &[],),
            Err(ErasurePlanError::MissingPlacements {
                entities: vec![[8; 16]]
            })
        );
    }

    #[test]
    fn repeated_entity_obligations_refuse_ambiguous_accounting() {
        assert_eq!(
            ErasureObligation::plan(
                vec![
                    ([1; 16], VectorRemoval::LastMentionGone),
                    ([1; 16], VectorRemoval::Tombstoned),
                ],
                &[([1; 16], 0, 0)],
            ),
            Err(ErasurePlanError::DuplicateEntity { entity: [1; 16] })
        );
    }
}
