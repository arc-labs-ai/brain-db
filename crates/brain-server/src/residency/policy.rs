//! §8c's eviction policy: which Active space is the candidate, its exclusions
//! and guard, and what an eviction is allowed to drop.

use brain_metadata::tables::residency::ResidentBudget;

/// A thing a space owns or occupies, and what eviction may do with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceArtifact {
    /// The space's own RAM-only derived graph.
    SpaceHnswGraph,
    /// The decrypted resident view of the space's rows.
    DecryptedResidentView,
    /// The space's sealed row payloads.
    RowPayloads,
    /// The space's vector arena slots.
    VectorArenaSlots,
    /// The space's archived rows.
    ArchiveSegment,
    /// The lexical indexes over the space's memory and statement text.
    SpaceLexicalIndex,
    /// The namespace's retrieval-aid cache.
    NamespaceAidCache,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Disposition {
    /// Derived from rows that stay on disk.
    DropAndRebuild,
    /// The only copy; dropping it is data loss.
    Authoritative,
    /// Derived from rows that stay on disk, but rebuilt only at boot or by an
    /// operator rebuild, so eviction keeps it.
    RetainedDerived,
    /// Owned by the namespace, not by one space.
    NotSpaceScoped,
}

/// Returns what eviction may do with an artifact.
#[must_use]
pub const fn disposition(artifact: SpaceArtifact) -> Disposition {
    match artifact {
        SpaceArtifact::SpaceHnswGraph | SpaceArtifact::DecryptedResidentView => {
            Disposition::DropAndRebuild
        }
        SpaceArtifact::RowPayloads
        | SpaceArtifact::VectorArenaSlots
        | SpaceArtifact::ArchiveSegment => Disposition::Authoritative,
        SpaceArtifact::SpaceLexicalIndex => Disposition::RetainedDerived,
        SpaceArtifact::NamespaceAidCache => Disposition::NotSpaceScoped,
    }
}

/// Everything an eviction drops, and nothing else.
pub const EVICTION_DROPS: &[SpaceArtifact] = &[
    SpaceArtifact::SpaceHnswGraph,
    SpaceArtifact::DecryptedResidentView,
];

/// Whether an eviction may drop this artifact.
#[must_use]
pub const fn eviction_may_drop(artifact: SpaceArtifact) -> bool {
    matches!(disposition(artifact), Disposition::DropAndRebuild)
}

/// Why a space cannot be evicted at all.
///
/// A legal hold is a durable row in the space's store and is read inside the
/// eviction transaction. An in-flight write is runtime state held by the
/// writer task and must be supplied by the caller. Erasure phase two is in a
/// `(namespace, subject)` receipt log with no space dimension, so it too must
/// be supplied by the caller. §8c's namespace-KB exclusion is absent: the KB
/// is the all-zero subject inside ordinary spaces, with no separate directory,
/// ordinal, or residency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exclusion {
    /// A write is in flight or a transaction is open against the space.
    InFlightWrite,
    /// A legal hold covers the space or a subject in it.
    LegalHold,
    /// The space still owes erasure phase 2.
    ErasurePhaseTwoOutstanding,
}

/// Why an otherwise evictable space is not evicted yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Guard {
    /// The space has not been resident long enough.
    MinimumResidency { remaining_nanos: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Evictability {
    Evictable,
    Excluded(Exclusion),
    Guarded(Guard),
}

/// One Active space, as the policy sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Candidate {
    pub space_id: [u8; 16],
    /// What this space is charged against the namespace's budget.
    pub charged_bytes: u64,
    /// The signal used for eviction ordering.
    pub last_recalled_at_unix_nanos: u64,
    /// When the current Active period began.
    pub activated_at_unix_nanos: u64,
    /// A runtime or hold exclusion already established by the caller.
    pub excluded: Option<Exclusion>,
}

/// Whether this candidate may be evicted now.
#[must_use]
pub fn evictability(
    candidate: &Candidate,
    now_unix_nanos: u64,
    minimum_residency_nanos: u64,
) -> Evictability {
    if let Some(exclusion) = candidate.excluded {
        return Evictability::Excluded(exclusion);
    }
    let elapsed = now_unix_nanos.saturating_sub(candidate.activated_at_unix_nanos);
    if elapsed < minimum_residency_nanos {
        Evictability::Guarded(Guard::MinimumResidency {
            remaining_nanos: minimum_residency_nanos - elapsed,
        })
    } else {
        Evictability::Evictable
    }
}

/// The namespace's Active spaces, coldest first.
#[must_use]
pub fn eviction_order(
    candidates: &[Candidate],
    now_unix_nanos: u64,
    minimum_residency_nanos: u64,
) -> Vec<Candidate> {
    let mut result: Vec<_> = candidates
        .iter()
        .copied()
        .filter(|candidate| {
            matches!(
                evictability(candidate, now_unix_nanos, minimum_residency_nanos),
                Evictability::Evictable
            )
        })
        .collect();
    result.sort_by_key(|candidate| {
        (
            candidate.last_recalled_at_unix_nanos,
            candidate.activated_at_unix_nanos,
        )
    });
    result
}

/// Why residency is refused rather than waited for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloorReason {
    /// The space costs more than the namespace's whole allowance.
    LargerThanBudget { bytes: u64, bytes_limit: u64 },
    /// Every evictable space together does not free enough.
    NoEvictableSpace { bytes_short: u64, spaces_short: u32 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Plan {
    Fits,
    EvictFirst(Vec<Candidate>),
    Refused(FloorReason),
}

/// Whether a budget has room without evicting anything.
#[must_use]
pub fn admits(budget: &ResidentBudget, bytes: u64) -> bool {
    budget.admits(bytes)
}

/// What making a space of `bytes` resident requires of the namespace budget.
#[must_use]
pub fn plan(
    budget: &ResidentBudget,
    bytes: u64,
    candidates: &[Candidate],
    now_unix_nanos: u64,
) -> Plan {
    if !budget.could_ever_admit(bytes) {
        return Plan::Refused(FloorReason::LargerThanBudget {
            bytes,
            bytes_limit: budget.bytes_limit,
        });
    }
    if budget.admits(bytes) {
        return Plan::Fits;
    }
    let bytes_short = bytes.saturating_sub(budget.bytes_headroom());
    let spaces_short: u32 = if budget.space_headroom() == 0 { 1 } else { 0 };
    let mut freed_bytes: u64 = 0;
    let mut freed_spaces: u32 = 0;
    let mut selected = Vec::new();
    for candidate in eviction_order(candidates, now_unix_nanos, budget.minimum_residency_nanos) {
        freed_bytes = freed_bytes.saturating_add(candidate.charged_bytes);
        freed_spaces = freed_spaces.saturating_add(1);
        selected.push(candidate);
        if freed_bytes >= bytes_short && freed_spaces >= spaces_short {
            return Plan::EvictFirst(selected);
        }
    }
    Plan::Refused(FloorReason::NoEvictableSpace {
        bytes_short: bytes_short.saturating_sub(freed_bytes),
        spaces_short: spaces_short.saturating_sub(freed_spaces),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn candidate(space: u8, bytes: u64, last_recall: u64, activated: u64) -> Candidate {
        Candidate {
            space_id: [space; 16],
            charged_bytes: bytes,
            last_recalled_at_unix_nanos: last_recall,
            activated_at_unix_nanos: activated,
            excluded: None,
        }
    }

    /// An eviction that dropped a sealed payload's only copy is data loss, not eviction.
    #[test]
    fn eviction_refuses_to_drop_anything_authoritative() {
        for artifact in [
            SpaceArtifact::SpaceHnswGraph,
            SpaceArtifact::DecryptedResidentView,
            SpaceArtifact::RowPayloads,
            SpaceArtifact::VectorArenaSlots,
            SpaceArtifact::ArchiveSegment,
            SpaceArtifact::SpaceLexicalIndex,
            SpaceArtifact::NamespaceAidCache,
        ] {
            assert_eq!(
                eviction_may_drop(artifact),
                EVICTION_DROPS.contains(&artifact)
            );
        }
        assert!(!eviction_may_drop(SpaceArtifact::RowPayloads));
        assert!(!eviction_may_drop(SpaceArtifact::VectorArenaSlots));
        assert!(!eviction_may_drop(SpaceArtifact::ArchiveSegment));
    }
    #[test]
    fn eviction_reclaims_nothing_a_namespace_owns() {
        assert_eq!(
            disposition(SpaceArtifact::NamespaceAidCache),
            Disposition::NotSpaceScoped
        );
        assert!(!EVICTION_DROPS.contains(&SpaceArtifact::NamespaceAidCache));
    }

    /// A space's lexical indexes are rebuilt only at boot or by an operator,
    /// so an eviction that dropped them would leave the space's text
    /// unsearchable until then.
    #[test]
    fn eviction_keeps_a_space_lexical_index() {
        assert_eq!(
            disposition(SpaceArtifact::SpaceLexicalIndex),
            Disposition::RetainedDerived
        );
        assert!(!eviction_may_drop(SpaceArtifact::SpaceLexicalIndex));
    }
    #[test]
    fn the_coldest_space_is_evicted_first() {
        let got = eviction_order(
            &[
                candidate(1, 1, 300, 1),
                candidate(2, 1, 100, 1),
                candidate(3, 1, 200, 1),
            ],
            10,
            0,
        );
        assert_eq!(
            got.iter().map(|c| c.space_id[0]).collect::<Vec<_>>(),
            vec![2, 3, 1]
        );
    }
    #[test]
    fn a_space_that_has_not_been_resident_long_enough_is_not_evicted() {
        let c = candidate(1, 1, 1, 90);
        assert_eq!(
            evictability(&c, 100, 100),
            Evictability::Guarded(Guard::MinimumResidency {
                remaining_nanos: 90
            })
        );
        assert!(eviction_order(&[c], 100, 100).is_empty());
    }
    #[test]
    fn a_legal_hold_outranks_the_residency_guard() {
        let mut c = candidate(1, 1, 1, 90);
        c.excluded = Some(Exclusion::LegalHold);
        assert_eq!(
            evictability(&c, 100, 100),
            Evictability::Excluded(Exclusion::LegalHold)
        );
    }
    #[test]
    fn a_space_larger_than_the_whole_budget_is_refused_not_queued() {
        let b = ResidentBudget::provisioned(1000, 1, 0);
        assert_eq!(
            plan(&b, 2000, &[], 0),
            Plan::Refused(FloorReason::LargerThanBudget {
                bytes: 2000,
                bytes_limit: 1000
            })
        );
    }
    #[test]
    fn at_the_budget_floor_activation_is_refused_rather_than_satisfied() {
        let b = ResidentBudget {
            bytes_limit: 1000,
            space_limit: 4,
            charged_bytes: 900,
            charged_spaces: 1,
            minimum_residency_nanos: 100,
        };
        let c = candidate(1, 100, 1, 90);
        assert!(matches!(
            plan(&b, 500, &[c], 100),
            Plan::Refused(FloorReason::NoEvictableSpace { .. })
        ));
    }
    /// A namespace of tiny spaces exhausts the count ceiling long before the byte one.
    #[test]
    fn the_count_ceiling_binds_even_when_bytes_do_not() {
        let b = ResidentBudget {
            bytes_limit: 1_000_000,
            space_limit: 2,
            charged_bytes: 20,
            charged_spaces: 2,
            minimum_residency_nanos: 0,
        };
        assert!(
            matches!(plan(&b, 10, &[candidate(1, 10, 1, 1), candidate(2, 10, 2, 1)], 10), Plan::EvictFirst(v) if v.len() == 1 && v[0].space_id[0] == 1)
        );
    }
    #[test]
    fn a_plan_evicts_only_as_many_spaces_as_the_shortfall_needs() {
        let b = ResidentBudget {
            bytes_limit: 1000,
            space_limit: 5,
            charged_bytes: 400,
            charged_spaces: 4,
            minimum_residency_nanos: 0,
        };
        let cs = [
            candidate(1, 100, 1, 1),
            candidate(2, 100, 2, 1),
            candidate(3, 100, 3, 1),
            candidate(4, 100, 4, 1),
        ];
        assert!(
            matches!(plan(&b, 750, &cs, 10), Plan::EvictFirst(v) if v.len() == 2 && v[0].space_id[0] == 1 && v[1].space_id[0] == 2)
        );
    }
}
