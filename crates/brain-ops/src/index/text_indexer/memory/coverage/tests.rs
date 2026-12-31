//! Memory-text coverage admission: a batch is applied only when it starts
//! inside the coverage it extends, and a flush owes a commit exactly when its
//! batches moved the coverage, empty batches included.

use brain_core::{NamespaceId, SpaceId};
use brain_index::tantivy_shard::LexicalCoverage;
use brain_index::{LexicalGenerationIdentity, SpaceAddress};

use super::{Admission, CoverageBase, MemoryTextCoverage};
use crate::index::text_indexer::memory::MemoryLexicalBatch;

const SPACE: [u8; 16] = [7; 16];

fn batch(previous: u64, through: u64) -> MemoryLexicalBatch {
    let identity = LexicalGenerationIdentity::new([1; 16], SPACE, [2; 16]).unwrap();
    let space = SpaceAddress::new(NamespaceId::from(3), SpaceId::from(SPACE));
    MemoryLexicalBatch::new(space, identity, previous, through, Vec::new()).unwrap()
}

/// What admitting `(previous, through]` against `coverage` must decide.
enum Expected {
    Covered,
    Extends(u64),
    Gap,
}

/// An index that never committed decides like one whose coverage is unavailable.
fn expected(committed: Option<LexicalCoverage>, previous: u64, through: u64) -> Expected {
    match committed.unwrap_or(LexicalCoverage::Unavailable) {
        LexicalCoverage::Complete(lsn) if through <= lsn => Expected::Covered,
        LexicalCoverage::Complete(lsn) if previous <= lsn => Expected::Extends(lsn),
        LexicalCoverage::Unavailable if previous == 0 => Expected::Extends(0),
        _ => Expected::Gap,
    }
}

/// A gap on a never-committed index establishes the replay base; any other gap is a fault.
fn expected_base(committed: Option<LexicalCoverage>) -> CoverageBase {
    committed.map_or(CoverageBase::Uncommitted, CoverageBase::Committed)
}

fn coverages() -> impl Iterator<Item = Option<LexicalCoverage>> {
    [None, Some(LexicalCoverage::Unavailable)]
        .into_iter()
        .chain((0..6).map(|lsn| Some(LexicalCoverage::Complete(lsn))))
}

#[test]
fn every_interval_is_covered_extended_or_a_gap_against_the_committed_coverage() {
    for committed in coverages() {
        for previous in 0..7 {
            for through in previous + 1..9 {
                let mut coverage = MemoryTextCoverage::new(committed);
                let admission = coverage.admit(&batch(previous, through));
                match (expected(committed, previous, through), admission) {
                    (Expected::Covered, Admission::Covered) => {
                        assert_eq!(
                            coverage.owed(),
                            None,
                            "{committed:?} ({previous}, {through}] must owe no commit"
                        );
                    }
                    (
                        Expected::Gap,
                        Admission::Gap {
                            previous: expected_previous,
                            base,
                        },
                    ) => {
                        assert_eq!(
                            expected_previous, previous,
                            "{committed:?} ({previous}, {through}] gap names its previous LSN"
                        );
                        assert_eq!(
                            base,
                            expected_base(committed),
                            "{committed:?} ({previous}, {through}] gap reports its base"
                        );
                        assert_eq!(
                            coverage.owed(),
                            None,
                            "{committed:?} ({previous}, {through}] must owe no commit"
                        );
                    }
                    (Expected::Extends(lsn), Admission::Extends { already_applied }) => {
                        assert_eq!(
                            already_applied, lsn,
                            "{committed:?} ({previous}, {through}]"
                        );
                        assert_eq!(
                            coverage.owed(),
                            Some(LexicalCoverage::Complete(through)),
                            "{committed:?} ({previous}, {through}] must owe its new coverage"
                        );
                    }
                    _ => panic!("{committed:?} ({previous}, {through}] admitted wrongly"),
                }
            }
        }
    }
}

#[test]
fn a_gap_names_the_lsn_the_batch_expected_to_follow() {
    let mut coverage = MemoryTextCoverage::new(Some(LexicalCoverage::Complete(3)));
    assert!(matches!(
        coverage.admit(&batch(5, 9)),
        Admission::Gap { previous: 5, .. }
    ));
}

#[test]
fn batches_in_one_flush_chain_on_the_coverage_the_flush_already_owes() {
    let mut coverage = MemoryTextCoverage::new(Some(LexicalCoverage::Complete(2)));
    assert!(matches!(
        coverage.admit(&batch(2, 4)),
        Admission::Extends { already_applied: 2 }
    ));
    assert!(matches!(coverage.admit(&batch(3, 4)), Admission::Covered));
    assert!(matches!(
        coverage.admit(&batch(4, 6)),
        Admission::Extends { already_applied: 4 }
    ));
    assert!(matches!(
        coverage.admit(&batch(7, 8)),
        Admission::Gap { previous: 7, .. }
    ));
    assert_eq!(coverage.owed(), Some(LexicalCoverage::Complete(6)));
}

#[test]
fn a_flush_whose_only_batch_is_empty_still_owes_the_advanced_coverage() {
    let mut coverage = MemoryTextCoverage::new(Some(LexicalCoverage::Complete(1)));
    assert!(matches!(
        coverage.admit(&batch(1, 3)),
        Admission::Extends { already_applied: 1 }
    ));
    assert_eq!(coverage.owed(), Some(LexicalCoverage::Complete(3)));
}

#[test]
fn an_unstamped_change_or_a_failed_document_owes_unavailable_and_breaks_the_chain() {
    for fault in [MemoryTextCoverage::unstamped, MemoryTextCoverage::failed] {
        let mut coverage = MemoryTextCoverage::new(Some(LexicalCoverage::Complete(4)));
        assert!(matches!(
            coverage.admit(&batch(4, 5)),
            Admission::Extends { already_applied: 4 }
        ));
        fault(&mut coverage);
        assert_eq!(coverage.owed(), Some(LexicalCoverage::Unavailable));
        assert!(matches!(
            coverage.admit(&batch(5, 6)),
            Admission::Gap { previous: 5, .. }
        ));
        assert_eq!(coverage.owed(), Some(LexicalCoverage::Unavailable));
        assert!(matches!(
            coverage.admit(&batch(0, 7)),
            Admission::Extends { already_applied: 0 }
        ));
    }
}

#[test]
fn uncommitted_index_gap_after_an_extension_is_a_fault() {
    let mut coverage = MemoryTextCoverage::new(None);
    assert!(matches!(
        coverage.admit(&batch(0, 3)),
        Admission::Extends { already_applied: 0 }
    ));
    assert!(matches!(
        coverage.admit(&batch(5, 6)),
        Admission::Gap {
            previous: 5,
            base: CoverageBase::Committed(LexicalCoverage::Complete(3)),
        }
    ));
}

#[test]
fn uncommitted_index_gap_after_an_unstamped_op_is_a_fault() {
    let mut coverage = MemoryTextCoverage::new(None);
    coverage.unstamped();
    assert!(matches!(
        coverage.admit(&batch(5, 6)),
        Admission::Gap {
            previous: 5,
            base: CoverageBase::Committed(LexicalCoverage::Unavailable),
        }
    ));
}
