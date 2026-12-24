use std::num::{NonZeroU64, NonZeroUsize};
use std::time::Duration;

use brain_core::{MemoryId, RequestId, SessionId, TrustTier};
use brain_metadata::space_stats::{record_transition, StatsBudget, StatsImage};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{MetadataDb, SpacePlacement, SpacePlacements};
use brain_storage::wal::payload::{ForgetMode, ForgetPayload, ForgetReason};
use brain_storage::NamespacePaths;
use tempfile::TempDir;

use super::super::planning_count_reads_on_this_thread;
use super::*;
use crate::executor::resident_space_vectors::fixture::{axis, id, Generation, Memory, NAMESPACE};
use crate::executor::ResidentSpaceRecords;
use crate::query::{
    AdmittedRows, AnnState, VectorAccess, VectorAccessStats, VectorCosts, VectorRegime,
};

pub fn resident_with_facets(
    memories: &[(Memory, MemoryKind)],
    text: &str,
) -> (ResidentSpaceRecords, TempDir, SpacePlacement) {
    let rows: Vec<_> = memories.iter().map(|(memory, _)| *memory).collect();
    let (records, dir) = Generation::resident(&rows, text);
    let identity = records.identity();
    let namespace = NamespacePaths::at(dir.path(), identity.namespace());
    let control = MetadataDb::open(namespace.metadata_db()).unwrap();
    let placement = SpacePlacements::new(control.db(), identity.namespace(), NonZeroU64::MIN)
        .unwrap()
        .lookup(identity.space())
        .unwrap()
        .unwrap();
    let writer = records.try_write(identity).unwrap();
    writer
        .resident()
        .commit_usage(placement, std::convert::identity, |txn| {
            {
                let mut table = txn.open_table(MEMORIES_TABLE).unwrap();
                for (memory, kind) in memories {
                    let key = id(memory.slot);
                    let row = MemoryMetadata::new_active(
                        key,
                        NAMESPACE,
                        identity.space(),
                        SessionId(memory.session),
                        memory.slot,
                        key.version(),
                        None,
                        TrustTier::Observed,
                        *kind,
                        memory.model,
                        0.5,
                        u32::try_from(text.len()).unwrap(),
                        memory.at,
                    );
                    table.insert(key.to_be_bytes(), &row).unwrap();
                    record_transition(
                        &txn,
                        &StatsBudget::PER_SPACE,
                        None,
                        Some(StatsImage::of(&row)),
                    )
                    .unwrap();
                }
            }
            txn.commit().unwrap();
            Ok(())
        })
        .unwrap();
    drop(writer);
    (records, dir, placement)
}

pub fn soft_forget(
    records: &ResidentSpaceRecords,
    placement: SpacePlacement,
    memory_id: MemoryId,
    at: u64,
) {
    let identity = records.identity();
    let writer = records.try_write(identity).unwrap();
    writer
        .resident()
        .commit_with_records(placement, std::convert::identity, |db, txn| {
            db.forget_memory_in_txn(
                &txn,
                2,
                at,
                &ForgetPayload {
                    memory_id,
                    request_id: RequestId::from([1; 16]),
                    space_id: identity.space(),
                    namespace_id: NAMESPACE,
                    mode: ForgetMode::Soft,
                    reason: ForgetReason::ClientRequest,
                },
            )
            .unwrap();
            txn.commit().unwrap();
            Ok(())
        })
        .unwrap();
}

#[test]
fn a_counted_predicate_reports_its_matches_without_reading_rows() {
    use MemoryKind::{Consolidated, Episodic, Semantic};

    let vector = axis(1);
    let memories = [
        (Memory::new(1, vector), Episodic),
        (Memory::new(2, vector), Episodic),
        (Memory::new(3, vector), Semantic),
        (Memory::new(4, vector), Semantic),
        (Memory::new(5, vector), Consolidated),
    ];
    let (records, _dir, placement) = resident_with_facets(&memories, "cue");
    let read = records.try_read(records.identity()).unwrap();
    let episodic = MatchFacet::Kinds([Episodic].into_iter().collect());
    assert_eq!(
        read.planning_counts().predicate_matches(episodic),
        PredicateMatches::at_most(2)
    );
    drop(read);

    soft_forget(&records, placement, id(1), memories[0].0.at + 1);

    let read = records.try_read(records.identity()).unwrap();
    let store_reads = planning_count_reads_on_this_thread();
    let counts = read.planning_counts();
    for (facet, expected) in [
        (episodic, 1),
        (
            MatchFacet::Kinds([Episodic, Semantic, Episodic].into_iter().collect()),
            3,
        ),
        (MatchFacet::Kinds([Consolidated].into_iter().collect()), 1),
        (MatchFacet::Forgotten, 1),
    ] {
        assert_eq!(
            counts.predicate_matches(facet),
            PredicateMatches::at_most(expected)
        );
    }
    assert_eq!(planning_count_reads_on_this_thread(), store_reads);
}

#[test]
fn a_predicate_without_an_in_memory_count_builds_no_match_set_and_scans() {
    // Equal row costs make one counted candidate cheaper than scanning both rows.
    let counted = PlanningCounts::new(
        2,
        0,
        0,
        LexicalState::Absent,
        0,
        0,
        PostingsTotals::default(),
    )
    .with_facet_counts([Some(1), None, Some(0)], Some(1));
    let known = MatchFacet::Kinds([MemoryKind::Episodic].into_iter().collect());
    let partly_unknown = MatchFacet::Kinds(
        [MemoryKind::Episodic, MemoryKind::Semantic]
            .into_iter()
            .collect(),
    );
    let unit = Duration::from_micros(1);
    let stats = VectorAccessStats::new(
        AnnState::Absent,
        VectorCosts::new(Some(unit), None, None),
        Duration::from_secs(1),
        NonZeroUsize::MIN,
    );
    let regime = |matches: PredicateMatches| {
        let stats = if matches.upper().is_some() {
            stats.with_admitted(AdmittedRows::Filtered {
                matches,
                tombstones: false,
            })
        } else {
            stats.for_filtered_read()
        };
        VectorAccess::plan(2, &stats, NonZeroUsize::MIN).regime()
    };
    let store_reads = planning_count_reads_on_this_thread();
    assert_eq!(
        regime(counted.predicate_matches(known)),
        VectorRegime::OverMatches { matches: 1 }
    );
    for (counts, facet) in [
        (counted, partly_unknown),
        (counted.into_stale(), known),
        (counted.into_stale(), MatchFacet::Forgotten),
    ] {
        let matches = counts.predicate_matches(facet);
        assert_eq!(matches, PredicateMatches::unknown());
        assert_eq!(regime(matches), VectorRegime::ScanFiltered);
    }
    assert_eq!(planning_count_reads_on_this_thread(), store_reads);
}
