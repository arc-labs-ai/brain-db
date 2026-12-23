use std::collections::HashSet;

use brain_core::MemoryId;
use brain_index::RankedItemId;

use super::{occurred_in_window, raise_said_in_window};
use crate::executor::QueryExecutionError;
use crate::plan::recall::SaidAtWindow;
use crate::retrieval::fusion::FusedItem;

fn memory(n: u128) -> MemoryId {
    MemoryId::from_be_bytes(n.to_be_bytes())
}

fn fused(scores: &[(u128, f64)]) -> Vec<FusedItem> {
    scores
        .iter()
        .map(|&(id, score)| FusedItem {
            id: RankedItemId::Memory(memory(id)),
            fused_score: score,
            contributing: Vec::new(),
            rerank_score: None,
        })
        .collect()
}

fn order(ranks: &[FusedItem]) -> Vec<RankedItemId> {
    ranks.iter().map(|item| item.id).collect()
}

#[test]
fn memories_said_in_the_window_rank_above_close_ones_said_outside_it() {
    let mut ranks = fused(&[(1, 0.040), (2, 0.039), (3, 0.038), (4, 0.020)]);
    let inside: HashSet<MemoryId> = [memory(3), memory(4)].into();
    raise_said_in_window(&mut ranks, 30, &inside);
    assert_eq!(
        order(&ranks),
        order(&fused(&[(3, 0.0), (4, 0.0), (1, 0.0), (2, 0.0)]))
    );
}

#[test]
fn the_window_raises_and_never_removes_a_memory() {
    let mut ranks = fused(&[(1, 0.9), (2, 0.5)]);
    let inside: HashSet<MemoryId> = [memory(2)].into();
    raise_said_in_window(&mut ranks, 30, &inside);
    assert_eq!(ranks.len(), 2);
    assert!(ranks.iter().all(|item| item.fused_score > 0.4));
    assert_eq!(order(&ranks)[0], RankedItemId::Memory(memory(1)));
}

#[test]
fn no_memory_in_the_window_leaves_the_ranking_unchanged() {
    let before = fused(&[(1, 0.04), (2, 0.03), (3, 0.03), (4, 0.01)]);
    let mut ranks = before.clone();
    raise_said_in_window(&mut ranks, 30, &HashSet::new());
    assert_eq!(order(&ranks), order(&before));
    for (after, before) in ranks.iter().zip(&before) {
        assert_eq!(after.fused_score.to_bits(), before.fused_score.to_bits());
    }
}

mod occurred {
    use super::*;
    use brain_core::time::CivilDateTime;
    use brain_core::{
        EntityId, EvidenceEntry, EvidenceRef, ExtractorId, OccurredTime, Polarity, PredicateId,
        SessionId, SourceGroup, Statement, StatementId, StatementKind, StatementObject,
        StatementValue, SubjectRef, TrustTier, WriterChannel,
    };
    use brain_metadata::{MetadataDb, RowScope};
    use brain_protocol::ops::memory::RecallTimeWindowWire;

    const PATIENT: EntityId = EntityId::from_bytes([2; 16]);

    fn scope() -> RowScope {
        RowScope::from_bytes(7, [0xA1; 16])
    }

    fn utc(year: i32, month: u8, day: u8) -> i64 {
        i64::try_from(
            CivilDateTime::new(year, month, day, 0, 0, 0, 0)
                .unwrap()
                .utc_nanos(),
        )
        .unwrap()
    }

    /// A claim cited by memory `cited`, its occurred day starting at `day`.
    fn claim(cited: u128, object: &str, day: Option<i64>) -> Statement {
        let evidence = EvidenceRef::inline(
            [EvidenceEntry {
                memory_id: memory(cited),
                source_group: SourceGroup::from_group_id(1),
                confidence_milli: 900,
                timestamp_unix_nanos: 1,
                extractor_id: ExtractorId::from(0),
            }]
            .into_iter()
            .collect(),
        );
        let mut statement = Statement::new_root(
            StatementId::new(),
            StatementKind::Event,
            SubjectRef::Entity(PATIENT),
            PredicateId::from(11),
            StatementObject::Value(StatementValue::Text(object.to_owned())),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.9,
            evidence,
            ExtractorId::from(0),
            1,
            1,
        );
        statement.occurred =
            day.and_then(|day| OccurredTime::new(day, Some(day + 86_400_000_000_000), false));
        statement
    }

    fn store(statements: &[Statement]) -> (tempfile::TempDir, MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("occurred.redb")).unwrap();
        let wtxn = db.statement_write_txn().unwrap();
        for statement in statements {
            brain_metadata::statement::write_statement_rows(
                &wtxn,
                scope(),
                SessionId::DEFAULT,
                statement,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
        (dir, db)
    }

    fn window(from: i64, until: i64) -> SaidAtWindow {
        SaidAtWindow::of_request(
            "",
            Some(&RecallTimeWindowWire {
                from_unix_nanos: Some(from),
                until_unix_nanos: Some(until),
                reference_unix_nanos: None,
            }),
        )
        .unwrap()
    }

    fn inside(db: &MetadataDb, window: &SaidAtWindow, ranks: &[FusedItem]) -> HashSet<MemoryId> {
        let read = db.read_txn().unwrap();
        occurred_in_window::<QueryExecutionError>(window, (&read, scope()), ranks).unwrap()
    }

    /// "When did the patient start warfarin?" over March 2024: the memory
    /// whose statement occurred that month outranks a closer undated one.
    #[test]
    fn a_memory_whose_statement_occurred_in_the_window_ranks_above_a_close_one() {
        let (_dir, db) = store(&[
            claim(1, "aspirin", None),
            claim(2, "warfarin", Some(utc(2024, 3, 2))),
        ]);
        let mut ranks = fused(&[(1, 0.040), (2, 0.039)]);
        let march = window(utc(2024, 3, 1), utc(2024, 4, 1));
        let occurred = inside(&db, &march, &ranks);
        assert_eq!(occurred, HashSet::from([memory(2)]));
        raise_said_in_window(&mut ranks, 30, &occurred);
        assert_eq!(order(&ranks), order(&fused(&[(2, 0.0), (1, 0.0)])));
    }

    /// "What was deployed on 2025-07-14?": a window over another day raises no
    /// memory, and a window naming more statements than fused memories is
    /// answered from each fused memory's own statements.
    #[test]
    fn a_deploy_outside_the_window_raises_nothing_and_a_crowded_window_still_finds_it() {
        let deployed = utc(2025, 7, 14);
        let (_dir, db) = store(&[
            claim(1, "v2", Some(deployed)),
            claim(5, "v1", Some(deployed)),
            claim(6, "v3", Some(deployed)),
        ]);
        let ranks = fused(&[(1, 0.04), (2, 0.03)]);
        assert!(inside(&db, &window(utc(2025, 7, 15), utc(2025, 7, 16)), &ranks).is_empty());
        let one = fused(&[(1, 0.04)]);
        assert_eq!(
            inside(&db, &window(deployed, deployed + 86_400_000_000_000), &one),
            HashSet::from([memory(1)])
        );
    }
}
