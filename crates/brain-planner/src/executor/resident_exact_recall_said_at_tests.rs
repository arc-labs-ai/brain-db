use std::collections::HashSet;

use brain_core::MemoryId;
use brain_index::RankedItemId;
use redb::ReadableTable;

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
    pub fn claim(cited: u128, object: &str, day: Option<i64>) -> Statement {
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
                SessionId::NONE,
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

#[test]
fn time_votes_do_not_admit_rows_to_a_hard_time_predicate() {
    use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts};
    use brain_core::time::{TimePoint, TimePrecision};
    use brain_metadata::tables::memory::{MemoryVersion, MEMORIES_TABLE};
    use brain_metadata::{RecordStamp, RowScope, VersionWriter};

    use crate::executor::resident_space_vectors::fixture::{
        id, keys, space, Generation, Memory, AT, NAMESPACE,
    };
    use crate::executor::{RecallReadPolicy, ResidentRecallRead};
    use crate::query::{
        Expr, OccurrenceTimePredicate, RelationOccurrence, TimeAxis, TimeForm, TimeRange, Truth,
        Var,
    };

    let generation = Generation::new(1);
    let samples = [None, Some(-13), Some(-10), Some(-1), Some(0), Some(2)];
    generation.add(
        &samples
            .iter()
            .enumerate()
            .map(|(index, _)| Memory::new(index as u64 + 1, [0.0; brain_core::VECTOR_DIM]))
            .collect::<Vec<_>>(),
    );
    let scope = RowScope::new(NAMESPACE, space());
    let write = generation.db.write_txn().unwrap();
    {
        let mut heads = write.open_table(MEMORIES_TABLE).unwrap();
        let mut writer = VersionWriter::open(&write, scope).unwrap();
        for (index, time) in samples.into_iter().enumerate() {
            let memory = id(index as u64 + 1);
            let source = SourceContext::new(
                SourceContextParts {
                    created_at: time.map(|at| {
                        CreatedAt::new(TimePoint::Instant(at.into()), TimePrecision::Nanos, None)
                            .unwrap()
                    }),
                    creator: None,
                    submitter: None,
                    audience: Vec::new(),
                    source: None,
                    attachments: Vec::new(),
                    lang: None,
                    region: None,
                    segments: Vec::new(),
                },
                "revision",
            )
            .unwrap();
            let row = heads
                .get(memory.to_be_bytes())
                .unwrap()
                .unwrap()
                .value()
                .with_said_at(Some(&source));
            heads.insert(memory.to_be_bytes(), &row).unwrap();
            MemoryVersion::publish(&mut writer, RecordStamp::new(AT + 1, 4, 0), &row).unwrap();
        }
    }
    write.commit().unwrap();

    let txn = generation.db.read_txn().unwrap();
    let keys = keys();
    let deadline = time_read_deadline();
    let read = ResidentRecallRead::open(
        &txn,
        scope,
        RecallReadPolicy::new(&keys, &|_, _| true, &|_| true, &deadline, AT + 1),
    )
    .unwrap();
    let hard = Expr::OccurrenceTime(
        OccurrenceTimePredicate::new(
            RelationOccurrence(0),
            TimeRange::said_at(Some(-10), Some(0)).unwrap(),
            TimeForm::Point,
        )
        .unwrap(),
        Var(0),
    );
    let ranks = samples
        .iter()
        .enumerate()
        .map(|(index, _)| (id(index as u64 + 1).raw(), 0.01))
        .collect::<Vec<_>>();
    let mut ranks = fused(&ranks);
    raise_said_in_window(&mut ranks, 30, &HashSet::from([id(2), id(5), id(6)]));
    assert_eq!(ranks.len(), samples.len());
    assert!(ranks[0].fused_score > 0.01);
    for (index, time) in samples.into_iter().enumerate() {
        let mut budget = read.cursor_budget(8, 128);
        let (version, _) = read
            .scoped()
            .required_source(id(index as u64 + 1), &mut budget)
            .unwrap()
            .unwrap();
        let value = read
            .required_source_time(version, TimeAxis::SaidAt, &mut budget)
            .unwrap()
            .unwrap();
        let expected = match time {
            None => Truth::Unknown,
            Some(time) => Truth::from((-10..0).contains(&time)),
        };
        assert_eq!(hard.evaluate(|_| Some(&value)).unwrap(), expected);
    }
}

#[test]
fn unknown_event_time_keeps_its_declared_occurrence_policy() {
    use brain_core::nodes::statement::EvidenceSpan;
    use brain_core::nodes::{
        EventContribution, EventId, EventIdentity, EventInterval, EventRecord, EventSourceKey,
        EventTime, EventTimeBasis, EventTimePrecision, EventTimes, UnresolvedEventTimeReason,
    };
    use brain_core::{SessionId, SourceGroup};
    use brain_metadata::tables::memory::{MemoryVersion, MEMORIES_TABLE};
    use brain_metadata::tables::statement::{metadata_from_statement, StatementVersion};
    use brain_metadata::{
        event_postings, publish_event, withdraw_event_source, EventLookup, EventPostingStart,
        EventProjection, RecordStamp, RowScope, VersionWriter,
    };

    use crate::executor::resident_space_vectors::fixture::{
        id, keys, space, Generation, Memory, AT, NAMESPACE,
    };
    use crate::executor::{
        RecallReadPolicy, RequiredResidentReadError, ResidentReadFamily, ResidentRecallRead,
    };
    use crate::query::{
        BindingError, Expr, OccurrenceTimePredicate, RelationOccurrence, TimeAxis, TimeForm,
        TimeRange, Truth, UnknownTime, Var,
    };

    let generation = Generation::new(1);
    generation.add(
        &(1..=4)
            .map(|slot| Memory::new(slot, [0.0; brain_core::VECTOR_DIM]))
            .collect::<Vec<_>>(),
    );
    let scope = RowScope::new(NAMESPACE, space());
    let keys = keys();
    let dated = occurred::claim(id(1).raw(), "revision", Some(7));
    let undated = occurred::claim(id(2).raw(), "revision", None);
    let write = generation.db.statement_write_txn().unwrap();
    {
        let stamp = RecordStamp::new(AT + 1, 4, 0);
        let mut writer = VersionWriter::open(&write, scope).unwrap();
        for (slot, claim, time) in [
            (
                1,
                &dated,
                EventTime::Resolved {
                    interval: EventInterval::new(7, 8).unwrap(),
                    precision: EventTimePrecision::Instant,
                    basis: EventTimeBasis::DeclaredTimestamp { source: id(3) },
                },
            ),
            (
                2,
                &undated,
                EventTime::Unresolved {
                    reason: UnresolvedEventTimeReason::Absent,
                },
            ),
        ] {
            let memory = id(slot);
            brain_metadata::test_support::write_memory_text(&write, memory, "revision");
            let row = write
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(memory.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            MemoryVersion::publish(&mut writer, stamp, &row).unwrap();
            brain_metadata::statement::write_statement_rows(&write, scope, SessionId::NONE, claim)
                .unwrap();
            StatementVersion::publish(
                &write,
                &mut writer,
                stamp,
                metadata_from_statement(claim, scope),
                &keys,
            )
            .unwrap();
            let span = EvidenceSpan::new(memory, "revision", 0, 8).unwrap();
            let event = EventRecord::new(
                EventIdentity::Canonical(EventId::from_bytes([slot as u8; 16])),
                None,
                claim.predicate,
                EventTimes::new(time, None, AT + 1),
                Vec::new(),
                vec![EventContribution::new(
                    EventSourceKey::new(span, 1, 1),
                    SourceGroup::from_group_id(1),
                    claim.id,
                )],
            )
            .unwrap();
            publish_event(&write, scope, &event).unwrap();
        }
    }
    write.commit().unwrap();

    let deadline = time_read_deadline();
    let txn = generation.db.read_txn().unwrap();
    let get = |txn: &redb::ReadTransaction, id| {
        event_postings(
            txn,
            &EventLookup::Fact(id),
            EventProjection::Event,
            None,
            EventPostingStart::First,
            8,
        )
        .unwrap()
        .postings
        .pop()
        .unwrap()
    };
    let dated_posting = get(&txn, dated.id);
    let undated_posting = get(&txn, undated.id);
    let permit = std::cell::Cell::new(true);
    let admits = |row: &brain_metadata::tables::memory::MemoryMetadata| {
        row.memory_id() != id(3) || permit.get()
    };
    let policy = || RecallReadPolicy::new(&keys, &|_, _| true, &admits, &deadline, AT + 1);
    let read = ResidentRecallRead::open(&txn, scope, policy()).unwrap();
    let predicate = OccurrenceTimePredicate::new(
        RelationOccurrence(0),
        TimeRange::new(TimeAxis::Event, Some(7), Some(8)).unwrap(),
        TimeForm::Interval,
    )
    .unwrap();
    let strict = Expr::OccurrenceTime(predicate, Var(0));
    let include = Expr::OccurrenceTime(predicate.with_unknown(UnknownTime::Include), Var(0));
    let mut budget = read.cursor_budget(64, 256);
    let value = read
        .required_event_time(&dated_posting, TimeForm::Interval, &mut budget)
        .unwrap()
        .unwrap();
    assert_eq!(strict.evaluate(|_| Some(&value)).unwrap(), Truth::True);
    let value = read
        .required_event_time(&undated_posting, TimeForm::Interval, &mut budget)
        .unwrap()
        .unwrap();
    assert_eq!(strict.evaluate(|_| Some(&value)).unwrap(), Truth::Unknown);
    assert_eq!(include.evaluate(|_| Some(&value)).unwrap(), Truth::True);
    permit.set(false);
    let value = read
        .required_event_time(&dated_posting, TimeForm::Interval, &mut budget)
        .unwrap()
        .unwrap();
    assert_eq!(
        include.evaluate(|_| Some(&value)),
        Err(BindingError::MissingTimeDerivation(TimeAxis::Event))
    );

    let historical =
        ResidentRecallRead::open(&txn, scope, policy().with_record_as_of(Some(AT))).unwrap();
    assert!(matches!(
        historical.required_event_time(&dated_posting, TimeForm::Interval, &mut budget),
        Err(RequiredResidentReadError::HistoryUnavailable(
            ResidentReadFamily::Events
        ))
    ));

    permit.set(true);
    let write = generation.db.write_txn().unwrap();
    withdraw_event_source(&write, id(3), false).unwrap();
    write.commit().unwrap();
    let txn = generation.db.read_txn().unwrap();
    let read = ResidentRecallRead::open(&txn, scope, policy()).unwrap();
    let withdrawn = get(&txn, dated.id);
    let value = read
        .required_event_time(&withdrawn, TimeForm::Interval, &mut budget)
        .unwrap()
        .unwrap();
    assert_eq!(
        include.evaluate(|_| Some(&value)),
        Err(BindingError::MissingTimeDerivation(TimeAxis::Event))
    );
}

fn time_read_deadline() -> crate::executor::QueryDeadline {
    crate::executor::QueryDeadline::new(
        std::time::Instant::now() + std::time::Duration::from_secs(10),
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
    )
}
