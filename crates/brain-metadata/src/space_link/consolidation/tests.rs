use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts};
use brain_core::time::{TimePoint, TimePrecision};
use brain_core::{MemoryKind, SessionId, SpaceId, TrustTier};
use brain_storage::wal::payload::EncodePayload;
use brain_storage::NamespaceUuid;

use super::*;
use crate::recovery::memory::seal_encode_source_context;
use crate::space_link::{consolidation_queue, CONSOLIDATION_QUEUE};
use crate::tables::entity_mention::MintingFixtureKeys;
use crate::tables::memory::{flags, MemorySubject};

const NAMESPACE: NamespaceId = NamespaceId(7);
const ALICE: SubjectId = SubjectId::from_bytes([0x22; 16]);
const BOB: SubjectId = SubjectId::from_bytes([0x23; 16]);
const AT: u64 = 1_700_000_000_000_000_000;
/// The consolidation step's time, which its memory is ingested at.
const CONSOLIDATED_AT: u64 = AT + 50;
/// The text a dated contributor's source context is sealed against.
const CONTRIBUTOR_TEXT: &str = "original";

fn identity() -> SpaceIdentity {
    SpaceIdentity::new(
        NamespaceUuid::from_bytes([1; 16]),
        SpaceId::from([8; 16]),
        uuid::Uuid::from_bytes([0x17; 16]),
    )
    .unwrap()
}

fn mem(slot: u64) -> MemoryId {
    MemoryId::pack(NAMESPACE.raw(), slot, 1)
}

fn request(tag: u8) -> RequestId {
    RequestId::from([tag; 16])
}

fn row(slot: u64, kind: MemoryKind, subject: SubjectId, tier: TrustTier) -> MemoryMetadata {
    MemoryMetadata::new_active(
        mem(slot),
        NAMESPACE,
        identity().space(),
        SessionId(4),
        slot,
        1,
        Some(MemorySubject::new(subject).unwrap()),
        tier,
        kind,
        [0; 16],
        0.5,
        0,
        AT + slot,
    )
}

fn open() -> (tempfile::TempDir, crate::MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::MetadataDb::open(dir.path().join("records.redb")).unwrap();
    (dir, db)
}

/// Episodic memories of Alice in `slots`, each queued for consolidation.
fn seed(db: &crate::MetadataDb, slots: &[u64]) {
    let txn = db.write_txn().unwrap();
    {
        let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
        let mut queue = txn.open_table(CONSOLIDATION_QUEUE).unwrap();
        for slot in slots {
            memories
                .insert(
                    &mem(*slot).to_be_bytes(),
                    row(*slot, MemoryKind::Episodic, ALICE, TrustTier::Observed),
                )
                .unwrap();
            super::super::consolidation_enqueue(&mut queue, mem(*slot), AT).unwrap();
        }
    }
    txn.commit().unwrap();
}

fn replace(db: &crate::MetadataDb, value: MemoryMetadata) {
    let key = value.memory_id_bytes;
    let txn = db.write_txn().unwrap();
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(&key, value)
        .unwrap();
    txn.commit().unwrap();
}

fn queued(db: &crate::MetadataDb) -> Vec<MemoryId> {
    consolidation_queue(&db.read_txn().unwrap(), usize::MAX)
        .unwrap()
        .into_iter()
        .map(|(memory, _)| memory)
        .collect()
}

fn memory_payload(slot: u64, tag: u8) -> SpaceEncodePayload {
    memory_payload_with(slot, tag, Vec::new())
}

fn memory_payload_with(
    slot: u64,
    tag: u8,
    edges: Vec<brain_storage::wal::payload::EdgePayload>,
) -> SpaceEncodePayload {
    let id = mem(slot);
    let body = EncodePayload {
        sealed_source_context: Vec::new(),
        memory_id: id,
        request_id: request(tag),
        space_id: identity().space(),
        namespace_id: NAMESPACE,
        session_id: SessionId(0),
        kind: MemoryKind::Consolidated,
        salience_initial: 0.5,
        embedding_model_fp: [0; 16],
        sealed_text: vec![0xAB; 24],
        text_len: 8,
        sealed_vector: Vec::new(),
        vector_dims: 0,
        edges,
        request_hash: [9; 32],
        response_payload: Vec::new(),
        deduplicate: false,
        content_hash: None,
        created_at_unix_nanos: CONSOLIDATED_AT,
        subject: Some(ALICE.to_bytes()),
        tier: TrustTier::Observed as u8,
    };
    SpaceEncodePayload::new(identity(), request(tag), body).unwrap()
}

fn dated_source_context() -> SourceContext {
    SourceContext::new(
        SourceContextParts {
            created_at: Some(
                CreatedAt::new(
                    TimePoint::Instant(i128::from(AT)),
                    TimePrecision::Nanos,
                    None,
                )
                .unwrap(),
            ),
            creator: None,
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        CONTRIBUTOR_TEXT,
    )
    .unwrap()
}

fn seal_dated_source(keys: &MintingFixtureKeys, slot: u64, source: &SourceContext) -> Vec<u8> {
    seal_encode_source_context(
        Some(keys),
        RowScope::new(NAMESPACE, identity().space()),
        mem(slot),
        Some(MemorySubject::new(ALICE).unwrap()),
        Some(source),
    )
    .unwrap()
}

fn consolidate(
    tag: u8,
    sources: &[u64],
    settled: &[u64],
    memory: Option<u64>,
) -> SpaceConsolidation {
    let mut sources: Vec<MemoryId> = sources.iter().map(|slot| mem(*slot)).collect();
    sources.sort_unstable();
    let memory = memory.map(|slot| memory_payload(slot, tag));
    SpaceConsolidation::consolidate(
        identity(),
        NAMESPACE,
        request(tag),
        CONSOLIDATED_AT,
        sources,
        settled.iter().map(|slot| mem(*slot)).collect(),
        memory,
    )
    .unwrap()
}

/// Writes the memory as its row, as the generation's ENCODE write does, and
/// counts the call.
fn write_row(
    calls: &std::cell::Cell<usize>,
) -> impl FnOnce(
    &WriteTransaction,
    &SpaceEncodePayload,
) -> Result<MemoryWrite, SpaceConsolidationError>
       + '_ {
    move |txn, memory| {
        calls.set(calls.get() + 1);
        let body = memory.body_for(identity(), NAMESPACE).unwrap();
        let value = row(
            body.memory_id.slot(),
            MemoryKind::Consolidated,
            ALICE,
            TrustTier::Observed,
        );
        txn.open_table(MEMORIES_TABLE)?
            .insert(&body.memory_id.to_be_bytes(), value)?;
        Ok(MemoryWrite::Written)
    }
}

fn commit(
    db: &crate::MetadataDb,
    step: &SpaceConsolidation,
    lsn: u64,
    calls: &std::cell::Cell<usize>,
) -> ConsolidationCommitted {
    commit_space_consolidation(db.write_txn().unwrap(), step, Lsn(lsn), write_row(calls)).unwrap()
}

#[test]
fn consolidation_body_round_trips_through_its_record() {
    let settle = SpaceConsolidation::settle(
        identity(),
        NAMESPACE,
        request(1),
        AT,
        vec![mem(5), mem(3), mem(5)],
    )
    .unwrap();
    assert_eq!(settle.settled(), [mem(3), mem(5)]);
    let full = consolidate(2, &[4, 2], &[2, 9, 7], Some(30));
    assert_eq!(full.sources(), [mem(2), mem(4)]);
    assert_eq!(full.settled(), [mem(7), mem(9)]);
    let bare = consolidate(3, &[1, 2], &[], None);
    for step in [settle, full, bare] {
        let record = step.to_record().unwrap();
        let decoded = SpaceConsolidationPayload::decode(&record.encode()).unwrap();
        assert_eq!(SpaceConsolidation::from_record(&decoded).unwrap(), step);
    }
}

#[test]
fn consolidation_refuses_invalid_steps_and_bodies() {
    use SpaceConsolidationInvalid as Invalid;
    assert!(matches!(
        SpaceConsolidation::settle(identity(), NAMESPACE, request(1), AT, Vec::new()),
        Err(Invalid::NothingSettled)
    ));
    let one = SpaceConsolidation::consolidate(
        identity(),
        NAMESPACE,
        request(1),
        AT,
        vec![mem(1), mem(1)],
        Vec::new(),
        None,
    );
    assert!(matches!(one, Err(Invalid::SourceCount { len: 1 })));
    let foreign = SpaceConsolidation::settle(
        identity(),
        NAMESPACE,
        request(1),
        AT,
        vec![MemoryId::pack(8, 1, 1)],
    );
    assert!(matches!(foreign, Err(Invalid::ForeignMemory)));
    // A memory carrying inline edges, of another request, or that is one of
    // its own sources.
    let sources = vec![mem(1), mem(2)];
    let inline = brain_storage::wal::payload::EdgePayload {
        source: NodeRef::Memory(mem(30)),
        target: NodeRef::Memory(mem(1)),
        kind: EdgeKindRef::Builtin(EdgeKind::DerivedFrom),
        weight: 1.0,
        origin: brain_core::EdgeOrigin::AutoDerived,
    };
    for memory in [
        memory_payload_with(30, 4, vec![inline]),
        memory_payload(30, 5),
        memory_payload(1, 4),
    ] {
        let step = SpaceConsolidation::consolidate(
            identity(),
            NAMESPACE,
            request(4),
            AT,
            sources.clone(),
            Vec::new(),
            Some(memory),
        );
        assert!(matches!(step, Err(Invalid::Memory)));
    }
    let record = consolidate(6, &[1, 2], &[3], None).to_record().unwrap();
    let mut body = record.body().to_vec();
    body.push(0);
    let trailing = SpaceConsolidationPayload::new(identity(), NAMESPACE, request(6), AT, body);
    assert!(matches!(
        SpaceConsolidation::from_record(&trailing.unwrap()),
        Err(Invalid::TrailingBytes)
    ));
    let mut body = record.body().to_vec();
    body[1] = 7;
    let tagged = SpaceConsolidationPayload::new(identity(), NAMESPACE, request(6), AT, body);
    assert!(matches!(
        SpaceConsolidation::from_record(&tagged.unwrap()),
        Err(Invalid::Step(7))
    ));
}

#[test]
fn consolidation_rejects_source_context_on_a_generated_summary() {
    let (_dir, db) = open();
    seed(&db, &[1, 2]);
    let keys = MintingFixtureKeys::new();
    let source = dated_source_context();
    let encoded = memory_payload(30, 7);
    let body = EncodePayload {
        sealed_source_context: seal_dated_source(&keys, 30, &source),
        ..encoded.body_for(identity(), NAMESPACE).unwrap().clone()
    };
    let payload = SpaceEncodePayload::new(identity(), request(7), body).unwrap();
    let result = SpaceConsolidation::consolidate(
        identity(),
        NAMESPACE,
        request(7),
        CONSOLIDATED_AT,
        vec![mem(1), mem(2)],
        Vec::new(),
        Some(payload),
    );
    assert!(matches!(
        result,
        Err(SpaceConsolidationInvalid::UnexpectedSourceContext)
    ));
    assert_eq!(queued(&db), [mem(1), mem(2)]);
}

#[test]
fn dated_consolidation_requires_the_summary_row_before_linking() {
    let (_dir, db) = open();
    seed(&db, &[1, 2]);
    let keys = MintingFixtureKeys::new();
    let source = dated_source_context();
    let mut contributor = row(2, MemoryKind::Episodic, ALICE, TrustTier::Observed)
        .with_sealed_source_context(seal_dated_source(&keys, 2, &source));
    contributor.text_size = CONTRIBUTOR_TEXT.len() as u32;
    replace(&db, contributor);
    let step = consolidate(7, &[1, 2], &[], Some(30));
    let txn = db.write_txn().unwrap();
    let result = commit_space_consolidation(txn, &step, Lsn(40), |_, _| Ok(MemoryWrite::Written));
    assert!(matches!(
        result,
        Err(SpaceConsolidationError::MissingSummaryRow)
    ));
    assert_eq!(queued(&db), [mem(1), mem(2)]);
    assert_eq!(
        consolidation_applied_through(&db.read_txn().unwrap()).unwrap(),
        None
    );

    let calls = std::cell::Cell::new(0);
    commit(&db, &step, 40, &calls);
    let txn = db.read_txn().unwrap();
    let memories = txn.open_table(MEMORIES_TABLE).unwrap();
    let summary = memories
        .get(&mem(30).to_be_bytes())
        .unwrap()
        .unwrap()
        .value();
    assert_eq!(
        summary.open_source_context(Some(&keys), "summary").unwrap(),
        None
    );
    let contributor = memories
        .get(&mem(2).to_be_bytes())
        .unwrap()
        .unwrap()
        .value();
    assert_eq!(
        contributor
            .open_source_context(Some(&keys), CONTRIBUTOR_TEXT)
            .unwrap(),
        Some(source)
    );
}

#[test]
fn consolidation_fresh_sources_write_the_memory_and_leave_the_queue() {
    let (_dir, db) = open();
    seed(&db, &[1, 2, 3, 4]);
    replace(
        &db,
        row(2, MemoryKind::Episodic, ALICE, TrustTier::Reported),
    );
    {
        let txn = db.write_txn().unwrap();
        assert_eq!(
            check_consolidation_sources(
                &txn,
                RowScope::new(NAMESPACE, identity().space()),
                &[mem(1), mem(2)]
            )
            .unwrap(),
            ConsolidationSources::Fresh {
                subject: Some(ALICE),
                tier: TrustTier::Reported,
            }
        );
    }
    let calls = std::cell::Cell::new(0);
    let step = consolidate(7, &[1, 2], &[3], Some(30));
    assert_eq!(
        commit(&db, &step, 40, &calls),
        ConsolidationCommitted::Applied {
            outcome: SpaceConsolidationOutcome::Consolidated(mem(30)),
            dequeued: 3,
        }
    );
    assert_eq!(calls.get(), 1);
    assert_eq!(queued(&db), [mem(4)]);
    assert_eq!(
        consolidation_applied_through(&db.read_txn().unwrap()).unwrap(),
        Some(Lsn(40))
    );
    // The sources now derive into the memory: a later step over them writes
    // nothing and answers it.
    let txn = db.write_txn().unwrap();
    assert_eq!(
        check_consolidation_sources(
            &txn,
            RowScope::new(NAMESPACE, identity().space()),
            &[mem(1), mem(2)]
        )
        .unwrap(),
        ConsolidationSources::Consolidated(mem(30))
    );
    drop(txn);
    let again = consolidate(7, &[1, 2], &[], Some(31));
    assert_eq!(
        commit(&db, &again, 41, &calls),
        ConsolidationCommitted::Applied {
            outcome: SpaceConsolidationOutcome::Consolidated(mem(30)),
            dequeued: 0,
        }
    );
    assert_eq!(calls.get(), 1);
}

#[test]
fn consolidation_recheck_refuses_a_stale_source_and_still_settles() {
    let mut forgotten = row(2, MemoryKind::Episodic, ALICE, TrustTier::Observed);
    forgotten.flags &= !flags::ACTIVE;
    let cases = [
        ("forgotten", forgotten),
        (
            "not episodic",
            row(2, MemoryKind::Semantic, ALICE, TrustTier::Observed),
        ),
        (
            "other subject",
            row(2, MemoryKind::Episodic, BOB, TrustTier::Observed),
        ),
    ];
    for (case, stale) in cases {
        let (_dir, db) = open();
        seed(&db, &[1, 2, 3]);
        replace(&db, stale);
        let calls = std::cell::Cell::new(0);
        let step = consolidate(8, &[1, 2], &[3], Some(30));
        assert_eq!(
            commit(&db, &step, 40, &calls),
            ConsolidationCommitted::Applied {
                outcome: SpaceConsolidationOutcome::Stale,
                dequeued: 3,
            },
            "{case}"
        );
        assert_eq!(calls.get(), 0, "{case}");
        assert!(queued(&db).is_empty(), "{case}");
        let rtxn = db.read_txn().unwrap();
        let memories = rtxn.open_table(MEMORIES_TABLE).unwrap();
        assert!(
            memories.get(&mem(30).to_be_bytes()).unwrap().is_none(),
            "{case}"
        );
    }
}

#[test]
fn consolidation_source_consolidated_elsewhere_is_stale() {
    let (_dir, db) = open();
    seed(&db, &[1, 2, 3]);
    let calls = std::cell::Cell::new(0);
    commit(&db, &consolidate(9, &[2, 3], &[], Some(30)), 40, &calls);
    let step = consolidate(10, &[1, 2], &[], Some(31));
    assert_eq!(
        commit(&db, &step, 41, &calls),
        ConsolidationCommitted::Applied {
            outcome: SpaceConsolidationOutcome::Stale,
            dequeued: 1,
        }
    );
    assert_eq!(calls.get(), 1);
}

#[test]
fn consolidation_settle_only_and_left_out_memory_leave_the_queue() {
    let (_dir, db) = open();
    seed(&db, &[1, 2, 3, 4]);
    let calls = std::cell::Cell::new(0);
    let settle =
        SpaceConsolidation::settle(identity(), NAMESPACE, request(11), AT, vec![mem(4), mem(9)])
            .unwrap();
    assert_eq!(
        commit(&db, &settle, 40, &calls),
        ConsolidationCommitted::Applied {
            outcome: SpaceConsolidationOutcome::Settled,
            dequeued: 1,
        }
    );
    assert_eq!(queued(&db), [mem(1), mem(2), mem(3)]);
    let step = consolidate(12, &[1, 2], &[3], Some(30));
    let left_out = commit_space_consolidation(db.write_txn().unwrap(), &step, Lsn(41), |_, _| {
        Ok(MemoryWrite::LeftOut)
    })
    .unwrap();
    assert_eq!(
        left_out,
        ConsolidationCommitted::Applied {
            outcome: SpaceConsolidationOutcome::Stale,
            dequeued: 3,
        }
    );
    assert!(queued(&db).is_empty());
    assert_eq!(calls.get(), 0);
}

#[test]
fn consolidation_replay_at_or_below_the_applied_lsn_writes_nothing() {
    let (_dir, db) = open();
    seed(&db, &[1, 2, 3]);
    let calls = std::cell::Cell::new(0);
    let settle =
        SpaceConsolidation::settle(identity(), NAMESPACE, request(13), AT, vec![mem(3)]).unwrap();
    commit(&db, &settle, 40, &calls);
    // A later link record queues the memory again; replaying the settle step
    // must not take it off.
    {
        let txn = db.write_txn().unwrap();
        super::super::consolidation_enqueue(
            &mut txn.open_table(CONSOLIDATION_QUEUE).unwrap(),
            mem(3),
            AT + 1,
        )
        .unwrap();
        txn.commit().unwrap();
    }
    for lsn in [40, 39] {
        assert_eq!(
            commit(&db, &settle, lsn, &calls),
            ConsolidationCommitted::AlreadyApplied
        );
    }
    assert_eq!(queued(&db), [mem(1), mem(2), mem(3)]);
    let step = consolidate(14, &[1, 2], &[], Some(30));
    commit(&db, &step, 41, &calls);
    assert_eq!(
        commit(&db, &step, 41, &calls),
        ConsolidationCommitted::AlreadyApplied
    );
    assert_eq!(calls.get(), 1);
    assert!(matches!(
        commit_space_consolidation(db.write_txn().unwrap(), &step, Lsn(0), write_row(&calls)),
        Err(SpaceConsolidationError::MissingLsn)
    ));
}
