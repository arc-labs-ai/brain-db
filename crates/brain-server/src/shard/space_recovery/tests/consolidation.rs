//! Replay of consolidation records into a generation rewound to before them:
//! the state a crash after the record synced and before it applied leaves.

use brain_metadata::{
    consolidation_applied_through, consolidation_queue, LinkStageOutcome, SimilarLink, SourceLinks,
    SpaceConsolidation,
};
use brain_storage::wal::payload::SpaceConsolidationPayload;

use super::*;

const LINK_LSN: Lsn = Lsn(3);
const STEP_LSN: Lsn = Lsn(4);
const STEP_AT: u64 = 70;

fn first_memory(fixture: &Fixture) -> MemoryId {
    fixture.memory()
}

fn slot(fixture: &Fixture, slot: u64) -> MemoryId {
    MemoryId::pack(fixture.namespace.raw(), slot, 1)
}

/// The target generation holding memories 40 and 41 at LSNs 1 and 2, linked
/// strongly at LSN 3 so both are queued for consolidation.
fn seeded() -> Fixture {
    let fixture = Fixture::new();
    let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
    let (db, pin) = seed_fixture_target(&fixture, &encode);
    let (_, placement, keys) =
        select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
    let second = fixture.encode_payload(
        encode.identity(),
        &keys,
        SpaceId::from([DIRTY_TARGET; 16]),
        slot(&fixture, 41),
        RequestId::from([5; 16]),
        SIBLING_TEXT,
        false,
        [0.5; brain_core::VECTOR_DIM],
    );
    pin.commit_encode_indexed(&db, fixture.namespace, placement, Lsn(2), &second, &keys)
        .unwrap();
    drop((db, pin));
    let identity = encode.identity();
    let linked = SourceLinks::new(
        first_memory(&fixture),
        LinkStageOutcome::Linked,
        vec![SimilarLink::new(slot(&fixture, 41), 0.9).unwrap()],
        LinkStageOutcome::Empty,
        None,
    )
    .unwrap();
    let batch = [0x4C; 16];
    let body = SpaceLinkBatch::new(
        identity,
        fixture.namespace,
        batch,
        60,
        vec![linked, SourceLinks::empty(slot(&fixture, 41)).unwrap()],
    )
    .unwrap()
    .encode_body();
    let link = SpaceLinkPayload::new(identity, fixture.namespace, batch, 60, body).unwrap();
    recovery(&fixture, None)
        .apply_link(&stores_of(&fixture), LINK_LSN, &link)
        .unwrap();
    fixture
}

fn recovery(fixture: &Fixture, pending: Option<SpaceRepairIntent>) -> SpaceRecovery {
    SpaceRecovery::new(
        fixture.custody.clone(),
        pending.into_iter().collect(),
        REPAIR_CAPACITY,
    )
    .unwrap()
}

fn replay(
    fixture: &Fixture,
    pending: Option<SpaceRepairIntent>,
    lsn: Lsn,
    record: &SpaceConsolidationPayload,
) -> Result<(), MetadataSinkError> {
    recovery(fixture, pending).apply_consolidation(&stores_of(fixture), lsn, record)
}

/// A `Consolidated` memory at `memory` of request `request`, sealed under the
/// generation's payload key.
fn consolidated_memory(
    fixture: &Fixture,
    memory: MemoryId,
    request: RequestId,
) -> SpaceEncodePayload {
    let (pin, _, keys) =
        select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
    let identity = pin.identity();
    let space = identity.space();
    let write = Write::single(
        WriteId::from_request(request, space),
        space,
        Phase::UpsertMemory {
            speaker: None,
            id: memory,
            text: "a summary of both memories".into(),
            vector: Box::new([0.4; brain_core::VECTOR_DIM]),
            kind: MemoryKind::Consolidated,
            salience: Salience::default(),
            session_id: SessionId::DEFAULT,
            subject: None,
            tier: TrustTier::Observed,
            created_at_unix_nanos: STEP_AT,
            occurred_at_unix_nanos: None,
            arena_slot: memory.slot(),
            embedding_model_fp: MODEL,
            content_hash: None,
            deduplicate: false,
        },
    )
    .with_namespace(fixture.namespace)
    .with_request_hash([7; 32]);
    let intent = SpaceEncodeIntent::new(identity, &fixture.catalog, request, write).unwrap();
    brain_ops::writer::wal_map::space_encode_to_wal_payload(&intent, &keys).unwrap()
}

/// A step consolidating `sources` into a memory at slot `memory` under
/// request `tag`.
fn consolidate(
    fixture: &Fixture,
    tag: u8,
    sources: &[MemoryId],
    memory: u64,
) -> SpaceConsolidationPayload {
    let identity = with_target(fixture, |identity, _, _, _| identity);
    let request = RequestId::from([tag; 16]);
    let payload = consolidated_memory(fixture, slot(fixture, memory), request);
    SpaceConsolidation::consolidate(
        identity,
        fixture.namespace,
        request,
        STEP_AT,
        sources.to_vec(),
        Vec::new(),
        Some(payload),
    )
    .unwrap()
    .to_record()
    .unwrap()
}

#[derive(Debug, PartialEq)]
struct ConsolidationState {
    memories: Vec<(MemoryId, MemoryKind)>,
    edges: usize,
    queued: Vec<MemoryId>,
    applied: Option<Lsn>,
}

fn state(fixture: &Fixture) -> ConsolidationState {
    with_target(fixture, |_, db, _, _| {
        let txn = db.read_txn().unwrap();
        let rows = txn
            .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
            .unwrap();
        let memories = rows
            .iter()
            .unwrap()
            .map(|entry| {
                let (key, row) = entry.unwrap();
                (
                    MemoryId::from_be_bytes(key.value()),
                    row.value().kind().unwrap(),
                )
            })
            .collect();
        ConsolidationState {
            memories,
            edges: redb::ReadableTableMetadata::len(&txn.open_table(edge::EDGES_TABLE).unwrap())
                .unwrap() as usize,
            queued: consolidation_queue(&txn, 8)
                .unwrap()
                .into_iter()
                .map(|(memory, _)| memory)
                .collect(),
            applied: consolidation_applied_through(&txn).unwrap(),
        }
    })
}

#[test]
fn consolidation_replay_after_a_crash_after_sync_applies_exactly_once() {
    let fixture = seeded();
    let sources = [first_memory(&fixture), slot(&fixture, 41)];
    let before = state(&fixture);
    assert_eq!(before.queued, sources, "both memories await consolidation");
    assert_eq!(before.memories.len(), 2);
    assert_eq!(before.applied, None);

    let record = consolidate(&fixture, 0xC1, &sources, 42);
    replay(&fixture, None, STEP_LSN, &record).unwrap();
    let applied = state(&fixture);
    assert!(
        applied
            .memories
            .contains(&(slot(&fixture, 42), MemoryKind::Consolidated)),
        "{:?}",
        applied.memories
    );
    assert_eq!(
        applied.edges,
        before.edges + 2,
        "one DerivedFrom edge per source"
    );
    assert!(applied.queued.is_empty(), "both sources settle");
    assert_eq!(applied.applied, Some(STEP_LSN));

    replay(&fixture, None, STEP_LSN, &record).unwrap();
    assert_eq!(state(&fixture), applied, "a second replay writes nothing");
}

#[test]
fn consolidation_replay_rechecks_its_sources_and_still_settles() {
    let fixture = seeded();
    let gone = slot(&fixture, 99);
    let before = state(&fixture);

    let record = consolidate(&fixture, 0xC2, &[first_memory(&fixture), gone], 42);
    replay(&fixture, None, STEP_LSN, &record).unwrap();
    let applied = state(&fixture);
    assert_eq!(
        applied.memories, before.memories,
        "a gone source writes no memory"
    );
    assert_eq!(applied.edges, before.edges);
    assert_eq!(
        applied.queued,
        [slot(&fixture, 41)],
        "the present source settles"
    );
    assert_eq!(applied.applied, Some(STEP_LSN));

    let sources = [first_memory(&fixture), slot(&fixture, 41)];
    replay(
        &fixture,
        None,
        Lsn(5),
        &consolidate(&fixture, 0xC3, &sources, 43),
    )
    .unwrap();
    let consolidated = state(&fixture);
    replay(
        &fixture,
        None,
        Lsn(6),
        &consolidate(&fixture, 0xC4, &sources, 44),
    )
    .unwrap();
    let repeated = state(&fixture);
    assert!(
        !repeated
            .memories
            .iter()
            .any(|(memory, _)| *memory == slot(&fixture, 44)),
        "sources consolidated elsewhere write no memory"
    );
    assert_eq!(repeated.edges, consolidated.edges);
    assert_eq!(repeated.applied, Some(Lsn(6)));

    replay(&fixture, None, STEP_LSN, &record).unwrap();
    assert_eq!(
        state(&fixture),
        repeated,
        "a step below the last applied LSN writes nothing"
    );
}

#[test]
fn consolidation_replay_of_a_settle_only_step_empties_the_queue() {
    let fixture = seeded();
    let before = state(&fixture);
    let identity = with_target(&fixture, |identity, _, _, _| identity);
    let record = SpaceConsolidation::settle(
        identity,
        fixture.namespace,
        RequestId::from([0x5E; 16]),
        STEP_AT,
        vec![slot(&fixture, 41), first_memory(&fixture)],
    )
    .unwrap()
    .to_record()
    .unwrap();
    replay(&fixture, None, STEP_LSN, &record).unwrap();
    let applied = state(&fixture);
    assert_eq!(applied.memories, before.memories);
    assert!(applied.queued.is_empty());
    assert_eq!(applied.applied, Some(STEP_LSN));
}

#[test]
fn consolidation_replay_verifies_pending_repair() {
    let fixture = seeded();
    let sources = [first_memory(&fixture), slot(&fixture, 41)];
    let record = consolidate(&fixture, 0xC1, &sources, 42);
    let intent = record_intent(&fixture, STEP_LSN);
    let refused = replay(&fixture, Some(intent), STEP_LSN, &record).unwrap_err();
    assert!(
        matches!(&refused, MetadataSinkError::ScopeMismatch(detail)
            if detail.starts_with("pending repair requires exact committed consolidation evidence")),
        "an unapplied step is not proven: {refused:?}"
    );

    let fixture = seeded();
    let sources = [first_memory(&fixture), slot(&fixture, 41)];
    let record = consolidate(&fixture, 0xC1, &sources, 42);
    replay(&fixture, None, STEP_LSN, &record).unwrap();
    let committed = state(&fixture);
    let intent = record_intent(&fixture, STEP_LSN);
    replay(&fixture, Some(intent), STEP_LSN, &record).unwrap();
    assert_eq!(state(&fixture), committed, "verification writes nothing");
}
