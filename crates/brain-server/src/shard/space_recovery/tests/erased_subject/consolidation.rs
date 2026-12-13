//! A consolidation of the erased subject's two memories, its summary sealed
//! under the subject's key: committed before the crash it converges to the
//! live erasure's state, and still in the WAL it applies without its memory
//! while both sources leave the consolidation queue.

use brain_metadata::SpaceConsolidation;

use super::*;

const STEP: [u8; 16] = [0xC1; 16];
const STEP_AT: u64 = 50;
const CONSOLIDATED_SLOT: u64 = 42;

fn consolidated_memory(fixture: &Fixture) -> MemoryId {
    MemoryId::pack(fixture.namespace.raw(), CONSOLIDATED_SLOT, 1)
}

/// The live lane's consolidation of the subject's two memories into one
/// summary sealed under the subject's key.
fn subject_consolidation(
    fixture: &Fixture,
    identity: SpaceIdentity,
    binding: GenerationBindingId,
) -> SpaceConsolidationPayload {
    let generation = fixture
        .custody
        .open_generation_custody_existing(&fixture.paths)
        .unwrap();
    let (_, mut generation, ring) = generation.into_parts();
    let mut source = GenerationRootKeys::new(identity, &mut generation, ring.as_ref()).unwrap();
    let keys = PayloadKeys::admit(&mut source, binding, Some(subject())).unwrap();
    let space = identity.space();
    let request = RequestId::from(STEP);
    let memory = consolidated_memory(fixture);
    let write = Write::single(
        WriteId::from_request(request, space),
        space,
        Phase::UpsertMemory {
            speaker: None,
            id: memory,
            text: "a summary of both memories".into(),
            vector: Box::new([0.5; brain_core::VECTOR_DIM]),
            kind: MemoryKind::Consolidated,
            salience: Salience::default(),
            session_id: SessionId::DEFAULT,
            subject: Some(MemorySubject::new(subject()).unwrap()),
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
    .with_request_hash([0xC2; 32]);
    let intent = SpaceEncodeIntent::new(identity, &fixture.catalog, request, write).unwrap();
    let payload = brain_ops::writer::wal_map::space_encode_to_wal_payload(&intent, &keys).unwrap();
    SpaceConsolidation::consolidate(
        identity,
        fixture.namespace,
        request,
        STEP_AT,
        vec![fixture.memory(), second_memory(fixture)],
        Vec::new(),
        Some(payload),
    )
    .unwrap()
    .to_record()
    .unwrap()
}

/// The subject's second ENCODE at LSN 2 and a strong link between its two
/// memories at LSN 3, both committed live, which queues them for
/// consolidation; then their consolidation at LSN 4, committed live when
/// `commit` holds.
fn seal_consolidation(
    fixture: &Fixture,
    identity: SpaceIdentity,
    binding: GenerationBindingId,
    records: &mut Vec<Sealed>,
    commit: bool,
) {
    let second = subject_encode(fixture, identity, binding, second_memory(fixture));
    commit_next(fixture, records, SpaceRecord::Encode(Box::new(second)));
    let linked = SourceLinks::new(
        fixture.memory(),
        LinkStageOutcome::Linked,
        vec![SimilarLink::new(second_memory(fixture), 0.9).unwrap()],
        LinkStageOutcome::Empty,
        None,
    )
    .unwrap();
    let body = SpaceLinkBatch::new(
        identity,
        fixture.namespace,
        BATCH,
        DERIVED_AT,
        vec![linked, SourceLinks::empty(second_memory(fixture)).unwrap()],
    )
    .unwrap()
    .encode_body();
    let link = SpaceLinkPayload::new(identity, fixture.namespace, BATCH, DERIVED_AT, body).unwrap();
    commit_next(fixture, records, SpaceRecord::Link(link));
    assert_eq!(
        Converged::read(fixture, binding).consolidation_queue,
        [fixture.memory(), second_memory(fixture)],
        "the strong link queued both memories"
    );
    let step = Sealed::Consolidation(subject_consolidation(fixture, identity, binding));
    if commit {
        replay_all(
            fixture,
            records.len() as u64 + 1,
            std::slice::from_ref(&step),
        );
    }
    records.push(step);
}

fn holds(state: &Converged, memory: MemoryId) -> bool {
    let id = memory.to_be_bytes();
    state.memories.iter().any(|(held, ..)| *held == id)
}

#[test]
fn consolidation_of_an_erased_subject_converges_after_a_crash() {
    let seal = |fixture: &Fixture,
                identity: SpaceIdentity,
                binding: GenerationBindingId,
                records: &mut Vec<Sealed>| {
        seal_consolidation(fixture, identity, binding, records, true);
        let committed = Converged::read(fixture, binding);
        assert!(holds(&committed, consolidated_memory(fixture)));
        assert!(committed.consolidation_queue.is_empty());
    };
    let live = Scenario::new(seal).live();
    let (crashed, erased) = Scenario::new(seal).crashed();

    assert_eq!(crashed, live);
    assert_eq!(crashed.key, SubjectKeyState::Erased);
    assert_eq!(crashed.watermark, Some(5));
    assert!(crashed
        .memories
        .iter()
        .all(|(_, active, _, subject)| !active && subject.is_none()));
    assert!(crashed.consolidation_queue.is_empty());
    assert_eq!(crashed.consolidation_applied, Some(4));
    assert_eq!(
        erased, 3,
        "the subject's two ENCODEs and its consolidated memory"
    );
}

#[test]
fn consolidation_of_an_erased_subject_settles_its_sources_without_its_memory() {
    let scenario = Scenario::new(|fixture, identity, binding, records| {
        seal_consolidation(fixture, identity, binding, records, false);
    });
    destroy_subject_keys(&scenario.fixture, scenario.identity, scenario.binding);

    let erased = replay_all(&scenario.fixture, 1, &scenario.records);

    let state = Converged::read(&scenario.fixture, scenario.binding);
    assert_eq!(
        erased, 3,
        "the subject's two ENCODEs and its consolidated memory"
    );
    assert!(
        !holds(&state, consolidated_memory(&scenario.fixture)),
        "the memory sealed under the erased key is left out"
    );
    assert!(
        state.consolidation_queue.is_empty(),
        "both sources leave the queue"
    );
    assert_eq!(state.consolidation_applied, Some(4));
    assert_eq!(state.edges, 0, "no DerivedFrom edge and no link remain");
    assert_eq!(state.watermark, Some(5));
}
