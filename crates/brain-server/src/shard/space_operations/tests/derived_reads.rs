//! The derived-index ports of one space: hinted targets, queued work, link
//! plans over the warm memory index, entity vectors stored and admitted to
//! the warm entity index, and resolution by vector of one embedding model.

use brain_core::{SubjectId, VECTOR_DIM};
use brain_metadata::{AutoEdgePolicy, LinkStageOutcome, SpaceLinkPolicy};
use brain_ops::handlers::entity::EntityVectorResolve;
use brain_planner::executor::{PlannedSpaceLinks, ResidentSpaceVectors, WarmState};
use brain_protocol::envelope::request::{ForgetMode, ForgetRequest, RequestBody, UnlinkRequest};
use brain_protocol::{
    EdgeKindWire, EntityGetRequest, EntityResolveRequest, ResolutionOutcomeWire,
    SessionDeleteRequest,
};
use brain_workers::workers::space_entity_index::EntityVector;
use brain_workers::workers::space_link::LinkCommit;
use brain_workers::workers::SpaceDerivationPortError;
use brain_workers::SpaceLinkProposal;
use tracing::Instrument;

use super::derivation::{encode, target};
use super::*;

const SUBJECT: [u8; 16] = [9; 16];
const MODEL: [u8; 16] = [0x3C; 16];
const OTHER_MODEL: [u8; 16] = [0x3D; 16];
const ENTITY_VECTOR: [f32; VECTOR_DIM] = [0.5; VECTOR_DIM];

fn limit() -> NonZeroUsize {
    NonZeroUsize::new(16).unwrap()
}

fn subject_caller(fixture: &Fixture, identity: SpaceIdentity) -> RequestCaller {
    fixture.caller(identity, Some(SubjectId::from_bytes(SUBJECT)))
}

/// One memory of `identity` encoded at `lsn` by the subject.
async fn encode_in(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    identity: SpaceIdentity,
    slot: u64,
    lsn: u64,
) {
    let caller = subject_caller(fixture, identity);
    let request = RequestId::from([slot as u8; 16]);
    let intent = fixture.intent(identity, &caller, slot, request, 11);
    let write = glommio::spawn_local(owner.clone().persist_encode(caller, intent));
    let message = drain.recv_async().await.unwrap();
    deliver(message, owner, Lsn(lsn));
    write.await.unwrap();
}

/// `call`'s answer once the space's background seat, which a just-answered
/// write may still hold, is free.
async fn when_free<T, F, Fut>(mut call: F) -> Result<T, SpaceDerivationPortError>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T, SpaceDerivationPortError>>,
{
    for _ in 0..100 {
        match call().await {
            Err(SpaceDerivationPortError::QueueFull { .. }) => {
                glommio::timer::sleep(Duration::from_millis(1)).await;
            }
            answered => return answered,
        }
    }
    panic!("the background seat never freed");
}

/// Similarity links only: the three nearest the space's calibration relates.
fn similarity_only() -> SpaceLinkPolicy {
    SpaceLinkPolicy::new(Some(AutoEdgePolicy::new(3).unwrap()), None)
}

#[test]
fn link_ports_plan_commit_and_clear_within_one_space() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let first = target(&fixture, fixture.first);
        let sibling = target(&fixture, fixture.sibling);
        let (one, two, three) = (fixture.memory(1), fixture.memory(2), fixture.memory(3));
        encode(&fixture, &owner, &drain, 1, 1).await;
        encode(&fixture, &owner, &drain, 2, 2).await;
        // The sibling's memory holds the same subject, model and vector.
        encode_in(&fixture, &owner, &drain, fixture.sibling, 3, 3).await;
        let first_key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        assert!(terms_cover_records(&owner, first_key).await);

        let targets = owner.clone().link_targets(limit()).await.unwrap();
        assert_eq!(targets.len(), 2, "{targets:?}");
        assert!(targets.contains(&first) && targets.contains(&sibling));
        assert_eq!(
            owner.clone().link_sources(first, limit()).await.unwrap(),
            [one, two]
        );
        assert_eq!(
            owner.clone().link_sources(sibling, limit()).await.unwrap(),
            [three]
        );

        let reads_before = owner.registry_sample().reads();
        let SpaceLinkProposal::Planned(batch) = owner
            .clone()
            .propose_links(first, vec![one, two], similarity_only())
            .await
            .unwrap()
        else {
            panic!("a two-row generation warms in one step and plans at once");
        };
        assert_eq!(
            owner.registry_sample().reads(),
            reads_before + 1,
            "propose_links"
        );
        assert_eq!(batch.batch().identity(), fixture.first);
        let planned: Vec<_> = batch
            .batch()
            .sources()
            .iter()
            .map(|links| {
                let peers: Vec<_> = links.similar().iter().map(|link| link.peer()).collect();
                (links.source(), links.auto(), peers)
            })
            .collect();
        assert_eq!(
            planned,
            [
                (one, LinkStageOutcome::Linked, vec![two]),
                (two, LinkStageOutcome::Linked, vec![one]),
            ],
            "only memories of the planned space are linked"
        );

        let commit = {
            let owner = owner.clone();
            glommio::spawn_local(
                async move {
                    when_free(|| owner.clone().commit_link_proposal(first, batch.clone())).await
                }
                .in_current_span(),
            )
        };
        let message = drain.recv_async().await.unwrap();
        deliver(message, &owner, Lsn(4));
        let LinkCommit::Committed(applied) = commit.await.unwrap() else {
            panic!("the revision stayed current");
        };
        assert_eq!(applied.settlements().len(), 2);
        assert!(
            terms_cover_records(&owner, first_key).await,
            "a link commit keeps the term rows covering the records"
        );
        assert!(owner
            .clone()
            .link_sources(first, limit())
            .await
            .unwrap()
            .is_empty());

        assert!(when_free(|| owner.clone().clear_link_hint(first))
            .await
            .unwrap());
        assert!(
            !when_free(|| owner.clone().clear_link_hint(sibling))
                .await
                .unwrap(),
            "a queued memory keeps its space's hint"
        );
        assert_eq!(
            owner.clone().link_targets(limit()).await.unwrap(),
            [sibling]
        );
        owner.close().await;
    });
}

fn full_caller(space: SpaceId) -> RequestCaller {
    RequestCaller::from_scope(
        space,
        [7; 16],
        [8; 16],
        NAMESPACE.into(),
        brain_metadata::api_keys::bits::FULL,
    )
}

fn forget(memory: MemoryId) -> RequestBody {
    RequestBody::Forget(ForgetRequest {
        memory_id: memory.raw(),
        mode: ForgetMode::Soft,
        txn_id: None,
        act_as: None,
    })
}

fn unlink(source: MemoryId, target: MemoryId) -> RequestBody {
    RequestBody::Unlink(UnlinkRequest {
        source: source.raw(),
        target: target.raw(),
        kind: EdgeKindWire::Supports,
        txn_id: None,
        act_as: None,
    })
}

fn single(
    owner: &Arc<SpaceOperations>,
    space: SpaceId,
    body: RequestBody,
) -> glommio::Task<Result<ResponseBody, OpError>> {
    let caller = full_caller(space);
    let operation = brain_ops::NativeSingleOperation::prepare(
        &caller
            .clone()
            .with_operation_key(*uuid::Uuid::now_v7().as_bytes()),
        body,
    )
    .unwrap();
    glommio::spawn_local(
        owner
            .clone()
            .single_operation(caller, operation)
            .in_current_span(),
    )
}

async fn warm(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    sources: Vec<MemoryId>,
) -> (Arc<ResidentSpaceVectors>, PlannedSpaceLinks) {
    let first = fixture.first;
    let SpaceLinkProposal::Planned(plan) = owner
        .clone()
        .propose_links(target(fixture, first), sources.clone(), similarity_only())
        .await
        .unwrap()
    else {
        panic!("the fixture fits in one warming step");
    };
    let key = SlotKey::new(fixture.namespace, first.space()).unwrap();
    let vectors = Arc::clone(
        owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap()
            .vectors(),
    );
    assert_eq!(
        vectors.memory_state(),
        WarmState::Warm {
            rows: sources.len()
        }
    );
    (vectors, plan)
}

#[test]
fn warm_memory_index_survives_a_non_retiring_write() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let space = fixture.first.space();
        let target = target(&fixture, fixture.first);
        let (one, two) = (fixture.memory(1), fixture.memory(2));
        encode(&fixture, &owner, &drain, 1, 1).await;
        encode(&fixture, &owner, &drain, 2, 2).await;
        let (vectors, plan) = warm(&fixture, &owner, vec![one, two]).await;
        let revision = vectors.memory_revision().unwrap();

        let write = single(&owner, space, unlink(one, two));
        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(3));
        assert!(matches!(write.await.unwrap(), ResponseBody::Unlink(_)));
        assert!(vectors.memory_revision_is_current(&revision));
        assert_eq!(vectors.memory_state(), WarmState::Warm { rows: 2 });

        let commit = futures_lite::future::zip(
            when_free(|| owner.clone().commit_link_proposal(target, plan.clone())),
            async {
                deliver(receive_append(&drain).await, &owner, Lsn(4));
            },
        )
        .await
        .0
        .unwrap();
        let LinkCommit::Committed(applied) = commit else {
            panic!("the proposal should commit on its original revision");
        };
        assert_eq!(applied.settlements().len(), 2);
        owner.close().await;
    });
}

#[test]
fn warm_memory_index_forget_advances_the_revision() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let one = fixture.memory(1);
        encode(&fixture, &owner, &drain, 1, 1).await;
        let (vectors, _) = warm(&fixture, &owner, vec![one]).await;
        let revision = vectors.memory_revision().unwrap();

        let write = single(&owner, fixture.first.space(), forget(one));
        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(2));
        let ResponseBody::Forget(receipt) = write.await.unwrap() else {
            panic!("FORGET should return a receipt");
        };
        assert!(!receipt.was_already_forgotten);
        assert!(!vectors.memory_revision_is_current(&revision));
        assert_eq!(vectors.memory_state(), WarmState::Warm { rows: 0 });
        owner.close().await;
    });
}

#[test]
fn a_resident_space_reports_its_footprint() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let memories = vec![fixture.memory(1), fixture.memory(2), fixture.memory(3)];
        for slot in 1..=3 {
            encode(&fixture, &owner, &drain, slot, slot).await;
        }
        let (vectors, _) = warm(&fixture, &owner, memories).await;

        let footprint = owner.registry_sample().footprint();
        assert_eq!(footprint.memories(), 3);
        assert_eq!(footprint.unmeasured_spaces(), 0);
        let [(label, memory_bytes), ..] = footprint.bytes();
        assert_eq!(label, "memory_vectors");
        let row = brain_index::FlatVectorIndex::<MemoryId>::ROW_BYTES as u64;
        assert!(row >= (VECTOR_DIM * std::mem::size_of::<f32>()) as u64);
        assert_eq!(memory_bytes % row, 0, "whole rows of {row} bytes");
        assert!(memory_bytes >= 3 * row, "{memory_bytes} holds three rows");
        assert_eq!(memory_bytes, vectors.footprint().memory_bytes() as u64);
        assert_eq!(footprint.total_bytes(), vectors.bytes() as u64);
        owner.close().await;
    });
}

#[test]
fn an_evicted_space_leaves_the_footprint() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        encode(&fixture, &owner, &drain, 1, 1).await;
        encode(&fixture, &owner, &drain, 2, 2).await;
        let (vectors, _) = warm(&fixture, &owner, vec![fixture.memory(1), fixture.memory(2)]).await;
        drop(vectors);
        let resident = owner.registry_sample().footprint();
        assert_eq!(resident.memories(), 2);
        assert!(resident.total_bytes() > 0);

        let mut evicted = false;
        for _ in 0..8 {
            if owner.registry.evict_idle() {
                evicted = true;
                break;
            }
            glommio::timer::sleep(Duration::from_millis(1)).await;
        }
        assert!(evicted, "the idle space was evicted");
        let footprint = owner.registry_sample().footprint();
        assert_eq!(footprint.memories(), 0);
        assert_eq!(footprint.unmeasured_spaces(), 0);
        assert_eq!(footprint.total_bytes(), 0);
        owner.close().await;
    });
}

#[test]
fn warm_memory_index_session_forget_advances_the_revision() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let space = fixture.first.space();
        let caller = full_caller(space);
        let id = fixture.memory(1);
        let session = SessionId(7);
        let request = RequestId::from([1; 16]);
        let write = Write::single(
            WriteId::from_request(request, space),
            space,
            Phase::UpsertMemory {
                source_context: None,
                id,
                text: TEXT.into(),
                vector: Some(Box::new(VECTOR)),
                kind: MemoryKind::Episodic,
                salience: Salience::default(),
                session_id: session,
                subject: MemorySubject::for_scope(
                    fixture.namespace,
                    space,
                    caller.mention_subject(),
                )
                .unwrap(),
                tier: caller.trust_tier(),
                ingested_at: 100,
                arena_slot: 1,
                embedding_model_fp: [1; 16],
                content_hash: None,
                deduplicate: false,
            },
        )
        .with_namespace(fixture.namespace)
        .with_request_hash([11; 32]);
        let intent =
            SpaceEncodeIntent::new(fixture.first, fixture.stores.catalog(), request, write)
                .unwrap();
        let mut encoded = glommio::spawn_local(
            owner
                .clone()
                .persist_encode(caller.clone(), intent)
                .in_current_span(),
        );
        let message = futures_lite::future::or(
            async { panic!("ENCODE answered before WAL: {:?}", (&mut encoded).await) },
            receive_append(&drain),
        )
        .await;
        deliver(message, &owner, Lsn(1));
        encoded.await.unwrap();
        let (vectors, _) = warm(&fixture, &owner, vec![id]).await;
        let revision = vectors.memory_revision().unwrap();

        let request = SessionDeleteRequest {
            session_id: session.raw(),
            hard: false,
            act_as: None,
        };
        let mut deleted = glommio::spawn_local(
            owner
                .clone()
                .delete_session(
                    caller.with_operation_key(*uuid::Uuid::now_v7().as_bytes()),
                    request,
                )
                .in_current_span(),
        );
        let message = futures_lite::future::or(
            async {
                panic!(
                    "SESSION_DELETE answered before WAL: {:?}",
                    (&mut deleted).await
                )
            },
            receive_append(&drain),
        )
        .await;
        deliver(message, &owner, Lsn(2));
        assert_eq!(deleted.await.unwrap().memories_forgotten, 1);
        assert!(!vectors.memory_revision_is_current(&revision));
        assert_eq!(vectors.memory_state(), WarmState::Warm { rows: 0 });
        owner.close().await;
    });
}

#[test]
fn warm_memory_index_transition_only_for_retiring_writes() {
    for (operation, expected) in [
        ("unlink", WarmState::Warm { rows: 2 }),
        ("forget", WarmState::Cold),
        ("restore", WarmState::Cold),
    ] {
        let fixture = Fixture::new();
        run_on_shard(move || async move {
            let (owner, drain) = fixture.owner();
            let space = fixture.first.space();
            let (one, two) = (fixture.memory(1), fixture.memory(2));
            encode(&fixture, &owner, &drain, 1, 1).await;
            encode(&fixture, &owner, &drain, 2, 2).await;
            let sources = if operation == "restore" {
                let write = single(&owner, space, forget(two));
                deliver(drain.recv_async().await.unwrap(), &owner, Lsn(3));
                write.await.unwrap();
                vec![one]
            } else {
                vec![one, two]
            };
            let (vectors, _) = warm(&fixture, &owner, sources).await;

            // A zero LSN fails transaction receipt construction during apply.
            // An abandoned memory transition makes the index cold.
            let fail_apply = async {
                let message = drain.recv_async().await.unwrap();
                assert_eq!(message.records.len(), 1);
                assert_eq!(message.records[0].kind, WalRecordKind::SpaceTransaction);
                message
                    .reply
                    .send(Ok(vec![brain_storage::wal::DurableLsn::fixture(Lsn::ZERO)]))
                    .unwrap();
            };
            let result = async {
                match operation {
                    "unlink" => single(&owner, space, unlink(one, two)).await.map(|_| ()),
                    "forget" => single(&owner, space, forget(two)).await.map(|_| ()),
                    "restore" => owner
                        .clone()
                        .restore_memory(NAMESPACE.into(), space, two)
                        .await
                        .map(|_| ()),
                    _ => unreachable!(),
                }
            };
            let (_, result) = futures_lite::future::zip(fail_apply, result).await;
            assert!(matches!(result, Err(OpError::PermanentFault(_))));
            assert_eq!(vectors.memory_state(), expected, "{operation}");
            owner.close().await;
        });
    }
}

async fn read(
    owner: &Arc<SpaceOperations>,
    caller: &RequestCaller,
    body: RequestBody,
) -> ResponseBody {
    let read = brain_ops::NativeSpaceRead::prepare(caller, body).unwrap();
    owner
        .clone()
        .read_space(caller.clone(), read)
        .await
        .unwrap()
}

fn resolve(entity_type_hint: u32) -> EntityVectorResolve {
    EntityVectorResolve::of(EntityResolveRequest {
        candidate_name: "Acme Corporation".into(),
        resolution_context: String::new(),
        entity_type_hint,
        allow_create: false,
        act_as: None,
    })
    .expect("a type-hinted resolve has an embedding tier")
}

#[test]
fn entity_vector_ports_store_admit_and_resolve_one_model_in_one_space() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let first = target(&fixture, fixture.first);
        let caller = subject_caller(&fixture, fixture.first);
        let sibling_caller = subject_caller(&fixture, fixture.sibling);
        encode(&fixture, &owner, &drain, 1, 2).await;
        assert!(owner
            .clone()
            .entity_vector_targets(limit())
            .await
            .unwrap()
            .is_empty());

        // A derivation that creates an entity marks the space.
        let derive = glommio::spawn_local(owner.clone().commit_derivations(
            first,
            vec![AssertionFixture::ORGANIZATION.load(&owner, first, fixture.memory(1)).await],
            brain_workers::workers::CommitGate::default(),
        ));
        let message = drain.recv_async().await.unwrap();
        deliver(message, &owner, Lsn(3));
        derive.await.unwrap();
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        assert!(terms_cover_records(&owner, key).await);
        assert_eq!(
            owner.clone().entity_vector_targets(limit()).await.unwrap(),
            [first]
        );
        assert!(!owner
            .clone()
            .holds_entity_vectors(caller.clone())
            .await
            .unwrap());

        let reads_before = owner.registry_sample().reads();
        let load = when_free(|| owner.clone().entity_embed_load(first, limit()))
            .await
            .unwrap();
        assert_eq!(owner.registry_sample().reads(), reads_before + 1);
        assert_eq!(load.namespace_name(), NAMESPACE);
        let [candidate] = load.candidates() else {
            panic!("one queued entity: {:?}", load.candidates());
        };
        assert_eq!(candidate.spelling(), "Acme Corporation");
        let entity = candidate.entity();
        let vectors = vec![EntityVector::new(
            entity,
            candidate.spelling().to_owned(),
            candidate.sealed_under(),
            Box::new(ENTITY_VECTOR),
        )];
        let store = {
            let owner = owner.clone();
            glommio::spawn_local(async move {
                when_free(|| {
                    owner
                        .clone()
                        .store_entity_vectors(first, MODEL, vectors.clone())
                })
                .await
            })
        };
        let message = drain.recv_async().await.unwrap();
        deliver(message, &owner, Lsn(4));
        assert_eq!(store.await.unwrap(), 1);
        assert!(
            terms_cover_records(&owner, key).await,
            "an entity vector commit keeps the term rows covering the records"
        );

        // The stored vector is in the generation's warm entity index.
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        assert_eq!(
            published.vectors().entity_state(),
            WarmState::Warming { rows: 1 }
        );
        drop(published);

        // A drained queue answers nothing and clears the hint.
        let load = when_free(|| owner.clone().entity_embed_load(first, limit()))
            .await
            .unwrap();
        assert!(load.candidates().is_empty());
        assert!(owner
            .clone()
            .entity_vector_targets(limit())
            .await
            .unwrap()
            .is_empty());
        assert!(owner
            .clone()
            .holds_entity_vectors(caller.clone())
            .await
            .unwrap());

        let ResponseBody::EntityGet(got) = read(
            &owner,
            &caller,
            RequestBody::EntityGet(EntityGetRequest {
                entity_id: entity.to_bytes(),
                act_as: None,
            }),
        )
        .await
        else {
            panic!("ENTITY_GET answers an entity");
        };
        let reads_before = owner.registry_sample().reads();
        let resolved = owner
            .clone()
            .resolve_entity_by_vector(
                caller.clone(),
                resolve(got.entity.entity_type_id),
                MODEL,
                Box::new(ENTITY_VECTOR),
            )
            .await
            .unwrap();
        assert_eq!(
            owner.registry_sample().reads(),
            reads_before + 1,
            "resolve_entity_by_vector"
        );
        // A cosine lists the stored entity as a candidate; it never binds it.
        assert_eq!(
            (resolved.outcome, resolved.tier, resolved.resolved_entity),
            (ResolutionOutcomeWire::Ambiguous, 3, [0; 16])
        );
        assert_eq!(resolved.candidate_ids, vec![entity.to_bytes()]);

        // Vectors of another embedding model never answer.
        let other = owner
            .clone()
            .resolve_entity_by_vector(
                caller.clone(),
                resolve(got.entity.entity_type_id),
                OTHER_MODEL,
                Box::new(ENTITY_VECTOR),
            )
            .await
            .unwrap();
        assert_eq!(other.outcome, ResolutionOutcomeWire::NotFound);

        // The sibling space holds no vector and resolves nothing.
        assert!(!owner
            .clone()
            .holds_entity_vectors(sibling_caller.clone())
            .await
            .unwrap());
        let sibling = owner
            .clone()
            .resolve_entity_by_vector(
                sibling_caller,
                resolve(got.entity.entity_type_id),
                MODEL,
                Box::new(ENTITY_VECTOR),
            )
            .await
            .unwrap();
        assert_eq!(sibling.outcome, ResolutionOutcomeWire::NotFound);
        owner.close().await;
    });
}

#[test]
fn worker_reads_count_one_acquisition_each() {
    use tracing::Instrument;

    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let first = target(&fixture, fixture.first);
        encode(&fixture, &owner, &drain, 1, 2).await;

        let reads_before = owner.registry_sample().reads();
        owner
            .clone()
            .derivation_inputs(first, limit())
            .await
            .unwrap();
        assert_eq!(
            owner.registry_sample().reads(),
            reads_before + 1,
            "derivation_inputs"
        );

        let derive = glommio::spawn_local(
            owner
                .clone()
                .commit_derivations(
                    first,
                    vec![
                        AssertionFixture::ORGANIZATION
                            .load(&owner, first, fixture.memory(1))
                            .await,
                    ],
                    brain_workers::workers::CommitGate::default(),
                )
                .in_current_span(),
        );
        let message = receive_append(&drain).await;
        deliver(message, &owner, Lsn(3));
        derive.await.unwrap();

        let reads_before = owner.registry_sample().reads();
        owner
            .clone()
            .consolidation_graph(first, limit())
            .await
            .unwrap();
        assert_eq!(
            owner.registry_sample().reads(),
            reads_before + 1,
            "consolidation_graph"
        );
        owner.close().await;
    });
}

#[test]
fn derivation_read_refused_at_permit_counts_nothing() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, _) = fixture.owner();
        let first = target(&fixture, fixture.first);
        let key = SlotKey::new(first.namespace(), first.space()).unwrap();
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        planning_builds_settled(&owner, key).await;
        owner.registry.refuse_next_reads_as_draining(2);

        let before = owner.registry_sample();
        let error = owner
            .clone()
            .derivation_inputs(first, limit())
            .await
            .unwrap_err();
        assert!(
            matches!(error, SpaceDerivationPortError::QueueFull { retry_after_ms } if retry_after_ms > 0),
            "{error:?}"
        );
        assert_eq!(
            format!("{:?}", owner.registry_sample()),
            format!("{before:?}")
        );
        drop(published);
        owner.close().await;
    });
}

async fn receive_append(drain: &flume::Receiver<WalAppendMessage>) -> WalAppendMessage {
    glommio::timer::timeout(Duration::from_secs(1), async {
        Ok(drain.recv_async().await.expect("WAL fixture sender closed"))
    })
    .await
    .expect("expected a WAL append within one second")
}

#[test]
fn entity_embed_load_settles_unnamed_batches() {
    use brain_core::EntityId;
    use brain_metadata::{entity_embed_queue, EmbedCandidate};
    use redb::TableDefinition;
    use tracing::Instrument;

    const QUEUE: TableDefinition<[u8; 16], u64> =
        TableDefinition::new("__space_entity_embed_queue");

    for (missing, settles) in [(4_u128, 4_u64), (9, 8)] {
        let fixture = Fixture::with_assertion_schema();
        run_on_shard(move || async move {
            let (owner, drain) = fixture.owner();
            let first = target(&fixture, fixture.first);
            let caller = subject_caller(&fixture, fixture.first);
            let intent = fixture.intent(fixture.first, &caller, 1, RequestId::from([1; 16]), 11);
            let encode = glommio::spawn_local(
                owner
                    .clone()
                    .persist_encode(caller, intent)
                    .in_current_span(),
            );
            deliver(receive_append(&drain).await, &owner, Lsn(2));
            encode.await.unwrap();

            let derive = glommio::spawn_local(
                owner
                    .clone()
                    .commit_derivations(
                        first,
                        vec![
                            AssertionFixture::ORGANIZATION
                                .load(&owner, first, fixture.memory(1))
                                .await,
                        ],
                        brain_workers::workers::CommitGate::default(),
                    )
                    .in_current_span(),
            );
            deliver(receive_append(&drain).await, &owner, Lsn(3));
            derive.await.unwrap();
            assert_eq!(
                owner.clone().entity_vector_targets(limit()).await.unwrap(),
                [first]
            );

            let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
            let published = owner
                .published(key, JobClass::Foreground, None)
                .await
                .unwrap();
            let queue = |limit| {
                let read = published.read().unwrap();
                read.records()
                    .with_scoped_snapshot(unavailable, |txn, _| {
                        entity_embed_queue(txn, read.keys(), limit).map_err(unavailable)
                    })
                    .unwrap()
            };
            let named = match queue(2).as_slice() {
                [EmbedCandidate::Embed(request)] => request.entity(),
                _ => panic!("expected one named entity in the fixture"),
            };
            let named_key = u128::from_be_bytes(named.to_bytes());
            let first_missing = named_key.checked_sub(missing).unwrap();
            let ids: Vec<_> = (first_missing..named_key)
                .map(|key| EntityId::from_bytes(key.to_be_bytes()))
                .collect();

            {
                let write = published.records().try_write(fixture.first).unwrap();
                write
                    .resident()
                    .commit_usage(published.placement(), unavailable, |txn| {
                        {
                            let mut table = txn.open_table(QUEUE).unwrap();
                            for id in &ids {
                                table.insert(id.to_bytes(), 1).unwrap();
                            }
                        }
                        txn.commit().unwrap();
                        Ok(())
                    })
                    .unwrap();
            }
            let seeded = queue(ids.len() + 1);
            assert_eq!(seeded.len(), ids.len() + 1);
            for (entry, expected) in seeded.iter().zip(&ids) {
                assert!(matches!(entry, EmbedCandidate::Unnamed(id) if id == expected));
            }
            assert!(
                matches!(seeded.last(), Some(EmbedCandidate::Embed(request)) if request.entity() == named)
            );

            let load = {
                let owner = owner.clone();
                glommio::spawn_local(
                    async move {
                        when_free(|| owner.clone().entity_embed_load(first, NonZeroUsize::MIN))
                            .await
                    }
                    .in_current_span(),
                )
            };
            for lsn in 4..4 + settles {
                let message = receive_append(&drain).await;
                let [record] = message.records.as_slice() else {
                    panic!("expected one settle record per queue read");
                };
                assert_eq!(record.kind, WalRecordKind::SpaceEntityVectors);
                deliver(message, &owner, Lsn(lsn));
            }
            let load = glommio::timer::timeout(Duration::from_secs(1), async { Ok(load.await) })
                .await
                .expect("loader did not answer after the expected settles")
                .unwrap();
            assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));

            if missing == 4 {
                let [candidate] = load.candidates() else {
                    panic!("expected the named candidate on the fifth queue read");
                };
                assert_eq!(candidate.entity(), named);
                assert_eq!(candidate.spelling(), "Acme Corporation");
            } else {
                assert!(load.candidates().is_empty());
                assert_eq!(
                    owner.clone().entity_vector_targets(limit()).await.unwrap(),
                    [first]
                );
                assert!(
                    matches!(queue(1).as_slice(), [EmbedCandidate::Unnamed(id)] if *id == ids[8])
                );
            }
            drop(published);
            owner.close().await;
        });
    }
}
