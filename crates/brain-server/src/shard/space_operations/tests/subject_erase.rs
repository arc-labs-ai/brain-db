//! Subject erasure on an exact space: one synced record destroys the
//! subject's keys in the generation, then its memories are hard-forgotten,
//! and the published read keys keep no ring of it. A legal hold refuses the
//! erasure whole, and no other subject, space or generation changes.

use brain_core::VECTOR_DIM;
use brain_core::{EntityId, ExtractorId, Relation, RelationId, RelationTypeId};
use brain_metadata::legal_hold::{legal_hold_set, HoldScope};
use brain_metadata::space_stats::GraphRowTable;
use brain_metadata::tables::entity_mention::{SubjectDataKeys, SubjectKeyState};
use brain_metadata::tables::entity_mention::{
    RELATIONS_BY_SUBJECT_TABLE, SUBJECTS_BY_RELATION_TABLE,
};
use brain_metadata::tables::relation::{
    metadata_from_relation, RelationAttribution, RELATION_METADATA_TABLE,
};
use brain_metadata::{
    work_pending_list, AutoEdgePolicy, LinkStageOutcome, ReportedStage, RowScope, SpaceLinkPolicy,
    SpaceSettlement, SpaceWork,
};
use brain_ops::AdminRestoreOutcome;
use brain_planner::executor::{with_vector_snapshot, SpaceVectorsError, WarmState};
use brain_protocol::{ForgetMode, ForgetRequest, RequestBody, ResponseBody};
use brain_storage::wal::payload::{SpaceSubjectErasePayload, MAX_SPACE_SUBJECT_ERASE_LIMIT};
use brain_workers::workers::space_entity_index::EntityVector;
use brain_workers::workers::space_link::LinkCommit;
use brain_workers::workers::SpaceDerivationPortError;
use brain_workers::SpaceLinkProposal;
use redb::ReadableTable;
use redb::{ReadableTableMetadata, TableHandle};
use tracing::Instrument;

use super::super::erasure::{SpaceSubjectEraseOutcome, SpaceSubjectErasure};
use super::derivation::{encode, target};
use super::*;

const ALICE: SubjectId = SubjectId::from_bytes([0x41; 16]);
const BOB: SubjectId = SubjectId::from_bytes([0x42; 16]);

/// ENCODE memory `slot` into `identity` as `subject`, committed at `lsn`.
async fn encode_as(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    identity: SpaceIdentity,
    subject: Option<SubjectId>,
    slot: u64,
    lsn: u64,
) -> RequestCaller {
    let caller = fixture.caller(identity, subject);
    let request = RequestId::from([slot as u8; 16]);
    let intent = fixture.intent(identity, &caller, slot, request, slot as u8);
    let task = glommio::spawn_local(owner.clone().persist_encode(caller.clone(), intent));
    let message = drain.recv_async().await.unwrap();
    expect_payload(&message, identity);
    deliver(message, owner, Lsn(lsn));
    task.await.unwrap();
    caller
}

async fn inspect(
    owner: &Arc<SpaceOperations>,
    caller: &RequestCaller,
    memory: MemoryId,
) -> Result<String, OpError> {
    owner
        .clone()
        .inspect(
            caller.clone(),
            MemoryInspectRequest {
                limit: None,
                cursors: Default::default(),
                trace: false,
                memory_id: memory.raw(),
                section_limit: None,
                as_of: None,
                include: Vec::new(),
                act_as: None,
            },
        )
        .await
        .map(|inspected| inspected.text)
}

/// Erase `subject` from `identity`'s space, committing its record at `lsn`.
pub async fn erase(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    identity: SpaceIdentity,
    subject: SubjectId,
    lsn: u64,
) -> SpaceSubjectErasure {
    let request = RequestId::from([lsn as u8; 16]);
    let task = glommio::spawn_local(owner.clone().erase_space_subject(
        fixture.namespace,
        identity.space(),
        subject,
        request,
    ));
    finish_erase_wal(fixture, owner, drain, identity, subject, lsn).await;
    erase_answer(task.await.unwrap(), identity)
}

/// Apply just the sweep in fixtures that hold a pre-erasure reader open.
pub async fn sweep(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    identity: SpaceIdentity,
    subject: SubjectId,
    lsn: u64,
) -> SpaceSubjectErasure {
    let request = RequestId::from([lsn as u8; 16]);
    let task = glommio::spawn_local({
        let owner = Arc::clone(owner);
        let namespace = fixture.namespace;
        async move {
            owner
                .sweep_space_subject(namespace, identity.space(), subject, request)
                .await
        }
    });
    finish_erase_wal(fixture, owner, drain, identity, subject, lsn).await;
    erase_answer(task.await.unwrap(), identity)
}

fn erase_answer(outcome: SpaceSubjectEraseOutcome, identity: SpaceIdentity) -> SpaceSubjectErasure {
    let SpaceSubjectEraseOutcome::Erased(erasure) = outcome else {
        panic!("a held space answers its erasure");
    };
    assert_eq!(erasure.identity(), identity);
    erasure
}

pub async fn finish_erase_wal(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    identity: SpaceIdentity,
    subject: SubjectId,
    lsn: u64,
) {
    let request = RequestId::from([lsn as u8; 16]);
    let message = drain.recv_async().await.unwrap();
    let [record] = message.records.as_slice() else {
        panic!("a subject erasure issues one WAL record");
    };
    assert_eq!(record.kind, WalRecordKind::SpaceSubjectErase);
    let payload = SpaceSubjectErasePayload::from_wal_record(record).unwrap();
    assert_eq!(payload.identity(), identity);
    assert_eq!(payload.local_namespace(), fixture.namespace);
    assert_eq!(payload.subject(), subject);
    assert_eq!(payload.request_id(), request);
    assert_eq!(payload.limit(), MAX_SPACE_SUBJECT_ERASE_LIMIT);
    deliver(message, owner, Lsn(lsn));
}

/// The published read keys of `identity`'s space, as every reader holds them.
async fn published_keys(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    identity: SpaceIdentity,
) -> SlotRead {
    let key = SlotKey::new(fixture.namespace, identity.space()).unwrap();
    owner
        .published(key, JobClass::Foreground, None)
        .await
        .unwrap()
        .read()
        .unwrap()
}

#[test]
fn subject_erase_destroys_keys_forgets_memories_and_drops_the_cached_ring() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let (first, sibling) = (fixture.first, fixture.sibling);
        let alice = encode_as(&fixture, &owner, &drain, first, Some(ALICE), 1, 1).await;
        encode_as(&fixture, &owner, &drain, first, Some(ALICE), 2, 2).await;
        let bob = encode_as(&fixture, &owner, &drain, first, Some(BOB), 3, 3).await;
        let tenant = encode_as(&fixture, &owner, &drain, first, None, 4, 4).await;
        let alice_sibling = encode_as(&fixture, &owner, &drain, sibling, Some(ALICE), 5, 5).await;

        // A reader opens Alice's memory: her ring is now cached.
        assert_eq!(
            inspect(&owner, &alice, fixture.memory(1)).await.unwrap(),
            TEXT
        );
        let before = published_keys(&fixture, &owner, first).await;
        assert!(before.keys().holds_subject(ALICE));
        drop(before);

        let erasure = erase(&fixture, &owner, &drain, first, ALICE, 6).await;
        assert!(erasure.key_was_live());
        assert_eq!(erasure.memories(), 2);
        assert_eq!(erasure.steps(), 1);
        // No derivation ran: no edge, mention or entity names Alice.
        assert_eq!(erasure.edges_unlinked(), 0);
        assert_eq!(erasure.mentions_removed(), 0);
        assert_eq!(erasure.entities_orphaned(), 0);

        let after = published_keys(&fixture, &owner, first).await;
        assert!(!after.keys().holds_subject(ALICE));
        assert_eq!(
            after.keys().subject_key_state(ALICE),
            SubjectKeyState::Erased
        );
        assert!(after.keys().holds_subject(BOB));
        drop(after);
        for slot in [1, 2] {
            assert!(inspect(&owner, &alice, fixture.memory(slot)).await.is_err());
        }
        assert_eq!(
            inspect(&owner, &bob, fixture.memory(3)).await.unwrap(),
            TEXT
        );
        assert_eq!(
            inspect(&owner, &tenant, fixture.memory(4)).await.unwrap(),
            TEXT
        );
        // The sibling space's generation keeps its own key for Alice.
        assert_eq!(
            inspect(&owner, &alice_sibling, fixture.memory(5))
                .await
                .unwrap(),
            TEXT
        );
        let sibling_keys = published_keys(&fixture, &owner, sibling).await;
        assert_eq!(
            sibling_keys.keys().subject_key_state(ALICE),
            SubjectKeyState::Live
        );
        drop(sibling_keys);

        let repeat = erase(&fixture, &owner, &drain, first, ALICE, 7).await;
        assert!(!repeat.key_was_live());
        assert_eq!(repeat.memories(), 0);
        assert_eq!(repeat.wrappings(), 0);
        assert!(drain.try_recv().is_err());
        owner.close().await;

        fixture.stored(first, |operation, keys, binding| {
            assert!(keys.replay_payload_key(binding, Some(ALICE)).is_err());
            assert!(keys.replay_payload_key(binding, Some(BOB)).is_ok());
            for slot in [1, 2] {
                assert!(operation
                    .memory_get(fixture.memory(slot))
                    .unwrap()
                    .is_none());
            }
            assert!(operation
                .memory_get(fixture.memory(3))
                .unwrap()
                .unwrap()
                .is_active());
        });
        fixture.stored(sibling, |_, keys, binding| {
            assert!(keys.replay_payload_key(binding, Some(ALICE)).is_ok());
        });
    });
}

#[test]
fn subject_erase_under_legal_hold_is_refused_whole() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let first = fixture.first;
        let bob = encode_as(&fixture, &owner, &drain, first, Some(BOB), 1, 1).await;
        let control = fixture.stores.get(fixture.namespace).unwrap();
        let txn = control.write_txn().unwrap();
        assert!(legal_hold_set(
            &txn,
            fixture.paths.uuid(),
            RowScope::new(fixture.namespace, first.space()),
            HoldScope::Subject(BOB),
            "ops",
            "litigation",
            1,
        )
        .unwrap());
        txn.commit().unwrap();

        let refused = owner
            .clone()
            .erase_space_subject(
                fixture.namespace,
                first.space(),
                BOB,
                RequestId::from([0xB0; 16]),
            )
            .await;
        assert!(matches!(refused, Err(OpError::Conflict(_))), "{refused:?}");
        assert!(drain.try_recv().is_err());
        assert_eq!(
            inspect(&owner, &bob, fixture.memory(1)).await.unwrap(),
            TEXT
        );
        let keys = published_keys(&fixture, &owner, first).await;
        assert_eq!(keys.keys().subject_key_state(BOB), SubjectKeyState::Live);
        drop(keys);

        // The hold names Bob only: Alice in the same space is erased.
        let erasure = erase(&fixture, &owner, &drain, first, ALICE, 2).await;
        assert_eq!(erasure.memories(), 0);
        owner.close().await;
    });
}

#[test]
fn subject_erase_refuses_missing_reverse_attribution_before_append() {
    assert_forward_only_refused(false);
}

#[test]
fn subject_erase_refuses_empty_reverse_attribution_before_append() {
    assert_forward_only_refused(true);
}

fn assert_forward_only_refused(empty_reverse: bool) {
    let fixture = Fixture::new();
    let identity = fixture.first;
    let path = fixture.frame_paths(identity).records().to_path_buf();
    let scope = RowScope::new(fixture.namespace, identity.space());
    let id = RelationId::from([9; 16]);
    let attribution = (
        scope.namespace_id,
        scope.space_id_bytes,
        BOB.to_bytes(),
        id.to_bytes(),
    );
    let relation = Relation::new_root(
        id,
        RelationTypeId::from(1),
        EntityId::from_bytes([5; 16]),
        EntityId::from_bytes([6; 16]),
        1.0,
        vec![fixture.memory(1)],
        ExtractorId::from(0),
        1,
        true,
    );
    let row = metadata_from_relation(&relation, scope, &RelationAttribution::Unattributed).unwrap();
    {
        let db = MetadataDb::open(&path).unwrap();
        let txn = db.write_txn().unwrap();
        txn.open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .put_graph_row(&txn, &id.to_bytes(), &row)
            .unwrap();
        txn.open_table(RELATIONS_BY_SUBJECT_TABLE)
            .unwrap()
            .insert(attribution, ())
            .unwrap();
        txn.open_table(SUBJECTS_BY_RELATION_TABLE).unwrap();
        assert!(txn.delete_table(SUBJECTS_BY_RELATION_TABLE).unwrap());
        if empty_reverse {
            txn.open_table(SUBJECTS_BY_RELATION_TABLE).unwrap();
        }
        txn.commit().unwrap();
    }
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let caller = encode_as(&fixture, &owner, &drain, identity, Some(BOB), 1, 1).await;
        let refusal = futures_lite::future::race(
            owner.clone().erase_space_subject(
                fixture.namespace,
                identity.space(),
                BOB,
                RequestId::from([0xB0; 16]),
            ),
            async {
                let message = drain.recv_async().await.unwrap();
                panic!(
                    "incompatible attribution staged {} WAL records",
                    message.records.len()
                );
            },
        )
        .await;
        assert!(
            matches!(&refusal,
                Err(OpError::NamespaceStorageUnavailable { detail })
                    if detail.contains(SUBJECTS_BY_RELATION_TABLE.name())
            ),
            "{refusal:?}"
        );
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        assert!(!entity_vectors_marked(&fixture, identity));
        assert_eq!(
            inspect(&owner, &caller, fixture.memory(1)).await.unwrap(),
            TEXT
        );
        let keys = published_keys(&fixture, &owner, identity).await;
        assert_eq!(keys.keys().subject_key_state(BOB), SubjectKeyState::Live);
        drop(keys);
        owner.close().await;
        let db = MetadataDb::open(&path).unwrap();
        let txn = db.read_txn().unwrap();
        assert!(txn
            .open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .get(id.to_bytes())
            .unwrap()
            .is_some());
        assert!(txn
            .open_table(RELATIONS_BY_SUBJECT_TABLE)
            .unwrap()
            .get(attribution)
            .unwrap()
            .is_some());

        match txn.open_table(SUBJECTS_BY_RELATION_TABLE) {
            Ok(reverse) => {
                assert!(empty_reverse);
                assert!(reverse.is_empty().unwrap());
            }
            Err(redb::TableError::TableDoesNotExist(name)) => {
                assert!(!empty_reverse);
                assert_eq!(name, SUBJECTS_BY_RELATION_TABLE.name());
            }
            Err(error) => panic!("opening reverse attribution: {error}"),
        }
    });
}

#[test]
fn subject_erase_refuses_the_knowledge_base_and_answers_an_unheld_space_not_found() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let refused = owner
            .clone()
            .erase_space_subject(
                fixture.namespace,
                fixture.first.space(),
                SubjectId::KNOWLEDGE_BASE,
                RequestId::from([0xC0; 16]),
            )
            .await;
        assert!(
            matches!(refused, Err(OpError::InvalidRequest(_))),
            "{refused:?}"
        );
        let absent = owner
            .clone()
            .erase_space_subject(
                fixture.namespace,
                SpaceId::from([9; 16]),
                ALICE,
                RequestId::from([0xC1; 16]),
            )
            .await
            .unwrap();
        assert_eq!(absent, SpaceSubjectEraseOutcome::NotFound);
        assert!(drain.try_recv().is_err());
        owner.close().await;
    });
}

#[test]
fn warm_memory_index_drops_forgotten_and_erased_rows() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let first = fixture.first;
        encode_as(&fixture, &owner, &drain, first, Some(ALICE), 1, 1).await;
        encode_as(&fixture, &owner, &drain, first, Some(BOB), 2, 2).await;

        let unindexed = fixture.memory(3);
        let request = RequestId::from([3; 16]);
        let tenant = fixture.caller(first, None);
        let write = Write::single(
            WriteId::from_request(request, first.space()),
            first.space(),
            Phase::UpsertMemory {
                source_context: None,
                id: unindexed,
                text: TEXT.into(),
                vector: Some(Box::new([0.0; VECTOR_DIM])),
                kind: MemoryKind::Episodic,
                salience: Salience::default(),
                session_id: SessionId::NONE,
                subject: MemorySubject::for_scope(fixture.namespace, first.space(), None).unwrap(),
                tier: tenant.trust_tier(),
                ingested_at: 100,
                arena_slot: 3,
                embedding_model_fp: [1; 16],
                content_hash: None,
                deduplicate: false,
            },
        )
        .with_namespace(fixture.namespace)
        .with_request_hash([3; 32]);
        let intent =
            SpaceEncodeIntent::new(first, fixture.stores.catalog(), request, write).unwrap();
        let encode = glommio::spawn_local(owner.clone().persist_encode(tenant, intent));
        let message = drain.recv_async().await.unwrap();
        expect_payload(&message, first);
        deliver(message, &owner, Lsn(3));
        encode.await.unwrap();

        let key = SlotKey::new(fixture.namespace, first.space()).unwrap();
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        let read = published.read().unwrap();
        let vectors = Arc::clone(published.vectors());
        drop(published);
        let span = tracing::Span::current();
        let warming = Arc::clone(&vectors);
        brain_blocking::spawn(move || {
            span.in_scope(|| {
                let revision = warming.memory_revision().unwrap();
                with_vector_snapshot(read.records(), read.keys(), |snapshot| {
                    warming.warm_memories(snapshot, &revision)?;
                    Ok::<_, SpaceVectorsError>(())
                })
            })
        })
        .await
        .unwrap();
        assert_eq!(vectors.memory_state(), WarmState::Warm { rows: 2 });

        for (memory, subject, lsn) in [(fixture.memory(1), Some(ALICE), 4), (unindexed, None, 5)] {
            let caller = RequestCaller::from_scope(
                first.space(),
                [7; 16],
                [8; 16],
                NAMESPACE.into(),
                brain_metadata::api_keys::bits::FULL,
            )
            .delegated(subject);
            let body = RequestBody::Forget(ForgetRequest {
                memory_id: memory.raw(),
                mode: ForgetMode::Soft,
                txn_id: None,
                act_as: None,
            });
            let operation = brain_ops::NativeSingleOperation::prepare(
                &caller
                    .clone()
                    .with_operation_key(*uuid::Uuid::now_v7().as_bytes()),
                body,
            )
            .unwrap();
            let forget = glommio::spawn_local(owner.clone().single_operation(caller, operation));
            let message = drain.recv_async().await.unwrap();
            let [record] = message.records.as_slice() else {
                panic!("a FORGET appends one WAL record");
            };
            assert_eq!(record.kind, WalRecordKind::SpaceTransaction);
            deliver(message, &owner, Lsn(lsn));
            let ResponseBody::Forget(response) = forget.await.unwrap() else {
                panic!("a FORGET answers with its receipt");
            };
            assert_eq!(response.memory_id, memory.raw());
            assert!(!response.was_already_forgotten);
            assert_eq!(vectors.memory_state(), WarmState::Warm { rows: 1 });
        }

        let erasure = erase(&fixture, &owner, &drain, first, BOB, 6).await;
        assert_eq!(erasure.memories(), 1);
        assert_eq!(vectors.memory_state(), WarmState::Warm { rows: 0 });
        owner.close().await;
    });
}

#[test]
fn warm_memory_index_retirement_before_link_wal() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let first = fixture.first;
        let target = target(&fixture, first);
        let (one, two) = (fixture.memory(1), fixture.memory(2));
        encode_as(&fixture, &owner, &drain, first, Some(ALICE), 1, 1).await;
        encode_as(&fixture, &owner, &drain, first, Some(BOB), 2, 2).await;
        let policy = SpaceLinkPolicy::new(Some(AutoEdgePolicy::new(3).unwrap()), None);

        let SpaceLinkProposal::Planned(stale) = owner
            .clone()
            .propose_links(target, vec![one, two], policy)
            .await
            .unwrap()
        else {
            panic!("two rows should warm and plan in one proposal");
        };
        let key = SlotKey::new(fixture.namespace, first.space()).unwrap();
        let vectors = Arc::clone(
            owner
                .published(key, JobClass::Foreground, None)
                .await
                .unwrap()
                .vectors(),
        );
        assert_eq!(vectors.memory_state(), WarmState::Warm { rows: 2 });

        let erasure = erase(&fixture, &owner, &drain, first, BOB, 3).await;
        assert_eq!(erasure.memories(), 1);
        assert_eq!(vectors.memory_state(), WarmState::Warm { rows: 1 });

        let answer = futures_lite::future::race(
            when_free(|| owner.clone().commit_link_proposal(target, stale.clone())),
            async {
                let message = drain.recv_async().await.unwrap();
                panic!(
                    "a stale proposal staged {} WAL records",
                    message.records.len()
                );
            },
        )
        .await
        .unwrap();
        assert!(matches!(answer, LinkCommit::Retry));
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        assert_eq!(vectors.memory_state(), WarmState::Warm { rows: 1 });
        assert_eq!(
            owner
                .clone()
                .link_sources(target, NonZeroUsize::new(16).unwrap())
                .await
                .unwrap(),
            [one]
        );
        owner.close().await;
    });
}

#[test]
fn warm_memory_index_readmits_a_restored_row() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let first = fixture.first;
        let target = target(&fixture, first);
        let (one, two) = (fixture.memory(1), fixture.memory(2));
        encode_as(&fixture, &owner, &drain, first, Some(ALICE), 1, 1).await;
        encode_as(&fixture, &owner, &drain, first, Some(ALICE), 2, 2).await;
        let key = SlotKey::new(fixture.namespace, first.space()).unwrap();
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        let vectors = Arc::clone(published.vectors());
        drop(published);

        let pending = read_settlement(&owner, key).await;
        assert_eq!(pending.counts(ReportedStage::AutoEdges).pending(), 2);
        assert_eq!(pending.counts(ReportedStage::TemporalEdges).pending(), 2);

        link_pass(&owner, &drain, target, &[one, two], 3).await;
        assert_eq!(vectors.memory_state(), WarmState::Warm { rows: 2 });
        let linked = read_settlement(&owner, key).await;
        assert_eq!(linked.counts(ReportedStage::AutoEdges).pending(), 0);
        assert_eq!(linked.counts(ReportedStage::TemporalEdges).pending(), 0);

        forget_for_linking(&owner, &drain, first, one, 4).await;
        assert_eq!(vectors.memory_state(), WarmState::Warm { rows: 1 });

        restore_for_linking(&owner, &drain, first, one, 5).await;
        assert_eq!(vectors.memory_state(), WarmState::Warm { rows: 1 });
        let restored = read_settlement(&owner, key).await;
        assert_eq!(restored.counts(ReportedStage::AutoEdges).pending(), 0);
        assert_eq!(restored.counts(ReportedStage::TemporalEdges).pending(), 0);
        // The forget and the restore each append one memory-history notice;
        // neither reopens a link stage.
        assert_eq!(restored.event_tail(), linked.event_tail() + 2);

        link_pass(&owner, &drain, target, &[one], 6).await;
        assert_eq!(vectors.memory_state(), WarmState::Warm { rows: 2 });
        let relinked = read_settlement(&owner, key).await;
        assert_eq!(relinked.counts(ReportedStage::AutoEdges).pending(), 0);
        assert_eq!(relinked.counts(ReportedStage::TemporalEdges).pending(), 0);
        assert_eq!(relinked.accepted_write_lsn(), linked.accepted_write_lsn());
        assert_eq!(relinked.settled_through_lsn(), linked.settled_through_lsn());
        assert_eq!(relinked.event_tail(), restored.event_tail());

        encode_as(&fixture, &owner, &drain, first, Some(ALICE), 3, 7).await;
        let next_write = read_settlement(&owner, key).await;
        assert_eq!(next_write.accepted_write_lsn(), 7);
        assert_eq!(next_write.counts(ReportedStage::AutoEdges).pending(), 1);
        assert_eq!(next_write.counts(ReportedStage::TemporalEdges).pending(), 1);
        owner.close().await;
    });
}

async fn read_settlement(owner: &Arc<SpaceOperations>, key: SlotKey) -> SpaceSettlement {
    let read = owner
        .published(key, JobClass::Foreground, None)
        .await
        .unwrap()
        .read()
        .unwrap();
    brain_blocking::spawn(move || {
        read.records().with_scoped_snapshot(unavailable, |txn, _| {
            brain_metadata::read_status(txn).map_err(unavailable)
        })
    })
    .await
    .unwrap()
}

#[test]
fn warm_memory_index_restore_stales_an_older_proposal() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let first = fixture.first;
        let target = target(&fixture, first);
        let (one, two, three) = (fixture.memory(1), fixture.memory(2), fixture.memory(3));
        encode_as(&fixture, &owner, &drain, first, Some(ALICE), 1, 1).await;
        encode_as(&fixture, &owner, &drain, first, Some(ALICE), 2, 2).await;
        encode_as(&fixture, &owner, &drain, first, Some(ALICE), 3, 3).await;
        let policy = SpaceLinkPolicy::new(Some(AutoEdgePolicy::new(3).unwrap()), None);
        let key = SlotKey::new(fixture.namespace, first.space()).unwrap();
        let vectors = Arc::clone(
            owner
                .published(key, JobClass::Foreground, None)
                .await
                .unwrap()
                .vectors(),
        );

        forget_for_linking(&owner, &drain, first, one, 4).await;
        let SpaceLinkProposal::Planned(stale) = owner
            .clone()
            .propose_links(target, vec![two, three], policy)
            .await
            .unwrap()
        else {
            panic!("the two remaining rows should produce a proposal");
        };
        assert_eq!(vectors.memory_state(), WarmState::Warm { rows: 2 });
        restore_for_linking(&owner, &drain, first, one, 5).await;

        let answer = futures_lite::future::race(
            when_free(|| owner.clone().commit_link_proposal(target, stale.clone())),
            async {
                let message = drain.recv_async().await.unwrap();
                panic!(
                    "a stale proposal staged {} WAL records",
                    message.records.len()
                );
            },
        )
        .await
        .unwrap();
        assert!(matches!(answer, LinkCommit::Retry));
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        assert_eq!(vectors.memory_state(), WarmState::Warm { rows: 2 });

        let limit = NonZeroUsize::new(16).unwrap();
        let sources = owner.clone().link_sources(target, limit).await.unwrap();
        assert_eq!(sources.len(), 3);
        assert!(sources.contains(&one));
        link_pass(&owner, &drain, target, &sources, 6).await;
        assert_eq!(vectors.memory_state(), WarmState::Warm { rows: 3 });
        owner.close().await;
    });
}

async fn forget_for_linking(
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    first: SpaceIdentity,
    memory: MemoryId,
    lsn: u64,
) {
    let caller = RequestCaller::from_scope(
        first.space(),
        [7; 16],
        [8; 16],
        NAMESPACE.into(),
        brain_metadata::api_keys::bits::FULL,
    )
    .delegated(Some(ALICE));
    let request = RequestBody::Forget(ForgetRequest {
        memory_id: memory.raw(),
        mode: ForgetMode::Soft,
        txn_id: None,
        act_as: None,
    });
    let operation = brain_ops::NativeSingleOperation::prepare(
        &caller
            .clone()
            .with_operation_key(*uuid::Uuid::now_v7().as_bytes()),
        request,
    )
    .unwrap();
    let forget = glommio::spawn_local(
        owner
            .clone()
            .single_operation(caller, operation)
            .in_current_span(),
    );
    deliver(drain.recv_async().await.unwrap(), owner, Lsn(lsn));
    let ResponseBody::Forget(response) = forget.await.unwrap() else {
        panic!("a FORGET answers with its receipt");
    };
    assert!(!response.was_already_forgotten);
}

async fn restore_for_linking(
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    first: SpaceIdentity,
    memory: MemoryId,
    lsn: u64,
) {
    let restore = glommio::spawn_local(
        owner
            .clone()
            .restore_memory(NAMESPACE.into(), first.space(), memory)
            .in_current_span(),
    );
    deliver(drain.recv_async().await.unwrap(), owner, Lsn(lsn));
    assert_eq!(restore.await.unwrap(), AdminRestoreOutcome::Restored);
}

async fn link_pass(
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    target: SpaceDerivationTarget,
    expected: &[MemoryId],
    lsn: u64,
) {
    let limit = NonZeroUsize::new(16).unwrap();
    let sources = owner.clone().link_sources(target, limit).await.unwrap();
    assert_eq!(sources, expected);
    let policy = SpaceLinkPolicy::new(Some(AutoEdgePolicy::new(3).unwrap()), None);
    let SpaceLinkProposal::Planned(batch) = owner
        .clone()
        .propose_links(target, sources, policy)
        .await
        .unwrap()
    else {
        panic!("the small memory index should be warm in one pass");
    };
    for source in batch.batch().sources() {
        assert_eq!(source.auto(), LinkStageOutcome::Linked);
    }
    let commit = {
        let owner = owner.clone();
        glommio::spawn_local(
            async move {
                when_free(|| owner.clone().commit_link_proposal(target, batch.clone())).await
            }
            .in_current_span(),
        )
    };
    deliver(drain.recv_async().await.unwrap(), owner, Lsn(lsn));
    let LinkCommit::Committed(applied) = commit.await.unwrap() else {
        panic!("the revision stayed current");
    };
    assert_eq!(
        applied
            .settlements()
            .iter()
            .map(|source| source.source())
            .collect::<Vec<_>>(),
        expected
    );
    assert!(owner
        .clone()
        .link_sources(target, limit)
        .await
        .unwrap()
        .is_empty());
}

/// Whether `identity`'s space holds a durable entity-vector hint.
fn entity_vectors_marked(fixture: &Fixture, identity: SpaceIdentity) -> bool {
    let control = fixture.stores.get(fixture.namespace).unwrap();
    let txn = control.read_txn().unwrap();
    work_pending_list(&txn, Some(SpaceWork::EntityVectors), None, 16)
        .unwrap()
        .iter()
        .any(|(space, _)| *space == identity.space())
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

#[test]
fn subject_erase_marks_entity_vectors_before_its_record_and_drops_the_warm_vector() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let first = target(&fixture, fixture.first);
        let limit = NonZeroUsize::new(16).unwrap();
        // Memory 1 is the only mention of its derived entity.
        encode(&fixture, &owner, &drain, 1, 2).await;
        let derive = glommio::spawn_local(owner.clone().commit_derivations(
            first,
            vec![AssertionFixture::ORGANIZATION.load(&owner, first, fixture.memory(1)).await],
            brain_workers::workers::CommitGate::default(),
        ));
        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(3));
        derive.await.unwrap();
        let load = when_free(|| owner.clone().entity_embed_load(first, limit))
            .await
            .unwrap();
        let [candidate] = load.candidates() else {
            panic!("one queued entity: {:?}", load.candidates());
        };
        let vectors = vec![EntityVector::new(
            candidate.entity(),
            candidate.spelling().to_owned(),
            candidate.sealed_under(),
            Box::new([0.5; VECTOR_DIM]),
        )];
        let store = {
            let owner = owner.clone();
            glommio::spawn_local(async move {
                when_free(|| {
                    owner
                        .clone()
                        .store_entity_vectors(first, [0x3C; 16], vectors.clone())
                })
                .await
            })
        };
        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(4));
        assert_eq!(store.await.unwrap(), 1);
        // The drained queue clears the hint.
        let load = when_free(|| owner.clone().entity_embed_load(first, limit))
            .await
            .unwrap();
        assert!(load.candidates().is_empty());
        assert!(!entity_vectors_marked(&fixture, fixture.first));
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        assert_eq!(
            published.vectors().entity_state(),
            WarmState::Warming { rows: 1 }
        );
        drop(published);

        let subject = SubjectId::from_bytes([9; 16]);
        let task = glommio::spawn_local(owner.clone().erase_space_subject(
            fixture.namespace,
            fixture.first.space(),
            subject,
            RequestId::from([0xE0; 16]),
        ));
        let message = drain.recv_async().await.unwrap();
        assert!(
            entity_vectors_marked(&fixture, fixture.first),
            "the space is marked before the erasure's record reaches the WAL"
        );
        assert!(!entity_vectors_marked(&fixture, fixture.sibling));
        deliver(message, &owner, Lsn(5));
        let SpaceSubjectEraseOutcome::Erased(erasure) = task.await.unwrap() else {
            panic!("a held space answers its erasure");
        };
        assert_eq!(erasure.memories(), 1);
        assert_eq!(erasure.entities_orphaned(), 1);

        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        assert_eq!(
            published.vectors().entity_state(),
            WarmState::Warming { rows: 0 },
            "the erased entity's vector leaves the warm index"
        );
        drop(published);
        owner.close().await;
    });
}
