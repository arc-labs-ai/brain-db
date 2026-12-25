use super::*;

fn caller() -> RequestCaller {
    RequestCaller::from_scope(
        SpaceId::from([7u8; 16]),
        [0u8; 16],
        [0u8; 16],
        String::new(),
        brain_metadata::api_keys::bits::FULL,
    )
}

fn forget(memory_id: u128, txn_id: Option<[u8; 16]>) -> RequestBody {
    RequestBody::Forget(ForgetRequest {
        memory_id,
        mode: ForgetMode::Soft,
        txn_id,
        act_as: None,
    })
}

fn link(source: u128, target: u128) -> RequestBody {
    RequestBody::Link(LinkRequest {
        source,
        target,
        kind: EdgeKindWire::Supports,
        weight: 0.5,
        txn_id: None,
        act_as: None,
    })
}

#[test]
fn transaction_id_depends_only_on_the_request_id() {
    let first =
        NativeSingleOperation::prepare(&caller().with_operation_key([3; 16]), forget(9, None))
            .unwrap();
    let same_request =
        NativeSingleOperation::prepare(&caller().with_operation_key([3; 16]), link(1, 2)).unwrap();
    let other_request =
        NativeSingleOperation::prepare(&caller().with_operation_key([4; 16]), forget(9, None))
            .unwrap();
    assert_eq!(first.transaction_id(), same_request.transaction_id());
    assert_ne!(first.transaction_id(), other_request.transaction_id());
    assert_ne!(first.transaction_id().0.as_bytes(), &[3; 16]);
    assert!(!first.transaction_id().0.is_nil());
}

#[test]
fn prepare_refuses_transactions_missing_request_ids_and_bad_links() {
    for (key, body) in [
        ([3; 16], forget(9, Some([2; 16]))),
        ([0; 16], forget(9, None)),
        ([3; 16], link(5, 5)),
    ] {
        let error =
            NativeSingleOperation::prepare(&caller().with_operation_key(key), body).unwrap_err();
        assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");
    }
}

#[test]
fn prepare_requires_the_forget_permission() {
    let caller = RequestCaller::from_scope(
        SpaceId::from([7u8; 16]),
        [0u8; 16],
        [0u8; 16],
        String::new(),
        brain_metadata::api_keys::bits::RECALL,
    );
    let error =
        NativeSingleOperation::prepare(&caller.with_operation_key([3; 16]), forget(9, None))
            .unwrap_err();
    assert!(matches!(error, OpError::Unauthorized(_)), "{error:?}");
}

#[test]
fn a_member_carries_the_request_identity_and_its_stamp() {
    let operation =
        NativeSingleOperation::prepare(&caller().with_operation_key([3; 16]), forget(9, None))
            .unwrap();
    let member = operation.member_at(42);
    let TxnBufferOperation::Forget(forget) = member.operation() else {
        panic!("a FORGET commits a FORGET member");
    };
    assert_eq!(forget.request_id, [3; 16]);
    assert_eq!(forget.created_at_unix_nanos, 42);
    assert_eq!(forget.space_id, SpaceId::from([7u8; 16]));
    assert_ne!(forget.request_hash, [0; 32]);
}

const FORGOTTEN_AT: u64 = 42;

fn forget_generation(
    forgotten_at: Option<u64>,
) -> (
    tempfile::TempDir,
    brain_planner::executor::ResidentSpaceRecords,
    brain_metadata::SpacePlacement,
    MemoryId,
) {
    use brain_core::{NamespaceId, SessionId};
    use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
    use brain_metadata::tables::memory::{flags, MemoryMetadata, MEMORIES_TABLE};
    use brain_metadata::{
        GenerationKeyState, GenerationRootKeys, MetadataDb, PublishedSpaceRecords, SpacePlacements,
        SpaceProvisionOutcome, SpacePublicationContinuation, StagedSpaceRegistration,
    };
    use brain_planner::executor::ResidentSpaceRecords;
    use brain_storage::{NamespaceCatalog, SpaceGenerationPaths};
    use std::num::{NonZeroU64, NonZeroUsize};
    use std::sync::Arc;

    let root = tempfile::tempdir().unwrap();
    let namespace = NamespaceId(7);
    let catalog =
        NamespaceCatalog::reconcile(root.path(), &[(namespace.raw(), "fixture".into())]).unwrap();
    let locator = catalog.lookup(namespace).unwrap();
    std::fs::create_dir_all(locator.root()).unwrap();
    let control = MetadataDb::open(locator.metadata_db()).unwrap();
    let limit = NonZeroU64::MIN;
    let cache = NonZeroUsize::new(1024 * 1024).unwrap();
    SpacePlacements::new(control.db(), locator.uuid(), limit)
        .unwrap()
        .initialize()
        .unwrap();
    let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
    let signer = LogSigner::generate().unwrap();
    let mut custody = GenerationKeystore::create(
        &root.path().join("custody"),
        Arc::new(MemoryReplica::new()),
        signer.verifier(),
    )
    .unwrap();
    let mut continuation = SpacePublicationContinuation::new(
        &control,
        &catalog,
        namespace,
        &mut custody,
        &ring,
        cache,
        limit,
    )
    .unwrap();
    let registration = StagedSpaceRegistration::new(
        locator.uuid(),
        SpaceId::from([7; 16]),
        [4; 16],
        19,
        "fixture".into(),
        None,
    )
    .unwrap();
    let SpaceProvisionOutcome::Published(receipt) =
        continuation.provision_first(registration).unwrap()
    else {
        panic!("fixture must publish its generation");
    };
    let active = continuation
        .active_after_publication(receipt)
        .unwrap()
        .placement();
    let scope = active.intent().identity();
    let paths = SpaceGenerationPaths::new(root.path(), &locator, scope).unwrap();
    let GenerationKeyState::Live(snapshot) = GenerationRootKeys::new(scope, &mut custody, &ring)
        .unwrap()
        .lookup_existing()
        .unwrap()
    else {
        panic!("fixture generation must have a live key");
    };
    let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
    let mut row = MemoryMetadata::new_active(
        memory_id,
        namespace,
        scope.space(),
        SessionId(1),
        1,
        1,
        None,
        brain_core::TrustTier::Observed,
        brain_core::MemoryKind::Episodic,
        [0; 16],
        0.5,
        0,
        1,
    );
    {
        let records = redb::Database::open(paths.records()).unwrap();
        let txn = records.begin_write().unwrap();
        {
            let mut table = txn.open_table(MEMORIES_TABLE).unwrap();
            if let Some(at) = forgotten_at {
                row.flags &= !flags::ACTIVE;
                row.tombstoned_at_unix_nanos = Some(at);
                let mut wrong_key = row.clone();
                let mut wrong_namespace = row.clone();
                let mut wrong_space = row.clone();
                wrong_namespace.memory_id_bytes = corrupt_id(3).to_be_bytes();
                wrong_namespace.namespace_id = 8;
                wrong_space.memory_id_bytes = corrupt_id(4).to_be_bytes();
                wrong_space.space_id_bytes = [8; 16];
                wrong_key.memory_id_bytes = corrupt_id(5).to_be_bytes();
                for (id, corrupt_row) in [
                    (corrupt_id(2), wrong_key),
                    (corrupt_id(3), wrong_namespace),
                    (corrupt_id(4), wrong_space),
                ] {
                    table.insert(id.to_be_bytes(), &corrupt_row).unwrap();
                }
            }
            table.insert(memory_id.to_be_bytes(), &row).unwrap();
        }
        txn.commit().unwrap();
    }
    let pin = PublishedSpaceRecords::pin(&paths, active, snapshot).unwrap();
    let resident = ResidentSpaceRecords::open(pin, namespace, &catalog, cache).unwrap();
    (root, resident, active, memory_id)
}

fn corrupt_id(slot: brain_core::SlotIndex) -> MemoryId {
    MemoryId::pack(7, slot, 1)
}

#[test]
fn memories_forget_repeat_and_replay_keep_deadline() {
    use brain_storage::wal::payload::{
        ForgetMode as WalForgetMode, ForgetPayload, ForgetReason, SpaceTransactionOperation,
        SpaceTransactionPayload,
    };
    use brain_storage::wal::record::Lsn;

    let (_root, resident, active, memory_id) = forget_generation(None);
    let scope = resident.identity();
    let reader = resident.try_read(scope).unwrap();

    let grace = ForgetGrace::DEFAULT;
    let committed_at = FORGOTTEN_AT;
    let expected_deadline = committed_at + grace.as_nanos();
    let operation = NativeSingleOperation::prepare(
        &caller().with_operation_key([3; 16]),
        forget(memory_id.raw(), None),
    )
    .unwrap();
    let (first, member) = operation
        .preview(&reader, committed_at, grace)
        .unwrap()
        .into_parts();
    let ResponseBody::Forget(first) = first else {
        panic!("expected a FORGET response");
    };
    assert!(!first.was_already_forgotten);
    assert_eq!(first.restore_until, Some(expected_deadline));

    let member = member.expect("first forget must commit a member");
    let TxnBufferOperation::Forget(forget_member) = member.operation() else {
        panic!("expected a FORGET member");
    };
    let wal_member = SpaceTransactionOperation::forget(
        ForgetPayload {
            memory_id: forget_member.memory_id,
            request_id: RequestId::from(forget_member.request_id),
            space_id: forget_member.space_id,
            namespace_id: brain_core::NamespaceId(7),
            mode: WalForgetMode::Soft,
            reason: ForgetReason::ClientRequest,
        },
        forget_member.request_hash,
        forget_member.created_at_unix_nanos,
    )
    .unwrap();
    let transaction_id = operation.transaction_id();
    let payload =
        SpaceTransactionPayload::new_group(scope, transaction_id, committed_at, vec![wal_member])
            .unwrap();
    let keys = brain_metadata::tables::entity_mention::InMemoryEntityKeys::new([8; 32]);
    resident
        .try_write(scope)
        .unwrap()
        .resident()
        .commit_transaction(active, Lsn(2), &payload, Some(&keys))
        .unwrap();

    let repeat = NativeSingleOperation::prepare(
        &caller().with_operation_key([4; 16]),
        forget(memory_id.raw(), None),
    )
    .unwrap();
    for (at, deadline) in [
        (committed_at + 1, first.restore_until),
        (expected_deadline, None),
        (expected_deadline + 1, None),
    ] {
        let (response, member) = repeat.preview(&reader, at, grace).unwrap().into_parts();
        let ResponseBody::Forget(response) = response else {
            panic!("expected a FORGET response");
        };
        assert!(response.was_already_forgotten);
        assert_eq!(response.restore_until, deadline);
        assert!(member.is_none());
    }

    let receipt = reader.transaction_receipt(transaction_id).unwrap().unwrap();
    let ResponseBody::Forget(replay) =
        operation.replay_response(receipt.committed_at_unix_nanos(), false, grace)
    else {
        panic!("expected a replayed FORGET response");
    };
    assert_eq!(replay.restore_until, first.restore_until);
}

#[test]
fn memories_forget_deadline_one_rule() {
    use brain_planner::executor::ResidentSpaceRecordsError::{
        MemoryKeyMismatch, MemoryOwnerMismatch,
    };

    use crate::handlers::forget::preview_transactional_forget_at;

    let (_root, resident, _active, id) = forget_generation(Some(FORGOTTEN_AT));
    let reader = resident.try_read(resident.identity()).unwrap();
    let grace = ForgetGrace::DEFAULT;
    let deadline = FORGOTTEN_AT + grace.as_nanos();
    let native = |id: MemoryId, now| {
        NativeSingleOperation::prepare(
            &caller().with_operation_key([3; 16]),
            forget(id.raw(), None),
        )
        .unwrap()
        .preview(&reader, now, grace)
        .map(SingleOperationPreview::into_parts)
    };
    let transactional = |id: MemoryId, now| {
        preview_transactional_forget_at(
            &reader,
            BufferedForget {
                memory_id: id,
                mode: ForgetMode::Soft,
                request_id: [4; 16],
                request_hash: [5; 32],
                created_at_unix_nanos: now,
                space_id: resident.identity().space(),
            },
            grace,
        )
    };
    for (now, expected) in [
        (deadline - 1, Some(deadline)),
        (deadline, None),
        (deadline + 1, None),
    ] {
        let (ResponseBody::Forget(response), member) = native(id, now).unwrap() else {
            panic!("expected a FORGET response");
        };
        let txn_response = transactional(id, now).unwrap();
        assert!(member.is_none());
        assert!(response.was_already_forgotten);
        assert!(txn_response.was_already_forgotten);
        assert_eq!(response.restore_until, expected);
        assert_eq!(txn_response.restore_until, expected);
    }

    for (slot, wrong_key) in [(2, true), (3, false), (4, false)] {
        let id = corrupt_id(slot);
        let now = deadline - 1;
        for error in [
            native(id, now).unwrap_err(),
            transactional(id, now).unwrap_err(),
            stored_restore_until(&reader, id, grace, now).unwrap_err(),
        ] {
            assert!(
                match error {
                    OpError::RecallRecords(MemoryKeyMismatch) => wrong_key,
                    OpError::RecallRecords(MemoryOwnerMismatch) => !wrong_key,
                    _ => false,
                },
                "{error:?}"
            );
        }
    }
}
