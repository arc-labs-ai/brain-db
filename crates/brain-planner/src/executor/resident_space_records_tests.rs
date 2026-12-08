use std::convert::identity;

use brain_core::{EdgeOrigin, MemoryKind, SessionId, SpaceId, TrustTier};
use brain_storage::recovery::MetadataSink;
use brain_storage::wal::payload::{
    ForgetMode, ForgetPayload, ForgetReason, LinkPayload, UnlinkPayload, WalPayload,
};

use super::*;

const NAMESPACE: NamespaceId = NamespaceId(7);

fn space() -> SpaceId {
    SpaceId::from([8; 16])
}

fn add_memories(db: &MetadataDb, slots: &[SlotIndex]) {
    let txn = db.write_txn().unwrap();
    {
        let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
        for &slot in slots {
            let id = MemoryId::pack(NAMESPACE.raw(), slot, 1);
            let row = MemoryMetadata::new_active(
                id,
                NAMESPACE,
                space(),
                SessionId(1),
                slot,
                1,
                None,
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                0,
                1,
            );
            memories.insert(id.to_be_bytes(), &row).unwrap();
        }
    }
    txn.open_table(NEXT_LSN_TABLE)
        .unwrap()
        .insert((), 2)
        .unwrap();
    txn.commit().unwrap();
}

fn frontier(db: &MetadataDb) -> RecordsFrontier {
    RecordsPhaseSnapshot::read(db, identity, |snapshot| snapshot.frontier()).unwrap()
}

#[test]
fn phase_snapshot_frontier_is_stable_within_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();

    let before = RecordsPhaseSnapshot::read(&db, identity, |snapshot| {
        let before = snapshot.frontier()?;
        assert_eq!(before.next_lsn(), 0);
        assert_eq!(before.memory_rows(), 0);
        add_memories(&db, &[1]);
        assert_eq!(snapshot.frontier()?, before);
        Ok(before)
    })
    .unwrap();

    let after = frontier(&db);
    assert!(after.next_lsn() > before.next_lsn());
    assert_eq!(after.memory_rows(), 1);
}

#[test]
fn frontier_next_lsn_advances_for_row_count_preserving_writes() {
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
    add_memories(&db, &[1, 2]);
    let first = MemoryId::pack(NAMESPACE.raw(), 1, 1);
    let second = MemoryId::pack(NAMESPACE.raw(), 2, 1);
    let source = NodeRef::Memory(first);
    let target = NodeRef::Memory(second);
    let edge_kind = EdgeKindRef::Builtin(EdgeKind::Caused);
    let writes = [
        WalPayload::Link(LinkPayload {
            source,
            target,
            edge_kind,
            weight: 0.5,
            origin: EdgeOrigin::Explicit,
            space_id: space(),
            namespace_id: NAMESPACE,
        }),
        WalPayload::Unlink(UnlinkPayload {
            source,
            target,
            edge_kind,
            edge_seq: 0,
            space_id: space(),
            namespace_id: NAMESPACE,
        }),
        WalPayload::Forget(ForgetPayload {
            memory_id: first,
            request_id: RequestId::from([3; 16]),
            space_id: space(),
            namespace_id: NAMESPACE,
            mode: ForgetMode::Soft,
            reason: ForgetReason::ClientRequest,
        }),
    ];

    let mut previous = frontier(&db);
    assert_eq!(previous.memory_rows(), 2);
    for (write, expected_edges) in writes.iter().zip([1, 0, 0]) {
        let lsn = previous.next_lsn();
        db.apply(lsn, lsn, write).unwrap();
        let current = frontier(&db);
        assert_eq!(current.next_lsn(), lsn + 1);
        assert_eq!(current.memory_rows(), previous.memory_rows());
        let txn = db.read_txn().unwrap();
        assert_eq!(
            txn.open_table(EDGES_TABLE).unwrap().len().unwrap(),
            expected_edges
        );
        let memories = txn.open_table(MEMORIES_TABLE).unwrap();
        let row = memories.get(first.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!(row.is_active(), !matches!(write, WalPayload::Forget(_)));
        previous = current;
    }
}

mod derivation {
    use brain_core::{EntityId, StatementId, StatementKind};
    use brain_metadata::tables::memory::MemorySubject;
    use brain_metadata::{
        DerivationOrigin, DerivationSettlement, DerivedEntity, DerivedGraph, DerivedNode,
        DerivedObject, DerivedStatement, InMemoryEntityKeys, QualifiedName, SpaceDerivationOutcome,
    };
    use brain_storage::NamespaceUuid;

    use super::*;

    const SUBJECT: SubjectId = SubjectId::from_bytes([0x22; 16]);
    const AT: u64 = 1_700_000_000_000_000_000;

    fn identity() -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            space(),
            uuid::Uuid::from_bytes([0x17; 16]),
        )
        .unwrap()
    }

    fn keys() -> InMemoryEntityKeys {
        let mut keys = InMemoryEntityKeys::new([0x5A; 32]);
        keys.admit_subject(SUBJECT, [0x33; 32]);
        keys
    }

    fn queued_store(slots: &[SlotIndex]) -> (tempfile::TempDir, MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let txn = db.write_txn().unwrap();
        for &slot in slots {
            let id = MemoryId::pack(NAMESPACE.raw(), slot, 1);
            let row = MemoryMetadata::new_active(
                id,
                NAMESPACE,
                space(),
                SessionId(1),
                slot,
                1,
                Some(MemorySubject::new(SUBJECT).unwrap()),
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                0,
                AT,
            );
            txn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(id.to_be_bytes(), &row)
                .unwrap();
            brain_metadata::tables::memory::memory_scope_index_put(
                &txn,
                NAMESPACE.raw(),
                space().into(),
                id.to_be_bytes(),
            )
            .unwrap();
            brain_metadata::extraction_queue_enqueue(&txn, id, AT).unwrap();
        }
        txn.commit().unwrap();
        (dir, db)
    }

    fn derivation(memory_id: MemoryId) -> SpaceDerivation {
        let qn = |s: &str| QualifiedName::parse(s).unwrap();
        let graph = DerivedGraph::new(
            vec![DerivedEntity::new(
                EntityId::from_bytes([0x41; 16]),
                qn("brain:Person"),
                "Alice Johnson".into(),
                Vec::new(),
                0.9,
            )
            .unwrap()],
            vec![DerivedStatement::new(
                StatementId::from_bytes([0x51; 16]),
                StatementKind::Fact,
                DerivedNode::Derived(0),
                qn("acme:likes"),
                DerivedObject::Text("tea".into()),
                0.8,
                brain_core::ExtractorId::default(),
                false,
                None,
            )
            .unwrap()],
            Vec::new(),
        )
        .unwrap();
        SpaceDerivation::new(
            identity(),
            NAMESPACE,
            DerivationOrigin::Extraction { memory_id },
            Some(SUBJECT),
            SessionId(1),
            AT,
            DerivationSettlement::Graph(graph),
        )
        .unwrap()
    }

    #[test]
    fn derivation_check_reports_rows_and_writes_nothing() {
        let (_dir, db) = queued_store(&[1]);
        let memory_id = MemoryId::pack(NAMESPACE.raw(), 1, 1);
        let record = derivation(memory_id);
        let checked = check_derivation_in(&db, identity(), NAMESPACE, &record, &keys()).unwrap();
        let SpaceDerivationOutcome::Applied(receipt) = checked.outcome() else {
            panic!("a valid record checks as applied");
        };
        assert_eq!(receipt.counts().entities, 1);
        assert_eq!(receipt.counts().statements, 1);
        assert_eq!(checked.entities(), &[EntityId::from_bytes([0x41; 16])]);
        assert_eq!(checked.clone().into_documents().len(), 1);

        assert_eq!(derivation_queue_in(&db, 8).unwrap(), vec![memory_id]);
        let txn = db.read_txn().unwrap();
        assert!(txn
            .open_table(brain_metadata::tables::entity::ENTITIES_TABLE)
            .map_or(true, |t| t.is_empty().unwrap()));
        assert!(
            brain_metadata::read_space_derivation_receipt(&txn, identity(), record.origin())
                .unwrap()
                .is_none()
        );
        assert_eq!(frontier(&db).next_lsn(), 0, "a check advances no LSN");
    }

    #[test]
    fn derivation_check_refuses_another_owner() {
        let (_dir, db) = queued_store(&[1]);
        let record = derivation(MemoryId::pack(NAMESPACE.raw(), 1, 1));
        let other = SpaceIdentity::new(
            NamespaceUuid::from_bytes([2; 16]),
            space(),
            uuid::Uuid::from_bytes([0x17; 16]),
        )
        .unwrap();
        for (identity, namespace) in [(other, NAMESPACE), (identity(), NamespaceId(8))] {
            assert!(matches!(
                check_derivation_in(&db, identity, namespace, &record, &keys()),
                Err(ResidentSpaceRecordsError::Derivation(
                    SpaceDerivationError::Corruption(SpaceDerivationCorruption::WrongOwner)
                ))
            ));
        }
    }

    #[test]
    fn derivation_queue_is_bounded_and_drains_after_commit() {
        let dir = tempfile::tempdir().unwrap();
        let empty = MetadataDb::open(dir.path().join("empty.redb")).unwrap();
        assert!(derivation_queue_in(&empty, 4).unwrap().is_empty());

        let (_dir, db) = queued_store(&[1, 2, 3]);
        assert_eq!(derivation_queue_in(&db, 2).unwrap().len(), 2);
        assert!(derivation_queue_in(&db, 0).unwrap().is_empty());
        let first = MemoryId::pack(NAMESPACE.raw(), 1, 1);
        brain_metadata::commit_space_derivation(
            db.write_txn().unwrap(),
            &derivation(first),
            &keys(),
            Lsn(5),
        )
        .unwrap();
        let remaining = derivation_queue_in(&db, 8).unwrap();
        assert_eq!(remaining.len(), 2);
        assert!(!remaining.contains(&first));
    }
}
