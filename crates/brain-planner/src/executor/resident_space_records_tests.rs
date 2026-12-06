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
