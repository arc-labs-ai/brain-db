use std::sync::Arc;

use brain_core::{
    MemoryId, MemoryKind, NamespaceId, Salience, SessionId, SpaceId, TrustTier, VECTOR_DIM,
};

use super::{LexicalChange, LexicalUpdates};
use crate::index::text_indexer::{
    MemoryTextDispatcher, MemoryTextOp, StatementTextDispatcher, StatementTextOp,
};
use crate::write::Phase;

fn namespace() -> NamespaceId {
    NamespaceId::from(7)
}

fn space() -> SpaceId {
    SpaceId::from([0x5A; 16])
}

fn memory() -> MemoryId {
    MemoryId::pack(7, 3, 1)
}

fn upsert_phase() -> Phase {
    Phase::UpsertMemory {
        source_context: None,
        id: memory(),
        text: "ticket ACME-1247".into(),
        vector: Some(Box::new([0.0; VECTOR_DIM])),
        kind: MemoryKind::Semantic,
        salience: Salience::new(0.5),
        session_id: SessionId::from(9),
        subject: None,
        tier: TrustTier::Observed,
        ingested_at: 4_000_000_123,
        arena_slot: 3,
        embedding_model_fp: [0; 16],
        content_hash: None,
        deduplicate: false,
    }
}

#[test]
fn a_memory_upsert_phase_maps_to_its_written_document() {
    assert_eq!(
        LexicalChange::from_phase(namespace(), space(), &upsert_phase()),
        Some(LexicalChange::MemoryWritten {
            id: memory(),
            space: space(),
            text: "ticket ACME-1247".into(),
            speaker: None,
            described: Vec::new(),
            questions: Vec::new(),
            kind: MemoryKind::Semantic,
            ingested_at: 4_000_000_123,
            session: 9,
        }),
    );
    assert_eq!(
        LexicalChange::from_phase(
            namespace(),
            space(),
            &Phase::SpaceDelete { at_unix_nanos: 1 }
        ),
        None,
    );
}

#[test]
fn phases_that_change_no_memory_document_map_to_nothing() {
    let link = Phase::Link {
        from: brain_core::NodeRef::Memory(memory()),
        to: brain_core::NodeRef::Memory(MemoryId::pack(7, 4, 1)),
        kind: brain_core::EdgeKindRef::Builtin(brain_core::EdgeKind::References),
        weight: 1.0,
        origin: 0,
        derived_by: 0,
        disambiguator: [0; 16],
        created_at_unix_nanos: 1,
    };
    assert_eq!(LexicalChange::from_phase(namespace(), space(), &link), None);
}

fn updates_with_queues() -> (
    LexicalUpdates,
    flume::Receiver<MemoryTextOp>,
    flume::Receiver<StatementTextOp>,
) {
    let (memory, memory_rx) = MemoryTextDispatcher::channel(8);
    let (statements, statement_rx) = StatementTextDispatcher::channel(8);
    (
        LexicalUpdates::new(Some(Arc::new(memory)), Some(Arc::new(statements))),
        memory_rx,
        statement_rx,
    )
}

#[test]
fn a_written_memory_reaches_its_space_index_queue() {
    let (updates, memory_rx, _statement_rx) = updates_with_queues();
    let change = LexicalChange::from_phase(namespace(), space(), &upsert_phase()).unwrap();
    futures_lite::future::block_on(updates.publish(change, None));
    match memory_rx
        .try_recv()
        .expect("the memory indexer received the write")
    {
        MemoryTextOp::Upsert {
            id, space: target, ..
        } => {
            assert_eq!(id, memory());
            assert_eq!(target, space());
        }
        other => panic!("expected an upsert, got {other:?}"),
    }
}

#[test]
fn memories_lexical_memory_forgotten() {
    let (updates, memory_rx, _statement_rx) = updates_with_queues();
    for hard in [false, true] {
        let change = LexicalChange::memory_forgotten(memory(), space(), hard);
        futures_lite::future::block_on(updates.publish(change, None));
        let op = memory_rx
            .try_recv()
            .expect("the memory indexer received the forget");
        let MemoryTextOp::Forget {
            id,
            space: target,
            hard: purge,
        } = op
        else {
            panic!("expected a memory document removal, got {op:?}");
        };
        assert_eq!(id, memory());
        assert_eq!(target, space());
        assert_eq!(purge, hard);
    }
}

/// A stopped indexer neither fails nor blocks the write that published to it.
#[test]
fn a_stopped_indexer_does_not_fail_the_publisher() {
    let (updates, memory_rx, statement_rx) = updates_with_queues();
    drop(memory_rx);
    drop(statement_rx);
    futures_lite::future::block_on(async {
        updates
            .publish(
                LexicalChange::MemoryForgotten {
                    id: memory(),
                    space: space(),
                    hard: true,
                },
                None,
            )
            .await;
        assert!(updates.close_space(namespace(), space()).await.is_err());
    });
}

/// Erasing a space returns only after both indexers acknowledged the erase.
#[test]
fn a_space_erase_waits_for_both_indexers() {
    let (updates, memory_rx, statement_rx) = updates_with_queues();
    let indexers = std::thread::spawn(move || {
        let memory = memory_rx.recv().expect("memory erase");
        let MemoryTextOp::CloseSpace { ack, .. } = memory else {
            panic!("expected a memory space purge, got {memory:?}");
        };
        ack.send(()).unwrap();
        let statements = statement_rx.recv().expect("statement erase");
        let StatementTextOp::CloseSpace { ack, .. } = statements else {
            panic!("expected a statement space purge, got {statements:?}");
        };
        ack.send(()).unwrap();
    });
    futures_lite::future::block_on(updates.close_space(namespace(), space())).unwrap();
    indexers.join().expect("both indexers acknowledged");
}
