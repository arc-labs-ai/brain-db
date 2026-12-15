use std::convert::identity;

use brain_core::{EdgeOrigin, MemoryKind, SessionId, SpaceId, TrustTier, TxnId};
use brain_metadata::recovery::memory::cascade_space_forget;
use brain_storage::recovery::MetadataSink;
use brain_storage::wal::payload::{
    ForgetMode, ForgetPayload, ForgetReason, LinkPayload, SpaceTransactionOperation,
    SpaceTransactionOperationPayload, SpaceTransactionPayload, UnlinkPayload, WalPayload,
};
use brain_storage::NamespaceUuid;

use super::*;

const NAMESPACE: NamespaceId = NamespaceId(7);

fn space() -> SpaceId {
    SpaceId::from([8; 16])
}

pub fn commit_grouped_forget(db: &MetadataDb, memory_id: MemoryId, lsn: u64) {
    let identity = SpaceIdentity::new(
        NamespaceUuid::from_bytes([1; 16]),
        space(),
        uuid::Uuid::from_bytes([2; 16]),
    )
    .unwrap();
    let member = SpaceTransactionOperation::forget(
        ForgetPayload {
            memory_id,
            request_id: RequestId::from([3; 16]),
            space_id: identity.space(),
            namespace_id: NAMESPACE,
            mode: ForgetMode::Soft,
            reason: ForgetReason::ClientRequest,
        },
        [3; 32],
        lsn,
    )
    .unwrap();
    let group = SpaceTransactionPayload::new_group(
        identity,
        TxnId(uuid::Uuid::from_bytes([4; 16])),
        lsn,
        vec![member],
    )
    .unwrap();
    let group = SpaceTransactionPayload::decode(&group.encode_to_bytes()).unwrap();
    let member = &group.members()[0];
    let SpaceTransactionOperationPayload::Forget(payload) = member.payload() else {
        panic!("expected one grouped forget member");
    };

    let txn = db.statement_write_txn().unwrap();
    let at = member.created_at_unix_nanos();
    let prior = db.forget_memory_in_txn(&txn, lsn, at, payload).unwrap();
    let history = cascade_space_forget(&txn, payload, prior, at, db.forget_grace()).unwrap();
    for (memory, events) in history {
        brain_metadata::append_history(
            &txn,
            memory,
            group.committed_at_unix_nanos(),
            lsn,
            &events,
            txn.history_retention(),
        )
        .unwrap();
    }
    txn.open_table(NEXT_LSN_TABLE)
        .unwrap()
        .insert((), lsn + 1)
        .unwrap();
    txn.commit().unwrap();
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
    ];

    let mut previous = frontier(&db);
    assert_eq!(previous.memory_rows(), 2);
    let assert_committed = |previous: RecordsFrontier, expected_edges, active| {
        let current = frontier(&db);
        assert_eq!(current.next_lsn(), previous.next_lsn() + 1);
        assert_eq!(current.memory_rows(), previous.memory_rows());
        let txn = db.read_txn().unwrap();
        assert_eq!(
            txn.open_table(EDGES_TABLE).unwrap().len().unwrap(),
            expected_edges
        );
        let memories = txn.open_table(MEMORIES_TABLE).unwrap();
        let row = memories.get(first.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!(row.is_active(), active);
        current
    };
    for (write, expected_edges) in writes.iter().zip([1, 0]) {
        let lsn = previous.next_lsn();
        db.apply(lsn, lsn, write).unwrap();
        previous = assert_committed(previous, expected_edges, true);
    }
    commit_grouped_forget(&db, first, previous.next_lsn());
    assert_committed(previous, 0, false);
}

#[test]
fn phase_snapshot_stats_count_the_generation() {
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
    add_memories(&db, &[1, 2, 3]);
    let link = WalPayload::Link(LinkPayload {
        source: NodeRef::Memory(MemoryId::pack(NAMESPACE.raw(), 1, 1)),
        target: NodeRef::Memory(MemoryId::pack(NAMESPACE.raw(), 2, 1)),
        edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
        weight: 0.5,
        origin: EdgeOrigin::Explicit,
        space_id: space(),
        namespace_id: NAMESPACE,
    });
    let lsn = frontier(&db).next_lsn();
    db.apply(lsn, lsn, &link).unwrap();

    let stats_of = |db: &MetadataDb| {
        RecordsPhaseSnapshot::read(db, identity, |snapshot| snapshot.stats()).unwrap()
    };
    let stats = stats_of(&db);
    assert!(stats.is_known());
    assert_eq!(stats.rows(), Some(3));
    assert_eq!(stats.vector_rows(), Some(3));
    assert_eq!(stats.edges(), Some(1));
    assert_eq!(stats.claims(), Some(0));
    assert_eq!(stats.lexical(), Some(LexicalState::Absent));
    assert_eq!(stats.vectors(), Some(VectorResidency::OnDisk));
    assert_eq!(stats.applied_lsn(), Some(Lsn(lsn)));
    assert_eq!(stats.epoch(), Some(0));

    let keys = brain_metadata::InMemoryEntityKeys::new([0x11; 32]);
    let write = db.write_txn().unwrap();
    brain_metadata::ensure_lexical_key(&write, Some(&keys), NAMESPACE.raw(), space()).unwrap();
    write.commit().unwrap();
    assert_eq!(stats_of(&db).lexical(), Some(LexicalState::Ready));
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

    /// A derivation of `memory_id` whose only row is a fact about `subject`,
    /// an entity it does not create.
    fn fact_about(memory_id: MemoryId, subject: EntityId) -> SpaceDerivation {
        let graph = DerivedGraph::new(
            Vec::new(),
            vec![DerivedStatement::new(
                StatementId::from_bytes([0x52; 16]),
                StatementKind::Fact,
                DerivedNode::Existing(subject),
                QualifiedName::parse("acme:likes").unwrap(),
                DerivedObject::Text("coffee".into()),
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

    fn entity_count(db: &MetadataDb) -> u64 {
        let txn = db.read_txn().unwrap();
        txn.open_table(brain_metadata::tables::entity::ENTITIES_TABLE)
            .map_or(0, |t| t.len().unwrap())
    }

    #[test]
    fn derivations_check_each_member_after_the_members_before_it() {
        let (_dir, db) = queued_store(&[1, 2]);
        let first = MemoryId::pack(NAMESPACE.raw(), 1, 1);
        let second = MemoryId::pack(NAMESPACE.raw(), 2, 1);
        let created = EntityId::from_bytes([0x41; 16]);
        let batch = [derivation(first), fact_about(second, created)];

        assert!(
            matches!(
                check_derivation_in(&db, identity(), NAMESPACE, &batch[1], &keys()),
                Err(ResidentSpaceRecordsError::Derivation(
                    SpaceDerivationError::EntityNotFound(id)
                )) if id == created
            ),
            "alone, the second member names an entity that does not exist"
        );
        let checked = check_derivations_in(&db, identity(), NAMESPACE, &batch, &keys()).unwrap();
        assert_eq!(checked.accepted(), &[0, 1]);
        assert!(checked.refused().is_empty());
        assert_eq!(entity_count(&db), 0, "a check writes nothing");
        assert_eq!(derivation_queue_in(&db, 8).unwrap(), vec![first, second]);
        assert_eq!(frontier(&db).next_lsn(), 0, "a check advances no LSN");

        let applied = commit_derivations_in(
            db.statement_write_txn().unwrap(),
            identity(),
            NAMESPACE,
            &batch,
            &keys(),
            Lsn(7),
        )
        .unwrap();
        assert_eq!(applied.len(), 2);
        assert_eq!(applied[1].outcome().receipt().counts().statements, 1);
        assert!(derivation_queue_in(&db, 8).unwrap().is_empty());
    }

    #[test]
    fn derivations_check_drops_a_refused_member() {
        let (_dir, db) = queued_store(&[1, 2]);
        let first = MemoryId::pack(NAMESPACE.raw(), 1, 1);
        let second = MemoryId::pack(NAMESPACE.raw(), 2, 1);
        let batch = [
            fact_about(first, EntityId::from_bytes([0x99; 16])),
            derivation(second),
        ];
        let checked = check_derivations_in(&db, identity(), NAMESPACE, &batch, &keys()).unwrap();
        assert_eq!(checked.accepted(), &[1]);
        assert!(matches!(
            checked.refused(),
            [(0, SpaceDerivationError::EntityNotFound(_))]
        ));
    }

    #[test]
    fn derivations_commit_nothing_when_a_later_member_fails() {
        let (_dir, db) = queued_store(&[1, 2]);
        let first = MemoryId::pack(NAMESPACE.raw(), 1, 1);
        let second = MemoryId::pack(NAMESPACE.raw(), 2, 1);
        let batch = [
            derivation(first),
            fact_about(second, EntityId::from_bytes([0x99; 16])),
        ];
        assert!(matches!(
            commit_derivations_in(
                db.statement_write_txn().unwrap(),
                identity(),
                NAMESPACE,
                &batch,
                &keys(),
                Lsn(7)
            ),
            Err(ResidentSpaceRecordsError::Derivation(
                SpaceDerivationError::EntityNotFound(_)
            ))
        ));
        assert_eq!(
            entity_count(&db),
            0,
            "the first member's entity is not committed"
        );
        assert_eq!(derivation_queue_in(&db, 8).unwrap(), vec![first, second]);
        let txn = db.read_txn().unwrap();
        assert!(
            brain_metadata::read_space_derivation_receipt(&txn, identity(), batch[0].origin())
                .unwrap()
                .is_none()
        );
        drop(txn);
        assert_eq!(
            frontier(&db).next_lsn(),
            0,
            "a refused record advances no LSN"
        );
    }

    #[test]
    fn derivations_refuse_a_batch_of_another_owner() {
        let (_dir, db) = queued_store(&[1]);
        let batch = [derivation(MemoryId::pack(NAMESPACE.raw(), 1, 1))];
        assert!(matches!(
            check_derivations_in(&db, identity(), NamespaceId(8), &batch, &keys()),
            Err(ResidentSpaceRecordsError::Derivation(
                SpaceDerivationError::Corruption(SpaceDerivationCorruption::WrongOwner)
            ))
        ));
        assert!(matches!(
            commit_derivations_in(
                db.statement_write_txn().unwrap(),
                identity(),
                NamespaceId(8),
                &batch,
                &keys(),
                Lsn(7)
            ),
            Err(ResidentSpaceRecordsError::Derivation(
                SpaceDerivationError::Corruption(SpaceDerivationCorruption::WrongOwner)
            ))
        ));
        assert_eq!(entity_count(&db), 0);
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
            db.statement_write_txn().unwrap(),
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

mod frame_handles {
    use std::fs;
    use std::path::Path;

    use brain_core::bounds::MachineBounds;
    use brain_core::VECTOR_DIM;
    use brain_metadata::{
        memory_vector_pointer_get, memory_vector_pointer_put, FrameCrypto, InMemoryEntityKeys,
        SealedUnder, VectorPointer,
    };
    use brain_storage::frames::pipeline::FrameAppender;
    use brain_storage::frames::segment::write_tip;
    use brain_storage::frames::writer::FrameKey;
    use brain_storage::frames::{Tip, VectorSegment};
    use brain_storage::layout::SpacePaths;

    use super::*;

    struct Fixture {
        _dir: tempfile::TempDir,
        db: MetadataDb,
        paths: SpacePaths,
        keys: InMemoryEntityKeys,
        rows: Vec<(MemoryMetadata, [f32; VECTOR_DIM])>,
    }

    fn scope() -> RowScope {
        RowScope::new(NAMESPACE, space())
    }

    fn row_of(db: &MetadataDb, slot: SlotIndex) -> MemoryMetadata {
        let id = MemoryId::pack(NAMESPACE.raw(), slot, 1);
        let txn = db.read_txn().unwrap();
        let table = txn.open_table(MEMORIES_TABLE).unwrap();
        let row = table.get(id.to_be_bytes()).unwrap().unwrap().value();
        row
    }

    /// `rows` memories with vectors sealed under the space key, `per_frame` to a frame.
    fn fixture(rows: u64, per_frame: u64) -> Fixture {
        fixture_in_segments(rows, per_frame, rows)
    }

    /// As [`fixture`], with the active segment rolled to the next sequence
    /// after every `per_segment` rows.
    fn fixture_in_segments(rows: u64, per_frame: u64, per_segment: u64) -> Fixture {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let slots: Vec<SlotIndex> = (1..=rows).collect();
        add_memories(&db, &slots);
        let paths = SpacePaths::at(dir.path(), space());
        let keys = InMemoryEntityKeys::new([9; 32]);
        let crypto = FrameCrypto::new(scope(), &keys);
        let key = FrameKey {
            space: space(),
            subject: None,
        };
        let mut appender = FrameAppender::open(paths.clone(), space(), "memory_embedding").unwrap();
        let mut placements = Vec::new();
        let mut out = Vec::new();
        for slot in 1..=rows {
            let id = MemoryId::pack(NAMESPACE.raw(), slot, 1);
            let vector = [slot as f32; VECTOR_DIM];
            placements.extend(appender.push(&crypto, key, id.raw(), vector).unwrap());
            if slot % per_frame == 0 {
                placements.extend(appender.flush(&crypto).unwrap());
            }
            out.push((row_of(&db, slot), vector));
            if slot % per_segment == 0 && slot < rows {
                placements.extend(appender.flush(&crypto).unwrap());
                drop(appender);
                let sequence = slot / per_segment;
                drop(VectorSegment::create_exclusive(&paths, space(), sequence).unwrap());
                write_tip(
                    &paths,
                    Tip {
                        sequence,
                        frames: 0,
                        rows: 0,
                    },
                )
                .unwrap();
                appender = FrameAppender::open(paths.clone(), space(), "memory_embedding").unwrap();
            }
        }
        placements.extend(appender.flush(&crypto).unwrap());
        let txn = db.write_txn().unwrap();
        for placement in placements {
            let pointer = VectorPointer::new(
                placement.segment,
                placement.frame_offset,
                placement.row_index,
                SealedUnder::Space,
            )
            .unwrap();
            memory_vector_pointer_put(&txn, MemoryId::from_raw(placement.row_id), pointer).unwrap();
        }
        txn.commit().unwrap();
        Fixture {
            _dir: dir,
            db,
            paths,
            keys,
            rows: out,
        }
    }

    fn holder(fixture: &Fixture) -> FrameHandles {
        FrameHandles::new(fixture.paths.clone(), space(), SlotStoreBounds::default())
    }

    fn read_all(
        handles: &FrameHandles,
        fixture: &Fixture,
    ) -> (Result<(), MemoryPayloadError>, FrameReadWork) {
        let txn = fixture.db.read_txn().unwrap();
        handles.with_reader(&txn, scope(), 1 << 20, |reader| {
            for (row, vector) in &fixture.rows {
                assert_eq!(reader.read(row, &fixture.keys)?, Some(*vector));
            }
            Ok(())
        })
    }

    fn open_descriptors(vectors: &Path) -> usize {
        fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(Result::ok)
            .filter_map(|entry| fs::read_link(entry.path()).ok())
            .filter(|target| target.starts_with(vectors))
            .count()
    }

    #[test]
    fn resident_handles_open_each_segment_once_across_reads() {
        let fixture = fixture(4, 2);
        let handles = holder(&fixture);
        let (first, work) = read_all(&handles, &fixture);
        first.unwrap();
        assert_eq!(
            (
                work.segment_opens(),
                work.frame_decodes(),
                work.cache_hits()
            ),
            (1, 2, 2)
        );
        let (second, work) = read_all(&handles, &fixture);
        second.unwrap();
        assert_eq!(
            (
                work.segment_opens(),
                work.frame_decodes(),
                work.cache_hits()
            ),
            (0, 2, 2)
        );
        assert_eq!(handles.0.lock().opens(), 1);
    }

    #[test]
    fn resident_handles_hold_at_most_the_injected_segment_handle_cap() {
        let store = SlotStoreBounds::for_machine(&MachineBounds {
            segment_handle_fd_share: 0,
            ..MachineBounds::default()
        });
        assert_eq!(store.segment_handles().get(), 1);
        let fixture = fixture_in_segments(4, 1, 2);
        let pointers = fixture.db.read_txn().unwrap();
        let segments: Vec<u64> = fixture
            .rows
            .iter()
            .map(|(row, _)| {
                memory_vector_pointer_get(&pointers, row.memory_id())
                    .unwrap()
                    .unwrap()
                    .segment
            })
            .collect();
        assert_eq!(segments, [0, 0, 1, 1]);
        drop(pointers);
        let live = fixture.paths.vectors();
        let handles = FrameHandles::new(fixture.paths.clone(), space(), store);
        let txn = fixture.db.read_txn().unwrap();
        let (read, work) = handles.with_reader(&txn, scope(), 1 << 20, |reader| {
            for index in [0, 2, 1, 3] {
                let (row, vector) = &fixture.rows[index];
                assert_eq!(reader.read(row, &fixture.keys)?, Some(*vector));
                assert_eq!(open_descriptors(&live), 1);
            }
            Ok::<_, MemoryPayloadError>(())
        });
        read.unwrap();
        assert_eq!(work.segment_opens(), 4);
        let held = handles.0.lock();
        assert_eq!((held.held(), held.opens(), held.closes()), (1, 4, 3));
    }

    #[test]
    fn resident_handles_release_descriptors_when_dropped() {
        let fixture = fixture(2, 2);
        let live = fixture.paths.vectors();
        let handles = holder(&fixture);
        read_all(&handles, &fixture).0.unwrap();
        assert_eq!(open_descriptors(&live), 1);
        drop(handles);
        assert_eq!(open_descriptors(&live), 0);
    }

    #[test]
    fn resident_new_generation_handles_start_closed_and_open_their_own_segments() {
        let old = fixture(2, 2);
        let new = fixture(2, 2);
        let old_handles = holder(&old);
        read_all(&old_handles, &old).0.unwrap();
        drop(old_handles);
        let new_handles = holder(&new);
        assert_eq!(new_handles.0.lock().held(), 0);
        let (read, work) = read_all(&new_handles, &new);
        read.unwrap();
        assert_eq!(work.segment_opens(), 1);
        assert_eq!(open_descriptors(&old.paths.vectors()), 0);
        assert_eq!(open_descriptors(&new.paths.vectors()), 1);
    }

    #[test]
    fn resident_missing_segment_refuses_vector_read() {
        let fixture = fixture(2, 2);
        let handles = holder(&fixture);
        let id = fixture.rows[0].0.memory_id();
        let wtxn = fixture.db.write_txn().unwrap();
        memory_vector_pointer_put(
            &wtxn,
            id,
            VectorPointer::new(99, 0, 0, SealedUnder::Space).unwrap(),
        )
        .unwrap();
        wtxn.commit().unwrap();
        let txn = fixture.db.read_txn().unwrap();
        let (missing, work) = handles.with_reader(&txn, scope(), 0, |reader| {
            reader.read(&fixture.rows[0].0, &fixture.keys)
        });
        assert!(matches!(
            missing,
            Err(MemoryPayloadError::AbsentVectorSegment { segment: 99, .. })
        ));
        assert_eq!(work.frame_decodes(), 0);
        let (healthy, _) = handles.with_reader(&txn, scope(), 0, |reader| {
            reader.read(&fixture.rows[1].0, &fixture.keys)
        });
        assert_eq!(healthy.unwrap(), Some(fixture.rows[1].1));
    }
}

#[path = "resident_space_records_corrections_tests.rs"]
mod corrections;

#[test]
fn memories_anatomy_evidence_caps_and_as_of() {
    use brain_core::{
        EntityId, EvidenceEntry, EvidenceRef, ExtractorId, Polarity, PredicateId, Relation,
        RelationId, RelationTypeId, Statement, StatementId, StatementKind, StatementObject,
        SubjectRef, WriterChannel,
    };
    use brain_metadata::tables::{
        apply_memory_count_delta,
        edge::{zero_disambiguator, EdgeData, ScopedEdgeWriter},
        memory_artifacts::ArtifactQuestionSource,
        memory_payload::{put_artifact_sections, MemoryKeying},
        relation::{
            metadata_from_relation, RelationAttribution, CURRENT_RELATIONS_BY_MEMORY,
            RELATION_METADATA_TABLE,
        },
        space::{space_key, SPACES_TABLE},
        statement::{
            memory_statement_ids_as_of_with, metadata_from_statement,
            set_statement_evidence_interval, statement_evidence_key, StatementEvidenceInterval,
        },
        MemoryCountDelta,
    };
    use brain_metadata::{
        DerivationOrigin, DerivationSettlement, DerivedGraph, InMemoryEntityKeys,
        OccurrenceAssertion, OccurrenceCandidate, OccurrenceKind, OccurrenceModality,
        OccurrencePolarity, OccurrenceProjection,
    };
    use brain_protocol::envelope::response::{EncodeStageGraph, EncodeStageKeywordField};

    fn assert_derived_sections(
        occurrences: AnatomySection<MemoryOccurrenceRow>,
        graph: AnatomySection<AnatomyArtifactGraphRow>,
        keywords: AnatomySection<(Arc<str>, String)>,
        questions: AnatomySection<ArtifactQuestion>,
        expected_total: Option<u64>,
    ) {
        fn rows<T>(section: AnatomySection<T>, expected_total: Option<u64>) -> Vec<T> {
            let (rows, total, truncated) = section.into_parts();
            assert_eq!((rows.len(), total, truncated), (2, expected_total, true));
            rows
        }

        let occurrences = rows(
            occurrences,
            expected_total.map(|total| total.min(brain_metadata::MAX_OCCURRENCE_RECORDS as u64)),
        );
        assert_eq!(
            occurrences
                .iter()
                .map(|row| row.local_id)
                .collect::<Vec<_>>(),
            [0, 1]
        );
        assert!(occurrences
            .iter()
            .all(|row| row.kind == OccurrenceKind::Occurrence));
        assert!(rows(graph, expected_total).iter().all(|row| {
            matches!(row, AnatomyArtifactGraphRow::Node(node) if node.kind == "memory")
        }));
        let keywords = rows(keywords, expected_total);
        assert_eq!(keywords[1].0.as_ref(), "memory_text");
        assert_eq!(keywords[1].1, "term1");
        let questions = rows(questions, expected_total);
        assert_eq!(questions[1].ordinal, 1);
        assert_eq!(questions[1].text, "What happened at turn 1?");
    }

    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
    let scope = RowScope::new(NAMESPACE, space());
    let identity = SpaceIdentity::new(
        brain_storage::NamespaceUuid::from_bytes([1; 16]),
        space(),
        uuid::Uuid::from_bytes([2; 16]),
    )
    .unwrap();
    let slots: Vec<_> = (1..=20).collect();
    add_memories(&db, &slots);
    let memory = |slot| MemoryId::pack(NAMESPACE.raw(), slot, 1);
    let keys = InMemoryEntityKeys::new([9; 32]);
    let write = db.write_txn().unwrap();
    write
        .open_table(SPACES_TABLE)
        .unwrap()
        .insert(
            space_key(scope.namespace_id, scope.space_id_bytes),
            &SpaceMetadata::new(1, "anatomy".into(), None),
        )
        .unwrap();
    write.commit().unwrap();

    for (fanout, anchor) in [(4u32, memory(1)), (16, memory(20))] {
        let turn = "It rained.";
        let occurrences = (0..(fanout as u16).min(brain_metadata::MAX_OCCURRENCE_RECORDS as u16))
            .map(|local_id| {
                let assertion = OccurrenceAssertion::cite(
                    OccurrenceCandidate {
                        local_id,
                        kind: OccurrenceKind::Occurrence,
                        predicate: "weather:rain".into(),
                        modality: OccurrenceModality::Asserted,
                        polarity: OccurrencePolarity::Affirmed,
                        reporter: None,
                        evidence: turn.into(),
                        time: None,
                        numbers: Vec::new(),
                        questions: Vec::new(),
                        plan_status: None,
                    },
                    turn,
                    Vec::new(),
                )
                .unwrap();
                OccurrenceProjection::new(StatementId::new(), assertion, turn, |_| None)
            })
            .collect();
        let graph = DerivedGraph::new(Vec::new(), Vec::new(), Vec::new())
            .unwrap()
            .with_occurrences(occurrences)
            .unwrap();
        let write = db.write_txn().unwrap();
        brain_metadata::extraction_queue_enqueue(&write, anchor, 25).unwrap();
        write.commit().unwrap();
        let derivation = SpaceDerivation::new(
            identity,
            NAMESPACE,
            DerivationOrigin::Extraction { memory_id: anchor },
            None,
            SessionId(1),
            25,
            DerivationSettlement::Graph(graph),
        )
        .unwrap();
        brain_metadata::commit_space_derivation(
            db.statement_write_txn().unwrap(),
            &derivation,
            &keys,
            brain_storage::wal::Lsn(u64::from(fanout)),
        )
        .unwrap();
        let write = db.statement_write_txn().unwrap();
        {
            let mut rows = write.open_statement_rows_mut().unwrap();
            for n in 0..fanout {
                for (start, end, revision) in [(10, Some(20), 1), (20, None, 2)] {
                    let id =
                        StatementId::from_bytes([n as u8 + revision * 32 + fanout as u8 * 8; 16]);
                    let writer = WriterChannel::first_party(1);
                    let mut statement = Statement::new_root(
                        id,
                        StatementKind::Fact,
                        SubjectRef::Memory(anchor),
                        PredicateId::from(1),
                        StatementObject::Memory(memory((n + 2).into())),
                        Polarity::Affirmed,
                        TrustTier::Observed,
                        writer,
                        0.8,
                        EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
                            anchor,
                            writer.source_group(),
                            0.8,
                            start,
                            ExtractorId::default(),
                        )]),
                        ExtractorId::default(),
                        start,
                        1,
                    );
                    statement.record_invalidated_at_unix_nanos = end;
                    let row = metadata_from_statement(&statement, scope);
                    rows.put_graph_row(&id.to_bytes(), &row).unwrap();
                    set_statement_evidence_interval(
                        &write,
                        statement_evidence_key(&row, anchor.to_be_bytes()),
                        Some(StatementEvidenceInterval::for_row(&row).unwrap()),
                    )
                    .unwrap();
                }
            }
        }
        write.commit().unwrap();

        let write = db.write_txn().unwrap();
        {
            let mut members = write.open_table(CURRENT_RELATIONS_BY_MEMORY).unwrap();
            let mut rows = write.open_table(RELATION_METADATA_TABLE).unwrap();
            let edges = ScopedEdgeWriter::new(&write, scope, identity).unwrap();
            for n in 0..fanout {
                let id = RelationId::from([n as u8 + fanout as u8 + 1; 16]);
                let row = metadata_from_relation(
                    &Relation::new_root(
                        id,
                        RelationTypeId::from(1),
                        EntityId::from_bytes([1; 16]),
                        EntityId::from_bytes([n as u8 + 2; 16]),
                        0.8,
                        vec![anchor],
                        ExtractorId::default(),
                        25,
                        false,
                    ),
                    scope,
                    &RelationAttribution::Unattributed,
                )
                .unwrap();
                rows.insert(id.to_bytes(), &row).unwrap();
                members
                    .insert(
                        (
                            scope.namespace_id,
                            scope.space_id_bytes,
                            anchor.to_be_bytes(),
                            id.to_bytes(),
                        ),
                        (),
                    )
                    .unwrap();
                for (source, target) in [
                    (anchor, memory((n + 2).into())),
                    (memory((n + 2).into()), anchor),
                ] {
                    edges
                        .link(
                            NodeRef::Memory(source),
                            EdgeKindRef::Builtin(EdgeKind::Caused),
                            NodeRef::Memory(target),
                            zero_disambiguator(),
                            &EdgeData::new(0.5, 0, 0, 25),
                        )
                        .unwrap();
                }
            }
        }
        let table = write.open_table(MEMORIES_TABLE).unwrap();
        let row = table.get(anchor.to_be_bytes()).unwrap().unwrap().value();
        drop(table);
        let keying = MemoryKeying::of_row(scope, &row).unwrap();
        put_artifact_sections(
            &write,
            Some(&keys),
            &keying,
            [
                ArtifactSectionData::Record(Some(EncodeStageRecord {
                    memory_id: u128::from(anchor),
                    kind: MemoryKind::Episodic as u8,
                    salience: 0.5,
                    created_at_unix_nanos: 1,
                    occurred_at_unix_nanos: 0,
                    vector_dim: 0,
                    text_len: 0,
                    lsn: 1,
                })),
                ArtifactSectionData::Graph(Some(EncodeStageGraph {
                    nodes: (0..fanout)
                        .map(|n| EncodeGraphNode {
                            id: memory((n + 2).into()).to_be_bytes(),
                            name: None,
                            kind: "memory".into(),
                            type_qname: String::new(),
                        })
                        .collect(),
                    edges: Vec::new(),
                })),
                ArtifactSectionData::Keywords(vec![EncodeStageKeywordField {
                    field: "memory_text".into(),
                    terms: (0..fanout).map(|n| format!("term{n}")).collect(),
                }]),
                ArtifactSectionData::Questions(
                    (0..fanout)
                        .map(|ordinal| ArtifactQuestion {
                            ordinal,
                            text: format!("What happened at turn {ordinal}?"),
                            source: ArtifactQuestionSource::Templated,
                            answer: None,
                        })
                        .collect(),
                ),
            ],
        )
        .unwrap();
        apply_memory_count_delta(
            &write,
            scope,
            identity,
            anchor,
            MemoryCountDelta::new(0, 0, i64::from(fanout), 0, 0),
        )
        .unwrap();
        write.commit().unwrap();

        let txn = db.read_txn().unwrap();
        let limit = NonZeroUsize::new(2).unwrap();
        for as_of in [19, 20] {
            let evidence =
                read_anatomy_evidence(&txn, scope, identity, anchor, as_of, limit, &keys).unwrap();
            let (statements, total, truncated) = evidence.statements.into_parts();
            assert_eq!(
                (statements.len(), total, truncated),
                (2, Some(u64::from(fanout)), true)
            );
            let expected_start = if as_of == 19 { 10 } else { 20 };
            assert!(statements
                .iter()
                .all(|row| row.extracted_at_unix_nanos == expected_start));
            let (relations, total, truncated) = evidence.relations.into_parts();
            assert_eq!(
                (relations.len(), total, truncated),
                (2, Some(u64::from(fanout)), true)
            );
            for direction in [evidence.outgoing, evidence.incoming] {
                let (rows, total, truncated) = direction.into_parts();
                assert_eq!(
                    (rows.len(), total, truncated),
                    (2, Some(u64::from(fanout)), true)
                );
            }
            assert_derived_sections(
                evidence.occurrences,
                evidence.artifact_graph,
                evidence.artifact_keywords,
                evidence.questions,
                Some(u64::from(fanout)),
            );
            let (record, total, truncated) = evidence.record.into_parts();
            assert_eq!((record.len(), total, truncated), (1, Some(1), false));
            assert_eq!(record[0].memory_id, u128::from(anchor));
            let mut visited = 0;
            let ids =
                memory_statement_ids_as_of_with(&txn, scope, anchor, as_of, limit.get(), || {
                    visited += 1
                })
                .unwrap();
            assert_eq!(ids, statements.iter().map(|row| row.id).collect::<Vec<_>>());
            assert_eq!(visited, 2);
        }
    }

    let anchor = memory(20);
    let clean = db.read_txn().unwrap();
    let repair = db.write_txn().unwrap();
    apply_memory_count_delta(
        &repair,
        scope,
        identity,
        anchor,
        MemoryCountDelta::new(0, 0, -17, 0, 0),
    )
    .unwrap();
    repair.commit().unwrap();
    let dirty = db.read_txn().unwrap();
    let limit = NonZeroUsize::new(2).unwrap();
    for (snapshot, expected_total) in [(&clean, Some(16)), (&dirty, None)] {
        let evidence =
            read_anatomy_evidence(snapshot, scope, identity, anchor, 20, limit, &keys).unwrap();
        let (relations, total, truncated) = evidence.relations.into_parts();
        assert_eq!(
            (relations.len(), total, truncated),
            (2, expected_total, true)
        );
        let (links, total, truncated) = evidence.outgoing.into_parts();
        assert_eq!((links.len(), total, truncated), (2, expected_total, true));
        let (links, total, truncated) = evidence.incoming.into_parts();
        assert_eq!((links.len(), total, truncated), (2, expected_total, true));
        assert_derived_sections(
            evidence.occurrences,
            evidence.artifact_graph,
            evidence.artifact_keywords,
            evidence.questions,
            expected_total,
        );
        let (record, total, truncated) = evidence.record.into_parts();
        assert_eq!((record.len(), total, truncated), (1, Some(1), false));
        assert_eq!(record[0].memory_id, u128::from(anchor));
        assert_eq!(evidence.statements.into_parts().1, Some(16));
    }
}
