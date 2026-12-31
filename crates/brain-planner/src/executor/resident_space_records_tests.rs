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

fn fixture_identity() -> brain_storage::SpaceIdentity {
    brain_storage::SpaceIdentity::new(
        brain_storage::NamespaceUuid::from_bytes([7; 16]),
        space(),
        uuid::Uuid::from_bytes([9; 16]),
    )
    .unwrap()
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
    let at = member.timestamp_ns();
    let prior = db.forget_memory_in_txn(&txn, lsn, at, payload).unwrap();
    let history = cascade_space_forget(&txn, payload, lsn, prior, at, db.forget_grace()).unwrap();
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
    RecordsPhaseSnapshot::read_fixture(db, fixture_identity(), |snapshot| snapshot.frontier())
        .unwrap()
}

#[test]
fn phase_snapshot_frontier_is_stable_within_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();

    let before = RecordsPhaseSnapshot::read_fixture(&db, fixture_identity(), |snapshot| {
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
        RecordsPhaseSnapshot::read_fixture(db, fixture_identity(), |snapshot| snapshot.stats())
            .unwrap()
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
    use brain_core::{EntityId, RelationId};
    use brain_metadata::tables::memory::MemorySubject;
    use brain_metadata::{
        DerivationOrigin, DerivationSettlement, DerivedEntity, DerivedGraph, DerivedNode,
        DerivedRelation, InMemoryEntityKeys, QualifiedName, SpaceDerivationOutcome,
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
        brain_metadata::test_support::fixture_entity_type(&txn, NAMESPACE.raw(), "Person");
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

    fn entity(id: u8, name: &str) -> DerivedEntity {
        DerivedEntity::new(
            EntityId::from_bytes([id; 16]),
            QualifiedName::parse("fixture:Person").unwrap(),
            name.into(),
            Vec::new(),
            0.9,
        )
        .unwrap()
    }

    fn request(memory_id: MemoryId, graph: DerivedGraph) -> SpaceDerivation {
        let id = memory_id.to_be_bytes();
        let mut digest = [0; 32];
        digest[..id.len()].copy_from_slice(&id);
        {
            let settlement = DerivationSettlement::Graph(graph);
            SpaceDerivation::new(
                identity(),
                NAMESPACE,
                DerivationOrigin::Request {
                    request_id: RequestId::from(id),
                    request_digest: digest,
                },
                Some(SUBJECT),
                SessionId(1),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    AT,
                )
                .unwrap(),
                settlement,
            )
        }
        .unwrap()
    }

    fn derivation(memory_id: MemoryId) -> SpaceDerivation {
        let graph =
            DerivedGraph::new(vec![entity(0x41, "Alice Johnson")], Vec::new(), Vec::new()).unwrap();
        request(memory_id, graph)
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
        assert_eq!(checked.entities(), &[EntityId::from_bytes([0x41; 16])]);

        assert_eq!(derivation_queue_in(&db, 8).unwrap(), vec![(memory_id, AT)]);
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

    /// A relation request that cites the source and requires an existing entity.
    fn relation_about(memory_id: MemoryId, subject: EntityId) -> SpaceDerivation {
        let graph = DerivedGraph::new(
            vec![entity(0x42, "Bob Martin")],
            Vec::new(),
            vec![DerivedRelation::new(
                RelationId::from_bytes([0x53; 16]),
                QualifiedName::parse("brain:related_to").unwrap(),
                DerivedNode::Existing(subject),
                DerivedNode::Derived(0),
                0.8,
                brain_core::ExtractorId::default(),
                vec![memory_id],
                None,
                None,
            )
            .unwrap()],
        )
        .unwrap();
        request(memory_id, graph)
    }

    /// Prepares `batch` as one record of `namespace`, each member as given.
    fn prepare_batch(
        db: &MetadataDb,
        namespace: NamespaceId,
        batch: &[SpaceDerivation],
    ) -> Result<Vec<Result<SpaceDerivation, SpaceDerivationError>>, ResidentSpaceRecordsError> {
        prepare_derivations_in(db, identity(), namespace, batch.len(), |_, index| {
            Ok::<_, ResidentSpaceRecordsError>(Ok(batch[index].clone()))
        })
    }

    fn entity_count(db: &MetadataDb) -> u64 {
        let txn = db.read_txn().unwrap();
        txn.open_table(brain_metadata::tables::entity::ENTITIES_TABLE)
            .map_or(0, |t| t.len().unwrap())
    }

    /// Begins each commit attempt of `db`.
    fn begin(
        db: &MetadataDb,
    ) -> impl FnMut() -> Result<brain_metadata::StatementWriteTransaction, ResidentSpaceRecordsError> + '_
    {
        || Ok(db.statement_write_txn().unwrap())
    }

    #[test]
    fn a_record_applies_each_member_once_after_the_members_before_it() {
        let (_dir, db) = queued_store(&[1, 2]);
        let first = MemoryId::pack(NAMESPACE.raw(), 1, 1);
        let second = MemoryId::pack(NAMESPACE.raw(), 2, 1);
        let created = EntityId::from_bytes([0x41; 16]);
        let batch = [derivation(first), relation_about(second, created)];

        assert!(
            matches!(
                check_derivation_in(&db, identity(), NAMESPACE, &batch[1], &keys()),
                Err(ResidentSpaceRecordsError::Derivation(
                    SpaceDerivationError::EntityNotFound(id)
                )) if id == created
            ),
            "alone, the second member names an entity that does not exist"
        );
        let prepared = prepare_batch(&db, NAMESPACE, &batch).unwrap();
        assert!(prepared.iter().all(Result::is_ok));
        assert_eq!(entity_count(&db), 0, "preparing writes nothing");
        assert_eq!(frontier(&db).next_lsn(), 0, "preparing advances no LSN");

        let applied =
            commit_derivations_in(begin(&db), identity(), NAMESPACE, &batch, &keys(), Lsn(7))
                .unwrap();
        assert_eq!(applied.len(), 2);
        let second = applied[1].as_ref().expect("the second member commits");
        assert_eq!(second.outcome().receipt().counts().relations, 1);
        assert_eq!(frontier(&db).next_lsn(), 8);
    }

    #[test]
    fn a_member_the_apply_refuses_is_left_out_and_the_rest_commit() {
        let (_dir, db) = queued_store(&[1, 2]);
        let first = MemoryId::pack(NAMESPACE.raw(), 1, 1);
        let second = MemoryId::pack(NAMESPACE.raw(), 2, 1);
        let batch = [
            relation_about(first, EntityId::from_bytes([0x99; 16])),
            derivation(second),
        ];
        let applied =
            commit_derivations_in(begin(&db), identity(), NAMESPACE, &batch, &keys(), Lsn(7))
                .unwrap();
        assert!(matches!(
            applied.as_slice(),
            [Err(SpaceDerivationError::EntityNotFound(_)), Ok(_)]
        ));
        let txn = db.read_txn().unwrap();
        assert!(
            brain_metadata::read_space_derivation_receipt(&txn, identity(), batch[0].origin())
                .unwrap()
                .is_none(),
            "the refused member leaves no receipt"
        );
        assert!(
            brain_metadata::read_space_derivation_receipt(&txn, identity(), batch[1].origin())
                .unwrap()
                .is_some(),
            "the other member commits"
        );
        drop(txn);
        assert_eq!(frontier(&db).next_lsn(), 8);
    }

    #[test]
    fn a_record_whose_every_member_is_refused_commits_nothing() {
        let (_dir, db) = queued_store(&[1]);
        let batch = [relation_about(
            MemoryId::pack(NAMESPACE.raw(), 1, 1),
            EntityId::from_bytes([0x99; 16]),
        )];
        let applied =
            commit_derivations_in(begin(&db), identity(), NAMESPACE, &batch, &keys(), Lsn(7))
                .unwrap();
        assert!(matches!(
            applied.as_slice(),
            [Err(SpaceDerivationError::EntityNotFound(_))]
        ));
        assert_eq!(entity_count(&db), 0);
        assert_eq!(
            frontier(&db).next_lsn(),
            0,
            "a record with no applied member advances no LSN"
        );
    }

    #[test]
    fn derivations_refuse_a_batch_of_another_owner() {
        let (_dir, db) = queued_store(&[1]);
        let batch = [derivation(MemoryId::pack(NAMESPACE.raw(), 1, 1))];
        assert!(matches!(
            prepare_batch(&db, NamespaceId(8), &batch),
            Err(ResidentSpaceRecordsError::Derivation(
                SpaceDerivationError::Corruption(SpaceDerivationCorruption::WrongOwner)
            ))
        ));
        assert!(matches!(
            commit_derivations_in(
                begin(&db),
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
        let settled = {
            let settlement = DerivationSettlement::Abandoned {
                cause: brain_metadata::FailureCause::RetryExhausted,
                reason: "fixture extraction failure".into(),
            };
            SpaceDerivation::new(
                identity(),
                NAMESPACE,
                DerivationOrigin::Extraction { memory_id: first },
                Some(SUBJECT),
                SessionId(1),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    AT,
                )
                .unwrap(),
                settlement,
            )
        }
        .unwrap();
        brain_metadata::commit_space_derivation(
            db.statement_write_txn().unwrap(),
            &settled,
            &keys(),
            Lsn(5),
        )
        .unwrap();
        let remaining = derivation_queue_in(&db, 8).unwrap();
        assert_eq!(remaining.len(), 2);
        assert!(remaining
            .iter()
            .all(|&(id, enqueued)| id != first && enqueued == AT));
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
fn a_future_accelerator_cannot_supply_historical_membership() {
    use crate::executor::resident_space_vectors::fixture::{id, keys, Generation, Memory, AT};

    let generation = Generation::new(1);
    let owner = generation.identity;
    generation.add(&[Memory::new(1, [1.0; VECTOR_DIM])]);
    let write = generation.db.write_txn().unwrap();
    write
        .open_table(NEXT_LSN_TABLE)
        .unwrap()
        .insert((), 4)
        .unwrap();
    write.commit().unwrap();
    let txn = generation.db.read_txn().unwrap();
    let phase = RecordsPhaseSnapshot {
        txn: &txn,
        identity: owner,
        namespace: NAMESPACE,
    };
    let scope = phase.scope();
    let keys = keys();
    let deadline = QueryDeadline::new(
        Instant::now() + Duration::from_secs(10),
        Arc::new(std::sync::atomic::AtomicBool::new(false)),
    );
    let policy = || RecallReadPolicy::new(&keys, &|_, _| true, &|_| true, &deadline, AT);
    let at =
        |cutoff| ResidentRecallRead::open(&txn, scope, policy().with_record_as_of(cutoff)).unwrap();
    let current = at(None);
    let historical = at(Some(AT));
    assert!(current.current_accelerator(&phase, owner, Lsn(3)).is_ok());
    for through in [2, 4] {
        assert!(matches!(
            current.current_accelerator(&phase, owner, Lsn(through)),
            Err(RequiredResidentReadError::Publication)
        ));
    }
    assert!(matches!(
        historical.current_accelerator(&phase, owner, Lsn(3)),
        Err(RequiredResidentReadError::Publication)
    ));
    assert!(matches!(
        current.current_accelerator(&phase, fixture_identity(), Lsn(3)),
        Err(RequiredResidentReadError::WrongGeneration)
    ));

    let mut budget = historical.cursor_budget(8, 128);
    let primary = historical
        .required_pin(ResidentReadFamily::Sources)
        .unwrap();
    assert!(primary
        .required_source(id(1), &mut budget)
        .unwrap()
        .is_some());
    assert!(matches!(
        primary.required_source(id(2), &mut budget),
        Err(ScopedReadError::MissingSource(_))
    ));

    let forgotten = std::collections::HashSet::from([id(1)]);
    let pin = ScopedRead::open(
        &txn,
        scope,
        None,
        None,
        ReadAdmission::new(&keys, &|_, _| true, &|_| true).excluding(Some(&forgotten)),
    )
    .unwrap();
    let overlay_read = ResidentRecallRead::from_pin(&phase, &pin, policy()).unwrap();
    assert!(overlay_read
        .current_accelerator(&phase, owner, Lsn(3))
        .is_ok());
    assert!(overlay_read
        .scoped()
        .required_source(id(1), &mut budget)
        .unwrap()
        .is_none());
}

mod inspection {
    use brain_metadata::tables::memory_artifacts::{ArtifactSection, ARTIFACT_SECTIONS_TABLE};
    use brain_metadata::tables::memory_payload::put_artifacts_self_scoped;
    use brain_metadata::test_support::graph_with_nodes_and_edges;
    use brain_metadata::{ArtifactBundle, MemoryPayload, SpacePlacements};
    use brain_protocol::envelope::response::EncodeStageArtifact;
    use brain_storage::NamespacePaths;

    use super::*;
    use crate::executor::resident_space_vectors::fixture::{axis, id, keys, Generation, Memory};

    /// Seal `written` as memory 1's artifacts in its resident generation and
    /// then hand the artifact table to `tamper` in the same transaction.
    fn seal_artifacts(
        records: &ResidentSpaceRecords,
        dir: &tempfile::TempDir,
        written: ArtifactBundle,
        tamper: impl FnOnce(&mut redb::Table<[u8; 17], MemoryPayload>),
    ) {
        let identity = records.identity();
        let namespace = NamespacePaths::at(dir.path(), identity.namespace());
        let control = MetadataDb::open(namespace.metadata_db()).unwrap();
        let placement = SpacePlacements::new(control.db(), identity.namespace(), NonZeroU64::MIN)
            .unwrap()
            .lookup(identity.space())
            .unwrap()
            .unwrap();
        let writer = records.try_write(identity).unwrap();
        writer
            .resident()
            .commit_usage(placement, std::convert::identity, |txn| {
                put_artifacts_self_scoped(&txn, Some(&keys()), id(1), written)?;
                tamper(&mut txn.open_table(ARTIFACT_SECTIONS_TABLE).unwrap());
                txn.commit().map_err(MetadataDbError::from)?;
                Ok(())
            })
            .unwrap();
    }

    fn graph_bundle() -> ArtifactBundle {
        ArtifactBundle::of_outputs(EncodeStageArtifact {
            graph: Some(graph_with_nodes_and_edges()),
            ..EncodeStageArtifact::default()
        })
    }

    /// A resident inspection reads a memory's artifacts as the typed bundle
    /// that was written: its graph's nodes and edges, ids included, equal.
    #[test]
    fn a_resident_inspection_reads_a_graph_artifact_with_nodes_equal() {
        let (records, dir) = Generation::resident(&[Memory::new(1, axis(0))], "river");
        let identity = records.identity();
        let written = graph_bundle();
        seal_artifacts(&records, &dir, written.clone(), |_| {});

        let (text, _, artifact, _, _) = records
            .try_read(identity)
            .unwrap()
            .inspect_memory(id(1), NonZeroUsize::MIN, |_| Ok(keys()))
            .unwrap()
            .expect("the memory is resident")
            .into_parts();
        assert_eq!(text, "river");
        let artifact = artifact.expect("the memory's artifacts are present");
        assert_eq!(artifact, written);
        assert_eq!(artifact.graph(), Some(&graph_with_nodes_and_edges()));
    }

    /// A resident inspection whose graph section no longer opens is refused
    /// as unreadable — never answered as a memory with no artifacts.
    #[test]
    fn a_resident_inspection_of_an_unreadable_artifact_is_refused() {
        let (records, dir) = Generation::resident(&[Memory::new(1, axis(0))], "river");
        let identity = records.identity();
        seal_artifacts(&records, &dir, graph_bundle(), |table| {
            let key = ArtifactSection::Graph.key(id(1));
            let truncated = match table
                .get(key)
                .unwrap()
                .expect("the graph section is stored")
                .value()
            {
                MemoryPayload::Subject(mut sealed) => {
                    sealed.ciphertext.truncate(sealed.ciphertext.len() / 2);
                    MemoryPayload::Subject(sealed)
                }
                MemoryPayload::Space(mut sealed) => {
                    sealed.ciphertext.truncate(sealed.ciphertext.len() / 2);
                    MemoryPayload::Space(sealed)
                }
            };
            table.insert(key, truncated).unwrap();
        });

        let inspection =
            records
                .try_read(identity)
                .unwrap()
                .inspect_memory(id(1), NonZeroUsize::MIN, |_| Ok(keys()));
        assert!(
            matches!(
                inspection,
                Err(ResidentSpaceRecordsError::Payload(
                    MemoryPayloadError::Unreadable
                ))
            ),
            "an unreadable graph section refuses the inspection"
        );
    }
}
