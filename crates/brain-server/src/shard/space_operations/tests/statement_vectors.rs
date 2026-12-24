use brain_core::nodes::statement::{EvidenceEntry, EvidenceRef, Statement, SubjectRef};
use brain_core::{
    Polarity, PredicateId, SourceGroup, StatementObject, StatementValue, WriterChannel,
};
use brain_metadata::space_stats::statement_snapshot;
use brain_metadata::statement::StatementEligibility;
use brain_metadata::tables::scope::RowScope;
use brain_metadata::tables::statement::{metadata_from_statement, StatementMetadata};
use brain_metadata::{work_pending_get, SpaceWork, StatementMaintainers};
use brain_planner::executor::{
    quantize, reduce, ResidentSpaceVectors, StatementVectorRow, StatementVectorWidth,
    StatementWarmStep,
};
use brain_protocol::{
    RequestBody, StatementCreateRequest, StatementKindWire, StatementObjectWire, StatementValueWire,
};
use redb::ReadableTable;
use tracing::Instrument;

use super::super::registry::LaneArrival;
use super::*;

fn statement_hint(fixture: &Fixture) -> bool {
    let control = fixture.stores.get(fixture.namespace).unwrap();
    let txn = control.read_txn().unwrap();
    work_pending_get(&txn, fixture.first.space())
        .unwrap()
        .is_some_and(|hint| hint.is_pending(SpaceWork::StatementVectors))
}

#[test]
fn encode_marks_no_statement_vector_hint() {
    let mut schema = format!("namespace {NAMESPACE}\n");
    for name in brain_metadata::test_support::FIXTURE_ENTITY_TYPES {
        schema.push_str(&format!("define entity_type {name} {{}}\n"));
    }
    schema.push_str("define predicate located_in { kind: Fact object: Value<text> }\n");
    let fixture = Fixture::with_space_schema(&schema);
    run_on_shard(move || async move {
        let (wal, drain) = channel_wal_sink();
        let settings = StatementVectorSettings::new(
            StatementVectorWidth::new(256).unwrap(),
            NonZeroUsize::MIN,
            NonZeroUsize::MIN,
        )
        .unwrap();
        let shard = Arc::new(StatementVectorShard::new(
            Arc::new(StatementVectorDirectory::new(2)),
            settings,
        ));
        let owner = Arc::new(
            SpaceOperations::new(
                fixture.stores.clone(),
                Some(fixture.keys.clone()),
                wal,
                RedbCommittedWatermark::new(),
            )
            .unwrap()
            .with_statement_vectors(Some(shard)),
        );
        let wakes = owner.statement_vector_input();
        let target = derivation::target(&fixture, fixture.first);
        derivation::encode(&fixture, &owner, &drain, 1, 1).await;
        assert!(
            !statement_hint(&fixture),
            "ENCODE marked statement-vector work"
        );
        assert_eq!(wakes.try_recv(), Err(flume::TryRecvError::Empty));

        let caller = fixture.caller(fixture.first, Some(SubjectId::from_bytes([9; 16])));
        let concept = derivation::organization_type(&owner, &caller).await;
        let graph_write = glommio::spawn_local(
            owner
                .clone()
                .write_graph(
                    caller.clone().with_operation_key([4; 16]),
                    RequestBody::EntityCreate(brain_protocol::EntityCreateRequest {
                        entity_type_id: concept,
                        canonical_name: "Acme Corporation".into(),
                        aliases: Vec::new(),
                        attributes_blob: Vec::new(),
                        session_id: 0,
                        act_as: None,
                    }),
                )
                .in_current_span(),
        );
        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(2));
        let ResponseBody::EntityCreate(entity) = graph_write.await.unwrap() else {
            panic!("ENTITY_CREATE must return an entity ID");
        };
        assert!(owner
            .clone()
            .statement_embed_load(target, NonZeroUsize::MIN)
            .await
            .unwrap()
            .is_empty());
        assert!(!statement_hint(&fixture));
        assert_eq!(wakes.try_recv(), Ok(()));
        assert_eq!(wakes.try_recv(), Err(flume::TryRecvError::Empty));

        let claim = glommio::spawn_local(
            owner
                .clone()
                .write_claim(
                    caller.with_operation_key([5; 16]),
                    RequestBody::StatementCreate(StatementCreateRequest {
                        kind: StatementKindWire::Fact,
                        subject: entity.entity_id,
                        predicate: format!("{NAMESPACE}:located_in"),
                        object: StatementObjectWire::Value(StatementValueWire::Text(
                            "Springfield".into(),
                        )),
                        confidence: 0.9,
                        evidence: brain_protocol::EvidenceRefWire::Inline(vec![fixture
                            .memory(1)
                            .to_be_bytes()]),
                        extractor_id: 0,
                        valid_from_unix_nanos: 0,
                        valid_to_unix_nanos: 0,
                        event_at_unix_nanos: 0,
                        schema_version: 0,
                        session_id: 0,
                        act_as: None,
                    }),
                )
                .in_current_span(),
        );
        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(3));
        let created = claim.await.unwrap();
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let read = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap()
            .read()
            .unwrap();
        let source = read
            .records()
            .with_scoped_snapshot(unavailable, |txn, scope| {
                let claims = statement_snapshot(txn).map_err(unavailable)?;
                let row = claims
                    .get(created.statement_id)
                    .map_err(unavailable)?
                    .unwrap()
                    .value();
                Ok(StatementEligibility::for_embedding(&row, scope).map(|(_, memory)| memory))
            })
            .unwrap();
        assert_eq!(source, Some(fixture.memory(1)));
        drop(read);
        assert!(statement_hint(&fixture));
        assert_eq!(wakes.try_recv(), Ok(()));
        assert_eq!(wakes.try_recv(), Err(flume::TryRecvError::Empty));
        owner.close().await;
    });
}

fn commit_row(db: &MetadataDb, row: &StatementMetadata) {
    let txn = db.statement_write_txn().unwrap();
    txn.open_statement_rows_mut()
        .unwrap()
        .put_graph_row(&row.statement_id_bytes, row)
        .unwrap();
    txn.commit().unwrap();
}

#[test]
fn edited_statement_leaves_the_resident_set() {
    let fixture = Fixture::new();
    let directory = Arc::new(StatementVectorDirectory::new(2));
    let db = MetadataDb::open(fixture._root.path().join("statement-edits.redb"))
        .unwrap()
        .with_statement_maintainers(Arc::new(StatementMaintainers::new(
            Vec::new(),
            vec![directory.clone()],
            8,
        )));
    let scope = RowScope::new(fixture.namespace, fixture.first.space());
    let id = StatementId::new();
    let memory = fixture.memory(1);
    let row = |text: &str, confidence| {
        metadata_from_statement(
            &Statement::new_root(
                id,
                StatementKind::Fact,
                SubjectRef::Memory(memory),
                PredicateId::from(1),
                StatementObject::Value(StatementValue::Text(text.into())),
                Polarity::Affirmed,
                TrustTier::Observed,
                WriterChannel::first_party(1),
                confidence,
                EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
                    memory,
                    SourceGroup::from_group_id(1),
                    0.9,
                    1,
                    ExtractorId::from(0),
                )]),
                ExtractorId::from(0),
                1,
                1,
            ),
            scope,
        )
    };
    let initial = row("Springfield", 0.9);
    assert!(StatementEligibility::for_embedding(&initial, scope).is_some());
    commit_row(&db, &initial);

    let next = SpaceIdentity::new(
        fixture.first.namespace(),
        fixture.first.space(),
        uuid::Uuid::new_v4(),
    )
    .unwrap();
    let machine = brain_core::bounds::active();
    let store = RegistryBounds::for_shard(machine, machine.requests_per_shard).slot_store();
    let sets = [fixture.first, next].map(|identity| {
        let vectors = ResidentSpaceVectors::new(identity, store);
        let width = StatementVectorWidth::new(256).unwrap();
        assert_eq!(
            vectors.statements().begin_warm(NonZeroUsize::MIN, width, 1),
            StatementWarmStep::Continue
        );
        let vector = quantize(&reduce(&VECTOR, width).unwrap());
        assert_eq!(
            vectors.statements().absorb_page(
                vec![StatementVectorRow::new(id, [1; 16], vector)],
                true,
                1
            ),
            StatementWarmStep::Published { rows: 1 }
        );
        directory.bind(fixture.namespace, identity, &vectors);
        vectors
    });
    commit_row(&db, &row("Springfield", 0.8));
    assert_eq!(sets.each_ref().map(|set| set.statements().len()), [1, 1]);

    commit_row(&db, &row("Shelbyville", 0.8));
    assert_eq!(sets.each_ref().map(|set| set.statements().len()), [0, 0]);
}

#[test]
fn statement_embed_claim_queues_behind_a_client_write_holding_the_space() {
    let mut schema = format!("namespace {NAMESPACE}\n");
    for name in brain_metadata::test_support::FIXTURE_ENTITY_TYPES {
        schema.push_str(&format!("define entity_type {name} {{}}\n"));
    }
    let fixture = Fixture::with_space_schema(&schema);
    run_on_shard(move || async move {
        let (wal, drain) = channel_wal_sink();
        let owner = || {
            let settings = StatementVectorSettings::new(
                StatementVectorWidth::new(256).unwrap(),
                NonZeroUsize::MIN,
                NonZeroUsize::MIN,
            )
            .unwrap();
            let shard = Arc::new(StatementVectorShard::new(
                Arc::new(StatementVectorDirectory::new(2)),
                settings,
            ));
            Arc::new(
                SpaceOperations::new(
                    fixture.stores.clone(),
                    Some(fixture.keys.clone()),
                    wal.clone(),
                    RedbCommittedWatermark::new(),
                )
                .unwrap()
                .with_statement_vectors(Some(shard)),
            )
        };
        let seed = owner();
        derivation::encode(&fixture, &seed, &drain, 1, 2).await;
        seed.close().await;

        // One statement waits in the space's statement-embed queue.
        let scope = RowScope::new(fixture.namespace, fixture.first.space());
        let id = StatementId::new();
        let memory = fixture.memory(1);
        let records = MetadataDb::open(fixture.frame_paths(fixture.first).records())
            .unwrap()
            .with_statement_maintainers(Arc::new(StatementMaintainers::new(
                vec![Arc::new(brain_metadata::StatementVectorMaintainer)],
                Vec::new(),
                8,
            )));
        commit_row(
            &records,
            &metadata_from_statement(
                &Statement::new_root(
                    id,
                    StatementKind::Fact,
                    SubjectRef::Memory(memory),
                    PredicateId::from(1),
                    StatementObject::Value(StatementValue::Text("Springfield".into())),
                    Polarity::Affirmed,
                    TrustTier::Observed,
                    WriterChannel::first_party(1),
                    0.9,
                    EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
                        memory,
                        SourceGroup::from_group_id(1),
                        0.9,
                        1,
                        ExtractorId::from(0),
                    )]),
                    ExtractorId::from(0),
                    1,
                    1,
                ),
                scope,
            ),
        );
        drop(records);

        let owner = owner();
        let target = derivation::target(&fixture, fixture.first);
        let caller = fixture.caller(fixture.first, Some(SubjectId::from_bytes([9; 16])));
        let concept = derivation::organization_type(&owner, &caller).await;
        let organization = |key: [u8; 16], name: &str| {
            glommio::spawn_local(
                owner
                    .clone()
                    .write_graph(
                        caller.clone().with_operation_key(key),
                        RequestBody::EntityCreate(brain_protocol::EntityCreateRequest {
                            entity_type_id: concept,
                            canonical_name: name.into(),
                            aliases: Vec::new(),
                            attributes_blob: Vec::new(),
                            session_id: 0,
                            act_as: None,
                        }),
                    )
                    .in_current_span(),
            )
        };

        let admissions = owner.registry.observe_admissions();
        // A client write holds the space's single writer while its record
        // waits on the log.
        let holding = organization([6; 16], "Globex Corporation");
        let held_record = drain.recv_async().await.unwrap();
        assert_eq!(
            admissions.recv_async().await,
            Ok(LaneArrival::Lane(JobClass::Foreground))
        );

        // The worker's claim lines up behind it on the space's write lane.
        let load = owner
            .clone()
            .statement_embed_load(target, NonZeroUsize::MIN);
        tokio::pin!(load);
        let admitted = tokio::select! {
            biased;
            load = &mut load => panic!(
                "the statement-vector claim finished while a client write held the space: {:?}",
                load.map(|load| load.jobs().len())
            ),
            admitted = admissions.recv_async() => admitted,
        };
        assert_eq!(admitted, Ok(LaneArrival::Lane(JobClass::Background)));

        // A client write arriving behind the claim is served after it.
        let behind = organization([7; 16], "Initech");
        assert_eq!(
            admissions.recv_async().await,
            Ok(LaneArrival::Lane(JobClass::Foreground))
        );
        deliver(held_record, &owner, Lsn(3));
        holding.await.unwrap();
        let load = load.await.unwrap();
        let claimed: Vec<_> = load
            .jobs()
            .iter()
            .map(|job| job.id())
            .chain(load.withdrawn().iter().map(|&(id, _)| id))
            .collect();
        assert_eq!(claimed, vec![id]);
        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(4));
        behind.await.unwrap();
        assert!(matches!(
            admissions.try_recv(),
            Err(flume::TryRecvError::Empty)
        ));
        owner.close().await;
    });
}

/// An owner serving statement vectors that claims up to two per batch.
fn serving_statement_vectors(
    fixture: &Fixture,
    wal: Arc<brain_ops::writer::ChannelWalSink>,
) -> Arc<SpaceOperations> {
    Arc::new(statement_vector_owner(fixture, wal))
}

/// An owner serving statement vectors that stops between storing statement
/// vectors and acknowledging on store those visible to recall, as a crash
/// there leaves them.
fn crashing_before_statement_visibility_ack(
    fixture: &Fixture,
    wal: Arc<brain_ops::writer::ChannelWalSink>,
) -> Arc<SpaceOperations> {
    let mut owner = statement_vector_owner(fixture, wal);
    owner.stops_before_statement_visibility_ack = true;
    Arc::new(owner)
}

fn statement_vector_owner(
    fixture: &Fixture,
    wal: Arc<brain_ops::writer::ChannelWalSink>,
) -> SpaceOperations {
    let settings = StatementVectorSettings::new(
        StatementVectorWidth::new(256).unwrap(),
        NonZeroUsize::new(2).unwrap(),
        NonZeroUsize::MIN,
    )
    .unwrap();
    let shard = Arc::new(StatementVectorShard::new(
        Arc::new(StatementVectorDirectory::new(2)),
        settings,
    ));
    SpaceOperations::new(
        fixture.stores.clone(),
        Some(fixture.keys.clone()),
        wal,
        RedbCommittedWatermark::new(),
    )
    .unwrap()
    .with_statement_vectors(Some(shard))
}

/// A client ENTITY_CREATE of a named organization, running on the shard.
fn create_organization(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    concept: u32,
    key: [u8; 16],
    name: &str,
) -> glommio::Task<Result<ResponseBody, OpError>> {
    let caller = fixture.caller(fixture.first, Some(SubjectId::from_bytes([9; 16])));
    glommio::spawn_local(
        owner
            .clone()
            .write_graph(
                caller.with_operation_key(key),
                RequestBody::EntityCreate(brain_protocol::EntityCreateRequest {
                    entity_type_id: concept,
                    canonical_name: name.into(),
                    aliases: Vec::new(),
                    attributes_blob: Vec::new(),
                    session_id: 0,
                    act_as: None,
                }),
            )
            .in_current_span(),
    )
}

#[test]
fn statement_visibility_ack_queues_behind_a_client_write_holding_the_space() {
    let fixture = Fixture::with_statement_vector_assertions();
    run_on_shard(move || async move {
        let (wal, drain) = channel_wal_sink();
        let owner = serving_statement_vectors(&fixture, wal);
        let seeded =
            derivation::statement_vectors_awaiting_visibility(&fixture, &owner, &drain, 2).await;
        let pending = derivation::statement_vector_stage_pending(&fixture, &owner).await;
        let target = derivation::target(&fixture, fixture.first);
        let caller = fixture.caller(fixture.first, Some(SubjectId::from_bytes([9; 16])));
        let concept = derivation::organization_type(&owner, &caller).await;

        let admissions = owner.registry.observe_admissions();
        // A client write holds the space's single writer while its record
        // waits on the log.
        let holding = create_organization(&fixture, &owner, concept, [6; 16], "Globex Corporation");
        let held_record = drain.recv_async().await.unwrap();
        assert_eq!(
            admissions.recv_async().await,
            Ok(LaneArrival::Lane(JobClass::Foreground))
        );

        // The warm's acknowledgement lines up behind it on the write lane.
        let warm = owner.clone().warm_statement_vectors(target);
        tokio::pin!(warm);
        let admitted = tokio::select! {
            biased;
            warm = &mut warm => panic!(
                "the visibility acknowledgement finished while a client write held the space: \
                 {warm:?}"
            ),
            admitted = admissions.recv_async() => admitted,
        };
        assert_eq!(admitted, Ok(LaneArrival::Lane(JobClass::Background)));
        assert_eq!(
            derivation::awaiting_visibility(&fixture, &owner).await,
            vec![seeded.stored]
        );

        // A client write arriving behind the acknowledgement starts ahead of
        // it: its record reaches the log while the acknowledgement waits.
        let behind = create_organization(&fixture, &owner, concept, [7; 16], "Initech");
        assert_eq!(
            admissions.recv_async().await,
            Ok(LaneArrival::Lane(JobClass::Foreground))
        );
        deliver(held_record, &owner, Lsn(seeded.next_lsn));
        holding.await.unwrap();
        let behind_record = tokio::select! {
            biased;
            warm = &mut warm => panic!(
                "the visibility acknowledgement finished ahead of the client write behind it: \
                 {warm:?}"
            ),
            record = drain.recv_async() => record.unwrap(),
        };
        deliver(behind_record, &owner, Lsn(seeded.next_lsn + 1));
        behind.await.unwrap();
        warm.await.unwrap();
        assert!(derivation::awaiting_visibility(&fixture, &owner)
            .await
            .is_empty());
        assert_eq!(
            derivation::statement_vector_stage_pending(&fixture, &owner).await,
            pending - 1,
            "the ENCODE waiting on the stored vector's visibility completes its stage"
        );
        assert!(matches!(
            admissions.try_recv(),
            Err(flume::TryRecvError::Empty)
        ));
        owner.close().await;
    });
}

#[test]
fn statement_visibility_ack_invalidates_a_set_behind_the_stored_revision() {
    let fixture = Fixture::with_statement_vector_assertions();
    run_on_shard(move || async move {
        let (wal, drain) = channel_wal_sink();
        let owner = serving_statement_vectors(&fixture, wal);
        let seeded =
            derivation::statement_vectors_awaiting_visibility(&fixture, &owner, &drain, 2).await;
        let target = derivation::target(&fixture, fixture.first);
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let published = owner.registry.resident(key).unwrap();

        let admissions = owner.registry.observe_admissions();
        // A statement-vector write that changes the stored revision holds the
        // space while its record waits on the log.
        let claimed = seeded.claimed;
        let store = glommio::spawn_local(owner.clone().store_statement_vectors(
            target,
            derivation::SEEDED_MODEL,
            vec![
                brain_workers::workers::space_statement_vectors::EmbeddedStatement::new(
                    claimed.id(),
                    claimed.token(),
                    claimed.sealed_under(),
                    Box::new(VECTOR),
                ),
            ],
            Vec::new(),
        ));
        let store_record = drain.recv_async().await.unwrap();
        assert_eq!(
            admissions.recv_async().await,
            Ok(LaneArrival::Lane(JobClass::Background))
        );

        // The warm's acknowledgement waits in line for the lane's background
        // seat behind it.
        let warm = owner.clone().warm_statement_vectors(target);
        tokio::pin!(warm);
        let admitted = tokio::select! {
            biased;
            warm = &mut warm => panic!(
                "the visibility acknowledgement finished while a write held the space: {warm:?}"
            ),
            admitted = admissions.recv_async() => admitted,
        };
        assert_eq!(admitted, Ok(LaneArrival::SeatLine));

        // The resident set falls behind the stored revision, as a warm that
        // read an older snapshot leaves it.
        let statements = published.vectors().statements();
        let revision = statements
            .warm_revision()
            .expect("the warm published the set");
        assert!(statements.holds(seeded.stored));
        statements.invalidate();
        let width = StatementVectorWidth::new(256).unwrap();
        assert_eq!(
            statements.begin_warm(NonZeroUsize::new(16).unwrap(), width, 1),
            StatementWarmStep::Continue
        );
        let row = StatementVectorRow::new(
            seeded.stored,
            derivation::SEEDED_MODEL,
            quantize(&reduce(&VECTOR, width).unwrap()),
        );
        assert_eq!(
            statements.absorb_page(vec![row], true, revision - 1),
            StatementWarmStep::Published { rows: 1 }
        );

        deliver(store_record, &owner, Lsn(seeded.next_lsn));
        assert_eq!(store.await.unwrap(), 1);
        warm.await.unwrap();
        assert_eq!(
            admissions.recv_async().await,
            Ok(LaneArrival::Lane(JobClass::Background))
        );
        assert_eq!(statements.warm_revision(), None, "the set warms again");
        assert!(derivation::awaiting_visibility(&fixture, &owner)
            .await
            .contains(&seeded.stored));
        drop(published);
        owner.close().await;
    });
}

#[test]
fn a_job_waiting_for_the_background_seat_holds_no_publication() {
    let fixture = Fixture::with_statement_vector_assertions();
    run_on_shard(move || async move {
        let (wal, drain) = channel_wal_sink();
        let owner = serving_statement_vectors(&fixture, wal);
        let seeded =
            derivation::statement_vectors_awaiting_visibility(&fixture, &owner, &drain, 2).await;
        let target = derivation::target(&fixture, fixture.first);
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let published = owner.registry.resident(key).unwrap();

        let admissions = owner.registry.observe_admissions();
        // A background write holds the lane's background seat while its
        // record waits on the log.
        let claimed = seeded.claimed;
        let store = glommio::spawn_local(owner.clone().store_statement_vectors(
            target,
            derivation::SEEDED_MODEL,
            vec![
                brain_workers::workers::space_statement_vectors::EmbeddedStatement::new(
                    claimed.id(),
                    claimed.token(),
                    claimed.sealed_under(),
                    Box::new(VECTOR),
                ),
            ],
            Vec::new(),
        ));
        let store_record = drain.recv_async().await.unwrap();
        assert_eq!(
            admissions.recv_async().await,
            Ok(LaneArrival::Lane(JobClass::Background))
        );
        let holders = Arc::strong_count(&published);

        // A second background job waits in line for the seat. While it waits
        // it holds no reference to the generation's publication, so a delete
        // or eviction ahead of it can close the generation's records.
        let warm = owner.clone().warm_statement_vectors(target);
        tokio::pin!(warm);
        let admitted = tokio::select! {
            biased;
            warm = &mut warm => panic!(
                "the second background job finished while a write held the seat: {warm:?}"
            ),
            admitted = admissions.recv_async() => admitted,
        };
        assert_eq!(admitted, Ok(LaneArrival::SeatLine));
        assert_eq!(
            Arc::strong_count(&published),
            holders,
            "a job waiting in the seat line holds the publication"
        );

        deliver(store_record, &owner, Lsn(seeded.next_lsn));
        assert_eq!(store.await.unwrap(), 1);
        warm.await.unwrap();
        drop(published);
        owner.close().await;
    });
}

#[test]
fn stored_statement_vectors_of_a_set_over_capacity_are_visible_and_settle_their_writes() {
    let fixture = Fixture::with_statement_vector_assertions();
    run_on_shard(move || async move {
        let (wal, drain) = channel_wal_sink();
        let owner = serving_statement_vectors(&fixture, wal);
        let seeded =
            derivation::statement_vectors_awaiting_visibility(&fixture, &owner, &drain, 2).await;
        assert!(derivation::statement_vector_stage_pending(&fixture, &owner).await >= 2);
        let target = derivation::target(&fixture, fixture.first);
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let published = owner.registry.resident(key).unwrap();

        // The generation holds more stored vectors than its resident set may:
        // the warm settles the set over capacity and recall ranks without it.
        let statements = published.vectors().statements();
        let width = StatementVectorWidth::new(256).unwrap();
        assert_eq!(
            statements.begin_warm(NonZeroUsize::MIN, width, 2),
            StatementWarmStep::OverCapacity
        );

        // The worker's warm acknowledges the vector stored before the set
        // settled over capacity.
        owner.clone().warm_statement_vectors(target).await.unwrap();
        assert!(
            derivation::awaiting_visibility(&fixture, &owner)
                .await
                .is_empty(),
            "a vector stored before the set settled over capacity stays awaiting visibility"
        );
        assert_eq!(
            derivation::statement_vector_stage_pending(&fixture, &owner).await,
            1,
            "the ENCODE waiting on the stored vector completes its StatementVectors stage"
        );

        // A vector stored while the set is over capacity is visible at once.
        let claimed = seeded.claimed;
        let store = glommio::spawn_local(owner.clone().store_statement_vectors(
            target,
            derivation::SEEDED_MODEL,
            vec![
                brain_workers::workers::space_statement_vectors::EmbeddedStatement::new(
                    claimed.id(),
                    claimed.token(),
                    claimed.sealed_under(),
                    Box::new(VECTOR),
                ),
            ],
            Vec::new(),
        ));
        deliver(
            drain.recv_async().await.unwrap(),
            &owner,
            Lsn(seeded.next_lsn),
        );
        assert_eq!(store.await.unwrap(), 1);
        assert!(
            derivation::awaiting_visibility(&fixture, &owner)
                .await
                .is_empty(),
            "a vector stored while the set is over capacity awaits visibility"
        );
        assert_eq!(
            derivation::statement_vector_stage_pending(&fixture, &owner).await,
            0,
            "every ENCODE completes its StatementVectors stage"
        );
        drop(published);
        owner.close().await;
    });
}

#[test]
fn a_stored_statement_vector_that_overflows_the_warm_set_is_visible_and_settles_its_write() {
    let fixture = Fixture::with_statement_vector_assertions();
    run_on_shard(move || async move {
        let (wal, drain) = channel_wal_sink();
        let owner = serving_statement_vectors(&fixture, wal);
        let seeded =
            derivation::statement_vectors_awaiting_visibility(&fixture, &owner, &drain, 2).await;
        let target = derivation::target(&fixture, fixture.first);
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let published = owner.registry.resident(key).unwrap();

        // The worker's warm makes the stored vector resident and visible.
        owner.clone().warm_statement_vectors(target).await.unwrap();
        assert!(derivation::awaiting_visibility(&fixture, &owner)
            .await
            .is_empty());
        assert_eq!(
            derivation::statement_vector_stage_pending(&fixture, &owner).await,
            1
        );

        // The warm set is full: it holds as many vectors as it may.
        let statements = published.vectors().statements();
        let revision = statements
            .warm_revision()
            .expect("the warm published the set");
        statements.invalidate();
        let width = StatementVectorWidth::new(256).unwrap();
        assert_eq!(
            statements.begin_warm(NonZeroUsize::MIN, width, 1),
            StatementWarmStep::Continue
        );
        let row = StatementVectorRow::new(
            seeded.stored,
            derivation::SEEDED_MODEL,
            quantize(&reduce(&VECTOR, width).unwrap()),
        );
        assert_eq!(
            statements.absorb_page(vec![row], true, revision),
            StatementWarmStep::Published { rows: 1 }
        );

        // The next stored vector overflows it: the set settles over capacity
        // and the vector is visible the moment it is stored.
        let claimed = seeded.claimed;
        let store = glommio::spawn_local(owner.clone().store_statement_vectors(
            target,
            derivation::SEEDED_MODEL,
            vec![
                brain_workers::workers::space_statement_vectors::EmbeddedStatement::new(
                    claimed.id(),
                    claimed.token(),
                    claimed.sealed_under(),
                    Box::new(VECTOR),
                ),
            ],
            Vec::new(),
        ));
        deliver(
            drain.recv_async().await.unwrap(),
            &owner,
            Lsn(seeded.next_lsn),
        );
        assert_eq!(store.await.unwrap(), 1);
        assert_eq!(
            statements.state(),
            brain_planner::executor::StatementSetState::OverCapacity
        );
        assert!(
            derivation::awaiting_visibility(&fixture, &owner)
                .await
                .is_empty(),
            "a vector that overflows the warm set awaits visibility"
        );
        assert_eq!(
            derivation::statement_vector_stage_pending(&fixture, &owner).await,
            0,
            "every ENCODE completes its StatementVectors stage"
        );
        drop(published);
        owner.close().await;
    });
}

/// A model other than the one the seeded statement vectors are stored under,
/// as a provider or model change leaves the space's embedder.
const OTHER_MODEL: [u8; 16] = [0x0E; 16];

#[test]
fn a_stored_statement_vector_of_another_model_than_the_warm_set_is_visible_and_settles_its_write() {
    let fixture = Fixture::with_statement_vector_assertions();
    run_on_shard(move || async move {
        let (wal, drain) = channel_wal_sink();
        let owner = serving_statement_vectors(&fixture, wal);
        let seeded =
            derivation::statement_vectors_awaiting_visibility(&fixture, &owner, &drain, 2).await;
        let target = derivation::target(&fixture, fixture.first);
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let published = owner.registry.resident(key).unwrap();

        // The worker's warm makes the seeded model's vector resident.
        owner.clone().warm_statement_vectors(target).await.unwrap();
        assert_eq!(
            derivation::statement_vector_stage_pending(&fixture, &owner).await,
            1
        );
        let statements = published.vectors().statements();
        assert!(statements.holds(seeded.stored));

        // The next vector is stored under another model: the warm set refuses
        // it, and the vector is visible the moment it is stored.
        let claimed = seeded.claimed;
        let store = glommio::spawn_local(owner.clone().store_statement_vectors(
            target,
            OTHER_MODEL,
            vec![
                brain_workers::workers::space_statement_vectors::EmbeddedStatement::new(
                    claimed.id(),
                    claimed.token(),
                    claimed.sealed_under(),
                    Box::new(VECTOR),
                ),
            ],
            Vec::new(),
        ));
        deliver(
            drain.recv_async().await.unwrap(),
            &owner,
            Lsn(seeded.next_lsn),
        );
        assert_eq!(store.await.unwrap(), 1);
        assert_eq!(
            statements.state(),
            brain_planner::executor::StatementSetState::Warm
        );
        assert!(!statements.holds(claimed.id()));
        assert!(
            derivation::awaiting_visibility(&fixture, &owner)
                .await
                .is_empty(),
            "a vector of another model than the warm set's awaits visibility"
        );
        assert_eq!(
            derivation::statement_vector_stage_pending(&fixture, &owner).await,
            0,
            "every ENCODE completes its StatementVectors stage"
        );

        // Recall never ranks it in this set: a cue of its model is refused the
        // vector lane, and a cue of the set's model ranks only the set's vectors.
        let width = StatementVectorWidth::new(256).unwrap();
        let cue = quantize(&reduce(&VECTOR, width).unwrap());
        assert_eq!(
            statements.admission(Some(OTHER_MODEL)),
            brain_planner::executor::StatementVectorAdmission::ModelMismatch
        );
        let ranked: Vec<_> = statements
            .top_k(&cue, derivation::SEEDED_MODEL, 8)
            .hits()
            .iter()
            .map(|&(id, _)| id)
            .collect();
        assert_eq!(ranked, [seeded.stored]);
        drop(published);
        owner.close().await;
    });
}

#[test]
fn a_warm_acknowledges_stored_statement_vectors_of_every_model_and_settles_their_writes() {
    let fixture = Fixture::with_statement_vector_assertions();
    run_on_shard(move || async move {
        let (wal, drain) = channel_wal_sink();
        let owner = serving_statement_vectors(&fixture, wal);
        let seeded =
            derivation::statement_vectors_awaiting_visibility(&fixture, &owner, &drain, 2).await;
        let target = derivation::target(&fixture, fixture.first);
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let published = owner.registry.resident(key).unwrap();
        let statements = published.vectors().statements();
        assert!(statements.is_cold());

        // While the set is cold a vector of another model is stored beside
        // the seeded one; both wait for a warm.
        let claimed = seeded.claimed;
        let store = glommio::spawn_local(owner.clone().store_statement_vectors(
            target,
            OTHER_MODEL,
            vec![
                brain_workers::workers::space_statement_vectors::EmbeddedStatement::new(
                    claimed.id(),
                    claimed.token(),
                    claimed.sealed_under(),
                    Box::new(VECTOR),
                ),
            ],
            Vec::new(),
        ));
        deliver(
            drain.recv_async().await.unwrap(),
            &owner,
            Lsn(seeded.next_lsn),
        );
        assert_eq!(store.await.unwrap(), 1);
        let mut awaiting = derivation::awaiting_visibility(&fixture, &owner).await;
        awaiting.sort();
        let mut both = vec![seeded.stored, claimed.id()];
        both.sort();
        assert_eq!(awaiting, both);

        // The warm makes one model's vectors resident and refuses the other's;
        // its acknowledgement settles both.
        owner.clone().warm_statement_vectors(target).await.unwrap();
        assert_eq!(
            statements.state(),
            brain_planner::executor::StatementSetState::Warm
        );
        let (held, refused, refused_model) = if statements.holds(seeded.stored) {
            (seeded.stored, claimed.id(), OTHER_MODEL)
        } else {
            (claimed.id(), seeded.stored, derivation::SEEDED_MODEL)
        };
        assert!(statements.holds(held));
        assert!(!statements.holds(refused));
        assert!(
            derivation::awaiting_visibility(&fixture, &owner)
                .await
                .is_empty(),
            "the vector of the model the warm set refuses awaits visibility"
        );
        assert_eq!(
            derivation::statement_vector_stage_pending(&fixture, &owner).await,
            0,
            "every ENCODE completes its StatementVectors stage"
        );
        assert_eq!(
            statements.admission(Some(refused_model)),
            brain_planner::executor::StatementVectorAdmission::ModelMismatch
        );
        drop(published);
        owner.close().await;
    });
}

#[test]
fn a_stored_statement_vector_no_resident_set_can_hold_is_visible_and_settles_its_write() {
    let fixture = Fixture::with_statement_vector_assertions();
    run_on_shard(move || async move {
        let (wal, drain) = channel_wal_sink();
        let owner = serving_statement_vectors(&fixture, wal);
        let seeded =
            derivation::statement_vectors_awaiting_visibility(&fixture, &owner, &drain, 2).await;
        let pending = derivation::statement_vector_stage_pending(&fixture, &owner).await;
        let target = derivation::target(&fixture, fixture.first);

        // A vector whose resident prefix is all zeros has no direction to rank
        // by: no resident set ever holds it, so it is visible the moment it is
        // stored, even while the set is cold.
        let claimed = seeded.claimed;
        let store = glommio::spawn_local(owner.clone().store_statement_vectors(
            target,
            derivation::SEEDED_MODEL,
            vec![
                brain_workers::workers::space_statement_vectors::EmbeddedStatement::new(
                    claimed.id(),
                    claimed.token(),
                    claimed.sealed_under(),
                    Box::new([0.0; brain_core::VECTOR_DIM]),
                ),
            ],
            Vec::new(),
        ));
        deliver(
            drain.recv_async().await.unwrap(),
            &owner,
            Lsn(seeded.next_lsn),
        );
        assert_eq!(store.await.unwrap(), 1);
        assert_eq!(
            derivation::awaiting_visibility(&fixture, &owner).await,
            vec![seeded.stored],
            "a vector no resident set can hold awaits visibility"
        );
        assert_eq!(
            derivation::statement_vector_stage_pending(&fixture, &owner).await,
            pending - 1,
            "the ENCODE waiting on it completes its StatementVectors stage"
        );
        owner.close().await;
    });
}

/// Seeds a crashed process's space with two stored statement vectors whose
/// writes still wait on their visibility: the seeded vector, stored while the
/// resident set was cold, and a vector whose resident prefix is all zeros,
/// whose acknowledgement on store the crash lost. Answers the restarted owner,
/// the seeded statement, the all-zero vector's statement and the writes then
/// still waiting on a statement-vector stage.
async fn restarted_after_a_lost_unholdable_acknowledgement(
    fixture: &Fixture,
) -> (
    Arc<SpaceOperations>,
    flume::Receiver<WalAppendMessage>,
    StatementId,
    StatementId,
    u64,
) {
    let (wal, drain) = channel_wal_sink();
    let crashed = crashing_before_statement_visibility_ack(fixture, wal);
    let seeded =
        derivation::statement_vectors_awaiting_visibility(fixture, &crashed, &drain, 2).await;
    let target = derivation::target(fixture, fixture.first);
    let claimed = seeded.claimed;
    let store = glommio::spawn_local(crashed.clone().store_statement_vectors(
        target,
        derivation::SEEDED_MODEL,
        vec![
            brain_workers::workers::space_statement_vectors::EmbeddedStatement::new(
                claimed.id(),
                claimed.token(),
                claimed.sealed_under(),
                Box::new([0.0; brain_core::VECTOR_DIM]),
            ),
        ],
        Vec::new(),
    ));
    deliver(
        drain.recv_async().await.unwrap(),
        &crashed,
        Lsn(seeded.next_lsn),
    );
    assert_eq!(store.await.unwrap(), 1);
    let mut awaiting = derivation::awaiting_visibility(fixture, &crashed).await;
    awaiting.sort();
    let mut both = vec![seeded.stored, claimed.id()];
    both.sort();
    assert_eq!(awaiting, both, "the crash lost the store's acknowledgement");
    let pending = derivation::statement_vector_stage_pending(fixture, &crashed).await;
    assert!(pending >= 2);
    crashed.close().await;

    let (wal, drain) = channel_wal_sink();
    let restarted = serving_statement_vectors(fixture, wal);
    (restarted, drain, seeded.stored, claimed.id(), pending)
}

#[test]
fn a_stored_statement_vector_no_resident_set_can_hold_whose_acknowledgement_a_crash_lost_settles_its_write_after_restart(
) {
    let fixture = Fixture::with_statement_vector_assertions();
    run_on_shard(move || async move {
        let (owner, _drain, seeded, unholdable, pending) =
            restarted_after_a_lost_unholdable_acknowledgement(&fixture).await;
        let target = derivation::target(&fixture, fixture.first);

        // The restarted statement-vector worker finds the space by its
        // durable hint; its load finds nothing to embed and acknowledges what
        // the stored vectors' writes wait for.
        assert!(statement_hint(&fixture));
        let targets = owner
            .clone()
            .statement_vector_targets(NonZeroUsize::new(2).unwrap())
            .await
            .unwrap();
        assert_eq!(targets, vec![target]);
        let load = owner
            .clone()
            .statement_embed_load(target, NonZeroUsize::new(2).unwrap())
            .await
            .unwrap();
        assert!(load.is_empty(), "{load:?}");

        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let published = owner.registry.resident(key).unwrap();
        let statements = published.vectors().statements();
        assert!(statements.holds(seeded));
        assert!(!statements.holds(unholdable));
        assert!(
            derivation::awaiting_visibility(&fixture, &owner)
                .await
                .is_empty(),
            "a vector no resident set can hold awaits visibility after the restart"
        );
        assert_eq!(
            derivation::statement_vector_stage_pending(&fixture, &owner).await,
            pending - 2,
            "both ENCODEs waiting on the stored vectors complete their StatementVectors stage"
        );
        drop(published);
        owner.close().await;
    });
}

#[test]
fn a_cleared_statement_hint_never_hides_a_pending_settlement() {
    use crate::shard::ShardSpawnConfig;
    use brain_storage::arena::ArenaFile;
    use brain_storage::recovery::MetadataSink;
    use brain_storage::wal::payload::{CheckpointBeginPayload, CheckpointEndPayload, WalPayload};
    use brain_storage::wal::{Wal, WalRecord};
    use std::path::Path;
    use std::rc::Rc;

    fn copy_tree(from: &Path, to: &Path) {
        std::fs::create_dir_all(to).unwrap();
        for entry in std::fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            let target = to.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy_tree(&entry.path(), &target);
            } else {
                std::fs::copy(entry.path(), target).unwrap();
            }
        }
    }

    let fixture = Fixture::with_statement_vector_assertions();
    let image = tempfile::tempdir().unwrap();
    let image_root = image.path().to_path_buf();
    let identity = fixture.first;
    let namespace = fixture.namespace;
    let paths = ShardPaths::at(fixture.stores.catalog().shard_root());
    let shard = [1; 16];
    std::fs::write(paths.shard_uuid(), shard).unwrap();
    run_on_shard(move || async move {
        let (sink, incoming) = channel_wal_sink();
        let owner = crashing_before_statement_visibility_ack(&fixture, sink);
        let wal = Rc::new(Wal::create(paths.wal_dir(), shard).await.unwrap());
        let (forward, drain) = flume::bounded(1);
        let relay = glommio::spawn_local({
            let wal = wal.clone();
            async move {
                while let Ok(message) = incoming.recv_async().await {
                    let [record] = message.records.as_slice() else {
                        panic!("fixture delivers one record at a time");
                    };
                    wal.append(record.clone()).await.unwrap();
                    if forward.send_async(message).await.is_err() {
                        break;
                    }
                }
            }
        });
        let seeded =
            derivation::statement_vectors_awaiting_visibility(&fixture, &owner, &drain, 1).await;
        let target = derivation::target(&fixture, identity);
        let claimed = seeded.claimed;
        let store = glommio::spawn_local(owner.clone().store_statement_vectors(
            target,
            derivation::SEEDED_MODEL,
            vec![
                brain_workers::workers::space_statement_vectors::EmbeddedStatement::new(
                    claimed.id(),
                    claimed.token(),
                    claimed.sealed_under(),
                    Box::new([0.0; brain_core::VECTOR_DIM]),
                ),
            ],
            Vec::new(),
        ));
        deliver(
            drain.recv_async().await.unwrap(),
            &owner,
            Lsn(seeded.next_lsn),
        );
        assert_eq!(store.await.unwrap(), 1);
        assert_eq!(
            derivation::awaiting_visibility(&fixture, &owner)
                .await
                .len(),
            2
        );
        assert!(statement_hint(&fixture));

        let shared = fixture.stores.shared();
        let begin = CheckpointBeginPayload {
            checkpoint_id: 1,
            started_at_unix_nanos: 20,
        };
        let begin_lsn = wal
            .append(WalRecord::from_typed(
                Lsn::ZERO,
                0,
                20,
                0,
                &WalPayload::CheckpointBegin(begin),
            ))
            .await
            .unwrap();
        shared.note_checkpoint_begin(1, 20);
        let durable_lsn = owner.watermark.load();
        assert_eq!(durable_lsn, seeded.next_lsn);
        assert_eq!(begin_lsn.raw(), durable_lsn + 1);
        let arena = ArenaFile::open(paths.arena(), shard, 128).unwrap();
        arena.msync_all().unwrap();
        shared.checkpoint_durability().persist().unwrap();
        let end = CheckpointEndPayload {
            checkpoint_id: 1,
            durable_lsn,
            arena_capacity: arena.capacity_slots(),
        };
        let end_lsn = wal
            .append(WalRecord::from_typed(
                Lsn::ZERO,
                0,
                21,
                0,
                &WalPayload::CheckpointEnd(end),
            ))
            .await
            .unwrap();
        shared
            .record_checkpoint_end(end_lsn.raw(), 21, &end)
            .unwrap();

        assert!(owner
            .clone()
            .statement_embed_load(target, NonZeroUsize::MIN)
            .await
            .unwrap()
            .is_empty());
        assert!(derivation::awaiting_visibility(&fixture, &owner)
            .await
            .is_empty());
        assert!(!statement_hint(&fixture));
        assert_eq!(MetadataSink::durable_lsn(shared.as_ref()), durable_lsn);
        assert_eq!(wal.next_lsn(), end_lsn.raw() + 1);
        copy_tree(fixture._root.path(), &image_root);
        owner.close().await;
        let _ = relay.cancel().await;
        Rc::try_unwrap(wal)
            .unwrap_or_else(|_| panic!("the WAL relay must release its handle"))
            .shutdown()
            .await
            .unwrap();
    });

    let paths = ShardPaths::at(image.path().join("0"));
    let key_config = crate::config::KeystoreConfig {
        dir: Some(image.path().join("keys")),
        replica_dir: Some(image.path().join("replica")),
        signing_seed: None,
    };
    let keys = Arc::new(crate::shard::keys::open(&key_config, image.path(), None).unwrap());
    let config = ShardSpawnConfig::new(image.path(), Arc::new(NativeFixtureEmbedder::default()))
        .with_key_sources(keys.clone())
        .with_generation_custody(Some(keys));
    let (handle, joiner) = spawn_fixture_shard(config).unwrap();
    drop(handle);
    joiner.join().unwrap();

    let shared = Arc::new(MetadataDb::open(paths.metadata_db()).unwrap());
    let stores = NamespaceStores::try_new(shared, paths.root()).unwrap();
    let control = stores.get(namespace).unwrap();
    let hint = work_pending_get(&control.read_txn().unwrap(), identity.space())
        .unwrap()
        .is_some_and(|hint| hint.is_pending(SpaceWork::StatementVectors));
    let namespace_paths = stores.catalog().lookup(namespace).unwrap();
    let records = SpaceGenerationPaths::new(paths.root(), &namespace_paths, identity).unwrap();
    let db = MetadataDb::open(records.records()).unwrap();
    let pending =
        brain_metadata::StatementEmbedCandidate::has_pending_visibility(&db.read_txn().unwrap())
            .unwrap();
    assert!(
        !pending || hint,
        "the cleared hint concealed a pending token after boot"
    );
}

#[test]
fn after_a_restart_a_vector_no_resident_set_can_hold_settles_while_the_set_warms_and_a_holdable_one_waits(
) {
    let fixture = Fixture::with_statement_vector_assertions();
    run_on_shard(move || async move {
        let (owner, _drain, seeded, _, pending) =
            restarted_after_a_lost_unholdable_acknowledgement(&fixture).await;
        let target = derivation::target(&fixture, fixture.first);
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();

        // Another reader's warm is in progress, so the worker's warm leaves
        // the set to it: the all-zero vector is acknowledged from its stored
        // pointer, while the seeded vector waits for a warm to hold it.
        let statements = published.vectors().statements();
        let width = StatementVectorWidth::new(256).unwrap();
        assert_eq!(
            statements.begin_warm(NonZeroUsize::new(16).unwrap(), width, 2),
            StatementWarmStep::Continue
        );
        assert!(owner
            .clone()
            .statement_embed_load(target, NonZeroUsize::MIN)
            .await
            .unwrap()
            .is_empty());
        assert!(statement_hint(&fixture));
        assert_eq!(
            derivation::awaiting_visibility(&fixture, &owner).await,
            vec![seeded],
            "only the vector no resident set can hold is visible while the set warms"
        );
        assert_eq!(
            derivation::statement_vector_stage_pending(&fixture, &owner).await,
            pending - 1
        );
        assert_eq!(
            statements.state(),
            brain_planner::executor::StatementSetState::Warming,
            "acknowledging a vector no set can hold leaves the warm in progress"
        );

        // Once a warm holds the seeded vector, its write settles too.
        statements.invalidate();
        owner.clone().warm_statement_vectors(target).await.unwrap();
        assert!(statements.holds(seeded));
        assert!(derivation::awaiting_visibility(&fixture, &owner)
            .await
            .is_empty());
        assert_eq!(
            derivation::statement_vector_stage_pending(&fixture, &owner).await,
            pending - 2
        );
        drop(published);
        owner.close().await;
    });
}
