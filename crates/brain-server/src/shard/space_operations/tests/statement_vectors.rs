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
        assert_eq!(admissions.recv_async().await, Ok(JobClass::Foreground));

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
        assert_eq!(admitted, Ok(JobClass::Background));

        // A client write arriving behind the claim is served after it.
        let behind = organization([7; 16], "Initech");
        assert_eq!(admissions.recv_async().await, Ok(JobClass::Foreground));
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
