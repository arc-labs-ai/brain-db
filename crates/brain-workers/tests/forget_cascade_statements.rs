//! Statement cascade outcomes at the grouped FORGET commit boundary.

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use brain_core::{
    Entity, EntityId, EntityType, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, NamespaceId,
    Polarity, PredicateId, RequestId, SpaceId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectRef, TxnId,
};
use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
use brain_metadata::entity::ops::normalize_name;
use brain_metadata::schema::predicate::predicate_intern;
use brain_metadata::statement::{statement_create, statements_citing_memory};
use brain_metadata::tables::forget_undo::{forget_undo_memory_bounds, FORGET_UNDO_LOG_TABLE};
use brain_metadata::tables::statement::OpenStatementRows;
use brain_metadata::{
    DeclScope, GenerationKeyState, GenerationRootKeys, HistoryChange, HistorySnapshot, MetadataDb,
    PublishedSpaceRecords, RowScope, SpacePlacement, SpacePlacements, SpaceProvisionOutcome,
    SpacePublicationContinuation, StagedSpaceRegistration,
};
use brain_ops::RealWriterHandle;
use brain_storage::wal::payload::{
    ForgetMode, ForgetPayload, ForgetReason, SpaceTransactionOperation, SpaceTransactionPayload,
};
use brain_storage::wal::record::Lsn;
use brain_storage::{NamespaceCatalog, SpaceGenerationPaths};
use redb::ReadableTable;
use smallvec::SmallVec;
use tempfile::TempDir;

const RECORDED_AT: u64 = 1_700_000_000_000_000_000;
const NAMESPACE: NamespaceId = NamespaceId(7);

struct Fixture {
    metadata: MetadataDb,
    records: PublishedSpaceRecords,
    placement: SpacePlacement,
    _writer: RealWriterHandle,
    _tempdir: TempDir,
}

impl Fixture {
    fn forget(&self, id: MemoryId, mode: ForgetMode, lsn: Lsn) -> SpaceTransactionPayload {
        let request_id = RequestId::new();
        let member = SpaceTransactionOperation::forget(
            ForgetPayload {
                memory_id: id,
                request_id,
                namespace_id: NAMESPACE,
                space_id: scope().space(),
                mode,
                reason: ForgetReason::ClientRequest,
            },
            *blake3::hash(request_id.0.as_bytes()).as_bytes(),
            RECORDED_AT + 1,
        )
        .unwrap();
        let group = SpaceTransactionPayload::new_group(
            self.records.identity(),
            TxnId::new(),
            RECORDED_AT + 1,
            vec![member],
        )
        .unwrap();
        self.commit(lsn, &group);
        group
    }

    fn commit(&self, lsn: Lsn, group: &SpaceTransactionPayload) {
        self.records
            .commit_space_transaction_without_keys(
                &self.metadata,
                NAMESPACE,
                self.placement,
                lsn,
                group,
            )
            .unwrap();
    }

    fn history(&self, memory: MemoryId) -> Vec<HistoryChange> {
        let read = self.metadata.read_txn().unwrap();
        HistorySnapshot::open(&read, self.metadata.history_retention(), RECORDED_AT + 1)
            .unwrap()
            .page(memory, None, NonZeroUsize::new(10).unwrap())
            .unwrap()
            .items
            .into_iter()
            .map(|entry| entry.event.change)
            .collect()
    }
}

fn build_fixture() -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();
    let parts = brain_workers::test_support::shard_parts(tempdir.path());
    let writer = RealWriterHandle::new(parts.stores, parts.hnsw_writer);

    let limit = NonZeroU64::MIN;
    let cache = NonZeroUsize::new(1024 * 1024).unwrap();
    let catalog =
        NamespaceCatalog::reconcile(tempdir.path(), &[(NAMESPACE.raw(), "fixture".into())])
            .unwrap();
    let paths = catalog.lookup(NAMESPACE).unwrap();
    std::fs::create_dir_all(paths.root()).unwrap();
    let control = MetadataDb::open(paths.metadata_db()).unwrap();
    SpacePlacements::new(control.db(), paths.uuid(), limit)
        .unwrap()
        .initialize()
        .unwrap();
    let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
    let signer = LogSigner::generate().unwrap();
    let mut custody = GenerationKeystore::create(
        &tempdir.path().join("custody"),
        Arc::new(MemoryReplica::new()),
        signer.verifier(),
    )
    .unwrap();
    let mut publication = SpacePublicationContinuation::new(
        &control,
        &catalog,
        NAMESPACE,
        &mut custody,
        &ring,
        cache,
        limit,
    )
    .unwrap();
    let registration = StagedSpaceRegistration::new(
        paths.uuid(),
        scope().space(),
        [4; 16],
        19,
        "fixture".into(),
        None,
    )
    .unwrap();
    let SpaceProvisionOutcome::Published(receipt) =
        publication.provision_first(registration).unwrap()
    else {
        panic!("fixture must publish its generation");
    };
    let placement = publication
        .active_after_publication(receipt)
        .unwrap()
        .placement();
    let identity = placement.intent().identity();
    let generation = SpaceGenerationPaths::new(tempdir.path(), &paths, identity).unwrap();
    let GenerationKeyState::Live(snapshot) = GenerationRootKeys::new(identity, &mut custody, &ring)
        .unwrap()
        .lookup_existing()
        .unwrap()
    else {
        panic!("published fixture must have a live root");
    };
    let (metadata, records) = PublishedSpaceRecords::pin(&generation, placement, snapshot)
        .unwrap()
        .open_for_replay(cache)
        .unwrap();
    // The space's records publish under the fixture entity keys, the keys
    // its entities and statements are sealed under.
    let metadata = metadata.with_entity_keys(Arc::new(
        brain_metadata::tables::entity_mention::fixture_entity_keys(),
    ));
    let write = metadata.statement_write_txn().unwrap();
    for slot in 1..=3 {
        brain_metadata::test_support::write_memory(&write, scope(), memory(slot)).unwrap();
    }
    write.commit().unwrap();

    Fixture {
        metadata,
        records,
        placement,
        _writer: writer,
        _tempdir: tempdir,
    }
}

fn make_entity(metadata: &MetadataDb, name: &str) -> EntityId {
    let id = EntityId::new();
    let e = Entity::new_active(
        id,
        EntityType::PERSON_ID,
        name.into(),
        normalize_name(name),
        RECORDED_AT,
    );
    let wtxn = metadata.write_txn().unwrap();
    brain_metadata::test_support::fixture_entity_types(&wtxn, scope().namespace_id);
    brain_metadata::entity::ops::entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope(),
        &e,
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        brain_core::SessionId::NONE,
        memory(3),
        1,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

fn intern_predicate(metadata: &MetadataDb, name: &str) -> PredicateId {
    let wtxn = metadata.write_txn().unwrap();
    let id = predicate_intern(
        &wtxn,
        DeclScope::base("test"),
        name,
        Some(StatementKind::Fact),
        /* object: Value */ 2,
        /* schema_version */ 1,
        "",
        false,
        RECORDED_AT,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

fn seed_statement(
    metadata: &MetadataDb,
    predicate: PredicateId,
    subject: EntityId,
    evidence: Vec<(MemoryId, f32)>,
) -> StatementId {
    let entries: Vec<EvidenceEntry> = evidence
        .iter()
        .map(|(m, c)| {
            EvidenceEntry::from_parts(
                *m,
                brain_core::SourceGroup::from_group_id(1),
                *c,
                RECORDED_AT,
                ExtractorId::from(0),
            )
        })
        .collect();
    let stmt_conf = if entries.is_empty() {
        0.0
    } else {
        entries.iter().map(|e| e.confidence()).sum::<f32>() / entries.len() as f32
    };
    let id = StatementId::new();
    let mut s = Statement::new_root(
        id,
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text("v".into())),
        Polarity::Affirmed,
        brain_core::TrustTier::Asserted,
        brain_core::WriterChannel::first_party(1),
        stmt_conf,
        EvidenceRef::Inline(Box::new(SmallVec::from_vec(entries))),
        ExtractorId::from(0),
        RECORDED_AT,
        1,
    );
    s.confidence = stmt_conf;
    let wtxn = metadata.statement_write_txn().unwrap();
    statement_create(&wtxn, scope(), brain_core::SessionId::NONE, &s, RECORDED_AT).unwrap();
    wtxn.commit().unwrap();
    id
}

fn statement_confidence(db: &MetadataDb, id: StatementId) -> Option<f32> {
    let read = db.read_txn().unwrap();
    let rows = read.open_statement_rows().unwrap();
    rows.get(&id.to_bytes())
        .unwrap()
        .map(|row| row.value().confidence)
}

fn statement_is_tombstoned(db: &MetadataDb, id: StatementId) -> bool {
    let read = db.read_txn().unwrap();
    let rows = read.open_statement_rows().unwrap();
    rows.get(&id.to_bytes())
        .unwrap()
        .is_some_and(|row| row.value().is_tombstoned())
}

fn assert_retraction(fx: &Fixture, memory: MemoryId, statement: StatementId) {
    assert!(statement_is_tombstoned(&fx.metadata, statement));
    let history = fx.history(memory);
    assert_eq!(
        history
            .iter()
            .filter(|change| matches!(change, HistoryChange::Forgotten(_)))
            .count(),
        1
    );
    let retracted: Vec<_> = history
        .iter()
        .filter_map(|change| match change {
            HistoryChange::FactRetracted(fact) => Some(fact.id),
            _ => None,
        })
        .collect();
    assert_eq!(retracted, vec![statement.to_bytes()]);
}

fn undo_count(db: &MetadataDb, memory: MemoryId) -> usize {
    let read = db.read_txn().unwrap();
    let undo = read.open_table(FORGET_UNDO_LOG_TABLE).unwrap();
    let (low, high) = forget_undo_memory_bounds(scope(), memory.to_be_bytes());
    let mut rows = undo.range(low..=high).unwrap();
    rows.try_fold(0, |count, row| row.map(|_| count + 1))
        .unwrap()
}

#[test]
fn hard_forget_cascade_tombstones_single_evidence_statement() {
    let fx = build_fixture();
    let m = memory(1);
    let pred = intern_predicate(&fx.metadata, "prefers_color");
    let subj = make_entity(&fx.metadata, "alice-1");
    let s = seed_statement(&fx.metadata, pred, subj, vec![(m, 0.8)]);

    {
        let read = fx.metadata.read_txn().unwrap();
        let deps = statements_citing_memory(&read, m).unwrap();
        assert_eq!(deps, vec![s], "pre-FORGET dependent must surface");
    }

    let group = fx.forget(m, ForgetMode::Hard, Lsn(42));
    assert_retraction(&fx, m, s);
    assert_eq!(undo_count(&fx.metadata, m), 0);

    fx.commit(Lsn(42), &group);
    assert_retraction(&fx, m, s);
    assert_eq!(undo_count(&fx.metadata, m), 0);
}

#[test]
fn soft_forget_retracts_the_statement_and_keeps_undo() {
    let fx = build_fixture();
    let m = memory(1);
    let pred = intern_predicate(&fx.metadata, "prefers_color");
    let subj = make_entity(&fx.metadata, "alice-soft");
    let s = seed_statement(&fx.metadata, pred, subj, vec![(m, 0.9)]);

    fx.forget(m, ForgetMode::Soft, Lsn(42));
    assert_retraction(&fx, m, s);
    assert_eq!(undo_count(&fx.metadata, m), 1);
}

#[test]
fn cascade_rederives_confidence_when_other_evidence_remains() {
    let fx = build_fixture();
    let [m1, m2] = [memory(1), memory(2)];
    let pred = intern_predicate(&fx.metadata, "prefers_color");
    let subj = make_entity(&fx.metadata, "alice-multi-evidence");
    let s = seed_statement(&fx.metadata, pred, subj, vec![(m1, 0.8), (m2, 0.8)]);

    fx.forget(m1, ForgetMode::Hard, Lsn(42));

    assert!(!statement_is_tombstoned(&fx.metadata, s));
    let post = statement_confidence(&fx.metadata, s).unwrap();
    assert!(
        (post - 0.8).abs() < 1e-3,
        "expected re-derived confidence ~0.8 from the surviving evidence, got {post}"
    );
    let read = fx.metadata.read_txn().unwrap();
    assert!(statements_citing_memory(&read, m1).unwrap().is_empty());
    assert_eq!(statements_citing_memory(&read, m2).unwrap(), vec![s]);
}

#[test]
fn each_forget_ack_includes_its_statement_cascade() {
    let fx = build_fixture();
    let [m1, m2] = [memory(1), memory(2)];
    let pred = intern_predicate(&fx.metadata, "prefers_color");
    let subj1 = make_entity(&fx.metadata, "alice-many-1");
    let subj2 = make_entity(&fx.metadata, "alice-many-2");
    let s1 = seed_statement(&fx.metadata, pred, subj1, vec![(m1, 0.7)]);
    let s2 = seed_statement(&fx.metadata, pred, subj2, vec![(m2, 0.7)]);

    fx.forget(m1, ForgetMode::Hard, Lsn(42));
    assert_retraction(&fx, m1, s1);
    assert!(!statement_is_tombstoned(&fx.metadata, s2));

    fx.forget(m2, ForgetMode::Hard, Lsn(43));
    assert!(statement_is_tombstoned(&fx.metadata, s1));
    assert_retraction(&fx, m2, s2);
}

fn memory(slot: u64) -> MemoryId {
    MemoryId::pack(NAMESPACE.raw(), slot, 1)
}

fn scope() -> RowScope {
    RowScope::new(NAMESPACE, SpaceId::from([0xA1; 16]))
}
