//! End-to-end tests for the statement-reclaim background worker.
//!
//! The reclamation sweep itself is unit-tested in brain-metadata
//! (`extractor::sweep::reclaim_tests`). These tests drive the *worker*
//! against a real `MetadataDb` — open wtxn -> sweep -> commit — to prove
//! the wiring, the grace plumbing (`with_grace_seconds`), the
//! off-by-default safety, and re-run idempotency.

use brain_metadata::DeclScope;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use brain_core::{
    Currency, Entity, EntityId, EntityType, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId,
    PredicateId, Statement, StatementId, StatementKind, StatementObject, StatementValue,
    SubjectRef, TombstoneReason,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::entity::ops::normalize_name;
use brain_metadata::schema::predicate::predicate_intern;
use brain_metadata::statement::{
    statement_create, statement_get, statement_retract, statement_tombstone,
};
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_ops::OpsContext;
use brain_planner::SharedMetadataDb;
use brain_workers::workers::statement_reclaim::StatementReclaimWorker;
use brain_workers::{Worker, WorkerContext};
use smallvec::SmallVec;

const DAY_NS: u64 = 24 * 60 * 60 * 1_000_000_000;
const GRACE_SECS: u64 = 30 * 24 * 60 * 60;

// ---------------------------------------------------------------------------
// Fixture.
// ---------------------------------------------------------------------------

struct MockDispatcher;
impl Dispatcher for MockDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            let mut v = [0.0f32; VECTOR_DIM];
            for (i, b) in text.as_bytes().iter().enumerate() {
                v[i % VECTOR_DIM] += f32::from(*b) / 255.0;
            }
            Ok(v)
        })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move {
            let mut out = Vec::with_capacity(texts.len());
            for t in texts {
                out.push(self.embed(t).await?);
            }
            Ok(out)
        })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0xCD; 16]
    }
}

struct Fixture {
    metadata: SharedMetadataDb,
    ops: Rc<OpsContext>,
    _tempdir: tempfile::TempDir,
}

fn build_fixture() -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();
    let fx = brain_workers::test_support::shard_fixture(
        tempdir.path(),
        Arc::new(MockDispatcher) as Arc<dyn Dispatcher>,
    );
    // The store the sweep reaches. `sweep_targets()` visits one store per
    // namespace directory and never the shard-level one, so a row seeded
    // into the shard store is a row this worker never sees.
    let metadata = fx.tenant.clone();
    let ops = Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(fx.executor));
    Fixture {
        metadata,
        ops,
        _tempdir: tempdir,
    }
}

async fn run_one(
    worker: &StatementReclaimWorker,
    ops: Rc<OpsContext>,
) -> Result<usize, brain_workers::WorkerError> {
    let wctx = WorkerContext {
        ops,
        shutdown: Arc::new(AtomicBool::new(false)),
    };
    worker.run_cycle(&wctx).await
}

// Real wall-clock: the worker reads `SystemTime::now()` internally, so
// eligibility is driven by seeding tombstone timestamps relative to now.
fn now_unix_nanos() -> u64 {
    u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    )
    .unwrap()
}

fn make_entity(metadata: &SharedMetadataDb, name: &str, created: u64) -> EntityId {
    let id = EntityId::new();
    let e = Entity::new_active(
        id,
        EntityType::PERSON_ID,
        name.into(),
        normalize_name(name),
        created,
    );
    let wtxn = metadata.write_txn().unwrap();
    brain_metadata::entity::ops::entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        __ts(),
        &e,
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        brain_core::SessionId::DEFAULT,
        brain_core::MemoryId::from_raw(1),
        1,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

fn intern_predicate(metadata: &SharedMetadataDb, name: &str, created: u64) -> PredicateId {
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
        created,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

/// Evidence is resident in the same scope as every statement citing it.
fn seed_evidence_memory(wtxn: &redb::WriteTransaction, created: u64) -> MemoryId {
    let id = MemoryId::pack(0, 1, 1);
    let scope = __ts();
    let row = MemoryMetadata::new_active(
        id,
        scope.namespace(),
        scope.space(),
        brain_core::SessionId::DEFAULT,
        id.slot(),
        id.version(),
        None,
        brain_core::TrustTier::Observed,
        brain_core::MemoryKind::Episodic,
        [0; 16],
        0.5,
        16,
        created,
    );
    {
        let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
        memories.insert(&id.to_be_bytes(), row).unwrap();
    }
    memory_scope_index_put(
        wtxn,
        scope.namespace_id,
        scope.space_id_bytes,
        id.to_be_bytes(),
    )
    .unwrap();
    id
}

fn seed_statement(
    metadata: &SharedMetadataDb,
    predicate: PredicateId,
    subject: EntityId,
    created: u64,
) -> StatementId {
    let wtxn = metadata.statement_write_txn().unwrap();
    let id = StatementId::new();
    let entries = vec![EvidenceEntry::from_parts(
        seed_evidence_memory(&wtxn, created),
        brain_core::SourceGroup::from_group_id(1),
        0.9,
        created,
        ExtractorId::from(0),
    )];
    let conf = entries.iter().map(EvidenceEntry::confidence).sum::<f32>() / entries.len() as f32;
    let mut s = Statement::new_root(
        id,
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text("v".into())),
        brain_core::Polarity::Affirmed,
        brain_core::TrustTier::Asserted,
        brain_core::WriterChannel::first_party(1),
        conf,
        EvidenceRef::Inline(Box::new(SmallVec::from_vec(entries))),
        ExtractorId::from(0),
        created,
        1,
    );
    s.confidence = conf;
    statement_create(&wtxn, __ts(), brain_core::SessionId::DEFAULT, &s, created).unwrap();
    wtxn.commit().unwrap();
    id
}

fn retract(metadata: &SharedMetadataDb, id: StatementId, at: u64) {
    let wtxn = metadata.statement_write_txn().unwrap();
    // The reason byte is ignored by retract (it stamps `Retract`), but
    // pass a real one for call-site honesty.
    statement_retract(&wtxn, id, TombstoneReason::UserRequest, at).unwrap();
    wtxn.commit().unwrap();
}

fn plain_tombstone(metadata: &SharedMetadataDb, id: StatementId, at: u64) {
    let wtxn = metadata.statement_write_txn().unwrap();
    statement_tombstone(&wtxn, id, TombstoneReason::UserRequest, at).unwrap();
    wtxn.commit().unwrap();
}

fn present(metadata: &SharedMetadataDb, id: StatementId) -> bool {
    let rtxn = metadata.read_txn().unwrap();
    // statement_get returns the row regardless of tombstone state; it is
    // None only after physical reclamation removed it from the table.
    statement_get(&rtxn, id).unwrap().is_some()
}

fn glommio_run<F, Fut, T>(f: F) -> T
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = T> + 'static,
    T: Send + 'static,
{
    glommio::LocalExecutorBuilder::default()
        .name("statement-reclaim-test")
        .spawn(move || async move { f().await })
        .expect("spawn glommio test executor")
        .join()
        .expect("test executor join")
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[test]
fn reclaims_retracted_past_grace_keeps_recent_and_plain_tombstone() {
    glommio_run(|| async {
        let fix = build_fixture();
        let now = now_unix_nanos();
        let subject = make_entity(&fix.metadata, "Ada", now - 40 * DAY_NS);
        let predicate = intern_predicate(&fix.metadata, "likes", now - 40 * DAY_NS);

        // A: retracted 31 days ago -> past the 30-day grace -> reclaimed.
        let a = seed_statement(&fix.metadata, predicate, subject, now - 40 * DAY_NS);
        retract(&fix.metadata, a, now - 31 * DAY_NS);
        // B: retracted 1 day ago -> inside grace -> kept.
        let b = seed_statement(&fix.metadata, predicate, subject, now - 40 * DAY_NS);
        retract(&fix.metadata, b, now - DAY_NS);
        // C: plainly tombstoned 31 days ago -> not a retract -> kept.
        let c = seed_statement(&fix.metadata, predicate, subject, now - 40 * DAY_NS);
        plain_tombstone(&fix.metadata, c, now - 31 * DAY_NS);

        assert!(present(&fix.metadata, a));
        assert!(present(&fix.metadata, b));
        assert!(present(&fix.metadata, c));

        let worker = StatementReclaimWorker::new()
            .enabled()
            .with_grace_seconds(GRACE_SECS);
        let deleted = run_one(&worker, fix.ops.clone()).await.unwrap();

        assert_eq!(deleted, 1, "only the past-grace retract is reclaimed");
        assert!(!present(&fix.metadata, a), "A reclaimed");
        assert!(present(&fix.metadata, b), "B inside grace, kept");
        assert!(present(&fix.metadata, c), "C plain tombstone, kept");
    });
}

/// A retroactively voided claim is not a retracted one, and the physical
/// reclaim is a place the difference is actionable: a retract is a
/// withdrawal, so the row goes once its grace closes, while a void says
/// the interval was never true and a world-time read has to keep
/// excluding it — which it can only do while the row is there.
///
/// The deciding input is the durable `Retract` tombstone marker, not the
/// stored state: a void tombstones nothing, so the pass must not reach
/// it however long ago it happened.
#[test]
fn a_voided_claim_outlives_the_grace_a_retracted_one_dies_on() {
    glommio_run(|| async {
        let fix = build_fixture();
        let now = now_unix_nanos();
        let subject = make_entity(&fix.metadata, "Dee", now - 40 * DAY_NS);
        let predicate = intern_predicate(&fix.metadata, "lived_in", now - 40 * DAY_NS);

        let retracted = seed_statement(&fix.metadata, predicate, subject, now - 40 * DAY_NS);
        retract(&fix.metadata, retracted, now - 31 * DAY_NS);

        let voided = seed_statement(&fix.metadata, predicate, subject, now - 40 * DAY_NS);
        {
            let wtxn = fix.metadata.statement_write_txn().unwrap();
            let outcome = brain_metadata::recovery::currency::void_statement(
                &wtxn,
                __ts(),
                voided,
                None,
                &[],
                now - 31 * DAY_NS,
            )
            .unwrap();
            assert!(matches!(
                outcome,
                brain_metadata::recovery::currency::VoidOutcome::Voided { .. }
            ));
            wtxn.commit().unwrap();
        }

        // The two states are distinguishable on the row before the sweep
        // runs, which is what makes the sweep's choice meaningful.
        {
            let rtxn = fix.metadata.read_txn().unwrap();
            let r = statement_get(&rtxn, retracted).unwrap().unwrap();
            let v = statement_get(&rtxn, voided).unwrap().unwrap();
            assert_eq!(r.currency, Currency::Retracted);
            assert_eq!(v.currency, Currency::Voided);
            assert!(v.currency.is_void(), "a void is its own stored state");
            assert!(!r.currency.is_void());
            // The deciding input, asserted directly: only the retract
            // carries the marker the reclaim selects on.
            assert!(r.tombstoned, "a retract is a tombstone");
            assert!(
                !v.tombstoned,
                "a void withdraws an interval, not the record of it",
            );
        }

        let worker = StatementReclaimWorker::new()
            .enabled()
            .with_grace_seconds(GRACE_SECS);
        let deleted = run_one(&worker, fix.ops.clone()).await.unwrap();

        assert_eq!(deleted, 1, "only the retract is reclaimable");
        assert!(!present(&fix.metadata, retracted), "the retract is gone");
        assert!(
            present(&fix.metadata, voided),
            "a voided interval must stay excludable by a world-time read, so its row stays",
        );
        let rtxn = fix.metadata.read_txn().unwrap();
        assert_eq!(
            statement_get(&rtxn, voided).unwrap().unwrap().currency,
            Currency::Voided,
            "and it is still a void, not downgraded to a retract",
        );
    });
}

#[test]
fn disabled_worker_reclaims_nothing() {
    glommio_run(|| async {
        let fix = build_fixture();
        let now = now_unix_nanos();
        let subject = make_entity(&fix.metadata, "Bo", now - 40 * DAY_NS);
        let predicate = intern_predicate(&fix.metadata, "knows", now - 40 * DAY_NS);
        let a = seed_statement(&fix.metadata, predicate, subject, now - 40 * DAY_NS);
        retract(&fix.metadata, a, now - 31 * DAY_NS);

        // Off by default — no `.enabled()`.
        let worker = StatementReclaimWorker::new().with_grace_seconds(GRACE_SECS);
        let deleted = run_one(&worker, fix.ops.clone()).await.unwrap();

        assert_eq!(deleted, 0);
        assert!(
            present(&fix.metadata, a),
            "disabled worker leaves rows untouched"
        );
    });
}

#[test]
fn second_run_is_idempotent() {
    glommio_run(|| async {
        let fix = build_fixture();
        let now = now_unix_nanos();
        let subject = make_entity(&fix.metadata, "Cy", now - 40 * DAY_NS);
        let predicate = intern_predicate(&fix.metadata, "uses", now - 40 * DAY_NS);
        let a = seed_statement(&fix.metadata, predicate, subject, now - 40 * DAY_NS);
        retract(&fix.metadata, a, now - 31 * DAY_NS);

        let worker = StatementReclaimWorker::new()
            .enabled()
            .with_grace_seconds(GRACE_SECS);

        assert_eq!(run_one(&worker, fix.ops.clone()).await.unwrap(), 1);
        assert!(!present(&fix.metadata, a));
        // Re-running over an already-clean table reclaims nothing and does
        // not error — the row is gone and stays gone.
        assert_eq!(run_one(&worker, fix.ops.clone()).await.unwrap(), 0);
    });
}

fn __ts() -> brain_metadata::RowScope {
    brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16])
}
