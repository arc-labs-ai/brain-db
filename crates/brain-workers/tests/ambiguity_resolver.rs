//! AmbiguityResolverWorker integration test — drives the worker
//! end-to-end against a real MetadataDb and its space entity pool. Verifies
//! the three terminal paths (promote / reject / expire) flip the
//! `merge_review_queue` row to the expected status and that the
//! promotion path lands the underlying `merge_entity` audit.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{SystemTime, UNIX_EPOCH};

use brain_core::EntityId;
use brain_core::{Entity, EntityType, MergeId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::entity::ops::{entity_get, normalize_name};
use brain_metadata::entity::review::{enqueue_merge_proposal, proposal_get};
use brain_metadata::tables::entity::ENTITIES_TABLE;
use brain_metadata::tables::merge_review_queue::{proposal_status, proposal_tier};
use brain_metadata::MetadataDb;
use brain_ops::AmbiguityResolverMetrics;
use brain_workers::ambiguity_resolver::{AmbiguityResolverConfig, AmbiguityResolverWorker};
use brain_workers::WorkerContext;

fn real_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

struct ScriptedEmbedder {
    table: StdMutex<HashMap<String, [f32; VECTOR_DIM]>>,
}

impl ScriptedEmbedder {
    fn new() -> Self {
        Self {
            table: StdMutex::new(HashMap::new()),
        }
    }

    fn set(&self, key: &str, v: [f32; VECTOR_DIM]) {
        self.table.lock().unwrap().insert(key.to_string(), v);
    }
}

impl Dispatcher for ScriptedEmbedder {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            if let Some(v) = self.table.lock().unwrap().get(text).copied() {
                return Ok(v);
            }
            let h = blake3::hash(text.as_bytes());
            let axis = (u32::from_le_bytes([
                h.as_bytes()[0],
                h.as_bytes()[1],
                h.as_bytes()[2],
                h.as_bytes()[3],
            ]) as usize
                % (VECTOR_DIM - 32))
                + 32;
            let mut v = [0.0_f32; VECTOR_DIM];
            v[axis] = 1.0;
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
        [0xCC; 16]
    }
}

fn unit_vec(peak: usize, co: usize, peak_w: f32, co_w: f32) -> [f32; VECTOR_DIM] {
    let mut v = [0.0_f32; VECTOR_DIM];
    v[peak] = peak_w;
    v[co] = co_w;
    let n = (peak_w * peak_w + co_w * co_w).sqrt();
    if n > 0.0 {
        v[peak] /= n;
        v[co] /= n;
    }
    v
}

struct Fixture {
    metadata: Arc<MetadataDb>,
    /// The resolver the worker is constructed over — the same one the
    /// context carries, so the sweep reaches `metadata`.
    stores: brain_planner::executor::context::NamespaceStores,
    embedder: Arc<ScriptedEmbedder>,
    worker_ctx: WorkerContext,
    _dir: tempfile::TempDir,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();

    let embedder = Arc::new(ScriptedEmbedder::new());

    let fx = brain_workers::test_support::shard_fixture(
        dir.path(),
        embedder.clone() as Arc<dyn Dispatcher>,
    );
    // The store the sweep reaches, not the shard store.
    let metadata = fx.tenant.clone();
    let executor = fx.executor;

    let ops = Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor));
    let worker_ctx = WorkerContext {
        ops,
        shutdown: Arc::new(AtomicBool::new(false)),
    };
    let stores = worker_ctx.ops.executor.stores.clone();
    Fixture {
        metadata,
        stores,
        embedder,
        worker_ctx,
        _dir: dir,
    }
}

/// Put `id`'s vector in the space's entity pool (loading it if needed), as
/// a stored vector row would on the next load.
fn publish(fx: &Fixture, id: EntityId, vector: &[f32; VECTOR_DIM]) {
    use brain_planner::executor::pools::{update_if_loaded, with_pool, Lane};
    with_pool(&fx.metadata, Lane::Entity, |_| ());
    update_if_loaded(&fx.metadata, Lane::Entity, |pool| {
        if !pool.contains_owner(&id.to_bytes()) {
            pool.insert(id.to_bytes(), 0, vector);
        }
    });
}

fn seed_entity(fx: &Fixture, canonical: &str, vec_: [f32; VECTOR_DIM]) -> EntityId {
    let id = EntityId::new();
    let ent = Entity::new_active(
        id,
        EntityType::PERSON_ID,
        canonical.into(),
        normalize_name(canonical),
        real_now(),
    );
    {
        let wtxn = fx.metadata.write_txn().unwrap();
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            __ts(),
            &ent,
            brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
            brain_core::SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();
        brain_metadata::entity::ops::entity_vector_put(&wtxn, id, &vec_).unwrap();
        wtxn.commit().unwrap();
    }
    publish(fx, id, &vec_);
    id
}

fn enqueue(
    fx: &Fixture,
    source: EntityId,
    candidate: EntityId,
    confidence: f32,
    proposed_at: u64,
) -> MergeId {
    let pid = MergeId::new();
    let wtxn = fx.metadata.write_txn().unwrap();
    enqueue_merge_proposal(
        &wtxn,
        __ts(),
        pid,
        source,
        candidate,
        confidence,
        proposal_tier::EMBEDDING,
        proposed_at,
    )
    .unwrap();
    wtxn.commit().unwrap();
    pid
}

#[test]
fn end_to_end_promote_path() {
    let fx = fixture();
    let acme = seed_entity(&fx, "Acme", unit_vec(10, 11, 1.0, 0.0));
    let holdings = seed_entity(&fx, "Acme Holdings", unit_vec(10, 11, 0.75, 0.661));

    // Stage the embedder to return a query vector that scores ~0.98
    // against acme_v when the worker re-checks.
    fx.embedder
        .set("Acme Holdings", unit_vec(10, 11, 0.98, 0.199));

    let pid = enqueue(&fx, holdings, acme, 0.75, real_now());

    let metrics = Arc::new(AmbiguityResolverMetrics::new());
    let worker = AmbiguityResolverWorker::new(fx.stores.clone()).with_metrics(metrics.clone());

    let processed = glommio::LocalExecutor::default()
        .run(worker.tick(&fx.worker_ctx))
        .unwrap();
    assert_eq!(processed, 1);

    // Assert: proposal AutoApplied + merge committed.
    let rtxn = fx.metadata.read_txn().unwrap();
    let p = proposal_get(&rtxn, __ts(), pid).unwrap().unwrap();
    assert_eq!(p.status, proposal_status::AUTO_APPLIED);

    let holdings_row = entity_get(
        &rtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        holdings,
    )
    .unwrap()
    .unwrap();
    assert!(
        holdings_row.is_merged(),
        "holdings must be merged after promote",
    );
    assert_eq!(holdings_row.merged_into, Some(acme));

    let m = metrics.snapshot();
    assert_eq!(m.proposals_promoted_to_merge_total, 1);
    assert_eq!(m.proposals_rejected_total, 0);
    assert_eq!(m.proposals_expired_total, 0);
    assert_eq!(m.sweeps_total, 1);
}

#[test]
fn end_to_end_reject_path() {
    let fx = fixture();
    let acme = seed_entity(&fx, "Acme", unit_vec(20, 21, 1.0, 0.0));
    let bitcoin = seed_entity(&fx, "Bitcoin", unit_vec(80, 81, 1.0, 0.0));

    // Query vector is orthogonal to acme → cosine ≈ 0.
    fx.embedder.set("Bitcoin", unit_vec(80, 81, 1.0, 0.0));
    let pid = enqueue(&fx, bitcoin, acme, 0.75, real_now());

    let worker = AmbiguityResolverWorker::new(fx.stores.clone());
    glommio::LocalExecutor::default()
        .run(worker.tick(&fx.worker_ctx))
        .unwrap();
    let rtxn = fx.metadata.read_txn().unwrap();
    let p = proposal_get(&rtxn, __ts(), pid).unwrap().unwrap();
    assert_eq!(p.status, proposal_status::REJECTED);

    // Bitcoin is untouched.
    let bitcoin_row = entity_get(
        &rtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        bitcoin,
    )
    .unwrap()
    .unwrap();
    assert!(!bitcoin_row.is_merged());
}

#[test]
fn end_to_end_expire_path() {
    let fx = fixture();
    let acme = seed_entity(&fx, "Acme", unit_vec(30, 31, 1.0, 0.0));
    let stale = seed_entity(&fx, "Stale", unit_vec(30, 31, 0.75, 0.661));
    let thirty_one_days_ago = real_now().saturating_sub(31 * 24 * 60 * 60 * 1_000_000_000);
    let pid = enqueue(&fx, stale, acme, 0.75, thirty_one_days_ago);

    let metrics = Arc::new(AmbiguityResolverMetrics::new());
    let worker = AmbiguityResolverWorker::new(fx.stores.clone())
        .with_knobs(AmbiguityResolverConfig::default())
        .with_metrics(metrics.clone());

    glommio::LocalExecutor::default()
        .run(worker.tick(&fx.worker_ctx))
        .unwrap();
    let rtxn = fx.metadata.read_txn().unwrap();
    let p = proposal_get(&rtxn, __ts(), pid).unwrap().unwrap();
    assert_eq!(p.status, proposal_status::EXPIRED);
    assert_eq!(metrics.snapshot().proposals_expired_total, 1);
}

/// A proposal whose source entity is gone is resolved, not re-checked
/// forever: the worker rejects it and counts it, leaving no row that
/// dereferences a deleted entity.
#[test]
fn a_proposal_whose_source_entity_is_gone_is_rejected() {
    let fx = fixture();
    let candidate = seed_entity(&fx, "Candidate", unit_vec(1, 2, 1.0, 0.0));
    let source = seed_entity(&fx, "Source", unit_vec(3, 4, 0.999, 0.0447));
    // The source re-embeds onto the candidate's axis, so a worker that
    // dereferenced the missing row would score the pair well above its
    // auto-apply threshold and try to merge.
    fx.embedder.set("Source", unit_vec(1, 2, 0.999, 0.0447));
    let pid = enqueue(&fx, source, candidate, 0.75, real_now());
    {
        let wtxn = fx.metadata.write_txn().unwrap();
        wtxn.open_table(ENTITIES_TABLE)
            .unwrap()
            .remove(&source.to_bytes())
            .unwrap();
        wtxn.commit().unwrap();
    }

    let metrics = Arc::new(AmbiguityResolverMetrics::new());
    let worker = AmbiguityResolverWorker::new(fx.stores.clone()).with_metrics(metrics.clone());
    let processed = glommio::LocalExecutor::default()
        .run(worker.tick(&fx.worker_ctx))
        .expect("tick must not fail on a proposal with a missing endpoint");
    assert_eq!(processed, 1, "the proposal must be resolved, not skipped");

    let rtxn = fx.metadata.read_txn().unwrap();
    assert_eq!(
        proposal_get(&rtxn, __ts(), pid).unwrap().unwrap().status,
        proposal_status::REJECTED
    );
    assert!(!entity_get(
        &rtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        candidate
    )
    .unwrap()
    .unwrap()
    .is_merged());
    assert_eq!(metrics.snapshot().proposals_rejected_total, 1);
}

/// A proposal whose candidate entity is gone is rejected even while the
/// candidate's node is still in the live HNSW, so the worker never merges
/// onto a row that no longer exists.
#[test]
fn a_proposal_whose_candidate_entity_is_gone_is_rejected() {
    let fx = fixture();
    let candidate = seed_entity(&fx, "Candidate", unit_vec(1, 2, 1.0, 0.0));
    let source = seed_entity(&fx, "Source", unit_vec(3, 4, 1.0, 0.0));
    // The source re-embeds onto the candidate's axis, so the candidate is
    // the top HNSW hit at a cosine above the auto-apply threshold. Only the
    // candidate's missing row stands between this proposal and a merge.
    fx.embedder.set("Source", unit_vec(1, 2, 0.999, 0.0447));
    let pid = enqueue(&fx, source, candidate, 0.75, real_now());
    {
        let wtxn = fx.metadata.write_txn().unwrap();
        wtxn.open_table(ENTITIES_TABLE)
            .unwrap()
            .remove(&candidate.to_bytes())
            .unwrap();
        wtxn.commit().unwrap();
    }

    let metrics = Arc::new(AmbiguityResolverMetrics::new());
    let worker = AmbiguityResolverWorker::new(fx.stores.clone()).with_metrics(metrics.clone());
    let processed = glommio::LocalExecutor::default()
        .run(worker.tick(&fx.worker_ctx))
        .expect("tick must not fail on a proposal with a missing endpoint");
    assert_eq!(processed, 1, "the proposal must be resolved, not skipped");

    let rtxn = fx.metadata.read_txn().unwrap();
    assert_eq!(
        proposal_get(&rtxn, __ts(), pid).unwrap().unwrap().status,
        proposal_status::REJECTED
    );
    assert!(!entity_get(
        &rtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        source
    )
    .unwrap()
    .unwrap()
    .is_merged());
    assert_eq!(metrics.snapshot().proposals_rejected_total, 1);
}

/// A source with no surface to re-embed is not a verdict. Neither an unnamed
/// source (its only namer's key is gone) nor one named with the empty string
/// can be re-checked, so both proposals stay `Pending` for the age rule to
/// retire — neither is stamped `Rejected`, which would claim the pair diverged.
#[test]
fn a_proposal_whose_source_has_no_readable_name_stays_pending() {
    use brain_metadata::tables::entity_mention::{InMemoryEntityKeys, SubjectId, KEY_LEN};

    let fx = fixture();
    let candidate = seed_entity(&fx, "Candidate", unit_vec(1, 2, 1.0, 0.0));

    // Unnamed: written under a subject whose data key the store does not
    // hold, which is exactly what the store sees once that subject is erased.
    let erased_subject = SubjectId::from_bytes([0x77; 16]);
    let mut writer_keys = InMemoryEntityKeys::new([0x5A; KEY_LEN]);
    writer_keys.admit_subject(erased_subject, [0x77; KEY_LEN]);
    let unnamed = EntityId::new();
    {
        let ent = Entity::new_active(
            unnamed,
            EntityType::PERSON_ID,
            "Erased Person".into(),
            normalize_name("Erased Person"),
            real_now(),
        );
        let wtxn = fx.metadata.write_txn().unwrap();
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &writer_keys,
            __ts(),
            &ent,
            erased_subject,
            brain_core::SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(2),
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();
    }
    publish(&fx, unnamed, &unit_vec(3, 4, 1.0, 0.0));

    // Named with the empty string: a real name, and no surface to embed.
    let empty_named = seed_entity(&fx, "", unit_vec(5, 6, 1.0, 0.0));

    let unnamed_pid = enqueue(&fx, unnamed, candidate, 0.75, real_now());
    let empty_pid = enqueue(&fx, empty_named, candidate, 0.75, real_now());

    let metrics = Arc::new(AmbiguityResolverMetrics::new());
    let worker = AmbiguityResolverWorker::new(fx.stores.clone()).with_metrics(metrics.clone());
    glommio::LocalExecutor::default()
        .run(worker.tick(&fx.worker_ctx))
        .expect("tick must not fail on a source with no readable name");

    let rtxn = fx.metadata.read_txn().unwrap();
    for (pid, what) in [(unnamed_pid, "unnamed"), (empty_pid, "empty-named")] {
        assert_eq!(
            proposal_get(&rtxn, __ts(), pid).unwrap().unwrap().status,
            proposal_status::PENDING,
            "an {what} source was not measured, so its proposal stays pending",
        );
    }
    let m = metrics.snapshot();
    assert_eq!(m.proposals_rejected_total, 0);
    assert_eq!(m.proposals_promoted_to_merge_total, 0);
}

fn __ts() -> brain_metadata::RowScope {
    brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16])
}
