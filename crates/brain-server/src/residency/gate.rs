//! The shard's residency manager, installed: the read gate every read of a
//! space's data passes, and the source the residency worker runs (§8c).
//!
//! What it holds resident and drops: a space's own graph (builder, captured
//! structure, resident view) and its vector pools. Rows, the arena and the
//! archive are authoritative and never touched. Eviction closes the space's
//! store handle and drops its graph; a writer still holding the store keeps
//! it open until it finishes, so an in-flight write is never cut short — the
//! store it writes to stays open and only the derived RAM is released once
//! the write lets go.

use std::collections::HashMap;
use std::sync::Arc;

use brain_core::{NamespaceId, SpaceId};
use brain_index::SemanticRetriever;
use brain_metadata::tables::space::SpaceActivity;
use brain_ops::error::OpError;
use brain_ops::residency::ResidencyGate;
use brain_planner::executor::context::NamespaceStores;
use brain_workers::{ResidencyPass, ResidencyPassError, ResidencyPassFuture, ResidencySource};
use parking_lot::Mutex;

use super::policy::{FloorReason, Plan};
use super::{cost, ResidencyManagerError};

/// A namespace's resident allowance, applied when its budget is first
/// provisioned. From the `[residency]` config section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidencyLimits {
    /// Bytes a namespace's Active spaces may hold resident together.
    pub bytes_per_namespace: u64,
    /// Spaces a namespace may hold Active at once.
    pub spaces_per_namespace: u32,
    /// How long a space stays resident after activation before it may be
    /// evicted, so two spaces cannot thrash each other.
    pub minimum_residency_nanos: u64,
}

impl Default for ResidencyLimits {
    fn default() -> Self {
        Self {
            bytes_per_namespace: 2 * 1024 * 1024 * 1024,
            spaces_per_namespace: 256,
            minimum_residency_nanos: 300 * 1_000_000_000,
        }
    }
}

/// Replays one space's deferred WAL records (§4b): `(namespace, space,
/// from_lsn)` → records applied.
pub type DeferredReplay = dyn Fn(u32, [u8; 16], u64) -> Result<u64, String> + Send + Sync;

/// Activation measurements (§8c): how long each activation took and how big
/// the space was. The activation estimate is in bytes because no time model
/// has data behind it; these histograms are that data.
#[derive(Debug)]
pub struct ActivationMetrics {
    /// Wall time of each activation, deferred replay and keyword-index
    /// recovery included, in ms.
    pub duration_ms: crate::metrics::histogram::Histogram,
    /// The vector count of each activated space.
    pub vectors: crate::metrics::histogram::Histogram,
}

/// Vector-count buckets for [`ActivationMetrics::vectors`]: around the
/// brute-force tier and the resident-graph ceiling.
const ACTIVATION_VECTOR_BUCKETS: &[f64] = &[
    100.0,
    1_000.0,
    5_000.0,
    20_000.0,
    50_000.0,
    100_000.0,
    250_000.0,
    1_000_000.0,
];

impl Default for ActivationMetrics {
    fn default() -> Self {
        Self {
            duration_ms: crate::metrics::histogram::Histogram::new_default_ms(),
            vectors: crate::metrics::histogram::Histogram::new(ACTIVATION_VECTOR_BUCKETS),
        }
    }
}

/// Recalls of one space since the last pass: `(latest, count)`.
type RecallCount = (u64, u64);

/// The installed residency manager. Cheap to share; one per shard.
pub struct ShardResidency {
    stores: NamespaceStores,
    semantic: Arc<dyn SemanticRetriever>,
    limits: ResidencyLimits,
    /// Recalls counted since the last pass, per space: `(latest, count)`.
    /// Counted in RAM so a read never pays a commit; the pass folds them
    /// into each space's recency pair.
    recalls: Mutex<HashMap<(u32, [u8; 16]), RecallCount>>,
    /// The shard's keyword-index registry and the directory its spaces'
    /// indexes live under. An activation recovers the space's indexes here:
    /// boot recovers Active spaces only, so an Inactive space's are first
    /// checked when it is activated.
    lexical: Option<(Arc<brain_index::LexicalIndexes>, std::path::PathBuf)>,
    /// Replays a space's records a lazy boot deferred, before it activates.
    deferred_replay: Option<Arc<DeferredReplay>>,
    /// Open transactions, so a space with one is never evicted. Set once the
    /// ops context that owns the store exists.
    txns: std::sync::OnceLock<Arc<brain_ops::TxnStore>>,
    /// Activation durations and sizes.
    metrics: Arc<ActivationMetrics>,
}

impl ShardResidency {
    #[must_use]
    pub fn new(
        stores: NamespaceStores,
        semantic: Arc<dyn SemanticRetriever>,
        limits: ResidencyLimits,
    ) -> Self {
        Self {
            stores,
            semantic,
            limits,
            recalls: Mutex::new(HashMap::new()),
            lexical: None,
            deferred_replay: None,
            txns: std::sync::OnceLock::new(),
            metrics: Arc::new(ActivationMetrics::default()),
        }
    }

    /// Record activations into `metrics` (shared with `/metrics`).
    #[must_use]
    pub fn with_metrics(mut self, metrics: Arc<ActivationMetrics>) -> Self {
        self.metrics = metrics;
        self
    }

    /// Consult `txns` so a space with an open transaction is never evicted.
    pub fn set_txn_store(&self, txns: Arc<brain_ops::TxnStore>) {
        let _ = self.txns.set(txns);
    }

    /// Whether `space` (ordinal `ord`) has a write in flight — its store
    /// held beyond the resident set — or a transaction open (§8c).
    fn busy(&self, namespace: NamespaceId, space: [u8; 16], ord: u16) -> bool {
        self.stores.space_in_use_at(namespace, ord)
            || self
                .txns
                .get()
                .is_some_and(|txns| txns.has_open_txn(namespace, SpaceId::from(space)))
    }

    /// The runtime exclusions of `namespace`'s spaces: every busy one.
    fn runtime_exclusions(
        &self,
        db: &brain_metadata::MetadataDb,
        namespace: u32,
    ) -> Vec<([u8; 16], super::policy::Exclusion)> {
        let id = NamespaceId::from(namespace);
        db.space_ordinals(namespace)
            .unwrap_or_default()
            .into_iter()
            .filter(|(space, ord)| self.busy(id, *space, *ord))
            .map(|(space, _)| (space, super::policy::Exclusion::InFlightWrite))
            .collect()
    }

    /// Replay each activated space's deferred WAL records (§4b) through
    /// `replay` before it serves.
    #[must_use]
    pub fn with_deferred_replay(mut self, replay: Arc<DeferredReplay>) -> Self {
        self.deferred_replay = Some(replay);
        self
    }

    /// Replay what a lazy boot deferred for `space`, then clear its pending
    /// row. Nothing to do when the space has none. Writes to the space are
    /// held off by this gate while it is Inactive, so no record of it can
    /// be appended behind the read.
    fn replay_deferred(
        &self,
        db: &brain_metadata::MetadataDb,
        namespace: u32,
        space: [u8; 16],
    ) -> Result<(), OpError> {
        use brain_metadata::tables::residency::{replay_pending_clear, replay_pending_get};
        let from = {
            let rtxn = db
                .read_txn()
                .map_err(|e| OpError::Internal(format!("activation: read_txn: {e}")))?;
            replay_pending_get(&rtxn, namespace, space)
                .map_err(|e| OpError::Internal(format!("activation: pending replay: {e}")))?
        };
        let Some(from) = from else {
            return Ok(());
        };
        let replay = self.deferred_replay.as_ref().ok_or_else(|| {
            OpError::Internal("activation: the space has deferred records and no replay".into())
        })?;
        let applied = replay(namespace, space, from)
            .map_err(|e| OpError::Internal(format!("activation: deferred replay: {e}")))?;
        let wtxn = db
            .write_txn()
            .map_err(|e| OpError::Internal(format!("activation: write_txn: {e}")))?;
        replay_pending_clear(&wtxn, namespace, space)
            .map_err(|e| OpError::Internal(format!("activation: clear pending: {e}")))?;
        wtxn.commit()
            .map_err(|e| OpError::Internal(format!("activation: commit: {e}")))?;
        tracing::info!(
            target: "brain_server::residency",
            namespace,
            from_lsn = from,
            applied,
            "activated space replayed its deferred WAL records",
        );
        Ok(())
    }

    /// Recover each activated space's keyword indexes in `indexes`, whose
    /// directories live under `tantivy_dir`.
    #[must_use]
    pub fn with_lexical(
        mut self,
        indexes: Arc<brain_index::LexicalIndexes>,
        tantivy_dir: std::path::PathBuf,
    ) -> Self {
        self.lexical = Some((indexes, tantivy_dir));
        self
    }

    /// Open the space being activated and recover its keyword indexes: the
    /// work boot skipped because the space was not Active then.
    fn open_for_activation(&self, namespace: u32, space: [u8; 16]) -> Result<(), OpError> {
        let namespace = NamespaceId::from(namespace);
        let store = self
            .stores
            .space(namespace, space)
            .map_err(|e| OpError::Internal(format!("activation: space store: {e}")))?;
        let Some((indexes, dir)) = &self.lexical else {
            return Ok(());
        };
        let ord = self
            .stores
            .space_ord(namespace, space)
            .map_err(|e| OpError::Internal(format!("activation: space ordinal: {e}")))?;
        let key = brain_index::LexicalKey {
            namespace,
            space_ord: ord,
        };
        let dirs = brain_ops::index::text_indexer::ShardLexicalDirs::new(dir);
        crate::shard::tantivy_recovery::recover_tantivy_on_open(indexes, &dirs, &[(key, &store)])
            .map_err(|e| OpError::Internal(format!("activation: keyword index recovery: {e}")))
    }

    /// Provision `namespace`'s budget from the configured limits when it has
    /// none. A provisioned budget is never overwritten here.
    fn ensure_budget(
        &self,
        db: &brain_metadata::MetadataDb,
        namespace: u32,
    ) -> Result<(), ResidencyManagerError> {
        super::provision(
            db,
            namespace,
            self.limits.bytes_per_namespace,
            self.limits.spaces_per_namespace,
            self.limits.minimum_residency_nanos,
        )
        .map(|_| ())
    }

    /// Make an Inactive space Active, evicting what the plan names first.
    fn activate(
        &self,
        db: &brain_metadata::MetadataDb,
        namespace: u32,
        space: [u8; 16],
        vectors: u64,
    ) -> Result<cost::ActivationEstimate, OpError> {
        let started = std::time::Instant::now();
        self.ensure_budget(db, namespace).map_err(internal)?;
        let now = now_nanos();
        let estimate = cost::ActivationEstimate::for_space(vectors);
        let exclusions = self.runtime_exclusions(db, namespace);
        match super::plan_activation(db, namespace, space, vectors, now, &exclusions)
            .map_err(internal)?
        {
            Plan::Fits => {}
            Plan::EvictFirst(victims) => {
                for victim in victims {
                    self.evict(db, namespace, victim.space_id, now)
                        .map_err(internal)?;
                }
            }
            Plan::Refused(reason) => {
                return Err(OpError::ActivationRefused(match reason {
                    FloorReason::LargerThanBudget { bytes, bytes_limit } => format!(
                        "the space makes {bytes} bytes resident, more than the namespace's \
                         whole allowance of {bytes_limit} bytes"
                    ),
                    FloorReason::NoEvictableSpace {
                        bytes_short,
                        spaces_short,
                    } => format!(
                        "the namespace is at its resident floor: evicting every evictable space \
                         still leaves {bytes_short} bytes and {spaces_short} spaces short of \
                         the {} bytes this space makes resident",
                        estimate.bytes
                    ),
                }));
            }
        }
        self.replay_deferred(db, namespace, space)?;
        self.open_for_activation(namespace, space)?;
        match super::commit_activation(db, namespace, space, vectors, now) {
            Ok(estimate) => {
                // The space is Active: pay its read cost now (§14), so the
                // measured activation includes the bulk decrypt.
                self.semantic.activate_space(namespace, space);
                let elapsed = started.elapsed();
                self.metrics
                    .duration_ms
                    .observe_ms(elapsed.as_secs_f64() * 1000.0);
                #[allow(clippy::cast_precision_loss)]
                self.metrics.vectors.observe(vectors as f64);
                tracing::info!(
                    target: "brain_server::residency",
                    namespace,
                    vectors,
                    estimate_bytes = estimate.bytes,
                    elapsed_ms = elapsed.as_millis() as u64,
                    "space activated",
                );
                Ok(estimate)
            }
            Err(ResidencyManagerError::BudgetExceeded {
                bytes, headroom, ..
            }) => Err(OpError::ActivationRefused(format!(
                "the space makes {bytes} bytes resident and the namespace has {headroom} \
                     bytes of headroom"
            ))),
            Err(e) => Err(internal(e)),
        }
    }

    /// Evict one space: its state goes Inactive and its RAM is released.
    fn evict(
        &self,
        db: &brain_metadata::MetadataDb,
        namespace: u32,
        space: [u8; 16],
        now: u64,
    ) -> Result<(), ResidencyManagerError> {
        let busy = db
            .space_ordinals(namespace)
            .unwrap_or_default()
            .into_iter()
            .find(|(id, _)| *id == space)
            .is_some_and(|(_, ord)| self.busy(NamespaceId::from(namespace), space, ord));
        super::evict(
            db,
            namespace,
            space,
            now,
            busy.then_some(super::policy::Exclusion::InFlightWrite),
        )?;
        self.release_ram(namespace, space);
        Ok(())
    }

    fn release_ram(&self, namespace: u32, space: [u8; 16]) {
        self.semantic.release_space(namespace, space);
        if let Err(error) = self.stores.close_space(NamespaceId::from(namespace), space) {
            tracing::warn!(
                target: "brain_server::residency",
                namespace,
                %error,
                "an evicted space's store stayed in the resident set; it closes when the set \
                 next turns over",
            );
        }
    }

    /// One bounded pass: fold counted recalls into recency rows, then for
    /// every namespace reconcile its charges, charge the Active spaces never
    /// charged, and evict coldest-first while it is over a ceiling.
    fn pass(&self, max_evictions: usize) -> Result<ResidencyPass, ResidencyManagerError> {
        let mut report = ResidencyPass::default();
        let recalls = std::mem::take(&mut *self.recalls.lock());
        for ((namespace, space), (last, count)) in recalls {
            let Ok(db) = self.stores.namespace(NamespaceId::from(namespace)) else {
                continue;
            };
            match super::note_recalls(&db, namespace, space, last, count) {
                Ok(()) | Err(ResidencyManagerError::UnknownSpace { .. }) => {}
                Err(e) => return Err(e),
            }
        }
        let now = now_nanos();
        let mut evicted = 0usize;
        for (namespace, db) in self.stores.sweep_namespaces() {
            let namespace = namespace.raw();
            self.ensure_budget(&db, namespace)?;
            let reconciled = super::reconcile(&db, namespace)?;
            if reconciled.drifted() {
                report.reconciled += 1;
            }
            for space in reconciled.active_but_uncharged {
                let vectors = space_vectors(&db, namespace, space).unwrap_or(0);
                super::commit_activation(&db, namespace, space, vectors, now)?;
            }
            let exclusions = self.runtime_exclusions(&db, namespace);
            for victim in super::over_budget_victims(&db, namespace, now, &exclusions)? {
                if evicted >= max_evictions {
                    break;
                }
                match self.evict(&db, namespace, victim, now) {
                    Ok(()) => evicted += 1,
                    Err(ResidencyManagerError::EvictionRefused { .. }) => {}
                    Err(e) => return Err(e),
                }
            }
            if !super::over_budget_victims(&db, namespace, now, &exclusions)?.is_empty() {
                report.still_over_budget += 1;
            }
        }
        report.evicted = evicted;
        Ok(report)
    }
}

impl ResidencyGate for ShardResidency {
    fn admit(&self, namespace: NamespaceId, space: SpaceId, read: bool) -> Result<(), OpError> {
        let namespace = namespace.raw();
        let space: [u8; 16] = space.into();
        let db = self
            .stores
            .namespace(NamespaceId::from(namespace))
            .map_err(|e| OpError::Internal(format!("namespace store: {e}")))?;
        let meta = {
            let rtxn = db
                .read_txn()
                .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
            brain_metadata::space_get(&rtxn, namespace, space)
                .map_err(|e| OpError::Internal(format!("space registry: {e}")))?
        };
        // A space with no registry row holds nothing to make resident.
        let Some(meta) = meta else {
            return Ok(());
        };
        match meta.activity {
            SpaceActivity::Active if !read => Ok(()),
            SpaceActivity::Active => {
                let mut recalls = self.recalls.lock();
                let entry = recalls.entry((namespace, space)).or_insert((0, 0));
                entry.0 = now_nanos();
                entry.1 = entry.1.saturating_add(1);
                Ok(())
            }
            SpaceActivity::Offloaded => Err(OpError::ActivationRefused(
                "the space is Offloaded; restore it to Inactive before it can be activated".into(),
            )),
            SpaceActivity::Inactive => {
                let estimate = self.activate(&db, namespace, space, meta.memory_count)?;
                Err(OpError::SpaceActivating {
                    estimate_bytes: estimate.bytes,
                    // The activation has committed by the time this answer
                    // leaves, so asking again at once is served.
                    retry_after_ms: 1,
                })
            }
        }
    }

    fn catch_up(&self, namespace: NamespaceId, space: SpaceId) -> Result<(), OpError> {
        self.catch_up_space(namespace.raw(), space.into())
    }
}

impl ShardResidency {
    /// See [`ResidencyGate::catch_up`]. Reads only the pending marker unless
    /// the space has one, so a namespace-wide read over caught-up spaces
    /// opens nothing.
    fn catch_up_space(&self, namespace: u32, space: [u8; 16]) -> Result<(), OpError> {
        let db = self
            .stores
            .namespace(NamespaceId::from(namespace))
            .map_err(|e| OpError::Internal(format!("namespace store: {e}")))?;
        self.replay_deferred(&db, namespace, space)
    }
}

impl ResidencySource for ShardResidency {
    fn run_pass(&self, max_evictions: usize) -> ResidencyPassFuture<'_> {
        let outcome = self
            .pass(max_evictions)
            .map_err(|e| ResidencyPassError::Failed(e.to_string()));
        Box::pin(async move { outcome })
    }
}

/// The vector count a space's charge is computed from: its live memories.
fn space_vectors(db: &brain_metadata::MetadataDb, namespace: u32, space: [u8; 16]) -> Option<u64> {
    let rtxn = db.read_txn().ok()?;
    brain_metadata::space_get(&rtxn, namespace, space)
        .ok()
        .flatten()
        .map(|meta| meta.memory_count)
}

fn internal(e: ResidencyManagerError) -> OpError {
    OpError::Internal(format!("residency: {e}"))
}

fn now_nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_index::{
        RankedItem, SemanticError, SemanticQuery, SemanticRetrieverConfig, SemanticScope,
    };
    use brain_metadata::tables::residency::residency_get;
    use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
    use brain_metadata::MetadataDb;
    use brain_planner::executor::context::FixtureKeySources;

    const NS: u32 = 1;

    /// Records which spaces had their graph released.
    #[derive(Default)]
    struct Released(Mutex<Vec<(u32, [u8; 16])>>);

    impl SemanticRetriever for Released {
        fn retrieve(
            &self,
            _query: &SemanticQuery,
            _scope: SemanticScope,
            _config: &SemanticRetrieverConfig,
            _arena: Option<&dyn brain_index::SpaceVectorSource>,
        ) -> Result<Vec<RankedItem>, SemanticError> {
            Ok(Vec::new())
        }
        fn release_space(&self, namespace_id: u32, space: [u8; 16]) {
            self.0.lock().push((namespace_id, space));
        }
    }

    struct Fixture {
        _root: tempfile::TempDir,
        stores: NamespaceStores,
        released: Arc<Released>,
        gate: ShardResidency,
    }

    fn fixture(limits: ResidencyLimits) -> Fixture {
        let root = tempfile::tempdir().unwrap();
        let shard = Arc::new(
            MetadataDb::open(brain_storage::ShardPaths::at(root.path()).metadata_db()).unwrap(),
        );
        let stores = NamespaceStores::new(shard, root.path().to_path_buf())
            .with_key_sources(Arc::new(FixtureKeySources));
        let released = Arc::new(Released::default());
        let gate = ShardResidency::new(stores.clone(), released.clone(), limits);
        Fixture {
            _root: root,
            stores,
            released,
            gate,
        }
    }

    fn ns_db(f: &Fixture) -> Arc<MetadataDb> {
        f.stores.namespace(NamespaceId::from(NS)).unwrap()
    }

    fn seed(f: &Fixture, space: [u8; 16], activity: SpaceActivity, memories: u64) {
        let db = ns_db(f);
        let wtxn = db.write_txn().unwrap();
        let mut row = SpaceMetadata::new(1, String::new(), None);
        row.activity = activity;
        row.memory_count = memories;
        wtxn.open_table(SPACES_TABLE)
            .unwrap()
            .insert(&space_key(NS, space), &row)
            .unwrap();
        wtxn.commit().unwrap();
    }

    fn activity(f: &Fixture, space: [u8; 16]) -> SpaceActivity {
        let db = ns_db(f);
        let rtxn = db.read_txn().unwrap();
        brain_metadata::space_get(&rtxn, NS, space)
            .unwrap()
            .unwrap()
            .activity
    }

    fn read(f: &Fixture, space: [u8; 16]) -> Result<(), OpError> {
        f.gate
            .admit(NamespaceId::from(NS), SpaceId::from(space), true)
    }

    fn no_minimum() -> ResidencyLimits {
        ResidencyLimits {
            minimum_residency_nanos: 0,
            ..ResidencyLimits::default()
        }
    }

    /// A read of an Active space is admitted and counted; the pass folds the
    /// count into the space's recency pair, which is what eviction orders by.
    #[test]
    fn an_active_read_is_admitted_and_its_recall_reaches_the_recency_row() {
        let f = fixture(no_minimum());
        seed(&f, [1; 16], SpaceActivity::Active, 10);
        read(&f, [1; 16]).unwrap();
        read(&f, [1; 16]).unwrap();
        f.gate.pass(16).unwrap();
        let db = ns_db(&f);
        let row = residency_get(&db.read_txn().unwrap(), NS, [1; 16])
            .unwrap()
            .unwrap();
        assert_eq!(row.recall_count, 2);
        assert!(row.last_recalled_at_unix_nanos > 0);
        assert!(
            row.charged_bytes > 0,
            "an Active space is charged by the first pass"
        );
    }

    /// A read of an Inactive space starts its activation and is answered
    /// with `SpaceActivating`; the next read is served.
    #[test]
    fn an_inactive_read_activates_the_space_and_says_so() {
        let f = fixture(no_minimum());
        seed(&f, [2; 16], SpaceActivity::Inactive, 10);
        match read(&f, [2; 16]) {
            Err(OpError::SpaceActivating { estimate_bytes, .. }) => {
                assert_eq!(estimate_bytes, cost::space_resident_bytes(10));
            }
            other => panic!("expected SpaceActivating, got {other:?}"),
        }
        assert_eq!(activity(&f, [2; 16]), SpaceActivity::Active);
        read(&f, [2; 16]).unwrap();
    }

    /// A write passes the gate like a read: an Inactive space is activated
    /// before anything is written to it. A write to an Active space does not
    /// count as a recall — eviction follows recall, never writes.
    #[test]
    fn a_write_is_gated_but_never_counted_as_a_recall() {
        let f = fixture(no_minimum());
        seed(&f, [10; 16], SpaceActivity::Inactive, 1);
        assert!(matches!(
            f.gate
                .admit(NamespaceId::from(NS), SpaceId::from([10; 16]), false),
            Err(OpError::SpaceActivating { .. })
        ));
        assert_eq!(activity(&f, [10; 16]), SpaceActivity::Active);
        f.gate
            .admit(NamespaceId::from(NS), SpaceId::from([10; 16]), false)
            .unwrap();
        f.gate.pass(16).unwrap();
        let db = ns_db(&f);
        let row = residency_get(&db.read_txn().unwrap(), NS, [10; 16])
            .unwrap()
            .unwrap();
        assert_eq!(row.recall_count, 0);
    }

    /// An Offloaded space is never activated by a read.
    #[test]
    fn an_offloaded_read_is_refused() {
        let f = fixture(no_minimum());
        seed(&f, [3; 16], SpaceActivity::Offloaded, 10);
        assert!(matches!(
            read(&f, [3; 16]),
            Err(OpError::ActivationRefused(_))
        ));
        assert_eq!(activity(&f, [3; 16]), SpaceActivity::Offloaded);
    }

    /// A space larger than the namespace's whole allowance is refused, with
    /// the reason, rather than thrashing everything else out.
    #[test]
    fn a_space_larger_than_the_allowance_is_refused() {
        let f = fixture(ResidencyLimits {
            bytes_per_namespace: cost::space_resident_bytes(5),
            ..no_minimum()
        });
        seed(&f, [4; 16], SpaceActivity::Inactive, 6);
        match read(&f, [4; 16]) {
            Err(OpError::ActivationRefused(why)) => assert!(why.contains("allowance"), "{why}"),
            other => panic!("expected ActivationRefused, got {other:?}"),
        }
        assert_eq!(activity(&f, [4; 16]), SpaceActivity::Inactive);
    }

    /// Activating into a full namespace evicts its coldest space first, and
    /// the eviction releases that space's RAM.
    #[test]
    fn activation_into_a_full_namespace_evicts_the_coldest_space() {
        let f = fixture(ResidencyLimits {
            spaces_per_namespace: 2,
            ..no_minimum()
        });
        seed(&f, [5; 16], SpaceActivity::Active, 1);
        seed(&f, [6; 16], SpaceActivity::Active, 1);
        seed(&f, [7; 16], SpaceActivity::Inactive, 1);
        f.gate.pass(16).unwrap();
        // [6] is the one recalled; [5] is the coldest.
        read(&f, [6; 16]).unwrap();
        f.gate.pass(16).unwrap();

        assert!(matches!(
            read(&f, [7; 16]),
            Err(OpError::SpaceActivating { .. })
        ));
        assert_eq!(activity(&f, [5; 16]), SpaceActivity::Inactive);
        assert_eq!(activity(&f, [6; 16]), SpaceActivity::Active);
        assert_eq!(activity(&f, [7; 16]), SpaceActivity::Active);
        assert_eq!(*f.released.0.lock(), vec![(NS, [5; 16])]);
    }

    /// One namespace's spaces never evict another namespace's: budgets are
    /// partitioned, so the pass only trims the namespace that is over.
    #[test]
    fn the_pass_evicts_only_inside_the_namespace_that_is_over() {
        let f = fixture(ResidencyLimits {
            spaces_per_namespace: 1,
            ..no_minimum()
        });
        seed(&f, [8; 16], SpaceActivity::Active, 1);
        seed(&f, [9; 16], SpaceActivity::Active, 1);
        read(&f, [9; 16]).unwrap();
        let report = f.gate.pass(16).unwrap();
        assert_eq!(report.evicted, 1);
        assert_eq!(activity(&f, [8; 16]), SpaceActivity::Inactive);
        assert_eq!(activity(&f, [9; 16]), SpaceActivity::Active);
    }

    /// A namespace over its space ceiling with two Active spaces; the
    /// recalled one is `keep`, so the other is the coldest.
    fn over_by_one(f: &Fixture, cold: [u8; 16], keep: [u8; 16]) {
        seed(f, cold, SpaceActivity::Active, 1);
        seed(f, keep, SpaceActivity::Active, 1);
        read(f, keep).unwrap();
    }

    /// A space whose store something holds — a write in flight — is skipped
    /// by eviction even when it is the coldest (§8c).
    #[test]
    fn a_space_with_a_write_in_flight_is_never_evicted() {
        let f = fixture(ResidencyLimits {
            spaces_per_namespace: 1,
            ..no_minimum()
        });
        over_by_one(&f, [11; 16], [12; 16]);
        let held = f.stores.space(NamespaceId::from(NS), [11; 16]).unwrap();
        f.gate.pass(16).unwrap();
        assert_eq!(
            activity(&f, [11; 16]),
            SpaceActivity::Active,
            "the busy space is excluded though it is the coldest"
        );
        assert_eq!(
            activity(&f, [12; 16]),
            SpaceActivity::Inactive,
            "the other one goes"
        );
        drop(held);
        let db = ns_db(&f);
        f.gate
            .evict(&db, NS, [11; 16], now_nanos())
            .expect("once the write lets go it is evictable");
    }

    /// A space with erasure phase 2 outstanding is never evicted, by the
    /// pass or directly, until the completion clears its marker.
    #[test]
    fn a_space_owing_erasure_phase_two_is_never_evicted() {
        use brain_metadata::tables::residency::{phase2_pending_complete, phase2_pending_note};
        let f = fixture(ResidencyLimits {
            spaces_per_namespace: 1,
            ..no_minimum()
        });
        over_by_one(&f, [13; 16], [14; 16]);
        let db = ns_db(&f);
        let wtxn = db.write_txn().unwrap();
        phase2_pending_note(&wtxn, NS, [13; 16], 7).unwrap();
        wtxn.commit().unwrap();

        f.gate.pass(16).unwrap();
        assert_eq!(activity(&f, [13; 16]), SpaceActivity::Active);
        assert!(matches!(
            f.gate.evict(&db, NS, [13; 16], now_nanos()),
            Err(ResidencyManagerError::EvictionRefused { .. })
        ));

        let wtxn = db.write_txn().unwrap();
        assert_eq!(phase2_pending_complete(&wtxn, NS, 7).unwrap(), 1);
        wtxn.commit().unwrap();
        f.gate
            .evict(&db, NS, [13; 16], now_nanos())
            .expect("evictable once phase 2 completes");
    }

    /// Each activation is measured: its duration and the space's size.
    #[test]
    fn an_activation_is_measured() {
        let f = fixture(no_minimum());
        seed(&f, [15; 16], SpaceActivity::Inactive, 42);
        assert!(matches!(
            read(&f, [15; 16]),
            Err(OpError::SpaceActivating { .. })
        ));
        assert_eq!(f.gate.metrics.duration_ms.snapshot().count, 1);
        let vectors = f.gate.metrics.vectors.snapshot();
        assert_eq!(vectors.count, 1);
        assert_eq!(vectors.sum, 42.0);
    }
}
