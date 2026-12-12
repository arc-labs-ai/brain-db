//! `OpsContext` — the per-shard handle bag handlers consume.
//!
//! Thin wrapper over `brain_planner::ExecutorContext` for v1. Each
//! later addition that needs new shared state (txn store, subscribe
//! broadcast) adds a field non-breakingly.
//!
//! `OpsContext` is transitively `!Send`, because `ExecutorContext`
//! holds an `Arc<dyn WriterHandle>` and `WriterHandle` is not
//! `Send + Sync`. Single-threaded use is enforced by the per-shard
//! Glommio executor, not by the field types: the interior handles are
//! `Arc`, so nothing in the type system stops a caller from moving one
//! across threads.

use crate::clock::now_unix_nanos;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

use brain_extractors::{ClassifierConfig, ExtractorRegistry};
use brain_index::{EntityVectorIndex, GraphRetriever, LexicalRetriever, SemanticRetriever};
use brain_llm::LlmCredentialResolver;
use brain_metadata::LlmCacheDb;
use brain_planner::executor::ResidentSpaceRead;
use brain_planner::{ExecutorContext, PlannerContext};
#[cfg(feature = "rerank")]
use brain_rerank::RerankService;
use parking_lot::{Mutex, RwLock};

use crate::embed_credential::{
    EmbedKeyProbe, EmbedProviderRegistry, NoEmbedCredentialPolicy, TenantEmbedderResolver,
};
use crate::handlers::HypeCleanup;
use crate::index::text_indexer::LexicalUpdates;
use crate::metrics::{QueryMetrics, RetrieverMetrics};
use crate::state::access_buffer::AccessBuffer;
use crate::subject_recall::SubjectRecallLimits;
use crate::subscribe::{EventBus, EventEnvelope, SubscriptionRegistry};
use crate::txn::TxnStore;
use crate::writer::WalSink;

/// Default bounded poll window for the one-shot SUBSCRIBE dispatcher
/// path. The long-lived stream bypasses this entirely.
pub const DEFAULT_SUBSCRIBE_POLL_WINDOW: Duration = Duration::from_secs(5);

/// Default window a traced ENCODE (`trace = true`) waits for this write's
/// async background stages — extractor, auto-edge, temporal-edge — to
/// publish their completion before the trace gives up and marks the
/// stragglers `Timeout`. The wait is event-driven and returns the instant
/// the last stage completes, so this bounds only the pathological
/// never-completes case; the common path returns in extraction latency
/// (~1–10s). Sized to comfortably cover the LLM extractor's own 30s
/// per-call timeout plus queue + apply, so a slow-but-succeeding extraction
/// is captured in the trace instead of being misreported as a timeout.
/// Trace is opt-in, so this only ever blocks a caller that explicitly asked
/// to observe the drained stages.
pub const DEFAULT_ENCODE_TRACE_DRAIN_WINDOW: Duration = Duration::from_secs(35);

/// Per-shard cross-encoder slot. The two variants keep "model failed to
/// load" and "operator turned this off" apart, which a bare
/// `Option<Arc<CrossEncoder>>` could not.
///
/// The shard spawn path resolves which variant applies: an
/// enabled-but-unloadable model is a spawn failure (an operator
/// misconfiguration we refuse to mask), and an explicitly disabled
/// model lands as `Disabled`.
///
/// Rerank is first-class and always-on: when the slot is `Enabled`,
/// every RECALL / QUERY reranks automatically. `Disabled` means the
/// operator opted out of the load — recall succeeds with RRF-only
/// ordering, never an error. There is no per-request toggle to
/// conflict with the slot state.
#[derive(Clone)]
pub enum CrossEncoderSlot {
    /// Operator enabled rerank and the model loaded cleanly. The
    /// inner handle is the off-core rerank service: every concurrent
    /// rerank call on this shard funnels through its worker thread,
    /// so the forward pass never blocks the shard core.
    #[cfg(feature = "rerank")]
    Enabled(Arc<RerankService>),
    /// Operator set `rerank.enabled = false` in config. Recall runs
    /// RRF-only — no rerank stage, no error.
    Disabled,
}

impl CrossEncoderSlot {
    /// True iff the operator enabled rerank and the model loaded.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        match self {
            #[cfg(feature = "rerank")]
            Self::Enabled(_) => true,
            Self::Disabled => false,
        }
    }

    /// Borrow the underlying rerank service. `None` when the slot is
    /// `Disabled` — the executor's always-on rerank stage skips and
    /// returns RRF-only ordering.
    #[must_use]
    #[cfg(feature = "rerank")]
    pub fn as_arc(&self) -> Option<&Arc<RerankService>> {
        match self {
            Self::Enabled(e) => Some(e),
            Self::Disabled => None,
        }
    }
}

#[derive(Clone)]
pub struct OpsContext {
    recall_diversity_threshold: f32,
    recall_subject_limits: SubjectRecallLimits,
    hype_cleanup: Arc<HypeCleanup>,
    /// Inner executor context — embedder, index, metadata, writer.
    /// Handlers borrow this to call brain-planner's `execute_*`.
    pub executor: ExecutorContext,
    caller_namespace_name: Option<(brain_core::NamespaceId, Arc<str>)>,
    /// Wire-level session that issued **this request**, stamped
    /// per-request by `brain-ops::dispatch` from the authenticated
    /// caller. Transaction handlers compare it against the opener's
    /// `TxnEntry::connection_id` so only the connection that opened a
    /// txn can read its pending writes, buffer into it, or commit/abort
    /// it. All-zero means "no session" (in-process test path); a txn
    /// opened without a session imposes no ownership binding.
    pub caller_connection_id: [u8; 16],
    /// The trust tier **this request's** identity may act and write at
    /// (§12a), stamped per-request by `brain-ops::dispatch` from the
    /// authenticated caller.
    ///
    /// Derived from provenance — the credential and whether the channel is
    /// delegated — never from a request field, because a self-declared tier
    /// is the first thing an attacker would set. The four operations that
    /// move a claim's currency compare it against the highest tier present in
    /// the contest. Defaults to `Observed`, the tier a delegated channel
    /// gets, so a call site that forgets to stamp it cannot defeat an
    /// `Asserted` or `Curated` claim.
    pub caller_trust_tier: brain_core::TrustTier,
    /// The writer channel **this request's** claims are keyed on (§6c
    /// rung 3), stamped per-request by `brain-ops::dispatch` from the
    /// authenticated caller's credential.
    ///
    /// Two claims in one `(subject, predicate)` cell from the same channel
    /// are one source correcting itself; two channels are a dispute. The
    /// default is the all-zero first-party channel, which a call site that
    /// forgets to stamp it shares with every other such call site — so an
    /// unstamped write reads as self-correction rather than as a dispute.
    pub caller_writer_channel: brain_core::WriterChannel,
    /// The subject whose mentions **this request's** entity writes belong
    /// to (§3c), stamped per-request by `brain-ops::dispatch`.
    ///
    /// Every spelling of an entity's name lives on a mention sealed under
    /// one subject's data key, so an entity write names a subject or it
    /// does not happen. A delegated request carries the end user it acts
    /// for, and this is the subject derived from it. `None` means this
    /// request names none, and the entity handlers refuse rather than
    /// attribute the mention to the credential that carried it: filing every
    /// end user's mentions under the delegating key would put one identity
    /// on all of them and take them all out of reach of any one erasure.
    pub caller_subject: Option<brain_metadata::tables::entity_mention::SubjectId>,
    /// The transaction's begin-time generation and actor scope, installed
    /// only after the server validates it against the authenticated request.
    transaction_authority: Option<crate::handlers::txn::TxnAuthority>,
    /// The read permit on the exact generation the native space owner
    /// admitted for this authorized transaction request; held for the request.
    transaction_space_reader: Option<ResidentSpaceRead>,
    /// Planner-side config + budgets. Defaults are fine for v1; the
    /// builder is here so the server can override budgets at startup.
    pub planner_ctx: PlannerContext,
    /// How many shards this deployment runs.
    ///
    /// A handler only ever sees its own shard's data, so this is what
    /// lets a per-shard answer say whether it is the WHOLE answer:
    /// `SPACE_LIST` is complete at `1` and partial above it. Defaults to
    /// `1`; the shard-spawn path overrides it with the real count.
    pub shard_count: usize,
    /// Per-shard transaction registry.
    pub txn_store: Arc<TxnStore>,
    /// Per-shard change-feed bus. Cross-shard fan-out is the
    /// connection layer's job.
    pub events: Arc<EventBus>,
    /// Per-shard subscription registry.
    pub subscriptions: Arc<SubscriptionRegistry>,
    /// One-shot dispatcher poll window for `handle_subscribe`. Tests
    /// override this to keep the timeout-path test fast.
    pub subscribe_poll_window: Duration,
    /// How long a traced ENCODE waits for this write's async background
    /// stages to drain before marking the stragglers `Timeout`. See
    /// [`DEFAULT_ENCODE_TRACE_DRAIN_WINDOW`]. Tests override this to keep
    /// the timeout-path fast.
    pub encode_trace_drain_window: Duration,
    /// Recently-accessed memory ids.
    pub access_buffer: Arc<AccessBuffer>,
    /// Live extractor registry. Populated at server startup by the
    /// system-schema bootstrap; defaults to empty.
    /// Wrapped in `RwLock` because a `SCHEMA_UPLOAD` that declares a
    /// new extractor rebuilds and swaps the registry live (via the
    /// extractor worker; see [`Self::extractors_dirty`]).
    pub extractor_registry: Arc<RwLock<ExtractorRegistry>>,
    /// Set by the `SCHEMA_UPLOAD` handler after a schema that may have
    /// added or changed extractor rows commits durably. The per-shard
    /// extractor worker consumes this at the top of its next cycle:
    /// when set, it rebuilds the registry from the freshly-persisted
    /// `EXTRACTORS_TABLE` rows and swaps it into `extractor_registry`,
    /// so a newly-declared extractor fires without a shard restart.
    /// Rebuilding off the request path keeps the heavy materialize
    /// dependencies (classifier model, LLM router) off the hot handler
    /// path — the handler only flips this flag.
    pub extractors_dirty: Arc<AtomicBool>,
    /// Per-deployment classifier config (operator-provided NER
    /// model path). Defaults to `unloaded`; operators wire
    /// `[extractors.classifier] model_path` via `with_classifier_config`.
    pub classifier_config: Arc<ClassifierConfig>,
    /// Per-shard LLM extractor response cache.
    /// `None` when no API keys are configured, the cache file
    /// failed to open, or no LLM extractors are registered.
    /// LLM extractors thread this into their cache lookups via
    /// the registry; later ops (RECALL provenance lookups, cache
    /// admin endpoints) can read through this field directly.
    pub llm_cache: Option<Arc<Mutex<LlmCacheDb>>>,
    /// Per-namespace LLM credential resolution (BYOK).
    ///
    /// ENCODE consults this **synchronously** so a namespace with no usable
    /// provider key is rejected at the door with an actionable error, instead
    /// of acknowledging the write and then silently failing derivation —
    /// which would leave the memory stored but ungrounded, with nothing to
    /// tell the caller why recall got worse.
    ///
    /// Only the cache-only probe (`can_serve`) is used here: the write path
    /// must not block on a network round trip. An `Option::None` answer means
    /// "unknown without I/O" and **admits** the write; a cold cache is not
    /// evidence of a missing key.
    pub llm_credential_resolver: Option<Arc<dyn LlmCredentialResolver>>,
    /// Brain's own credential store, where a tenant's provider key lives.
    ///
    /// The resolver above reads through this same store; this field is the
    /// write side, used by the LLM_CREDENTIAL ops. `None` on a deployment
    /// with no store wired, which refuses those ops rather than pretending
    /// to accept a key it cannot persist.
    pub llm_credentials: Option<Arc<brain_metadata::llm_credential::LlmCredentialAccess>>,
    /// The operator's embedding-provider registry, as the credential tier
    /// reads it. `None` on a deployment with no hosted embedding providers
    /// configured, which refuses the EMBED_CREDENTIAL ops rather than
    /// accepting a key against a provider it cannot describe.
    pub embed_provider_registry: Option<Arc<dyn EmbedProviderRegistry>>,
    /// Exercises a candidate embedding key at registration. `None` leaves a
    /// registration unproven — it is still subject to the vector-space
    /// check, which is the safety-critical one.
    pub embed_key_probe: Option<Arc<dyn EmbedKeyProbe>>,
    /// Resolves the embedder a tenant's writes and reads run through.
    /// `None` means every tenant embeds on the operator's key.
    pub tenant_embedder_resolver: Option<Arc<dyn TenantEmbedderResolver>>,
    /// The process's cue cache, which every embedder this shard hands out is
    /// scoped through, one namespace at a time. Disabled unless installed.
    pub cue_cache: Arc<brain_embed::CueCache>,
    /// What to do with a write whose tenant has registered no embedding
    /// credential. The operator's call, because it decides who pays.
    pub no_embed_credential_policy: NoEmbedCredentialPolicy,
    /// When a recall's query-cue embed sends its one hedge.
    query_embed_hedge: crate::QueryEmbedHedge,
    /// The shard's lexical indexers, the destination of every committed
    /// change to a space's lexical documents.
    pub lexical: LexicalUpdates,
    /// Per-shard lexical retriever. Reads the tantivy indexes
    /// maintained by the text-indexer workers. Mandatory: tantivy
    /// is a core shard capability, and a shard that can't serve
    /// lexical queries refuses to spawn (see `ShardError::TantivyInitFailed`).
    pub lexical_retriever: Arc<dyn LexicalRetriever>,
    /// Per-shard semantic retriever. Reads the memory HNSW + the
    /// statement HNSW. Mandatory once the shard is spawned — the
    /// HNSW is constructed at spawn time and can't be missing.
    pub semantic_retriever: Arc<dyn SemanticRetriever>,
    /// Per-shard graph retriever. Reads the entity / relation /
    /// statement redb tables. Mandatory: the metadata DB is open
    /// the moment the shard spawns; the retriever just dispatches
    /// into it.
    pub graph_retriever: Arc<dyn GraphRetriever>,
    /// Per-shard entity vector index for the resolver's tier-3 embedding
    /// tie-break. `None` until the shard-spawn path wires it via
    /// [`OpsContext::with_entity_vector_index`]; when absent the resolver
    /// skips tier 3 and falls through to the create fallback.
    pub entity_vector_index: Option<Arc<dyn EntityVectorIndex>>,
    /// Per-shard cross-encoder (W2.2 rerank pass). Shared across
    /// shards because the model is read-only and CPU-heavy.
    ///
    /// The enum carries semantic intent the old `Option` lost: a
    /// `Disabled` slot means the operator turned reranking off in
    /// config and an opt-in request must hard-fail (so the client
    /// knows to drop the flag), whereas a previous `None` was
    /// ambiguous between "operator disabled it" and "model failed to
    /// load — silently fall back to RRF". Spawn now refuses to start
    /// when `rerank.enabled = true` but loading fails, so by the
    /// time we get here `Enabled(encoder)` always means a working
    /// encoder.
    pub cross_encoder: CrossEncoderSlot,
    /// WAL append sink for the opaque-body subscribe-replay
    /// pipeline. typed-graph handlers (the `crate::handlers`
    /// modules) call the typed-graph WAL-append helper after their successful
    /// redb commit; that helper appends a `WalPayload::PhaseBody`
    /// record carrying the CBOR-encoded
    /// [`brain_protocol::GraphEventPayload`] body, then
    /// publishes the matching [`EventEnvelope`] on the bus with the
    /// WAL-assigned LSN. When `None`, the helper falls back to a
    /// pure bus publish (test wiring / no-schema deployments).
    ///
    /// typed-graph ops are post-commit WAL'd (not pre-commit like
    /// substrate ENCODE/FORGET): redb is the source of truth for
    /// typed-graph state; the WAL record exists purely so subscribe-
    /// replay can reconstruct the event stream. A crash between
    /// commit and WAL append loses the matching subscribe event for
    /// that op, not the underlying typed-graph data.
    pub wal_sink: Option<Arc<dyn WalSink>>,
    /// Per-shard read-path retriever metric family. Shared by `Arc`
    /// with `brain-server`'s `/metrics` exposition. The RECALL handler
    /// records per-lane invocations / candidates / latency here after
    /// `execute` returns — the hot fan-out loop is untouched. Always
    /// present (recall runs on every shard); tests get a fresh zeroed
    /// instance.
    pub retriever_metrics: Arc<RetrieverMetrics>,
    /// Per-shard end-to-end RECALL metric family. Same shared-by-`Arc`
    /// shape as [`Self::retriever_metrics`]; recorded once per served
    /// recall with the end-to-end latency, effective fusion `k`, rerank
    /// flag, and answer shape.
    pub query_metrics: Arc<QueryMetrics>,
}

impl OpsContext {
    #[must_use]
    pub fn with_recall_diversity_threshold(mut self, threshold: f32) -> Self {
        self.recall_diversity_threshold = threshold;
        self
    }

    pub fn recall_diversity_threshold(&self) -> f32 {
        self.recall_diversity_threshold
    }

    pub fn with_recall_subject_limits(mut self, limits: SubjectRecallLimits) -> Self {
        self.recall_subject_limits = limits;
        self
    }

    pub fn recall_subject_limits(&self) -> SubjectRecallLimits {
        self.recall_subject_limits
    }

    /// Bind the authenticated namespace ID and name together for this request.
    #[must_use]
    pub fn with_named_caller_namespace(mut self, id: brain_core::NamespaceId, name: &str) -> Self {
        self.executor = self.executor.with_caller_namespace(id);
        self.caller_namespace_name = Some((id, Arc::from(name)));
        self
    }

    /// Return the name bound to the requested namespace ID.
    #[must_use]
    pub fn caller_namespace_name(&self, id: brain_core::NamespaceId) -> Option<&str> {
        if id.is_system() {
            return Some(brain_extractors::SYSTEM_NAMESPACE);
        }
        self.caller_namespace_name
            .as_ref()
            .filter(|(bound, _)| *bound == id)
            .map(|(_, name)| name.as_ref())
    }

    /// Add the exact authority resolved and validated by the space owner for
    /// this request. Ordinary request contexts leave it absent.
    #[must_use]
    pub fn with_transaction_authority(
        mut self,
        authority: crate::handlers::txn::TxnAuthority,
    ) -> Self {
        self.transaction_authority = Some(authority);
        self
    }

    /// Attach the counted resident reader only when its generation matches
    /// the transaction's frozen authority.
    pub fn with_transaction_space_reader(
        mut self,
        reader: ResidentSpaceRead,
    ) -> Result<Self, crate::OpError> {
        let Some(authority) = self.transaction_authority.as_ref() else {
            return Err(crate::OpError::TxnNotFound);
        };
        if authority.identity() != reader.identity() {
            return Err(crate::OpError::TxnNotFound);
        }
        self.transaction_space_reader = Some(reader);
        Ok(self)
    }

    /// The verified transaction authority, if this request was scoped by the
    /// native space owner.
    #[must_use]
    pub fn transaction_authority(&self) -> Option<&crate::handlers::txn::TxnAuthority> {
        self.transaction_authority.as_ref()
    }

    /// Return the exact-generation reader for a currently active scoped
    /// transaction. Legacy in-process transaction contexts have no reader.
    pub fn transaction_space_reader(
        &self,
        txn_id: [u8; 16],
    ) -> Result<Option<&ResidentSpaceRead>, crate::OpError> {
        let Some(authority) = self.transaction_authority() else {
            return Ok(None);
        };
        self.with_transaction_buffer(txn_id, |_| Ok(()))?;
        let reader = self
            .transaction_space_reader
            .as_ref()
            .ok_or(crate::OpError::TxnNotFound)?;
        if reader.identity() != authority.identity() {
            return Err(crate::OpError::TxnNotFound);
        }
        Ok(Some(reader))
    }

    /// Validate and access the active transaction through its frozen exact
    /// authority when the native space owner has authenticated this request.
    /// The connection-scoped API remains for in-process and non-space callers.
    pub fn with_transaction_buffer<R>(
        &self,
        txn_id: [u8; 16],
        f: impl FnOnce(&mut crate::handlers::txn::TxnBuffer) -> Result<R, crate::OpError>,
    ) -> Result<R, crate::OpError> {
        match self.transaction_authority() {
            Some(authority) => self.txn_store.with_scoped_buffer(txn_id, authority, f),
            None => self
                .txn_store
                .with_buffer(txn_id, self.caller_connection_id, f),
        }
    }

    /// Validate the active transaction with the same authority rules used by
    /// buffer access. Scoped entries are intentionally invisible to legacy
    /// connection-only APIs.
    pub fn validate_transaction_active(&self, txn_id: [u8; 16]) -> Result<(), crate::OpError> {
        self.with_transaction_buffer(txn_id, |_| Ok(()))
    }

    /// Returns the shard's cleanup worker, shared by all clones of this context.
    pub fn hype_cleanup(&self) -> &HypeCleanup {
        &self.hype_cleanup
    }

    /// Whether this request's writes land in the namespace's reserved
    /// knowledge space ([`brain_metadata::knowledge_space`]).
    ///
    /// The space comes from the credential, never from the request, and no
    /// space string derives its id — so a caller is in it because a key named
    /// it, and never by accident.
    #[must_use]
    pub fn writes_to_knowledge_space(&self) -> bool {
        brain_metadata::RowScope::new(self.executor.caller_namespace, self.executor.caller_space)
            .is_knowledge_space()
    }

    /// The subject a memory this request writes is filed under (§3c).
    ///
    /// A first-party credential names itself: its identity is
    /// namespace-stable and application-supplied, which is what §3c asks of
    /// a subject, so erasing it reaches exactly the memories it wrote. A
    /// delegated request names the end user its selector names, and the
    /// memory is filed under that end user. A request that named none
    /// answers `Ok(None)` — the memory is still written, because a channel
    /// that recorded what an end user said has observed something (§12a),
    /// but it carries no subject and its typed-graph half is refused
    /// downstream rather than filed under the delegating credential.
    ///
    /// **A memory written into the reserved knowledge space names NO
    /// subject, whoever wrote it.** Its content is true for the whole tenant
    /// and has no contributing end user, so its text, write-artifact bundle
    /// and embedding seal under the space-level payload key and no subject
    /// erasure reaches them. Filing one under the writing credential's own
    /// subject would let that one end user's erasure destroy a fact every
    /// space in the namespace reads.
    ///
    /// The all-zero knowledge-base subject is refused rather than carried:
    /// it means no contributing end user, so a memory filed under it is
    /// content no erasure reaches.
    pub fn memory_subject(
        &self,
    ) -> Result<Option<brain_metadata::tables::memory::MemorySubject>, crate::error::OpError> {
        brain_metadata::tables::memory::MemorySubject::for_scope(
            self.executor.caller_namespace,
            self.executor.caller_space,
            self.caller_subject,
        )
        .map_err(|error| crate::error::OpError::InvalidRequest(error.to_string()))
    }

    /// Build an `OpsContext` with all three retrievers wired up. Every
    /// production shard provides real impls (tantivy + brain-index
    /// HNSW + brain-index graph); tests build mock impls via
    /// [`crate::test_support`].
    #[must_use]
    pub fn new(
        executor: ExecutorContext,
        lexical_retriever: Arc<dyn LexicalRetriever>,
        semantic_retriever: Arc<dyn SemanticRetriever>,
        graph_retriever: Arc<dyn GraphRetriever>,
    ) -> Self {
        Self::new_with_hype_cleanup(
            executor,
            lexical_retriever,
            semantic_retriever,
            graph_retriever,
            Arc::new(HypeCleanup::new()),
        )
    }

    #[must_use]
    pub fn new_with_hype_cleanup(
        executor: ExecutorContext,
        lexical_retriever: Arc<dyn LexicalRetriever>,
        semantic_retriever: Arc<dyn SemanticRetriever>,
        graph_retriever: Arc<dyn GraphRetriever>,
        hype_cleanup: Arc<HypeCleanup>,
    ) -> Self {
        let events = Arc::new(EventBus::default());
        let subscriptions = Arc::new(SubscriptionRegistry::new(events.clone()));
        Self {
            executor,
            hype_cleanup,
            recall_diversity_threshold: 0.0,
            recall_subject_limits: SubjectRecallLimits::default(),
            caller_namespace_name: None,
            caller_connection_id: [0u8; 16],
            caller_trust_tier: brain_core::TrustTier::Observed,
            caller_writer_channel: brain_core::WriterChannel::first_party(0),
            caller_subject: None,
            transaction_authority: None,
            transaction_space_reader: None,
            planner_ctx: PlannerContext::default(),
            shard_count: 1,
            txn_store: Arc::new(TxnStore::new()),
            events,
            subscriptions,
            subscribe_poll_window: DEFAULT_SUBSCRIBE_POLL_WINDOW,
            encode_trace_drain_window: DEFAULT_ENCODE_TRACE_DRAIN_WINDOW,
            access_buffer: Arc::new(AccessBuffer::default()),
            extractor_registry: Arc::new(RwLock::new(ExtractorRegistry::new())),
            extractors_dirty: Arc::new(AtomicBool::new(false)),
            classifier_config: Arc::new(ClassifierConfig::unloaded()),
            llm_cache: None,
            llm_credential_resolver: None,
            embed_provider_registry: None,
            embed_key_probe: None,
            tenant_embedder_resolver: None,
            cue_cache: Arc::new(brain_embed::CueCache::disabled()),
            no_embed_credential_policy: NoEmbedCredentialPolicy::FallbackToOperator,
            query_embed_hedge: crate::QueryEmbedHedge::default(),
            llm_credentials: None,
            lexical: LexicalUpdates::default(),
            lexical_retriever,
            semantic_retriever,
            graph_retriever,
            entity_vector_index: None,
            cross_encoder: CrossEncoderSlot::Disabled,
            wal_sink: None,
            retriever_metrics: Arc::new(RetrieverMetrics::new()),
            query_metrics: Arc::new(QueryMetrics::new()),
        }
    }

    /// Record the deployment's shard count. Set once by the shard-spawn
    /// path. `0` is coerced to `1`: a listing is never "complete across
    /// zero shards", and the value is only ever compared against 1.
    #[must_use]
    pub fn with_shard_count(mut self, count: usize) -> Self {
        self.shard_count = count.max(1);
        self
    }

    /// Whether a single-shard answer covers the whole deployment.
    #[must_use]
    pub fn single_shard_deployment(&self) -> bool {
        single_shard_deployment(self.shard_count)
    }

    /// Wire the per-shard entity vector index for the resolver's tier-3
    /// embedding tie-break. The shard-spawn path calls this with an adapter
    /// over its `EntityHnswIndex`; left unset (tests), tier 3 is skipped.
    #[must_use]
    pub fn with_entity_vector_index(mut self, index: Arc<dyn EntityVectorIndex>) -> Self {
        self.entity_vector_index = Some(index);
        self
    }

    /// Override the bounded poll window for the one-shot subscribe
    /// dispatcher path. Mostly useful for tests; production servers
    /// drive streaming via [`SubscriptionRegistry::register`] directly.
    #[must_use]
    pub fn with_subscribe_poll_window(mut self, window: Duration) -> Self {
        self.subscribe_poll_window = window;
        self
    }

    /// Override how long a traced ENCODE waits for async background stages
    /// to drain. Tests set a short window so the timeout path is fast; the
    /// server leaves the default.
    #[must_use]
    pub fn with_encode_trace_drain_window(mut self, window: Duration) -> Self {
        self.encode_trace_drain_window = window;
        self
    }

    #[must_use]
    pub fn with_planner_context(mut self, planner_ctx: PlannerContext) -> Self {
        self.planner_ctx = planner_ctx;
        self
    }

    #[must_use]
    pub fn with_txn_store(mut self, store: Arc<TxnStore>) -> Self {
        self.txn_store = store;
        self
    }

    /// Stamp the per-request wire-level session id. Called by
    /// `brain-ops::dispatch` from the authenticated caller so the
    /// transaction handlers can enforce connection ownership on every
    /// in-txn op. Tests set it directly to simulate distinct
    /// connections.
    #[must_use]
    pub fn with_caller_connection_id(mut self, connection_id: [u8; 16]) -> Self {
        self.caller_connection_id = connection_id;
        self
    }

    /// Replace the event bus + subscription registry pair. The
    /// registry is rebuilt against the new bus so it never points at
    /// the old bus.
    #[must_use]
    pub fn with_event_bus(mut self, events: Arc<EventBus>) -> Self {
        self.subscriptions = Arc::new(SubscriptionRegistry::new(events.clone()));
        self.events = events;
        self
    }

    /// Replace the access buffer. Tests use this to inject a
    /// small-capacity buffer for overflow exercises.
    #[must_use]
    pub fn with_access_buffer(mut self, buffer: Arc<AccessBuffer>) -> Self {
        self.access_buffer = buffer;
        self
    }

    /// Replace the extractor registry. Servers call this once at
    /// startup with the registry materialised from the persisted
    /// `EXTRACTORS_TABLE` rows; tests use it to inject mock
    /// extractors.
    #[must_use]
    pub fn with_extractor_registry(mut self, reg: ExtractorRegistry) -> Self {
        self.extractor_registry = Arc::new(RwLock::new(reg));
        self
    }

    /// Replace the classifier config. Operators wire
    /// `[extractors.classifier] model_path` here at server startup.
    #[must_use]
    pub fn with_classifier_config(mut self, cfg: ClassifierConfig) -> Self {
        self.classifier_config = Arc::new(cfg);
        self
    }

    /// Install (or clear) the per-shard LLM cache handle. The server
    /// calls this once at shard startup with an open
    /// `LlmCacheDb`; no-schema deployments and tests pass
    /// `None`.
    #[must_use]
    pub fn with_llm_cache(mut self, cache: Option<Arc<Mutex<LlmCacheDb>>>) -> Self {
        self.llm_cache = cache;
        self
    }

    /// Install (or clear) the per-namespace LLM credential resolver. The
    /// server calls this once at shard startup; tests and credential-free
    /// deployments pass `None`, which admits every write.
    #[must_use]
    pub fn with_llm_credential_resolver(
        mut self,
        resolver: Option<Arc<dyn LlmCredentialResolver>>,
    ) -> Self {
        self.llm_credential_resolver = resolver;
        self
    }

    /// Install (or clear) the operator's embedding-provider registry.
    #[must_use]
    pub fn with_embed_provider_registry(
        mut self,
        registry: Option<Arc<dyn EmbedProviderRegistry>>,
    ) -> Self {
        self.embed_provider_registry = registry;
        self
    }

    /// Install (or clear) the probe that exercises a candidate embedding key
    /// at registration.
    #[must_use]
    pub fn with_embed_key_probe(mut self, probe: Option<Arc<dyn EmbedKeyProbe>>) -> Self {
        self.embed_key_probe = probe;
        self
    }

    /// Install (or clear) the per-tenant embedder resolver.
    #[must_use]
    pub fn with_tenant_embedder_resolver(
        mut self,
        resolver: Option<Arc<dyn TenantEmbedderResolver>>,
    ) -> Self {
        self.tenant_embedder_resolver = resolver;
        self
    }

    /// Install the process's cue cache.
    #[must_use]
    pub fn with_cue_cache(mut self, cache: Arc<brain_embed::CueCache>) -> Self {
        self.cue_cache = cache;
        self
    }

    /// Set what happens to a write whose tenant has registered no embedding
    /// credential.
    #[must_use]
    pub fn with_no_embed_credential_policy(mut self, policy: NoEmbedCredentialPolicy) -> Self {
        self.no_embed_credential_policy = policy;
        self
    }

    /// Set when a recall's query-cue embed sends its one hedge.
    #[must_use]
    pub fn with_query_embed_hedge(mut self, hedge: crate::QueryEmbedHedge) -> Self {
        self.query_embed_hedge = hedge;
        self
    }

    /// When a recall's query-cue embed sends its one hedge.
    #[must_use]
    pub fn query_embed_hedge(&self) -> crate::QueryEmbedHedge {
        self.query_embed_hedge
    }

    /// Install (or clear) the credential store the LLM_CREDENTIAL ops write
    /// through. `None` refuses those ops: a deployment with no store cannot
    /// persist a key a tenant registers.
    #[must_use]
    pub fn with_llm_credentials(
        mut self,
        credentials: Option<Arc<brain_metadata::llm_credential::LlmCredentialAccess>>,
    ) -> Self {
        self.llm_credentials = credentials;
        self
    }

    /// Install the shard's lexical indexers.
    #[must_use]
    pub fn with_lexical_updates(mut self, lexical: LexicalUpdates) -> Self {
        self.lexical = lexical;
        self
    }

    /// Replace the lexical retriever. Constructed mandatorily by
    /// the server's shard spawn from the per-shard lexical registry;
    /// tests inject mocks via [`crate::test_support`].
    #[must_use]
    pub fn with_lexical_retriever(mut self, retriever: Arc<dyn LexicalRetriever>) -> Self {
        self.lexical_retriever = retriever;
        self
    }

    /// Replace the semantic retriever.
    #[must_use]
    pub fn with_semantic_retriever(mut self, retriever: Arc<dyn SemanticRetriever>) -> Self {
        self.semantic_retriever = retriever;
        self
    }

    /// Replace the graph retriever.
    #[must_use]
    pub fn with_graph_retriever(mut self, retriever: Arc<dyn GraphRetriever>) -> Self {
        self.graph_retriever = retriever;
        self
    }

    /// Install the cross-encoder slot used by the rerank pass on
    /// the retrieval RECALL path. Pass `CrossEncoderSlot::Enabled(arc)`
    /// when the model is loaded; pass `CrossEncoderSlot::Disabled`
    /// when the operator opted out via `rerank.enabled = false` so
    /// request-time clients learn the slot's intent.
    #[must_use]
    pub fn with_cross_encoder(mut self, slot: CrossEncoderSlot) -> Self {
        self.cross_encoder = slot;
        self
    }

    /// Install (or clear) the WAL sink for opaque-body event
    /// publishing. The shard's spawn path wires the same sink that
    /// the writer uses, so substrate and typed-graph events share one
    /// LSN domain.
    #[must_use]
    pub fn with_wal_sink(mut self, sink: Option<Arc<dyn WalSink>>) -> Self {
        self.wal_sink = sink;
        self
    }

    /// Install the shared read-path metric families. The server calls
    /// this once at shard startup with the same `Arc`s it stashes on
    /// the `ShardHandle`, so the RECALL handler and `/metrics`
    /// exposition observe one counter set. Tests that don't care keep
    /// the fresh zeroed instances from [`Self::new`].
    #[must_use]
    pub fn with_recall_metrics(
        mut self,
        retriever_metrics: Arc<RetrieverMetrics>,
        query_metrics: Arc<QueryMetrics>,
    ) -> Self {
        self.retriever_metrics = retriever_metrics;
        self.query_metrics = query_metrics;
        self
    }

    /// Publish a opaque-body notification event: WAL-append the
    /// CBOR-encoded payload (if a sink is wired), then publish to the
    /// bus with the assigned LSN. The `kind` discriminates the WAL
    /// record type so subscribe-replay can decode it back into the
    /// matching payload variant.
    ///
    /// Generic over the payload type so every category of durable,
    /// subscribe-replayable notification (typed-graph events today,
    /// `StageCompleted` events as of this method) shares one
    /// append-then-publish path instead of each growing its own copy.
    /// There's nothing graph-specific left in the body of this
    /// function — `P` only needs to be CBOR-serialisable.
    ///
    /// `make_envelope` builds the bus envelope from the assigned LSN.
    /// Most callers will just stamp `lsn` and clone their payload in.
    pub async fn publish_notification<F, P>(
        &self,
        kind: brain_storage::wal::kinds::WalRecordKind,
        payload: P,
        space_id: brain_core::SpaceId,
        make_envelope: F,
    ) where
        P: serde::Serialize,
        F: FnOnce(u64, P) -> EventEnvelope,
    {
        debug_assert!(
            kind.has_opaque_body(),
            "publish_notification expects a opaque-body WalRecordKind, got {kind:?}"
        );
        let lsn = if let Some(sink) = &self.wal_sink {
            // CBOR-encode the notification event, then frame it in the same
            // opaque-body envelope every other opaque-body record uses:
            // `space_id (16 B) || body`. `WalPayload::decode` strips that
            // 16-byte prefix before handing the body to subscribe-replay's
            // `from_wal_record`, so the prefix is mandatory — without it the
            // CBOR body would be decoded starting 16 bytes in and fail.
            let body = {
                let mut buf = Vec::with_capacity(16);
                buf.extend_from_slice(&<[u8; 16]>::from(space_id));
                match ciborium::into_writer(&payload, &mut buf) {
                    Ok(()) => buf,
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            "CBOR encode of notification event failed; publishing without a durable position; event cannot be replayed"
                        );
                        self.events.publish_prestamped(make_envelope(0, payload));
                        return;
                    }
                }
            };
            let body_len = body.len();
            let record = brain_storage::wal::record::WalRecord {
                lsn: brain_storage::wal::record::Lsn(0),
                kind,
                // Mark as a subscribe-replay change-feed event so recovery
                // skips it — the durable write record (if this notification
                // has one, as typed-graph events do) carries the state.
                // Without this flag, recovery would try to rkyv-decode this
                // CBOR body as a row and fail (kinds collide across the two
                // record classes).
                flags: brain_storage::wal::record::FLAG_SUBSCRIBE_EVENT,
                timestamp_ns: now_unix_nanos(),
                space_id_lo64: 0,
                payload: body,
            };
            match sink.append(record).await {
                Ok(lsn) => {
                    tracing::trace!(
                        ?kind,
                        body_len,
                        lsn = lsn.raw(),
                        "notification event WAL-recorded"
                    );
                    lsn.raw()
                }
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "notification event WAL append failed; publishing without a durable position; event cannot be replayed"
                    );
                    0
                }
            }
        } else {
            // Without a WAL sink the event has no durable position and cannot
            // be replayed, so publish it with LSN 0.
            0
        };
        let env = make_envelope(lsn, payload);
        self.events.publish_prestamped(env);
    }

    /// Publish a `StageCompleted` event durably: WAL-append a
    /// [`brain_protocol::StageCompletedEventBody`] notification record
    /// (via [`Self::publish_notification`]) and publish to the bus, so
    /// a subscriber that registers *after* the stage already finished
    /// can still recover the event through WAL-tail replay — closing
    /// the same ack-then-subscribe race that typed-graph events solved
    /// via [`Self::publish_notification`] already.
    ///
    /// Callers (background workers) build the full [`EventEnvelope`]
    /// themselves — same shape as their current bus-only
    /// `ctx.ops.events.publish(envelope)` call — and hand it here
    /// instead. `env.stage_kind` / `env.stage_outcome` /
    /// `env.stage_payload` MUST all be `Some(_)`; every real stage
    /// publisher populates all three together (see
    /// [`EventEnvelope::stage_kind`]'s doc). The `lsn` field is
    /// overwritten with the assigned LSN before publishing —
    /// callers don't need to pre-stamp it.
    pub async fn publish_stage_event(&self, mut env: EventEnvelope) {
        let (Some(stage_kind), Some(stage_outcome), Some(stage_payload)) =
            (env.stage_kind, env.stage_outcome, env.stage_payload.clone())
        else {
            tracing::warn!(
                "publish_stage_event: envelope missing stage_kind/stage_outcome/stage_payload; \
                 publishing without a durable position; event cannot be replayed"
            );
            env.lsn = 0;
            self.events.publish_prestamped(env);
            return;
        };
        let body = brain_protocol::StageCompletedEventBody {
            memory_id: env.memory_id.into(),
            stage_kind,
            stage_outcome,
            stage_payload,
        };
        let space_id = env.space_id;
        self.publish_notification(
            brain_storage::wal::kinds::WalRecordKind::StageCompleted,
            body,
            space_id,
            move |lsn, _body| {
                env.lsn = lsn;
                env
            },
        )
        .await;
    }
}

/// Whether a listing produced by one shard covers the whole deployment.
///
/// The rule behind `SPACE_LIST.cross_shard_complete`. A free function so
/// it is stated once and testable without standing up an `OpsContext`.
/// `0` reads as `1`: a misconfigured shard count must not make every
/// listing claim completeness across nothing.
#[must_use]
pub fn single_shard_deployment(shard_count: usize) -> bool {
    shard_count.max(1) <= 1
}

#[cfg(test)]
mod shard_count_tests {
    use super::single_shard_deployment;

    /// This must be a real function of the deployment, not a constant — a
    /// flag that never changes teaches every caller to ignore it, which is
    /// how the hardcoded `false` managed to be both wrong on single-shard
    /// deployments and useless on multi-shard ones.
    #[test]
    fn one_shard_is_complete_and_more_than_one_is_not() {
        assert!(single_shard_deployment(1));
        assert!(!single_shard_deployment(2));
        assert!(!single_shard_deployment(64));
    }

    #[test]
    fn zero_shards_reads_as_one() {
        assert!(single_shard_deployment(0));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use brain_core::{NamespaceId, TrustTier};
    use brain_embed::Dispatcher;
    use brain_planner::executor::ResidentSpaceRead;
    use brain_storage::SpaceIdentity;

    use super::OpsContext;
    use crate::handlers::recall::tests::recall_test_resident;
    use crate::handlers::txn::{TxnAuthority, TxnStore};
    use crate::OpError;

    const TXN: [u8; 16] = [0x7A; 16];
    const CONNECTION: [u8; 16] = [3; 16];

    struct NoEmbedding;

    impl Dispatcher for NoEmbedding {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            panic!("a transaction reader never embeds")
        }

        fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            panic!("a transaction reader never embeds")
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    fn authority(identity: SpaceIdentity) -> TxnAuthority {
        TxnAuthority::new(
            identity,
            NamespaceId(7),
            identity.space(),
            "fixture".into(),
            None,
            TrustTier::Observed,
            CONNECTION,
        )
        .unwrap()
    }

    fn context(root: &std::path::Path) -> OpsContext {
        crate::test_support::keyed_ops_context_for_tests(Arc::new(NoEmbedding), root).ctx
    }

    #[test]
    fn effective_embed_namespace_uses_authenticated_request_scope() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = context(dir.path());
        let caller = crate::dispatch::RequestCaller::from_scope(
            brain_core::SpaceId(uuid::Uuid::from_u128(7)),
            [0; 16],
            [1; 16],
            "effective-tenant".to_owned(),
            0,
        );
        let scoped = crate::dispatch::build_per_request_ctx(&caller, &ctx)
            .unwrap()
            .unwrap();
        let id = scoped.executor.caller_namespace;
        assert!(!id.is_system());
        assert_eq!(scoped.caller_namespace_name(id), Some("effective-tenant"));
        assert_eq!(ctx.caller_namespace_name(id), None);
        assert_eq!(
            scoped.caller_namespace_name(brain_core::NamespaceId::SYSTEM),
            Some(brain_extractors::SYSTEM_NAMESPACE)
        );
    }

    #[test]
    fn effective_embed_namespace_missing_internal_mapping_refuses() {
        crate::test_support::run_in_glommio(|| async {
            let dir = tempfile::tempdir().unwrap();
            let mut ctx = context(dir.path());
            ctx.executor = ctx
                .executor
                .with_caller_namespace(brain_core::NamespaceId::from(4_000_000));
            assert!(matches!(
                crate::handlers::embed_credential::caller_embedder_for(
                    &ctx, crate::handlers::embed_credential::EmbedUse::Write
                ).await,
                Err(OpError::NamespaceStorageUnavailable { detail })
                    if detail == "embedding namespace name unavailable"
            ));
        });
    }

    fn installed(
        ctx: OpsContext,
        authority: TxnAuthority,
        reader: ResidentSpaceRead,
    ) -> Result<OpsContext, OpError> {
        let store = Arc::new(TxnStore::new());
        store.begin_scoped(TXN, 30, authority.clone())?;
        ctx.with_txn_store(store)
            .with_caller_connection_id(CONNECTION)
            .with_transaction_authority(authority)
            .with_transaction_space_reader(reader)
    }

    #[test]
    fn a_reader_needs_the_transactions_authority() {
        let (_root, _resident, reader) = recall_test_resident();
        let dir = tempfile::tempdir().unwrap();
        assert!(matches!(
            context(dir.path()).with_transaction_space_reader(reader),
            Err(OpError::TxnNotFound)
        ));
    }

    #[test]
    fn a_reader_of_another_generation_is_refused() {
        let (_root, _resident, reader) = recall_test_resident();
        let identity = reader.identity();
        let other = SpaceIdentity::new(
            identity.namespace(),
            identity.space(),
            uuid::Uuid::from_u128(0xD1FF),
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        assert!(matches!(
            installed(context(dir.path()), authority(other), reader),
            Err(OpError::TxnNotFound)
        ));
    }

    #[test]
    fn the_request_holds_one_read_permit_until_it_ends() {
        let (_root, resident, reader) = recall_test_resident();
        let identity = reader.identity();
        let dir = tempfile::tempdir().unwrap();
        let ctx = installed(context(dir.path()), authority(identity), reader).unwrap();
        let served = ctx
            .transaction_space_reader(TXN)
            .unwrap()
            .expect("an authorized transaction reads its pinned generation");
        assert_eq!(served.identity(), identity);
        let draining = resident.begin_close();
        assert_eq!(draining.active(), 1, "the request holds one read permit");
        drop(ctx);
        assert_eq!(
            draining.active(),
            0,
            "the permit frees when the request ends"
        );
        draining
            .try_close()
            .unwrap_or_else(|_| panic!("a generation with no reader closes"));
    }
}
