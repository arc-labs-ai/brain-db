//! Statement text indexer worker.
//!
//! Hooks the statement create / supersede / tombstone / retract
//! post-commit pipelines into each space's own statement-text index. An op
//! is routed to the `(namespace, space)` it names, so a statement's lexical
//! document is only ever written to its own space's index.

use redb::ReadableTable;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{EntityId, MemoryId, NamespaceId, SpaceId, Statement, StatementId, StatementKind};
use brain_index::tantivy_shard::statements_schema;
use brain_index::{
    schema_payload_json, IndexHandle, LexicalGenerationIdentity, SpaceAddress, StatementTail,
};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_BY_SCOPE_TABLE, MEMORIES_TABLE};
use brain_metadata::tables::scope::RowScope;
use brain_metadata::tables::statement::{OpenStatementRows, StatementMetadata};
use brain_metadata::{
    memory_evidenced_statements, pending_lexical_changes, DerivedDocumentKind,
    DerivedSearchDocument, EntityKeys, EntityOpError, GenerationReadKeys, LexicalSubject,
    SettlementError, SpaceStatementDocument, MAX_DERIVATIONS_PER_RECORD, MAX_DERIVED_STATEMENTS,
};
use brain_storage::{wal::Lsn, SpaceIdentity};
use flume::{bounded, Receiver, Sender};
use tantivy::indexer::UserOperation;
use tantivy::schema::{Field, Schema};
use tantivy::{IndexWriter, TantivyDocument, TantivyError, Term};
use thiserror::Error;
#[cfg(target_os = "linux")]
use tracing::Instrument as _;
use tracing::{error, warn};

use super::{CommitPolicy, DEFAULT_QUEUE_CAPACITY};
use crate::handlers::limits::ENTITY_NAME_MAX_BYTES;

/// Per-shard event consumed by the statement text indexer.
#[derive(Debug, Clone)]
pub enum StatementTextOp {
    Delete {
        /// The namespace whose index this statement's document belongs to,
        /// taken from the authenticated caller and never from the statement body.
        namespace: brain_core::NamespaceId,
        /// The space that owns the statement, and so the index its document is in.
        space: SpaceId,
        id: StatementId,
    },
    UpsertFact(CanonicalFactDocument),
    UpsertDerived(ScopedDerivedDocument),
    DeleteDerivedSource {
        space: SpaceAddress,
        source: MemoryId,
    },
    Tracked(TrackedStatementPublication),
    Scoped(ScopedStatementTextOp),
    /// Release a space's writer and unpublished batch before records retirement.
    CloseSpace {
        /// The namespace that owns the space, carried rather than derived
        /// because a `SpaceId` names no namespace.
        namespace: brain_core::NamespaceId,
        space: SpaceId,
        ack: flume::Sender<()>,
    },
}

#[derive(Debug, Clone)]
pub struct ScopedStatementTextOp {
    identity: LexicalGenerationIdentity,
    op: Box<StatementTextOp>,
}

impl StatementTextOp {
    pub fn for_generation(self, identity: LexicalGenerationIdentity) -> Self {
        Self::Scoped(ScopedStatementTextOp {
            identity,
            op: Box::new(self),
        })
    }

    /// Whether a caller waits for this op to be searchable. Such an op is
    /// committed with its space's pending batch as soon as it arrives, never
    /// held for the periodic commit.
    #[cfg(target_os = "linux")]
    fn awaits_visibility(&self) -> bool {
        match self {
            Self::Tracked(_) => true,
            Self::Scoped(scoped) => scoped.op.awaits_visibility(),
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CanonicalFactDocument {
    scope: RowScope,
    document: SpaceStatementDocument,
    sources: Vec<MemoryId>,
}

impl CanonicalFactDocument {
    pub fn address(&self) -> SpaceAddress {
        SpaceAddress::new(self.scope.namespace(), self.scope.space())
    }

    /// The memories the fact cites as evidence. Each one's memory document
    /// carries the fact's relation words and its entities' classes.
    pub fn sources(&self) -> &[MemoryId] {
        &self.sources
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DerivedDocumentKey {
    source: MemoryId,
    kind: DerivedDocumentKind,
    id: StatementId,
}

impl DerivedDocumentKey {
    pub fn new(source: MemoryId, kind: DerivedDocumentKind, id: StatementId) -> Self {
        Self { source, kind, id }
    }

    pub fn source(self) -> MemoryId {
        self.source
    }

    pub fn kind_code(kind: DerivedDocumentKind) -> u64 {
        match kind {
            DerivedDocumentKind::Occurrence => 1,
            DerivedDocumentKind::Relationship => 2,
            DerivedDocumentKind::GeneratedQuestion => 3,
        }
    }

    pub fn to_bytes(self) -> [u8; 33] {
        let mut bytes = [0; 33];
        bytes[0] = Self::kind_code(self.kind) as u8;
        bytes[1..17].copy_from_slice(&self.source.to_be_bytes());
        bytes[17..].copy_from_slice(&self.id.to_bytes());
        bytes
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopedDerivedDocument {
    scope: RowScope,
    identity: SpaceIdentity,
    document: DerivedSearchDocument,
    session: u64,
    recorded_at_unix_nanos: u64,
}

impl ScopedDerivedDocument {
    pub fn address(&self) -> SpaceAddress {
        SpaceAddress::new(self.scope.namespace(), self.scope.space())
    }

    pub fn key(&self) -> DerivedDocumentKey {
        DerivedDocumentKey::new(
            self.document.source(),
            self.document.kind(),
            self.document.id(),
        )
    }
}

/// One committed publication's projections. Each kind has its own batch bound.
/// Removals are applied before the documents, so a document the batch writes
/// survives a removal the same batch makes.
#[derive(Default)]
pub struct StatementTextBatch {
    removed_sources: Vec<MemoryId>,
    removed_facts: Vec<StatementId>,
    facts: Vec<CanonicalFactDocument>,
    derived: Vec<ScopedDerivedDocument>,
}

impl StatementTextBatch {
    pub fn new(facts: Vec<CanonicalFactDocument>, derived: Vec<ScopedDerivedDocument>) -> Self {
        Self {
            facts,
            derived,
            ..Self::default()
        }
    }

    /// Also remove every derived document of `sources` and the documents of
    /// `facts`, before this batch's documents are written.
    #[must_use]
    pub fn removing(mut self, sources: Vec<MemoryId>, facts: Vec<StatementId>) -> Self {
        self.removed_sources = sources;
        self.removed_facts = facts;
        self
    }

    /// Whether the batch removes and writes nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.removed_sources.is_empty()
            && self.removed_facts.is_empty()
            && self.facts.is_empty()
            && self.derived.is_empty()
    }

    /// Adds `other`'s removals and documents to this batch, each removal and
    /// each document once. Both batches project the records as one snapshot
    /// holds them, so a document either holds is the same document. Refused
    /// when the combined batch would exceed the bounds of one publication:
    /// this batch is left unchanged and `other` is answered back.
    pub fn merge(&mut self, other: Self) -> Result<(), Self> {
        let mut sources: HashSet<MemoryId> = self.removed_sources.iter().copied().collect();
        let mut removed: HashSet<StatementId> = self.removed_facts.iter().copied().collect();
        let mut facts: HashSet<StatementId> = self
            .facts
            .iter()
            .map(|document| document.document.id)
            .collect();
        let mut derived: HashSet<[u8; 33]> = self
            .derived
            .iter()
            .map(|document| document.key().to_bytes())
            .collect();
        let mut combined = BatchCounts::of(self);
        combined.removed_sources += other
            .removed_sources
            .iter()
            .filter(|source| !sources.contains(*source))
            .count();
        combined.removed_facts += other
            .removed_facts
            .iter()
            .filter(|id| !removed.contains(*id))
            .count();
        combined.facts += other
            .facts
            .iter()
            .filter(|document| !facts.contains(&document.document.id))
            .count();
        for document in other
            .derived
            .iter()
            .filter(|document| !derived.contains(&document.key().to_bytes()))
        {
            combined.derived[BatchCounts::kind(document.key().kind)] += 1;
        }
        if !combined.fits() {
            return Err(other);
        }
        self.removed_sources.extend(
            other
                .removed_sources
                .into_iter()
                .filter(|source| sources.insert(*source)),
        );
        self.removed_facts.extend(
            other
                .removed_facts
                .into_iter()
                .filter(|id| removed.insert(*id)),
        );
        self.facts.extend(
            other
                .facts
                .into_iter()
                .filter(|document| facts.insert(document.document.id)),
        );
        self.derived.extend(
            other
                .derived
                .into_iter()
                .filter(|document| derived.insert(document.key().to_bytes())),
        );
        Ok(())
    }

    fn into_ops(
        self,
        space: SpaceAddress,
    ) -> Result<Vec<StatementTextOp>, StatementPublicationError> {
        if !BatchCounts::of(&self).fits()
            || self
                .removed_sources
                .iter()
                .any(|source| source.namespace() != space.namespace())
            || self
                .facts
                .iter()
                .any(|document| document.address() != space)
            || self
                .derived
                .iter()
                .any(|document| document.address() != space)
        {
            return Err(StatementPublicationError::InvalidBatch);
        }
        Ok(self
            .removed_sources
            .into_iter()
            .map(|source| StatementTextOp::DeleteDerivedSource { space, source })
            .chain(
                self.removed_facts
                    .into_iter()
                    .map(|id| StatementTextOp::Delete {
                        namespace: space.namespace(),
                        space: space.space(),
                        id,
                    }),
            )
            .chain(self.facts.into_iter().map(StatementTextOp::UpsertFact))
            .chain(self.derived.into_iter().map(StatementTextOp::UpsertDerived))
            .collect())
    }
}

/// The removals and documents of each kind one statement publication holds.
/// One publication removes and writes at most one derivation record's worth
/// of documents of each kind, and at most as many sources as facts.
#[derive(Clone, Copy, Default)]
struct BatchCounts {
    removed_sources: usize,
    removed_facts: usize,
    facts: usize,
    /// Occurrence, relationship and generated-question documents.
    derived: [usize; 3],
}

impl BatchCounts {
    fn of(batch: &StatementTextBatch) -> Self {
        let mut counts = Self {
            removed_sources: batch.removed_sources.len(),
            removed_facts: batch.removed_facts.len(),
            facts: batch.facts.len(),
            derived: [0; 3],
        };
        for document in &batch.derived {
            counts.derived[Self::kind(document.key().kind)] += 1;
        }
        counts
    }

    fn kind(kind: DerivedDocumentKind) -> usize {
        match kind {
            DerivedDocumentKind::Occurrence => 0,
            DerivedDocumentKind::Relationship => 1,
            DerivedDocumentKind::GeneratedQuestion => 2,
        }
    }

    fn fits(self) -> bool {
        let members = brain_metadata::MAX_DERIVATIONS_PER_RECORD;
        let fact_limit = members * brain_metadata::MAX_DERIVED_STATEMENTS;
        let derived_limits = [
            2 * brain_metadata::MAX_OCCURRENCE_RECORDS,
            brain_metadata::MAX_DERIVED_RELATIONS,
            2 * brain_metadata::MAX_DERIVED_QUESTIONS,
        ];
        self.facts <= fact_limit
            && self.removed_facts <= fact_limit
            && self.removed_sources <= fact_limit
            && self
                .derived
                .iter()
                .zip(derived_limits)
                .all(|(&count, limit)| count <= members * limit)
    }
}

/// One exact-space statement publication with a single visibility result.
#[derive(Debug, Clone)]
pub struct TrackedStatementPublication {
    space: brain_index::SpaceAddress,
    identity: LexicalGenerationIdentity,
    ops: Vec<StatementTextOp>,
    ack: Sender<Result<(), StatementPublicationError>>,
}

#[derive(Debug, Error)]
pub enum StatementPublicationError {
    #[error("statement text indexing is unavailable")]
    Unavailable,
    #[error("statement publication exceeds the derivation batch bound or spans spaces")]
    InvalidBatch,
    #[error("statement publication did not receive an acknowledgement")]
    Interrupted,
    #[error("statement index writer could not be opened: {0}")]
    Open(String),
    #[error("statement text write failed: {0}")]
    Write(#[source] TantivyError),
    #[error("statement text commit failed")]
    Commit,
    #[error("statement text reader could not see the commit: {0}")]
    Reader(String),
    #[error(transparent)]
    Projection(#[from] StatementProjectionError),
}

impl StatementPublicationError {
    /// Whether the indexer did not take the publication: it has stopped, the
    /// space's writer is away from it (quiesced, or the generation replaced),
    /// or the acknowledgement was lost. Such a publication was not refused;
    /// it is published again once the indexer announces it is ready, and
    /// counts as no failed attempt.
    pub fn is_deferral(&self) -> bool {
        matches!(self, Self::Unavailable | Self::Interrupted)
    }
}

impl TrackedStatementPublication {
    /// Answer the publication with `error` without writing any of it, as
    /// an indexer that refused the batch answers.
    pub fn refuse(self, error: StatementPublicationError) {
        if self.ack.try_send(Err(error)).is_err() {
            tracing::debug!("statement publication acknowledgement receiver dropped");
        }
    }

    #[cfg(target_os = "linux")]
    fn acknowledge(&self, result: Result<(), StatementPublicationError>) {
        if self.ack.try_send(result).is_err() {
            tracing::debug!("statement publication acknowledgement receiver dropped");
        }
    }
}

/// The space whose index this op is written to. Carried on every variant:
/// neither a statement id nor a space id names a namespace.
#[cfg(target_os = "linux")]
fn op_space(op: &StatementTextOp) -> brain_index::SpaceAddress {
    match op {
        StatementTextOp::Tracked(batch) => batch.space,
        StatementTextOp::Scoped(scoped) => op_space(&scoped.op),
        StatementTextOp::UpsertFact(document) => document.address(),
        StatementTextOp::UpsertDerived(document) => document.address(),
        StatementTextOp::DeleteDerivedSource { space, .. } => *space,
        StatementTextOp::Delete {
            namespace, space, ..
        }
        | StatementTextOp::CloseSpace {
            namespace, space, ..
        } => brain_index::SpaceAddress::new(*namespace, *space),
    }
}

/// Foreground-side handle for `OpsContext` to enqueue indexer
/// work post-commit.
#[derive(Clone)]
pub struct StatementTextDispatcher {
    tx: Sender<StatementTextOp>,
    ready: StatementIndexerReady,
}

/// Announces that the statement indexer committed a batch or resumed a
/// space: a publication it failed before may succeed now. Each
/// announcement advances an epoch its watchers observe.
#[derive(Clone)]
pub struct StatementIndexerReady(Arc<tokio::sync::watch::Sender<u64>>);

impl StatementIndexerReady {
    fn new() -> Self {
        Self(Arc::new(tokio::sync::watch::Sender::new(0)))
    }

    pub fn announce(&self) {
        self.0.send_modify(|epoch| *epoch = epoch.wrapping_add(1));
    }

    /// A watcher that sees every announcement after this call.
    pub fn watch(&self) -> tokio::sync::watch::Receiver<u64> {
        self.0.subscribe()
    }
}

impl StatementTextDispatcher {
    /// Construct a dispatcher + receiver pair. The caller owns
    /// the receiver and feeds it to [`spawn_statement_text_indexer_local`].
    #[must_use]
    pub fn channel(capacity: usize) -> (Self, Receiver<StatementTextOp>) {
        let (tx, rx) = bounded(capacity);
        (
            Self {
                tx,
                ready: StatementIndexerReady::new(),
            },
            rx,
        )
    }

    #[must_use]
    pub fn default_channel() -> (Self, Receiver<StatementTextOp>) {
        Self::channel(DEFAULT_QUEUE_CAPACITY)
    }

    /// The signal the indexer draining this dispatcher's queue announces
    /// its recovery on.
    pub fn ready(&self) -> &StatementIndexerReady {
        &self.ready
    }

    /// Enqueue `op` for the indexer. **Awaits** while the queue is full.
    /// Refused only once the indexer has stopped.
    pub async fn dispatch(&self, op: StatementTextOp) -> Result<(), super::IndexerClosed> {
        self.tx
            .send_async(op)
            .await
            .map_err(|_| super::IndexerClosed)
    }

    /// Publish `documents` and wait until a reader can reload them.
    pub async fn publish_tracked_documents(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        documents: StatementTextBatch,
    ) -> Result<(), StatementPublicationError> {
        self.dispatch_tracked_documents(space, identity, documents)
            .await?
            .searchable()
            .await
    }

    /// Enqueue `documents` as one tracked publication; the answer resolves
    /// once a reader can reload them. **Awaits** while the queue is full.
    pub async fn dispatch_tracked_documents(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        documents: StatementTextBatch,
    ) -> Result<TrackedPublication, StatementPublicationError> {
        let ops = documents.into_ops(space)?;
        let (ack, result) = bounded(1);
        self.dispatch(StatementTextOp::Tracked(TrackedStatementPublication {
            space,
            identity,
            ops,
            ack,
        }))
        .await
        .map_err(|_| StatementPublicationError::Unavailable)?;
        Ok(TrackedPublication(result))
    }
}

/// A tracked publication the statement indexer has taken.
pub struct TrackedPublication(Receiver<Result<(), StatementPublicationError>>);

impl TrackedPublication {
    /// Resolves once the publication's documents are searchable, or with
    /// why they are not.
    pub async fn searchable(self) -> Result<(), StatementPublicationError> {
        self.0
            .recv_async()
            .await
            .map_err(|_| StatementPublicationError::Interrupted)?
    }
}

#[derive(Debug, Error)]
pub enum IndexerError {
    #[error("required field `{0}` missing from statements schema")]
    MissingField(&'static str),
    #[error("tantivy IndexWriter creation: {0}")]
    Writer(#[from] TantivyError),
}

#[derive(Clone, Copy)]
pub struct StatementFields {
    identity: LexicalGenerationIdentity,
    statement_id: Field,
    subject_name: Field,
    predicate_name: Field,
    predicate_label: Field,
    predicate_id: Field,
    object_text: Field,
    kind: Field,
    confidence_bucket: Field,
    extracted_at: Field,
    session: Field,
    document_kind: Field,
    fact_source: Field,
    derived: DerivedFields,
}

#[derive(Clone, Copy)]
struct DerivedFields {
    id: Field,
    source: Field,
    text: Field,
    session: Field,
    recorded_at: Field,
}

impl StatementFields {
    fn resolve(handle: &IndexHandle) -> Result<Self, IndexerError> {
        Self::for_index(&handle.index, handle.identity())
    }

    pub fn for_index(
        index: &tantivy::Index,
        identity: LexicalGenerationIdentity,
    ) -> Result<Self, IndexerError> {
        Self::for_schema(&index.schema(), identity)
    }

    fn for_schema(
        schema: &Schema,
        identity: LexicalGenerationIdentity,
    ) -> Result<Self, IndexerError> {
        let get = |name: &'static str| -> Result<Field, IndexerError> {
            schema
                .get_field(name)
                .map_err(|_| IndexerError::MissingField(name))
        };
        Ok(Self {
            identity,
            statement_id: get("statement_id")?,
            subject_name: get("subject_name")?,
            predicate_name: get("predicate_name")?,
            predicate_label: get("predicate_label")?,
            predicate_id: get("predicate_id")?,
            object_text: get("object_text")?,
            kind: get("kind")?,
            confidence_bucket: get("confidence_bucket")?,
            extracted_at: get("extracted_at")?,
            session: get("session")?,
            document_kind: get("document_kind")?,
            fact_source: get("fact_source")?,
            derived: DerivedFields {
                id: get("derived_document_id")?,
                source: get("derived_source")?,
                text: get("derived_text")?,
                session: get("derived_session")?,
                recorded_at: get("derived_recorded_at_unix_nanos")?,
            },
        })
    }
}

/// Glommio-local spawn entry point used by the server's shard
/// spawn path (Linux only).
///
/// The drain task runs inside the span that is current when this helper is called.
#[cfg(target_os = "linux")]
pub fn spawn_statement_text_indexer_local(
    indexes: Arc<brain_index::LexicalIndexes>,
    rx: Receiver<StatementTextOp>,
    policy: CommitPolicy,
    shutdown: Receiver<()>,
    control: Receiver<super::IndexerControl>,
    ready: StatementIndexerReady,
) -> glommio::Task<()> {
    glommio::spawn_local(
        async move {
            run_statement_text_indexer(indexes, rx, policy, shutdown, control, ready).await;
        }
        .in_current_span(),
    )
}

/// Run the space writer drain loop. The caller spawns this on the
/// current Glommio executor — production
/// goes through [`spawn_statement_text_indexer_local`]; tests
/// `glommio::spawn_local` it and `.await` the returned task.
#[cfg(target_os = "linux")]
pub async fn run_statement_text_indexer(
    indexes: Arc<brain_index::LexicalIndexes>,
    rx: Receiver<StatementTextOp>,
    policy: CommitPolicy,
    shutdown: Receiver<()>,
    control: Receiver<super::IndexerControl>,
    ready: StatementIndexerReady,
) {
    run_loop(
        super::SpaceWriters::new(indexes, brain_index::LexicalScope::StatementText),
        rx,
        policy,
        shutdown,
        control,
        ready,
    )
    .await;
}

/// Outcome of the per-iteration wait inside `run_loop`. See the
/// matching docs in [`super::memory`].
enum NextOp<T> {
    Op(T),
    Disconnected,
    DeadlineHit,
    /// Shard teardown asked this loop to flush and exit. See the
    /// matching variant in [`super::memory`] for why a signal is used
    /// rather than waiting for the op channel to close.
    Shutdown,
    /// The shard's live-rebuild dance sent a control message. See the
    /// matching variant in [`super::memory`].
    Control(super::IndexerControl),
}

#[cfg(target_os = "linux")]
async fn wait_next<T: 'static>(
    rx: &Receiver<T>,
    shutdown: &Receiver<()>,
    control: &Receiver<super::IndexerControl>,
    remaining: Duration,
) -> NextOp<T> {
    use futures_lite::FutureExt;
    let recv = async {
        match rx.recv_async().await {
            Ok(op) => NextOp::Op(op),
            Err(_) => NextOp::Disconnected,
        }
    };
    let stop = async {
        let _ = shutdown.recv_async().await;
        NextOp::Shutdown
    };
    let ctrl = async {
        match control.recv_async().await {
            Ok(msg) => NextOp::Control(msg),
            // Control channel closed: keep serving ops; fall through to a
            // benign deadline so the select never resolves here.
            Err(_) => {
                glommio::timer::sleep(remaining).await;
                NextOp::DeadlineHit
            }
        }
    };
    let timer = async {
        glommio::timer::sleep(remaining).await;
        NextOp::DeadlineHit
    };
    recv.or(stop).or(ctrl).or(timer).await
}

/// How long the loop sleeps before its next wake: until its commit deadline,
/// but while no pooled writer is free at most the pool's release bound, so a
/// waiter's release request is seen within that bound even when this
/// indexer's own commit interval is longer.
#[cfg(target_os = "linux")]
fn holder_wait(until_commit: Duration, pool: &brain_index::WriterPermits) -> Duration {
    if pool.available() == 0 {
        until_commit.min(pool.release_bound())
    } else {
        until_commit
    }
}

#[cfg(all(test, target_os = "linux"))]
mod holder_wait_tests;

#[cfg(target_os = "linux")]
async fn run_loop(
    mut writers: super::SpaceWriters<StatementFields>,
    rx: Receiver<StatementTextOp>,
    policy: CommitPolicy,
    shutdown: Receiver<()>,
    control: Receiver<super::IndexerControl>,
    ready: StatementIndexerReady,
) {
    let mut pending: HashMap<brain_index::SpaceAddress, Vec<StatementTextOp>> = HashMap::new();
    let mut pending_total: usize = 0;
    let mut last_commit = Instant::now();

    loop {
        let deadline = last_commit + policy.interval;
        let remaining = deadline.saturating_duration_since(Instant::now());
        let remaining = holder_wait(remaining, writers.indexes().writers());

        match wait_next(&rx, &shutdown, &control, remaining).await {
            NextOp::Op(StatementTextOp::CloseSpace {
                namespace,
                space,
                ack,
            }) => {
                let space = brain_index::SpaceAddress::new(namespace, space);
                close_space(&mut writers, &mut pending, &mut pending_total, space);
                let _ = ack.send(());
            }
            NextOp::Op(op) => {
                let space = op_space(&op);
                let awaited = op.awaits_visibility();
                pending.entry(space).or_default().push(op);
                pending_total += 1;
                if awaited {
                    if !flush_space(
                        &mut writers,
                        &mut pending,
                        &mut pending_total,
                        space,
                        &ready,
                    )
                    .await
                    {
                        return;
                    }
                } else if pending_total >= policy.n_writes {
                    if !flush_all(&mut writers, &mut pending, &mut pending_total, &ready).await {
                        return;
                    }
                    last_commit = Instant::now();
                }
            }
            NextOp::Disconnected | NextOp::Shutdown => {
                writers.release_idle();
                // Drain what is still queued before the final commit —
                // see the matching arm in [`super::memory`].
                while let Ok(op) = rx.try_recv() {
                    if let StatementTextOp::CloseSpace {
                        namespace,
                        space,
                        ack,
                    } = op
                    {
                        let space = brain_index::SpaceAddress::new(namespace, space);
                        close_space(&mut writers, &mut pending, &mut pending_total, space);
                        let _ = ack.send(());
                        continue;
                    }
                    let space = op_space(&op);
                    pending.entry(space).or_default().push(op);
                    pending_total += 1;
                }
                if flush_all(&mut writers, &mut pending, &mut pending_total, &ready).await
                    && pending_total > 0
                {
                    warn!(
                        target: "brain_ops::text_indexer",
                        pending = pending_total,
                        "statement text publications remain uncommitted at shutdown",
                    );
                }
                return;
            }
            NextOp::DeadlineHit => {
                writers.release_idle();
                if Instant::now() < deadline {
                    continue;
                }
                if pending_total > 0
                    && !flush_all(&mut writers, &mut pending, &mut pending_total, &ready).await
                {
                    return;
                }
                last_commit = Instant::now();
            }
            NextOp::Control(super::IndexerControl::Quiesce { space, ack }) => {
                // The discarded batch is reconstructible because every op in
                // it was applied after its redb commit. See the matching arm
                // in [`super::memory`] for the rebuild guarantee.
                writers.quiesce(space);
                if let Some(ops) = pending.remove(&space) {
                    pending_total = pending_total.saturating_sub(ops.len());
                }
                let _ = ack.send_async(()).await;
            }
            NextOp::Control(super::IndexerControl::Resume { space, ack }) => {
                writers.resume(space);
                let _ = ack.send_async(()).await;
                ready.announce();
            }
        }
    }
}

/// Drop the pending work and release the retiring space's index handles.
#[cfg(target_os = "linux")]
fn close_space(
    writers: &mut super::SpaceWriters<StatementFields>,
    pending: &mut HashMap<brain_index::SpaceAddress, Vec<StatementTextOp>>,
    pending_total: &mut usize,
    space: brain_index::SpaceAddress,
) {
    if let Some(ops) = pending.remove(&space) {
        *pending_total = pending_total.saturating_sub(ops.len());
    }
    writers.close(space);
    writers.indexes().release(space);
}

/// Flush one space's batch. Returns `false` only when its commit failed
/// twice, which is shard-fatal.
#[cfg(target_os = "linux")]
async fn flush_space(
    writers: &mut super::SpaceWriters<StatementFields>,
    pending: &mut HashMap<brain_index::SpaceAddress, Vec<StatementTextOp>>,
    pending_total: &mut usize,
    space: brain_index::SpaceAddress,
    ready: &StatementIndexerReady,
) -> bool {
    match pending.get(&space) {
        None => return true,
        Some(ops) if ops.is_empty() => return true,
        Some(_) => {}
    }

    let open = match checkout(writers, space).await {
        super::Checkout::Quiesced => {
            if let Some(ops) = pending.get_mut(&space) {
                ops.retain(|op| {
                    if let StatementTextOp::Tracked(batch) = op {
                        batch.acknowledge(Err(StatementPublicationError::Interrupted));
                        *pending_total -= 1;
                        false
                    } else {
                        true
                    }
                });
                if ops.is_empty() {
                    pending.remove(&space);
                }
            }
            return true;
        }
        super::Checkout::NoPermit => {
            tracing::debug!(
                target: "brain_ops::text_indexer",
                namespace = space.namespace().raw(),
                space = %space.space().0,
                "statement text indexer writer permit unavailable; batch remains pending",
            );
            return true;
        }
        super::Checkout::Failed(error @ super::writers::CheckoutError::Withdrawn(_)) => {
            tracing::debug!(
                target: "brain_ops::text_indexer",
                namespace = space.namespace().raw(),
                space = %space.space().0,
                attempts = WITHDRAWN_CHECKOUT_ATTEMPTS,
                %error,
                "statement text writer checkout withdrawn; batch remains pending",
            );
            return true;
        }
        super::Checkout::Failed(error) => {
            let message = error.to_string();
            if let Some(ops) = pending.remove(&space) {
                *pending_total = pending_total.saturating_sub(ops.len());
                for op in ops {
                    if let StatementTextOp::Tracked(batch) = op {
                        batch.acknowledge(Err(StatementPublicationError::Open(message.clone())));
                    }
                }
            }
            error!(
                target: "brain_ops::text_indexer",
                namespace = space.namespace().raw(),
                space = %space.space().0,
                error = %message,
                "space lexical index could not be written; batch dropped",
            );
            return true;
        }
        super::Checkout::Ready(open) => *open,
    };

    let ops = pending.remove(&space).unwrap_or_default();
    *pending_total = pending_total.saturating_sub(ops.len());
    let indexes = Arc::clone(writers.indexes());
    let (open, flushed) = flush_off_reactor(open, ops, indexes, space).await;
    match flushed {
        Flushed::Failed => {
            writers.discard(open);
            return false;
        }
        Flushed::Committed => ready.announce(),
        Flushed::Nothing => {}
    }
    writers.give_back(space, open);
    true
}

/// How many times one flush checks out a space's writer when each open is
/// refused because that space's generation was withdrawn while it opened. A
/// withdrawal completes before the refused open returns, so a second checkout
/// succeeds unless the same generation is withdrawn again; past the bound the
/// batch stays pending for the next flush.
#[cfg(target_os = "linux")]
const WITHDRAWN_CHECKOUT_ATTEMPTS: u32 = 3;

/// Check out the space's statement writer, checking out again when the open
/// raced a withdrawal of the space's own generation.
#[cfg(target_os = "linux")]
async fn checkout(
    writers: &mut super::SpaceWriters<StatementFields>,
    space: brain_index::SpaceAddress,
) -> super::Checkout<StatementFields, super::writers::CheckoutError> {
    let mut attempts = 1;
    loop {
        let checkout = writers
            .checkout(space, |handle| {
                StatementFields::resolve(handle)
                    .map_err(|error| super::writers::CheckoutError::Schema(Box::new(error)))
            })
            .await;
        match checkout {
            super::Checkout::Failed(super::writers::CheckoutError::Withdrawn(_))
                if attempts < WITHDRAWN_CHECKOUT_ATTEMPTS =>
            {
                attempts += 1;
            }
            checkout => return checkout,
        }
    }
}

/// Flush every space that has pending ops. Returns `false` on the first
/// space whose commit failed twice.
#[cfg(target_os = "linux")]
async fn flush_all(
    writers: &mut super::SpaceWriters<StatementFields>,
    pending: &mut HashMap<brain_index::SpaceAddress, Vec<StatementTextOp>>,
    pending_total: &mut usize,
    ready: &StatementIndexerReady,
) -> bool {
    let spaces: Vec<_> = pending.keys().copied().collect();
    for space in spaces {
        if !flush_space(writers, pending, pending_total, space, ready).await {
            return false;
        }
    }
    true
}

/// What one flush did to its space's index.
#[cfg(target_os = "linux")]
enum Flushed {
    /// The batch is committed.
    Committed,
    /// The batch held nothing to write.
    Nothing,
    /// A write or the commit failed; the writer's uncommitted changes are gone.
    Failed,
}

/// Apply a batch off the reactor and acknowledge tracked writes after reload.
#[cfg(target_os = "linux")]
async fn flush_off_reactor(
    open: super::OpenWriter<StatementFields>,
    ops: Vec<StatementTextOp>,
    indexes: Arc<brain_index::LexicalIndexes>,
    space: brain_index::SpaceAddress,
) -> (super::OpenWriter<StatementFields>, Flushed) {
    let span = tracing::Span::current();
    brain_blocking::spawn(move || {
        span.in_scope(|| {
            let mut open = open;
            let mut tracked = Vec::new();
            let mut applied = false;
            for op in ops {
                let result = match op {
                    StatementTextOp::Tracked(batch) if batch.identity != open.fields.identity => {
                        batch.acknowledge(Err(StatementPublicationError::Interrupted));
                        continue;
                    }
                    StatementTextOp::Tracked(mut batch) => {
                        let operations = std::mem::take(&mut batch.ops)
                            .iter()
                            .map(|op| project_op(&open.fields, op))
                            .collect::<Result<Vec<_>, _>>();
                        match operations {
                            Ok(operations) => {
                                tracked.push(batch);
                                operations
                                    .into_iter()
                                    .flatten()
                                    .try_for_each(|op| op.apply(&open.writer))
                            }
                            Err(error) => {
                                batch.acknowledge(Err(StatementPublicationError::Write(error)));
                                continue;
                            }
                        }
                    }
                    op => match project_op(&open.fields, &op) {
                        Ok(Some(op)) => op.apply(&open.writer),
                        Ok(None) => continue,
                        Err(error) => {
                            warn!(%error, "statement text projection refused");
                            continue;
                        }
                    },
                };
                if let Err(error) = result {
                    error!(%error, "statement text write failed; uncommitted changes discarded");
                    for batch in tracked {
                        batch.acknowledge(Err(StatementPublicationError::Write(error.clone())));
                    }
                    return (open, Flushed::Failed);
                }
                applied = true;
            }
            if !applied {
                return (open, Flushed::Nothing);
            }
            let ok = commit_with_retry(&mut open.writer, &open.commit_gen).is_ok();
            if !tracked.is_empty() {
                let visibility =
                    ok.then(|| reload_statement_reader(&indexes, space, &open.commit_gen));
                for batch in tracked {
                    let result = match &visibility {
                        Some(Ok(())) => Ok(()),
                        Some(Err(error)) => Err(StatementPublicationError::Reader(error.clone())),
                        None => Err(StatementPublicationError::Commit),
                    };
                    batch.acknowledge(result);
                }
            }
            (
                open,
                if ok {
                    Flushed::Committed
                } else {
                    Flushed::Failed
                },
            )
        })
    })
    .await
}

#[cfg(target_os = "linux")]
fn reload_statement_reader(
    indexes: &brain_index::LexicalIndexes,
    space: brain_index::SpaceAddress,
    committed_generation: &Arc<AtomicU64>,
) -> Result<(), String> {
    let lexical = indexes.get(space).map_err(|error| error.to_string())?;
    if !Arc::ptr_eq(
        &lexical.statements.commit_generation_counter(),
        committed_generation,
    ) {
        return Err("statement index was replaced during publication".into());
    }
    let reader = lexical
        .statements
        .index
        .reader()
        .map_err(|error| error.to_string())?;
    reader.reload().map_err(|error| error.to_string())?;
    // A records snapshot opening now pinned a searcher without this commit;
    // the publication is acknowledged, and so settled, only after it opened.
    lexical.statements.await_held_publications();
    Ok(())
}

/// Write the same projection used by live publication to a replacement index.
pub fn apply_op(
    writer: &IndexWriter,
    fields: &StatementFields,
    op: &StatementTextOp,
) -> Result<(), TantivyError> {
    if let Some(projected) = project_op(fields, op)? {
        projected.apply(writer)?;
    }
    Ok(())
}

struct ProjectedOp {
    term: Term,
    document: Option<TantivyDocument>,
}

impl ProjectedOp {
    fn delete(term: Term) -> Self {
        Self {
            term,
            document: None,
        }
    }

    fn upsert(term: Term, document: TantivyDocument) -> Self {
        Self {
            term,
            document: Some(document),
        }
    }

    fn apply(self, writer: &IndexWriter) -> Result<(), TantivyError> {
        if let Some(document) = self.document {
            writer.run([
                UserOperation::Delete(self.term),
                UserOperation::Add(document),
            ])?;
        } else {
            writer.run([UserOperation::Delete(self.term)])?;
        }
        Ok(())
    }
}

fn project_op(
    fields: &StatementFields,
    op: &StatementTextOp,
) -> Result<Option<ProjectedOp>, TantivyError> {
    let fact_term = |id: StatementId| Term::from_field_bytes(fields.statement_id, &id.to_bytes());
    let scoped_source = |space: SpaceAddress, source: MemoryId| {
        if source.namespace() == space.namespace()
            && fields.identity.space() == space.space().0.as_bytes()
        {
            Ok(())
        } else {
            Err(TantivyError::InvalidArgument(
                "derived document source is outside its scope".into(),
            ))
        }
    };
    let projected = match op {
        StatementTextOp::UpsertFact(fact) => {
            if fields.identity.space() != &fact.scope.space_id_bytes {
                return Err(TantivyError::InvalidArgument(
                    "canonical fact belongs to a different space".into(),
                ));
            }
            let d = &fact.document;
            let mut doc = fact_fields(
                fields,
                d.id,
                &d.subject_name,
                d.predicate_id,
                &d.predicate_name,
                &d.object_text,
                d.kind,
                d.confidence,
                d.extracted_at_unix_ms,
                d.session_id,
            );
            for source in &fact.sources {
                doc.add_bytes(fields.fact_source, &source.to_be_bytes());
            }
            ProjectedOp::upsert(fact_term(d.id), doc)
        }
        StatementTextOp::Delete { id, .. } => ProjectedOp::delete(fact_term(*id)),
        StatementTextOp::UpsertDerived(projection) => {
            let id = projection.identity;
            if fields.identity.namespace() != id.namespace().as_bytes()
                || fields.identity.space() != id.space().0.as_bytes()
                || fields.identity.generation() != id.generation().as_bytes()
            {
                return Err(TantivyError::InvalidArgument(
                    "derived document belongs to a different generation".into(),
                ));
            }
            let key = projection.key();
            let bytes = key.to_bytes();
            let mut doc = TantivyDocument::default();
            doc.add_u64(
                fields.document_kind,
                DerivedDocumentKey::kind_code(key.kind),
            );
            doc.add_bytes(fields.derived.id, &bytes);
            doc.add_bytes(fields.derived.source, &key.source().to_be_bytes());
            doc.add_text(fields.derived.text, projection.document.text());
            doc.add_u64(fields.derived.session, projection.session);
            doc.add_u64(
                fields.derived.recorded_at,
                projection.recorded_at_unix_nanos,
            );
            ProjectedOp::upsert(Term::from_field_bytes(fields.derived.id, &bytes), doc)
        }
        StatementTextOp::DeleteDerivedSource { space, source } => {
            scoped_source(*space, *source)?;
            ProjectedOp::delete(Term::from_field_bytes(
                fields.derived.source,
                &source.to_be_bytes(),
            ))
        }
        StatementTextOp::Scoped(scoped) if scoped.identity == fields.identity => {
            return project_op(fields, &scoped.op);
        }
        StatementTextOp::Scoped(_)
        | StatementTextOp::CloseSpace { .. }
        | StatementTextOp::Tracked(_) => return Ok(None),
    };
    Ok(Some(projected))
}

#[allow(clippy::too_many_arguments)]
fn fact_fields(
    fields: &StatementFields,
    id: StatementId,
    subject_name: &str,
    predicate_id: u64,
    predicate_name: &str,
    object_text: &str,
    kind: StatementKind,
    confidence: f32,
    extracted_at_ms: u64,
    session: u64,
) -> TantivyDocument {
    let mut doc = TantivyDocument::default();
    doc.add_u64(fields.document_kind, 0);
    doc.add_bytes(fields.statement_id, &statement_id_bytes(id));
    doc.add_text(fields.subject_name, subject_name);
    doc.add_text(fields.predicate_name, predicate_name);
    doc.add_text(fields.predicate_label, predicate_label(predicate_name));
    doc.add_u64(fields.predicate_id, predicate_id);
    doc.add_text(fields.object_text, object_text);
    doc.add_u64(fields.kind, kind_to_u64(kind));
    doc.add_u64(fields.confidence_bucket, confidence_bucket(confidence));
    doc.add_u64(fields.extracted_at, extracted_at_ms);
    doc.add_u64(fields.session, session);
    doc
}

/// A predicate's local name as words: `ns:lives_in` → "lives in".
fn predicate_label(name: &str) -> String {
    name.rsplit_once(':')
        .map_or(name, |(_, local)| local)
        .replace(['_', '-'], " ")
}

fn statement_id_bytes(id: StatementId) -> [u8; 16] {
    id.to_bytes()
}

fn kind_to_u64(kind: StatementKind) -> u64 {
    // Match the on-the-wire u8 encoding used by `statement_kind_from_wire`.
    kind.as_u8() as u64
}

/// Confidence-bucket field for the tantivy StatementText index.
///
/// Delegates to the canonical
/// [`brain_metadata::tables::statement::confidence_bucket`] (0..=10) so
/// the tantivy index and the redb `statements_by_predicate` index bucket
/// identically. A `confidence = 1.0` row lands in bucket 10 on both
/// sides; any divergence here is a silent cross-index disagreement at
/// the boundary.
#[must_use]
pub fn confidence_bucket(confidence: f32) -> u64 {
    u64::from(brain_metadata::tables::statement::confidence_bucket(
        confidence,
    ))
}

fn commit_with_retry(writer: &mut IndexWriter, commit_gen: &AtomicU64) -> Result<(), ()> {
    match attempt_commit(writer) {
        Ok(()) => {
            commit_gen.fetch_add(1, Ordering::Release);
            Ok(())
        }
        Err(first) => {
            warn!(
                target: "brain_ops::text_indexer",
                error = %first,
                "statement text indexer commit failed; retrying",
            );
            match attempt_commit(writer) {
                Ok(()) => {
                    commit_gen.fetch_add(1, Ordering::Release);
                    Ok(())
                }
                Err(second) => {
                    error!(
                        target: "brain_ops::text_indexer",
                        error = %second,
                        "statement text indexer commit failed twice; shard fatal",
                    );
                    Err(())
                }
            }
        }
    }
}

fn attempt_commit(writer: &mut IndexWriter) -> Result<(), TantivyError> {
    let mut prepared = writer.prepare_commit()?;
    prepared.set_payload(&schema_payload_json());
    prepared.commit()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// High-level dispatch helpers used by the statement handlers.
// ---------------------------------------------------------------------------

/// Resolve a committed fact under its stored scope.
pub fn upsert_op_from_statement(
    namespace: NamespaceId,
    statement: &Statement,
    metadata: &brain_metadata::MetadataDb,
) -> Option<StatementTextOp> {
    statement_document(namespace, metadata, statement.id)
        .ok()
        .flatten()
}

pub fn statement_document(
    namespace: NamespaceId,
    metadata: &brain_metadata::MetadataDb,
    id: StatementId,
) -> Result<Option<StatementTextOp>, String> {
    let rtxn = metadata.read_txn().map_err(|error| error.to_string())?;
    let table = rtxn
        .open_statement_rows()
        .map_err(|error| error.to_string())?;
    let Some(row) = table
        .get(id.to_bytes())
        .map_err(|error| error.to_string())?
    else {
        return Ok(None);
    };
    let row = row.value();
    let scope = row.scope();
    if scope.namespace() != namespace {
        return Ok(None);
    }
    let keys = metadata
        .entity_keys(scope)
        .map_err(|error| error.to_string())?;
    let memories = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|error| error.to_string())?;
    let name = |entity| scoped_entity_name(&rtxn, scope, &*keys, entity);
    let fact = project_fact_row(&rtxn, scope, &name, &memories, id, &row)
        .map_err(|error| error.to_string())?;
    Ok(Some(fact.map_or_else(
        || StatementTextOp::Delete {
            namespace,
            space: scope.space(),
            id,
        },
        StatementTextOp::UpsertFact,
    )))
}

#[derive(Debug, Error)]
pub enum StatementProjectionError {
    #[error("statement projection table: {0}")]
    Table(#[from] redb::TableError),
    #[error("statement projection read: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("statement projection entity: {0}")]
    Entity(#[from] brain_metadata::EntityOpError),
    #[error("statement projection predicate: {0}")]
    Predicate(#[from] brain_metadata::PredicateOpError),
    #[error("derived document read: {0}")]
    Derived(#[from] brain_metadata::SpaceDerivationError),
    #[error("statement projection evidence: {0}")]
    Evidence(#[from] SettlementError),
    #[error("statement projection row identity or encoding is invalid")]
    InvalidFact,
    #[error("statement projection predicate is missing")]
    MissingPredicate,
    #[error("document projection scope does not own the supplied generation")]
    InvalidScope,
}

/// Render a canonical fact from the records that own it.
pub fn canonical_fact_document(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    keys: &dyn EntityKeys,
    id: StatementId,
) -> Result<Option<CanonicalFactDocument>, StatementProjectionError> {
    let name = |entity| scoped_entity_name(rtxn, scope, keys, entity);
    read_fact_document(rtxn, scope, &name, id)
}

type EntityName = Result<Option<String>, EntityOpError>;

fn read_fact_document(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    name: &impl Fn(EntityId) -> EntityName,
    id: StatementId,
) -> Result<Option<CanonicalFactDocument>, StatementProjectionError> {
    let table = rtxn.open_statement_rows()?;
    let Some(row) = table.get(id.to_bytes())? else {
        return Ok(None);
    };
    let memories = rtxn.open_table(MEMORIES_TABLE)?;
    project_fact_row(rtxn, scope, name, &memories, id, &row.value())
}

fn project_fact_row(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    name: &impl Fn(EntityId) -> EntityName,
    memories: &impl ReadableTable<[u8; 16], MemoryMetadata>,
    id: StatementId,
    row: &StatementMetadata,
) -> Result<Option<CanonicalFactDocument>, StatementProjectionError> {
    if row.scope() != scope
        || (row.is_tombstoned() && row.record_invalidated_at_unix_nanos.is_none())
    {
        return Ok(None);
    }
    if row.statement_id_bytes != id.to_bytes() {
        return Err(StatementProjectionError::InvalidFact);
    }

    let mut sources = Vec::new();
    for citation in row.canonical_citations() {
        let id = citation.memory_id();
        if scoped_live_memory(memories, scope, id)?
            .is_some_and(|source| citation.end() <= source.text_size)
        {
            sources.push(id);
        }
    }
    if sources.is_empty() {
        return Ok(None);
    }
    sources.sort_unstable();
    sources.dedup();

    let statement = brain_metadata::tables::statement::statement_from_metadata(row)
        .ok_or(StatementProjectionError::InvalidFact)?;
    let Some((subject_name, object_text)) =
        SpaceStatementDocument::project_text(&statement, name, name)?
    else {
        return Ok(None);
    };
    let predicate = brain_metadata::schema::predicate::predicate_get(rtxn, statement.predicate)?
        .ok_or(StatementProjectionError::MissingPredicate)?;
    Ok(Some(CanonicalFactDocument {
        scope,
        sources,
        document: SpaceStatementDocument {
            space: scope.space(),
            id,
            subject_name,
            predicate_id: u64::from(predicate.id.raw()),
            predicate_name: predicate.name,
            object_text,
            kind: statement.kind,
            confidence: statement.confidence,
            extracted_at_unix_ms: statement.extracted_at_unix_nanos / 1_000_000,
            session_id: row.session_id,
        },
    }))
}

fn scoped_entity_name(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> EntityName {
    let entity = brain_metadata::entity::ops::entity_identity_get(rtxn, id)?;
    if !entity.is_some_and(|row| row.scope() == scope && !row.is_tombstoned()) {
        return Ok(None);
    }
    brain_metadata::entity::ops::entity_rendered_name(rtxn, keys, id)
        .map(|name| name.map(|name| name.canonical_name))
}

/// Reuse admitted names only within the snapshot page captured by `lookup`.
fn page_entity_names<R: Copy + Eq>(
    pending: usize,
    revision: impl Fn() -> R,
    lookup: impl Fn(EntityId) -> EntityName,
) -> impl Fn(EntityId) -> EntityName {
    // A fact names at most one subject and one object.
    let capacity = pending.saturating_mul(2);
    let current = Cell::new(revision());
    let names = RefCell::new(HashMap::<EntityId, String>::new());
    move |id| {
        let before = revision();
        let mut names = names.borrow_mut();
        if current.replace(before) != before {
            names.clear();
        }
        if let Some(name) = names.get(&id) {
            return Ok(Some(name.clone()));
        }
        let name = lookup(id)?;
        if let Some(admitted) = name.as_ref().filter(|name| {
            names.len() < capacity && name.len() <= ENTITY_NAME_MAX_BYTES && revision() == before
        }) {
            names.insert(id, admitted.clone());
        }
        Ok(name)
    }
}

fn scoped_live_memory(
    memories: &impl ReadableTable<[u8; 16], MemoryMetadata>,
    scope: RowScope,
    id: MemoryId,
) -> Result<Option<MemoryMetadata>, redb::StorageError> {
    let bytes = id.to_be_bytes();
    Ok(memories.get(bytes)?.map(|row| row.value()).filter(|row| {
        id.namespace() == scope.namespace()
            && row.memory_id_bytes == bytes
            && scope.owns(row.namespace_id, row.space_id_bytes)
            && row.is_active()
    }))
}

/// Load one typed document through its live source in the admitted generation.
pub fn space_derived_document(
    rtxn: &redb::ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    keys: &dyn EntityKeys,
    source: MemoryId,
    id: StatementId,
) -> Result<Option<ScopedDerivedDocument>, StatementProjectionError> {
    if identity.space() != scope.space() {
        return Err(StatementProjectionError::InvalidScope);
    }
    let memories = rtxn.open_table(MEMORIES_TABLE)?;
    let Some(memory) = scoped_live_memory(&memories, scope, source)? else {
        return Ok(None);
    };
    project_derived_row(rtxn, identity, scope, keys, source, &memory, id)
}

fn project_derived_row(
    rtxn: &redb::ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    keys: &dyn EntityKeys,
    source: MemoryId,
    memory: &MemoryMetadata,
    id: StatementId,
) -> Result<Option<ScopedDerivedDocument>, StatementProjectionError> {
    let document = brain_metadata::read_derived_search_document(
        rtxn,
        identity,
        scope,
        source,
        id,
        memory.subject(),
        keys,
    )?;
    Ok(document.map(|document| ScopedDerivedDocument {
        identity,
        scope,
        document,
        session: memory.session_id,
        recorded_at_unix_nanos: memory.ingested_at,
    }))
}

/// The statement documents of `subject` as `txn` holds the records, and
/// their count: every document it projects, after removing every one it
/// held before. A source's derived documents are all removed and its live
/// ones written again; a fact the records no longer project is removed.
pub fn project_lexical_subject(
    txn: &redb::ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    keys: &dyn EntityKeys,
    subject: LexicalSubject,
) -> Result<(StatementTextBatch, u64), StatementPublicationError> {
    let name = |entity| scoped_entity_name(txn, scope, keys, entity);
    project_lexical_subject_with_names(txn, identity, scope, keys, subject, &name)
}

fn project_lexical_subject_with_names(
    txn: &redb::ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    keys: &dyn EntityKeys,
    subject: LexicalSubject,
    name: &impl Fn(EntityId) -> EntityName,
) -> Result<(StatementTextBatch, u64), StatementPublicationError> {
    let (sources, statements) = match subject {
        LexicalSubject::Source(memory) => (
            vec![memory],
            memory_evidenced_statements(txn, scope, memory)
                .map_err(StatementProjectionError::from)?,
        ),
        LexicalSubject::Fact(statement) => (Vec::new(), vec![statement]),
    };
    let mut facts = Vec::new();
    let mut removed = Vec::new();
    for id in statements {
        match read_fact_document(txn, scope, name, id)? {
            Some(document) => facts.push(document),
            None => removed.push(id),
        }
    }
    let mut derived = Vec::new();
    for &memory in &sources {
        visit_source_derived_documents(txn, identity, scope, keys, memory, |document| {
            derived.push(document);
            Ok(())
        })?;
    }
    let count = (facts.len() + derived.len()) as u64;
    Ok((
        StatementTextBatch::new(facts, derived).removing(sources, removed),
        count,
    ))
}

#[derive(Debug, Error)]
pub enum StatementTailError {
    #[error("read pending statement changes: {0}")]
    Pending(#[from] SettlementError),
    #[error("project a pending statement subject: {0}")]
    Projection(#[from] StatementPublicationError),
    #[error("identify the statement tail generation: {0}")]
    Identity(#[from] brain_index::LexicalCipherError),
    #[error("resolve statement tail fields: {0}")]
    Fields(#[from] IndexerError),
    #[error("build a statement tail document: {0}")]
    Document(#[from] TantivyError),
    #[error("statement tail upsert did not produce a document")]
    MissingDocument,
    #[error("validate statement tail documents: {0}")]
    Tail(#[from] brain_index::StatementTailError),
}

/// Read every unpublished subject in one generation snapshot.
pub fn read_statement_tail(
    txn: &redb::ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    keys: &GenerationReadKeys,
) -> Result<StatementTail, StatementTailError> {
    // One page holds as many changes as one statement publication can write facts.
    const PAGE: usize = MAX_DERIVATIONS_PER_RECORD * MAX_DERIVED_STATEMENTS;
    let started = Instant::now();
    let mut pending = pending_lexical_changes(txn, None, Lsn(u64::MAX), PAGE)?;
    if pending.is_empty() {
        return Ok(StatementTail::default());
    }
    let generation = LexicalGenerationIdentity::new(
        *identity.namespace().as_bytes(),
        *identity.space().0.as_bytes(),
        *identity.generation().as_bytes(),
    )?;
    let fields = StatementFields::for_schema(&statements_schema(), generation)?;
    let document = |op: StatementTextOp| {
        project_op(&fields, &op)?
            .and_then(|op| op.document)
            .ok_or(StatementTailError::MissingDocument)
    };
    let mut sources = HashSet::new();
    let mut fact_subjects = HashSet::new();
    let mut facts = HashSet::new();
    let mut documents = Vec::new();
    loop {
        let after = pending.last().copied();
        let name = page_entity_names(
            pending.len(),
            || keys.custody_revision(),
            |entity| scoped_entity_name(txn, scope, keys, entity),
        );
        for change in pending {
            let subject = change.subject();
            let first = match subject {
                LexicalSubject::Source(source) => !sources.contains(&source),
                LexicalSubject::Fact(fact) => fact_subjects.insert(fact),
            };
            if !first {
                continue;
            }
            let (batch, _) =
                project_lexical_subject_with_names(txn, identity, scope, keys, subject, &name)?;
            sources.extend(batch.removed_sources);
            facts.extend(batch.removed_facts);
            for fact in batch.facts {
                // The same fact can be cited by multiple pending subjects.
                if facts.insert(fact.document.id) {
                    documents.push(document(StatementTextOp::UpsertFact(fact))?);
                }
            }
            for derived in batch.derived {
                documents.push(document(StatementTextOp::UpsertDerived(derived))?);
            }
        }
        pending = pending_lexical_changes(txn, after, Lsn(u64::MAX), PAGE)?;
        if pending.is_empty() {
            break;
        }
    }
    let tail_subjects = sources.len() + fact_subjects.len();
    let tail_documents = documents.len();
    let tail = StatementTail::new(generation, documents, sources, facts)?;
    tracing::debug!(
        tail_subjects,
        tail_documents,
        elapsed_us = started.elapsed().as_micros() as u64,
        "statement tail read"
    );
    Ok(tail)
}

/// Visit the live typed documents of a source after restore or replay.
pub fn visit_source_derived_documents(
    rtxn: &redb::ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    keys: &dyn EntityKeys,
    source: MemoryId,
    visit: impl FnMut(ScopedDerivedDocument) -> Result<(), StatementPublicationError>,
) -> Result<(), StatementPublicationError> {
    if identity.space() != scope.space() {
        return Err(StatementProjectionError::InvalidScope.into());
    }
    let memories = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(StatementProjectionError::from)?;
    let Some(memory) =
        scoped_live_memory(&memories, scope, source).map_err(StatementProjectionError::from)?
    else {
        return Ok(());
    };
    visit_derived_rows(rtxn, identity, scope, keys, source, &memory, visit)
}

fn visit_derived_rows(
    rtxn: &redb::ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    keys: &dyn EntityKeys,
    source: MemoryId,
    memory: &MemoryMetadata,
    mut visit: impl FnMut(ScopedDerivedDocument) -> Result<(), StatementPublicationError>,
) -> Result<(), StatementPublicationError> {
    for id in brain_metadata::read_space_search_documents(rtxn, scope, source)
        .map_err(StatementProjectionError::from)?
    {
        if let Some(document) =
            project_derived_row(rtxn, identity, scope, keys, source, memory, id)?
        {
            visit(document)?;
        }
    }
    Ok(())
}

/// Stream rebuild projections from one admitted generation in durable key order.
pub fn visit_statement_documents(
    rtxn: &redb::ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    keys: &dyn EntityKeys,
    mut visit: impl FnMut(StatementTextOp) -> Result<(), StatementPublicationError>,
) -> Result<(), StatementPublicationError> {
    if identity.space() != scope.space() {
        return Err(StatementProjectionError::InvalidScope.into());
    }
    let table = rtxn
        .open_statement_rows()
        .map_err(StatementProjectionError::from)?;
    let memories = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(StatementProjectionError::from)?;
    let name = |entity| scoped_entity_name(rtxn, scope, keys, entity);
    for entry in table.iter().map_err(StatementProjectionError::from)? {
        let (id, row) = entry.map_err(StatementProjectionError::from)?;
        let id = StatementId::from_bytes(id.value());
        if let Some(document) = project_fact_row(rtxn, scope, &name, &memories, id, &row.value())? {
            visit(StatementTextOp::UpsertFact(document))?;
        }
    }

    let members = rtxn
        .open_table(MEMORIES_BY_SCOPE_TABLE)
        .map_err(StatementProjectionError::from)?;
    let first = (scope.namespace_id, scope.space_id_bytes, [0; 16]);
    let last = (scope.namespace_id, scope.space_id_bytes, [u8::MAX; 16]);
    for entry in members
        .range(first..=last)
        .map_err(StatementProjectionError::from)?
    {
        let (key, _) = entry.map_err(StatementProjectionError::from)?;
        let source = MemoryId::from_be_bytes(key.value().2);
        let Some(memory) =
            scoped_live_memory(&memories, scope, source).map_err(StatementProjectionError::from)?
        else {
            continue;
        };
        visit_derived_rows(rtxn, identity, scope, keys, source, &memory, |document| {
            visit(StatementTextOp::UpsertDerived(document))
        })?;
    }
    Ok(())
}

/// Render the exact generation's fact fields for statement publication.
pub fn space_statement_document(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    keys: &dyn EntityKeys,
    id: StatementId,
) -> Result<Option<SpaceStatementDocument>, String> {
    canonical_fact_document(rtxn, scope, keys, id)
        .map(|fact| fact.map(|fact| fact.document))
        .map_err(|error| error.to_string())
}

pub fn object_entity_name_for_index(
    rtxn: &redb::ReadTransaction,
    keys: &dyn EntityKeys,
    id: brain_core::EntityId,
) -> Option<String> {
    brain_metadata::entity::ops::entity_rendered_name(rtxn, keys, id)
        .ok()
        .flatten()
        .map(|name| name.canonical_name)
}

/// Convenience bundle for the server-spawn site.
pub struct StatementTextIndexerHandles {
    pub dispatcher: Arc<StatementTextDispatcher>,
    pub receiver: Receiver<StatementTextOp>,
}

impl StatementTextIndexerHandles {
    #[must_use]
    pub fn with_default_capacity() -> Self {
        let (dispatcher, receiver) = StatementTextDispatcher::default_channel();
        Self {
            dispatcher: Arc::new(dispatcher),
            receiver,
        }
    }
}

#[cfg(test)]
mod tests;
