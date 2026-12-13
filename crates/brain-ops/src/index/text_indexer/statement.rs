//! Statement text indexer worker.
//!
//! Hooks the statement create / supersede / tombstone / retract
//! post-commit pipelines into each space's own statement-text index. An op
//! is routed to the `(namespace, space)` it names, so a statement's lexical
//! document is only ever written to its own space's index.

use redb::ReadableTable;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{SpaceId, Statement, StatementObject, StatementValue, SubjectRef};
use brain_core::{StatementId, StatementKind};
use brain_index::{schema_payload_json, IndexHandle};
use flume::{bounded, Receiver, Sender};
use tantivy::schema::Field;
use tantivy::{IndexWriter, TantivyDocument, TantivyError, Term};
use thiserror::Error;
#[cfg(target_os = "linux")]
use tracing::Instrument as _;
use tracing::{error, warn};

use super::{CommitPolicy, DEFAULT_QUEUE_CAPACITY};

/// Per-shard event consumed by the statement text indexer.
#[derive(Debug, Clone)]
pub enum StatementTextOp {
    Upsert {
        /// The namespace whose index this statement's document belongs to,
        /// taken from the authenticated caller and never from the statement body.
        namespace: brain_core::NamespaceId,
        id: StatementId,
        subject_canonical_name: String,
        predicate_id: u64,
        predicate_name: String,
        object_text: String,
        kind: StatementKind,
        confidence: f32,
        extracted_at_unix_ms: u64,
        /// The statement row's space, and so the index its document is in.
        space: SpaceId,
        /// Per-utterance session id; 0 means the statement carries no session.
        session_id: u64,
    },
    Delete {
        /// The namespace whose index this statement's document belongs to,
        /// taken from the authenticated caller and never from the statement body.
        namespace: brain_core::NamespaceId,
        /// The space that owns the statement, and so the index its document is in.
        space: SpaceId,
        id: StatementId,
    },
    Tracked(TrackedStatementPublication),
    /// Erase the space's statement-text index. Its writer is closed and its
    /// directory removed before the ack, so the space's statements are no
    /// longer searchable and their plaintext is off the disk.
    PurgeSpace {
        /// The namespace that owns the space, carried rather than derived
        /// because a `SpaceId` names no namespace.
        namespace: brain_core::NamespaceId,
        space: SpaceId,
        ack: flume::Sender<()>,
    },
}

/// One exact-space statement publication with a single visibility result.
#[derive(Debug, Clone)]
pub struct TrackedStatementPublication {
    space: brain_index::SpaceAddress,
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
    #[error("statement text write failed: {0}")]
    Write(#[source] TantivyError),
    #[error("statement text commit failed")]
    Commit,
    #[error("statement text reader could not see the commit: {0}")]
    Reader(String),
}

impl TrackedStatementPublication {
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
        StatementTextOp::Upsert {
            namespace, space, ..
        }
        | StatementTextOp::Delete {
            namespace, space, ..
        }
        | StatementTextOp::PurgeSpace {
            namespace, space, ..
        } => brain_index::SpaceAddress::new(*namespace, *space),
    }
}

/// Foreground-side handle for `OpsContext` to enqueue indexer
/// work post-commit.
#[derive(Clone)]
pub struct StatementTextDispatcher {
    tx: Sender<StatementTextOp>,
}

impl StatementTextDispatcher {
    /// Construct a dispatcher + receiver pair. The caller owns
    /// the receiver and feeds it to [`spawn_statement_text_indexer_local`].
    #[must_use]
    pub fn channel(capacity: usize) -> (Self, Receiver<StatementTextOp>) {
        let (tx, rx) = bounded(capacity);
        (Self { tx }, rx)
    }

    #[must_use]
    pub fn default_channel() -> (Self, Receiver<StatementTextOp>) {
        Self::channel(DEFAULT_QUEUE_CAPACITY)
    }

    /// Enqueue `op` for the indexer. **Awaits** while the queue is full.
    /// Refused only once the indexer has stopped.
    pub async fn dispatch(&self, op: StatementTextOp) -> Result<(), super::IndexerClosed> {
        self.tx
            .send_async(op)
            .await
            .map_err(|_| super::IndexerClosed)
    }

    pub async fn publish_tracked_documents(
        &self,
        space: brain_index::SpaceAddress,
        documents: Vec<brain_metadata::SpaceStatementDocument>,
    ) -> Result<(), StatementPublicationError> {
        let max_documents =
            brain_metadata::MAX_DERIVATIONS_PER_RECORD * brain_metadata::MAX_DERIVED_STATEMENTS;
        if documents.len() > max_documents
            || documents
                .iter()
                .any(|document| document.space != space.space())
        {
            return Err(StatementPublicationError::InvalidBatch);
        }
        let ops = documents
            .into_iter()
            .map(|document| super::updates::statement_upsert(space.namespace(), document))
            .collect();
        let (ack, result) = bounded(1);
        self.dispatch(StatementTextOp::Tracked(TrackedStatementPublication {
            space,
            ops,
            ack,
        }))
        .await
        .map_err(|_| StatementPublicationError::Unavailable)?;
        result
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
struct StatementFields {
    statement_id: Field,
    subject_name: Field,
    predicate_name: Field,
    predicate_id: Field,
    object_text: Field,
    kind: Field,
    confidence_bucket: Field,
    extracted_at: Field,
    session: Field,
}

impl StatementFields {
    fn resolve(handle: &IndexHandle) -> Result<Self, IndexerError> {
        let schema = handle.index.schema();
        let get = |name: &'static str| -> Result<Field, IndexerError> {
            schema
                .get_field(name)
                .map_err(|_| IndexerError::MissingField(name))
        };
        Ok(Self {
            statement_id: get("statement_id")?,
            subject_name: get("subject_name")?,
            predicate_name: get("predicate_name")?,
            predicate_id: get("predicate_id")?,
            object_text: get("object_text")?,
            kind: get("kind")?,
            confidence_bucket: get("confidence_bucket")?,
            extracted_at: get("extracted_at")?,
            session: get("session")?,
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
) -> glommio::Task<()> {
    glommio::spawn_local(
        async move {
            run_statement_text_indexer(indexes, rx, policy, shutdown, control).await;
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
) {
    run_loop(
        super::SpaceWriters::new(indexes, brain_index::LexicalScope::StatementText),
        rx,
        policy,
        shutdown,
        control,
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

#[cfg(target_os = "linux")]
async fn run_loop(
    mut writers: super::SpaceWriters<StatementFields>,
    rx: Receiver<StatementTextOp>,
    policy: CommitPolicy,
    shutdown: Receiver<()>,
    control: Receiver<super::IndexerControl>,
) {
    let mut pending: HashMap<brain_index::SpaceAddress, Vec<StatementTextOp>> = HashMap::new();
    let mut pending_total: usize = 0;
    let mut last_commit = Instant::now();

    loop {
        let deadline = last_commit + policy.interval;
        let remaining = deadline.saturating_duration_since(Instant::now());

        match wait_next(&rx, &shutdown, &control, remaining).await {
            NextOp::Op(StatementTextOp::PurgeSpace {
                namespace,
                space,
                ack,
            }) => {
                let space = brain_index::SpaceAddress::new(namespace, space);
                erase_space(&mut writers, &mut pending, &mut pending_total, space).await;
                let _ = ack.send(());
            }
            NextOp::Op(op) => {
                let space = op_space(&op);
                pending.entry(space).or_default().push(op);
                pending_total += 1;
                if pending_total >= policy.n_writes {
                    if !flush_all(&mut writers, &mut pending, &mut pending_total).await {
                        return;
                    }
                    last_commit = Instant::now();
                }
            }
            NextOp::Disconnected | NextOp::Shutdown => {
                // Drain what is still queued before the final commit —
                // see the matching arm in [`super::memory`].
                while let Ok(op) = rx.try_recv() {
                    if let StatementTextOp::PurgeSpace {
                        namespace,
                        space,
                        ack,
                    } = op
                    {
                        let space = brain_index::SpaceAddress::new(namespace, space);
                        erase_space(&mut writers, &mut pending, &mut pending_total, space).await;
                        let _ = ack.send(());
                        continue;
                    }
                    let space = op_space(&op);
                    pending.entry(space).or_default().push(op);
                    pending_total += 1;
                }
                let _ = flush_all(&mut writers, &mut pending, &mut pending_total).await;
                return;
            }
            NextOp::DeadlineHit => {
                if pending_total > 0
                    && !flush_all(&mut writers, &mut pending, &mut pending_total).await
                {
                    return;
                }
                writers.release_idle();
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
            }
        }
    }
}

/// Erase a deleted space's statement-text index: its pending batch is dropped
/// (the rows it would index are gone), its writer is closed and its directory
/// removed.
#[cfg(target_os = "linux")]
async fn erase_space(
    writers: &mut super::SpaceWriters<StatementFields>,
    pending: &mut HashMap<brain_index::SpaceAddress, Vec<StatementTextOp>>,
    pending_total: &mut usize,
    space: brain_index::SpaceAddress,
) {
    if let Some(ops) = pending.remove(&space) {
        *pending_total = pending_total.saturating_sub(ops.len());
    }
    writers.close(space);
    let indexes = Arc::clone(writers.indexes());
    super::erase_space_index(&indexes, space, writers.scope()).await;
}

/// Flush one space's batch. Returns `false` only when its commit failed
/// twice, which is shard-fatal.
#[cfg(target_os = "linux")]
async fn flush_space(
    writers: &mut super::SpaceWriters<StatementFields>,
    pending: &mut HashMap<brain_index::SpaceAddress, Vec<StatementTextOp>>,
    pending_total: &mut usize,
    space: brain_index::SpaceAddress,
) -> bool {
    match pending.get(&space) {
        None => return true,
        Some(ops) if ops.is_empty() => return true,
        Some(_) => {}
    }

    let open = match writers
        .checkout(space, |handle| {
            StatementFields::resolve(handle).map_err(|error| error.to_string())
        })
        .await
    {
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
        super::Checkout::Failed(message) => {
            if let Some(ops) = pending.remove(&space) {
                *pending_total = pending_total.saturating_sub(ops.len());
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
    let (open, ok) = flush_off_reactor(open, ops, indexes, space).await;
    if !ok {
        writers.discard(open);
        return false;
    }
    writers.give_back(space, open);
    true
}

/// Flush every space that has pending ops. Returns `false` on the first
/// space whose commit failed twice.
#[cfg(target_os = "linux")]
async fn flush_all(
    writers: &mut super::SpaceWriters<StatementFields>,
    pending: &mut HashMap<brain_index::SpaceAddress, Vec<StatementTextOp>>,
    pending_total: &mut usize,
) -> bool {
    let spaces: Vec<_> = pending.keys().copied().collect();
    for space in spaces {
        if !flush_space(writers, pending, pending_total, space).await {
            return false;
        }
    }
    true
}

/// Apply `ops` and group-commit, entirely off the shard's reactor thread.
///
/// Every `IndexWriter` call is blocking: `add_document` hands the document to
/// tantivy's own indexing thread and `commit` waits on it, both parking on a
/// futex. Running them from inside the glommio executor blocks the shard's
/// single reactor thread, and the wait degrades catastrophically — a 256-doc
/// batch plus commit measured ~27 ms on an ordinary thread but ~72 s on the
/// reactor. While the shard was stuck the indexer stopped draining, its
/// bounded op channel filled, and the foreground STATEMENT_CREATE blocked on
/// the backpressure send until clients hit their request timeout.
///
/// So the loop buffers ops (cheap, async) and hands the whole batch to
/// glommio's blocking pool once per commit cycle — at most one hop per
/// `n_writes` ops or per commit interval, which the ~27 ms real cost makes
/// negligible. Returns the writer so the caller keeps ownership across the
/// hop, and `false` when the commit failed twice (shard-fatal).
#[cfg(target_os = "linux")]
async fn flush_off_reactor(
    open: super::OpenWriter<StatementFields>,
    ops: Vec<StatementTextOp>,
    indexes: Arc<brain_index::LexicalIndexes>,
    space: brain_index::SpaceAddress,
) -> (super::OpenWriter<StatementFields>, bool) {
    let span = tracing::Span::current();
    glommio::executor()
        .spawn_blocking(move || {
            span.in_scope(|| {
                let mut open = open;
                let mut tracked = Vec::new();
                for op in ops {
                    if let StatementTextOp::Tracked(batch) = op {
                        let result = batch
                            .ops
                            .iter()
                            .try_for_each(|op| apply_op(&mut open.writer, &open.fields, op));
                        if let Err(error) = result {
                            batch.acknowledge(Err(StatementPublicationError::Write(error)));
                        } else {
                            tracked.push(batch);
                        }
                    } else if let Err(err) = apply_op(&mut open.writer, &open.fields, &op) {
                        warn!(
                            target: "brain_ops::text_indexer",
                            error = %err,
                            "statement text indexer write failed; skipping op",
                        );
                    }
                }
                let ok = commit_with_retry(&mut open.writer, &open.commit_gen).is_ok();
                if !tracked.is_empty() {
                    let visibility =
                        ok.then(|| reload_statement_reader(&indexes, space, &open.commit_gen));
                    for batch in tracked {
                        let result = match &visibility {
                            Some(Ok(())) => Ok(()),
                            Some(Err(error)) => {
                                Err(StatementPublicationError::Reader(error.clone()))
                            }
                            None => Err(StatementPublicationError::Commit),
                        };
                        batch.acknowledge(result);
                    }
                }
                (open, ok)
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
    reader.reload().map_err(|error| error.to_string())
}

fn apply_op(
    writer: &mut IndexWriter,
    fields: &StatementFields,
    op: &StatementTextOp,
) -> Result<(), TantivyError> {
    let id = match op {
        StatementTextOp::Upsert { id, .. } | StatementTextOp::Delete { id, .. } => *id,
        // A space erase removes the space's whole index directory and never
        // rides a batch.
        StatementTextOp::PurgeSpace { .. } | StatementTextOp::Tracked(_) => return Ok(()),
    };
    let id_bytes = statement_id_bytes(id);
    let term = Term::from_field_bytes(fields.statement_id, &id_bytes);
    writer.delete_term(term);

    if let StatementTextOp::Upsert {
        subject_canonical_name,
        predicate_id,
        predicate_name,
        object_text,
        kind,
        confidence,
        extracted_at_unix_ms,
        session_id,
        ..
    } = op
    {
        let mut doc = TantivyDocument::default();
        doc.add_bytes(fields.statement_id, &id_bytes);
        doc.add_text(fields.subject_name, subject_canonical_name);
        doc.add_text(fields.predicate_name, predicate_name);
        doc.add_u64(fields.predicate_id, *predicate_id);
        doc.add_text(fields.object_text, object_text);
        doc.add_u64(fields.kind, kind_to_u64(*kind));
        doc.add_u64(fields.confidence_bucket, confidence_bucket(*confidence));
        doc.add_u64(fields.extracted_at, *extracted_at_unix_ms);
        doc.add_u64(fields.session, *session_id);
        writer.add_document(doc)?;
    }
    Ok(())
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

/// Compose a `StatementTextOp::Upsert` from a fresh `Statement` value
/// by joining against the metadata DB. Returns `None` when the
/// metadata required for indexing is missing (corrupt entity row,
/// pending subject, deleted predicate, etc.); the caller logs and
/// skips the dispatch. The namespace comes from the authenticated caller, so
/// a statement is only ever indexed into its own tenant's index.
pub fn upsert_op_from_statement(
    namespace: brain_core::NamespaceId,
    statement: &Statement,
    metadata: &brain_metadata::MetadataDb,
) -> Option<StatementTextOp> {
    let rtxn = metadata.read_txn().ok()?;
    // An entity row holds no name: the subject and object strings this
    // index carries are what a mention under a subject's data key spells,
    // so a space with no key source indexes nothing rather than indexing
    // blanks.
    let keys = metadata.entity_keys().ok()?;

    // Subject must be a resolved entity (Pending subjects aren't
    // indexable — they have no canonical name yet).
    let subject_id = match statement.subject {
        SubjectRef::Entity(id) => id,
        // Memory + Pending subjects have no entity canonical name to
        // index — skip text indexing for them.
        SubjectRef::Memory(_) | SubjectRef::Pending(_) => return None,
    };
    let subject = brain_metadata::entity::ops::entity_get(&rtxn, keys, subject_id).ok()??;

    let predicate =
        brain_metadata::schema::predicate::predicate_get(&rtxn, statement.predicate).ok()??;

    let object_text = object_text_for_index(&statement.object, &rtxn, keys);

    // The core `Statement` carries no scope; its stored row does. A row that
    // is not there yet is not indexable — never index into a guessed space.
    let (space, session_id) = {
        use brain_metadata::tables::statement::OpenStatementRows;
        let table = match rtxn.open_statement_rows() {
            Ok(table) => table,
            Err(error) => {
                tracing::warn!(%error, "statement text source table open failed");
                return None;
            }
        };
        let row = table.get(&statement.id.to_bytes()).ok()??.value();
        (SpaceId::from(row.space_id_bytes), row.session_id)
    };

    // An unnamed subject has no string to index against, so the statement
    // stays out of the lexical index — the rule the rebuild path applies too,
    // so a live index and a rebuilt one hold the same documents.
    let subject_canonical_name = subject.canonical_name?;

    Some(StatementTextOp::Upsert {
        namespace,
        id: statement.id,
        subject_canonical_name,
        predicate_id: u64::from(predicate.id.raw()),
        predicate_name: predicate.name,
        object_text,
        kind: statement.kind,
        confidence: statement.confidence,
        extracted_at_unix_ms: statement.extracted_at_unix_nanos / 1_000_000,
        space,
        session_id,
    })
}

/// The statement's document as its namespace's records hold it now. `None`
/// when the statement is absent, or its subject is pending or unnamed, so it
/// has no document.
pub fn statement_document(
    namespace: brain_core::NamespaceId,
    metadata: &brain_metadata::MetadataDb,
    id: StatementId,
) -> Result<Option<StatementTextOp>, String> {
    let statement = {
        let rtxn = metadata.read_txn().map_err(|error| error.to_string())?;
        brain_metadata::statement::statement_get(&rtxn, id).map_err(|error| error.to_string())?
    };
    Ok(statement.and_then(|statement| upsert_op_from_statement(namespace, &statement, metadata)))
}

/// Render the document from the generation that owns the committed statement.
pub fn space_statement_document(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::tables::scope::RowScope,
    keys: &dyn brain_metadata::EntityKeys,
    id: StatementId,
) -> Result<Option<brain_metadata::SpaceStatementDocument>, String> {
    use brain_metadata::tables::statement::{statement_from_metadata, OpenStatementRows};

    let table = rtxn
        .open_statement_rows()
        .map_err(|error| error.to_string())?;
    let Some(row) = table
        .get(&id.to_bytes())
        .map_err(|error| error.to_string())?
    else {
        return Ok(None);
    };
    let row = row.value();
    if !scope.owns(row.namespace_id, row.space_id_bytes) {
        return Ok(None);
    }
    let statement = statement_from_metadata(&row).ok_or("statement row could not be decoded")?;
    let Some((subject_name, object_text)) = brain_metadata::SpaceStatementDocument::project_text(
        statement.subject,
        Some(&statement.object),
        |entity| {
            brain_metadata::entity::ops::entity_rendered_name(rtxn, keys, entity)
                .map(|name| name.map(|name| name.canonical_name))
        },
        |entity| Ok(object_entity_name_for_index(rtxn, keys, entity)),
    )
    .map_err(|error| error.to_string())?
    else {
        return Ok(None);
    };
    let predicate = brain_metadata::schema::predicate::predicate_get(rtxn, statement.predicate)
        .map_err(|error| error.to_string())?
        .ok_or("statement predicate is missing")?;
    if matches!(statement.subject, SubjectRef::Memory(_))
        && predicate.namespace == "brain"
        && matches!(
            predicate.name.as_str(),
            brain_metadata::QUESTION_PREDICATE
                | brain_metadata::RELATION_DOCUMENT_PREDICATE
                | brain_metadata::OCCURRENCE_DOCUMENT_PREDICATE
        )
        && !brain_metadata::statement::has_no_withdrawal(&row)
    {
        return Ok(None);
    }
    Ok(Some(brain_metadata::SpaceStatementDocument {
        space: SpaceId::from(row.space_id_bytes),
        id,
        subject_name,
        predicate_id: u64::from(predicate.id.raw()),
        predicate_name: predicate.name,
        object_text,
        kind: statement.kind,
        confidence: statement.confidence,
        extracted_at_unix_ms: statement.extracted_at_unix_nanos / 1_000_000,
        session_id: row.session_id,
    }))
}

pub fn object_entity_name_for_index(
    rtxn: &redb::ReadTransaction,
    keys: &dyn brain_metadata::EntityKeys,
    id: brain_core::EntityId,
) -> Option<String> {
    brain_metadata::entity::ops::entity_rendered_name(rtxn, keys, id)
        .ok()
        .flatten()
        .map(|name| name.canonical_name)
}

/// Project a `StatementObject` to the text representation indexed
/// in a space's statement-text index:
///
/// - Entity → that entity's `canonical_name`; empty when it is unnamed
///   (nothing to index, as for a blob).
/// - Value(Text) → the literal string.
/// - Value(Integer / Float / Bool / UnixNanos) → stringified value.
/// - Value(Blob) → empty (not text-indexable).
/// - Memory / Statement → empty.
fn object_text_for_index(
    object: &StatementObject,
    rtxn: &redb::ReadTransaction,
    keys: &dyn brain_metadata::tables::entity_mention::EntityKeys,
) -> String {
    match object {
        StatementObject::Entity(id) => {
            object_entity_name_for_index(rtxn, keys, *id).unwrap_or_default()
        }
        StatementObject::Value(StatementValue::Text(s)) => s.clone(),
        StatementObject::Value(StatementValue::Integer(n)) => n.to_string(),
        StatementObject::Value(StatementValue::Float(f)) => f.to_string(),
        StatementObject::Value(StatementValue::Bool(b)) => b.to_string(),
        StatementObject::Value(StatementValue::UnixNanos(n)) => n.to_string(),
        StatementObject::Value(StatementValue::Blob(_)) => String::new(),
        StatementObject::Memory(_) | StatementObject::Statement(_) => String::new(),
    }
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
