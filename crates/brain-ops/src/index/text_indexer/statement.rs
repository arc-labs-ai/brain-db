//! Statement text indexer worker.
//!
//! Hooks the statement create / supersede / tombstone / retract
//! post-commit pipelines into each namespace's own `statements.tantivy/`
//! index. An op is routed to the namespace it names, so a statement's
//! lexical document is only ever written to its own tenant's index.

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
        /// The statement row's space — the lexical tenancy wall.
        space_id: [u8; 16],
        /// Per-utterance session id; 0 means the statement carries no session.
        session_id: u64,
    },
    Delete {
        /// The namespace whose index this statement's document belongs to,
        /// taken from the authenticated caller and never from the statement body.
        namespace: brain_core::NamespaceId,
        id: StatementId,
    },
    /// Erase every lexical document the space owns and acknowledge after
    /// deleted segments have been physically merged.
    PurgeSpace {
        /// The namespace that owns the space, carried rather than derived
        /// because a `SpaceId` names no namespace.
        namespace: brain_core::NamespaceId,
        space: SpaceId,
        ack: flume::Sender<()>,
    },
}

/// The namespace whose index this op is written to. Carried on every variant:
/// neither a statement id nor a space id names a namespace.
#[cfg(target_os = "linux")]
fn op_namespace(op: &StatementTextOp) -> brain_core::NamespaceId {
    match op {
        StatementTextOp::Upsert { namespace, .. }
        | StatementTextOp::Delete { namespace, .. }
        | StatementTextOp::PurgeSpace { namespace, .. } => *namespace,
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

    /// Enqueue `op` for the indexer. Awaits on backpressure.
    pub async fn dispatch(&self, op: StatementTextOp) {
        if self.tx.send_async(op).await.is_err() {
            warn!(
                target: "brain_ops::text_indexer",
                "statement text indexer receiver dropped; event discarded (shard shutting down)",
            );
        }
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
    space_id: Field,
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
            space_id: get("space_id")?,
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

/// Run the namespace writer drain loop. The caller spawns this on the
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
        super::NamespaceWriters::new(indexes, brain_index::LexicalScope::StatementText),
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
    mut writers: super::NamespaceWriters<StatementFields>,
    rx: Receiver<StatementTextOp>,
    policy: CommitPolicy,
    shutdown: Receiver<()>,
    control: Receiver<super::IndexerControl>,
) {
    let mut pending: HashMap<brain_core::NamespaceId, Vec<StatementTextOp>> = HashMap::new();
    let mut pending_total: usize = 0;
    let mut last_commit = Instant::now();

    loop {
        let deadline = last_commit + policy.interval;
        let remaining = deadline.saturating_duration_since(Instant::now());

        match wait_next(&rx, &shutdown, &control, remaining).await {
            NextOp::Op(op) => {
                let namespace = op_namespace(&op);
                let urgent = matches!(op, StatementTextOp::PurgeSpace { .. });
                pending.entry(namespace).or_default().push(op);
                pending_total += 1;
                if urgent {
                    if !flush_namespace(&mut writers, &mut pending, &mut pending_total, namespace)
                        .await
                    {
                        return;
                    }
                } else if pending_total >= policy.n_writes {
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
                    let namespace = op_namespace(&op);
                    pending.entry(namespace).or_default().push(op);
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
                last_commit = Instant::now();
            }
            NextOp::Control(super::IndexerControl::Quiesce { namespace, ack }) => {
                // The discarded batch is reconstructible because every op in
                // it was applied after its redb commit. See the matching arm
                // in [`super::memory`] for the rebuild guarantee.
                writers.quiesce(namespace);
                if let Some(ops) = pending.remove(&namespace) {
                    pending_total = pending_total.saturating_sub(ops.len());
                    // A `PurgeSpace` ack rides in the batch. Dropping it
                    // closes the channel, which is what tells the purge
                    // caller its acknowledgement will not come.
                    drop(ops);
                }
                let _ = ack.send_async(()).await;
            }
            NextOp::Control(super::IndexerControl::Resume { namespace, ack }) => {
                writers.resume(namespace);
                let _ = ack.send_async(()).await;
            }
        }
    }
}

/// Flush one namespace's batch. A space purge's acknowledgement is sent after
/// the commit, so callers only observe completion after the delete is durable.
#[cfg(target_os = "linux")]
async fn flush_namespace(
    writers: &mut super::NamespaceWriters<StatementFields>,
    pending: &mut HashMap<brain_core::NamespaceId, Vec<StatementTextOp>>,
    pending_total: &mut usize,
    namespace: brain_core::NamespaceId,
) -> bool {
    match pending.get(&namespace) {
        None => return true,
        Some(ops) if ops.is_empty() => return true,
        Some(_) => {}
    }

    let open = match writers.checkout(namespace, |handle| {
        StatementFields::resolve(handle).map_err(|error| error.to_string())
    }) {
        super::Checkout::Quiesced => return true,
        super::Checkout::NoPermit => {
            tracing::debug!(
                target: "brain_ops::text_indexer",
                namespace = namespace.raw(),
                "statement text indexer writer permit unavailable; batch remains pending",
            );
            return true;
        }
        super::Checkout::Failed(message) => {
            if let Some(ops) = pending.remove(&namespace) {
                *pending_total = pending_total.saturating_sub(ops.len());
            }
            error!(
                target: "brain_ops::text_indexer",
                namespace = namespace.raw(),
                error = %message,
                "namespace lexical index could not be written; batch dropped",
            );
            return true;
        }
        super::Checkout::Ready(open) => *open,
    };

    let ops = pending.remove(&namespace).unwrap_or_default();
    *pending_total = pending_total.saturating_sub(ops.len());
    let purge_acks: Vec<flume::Sender<()>> = ops
        .iter()
        .filter_map(|op| match op {
            StatementTextOp::PurgeSpace { ack, .. } => Some(ack.clone()),
            _ => None,
        })
        .collect();
    let (open, ok) = flush_off_reactor(open, ops).await;
    if !ok {
        writers.discard(open);
        return false;
    }
    for ack in purge_acks {
        let _ = ack.send(());
    }
    writers.give_back(namespace, open);
    true
}

/// Flush every namespace that has pending ops. Returns `false` on the first
/// namespace whose commit failed twice.
#[cfg(target_os = "linux")]
async fn flush_all(
    writers: &mut super::NamespaceWriters<StatementFields>,
    pending: &mut HashMap<brain_core::NamespaceId, Vec<StatementTextOp>>,
    pending_total: &mut usize,
) -> bool {
    let namespaces: Vec<_> = pending.keys().copied().collect();
    for namespace in namespaces {
        if !flush_namespace(writers, pending, pending_total, namespace).await {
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
) -> (super::OpenWriter<StatementFields>, bool) {
    glommio::executor()
        .spawn_blocking(move || {
            let mut open = open;
            for op in &ops {
                if let Err(err) = apply_op(&mut open.writer, &open.fields, op) {
                    warn!(
                        target: "brain_ops::text_indexer",
                        error = %err,
                        "statement text indexer write failed; skipping op",
                    );
                }
            }
            let ok = commit_with_retry(&mut open.writer, &open.commit_gen).is_ok();
            (open, ok)
        })
        .await
}

fn apply_op(
    writer: &mut IndexWriter,
    fields: &StatementFields,
    op: &StatementTextOp,
) -> Result<(), TantivyError> {
    let id = match op {
        StatementTextOp::Upsert { id, .. } | StatementTextOp::Delete { id, .. } => *id,
        // A space erase deletes by the space term, so every document the
        // space owns goes in one operation rather than one per statement.
        StatementTextOp::PurgeSpace { space, .. } => {
            writer.delete_term(Term::from_field_bytes(
                fields.space_id,
                &<[u8; 16]>::from(*space),
            ));
            return Ok(());
        }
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
        space_id,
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
        doc.add_bytes(fields.space_id, space_id);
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
    let space_id = {
        use brain_metadata::tables::statement::STATEMENTS_TABLE;
        let table = rtxn.open_table(STATEMENTS_TABLE).ok()?;
        let row = table.get(&statement.id.to_bytes()).ok()??;
        row.value().space_id_bytes
    };
    let session_id = {
        use brain_metadata::tables::statement::STATEMENTS_TABLE;
        let table = rtxn.open_table(STATEMENTS_TABLE).ok()?;
        let row = table.get(&statement.id.to_bytes()).ok()??;
        row.value().session_id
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
        space_id,
        session_id,
    })
}

/// Read a freshly-committed statement back from `metadata` and enqueue
/// its text-index upsert. Shared by the wire `STATEMENT_CREATE` handler
/// and the extractor apply path so both keep `statements.tantivy/` in
/// sync — neither builds the op inline.
///
/// The statement is re-read (not passed in) because callers only hold
/// the `StatementId` post-commit, and dispatching must happen *after*
/// the write txn commits (a rolled-back txn must never index a phantom
/// row). A vanished statement or missing metadata is logged and skipped
/// — text indexing is best-effort and never blocks the durable write. The
/// namespace comes from the authenticated caller and is forwarded unchanged.
pub async fn dispatch_statement_text_upsert(
    namespace: brain_core::NamespaceId,
    metadata: &brain_metadata::MetadataDb,
    dispatcher: &StatementTextDispatcher,
    id: StatementId,
) {
    let upsert_op = {
        let rtxn = match metadata.read_txn() {
            Ok(r) => r,
            Err(err) => {
                warn!(
                    target: "brain_ops::text_indexer",
                    error = %err,
                    "statement text indexer dispatch: read_txn failed",
                );
                return;
            }
        };
        let statement = match brain_metadata::statement::statement_get(&rtxn, id) {
            Ok(Some(s)) => s,
            Ok(None) => {
                warn!(
                    target: "brain_ops::text_indexer",
                    ?id,
                    "statement vanished between commit and indexer dispatch",
                );
                return;
            }
            Err(err) => {
                warn!(
                    target: "brain_ops::text_indexer",
                    error = %err,
                    "statement_get during text-indexer dispatch failed",
                );
                return;
            }
        };
        drop(rtxn);
        upsert_op_from_statement(namespace, &statement, metadata)
    };

    if let Some(op) = upsert_op {
        dispatcher.dispatch(op).await;
    } else {
        tracing::debug!(
            target: "brain_ops::text_indexer",
            ?id,
            "statement text indexer skip — Pending subject or missing metadata",
        );
    }
}

/// Project a `StatementObject` to the text representation indexed
/// in `statements.tantivy/`:
///
/// - Entity → that entity's `canonical_name`; empty when it is unnamed
///   (nothing to index, as for a blob).
/// - Value(Text) → the literal string.
/// - Value(Integer / Float / Bool / UnixNanos) → stringified value.
/// - Value(Blob) → empty (not text-indexable).
/// - Memory / Statement → empty (deferred to post-v1; would
///   require an additional read per indexer event).
fn object_text_for_index(
    object: &StatementObject,
    rtxn: &redb::ReadTransaction,
    keys: &dyn brain_metadata::tables::entity_mention::EntityKeys,
) -> String {
    match object {
        StatementObject::Entity(id) => brain_metadata::entity::ops::entity_get(rtxn, keys, *id)
            .ok()
            .flatten()
            .and_then(|e| e.canonical_name)
            .unwrap_or_default(),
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
