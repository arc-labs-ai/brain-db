//! Memory text indexer worker.
//!
//! Hooks the ENCODE / FORGET post-commit pipelines into each space's own
//! memory-text index. An op is routed by the namespace in its memory id and
//! the space it names, so a memory's lexical document is only ever written to
//! its own space's index.

use redb::ReadableTable;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{MemoryId, MemoryKind, SpaceId};
use brain_index::{schema_payload_json, IndexHandle};
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::tables::memory_artifacts::MEMORY_ARTIFACTS_TABLE;
use brain_metadata::MetadataDb;
use brain_metadata::TextReader;
use brain_storage::{record_commit, timed_commit, CommitClass};
use flume::{bounded, Receiver, Sender};
use tantivy::index::SegmentId;
use tantivy::schema::Field;
use tantivy::{IndexWriter, TantivyDocument, TantivyError, Term};
use thiserror::Error;
#[cfg(target_os = "linux")]
use tracing::Instrument as _;
use tracing::{error, warn};

use super::{CommitPolicy, DEFAULT_QUEUE_CAPACITY};

/// Per-shard event consumed by the memory text indexer.
#[derive(Debug, Clone)]
pub enum MemoryTextOp {
    Upsert {
        id: MemoryId,
        text: String,
        /// The memory's HyPE questions, appended to the indexed body so the
        /// lexical lane matches a cue phrased as a question. Empty at encode
        /// time — HyPE generates them after the write acks and re-upserts.
        questions: Vec<String>,
        space: SpaceId,
        kind: MemoryKind,
        created_at_unix_ms: u64,
        /// Session/conversation scope tag indexed as a tantivy fast
        /// field so the read funnel can pre-filter on it.
        session: u64,
    },
    Forget {
        id: MemoryId,
        /// The space that owns the memory, and so the index its document is in.
        space: SpaceId,
        /// Hard forget: the caller demands the memory's plaintext be
        /// physically evicted from the on-disk segments, not merely
        /// tombstoned. Triggers an inline commit + force-merge of any
        /// segment carrying deletes so the term/stored text is gone,
        /// satisfying the hard-forget purge-immediacy invariant. Soft
        /// forget (`false`) only tombstones the doc, leaving it
        /// recoverable within the grace window.
        hard: bool,
    },
    /// Erase the space's memory-text index. Its writer is closed and its
    /// directory removed before the ack, so an erased space is no longer
    /// searchable and its plaintext is off the disk.
    ///
    /// The namespace is carried rather than derived: a `SpaceId` is a bare
    /// UUID that names no namespace.
    PurgeSpace {
        namespace: brain_core::NamespaceId,
        space: SpaceId,
        ack: flume::Sender<()>,
    },
}

/// The space whose index this op is written to. An `Upsert` and a `Forget`
/// carry the namespace inside the memory id; a space purge carries it
/// explicitly.
#[cfg(target_os = "linux")]
fn op_space(op: &MemoryTextOp) -> brain_index::SpaceAddress {
    match op {
        MemoryTextOp::Upsert { id, space, .. } | MemoryTextOp::Forget { id, space, .. } => {
            brain_index::SpaceAddress::new(id.namespace(), *space)
        }
        MemoryTextOp::PurgeSpace {
            namespace, space, ..
        } => brain_index::SpaceAddress::new(*namespace, *space),
    }
}

/// Foreground-side handle for `OpsContext` to enqueue indexer
/// work post-commit. Cloneable; shares the inner `flume::Sender`.
#[derive(Clone)]
pub struct MemoryTextDispatcher {
    tx: Sender<MemoryTextOp>,
}

impl MemoryTextDispatcher {
    /// Construct a dispatcher + receiver pair. The caller owns
    /// the receiver and feeds it to [`spawn_memory_text_indexer_local`].
    #[must_use]
    pub fn channel(capacity: usize) -> (Self, Receiver<MemoryTextOp>) {
        let (tx, rx) = bounded(capacity);
        (Self { tx }, rx)
    }

    /// Convenience for the default queue capacity.
    #[must_use]
    pub fn default_channel() -> (Self, Receiver<MemoryTextOp>) {
        Self::channel(DEFAULT_QUEUE_CAPACITY)
    }

    /// Enqueue `op` for the indexer. **Awaits** while the queue is full.
    /// Refused only once the indexer has stopped.
    pub async fn dispatch(&self, op: MemoryTextOp) -> Result<(), super::IndexerClosed> {
        self.tx
            .send_async(op)
            .await
            .map_err(|_| super::IndexerClosed)
    }
}

#[derive(Debug, Error)]
pub enum IndexerError {
    #[error("required field `{0}` missing from memory_text schema")]
    MissingField(&'static str),
    #[error("tantivy IndexWriter creation: {0}")]
    Writer(#[from] TantivyError),
}

#[derive(Debug, Error)]
pub enum ReindexError {
    #[error("metadata read transaction: {0}")]
    Transaction(#[from] redb::TransactionError),
    #[error("metadata table: {0}")]
    Table(#[from] redb::TableError),
    #[error("metadata storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("invalid memory kind: {0}")]
    InvalidKind(String),
    /// The memory's text is sealed under its subject's data key and could not
    /// be opened — or no key source is attached. Coarse (**I5**).
    #[error("memory text payload: {0}")]
    Payload(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReindexOutcome {
    Dispatched,
    MemoryAbsent,
    MemoryInactive,
    TextMissing,
}

/// Re-index a memory's lexical doc with its HyPE questions appended.
///
/// The questions are generated after the write acks, so the doc the
/// encode path indexed carries none. Reads the memory's own row and
/// text from metadata and re-upserts; a memory with no active row or
/// no text row is not indexed and the call is a no-op.
pub async fn reindex_with_questions(
    metadata: &MetadataDb,
    updates: &super::LexicalUpdates,
    id: MemoryId,
    questions: Vec<String>,
) -> Result<ReindexOutcome, ReindexError> {
    let document = match read_document(metadata, id, Some(questions))? {
        Ok(document) => document,
        Err(outcome) => return Ok(outcome),
    };
    updates
        .publish(document.into_change(), Some(metadata))
        .await;
    Ok(ReindexOutcome::Dispatched)
}

/// The memory's document as its records hold it now, with the HyPE questions
/// persisted in its write-artifact bundle. `None` when the memory has no active
/// row or no text.
pub fn memory_document(
    metadata: &MetadataDb,
    id: MemoryId,
) -> Result<Option<MemoryTextOp>, ReindexError> {
    Ok(read_document(metadata, id, None)?
        .ok()
        .map(MemoryDocument::into_op))
}

/// One memory's lexical document, read from its namespace's records.
struct MemoryDocument {
    id: MemoryId,
    text: String,
    questions: Vec<String>,
    space: SpaceId,
    kind: MemoryKind,
    created_at_unix_ms: u64,
    session: u64,
}

impl MemoryDocument {
    fn into_op(self) -> MemoryTextOp {
        MemoryTextOp::Upsert {
            id: self.id,
            text: self.text,
            questions: self.questions,
            space: self.space,
            kind: self.kind,
            created_at_unix_ms: self.created_at_unix_ms,
            session: self.session,
        }
    }

    fn into_change(self) -> super::LexicalChange {
        super::LexicalChange::MemoryWritten {
            id: self.id,
            space: self.space,
            text: self.text,
            questions: self.questions,
            kind: self.kind,
            created_at_unix_ms: self.created_at_unix_ms,
            session: self.session,
        }
    }
}

/// The memory's document, with `questions` when supplied and otherwise the
/// questions its write-artifact bundle holds. The outcome names why a memory
/// has no document.
fn read_document(
    metadata: &MetadataDb,
    id: MemoryId,
    questions: Option<Vec<String>>,
) -> Result<Result<MemoryDocument, ReindexOutcome>, ReindexError> {
    let rtxn = metadata.read_txn()?;
    let memories = rtxn.open_table(MEMORIES_TABLE)?;
    let key = id.to_be_bytes();
    let Some(meta_guard) = memories.get(&key)? else {
        return Ok(Err(ReindexOutcome::MemoryAbsent));
    };
    let meta = meta_guard.value();
    if !meta.is_active() {
        return Ok(Err(ReindexOutcome::MemoryInactive));
    }
    // The text is sealed under this memory's own subject, so the re-index
    // needs the key source. A text that exists and does not open refuses:
    // re-indexing an erased subject's memory as `TextMissing` would quietly
    // rebuild its lexical doc from nothing.
    let texts = TextReader::open(
        &rtxn,
        metadata.subject_keys(),
        brain_metadata::RowScope::from_bytes(meta.namespace_id, meta.space_id_bytes),
    )
    .map_err(|e| ReindexError::Payload(e.to_string()))?;
    let Some(text) = texts
        .get_string(id)
        .map_err(|e| ReindexError::Payload(e.to_string()))?
    else {
        return Ok(Err(ReindexOutcome::TextMissing));
    };
    let questions = match questions {
        Some(questions) => questions,
        None => persisted_questions(&rtxn, metadata, &meta, &key)?,
    };
    Ok(Ok(MemoryDocument {
        id,
        text,
        questions,
        space: SpaceId::from(meta.space_id_bytes),
        kind: kind_from_u64(u64::from(meta.kind))?,
        created_at_unix_ms: meta.created_at_unix_nanos / 1_000_000,
        session: meta.session_id,
    }))
}

/// The HyPE questions in the memory's write-artifact bundle; none when it has
/// no bundle.
fn persisted_questions(
    rtxn: &redb::ReadTransaction,
    metadata: &MetadataDb,
    meta: &brain_metadata::tables::memory::MemoryMetadata,
    key: &[u8; 16],
) -> Result<Vec<String>, ReindexError> {
    let artifacts = match rtxn.open_table(MEMORY_ARTIFACTS_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let Some(stored) = artifacts.get(key)? else {
        return Ok(Vec::new());
    };
    let bundle = brain_metadata::tables::memory_payload::open_of_row(
        metadata.subject_keys(),
        meta,
        brain_metadata::MemoryPayloadClass::Artifacts,
        &stored.value(),
    )
    .map_err(|e| ReindexError::Payload(e.to_string()))?;
    Ok(
        serde_json::from_slice::<brain_protocol::envelope::response::EncodeStageArtifact>(&bundle)
            .map_or_else(|_| Vec::new(), |artifact| artifact.hype_questions),
    )
}

/// Resolved schema fields, looked up once at worker construction
/// time so the hot path is allocation-free.
#[derive(Clone, Copy)]
struct MemoryFields {
    memory_id: Field,
    text: Field,
    kind: Field,
    created_at: Field,
    session: Field,
}

impl MemoryFields {
    fn resolve(handle: &IndexHandle) -> Result<Self, IndexerError> {
        let schema = handle.index.schema();
        let get = |name: &'static str| -> Result<Field, IndexerError> {
            schema
                .get_field(name)
                .map_err(|_| IndexerError::MissingField(name))
        };
        Ok(Self {
            memory_id: get("memory_id")?,
            text: get("text")?,
            kind: get("kind")?,
            created_at: get("created_at")?,
            session: get("session")?,
        })
    }
}

/// Spawn the drain loop using `glommio::spawn_local` and hand the
/// caller its [`glommio::Task`]. Server-side path.
///
/// The drain task runs inside the span that is current when this helper is called.
///
/// **The task must be awaited at shard teardown.** Detaching it loses
/// the final commit: a Glommio executor polls its main future to
/// completion and then drops whatever tasks are still pending, so an op
/// applied (or still queued) when the shard's main loop returned never
/// reaches `commit()`. That is observable — a hard FORGET purges the
/// redb `TEXTS` row in the
/// tombstone's own write txn, but its lexical delete rode this queue,
/// so the memory's text stayed on disk and keyword-searchable after a
/// graceful shutdown. Returning the handle is what lets
/// `shard_main_loop` wait for the commit instead of racing it.
#[cfg(target_os = "linux")]
pub fn spawn_memory_text_indexer_local(
    indexes: Arc<brain_index::LexicalIndexes>,
    rx: Receiver<MemoryTextOp>,
    policy: CommitPolicy,
    shutdown: Receiver<()>,
    control: Receiver<super::IndexerControl>,
) -> glommio::Task<()> {
    glommio::spawn_local(
        async move {
            run_memory_text_indexer(indexes, rx, policy, shutdown, control).await;
        }
        .in_current_span(),
    )
}

/// Run the space writer drain loop. The caller spawns this on the
/// current Glommio executor — production
/// goes through [`spawn_memory_text_indexer_local`] which detaches;
/// tests `glommio::spawn_local` it and `.await` the returned task.
#[cfg(target_os = "linux")]
pub async fn run_memory_text_indexer(
    indexes: Arc<brain_index::LexicalIndexes>,
    rx: Receiver<MemoryTextOp>,
    policy: CommitPolicy,
    shutdown: Receiver<()>,
    control: Receiver<super::IndexerControl>,
) {
    run_loop(
        super::SpaceWriters::new(indexes, brain_index::LexicalScope::MemoryText),
        rx,
        policy,
        shutdown,
        control,
    )
    .await;
}

/// Outcome of the per-iteration wait inside `run_loop`. Decouples
/// the Glommio-aware wait helper (`wait_next`) from the body.
enum NextOp<T> {
    /// Received an op from the dispatcher.
    Op(T),
    /// Sender side dropped — shard tearing down.
    Disconnected,
    /// Commit-interval deadline elapsed without any op arriving.
    DeadlineHit,
    /// Shard teardown asked this loop to flush and exit.
    ///
    /// Distinct from [`Disconnected`](Self::Disconnected): the op
    /// channel's senders live inside `OpsContext` and the writer, both
    /// reachable through `Arc`s the shard cannot reliably drop before it
    /// needs the final commit. Waiting for the channel to close would
    /// mean waiting on refcount discipline; an explicit signal does not.
    Shutdown,
    /// The shard's live-rebuild dance sent a control message (quiesce /
    /// resume). Handled between ops so the writer lock is released and
    /// reacquired at a batch boundary.
    Control(super::IndexerControl),
}

/// Wait for the next op or the commit deadline. Glommio-only — both
/// production (`spawn_*_local`) and tests (`run_in_glommio`) run
/// under Glommio, so there is no Tokio fallback. Mixing Tokio
/// primitives onto a Glommio thread panics looking for a Tokio
/// reactor (see `crates/brain-ops/src/test_support.rs`).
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
    // Either a signal or a dropped sender means "shard is going away";
    // both must flush rather than exit silently.
    let stop = async {
        let _ = shutdown.recv_async().await;
        NextOp::Shutdown
    };
    let ctrl = async {
        match control.recv_async().await {
            Ok(msg) => NextOp::Control(msg),
            // Control channel closed: the rebuild plane is gone. Not a
            // teardown signal on its own — keep serving ops; fall through
            // to a benign deadline so the select never resolves here.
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
    mut writers: super::SpaceWriters<MemoryFields>,
    rx: Receiver<MemoryTextOp>,
    policy: CommitPolicy,
    shutdown: Receiver<()>,
    control: Receiver<super::IndexerControl>,
) {
    let mut pending: HashMap<brain_index::SpaceAddress, Vec<MemoryTextOp>> = HashMap::new();
    let mut pending_total: usize = 0;
    let mut last_commit = Instant::now();

    loop {
        let deadline = last_commit + policy.interval;
        let remaining = deadline.saturating_duration_since(Instant::now());

        match wait_next(&rx, &shutdown, &control, remaining).await {
            NextOp::Op(MemoryTextOp::PurgeSpace {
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
                let urgent = matches!(op, MemoryTextOp::Forget { hard: true, .. });
                pending.entry(space).or_default().push(op);
                pending_total += 1;
                if urgent {
                    if !flush_space(&mut writers, &mut pending, &mut pending_total, space, true)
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
                // Teardown. Anything still sitting in the queue was
                // accepted from a caller that already got its ack, so
                // drain it before the final commit rather than dropping
                // it — a FORGET's lexical delete is typically the last
                // op enqueued and would otherwise be the one lost.
                while let Ok(op) = rx.try_recv() {
                    if let MemoryTextOp::PurgeSpace {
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
                last_commit = Instant::now();
            }
            NextOp::Control(super::IndexerControl::Quiesce { space, ack }) => {
                // The discarded batch is reconstructible because every op in
                // it was applied after its redb commit.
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

/// Erase a deleted space's memory-text index: its pending batch is dropped
/// (the rows it would index are gone), its writer is closed and its directory
/// removed.
#[cfg(target_os = "linux")]
async fn erase_space(
    writers: &mut super::SpaceWriters<MemoryFields>,
    pending: &mut HashMap<brain_index::SpaceAddress, Vec<MemoryTextOp>>,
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
    writers: &mut super::SpaceWriters<MemoryFields>,
    pending: &mut HashMap<brain_index::SpaceAddress, Vec<MemoryTextOp>>,
    pending_total: &mut usize,
    space: brain_index::SpaceAddress,
    purge_now: bool,
) -> bool {
    match pending.get(&space) {
        None => return true,
        Some(ops) if ops.is_empty() => return true,
        Some(_) => {}
    }

    let open = match writers
        .checkout(space, |handle| {
            MemoryFields::resolve(handle).map_err(|error| error.to_string())
        })
        .await
    {
        super::Checkout::Quiesced => return true,
        super::Checkout::NoPermit => {
            tracing::debug!(
                target: "brain_ops::text_indexer",
                namespace = space.namespace().raw(),
                space = %space.space().0,
                "memory text indexer writer permit unavailable; batch remains pending",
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
    let (mut open, ok) = flush_off_reactor(open, ops).await;
    if !ok {
        writers.discard(open);
        return false;
    }
    if purge_now {
        purge_merged_deletes(&mut open.writer).await;
    }
    writers.give_back(space, open);
    true
}

/// Flush every space that has pending ops. Returns `false` on the first
/// space whose commit failed twice.
#[cfg(target_os = "linux")]
async fn flush_all(
    writers: &mut super::SpaceWriters<MemoryFields>,
    pending: &mut HashMap<brain_index::SpaceAddress, Vec<MemoryTextOp>>,
    pending_total: &mut usize,
) -> bool {
    let spaces: Vec<_> = pending.keys().copied().collect();
    for space in spaces {
        if !flush_space(writers, pending, pending_total, space, false).await {
            return false;
        }
    }
    true
}

fn apply_op(
    writer: &mut IndexWriter,
    fields: &MemoryFields,
    op: &MemoryTextOp,
) -> Result<(), TantivyError> {
    let id = match op {
        MemoryTextOp::Upsert { id, .. } | MemoryTextOp::Forget { id, .. } => *id,
        // A space erase removes the space's whole index directory and never
        // rides a batch.
        MemoryTextOp::PurgeSpace { .. } => return Ok(()),
    };
    let id_bytes = memory_id_bytes(id);
    let term = Term::from_field_bytes(fields.memory_id, &id_bytes);
    writer.delete_term(term);

    if let MemoryTextOp::Upsert {
        text,
        questions,
        kind,
        created_at_unix_ms,
        session,
        ..
    } = op
    {
        let mut doc = TantivyDocument::default();
        doc.add_bytes(fields.memory_id, &id_bytes);
        let body = brain_index::expanded_memory_body(text, questions);
        doc.add_text(fields.text, &body);
        doc.add_u64(fields.kind, kind_to_u64(*kind));
        doc.add_u64(fields.created_at, *created_at_unix_ms);
        doc.add_u64(fields.session, *session);
        writer.add_document(doc)?;
    }
    Ok(())
}

fn memory_id_bytes(id: MemoryId) -> [u8; 16] {
    id.raw().to_be_bytes()
}

fn kind_to_u64(kind: MemoryKind) -> u64 {
    // Match the substrate's WAL / metadata encoding
    // (`brain-storage::wal::payload`, `brain-metadata::tables::memory`).
    match kind {
        MemoryKind::Episodic => 0,
        MemoryKind::Semantic => 1,
        MemoryKind::Consolidated => 2,
    }
}

fn kind_from_u64(kind: u64) -> Result<MemoryKind, ReindexError> {
    match kind {
        0 => Ok(MemoryKind::Episodic),
        1 => Ok(MemoryKind::Semantic),
        2 => Ok(MemoryKind::Consolidated),
        other => Err(ReindexError::InvalidKind(other.to_string())),
    }
}

/// Commit, retry once on failure, then escalate.
///
/// `PreparedCommit` is single-use; on retry we re-prepare. Adds /
/// deletes since the failed `commit()` remain in the
/// `IndexWriter` buffer per tantivy semantics.
///
/// Returns `Err(())` on the **second** failure, signalling that the caller
/// should terminate the drain loop. Text indexing is correctness, not
/// best-effort, so a dead indexer is shard-fatal. NOTE: a runtime supervisor
/// that observes this task's completion outside teardown and fail-stops the
/// shard is not yet wired (follow-up); today the dead loop is only noticed at
/// the next shutdown join or by a rebuild's control ack failing.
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
                "memory text indexer commit failed; retrying",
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
                        "memory text indexer commit failed twice; shard fatal",
                    );
                    Err(())
                }
            }
        }
    }
}

fn attempt_commit(writer: &mut IndexWriter) -> Result<(), TantivyError> {
    timed_commit(CommitClass::Lexical, || {
        let mut prepared = writer.prepare_commit()?;
        prepared.set_payload(&schema_payload_json());
        prepared.commit()?;
        Ok(())
    })
}

/// Physically evict deleted docs after a hard forget.
///
/// `delete_term` only tombstones the doc — its term postings and stored
/// text stay in the on-disk segment until an incidental merge, which may
/// never come (there is no scheduled force-merge elsewhere). Hard forget
/// promises immediate purge, so this:
///
/// 1. commits the pending delete (so it's reflected in segment metadata),
/// 2. force-merges every segment that now carries deletes — rewriting them
///    without the deleted docs' bytes,
/// 3. garbage-collects the superseded segment files off disk.
///
/// Best-effort past the commit: a merge/GC failure is logged, not fatal —
/// the delete itself is durable (the doc is gone from queries) and a later
/// merge still reclaims the bytes. Only a failed commit terminates the
/// drain loop (`Err(())`), matching [`commit_with_retry`].
/// Apply `ops` and group-commit, entirely off the shard's reactor thread.
/// Every `IndexWriter` call blocks on tantivy's own threads, and making those
/// calls inside the glommio executor stalls the whole shard.
#[cfg(target_os = "linux")]
async fn flush_off_reactor(
    open: super::OpenWriter<MemoryFields>,
    ops: Vec<MemoryTextOp>,
) -> (super::OpenWriter<MemoryFields>, bool) {
    glommio::executor()
        .spawn_blocking(move || {
            let mut open = open;
            for op in &ops {
                if let Err(err) = apply_op(&mut open.writer, &open.fields, op) {
                    warn!(
                        target: "brain_ops::text_indexer",
                        error = %err,
                        "memory text indexer write failed; skipping op",
                    );
                }
            }
            let ok = commit_with_retry(&mut open.writer, &open.commit_gen).is_ok();
            (open, ok)
        })
        .await
}

async fn purge_merged_deletes(writer: &mut IndexWriter) {
    let with_deletes: Vec<SegmentId> = match writer.index().searchable_segment_metas() {
        Ok(metas) => metas
            .iter()
            .filter(|m| m.num_deleted_docs() > 0)
            .map(tantivy::index::SegmentMeta::id)
            .collect(),
        Err(err) => {
            warn!(
                target: "brain_ops::text_indexer",
                error = %err,
                "hard forget: could not read segment metas for purge; bytes evicted on next merge",
            );
            return;
        }
    };

    if with_deletes.is_empty() {
        // No segment retained the deleted doc (e.g. it was added and
        // deleted before ever being committed to a segment) — nothing to
        // compact.
        return;
    }

    let merge_started = Instant::now();
    if let Err(err) = writer.merge(&with_deletes).await {
        warn!(
            target: "brain_ops::text_indexer",
            error = %err,
            "hard forget: force-merge failed; bytes evicted on next merge",
        );
        return;
    }

    record_commit(CommitClass::LexicalMerge, merge_started.elapsed());

    let gc_started = Instant::now();
    if let Err(err) = writer.garbage_collect_files().await {
        warn!(
            target: "brain_ops::text_indexer",
            error = %err,
            "hard forget: garbage collect failed; superseded segment files linger until next GC",
        );
    } else {
        record_commit(CommitClass::LexicalMerge, gc_started.elapsed());
    }
}

/// Convenience: hold both the dispatcher and the receiver until
/// the caller spawns the drain task. Used by `brain-server`'s
/// shard spawn path.
pub struct MemoryTextIndexerHandles {
    pub dispatcher: Arc<MemoryTextDispatcher>,
    pub receiver: Receiver<MemoryTextOp>,
}

impl MemoryTextIndexerHandles {
    #[must_use]
    pub fn with_default_capacity() -> Self {
        let (dispatcher, receiver) = MemoryTextDispatcher::default_channel();
        Self {
            dispatcher: Arc::new(dispatcher),
            receiver,
        }
    }
}

#[cfg(test)]
mod tests;
