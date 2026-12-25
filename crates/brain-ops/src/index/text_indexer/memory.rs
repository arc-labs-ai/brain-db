//! Memory text indexer worker.
//!
//! Hooks the ENCODE / FORGET post-commit pipelines into each space's own
//! memory-text index. An op is routed by the namespace in its memory id and
//! the space it names, so a memory's lexical document is only ever written to
//! its own space's index.

use redb::ReadableTable;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{EntityId, MemoryId, MemoryKind, SessionId, SpaceId};
#[cfg(target_os = "linux")]
use brain_index::tantivy_shard::LexicalCoverage;
use brain_index::{LexicalGenerationIdentity, SpaceAddress};
use brain_metadata::entity::ops::{entity_identity_get, resolve_survivor, EntityOpError};
use brain_metadata::tables::entity_mention::{
    citation_key_of_by_memory, mentions_of_memory_bounds, EntityKeys, SubjectDataKeys,
    ENTITY_MENTIONS_BY_MEMORY_TABLE, ENTITY_MENTION_CITATIONS_TABLE,
};
use brain_metadata::tables::memory::MemoryMetadata;
use brain_metadata::{source_derived_texts, RowScope, TextReader};
use brain_storage::SpaceIdentity;
use flume::{bounded, Receiver, Sender};
use tantivy::index::SegmentId;
use tantivy::schema::Field;
use tantivy::{Index, IndexWriter, TantivyDocument, TantivyError, Term};
use thiserror::Error;
#[cfg(target_os = "linux")]
use tracing::Instrument as _;
use tracing::{error, warn};

#[cfg(target_os = "linux")]
use super::rebuild::{MemoryRepairAck, MemoryRepairRequest};
use super::{CommitPolicy, DEFAULT_QUEUE_CAPACITY};

#[cfg(target_os = "linux")]
mod coverage;
#[cfg(target_os = "linux")]
use coverage::{Admission, MemoryTextCoverage};

/// Per-shard event consumed by the memory text indexer.
#[derive(Debug, Clone)]
pub enum MemoryTextOp {
    Upsert {
        id: MemoryId,
        /// Utterance bytes for the lexical body.
        text: String,
        /// Source author for the separate speaker field.
        speaker: Option<String>,
        /// The memory's attachment descriptions, indexed with its text.
        described: Vec<String>,
        space: SpaceId,
        kind: MemoryKind,
        ingested_at: u64,
        /// Session/conversation scope tag indexed as a tantivy fast
        /// field so the read funnel can pre-filter on it.
        session: u64,
    },
    /// A complete source interval with its lexical effects in WAL order.
    ApplyBatch(MemoryLexicalBatch),
    Scoped(ScopedMemoryTextOp),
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
    /// Release a space's writer and unpublished batch before records retirement.
    CloseSpace {
        namespace: brain_core::NamespaceId,
        space: SpaceId,
        ack: flume::Sender<()>,
    },
}

#[derive(Debug, Clone)]
pub struct ScopedMemoryTextOp {
    identity: LexicalGenerationIdentity,
    op: Box<MemoryTextOp>,
}

impl MemoryTextOp {
    pub fn for_generation(self, identity: LexicalGenerationIdentity) -> Self {
        Self::Scoped(ScopedMemoryTextOp {
            identity,
            op: Box::new(self),
        })
    }

    #[cfg(target_os = "linux")]
    fn hard_delete(&self) -> bool {
        match self {
            Self::Forget { hard, .. } => *hard,
            Self::ApplyBatch(batch) => batch.has_hard_delete(),
            Self::Scoped(scoped) => scoped.op.hard_delete(),
            _ => false,
        }
    }

    #[cfg(target_os = "linux")]
    fn stamped_batch(&self) -> Option<&MemoryLexicalBatch> {
        match self {
            Self::ApplyBatch(batch) => Some(batch),
            Self::Scoped(scoped) => scoped.op.stamped_batch(),
            _ => None,
        }
    }

    #[cfg(target_os = "linux")]
    fn empty_batch_mut(&mut self) -> Option<&mut MemoryLexicalBatch> {
        match self {
            Self::ApplyBatch(batch) if batch.deltas.is_empty() => Some(batch),
            Self::Scoped(scoped) => {
                let identity = scoped.identity;
                scoped
                    .op
                    .empty_batch_mut()
                    .filter(|batch| batch.identity == identity)
            }
            _ => None,
        }
    }

    #[cfg(target_os = "linux")]
    fn generation(&self) -> Option<LexicalGenerationIdentity> {
        match self {
            Self::Scoped(scoped) => Some(scoped.identity),
            Self::ApplyBatch(batch) => Some(batch.identity),
            _ => None,
        }
    }

    #[cfg(target_os = "linux")]
    fn admit(self, identity: LexicalGenerationIdentity) -> Option<Self> {
        match self {
            Self::Scoped(scoped) if scoped.identity == identity => scoped.op.admit(identity),
            Self::Scoped(_) => None,
            Self::ApplyBatch(batch) if batch.identity != identity => None,
            op => Some(op),
        }
    }
}

const MAX_BATCH_DELTAS: usize = 128;
const MAX_BATCH_TEXT_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct MemoryLexicalBatch {
    space: SpaceAddress,
    identity: LexicalGenerationIdentity,
    previous: u64,
    through: u64,
    deltas: Vec<MemoryLexicalDelta>,
}

#[derive(Debug, Clone)]
pub struct MemoryLexicalDelta {
    lsn: u64,
    change: MemoryLexicalChange,
}

#[derive(Debug, Clone)]
enum MemoryLexicalChange {
    Upsert(MemoryDocument),
    Delete { id: MemoryId, hard: bool },
}

impl MemoryLexicalDelta {
    #[must_use]
    pub fn upsert(lsn: u64, document: MemoryDocument) -> Self {
        Self {
            lsn,
            change: MemoryLexicalChange::Upsert(document),
        }
    }

    #[must_use]
    pub const fn delete(lsn: u64, id: MemoryId, hard: bool) -> Self {
        Self {
            lsn,
            change: MemoryLexicalChange::Delete { id, hard },
        }
    }
}

#[derive(Debug, Error)]
pub enum MemoryLexicalBatchError {
    #[error("memory lexical batch crosses its generation scope")]
    Scope,
    #[error("memory lexical deltas must be ordered within a nonempty WAL interval")]
    Order,
    #[error("memory lexical batch exceeds its delta or text budget")]
    Limit,
}

impl MemoryLexicalBatch {
    /// The producer attests that the deltas cover every lexical effect in `(previous, through]`.
    pub fn new(
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        previous: u64,
        through: u64,
        deltas: Vec<MemoryLexicalDelta>,
    ) -> Result<Self, MemoryLexicalBatchError> {
        if identity.space() != space.space().0.as_bytes() {
            return Err(MemoryLexicalBatchError::Scope);
        }
        if through <= previous {
            return Err(MemoryLexicalBatchError::Order);
        }
        if deltas.len() > MAX_BATCH_DELTAS {
            return Err(MemoryLexicalBatchError::Limit);
        }
        let mut last = previous;
        let mut bytes = 0usize;
        for delta in &deltas {
            if delta.lsn <= previous || delta.lsn < last || delta.lsn > through {
                return Err(MemoryLexicalBatchError::Order);
            }
            last = delta.lsn;
            match &delta.change {
                MemoryLexicalChange::Upsert(document) => {
                    if document.address() != space {
                        return Err(MemoryLexicalBatchError::Scope);
                    }
                    bytes = bytes.saturating_add(document.text_bytes());
                }
                MemoryLexicalChange::Delete { id, .. } if id.namespace() != space.namespace() => {
                    return Err(MemoryLexicalBatchError::Scope);
                }
                MemoryLexicalChange::Delete { .. } => {}
            }
        }
        if bytes > MAX_BATCH_TEXT_BYTES {
            return Err(MemoryLexicalBatchError::Limit);
        }
        Ok(Self {
            space,
            identity,
            previous,
            through,
            deltas,
        })
    }

    /// Each memory the batch changes, in commit order, with the document it
    /// leaves; a removed memory leaves none.
    pub fn changed(&self) -> impl Iterator<Item = (MemoryId, Option<&MemoryDocument>)> {
        self.deltas.iter().map(|delta| match &delta.change {
            MemoryLexicalChange::Upsert(document) => (document.id, Some(document)),
            MemoryLexicalChange::Delete { id, .. } => (*id, None),
        })
    }

    #[cfg(target_os = "linux")]
    fn has_hard_delete(&self) -> bool {
        self.deltas
            .iter()
            .any(|delta| matches!(delta.change, MemoryLexicalChange::Delete { hard: true, .. }))
    }

    #[cfg(target_os = "linux")]
    fn extend_empty_interval(&mut self, next: &Self) -> bool {
        if self.identity != next.identity
            || self.space != next.space
            || !(self.previous..=self.through).contains(&next.previous)
        {
            return false;
        }
        self.through = self.through.max(next.through);
        true
    }
}

/// The space whose index this op is written to. An `Upsert` and a `Forget`
/// carry the namespace inside the memory id; a space purge carries it
/// explicitly.
#[cfg(target_os = "linux")]
fn op_space(op: &MemoryTextOp) -> brain_index::SpaceAddress {
    match op {
        MemoryTextOp::Upsert { id, space, .. } | MemoryTextOp::Forget { id, space, .. } => {
            SpaceAddress::new(id.namespace(), *space)
        }
        MemoryTextOp::Scoped(scoped) => op_space(&scoped.op),
        MemoryTextOp::ApplyBatch(batch) => batch.space,
        MemoryTextOp::CloseSpace {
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
    #[error("memory identity is inconsistent with its scoped record")]
    MemoryScope,
    /// Text and source context require the memory's scoped payload key.
    #[error("memory payload: {0}")]
    Payload(#[from] brain_metadata::tables::memory_payload::MemoryPayloadError),
    #[error("memory entity binding: {0}")]
    Entity(#[from] EntityOpError),
    #[error("memory entity binding is inconsistent with its scoped record")]
    EntityScope,
    #[error("memory entity bindings exceed the projection budget")]
    EntityLimit,
    #[error("memory derived texts: {0}")]
    Derived(#[from] brain_metadata::SpaceDerivationError),
}

/// Normalize the literal and exact speaker filters with the persisted index's
/// analyzers. An omitted literal leaves semantic recall's query unchanged.
pub fn memory_candidate_query(
    literal: Option<&str>,
    speaker: Option<&str>,
    entity: Option<brain_core::EntityId>,
) -> Result<
    brain_metadata::tables::lexical_postings::MemoryCandidateQuery,
    brain_metadata::tables::lexical_postings::MemoryCandidateQueryError,
> {
    use brain_index::tantivy_shard::{
        normalize_speaker_name, tokenizer::lexical_query_terms, MAX_SPEAKER_BYTES,
    };
    use brain_metadata::tables::lexical_postings::{
        MemoryCandidateQuery, MemoryCandidateQueryError,
    };

    if literal.is_some_and(|text| text.len() > brain_planner::MAX_TEXT_BYTES) {
        return Err(MemoryCandidateQueryError::LiteralTooLong);
    }
    let speaker = speaker.map(normalize_speaker_name);
    if speaker
        .as_ref()
        .is_some_and(|name| name.len() > MAX_SPEAKER_BYTES)
    {
        return Err(MemoryCandidateQueryError::InvalidSpeaker);
    }
    let literal = literal.map(|text| (lexical_query_terms(text), normalize_speaker_name(text)));
    MemoryCandidateQuery::new(literal, speaker, entity)
}

/// One memory's lexical document, read from its namespace's records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryDocument {
    id: MemoryId,
    text: String,
    speaker: Option<String>,
    /// What the memory's attachments are described as; part of what the
    /// memory says, so searched with its text.
    described: Vec<String>,
    /// What the memory's derivation states about it beyond its own words:
    /// its answered questions and the classes and relation words of its live
    /// facts.
    derived: Vec<String>,
    space: SpaceId,
    kind: MemoryKind,
    ingested_at: u64,
    session: SessionId,
    record_time_ns: Option<u64>,
    entities: Vec<EntityId>,
}

impl MemoryDocument {
    #[must_use]
    pub fn id(&self) -> MemoryId {
        self.id
    }

    /// What the memory's derivation states about it beyond its own words.
    #[must_use]
    pub fn derived(&self) -> &[String] {
        &self.derived
    }

    fn address(&self) -> SpaceAddress {
        SpaceAddress::new(self.id.namespace(), self.space)
    }

    fn text_bytes(&self) -> usize {
        self.described.iter().chain(&self.derived).fold(
            self.text
                .len()
                .saturating_add(self.speaker.as_ref().map_or(0, String::len)),
            |total, addition| total.saturating_add(addition.len()).saturating_add(1),
        )
    }

    /// Project an admitted row, its derived texts and its live entity
    /// bindings from one records snapshot of the generation `identity`.
    pub fn from_records(
        identity: SpaceIdentity,
        txn: &redb::ReadTransaction,
        texts: &TextReader<'_>,
        keys: Option<&dyn SubjectDataKeys>,
        entity_keys: Option<&dyn EntityKeys>,
        meta: &MemoryMetadata,
    ) -> Result<Option<Self>, ReindexError> {
        if !meta.is_active() {
            return Ok(None);
        }
        if meta.memory_id().namespace().raw() != meta.namespace_id {
            return Err(ReindexError::MemoryScope);
        }
        let Some(text) = texts.get_string_of_row(meta)? else {
            return Ok(None);
        };
        let source_context = meta.open_source_context(keys, &text)?;
        let speaker = source_context
            .as_ref()
            .and_then(|source| source.creator())
            .map(|speaker| speaker.name().to_owned());
        let described = source_context
            .as_ref()
            .map(|source| source.described_attachments().map(str::to_owned).collect())
            .unwrap_or_default();
        let derived = match keys {
            Some(keys) => source_derived_texts(
                txn,
                identity,
                RowScope::from_bytes(meta.namespace_id, meta.space_id_bytes),
                keys,
                meta.memory_id(),
            )?
            .into_texts(),
            None => Vec::new(),
        };
        Ok(Some(Self {
            id: meta.memory_id(),
            text,
            speaker,
            described,
            derived,
            space: SpaceId::from(meta.space_id_bytes),
            kind: kind_from_u64(u64::from(meta.kind))?,
            ingested_at: meta.ingested_at,
            session: SessionId(meta.session_id),
            record_time_ns: Some(meta.ingested_at),
            entities: memory_entities(txn, meta, entity_keys)?,
        }))
    }
}

fn memory_entities(
    txn: &redb::ReadTransaction,
    meta: &MemoryMetadata,
    keys: Option<&dyn EntityKeys>,
) -> Result<Vec<EntityId>, ReindexError> {
    const MAX_BINDING_VISITS: usize = 1024;
    let scope = RowScope::from_bytes(meta.namespace_id, meta.space_id_bytes);
    let (first, last) = mentions_of_memory_bounds(scope, meta.memory_id());
    let mentions = txn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
    let citations = txn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
    let mut entities = Vec::new();
    let mut last_live_entity = None;
    for (visit, entry) in mentions.range(first..=last)?.enumerate() {
        if visit == MAX_BINDING_VISITS {
            return Err(ReindexError::EntityLimit);
        }
        let (key, _) = entry?;
        let key = key.value();
        let id = EntityId::from(key.3);
        if last_live_entity == Some(id) {
            continue;
        }
        let citation_key = citation_key_of_by_memory(key);
        let citation = citations
            .get(citation_key)?
            .ok_or(ReindexError::EntityScope)?
            .value();
        if citation.key() != citation_key {
            return Err(ReindexError::EntityScope);
        }
        if citation.is_archived() {
            continue;
        }
        let row = entity_identity_get(txn, id)?.ok_or(ReindexError::EntityScope)?;
        if row.scope() != scope || row.entity_id() != id {
            return Err(ReindexError::EntityScope);
        }
        last_live_entity = Some(id);
        if row.merged_into().is_some() {
            let keys = keys.ok_or(ReindexError::EntityScope)?;
            match resolve_survivor(txn, keys, id) {
                Ok(survivor) => {
                    let row =
                        entity_identity_get(txn, survivor)?.ok_or(ReindexError::EntityScope)?;
                    if row.scope() != scope || row.entity_id() != survivor {
                        return Err(ReindexError::EntityScope);
                    }
                    entities.push(survivor);
                }
                Err(EntityOpError::Tombstoned(_)) => {}
                Err(error) => return Err(error.into()),
            }
        } else if !row.is_tombstoned() {
            entities.push(id);
        }
    }
    entities.sort_unstable();
    entities.dedup();
    Ok(entities)
}

/// Resolved schema fields, looked up once at worker construction
/// time so the hot path is allocation-free.
#[derive(Clone, Copy)]
pub struct MemoryDocumentFields {
    memory_id: Field,
    text: Field,
    speaker: Field,
    kind: Field,
    ingested_at: Field,
    session: Field,
    record_time: Field,
    entity: Field,
}

impl MemoryDocumentFields {
    pub fn resolve(index: &Index) -> Result<Self, IndexerError> {
        let schema = index.schema();
        let get = |name: &'static str| -> Result<Field, IndexerError> {
            schema
                .get_field(name)
                .map_err(|_| IndexerError::MissingField(name))
        };
        Ok(Self {
            memory_id: get("memory_id")?,
            text: get("text")?,
            speaker: get("speaker")?,
            kind: get("kind")?,
            ingested_at: get("ingested_at")?,
            session: get("session")?,
            record_time: get("record_time_ns")?,
            entity: get("entity_id")?,
        })
    }

    pub fn document(&self, memory: &MemoryDocument) -> TantivyDocument {
        let mut doc = TantivyDocument::default();
        doc.add_bytes(self.memory_id, &memory.id.to_be_bytes());
        let body =
            brain_index::expanded_memory_body(&memory.text, &memory.described, &memory.derived);
        doc.add_text(self.text, body);
        if let Some(speaker) = &memory.speaker {
            let speaker = brain_index::tantivy_shard::normalize_speaker_name(speaker);
            if !speaker.is_empty() {
                doc.add_text(self.speaker, speaker);
            }
        }
        doc.add_u64(self.kind, kind_to_u64(memory.kind));
        doc.add_u64(self.ingested_at, memory.ingested_at);
        doc.add_u64(self.session, memory.session.raw());
        if let Some(time) = memory.record_time_ns {
            doc.add_u64(self.record_time, time);
        }
        for entity in &memory.entities {
            doc.add_bytes(self.entity, &entity.to_bytes());
        }
        doc
    }
}

#[cfg(target_os = "linux")]
struct MemoryWriterFields {
    document: MemoryDocumentFields,
    handle: brain_index::IndexHandle,
}

/// The first deferred-checkout retry delay: one millisecond, the resolution
/// of the indexer's timers, so the first retry comes at the first instant the
/// schedule can name. Delays double from it, which keeps a retry's lag behind
/// a returned writer no longer than the time already waited plus this first
/// step, at the cost of one failed attempt per doubling up to the cap.
#[cfg(target_os = "linux")]
const CHECKOUT_RETRY_BASE: Duration = Duration::from_millis(1);

/// The deferred-checkout retry schedule a writer pool implies: delays double
/// from [`CHECKOUT_RETRY_BASE`] up to the pool's release bound, and a transient
/// checkout failure is retried for one shutdown retry window before the
/// space requires a rebuild.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CheckoutSchedule {
    cap: Duration,
    window: Duration,
}

#[cfg(target_os = "linux")]
impl CheckoutSchedule {
    fn for_pool(writers: &brain_index::WriterPermits) -> Self {
        Self {
            cap: super::checkout_retry_cap(writers).max(CHECKOUT_RETRY_BASE),
            window: super::shutdown_retry_window(writers),
        }
    }

    /// The delay before retry number `attempt`, counted from zero.
    fn delay(self, attempt: u32) -> Duration {
        CHECKOUT_RETRY_BASE
            .saturating_mul(2_u32.saturating_pow(attempt))
            .min(self.cap)
    }
}

#[cfg(target_os = "linux")]
#[derive(Default)]
enum PendingCheckout {
    #[default]
    Ready,
    Retry {
        attempts: u32,
        at: Instant,
        /// When the first transient checkout failure of this run was seen;
        /// `None` while the batch has only waited for a free writer.
        failing_since: Option<Instant>,
    },
    RebuildRequired(RepairBackoff),
    Repairing,
}

#[cfg(target_os = "linux")]
impl PendingCheckout {
    /// No writer was free. The request to release one is out, so the batch
    /// waits for it on the doubling schedule and never requires a rebuild
    /// for want of a writer.
    fn defer_for_permit(&mut self, schedule: CheckoutSchedule) {
        let (attempts, failing_since) = match self {
            Self::Retry {
                attempts,
                failing_since,
                ..
            } => (*attempts, *failing_since),
            _ => (0, None),
        };
        *self = Self::Retry {
            attempts: attempts.saturating_add(1),
            at: Instant::now() + schedule.delay(attempts),
            failing_since,
        };
    }

    fn retry_at(&self, can_request_repair: bool) -> Option<Instant> {
        match self {
            Self::Retry { at, .. } => Some(*at),
            Self::RebuildRequired(repair) if can_request_repair => Some(repair.at),
            _ => None,
        }
    }

    fn ready(&self) -> bool {
        match self {
            Self::Ready => true,
            Self::Retry { at, .. } => Instant::now() >= *at,
            Self::RebuildRequired(_) | Self::Repairing => false,
        }
    }

    fn failed(
        &mut self,
        space: SpaceAddress,
        head: Option<&MemoryLexicalBatch>,
        error: super::writers::CheckoutError,
        schedule: CheckoutSchedule,
    ) {
        use super::writers::CheckoutError;

        let now = Instant::now();
        let (attempts, failing_since) = match self {
            Self::Retry {
                attempts,
                failing_since,
                ..
            } => (*attempts, failing_since.unwrap_or(now)),
            _ => (0, now),
        };
        let transient = matches!(
            error,
            CheckoutError::CustodyUnavailable(_) | CheckoutError::Withdrawn(_)
        );
        if transient && now.saturating_duration_since(failing_since) < schedule.window {
            let delay = schedule.delay(attempts);
            let delay_ms = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX);
            *self = Self::Retry {
                attempts: attempts.saturating_add(1),
                at: now + delay,
                failing_since: Some(failing_since),
            };
            tracing::debug!(
                target: "brain_ops::text_indexer",
                namespace = space.namespace().raw(),
                space = %space.space().0,
                previous_wal_lsn = head.map(|batch| batch.previous),
                through_wal_lsn = head.map(|batch| batch.through),
                retry_in_ms = delay_ms,
                %error,
                "memory text writer checkout deferred",
            );
        } else {
            *self = Self::RebuildRequired(RepairBackoff::new());
            warn!(
                target: "brain_ops::text_indexer",
                namespace = space.namespace().raw(),
                space = %space.space().0,
                previous_wal_lsn = head.map(|batch| batch.previous),
                through_wal_lsn = head.map(|batch| batch.through),
                retries = attempts,
                %error,
                "memory text projection requires a keyed rebuild",
            );
        }
    }
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
struct RepairBackoff {
    at: Instant,
    delay: Duration,
}

#[cfg(target_os = "linux")]
impl RepairBackoff {
    fn new() -> Self {
        Self {
            at: Instant::now(),
            delay: Duration::from_millis(100),
        }
    }

    fn retry(self) -> Self {
        Self {
            at: Instant::now() + self.delay,
            delay: (self.delay * 2).min(Duration::from_secs(5)),
        }
    }
}

#[cfg(target_os = "linux")]
#[derive(Default)]
struct PendingSpace {
    ops: Vec<MemoryTextOp>,
    checkout: PendingCheckout,
}

#[cfg(target_os = "linux")]
impl PendingSpace {
    /// Retain each contiguous empty prefix as proof for a later authenticated commit.
    fn consume_empty_prefix(&mut self) -> (usize, usize) {
        let mut proofs = 0;
        let mut scanned = 0;
        while scanned < self.ops.len() {
            let (prefix, rest) = self.ops.split_at_mut(scanned);
            let op = &mut rest[0];
            if !op
                .stamped_batch()
                .is_some_and(|batch| batch.deltas.is_empty())
            {
                break;
            }
            let extended = prefix[..proofs]
                .last_mut()
                .and_then(MemoryTextOp::empty_batch_mut)
                .zip(op.empty_batch_mut())
                .is_some_and(|(prefix, next)| prefix.extend_empty_interval(next));
            if !extended {
                self.ops.swap(proofs, scanned);
                proofs += 1;
            }
            scanned += 1;
        }
        let released = scanned - proofs;
        if released != 0 {
            self.ops.drain(proofs..scanned);
            self.ops.shrink_to(self.ops.len().next_power_of_two());
        }
        (proofs, released)
    }
}

#[cfg(target_os = "linux")]
struct RepairFlight {
    space: SpaceAddress,
    identity: LexicalGenerationIdentity,
    covered_prefix_len: usize,
    backoff: RepairBackoff,
    ack: Receiver<MemoryRepairAck>,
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
    repair: Sender<MemoryRepairRequest>,
) -> glommio::Task<()> {
    glommio::spawn_local(
        async move {
            run_loop(
                super::SpaceWriters::new(indexes, brain_index::LexicalScope::MemoryText),
                rx,
                policy,
                shutdown,
                control,
                Some(repair),
            )
            .await;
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
        None,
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
    #[cfg(target_os = "linux")]
    Repair(MemoryRepairAck),
}

/// Wait for the next op or the commit deadline. Glommio-only — both
/// production (`spawn_*_local`) and tests (`run_in_glommio`) run
/// under Glommio, so there is no Tokio fallback. Mixing Tokio
/// primitives onto a Glommio thread panics looking for a Tokio
/// reactor (see `crates/brain-ops/src/test_support.rs`).
#[cfg(target_os = "linux")]
async fn wait_next<T: 'static>(
    rx: Option<&Receiver<T>>,
    shutdown: &Receiver<()>,
    control: &Receiver<super::IndexerControl>,
    repair: Option<&Receiver<MemoryRepairAck>>,
    remaining: Duration,
) -> NextOp<T> {
    use futures_lite::FutureExt;
    let recv = async {
        let Some(rx) = rx else {
            return std::future::pending().await;
        };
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
    let repair = async {
        let Some(repair) = repair else {
            return std::future::pending().await;
        };
        NextOp::Repair(repair.recv_async().await.unwrap_or(MemoryRepairAck::Retry))
    };
    stop.or(ctrl).or(repair).or(timer).or(recv).await
}

#[cfg(target_os = "linux")]
async fn run_loop(
    mut writers: super::SpaceWriters<MemoryWriterFields>,
    rx: Receiver<MemoryTextOp>,
    policy: CommitPolicy,
    shutdown: Receiver<()>,
    control: Receiver<super::IndexerControl>,
    repair: Option<Sender<MemoryRepairRequest>>,
) {
    let mut pending: HashMap<SpaceAddress, PendingSpace> = HashMap::new();
    // A retained empty proof and its following document change can share a batch.
    let capacity = rx.capacity().unwrap_or(DEFAULT_QUEUE_CAPACITY).max(2);
    let mut pending_total: usize = 0;
    let mut writes_since_flush = 0;
    let mut last_commit = Instant::now();
    let mut next_retry: Option<Instant> = None;
    let mut repair_flight: Option<RepairFlight> = None;

    loop {
        let repair_sender = repair
            .as_ref()
            .filter(|sender| repair_flight.is_none() && !sender.is_disconnected());
        let deadline = last_commit + policy.interval;
        let deadline = next_retry.map_or(deadline, |at| deadline.min(at));
        let remaining = deadline.saturating_duration_since(Instant::now());

        let next = if rx.is_disconnected() {
            NextOp::Disconnected
        } else {
            let recv = (pending_total < capacity).then_some(&rx);
            let ack = repair_flight.as_ref().map(|flight| &flight.ack);
            wait_next(recv, &shutdown, &control, ack, remaining).await
        };
        match next {
            NextOp::Op(MemoryTextOp::CloseSpace {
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
                let urgent = op.hard_delete();
                pending.entry(space).or_default().ops.push(op);
                pending_total += 1;
                writes_since_flush += 1;
                if urgent {
                    if !flush_space(
                        &mut writers,
                        &mut pending,
                        &mut pending_total,
                        space,
                        FlushMoment::Running,
                    )
                    .await
                    {
                        return;
                    }
                    if let Some(at) = pending
                        .get(&space)
                        .and_then(|batch| batch.checkout.retry_at(repair_sender.is_some()))
                    {
                        next_retry = Some(next_retry.map_or(at, |next| next.min(at)));
                    }
                } else if writes_since_flush >= policy.n_writes || pending_total == capacity {
                    if !flush_all(
                        &mut writers,
                        &mut pending,
                        &mut pending_total,
                        FlushMoment::Running,
                    )
                    .await
                    {
                        return;
                    }
                    next_retry = next_pending_retry(&pending, repair_sender.is_some());
                    writes_since_flush = 0;
                    last_commit = Instant::now();
                }
            }
            NextOp::Disconnected | NextOp::Shutdown => {
                let retry_until =
                    Instant::now() + super::shutdown_retry_window(writers.indexes().writers());
                if let Some(flight) = repair_flight.take() {
                    let ack = flight.ack.try_recv().unwrap_or(MemoryRepairAck::Retry);
                    settle_repair(&mut pending, &mut pending_total, flight, ack);
                }
                // Teardown. Anything still sitting in the queue was
                // accepted from a caller that already got its ack, so
                // drain it before the final commit rather than dropping
                // it — a FORGET's lexical delete is typically the last
                // op enqueued and would otherwise be the one lost.
                for op in (0..rx.len()).map_while(|_| rx.try_recv().ok()) {
                    if let MemoryTextOp::CloseSpace {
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
                    pending.entry(space).or_default().ops.push(op);
                    pending_total += 1;
                }
                loop {
                    if !flush_all(
                        &mut writers,
                        &mut pending,
                        &mut pending_total,
                        FlushMoment::Final,
                    )
                    .await
                    {
                        break;
                    }
                    let Some(at) =
                        next_pending_retry(&pending, false).filter(|at| *at <= retry_until)
                    else {
                        break;
                    };
                    glommio::timer::sleep(at.saturating_duration_since(Instant::now())).await;
                    if Instant::now() >= retry_until {
                        break;
                    }
                }
                let mut awaiting_rebuild = 0;
                let mut publications = pending_total;
                for (space, batch) in &pending {
                    tracing::debug!(
                        target: "brain_ops::text_indexer",
                        namespace = space.namespace().raw(),
                        space = %space.space().0,
                        pending = batch.ops.len(),
                        "memory text space has uncommitted publications at shutdown",
                    );
                    if matches!(
                        batch.checkout,
                        PendingCheckout::RebuildRequired(_) | PendingCheckout::Repairing
                    ) {
                        awaiting_rebuild += 1;
                        publications -= batch.ops.len();
                    }
                }
                if publications > 0 || awaiting_rebuild > 0 {
                    warn!(
                        target: "brain_ops::text_indexer",
                        pending = publications,
                        spaces = pending.len(),
                        awaiting_rebuild,
                        "memory text publications remain uncommitted at shutdown",
                    );
                }
                return;
            }
            NextOp::DeadlineHit => {
                if pending_total > 0
                    && !flush_all(
                        &mut writers,
                        &mut pending,
                        &mut pending_total,
                        FlushMoment::Running,
                    )
                    .await
                {
                    return;
                }
                writers.release_idle();
                if let Some(sender) = repair_sender {
                    repair_flight =
                        request_repair(writers.indexes(), &mut pending, &mut pending_total, sender)
                            .await;
                }
                let can_request_repair = repair_flight.is_none()
                    && repair_sender.is_some_and(|sender| !sender.is_disconnected());
                next_retry = next_pending_retry(&pending, can_request_repair);
                writes_since_flush = 0;
                last_commit = Instant::now();
            }
            NextOp::Control(super::IndexerControl::Quiesce { space, ack }) => {
                // Stamped batches survive the swap and replay only past its committed frontier.
                writers.quiesce(space);
                if let Some(batch) = pending
                    .get_mut(&space)
                    .filter(|batch| !matches!(batch.checkout, PendingCheckout::Repairing))
                {
                    let len = batch.ops.len();
                    batch.ops.retain(|op| op.stamped_batch().is_some());
                    pending_total -= len - batch.ops.len();
                    if batch.ops.is_empty() {
                        pending.remove(&space);
                    }
                }
                let _ = ack.send_async(()).await;
            }
            NextOp::Control(super::IndexerControl::Resume { space, ack }) => {
                let resumed = writers.resume(space);
                if let Some(batch) = pending.get_mut(&space).filter(|batch| {
                    resumed && !matches!(batch.checkout, PendingCheckout::Repairing)
                }) {
                    batch.checkout = PendingCheckout::Ready;
                }
                let _ = ack.send_async(()).await;
                if resumed {
                    if !flush_space(
                        &mut writers,
                        &mut pending,
                        &mut pending_total,
                        space,
                        FlushMoment::Running,
                    )
                    .await
                    {
                        return;
                    }
                    next_retry = next_pending_retry(&pending, repair_sender.is_some());
                }
            }
            NextOp::Repair(ack) => {
                let flight = repair_flight.take().expect("repair ack requires a request");
                let space = flight.space;
                settle_repair(&mut pending, &mut pending_total, flight, ack);
                if !flush_space(
                    &mut writers,
                    &mut pending,
                    &mut pending_total,
                    space,
                    FlushMoment::Running,
                )
                .await
                {
                    return;
                }
                next_retry = next_pending_retry(
                    &pending,
                    repair
                        .as_ref()
                        .is_some_and(|sender| !sender.is_disconnected()),
                );
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn next_pending_retry(
    pending: &HashMap<SpaceAddress, PendingSpace>,
    can_request_repair: bool,
) -> Option<Instant> {
    pending
        .values()
        .filter_map(|batch| batch.checkout.retry_at(can_request_repair))
        .min()
}

#[cfg(target_os = "linux")]
async fn request_repair(
    indexes: &Arc<brain_index::LexicalIndexes>,
    pending: &mut HashMap<SpaceAddress, PendingSpace>,
    pending_total: &mut usize,
    sender: &Sender<MemoryRepairRequest>,
) -> Option<RepairFlight> {
    let (&space, backoff) = pending
        .iter()
        .filter_map(|(space, batch)| match batch.checkout {
            PendingCheckout::RebuildRequired(backoff) => Some((space, backoff)),
            _ => None,
        })
        .min_by_key(|(_, backoff)| backoff.at)
        .filter(|(_, backoff)| backoff.at <= Instant::now())?;
    let batch = pending.get_mut(&space).expect("selected pending repair");
    let identity = match batch.ops.iter().rev().find_map(MemoryTextOp::generation) {
        Some(identity) => identity,
        None => {
            let dirs = Arc::clone(indexes.dirs());
            match brain_blocking::spawn(move || dirs.generation(space)).await {
                Ok(Some(identity)) => identity,
                Ok(None) => {
                    *pending_total -= batch.ops.len();
                    pending.remove(&space);
                    return None;
                }
                Err(error) => {
                    batch.checkout = PendingCheckout::RebuildRequired(backoff.retry());
                    warn!(%space, %error, "memory text repair could not resolve the generation");
                    return None;
                }
            }
        }
    };
    let (request, ack) = MemoryRepairRequest::new(space, identity);
    if sender.try_send(request).is_err() {
        batch.checkout = PendingCheckout::RebuildRequired(backoff.retry());
        return None;
    }
    batch.checkout = PendingCheckout::Repairing;
    Some(RepairFlight {
        space,
        identity,
        covered_prefix_len: batch.ops.len(),
        backoff,
        ack,
    })
}

#[cfg(target_os = "linux")]
fn settle_repair(
    pending: &mut HashMap<SpaceAddress, PendingSpace>,
    pending_total: &mut usize,
    flight: RepairFlight,
    ack: MemoryRepairAck,
) {
    let Some(batch) = pending
        .get_mut(&flight.space)
        .filter(|batch| matches!(batch.checkout, PendingCheckout::Repairing))
    else {
        return;
    };
    if let MemoryRepairAck::Retry = ack {
        batch.checkout = PendingCheckout::RebuildRequired(flight.backoff.retry());
        return;
    }

    // The snapshot covers admitted unstamped work queued before the request and stamped work through its frontier.
    let len = batch.ops.len();
    let mut position = 0;
    batch.ops.retain(|op| {
        position += 1;
        if op
            .generation()
            .is_some_and(|identity| identity != flight.identity)
        {
            return true;
        }
        match (op.stamped_batch(), &ack) {
            (Some(batch), MemoryRepairAck::Committed(through)) => batch.through > *through,
            (_, MemoryRepairAck::Obsolete) if op.generation().is_some() => false,
            _ => position > flight.covered_prefix_len,
        }
    });
    *pending_total -= len - batch.ops.len();
    batch.checkout = PendingCheckout::Ready;
    if batch.ops.is_empty() {
        pending.remove(&flight.space);
    }
}

/// Drop the pending work and release the retiring space's index handles.
#[cfg(target_os = "linux")]
fn close_space(
    writers: &mut super::SpaceWriters<MemoryWriterFields>,
    pending: &mut HashMap<SpaceAddress, PendingSpace>,
    pending_total: &mut usize,
    space: brain_index::SpaceAddress,
) {
    if let Some(batch) = pending.remove(&space) {
        *pending_total -= batch.ops.len();
    }
    writers.close(space);
    writers.indexes().release(space);
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
enum FlushMoment {
    Running,
    Final,
}

/// Flush one space's batch. Returns `false` only when its commit failed
/// twice, which is shard-fatal.
#[cfg(target_os = "linux")]
async fn flush_space(
    writers: &mut super::SpaceWriters<MemoryWriterFields>,
    pending: &mut HashMap<SpaceAddress, PendingSpace>,
    pending_total: &mut usize,
    space: brain_index::SpaceAddress,
    moment: FlushMoment,
) -> bool {
    use super::writers::CheckoutError;

    let Some(batch) = pending.get_mut(&space) else {
        return true;
    };
    if !batch.checkout.ready() {
        return true;
    }
    let (proofs, released) = batch.consume_empty_prefix();
    *pending_total -= released;
    let head = batch.ops.get(proofs).or_else(|| batch.ops.first());
    if proofs == batch.ops.len() && !writers.indexes().is_resident(space) {
        match moment {
            FlushMoment::Running => return true,
            FlushMoment::Final => {
                let indexes = Arc::clone(writers.indexes());
                let span = tracing::Span::current();
                match brain_blocking::spawn(move || span.in_scope(|| indexes.get_existing(space)))
                    .await
                {
                    Ok(Some(_)) => {}
                    Ok(None) => {
                        *pending_total -= batch.ops.len();
                        pending.remove(&space);
                        return true;
                    }
                    Err(error) => {
                        batch.checkout.failed(
                            space,
                            head.and_then(MemoryTextOp::stamped_batch),
                            error.into(),
                            CheckoutSchedule::for_pool(writers.indexes().writers()),
                        );
                        return true;
                    }
                }
            }
        }
    }

    let open = match writers
        .checkout(space, |handle| -> Result<_, CheckoutError> {
            Ok(MemoryWriterFields {
                document: MemoryDocumentFields::resolve(&handle.index)
                    .map_err(|error| CheckoutError::Schema(Box::new(error)))?,
                handle: handle.clone(),
            })
        })
        .await
    {
        super::Checkout::Quiesced => {
            batch.checkout = PendingCheckout::Ready;
            return true;
        }
        super::Checkout::NoPermit => {
            batch
                .checkout
                .defer_for_permit(CheckoutSchedule::for_pool(writers.indexes().writers()));
            tracing::debug!(
                target: "brain_ops::text_indexer",
                namespace = space.namespace().raw(),
                space = %space.space().0,
                "memory text indexer writer permit unavailable; batch remains pending",
            );
            return true;
        }
        super::Checkout::Failed(error) => {
            batch.checkout.failed(
                space,
                head.and_then(MemoryTextOp::stamped_batch),
                error,
                CheckoutSchedule::for_pool(writers.indexes().writers()),
            );
            return true;
        }
        super::Checkout::Ready(open) => *open,
    };

    let ops = std::mem::take(&mut batch.ops);
    let count = ops.len();
    let (open, result) = flush_off_reactor(open, ops).await;
    match result {
        Ok(Some(deferred)) => {
            *pending_total -= count - deferred.len();
            batch.ops = deferred;
            batch.checkout = PendingCheckout::RebuildRequired(RepairBackoff::new());
            writers.discard(open);
        }
        Ok(None) => {
            *pending_total -= count;
            pending.remove(&space);
            writers.give_back(space, open);
        }
        Err(error) => {
            error!(
                target: "brain_ops::text_indexer",
                %error,
                "memory text indexer could not publish a commit",
            );
            writers.discard(open);
            return false;
        }
    }
    true
}

/// Flush every space that has pending ops. Returns `false` on the first
/// space whose commit failed twice.
#[cfg(target_os = "linux")]
async fn flush_all(
    writers: &mut super::SpaceWriters<MemoryWriterFields>,
    pending: &mut HashMap<SpaceAddress, PendingSpace>,
    pending_total: &mut usize,
    moment: FlushMoment,
) -> bool {
    let spaces: Vec<_> = pending.keys().copied().collect();
    for space in spaces {
        if !flush_space(writers, pending, pending_total, space, moment).await {
            return false;
        }
    }
    true
}

#[cfg(target_os = "linux")]
fn delete_document(writer: &mut IndexWriter, fields: &MemoryDocumentFields, id: MemoryId) {
    writer.delete_term(Term::from_field_bytes(fields.memory_id, &id.to_be_bytes()));
}

#[cfg(target_os = "linux")]
fn upsert_document(
    writer: &mut IndexWriter,
    fields: &MemoryDocumentFields,
    document: &MemoryDocument,
) -> Result<(), TantivyError> {
    delete_document(writer, fields, document.id);
    writer.add_document(fields.document(document))?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn apply_unstamped(
    writer: &mut IndexWriter,
    fields: &MemoryDocumentFields,
    op: MemoryTextOp,
) -> Result<bool, TantivyError> {
    match op {
        MemoryTextOp::Upsert {
            id,
            text,
            speaker,
            described,
            space,
            kind,
            ingested_at,
            session,
        } => {
            let document = MemoryDocument {
                id,
                text,
                speaker,
                described,
                derived: Vec::new(),
                space,
                kind,
                ingested_at,
                session: SessionId(session),
                record_time_ns: None,
                entities: Vec::new(),
            };
            upsert_document(writer, fields, &document)?;
            Ok(false)
        }
        MemoryTextOp::Forget { id, hard, .. } => {
            delete_document(writer, fields, id);
            Ok(hard)
        }
        MemoryTextOp::ApplyBatch(_) | MemoryTextOp::Scoped(_) | MemoryTextOp::CloseSpace { .. } => {
            unreachable!("only unstamped document changes reach this writer");
        }
    }
}

#[cfg(target_os = "linux")]
fn apply_batch(
    writer: &mut IndexWriter,
    fields: &MemoryWriterFields,
    coverage: &mut MemoryTextCoverage,
    batch: MemoryLexicalBatch,
    already_applied: u64,
) -> bool {
    let mut purge = false;
    for delta in batch
        .deltas
        .into_iter()
        .filter(|delta| delta.lsn > already_applied)
    {
        match delta.change {
            MemoryLexicalChange::Upsert(document) => {
                if let Err(error) = upsert_document(writer, &fields.document, &document) {
                    fail_coverage(coverage, &error);
                }
            }
            MemoryLexicalChange::Delete { id, hard } => {
                delete_document(writer, &fields.document, id);
                purge |= hard;
            }
        }
    }
    purge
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

/// Signal reload only after a durable commit. An uncertain commit cannot certify progress.
#[cfg(target_os = "linux")]
fn commit_with_retry(
    writer: &mut IndexWriter,
    handle: &brain_index::IndexHandle,
    coverage: LexicalCoverage,
) -> Result<(), TantivyError> {
    if let Err(error) = handle.commit_memory(writer, coverage) {
        warn!(
            target: "brain_ops::text_indexer",
            %error,
            "memory text indexer commit failed; retrying with coverage unavailable",
        );
        handle.commit_memory(writer, LexicalCoverage::Unavailable)?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
async fn flush_off_reactor(
    open: super::OpenWriter<MemoryWriterFields>,
    ops: Vec<MemoryTextOp>,
) -> (
    super::OpenWriter<MemoryWriterFields>,
    Result<Option<Vec<MemoryTextOp>>, TantivyError>,
) {
    let span = tracing::Span::current();
    brain_blocking::spawn(move || {
        span.in_scope(|| {
            let mut open = open;
            let result = flush_documents(&mut open, ops);
            (open, result)
        })
    })
    .await
}

#[cfg(target_os = "linux")]
fn flush_documents(
    open: &mut super::OpenWriter<MemoryWriterFields>,
    ops: Vec<MemoryTextOp>,
) -> Result<Option<Vec<MemoryTextOp>>, TantivyError> {
    let identity = open.fields.handle.identity();
    let mut coverage = MemoryTextCoverage::new(LexicalCoverage::committed(
        open.writer.index(),
        identity,
        brain_index::LexicalScope::MemoryText,
    )?);
    let mut purge = false;
    let mut deferred = None;
    let mut ops = ops.into_iter();
    while let Some(op) = ops.next() {
        let Some(op) = op.admit(identity) else {
            continue;
        };
        match op {
            MemoryTextOp::ApplyBatch(batch) => {
                let already_applied = match coverage.admit(&batch) {
                    Admission::Covered => continue,
                    Admission::Extends { already_applied } => already_applied,
                    Admission::Gap { previous, base } => {
                        base.log_gap(previous, &batch);
                        deferred = Some(
                            std::iter::once(MemoryTextOp::ApplyBatch(batch))
                                .chain(ops)
                                .collect(),
                        );
                        break;
                    }
                };
                purge |= apply_batch(
                    &mut open.writer,
                    &open.fields,
                    &mut coverage,
                    batch,
                    already_applied,
                );
            }
            op => {
                coverage.unstamped();
                match apply_unstamped(&mut open.writer, &open.fields.document, op) {
                    Ok(hard) => purge |= hard,
                    Err(error) => fail_coverage(&mut coverage, &error),
                }
            }
        }
    }
    if let Some(coverage) = coverage.owed() {
        commit_with_retry(&mut open.writer, &open.fields.handle, coverage)?;
    }
    if purge {
        purge_merged_deletes(&mut open.writer);
    }
    Ok(deferred)
}

#[cfg(target_os = "linux")]
fn fail_coverage(coverage: &mut MemoryTextCoverage, error: &TantivyError) {
    coverage.failed();
    warn!(
        target: "brain_ops::text_indexer",
        %error,
        "memory text indexer write failed; coverage unavailable",
    );
}

/// Rewrite segments carrying hard-forgotten documents after committing their deletions.
#[cfg(target_os = "linux")]
fn purge_merged_deletes(writer: &mut IndexWriter) {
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

    if let Err(err) = writer.merge(&with_deletes).wait() {
        warn!(
            target: "brain_ops::text_indexer",
            error = %err,
            "hard forget: force-merge failed; bytes evicted on next merge",
        );
        return;
    }

    if let Err(err) = writer.garbage_collect_files().wait() {
        warn!(
            target: "brain_ops::text_indexer",
            error = %err,
            "hard forget: garbage collect failed; superseded segment files linger until next GC",
        );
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
