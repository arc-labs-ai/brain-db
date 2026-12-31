//! Recall feedback and read-time salience for a space's memories.
//!
//! The only durable usage state is one row per memory: how often a recall
//! returned it and how often the caller reported it used, not used or wrong.
//! Feedback arrives as one `SpaceUsage` WAL record and is applied by the
//! space owner's write lane; a request is counted once, by its receipt.
//!
//! A usage batch is either explicit feedback (a `MEMORY_FEEDBACK` request, at
//! most [`MAX_FEEDBACK_ITEMS`] verdicts on distinct memories) or an implicit
//! batch of recall hits (at most [`MAX_RECALL_HIT_MEMORIES`] distinct
//! memories). An implicit batch's request id is minted from the space
//! identity and the batch number, so a restaged batch meets its own receipt.
//! A request id names one batch: the same id with the same content is an
//! exact repeat answered from its receipt, and with other content it is
//! corruption.
//!
//! An entry for a memory the space does not hold as active is not counted and
//! is answered as unknown. Counters saturate at `u32::MAX`, and a row whose
//! `applied_lsn` already covers the record is left unchanged.
//!
//! Salience is computed when a memory is read, from its kind's half-life and
//! the later of its creation and its last reported use. Nothing decays in the
//! background, so a reported use and the passage of time never overwrite each
//! other.

mod receipt;
mod store;

#[cfg(test)]
mod tests;

use std::collections::HashSet;

use brain_core::{MemoryId, MemoryKind, NamespaceId, RequestId};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use redb::{ReadOnlyTable, ReadTransaction, ReadableTable, WriteTransaction};

use crate::tables::memory::MEMORIES_TABLE;
use crate::tables::scope::RowScope;

pub use receipt::{read_space_usage_receipt, SpaceUsageReceipt};

/// The most verdicts one feedback request carries.
pub const MAX_FEEDBACK_ITEMS: usize = 64;
/// The most distinct memories one implicit recall-hit batch carries.
pub const MAX_RECALL_HIT_MEMORIES: usize = 256;
/// The most recalls one implicit batch counts for one memory.
pub const MAX_RECALLS_PER_MEMORY: u32 = 4096;
/// The most rows one [`usage_rows`] page returns.
pub const MAX_USAGE_ROWS_PAGE: usize = 1024;

/// Read-time salience never decays below this, and a memory created below
/// it is never raised to it.
pub const SALIENCE_FLOOR: f32 = 0.05;
/// Days for an episodic memory's salience to halve.
pub const EPISODIC_HALF_LIFE_DAYS: f64 = 30.0;
/// Days for a semantic memory's salience to halve.
pub const SEMANTIC_HALF_LIFE_DAYS: f64 = 365.0;
/// Days for a consolidated memory's salience to halve.
pub const CONSOLIDATED_HALF_LIFE_DAYS: f64 = 90.0;

const NANOS_PER_DAY: f64 = 86_400.0 * 1_000_000_000.0;

const IMPLICIT_REQUEST_DOMAIN: &[u8] = b"brain:space-usage-implicit";
const IMPLICIT_DIGEST_DOMAIN: &[u8] = b"brain:space-usage-implicit-digest";

/// The usage row for one memory of a space.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpaceMemoryUsage {
    /// Reports that the memory was used.
    pub used: u32,
    /// Reports that the memory was returned and not used.
    pub not_used: u32,
    /// Reports that the memory was wrong. A ranking signal only: it changes
    /// no claim the memory evidences.
    pub wrong: u32,
    /// Recalls that returned the memory.
    pub recalled: u32,
    /// The latest reported use, `0` when none was reported.
    pub last_used_at_unix_nanos: u64,
    /// The latest recall that returned the memory, `0` when none did.
    pub last_recalled_at_unix_nanos: u64,
    /// The LSN of the last usage record applied to this row.
    pub applied_lsn: u64,
}

impl SpaceMemoryUsage {
    /// The row after `entry` is counted at `at_unix_nanos` by the record at
    /// `lsn`. Counters saturate; the last-use times never move backwards.
    fn counted(mut self, entry: &UsageEntry, at_unix_nanos: u64, lsn: Lsn) -> Self {
        self.used = self.used.saturating_add(entry.used);
        self.not_used = self.not_used.saturating_add(entry.not_used);
        self.wrong = self.wrong.saturating_add(entry.wrong);
        self.recalled = self.recalled.saturating_add(entry.recalled);
        if entry.used > 0 {
            self.last_used_at_unix_nanos = self.last_used_at_unix_nanos.max(at_unix_nanos);
        }
        if entry.recalled > 0 {
            self.last_recalled_at_unix_nanos = self.last_recalled_at_unix_nanos.max(at_unix_nanos);
        }
        self.applied_lsn = lsn.raw();
        self
    }
}

/// The ranking prior a memory's usage row earns:
/// `clamp(2·(used + 1) / (used + not_used + 2), 0.5, 1.5)`, quartered when
/// any caller reported the memory wrong. A memory with no reported use has
/// prior `1`.
#[must_use]
pub fn usage_prior(usage: &SpaceMemoryUsage) -> f32 {
    let used = f64::from(usage.used);
    let not_used = f64::from(usage.not_used);
    let prior = (2.0 * (used + 1.0) / (used + not_used + 2.0)).clamp(0.5, 1.5);
    let wrong = if usage.wrong > 0 { 0.25 } else { 1.0 };
    (prior * wrong) as f32
}

/// A memory's salience at `now_unix_nanos`:
/// `max(floor, s0 · 2^(−(now − anchor) / h(kind)))`, where `s0` is its
/// salience at creation, `anchor` the later of its creation and its last
/// reported use, and `h` its kind's half-life. `floor` is
/// [`SALIENCE_FLOOR`], or `s0` when that is lower. A read time before the
/// anchor reads `s0`.
#[must_use]
pub fn salience_now(
    salience_initial: f32,
    kind: MemoryKind,
    created_at_unix_nanos: u64,
    usage: &SpaceMemoryUsage,
    now_unix_nanos: u64,
) -> f32 {
    let anchor = created_at_unix_nanos.max(usage.last_used_at_unix_nanos);
    let age_days = now_unix_nanos.saturating_sub(anchor) as f64 / NANOS_PER_DAY;
    let initial = f64::from(salience_initial);
    let floor = f64::from(SALIENCE_FLOOR).min(initial);
    (initial * (-age_days / half_life_days(kind)).exp2()).max(floor) as f32
}

/// Days for a memory of `kind` to lose half its salience.
#[must_use]
pub const fn half_life_days(kind: MemoryKind) -> f64 {
    match kind {
        MemoryKind::Episodic => EPISODIC_HALF_LIFE_DAYS,
        MemoryKind::Semantic => SEMANTIC_HALF_LIFE_DAYS,
        MemoryKind::Consolidated => CONSOLIDATED_HALF_LIFE_DAYS,
    }
}

/// One space's usage rows, read inside one read transaction with the table
/// opened once.
pub struct SpaceUsageReader {
    rows: ReadOnlyTable<store::RowKey, store::Row>,
    scope: RowScope,
}

impl SpaceUsageReader {
    /// Opens `scope`'s usage rows in `rtxn`.
    pub fn open(rtxn: &ReadTransaction, scope: RowScope) -> Result<Self, SpaceUsageError> {
        Ok(Self {
            rows: rtxn.open_table(store::ROWS)?,
            scope,
        })
    }

    /// `memory`'s usage row; the empty row when nothing was counted for it.
    pub fn usage(&self, memory: MemoryId) -> Result<SpaceMemoryUsage, SpaceUsageError> {
        Ok(store::read(&self.rows, self.scope, memory)?.unwrap_or_default())
    }
}

/// What produced a usage record, which decides how a repeat is recognised.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsageOrigin {
    /// Explicit feedback. A repeat of the request id is answered from its
    /// receipt.
    Request {
        request_id: [u8; 16],
        request_digest: [u8; 32],
    },
    /// A batch of recall hits. Its request id is minted from the space
    /// identity, the namespace and `batch`.
    Implicit { batch: u64 },
}

/// The request id of implicit batch `batch` for `(identity, namespace)`. The
/// same inputs always mint the same id, and the id is never nil: it carries
/// the UUID version 8 and RFC 4122 variant bits.
#[must_use]
pub fn implicit_usage_request_id(
    identity: SpaceIdentity,
    namespace: NamespaceId,
    batch: u64,
) -> RequestId {
    let mut hasher = blake3::Hasher::new();
    hasher.update(IMPLICIT_REQUEST_DOMAIN);
    hash_identity(&mut hasher, identity);
    hasher.update(&namespace.raw().to_be_bytes());
    hasher.update(&batch.to_be_bytes());
    let mut id = [0u8; 16];
    id.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
    id[6] = (id[6] & 0x0F) | 0x80;
    id[8] = (id[8] & 0x3F) | 0x80;
    RequestId::from(id)
}

fn hash_identity(hasher: &mut blake3::Hasher, identity: SpaceIdentity) {
    hasher.update(identity.namespace().as_bytes());
    hasher.update(identity.space().0.as_bytes());
    hasher.update(identity.generation().as_bytes());
}

/// A caller's verdict on one memory a recall returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsageVerdict {
    Used,
    NotUsed,
    Wrong,
}

/// One feedback item: a memory and the caller's verdict on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UsageFeedback {
    pub memory: MemoryId,
    pub verdict: UsageVerdict,
}

/// How many recalls of one batch returned one memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecallHit {
    pub memory: MemoryId,
    pub recalls: u32,
}

/// The counts one batch adds to one memory's row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UsageEntry {
    memory: MemoryId,
    used: u32,
    not_used: u32,
    wrong: u32,
    recalled: u32,
}

impl UsageEntry {
    #[must_use]
    pub fn memory(&self) -> MemoryId {
        self.memory
    }
    #[must_use]
    pub fn used(&self) -> u32 {
        self.used
    }
    #[must_use]
    pub fn not_used(&self) -> u32 {
        self.not_used
    }
    #[must_use]
    pub fn wrong(&self) -> u32 {
        self.wrong
    }
    #[must_use]
    pub fn recalled(&self) -> u32 {
        self.recalled
    }
}

/// The space, namespace and instant a usage batch is counted for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UsageTarget {
    pub identity: SpaceIdentity,
    pub namespace: NamespaceId,
    /// Nonzero; the instant a counted use or recall is stamped with.
    pub at_unix_nanos: u64,
}

/// A usage batch that is malformed on its own, before any row is read.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SpaceUsageInvalid {
    #[error("usage requires a user namespace")]
    SystemNamespace,
    #[error("usage time must be nonzero")]
    ZeroTime,
    #[error("usage request id must be nonzero")]
    NilRequestId,
    #[error("usage request digest must be nonzero")]
    ZeroDigest,
    #[error("a usage batch names at least one memory")]
    Empty,
    #[error("a usage batch names at most {limit} memories")]
    TooMany { limit: usize },
    #[error("memory {0:?} is named twice")]
    Duplicate(MemoryId),
    #[error("usage names the null memory")]
    NullMemory,
    #[error("memory {0:?} belongs to another namespace")]
    ForeignMemory(MemoryId),
    #[error("recall hit for {memory:?} counts {recalls} recalls; 1..={limit} are accepted")]
    Recalls {
        memory: MemoryId,
        recalls: u32,
        limit: u32,
    },
    #[error("a usage page holds 1..={limit} rows")]
    PageLimit { limit: usize },
}

/// Stored usage data is corrupt when a receipt is inconsistent with its key,
/// its owner or the request repeating it, or a stored row does not decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SpaceUsageCorruption {
    #[error("usage request id was repeated with different content")]
    ConflictingRepeat,
    #[error("usage receipt encoding is invalid")]
    ReceiptEncoding,
    #[error("usage receipt belongs to another owner")]
    WrongOwner,
    #[error("usage receipt request key does not match its row")]
    RequestKeyMismatch,
    #[error("stored usage row encoding is invalid")]
    RowEncoding,
}

/// A usage batch was refused or met a storage fault.
#[derive(Debug, thiserror::Error)]
pub enum SpaceUsageError {
    #[error("invalid usage batch: {0}")]
    Invalid(#[from] SpaceUsageInvalid),
    #[error("space usage requires the actual WAL sequence number")]
    MissingLsn,
    #[error("space usage corruption: {0}")]
    Corruption(#[from] SpaceUsageCorruption),
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb commit: {0}")]
    Commit(#[from] redb::CommitError),
}

/// One validated usage batch, ready to check and commit. Its entries name
/// distinct memories of its namespace, in ascending memory order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceUsageBatch {
    target: UsageTarget,
    origin: UsageOrigin,
    request_id: RequestId,
    digest: [u8; 32],
    entries: Vec<UsageEntry>,
}

impl SpaceUsageBatch {
    /// Explicit feedback. Refuses a system namespace, a zero time, a nil
    /// request id, a zero digest, no items or more than
    /// [`MAX_FEEDBACK_ITEMS`], and a null, repeated or foreign memory.
    pub fn feedback(
        target: UsageTarget,
        request_id: RequestId,
        request_digest: [u8; 32],
        items: &[UsageFeedback],
    ) -> Result<Self, SpaceUsageInvalid> {
        if request_id.0.is_nil() {
            return Err(SpaceUsageInvalid::NilRequestId);
        }
        if request_digest == [0; 32] {
            return Err(SpaceUsageInvalid::ZeroDigest);
        }
        let entries = items
            .iter()
            .map(|item| {
                let mut entry = UsageEntry {
                    memory: item.memory,
                    used: 0,
                    not_used: 0,
                    wrong: 0,
                    recalled: 0,
                };
                match item.verdict {
                    UsageVerdict::Used => entry.used = 1,
                    UsageVerdict::NotUsed => entry.not_used = 1,
                    UsageVerdict::Wrong => entry.wrong = 1,
                }
                entry
            })
            .collect();
        let origin = UsageOrigin::Request {
            request_id: request_id.into(),
            request_digest,
        };
        Self::validated(
            target,
            origin,
            request_id,
            request_digest,
            entries,
            MAX_FEEDBACK_ITEMS,
        )
    }

    /// An implicit batch of recall hits. Its request id is
    /// [`implicit_usage_request_id`] and its digest binds the hits. Refuses a
    /// system namespace, a zero time, no hits or more than
    /// [`MAX_RECALL_HIT_MEMORIES`], a null, repeated or foreign memory, and a
    /// recall count outside `1..=`[`MAX_RECALLS_PER_MEMORY`].
    pub fn recall_hits(
        target: UsageTarget,
        batch: u64,
        hits: &[RecallHit],
    ) -> Result<Self, SpaceUsageInvalid> {
        for hit in hits {
            if hit.recalls == 0 || hit.recalls > MAX_RECALLS_PER_MEMORY {
                return Err(SpaceUsageInvalid::Recalls {
                    memory: hit.memory,
                    recalls: hit.recalls,
                    limit: MAX_RECALLS_PER_MEMORY,
                });
            }
        }
        let entries: Vec<UsageEntry> = hits
            .iter()
            .map(|hit| UsageEntry {
                memory: hit.memory,
                used: 0,
                not_used: 0,
                wrong: 0,
                recalled: hit.recalls,
            })
            .collect();
        let request_id = implicit_usage_request_id(target.identity, target.namespace, batch);
        Self::validated(
            target,
            UsageOrigin::Implicit { batch },
            request_id,
            [0; 32],
            entries,
            MAX_RECALL_HIT_MEMORIES,
        )
    }

    fn validated(
        target: UsageTarget,
        origin: UsageOrigin,
        request_id: RequestId,
        digest: [u8; 32],
        mut entries: Vec<UsageEntry>,
        limit: usize,
    ) -> Result<Self, SpaceUsageInvalid> {
        if target.namespace.is_system() {
            return Err(SpaceUsageInvalid::SystemNamespace);
        }
        if target.at_unix_nanos == 0 {
            return Err(SpaceUsageInvalid::ZeroTime);
        }
        if entries.is_empty() {
            return Err(SpaceUsageInvalid::Empty);
        }
        if entries.len() > limit {
            return Err(SpaceUsageInvalid::TooMany { limit });
        }
        let mut seen = HashSet::with_capacity(entries.len());
        for entry in &entries {
            if entry.memory.is_null() {
                return Err(SpaceUsageInvalid::NullMemory);
            }
            if entry.memory.namespace() != target.namespace {
                return Err(SpaceUsageInvalid::ForeignMemory(entry.memory));
            }
            if !seen.insert(entry.memory) {
                return Err(SpaceUsageInvalid::Duplicate(entry.memory));
            }
        }
        entries.sort_unstable_by_key(|entry| entry.memory);
        let digest = match origin {
            UsageOrigin::Request { .. } => digest,
            UsageOrigin::Implicit { .. } => implicit_digest(&entries),
        };
        Ok(Self {
            target,
            origin,
            request_id,
            digest,
            entries,
        })
    }

    #[must_use]
    pub fn target(&self) -> &UsageTarget {
        &self.target
    }
    #[must_use]
    pub fn origin(&self) -> UsageOrigin {
        self.origin
    }
    /// The id the WAL record and the receipt carry: the request's own, or
    /// the one minted for an implicit batch.
    #[must_use]
    pub fn request_id(&self) -> RequestId {
        self.request_id
    }
    /// The digest the receipt binds to the request id: the request's own, or
    /// one computed over an implicit batch's hits.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }
    /// The batch's entries, in ascending memory order.
    #[must_use]
    pub fn entries(&self) -> &[UsageEntry] {
        &self.entries
    }

    fn scope(&self) -> RowScope {
        RowScope::from_bytes(
            self.target.namespace.raw(),
            self.target.identity.space().into(),
        )
    }

    /// Whether counting the batch changes what a recall weighs. Feedback
    /// moves a memory's prior and its salience anchor; recall hits move
    /// only counters no score reads.
    fn changes_recall_weights(&self) -> bool {
        matches!(self.origin, UsageOrigin::Request { .. })
    }
}

fn implicit_digest(entries: &[UsageEntry]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(IMPLICIT_DIGEST_DOMAIN);
    for entry in entries {
        hasher.update(&entry.memory.to_be_bytes());
        hasher.update(&entry.recalled.to_be_bytes());
    }
    *hasher.finalize().as_bytes()
}

/// What a usage batch answered: how many of its memories were counted and
/// which the space does not hold as active.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceUsageAnswer {
    recorded: u32,
    unknown: Vec<MemoryId>,
    recorded_at_unix_nanos: u64,
}

impl SpaceUsageAnswer {
    /// Memories of the batch the space holds as active.
    #[must_use]
    pub fn recorded(&self) -> u32 {
        self.recorded
    }
    /// Memories of the batch the space does not hold as active, in ascending
    /// order; none of them was counted.
    #[must_use]
    pub fn unknown(&self) -> &[MemoryId] {
        &self.unknown
    }
    /// The instant the batch was first counted at.
    #[must_use]
    pub fn recorded_at_unix_nanos(&self) -> u64 {
        self.recorded_at_unix_nanos
    }
}

/// How committing a usage batch ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceUsageOutcome {
    /// The batch was counted at this commit.
    Applied(SpaceUsageAnswer),
    /// The receipt already held this request with the same content; nothing
    /// was counted and the stored answer is returned.
    ExactRepeat(SpaceUsageAnswer),
}

impl SpaceUsageOutcome {
    /// The answer, whether the batch was counted now or earlier.
    #[must_use]
    pub fn answer(&self) -> &SpaceUsageAnswer {
        match self {
            Self::Applied(answer) | Self::ExactRepeat(answer) => answer,
        }
    }
}

/// Answers what committing `batch` in `txn` would answer, writing nothing. A
/// request id already on record answers its stored answer; under other
/// content it is corruption.
pub fn check_space_usage(
    txn: &WriteTransaction,
    batch: &SpaceUsageBatch,
) -> Result<SpaceUsageAnswer, SpaceUsageError> {
    if let Some(answer) = receipt::repeat_answer(txn, batch)? {
        return Ok(answer);
    }
    let memories = txn.open_table(MEMORIES_TABLE)?;
    let scope = batch.scope();
    let mut unknown = Vec::new();
    for entry in &batch.entries {
        if !active_in(&memories, scope, entry.memory)? {
            unknown.push(entry.memory);
        }
    }
    Ok(answer(batch, unknown))
}

/// Counts `batch` and writes its receipt, advances the generation's next LSN
/// past `lsn`, and commits `txn` as one atomic step. Feedback also moves the
/// space's published head clock to the batch's time, so a recall over the
/// counted snapshot scores at or after it. A request id already on record
/// changes nothing but the next LSN; under other content it is corruption
/// and nothing commits.
pub fn commit_space_usage(
    txn: WriteTransaction,
    batch: &SpaceUsageBatch,
    lsn: Lsn,
) -> Result<SpaceUsageOutcome, SpaceUsageError> {
    if lsn.raw() == 0 {
        return Err(SpaceUsageError::MissingLsn);
    }
    let outcome = match receipt::repeat_answer(&txn, batch)? {
        Some(answer) => SpaceUsageOutcome::ExactRepeat(answer),
        None => {
            let answer = apply(&txn, batch, lsn)?;
            receipt::write(&txn, batch, lsn, &answer)?;
            SpaceUsageOutcome::Applied(answer)
        }
    };
    if batch.changes_recall_weights() {
        crate::space_stats::publish_clock_frame(
            &txn,
            batch.scope(),
            lsn,
            batch.target.at_unix_nanos,
        )?;
    }
    crate::records_frontier::advance_next_lsn(&txn, lsn)?;
    txn.commit()?;
    Ok(outcome)
}

fn apply(
    txn: &WriteTransaction,
    batch: &SpaceUsageBatch,
    lsn: Lsn,
) -> Result<SpaceUsageAnswer, SpaceUsageError> {
    let scope = batch.scope();
    let memories = txn.open_table(MEMORIES_TABLE)?;
    let mut rows = txn.open_table(store::ROWS)?;
    let mut unknown = Vec::new();
    for entry in &batch.entries {
        if !active_in(&memories, scope, entry.memory)? {
            unknown.push(entry.memory);
            continue;
        }
        let row = store::read(&rows, scope, entry.memory)?.unwrap_or_default();
        if row.applied_lsn >= lsn.raw() {
            continue;
        }
        let next = row.counted(entry, batch.target.at_unix_nanos, lsn);
        store::write(&mut rows, scope, entry.memory, &next)?;
    }
    Ok(answer(batch, unknown))
}

fn answer(batch: &SpaceUsageBatch, unknown: Vec<MemoryId>) -> SpaceUsageAnswer {
    let recorded = u32::try_from(batch.entries.len() - unknown.len())
        .expect("a usage batch holds at most MAX_RECALL_HIT_MEMORIES entries");
    SpaceUsageAnswer {
        recorded,
        unknown,
        recorded_at_unix_nanos: batch.target.at_unix_nanos,
    }
}

fn active_in<T>(memories: &T, scope: RowScope, memory: MemoryId) -> Result<bool, SpaceUsageError>
where
    T: ReadableTable<[u8; 16], crate::tables::memory::MemoryMetadata>,
{
    Ok(memories
        .get(&memory.to_be_bytes())?
        .map(|row| row.value())
        .is_some_and(|row| {
            row.namespace_id == scope.namespace_id
                && row.space_id_bytes == scope.space_id_bytes
                && row.is_active()
        }))
}

/// `memory`'s usage row in `scope`, or `None` when nothing was counted for it.
pub fn usage_of(
    rtxn: &ReadTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<Option<SpaceMemoryUsage>, SpaceUsageError> {
    store::read(&rtxn.open_table(store::ROWS)?, scope, memory)
}

/// Up to `limit` usage rows of `scope` in ascending memory order, starting
/// after `after` (from the first row when `None`). A page shorter than
/// `limit` is the last one; the next page starts after the last memory
/// returned. Reads at most `limit` rows, whatever the space holds.
pub fn usage_rows(
    rtxn: &ReadTransaction,
    scope: RowScope,
    after: Option<MemoryId>,
    limit: usize,
) -> Result<Vec<(MemoryId, SpaceMemoryUsage)>, SpaceUsageError> {
    if limit == 0 || limit > MAX_USAGE_ROWS_PAGE {
        return Err(SpaceUsageInvalid::PageLimit {
            limit: MAX_USAGE_ROWS_PAGE,
        }
        .into());
    }
    store::page(&rtxn.open_table(store::ROWS)?, scope, after, limit)
}

/// Removes `memory`'s usage row in `scope`, in the transaction that forgets
/// or deletes the memory. Answers whether a row was removed.
pub fn remove_space_memory_usage(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<bool, SpaceUsageError> {
    let mut rows = wtxn.open_table(store::ROWS)?;
    store::remove(&mut rows, scope, memory)
}

/// Creates the usage row and receipt tables in `wtxn`, so a read transaction
/// finds them on a fresh generation.
pub fn materialize_space_usage_tables(wtxn: &WriteTransaction) -> Result<(), redb::TableError> {
    wtxn.open_table(store::ROWS)?;
    wtxn.open_table(receipt::RECEIPTS)?;
    Ok(())
}
