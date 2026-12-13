//! `memories` table: per-memory metadata.
//!
//! ## Storage representation
//!
//! `MemoryMetadata` derives `rkyv::Archive`/`Serialize`/`Deserialize`.
//! Brain-core types (`MemoryId`, `SpaceId`, `MemoryKind`) don't derive
//! rkyv — that would couple the data-model layer to a particular
//! encoding. Instead, the struct stores their byte representations
//! (`[u8; 16]`, `u64`, `u8`) and exposes typed getters that convert at
//! the API boundary.
//!
//! ## Deserialize-on-read, not zero-copy
//!
//! [`redb::Value::from_bytes`] returns an owned `MemoryMetadata`
//! (full rkyv deserialize) rather than rkyv's "zero-copy" path —
//! supplying a `&ArchivedMemoryMetadata` view into the redb-mmap'd
//! page. We defer that until profiling identifies a hot read path;
//! owned reads are simpler to reason about and test.

use std::ops::Bound;

use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier};
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use crate::memory_kind_byte::{memory_kind_from_u8, memory_kind_to_u8};
use crate::tables::entity_mention::SubjectId;
use crate::tables::scope::RowScope;

// ---------------------------------------------------------------------------
// Table definition.
// ---------------------------------------------------------------------------

/// The `memories` table. Key is the `MemoryId`'s 16-byte big-endian wire
/// form; value is [`MemoryMetadata`].
pub const MEMORIES_TABLE: TableDefinition<'static, [u8; 16], MemoryMetadata> =
    TableDefinition::new("memories");

/// Secondary timeline index keyed `(namespace_id BE bytes, space_id_bytes,
/// created_at_unix_nanos BE bytes, session_id BE bytes, memory_id BE
/// bytes)` → `()`.
///
/// The TemporalEdgeWorker (`FollowedBy` auto-derivation) needs
/// to answer "most-recent memory by space A within context C and
/// timestamp window" cheaply. Without this index the worker would
/// either full-scan `MEMORIES_TABLE` per encode or maintain an
/// in-memory shadow that can't survive recovery.
///
/// Key layout ([`SPACE_TIMELINE_KEY_LEN`] = 52 bytes) is chosen so a
/// backward range scan
/// from `(space, t_now, ctx, *)` yields rows in descending-time order;
/// the worker stops at the first hit that satisfies its window. The
/// trailing `memory_id` is purely a disambiguator so two memories
/// committed at exactly the same nanos can both index without
/// collision.
///
/// On encode commit the writer inserts a row here; on forget /
/// tombstone the writer must delete it so a tombstoned memory never
/// surfaces as a temporal predecessor.
pub const MEMORIES_BY_SPACE_TIMELINE_TABLE: TableDefinition<'static, &[u8], ()> =
    TableDefinition::new("memories_by_space_timeline");

/// Encoded length:
/// `namespace(4) + space(16) + created_at(8) + context(8) + memory_id(16)`.
/// The leading `namespace_id` makes each tenant's timeline a contiguous
/// keyspace, so a scan for one `(namespace, space)` never traverses
/// another tenant's rows.
pub const SPACE_TIMELINE_KEY_LEN: usize = 4 + 16 + 8 + 8 + 16;

/// Pack the discriminators into the canonical key bytes.
/// `created_at_unix_nanos` is encoded big-endian so a redb range
/// scan in lexicographic order yields chronological order.
#[must_use]
pub fn space_timeline_key(
    namespace_id: u32,
    space_id_bytes: [u8; 16],
    created_at_unix_nanos: u64,
    session_id: u64,
    memory_id_bytes: [u8; 16],
) -> [u8; SPACE_TIMELINE_KEY_LEN] {
    let mut k = [0u8; SPACE_TIMELINE_KEY_LEN];
    k[0..4].copy_from_slice(&namespace_id.to_be_bytes());
    k[4..20].copy_from_slice(&space_id_bytes);
    k[20..28].copy_from_slice(&created_at_unix_nanos.to_be_bytes());
    k[28..36].copy_from_slice(&session_id.to_be_bytes());
    k[36..52].copy_from_slice(&memory_id_bytes);
    k
}

/// Prefix matching every row for a `(namespace, space)` — useful for
/// cleanup and for the in-context worker scan that further narrows by
/// `created_at`.
#[must_use]
pub fn space_timeline_prefix_space(namespace_id: u32, space_id_bytes: [u8; 16]) -> [u8; 20] {
    let mut p = [0u8; 20];
    p[0..4].copy_from_slice(&namespace_id.to_be_bytes());
    p[4..20].copy_from_slice(&space_id_bytes);
    p
}

/// Prefix matching every row for (namespace, space, time) — useful for
/// the worker's "what was the predecessor" probe (a backward range scan
/// stops at the first key strictly less than the prefix).
#[must_use]
pub fn space_timeline_prefix_space_time(
    namespace_id: u32,
    space_id_bytes: [u8; 16],
    created_at_unix_nanos: u64,
) -> [u8; 28] {
    let mut p = [0u8; 28];
    p[0..4].copy_from_slice(&namespace_id.to_be_bytes());
    p[4..20].copy_from_slice(&space_id_bytes);
    p[20..28].copy_from_slice(&created_at_unix_nanos.to_be_bytes());
    p
}

/// Membership index keyed `(namespace_id, space_id_bytes, memory_id_bytes)`
/// → `()`.
///
/// Names every memory the space holds, forgotten or not, from the moment the
/// memory row is written until that row itself is deleted. A tombstone leaves
/// the entry in place, so the space erase enumerates the space's memories in
/// full whatever their forget state and reaches each one's metadata and
/// plaintext. The leading `namespace_id` and `space_id` make one space's
/// memories a contiguous keyspace, so the enumeration costs the space's own
/// memories and never traverses another tenant's rows.
pub const MEMORIES_BY_SCOPE_TABLE: TableDefinition<'static, (u32, [u8; 16], [u8; 16]), ()> =
    TableDefinition::new("memories_by_scope");

/// Why a membership-index write could not complete.
#[derive(thiserror::Error, Debug)]
pub enum MemoryScopeIndexError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
}

/// Record that `(namespace_id, space_id_bytes)` holds `memory_id_bytes`.
///
/// Every path that writes a memory row calls this in the same write
/// transaction, so the row and its membership entry commit together.
/// Idempotent: recording a memory the space already names changes nothing.
///
/// # Errors
/// Returns the redb failure that stopped the write.
pub fn memory_scope_index_put(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id_bytes: [u8; 16],
    memory_id_bytes: [u8; 16],
) -> Result<(), MemoryScopeIndexError> {
    let mut t = wtxn.open_table(MEMORIES_BY_SCOPE_TABLE)?;
    t.insert(&(namespace_id, space_id_bytes, memory_id_bytes), &())?;
    Ok(())
}

/// Drop the membership entry for `memory_id_bytes`.
///
/// Only a path that deletes the memory row itself calls this: a forgotten
/// memory is still a memory the space holds, so a tombstone keeps the entry.
/// No-op when the space does not name the memory.
///
/// # Errors
/// Returns the redb failure that stopped the write.
pub fn memory_scope_index_remove(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id_bytes: [u8; 16],
    memory_id_bytes: [u8; 16],
) -> Result<(), MemoryScopeIndexError> {
    let mut t = wtxn.open_table(MEMORIES_BY_SCOPE_TABLE)?;
    t.remove(&(namespace_id, space_id_bytes, memory_id_bytes))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// MEMORY_LIST keyset enumeration.
// ---------------------------------------------------------------------------

/// Errors from the memory enumeration scan.
#[derive(thiserror::Error, Debug)]
pub enum MemoryListError {
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
}

/// Row-level predicates applied during a [`memory_timeline_page`] scan.
/// Time bounds are on the `created_at` axis (the axis the timeline index
/// orders by); the `occurred_at` axis has no memory index yet.
#[derive(Clone, Debug, Default)]
pub struct MemoryTimelineFilter {
    /// Empty = all kinds; otherwise only these raw kind bytes (0/1/2) pass.
    pub kinds: Vec<u8>,
    /// When false, tombstoned rows are skipped.
    pub include_tombstoned: bool,
    /// Inclusive `created_at` lower bound (unix-nanos); `None` = no bound.
    pub created_from: Option<u64>,
    /// Inclusive `created_at` upper bound (unix-nanos); `None` = no bound.
    pub created_to: Option<u64>,
    /// Inclusive salience floor.
    pub salience_min: f32,
    /// Inclusive salience ceiling.
    pub salience_max: f32,
}

impl MemoryTimelineFilter {
    /// True when `row` passes every predicate.
    fn admits(&self, row: &MemoryMetadata) -> bool {
        if !self.include_tombstoned && !row.is_active() {
            return false;
        }
        if !self.kinds.is_empty() && !self.kinds.contains(&row.kind) {
            return false;
        }
        if let Some(from) = self.created_from {
            if row.created_at_unix_nanos < from {
                return false;
            }
        }
        if let Some(to) = self.created_to {
            if row.created_at_unix_nanos > to {
                return false;
            }
        }
        // The salience band is the last predicate, written as a negation so
        // that a score which compares to neither bound still belongs to the
        // page rather than being dropped from it.
        !(row.salience < self.salience_min || row.salience > self.salience_max)
    }
}

/// One page of the timeline enumeration: the matching rows plus a flag
/// telling the caller whether more matching rows exist beyond this page.
pub struct MemoryTimelinePage {
    /// Matching rows paired with their exact timeline-index keys in scan order.
    pub rows: Vec<([u8; SPACE_TIMELINE_KEY_LEN], MemoryMetadata)>,
    /// True when the scan found another matching row after the last pair.
    pub has_more: bool,
}

/// Lexicographic successor of `prefix`: the smallest byte string strictly
/// greater than every string that starts with `prefix`. `None` when the
/// prefix is all `0xFF` (no finite successor — the range is unbounded
/// above). Used to bound a prefix scan without a trailing sentinel.
fn prefix_successor(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut out = prefix.to_vec();
    while let Some(last) = out.last_mut() {
        if *last != 0xFF {
            *last += 1;
            return Some(out);
        }
        out.pop();
    }
    None
}

/// Keyset (seek) page over one `(namespace, space)`'s memory timeline.
///
/// Ranges [`MEMORIES_BY_SPACE_TIMELINE_TABLE`] within the tenant's
/// contiguous keyspace and, for each timeline key, loads the memory row
/// and applies `filter`. `descending` walks newest-first; `after_key`,
/// when present, resumes strictly after that timeline key (the previous
/// page's last key) — so page N costs the same as page 1 and pages stay
/// stable under concurrent writes.
///
/// Returns up to `limit` rows in scan order and a `has_more` flag (the
/// scan peeks one row past the limit to set it). The trailing
/// `memory_id` in the timeline key disambiguates rows written at the
/// same nanosecond, so pagination is exact even under created-time ties.
pub fn memory_timeline_page(
    rtxn: &ReadTransaction,
    scope: RowScope,
    descending: bool,
    after_key: Option<&[u8]>,
    limit: usize,
    filter: &MemoryTimelineFilter,
) -> Result<MemoryTimelinePage, MemoryListError> {
    let timeline_t = rtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)?;
    let memories_t = rtxn.open_table(MEMORIES_TABLE)?;

    let prefix = space_timeline_prefix_space(scope.namespace_id, scope.space_id_bytes).to_vec();
    let upper = prefix_successor(&prefix);

    // Build the range bounds. The scan is always confined to the tenant's
    // 20-byte `(namespace, space)` prefix; `after_key` narrows one end so
    // the resume is strictly exclusive of the previous page's last key.
    let (lower_bound, upper_bound): (Bound<&[u8]>, Bound<&[u8]>) = if descending {
        // Newest-first: keys below `after_key` (exclusive) down to the
        // tenant prefix.
        let lo = Bound::Included(prefix.as_slice());
        let hi = match after_key {
            Some(k) => Bound::Excluded(k),
            None => match &upper {
                Some(u) => Bound::Excluded(u.as_slice()),
                None => Bound::Unbounded,
            },
        };
        (lo, hi)
    } else {
        // Oldest-first: keys above `after_key` (exclusive) up to the
        // tenant prefix successor.
        let lo = match after_key {
            Some(k) => Bound::Excluded(k),
            None => Bound::Included(prefix.as_slice()),
        };
        let hi = match &upper {
            Some(u) => Bound::Excluded(u.as_slice()),
            None => Bound::Unbounded,
        };
        (lo, hi)
    };

    let range = timeline_t.range((lower_bound, upper_bound))?;

    // Peek one past `limit` so `has_more` reflects a genuine next page,
    // not merely a full page.
    let mut rows = Vec::with_capacity(limit.min(128));
    let mut has_more = false;

    // A closure over one timeline entry: load the row, tenant-check,
    // filter, and either push or signal has_more. Returns true to stop.
    let mut consume = |key: &[u8]| -> Result<bool, MemoryListError> {
        if key.len() != SPACE_TIMELINE_KEY_LEN {
            return Ok(false);
        }
        let mut id_bytes = [0u8; 16];
        id_bytes.copy_from_slice(&key[36..52]);
        let Some(row) = memories_t.get(&id_bytes)?.map(|g| g.value()) else {
            return Ok(false);
        };
        // Tenant wall (defense-in-depth): the range prefix already
        // isolates the scope, but re-check the row's own owner so a
        // corrupt index key can never leak a foreign row.
        if row.namespace_id != scope.namespace_id || row.space_id_bytes != scope.space_id_bytes {
            return Ok(false);
        }
        if !filter.admits(&row) {
            return Ok(false);
        }
        if rows.len() == limit {
            has_more = true;
            return Ok(true);
        }
        let mut kb = [0u8; SPACE_TIMELINE_KEY_LEN];
        kb.copy_from_slice(key);
        rows.push((kb, row));
        Ok(false)
    };

    if descending {
        for entry in range.rev() {
            let (k, _) = entry?;
            if consume(k.value())? {
                break;
            }
        }
    } else {
        for entry in range {
            let (k, _) = entry?;
            if consume(k.value())? {
                break;
            }
        }
    }

    Ok(MemoryTimelinePage { rows, has_more })
}

// ---------------------------------------------------------------------------
// Flag bits.
// ---------------------------------------------------------------------------

pub mod flags {
    /// Bit 0: the memory is active (clear means tombstoned).
    pub const ACTIVE: u32 = 1 << 0;
    /// Bit 1: vector was zeroed by hard-forget.
    pub const HARD_FORGOTTEN: u32 = 1 << 1;
    /// Bit 2: memory is pinned. No production writer sets it; nothing in
    /// the engine reads it.
    pub const PINNED: u32 = 1 << 2;
    /// Bit 3: the vector no longer matches the embedding model
    /// fingerprint. No production writer sets it; `UPDATE_EMBEDDING`
    /// clears it.
    pub const STALE: u32 = 1 << 3;
    /// Bits 4..=31 are reserved.
    pub const RESERVED_MASK: u32 = !(ACTIVE | HARD_FORGOTTEN | PINNED | STALE);
}

#[derive(thiserror::Error, Debug, Clone, Copy, PartialEq, Eq)]
pub enum BadMemoryKind {
    #[error("MemoryKind byte {0} is not in {{0, 1, 2}}")]
    Invalid(u8),
}

// ---------------------------------------------------------------------------
// The contributing subject of a memory row.
// ---------------------------------------------------------------------------

/// A subject a memory row may be filed under — an end user, agent or
/// service account whose erasure reaches this row's derived mentions.
///
/// Distinct from [`SubjectId`] by what it refuses: the all-zero id is the
/// knowledge-base subject, which has no contributing end user and which no
/// erasure reaches, so a memory filed under it is content no erasure can
/// destroy. It is refused here rather than accepted as "unset", because the
/// two readings differ by exactly whether an erasure reaches the row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MemorySubject(SubjectId);

/// Why a subject was refused for a memory row.
#[derive(thiserror::Error, Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubjectRefused {
    #[error(
        "the all-zero subject names the knowledge base, which has no contributing end user and \
         which no erasure reaches; it is refused rather than accepted as an unset subject"
    )]
    KnowledgeBase,
}

impl MemorySubject {
    /// The subject a first-party write names for itself.
    ///
    /// Refuses the knowledge-base subject, so a caller that reached here with
    /// an unbound credential identity cannot file its memory beyond the reach
    /// of every erasure.
    pub fn new(subject: SubjectId) -> Result<Self, SubjectRefused> {
        if subject.is_knowledge_base() {
            Err(SubjectRefused::KnowledgeBase)
        } else {
            Ok(Self(subject))
        }
    }

    /// A memory in the namespace's knowledge space has no contributing
    /// subject. Other spaces validate the optional effective subject.
    pub fn for_scope(
        namespace: NamespaceId,
        space: SpaceId,
        candidate: Option<SubjectId>,
    ) -> Result<Option<Self>, SubjectRefused> {
        if RowScope::new(namespace, space).is_knowledge_space() {
            return Ok(None);
        }
        candidate.map(Self::new).transpose()
    }

    #[must_use]
    pub const fn subject(self) -> SubjectId {
        self.0
    }

    #[must_use]
    pub const fn to_bytes(self) -> [u8; 16] {
        self.0.to_bytes()
    }
}

/// Why the tier of a derived claim could not be decided.
#[derive(thiserror::Error, Debug, Clone, PartialEq, Eq)]
pub enum DerivedTierError {
    #[error(
        "a derived claim takes the MIN over its evidence and the evidence set is empty; there is \
         no minimum over nothing"
    )]
    NoEvidence,
    #[error(
        "evidence memory {0:?} has no row, so its tier cannot bound the derived claim; dropping \
         it would raise the claim's tier by removing a member of the minimum"
    )]
    MissingEvidence(MemoryId),
    #[error("evidence memory {memory:?} carries an unnameable tier: {source}")]
    BadTier {
        memory: MemoryId,
        source: BadTrustTier,
    },
    #[error("storage: {0}")]
    Storage(String),
}

/// The tier a claim derived from `evidence` takes: the `MIN` over the tier of
/// every memory it cites (§12a).
///
/// This is what closes the laundering path. A statement extracted from
/// `REPORTED` text is `REPORTED`, and an abstraction over `OBSERVED`
/// statements is `OBSERVED`, so a poisoned input cannot launder itself upward
/// through extraction, consolidation or abstraction.
///
/// Every cited memory must be present and must carry a nameable tier. A
/// missing or unreadable member is refused rather than skipped: the minimum
/// over a set with its lowest member dropped is higher than the minimum over
/// the set, which is a raise performed by omission.
pub fn derived_tier_over_evidence(
    wtxn: &WriteTransaction,
    evidence: &[MemoryId],
) -> Result<TrustTier, DerivedTierError> {
    let t = wtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| DerivedTierError::Storage(e.to_string()))?;
    derived_tier_from_table(&t, evidence)
}

/// [`derived_tier_over_evidence`] against an already-open read transaction,
/// for a worker that decides a derived row's tier before it submits the
/// write that creates it.
pub fn derived_tier_over_evidence_ro(
    rtxn: &ReadTransaction,
    evidence: &[MemoryId],
) -> Result<TrustTier, DerivedTierError> {
    let t = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| DerivedTierError::Storage(e.to_string()))?;
    derived_tier_from_table(&t, evidence)
}

fn derived_tier_from_table<T>(t: &T, evidence: &[MemoryId]) -> Result<TrustTier, DerivedTierError>
where
    T: ReadableTable<[u8; 16], MemoryMetadata>,
{
    if evidence.is_empty() {
        return Err(DerivedTierError::NoEvidence);
    }
    let mut tiers = Vec::with_capacity(evidence.len());
    for id in evidence {
        let row = t
            .get(&id.to_be_bytes())
            .map_err(|e| DerivedTierError::Storage(e.to_string()))?
            .ok_or(DerivedTierError::MissingEvidence(*id))?;
        let tier = row
            .value()
            .tier()
            .map_err(|source| DerivedTierError::BadTier {
                memory: *id,
                source,
            })?;
        tiers.push(tier);
    }
    // `TrustTier::derived` is the rule; this function supplies the set it
    // folds. A non-empty set always yields a minimum.
    TrustTier::derived(tiers).ok_or(DerivedTierError::NoEvidence)
}

/// A stored tier byte this build cannot name.
///
/// Never substituted with one it can: a tier decides resolutions (§12a), so
/// a default in place of a corrupt byte would decide them wrongly rather
/// than report the corruption.
#[derive(thiserror::Error, Debug, Clone, Copy, PartialEq, Eq)]
pub enum BadTrustTier {
    #[error("TrustTier byte {0} is not in {{0, 1, 2, 3}}")]
    Invalid(u8),
}

// ---------------------------------------------------------------------------
// MemoryMetadata.
// ---------------------------------------------------------------------------

/// Per-memory metadata row.
///
/// Fields are mostly `pub` because callers do read-modify-write inside a
/// redb transaction — wrapping every field in a
/// setter would add ceremony for no benefit. Typed wrappers for the
/// brain-core types come via getter methods (`memory_id()`, etc.).
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct MemoryMetadata {
    // -- Identity --
    pub memory_id_bytes: [u8; 16],
    /// Owning namespace (tenant) — the outer half of the
    /// `(namespace, space)` scope key. `0` is the reserved `brain`
    /// system namespace; stamped by the writer via
    /// [`Self::new_active`].
    pub namespace_id: u32,
    pub space_id_bytes: [u8; 16],
    pub session_id: u64,
    session_ordinal: Option<u64>,
    exchange: Option<crate::space_exchange::Exchange>,
    pub slot_id: u64,
    pub slot_version: u32,
    /// The subject whose content this memory is — the identity whose data
    /// key its derived mentions are payload under, and the identity whose
    /// erasure reaches them (§3c). Plaintext scope metadata, which **I2**
    /// names alongside space, session and the timestamps.
    ///
    /// `None` names no contributing end user, and it is the state a write
    /// whose `act_as` selector named none leaves: a delegation carries a
    /// subject, and a delegation that names one files the row under that end
    /// user. A `None` row's typed-graph half is refused rather than
    /// attributed, because attributing every end user's mentions to the
    /// delegating credential would put one identity on all of them. The
    /// all-zero subject is not representable here — see [`MemorySubject`].
    pub subject_bytes: Option<[u8; 16]>,

    // -- Type and content --
    pub kind: u8,
    /// Provenance tier of this memory's content (§12a). Derived from the
    /// writing credential and the path, never from a request field, because
    /// a self-declared tier is the first thing an attacker would set.
    ///
    /// Every claim extracted from this memory takes the `MIN` over its
    /// evidence, of which this row is a member, so a `REPORTED` memory
    /// cannot yield an `OBSERVED` statement — the raise through extraction
    /// §12a's inheritance rule exists to stop.
    pub tier: u8,
    pub text_size: u32,
    sealed_speaker: Vec<u8>,

    // -- Temporal (unix nanoseconds) --
    pub created_at_unix_nanos: u64,
    pub last_accessed_at_unix_nanos: u64,
    pub forgot_at_unix_nanos: Option<u64>,
    pub tombstoned_at_unix_nanos: Option<u64>,
    pub consolidated_at_unix_nanos: Option<u64>,
    /// Client-supplied event time — when the memory's content actually
    /// happened, distinct from `created_at_unix_nanos` (server write
    /// time). `None` when the client didn't supply one. Echoed back on
    /// recall via `MemoryResult.occurred_at_unix_nanos`.
    pub occurred_at_unix_nanos: Option<u64>,
    source_time_span: Option<SourceTimeSpan>,

    // -- Salience --
    pub salience: f32,
    pub salience_initial: f32,
    pub access_count: u32,

    // -- Embedding --
    pub embedding_model_fp: [u8; 16],

    // -- Status flags (see [`flags`]) --
    pub flags: u32,

    // -- Denormalized edge counters --
    pub edges_out_count: u32,
    pub edges_in_count: u32,

    // -- Opt-in dedup index back-reference --
    /// The row's dedup index digest — a keyed BLAKE3 of the content hash
    /// under the `(space, subject)` partition's own MAC key (§4c r1), never
    /// a bare content hash — iff this row was written by an ENCODE with
    /// `deduplicate = true`. The forget, restore and slot-reclamation apply
    /// paths read it back to address the matching `FINGERPRINTS` row in the
    /// same write txn as the tombstone, and the digest rather than the hash
    /// is what the row keeps for two reasons: the hash does not address the
    /// entry, and a bare content hash beside the row in the clear would be
    /// the membership oracle the keyed index exists not to be.
    /// `None` for the dedup-off path.
    pub content_hash: Option<[u8; 32]>,

    // -- Provenance: WAL position of the ENCODE that wrote this row --
    /// LSN of the `WalPayload::Encode` record that created this
    /// memory. `0` means "unknown".
    ///
    /// Only WAL recovery replay stamps a real LSN here. The live ENCODE
    /// apply path does not, so a row written while the engine was up
    /// carries `0` until a replay rewrites it.
    ///
    /// Surfaced on recall results as `MemoryResult.lsn`.
    pub encoded_at_lsn: u64,
}

/// Inclusive span of the known occurrence times of a summary's sources.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceTimeSpan {
    earliest: u64,
    latest: u64,
}

impl SourceTimeSpan {
    pub fn include(span: Option<Self>, time: u64) -> Self {
        span.map_or(
            Self {
                earliest: time,
                latest: time,
            },
            |span| Self {
                earliest: span.earliest.min(time),
                latest: span.latest.max(time),
            },
        )
    }

    pub fn earliest(self) -> u64 {
        self.earliest
    }

    pub fn latest(self) -> u64 {
        self.latest
    }
}

impl MemoryMetadata {
    pub fn with_sealed_speaker(mut self, sealed: Vec<u8>) -> Self {
        self.sealed_speaker = sealed;
        self
    }

    pub fn sealed_speaker(&self) -> &[u8] {
        &self.sealed_speaker
    }

    pub fn open_speaker(
        &self,
        keys: Option<&dyn super::entity_mention::SubjectDataKeys>,
    ) -> Result<Option<String>, super::memory_payload::MemoryPayloadError> {
        use super::memory_payload::{open_of_row, MemoryPayloadClass, MemoryPayloadError};

        if self.sealed_speaker.is_empty() {
            return Ok(None);
        }
        let sealed = crate::recovery::memory::decode_sealed_payload(&self.sealed_speaker)?;
        let plaintext = open_of_row(keys, self, MemoryPayloadClass::Speaker, &sealed)?;
        let speaker =
            std::str::from_utf8(&plaintext).map_err(|_| MemoryPayloadError::Unreadable)?;
        Ok(Some(speaker.to_owned()))
    }
    #[must_use]
    pub fn exchange_neighbours(&self) -> [Option<MemoryId>; 2] {
        self.exchange
            .map_or([None; 2], crate::space_exchange::Exchange::neighbours)
    }

    pub fn exchange(&self) -> Option<crate::space_exchange::Exchange> {
        self.exchange
    }

    pub fn set_exchange(&mut self, exchange: Option<crate::space_exchange::Exchange>) {
        self.exchange = exchange;
    }

    pub fn session_ordinal(&self) -> Option<u64> {
        self.session_ordinal
    }

    pub fn set_session_ordinal(&mut self, ordinal: u64) {
        self.session_ordinal = Some(ordinal);
    }

    pub fn with_source_time_span(mut self, span: SourceTimeSpan) -> Self {
        self.occurred_at_unix_nanos = Some(span.latest());
        self.source_time_span = Some(span);
        self
    }

    pub fn source_time_span(&self) -> Option<SourceTimeSpan> {
        self.source_time_span
    }

    /// Construct a fresh active memory row.
    ///
    /// Sets `flags = ACTIVE`; all temporal optionals are `None`; salience
    /// equals `salience_initial`; access count is 0; edge counts are 0.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new_active(
        memory_id: MemoryId,
        namespace_id: NamespaceId,
        space_id: SpaceId,
        session_id: SessionId,
        slot_id: u64,
        slot_version: u32,
        subject: Option<MemorySubject>,
        tier: TrustTier,
        kind: MemoryKind,
        embedding_model_fp: [u8; 16],
        salience_initial: f32,
        text_size: u32,
        created_at_unix_nanos: u64,
    ) -> Self {
        Self {
            memory_id_bytes: memory_id.to_be_bytes(),
            // Named, never defaulted. `None` is a decision the write path
            // makes explicitly — a delegated write names no end user — and
            // the all-zero knowledge-base subject cannot be spelled here at
            // all, so no row reaches storage with a subject nobody chose.
            subject_bytes: subject.map(MemorySubject::to_bytes),
            tier: crate::statement::resolve::tier_to_byte(tier),
            // The owning tenant — required, never defaulted. The server
            // derives it from the authenticated connection's `(namespace,
            // space)` scope and threads it here; a row can never be built
            // without naming its namespace (fail-closed by construction).
            namespace_id: namespace_id.raw(),
            space_id_bytes: space_id.into(),
            session_id: session_id.raw(),
            session_ordinal: None,
            exchange: None,
            slot_id,
            slot_version,
            kind: memory_kind_to_u8(kind),
            text_size,
            sealed_speaker: Vec::new(),
            created_at_unix_nanos,
            last_accessed_at_unix_nanos: created_at_unix_nanos,
            forgot_at_unix_nanos: None,
            tombstoned_at_unix_nanos: None,
            consolidated_at_unix_nanos: None,
            occurred_at_unix_nanos: None,
            source_time_span: None,
            salience: salience_initial,
            salience_initial,
            access_count: 0,
            embedding_model_fp,
            flags: flags::ACTIVE,
            edges_out_count: 0,
            edges_in_count: 0,
            content_hash: None,
            // 0 = "unknown LSN". Only WAL recovery replay stamps a real
            // value, via `with_encoded_at_lsn`.
            encoded_at_lsn: 0,
        }
    }

    /// Stamp the dedup index digest on this row. Set by the ENCODE apply
    /// path when the request opted in to dedup; the forget, restore and
    /// slot-reclamation apply paths read it back to address the matching
    /// `FINGERPRINTS` entry.
    pub fn with_content_hash(mut self, content_hash: [u8; 32]) -> Self {
        self.content_hash = Some(content_hash);
        self
    }

    /// Stamp the WAL LSN this memory was encoded at. Called only from
    /// WAL recovery replay, which knows the record's LSN; every other
    /// writer leaves the field at `0` (unknown).
    pub fn with_encoded_at_lsn(mut self, lsn: u64) -> Self {
        self.encoded_at_lsn = lsn;
        self
    }

    /// Stamp the client-supplied event time on this row. Builder-style so
    /// `new_active` defaults it to `None` and callers that don't have an
    /// event time (the common case) need not thread a value through.
    #[must_use]
    pub fn with_occurred_at(mut self, occurred_at_unix_nanos: Option<u64>) -> Self {
        self.occurred_at_unix_nanos = occurred_at_unix_nanos;
        self
    }

    // ---- Typed accessors for the brain-core fields ----

    #[must_use]
    pub fn memory_id(&self) -> MemoryId {
        MemoryId::from_be_bytes(self.memory_id_bytes)
    }

    #[must_use]
    pub fn space_id(&self) -> SpaceId {
        SpaceId::from(self.space_id_bytes)
    }

    #[must_use]
    pub fn namespace(&self) -> brain_core::NamespaceId {
        brain_core::NamespaceId::from(self.namespace_id)
    }

    #[must_use]
    pub fn session(&self) -> SessionId {
        SessionId(self.session_id)
    }

    pub fn kind(&self) -> Result<MemoryKind, BadMemoryKind> {
        memory_kind_from_u8(self.kind)
    }

    /// The subject this memory is filed under, or `None` when the write
    /// named no contributing end user (§3c).
    ///
    /// A stored all-zero subject is reported as `None` rather than as the
    /// knowledge-base subject: [`MemorySubject`] refuses that id at every
    /// construction site, so the bytes cannot have come from a write, and
    /// treating them as a subject would hand an erasure a key to destroy
    /// that nothing is sealed under.
    #[must_use]
    pub fn subject(&self) -> Option<SubjectId> {
        self.subject_bytes
            .map(SubjectId::from_bytes)
            .filter(|s| !s.is_knowledge_base())
    }

    /// The provenance tier of this memory's content (§12a).
    pub fn tier(&self) -> Result<TrustTier, BadTrustTier> {
        crate::statement::resolve::tier_from_byte(self.tier).ok_or(BadTrustTier::Invalid(self.tier))
    }

    // ---- Flag helpers ----

    #[must_use]
    pub fn is_active(&self) -> bool {
        self.flags & flags::ACTIVE != 0
    }
    #[must_use]
    pub fn is_tombstoned(&self) -> bool {
        !self.is_active()
    }
    #[must_use]
    pub fn is_pinned(&self) -> bool {
        self.flags & flags::PINNED != 0
    }
    #[must_use]
    pub fn is_hard_forgotten(&self) -> bool {
        self.flags & flags::HARD_FORGOTTEN != 0
    }
    #[must_use]
    pub fn is_stale(&self) -> bool {
        self.flags & flags::STALE != 0
    }

    /// Set or clear a flag bit (or combination via `|`).
    pub fn set_flag(&mut self, mask: u32, on: bool) {
        if on {
            self.flags |= mask;
            if mask & flags::HARD_FORGOTTEN != 0 {
                self.sealed_speaker = Vec::new();
            }
        } else {
            self.flags &= !mask;
        }
    }
}

// ---------------------------------------------------------------------------
// redb::Value impl (rkyv-backed; deserialize-on-read).
// ---------------------------------------------------------------------------

/// Raw archive access for readers that must report corrupt rows.
pub const RAW_MEMORIES_TABLE: TableDefinition<
    'static,
    [u8; 16],
    super::ArchiveBytes<MemoryMetadata>,
> = TableDefinition::new("memories");

/// Decode a stored memory with its durable row address.
pub fn decode_memory_row(
    key: [u8; 16],
    bytes: &[u8],
) -> Result<MemoryMetadata, super::StoredRowDecodeError> {
    decode_memory(bytes)
        .map_err(|source| super::StoredRowDecodeError::new("memories", &key, source))
}

fn decode_memory(bytes: &[u8]) -> Result<MemoryMetadata, rkyv::rancor::Error> {
    let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
    aligned.extend_from_slice(bytes);
    rkyv::from_bytes::<MemoryMetadata, rkyv::rancor::Error>(&aligned)
}

impl redb::Value for MemoryMetadata {
    type SelfType<'a> = MemoryMetadata;
    type AsBytes<'a> = Vec<u8>;

    fn fixed_width() -> Option<usize> {
        // rkyv-encoded bytes have alignment-driven variability; not fixed.
        None
    }

    fn from_bytes<'a>(data: &'a [u8]) -> Self::SelfType<'a>
    where
        Self: 'a,
    {
        decode_memory(data)
            .expect("MemoryMetadata bytes failed rkyv validation; redb file is corrupt")
    }

    fn as_bytes<'a, 'b: 'a>(value: &'a Self::SelfType<'b>) -> Self::AsBytes<'a>
    where
        Self: 'a,
        Self: 'b,
    {
        rkyv::to_bytes::<rkyv::rancor::Error>(value)
            .expect("MemoryMetadata is rkyv-serializable")
            .into_vec()
    }

    fn type_name() -> redb::TypeName {
        redb::TypeName::new("brain_metadata::MemoryMetadata")
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
    use redb::{Database, ReadableDatabase};

    #[test]
    fn memories_table_refuses_a_foreign_value_type() {
        const FOREIGN_MEMORIES: TableDefinition<[u8; 16], u64> = TableDefinition::new("memories");

        let dir = tempfile::tempdir().unwrap();
        let db = Database::create(dir.path().join("memories.redb")).unwrap();
        let txn = db.begin_write().unwrap();
        txn.open_table(FOREIGN_MEMORIES).unwrap();
        txn.commit().unwrap();

        assert!(matches!(
            db.begin_read().unwrap().open_table(MEMORIES_TABLE),
            Err(redb::TableError::TableTypeMismatch(_))
        ));
    }

    #[test]
    fn effective_memory_subject_uses_the_authoritative_knowledge_space() {
        let namespace = NamespaceId::from(7);
        let knowledge = SpaceId::from(crate::knowledge_space(namespace.raw()));
        let other_knowledge = SpaceId::from(crate::knowledge_space(8));
        let exact_subject = SubjectId::from_bytes([9; 16]);
        let reserved_subject = SubjectId::from_bytes([0; 16]);

        for candidate in [None, Some(exact_subject), Some(reserved_subject)] {
            assert_eq!(
                MemorySubject::for_scope(namespace, knowledge, candidate),
                Ok(None)
            );
        }
        assert_eq!(
            MemorySubject::for_scope(namespace, other_knowledge, Some(exact_subject)),
            Ok(Some(MemorySubject::new(exact_subject).unwrap()))
        );
    }

    #[test]
    fn effective_memory_subject_validates_ordinary_space_candidates() {
        let namespace = NamespaceId::from(7);
        let ordinary = SpaceId::from([8; 16]);
        let subject = SubjectId::from_bytes([9; 16]);
        assert_eq!(
            MemorySubject::for_scope(namespace, ordinary, None),
            Ok(None)
        );
        assert_eq!(
            MemorySubject::for_scope(namespace, ordinary, Some(subject)),
            Ok(Some(MemorySubject::new(subject).unwrap()))
        );
        assert_eq!(
            MemorySubject::for_scope(namespace, ordinary, Some(SubjectId::from_bytes([0; 16]))),
            Err(SubjectRefused::KnowledgeBase)
        );
    }

    fn aid(byte: u8) -> SpaceId {
        let mut b = [0u8; 16];
        b[15] = byte;
        b.into()
    }

    fn sample(slot: u64) -> MemoryMetadata {
        MemoryMetadata::new_active(
            MemoryId::pack(1, slot, 1),
            NamespaceId::SYSTEM,
            aid(slot as u8),
            SessionId(0xCAFE),
            slot,
            1,
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0xAB; 16],
            0.5,
            42,
            1_700_000_000_000_000_000,
        )
    }

    fn fresh_db(dir: &tempfile::TempDir) -> Database {
        Database::create(dir.path().join("test.redb")).expect("create redb")
    }

    // ----- Round-trip ----------------------------------------------------

    #[test]
    fn insert_and_get_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let m = sample(7);
        let key = m.memory_id_bytes;

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
            t.insert(&key, &m).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let row = t.get(&key).unwrap().expect("row present");
        assert_eq!(row.value(), m);
    }

    // ----- Flag + type logic (no DB) ------------------------------------

    #[test]
    fn flag_bit_manipulation() {
        let mut m = sample(1);
        assert!(m.is_active());
        m.set_flag(flags::ACTIVE, false);
        assert!(!m.is_active());
        assert!(m.is_tombstoned());

        m.set_flag(flags::PINNED, true);
        assert!(m.is_pinned());
        assert!(!m.is_active()); // unaffected

        m.set_flag(flags::HARD_FORGOTTEN | flags::STALE, true);
        assert!(m.is_hard_forgotten());
        assert!(m.is_stale());
    }

    // ----- Keyset pagination: exclusive resume in both directions --------

    #[test]
    fn timeline_pagination_no_duplicates_both_directions() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let ns = NamespaceId::SYSTEM;
        let mut space_b = [0u8; 16];
        space_b[15] = 0x55;
        let space: SpaceId = space_b.into();
        const N: u64 = 25;
        const BASE: u64 = 1_700_000_000_000_000_000;

        let wtxn = db.begin_write().unwrap();
        {
            let mut mt = wtxn.open_table(MEMORIES_TABLE).unwrap();
            let mut tt = wtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
            for i in 0..N {
                // Reproduce the real write-path hazard: the timeline index key
                // and the memory row are stamped from SEPARATE `created_at`
                // reads a few nanos apart, so the key's created_at is NOT the
                // row's created_at. A resume cursor reconstructed from the
                // row's fields would then miss the real key and the descending
                // page would re-emit its boundary row. The key is built with
                // `key_created`; the row stores `row_created` (offset by +37).
                let key_created = BASE + i * 1_000;
                let row_created = key_created + 37;
                let m = MemoryMetadata::new_active(
                    MemoryId::pack(1, i, 1),
                    ns,
                    space,
                    SessionId(0),
                    i,
                    1,
                    None,
                    brain_core::TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0xAB; 16],
                    0.5,
                    42,
                    row_created,
                );
                mt.insert(&m.memory_id_bytes, &m).unwrap();
                let tk = space_timeline_key(
                    m.namespace_id,
                    m.space_id_bytes,
                    key_created, // deliberately != m.created_at_unix_nanos
                    m.session_id,
                    m.memory_id_bytes,
                );
                tt.insert(tk.as_slice(), &()).unwrap();
            }
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let scope = RowScope::from_bytes(ns.raw(), space_b);
        let filter = MemoryTimelineFilter {
            salience_max: 1.0,
            ..Default::default()
        };

        // A full keyset walk must return every row exactly once regardless of
        // direction, even when the index key and row disagree on creation time.
        for descending in [false, true] {
            let mut ids: Vec<[u8; 16]> = Vec::new();
            let mut after: Option<[u8; SPACE_TIMELINE_KEY_LEN]> = None;
            loop {
                let page = memory_timeline_page(
                    &rtxn,
                    scope,
                    descending,
                    after.as_ref().map(|k| k.as_slice()),
                    10,
                    &filter,
                )
                .unwrap();
                for (_, row) in &page.rows {
                    ids.push(row.memory_id_bytes);
                }
                if !page.has_more {
                    break;
                }
                after = page.rows.last().map(|(key, _)| *key);
            }
            let unique: std::collections::HashSet<_> = ids.iter().collect();
            assert_eq!(
                ids.len(),
                N as usize,
                "descending={descending}: returned {} rows, expected {N}",
                ids.len()
            );
            assert_eq!(
                unique.len(),
                N as usize,
                "descending={descending}: {} duplicate rows",
                ids.len() - unique.len()
            );
        }
    }

    #[test]
    fn brain_core_type_round_trip() {
        let memory_id = MemoryId::pack(7, 0x1234_5678, 42);
        let space_id = aid(0x33);
        let context = SessionId(99);

        let m = MemoryMetadata::new_active(
            memory_id,
            NamespaceId::SYSTEM,
            space_id,
            context,
            0x1234_5678,
            42,
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Semantic,
            [0; 16],
            0.5,
            0,
            0,
        );
        assert_eq!(m.memory_id(), memory_id);
        assert_eq!(m.space_id(), space_id);
        assert_eq!(m.session(), context);
        assert_eq!(m.kind().unwrap(), MemoryKind::Semantic);
    }
}
