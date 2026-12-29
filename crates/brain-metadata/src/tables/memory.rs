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

use std::num::NonZeroUsize;
use std::ops::{Bound, ControlFlow};

use brain_core::nodes::relation::ValidityInterval;
use brain_core::nodes::{CreatedAt, SourceContext};
use brain_core::time::TimePoint;
use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier};
use brain_storage::wal::payload::SEALED_PAYLOAD_MAX;
use redb::{
    ReadTransaction, ReadableTable, StorageError, Table, TableDefinition, WriteTransaction,
};

use crate::memory_kind_byte::{memory_kind_from_u8, memory_kind_to_u8};
use crate::recovery::memory::decode_sealed_payload;
use crate::snapshot::{version_storage_error, GraphVersionEdits};
use crate::space_stats::{ordered_time, PrefixWriter, TimeIndex};
use crate::tables::entity_mention::SubjectId;
use crate::tables::memory_payload::{
    open_source_context, MemoryKeying, MemoryPayload, MemoryPayloadError,
};
use crate::tables::scope::RowScope;
use crate::{
    RecordStamp, VersionDisposition, VersionImage, VersionRow, VersionStoreError, VersionWriter,
};

/// The first Unix nanosecond at which the tombstone is no longer restorable.
pub const fn restore_deadline(tombstoned_at_unix_nanos: u64, grace_nanos: u64) -> u64 {
    tombstoned_at_unix_nanos.saturating_add(grace_nanos)
}

// ---------------------------------------------------------------------------
// Table definition.
// ---------------------------------------------------------------------------

/// The `memories` table. Key is the `MemoryId`'s 16-byte big-endian wire
/// form; value is [`MemoryMetadata`].
pub const MEMORIES_TABLE: TableDefinition<'static, [u8; 16], MemoryMetadata> =
    TableDefinition::new("memories");

/// Secondary timeline index keyed `(namespace_id BE bytes, space_id_bytes,
/// ingested_at (unix nanos) BE bytes, memory_id BE bytes, session_id BE
/// bytes)` → `()`.
///
/// Arrival order of a space's memories: range scans order rows by ingestion
/// instant, then by memory ID within each instant; the trailing session ID
/// names each row's session. Session-turn reads, memory listing and recall
/// windows over ingestion time read it. Event-time order, which `FollowedBy`
/// links follow, is a different index (`space_link`'s succession index).
///
/// On encode commit the writer inserts a row here; on forget / tombstone the
/// writer deletes it, and a restore inserts it again.
pub const MEMORIES_BY_SPACE_TIMELINE_TABLE: TableDefinition<'static, &[u8], ()> =
    TableDefinition::new("memories_by_space_timeline");

/// Encoded length:
/// `namespace(4) + space(16) + ingested_at(8) + memory_id(16) + session(8)`.
/// The leading `namespace_id` makes each tenant's timeline a contiguous
/// keyspace, so a scan for one `(namespace, space)` never traverses
/// another tenant's rows.
pub const SPACE_TIMELINE_KEY_LEN: usize = 4 + 16 + 8 + 16 + 8;

/// Pack the discriminators into the canonical key bytes.
/// `ingested_at` is encoded big-endian so a redb range
/// scan in lexicographic order yields chronological order.
#[must_use]
pub fn space_timeline_key(
    namespace_id: u32,
    space_id_bytes: [u8; 16],
    ingested_at: u64,
    session_id: u64,
    memory_id_bytes: [u8; 16],
) -> [u8; SPACE_TIMELINE_KEY_LEN] {
    let mut k = [0u8; SPACE_TIMELINE_KEY_LEN];
    k[0..4].copy_from_slice(&namespace_id.to_be_bytes());
    k[4..20].copy_from_slice(&space_id_bytes);
    k[20..28].copy_from_slice(&ingested_at.to_be_bytes());
    k[28..44].copy_from_slice(&memory_id_bytes);
    k[44..52].copy_from_slice(&session_id.to_be_bytes());
    k
}

/// File or remove an ingestion-time posting and its count together.
pub fn set_timeline_posting(
    txn: &WriteTransaction,
    key: &[u8; SPACE_TIMELINE_KEY_LEN],
    insert: bool,
) -> Result<(), SaidAtIndexError> {
    let mut timeline = txn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)?;
    let existed = if insert {
        timeline.insert(key.as_slice(), ())?.is_some()
    } else {
        timeline.remove(key.as_slice())?.is_some()
    };
    if existed != insert {
        let ns = u32::from_be_bytes(key[..4].try_into().expect("four namespace bytes"));
        let space = key[4..20].try_into().expect("sixteen space bytes");
        PrefixWriter::open(txn)?.change_time(
            RowScope::from_bytes(ns, space),
            TimeIndex::Ingested,
            space_timeline_created_at(key),
            insert,
        )?;
    }
    Ok(())
}

/// Decode the creation timestamp in Unix nanoseconds.
#[must_use]
pub fn space_timeline_created_at(key: &[u8; SPACE_TIMELINE_KEY_LEN]) -> u64 {
    u64::from_be_bytes(key[20..28].try_into().expect("eight timestamp bytes"))
}

/// Decode the session identifier.
#[must_use]
pub fn space_timeline_session_id(key: &[u8; SPACE_TIMELINE_KEY_LEN]) -> u64 {
    u64::from_be_bytes(key[44..52].try_into().expect("eight session bytes"))
}

/// Decode the memory identifier bytes.
#[must_use]
pub fn space_timeline_memory_id(key: &[u8; SPACE_TIMELINE_KEY_LEN]) -> [u8; 16] {
    key[28..44].try_into().expect("sixteen memory ID bytes")
}

/// Timeline rows one [`session_predecessors`] call reads at most, whatever
/// the session holds: other sessions' rows interleave with the session's own.
pub const SESSION_PREDECESSOR_SCAN_ROWS: usize = 256;

/// The memories of `row`'s session in its space that were ingested before
/// `row`, newest first, at most `limit` of them, among the last
/// [`SESSION_PREDECESSOR_SCAN_ROWS`] timeline rows before it. A memory with no
/// session (`0`) has none. A memory named here may since have been forgotten
/// or belong to another subject; the caller reads each one's live row.
///
/// # Errors
/// Storage errors from the timeline index.
pub fn session_predecessors(
    txn: &ReadTransaction,
    id: MemoryId,
    row: &MemoryMetadata,
    limit: usize,
) -> Result<Vec<MemoryId>, redb::Error> {
    let timeline = txn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)?;
    session_neighbours(&timeline, id, row, limit, SessionSide::Before)
}

/// Which side of a memory [`session_neighbours`] reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionSide {
    /// Ingested before the memory, newest first.
    Before,
    /// Ingested after the memory, oldest first.
    After,
}

/// The memories of `row`'s session in its space ingested on `side` of `row`,
/// nearest first, at most `limit` of them, among the
/// [`SESSION_PREDECESSOR_SCAN_ROWS`] timeline rows nearest it. A memory with
/// no session (`0`) has none. A memory named here may since have been
/// forgotten or belong to another subject; the caller reads each one's live
/// row.
///
/// # Errors
/// Storage errors from the timeline index.
pub fn session_neighbours(
    timeline: &impl ReadableTable<&'static [u8], ()>,
    id: MemoryId,
    row: &MemoryMetadata,
    limit: usize,
    side: SessionSide,
) -> Result<Vec<MemoryId>, redb::Error> {
    if row.session_id == brain_core::SessionId::NONE.raw() || limit == 0 {
        return Ok(Vec::new());
    }
    let own = space_timeline_key(
        row.namespace_id,
        row.space_id_bytes,
        row.ingested_at,
        row.session_id,
        id.to_be_bytes(),
    );
    let before = space_timeline_key(
        row.namespace_id,
        row.space_id_bytes,
        row.ingested_at,
        0,
        id.to_be_bytes(),
    );
    let lower = space_timeline_prefix_space(row.namespace_id, row.space_id_bytes);
    let mut upper = [0xff; SPACE_TIMELINE_KEY_LEN];
    upper[..lower.len()].copy_from_slice(&lower);
    let rows: Box<dyn Iterator<Item = _>> = match side {
        SessionSide::Before => Box::new(timeline.range(lower.as_slice()..before.as_slice())?.rev()),
        SessionSide::After => Box::new(timeline.range((
            Bound::Excluded(own.as_slice()),
            Bound::Included(upper.as_slice()),
        ))?),
    };
    let mut found = Vec::with_capacity(limit);
    for entry in rows.take(SESSION_PREDECESSOR_SCAN_ROWS) {
        let (key, _) = entry?;
        let Ok(key) = <&[u8; SPACE_TIMELINE_KEY_LEN]>::try_from(key.value()) else {
            continue;
        };
        if space_timeline_session_id(key) != row.session_id {
            continue;
        }
        found.push(MemoryId::from_be_bytes(space_timeline_memory_id(key)));
        if found.len() == limit {
            break;
        }
    }
    Ok(found)
}

/// Said-at index keyed `(namespace_id BE bytes, space_id_bytes, said-at
/// instant (signed Unix nanos, order-preserving) BE bytes, memory_id BE
/// bytes)` → `()`.
///
/// Names every memory row of the space whose source states when it was said,
/// in said-at order, so a time window over one `(namespace, space)` is one
/// range scan. An entry lives while its row carries the instant: the encode
/// apply files it, a FORGET drops it and a restore files it again, and every
/// path that deletes the row deletes it. A reader still checks each named
/// memory against its live row.
pub const MEMORIES_BY_SPACE_SAID_AT_TABLE: TableDefinition<'static, &[u8], ()> =
    TableDefinition::new("memories_by_space_said_at");

/// Encoded length: `namespace(4) + space(16) + said_at(8) + memory_id(16)`.
pub const SPACE_SAID_AT_KEY_LEN: usize = 4 + 16 + 8 + 16;

/// When a memory's source says it was said, as one instant: an instant as
/// stated, a calendar time shifted by its written UTC offset, and a calendar
/// time with no offset read as UTC (the same rule said-at ordering and set
/// dating use). `None` when the source names no time or the instant falls
/// outside the signed 64-bit nanosecond range (years 1677 to 2262).
#[must_use]
pub fn said_at_instant(source: &SourceContext) -> Option<i64> {
    i64::try_from(source.created_at()?.timeline_nanos()).ok()
}

/// The span a stated time covers at its stated precision, `[from, until)` in
/// signed Unix nanoseconds on the same timeline as [`said_at_instant`]: the
/// calendar bucket (day, month, season, …) holding the stated value, shifted
/// by the written UTC offset like the instant is. `None` when the bucket falls
/// outside the signed 64-bit nanosecond range.
///
/// - Chat stamped `2026-03-09`, Day precision → `[2026-03-09T00:00Z,
///   2026-03-10T00:00Z)`.
/// - Sensor reading at `2026-03-09T10:00:05Z`, Second precision →
///   `[10:00:05Z, 10:00:06Z)`.
#[must_use]
pub fn said_within(stated: &CreatedAt) -> Option<[i64; 2]> {
    use brain_core::time::{resolve_absolute, Bound as TimeBound, EventTime, TimeExpression};

    let quote = brain_core::time::Span::new(0, 1).ok()?;
    let EventTime::Resolved { interval, .. } = resolve_absolute(&TimeExpression::absolute(
        stated.value(),
        stated.precision(),
        quote,
    )) else {
        return None;
    };
    let shift = match stated.value() {
        TimePoint::Civil(civil) => stated.timeline_nanos() - civil.utc_nanos(),
        TimePoint::Instant(_) => 0,
    };
    let nanos = |bound: TimeBound| match bound.point()? {
        TimePoint::Instant(nanos) => i64::try_from(nanos).ok(),
        TimePoint::Civil(civil) => i64::try_from(civil.utc_nanos() + shift).ok(),
    };
    let from = nanos(interval.start())?;
    let until = nanos(interval.end())?;
    (from < until).then_some([from, until])
}

/// When a memory's event happened, as its space's timeline orders it.
///
/// A memory whose source states when it was said happened at that instant,
/// known only to the span its precision covers. A memory whose source states
/// no time happened when it arrived: its ingestion instant is its event time,
/// exact to the nanosecond.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryEventTime {
    at: i64,
    from: i64,
    until: i64,
}

impl MemoryEventTime {
    /// An event at `at` known within `[from, until)`; `None` unless
    /// `from <= at < until`.
    #[must_use]
    pub fn new(at: i64, from: i64, until: i64) -> Option<Self> {
        (from <= at && at < until).then_some(Self { at, from, until })
    }

    /// The event time of a memory whose source states no time: its arrival
    /// instant, exact to the nanosecond.
    #[must_use]
    pub fn arrival(ingested_at: u64) -> Self {
        let at = i64::try_from(ingested_at).unwrap_or(i64::MAX);
        Self {
            at,
            from: at,
            until: at.saturating_add(1),
        }
    }

    /// The instant the timeline orders this event at.
    #[must_use]
    pub const fn at(&self) -> i64 {
        self.at
    }

    /// The first instant the event may have happened at.
    #[must_use]
    pub const fn from(&self) -> i64 {
        self.from
    }

    /// The first instant after every instant the event may have happened at.
    #[must_use]
    pub const fn until(&self) -> i64 {
        self.until
    }

    /// Whether neither event can be said to come before the other: their
    /// spans overlap, so the two are equal at the coarser of their
    /// precisions.
    ///
    /// - Two messages stamped the same day at Day precision → `true`.
    /// - A message stamped `09:00:01` and one stamped `09:00:02`, both at
    ///   Second precision → `false`.
    #[must_use]
    pub const fn overlaps(&self, other: &Self) -> bool {
        self.from < other.until && other.from < self.until
    }

    /// Nanoseconds from `earlier`'s instant to this one; zero when this one
    /// is not later.
    #[must_use]
    pub fn gap_since(&self, earlier: &Self) -> u64 {
        let gap = i128::from(self.at) - i128::from(earlier.at);
        u64::try_from(gap.max(0)).unwrap_or(u64::MAX)
    }
}

/// Why a said-at index read or write could not complete.
#[derive(thiserror::Error, Debug)]
pub enum SaidAtIndexError {
    #[error("said-at index table: {0}")]
    Table(#[from] redb::TableError),
    #[error("said-at index storage: {0}")]
    Storage(#[from] redb::StorageError),
}

/// One memory's entry in [`MEMORIES_BY_SPACE_SAID_AT_TABLE`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SaidAtKey([u8; SPACE_SAID_AT_KEY_LEN]);

impl SaidAtKey {
    /// The entry `row` occupies; `None` for a row with no said-at instant.
    #[must_use]
    pub fn of(row: &MemoryMetadata) -> Option<Self> {
        let said_at = row.said_at_unix_nanos?;
        let mut key = [0u8; SPACE_SAID_AT_KEY_LEN];
        key[..20].copy_from_slice(&said_at_scope_prefix(row.namespace_id, row.space_id_bytes));
        key[20..28].copy_from_slice(&ordered_instant(said_at));
        key[28..44].copy_from_slice(&row.memory_id_bytes);
        Some(Self(key))
    }

    /// File the entry. Idempotent.
    ///
    /// # Errors
    /// The redb failure that stopped the write.
    pub fn put(&self, wtxn: &WriteTransaction) -> Result<(), SaidAtIndexError> {
        if wtxn
            .open_table(MEMORIES_BY_SPACE_SAID_AT_TABLE)?
            .insert(self.0.as_slice(), ())?
            .is_none()
        {
            self.change_count(wtxn, true)?;
        }
        Ok(())
    }

    /// Drop the entry. No-op when absent.
    ///
    /// # Errors
    /// The redb failure that stopped the write.
    pub fn remove(&self, wtxn: &WriteTransaction) -> Result<(), SaidAtIndexError> {
        if wtxn
            .open_table(MEMORIES_BY_SPACE_SAID_AT_TABLE)?
            .remove(self.0.as_slice())?
            .is_some()
        {
            self.change_count(wtxn, false)?;
        }
        Ok(())
    }

    fn change_count(&self, txn: &WriteTransaction, insert: bool) -> Result<(), StorageError> {
        let ns = u32::from_be_bytes(self.0[..4].try_into().expect("four namespace bytes"));
        let space = self.0[4..20].try_into().expect("sixteen space bytes");
        PrefixWriter::open(txn)?.change_time(
            RowScope::from_bytes(ns, space),
            TimeIndex::Said,
            ordered_time(self.said_at_unix_nanos()),
            insert,
        )
    }

    #[must_use]
    pub fn said_at_unix_nanos(&self) -> i64 {
        instant_of_ordered(self.0[20..28].try_into().expect("eight instant bytes"))
    }

    #[must_use]
    pub fn memory_id(&self) -> MemoryId {
        MemoryId::from_be_bytes(self.0[28..44].try_into().expect("sixteen memory ID bytes"))
    }
}

/// The memories one said-at range scan named, in said-at order.
#[derive(Debug, Default)]
pub struct SaidAtScan {
    memories: Vec<(MemoryId, i64)>,
    complete: bool,
}

impl SaidAtScan {
    /// Each named memory and its said-at instant. A memory named here may
    /// since have been forgotten or belong to another subject; the caller
    /// reads each one's live row.
    #[must_use]
    pub fn memories(&self) -> &[(MemoryId, i64)] {
        &self.memories
    }

    /// Whether the scan named every entry of the range; `false` when the
    /// budget ran out first.
    #[must_use]
    pub const fn complete(&self) -> bool {
        self.complete
    }
}

/// The memories of `scope` said at or after `from` and before `until`, at
/// most `budget` of them. An open bound reaches the end of the space's
/// timeline. Work is proportional to the entries named, never to the
/// space's size.
///
/// # Errors
/// Storage errors from the said-at index.
pub fn memories_said_between(
    txn: &ReadTransaction,
    scope: RowScope,
    from: Option<i64>,
    until: Option<i64>,
    budget: NonZeroUsize,
) -> Result<SaidAtScan, SaidAtIndexError> {
    if until.is_some_and(|until| until <= from.unwrap_or(i64::MIN)) {
        return Ok(SaidAtScan {
            memories: Vec::new(),
            complete: true,
        });
    }
    let prefix = said_at_scope_prefix(scope.namespace_id, scope.space_id_bytes);
    let bound = |instant: i64| {
        let mut key = [0u8; 28];
        key[..20].copy_from_slice(&prefix);
        key[20..].copy_from_slice(&ordered_instant(instant));
        key
    };
    let lower = bound(from.unwrap_or(i64::MIN));
    let upper: Option<Vec<u8>> = match until {
        Some(until) => Some(bound(until).to_vec()),
        None => next_prefix(&prefix).map(|next| next.to_vec()),
    };
    let table = txn.open_table(MEMORIES_BY_SPACE_SAID_AT_TABLE)?;
    let mut scan = SaidAtScan {
        memories: Vec::new(),
        complete: true,
    };
    let entries = match upper.as_deref() {
        Some(upper) => table.range(lower.as_slice()..upper)?,
        None => table.range(lower.as_slice()..)?,
    };
    for entry in entries {
        let (key, _) = entry?;
        let Ok(key) = <[u8; SPACE_SAID_AT_KEY_LEN]>::try_from(key.value()) else {
            continue;
        };
        if scan.memories.len() == budget.get() {
            scan.complete = false;
            break;
        }
        let key = SaidAtKey(key);
        scan.memories
            .push((key.memory_id(), key.said_at_unix_nanos()));
    }
    Ok(scan)
}

fn said_at_scope_prefix(namespace_id: u32, space_id_bytes: [u8; 16]) -> [u8; 20] {
    let mut prefix = [0u8; 20];
    prefix[..4].copy_from_slice(&namespace_id.to_be_bytes());
    prefix[4..].copy_from_slice(&space_id_bytes);
    prefix
}

/// The smallest key greater than every key that starts with `prefix`.
fn next_prefix(prefix: &[u8; 20]) -> Option<[u8; 20]> {
    let mut next = *prefix;
    for byte in next.iter_mut().rev() {
        if *byte == u8::MAX {
            *byte = 0;
        } else {
            *byte += 1;
            return Some(next);
        }
    }
    None
}

/// Big-endian bytes that sort as the signed instant does.
fn ordered_instant(instant: i64) -> [u8; 8] {
    ordered_time(instant).to_be_bytes()
}

fn instant_of_ordered(bytes: [u8; 8]) -> i64 {
    (u64::from_be_bytes(bytes) ^ (1 << 63)) as i64
}

/// Prefix matching every row for a `(namespace, space)` — useful for
/// cleanup and for the in-context worker scan that further narrows by
/// `ingested_at`.
#[must_use]
pub fn space_timeline_prefix_space(namespace_id: u32, space_id_bytes: [u8; 16]) -> [u8; 20] {
    let mut p = [0u8; 20];
    p[0..4].copy_from_slice(&namespace_id.to_be_bytes());
    p[4..20].copy_from_slice(&space_id_bytes);
    p
}

/// Prefix matching every row for (namespace, space, ingested_at) — useful for
/// the worker's "what was the predecessor" probe (a backward range scan
/// stops at the first key strictly less than the prefix).
#[must_use]
pub fn space_timeline_prefix_space_time(
    namespace_id: u32,
    space_id_bytes: [u8; 16],
    ingested_at: u64,
) -> [u8; 28] {
    let mut p = [0u8; 28];
    p[0..4].copy_from_slice(&namespace_id.to_be_bytes());
    p[4..20].copy_from_slice(&space_id_bytes);
    p[20..28].copy_from_slice(&ingested_at.to_be_bytes());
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

/// Highest memory key held by this exact scope in the current snapshot.
pub fn memory_scope_upper(
    txn: &ReadTransaction,
    scope: RowScope,
) -> Result<Option<MemoryId>, MemoryScopeIndexError> {
    let members = txn.open_table(MEMORIES_BY_SCOPE_TABLE)?;
    let first = (scope.namespace_id, scope.space_id_bytes, [0; 16]);
    let last = (scope.namespace_id, scope.space_id_bytes, [u8::MAX; 16]);
    let mut range = members.range(first..=last)?;
    let last_member = range.next_back().transpose()?;
    Ok(last_member.map(|(key, _)| MemoryId::from_be_bytes(key.value().2)))
}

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
    #[error("timeline cursor is outside the requested space")]
    CursorOutsideScope,
    #[error("invalid timeline index key length")]
    InvalidTimelineKey,
}

/// Row-level predicates applied during a [`memory_timeline_page`] scan.
/// Time bounds use the ingestion clock that orders the timeline index.
#[derive(Clone, Debug, Default)]
pub struct MemoryTimelineFilter {
    /// Empty = all kinds; otherwise only these raw kind bytes (0/1/2) pass.
    pub kinds: Vec<u8>,
    /// When false, tombstoned rows are skipped.
    pub include_tombstoned: bool,
    /// Inclusive `ingested_at` lower bound (unix-nanos); `None` = no bound.
    pub ingested_from: Option<u64>,
    /// Inclusive `ingested_at` upper bound (unix-nanos); `None` = no bound.
    pub ingested_to: Option<u64>,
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
        if let Some(from) = self.ingested_from {
            if row.ingested_at < from {
                return false;
            }
        }
        if let Some(to) = self.ingested_to {
            if row.ingested_at > to {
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
/// scan peeks one row past the limit to set it). Equal ingestion times
/// are ordered by memory ID in the scan direction.
pub fn memory_timeline_page(
    rtxn: &ReadTransaction,
    scope: RowScope,
    descending: bool,
    after_key: Option<&[u8]>,
    limit: usize,
    filter: &MemoryTimelineFilter,
) -> Result<MemoryTimelinePage, MemoryListError> {
    let mut rows = Vec::with_capacity(limit.min(128));
    let progress = walk_timeline(rtxn, scope, descending, after_key, None, |key, row| {
        if filter.admits(&row) {
            if rows.len() == limit {
                return Ok(ControlFlow::Break(()));
            }
            rows.push((key, row));
        }
        Ok(ControlFlow::Continue(()))
    })?;
    Ok(MemoryTimelinePage {
        rows,
        has_more: progress.end == MemoryTimelineEnd::VisitorStopped,
    })
}

/// Why a timeline walk ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryTimelineEnd {
    Exhausted,
    VisitBudget,
    VisitorStopped,
}

/// Progress in the timeline index, including rejected candidates.
#[derive(Debug)]
pub struct MemoryTimelineWalk {
    visited: usize,
    last_visited_key: Option<[u8; SPACE_TIMELINE_KEY_LEN]>,
    last_processed_key: Option<[u8; SPACE_TIMELINE_KEY_LEN]>,
    end: MemoryTimelineEnd,
}

impl MemoryTimelineWalk {
    pub fn visited(&self) -> usize {
        self.visited
    }

    /// Last index entry visited, including a row that stopped the visitor.
    pub fn last_visited_key(&self) -> Option<&[u8; SPACE_TIMELINE_KEY_LEN]> {
        self.last_visited_key.as_ref()
    }

    /// Exclusive resume key. A row that stopped the visitor remains eligible
    /// for the next walk.
    pub fn last_processed_key(&self) -> Option<&[u8; SPACE_TIMELINE_KEY_LEN]> {
        self.last_processed_key.as_ref()
    }

    /// Creation time encoded in the last fully processed index key.
    pub fn scanned_through(&self) -> Option<u64> {
        self.last_processed_key
            .as_ref()
            .map(space_timeline_created_at)
    }

    pub fn end(&self) -> MemoryTimelineEnd {
        self.end
    }
}

/// Walk one exact space in the supplied read transaction's generation.
/// Each index entry spends a visit, including rejected or absent rows.
/// A visitor break leaves the current key unprocessed. The budget stops the
/// walk without reading ahead to check for exhaustion.
pub fn walk_memory_timeline(
    rtxn: &ReadTransaction,
    scope: RowScope,
    descending: bool,
    after_key: Option<&[u8; SPACE_TIMELINE_KEY_LEN]>,
    budget: NonZeroUsize,
    visit: impl FnMut(
        [u8; SPACE_TIMELINE_KEY_LEN],
        MemoryMetadata,
    ) -> Result<ControlFlow<()>, MemoryListError>,
) -> Result<MemoryTimelineWalk, MemoryListError> {
    let prefix = space_timeline_prefix_space(scope.namespace_id, scope.space_id_bytes);
    if after_key.is_some_and(|key| !key.starts_with(&prefix)) {
        return Err(MemoryListError::CursorOutsideScope);
    }
    walk_timeline(
        rtxn,
        scope,
        descending,
        after_key.map(|key| key.as_slice()),
        Some(budget),
        visit,
    )
}

fn walk_timeline(
    rtxn: &ReadTransaction,
    scope: RowScope,
    descending: bool,
    after_key: Option<&[u8]>,
    budget: Option<NonZeroUsize>,
    mut visit: impl FnMut(
        [u8; SPACE_TIMELINE_KEY_LEN],
        MemoryMetadata,
    ) -> Result<ControlFlow<()>, MemoryListError>,
) -> Result<MemoryTimelineWalk, MemoryListError> {
    let timeline_t = rtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)?;
    let memories_t = rtxn.open_table(MEMORIES_TABLE)?;
    let prefix = space_timeline_prefix_space(scope.namespace_id, scope.space_id_bytes);
    let upper = prefix_successor(&prefix);
    let lower = Bound::Included(prefix.as_slice());
    let upper = upper.as_deref().map_or(Bound::Unbounded, Bound::Excluded);
    let bounds = match (descending, after_key) {
        (true, Some(key)) => (lower, Bound::Excluded(key)),
        (false, Some(key)) => (Bound::Excluded(key), upper),
        (_, None) => (lower, upper),
    };
    let mut range = timeline_t.range(bounds)?;
    let mut progress = MemoryTimelineWalk {
        visited: 0,
        last_visited_key: None,
        last_processed_key: None,
        end: MemoryTimelineEnd::Exhausted,
    };
    loop {
        if budget.is_some_and(|budget| progress.visited == budget.get()) {
            progress.end = MemoryTimelineEnd::VisitBudget;
            break;
        }
        let entry = if descending {
            range.next_back()
        } else {
            range.next()
        };
        let Some(entry) = entry else { break };
        let (key, _) = entry?;
        progress.visited += 1;
        let Ok(key) = <[u8; SPACE_TIMELINE_KEY_LEN]>::try_from(key.value()) else {
            if budget.is_some() {
                return Err(MemoryListError::InvalidTimelineKey);
            }
            continue;
        };
        progress.last_visited_key = Some(key);
        let id = space_timeline_memory_id(&key);
        if let Some(row) = memories_t.get(&id)?.map(|guard| guard.value()) {
            if row.namespace_id == scope.namespace_id
                && row.space_id_bytes == scope.space_id_bytes
                && visit(key, row)?.is_break()
            {
                progress.end = MemoryTimelineEnd::VisitorStopped;
                break;
            }
        }
        progress.last_processed_key = Some(key);
    }
    Ok(progress)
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
    /// Sealed provenance, including any source or segment `created_at`.
    sealed_source_context: Vec<u8>,
    /// When the source says the memory was said, as one instant
    /// ([`said_at_instant`]). Plaintext scope metadata beside the other
    /// timestamps, so a time window reads it without opening the sealed
    /// source; a hard FORGET clears it with the source.
    said_at_unix_nanos: Option<i64>,
    /// The span the stated time covers at its stated precision, `[from,
    /// until)` in signed Unix nanoseconds ([`said_within`]); the said-at
    /// instant lies in it. Present exactly when `said_at_unix_nanos` is, and
    /// cleared with it.
    said_within_unix_nanos: Option<[i64; 2]>,

    // -- Temporal (unix nanoseconds) --
    /// Brain-owned ingestion instant of the accepted write.
    pub ingested_at: u64,
    pub last_accessed_at_unix_nanos: u64,
    pub forgot_at_unix_nanos: Option<u64>,
    pub tombstoned_at_unix_nanos: Option<u64>,
    pub consolidated_at_unix_nanos: Option<u64>,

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

    // -- Dedup index back-reference --
    /// The row's dedup index digest — a keyed BLAKE3 of the content hash
    /// under the `(space, subject)` partition's own MAC key (§4c r1), never
    /// a bare content hash — iff the ENCODE that wrote this row carried a
    /// content hash. Every native ENCODE carries one. The forget, restore and
    /// slot-reclamation apply paths read it back to address the matching
    /// `FINGERPRINTS` row in the same write txn as the tombstone. The digest
    /// rather than the hash is stored because the hash does not address the
    /// entry, and a bare content hash beside the row in the clear would be
    /// the membership oracle the keyed index exists not to be.
    /// `None` when the ENCODE carries no content hash.
    pub content_hash: Option<[u8; 32]>,

    // -- Provenance: WAL position of the ENCODE that wrote this row --
    /// LSN of the `WalPayload::Encode` record that created this
    /// memory. `0` means "unknown".
    ///
    /// Exact-space commits and replay record the accepted source revision.
    pub encoded_at_lsn: u64,
    supersedes: Option<[u8; 16]>,
    superseded_by: Option<[u8; 16]>,
}

impl MemoryMetadata {
    pub fn with_sealed_source_context(mut self, sealed: Vec<u8>) -> Self {
        self.sealed_source_context = sealed;
        self
    }

    pub fn sealed_source_context(&self) -> &[u8] {
        &self.sealed_source_context
    }

    /// Stamp when `source` says this memory was said, with the span that
    /// statement covers at its precision; no instant when the source names
    /// no time. A precision whose span cannot be represented covers the
    /// instant alone.
    #[must_use]
    pub fn with_said_at(mut self, source: Option<&SourceContext>) -> Self {
        let stated = source.and_then(SourceContext::created_at);
        self.said_at_unix_nanos = source.and_then(said_at_instant);
        self.said_within_unix_nanos = self.said_at_unix_nanos.map(|at| {
            stated
                .and_then(said_within)
                .filter(|[from, until]| *from <= at && at < *until)
                .unwrap_or([at, at.saturating_add(1)])
        });
        self
    }

    /// When this memory's event happened on its space's timeline: the
    /// instant its source states, within that statement's precision span,
    /// or its arrival instant when the source states no time.
    #[must_use]
    pub fn event_time(&self) -> MemoryEventTime {
        match (self.said_at_unix_nanos, self.said_within_unix_nanos) {
            (Some(at), Some([from, until])) => MemoryEventTime { at, from, until },
            _ => MemoryEventTime::arrival(self.ingested_at),
        }
    }

    /// When the source says this memory was said, in signed Unix
    /// nanoseconds; `None` when it names no time or the memory was
    /// hard-forgotten.
    #[must_use]
    pub const fn said_at_unix_nanos(&self) -> Option<i64> {
        self.said_at_unix_nanos
    }

    fn source_payload(&self) -> Result<Option<MemoryPayload>, MemoryPayloadError> {
        if self.sealed_source_context.is_empty() {
            return Ok(None);
        }
        decode_sealed_payload(&self.sealed_source_context).map(Some)
    }

    /// Open the source context against the utterance of an authorized row.
    pub fn open_source_context(
        &self,
        keys: Option<&dyn super::entity_mention::SubjectDataKeys>,
        text: &str,
    ) -> Result<Option<SourceContext>, MemoryPayloadError> {
        let Some(sealed) = self.source_payload()? else {
            return Ok(None);
        };
        if text.len() != self.text_size as usize {
            return Err(MemoryPayloadError::Unreadable);
        }
        let scope = RowScope::from_bytes(self.namespace_id, self.space_id_bytes);
        let keying = MemoryKeying::of_row(scope, self)?;
        open_source_context(keys, &keying, &sealed, text).map(Some)
    }

    /// The text this row's assertion sets cite: `text`, its stored text,
    /// followed by its attachment descriptions; see
    /// [`brain_core::nodes::derivation_text`].
    pub fn derivation_text<'t>(
        &self,
        keys: Option<&dyn super::entity_mention::SubjectDataKeys>,
        text: &'t str,
    ) -> Result<std::borrow::Cow<'t, str>, MemoryPayloadError> {
        let source = self.open_source_context(keys, text)?;
        Ok(brain_core::nodes::derivation_text(text, source.as_ref()))
    }

    /// [`Self::derivation_text`] of an owned stored text, reusing it when the
    /// row describes no attachment.
    pub fn owned_derivation_text(
        &self,
        keys: Option<&dyn super::entity_mention::SubjectDataKeys>,
        text: String,
    ) -> Result<String, MemoryPayloadError> {
        let derived = match self.derivation_text(keys, &text)? {
            std::borrow::Cow::Owned(derived) => Some(derived),
            std::borrow::Cow::Borrowed(_) => None,
        };
        Ok(derived.unwrap_or(text))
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
        ingested_at: u64,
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
            sealed_source_context: Vec::new(),
            said_at_unix_nanos: None,
            said_within_unix_nanos: None,
            ingested_at,
            last_accessed_at_unix_nanos: ingested_at,
            forgot_at_unix_nanos: None,
            tombstoned_at_unix_nanos: None,
            consolidated_at_unix_nanos: None,
            salience: salience_initial,
            salience_initial,
            access_count: 0,
            embedding_model_fp,
            flags: flags::ACTIVE,
            edges_out_count: 0,
            edges_in_count: 0,
            content_hash: None,
            encoded_at_lsn: 0,
            supersedes: None,
            superseded_by: None,
        }
    }

    /// Stamp the dedup index digest on this row. The ENCODE apply path sets
    /// it when the ENCODE carries a content hash, which every native ENCODE
    /// does. The forget, restore and slot-reclamation apply paths read it
    /// back to address the matching `FINGERPRINTS` entry.
    pub fn with_content_hash(mut self, content_hash: [u8; 32]) -> Self {
        self.content_hash = Some(content_hash);
        self
    }

    /// Stamp the accepted WAL LSN of the memory's source revision.
    pub fn with_encoded_at_lsn(mut self, lsn: u64) -> Self {
        self.encoded_at_lsn = lsn;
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

    /// Immediate predecessor in this memory's replacement chain.
    pub fn supersedes(&self) -> Option<MemoryId> {
        self.supersedes.map(MemoryId::from_be_bytes)
    }

    /// Immediate replacement in this memory's replacement chain.
    pub fn superseded_by(&self) -> Option<MemoryId> {
        self.superseded_by.map(MemoryId::from_be_bytes)
    }

    /// Link two current rows in the same space before persisting both in one transaction.
    pub fn link_replacement(&mut self, replacement: &mut Self) -> bool {
        if self.namespace() != replacement.namespace()
            || self.space_id() != replacement.space_id()
            || self.memory_id() == replacement.memory_id()
            || !self.is_active()
            || !replacement.is_active()
            || self.is_hard_forgotten()
            || replacement.is_hard_forgotten()
            || self.superseded_by.is_some()
            || replacement.supersedes.is_some()
            || replacement.superseded_by.is_some()
        {
            return false;
        }
        self.superseded_by = Some(replacement.memory_id_bytes);
        replacement.supersedes = Some(self.memory_id_bytes);
        true
    }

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
                self.sealed_source_context = Vec::new();
                self.said_at_unix_nanos = None;
                self.said_within_unix_nanos = None;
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
    use rkyv::rancor::{Error, Source};

    let at_row = |source| super::StoredRowDecodeError::new("memories", &key, source);
    let row = decode_memory(bytes).map_err(at_row)?;
    row.source_payload()
        .map_err(|error| at_row(Error::new(error)))?;
    Ok(row)
}

fn decode_memory(bytes: &[u8]) -> Result<MemoryMetadata, rkyv::rancor::Error> {
    let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
    aligned.extend_from_slice(bytes);
    use rkyv::rancor::{Error, Source};

    let archived = rkyv::access::<rkyv::Archived<MemoryMetadata>, Error>(&aligned)?;
    if archived.sealed_source_context.len() > SEALED_PAYLOAD_MAX as usize {
        return Err(Error::new(MemoryPayloadError::Unreadable));
    }
    rkyv::deserialize::<MemoryMetadata, Error>(archived)
}

/// Publishes logical memory images with the same codec as the primary row.
pub struct MemoryVersion;

impl MemoryVersion {
    pub fn write_head(
        txn: &WriteTransaction,
        rows: &mut Table<'_, [u8; 16], MemoryMetadata>,
        row: &MemoryMetadata,
    ) -> Result<bool, StorageError> {
        let scope = RowScope::new(row.namespace(), row.space_id());
        GraphVersionEdits::track(txn, scope, VersionRow::Memory(row.memory_id()))
            .map_err(version_storage_error)?;
        Ok(rows.insert(row.memory_id_bytes, row)?.is_some())
    }

    pub fn publish(
        writer: &mut VersionWriter<'_>,
        record: RecordStamp,
        row: &MemoryMetadata,
    ) -> Result<(), VersionStoreError> {
        let disposition = if !row.is_active() {
            VersionDisposition::Tombstone {
                reason: u8::from(row.is_hard_forgotten()),
            }
        } else if let Some(by) = row.superseded_by() {
            VersionDisposition::Superseded {
                by: VersionRow::Memory(by),
            }
        } else {
            VersionDisposition::Value
        };
        let payload = rkyv::to_bytes::<rkyv::rancor::Error>(row)
            .map_err(|_| VersionStoreError::Corrupt("memory image cannot be encoded"))?;
        writer.put_changed(
            record,
            VersionRow::Memory(row.memory_id()),
            ValidityInterval::open_from(None),
            disposition,
            &payload,
        )
    }

    pub fn decode(image: &VersionImage<'_>) -> Result<MemoryMetadata, VersionStoreError> {
        let row = decode_memory(image.payload())
            .map_err(|_| VersionStoreError::Corrupt("invalid memory image"))?;
        let id = image.header().id();
        if id.row() != VersionRow::Memory(row.memory_id())
            || !id.scope().owns(row.namespace_id, row.space_id_bytes)
        {
            return Err(VersionStoreError::WrongScope);
        }
        Ok(row)
    }

    pub fn erase(
        txn: &WriteTransaction,
        scope: RowScope,
        memory: MemoryId,
    ) -> Result<(), StorageError> {
        let row = VersionRow::Memory(memory);
        GraphVersionEdits::discard(txn, scope, row).map_err(version_storage_error)?;
        crate::snapshot::purge_row_versions(txn, scope, row).map_err(version_storage_error)
    }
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
    fn memories_timeline_key_fields() {
        let created_at = 0x0102_0304_0506_0708;
        let session_id = 0x1112_1314_1516_1718;
        let memory_id = 0x2122_2324_2526_2728_292a_2b2c_2d2e_2f30u128;
        for (created_at, session_id, memory_id) in [
            (created_at + 1, session_id, memory_id),
            (created_at, session_id + 1, memory_id),
            (created_at, session_id, memory_id + 1),
        ] {
            let memory_id = memory_id.to_be_bytes();
            let key = space_timeline_key(1, [2; 16], created_at, session_id, memory_id);
            assert_eq!(space_timeline_created_at(&key), created_at);
            assert_eq!(space_timeline_session_id(&key), session_id);
            assert_eq!(space_timeline_memory_id(&key), memory_id);
        }
    }

    #[test]
    fn memories_restore_deadline_boundary() {
        assert_eq!(restore_deadline(10, 20), 30);
        assert_eq!(restore_deadline(10, 0), 10);
        assert_eq!(restore_deadline(u64::MAX - 1, 2), u64::MAX);
    }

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
                // Pagination resumes from the stored index key even when its stamp differs.
                let key_ingested = BASE + i * 1_000;
                let row_ingested = key_ingested + 37;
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
                    row_ingested,
                );
                mt.insert(&m.memory_id_bytes, &m).unwrap();
                let tk = space_timeline_key(
                    m.namespace_id,
                    m.space_id_bytes,
                    key_ingested,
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
    fn memories_timeline_id_tiebreak() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let scope = RowScope::new(NamespaceId::SYSTEM, aid(0x55));
        let mut expected = Vec::new();

        let wtxn = db.begin_write().unwrap();
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            let mut timeline = wtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
            for (slot, session) in [3, 1, 2, 3, 1, 2].into_iter().enumerate() {
                let mut row = sample(slot as u64 + 1);
                row.space_id_bytes = scope.space_id_bytes;
                row.session_id = session;
                let key = space_timeline_key(
                    scope.namespace_id,
                    scope.space_id_bytes,
                    row.ingested_at,
                    row.session_id,
                    row.memory_id_bytes,
                );
                memories.insert(&row.memory_id_bytes, &row).unwrap();
                timeline.insert(key.as_slice(), &()).unwrap();
                expected.push(row.memory_id_bytes);
            }
        }
        wtxn.commit().unwrap();

        expected.sort_unstable();
        let rtxn = db.begin_read().unwrap();
        let budget = NonZeroUsize::new(3).unwrap();
        for descending in [false, true] {
            if descending {
                expected.reverse();
            }
            let mut cursor = None;
            for ids in expected.chunks(budget.get()) {
                let mut seen = Vec::new();
                let progress = walk_memory_timeline(
                    &rtxn,
                    scope,
                    descending,
                    cursor.as_ref(),
                    budget,
                    |_, row| {
                        seen.push(row.memory_id_bytes);
                        Ok(ControlFlow::Continue(()))
                    },
                )
                .unwrap();
                assert_eq!(seen, ids);
                cursor = progress.last_processed_key().copied();
            }
            let end =
                walk_memory_timeline(&rtxn, scope, descending, cursor.as_ref(), budget, |_, _| {
                    panic!("resuming after the last memory must exhaust the timeline")
                })
                .unwrap();
            assert_eq!(end.end(), MemoryTimelineEnd::Exhausted);
        }
    }

    #[test]
    fn memories_timeline_budget_and_resume() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let scope = RowScope::new(NamespaceId::SYSTEM, aid(0x55));
        let budget = NonZeroUsize::new(4).unwrap();
        let mut keys = Vec::new();

        for size in [12, 25] {
            let wtxn = db.begin_write().unwrap();
            {
                let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
                let mut timeline = wtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
                for i in keys.len()..size {
                    let mut row = sample(i as u64);
                    row.space_id_bytes = scope.space_id_bytes;
                    let key = space_timeline_key(
                        scope.namespace_id,
                        scope.space_id_bytes,
                        i as u64,
                        row.session_id,
                        row.memory_id_bytes,
                    );
                    memories.insert(&row.memory_id_bytes, &row).unwrap();
                    timeline.insert(key.as_slice(), &()).unwrap();
                    keys.push(key);
                }
            }
            wtxn.commit().unwrap();

            let rtxn = db.begin_read().unwrap();
            for descending in [false, true] {
                let mut order = keys.clone();
                if descending {
                    order.reverse();
                }
                for matches in [&[][..], &[order[1], order[3], order[4]][..]] {
                    let mut after = None;
                    let mut emitted = Vec::new();
                    for chunk in order.chunks(budget.get()) {
                        let mut seen = Vec::new();
                        let page = walk_memory_timeline(
                            &rtxn,
                            scope,
                            descending,
                            after.as_ref(),
                            budget,
                            |key, _| {
                                seen.push(key);
                                if matches.contains(&key) {
                                    emitted.push(key);
                                }
                                Ok(ControlFlow::Continue(()))
                            },
                        )
                        .unwrap();
                        assert_eq!(page.visited(), chunk.len());
                        assert_eq!(seen, chunk);
                        assert_eq!(page.last_visited_key(), chunk.last());
                        assert_eq!(page.last_processed_key(), chunk.last());
                        let index = keys
                            .iter()
                            .position(|key| Some(key) == chunk.last())
                            .unwrap();
                        assert_eq!(page.scanned_through(), Some(index as u64));
                        assert_eq!(
                            page.end(),
                            if chunk.len() == budget.get() {
                                MemoryTimelineEnd::VisitBudget
                            } else {
                                MemoryTimelineEnd::Exhausted
                            }
                        );
                        after = page.last_processed_key().copied();
                    }
                    assert_eq!(emitted, matches);
                    let end = walk_memory_timeline(
                        &rtxn,
                        scope,
                        descending,
                        after.as_ref(),
                        budget,
                        |_, _| panic!("the final key is exclusive"),
                    )
                    .unwrap();
                    assert_eq!(end.end(), MemoryTimelineEnd::Exhausted);
                    assert_eq!(end.visited(), 0);
                    assert_eq!(end.last_processed_key(), None);
                    assert_eq!(end.scanned_through(), None);
                }

                let mut remaining_bytes = 42u32;
                let mut emitted = Vec::new();
                let byte_stop =
                    walk_memory_timeline(&rtxn, scope, descending, None, budget, |key, row| {
                        if key == order[1] || key == order[3] {
                            let Some(remaining) = remaining_bytes.checked_sub(row.text_size) else {
                                return Ok(ControlFlow::Break(()));
                            };
                            remaining_bytes = remaining;
                            emitted.push(key);
                        }
                        Ok(ControlFlow::Continue(()))
                    })
                    .unwrap();
                assert_eq!(byte_stop.end(), MemoryTimelineEnd::VisitorStopped);
                assert_eq!(byte_stop.visited(), budget.get());
                assert_eq!(byte_stop.last_visited_key(), Some(&order[3]));
                assert_eq!(byte_stop.last_processed_key(), Some(&order[2]));
                assert_eq!(emitted, [order[1]]);

                let resumed = walk_memory_timeline(
                    &rtxn,
                    scope,
                    descending,
                    byte_stop.last_processed_key(),
                    NonZeroUsize::MIN,
                    |key, _| {
                        emitted.push(key);
                        Ok(ControlFlow::Continue(()))
                    },
                )
                .unwrap();
                assert_eq!(resumed.visited(), 1);
                assert_eq!(emitted, [order[1], order[3]]);
            }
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
