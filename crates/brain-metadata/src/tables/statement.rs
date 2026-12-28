//! Statement family.
//!
//! - the statement table                   — primary `StatementId → StatementMetadata`.
//! - [`STATEMENTS_BY_SUBJECT_TABLE`]        — subject-anchored secondary.
//! - [`STATEMENTS_BY_CELL_TABLE`]           — the cell index: `(subject, predicate)`.
//! - [`STATEMENTS_BY_PREDICATE_TABLE`]      — predicate-anchored secondary.
//! - [`STATEMENTS_BY_SUBJECT_ID_TABLE`]     — subject-anchored keyset-pagination resume.
//! - [`STATEMENTS_BY_PREDICATE_ID_TABLE`]   — predicate-anchored keyset-pagination resume.
//! - [`STATEMENTS_BY_OBJECT_ENTITY_TABLE`]  — the object index: `(object, predicate)`.
//! - [`STATEMENTS_BY_STATED_BY_TABLE`]      — the stating index: claims each entity stated.
//! - [`STATEMENTS_BY_OCCURRED_TABLE`]       — occurred-time ranges per space.
//! - [`STATEMENTS_BY_EVIDENCE_TABLE`]       — reverse: which statements derive from memory M.
//! - [`STATEMENTS_BY_EVIDENCE_AS_OF_TABLE`] — record-time evidence listing.
//! - [`STATEMENTS_BY_SESSION_TABLE`]        — session-anchored listing.
//! - [`STATEMENT_CHAIN_TABLE`]              — supersession-chain traversal.
//! - [`EVIDENCE_OVERFLOW_TABLE`]            — long evidence lists that don't fit inline.
//!
//! `StatementMetadata.evidence_inline` is a parallel structure
//! carrying confidence + timestamp + extractor, and the typed
//! `StatementObject` encoding is done via a private rkyv shim.

use self::subject_kind_byte::{ENTITY, LITERAL};
use crate::impl_redb_rkyv_value;
use crate::tables::scope::RowScope;
use brain_core::nodes::statement::EvidenceSpan;
use brain_core::{
    EntityId, EvidenceOverflowId, ExtractorId, MemoryId, NamespaceId, PredicateId, SpaceId,
    StatementId, StatementKind,
};
use brain_core::{
    EvidenceEntry, EvidenceRef, LiteralSubject, OccurredTime, StatedTime, Statement,
    StatementObject, StatementValue, SubjectRef, INLINE_EVIDENCE_CAP,
};
use redb::TableDefinition;
use smallvec::SmallVec;

mod version;
pub use version::{StatementVersion, StatementVersionError};

// ---------------------------------------------------------------------------
// Tables.
// ---------------------------------------------------------------------------
//
// Every secondary index carries a LEADING `(namespace_id,
// space_id_bytes)` scope prefix so a range scan for one `(namespace,
// space)` can physically never traverse another tenant's rows. The
// primary `STATEMENTS_TABLE` stays keyed by `StatementId`; the scope
// lives on the row.

pub use crate::space_stats::OpenStatementRows;

/// `(namespace_id, space_id_bytes, EntityId, kind, predicate_id,
/// is_current, statement_id)` → `StatementId.to_bytes()`.
///
/// Multi-value index: the statement id is appended to the key so every
/// statement is its own row. Two Set-valued statements sharing
/// `(subject, kind, predicate_id, is_current)` — e.g. two `likes` for
/// one person — therefore each get a distinct index entry instead of
/// colliding on a single key (last-writer-wins) and losing all but one.
/// The value still holds the statement id so range scans read it as
/// before without parsing the key tuple.
#[allow(clippy::type_complexity)] // a redb composite-key tuple, not worth a type alias
pub const STATEMENTS_BY_SUBJECT_TABLE: TableDefinition<
    'static,
    (u32, [u8; 16], [u8; 16], u8, u32, u8, [u8; 16]),
    [u8; 16],
> = TableDefinition::new("statements_by_subject");

/// `(namespace_id, space_id_bytes, subject_bytes, predicate_id, is_current,
/// statement_id)` → `StatementId.to_bytes()`.
///
/// **The cell index.** A cell is one `(subject, predicate)` pair, and a cell
/// is what a caller declares when it names the question. Every row of one
/// cell shares a key prefix here, so resolving a declared cell is a bounded
/// range over that prefix and never a walk over the subject's other
/// predicates.
///
/// `kind` is **not** a key column, and that is the point. `StatementKind`
/// admits `Custom(u8)` from byte 6 up, so the kinds are not enumerable: a
/// caller that names a cell without naming a kind cannot be served by fanning
/// out over the kinds, and a kind column above the predicate would make every
/// such read a per-subject walk. A kind the caller does name is applied
/// against the row, which costs nothing — a cell holds one statement 77.7% of
/// the time.
///
/// `is_current` is a **coarse pre-filter and never the answer.** It records
/// the stored state only — `Currency::reportable()` and not tombstoned and
/// not superseded — while `Statement::is_current(now)` additionally folds
/// `[valid_from, valid_to)`, and time eligibility is never stored (**I7**). A
/// lapsed lease and a future plan both carry the bit set. Every reader
/// therefore ranges **both** halves of the bit and decides currency from the
/// primary row, which is also what distinguishes a cell whose claims are all
/// displaced from a cell that does not exist.
///
/// The trailing statement id keeps the index multi-value: a multi-valued
/// predicate holding several current claims for one subject gets one row per
/// claim rather than colliding on a single key.
#[allow(clippy::type_complexity)] // a redb composite-key tuple, not worth a type alias
pub const STATEMENTS_BY_CELL_TABLE: TableDefinition<
    'static,
    (u32, [u8; 16], [u8; 16], u32, u8, [u8; 16]),
    [u8; 16],
> = TableDefinition::new("statements_by_cell");

/// One key of [`STATEMENTS_BY_CELL_TABLE`].
pub type CellIndexKey = (u32, [u8; 16], [u8; 16], u32, u8, [u8; 16]);

/// Build the cell-index key addressing exactly one statement.
#[must_use]
pub fn cell_index_key(
    scope: RowScope,
    subject_bytes: [u8; 16],
    predicate_id: u32,
    is_current: u8,
    statement_id_bytes: [u8; 16],
) -> CellIndexKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        subject_bytes,
        predicate_id,
        is_current,
        statement_id_bytes,
    )
}

/// The inclusive range covering one whole cell — **both** `is_current`
/// halves, every kind, every claim.
///
/// Taking both halves is not caution: the displaced rows are what tell a cell
/// that was emptied apart from a cell that never existed (§5b), and the bit
/// alone cannot answer currency because it does not carry the validity window
/// (**I7**).
#[must_use]
pub fn cell_index_bounds(
    scope: RowScope,
    subject_bytes: [u8; 16],
    predicate_id: u32,
) -> (CellIndexKey, CellIndexKey) {
    (
        cell_index_key(scope, subject_bytes, predicate_id, 0, [0u8; 16]),
        cell_index_key(scope, subject_bytes, predicate_id, u8::MAX, [0xffu8; 16]),
    )
}

/// `(namespace_id, space_id_bytes, predicate_id, kind, confidence_bucket,
/// statement_id)` → `StatementId.to_bytes()`.
/// `confidence_bucket` is `floor(confidence * 10)` clamped to `0..=10`.
/// The trailing statement_id keeps the index multi-value (two statements
/// in the same `(scope, predicate, kind, bucket)` cell don't collide).
#[allow(clippy::type_complexity)]
pub const STATEMENTS_BY_PREDICATE_TABLE: TableDefinition<
    'static,
    (u32, [u8; 16], u32, u8, u8, [u8; 16]),
    [u8; 16],
> = TableDefinition::new("statements_by_predicate");

/// `(namespace_id, space_id_bytes, EntityId, statement_id)` → `()`.
///
/// Subject-anchored listing index whose *only* varying column is the
/// immutable statement id (a UUIDv7). Unlike [`STATEMENTS_BY_SUBJECT_TABLE`]
/// — whose key embeds the mutable `is_current` bit — a row here never
/// changes position when it is superseded, tombstoned, or has its
/// confidence recomputed. That makes it the resume structure for keyset
/// pagination: paging strictly past the last emitted id can neither gap a
/// row that moved nor re-emit one, because ids do not move. `is_current` /
/// `kind` / `predicate` / tombstone / confidence / time are applied as
/// in-walk filters against the primary row instead of as key columns.
/// Derived data, rebuilt on open like the in-RAM indexes.
#[allow(clippy::type_complexity)]
pub const STATEMENTS_BY_SUBJECT_ID_TABLE: TableDefinition<
    'static,
    (u32, [u8; 16], [u8; 16], [u8; 16]),
    (),
> = TableDefinition::new("statements_by_subject_id");

/// `(namespace_id, space_id_bytes, predicate_id, statement_id)` → `()`.
///
/// Predicate-anchored twin of [`STATEMENTS_BY_SUBJECT_ID_TABLE`]: id-ordered
/// within a `(scope, predicate)` cell, so its key is immutable across a
/// confidence recompute (the mutable `confidence_bucket` that
/// [`STATEMENTS_BY_PREDICATE_TABLE`] keys on is not present here). Resume
/// point for predicate-anchored keyset pagination.
#[allow(clippy::type_complexity)]
pub const STATEMENTS_BY_PREDICATE_ID_TABLE: TableDefinition<
    'static,
    (u32, [u8; 16], u32, [u8; 16]),
    (),
> = TableDefinition::new("statements_by_predicate_id");

/// One key of [`STATEMENTS_BY_STATED_BY_TABLE`]: `(namespace_id,
/// space_id_bytes, stating entity, statement_id)`.
pub type StatedByIndexKey = (u32, [u8; 16], [u8; 16], [u8; 16]);

/// `(namespace_id, space_id_bytes, stated_by, statement_id)` → `()`.
///
/// **The stating index.** Every statement row that names a stating entity
/// ([`StatementMetadata::stated_by_bytes`]) has exactly one row here, whatever
/// its currency or tombstone, so "which claims did X state?" is one range
/// over X's prefix. The statement row writer refiles it on every row put and
/// removal ([`refile_stated_by`]), so creation, merge re-pointing, unmerge,
/// reclamation and FORGET keep it exact; a space purge drops the space's
/// rows. A reader checks each named statement against its live row.
pub const STATEMENTS_BY_STATED_BY_TABLE: TableDefinition<'static, StatedByIndexKey, ()> =
    TableDefinition::new("statements_by_stated_by");

/// The inclusive range of [`STATEMENTS_BY_STATED_BY_TABLE`] naming every
/// claim `entity` stated in `scope`.
#[must_use]
pub fn stated_by_index_bounds(
    scope: RowScope,
    entity: [u8; 16],
) -> (StatedByIndexKey, StatedByIndexKey) {
    (
        (scope.namespace_id, scope.space_id_bytes, entity, [0u8; 16]),
        (
            scope.namespace_id,
            scope.space_id_bytes,
            entity,
            [0xffu8; 16],
        ),
    )
}

fn stated_by_index_key(row: &StatementMetadata) -> Option<StatedByIndexKey> {
    row.stated_by_bytes.map(|entity| {
        (
            row.namespace_id,
            row.space_id_bytes,
            entity,
            row.statement_id_bytes,
        )
    })
}

/// Refile one statement row in [`STATEMENTS_BY_STATED_BY_TABLE`] after it
/// changed from `before` to `after` (`None` for a row that did not exist or
/// no longer does): the old stating entity's key leaves and the new one's
/// enters. A row whose stating entity, scope and id are unchanged touches
/// nothing.
pub fn refile_stated_by(
    txn: &redb::WriteTransaction,
    before: Option<&StatementMetadata>,
    after: Option<&StatementMetadata>,
) -> Result<(), redb::StorageError> {
    let old = before.and_then(stated_by_index_key);
    let new = after.and_then(stated_by_index_key);
    if old == new {
        return Ok(());
    }
    let mut index = txn
        .open_table(STATEMENTS_BY_STATED_BY_TABLE)
        .map_err(|error| match error {
            redb::TableError::Storage(error) => error,
            other => redb::StorageError::Io(std::io::Error::other(other)),
        })?;
    if let Some(old) = old {
        index.remove(old)?;
    }
    if let Some(new) = new {
        index.insert(new, ())?;
    }
    Ok(())
}

/// `(namespace_id, space_id_bytes, object_entity, predicate_id, kind,
/// statement_id)` → `StatementId.to_bytes()`.
///
/// **The object index.** Every statement whose object is an entity has one
/// row here. All rows naming one object share a key prefix, so "what
/// statements have X as object?" is one range over that prefix, and the
/// predicate column directly below it makes "who stands in relation P to X?"
/// one range over `(X, P)`: a backward step along one relation costs the
/// rows of that relation and never the object's other in-edges.
///
/// `kind` sits below the predicate and is applied against the key; currency
/// is decided from the primary row. The trailing statement id keeps the
/// index multi-value.
pub const STATEMENTS_BY_OBJECT_ENTITY_TABLE: TableDefinition<'static, ObjectIndexKey, [u8; 16]> =
    TableDefinition::new("statements_by_object_entity");

/// One key of [`STATEMENTS_BY_OBJECT_ENTITY_TABLE`].
pub type ObjectIndexKey = (u32, [u8; 16], [u8; 16], u32, u8, [u8; 16]);

/// Build the object-index key addressing exactly one statement.
#[must_use]
pub fn object_index_key(
    scope: RowScope,
    object_bytes: [u8; 16],
    predicate_id: u32,
    kind: u8,
    statement_id_bytes: [u8; 16],
) -> ObjectIndexKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        object_bytes,
        predicate_id,
        kind,
        statement_id_bytes,
    )
}

/// The object-index key of one statement row whose object is
/// `object_bytes`.
#[must_use]
pub fn object_index_key_of(row: &StatementMetadata, object_bytes: [u8; 16]) -> ObjectIndexKey {
    object_index_key(
        RowScope::from_bytes(row.namespace_id, row.space_id_bytes),
        object_bytes,
        row.predicate_id,
        row.kind,
        row.statement_id_bytes,
    )
}

/// The inclusive range of every row holding `object_bytes` as object: under
/// one relation when `predicate_id` is named, under every relation when it
/// is not. Every kind and every claim either way.
#[must_use]
pub fn object_index_bounds(
    scope: RowScope,
    object_bytes: [u8; 16],
    predicate_id: Option<u32>,
) -> (ObjectIndexKey, ObjectIndexKey) {
    let (low, high) = predicate_id.map_or((0, u32::MAX), |predicate| (predicate, predicate));
    (
        object_index_key(scope, object_bytes, low, 0, [0u8; 16]),
        object_index_key(scope, object_bytes, high, u8::MAX, [0xffu8; 16]),
    )
}

/// `(namespace_id, space_id_bytes, occurred start, statement_id)` → `()`.
///
/// Names every statement of the space whose claim cites a time that resolves
/// ([`brain_core::OccurredTime`]), in occurred-start order, so a time window
/// over one `(namespace, space)` is one range scan. The start is stored with
/// its sign bit flipped so instants before the epoch order first. An entry
/// lives while its statement is not tombstoned: creation files it, every
/// tombstone (withdrawal, retraction, FORGET) drops it, the FORGET undo files
/// it again, and reclamation and space purge drop it. A reader still checks
/// each named statement against its live row.
pub const STATEMENTS_BY_OCCURRED_TABLE: TableDefinition<'static, OccurredIndexKey, ()> =
    TableDefinition::new("statements_by_space_occurred");

/// One key of [`STATEMENTS_BY_OCCURRED_TABLE`].
pub type OccurredIndexKey = (u32, [u8; 16], u64, [u8; 16]);

/// The occurred-index entry `row` occupies; `None` for a row with no
/// occurred time.
#[must_use]
pub fn occurred_index_key_of(row: &StatementMetadata) -> Option<OccurredIndexKey> {
    let occurred = row.occurred()?;
    Some((
        row.namespace_id,
        row.space_id_bytes,
        ordered_instant(occurred.start_unix_nanos()),
        row.statement_id_bytes,
    ))
}

/// The statements one occurred-time range scan named, in occurred order.
#[derive(Debug, Default)]
pub struct OccurredScan {
    statements: Vec<(StatementId, i64)>,
    complete: bool,
}

impl OccurredScan {
    /// Each named statement and its occurred start. A statement named here
    /// may since have been withdrawn; the caller reads each one's live row.
    #[must_use]
    pub fn statements(&self) -> &[(StatementId, i64)] {
        &self.statements
    }

    /// Whether the scan named every entry of the range; `false` when the
    /// budget ran out first.
    #[must_use]
    pub const fn complete(&self) -> bool {
        self.complete
    }
}

/// The statements of `scope` whose occurred time starts at or after `from`
/// and before `until`, at most `budget` of them. An open bound reaches the
/// end of the space's timeline. Work is proportional to the entries named,
/// never to the space's size.
///
/// # Errors
/// Storage errors from the occurred index.
pub fn statements_occurred_between(
    txn: &redb::ReadTransaction,
    scope: RowScope,
    from: Option<i64>,
    until: Option<i64>,
    budget: std::num::NonZeroUsize,
) -> Result<OccurredScan, OccurredIndexError> {
    use redb::ReadableTable;
    if until.is_some_and(|until| until <= from.unwrap_or(i64::MIN)) {
        return Ok(OccurredScan {
            statements: Vec::new(),
            complete: true,
        });
    }
    let key = |at: u64, id: [u8; 16]| (scope.namespace_id, scope.space_id_bytes, at, id);
    let lower = key(ordered_instant(from.unwrap_or(i64::MIN)), [0; 16]);
    let table = txn.open_table(STATEMENTS_BY_OCCURRED_TABLE)?;
    let entries = match until {
        Some(until) => table.range(lower..key(ordered_instant(until), [0; 16]))?,
        None => table.range(lower..=key(u64::MAX, [0xff; 16]))?,
    };
    let mut scan = OccurredScan {
        statements: Vec::new(),
        complete: true,
    };
    for entry in entries {
        let (entry, _) = entry?;
        let (_, _, at, id) = entry.value();
        if scan.statements.len() == budget.get() {
            scan.complete = false;
            break;
        }
        scan.statements
            .push((StatementId::from_bytes(id), instant_of_ordered(at)));
    }
    Ok(scan)
}

/// Why an occurred-index read could not complete.
#[derive(thiserror::Error, Debug)]
pub enum OccurredIndexError {
    #[error("occurred index table: {0}")]
    Table(#[from] redb::TableError),
    #[error("occurred index storage: {0}")]
    Storage(#[from] redb::StorageError),
}

fn ordered_instant(instant: i64) -> u64 {
    (instant as u64) ^ (1 << 63)
}

fn instant_of_ordered(ordered: u64) -> i64 {
    (ordered ^ (1 << 63)) as i64
}

/// Scoped posting from a source memory to a statement.
pub type StatementEvidenceKey = (u32, [u8; 16], [u8; 16], [u8; 16]);

/// Reverse index for FORGET cascade and per-memory statement counts.
pub const STATEMENTS_BY_EVIDENCE_TABLE: TableDefinition<'static, StatementEvidenceKey, ()> =
    TableDefinition::new("statements_by_evidence");

pub fn statement_evidence_key(row: &StatementMetadata, memory: [u8; 16]) -> StatementEvidenceKey {
    (
        row.namespace_id,
        row.space_id_bytes,
        memory,
        row.statement_id_bytes,
    )
}

/// `(namespace_id, space_id_bytes, session_id, statement_id)` → `()`.
///
/// Session-anchored listing index. A range scan over
/// `(namespace, space, session, *)` yields exactly the statements extracted
/// within that session, so scoping a read to one conversation costs that
/// conversation's rows and not the space's. `session_id` is carried
/// verbatim, `0` included: a statement with no session occupies the
/// `session_id = 0` range and is therefore unreachable from a scan for any
/// other session, and a scan for `0` reaches only statements with no
/// session. "Every session" is the absence of a scan bound, never the value
/// `0`.
///
/// The trailing `statement_id` is the only varying column below the
/// session and it never changes, so supersession, tombstoning and a
/// confidence recompute all leave a row where it is — the same immutable
/// ordering [`STATEMENTS_BY_SUBJECT_ID_TABLE`] relies on for keyset
/// pagination resume.
#[allow(clippy::type_complexity)]
pub const STATEMENTS_BY_SESSION_TABLE: TableDefinition<
    'static,
    (u32, [u8; 16], u64, [u8; 16]),
    (),
> = TableDefinition::new("statements_by_session");

/// `(namespace_id, space_id_bytes, chain_root, version)` →
/// `StatementId.to_bytes()`. Walk this to reconstruct the supersession
/// chain of a statement.
#[allow(clippy::type_complexity)]
pub const STATEMENT_CHAIN_TABLE: TableDefinition<
    'static,
    (u32, [u8; 16], [u8; 16], u32),
    [u8; 16],
> = TableDefinition::new("statement_chain");

/// `(namespace_id, space_id_bytes, overflow_id_bytes)` → evidence entries.
/// Readers must hold the owning statement's scope and overflow id. Every
/// scope's overflow rows occupy one contiguous range.
pub const EVIDENCE_OVERFLOW_TABLE: TableDefinition<'static, EvidenceOverflowKey, EvidenceOverflow> =
    TableDefinition::new("evidence_overflow");

/// Scope and the overflow id cited by a statement in that scope.
pub type EvidenceOverflowKey = (u32, [u8; 16], [u8; 16]);

/// Address an overflow row in its owning statement's scope.
#[must_use]
pub fn evidence_overflow_key(scope: RowScope, overflow: [u8; 16]) -> EvidenceOverflowKey {
    (scope.namespace_id, scope.space_id_bytes, overflow)
}

/// Inclusive bounds for every evidence overflow row in one scope.
#[must_use]
pub fn evidence_overflow_scope_bounds(
    scope: RowScope,
) -> (EvidenceOverflowKey, EvidenceOverflowKey) {
    (
        evidence_overflow_key(scope, [0; 16]),
        evidence_overflow_key(scope, [0xff; 16]),
    )
}

// ---------------------------------------------------------------------------
// Tombstone-reason discriminant.
// ---------------------------------------------------------------------------

/// `StatementMetadata::tombstone_reason` byte values.
pub mod tombstone_reason {
    pub const NOT_TOMBSTONED: u8 = 0;
    pub const SOURCE_MEMORY_FORGOTTEN: u8 = 1;
    pub const USER_REQUEST: u8 = 2;
    pub const SCHEMA_INVALIDATION: u8 = 3;
    pub const EXTRACTOR_RETRACTION: u8 = 4;
    /// Hard-delete intent (`STATEMENT_RETRACT` / `FORGET_STATEMENT`).
    /// The reclamation GC worker selects only rows carrying this byte
    /// so plain tombstones and superseded rows stay put for audit.
    pub const RETRACT: u8 = 5;
    /// Expired past the predicate's declared `retention` TTL. Physically
    /// reclaimed after grace like `RETRACT` — an explicit retention policy
    /// means the data is meant to be removed, not retained for audit.
    pub const RETENTION_EXPIRED: u8 = 6;
}

// ---------------------------------------------------------------------------
// EvidenceEntryRow — rkyv-archived row form of brain-core `EvidenceEntry`.
// ---------------------------------------------------------------------------

/// Per-evidence row stored inside `StatementMetadata.evidence_inline`.
/// Mirrors `brain_core::EvidenceEntry`; uses `confidence_milli`
/// (u16) so the rkyv-archived shape is fixed-width and cache-friendly.
///
/// The statement row's `writer_key_id` identifies the full writer, including
/// the delegated subject. Each entry's `source_group_id` identifies the citing
/// credential without that subject. Evidence from two end users under one
/// principal therefore shares a group even though their claims have different
/// writers.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EvidenceEntryRow {
    pub memory_id_bytes: [u8; 16],
    /// The source that cited this memory. Half the key, so a row has no form
    /// in which it is absent.
    pub source_group_id: u64,
    pub confidence_milli: u16,
    pub timestamp_unix_nanos: u64,
    pub extractor_id: u32,
}

impl EvidenceEntryRow {
    #[must_use]
    pub fn from_entry(e: &EvidenceEntry) -> Self {
        Self {
            memory_id_bytes: e.memory_id.to_be_bytes(),
            source_group_id: e.source_group.group_id(),
            confidence_milli: e.confidence_milli,
            timestamp_unix_nanos: e.timestamp_unix_nanos,
            extractor_id: e.extractor_id.raw(),
        }
    }

    #[must_use]
    pub fn to_entry(&self) -> EvidenceEntry {
        EvidenceEntry {
            memory_id: MemoryId::from_be_bytes(self.memory_id_bytes),
            source_group: brain_core::SourceGroup::from_group_id(self.source_group_id),
            confidence_milli: self.confidence_milli,
            timestamp_unix_nanos: self.timestamp_unix_nanos,
            extractor_id: ExtractorId::from(self.extractor_id),
        }
    }
}

/// Byte coordinates checked against the source memory at publication.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatementCitation {
    memory_id_bytes: [u8; 16],
    start: u32,
    end: u32,
}

impl From<EvidenceSpan> for StatementCitation {
    fn from(span: EvidenceSpan) -> Self {
        Self {
            memory_id_bytes: span.memory_id().to_be_bytes(),
            start: span.start(),
            end: span.end(),
        }
    }
}

impl StatementCitation {
    pub fn memory_id(&self) -> MemoryId {
        MemoryId::from_be_bytes(self.memory_id_bytes)
    }

    pub fn start(&self) -> u32 {
        self.start
    }

    pub fn end(&self) -> u32 {
        self.end
    }
}

// ---------------------------------------------------------------------------
// Object encoding shim — keeps brain-core rkyv-free.
// ---------------------------------------------------------------------------

/// Private rkyv shim for `brain_core::StatementValue`.
///
/// One variant byte + one populated payload field; the rest are zero/
/// empty. Stable byte layout so readers can skim past the payload
/// without a full deserialize when only the discriminant matters.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
struct StatementValueBlob {
    /// `1=Text / 2=Integer / 3=Float / 4=Bool / 5=UnixNanos / 6=Blob /
    /// 7=Time` (a stated time, its single form in `text`).
    discriminant: u8,
    text: String,
    integer: i64,
    float: f64,
    boolean: u8,
    unix_nanos: u64,
    blob: Vec<u8>,
}

impl StatementValueBlob {
    fn from_value(v: &StatementValue) -> Self {
        let mut out = Self {
            discriminant: 0,
            text: String::new(),
            integer: 0,
            float: 0.0,
            boolean: 0,
            unix_nanos: 0,
            blob: Vec::new(),
        };
        match v {
            StatementValue::Text(s) => {
                out.discriminant = 1;
                out.text = s.clone();
            }
            StatementValue::Integer(n) => {
                out.discriminant = 2;
                out.integer = *n;
            }
            StatementValue::Float(f) => {
                out.discriminant = 3;
                out.float = *f;
            }
            StatementValue::Bool(b) => {
                out.discriminant = 4;
                out.boolean = u8::from(*b);
            }
            StatementValue::UnixNanos(n) => {
                out.discriminant = 5;
                out.unix_nanos = *n;
            }
            StatementValue::Blob(b) => {
                out.discriminant = 6;
                out.blob = b.clone();
            }
            StatementValue::Time(time) => {
                out.discriminant = 7;
                out.text = time.as_str().to_owned();
            }
        }
        out
    }

    fn to_value(&self) -> Option<StatementValue> {
        Some(match self.discriminant {
            1 => StatementValue::Text(self.text.clone()),
            2 => StatementValue::Integer(self.integer),
            3 => StatementValue::Float(self.float),
            4 => StatementValue::Bool(self.boolean != 0),
            5 => StatementValue::UnixNanos(self.unix_nanos),
            6 => StatementValue::Blob(self.blob.clone()),
            7 => StatementValue::Time(StatedTime::parse(&self.text)?),
            _ => return None,
        })
    }
}

/// Private rkyv shim for `brain_core::StatementObject`.
///
/// `discriminant`:
/// - `1` = `Entity(EntityId)` — payload in `entity_bytes`.
/// - `2` = `Value(StatementValue)` — payload in `value`.
/// - `3` = `Memory(MemoryId)` — payload in `memory_bytes`.
/// - `4` = `Statement(StatementId)` — payload in `statement_bytes`.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
struct StatementObjectBlob {
    discriminant: u8,
    entity_bytes: [u8; 16],
    value: StatementValueBlob,
    memory_bytes: [u8; 16],
    statement_bytes: [u8; 16],
}

impl StatementObjectBlob {
    fn from_object(o: &StatementObject) -> Self {
        let mut out = Self {
            discriminant: 0,
            entity_bytes: [0u8; 16],
            value: StatementValueBlob::from_value(&StatementValue::Bool(false)),
            memory_bytes: [0u8; 16],
            statement_bytes: [0u8; 16],
        };
        // The `value` field defaults to a Bool(false) shim — the
        // discriminant gates whether it's meaningful on the read
        // side. This keeps the struct fixed-shape regardless of
        // variant.
        out.value.discriminant = 0;
        out.value.text.clear();
        out.value.integer = 0;
        out.value.float = 0.0;
        out.value.boolean = 0;
        out.value.unix_nanos = 0;
        out.value.blob.clear();
        match o {
            StatementObject::Entity(id) => {
                out.discriminant = 1;
                out.entity_bytes = id.to_bytes();
            }
            StatementObject::Value(v) => {
                out.discriminant = 2;
                out.value = StatementValueBlob::from_value(v);
            }
            StatementObject::Memory(m) => {
                out.discriminant = 3;
                out.memory_bytes = m.to_be_bytes();
            }
            StatementObject::Statement(s) => {
                out.discriminant = 4;
                out.statement_bytes = s.to_bytes();
            }
        }
        out
    }

    fn to_object(&self) -> Option<StatementObject> {
        Some(match self.discriminant {
            1 => StatementObject::Entity(EntityId::from_bytes(self.entity_bytes)),
            2 => StatementObject::Value(self.value.to_value()?),
            3 => StatementObject::Memory(MemoryId::from_be_bytes(self.memory_bytes)),
            4 => StatementObject::Statement(StatementId::from_bytes(self.statement_bytes)),
            _ => return None,
        })
    }
}

/// Encode a `StatementObject` to bytes for `StatementMetadata.object_blob`.
#[must_use]
pub fn encode_object(o: &StatementObject) -> Vec<u8> {
    let blob = StatementObjectBlob::from_object(o);
    rkyv::to_bytes::<rkyv::rancor::Error>(&blob)
        .expect("StatementObjectBlob is rkyv-serializable")
        .into_vec()
}

/// Decode a `StatementObject` from `StatementMetadata.object_blob`.
/// Returns `None` if the bytes fail validation or the discriminant is
/// out of range — caller surfaces as `Storage` corruption.
#[must_use]
pub fn decode_object(bytes: &[u8]) -> Option<StatementObject> {
    let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
    aligned.extend_from_slice(bytes);
    let blob: StatementObjectBlob =
        rkyv::from_bytes::<StatementObjectBlob, rkyv::rancor::Error>(&aligned).ok()?;
    blob.to_object()
}

/// Map a `[0, 1]` confidence float to the 11-bucket coarse quantisation
/// used by `STATEMENTS_BY_PREDICATE_TABLE`.
#[must_use]
pub fn confidence_bucket(c: f32) -> u8 {
    let scaled = (c.clamp(0.0, 1.0) * 10.0).floor() as i32;
    scaled.clamp(0, 10) as u8
}

// ---------------------------------------------------------------------------
// Value structs.
// ---------------------------------------------------------------------------

/// Primary statement record. Carries every schema field in
/// rkyv-archived form.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct StatementMetadata {
    pub statement_id_bytes: [u8; 16],
    /// Owning namespace (tenant) — the outer half of the
    /// `(namespace, space)` scope key. Required; stamped from the
    /// caller's scope at create time (fail-closed by construction).
    pub namespace_id: u32,
    /// Owning space (app) — the inner half of the scope key.
    pub space_id_bytes: [u8; 16],
    /// Conversation/run this statement was extracted from — the REAL
    /// per-utterance `session_id`, copied from the source memory (or the
    /// explicit `STATEMENT_CREATE` request). `0` means the statement
    /// carries no session, and a filter naming a session never admits it.
    ///
    /// A GROUPING column, not an isolation boundary: `(namespace, space)`
    /// alone is the tenant wall, and the scope prefix of every secondary
    /// index leads with it. [`STATEMENTS_BY_SESSION_TABLE`] keys on this
    /// value below that prefix, so a session-scoped read ranges over one
    /// session inside one tenant.
    pub session_id: u64,
    pub chain_root_bytes: [u8; 16],
    pub version: u32,
    /// `brain_core::StatementKind::as_u8`: the six built-ins are
    /// Fact=0 / Preference=1 / Event=2 / Attribute=3 / Relation=4 /
    /// Directive=5, and any byte from `FIRST_CUSTOM_BYTE` (6) up is a
    /// user-declared `Custom` kind. The set is open.
    pub kind: u8,
    pub subject_entity_bytes: [u8; 16],
    /// Subject kind: `0` = `SubjectRef::Entity`, `1` = `SubjectRef::Pending`
    /// (in which case `subject_entity_bytes` holds the pending audit id),
    /// `2` = `SubjectRef::Memory` (the bytes hold the source memory id),
    /// `3` = `SubjectRef::Literal` (the bytes hold the words' literal id and
    /// `literal_words` the words).
    pub subject_kind: u8,
    /// A literal subject's reference label, its position in
    /// [`brain_core::nodes::ReferenceLabel::ALL`]; [`NO_LABEL`] for none and
    /// for every other subject.
    literal_label: u8,
    /// `1` when the occurred time is approximate, else `0`.
    occurred_approximate: u8,
    pub predicate_id: u32,
    /// rkyv-encoded `StatementObject` (via [`encode_object`]).
    pub object_blob: Vec<u8>,
    pub object_discriminant: u8,
    pub confidence: f32,
    pub extractor_id: u32,
    pub schema_version: u32,
    pub extracted_at_unix_nanos: u64,
    pub valid_from_unix_nanos: Option<u64>,
    pub valid_to_unix_nanos: Option<u64>,
    /// Required for Event kind; `None` otherwise.
    pub event_at_unix_nanos: Option<u64>,
    /// The event's time as its source states it, in its single
    /// [`StatedTime`] form; Event kind only.
    pub event_time: Option<String>,
    /// When what the claim states happened or began; see
    /// [`brain_core::OccurredTime`].
    occurred: Option<OccurredRow>,
    /// The words of a literal subject; empty exactly when `subject_kind` is
    /// not literal.
    literal_words: String,
    pub superseded_by_bytes: Option<[u8; 16]>,
    pub supersedes_bytes: Option<[u8; 16]>,
    /// Inline evidence list, bounded at `INLINE_EVIDENCE_CAP = 8`
    /// entries; beyond that the list spills into
    /// [`EVIDENCE_OVERFLOW_TABLE`].
    pub evidence_inline: Vec<EvidenceEntryRow>,
    pub evidence_overflow_id_bytes: Option<[u8; 16]>,
    citation_spans: Vec<StatementCitation>,
    pub tombstoned: u8,
    pub tombstoned_at_unix_nanos: Option<u64>,
    pub tombstone_reason: u8,
    /// Record-time invalidation. `Some(t)` means the substrate stopped
    /// believing the row at unix-nanos `t` (supersession / tombstone /
    /// FORGET cascade). `None` for rows the substrate still believes —
    /// it is the record-time analogue of `valid_to_unix_nanos`, which
    /// tracks object-time.
    pub record_invalidated_at_unix_nanos: Option<u64>,
    pub is_current: u8,
    /// Bit flags. Bits in use:
    /// - bit 0: row was authored from an open-vocabulary write
    ///   (predicate origin is `ImplicitFromWrite`).
    pub flags: u32,
    /// `1` if the row is stateful (per-statement signal), `0` otherwise.
    /// Copied from `PredicateDefinition.is_stateful` at write time.
    pub is_stateful: u8,
    /// The one stored state this claim is in; see
    /// [`crate::statement::resolve::currency_to_byte`].
    pub currency: u8,
    /// The record-axis instant this claim entered `currency`.
    pub state_since_unix_nanos: u64,
    /// Whether the claim affirms its object or denies it; see
    /// [`crate::statement::resolve::polarity_to_byte`]. Stored, never
    /// inferred from the text.
    pub polarity: u8,
    /// Whether the claim states what holds or a commitment; see
    /// [`crate::statement::resolve::modality_to_byte`]. Stored, never
    /// inferred from the text.
    pub modality: u8,
    /// Provenance tier; see [`crate::statement::resolve::tier_to_byte`]. A
    /// higher tier wins outright in a single-valued cell and between two claims
    /// naming one object; claims naming different objects of a multi-valued
    /// cell coexist whatever their tiers.
    pub tier: u8,
    /// Stable identifier of the key that wrote the claim. Two claims carrying
    /// one `writer_key_id` are one channel, which is what the resolution
    /// ladder reads to tell a source correcting itself from a dispute between
    /// two sources.
    pub writer_key_id: u64,
    /// The subject a delegated write was made on behalf of. `None` is a
    /// first-party write, and a claim written through a subject's own channel
    /// is never defeated silently by a tier comparison.
    pub writer_acts_as: Option<[u8; 16]>,
    /// Which kind of subject `writer_acts_as` holds — the same encoding as
    /// `subject_kind`. Carries no meaning when `writer_acts_as` is `None`.
    pub writer_acts_as_kind: u8,
    /// The end user whose memory asserted this claim — not
    /// `subject_entity_bytes`, which is the S of the triple. Plaintext beside
    /// the other scope columns, so the claims an erasure would have to find
    /// can be found. `None` on a claim with no contributing end user.
    pub asserted_by_bytes: Option<[u8; 16]>,
    /// The entity that stated this claim in its memory
    /// ([`brain_core::Statement::stated_by`]); `None` when the memory names no
    /// stating entity.
    pub stated_by_bytes: Option<[u8; 16]>,
    /// The prior validity end and the bound that displaced it.
    #[rkyv(with = rkyv::with::MapNiche<rkyv::with::AsBox>)]
    displaced_end: Option<DisplacedEnd>,
}

/// Bit flags written to [`StatementMetadata::flags`].
pub mod statement_flags {
    /// The statement was authored against a predicate interned by an open-vocabulary write.
    pub const IMPLICIT_PREDICATE: u32 = 1 << 0;
}

/// The stored form of a [`OccurredTime`]'s bounds: its start and its end
/// (equal to the start when the time bounds none). The row's
/// `occurred_approximate` keeps whether it is approximate.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
struct OccurredRow {
    start_unix_nanos: i64,
    end_unix_nanos: i64,
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq)]
struct DisplacedEnd {
    before: Option<u64>,
    after: u64,
}

impl From<OccurredTime> for OccurredRow {
    fn from(time: OccurredTime) -> Self {
        Self {
            start_unix_nanos: time.start_unix_nanos(),
            end_unix_nanos: time.end_unix_nanos().unwrap_or(time.start_unix_nanos()),
        }
    }
}

impl OccurredRow {
    fn time(self, approximate: bool) -> Option<OccurredTime> {
        let end = (self.end_unix_nanos != self.start_unix_nanos).then_some(self.end_unix_nanos);
        OccurredTime::new(self.start_unix_nanos, end, approximate)
    }
}

/// The stored label byte of a literal subject the composer did not label,
/// and of every other subject: past every position of
/// [`brain_core::nodes::ReferenceLabel::ALL`].
const NO_LABEL: u8 = u8::MAX;

fn label_byte(label: Option<brain_core::nodes::ReferenceLabel>) -> u8 {
    label
        .and_then(|label| {
            brain_core::nodes::ReferenceLabel::ALL
                .iter()
                .position(|known| *known == label)
        })
        .and_then(|at| u8::try_from(at).ok())
        .unwrap_or(NO_LABEL)
}

fn literal_subject_of(words: &str, label: u8) -> Option<LiteralSubject> {
    let label = match label {
        NO_LABEL => None,
        at => Some(*brain_core::nodes::ReferenceLabel::ALL.get(usize::from(at))?),
    };
    LiteralSubject::new(words, label)
}

impl StatementMetadata {
    #[must_use]
    pub fn validity_interval(&self) -> brain_core::nodes::relation::ValidityInterval {
        brain_core::nodes::relation::ValidityInterval::stored(
            self.valid_from_unix_nanos,
            self.valid_to_unix_nanos,
        )
    }

    /// For a superseded claim, retain the end the successor replaced.
    pub fn record_displaced_end(&mut self, before: Option<u64>) {
        self.displaced_end = self
            .valid_to_unix_nanos
            .filter(|&after| before.is_none_or(|before| after < before))
            .map(|after| DisplacedEnd { before, after });
    }

    pub fn close_for_successor(&mut self, start: u64) {
        let before = self.valid_to_unix_nanos;
        let end = start.max(self.valid_from_unix_nanos.unwrap_or_default());
        self.valid_to_unix_nanos = Some(before.map_or(end, |prior| prior.min(end)));
        self.record_displaced_end(before);
    }

    /// Undo only the bound still owned by the displacement being removed.
    pub fn restore_displaced_end(&mut self) -> bool {
        let Some(end) = self.displaced_end.take() else {
            return false;
        };
        if self.valid_to_unix_nanos != Some(end.after) {
            return false;
        }
        self.valid_to_unix_nanos = end.before;
        true
    }

    pub fn clear_displaced_end(&mut self) {
        self.displaced_end = None;
    }

    /// The words of a literal subject, when the subject is one.
    #[must_use]
    pub fn literal_subject(&self) -> Option<LiteralSubject> {
        (self.subject_kind == subject_kind_byte::LITERAL)
            .then(|| literal_subject_of(&self.literal_words, self.literal_label))
            .flatten()
    }

    /// Re-subject a literal-subject row to `entity`, the referent its words
    /// were later bound to. A row of any other subject is left as it is.
    pub fn promote_literal_subject(&mut self, entity: EntityId) {
        if self.subject_kind == subject_kind_byte::LITERAL {
            self.subject_kind = subject_kind_byte::ENTITY;
            self.subject_entity_bytes = entity.to_bytes();
            self.literal_words = String::new();
            self.literal_label = NO_LABEL;
        }
    }

    /// When what the claim states happened or began, when its words cite a
    /// time that resolves.
    #[must_use]
    pub fn occurred(&self) -> Option<OccurredTime> {
        self.occurred
            .and_then(|row| row.time(self.occurred_approximate != 0))
    }

    /// Citations that may support, facet, step or link a claim, in insertion
    /// order. Only entity subjects qualify.
    pub fn canonical_citations(&self) -> impl Iterator<Item = &StatementCitation> {
        self.checked_citations(self.subject_kind == ENTITY)
    }

    /// Citations that can make an entity- or literal-subject row visible in a
    /// listing, in insertion order.
    pub fn listed_citations(&self) -> impl Iterator<Item = &StatementCitation> {
        self.checked_citations(matches!(self.subject_kind, ENTITY | LITERAL))
    }

    fn checked_citations(
        &self,
        subject_admitted: bool,
    ) -> impl Iterator<Item = &StatementCitation> {
        let fact_admitted = subject_admitted && matches!(self.object_discriminant, 1 | 2);
        self.citation_spans.iter().filter(move |citation| {
            fact_admitted
                && citation.start < citation.end
                && citation.memory_id().namespace().raw() == self.namespace_id
                && (self.evidence_overflow_id_bytes.is_some()
                    || self
                        .evidence_inline
                        .iter()
                        .any(|entry| entry.memory_id_bytes == citation.memory_id_bytes))
        })
    }

    /// Contributor identity and confidence are stored independently of citation coordinates.
    pub fn extend_canonical_citations(&mut self, spans: &[EvidenceSpan]) {
        for citation in spans.iter().copied().map(StatementCitation::from) {
            if !self.citation_spans.contains(&citation) {
                self.citation_spans.push(citation);
            }
        }
    }

    /// Replace the citation spans with those of `sources`, in order and
    /// without repeats.
    pub fn set_citations_from(&mut self, sources: &[&StatementMetadata]) {
        self.citation_spans.clear();
        for source in sources {
            for citation in &source.citation_spans {
                if !self.citation_spans.contains(citation) {
                    self.citation_spans.push(*citation);
                }
            }
        }
    }

    pub fn remove_canonical_citations(&mut self, memory: MemoryId) {
        let memory = memory.to_be_bytes();
        self.citation_spans
            .retain(|citation| citation.memory_id_bytes != memory);
    }

    #[must_use]
    pub fn statement_id(&self) -> StatementId {
        StatementId::from(self.statement_id_bytes)
    }

    /// The owning namespace (tenant) of this statement.
    #[must_use]
    pub fn namespace(&self) -> NamespaceId {
        NamespaceId::from(self.namespace_id)
    }

    /// The owning space of this statement.
    #[must_use]
    pub fn space_id(&self) -> SpaceId {
        SpaceId::from(self.space_id_bytes)
    }

    /// The `(namespace, space)` scope this statement belongs to.
    #[must_use]
    pub fn scope(&self) -> RowScope {
        RowScope::from_bytes(self.namespace_id, self.space_id_bytes)
    }

    /// The conversation/run this statement was extracted from.
    #[must_use]
    pub fn session(&self) -> brain_core::SessionId {
        brain_core::SessionId::from(self.session_id)
    }

    #[must_use]
    pub fn chain_root(&self) -> StatementId {
        StatementId::from(self.chain_root_bytes)
    }

    pub fn kind(&self) -> Option<StatementKind> {
        // Every byte decodes to a valid kind now (builtin 0..=5, else
        // Custom). The `Option` is retained so existing callers keep their
        // `?` / `ok_or` ergonomics; it is always `Some`.
        Some(StatementKind::from_u8(self.kind))
    }

    #[must_use]
    pub fn is_tombstoned(&self) -> bool {
        self.tombstoned != 0
    }

    #[must_use]
    pub fn is_current(&self) -> bool {
        self.is_current != 0
    }

    /// Whether a read can still reach this claim, on either axis — which is
    /// what makes a citation it carries a **readable** citation (§9).
    ///
    /// Three states fail it, and each is excluded from every read rather than
    /// merely not current:
    ///
    /// - **tombstoned** — the row is withdrawn storage: no read reports it,
    ///   and the reclamation sweep removes it outright once its grace closes;
    /// - **`Voided`** — declared never to have been true, so a world-time
    ///   read excludes the interval instead of reporting one that ended
    ///   (§7a);
    /// - **`Retracted`** — withdrawn by an operation naming the claim.
    ///
    /// `Superseded`, `Contested`, `Stale` and `Unsupported` all pass: the
    /// record axis keeps a displaced claim, a contested cell returns every
    /// contesting claim marked as such, and an unsupported claim is revivable
    /// (**I7**). A claim in one of those states is still something a read can
    /// hand back, so a citation it makes is still a citation that must not
    /// point at nothing.
    #[must_use]
    pub fn is_readable(&self) -> bool {
        !self.is_tombstoned()
            && self.currency != crate::statement::resolve::currency_byte::VOIDED
            && self.currency != crate::statement::resolve::currency_byte::RETRACTED
    }
}

impl StatementMetadata {
    /// Convenience: read the named [`statement_flags`] bit.
    #[must_use]
    pub fn has_flag(&self, bit: u32) -> bool {
        self.flags & bit != 0
    }

    /// Set the named bit, returning whether the flag word changed.
    pub fn set_flag(&mut self, bit: u32) -> bool {
        let old = self.flags;
        self.flags |= bit;
        old != self.flags
    }

    /// Clear the named bit, returning whether the flag word changed.
    pub fn clear_flag(&mut self, bit: u32) -> bool {
        let old = self.flags;
        self.flags &= !bit;
        old != self.flags
    }
}

impl_redb_rkyv_value!(
    StatementMetadata,
    "brain_metadata::StatementMetadata::DisplacedEnd"
);

/// Overflow row for statements whose inline evidence list outgrew the
/// `INLINE_EVIDENCE_CAP = 8` inline budget. Five parallel vectors —
/// index `i` across all five is one `EvidenceEntry`.
///
/// `source_group_ids[i]` with `memory_ids[i]` is entry `i`'s corroboration key.
/// Independent credentials citing one memory remain distinct in overflow just
/// as they do in the inline buffer.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EvidenceOverflow {
    pub overflow_id_bytes: [u8; 16],
    pub memory_ids: Vec<[u8; 16]>,
    pub source_group_ids: Vec<u64>,
    pub extractor_ids: Vec<u32>,
    pub confidences_milli: Vec<u16>,
    pub timestamps_unix_nanos: Vec<u64>,
    pub created_at_unix_nanos: u64,
}

impl EvidenceOverflow {
    /// Build an overflow row from a slice of brain-core
    /// `EvidenceEntry` values. The five parallel vectors line up:
    /// `memory_ids[i]`, `source_group_ids[i]`, `confidences_milli[i]`,
    /// `timestamps[i]`, `extractor_ids[i]` together describe entry `i`.
    #[must_use]
    pub fn from_entries(
        overflow_id: EvidenceOverflowId,
        entries: &[EvidenceEntry],
        created_at_unix_nanos: u64,
    ) -> Self {
        let n = entries.len();
        let mut memory_ids = Vec::with_capacity(n);
        let mut source_group_ids = Vec::with_capacity(n);
        let mut extractor_ids = Vec::with_capacity(n);
        let mut confidences_milli = Vec::with_capacity(n);
        let mut timestamps_unix_nanos = Vec::with_capacity(n);
        for e in entries {
            memory_ids.push(e.memory_id.to_be_bytes());
            source_group_ids.push(e.source_group.group_id());
            extractor_ids.push(e.extractor_id.raw());
            confidences_milli.push(e.confidence_milli);
            timestamps_unix_nanos.push(e.timestamp_unix_nanos);
        }
        Self {
            overflow_id_bytes: overflow_id.to_bytes(),
            memory_ids,
            source_group_ids,
            extractor_ids,
            confidences_milli,
            timestamps_unix_nanos,
            created_at_unix_nanos,
        }
    }

    #[must_use]
    pub fn overflow_id(&self) -> EvidenceOverflowId {
        EvidenceOverflowId::from(self.overflow_id_bytes)
    }

    /// Project the five parallel vectors back into a `Vec<EvidenceEntry>`.
    /// Truncates to the shortest vector length defensively — corrupt
    /// rows should never reach here (rkyv `check_bytes` validates).
    #[must_use]
    pub fn to_entries(&self) -> Vec<EvidenceEntry> {
        let n = self
            .memory_ids
            .len()
            .min(self.source_group_ids.len())
            .min(self.extractor_ids.len())
            .min(self.confidences_milli.len())
            .min(self.timestamps_unix_nanos.len());
        (0..n)
            .map(|i| EvidenceEntry {
                memory_id: MemoryId::from_be_bytes(self.memory_ids[i]),
                source_group: brain_core::SourceGroup::from_group_id(self.source_group_ids[i]),
                confidence_milli: self.confidences_milli[i],
                timestamp_unix_nanos: self.timestamps_unix_nanos[i],
                extractor_id: ExtractorId::from(self.extractor_ids[i]),
            })
            .collect()
    }
}

impl_redb_rkyv_value!(EvidenceOverflow, "brain_metadata::EvidenceOverflow");

// ---------------------------------------------------------------------------
// Subject-reference bytes.
// ---------------------------------------------------------------------------

/// The stored byte for each [`SubjectRef`] variant. Stable; never reassigned.
/// Used by `subject_kind` and, for a delegated write, by
/// `writer_acts_as_kind`.
pub mod subject_kind_byte {
    pub const ENTITY: u8 = 0;
    pub const PENDING: u8 = 1;
    pub const MEMORY: u8 = 2;
    pub const LITERAL: u8 = 3;
}

/// Split a subject reference into its 16 identity bytes and its kind byte.
/// Entity, memory and audit ids occupy disjoint byte spaces, so the kind byte
/// is what disambiguates them on read.
#[must_use]
pub fn subject_to_bytes(subject: SubjectRef) -> ([u8; 16], u8) {
    match subject {
        SubjectRef::Entity(id) => (id.to_bytes(), subject_kind_byte::ENTITY),
        SubjectRef::Pending(audit) => (audit.to_bytes(), subject_kind_byte::PENDING),
        SubjectRef::Memory(id) => (id.to_be_bytes(), subject_kind_byte::MEMORY),
        SubjectRef::Literal(id) => (id.to_bytes(), subject_kind_byte::LITERAL),
    }
}

/// Rebuild a subject reference from its stored bytes. An unrecognised kind
/// byte is corruption, not a default: naming a subject the engine cannot
/// classify is the one outcome the kind byte exists to prevent.
#[must_use]
pub fn subject_from_bytes(bytes: [u8; 16], kind: u8) -> Option<SubjectRef> {
    Some(match kind {
        subject_kind_byte::ENTITY => SubjectRef::Entity(EntityId::from_bytes(bytes)),
        subject_kind_byte::PENDING => SubjectRef::Pending(brain_core::AuditId::from_bytes(bytes)),
        subject_kind_byte::MEMORY => {
            SubjectRef::Memory(brain_core::MemoryId::from_raw(u128::from_be_bytes(bytes)))
        }
        subject_kind_byte::LITERAL => SubjectRef::Literal(brain_core::LiteralId::from_bytes(bytes)),
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// Projections — Statement (brain-core) ↔ StatementMetadata (rkyv row).
// ---------------------------------------------------------------------------

/// `Statement → StatementMetadata`. The `is_current` byte is derived from the
/// claim's stored state together with `superseded_by` / `tombstoned`;
/// validity-window timing is left to query-time, because a lapsed lease and a
/// future plan are both current rows a read declines to report.
#[must_use]
pub fn metadata_from_statement(s: &Statement, scope: RowScope) -> StatementMetadata {
    let (subject_entity_bytes, subject_kind) = subject_to_bytes(s.subject);
    let object_discriminant = s.object.discriminant() + 1;
    let object_blob = encode_object(&s.object);

    let (evidence_inline, evidence_overflow_id_bytes) = match &s.evidence {
        EvidenceRef::Inline(entries) => {
            let rows: Vec<EvidenceEntryRow> =
                entries.iter().map(EvidenceEntryRow::from_entry).collect();
            (rows, None)
        }
        EvidenceRef::Overflow(id) => (Vec::new(), Some(id.to_bytes())),
    };

    let tombstoned = u8::from(s.tombstoned);
    let tombstone_reason = s
        .tombstone_reason
        .map(|r| r.as_u8())
        .unwrap_or(tombstone_reason::NOT_TOMBSTONED);

    // A row the cell index reports as current must be one a read may report a
    // value from. `Contested` is displaced by nobody and tombstoned by
    // nobody, so without the state in this expression it would land current.
    let is_current =
        u8::from(s.currency.reportable() && !s.tombstoned && s.superseded_by.is_none());

    let (writer_acts_as, writer_acts_as_kind) = match s.writer.acts_as {
        Some(subject) => {
            let (bytes, kind) = subject_to_bytes(subject);
            (Some(bytes), kind)
        }
        None => (None, subject_kind_byte::ENTITY),
    };

    StatementMetadata {
        statement_id_bytes: s.id.to_bytes(),
        namespace_id: scope.namespace_id,
        space_id_bytes: scope.space_id_bytes,
        // Default session; the create/supersede helpers stamp the real
        // per-utterance session onto the row after building it (the
        // brain-core `Statement` carries no session slot).
        session_id: brain_core::SessionId::NONE.raw(),
        chain_root_bytes: s.chain_root.to_bytes(),
        version: s.version,
        kind: s.kind.as_u8(),
        subject_entity_bytes,
        subject_kind,
        predicate_id: s.predicate.raw(),
        object_blob,
        object_discriminant,
        confidence: s.confidence,
        extractor_id: s.extractor_id.raw(),
        schema_version: s.schema_version,
        extracted_at_unix_nanos: s.extracted_at_unix_nanos,
        valid_from_unix_nanos: s.valid_from_unix_nanos,
        valid_to_unix_nanos: s.valid_to_unix_nanos,
        displaced_end: None,
        event_at_unix_nanos: s.event_at_unix_nanos,
        event_time: s.event_time.as_ref().map(|time| time.as_str().to_owned()),
        occurred: s.occurred.map(OccurredRow::from),
        literal_words: s
            .literal_subject
            .as_ref()
            .map_or_else(String::new, |literal| literal.words().to_owned()),
        literal_label: label_byte(s.literal_subject.as_ref().and_then(LiteralSubject::label)),
        occurred_approximate: u8::from(s.occurred.is_some_and(|time| time.approximate())),
        superseded_by_bytes: s.superseded_by.map(StatementId::to_bytes),
        supersedes_bytes: s.supersedes.map(StatementId::to_bytes),
        evidence_inline,
        evidence_overflow_id_bytes,
        citation_spans: Vec::new(),
        tombstoned,
        tombstoned_at_unix_nanos: s.tombstoned_at_unix_nanos,
        tombstone_reason,
        record_invalidated_at_unix_nanos: s.record_invalidated_at_unix_nanos,
        is_current,
        flags: 0,
        is_stateful: u8::from(s.is_stateful),
        currency: crate::statement::resolve::currency_to_byte(s.currency),
        state_since_unix_nanos: s.state_since_unix_nanos,
        polarity: crate::statement::resolve::polarity_to_byte(s.polarity),
        modality: crate::statement::resolve::modality_to_byte(s.modality),
        tier: crate::statement::resolve::tier_to_byte(s.tier),
        writer_key_id: s.writer.key_id,
        writer_acts_as,
        writer_acts_as_kind,
        asserted_by_bytes: s.asserted_by.map(brain_core::SubjectId::to_bytes),
        stated_by_bytes: s.stated_by.map(EntityId::to_bytes),
    }
}

/// `StatementMetadata → Statement`. Decodes the `object_blob` and the
/// inline-evidence rows. Overflow evidence is returned as
/// `EvidenceRef::Overflow(id)` — caller resolves to inline values via
/// a follow-up `evidence_overflow_load` call.
#[must_use]
pub fn statement_from_metadata(m: &StatementMetadata) -> Option<Statement> {
    let kind = m.kind()?;
    let object = decode_object(&m.object_blob)?;

    let subject = subject_from_bytes(m.subject_entity_bytes, m.subject_kind)?;

    // Stored channels supply writer provenance to the ladder. Corroboration
    // groups belong to the evidence entries; new citations require the live
    // authenticated channel. The row carries no credential group for its writer.
    // An undecodable delegated subject refuses the row.
    let writer = match m.writer_acts_as {
        Some(bytes) => brain_core::WriterChannel::delegated(
            m.writer_key_id,
            m.writer_key_id,
            subject_from_bytes(bytes, m.writer_acts_as_kind)?,
        ),
        None => brain_core::WriterChannel::first_party(m.writer_key_id),
    };

    let evidence = if let Some(bytes) = m.evidence_overflow_id_bytes {
        EvidenceRef::Overflow(EvidenceOverflowId::from(bytes))
    } else {
        let entries: SmallVec<[EvidenceEntry; INLINE_EVIDENCE_CAP]> = m
            .evidence_inline
            .iter()
            .map(EvidenceEntryRow::to_entry)
            .collect();
        EvidenceRef::Inline(Box::new(entries))
    };

    let tombstone_reason = brain_core::TombstoneReason::from_u8(m.tombstone_reason);

    Some(Statement {
        id: m.statement_id(),
        kind,
        subject,
        predicate: PredicateId::from(m.predicate_id),
        object,
        confidence: m.confidence,
        evidence,
        extractor_id: ExtractorId::from(m.extractor_id),
        extracted_at_unix_nanos: m.extracted_at_unix_nanos,
        schema_version: m.schema_version,
        valid_from_unix_nanos: m.valid_from_unix_nanos,
        valid_to_unix_nanos: m.valid_to_unix_nanos,
        event_at_unix_nanos: m.event_at_unix_nanos,
        event_time: match &m.event_time {
            Some(time) => Some(StatedTime::parse(time)?),
            None => None,
        },
        occurred: match m.occurred {
            Some(row) => Some(row.time(m.occurred_approximate != 0)?),
            None => None,
        },
        literal_subject: match subject {
            SubjectRef::Literal(_) => Some(literal_subject_of(&m.literal_words, m.literal_label)?),
            _ if m.literal_words.is_empty() => None,
            _ => return None,
        },
        version: m.version,
        superseded_by: m.superseded_by_bytes.map(StatementId::from),
        supersedes: m.supersedes_bytes.map(StatementId::from),
        chain_root: m.chain_root(),
        tombstoned: m.is_tombstoned(),
        tombstoned_at_unix_nanos: m.tombstoned_at_unix_nanos,
        tombstone_reason,
        record_invalidated_at_unix_nanos: m.record_invalidated_at_unix_nanos,
        is_stateful: m.is_stateful != 0,
        polarity: crate::statement::resolve::polarity_from_byte(m.polarity)?,
        modality: crate::statement::resolve::modality_from_byte(m.modality)?,
        tier: crate::statement::resolve::tier_from_byte(m.tier)?,
        writer,
        asserted_by: m.asserted_by_bytes.map(brain_core::SubjectId::from_bytes),
        stated_by: m.stated_by_bytes.map(EntityId::from_bytes),
        currency: crate::statement::resolve::currency_from_byte(m.currency)?,
        state_since_unix_nanos: m.state_since_unix_nanos,
    })
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::fresh_db;
    use brain_core::{EntityId, MemoryId, SessionId};
    use redb::ReadableDatabase;
    use redb::ReadableTable;

    fn sample_evidence_entry(byte: u8, confidence_milli: u16) -> EvidenceEntry {
        EvidenceEntry {
            memory_id: MemoryId::pack((byte as u16).into(), SessionId::NONE.into(), 0),
            // Each entry carries a distinct corroborating credential group.
            source_group: brain_core::SourceGroup::from_group_id(u64::from(byte) + 100),
            confidence_milli,
            timestamp_unix_nanos: 1_700_000_000_000_000_000,
            extractor_id: ExtractorId::from(0),
        }
    }

    #[test]
    fn object_encoding_round_trip_all_variants() {
        let cases = [
            StatementObject::Entity(EntityId::new()),
            StatementObject::Value(StatementValue::Text("hello".into())),
            StatementObject::Value(StatementValue::Integer(-42)),
            StatementObject::Value(StatementValue::Float(3.5)),
            StatementObject::Value(StatementValue::Bool(true)),
            StatementObject::Value(StatementValue::UnixNanos(1_700_000_000)),
            StatementObject::Value(StatementValue::Blob(vec![0xDE, 0xAD, 0xBE, 0xEF])),
            StatementObject::Memory(MemoryId::pack(7, SessionId::NONE.into(), 0)),
            StatementObject::Statement(StatementId::new()),
        ];
        for o in cases {
            let bytes = encode_object(&o);
            let back = decode_object(&bytes).unwrap();
            assert_eq!(back, o);
        }
    }

    /// Every claim field the resolution ladder reads survives the row.
    /// Losing any of them reloads a stored claim with provenance it never had,
    /// and the ladder then decides the next write against the wrong pair.
    #[test]
    fn the_claim_fields_the_ladder_reads_survive_the_row() {
        let subject = SubjectRef::Entity(EntityId::new());
        let channels = [
            brain_core::WriterChannel::first_party(0),
            brain_core::WriterChannel::first_party(7),
            brain_core::WriterChannel::delegated(3, 9, subject),
            brain_core::WriterChannel::delegated(
                3,
                9,
                SubjectRef::Memory(MemoryId::pack(3, SessionId::NONE.into(), 0)),
            ),
        ];
        for writer in channels {
            for polarity in [brain_core::Polarity::Affirmed, brain_core::Polarity::Denied] {
                for tier in [
                    brain_core::TrustTier::Reported,
                    brain_core::TrustTier::Observed,
                    brain_core::TrustTier::Asserted,
                    brain_core::TrustTier::Curated,
                ] {
                    let s = Statement::new_root(
                        StatementId::new(),
                        StatementKind::Fact,
                        subject,
                        PredicateId::from(7u32),
                        StatementObject::Value(StatementValue::Text("blue".into())),
                        polarity,
                        tier,
                        writer,
                        0.9,
                        EvidenceRef::default(),
                        ExtractorId::from(0),
                        1_700_000_000_000_000_000,
                        1,
                    );
                    let scope = RowScope::from_bytes(0, [0xAB; 16]);
                    let back = statement_from_metadata(&metadata_from_statement(&s, scope))
                        .expect("a row this crate wrote must decode");
                    assert_eq!(back.polarity, polarity);
                    assert_eq!(back.tier, tier);
                    assert_eq!(back.writer.identity(), writer.identity());
                    assert_eq!(back.writer.acts_as, writer.acts_as);
                }
            }
        }
    }

    /// A claim no read may report a value from must not be reachable under the
    /// cell index's current prefix. `Contested` is displaced by nobody and
    /// tombstoned by nobody, which is exactly how it used to land current.
    #[test]
    fn only_a_reportable_state_sets_the_current_bit() {
        let s = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(EntityId::new()),
            PredicateId::from(7u32),
            StatementObject::Value(StatementValue::Text("blue".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            1_700_000_000_000_000_000,
            1,
        );
        let scope = RowScope::from_bytes(0, [0xAB; 16]);
        assert!(metadata_from_statement(&s, scope).is_current());
        for state in [
            brain_core::Currency::Superseded,
            brain_core::Currency::Contested,
            brain_core::Currency::Stale,
            brain_core::Currency::Unsupported,
            brain_core::Currency::Retracted,
        ] {
            let mut s = s.clone();
            s.currency = state;
            assert!(
                !metadata_from_statement(&s, scope).is_current(),
                "{state:?} must not set the current bit"
            );
        }
    }

    /// A stored byte the engine cannot name is corruption, and the projection
    /// refuses the row rather than inventing the provenance it is missing.
    #[test]
    fn an_unknown_claim_byte_refuses_the_row() {
        let s = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(EntityId::new()),
            PredicateId::from(7u32),
            StatementObject::Value(StatementValue::Text("blue".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::delegated(9, 9, SubjectRef::Entity(EntityId::new())),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            1_700_000_000_000_000_000,
            1,
        );
        let scope = RowScope::from_bytes(0, [0xAB; 16]);
        let good = metadata_from_statement(&s, scope);
        assert!(statement_from_metadata(&good).is_some());

        let mut m = good.clone();
        m.polarity = 9;
        assert!(statement_from_metadata(&m).is_none(), "polarity");
        let mut m = good.clone();
        m.tier = 9;
        assert!(statement_from_metadata(&m).is_none(), "tier");
        let mut m = good.clone();
        m.currency = 9;
        assert!(statement_from_metadata(&m).is_none(), "currency");
        let mut m = good.clone();
        m.writer_acts_as_kind = 9;
        assert!(statement_from_metadata(&m).is_none(), "acts_as kind");
        let mut m = good;
        m.subject_kind = 9;
        assert!(statement_from_metadata(&m).is_none(), "subject kind");
    }

    #[test]
    fn confidence_bucket_clamps() {
        assert_eq!(confidence_bucket(0.0), 0);
        assert_eq!(confidence_bucket(0.05), 0);
        assert_eq!(confidence_bucket(0.5), 5);
        assert_eq!(confidence_bucket(0.95), 9);
        assert_eq!(confidence_bucket(1.0), 10);
        assert_eq!(confidence_bucket(-0.5), 0);
        assert_eq!(confidence_bucket(2.0), 10);
        assert_eq!(confidence_bucket(f32::NAN), 0);
    }

    #[test]
    fn evidence_overflow_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let id = EvidenceOverflowId::new();
        let entries: Vec<EvidenceEntry> = (1..=10)
            .map(|i| sample_evidence_entry(i as u8, (i as u16) * 100))
            .collect();
        let row = EvidenceOverflow::from_entries(id, &entries, 1_700_000_000_000_000_000);
        let key = evidence_overflow_key(RowScope::from_bytes(7, [8; 16]), row.overflow_id_bytes);

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE).unwrap();
            t.insert(&key, &row).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(EVIDENCE_OVERFLOW_TABLE).unwrap();
        let got = t.get(&key).unwrap().unwrap().value();
        assert_eq!(got, row);
        let back = got.to_entries();
        assert_eq!(back, entries);
    }

    #[test]
    fn evidence_overflow_scope_ranges_isolate_and_round_trip_interleaved_ids() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let scope = RowScope::from_bytes(7, [8; 16]);
        let sibling = RowScope::from_bytes(7, [9; 16]);
        let stranger = RowScope::from_bytes(8, [8; 16]);
        let absent = RowScope::from_bytes(7, [10; 16]);
        let entries = vec![sample_evidence_entry(1, 750)];
        let expected: Vec<_> = [[0; 16], [2; 16], [0xff; 16]]
            .into_iter()
            .map(|id| {
                (
                    evidence_overflow_key(scope, id),
                    EvidenceOverflow::from_entries(EvidenceOverflowId::from(id), &entries, 123),
                )
            })
            .collect();
        let wtxn = db.begin_write().unwrap();
        {
            let mut table = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE).unwrap();
            for (key, row) in &expected {
                table.insert(key, row).unwrap();
            }
            for other in [sibling, stranger] {
                for id in [[1; 16], [3; 16]] {
                    let row =
                        EvidenceOverflow::from_entries(EvidenceOverflowId::from(id), &entries, 456);
                    table
                        .insert(&evidence_overflow_key(other, id), &row)
                        .unwrap();
                }
            }
        }
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(EVIDENCE_OVERFLOW_TABLE).unwrap();
        let (lo, hi) = evidence_overflow_scope_bounds(scope);
        let rows: Vec<_> = table
            .range(lo..=hi)
            .unwrap()
            .map(|entry| {
                let (key, row) = entry.unwrap();
                (key.value(), row.value())
            })
            .collect();
        assert_eq!(rows, expected);
        assert_eq!(rows[1].1.to_entries(), entries);
        let (lo, hi) = evidence_overflow_scope_bounds(absent);
        assert_eq!(table.range(lo..=hi).unwrap().count(), 0);
        assert!(table
            .get(&evidence_overflow_key(sibling, [2; 16]))
            .unwrap()
            .is_none());
        for other in [sibling, stranger] {
            let (lo, hi) = evidence_overflow_scope_bounds(other);
            let keys: Vec<_> = table
                .range(lo..=hi)
                .unwrap()
                .map(|entry| entry.unwrap().0.value())
                .collect();
            assert_eq!(
                keys,
                vec![
                    evidence_overflow_key(other, [1; 16]),
                    evidence_overflow_key(other, [3; 16]),
                ]
            );
        }
    }
}
