//! Record-time history in one space records generation.

use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::ops::Bound::{Excluded, Included};
use std::sync::Arc;

use brain_core::{
    EdgeKindRef, EdgeOrigin, EvidenceEntry, MemoryId, NodeRef, Statement,
    DEFAULT_HISTORY_MAX_AGE_NANOS, DEFAULT_HISTORY_MAX_ENTRIES_PER_MEMORY,
};
use redb::{
    ReadOnlyTable, ReadTransaction, ReadableTable, Table, TableDefinition, TableHandle, Value,
    WriteTransaction,
};
use serde::{Deserialize, Serialize};

use crate::snapshot::RecordStamp;
use crate::space_settlement::{append_history_notices, SettlementError, WriteEvent, WriteKey};
use crate::statement::{evidence::read_evidence_entries_w, StatementOpError};
use crate::tables::scope::RowScope;
use crate::tables::statement::{EvidenceEntryRow, StatementMetadata};

type Stamp = (u64, u64, u16, u16);
type HistoryKey = (u128, Stamp);
type AgeKey = (Stamp, u128);
type SectionKey = (u128, u8, Stamp);
type RetentionState = ((u64, u16), u32, Option<Stamp>, u64);
type StoredState = ((u64, u16), u32, (u8, Stamp), u64);

const FIRST: Stamp = (0, 0, 0, 0);
const LAST: Stamp = (u64::MAX, u64::MAX, u16::MAX, u16::MAX);

fn entry_key((id, (at, lsn, step, event)): HistoryKey) -> [u8; 36] {
    let mut key = [0; 36];
    key[..16].copy_from_slice(&id.to_be_bytes());
    key[16..24].copy_from_slice(&at.to_be_bytes());
    key[24..32].copy_from_slice(&lsn.to_be_bytes());
    key[32..34].copy_from_slice(&step.to_be_bytes());
    key[34..].copy_from_slice(&event.to_be_bytes());
    key
}

fn decode_entry_key(bytes: &[u8]) -> Result<HistoryKey, redb::StorageError> {
    fn fields(bytes: &[u8]) -> Option<HistoryKey> {
        let (id, rest) = bytes.split_first_chunk()?;
        let (at, rest) = rest.split_first_chunk()?;
        let (lsn, rest) = rest.split_first_chunk()?;
        let (step, rest) = rest.split_first_chunk()?;
        let [event_hi, event_lo] = rest else {
            return None;
        };
        Some((
            u128::from_be_bytes(*id),
            (
                u64::from_be_bytes(*at),
                u64::from_be_bytes(*lsn),
                u16::from_be_bytes(*step),
                u16::from_be_bytes([*event_hi, *event_lo]),
            ),
        ))
    }
    fields(bytes).ok_or_else(|| malformed(ENTRIES.name()))
}

fn malformed(table: &str) -> redb::StorageError {
    redb::StorageError::Corrupted(format!("malformed row in {table}"))
}

fn decode_state(bytes: &[u8]) -> Result<RetentionState, redb::StorageError> {
    if Some(bytes.len()) != StoredState::fixed_width() {
        return Err(malformed(STATE.name()));
    }
    let (position, count, (tag, stamp), at) = StoredState::from_bytes(bytes);
    let floor = match tag {
        0 => None,
        1 => Some(stamp),
        _ => return Err(malformed(STATE.name())),
    };
    Ok((position, count, floor, at))
}

fn encode_state((position, count, floor, at): RetentionState) -> Vec<u8> {
    StoredState::as_bytes(&(
        position,
        count,
        (u8::from(floor.is_some()), floor.unwrap_or(FIRST)),
        at,
    ))
}

const ENTRIES: TableDefinition<&[u8], &[u8]> = TableDefinition::new("__memory_history");
const AGE: TableDefinition<AgeKey, ()> = TableDefinition::new("__memory_history_by_age");
const SECTIONS: TableDefinition<SectionKey, ()> =
    TableDefinition::new("__memory_history_by_section");
const TIMELINE: TableDefinition<&[u8], ()> = TableDefinition::new("__memory_history_timeline");
const STATE: TableDefinition<u128, &[u8]> = TableDefinition::new("__memory_history_retention");

macro_rules! history_tables {
    ($visit:ident) => {
        $visit!(ENTRIES, |key: &[u8]| decode_entry_key(key)
            .map(|(id, _)| id));
        $visit!(AGE, |key: AgeKey| Ok(key.1));
        $visit!(SECTIONS, |key: SectionKey| Ok(key.0));
        $visit!(TIMELINE, |key: &[u8]| decode_entry_key(key)
            .map(|(id, _)| id));
        $visit!(STATE, |key: u128| Ok(key));
    };
}

pub fn initialize_history(txn: &WriteTransaction) -> Result<(), redb::TableError> {
    macro_rules! initialize {
        ($table:expr, $memory:expr) => {
            txn.open_table($table)?;
        };
    }
    history_tables!(initialize);
    Ok(())
}

/// Erase history in a records transaction whose space owner the caller has checked.
/// Shared metadata stores have no history tables.
pub fn purge_history(txn: &WriteTransaction, scope: RowScope) -> Result<(), redb::TableError> {
    let mut has_history = txn.list_tables()?;
    if !has_history.any(|table| table.name() == ENTRIES.name()) {
        return Ok(());
    }
    macro_rules! purge {
        ($table:expr, $memory:expr) => {
            let mut result: Result<(), redb::StorageError> = Ok(());
            txn.open_table($table)?
                .retain(|key, _| match $memory(key) {
                    Ok(id) => MemoryId::from_raw(id).namespace().raw() != scope.namespace_id,
                    Err(error) => {
                        result = Err(error);
                        true
                    }
                })?;
            result?;
        };
    }
    history_tables!(purge);
    Ok(())
}

#[cfg(all(test, not(miri)))]
pub mod purge_fixture {
    use super::*;
    use redb::ReadableTableMetadata;

    pub fn row_counts(txn: &ReadTransaction) -> Vec<(&'static str, u64)> {
        let mut counts = Vec::new();
        macro_rules! count {
            ($table:expr, $memory:expr) => {
                match txn.open_table($table) {
                    Ok(table) => counts.push(($table.name(), table.len().unwrap())),
                    Err(redb::TableError::TableDoesNotExist(_)) => {}
                    Err(error) => panic!("open {}: {error}", $table.name()),
                }
            };
        }
        history_tables!(count);
        counts
    }
}

/// Retention resolved at boot. Both limits are positive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistoryRetention {
    max_entries: NonZeroU32,
    max_age_nanos: NonZeroU64,
}

impl HistoryRetention {
    /// Retain up to 5,000 entries per memory for up to 30 days.
    pub const DEFAULT: Self = Self::new(
        DEFAULT_HISTORY_MAX_ENTRIES_PER_MEMORY,
        DEFAULT_HISTORY_MAX_AGE_NANOS,
    );

    pub const fn new(max_entries: NonZeroU32, max_age_nanos: NonZeroU64) -> Self {
        Self {
            max_entries,
            max_age_nanos,
        }
    }

    #[must_use]
    pub const fn max_entries_per_memory(self) -> NonZeroU32 {
        self.max_entries
    }

    #[must_use]
    pub const fn max_age_nanos(self) -> NonZeroU64 {
        self.max_age_nanos
    }

    fn cutoff(self, now: u64) -> u64 {
        now.saturating_sub(self.max_age_nanos.get())
    }

    /// Whether an entry stamped `stamp` is past its age limit at `now`, the
    /// rule [`prune_history`] removes by.
    #[must_use]
    pub fn has_expired(self, stamp: u64, now: u64) -> bool {
        stamp < self.cutoff(now)
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct HistoryPosition(Stamp);

impl HistoryPosition {
    /// The cursor ordinal carries the WAL step followed by the event index.
    pub const fn new(record_time: u64, wal_position: u64, ordinal: u32) -> Self {
        Self((
            record_time,
            wal_position,
            (ordinal >> 16) as u16,
            ordinal as u16,
        ))
    }

    pub const fn record_time(self) -> u64 {
        self.0 .0
    }

    pub const fn parts(self) -> (u64, u64, u32) {
        let (at, lsn, step, event) = self.0;
        (at, lsn, ((step as u32) << 16) | event as u32)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistoryRelation {
    pub id: [u8; 16],
    pub source: NodeRef,
    pub target: NodeRef,
    pub relation_type_id: u32,
    /// Whether the source affirms the relation or denies it.
    pub polarity: brain_core::nodes::assertion::Polarity,
    pub valid_from: Option<u64>,
    pub valid_to: Option<u64>,
    pub superseded_by: Option<[u8; 16]>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistoryStatement {
    pub id: [u8; 16],
    pub confidence: f32,
    pub valid_from: Option<u64>,
    pub valid_to: Option<u64>,
    pub superseded_by: Option<[u8; 16]>,
    pub tombstoned_at: Option<u64>,
    pub evidence: Vec<EvidenceEntry>,
}

impl HistoryStatement {
    pub fn from_row(row: &StatementMetadata, evidence: &[EvidenceEntryRow]) -> Self {
        Self {
            id: row.statement_id_bytes,
            confidence: row.confidence,
            valid_from: row.valid_from_unix_nanos,
            valid_to: row.valid_to_unix_nanos,
            superseded_by: row.superseded_by_bytes,
            tombstoned_at: row.tombstoned_at_unix_nanos,
            evidence: evidence.iter().map(EvidenceEntryRow::to_entry).collect(),
        }
    }

    pub fn capture(
        txn: &WriteTransaction,
        scope: RowScope,
        statement: &Statement,
    ) -> Result<Self, StatementOpError> {
        let evidence = read_evidence_entries_w(txn, scope, &statement.evidence)?;
        Ok(Self {
            id: statement.id.to_bytes(),
            confidence: statement.confidence,
            valid_from: statement.valid_from_unix_nanos,
            valid_to: statement.valid_to_unix_nanos,
            superseded_by: statement.superseded_by.map(|id| id.to_bytes()),
            tombstoned_at: statement.tombstoned_at_unix_nanos,
            evidence,
        })
    }
}

mod shared_statement {
    use super::*;

    pub fn serialize<S: serde::Serializer>(
        image: &HistoryStatement,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        image.serialize(serializer)
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Arc<HistoryStatement>, D::Error> {
        HistoryStatement::deserialize(deserializer).map(Arc::new)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HistoryEvidence {
    Statement {
        before: HistoryStatement,
        evidence: EvidenceEntry,
    },
    Relation {
        before: HistoryRelation,
        evidence: MemoryId,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistoryLinkKey {
    pub source: MemoryId,
    pub target: MemoryId,
    pub kind: EdgeKindRef,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistoryLinkState {
    pub weight: f32,
    pub origin: EdgeOrigin,
    pub created_at: u64,
    pub valid_from: Option<u64>,
    pub valid_to: Option<u64>,
}

/// How a memory was forgotten: a soft forget is restorable, a hard forget is not.
#[derive(
    Clone,
    Copy,
    Debug,
    Eq,
    PartialEq,
    Serialize,
    Deserialize,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
pub enum HistoryForgetMode {
    Soft,
    Hard,
}

impl From<brain_storage::wal::payload::ForgetMode> for HistoryForgetMode {
    fn from(mode: brain_storage::wal::payload::ForgetMode) -> Self {
        match mode {
            brain_storage::wal::payload::ForgetMode::Soft => Self::Soft,
            brain_storage::wal::payload::ForgetMode::Hard => Self::Hard,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HistoryChange {
    Stored,
    FactAdded([u8; 16]),
    FactSuperseded([u8; 16]),
    FactRetracted(#[serde(with = "shared_statement")] Arc<HistoryStatement>),
    EvidenceDropped(HistoryEvidence),
    EvidenceReadded(HistoryEvidence),
    RelationAdded([u8; 16]),
    RelationSuperseded(HistoryRelation),
    RelationTombstoned(HistoryRelation),
    RelationUntombstoned(HistoryRelation),
    RelationArchived(HistoryRelation),
    RelationRestored(HistoryRelation),
    Linked {
        link: HistoryLinkKey,
        before: Option<HistoryLinkState>,
    },
    Unlinked {
        link: HistoryLinkKey,
        before: HistoryLinkState,
    },
    Superseded,
    Forgotten(HistoryForgetMode),
    Restored,
    Reextracted,
    /// The visible link changed membership when an endpoint was forgotten or restored.
    LinkVisibility {
        link: HistoryLinkKey,
        before: Option<HistoryLinkState>,
    },
}

impl HistoryChange {
    /// Return the relation's membership and record before this change.
    pub fn relation_before(&self, memory: MemoryId) -> Option<([u8; 16], Option<HistoryRelation>)> {
        let active = |before: &HistoryRelation| {
            (
                before.id,
                (before.superseded_by.is_none()).then_some(*before),
            )
        };
        match self {
            Self::RelationAdded(id) => Some((*id, None)),
            Self::RelationSuperseded(before) | Self::RelationTombstoned(before) => {
                Some(active(before))
            }
            Self::RelationUntombstoned(before) => Some((before.id, None)),
            Self::EvidenceDropped(HistoryEvidence::Relation { before, evidence })
                if *evidence == memory =>
            {
                Some(active(before))
            }
            Self::EvidenceReadded(HistoryEvidence::Relation { before, evidence })
                if *evidence == memory =>
            {
                Some((before.id, None))
            }
            _ => None,
        }
    }

    pub fn link_before(&self) -> Option<(HistoryLinkKey, Option<HistoryLinkState>)> {
        match self {
            Self::Linked { link, before } | Self::LinkVisibility { link, before } => {
                Some((*link, *before))
            }
            Self::Unlinked { link, before } => Some((*link, Some(*before))),
            _ => None,
        }
    }

    /// The public timeline contains lifecycle events, without reconstruction deltas.
    fn is_timeline_event(&self) -> bool {
        matches!(
            self,
            Self::Stored
                | Self::FactAdded(_)
                | Self::FactSuperseded(_)
                | Self::FactRetracted(_)
                | Self::RelationAdded(_)
                | Self::RelationSuperseded(_)
                | Self::Linked { .. }
                | Self::Unlinked { .. }
                | Self::Superseded
                | Self::Forgotten(_)
                | Self::Restored
                | Self::Reextracted
        )
    }
}

/// History retains identifiers and before images for recorded changes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistoryEvent {
    pub change: HistoryChange,
    pub by_memory: Option<MemoryId>,
    pub actor: Option<HistoryActor>,
}

/// Who made a recorded change.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum HistoryActor {
    /// Extraction derived the change from the memory's text.
    Extraction,
    /// A caller's write, made as this subject.
    Subject([u8; 16]),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum HistorySection {
    Relations,
    IncomingLinks,
    OutgoingLinks,
    LinkEndpointLifecycle,
}

impl HistorySection {
    const ALL: [Self; 4] = [
        Self::Relations,
        Self::IncomingLinks,
        Self::OutgoingLinks,
        Self::LinkEndpointLifecycle,
    ];

    /// Returns the peer when this link belongs to the section at this endpoint.
    pub fn link_peer(self, memory: MemoryId, link: HistoryLinkKey) -> Option<MemoryId> {
        let (endpoint, peer) = match self {
            Self::IncomingLinks => (link.target, link.source),
            Self::OutgoingLinks => (link.source, link.target),
            Self::Relations | Self::LinkEndpointLifecycle => return None,
        };
        if endpoint == memory {
            Some(peer)
        } else if peer == memory
            && matches!(link.kind, EdgeKindRef::Builtin(kind) if kind.is_symmetric())
        {
            Some(endpoint)
        } else {
            None
        }
    }

    fn contains(self, memory: MemoryId, change: &HistoryChange) -> bool {
        match (self, change) {
            (
                Self::Relations,
                HistoryChange::RelationAdded(_)
                | HistoryChange::RelationSuperseded(_)
                | HistoryChange::RelationTombstoned(_)
                | HistoryChange::RelationUntombstoned(_)
                | HistoryChange::RelationArchived(_)
                | HistoryChange::RelationRestored(_)
                | HistoryChange::EvidenceDropped(HistoryEvidence::Relation { .. })
                | HistoryChange::EvidenceReadded(HistoryEvidence::Relation { .. }),
            ) => true,
            (
                Self::LinkEndpointLifecycle,
                HistoryChange::Forgotten(_) | HistoryChange::Restored,
            ) => true,
            (
                section,
                HistoryChange::Linked { link, .. }
                | HistoryChange::Unlinked { link, .. }
                | HistoryChange::LinkVisibility { link, .. },
            ) => section.link_peer(memory, *link).is_some(),
            _ => false,
        }
    }
}

#[derive(Debug, PartialEq)]
pub struct HistoryEntry {
    pub position: HistoryPosition,
    pub event: HistoryEvent,
}

#[derive(Debug)]
pub struct HistoryPage {
    pub items: Vec<HistoryEntry>,
    pub next: Option<HistoryPosition>,
    /// Greatest discarded position, inclusive. Resume strictly after it.
    pub truncated_before: Option<HistoryPosition>,
}

#[derive(Debug, thiserror::Error)]
pub enum HistoryStoreError {
    #[error("history table: {0}")]
    Table(#[from] redb::TableError),
    #[error("history storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("history event encoding: {0}")]
    Encode(#[from] ciborium::ser::Error<std::io::Error>),
    #[error("history notice journal: {0}")]
    Journal(#[source] SettlementError),
    #[error("history event decoding: {0}")]
    Decode(#[from] ciborium::de::Error<std::io::Error>),
    #[error("history WAL batch has too many changes")]
    Ordinals,
    #[error("history WAL step exceeds the cursor ordinal limit")]
    StepOrdinal,
    #[error("history retention or posting index disagrees with its entries")]
    InconsistentIndex,
    #[error("as_of predates retained history")]
    Trimmed(HistoryPosition),
}

struct HistoryWriter<'txn> {
    entries: Table<'txn, &'static [u8], &'static [u8]>,
    timeline: Table<'txn, &'static [u8], ()>,
    age: Table<'txn, AgeKey, ()>,
    sections: Table<'txn, SectionKey, ()>,
    state: Table<'txn, u128, &'static [u8]>,
}

impl<'txn> HistoryWriter<'txn> {
    fn open(txn: &'txn WriteTransaction) -> Result<Self, HistoryStoreError> {
        Ok(Self {
            entries: txn.open_table(ENTRIES)?,
            timeline: txn.open_table(TIMELINE)?,
            age: txn.open_table(AGE)?,
            sections: txn.open_table(SECTIONS)?,
            state: txn.open_table(STATE)?,
        })
    }

    fn trim(
        &mut self,
        key: HistoryKey,
        state: &mut RetentionState,
    ) -> Result<(), HistoryStoreError> {
        let (memory, stamp) = key;
        let remaining = state
            .1
            .checked_sub(1)
            .ok_or(HistoryStoreError::InconsistentIndex)?;
        let entry = entry_key(key);
        if self.entries.remove(entry.as_slice())?.is_none()
            || self.age.remove((stamp, memory))?.is_none()
        {
            return Err(HistoryStoreError::InconsistentIndex);
        }
        drop(self.timeline.remove(entry.as_slice())?);
        for section in HistorySection::ALL {
            drop(self.sections.remove((memory, section as u8, stamp))?);
        }
        state.1 = remaining;
        state.2 = state.2.max(Some(stamp));
        Ok(())
    }
}

/// Append the changes at step zero of a WAL record.
pub fn append_history(
    txn: &WriteTransaction,
    memory: MemoryId,
    record_time: u64,
    lsn: u64,
    events: &[HistoryEvent],
    retention: HistoryRetention,
) -> Result<(), HistoryStoreError> {
    append_history_at(txn, memory, record_time, (lsn, 0), events, retention)
}

/// Append the complete set of changes for one memory at one WAL position.
/// The caller commits the exact-space transaction with the authoritative mutation
/// and aborts it on error. WAL positions advance monotonically per memory.
pub fn append_history_at(
    txn: &WriteTransaction,
    memory: MemoryId,
    record_time: u64,
    (lsn, step): (u64, u32),
    events: &[HistoryEvent],
    retention: HistoryRetention,
) -> Result<(), HistoryStoreError> {
    if events.is_empty() {
        return Ok(());
    }
    let last_event = u16::try_from(events.len() - 1).map_err(|_| HistoryStoreError::Ordinals)?;
    let step = u16::try_from(step).map_err(|_| HistoryStoreError::StepOrdinal)?;
    let wal_position = (lsn, step);
    let mut writer = HistoryWriter::open(txn)?;
    let id = memory.raw();
    let previous = writer
        .state
        .get(id)?
        .map(|value| decode_state(value.value()))
        .transpose()?;
    let incoming = RecordStamp::new(record_time, lsn, u32::from(step));
    let position = match previous {
        Some(((previous_lsn, previous_step), _, _, previous_time)) => {
            let previous = RecordStamp::new(previous_time, previous_lsn, u32::from(previous_step));
            let Some(advanced) = previous.followed_by(incoming) else {
                return Ok(());
            };
            advanced
        }
        None => incoming,
    };
    let record_time = position.recorded_at();
    let mut state = previous.unwrap_or(((0, 0), 0, None, 0));
    let mut encoded = Vec::new();
    for ordinal in 0..=last_event {
        let stamp = (record_time, lsn, step, ordinal);
        while state.1 >= retention.max_entries.get() {
            let first = entry_key((id, FIRST));
            let last = entry_key((id, LAST));
            let oldest = writer
                .entries
                .range(first.as_slice()..=last.as_slice())?
                .next()
                .transpose()?
                .map(|(key, _)| decode_entry_key(key.value()))
                .ok_or(HistoryStoreError::InconsistentIndex)??;
            writer.trim(oldest, &mut state)?;
        }
        let event = &events[ordinal as usize];
        encoded.clear();
        ciborium::into_writer(event, &mut encoded)?;
        let key = entry_key((id, stamp));
        writer.entries.insert(key.as_slice(), encoded.as_slice())?;
        if event.change.is_timeline_event() {
            writer.timeline.insert(key.as_slice(), ())?;
        }
        writer.age.insert((stamp, id), ())?;
        for section in HistorySection::ALL {
            if section.contains(memory, &event.change) {
                writer.sections.insert((id, section as u8, stamp), ())?;
            }
        }
        state.1 += 1;
    }
    state.0 = wal_position;
    state.3 = record_time;
    writer.state.insert(id, encode_state(state).as_slice())?;
    let memory_id = memory.to_be_bytes();
    let notices = events.iter().enumerate().map(|(ordinal, event)| {
        let ordinal = ordinal as u16;
        match event.change {
            HistoryChange::Superseded => WriteEvent::Superseded {
                memory_id,
                by_memory: event.by_memory.map(MemoryId::to_be_bytes),
                ordinal,
            },
            HistoryChange::Forgotten(mode) => WriteEvent::Forgotten {
                memory_id,
                mode,
                ordinal,
            },
            HistoryChange::Restored => WriteEvent::Restored { memory_id, ordinal },
            _ => WriteEvent::HistoryChanged { memory_id, ordinal },
        }
    });
    append_history_notices(
        txn,
        WriteKey::new(lsn, u32::from(step)),
        record_time,
        notices,
    )
    .map_err(|error| match error {
        SettlementError::Table(error) => HistoryStoreError::Table(error),
        SettlementError::Storage(error) => HistoryStoreError::Storage(error),
        error => HistoryStoreError::Journal(error),
    })
}

/// Remove up to `budget` expired entries in the caller's exact-space transaction.
pub fn prune_history(
    txn: &WriteTransaction,
    retention: HistoryRetention,
    now: u64,
    budget: NonZeroUsize,
) -> Result<usize, HistoryStoreError> {
    let mut writer = HistoryWriter::open(txn)?;
    let before = ((retention.cutoff(now), 0, 0, 0), 0);
    let mut removed = 0;
    for _ in 0..budget.get() {
        let expired = writer
            .age
            .range(..before)?
            .next()
            .transpose()?
            .map(|(key, _)| key.value());
        let Some((stamp, memory)) = expired else {
            break;
        };
        let mut state = writer
            .state
            .get(memory)?
            .map(|state| decode_state(state.value()))
            .ok_or(HistoryStoreError::InconsistentIndex)??;
        writer.trim((memory, stamp), &mut state)?;
        writer
            .state
            .insert(memory, encode_state(state).as_slice())?;
        removed += 1;
    }
    Ok(removed)
}

/// The stamp of the generation's oldest retained history entry, from its
/// age index; `None` when it retains none.
pub fn oldest_history_stamp(txn: &ReadTransaction) -> Result<Option<u64>, HistoryStoreError> {
    let age = match txn.open_table(AGE) {
        Ok(age) => age,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let oldest = age.first()?.map(|(key, _)| key.value().0 .0);
    Ok(oldest)
}

/// Reads share the exact-space transaction used to inspect authoritative rows.
pub struct HistorySnapshot {
    entries: ReadOnlyTable<&'static [u8], &'static [u8]>,
    timeline: ReadOnlyTable<&'static [u8], ()>,
    sections: ReadOnlyTable<SectionKey, ()>,
    state: ReadOnlyTable<u128, &'static [u8]>,
    cutoff: u64,
    max_entries: NonZeroU32,
}

impl HistorySnapshot {
    pub fn open(
        txn: &ReadTransaction,
        retention: HistoryRetention,
        now: u64,
    ) -> Result<Self, HistoryStoreError> {
        Ok(Self {
            entries: txn.open_table(ENTRIES)?,
            timeline: txn.open_table(TIMELINE)?,
            sections: txn.open_table(SECTIONS)?,
            state: txn.open_table(STATE)?,
            cutoff: retention.cutoff(now),
            max_entries: retention.max_entries_per_memory(),
        })
    }

    fn trim_position(&self, id: u128) -> Result<(Option<Stamp>, usize), HistoryStoreError> {
        let state = self
            .state
            .get(id)?
            .map(|state| decode_state(state.value()))
            .transpose()?;
        let first = id.to_be_bytes();
        let cutoff = entry_key((id, (self.cutoff, 0, 0, 0)));
        let expired = self
            .entries
            .range(first.as_slice()..cutoff.as_slice())?
            .next_back()
            .transpose()?
            .map(|(key, _)| decode_entry_key(key.value()).map(|(_, stamp)| stamp))
            .transpose()?;
        let floor = state.and_then(|state| state.2).max(expired);
        let cap = self.max_entries.get() as usize;
        if !state.is_some_and(|state| state.1 > self.max_entries.get()) {
            return Ok((floor, 0));
        }

        // Keep the newest entries across all event kinds and use the first
        // excluded position as the shared floor for reads.
        let last = entry_key((id, LAST));
        let mut newest = self
            .entries
            .range(first.as_slice()..=last.as_slice())?
            .rev();
        let mut visited = 0;
        for row in newest.by_ref().take(cap) {
            row?;
            visited += 1;
        }
        let (key, _) = newest
            .next()
            .transpose()?
            .ok_or(HistoryStoreError::InconsistentIndex)?;
        let (_, count_floor) = decode_entry_key(key.value())?;
        Ok((floor.max(Some(count_floor)), visited + 1))
    }

    pub fn page(
        &self,
        memory: MemoryId,
        after: Option<HistoryPosition>,
        limit: NonZeroUsize,
    ) -> Result<HistoryPage, HistoryStoreError> {
        self.page_with_work(memory, after, limit)
            .map(|(page, _)| page)
    }

    /// Page public lifecycle events in record order with the same retention floor
    /// as the reconstruction log.
    pub fn timeline_page(
        &self,
        memory: MemoryId,
        after: Option<HistoryPosition>,
        limit: NonZeroUsize,
    ) -> Result<HistoryPage, HistoryStoreError> {
        self.timeline_page_with_work(memory, after, limit)
            .map(|(page, _)| page)
    }

    fn page_with_work(
        &self,
        memory: MemoryId,
        after: Option<HistoryPosition>,
        limit: NonZeroUsize,
    ) -> Result<(HistoryPage, usize), HistoryStoreError> {
        self.read_page(&self.entries, memory, after, limit, |_, payload| {
            Ok(ciborium::from_reader(payload)?)
        })
    }

    fn timeline_page_with_work(
        &self,
        memory: MemoryId,
        after: Option<HistoryPosition>,
        limit: NonZeroUsize,
    ) -> Result<(HistoryPage, usize), HistoryStoreError> {
        self.read_page(&self.timeline, memory, after, limit, |key, ()| {
            let payload = self
                .entries
                .get(key)?
                .ok_or(HistoryStoreError::InconsistentIndex)?;
            Ok(ciborium::from_reader(payload.value())?)
        })
    }

    fn read_page<V: Value + 'static>(
        &self,
        table: &ReadOnlyTable<&'static [u8], V>,
        memory: MemoryId,
        after: Option<HistoryPosition>,
        limit: NonZeroUsize,
        decode: impl Fn(&[u8], V::SelfType<'_>) -> Result<HistoryEvent, HistoryStoreError>,
    ) -> Result<(HistoryPage, usize), HistoryStoreError> {
        let id = memory.raw();
        let (trimmed, mut visited) = self.trim_position(id)?;
        let first = id.to_be_bytes();
        let resume = trimmed
            .max(after.map(|position| position.0))
            .map(|stamp| entry_key((id, stamp)));
        let lower = match &resume {
            Some(key) => Excluded(key.as_slice()),
            None => Included(first.as_slice()),
        };
        let last = entry_key((id, LAST));
        let mut page = HistoryPage {
            items: Vec::new(),
            next: None,
            truncated_before: trimmed.map(HistoryPosition),
        };
        for row in table.range((lower, Included(last.as_slice())))? {
            let (key, value) = row?;
            let (_, stamp) = decode_entry_key(key.value())?;
            visited += 1;
            let event = decode(key.value(), value.value())?;
            if page.items.len() == limit.get() {
                page.next = page.items.last().map(|entry| entry.position);
                break;
            }
            page.items.push(HistoryEntry {
                position: HistoryPosition(stamp),
                event,
            });
        }
        Ok((page, visited))
    }

    pub fn require_as_of(&self, memory: MemoryId, as_of: u64) -> Result<(), HistoryStoreError> {
        if let Some(floor) = self
            .trim_position(memory.raw())?
            .0
            .filter(|floor| as_of < floor.0)
        {
            return Err(HistoryStoreError::Trimmed(HistoryPosition(floor)));
        }
        Ok(())
    }

    /// Resolve a link endpoint's activity from its first lifecycle transition after as_of.
    pub fn link_endpoint_active_as_of(
        &self,
        memory: MemoryId,
        as_of: u64,
        currently_active: bool,
    ) -> Result<bool, HistoryStoreError> {
        self.require_as_of(memory, as_of)?;
        let mut changes =
            self.section_changes(memory, HistorySection::LinkEndpointLifecycle, as_of)?;
        match changes.next().transpose()?.map(|entry| entry.event.change) {
            Some(HistoryChange::Forgotten(_)) => Ok(true),
            Some(HistoryChange::Restored) => Ok(false),
            None => Ok(currently_active),
            Some(_) => Err(HistoryStoreError::InconsistentIndex),
        }
    }

    /// Visit section changes after as_of, newest first, to undo them against the
    /// current section from the same snapshot. At most the retained history is visited.
    pub fn section_changes_since(
        &self,
        memory: MemoryId,
        section: HistorySection,
        as_of: u64,
    ) -> Result<impl Iterator<Item = Result<HistoryEntry, HistoryStoreError>> + '_, HistoryStoreError>
    {
        self.require_as_of(memory, as_of)?;
        Ok(self.section_changes(memory, section, as_of)?.rev())
    }

    fn section_changes(
        &self,
        memory: MemoryId,
        section: HistorySection,
        as_of: u64,
    ) -> Result<
        impl DoubleEndedIterator<Item = Result<HistoryEntry, HistoryStoreError>> + '_,
        HistoryStoreError,
    > {
        let id = memory.raw();
        let prefix = section as u8;
        let bound = Excluded((id, prefix, (as_of, u64::MAX, u16::MAX, u16::MAX)));
        let range = self.sections.range((bound, Included((id, prefix, LAST))))?;
        Ok(range.map(move |row| {
            let (_, _, stamp) = row?.0.value();
            let value = self
                .entries
                .get(entry_key((id, stamp)).as_slice())?
                .ok_or(HistoryStoreError::InconsistentIndex)?;
            Ok(HistoryEntry {
                position: HistoryPosition(stamp),
                event: ciborium::from_reader(value.value())?,
            })
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::EdgeKind;
    use redb::{Database, ReadableDatabase};

    #[test]
    fn the_oldest_retained_stamp_is_due_exactly_when_prune_would_remove_it() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::create(dir.path().join("history.redb")).unwrap();
        let retention =
            HistoryRetention::new(NonZeroU32::new(24).unwrap(), NonZeroU64::new(10).unwrap());
        let oldest = |db: &Database| oldest_history_stamp(&db.begin_read().unwrap()).unwrap();
        assert_eq!(oldest(&db), None, "a store that never held history");

        let txn = db.begin_write().unwrap();
        initialize_history(&txn).unwrap();
        txn.commit().unwrap();
        assert_eq!(oldest(&db), None, "an empty age index");

        let txn = db.begin_write().unwrap();
        for (slot, stamp) in [(1, 7), (2, 3), (3, 12)] {
            let stored = HistoryEvent {
                change: HistoryChange::Stored,
                by_memory: None,
                actor: None,
            };
            append_history(
                &txn,
                MemoryId::pack(7, slot, 1),
                stamp,
                slot,
                &[stored],
                retention,
            )
            .unwrap();
        }
        txn.commit().unwrap();
        assert_eq!(oldest(&db), Some(3));

        for now in [3, 13, 14, 17, 18, 22, 23] {
            let txn = db.begin_write().unwrap();
            let before = oldest_history_stamp_in(&txn);
            let removed = prune_history(&txn, retention, now, NonZeroUsize::MIN).unwrap();
            txn.abort().unwrap();
            let due = before.is_some_and(|stamp| retention.has_expired(stamp, now));
            assert_eq!(removed == 1, due, "now {now}, oldest {before:?}");
        }

        let txn = db.begin_write().unwrap();
        assert_eq!(
            prune_history(&txn, retention, 17, NonZeroUsize::new(8).unwrap()).unwrap(),
            1
        );
        txn.commit().unwrap();
        assert_eq!(oldest(&db), Some(7), "a prune advances the oldest stamp");
    }

    fn oldest_history_stamp_in(txn: &WriteTransaction) -> Option<u64> {
        txn.open_table(AGE)
            .unwrap()
            .first()
            .unwrap()
            .map(|(key, _)| key.value().0 .0)
    }

    #[test]
    fn as_of_respects_a_lowered_retention_cap_before_pruning() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::create(dir.path().join("history.redb")).unwrap();
        let memory = MemoryId::pack(7, 1, 1);
        let age = NonZeroU64::new(100).unwrap();
        let original = HistoryRetention::new(NonZeroU32::new(4).unwrap(), age);
        let lowered = HistoryRetention::new(NonZeroU32::new(2).unwrap(), age);
        let txn = db.begin_write().unwrap();
        initialize_history(&txn).unwrap();
        for stamp in 1..=5 {
            let change = if stamp % 2 == 0 {
                HistoryChange::Forgotten(HistoryForgetMode::Soft)
            } else {
                HistoryChange::Restored
            };
            let event = HistoryEvent {
                change,
                by_memory: None,
                actor: None,
            };
            append_history(&txn, memory, stamp, stamp, &[event], original).unwrap();
        }
        txn.commit().unwrap();

        let read = db.begin_read().unwrap();
        let before = HistorySnapshot::open(&read, original, 6).unwrap();
        before.require_as_of(memory, 2).unwrap();
        let after = HistorySnapshot::open(&read, lowered, 6).unwrap();
        let floor = HistoryPosition::new(3, 3, 0);
        assert!(matches!(
            after.require_as_of(memory, 2),
            Err(HistoryStoreError::Trimmed(position)) if position == floor
        ));
        let section = HistorySection::LinkEndpointLifecycle;
        assert!(matches!(
            after.section_changes_since(memory, section, 2),
            Err(HistoryStoreError::Trimmed(position)) if position == floor
        ));
        after.require_as_of(memory, 3).unwrap();
        let positions = after
            .section_changes_since(memory, section, 3)
            .unwrap()
            .map(|entry| entry.unwrap().position)
            .collect::<Vec<_>>();
        assert_eq!(
            positions,
            [HistoryPosition::new(5, 5, 0), HistoryPosition::new(4, 4, 0)]
        );
    }

    #[test]
    fn memories_history_timeline_visits() {
        use redb::ReadableTableMetadata;

        for hidden_count in [1, 18] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("history.redb");
            let db = Database::create(&path).unwrap();
            let memory = MemoryId::pack(7, 1, 1);
            let retention =
                HistoryRetention::new(NonZeroU32::new(24).unwrap(), NonZeroU64::new(10).unwrap());
            let event = |change| HistoryEvent {
                change,
                by_memory: None,
                actor: None,
            };
            let hidden = event(HistoryChange::RelationArchived(HistoryRelation {
                id: [3; 16],
                source: NodeRef::Memory(memory),
                target: NodeRef::Memory(memory),
                relation_type_id: 4,
                polarity: brain_core::nodes::assertion::Polarity::Affirmed,
                valid_from: None,
                valid_to: None,
                superseded_by: None,
            }));
            let txn = db.begin_write().unwrap();
            initialize_history(&txn).unwrap();
            append_history(
                &txn,
                memory,
                1,
                1,
                &[event(HistoryChange::Stored)],
                retention,
            )
            .unwrap();
            let mut events = vec![hidden; hidden_count];
            let forgotten = HistoryPosition::new(2, 2, (1 << 16) + hidden_count as u32);
            events.push(event(HistoryChange::Forgotten(HistoryForgetMode::Soft)));
            append_history_at(&txn, memory, 2, (2, 1), &events, retention).unwrap();
            let restored = HistoryPosition::new(10, 3, 0);
            append_history(
                &txn,
                memory,
                10,
                3,
                &[event(HistoryChange::Restored)],
                retention,
            )
            .unwrap();
            txn.commit().unwrap();

            let txn = db.begin_write().unwrap();
            // Count retention counts hidden deltas too: three entries keep only
            // Forgotten, Restored and Reextracted.
            let count_retention =
                HistoryRetention::new(NonZeroU32::new(3).unwrap(), retention.max_age_nanos());
            let reextracted = event(HistoryChange::Reextracted);
            append_history(
                &txn,
                memory,
                11,
                4,
                std::slice::from_ref(&reextracted),
                count_retention,
            )
            .unwrap();
            txn.abort().unwrap();
            drop(db);

            let db = Database::open(&path).unwrap();
            let one = NonZeroUsize::MIN;
            let stored = HistoryPosition::new(1, 1, 0);
            {
                let read = db.begin_read().unwrap();
                let snapshot = HistorySnapshot::open(&read, retention, 11).unwrap();
                assert_eq!(snapshot.timeline.len().unwrap(), 3);
                let mut cursor = None;
                for (position, change, visits, next) in [
                    (stored, HistoryChange::Stored, 2, Some(stored)),
                    (
                        forgotten,
                        HistoryChange::Forgotten(HistoryForgetMode::Soft),
                        2,
                        Some(forgotten),
                    ),
                    (restored, HistoryChange::Restored, 1, None),
                ] {
                    let (page, measured) = snapshot
                        .timeline_page_with_work(memory, cursor, one)
                        .unwrap();
                    assert_eq!(measured, visits);
                    assert_eq!(
                        page.items,
                        [HistoryEntry {
                            position,
                            event: event(change)
                        }]
                    );
                    assert_eq!(page.truncated_before, None);
                    assert_eq!(page.next, next);
                    cursor = next;
                }
                let lowered =
                    HistoryRetention::new(NonZeroU32::new(2).unwrap(), retention.max_age_nanos());
                let snapshot = HistorySnapshot::open(&read, lowered, 11).unwrap();
                let (page, visits) = snapshot
                    .timeline_page_with_work(memory, None, NonZeroUsize::new(2).unwrap())
                    .unwrap();
                assert_eq!(visits, 5);
                assert_eq!(
                    page.truncated_before,
                    Some(HistoryPosition::new(
                        2,
                        2,
                        (1 << 16) + hidden_count as u32 - 1
                    ))
                );
                assert_eq!(page.items[0].position, forgotten);
                assert_eq!(page.items[1].position, restored);
                assert_eq!(page.next, None);
            }

            let txn = db.begin_write().unwrap();
            append_history(&txn, memory, 11, 4, &[reextracted], count_retention).unwrap();
            txn.commit().unwrap();
            {
                let read = db.begin_read().unwrap();
                let snapshot = HistorySnapshot::open(&read, retention, 11).unwrap();
                assert!(snapshot
                    .timeline
                    .get(entry_key((memory.raw(), stored.0)).as_slice())
                    .unwrap()
                    .is_none());
                let page = snapshot.timeline_page(memory, None, one).unwrap();
                let last_hidden = HistoryPosition::new(2, 2, (1 << 16) + hidden_count as u32 - 1);
                assert_eq!(page.truncated_before, Some(last_hidden));
                assert_eq!(page.next, Some(forgotten));
            }

            let txn = db.begin_write().unwrap();
            assert_eq!(prune_history(&txn, retention, 13, one).unwrap(), 1);
            txn.commit().unwrap();
            let read = db.begin_read().unwrap();
            let snapshot = HistorySnapshot::open(&read, retention, 13).unwrap();
            assert_eq!(snapshot.timeline.len().unwrap(), 2);
            let (page, visits) = snapshot
                .timeline_page_with_work(memory, Some(stored), one)
                .unwrap();
            assert_eq!(visits, 2);
            assert_eq!(page.truncated_before, Some(forgotten));
            assert_eq!(page.items[0].position, restored);
            assert_eq!(page.next, Some(restored));
        }
    }

    #[test]
    fn memories_history_schema_cascade_round_trip() {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let retention =
            HistoryRetention::new(NonZeroU32::new(16).unwrap(), NonZeroU64::new(100).unwrap());
        let memory = MemoryId::pack(7, 1, 1);
        let source = MemoryId::pack(7, 2, 1);
        let relation = HistoryRelation {
            id: [3; 16],
            source: NodeRef::Memory(source),
            target: NodeRef::Memory(memory),
            relation_type_id: 4,
            polarity: brain_core::nodes::assertion::Polarity::Affirmed,
            valid_from: Some(5),
            valid_to: Some(6),
            superseded_by: Some([7; 16]),
        };
        let statement_evidence = HistoryEvidence::Statement {
            before: HistoryStatement {
                id: [8; 16],
                confidence: 0.75,
                valid_from: Some(9),
                valid_to: Some(10),
                superseded_by: Some([11; 16]),
                tombstoned_at: Some(12),
                evidence: Vec::new(),
            },
            evidence: EvidenceEntry::from_parts(
                source,
                brain_core::SourceGroup::from_group_id(13),
                0.5,
                14,
                brain_core::ExtractorId::from(15),
            ),
        };
        let relation_evidence = HistoryEvidence::Relation {
            before: relation,
            evidence: source,
        };
        let events = [
            HistoryChange::EvidenceDropped(statement_evidence.clone()),
            HistoryChange::EvidenceReadded(statement_evidence),
            HistoryChange::EvidenceDropped(relation_evidence.clone()),
            HistoryChange::EvidenceReadded(relation_evidence),
            HistoryChange::RelationTombstoned(relation),
            HistoryChange::RelationUntombstoned(relation),
            HistoryChange::RelationArchived(relation),
            HistoryChange::RelationRestored(relation),
        ]
        .map(|change| HistoryEvent {
            change,
            by_memory: Some(source),
            actor: Some(HistoryActor::Subject([16; 16])),
        });
        let limit = NonZeroUsize::new(16).unwrap();
        let txn = db.begin_write().unwrap();
        initialize_history(&txn).unwrap();
        append_history(&txn, memory, 20, 1, &events, retention).unwrap();
        txn.commit().unwrap();

        let read = db.begin_read().unwrap();
        let snapshot = HistorySnapshot::open(&read, retention, 20).unwrap();
        let page = snapshot.page(memory, None, limit).unwrap();
        assert!(page.items.iter().map(|entry| &entry.event).eq(&events));
        let relations = snapshot
            .section_changes_since(memory, HistorySection::Relations, 0)
            .unwrap()
            .map(|entry| entry.unwrap().event);
        assert!(relations.eq(events[2..].iter().rev().cloned()));

        // Replace an indexed row's event with a tag unknown to the reader.
        let stamp = (20, 1, 0, 7);
        let unknown = "UnknownCascadeKind";
        let mut encoded = Vec::new();
        #[derive(Serialize)]
        struct RawEvent {
            change: std::collections::BTreeMap<&'static str, HistoryRelation>,
            by_memory: Option<MemoryId>,
            actor: Option<HistoryActor>,
        }
        ciborium::into_writer(
            &RawEvent {
                change: [(unknown, relation)].into(),
                by_memory: Some(source),
                actor: Some(HistoryActor::Subject([16; 16])),
            },
            &mut encoded,
        )
        .unwrap();
        let txn = db.begin_write().unwrap();
        txn.open_table(ENTRIES)
            .unwrap()
            .insert(
                entry_key((memory.raw(), stamp)).as_slice(),
                encoded.as_slice(),
            )
            .unwrap();
        txn.commit().unwrap();

        let read = db.begin_read().unwrap();
        let snapshot = HistorySnapshot::open(&read, retention, 20).unwrap();
        let page_error = snapshot.page(memory, None, limit).unwrap_err();
        let section_error = snapshot
            .section_changes_since(memory, HistorySection::Relations, 0)
            .unwrap()
            .next()
            .unwrap()
            .unwrap_err();
        for error in [page_error, section_error] {
            assert!(matches!(error, HistoryStoreError::Decode(_)));
            assert!(error.to_string().contains(unknown), "{error}");
        }
    }

    #[test]
    fn memories_history_store_clock_regression() {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let retention = HistoryRetention::new(NonZeroU32::MIN, NonZeroU64::MIN);
        let memory = MemoryId::pack(7, 1, 1);
        let one = NonZeroUsize::MIN;
        let stored = HistoryEvent {
            change: HistoryChange::Stored,
            by_memory: None,
            actor: None,
        };
        let txn = db.begin_write().unwrap();
        initialize_history(&txn).unwrap();
        append_history(
            &txn,
            memory,
            100,
            1,
            std::slice::from_ref(&stored),
            retention,
        )
        .unwrap();
        txn.commit().unwrap();

        let read = db.begin_read().unwrap();
        let snapshot = HistorySnapshot::open(&read, retention, 100).unwrap();
        let cursor = snapshot.page(memory, None, one).unwrap().items[0].position;
        assert_eq!(cursor, HistoryPosition::new(100, 1, 0));

        let restored = HistoryEvent {
            change: HistoryChange::Restored,
            ..stored
        };
        let txn = db.begin_write().unwrap();
        append_history(
            &txn,
            memory,
            90,
            2,
            std::slice::from_ref(&restored),
            retention,
        )
        .unwrap();
        txn.commit().unwrap();
        let read = db.begin_read().unwrap();
        let snapshot = HistorySnapshot::open(&read, retention, 100).unwrap();
        let page = snapshot.page(memory, Some(cursor), one).unwrap();
        assert_eq!(
            page.items,
            [HistoryEntry {
                position: HistoryPosition::new(100, 2, 0),
                event: restored.clone(),
            }]
        );

        let txn = db.begin_write().unwrap();
        assert_eq!(prune_history(&txn, retention, 102, one).unwrap(), 1);
        txn.commit().unwrap();

        let txn = db.begin_write().unwrap();
        append_history(
            &txn,
            memory,
            90,
            3,
            std::slice::from_ref(&restored),
            retention,
        )
        .unwrap();
        txn.commit().unwrap();
        let read = db.begin_read().unwrap();
        let snapshot = HistorySnapshot::open(&read, retention, 101).unwrap();
        let page = snapshot
            .page(memory, Some(HistoryPosition::new(100, 2, 0)), one)
            .unwrap();
        assert_eq!(
            page.items,
            [HistoryEntry {
                position: HistoryPosition::new(100, 3, 0),
                event: restored,
            }]
        );
    }

    #[test]
    fn memories_history_position_ordinal() {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let retention =
            HistoryRetention::new(NonZeroU32::new(25).unwrap(), NonZeroU64::new(10).unwrap());
        let memory = MemoryId::pack(7, 1, 1);
        let event = |change| HistoryEvent {
            change,
            by_memory: None,
            actor: None,
        };

        let txn = db.begin_write().unwrap();
        initialize_history(&txn).unwrap();
        txn.commit().unwrap();

        for (lsn, step, change) in [
            (10, 0, HistoryChange::Stored),
            (10, 1, HistoryChange::Forgotten(HistoryForgetMode::Soft)),
            (10, 1, HistoryChange::Superseded),
            (11, 0, HistoryChange::Restored),
        ] {
            let txn = db.begin_write().unwrap();
            match step {
                0 => append_history(&txn, memory, 20, lsn, &[event(change)], retention),
                _ => append_history_at(&txn, memory, 20, (lsn, step), &[event(change)], retention),
            }
            .unwrap();
            txn.commit().unwrap();
        }

        let read = db.begin_read().unwrap();
        let snapshot = HistorySnapshot::open(&read, retention, 20).unwrap();
        let first = snapshot.page(memory, None, NonZeroUsize::MIN).unwrap();
        assert_eq!(
            first.items,
            [HistoryEntry {
                position: HistoryPosition::new(20, 10, 0),
                event: event(HistoryChange::Stored),
            }]
        );
        let second = snapshot
            .page(memory, first.next, NonZeroUsize::MIN)
            .unwrap();
        assert_eq!(
            second.items,
            [HistoryEntry {
                position: HistoryPosition::new(20, 10, 1 << 16),
                event: event(HistoryChange::Forgotten(HistoryForgetMode::Soft)),
            }]
        );
        let (at, lsn, ordinal) = second.next.unwrap().parts();
        let last = snapshot
            .page(
                memory,
                Some(HistoryPosition::new(at, lsn, ordinal)),
                NonZeroUsize::MIN,
            )
            .unwrap();
        assert_eq!(
            last.items,
            [HistoryEntry {
                position: HistoryPosition::new(20, 11, 0),
                event: event(HistoryChange::Restored),
            }]
        );
        assert_eq!(last.next, None);

        let assert_corrupt = |error: HistoryStoreError, table: &str| {
            assert!(matches!(
                error,
                HistoryStoreError::Storage(redb::StorageError::Corrupted(message))
                    if message.contains(table)
            ));
        };
        let limit = NonZeroUsize::new(25).unwrap();
        let key = entry_key((memory.raw(), (20, 10, 1, 0)));
        let txn = db.begin_write().unwrap();
        txn.open_table(ENTRIES)
            .unwrap()
            .insert(&key[..key.len() - 1], &[0_u8][..])
            .unwrap();
        txn.commit().unwrap();

        let read = db.begin_read().unwrap();
        let snapshot = HistorySnapshot::open(&read, retention, 20).unwrap();
        assert_corrupt(
            snapshot.page(memory, None, limit).unwrap_err(),
            ENTRIES.name(),
        );

        let txn = db.begin_write().unwrap();
        txn.open_table(STATE)
            .unwrap()
            .insert(memory.raw(), &[0_u8][..])
            .unwrap();
        txn.commit().unwrap();

        let read = db.begin_read().unwrap();
        let snapshot = HistorySnapshot::open(&read, retention, 20).unwrap();
        assert_corrupt(
            snapshot.page(memory, None, limit).unwrap_err(),
            STATE.name(),
        );
        let txn = db.begin_write().unwrap();
        assert_corrupt(
            append_history(
                &txn,
                memory,
                20,
                12,
                &[event(HistoryChange::Stored)],
                retention,
            )
            .unwrap_err(),
            STATE.name(),
        );
        txn.abort().unwrap();
    }

    #[test]
    fn memories_history_symmetric_link_reads_once() {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let source = MemoryId::pack(7, 1, 1);
        let target = MemoryId::pack(7, 2, 1);
        let retention =
            HistoryRetention::new(NonZeroU32::new(4).unwrap(), NonZeroU64::new(10).unwrap());
        let symmetric = HistoryLinkKey {
            source,
            target,
            kind: EdgeKindRef::Builtin(EdgeKind::Contradicts),
        };
        let directed = HistoryLinkKey {
            kind: EdgeKindRef::Builtin(EdgeKind::Supports),
            ..symmetric
        };
        let txn = db.begin_write().unwrap();
        initialize_history(&txn).unwrap();
        for (memory, peer) in [(source, target), (target, source)] {
            let event = |change| HistoryEvent {
                change,
                by_memory: Some(peer),
                actor: None,
            };
            let events = [
                event(HistoryChange::Linked {
                    link: symmetric,
                    before: None,
                }),
                event(HistoryChange::Linked {
                    link: directed,
                    before: None,
                }),
                event(HistoryChange::Unlinked {
                    link: symmetric,
                    before: HistoryLinkState {
                        weight: 0.5,
                        origin: EdgeOrigin::Explicit,
                        created_at: 2,
                        valid_from: None,
                        valid_to: None,
                    },
                }),
            ];
            append_history(&txn, memory, 2, 2, &events, retention).unwrap();
        }
        txn.commit().unwrap();

        let read = db.begin_read().unwrap();
        let snapshot = HistorySnapshot::open(&read, retention, 2).unwrap();
        for (memory, peer, directed_section) in [
            (source, target, HistorySection::OutgoingLinks),
            (target, source, HistorySection::IncomingLinks),
        ] {
            let page = snapshot
                .page(memory, None, NonZeroUsize::new(4).unwrap())
                .unwrap();
            assert_eq!(page.items.len(), 3);
            for section in [HistorySection::IncomingLinks, HistorySection::OutgoingLinks] {
                let changes = snapshot
                    .section_changes_since(memory, section, 1)
                    .unwrap()
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap();
                let mut expected = vec![&page.items[2]];
                if section == directed_section {
                    expected.push(&page.items[1]);
                }
                expected.push(&page.items[0]);
                assert!(changes.iter().eq(expected));
                for entry in changes {
                    let (link, _) = entry.event.change.link_before().unwrap();
                    assert_eq!(section.link_peer(memory, link), Some(peer));
                }
            }
        }
    }

    #[test]
    fn history_preserves_wal_order_when_the_clock_regresses() {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let memory = MemoryId::pack(7, 1, 1);
        let limit = NonZeroU32::new(4).unwrap();
        let retention = HistoryRetention::new(limit, NonZeroU64::new(10).unwrap());
        let changes = [
            HistoryChange::Stored,
            HistoryChange::FactAdded([2; 16]),
            HistoryChange::Reextracted,
        ];
        let write = db.begin_write().unwrap();
        initialize_history(&write).unwrap();
        for (time, wal, step, change) in [
            (20, 1, 0, changes[0].clone()),
            (19, 2, 0, changes[1].clone()),
            (18, 2, 1, changes[2].clone()),
            (21, 2, 0, HistoryChange::Restored),
        ] {
            let event = HistoryEvent {
                change,
                by_memory: None,
                actor: None,
            };
            append_history_at(&write, memory, time, (wal, step), &[event], retention).unwrap();
        }
        write.commit().unwrap();

        let read = db.begin_read().unwrap();
        let snapshot = HistorySnapshot::open(&read, retention, 21).unwrap();
        let page = snapshot
            .page(memory, None, NonZeroUsize::new(changes.len() + 1).unwrap())
            .unwrap();
        let expected = [(20, 1, 0), (20, 2, 0), (20, 2, 1 << 16)];
        assert_eq!(page.items.len(), changes.len());
        for ((entry, change), position) in page.items.iter().zip(changes).zip(expected) {
            assert_eq!(entry.event.change, change);
            assert_eq!(entry.position.parts(), position);
        }
    }

    #[test]
    fn memories_history_store() {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let txn = db.begin_write().unwrap();
        initialize_history(&txn).unwrap();
        txn.commit().unwrap();

        let retention =
            HistoryRetention::new(NonZeroU32::new(4).unwrap(), NonZeroU64::new(10).unwrap());
        let memory = MemoryId::pack(7, 1, 1);
        let target = MemoryId::pack(7, 2, 1);
        let event = |change| HistoryEvent {
            change,
            by_memory: Some(target),
            actor: Some(HistoryActor::Subject([7; 16])),
        };
        let one = NonZeroUsize::MIN;
        let four = NonZeroUsize::new(4).unwrap();

        let txn = db.begin_write().unwrap();
        append_history(
            &txn,
            memory,
            1,
            1,
            &[event(HistoryChange::Stored)],
            retention,
        )
        .unwrap();
        txn.commit().unwrap();
        let pinned = db.begin_read().unwrap();

        let link = event(HistoryChange::Linked {
            link: HistoryLinkKey {
                source: memory,
                target,
                kind: EdgeKindRef::Builtin(EdgeKind::Supports),
            },
            before: Some(HistoryLinkState {
                weight: 0.5,
                origin: EdgeOrigin::Explicit,
                created_at: 1,
                valid_from: Some(1),
                valid_to: None,
            }),
        });
        let timeline = [event(HistoryChange::FactAdded([2; 16])), link.clone()];
        let txn = db.begin_write().unwrap();
        append_history(&txn, memory, 2, 2, &timeline, retention).unwrap();
        txn.abort().unwrap();
        let read = db.begin_read().unwrap();
        let snapshot = HistorySnapshot::open(&read, retention, 2).unwrap();
        assert_eq!(snapshot.page(memory, None, four).unwrap().items.len(), 1);

        let txn = db.begin_write().unwrap();
        append_history(&txn, memory, 2, 2, &timeline, retention).unwrap();
        append_history(
            &txn,
            memory,
            3,
            2,
            &[event(HistoryChange::Reextracted)],
            retention,
        )
        .unwrap();
        txn.commit().unwrap();

        let snapshot = HistorySnapshot::open(&pinned, retention, 3).unwrap();
        assert_eq!(snapshot.page(memory, None, four).unwrap().items.len(), 1);
        let read = db.begin_read().unwrap();
        let snapshot = HistorySnapshot::open(&read, retention, 3).unwrap();
        let (page, small_work) = snapshot.page_with_work(memory, None, one).unwrap();
        let cursor = page.next.unwrap();
        assert_eq!(cursor, HistoryPosition::new(1, 1, 0));
        let second = snapshot.page(memory, Some(cursor), four).unwrap();
        assert_eq!(
            second
                .items
                .iter()
                .map(|entry| &entry.event)
                .collect::<Vec<_>>(),
            timeline.iter().collect::<Vec<_>>()
        );
        assert_eq!(second.items[1].position, HistoryPosition::new(2, 2, 1));
        assert!(second.next.is_none());

        let txn = db.begin_write().unwrap();
        // Add unrelated memories and enough changes to trim this memory.
        for slot in 2..=20 {
            let other = MemoryId::pack(7, slot, 1);
            append_history(
                &txn,
                other,
                3,
                3,
                &[event(HistoryChange::Stored)],
                retention,
            )
            .unwrap();
        }
        let late = [
            event(HistoryChange::Forgotten(HistoryForgetMode::Soft)),
            event(HistoryChange::Restored),
        ];
        append_history(&txn, memory, 4, 4, &late, retention).unwrap();
        txn.commit().unwrap();

        let read = db.begin_read().unwrap();
        let snapshot = HistorySnapshot::open(&read, retention, 4).unwrap();
        let (page, large_work) = snapshot.page_with_work(memory, Some(cursor), one).unwrap();
        assert_eq!((small_work, large_work), (2, 2));
        assert_eq!(page.truncated_before, Some(cursor));
        assert_eq!(page.items[0].position, HistoryPosition::new(2, 2, 0));
        assert_eq!(snapshot.page(memory, None, four).unwrap().items.len(), 4);
        assert!(snapshot
            .section_changes_since(memory, HistorySection::OutgoingLinks, 2)
            .unwrap()
            .next()
            .is_none());
        let changes = snapshot
            .section_changes_since(memory, HistorySection::OutgoingLinks, 1)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(changes.len(), 1);
        assert_eq!(changes[0].position, HistoryPosition::new(2, 2, 1));
        assert_eq!(changes[0].event, link);

        // Age retention applies before the physical sweep and exposes the exact
        // final expired ordinal, even with several changes at the same instant.
        let snapshot = HistorySnapshot::open(&read, retention, 13).unwrap();
        let age_floor = HistoryPosition::new(2, 2, 1);
        let page = snapshot.page(memory, Some(cursor), four).unwrap();
        assert_eq!(page.truncated_before, Some(age_floor));
        assert_eq!(
            page.items
                .iter()
                .map(|entry| &entry.event)
                .collect::<Vec<_>>(),
            late.iter().collect::<Vec<_>>()
        );
        assert!(matches!(
            snapshot.section_changes_since(memory, HistorySection::OutgoingLinks, 1),
            Err(HistoryStoreError::Trimmed(position)) if position == age_floor
        ));

        for expected in [1, 1, 0] {
            let txn = db.begin_write().unwrap();
            assert_eq!(prune_history(&txn, retention, 13, one).unwrap(), expected);
            txn.commit().unwrap();
        }
        let read = db.begin_read().unwrap();
        let snapshot = HistorySnapshot::open(&read, retention, 13).unwrap();
        assert_eq!(
            decode_state(snapshot.state.get(memory.raw()).unwrap().unwrap().value())
                .unwrap()
                .1,
            2
        );
        assert_eq!(
            snapshot.page(memory, None, four).unwrap().truncated_before,
            Some(age_floor)
        );
        // Only the retained Forgotten and Restored lifecycle postings remain.
        let lifecycle = HistorySection::LinkEndpointLifecycle as u8;
        assert_eq!(
            snapshot
                .sections
                .iter()
                .unwrap()
                .map(|row| row.unwrap().0.value())
                .collect::<Vec<_>>(),
            [
                (memory.raw(), lifecycle, (4, 4, 0, 0)),
                (memory.raw(), lifecycle, (4, 4, 0, 1)),
            ]
        );

        let txn = db.begin_write().unwrap();
        append_history(&txn, memory, 13, 2, &timeline, retention).unwrap();
        txn.commit().unwrap();
        let read = db.begin_read().unwrap();
        let snapshot = HistorySnapshot::open(&read, retention, 13).unwrap();
        assert_eq!(snapshot.page(memory, None, four).unwrap().items.len(), 2);
    }
}
