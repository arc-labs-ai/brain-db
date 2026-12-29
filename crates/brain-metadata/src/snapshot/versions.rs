//! Scoped retained versions and their publication and reclamation indexes.

use std::num::NonZeroUsize;
use std::ops::RangeInclusive;

use brain_core::nodes::relation::{ValidityFilter, ValidityInterval};
use brain_core::{EntityId, EntityTypeId, MemoryId, RelationId, StatementId};
use redb::{
    AccessGuard, ReadOnlyTable, ReadTransaction, ReadableTable, StorageError, Table,
    TableDefinition, TableError, WriteTransaction,
};

use super::{
    ReadCoordinates, RecordStamp, RecordedSelection, Snapshot, ValidSelection, VersionWindow,
};
use crate::claim_version_postings;
use crate::query_access::EntityBinding;
use crate::tables::entity_mention::{NameTag, NAME_TAG_LEN};
use crate::tables::{scope::RowScope, space::space_key};
use crate::HistoryRetention;

type ScopeKey = [u8; 20];
type StampKey = (u64, u64, u32);
type BindingKey = (NameTag, u32);
type RowKey = (u8, Option<BindingKey>, [u8; 16]);
type HeadKey = (ScopeKey, RowKey);
type VersionKey = (ScopeKey, RowKey, StampKey);
type PublicationKey = (ScopeKey, StampKey);
type ClosingKey = (ScopeKey, StampKey, RowKey, StampKey);
type Disposition = (Option<RowKey>, Option<u8>);
type Header = (Option<StampKey>, Option<u64>, Option<u64>, Disposition);

const HEADS: TableDefinition<HeadKey, StampKey> = TableDefinition::new("version_heads");
const HEADERS: TableDefinition<VersionKey, Header> = TableDefinition::new("version_headers");
const PAYLOADS: TableDefinition<VersionKey, &[u8]> = TableDefinition::new("version_payloads");
const PUBLICATIONS: TableDefinition<PublicationKey, ()> =
    TableDefinition::new("version_publications");
const CLOSINGS: TableDefinition<ClosingKey, ()> = TableDefinition::new("version_closings");
const FLOORS: TableDefinition<ScopeKey, u64> = TableDefinition::new("version_floors");

const MIN_STAMP: StampKey = (u64::MIN, u64::MIN, u32::MIN);
const MAX_STAMP: StampKey = (u64::MAX, u64::MAX, u32::MAX);
const MIN_ROW: RowKey = (u8::MIN, None, [u8::MIN; 16]);
const MAX_ROW: RowKey = (
    u8::MAX,
    Some(([u8::MAX; NAME_TAG_LEN], u32::MAX)),
    [u8::MAX; 16],
);

fn stamp_key(stamp: RecordStamp) -> StampKey {
    (stamp.recorded_at, stamp.wal_position, stamp.ordinal)
}

fn stamp((at, position, ordinal): StampKey) -> RecordStamp {
    RecordStamp::new(at, position, ordinal)
}

fn scope_key(scope: RowScope) -> ScopeKey {
    space_key(scope.namespace_id, scope.space_id_bytes)
}

/// Stable identity of a logical row inside a space.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VersionRow {
    Memory(MemoryId),
    Statement(StatementId),
    Relation(RelationId),
    Entity(EntityId),
    EntityRedirect(EntityId),
    EntityName {
        entity_type: EntityTypeId,
        name_tag: NameTag,
        entity: EntityId,
    },
    SubjectName {
        name_tag: NameTag,
        entity: EntityId,
    },
    Alias {
        entity_type: EntityTypeId,
        name_tag: NameTag,
        entity: EntityId,
    },
    /// An entity held under a description key.
    DescriptionKey {
        name_tag: NameTag,
        entity: EntityId,
    },
    /// An open entity waiting under an identity key of `kind`.
    OpenReference {
        kind: u8,
        name_tag: NameTag,
        entity: EntityId,
    },
}

impl VersionRow {
    // Discriminants and alias coordinates are part of the ordered key layout.
    fn key(self) -> RowKey {
        match self {
            Self::Memory(id) => (0, None, id.to_be_bytes()),
            Self::Statement(id) => (1, None, id.to_bytes()),
            Self::Relation(id) => (2, None, id.to_bytes()),
            Self::Entity(id) => (3, None, id.to_bytes()),
            Self::Alias {
                entity_type,
                name_tag,
                entity,
            } => (4, Some((name_tag, entity_type.raw())), entity.to_bytes()),
            Self::EntityName {
                entity_type,
                name_tag,
                entity,
            } => (5, Some((name_tag, entity_type.raw())), entity.to_bytes()),
            Self::SubjectName { name_tag, entity } => (6, Some((name_tag, 0)), entity.to_bytes()),
            Self::EntityRedirect(id) => (7, None, id.to_bytes()),
            Self::DescriptionKey { name_tag, entity } => {
                (8, Some((name_tag, 0)), entity.to_bytes())
            }
            Self::OpenReference {
                kind,
                name_tag,
                entity,
            } => (9, Some((name_tag, u32::from(kind))), entity.to_bytes()),
        }
    }

    fn is_erasable_binding(self) -> bool {
        matches!(
            self,
            Self::Alias { .. }
                | Self::EntityName { .. }
                | Self::SubjectName { .. }
                | Self::EntityRedirect(_)
                | Self::DescriptionKey { .. }
                | Self::OpenReference { .. }
        )
    }

    fn from_key((kind, binding, id): RowKey) -> Result<Self, VersionStoreError> {
        match (kind, binding) {
            (0, None) => Ok(Self::Memory(MemoryId::from_be_bytes(id))),
            (1, None) => Ok(Self::Statement(StatementId::from_bytes(id))),
            (2, None) => Ok(Self::Relation(RelationId::from_bytes(id))),
            (3, None) => Ok(Self::Entity(EntityId::from_bytes(id))),
            (4, Some((name_tag, entity_type))) => Ok(Self::Alias {
                entity_type: EntityTypeId::from(entity_type),
                name_tag,
                entity: EntityId::from_bytes(id),
            }),
            (5, Some((name_tag, entity_type))) => Ok(Self::EntityName {
                entity_type: EntityTypeId::from(entity_type),
                name_tag,
                entity: EntityId::from_bytes(id),
            }),
            (6, Some((name_tag, 0))) => Ok(Self::SubjectName {
                name_tag,
                entity: EntityId::from_bytes(id),
            }),
            (7, None) => Ok(Self::EntityRedirect(EntityId::from_bytes(id))),
            (8, Some((name_tag, 0))) => Ok(Self::DescriptionKey {
                name_tag,
                entity: EntityId::from_bytes(id),
            }),
            (9, Some((name_tag, kind))) => Ok(Self::OpenReference {
                kind: u8::try_from(kind)
                    .map_err(|_| VersionStoreError::Corrupt("invalid row key"))?,
                name_tag,
                entity: EntityId::from_bytes(id),
            }),
            _ => Err(VersionStoreError::Corrupt("invalid row key")),
        }
    }
}

/// The immutable, scoped identity of one publication of a row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VersionId {
    scope: RowScope,
    row: VersionRow,
    recorded_from: RecordStamp,
}

impl VersionId {
    #[must_use]
    pub const fn scope(self) -> RowScope {
        self.scope
    }

    #[must_use]
    pub const fn row(self) -> VersionRow {
        self.row
    }

    #[must_use]
    pub const fn recorded_from(self) -> RecordStamp {
        self.recorded_from
    }

    fn key(self) -> VersionKey {
        (
            scope_key(self.scope),
            self.row.key(),
            stamp_key(self.recorded_from),
        )
    }
}

/// The state recorded by a row image. Tombstone reason codes belong to the
/// family that owns the row's payload codec.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VersionDisposition {
    Value,
    Superseded { by: VersionRow },
    Tombstone { reason: u8 },
}

impl VersionDisposition {
    fn stored(self) -> Disposition {
        match self {
            Self::Value => (None, None),
            Self::Superseded { by } => (Some(by.key()), None),
            Self::Tombstone { reason } => (None, Some(reason)),
        }
    }

    fn from_stored(stored: Disposition) -> Result<Self, VersionStoreError> {
        match stored {
            (None, None) => Ok(Self::Value),
            (Some(by), None) => Ok(Self::Superseded {
                by: VersionRow::from_key(by)?,
            }),
            (None, Some(reason)) => Ok(Self::Tombstone { reason }),
            (Some(_), Some(_)) => Err(VersionStoreError::Corrupt("invalid disposition")),
        }
    }
}

/// Recorded position, validity and disposition for an immutable row image.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VersionHeader {
    id: VersionId,
    recorded_until: Option<RecordStamp>,
    valid: ValidityInterval,
    disposition: VersionDisposition,
}

impl VersionHeader {
    #[must_use]
    pub const fn id(self) -> VersionId {
        self.id
    }

    #[must_use]
    pub const fn recorded_until(self) -> Option<RecordStamp> {
        self.recorded_until
    }

    #[must_use]
    pub const fn validity(self) -> ValidityInterval {
        self.valid
    }

    #[must_use]
    pub const fn disposition(self) -> VersionDisposition {
        self.disposition
    }

    fn window(self) -> VersionWindow {
        VersionWindow::from_stamps(self.id.recorded_from, self.recorded_until, self.valid)
    }

    fn from_stored(id: VersionId, header: Header) -> Result<Self, VersionStoreError> {
        let (recorded_until, from, to, disposition) = header;
        let recorded_until = recorded_until.map(stamp);
        if recorded_until.is_some_and(|end| end <= id.recorded_from)
            || matches!((from, to), (Some(from), Some(to)) if from > to)
        {
            return Err(VersionStoreError::Corrupt("invalid version window"));
        }
        Ok(Self {
            id,
            recorded_until,
            valid: ValidityInterval::stored(from, to),
            disposition: VersionDisposition::from_stored(disposition)?,
        })
    }
}

/// One version and its family-encoded payload, held under the read pin.
pub struct VersionImage<'a> {
    header: VersionHeader,
    payload: AccessGuard<'a, &'static [u8]>,
}

impl VersionImage<'_> {
    #[must_use]
    pub const fn header(&self) -> VersionHeader {
        self.header
    }

    #[must_use]
    pub fn payload(&self) -> &[u8] {
        self.payload.value()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum VersionStoreError {
    #[error("version tables: {0}")]
    Table(#[from] TableError),
    #[error("version storage: {0}")]
    Storage(#[from] StorageError),
    #[error(
        "publication stamp must advance the scoped WAL order and preserve its effective clock"
    )]
    OutOfOrder,
    #[error("a publication cannot write two images of the same row")]
    DuplicateRow,
    #[error("version row belongs to another scope")]
    WrongScope,
    #[error("retained record cutoff {cutoff} is before floor {floor}")]
    BeforeFloor { cutoff: u64, floor: u64 },
    #[error("record position {cutoff:?} is before retained publication {earliest:?}")]
    BeforeRetainedPosition {
        cutoff: RecordStamp,
        earliest: RecordStamp,
    },
    #[error("retention floor exceeds the latest scoped publication")]
    FloorBeyondPublication,
    #[error("retained version store is inconsistent: {0}")]
    Corrupt(&'static str),
}

fn publication_range(scope: ScopeKey, until: StampKey) -> RangeInclusive<PublicationKey> {
    (scope, MIN_STAMP)..=(scope, until)
}

fn closing_range(scope: ScopeKey, until: StampKey) -> RangeInclusive<ClosingKey> {
    (scope, MIN_STAMP, MIN_ROW, MIN_STAMP)..=(scope, until, MAX_ROW, MAX_STAMP)
}

fn oldest_reclaimable_stamp(
    publications: &impl ReadableTable<PublicationKey, ()>,
    closings: &impl ReadableTable<ClosingKey, ()>,
    scope: ScopeKey,
) -> Result<Option<u64>, StorageError> {
    let closing = closings
        .range(closing_range(scope, MAX_STAMP))?
        .next()
        .transpose()?
        .map(|(key, _)| (key.value().1).0);
    // The first publication is removable only once a successor can anchor the floor.
    let mut positions = publications.range(publication_range(scope, MAX_STAMP))?;
    positions.next().transpose()?;
    let successor = positions
        .next()
        .transpose()?
        .map(|(key, _)| (key.value().1).0);
    Ok(closing.into_iter().chain(successor).min())
}

fn latest_stamp(
    publications: &impl ReadableTable<PublicationKey, ()>,
    scope: ScopeKey,
    until: StampKey,
) -> Result<Option<StampKey>, StorageError> {
    Ok(publications
        .range(publication_range(scope, until))?
        .next_back()
        .transpose()?
        .map(|(key, _)| key.value().1))
}

struct PublicationWriter<'txn> {
    table: Table<'txn, PublicationKey, ()>,
    scope: ScopeKey,
    frontier: Option<RecordStamp>,
}

impl<'txn> PublicationWriter<'txn> {
    fn open(txn: &'txn WriteTransaction, scope: ScopeKey) -> Result<Self, VersionStoreError> {
        let table = txn.open_table(PUBLICATIONS)?;
        let frontier = latest_stamp(&table, scope, MAX_STAMP)?.map(stamp);
        Ok(Self {
            table,
            scope,
            frontier,
        })
    }

    fn require_next(&self, record: RecordStamp) -> Result<(), VersionStoreError> {
        if self
            .frontier
            .is_some_and(|last| last.followed_by(record) != Some(record))
        {
            return Err(VersionStoreError::OutOfOrder);
        }
        Ok(())
    }

    fn insert(&mut self, record: RecordStamp) -> Result<(), StorageError> {
        self.table.insert((self.scope, stamp_key(record)), ())?;
        self.frontier = Some(record);
        Ok(())
    }
}

/// Record an applied WAL member that may have no versioned row changes.
pub fn publish_record(
    txn: &WriteTransaction,
    scope: RowScope,
    record: RecordStamp,
    retain_from: u64,
) -> Result<(), VersionStoreError> {
    let reclaim_due = {
        let mut publications = PublicationWriter::open(txn, scope_key(scope))?;
        publications.require_next(record)?;
        publications.insert(record)?;
        let mut aged = publications.table.range(publication_range(
            publications.scope,
            stamp_key(RecordStamp::wall_cutoff(retain_from)),
        ))?;
        // Preserve the newest position at or before the floor.
        aged.next_back().transpose()?.is_some() && aged.next().transpose()?.is_some()
    };
    if reclaim_due {
        let floor = txn
            .open_table(FLOORS)?
            .get(scope_key(scope))?
            .map_or(retain_from, |floor| floor.value().max(retain_from));
        // Each applied member adds one publication and pays for one removal.
        VersionReclaim::through(txn, scope, floor, 1)?;
    }
    Ok(())
}

type PendingTable = TableDefinition<'static, Option<RowKey>, ScopeKey>;
const GRAPH_EDITS: PendingTable = TableDefinition::new("__pending_graph_versions");

/// Collect final graph row identities during one WAL member's apply transaction.
pub struct GraphVersionEdits;

impl GraphVersionEdits {
    pub fn begin(txn: &WriteTransaction, scope: RowScope) -> Result<(), VersionStoreError> {
        let mut edits = txn.open_table(GRAPH_EDITS)?;
        if edits.first()?.is_some() {
            return Err(VersionStoreError::Corrupt("unfinished graph publication"));
        }
        edits.insert(None, scope_key(scope))?;
        Ok(())
    }

    pub fn track(
        txn: &WriteTransaction,
        scope: RowScope,
        row: VersionRow,
    ) -> Result<(), VersionStoreError> {
        let mut edits = txn.open_table(GRAPH_EDITS)?;
        let active = edits.get(None)?.map(|scope| scope.value());
        if let Some(active) = active {
            if active != scope_key(scope) {
                return Err(VersionStoreError::WrongScope);
            }
            edits.insert(Some(row.key()), active)?;
        }
        Ok(())
    }

    /// Physical erasure removes both retained and pending row images.
    pub fn discard(
        txn: &WriteTransaction,
        scope: RowScope,
        row: VersionRow,
    ) -> Result<(), VersionStoreError> {
        let mut edits = txn.open_table(GRAPH_EDITS)?;
        let key = Some(row.key());
        if edits
            .get(key)?
            .is_some_and(|owner| owner.value() == scope_key(scope))
        {
            edits.remove(key)?;
        }
        Ok(())
    }

    pub fn end(txn: &WriteTransaction) -> Result<(), VersionStoreError> {
        txn.open_table(GRAPH_EDITS)?.remove(None)?;
        Ok(())
    }

    pub fn pending(txn: &WriteTransaction) -> Result<bool, VersionStoreError> {
        Ok(txn
            .open_table(GRAPH_EDITS)?
            .last()?
            .is_some_and(|(key, _)| key.value().is_some()))
    }

    pub fn publish(
        txn: &WriteTransaction,
        scope: RowScope,
        writer: &mut VersionWriter<'_>,
        mut apply: impl FnMut(&mut VersionWriter<'_>, VersionRow) -> Result<(), StorageError>,
    ) -> Result<(), StorageError> {
        let mut edits = txn.open_table(GRAPH_EDITS).map_err(version_storage_error)?;
        let mut changes = edits.extract_if(Some(MIN_ROW)..=Some(MAX_ROW), |_, _| true)?;
        for change in changes.by_ref() {
            let (key, owner) = change?;
            if owner.value() != scope_key(scope) {
                return Err(version_storage_error(VersionStoreError::WrongScope));
            }
            let row = VersionRow::from_key(key.value().expect("range covers graph row keys"))
                .map_err(version_storage_error)?;
            apply(writer, row)?;
        }
        changes.close()?;
        Ok(())
    }
}

pub fn version_storage_error(
    error: impl std::error::Error + Send + Sync + 'static,
) -> StorageError {
    StorageError::Io(std::io::Error::other(error))
}

/// Writes a space's versions inside the caller's metadata transaction.
/// The caller must abort the transaction on a storage error.
pub struct VersionWriter<'txn> {
    scope: RowScope,
    key: ScopeKey,
    last_written: Option<RecordStamp>,
    heads: Table<'txn, HeadKey, StampKey>,
    headers: Table<'txn, VersionKey, Header>,
    payloads: Table<'txn, VersionKey, &'static [u8]>,
    publications: PublicationWriter<'txn>,
    closings: Table<'txn, ClosingKey, ()>,
}

impl<'txn> VersionWriter<'txn> {
    pub fn open(txn: &'txn WriteTransaction, scope: RowScope) -> Result<Self, VersionStoreError> {
        let key = scope_key(scope);
        Ok(Self {
            scope,
            key,
            last_written: None,
            heads: txn.open_table(HEADS)?,
            headers: txn.open_table(HEADERS)?,
            payloads: txn.open_table(PAYLOADS)?,
            publications: PublicationWriter::open(txn, key)?,
            closings: txn.open_table(CLOSINGS)?,
        })
    }

    /// Attach row images to the latest member staged by this transaction.
    pub fn at_publication(
        txn: &'txn WriteTransaction,
        scope: RowScope,
        record: RecordStamp,
    ) -> Result<Self, VersionStoreError> {
        let mut writer = Self::open(txn, scope)?;
        if writer.publications.frontier != Some(record) {
            return Err(VersionStoreError::OutOfOrder);
        }
        writer.last_written = Some(record);
        Ok(writer)
    }

    /// Publish a changed graph image at the current member's coordinate.
    pub fn put_changed(
        &mut self,
        record: RecordStamp,
        row: VersionRow,
        valid: ValidityInterval,
        disposition: VersionDisposition,
        payload: &[u8],
    ) -> Result<(), VersionStoreError> {
        let row_key = row.key();
        if let Some(head) = self.heads.get((self.key, row_key))? {
            let key = (self.key, row_key, head.value());
            let header = self
                .headers
                .get(key)?
                .ok_or(VersionStoreError::Corrupt("head is missing its version"))?;
            let bytes = self
                .payloads
                .get(key)?
                .ok_or(VersionStoreError::Corrupt("version is missing its payload"))?;
            if header.value() == (None, valid.from(), valid.to(), disposition.stored())
                && bytes.value() == payload
            {
                return Ok(());
            }
        }
        self.put(record, row, valid, disposition, payload)?;
        Ok(())
    }

    /// Publish an image at the prepared effective stamp. Several different
    /// rows may share the writer's current stamp. Family codecs must seal
    /// protected fields before passing the payload to this writer.
    pub fn put(
        &mut self,
        record: RecordStamp,
        row: VersionRow,
        valid: ValidityInterval,
        disposition: VersionDisposition,
        payload: &[u8],
    ) -> Result<VersionId, VersionStoreError> {
        let new_publication = self.last_written != Some(record);
        if new_publication {
            self.publications.require_next(record)?;
        }
        if matches!(row, VersionRow::Memory(id) if id.namespace() != self.scope.namespace())
            || matches!(disposition, VersionDisposition::Superseded { by: VersionRow::Memory(id) }
                if id.namespace() != self.scope.namespace())
        {
            return Err(VersionStoreError::WrongScope);
        }

        let row_key = row.key();
        let head = (self.key, row_key);
        let start = stamp_key(record);
        let id = VersionId {
            scope: self.scope,
            row,
            recorded_from: record,
        };
        let previous = self.heads.get(head)?.map(|value| value.value());
        let previous = previous
            .map(|previous| {
                if previous == start {
                    return Err(VersionStoreError::DuplicateRow);
                }
                let key = (self.key, row_key, previous);
                let header = self
                    .headers
                    .get(key)?
                    .ok_or(VersionStoreError::Corrupt("head is missing its version"))?
                    .value();
                if previous > start || header.0.is_some() {
                    return Err(VersionStoreError::Corrupt(
                        "head is outside its publication",
                    ));
                }
                Ok((key, (Some(start), header.1, header.2, header.3)))
            })
            .transpose()?;

        self.payloads.insert(id.key(), payload)?;
        self.headers.insert(
            id.key(),
            (None, valid.from(), valid.to(), disposition.stored()),
        )?;
        if let Some((key, closed)) = previous {
            if row.is_erasable_binding() && closed.3 .1.is_some() {
                self.closings.remove((self.key, key.2, row_key, key.2))?;
            }
            self.headers.insert(key, closed)?;
            self.closings
                .insert((self.key, start, row_key, key.2), ())?;
        }
        if row.is_erasable_binding() && matches!(disposition, VersionDisposition::Tombstone { .. })
        {
            self.closings
                .insert((self.key, start, row_key, start), ())?;
        }
        self.heads.insert(head, start)?;
        if new_publication {
            self.publications.insert(record)?;
            self.last_written = Some(record);
        }
        Ok(id)
    }
}

// A visible image keeps its Redb guard inline for allocation-free admission.
#[allow(clippy::large_enum_variant)]
pub enum VersionSelection<'a> {
    Different,
    Invisible,
    Visible(VersionImage<'a>),
}

/// Lifecycle selection for a recorded image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowVisibility {
    Visible,
    Current,
    Retained,
    RetainedCurrent,
}

impl RowVisibility {
    pub fn admits_header(self, header: VersionHeader, validity: ValidityFilter) -> bool {
        self.admits(header.disposition)
            && validity.admits(header.validity().from(), header.validity().to())
    }

    fn admits(self, disposition: VersionDisposition) -> bool {
        match self {
            Self::Visible => !matches!(disposition, VersionDisposition::Tombstone { .. }),
            Self::Current => disposition == VersionDisposition::Value,
            Self::Retained => true,
            Self::RetainedCurrent => !matches!(disposition, VersionDisposition::Superseded { .. }),
        }
    }
}

/// Retained versions at one scoped, pinned recorded coordinate.
pub struct VersionRead<'pin> {
    _pin: &'pin ReadTransaction,
    coordinates: ReadCoordinates,
    heads: ReadOnlyTable<HeadKey, StampKey>,
    headers: ReadOnlyTable<VersionKey, Header>,
    payloads: ReadOnlyTable<VersionKey, &'static [u8]>,
}

impl<'pin> VersionRead<'pin> {
    /// A missing cutoff reads the pinned current head. A wall cutoff includes
    /// every committed WAL position and ordinal at that effective instant.
    pub fn open(
        txn: &'pin ReadTransaction,
        scope: RowScope,
        cutoff: Option<u64>,
    ) -> Result<Self, VersionStoreError> {
        Self::open_at(
            txn,
            scope,
            RecordedSelection::from_cutoff(cutoff),
            ValidSelection::Any,
        )
    }

    pub fn open_at(
        txn: &'pin ReadTransaction,
        scope: RowScope,
        recorded: RecordedSelection,
        valid: ValidSelection,
    ) -> Result<Self, VersionStoreError> {
        let key = scope_key(scope);
        let publications = txn.open_table(PUBLICATIONS)?;
        let applied = latest_stamp(&publications, key, MAX_STAMP)?.map(stamp);
        let retained_floor = txn.open_table(FLOORS)?.get(key)?.map(|floor| floor.value());
        let record = match recorded.bound() {
            Some(bound) => {
                check_floor(retained_floor, bound.recorded_at())?;
                if let Some(floor) = retained_floor.filter(|floor| *floor == bound.recorded_at()) {
                    let earliest = latest_stamp(
                        &publications,
                        key,
                        stamp_key(RecordStamp::wall_cutoff(floor)),
                    )?
                    .map(stamp);
                    if let Some(earliest) = earliest.filter(|earliest| *earliest > bound) {
                        return Err(VersionStoreError::BeforeRetainedPosition {
                            cutoff: bound,
                            earliest,
                        });
                    }
                }
                if applied.is_some_and(|applied| applied > bound) {
                    latest_stamp(&publications, key, stamp_key(bound))?.map(stamp)
                } else {
                    applied
                }
            }
            None => applied,
        };
        let partial_recorded_instant = match (recorded, record) {
            (RecordedSelection::ThroughStamp(_), Some(record)) if Some(record) != applied => {
                latest_stamp(
                    &publications,
                    key,
                    stamp_key(RecordStamp::wall_cutoff(record.recorded_at())),
                )? != Some(stamp_key(record))
            }
            _ => false,
        };
        Ok(Self {
            _pin: txn,
            coordinates: ReadCoordinates {
                scope,
                recorded,
                valid,
                applied,
                record,
                retained_floor,
                partial_recorded_instant,
            },
            heads: txn.open_table(HEADS)?,
            headers: txn.open_table(HEADERS)?,
            payloads: txn.open_table(PAYLOADS)?,
        })
    }

    pub const fn coordinates(&self) -> ReadCoordinates {
        self.coordinates
    }

    #[must_use]
    pub const fn record(&self) -> Option<RecordStamp> {
        self.coordinates.record()
    }

    pub fn selected_image(
        &self,
        row: VersionRow,
    ) -> Result<Option<VersionImage<'_>>, VersionStoreError> {
        self.resolve(
            row,
            RowVisibility::Visible,
            self.coordinates.validity().filter(),
        )
    }

    /// Read the retained row image for lifecycle inspection.
    pub fn image(&self, row: VersionRow) -> Result<Option<VersionImage<'_>>, VersionStoreError> {
        self.resolve(row, RowVisibility::Retained, ValidityFilter::Any)
    }

    /// Read a row image admitted by the recorded and valid coordinates.
    /// Family adapters must also enforce current custody and source admission.
    pub fn visible(
        &self,
        row: VersionRow,
        valid_at: Option<u64>,
    ) -> Result<Option<VersionImage<'_>>, VersionStoreError> {
        match self.select(row, None, ValidSelection::from_instant(valid_at).filter())? {
            VersionSelection::Visible(image) => Ok(Some(image)),
            VersionSelection::Different | VersionSelection::Invisible => Ok(None),
        }
    }

    pub fn resolve(
        &self,
        row: VersionRow,
        visibility: RowVisibility,
        validity: ValidityFilter,
    ) -> Result<Option<VersionImage<'_>>, VersionStoreError> {
        self.admitted_header(row, visibility, validity)?
            .map(|header| self.load(header))
            .transpose()
    }

    /// Recheck a materialized head or posting before using its fields.
    pub fn admitted_header(
        &self,
        row: VersionRow,
        visibility: RowVisibility,
        validity: ValidityFilter,
    ) -> Result<Option<VersionHeader>, VersionStoreError> {
        Ok(self
            .header(row)?
            .filter(|header| visibility.admits_header(*header, validity)))
    }

    pub fn select(
        &self,
        row: VersionRow,
        posted: Option<RecordStamp>,
        validity: ValidityFilter,
    ) -> Result<VersionSelection<'_>, VersionStoreError> {
        let Some(header) = self.header(row)? else {
            return Ok(VersionSelection::Different);
        };
        if posted.is_some_and(|posted| posted != header.id.recorded_from) {
            return Ok(VersionSelection::Different);
        }
        if !RowVisibility::Visible.admits_header(header, validity) {
            return Ok(VersionSelection::Invisible);
        }
        self.load(header).map(VersionSelection::Visible)
    }

    pub fn entity_candidates(
        &self,
        binding: Option<EntityBinding>,
    ) -> Result<impl Iterator<Item = Result<VersionRow, StorageError>> + '_, VersionStoreError>
    {
        let scope = scope_key(self.coordinates.scope());
        let row = move |id| {
            let entity = EntityId::from_bytes(id);
            match binding {
                None => VersionRow::Entity(entity),
                Some(EntityBinding::Name(entity_type, name_tag)) => VersionRow::EntityName {
                    entity_type,
                    name_tag,
                    entity,
                },
                Some(EntityBinding::Alias(entity_type, name_tag)) => VersionRow::Alias {
                    entity_type,
                    name_tag,
                    entity,
                },
                Some(EntityBinding::SubjectName(name_tag)) => {
                    VersionRow::SubjectName { name_tag, entity }
                }
            }
        };
        let bounds = (scope, row([u8::MIN; 16]).key())..=(scope, row([u8::MAX; 16]).key());
        Ok(self.heads.range(bounds)?.map(move |entry| {
            let (key, _) = entry?;
            Ok(row(key.value().1 .2))
        }))
    }

    fn header(&self, row: VersionRow) -> Result<Option<VersionHeader>, VersionStoreError> {
        let Some(record) = self.record() else {
            return Ok(None);
        };
        let scope = scope_key(self.coordinates.scope());
        let key = row.key();
        let stored = if self.coordinates.record() == self.coordinates.applied() {
            let Some(head) = self.heads.get((scope, key))? else {
                return Ok(None);
            };
            let start = head.value();
            let header = self
                .headers
                .get((scope, key, start))?
                .ok_or(VersionStoreError::Corrupt("head is missing its version"))?;
            Some((start, header.value()))
        } else {
            self.headers
                .range((scope, key, MIN_STAMP)..=(scope, key, stamp_key(record)))?
                .next_back()
                .transpose()?
                .map(|(key, value)| (key.value().2, value.value()))
        };
        stored
            .map(|(start, stored)| {
                let id = VersionId {
                    scope: self.coordinates.scope(),
                    row,
                    recorded_from: stamp(start),
                };
                let header = VersionHeader::from_stored(id, stored)?;
                if !(Snapshot {
                    record,
                    valid_at: None,
                })
                .sees(header.window())
                {
                    return Err(VersionStoreError::Corrupt(
                        "version does not cover the cutoff",
                    ));
                }
                Ok(header)
            })
            .transpose()
    }

    fn load(&self, header: VersionHeader) -> Result<VersionImage<'_>, VersionStoreError> {
        let payload = self
            .payloads
            .get(header.id.key())?
            .ok_or(VersionStoreError::Corrupt("version is missing its payload"))?;
        Ok(VersionImage { header, payload })
    }
}

fn check_floor(floor: Option<u64>, cutoff: u64) -> Result<(), VersionStoreError> {
    if let Some(floor) = floor.filter(|floor| cutoff < *floor) {
        return Err(VersionStoreError::BeforeFloor { cutoff, floor });
    }
    Ok(())
}

/// Counts of records removed within the supplied reclamation grant.
#[derive(Debug, Eq, PartialEq)]
pub struct VersionReclaim {
    pub images: usize,
    pub publications: usize,
}

impl VersionReclaim {
    /// Oldest age-index stamp that can become reclaimable in this scope.
    pub fn oldest_reclaimable_stamp(
        txn: &ReadTransaction,
        scope: RowScope,
    ) -> Result<Option<u64>, VersionStoreError> {
        Ok(oldest_reclaimable_stamp(
            &txn.open_table(PUBLICATIONS)?,
            &txn.open_table(CLOSINGS)?,
            scope_key(scope),
        )?)
    }

    /// Remove one bounded page of aged versions under the generation owner.
    pub fn expire(
        txn: &WriteTransaction,
        scope: RowScope,
        retention: HistoryRetention,
        now: u64,
        budget: NonZeroUsize,
    ) -> Result<usize, VersionStoreError> {
        let key = scope_key(scope);
        let frontier = {
            let publications = txn.open_table(PUBLICATIONS)?;
            let closings = txn.open_table(CLOSINGS)?;
            let due = oldest_reclaimable_stamp(&publications, &closings, key)?;
            if !due.is_some_and(|at| retention.has_expired(at, now)) {
                return Ok(0);
            }
            latest_stamp(&publications, key, MAX_STAMP)?.ok_or(VersionStoreError::Corrupt(
                "reclaimable history is missing its publication frontier",
            ))?
        };
        // Reclamation includes its floor. History expires strictly before the age cutoff.
        let expired_through = now - retention.max_age_nanos().get() - 1;
        let floor = expired_through.min(frontier.0);
        let floor = txn
            .open_table(FLOORS)?
            .get(key)?
            .map_or(floor, |current| current.value().max(floor));
        let removed = Self::through(txn, scope, floor, budget.get())?;
        Ok(removed.images + removed.publications)
    }

    /// Advance the retained floor and reclaim at most `limit` records in the
    /// caller's transaction. Calling again at that floor resumes reclamation.
    /// The caller must abort the transaction on a storage error.
    pub fn through(
        txn: &WriteTransaction,
        scope: RowScope,
        floor: u64,
        limit: usize,
    ) -> Result<Self, VersionStoreError> {
        let row_scope = scope;
        let scope = scope_key(scope);
        let mut floors = txn.open_table(FLOORS)?;
        check_floor(floors.get(scope)?.map(|floor| floor.value()), floor)?;
        let mut publications = txn.open_table(PUBLICATIONS)?;
        let frontier = latest_stamp(&publications, scope, MAX_STAMP)?;
        if frontier.is_none_or(|(at, _, _)| floor > at) {
            return Err(VersionStoreError::FloorBeyondPublication);
        }

        let cutoff = stamp_key(RecordStamp::wall_cutoff(floor));
        let anchor = latest_stamp(&publications, scope, cutoff)?;
        let mut closings = txn.open_table(CLOSINGS)?;
        let mut headers = txn.open_table(HEADERS)?;
        let mut payloads = txn.open_table(PAYLOADS)?;
        let mut heads = txn.open_table(HEADS)?;
        let mut images = 0;
        let mut closed = closings.extract_if(closing_range(scope, cutoff), |_, _| true)?;
        for closed in closed.by_ref().take(limit) {
            let (_, end, row, start) = closed?.0.value();
            if end == start {
                heads.remove((scope, row))?;
            }
            if let VersionRow::Statement(id) = VersionRow::from_key(row)? {
                claim_version_postings::remove(txn, row_scope, id, stamp(start))?;
            }
            headers.remove((scope, row, start))?;
            payloads.remove((scope, row, start))?;
            images += 1;
        }
        closed.close()?;

        let mut removed_publications = 0;
        if let Some(anchor) = anchor {
            let mut old =
                publications.extract_if((scope, MIN_STAMP)..(scope, anchor), |_, _| true)?;
            for old in old.by_ref().take(limit - images) {
                old?;
                removed_publications += 1;
            }
            old.close()?;
        }
        floors.insert(scope, floor)?;
        Ok(Self {
            images,
            publications: removed_publications,
        })
    }
}

/// Materialize the mandatory version tables of a records store.
pub fn materialize_versions(txn: &WriteTransaction) -> Result<(), TableError> {
    claim_version_postings::materialize(txn)?;
    txn.open_table(HEADS)?;
    txn.open_table(HEADERS)?;
    txn.open_table(PAYLOADS)?;
    txn.open_table(PUBLICATIONS)?;
    txn.open_table(CLOSINGS)?;
    txn.open_table(FLOORS)?;
    txn.open_table(GRAPH_EDITS)?;
    Ok(())
}

/// Physically erase every retained image of one row in the requested scope.
pub fn purge_row_versions(
    txn: &WriteTransaction,
    scope: RowScope,
    row: VersionRow,
) -> Result<(), VersionStoreError> {
    let row_scope = scope;
    let statement = match row {
        VersionRow::Statement(id) => Some(id),
        _ => None,
    };
    let scope = scope_key(scope);
    let erasable = row.is_erasable_binding();
    let row = row.key();
    let mut headers = txn.open_table(HEADERS)?;
    let mut payloads = txn.open_table(PAYLOADS)?;
    let mut closings = txn.open_table(CLOSINGS)?;
    let mut versions = headers
        .extract_if((scope, row, MIN_STAMP)..=(scope, row, MAX_STAMP), |_, _| {
            true
        })?;
    for version in versions.by_ref() {
        let (key, header) = version?;
        let key = key.value();
        let stored = header.value();
        if let Some(end) = stored.0 {
            closings.remove((scope, end, row, key.2))?;
        } else if erasable && stored.3 .1.is_some() {
            closings.remove((scope, key.2, row, key.2))?;
        }
        if let Some(id) = statement {
            claim_version_postings::remove(txn, row_scope, id, stamp(key.2))?;
        }
        payloads.remove(key)?;
    }
    versions.close()?;
    txn.open_table(HEADS)?.remove((scope, row))?;
    Ok(())
}

/// Erase the exact scope's retained images, indexes and retention floor.
pub fn purge_versions(txn: &WriteTransaction, scope: RowScope) -> Result<(), redb::Error> {
    claim_version_postings::purge(txn, scope)?;
    let scope = scope_key(scope);
    let version_range = (scope, MIN_ROW, MIN_STAMP)..=(scope, MAX_ROW, MAX_STAMP);
    txn.open_table(HEADS)?
        .retain_in((scope, MIN_ROW)..=(scope, MAX_ROW), |_, _| false)?;
    txn.open_table(HEADERS)?
        .retain_in(version_range.clone(), |_, _| false)?;
    txn.open_table(PAYLOADS)?
        .retain_in(version_range, |_, _| false)?;
    txn.open_table(PUBLICATIONS)?
        .retain_in(publication_range(scope, MAX_STAMP), |_, _| false)?;
    txn.open_table(CLOSINGS)?
        .retain_in(closing_range(scope, MAX_STAMP), |_, _| false)?;
    txn.open_table(FLOORS)?.remove(scope)?;
    Ok(())
}

#[cfg(all(test, not(miri)))]
mod space_versions {
    use super::*;
    use crate::registry::keys::InMemorySpaceKeys;
    use crate::{space_create, space_purge, DeclScope, MetadataDb};

    fn fixture_rows(scope: RowScope) -> [VersionRow; 7] {
        let id = [19; 16];
        let entity = EntityId::from_bytes(id);
        let alias = |entity_type, entity| VersionRow::Alias {
            entity_type: EntityTypeId::from(entity_type),
            name_tag: [23; NAME_TAG_LEN],
            entity,
        };
        [
            VersionRow::Statement(StatementId::from_bytes(id)),
            VersionRow::Relation(RelationId::from_bytes(id)),
            VersionRow::Entity(entity),
            VersionRow::Memory(MemoryId::pack(scope.namespace_id, 19, 1)),
            alias(2, entity),
            alias(3, entity),
            alias(2, EntityId::from_bytes([20; 16])),
        ]
    }

    #[test]
    fn a_pinned_read_replays_the_same_record_and_valid_images() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("records.redb");
        let db = MetadataDb::open(&path).unwrap();
        let scope = RowScope::from_bytes(8, [16; 16]);
        let sibling = RowScope::from_bytes(8, [17; 16]);
        let rows = fixture_rows(scope);
        let original = RecordStamp::new(10, 1, 0);
        let corrected = RecordStamp::new(10, 2, 0);
        let withdrawn = RecordStamp::new(10, 2, 1);
        let open = ValidityInterval::open_from(Some(3));
        let closed = ValidityInterval::new(Some(3), Some(7)).unwrap();
        let txn = db.write_txn().unwrap();
        {
            let mut writer = VersionWriter::open(&txn, scope).unwrap();
            for row in rows {
                writer
                    .put(original, row, open, VersionDisposition::Value, b"open")
                    .unwrap();
            }
        }
        txn.commit().unwrap();

        let held_txn = db.read_txn().unwrap();
        let valid = ValidSelection::at_or_admission(None, 7);
        let held =
            VersionRead::open_at(&held_txn, scope, RecordedSelection::Through(10), valid).unwrap();
        let txn = db.write_txn().unwrap();
        {
            let mut writer = VersionWriter::open(&txn, scope).unwrap();
            for row in rows {
                writer
                    .put(corrected, row, closed, VersionDisposition::Value, b"closed")
                    .unwrap();
            }
            writer
                .put(
                    withdrawn,
                    rows[0],
                    closed,
                    VersionDisposition::Tombstone { reason: 0 },
                    b"withdrawn",
                )
                .unwrap();
        }
        txn.commit().unwrap();
        assert_eq!(held.coordinates().applied(), Some(original));
        assert_eq!(
            held.selected_image(rows[0]).unwrap().unwrap().payload(),
            b"open"
        );
        drop(held);
        drop(held_txn);
        drop(db);

        let db = MetadataDb::open(&path).unwrap();
        let read = db.read_txn().unwrap();
        for row in rows {
            for (recorded, image, record) in [
                (RecordedSelection::Through(9), None, None),
                (
                    RecordedSelection::ThroughStamp(original),
                    Some(b"open".as_slice()),
                    Some(original),
                ),
                (
                    RecordedSelection::ThroughStamp(corrected),
                    Some(b"closed".as_slice()),
                    Some(corrected),
                ),
                (
                    RecordedSelection::Through(10),
                    (row != rows[0]).then_some(b"closed".as_slice()),
                    Some(withdrawn),
                ),
            ] {
                for at in [
                    ValidSelection::Any,
                    ValidSelection::At(2),
                    ValidSelection::At(3),
                    ValidSelection::At(6),
                    valid,
                ] {
                    let view = VersionRead::open_at(&read, scope, recorded, at).unwrap();
                    assert_eq!(view.coordinates().scope(), scope);
                    assert_eq!(view.coordinates().applied(), Some(withdrawn));
                    assert_eq!(view.coordinates().record(), record);
                    assert_eq!(
                        view.coordinates().partial_recorded_instant(),
                        matches!(recorded, RecordedSelection::ThroughStamp(_))
                    );
                    let expected = image.filter(|&payload| match at {
                        ValidSelection::Any => true,
                        ValidSelection::At(time) => time >= 3 && (payload == b"open" || time < 7),
                    });
                    assert_eq!(
                        view.selected_image(row)
                            .unwrap()
                            .as_ref()
                            .map(VersionImage::payload),
                        expected
                    );
                }
            }
        }
        let other =
            VersionRead::open_at(&read, sibling, RecordedSelection::Through(10), valid).unwrap();
        assert_eq!(other.coordinates().applied(), None);
        assert!(other.selected_image(rows[0]).unwrap().is_none());
        drop(other);
        drop(read);

        let txn = db.write_txn().unwrap();
        VersionReclaim::through(&txn, scope, 10, usize::MAX).unwrap();
        txn.commit().unwrap();
        let read = db.read_txn().unwrap();
        assert!(matches!(
            VersionRead::open_at(&read, scope, RecordedSelection::ThroughStamp(original), valid),
            Err(VersionStoreError::BeforeRetainedPosition { cutoff, earliest })
                if cutoff == original && earliest == withdrawn
        ));
        assert_eq!(
            VersionRead::open(&read, scope, Some(10))
                .unwrap()
                .coordinates()
                .retained_floor(),
            Some(10)
        );
    }

    #[test]
    fn retained_versions_follow_the_publication_frontier() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("records.redb");
        let db = MetadataDb::open(&path).unwrap();
        let scope = RowScope::from_bytes(8, [16; 16]);
        let rows = fixture_rows(scope);
        let row = rows[0];
        let original = RecordStamp::new(5, 1, 0);
        let from = RecordStamp::new(10, 2, 0);
        let corrected = RecordStamp::new(10, 2, 1);
        let withdrawn = RecordStamp::new(20, 3, 0);
        let restore = RecordStamp::new(30, 4, 0);
        let valid = ValidityInterval::new(Some(40), Some(80)).unwrap();
        let amended = ValidityInterval::new(Some(40), Some(60)).unwrap();
        let read = db.read_txn().unwrap();
        let empty = VersionRead::open(&read, scope, None).unwrap();
        assert!(empty.record().is_none());
        assert!(empty.image(row).unwrap().is_none());

        let txn = db.write_txn().unwrap();
        {
            let mut writer = VersionWriter::open(&txn, scope).unwrap();
            for (index, row) in rows.into_iter().enumerate() {
                let payload = index.to_be_bytes();
                writer
                    .put(original, row, valid, VersionDisposition::Value, &payload)
                    .unwrap();
            }
            assert!(matches!(
                writer.put(
                    original,
                    row,
                    valid,
                    VersionDisposition::Value,
                    b"duplicate"
                ),
                Err(VersionStoreError::DuplicateRow)
            ));
            writer
                .put(
                    from,
                    row,
                    valid,
                    VersionDisposition::Value,
                    b"first amendment",
                )
                .unwrap();
        }
        txn.commit().unwrap();

        let pinned_txn = db.read_txn().unwrap();
        let pinned = VersionRead::open(&pinned_txn, scope, Some(10)).unwrap();
        assert_eq!(pinned.record(), Some(from));

        let txn = db.write_txn().unwrap();
        {
            let mut writer = VersionWriter::open(&txn, scope).unwrap();
            for stale in [from, RecordStamp::new(11, 0, 0), RecordStamp::new(9, 3, 0)] {
                assert!(matches!(
                    writer.put(stale, row, amended, VersionDisposition::Value, b"stale"),
                    Err(VersionStoreError::OutOfOrder)
                ));
            }
            writer
                .put(
                    corrected,
                    row,
                    amended,
                    VersionDisposition::Value,
                    b"corrected",
                )
                .unwrap();
            writer
                .put(
                    withdrawn,
                    row,
                    ValidityInterval::open_from(None),
                    VersionDisposition::Tombstone { reason: 3 },
                    b"",
                )
                .unwrap();
            writer
                .put(
                    withdrawn,
                    rows[1],
                    amended,
                    VersionDisposition::Superseded { by: rows[2] },
                    b"displaced",
                )
                .unwrap();
        }
        txn.commit().unwrap();
        assert_eq!(
            pinned
                .visible(row, Some(70))
                .unwrap()
                .unwrap()
                .header()
                .validity(),
            valid
        );

        let txn = db.write_txn().unwrap();
        VersionWriter::open(&txn, scope)
            .unwrap()
            .put(restore, row, valid, VersionDisposition::Value, b"aborted")
            .unwrap();
        txn.abort().unwrap();
        drop(pinned);
        drop(pinned_txn);
        drop(empty);
        drop(read);
        drop(db);

        let db = MetadataDb::open(&path).unwrap();
        {
            let read = db.read_txn().unwrap();
            let before = VersionRead::open(&read, scope, Some(4)).unwrap();
            assert!(before.record().is_none());
            assert!(before.image(row).unwrap().is_none());
            let first = VersionRead::open(&read, scope, Some(9)).unwrap();
            let retained = first.visible(row, Some(79)).unwrap().unwrap();
            assert_eq!(retained.header().id().recorded_from(), original);
            assert_eq!(retained.header().recorded_until(), Some(from));
            assert_eq!(retained.payload(), 0_usize.to_be_bytes());
            assert!(first.visible(row, Some(80)).unwrap().is_none());

            let tied = VersionRead::open(&read, scope, Some(10)).unwrap();
            assert_eq!(tied.record(), Some(corrected));
            let image = tied.visible(row, Some(59)).unwrap().unwrap();
            assert_eq!(image.payload(), b"corrected");
            assert_eq!(image.header().id().recorded_from(), corrected);
            assert_eq!(image.header().recorded_until(), Some(withdrawn));
            assert!(tied.visible(row, Some(60)).unwrap().is_none());
            assert!(tied.visible(row, Some(39)).unwrap().is_none());

            let head = VersionRead::open(&read, scope, None).unwrap();
            assert_eq!(head.record(), Some(withdrawn));
            assert!(head.visible(row, None).unwrap().is_none());
            assert_eq!(
                head.image(row).unwrap().unwrap().header().disposition(),
                VersionDisposition::Tombstone { reason: 3 }
            );
            assert_eq!(
                head.visible(rows[1], Some(59))
                    .unwrap()
                    .unwrap()
                    .header()
                    .disposition(),
                VersionDisposition::Superseded { by: rows[2] }
            );
            for (index, other) in rows.into_iter().enumerate().skip(2) {
                let image = head.visible(other, Some(40)).unwrap().unwrap();
                assert_eq!(image.payload(), index.to_be_bytes());
                assert_eq!(image.header().id().row(), other);
                assert_eq!(image.header().id().scope(), scope);
            }
        }

        let txn = db.write_txn().unwrap();
        VersionWriter::open(&txn, scope)
            .unwrap()
            .put(
                restore,
                row,
                ValidityInterval::open_from(None),
                VersionDisposition::Value,
                b"restored",
            )
            .unwrap();
        txn.commit().unwrap();

        let txn = db.write_txn().unwrap();
        assert_eq!(
            VersionReclaim::through(&txn, scope, 23, 1).unwrap(),
            VersionReclaim {
                images: 1,
                publications: 0
            }
        );
        txn.abort().unwrap();
        {
            let read = db.read_txn().unwrap();
            let retained = VersionRead::open(&read, scope, Some(5)).unwrap();
            assert!(retained.visible(row, Some(79)).unwrap().is_some());
        }

        // The floor retains the last publication at or below it. The open
        // rows that first appeared before that anchor still cross the floor.
        for (images, publications) in [
            (1, 0),
            (1, 0),
            (1, 0),
            (1, 0),
            (0, 1),
            (0, 1),
            (0, 1),
            (0, 0),
        ] {
            let txn = db.write_txn().unwrap();
            assert_eq!(
                VersionReclaim::through(&txn, scope, 23, 1).unwrap(),
                VersionReclaim {
                    images,
                    publications
                }
            );
            txn.commit().unwrap();
        }

        let read = db.read_txn().unwrap();
        assert!(matches!(
            VersionRead::open(&read, scope, Some(22)),
            Err(VersionStoreError::BeforeFloor {
                cutoff: 22,
                floor: 23
            })
        ));
        let at_floor = VersionRead::open(&read, scope, Some(23)).unwrap();
        assert_eq!(at_floor.record(), Some(withdrawn));
        assert!(at_floor.visible(row, None).unwrap().is_none());
        assert_eq!(
            at_floor
                .visible(rows[2], Some(79))
                .unwrap()
                .unwrap()
                .header()
                .id()
                .recorded_from(),
            original
        );
        let head = VersionRead::open(&read, scope, None).unwrap();
        assert_eq!(head.record(), Some(restore));
        assert_eq!(
            head.visible(row, Some(100)).unwrap().unwrap().payload(),
            b"restored"
        );
        assert_eq!(version_rows(&read, scope), [7, 8, 8, 2, 1, 1]);

        let txn = db.write_txn().unwrap();
        assert!(matches!(
            VersionReclaim::through(&txn, scope, 22, 1),
            Err(VersionStoreError::BeforeFloor {
                cutoff: 22,
                floor: 23
            })
        ));
        assert!(matches!(
            VersionReclaim::through(&txn, scope, 31, 1),
            Err(VersionStoreError::FloorBeyondPublication)
        ));
    }

    fn version_rows(read: &ReadTransaction, scope: RowScope) -> [usize; 6] {
        let scope = scope_key(scope);
        let versions = (scope, MIN_ROW, MIN_STAMP)..=(scope, MAX_ROW, MAX_STAMP);
        [
            read.open_table(HEADS)
                .unwrap()
                .range((scope, MIN_ROW)..=(scope, MAX_ROW))
                .unwrap()
                .count(),
            read.open_table(HEADERS)
                .unwrap()
                .range(versions.clone())
                .unwrap()
                .count(),
            read.open_table(PAYLOADS)
                .unwrap()
                .range(versions)
                .unwrap()
                .count(),
            read.open_table(PUBLICATIONS)
                .unwrap()
                .range(publication_range(scope, MAX_STAMP))
                .unwrap()
                .count(),
            read.open_table(CLOSINGS)
                .unwrap()
                .range(
                    (scope, MIN_STAMP, MIN_ROW, MIN_STAMP)..=(scope, MAX_STAMP, MAX_ROW, MAX_STAMP),
                )
                .unwrap()
                .count(),
            usize::from(
                read.open_table(FLOORS)
                    .unwrap()
                    .get(scope)
                    .unwrap()
                    .is_some(),
            ),
        ]
    }

    #[test]
    fn version_purge_is_scope_local() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("records.redb");
        let db = MetadataDb::open(&path).unwrap();
        let keys = InMemorySpaceKeys::new();
        let target = RowScope::from_bytes(1, [1; 16]);
        let siblings = [
            RowScope::from_bytes(1, [2; 16]),
            RowScope::from_bytes(2, [1; 16]),
        ];
        let seeded = [1, 2, 2, 2, 1, 1];

        for scope in [target, siblings[0], siblings[1]] {
            let txn = db.statement_write_txn().unwrap();
            space_create(
                &txn,
                &keys,
                scope.namespace_id,
                scope.space_id_bytes,
                String::new(),
                0,
                None,
            )
            .unwrap();
            let row = fixture_rows(scope)[0];
            {
                let mut writer = VersionWriter::open(&txn, scope).unwrap();
                for (at, position) in [(10, 1), (20, 2)] {
                    writer
                        .put(
                            RecordStamp::new(at, position, 0),
                            row,
                            ValidityInterval::open_from(None),
                            VersionDisposition::Value,
                            &scope.space_id_bytes,
                        )
                        .unwrap();
                }
            }
            VersionReclaim::through(&txn, scope, 10, 0).unwrap();
            txn.commit().unwrap();
        }

        let purge = |txn: &crate::StatementWriteTransaction| {
            space_purge(
                txn,
                db.aids(),
                &keys,
                None,
                target.namespace_id,
                DeclScope::space("version-fixture", target.space_id_bytes),
                1,
            )
            .unwrap()
            .existed
        };
        let txn = db.statement_write_txn().unwrap();
        assert!(purge(&txn));
        txn.abort().unwrap();
        assert_eq!(version_rows(&db.read_txn().unwrap(), target), seeded);

        let txn = db.statement_write_txn().unwrap();
        assert!(purge(&txn));
        txn.commit().unwrap();
        let txn = db.statement_write_txn().unwrap();
        assert!(!purge(&txn));
        txn.commit().unwrap();
        drop(db);

        let reopened = MetadataDb::open(&path).unwrap();
        let read = reopened.read_txn().unwrap();
        assert_eq!(version_rows(&read, target), [0; 6]);
        assert!(VersionRead::open(&read, target, Some(0))
            .unwrap()
            .record()
            .is_none());
        for sibling in siblings {
            assert_eq!(version_rows(&read, sibling), seeded);
            let retained = VersionRead::open(&read, sibling, Some(10)).unwrap();
            let row = fixture_rows(sibling)[0];
            assert_eq!(
                retained.visible(row, None).unwrap().unwrap().payload(),
                sibling.space_id_bytes
            );
        }
    }
}
