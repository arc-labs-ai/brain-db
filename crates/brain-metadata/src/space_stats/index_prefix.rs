//! Cardinalities of postings visible in the same Redb snapshot as their keys.

use brain_core::{EntityId, EntityTypeId, MemoryId, PredicateId, SessionId};
use redb::{
    ReadOnlyTable, ReadTransaction, ReadableTable, StorageError, Table, TableDefinition,
    TableError, WriteTransaction,
};

use crate::claim_version_postings::ClaimPostings;
use crate::query_access::{CursorStop, IndexKey, ReadWork, ScopedReadError};
use crate::tables::entity_mention::{NameTag, NAME_TAG_LEN};
use crate::{RecordStamp, RowScope, VersionRead, VersionStoreError};

/// The endpoint of a directed posting.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PostingEnd {
    Forward,
    Reverse,
}

/// Time axes have separate posting roots even when their keys share an encoding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TimeIndex {
    Ingested,
    Said,
    Occurred,
    EventStart,
}

/// The prefixes used by index access paths. Counts describe physical keys,
/// except citing memories, whose membership key is distinct by memory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IndexPrefix {
    Endpoint(PostingEnd, Option<([u8; 16], Option<PredicateId>)>),
    AssertionEndpoint(PostingEnd, Option<([u8; 16], Option<PredicateId>)>),
    Predicate(Option<PredicateId>),
    EntityName(Option<(EntityTypeId, Option<NameTag>)>),
    EntityAlias(Option<(EntityTypeId, Option<NameTag>)>),
    CitingMemory(Option<EntityId>),
    EntityOccurrence(Option<EntityId>),
    RelationEvidence(Option<MemoryId>),
    Session(Option<SessionId>),
    Time(TimeIndex),
}

const KEY_BYTES: usize = size_of::<u32>() + NAME_TAG_LEN;
type StoredKey = (u32, [u8; 16], u8, u8, [u8; KEY_BYTES]);
type StoredCount = (u64, u64);
const COUNTS: TableDefinition<StoredKey, StoredCount> =
    TableDefinition::new("query_index_prefix_counts");

#[derive(Clone, Copy)]
#[repr(u8)]
enum Keyspace {
    Forward,
    Reverse,
    Predicate,
    Name,
    Alias,
    Citation,
    Occurrence,
    RelationEvidence,
    Session,
    Ingested,
    Said,
    Occurred,
    EventStart,
    AssertionForward,
    AssertionReverse,
}

impl TimeIndex {
    fn keyspace(self) -> Keyspace {
        match self {
            Self::Ingested => Keyspace::Ingested,
            Self::Said => Keyspace::Said,
            Self::Occurred => Keyspace::Occurred,
            Self::EventStart => Keyspace::EventStart,
        }
    }
}

#[derive(Clone, Copy)]
struct Key {
    scope: RowScope,
    space: Keyspace,
    bytes: [u8; KEY_BYTES],
}

impl Key {
    fn new(scope: RowScope, space: Keyspace, first: &[u8], second: &[u8]) -> Self {
        let mut bytes = [0; KEY_BYTES];
        bytes[..first.len()].copy_from_slice(first);
        bytes[first.len()..first.len() + second.len()].copy_from_slice(second);
        Self {
            scope,
            space,
            bytes,
        }
    }

    fn at(self, length: usize) -> StoredKey {
        let mut bytes = self.bytes;
        bytes[length..].fill(0);
        (
            self.scope.namespace_id,
            self.scope.space_id_bytes,
            self.space as u8,
            length as u8,
            bytes,
        )
    }
}

impl IndexPrefix {
    fn key(self, scope: RowScope) -> (Key, usize) {
        match self {
            Self::Endpoint(end, endpoint) | Self::AssertionEndpoint(end, endpoint) => {
                let space = match (self, end) {
                    (Self::AssertionEndpoint(..), PostingEnd::Forward) => {
                        Keyspace::AssertionForward
                    }
                    (Self::AssertionEndpoint(..), PostingEnd::Reverse) => {
                        Keyspace::AssertionReverse
                    }
                    (_, PostingEnd::Forward) => Keyspace::Forward,
                    (_, PostingEnd::Reverse) => Keyspace::Reverse,
                };
                let first = endpoint.map(|(id, _)| id);
                let first = first.as_slice().as_flattened();
                let second = endpoint
                    .and_then(|(_, predicate)| predicate)
                    .map(|id| id.raw().to_be_bytes());
                let second = second.as_slice().as_flattened();
                (
                    Key::new(scope, space, first, second),
                    first.len() + second.len(),
                )
            }
            Self::Predicate(predicate) => {
                let tag = predicate.map(|id| id.raw().to_be_bytes());
                single(scope, Keyspace::Predicate, tag.as_slice().as_flattened())
            }
            Self::EntityName(binding) | Self::EntityAlias(binding) => {
                let space = if matches!(self, Self::EntityName(_)) {
                    Keyspace::Name
                } else {
                    Keyspace::Alias
                };
                let first = binding.map(|(kind, _)| kind.raw().to_be_bytes());
                let second = binding.and_then(|(_, tag)| tag);
                (
                    Key::new(
                        scope,
                        space,
                        first.as_slice().as_flattened(),
                        second.as_slice().as_flattened(),
                    ),
                    first.as_slice().as_flattened().len() + second.as_slice().as_flattened().len(),
                )
            }
            Self::CitingMemory(entity) | Self::EntityOccurrence(entity) => {
                let space = if matches!(self, Self::CitingMemory(_)) {
                    Keyspace::Citation
                } else {
                    Keyspace::Occurrence
                };
                let entity = entity.map(EntityId::to_bytes);
                single(scope, space, entity.as_slice().as_flattened())
            }
            Self::RelationEvidence(memory) => {
                let memory = memory.map(MemoryId::to_be_bytes);
                single(
                    scope,
                    Keyspace::RelationEvidence,
                    memory.as_slice().as_flattened(),
                )
            }
            Self::Session(session) => {
                let session = session.map(|id| id.raw().to_be_bytes());
                single(scope, Keyspace::Session, session.as_slice().as_flattened())
            }
            Self::Time(axis) => single(scope, axis.keyspace(), &[]),
        }
    }
}

fn single(scope: RowScope, space: Keyspace, bytes: &[u8]) -> (Key, usize) {
    (Key::new(scope, space, bytes, &[]), bytes.len())
}

/// An index's physical fan-out in the pinned store.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PrefixCount {
    pub postings: u64,
    pub nonempty_children: u64,
}

/// The recorded image selected by the request and the applied head of its transaction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrefixPublication {
    pub selected: Option<RecordStamp>,
    pub applied: Option<RecordStamp>,
}

/// A physical prefix belongs to one read transaction, including across reclamation.
#[derive(Clone, Copy)]
pub struct PrefixPin<'pin> {
    transaction: &'pin ReadTransaction,
    scope: RowScope,
    publication: PrefixPublication,
}

impl PrefixPin<'_> {
    pub const fn scope(self) -> RowScope {
        self.scope
    }

    pub fn uses_transaction(self, transaction: &ReadTransaction) -> bool {
        std::ptr::eq(self.transaction, transaction)
    }

    pub const fn publication(self) -> PrefixPublication {
        self.publication
    }

    fn matches(self, other: Self) -> bool {
        std::ptr::eq(self.transaction, other.transaction)
            && self.scope == other.scope
            && self.publication == other.publication
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PhysicalPrefix {
    Storage(IndexKey),
    Materialized(IndexPrefix),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CountPopulation {
    RetainedCandidates,
    CurrentCandidates,
    CurrentCitingMembers,
    CurrentRelationEvidence,
    CurrentTimeStarts,
    PointProbes,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ObservedPrefixCount {
    Exact(PrefixCount),
    Partial {
        lower: PrefixCount,
        upper: Option<u64>,
        stop: CursorStop,
    },
}

/// Counts physical work. A candidate still needs version, custody and source admission.
#[derive(Clone, Copy)]
pub struct PrefixObservation<'pin> {
    pin: PrefixPin<'pin>,
    prefix: PhysicalPrefix,
    population: CountPopulation,
    count: ObservedPrefixCount,
}

impl<'pin> PrefixObservation<'pin> {
    pub const fn pin(self) -> PrefixPin<'pin> {
        self.pin
    }

    pub const fn prefix(self) -> PhysicalPrefix {
        self.prefix
    }

    pub const fn population(self) -> CountPopulation {
        self.population
    }

    pub fn count_for(
        self,
        pin: PrefixPin<'_>,
        prefix: PhysicalPrefix,
        population: CountPopulation,
    ) -> Option<ObservedPrefixCount> {
        (self.pin.matches(pin) && self.prefix == prefix && self.population == population)
            .then_some(self.count)
    }
}

/// Metered access to physical candidate ranges over a borrowed records transaction.
pub struct PrefixReader<'pin> {
    pin: PrefixPin<'pin>,
    versions: VersionRead<'pin>,
    postings: ClaimPostings,
}

impl<'pin> PrefixReader<'pin> {
    pub fn open(
        txn: &'pin ReadTransaction,
        scope: RowScope,
        cutoff: Option<u64>,
    ) -> Result<Self, VersionStoreError> {
        let versions = VersionRead::open(txn, scope, cutoff)?;
        let selected = versions.record();
        let applied = if cutoff.is_none() {
            selected
        } else {
            VersionRead::open(txn, scope, None)?.record()
        };
        Ok(Self {
            pin: PrefixPin {
                transaction: txn,
                scope,
                publication: PrefixPublication { selected, applied },
            },
            versions,
            postings: ClaimPostings::open(txn)?,
        })
    }

    pub fn for_scoped(
        read: &'pin crate::query_access::ScopedRead<'_>,
    ) -> Result<Self, VersionStoreError> {
        let txn = read.transaction();
        let view = read.coordinates();
        Ok(Self {
            pin: PrefixPin {
                transaction: txn,
                scope: view.scope(),
                publication: PrefixPublication {
                    selected: view.record(),
                    applied: view.applied(),
                },
            },
            versions: VersionRead::open_at(txn, view.scope(), view.recorded(), view.validity())?,
            postings: ClaimPostings::open(txn)?,
        })
    }

    pub const fn pin(&self) -> PrefixPin<'pin> {
        self.pin
    }

    pub fn observe(
        &self,
        key: IndexKey,
        grant: &mut dyn ReadWork,
    ) -> Result<PrefixObservation<'pin>, ScopedReadError> {
        let (population, count) = match key {
            IndexKey::Claim(_) | IndexKey::Entity(_) => (
                CountPopulation::PointProbes,
                observe_range(grant, Some(1), || Ok(std::iter::once(Ok(()))))?,
            ),
            IndexKey::AssertionRelations | IndexKey::AssertionEndpoint { .. } => {
                use crate::relation::AssertionEdgeEnd;
                let prefix = match key {
                    IndexKey::AssertionEndpoint {
                        end,
                        entity,
                        predicate,
                    } => {
                        let end = match end {
                            AssertionEdgeEnd::From => PostingEnd::Forward,
                            AssertionEdgeEnd::To => PostingEnd::Reverse,
                        };
                        IndexPrefix::AssertionEndpoint(end, Some((entity.to_bytes(), predicate)))
                    }
                    _ => IndexPrefix::AssertionEndpoint(PostingEnd::Forward, None),
                };
                grant.charge()?;
                let counts = IndexCounts {
                    scope: self.pin.scope,
                    record: self.pin.publication.applied,
                    counts: self.pin.transaction.open_table(COUNTS)?,
                };
                (
                    CountPopulation::RetainedCandidates,
                    ObservedPrefixCount::Exact(counts.count(prefix)?),
                )
            }
            IndexKey::Entities | IndexKey::Binding(_) => {
                let binding = match key {
                    IndexKey::Binding(binding) => Some(binding),
                    _ => None,
                };
                (
                    CountPopulation::RetainedCandidates,
                    observe_range(grant, None, || {
                        Ok(self.versions.entity_candidates(binding)?)
                    })?,
                )
            }
            _ => (
                CountPopulation::RetainedCandidates,
                observe_range(grant, None, || {
                    Ok(self.postings.prefix_keys(self.pin.scope, key)?)
                })?,
            ),
        };
        Ok(PrefixObservation {
            pin: self.pin,
            prefix: PhysicalPrefix::Storage(key),
            population,
            count,
        })
    }

    /// Materialized counts describe the current keyspace in this transaction.
    pub fn materialized(
        &self,
        prefix: IndexPrefix,
        grant: &mut dyn ReadWork,
    ) -> Result<Option<PrefixObservation<'pin>>, ScopedReadError> {
        let position = self.pin.publication;
        if position.applied.is_none() || position.applied != position.selected {
            return Ok(None);
        }
        grant.charge()?;
        let counts = IndexCounts {
            scope: self.pin.scope,
            record: position.applied,
            counts: self.pin.transaction.open_table(COUNTS)?,
        };
        Ok(Some(PrefixObservation {
            pin: self.pin,
            prefix: PhysicalPrefix::Materialized(prefix),
            population: match prefix {
                IndexPrefix::CitingMemory(_) => CountPopulation::CurrentCitingMembers,
                IndexPrefix::RelationEvidence(_) => CountPopulation::CurrentRelationEvidence,
                IndexPrefix::Time(_) => CountPopulation::CurrentTimeStarts,
                _ => CountPopulation::CurrentCandidates,
            },
            count: ObservedPrefixCount::Exact(counts.count(prefix)?),
        }))
    }
}

fn observe_range<Key: Eq, Rows: Iterator<Item = Result<Key, StorageError>>>(
    grant: &mut dyn ReadWork,
    upper: Option<u64>,
    open: impl FnOnce() -> Result<Rows, ScopedReadError>,
) -> Result<ObservedPrefixCount, ScopedReadError> {
    fn charged(
        grant: &mut dyn ReadWork,
        lower: PrefixCount,
        upper: Option<u64>,
    ) -> Result<Option<ObservedPrefixCount>, ScopedReadError> {
        match grant.charge() {
            Ok(()) => Ok(None),
            Err(ScopedReadError::Stopped(stop)) => {
                Ok(Some(ObservedPrefixCount::Partial { lower, upper, stop }))
            }
            Err(error) => Err(error),
        }
    }

    let mut count = PrefixCount::default();
    if let Some(stopped) = charged(grant, count, upper)? {
        return Ok(stopped);
    }
    let mut rows = open()?;
    let mut previous = None;
    loop {
        if let Some(stopped) = charged(grant, count, upper)? {
            return Ok(stopped);
        }
        let Some(row) = rows.next().transpose()? else {
            return Ok(ObservedPrefixCount::Exact(count));
        };
        count.postings += 1;
        if previous.as_ref() != Some(&row) {
            count.nonempty_children += 1;
        }
        previous = Some(row);
    }
}

/// An index count or upper bound at its own publication position.
/// Counts size work. Row admission and scan completion come from the reader.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PublishedCount<Position> {
    rows: u64,
    through: Position,
}

impl<Position: Copy + Ord> PublishedCount<Position> {
    pub const fn new(rows: u64, through: Position) -> Self {
        Self { rows, through }
    }

    pub const fn rows(self) -> u64 {
        self.rows
    }

    pub const fn through(self) -> Position {
        self.through
    }

    pub fn at(self, requested: Position) -> IndexEstimate<Position> {
        match self.through.cmp(&requested) {
            std::cmp::Ordering::Equal => IndexEstimate::Current(self),
            std::cmp::Ordering::Less => IndexEstimate::Lagging(self),
            std::cmp::Ordering::Greater => IndexEstimate::Ahead(self),
        }
    }
}

/// Coverage of a cardinality estimate relative to the requested snapshot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IndexEstimate<Position> {
    Unknown,
    Current(PublishedCount<Position>),
    Lagging(PublishedCount<Position>),
    Ahead(PublishedCount<Position>),
}

impl<Position: Copy + Ord> IndexEstimate<Position> {
    pub const fn current_rows(self) -> Option<u64> {
        match self {
            Self::Current(count) => Some(count.rows()),
            Self::Unknown | Self::Lagging(_) | Self::Ahead(_) => None,
        }
    }

    pub const fn through(self) -> Option<Position> {
        match self {
            Self::Unknown => None,
            Self::Current(count) | Self::Lagging(count) | Self::Ahead(count) => {
                Some(count.through())
            }
        }
    }

    pub const fn coverage(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Current(_) => "current",
            Self::Lagging(_) => "lagging",
            Self::Ahead(_) => "ahead",
        }
    }
}

/// Counts and the scoped logical publication position of the same read pin.
pub struct IndexCounts {
    scope: RowScope,
    record: Option<crate::RecordStamp>,
    counts: ReadOnlyTable<StoredKey, StoredCount>,
}

impl IndexCounts {
    pub fn open(txn: &ReadTransaction, scope: RowScope) -> Result<Self, VersionStoreError> {
        Ok(Self {
            scope,
            record: VersionRead::open(txn, scope, None)?.record(),
            counts: txn.open_table(COUNTS)?,
        })
    }

    pub const fn record(&self) -> Option<crate::RecordStamp> {
        self.record
    }

    pub fn count(&self, prefix: IndexPrefix) -> Result<PrefixCount, StorageError> {
        let (key, length) = prefix.key(self.scope);
        let (postings, nonempty_children) = self
            .counts
            .get(key.at(length))?
            .map_or((0, 0), |stored| stored.value());
        Ok(PrefixCount {
            postings,
            nonempty_children,
        })
    }

    /// Size a prefix seek at a record position using this pin's publication.
    pub fn estimate(
        &self,
        prefix: IndexPrefix,
        requested: crate::RecordStamp,
    ) -> Result<IndexEstimate<crate::RecordStamp>, StorageError> {
        let Some(through) = self.record else {
            return Ok(IndexEstimate::Unknown);
        };
        Ok(PublishedCount::new(self.count(prefix)?.postings, through).at(requested))
    }

    /// The physical count of starts in an ordered half-open key range.
    /// Interval overlap still requires checking the posting's end.
    pub fn time_starts(
        &self,
        axis: TimeIndex,
        from: Option<u64>,
        until: Option<u64>,
    ) -> Result<u64, StorageError> {
        let from = from.unwrap_or(u64::MIN);
        if until.is_some_and(|until| until <= from) {
            return Ok(0);
        }
        let upper = match until {
            Some(until) => self.time_rank(axis, until)?,
            None => self.count(IndexPrefix::Time(axis))?.postings,
        };
        upper
            .checked_sub(self.time_rank(axis, from)?)
            .ok_or_else(inconsistent)
    }

    fn time_rank(&self, axis: TimeIndex, until: u64) -> Result<u64, StorageError> {
        let bytes = until.to_be_bytes();
        let mut key = Key::new(self.scope, axis.keyspace(), &bytes, &[]);
        let mut count = 0u64;
        // Each earlier sibling is an entire disjoint radix bucket.
        for (index, byte) in bytes.into_iter().enumerate() {
            if byte == 0 {
                continue;
            }
            key.bytes[index] = 0;
            let low = key.at(index + 1);
            key.bytes[index] = byte - 1;
            let high = key.at(index + 1);
            for entry in self.counts.range(low..=high)? {
                count = count
                    .checked_add(entry?.1.value().0)
                    .ok_or_else(inconsistent)?;
            }
            key.bytes[index] = byte;
        }
        Ok(count)
    }
}

/// Big-endian signed time order shared by time postings and their counts.
pub const fn ordered_time(instant: i64) -> u64 {
    instant.cast_unsigned() ^ (1 << (u64::BITS - 1))
}

pub fn materialize(txn: &WriteTransaction) -> Result<(), TableError> {
    txn.open_table(COUNTS)?;
    Ok(())
}

pub fn require_layout(txn: &ReadTransaction) -> Result<(), TableError> {
    txn.open_table(COUNTS)?;
    Ok(())
}

pub fn purge(txn: &WriteTransaction, scope: RowScope) -> Result<(), redb::Error> {
    let bound = |byte| {
        (
            scope.namespace_id,
            scope.space_id_bytes,
            byte,
            byte,
            [byte; KEY_BYTES],
        )
    };
    for entry in txn
        .open_table(COUNTS)?
        .extract_if(bound(0)..=bound(u8::MAX), |_, _| true)?
    {
        entry?;
    }
    Ok(())
}

pub struct PrefixWriter<'txn> {
    counts: Table<'txn, StoredKey, StoredCount>,
}

impl<'txn> PrefixWriter<'txn> {
    pub fn open(txn: &'txn WriteTransaction) -> Result<Self, StorageError> {
        Ok(Self {
            counts: txn
                .open_table(COUNTS)
                .map_err(crate::snapshot::version_storage_error)?,
        })
    }

    /// Record a membership transition after the posting mutation reports success.
    pub fn change(
        &mut self,
        scope: RowScope,
        leaf: IndexPrefix,
        insert: bool,
    ) -> Result<(), StorageError> {
        let (key, length) = leaf.key(scope);
        let parent = match leaf {
            IndexPrefix::Endpoint(_, Some((_, Some(_))))
            | IndexPrefix::AssertionEndpoint(_, Some((_, Some(_)))) => size_of::<[u8; 16]>(),
            IndexPrefix::EntityName(Some((_, Some(_))))
            | IndexPrefix::EntityAlias(Some((_, Some(_)))) => size_of::<u32>(),
            _ => 0,
        };
        let child_changed = self.adjust(key.at(length), insert, false)?;
        if parent == 0 {
            self.adjust(key.at(0), insert, child_changed)?;
        } else {
            let parent_changed = self.adjust(key.at(parent), insert, child_changed)?;
            self.adjust(key.at(0), insert, parent_changed)?;
        }
        Ok(())
    }

    pub fn change_time(
        &mut self,
        scope: RowScope,
        axis: TimeIndex,
        start: u64,
        insert: bool,
    ) -> Result<(), StorageError> {
        let bytes = start.to_be_bytes();
        let key = Key::new(scope, axis.keyspace(), &bytes, &[]);
        let mut child_changed = false;
        for length in (0..=bytes.len()).rev() {
            child_changed = self.adjust(key.at(length), insert, child_changed)?;
        }
        Ok(())
    }

    fn adjust(
        &mut self,
        key: StoredKey,
        insert: bool,
        child_changed: bool,
    ) -> Result<bool, StorageError> {
        let (postings, children) = self.counts.get(key)?.map_or((0, 0), |row| row.value());
        let change = |value: u64| {
            if insert {
                value.checked_add(1)
            } else {
                value.checked_sub(1)
            }
            .ok_or_else(inconsistent)
        };
        let next = change(postings)?;
        let children = if child_changed {
            change(children)?
        } else {
            children
        };
        if next == 0 {
            if children != 0 {
                return Err(inconsistent());
            }
            self.counts.remove(key)?;
        } else {
            self.counts.insert(key, (next, children))?;
        }
        Ok((postings == 0) != (next == 0))
    }
}

fn inconsistent() -> StorageError {
    StorageError::Corrupted("posting prefix cardinality is inconsistent".into())
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts};
    use brain_core::time::{TimePoint, TimePrecision};
    use brain_core::{MemoryKind, NamespaceId, SpaceId, TrustTier};

    use super::*;
    use crate::tables::entity::{put_alias_binding, put_name_binding, ENTITY_BY_NAME_TAG_TABLE};
    use crate::tables::memory::{memories_said_between, MemoryMetadata, SaidAtKey};

    #[test]
    fn entity_and_time_prefix_estimates_match_the_pinned_entries() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let space = SpaceId::from([4; 16]);
        let scope = RowScope::new(NamespaceId(7), space);
        let sibling = RowScope::new(NamespaceId(8), space);
        let kind = EntityTypeId::from(3);
        let tag = [9; NAME_TAG_LEN];
        let publication = crate::RecordStamp::new(10, 1, 0);
        let names = IndexPrefix::EntityName(Some((kind, Some(tag))));
        let aliases = IndexPrefix::EntityAlias(Some((kind, Some(tag))));
        let write = db.write_txn().unwrap();
        crate::snapshot::publish_record(&write, scope, publication, 0).unwrap();
        {
            let mut bindings = write.open_table(ENTITY_BY_NAME_TAG_TABLE).unwrap();
            let key = (scope.namespace_id, scope.space_id_bytes, kind.raw(), tag);
            put_name_binding(&write, &mut bindings, key, [1; 16]).unwrap();
            put_name_binding(&write, &mut bindings, key, [2; 16]).unwrap();
            for id in [[1; 16], [2; 16], [2; 16]] {
                put_alias_binding(&write, (key.0, key.1, key.2, key.3, id)).unwrap();
            }
        }

        for (offset, at) in [i64::MIN, -1, 0, 0, 1, 255, 256, i64::MAX]
            .into_iter()
            .enumerate()
        {
            let row = timed_memory(scope, offset as u64, at);
            let key = SaidAtKey::of(&row).unwrap();
            key.put(&write).unwrap();
            key.put(&write).unwrap();
            let other = timed_memory(sibling, offset as u64, at);
            SaidAtKey::of(&other).unwrap().put(&write).unwrap();
        }
        write.commit().unwrap();

        let read = db.read_txn().unwrap();
        let counts = IndexCounts::open(&read, scope).unwrap();
        assert_eq!(counts.count(names).unwrap().postings, 1);
        assert_eq!(counts.count(aliases).unwrap().postings, 2);
        assert_eq!(
            counts.estimate(aliases, publication).unwrap(),
            IndexEstimate::Current(PublishedCount::new(2, publication))
        );
        let later = crate::RecordStamp::new(11, 2, 0);
        assert_eq!(
            counts.estimate(aliases, later).unwrap(),
            IndexEstimate::Lagging(PublishedCount::new(2, publication))
        );
        assert_eq!(
            IndexCounts::open(&read, sibling)
                .unwrap()
                .estimate(aliases, publication)
                .unwrap(),
            IndexEstimate::Unknown
        );
        assert_eq!(
            counts
                .count(IndexPrefix::EntityAlias(None))
                .unwrap()
                .nonempty_children,
            1
        );
        assert_eq!(
            IndexCounts::open(&read, sibling)
                .unwrap()
                .count(aliases)
                .unwrap()
                .postings,
            0
        );

        let write = db.write_txn().unwrap();
        SaidAtKey::of(&timed_memory(scope, 2, 0))
            .unwrap()
            .remove(&write)
            .unwrap();
        write.commit().unwrap();

        for (from, until, expected) in [
            (None, None, 8),
            (None, Some(i64::MIN), 0),
            (Some(-1), Some(0), 1),
            (Some(0), Some(1), 2),
            (Some(0), Some(0), 0),
            (Some(1), Some(0), 0),
            (Some(255), Some(256), 1),
            (Some(i64::MAX), None, 1),
        ] {
            let scan =
                memories_said_between(&read, scope, from, until, NonZeroUsize::new(8).unwrap())
                    .unwrap();
            assert!(scan.complete());
            assert_eq!(scan.memories().len(), expected);
            assert_eq!(
                counts
                    .time_starts(
                        TimeIndex::Said,
                        from.map(ordered_time),
                        until.map(ordered_time)
                    )
                    .unwrap(),
                expected as u64
            );
        }
        let current = db.read_txn().unwrap();
        let counts = IndexCounts::open(&current, scope).unwrap();
        assert_eq!(
            counts
                .time_starts(
                    TimeIndex::Said,
                    Some(ordered_time(0)),
                    Some(ordered_time(1))
                )
                .unwrap(),
            1
        );
    }

    fn timed_memory(scope: RowScope, slot: u64, at: i64) -> MemoryMetadata {
        let source = SourceContext::new(
            SourceContextParts {
                created_at: Some(
                    CreatedAt::new(
                        TimePoint::Instant(i128::from(at)),
                        TimePrecision::Nanos,
                        None,
                    )
                    .unwrap(),
                ),
                creator: None,
                submitter: None,
                audience: Vec::new(),
                source: None,
                attachments: Vec::new(),
                lang: None,
                region: None,
                segments: Vec::new(),
            },
            "",
        )
        .unwrap();
        MemoryMetadata::new_active(
            MemoryId::pack(scope.namespace_id, slot, 1),
            scope.namespace(),
            scope.space(),
            SessionId::NONE,
            slot,
            1,
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            1,
        )
        .with_said_at(Some(&source))
    }
}
