//! What a records row contributes to its space's statistics.

use redb::Value;

use super::header::{
    checked_payload, row_checksum, SpaceStatsError, StatsBank, StatsKey, CHECKSUM_LEN,
};
use super::lifecycle::LifecycleEntry;
use super::store::{CARDINALITY, HEADER, JOURNAL};
use crate::tables::{
    entity::EntityMetadata, memory::MemoryMetadata, relation::RelationMetadata, scope::RowScope,
    statement::StatementMetadata,
};

pub const MAX_PACKED_SLOT: u64 = 0x0000_ffff_ffff_ffff;

const NANOS_PER_DAY: u64 = 86_400 * 1_000_000_000;

/// One indexed facet of a space's memories. A live memory is a member of its
/// kind, its session and the UTC day it was created on; a tombstoned memory
/// awaiting reclamation is a member of [`Self::Tombstoned`] only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StatsDimension {
    Kind(u8),
    Session(u64),
    /// Days since the Unix epoch of the memory's `created_at`, UTC.
    Day(u32),
    Tombstoned,
}

impl StatsDimension {
    const KIND: u8 = 0;
    const SESSION: u8 = 1;
    const DAY: u8 = 2;
    const TOMBSTONED: u8 = 3;

    /// The day a `created_at` falls on.
    #[must_use]
    pub fn day_of(created_at_unix_nanos: u64) -> Self {
        let day = created_at_unix_nanos / NANOS_PER_DAY;
        Self::Day(u32::try_from(day).unwrap_or(u32::MAX))
    }

    /// The stored `(tag, key)` pair. Stable: it is part of the table keys.
    #[must_use]
    pub const fn encode(self) -> (u8, u64) {
        match self {
            Self::Kind(kind) => (Self::KIND, kind as u64),
            Self::Session(session) => (Self::SESSION, session),
            Self::Day(day) => (Self::DAY, day as u64),
            Self::Tombstoned => (Self::TOMBSTONED, 0),
        }
    }

    /// The dimension a stored `(tag, key)` pair names, `None` for a pair no
    /// dimension encodes to.
    #[must_use]
    pub fn decode(tag: u8, key: u64) -> Option<Self> {
        match tag {
            Self::KIND => u8::try_from(key).ok().map(Self::Kind),
            Self::SESSION => Some(Self::Session(key)),
            Self::DAY => u32::try_from(key).ok().map(Self::Day),
            Self::TOMBSTONED if key == 0 => Some(Self::Tombstoned),
            _ => None,
        }
    }

    /// The facet this dimension belongs to; saturation is per facet.
    #[must_use]
    pub const fn facet(self) -> StatsFacet {
        match self {
            Self::Kind(_) => StatsFacet::Kind,
            Self::Session(_) => StatsFacet::Session,
            Self::Day(_) => StatsFacet::Day,
            Self::Tombstoned => StatsFacet::Tombstoned,
        }
    }
}

const _: () = {
    let tags = [
        StatsDimension::KIND,
        StatsDimension::SESSION,
        StatsDimension::DAY,
        StatsDimension::TOMBSTONED,
    ];
    let mut index = 0;
    while index < tags.len() {
        let tag = tags[index];
        assert!(tag < 0x3E);
        let bank_b = StatsBank::B.flag();
        let flags = [0, CARDINALITY, bank_b, CARDINALITY | bank_b];
        let mut flag = 0;
        while flag < flags.len() {
            let row_tag = tag | flags[flag];
            assert!(row_tag != JOURNAL && row_tag != HEADER);
            flag += 1;
        }
        index += 1;
    }
};

/// A family of dimensions that saturates as a whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StatsFacet {
    Kind,
    Session,
    Day,
    Tombstoned,
    Restorable,
}

impl StatsFacet {
    pub const ALL: [Self; 5] = [
        Self::Kind,
        Self::Session,
        Self::Day,
        Self::Tombstoned,
        Self::Restorable,
    ];

    pub const fn bit(self) -> u8 {
        match self {
            Self::Kind => 1,
            Self::Session => 1 << 1,
            Self::Day => 1 << 2,
            Self::Tombstoned => 1 << 3,
            Self::Restorable => 1 << 4,
        }
    }
}

/// Logical totals contributed by active memory rows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryCensus {
    pub rows: u64,
    pub records: u64,
    pub lexical: u64,
}

impl MemoryCensus {
    pub fn replace(self, before: Self, after: Self) -> Result<Self, SpaceStatsError> {
        Ok(Self {
            rows: replace_total(self.rows, before.rows, after.rows)?,
            records: replace_total(self.records, before.records, after.records)?,
            lexical: replace_total(self.lexical, before.lexical, after.lexical)?,
        })
    }
}

/// Counts and logical row bytes contributed by live graph metadata.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GraphCensus {
    entities: u64,
    relations: u64,
    statements: u64,
    bytes: u64,
}

impl GraphCensus {
    pub fn entity(row: &EntityMetadata) -> Self {
        if row.is_tombstoned() || row.is_orphaned() || row.merged_into().is_some() {
            return Self::default();
        }
        Self {
            entities: 1,
            bytes: EntityMetadata::as_bytes(row).len() as u64,
            ..Self::default()
        }
    }

    pub fn relation(row: &RelationMetadata) -> Self {
        if !row.is_current() || row.is_tombstoned() {
            return Self::default();
        }
        Self {
            relations: 1,
            bytes: RelationMetadata::as_bytes(row).len() as u64,
            ..Self::default()
        }
    }

    pub fn statement(row: &StatementMetadata) -> Self {
        if !row.is_current() || !row.is_readable() {
            return Self::default();
        }
        Self {
            statements: 1,
            bytes: StatementMetadata::as_bytes(row).len() as u64,
            ..Self::default()
        }
    }

    pub const fn entities(self) -> u64 {
        self.entities
    }
    pub const fn relations(self) -> u64 {
        self.relations
    }
    pub const fn statements(self) -> u64 {
        self.statements
    }
    pub const fn bytes(self) -> u64 {
        self.bytes
    }

    pub fn replace(self, before: Self, after: Self) -> Result<Self, SpaceStatsError> {
        Ok(Self {
            entities: replace_total(self.entities, before.entities, after.entities)?,
            relations: replace_total(self.relations, before.relations, after.relations)?,
            statements: replace_total(self.statements, before.statements, after.statements)?,
            bytes: replace_total(self.bytes, before.bytes, after.bytes)?,
        })
    }

    pub fn encode(self) -> [u8; 32] {
        let mut bytes = [0; 32];
        bytes[..8].copy_from_slice(&self.entities.to_be_bytes());
        bytes[8..16].copy_from_slice(&self.relations.to_be_bytes());
        bytes[16..24].copy_from_slice(&self.statements.to_be_bytes());
        bytes[24..].copy_from_slice(&self.bytes.to_be_bytes());
        bytes
    }

    pub fn decode(bytes: &[u8; 32]) -> Self {
        Self {
            entities: u64::from_be_bytes(bytes[..8].try_into().unwrap()),
            relations: u64::from_be_bytes(bytes[8..16].try_into().unwrap()),
            statements: u64::from_be_bytes(bytes[16..24].try_into().unwrap()),
            bytes: u64::from_be_bytes(bytes[24..].try_into().unwrap()),
        }
    }
}

fn replace_total(old: u64, before: u64, after: u64) -> Result<u64, SpaceStatsError> {
    old.checked_sub(before)
        .and_then(|remaining| remaining.checked_add(after))
        .ok_or(SpaceStatsError::CorruptHeader)
}

/// The entries one memory row holds in its space's index: a slot and at most
/// three dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatsImage {
    scope: RowScope,
    slot: u64,
    memory_id: [u8; 16],
    entries: Entries,
    census: MemoryCensus,
    tombstone: Option<TombstoneContribution>,
    tombstoned_at: Option<u64>,
    lifecycle: Option<LifecycleEntry>,
}

/// A soft tombstone's ordered timestamp and immutable memory identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TombstoneContribution {
    pub timestamp: u64,
    pub id: [u8; 16],
}

/// At most three dimensions, inline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entries {
    items: [StatsDimension; 3],
    len: u8,
}

impl Entries {
    const fn one(dimension: StatsDimension) -> Self {
        Self {
            items: [dimension; 3],
            len: 1,
        }
    }

    const fn three(items: [StatsDimension; 3]) -> Self {
        Self { items, len: 3 }
    }

    const fn empty() -> Self {
        Self {
            items: [StatsDimension::Tombstoned; 3],
            len: 0,
        }
    }

    fn push(&mut self, dimension: StatsDimension) {
        self.items[usize::from(self.len)] = dimension;
        self.len += 1;
    }

    pub fn iter(&self) -> impl Iterator<Item = StatsDimension> + '_ {
        self.items[..usize::from(self.len)].iter().copied()
    }

    fn contains(&self, dimension: StatsDimension) -> bool {
        self.iter().any(|held| held == dimension)
    }

    fn without(&self, other: &Self) -> Self {
        let mut out = Self::empty();
        for dimension in self.iter().filter(|d| !other.contains(*d)) {
            out.push(dimension);
        }
        out
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// The point updates one row change makes: every entry of `removed` loses the
/// slot, every entry of `added` gains it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatsDelta {
    pub scope: RowScope,
    pub removed: Option<(u64, Entries)>,
    pub added: Option<(u64, Entries)>,
    before: MemoryCensus,
    after: MemoryCensus,
    slot: u64,
    tombstones: [Option<TombstoneContribution>; 2],
}

impl StatsDelta {
    pub fn tombstone_change(&self) -> Option<(u64, [Option<TombstoneContribution>; 2])> {
        (self.tombstones[0] != self.tombstones[1]).then_some((self.slot, self.tombstones))
    }

    pub fn apply_census(&self, census: MemoryCensus) -> Result<MemoryCensus, SpaceStatsError> {
        census.replace(self.before, self.after)
    }
}

/// A row change that would move a memory between spaces or slots: rows keep
/// both for their whole life, so the change is refused rather than indexed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a memory row change cannot move its scope or slot")]
pub struct IdentityChanged;

impl StatsImage {
    /// The entries `row` holds.
    #[must_use]
    pub fn of(row: &MemoryMetadata) -> Self {
        let entries = if row.is_active() {
            Entries::three([
                StatsDimension::Kind(row.kind),
                StatsDimension::Session(row.session_id),
                StatsDimension::day_of(row.ingested_at),
            ])
        } else {
            Entries::one(StatsDimension::Tombstoned)
        };
        let tombstone = row
            .tombstoned_at_unix_nanos
            .filter(|_| row.is_tombstoned() && !row.is_hard_forgotten())
            .map(|timestamp| TombstoneContribution {
                timestamp,
                id: row.memory_id_bytes,
            });
        Self {
            scope: RowScope::from_bytes(row.namespace_id, row.space_id_bytes),
            slot: row.slot_id,
            memory_id: row.memory_id_bytes,
            entries,
            tombstone,
            tombstoned_at: row.tombstoned_at_unix_nanos,
            lifecycle: LifecycleEntry::of(row, tombstone.is_some()),
            census: if row.is_active() {
                MemoryCensus {
                    rows: 1,
                    records: MemoryMetadata::as_bytes(row).len() as u64,
                    lexical: u64::from(row.text_size),
                }
            } else {
                MemoryCensus::default()
            },
        }
    }

    #[must_use]
    pub const fn scope(&self) -> RowScope {
        self.scope
    }

    #[must_use]
    pub const fn slot(&self) -> u64 {
        self.slot
    }

    #[must_use]
    pub const fn memory_id(&self) -> [u8; 16] {
        self.memory_id
    }

    pub const fn entries(&self) -> &Entries {
        &self.entries
    }

    pub const fn tombstoned_at(&self) -> Option<u64> {
        self.tombstoned_at
    }

    pub const fn lifecycle(&self) -> Option<LifecycleEntry> {
        self.lifecycle
    }

    /// The point updates that take a space's index from holding `before` to
    /// holding `after`. `None` is a row that does not exist on that side.
    pub fn diff(
        before: Option<&Self>,
        after: Option<&Self>,
    ) -> Result<Option<StatsDelta>, IdentityChanged> {
        match (before, after) {
            (None, None) => Ok(None),
            (Some(gone), None) => Ok(Some(StatsDelta {
                scope: gone.scope,
                removed: Some((gone.slot, gone.entries)),
                added: None,
                before: gone.census,
                after: MemoryCensus::default(),
                slot: gone.slot,
                tombstones: [gone.tombstone, None],
            })),
            (None, Some(new)) => Ok(Some(StatsDelta {
                scope: new.scope,
                removed: None,
                added: Some((new.slot, new.entries)),
                before: MemoryCensus::default(),
                after: new.census,
                slot: new.slot,
                tombstones: [None, new.tombstone],
            })),
            (Some(old), Some(new)) => {
                if old.scope != new.scope || old.slot != new.slot {
                    return Err(IdentityChanged);
                }
                let removed = old.entries.without(&new.entries);
                let added = new.entries.without(&old.entries);
                if removed.is_empty()
                    && added.is_empty()
                    && old.census == new.census
                    && old.tombstone == new.tombstone
                {
                    return Ok(None);
                }
                Ok(Some(StatsDelta {
                    scope: new.scope,
                    removed: (!removed.is_empty()).then_some((old.slot, removed)),
                    added: (!added.is_empty()).then_some((new.slot, added)),
                    before: old.census,
                    after: new.census,
                    slot: new.slot,
                    tombstones: [old.tombstone, new.tombstone],
                }))
            }
        }
    }
}

/// The two record images carried by one rebuild journal entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(
    dead_code,
    reason = "journal rows are consumed by the rebuild candidate"
)]
pub struct JournalEntry {
    before: Option<StatsImage>,
    after: Option<StatsImage>,
}

#[allow(
    dead_code,
    reason = "journal rows are consumed by the rebuild candidate"
)]
impl JournalEntry {
    pub fn new(
        before: Option<StatsImage>,
        after: Option<StatsImage>,
    ) -> Result<Self, SpaceStatsError> {
        StatsImage::diff(before.as_ref(), after.as_ref())?;
        if before.is_none() && after.is_none() {
            return Err(SpaceStatsError::CorruptJournal);
        }
        for image in before.iter().chain(after.iter()) {
            if image.slot > MAX_PACKED_SLOT {
                return Err(SpaceStatsError::SlotOutOfRange(image.slot));
            }
        }
        // The journal replays bitmap banks. Lifecycle changes commit with the records.
        let bitmap_image = |mut image: StatsImage| {
            image.lifecycle = None;
            image.tombstoned_at = None;
            image.memory_id = [0; 16];
            image
        };
        Ok(Self {
            before: before.map(bitmap_image),
            after: after.map(bitmap_image),
        })
    }

    pub const fn images(self) -> (Option<StatsImage>, Option<StatsImage>) {
        (self.before, self.after)
    }

    const MAX_ENCODED_BYTES: usize = 2 * (1 + 8 + 1 + 3 * 9 + 16 + 1 + 24) + CHECKSUM_LEN;

    pub fn encode(&self, key: &StatsKey) -> Result<Vec<u8>, SpaceStatsError> {
        let scope = Self::scope_for_key(key)?;
        // Each present image carries its slot, facet entries and byte totals.
        let mut bytes = Vec::with_capacity(Self::MAX_ENCODED_BYTES);
        for image in [self.before, self.after] {
            match image {
                None => bytes.push(0),
                Some(image) => {
                    if image.scope != scope {
                        return Err(SpaceStatsError::CorruptJournal);
                    }
                    bytes.push(1);
                    bytes.extend_from_slice(&image.slot.to_be_bytes());
                    bytes.push(image.entries.len);
                    for dimension in image.entries.iter() {
                        let (tag, key) = dimension.encode();
                        bytes.push(tag);
                        bytes.extend_from_slice(&key.to_be_bytes());
                    }
                    bytes.extend_from_slice(&image.census.records.to_be_bytes());
                    bytes.extend_from_slice(&image.census.lexical.to_be_bytes());
                    bytes.push(u8::from(image.tombstone.is_some()));
                    if let Some(tombstone) = image.tombstone {
                        bytes.extend_from_slice(&tombstone.timestamp.to_be_bytes());
                        bytes.extend_from_slice(&tombstone.id);
                    }
                }
            }
        }
        let checksum = row_checksum(key, &bytes);
        bytes.extend_from_slice(&checksum);
        Ok(bytes)
    }

    pub fn decode(key: &StatsKey, bytes: &[u8]) -> Result<Self, SpaceStatsError> {
        let scope = Self::scope_for_key(key)?;
        if bytes.len() > Self::MAX_ENCODED_BYTES {
            return Err(SpaceStatsError::CorruptJournal);
        }
        let mut bytes = checked_payload(key, bytes).ok_or(SpaceStatsError::CorruptJournal)?;
        let before = Self::read_image(scope, &mut bytes).ok_or(SpaceStatsError::CorruptJournal)?;
        let after = Self::read_image(scope, &mut bytes).ok_or(SpaceStatsError::CorruptJournal)?;
        if !bytes.is_empty() {
            return Err(SpaceStatsError::CorruptJournal);
        }
        Self::new(before, after).map_err(|_| SpaceStatsError::CorruptJournal)
    }

    fn scope_for_key(key: &StatsKey) -> Result<RowScope, SpaceStatsError> {
        let &(namespace, space, tag, attempt, seq) = key;
        if tag != JOURNAL || attempt == 0 || seq >= super::header::JOURNAL_MAX_ENTRIES {
            return Err(SpaceStatsError::CorruptJournal);
        }
        Ok(RowScope::from_bytes(namespace, space))
    }

    fn read_image(scope: RowScope, bytes: &mut &[u8]) -> Option<Option<StatsImage>> {
        let (presence, tail) = bytes.split_first()?;
        *bytes = tail;
        match presence {
            0 => return Some(None),
            1 => {}
            _ => return None,
        }
        let (slot, tail) = bytes.split_first_chunk::<8>()?;
        let slot = u64::from_be_bytes(*slot);
        if slot > MAX_PACKED_SLOT {
            return None;
        }
        let (&len, tail) = tail.split_first()?;
        let expected_tags: &[u8] = match len {
            1 => &[StatsDimension::TOMBSTONED],
            3 => &[
                StatsDimension::KIND,
                StatsDimension::SESSION,
                StatsDimension::DAY,
            ],
            _ => return None,
        };
        *bytes = tail;
        let mut entries = Entries::empty();
        for &expected in expected_tags {
            let (dimension, tail) = bytes.split_first_chunk::<9>()?;
            let [tag, key @ ..] = *dimension;
            if tag != expected {
                return None;
            }
            entries.push(StatsDimension::decode(tag, u64::from_be_bytes(key))?);
            *bytes = tail;
        }
        if len == 1 {
            entries = Entries::one(StatsDimension::Tombstoned);
        }
        let (records, tail) = bytes.split_first_chunk::<8>()?;
        let (lexical, tail) = tail.split_first_chunk::<8>()?;
        let records = u64::from_be_bytes(*records);
        let lexical = u64::from_be_bytes(*lexical);
        let rows = u64::from(len == 3);
        if (rows == 0 && (records != 0 || lexical != 0)) || (rows == 1 && records == 0) {
            return None;
        }
        let (&presence, tail) = tail.split_first()?;
        let (tombstone, tail) = match presence {
            0 => (None, tail),
            1 if rows == 0 => {
                let (timestamp, tail) = tail.split_first_chunk::<8>()?;
                let (id, tail) = tail.split_first_chunk::<16>()?;
                (
                    Some(TombstoneContribution {
                        timestamp: u64::from_be_bytes(*timestamp),
                        id: *id,
                    }),
                    tail,
                )
            }
            _ => return None,
        };
        *bytes = tail;
        Some(Some(StatsImage {
            scope,
            slot,
            memory_id: [0; 16],
            entries,
            tombstone,
            tombstoned_at: None,
            lifecycle: None,
            census: MemoryCensus {
                rows,
                records,
                lexical,
            },
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(kind: u8, session: u64, created: u64, active: bool) -> MemoryMetadata {
        crate::space_stats::fixtures::row(21, kind, session, created, active)
    }

    #[test]
    fn stats_availability_journal_round_trip_binds_attempt_and_sequence() {
        let live = StatsImage::of(&row(1, 9, 5, true));
        let gone = StatsImage::of(&row(1, 9, 5, false));
        for (before, after) in [
            (None, Some(live)),
            (Some(live), Some(gone)),
            (Some(gone), None),
        ] {
            let entry = JournalEntry::new(before, after).unwrap();
            let key = super::super::store::journal_key(live.scope(), 9, 0);
            let bytes = entry.encode(&key).unwrap();
            assert_eq!(
                JournalEntry::decode(&key, &bytes).unwrap().images(),
                entry.images()
            );
            let other = super::super::store::journal_key(live.scope(), 9, 1);
            assert!(matches!(
                JournalEntry::decode(&other, &bytes),
                Err(SpaceStatsError::CorruptJournal)
            ));
        }
    }

    #[test]
    fn stats_availability_journal_refuses_invalid_checksummed_images() {
        use super::super::header::JOURNAL_MAX_ENTRIES;
        use super::super::store::journal_key;

        let scope = StatsImage::of(&row(1, 9, 5, true)).scope();
        let key = journal_key(scope, 9, 0);
        let live = [
            StatsDimension::Kind(1),
            StatsDimension::Session(9),
            StatsDimension::Day(0),
        ];
        let check = |key: StatsKey,
                     presence: u8,
                     slot: u64,
                     facets: &[StatsDimension],
                     trailing: &[u8]| {
            let mut payload = vec![presence];
            payload.extend_from_slice(&slot.to_be_bytes());
            payload.push(u8::try_from(facets.len()).unwrap());
            for facet in facets {
                let (tag, value) = facet.encode();
                payload.push(tag);
                payload.extend_from_slice(&value.to_be_bytes());
            }
            payload.push(0); // no after image
            payload.extend_from_slice(trailing);
            let checksum = row_checksum(&key, &payload);
            payload.extend_from_slice(&checksum);
            assert!(
                matches!(JournalEntry::decode(&key, &payload), Err(SpaceStatsError::CorruptJournal)),
                "accepted key={key:?}, presence={presence}, slot={slot}, facets={facets:?}, trailing={trailing:?}"
            );
        };
        check(key, 1, 21, &[live[1], live[0], live[2]], &[]);
        check(
            key,
            1,
            21,
            &[live[0], live[1], StatsDimension::Tombstoned],
            &[],
        );
        check(key, 1, 21, &live[..2], &[]);
        check(
            key,
            1,
            21,
            &[live[0], live[1], live[2], StatsDimension::Tombstoned],
            &[],
        );
        check(key, 2, 21, &live, &[]);
        check(key, 1, 21, &live, &[0]);
        check(key, 1, MAX_PACKED_SLOT + 1, &live, &[]);
        check(
            journal_key(scope, 9, JOURNAL_MAX_ENTRIES),
            1,
            21,
            &live,
            &[],
        );
        check(journal_key(scope, 0, 0), 1, 21, &live, &[]);
    }

    #[test]
    fn live_row_holds_kind_session_and_day() {
        let image = StatsImage::of(&row(2, 9, 3 * NANOS_PER_DAY + 5, true));
        let held: Vec<_> = image.entries().iter().collect();
        assert_eq!(
            held,
            [
                StatsDimension::Kind(2),
                StatsDimension::Session(9),
                StatsDimension::Day(3)
            ]
        );
        assert_eq!(image.slot(), 21);
    }

    #[test]
    fn tombstoned_row_holds_only_tombstoned() {
        let image = StatsImage::of(&row(2, 9, 5, false));
        let held: Vec<_> = image.entries().iter().collect();
        assert_eq!(held, [StatsDimension::Tombstoned]);
    }

    #[test]
    fn forget_moves_every_live_entry_to_tombstoned() {
        let live = StatsImage::of(&row(1, 9, 5, true));
        let gone = StatsImage::of(&row(1, 9, 5, false));
        let delta = StatsImage::diff(Some(&live), Some(&gone)).unwrap().unwrap();
        assert_eq!(delta.removed.unwrap().1.iter().count(), 3);
        let added: Vec<_> = delta.added.unwrap().1.iter().collect();
        assert_eq!(added, [StatsDimension::Tombstoned]);
    }

    #[test]
    fn session_change_moves_only_the_session_entry() {
        let before = StatsImage::of(&row(1, 9, 5, true));
        let after = StatsImage::of(&row(1, 10, 5, true));
        let delta = StatsImage::diff(Some(&before), Some(&after))
            .unwrap()
            .unwrap();
        let removed: Vec<_> = delta.removed.unwrap().1.iter().collect();
        let added: Vec<_> = delta.added.unwrap().1.iter().collect();
        assert_eq!(removed, [StatsDimension::Session(9)]);
        assert_eq!(added, [StatsDimension::Session(10)]);
    }

    #[test]
    fn unchanged_facets_produce_no_delta() {
        let image = StatsImage::of(&row(1, 9, 5, true));
        assert_eq!(StatsImage::diff(Some(&image), Some(&image)), Ok(None));
    }

    #[test]
    fn a_row_cannot_change_slot() {
        let before = StatsImage::of(&row(1, 9, 5, true));
        let mut moved = row(1, 9, 5, true);
        moved.slot_id = 22;
        let after = StatsImage::of(&moved);
        assert_eq!(
            StatsImage::diff(Some(&before), Some(&after)),
            Err(IdentityChanged)
        );
    }

    #[test]
    fn dimension_encoding_round_trips() {
        for dimension in [
            StatsDimension::Kind(255),
            StatsDimension::Session(u64::MAX),
            StatsDimension::Day(19_000),
            StatsDimension::Tombstoned,
        ] {
            let (tag, key) = dimension.encode();
            assert_eq!(StatsDimension::decode(tag, key), Some(dimension));
        }
        assert_eq!(StatsDimension::decode(9, 0), None);
        assert_eq!(StatsDimension::decode(3, 1), None);
    }
}
