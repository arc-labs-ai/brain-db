//! What one memory row contributes to its space's statistics.

use crate::tables::memory::MemoryMetadata;
use crate::tables::scope::RowScope;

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

/// A family of dimensions that saturates as a whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StatsFacet {
    Kind,
    Session,
    Day,
    Tombstoned,
}

impl StatsFacet {
    pub const ALL: [Self; 4] = [Self::Kind, Self::Session, Self::Day, Self::Tombstoned];

    pub const fn bit(self) -> u8 {
        match self {
            Self::Kind => 1,
            Self::Session => 1 << 1,
            Self::Day => 1 << 2,
            Self::Tombstoned => 1 << 3,
        }
    }
}

/// The entries one memory row holds in its space's index: a slot and at most
/// three dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatsImage {
    scope: RowScope,
    slot: u64,
    entries: Entries,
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
                StatsDimension::day_of(row.created_at_unix_nanos),
            ])
        } else {
            Entries::one(StatsDimension::Tombstoned)
        };
        Self {
            scope: RowScope::from_bytes(row.namespace_id, row.space_id_bytes),
            slot: row.slot_id,
            entries,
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
    pub const fn entries(&self) -> &Entries {
        &self.entries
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
            })),
            (None, Some(new)) => Ok(Some(StatsDelta {
                scope: new.scope,
                removed: None,
                added: Some((new.slot, new.entries)),
            })),
            (Some(old), Some(new)) => {
                if old.scope != new.scope || old.slot != new.slot {
                    return Err(IdentityChanged);
                }
                let removed = old.entries.without(&new.entries);
                let added = new.entries.without(&old.entries);
                if removed.is_empty() && added.is_empty() {
                    return Ok(None);
                }
                Ok(Some(StatsDelta {
                    scope: new.scope,
                    removed: (!removed.is_empty()).then_some((old.slot, removed)),
                    added: (!added.is_empty()).then_some((new.slot, added)),
                }))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(kind: u8, session: u64, created: u64, active: bool) -> MemoryMetadata {
        crate::space_stats::fixtures::row(21, kind, session, created, active)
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
