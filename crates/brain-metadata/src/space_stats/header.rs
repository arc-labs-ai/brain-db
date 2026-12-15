//! A space's index header and the budget that bounds its bitmaps.

use std::num::{NonZeroU32, NonZeroU64};

use super::image::{GraphCensus, MemoryCensus, StatsDelta, StatsFacet};

/// Bytes of an encoded [`SpaceStatsHeader`].
pub const HEADER_LEN: usize = 127;

pub const CHECKSUM_LEN: usize = 8;
const CHECKSUM_DOMAIN: &[u8] = b"brain.space_stats.row";
pub const JOURNAL_MAX_ENTRIES: u32 = 4_096;
pub const JOURNAL_MAX_BYTES: u32 = 4 * 1024 * 1024;

pub type StatsKey = (u32, [u8; 16], u8, u64, u32);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StatsBank {
    #[default]
    A,
    B,
}

impl StatsBank {
    pub const fn other(self) -> Self {
        match self {
            Self::A => Self::B,
            Self::B => Self::A,
        }
    }

    pub const fn flag(self) -> u8 {
        match self {
            Self::A => 0,
            Self::B => 0x80,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ControlState {
    #[default]
    Unavailable,
    Rebuilding {
        attempt: u64,
        next: u32,
        bytes: u32,
    },
    Ready {
        attempt: u64,
    },
}

/// Why a space's statistics could not be read or written.
#[derive(Debug, thiserror::Error)]
pub enum SpaceStatsError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb transaction error: {0}")]
    Transaction(#[from] redb::TransactionError),
    #[error("redb commit error: {0}")]
    Commit(#[from] redb::CommitError),
    /// The stored header fails its checksum or contains an invalid control state.
    #[error("space stats header is corrupt")]
    CorruptHeader,
    /// A stored member count is not 8 bytes.
    #[error("space stats cardinality row is corrupt")]
    CorruptCardinality,
    /// A stored bitmap container does not deserialize.
    #[error("space stats bitmap container is corrupt: {0}")]
    CorruptBitmap(#[source] std::io::Error),
    #[error("space stats journal row is corrupt")]
    CorruptJournal,
    #[error("space stats slot exceeds 48 bits: {0}")]
    SlotOutOfRange(u64),
    #[error(transparent)]
    IdentityChanged(#[from] super::image::IdentityChanged),
}

impl SpaceStatsError {
    /// Whether a stored index row is damaged. The index is derived from the
    /// memory rows, so such a failure is repaired by a rebuild.
    #[must_use]
    pub const fn is_corrupt_index(&self) -> bool {
        matches!(
            self,
            Self::CorruptHeader
                | Self::CorruptCardinality
                | Self::CorruptBitmap(_)
                | Self::CorruptJournal
        )
    }
}

impl From<SpaceStatsError> for brain_storage::recovery::MetadataSinkError {
    /// A redb failure may succeed on retry; a corrupt index or a row that
    /// changed identity will not.
    fn from(error: SpaceStatsError) -> Self {
        match error {
            SpaceStatsError::Storage(_)
            | SpaceStatsError::Table(_)
            | SpaceStatsError::Transaction(_)
            | SpaceStatsError::Commit(_) => Self::Transient(error.to_string()),
            SpaceStatsError::CorruptHeader
            | SpaceStatsError::CorruptCardinality
            | SpaceStatsError::CorruptBitmap(_)
            | SpaceStatsError::CorruptJournal
            | SpaceStatsError::SlotOutOfRange(_)
            | SpaceStatsError::IdentityChanged(_) => Self::Corruption(error.to_string()),
        }
    }
}

/// The per-space bound on facet allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatsBudget {
    max_bitmap_bytes: NonZeroU64,
    max_session_keys: NonZeroU32,
}

impl StatsBudget {
    /// 64 MiB of bitmap containers and tombstone rank rows, and 65 536
    /// distinct sessions per space.
    pub const PER_SPACE: Self = Self {
        max_bitmap_bytes: NonZeroU64::new(64 << 20).unwrap(),
        max_session_keys: NonZeroU32::new(1 << 16).unwrap(),
    };

    #[must_use]
    pub const fn new(max_bitmap_bytes: NonZeroU64, max_session_keys: NonZeroU32) -> Self {
        Self {
            max_bitmap_bytes,
            max_session_keys,
        }
    }

    #[must_use]
    pub const fn max_bitmap_bytes(&self) -> u64 {
        self.max_bitmap_bytes.get()
    }

    #[must_use]
    pub const fn max_session_keys(&self) -> u32 {
        self.max_session_keys.get()
    }
}

/// Availability, active bank and accounting for one space's bitmap index.
///
/// `bitmap_bytes` accounts for bitmap container and tombstone rank rows;
/// `session_keys` the number of sessions with at least one live memory
/// indexed. A saturated facet took an add the budget refused: it accepts no
/// further adds until the index is rebuilt, and reads of it are unindexed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpaceStatsHeader {
    state: ControlState,
    bank: StatsBank,
    saturated: u8,
    session_keys: u32,
    bitmap_bytes: u64,
    census: MemoryCensus,
    graph: GraphCensus,
    ranked_tombstones: u64,
    sessions: u64,
    memory_vectors: u64,
    entity_vectors: u64,
}

impl SpaceStatsHeader {
    pub fn ready(bank: StatsBank) -> Self {
        Self {
            state: ControlState::Ready { attempt: 0 },
            bank,
            ..Self::default()
        }
    }

    pub const fn memory_census(&self) -> MemoryCensus {
        self.census
    }

    pub fn apply_memory_transition(&mut self, delta: &StatsDelta) -> Result<(), SpaceStatsError> {
        self.census = delta.apply_census(self.census)?;
        Ok(())
    }

    pub const fn ranked_tombstones(&self) -> u64 {
        self.ranked_tombstones
    }

    pub fn set_ranked_tombstones(&mut self, count: u64) {
        self.ranked_tombstones = count;
    }

    pub const fn graph_census(&self) -> GraphCensus {
        self.graph
    }

    pub fn set_cardinality(&mut self, cardinality: super::ResidentCardinality) {
        match cardinality {
            super::ResidentCardinality::Sessions(count) => self.sessions = count,
            super::ResidentCardinality::MemoryVectors(count) => self.memory_vectors = count,
            super::ResidentCardinality::EntityVectors(count) => self.entity_vectors = count,
        }
    }

    pub const fn sessions(&self) -> u64 {
        self.sessions
    }

    pub const fn vector_bytes(&self) -> u64 {
        (self.memory_vectors + self.entity_vectors) * brain_storage::frames::VECTOR_BYTES as u64
    }

    pub fn apply_graph_transition(
        &mut self,
        before: GraphCensus,
        after: GraphCensus,
    ) -> Result<(), SpaceStatsError> {
        self.graph = self.graph.replace(before, after)?;
        Ok(())
    }

    /// Apply a control state to this bank's accounting.
    pub fn with_control(
        mut self,
        bank: StatsBank,
        state: ControlState,
    ) -> Result<Self, SpaceStatsError> {
        self.state = state;
        self.bank = bank;
        let valid = match state {
            ControlState::Unavailable => self.is_empty(),
            ControlState::Rebuilding {
                attempt,
                next,
                bytes,
            } => {
                attempt != 0
                    && next <= JOURNAL_MAX_ENTRIES
                    && bytes <= JOURNAL_MAX_BYTES
                    && (next == 0) == (bytes == 0)
            }
            ControlState::Ready { .. } => true,
        };
        if !valid {
            return Err(SpaceStatsError::CorruptHeader);
        }
        Ok(self)
    }

    pub const fn control(&self) -> (StatsBank, ControlState) {
        (self.bank, self.state)
    }

    pub const fn inactive_bank(&self) -> StatsBank {
        self.bank.other()
    }

    pub const fn ready_bank(&self) -> Option<StatsBank> {
        match self.state {
            ControlState::Ready { .. } => Some(self.bank),
            _ => None,
        }
    }

    #[must_use]
    pub const fn is_saturated(&self, facet: StatsFacet) -> bool {
        self.saturated & facet.bit() != 0
    }

    pub fn saturate(&mut self, facet: StatsFacet) {
        self.saturated |= facet.bit();
    }

    #[must_use]
    pub const fn session_keys(&self) -> u32 {
        self.session_keys
    }

    #[must_use]
    pub const fn bitmap_bytes(&self) -> u64 {
        self.bitmap_bytes
    }

    /// Whether `extra` more index bytes stay within `budget`.
    #[must_use]
    pub const fn admits_bytes(&self, budget: &StatsBudget, extra: u64) -> bool {
        match self.bitmap_bytes.checked_add(extra) {
            Some(total) => total <= budget.max_bitmap_bytes(),
            None => false,
        }
    }

    /// Whether one more session key stays within `budget`.
    #[must_use]
    pub const fn admits_session_key(&self, budget: &StatsBudget) -> bool {
        self.session_keys < budget.max_session_keys()
    }

    /// Apply an index row's size change: `before` and `after` are its row's
    /// accounted bytes, `0` for an absent row.
    pub fn resize(&mut self, before: u64, after: u64) {
        self.bitmap_bytes = self
            .bitmap_bytes
            .saturating_sub(before)
            .saturating_add(after);
    }

    pub fn add_session_key(&mut self) {
        self.session_keys = self.session_keys.saturating_add(1);
    }

    pub fn remove_session_key(&mut self) {
        self.session_keys = self.session_keys.saturating_sub(1);
    }

    /// Whether the header is the default unavailable control.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Bind the empty scope. Stored control rows use `Self::encode_for`.
    #[must_use]
    pub fn encode(&self) -> [u8; HEADER_LEN] {
        self.encode_for(&(0, [0; 16], 0xff, 0, 0))
    }

    /// Bind the empty scope. Stored control rows use `Self::decode_for`.
    pub fn decode(bytes: &[u8; HEADER_LEN]) -> Result<Self, SpaceStatsError> {
        Self::decode_for(&(0, [0; 16], 0xff, 0, 0), bytes)
    }

    pub fn encode_for(&self, key: &StatsKey) -> [u8; HEADER_LEN] {
        let mut out = [0u8; HEADER_LEN];
        let (bank, control) = self.control();
        let (state, attempt, next, bytes) = match control {
            ControlState::Unavailable => (0, 0, 0, 0),
            ControlState::Rebuilding {
                attempt,
                next,
                bytes,
            } => (1, attempt, next, bytes),
            ControlState::Ready { attempt } => (2, attempt, 0, 0),
        };
        out[0] = state;
        out[1] = bank.flag() >> 7;
        out[2..10].copy_from_slice(&attempt.to_be_bytes());
        out[10..14].copy_from_slice(&next.to_be_bytes());
        out[14..18].copy_from_slice(&bytes.to_be_bytes());
        out[18] = self.saturated;
        out[19..23].copy_from_slice(&self.session_keys.to_be_bytes());
        out[23..31].copy_from_slice(&self.bitmap_bytes.to_be_bytes());
        out[31..39].copy_from_slice(&self.census.rows.to_be_bytes());
        out[39..47].copy_from_slice(&self.census.records.to_be_bytes());
        out[47..55].copy_from_slice(&self.census.lexical.to_be_bytes());
        out[55..87].copy_from_slice(&self.graph.encode());
        out[87..95].copy_from_slice(&self.sessions.to_be_bytes());
        out[95..103].copy_from_slice(&self.memory_vectors.to_be_bytes());
        out[103..111].copy_from_slice(&self.entity_vectors.to_be_bytes());
        out[111..119].copy_from_slice(&self.ranked_tombstones.to_be_bytes());
        let (payload, digest) = out.split_at_mut(HEADER_LEN - CHECKSUM_LEN);
        digest.copy_from_slice(&row_checksum(key, payload));
        out
    }

    pub fn decode_for(key: &StatsKey, bytes: &[u8; HEADER_LEN]) -> Result<Self, SpaceStatsError> {
        let body = checked_payload(key, bytes).ok_or(SpaceStatsError::CorruptHeader)?;
        let bank = match body[1] {
            0 => StatsBank::A,
            1 => StatsBank::B,
            _ => return Err(SpaceStatsError::CorruptHeader),
        };
        let attempt = u64::from_be_bytes(body[2..10].try_into().unwrap());
        let next = u32::from_be_bytes(body[10..14].try_into().unwrap());
        let bytes = u32::from_be_bytes(body[14..18].try_into().unwrap());
        let saturated = body[18];
        let session_keys = u32::from_be_bytes(body[19..23].try_into().unwrap());
        let bitmap_bytes = u64::from_be_bytes(body[23..31].try_into().unwrap());
        let state = match body[0] {
            0 if attempt == 0 && next == 0 && bytes == 0 => ControlState::Unavailable,
            1 => ControlState::Rebuilding {
                attempt,
                next,
                bytes,
            },
            2 if next == 0 && bytes == 0 => ControlState::Ready { attempt },
            _ => return Err(SpaceStatsError::CorruptHeader),
        };
        if saturated & !StatsFacet::ALL.iter().fold(0, |all, f| all | f.bit()) != 0 {
            return Err(SpaceStatsError::CorruptHeader);
        }
        let ranked_tombstones = u64::from_be_bytes(body[111..119].try_into().unwrap());
        if ranked_tombstones > super::image::MAX_PACKED_SLOT + 1 {
            return Err(SpaceStatsError::CorruptHeader);
        }
        Self {
            ranked_tombstones,
            saturated,
            session_keys,
            bitmap_bytes,
            census: MemoryCensus {
                rows: u64::from_be_bytes(body[31..39].try_into().unwrap()),
                records: u64::from_be_bytes(body[39..47].try_into().unwrap()),
                lexical: u64::from_be_bytes(body[47..55].try_into().unwrap()),
            },
            graph: GraphCensus::decode(body[55..87].try_into().unwrap()),
            sessions: u64::from_be_bytes(body[87..95].try_into().unwrap()),
            memory_vectors: u64::from_be_bytes(body[95..103].try_into().unwrap()),
            entity_vectors: u64::from_be_bytes(body[103..111].try_into().unwrap()),
            ..Self::default()
        }
        .with_control(bank, state)
    }
}

pub fn checked_payload<'a>(key: &StatsKey, bytes: &'a [u8]) -> Option<&'a [u8]> {
    let (payload, digest) = bytes.split_at_checked(bytes.len().checked_sub(CHECKSUM_LEN)?)?;
    (row_checksum(key, payload) == digest).then_some(payload)
}

pub fn row_checksum(key: &StatsKey, body: &[u8]) -> [u8; CHECKSUM_LEN] {
    let (namespace, space, tag, dimension, container) = key;
    let mut hasher = blake3::Hasher::new();
    hasher.update(CHECKSUM_DOMAIN);
    hasher.update(&namespace.to_be_bytes());
    hasher.update(space);
    hasher.update(&[*tag]);
    hasher.update(&dimension.to_be_bytes());
    hasher.update(&container.to_be_bytes());
    hasher.update(body);
    hasher.finalize().as_bytes()[..CHECKSUM_LEN]
        .try_into()
        .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn populated() -> SpaceStatsHeader {
        let mut header = SpaceStatsHeader::ready(StatsBank::A);
        header.saturate(StatsFacet::Session);
        header.add_session_key();
        header.resize(0, 4_242);
        header
    }

    #[test]
    fn stats_availability_control_round_trips() {
        let header = populated();
        let decoded = SpaceStatsHeader::decode(&header.encode()).unwrap();
        assert_eq!(decoded, header);
        assert!(decoded.is_saturated(StatsFacet::Session));
        assert!(!decoded.is_saturated(StatsFacet::Kind));
        assert_eq!(decoded.session_keys(), 1);
        assert_eq!(decoded.bitmap_bytes(), 4_242);

        let rebuilding = SpaceStatsHeader {
            state: ControlState::Rebuilding {
                attempt: 8,
                next: 1,
                bytes: 28,
            },
            bank: StatsBank::B,
            ..SpaceStatsHeader::default()
        };
        assert_eq!(
            SpaceStatsHeader::decode(&rebuilding.encode()).unwrap(),
            rebuilding
        );
        assert_eq!(rebuilding.ready_bank(), None);
        let invalid = SpaceStatsHeader {
            state: ControlState::Rebuilding {
                attempt: 8,
                next: JOURNAL_MAX_ENTRIES + 1,
                bytes: 28,
            },
            ..rebuilding
        };
        assert!(matches!(
            SpaceStatsHeader::decode(&invalid.encode()),
            Err(SpaceStatsError::CorruptHeader)
        ));
    }

    #[test]
    fn stats_availability_control_validates_checksummed_fields() {
        use super::super::store::{decode_control, header_key};
        use crate::tables::scope::RowScope;

        let key = header_key(RowScope::from_bytes(1, [2; 16]));
        for (state, bank, attempt, next, bytes, valid) in [
            (1, 0, 1_u64, 0, 1, false),
            (1, 0, 1, 1, 0, false),
            (1, 0, 1, 1, JOURNAL_MAX_BYTES + 1, false),
            (1, 0, 0, 1, 1, false),
            (0, 0, 1, 0, 0, false),
            (0, 0, 0, 1, 0, false),
            (0, 0, 0, 0, 1, false),
            (0, 1, 0, 0, 0, false),
            (2, 0, 1, 1, 0, false),
            (2, 0, 1, 0, 1, false),
            (2, 2, 1, 0, 0, false),
            (3, 0, 0, 0, 0, false),
            (1, 0, 1, JOURNAL_MAX_ENTRIES, 1, true),
            (1, 0, 1, 1, JOURNAL_MAX_BYTES, true),
            (1, 0, 1, JOURNAL_MAX_ENTRIES, JOURNAL_MAX_BYTES, true),
        ] {
            let mut row = [0; HEADER_LEN];
            row[..2].copy_from_slice(&[state, bank]);
            row[2..10].copy_from_slice(&attempt.to_be_bytes());
            row[10..14].copy_from_slice(&next.to_be_bytes());
            row[14..18].copy_from_slice(&bytes.to_be_bytes());
            let (payload, digest) = row.split_at_mut(HEADER_LEN - CHECKSUM_LEN);
            digest.copy_from_slice(&row_checksum(&key, payload));
            let result = decode_control(&key, Some(&row));
            if valid {
                assert_eq!(
                    result.unwrap().unwrap().control(),
                    (
                        StatsBank::A,
                        ControlState::Rebuilding {
                            attempt,
                            next,
                            bytes
                        }
                    )
                );
            } else {
                assert!(
                    matches!(result, Err(SpaceStatsError::CorruptHeader)),
                    "accepted state={state}, bank={bank}, attempt={attempt}, next={next}, bytes={bytes}"
                );
            }
        }
    }

    #[test]
    fn stats_availability_control_refuses_bad_checksum() {
        let mut bytes = populated().encode();
        bytes[7] ^= 1;
        assert!(matches!(
            SpaceStatsHeader::decode(&bytes),
            Err(SpaceStatsError::CorruptHeader)
        ));
    }

    #[test]
    fn stats_availability_control_refuses_truncated_rows() {
        use super::super::store::{decode_control, header_key};

        use crate::tables::scope::RowScope;

        let key = header_key(RowScope::from_bytes(1, [2; 16]));
        let bytes = populated().encode_for(&key);
        assert!(matches!(
            decode_control(&key, Some(&bytes[..HEADER_LEN - 1])),
            Err(SpaceStatsError::CorruptHeader)
        ));
    }

    #[test]
    fn budget_bounds_bytes_and_session_keys() {
        let budget = StatsBudget::new(NonZeroU64::new(100).unwrap(), NonZeroU32::new(1).unwrap());
        let mut header = SpaceStatsHeader::default();
        assert!(header.admits_bytes(&budget, 100));
        assert!(!header.admits_bytes(&budget, 101));
        header.resize(0, 60);
        assert!(!header.admits_bytes(&budget, 41));
        assert!(!header.admits_bytes(&budget, u64::MAX));
        assert!(header.admits_session_key(&budget));
        header.add_session_key();
        assert!(!header.admits_session_key(&budget));
    }

    #[test]
    fn empty_header_is_default() {
        let mut header = SpaceStatsHeader::default();
        assert!(header.is_empty());
        header.resize(0, 1);
        assert!(!header.is_empty());
        header.resize(1, 0);
        assert!(header.is_empty());
    }
}
