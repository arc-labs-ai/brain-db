//! A space's index header and the budget that bounds its bitmaps.

use std::num::{NonZeroU32, NonZeroU64};

use super::image::StatsFacet;

/// Bytes of an encoded [`SpaceStatsHeader`].
pub const HEADER_LEN: usize = 22;

const HEADER_VERSION: u8 = 1;
const CHECKSUM_LEN: usize = 8;
const CHECKSUM_DOMAIN: &[u8] = b"brain.space_stats.header.v1";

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
    /// The stored header fails its checksum or names an unknown version.
    #[error("space stats header is corrupt")]
    CorruptHeader,
    /// A stored member count is not 8 bytes.
    #[error("space stats cardinality row is corrupt")]
    CorruptCardinality,
    /// A stored bitmap container does not deserialize.
    #[error("space stats bitmap container is corrupt: {0}")]
    CorruptBitmap(#[source] std::io::Error),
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
            Self::CorruptHeader | Self::CorruptCardinality | Self::CorruptBitmap(_)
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
            | SpaceStatsError::IdentityChanged(_) => Self::Corruption(error.to_string()),
        }
    }
}

/// The per-space bound on the bitmap index. Counts are never bounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatsBudget {
    max_bitmap_bytes: NonZeroU64,
    max_session_keys: NonZeroU32,
}

impl StatsBudget {
    /// 64 MiB of containers (about 6 bytes per live memory, so ~11 M memories
    /// with dense slots) and 65 536 distinct sessions per space.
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

/// The accounting row of one space's bitmap index.
///
/// `bitmap_bytes` is the key plus value bytes of every stored container row;
/// `session_keys` the number of sessions with at least one live memory
/// indexed. A saturated facet took an add the budget refused: it accepts no
/// further adds until the index is rebuilt, and reads of it are unindexed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpaceStatsHeader {
    saturated: u8,
    session_keys: u32,
    bitmap_bytes: u64,
}

impl SpaceStatsHeader {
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

    /// Whether `extra` more container bytes stay within `budget`.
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

    /// Apply a container's size change: `before` and `after` are its row's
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

    /// Whether the header holds nothing, so its row can be deleted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    #[must_use]
    pub fn encode(&self) -> [u8; HEADER_LEN] {
        let mut out = [0u8; HEADER_LEN];
        out[0] = HEADER_VERSION;
        out[1] = self.saturated;
        out[2..6].copy_from_slice(&self.session_keys.to_be_bytes());
        out[6..14].copy_from_slice(&self.bitmap_bytes.to_be_bytes());
        let checksum = checksum(&out[..HEADER_LEN - CHECKSUM_LEN]);
        out[HEADER_LEN - CHECKSUM_LEN..].copy_from_slice(&checksum);
        out
    }

    pub fn decode(bytes: &[u8; HEADER_LEN]) -> Result<Self, SpaceStatsError> {
        let (body, stored) = bytes.split_at(HEADER_LEN - CHECKSUM_LEN);
        if body[0] != HEADER_VERSION || checksum(body) != stored {
            return Err(SpaceStatsError::CorruptHeader);
        }
        let saturated = body[1];
        if saturated & !StatsFacet::ALL.iter().fold(0, |all, f| all | f.bit()) != 0 {
            return Err(SpaceStatsError::CorruptHeader);
        }
        let mut session_keys = [0u8; 4];
        session_keys.copy_from_slice(&body[2..6]);
        let mut bitmap_bytes = [0u8; 8];
        bitmap_bytes.copy_from_slice(&body[6..14]);
        Ok(Self {
            saturated,
            session_keys: u32::from_be_bytes(session_keys),
            bitmap_bytes: u64::from_be_bytes(bitmap_bytes),
        })
    }
}

fn checksum(body: &[u8]) -> [u8; CHECKSUM_LEN] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(CHECKSUM_DOMAIN);
    hasher.update(body);
    let mut out = [0u8; CHECKSUM_LEN];
    out.copy_from_slice(&hasher.finalize().as_bytes()[..CHECKSUM_LEN]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn populated() -> SpaceStatsHeader {
        let mut header = SpaceStatsHeader::default();
        header.saturate(StatsFacet::Session);
        header.add_session_key();
        header.resize(0, 4_242);
        header
    }

    #[test]
    fn header_round_trips() {
        let header = populated();
        let decoded = SpaceStatsHeader::decode(&header.encode()).unwrap();
        assert_eq!(decoded, header);
        assert!(decoded.is_saturated(StatsFacet::Session));
        assert!(!decoded.is_saturated(StatsFacet::Kind));
        assert_eq!(decoded.session_keys(), 1);
        assert_eq!(decoded.bitmap_bytes(), 4_242);
    }

    #[test]
    fn header_refuses_bad_checksum() {
        let mut bytes = populated().encode();
        bytes[7] ^= 1;
        assert!(matches!(
            SpaceStatsHeader::decode(&bytes),
            Err(SpaceStatsError::CorruptHeader)
        ));
    }

    #[test]
    fn header_refuses_unknown_version() {
        let mut bytes = populated().encode();
        bytes[0] = 2;
        assert!(matches!(
            SpaceStatsHeader::decode(&bytes),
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
