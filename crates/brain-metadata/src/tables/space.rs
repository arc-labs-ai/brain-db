//! `spaces` table: per-space registry metadata.
//!
//! Keyed by `(namespace_id, space_id)` so each namespace's spaces form a
//! contiguous keyspace — one range scan over the 4-byte namespace prefix
//! lists every space a namespace owns. The row carries the load-bearing
//! provenance fields (created/last-active timestamps) plus denormalized
//! display counts reconciled by a maintenance worker, and records the space's
//! activity state.

use brain_protocol::ExtractionMode;
use redb::TableDefinition;

/// The `spaces` registry table. Key is the 20-byte
/// `[namespace_id (4, BE) | space_id (16)]` composite; value is
/// [`SpaceMetadata`]. The leading namespace bytes make each namespace's
/// spaces a contiguous, range-scannable keyspace.
pub const SPACES_TABLE: TableDefinition<'static, [u8; 20], SpaceMetadata> =
    TableDefinition::new("spaces");

/// Build the 20-byte `(namespace_id, space_id)` registry key.
#[must_use]
pub fn space_key(namespace_id: u32, space_id: [u8; 16]) -> [u8; 20] {
    let mut k = [0u8; 20];
    k[0..4].copy_from_slice(&namespace_id.to_be_bytes());
    k[4..20].copy_from_slice(&space_id);
    k
}

/// Inclusive `(start, end)` key bounds for a range scan over every space
/// owned by `namespace_id`.
#[must_use]
pub fn space_range_bounds(namespace_id: u32) -> ([u8; 20], [u8; 20]) {
    (
        space_key(namespace_id, [0x00; 16]),
        space_key(namespace_id, [0xFF; 16]),
    )
}

/// The serving and residency state of a space.
#[repr(u8)]
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceActivity {
    /// The space serves reads and writes.
    Active = 0,
    /// The space is resident but serves neither reads nor writes.
    Inactive = 1,
    /// The space is not resident.
    Offloaded = 2,
}

impl SpaceActivity {
    /// Returns whether this state can change directly to `next`.
    ///
    /// It permits `Active` to remain `Active` or become `Inactive`,
    /// `Inactive` to remain `Inactive`, become `Active`, or become
    /// `Offloaded`, and `Offloaded` to remain `Offloaded` or become
    /// `Inactive`.
    ///
    /// A serving space is deactivated before it can be offloaded, and an
    /// offloaded space is made resident before it can serve.
    #[must_use]
    pub const fn can_transition_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (Self::Active, Self::Active)
                | (Self::Active, Self::Inactive)
                | (Self::Inactive, Self::Active)
                | (Self::Inactive, Self::Inactive)
                | (Self::Inactive, Self::Offloaded)
                | (Self::Offloaded, Self::Inactive)
                | (Self::Offloaded, Self::Offloaded)
        )
    }
}

mod archive {
    use super::ExtractionMode;

    #[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
    #[rkyv(remote = ExtractionMode)]
    pub enum ExtractionModeDef {
        Enabled,
        Disabled,
    }

    impl From<ExtractionModeDef> for ExtractionMode {
        fn from(mode: ExtractionModeDef) -> Self {
            match mode {
                ExtractionModeDef::Enabled => Self::Enabled,
                ExtractionModeDef::Disabled => Self::Disabled,
            }
        }
    }
}

/// Per-space registry row. The `(namespace_id, space_id)` scope lives in
/// the table key, not the value.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct SpaceMetadata {
    /// Human-readable structured space string the wire selector carried
    /// (e.g. `"support-bot:user123"`). The 16-byte storage `space_id` is
    /// a non-invertible `UUIDv5` of this string, so the registry is the
    /// only place the original string survives — `SPACE_LIST` surfaces it
    /// verbatim. Empty when a space was first seen without a string
    /// (a raw key-bound space).
    pub space_string: String,
    pub created_at_unix_nanos: u64,
    pub last_active_unix_nanos: u64,
    /// Live (non-tombstoned) memory rows held by this space.
    pub memory_count: u64,
    /// Tombstoned rows not yet reclaimed. They remain stored and scanned,
    /// so the space's scan cost is `memory_count + tombstone_count`.
    pub tombstone_count: u64,
    /// Denormalized session count; display-only. Incremented on session
    /// create and decremented on session delete. No worker reconciles
    /// it.
    pub session_count: u32,
    /// Opaque caller-supplied metadata blob (quota hints, labels).
    /// `None` for zero-ceremony implicit creates.
    pub metadata: Option<Vec<u8>>,
    /// Whether the space serves reads and writes and whether it is resident.
    pub activity: SpaceActivity,
    /// Extraction setting selected at creation.
    #[rkyv(with = archive::ExtractionModeDef)]
    pub extraction: ExtractionMode,
}

impl SpaceMetadata {
    #[must_use]
    pub fn new(
        created_at_unix_nanos: u64,
        space_string: String,
        metadata: Option<Vec<u8>>,
    ) -> Self {
        Self {
            space_string,
            created_at_unix_nanos,
            last_active_unix_nanos: created_at_unix_nanos,
            memory_count: 0,
            tombstone_count: 0,
            session_count: 0,
            metadata,
            activity: SpaceActivity::Active,
            extraction: ExtractionMode::Enabled,
        }
    }

    #[must_use]
    pub fn with_extraction(mut self, extraction: ExtractionMode) -> Self {
        self.extraction = extraction;
        self
    }

    /// Rows a scan of this space must walk: live rows plus tombstones that
    /// reclamation has not yet removed.
    #[must_use]
    pub fn rows_scanned(&self) -> u64 {
        self.memory_count.saturating_add(self.tombstone_count)
    }
}

impl redb::Value for SpaceMetadata {
    type SelfType<'a> = SpaceMetadata;
    type AsBytes<'a> = Vec<u8>;

    fn fixed_width() -> Option<usize> {
        None
    }

    fn from_bytes<'a>(data: &'a [u8]) -> Self::SelfType<'a>
    where
        Self: 'a,
    {
        let mut buf = rkyv::util::AlignedVec::<16>::with_capacity(data.len());
        buf.extend_from_slice(data);
        rkyv::from_bytes::<SpaceMetadata, rkyv::rancor::Error>(&buf)
            .expect("SpaceMetadata bytes failed rkyv validation; redb file is corrupt")
    }

    fn as_bytes<'a, 'b: 'a>(value: &'a Self::SelfType<'b>) -> Self::AsBytes<'a>
    where
        Self: 'a,
        Self: 'b,
    {
        rkyv::to_bytes::<rkyv::rancor::Error>(value)
            .expect("SpaceMetadata is rkyv-serializable")
            .into_vec()
    }

    fn type_name() -> redb::TypeName {
        redb::TypeName::new("brain_metadata::SpaceMetadata")
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use redb::{Database, ReadableDatabase, ReadableTable};

    fn fresh_db(dir: &tempfile::TempDir) -> Database {
        Database::create(dir.path().join("test.redb")).expect("create redb")
    }

    #[test]
    fn insert_and_get_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let key = space_key(7, [0x42; 16]);
        let mut m =
            SpaceMetadata::new(1_700_000_000_000_000_000, "s:1".into(), Some(vec![1, 2, 3]));
        m.memory_count = 2;
        m.tombstone_count = 3;
        m.activity = SpaceActivity::Offloaded;

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(SPACES_TABLE).unwrap();
            t.insert(&key, &m).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(SPACES_TABLE).unwrap();
        let got = t.get(&key).unwrap().unwrap().value();
        assert_eq!(got, m);
        assert_eq!(got.activity, SpaceActivity::Offloaded);
    }

    #[test]
    fn space_metadata_round_trips_extraction_mode() {
        use redb::Value;

        let row = SpaceMetadata::new(1, "s:1".into(), None);
        assert_eq!(row.extraction, ExtractionMode::Enabled);
        let row = row.with_extraction(ExtractionMode::Disabled);
        let restored = SpaceMetadata::from_bytes(&SpaceMetadata::as_bytes(&row));
        assert_eq!(restored.extraction, ExtractionMode::Disabled);
        assert_eq!(restored, row);
    }

    #[test]
    fn new_space_is_active() {
        let m = SpaceMetadata::new(1, "s:1".into(), None);
        assert_eq!(m.activity, SpaceActivity::Active);
        assert_eq!(m.memory_count, 0);
        assert_eq!(m.tombstone_count, 0);
        assert_eq!(m.rows_scanned(), 0);
    }

    #[test]
    fn rows_scanned_includes_tombstones_and_saturates() {
        let mut m = SpaceMetadata::new(1, "s:1".into(), None);
        m.tombstone_count = 3;
        assert_eq!(m.memory_count, 0);
        assert_eq!(m.rows_scanned(), 3);
        m.memory_count = 2;
        assert_eq!(m.rows_scanned(), 5);
        m.memory_count = u64::MAX;
        assert_eq!(m.rows_scanned(), u64::MAX);
    }

    #[test]
    fn activity_transitions_match_space_rules() {
        use SpaceActivity::*;

        for (current, next) in [
            (Active, Active),
            (Active, Inactive),
            (Inactive, Active),
            (Inactive, Inactive),
            (Inactive, Offloaded),
            (Offloaded, Inactive),
            (Offloaded, Offloaded),
        ] {
            assert!(current.can_transition_to(next));
        }
        for (current, next) in [(Active, Offloaded), (Offloaded, Active)] {
            assert!(!current.can_transition_to(next));
        }
    }

    #[test]
    fn range_scan_isolates_namespace() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(SPACES_TABLE).unwrap();
            t.insert(
                &space_key(1, [0x01; 16]),
                &SpaceMetadata::new(1, String::new(), None),
            )
            .unwrap();
            t.insert(
                &space_key(1, [0x02; 16]),
                &SpaceMetadata::new(2, String::new(), None),
            )
            .unwrap();
            t.insert(
                &space_key(2, [0x03; 16]),
                &SpaceMetadata::new(3, String::new(), None),
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(SPACES_TABLE).unwrap();
        let (start, end) = space_range_bounds(1);
        let count = t.range(start..=end).unwrap().count();
        assert_eq!(count, 2, "namespace 1 owns exactly two spaces");
    }
}
