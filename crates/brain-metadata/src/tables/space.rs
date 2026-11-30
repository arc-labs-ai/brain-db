//! `spaces` table: per-space registry metadata.
//!
//! Keyed by `(namespace_id, space_id)` so each namespace's spaces form a
//! contiguous keyspace — one range scan over the 4-byte namespace prefix
//! lists every space a namespace owns. The row carries the load-bearing
//! provenance fields (created/last-active timestamps) plus denormalized
//! display counts reconciled by a maintenance worker, and records the space's
//! activity state.

use redb::{ReadableTable, TableDefinition};

/// The `spaces` registry table. Key is the 20-byte
/// `[namespace_id (4, BE) | space_id (16)]` composite; value is
/// [`SpaceMetadata`]. The leading namespace bytes make each namespace's
/// spaces a contiguous, range-scannable keyspace.
pub const SPACES_TABLE: TableDefinition<'static, [u8; 20], SpaceMetadata> =
    TableDefinition::new("spaces");

/// A space's ordinal within its namespace, keyed like [`SPACES_TABLE`].
///
/// The ordinal names the space's directory (`ns/<namespace>/<ordinal>/`), so it
/// is assigned once and never reused: a reused ordinal would hand a new space a
/// directory a purged one may still be releasing. Lives in `ns.meta`.
pub const SPACE_ORDINALS_TABLE: TableDefinition<'static, [u8; 20], u16> =
    TableDefinition::new("space_ordinals");

/// The next ordinal to assign, per namespace. Ordinal 0 is reserved for the
/// namespace's KB (architecture §1), so the first space is 1.
pub const SPACE_ORDINAL_CURSOR_TABLE: TableDefinition<'static, u32, u16> =
    TableDefinition::new("space_ordinal_cursor");

/// The ordinal reserved for a namespace's KB.
///
/// The nil space id resolves here: it is the space a request carries when no
/// space is selected, and the space a `MemoryId` packed without an ordinal
/// names, so the two agree.
pub const KB_SPACE_ORDINAL: u16 = 0;

/// Why a space could not be given an ordinal.
#[derive(Debug, thiserror::Error)]
pub enum SpaceOrdinalError {
    /// The store refused.
    #[error("space ordinal store: {0}")]
    Storage(String),
    /// Every ordinal in this namespace is taken.
    #[error("namespace {namespace} has assigned all {max} space ordinals", max = u16::MAX)]
    Exhausted {
        /// The namespace that is full.
        namespace: u32,
    },
}

fn ordinal_storage(e: impl std::fmt::Display) -> SpaceOrdinalError {
    SpaceOrdinalError::Storage(e.to_string())
}

/// The ordinal `space_id` already holds in `namespace_id`, if any.
///
/// # Errors
/// [`SpaceOrdinalError::Storage`] on a redb failure.
pub fn space_ordinal(
    db: &redb::Database,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<Option<u16>, SpaceOrdinalError> {
    use redb::ReadableDatabase;
    let rtxn = db.begin_read().map_err(ordinal_storage)?;
    let table = match rtxn.open_table(SPACE_ORDINALS_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(e) => return Err(ordinal_storage(e)),
    };
    Ok(table
        .get(space_key(namespace_id, space_id))
        .map_err(ordinal_storage)?
        .map(|v| v.value()))
}

/// The ordinal of `space_id` in `namespace_id`, assigning the next free one on
/// first sight. Idempotent: a second call returns the first call's ordinal.
///
/// # Errors
/// [`SpaceOrdinalError::Storage`] on a redb failure, and
/// [`SpaceOrdinalError::Exhausted`] when the namespace has no ordinal left.
pub fn space_ordinal_assign(
    db: &redb::Database,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<u16, SpaceOrdinalError> {
    if let Some(found) = space_ordinal(db, namespace_id, space_id)? {
        return Ok(found);
    }
    let wtxn = db.begin_write().map_err(ordinal_storage)?;
    let ord = {
        let mut ordinals = wtxn
            .open_table(SPACE_ORDINALS_TABLE)
            .map_err(ordinal_storage)?;
        let key = space_key(namespace_id, space_id);
        let existing = ordinals
            .get(key)
            .map_err(ordinal_storage)?
            .map(|v| v.value());
        if let Some(found) = existing {
            found
        } else if space_id == [0; 16] {
            ordinals
                .insert(key, KB_SPACE_ORDINAL)
                .map_err(ordinal_storage)?;
            KB_SPACE_ORDINAL
        } else {
            let mut cursor = wtxn
                .open_table(SPACE_ORDINAL_CURSOR_TABLE)
                .map_err(ordinal_storage)?;
            let next = cursor
                .get(namespace_id)
                .map_err(ordinal_storage)?
                .map_or(KB_SPACE_ORDINAL + 1, |v| v.value());
            let after = next.checked_add(1).ok_or(SpaceOrdinalError::Exhausted {
                namespace: namespace_id,
            })?;
            cursor
                .insert(namespace_id, after)
                .map_err(ordinal_storage)?;
            ordinals.insert(key, next).map_err(ordinal_storage)?;
            next
        }
    };
    wtxn.commit().map_err(ordinal_storage)?;
    Ok(ord)
}

/// Every `(space_id, ordinal)` assigned in `namespace_id`.
///
/// # Errors
/// [`SpaceOrdinalError::Storage`] on a redb failure.
pub fn space_ordinals(
    db: &redb::Database,
    namespace_id: u32,
) -> Result<Vec<([u8; 16], u16)>, SpaceOrdinalError> {
    use redb::ReadableDatabase;
    let rtxn = db.begin_read().map_err(ordinal_storage)?;
    let table = match rtxn.open_table(SPACE_ORDINALS_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(e) => return Err(ordinal_storage(e)),
    };
    let (lo, hi) = space_range_bounds(namespace_id);
    let mut out = Vec::new();
    for row in table.range(lo..=hi).map_err(ordinal_storage)? {
        let (k, v) = row.map_err(ordinal_storage)?;
        let mut space = [0u8; 16];
        space.copy_from_slice(&k.value()[4..20]);
        out.push((space, v.value()));
    }
    Ok(out)
}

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
    /// Denormalized count of memories written under this space;
    /// display-only. Incremented on write and never decremented, so a
    /// forgotten memory still counts. No worker reconciles it.
    pub memory_count: u64,
    /// Denormalized session count; display-only. Incremented on session
    /// create and decremented on session delete. No worker reconciles
    /// it.
    pub session_count: u32,
    /// Opaque caller-supplied metadata blob (quota hints, labels).
    /// `None` for zero-ceremony implicit creates.
    pub metadata: Option<Vec<u8>>,
    /// Whether the space serves reads and writes and whether it is resident.
    pub activity: SpaceActivity,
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
            session_count: 0,
            metadata,
            activity: SpaceActivity::Active,
        }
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
    use redb::{Database, ReadableDatabase};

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
    fn new_space_is_active() {
        let m = SpaceMetadata::new(1, "s:1".into(), None);
        assert_eq!(m.activity, SpaceActivity::Active);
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

    #[test]
    fn ordinals_are_dense_stable_and_skip_the_kb() {
        let dir = tempfile::tempdir().unwrap();
        let db = redb::Database::create(dir.path().join("ns.meta")).unwrap();
        let a = space_ordinal_assign(&db, 7, [1; 16]).unwrap();
        let b = space_ordinal_assign(&db, 7, [2; 16]).unwrap();
        assert_eq!((a, b), (1, 2), "ordinal 0 is the KB's");
        assert_eq!(
            space_ordinal_assign(&db, 7, [1; 16]).unwrap(),
            1,
            "idempotent"
        );
        assert_eq!(
            space_ordinal_assign(&db, 8, [1; 16]).unwrap(),
            1,
            "per namespace"
        );
        assert_eq!(
            space_ordinals(&db, 7).unwrap(),
            vec![([1; 16], 1), ([2; 16], 2)]
        );
        assert_eq!(space_ordinal(&db, 7, [3; 16]).unwrap(), None);
        assert_eq!(
            space_ordinal_assign(&db, 7, [0; 16]).unwrap(),
            KB_SPACE_ORDINAL
        );
        assert_eq!(
            space_ordinal_assign(&db, 7, [4; 16]).unwrap(),
            3,
            "nil takes no slot"
        );
    }
}
