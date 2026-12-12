//! `idempotency` table: cached responses for state-mutating requests.
//!
//! Replay-not-re-execute: a repeated `RequestId` returns the cached
//! response; differing params for the same id are a conflict. Entries
//! expire on a 24h TTL.
//!
//! ## What lives here
//!
//! - [`IDEMPOTENCY_TABLE`] — `RequestId` → [`IdempotencyEntry`].
//! - [`IdempotencyEntry`] — cached response bytes + a hash of the
//!   canonical request form + a `created_at` for the TTL sweep.
//! - [`prune_expired_bounded`] — the capped sweep the
//!   idempotency-cleanup worker calls on a cadence.
//!
//! ## What does NOT live here
//!
//! - Lookup-then-act handler logic. Lives in the writer task.
//! - Request canonicalisation + BLAKE3 hashing.
//! - Pruning scheduler / cadence.
//! - The `IdempotencyConflict` wire error variant. brain-core / brain-protocol.

use redb::{ReadableTable, Table, TableDefinition};

// ---------------------------------------------------------------------------
// Table.
// ---------------------------------------------------------------------------

/// The `idempotency` table. Key is `RequestId::to_be_bytes()` (16-byte
/// UUIDv7).
pub const IDEMPOTENCY_TABLE: TableDefinition<'static, [u8; 16], IdempotencyEntry> =
    TableDefinition::new("idempotency");

const RAW_IDEMPOTENCY_TABLE: TableDefinition<'static, [u8; 16], RawIdempotencyValue> =
    TableDefinition::new("idempotency");

#[derive(Debug)]
struct RawIdempotencyValue;

impl redb::Value for RawIdempotencyValue {
    type SelfType<'a> = &'a [u8];
    type AsBytes<'a> = &'a [u8];

    fn fixed_width() -> Option<usize> {
        None
    }

    fn from_bytes<'a>(data: &'a [u8]) -> Self::SelfType<'a>
    where
        Self: 'a,
    {
        data
    }

    fn as_bytes<'a, 'b: 'a>(value: &'a Self::SelfType<'b>) -> Self::AsBytes<'a>
    where
        Self: 'a,
        Self: 'b,
    {
        *value
    }

    fn type_name() -> redb::TypeName {
        <IdempotencyEntry as redb::Value>::type_name()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ReadEntryError {
    #[error("read idempotency table")]
    Redb(#[source] redb::Error),
    #[error("decode idempotency row")]
    Decode(#[source] rkyv::rancor::Error),
}

/// Reads one durable entry and reports table, storage, and archive errors.
pub fn read_entry(
    txn: &redb::ReadTransaction,
    key: [u8; 16],
) -> Result<Option<IdempotencyEntry>, ReadEntryError> {
    let table = txn
        .open_table(RAW_IDEMPOTENCY_TABLE)
        .map_err(|error| ReadEntryError::Redb(error.into()))?;
    let row = table
        .get(key)
        .map_err(|error| ReadEntryError::Redb(error.into()))?;
    row.map(|value| decode_entry(value.value()).map_err(ReadEntryError::Decode))
        .transpose()
}

// ---------------------------------------------------------------------------
// response_kind byte mapping — idempotency-required op catalog.
// ---------------------------------------------------------------------------

/// `IdempotencyEntry::response_kind` byte values. Each value pins a
/// wire-stable identifier for one of the idempotency-required ops; once
/// shipped, do **not** renumber. `0` is reserved so a stale reader can
/// flag "unknown / future-version".
///
/// The substrate enforces idempotency-required for exactly the set of
/// ops enumerated below.
pub mod response_kind {
    pub const UNKNOWN: u8 = 0;
    pub const ENCODE: u8 = 1;
    pub const FORGET: u8 = 2;
    pub const LINK: u8 = 3;
    pub const UNLINK: u8 = 4;
    pub const UPDATE_KIND: u8 = 5;
    pub const UPDATE_CONTEXT: u8 = 6;
    pub const TXN_BEGIN: u8 = 7;
    pub const TXN_COMMIT: u8 = 8;
    pub const RESTORE: u8 = 9;
}

// ---------------------------------------------------------------------------
// TTL.
// ---------------------------------------------------------------------------

/// Default 24-hour TTL for idempotency entries, in nanoseconds.
/// Operators may shorten or lengthen this; it is the substrate's
/// default. The number is `24 * 60 * 60 * 1e9`.
pub const DEFAULT_TTL_NANOS: u64 = 24 * 60 * 60 * 1_000_000_000;

// ---------------------------------------------------------------------------
// IdempotencyEntry.
// ---------------------------------------------------------------------------

/// Cached response for a single mutating request. Stores the original
/// response plus a `request_hash` so the conflict-detection check can
/// run in O(1) byte compare.
///
/// - `response_kind` — one of the [`response_kind`] u8 constants.
/// - `memory_id_bytes` — the resulting memory, if any. Stored as the
///   16-byte representation; [`IdempotencyEntry::memory_id`] exposes
///   typed access.
/// - `response_payload` — the original response, encoded. Replayed
///   verbatim; the substrate stores these bytes and hands them back
///   unchanged.
/// - `request_hash` — BLAKE3 (32 bytes) over the canonical request form.
///   The writer fills this; storage just keeps the bytes.
/// - `created_at_unix_nanos` — insertion time. Drives the [`prune_expired`]
///   sweep.
/// - `lsn` — WAL position of the durable record this entry caches.
///   The encode-replay path surfaces this so clients chaining
///   `subscribe --start-lsn=lsn+1` recover the correct tail position
///   on retry.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct IdempotencyEntry {
    pub response_kind: u8,
    pub memory_id_bytes: Option<[u8; 16]>,
    pub response_payload: Vec<u8>,
    pub request_hash: [u8; 32],
    pub created_at_unix_nanos: u64,
    pub lsn: u64,
}

impl IdempotencyEntry {
    #[must_use]
    pub fn new(
        response_kind: u8,
        memory_id_bytes: Option<[u8; 16]>,
        response_payload: Vec<u8>,
        request_hash: [u8; 32],
        created_at_unix_nanos: u64,
        lsn: u64,
    ) -> Self {
        Self {
            response_kind,
            memory_id_bytes,
            response_payload,
            request_hash,
            created_at_unix_nanos,
            lsn,
        }
    }

    /// Typed accessor at the API boundary. Brain-core's `MemoryId`
    /// doesn't derive rkyv (orphan rule), so we store bytes inside the
    /// struct and convert here.
    #[must_use]
    pub fn memory_id(&self) -> Option<brain_core::MemoryId> {
        self.memory_id_bytes
            .map(brain_core::MemoryId::from_be_bytes)
    }

    /// Returns `true` if this entry's `created_at + ttl_nanos` is
    /// strictly less than `now_unix_nanos`. Uses saturating addition so
    /// an entry near `u64::MAX` doesn't wrap and prematurely expire.
    #[must_use]
    pub fn is_expired(&self, now_unix_nanos: u64, ttl_nanos: u64) -> bool {
        self.created_at_unix_nanos.saturating_add(ttl_nanos) < now_unix_nanos
    }
}

impl redb::Value for IdempotencyEntry {
    type SelfType<'a> = IdempotencyEntry;
    type AsBytes<'a> = Vec<u8>;

    fn fixed_width() -> Option<usize> {
        None
    }

    fn from_bytes<'a>(data: &'a [u8]) -> Self::SelfType<'a>
    where
        Self: 'a,
    {
        decode_entry(data)
            .expect("IdempotencyEntry bytes failed rkyv validation; redb file is corrupt")
    }

    fn as_bytes<'a, 'b: 'a>(value: &'a Self::SelfType<'b>) -> Self::AsBytes<'a>
    where
        Self: 'a,
        Self: 'b,
    {
        rkyv::to_bytes::<rkyv::rancor::Error>(value)
            .expect("IdempotencyEntry is rkyv-serializable")
            .into_vec()
    }

    fn type_name() -> redb::TypeName {
        redb::TypeName::new("brain_metadata::IdempotencyEntry")
    }
}

fn decode_entry(data: &[u8]) -> Result<IdempotencyEntry, rkyv::rancor::Error> {
    let mut buf = rkyv::util::AlignedVec::<16>::with_capacity(data.len());
    buf.extend_from_slice(data);
    rkyv::from_bytes::<IdempotencyEntry, rkyv::rancor::Error>(&buf)
}

// ---------------------------------------------------------------------------
// Pruning.
// ---------------------------------------------------------------------------

/// Delete entries with `created_at + ttl_nanos < now`. Returns the
/// number of rows removed.
///
/// `now_unix_nanos` and `ttl_nanos` are explicit parameters so the
/// storage layer stays decision-free and testable.
///
/// Unbounded: the whole table is scanned in one transaction. No
/// production call site — the idempotency-cleanup worker uses
/// [`prune_expired_bounded`].
pub fn prune_expired(
    table: &mut Table<'_, [u8; 16], IdempotencyEntry>,
    now_unix_nanos: u64,
    ttl_nanos: u64,
) -> Result<u64, redb::StorageError> {
    let mut removed = 0u64;
    for entry in table.extract_if(.., |_, value| value.is_expired(now_unix_nanos, ttl_nanos))? {
        entry?;
        removed += 1;
    }
    Ok(removed)
}

/// Like [`prune_expired`] but removes at most `max` expired rows.
/// Returns `(deleted_count, scanned_to_end)` where `scanned_to_end` is
/// `true` iff the scan reached the end of the table without hitting the
/// `max` cap.
///
/// The idempotency-cleanup worker uses this to bound work per
/// transaction to its configured `batch_size` (10 000 by default),
/// looping until a pass reaches the end, so a large initial sweep never
/// blocks the writer in one transaction.
pub fn prune_expired_bounded(
    table: &mut Table<'_, [u8; 16], IdempotencyEntry>,
    now_unix_nanos: u64,
    ttl_nanos: u64,
    max: usize,
) -> Result<(u64, bool), redb::StorageError> {
    if max == 0 {
        return Ok((0, false));
    }

    let mut removed = 0usize;
    {
        let mut expired =
            table.extract_if(.., |_, value| value.is_expired(now_unix_nanos, ttl_nanos))?;
        // Only the rows read from the iterator are removed, so stopping at
        // `max` leaves the rest of the backlog for the next pass.
        while removed < max {
            match expired.next() {
                Some(entry) => {
                    entry?;
                    removed += 1;
                }
                None => break,
            }
        }
    }
    Ok((removed as u64, removed < max))
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use redb::{Database, ReadableDatabase, ReadableTable};

    const T0: u64 = 1_700_000_000_000_000_000;
    const HOUR_NS: u64 = 60 * 60 * 1_000_000_000;

    fn rid(byte: u8) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[15] = byte;
        b
    }

    fn mid(byte: u8) -> [u8; 16] {
        // Distinct prefix from `rid()` so the bytes are recognisable in
        // a hex dump if a test fails.
        let mut b = [0u8; 16];
        b[0] = 0xAB;
        b[15] = byte;
        b
    }

    fn fresh_db(dir: &tempfile::TempDir) -> Database {
        Database::create(dir.path().join("test.redb")).expect("create redb")
    }

    fn sample(byte: u8, created_at: u64) -> IdempotencyEntry {
        IdempotencyEntry::new(
            response_kind::ENCODE,
            Some(mid(byte)),
            vec![0xAA, 0xBB, 0xCC, byte],
            [byte; 32],
            created_at,
            0,
        )
    }

    // ----- CRUD ----------------------------------------------------------

    #[test]
    fn read_entry_checks_the_archive_without_panicking() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        {
            let rtxn = db.begin_read().unwrap();
            assert!(matches!(
                read_entry(&rtxn, rid(1)),
                Err(ReadEntryError::Redb(redb::Error::TableDoesNotExist(_)))
            ));
        }

        let entry = sample(1, T0);
        let wtxn = db.begin_write().unwrap();
        {
            let mut table = wtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
            table.insert(rid(1), &entry).unwrap();
        }
        {
            let mut table = wtxn.open_table(RAW_IDEMPOTENCY_TABLE).unwrap();
            table.insert(rid(2), b"".as_slice()).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        assert_eq!(read_entry(&rtxn, rid(1)).unwrap(), Some(entry));
        assert_eq!(read_entry(&rtxn, rid(3)).unwrap(), None);
        assert!(matches!(
            read_entry(&rtxn, rid(2)),
            Err(ReadEntryError::Decode(_))
        ));
    }

    #[test]
    fn insert_and_get_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let key = rid(1);
        let entry = sample(1, T0);

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
            t.insert(&key, &entry).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
        let got = t.get(&key).unwrap().unwrap().value();
        assert_eq!(got, entry);
        assert_eq!(got.response_kind, response_kind::ENCODE);
        assert_eq!(got.memory_id_bytes, Some(mid(1)));
    }

    #[test]
    fn request_hash_byte_compare() {
        let mut a = sample(1, T0);
        let mut b = sample(1, T0);
        // Identical hashes -> entries match.
        a.request_hash = [0x42; 32];
        b.request_hash = [0x42; 32];
        assert_eq!(a, b);
        // Differing hash -> entries differ (conflict-detection path).
        b.request_hash = [0x43; 32];
        assert_ne!(a, b);
    }

    // ----- Pruning ------------------------------------------------------

    #[test]
    fn prune_expired_removes_old() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
            t.insert(&rid(1), &sample(1, T0)).unwrap();
        }
        wtxn.commit().unwrap();

        let wtxn = db.begin_write().unwrap();
        let removed = {
            let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
            prune_expired(&mut t, T0 + 25 * HOUR_NS, DEFAULT_TTL_NANOS).unwrap()
        };
        wtxn.commit().unwrap();
        assert_eq!(removed, 1);

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
        assert!(t.get(&rid(1)).unwrap().is_none());
    }

    #[test]
    fn prune_expired_keeps_fresh() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
            t.insert(&rid(1), &sample(1, T0)).unwrap();
        }
        wtxn.commit().unwrap();

        let wtxn = db.begin_write().unwrap();
        let removed = {
            let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
            prune_expired(&mut t, T0 + HOUR_NS, DEFAULT_TTL_NANOS).unwrap()
        };
        wtxn.commit().unwrap();
        assert_eq!(removed, 0);

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
        assert!(t.get(&rid(1)).unwrap().is_some());
    }

    #[test]
    fn prune_expired_mixed() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);

        // now = T0 + 48h, TTL = 24h, so threshold (created_at < T0+24h)
        // partitions entries cleanly: 1/2/3 are well outside the window,
        // 4/5 are well inside.
        let now = T0 + 48 * HOUR_NS;

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
            // Three old (created > 24h before `now`).
            t.insert(&rid(1), &sample(1, T0)).unwrap();
            t.insert(&rid(2), &sample(2, T0 + HOUR_NS)).unwrap();
            t.insert(&rid(3), &sample(3, T0 + 2 * HOUR_NS)).unwrap();
            // Two fresh (created within the TTL window).
            t.insert(&rid(4), &sample(4, T0 + 25 * HOUR_NS)).unwrap();
            t.insert(&rid(5), &sample(5, T0 + 26 * HOUR_NS)).unwrap();
        }
        wtxn.commit().unwrap();

        let wtxn = db.begin_write().unwrap();
        let removed = {
            let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
            prune_expired(&mut t, now, DEFAULT_TTL_NANOS).unwrap()
        };
        wtxn.commit().unwrap();
        assert_eq!(removed, 3);

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
        let mut remaining: Vec<u8> = t
            .iter()
            .unwrap()
            .map(|e| {
                let (k, _v) = e.unwrap();
                k.value()[15]
            })
            .collect();
        remaining.sort();
        assert_eq!(remaining, vec![4, 5]);
    }

    #[test]
    fn prune_with_overflowing_expiry_saturates_and_keeps_entry() {
        // Entry created at u64::MAX must not panic when ttl is added.
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
            t.insert(&rid(1), &sample(1, u64::MAX)).unwrap();
        }
        wtxn.commit().unwrap();

        let wtxn = db.begin_write().unwrap();
        let removed = {
            let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
            // now=0 < created_at+ttl (saturated at u64::MAX) -> keep.
            prune_expired(&mut t, 0, DEFAULT_TTL_NANOS).unwrap()
        };
        wtxn.commit().unwrap();
        assert_eq!(removed, 0);

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
        assert!(t.get(&rid(1)).unwrap().is_some());
    }

    // ----- prune_expired_bounded -----------------------------------------

    #[test]
    fn prune_expired_bounded_empty_table_returns_zero_scanned_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let now = T0 + 100 * HOUR_NS;
        let ttl = 24 * HOUR_NS;

        let wtxn = db.begin_write().unwrap();
        let (deleted, scanned_to_end) = {
            let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
            prune_expired_bounded(&mut t, now, ttl, 100).unwrap()
        };
        wtxn.commit().unwrap();
        assert_eq!(deleted, 0);
        assert!(scanned_to_end);
    }

    #[test]
    fn prune_expired_bounded_caps_at_max_and_reports_not_scanned_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let now = T0 + 100 * HOUR_NS;
        let ttl = 24 * HOUR_NS;

        // Seed 50 expired entries (created 50h ago each).
        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
            for i in 0..50u8 {
                t.insert(rid(i), sample(i, T0 + 50 * HOUR_NS)).unwrap();
            }
        }
        wtxn.commit().unwrap();

        let wtxn = db.begin_write().unwrap();
        let (deleted, scanned_to_end) = {
            let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
            prune_expired_bounded(&mut t, now, ttl, 10).unwrap()
        };
        wtxn.commit().unwrap();
        assert_eq!(deleted, 10);
        assert!(!scanned_to_end);

        // 40 still in table.
        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
        assert_eq!(t.iter().unwrap().count(), 40);
    }

    #[test]
    fn prune_expired_bounded_returns_scanned_to_end_when_all_consumed() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let now = T0 + 100 * HOUR_NS;
        let ttl = 24 * HOUR_NS;

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
            for i in 0..50u8 {
                t.insert(rid(i), sample(i, T0 + 50 * HOUR_NS)).unwrap();
            }
        }
        wtxn.commit().unwrap();

        let wtxn = db.begin_write().unwrap();
        let (deleted, scanned_to_end) = {
            let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
            prune_expired_bounded(&mut t, now, ttl, 1000).unwrap()
        };
        wtxn.commit().unwrap();
        assert_eq!(deleted, 50);
        assert!(scanned_to_end);
    }
}
