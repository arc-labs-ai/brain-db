//! Per-(worker, subject) checkpoints with worker-specific store ownership.
//!
//! ## Layout
//!
//! Key: `(worker_id: &str, encoded_subject: &[u8])`.
//!
//! Subjects carry a discriminant followed by their exact payload. Scope and
//! memory/extractor payloads both occupy 20 bytes; the discriminant separates
//! their meanings. Accessors accept typed subjects and scans refuse malformed
//! encodings.
//!
//! Backfill owns shard-level progress in the shared store, committed with its
//! extraction queue writes. Entity collection owns scope deadlines in the
//! namespace store holding the orphaned rows. Checkpoints follow their worker's
//! store ownership; this table must not be moved wholesale into one space.
//! Forget cascade and schema migration do not persist checkpoints here.
//!
//! Value: [`WorkerCheckpointRow`] — status enum + retry / timing
//! fields + last error.
//!
//! ## Status transitions
//!
//!
//! ```text
//! Pending  ──started──> Started
//! Started  ──ok─────>  Completed
//! Started  ──err────>  Failed (attempts++; retry if < max)
//! Failed   ──retry──>  Started
//! Completed            (terminal)
//! ```

use redb::{ReadableTable, TableDefinition};

use crate::impl_redb_rkyv_value;

/// What one worker's checkpoint is about.
///
/// The encoded discriminant belongs to the subject, so a scope cannot be read
/// as a memory/extractor pair. The composite key's worker id separates workers
/// that checkpoint the same subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CheckpointSubject {
    /// Progress through one `(namespace, space)`.
    Scope {
        namespace_id: u32,
        space_id_bytes: [u8; 16],
    },
    /// Progress through one memory for one extractor.
    MemoryExtractor { memory: [u8; 16], extractor_id: u32 },
    /// Progress with no subject: one cursor for the whole worker.
    Whole,
}

const SCOPE: u8 = 1;
const MEMORY_EXTRACTOR: u8 = 2;
const WHOLE: u8 = 3;

/// A checkpoint subject must name a known shape with exactly its payload.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CheckpointSubjectError {
    #[error("checkpoint subject is empty; needed a discriminant byte")]
    Empty,
    #[error("unknown checkpoint subject discriminant {found}")]
    UnknownDiscriminant { found: u8 },
    #[error("checkpoint subject discriminant {discriminant} has {found} bytes; needed {needed}")]
    InvalidLength {
        discriminant: u8,
        found: usize,
        needed: usize,
    },
}

impl CheckpointSubject {
    /// Encode the discriminant followed by the subject's payload.
    ///
    /// Scope: `1 ‖ namespace (4 BE) ‖ space (16)`.
    /// Memory/extractor: `2 ‖ memory (16) ‖ extractor (4 LE)`.
    /// Whole: `3`, with no payload.
    pub fn encode(&self) -> Vec<u8> {
        match self {
            Self::Scope {
                namespace_id,
                space_id_bytes,
            } => {
                let mut bytes = Vec::with_capacity(21);
                bytes.push(SCOPE);
                bytes.extend_from_slice(&namespace_id.to_be_bytes());
                bytes.extend_from_slice(space_id_bytes);
                bytes
            }
            Self::MemoryExtractor {
                memory,
                extractor_id,
            } => {
                let mut bytes = Vec::with_capacity(21);
                bytes.push(MEMORY_EXTRACTOR);
                bytes.extend_from_slice(memory);
                bytes.extend_from_slice(&extractor_id.to_le_bytes());
                bytes
            }
            Self::Whole => vec![WHOLE],
        }
    }

    /// Parse one complete subject, refusing missing, unknown or mismatched bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, CheckpointSubjectError> {
        let (&discriminant, payload) = bytes.split_first().ok_or(CheckpointSubjectError::Empty)?;
        match discriminant {
            SCOPE | MEMORY_EXTRACTOR => {
                let payload: &[u8; 20] =
                    payload
                        .try_into()
                        .map_err(|_| CheckpointSubjectError::InvalidLength {
                            discriminant,
                            found: bytes.len(),
                            needed: 21,
                        })?;
                if discriminant == SCOPE {
                    let mut namespace = [0; 4];
                    namespace.copy_from_slice(&payload[..4]);
                    let mut space = [0; 16];
                    space.copy_from_slice(&payload[4..]);
                    Ok(Self::Scope {
                        namespace_id: u32::from_be_bytes(namespace),
                        space_id_bytes: space,
                    })
                } else {
                    let mut memory = [0; 16];
                    memory.copy_from_slice(&payload[..16]);
                    let mut extractor = [0; 4];
                    extractor.copy_from_slice(&payload[16..]);
                    Ok(Self::MemoryExtractor {
                        memory,
                        extractor_id: u32::from_le_bytes(extractor),
                    })
                }
            }
            WHOLE if payload.is_empty() => Ok(Self::Whole),
            WHOLE => Err(CheckpointSubjectError::InvalidLength {
                discriminant,
                found: bytes.len(),
                needed: 1,
            }),
            found => Err(CheckpointSubjectError::UnknownDiscriminant { found }),
        }
    }
}

/// A checkpoint scan refuses storage failures and malformed subjects.
#[derive(Debug, thiserror::Error)]
pub enum CheckpointScanError {
    #[error("checkpoint storage: {0}")]
    Storage(#[from] redb::Error),
    #[error("checkpoint subject: {0}")]
    Subject(#[from] CheckpointSubjectError),
}

/// Composite-key table.
pub const WORKER_CHECKPOINTS_TABLE: TableDefinition<
    'static,
    (&'static str, &'static [u8]),
    WorkerCheckpointRow,
> = TableDefinition::new("worker_checkpoints");

// ---------------------------------------------------------------------------
// Status byte mapping. Wire-stable.
// ---------------------------------------------------------------------------

pub mod status {
    pub const PENDING: u8 = 0;
    pub const STARTED: u8 = 1;
    pub const COMPLETED: u8 = 2;
    pub const FAILED: u8 = 3;
}

/// Per-item checkpoint row.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct WorkerCheckpointRow {
    /// One of [`status::PENDING`] / `STARTED` / `COMPLETED` / `FAILED`.
    pub status: u8,
    /// Number of times this item has transitioned `Started → Failed`.
    /// `Started → Completed` does not increment.
    pub attempts: u32,
    /// Timestamp of the most-recent transition into `Started`.
    pub started_at_unix_nanos: u64,
    /// Timestamp of the transition into `Completed`. Zero for non-
    /// completed rows.
    pub completed_at_unix_nanos: u64,
    /// Human-readable error message from the most recent failure.
    /// `None` for non-failed rows.
    pub last_error: Option<String>,
}

impl WorkerCheckpointRow {
    /// Construct a fresh `Pending` row.
    #[must_use]
    pub fn pending() -> Self {
        Self {
            status: status::PENDING,
            attempts: 0,
            started_at_unix_nanos: 0,
            completed_at_unix_nanos: 0,
            last_error: None,
        }
    }

    /// `true` iff this row's status is `Completed` (terminal success).
    #[must_use]
    pub fn is_completed(&self) -> bool {
        self.status == status::COMPLETED
    }

    /// `true` iff this row's status is `Failed`.
    #[must_use]
    pub fn is_failed(&self) -> bool {
        self.status == status::FAILED
    }
}

impl_redb_rkyv_value!(WorkerCheckpointRow, "brain_metadata::WorkerCheckpointRow");

// ---------------------------------------------------------------------------
// Pure ops over a transaction.
// ---------------------------------------------------------------------------

/// Read the checkpoint for `(worker_id, subject)`. Returns `None` if
/// no row exists.
pub fn get(
    rtxn: &redb::ReadTransaction,
    worker_id: &'static str,
    subject: &CheckpointSubject,
) -> Result<Option<WorkerCheckpointRow>, redb::Error> {
    let encoded = subject.encode();
    let table = rtxn.open_table(WORKER_CHECKPOINTS_TABLE)?;
    let row = table
        .get(&(worker_id, encoded.as_slice()))?
        .map(|g| g.value());
    Ok(row)
}

/// Transition `(worker_id, subject)` to `Started`. Idempotent: a
/// `Started` row stays `Started` with the new timestamp; a `Failed`
/// row keeps its `attempts` counter and transitions back.
pub fn mark_started(
    wtxn: &redb::WriteTransaction,
    worker_id: &'static str,
    subject: &CheckpointSubject,
    now_unix_nanos: u64,
) -> Result<(), redb::Error> {
    let encoded = subject.encode();
    let item_key = encoded.as_slice();
    let mut table = wtxn.open_table(WORKER_CHECKPOINTS_TABLE)?;
    let existing = table.get(&(worker_id, item_key))?.map(|g| g.value());
    let row = match existing {
        Some(mut r) => {
            r.status = status::STARTED;
            r.started_at_unix_nanos = now_unix_nanos;
            r
        }
        None => WorkerCheckpointRow {
            status: status::STARTED,
            attempts: 0,
            started_at_unix_nanos: now_unix_nanos,
            completed_at_unix_nanos: 0,
            last_error: None,
        },
    };
    table.insert(&(worker_id, item_key), &row)?;
    Ok(())
}

/// Transition to `Completed`. Clears `last_error` on success.
pub fn mark_completed(
    wtxn: &redb::WriteTransaction,
    worker_id: &'static str,
    subject: &CheckpointSubject,
    now_unix_nanos: u64,
) -> Result<(), redb::Error> {
    let encoded = subject.encode();
    let item_key = encoded.as_slice();
    let mut table = wtxn.open_table(WORKER_CHECKPOINTS_TABLE)?;
    let existing = table.get(&(worker_id, item_key))?.map(|g| g.value());
    let row = match existing {
        Some(mut r) => {
            r.status = status::COMPLETED;
            r.completed_at_unix_nanos = now_unix_nanos;
            r.last_error = None;
            r
        }
        None => WorkerCheckpointRow {
            status: status::COMPLETED,
            attempts: 0,
            started_at_unix_nanos: now_unix_nanos,
            completed_at_unix_nanos: now_unix_nanos,
            last_error: None,
        },
    };
    table.insert(&(worker_id, item_key), &row)?;
    Ok(())
}

/// Transition to `Failed`. Increments the `attempts` counter
/// monotonically.
pub fn mark_failed(
    wtxn: &redb::WriteTransaction,
    worker_id: &'static str,
    subject: &CheckpointSubject,
    error: impl Into<String>,
    now_unix_nanos: u64,
) -> Result<(), redb::Error> {
    let encoded = subject.encode();
    let item_key = encoded.as_slice();
    let mut table = wtxn.open_table(WORKER_CHECKPOINTS_TABLE)?;
    let existing = table.get(&(worker_id, item_key))?.map(|g| g.value());
    let row = match existing {
        Some(mut r) => {
            r.status = status::FAILED;
            r.attempts = r.attempts.saturating_add(1);
            r.started_at_unix_nanos = now_unix_nanos;
            r.last_error = Some(error.into());
            r
        }
        None => WorkerCheckpointRow {
            status: status::FAILED,
            attempts: 1,
            started_at_unix_nanos: now_unix_nanos,
            completed_at_unix_nanos: 0,
            last_error: Some(error.into()),
        },
    };
    table.insert(&(worker_id, item_key), &row)?;
    Ok(())
}

/// Scan up to `limit` rows for `worker_id` whose status is `Pending`,
/// `Started` (stale), or `Failed` (retryable).
///
/// No production call site: no worker drains the table on startup.
pub fn list_non_terminal(
    rtxn: &redb::ReadTransaction,
    worker_id: &'static str,
    limit: usize,
) -> Result<Vec<(CheckpointSubject, WorkerCheckpointRow)>, CheckpointScanError> {
    let mut out = Vec::new();
    if limit == 0 {
        return Ok(out);
    }
    let table = rtxn
        .open_table(WORKER_CHECKPOINTS_TABLE)
        .map_err(redb::Error::from)?;
    for entry in table.iter().map_err(redb::Error::from)? {
        let (k, v) = entry.map_err(redb::Error::from)?;
        let (w, item_key) = k.value();
        if w != worker_id {
            continue;
        }
        let subject = CheckpointSubject::decode(item_key)?;
        let row = v.value();
        if row.is_completed() {
            continue;
        }
        out.push((subject, row));
        if out.len() == limit {
            break;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use redb::ReadableDatabase;
    use tempfile::TempDir;

    fn memory_subject(extractor_id: u32) -> CheckpointSubject {
        CheckpointSubject::MemoryExtractor {
            memory: [0xAB; 16],
            extractor_id,
        }
    }

    #[test]
    fn all_subjects_round_trip_with_declared_byte_order() {
        let scope = CheckpointSubject::Scope {
            namespace_id: 0x01020304,
            space_id_bytes: [0xAB; 16],
        };
        let memory = memory_subject(0x01020304);
        for subject in [scope, memory, CheckpointSubject::Whole] {
            assert_eq!(CheckpointSubject::decode(&subject.encode()), Ok(subject));
        }
        assert_eq!(&scope.encode()[..5], &[SCOPE, 1, 2, 3, 4]);
        assert_eq!(&memory.encode()[17..], &[4, 3, 2, 1]);
        assert_eq!(CheckpointSubject::Whole.encode(), vec![WHOLE]);
    }

    #[test]
    fn equal_twenty_byte_payloads_remain_different_subjects() {
        let namespace_id = 0x01020304_u32;
        let space_id_bytes = [0xAB; 16];
        let mut scope_payload = Vec::new();
        scope_payload.extend_from_slice(&namespace_id.to_be_bytes());
        scope_payload.extend_from_slice(&space_id_bytes);

        let mut memory = [0; 16];
        memory.copy_from_slice(&scope_payload[..16]);
        let extractor_id = u32::from_le_bytes([0xAB; 4]);
        let mut memory_payload = Vec::new();
        memory_payload.extend_from_slice(&memory);
        memory_payload.extend_from_slice(&extractor_id.to_le_bytes());

        assert_eq!(scope_payload.len(), 20);
        assert_eq!(memory_payload.len(), 20);
        assert_eq!(scope_payload, memory_payload);

        let scope = CheckpointSubject::Scope {
            namespace_id,
            space_id_bytes,
        };
        let pair = CheckpointSubject::MemoryExtractor {
            memory,
            extractor_id,
        };
        assert_ne!(scope.encode(), pair.encode());
        assert_eq!(&scope.encode()[1..], scope_payload.as_slice());
        assert_eq!(&pair.encode()[1..], memory_payload.as_slice());
        assert_eq!(CheckpointSubject::decode(&scope.encode()), Ok(scope));
        assert_ne!(CheckpointSubject::decode(&scope.encode()), Ok(pair));
        assert_eq!(CheckpointSubject::decode(&pair.encode()), Ok(pair));
        assert_ne!(CheckpointSubject::decode(&pair.encode()), Ok(scope));
        assert_eq!(
            CheckpointSubject::decode(&scope_payload),
            Err(CheckpointSubjectError::InvalidLength {
                discriminant: SCOPE,
                found: 20,
                needed: 21,
            }),
        );
    }

    #[test]
    fn unknown_discriminants_are_refused_at_valid_lengths() {
        for mut bytes in [vec![0xFF], vec![0xFF; 21]] {
            assert_eq!(
                CheckpointSubject::decode(&bytes),
                Err(CheckpointSubjectError::UnknownDiscriminant { found: 0xFF }),
            );
            bytes[0] = 0;
            assert_eq!(
                CheckpointSubject::decode(&bytes),
                Err(CheckpointSubjectError::UnknownDiscriminant { found: 0 }),
            );
        }
    }

    #[test]
    fn empty_and_wrong_length_subjects_are_refused() {
        assert_eq!(
            CheckpointSubject::decode(&[]),
            Err(CheckpointSubjectError::Empty)
        );
        for discriminant in [SCOPE, MEMORY_EXTRACTOR, WHOLE] {
            let needed = if discriminant == WHOLE { 1 } else { 21 };
            for found in [1, 2, 20, 21, 22] {
                if found == needed {
                    continue;
                }
                let mut bytes = vec![0; found];
                bytes[0] = discriminant;
                assert_eq!(
                    CheckpointSubject::decode(&bytes),
                    Err(CheckpointSubjectError::InvalidLength {
                        discriminant,
                        found,
                        needed
                    }),
                );
            }
        }
    }

    fn fresh_db() -> (TempDir, redb::Database) {
        let dir = TempDir::new().expect("tempdir");
        let db = redb::Database::create(dir.path().join("test.redb")).expect("create");
        let wtxn = db.begin_write().expect("begin_write");
        crate::tables::materialize_all_tables(&wtxn).expect("materialize");
        wtxn.commit().expect("commit");
        (dir, db)
    }

    #[test]
    fn get_returns_none_when_absent() {
        let (_dir, db) = fresh_db();
        let rtxn = db.begin_read().unwrap();
        let got = get(&rtxn, "backfill", &CheckpointSubject::Whole).unwrap();
        assert_eq!(got, None);
    }

    #[test]
    fn mark_started_writes_row() {
        let (_dir, db) = fresh_db();
        {
            let wtxn = db.begin_write().unwrap();
            mark_started(&wtxn, "backfill", &memory_subject(1), 1_000).unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = db.begin_read().unwrap();
        let row = get(&rtxn, "backfill", &memory_subject(1))
            .unwrap()
            .expect("row");
        assert_eq!(row.status, status::STARTED);
        assert_eq!(row.attempts, 0);
        assert_eq!(row.started_at_unix_nanos, 1_000);
    }

    #[test]
    fn mark_completed_clears_last_error() {
        let (_dir, db) = fresh_db();
        {
            let wtxn = db.begin_write().unwrap();
            mark_failed(&wtxn, "backfill", &memory_subject(1), "boom", 1_000).unwrap();
            wtxn.commit().unwrap();
        }
        {
            let wtxn = db.begin_write().unwrap();
            mark_completed(&wtxn, "backfill", &memory_subject(1), 2_000).unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = db.begin_read().unwrap();
        let row = get(&rtxn, "backfill", &memory_subject(1))
            .unwrap()
            .expect("row");
        assert_eq!(row.status, status::COMPLETED);
        assert_eq!(row.last_error, None);
        assert_eq!(row.completed_at_unix_nanos, 2_000);
    }

    #[test]
    fn mark_failed_increments_attempts_monotonically() {
        let (_dir, db) = fresh_db();
        for now in [1_000, 2_000, 3_000] {
            let wtxn = db.begin_write().unwrap();
            mark_failed(&wtxn, "backfill", &memory_subject(1), "boom", now).unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = db.begin_read().unwrap();
        let row = get(&rtxn, "backfill", &memory_subject(1))
            .unwrap()
            .expect("row");
        assert_eq!(row.attempts, 3);
        assert_eq!(row.status, status::FAILED);
    }

    #[test]
    fn list_non_terminal_excludes_completed_rows() {
        let (_dir, db) = fresh_db();
        {
            let wtxn = db.begin_write().unwrap();
            mark_completed(&wtxn, "backfill", &memory_subject(1), 1_000).unwrap();
            mark_started(&wtxn, "backfill", &memory_subject(2), 2_000).unwrap();
            mark_failed(&wtxn, "backfill", &memory_subject(3), "x", 3_000).unwrap();
            mark_started(&wtxn, "entity_collect", &memory_subject(2), 4_000).unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = db.begin_read().unwrap();
        let items = list_non_terminal(&rtxn, "backfill", 10).unwrap();
        let subjects: Vec<_> = items.iter().map(|(subject, _)| *subject).collect();
        assert!(subjects.contains(&memory_subject(2)));
        assert!(subjects.contains(&memory_subject(3)));
        assert!(!subjects.contains(&memory_subject(1)));
        assert_eq!(items.len(), 2);
    }

    #[test]
    fn workers_with_the_same_subject_have_independent_rows() {
        let (_dir, db) = fresh_db();
        let subject = CheckpointSubject::Whole;
        let wtxn = db.begin_write().unwrap();
        mark_completed(&wtxn, "backfill", &subject, 100).unwrap();
        mark_failed(&wtxn, "entity_collect", &subject, "deadline missed", 200).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let backfill = get(&rtxn, "backfill", &subject).unwrap().unwrap();
        let collection = get(&rtxn, "entity_collect", &subject).unwrap().unwrap();
        assert_eq!(backfill.status, status::COMPLETED);
        assert_eq!(backfill.completed_at_unix_nanos, 100);
        assert_eq!(backfill.attempts, 0);
        assert_eq!(collection.status, status::FAILED);
        assert_eq!(collection.attempts, 1);
        assert_eq!(collection.last_error.as_deref(), Some("deadline missed"));
    }

    #[test]
    fn subjects_with_the_same_payload_have_independent_rows() {
        let (_dir, db) = fresh_db();
        let scope = CheckpointSubject::Scope {
            namespace_id: 0,
            space_id_bytes: [0; 16],
        };
        let memory = CheckpointSubject::MemoryExtractor {
            memory: [0; 16],
            extractor_id: 0,
        };
        assert_eq!(&scope.encode()[1..], &memory.encode()[1..]);
        let wtxn = db.begin_write().unwrap();
        mark_completed(&wtxn, "worker", &scope, 100).unwrap();
        mark_failed(&wtxn, "worker", &memory, "enqueue failed", 200).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            get(&rtxn, "worker", &scope).unwrap().unwrap().status,
            status::COMPLETED
        );
        let pair = get(&rtxn, "worker", &memory).unwrap().unwrap();
        assert_eq!(pair.status, status::FAILED);
        assert_eq!(pair.last_error.as_deref(), Some("enqueue failed"));
    }

    #[test]
    fn scan_refuses_malformed_subjects_and_zero_limit_returns_no_rows() {
        let (_dir, db) = fresh_db();
        let wtxn = db.begin_write().unwrap();
        {
            let mut table = wtxn.open_table(WORKER_CHECKPOINTS_TABLE).unwrap();
            table
                .insert(&("worker", &b""[..]), &WorkerCheckpointRow::pending())
                .unwrap();
        }
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        assert!(matches!(
            list_non_terminal(&rtxn, "worker", 1),
            Err(CheckpointScanError::Subject(CheckpointSubjectError::Empty)),
        ));
        assert_eq!(list_non_terminal(&rtxn, "worker", 0).unwrap(), Vec::new());
        assert_eq!(
            list_non_terminal(&rtxn, "other_worker", 1).unwrap(),
            Vec::new()
        );
    }
}
