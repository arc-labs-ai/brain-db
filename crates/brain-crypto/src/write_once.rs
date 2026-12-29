//! Where a destruction record is replicated: write-once storage under custody
//! that is not the keystore's.
//!
//! The engine's only right on the replica is **append**. A destruction record
//! cannot be deleted by the party the proof is against, which is why this
//! trait has no removal operation and why its `append` refuses to replace a
//! record that is already there.
//!
//! # Append is idempotent, and that is load-bearing
//!
//! A crash between appending a record and destroying the key it names leaves a
//! record whose confirmation was never observed. Recovery re-appends it, so
//! appending the *same* record at an occupied position confirms rather than
//! refuses; appending a *different* record there is a rewrite and is refused
//! ([`ReplicaError::WouldOverwrite`]).
//!
//! # What this crate does and does not choose
//!
//! The log format, the chain and the ordering guarantee are fixed here. The
//! object store is not: separate custody in a deployment is an immutable
//! bucket with a retention lock, and nothing in this crate reaches a network.
//! [`FileReplica`] models the contract on a local filesystem — append-only by
//! `create_new`, each record read-only once written — which is as much as a
//! filesystem can enforce against the operator who owns it.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::destruction_log::{ChainHash, LogError, SignedRecord, SIGNED_RECORD_LEN};

/// Proof that a record is durable in the replica. The engine destroys a
/// wrapped key only once it holds one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Confirmation {
    /// Position the record occupies.
    pub seq: u64,
    /// The record's link hash, as stored.
    pub record_hash: ChainHash,
}

/// What can go wrong talking to the replica.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ReplicaError {
    /// The replica directory does not exist when opened with
    /// [`FileReplica::open_existing`].
    #[error("the destruction log's write-once replica is missing at {path}")]
    Missing { path: PathBuf },

    /// The replica could not be reached or could not be written. An erasure is
    /// refused and a cold keystore open is refused; spaces already open keep
    /// serving.
    #[error("the destruction log's write-once replica is unavailable: {detail}")]
    Unavailable { detail: String },

    /// A different record already occupies this position. The replica is
    /// append-only, so this is a rewrite attempt or two engines writing one
    /// log.
    #[error("destruction record {seq} already exists with different content")]
    WouldOverwrite { seq: u64 },

    /// The append skips a position. The log is contiguous from its first
    /// position (1 or the re-anchor attestation's position). A hole would be
    /// indistinguishable from a removed record.
    #[error("destruction log append is out of order: expected seq {expected}, got {seq}")]
    OutOfOrder { expected: u64, seq: u64 },

    /// Stored bytes are not a record.
    #[error("stored destruction record {seq} is malformed: {source}")]
    Malformed {
        seq: u64,
        #[source]
        source: LogError,
    },
}

/// Append-only, read-many storage for destruction records, under custody the
/// engine does not hold.
///
/// Implementations owe three things: a confirmed append is durable, an
/// occupied position is never replaced by different content, and the records
/// read back are contiguous from the first published position.
pub trait WriteOnceReplica {
    /// Append `record`, or confirm it if the identical record is already at
    /// its position.
    ///
    /// # Errors
    /// [`ReplicaError::WouldOverwrite`] for a different record at that
    /// position, [`ReplicaError::OutOfOrder`] for a position that would leave
    /// a hole, [`ReplicaError::Unavailable`] when the store cannot be written.
    fn append(&self, record: &SignedRecord) -> Result<Confirmation, ReplicaError>;

    /// The highest occupied position, or 0 for an empty log. This is the
    /// anchored head a keystore is opened against.
    ///
    /// # Errors
    /// [`ReplicaError::Unavailable`] when the store cannot be read.
    fn head_seq(&self) -> Result<u64, ReplicaError>;

    /// Every record from `first_seq` to the head, in order.
    ///
    /// # Errors
    /// [`ReplicaError::Unavailable`] when the store cannot be read;
    /// [`ReplicaError::Malformed`] when stored bytes are not a record.
    fn read_from(&self, first_seq: u64) -> Result<Vec<SignedRecord>, ReplicaError>;
}

/// A borrowed replica is a replica: an operator's forward replay reads the log
/// it does not own.
impl<R: WriteOnceReplica + ?Sized> WriteOnceReplica for &R {
    fn append(&self, record: &SignedRecord) -> Result<Confirmation, ReplicaError> {
        (**self).append(record)
    }
    fn head_seq(&self) -> Result<u64, ReplicaError> {
        (**self).head_seq()
    }
    fn read_from(&self, first_seq: u64) -> Result<Vec<SignedRecord>, ReplicaError> {
        (**self).read_from(first_seq)
    }
}

/// A shared replica is a replica: one store serves every keystore a process
/// opens.
impl<R: WriteOnceReplica + ?Sized> WriteOnceReplica for std::sync::Arc<R> {
    fn append(&self, record: &SignedRecord) -> Result<Confirmation, ReplicaError> {
        (**self).append(record)
    }
    fn head_seq(&self) -> Result<u64, ReplicaError> {
        (**self).head_seq()
    }
    fn read_from(&self, first_seq: u64) -> Result<Vec<SignedRecord>, ReplicaError> {
        (**self).read_from(first_seq)
    }
}

/// A replica held in this process's memory.
///
/// Enforces the append-only contract and nothing about durability, so it is
/// for tests and for a development deployment that accepts no rollback
/// protection at all.
#[derive(Debug, Default)]
pub struct MemoryReplica {
    records: Mutex<BTreeMap<u64, [u8; SIGNED_RECORD_LEN]>>,
}

impl MemoryReplica {
    /// An empty replica.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Replace the bytes at `seq`, bypassing the append-only contract.
    ///
    /// Test seam: the trait offers no such operation, so this is the only way
    /// to produce the rewritten chain the open check must refuse.
    #[cfg(test)]
    pub fn forge(&self, seq: u64, record: &SignedRecord) {
        self.records.lock().unwrap().insert(seq, record.to_bytes());
    }

    /// Drop the record at `seq`, bypassing the append-only contract. Test
    /// seam, as [`MemoryReplica::forge`] is.
    #[cfg(test)]
    pub fn erase(&self, seq: u64) {
        self.records.lock().unwrap().remove(&seq);
    }

    /// How many records are stored. A caller watching for a second record
    /// where one was expected reads it here.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.lock().unwrap().len()
    }

    /// Whether the log holds no records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl WriteOnceReplica for MemoryReplica {
    fn append(&self, record: &SignedRecord) -> Result<Confirmation, ReplicaError> {
        let mut records = self.records.lock().unwrap();
        let seq = record.record.seq;
        let head = records.keys().next_back().copied().unwrap_or(0);
        let bytes = record.to_bytes();
        if let Some(stored) = records.get(&seq) {
            if *stored != bytes {
                return Err(ReplicaError::WouldOverwrite { seq });
            }
            return Ok(Confirmation {
                seq,
                record_hash: record.hash(),
            });
        }
        if seq != head + 1 {
            return Err(ReplicaError::OutOfOrder {
                expected: head + 1,
                seq,
            });
        }
        records.insert(seq, bytes);
        Ok(Confirmation {
            seq,
            record_hash: record.hash(),
        })
    }

    fn head_seq(&self) -> Result<u64, ReplicaError> {
        Ok(self
            .records
            .lock()
            .unwrap()
            .keys()
            .next_back()
            .copied()
            .unwrap_or(0))
    }

    fn read_from(&self, first_seq: u64) -> Result<Vec<SignedRecord>, ReplicaError> {
        let records = self.records.lock().unwrap();
        let mut out = Vec::new();
        for (seq, bytes) in records.range(first_seq..) {
            out.push(
                SignedRecord::from_bytes(bytes, *seq)
                    .map_err(|source| ReplicaError::Malformed { seq: *seq, source })?,
            );
        }
        Ok(out)
    }
}

/// A replica on a local filesystem: one read-only file per record, named by
/// position.
///
/// Appending uses `create_new`, so an existing position is never reopened for
/// writing, and each record is written with owner-read permissions only. A
/// directory the engine can also delete from is weaker than an object store
/// with a retention lock; this implementation is what lets the open rule, the
/// chain and the replay path be exercised against a real durable store.
#[derive(Debug, Clone)]
pub struct FileReplica {
    dir: PathBuf,
}

impl FileReplica {
    /// Open a replica directory, creating it if it does not exist.
    ///
    /// # Errors
    /// [`ReplicaError::Unavailable`] when the directory cannot be created.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self, ReplicaError> {
        let dir = dir.into();
        fs::create_dir_all(&dir).map_err(|e| unavailable(&dir, &e))?;
        Ok(Self { dir })
    }

    /// Open a present replica directory without creating or restoring it.
    /// The caller retains custody of the directory for this owner's lifetime.
    ///
    /// # Errors
    /// [`ReplicaError::Missing`] when the directory is absent.
    /// [`ReplicaError::Unavailable`] when the path is not a directory or
    /// cannot be read.
    pub fn open_existing(dir: impl Into<PathBuf>) -> Result<Self, ReplicaError> {
        let dir = dir.into();
        let open_error = |error: std::io::Error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                ReplicaError::Missing { path: dir.clone() }
            } else {
                unavailable(&dir, &error)
            }
        };
        let metadata = fs::symlink_metadata(&dir).map_err(open_error)?;
        if !metadata.is_dir() {
            return Err(unavailable(
                &dir,
                &std::io::Error::other("replica path is not a directory"),
            ));
        }
        fs::read_dir(&dir).map_err(open_error)?;
        Ok(Self { dir })
    }

    /// Publish a complete re-anchored log at an absent replica path.
    /// The caller serializes publication for the replica.
    ///
    /// # Errors
    /// [`ReplicaError::Unavailable`] for an invalid record run or an I/O
    /// failure. [`ReplicaError::WouldOverwrite`] if the replica path exists.
    pub fn publish_log(
        dir: impl Into<PathBuf>,
        records: &[SignedRecord],
    ) -> Result<Self, ReplicaError> {
        let dir = dir.into();
        let Some(first) = records.first() else {
            return Err(unavailable(
                &dir,
                &std::io::Error::other("a published log must contain a record"),
            ));
        };
        let seq = first.record.seq;
        if records
            .windows(2)
            .any(|pair| pair[0].record.seq.checked_add(1) != Some(pair[1].record.seq))
        {
            return Err(unavailable(
                &dir,
                &std::io::Error::other("a published log must be contiguous"),
            ));
        }

        let Some(name) = dir.file_name() else {
            return Err(unavailable(
                &dir,
                &std::io::Error::other("replica path has no directory name"),
            ));
        };
        let mut staging_name = name.to_os_string();
        staging_name.push(".reanchor-staging");
        let staging = Self {
            dir: dir.with_file_name(staging_name),
        };
        match fs::remove_dir_all(&staging.dir) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(unavailable(&staging.dir, &error)),
        }
        fs::create_dir(&staging.dir).map_err(|e| unavailable(&staging.dir, &e))?;

        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o400);
        }
        for record in records {
            let path = staging.record_path(record.record.seq);
            let mut file = opts.open(&path).map_err(|e| unavailable(&path, &e))?;
            file.write_all(&record.to_bytes())
                .map_err(|e| unavailable(&path, &e))?;
            file.sync_all().map_err(|e| unavailable(&path, &e))?;
        }
        fs::File::open(&staging.dir)
            .and_then(|directory| directory.sync_all())
            .map_err(|e| unavailable(&staging.dir, &e))?;
        match fs::symlink_metadata(&dir) {
            Ok(_) => return Err(ReplicaError::WouldOverwrite { seq }),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(unavailable(&dir, &error)),
        }
        fs::rename(&staging.dir, &dir).map_err(|e| unavailable(&dir, &e))?;
        let parent = dir
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::File::open(parent)
            .and_then(|directory| directory.sync_all())
            .map_err(|e| unavailable(parent, &e))?;
        Ok(Self { dir })
    }

    /// Path of the record at `seq`. Zero-padded so a directory listing is in
    /// chain order.
    #[must_use]
    pub fn record_path(&self, seq: u64) -> PathBuf {
        self.dir.join(format!("{seq:020}.rec"))
    }
}

fn unavailable(path: &Path, e: &std::io::Error) -> ReplicaError {
    ReplicaError::Unavailable {
        detail: format!("{}: {e}", path.display()),
    }
}

impl WriteOnceReplica for FileReplica {
    fn append(&self, record: &SignedRecord) -> Result<Confirmation, ReplicaError> {
        let seq = record.record.seq;
        let path = self.record_path(seq);
        let bytes = record.to_bytes();

        if path.exists() {
            let stored = fs::read(&path).map_err(|e| unavailable(&path, &e))?;
            if stored != bytes {
                return Err(ReplicaError::WouldOverwrite { seq });
            }
            return Ok(Confirmation {
                seq,
                record_hash: record.hash(),
            });
        }

        let head = self.head_seq()?;
        if seq != head + 1 {
            return Err(ReplicaError::OutOfOrder {
                expected: head + 1,
                seq,
            });
        }

        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o400);
        }
        let mut f = opts.open(&path).map_err(|e| unavailable(&path, &e))?;
        f.write_all(&bytes).map_err(|e| unavailable(&path, &e))?;
        f.sync_all().map_err(|e| unavailable(&path, &e))?;
        // The record is not durable until the directory entry is.
        if let Ok(dir) = fs::File::open(&self.dir) {
            let _ = dir.sync_all();
        }
        Ok(Confirmation {
            seq,
            record_hash: record.hash(),
        })
    }

    fn head_seq(&self) -> Result<u64, ReplicaError> {
        let mut head = 0u64;
        for entry in fs::read_dir(&self.dir).map_err(|e| unavailable(&self.dir, &e))? {
            let entry = entry.map_err(|e| unavailable(&self.dir, &e))?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if let Some(stem) = name.strip_suffix(".rec") {
                if let Ok(seq) = stem.parse::<u64>() {
                    head = head.max(seq);
                }
            }
        }
        Ok(head)
    }

    fn read_from(&self, first_seq: u64) -> Result<Vec<SignedRecord>, ReplicaError> {
        let mut entries = Vec::new();
        let first_seq = first_seq.max(1);
        // Only `<seq>.rec` entries present on disk are returned, leaving gaps for the chain check to report.
        for entry in fs::read_dir(&self.dir).map_err(|e| unavailable(&self.dir, &e))? {
            let entry = entry.map_err(|e| unavailable(&self.dir, &e))?;
            let name = entry.file_name();
            if let Some(stem) = name.to_str().and_then(|name| name.strip_suffix(".rec")) {
                if let Ok(seq) = stem.parse::<u64>() {
                    if seq >= first_seq {
                        entries.push((seq, entry.path()));
                    }
                }
            }
        }
        entries.sort_unstable();

        let mut out = Vec::with_capacity(entries.len());
        for (seq, path) in entries {
            let bytes = fs::read(&path).map_err(|e| unavailable(&path, &e))?;
            out.push(
                SignedRecord::from_bytes(&bytes, seq)
                    .map_err(|source| ReplicaError::Malformed { seq, source })?,
            );
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::destruction_log::{DestructionRecord, LogSigner, GENESIS};
    use crate::keystore::KeyId;

    fn signed(signer: &LogSigner, seq: u64, prev: ChainHash, tag: u8) -> SignedRecord {
        signer.sign(&DestructionRecord {
            seq,
            prev,
            key_id: KeyId::from_bytes([tag; 32]),
            recorded_at_unix_ms: 1_700_000_000_000 + seq,
        })
    }

    fn two(signer: &LogSigner) -> (SignedRecord, SignedRecord) {
        let first = signed(signer, 1, GENESIS, 1);
        let second = signed(signer, 2, first.hash(), 2);
        (first, second)
    }

    fn cases() -> (MemoryReplica, FileReplica, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let file = FileReplica::new(dir.path().join("destruction-log")).unwrap();
        (MemoryReplica::new(), file, dir)
    }

    #[test]
    fn an_appended_record_reads_back_in_chain_order() {
        let signer = LogSigner::generate().unwrap();
        let (first, second) = two(&signer);
        let (mem, file, _dir) = cases();
        for replica in [&mem as &dyn WriteOnceReplica, &file] {
            replica.append(&first).unwrap();
            replica.append(&second).unwrap();
            assert_eq!(replica.head_seq().unwrap(), 2);
            assert_eq!(replica.read_from(1).unwrap(), vec![first, second]);
            assert_eq!(replica.read_from(2).unwrap(), vec![second]);
        }
    }

    #[test]
    fn re_appending_the_same_record_confirms_instead_of_refusing() {
        // Recovery after a lost confirmation re-appends, so this path is what
        // makes re-applying a destruction indistinguishable from applying it.
        let signer = LogSigner::generate().unwrap();
        let (first, _) = two(&signer);
        let (mem, file, _dir) = cases();
        for replica in [&mem as &dyn WriteOnceReplica, &file] {
            let a = replica.append(&first).unwrap();
            let b = replica.append(&first).unwrap();
            assert_eq!(a, b);
            assert_eq!(replica.head_seq().unwrap(), 1);
        }
        assert_eq!(mem.len(), 1, "no second copy of one record");
    }

    #[test]
    fn a_different_record_at_an_occupied_position_is_refused() {
        let signer = LogSigner::generate().unwrap();
        let (first, _) = two(&signer);
        let rewrite = signed(&signer, 1, GENESIS, 0xee);
        let (mem, file, _dir) = cases();
        for replica in [&mem as &dyn WriteOnceReplica, &file] {
            replica.append(&first).unwrap();
            assert_eq!(
                replica.append(&rewrite),
                Err(ReplicaError::WouldOverwrite { seq: 1 }),
                "the engine's only right on the replica is append"
            );
            assert_eq!(replica.read_from(1).unwrap(), vec![first]);
        }
    }

    #[test]
    fn an_append_that_would_leave_a_hole_is_refused() {
        let signer = LogSigner::generate().unwrap();
        let (_, second) = two(&signer);
        let (mem, file, _dir) = cases();
        for replica in [&mem as &dyn WriteOnceReplica, &file] {
            assert_eq!(
                replica.append(&second),
                Err(ReplicaError::OutOfOrder {
                    expected: 1,
                    seq: 2
                })
            );
            assert_eq!(replica.head_seq().unwrap(), 0);
        }
    }

    #[test]
    fn a_stored_record_is_not_writable_through_the_filesystem_either() {
        let signer = LogSigner::generate().unwrap();
        let (first, _) = two(&signer);
        let dir = tempfile::tempdir().unwrap();
        let file = FileReplica::new(dir.path()).unwrap();
        file.append(&first).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(file.record_path(1))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o400, "mode was {:o}", mode & 0o777);
        }
    }

    #[test]
    fn records_survive_reopening_the_replica_directory() {
        let signer = LogSigner::generate().unwrap();
        let (first, second) = two(&signer);
        let dir = tempfile::tempdir().unwrap();

        let before = FileReplica::new(dir.path().join("log")).unwrap();
        before.append(&first).unwrap();
        before.append(&second).unwrap();
        drop(before);

        let after = FileReplica::new(dir.path().join("log")).unwrap();
        assert_eq!(after.read_from(1).unwrap(), vec![first, second]);
    }

    #[test]
    fn stored_bytes_that_are_not_a_record_are_reported_with_their_position() {
        let dir = tempfile::tempdir().unwrap();
        let file = FileReplica::new(dir.path()).unwrap();
        fs::write(file.record_path(1), b"not a record").unwrap();
        assert!(matches!(
            file.read_from(1),
            Err(ReplicaError::Malformed { seq: 1, .. })
        ));
    }

    #[test]
    fn the_replica_interface_offers_no_way_to_remove_a_record() {
        // Exercising every operation the trait exposes, in every order that
        // reaches a stored record, must leave the record count monotone.
        let signer = LogSigner::generate().unwrap();
        let (first, second) = two(&signer);
        let rewrite = signed(&signer, 1, GENESIS, 0xee);
        let mem = MemoryReplica::new();

        mem.append(&first).unwrap();
        mem.append(&second).unwrap();
        let before = mem.len();

        let _ = mem.append(&first);
        let _ = mem.append(&rewrite);
        let _ = mem.append(&second);
        let _ = mem.head_seq();
        let _ = mem.read_from(1);

        assert_eq!(mem.len(), before);
        assert_eq!(mem.read_from(1).unwrap(), vec![first, second]);
    }
}
