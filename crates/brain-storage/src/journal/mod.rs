//! One namespace ordering log and durability boundary for writes spanning spaces.
//!
//! Staged records live in memory; one commit writes and syncs the whole group.
//! Recovery keeps the longest intact, strictly ordered prefix and drops its tail.
//! A crash during commit may leave additional intact records; callers must replay
//! them even when the corresponding acknowledgement was never received.
//!
//! Sequence zero is reserved for a leading reclamation checkpoint whose payload
//! is the highest released sequence as a little-endian u64. It is never replayed
//! as a user record. This preserves sequence history even after full reclamation.
//! CRC32C covers length, sequence and payload. All integers are little-endian.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};

pub mod apply;

/// Bytes preceding each payload: length, CRC32C and sequence.
pub const JOURNAL_RECORD_HEADER_BYTES: usize = 16;

/// One journal record: opaque payload plus the sequence it was assigned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JournalRecord {
    pub sequence: u64,
    pub payload: Vec<u8>,
}

#[derive(Debug, thiserror::Error)]
pub enum JournalError {
    #[error("cannot {operation} journal {}: {source}", path.display())]
    Io {
        operation: &'static str,
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("journal payload has {found} bytes; maximum is {maximum}")]
    PayloadTooLarge { found: usize, maximum: u32 },
    #[error("journal byte count {bytes} cannot grow by {additional}")]
    ByteCountOverflow { bytes: u64, additional: u64 },
    #[error("journal length {bytes} cannot be represented in memory")]
    LengthNotAddressable { bytes: u64 },
    #[error("cannot reserve {additional} additional journal bytes: {source}")]
    Allocation {
        additional: usize,
        #[source]
        source: std::collections::TryReserveError,
    },
    #[error("journal sequence space is exhausted at {highest}")]
    SequenceExhausted { highest: u64 },
    #[error("release watermark {watermark} exceeds durable sequence {durable}")]
    UndurableWatermark { watermark: u64, durable: u64 },
    #[error("journal has {intact} intact bytes, below the committed {committed} bytes")]
    DamagedPrefix { intact: u64, committed: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Sequence(NonZeroU64);

impl Sequence {
    #[must_use]
    fn next_after(highest: u64) -> Option<Self> {
        highest.checked_add(1).and_then(NonZeroU64::new).map(Self)
    }

    #[must_use]
    fn get(self) -> u64 {
        self.0.get()
    }
}

/// A journal requires exclusive ownership of its path, including across processes.
/// External writers and simultaneous opens for mutation are not supported.
/// Shared replay calls use independent file cursors.
#[derive(Debug)]
pub struct Journal {
    file: File,
    path: PathBuf,
    next_sequence: Option<Sequence>,
    durable_sequence: u64,
    staged_sequence: u64,
    committed_bytes: u64,
    bytes: u64,
    staged: Vec<u8>,
}

impl Journal {
    /// Open or create a journal, recovering and syncing its intact prefix.
    /// Torn records, checksum failures and unordered sequences end that prefix.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, JournalError> {
        let requested = path.as_ref();
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(requested)
            .map_err(|source| io_error("open", requested, source))?;
        let path = fs::canonicalize(requested)
            .map_err(|source| io_error("resolve path of", requested, source))?;
        let length = file
            .metadata()
            .map_err(|source| io_error("stat", &path, source))?
            .len();
        let snapshot = read_prefix(&mut file, &path, length, u64::MAX, reserve)?;
        if snapshot.valid_bytes < length {
            file.set_len(snapshot.valid_bytes)
                .map_err(|source| io_error("truncate damaged tail of", &path, source))?;
        }
        file.sync_all()
            .map_err(|source| io_error("sync recovered", &path, source))?;
        sync_parent(&path)?;
        Ok(Self {
            file,
            path,
            next_sequence: Sequence::next_after(snapshot.highest),
            durable_sequence: snapshot.highest,
            staged_sequence: snapshot.highest,
            committed_bytes: snapshot.valid_bytes,
            bytes: snapshot.valid_bytes,
            staged: Vec::new(),
        })
    }

    /// Stage an opaque record and assign a sequence. This does no file I/O and
    /// does not advance durability. Dropping the journal discards staged records.
    pub fn append(&mut self, payload: &[u8]) -> Result<u64, JournalError> {
        let sequence = self.next_sequence.ok_or(JournalError::SequenceExhausted {
            highest: self.staged_sequence,
        })?;
        let additional = record_bytes(payload_length(payload.len())?)?;
        let bytes = add_bytes(self.bytes, additional)?;
        encode_record(&mut self.staged, sequence.get(), payload)?;
        self.bytes = bytes;
        self.staged_sequence = sequence.get();
        self.next_sequence = Sequence::next_after(sequence.get());
        Ok(sequence.get())
    }

    /// Write and fsync all staged records with one file sync for the group.
    /// An empty group returns the current durable sequence without syncing.
    /// A failed commit keeps its group staged so the caller can retry it.
    pub fn commit(&mut self) -> Result<u64, JournalError> {
        self.commit_with_sync(File::sync_all)
    }

    fn commit_with_sync(
        &mut self,
        sync: impl FnOnce(&File) -> io::Result<()>,
    ) -> Result<u64, JournalError> {
        if self.staged.is_empty() {
            return Ok(self.durable_sequence);
        }
        self.file
            .seek(SeekFrom::Start(self.committed_bytes))
            .map_err(|source| io_error("seek for commit of", &self.path, source))?;
        self.file
            .write_all(&self.staged)
            .map_err(|source| io_error("write commit to", &self.path, source))?;
        self.file
            .set_len(self.bytes)
            .map_err(|source| io_error("set committed length of", &self.path, source))?;
        sync(&self.file).map_err(|source| io_error("sync commit of", &self.path, source))?;
        self.committed_bytes = self.bytes;
        self.durable_sequence = self.staged_sequence;
        self.staged.clear();
        Ok(self.durable_sequence)
    }

    /// Highest sequence covered by a successful commit or recovered intact prefix.
    #[must_use]
    pub fn durable(&self) -> u64 {
        self.durable_sequence
    }

    /// Replay committed records strictly above `after`, stopping at the first
    /// checksum failure or incomplete record. Staged records are not visible.
    /// Skipped payloads are checksum-checked using bounded scratch memory.
    pub fn replay_from(&self, after: u64) -> Result<Vec<JournalRecord>, JournalError> {
        self.replay_from_with_reserve(after, reserve)
    }

    fn replay_from_with_reserve(
        &self,
        after: u64,
        reserve_payload: impl FnMut(&mut Vec<u8>, usize) -> Result<(), JournalError>,
    ) -> Result<Vec<JournalRecord>, JournalError> {
        Ok(self.snapshot(after, reserve_payload)?.records)
    }

    /// Reclaim committed records at or below `watermark` by atomic replacement.
    /// The caller must first seal and sync their frames and rows. Watermarks
    /// above durability are refused. Staged records remain staged.
    /// Returns the signed change in encoded bytes: positive for growth and
    /// negative for reclamation, including the sequence checkpoint's cost.
    /// A checkpoint remains on disk after the last user record is released.
    pub fn release_through(&mut self, watermark: u64) -> Result<i128, JournalError> {
        if watermark > self.durable_sequence {
            return Err(JournalError::UndurableWatermark {
                watermark,
                durable: self.durable_sequence,
            });
        }
        let snapshot = self.snapshot(0, reserve)?;
        if snapshot.valid_bytes != self.committed_bytes {
            return Err(JournalError::DamagedPrefix {
                intact: snapshot.valid_bytes,
                committed: self.committed_bytes,
            });
        }
        let removed = snapshot
            .records
            .partition_point(|record| record.sequence <= watermark);
        if removed == 0 {
            return Ok(0);
        }
        let released = snapshot.records[removed.saturating_sub(1)].sequence;
        let mut retained = Vec::new();
        let mut retained_bytes = encode_record(&mut retained, 0, &released.to_le_bytes())?;
        for record in &snapshot.records[removed..] {
            let additional = encode_record(&mut retained, record.sequence, &record.payload)?;
            retained_bytes = add_bytes(retained_bytes, additional)?;
        }
        let staged_bytes = self.bytes.saturating_sub(self.committed_bytes);
        let bytes = add_bytes(retained_bytes, staged_bytes)?;
        let (mut replacement, temporary) = create_replacement(&self.path)?;
        replacement
            .write_all(&retained)
            .map_err(|source| io_error("write replacement for", &self.path, source))?;
        replacement
            .sync_all()
            .map_err(|source| io_error("sync replacement for", &self.path, source))?;
        fs::rename(&temporary.0, &self.path)
            .map_err(|source| io_error("publish replacement for", &self.path, source))?;
        let change = i128::from(retained_bytes).saturating_sub(i128::from(self.committed_bytes));
        self.file = replacement;
        self.committed_bytes = retained_bytes;
        self.bytes = bytes;
        sync_parent(&self.path)?;
        Ok(change)
    }

    /// Encoded bytes retained or staged, including a reclamation checkpoint.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    fn snapshot(
        &self,
        after: u64,
        reserve_payload: impl FnMut(&mut Vec<u8>, usize) -> Result<(), JournalError>,
    ) -> Result<Snapshot, JournalError> {
        let mut file = File::open(&self.path)
            .map_err(|source| io_error("open for replay of", &self.path, source))?;
        read_prefix(
            &mut file,
            &self.path,
            self.committed_bytes,
            after,
            reserve_payload,
        )
    }
}

struct Snapshot {
    records: Vec<JournalRecord>,
    valid_bytes: u64,
    highest: u64,
}

fn read_prefix(
    file: &mut File,
    path: &Path,
    limit: u64,
    after: u64,
    mut reserve_payload: impl FnMut(&mut Vec<u8>, usize) -> Result<(), JournalError>,
) -> Result<Snapshot, JournalError> {
    let available = file
        .metadata()
        .map_err(|source| io_error("stat", path, source))?
        .len()
        .min(limit);
    file.seek(SeekFrom::Start(0))
        .map_err(|source| io_error("seek for replay of", path, source))?;
    let mut reader = file.take(available);
    let mut records = Vec::new();
    let mut offset = 0u64;
    let mut highest = 0;
    let mut skipped = [0u8; 8192];
    while let Some(payload_start) = offset.checked_add(JOURNAL_RECORD_HEADER_BYTES as u64) {
        if payload_start > available {
            break;
        }
        let mut header = [0u8; JOURNAL_RECORD_HEADER_BYTES];
        if !read_complete(&mut reader, path, &mut header)? {
            break;
        }
        let payload_length = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
        let Some(end) = payload_start.checked_add(u64::from(payload_length)) else {
            break;
        };
        if end > available {
            break;
        }
        let expected_crc = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
        let sequence = u64::from_le_bytes([
            header[8], header[9], header[10], header[11], header[12], header[13], header[14],
            header[15],
        ]);
        if sequence == 0 {
            if offset != 0 || payload_length != 8 {
                break;
            }
        } else if sequence <= highest {
            break;
        }
        let mut crc = crc32c::crc32c(&header[..4]);
        crc = crc32c::crc32c_append(crc, &header[8..]);
        let mut checkpoint = [0u8; 8];
        let mut payload = Vec::new();
        if sequence == 0 {
            if !read_complete(&mut reader, path, &mut checkpoint)? {
                break;
            }
            crc = crc32c::crc32c_append(crc, &checkpoint);
        } else if sequence > after {
            let length = addressable_length(u64::from(payload_length))?;
            reserve_payload(&mut payload, length)?;
            payload.resize(length, 0);
            if !read_complete(&mut reader, path, &mut payload)? {
                break;
            }
            crc = crc32c::crc32c_append(crc, &payload);
        } else {
            let mut remaining = u64::from(payload_length);
            while remaining != 0 {
                let length = remaining.min(skipped.len() as u64) as usize;
                if !read_complete(&mut reader, path, &mut skipped[..length])? {
                    return Ok(Snapshot {
                        records,
                        valid_bytes: offset,
                        highest,
                    });
                }
                crc = crc32c::crc32c_append(crc, &skipped[..length]);
                remaining = remaining.saturating_sub(length as u64);
            }
        }
        if crc != expected_crc {
            break;
        }
        if sequence == 0 {
            let released = u64::from_le_bytes(checkpoint);
            if NonZeroU64::new(released).is_none() {
                break;
            }
            highest = released;
        } else {
            if sequence > after {
                records
                    .try_reserve(1)
                    .map_err(|source| JournalError::Allocation {
                        additional: std::mem::size_of::<JournalRecord>(),
                        source,
                    })?;
                records.push(JournalRecord { sequence, payload });
            }
            highest = sequence;
        }
        offset = end;
    }
    Ok(Snapshot {
        records,
        valid_bytes: offset,
        highest,
    })
}

fn read_complete(
    reader: &mut impl Read,
    path: &Path,
    bytes: &mut [u8],
) -> Result<bool, JournalError> {
    match reader.read_exact(bytes) {
        Ok(()) => Ok(true),
        Err(source) if source.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(source) => Err(io_error("read", path, source)),
    }
}

fn payload_length(length: usize) -> Result<u32, JournalError> {
    u32::try_from(length).map_err(|_| JournalError::PayloadTooLarge {
        found: length,
        maximum: u32::MAX,
    })
}

fn add_bytes(bytes: u64, additional: u64) -> Result<u64, JournalError> {
    bytes
        .checked_add(additional)
        .ok_or(JournalError::ByteCountOverflow { bytes, additional })
}

fn record_bytes(payload_length: u32) -> Result<u64, JournalError> {
    add_bytes(
        u64::from(payload_length),
        JOURNAL_RECORD_HEADER_BYTES as u64,
    )
}

fn addressable_length(bytes: u64) -> Result<usize, JournalError> {
    let length =
        usize::try_from(bytes).map_err(|_| JournalError::LengthNotAddressable { bytes })?;
    if length > isize::MAX as usize {
        return Err(JournalError::LengthNotAddressable { bytes });
    }
    Ok(length)
}

fn encode_record(
    encoded: &mut Vec<u8>,
    sequence: u64,
    payload: &[u8],
) -> Result<u64, JournalError> {
    let length = payload_length(payload.len())?;
    let bytes = record_bytes(length)?;
    let additional = addressable_length(bytes)?;
    let length = length.to_le_bytes();
    let sequence = sequence.to_le_bytes();
    reserve(encoded, additional)?;
    let crc = record_crc(&length, &sequence, payload);
    encoded.extend_from_slice(&length);
    encoded.extend_from_slice(&crc.to_le_bytes());
    encoded.extend_from_slice(&sequence);
    encoded.extend_from_slice(payload);
    Ok(bytes)
}

fn record_crc(length: &[u8], sequence: &[u8], payload: &[u8]) -> u32 {
    let crc = crc32c::crc32c(length);
    let crc = crc32c::crc32c_append(crc, sequence);
    crc32c::crc32c_append(crc, payload)
}

fn reserve(bytes: &mut Vec<u8>, additional: usize) -> Result<(), JournalError> {
    bytes
        .try_reserve(additional)
        .map_err(|source| JournalError::Allocation { additional, source })
}

fn io_error(operation: &'static str, path: &Path, source: io::Error) -> JournalError {
    JournalError::Io {
        operation,
        path: path.to_path_buf(),
        source,
    }
}

fn sync_parent(path: &Path) -> Result<(), JournalError> {
    if let Some(parent) = path.parent() {
        File::open(parent)
            .and_then(|directory| directory.sync_all())
            .map_err(|source| io_error("sync directory of", path, source))?;
    }
    Ok(())
}

struct TemporaryPath(PathBuf);

impl Drop for TemporaryPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn create_replacement(path: &Path) -> Result<(File, TemporaryPath), JournalError> {
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(".{}.tmp", uuid::Uuid::now_v7()));
    let temporary = PathBuf::from(name);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|source| io_error("create replacement for", path, source))?;
    Ok((file, TemporaryPath(temporary)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(sequence: u64, payload: &[u8]) -> JournalRecord {
        JournalRecord {
            sequence,
            payload: payload.to_vec(),
        }
    }

    #[test]
    fn group_commit_advances_durability_once_and_reopen_preserves_order() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("journal");
        let mut journal = Journal::open(&path).unwrap();
        assert_eq!(journal.durable(), 0);
        assert_eq!(journal.bytes(), 0);
        assert_eq!(journal.commit().unwrap(), 0);
        let first = journal.append(b"own space\0\xff").unwrap();
        let second = journal.append(b"knowledge space").unwrap();
        assert_eq!(first, 1);
        assert_eq!(second, 2);
        assert_eq!(journal.durable(), 0);
        assert_eq!(journal.replay_from(0).unwrap(), Vec::<JournalRecord>::new());
        assert_eq!(fs::metadata(&path).unwrap().len(), 0);
        assert_eq!(journal.commit().unwrap(), second);
        assert_eq!(journal.durable(), second);
        assert_eq!(journal.commit().unwrap(), second);
        let expected = vec![
            record(first, b"own space\0\xff"),
            record(second, b"knowledge space"),
        ];
        assert_eq!(journal.replay_from(0).unwrap(), expected);
        assert_eq!(
            journal.replay_from(first).unwrap(),
            vec![expected[1].clone()]
        );
        drop(journal);
        let mut reopened = Journal::open(&path).unwrap();
        assert_eq!(reopened.durable(), second);
        assert_eq!(reopened.replay_from(0).unwrap(), expected);
        let third = reopened.append(b"later arrival").unwrap();
        assert!(third > second);
        assert_eq!(reopened.durable(), second);
        assert_eq!(reopened.commit().unwrap(), third);
    }

    #[test]
    fn dropping_a_staged_group_reopens_with_exactly_the_committed_records() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("journal");
        let mut journal = Journal::open(&path).unwrap();
        let committed = journal.append(&[0, 255, 42, 0]).unwrap();
        journal.commit().unwrap();
        journal.append(b"uncommitted").unwrap();
        drop(journal);
        let reopened = Journal::open(&path).unwrap();
        assert_eq!(
            reopened.replay_from(0).unwrap(),
            vec![record(committed, &[0, 255, 42, 0])]
        );
        assert_eq!(reopened.durable(), committed);
    }

    #[test]
    fn empty_payload_is_a_user_record_and_not_a_checkpoint() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("journal");
        let mut journal = Journal::open(&path).unwrap();
        let sequence = journal.append(&[]).unwrap();
        assert_eq!(journal.bytes(), JOURNAL_RECORD_HEADER_BYTES as u64);
        assert_eq!(journal.commit().unwrap(), sequence);
        drop(journal);
        let reopened = Journal::open(&path).unwrap();
        assert_eq!(
            reopened.replay_from(0).unwrap(),
            vec![record(sequence, &[])]
        );
    }

    #[test]
    fn replay_stops_at_the_middle_checksum_failure_and_open_discards_its_tail() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("journal");
        let mut journal = Journal::open(&path).unwrap();
        journal.append(b"one").unwrap();
        journal.append(b"two").unwrap();
        journal.append(b"three").unwrap();
        journal.commit().unwrap();
        let committed_bytes = journal.bytes();
        let first_bytes = JOURNAL_RECORD_HEADER_BYTES + 3;
        let mut encoded = fs::read(&path).unwrap();
        encoded[first_bytes + JOURNAL_RECORD_HEADER_BYTES] ^= 0x80;
        fs::write(&path, encoded).unwrap();
        assert_eq!(journal.replay_from(0).unwrap(), vec![record(1, b"one")]);
        assert_eq!(journal.replay_from(2).unwrap(), Vec::<JournalRecord>::new());
        assert!(
            matches!(journal.release_through(1), Err(JournalError::DamagedPrefix {
            intact, committed,
        }) if intact == first_bytes as u64 && committed == committed_bytes)
        );
        drop(journal);
        let reopened = Journal::open(&path).unwrap();
        assert_eq!(reopened.replay_from(0).unwrap(), vec![record(1, b"one")]);
        assert_eq!(reopened.bytes(), first_bytes as u64);
    }

    #[test]
    fn every_torn_trailing_record_prefix_is_recoverable_and_appendable() {
        let mut first = Vec::new();
        encode_record(&mut first, 1, b"intact").unwrap();
        let mut trailing = Vec::new();
        encode_record(&mut trailing, 2, b"trailing payload").unwrap();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("journal");
        for cut in 0..trailing.len() {
            let mut encoded = first.clone();
            encoded.extend_from_slice(&trailing);
            fs::write(&path, &encoded).unwrap();
            OpenOptions::new()
                .write(true)
                .open(&path)
                .unwrap()
                .set_len((first.len() + cut) as u64)
                .unwrap();
            let mut journal = Journal::open(&path).unwrap();
            assert_eq!(journal.replay_from(0).unwrap(), vec![record(1, b"intact")]);
            assert_eq!(journal.durable(), 1);
            assert_eq!(fs::metadata(&path).unwrap().len(), first.len() as u64);
            let sequence = journal.append(b"after recovery").unwrap();
            assert_eq!(sequence, 2);
            assert_eq!(journal.commit().unwrap(), sequence);
            assert_eq!(
                journal.replay_from(1).unwrap(),
                vec![record(2, b"after recovery")]
            );
        }
    }

    #[test]
    fn release_preserves_survivors_and_staged_records_across_commit_and_reopen() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("journal");
        let mut journal = Journal::open(&path).unwrap();
        journal
            .append(b"first payload long enough to reclaim bytes")
            .unwrap();
        journal.append(b"second").unwrap();
        journal.append(b"third").unwrap();
        journal.commit().unwrap();
        journal.append(b"staged fourth").unwrap();
        let before = journal.bytes();
        let change = journal.release_through(1).unwrap();
        assert_eq!(
            change,
            i128::from(journal.bytes()).saturating_sub(i128::from(before))
        );
        assert!(change < 0);
        assert_eq!(journal.durable(), 3);
        assert_eq!(
            journal.replay_from(0).unwrap(),
            vec![record(2, b"second"), record(3, b"third")]
        );
        assert_eq!(journal.release_through(1).unwrap(), 0);
        assert!(matches!(
            journal.release_through(4),
            Err(JournalError::UndurableWatermark {
                watermark: 4,
                durable: 3,
            })
        ));
        assert_eq!(journal.commit().unwrap(), 4);
        drop(journal);
        let reopened = Journal::open(&path).unwrap();
        assert_eq!(
            reopened.replay_from(0).unwrap(),
            vec![
                record(2, b"second"),
                record(3, b"third"),
                record(4, b"staged fourth"),
            ]
        );
        assert_eq!(reopened.durable(), 4);
    }

    #[test]
    fn releasing_every_record_never_reuses_sequences_after_reopen() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("journal");
        let mut journal = Journal::open(&path).unwrap();
        let first = journal.append(&[]).unwrap();
        journal.commit().unwrap();
        journal.release_through(first).unwrap();
        assert_eq!(journal.replay_from(0).unwrap(), Vec::<JournalRecord>::new());
        assert_eq!(journal.durable(), first);
        drop(journal);
        let mut journal = Journal::open(&path).unwrap();
        assert_eq!(journal.durable(), first);
        assert_eq!(journal.replay_from(0).unwrap(), Vec::<JournalRecord>::new());
        let next = journal.append(b"new arrival").unwrap();
        assert!(next > first);
        journal.commit().unwrap();
        journal.release_through(next).unwrap();
        drop(journal);
        let mut reopened = Journal::open(&path).unwrap();
        assert_eq!(reopened.durable(), next);
        assert!(reopened.append(&[]).unwrap() > next);
    }

    #[test]
    fn exhausted_sequences_refuse_append_without_changing_the_journal() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("journal");
        let mut encoded = Vec::new();
        encode_record(&mut encoded, u64::MAX, b"last sequence").unwrap();
        fs::write(&path, &encoded).unwrap();
        let mut journal = Journal::open(&path).unwrap();
        assert_eq!(journal.durable(), u64::MAX);
        assert!(matches!(
            journal.append(b"refused"),
            Err(JournalError::SequenceExhausted { highest: u64::MAX })
        ));
        assert_eq!(journal.bytes(), encoded.len() as u64);
        assert_eq!(
            journal.replay_from(0).unwrap(),
            vec![record(u64::MAX, b"last sequence")]
        );
    }

    #[test]
    fn checksum_protects_sequence_and_length_and_order_must_increase() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("journal");
        let mut encoded = Vec::new();
        encode_record(&mut encoded, 2, b"first").unwrap();
        let first_bytes = encoded.len();
        encode_record(&mut encoded, 1, b"out of order").unwrap();
        fs::write(&path, &encoded).unwrap();
        let journal = Journal::open(&path).unwrap();
        assert_eq!(journal.replay_from(0).unwrap(), vec![record(2, b"first")]);
        drop(journal);
        for field in [0, 8] {
            let mut damaged = encoded[..first_bytes].to_vec();
            damaged[field] ^= 1;
            fs::write(&path, damaged).unwrap();
            let journal = Journal::open(&path).unwrap();
            assert_eq!(journal.replay_from(0).unwrap(), Vec::<JournalRecord>::new());
            assert_eq!(journal.durable(), 0);
        }
    }

    #[test]
    fn releasing_a_record_smaller_than_its_checkpoint_reports_growth() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("journal");
        let mut journal = Journal::open(&path).unwrap();
        let sequence = journal.append(&[]).unwrap();
        journal.commit().unwrap();
        let before = journal.bytes();
        assert_eq!(before, 16);
        assert_eq!(journal.release_through(sequence).unwrap(), 8);
        assert_eq!(journal.bytes(), 24);
        assert_eq!(fs::metadata(&path).unwrap().len(), 24);
        assert_eq!(journal.release_through(sequence).unwrap(), 0);
        assert_eq!(journal.replay_from(0).unwrap(), Vec::<JournalRecord>::new());
        drop(journal);

        let mut reopened = Journal::open(&path).unwrap();
        assert_eq!(reopened.durable(), sequence);
        let next = reopened.append(b"x").unwrap();
        reopened.commit().unwrap();
        assert_eq!(reopened.bytes(), 41);
        assert_eq!(reopened.release_through(next).unwrap(), -17);
        assert_eq!(reopened.bytes(), 24);
    }

    #[test]
    fn replay_allocates_only_payloads_above_the_watermark() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("journal");
        let mut journal = Journal::open(&path).unwrap();
        let large_payload = vec![0xA5; 8usize.saturating_mul(1024).saturating_mul(1024)];
        assert_eq!(journal.append(&large_payload).unwrap(), 1);
        for sequence in 2u64..=129 {
            assert_eq!(journal.append(&sequence.to_le_bytes()).unwrap(), sequence);
        }
        journal.commit().unwrap();

        let mut allocated_lengths = Vec::new();
        let replayed = journal
            .replay_from_with_reserve(128, |payload, length| {
                allocated_lengths.push(length);
                reserve(payload, length)
            })
            .unwrap();
        let expected = vec![record(129, &129u64.to_le_bytes())];
        assert_eq!(replayed, expected);
        assert_eq!(allocated_lengths, vec![8]);
        assert_eq!(journal.replay_from(128).unwrap(), expected);

        allocated_lengths.clear();
        let replayed = journal
            .replay_from_with_reserve(u64::MAX, |payload, length| {
                allocated_lengths.push(length);
                reserve(payload, length)
            })
            .unwrap();
        assert_eq!(replayed, Vec::<JournalRecord>::new());
        assert_eq!(allocated_lengths, Vec::<usize>::new());
        assert_eq!(
            journal.replay_from(u64::MAX).unwrap(),
            Vec::<JournalRecord>::new()
        );
    }

    #[test]
    fn failed_commit_sync_keeps_the_group_staged_for_a_successful_retry() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("journal");
        let mut journal = Journal::open(&path).unwrap();
        let first = journal.append(b"committed").unwrap();
        journal.commit().unwrap();
        let committed_bytes = journal.committed_bytes;
        let committed = fs::read(&path).unwrap();
        let second = journal.append(b"second").unwrap();
        let third = journal.append(b"third").unwrap();
        let staged = journal.staged.clone();
        let bytes = journal.bytes();
        let mut expected_encoded = committed;
        expected_encoded.extend_from_slice(&staged);

        let result = journal.commit_with_sync(|file| {
            assert_eq!(file.metadata()?.len(), bytes);
            assert_eq!(fs::read(&path)?, expected_encoded);
            Err(io::Error::other("sync refused"))
        });
        match result {
            Err(JournalError::Io {
                operation,
                path: found,
                source,
            }) => {
                assert_eq!(operation, "sync commit of");
                assert_eq!(found, fs::canonicalize(&path).unwrap());
                assert_eq!(source.kind(), io::ErrorKind::Other);
                assert_eq!(source.to_string(), "sync refused");
            }
            other => panic!("expected commit sync refusal, found {other:?}"),
        }
        assert_eq!(journal.staged, staged);
        assert_eq!(journal.staged_sequence, third);
        assert_eq!(journal.durable(), first);
        assert_eq!(journal.committed_bytes, committed_bytes);
        assert_eq!(journal.bytes(), bytes);
        assert_eq!(
            journal.replay_from(0).unwrap(),
            vec![record(first, b"committed")]
        );

        let mut sync_calls = 0;
        assert_eq!(
            journal
                .commit_with_sync(|file| {
                    assert_eq!(file.metadata()?.len(), bytes);
                    assert_eq!(fs::read(&path)?, expected_encoded);
                    file.sync_all()?;
                    sync_calls += 1;
                    Ok(())
                })
                .unwrap(),
            third
        );
        assert_eq!(sync_calls, 1);
        assert_eq!(journal.staged, Vec::<u8>::new());
        assert_eq!(journal.durable(), third);
        assert_eq!(journal.committed_bytes, bytes);
        assert_eq!(
            journal
                .commit_with_sync(|_| panic!("empty group must not sync"))
                .unwrap(),
            third
        );
        drop(journal);

        let reopened = Journal::open(&path).unwrap();
        assert_eq!(reopened.durable(), third);
        assert_eq!(reopened.bytes(), bytes);
        assert_eq!(
            reopened.replay_from(0).unwrap(),
            vec![
                record(first, b"committed"),
                record(second, b"second"),
                record(third, b"third"),
            ]
        );
    }

    #[test]
    fn byte_count_overflow_reports_the_actual_count_and_increment() {
        let bytes = u64::MAX.saturating_sub(9);
        let additional = 37;
        assert!(matches!(add_bytes(bytes, additional),
            Err(JournalError::ByteCountOverflow { bytes: found, additional: increment })
            if found == bytes && increment == additional));
        assert_eq!(add_bytes(19, 37).unwrap(), 56);

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("journal");
        let mut journal = Journal::open(&path).unwrap();
        journal.bytes = bytes;
        assert!(matches!(journal.append(b"actual payload"),
            Err(JournalError::ByteCountOverflow { bytes: found, additional: 30 })
            if found == bytes));
        assert_eq!(journal.bytes(), bytes);
        assert_eq!(journal.staged, Vec::<u8>::new());
        assert_eq!(journal.durable(), 0);
        assert_eq!(journal.next_sequence.unwrap().get(), 1);
    }

    #[test]
    fn unaddressable_length_reports_the_requested_length() {
        let bytes = (isize::MAX as u64).checked_add(1).unwrap();
        assert!(matches!(addressable_length(bytes),
            Err(JournalError::LengthNotAddressable { bytes: found }) if found == bytes));
        assert_eq!(
            addressable_length(isize::MAX as u64).unwrap(),
            isize::MAX as usize
        );
        assert_eq!(addressable_length(17).unwrap(), 17);

        let mut encoded = Vec::new();
        assert_eq!(encode_record(&mut encoded, 1, b"x").unwrap(), 17);
        assert_eq!(encoded.len(), 17);
        assert_eq!(
            record_bytes(u32::MAX).unwrap(),
            u64::from(u32::MAX).checked_add(16).unwrap()
        );
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn oversized_payload_reports_the_actual_length_and_limit() {
        let length = (u32::MAX as usize).checked_add(37).unwrap();
        assert!(matches!(payload_length(length),
            Err(JournalError::PayloadTooLarge { found, maximum })
            if found == length && maximum == u32::MAX));
        assert_eq!(payload_length(u32::MAX as usize).unwrap(), u32::MAX);
    }

    #[test]
    fn allocation_refusal_reports_the_requested_reservation() {
        let mut encoded = vec![42];
        let additional = usize::MAX;
        assert!(matches!(reserve(&mut encoded, additional),
            Err(JournalError::Allocation { additional: found, .. }) if found == additional));
        assert_eq!(encoded, vec![42]);
    }

    #[test]
    fn replacements_use_uuid_sibling_names_and_remove_unpublished_files() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("journal");
        fs::write(&path, b"committed").unwrap();
        let (file, temporary) = create_replacement(&path).unwrap();
        assert_eq!(temporary.0.parent(), path.parent());
        let name = temporary.0.file_name().unwrap().to_str().unwrap();
        let identifier = name
            .strip_prefix("journal.")
            .unwrap()
            .strip_suffix(".tmp")
            .unwrap();
        assert_ne!(
            uuid::Uuid::parse_str(identifier).unwrap(),
            uuid::Uuid::nil()
        );
        assert_eq!(file.metadata().unwrap().len(), 0);
        let temporary_path = temporary.0.clone();
        assert!(temporary_path.exists());
        drop(file);
        drop(temporary);
        assert!(!temporary_path.exists());
        assert_eq!(fs::read(&path).unwrap(), b"committed");
    }
}
