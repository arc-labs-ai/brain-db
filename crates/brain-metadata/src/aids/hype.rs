//! Typed CRUD over the HyPE question-vector table in [`super::AidsCache`].
//!
//! Free functions over [`AidRead`] / [`AidWrite`] — the AID CACHE's
//! transactions, and not convertible from the row store's, so an aid cannot
//! be written back into `metadata.redb` by a caller that passes the wrong
//! handle. The two files commit separately, so an aid write is not atomic
//! with the write it describes; §4a's cache is what makes that acceptable,
//! and a reader that validates every hit against the owning memory row is
//! what makes it safe.
//!
//! A memory's generation record stores the hash of its text and neighborhood.

use std::collections::BTreeMap;
use std::ops::Bound::{self, Excluded, Included, Unbounded};

use brain_core::{MemoryId, VECTOR_DIM};
use redb::ReadableTable;

use super::tables::{
    HYPE_GENERATION_BYTES, HYPE_GENERATION_TABLE, HYPE_QUESTION_KEY_BYTES,
    HYPE_QUESTION_VECTORS_TABLE, HYPE_VECTOR_BYTES,
};
use super::{AidRead, AidWrite};
use crate::tables::memory_artifacts::{
    ArtifactQuestionSource, ArtifactSection, ArtifactSectionData,
};
use crate::tables::memory_payload::{ArtifactReader, ArtifactSectionError, MemoryPayloadError};

const QUESTION_ORDINAL_COUNT: usize = u8::MAX as usize + 1;

/// Errors from the HyPE CRUD layer.
#[derive(thiserror::Error, Debug)]
pub enum HypeOpError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),

    #[error(transparent)]
    Artifact(#[from] ArtifactSectionError),

    #[error("corrupt key in {table}: invalid length {len}")]
    CorruptKey { table: &'static str, len: usize },
}

/// Little-endian byte image of a question vector. Mirrors
/// `entity::ops::vector_to_bytes`; the table's fixed value size keeps the
/// dimensionality honest.
fn vector_to_bytes(vector: &[f32; VECTOR_DIM]) -> [u8; HYPE_VECTOR_BYTES] {
    let mut out = [0u8; HYPE_VECTOR_BYTES];
    for (i, v) in vector.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

/// Inverse of [`vector_to_bytes`].
fn bytes_to_vector(bytes: &[u8; HYPE_VECTOR_BYTES]) -> [f32; VECTOR_DIM] {
    let mut out = [0.0f32; VECTOR_DIM];
    for (i, slot) in out.iter_mut().enumerate() {
        let chunk: [u8; 4] = bytes[i * 4..(i + 1) * 4]
            .try_into()
            .expect("invariant: fixed slice");
        *slot = f32::from_le_bytes(chunk);
    }
    out
}

/// Build the key for one question ordinal in a memory revision.
fn row_key(
    memory_id: MemoryId,
    revision: u64,
    question_index: u8,
) -> [u8; HYPE_QUESTION_KEY_BYTES] {
    let mut key = [0u8; HYPE_QUESTION_KEY_BYTES];
    key[..16].copy_from_slice(&memory_id.to_be_bytes());
    key[16..24].copy_from_slice(&revision.to_be_bytes());
    key[24] = question_index;
    key
}

fn decode_key(key: &[u8]) -> Result<(MemoryId, u64, u8), HypeOpError> {
    let key: &[u8; HYPE_QUESTION_KEY_BYTES] =
        key.try_into().map_err(|_| HypeOpError::CorruptKey {
            table: "hype_question_vectors",
            len: key.len(),
        })?;
    let mut memory = [0u8; 16];
    memory.copy_from_slice(&key[..16]);
    let mut revision = [0u8; 8];
    revision.copy_from_slice(&key[16..24]);
    Ok((
        MemoryId::from_be_bytes(memory),
        u64::from_be_bytes(revision),
        key[24],
    ))
}

fn next_prefix(prefix: [u8; 16]) -> Option<[u8; 16]> {
    u128::from_be_bytes(prefix)
        .checked_add(1)
        .map(u128::to_be_bytes)
}

fn memory_range<'a>(
    prefix: &'a [u8; 16],
    next: &'a Option<[u8; 16]>,
) -> (Bound<&'a [u8]>, Bound<&'a [u8]>) {
    (
        Included(prefix.as_slice()),
        next.as_ref()
            .map_or(Unbounded, |end| Excluded(end.as_slice())),
    )
}

/// Persist a question vector. Writing revision `r` leaves only `r`'s vectors
/// for this memory. Writing an existing ordinal at `r` overwrites it.
pub fn hype_vector_put(
    wtxn: &AidWrite,
    memory_id: MemoryId,
    revision: u64,
    question_index: u8,
    vector: &[f32; VECTOR_DIM],
) -> Result<(), HypeOpError> {
    let prefix = memory_id.to_be_bytes();
    let next = next_prefix(prefix);
    let mut t = wtxn.inner().open_table(HYPE_QUESTION_VECTORS_TABLE)?;
    let mut stale = Vec::new();
    for entry in t.range(memory_range(&prefix, &next))? {
        let (key, _) = entry?;
        let (_, stored_revision, ordinal) = decode_key(key.value())?;
        if stored_revision != revision {
            stale.push(row_key(memory_id, stored_revision, ordinal));
        }
    }
    for key in stale {
        t.remove(key.as_slice())?;
    }
    t.insert(
        row_key(memory_id, revision, question_index).as_slice(),
        &vector_to_bytes(vector),
    )?;
    Ok(())
}

/// Whether the memory owns a HyPE vector at the requested artifact revision.
pub fn hype_has_vectors(
    rtxn: &AidRead,
    memory_id: MemoryId,
    revision: u64,
) -> Result<bool, HypeOpError> {
    let prefix = memory_id.to_be_bytes();
    let next = next_prefix(prefix);
    let t = rtxn.inner().open_table(HYPE_QUESTION_VECTORS_TABLE)?;
    let mut found = false;
    for entry in t.range(memory_range(&prefix, &next))? {
        let (key, _) = entry?;
        let (_, stored_revision, _) = decode_key(key.value())?;
        found |= stored_revision == revision;
    }
    Ok(found)
}

/// Retire everything HyPE holds for `memory_id`: every question vector, and the
/// generation record that describes them (FORGET cascade).
///
/// The generation record is removed in the same transaction as the vectors.
pub fn hype_vectors_delete_memory(
    wtxn: &AidWrite,
    memory_id: MemoryId,
) -> Result<usize, HypeOpError> {
    let prefix = memory_id.to_be_bytes();
    let next = next_prefix(prefix);
    let mut removed = 0usize;
    {
        let mut generations = wtxn.inner().open_table(HYPE_GENERATION_TABLE)?;
        if generations.remove(&prefix)?.is_some() {
            removed += 1;
        }
    }
    let mut t = wtxn.inner().open_table(HYPE_QUESTION_VECTORS_TABLE)?;
    for entry in t.extract_if(memory_range(&prefix, &next), |_, _| true)? {
        entry?;
        removed += 1;
    }
    Ok(removed)
}

/// The input identity of a memory's current HyPE question vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HypeGeneration {
    /// BLAKE3 hash of the text and neighborhood.
    pub input_hash: [u8; HYPE_GENERATION_BYTES],
}

impl HypeGeneration {
    /// The input identity for the generated questions.
    #[must_use]
    pub const fn current(input_hash: [u8; HYPE_GENERATION_BYTES]) -> Self {
        Self { input_hash }
    }
}

/// Read the generation record behind `memory_id`'s current HyPE questions, or
/// `None` when nothing has been generated for it. A cold cache reads as `None`
/// because opening the cache materialises this table empty, so an absent table
/// is a storage fault and is reported as one rather than as an empty generation
/// record.
pub fn hype_generation_get(
    rtxn: &AidRead,
    memory_id: MemoryId,
) -> Result<Option<HypeGeneration>, HypeOpError> {
    let t = rtxn.inner().open_table(HYPE_GENERATION_TABLE)?;
    let generation = t
        .get(&memory_id.to_be_bytes())?
        .map(|g| HypeGeneration::current(g.value()));
    Ok(generation)
}

/// Record what produced `memory_id`'s current HyPE questions.
///
/// One row per memory, overwritten on each regeneration. Written in the same
/// transaction that persists the question vectors, so a memory's record never
/// advances without its questions and never describes vectors it does not have.
pub fn hype_generation_put(
    wtxn: &AidWrite,
    memory_id: MemoryId,
    generation: HypeGeneration,
) -> Result<(), HypeOpError> {
    let mut t = wtxn.inner().open_table(HYPE_GENERATION_TABLE)?;
    t.insert(&memory_id.to_be_bytes(), &generation.input_hash)?;
    Ok(())
}

/// Whether the memory has questions generated from this input hash.
pub fn hype_generation_is_current(
    rtxn: &AidRead,
    memory_id: MemoryId,
    input_hash: [u8; 32],
) -> Result<bool, HypeOpError> {
    Ok(hype_generation_get(rtxn, memory_id)? == Some(HypeGeneration::current(input_hash)))
}

/// A committed question and its stored embedding.
#[derive(Debug)]
pub struct HypeStoredQuestion {
    pub ordinal: u8,
    pub source: ArtifactQuestionSource,
    pub text: String,
    pub vector: [f32; VECTOR_DIM],
}

/// Read up to 256 committed questions in ordinal order. The reader must be
/// scoped to the memory's space and the aid cache's namespace.
pub fn hype_question_vectors_by_memory(
    rtxn: &AidRead,
    artifacts: &ArtifactReader<'_>,
    memory_id: MemoryId,
    revision: u64,
) -> Result<Vec<HypeStoredQuestion>, HypeOpError> {
    match artifacts.questions_revision(memory_id) {
        Ok(Some(committed)) if committed == revision => {}
        Ok(_)
        | Err(ArtifactSectionError {
            source: MemoryPayloadError::NoRow,
            ..
        }) => {
            return Ok(Vec::new());
        }
        Err(error) => return Err(error.into()),
    }
    let Some(page) = artifacts.section(
        memory_id,
        ArtifactSection::Questions,
        QUESTION_ORDINAL_COUNT,
    )?
    else {
        return Ok(Vec::new());
    };
    let ArtifactSectionData::Questions(questions) = page.data else {
        return Err(ArtifactSectionError {
            section: ArtifactSection::Questions,
            source: MemoryPayloadError::Unreadable,
        }
        .into());
    };
    let mut by_ordinal = BTreeMap::new();
    for question in questions {
        if let Ok(ordinal) = u8::try_from(question.ordinal) {
            by_ordinal.insert(ordinal, question);
        }
    }

    let table = rtxn.inner().open_table(HYPE_QUESTION_VECTORS_TABLE)?;
    let first = row_key(memory_id, revision, 0);
    let last = row_key(memory_id, revision, u8::MAX);
    let mut stored = Vec::new();
    for entry in table.range(first.as_slice()..=last.as_slice())? {
        let (key, value) = entry?;
        let (_, _, ordinal) = decode_key(key.value())?;
        if let Some(question) = by_ordinal.remove(&ordinal) {
            stored.push(HypeStoredQuestion {
                ordinal,
                source: question.source,
                text: question.text,
                vector: bytes_to_vector(&value.value()),
            });
        }
    }
    Ok(stored)
}

/// One stored question: memory, revision, ordinal and vector.
pub type HypeRebuildRow = (MemoryId, u64, u8, [f32; VECTOR_DIM]);

/// Read the stored question vectors and their identities in key order.
pub fn hype_iter_all_vectors(rtxn: &AidRead) -> Result<Vec<HypeRebuildRow>, HypeOpError> {
    let mut out = Vec::new();
    hype_visit_vectors(rtxn, |row| {
        out.push(row);
        Ok::<(), HypeOpError>(())
    })?;
    Ok(out)
}

/// Visit stored question vectors in key order, decoding one row at a time.
///
/// # Errors
/// Returns the first table, row decoding, or visitor error.
pub fn hype_visit_vectors<E: From<HypeOpError>>(
    rtxn: &AidRead,
    mut visit: impl FnMut(HypeRebuildRow) -> Result<(), E>,
) -> Result<(), E> {
    let table = rtxn
        .inner()
        .open_table(HYPE_QUESTION_VECTORS_TABLE)
        .map_err(HypeOpError::from)?;
    for entry in table.iter().map_err(HypeOpError::from)? {
        let (key, value) = entry.map_err(HypeOpError::from)?;
        let (memory_id, revision, ordinal) = decode_key(key.value())?;
        visit((
            memory_id,
            revision,
            ordinal,
            bytes_to_vector(&value.value()),
        ))?;
    }
    Ok(())
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::aids::{AidsCache, AIDS_CACHE_FILE};
    use tempfile::TempDir;

    fn mem(slot: u64) -> MemoryId {
        MemoryId::pack(0, slot, 0)
    }

    fn vec_seed(seed: f32) -> [f32; VECTOR_DIM] {
        let mut v = [0.0f32; VECTOR_DIM];
        v[0] = seed;
        v
    }

    fn open() -> (TempDir, AidsCache) {
        let dir = TempDir::new().unwrap();
        let db = AidsCache::open(dir.path().join(AIDS_CACHE_FILE)).unwrap();
        (dir, db)
    }

    #[test]
    fn memories_question_vectors_by_memory() {
        use crate::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
        use crate::tables::memory::{MemoryMetadata, MemorySubject, MEMORIES_TABLE};
        use crate::tables::memory_artifacts::ArtifactQuestion;
        use crate::tables::memory_payload::{put_artifact_questions, MemoryKeying};
        use crate::{MetadataDb, RowScope};
        use brain_core::{MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier};
        use brain_storage::wal::Lsn;

        let (dir, cache) = open();
        let metadata = MetadataDb::open(dir.path().join("meta.redb")).unwrap();
        let keys = fixture_entity_keys();
        let namespace = NamespaceId::SYSTEM;
        let space = SpaceId::from([1; 16]);
        let scope = RowScope::new(namespace, space);
        let (a, b) = (mem(1), mem(2));
        let question = |ordinal, source, text: &str| ArtifactQuestion {
            ordinal,
            source,
            text: text.into(),
            answer: None,
        };
        use ArtifactQuestionSource::{Hyde, Turn};

        let write = metadata.write_txn().unwrap();
        let seed_memory = |id: MemoryId| {
            let row = MemoryMetadata::new_active(
                id,
                namespace,
                space,
                SessionId::from(0),
                id.slot(),
                id.version(),
                Some(MemorySubject::new(FIXTURE_SUBJECT).unwrap()),
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                0,
                1_000,
            );
            let keying = MemoryKeying::of_row(scope, &row).unwrap();
            write
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(id.to_be_bytes(), row)
                .unwrap();
            keying
        };
        let a_keying = seed_memory(a);
        let b_keying = seed_memory(b);
        put_artifact_questions(
            &write,
            Some(&keys),
            &a_keying,
            Lsn(1),
            vec![question(1, Hyde, "old")],
        )
        .unwrap();
        put_artifact_questions(
            &write,
            Some(&keys),
            &b_keying,
            Lsn(2),
            vec![question(1, Turn, "other memory")],
        )
        .unwrap();
        write.commit().unwrap();
        let write = cache.write_txn().unwrap();
        hype_vector_put(&write, a, 1, 1, &vec_seed(1.0)).unwrap();
        hype_vector_put(&write, b, 2, 1, &vec_seed(2.0)).unwrap();
        write.commit().unwrap();

        let old_vectors = cache.read_txn().unwrap();
        let read = metadata.read_txn().unwrap();
        let artifacts = ArtifactReader::open(&read, Some(&keys), scope).unwrap();
        let old = hype_question_vectors_by_memory(&old_vectors, &artifacts, a, 1).unwrap();
        assert_eq!(old.len(), 1);
        assert_eq!(old[0].text, "old");

        let write = metadata.write_txn().unwrap();
        put_artifact_questions(
            &write,
            Some(&keys),
            &a_keying,
            Lsn(2),
            vec![
                question(255, Turn, "later"),
                question(1, Hyde, "earlier"),
                question(2, Hyde, "text only"),
                question(257, Turn, "outside ordinal range"),
            ],
        )
        .unwrap();
        write.commit().unwrap();
        let read = metadata.read_txn().unwrap();
        let artifacts = ArtifactReader::open(&read, Some(&keys), scope).unwrap();
        assert!(
            hype_question_vectors_by_memory(&old_vectors, &artifacts, a, 1)
                .unwrap()
                .is_empty()
        );
        assert!(
            hype_question_vectors_by_memory(&old_vectors, &artifacts, a, 2)
                .unwrap()
                .is_empty()
        );
        drop(old_vectors);

        let write = cache.write_txn().unwrap();
        hype_vector_put(&write, a, 2, 255, &vec_seed(3.0)).unwrap();
        hype_vector_put(&write, a, 2, 1, &vec_seed(4.0)).unwrap();
        hype_vector_put(&write, a, 2, 3, &vec_seed(5.0)).unwrap();
        write.commit().unwrap();

        let vectors = cache.read_txn().unwrap();
        let stored = hype_question_vectors_by_memory(&vectors, &artifacts, a, 2).unwrap();
        assert_eq!(stored.len(), 2);
        assert_eq!(stored[0].ordinal, 1);
        assert!(matches!(stored[0].source, Hyde));
        assert_eq!(stored[0].text, "earlier");
        assert_eq!(stored[0].vector, vec_seed(4.0));
        assert_eq!(stored[1].ordinal, 255);
        assert!(matches!(stored[1].source, Turn));
        assert_eq!(stored[1].text, "later");
        assert_eq!(stored[1].vector, vec_seed(3.0));
        assert!(
            hype_question_vectors_by_memory(&vectors, &artifacts, mem(3), 2)
                .unwrap()
                .is_empty()
        );
        let unreadable = ArtifactReader::open(&read, None, scope).unwrap();
        assert!(matches!(
            hype_question_vectors_by_memory(&vectors, &unreadable, a, 2),
            Err(HypeOpError::Artifact(ArtifactSectionError {
                section: ArtifactSection::Questions,
                ..
            }))
        ));

        let mut malformed = row_key(a, 2, 1).to_vec();
        malformed.push(0);
        let write = cache.write_txn().unwrap();
        write
            .inner()
            .open_table(HYPE_QUESTION_VECTORS_TABLE)
            .unwrap()
            .insert(malformed.as_slice(), &vector_to_bytes(&vec_seed(6.0)))
            .unwrap();
        write.commit().unwrap();
        let vectors = cache.read_txn().unwrap();
        assert!(matches!(
            hype_question_vectors_by_memory(&vectors, &artifacts, a, 2),
            Err(HypeOpError::CorruptKey {
                table: "hype_question_vectors",
                len: 26
            })
        ));
    }

    #[test]
    fn memories_question_index_key() {
        let (_d, db) = open();
        let (a, b) = (mem(1), mem(2));
        let wtxn = db.write_txn().unwrap();
        for ordinal in 0..3 {
            hype_vector_put(&wtxn, a, 1, ordinal, &vec_seed(1.0)).unwrap();
        }
        hype_vector_put(&wtxn, b, 1, 0, &vec_seed(3.0)).unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        for ordinal in 0..2 {
            hype_vector_put(&wtxn, a, 2, ordinal, &vec_seed(2.0)).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert!(!hype_has_vectors(&rtxn, a, 1).unwrap());
        assert!(hype_has_vectors(&rtxn, a, 2).unwrap());
        assert!(hype_has_vectors(&rtxn, b, 1).unwrap());
        assert_eq!(
            hype_iter_all_vectors(&rtxn).unwrap(),
            vec![
                (a, 2, 0, vec_seed(2.0)),
                (a, 2, 1, vec_seed(2.0)),
                (b, 1, 0, vec_seed(3.0))
            ]
        );
        drop(rtxn);

        let wtxn = db.write_txn().unwrap();
        assert_eq!(hype_vectors_delete_memory(&wtxn, a).unwrap(), 2);
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            hype_iter_all_vectors(&rtxn).unwrap(),
            vec![(b, 1, 0, vec_seed(3.0))]
        );
    }

    #[test]
    fn memories_question_index_key_wrong_length_is_typed_corruption() {
        let (_d, db) = open();
        let id = mem(1);
        let mut malformed = [0u8; 17];
        malformed[..16].copy_from_slice(&id.to_be_bytes());
        let wtxn = db.write_txn().unwrap();
        wtxn.inner()
            .open_table(HYPE_QUESTION_VECTORS_TABLE)
            .unwrap()
            .insert(malformed.as_slice(), &vector_to_bytes(&vec_seed(1.0)))
            .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert!(matches!(
            hype_iter_all_vectors(&rtxn),
            Err(HypeOpError::CorruptKey {
                table: "hype_question_vectors",
                len: 17
            })
        ));
        assert!(matches!(
            hype_has_vectors(&rtxn, id, 1),
            Err(HypeOpError::CorruptKey {
                table: "hype_question_vectors",
                len: 17
            })
        ));
    }

    #[test]
    fn put_then_iter_round_trips() {
        let (_d, db) = open();
        let wtxn = db.write_txn().unwrap();
        hype_vector_put(&wtxn, mem(1), 1, 0, &vec_seed(0.5)).unwrap();
        hype_vector_put(&wtxn, mem(1), 1, 1, &vec_seed(0.7)).unwrap();
        hype_vector_put(&wtxn, mem(2), 1, 0, &vec_seed(0.9)).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let rows = hype_iter_all_vectors(&rtxn).unwrap();
        assert_eq!(rows.len(), 3);
        let mem1_count = rows.iter().filter(|(m, _, _, _)| *m == mem(1)).count();
        assert_eq!(mem1_count, 2, "memory 1 owns two question vectors");
        let (_, _, _, v) = rows.iter().find(|(m, _, _, _)| *m == mem(2)).unwrap();
        assert!((v[0] - 0.9).abs() < 1e-6, "vector round-trips");
    }

    #[test]
    fn has_vectors_reports_presence_per_memory() {
        let (_d, db) = open();
        let wtxn = db.write_txn().unwrap();
        hype_vector_put(&wtxn, mem(1), 1, 0, &vec_seed(0.5)).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert!(
            hype_has_vectors(&rtxn, mem(1), 1).unwrap(),
            "mem 1 has a vector"
        );
        assert!(
            !hype_has_vectors(&rtxn, mem(2), 1).unwrap(),
            "mem 2 has none — the idempotency gate must let it generate"
        );
    }

    #[test]
    fn delete_memory_removes_only_its_rows() {
        let (_d, db) = open();
        let wtxn = db.write_txn().unwrap();
        hype_vector_put(&wtxn, mem(1), 1, 0, &vec_seed(0.1)).unwrap();
        hype_vector_put(&wtxn, mem(1), 1, 1, &vec_seed(0.2)).unwrap();
        hype_vector_put(&wtxn, mem(2), 1, 0, &vec_seed(0.3)).unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        let removed = hype_vectors_delete_memory(&wtxn, mem(1)).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(removed, 2);

        let rtxn = db.read_txn().unwrap();
        let rows = hype_iter_all_vectors(&rtxn).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, mem(2), "only memory 2 survives");
    }

    #[test]
    fn the_generation_record_round_trips_and_absent_is_none() {
        let (_d, db) = open();
        // Absent table / row ⇒ None (never panics on a fresh db).
        let rtxn = db.read_txn().unwrap();
        assert!(hype_generation_get(&rtxn, mem(1)).unwrap().is_none());
        drop(rtxn);

        let wtxn = db.write_txn().unwrap();
        hype_generation_put(&wtxn, mem(1), HypeGeneration::current([7u8; 32])).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let stored = hype_generation_get(&rtxn, mem(1)).unwrap().expect("record");
        assert_eq!(stored.input_hash, [7u8; 32]);
        assert_eq!(
            hype_generation_get(&rtxn, mem(1)).unwrap(),
            Some(HypeGeneration::current([7u8; 32]))
        );
        assert!(
            hype_generation_get(&rtxn, mem(2)).unwrap().is_none(),
            "unrelated memory has no stored record"
        );
        drop(rtxn);

        // One row per memory: a regeneration overwrites it.
        let wtxn = db.write_txn().unwrap();
        hype_generation_put(&wtxn, mem(1), HypeGeneration::current([9u8; 32])).unwrap();
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            hype_generation_get(&rtxn, mem(1)).unwrap(),
            Some(HypeGeneration::current([9u8; 32]))
        );
    }

    #[test]
    fn unchanged_input_stays_current() {
        let (_d, db) = open();
        let input = [6u8; 32];
        let wtxn = db.write_txn().unwrap();
        hype_vector_put(&wtxn, mem(1), 1, 0, &vec_seed(0.4)).unwrap();
        hype_generation_put(&wtxn, mem(1), HypeGeneration::current(input)).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert!(
            hype_generation_is_current(&rtxn, mem(1), input).unwrap(),
            "matching input skips regeneration",
        );
        assert!(
            !hype_generation_is_current(&rtxn, mem(1), [7u8; 32]).unwrap(),
            "a changed memory or neighborhood still reopens the gate",
        );
        assert!(
            !hype_generation_is_current(&rtxn, mem(2), input).unwrap(),
            "a memory with no record is eligible",
        );
    }

    #[test]
    fn a_cold_gate_reads_as_not_current_rather_than_failing() {
        let (_d, db) = open();
        let rtxn = db.read_txn().unwrap();
        assert!(
            !hype_generation_is_current(&rtxn, mem(1), [0u8; 32]).unwrap(),
            "a cold cache skips nothing",
        );
    }

    #[test]
    fn put_is_idempotent_on_index() {
        let (_d, db) = open();
        let wtxn = db.write_txn().unwrap();
        hype_vector_put(&wtxn, mem(1), 1, 0, &vec_seed(0.1)).unwrap();
        hype_vector_put(&wtxn, mem(1), 1, 0, &vec_seed(0.2)).unwrap();
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        let rows = hype_iter_all_vectors(&rtxn).unwrap();
        assert_eq!(rows.len(), 1, "same (memory, revision, ordinal) overwrites");
        assert!((rows[0].3[0] - 0.2).abs() < 1e-6);
    }
}
