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

use brain_core::{MemoryId, VECTOR_DIM};
use redb::ReadableTable;

use super::tables::{
    HYPE_GENERATION_BYTES, HYPE_GENERATION_TABLE, HYPE_QUESTION_VECTORS_TABLE, HYPE_VECTOR_BYTES,
};
use super::{AidRead, AidWrite};

/// Errors from the HyPE CRUD layer.
#[derive(thiserror::Error, Debug)]
pub enum HypeOpError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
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

/// Build the 17-byte row key: `memory_id (16) ++ question_index (1)`.
fn row_key(memory_id: MemoryId, question_index: u8) -> [u8; 17] {
    let mut key = [0u8; 17];
    key[..16].copy_from_slice(&memory_id.to_be_bytes());
    key[16] = question_index;
    key
}

/// Persist one question vector for `memory_id` at slot `question_index`.
/// Idempotent on the (memory_id, index) key, so re-running extraction for
/// the same memory overwrites rather than duplicating.
pub fn hype_vector_put(
    wtxn: &AidWrite,
    memory_id: MemoryId,
    question_index: u8,
    vector: &[f32; VECTOR_DIM],
) -> Result<(), HypeOpError> {
    let bytes = vector_to_bytes(vector);
    let mut t = wtxn.inner().open_table(HYPE_QUESTION_VECTORS_TABLE)?;
    t.insert(&row_key(memory_id, question_index), &bytes)?;
    Ok(())
}

/// Whether `memory_id` already owns at least one HyPE question vector.
///
/// The write-time generator uses this to skip regeneration on re-ingest:
/// HyPE runs once per memory, gated on its OWN vector presence rather than
/// on the extraction audit row, so re-encoding an already-extracted memory
/// still generates its questions exactly once and never double-inserts
/// them into the live index.
pub fn hype_has_vectors(rtxn: &AidRead, memory_id: MemoryId) -> Result<bool, HypeOpError> {
    let prefix = memory_id.to_be_bytes();
    let lo = row_key(memory_id, 0);
    let hi = row_key(memory_id, u8::MAX);
    let t = rtxn.inner().open_table(HYPE_QUESTION_VECTORS_TABLE)?;
    for entry in t.range(lo..=hi)? {
        let (k, _) = entry?;
        if k.value()[..16] == prefix {
            return Ok(true);
        }
    }
    Ok(false)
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
    let lo = row_key(memory_id, 0);
    let hi = row_key(memory_id, u8::MAX);
    let mut removed = 0usize;
    {
        let mut generations = wtxn.inner().open_table(HYPE_GENERATION_TABLE)?;
        if generations.remove(&prefix)?.is_some() {
            removed += 1;
        }
    }
    let mut t = wtxn.inner().open_table(HYPE_QUESTION_VECTORS_TABLE)?;
    for entry in t.extract_if(lo..=hi, |key, _| key[..16] == prefix)? {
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

/// One row yielded by [`hype_iter_all_vectors`]: `(MemoryId, vector)`.
/// Several rows may share a `MemoryId` (one per generated question).
pub type HypeRebuildRow = (MemoryId, [f32; VECTOR_DIM]);

/// Iterate every stored question vector, returning `(MemoryId, vector)`
/// pairs in key order. The boot rebuild feeds these straight into a fresh
/// `HypeHnswIndex` — no LLM, no embedder.
pub fn hype_iter_all_vectors(rtxn: &AidRead) -> Result<Vec<HypeRebuildRow>, HypeOpError> {
    let t = rtxn.inner().open_table(HYPE_QUESTION_VECTORS_TABLE)?;
    let mut out = Vec::new();
    for entry in t.iter()? {
        let (k, v) = entry?;
        let key = k.value();
        let mut id_bytes = [0u8; 16];
        id_bytes.copy_from_slice(&key[..16]);
        out.push((
            MemoryId::from_be_bytes(id_bytes),
            bytes_to_vector(&v.value()),
        ));
    }
    Ok(out)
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
    fn put_then_iter_round_trips() {
        let (_d, db) = open();
        let wtxn = db.write_txn().unwrap();
        hype_vector_put(&wtxn, mem(1), 0, &vec_seed(0.5)).unwrap();
        hype_vector_put(&wtxn, mem(1), 1, &vec_seed(0.7)).unwrap();
        hype_vector_put(&wtxn, mem(2), 0, &vec_seed(0.9)).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let rows = hype_iter_all_vectors(&rtxn).unwrap();
        assert_eq!(rows.len(), 3);
        let mem1_count = rows.iter().filter(|(m, _)| *m == mem(1)).count();
        assert_eq!(mem1_count, 2, "memory 1 owns two question vectors");
        let (_, v) = rows.iter().find(|(m, _)| *m == mem(2)).unwrap();
        assert!((v[0] - 0.9).abs() < 1e-6, "vector round-trips");
    }

    #[test]
    fn has_vectors_reports_presence_per_memory() {
        let (_d, db) = open();
        let wtxn = db.write_txn().unwrap();
        hype_vector_put(&wtxn, mem(1), 0, &vec_seed(0.5)).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert!(
            hype_has_vectors(&rtxn, mem(1)).unwrap(),
            "mem 1 has a vector"
        );
        assert!(
            !hype_has_vectors(&rtxn, mem(2)).unwrap(),
            "mem 2 has none — the idempotency gate must let it generate"
        );
    }

    #[test]
    fn delete_memory_removes_only_its_rows() {
        let (_d, db) = open();
        let wtxn = db.write_txn().unwrap();
        hype_vector_put(&wtxn, mem(1), 0, &vec_seed(0.1)).unwrap();
        hype_vector_put(&wtxn, mem(1), 1, &vec_seed(0.2)).unwrap();
        hype_vector_put(&wtxn, mem(2), 0, &vec_seed(0.3)).unwrap();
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
        hype_vector_put(&wtxn, mem(1), 0, &vec_seed(0.4)).unwrap();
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
        hype_vector_put(&wtxn, mem(1), 0, &vec_seed(0.1)).unwrap();
        hype_vector_put(&wtxn, mem(1), 0, &vec_seed(0.2)).unwrap();
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        let rows = hype_iter_all_vectors(&rtxn).unwrap();
        assert_eq!(rows.len(), 1, "same (memory, index) overwrites");
        assert!((rows[0].1[0] - 0.2).abs() < 1e-6);
    }
}
