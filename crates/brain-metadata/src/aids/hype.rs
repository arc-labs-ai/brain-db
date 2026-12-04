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
//! Generation is gated on [`HypeGeneration`]: a memory's stored questions are
//! current only for the extractor version that produced them and the exact
//! `(text, neighborhood)` pair it read, so a bumped
//! [`HYPE_EXTRACTOR_VERSION`] reopens the gate on every memory.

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
/// The record never outlives the vectors it gates. One that did would answer
/// "already generated" about vectors that no longer exist, and the memory would
/// hold no aids until its text, its neighborhood or the extractor version
/// moved — the drop that never refills, at per-memory granularity. This is the
/// only function that removes a memory's question vectors, so every path that
/// retires them — erasure phase 1, a space purge, `FORGET`, slot reclaim — gets
/// that property from here and cannot forget to ask for it.
///
/// Returns the number of rows removed, the generation record counted among
/// them. No-op on a memory that owns neither. A record written for an input the
/// generator answered with no usable question is a record with no vectors, and
/// it is removed here like any other.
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
    // Collect keys first (the range borrow can't coexist with remove).
    let mut keys: Vec<[u8; 17]> = Vec::new();
    for entry in t.range(lo..=hi)? {
        let (k, _) = entry?;
        let key = k.value();
        if key[..16] == prefix {
            keys.push(key);
        }
    }
    removed += keys.len();
    for key in keys {
        t.remove(&key)?;
    }
    Ok(removed)
}

/// The HyPE generator's version.
///
/// Bumped whenever a change to the generator would produce different questions
/// from the same input — the prompt, the parse, the question count, the family
/// of questions asked. It is half of every stored generation record, so a bump
/// reopens the gate on every memory: aids a prior version derived are
/// regenerated on the next pass rather than kept. The LLM response cache keys
/// on the same number, so a bumped version never reads a reply the previous
/// one paid for.
pub const HYPE_EXTRACTOR_VERSION: u32 = 1;

/// What produced a memory's current HyPE question vectors.
///
/// Both halves decide: the stored questions are current only for the extractor
/// version that wrote them and for the exact `(text, neighborhood)` pair that
/// version read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HypeGeneration {
    /// The generator version that produced the stored questions.
    pub extractor_version: u32,
    /// blake3 of the `(text, neighborhood)` pair the generator read.
    pub input_hash: [u8; 32],
}

impl HypeGeneration {
    /// A record stamped with the generator version running now.
    #[must_use]
    pub const fn current(input_hash: [u8; 32]) -> Self {
        Self {
            extractor_version: HYPE_EXTRACTOR_VERSION,
            input_hash,
        }
    }

    /// Stored image: a 4-byte big-endian extractor version, then the hash.
    fn to_bytes(self) -> [u8; HYPE_GENERATION_BYTES] {
        let mut out = [0u8; HYPE_GENERATION_BYTES];
        out[..4].copy_from_slice(&self.extractor_version.to_be_bytes());
        out[4..].copy_from_slice(&self.input_hash);
        out
    }

    /// Inverse of [`Self::to_bytes`].
    fn from_bytes(bytes: &[u8; HYPE_GENERATION_BYTES]) -> Self {
        let mut version = [0u8; 4];
        version.copy_from_slice(&bytes[..4]);
        let mut input_hash = [0u8; 32];
        input_hash.copy_from_slice(&bytes[4..]);
        Self {
            extractor_version: u32::from_be_bytes(version),
            input_hash,
        }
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
        .map(|g| HypeGeneration::from_bytes(&g.value()));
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
    t.insert(&memory_id.to_be_bytes(), &generation.to_bytes())?;
    Ok(())
}

/// Whether `memory_id`'s stored HyPE questions are the ones this build would
/// generate from `input_hash`.
///
/// The generation gate, and the only thing that skips generation. It answers
/// `false` — regenerate — when the memory's text or neighborhood has moved,
/// when the extractor version has moved, and on a cold cache. The extractor
/// version is folded in here rather than supplied by the caller, so no caller
/// can gate on the input alone.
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

    /// Extractor versions that are not this build's, in both directions: a
    /// bump and a rollback both mean the stored aids came from another
    /// generator.
    fn other_extractor_versions() -> [u32; 2] {
        [
            HYPE_EXTRACTOR_VERSION.wrapping_add(1),
            HYPE_EXTRACTOR_VERSION.wrapping_sub(1),
        ]
    }

    #[test]
    fn the_generation_record_round_trips_both_halves_and_absent_is_none() {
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
        assert_eq!(stored.extractor_version, HYPE_EXTRACTOR_VERSION);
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

    /// An extractor version bump invalidates the aids it should: the memory's
    /// text and neighborhood have not moved, so only the version can reopen
    /// the gate — and it does.
    #[test]
    fn aids_derived_by_another_extractor_version_are_not_current() {
        let input = [5u8; 32];
        for version in other_extractor_versions() {
            let (_d, db) = open();
            let wtxn = db.write_txn().unwrap();
            hype_vector_put(&wtxn, mem(1), 0, &vec_seed(0.4)).unwrap();
            hype_generation_put(
                &wtxn,
                mem(1),
                HypeGeneration {
                    extractor_version: version,
                    input_hash: input,
                },
            )
            .unwrap();
            wtxn.commit().unwrap();

            let rtxn = db.read_txn().unwrap();
            assert!(
                !hype_generation_is_current(&rtxn, mem(1), input).unwrap(),
                "aids stamped extractor version {version} must not gate this \
                 build's generation",
            );
        }
    }

    /// And it invalidates nothing it should not: same version, same input, no
    /// regeneration and no LLM call.
    #[test]
    fn an_unchanged_memory_at_this_extractor_version_stays_current() {
        let (_d, db) = open();
        let input = [6u8; 32];
        let wtxn = db.write_txn().unwrap();
        hype_vector_put(&wtxn, mem(1), 0, &vec_seed(0.4)).unwrap();
        hype_generation_put(&wtxn, mem(1), HypeGeneration::current(input)).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert!(
            hype_generation_is_current(&rtxn, mem(1), input).unwrap(),
            "same extractor version and same input: nothing to regenerate",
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
