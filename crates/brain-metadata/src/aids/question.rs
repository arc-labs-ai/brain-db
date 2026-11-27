//! Typed CRUD over the statement question-bridge vector table in
//! [`super::AidsCache`].
//!
//! Free functions over the AID CACHE's [`AidRead`] / [`AidWrite`], which the
//! row store's transactions cannot be converted into. Mirrors
//! [`super::hype`], keyed by `StatementId` instead of `MemoryId`.

use brain_core::{Slot, StatementId, VECTOR_DIM};
use redb::ReadableTable;

use super::{AidRead, AidWrite};

use super::tables::{STATEMENT_QUESTION_VALUE_BYTES, STATEMENT_QUESTION_VECTORS_TABLE};

/// Errors from the statement question-bridge CRUD layer.
#[derive(thiserror::Error, Debug)]
pub enum StatementQuestionOpError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
}

/// Encode a stored value: `[slot] ++ little-endian [f32; VECTOR_DIM]`.
fn value_to_bytes(slot: Slot, vector: &[f32; VECTOR_DIM]) -> [u8; STATEMENT_QUESTION_VALUE_BYTES] {
    let mut out = [0u8; STATEMENT_QUESTION_VALUE_BYTES];
    out[0] = slot.as_u8();
    let vec_bytes = &mut out[1..];
    for (i, v) in vector.iter().enumerate() {
        vec_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

/// Inverse of [`value_to_bytes`]. An unrecognized slot byte falls back to
/// [`Slot::Object`] rather than dropping the point — a corrupt tag should
/// still yield an object-slot question (the historical behavior), not lose
/// recall.
fn bytes_to_value(bytes: &[u8; STATEMENT_QUESTION_VALUE_BYTES]) -> (Slot, [f32; VECTOR_DIM]) {
    let slot = Slot::from_u8(bytes[0]).unwrap_or(Slot::Object);
    let vec_bytes = &bytes[1..];
    let mut vector = [0.0f32; VECTOR_DIM];
    for (i, out) in vector.iter_mut().enumerate() {
        let chunk: [u8; 4] = vec_bytes[i * 4..(i + 1) * 4]
            .try_into()
            .expect("invariant: fixed slice");
        *out = f32::from_le_bytes(chunk);
    }
    (slot, vector)
}

/// Build the 17-byte row key: `statement_id (16) ++ question_index (1)`.
fn row_key(statement_id: StatementId, question_index: u8) -> [u8; 17] {
    let mut key = [0u8; 17];
    key[..16].copy_from_slice(&statement_id.to_bytes());
    key[16] = question_index;
    key
}

/// Persist one question vector for `statement_id` at row `question_index`,
/// tagged with the `slot` of the reified fact the question leaves unbound.
/// Idempotent on the (statement_id, index) key.
pub fn statement_question_put(
    wtxn: &AidWrite,
    statement_id: StatementId,
    question_index: u8,
    slot: Slot,
    vector: &[f32; VECTOR_DIM],
) -> Result<(), StatementQuestionOpError> {
    let bytes = value_to_bytes(slot, vector);
    let mut t = wtxn.inner().open_table(STATEMENT_QUESTION_VECTORS_TABLE)?;
    t.insert(&row_key(statement_id, question_index), &bytes)?;
    Ok(())
}

/// Whether `statement_id` already owns at least one question vector. The
/// embed worker uses this to skip regeneration on re-drain — generation is
/// gated on its OWN vector presence, so a re-queued statement still
/// generates its questions exactly once.
pub fn statement_question_has_vectors(
    rtxn: &AidRead,
    statement_id: StatementId,
) -> Result<bool, StatementQuestionOpError> {
    let prefix = statement_id.to_bytes();
    let lo = row_key(statement_id, 0);
    let hi = row_key(statement_id, u8::MAX);
    let t = rtxn.inner().open_table(STATEMENT_QUESTION_VECTORS_TABLE)?;
    for entry in t.range(lo..=hi)? {
        let (k, _) = entry?;
        if k.value()[..16] == prefix {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Delete every question vector owned by `statement_id`. Returns the
/// number of rows removed.
///
/// Called where the IN-RAM retirement of the same points happens — the
/// writer's post-commit side effects, which are the one site that already
/// enumerates every tombstoned and superseded statement and holds the store
/// the aid cache hangs off. The row store's own tombstone and supersede
/// functions no longer reach these rows, because they cannot: the aid cache
/// is a different file and a different transaction.
///
/// So this table CAN hold a point for a statement that is no longer current,
/// in the window between a retirement and the cache write that follows it,
/// and after a crash inside that window. Two things make that harmless, and
/// both are load-bearing: the read path validates every bridge hit against
/// the statement row, and the boot rebuild drops a row whose statement is
/// gone or retired instead of inserting it.
pub fn statement_question_delete(
    wtxn: &AidWrite,
    statement_id: StatementId,
) -> Result<usize, StatementQuestionOpError> {
    let prefix = statement_id.to_bytes();
    let lo = row_key(statement_id, 0);
    let hi = row_key(statement_id, u8::MAX);
    let mut t = wtxn.inner().open_table(STATEMENT_QUESTION_VECTORS_TABLE)?;
    let mut keys: Vec<[u8; 17]> = Vec::new();
    for entry in t.range(lo..=hi)? {
        let (k, _) = entry?;
        let key = k.value();
        if key[..16] == prefix {
            keys.push(key);
        }
    }
    let removed = keys.len();
    for key in keys {
        t.remove(&key)?;
    }
    Ok(removed)
}

/// One row yielded by [`statement_question_iter_all`]:
/// `(StatementId, Slot, vector)`. Several rows may share a `StatementId`
/// (and even a `StatementId` may own several slots).
pub type StatementQuestionRebuildRow = (StatementId, Slot, [f32; VECTOR_DIM]);

/// Iterate every stored question vector in key order, decoding each row's
/// slot tag. The boot rebuild feeds these straight into a fresh
/// `StatementQuestionHnswIndex` — no embedder, no templating.
pub fn statement_question_iter_all(
    rtxn: &AidRead,
) -> Result<Vec<StatementQuestionRebuildRow>, StatementQuestionOpError> {
    let t = rtxn.inner().open_table(STATEMENT_QUESTION_VECTORS_TABLE)?;
    let mut out = Vec::new();
    for entry in t.iter()? {
        let (k, v) = entry?;
        let key = k.value();
        let mut id_bytes = [0u8; 16];
        id_bytes.copy_from_slice(&key[..16]);
        let (slot, vector) = bytes_to_value(&v.value());
        out.push((StatementId::from_bytes(id_bytes), slot, vector));
    }
    Ok(out)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::aids::{AidsCache, AIDS_CACHE_FILE};
    use tempfile::TempDir;

    fn sid(seed: u8) -> StatementId {
        let mut b = [0u8; 16];
        b[0] = seed;
        StatementId::from_bytes(b)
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

    fn rows_for(db: &AidsCache, id: StatementId) -> usize {
        let rtxn = db.read_txn().unwrap();
        statement_question_iter_all(&rtxn)
            .unwrap()
            .into_iter()
            .filter(|(row_id, _, _)| *row_id == id)
            .count()
    }

    #[test]
    fn put_iter_has_delete_round_trip() {
        let (_d, db) = open();
        let wtxn = db.write_txn().unwrap();
        statement_question_put(&wtxn, sid(1), 0, Slot::Object, &vec_seed(0.5)).unwrap();
        statement_question_put(&wtxn, sid(1), 1, Slot::Time, &vec_seed(0.7)).unwrap();
        statement_question_put(&wtxn, sid(2), 0, Slot::Subject, &vec_seed(0.9)).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert_eq!(statement_question_iter_all(&rtxn).unwrap().len(), 3);
        assert!(statement_question_has_vectors(&rtxn, sid(1)).unwrap());
        assert!(!statement_question_has_vectors(&rtxn, sid(3)).unwrap());
        drop(rtxn);

        let wtxn = db.write_txn().unwrap();
        assert_eq!(statement_question_delete(&wtxn, sid(1)).unwrap(), 2);
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert!(!statement_question_has_vectors(&rtxn, sid(1)).unwrap());
        assert!(statement_question_has_vectors(&rtxn, sid(2)).unwrap());
    }

    #[test]
    fn put_reads_back_slot_and_vector() {
        let (_d, db) = open();
        let wtxn = db.write_txn().unwrap();
        statement_question_put(&wtxn, sid(1), 0, Slot::Object, &vec_seed(0.11)).unwrap();
        statement_question_put(&wtxn, sid(1), 1, Slot::Subject, &vec_seed(0.22)).unwrap();
        statement_question_put(&wtxn, sid(1), 2, Slot::Time, &vec_seed(0.33)).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let rows = statement_question_iter_all(&rtxn).unwrap();
        // Key order is by (statement_id, question_index), so rows are in
        // the insertion order above for a single statement.
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].1, Slot::Object);
        assert!((rows[0].2[0] - 0.11).abs() < 1e-6);
        assert_eq!(rows[1].1, Slot::Subject);
        assert!((rows[1].2[0] - 0.22).abs() < 1e-6);
        assert_eq!(rows[2].1, Slot::Time);
        assert!((rows[2].2[0] - 0.33).abs() < 1e-6);
    }

    #[test]
    fn delete_returns_zero_for_a_statement_with_no_vectors() {
        let (_d, db) = open();
        let wtxn = db.write_txn().unwrap();
        for index in 0..3 {
            statement_question_put(&wtxn, sid(2), index, Slot::Object, &vec_seed(index as f32))
                .unwrap();
        }
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        assert_eq!(statement_question_delete(&wtxn, sid(1)).unwrap(), 0);
        wtxn.commit().unwrap();

        assert_eq!(rows_for(&db, sid(2)), 3);
    }

    #[test]
    fn delete_is_idempotent_and_returns_zero_on_the_second_run() {
        let (_d, db) = open();
        let wtxn = db.write_txn().unwrap();
        for index in 0..3 {
            statement_question_put(&wtxn, sid(1), index, Slot::Object, &vec_seed(index as f32))
                .unwrap();
        }
        for index in 0..2 {
            statement_question_put(&wtxn, sid(2), index, Slot::Subject, &vec_seed(index as f32))
                .unwrap();
        }
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        assert_eq!(statement_question_delete(&wtxn, sid(1)).unwrap(), 3);
        wtxn.commit().unwrap();
        let wtxn = db.write_txn().unwrap();
        assert_eq!(statement_question_delete(&wtxn, sid(1)).unwrap(), 0);
        wtxn.commit().unwrap();

        assert_eq!(rows_for(&db, sid(2)), 2);
    }

    #[test]
    fn delete_keeps_neighbouring_statement_ids() {
        let (_d, db) = open();
        let wtxn = db.write_txn().unwrap();
        for index in 0..2 {
            statement_question_put(&wtxn, sid(1), index, Slot::Object, &vec_seed(index as f32))
                .unwrap();
        }
        for index in 0..4 {
            statement_question_put(&wtxn, sid(2), index, Slot::Object, &vec_seed(index as f32))
                .unwrap();
        }
        for index in 0..2 {
            statement_question_put(&wtxn, sid(3), index, Slot::Object, &vec_seed(index as f32))
                .unwrap();
        }
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        assert_eq!(statement_question_delete(&wtxn, sid(2)).unwrap(), 4);
        wtxn.commit().unwrap();

        assert_eq!(rows_for(&db, sid(1)), 2);
        assert_eq!(rows_for(&db, sid(3)), 2);
        let rtxn = db.read_txn().unwrap();
        assert_eq!(statement_question_iter_all(&rtxn).unwrap().len(), 4);
    }

    #[test]
    fn delete_includes_the_last_question_index() {
        let (_d, db) = open();
        let wtxn = db.write_txn().unwrap();
        statement_question_put(&wtxn, sid(1), 0, Slot::Object, &vec_seed(0.1)).unwrap();
        statement_question_put(&wtxn, sid(1), u8::MAX, Slot::Object, &vec_seed(0.2)).unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        assert_eq!(statement_question_delete(&wtxn, sid(1)).unwrap(), 2);
        wtxn.commit().unwrap();

        assert_eq!(rows_for(&db, sid(1)), 0);
    }
}
