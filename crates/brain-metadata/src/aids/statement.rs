//! Typed CRUD over the per-space statement embedding table in
//! [`super::AidsCache`].
//!
//! The statement lane's own vectors: one row per statement, written by the
//! embed worker, read by the statement lane's exact scan of one space (§5).
//! Mirrors [`super::question`], one vector per statement instead of several.

use brain_core::{StatementId, VECTOR_DIM};
use redb::ReadableTable;

use super::tables::{STATEMENT_VECTORS_TABLE, STATEMENT_VECTOR_BYTES};
use super::{AidRead, AidWrite};

/// Errors from the statement embedding CRUD layer.
#[derive(thiserror::Error, Debug)]
pub enum StatementVectorOpError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
}

fn encode(vector: &[f32; VECTOR_DIM]) -> [u8; STATEMENT_VECTOR_BYTES] {
    let mut out = [0u8; STATEMENT_VECTOR_BYTES];
    for (chunk, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(vector) {
        *chunk = v.to_le_bytes();
    }
    out
}

fn decode(bytes: &[u8; STATEMENT_VECTOR_BYTES]) -> [f32; VECTOR_DIM] {
    let mut out = [0.0f32; VECTOR_DIM];
    for (v, chunk) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *v = f32::from_le_bytes(*chunk);
    }
    out
}

/// Store `statement_id`'s embedding, replacing any earlier one.
pub fn statement_vector_put(
    wtxn: &AidWrite,
    statement_id: StatementId,
    vector: &[f32; VECTOR_DIM],
) -> Result<(), StatementVectorOpError> {
    let mut t = wtxn.inner().open_table(STATEMENT_VECTORS_TABLE)?;
    t.insert(&statement_id.to_bytes(), &encode(vector))?;
    Ok(())
}

/// `statement_id`'s stored embedding, if any.
pub fn statement_vector_get(
    rtxn: &AidRead,
    statement_id: StatementId,
) -> Result<Option<[f32; VECTOR_DIM]>, StatementVectorOpError> {
    let t = rtxn.inner().open_table(STATEMENT_VECTORS_TABLE)?;
    Ok(t.get(&statement_id.to_bytes())?.map(|v| decode(&v.value())))
}

/// Drop `statement_id`'s embedding. Returns whether one was stored.
pub fn statement_vector_delete(
    wtxn: &AidWrite,
    statement_id: StatementId,
) -> Result<bool, StatementVectorOpError> {
    let mut t = wtxn.inner().open_table(STATEMENT_VECTORS_TABLE)?;
    let removed = t.remove(&statement_id.to_bytes())?.is_some();
    Ok(removed)
}

/// Every stored statement embedding of this space, in key order.
pub fn statement_vectors_iter(
    rtxn: &AidRead,
) -> Result<Vec<(StatementId, [f32; VECTOR_DIM])>, StatementVectorOpError> {
    let t = rtxn.inner().open_table(STATEMENT_VECTORS_TABLE)?;
    let mut out = Vec::new();
    for entry in t.iter()? {
        let (k, v) = entry?;
        out.push((StatementId::from_bytes(k.value()), decode(&v.value())));
    }
    Ok(out)
}
