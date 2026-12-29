//! The three tables `aids.cache` holds.
//!
//! The generation record and its vectors share the cache lifetime.

use redb::TableDefinition;

/// Bytes per persisted question vector: `VECTOR_DIM` little-endian `f32`
/// lanes. A row of any other length is re-derived rather than decoded.
pub const HYPE_VECTOR_BYTES: usize = brain_core::VECTOR_DIM * core::mem::size_of::<f32>();

/// Memory ID (16 bytes), revision (8 bytes), and question ordinal (1 byte).
pub const HYPE_QUESTION_KEY_BYTES: usize = 25;

/// Keys encode the memory ID and revision in big-endian order, followed by
/// the ordinal. Values hold a little-endian `[f32; VECTOR_DIM]` byte image.
pub const HYPE_QUESTION_VECTORS_TABLE: TableDefinition<
    'static,
    &'static [u8],
    [u8; HYPE_VECTOR_BYTES],
> = TableDefinition::new("hype_question_vectors");

/// Bytes in a BLAKE3 input hash.
pub const HYPE_GENERATION_BYTES: usize = 32;

/// Memory ID (16 bytes) to BLAKE3 hash of the text and neighborhood.
/// Generation is skipped when the stored hash matches the current input.
pub const HYPE_GENERATION_TABLE: TableDefinition<'static, [u8; 16], [u8; HYPE_GENERATION_BYTES]> =
    TableDefinition::new("hype_generation");

/// Bytes per persisted statement-question vector.
pub const STATEMENT_QUESTION_VECTOR_BYTES: usize =
    brain_core::VECTOR_DIM * core::mem::size_of::<f32>();

/// Bytes per stored VALUE: a leading `slot` byte followed by the
/// little-endian `[f32; VECTOR_DIM]` vector image. The slot records which
/// slot of the reified fact the question leaves unbound — and therefore
/// answers — so the read path projects that slot rather than always the
/// object.
pub const STATEMENT_QUESTION_VALUE_BYTES: usize = 1 + STATEMENT_QUESTION_VECTOR_BYTES;

/// `StatementId.to_bytes() ++ [question_index]` (17 bytes) →
/// `[slot] ++ little-endian [f32; VECTOR_DIM]` byte image.
pub const STATEMENT_QUESTION_VECTORS_TABLE: TableDefinition<
    'static,
    [u8; 17],
    [u8; STATEMENT_QUESTION_VALUE_BYTES],
> = TableDefinition::new("statement_question_vectors");

/// Create all three tables so a read on a cold cache finds them empty rather
/// than absent.
///
/// # Errors
/// redb failure.
pub fn materialize(wtxn: &super::AidWrite) -> Result<(), super::AidsCacheError> {
    let wtxn = wtxn.inner();
    let _ = wtxn.open_table(HYPE_QUESTION_VECTORS_TABLE)?;
    let _ = wtxn.open_table(HYPE_GENERATION_TABLE)?;
    let _ = wtxn.open_table(STATEMENT_QUESTION_VECTORS_TABLE)?;
    Ok(())
}

/// Remove every row from all three tables, returning how many went.
///
/// # Errors
/// redb failure.
pub fn clear_all(wtxn: &super::AidWrite) -> Result<usize, super::AidsCacheError> {
    use redb::ReadableTable;
    let wtxn = wtxn.inner();
    let mut removed = 0usize;
    {
        let mut t = wtxn.open_table(HYPE_QUESTION_VECTORS_TABLE)?;
        let keys: Vec<Vec<u8>> = t
            .iter()?
            .map(|e| e.map(|(k, _)| k.value().to_vec()))
            .collect::<Result<_, _>>()?;
        removed += keys.len();
        for key in keys {
            t.remove(key.as_slice())?;
        }
    }
    {
        let mut t = wtxn.open_table(HYPE_GENERATION_TABLE)?;
        let keys: Vec<[u8; 16]> = t
            .iter()?
            .map(|e| e.map(|(k, _)| k.value()))
            .collect::<Result<_, _>>()?;
        removed += keys.len();
        for key in keys {
            t.remove(&key)?;
        }
    }
    {
        let mut t = wtxn.open_table(STATEMENT_QUESTION_VECTORS_TABLE)?;
        let keys: Vec<[u8; 17]> = t
            .iter()?
            .map(|e| e.map(|(k, _)| k.value()))
            .collect::<Result<_, _>>()?;
        removed += keys.len();
        for key in keys {
            t.remove(&key)?;
        }
    }
    Ok(removed)
}

/// How many aid rows the cache holds, across all three tables.
///
/// # Errors
/// redb failure.
pub fn count_all(rtxn: &super::AidRead) -> Result<usize, super::AidsCacheError> {
    use redb::ReadableTable;
    let rtxn = rtxn.inner();
    let mut total = 0usize;
    for entry in rtxn.open_table(HYPE_QUESTION_VECTORS_TABLE)?.iter()? {
        entry?;
        total += 1;
    }
    for entry in rtxn.open_table(HYPE_GENERATION_TABLE)?.iter()? {
        entry?;
        total += 1;
    }
    for entry in rtxn.open_table(STATEMENT_QUESTION_VECTORS_TABLE)?.iter()? {
        entry?;
        total += 1;
    }
    Ok(total)
}
