//! The tables `aids.cache` holds.
//!
//! All three were rows in `metadata.redb` until §2's file was built. They are
//! plaintext, keyed on an id with no subject in it, and derived — which is
//! exactly the combination that made them §2's worst entry while they sat in
//! the row store: inside **I2**'s declared snapshot set, reached by no key,
//! and claimed by §9a phase 2 to have been both shredded and dropped when
//! neither was true.
//!
//! ## The generation record moves with the vectors, and it has to
//!
//! [`HYPE_GENERATION_TABLE`] is the generator's own gate: a memory is skipped
//! only when its stored record names both the extractor version running now
//! and the recomputed `(text, neighborhood)` hash. A changed memory, a changed
//! neighborhood and a bumped extractor version each reopen the gate. Left
//! behind in the row store the record would outlive the vectors it gates, and
//! a dropped cache would then never refill — the gate would say "already
//! generated" about vectors that no longer exist. A cache whose drop is not
//! recoverable is not a cache, so the gate is part of the cache and is dropped
//! with it.

use redb::TableDefinition;

/// Bytes per persisted question vector: `VECTOR_DIM` little-endian `f32`
/// lanes. A row of any other length is re-derived rather than decoded.
pub const HYPE_VECTOR_BYTES: usize = brain_core::VECTOR_DIM * core::mem::size_of::<f32>();

/// `MemoryId.to_be_bytes() ++ [question_index]` (17 bytes) →
/// little-endian `[f32; VECTOR_DIM]` byte image. One row per generated
/// question; several rows share a memory's 16-byte prefix, so a memory owns
/// a contiguous run that a range scan rebuilds from and a range delete
/// retires.
pub const HYPE_QUESTION_VECTORS_TABLE: TableDefinition<'static, [u8; 17], [u8; HYPE_VECTOR_BYTES]> =
    TableDefinition::new("hype_question_vectors");

/// Bytes per stored generation record: a 4-byte big-endian extractor version
/// followed by the 32-byte `(text, neighborhood)` hash.
pub const HYPE_GENERATION_BYTES: usize = 4 + 32;

/// `MemoryId.to_be_bytes()` (16 bytes) → the generation record behind this
/// memory's current HyPE questions: the extractor version that produced them
/// and the blake3 hash of the `(text, neighborhood)` pair it read.
///
/// One row per memory, overwritten on every regeneration, so the record always
/// describes the vectors actually stored. The write-time refresh worker
/// regenerates unless the stored record matches the extractor version running
/// now AND the recomputed hash: a changed memory, a changed neighborhood and a
/// bumped extractor version each reopen the gate, and only a match on both
/// skips the LLM. An absent row means eligible, which is what makes a dropped
/// cache refill.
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

/// Bytes per stored statement embedding: `VECTOR_DIM` little-endian `f32`.
pub const STATEMENT_VECTOR_BYTES: usize = brain_core::VECTOR_DIM * core::mem::size_of::<f32>();

/// `StatementId.to_bytes()` (16 bytes) → the statement's embedding, the
/// little-endian `[f32; VECTOR_DIM]` image of its rendered embed text.
///
/// The statement lane's vectors, per space. Derived from the statement's text
/// by the embed worker, so it is an aid like the others here: plaintext,
/// droppable, never in the snapshot set, and refilled by requeueing the
/// space's live statements when it is found empty.
pub const STATEMENT_VECTORS_TABLE: TableDefinition<
    'static,
    [u8; 16],
    [u8; STATEMENT_VECTOR_BYTES],
> = TableDefinition::new("statement_vectors");

/// Create every table so a read on a cold cache finds them empty rather
/// than absent.
///
/// # Errors
/// redb failure.
pub fn materialize(wtxn: &super::AidWrite) -> Result<(), super::AidsCacheError> {
    let wtxn = wtxn.inner();
    let _ = wtxn.open_table(HYPE_QUESTION_VECTORS_TABLE)?;
    let _ = wtxn.open_table(HYPE_GENERATION_TABLE)?;
    let _ = wtxn.open_table(STATEMENT_QUESTION_VECTORS_TABLE)?;
    let _ = wtxn.open_table(STATEMENT_VECTORS_TABLE)?;
    Ok(())
}

/// Remove every row from every table, returning how many went.
///
/// # Errors
/// redb failure.
pub fn clear_all(wtxn: &super::AidWrite) -> Result<usize, super::AidsCacheError> {
    use redb::ReadableTable;
    let wtxn = wtxn.inner();
    let mut removed = 0usize;
    {
        let mut t = wtxn.open_table(HYPE_QUESTION_VECTORS_TABLE)?;
        let keys: Vec<[u8; 17]> = t
            .iter()?
            .map(|e| e.map(|(k, _)| k.value()))
            .collect::<Result<_, _>>()?;
        removed += keys.len();
        for key in keys {
            t.remove(&key)?;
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
    {
        let mut t = wtxn.open_table(STATEMENT_VECTORS_TABLE)?;
        let keys: Vec<[u8; 16]> = t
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

/// How many aid rows the cache holds, across every table.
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
    for entry in rtxn.open_table(STATEMENT_VECTORS_TABLE)?.iter()? {
        entry?;
        total += 1;
    }
    Ok(total)
}
