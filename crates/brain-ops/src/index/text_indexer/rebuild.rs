//! Index rebuild worker.
//!
//! Recovers one namespace's tantivy indexes from that namespace's own
//! authoritative redb tables when the open path reports
//! `IndexStatus::NeedsRebuild` — a fresh directory, corrupt segments, missing
//! files, or a schema-version mismatch. A rebuild reads one store and swaps
//! one namespace's directory, so no other tenant's documents are at stake.
//!
//! ## v1 simplifications
//!
//! - **Memory text rebuild is content-complete.** The memory text
//!   lives in `TEXTS_TABLE` (keyed by memory id); space / kind /
//!   created_at come from `MEMORIES_TABLE`. Rebuild reconstructs
//!   every active memory's lexical doc from authoritative storage,
//!   so the lexical lane survives a restart without re-ingestion.
//! - **Statement text rebuild is content-complete** because
//!   `StatementMetadata.object_blob` carries the encoded
//!   `StatementObject`, and `subject_name` / `predicate_name`
//!   are reconstructible via the entity + predicate tables.
//! - **Startup-only.** Rebuild assumes the live writer is not
//!   running (i.e. the shard hasn't reached the
//!   `spawn_*_text_indexer_local` step yet). Hot rebuild is
//!   post-v1.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use brain_core::{StatementKind, StatementObject, StatementValue, SubjectRef};
use brain_index::{
    build_analyzer, expanded_memory_body, memory_text_schema, schema_payload_json,
    statements_schema, LexicalScope, BRAIN_TOKENIZER_NAME, TANTIVY_OLD_SUFFIX,
    TANTIVY_REBUILD_SUFFIX,
};
use brain_metadata::tables::entity::ENTITIES_TABLE;
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::tables::memory_artifacts::MEMORY_ARTIFACTS_TABLE;
use brain_metadata::tables::predicate::PREDICATES_TABLE;
use brain_metadata::tables::statement::{decode_object, STATEMENTS_TABLE};
use brain_metadata::tables::text::TEXTS_TABLE;
use brain_metadata::MetadataDb;
use redb::ReadableTable;
use tantivy::{Index, IndexWriter, TantivyDocument, TantivyError};
use thiserror::Error;

const REBUILD_SUFFIX: &str = TANTIVY_REBUILD_SUFFIX;
const OLD_SUFFIX: &str = TANTIVY_OLD_SUFFIX;
const COMMIT_CHUNK: usize = 1024;

#[derive(Debug, Clone)]
pub struct RebuildReport {
    pub scope: LexicalScope,
    pub rows_processed: u64,
    pub duration: Duration,
}

#[derive(Debug, Error)]
pub enum RebuildError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("tantivy: {0}")]
    Tantivy(#[from] TantivyError),
    #[error("metadata: {0}")]
    Metadata(String),
}

/// Rebuild one namespace's `memory_text.tantivy/`. Iterates
/// `MEMORIES_TABLE` (active rows only) and joins against
/// `TEXTS_TABLE` for the text body and `MEMORY_ARTIFACTS_TABLE` for persisted
/// HyPE questions, projecting each to the memory-text lexical schema.
/// It rebuilds one namespace's index from that namespace's own store, and the
/// swap at the end therefore touches no other tenant's documents.
pub fn rebuild_memory_text(
    dirs: &dyn brain_index::LexicalDirs,
    namespace: brain_core::NamespaceId,
    metadata: &MetadataDb,
) -> Result<RebuildReport, RebuildError> {
    rebuild_memory_text_from(dirs, namespace, &[metadata])
}

/// [`rebuild_memory_text`] over every store a namespace's rows live in: one
/// per space. The index is rebuilt once, from all of them.
///
/// # Errors
/// As [`rebuild_memory_text`].
pub fn rebuild_memory_text_from(
    dirs: &dyn brain_index::LexicalDirs,
    namespace: brain_core::NamespaceId,
    stores: &[&MetadataDb],
) -> Result<RebuildReport, RebuildError> {
    rebuild_with(
        &dirs.dir(namespace, LexicalScope::MemoryText),
        memory_text_schema(),
        LexicalScope::MemoryText,
        |writer, rebuild_index| {
            let mut rows = 0;
            for metadata in stores {
                rows += iterate_memories(writer, rebuild_index, metadata)?;
            }
            Ok(rows)
        },
    )
}

/// Iterate `MEMORIES_TABLE`, join `TEXTS_TABLE`, and index every
/// active memory's lexical doc. Doc shape mirrors the live indexer
/// (`text_indexer::memory`): `memory_id` (key bytes), expanded `text`
/// followed by persisted HyPE questions,
/// `space_id` (bytes), `kind` (u64), `created_at` (unix ms).
fn iterate_memories(
    writer: &mut IndexWriter,
    index: &Index,
    metadata: &MetadataDb,
) -> Result<u64, RebuildError> {
    let schema = index.schema();
    let memory_id_field = schema
        .get_field("memory_id")
        .map_err(|e| RebuildError::Metadata(format!("memory_id: {e}")))?;
    let text_field = schema
        .get_field("text")
        .map_err(|e| RebuildError::Metadata(format!("text: {e}")))?;
    let space_id_field = schema
        .get_field("space_id")
        .map_err(|e| RebuildError::Metadata(format!("space_id: {e}")))?;
    let kind_field = schema
        .get_field("kind")
        .map_err(|e| RebuildError::Metadata(format!("kind: {e}")))?;
    let created_at_field = schema
        .get_field("created_at")
        .map_err(|e| RebuildError::Metadata(format!("created_at: {e}")))?;
    let session_field = schema
        .get_field("session")
        .map_err(|e| RebuildError::Metadata(format!("session: {e}")))?;

    let rtxn = metadata
        .read_txn()
        .map_err(|e| RebuildError::Metadata(format!("read_txn: {e}")))?;
    let memories = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| RebuildError::Metadata(format!("open MEMORIES_TABLE: {e}")))?;
    let texts = rtxn
        .open_table(TEXTS_TABLE)
        .map_err(|e| RebuildError::Metadata(format!("open TEXTS_TABLE: {e}")))?;
    // A data set where no memory ever produced a write-artifact bundle has no
    // such table, and every memory then rebuilds from its text alone. The
    // open itself is a refusal rather than a shrug: a table that exists and
    // will not open is not a store with no bundles.
    let artifacts = match rtxn.open_table(MEMORY_ARTIFACTS_TABLE) {
        Ok(t) => Some(t),
        Err(redb::TableError::TableDoesNotExist(_)) => None,
        Err(e) => {
            return Err(RebuildError::Metadata(format!(
                "open MEMORY_ARTIFACTS_TABLE: {e}"
            )))
        }
    };
    // Both payloads are sealed under each memory's own subject's data key.
    // This sweep spans every space in the store, so each row is keyed by its
    // own scope — see `memory_payload::open_of_row`.
    let subject_keys = metadata.subject_keys();

    let mut count: u64 = 0;
    let mut chunk: usize = 0;
    for entry in memories
        .iter()
        .map_err(|e| RebuildError::Metadata(format!("memories iter: {e}")))?
    {
        let (key, value) = entry.map_err(|e| RebuildError::Metadata(format!("row read: {e}")))?;
        let meta = value.value();
        if !meta.is_active() {
            continue;
        }
        let key_bytes = key.value();
        let text_guard = texts
            .get(&key_bytes)
            .map_err(|e| RebuildError::Metadata(format!("text get: {e}")))?;
        let Some(text_guard) = text_guard else {
            // Active memory with no text row — shouldn't happen, but
            // skip rather than fail the whole rebuild.
            continue;
        };
        // A text that exists and does not open refuses the whole rebuild. An
        // index rebuilt with an erased subject's memories silently dropped
        // would be a lexical index that disagrees with the rows, and nothing
        // downstream could tell which.
        let opened = brain_metadata::tables::memory_payload::open_of_row(
            subject_keys,
            &meta,
            brain_metadata::MemoryPayloadClass::Text,
            &text_guard.value(),
        )
        .map_err(|e| RebuildError::Metadata(format!("text unreadable: {e}")))?;
        let text = String::from_utf8_lossy(&opened).into_owned();
        let artifact_stored = match artifacts.as_ref() {
            Some(table) => table
                .get(&key_bytes)
                .map_err(|e| RebuildError::Metadata(format!("artifact get: {e}")))?
                .map(|g| g.value()),
            None => None,
        };
        let questions = match artifact_stored {
            None => Vec::new(),
            Some(stored) => {
                let bundle = brain_metadata::tables::memory_payload::open_of_row(
                    subject_keys,
                    &meta,
                    brain_metadata::MemoryPayloadClass::Artifacts,
                    &stored,
                )
                .map_err(|e| RebuildError::Metadata(format!("artifact unreadable: {e}")))?;
                serde_json::from_slice::<brain_protocol::envelope::response::EncodeStageArtifact>(
                    &bundle,
                )
                .map_or_else(|_| Vec::new(), |artifact| artifact.hype_questions)
            }
        };
        let body = expanded_memory_body(&text, &questions);

        let mut doc = TantivyDocument::default();
        doc.add_bytes(memory_id_field, &key_bytes);
        doc.add_text(text_field, &body);
        doc.add_bytes(space_id_field, &meta.space_id_bytes);
        doc.add_u64(kind_field, u64::from(meta.kind));
        doc.add_u64(created_at_field, meta.created_at_unix_nanos / 1_000_000);
        doc.add_u64(session_field, meta.session_id);
        writer.add_document(doc)?;

        count += 1;
        chunk += 1;
        if chunk >= COMMIT_CHUNK {
            writer.commit()?;
            chunk = 0;
        }
    }

    Ok(count)
}

/// Rebuild one namespace's `statements.tantivy/`. Iterates
/// `STATEMENTS_TABLE` and joins against `ENTITIES_TABLE` (subject
/// canonical_name) + `PREDICATES_TABLE` (predicate name), then
/// projects the row to the lexical-index schema.
/// It rebuilds one namespace's index from that namespace's own store, and the
/// swap at the end therefore touches no other tenant's documents.
pub fn rebuild_statements(
    dirs: &dyn brain_index::LexicalDirs,
    namespace: brain_core::NamespaceId,
    metadata: &MetadataDb,
) -> Result<RebuildReport, RebuildError> {
    rebuild_statements_from(dirs, namespace, metadata, &[metadata])
}

/// [`rebuild_statements`] over every store a namespace's rows live in, with
/// predicate names read from `schema_store`, the namespace's `ns.meta`.
///
/// # Errors
/// As [`rebuild_statements`].
pub fn rebuild_statements_from(
    dirs: &dyn brain_index::LexicalDirs,
    namespace: brain_core::NamespaceId,
    schema_store: &MetadataDb,
    stores: &[&MetadataDb],
) -> Result<RebuildReport, RebuildError> {
    rebuild_with(
        &dirs.dir(namespace, LexicalScope::StatementText),
        statements_schema(),
        LexicalScope::StatementText,
        |writer, rebuild_index| {
            let mut rows = 0;
            for metadata in stores {
                rows += iterate_statements(writer, rebuild_index, schema_store, metadata)?;
            }
            Ok(rows)
        },
    )
}

fn rebuild_with<F>(
    live: &Path,
    schema: tantivy::schema::Schema,
    scope: LexicalScope,
    iterate_and_index: F,
) -> Result<RebuildReport, RebuildError>
where
    F: FnOnce(&mut IndexWriter, &Index) -> Result<u64, RebuildError>,
{
    let started = Instant::now();
    let rebuild_dir = path_with_suffix(live, REBUILD_SUFFIX);
    let old_dir = path_with_suffix(live, OLD_SUFFIX);

    // Step 1: truncate stale rebuild dir.
    if rebuild_dir.exists() {
        std::fs::remove_dir_all(&rebuild_dir)?;
    }
    std::fs::create_dir_all(&rebuild_dir)?;

    // Steps 2-3: open + register tokenizer.
    let index = Index::create_in_dir(&rebuild_dir, schema)?;
    index
        .tokenizers()
        .register(BRAIN_TOKENIZER_NAME, build_analyzer());

    // Steps 4-6: iterate, write, final commit + stamp payload.
    let mut writer = index.writer_with_num_threads(1, super::writer_heap::bytes())?;
    let rows = iterate_and_index(&mut writer, &index)?;
    let mut prepared = writer.prepare_commit()?;
    prepared.set_payload(&schema_payload_json());
    prepared.commit()?;
    drop(writer);
    drop(index);

    // Steps 7-8: atomic swap.
    if live.exists() {
        if old_dir.exists() {
            std::fs::remove_dir_all(&old_dir)?;
        }
        std::fs::rename(live, &old_dir)?;
    }
    std::fs::rename(&rebuild_dir, live)?;
    if old_dir.exists() {
        std::fs::remove_dir_all(&old_dir)?;
    }

    Ok(RebuildReport {
        scope,
        rows_processed: rows,
        duration: started.elapsed(),
    })
}

fn path_with_suffix(p: &Path, suffix: &str) -> PathBuf {
    let mut buf = p.as_os_str().to_owned();
    buf.push(suffix);
    PathBuf::from(buf)
}

// ---------------------------------------------------------------------------
// Statement iteration with entity + predicate joins.
// ---------------------------------------------------------------------------

fn iterate_statements(
    writer: &mut IndexWriter,
    index: &Index,
    schema_store: &MetadataDb,
    metadata: &MetadataDb,
) -> Result<u64, RebuildError> {
    // A statement's indexed subject and object strings are entity names, and
    // an entity name lives on a per-subject mention. Without the space's key
    // source there is nothing to render, so the rebuild refuses rather than
    // writing blank subject names over a live index.
    let keys = metadata
        .entity_keys()
        .map_err(|e| RebuildError::Metadata(format!("entity keys: {e}")))?;
    let schema = index.schema();
    let statement_id_field = schema
        .get_field("statement_id")
        .map_err(|e| RebuildError::Metadata(format!("statement_id: {e}")))?;
    let subject_name_field = schema
        .get_field("subject_name")
        .map_err(|e| RebuildError::Metadata(format!("subject_name: {e}")))?;
    let predicate_name_field = schema
        .get_field("predicate_name")
        .map_err(|e| RebuildError::Metadata(format!("predicate_name: {e}")))?;
    let predicate_id_field = schema
        .get_field("predicate_id")
        .map_err(|e| RebuildError::Metadata(format!("predicate_id: {e}")))?;
    let object_text_field = schema
        .get_field("object_text")
        .map_err(|e| RebuildError::Metadata(format!("object_text: {e}")))?;
    let kind_field = schema
        .get_field("kind")
        .map_err(|e| RebuildError::Metadata(format!("kind: {e}")))?;
    let bucket_field = schema
        .get_field("confidence_bucket")
        .map_err(|e| RebuildError::Metadata(format!("bucket: {e}")))?;
    let extracted_at_field = schema
        .get_field("extracted_at")
        .map_err(|e| RebuildError::Metadata(format!("extracted_at: {e}")))?;
    let space_id_field = schema
        .get_field("space_id")
        .map_err(|e| RebuildError::Metadata(format!("space_id: {e}")))?;
    let session_field = schema
        .get_field("session")
        .map_err(|e| RebuildError::Metadata(format!("session: {e}")))?;

    let rtxn = metadata
        .read_txn()
        .map_err(|e| RebuildError::Metadata(format!("read_txn: {e}")))?;
    let stmts = rtxn
        .open_table(STATEMENTS_TABLE)
        .map_err(|e| RebuildError::Metadata(format!("open STATEMENTS_TABLE: {e}")))?;
    let _entities = rtxn
        .open_table(ENTITIES_TABLE)
        .map_err(|e| RebuildError::Metadata(format!("open ENTITIES_TABLE: {e}")))?;
    // Predicate names are schema, read from the namespace's own store.
    let schema_rtxn = schema_store
        .read_txn()
        .map_err(|e| RebuildError::Metadata(format!("read_txn: {e}")))?;
    let predicates = schema_rtxn
        .open_table(PREDICATES_TABLE)
        .map_err(|e| RebuildError::Metadata(format!("open PREDICATES_TABLE: {e}")))?;

    let mut count: u64 = 0;
    let mut chunk: usize = 0;

    for entry in stmts
        .iter()
        .map_err(|e| RebuildError::Metadata(format!("stmts iter: {e}")))?
    {
        let row = entry.map_err(|e| RebuildError::Metadata(format!("row read: {e}")))?;
        let (_key, value) = row;
        let stmt = value.value();

        // Skip tombstoned statements — lexical layer carries only
        // live rows.
        if stmt.tombstoned != 0 {
            continue;
        }

        // Subject canonical_name: only for resolved Entity subjects.
        // SubjectRef::Pending statements are skipped (no canonical
        // name to index against).
        let subject_canonical_name = match decode_subject(&stmt) {
            SubjectRef::Entity(_) => {
                let id = brain_core::EntityId::from(stmt.subject_entity_bytes);
                let rendered = brain_metadata::entity::ops::entity_rendered_name(&rtxn, keys, id)
                    .map_err(|e| RebuildError::Metadata(format!("entity name: {e}")))?;
                // An unnamed entity — every mention archived or sealed under
                // a destroyed key — has no subject string to index against,
                // so its statements stay out of the lexical index.
                let Some(name) = rendered else {
                    continue;
                };
                name.canonical_name
            }
            // Memory + Pending subjects have no entity canonical name to
            // index against — skip them from the statement text index.
            SubjectRef::Memory(_) | SubjectRef::Pending(_) => continue,
        };

        let predicate_record = predicates
            .get(&stmt.predicate_id)
            .map_err(|e| RebuildError::Metadata(format!("predicate get: {e}")))?;
        let Some(pred_guard) = predicate_record else {
            // Orphan statement — skip rather than fail the rebuild.
            tracing::warn!(
                target: "brain_ops::text_indexer::rebuild",
                predicate_id = stmt.predicate_id,
                "predicate row missing during statement rebuild; skipping",
            );
            continue;
        };
        let predicate = pred_guard.value();
        let predicate_name = predicate.name.clone();

        let object_text = object_text_from_blob(&stmt.object_blob, &rtxn, keys);

        let kind = StatementKind::from_u8(stmt.kind);

        let mut doc = TantivyDocument::default();
        doc.add_bytes(statement_id_field, &stmt.statement_id_bytes);
        doc.add_text(subject_name_field, &subject_canonical_name);
        doc.add_text(predicate_name_field, &predicate_name);
        doc.add_u64(predicate_id_field, u64::from(stmt.predicate_id));
        doc.add_text(object_text_field, &object_text);
        doc.add_u64(kind_field, u64::from(kind.as_u8()));
        doc.add_u64(
            bucket_field,
            u64::from(brain_metadata::tables::statement::confidence_bucket(
                stmt.confidence,
            )),
        );
        doc.add_u64(extracted_at_field, stmt.extracted_at_unix_nanos / 1_000_000);
        doc.add_bytes(space_id_field, &stmt.space_id_bytes);
        doc.add_u64(session_field, stmt.session_id);
        writer.add_document(doc)?;

        count += 1;
        chunk += 1;
        if chunk >= COMMIT_CHUNK {
            writer.commit()?;
            chunk = 0;
        }
    }

    Ok(count)
}

fn decode_subject(row: &brain_metadata::tables::statement::StatementMetadata) -> SubjectRef {
    match row.subject_kind {
        0 => SubjectRef::Entity(brain_core::EntityId::from(row.subject_entity_bytes)),
        2 => SubjectRef::Memory(brain_core::MemoryId::from_raw(u128::from_be_bytes(
            row.subject_entity_bytes,
        ))),
        _ => SubjectRef::Pending(brain_core::AuditId::from(row.subject_entity_bytes)),
    }
}

fn object_text_from_blob(
    blob: &[u8],
    rtxn: &redb::ReadTransaction,
    keys: &dyn brain_metadata::tables::entity_mention::EntityKeys,
) -> String {
    let Some(object) = decode_object(blob) else {
        return String::new();
    };
    match object {
        StatementObject::Value(StatementValue::Text(s)) => s,
        StatementObject::Value(StatementValue::Integer(n)) => n.to_string(),
        StatementObject::Value(StatementValue::Float(f)) => f.to_string(),
        StatementObject::Value(StatementValue::Bool(b)) => b.to_string(),
        StatementObject::Value(StatementValue::UnixNanos(n)) => n.to_string(),
        StatementObject::Value(StatementValue::Blob(_)) => String::new(),
        StatementObject::Entity(id) => {
            brain_metadata::entity::ops::entity_rendered_name(rtxn, keys, id)
                .ok()
                .flatten()
                .map(|n| n.canonical_name)
                .unwrap_or_default()
        }
        StatementObject::Memory(_) | StatementObject::Statement(_) => String::new(),
    }
}

#[cfg(test)]
mod tests;
