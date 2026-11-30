//! The archive of Offloaded spaces (§8c, §11a).
//!
//! An Offloaded space's rows leave the shard's own disk for an archive store
//! laid out like an object-store bucket, Hive-partitioned so a scope prune is
//! a path prune:
//!
//! ```text
//! <archive root>/ns=<namespace id>/space=<space ord>/part-00000.parquet
//!                                                   /_SUCCESS
//! ```
//!
//! The Parquet file holds **every row of every table** the space's store
//! held, as redb stored it (`table`, `key`, `value`) — lossless, so restore
//! writes back the same store. The `value` column carries each payload as the
//! §9a ciphertext, verbatim: destroying a subject's data key reaches the
//! archive without rewriting it. For memory rows the scope columns a query in
//! place needs (`memory_id`, `created_at_unix_nanos`, `kind`, `subject`) are
//! also written decoded; they are the row's plaintext scope metadata, the
//! residue **I4** registers for the archive's non-payload columns.
//!
//! Beside it, one **typed dataset per operator-queried table** — §11a's
//! "every column": `memories.parquet`, `statements.parquet`,
//! `entities.parquet`, `relations.parquet`, `sessions.parquet` and
//! `edges.parquet`, each with one Parquet column per field of the row type
//! (scalars typed; ids and digests as bytes). A sealed payload is a binary
//! column holding the ciphertext verbatim — a memory's text and vector
//! (`text_ciphertext`, `vector_ciphertext`, the stored payload rows) and a
//! relation's properties — so the typed files carry nothing a subject key
//! does not already cover. Restore reads only the lossless rows.
//!
//! `_SUCCESS` is written last, after every file has been read back and
//! checked, so a partial export is never mistaken for an archive. It records
//! the row count, a BLAKE3 over every `(table, key, value)`, and each typed
//! dataset's row count and file digest.
//!
//! The store is a trait so an object store can replace the local directory;
//! the local one writes each object by temp file, fsync and rename.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use brain_metadata::tables::raw_rows::{self, RawRow};
use parquet::data_type::{ByteArray, ByteArrayType, DoubleType, Int32Type, Int64Type};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::writer::SerializedFileWriter;
use parquet::record::Field;
use parquet::schema::parser::parse_message_type;

/// Where archived objects live: a bucket of keyed objects.
pub trait ArchiveStore: Send + Sync {
    /// Write `bytes` under `key`, replacing any object there.
    ///
    /// # Errors
    /// The write failed.
    fn put(&self, key: &str, bytes: &[u8]) -> std::io::Result<()>;
    /// The object under `key`, if any.
    ///
    /// # Errors
    /// The read failed.
    fn get(&self, key: &str) -> std::io::Result<Option<Vec<u8>>>;
    /// The keys under `prefix`.
    ///
    /// # Errors
    /// The listing failed.
    fn list(&self, prefix: &str) -> std::io::Result<Vec<String>>;
    /// Delete every object under `prefix`.
    ///
    /// # Errors
    /// A delete failed.
    fn delete_prefix(&self, prefix: &str) -> std::io::Result<()>;
}

/// An archive store in a local directory.
#[derive(Debug, Clone)]
pub struct LocalArchive {
    root: PathBuf,
}

impl LocalArchive {
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Arc<Self> {
        Arc::new(Self { root: root.into() })
    }

    /// The directory the store is rooted at.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }
}

impl ArchiveStore for LocalArchive {
    fn put(&self, key: &str, bytes: &[u8]) -> std::io::Result<()> {
        use std::io::Write as _;
        let path = self.root.join(key);
        let dir = path.parent().unwrap_or(&self.root);
        std::fs::create_dir_all(dir)?;
        let tmp = path.with_extension("tmp");
        {
            let mut file = std::fs::File::create(&tmp)?;
            file.write_all(bytes)?;
            file.sync_all()?;
        }
        std::fs::rename(&tmp, &path)?;
        std::fs::File::open(dir)?.sync_all()
    }

    fn get(&self, key: &str) -> std::io::Result<Option<Vec<u8>>> {
        match std::fs::read(self.root.join(key)) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn list(&self, prefix: &str) -> std::io::Result<Vec<String>> {
        let dir = self.root.join(prefix);
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e),
        };
        let mut keys = Vec::new();
        for entry in entries {
            let name = entry?.file_name().to_string_lossy().into_owned();
            keys.push(format!("{prefix}/{name}"));
        }
        keys.sort();
        Ok(keys)
    }

    fn delete_prefix(&self, prefix: &str) -> std::io::Result<()> {
        match std::fs::remove_dir_all(self.root.join(prefix)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    }
}

/// The archive store's directory under a shard root. A local bucket for
/// now; an object store replaces it behind [`ArchiveStore`].
pub const ARCHIVE_DIR: &str = "archive";

/// The shard's archive store.
#[must_use]
pub fn shard_archive(shard_root: &Path) -> Arc<LocalArchive> {
    LocalArchive::new(shard_root.join(ARCHIVE_DIR))
}

/// The partition one space's archive lives under.
#[must_use]
pub fn partition(namespace: u32, space_ord: u16) -> String {
    format!("ns={namespace}/space={space_ord}")
}

const PART: &str = "part-00000.parquet";
const SUCCESS: &str = "_SUCCESS";
/// The space's slot arena (§2, part of I2's snapshot set), carried verbatim
/// beside the rows: slot metadata only, no payload.
const ARENA: &str = brain_storage::layout::VECTORS_ARENA_FILE;

const SCHEMA: &str = "
message space_archive {
  REQUIRED BYTE_ARRAY table (UTF8);
  REQUIRED BYTE_ARRAY key;
  REQUIRED BYTE_ARRAY value;
  OPTIONAL BYTE_ARRAY memory_id;
  OPTIONAL INT64 created_at_unix_nanos;
  OPTIONAL INT32 kind;
  OPTIONAL BYTE_ARRAY subject;
}";

/// What `_SUCCESS` records about a complete archive.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Manifest {
    pub rows: u64,
    pub digest: String,
    /// BLAKE3 of the space's `vectors.arena`, when it had one.
    #[serde(default)]
    pub arena_digest: Option<String>,
    /// Each typed dataset written: its name (`<name>.parquet`), row count
    /// and the BLAKE3 of its file.
    #[serde(default)]
    pub datasets: std::collections::BTreeMap<String, DatasetDigest>,
}

/// One typed dataset's entry in `_SUCCESS`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DatasetDigest {
    pub rows: u64,
    pub digest: String,
}

/// One archived row, as read in place.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ArchivedRow {
    pub table: String,
    pub key_hex: String,
    pub value_bytes: usize,
    pub memory_id_hex: Option<String>,
    pub created_at_unix_nanos: Option<i64>,
    pub kind: Option<i32>,
    pub subject_hex: Option<String>,
}

fn digest(rows: &[RawRow]) -> String {
    let mut hasher = blake3::Hasher::new();
    for row in rows {
        for part in [row.table.as_bytes(), &row.key, &row.value] {
            hasher.update(&(part.len() as u64).to_le_bytes());
            hasher.update(part);
        }
    }
    hasher.finalize().to_hex().to_string()
}

/// The decoded scope of a memory row, for the in-place columns.
fn memory_scope(row: &RawRow) -> Option<brain_metadata::tables::memory::MemoryMetadata> {
    use redb::TableHandle as _;
    (row.table == brain_metadata::tables::memory::MEMORIES_TABLE.name()).then(|| {
        <brain_metadata::tables::memory::MemoryMetadata as redb::Value>::from_bytes(&row.value)
    })
}

fn encode(rows: &[RawRow]) -> Result<Vec<u8>, String> {
    let schema = Arc::new(parse_message_type(SCHEMA).map_err(|e| e.to_string())?);
    let scopes: Vec<_> = rows.iter().map(memory_scope).collect();
    let present: Vec<i16> = scopes.iter().map(|s| i16::from(s.is_some())).collect();
    let mut out = Vec::new();
    {
        let mut writer = SerializedFileWriter::new(&mut out, schema, Default::default())
            .map_err(|e| e.to_string())?;
        let mut group = writer.next_row_group().map_err(|e| e.to_string())?;
        let mut column = 0;
        while let Some(mut col) = group.next_column().map_err(|e| e.to_string())? {
            let bytes = |f: &dyn Fn(&RawRow) -> &[u8]| -> Vec<ByteArray> {
                rows.iter()
                    .map(|r| ByteArray::from(f(r).to_vec()))
                    .collect()
            };
            let written = match column {
                0 => col.typed::<ByteArrayType>().write_batch(
                    &bytes(&|r| r.table.as_bytes()),
                    None,
                    None,
                ),
                1 => col
                    .typed::<ByteArrayType>()
                    .write_batch(&bytes(&|r| &r.key), None, None),
                2 => col
                    .typed::<ByteArrayType>()
                    .write_batch(&bytes(&|r| &r.value), None, None),
                3 => {
                    let values: Vec<ByteArray> = scopes
                        .iter()
                        .flatten()
                        .map(|m| ByteArray::from(m.memory_id_bytes.to_vec()))
                        .collect();
                    col.typed::<ByteArrayType>()
                        .write_batch(&values, Some(&present), None)
                }
                4 => {
                    let values: Vec<i64> = scopes
                        .iter()
                        .flatten()
                        .map(|m| i64::try_from(m.created_at_unix_nanos).unwrap_or(i64::MAX))
                        .collect();
                    col.typed::<Int64Type>()
                        .write_batch(&values, Some(&present), None)
                }
                5 => {
                    let values: Vec<i32> =
                        scopes.iter().flatten().map(|m| i32::from(m.kind)).collect();
                    col.typed::<Int32Type>()
                        .write_batch(&values, Some(&present), None)
                }
                _ => {
                    let subject: Vec<i16> = scopes
                        .iter()
                        .map(|s| i16::from(s.as_ref().is_some_and(|m| m.subject_bytes.is_some())))
                        .collect();
                    let values: Vec<ByteArray> = scopes
                        .iter()
                        .flatten()
                        .filter_map(|m| m.subject_bytes)
                        .map(|s| ByteArray::from(s.to_vec()))
                        .collect();
                    col.typed::<ByteArrayType>()
                        .write_batch(&values, Some(&subject), None)
                }
            };
            written.map_err(|e| e.to_string())?;
            col.close().map_err(|e| e.to_string())?;
            column += 1;
        }
        group.close().map_err(|e| e.to_string())?;
        writer.close().map_err(|e| e.to_string())?;
    }
    Ok(out)
}

/// One typed cell.
#[derive(Debug, Clone, PartialEq)]
enum Val {
    I(Option<i64>),
    F(Option<f64>),
    B(Option<Vec<u8>>),
}

fn int(v: impl TryInto<i64>) -> Val {
    Val::I(Some(v.try_into().unwrap_or(i64::MAX)))
}
fn opt_int(v: Option<u64>) -> Val {
    Val::I(v.map(|v| i64::try_from(v).unwrap_or(i64::MAX)))
}
fn float(v: f32) -> Val {
    Val::F(Some(f64::from(v)))
}
fn bytes(v: impl AsRef<[u8]>) -> Val {
    Val::B(Some(v.as_ref().to_vec()))
}
fn opt_bytes<T: AsRef<[u8]>>(v: Option<T>) -> Val {
    Val::B(v.map(|v| v.as_ref().to_vec()))
}

/// One typed row: `(column, cell)` in schema order.
type TypedRow = Vec<(&'static str, Val)>;

/// The typed datasets of a space's rows, by dataset name. Every row of a
/// listed table becomes one typed row; a table with no rows writes no file.
fn typed_datasets(rows: &[RawRow]) -> std::collections::BTreeMap<&'static str, Vec<TypedRow>> {
    use brain_metadata::tables::{
        edge, entity, memory, memory_vector, relation, session, statement, text,
    };
    use redb::{TableHandle as _, Value};
    let payloads = |table: &str| -> std::collections::HashMap<&[u8], &[u8]> {
        rows.iter()
            .filter(|r| r.table == table)
            .map(|r| (r.key.as_slice(), r.value.as_slice()))
            .collect()
    };
    let texts = payloads(text::TEXTS_TABLE.name());
    let vectors = payloads(memory_vector::MEMORY_VECTORS_TABLE.name());
    let mut out: std::collections::BTreeMap<&'static str, Vec<TypedRow>> =
        std::collections::BTreeMap::new();
    for row in rows {
        let (name, typed): (&'static str, TypedRow) = if row.table == memory::MEMORIES_TABLE.name()
        {
            let m = memory::MemoryMetadata::from_bytes(&row.value);
            (
                "memories",
                vec![
                    ("memory_id", bytes(m.memory_id_bytes)),
                    ("namespace_id", int(m.namespace_id)),
                    ("space_id", bytes(m.space_id_bytes)),
                    ("session_id", int(m.session_id)),
                    ("slot_id", int(m.slot_id)),
                    ("slot_version", int(m.slot_version)),
                    ("subject", opt_bytes(m.subject_bytes)),
                    ("kind", int(m.kind)),
                    ("tier", int(m.tier)),
                    ("text_size", int(m.text_size)),
                    ("created_at_unix_nanos", int(m.created_at_unix_nanos)),
                    (
                        "last_accessed_at_unix_nanos",
                        int(m.last_accessed_at_unix_nanos),
                    ),
                    ("forgot_at_unix_nanos", opt_int(m.forgot_at_unix_nanos)),
                    (
                        "tombstoned_at_unix_nanos",
                        opt_int(m.tombstoned_at_unix_nanos),
                    ),
                    (
                        "consolidated_at_unix_nanos",
                        opt_int(m.consolidated_at_unix_nanos),
                    ),
                    ("occurred_at_unix_nanos", opt_int(m.occurred_at_unix_nanos)),
                    ("salience", float(m.salience)),
                    ("salience_initial", float(m.salience_initial)),
                    ("access_count", int(m.access_count)),
                    ("embedding_model_fp", bytes(m.embedding_model_fp)),
                    ("flags", int(m.flags)),
                    ("edges_out_count", int(m.edges_out_count)),
                    ("edges_in_count", int(m.edges_in_count)),
                    ("content_hash", opt_bytes(m.content_hash)),
                    ("encoded_at_lsn", int(m.encoded_at_lsn)),
                    ("text_ciphertext", opt_bytes(texts.get(row.key.as_slice()))),
                    (
                        "vector_ciphertext",
                        opt_bytes(vectors.get(row.key.as_slice())),
                    ),
                ],
            )
        } else if row.table == statement::STATEMENTS_TABLE.name() {
            let s = statement::StatementMetadata::from_bytes(&row.value);
            (
                "statements",
                vec![
                    ("statement_id", bytes(s.statement_id_bytes)),
                    ("namespace_id", int(s.namespace_id)),
                    ("space_id", bytes(s.space_id_bytes)),
                    ("session_id", int(s.session_id)),
                    ("chain_root", bytes(s.chain_root_bytes)),
                    ("version", int(s.version)),
                    ("kind", int(s.kind)),
                    ("subject_entity", bytes(s.subject_entity_bytes)),
                    ("subject_kind", int(s.subject_kind)),
                    ("predicate_id", int(s.predicate_id)),
                    ("object_blob", bytes(&s.object_blob)),
                    ("object_discriminant", int(s.object_discriminant)),
                    ("confidence", float(s.confidence)),
                    ("extractor_id", int(s.extractor_id)),
                    ("schema_version", int(s.schema_version)),
                    ("extracted_at_unix_nanos", int(s.extracted_at_unix_nanos)),
                    ("valid_from_unix_nanos", opt_int(s.valid_from_unix_nanos)),
                    ("valid_to_unix_nanos", opt_int(s.valid_to_unix_nanos)),
                    ("event_at_unix_nanos", opt_int(s.event_at_unix_nanos)),
                    ("superseded_by", opt_bytes(s.superseded_by_bytes)),
                    ("supersedes", opt_bytes(s.supersedes_bytes)),
                    ("evidence_count", int(s.evidence_inline.len())),
                    (
                        "evidence_overflow_id",
                        opt_bytes(s.evidence_overflow_id_bytes),
                    ),
                    ("tombstoned", int(s.tombstoned)),
                    (
                        "tombstoned_at_unix_nanos",
                        opt_int(s.tombstoned_at_unix_nanos),
                    ),
                    ("tombstone_reason", int(s.tombstone_reason)),
                    (
                        "record_invalidated_at_unix_nanos",
                        opt_int(s.record_invalidated_at_unix_nanos),
                    ),
                    ("is_current", int(s.is_current)),
                    ("flags", int(s.flags)),
                    ("is_stateful", int(s.is_stateful)),
                    ("currency", int(s.currency)),
                    ("state_since_unix_nanos", int(s.state_since_unix_nanos)),
                    ("polarity", int(s.polarity)),
                    ("tier", int(s.tier)),
                    ("writer_key_id", int(s.writer_key_id)),
                    ("writer_acts_as", opt_bytes(s.writer_acts_as)),
                    ("writer_acts_as_kind", int(s.writer_acts_as_kind)),
                    ("asserted_by", opt_bytes(s.asserted_by_bytes)),
                ],
            )
        } else if row.table == entity::ENTITIES_TABLE.name() {
            let e = entity::EntityMetadata::from_bytes(&row.value);
            (
                "entities",
                vec![
                    ("entity_id", bytes(e.entity_id_bytes)),
                    ("namespace_id", int(e.namespace_id)),
                    ("space_id", bytes(e.space_id_bytes)),
                    ("entity_type_id", int(e.entity_type_id)),
                    ("name_tag", bytes(e.name_tag)),
                    ("kb_ref", opt_bytes(e.kb_ref_bytes)),
                    ("merged_into", opt_bytes(e.merged_into_bytes)),
                    ("embedding_version", int(e.embedding_version)),
                    ("flags", int(e.flags)),
                ],
            )
        } else if row.table == relation::RELATION_METADATA_TABLE.name() {
            let r = relation::RelationMetadata::from_bytes(&row.value);
            let sealed = r.sealed_properties.as_ref();
            (
                "relations",
                vec![
                    ("relation_id", bytes(&row.key)),
                    ("namespace_id", int(r.namespace_id)),
                    ("space_id", bytes(r.space_id_bytes)),
                    ("session_id", int(r.session_id)),
                    ("from_tag", int(r.from_tag)),
                    ("from", bytes(r.from_bytes)),
                    ("to_tag", int(r.to_tag)),
                    ("to", bytes(r.to_bytes)),
                    ("relation_type_id", int(r.relation_type_id)),
                    ("chain_root", bytes(r.chain_root_bytes)),
                    ("asserted_by", opt_bytes(r.asserted_by_bytes)),
                    (
                        "properties_kek_id",
                        Val::I(sealed.map(|p| i64::from(p.kek_id))),
                    ),
                    (
                        "properties_ciphertext",
                        Val::B(sealed.map(|p| [p.nonce.as_slice(), &p.ciphertext].concat())),
                    ),
                    ("version", int(r.version)),
                    ("confidence", float(r.confidence)),
                    ("extractor_id", int(r.extractor_id)),
                    ("extracted_at_unix_nanos", int(r.extracted_at_unix_nanos)),
                    ("valid_from_unix_nanos", opt_int(r.valid_from_unix_nanos)),
                    ("valid_to_unix_nanos", opt_int(r.valid_to_unix_nanos)),
                    ("superseded_by", opt_bytes(r.superseded_by_bytes)),
                    ("supersedes", opt_bytes(r.supersedes_bytes)),
                    ("evidence_count", int(r.evidence_inline.len())),
                    ("tombstoned", int(r.tombstoned)),
                    (
                        "tombstoned_at_unix_nanos",
                        opt_int(r.tombstoned_at_unix_nanos),
                    ),
                    ("is_current", int(r.is_current)),
                    ("is_symmetric", int(r.is_symmetric)),
                    ("flags", int(r.flags)),
                ],
            )
        } else if row.table == session::SESSIONS_TABLE.name() {
            let x = session::SessionMetadata::from_bytes(&row.value);
            (
                "sessions",
                vec![
                    ("session_key", bytes(&row.key)),
                    ("created_at_unix_nanos", int(x.created_at_unix_nanos)),
                    ("last_active_unix_nanos", int(x.last_active_unix_nanos)),
                    ("title", opt_bytes(x.title)),
                    ("memory_count", int(x.memory_count)),
                ],
            )
        } else if row.table == edge::EDGES_TABLE.name() {
            let d = edge::EdgeData::from_bytes(&row.value);
            (
                "edges",
                vec![
                    ("edge_key", bytes(&row.key)),
                    ("weight", float(d.weight)),
                    ("origin", int(d.origin)),
                    ("derived_by", int(d.derived_by)),
                    ("created_at_unix_nanos", int(d.created_at_unix_nanos)),
                    ("annotation", opt_bytes(d.annotation)),
                ],
            )
        } else {
            continue;
        };
        out.entry(name).or_default().push(typed);
    }
    out
}

/// Write typed rows as one Parquet file, one optional column per field.
fn encode_typed(rows: &[TypedRow]) -> Result<Vec<u8>, String> {
    let first = rows.first().ok_or("an empty dataset writes no file")?;
    let fields: Vec<String> = first
        .iter()
        .map(|(name, val)| {
            let ty = match val {
                Val::I(_) => "INT64",
                Val::F(_) => "DOUBLE",
                Val::B(_) => "BYTE_ARRAY",
            };
            format!("  OPTIONAL {ty} {name};")
        })
        .collect();
    let schema = Arc::new(
        parse_message_type(&format!("message dataset {{\n{}\n}}", fields.join("\n")))
            .map_err(|e| e.to_string())?,
    );
    let mut out = Vec::new();
    {
        let mut writer = SerializedFileWriter::new(&mut out, schema, Default::default())
            .map_err(|e| e.to_string())?;
        let mut group = writer.next_row_group().map_err(|e| e.to_string())?;
        let mut column = 0;
        while let Some(mut col) = group.next_column().map_err(|e| e.to_string())? {
            let cells: Vec<&Val> = rows.iter().map(|r| &r[column].1).collect();
            let present = |some: &dyn Fn(&Val) -> bool| -> Vec<i16> {
                cells.iter().map(|v| i16::from(some(v))).collect()
            };
            let written = match first[column].1 {
                Val::I(_) => {
                    let values: Vec<i64> = cells
                        .iter()
                        .filter_map(|v| {
                            if let Val::I(Some(x)) = v {
                                Some(*x)
                            } else {
                                None
                            }
                        })
                        .collect();
                    let levels = present(&|v| matches!(v, Val::I(Some(_))));
                    col.typed::<Int64Type>()
                        .write_batch(&values, Some(&levels), None)
                }
                Val::F(_) => {
                    let values: Vec<f64> = cells
                        .iter()
                        .filter_map(|v| {
                            if let Val::F(Some(x)) = v {
                                Some(*x)
                            } else {
                                None
                            }
                        })
                        .collect();
                    let levels = present(&|v| matches!(v, Val::F(Some(_))));
                    col.typed::<DoubleType>()
                        .write_batch(&values, Some(&levels), None)
                }
                Val::B(_) => {
                    let values: Vec<ByteArray> = cells
                        .iter()
                        .filter_map(|v| match v {
                            Val::B(Some(x)) => Some(ByteArray::from(x.clone())),
                            _ => None,
                        })
                        .collect();
                    let levels = present(&|v| matches!(v, Val::B(Some(_))));
                    col.typed::<ByteArrayType>()
                        .write_batch(&values, Some(&levels), None)
                }
            };
            written.map_err(|e| e.to_string())?;
            col.close().map_err(|e| e.to_string())?;
            column += 1;
        }
        group.close().map_err(|e| e.to_string())?;
        writer.close().map_err(|e| e.to_string())?;
    }
    Ok(out)
}

/// A typed dataset's rows as JSON objects, for reading in place: integers
/// and floats as numbers, ids and digests as hex, and a `*_ciphertext`
/// column as its size only — a payload is never returned.
fn decode_typed(bytes: Vec<u8>) -> Result<Vec<serde_json::Value>, String> {
    let reader = SerializedFileReader::new(bytes::Bytes::from(bytes)).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for row in reader.get_row_iter(None).map_err(|e| e.to_string())? {
        let row = row.map_err(|e| e.to_string())?;
        let mut obj = serde_json::Map::new();
        for (name, field) in row.get_column_iter() {
            let value = match field {
                Field::Null => serde_json::Value::Null,
                Field::Long(v) => serde_json::Value::from(*v),
                Field::Double(v) => serde_json::Value::from(*v),
                Field::Bytes(b) if name.ends_with("_ciphertext") => {
                    serde_json::json!({ "bytes": b.data().len() })
                }
                Field::Bytes(b) => serde_json::Value::from(hex(b.data())),
                other => return Err(format!("unexpected column {name}: {other:?}")),
            };
            obj.insert(name.clone(), value);
        }
        out.push(serde_json::Value::Object(obj));
    }
    Ok(out)
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// Every row of an archive file, raw and decoded.
fn decode(bytes: Vec<u8>) -> Result<Vec<(RawRow, ArchivedRow)>, String> {
    let reader = SerializedFileReader::new(bytes::Bytes::from(bytes)).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for row in reader.get_row_iter(None).map_err(|e| e.to_string())? {
        let row = row.map_err(|e| e.to_string())?;
        let mut raw = RawRow {
            table: String::new(),
            key: Vec::new(),
            value: Vec::new(),
        };
        let mut view = ArchivedRow {
            table: String::new(),
            key_hex: String::new(),
            value_bytes: 0,
            memory_id_hex: None,
            created_at_unix_nanos: None,
            kind: None,
            subject_hex: None,
        };
        for (name, field) in row.get_column_iter() {
            match (name.as_str(), field) {
                ("table", Field::Str(s)) => raw.table.clone_from(s),
                ("key", Field::Bytes(b)) => raw.key = b.data().to_vec(),
                ("value", Field::Bytes(b)) => raw.value = b.data().to_vec(),
                ("memory_id", Field::Bytes(b)) => view.memory_id_hex = Some(hex(b.data())),
                ("created_at_unix_nanos", Field::Long(v)) => view.created_at_unix_nanos = Some(*v),
                ("kind", Field::Int(v)) => view.kind = Some(*v),
                ("subject", Field::Bytes(b)) => view.subject_hex = Some(hex(b.data())),
                (_, Field::Null) => {}
                (name, other) => return Err(format!("unexpected column {name}: {other:?}")),
            }
        }
        view.table.clone_from(&raw.table);
        view.key_hex = hex(&raw.key);
        view.value_bytes = raw.value.len();
        out.push((raw, view));
    }
    Ok(out)
}

/// Archive the space store at `rows_path` under its partition, and return
/// once the archive has been read back, checked and marked complete.
///
/// # Errors
/// The store holds a table the archive cannot carry, or a write or check
/// failed. Nothing is marked complete then.
pub fn export_space(
    store: &dyn ArchiveStore,
    namespace: u32,
    space_ord: u16,
    rows_path: &Path,
) -> Result<Manifest, String> {
    let rows = {
        let db = redb::Database::open(rows_path).map_err(|e| e.to_string())?;
        raw_rows::dump(&db).map_err(|e| e.to_string())?
    };
    let prefix = partition(namespace, space_ord);
    // A stale or partial earlier attempt is replaced, never merged.
    store.delete_prefix(&prefix).map_err(|e| e.to_string())?;
    let part = format!("{prefix}/{PART}");
    store
        .put(&part, &encode(&rows)?)
        .map_err(|e| e.to_string())?;
    // The arena is the file beside the rows (§2).
    let arena_path = rows_path.with_file_name(ARENA);
    let arena_digest = if arena_path.exists() {
        let bytes = std::fs::read(&arena_path).map_err(|e| e.to_string())?;
        let key = format!("{prefix}/{ARENA}");
        store.put(&key, &bytes).map_err(|e| e.to_string())?;
        let back = store
            .get(&key)
            .map_err(|e| e.to_string())?
            .ok_or("the archived arena vanished after its write")?;
        if back != bytes {
            return Err("the archived arena read back differs from the space's".into());
        }
        Some(blake3::hash(&bytes).to_hex().to_string())
    } else {
        None
    };
    let mut datasets = std::collections::BTreeMap::new();
    for (name, typed) in typed_datasets(&rows) {
        let file = encode_typed(&typed)?;
        let file_digest = blake3::hash(&file).to_hex().to_string();
        let key = format!("{prefix}/{name}.parquet");
        store.put(&key, &file).map_err(|e| e.to_string())?;
        let back = store
            .get(&key)
            .map_err(|e| e.to_string())?
            .ok_or("a typed dataset vanished after its write")?;
        if blake3::hash(&back).to_hex().to_string() != file_digest {
            return Err(format!("the archived {name} dataset read back differs"));
        }
        datasets.insert(
            name.to_owned(),
            DatasetDigest {
                rows: typed.len() as u64,
                digest: file_digest,
            },
        );
    }
    let manifest = Manifest {
        rows: rows.len() as u64,
        digest: digest(&rows),
        arena_digest,
        datasets,
    };
    let back: Vec<RawRow> = decode(
        store
            .get(&part)
            .map_err(|e| e.to_string())?
            .ok_or("the archive file vanished after its write")?,
    )?
    .into_iter()
    .map(|(raw, _)| raw)
    .collect();
    if back.len() as u64 != manifest.rows || digest(&back) != manifest.digest {
        return Err("the archive read back differs from the store it was written from".into());
    }
    store
        .put(
            &format!("{prefix}/{SUCCESS}"),
            &serde_json::to_vec(&manifest).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
    Ok(manifest)
}

/// The complete archive of one space: its manifest and every row.
fn read_complete(
    store: &dyn ArchiveStore,
    namespace: u32,
    space_ord: u16,
) -> Result<(Manifest, Vec<(RawRow, ArchivedRow)>), String> {
    let prefix = partition(namespace, space_ord);
    let manifest: Manifest = serde_json::from_slice(
        &store
            .get(&format!("{prefix}/{SUCCESS}"))
            .map_err(|e| e.to_string())?
            .ok_or("no complete archive for this space")?,
    )
    .map_err(|e| e.to_string())?;
    let rows = decode(
        store
            .get(&format!("{prefix}/{PART}"))
            .map_err(|e| e.to_string())?
            .ok_or("the archive is marked complete but its data file is missing")?,
    )?;
    let raws: Vec<RawRow> = rows.iter().map(|(raw, _)| raw.clone()).collect();
    if raws.len() as u64 != manifest.rows || digest(&raws) != manifest.digest {
        return Err("the archive does not match its manifest".into());
    }
    if let Some(expected) = &manifest.arena_digest {
        let bytes = store
            .get(&format!("{prefix}/{ARENA}"))
            .map_err(|e| e.to_string())?
            .ok_or("the archive is marked complete but its arena is missing")?;
        if &blake3::hash(&bytes).to_hex().to_string() != expected {
            return Err("the archived arena does not match its manifest".into());
        }
    }
    Ok((manifest, rows))
}

/// Write the archived space back as a store at `dest`, and its arena, when
/// it had one, as the `vectors.arena` beside it.
///
/// # Errors
/// No complete archive, a check failed, or the write failed.
pub fn import_space(
    store: &dyn ArchiveStore,
    namespace: u32,
    space_ord: u16,
    dest: &Path,
) -> Result<(), String> {
    let (manifest, rows) = read_complete(store, namespace, space_ord)?;
    let raws: Vec<RawRow> = rows.into_iter().map(|(raw, _)| raw).collect();
    raw_rows::write_store(dest, &raws).map_err(|e| e.to_string())?;
    if manifest.arena_digest.is_some() {
        let prefix = partition(namespace, space_ord);
        let bytes = store
            .get(&format!("{prefix}/{ARENA}"))
            .map_err(|e| e.to_string())?
            .ok_or("the archived arena is missing")?;
        let arena = dest.with_file_name(ARENA);
        std::fs::write(&arena, bytes)
            .and_then(|()| std::fs::File::open(&arena)?.sync_all())
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Read an archived space in place: up to `limit` rows, of `table` when one
/// is named. Nothing is restored.
///
/// # Errors
/// No complete archive, or a check failed.
pub fn read_space(
    store: &dyn ArchiveStore,
    namespace: u32,
    space_ord: u16,
    table: Option<&str>,
    limit: usize,
) -> Result<Vec<ArchivedRow>, String> {
    let (_, rows) = read_complete(store, namespace, space_ord)?;
    Ok(rows
        .into_iter()
        .map(|(_, view)| view)
        .filter(|view| table.is_none_or(|t| view.table == t))
        .take(limit)
        .collect())
}

/// Read one typed dataset of an archived space in place: up to `limit` rows
/// of `<dataset>.parquet`, checked against `_SUCCESS`. Nothing is restored.
///
/// # Errors
/// No complete archive, no such dataset, or a check failed.
pub fn read_dataset(
    store: &dyn ArchiveStore,
    namespace: u32,
    space_ord: u16,
    dataset: &str,
    limit: usize,
) -> Result<Vec<serde_json::Value>, String> {
    let (manifest, _) = read_complete(store, namespace, space_ord)?;
    let expected = manifest
        .datasets
        .get(dataset)
        .ok_or_else(|| format!("the archive holds no {dataset} dataset"))?;
    let prefix = partition(namespace, space_ord);
    let bytes = store
        .get(&format!("{prefix}/{dataset}.parquet"))
        .map_err(|e| e.to_string())?
        .ok_or("the archive is marked complete but the dataset file is missing")?;
    if blake3::hash(&bytes).to_hex().to_string() != expected.digest {
        return Err(format!(
            "the archived {dataset} dataset does not match its manifest"
        ));
    }
    let mut rows = decode_typed(bytes)?;
    rows.truncate(limit);
    Ok(rows)
}

/// Delete one space's archive.
///
/// # Errors
/// A delete failed.
pub fn drop_space(store: &dyn ArchiveStore, namespace: u32, space_ord: u16) -> std::io::Result<()> {
    store.delete_prefix(&partition(namespace, space_ord))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A space store archives to Parquet, reads back in place, and imports
    /// to a store holding exactly the same rows; a partition with no
    /// `_SUCCESS` is not an archive.
    #[test]
    fn a_space_round_trips_through_its_archive() {
        let dir = tempfile::tempdir().unwrap();
        let rows_path = dir.path().join("rows.redb");
        drop(
            brain_metadata::MetadataDb::open_at(&rows_path, brain_metadata::StoreLevel::Space)
                .unwrap(),
        );
        let before = raw_rows::dump(&redb::Database::open(&rows_path).unwrap()).unwrap();
        let arena_bytes = b"arena-slot-metadata".to_vec();
        std::fs::write(dir.path().join(ARENA), &arena_bytes).unwrap();
        let archive = LocalArchive::new(dir.path().join("archive"));

        let manifest = export_space(archive.as_ref(), 3, 7, &rows_path).unwrap();
        assert_eq!(manifest.rows, before.len() as u64);
        assert!(
            manifest.arena_digest.is_some(),
            "the space's arena is archived"
        );
        assert!(dir
            .path()
            .join("archive/ns=3/space=7/part-00000.parquet")
            .exists());
        assert!(dir.path().join("archive/ns=3/space=7/_SUCCESS").exists());

        let seen = read_space(archive.as_ref(), 3, 7, None, usize::MAX).unwrap();
        assert_eq!(seen.len(), before.len());

        let back = dir.path().join("back");
        std::fs::create_dir_all(&back).unwrap();
        let restored = back.join("rows.redb");
        import_space(archive.as_ref(), 3, 7, &restored).unwrap();
        let after = raw_rows::dump(&redb::Database::open(&restored).unwrap()).unwrap();
        assert_eq!(after, before);
        assert_eq!(
            std::fs::read(back.join(ARENA)).unwrap(),
            arena_bytes,
            "the arena comes back byte for byte beside the rows"
        );

        std::fs::remove_file(dir.path().join("archive/ns=3/space=7/_SUCCESS")).unwrap();
        assert!(read_space(archive.as_ref(), 3, 7, None, 1).is_err());
    }

    /// §11a's "every column": a memory row lands in `memories.parquet` with
    /// one column per field, its text and vector payloads as binary columns
    /// holding the stored ciphertext byte for byte, and read in place as
    /// sizes only. Restore still writes back the identical store.
    #[test]
    fn typed_datasets_carry_every_column_and_the_ciphertext_verbatim() {
        use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
        use brain_metadata::tables::memory_payload::{
            put_text_self_scoped, put_vector_self_scoped,
        };
        let dir = tempfile::tempdir().unwrap();
        let rows_path = dir.path().join("rows.redb");
        let keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
        let space = brain_core::SpaceId::from([4u8; 16]);
        let id = brain_core::MemoryId::pack_in(3, 7, 1, 1);
        {
            let db =
                brain_metadata::MetadataDb::open_at(&rows_path, brain_metadata::StoreLevel::Space)
                    .unwrap();
            let wtxn = db.write_txn().unwrap();
            {
                let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
                let mem = MemoryMetadata::new_active(
                    id,
                    brain_core::NamespaceId::from(3u32),
                    space,
                    brain_core::SessionId::from(0u64),
                    id.slot(),
                    id.version(),
                    None,
                    brain_core::TrustTier::Observed,
                    brain_core::MemoryKind::Semantic,
                    [0u8; 16],
                    0.5,
                    0,
                    42,
                );
                t.insert(&id.to_be_bytes(), &mem).unwrap();
            }
            put_text_self_scoped(&wtxn, Some(&keys), id, b"secret text").unwrap();
            put_vector_self_scoped(&wtxn, Some(&keys), id, &[1u8; 16]).unwrap();
            wtxn.commit().unwrap();
        }
        let before = raw_rows::dump(&redb::Database::open(&rows_path).unwrap()).unwrap();
        let stored_text = before
            .iter()
            .find(|r| r.table == "texts")
            .expect("a stored text payload")
            .value
            .clone();
        let archive = LocalArchive::new(dir.path().join("archive"));
        let manifest = export_space(archive.as_ref(), 3, 7, &rows_path).unwrap();
        assert_eq!(manifest.datasets["memories"].rows, 1);

        let file = std::fs::read(dir.path().join("archive/ns=3/space=7/memories.parquet")).unwrap();
        let reader = SerializedFileReader::new(bytes::Bytes::from(file)).unwrap();
        let row = reader.get_row_iter(None).unwrap().next().unwrap().unwrap();
        let columns: Vec<&String> = row.get_column_iter().map(|(name, _)| name).collect();
        for expected in [
            "memory_id",
            "created_at_unix_nanos",
            "salience",
            "text_ciphertext",
            "vector_ciphertext",
        ] {
            assert!(
                columns.iter().any(|c| *c == expected),
                "missing column {expected}"
            );
        }
        let text = row
            .get_column_iter()
            .find_map(|(name, field)| match (name.as_str(), field) {
                ("text_ciphertext", Field::Bytes(b)) => Some(b.data().to_vec()),
                _ => None,
            })
            .unwrap();
        assert_eq!(
            text, stored_text,
            "the payload column is the stored ciphertext"
        );
        assert!(
            !text.windows(11).any(|w| w == b"secret text"),
            "never plaintext"
        );

        let seen = read_dataset(archive.as_ref(), 3, 7, "memories", 10).unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0]["text_ciphertext"]["bytes"], stored_text.len());
        assert!(read_dataset(archive.as_ref(), 3, 7, "nope", 10).is_err());

        let back = dir.path().join("back");
        std::fs::create_dir_all(&back).unwrap();
        import_space(archive.as_ref(), 3, 7, &back.join("rows.redb")).unwrap();
        let after = raw_rows::dump(&redb::Database::open(back.join("rows.redb")).unwrap()).unwrap();
        assert_eq!(after, before, "restore is still byte for byte");
    }
}
