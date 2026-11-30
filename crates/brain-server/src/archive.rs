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
//! `_SUCCESS` is written last, after the Parquet file has been read back and
//! checked, so a partial export is never mistaken for an archive. It records
//! the row count and a BLAKE3 over every `(table, key, value)`.
//!
//! The store is a trait so an object store can replace the local directory;
//! the local one writes each object by temp file, fsync and rename.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use brain_metadata::tables::raw_rows::{self, RawRow};
use parquet::data_type::{ByteArray, ByteArrayType, Int32Type, Int64Type};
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
    let manifest = Manifest {
        rows: rows.len() as u64,
        digest: digest(&rows),
        arena_digest,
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
}
