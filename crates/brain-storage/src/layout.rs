//! Per-shard on-disk file/dir layout.
//!
//! Centralizes the names of files and directories that live inside a
//! shard's data root. Substrate names (`arena.bin`, `metadata.redb`,
//! `wal/`, `shard.uuid`) coexist with opaque-body names.
//!
//! ## Layout (per shard)
//!
//! ```text
//! <data_dir>/<shard_id>/
//!   shard.uuid                 (substrate)
//!   arena.bin                  (substrate)
//!   metadata.redb              (substrate + typed-graph tables)
//!   receipts.redb              (operation receipts)
//!   wal/                       (substrate — directory)
//!   entity.hnsw                (typed-graph — file)
//!   statement.hnsw             (typed-graph — file)
//!   llm_cache.redb             (typed-graph — file)
//!   namespaces.catalog         (the id→address map every ns/ name comes from)
//!   ns/<uuid>/metadata.redb       (typed-graph — file, per namespace)
//!   ns/<uuid>/aids.cache          (typed-graph — file, per namespace)
//!   ns/<uuid>/llm_credentials.redb  (per namespace — its sealed provider keys)
//!   ns/<uuid>/keystore/entity.keystore  (per namespace — the entity key tree)
//!   ns/<uuid>/keystore/spaces.keystore  (per namespace — exact-generation custody)
//!   ns/<uuid>/keystore/registry-spaces.keystore  (per namespace — registry space keys)
//!   ns/<uuid>/spaces/<space>/tip        (per space — published segment watermark)
//!   ns/<uuid>/spaces/<space>/vectors/   (per space — sealed vector segments)
//!   ns/<uuid>/spaces/<space>/derived/memory_text.tantivy/  (per space — BM25 over memory text)
//!   ns/<uuid>/spaces/<space>/derived/statements.tantivy/   (per space — BM25 over statement text)
//!   <generation>/derived/memory_ivf/manifest-<seq>         (per generation — disk vector index manifest)
//!   <generation>/derived/memory_ivf/chunks/<seq>.chunk     (per generation — its sealed code chunks)
//!   ns/<uuid>/spaces/<space>/generations/<generation>/     (per space incarnation)
//! ```
//!
//! **A space's lexical indexes are inside the space.** `(namespace, space)` is
//! the unit every read and write names, so each space owns its own memory-text
//! and statement-text index under `derived/`: a lexical read opens exactly the
//! spaces it asked for and walks no other space's postings, and erasing a space
//! removes its indexes with it. They are derived from the space's rows in the
//! namespace's `metadata.redb`, which outlive any one generation, so they sit
//! beside the generations rather than inside one.
//!
//! **A namespace is one directory, named by its deployment-unique address.**
//! The interned [`brain_core::NamespaceId`] cannot name it: every shard
//! allocates ids from its own registry starting at `1`, so two shards' first
//! tenants would land on one name. The address is a
//! [`crate::namespace_catalog::NamespaceUuid`] allocated once and recorded in
//! `namespaces.catalog`, so a namespace's rows, its lexical indexes and its
//! key material are reachable from one place and a rename moves none of them.
//!
//! The destruction-log replica is deliberately NOT here. The engine's only
//! right on that log is append, and a record in it must not be removable by
//! the party it is a proof against, so it lives on storage the engine cannot
//! delete from — keyed by the same address, so a rename cannot orphan it.
//!
//! The sealing key that opens a namespace's provider credentials is NOT here
//! either. It is one key for the deployment, and a copy of a namespace's
//! directory that carried it would be plaintext-equivalent: the credential
//! travels as ciphertext, and a deployment that does not hold the key cannot
//! open it.
//!
//! Files are created by their owning module on first use (HNSW on
//! first insert, tantivy on first index write, redb on `open`). This
//! module is responsible for *directories only* — see [`ensure_dirs`].
//!
//! The constants below are the single source of truth for every
//! production path. Test code that builds a shard directory by hand uses
//! literal strings and must match them.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use crate::namespace_catalog::NamespaceUuid;

// ---------------------------------------------------------------------------
// Substrate names.
// ---------------------------------------------------------------------------

/// `shard.uuid` — 16-byte file storing the shard's stable UUIDv7
/// (generated on first open).
pub const SHARD_UUID_FILE: &str = "shard.uuid";

/// Unpublished replacement of the shard identity.
pub const SHARD_UUID_TEMP_FILE: &str = "shard.uuid.tmp";

/// `arena.bin` — memory-mapped vector arena.
pub const ARENA_FILE: &str = "arena.bin";

/// `metadata.redb` — substrate + opaque-body redb tables
pub const METADATA_DB_FILE: &str = "metadata.redb";

/// Durable operation receipts, owned by one shard.
pub const RECEIPTS_DB_FILE: &str = "receipts.redb";

/// WAL records held until their namespace's key custody is restored.
pub const CUSTODY_HOLD_FILE: &str = "custody-hold.wal";

/// Unpublished replacement for a namespace's held WAL records.
pub const CUSTODY_HOLD_STAGING_FILE: &str = "custody-hold.wal.staging";

/// `wal/` — write-ahead log directory; a segment is named for its sequence
/// number, zero-padded to ten digits: `0000000001.wal`.
pub const WAL_DIR: &str = "wal";

/// File extension of a WAL segment.
pub const WAL_SEGMENT_EXTENSION: &str = "wal";

/// Published shard backup bundles and their staging directories.
// protocol-token: directory name of Brain's data layout
pub const SNAPSHOTS_DIR: &str = "snapshots";

/// How a shard file is published and captured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapturedAs {
    InPlaceStore,
    AtomicReplace,
    WriteOnce,
    AppendOnly,
    MemoryMapped,
    Excluded(&'static str),
}

/// The capture policy for a file or excluded subtree within a shard.
#[must_use]
pub fn captured_as(relative: &Path) -> Option<CapturedAs> {
    use CapturedAs::{AppendOnly, AtomicReplace, Excluded, InPlaceStore, MemoryMapped, WriteOnce};

    if relative.starts_with(SNAPSHOTS_DIR) {
        return Some(Excluded("backup bundles are published separately"));
    }
    for component in relative.components() {
        if component.as_os_str() == SPACE_DERIVED_DIR {
            return Some(Excluded("indexes are rebuilt from durable records"));
        }
        if component.as_os_str() == SPACE_STAGING_DIR {
            return Some(Excluded("unpublished generation"));
        }
    }
    if relative.parent() == Some(Path::new(WAL_DIR))
        && relative.extension() == Some(OsStr::new(WAL_SEGMENT_EXTENSION))
    {
        return Some(AppendOnly);
    }
    if relative.parent().and_then(Path::file_name) == Some(OsStr::new(SPACE_VECTORS_DIR))
        && relative.extension() == Some(OsStr::new("vec"))
    {
        return Some(AppendOnly);
    }
    let name = relative.file_name()?.to_str()?;
    Some(match name {
        METADATA_DB_FILE | SPACE_RECORDS_FILE | LLM_CREDENTIALS_DB_FILE | RECEIPTS_DB_FILE => {
            InPlaceStore
        }
        SPACE_TIP_FILE
        | ENTITY_KEYSTORE_FILE
        | SPACES_KEYSTORE_FILE
        | REGISTRY_SPACES_KEYSTORE_FILE
        | NAMESPACE_CATALOG_FILE
        | CUSTODY_HOLD_FILE => AtomicReplace,
        SHARD_UUID_FILE | SPACE_PUBLICATION_FILE => WriteOnce,
        ARENA_FILE => MemoryMapped,
        LLM_CACHE_DB_FILE => Excluded("provider response cache is disposable"),
        AIDS_CACHE_FILE => Excluded("retrieval aid cache is disposable"),
        ENTITY_HNSW_FILE | STATEMENT_HNSW_FILE => {
            Excluded("ANN indexes are rebuilt from durable vectors")
        }
        SHARD_UUID_TEMP_FILE => Excluded("unpublished atomic replacement"),
        CUSTODY_HOLD_STAGING_FILE => Excluded("unpublished custody hold"),
        name if name.ends_with(".tmp")
            && (name.starts_with("tip.")
                || name.starts_with(".namespaces.catalog.")
                || (relative.parent().and_then(Path::file_name)
                    == Some(OsStr::new(KEYSTORE_DIR))
                    && ["entity.tmp", "spaces.tmp", "registry-spaces.tmp"].contains(&name))) =>
        {
            Excluded("unpublished atomic replacement")
        }
        _ => return None,
    })
}

/// `ns/` — the parent of every namespace's store directory.
pub const NS_DIR: &str = "ns";

/// `spaces/` — the parent of every space's directory inside one namespace.
pub const SPACES_DIR: &str = "spaces";

/// `tip` — the active segment's sequence, published frame count and row count.
/// Segments below that sequence are closed and published in full.
///
/// A reader that matches a tip it recorded earlier knows no row has been
/// added since. Written only after the frame it counts is sealed and synced,
/// so a tip never names a row a reader cannot find.
// protocol-token: file name of Brain's data layout
pub const SPACE_TIP_FILE: &str = "tip";

/// `vectors/` — a space's sealed vector segments.
///
/// Append-only in arrival order. Every frame in a segment is sealed under one
/// key, so destroying a subject's key makes every frame of theirs
/// unreadable.
pub const SPACE_VECTORS_DIR: &str = "vectors";

/// `derived/` — a space's droppable indexes.
///
/// Nothing an answer depends on is stored here: every file in it is
/// reconstructed from the space's sealed segments and its rows, so the
/// directory may be removed whole at any moment and is outside the snapshot
/// set.
// protocol-token: directory name of Brain's data layout
pub const SPACE_DERIVED_DIR: &str = "derived";

/// `namespaces.catalog` — the shard's record of which namespaces it holds and
/// what each one's directory is called.
pub const NAMESPACE_CATALOG_FILE: &str = "namespaces.catalog";

// ---------------------------------------------------------------------------
// typed-graph names.
// ---------------------------------------------------------------------------

/// `entity.hnsw` — HNSW index over entity embeddings.
pub const ENTITY_HNSW_FILE: &str = "entity.hnsw";

/// `statement.hnsw` — HNSW index over statement embeddings.
pub const STATEMENT_HNSW_FILE: &str = "statement.hnsw";

/// `derived/statements.tantivy/` — BM25 index over one space's statement text.
///
/// Per space, and only per space: an index shared by several spaces puts each
/// space's postings on every other space's query path, where a space filter
/// can only remove a neighbour's rows after they have already been walked.
/// [`SpacePaths::statements_tantivy`] is the single definition of this
/// directory's location.
pub const STATEMENTS_TANTIVY_DIR: &str = "statements.tantivy";

/// `derived/memory_text.tantivy/` — BM25 index over one space's memory text.
///
/// Per space, for the same reason as [`STATEMENTS_TANTIVY_DIR`].
/// [`SpacePaths::memory_text_tantivy`] is the single definition of this
/// directory's location.
pub const MEMORY_TEXT_TANTIVY_DIR: &str = "memory_text.tantivy";

/// `derived/memory_ivf/` — a generation's on-disk vector index: one published
/// manifest and the chunk segments it names.
///
/// Derived like every other member of `derived/`: it is rebuilt from the
/// generation's vector segments and rows, so removing it costs a rebuild and
/// never an answer. [`SpacePaths::memory_ivf`] is the single definition of its
/// location.
pub const MEMORY_IVF_DIR: &str = "memory_ivf";

/// `derived/memory_ivf/chunks/` — the disk vector index's append-only chunk
/// segments.
pub const MEMORY_IVF_CHUNKS_DIR: &str = "chunks";

const MEMORY_IVF_MANIFEST_PREFIX: &str = "manifest-";
const MEMORY_IVF_STAGING_SUFFIX: &str = ".staging";
const MEMORY_IVF_CHUNK_SUFFIX: &str = ".chunk";

/// What one name inside `derived/memory_ivf/` is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryIvfEntry {
    /// A published manifest and its sequence.
    Manifest(u64),
    /// A manifest being written and not yet published.
    Staging(u64),
    /// The chunk segment directory.
    Chunks,
    /// A name this layout never writes.
    Foreign,
}

/// Classify a name inside `derived/memory_ivf/`.
///
/// Only the exact spelling [`SpacePaths::memory_ivf_manifest`] and
/// [`SpacePaths::memory_ivf_manifest_staging`] produce is recognised, so two
/// names can never denote one sequence.
#[must_use]
pub fn memory_ivf_entry(name: &std::ffi::OsStr) -> MemoryIvfEntry {
    let Some(name) = name.to_str() else {
        return MemoryIvfEntry::Foreign;
    };
    // protocol-token: directory name of Brain's data layout
    if name == MEMORY_IVF_CHUNKS_DIR {
        return MemoryIvfEntry::Chunks;
    }
    let Some(rest) = name.strip_prefix(MEMORY_IVF_MANIFEST_PREFIX) else {
        return MemoryIvfEntry::Foreign;
    };
    if let Some(digits) = rest.strip_suffix(MEMORY_IVF_STAGING_SUFFIX) {
        return canonical_sequence(digits).map_or(MemoryIvfEntry::Foreign, MemoryIvfEntry::Staging);
    }
    canonical_sequence(rest).map_or(MemoryIvfEntry::Foreign, MemoryIvfEntry::Manifest)
}

/// The sequence a chunk segment's file name carries, if it is one.
#[must_use]
pub fn memory_ivf_chunk_sequence(name: &std::ffi::OsStr) -> Option<u64> {
    canonical_sequence(name.to_str()?.strip_suffix(MEMORY_IVF_CHUNK_SUFFIX)?)
}

/// A sequence spelled exactly as `{sequence:010}` spells it.
fn canonical_sequence(digits: &str) -> Option<u64> {
    if !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let sequence = digits.parse::<u64>().ok()?;
    (format!("{sequence:010}") == digits).then_some(sequence)
}

/// `llm_cache.redb` — separate redb file for LLM extractor cache.
pub const LLM_CACHE_DB_FILE: &str = "llm_cache.redb";

/// `llm_credentials.redb` — one namespace's sealed provider keys.
///
/// Per namespace, and only per namespace: every row in it is keyed by the
/// namespace that registered it, so a store shared by the deployment is a
/// store every tenant's export has to be extracted from.
/// [`NamespacePaths::llm_credentials_db`] is the single definition of this
/// file's location.
///
/// The key that opens the rows is not beside them. It is the deployment's,
/// and a namespace's directory carries the credential as ciphertext only.
pub const LLM_CREDENTIALS_DB_FILE: &str = "llm_credentials.redb";

/// `keystore/` — one namespace's key material, inside the namespace's own
/// directory.
///
/// The keys that seal a namespace's rows sit beside those rows, under the same
/// address, so a namespace is one self-contained directory: nothing about
/// reaching its key material depends on what the namespace is called.
pub const KEYSTORE_DIR: &str = "keystore"; // protocol-token: directory name of Brain's data layout

/// `keystore/entity.keystore` — the entity graph's key tree for one
/// namespace, under the reserved entity scope.
pub const ENTITY_KEYSTORE_FILE: &str = "entity.keystore";

/// `keystore/spaces.keystore` — exact-generation custody for one namespace.
pub const SPACES_KEYSTORE_FILE: &str = "spaces.keystore";

/// `keystore/registry-spaces.keystore` — the namespace registry's space keys.
pub const REGISTRY_SPACES_KEYSTORE_FILE: &str = "registry-spaces.keystore";

/// `aids.cache` — the retrieval aids, beside the row store they were taken
/// out of.
///
/// Derived cache outside the snapshot set. The WAL does not record it.
pub const AIDS_CACHE_FILE: &str = "aids.cache";

// ---------------------------------------------------------------------------
// Typed view.
// ---------------------------------------------------------------------------

/// Typed view of a shard's on-disk paths. Constructed from the shard's
/// root directory.
///
/// Holds the root only; getters return fresh `PathBuf`s. Cheap to
/// construct, cheap to throw away — call sites can build one per
/// invocation without worrying about lifetimes.
#[derive(Debug, Clone)]
pub struct ShardPaths {
    pub root: PathBuf,
}

impl ShardPaths {
    /// Wrap a shard's root directory.
    #[must_use]
    pub fn at(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    // ---- Substrate ----

    #[must_use]
    pub fn shard_uuid(&self) -> PathBuf {
        self.root.join(SHARD_UUID_FILE)
    }

    #[must_use]
    pub fn arena(&self) -> PathBuf {
        self.root.join(ARENA_FILE)
    }

    #[must_use]
    pub fn metadata_db(&self) -> PathBuf {
        self.root.join(METADATA_DB_FILE)
    }

    #[must_use]
    pub fn wal_dir(&self) -> PathBuf {
        self.root.join(WAL_DIR)
    }

    /// This shard's durable operation receipts.
    #[must_use]
    pub fn receipts_db(&self) -> PathBuf {
        self.root.join(RECEIPTS_DB_FILE)
    }

    /// The parent directory containing every namespace store.
    #[must_use]
    pub fn ns_root(&self) -> PathBuf {
        self.root.join(NS_DIR)
    }

    #[must_use]
    /// The shard-level namespace ownership catalog.
    pub fn namespace_catalog(&self) -> PathBuf {
        self.root.join(NAMESPACE_CATALOG_FILE)
    }

    // ---- typed-graph phases ----

    #[must_use]
    pub fn entity_hnsw(&self) -> PathBuf {
        self.root.join(ENTITY_HNSW_FILE)
    }

    #[must_use]
    pub fn statement_hnsw(&self) -> PathBuf {
        self.root.join(STATEMENT_HNSW_FILE)
    }

    #[must_use]
    pub fn llm_cache_db(&self) -> PathBuf {
        self.root.join(LLM_CACHE_DB_FILE)
    }
}

/// The retrieval-aid cache belonging beside the row store at `metadata_db`.
///
/// The same path [`NamespacePaths::aids_cache`] returns, for the caller that
/// holds a row store's path and not the namespace it belongs to — the aid
/// cache is opened at the one moment a namespace's store comes into
/// existence, which is the moment that path is what is in hand. A row store
/// with no parent resolves against the working directory, as the opener
/// already did.
#[must_use]
pub fn aids_cache_beside(metadata_db: &Path) -> PathBuf {
    metadata_db
        .parent()
        .unwrap_or(Path::new("."))
        .join(AIDS_CACHE_FILE)
}

/// Typed view of one namespace's directory inside a shard.
///
/// Every store a namespace owns resolves through here — its rows, its spaces,
/// its retrieval aids and its key material — so no caller can address a store
/// at the shard root and have two namespaces land on the same file.
/// `metadata.redb` is the authoritative one; the arena, the HNSW files and
/// every space's lexical indexes are derived from it.
///
/// The directory is named by the namespace's address, never by its interned
/// id and never by its name: the id repeats on every shard, and a name can be
/// changed.
#[derive(Debug, Clone)]
pub struct NamespacePaths {
    /// The namespace's store directory.
    pub root: PathBuf,
    /// The address that names it.
    uuid: NamespaceUuid,
}

impl NamespacePaths {
    /// The directory the namespace at `uuid` owns inside `shard_root`.
    #[must_use]
    pub fn at(shard_root: impl AsRef<Path>, uuid: NamespaceUuid) -> Self {
        Self {
            root: shard_root.as_ref().join(NS_DIR).join(uuid.to_string()),
            uuid,
        }
    }

    /// The namespace's store directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The address this namespace's directory, keystore and destruction-log
    /// chain are all named by.
    #[must_use]
    pub fn uuid(&self) -> NamespaceUuid {
        self.uuid
    }

    #[must_use]
    /// The namespace's authoritative metadata database.
    pub fn metadata_db(&self) -> PathBuf {
        self.root.join(METADATA_DB_FILE)
    }

    #[must_use]
    /// The namespace's derived arena file.
    pub fn arena(&self) -> PathBuf {
        self.root.join(ARENA_FILE)
    }

    #[must_use]
    /// The namespace's derived entity HNSW file.
    pub fn entity_hnsw(&self) -> PathBuf {
        self.root.join(ENTITY_HNSW_FILE)
    }

    #[must_use]
    /// The namespace's derived statement HNSW file.
    pub fn statement_hnsw(&self) -> PathBuf {
        self.root.join(STATEMENT_HNSW_FILE)
    }

    #[must_use]
    /// The namespace's derived LLM cache database.
    pub fn llm_cache_db(&self) -> PathBuf {
        self.root.join(LLM_CACHE_DB_FILE)
    }

    #[must_use]
    /// The parent of every space's directory inside this namespace.
    pub fn spaces_root(&self) -> PathBuf {
        self.root.join(SPACES_DIR)
    }

    #[must_use]
    /// The typed paths one space owns inside this namespace.
    ///
    /// A space is named by its own id, which is deployment-unique, so it
    /// needs no catalog of its own: the namespace's address places the
    /// directory and the space id names it.
    pub fn space(&self, space: brain_core::SpaceId) -> SpacePaths {
        SpacePaths::at(&self.root, space)
    }

    #[must_use]
    /// The namespace's sealed provider credentials.
    ///
    /// Holds every credential this namespace registered, sealed under the
    /// deployment's key — which is not in this directory, so a copy of it
    /// opens nothing.
    pub fn llm_credentials_db(&self) -> PathBuf {
        self.root.join(LLM_CREDENTIALS_DB_FILE)
    }

    #[must_use]
    /// The namespace's retrieval-aid cache, beside its row store.
    pub fn aids_cache(&self) -> PathBuf {
        self.root.join(AIDS_CACHE_FILE)
    }

    #[must_use]
    /// The directory holding this namespace's key material.
    pub fn keystore_dir(&self) -> PathBuf {
        self.root.join(KEYSTORE_DIR)
    }

    #[must_use]
    /// The entity graph's key tree for this namespace.
    pub fn entity_keystore(&self) -> PathBuf {
        self.keystore_dir().join(ENTITY_KEYSTORE_FILE)
    }

    #[must_use]
    /// Exact-generation custody for this namespace.
    pub fn spaces_keystore(&self) -> PathBuf {
        self.keystore_dir().join(SPACES_KEYSTORE_FILE)
    }

    #[must_use]
    /// Namespace registry space keys.
    pub fn registry_spaces_keystore(&self) -> PathBuf {
        self.keystore_dir().join(REGISTRY_SPACES_KEYSTORE_FILE)
    }
}

// ---------------------------------------------------------------------------
// WAL segment accounting.
// ---------------------------------------------------------------------------

/// Sum the on-disk size of every WAL segment in `wal_dir` and count
/// them. Returns `(total_bytes, segment_count)`.
///
/// A segment is any regular file whose extension is `wal` — the same
/// key the recovery scan and rollover writer use. Files that vanish
/// mid-scan (a retention sweep rotating a segment away under us) are
/// skipped rather than failing the whole count, so a `/metrics` scrape
/// never errors on a benign race; a single missing segment only
/// understates the total for one scrape. A `read_dir` failure on the
/// directory itself yields `(0, 0)`.
///
/// ```no_run
/// use brain_storage::ShardPaths;
/// let paths = ShardPaths::at("/data/shard-0");
/// let (bytes, segments) = brain_storage::wal_segment_stats(&paths.wal_dir());
/// println!("wal: {bytes} bytes across {segments} segments");
/// ```
#[must_use]
pub fn wal_segment_stats(wal_dir: &Path) -> (u64, u64) {
    let Ok(entries) = std::fs::read_dir(wal_dir) else {
        return (0, 0);
    };
    let mut total_bytes = 0u64;
    let mut segment_count = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        // protocol-token: WAL segment file extension
        if path.extension().and_then(|s| s.to_str()) != Some("wal") {
            continue;
        }
        // A segment rotated away between read_dir and metadata is a
        // benign race on the scrape path: skip it.
        if let Ok(meta) = std::fs::metadata(&path) {
            if meta.is_file() {
                total_bytes += meta.len();
                segment_count += 1;
            }
        }
    }
    (total_bytes, segment_count)
}

// ---------------------------------------------------------------------------
// Directory bootstrap.
// ---------------------------------------------------------------------------

/// Idempotent mkdir for every directory the shard layout requires:
/// the root, `wal/`, and `ns/`.
///
/// No lexical index directory is created here, because none exists at the
/// shard root: each belongs to one space and is created by the lexical index
/// opener the first time that space's index is opened.
///
/// Files (`arena.bin`, `metadata.redb`, `*.hnsw`, `llm_cache.redb`)
/// are NOT created here — their owning modules open or create them on
/// demand. Existing files in the shard root are left untouched.
///
/// Returns `Ok(())` when every directory is present after the call.
pub fn ensure_dirs(root: &Path) -> std::io::Result<()> {
    let p = ShardPaths::at(root);
    std::fs::create_dir_all(p.root())?;
    std::fs::create_dir_all(p.wal_dir())?;
    std::fs::create_dir_all(p.ns_root())?;
    Ok(())
}

/// Create the store directories at a resolved namespace address.
/// Repeated calls are idempotent.
///
/// No lexical index directory is created here: each belongs to one space.
pub fn ensure_namespace_dirs_at(paths: &NamespacePaths) -> std::io::Result<()> {
    std::fs::create_dir_all(paths.root())?;
    std::fs::create_dir_all(paths.keystore_dir())?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

// Tests create real directories (`mkdir`). Gated out under miri, which cannot
// perform those syscalls; the syscall-free tests in other modules still run.
#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;

    fn space() -> brain_core::SpaceId {
        brain_core::SpaceId(uuid::Uuid::from_u128(0xA1))
    }

    #[test]
    fn shard_paths_join_correctly() {
        let p = ShardPaths::at("/data/shard-007");
        assert_eq!(p.shard_uuid(), PathBuf::from("/data/shard-007/shard.uuid"));
        assert_eq!(p.arena(), PathBuf::from("/data/shard-007/arena.bin"));
        assert_eq!(
            p.metadata_db(),
            PathBuf::from("/data/shard-007/metadata.redb")
        );
        assert_eq!(p.wal_dir(), PathBuf::from("/data/shard-007/wal"));
        assert_eq!(
            p.entity_hnsw(),
            PathBuf::from("/data/shard-007/entity.hnsw")
        );
        assert_eq!(
            p.statement_hnsw(),
            PathBuf::from("/data/shard-007/statement.hnsw")
        );
        assert_eq!(
            p.llm_cache_db(),
            PathBuf::from("/data/shard-007/llm_cache.redb")
        );
    }

    #[test]
    fn ensure_dirs_creates_all_required_paths() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("shard-0");
        ensure_dirs(&root).expect("ensure_dirs");

        let p = ShardPaths::at(&root);
        assert!(p.root().is_dir(), "shard root should exist");
        assert!(p.wal_dir().is_dir(), "wal/ should exist");
        assert!(p.ns_root().is_dir(), "ns/ should exist");
        assert!(
            !root.join(STATEMENTS_TANTIVY_DIR).exists(),
            "no lexical index directory exists at the shard root"
        );
        assert!(
            !root.join(MEMORY_TEXT_TANTIVY_DIR).exists(),
            "no lexical index directory exists at the shard root"
        );

        // Files are NOT created by ensure_dirs.
        assert!(!p.shard_uuid().exists(), "shard.uuid not created here");
        assert!(!p.arena().exists(), "arena.bin not created here");
        assert!(!p.metadata_db().exists(), "metadata.redb not created here");
        assert!(!p.entity_hnsw().exists(), "entity.hnsw not created here");
        assert!(
            !p.statement_hnsw().exists(),
            "statement.hnsw not created here"
        );
        assert!(
            !p.llm_cache_db().exists(),
            "llm_cache.redb not created here"
        );
    }

    /// The disk vector index sits inside the generation's droppable `derived/`
    /// directory, and every name it writes reads back as the sequence that
    /// wrote it, while a respelling of that sequence is foreign.
    #[test]
    fn disk_index_names_read_back_as_the_sequence_that_wrote_them() {
        let space = SpacePaths::at("/data/ns", space());
        assert!(space.memory_ivf().starts_with(space.derived()));
        assert!(space.memory_ivf_chunks().starts_with(space.memory_ivf()));
        for sequence in [0, 1, 42, u64::MAX] {
            let manifest = space.memory_ivf_manifest(sequence);
            let staging = space.memory_ivf_manifest_staging(sequence);
            let chunk = space.memory_ivf_chunk_segment(sequence);
            assert_eq!(
                memory_ivf_entry(manifest.file_name().unwrap()),
                MemoryIvfEntry::Manifest(sequence)
            );
            assert_eq!(
                memory_ivf_entry(staging.file_name().unwrap()),
                MemoryIvfEntry::Staging(sequence)
            );
            assert_eq!(
                memory_ivf_chunk_sequence(chunk.file_name().unwrap()),
                Some(sequence)
            );
        }
        for foreign in [
            "manifest-1",
            "manifest-+000000001",
            "manifest-0000000001.tmp",
            "x",
        ] {
            assert_eq!(
                memory_ivf_entry(std::ffi::OsStr::new(foreign)),
                MemoryIvfEntry::Foreign
            );
        }
        assert_eq!(
            memory_ivf_entry(std::ffi::OsStr::new(MEMORY_IVF_CHUNKS_DIR)),
            MemoryIvfEntry::Chunks
        );
        assert_eq!(
            memory_ivf_chunk_sequence(std::ffi::OsStr::new("1.chunk")),
            None
        );
    }

    #[test]
    fn ensure_dirs_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("shard-0");
        ensure_dirs(&root).expect("first call");
        ensure_dirs(&root).expect("second call must also succeed");
        let p = ShardPaths::at(&root);
        assert!(p.wal_dir().is_dir());
        assert!(p.ns_root().is_dir());
    }

    #[test]
    fn wal_segment_stats_sums_only_dot_wal_files() {
        let dir = tempfile::tempdir().unwrap();
        let wal = dir.path().join("wal");
        std::fs::create_dir_all(&wal).unwrap();

        std::fs::write(wal.join("0000000000.wal"), vec![0u8; 100]).unwrap();
        std::fs::write(wal.join("0000000001.wal"), vec![0u8; 250]).unwrap();
        // Non-segment files must not be counted.
        std::fs::write(wal.join("scratch.tmp"), vec![0u8; 9999]).unwrap();
        std::fs::write(wal.join("notes.txt"), vec![0u8; 9999]).unwrap();

        let (bytes, segments) = wal_segment_stats(&wal);
        assert_eq!(bytes, 350);
        assert_eq!(segments, 2);
    }

    #[test]
    fn wal_segment_stats_missing_dir_is_zero() {
        let dir = tempfile::tempdir().unwrap();
        let absent = dir.path().join("does-not-exist");
        assert_eq!(wal_segment_stats(&absent), (0, 0));
    }

    #[test]
    fn ensure_dirs_preserves_existing_substrate_files() {
        // Simulate an upgrade: a pre-existing shard with no schema
        // declared yet — arena.bin, metadata.redb, shard.uuid, and a
        // WAL segment, but no opaque-body files on disk.
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("shard-0");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(root.join(WAL_DIR)).unwrap();

        let arena = root.join(ARENA_FILE);
        let metadata = root.join(METADATA_DB_FILE);
        let uuid_file = root.join(SHARD_UUID_FILE);
        let seg = root.join(WAL_DIR).join("0000000001.wal");
        std::fs::write(&arena, b"existing-arena-marker").unwrap();
        std::fs::write(&metadata, b"existing-metadata-marker").unwrap();
        std::fs::write(&uuid_file, [0xAB; 16]).unwrap();
        std::fs::write(&seg, b"existing-wal-segment").unwrap();

        ensure_dirs(&root).expect("ensure_dirs over existing shard");

        // Pre-existing files: byte-for-byte untouched.
        assert_eq!(std::fs::read(&arena).unwrap(), b"existing-arena-marker");
        assert_eq!(
            std::fs::read(&metadata).unwrap(),
            b"existing-metadata-marker"
        );
        assert_eq!(std::fs::read(&uuid_file).unwrap(), [0xAB; 16]);
        assert_eq!(std::fs::read(&seg).unwrap(), b"existing-wal-segment");

        // New dirs landed.
        let p = ShardPaths::at(&root);
        assert!(p.wal_dir().is_dir());
        assert!(p.ns_root().is_dir());
    }

    #[test]
    fn namespace_paths_resolve_under_the_ns_directory() {
        let uuid = NamespaceUuid::allocate();
        let p = NamespacePaths::at("/data/shard-007", uuid);
        let root = PathBuf::from(format!("/data/shard-007/ns/{uuid}"));
        assert_eq!(p.root(), root);
        assert_eq!(p.metadata_db(), root.join("metadata.redb"));
        assert_eq!(p.arena(), root.join("arena.bin"));
        assert_eq!(p.entity_hnsw(), root.join("entity.hnsw"));
        assert_eq!(p.statement_hnsw(), root.join("statement.hnsw"));
        assert_eq!(p.llm_cache_db(), root.join("llm_cache.redb"));
        assert_eq!(p.llm_credentials_db(), root.join("llm_credentials.redb"));
        assert_ne!(
            p.metadata_db(),
            PathBuf::from("/data/shard-007/metadata.redb")
        );
    }

    /// A namespace's rows and its key material are reachable from ONE
    /// directory: everything a namespace owns hangs off its address.
    #[test]
    fn a_namespaces_rows_and_keys_live_under_one_directory() {
        let p = NamespacePaths::at("/data/shard-007", NamespaceUuid::allocate());
        for path in [
            p.metadata_db(),
            p.aids_cache(),
            p.space(space()).memory_text_tantivy(),
            p.space(space()).statements_tantivy(),
            p.entity_keystore(),
            p.spaces_keystore(),
            p.registry_spaces_keystore(),
            p.llm_credentials_db(),
        ] {
            assert!(
                path.starts_with(p.root()),
                "{} escapes the namespace directory",
                path.display(),
            );
        }
        assert_ne!(p.entity_keystore(), p.spaces_keystore());
        assert_ne!(p.registry_spaces_keystore(), p.spaces_keystore());
        assert_ne!(p.registry_spaces_keystore(), p.entity_keystore());
    }

    /// The directory name does not move when the namespace is renamed: it is
    /// the address the catalog allocated, and a name is only a label.
    #[test]
    fn a_namespaces_directory_survives_a_rename() {
        let dir = tempfile::tempdir().unwrap();
        ensure_dirs(dir.path()).unwrap();
        let id = brain_core::NamespaceId::from(1);
        let before = crate::NamespaceCatalog::reconcile(dir.path(), &[(1, "acme".into())])
            .unwrap()
            .lookup(id)
            .unwrap();
        let after = crate::NamespaceCatalog::reconcile(dir.path(), &[(1, "acme-eu".into())])
            .unwrap()
            .lookup(id)
            .unwrap();

        assert_eq!(before.uuid(), after.uuid());
        assert_eq!(before.root(), after.root());
    }

    /// Two shards hand their first tenant the same interned id. Their
    /// directories must still be two.
    #[test]
    fn two_shards_first_tenants_do_not_collide() {
        let dir = tempfile::tempdir().unwrap();
        let one = dir.path().join("shard-a");
        let two = dir.path().join("shard-b");
        ensure_dirs(&one).unwrap();
        ensure_dirs(&two).unwrap();
        let id = brain_core::NamespaceId::from(1);
        let a = crate::NamespaceCatalog::reconcile(&one, &[])
            .unwrap()
            .resolve(id)
            .unwrap();
        let b = crate::NamespaceCatalog::reconcile(&two, &[])
            .unwrap()
            .resolve(id)
            .unwrap();
        assert_ne!(
            a.root().file_name(),
            b.root().file_name(),
            "two tenants interned as id 1 on two shards share no directory name",
        );
        assert_ne!(a.entity_keystore(), b.entity_keystore());
    }

    #[test]
    fn two_namespaces_resolve_to_disjoint_store_directories() {
        let one = NamespacePaths::at("/data/shard-007", NamespaceUuid::allocate());
        let two = NamespacePaths::at("/data/shard-007", NamespaceUuid::allocate());
        let one_paths = [
            one.metadata_db(),
            one.arena(),
            one.space(space()).memory_text_tantivy(),
            one.space(space()).statements_tantivy(),
            one.entity_hnsw(),
            one.statement_hnsw(),
            one.llm_cache_db(),
            one.entity_keystore(),
            one.spaces_keystore(),
            one.llm_credentials_db(),
        ];
        let two_paths = [
            two.metadata_db(),
            two.arena(),
            two.space(space()).memory_text_tantivy(),
            two.space(space()).statements_tantivy(),
            two.entity_hnsw(),
            two.statement_hnsw(),
            two.llm_cache_db(),
            two.entity_keystore(),
            two.spaces_keystore(),
            two.llm_credentials_db(),
        ];
        assert!(one_paths.iter().all(|path| !two_paths.contains(path)));
    }

    #[test]
    fn ensure_namespace_dirs_creates_the_namespace_and_its_subdirectories() {
        let dir = tempfile::tempdir().unwrap();
        ensure_dirs(dir.path()).unwrap();
        let id = brain_core::NamespaceId::from(7);
        let p = crate::NamespaceCatalog::reconcile(dir.path(), &[(id.raw(), "acme".into())])
            .unwrap()
            .lookup(id)
            .unwrap();
        ensure_namespace_dirs_at(&p).unwrap();
        assert!(p.root().is_dir());
        assert!(p.keystore_dir().is_dir());
        assert!(!p.root().join(MEMORY_TEXT_TANTIVY_DIR).exists());
        assert!(!p.root().join(STATEMENTS_TANTIVY_DIR).exists());
        assert!(!p.metadata_db().exists());
        assert!(!p.arena().exists());
        assert!(!p.entity_hnsw().exists());
        assert!(!p.statement_hnsw().exists());
        assert!(!p.llm_cache_db().exists());
        assert!(!p.entity_keystore().exists());
        assert!(!p.spaces_keystore().exists());
    }

    /// The aid-cache path has ONE definition, and both production routes to
    /// it resolve through this module.
    ///
    /// A namespace's typed accessor and the beside-a-row-store form are the
    /// only two ways the engine names this file, and they must name the same
    /// one: the derivation workers fill the cache the store's opener created,
    /// and a second spelling would leave a filled cache nothing reads.
    #[test]
    fn both_routes_to_the_aid_cache_resolve_through_this_module() {
        let p = NamespacePaths::at("/data/shard-007", NamespaceUuid::allocate());
        assert_eq!(p.aids_cache(), p.root().join("aids.cache"));
        assert_eq!(
            aids_cache_beside(&p.metadata_db()),
            p.aids_cache(),
            "the opener's path and the namespace's typed path are one file"
        );
        assert_ne!(
            p.aids_cache(),
            p.llm_cache_db(),
            "the aid cache and the LLM cache are different files"
        );
    }

    /// The aid cache is created by its owning module on first use, not by the
    /// directory bootstrap — the same rule every file in this layout follows,
    /// and the one that lets an absent cache be a cold cache rather than a
    /// missing dependency.
    #[test]
    fn ensure_namespace_dirs_does_not_create_the_aid_cache() {
        let dir = tempfile::tempdir().unwrap();
        ensure_dirs(dir.path()).unwrap();
        let id = brain_core::NamespaceId::from(7);
        let p = crate::NamespaceCatalog::reconcile(dir.path(), &[(id.raw(), "acme".into())])
            .unwrap()
            .lookup(id)
            .unwrap();
        ensure_namespace_dirs_at(&p).unwrap();
        assert!(!p.aids_cache().exists());
    }

    /// A namespace's provider credentials are inside its own directory and
    /// not at the shard root, so one namespace cannot open another's and a
    /// copy of the directory carries them.
    #[test]
    fn a_namespaces_provider_credentials_are_inside_its_own_directory() {
        let one = NamespacePaths::at("/data/shard-007", NamespaceUuid::allocate());
        let two = NamespacePaths::at("/data/shard-007", NamespaceUuid::allocate());
        assert!(one.llm_credentials_db().starts_with(one.root()));
        assert_ne!(one.llm_credentials_db(), two.llm_credentials_db());
        assert_ne!(
            one.llm_credentials_db(),
            PathBuf::from("/data/shard-007/llm_credentials.redb"),
            "the credential store is not at the shard root",
        );
    }

    /// The credential file is created by the store that opens it, not by the
    /// directory bootstrap — the rule every file in this layout follows.
    #[test]
    fn ensure_namespace_dirs_does_not_create_the_credential_store() {
        let dir = tempfile::tempdir().unwrap();
        ensure_dirs(dir.path()).unwrap();
        let id = brain_core::NamespaceId::from(7);
        let p = crate::NamespaceCatalog::reconcile(dir.path(), &[(id.raw(), "acme".into())])
            .unwrap()
            .lookup(id)
            .unwrap();
        ensure_namespace_dirs_at(&p).unwrap();
        assert!(!p.llm_credentials_db().exists());
    }

    #[test]
    fn ensure_namespace_dirs_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        ensure_dirs(dir.path()).unwrap();
        let id = brain_core::NamespaceId::from(7);
        let p = crate::NamespaceCatalog::reconcile(dir.path(), &[(id.raw(), "acme".into())])
            .unwrap()
            .lookup(id)
            .unwrap();
        ensure_namespace_dirs_at(&p).unwrap();
        ensure_namespace_dirs_at(&p).unwrap();
        assert!(p.root().is_dir());
    }

    #[test]
    fn ensure_dirs_creates_the_shared_wal_and_the_namespace_root() {
        let dir = tempfile::tempdir().unwrap();
        ensure_dirs(dir.path()).unwrap();
        let p = ShardPaths::at(dir.path());
        assert!(p.wal_dir().is_dir());
        assert!(p.ns_root().is_dir());
        assert_eq!(std::fs::read_dir(p.ns_root()).unwrap().count(), 0);
    }

    /// The per-namespace path is the ONLY definition of each lexical index
    /// directory's location.
    ///
    /// Asserted by searching every `.rs` file in the workspace for either
    /// directory name written as a string literal: that is a definition of a
    /// location, and it belongs to this module alone. A second definition
    /// elsewhere is how a filled index comes to have no reader — and a
    /// shard-root one in particular is how two tenants' postings end up in
    /// one file. The names appearing in prose are not definitions and are not
    /// checked.
    #[test]
    fn each_lexical_directory_location_is_defined_in_this_module_and_nowhere_else() {
        fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if path.is_dir() {
                    if name == "target" || name == ".git" {
                        continue;
                    }
                    walk(&path, out);
                } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                    out.push(path);
                }
            }
        }

        // `<repo>/crates/brain-storage` -> `<repo>/crates`
        let crates_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates root")
            .to_path_buf();
        let this_file = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/layout.rs");

        let mut sources = Vec::new();
        walk(&crates_root, &mut sources);
        assert!(
            sources.len() > 50,
            "the walk found {} source files, which is too few to be the workspace",
            sources.len()
        );

        let quoted_memory_text = format!("\"{MEMORY_TEXT_TANTIVY_DIR}\"");
        let quoted_statements = format!("\"{STATEMENTS_TANTIVY_DIR}\"");
        let mut offenders: Vec<String> = Vec::new();
        for source in sources {
            if source == this_file {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&source) else {
                continue;
            };
            if text.contains(&quoted_memory_text) || text.contains(&quoted_statements) {
                offenders.push(source.display().to_string());
            }
        }
        offenders.sort();
        assert!(
            offenders.is_empty(),
            "a lexical directory location is defined outside this module: {offenders:#?}",
        );
    }

    /// A space's lexical directories sit inside its own `derived/` directory,
    /// so one space's index can never be the file a sibling space in the same
    /// namespace opens, and the namespace root holds neither index.
    #[test]
    fn each_space_owns_its_own_lexical_directories() {
        let namespace = NamespacePaths::at("/data/shard-007", NamespaceUuid::allocate());
        let one = namespace.space(space());
        let two = namespace.space(brain_core::SpaceId(uuid::Uuid::from_u128(0xB2)));
        assert_eq!(
            one.memory_text_tantivy(),
            one.root().join("derived").join("memory_text.tantivy")
        );
        assert_eq!(
            one.statements_tantivy(),
            one.root().join("derived").join("statements.tantivy")
        );
        assert_ne!(one.memory_text_tantivy(), two.memory_text_tantivy());
        assert_ne!(one.statements_tantivy(), two.statements_tantivy());
        assert!(one.memory_text_tantivy().starts_with(one.derived()));
        assert!(one.statements_tantivy().starts_with(one.derived()));
        assert_ne!(
            one.memory_text_tantivy().parent(),
            Some(namespace.root()),
            "no lexical index sits directly in the namespace directory",
        );
    }
}

/// Typed view of one space's directory inside a namespace.
///
/// A space is the unit every read and write already names: the request
/// carries `(namespace, space)` and the directory is that pair made physical.
/// Nothing addressed through here reaches another space, so a scan ranges
/// over exactly the rows the caller owns and a space filter has nothing left
/// to remove.
///
/// `tip` and `vectors/` are authoritative; `derived/` is not, and may be
/// removed whole at any moment.
#[derive(Debug, Clone)]
pub struct SpacePaths {
    /// The space's directory.
    pub root: PathBuf,
}

impl SpacePaths {
    /// The directory `space` owns inside the namespace rooted at
    /// `namespace_root`.
    #[must_use]
    pub fn at(namespace_root: impl AsRef<Path>, space: brain_core::SpaceId) -> Self {
        Self {
            root: namespace_root
                .as_ref()
                .join(SPACES_DIR)
                .join(space.0.to_string()),
        }
    }

    /// The space's directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The space's monotonic watermark.
    #[must_use]
    pub fn tip(&self) -> PathBuf {
        self.root.join(SPACE_TIP_FILE)
    }

    /// The space's sealed vector segments.
    #[must_use]
    pub fn vectors(&self) -> PathBuf {
        self.root.join(SPACE_VECTORS_DIR)
    }

    /// One vector segment, named for its sequence number and zero-padded to
    /// ten digits so a directory listing is in append order.
    #[must_use]
    pub fn vector_segment(&self, sequence: u64) -> PathBuf {
        self.vectors().join(format!("{sequence:010}.vec"))
    }

    /// The space's droppable indexes.
    #[must_use]
    pub fn derived(&self) -> PathBuf {
        self.root.join(SPACE_DERIVED_DIR)
    }

    /// The space's BM25 index over its memory text.
    #[must_use]
    pub fn memory_text_tantivy(&self) -> PathBuf {
        self.derived().join(MEMORY_TEXT_TANTIVY_DIR)
    }

    /// The space's BM25 index over its statement text.
    #[must_use]
    pub fn statements_tantivy(&self) -> PathBuf {
        self.derived().join(STATEMENTS_TANTIVY_DIR)
    }

    /// The space's on-disk vector index.
    #[must_use]
    pub fn memory_ivf(&self) -> PathBuf {
        self.derived().join(MEMORY_IVF_DIR)
    }

    /// The disk vector index's chunk segments.
    #[must_use]
    pub fn memory_ivf_chunks(&self) -> PathBuf {
        self.memory_ivf().join(MEMORY_IVF_CHUNKS_DIR)
    }

    /// One chunk segment, named for its sequence and zero-padded to ten digits
    /// so a directory listing is in append order.
    #[must_use]
    pub fn memory_ivf_chunk_segment(&self, sequence: u64) -> PathBuf {
        self.memory_ivf_chunks()
            .join(format!("{sequence:010}{MEMORY_IVF_CHUNK_SUFFIX}"))
    }

    /// The published manifest of one sequence.
    #[must_use]
    pub fn memory_ivf_manifest(&self, sequence: u64) -> PathBuf {
        self.memory_ivf()
            .join(format!("{MEMORY_IVF_MANIFEST_PREFIX}{sequence:010}"))
    }

    /// Where the manifest of one sequence is written before it is published.
    #[must_use]
    pub fn memory_ivf_manifest_staging(&self, sequence: u64) -> PathBuf {
        self.memory_ivf().join(format!(
            "{MEMORY_IVF_MANIFEST_PREFIX}{sequence:010}{MEMORY_IVF_STAGING_SUFFIX}"
        ))
    }

    /// Create the space's directories, including every parent.
    ///
    /// Idempotent: a directory that already exists is left as it is.
    ///
    /// # Errors
    /// Any failure creating a directory.
    pub fn ensure_dirs(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(self.vectors())?;
        std::fs::create_dir_all(self.derived())?;
        Ok(())
    }
}

/// Published incarnations of a space.
pub const SPACE_GENERATIONS_DIR: &str = "generations";

/// Parent of unpublished generations.
pub const SPACE_STAGING_DIR: &str = ".staging";

/// A generation's publication record.
pub const SPACE_PUBLICATION_FILE: &str = "space.json";

/// A generation's authoritative records database.
pub const SPACE_RECORDS_FILE: &str = "records.redb";

/// Exact physical owner of one space incarnation.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SpaceIdentity {
    namespace: NamespaceUuid,
    space: brain_core::SpaceId,
    generation: uuid::Uuid,
}

impl SpaceIdentity {
    /// Anonymous identities and a nil incarnation cannot own stored data.
    pub fn new(
        namespace: NamespaceUuid,
        space: brain_core::SpaceId,
        generation: uuid::Uuid,
    ) -> Result<Self, SpaceLayoutError> {
        if namespace.as_bytes() == &[0; 16] {
            return Err(SpaceLayoutError::NilIdentity("namespace"));
        }
        if space.0.is_nil() {
            return Err(SpaceLayoutError::NilIdentity("space"));
        }
        if generation.is_nil() {
            return Err(SpaceLayoutError::NilIdentity("generation"));
        }
        Ok(Self {
            namespace,
            space,
            generation,
        })
    }

    #[must_use]
    pub fn namespace(self) -> NamespaceUuid {
        self.namespace
    }

    #[must_use]
    pub fn space(self) -> brain_core::SpaceId {
        self.space
    }

    #[must_use]
    pub fn generation(self) -> uuid::Uuid {
        self.generation
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SpaceLayoutError {
    #[error("nil physical space {0}")]
    NilIdentity(&'static str),
    #[error("physical space namespace does not match its namespace path")]
    NamespaceMismatch,
    #[error("space layout requires an absolute bounded shard root without parent components")]
    InvalidAnchor,
    #[error("namespace path does not match its authenticated shard root")]
    NamespacePathMismatch,
}

/// Paths for one exact generation under a caller-authenticated shard root.
///
/// Construction computes paths without creating or admitting any filesystem
/// object. The shard root and namespace mapping come from the routing owner.
#[derive(Clone, Debug)]
pub struct SpaceGenerationPaths {
    namespace_root: PathBuf,
    identity: SpaceIdentity,
    root: PathBuf,
    staged_root: PathBuf,
}

impl SpaceGenerationPaths {
    /// The entries a generation directory holds: its publication record,
    /// records file, tip, vectors directory and derived directory.
    pub const MEMBERS: usize = 5;

    pub fn new(
        shard_root: &Path,
        namespace: &NamespacePaths,
        identity: SpaceIdentity,
    ) -> Result<Self, SpaceLayoutError> {
        if !shard_root.is_absolute()
            || shard_root.as_os_str().len() > 2048
            || shard_root.components().count() > 64
            || shard_root.components().any(|component| {
                !matches!(
                    component,
                    std::path::Component::RootDir | std::path::Component::Normal(_)
                )
            })
        {
            return Err(SpaceLayoutError::InvalidAnchor);
        }
        if namespace.uuid() != identity.namespace() {
            return Err(SpaceLayoutError::NamespaceMismatch);
        }
        let expected = NamespacePaths::at(shard_root, identity.namespace());
        if namespace.root() != expected.root() {
            return Err(SpaceLayoutError::NamespacePathMismatch);
        }
        let space_root = expected
            .root()
            .join(SPACES_DIR)
            .join(identity.space().0.to_string());
        let generation = identity.generation().to_string();
        Ok(Self {
            namespace_root: expected.root().to_path_buf(),
            identity,
            root: space_root.join(SPACE_GENERATIONS_DIR).join(&generation),
            staged_root: space_root.join(SPACE_STAGING_DIR).join(generation),
        })
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    #[must_use]
    pub fn namespace_root(&self) -> &Path {
        &self.namespace_root
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    #[must_use]
    pub fn staged_root(&self) -> &Path {
        &self.staged_root
    }

    #[must_use]
    pub fn publication_record(&self) -> PathBuf {
        self.root.join(SPACE_PUBLICATION_FILE)
    }

    #[must_use]
    pub fn staged_publication_record(&self) -> PathBuf {
        self.staged_root.join(SPACE_PUBLICATION_FILE)
    }

    #[must_use]
    pub fn records(&self) -> PathBuf {
        self.root.join(SPACE_RECORDS_FILE)
    }

    #[must_use]
    pub fn staged_records(&self) -> PathBuf {
        self.staged_root.join(SPACE_RECORDS_FILE)
    }

    #[must_use]
    pub fn staged_tip(&self) -> PathBuf {
        self.staged_root.join(SPACE_TIP_FILE)
    }

    #[must_use]
    pub fn staged_vectors(&self) -> PathBuf {
        self.staged_root.join(SPACE_VECTORS_DIR)
    }

    #[must_use]
    pub fn staged_derived(&self) -> PathBuf {
        self.staged_root.join(SPACE_DERIVED_DIR)
    }

    #[must_use]
    pub fn tip(&self) -> PathBuf {
        self.root.join(SPACE_TIP_FILE)
    }

    #[must_use]
    pub fn vectors(&self) -> PathBuf {
        self.root.join(SPACE_VECTORS_DIR)
    }

    #[must_use]
    pub fn derived(&self) -> PathBuf {
        self.root.join(SPACE_DERIVED_DIR)
    }
}
