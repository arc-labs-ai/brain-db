//! `MetadataDb` — the public composition layer over the main metadata
//! database's tables in `crate::tables`.
//!
//! ## Surface
//!
//! - [`MetadataDb::open`] — opens or creates the redb file at the given
//!   path, then runs [`crate::storage_version::open_or_init_schema`] to either
//!   initialise a fresh DB at the current schema version or verify an
//!   existing file's version is compatible.
//! - [`MetadataDb::read_txn`] — `&self`; many can coexist (redb MVCC).
//! - [`MetadataDb::write_txn`] — `&self`; redb itself serialises writes
//!   per database. The single-writer-per-shard discipline lives at the
//!   shard's writer task, not in the borrow checker — Brain wraps
//!   `MetadataDb` in `Arc` so readers and the writer task share one
//!   handle without a mutex blocking reads against reads.
//! - [`MetadataDb::schema_version`] — cached at open; cheap.
//! - [`MetadataDb::path`], [`MetadataDb::db`] — diagnostics and an
//!   escape hatch for operations the wrapper doesn't surface.
//!
//! ## What does NOT live here
//!
//! - **`impl MetadataSink for MetadataDb`** — lives in `recovery/`.
//! - **Typed convenience methods** (`db.get_memory(&id)` etc.) —
//!   deliberately omitted. Callers open multiple tables inside one
//!   write transaction; wrapping each row type in a dedicated method
//!   would (a) duplicate redb's API, (b) break batching, (c) hide
//!   transaction granularity from the caller. Callers
//!   `use brain_metadata::tables::memory::MEMORIES_TABLE;` and open
//!   whatever they need.
//! - **Cached table handles** — profile-driven; not done yet.
//! - **Write-transaction timeout** — writer-task concern; `MetadataDb`
//!   doesn't auto-abort.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

use parking_lot::Mutex;
use redb::{Database, ReadTransaction, ReadableDatabase, TransactionError, WriteTransaction};

use crate::entity::ops::EntityOpError;
use crate::registry::keys::{RefuseSpaceKeys, SpaceKeys};
use crate::storage_version::SchemaError;
use crate::system_schema::SystemSchemaError;
use crate::tables::checkpoint::{max_durable_lsn, CHECKPOINTS_TABLE};
use crate::tables::entity_mention::{EntityKeys, MentionKeyError};

/// Public type wrapping the redb metadata file.
///
/// Designed to be shared via `Arc<MetadataDb>` across a shard's reader
/// paths and its single writer task. Reads (`read_txn`) and writes
/// (`write_txn`) both take `&self` because redb itself coordinates
/// MVCC reads and per-database write serialisation; wrapping the
/// handle in a mutex would only block readers against readers without
/// adding any actual safety. The single-writer-per-shard invariant is
/// enforced architecturally — one dedicated writer task per shard
/// drives `write_txn` — not by the borrow checker.
pub struct MetadataDb {
    pub(crate) db: Database,
    schema_version: u32,
    path: PathBuf,

    /// Cached recovery target. Loaded at [`MetadataDb::open`] from the
    /// `checkpoints` table's most-recent row; advanced by
    /// [`crate::sink::MetadataSink::apply`] on `CheckpointEnd`.
    ///
    /// Stored atomically so reader callers (snapshot durability lookups,
    /// retention workers) can observe the watermark through
    /// `Arc<MetadataDb>` without taking a mutex.
    pub(crate) durable_lsn: AtomicU64,

    /// In-flight checkpoints seen but not yet `CheckpointEnd`-paired.
    /// Maps `checkpoint_id → started_at_unix_nanos`. Transient: any
    /// entry surviving across a restart is implicitly discarded
    /// (incomplete checkpoint is ignored).
    ///
    /// Mutated only by the per-shard recovery / checkpoint apply path,
    /// which runs single-threaded inside the writer task. The mutex is
    /// here purely so the field is reachable through `&self` for the
    /// trait-required `MetadataSink::apply(&mut self)` impl while
    /// production code holds the DB through `Arc<MetadataDb>`.
    pub(crate) pending_checkpoints: Mutex<HashMap<u64, u64>>,

    /// The key source the entity graph reads: the MAC key its name tags
    /// are computed under, and the per-subject data keys its mentions
    /// are sealed under.
    ///
    /// Injected rather than derived, and `None` until it is. Key
    /// material never lives in the space directory, so an open cannot
    /// find it there — and nothing may invent one, because a name tag is
    /// only an index key for as long as every write in the space
    /// computes the same one. An entity operation that needs a name
    /// while this is `None` refuses rather than guessing.
    entity_keys: Option<Arc<dyn EntityKeys + Send + Sync>>,

    /// The space-key half of the key tree: what mints a space's key when
    /// the space comes into being and destroys it first on a purge.
    ///
    /// Injected rather than derived, and `None` until it is — in which
    /// case [`MetadataDb::space_keys`] answers
    /// [`RefuseSpaceKeys`], so **no space is provisioned and no write
    /// lands**. That is the fail-closed state a store with no key
    /// material is in, stated as a refusal at the moment a space would
    /// be created rather than as a surprise at the first entity write.
    space_keys: Option<Arc<dyn SpaceKeys + Send + Sync>>,

    /// The retrieval aids that belong to this store, in their own file
    /// ([`crate::aids`]).
    ///
    /// `None` is a COLD CACHE, not a missing dependency: an aid read finds
    /// nothing, an aid write is dropped, and every answer is unchanged
    /// because no answer depends on an aid existing (§4a). Attached by
    /// whoever opened the store, because the cache is a sibling file and the
    /// opener is the one that knows the directory.
    aids: Option<Arc<crate::AidsCache>>,
    /// This space's LLM response cache (§2's `llm_cache.redb`), beside the
    /// store like `aids`. `None` is a cold cache: every lookup misses and the
    /// model is asked again.
    llm_cache: Option<crate::llm_cache::SharedLlmCache>,
    /// The namespace's `ns.meta`, for a space store: where the schema a
    /// replayed row interns lives. `None` for a store that holds every table.
    namespace_meta: Option<Arc<MetadataDb>>,
    /// RAM state derived from this store and living exactly as long as it —
    /// a space's resident vector pools. Set by the layer that knows the type;
    /// dropped when the store closes, so closing a space frees what it held.
    resident: std::sync::OnceLock<Arc<dyn std::any::Any + Send + Sync>>,
}

/// The key source a store with no keystore attached uses: every mint is
/// refused, so no space exists to write into.
static REFUSE_SPACE_KEYS: RefuseSpaceKeys = RefuseSpaceKeys;

/// Prints shape only — a key source has no `Debug`, and one that did
/// would put key material in any log line that formats the handle.
impl std::fmt::Debug for MetadataDb {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetadataDb")
            .field("path", &self.path)
            .field("schema_version", &self.schema_version)
            .field("entity_keys", &self.entity_keys.is_some())
            .field("space_keys", &self.space_keys.is_some())
            .field("aids", &self.aids.is_some())
            .finish()
    }
}

/// Errors returned by [`MetadataDb::open`].
///
/// After open, read/write transaction errors propagate as their native
/// [`redb::TransactionError`] — wrapping every transaction begin in a
/// custom enum would force a useless `?` indirection at every call
/// site.
#[derive(thiserror::Error, Debug)]
pub enum MetadataDbError {
    #[error("redb database error: {0}")]
    Database(#[from] redb::DatabaseError),

    #[error("redb transaction error: {0}")]
    Transaction(#[from] redb::TransactionError),

    #[error("schema: {0}")]
    Schema(#[from] SchemaError),

    /// System-schema seed failed at `MetadataDb::open`.
    #[error("system schema seed: {0}")]
    SystemSchemaSeed(#[from] SystemSchemaError),

    /// A space could not be given its ordinal, so its directory is unknown.
    #[error("space ordinal: {0}")]
    SpaceOrdinal(#[from] crate::tables::space::SpaceOrdinalError),

    /// The space is Offloaded: its rows lie in `archive/`, and it opens only
    /// once restored. Opening it in place would create an empty store and
    /// serve a space as if it held nothing.
    #[error("space is offloaded; its rows are archived at {0}")]
    Offloaded(std::path::PathBuf),

    /// Moving a space's row store into or out of `archive/` failed.
    #[error("archive move: {0}")]
    Archive(std::io::Error),
}

impl MetadataDb {
    /// Open or create the metadata file at `path`.
    ///
    /// On a fresh file, writes the current schema version. On an
    /// existing file, verifies the schema version is compatible (≤
    /// [`crate::storage_version::CURRENT_SCHEMA_VERSION`]) and reads it back.
    /// Refuses to open files written by a newer binary.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, MetadataDbError> {
        Self::open_inner(path.as_ref(), None)
    }

    /// Open or create a store at one level of the space layout (§2): the shard
    /// store, a namespace's `ns.meta`, or one space's `rows.redb`. Only that
    /// level's tables exist in it, so a caller that reaches the wrong store
    /// gets `TableDoesNotExist` rather than an empty answer.
    ///
    /// # Errors
    /// As [`Self::open`].
    pub fn open_at(
        path: impl AsRef<Path>,
        level: crate::tables::StoreLevel,
    ) -> Result<Self, MetadataDbError> {
        Self::open_inner(path.as_ref(), Some(level))
    }

    fn open_inner(
        path: &Path,
        level: Option<crate::tables::StoreLevel>,
    ) -> Result<Self, MetadataDbError> {
        use crate::tables::StoreLevel;
        let path = path.to_path_buf();
        // Opened through the builder so the page cache is the size this
        // process decided on rather than redb's machine-blind 1 GiB default.
        // Every shard opens one of these, so the default is not a gibibyte of
        // cache intent but a gibibyte per shard, and nothing would evict until
        // the kernel did.
        // A space's or namespace's store shares the shard's budget with the
        // other stores the shard keeps open; the shard store has it whole.
        let cache_bytes = if matches!(level, Some(StoreLevel::Namespace | StoreLevel::Space)) {
            crate::page_cache::store_bytes()
        } else {
            crate::page_cache::metadata_bytes()
        };
        let db = Database::builder()
            .set_cache_size(cache_bytes)
            .create(&path)?;
        let schema_version = crate::storage_version::open_or_init_schema_at(&db, level)?;

        // Seed the durable point so a reopen never reports below one a
        // previous run already reported: that point authorizes retiring WAL
        // segments. Only the shard store records checkpoints; replay reads its
        // durable point from there and nowhere else.
        let durable_lsn = if matches!(level, Some(StoreLevel::Namespace | StoreLevel::Space)) {
            0
        } else {
            let rtxn = db.begin_read()?;
            let t = rtxn
                .open_table(CHECKPOINTS_TABLE)
                .map_err(|e| MetadataDbError::Schema(SchemaError::from(e)))?;
            max_durable_lsn(&t).map_err(|e| MetadataDbError::Schema(SchemaError::Storage(e)))?
        };

        // Single parse-validate-apply over the embedded
        // `system_schema/schema.brain` source. Idempotent — re-opens
        // are no-ops because `schema_active("brain")` returns `Some(1)`
        // on a previously-seeded DB.
        // A space store holds rows, not schema: the schema it is read against
        // lives in its namespace's `ns.meta`.
        crate::system_schema::seed_system_schema_at(&db, level)?;

        Ok(Self {
            db,
            schema_version,
            path,
            durable_lsn: AtomicU64::new(durable_lsn),
            pending_checkpoints: Mutex::new(HashMap::new()),
            entity_keys: None,
            space_keys: None,
            aids: None,
            llm_cache: None,
            namespace_meta: None,
            resident: std::sync::OnceLock::new(),
        })
    }

    /// Attach the retrieval-aid cache that sits beside this store.
    ///
    /// Opened by the caller, not here: a store's path is this type's business
    /// but a sibling file's lifetime is the opener's, and `MetadataDb::open`
    /// is called on throwaway paths all over the test suite where creating a
    /// second file would be a surprise.
    #[must_use]
    pub fn with_aids(mut self, aids: Arc<crate::AidsCache>) -> Self {
        self.aids = Some(aids);
        self
    }

    /// The raw database, for this crate's own readers.
    pub(crate) fn db_ref(&self) -> &Database {
        &self.db
    }

    /// The namespace's `ns.meta` a space store reads its schema from, if this
    /// is a space store.
    #[must_use]
    pub fn namespace_meta(&self) -> Option<Arc<MetadataDb>> {
        self.namespace_meta.clone()
    }

    /// Attach the namespace's `ns.meta` to a space store, so namespace-level
    /// state a replayed row writes — an interned predicate or relation type —
    /// lands where the schema lives.
    pub fn set_namespace_meta(&mut self, meta: Arc<MetadataDb>) {
        self.namespace_meta = Some(meta);
    }

    /// Run `f` against the transaction schema writes belong in: its own
    /// committed transaction on the namespace's `ns.meta` for a space store,
    /// or `wtxn` itself for a store that holds every table.
    ///
    /// # Errors
    /// `f`'s error, or a redb failure opening or committing `ns.meta`'s
    /// transaction, rendered.
    pub fn in_schema_txn<R, E: std::fmt::Display>(
        &self,
        wtxn: &WriteTransaction,
        f: impl FnOnce(&WriteTransaction) -> Result<R, E>,
    ) -> Result<R, String> {
        let Some(meta) = self.namespace_meta.as_ref() else {
            return f(wtxn).map_err(|e| e.to_string());
        };
        let schema = meta
            .write_txn()
            .map_err(|e| format!("ns.meta write_txn: {e}"))?;
        let out = f(&schema).map_err(|e| e.to_string())?;
        schema
            .commit()
            .map_err(|e| format!("ns.meta commit: {e}"))?;
        Ok(out)
    }

    /// Attach the retrieval-aid cache in place.
    pub fn set_aids(&mut self, aids: Arc<crate::AidsCache>) {
        self.aids = Some(aids);
    }

    /// This store's resident RAM state of type `T`, made by `init` on first
    /// use. `None` when the slot already holds a different type.
    pub fn resident<T: std::any::Any + Send + Sync>(
        &self,
        init: impl FnOnce() -> T,
    ) -> Option<Arc<T>> {
        let slot = self
            .resident
            .get_or_init(|| Arc::new(init()) as Arc<dyn std::any::Any + Send + Sync>);
        Arc::clone(slot).downcast::<T>().ok()
    }

    /// This store's resident RAM state, if it was ever made.
    #[must_use]
    pub fn resident_if_made<T: std::any::Any + Send + Sync>(&self) -> Option<Arc<T>> {
        Arc::clone(self.resident.get()?).downcast::<T>().ok()
    }

    /// Attach this space's LLM response cache in place.
    pub fn set_llm_cache(&mut self, cache: crate::llm_cache::SharedLlmCache) {
        self.llm_cache = Some(cache);
    }

    /// This space's LLM response cache, or `None` for a cold one.
    #[must_use]
    pub fn llm_cache(&self) -> Option<&crate::llm_cache::SharedLlmCache> {
        self.llm_cache.as_ref()
    }

    /// This store's retrieval aids, or `None` for a cold cache.
    ///
    /// Every caller treats `None` as "no aid for this row", which is the same
    /// answer an evicted entry gives. Nothing refuses on a missing aid cache:
    /// §4a's aids are never authoritative, so a store without one answers
    /// every read, slightly worse ordered.
    #[must_use]
    pub fn aids(&self) -> Option<&crate::AidsCache> {
        self.aids.as_deref()
    }

    /// Attach the entity graph's key source. Called once, by whoever
    /// activated the space and therefore holds its keys.
    #[must_use]
    pub fn with_entity_keys(mut self, keys: Arc<dyn EntityKeys + Send + Sync>) -> Self {
        self.entity_keys = Some(keys);
        self
    }

    /// Attach the entity graph's key source in place.
    pub fn set_entity_keys(&mut self, keys: Arc<dyn EntityKeys + Send + Sync>) {
        self.entity_keys = Some(keys);
    }

    /// The entity graph's key source.
    ///
    /// # Errors
    /// [`MentionKeyError::NoSpaceKey`] when no key source has been
    /// attached: without one no tag is computable and no mention is
    /// readable, which is the same state a purged space is in.
    pub fn entity_keys(&self) -> Result<&(dyn EntityKeys + Send + Sync), EntityOpError> {
        self.entity_keys
            .as_deref()
            .ok_or(EntityOpError::Key(MentionKeyError::NoSpaceKey))
    }

    /// The keys this store's sealed payloads open under, or `None` when no
    /// key source has been attached.
    ///
    /// Every per-memory payload class is sealed, so `None` means this store
    /// writes none and reads none — which is the state to be in rather than
    /// one to discover later. A payload refuses under `None` exactly as it
    /// refuses under a destroyed key, which is the coarseness **I5** asks
    /// for, so handing this straight to a payload reader is not a fail-open:
    /// it moves the refusal from the table open to the payload.
    #[must_use]
    pub fn subject_keys(&self) -> Option<&dyn crate::SubjectDataKeys> {
        self.entity_keys
            .as_deref()
            .map(|k| k as &dyn crate::SubjectDataKeys)
    }

    /// Attach the key source space provisioning mints from. Called once,
    /// by whoever holds the keystore — the same keystore the entity
    /// graph's key source reads, so a space's key and its subjects' keys
    /// are one tree.
    #[must_use]
    pub fn with_space_keys(mut self, keys: Arc<dyn SpaceKeys + Send + Sync>) -> Self {
        self.space_keys = Some(keys);
        self
    }

    /// Attach the space-key source in place.
    pub fn set_space_keys(&mut self, keys: Arc<dyn SpaceKeys + Send + Sync>) {
        self.space_keys = Some(keys);
    }

    /// The key source space provisioning mints from.
    ///
    /// Infallible on purpose: with nothing attached this is
    /// [`RefuseSpaceKeys`], whose every mint refuses. A store with no
    /// key material therefore provisions no space and admits no write,
    /// which is the state to be in rather than one to discover later.
    #[must_use]
    pub fn space_keys(&self) -> &(dyn SpaceKeys + Send + Sync) {
        self.space_keys
            .as_deref()
            .unwrap_or(&REFUSE_SPACE_KEYS as &(dyn SpaceKeys + Send + Sync))
    }

    /// The ordinal `space_id` holds in `namespace_id`, assigning one on first
    /// sight. Called on a namespace's `ns.meta`.
    ///
    /// # Errors
    /// See [`crate::tables::space::space_ordinal_assign`].
    pub fn space_ordinal_assign(
        &self,
        namespace_id: u32,
        space_id: [u8; 16],
    ) -> Result<u16, crate::tables::space::SpaceOrdinalError> {
        crate::tables::space::space_ordinal_assign(&self.db, namespace_id, space_id)
    }

    /// Every `(space_id, ordinal)` assigned in `namespace_id`. Called on a
    /// namespace's `ns.meta`.
    ///
    /// # Errors
    /// See [`crate::tables::space::space_ordinals`].
    pub fn space_ordinals(
        &self,
        namespace_id: u32,
    ) -> Result<Vec<([u8; 16], u16)>, crate::tables::space::SpaceOrdinalError> {
        crate::tables::space::space_ordinals(&self.db, namespace_id)
    }

    /// Begin a read transaction. `&self` — many can coexist (redb
    /// uses MVCC). Reads never block writes; writes never block reads.
    pub fn read_txn(&self) -> Result<ReadTransaction, TransactionError> {
        self.db.begin_read()
    }

    /// Begin a write transaction. Takes `&self` so a shared
    /// `Arc<MetadataDb>` can drive both readers and the writer task
    /// without a wrapping mutex serialising readers against readers.
    ///
    /// redb itself enforces single-writer-per-database at the file
    /// level. Brain layers the single-writer-per-shard discipline on
    /// top: every shard owns one writer task, so the borrow checker's
    /// `&mut self` belt-and-suspenders constraint stops earning its
    /// keep once `MetadataDb` is reached through `Arc<...>`. Callers
    /// outside the writer task must not invoke this.
    pub fn write_txn(&self) -> Result<crate::schema::source::StoreWriteTxn, TransactionError> {
        Ok(crate::schema::source::StoreWriteTxn::new(
            self.db.begin_write()?,
            self.namespace_meta.clone(),
        ))
    }

    /// The schema version this file was opened at. Cached; reading
    /// is O(1).
    #[must_use]
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// The path the DB was opened from. Useful for diagnostics
    /// (e.g. `tracing::error!(path = %db.path().display(), ...)`).
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Escape hatch for operations the wrapper doesn't surface
    /// (e.g. backup, compact, internal statistics).
    ///
    /// **Do not** use this to call `begin_write` — that would
    /// circumvent the single-writer-per-shard discipline encoded in
    /// [`write_txn`]'s `&mut self` signature. The borrow checker
    /// can't seal this hatch perfectly; the discipline is on the
    /// caller from here.
    #[doc(hidden)]
    #[must_use]
    pub fn db(&self) -> &Database {
        &self.db
    }
}

#[cfg(all(test, not(miri)))]
mod tests {

    /// A store at one level that holds another level's table is refused on
    /// open: a write transaction creates any table it opens, so a write sent
    /// to the wrong store leaves exactly that behind.
    #[test]
    fn a_space_store_holding_a_namespace_table_is_refused() {
        use crate::tables::StoreLevel;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rows.redb");
        drop(MetadataDb::open_at(&path, StoreLevel::Space).expect("fresh space store"));
        {
            let db = redb::Database::create(&path).unwrap();
            let wtxn = db.begin_write().unwrap();
            wtxn.open_table(crate::tables::space::SPACES_TABLE)
                .unwrap()
                .insert(
                    crate::tables::space::space_key(1, [1; 16]),
                    crate::tables::space::SpaceMetadata::new(1, String::new(), None),
                )
                .unwrap();
            wtxn.commit().unwrap();
        }
        match MetadataDb::open_at(&path, StoreLevel::Space) {
            Err(MetadataDbError::Schema(SchemaError::ForeignTable { table, .. })) => {
                assert_eq!(table, "spaces");
            }
            other => panic!("expected ForeignTable, got {:?}", other.map(|_| ())),
        }
        assert!(
            MetadataDb::open_at(dir.path().join("ns.meta"), StoreLevel::Namespace).is_ok(),
            "a namespace store with its own tables opens"
        );
    }
    use super::*;
    use crate::storage_version::{CURRENT_SCHEMA_VERSION, SCHEMA_META_TABLE, SCHEMA_VERSION_KEY};
    use crate::tables::entity_type::{EntityTypeDefinition, ENTITY_TYPES_TABLE};
    use crate::tables::scope::DeclScope;
    use brain_core::EntityType;
    use redb::ReadableTable;

    fn db_path(dir: &tempfile::TempDir) -> PathBuf {
        dir.path().join("metadata.redb")
    }

    #[test]
    fn open_fresh_creates_schema_v1() {
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);
        let db = MetadataDb::open(&path).unwrap();
        assert_eq!(db.schema_version(), CURRENT_SCHEMA_VERSION);
        assert_eq!(db.path(), path.as_path());
    }

    #[test]
    fn open_existing_reads_schema() {
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);
        {
            let _db = MetadataDb::open(&path).unwrap();
        }
        // Reopen: same file, same schema version, no error.
        let db = MetadataDb::open(&path).unwrap();
        assert_eq!(db.schema_version(), CURRENT_SCHEMA_VERSION);
    }

    #[test]
    fn open_too_new_schema_refuses() {
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);

        // Pre-seed a redb file with a schema version newer than this
        // binary supports.
        {
            let raw = Database::create(&path).unwrap();
            let wtxn = raw.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(SCHEMA_META_TABLE).unwrap();
                t.insert(SCHEMA_VERSION_KEY, &(CURRENT_SCHEMA_VERSION + 99))
                    .unwrap();
            }
            wtxn.commit().unwrap();
        }

        let err = MetadataDb::open(&path).expect_err("should refuse newer schema");
        match err {
            MetadataDbError::Schema(SchemaError::SchemaVersionTooNew { found, supported }) => {
                assert_eq!(found, CURRENT_SCHEMA_VERSION + 99);
                assert_eq!(supported, CURRENT_SCHEMA_VERSION);
            }
            other => panic!("expected SchemaVersionTooNew, got {other:?}"),
        }
    }

    // -----------------------------------------------------------------
    // Person bootstrap.
    // -----------------------------------------------------------------

    /// The system schema seeds the six built-in entity types in
    /// declaration order: Person, Organization, Project, Event,
    /// Place, Concept. Person is id 1 because `EntityType::PERSON_ID` pins it.
    const SEEDED_ENTITY_TYPES: &[(u32, &str)] = &[
        (1, "Person"),
        (2, "Organization"),
        (3, "Project"),
        (4, "Event"),
        (5, "Place"),
        (6, "Concept"),
    ];

    #[test]
    fn builtin_entity_types_seeded_on_fresh_open() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir)).unwrap();

        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
        let mut got: Vec<(u32, String)> = t
            .iter()
            .unwrap()
            .map(|e| {
                let (k, v) = e.unwrap();
                (k.value(), v.value().name)
            })
            .collect();
        got.sort_by_key(|(id, _)| *id);
        let expected: Vec<(u32, String)> = SEEDED_ENTITY_TYPES
            .iter()
            .map(|(id, n)| (*id, (*n).to_string()))
            .collect();
        assert_eq!(got, expected, "fresh open seeds the built-in noun set");
        assert_eq!(EntityType::PERSON_ID.raw(), 1);
        assert_eq!(EntityType::PERSON_NAME, "Person");
    }

    #[test]
    fn builtin_entity_types_seed_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);

        drop(MetadataDb::open(&path).unwrap());
        let db = MetadataDb::open(&path).unwrap();
        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
        let rows: usize = t.iter().unwrap().count();
        assert_eq!(
            rows,
            SEEDED_ENTITY_TYPES.len(),
            "re-open must not duplicate the built-in entity-type seeds",
        );
    }

    #[test]
    fn system_schema_seed_skipped_when_brain_namespace_active() {
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);

        // First open seeds the system schema → schema_active("brain") = Some(1).
        drop(MetadataDb::open(&path).unwrap());

        // Inject a fresh user-namespace entity type with id=42 between
        // opens. The injected name doesn't collide with any built-in,
        // so a hypothetical re-seed would surface as either a
        // duplicate-name error or an extra Person row at the next id.
        // Because schema_active("brain") is already set, the next open
        // must NOT re-run the system schema seed.
        {
            let db = redb::Database::create(&path).unwrap();
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
                let row = EntityTypeDefinition::new(
                    brain_core::EntityTypeId(42),
                    brain_core::NamespaceId::SYSTEM.raw(),
                    "UserCustomNoun".into(),
                    Vec::new(),
                    1_700_000_000_000_000_000,
                );
                t.insert(&42u32, &row).unwrap();
            }
            wtxn.commit().unwrap();
        }

        // Re-open: seed must be a no-op. The seed gates on
        // `schema_active("brain")`, not on table emptiness.
        let db = MetadataDb::open(&path).unwrap();
        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
        let mut rows: Vec<u32> = t.iter().unwrap().map(|e| e.unwrap().0.value()).collect();
        rows.sort_unstable();
        // The six built-in nouns (ids 1..=6) from the first seed plus
        // the injected user row at id 42. No re-registration.
        assert_eq!(
            rows,
            vec![1, 2, 3, 4, 5, 6, 42],
            "second open must not re-seed",
        );
    }

    // -----------------------------------------------------------------
    // Built-in relation type seeding.
    // -----------------------------------------------------------------

    #[test]
    fn builtin_relation_types_seeded_on_fresh_open() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir)).unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = crate::relation::types::relation_type_lookup_by_qname(
            &rtxn,
            DeclScope::base("brain"),
            "related_to",
        )
        .unwrap()
        .expect("brain:related_to seeded");
        assert_eq!(got.canonical(), "brain:related_to");
        assert_eq!(got.cardinality, brain_core::Cardinality::ManyToMany);
        assert!(got.is_symmetric);
        assert!(got.from_type.is_none());
        assert!(got.to_type.is_none());
    }

    #[test]
    fn builtin_relation_types_seed_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);
        drop(MetadataDb::open(&path).unwrap());
        let db = MetadataDb::open(&path).unwrap();

        let rtxn = db.read_txn().unwrap();
        let all = crate::relation::types::relation_type_list(&rtxn, Some("brain")).unwrap();
        // The system schema seeds 4 brain relation types
        // (`related_to`, `reports_to`, `co_authored`, `family_of`).
        // Idempotent on reopen — count stays at 4, not 8.
        assert_eq!(all.len(), 4, "re-open must not duplicate built-in seeds");
    }
}
