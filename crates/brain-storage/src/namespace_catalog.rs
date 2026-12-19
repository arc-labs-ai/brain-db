//! The shard namespace catalog: which namespaces this shard holds, and the
//! deployment-unique name of each one's directory.
//!
//! A namespace's bytes live in ONE directory on the shard that owns it, and
//! that directory is named by the namespace's [`NamespaceUuid`]. The interned
//! [`NamespaceId`] cannot name it: every shard allocates ids from its own
//! registry starting at `1`, so the first tenant on one shard and the first on
//! another carry the same id.
//!
//! **This file is the authority for that mapping.** `metadata.redb` remains
//! the authority for which namespaces exist and what they are called; it holds
//! no storage uuid, so a catalog that is lost cannot be rebuilt from it and
//! every namespace directory on the shard is orphaned. Boot refuses rather
//! than rebuilding over a populated `ns/`, with
//! [`NamespaceCatalogError::WouldOrphan`].
//!
//! The name recorded beside each uuid is a label, refreshed from the registry
//! on every reconcile. It addresses nothing: a namespace that is renamed keeps
//! its directory, its keystore and its destruction-log chain.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use arc_swap::ArcSwap;

use brain_core::NamespaceId;
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use uuid::Uuid;

use crate::{NamespacePaths, ShardPaths};

/// Distinguishes the scratch files of two concurrent writers in one process.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A namespace's deployment-unique storage address: the name of its directory
/// on the shard that owns it, and the identity its key material is addressed
/// by.
///
/// Allocated once, when the namespace is first resolved to a path, and never
/// reallocated. Rendered as a lowercase hyphenated UUID, which is one path
/// component on every filesystem this engine runs on: no `.`, no `/`, no
/// uppercase a case-insensitive filesystem could fold, nothing outside ASCII a
/// normalising filesystem could respell.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct NamespaceUuid(Uuid);

impl NamespaceUuid {
    /// A fresh address for a namespace that has never had one.
    ///
    /// Time-ordered, so a directory listing sorts in the order namespaces
    /// arrived; unique across the deployment, so two shards' first tenants do
    /// not collide.
    #[must_use]
    pub fn allocate() -> Self {
        Self(Uuid::now_v7())
    }

    #[must_use]
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(Uuid::from_bytes(bytes))
    }

    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 16] {
        self.0.as_bytes()
    }

    /// Read a directory name back as the namespace address that wrote it.
    ///
    /// Admits only the exact spelling [`fmt::Display`] produces — 36
    /// characters, lowercase, hyphenated. A braced, URN or uppercase form
    /// names a directory this engine never created, so it is not a namespace
    /// directory and is refused rather than folded onto one.
    #[must_use]
    pub fn parse_dir_name(name: &str) -> Option<Self> {
        if name.len() != 36 {
            return None;
        }
        let parsed = Uuid::try_parse(name).ok()?;
        (parsed.hyphenated().to_string() == name).then_some(Self(parsed))
    }
}

impl fmt::Display for NamespaceUuid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0.hyphenated())
    }
}

/// One namespace's row: its interned id on this shard, the name the registry
/// currently gives it, and the address of its directory.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NamespaceCatalogEntry {
    pub id: u32,
    /// The registry's current name for this namespace. A label, refreshed on
    /// reconcile; nothing is addressed by it.
    pub name: String,
    /// The namespace's storage address. Allocated once and never changed, so a
    /// rename moves no bytes.
    pub uuid: NamespaceUuid,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct NamespaceCatalogFile {
    namespaces: Vec<CatalogObject<NamespaceCatalogEntry>>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(transparent)]
struct CatalogObject<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for CatalogObject<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor<T>(std::marker::PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for ObjectVisitor<T> {
            type Value = CatalogObject<T>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a namespace catalog object")
            }

            fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                T::deserialize(serde::de::value::MapAccessDeserializer::new(map)).map(CatalogObject)
            }
        }

        deserializer.deserialize_map(ObjectVisitor(std::marker::PhantomData))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum NamespaceCatalogError {
    #[error("catalog I/O: {0}")]
    Io(#[from] io::Error),
    #[error("catalog JSON at {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("invalid namespace catalog at {path}: namespace {id} has a nil address")]
    NilAddress { path: PathBuf, id: u32 },
    #[error("invalid namespace catalog at {path}: duplicate namespace id {id}")]
    DuplicateId { path: PathBuf, id: u32 },
    #[error("invalid namespace catalog at {path}: duplicate namespace address {uuid}")]
    DuplicateAddress { path: PathBuf, uuid: NamespaceUuid },
    #[error("namespace {0} has no catalog address")]
    UnknownNamespace(u32),
    /// The catalog is absent or unreadable and `ns/` already holds namespace
    /// directories. Those directories are addressed by uuids this file was the
    /// only record of, so rebuilding it would allocate fresh addresses and
    /// leave every one of them unreachable — rows, lexical indexes and key
    /// material alike. Refused instead, with the directories left intact.
    #[error(
        "the namespace catalog at {catalog} is unusable and {ns_root} already holds {existing} \
         namespace directories; their addresses were recorded here and nowhere else, so \
         rebuilding would orphan them"
    )]
    WouldOrphan {
        catalog: PathBuf,
        ns_root: PathBuf,
        existing: usize,
    },
}

/// Load the catalog. `NotFound` is preserved so boot can tell an absent
/// catalog from an unreadable one.
pub fn load_catalog(
    shard_root: &Path,
) -> Result<Vec<NamespaceCatalogEntry>, NamespaceCatalogError> {
    let path = ShardPaths::at(shard_root).namespace_catalog();
    let bytes = fs::read(&path)?;
    let CatalogObject(file): CatalogObject<NamespaceCatalogFile> =
        serde_json::from_slice(&bytes).map_err(|source| NamespaceCatalogError::Json {
            path: path.clone(),
            source,
        })?;
    let mut ids = BTreeSet::new();
    let mut addresses = BTreeSet::new();
    let mut entries = Vec::with_capacity(file.namespaces.len());
    for CatalogObject(entry) in file.namespaces {
        let NamespaceCatalogEntry { id, uuid, .. } = entry;
        if uuid.0.is_nil() {
            return Err(NamespaceCatalogError::NilAddress { path, id });
        }
        if !ids.insert(id) {
            return Err(NamespaceCatalogError::DuplicateId { path, id });
        }
        if !addresses.insert(uuid) {
            return Err(NamespaceCatalogError::DuplicateAddress { path, uuid });
        }
        entries.push(entry);
    }
    Ok(entries)
}

/// A shard's namespace addresses. Readers see a complete durable snapshot.
pub struct NamespaceCatalog {
    shard_root: PathBuf,
    entries: ArcSwap<BTreeMap<NamespaceId, NamespaceCatalogEntry>>,
    write: Mutex<()>,
}

impl fmt::Debug for NamespaceCatalog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NamespaceCatalog")
            .field("shard_root", &self.shard_root)
            .finish_non_exhaustive()
    }
}

impl NamespaceCatalog {
    /// Reconcile the catalog before serving requests for this shard.
    pub fn reconcile(
        shard_root: &Path,
        registry: &[(u32, String)],
    ) -> Result<Arc<Self>, NamespaceCatalogError> {
        let entries = reconcile_catalog(shard_root, registry)?
            .into_iter()
            .map(|entry| (NamespaceId::from(entry.id), entry))
            .collect();
        Ok(Arc::new(Self {
            shard_root: shard_root.to_path_buf(),
            entries: ArcSwap::from_pointee(entries),
            write: Mutex::new(()),
        }))
    }

    #[must_use]
    pub fn shard_root(&self) -> &Path {
        &self.shard_root
    }

    #[must_use]
    pub fn snapshot(&self) -> Arc<BTreeMap<NamespaceId, NamespaceCatalogEntry>> {
        self.entries.load_full()
    }

    /// Return a published address without allocating or reading the catalog file.
    #[must_use]
    pub fn lookup(&self, id: NamespaceId) -> Option<NamespacePaths> {
        self.entries
            .load()
            .get(&id)
            .map(|entry| NamespacePaths::at(&self.shard_root, entry.uuid))
    }

    /// Return an existing address or durably allocate one.
    pub fn resolve(&self, id: NamespaceId) -> Result<NamespacePaths, NamespaceCatalogError> {
        if let Some(paths) = self.lookup(id) {
            return Ok(paths);
        }
        self.update(id, None)
    }

    /// Record the registry's name and return the namespace's durable address.
    pub fn admit(
        &self,
        id: NamespaceId,
        name: &str,
    ) -> Result<NamespacePaths, NamespaceCatalogError> {
        self.update(id, Some(name))
    }

    fn update(
        &self,
        id: NamespaceId,
        name: Option<&str>,
    ) -> Result<NamespacePaths, NamespaceCatalogError> {
        let _guard = self
            .write
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let current = self.entries.load_full();
        if let Some(entry) = current.get(&id) {
            if name.is_none_or(|name| name == entry.name.as_str()) {
                return Ok(NamespacePaths::at(&self.shard_root, entry.uuid));
            }
        }

        let mut next = (*current).clone();
        let entry = next.entry(id).or_insert_with(|| NamespaceCatalogEntry {
            id: id.raw(),
            name: String::new(),
            uuid: NamespaceUuid::allocate(),
        });
        if let Some(name) = name {
            entry.name = name.to_owned();
        }
        let uuid = entry.uuid;
        let rows: Vec<_> = next.values().cloned().collect();
        write_catalog(&self.shard_root, &rows)?;
        self.entries.store(Arc::new(next));
        Ok(NamespacePaths::at(&self.shard_root, uuid))
    }
}

/// Bring the catalog into step with the registry, keeping every address it
/// already recorded.
///
/// `registry` is `(id, name)` for every namespace the shard's metadata store
/// holds. An id the catalog already knows keeps its uuid and takes the
/// registry's current name — which is what makes a rename move nothing. An id
/// the catalog has never seen is allocated an address here. An id the registry
/// no longer holds keeps its row only while its directory is still on disk:
/// that row is the only record of which namespace those bytes belong to, and
/// dropping it would orphan them. A row naming no directory is dropped.
///
/// Returns the reconciled rows, in id order.
///
/// # Errors
/// [`NamespaceCatalogError::WouldOrphan`] when the catalog is unusable and
/// `ns/` is populated; otherwise the I/O and JSON failures of rewriting it.
fn reconcile_catalog(
    shard_root: &Path,
    registry: &[(u32, String)],
) -> Result<Vec<NamespaceCatalogEntry>, NamespaceCatalogError> {
    let existing = load_for_update(shard_root)?;
    let mut by_id: BTreeMap<u32, NamespaceCatalogEntry> = existing
        .iter()
        .cloned()
        .map(|entry| (entry.id, entry))
        .collect();
    for (id, name) in registry {
        by_id
            .entry(*id)
            .and_modify(|entry| entry.name.clone_from(name))
            .or_insert_with(|| NamespaceCatalogEntry {
                id: *id,
                name: name.clone(),
                uuid: NamespaceUuid::allocate(),
            });
    }
    let ns_root = ShardPaths::at(shard_root).ns_root();
    let registered: BTreeSet<u32> = registry.iter().map(|(id, _)| *id).collect();
    by_id.retain(|id, entry| {
        registered.contains(id) || ns_root.join(entry.uuid.to_string()).is_dir()
    });
    let reconciled: Vec<NamespaceCatalogEntry> = by_id.into_values().collect();
    if reconciled != existing || reconciled.is_empty() {
        write_catalog(shard_root, &reconciled)?;
    }
    Ok(reconciled)
}

/// Read the catalog for a read-modify-write, refusing to start from nothing
/// when `ns/` already holds directories this file was the only record of.
///
/// Only an absent catalog over an empty `ns/` permits initialization.
fn load_for_update(shard_root: &Path) -> Result<Vec<NamespaceCatalogEntry>, NamespaceCatalogError> {
    match load_catalog(shard_root) {
        Ok(entries) => Ok(entries),
        Err(error) => {
            refuse_rebuild_over_populated_ns(shard_root)?;
            match error {
                NamespaceCatalogError::Io(source) if source.kind() == io::ErrorKind::NotFound => {
                    Ok(Vec::new())
                }
                error => Err(error),
            }
        }
    }
}

/// Refuse to treat the catalog as empty while `ns/` holds namespace
/// directories.
///
/// A namespace directory is named by an address recorded only here. Starting
/// from an empty catalog would allocate fresh addresses, so every existing
/// directory — its rows, its lexical indexes and its key material — would stop
/// being reachable while still occupying the disk. Nothing in this module
/// deletes or renames such a directory; it refuses and leaves it for an
/// operator.
fn refuse_rebuild_over_populated_ns(shard_root: &Path) -> Result<(), NamespaceCatalogError> {
    let ns_root = ShardPaths::at(shard_root).ns_root();
    let Ok(entries) = fs::read_dir(&ns_root) else {
        return Ok(());
    };
    let existing = entries
        .flatten()
        .filter(|entry| {
            entry.file_type().is_ok_and(|kind| kind.is_dir())
                && entry
                    .file_name()
                    .to_str()
                    .is_some_and(|name| NamespaceUuid::parse_dir_name(name).is_some())
        })
        .count();
    if existing == 0 {
        return Ok(());
    }
    Err(NamespaceCatalogError::WouldOrphan {
        catalog: ShardPaths::at(shard_root).namespace_catalog(),
        ns_root,
        existing,
    })
}

/// Replace the catalog atomically. The caller must own writes to this shard.
fn write_catalog(
    shard_root: &Path,
    entries: &[NamespaceCatalogEntry],
) -> Result<(), NamespaceCatalogError> {
    let paths = ShardPaths::at(shard_root);
    let target = paths.namespace_catalog();
    let tmp = catalog_temp_path(&target);
    let bytes = serde_json::to_vec_pretty(&NamespaceCatalogFile {
        namespaces: entries.iter().cloned().map(CatalogObject).collect(),
    })
    .map_err(|source| NamespaceCatalogError::Json {
        path: target.clone(),
        source,
    })?;

    let result = (|| {
        let mut file = OpenOptions::new().create_new(true).write(true).open(&tmp)?;
        std::io::Write::write_all(&mut file, &bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, &target)?;
        sync_directory(shard_root)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result.map_err(NamespaceCatalogError::Io)
}

fn catalog_temp_path(target: &Path) -> PathBuf {
    target.with_file_name(format!(
        ".{}.{}.{}.tmp",
        target.file_name().unwrap().to_string_lossy(),
        std::process::id(),
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed),
    ))
}

fn sync_directory(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;

    fn entry(id: u32, name: &str, uuid: NamespaceUuid) -> NamespaceCatalogEntry {
        NamespaceCatalogEntry {
            id,
            name: name.to_owned(),
            uuid,
        }
    }

    #[test]
    fn atomic_catalog_round_trips_after_reopen() {
        let dir = tempfile::tempdir().unwrap();
        crate::ensure_dirs(dir.path()).unwrap();
        let acme = NamespaceUuid::allocate();
        let globex = NamespaceUuid::allocate();
        write_catalog(
            dir.path(),
            &[entry(1, "acme", acme), entry(2, "globex", globex)],
        )
        .unwrap();

        assert_eq!(
            load_catalog(dir.path()).unwrap(),
            vec![entry(1, "acme", acme), entry(2, "globex", globex)]
        );
    }

    #[test]
    fn truncated_catalog_is_reported_as_unreadable() {
        let dir = tempfile::tempdir().unwrap();
        crate::ensure_dirs(dir.path()).unwrap();
        let path = ShardPaths::at(dir.path()).namespace_catalog();
        let bytes = br#"{"namespaces":["#;
        fs::write(&path, bytes).unwrap();

        assert!(matches!(
            reconcile_catalog(dir.path(), &[]),
            Err(NamespaceCatalogError::Json { path: rejected, .. }) if rejected == path
        ));
        assert_eq!(fs::read(path).unwrap(), bytes);
    }

    /// An address is allocated once. The second ask is the first answer, or a
    /// namespace that already holds rows would be handed a second, empty
    /// directory.
    #[test]
    fn an_address_is_allocated_once_and_never_reallocated() {
        let dir = tempfile::tempdir().unwrap();
        crate::ensure_dirs(dir.path()).unwrap();
        let catalog = NamespaceCatalog::reconcile(dir.path(), &[]).unwrap();
        let first = catalog.resolve(NamespaceId::from(7)).unwrap().uuid();
        let again = catalog.resolve(NamespaceId::from(7)).unwrap().uuid();
        assert_eq!(first, again);
        assert_ne!(
            first,
            catalog.resolve(NamespaceId::from(8)).unwrap().uuid(),
            "two namespaces on one shard are two addresses",
        );
    }

    /// Two shards allocate independently, so the ids that collide across
    /// shards do not put two tenants in one address.
    #[test]
    fn two_shards_allocating_the_same_id_get_two_addresses() {
        let dir = tempfile::tempdir().unwrap();
        let one = dir.path().join("shard-a");
        let two = dir.path().join("shard-b");
        crate::ensure_dirs(&one).unwrap();
        crate::ensure_dirs(&two).unwrap();
        let first = NamespaceCatalog::reconcile(&one, &[]).unwrap();
        let second = NamespaceCatalog::reconcile(&two, &[]).unwrap();
        let id = NamespaceId::from(1);
        assert_ne!(
            first.resolve(id).unwrap().uuid(),
            second.resolve(id).unwrap().uuid(),
        );
    }

    #[test]
    fn a_hit_needs_neither_the_file_nor_the_write_lock() {
        let dir = tempfile::tempdir().unwrap();
        let catalog = NamespaceCatalog::reconcile(dir.path(), &[(7, "acme".into())]).unwrap();
        let id = NamespaceId::from(7);
        let expected = catalog.snapshot()[&id].uuid;
        fs::remove_file(ShardPaths::at(dir.path()).namespace_catalog()).unwrap();
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let reader = Arc::clone(&catalog);
            let guard = catalog.write.lock().unwrap();
            scope.spawn(move || send.send(reader.resolve(id).map(|paths| paths.uuid())));
            let result = receive.recv_timeout(std::time::Duration::from_secs(5));
            drop(guard);
            assert_eq!(
                result.expect("hit must not wait for the writer").unwrap(),
                expected
            );
        });
    }

    #[test]
    fn concurrent_misses_publish_one_address() {
        let dir = tempfile::tempdir().unwrap();
        let catalog = NamespaceCatalog::reconcile(dir.path(), &[]).unwrap();
        let start = std::sync::Barrier::new(8);
        let id = NamespaceId::from(7);
        let addresses = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        catalog.resolve(id).unwrap().uuid()
                    })
                })
                .collect();
            threads
                .into_iter()
                .map(|thread| thread.join().unwrap())
                .collect::<Vec<_>>()
        });
        let rows = load_catalog(dir.path()).unwrap();
        assert_eq!(rows.len(), 1);
        assert!(addresses.iter().all(|&uuid| uuid == rows[0].uuid));
    }

    #[test]
    fn a_failed_rename_does_not_publish_the_address() {
        let dir = tempfile::tempdir().unwrap();
        let catalog = NamespaceCatalog::reconcile(dir.path(), &[]).unwrap();
        let target = ShardPaths::at(dir.path()).namespace_catalog();
        fs::remove_file(&target).unwrap();
        fs::create_dir(&target).unwrap();
        let before = catalog.snapshot();
        assert!(catalog.resolve(NamespaceId::from(7)).is_err());
        assert!(Arc::ptr_eq(&before, &catalog.snapshot()));
    }

    #[test]
    fn a_shard_writer_does_not_block_another_shard() {
        let dir = tempfile::tempdir().unwrap();
        let one = dir.path().join("shard-a");
        let two = dir.path().join("shard-b");
        crate::ensure_dirs(&one).unwrap();
        crate::ensure_dirs(&two).unwrap();
        let first = NamespaceCatalog::reconcile(&one, &[]).unwrap();
        let second = NamespaceCatalog::reconcile(&two, &[]).unwrap();

        let (send, receive) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let guard = first.write.lock().unwrap();
            scope.spawn(move || send.send(second.resolve(NamespaceId::from(1))));
            let result = receive.recv_timeout(std::time::Duration::from_secs(5));
            drop(guard);
            result.expect("other shard must make progress").unwrap();
        });
    }

    /// A rename changes the label and nothing else: the address the directory
    /// is named by is the one the namespace already had.
    #[test]
    fn a_rename_keeps_the_address_and_changes_only_the_label() {
        let dir = tempfile::tempdir().unwrap();
        crate::ensure_dirs(dir.path()).unwrap();
        let catalog = NamespaceCatalog::reconcile(dir.path(), &[(1, "acme".into())]).unwrap();
        let id = NamespaceId::from(1);
        let before = catalog.resolve(id).unwrap();
        let after = catalog.admit(id, "acme-eu").unwrap();

        assert_eq!(before.uuid(), after.uuid(), "the directory does not move");
        assert_eq!(catalog.snapshot()[&id].name, "acme-eu");
        assert_eq!(
            load_catalog(dir.path()).unwrap(),
            vec![catalog.snapshot()[&id].clone()]
        );
    }

    /// A namespace the registry no longer lists keeps its row while its
    /// directory is on disk: this file is the only record of which namespace
    /// those bytes belong to, so dropping the row would orphan them.
    #[test]
    fn reconcile_keeps_a_row_whose_directory_is_still_on_disk() {
        let dir = tempfile::tempdir().unwrap();
        crate::ensure_dirs(dir.path()).unwrap();
        let first = reconcile_catalog(
            dir.path(),
            &[(1, "acme".to_owned()), (2, "globex".to_owned())],
        )
        .unwrap();
        let departed = first.iter().find(|entry| entry.id == 2).unwrap().uuid;
        fs::create_dir_all(
            ShardPaths::at(dir.path())
                .ns_root()
                .join(departed.to_string()),
        )
        .unwrap();

        let second = reconcile_catalog(dir.path(), &[(1, "acme".to_owned())]).unwrap();
        assert_eq!(second, first, "the departed namespace keeps its address");
    }

    /// A row naming no directory is the catalog's own invention and is
    /// dropped: nothing on disk depends on it, and the registry is the
    /// authority for which namespaces exist.
    #[test]
    fn reconcile_drops_a_row_that_names_no_directory() {
        let dir = tempfile::tempdir().unwrap();
        crate::ensure_dirs(dir.path()).unwrap();
        write_catalog(
            dir.path(),
            &[entry(999, "ghost", NamespaceUuid::allocate())],
        )
        .unwrap();

        let reconciled = reconcile_catalog(dir.path(), &[(1, "acme".to_owned())]).unwrap();
        assert_eq!(reconciled.len(), 1);
        assert_eq!(reconciled[0].name, "acme");
    }

    /// Losing the catalog over a populated `ns/` is a refusal, not a rebuild.
    ///
    /// Each of those directories is named by an address recorded only here, so
    /// an empty catalog would leave every
    /// existing directory unreachable. The refusal names the directory count,
    /// and nothing on disk is touched.
    #[test]
    fn an_absent_catalog_over_existing_directories_refuses_rather_than_orphaning_them() {
        let dir = tempfile::tempdir().unwrap();
        crate::ensure_dirs(dir.path()).unwrap();
        let catalog = NamespaceCatalog::reconcile(dir.path(), &[]).unwrap();
        let uuid = catalog.resolve(NamespaceId::from(1)).unwrap().uuid();
        drop(catalog);
        fs::create_dir_all(ShardPaths::at(dir.path()).ns_root().join(uuid.to_string())).unwrap();
        fs::remove_file(ShardPaths::at(dir.path()).namespace_catalog()).unwrap();

        let error = reconcile_catalog(dir.path(), &[(1, "acme".to_owned())])
            .expect_err("a lost catalog over a populated ns/ must not be rebuilt");
        assert!(matches!(
            error,
            NamespaceCatalogError::WouldOrphan { existing: 1, .. }
        ));
        assert!(
            ShardPaths::at(dir.path())
                .ns_root()
                .join(uuid.to_string())
                .is_dir(),
            "the refusal leaves the directory where it is",
        );
    }

    /// An empty `ns/` is a first boot, and a first boot writes the catalog.
    #[test]
    fn an_absent_catalog_over_an_empty_ns_is_a_first_boot() {
        let dir = tempfile::tempdir().unwrap();
        crate::ensure_dirs(dir.path()).unwrap();
        let entries = reconcile_catalog(dir.path(), &[(1, "acme".to_owned())]).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, "acme");
    }

    /// A shard with no provisioned namespace has an empty catalog: no entry is
    /// written for any namespace until one is provisioned.
    #[test]
    fn a_first_boot_with_no_namespace_writes_an_empty_catalog() {
        let dir = tempfile::tempdir().unwrap();
        crate::ensure_dirs(dir.path()).unwrap();
        assert!(reconcile_catalog(dir.path(), &[]).unwrap().is_empty());
        assert_eq!(load_catalog(dir.path()).unwrap(), Vec::new());
    }

    /// An address is one path component, in one spelling, both ways.
    #[test]
    fn an_address_round_trips_through_its_directory_name() {
        let uuid = NamespaceUuid::allocate();
        let rendered = uuid.to_string();
        assert_eq!(rendered.len(), 36);
        assert_eq!(NamespaceUuid::parse_dir_name(&rendered), Some(uuid));
        assert_eq!(Path::new(&rendered).components().count(), 1);
        for rejected in [
            "",
            ".",
            "..",
            "brain",
            &rendered.to_uppercase(),
            &format!("{{{rendered}}}"),
            &rendered.replace('-', ""),
        ] {
            assert_eq!(
                NamespaceUuid::parse_dir_name(rejected),
                None,
                "{rejected:?} is not a namespace directory",
            );
        }
    }
}
