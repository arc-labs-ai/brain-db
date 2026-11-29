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
use std::sync::Mutex;

use brain_core::NamespaceId;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::ShardPaths;

const CATALOG_VERSION: u32 = 1;

/// Serialises every read-modify-write of one catalog file.
///
/// Allocating a uuid is load+append+rename, and two threads resolving the same
/// unknown namespace concurrently would otherwise allocate two uuids and leave
/// one of them addressing a directory nothing will ever read again.
static CATALOG_LOCK: Mutex<()> = Mutex::new(());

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
struct NamespaceCatalogFile {
    version: u32,
    namespaces: Vec<NamespaceCatalogEntry>,
}

#[derive(Debug, thiserror::Error)]
pub enum NamespaceCatalogError {
    #[error("catalog I/O: {0}")]
    Io(#[from] io::Error),
    #[error("catalog JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported catalog version {0}")]
    Version(u32),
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
    let bytes = fs::read(ShardPaths::at(shard_root).namespace_catalog())?;
    let file: NamespaceCatalogFile = serde_json::from_slice(&bytes)?;
    if file.version != CATALOG_VERSION {
        return Err(NamespaceCatalogError::Version(file.version));
    }
    Ok(file.namespaces)
}

/// Replace the catalog with a durable, same-directory atomic rename.
pub fn write_catalog(
    shard_root: &Path,
    entries: &[NamespaceCatalogEntry],
) -> Result<(), NamespaceCatalogError> {
    let _guard = CATALOG_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    write_catalog_locked(shard_root, entries)
}

/// The namespace address `id` holds on this shard, allocating one when the
/// catalog has never named this namespace.
///
/// Allocation is the first directory a namespace gets, never a second: an id
/// already in the catalog keeps its address forever, and the whole
/// load-allocate-write runs under one lock so two callers resolving the same
/// unknown id agree.
///
/// # Errors
/// Any failure reading or writing the catalog. A namespace whose address
/// cannot be read has no directory, and this refuses rather than guessing one.
pub fn resolve_or_allocate(
    shard_root: &Path,
    id: NamespaceId,
) -> Result<NamespaceUuid, NamespaceCatalogError> {
    let _guard = CATALOG_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut entries = load_for_update(shard_root)?;
    if let Some(found) = entries.iter().find(|entry| entry.id == id.raw()) {
        return Ok(found.uuid);
    }
    let uuid = NamespaceUuid::allocate();
    entries.push(NamespaceCatalogEntry {
        id: id.raw(),
        name: String::new(),
        uuid,
    });
    entries.sort_by_key(|entry| entry.id);
    write_catalog_locked(shard_root, &entries)?;
    Ok(uuid)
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
pub fn reconcile_catalog(
    shard_root: &Path,
    registry: &[(u32, String)],
) -> Result<Vec<NamespaceCatalogEntry>, NamespaceCatalogError> {
    let _guard = CATALOG_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let existing = load_for_update(shard_root)?;
    let mut by_id: BTreeMap<u32, NamespaceCatalogEntry> = existing
        .into_iter()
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
    write_catalog_locked(shard_root, &reconciled)?;
    Ok(reconciled)
}

/// Read the catalog for a read-modify-write, refusing to start from nothing
/// when `ns/` already holds directories this file was the only record of.
///
/// An absent or unreadable catalog over an empty `ns/` is a first boot: there
/// is no address to lose, so it starts from nothing and writes one.
fn load_for_update(shard_root: &Path) -> Result<Vec<NamespaceCatalogEntry>, NamespaceCatalogError> {
    match load_catalog(shard_root) {
        Ok(entries) => Ok(entries),
        Err(_) => {
            refuse_rebuild_over_populated_ns(shard_root)?;
            Ok(Vec::new())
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

fn write_catalog_locked(
    shard_root: &Path,
    entries: &[NamespaceCatalogEntry],
) -> Result<(), NamespaceCatalogError> {
    let paths = ShardPaths::at(shard_root);
    let target = paths.namespace_catalog();
    let tmp = catalog_temp_path(&target);
    let bytes = serde_json::to_vec_pretty(&NamespaceCatalogFile {
        version: CATALOG_VERSION,
        namespaces: entries.to_vec(),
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
        let brain = NamespaceUuid::allocate();
        let acme = NamespaceUuid::allocate();
        write_catalog(
            dir.path(),
            &[entry(0, "brain", brain), entry(1, "acme", acme)],
        )
        .unwrap();

        assert_eq!(
            load_catalog(dir.path()).unwrap(),
            vec![entry(0, "brain", brain), entry(1, "acme", acme)]
        );
    }

    #[test]
    fn truncated_catalog_is_reported_as_unreadable() {
        let dir = tempfile::tempdir().unwrap();
        crate::ensure_dirs(dir.path()).unwrap();
        fs::write(
            ShardPaths::at(dir.path()).namespace_catalog(),
            b"{\"version\":1",
        )
        .unwrap();

        assert!(matches!(
            load_catalog(dir.path()),
            Err(NamespaceCatalogError::Json(_))
        ));
    }

    /// An address is allocated once. The second ask is the first answer, or a
    /// namespace that already holds rows would be handed a second, empty
    /// directory.
    #[test]
    fn an_address_is_allocated_once_and_never_reallocated() {
        let dir = tempfile::tempdir().unwrap();
        crate::ensure_dirs(dir.path()).unwrap();
        let first = resolve_or_allocate(dir.path(), NamespaceId::from(7)).unwrap();
        let again = resolve_or_allocate(dir.path(), NamespaceId::from(7)).unwrap();
        assert_eq!(first, again);
        assert_ne!(
            first,
            resolve_or_allocate(dir.path(), NamespaceId::from(8)).unwrap(),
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
        assert_ne!(
            resolve_or_allocate(&one, NamespaceId::from(1)).unwrap(),
            resolve_or_allocate(&two, NamespaceId::from(1)).unwrap(),
        );
    }

    /// A rename changes the label and nothing else: the address the directory
    /// is named by is the one the namespace already had.
    #[test]
    fn a_rename_keeps_the_address_and_changes_only_the_label() {
        let dir = tempfile::tempdir().unwrap();
        crate::ensure_dirs(dir.path()).unwrap();
        let before = reconcile_catalog(dir.path(), &[(1, "acme".to_owned())]).unwrap();
        let after = reconcile_catalog(dir.path(), &[(1, "acme-eu".to_owned())]).unwrap();

        assert_eq!(before[0].uuid, after[0].uuid, "the directory does not move");
        assert_eq!(after[0].name, "acme-eu");
        assert_eq!(load_catalog(dir.path()).unwrap(), after);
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
    /// starting from an empty catalog would allocate new ones and leave every
    /// existing directory unreachable. The refusal names the directory count,
    /// and nothing on disk is touched.
    #[test]
    fn an_absent_catalog_over_existing_directories_refuses_rather_than_orphaning_them() {
        let dir = tempfile::tempdir().unwrap();
        crate::ensure_dirs(dir.path()).unwrap();
        let uuid = resolve_or_allocate(dir.path(), NamespaceId::from(1)).unwrap();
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
        let entries = reconcile_catalog(dir.path(), &[(0, "brain".to_owned())]).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, "brain");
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
