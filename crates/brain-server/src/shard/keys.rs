//! Where a namespace store's key material comes from.
//!
//! ```text
//! KEK            the deployment's key-encryption key (`brain_crypto::kek_file`)
//!  ▼ wraps
//! SPACE KEY      one per (namespace, space), in this namespace's keystore
//!  │ derives                 ▼ wraps
//! NAME-TAG MAC             SUBJECT DK   one per subject, 256-bit stored random
//!                           ▼ wraps
//!                          ROW KEY      a shared row's key, wrapped per subject
//! ```
//!
//! `brain-server` is the only layer that holds the deployment key ring, the
//! destruction log's signing key and the write-once replica a destruction is
//! recorded in before it becomes an absence, so it is the only layer that can
//! answer the question a namespace store asks when it opens: *what are my
//! keys?* [`KeystoreKeySources`] is that answer, injected into
//! [`NamespaceStores`](brain_planner::executor::context::NamespaceStores) at
//! shard activation.
//!
//! ## A deployment with no key material refuses
//!
//! `[keystore] dir` unset is not a weaker mode. The entity graph is
//! unavailable, every space provisioning is refused, and [`open`] says so at
//! startup rather than leaving a caller to discover it as a missing-key error
//! on its first write. Nothing here invents a key, generates a keystore or
//! falls back to in-process material: a name tag is only an index key for as
//! long as every write in the space computes the same one, and a destruction
//! guarantee that cannot be honoured must not be offered.
//!
//! ## Custody files and destruction logs
//!
//! **A namespace's key material is addressed by its storage ADDRESS** — the
//! [`brain_storage::NamespaceUuid`] its directory is named by, which is unique
//! across the deployment and does not change when the tenant is renamed. The
//! interned [`brain_core::NamespaceId`] is not: every shard allocates ids from
//! its own registry starting at `1`, so the first tenant on one shard and the
//! first on another carry the same id, and this handle is shared by every
//! shard in the process.
//!
//! Each namespace's keystore files sit in `ns/<uuid>/keystore/`, inside
//! that namespace's own directory: a namespace is one self-contained
//! directory, and its rows and the keys those rows are sealed under are
//! reachable from one place.
//!
//! The destruction log stays OUTSIDE it, under `<replica_dir>/<uuid>/`. The
//! engine's only right on that log is append, and a record there cannot be
//! removed by the party it is a proof against, so it lives on storage the
//! engine cannot delete from — keyed by the same address, so a rename cannot
//! orphan it. (`replica_for` carries why the log is per keystore and not per
//! deployment.)
//!
//! - `spaces.keystore` — format-2 custody for exact space generations.
//! - `registry-spaces.keystore` — format-1 keys for the namespace registry.
//! - `entity.keystore` — the entity graph's key tree, under the reserved
//!   scope [`ENTITY_KEY_SCOPE`].
//!
//! [`brain_metadata::EntityKeys`] carries no space: `name_tag` takes a type
//! and a name, and `seal_mention` takes a subject and an opaque binding. One
//! `MetadataDb` holds every space in its namespace and exposes exactly one
//! key source, so the handle it is given can be bound to one keystore scope
//! and one only. This build binds it to the namespace rather than to an
//! arbitrary one of its spaces.
//!
//! **What that costs, said rather than hidden.** §9a's key tree puts the
//! name-tag MAC key under the *space* key, so that a space purge makes every
//! tag in that space incomputable and every mention in it unreadable at once.
//! Here the entity material sits one scope coarser, so a single space's purge
//! does not reach it — only a namespace-level destruction does, and §9a says
//! a namespace-level purge has no implementation. A second consequence: the
//! entity graph no longer depends on a space having a key at all, so an
//! entity write lands in a space whose key was never minted.
//!
//! The repair is one accessor in `brain-metadata`: `MetadataDb` exposing its
//! entity key source **per `RowScope`** rather than one for the store, with
//! `NameTagKey::name_tag` and `SubjectDataKeys::holds_subject` taking the
//! scope (`MentionAad` already carries it, but privately). The routing on this
//! side is already a map of per-`(namespace, space)` handles; it is one
//! signature away from being per space.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use brain_core::EntityTypeId;
use brain_crypto::{
    generate_data_key, FileReplica, GenerationKeystore, KeyRing, Keystore, KeystoreError, LogError,
    LogSigner, LogVerifier, ReplicaError, SealedSecret, WriteOnceReplica as _, SIGNING_SEED_LEN,
};
use brain_metadata::entity::keys::KeystoreEntityKeys;
use brain_metadata::registry::keys::{SpaceKeyError, SpaceKeys};
use brain_metadata::tables::entity_mention::{
    MentionKeyError, NameTag, NameTagKey, RowAad, SubjectDataKeys, SubjectId, SubjectKeyState,
    SUBJECT_DIGEST_LEN,
};
use brain_metadata::EntityKeys;
use brain_planner::executor::context::{NamespaceKeyError, NamespaceKeySources, NamespaceKeys};
use brain_storage::{NamespacePaths, NamespaceUuid};
use parking_lot::{Mutex, RwLock};
use zeroize::Zeroizing;

use crate::erasure_access::DestructionSigner;

/// The keystore scope the entity graph's key tree lives under, inside a
/// namespace's own keystore.
///
/// Deliberately not a 32-character hex string, which is how
/// [`brain_metadata::registry::keys::keystore_names`] renders a real space:
/// no space id can ever collide with it, so the entity tree and the space
/// keys cannot be confused for one another even though the key ids are
/// derived from the same two strings.
pub const ENTITY_KEY_SCOPE: &str = "entity-graph";

/// Replica subdirectory for exact-generation destruction records.
const SPACES_REPLICA_DIR: &str = "spaces";
/// Replica subdirectory for namespace registry space-key destruction records.
const REGISTRY_SPACES_REPLICA_DIR: &str = "registry-spaces";
/// Replica subdirectory for one namespace's entity-key destruction log.
const ENTITY_REPLICA_DIR: &str = "entity";

/// One of a namespace's three destruction-log replicas, named by its subdirectory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CustodyReplica {
    Spaces,
    RegistrySpaces,
    Entity,
}

impl CustodyReplica {
    /// All three destruction-log replicas in a namespace.
    pub const ALL: [Self; 3] = [Self::Spaces, Self::RegistrySpaces, Self::Entity];

    /// Returns the replica subdirectory name, also used on the wire.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Spaces => SPACES_REPLICA_DIR,
            Self::RegistrySpaces => REGISTRY_SPACES_REPLICA_DIR,
            Self::Entity => ENTITY_REPLICA_DIR,
        }
    }

    /// Parses a name returned by `as_str` and returns `None` for any other name.
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|replica| replica.as_str() == name)
    }

    /// Returns the path to the keystore whose destruction log this replica holds.
    pub fn keystore(self, namespace: &NamespacePaths) -> PathBuf {
        match self {
            Self::Spaces => namespace.spaces_keystore(),
            Self::RegistrySpaces => namespace.registry_spaces_keystore(),
            Self::Entity => namespace.entity_keystore(),
        }
    }
}

/// Replica subdirectory used only to prove the replica root is usable at
/// startup. Reserved, and no namespace can collide with it: a namespace's
/// replica directory is named by its storage address, which is 36 characters
/// of lowercase hexadecimal and hyphens and never begins with `.`.
const REPLICA_PROBE_DIR: &str = ".probe";

/// File holding the destruction log's signing seed, when the operator has
/// not supplied one. Named as `brain_crypto::KEK_FILE_NAME` is, and created
/// the same way: on a deployment's first boot, into the directory the keys it
/// signs for live in.
const SIGNING_SEED_FILE: &str = "destruction_log_seed";

/// Why a deployment's key material could not be opened.
///
/// Each variant is a distinct, branchable cause, because §13a asks for one:
/// "a fault that reports itself as a generic failure is a worse bug than the
/// fault, because it sends the reader looking in the wrong place."
#[derive(Debug, thiserror::Error)]
pub enum KeystoreSourceError {
    /// `[keystore] dir` is unset. The deployment holds no key material.
    #[error(
        "[keystore] dir is unset, so this deployment holds no key material: it provisions no \
         space, mints no key and serves no entity graph. Set [keystore] dir and \
         [keystore] replica_dir."
    )]
    NotConfigured,

    /// `[keystore] dir` is set and `replica_dir` is not. A destruction is a
    /// record in write-once storage under separate custody *before* it is an
    /// absence in the keystore, so a keystore with nowhere to replicate to
    /// could not honour an erasure — and a keystore opens only at the
    /// anchored log's head.
    #[error(
        "[keystore] dir is set but replica_dir is not. A destruction is replicated under \
         separate custody before the key is destroyed, and a keystore opens only at that \
         log's head, so there is no keystore without a replica."
    )]
    NoReplica,

    /// The write-once replica cannot be reached or written.
    #[error("the destruction log's write-once replica at {path}: {source}")]
    Replica {
        path: PathBuf,
        #[source]
        source: ReplicaError,
    },

    #[error("creating the keystore directory {path}: {source}")]
    Directory {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// `[keystore] signing_seed` is set and is not 64 hex characters.
    #[error("[keystore] signing_seed is not {SIGNING_SEED_LEN} bytes of hex")]
    MalformedSigningSeed,

    #[error("the destruction log's signing seed at {path}: {source}")]
    SeedFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("the destruction log's signing key: {0}")]
    SigningKey(#[from] LogError),

    #[error("the deployment key-encryption key: {0}")]
    Kek(#[from] brain_crypto::KekFileError),
}

/// Why one namespace's keystore could not be opened or used.
///
/// Rendered into the `reason` of a [`NamespaceKeyError`],
/// each behind a stable `keystore.*` code, because that error carries a
/// string and §13a still wants a cause a reader can branch on.
#[derive(Debug, thiserror::Error)]
pub enum NamespaceKeystoreError {
    #[error("keystore.directory: creating {path}: {source}")]
    Directory {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// The keystore is behind the anchored destruction log, has applied a
    /// destruction the log does not carry, or will not verify. All three are
    /// refusals to open, and none of them is repaired here: a record the
    /// keystore has never seen means a rollback, and an engine does not
    /// quietly repair one.
    #[error("keystore.unopenable: {path}: {source}")]
    Unopenable {
        path: PathBuf,
        #[source]
        source: KeystoreError,
    },

    /// The deployment key ring could not be rebuilt for this namespace.
    /// This keystore's destruction-log replica cannot be reached. A keystore
    /// opens only at its log's head, so without the replica nothing in this
    /// namespace activates (§13a).
    #[error("keystore.replica_unavailable: {path}: {source}")]
    Replica {
        path: PathBuf,
        #[source]
        source: ReplicaError,
    },

    /// Opens refuse a missing replica for an existing keystore until an operator re-anchors it.
    #[error("keystore.replica_lost: namespace {namespace}: the {} destruction-log replica at {path} is gone while its keystore exists; an operator re-anchor is required", replica.as_str())]
    ReplicaLost {
        namespace: NamespaceUuid,
        replica: CustodyReplica,
        path: PathBuf,
    },

    /// A re-anchor refuses to replace an existing replica.
    #[error("keystore.replica_present: {path}")]
    ReplicaPresent { path: PathBuf },

    /// There is no keystore to re-anchor.
    #[error("keystore.absent: {path}")]
    KeystoreAbsent { path: PathBuf },

    #[error("keystore.kek: {0}")]
    Kek(#[from] brain_crypto::KekFileError),

    #[error("keystore.signing_key: {0}")]
    SigningKey(#[from] LogError),

    /// The entity tree's own scope key could not be minted. Nothing in the
    /// namespace's entity graph works before it exists, so a store is better
    /// left keyless — and refusing — than keyed to a scope with no key.
    #[error("keystore.entity_scope_unmintable: {0}")]
    EntityScope(#[source] KeystoreError),
}

/// How the deployment's key-encryption key is obtained.
///
/// Held as a source rather than as a [`KeyRing`] because a ring is not
/// `Clone` and one is needed per namespace keystore handle. Re-reading a
/// local file once per namespace at open is not a cost worth a lock.
enum KekSource {
    /// The key file in the data directory, as `brain_crypto::kek_file`
    /// provisions it.
    File(PathBuf),
    /// An operator-supplied key, which keeps it off Brain's disk.
    Supplied(Zeroizing<String>),
}

impl KekSource {
    fn ring(&self) -> Result<KeyRing, brain_crypto::KekFileError> {
        match self {
            Self::File(dir) => brain_crypto::load_or_create(dir),
            Self::Supplied(hex) => brain_crypto::from_supplied_hex(hex),
        }
    }
}

/// This deployment's key material, as a namespace store asks for it.
///
/// Opened once at startup. [`NamespaceKeySources::key_sources`] is called
/// once per namespace per process and the result is cached here as well as by
/// the caller, because two `Keystore` values over one state file would
/// clobber each other's saves.
///
/// One of these serves every shard in the process, so the cache is keyed on
/// the namespace's storage ADDRESS: a space key is one answer per
/// `(namespace, space)` and every shard that touches that namespace must
/// unwrap the same one, while no two namespaces may ever reach each other's.
pub struct KeystoreKeySources {
    /// Where the destruction log's signing seed lives. The keystores do not:
    /// each namespace's two files are inside that namespace's own directory.
    seed_dir: PathBuf,
    kek: KekSource,
    /// Immutable deployment-acquisition ring for explicit generation owners.
    generation_ring: Arc<KeyRing>,
    seed: Zeroizing<[u8; SIGNING_SEED_LEN]>,
    verifier: LogVerifier,
    replica_root: PathBuf,
    opened: Mutex<BTreeMap<NamespaceUuid, OpenNamespace>>,
    /// Re-anchors are serialised process-wide. The keystore's next open applies the attestation.
    reanchors: Mutex<()>,
}

/// One namespace's generation custody and deployment ring. The admitted
/// namespace owner must ensure sole acquisition and keep this pair alive
/// through its operations; this adapter provides no ownership lease or cache.
pub struct NamespaceGenerationCustody {
    namespace: NamespaceUuid,
    keystore: GenerationKeystore<Arc<FileReplica>>,
    ring: Arc<KeyRing>,
}

impl NamespaceGenerationCustody {
    #[must_use]
    pub fn namespace(&self) -> NamespaceUuid {
        self.namespace
    }

    /// Hand the sole keystore writer and the deployment ring to their shared
    /// owner.
    #[must_use]
    pub fn into_parts(
        self,
    ) -> (
        NamespaceUuid,
        GenerationKeystore<Arc<FileReplica>>,
        Arc<KeyRing>,
    ) {
        (self.namespace, self.keystore, self.ring)
    }
}

/// One namespace's two key sources, kept so a second resolution hands back
/// the same handles rather than a second writer onto the same files.
#[derive(Clone)]
struct OpenNamespace {
    /// The concrete entity key tree behind `entity`, which tests destroy
    /// subject keys through.
    #[cfg(test)]
    erasure: Arc<KeystoreEntityKeys<Arc<FileReplica>>>,
    entity: Arc<dyn EntityKeys + Send + Sync>,
    space: Arc<dyn SpaceKeys + Send + Sync>,
}

impl std::fmt::Debug for KeystoreKeySources {
    /// Prints shape only: where the keys and the logs live, and how many
    /// namespaces are open. A `Debug` that rendered the ring or the seed
    /// would put key material in any log line that formats the handle.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeystoreKeySources")
            .field("seed_dir", &self.seed_dir)
            .field("replica_root", &self.replica_root)
            .field("open_namespaces", &self.opened.lock().len())
            .finish_non_exhaustive()
    }
}

/// Open this deployment's key material.
///
/// `data_dir` is where the key-encryption key file lives, as the LLM
/// credential store already reads it; `supplied_kek` is the operator's key
/// when they keep it off Brain's disk.
///
/// # Errors
/// [`KeystoreSourceError::NotConfigured`] when `[keystore] dir` is unset —
/// the deployment then holds no key material and this is the one place that
/// says so; [`KeystoreSourceError::NoReplica`] when a keystore is configured
/// with nowhere to replicate a destruction to; and the IO, seed and key-ring
/// failures of actually opening it.
pub fn open(
    cfg: &crate::config::KeystoreConfig,
    data_dir: &Path,
    supplied_kek: Option<&str>,
) -> Result<KeystoreKeySources, KeystoreSourceError> {
    let dir = cfg.dir.clone().ok_or(KeystoreSourceError::NotConfigured)?;
    let replica_dir = cfg
        .replica_dir
        .clone()
        .ok_or(KeystoreSourceError::NoReplica)?;

    std::fs::create_dir_all(&dir).map_err(|source| KeystoreSourceError::Directory {
        path: dir.clone(),
        source,
    })?;
    // Proves the replica root is writable and readable before anything opens
    // against it. A keystore open is refused when the replica is unreachable
    // (§13a), and that refusal belongs at startup where an operator sees it.
    // The probe is a replica of its own under a reserved name, so it shares no
    // chain with any keystore's.
    {
        let probe = replica_dir.join(REPLICA_PROBE_DIR);
        let replica = FileReplica::new(&probe).map_err(|source| KeystoreSourceError::Replica {
            path: probe.clone(),
            source,
        })?;
        replica
            .head_seq()
            .map_err(|source| KeystoreSourceError::Replica {
                path: probe,
                source,
            })?;
    }

    let seed = match cfg.signing_seed.as_deref().map(str::trim) {
        Some(hex) if !hex.is_empty() => decode_seed(hex)?,
        _ => load_or_create_seed(&dir)?,
    };
    let verifier = LogSigner::from_seed(seed.as_ref())?.verifier();

    let kek = match supplied_kek.map(str::trim).filter(|k| !k.is_empty()) {
        Some(hex) => KekSource::Supplied(Zeroizing::new(hex.to_string())),
        None => KekSource::File(data_dir.to_path_buf()),
    };
    // Fails here rather than per namespace: a ring that cannot be built
    // unwraps no space key anywhere, and §13a puts "KEK or key material
    // unavailable" at the refusal-to-activate level.
    let generation_ring = Arc::new(kek.ring()?);

    Ok(KeystoreKeySources {
        seed_dir: dir,
        kek,
        generation_ring,
        seed,
        verifier,
        replica_root: replica_dir,
        opened: Mutex::new(BTreeMap::new()),
        reanchors: Mutex::new(()),
    })
}

/// Parse an operator-supplied signing seed.
fn decode_seed(hex: &str) -> Result<Zeroizing<[u8; SIGNING_SEED_LEN]>, KeystoreSourceError> {
    if hex.len() != SIGNING_SEED_LEN * 2 {
        return Err(KeystoreSourceError::MalformedSigningSeed);
    }
    let mut out = Zeroizing::new([0u8; SIGNING_SEED_LEN]);
    for (i, pair) in hex.as_bytes().chunks(2).enumerate() {
        let text =
            std::str::from_utf8(pair).map_err(|_| KeystoreSourceError::MalformedSigningSeed)?;
        out[i] =
            u8::from_str_radix(text, 16).map_err(|_| KeystoreSourceError::MalformedSigningSeed)?;
    }
    Ok(out)
}

/// Read the signing seed beside the keys it signs for, creating it on a
/// deployment's first boot — the provisioning `brain_crypto::kek_file` already
/// uses, for the same reason: a deployment that needed operator configuration
/// before it could record a destruction would have no way to record one.
///
/// The seed is stable across restarts by construction: it is only ever
/// created when absent, so every receipt a tenant holds stays verifiable
/// against the same verifier.
fn load_or_create_seed(
    dir: &Path,
) -> Result<Zeroizing<[u8; SIGNING_SEED_LEN]>, KeystoreSourceError> {
    let path = dir.join(SIGNING_SEED_FILE);
    if path.exists() {
        let bytes = std::fs::read(&path).map_err(|source| KeystoreSourceError::SeedFile {
            path: path.clone(),
            source,
        })?;
        if bytes.len() != SIGNING_SEED_LEN {
            return Err(KeystoreSourceError::MalformedSigningSeed);
        }
        let mut out = Zeroizing::new([0u8; SIGNING_SEED_LEN]);
        out.copy_from_slice(&bytes);
        return Ok(out);
    }
    // A fresh 32-byte draw from the same system random source the key tree
    // uses. `LogSigner::generate` is not the route: it keeps its seed, and a
    // seed that cannot be stored cannot survive the restart that every
    // already-issued receipt has to stay verifiable across.
    let seed = generate_data_key().map_err(|_| LogError::InvalidSigningKey)?;
    // Proves the bytes are a usable signing key before they are persisted:
    // a stored seed that will not build a signer is a deployment that cannot
    // record a destruction and does not find out until it tries.
    let _ = LogSigner::from_seed(seed.as_ref())?;
    write_private(&path, seed.as_ref())
        .map_err(|source| KeystoreSourceError::SeedFile { path, source })?;
    let mut out = Zeroizing::new([0u8; SIGNING_SEED_LEN]);
    out.copy_from_slice(seed.as_ref());
    Ok(out)
}

/// Write `bytes` readable only by this user. A signing seed in a
/// world-readable file would let anything sign a destruction record in this
/// engine's name.
fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

impl KeystoreKeySources {
    /// Explicitly provision generation custody for an admitted namespace.
    /// The first durable root mint persists its initially empty state file.
    /// Never use this operation to recover or reopen existing custody.
    pub fn initialize_generation_custody(
        &self,
        namespace: &NamespacePaths,
    ) -> Result<NamespaceGenerationCustody, NamespaceKeystoreError> {
        let path = namespace.spaces_keystore();
        // Refuse an occupied target before creating any directory or replica.
        // The keystore constructor independently checks admission again.
        match std::fs::symlink_metadata(&path) {
            Ok(_) => {
                return Err(NamespaceKeystoreError::Unopenable {
                    path,
                    source: KeystoreError::GenerationStateExists,
                })
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => {
                return Err(NamespaceKeystoreError::Unopenable {
                    path: path.clone(),
                    source: KeystoreError::State { path, source },
                })
            }
        }
        self.check_custody_replicas(namespace)?;
        let dir = namespace.keystore_dir();
        std::fs::create_dir_all(&dir)
            .map_err(|source| NamespaceKeystoreError::Directory { path: dir, source })?;
        let keystore = GenerationKeystore::create(
            &path,
            self.replica_for(namespace.uuid(), CustodyReplica::Spaces, &path)?,
            self.verifier(),
        )
        .map_err(|source| NamespaceKeystoreError::Unopenable { path, source })?;
        Ok(NamespaceGenerationCustody {
            namespace: namespace.uuid(),
            keystore,
            ring: Arc::clone(&self.generation_ring),
        })
    }

    /// Reopen only existing generation custody and its existing addressed log.
    /// No namespace, replica, keystore, KEK or signing seed is created here.
    /// The caller holds sole namespace acquisition and lifetime authority.
    pub fn open_generation_custody_existing(
        &self,
        namespace: &NamespacePaths,
    ) -> Result<NamespaceGenerationCustody, NamespaceKeystoreError> {
        self.check_custody_replicas(namespace)?;
        let replica_path = self
            .replica_root
            .join(namespace.uuid().to_string())
            .join(SPACES_REPLICA_DIR);
        let path = namespace.spaces_keystore();
        let replica = FileReplica::open_existing(&replica_path)
            .map(Arc::new)
            .map_err(|source| match source {
                ReplicaError::Missing { path: replica_path } => {
                    match std::fs::symlink_metadata(&path) {
                        Ok(_) => NamespaceKeystoreError::ReplicaLost {
                            namespace: namespace.uuid(),
                            replica: CustodyReplica::Spaces,
                            path: replica_path,
                        },
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                            NamespaceKeystoreError::Replica {
                                path: replica_path.clone(),
                                source: ReplicaError::Missing { path: replica_path },
                            }
                        }
                        Err(source) => NamespaceKeystoreError::Unopenable {
                            path: path.clone(),
                            source: KeystoreError::State {
                                path: path.clone(),
                                source,
                            },
                        },
                    }
                }
                source => NamespaceKeystoreError::Replica {
                    path: replica_path,
                    source,
                },
            })?;
        let keystore = GenerationKeystore::open_existing(&path, replica, self.verifier())
            .map_err(|source| NamespaceKeystoreError::Unopenable { path, source })?;
        Ok(NamespaceGenerationCustody {
            namespace: namespace.uuid(),
            keystore,
            ring: Arc::clone(&self.generation_ring),
        })
    }

    /// The verifier a tenant checks this engine's destruction records and
    /// receipts against. Public by construction: it is the half of the
    /// signing key that is meant to travel.
    #[must_use]
    pub fn verifier(&self) -> LogVerifier {
        self.verifier
    }

    /// Before custody opens, refuses any existing keystore with a missing replica using only metadata reads.
    fn check_custody_replicas(
        &self,
        namespace: &NamespacePaths,
    ) -> Result<(), NamespaceKeystoreError> {
        let address = namespace.uuid();
        let replica_dir = self.replica_root.join(address.to_string());
        for replica in CustodyReplica::ALL {
            let keystore = replica.keystore(namespace);
            let keystore_exists = match std::fs::symlink_metadata(&keystore) {
                Ok(_) => true,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
                Err(source) => {
                    return Err(NamespaceKeystoreError::Unopenable {
                        path: keystore.clone(),
                        source: KeystoreError::State {
                            path: keystore,
                            source,
                        },
                    })
                }
            };
            let path = replica_dir.join(replica.as_str());
            match std::fs::symlink_metadata(&path) {
                Ok(_) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    if keystore_exists {
                        return Err(NamespaceKeystoreError::ReplicaLost {
                            namespace: address,
                            replica,
                            path,
                        });
                    }
                }
                Err(error) => {
                    return Err(NamespaceKeystoreError::Replica {
                        path,
                        source: ReplicaError::Unavailable {
                            detail: error.to_string(),
                        },
                    })
                }
            }
        }
        Ok(())
    }

    /// The write-once replica one keystore's destruction log is replicated to.
    ///
    /// **One log per keystore, not one per deployment.** A keystore opens only
    /// at its log's anchored head and **refuses when it is behind** — which is
    /// the rollback rule, and is exactly what a shared log would trip: the
    /// first destruction recorded by any one keystore would leave every other
    /// keystore behind a head it can never reach, because the record names a
    /// key id those keystores do not hold and applying it would be a no-op
    /// they are not allowed to perform. A single space purge would then stop
    /// every other namespace's keystore — and that namespace's own entity
    /// keystore — from ever opening again.
    ///
    /// §9a does not say whether the log is one per deployment or one per
    /// keystore; it says a destruction is a signed, hash-chained record in
    /// write-once storage under separate custody, and that a keystore opens
    /// only at its head. One log per keystore satisfies both, and keeps **I2**'s
    /// rollback guarantee exactly where it bites: a keystore cannot gain a key
    /// a destruction took from it. What it gives up is a single chain whose
    /// head covers the deployment, so a tenant verifies the chain of the
    /// keystore that holds their keys.
    fn replica_for(
        &self,
        namespace: NamespaceUuid,
        replica: CustodyReplica,
        keystore: &Path,
    ) -> Result<Arc<FileReplica>, NamespaceKeystoreError> {
        let path = self
            .replica_root
            .join(namespace.to_string())
            .join(replica.as_str());
        let opened = match std::fs::symlink_metadata(keystore) {
            Ok(_) => FileReplica::open_existing(&path),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => FileReplica::new(&path),
            Err(source) => {
                return Err(NamespaceKeystoreError::Unopenable {
                    path: keystore.to_path_buf(),
                    source: KeystoreError::State {
                        path: keystore.to_path_buf(),
                        source,
                    },
                })
            }
        };
        opened.map(Arc::new).map_err(|source| match source {
            ReplicaError::Missing { path } => NamespaceKeystoreError::ReplicaLost {
                namespace,
                replica,
                path,
            },
            source => NamespaceKeystoreError::Replica { path, source },
        })
    }

    /// Re-anchors are serialised process-wide. The keystore's next open applies the attestation.
    ///
    /// Returns `KeystoreAbsent` for a missing keystore and `ReplicaPresent` for an existing replica.
    /// A mismatched `attest_head` returns `Unopenable` carrying `KeystoreError::AttestationMismatch`.
    /// The result attests to the recorded head without proving it.
    pub fn reanchor(
        &self,
        namespace: &NamespacePaths,
        replica: CustodyReplica,
        attest_head: u64,
        now_unix_ms: u64,
    ) -> Result<brain_crypto::Reanchored, NamespaceKeystoreError> {
        let _guard = self.reanchors.lock();
        let keystore = replica.keystore(namespace);
        match std::fs::symlink_metadata(&keystore) {
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(NamespaceKeystoreError::KeystoreAbsent { path: keystore })
            }
            Err(source) => {
                return Err(NamespaceKeystoreError::Unopenable {
                    path: keystore.clone(),
                    source: KeystoreError::State {
                        path: keystore,
                        source,
                    },
                })
            }
        }
        let replica_path = self
            .replica_root
            .join(namespace.uuid().to_string())
            .join(replica.as_str());
        match std::fs::symlink_metadata(&replica_path) {
            Ok(_) => return Err(NamespaceKeystoreError::ReplicaPresent { path: replica_path }),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(NamespaceKeystoreError::Replica {
                    path: replica_path,
                    source: ReplicaError::Unavailable {
                        detail: error.to_string(),
                    },
                })
            }
        }
        let r = brain_crypto::reanchor_destruction_log(
            &keystore,
            &replica_path,
            &self.signer()?,
            &self.verifier,
            attest_head,
            now_unix_ms,
        )
        .map_err(|source| match source {
            KeystoreError::ReplicaPresent { path } => {
                NamespaceKeystoreError::ReplicaPresent { path }
            }
            source => NamespaceKeystoreError::Unopenable {
                path: keystore,
                source,
            },
        })?;
        tracing::info!(
            target: "brain_server::keys",
            namespace = %namespace.uuid(),
            replica = replica.as_str(),
            attested_head = r.attested_head,
            first_seq = r.record.record.seq,
            records_lost = r.attested_head,
            pending_carried = r.pending_carried as u64,
            assurance = "attested_not_proven",
            "custody replica re-anchored by operator attestation",
        );
        Ok(r)
    }

    /// Open the namespace registry and entity key trees for this storage address.
    ///
    /// The storage address is the whole address: it names this namespace's
    /// directory, its replica subdirectory and the keystore scope the entity
    /// key tree hangs under, so no two tenants share a file, a
    /// destruction-log chain or a key id — and none of it moves when a tenant
    /// is renamed.
    fn open_namespace(
        &self,
        namespace: &NamespacePaths,
    ) -> Result<OpenNamespace, NamespaceKeystoreError> {
        self.check_custody_replicas(namespace)?;
        let address = namespace.uuid();
        let dir = namespace.keystore_dir();
        std::fs::create_dir_all(&dir).map_err(|source| NamespaceKeystoreError::Directory {
            path: dir.clone(),
            source,
        })?;

        // The registry mints and destroys keys by space scope.
        let spaces_path = namespace.registry_spaces_keystore();
        let spaces = Keystore::open(
            &spaces_path,
            self.replica_for(address, CustodyReplica::RegistrySpaces, &spaces_path)?,
            self.verifier(),
        )
        .map_err(|source| NamespaceKeystoreError::Unopenable {
            path: spaces_path,
            source,
        })?;
        let space = Arc::new(NamespaceSpaceKeys {
            keystore: RwLock::new(spaces),
            ring: self.kek.ring()?,
            signer: self.signer()?,
        });

        // The entity half, under the reserved namespace-wide scope.
        let entity_path = namespace.entity_keystore();
        let entity_store = Keystore::open(
            &entity_path,
            self.replica_for(address, CustodyReplica::Entity, &entity_path)?,
            self.verifier(),
        )
        .map_err(|source| NamespaceKeystoreError::Unopenable {
            path: entity_path,
            source,
        })?;
        // The scope is `(storage address, ENTITY_KEY_SCOPE)`, and the key ids
        // of this tree derive from those two strings. The address is what
        // makes them unique across the deployment: the entity scope has no
        // space component to separate two tenants by.
        let entity = Arc::new(KeystoreEntityKeys::new(
            entity_store,
            self.kek.ring()?,
            address.to_string(),
            ENTITY_KEY_SCOPE,
        ));
        // Nothing in the entity graph works before this scope has a key: no
        // tag is computable and no subject data key can wrap. Minted here, at
        // the one moment a namespace's key material comes into being, so a
        // store is never keyed to a scope with no key.
        if !entity.holds_space_key() {
            entity
                .mint_space_key()
                .map_err(NamespaceKeystoreError::EntityScope)?;
        }

        Ok(OpenNamespace {
            #[cfg(test)]
            erasure: Arc::clone(&entity),
            entity: Arc::new(MintOnFirstWrite { inner: entity }),
            space,
        })
    }
}

impl DestructionSigner for KeystoreKeySources {
    fn signer(&self) -> Result<LogSigner, LogError> {
        LogSigner::from_seed(self.seed.as_ref())
    }
}

impl NamespaceKeySources for KeystoreKeySources {
    fn key_sources(&self, namespace: &NamespacePaths) -> Result<NamespaceKeys, NamespaceKeyError> {
        let address = namespace.uuid();
        let mut opened = self.opened.lock();
        if let Some(found) = opened.get(&address) {
            return Ok(NamespaceKeys {
                entity: Arc::clone(&found.entity),
                space: Arc::clone(&found.space),
            });
        }
        let built = self.open_namespace(namespace).map_err(|e| {
            // The caller caches the store keyless on an error, and the
            // refusal a writer then sees is a missing-key error that carries
            // none of this. So the cause is logged here, where it is known.
            tracing::error!(
                target: "brain_server::keys",
                namespace = %address,
                error = %e,
                "this namespace's keystore could not be opened; its store refuses every entity \
                 write and every space provisioning",
            );
            match e {
                NamespaceKeystoreError::ReplicaLost { .. } => {
                    NamespaceKeyError::custody_lost(&address.to_string(), e.to_string())
                }
                _ => NamespaceKeyError::new(&address.to_string(), e.to_string()),
            }
        })?;
        let keys = NamespaceKeys {
            entity: Arc::clone(&built.entity),
            space: Arc::clone(&built.space),
        };
        opened.insert(address, built);
        Ok(keys)
    }
}

// ---------------------------------------------------------------------------
// The space half.
// ---------------------------------------------------------------------------

/// Every space key in one namespace, over one keystore.
///
/// Scope-taking, which is what a per-namespace store needs:
/// [`brain_metadata::registry`] mints on the `created` branch of both
/// creation paths — an explicit provision and the implicit create on first
/// write — and it mints for whichever space the write names.
///
/// [`brain_metadata::registry::keys::KeystoreSpaceKeys`] cannot stand here:
/// it is bound to one `(namespace, space)` at construction and answers
/// `WrongScope` for every other, so a store serving more than one of a
/// namespace's spaces would refuse every space but one.
struct NamespaceSpaceKeys {
    keystore: RwLock<Keystore<Arc<FileReplica>>>,
    ring: KeyRing,
    signer: LogSigner,
}

/// Prints shape only. A `Debug` that rendered the ring or the signer would
/// put key material in any log line that formats the handle.
impl std::fmt::Debug for NamespaceSpaceKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NamespaceSpaceKeys").finish_non_exhaustive()
    }
}

impl SpaceKeys for NamespaceSpaceKeys {
    fn mint_space_key(&self, namespace: &str, space: &str) -> Result<bool, SpaceKeyError> {
        match self
            .keystore
            .write()
            .mint_space_key(&self.ring, namespace, space)
        {
            Ok(_) => Ok(true),
            // The space already has its key. A provision that finds one is
            // idempotent, exactly as the registry row is: a second key would
            // orphan every payload written under the first.
            Err(KeystoreError::SpaceKeyExists { .. }) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    fn holds_space_key(&self, namespace: &str, space: &str) -> bool {
        self.keystore.read().holds_space_key(namespace, space)
    }

    fn space_key_retired(&self, namespace: &str, space: &str) -> Result<bool, SpaceKeyError> {
        Ok(self
            .keystore
            .read()
            .tombstone(brain_crypto::KeyId::space_key(namespace, space))
            .is_some())
    }

    fn destroy_space_key(
        &self,
        namespace: &str,
        space: &str,
        now_unix_ms: u64,
    ) -> Result<(), SpaceKeyError> {
        self.keystore
            .write()
            .destroy_space_key(&self.signer, namespace, space, now_unix_ms)?;
        // §9a's purge guarantee is "no tag is computable and no mention is
        // readable" once this returns. It holds of this space key and of
        // everything wrapped under it — and in this build the namespace's
        // entity graph is keyed under `ENTITY_KEY_SCOPE`, not under this
        // space, so the mentions and name tags of the space just purged
        // remain readable to a holder of the namespace's entity keystore.
        // Said rather than hidden, every time it happens.
        tracing::warn!(
            target: "brain_server::keys",
            namespace,
            space,
            entity_scope = ENTITY_KEY_SCOPE,
            "space key destroyed; the entity graph's key tree is namespace-scoped in this \
             build, so this purge does not make this space's name tags incomputable nor its \
             mentions unreadable — only a namespace-level destruction does",
        );
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The entity half.
// ---------------------------------------------------------------------------

/// The entity key source, minting a key the first time something is sealed
/// under it — a subject's data key at that subject's first seal, and the
/// space-level payload key at the space's first unattributed write.
///
/// A subject data key is 256-bit stored random wrapped under the scope's key,
/// so it has to be minted before a mention can be sealed — and nothing on the
/// write path mints one: `touch_on_write` provisions the space and the
/// registry row, not the subject. This is where it happens, at the first
/// seal, which is the first moment the subject is known to the key tree.
///
/// Three rules it does not break:
///
/// - **`holds_subject` never mints.** It is the predicate erasure phase 1
///   turns on — the entity sweep refuses to run while a subject's key is
///   still live — so a probe that created the key it was asked about would
///   make the sweep unrunnable and the refusal meaningless.
/// - **`open_mention` never mints.** A mention that will not open has no key,
///   and minting a fresh one would answer `Unreadable` where the truth is
///   `NoSubjectKey`.
/// - **An erased subject is not re-created.** The keystore refuses to wrap
///   into a tombstoned slot, so a seal after an erasure stays a refusal
///   rather than silently starting a second life for the same subject id.
struct MintOnFirstWrite {
    inner: Arc<KeystoreEntityKeys<Arc<FileReplica>>>,
}

impl std::fmt::Debug for MintOnFirstWrite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MintOnFirstWrite")
            .field("inner", &self.inner)
            .finish()
    }
}

impl NameTagKey for MintOnFirstWrite {
    fn name_tag(
        &self,
        entity_type: EntityTypeId,
        normalized_name: &str,
    ) -> Result<NameTag, MentionKeyError> {
        self.inner.name_tag(entity_type, normalized_name)
    }
}

impl SubjectDataKeys for MintOnFirstWrite {
    fn holds_subject(&self, subject: SubjectId) -> bool {
        self.inner.holds_subject(subject)
    }

    /// Forwarded, never defaulted: the keystore behind `inner` is the only
    /// handle that can read a subject's durable tombstone, and the trait's
    /// default answers `Unknown` for every key it cannot open. Taking the
    /// default here would leave an erased subject's live-store residue
    /// unsweepable, because the entity sweep acts only on a destruction it
    /// can cite.
    fn subject_key_state(&self, subject: SubjectId) -> SubjectKeyState {
        self.inner.subject_key_state(subject)
    }

    fn seal_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        if !self.inner.holds_subject(subject) {
            // An erased subject keeps its destruction record and is never
            // minted again, so the write that named one is refused below and
            // is said out loud here: a tenant still addressing an erased end
            // user is sending content that will not be stored, and nothing
            // else in the system reports that.
            if self.inner.subject_key_state(subject) == SubjectKeyState::Erased {
                tracing::warn!(
                    target: "brain_server::keys",
                    "a write named an erased subject; it is refused rather than given a second \
                     data key, so nothing is stored for it",
                );
            }
            // Not an error to be reported: a subject's first write is the
            // first time the key tree hears of it. A mint that refuses —
            // because the subject was erased, or the scope has no key —
            // leaves the seal below to answer `NoSubjectKey`, which is the
            // same answer either way and the one a caller may act on.
            else if let Err(e) = self.inner.mint_subject(subject) {
                tracing::debug!(
                    target: "brain_server::keys",
                    error = %e,
                    "no data key minted for this subject; its payloads cannot be sealed",
                );
            }
        }
        self.inner.seal_subject_payload(subject, aad, plaintext)
    }

    fn open_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        self.inner.open_subject_payload(subject, aad, sealed)
    }

    /// Forwarded, never defaulted: the keystore behind `inner` holds the
    /// subject data key a scoped lookup's address is derived from, and the
    /// trait's default refuses for every source that holds no material. The
    /// default here would make every scoped lookup through a namespace's own
    /// handle answer as though the key were gone.
    ///
    /// Never minted, and that is the difference from
    /// `seal_subject_payload` above: a seal is the moment a subject enters
    /// the key tree, a digest is only an address into it. Minting for a
    /// lookup would create a key for a subject nothing has written, and
    /// would answer with an address for an entry that cannot exist.
    fn subject_keyed_digest(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        domain: &str,
        preimage: &[u8],
    ) -> Result<[u8; SUBJECT_DIGEST_LEN], MentionKeyError> {
        self.inner
            .subject_keyed_digest(subject, aad, domain, preimage)
    }

    /// Forwarded and never minted here, for the same reason
    /// `holds_subject` is: a purge destroys the space key this slot hangs
    /// off, and a probe that minted would make the purge's cover
    /// unobservable.
    fn holds_space_payload_key(&self) -> bool {
        self.inner.holds_space_payload_key()
    }

    /// Mints at the space's first unattributed write — the first moment the
    /// key tree is asked for a payload key that belongs to no subject.
    ///
    /// §3c records this key as a sibling of the subject data key, so it is
    /// minted the same way and at the same kind of moment. A mint that
    /// refuses — the space has no key, or was purged — leaves the seal below
    /// to answer `NoSpaceKey`, which is the same answer either way and the
    /// one a caller may act on.
    fn seal_space_payload(
        &self,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        if !self.inner.holds_space_payload_key() {
            if let Err(e) = self.inner.mint_space_payload_key() {
                tracing::debug!(
                    target: "brain_server::keys",
                    error = %e,
                    "no space-level payload key minted; unattributed payloads cannot be sealed",
                );
            }
        }
        self.inner.seal_space_payload(aad, plaintext)
    }

    /// Never mints. A payload that will not open has no key, and minting a
    /// fresh one would answer `Unreadable` where the truth is `NoSpaceKey`.
    fn open_space_payload(
        &self,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        self.inner.open_space_payload(aad, sealed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{EntityId, EntityType, MemoryId, NamespaceId, SessionId};
    use brain_metadata::entity::ops::MentionWrite;
    use brain_metadata::tables::entity_mention::{MentionAad, MentionSeal, MentionSequence};
    use brain_metadata::{entity_get, entity_put, entity_rendered_name, RowScope};
    use brain_planner::executor::context::NamespaceStores;

    const NS: NamespaceId = NamespaceId::SYSTEM;
    /// The reserved system namespace's name, which every metadata store seeds.
    const NS_NAME: &str = "brain";
    const NOW: u64 = 1_700_000_000_000_000_000;

    fn subject() -> SubjectId {
        SubjectId::from_bytes([0x2A; 16])
    }

    fn other_subject() -> SubjectId {
        SubjectId::from_bytes([0x3B; 16])
    }

    /// A deployment on disk: a keystore directory, a replica directory and a
    /// data directory holding the key-encryption key file.
    struct Deployment {
        dir: tempfile::TempDir,
    }

    impl Deployment {
        fn new() -> Self {
            Self {
                dir: tempfile::tempdir().expect("tempdir"),
            }
        }

        fn cfg(&self) -> crate::config::KeystoreConfig {
            crate::config::KeystoreConfig {
                dir: Some(self.dir.path().join("keystore")),
                replica_dir: Some(self.dir.path().join("destruction-log")),
                signing_seed: None,
            }
        }

        fn data_dir(&self) -> PathBuf {
            let d = self.dir.path().join("data");
            std::fs::create_dir_all(&d).expect("data dir");
            d
        }

        fn sources(&self) -> KeystoreKeySources {
            open(&self.cfg(), &self.data_dir(), None).expect("key material opens")
        }

        /// One namespace's directory on a shard of this deployment, at the
        /// address that shard's catalog allocated for the interned id.
        ///
        /// Two shards are two catalogs, so the same id on two of them is two
        /// addresses — which is the premise several tests below rest on.
        fn namespace(&self, shard: &str, id: NamespaceId) -> NamespacePaths {
            let root = self.dir.path().join(shard);
            brain_storage::ensure_dirs(&root).expect("shard dirs");
            let catalog =
                brain_storage::NamespaceCatalog::reconcile(&root, &[]).expect("namespace catalog");
            let paths = catalog.resolve(id).expect("namespace address");
            brain_storage::ensure_namespace_dirs_at(&paths).expect("namespace dirs");
            paths
        }

        /// A namespace store opened through the factory, under this
        /// deployment's own shard root.
        fn store(
            &self,
            sources: Arc<KeystoreKeySources>,
        ) -> brain_planner::executor::context::SharedMetadataDb {
            self.shard("shard", NS_NAME, sources).1
        }

        /// A shard of its own, holding one interned tenant, over this
        /// deployment's key material.
        ///
        /// Returns the id the shard's own registry allocated alongside the
        /// tenant's store. Each shard allocates from `1`, so two shards name
        /// two different tenants by the same id.
        fn shard(
            &self,
            root: &str,
            tenant: &str,
            sources: Arc<KeystoreKeySources>,
        ) -> (
            NamespaceId,
            brain_planner::executor::context::SharedMetadataDb,
        ) {
            let shard_root = self.dir.path().join(root);
            brain_storage::ensure_dirs(&shard_root).expect("shard root");
            let metadata = Arc::new(
                brain_metadata::MetadataDb::open(shard_root.join("metadata.redb"))
                    .expect("shard store"),
            );
            let id = {
                let wtxn = metadata.write_txn().expect("registry txn");
                let id = brain_metadata::namespace::namespace_intern_or_get(&wtxn, tenant, NOW)
                    .expect("intern");
                wtxn.commit().expect("registry commit");
                id
            };
            let store = NamespaceStores::new(metadata, shard_root)
                .with_key_sources(sources)
                .get(id)
                .expect("namespace store");
            (id, store)
        }
    }

    fn generation_custody_identity(namespace: &NamespacePaths) -> brain_storage::SpaceIdentity {
        brain_storage::SpaceIdentity::new(
            namespace.uuid(),
            brain_core::SpaceId::from([2; 16]),
            brain_core::SpaceId::from([3; 16]).0,
        )
        .unwrap()
    }

    /// A namespace's keystore writer and deployment ring, held by the test.
    struct LocalCustody {
        keystore: GenerationKeystore<Arc<FileReplica>>,
        ring: Arc<KeyRing>,
    }

    impl LocalCustody {
        fn new(custody: NamespaceGenerationCustody) -> Self {
            let (_, keystore, ring) = custody.into_parts();
            Self { keystore, ring }
        }

        fn root_keys(
            &mut self,
            identity: brain_storage::SpaceIdentity,
        ) -> brain_metadata::GenerationRootKeys<'_, Arc<FileReplica>> {
            brain_metadata::GenerationRootKeys::new(identity, &mut self.keystore, &self.ring)
                .unwrap()
        }
    }

    fn generation_custody_mint(
        owner: &mut LocalCustody,
        identity: brain_storage::SpaceIdentity,
    ) -> brain_metadata::GenerationKeySnapshot {
        owner.root_keys(identity).mint_root().unwrap()
    }

    fn generation_custody_live(
        owner: &mut LocalCustody,
        expected: &brain_metadata::GenerationKeySnapshot,
    ) {
        let state = owner
            .root_keys(expected.identity())
            .probe_exact(expected.binding())
            .unwrap();
        let brain_metadata::GenerationKeyState::Live(actual) = state else {
            panic!("exact synthetic root is live")
        };
        assert_eq!(actual.binding(), expected.binding());
        assert_eq!(actual.key_id(), expected.key_id());
        assert_eq!(actual.rotation(), expected.rotation());
    }

    fn generation_custody_tree(root: &Path) -> BTreeMap<PathBuf, (u64, u64, u64, i64, i64)> {
        use std::os::unix::fs::MetadataExt;

        type Entry = (u64, u64, u64, i64, i64);

        fn visit(path: &Path, root: &Path, out: &mut BTreeMap<PathBuf, Entry>) {
            let metadata = std::fs::symlink_metadata(path).unwrap();
            out.insert(
                path.strip_prefix(root).unwrap().to_path_buf(),
                (
                    metadata.dev(),
                    metadata.ino(),
                    metadata.len(),
                    metadata.mtime(),
                    metadata.mtime_nsec(),
                ),
            );
            if metadata.is_dir() {
                for entry in std::fs::read_dir(path).unwrap() {
                    visit(&entry.unwrap().path(), root, out);
                }
            }
        }
        let mut out = BTreeMap::new();
        visit(root, root, &mut out);
        out
    }

    #[test]
    fn generation_custody_explicit_create_mint_and_reopen_preserves_exact_binding_and_siblings() {
        let d = Deployment::new();
        let sources = Arc::new(d.sources());
        let (id, store) = d.shard("first-shard", NS_NAME, Arc::clone(&sources));
        assert_eq!(id, NS);
        let (registry_ns, registry_space) = brain_metadata::registry::keys::keystore_names(scope());
        assert!(store
            .space_keys()
            .mint_space_key(&registry_ns, &registry_space)
            .unwrap());
        drop(store);
        let first = d.namespace("first-shard", id);
        let sibling = d.namespace("sibling-shard", id);
        assert_ne!(first.uuid(), sibling.uuid());
        let first_owner = sources.initialize_generation_custody(&first).unwrap();
        let sibling_owner = sources.initialize_generation_custody(&sibling).unwrap();
        assert_eq!(first_owner.namespace(), first.uuid());
        assert_eq!(sibling_owner.namespace(), sibling.uuid());
        let mut first_owner = LocalCustody::new(first_owner);
        let mut sibling_owner = LocalCustody::new(sibling_owner);
        assert!(!first.spaces_keystore().exists()); // durable state begins at first root mint
        let first_root =
            generation_custody_mint(&mut first_owner, generation_custody_identity(&first));
        let sibling_root =
            generation_custody_mint(&mut sibling_owner, generation_custody_identity(&sibling));
        assert_ne!(first_root.binding(), sibling_root.binding());
        assert_ne!(first_root.key_id(), sibling_root.key_id());
        drop(first_owner);
        drop(sibling_owner);
        drop(sources);
        let generation_file = generation_custody_tree(&first.spaces_keystore());
        let reopened = Arc::new(d.sources());
        let (_, store) = d.shard("first-shard", NS_NAME, Arc::clone(&reopened));
        assert!(store.entity_keys().is_ok());
        assert!(store
            .space_keys()
            .holds_space_key(&registry_ns, &registry_space));
        assert!(first.registry_spaces_keystore().is_file());
        assert_eq!(
            generation_custody_tree(&first.spaces_keystore()),
            generation_file
        );
        let registry_replica = reopened
            .replica_root
            .join(first.uuid().to_string())
            .join(REGISTRY_SPACES_REPLICA_DIR);
        assert_eq!(
            FileReplica::open_existing(&registry_replica)
                .unwrap()
                .head_seq()
                .unwrap(),
            0
        );
        let mut first_owner =
            LocalCustody::new(reopened.open_generation_custody_existing(&first).unwrap());
        let mut sibling_owner =
            LocalCustody::new(reopened.open_generation_custody_existing(&sibling).unwrap());
        generation_custody_live(&mut first_owner, &first_root);
        generation_custody_live(&mut sibling_owner, &sibling_root);
        assert!(matches!(
            first_owner
                .root_keys(sibling_root.identity())
                .lookup_existing()
                .unwrap(),
            brain_metadata::GenerationKeyState::Absent
        ));
        let scope = brain_metadata::GenerationKeyScope::new(first_root.identity()).unwrap();
        first_owner
            .keystore
            .destroy_root(&reopened.signer().unwrap(), scope.names(), NOW)
            .unwrap();
        drop(first_owner);
        drop(sibling_owner);
        let first_replica = reopened
            .replica_root
            .join(first.uuid().to_string())
            .join(SPACES_REPLICA_DIR);
        let sibling_replica = reopened
            .replica_root
            .join(sibling.uuid().to_string())
            .join(SPACES_REPLICA_DIR);
        assert_eq!(
            FileReplica::open_existing(&first_replica)
                .unwrap()
                .head_seq()
                .unwrap(),
            1
        );
        assert_eq!(
            FileReplica::open_existing(&sibling_replica)
                .unwrap()
                .head_seq()
                .unwrap(),
            0
        );
        assert_eq!(
            FileReplica::open_existing(&registry_replica)
                .unwrap()
                .head_seq()
                .unwrap(),
            0
        );
        assert!(!first_replica.starts_with(first.root()));
        let sibling_files = generation_custody_tree(&sibling.keystore_dir());
        let mut first_owner =
            LocalCustody::new(reopened.open_generation_custody_existing(&first).unwrap());
        assert!(matches!(
            first_owner
                .root_keys(first_root.identity())
                .probe_exact(first_root.binding())
                .unwrap(),
            brain_metadata::GenerationKeyState::Destroyed(_)
        ));
        let mut sibling_owner =
            LocalCustody::new(reopened.open_generation_custody_existing(&sibling).unwrap());
        generation_custody_live(&mut sibling_owner, &sibling_root);
        assert_eq!(
            generation_custody_tree(&sibling.keystore_dir()),
            sibling_files
        );
    }

    #[test]
    fn generation_custody_reopen_missing_namespace_or_state_never_initializes() {
        let d = Deployment::new();
        let sources = d.sources();
        let missing = NamespacePaths::at(
            d.dir.path().join("uncreated-shard"),
            NamespaceUuid::from_bytes([9; 16]),
        );
        let before = generation_custody_tree(d.dir.path());
        assert!(matches!(
            sources.open_generation_custody_existing(&missing),
            Err(NamespaceKeystoreError::Replica {
                source: ReplicaError::Missing { .. },
                ..
            })
        ));
        assert_eq!(generation_custody_tree(d.dir.path()), before);
        let namespace = d.namespace("shard", NamespaceId::from(1));
        drop(sources.initialize_generation_custody(&namespace).unwrap());
        let before = generation_custody_tree(d.dir.path());
        assert!(matches!(
            sources.open_generation_custody_existing(&namespace),
            Err(NamespaceKeystoreError::Unopenable {
                source: KeystoreError::GenerationStateMissing,
                ..
            })
        ));
        assert_eq!(generation_custody_tree(d.dir.path()), before);
        let mut owner =
            LocalCustody::new(sources.initialize_generation_custody(&namespace).unwrap());
        let root = generation_custody_mint(&mut owner, generation_custody_identity(&namespace));
        drop(owner);
        let retained = d.dir.path().join("retained-owned-custody");
        std::fs::rename(namespace.spaces_keystore(), &retained).unwrap();
        let before = generation_custody_tree(d.dir.path());
        assert!(matches!(
            sources.open_generation_custody_existing(&namespace),
            Err(NamespaceKeystoreError::Unopenable {
                source: KeystoreError::GenerationStateMissing,
                ..
            })
        ));
        assert_eq!(generation_custody_tree(d.dir.path()), before);
        assert!(!namespace.spaces_keystore().exists());
        assert_eq!(root.identity(), generation_custody_identity(&namespace));
    }

    #[test]
    fn generation_custody_missing_replica_and_existing_init_target_do_not_restore_it() {
        let d = Deployment::new();
        let sources = d.sources();
        let namespace = d.namespace("shard", NamespaceId::from(1));
        let mut owner =
            LocalCustody::new(sources.initialize_generation_custody(&namespace).unwrap());
        generation_custody_mint(&mut owner, generation_custody_identity(&namespace));
        drop(owner);
        let before = generation_custody_tree(d.dir.path());
        assert!(matches!(
            sources.initialize_generation_custody(&namespace),
            Err(NamespaceKeystoreError::Unopenable {
                source: KeystoreError::GenerationStateExists,
                ..
            })
        ));
        assert_eq!(generation_custody_tree(d.dir.path()), before);
        let replica = sources
            .replica_root
            .join(namespace.uuid().to_string())
            .join(SPACES_REPLICA_DIR);
        std::fs::rename(&replica, d.dir.path().join("retained-owned-replica")).unwrap();
        let before = generation_custody_tree(d.dir.path());
        assert!(matches!(
            sources.open_generation_custody_existing(&namespace),
            Err(NamespaceKeystoreError::ReplicaLost {
                replica: CustodyReplica::Spaces,
                ..
            })
        ));
        assert!(matches!(
            sources.initialize_generation_custody(&namespace),
            Err(NamespaceKeystoreError::Unopenable {
                source: KeystoreError::GenerationStateExists,
                ..
            })
        ));
        assert!(!replica.exists());
        assert_eq!(generation_custody_tree(d.dir.path()), before);
    }

    #[test]
    fn generation_custody_tampered_store_refuses_without_overwrite_or_creation() {
        let d = Deployment::new();
        let sources = d.sources();
        let namespace = d.namespace("shard", NamespaceId::from(1));
        let mut owner =
            LocalCustody::new(sources.initialize_generation_custody(&namespace).unwrap());
        generation_custody_mint(&mut owner, generation_custody_identity(&namespace));
        drop(owner);
        std::fs::write(namespace.spaces_keystore(), [0_u8]).unwrap();
        let before = generation_custody_tree(d.dir.path());
        assert!(matches!(
            sources.open_generation_custody_existing(&namespace),
            Err(NamespaceKeystoreError::Unopenable { .. })
        ));
        assert!(matches!(
            sources.initialize_generation_custody(&namespace),
            Err(NamespaceKeystoreError::Unopenable {
                source: KeystoreError::GenerationStateExists,
                ..
            })
        ));
        assert_eq!(generation_custody_tree(d.dir.path()), before);
    }

    #[test]
    fn generation_custody_reopen_uses_acquired_ring_without_recreating_kek_or_seed() {
        let d = Deployment::new();
        let sources = d.sources();
        let namespace = d.namespace("shard", NamespaceId::from(1));
        let mut owner =
            LocalCustody::new(sources.initialize_generation_custody(&namespace).unwrap());
        let root = generation_custody_mint(&mut owner, generation_custody_identity(&namespace));
        drop(owner);
        let kek_path = d.data_dir().join(brain_crypto::KEK_FILE_NAME);
        let seed_path = sources.seed_dir.join(SIGNING_SEED_FILE);
        std::fs::rename(&kek_path, d.dir.path().join("retained-owned-kek")).unwrap();
        std::fs::rename(&seed_path, d.dir.path().join("retained-owned-seed")).unwrap();
        let before = generation_custody_tree(d.dir.path());
        let mut reopened = LocalCustody::new(
            sources
                .open_generation_custody_existing(&namespace)
                .unwrap(),
        );
        generation_custody_live(&mut reopened, &root);
        assert!(!kek_path.exists());
        assert!(!seed_path.exists());
        assert_eq!(generation_custody_tree(d.dir.path()), before);
    }

    #[test]
    fn generation_custody_file_replica_existing_opener_validates_without_mkdir() {
        let d = Deployment::new();
        let directory = d.dir.path().join("existing-log");
        FileReplica::new(&directory).unwrap();
        let regular = d.dir.path().join("regular-file");
        std::fs::write(&regular, b"owned fixture").unwrap();
        let missing = d.dir.path().join("missing-parent").join("log");
        let before = generation_custody_tree(d.dir.path());
        assert_eq!(
            FileReplica::open_existing(&directory)
                .unwrap()
                .head_seq()
                .unwrap(),
            0
        );
        assert!(matches!(
            FileReplica::open_existing(&regular),
            Err(ReplicaError::Unavailable { .. })
        ));
        assert!(matches!(
            FileReplica::open_existing(&missing),
            Err(ReplicaError::Missing { .. })
        ));
        assert_eq!(generation_custody_tree(d.dir.path()), before);
        #[cfg(unix)]
        {
            let link = d.dir.path().join("linked-log");
            std::os::unix::fs::symlink(&directory, &link).unwrap();
            let before = generation_custody_tree(d.dir.path());
            assert!(matches!(
                FileReplica::open_existing(&link),
                Err(ReplicaError::Unavailable { .. })
            ));
            assert_eq!(generation_custody_tree(d.dir.path()), before);
        }
    }

    fn scope() -> RowScope {
        RowScope::from_bytes(NS.raw(), [0xAB; 16])
    }

    fn mention(subject: SubjectId, memory: u128, at: u64, spelling: &str) -> MentionWrite {
        MentionWrite::named(
            subject,
            SessionId::DEFAULT,
            MemoryId::from_raw(memory),
            at,
            spelling,
        )
    }

    /// The capability this module exists to supply: a store that comes out of
    /// the factory holds both halves of the key tree, and a name written
    /// through it comes back.
    ///
    /// Both assertions matter. The first is the one `~290` failures were
    /// about — `entity_keys()` answering `NoSpaceKey` and `space_keys()`
    /// answering `NoKeyMaterial` for every write on every path. The second is
    /// what proves the keys are real rather than present: the spelling is
    /// sealed under a subject data key wrapped under this namespace's own
    /// scope key, and reading it back exercises the MAC, the wrap and the
    /// AEAD binding end to end.
    #[test]
    fn a_store_from_the_factory_holds_both_key_sources_and_round_trips_a_name() {
        let d = Deployment::new();
        let store = d.store(Arc::new(d.sources()));

        assert!(
            store.entity_keys().is_ok(),
            "the entity graph's key source is attached when the store is opened"
        );
        let (ns_name, space_name) = brain_metadata::registry::keys::keystore_names(scope());
        assert!(
            store
                .space_keys()
                .mint_space_key(&ns_name, &space_name)
                .expect("a real keystore mints"),
            "space provisioning mints this space's key; nothing in it works before that"
        );
        assert!(store.space_keys().holds_space_key(&ns_name, &space_name));

        let id = EntityId::new();
        {
            let wtxn = store.write_txn().expect("wtxn");
            entity_put(
                &wtxn,
                store.entity_keys().expect("key source"),
                scope(),
                id,
                EntityType::PERSON_ID,
                &mention(subject(), 1, NOW, "Priya Raman"),
            )
            .expect("an entity write lands");
            wtxn.commit().expect("commit");
        }

        let rtxn = store.read_txn().expect("rtxn");
        let rendered = entity_rendered_name(&rtxn, store.entity_keys().unwrap(), id)
            .expect("render")
            .expect("the entity is named");
        assert_eq!(rendered.canonical_name, "Priya Raman");
        // The mention cites a memory with no stored row, which a mention count never admits.
        assert_eq!(rendered.mention_count, 0);
    }

    /// A namespace's key material is INSIDE the namespace's own directory, at
    /// the address that names it.
    ///
    /// This is what makes a namespace one self-contained directory: its rows,
    /// its indexes and the keys those rows are sealed under are reachable from
    /// one place, and nothing about reaching them depends on what the tenant
    /// is called.
    ///
    /// The destruction log is deliberately the exception: the engine's only
    /// right on it is append, and a record there must not be removable by the
    /// party it is a proof against, so it stays on storage outside the
    /// namespace — keyed by the same address, so a rename cannot orphan it.
    #[test]
    fn a_namespaces_key_material_lives_inside_its_own_directory() {
        let d = Deployment::new();
        let sources = d.sources();
        let paths = d.namespace("shard", NamespaceId::from(1));

        sources.key_sources(&paths).expect("keys open");

        assert!(
            paths.entity_keystore().is_file(),
            "the entity key tree is a file inside the namespace's directory"
        );
        assert!(paths.entity_keystore().starts_with(paths.root()));
        assert!(paths.registry_spaces_keystore().starts_with(paths.root()));
        assert!(!paths.registry_spaces_keystore().exists());
        assert!(paths.spaces_keystore().starts_with(paths.root()));
        assert!(!paths.spaces_keystore().exists());

        let log = d
            .dir
            .path()
            .join("destruction-log")
            .join(paths.uuid().to_string());
        assert!(
            log.is_dir(),
            "the destruction log is addressed by the same uuid, outside the namespace"
        );
        assert!(!log.starts_with(paths.root()));
    }

    /// A scoped lookup through the namespace's OWN forwarder reaches that
    /// namespace's key source, and a foreign namespace's does not.
    ///
    /// `MintOnFirstWrite` is the handle a namespace store is given, and until
    /// it delegated this method the trait's refusing default stood: every
    /// scoped lookup answered as though the key material were gone, which is
    /// indistinguishable from an erased subject and reads as a cold cache.
    /// Asserted as the delegation — the digest matches the keystore-backed
    /// source's own and differs across key trees — because a handle that
    /// computed an unkeyed hash would also return bytes.
    #[test]
    fn a_scoped_digest_through_the_namespaces_own_forwarder_reaches_its_key_source() {
        let d = Deployment::new();
        let sources = d.sources();
        let here = sources
            .key_sources(&d.namespace("shard", NamespaceId::from(1)))
            .expect("first ns keys")
            .entity;
        let there = sources
            .key_sources(&d.namespace("shard", NamespaceId::from(2)))
            .expect("second ns keys")
            .entity;

        let aad = RowAad::new(
            NS.raw().to_string(),
            "row-7".to_string(),
            "brain:llm-cache-response:v1",
        );

        // No key yet: the digest refuses rather than minting one. A digest is
        // an address, not a seal.
        assert!(
            matches!(
                here.subject_keyed_digest(subject(), &aad, "brain:llm-cache-request:v1", b"ask"),
                Err(MentionKeyError::NoSubjectKey)
            ),
            "a digest must not mint the key it is asked to derive from",
        );

        // The subject's first seal mints it, which is the moment §9a names.
        here.seal_subject_payload(subject(), &aad, b"the memory's text")
            .expect("the first seal mints the subject's data key");

        let mine = here
            .subject_keyed_digest(subject(), &aad, "brain:llm-cache-request:v1", b"ask")
            .expect("the forwarder delegates to the keystore rather than refusing");

        // Stable under one key, so it is an index key at all.
        assert_eq!(
            mine,
            here.subject_keyed_digest(subject(), &aad, "brain:llm-cache-request:v1", b"ask")
                .expect("stable"),
        );
        // Separated by domain under the same key, so two users of one subject
        // key cannot probe each other's entries.
        assert_ne!(
            mine,
            here.subject_keyed_digest(subject(), &aad, "brain:dedup:v1", b"ask")
                .expect("another domain still computes"),
        );
        // Another subject under the same handle is another key.
        here.seal_subject_payload(other_subject(), &aad, b"someone else's text")
            .expect("mints the other subject too");
        assert_ne!(
            mine,
            here.subject_keyed_digest(other_subject(), &aad, "brain:llm-cache-request:v1", b"ask")
                .expect("computes"),
        );
        // A foreign namespace's source reaches its own key tree and not this
        // one: it holds no key for this subject at all, so it computes
        // nothing rather than computing a comparable digest.
        assert!(matches!(
            there.subject_keyed_digest(subject(), &aad, "brain:llm-cache-request:v1", b"ask"),
            Err(MentionKeyError::NoSubjectKey)
        ));
    }

    /// A name tag is comparable across every subject in the scope and across
    /// no two scopes — which is what makes it an index key at all, and what
    /// makes destroying a scope's key destroy its whole index.
    #[test]
    fn a_name_tag_is_stable_within_a_namespace_and_differs_across_two() {
        let d = Deployment::new();
        let sources = d.sources();
        let here = sources
            .key_sources(&d.namespace("shard", NamespaceId::from(1)))
            .expect("first ns keys")
            .entity;
        let there = sources
            .key_sources(&d.namespace("shard", NamespaceId::from(2)))
            .expect("second ns keys")
            .entity;

        let a = here.name_tag(EntityType::PERSON_ID, "priya raman").unwrap();
        assert_eq!(
            a,
            here.name_tag(EntityType::PERSON_ID, "priya raman").unwrap(),
            "two writes in one namespace compute one tag, or the uniqueness index is void"
        );
        assert_ne!(
            a,
            there
                .name_tag(EntityType::PERSON_ID, "priya raman")
                .unwrap(),
            "and no two namespaces share one"
        );
    }

    /// Resolving the same namespace twice hands back the same handles.
    ///
    /// Not an optimisation: two `Keystore` values over one state file would
    /// each save their own view of it, so the second mint would drop the
    /// first's key and orphan every payload under it.
    #[test]
    fn resolving_a_namespace_twice_returns_one_keystore_rather_than_two_writers() {
        let d = Deployment::new();
        let sources = d.sources();
        let paths = d.namespace("shard", NamespaceId::from(1));
        let first = sources.key_sources(&paths).expect("first");
        let second = sources.key_sources(&paths).expect("second");
        assert!(
            Arc::ptr_eq(&first.entity, &second.entity),
            "one keystore file, one handle"
        );
        assert!(Arc::ptr_eq(&first.space, &second.space));
    }

    /// A subject's data key is minted at its first seal, because nothing on
    /// the write path mints one — and a mention cannot be sealed without it.
    ///
    /// The predicate is deliberately not a mint: `holds_subject` is what
    /// erasure phase 1 turns off and what the entity sweep refuses to run
    /// while it is still true, so a probe that created the key it asked about
    /// would make that refusal meaningless.
    #[test]
    fn a_subject_data_key_is_minted_at_its_first_seal_and_never_by_a_probe() {
        let d = Deployment::new();
        let sources = d.sources();
        let keys = sources
            .key_sources(&d.namespace("shard", NamespaceId::from(1)))
            .expect("keys")
            .entity;

        assert!(
            !keys.holds_subject(subject()),
            "an unseen subject has no key, and asking must not give it one"
        );
        let aad = MentionAad::stable(
            scope(),
            EntityId::new(),
            Some(subject()),
            NOW,
            MentionSequence::FIRST,
        );
        let sealed = keys
            .seal_mention(Some(subject()), &aad, b"payload")
            .expect("the first seal mints the key it needs");
        assert!(keys.holds_subject(subject()));
        assert_eq!(
            keys.open_mention(Some(subject()), &aad, &sealed)
                .unwrap()
                .as_slice(),
            b"payload",
        );
        assert!(
            !keys.holds_subject(other_subject()),
            "and it minted exactly the one subject that wrote"
        );
    }

    /// The space-level payload key is minted at the space's **first
    /// unattributed write**, and never by a probe.
    ///
    /// §3c decides that a memory naming no subject seals under a
    /// space-level payload key, a sibling of the subject data key. Nothing
    /// on the write path mints one — `touch_on_write` provisions the space
    /// and the registry row, not this slot — so this layer does it at the
    /// first moment the key tree is asked for a payload key that belongs to
    /// no subject. Without it every delegated `ENCODE`, which is every
    /// HOSTED write, would refuse.
    ///
    /// The predicate is deliberately not a mint: a space purge destroys the
    /// space key this slot hangs off, and `holds_space_payload_key` is how a
    /// caller sees that, so a probe that minted would make the purge's cover
    /// unobservable.
    #[test]
    fn a_space_payload_key_is_minted_at_the_first_unattributed_write_and_never_by_a_probe() {
        use brain_metadata::RowAad;

        let d = Deployment::new();
        let sources = d.sources();
        let keys = sources
            .key_sources(&d.namespace("shard", NamespaceId::from(1)))
            .expect("keys")
            .entity;

        assert!(
            !keys.holds_space_payload_key(),
            "a space that has written nothing unattributed has no payload key, and asking \
             must not give it one"
        );

        let aad = RowAad::new(
            NS.raw().to_string(),
            "space:row-1".to_string(),
            "brain:memory-text:v1",
        );
        let sealed = keys
            .seal_space_payload(&aad, b"a delegated write's memory text")
            .expect("the first unattributed seal mints the key it needs");
        assert!(
            keys.holds_space_payload_key(),
            "and the mint happened at that seal"
        );
        assert_eq!(
            keys.open_space_payload(&aad, &sealed).unwrap().as_slice(),
            b"a delegated write's memory text",
        );
        assert!(
            !keys.holds_subject(subject()),
            "an unattributed write mints no SUBJECT key: there is no subject to name"
        );
    }

    /// §13a's four causes, and which two of them are deliberately one.
    ///
    /// **No key material** is a distinct, named refusal: `[keystore] dir`
    /// unset names that cause at startup, and a store opened without sources
    /// answers `NoSpaceKey` for the entity graph and `NoKeyMaterial` for
    /// space provisioning. A caller can branch on it.
    ///
    /// **A stale sealed format** is the other distinct one, and it already
    /// exists: `brain_metadata::storage_version::open_or_init_sealed_format`
    /// refuses a store whose stamp is not this build's, at open and before
    /// any row is read. It is not re-asserted here — it is that module's
    /// property — but it is the reason the two below are allowed to be one.
    ///
    /// **A wrong key** and **a tampered row** are both `Unreadable`, and that
    /// is not a gap. §9a: "the open failure is deliberately coarse *on
    /// purpose* (§9a, **I5**: a caller must not learn a wrong key from a
    /// tampered ciphertext from another tenant's secret)". §13a asks for a
    /// distinct branchable cause and gets one for the *absence* of key
    /// material; it does not get one for which of two wrong keys was
    /// presented, and asking for that would hand a prober an oracle.
    #[test]
    fn no_key_material_is_a_distinct_cause_while_a_wrong_key_and_a_tampered_row_are_one() {
        // (a) No key material, named at the one place that knows.
        let unconfigured = crate::config::KeystoreConfig::default();
        let err = open(&unconfigured, std::path::Path::new("/nonexistent"), None)
            .expect_err("a deployment with no keystore does not open one");
        assert!(matches!(err, KeystoreSourceError::NotConfigured));
        let message = err.to_string();
        assert!(
            message.contains("no key material") && message.contains("[keystore] dir"),
            "the refusal names the cause and the knob: {message}"
        );
        // And a keystore with nowhere to replicate a destruction to is a
        // configuration error, not a weaker mode.
        let d = Deployment::new();
        assert!(matches!(
            open(
                &crate::config::KeystoreConfig {
                    dir: Some(d.dir.path().join("keystore")),
                    replica_dir: None,
                    signing_seed: None,
                },
                &d.data_dir(),
                None,
            ),
            Err(KeystoreSourceError::NoReplica)
        ));

        let keyless =
            brain_metadata::MetadataDb::open(d.dir.path().join("keyless.redb")).expect("open");
        assert!(
            matches!(
                keyless.entity_keys(),
                Err(brain_metadata::EntityOpError::Key(
                    MentionKeyError::NoSpaceKey
                ))
            ),
            "the entity graph is refused, naming the absent key"
        );
        assert!(
            matches!(
                keyless.space_keys().mint_space_key("0", "ab"),
                Err(SpaceKeyError::NoKeyMaterial)
            ),
            "and so is every space provisioning"
        );

        // (b) A wrong key: sealed under one deployment's subject key, opened
        // under another's. Both hold a key for this subject; neither holds
        // the other's.
        let other = Deployment::new();
        let mine = d
            .sources()
            .key_sources(&d.namespace("shard", NamespaceId::from(1)))
            .expect("mine")
            .entity;
        let theirs = other
            .sources()
            .key_sources(&other.namespace("shard", NamespaceId::from(1)))
            .expect("theirs")
            .entity;
        let aad = MentionAad::stable(
            scope(),
            EntityId::new(),
            Some(subject()),
            NOW,
            MentionSequence::FIRST,
        );
        let sealed = mine
            .seal_mention(Some(subject()), &aad, b"Priya")
            .expect("seal");
        let _ = theirs
            .seal_mention(Some(subject()), &aad, b"someone else")
            .expect("seal");
        let wrong_key = theirs.open_mention(Some(subject()), &aad, &sealed);
        assert_eq!(wrong_key, Err(MentionKeyError::Unreadable));

        // (c) A tampered row: the right key, a flipped ciphertext byte.
        let mut tampered = sealed.clone();
        match &mut tampered {
            MentionSeal::Subject(s) | MentionSeal::Space(s) => s.ciphertext[0] ^= 0x01,
        }
        let tampered_row = mine.open_mention(Some(subject()), &aad, &tampered);
        assert_eq!(tampered_row, Err(MentionKeyError::Unreadable));

        assert_eq!(
            wrong_key, tampered_row,
            "deliberately one answer: distinguishing them would tell a prober \
             whether the key it guessed was the right one for a row it altered"
        );
    }

    /// One namespace's purge destroys that space's key and no other, and
    /// stops no other keystore from opening.
    ///
    /// A keystore opens only at its destruction log's anchored head and
    /// refuses when it is behind — that is the rollback rule. With one log per
    /// deployment, the first purge recorded by any keystore would leave every
    /// other keystore permanently behind a head it cannot reach, because the
    /// record names a key id those keystores do not hold. A single
    /// `SPACE_DELETE` would then stop every other namespace from activating,
    /// and stop the purged namespace's own entity keystore too.
    ///
    /// So each keystore has its own log. This is the test that says so: a
    /// purge in one namespace, then every other key source still opens from
    /// disk and still works — and the purged namespace's OTHER space keeps
    /// its key.
    #[test]
    fn a_purge_destroys_one_space_key_and_leaves_every_other_keystore_openable() {
        let d = Deployment::new();
        let first = Arc::new(d.sources());

        let purged = d.namespace("shard-a", NamespaceId::from(1));
        let bystander = d.namespace("shard-b", NamespaceId::from(1));
        let (purged_ns, purged_space) =
            brain_metadata::registry::keys::keystore_names(RowScope::from_bytes(11, [0xEE; 16]));
        let (sibling_ns, sibling_space) =
            brain_metadata::registry::keys::keystore_names(RowScope::from_bytes(11, [0xDD; 16]));
        let (by_ns, by_space) =
            brain_metadata::registry::keys::keystore_names(RowScope::from_bytes(12, [0xFF; 16]));

        // Both namespaces hold space keys, and both entity trees are live.
        let purged_keys = first.key_sources(&purged).expect("purged ns");
        let by_keys = first.key_sources(&bystander).expect("bystander ns");
        assert!(purged_keys
            .space
            .mint_space_key(&purged_ns, &purged_space)
            .unwrap());
        assert!(purged_keys
            .space
            .mint_space_key(&sibling_ns, &sibling_space)
            .unwrap());
        assert!(by_keys.space.mint_space_key(&by_ns, &by_space).unwrap());

        // A purge: the space key is destroyed, recorded and replicated.
        purged_keys
            .space
            .destroy_space_key(&purged_ns, &purged_space, 1_700_000_000_000)
            .expect("a purge records its destruction");
        assert!(!purged_keys.space.holds_space_key(&purged_ns, &purged_space));
        assert!(
            purged_keys
                .space
                .holds_space_key(&sibling_ns, &sibling_space),
            "a purge destroys the one space's key and no other in the namespace"
        );

        // Re-open the whole deployment from disk, as a restart does. Every
        // keystore has to open — the bystander's, and the purged namespace's
        // own entity tree, which shares neither a key nor a log with the space
        // key that died.
        let after = Arc::new(d.sources());
        let by_again = after
            .key_sources(&bystander)
            .expect("the bystander's keystore opens after another namespace's purge");
        assert!(
            by_again.space.holds_space_key(&by_ns, &by_space),
            "and still holds its own space key"
        );
        assert!(
            by_again
                .entity
                .name_tag(EntityType::PERSON_ID, "priya raman")
                .is_ok(),
            "and its entity graph still computes tags"
        );
        let purged_again = after
            .key_sources(&purged)
            .expect("the purged namespace's keystores open too");
        assert!(
            !purged_again
                .space
                .holds_space_key(&purged_ns, &purged_space),
            "the destroyed key stays destroyed across the reopen"
        );
        assert!(purged_again
            .space
            .holds_space_key(&sibling_ns, &sibling_space));
    }

    /// Two tenants whose shards interned them under the SAME `NamespaceId`
    /// share no key material at all.
    ///
    /// Every shard allocates namespace ids from its own registry starting at
    /// `1`, and one [`KeystoreKeySources`] serves every shard in the process,
    /// so an id names a different tenant on each of them. Each shard allocates
    /// its own addresses, so the two tenants are two directories and two key
    /// trees.
    ///
    /// Asserted on all three things one address would have shared: the
    /// name-tag MAC key, the entity scope's subject data keys, and the
    /// destruction-log chain an erasure writes into.
    #[test]
    fn two_tenants_holding_one_namespace_id_share_no_entity_key_material() {
        let d = Deployment::new();
        let sources = Arc::new(d.sources());

        let (acme_id, acme_store) = d.shard("shard-a", "acme", Arc::clone(&sources));
        let (globex_id, globex_store) = d.shard("shard-b", "globex", Arc::clone(&sources));
        assert_eq!(
            acme_id, globex_id,
            "two shards hand two tenants one id, which is the premise of this test",
        );
        let acme_catalog = brain_storage::NamespaceCatalog::reconcile(
            &d.dir.path().join("shard-a"),
            &[(acme_id.raw(), "acme".into())],
        )
        .expect("acme catalog");
        let globex_catalog = brain_storage::NamespaceCatalog::reconcile(
            &d.dir.path().join("shard-b"),
            &[(globex_id.raw(), "globex".into())],
        )
        .expect("globex catalog");
        let acme_paths = acme_catalog.lookup(acme_id).expect("acme address");
        let globex_paths = globex_catalog.lookup(globex_id).expect("globex address");
        assert_ne!(
            acme_paths.uuid(),
            globex_paths.uuid(),
            "one interned id, two addresses, because each shard allocates its own",
        );

        let acme = acme_store.entity_keys().expect("acme key source");
        let globex = globex_store.entity_keys().expect("globex key source");

        // The name-tag MAC key. A tag is the entity uniqueness index key, so
        // one shared tag key makes one tenant's index address the other's
        // rows.
        assert_ne!(
            acme.name_tag(EntityType::PERSON_ID, "priya raman").unwrap(),
            globex
                .name_tag(EntityType::PERSON_ID, "priya raman")
                .unwrap(),
            "two tenants must not compute one name tag for one name",
        );

        // The subject data key. A `SubjectId` is application-supplied, so two
        // tenants keying on one external identifier name the same subject;
        // what must not be the same is the key their mentions seal under.
        let acme_aad = MentionAad::stable(
            RowScope::from_bytes(acme_id.raw(), [0xAB; 16]),
            EntityId::new(),
            Some(subject()),
            NOW,
            MentionSequence::FIRST,
        );
        let sealed = acme
            .seal_mention(Some(subject()), &acme_aad, b"Priya Raman")
            .expect("acme's first seal mints its subject key");
        assert!(
            !globex.holds_subject(subject()),
            "the other tenant's key tree has never heard of this subject",
        );
        assert_eq!(
            globex.open_mention(Some(subject()), &acme_aad, &sealed),
            Err(MentionKeyError::NoSubjectKey),
            "one tenant's mention must not open under the other's key tree",
        );

        // The destruction-log chain. An erasure run for one tenant destroys
        // that tenant's subject key and records it in that tenant's own
        // chain; the other tenant's rows stay readable and its keystore still
        // opens from disk, which a shared chain would refuse.
        let globex_aad = MentionAad::stable(
            RowScope::from_bytes(globex_id.raw(), [0xCD; 16]),
            EntityId::new(),
            Some(subject()),
            NOW,
            MentionSequence::FIRST,
        );
        let globex_sealed = globex
            .seal_mention(Some(subject()), &globex_aad, b"Priya Raman")
            .expect("globex's first seal mints its own subject key");

        let signer = sources.signer().expect("signer");
        sources.key_sources(&acme_paths).expect("acme key sources");
        let acme_erasure = Arc::clone(&sources.opened.lock()[&acme_paths.uuid()].erasure);
        acme_erasure
            .destroy_subject(&signer, subject(), 1_700_000_000_000)
            .expect("the erasure records its destruction");

        assert_eq!(
            acme.open_mention(Some(subject()), &acme_aad, &sealed),
            Err(MentionKeyError::NoSubjectKey),
            "the erased tenant's own mention stops opening",
        );
        assert_eq!(
            globex
                .open_mention(Some(subject()), &globex_aad, &globex_sealed)
                .expect("the other tenant's mention still opens")
                .as_slice(),
            b"Priya Raman",
            "an erasure for one tenant must not reach another tenant's rows",
        );

        // From disk, as a restart does: a keystore opens only at its own
        // chain's head, so a chain carrying another tenant's destruction
        // would leave this one permanently unopenable.
        let after = d.sources();
        assert!(
            after
                .key_sources(&globex_paths)
                .expect("the other tenant's keystore opens after the erasure")
                .entity
                .holds_subject(subject()),
            "and still holds its own subject key",
        );
    }

    /// Renaming a tenant moves none of its key material.
    ///
    /// The address the key tree hangs under is allocated once and recorded in
    /// the shard catalog, so the name is a label. Before this it was the whole
    /// address: a rename handed the tenant an empty keystore, every name tag
    /// in it became incomputable and every mention unreadable.
    #[test]
    fn a_rename_leaves_a_namespaces_key_material_where_it_was() {
        let d = Deployment::new();
        let sources = d.sources();
        let shard_root = d.dir.path().join("shard");
        brain_storage::ensure_dirs(&shard_root).expect("shard dirs");
        let catalog =
            brain_storage::NamespaceCatalog::reconcile(&shard_root, &[(1, "acme".to_owned())])
                .expect("first catalog");
        let before = catalog.resolve(NamespaceId::from(1)).expect("address");
        let aad = MentionAad::stable(
            RowScope::from_bytes(1, [0xAB; 16]),
            EntityId::new(),
            Some(subject()),
            NOW,
            MentionSequence::FIRST,
        );
        let sealed = sources
            .key_sources(&before)
            .expect("keys")
            .entity
            .seal_mention(Some(subject()), &aad, b"Priya Raman")
            .expect("seal");

        let after = catalog
            .admit(NamespaceId::from(1), "acme-eu")
            .expect("rename");
        assert_eq!(before.uuid(), after.uuid(), "the address does not move");

        // From disk, as a restart after the rename does.
        let reopened = d.sources();
        assert_eq!(
            reopened
                .key_sources(&after)
                .expect("the renamed tenant's keystore opens")
                .entity
                .open_mention(Some(subject()), &aad, &sealed)
                .expect("and reads what it sealed before the rename")
                .as_slice(),
            b"Priya Raman",
        );
    }

    /// An entity whose every mention is unreadable is **unnamed**, and the
    /// difference from a row named the empty string is visible wherever a
    /// caller can act on it.
    ///
    /// This is the shape an erasure leaves behind: §9a phase 1 destroys the
    /// subject's data key, no mention opens, and the row stands with no name
    /// rather than with a blank one.
    #[test]
    fn an_entity_whose_mentions_do_not_open_reads_as_unnamed_not_as_an_empty_name() {
        let d = Deployment::new();
        let sources = Arc::new(d.sources());
        let store = d.store(Arc::clone(&sources));

        let id = EntityId::new();
        {
            let wtxn = store.write_txn().expect("wtxn");
            entity_put(
                &wtxn,
                store.entity_keys().expect("keys"),
                scope(),
                id,
                EntityType::PERSON_ID,
                &mention(subject(), 1, NOW, "Priya Raman"),
            )
            .expect("write");
            wtxn.commit().expect("commit");
        }

        // Another deployment's key source over the same rows: the same shape
        // an erased subject leaves, without reaching into the keystore to
        // destroy anything. The tag key differs too, so nothing here claims
        // to be an erasure — only to be a row whose mentions do not open.
        let blind = Deployment::new();
        let blind_keys = blind
            .sources()
            .key_sources(&blind.namespace("shard", NamespaceId::from(1)))
            .expect("keys")
            .entity;

        let rtxn = store.read_txn().expect("rtxn");
        assert!(
            entity_rendered_name(&rtxn, &*blind_keys, id)
                .expect("a row with no readable mention is not an error")
                .is_none(),
            "unnamed is None, and a caller that can act on the difference sees it"
        );
        // The row itself still resolves: it is unnamed, not absent. §9's
        // lifecycle collects it only once nothing readable cites it either.
        let rendered = entity_get(&rtxn, &*blind_keys, id)
            .expect("get")
            .expect("the identity row stands");
        assert_eq!(
            rendered.mention_count, 0,
            "zero readable mentions is how a renderer reports unnamed, and it is \
             distinguishable from one mention that spells the empty string — \
             which no write can produce, because a name must be non-empty"
        );
        assert!(
            entity_rendered_name(&rtxn, store.entity_keys().unwrap(), id)
                .expect("render")
                .is_some(),
            "and the key source that wrote it still reads the name"
        );
    }
}
