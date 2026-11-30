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
//! ## One keystore file per namespace, and one scope inside it
//!
//! Each namespace gets `<dir>/<shard id>/<namespace id>/` holding two keystore
//! files, each with its own destruction log under
//! `<replica_dir>/<shard id>/<namespace id>/` (`replica_for` carries why the
//! log is per keystore and not per deployment).
//!
//! **The shard is in the path because a namespace id is not unique without
//! it.** Each shard interns namespace ids from its own cursor, so the first
//! namespace on every shard is id 1. Keyed by the id alone, two tenants on two
//! shards opened one keystore file and held each other's space keys. A shard
//! reaches its keys only through [`KeystoreKeySources::for_shard`].
//!
//! - `spaces.keystore` — every space key in the namespace. Scope-taking, so
//!   the registry can mint a key for whichever space a write brings into
//!   being and a purge can destroy that one space's key and no other.
//! - `entity.keystore` — the entity graph's key tree, under the reserved
//!   scope [`ENTITY_KEY_SCOPE`].
//!
//! **The second file is a stated limit, not a design.**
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

use brain_core::{EntityTypeId, NamespaceId, ShardId};
use brain_crypto::{
    generate_data_key, FileReplica, KeyRing, Keystore, KeystoreError, LogError, LogSigner,
    LogVerifier, ReplicaError, SealedSecret, WriteOnceReplica as _, SIGNING_SEED_LEN,
};
use brain_metadata::entity::keys::KeystoreEntityKeys;
use brain_metadata::registry::keys::{SpaceKeyError, SpaceKeys};
use brain_metadata::tables::entity_mention::{
    MentionKeyError, NameTag, NameTagKey, RowAad, SubjectDataKeys, SubjectId, SubjectKeyState,
    SUBJECT_DIGEST_LEN,
};
use brain_metadata::EntityKeys;
use brain_planner::executor::context::{NamespaceKeyError, NamespaceKeySources, NamespaceKeys};
use parking_lot::{Mutex, RwLock};
use zeroize::Zeroizing;

/// The keystore scope the entity graph's key tree lives under, inside a
/// namespace's own keystore.
///
/// Deliberately not a 32-character hex string, which is how
/// [`brain_metadata::registry::keys::keystore_names`] renders a real space:
/// no space id can ever collide with it, so the entity tree and the space
/// keys cannot be confused for one another even though the key ids are
/// derived from the same two strings.
pub const ENTITY_KEY_SCOPE: &str = "entity-graph";

/// File holding every space key in one namespace.
const SPACES_KEYSTORE_FILE: &str = "spaces.keystore";
/// File holding the entity graph's key tree for one namespace.
const ENTITY_KEYSTORE_FILE: &str = "entity.keystore";
/// Replica subdirectory for one namespace's space-key destruction log.
const SPACES_REPLICA_DIR: &str = "spaces";
/// Replica subdirectory for one namespace's entity-key destruction log.
const ENTITY_REPLICA_DIR: &str = "entity";
/// Replica subdirectory used only to prove the replica root is usable at
/// startup. Reserved, so a namespace named `.probe` cannot collide with it —
/// a namespace's keystore name is a decimal id and can never be this.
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
/// Rendered into the `reason` of a
/// [`NamespaceKeyError`](brain_planner::executor::context::NamespaceKeyError),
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
/// Opened once at startup and shared by every shard; a shard resolves its
/// namespaces through [`Self::for_shard`]. A namespace's keys are opened once
/// per process and cached here as well as by the caller, because two
/// `Keystore` values over one state file would clobber each other's saves.
pub struct KeystoreKeySources {
    dir: PathBuf,
    kek: KekSource,
    seed: Zeroizing<[u8; SIGNING_SEED_LEN]>,
    verifier: LogVerifier,
    replica_root: PathBuf,
    opened: Mutex<BTreeMap<(ShardId, u32), OpenNamespace>>,
}

/// One shard's view of the deployment keystore: the [`NamespaceKeySources`] a
/// shard's namespace stores are handed.
///
/// Exists because a namespace id names a namespace only within its shard; see
/// the module doc.
pub struct ShardKeySources {
    sources: Arc<KeystoreKeySources>,
    shard: ShardId,
}

/// One namespace's two key sources, kept so a second resolution hands back
/// the same handles rather than a second writer onto the same files.
#[derive(Clone)]
struct OpenNamespace {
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
            .field("dir", &self.dir)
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
    let _ = kek.ring()?;

    Ok(KeystoreKeySources {
        dir,
        kek,
        seed,
        verifier,
        replica_root: replica_dir,
        opened: Mutex::new(BTreeMap::new()),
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
    /// The key sources `shard`'s namespace stores are given.
    #[must_use]
    pub fn for_shard(self: &Arc<Self>, shard: ShardId) -> Arc<ShardKeySources> {
        Arc::new(ShardKeySources {
            sources: Arc::clone(self),
            shard,
        })
    }

    /// The same entity key tree used by this namespace's row store.
    pub(crate) fn erasure_keys(
        &self,
        shard: ShardId,
        namespace: NamespaceId,
    ) -> Result<Arc<KeystoreEntityKeys<Arc<FileReplica>>>, NamespaceKeyError> {
        self.key_sources_in(shard, namespace)?;
        let opened = self.opened.lock();
        opened
            .get(&(shard, namespace.raw()))
            .map(|keys| Arc::clone(&keys.erasure))
            .ok_or_else(|| NamespaceKeyError::new(namespace, "namespace key tree is not open"))
    }

    /// The verifier a tenant checks this engine's destruction records and
    /// receipts against. Public by construction: it is the half of the
    /// signing key that is meant to travel.
    #[must_use]
    pub fn verifier(&self) -> LogVerifier {
        self.verifier
    }

    pub(crate) fn signer(&self) -> Result<LogSigner, LogError> {
        LogSigner::from_seed(self.seed.as_ref())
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
        shard: ShardId,
        namespace: &str,
        which: &str,
    ) -> Result<Arc<FileReplica>, NamespaceKeystoreError> {
        let path = self
            .replica_root
            .join(shard.to_string())
            .join(namespace)
            .join(which);
        FileReplica::new(&path)
            .map(Arc::new)
            .map_err(|source| NamespaceKeystoreError::Replica { path, source })
    }

    /// Build both halves for `namespace`, opening its two keystore files.
    fn open_namespace(
        &self,
        shard: ShardId,
        namespace: NamespaceId,
    ) -> Result<OpenNamespace, NamespaceKeystoreError> {
        let ns_name = namespace.raw().to_string();
        let dir = self.dir.join(shard.to_string()).join(&ns_name);
        std::fs::create_dir_all(&dir).map_err(|source| NamespaceKeystoreError::Directory {
            path: dir.clone(),
            source,
        })?;

        // The space half. Scope-taking, over one keystore holding every space
        // key in the namespace, because the registry mints a key for
        // whichever space a write brings into being and a purge destroys that
        // one space's key and no other.
        let spaces_path = dir.join(SPACES_KEYSTORE_FILE);
        let spaces = Keystore::open(
            &spaces_path,
            self.replica_for(shard, &ns_name, SPACES_REPLICA_DIR)?,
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
        let entity_path = dir.join(ENTITY_KEYSTORE_FILE);
        let entity_store = Keystore::open(
            &entity_path,
            self.replica_for(shard, &ns_name, ENTITY_REPLICA_DIR)?,
            self.verifier(),
        )
        .map_err(|source| NamespaceKeystoreError::Unopenable {
            path: entity_path,
            source,
        })?;
        let entity = Arc::new(KeystoreEntityKeys::new(
            entity_store,
            self.kek.ring()?,
            ns_name,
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
            erasure: Arc::clone(&entity),
            entity: Arc::new(MintOnFirstWrite { inner: entity }),
            space,
        })
    }
}

impl NamespaceKeySources for ShardKeySources {
    fn key_sources(&self, namespace: NamespaceId) -> Result<NamespaceKeys, NamespaceKeyError> {
        self.sources.key_sources_in(self.shard, namespace)
    }
}

impl KeystoreKeySources {
    /// The key sources for `namespace` as interned on `shard`.
    pub(crate) fn key_sources_in(
        &self,
        shard: ShardId,
        namespace: NamespaceId,
    ) -> Result<NamespaceKeys, NamespaceKeyError> {
        let mut opened = self.opened.lock();
        if let Some(found) = opened.get(&(shard, namespace.raw())) {
            return Ok(NamespaceKeys {
                entity: Arc::clone(&found.entity),
                space: Arc::clone(&found.space),
            });
        }
        let built = self.open_namespace(shard, namespace).map_err(|e| {
            // The caller caches the store keyless on an error, and the
            // refusal a writer then sees is a missing-key error that carries
            // none of this. So the cause is logged here, where it is known.
            tracing::error!(
                target: "brain_server::keys",
                namespace = namespace.raw(),
                error = %e,
                "this namespace's keystore could not be opened; its store refuses every entity \
                 write and every space provisioning",
            );
            NamespaceKeyError::new(namespace, e.to_string())
        })?;
        let keys = NamespaceKeys {
            entity: Arc::clone(&built.entity),
            space: Arc::clone(&built.space),
        };
        opened.insert((shard, namespace.raw()), built);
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
            // Not an error to be reported: a subject's first write is the
            // first time the key tree hears of it. A mint that refuses —
            // because the subject was erased, or the scope has no key —
            // leaves the seal below to answer `NoSubjectKey`, which is the
            // same answer either way and the one a caller may act on.
            if let Err(e) = self.inner.mint_subject(subject) {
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
    use brain_core::{EntityId, EntityType, MemoryId, SessionId};
    use brain_metadata::entity::ops::MentionWrite;
    use brain_metadata::tables::entity_mention::MentionAad;
    use brain_metadata::{entity_get, entity_put, entity_rendered_name, RowScope};
    use brain_planner::executor::context::NamespaceStores;

    const NS: NamespaceId = NamespaceId::SYSTEM;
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

        /// A namespace store opened through the factory, under this
        /// deployment's own shard root.
        fn store(
            &self,
            sources: Arc<KeystoreKeySources>,
        ) -> brain_planner::executor::context::SharedMetadataDb {
            let shard_root = self.dir.path().join("shard");
            std::fs::create_dir_all(&shard_root).expect("shard root");
            let metadata = Arc::new(
                brain_metadata::MetadataDb::open(shard_root.join("metadata.redb"))
                    .expect("shard store"),
            );
            NamespaceStores::new(metadata, shard_root)
                .with_key_sources(sources.for_shard(0))
                .space(NS, [0u8; 16])
                .expect("namespace store")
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
        assert_eq!(rendered.mention_count, 1);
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
        let here = sources.key_sources_in(0, NS).expect("ns 0 keys").entity;
        let there = sources
            .key_sources_in(0, NamespaceId::from(42))
            .expect("ns 42 keys")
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
        let here = sources.key_sources_in(0, NS).expect("ns 0 keys").entity;
        let there = sources
            .key_sources_in(0, NamespaceId::from(42))
            .expect("ns 42 keys")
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
        let first = sources.key_sources_in(0, NS).expect("first");
        let second = sources.key_sources_in(0, NS).expect("second");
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
        let keys = sources.key_sources_in(0, NS).expect("keys").entity;

        assert!(
            !keys.holds_subject(subject()),
            "an unseen subject has no key, and asking must not give it one"
        );
        let aad = MentionAad::new(
            scope(),
            EntityId::new(),
            subject(),
            MemoryId::from_raw(1),
            NOW,
        );
        let sealed = keys
            .seal_mention(subject(), &aad, b"payload")
            .expect("the first seal mints the key it needs");
        assert!(keys.holds_subject(subject()));
        assert_eq!(
            keys.open_mention(subject(), &aad, &sealed)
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
        let keys = sources.key_sources_in(0, NS).expect("keys").entity;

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
        let mine = d.sources().key_sources_in(0, NS).expect("mine").entity;
        let theirs = other
            .sources()
            .key_sources_in(0, NS)
            .expect("theirs")
            .entity;
        let aad = MentionAad::new(
            scope(),
            EntityId::new(),
            subject(),
            MemoryId::from_raw(1),
            NOW,
        );
        let sealed = mine.seal_mention(subject(), &aad, b"Priya").expect("seal");
        let _ = theirs
            .seal_mention(subject(), &aad, b"someone else")
            .expect("seal");
        let wrong_key = theirs.open_mention(subject(), &aad, &sealed);
        assert_eq!(wrong_key, Err(MentionKeyError::Unreadable));

        // (c) A tampered row: the right key, a flipped ciphertext byte.
        let mut tampered = sealed.clone();
        tampered.ciphertext[0] ^= 0x01;
        let tampered_row = mine.open_mention(subject(), &aad, &tampered);
        assert_eq!(tampered_row, Err(MentionKeyError::Unreadable));

        assert_eq!(
            wrong_key, tampered_row,
            "deliberately one answer: distinguishing them would tell a prober \
             whether the key it guessed was the right one for a row it altered"
        );
    }

    /// One namespace's purge does not stop any other keystore from opening.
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
    /// disk and still works.
    #[test]
    fn a_purge_in_one_namespace_leaves_every_other_keystore_openable() {
        let d = Deployment::new();
        let first = Arc::new(d.sources());

        let purged = NamespaceId::from(11);
        let bystander = NamespaceId::from(12);
        let (purged_ns, purged_space) = brain_metadata::registry::keys::keystore_names(
            RowScope::from_bytes(purged.raw(), [0xEE; 16]),
        );
        let (by_ns, by_space) = brain_metadata::registry::keys::keystore_names(
            RowScope::from_bytes(bystander.raw(), [0xFF; 16]),
        );

        // Both namespaces hold a space key, and both entity trees are live.
        let purged_keys = first.key_sources_in(0, purged).expect("purged ns");
        let by_keys = first.key_sources_in(0, bystander).expect("bystander ns");
        assert!(purged_keys
            .space
            .mint_space_key(&purged_ns, &purged_space)
            .unwrap());
        assert!(by_keys.space.mint_space_key(&by_ns, &by_space).unwrap());

        // A purge: the space key is destroyed, recorded and replicated.
        purged_keys
            .space
            .destroy_space_key(&purged_ns, &purged_space, 1_700_000_000_000)
            .expect("a purge records its destruction");
        assert!(!purged_keys.space.holds_space_key(&purged_ns, &purged_space));

        // Re-open the whole deployment from disk, as a restart does. Every
        // keystore has to open — the bystander's, and the purged namespace's
        // own entity tree, which shares neither a key nor a log with the space
        // key that died.
        let after = Arc::new(d.sources());
        let by_again = after
            .key_sources_in(0, bystander)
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
            .key_sources_in(0, purged)
            .expect("the purged namespace's keystores open too");
        assert!(
            !purged_again
                .space
                .holds_space_key(&purged_ns, &purged_space),
            "the destroyed key stays destroyed across the reopen"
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
        let blind_keys = blind.sources().key_sources_in(0, NS).expect("keys").entity;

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

    /// Two shards each intern their first namespace as id 1, so the keystore
    /// must keep them apart by shard. Keyed by the id alone, shard 1's tenant
    /// opened shard 0's keystore file and held its space keys.
    #[test]
    fn the_same_namespace_id_on_two_shards_opens_two_keystores() {
        let d = Deployment::new();
        let sources = Arc::new(d.sources());
        let (ns_name, space_name) = brain_metadata::registry::keys::keystore_names(scope());

        let shard0 = sources.key_sources_in(0, NS).expect("shard 0 keys").space;
        shard0
            .mint_space_key(&ns_name, &space_name)
            .expect("shard 0 mints");
        let shard1 = sources.key_sources_in(1, NS).expect("shard 1 keys").space;

        assert!(shard0.holds_space_key(&ns_name, &space_name));
        assert!(
            !shard1.holds_space_key(&ns_name, &space_name),
            "a key minted on shard 0 is not visible to the same namespace id on shard 1"
        );
        assert!(d
            .cfg()
            .dir
            .unwrap()
            .join("0")
            .join(NS.raw().to_string())
            .is_dir());
        assert!(d
            .cfg()
            .dir
            .unwrap()
            .join("1")
            .join(NS.raw().to_string())
            .is_dir());
    }
}
