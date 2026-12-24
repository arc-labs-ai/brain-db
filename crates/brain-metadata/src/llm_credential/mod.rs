//! Tenant provider credential store.
//!
//! A tenant registers their own provider keys here: a chat key the extraction
//! and HyPE stages bill to, and an embedding key every write and every
//! semantic read bills to.
//!
//! # One store per namespace
//!
//! A namespace's credentials live in its own directory, beside its rows and
//! its key material, so a copy of that directory carries them and destroying
//! it destroys them. One namespace's store is never the file another
//! namespace opens.
//!
//! The key that seals them does not live there. It is one key for the
//! deployment, and a directory carrying both would be plaintext-equivalent:
//! an exported namespace's credential is ciphertext, and a deployment that
//! does not hold the sealing key cannot open it. Such a tenant registers
//! their provider key again.
//!
//! # One credential per purpose
//!
//! A scope holds one credential per [`CredentialPurpose`], so registering an
//! embedding key never displaces the chat key the same tenant's derivation
//! depends on. The purpose is also authenticated into the seal, so a chat row
//! cannot be opened as an embedding credential and signed into a request to an
//! embedding endpoint.
//!
//! # Writes land exactly, reads walk the ladder
//!
//! Registering a credential writes the scope it names and nothing else, so
//! putting a key on the namespace never silently replaces a team's own key.
//! Resolving walks narrowest-first — the caller's space, then the namespace
//! base — so a space without its own key uses the tenant's, and a space that
//! has one shadows the base for itself alone.
//!
//! The asymmetry is the same one schema declarations use: a write has to say
//! where it lands, because nearly every request names a space and inferring
//! the scope would turn every ordinary namespace-wide registration into a
//! per-space override.

use std::collections::{BTreeMap, HashMap};
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use brain_core::{CacheConsumer, CacheGrant, CacheRefusal, MemoryBudget};
use brain_crypto::{Binding, CryptoError, KeyRing};
use brain_storage::{NamespacePaths, NamespaceUuid};

use crate::CheckpointDurability;
use parking_lot::{Condvar, Mutex, RwLock};
use redb::{Database, ReadTransaction, ReadableDatabase, ReadableTable, WriteTransaction};
use zeroize::Zeroizing;

use crate::tables::llm_credential::{
    CredentialPurpose, LlmCredentialRow, ProviderKind, LLM_CREDENTIALS_TABLE,
};
use crate::tables::scope::{space_chain, DeclScope, SPACE_BASE};

/// Errors returned by the credential store.
#[derive(thiserror::Error, Debug)]
pub enum LlmCredentialError {
    #[error("opening llm-credential store at {path}: {source}")]
    Open {
        path: PathBuf,
        #[source]
        source: redb::DatabaseError,
    },

    #[error("transaction: {0}")]
    Transaction(#[from] redb::TransactionError),

    #[error("table: {0}")]
    Table(#[from] redb::TableError),

    #[error("storage: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("commit: {0}")]
    Commit(#[from] redb::CommitError),

    #[error("invalid stored credential purpose {0}")]
    InvalidPurpose(u8),

    /// The stored key could not be opened. A tenant cannot act on this; it
    /// means the key-encryption key that sealed the row is no longer loaded,
    /// which is an operator problem.
    ///
    /// Carries [`CryptoError`] unchanged, so the two causes it does separate
    /// stay separate at this boundary: [`CryptoError::UnknownKekId`] names a
    /// key-encryption key the ring does not hold, and
    /// [`CryptoError::OpenFailed`] means the row does not authenticate under
    /// the key it names. `OpenFailed` stays deliberately coarse — it covers
    /// wrong key material under a loaded id and a tampered ciphertext alike,
    /// and telling those apart would answer questions about data the caller
    /// is not entitled to.
    #[error("stored credential could not be opened: {0}")]
    Sealed(#[from] CryptoError),

    /// The namespace's directory could not be named. A caller that cannot be
    /// placed is refused: no credential is read from, or written to, a
    /// directory that is not that namespace's own.
    #[error("locating the namespace's credential store: {0}")]
    Directory(String),

    /// This shard holds no namespace by that name. Not a fault: a namespace
    /// lives on one shard, and every other shard answers this for it.
    #[error("this shard holds no namespace named `{0}`")]
    UnknownNamespace(String),

    #[error("a new API key is required to register or change the credential provider or Base URL")]
    BaseUrlKeyRequired,

    #[error("all credential store slots are busy; retry")]
    StoresBusy,

    #[error(transparent)]
    CacheBudget(#[from] CacheRefusal),
}

/// Standalone wrapper for the credential redb file.
///
/// Mirrors [`crate::api_keys::ApiKeyDb`]'s writer discipline: `&mut self` on
/// the write path enforces single-writer at compile time, and the auth and
/// derivation paths hold the store behind a lock for concurrent reads.
pub struct LlmCredentialDb {
    db: Database,
    path: PathBuf,
}

/// Prints where the store lives. The rows it holds are tenant key material,
/// so they are never part of its rendering.
impl std::fmt::Debug for LlmCredentialDb {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlmCredentialDb")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl LlmCredentialDb {
    /// Open (or create) the credential file with [`Self::CACHE_BYTES`] of page
    /// cache, materializing its table so every read path can open it without
    /// a missing-table fallback.
    ///
    /// # Errors
    /// [`LlmCredentialError`] when the file or typed credential table cannot be opened.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, LlmCredentialError> {
        Self::open_with_cache(path, Self::CACHE_BYTES, &CheckpointDurability::default())
    }

    /// Default page-cache limit for one namespace's credential file.
    pub const CACHE_BYTES: usize = 256 * 1024;

    /// Open (or create) the credential file with `cache_bytes` of page cache,
    /// on the same terms as [`Self::open`].
    ///
    /// # Errors
    /// As [`Self::open`].
    pub fn open_with_cache(
        path: impl AsRef<Path>,
        cache_bytes: usize,
        checkpoint: &CheckpointDurability,
    ) -> Result<Self, LlmCredentialError> {
        let path = path.as_ref().to_path_buf();
        let mut builder = Database::builder();
        builder.set_cache_size(cache_bytes);
        let db = checkpoint
            .open_store(&path, &builder, true, std::convert::identity)
            .map_err(|source| LlmCredentialError::Open {
                path: path.clone(),
                source,
            })?;
        let wtxn = db.begin_write()?;
        {
            let _ = wtxn.open_table(LLM_CREDENTIALS_TABLE)?;
        }
        wtxn.commit()?;

        Ok(Self { db, path })
    }

    /// Begin a read transaction. Many concurrent readers allowed.
    ///
    /// # Errors
    /// [`LlmCredentialError::Transaction`] when redb cannot start it.
    pub fn read_txn(&self) -> Result<ReadTransaction, LlmCredentialError> {
        Ok(self.db.begin_read()?)
    }

    /// Begin a write transaction.
    ///
    /// # Errors
    /// [`LlmCredentialError::Transaction`] when redb cannot start it.
    pub fn write_txn(&mut self) -> Result<WriteTransaction, LlmCredentialError> {
        Ok(self.db.begin_write()?)
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Everything a registration supplies about one key.
///
/// Three of the four are strings, and a call site that transposed `provider`
/// and `model` would seal cleanly and then fail every request made with the
/// credential, so they travel named rather than positional.
///
/// No `Debug`. This holds a plaintext provider key, and a derived `Debug` is
/// one tracing call away from putting it in a log line.
pub struct CredentialWrite<'a> {
    /// What the key may be spent on.
    pub purpose: CredentialPurpose,
    /// The wire dialect this endpoint speaks.
    pub kind: ProviderKind,
    /// The tenant's own label for this credential.
    pub provider: &'a str,
    /// Everything a request path is appended to.
    pub base_url: &'a str,
    /// The model the work runs on. For an embedding credential this comes
    /// from the deployment's embedding configuration, never from the tenant.
    pub model: &'a str,
    /// The plaintext key, sealed before the call that carries this returns.
    pub api_key: &'a str,
}

/// A resolved credential together with its opened provider key.
///
/// The key is in a wrapper that clears itself on drop, so it lives only as
/// long as the call that signs a provider request with it.
pub type OpenedCredential = (CredentialStatus, Zeroizing<Vec<u8>>);

/// The provider identity to match when changing only the chat model.
pub struct ChatModelUpdate<'a> {
    pub kind: ProviderKind,
    pub provider: &'a str,
    /// The canonical endpoint; it must equal the stored one.
    pub base_url: &'a str,
    pub model: &'a str,
}

/// What a tenant sees about their installed credential: enough to tell which
/// key is in place, never enough to use it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CredentialStatus {
    /// What this key may be spent on.
    pub purpose: CredentialPurpose,
    pub kind: ProviderKind,
    pub provider: String,
    pub base_url: String,
    pub model: String,
    pub fingerprint: String,
    pub created_at_unix_nanos: u64,
    /// The space this answer came from. [`SPACE_BASE`] means the credential is
    /// the namespace's, which is what a caller needs to know before deciding
    /// whether removing it would affect other spaces.
    pub space: [u8; 16],
}

impl CredentialStatus {
    fn from_row(row: &LlmCredentialRow, space: [u8; 16], purpose: CredentialPurpose) -> Self {
        Self {
            purpose,
            kind: row.kind,
            provider: row.provider.clone(),
            base_url: row.base_url.clone(),
            model: row.model.clone(),
            fingerprint: row.fingerprint.clone(),
            created_at_unix_nanos: row.created_at_unix_nanos,
            space,
        }
    }
}

/// Register (or replace) the credential for `purpose` at exactly `scope`.
///
/// The key is sealed against the scope's namespace, the provider and the
/// purpose, so the stored row cannot be moved to another tenant, another
/// provider or another purpose and still open.
///
/// # Errors
/// [`LlmCredentialError`] on a storage failure or if sealing fails.
pub fn llm_credential_put(
    wtxn: &WriteTransaction,
    ring: &KeyRing,
    scope: DeclScope<'_>,
    write: CredentialWrite<'_>,
    now_unix_nanos: u64,
) -> Result<CredentialStatus, LlmCredentialError> {
    let purpose = write.purpose;
    let sealed = ring.seal(
        write.api_key.as_bytes(),
        Binding::credential(scope.namespace(), write.provider, purpose.as_str()),
    )?;

    let row = LlmCredentialRow {
        kind: write.kind,
        provider: write.provider.to_string(),
        base_url: write.base_url.to_string(),
        model: write.model.to_string(),
        sealed,
        fingerprint: brain_crypto::fingerprint(write.api_key),
        created_at_unix_nanos: now_unix_nanos,
    };

    {
        let mut t = wtxn.open_table(LLM_CREDENTIALS_TABLE)?;
        t.insert(
            &(scope.namespace(), scope.space_id(), purpose.as_u8()),
            &row,
        )?;
    }

    Ok(CredentialStatus::from_row(&row, scope.space_id(), purpose))
}

/// What is installed at exactly `scope`, without walking the ladder.
///
/// This is the shape a "remove my key" or "which scope owns this" question
/// needs: a space must be able to tell its own credential from the one it
/// merely inherits.
///
/// # Errors
/// [`LlmCredentialError`] on a storage failure.
pub fn llm_credential_get_exact(
    rtxn: &ReadTransaction,
    scope: DeclScope<'_>,
    purpose: CredentialPurpose,
) -> Result<Option<CredentialStatus>, LlmCredentialError> {
    let t = rtxn.open_table(LLM_CREDENTIALS_TABLE)?;
    let status = t
        .get(&(scope.namespace(), scope.space_id(), purpose.as_u8()))?
        .map(|v| CredentialStatus::from_row(&v.value(), scope.space_id(), purpose));
    Ok(status)
}

/// The credential a caller in `space` resolves, walking narrowest-first.
///
/// # Errors
/// [`LlmCredentialError`] on a storage failure.
pub fn llm_credential_resolve(
    rtxn: &ReadTransaction,
    namespace: &str,
    space: [u8; 16],
    purpose: CredentialPurpose,
) -> Result<Option<CredentialStatus>, LlmCredentialError> {
    let t = rtxn.open_table(LLM_CREDENTIALS_TABLE)?;
    for sp in space_chain(space) {
        if let Some(v) = t.get(&(namespace, sp, purpose.as_u8()))? {
            return Ok(Some(CredentialStatus::from_row(&v.value(), sp, purpose)));
        }
    }
    Ok(None)
}

/// Resolve and open the credential a caller in `space` should use.
///
/// The plaintext comes back in a wrapper that clears itself on drop, so the
/// key lives only as long as the call that signs a provider request with it.
///
/// # Errors
/// [`LlmCredentialError::Sealed`] when the sealing key is no longer loaded;
/// [`LlmCredentialError`] on a storage failure.
pub fn llm_credential_open(
    rtxn: &ReadTransaction,
    ring: &KeyRing,
    namespace: &str,
    space: [u8; 16],
    purpose: CredentialPurpose,
) -> Result<Option<OpenedCredential>, LlmCredentialError> {
    let t = rtxn.open_table(LLM_CREDENTIALS_TABLE)?;
    for sp in space_chain(space) {
        if let Some(v) = t.get(&(namespace, sp, purpose.as_u8()))? {
            let row = v.value();
            let key = ring.open(
                &row.sealed,
                Binding::credential(namespace, &row.provider, purpose.as_str()),
            )?;
            return Ok(Some((CredentialStatus::from_row(&row, sp, purpose), key)));
        }
    }
    Ok(None)
}

/// Remove the credential at exactly `scope`.
///
/// Reports whether a row existed rather than always succeeding, so a caller
/// revoking a key during an incident can tell "revoked" from "there was
/// nothing there".
///
/// # Errors
/// [`LlmCredentialError`] on a storage failure.
pub fn llm_credential_delete(
    wtxn: &WriteTransaction,
    scope: DeclScope<'_>,
    purpose: CredentialPurpose,
) -> Result<bool, LlmCredentialError> {
    let mut t = wtxn.open_table(LLM_CREDENTIALS_TABLE)?;
    let existed = t
        .remove(&(scope.namespace(), scope.space_id(), purpose.as_u8()))?
        .is_some();
    Ok(existed)
}

/// Every credential `namespace` owns, for every scope and every purpose.
/// The namespace base is reported as [`SPACE_BASE`].
///
/// # Errors
/// [`LlmCredentialError`] on a storage failure or invalid stored purpose.
pub fn llm_credential_list(
    rtxn: &ReadTransaction,
    namespace: &str,
) -> Result<Vec<CredentialStatus>, LlmCredentialError> {
    let t = rtxn.open_table(LLM_CREDENTIALS_TABLE)?;
    let mut out = Vec::new();
    for entry in t.range((namespace, SPACE_BASE, u8::MIN)..=(namespace, [0xffu8; 16], u8::MAX))? {
        let (k, v) = entry?;
        let (ns, sp, raw_purpose) = k.value();
        if ns != namespace {
            break;
        }
        let purpose = CredentialPurpose::from_u8(raw_purpose)
            .ok_or(LlmCredentialError::InvalidPurpose(raw_purpose))?;
        out.push(CredentialStatus::from_row(&v.value(), sp, purpose));
    }
    Ok(out)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_crypto::generate_kek;

    const NS: &str = "acme";
    const OTHER_NS: &str = "globex";
    const TEAM: [u8; 16] = [7u8; 16];
    const OTHER_TEAM: [u8; 16] = [9u8; 16];
    const NOW: u64 = 1_700_000_000_000_000_000;
    const CHAT: CredentialPurpose = CredentialPurpose::Chat;
    const EMBEDDING: CredentialPurpose = CredentialPurpose::Embedding;

    /// The credential store's page cache is the one redb enforces: a cache
    /// far below the workload evicts, the same workload at redb's default
    /// does not, and `open` runs with [`LlmCredentialDb::CACHE_BYTES`].
    #[test]
    fn the_configured_cache_is_the_one_redb_enforces() {
        use crate::page_cache::eviction_probe;
        const TINY: usize = 64 * 1024;
        const WORKLOAD: u64 = 2 * 1024 * 1024;
        const { assert!(LlmCredentialDb::CACHE_BYTES < 1024 * 1024 * 1024) };
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            eviction_probe::control_evictions(&dir.path().join("control.redb"), WORKLOAD),
            0
        );
        let tiny = LlmCredentialDb::open_with_cache(
            dir.path().join("tiny.redb"),
            TINY,
            &CheckpointDurability::default(),
        )
        .expect("open");
        assert!(eviction_probe::evictions_after_writing(&tiny.db, WORKLOAD) > 0);
        let documented =
            LlmCredentialDb::open(dir.path().join("llm_credentials.redb")).expect("open");
        assert!(
            eviction_probe::evictions_after_writing(
                &documented.db,
                8 * LlmCredentialDb::CACHE_BYTES as u64
            ) > 0
        );
    }

    struct Fixture {
        db: LlmCredentialDb,
        ring: KeyRing,
        _dir: tempfile::TempDir,
    }

    impl Fixture {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let db = LlmCredentialDb::open(dir.path().join("llm_credentials.redb")).unwrap();
            let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
            Self {
                db,
                ring,
                _dir: dir,
            }
        }

        fn put_for(
            &mut self,
            scope: DeclScope<'_>,
            purpose: CredentialPurpose,
            provider: &str,
            model: &str,
            key: &str,
        ) {
            let base_url = format!("https://{provider}.example/v1");
            let wtxn = self.db.write_txn().unwrap();
            llm_credential_put(
                &wtxn,
                &self.ring,
                scope,
                CredentialWrite {
                    purpose,
                    kind: ProviderKind::from_wire_name(provider).unwrap_or(ProviderKind::OpenAi),
                    provider,
                    base_url: &base_url,
                    model,
                    api_key: key,
                },
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        fn put(&mut self, scope: DeclScope<'_>, provider: &str, model: &str, key: &str) {
            self.put_for(scope, CHAT, provider, model, key);
        }

        fn resolve_for(
            &self,
            namespace: &str,
            space: [u8; 16],
            purpose: CredentialPurpose,
        ) -> Option<CredentialStatus> {
            let rtxn = self.db.read_txn().unwrap();
            llm_credential_resolve(&rtxn, namespace, space, purpose).unwrap()
        }

        fn resolve(&self, namespace: &str, space: [u8; 16]) -> Option<CredentialStatus> {
            self.resolve_for(namespace, space, CHAT)
        }

        fn exact(&self, scope: DeclScope<'_>) -> Option<CredentialStatus> {
            let rtxn = self.db.read_txn().unwrap();
            llm_credential_get_exact(&rtxn, scope, CHAT).unwrap()
        }

        fn open_for(
            &self,
            namespace: &str,
            space: [u8; 16],
            purpose: CredentialPurpose,
        ) -> Option<String> {
            let rtxn = self.db.read_txn().unwrap();
            llm_credential_open(&rtxn, &self.ring, namespace, space, purpose)
                .unwrap()
                .map(|(_, key)| String::from_utf8(key.to_vec()).unwrap())
        }

        fn open(&self, namespace: &str, space: [u8; 16]) -> Option<String> {
            self.open_for(namespace, space, CHAT)
        }

        fn delete(&mut self, scope: DeclScope<'_>) -> bool {
            let wtxn = self.db.write_txn().unwrap();
            let removed = llm_credential_delete(&wtxn, scope, CHAT).unwrap();
            wtxn.commit().unwrap();
            removed
        }
    }

    #[test]
    fn a_namespace_with_no_credential_resolves_to_nothing() {
        let f = Fixture::new();
        assert!(f.resolve(NS, SPACE_BASE).is_none());
        assert!(f.resolve(NS, TEAM).is_none());
    }

    #[test]
    fn a_registered_key_comes_back_usable() {
        let mut f = Fixture::new();
        f.put(
            DeclScope::base(NS),
            "openai",
            "gpt-4.1-mini",
            "sk-live-acme",
        );

        let status = f.resolve(NS, SPACE_BASE).unwrap();
        assert_eq!(status.provider, "openai");
        assert_eq!(status.model, "gpt-4.1-mini");
        assert_eq!(status.space, SPACE_BASE);
        assert_eq!(f.open(NS, SPACE_BASE).unwrap(), "sk-live-acme");
    }

    #[test]
    fn a_space_with_no_key_of_its_own_uses_the_namespaces() {
        let mut f = Fixture::new();
        f.put(DeclScope::base(NS), "openai", "gpt-4.1-mini", "sk-tenant");

        let status = f.resolve(NS, TEAM).unwrap();
        assert_eq!(
            status.space, SPACE_BASE,
            "the answer must name the scope it came from"
        );
        assert_eq!(f.open(NS, TEAM).unwrap(), "sk-tenant");
    }

    #[test]
    fn a_spaces_own_key_shadows_the_namespaces_for_that_space_alone() {
        let mut f = Fixture::new();
        f.put(DeclScope::base(NS), "openai", "gpt-4.1-mini", "sk-tenant");
        f.put(
            DeclScope::space(NS, TEAM),
            "anthropic",
            "claude-haiku-4-5",
            "sk-team",
        );

        let team = f.resolve(NS, TEAM).unwrap();
        assert_eq!(team.provider, "anthropic");
        assert_eq!(team.space, TEAM);
        assert_eq!(f.open(NS, TEAM).unwrap(), "sk-team");

        let sibling = f.resolve(NS, OTHER_TEAM).unwrap();
        assert_eq!(
            sibling.provider, "openai",
            "a sibling space must not see another space's key"
        );
        assert_eq!(f.open(NS, OTHER_TEAM).unwrap(), "sk-tenant");
        assert_eq!(f.open(NS, SPACE_BASE).unwrap(), "sk-tenant");
    }

    #[test]
    fn a_write_lands_only_where_it_names() {
        let mut f = Fixture::new();
        f.put(DeclScope::base(NS), "openai", "gpt-4.1-mini", "sk-tenant");
        f.put(DeclScope::space(NS, TEAM), "openai", "gpt-4.1", "sk-team");

        assert_eq!(
            f.exact(DeclScope::base(NS)).unwrap().model,
            "gpt-4.1-mini",
            "registering a space key must not overwrite the namespace's"
        );
        assert_eq!(
            f.exact(DeclScope::space(NS, TEAM)).unwrap().model,
            "gpt-4.1"
        );
    }

    #[test]
    fn an_exact_read_tells_an_owned_key_from_an_inherited_one() {
        let mut f = Fixture::new();
        f.put(DeclScope::base(NS), "openai", "gpt-4.1-mini", "sk-tenant");

        assert!(
            f.exact(DeclScope::space(NS, TEAM)).is_none(),
            "a space that only inherits owns nothing to remove"
        );
        assert!(f.resolve(NS, TEAM).is_some());
    }

    #[test]
    fn registering_again_replaces_the_key_in_place() {
        let mut f = Fixture::new();
        f.put(DeclScope::base(NS), "openai", "gpt-4.1-mini", "sk-first");
        f.put(DeclScope::base(NS), "openai", "gpt-4.1", "sk-second");

        assert_eq!(f.open(NS, SPACE_BASE).unwrap(), "sk-second");
        assert_eq!(f.exact(DeclScope::base(NS)).unwrap().model, "gpt-4.1");
    }

    #[test]
    fn removing_a_spaces_key_leaves_the_namespace_standing() {
        let mut f = Fixture::new();
        f.put(DeclScope::base(NS), "openai", "gpt-4.1-mini", "sk-tenant");
        f.put(DeclScope::space(NS, TEAM), "openai", "gpt-4.1", "sk-team");

        assert!(f.delete(DeclScope::space(NS, TEAM)));
        assert_eq!(
            f.open(NS, TEAM).unwrap(),
            "sk-tenant",
            "the space falls back to the tenant key"
        );
    }

    #[test]
    fn removing_the_namespaces_key_leaves_a_spaces_own_standing() {
        let mut f = Fixture::new();
        f.put(DeclScope::base(NS), "openai", "gpt-4.1-mini", "sk-tenant");
        f.put(DeclScope::space(NS, TEAM), "openai", "gpt-4.1", "sk-team");

        assert!(f.delete(DeclScope::base(NS)));
        assert_eq!(f.open(NS, TEAM).unwrap(), "sk-team");
        assert!(
            f.resolve(NS, OTHER_TEAM).is_none(),
            "a space that only inherited now resolves nothing"
        );
    }

    #[test]
    fn a_delete_reports_whether_anything_was_revoked() {
        let mut f = Fixture::new();
        assert!(
            !f.delete(DeclScope::base(NS)),
            "nothing was there to revoke"
        );
        f.put(DeclScope::base(NS), "openai", "gpt-4.1-mini", "sk");
        assert!(f.delete(DeclScope::base(NS)));
        assert!(!f.delete(DeclScope::base(NS)));
    }

    #[test]
    fn one_tenants_key_is_invisible_to_another() {
        let mut f = Fixture::new();
        f.put(DeclScope::base(NS), "openai", "gpt-4.1-mini", "sk-acme");

        assert!(
            f.resolve(OTHER_NS, SPACE_BASE).is_none(),
            "a namespace resolves only its own credential"
        );
    }

    #[test]
    fn a_chat_key_and_an_embedding_key_coexist_at_one_scope() {
        let mut f = Fixture::new();
        f.put_for(
            DeclScope::base(NS),
            CHAT,
            "anthropic",
            "claude-haiku-4-5",
            "sk-chat",
        );
        f.put_for(
            DeclScope::base(NS),
            EMBEDDING,
            "house-openai",
            "text-embedding-3-small",
            "sk-embed",
        );

        assert_eq!(
            f.open_for(NS, SPACE_BASE, CHAT).unwrap(),
            "sk-chat",
            "registering an embedding key must not displace the chat key"
        );
        assert_eq!(f.open_for(NS, SPACE_BASE, EMBEDDING).unwrap(), "sk-embed");
        assert_eq!(
            f.resolve_for(NS, SPACE_BASE, CHAT).unwrap().model,
            "claude-haiku-4-5"
        );
        assert_eq!(
            f.resolve_for(NS, SPACE_BASE, EMBEDDING).unwrap().model,
            "text-embedding-3-small"
        );
    }

    #[test]
    fn registering_one_purpose_leaves_the_other_unresolvable() {
        let mut f = Fixture::new();
        f.put_for(
            DeclScope::base(NS),
            EMBEDDING,
            "house-openai",
            "text-embedding-3-small",
            "sk-embed",
        );

        assert!(
            f.resolve_for(NS, SPACE_BASE, CHAT).is_none(),
            "an embedding key is not a chat credential"
        );
    }

    #[test]
    fn a_credential_sealed_for_one_purpose_does_not_open_for_the_other() {
        // Row-level write access to the store: copy a chat row verbatim into
        // the same tenant's embedding slot. Opening it would send a key the
        // tenant registered for chat completion to an embedding endpoint.
        let mut f = Fixture::new();
        f.put_for(
            DeclScope::base(NS),
            CHAT,
            "openai",
            "gpt-4.1-mini",
            "sk-chat",
        );

        let chat_row = {
            let rtxn = f.db.read_txn().unwrap();
            let t = rtxn.open_table(LLM_CREDENTIALS_TABLE).unwrap();
            let guard = t.get(&(NS, SPACE_BASE, CHAT.as_u8())).unwrap().unwrap();
            guard.value()
        };
        {
            let wtxn = f.db.write_txn().unwrap();
            {
                let mut t = wtxn.open_table(LLM_CREDENTIALS_TABLE).unwrap();
                t.insert(&(NS, SPACE_BASE, EMBEDDING.as_u8()), &chat_row)
                    .unwrap();
            }
            wtxn.commit().unwrap();
        }

        let rtxn = f.db.read_txn().unwrap();
        assert!(
            llm_credential_open(&rtxn, &f.ring, NS, SPACE_BASE, EMBEDDING).is_err(),
            "a chat row must not open as an embedding credential"
        );
        assert!(
            llm_credential_open(&rtxn, &f.ring, NS, SPACE_BASE, CHAT).is_ok(),
            "the row still opens for the purpose it was sealed under"
        );
    }

    #[test]
    fn each_purpose_walks_its_own_ladder() {
        let mut f = Fixture::new();
        f.put_for(
            DeclScope::base(NS),
            CHAT,
            "openai",
            "gpt-4.1-mini",
            "sk-chat-ns",
        );
        f.put_for(
            DeclScope::base(NS),
            EMBEDDING,
            "house-openai",
            "text-embedding-3-small",
            "sk-embed-ns",
        );
        f.put_for(
            DeclScope::space(NS, TEAM),
            EMBEDDING,
            "team-openai",
            "text-embedding-3-small",
            "sk-embed-team",
        );

        let embed = f.resolve_for(NS, TEAM, EMBEDDING).unwrap();
        assert_eq!(embed.space, TEAM, "the space's own row wins");
        assert_eq!(f.open_for(NS, TEAM, EMBEDDING).unwrap(), "sk-embed-team");

        let chat = f.resolve_for(NS, TEAM, CHAT).unwrap();
        assert_eq!(
            chat.space, SPACE_BASE,
            "a space-scoped embedding key must not shadow the namespace's chat key"
        );
        assert_eq!(f.open_for(NS, TEAM, CHAT).unwrap(), "sk-chat-ns");
    }

    #[test]
    fn deleting_one_purpose_leaves_the_other_standing() {
        let mut f = Fixture::new();
        f.put_for(
            DeclScope::base(NS),
            CHAT,
            "openai",
            "gpt-4.1-mini",
            "sk-chat",
        );
        f.put_for(
            DeclScope::base(NS),
            EMBEDDING,
            "house-openai",
            "text-embedding-3-small",
            "sk-embed",
        );

        let wtxn = f.db.write_txn().unwrap();
        assert!(llm_credential_delete(&wtxn, DeclScope::base(NS), EMBEDDING).unwrap());
        wtxn.commit().unwrap();

        assert!(f.resolve_for(NS, SPACE_BASE, EMBEDDING).is_none());
        assert_eq!(f.open_for(NS, SPACE_BASE, CHAT).unwrap(), "sk-chat");
    }

    #[test]
    fn a_status_names_the_purpose_it_came_from() {
        let mut f = Fixture::new();
        f.put_for(
            DeclScope::base(NS),
            EMBEDDING,
            "house-openai",
            "text-embedding-3-small",
            "sk-embed",
        );
        assert_eq!(
            f.resolve_for(NS, SPACE_BASE, EMBEDDING).unwrap().purpose,
            EMBEDDING
        );
    }

    #[test]
    fn a_listing_reports_every_purpose_a_namespace_owns() {
        let mut f = Fixture::new();
        f.put_for(
            DeclScope::base(NS),
            CHAT,
            "openai",
            "gpt-4.1-mini",
            "sk-chat",
        );
        f.put_for(
            DeclScope::base(NS),
            EMBEDDING,
            "house-openai",
            "text-embedding-3-small",
            "sk-embed",
        );

        let rtxn = f.db.read_txn().unwrap();
        let listed = llm_credential_list(&rtxn, NS).unwrap();
        let mut purposes: Vec<_> = listed.iter().map(|c| c.purpose).collect();
        purposes.sort_unstable();
        assert_eq!(purposes, vec![CHAT, EMBEDDING]);
    }

    #[test]
    fn listing_refuses_an_invalid_stored_purpose() {
        let mut f = Fixture::new();
        f.put_for(
            DeclScope::base(NS),
            CHAT,
            "openai",
            "gpt-4.1-mini",
            "fixture",
        );
        let txn = f.db.write_txn().unwrap();
        {
            let mut table = txn.open_table(LLM_CREDENTIALS_TABLE).unwrap();
            let row = table
                .get((NS, SPACE_BASE, CHAT.as_u8()))
                .unwrap()
                .unwrap()
                .value();
            table.insert((NS, SPACE_BASE, u8::MAX), &row).unwrap();
        }
        txn.commit().unwrap();
        assert!(matches!(
            llm_credential_list(&f.db.read_txn().unwrap(), NS),
            Err(LlmCredentialError::InvalidPurpose(u8::MAX))
        ));
    }

    #[test]
    fn a_row_moved_between_tenants_fails_to_open_rather_than_leaking() {
        let mut f = Fixture::new();
        f.put(DeclScope::base(NS), "openai", "gpt-4.1-mini", "sk-acme");

        // Simulate row-level write access to the store: copy one tenant's
        // stored row verbatim into another tenant's slot.
        let stolen = {
            let rtxn = f.db.read_txn().unwrap();
            let t = rtxn.open_table(LLM_CREDENTIALS_TABLE).unwrap();
            let guard = t.get(&(NS, SPACE_BASE, CHAT.as_u8())).unwrap().unwrap();
            guard.value()
        };
        {
            let wtxn = f.db.write_txn().unwrap();
            {
                let mut t = wtxn.open_table(LLM_CREDENTIALS_TABLE).unwrap();
                t.insert(&(OTHER_NS, SPACE_BASE, CHAT.as_u8()), &stolen)
                    .unwrap();
            }
            wtxn.commit().unwrap();
        }

        let rtxn = f.db.read_txn().unwrap();
        assert!(
            llm_credential_open(&rtxn, &f.ring, OTHER_NS, SPACE_BASE, CHAT).is_err(),
            "the sealing binding must reject a replayed row"
        );
    }

    #[test]
    fn a_credential_survives_reopening_the_store() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("llm_credentials.redb");
        let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();

        {
            let mut db = LlmCredentialDb::open(&path).unwrap();
            let provider = "openai";
            let base_url = format!("https://{provider}.example/v1");
            let wtxn = db.write_txn().unwrap();
            llm_credential_put(
                &wtxn,
                &ring,
                DeclScope::base(NS),
                CredentialWrite {
                    purpose: CHAT,
                    kind: ProviderKind::from_wire_name(provider).unwrap_or(ProviderKind::OpenAi),
                    provider,
                    base_url: &base_url,
                    model: "gpt-4.1-mini",
                    api_key: "sk-durable",
                },
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let db = LlmCredentialDb::open(&path).unwrap();
        let rtxn = db.read_txn().unwrap();
        let (_, key) = llm_credential_open(&rtxn, &ring, NS, SPACE_BASE, CHAT)
            .unwrap()
            .unwrap();
        assert_eq!(key.as_slice(), b"sk-durable");
    }

    #[test]
    fn a_listing_shows_every_scope_that_owns_a_key_and_no_others() {
        let mut f = Fixture::new();
        f.put(DeclScope::base(NS), "openai", "gpt-4.1-mini", "sk-tenant");
        f.put(DeclScope::space(NS, TEAM), "openai", "gpt-4.1", "sk-team");
        f.put(DeclScope::base(OTHER_NS), "openai", "gpt-4.1", "sk-other");

        let rtxn = f.db.read_txn().unwrap();
        let rows = llm_credential_list(&rtxn, NS).unwrap();
        let mut spaces: Vec<_> = rows.iter().map(|r| r.space).collect();
        spaces.sort_unstable();
        assert_eq!(
            spaces,
            vec![SPACE_BASE, TEAM],
            "a listing is scoped to its own namespace"
        );
    }

    #[test]
    fn a_status_never_carries_the_key() {
        let mut f = Fixture::new();
        f.put(
            DeclScope::base(NS),
            "openai",
            "gpt-4.1-mini",
            "sk-super-secret-value",
        );
        let status = f.resolve(NS, SPACE_BASE).unwrap();
        let rendered = format!("{status:?}");
        assert!(!rendered.contains("super-secret"), "{rendered}");
        assert_eq!(status.fingerprint, "…alue");
    }

    /// A one-shard deployment holding two namespaces, each with a directory
    /// of its own.
    struct Deployment {
        dir: tempfile::TempDir,
        shard: Arc<crate::MetadataDb>,
        catalog: Arc<brain_storage::NamespaceCatalog>,
    }

    impl Deployment {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            brain_storage::ensure_dirs(dir.path()).unwrap();
            let shard =
                Arc::new(crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
            let wtxn = shard.write_txn().unwrap();
            let id = crate::namespace::namespace_intern_or_get(&wtxn, NS, NOW).unwrap();
            let other_id = crate::namespace::namespace_intern_or_get(&wtxn, OTHER_NS, NOW).unwrap();
            wtxn.commit().unwrap();
            let catalog = brain_storage::NamespaceCatalog::reconcile(
                dir.path(),
                &[(id.raw(), NS.into()), (other_id.raw(), OTHER_NS.into())],
            )
            .unwrap();
            Self {
                dir,
                shard,
                catalog,
            }
        }

        fn access(&self, ring: KeyRing) -> LlmCredentialAccess {
            LlmCredentialAccess::new(Arc::new(ring), Arc::new(self.dirs()))
        }

        fn shard_roots(&self) -> Vec<(PathBuf, Arc<CheckpointDurability>)> {
            vec![(
                self.dir.path().to_path_buf(),
                self.shard.checkpoint_durability().clone(),
            )]
        }

        fn dirs(&self) -> ShardNamespaceDirectory {
            ShardNamespaceDirectory::new(Arc::clone(&self.shard), Arc::clone(&self.catalog))
        }
    }

    #[test]
    fn credential_store_admission_serializes_first_access_only_within_one_namespace() {
        use std::sync::mpsc;
        use std::time::Duration;

        let deployment = Deployment::new();
        let access = deployment.access(KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap());
        let wait = Duration::from_secs(5);

        std::thread::scope(|scope| {
            let access = &access;
            let (opening_tx, opening_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel();
            let first = scope.spawn(move || {
                access
                    .store_for_with(NS, |paths, grant, checkpoint| {
                        opening_tx.send(()).unwrap();
                        release_rx.recv_timeout(wait * 3).unwrap();
                        ResidentCredentialStore::open(paths, grant, checkpoint)
                    })
                    .unwrap()
            });
            opening_rx.recv_timeout(wait).unwrap();

            let second =
                scope.spawn(move || access.store_for_with(NS, |_, _, _| panic!("duplicate open")));
            let (other_tx, other_rx) = mpsc::channel();
            let independent = scope.spawn(move || {
                other_tx
                    .send(access.resolve(OTHER_NS, SPACE_BASE, CredentialPurpose::Embedding))
                    .unwrap();
            });
            let other_result = other_rx.recv_timeout(wait);

            release_tx.send(()).unwrap();

            assert!(other_result.unwrap().unwrap().is_none());
            independent.join().unwrap();
            let first = first.join().unwrap();
            let second = second.join().unwrap().unwrap();
            assert!(std::ptr::eq(first.db(), second.db()));
            let read = second.db().read();
            let txn = read.read_txn().unwrap();
            assert!(
                llm_credential_resolve(&txn, NS, SPACE_BASE, CredentialPurpose::Embedding)
                    .unwrap()
                    .is_none()
            );
        });
    }

    #[test]
    fn credential_store_admission_failed_open_releases_slot_and_charge() {
        let deployment = Deployment::new();
        let (access, partition) = admission_access(&deployment, 1);
        let (paths, _) = deployment.dirs().paths_for(NS).unwrap();
        brain_storage::ensure_namespace_dirs_at(&paths).unwrap();
        let occupied = LlmCredentialDb::open(paths.llm_credentials_db()).unwrap();

        assert!(matches!(
            access.resolve(NS, SPACE_BASE, CredentialPurpose::Embedding),
            Err(LlmCredentialError::Open {
                source: redb::DatabaseError::DatabaseAlreadyOpen,
                ..
            })
        ));
        assert_eq!(partition.reserved_bytes(), 0);
        assert!(access.stores.registry.lock().slots.is_empty());
        drop(occupied);
        assert!(access
            .resolve(NS, SPACE_BASE, CredentialPurpose::Embedding)
            .unwrap()
            .is_none());
        assert_eq!(
            partition.reserved_bytes(),
            LlmCredentialDb::CACHE_BYTES as u64
        );
        let opened = access.store_for(NS).unwrap();
        let warm = access
            .store_for_with(NS, |_, _, _| panic!("warm lookup called the initializer"))
            .unwrap();
        assert!(std::ptr::eq(opened.db(), warm.db()));
    }

    fn admission_access(
        deployment: &Deployment,
        capacity: usize,
    ) -> (LlmCredentialAccess, MemoryBudget) {
        let cache = NonZeroUsize::new(LlmCredentialDb::CACHE_BYTES).unwrap();
        let partition = MemoryBudget::from_sensed(Some((cache.get() * capacity) as u64));
        let access = deployment
            .access(KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap())
            .with_admission(
                partition.clone(),
                cache,
                NonZeroUsize::new(capacity).unwrap(),
            );
        (access, partition)
    }

    #[test]
    fn credential_store_admission_evicts_idle_and_reopens_persisted_rows() {
        let deployment = Deployment::new();
        let (access, partition) = admission_access(&deployment, 1);
        access
            .put(DeclScope::base(NS), chat_key("fixture-key"), NOW)
            .unwrap();
        assert!(access
            .resolve(OTHER_NS, SPACE_BASE, CHAT)
            .unwrap()
            .is_none());
        assert_eq!(
            partition.reserved_bytes(),
            LlmCredentialDb::CACHE_BYTES as u64
        );
        assert!(access.resolve(NS, SPACE_BASE, CHAT).unwrap().is_some());
        assert!(access.delete(DeclScope::base(NS), CHAT).unwrap());
        drop(access);
        assert_eq!(partition.reserved_bytes(), 0);
    }

    #[test]
    fn credential_store_admission_refuses_when_every_slot_is_leased() {
        let deployment = Deployment::new();
        let (access, partition) = admission_access(&deployment, 1);
        let lease = access.store_for(NS).unwrap();

        assert!(matches!(
            access.put(DeclScope::base(OTHER_NS), chat_key("fixture-key"), NOW),
            Err(LlmCredentialError::StoresBusy)
        ));
        assert!(!deployment
            .dirs()
            .paths_for(OTHER_NS)
            .unwrap()
            .0
            .llm_credentials_db()
            .exists());
        assert_eq!(
            partition.reserved_bytes(),
            LlmCredentialDb::CACHE_BYTES as u64
        );
        drop(lease);
        assert!(access
            .resolve(OTHER_NS, SPACE_BASE, CHAT)
            .unwrap()
            .is_none());
    }

    fn chat_key(api_key: &str) -> CredentialWrite<'_> {
        CredentialWrite {
            purpose: CHAT,
            kind: ProviderKind::OpenAi,
            provider: "openai",
            base_url: "https://openai.example/v1",
            model: "gpt-4.1-mini",
            api_key,
        }
    }

    #[test]
    fn chat_model_update_keeps_the_exact_seal_and_other_row_fields() {
        let deployment = Deployment::new();
        let (access, _) = admission_access(&deployment, 1);
        let key = "synthetic-fixture-key";
        access.put(DeclScope::base(NS), chat_key(key), NOW).unwrap();
        let row = || {
            let store = access.store_for(NS).unwrap();
            let reader = store.db().read();
            let txn = reader.read_txn().unwrap();
            let table = txn.open_table(LLM_CREDENTIALS_TABLE).unwrap();
            let value = table.get(&(NS, SPACE_BASE, CHAT.as_u8())).unwrap().unwrap();
            value.value()
        };
        let before = row();
        let updated = access
            .update_chat_model(
                NS,
                ChatModelUpdate {
                    kind: ProviderKind::OpenAi,
                    provider: "openai",
                    base_url: "https://openai.example/v1",
                    model: "gpt-updated",
                },
            )
            .unwrap();
        assert_eq!(updated.model, "gpt-updated");
        assert_eq!(row(), before.with_model("gpt-updated"));
        let (_, opened) = access.open(NS, SPACE_BASE, CHAT).unwrap().unwrap();
        assert_eq!(opened.as_slice(), key.as_bytes());
    }

    #[test]
    fn chat_model_update_cannot_overwrite_a_concurrent_rotation() {
        let deployment = Deployment::new();
        let (access, _) = admission_access(&deployment, 1);
        access
            .put(DeclScope::base(NS), chat_key("old-fixture-key"), NOW)
            .unwrap();

        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let edit = scope.spawn(|| {
                barrier.wait();
                access.update_chat_model(
                    NS,
                    ChatModelUpdate {
                        kind: ProviderKind::OpenAi,
                        provider: "openai",
                        base_url: "https://openai.example/v1",
                        model: "gpt-edited",
                    },
                )
            });
            let mut rotate = chat_key("new-fixture-key");
            rotate.base_url = "https://new.example/v1";
            rotate.model = "gpt-rotated";
            barrier.wait();
            access.put(DeclScope::base(NS), rotate, NOW + 1).unwrap();
            assert!(matches!(
                edit.join().unwrap(),
                Ok(_) | Err(LlmCredentialError::BaseUrlKeyRequired)
            ));
        });

        let (status, opened) = access.open(NS, SPACE_BASE, CHAT).unwrap().unwrap();
        assert_eq!(status.base_url, "https://new.example/v1");
        assert_eq!(status.model, "gpt-rotated");
        assert_eq!(opened.as_slice(), b"new-fixture-key");
    }

    #[test]
    fn a_deployment_holding_no_credential_audits_clean() {
        let d = Deployment::new();
        let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        assert_eq!(audit_openable_in(&d.shard_roots(), &ring).unwrap(), (0, 0));
    }

    #[test]
    fn credentials_restored_without_their_sealing_key_audit_as_wholly_unopenable() {
        // The backup case: the namespace directories came back, the key file
        // did not, so Brain generated a fresh one. Every row is now
        // ciphertext nothing can open — and resolution reports that as
        // "unavailable", which admits writes. Without this audit the
        // deployment serves every write and fails derivation on all of them,
        // forever, in silence.
        let d = Deployment::new();
        {
            let original = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
            let access = d.access(original);
            access
                .put(DeclScope::base(NS), chat_key("sk-live"), NOW)
                .unwrap();
            access
                .put(DeclScope::base(OTHER_NS), chat_key("sk-live-2"), NOW)
                .unwrap();
        }

        let regenerated = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        assert_eq!(
            audit_openable_in(&d.shard_roots(), &regenerated).unwrap(),
            (2, 0),
            "two rows present, none openable — the signal a boot must refuse on"
        );
    }

    #[test]
    fn credentials_with_their_own_key_audit_fully_openable() {
        let d = Deployment::new();
        let kek = generate_kek().unwrap();
        {
            let access = d.access(KeyRing::new(1, kek.as_ref()).unwrap());
            access
                .put(DeclScope::base(NS), chat_key("sk-a"), NOW)
                .unwrap();
            access
                .put(DeclScope::base(OTHER_NS), chat_key("sk-b"), NOW)
                .unwrap();
        }
        let ring = KeyRing::new(1, kek.as_ref()).unwrap();
        assert_eq!(audit_openable_in(&d.shard_roots(), &ring).unwrap(), (2, 2));
    }

    #[test]
    fn the_audit_sweeps_both_purposes() {
        // The failure this audit exists to catch is a restore without the
        // sealing key. An embedding row left out of the sweep would make that
        // restore look partially healthy and keep the deployment serving
        // writes it can never embed.
        let d = Deployment::new();
        let kek = generate_kek().unwrap();
        {
            let access = d.access(KeyRing::new(1, kek.as_ref()).unwrap());
            access
                .put(DeclScope::base(NS), chat_key("sk-chat"), NOW)
                .unwrap();
            access
                .put(
                    DeclScope::base(NS),
                    CredentialWrite {
                        purpose: EMBEDDING,
                        kind: ProviderKind::OpenAi,
                        provider: "house-openai",
                        base_url: "https://house-openai.example/v1",
                        model: "text-embedding-3-small",
                        api_key: "sk-embed",
                    },
                    NOW,
                )
                .unwrap();
        }
        let ring = KeyRing::new(1, kek.as_ref()).unwrap();
        assert_eq!(audit_openable_in(&d.shard_roots(), &ring).unwrap(), (2, 2));
    }

    /// A namespace's provider key is in that namespace's directory and in no
    /// other, and no shared store at the shard root holds it.
    #[test]
    fn a_namespaces_credential_lives_in_its_own_directory() {
        let d = Deployment::new();
        let access = d.access(KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap());
        access
            .put(DeclScope::base(NS), chat_key("sk-acme"), NOW)
            .unwrap();

        let dirs = d.dirs();
        let (mine, _) = dirs.paths_for(NS).unwrap();
        let (theirs, _) = dirs.paths_for(OTHER_NS).unwrap();
        assert!(mine.llm_credentials_db().is_file());
        assert_ne!(mine.llm_credentials_db(), theirs.llm_credentials_db());
        assert!(
            !d.dir.path().join("llm_credentials.redb").exists(),
            "no credential store at the shard root",
        );
    }

    /// A namespace that registered nothing resolves nothing. Its neighbour's
    /// key is in a file it never opens.
    #[test]
    fn one_namespace_cannot_resolve_anothers_credential() {
        let d = Deployment::new();
        let access = d.access(KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap());
        access
            .put(DeclScope::base(NS), chat_key("sk-acme"), NOW)
            .unwrap();

        assert!(access.resolve(NS, SPACE_BASE, CHAT).unwrap().is_some());
        assert!(
            access
                .resolve(OTHER_NS, SPACE_BASE, CHAT)
                .unwrap()
                .is_none(),
            "a namespace with no credential must not reach its neighbour's",
        );
        assert!(access.open(OTHER_NS, SPACE_BASE, CHAT).unwrap().is_none());
        assert!(access.list(OTHER_NS).unwrap().is_empty());
    }

    /// A namespace this shard does not hold is refused, never placed in some
    /// other namespace's directory.
    #[test]
    fn an_unknown_namespace_is_refused_rather_than_placed() {
        let d = Deployment::new();
        let access = d.access(KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap());
        let err = access
            .resolve("never-interned", SPACE_BASE, CHAT)
            .expect_err("an unknown namespace has no directory");
        assert!(
            matches!(err, LlmCredentialError::UnknownNamespace(_)),
            "{err:?}"
        );
    }

    #[test]
    fn a_credential_cannot_be_opened_once_its_sealing_key_is_gone() {
        let mut f = Fixture::new();
        f.put(DeclScope::base(NS), "openai", "gpt-4.1-mini", "sk-acme");

        let other_ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        let rtxn = f.db.read_txn().unwrap();
        assert!(
            llm_credential_open(&rtxn, &other_ring, NS, SPACE_BASE, CHAT).is_err(),
            "a different key-encryption key must not open the row"
        );
    }
}

// ---------------------------------------------------------------------------
// Access facade
// ---------------------------------------------------------------------------

/// Which directory a namespace's credentials belong in.
///
/// A credential store is reached by the namespace's address, never by its
/// name: a rename moves no bytes, and two shards' first tenants carry the
/// same interned id.
pub trait NamespaceDirectory: Send + Sync {
    /// The directory `namespace` owns.
    ///
    /// # Errors
    /// [`NamespaceDirectoryError::Unknown`] when this deployment holds no such
    /// namespace, and [`NamespaceDirectoryError::Unavailable`] when it cannot
    /// say — a registry or catalog it cannot read. Refused rather than
    /// guessed: a guessed directory is another tenant's. The two are kept
    /// apart because the first means "look elsewhere" and the second means
    /// "the answer may exist and is out of reach".
    fn paths_for(
        &self,
        namespace: &str,
    ) -> Result<(NamespacePaths, Arc<CheckpointDurability>), NamespaceDirectoryError>;
}

/// Why a [`NamespaceDirectory`] could not name a namespace's directory.
#[derive(thiserror::Error, Debug)]
pub enum NamespaceDirectoryError {
    /// The deployment holds no namespace by that name.
    #[error("this shard holds no namespace named `{0}`")]
    Unknown(String),
    /// The deployment could not read what names the directory.
    #[error("{0}")]
    Unavailable(String),
}

/// The shard's answer: its registry names the namespace, its catalog
/// addresses the directory.
///
/// Resolution is read-only. A namespace is interned before any request on
/// behalf of it reaches a handler, so a name this cannot find names no
/// namespace this shard holds.
pub struct ShardNamespaceDirectory {
    shard: Arc<crate::MetadataDb>,
    catalog: Arc<brain_storage::NamespaceCatalog>,
}

impl std::fmt::Debug for ShardNamespaceDirectory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShardNamespaceDirectory")
            .field("shard_root", &self.catalog.shard_root())
            .finish_non_exhaustive()
    }
}

impl ShardNamespaceDirectory {
    /// `shard` is the shard-level store holding the namespace registry;
    /// `catalog` holds the shard's published namespace addresses.
    #[must_use]
    pub fn new(
        shard: Arc<crate::MetadataDb>,
        catalog: Arc<brain_storage::NamespaceCatalog>,
    ) -> Self {
        Self { shard, catalog }
    }
}

impl NamespaceDirectory for ShardNamespaceDirectory {
    fn paths_for(
        &self,
        namespace: &str,
    ) -> Result<(NamespacePaths, Arc<CheckpointDurability>), NamespaceDirectoryError> {
        let unavailable = |what: &str, e: &dyn std::fmt::Display| {
            NamespaceDirectoryError::Unavailable(format!("{what}: {e}"))
        };
        let rtxn = self
            .shard
            .read_txn()
            .map_err(|e| unavailable("reading the namespace registry", &e))?;
        let id = crate::namespace::namespace_lookup_by_name(&rtxn, namespace)
            .map_err(|e| unavailable("reading the namespace registry", &e))?
            .ok_or_else(|| NamespaceDirectoryError::Unknown(namespace.to_owned()))?;
        drop(rtxn);
        let paths = self.catalog.lookup(id).ok_or_else(|| {
            NamespaceDirectoryError::Unavailable(format!(
                "namespace {:08x} has no published catalog address",
                id.raw()
            ))
        })?;
        Ok((paths, self.shard.checkpoint_durability().clone()))
    }
}

/// Each namespace's credential store, together with the keys that open them.
///
/// The keys and the stores travel as one value because neither is useful
/// alone: a store without its key ring holds credentials it cannot serve, and
/// a key ring without a store has nothing to open.
///
/// A store is opened on first access and retained afterwards. Concurrent
/// first requests share one initialization per namespace address.
///
/// The facade also owns transaction handling, so a caller registering or
/// revoking a credential does not open one and cannot forget to commit.
pub struct LlmCredentialAccess {
    ring: Arc<KeyRing>,
    dirs: Arc<dyn NamespaceDirectory>,
    stores: CredentialStores,
}

struct ResidentCredentialStore {
    db: RwLock<LlmCredentialDb>,
    _grant: CacheGrant,
}

impl ResidentCredentialStore {
    fn open(
        paths: &NamespacePaths,
        grant: CacheGrant,
        checkpoint: &CheckpointDurability,
    ) -> Result<Self, LlmCredentialError> {
        brain_storage::ensure_namespace_dirs_at(paths)
            .map_err(|e| LlmCredentialError::Directory(e.to_string()))?;
        let cache_bytes = usize::try_from(grant.bytes()).expect("grant fits the cache size type");
        let db =
            LlmCredentialDb::open_with_cache(paths.llm_credentials_db(), cache_bytes, checkpoint)?;
        Ok(Self {
            db: RwLock::new(db),
            _grant: grant,
        })
    }
}

enum CredentialSlot {
    Opening,
    Open {
        store: Arc<ResidentCredentialStore>,
        last_used: u64,
    },
    Closing,
}

#[derive(Default)]
struct CredentialRegistry {
    slots: HashMap<NamespaceUuid, CredentialSlot>,
    idle: BTreeMap<u64, NamespaceUuid>,
    clock: u64,
}

struct CredentialStores {
    registry: Mutex<CredentialRegistry>,
    changed: Condvar,
    partition: MemoryBudget,
    cache_bytes: NonZeroUsize,
    capacity: NonZeroUsize,
}

struct CredentialLease<'a> {
    owner: &'a CredentialStores,
    uuid: NamespaceUuid,
    store: Option<Arc<ResidentCredentialStore>>,
}

impl CredentialLease<'_> {
    fn db(&self) -> &RwLock<LlmCredentialDb> {
        &self.store.as_ref().expect("live credential lease").db
    }
}

impl Drop for CredentialLease<'_> {
    fn drop(&mut self) {
        let mut registry = self.owner.registry.lock();
        drop(self.store.take());
        let Some(CredentialSlot::Open { store, last_used }) = registry.slots.get(&self.uuid) else {
            unreachable!("a leased slot remains open");
        };
        if Arc::strong_count(store) == 1 {
            let last_used = *last_used;
            registry.idle.insert(last_used, self.uuid);
        }
    }
}

impl CredentialStores {
    fn new(partition: MemoryBudget, cache_bytes: NonZeroUsize, capacity: NonZeroUsize) -> Self {
        Self {
            registry: Mutex::default(),
            changed: Condvar::new(),
            partition,
            cache_bytes,
            capacity,
        }
    }

    fn acquire(
        &self,
        paths: &NamespacePaths,
        open: impl FnOnce(
            &NamespacePaths,
            CacheGrant,
        ) -> Result<ResidentCredentialStore, LlmCredentialError>,
    ) -> Result<CredentialLease<'_>, LlmCredentialError> {
        let uuid = paths.uuid();
        let mut registry = self.registry.lock();
        loop {
            registry.clock += 1;
            let now = registry.clock;
            match registry.slots.get_mut(&uuid) {
                Some(CredentialSlot::Open { store, last_used }) => {
                    let store = Arc::clone(store);
                    let previous = std::mem::replace(last_used, now);
                    registry.idle.remove(&previous);
                    return Ok(CredentialLease {
                        owner: self,
                        uuid,
                        store: Some(store),
                    });
                }
                Some(CredentialSlot::Opening | CredentialSlot::Closing) => {
                    self.changed.wait(&mut registry);
                    continue;
                }
                None => {}
            }
            if registry.slots.len() < self.capacity.get() {
                break;
            }
            let Some((_, victim)) = registry.idle.pop_first() else {
                return Err(LlmCredentialError::StoresBusy);
            };
            let previous = registry.slots.insert(victim, CredentialSlot::Closing);
            drop(registry);
            drop(previous);
            registry = self.registry.lock();
            registry.slots.remove(&victim);
            self.changed.notify_all();
        }

        registry.slots.insert(uuid, CredentialSlot::Opening);
        drop(registry);
        let opened = self
            .partition
            .reserve(
                CacheConsumer::LlmCredentialsPageCaches,
                self.cache_bytes.get() as u64,
            )
            .map_err(LlmCredentialError::from)
            .and_then(|grant| open(paths, grant))
            .map(Arc::new);

        let mut registry = self.registry.lock();
        match &opened {
            Ok(store) => {
                registry.clock += 1;
                let last_used = registry.clock;
                registry.slots.insert(
                    uuid,
                    CredentialSlot::Open {
                        store: Arc::clone(store),
                        last_used,
                    },
                );
            }
            Err(_) => {
                registry.slots.remove(&uuid);
            }
        }
        self.changed.notify_all();
        opened.map(|store| CredentialLease {
            owner: self,
            uuid,
            store: Some(store),
        })
    }
}

impl std::fmt::Debug for LlmCredentialAccess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlmCredentialAccess")
            .field(
                "cached_namespaces",
                &self.stores.registry.lock().slots.len(),
            )
            .finish_non_exhaustive()
    }
}

impl LlmCredentialAccess {
    #[must_use]
    pub fn new(ring: Arc<KeyRing>, dirs: Arc<dyn NamespaceDirectory>) -> Self {
        let capacity = NonZeroUsize::new(brain_core::bounds::MAX_OPEN_NAMESPACE_STORES_PER_SHARD)
            .expect("credential capacity is positive");
        let cache_bytes = NonZeroUsize::new(LlmCredentialDb::CACHE_BYTES)
            .expect("credential cache size is positive");
        let bytes = NonZeroU64::new((capacity.get() * cache_bytes.get()) as u64)
            .expect("credential partition is positive");
        let partition = MemoryBudget::new(brain_core::Ceiling::Sensed(bytes));
        Self {
            ring,
            dirs,
            stores: CredentialStores::new(partition, cache_bytes, capacity),
        }
    }

    /// Configure the shard's credential cache partition before sharing or using this access.
    #[must_use]
    pub fn with_admission(
        mut self,
        partition: MemoryBudget,
        cache_bytes: NonZeroUsize,
        capacity: NonZeroUsize,
    ) -> Self {
        self.stores = CredentialStores::new(partition, cache_bytes, capacity);
        self
    }

    /// The store holding `namespace`'s credentials, keyed by its stable UUID.
    fn store_for(&self, namespace: &str) -> Result<CredentialLease<'_>, LlmCredentialError> {
        self.store_for_with(namespace, ResidentCredentialStore::open)
    }

    fn store_for_with(
        &self,
        namespace: &str,
        open: impl FnOnce(
            &NamespacePaths,
            CacheGrant,
            &CheckpointDurability,
        ) -> Result<ResidentCredentialStore, LlmCredentialError>,
    ) -> Result<CredentialLease<'_>, LlmCredentialError> {
        let (paths, checkpoint) = self.dirs.paths_for(namespace).map_err(|e| match e {
            NamespaceDirectoryError::Unknown(name) => LlmCredentialError::UnknownNamespace(name),
            NamespaceDirectoryError::Unavailable(detail) => LlmCredentialError::Directory(detail),
        })?;
        self.stores
            .acquire(&paths, |paths, grant| open(paths, grant, &checkpoint))
    }

    /// Register or replace the credential at exactly `scope`.
    ///
    /// Reports whether a credential was already registered at that scope, so
    /// a caller can tell a first registration from a rotation.
    ///
    /// # Errors
    /// [`LlmCredentialError`] on a storage failure, if the namespace's
    /// directory cannot be named, or if sealing fails.
    pub fn put(
        &self,
        scope: DeclScope<'_>,
        write: CredentialWrite<'_>,
        now_unix_nanos: u64,
    ) -> Result<(CredentialStatus, bool), LlmCredentialError> {
        let store = self.store_for(scope.namespace())?;
        let mut guard = store.db().write();
        let replaced = {
            let rtxn = guard.read_txn()?;
            llm_credential_get_exact(&rtxn, scope, write.purpose)?.is_some()
        };
        let wtxn = guard.write_txn()?;
        let status = llm_credential_put(&wtxn, &self.ring, scope, write, now_unix_nanos)?;
        wtxn.commit()?;
        Ok((status, replaced))
    }

    /// Update the namespace chat credential's model under the same transaction
    /// that checks the identity of the saved credential.
    ///
    /// # Errors
    /// Returns `BaseUrlKeyRequired` if the row is missing or its provider
    /// identity or endpoint differs, or a store error if the write fails.
    pub fn update_chat_model(
        &self,
        namespace: &str,
        update: ChatModelUpdate<'_>,
    ) -> Result<CredentialStatus, LlmCredentialError> {
        let store = self.store_for(namespace)?;
        let mut guard = store.db().write();
        let wtxn = guard.write_txn()?;
        let status = {
            let mut table = wtxn.open_table(LLM_CREDENTIALS_TABLE)?;
            let purpose = CredentialPurpose::Chat;
            let key = (namespace, SPACE_BASE, purpose.as_u8());
            let row = table
                .get(&key)?
                .ok_or(LlmCredentialError::BaseUrlKeyRequired)?
                .value();
            if row.kind != update.kind
                || row.provider != update.provider
                || row.base_url != update.base_url
            {
                return Err(LlmCredentialError::BaseUrlKeyRequired);
            }
            let row = row.with_model(update.model);
            table.insert(&key, &row)?;
            CredentialStatus::from_row(&row, SPACE_BASE, purpose)
        };
        wtxn.commit()?;
        Ok(status)
    }

    /// The credential a caller in `space` resolves, walking narrowest-first.
    ///
    /// # Errors
    /// [`LlmCredentialError`] on a storage failure or if the namespace's
    /// directory cannot be named.
    pub fn resolve(
        &self,
        namespace: &str,
        space: [u8; 16],
        purpose: CredentialPurpose,
    ) -> Result<Option<CredentialStatus>, LlmCredentialError> {
        let store = self.store_for(namespace)?;
        let guard = store.db().read();
        let rtxn = guard.read_txn()?;
        llm_credential_resolve(&rtxn, namespace, space, purpose)
    }

    /// What is registered at exactly `scope`, without walking the ladder.
    ///
    /// # Errors
    /// [`LlmCredentialError`] on a storage failure or if the namespace's
    /// directory cannot be named.
    pub fn get_exact(
        &self,
        scope: DeclScope<'_>,
        purpose: CredentialPurpose,
    ) -> Result<Option<CredentialStatus>, LlmCredentialError> {
        let store = self.store_for(scope.namespace())?;
        let guard = store.db().read();
        let rtxn = guard.read_txn()?;
        llm_credential_get_exact(&rtxn, scope, purpose)
    }

    /// Resolve and open the credential a caller in `space` should use.
    ///
    /// # Errors
    /// [`LlmCredentialError`] on a storage failure, if the namespace's
    /// directory cannot be named, or when the sealing key is no longer
    /// loaded.
    pub fn open(
        &self,
        namespace: &str,
        space: [u8; 16],
        purpose: CredentialPurpose,
    ) -> Result<Option<OpenedCredential>, LlmCredentialError> {
        let store = self.store_for(namespace)?;
        let guard = store.db().read();
        let rtxn = guard.read_txn()?;
        llm_credential_open(&rtxn, &self.ring, namespace, space, purpose)
    }

    /// Remove the credential at exactly `scope`, reporting whether one was
    /// there to remove.
    ///
    /// # Errors
    /// [`LlmCredentialError`] on a storage failure or if the namespace's
    /// directory cannot be named.
    pub fn delete(
        &self,
        scope: DeclScope<'_>,
        purpose: CredentialPurpose,
    ) -> Result<bool, LlmCredentialError> {
        let store = self.store_for(scope.namespace())?;
        let mut guard = store.db().write();
        let wtxn = guard.write_txn()?;
        let existed = llm_credential_delete(&wtxn, scope, purpose)?;
        wtxn.commit()?;
        Ok(existed)
    }

    /// Every scope in `namespace` that owns a credential.
    ///
    /// # Errors
    /// [`LlmCredentialError`] on a storage failure or if the namespace's
    /// directory cannot be named.
    pub fn list(&self, namespace: &str) -> Result<Vec<CredentialStatus>, LlmCredentialError> {
        let store = self.store_for(namespace)?;
        let guard = store.db().read();
        let rtxn = guard.read_txn()?;
        llm_credential_list(&rtxn, namespace)
    }
}

/// Whether every credential stored under `shard_roots` opens under `ring`,
/// and how many there are. Returns `(total, openable)`.
///
/// Exists for one failure that is otherwise invisible. A deployment restored
/// from a backup that carried the namespace directories but not the sealing
/// key generates a fresh one on boot, and then every row is ciphertext
/// nothing can open. Resolution reports that as "could not find out right
/// now", which **admits** writes — correctly, since a storage fault is not
/// evidence of a missing key — so derivation fails on every write, forever,
/// with no signal a tenant or operator would notice.
///
/// A deployment with rows where `openable == 0` is that restore, and the
/// caller should refuse to start rather than serve writes it can never
/// ground.
///
/// Run before the shards open their stores: it opens each namespace's
/// credential file and closes it again. A shard whose catalog cannot be read
/// holds no namespace this can name, and contributes nothing.
///
/// # Errors
/// [`LlmCredentialError`] when a credential store that exists cannot be
/// opened or read.
pub fn audit_openable_in(
    shard_roots: &[(PathBuf, Arc<CheckpointDurability>)],
    ring: &KeyRing,
) -> Result<(usize, usize), LlmCredentialError> {
    let (mut total, mut openable) = (0usize, 0usize);
    for (shard_root, checkpoint) in shard_roots {
        let Ok(entries) = brain_storage::load_catalog(shard_root) else {
            continue;
        };
        for entry in entries {
            let path = NamespacePaths::at(shard_root, entry.uuid).llm_credentials_db();
            if !path.is_file() {
                continue;
            }
            let db =
                LlmCredentialDb::open_with_cache(&path, LlmCredentialDb::CACHE_BYTES, checkpoint)?;
            let rtxn = db.read_txn()?;
            let t = rtxn.open_table(LLM_CREDENTIALS_TABLE)?;
            for item in t.iter()? {
                let (k, v) = item?;
                let (namespace, _, raw_purpose) = k.value();
                let row = v.value();
                total += 1;
                let purpose = CredentialPurpose::from_u8(raw_purpose)
                    .ok_or(LlmCredentialError::InvalidPurpose(raw_purpose))?;
                if ring
                    .open(
                        &row.sealed,
                        Binding::credential(namespace, &row.provider, purpose.as_str()),
                    )
                    .is_ok()
                {
                    openable += 1;
                }
            }
        }
    }
    Ok((total, openable))
}

#[cfg(test)]
mod endpoint_tests {
    use super::*;
    use crate::tables::llm_credential::ProviderKind;
    use brain_crypto::generate_kek;

    const NS: &str = "acme";
    const TEAM: [u8; 16] = [7u8; 16];
    const OTHER_TEAM: [u8; 16] = [9u8; 16];
    const NOW: u64 = 1_700_000_000_000_000_000;

    struct Store {
        db: LlmCredentialDb,
        ring: KeyRing,
        dir: tempfile::TempDir,
    }

    impl Store {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let db = LlmCredentialDb::open(dir.path().join("provider_credentials.redb")).unwrap();
            let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
            Self { db, ring, dir }
        }

        #[allow(clippy::too_many_arguments)]
        fn put(
            &mut self,
            scope: DeclScope<'_>,
            purpose: CredentialPurpose,
            kind: ProviderKind,
            provider: &str,
            base_url: &str,
            model: &str,
            key: &str,
        ) -> CredentialStatus {
            let wtxn = self.db.write_txn().unwrap();
            let status = llm_credential_put(
                &wtxn,
                &self.ring,
                scope,
                CredentialWrite {
                    purpose,
                    kind,
                    provider,
                    base_url,
                    model,
                    api_key: key,
                },
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
            status
        }

        fn resolve(&self, space: [u8; 16], purpose: CredentialPurpose) -> Option<CredentialStatus> {
            let rtxn = self.db.read_txn().unwrap();
            llm_credential_resolve(&rtxn, NS, space, purpose).unwrap()
        }

        fn open(
            &self,
            space: [u8; 16],
            purpose: CredentialPurpose,
        ) -> Option<(CredentialStatus, String)> {
            let rtxn = self.db.read_txn().unwrap();
            llm_credential_open(&rtxn, &self.ring, NS, space, purpose)
                .unwrap()
                .map(|(status, key)| (status, String::from_utf8(key.to_vec()).unwrap()))
        }

        /// Drop the handle and open the same file again, so an assertion is
        /// made against what landed on disk rather than what was returned.
        fn reopen(self) -> Self {
            let path = self.db.path().to_path_buf();
            let Self { db, ring, dir } = self;
            drop(db);
            Self {
                db: LlmCredentialDb::open(path).unwrap(),
                ring,
                dir,
            }
        }
    }

    /// A tenant's row fully describes how to reach their provider: the
    /// dialect a request is framed in, the host it goes to, and the model.
    #[test]
    fn a_tenants_row_round_trips_the_dialect_and_the_host_it_names() {
        let mut s = Store::new();
        let written = s.put(
            DeclScope::base(NS),
            CredentialPurpose::Chat,
            ProviderKind::Anthropic,
            "acme-vpc-proxy",
            "https://llm.acme.example/v1",
            "claude-haiku-4-5",
            "sk-acme-chat",
        );
        assert_eq!(written.kind, ProviderKind::Anthropic);
        assert_eq!(written.base_url, "https://llm.acme.example/v1");

        let s = s.reopen();
        let read = s.resolve(SPACE_BASE, CredentialPurpose::Chat).unwrap();
        assert_eq!(read.kind, ProviderKind::Anthropic);
        assert_eq!(read.base_url, "https://llm.acme.example/v1");
        assert_eq!(
            read.provider, "acme-vpc-proxy",
            "`provider` is the tenant's own label, not the dialect"
        );
        assert_eq!(read.model, "claude-haiku-4-5");
        assert_eq!(
            s.open(SPACE_BASE, CredentialPurpose::Chat).unwrap().1,
            "sk-acme-chat"
        );
    }

    /// The whole point of moving the registry into the row: two scopes of one
    /// namespace speak one dialect against two different hosts, with no
    /// deployment restart and nothing in a TOML.
    #[test]
    fn two_scopes_in_one_namespace_reach_different_hosts() {
        let mut s = Store::new();
        s.put(
            DeclScope::base(NS),
            CredentialPurpose::Chat,
            ProviderKind::OpenAi,
            "public-openai",
            "https://api.openai.com/v1",
            "gpt-4.1-mini",
            "sk-public",
        );
        s.put(
            DeclScope::space(NS, TEAM),
            CredentialPurpose::Chat,
            ProviderKind::OpenAi,
            "acme-azure",
            "https://acme-eu.openai.azure.example/openai/v1",
            "gpt-4.1-mini",
            "sk-azure",
        );

        let team = s.resolve(TEAM, CredentialPurpose::Chat).unwrap();
        assert_eq!(
            team.base_url,
            "https://acme-eu.openai.azure.example/openai/v1"
        );
        assert_eq!(team.kind, ProviderKind::OpenAi);
        assert_eq!(s.open(TEAM, CredentialPurpose::Chat).unwrap().1, "sk-azure");

        let sibling = s.resolve(OTHER_TEAM, CredentialPurpose::Chat).unwrap();
        assert_eq!(
            sibling.base_url, "https://api.openai.com/v1",
            "a space with no row of its own must inherit the namespace's host, \
             not another space's"
        );
        assert_eq!(
            s.open(OTHER_TEAM, CredentialPurpose::Chat).unwrap().1,
            "sk-public"
        );
    }

    /// One scope holds one row per purpose, and each keeps its own endpoint:
    /// a tenant's extraction host and their embedding host are unrelated.
    #[test]
    fn a_chat_row_and_an_embedding_row_coexist_at_one_scope_with_their_own_hosts() {
        let mut s = Store::new();
        s.put(
            DeclScope::base(NS),
            CredentialPurpose::Chat,
            ProviderKind::Anthropic,
            "acme-chat",
            "https://chat.acme.example/v1",
            "claude-haiku-4-5",
            "sk-chat-key",
        );
        s.put(
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            ProviderKind::OpenAi,
            "acme-embed",
            "https://embed.acme.example/v1",
            "text-embedding-3-small",
            "sk-embed-key",
        );

        let chat = s.resolve(SPACE_BASE, CredentialPurpose::Chat).unwrap();
        let embed = s.resolve(SPACE_BASE, CredentialPurpose::Embedding).unwrap();
        assert_eq!(chat.base_url, "https://chat.acme.example/v1");
        assert_eq!(chat.kind, ProviderKind::Anthropic);
        assert_eq!(embed.base_url, "https://embed.acme.example/v1");
        assert_eq!(embed.kind, ProviderKind::OpenAi);
        assert_eq!(
            s.open(SPACE_BASE, CredentialPurpose::Chat).unwrap().1,
            "sk-chat-key"
        );
        assert_eq!(
            s.open(SPACE_BASE, CredentialPurpose::Embedding).unwrap().1,
            "sk-embed-key"
        );
    }

    /// A row sealed for one purpose must not open as the other's, so a chat
    /// key can never be signed into a request to an embedding endpoint.
    #[test]
    fn an_endpoint_bearing_row_is_still_sealed_to_its_purpose() {
        let mut s = Store::new();
        s.put(
            DeclScope::base(NS),
            CredentialPurpose::Chat,
            ProviderKind::OpenAi,
            "acme-chat",
            "https://chat.acme.example/v1",
            "gpt-4.1-mini",
            "sk-chat-only",
        );

        let rtxn = s.db.read_txn().unwrap();
        let t = rtxn.open_table(LLM_CREDENTIALS_TABLE).unwrap();
        let row = t
            .get(&(NS, SPACE_BASE, CredentialPurpose::Chat.as_u8()))
            .unwrap()
            .expect("the row just written")
            .value();

        assert!(
            s.ring
                .open(
                    &row.sealed,
                    Binding::credential(NS, &row.provider, CredentialPurpose::Embedding.as_str(),),
                )
                .is_err(),
            "a chat row opening under the embedding binding would let one key be \
             spent on the other tier"
        );
        assert!(s
            .ring
            .open(
                &row.sealed,
                Binding::credential(
                    NS,
                    &row.provider,
                    CredentialPurpose::Chat.as_u8().to_string().as_str(),
                ),
            )
            .is_err());
    }

    #[test]
    fn foreign_credential_table_refuses_to_open() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("provider_credentials.redb");

        const FOREIGN: redb::TableDefinition<'static, (&str, [u8; 16], u8), &[u8]> =
            redb::TableDefinition::new("provider_credentials");
        {
            let db = redb::Database::create(&path).unwrap();
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(FOREIGN).unwrap();
                t.insert(
                    &(NS, SPACE_BASE, CredentialPurpose::Chat.as_u8()),
                    &b"foreign credential bytes"[..],
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }

        let err = LlmCredentialDb::open(&path).expect_err("foreign table must be refused");
        assert!(
            matches!(err, LlmCredentialError::Table(_)),
            "the refusal must come from redb's type check, got {err:?}"
        );
    }
}
