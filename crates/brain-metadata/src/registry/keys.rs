//! The space key, as space provisioning sees it.
//!
//! ```text
//! KEK          outside the data directory
//!  ▼ wraps
//! SPACE KEY    one per space, in the keystore — minted HERE, destroyed
//!  │           here, and never in the space directory
//!  │ derives                 ▼ wraps
//! NAME-TAG MAC             SUBJECT DK
//! ```
//!
//! Nothing in a space works before its key exists: no name tag is
//! computable and no subject data key can wrap, because there is no key
//! to wrap it under. So a space key is minted at exactly the two moments
//! a space comes into being — an explicit provision and the implicit
//! create on first write — and a space whose key cannot be minted is
//! **not provisioned**: the write is refused rather than landing in a
//! space the entity graph will later refuse to serve.
//!
//! A purge destroys the key **first**, before any row or directory is
//! released, because a purge that only unlinked would leave every backup
//! of those rows decryptable.
//!
//! ## The canonical keystore name of a space
//!
//! The keystore names a space by two strings; a row names it by
//! `(namespace_id: u32, space_id: [u8; 16])`. [`keystore_names`] is the
//! one rendering between them, and it is decided here because this is
//! where spaces are provisioned:
//!
//! - **namespace** — the decimal `namespace_id`
//! - **space** — the lowercase hex of the 16 `space_id` bytes
//!
//! Derived from the **ids**, never from the human space string: that
//! string is back-filled, is empty on a space a session create brought
//! into being, and is a tenant's to choose. A key id that moved when a
//! name was back-filled would orphan every payload written before it.
//! The rendering matches the one the entity layer's associated data
//! already uses — a decimal namespace and hex bytes — so one space has
//! one spelling across the key tree.

use std::fmt::Write as _;

use brain_crypto::{KeystoreError, LogSigner, WriteOnceReplica};

use crate::entity::keys::KeystoreEntityKeys;
use crate::tables::scope::RowScope;

/// Failure minting or destroying a space key.
#[derive(thiserror::Error, Debug)]
pub enum SpaceKeyError {
    /// No key material is configured, so no space key can be minted and
    /// no space can be provisioned. A refusal, never a downgrade: a
    /// space with no key serves no entity graph, and a space provisioned
    /// without one would be a space whose every later write is refused
    /// for a reason nobody connected to its creation.
    #[error("no key material is configured, so no space key can be minted")]
    NoKeyMaterial,

    /// The handle keys a different space. A keystore handle is bound to
    /// one `(namespace, space)` at construction, so it can mint only
    /// that one.
    #[error("space key handle keys ({held_namespace}, {held_space}), not ({namespace}, {space})")]
    WrongScope {
        held_namespace: String,
        held_space: String,
        namespace: String,
        space: String,
    },

    #[error("keystore: {0}")]
    Keystore(#[from] KeystoreError),
}

/// The canonical keystore name of a row scope: `(namespace, space)`.
///
/// See the module docs for why it is derived from the ids.
#[must_use]
pub fn keystore_names(scope: RowScope) -> (String, String) {
    let mut space = String::with_capacity(32);
    for b in scope.space_id_bytes {
        let _ = write!(space, "{b:02x}");
    }
    (scope.namespace_id.to_string(), space)
}

/// The space-key half of the key tree, as space provisioning uses it.
///
/// Scope-taking rather than bound to one space, because one metadata
/// file holds many spaces and provisioning sees whichever one is being
/// created.
pub trait SpaceKeys {
    /// Mint the key for a space being created. Returns whether a key was
    /// minted; a space that already has one is left alone, because a
    /// second key for a live space would orphan every payload in it.
    ///
    /// # Errors
    /// [`SpaceKeyError::NoKeyMaterial`] with no keystore;
    /// [`SpaceKeyError::Keystore`] when the space was purged, or the
    /// keystore cannot be written.
    fn mint_space_key(&self, namespace: &str, space: &str) -> Result<bool, SpaceKeyError>;

    /// Whether this space has a live key. No crypto, so it is a
    /// predicate and not an attempt.
    fn holds_space_key(&self, namespace: &str, space: &str) -> bool;

    /// Whether this space's key has been destroyed. This lookup creates no key.
    ///
    /// # Errors
    /// Returns a typed error if the key source cannot answer for this scope.
    fn space_key_retired(&self, namespace: &str, space: &str) -> Result<bool, SpaceKeyError>;

    /// Destroy this space's key — the first step of a space or namespace
    /// purge. Afterwards no tag in the space is computable and no
    /// subject data key in it unwraps.
    ///
    /// # Errors
    /// [`SpaceKeyError::NoKeyMaterial`] with no keystore;
    /// [`SpaceKeyError::Keystore`] when the destruction cannot be
    /// recorded and replicated, which refuses the purge.
    fn destroy_space_key(
        &self,
        namespace: &str,
        space: &str,
        now_unix_ms: u64,
    ) -> Result<(), SpaceKeyError>;
}

/// The key source of a deployment with no key material.
///
/// Every mint refuses, so no space is provisioned and no write lands.
/// This is the state a store is in until someone attaches a keystore,
/// and it is the default on [`crate::MetadataDb`] for the same reason
/// §9a refuses an erasure with no key material: a guarantee that cannot
/// be honoured must not be offered.
#[derive(Debug, Clone, Copy, Default)]
pub struct RefuseSpaceKeys;

impl SpaceKeys for RefuseSpaceKeys {
    fn mint_space_key(&self, _namespace: &str, _space: &str) -> Result<bool, SpaceKeyError> {
        Err(SpaceKeyError::NoKeyMaterial)
    }

    fn holds_space_key(&self, _namespace: &str, _space: &str) -> bool {
        false
    }

    fn space_key_retired(&self, _namespace: &str, _space: &str) -> Result<bool, SpaceKeyError> {
        Err(SpaceKeyError::NoKeyMaterial)
    }

    fn destroy_space_key(
        &self,
        _namespace: &str,
        _space: &str,
        _now_unix_ms: u64,
    ) -> Result<(), SpaceKeyError> {
        Err(SpaceKeyError::NoKeyMaterial)
    }
}

/// A [`SpaceKeys`] that mints into a set held in process.
///
/// **A test fixture, not a key source.** The production one is
/// [`KeystoreSpaceKeys`], where a mint wraps real material under the KEK
/// and a destruction is a signed, replicated record. This one records
/// which spaces have a key and in what order they were minted and
/// destroyed, which is what a test of provisioning needs and what a real
/// keystore does not expose.
#[derive(Debug, Default)]
pub struct InMemorySpaceKeys {
    live: parking_lot::Mutex<std::collections::BTreeSet<(String, String)>>,
    destroyed: parking_lot::Mutex<std::collections::BTreeSet<(String, String)>>,
}

impl InMemorySpaceKeys {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The spaces holding a live key, in key order.
    #[must_use]
    pub fn minted(&self) -> Vec<(String, String)> {
        self.live.lock().iter().cloned().collect()
    }

    /// Whether this space's key has been destroyed. A purged space is
    /// never re-minted, as the keystore's tombstone enforces.
    #[must_use]
    pub fn is_destroyed(&self, namespace: &str, space: &str) -> bool {
        self.destroyed
            .lock()
            .contains(&(namespace.to_string(), space.to_string()))
    }
}

impl SpaceKeys for InMemorySpaceKeys {
    fn mint_space_key(&self, namespace: &str, space: &str) -> Result<bool, SpaceKeyError> {
        let key = (namespace.to_string(), space.to_string());
        if self.destroyed.lock().contains(&key) {
            return Err(SpaceKeyError::Keystore(KeystoreError::SpaceKeyDestroyed {
                key_id: brain_crypto::KeyId::space_key(namespace, space),
                seq: 0,
            }));
        }
        Ok(self.live.lock().insert(key))
    }

    fn holds_space_key(&self, namespace: &str, space: &str) -> bool {
        self.live
            .lock()
            .contains(&(namespace.to_string(), space.to_string()))
    }

    fn space_key_retired(&self, namespace: &str, space: &str) -> Result<bool, SpaceKeyError> {
        Ok(self.is_destroyed(namespace, space))
    }

    fn destroy_space_key(
        &self,
        namespace: &str,
        space: &str,
        _now_unix_ms: u64,
    ) -> Result<(), SpaceKeyError> {
        let key = (namespace.to_string(), space.to_string());
        self.live.lock().remove(&key);
        self.destroyed.lock().insert(key);
        Ok(())
    }
}

/// The keystore, as space provisioning reaches it.
///
/// Wraps the same [`KeystoreEntityKeys`] the entity graph reads, so a
/// space's key, its name-tag MAC key and its subject data keys are one
/// key tree and not two. Holds the destruction log's signer, because a
/// purge appends a signed record before the key dies.
///
/// Bound to one `(namespace, space)`, as the keystore handle is: a mint
/// for any other scope is [`SpaceKeyError::WrongScope`] rather than a
/// key minted in the wrong place.
pub struct KeystoreSpaceKeys<R: WriteOnceReplica> {
    keys: std::sync::Arc<KeystoreEntityKeys<R>>,
    signer: LogSigner,
}

/// Prints shape only. A `Debug` that rendered the signer or the keystore
/// would put key material in any log line that formats the handle.
impl<R: WriteOnceReplica> std::fmt::Debug for KeystoreSpaceKeys<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (namespace, space) = self.keys.scope_names();
        f.debug_struct("KeystoreSpaceKeys")
            .field("namespace", &namespace)
            .field("space", &space)
            .finish()
    }
}

impl<R: WriteOnceReplica> KeystoreSpaceKeys<R> {
    /// Bind a keystore handle and a destruction-log signer together.
    #[must_use]
    pub fn new(keys: std::sync::Arc<KeystoreEntityKeys<R>>, signer: LogSigner) -> Self {
        Self { keys, signer }
    }

    /// Refuse any scope but the one this handle keys.
    fn require_scope(&self, namespace: &str, space: &str) -> Result<(), SpaceKeyError> {
        let (held_namespace, held_space) = self.keys.scope_names();
        if held_namespace == namespace && held_space == space {
            return Ok(());
        }
        Err(SpaceKeyError::WrongScope {
            held_namespace: held_namespace.to_string(),
            held_space: held_space.to_string(),
            namespace: namespace.to_string(),
            space: space.to_string(),
        })
    }
}

impl<R: WriteOnceReplica> SpaceKeys for KeystoreSpaceKeys<R> {
    fn mint_space_key(&self, namespace: &str, space: &str) -> Result<bool, SpaceKeyError> {
        self.require_scope(namespace, space)?;
        match self.keys.mint_space_key() {
            Ok(_) => Ok(true),
            // The space already has its key. A provision that finds one
            // is idempotent, exactly as the registry row is: a second
            // key would orphan every payload written under the first.
            Err(KeystoreError::SpaceKeyExists { .. }) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    fn holds_space_key(&self, namespace: &str, space: &str) -> bool {
        self.require_scope(namespace, space).is_ok() && self.keys.holds_space_key()
    }

    fn space_key_retired(&self, namespace: &str, space: &str) -> Result<bool, SpaceKeyError> {
        self.require_scope(namespace, space)?;
        Ok(self.keys.space_key_retired())
    }

    fn destroy_space_key(
        &self,
        namespace: &str,
        space: &str,
        now_unix_ms: u64,
    ) -> Result<(), SpaceKeyError> {
        self.require_scope(namespace, space)?;
        self.keys.purge_space(&self.signer, now_unix_ms)?;
        Ok(())
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_core::NamespaceId;

    #[test]
    fn a_spaces_keystore_name_comes_from_its_ids_and_separates_two_spaces() {
        // The rendering has to be stable from byte zero: the human
        // space string is back-filled and empty on a space a session
        // create brought into being, so a key id derived from it would
        // move and orphan every payload written before the back-fill.
        let scope = RowScope::from_bytes(7, [0xAB; 16]);
        let (ns, space) = keystore_names(scope);
        assert_eq!(ns, "7");
        assert_eq!(space, "ab".repeat(16));

        let (_, other) = keystore_names(RowScope::from_bytes(7, [0xCD; 16]));
        assert_ne!(space, other, "two spaces never share a key id");
        let (other_ns, same_space) = keystore_names(RowScope::from_bytes(8, [0xAB; 16]));
        assert_eq!(same_space, space);
        assert_ne!(other_ns, ns, "the namespace separates them instead");
        assert_eq!(
            keystore_names(RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0; 16])),
            ("0".to_string(), "00".repeat(16)),
        );
    }

    /// A real keystore handle on `(ns, space)`, plus its log signer.
    fn keystore_keys(
        dir: &tempfile::TempDir,
        scope: RowScope,
    ) -> KeystoreSpaceKeys<std::sync::Arc<brain_crypto::MemoryReplica>> {
        let signer = brain_crypto::LogSigner::generate().unwrap();
        let (_, space) = keystore_names(scope);
        let ks = brain_crypto::Keystore::open(
            &dir.path().join(format!("keystore-{space}")),
            std::sync::Arc::new(brain_crypto::MemoryReplica::new()),
            signer.verifier(),
        )
        .unwrap();
        let ring =
            brain_crypto::KeyRing::new(1, brain_crypto::generate_kek().unwrap().as_ref()).unwrap();
        let entity_keys = std::sync::Arc::new(KeystoreEntityKeys::for_space(ks, ring, scope));
        KeystoreSpaceKeys::new(entity_keys, signer)
    }

    #[test]
    fn the_real_keystore_mints_once_then_destroys_and_never_remints() {
        // The production path: a mint is idempotent for a live space,
        // and a purged space's key is tombstoned so nothing re-mints it
        // and resurrects a directory's worth of readable payload.
        let dir = tempfile::tempdir().unwrap();
        let scope = RowScope::from_bytes(7, [0xAB; 16]);
        let (ns, space) = keystore_names(scope);
        let keys = keystore_keys(&dir, scope);

        assert!(!keys.holds_space_key(&ns, &space));
        assert!(keys.mint_space_key(&ns, &space).unwrap(), "first mint");
        assert!(keys.holds_space_key(&ns, &space));
        assert!(
            !keys.mint_space_key(&ns, &space).unwrap(),
            "a second provision of a live space mints no second key"
        );

        keys.destroy_space_key(&ns, &space, 1_700_000_000_000)
            .unwrap();
        assert!(!keys.holds_space_key(&ns, &space));
        assert!(
            matches!(
                keys.mint_space_key(&ns, &space),
                Err(SpaceKeyError::Keystore(
                    KeystoreError::SpaceKeyDestroyed { .. }
                ))
            ),
            "a purged space is never re-minted"
        );
    }

    #[test]
    fn retirement_distinguishes_never_minted_live_and_destroyed_keys() {
        let dir = tempfile::tempdir().unwrap();
        let scope = RowScope::from_bytes(7, [0xAB; 16]);
        let (ns, space) = keystore_names(scope);
        let keys = keystore_keys(&dir, scope);

        assert!(!keys.space_key_retired(&ns, &space).unwrap());
        assert!(!keys.holds_space_key(&ns, &space));
        assert!(keys.mint_space_key(&ns, &space).unwrap());
        assert!(!keys.space_key_retired(&ns, &space).unwrap());
        assert!(keys.holds_space_key(&ns, &space));

        keys.destroy_space_key(&ns, &space, 1_700_000_000_000)
            .unwrap();
        assert!(keys.space_key_retired(&ns, &space).unwrap());
        assert!(!keys.holds_space_key(&ns, &space));
    }

    #[test]
    fn in_memory_retirement_lookup_leaves_key_count_unchanged() {
        let keys = InMemorySpaceKeys::new();
        for live_count in [0, 2] {
            for index in 0..live_count {
                assert!(keys.mint_space_key("7", &index.to_string()).unwrap());
            }
            assert_eq!(keys.minted().len(), live_count);
            assert!(!keys.space_key_retired("7", "missing").unwrap());
            assert_eq!(keys.minted().len(), live_count);
        }
    }

    #[test]
    fn a_keystore_handle_refuses_a_scope_it_does_not_key() {
        // A handle keys one space. Minting another space's key through
        // it would put that key in the wrong place and leave the space
        // that asked for it with none.
        let dir = tempfile::tempdir().unwrap();
        let scope = RowScope::from_bytes(7, [0xAB; 16]);
        let (ns, space) = keystore_names(scope);
        let (_, other) = keystore_names(RowScope::from_bytes(7, [0xCD; 16]));
        let keys = keystore_keys(&dir, scope);

        assert!(matches!(
            keys.mint_space_key(&ns, &other),
            Err(SpaceKeyError::WrongScope { .. })
        ));
        assert!(matches!(
            keys.mint_space_key("8", &space),
            Err(SpaceKeyError::WrongScope { .. })
        ));
        assert!(!keys.holds_space_key(&ns, &other));
        assert!(matches!(
            keys.space_key_retired(&ns, &other),
            Err(SpaceKeyError::WrongScope { .. })
        ));
        assert!(matches!(
            keys.destroy_space_key(&ns, &other, 1),
            Err(SpaceKeyError::WrongScope { .. })
        ));
    }

    #[test]
    fn with_no_key_material_every_mint_is_refused_rather_than_defaulted() {
        let k = RefuseSpaceKeys;
        assert!(matches!(
            k.mint_space_key("7", "ab"),
            Err(SpaceKeyError::NoKeyMaterial)
        ));
        assert!(!k.holds_space_key("7", "ab"));
        assert!(matches!(
            k.space_key_retired("7", "ab"),
            Err(SpaceKeyError::NoKeyMaterial)
        ));
        assert!(matches!(
            k.destroy_space_key("7", "ab", 1),
            Err(SpaceKeyError::NoKeyMaterial)
        ));
    }
}
