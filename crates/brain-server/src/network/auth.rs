//! Mandatory key authentication for incoming connections.
//!
//! Every data-plane connection MUST present a valid, resolvable,
//! non-revoked API key. The AUTH frame carries `AuthMethod::Token` — the
//! bytes of a previously-minted key. The server hashes them, looks up the
//! scope row, and stamps the resolved `(namespace, space, permissions)` on
//! the connection. Every subsequent request reads identity from this scope,
//! never from the wire request. There is no anonymous / permissive mode and
//! no default namespace: a missing / unknown / revoked key — or an mTLS
//! method (not yet supported) — is rejected at AUTH.
//!
//! The store lives in its own redb file (`api_keys.redb`) so the
//! connection layer can resolve credentials before pinning a shard. Keys
//! are minted via the HTTP admin listener (gated by the operator admin
//! secret); mint and revoke are implemented as plain functions here.

#![cfg(target_os = "linux")]

use std::path::Path;
use std::sync::Arc;

use brain_core::SpaceId;
use brain_metadata::api_keys::{bits, hash_secret, KeyId, ResolvedScope};
use brain_metadata::tables::api_keys::API_KEYS_TABLE;
use brain_metadata::{
    api_key_create, api_key_list_for_space, api_key_lookup_by_hash, api_key_lookup_by_secret,
    api_key_revoke, ApiKeyDb, ApiKeyError,
};
use brain_ops::error::OpError;
use brain_ops::handlers::limits::{check_byte_len, check_printable, SPACE_STRING_MAX_BYTES};
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, SpacePermissions,
};
use parking_lot::RwLock;
use tracing::{debug, warn};
use zeroize::Zeroizing;

/// Resolved scope a connection inherits from its AUTH credential.
/// Wraps [`ResolvedScope`] alongside a typed [`SpaceId`] for fast
/// shard-routing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RequestScope {
    pub space_id: SpaceId,
    pub org_id: [u8; 16],
    pub user_id: [u8; 16],
    pub namespace: String,
    /// Optional structured selector retained only for this key's exact
    /// bound `(namespace, space_id)`.
    pub space_name: Option<String>,
    pub permissions: u32,
    /// Allowlist of namespaces this connection principal may act *for*
    /// under the `ACT_AS` grant. A request's `act_as.namespace` is
    /// validated against this set before the effective caller is built.
    /// Empty for every non-`ACT_AS` key.
    pub may_act: Vec<String>,
    /// BLAKE3 of the secret this connection authenticated with. The
    /// live revocation re-check resolves the key row by this hash, so a
    /// key revoked mid-session stops the connection it authenticated.
    pub key_hash: [u8; 32],
    pub key_id: KeyId,
}

impl RequestScope {
    /// Project a resolved row onto the connection scope.
    #[must_use]
    pub fn from_resolved(resolved: ResolvedScope, space_name: Option<String>) -> Self {
        let key_id = resolved.key_id();
        Self {
            space_id: SpaceId(uuid::Uuid::from_bytes(resolved.space_id)),
            org_id: resolved.org_id,
            user_id: resolved.user_id,
            namespace: resolved.namespace,
            space_name,
            permissions: resolved.permissions,
            may_act: resolved.may_act,
            key_hash: resolved.key_hash,
            key_id,
        }
    }

    /// Project these scope claims onto the `SpacePermissions` wire
    /// shape carried by `AUTH_OK`.
    #[must_use]
    pub fn to_space_permissions(&self) -> SpacePermissions {
        SpacePermissions {
            can_encode: self.permissions & bits::ENCODE != 0,
            can_recall: self.permissions & bits::RECALL != 0,
            can_plan: self.permissions & bits::RECALL != 0,
            can_reason: self.permissions & bits::RECALL != 0,
            can_forget: self.permissions & bits::FORGET != 0,
            can_admin: self.permissions & bits::ADMIN != 0,
            can_act_as: self.permissions & bits::ACT_AS != 0,
            can_resolve: self.permissions & bits::RESOLVE != 0,
        }
    }

    /// Materialize a `brain_ops::RequestCaller` for dispatch.
    ///
    /// The caller is stamped with the wire-level `connection_id` minted
    /// at HELLO/WELCOME so the txn store can link buffered work back
    /// to the originating connection — disconnect-time cleanup
    /// fans out on connection_id, not on space_id, because a
    /// single space may hold many concurrent sessions.
    #[must_use]
    pub fn to_caller(&self, connection_id: [u8; 16]) -> brain_ops::RequestCaller {
        brain_ops::RequestCaller::from_scope(
            self.space_id,
            self.org_id,
            self.user_id,
            self.namespace.clone(),
            self.permissions,
        )
        .with_session_id(connection_id)
        .with_key_id(self.key_id)
        .with_space_string(self.space_name.clone().unwrap_or_default())
    }

    /// Materialize the EFFECTIVE `brain_ops::RequestCaller` for an
    /// `act_as` request.
    ///
    /// The op runs as the target `(namespace, space_id)`, not the
    /// connection principal's own identity. Effective permissions are
    /// `bits::delegated_permissions(principal, act_as.grant)` — the
    /// delegation must name each bit, the principal must hold it, and the
    /// bit must be delegable. Nothing is ORed in: a delegation that names
    /// nothing receives nothing, so a delegated identity is never a
    /// superset of its delegator and a read-only principal cannot produce a
    /// writing delegate.
    ///
    /// A caller that wants the standard space set names it in
    /// `act_as.grant`. The principal's `org_id` / `user_id` are retained for
    /// the audit trail (the acting party is never erased; see RFC 8693
    /// delegation), and the wire `connection_id` rides along so the
    /// connection-drop sweep still finds buffered work.
    ///
    /// The selector's `subject` names the end user the op's rows belong to.
    /// It is a data-partitioning claim and widens no capability: the grant
    /// alone decides the delegated permissions. ENCODE requires a subject.
    ///
    /// Callers MUST validate the request's `act_as` against
    /// `permissions & ACT_AS` and `may_act` before calling this — this
    /// constructor performs no authorization.
    ///
    /// # Errors
    /// The subject string the selector carries, when it is not a subject:
    /// empty is reported by the edge as "omit the header", and anything
    /// over 256 bytes or outside printable ASCII is refused rather than
    /// reshaped. Validated here as well as at the edge, because the engine
    /// does not trust a caller to have validated for it.
    pub fn to_effective_caller(
        &self,
        act_as: &brain_protocol::ActAs,
        connection_id: [u8; 16],
    ) -> Result<brain_ops::RequestCaller, String> {
        act_as_namespace_violation(&act_as.namespace).map_err(|error| error.to_string())?;
        // Ingress hashing: the wire carries a structured opaque space
        // string; the 16-byte storage id is a deterministic UUIDv5 of it,
        // with the namespace folded into the seed so equal strings under
        // different namespaces diverge at the id level. An empty selector
        // means "use the connection's key-bound space" (single-space keys,
        // zero ceremony) — there is no human string for that space.
        let (space_id, space_name) = if act_as.space.is_empty() {
            let name = if act_as.namespace == self.namespace {
                self.space_name.clone().unwrap_or_default()
            } else {
                String::new()
            };
            (self.space_id, name)
        } else {
            (
                SpaceId::derive_from_string(&act_as.namespace, &act_as.space),
                act_as.space.clone(),
            )
        };
        // Derived inside the effective `(namespace, space)`, so one tenant's
        // subject string can never name another tenant's subject.
        let subject = if act_as.subject.is_empty() {
            None
        } else {
            Some(
                brain_core::SubjectId::derive_from_string(
                    &act_as.namespace,
                    space_id,
                    &act_as.subject,
                )
                .map_err(|e| format!("act_as: {e}"))?,
            )
        };
        Ok(brain_ops::RequestCaller::from_scope(
            space_id,
            self.org_id,
            self.user_id,
            act_as.namespace.clone(),
            bits::delegated_permissions(self.permissions, act_as.grant),
        )
        .with_session_id(connection_id)
        .with_key_id(self.key_id)
        .with_space_string(space_name)
        .delegated(subject))
    }
}

/// Why an `act_as.grant` is refused. `None` means the grant is acceptable
/// (including the common `grant == 0`).
#[must_use]
pub fn act_as_grant_violation(delegator_permissions: u32, grant: u32) -> Option<&'static str> {
    if grant & !bits::DELEGABLE != 0 {
        return Some("act_as: grant names a permission bit that cannot be delegated");
    }
    if grant & !delegator_permissions != 0 {
        return Some("act_as: grant exceeds the connection principal's own permissions");
    }
    None
}

/// Validate a named space. An empty selector selects the key-bound space.
pub fn act_as_space_violation(space: &str) -> Result<(), OpError> {
    if space.is_empty() {
        return Ok(());
    }
    check_byte_len("act_as.space", space.len(), SPACE_STRING_MAX_BYTES)?;
    check_printable("act_as.space", space)
}

/// Validate the namespace selected by ACT_AS before it is routed or interned.
pub fn act_as_namespace_violation(namespace: &str) -> Result<(), OpError> {
    brain_core::validate_namespace_name(namespace).map_err(|error| OpError::InvalidField {
        field: "act_as.namespace".to_owned(),
        expected: Some(format!(
            "a namespace name of at most {} bytes",
            brain_core::NAMESPACE_NAME_MAX_LEN
        )),
        actual: None,
        reason: error.to_string(),
    })
}

/// Auth-time failure modes. Each maps to a specific wire error.
#[derive(thiserror::Error, Debug)]
pub enum AuthError {
    /// The AUTH frame carries no token (empty or wrong credential shape).
    #[error("API key required")]
    Missing,
    /// The presented secret hashed to an unknown key.
    #[error("unknown API key")]
    Unknown,
    /// The key exists but has been revoked.
    #[error("API key has been revoked")]
    Revoked,
    /// The client picked an auth method the server does not support
    /// (currently mTLS).
    #[error("unsupported auth method")]
    UnsupportedMethod,
    /// Backend redb error during lookup.
    #[error("api-key store: {0}")]
    Storage(#[from] ApiKeyError),
}

/// Shared, thread-safe wrapper around the [`ApiKeyDb`].
///
/// The connection layer reads concurrently from many Tokio tasks and
/// occasionally writes (mint / revoke / touch); a `parking_lot::RwLock`
/// gives reader concurrency without an async hop. `ApiKeyDb` itself
/// enforces single-writer via `&mut self` on `write_txn`.
pub struct AuthStore {
    db: RwLock<ApiKeyDb>,
}

impl AuthStore {
    /// Open the store at `path`. Auth is always mandatory; there is no
    /// permissive mode to configure.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ApiKeyError> {
        let db = ApiKeyDb::open(path)?;
        Ok(Self {
            db: RwLock::new(db),
        })
    }

    /// Convenience for tests that need to pre-seed keys.
    pub fn write<F, R>(&self, f: F) -> Result<R, ApiKeyError>
    where
        F: FnOnce(&mut ApiKeyDb) -> Result<R, ApiKeyError>,
    {
        let mut guard = self.db.write();
        f(&mut guard)
    }

    /// Convenience for tests / read paths.
    pub fn read<F, R>(&self, f: F) -> Result<R, ApiKeyError>
    where
        F: FnOnce(&ApiKeyDb) -> Result<R, ApiKeyError>,
    {
        let guard = self.db.read();
        f(&guard)
    }

    /// Mint a fresh scope-bound API key. Returns the raw secret bytes
    /// to surface once to the operator (never stored).
    #[allow(clippy::too_many_arguments)]
    pub fn mint(
        &self,
        org_id: [u8; 16],
        user_id: [u8; 16],
        namespace: String,
        space_id: [u8; 16],
        permissions: u32,
        may_act: Vec<String>,
        now_unix_nanos: u64,
    ) -> Result<MintedKey, ApiKeyError> {
        self.mint_with_space_name(
            org_id,
            user_id,
            namespace,
            space_id,
            None,
            permissions,
            may_act,
            now_unix_nanos,
        )
    }

    /// Mint a key and retain `space_name` only when it derives the exact
    /// bound namespace and space identity.
    #[allow(clippy::too_many_arguments)]
    pub fn mint_with_space_name(
        &self,
        org_id: [u8; 16],
        user_id: [u8; 16],
        namespace: String,
        space_id: [u8; 16],
        space_name: Option<String>,
        permissions: u32,
        may_act: Vec<String>,
        now_unix_nanos: u64,
    ) -> Result<MintedKey, ApiKeyError> {
        // 32 bytes of CSPRNG output. Concatenate two v7 UUIDs and run
        // them through BLAKE3 to bleach the embedded timestamp and
        // version bits out of the secret.
        let mut buf = [0u8; 32];
        buf[..16].copy_from_slice(uuid::Uuid::now_v7().as_bytes());
        buf[16..].copy_from_slice(uuid::Uuid::now_v7().as_bytes());
        let secret = *blake3::hash(&buf).as_bytes();
        let mut guard = self.db.write();
        let wtxn = guard.write_txn()?;
        let row = api_key_create(
            &wtxn,
            &secret,
            org_id,
            user_id,
            namespace,
            space_id,
            permissions,
            may_act,
            now_unix_nanos,
        )?;
        let row = row.with_space_name(space_name);
        if row.space_name().is_some() {
            let mut table = wtxn.open_table(API_KEYS_TABLE)?;
            table.insert(&row.key_hash, &row)?;
        }
        wtxn.commit()?;
        Ok(MintedKey {
            secret_bytes: Zeroizing::new(secret.to_vec()),
            key_hash: row.key_hash,
        })
    }

    /// Revoke a key by its hashed identifier. Idempotent.
    pub fn revoke(&self, key_hash: &[u8; 32]) -> Result<bool, ApiKeyError> {
        let mut guard = self.db.write();
        let wtxn = guard.write_txn()?;
        let found = api_key_revoke(&wtxn, key_hash)?;
        wtxn.commit()?;
        Ok(found)
    }

    /// List every key issued to `space_id`. Returns the rows verbatim
    /// — admin views should redact `key_hash` if surfacing publicly.
    pub fn list_for_space(
        &self,
        space_id: &[u8; 16],
    ) -> Result<Vec<brain_metadata::tables::api_keys::ApiKeyRow>, ApiKeyError> {
        let guard = self.db.read();
        let rtxn = guard.read_txn()?;
        api_key_list_for_space(&rtxn, space_id)
    }

    /// Report whether the key identified by `key_hash` is still active
    /// (present in the store and not revoked).
    ///
    /// This is the cheap read the connection layer uses for its live,
    /// bounded-staleness revocation re-check: keys are validated in full at
    /// AUTH, but a long-lived connection could outlive a mid-session revoke,
    /// so we re-look-up the row by its hash periodically. Callers are
    /// fail-closed — a missing row (`Ok(false)`), a revoked row
    /// (`Ok(false)`), or a storage error (`Err`) must all deny access.
    pub fn is_key_active(&self, key_hash: &[u8; 32]) -> Result<bool, ApiKeyError> {
        let guard = self.db.read();
        let rtxn = guard.read_txn()?;
        match api_key_lookup_by_hash(&rtxn, key_hash)? {
            Some(row) => Ok(!row.revoked),
            None => Ok(false),
        }
    }

    /// Look up a secret. Returns `None` when the secret hashes to a row
    /// that doesn't exist.
    pub fn lookup(
        &self,
        secret: &[u8],
    ) -> Result<Option<brain_metadata::tables::api_keys::ApiKeyRow>, ApiKeyError> {
        let guard = self.db.read();
        let rtxn = guard.read_txn()?;
        api_key_lookup_by_secret(&rtxn, secret)
    }
}

/// Result of a successful [`AuthStore::mint`] call.
#[derive(Debug)]
pub struct MintedKey {
    /// Raw 32-byte secret. Surfaced once to the operator; the server
    /// retains only the hash, and this copy clears itself on drop so the
    /// secret does not outlive the mint reply.
    pub secret_bytes: Zeroizing<Vec<u8>>,
    /// BLAKE3 of `secret_bytes`, also the primary-key identifier.
    pub key_hash: [u8; 32],
}

impl MintedKey {
    /// `brain_<base64url(secret)>` — the canonical display form.
    #[must_use]
    pub fn formatted(&self) -> String {
        use base64::engine::general_purpose::URL_SAFE_NO_PAD;
        use base64::Engine as _;
        format!(
            "brain_{}",
            URL_SAFE_NO_PAD.encode(self.secret_bytes.as_slice())
        )
    }
}

/// Parse the canonical `brain_<base64url(secret)>` display form back to
/// the raw 32-byte secret. Returns `None` on a malformed string.
#[must_use]
pub fn parse_formatted_key(s: &str) -> Option<Vec<u8>> {
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use base64::Engine as _;
    let body = s.strip_prefix("brain_")?;
    URL_SAFE_NO_PAD.decode(body).ok()
}

/// Resolve the AUTH frame into a [`RequestScope`].
///
/// The AUTH MUST carry a valid `Token` whose hash maps to a non-revoked
/// row in the store. Any other method (mTLS), a missing/empty token, an
/// unknown key, or a revoked key is rejected — identity is the credential.
pub fn derive_scope_from_handshake(
    auth: &AuthPayload,
    store: &Arc<AuthStore>,
) -> Result<RequestScope, AuthError> {
    let token = match (&auth.method, &auth.credentials) {
        (AuthMethod::Token, AuthCredentials::Token(bytes)) => bytes.as_slice(),
        (AuthMethod::Mtls, _) | (_, AuthCredentials::Mtls(_)) => {
            return Err(AuthError::UnsupportedMethod);
        }
    };
    if token.is_empty() {
        return Err(AuthError::Missing);
    }

    // The credential clients present is the canonical `brain_<base64url>` form
    // the admin mint hands out, sent verbatim. Decode it to the raw secret
    // before hashing — the store keys on BLAKE3(secret_bytes), not the display
    // string. Fall back to the raw bytes for a caller that presents the
    // pre-decoded secret directly.
    let decoded = std::str::from_utf8(token)
        .ok()
        .and_then(parse_formatted_key);
    let secret: &[u8] = decoded.as_deref().unwrap_or(token);

    let row = store.lookup(secret)?.ok_or(AuthError::Unknown)?;
    if row.revoked {
        warn!(key_hash = %hex32(&row.key_hash), "revoked key presented at AUTH");
        return Err(AuthError::Revoked);
    }
    debug!(
        key_hash = %hex32(&row.key_hash),
        space_id = ?row.space_id,
        namespace = %row.namespace,
        "AUTH resolved scope from API key",
    );
    let _ = hash_secret(secret); // exercise the import in release builds
    Ok(RequestScope::from_resolved(
        ResolvedScope::from_row(&row),
        row.space_name().map(str::to_owned),
    ))
}

/// Lowercase-hex of a 32-byte hash; used for log fields.
#[must_use]
pub fn hex32(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> (tempfile::TempDir, Arc<AuthStore>) {
        let dir = tempfile::tempdir().unwrap();
        let s = AuthStore::open(dir.path().join("api_keys.redb")).unwrap();
        (dir, Arc::new(s))
    }

    fn space(byte: u8) -> [u8; 16] {
        let mut a = [0u8; 16];
        a[15] = byte;
        a
    }

    fn auth_token(secret: Vec<u8>) -> AuthPayload {
        AuthPayload {
            method: AuthMethod::Token,
            credentials: AuthCredentials::Token(secret),
        }
    }

    fn auth_mtls() -> AuthPayload {
        AuthPayload {
            method: AuthMethod::Mtls,
            credentials: AuthCredentials::Mtls(brain_protocol::connection::handshake::MtlsClaim {
                cert_fingerprint: [0u8; 32],
                asserted_subject: "CN=x".into(),
            }),
        }
    }

    #[test]
    fn rejects_missing_token() {
        let (_dir, store) = store();
        let err = derive_scope_from_handshake(&auth_token(Vec::new()), &store).unwrap_err();
        assert!(matches!(err, AuthError::Missing));
    }

    #[test]
    fn rejects_mtls_method() {
        let (_dir, store) = store();
        let err = derive_scope_from_handshake(&auth_mtls(), &store).unwrap_err();
        assert!(matches!(err, AuthError::UnsupportedMethod));
    }

    #[test]
    fn accepts_valid_api_key() {
        let (_dir, store) = store();
        let minted = store
            .mint(
                space(2),
                [0u8; 16],
                "acme".into(),
                space(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1_700_000_000_000_000_000,
            )
            .unwrap();
        let payload = auth_token(minted.secret_bytes.to_vec());
        let scope = derive_scope_from_handshake(&payload, &store).expect("accepts");
        assert_eq!(scope.namespace, "acme");
        assert_eq!(scope.space_id, SpaceId(uuid::Uuid::from_bytes(space(7))));
        assert_eq!(scope.space_name, None);
        assert_eq!(scope.to_caller([0u8; 16]).space_string, "");
        assert!(scope.permissions & bits::ENCODE != 0);
        assert!(scope.permissions & bits::ADMIN == 0);
        // The caller inherits the key's namespace; identity is the credential.
        assert_eq!(scope.to_caller([0u8; 16]).namespace, "acme");
    }

    #[test]
    fn api_keys_keep_only_a_name_that_derives_the_bound_scope() {
        let (_dir, store) = store();
        let name = "acme:worker";
        let bound_space: [u8; 16] = SpaceId::derive_from_string("acme", name).into();
        let named = store
            .mint_with_space_name(
                space(2),
                [0u8; 16],
                "acme".into(),
                bound_space,
                Some(name.into()),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        let named_scope =
            derive_scope_from_handshake(&auth_token(named.secret_bytes.to_vec()), &store).unwrap();
        assert_eq!(named_scope.space_name.as_deref(), Some(name));
        assert_eq!(named_scope.to_caller([0u8; 16]).space_string, name);

        let opaque = store
            .mint(
                space(2),
                [0u8; 16],
                "acme".into(),
                space(8),
                bits::STANDARD_SPACE,
                Vec::new(),
                2,
            )
            .unwrap();
        let opaque_scope =
            derive_scope_from_handshake(&auth_token(opaque.secret_bytes.to_vec()), &store).unwrap();
        assert_eq!(opaque_scope.space_name, None);

        let mismatched = store
            .mint_with_space_name(
                space(2),
                [0u8; 16],
                "acme".into(),
                space(9),
                Some(name.into()),
                bits::STANDARD_SPACE,
                Vec::new(),
                3,
            )
            .unwrap();
        let mismatched_scope =
            derive_scope_from_handshake(&auth_token(mismatched.secret_bytes.to_vec()), &store)
                .unwrap();
        assert_eq!(mismatched_scope.space_name, None);
    }

    #[test]
    fn accepts_formatted_api_key() {
        // The canonical credential clients present is the `brain_<base64url>`
        // display string the admin mint returns — verbatim, not pre-decoded.
        // The wire path must decode it before hashing, or every minted key is
        // rejected as unknown (the bug the docker e2e caught).
        let (_dir, store) = store();
        let minted = store
            .mint(
                space(2),
                [0u8; 16],
                "acme".into(),
                space(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1_700_000_000_000_000_000,
            )
            .unwrap();
        let payload = auth_token(minted.formatted().into_bytes());
        let scope = derive_scope_from_handshake(&payload, &store)
            .expect("the formatted brain_ token must resolve");
        assert_eq!(scope.namespace, "acme");
        assert_eq!(scope.space_id, SpaceId(uuid::Uuid::from_bytes(space(7))));
    }

    /// A bearer token resolves to the tenant that token was minted for, and
    /// to no other.
    ///
    /// The key row carries the namespace; this store keeps no namespace
    /// registry of its own, so the row is the only thing that can answer.
    #[test]
    fn two_tenants_tokens_resolve_to_two_tenants() {
        let (_dir, store) = store();
        let acme = store
            .mint(
                space(2),
                [0u8; 16],
                "acme".into(),
                space(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1_700_000_000_000_000_000,
            )
            .unwrap();
        let globex = store
            .mint(
                space(3),
                [0u8; 16],
                "globex".into(),
                space(8),
                bits::READ_ONLY,
                Vec::new(),
                1_700_000_000_000_000_000,
            )
            .unwrap();

        let resolved = |minted: &MintedKey| {
            derive_scope_from_handshake(&auth_token(minted.secret_bytes.to_vec()), &store)
                .expect("a minted key resolves")
        };

        let a = resolved(&acme);
        assert_eq!(a.namespace, "acme");
        assert_eq!(a.space_id, SpaceId(uuid::Uuid::from_bytes(space(7))));
        assert!(a.permissions & bits::ENCODE != 0);

        let g = resolved(&globex);
        assert_eq!(g.namespace, "globex");
        assert_eq!(g.space_id, SpaceId(uuid::Uuid::from_bytes(space(8))));
        assert!(
            g.permissions & bits::ENCODE == 0,
            "each token carries its own key's permissions, not its neighbour's",
        );

        assert_ne!(a.key_hash, g.key_hash);

        // Revoking one tenant's key leaves the other's serving.
        assert!(store.revoke(&acme.key_hash).unwrap());
        assert!(!store.is_key_active(&acme.key_hash).unwrap());
        assert!(store.is_key_active(&globex.key_hash).unwrap());
        assert_eq!(resolved(&globex).namespace, "globex");
    }

    #[test]
    fn rejects_unknown_key() {
        let (_dir, store) = store();
        let payload = auth_token(b"never-minted".to_vec());
        let err = derive_scope_from_handshake(&payload, &store).unwrap_err();
        assert!(matches!(err, AuthError::Unknown));
    }

    #[test]
    fn rejects_revoked_key() {
        let (_dir, store) = store();
        let minted = store
            .mint(
                space(2),
                [0u8; 16],
                "acme".into(),
                space(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        assert!(store.revoke(&minted.key_hash).unwrap());
        let payload = auth_token(minted.secret_bytes.to_vec());
        let err = derive_scope_from_handshake(&payload, &store).unwrap_err();
        assert!(matches!(err, AuthError::Revoked));
    }

    #[test]
    fn is_key_active_tracks_revocation() {
        // The live re-check reads the store by key hash: active before
        // revoke, inactive after, and inactive for a hash that was never
        // minted (fail-closed on an unknown key).
        let (_dir, store) = store();
        let minted = store
            .mint(
                space(2),
                [0u8; 16],
                "acme".into(),
                space(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        assert!(store.is_key_active(&minted.key_hash).unwrap());
        assert!(store.revoke(&minted.key_hash).unwrap());
        assert!(!store.is_key_active(&minted.key_hash).unwrap());
        assert!(!store.is_key_active(&[0xABu8; 32]).unwrap());
    }

    #[test]
    fn resolves_space_from_key() {
        // The resolved scope's space comes entirely from the API key row.
        let (_dir, store) = store();
        let key_space = space(7);
        let minted = store
            .mint(
                space(2),
                [0u8; 16],
                "acme".into(),
                key_space,
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        let payload = auth_token(minted.secret_bytes.to_vec());
        let scope = derive_scope_from_handshake(&payload, &store).unwrap();
        assert_eq!(scope.space_id, SpaceId(uuid::Uuid::from_bytes(key_space)));
    }

    #[test]
    fn memories_caller_key_id() {
        let (_dir, store) = store();
        let mint = |namespace: &str, space_id, permissions, may_act| {
            store
                .mint(
                    space(2),
                    [0; 16],
                    namespace.into(),
                    space_id,
                    permissions,
                    may_act,
                    1_700_000_000_000_000_000,
                )
                .expect("mint fixture key")
        };
        let target = selector(bits::STANDARD_SPACE);
        let principal = mint(
            "svc",
            space(9),
            bits::ACT_AS | bits::STANDARD_SPACE,
            vec![target.namespace.clone()],
        );
        let target_key = mint(
            &target.namespace,
            SpaceId::derive_from_string(&target.namespace, &target.space)
                .0
                .into_bytes(),
            bits::STANDARD_SPACE,
            Vec::new(),
        );
        let authenticate = |key: &MintedKey| {
            derive_scope_from_handshake(&auth_token(key.secret_bytes.to_vec()), &store)
                .expect("authenticate fixture key")
        };
        let scope = authenticate(&principal);
        let id = scope.to_caller([1; 16]).key_id().expect("principal key ID");
        assert_eq!(
            authenticate(&principal).to_caller([2; 16]).key_id(),
            Some(id)
        );
        let target_id = authenticate(&target_key)
            .to_caller([3; 16])
            .key_id()
            .expect("target key ID");
        assert_ne!(id, target_id);
        let delegated = scope
            .to_effective_caller(&target, [1; 16])
            .expect("build delegated caller");
        assert_eq!(delegated.namespace, target.namespace);
        assert_eq!(delegated.key_id(), Some(id));
        let expected = blake3::derive_key("brain api key id", &principal.key_hash);
        assert_eq!(id.as_bytes(), &expected[..16]);
        assert_ne!(id.as_bytes(), &principal.key_hash[..16]);
        assert_eq!(brain_ops::RequestCaller::for_tests().key_id(), None);
    }

    fn delegator(permissions: u32) -> RequestScope {
        RequestScope {
            space_id: SpaceId(uuid::Uuid::from_bytes(space(9))),
            org_id: [0u8; 16],
            user_id: [0u8; 16],
            namespace: "svc".into(),
            space_name: None,
            permissions,
            may_act: vec!["*".into()],
            key_hash: [0u8; 32],
            key_id: KeyId::derive(&[0; 32]),
        }
    }

    fn selector(grant: u32) -> brain_protocol::ActAs {
        brain_protocol::ActAs {
            namespace: "acme".into(),
            space: "acme:u1".into(),
            subject: String::new(),
            grant,
        }
    }

    #[test]
    fn effective_caller_refuses_invalid_namespace_names() {
        let svc = delegator(bits::ACT_AS | bits::STANDARD_SPACE);
        let too_long = "a".repeat(65);
        for namespace in ["", "Upper", "tenant/escape", "line\nbreak", &too_long] {
            let mut selected = selector(bits::STANDARD_SPACE);
            selected.namespace = namespace.to_owned();
            let error = svc
                .to_effective_caller(&selected, [0u8; 16])
                .expect_err("invalid namespace must not be materialized");
            assert!(error.contains("namespace"), "{namespace:?}: {error}");
        }
    }

    #[test]
    fn auth_scope_act_as_carries_a_bound_name_only_for_the_same_effective_scope() {
        let mut scope = delegator(bits::ACT_AS | bits::STANDARD_SPACE);
        scope.space_name = Some("svc:worker".into());
        let mut same = selector(bits::STANDARD_SPACE);
        same.namespace = "svc".into();
        same.space.clear();
        let inherited = scope
            .to_effective_caller(&same, [0u8; 16])
            .expect("valid same-namespace selector");
        assert_eq!(inherited.space_string, "svc:worker");

        let mut other = same;
        other.namespace = "other".into();
        let delegated = scope
            .to_effective_caller(&other, [0u8; 16])
            .expect("valid other-namespace selector");
        assert!(delegated.space_string.is_empty());
    }

    /// A selector naming an end user yields a caller whose rows belong to
    /// that end user, derived inside the effective `(namespace, space)`.
    ///
    /// And naming one is a data-partitioning claim only: the permissions are
    /// the grant's and nothing else, so a subject buys no capability.
    #[test]
    fn a_selector_naming_a_subject_derives_it_inside_the_effective_scope() {
        let svc = delegator(bits::ACT_AS | bits::STANDARD_SPACE);
        let mut named = selector(bits::STANDARD_SPACE);
        named.subject = "end-user-42".into();

        let caller = svc
            .to_effective_caller(&named, [0u8; 16])
            .expect("a printable-ASCII subject");
        let expected = brain_core::SubjectId::derive_from_string(
            "acme",
            SpaceId::derive_from_string("acme", "acme:u1"),
            "end-user-42",
        )
        .unwrap();
        assert_eq!(caller.mention_subject(), Some(expected));
        assert_eq!(
            caller.permissions,
            bits::STANDARD_SPACE,
            "a subject widens no capability"
        );

        // Two end users over one service principal are two writer channels,
        // so their conflicting claims dispute rather than supersede.
        let mut other = named.clone();
        other.subject = "end-user-43".into();
        let second = svc
            .to_effective_caller(&other, [0u8; 16])
            .expect("a printable-ASCII subject");
        assert_ne!(caller.writer_channel(), second.writer_channel());
    }

    /// The engine validates the subject itself. The edge validates it too,
    /// and that is exactly why this cannot rely on it: a value reshaped to
    /// fit would name a different end user, whose rows the caller could
    /// never reach again nor erase.
    #[test]
    fn a_subject_that_is_not_a_subject_is_refused_rather_than_coerced() {
        let svc = delegator(bits::ACT_AS | bits::STANDARD_SPACE);
        for bad in [
            "end user 42".to_string(),
            "end\tuser".to_string(),
            "é".to_string(),
            "u".repeat(brain_core::SubjectId::MAX_NAME_BYTES + 1),
        ] {
            let mut named = selector(bits::STANDARD_SPACE);
            named.subject = bad.clone();
            let err = svc
                .to_effective_caller(&named, [0u8; 16])
                .expect_err("this names no subject");
            assert!(err.starts_with("act_as: "), "{bad:?} → {err}");
        }
    }

    /// There is no floor. A delegation that names nothing receives nothing,
    /// however powerful the delegator is — so a caller that wants the
    /// standard space set must name it in `act_as.grant`.
    #[test]
    fn a_delegation_that_names_nothing_receives_nothing() {
        let full = delegator(bits::FULL | bits::ACT_AS | bits::RESOLVE);
        let caller = full
            .to_effective_caller(&selector(0), [0u8; 16])
            .expect("a selector naming no subject");
        assert_eq!(
            caller.permissions, 0,
            "a zero grant must yield zero permissions, not a standard-space floor"
        );
        assert_eq!(caller.namespace, "acme");
        assert_eq!(act_as_grant_violation(bits::FULL | bits::ACT_AS, 0), None);
    }

    /// Naming the standard set is how a delegation gets it.
    #[test]
    fn a_delegation_naming_the_standard_set_receives_exactly_it() {
        let full = delegator(bits::FULL | bits::ACT_AS);
        let caller = full
            .to_effective_caller(&selector(bits::STANDARD_SPACE), [0u8; 16])
            .expect("a selector naming no subject");
        assert_eq!(caller.permissions, bits::STANDARD_SPACE);
    }

    /// The exploit the removed floor allowed: a read-only delegator could
    /// produce a delegate that writes, forgets and links. The grant is the
    /// intersection now, so the delegate is a subset of its delegator on
    /// every input.
    #[test]
    fn a_delegated_identity_is_never_a_superset_of_its_delegator() {
        let read_only = delegator(bits::RECALL | bits::ACT_AS);
        for grant in [
            0,
            bits::STANDARD_SPACE,
            bits::DELEGABLE,
            bits::ALL,
            u32::MAX,
        ] {
            let caller = read_only
                .to_effective_caller(&selector(grant), [0u8; 16])
                .expect("a selector naming no subject");
            assert_eq!(
                caller.permissions & !read_only.permissions,
                0,
                "grant {grant:#x} escaped the delegator's ceiling"
            );
            assert_eq!(
                caller.permissions & (bits::ENCODE | bits::FORGET | bits::LINK),
                0,
                "grant {grant:#x} manufactured write bits a RECALL-only delegator never held"
            );
        }
    }

    /// A granted delegable bit the delegator holds is the delegate's whole
    /// permission set — nothing more is added.
    #[test]
    fn a_delegate_receives_exactly_the_granted_delegable_bits() {
        let svc =
            delegator(bits::ACT_AS | bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD | bits::ADMIN);
        let su = svc
            .to_effective_caller(&selector(bits::SCHEMA_UPLOAD), [0u8; 16])
            .expect("a selector naming no subject");
        assert_eq!(su.permissions, bits::SCHEMA_UPLOAD);
        let both = svc
            .to_effective_caller(&selector(bits::DELEGABLE), [0u8; 16])
            .expect("a selector naming no subject");
        assert_eq!(
            both.permissions,
            bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD,
            "the delegate gets the delegable bits the delegator actually holds,              and SCHEMA_UPLOAD/STANDARD_SPACE are all of them here"
        );
        assert_eq!(
            act_as_grant_violation(svc.permissions, svc.permissions & bits::DELEGABLE),
            None,
            "naming exactly the delegable bits the delegator holds is an acceptable grant"
        );
        // `DELEGABLE` is the bit space's delegable set, not this delegator's.
        // It names RESOLVE, which `svc` does not hold, so granting it
        // wholesale is refused on the ceiling and not on delegability — and
        // the refusal has to say which of the two it was, because they send a
        // reader to different places.
        assert_eq!(
            act_as_grant_violation(svc.permissions, bits::DELEGABLE),
            Some("act_as: grant exceeds the connection principal's own permissions"),
            "a grant naming a delegable bit the delegator lacks exceeds its ceiling"
        );
        assert_eq!(
            svc.to_effective_caller(&selector(bits::DELEGABLE), [0u8; 16])
                .expect("a selector naming no subject")
                .permissions
                & bits::RESOLVE,
            0,
            "and the constructor masks it off even if that check were skipped"
        );
    }

    /// A delegator without a bit cannot grant it: the dispatch check rejects
    /// it, and the constructor masks it off even if that check were skipped.
    #[test]
    fn delegator_cannot_grant_a_bit_it_lacks() {
        let svc = delegator(bits::ACT_AS | bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD);
        assert!(act_as_grant_violation(svc.permissions, bits::ADMIN).is_some());
        let caller = svc
            .to_effective_caller(&selector(bits::ADMIN), [0u8; 16])
            .expect("a selector naming no subject");
        assert_eq!(caller.permissions & bits::ADMIN, 0);
        assert_eq!(caller.permissions, 0);
    }

    /// ADMIN mints and revokes keys, so a delegate holding it could issue
    /// itself a credential its delegator never authorized. It never survives
    /// a hop — not on the first, and not on a re-delegation.
    #[test]
    fn admin_never_survives_a_delegation_hop() {
        let root = delegator(bits::FULL | bits::ACT_AS | bits::RESOLVE);
        assert_eq!(root.permissions & bits::ADMIN, bits::ADMIN);
        for grant in [bits::ADMIN, bits::ALL, u32::MAX, bits::FULL] {
            let hop1 = root
                .to_effective_caller(&selector(grant), [0u8; 16])
                .expect("a selector naming no subject");
            assert_eq!(
                hop1.permissions & bits::ADMIN,
                0,
                "ADMIN survived hop 1 under grant {grant:#x}"
            );
            // Re-delegation re-enters the same formula with the delegated
            // bits as the ceiling, so a bit lost at hop 1 stays lost.
            let hop2 = bits::delegated_permissions(hop1.permissions, u32::MAX);
            assert_eq!(hop2 & bits::ADMIN, 0, "ADMIN reappeared at hop 2");
            assert_eq!(hop2 & bits::ACT_AS, 0, "ACT_AS reappeared at hop 2");
        }
    }

    /// ACT_AS (and any other non-delegable bit) is never inheritable.
    #[test]
    fn non_delegable_bits_are_rejected_and_masked() {
        let svc = delegator(bits::FULL | bits::ACT_AS);
        for bad in [bits::ACT_AS, bits::LLM_CREDENTIAL, 1 << 31] {
            assert!(
                act_as_grant_violation(svc.permissions, bad).is_some(),
                "{bad:#x}"
            );
            let caller = svc
                .to_effective_caller(&selector(bad), [0u8; 16])
                .expect("a selector naming no subject");
            assert_eq!(caller.permissions, 0, "{bad:#x}");
        }
    }

    /// `RESOLVE` is delegable, but only when the delegator holds it and the
    /// delegation names it — and the AUTH_OK projection reports it, so a
    /// client can tell before it tries.
    #[test]
    fn resolve_is_delegable_only_when_held_and_named() {
        let with = delegator(bits::ACT_AS | bits::RESOLVE | bits::RECALL);
        assert_eq!(
            with.to_effective_caller(&selector(bits::RESOLVE), [0u8; 16])
                .expect("a selector naming no subject")
                .permissions,
            bits::RESOLVE
        );
        assert_eq!(
            with.to_effective_caller(&selector(bits::RECALL), [0u8; 16])
                .expect("a selector naming no subject")
                .permissions
                & bits::RESOLVE,
            0,
            "RESOLVE must not ride along on a grant that did not name it"
        );
        let without = delegator(bits::ACT_AS | bits::RECALL);
        assert_eq!(
            without
                .to_effective_caller(&selector(bits::RESOLVE), [0u8; 16])
                .expect("a selector naming no subject")
                .permissions
                & bits::RESOLVE,
            0,
            "a delegator without RESOLVE cannot hand it out"
        );
    }

    #[test]
    fn permissions_project_onto_wire_shape() {
        let scope = RequestScope::from_resolved(
            ResolvedScope {
                key_hash: [0u8; 32],
                org_id: [0u8; 16],
                user_id: [0u8; 16],
                namespace: "n".into(),
                space_id: space(1),
                permissions: bits::ENCODE | bits::RECALL,
                may_act: Vec::new(),
            },
            None,
        );
        let p = scope.to_space_permissions();
        assert!(p.can_encode);
        assert!(p.can_recall);
        assert!(p.can_plan);
        assert!(p.can_reason);
        assert!(!p.can_forget);
        assert!(!p.can_admin);
        assert!(!p.can_resolve);

        let resolver = RequestScope::from_resolved(
            ResolvedScope {
                key_hash: [0u8; 32],
                org_id: [0u8; 16],
                user_id: [0u8; 16],
                namespace: "n".into(),
                space_id: space(1),
                permissions: bits::RECALL | bits::RESOLVE,
                may_act: Vec::new(),
            },
            None,
        );
        assert!(
            resolver.to_space_permissions().can_resolve,
            "AUTH_OK must report RESOLVE, or a client cannot tell it may move a claim's currency"
        );
    }

    #[test]
    fn minted_key_round_trips_through_formatted() {
        let (_dir, store) = store();
        let minted = store
            .mint(
                space(1),
                [0u8; 16],
                "n".into(),
                space(1),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        let formatted = minted.formatted();
        assert!(formatted.starts_with("brain_"));
        let parsed = parse_formatted_key(&formatted).unwrap();
        assert_eq!(parsed, *minted.secret_bytes);
    }

    /// The raw secret a mint hands back is held in a wrapper that clears
    /// itself on drop, so it does not linger in freed memory after the
    /// operator has been shown it once.
    #[test]
    fn minted_secret_is_held_in_a_self_clearing_wrapper() {
        fn secret_of(minted: &MintedKey) -> &Zeroizing<Vec<u8>> {
            &minted.secret_bytes
        }

        let (_dir, store) = store();
        let minted = store
            .mint(
                space(1),
                [0u8; 16],
                "n".into(),
                space(1),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        assert_eq!(secret_of(&minted).len(), 32);
    }
}
