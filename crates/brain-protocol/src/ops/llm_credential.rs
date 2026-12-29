//! LLM_CREDENTIAL_PUT / GET / DELETE / VERIFY — a tenant's own provider key.
//!
//! Brain's extraction and HyPE stages call an LLM, and the call bills to the
//! key registered here. A deployment holds no key of its own: until a tenant
//! registers one, writes still land and the non-model derivation stages still
//! run, and the model stages report that the namespace has no credential.
//!
//! # The asymmetry is the contract
//!
//! A plaintext key goes **in** exactly once, on [`LlmCredentialPutRequest`].
//! Nothing that comes back out can reconstruct it: a read answers with the
//! dialect, endpoint, label, model and a display fingerprint, because once
//! sealed the key is only ever opened to sign an outbound provider call.
//!
//! # Where a credential lands
//!
//! A credential belongs to a namespace, and there is no narrower scope to
//! choose: derivation resolves the key for the namespace that owns the memory
//! being processed, so a key installed against a single space could never be
//! the one a write consults. These requests therefore carry no scope selector
//! — one was offered briefly and could only ever be refused, which left a
//! field whose single other value was a trap.

use crate::ops::memory::ActAs;

/// What a read reports about an installed credential.
///
/// Carries no key material. The fingerprint is a display-safe tail, enough to
/// tell which key is installed and too little to narrow a search for the rest.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LlmCredentialView {
    /// The wire dialect: `"openai"` or `"anthropic"`.
    pub kind: String,
    /// The tenant's own label for this credential, shown back to them.
    pub provider: String,
    /// The endpoint requests are sent to.
    pub base_url: String,
    /// The model extraction and HyPE run on, so the work is always billed to
    /// something this key can pay for.
    pub model: String,
    /// Display-safe tail of the key (e.g. `…4f2a`).
    pub fingerprint: String,
    pub created_at_unix_nanos: u64,
    /// Always `false`: a credential belongs to a namespace and there is no
    /// narrower scope for a read to resolve from.
    pub inherited: bool,
}

// ============================================================
// LLM_CREDENTIAL_PUT
// ============================================================

/// `LLM_CREDENTIAL_PUT_REQ`. Registers or replaces the authenticated
/// namespace's key, or updates the model of the installed credential.
///
/// The only wire shape that carries a plaintext provider key. Brain seals it
/// on arrival, bound to the namespace and provider, and the plaintext is not
/// retained.
#[derive(Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmCredentialPutRequest {
    /// The wire dialect this endpoint speaks: `"openai"` or `"anthropic"`.
    /// It decides how the request is framed and how the key is presented,
    /// and nothing else.
    pub kind: String,
    /// The tenant's own label for this credential, free text, shown back to
    /// them.
    pub provider: String,
    /// Everything a request path is appended to, e.g.
    /// `https://acme-eu.openai.azure.example/openai/v1`.
    /// A model-only update must identify the installed endpoint.
    pub base_url: String,
    /// Model this key should serve (e.g. `gpt-4.1-mini`, `claude-haiku-4-5`).
    pub model: String,
    /// Omit to change only the model of the matching installed credential.
    /// A supplied key is sealed on arrival and never returned.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub api_key: Option<String>,
    /// Optional effective identity, on behalf of the authenticated
    /// connection principal. See [`ActAs`].
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// Redacting `Debug`, written by hand rather than derived.
///
/// A derived `Debug` on this type is one tracing call away from putting a live
/// provider key in a log file, and request logging is exactly the kind of
/// thing added later by someone who has not read this file.
impl std::fmt::Debug for LlmCredentialPutRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlmCredentialPutRequest")
            .field("kind", &self.kind)
            .field("provider", &self.provider)
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &"[redacted]")
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LlmCredentialPutResponse {
    /// The wire dialect used by the credential.
    pub kind: String,
    /// The tenant's own label for this credential.
    pub provider: String,
    /// The endpoint requests are sent to.
    pub base_url: String,
    pub model: String,
    pub fingerprint: String,
    pub created_at_unix_nanos: u64,
    /// `true` when an installed credential was rotated or updated.
    pub replaced: bool,
}

// ============================================================
// LLM_CREDENTIAL_GET
// ============================================================

/// `LLM_CREDENTIAL_GET_REQ`. Reports the credential installed for the
/// authenticated namespace.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmCredentialGetRequest {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LlmCredentialGetResponse {
    /// `None` when the namespace has registered nothing. The model
    /// derivation stages are degraded in that state; the rest of Brain is
    /// unaffected.
    pub credential: Option<LlmCredentialView>,
}

// ============================================================
// LLM_CREDENTIAL_DELETE
// ============================================================

/// `LLM_CREDENTIAL_DELETE_REQ`. Removes the authenticated namespace's key.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmCredentialDeleteRequest {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LlmCredentialDeleteResponse {
    /// `false` when the namespace had no key installed. Reported rather than
    /// always succeeding, because a caller revoking during an incident needs
    /// to tell "revoked" from "there was nothing there".
    pub existed: bool,
}

// ============================================================
// LLM_CREDENTIAL_VERIFY
// ============================================================

/// How a registered key fared against its provider.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifyOutcome {
    /// The provider accepted the models request or fallback completion.
    Ok,
    Unauthorized,
    NotFound,
    Unreachable,
    RefusedByPolicy,
    TlsError,
    Timeout,
    RateLimited,
}

/// `LLM_CREDENTIAL_VERIFY_REQ`. Exercises the registered key against its
/// provider using the models endpoint, with a completion fallback.
///
/// This exists because the alternative first signal of a bad key is thin
/// recall, several derivation stages downstream, where nobody is looking.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmCredentialVerifyRequest {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LlmCredentialVerifyResponse {
    pub outcome: VerifyOutcome,
    /// The installed provider and model used for this check.
    pub provider: String,
    pub model: String,
    /// Brain's own description of the failure, drawn from a fixed set. Never
    /// the provider's words and never key material.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub detail: Option<String>,
}
