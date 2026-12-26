//! EMBED_CREDENTIAL_PUT / GET / DELETE — a tenant's own embedding key.
//!
//! Every write Brain accepts and every semantic read it serves costs one
//! embedding call. Under bring-your-own-key that call bills to the key
//! registered here, so a deployment's embedding throughput and cost scale
//! with the number of tenants rather than with the operator's own rate limit.
//!
//! # A tenant brings a key, never a model
//!
//! These shapes carry **no model and no dimension field**, and that is the
//! contract rather than an omission. A shard's HNSW indexes hold vectors from
//! exactly one embedding model: the arena binds one embedding-model
//! fingerprint, the writer refuses a vector produced by any other, and the
//! indexes are per-shard while a shard hosts many tenants. Two tenants on one
//! shard embedding with different models would build HNSW *edges* out of
//! cross-model distances, which degrades navigability for every co-tenant and
//! is repairable only by a rebuild.
//!
//! So [`EmbedCredentialPutRequest::provider`] names an entry in the
//! operator's embedding-provider registry, and the model, its width and its
//! vector space come from that entry. Registration is refused unless the
//! named provider's vector space is the one this shard's arena is bound to.
//!
//! # The asymmetry is the contract
//!
//! A plaintext key goes **in** exactly once, on
//! [`EmbedCredentialPutRequest`]. Nothing that comes back out can reconstruct
//! it: a read answers with the provider, the model, the vector space and a
//! display fingerprint.

use crate::ops::memory::ActAs;

/// What a read reports about an installed embedding credential.
///
/// Carries no key material. The fingerprint is a display-safe tail, enough to
/// tell which key is installed and too little to narrow a search for the rest.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EmbedCredentialView {
    /// The embedding provider registry entry this key authenticates against.
    pub provider: String,
    /// The embedding model that entry fixes. Reported so a tenant can see
    /// what their key pays for; never chosen by the tenant.
    pub model: String,
    /// The vector space the provider produces, which is the one this shard's
    /// index is bound to. Reported because it is the thing a tenant's key may
    /// not change.
    pub vector_space: String,
    /// Display-safe tail of the key (e.g. `…4f2a`).
    pub fingerprint: String,
    pub created_at_unix_nanos: u64,
    /// `true` when this answer came from the namespace base rather than the
    /// caller's own space, so a caller can tell an owned credential from an
    /// inherited one before deciding whether removing it affects other spaces.
    pub inherited: bool,
}

// ============================================================
// EMBED_CREDENTIAL_PUT
// ============================================================

/// `EMBED_CREDENTIAL_PUT_REQ`. Registers or replaces the authenticated
/// namespace's embedding key.
///
/// Brain seals the key on arrival, bound to the namespace, the provider and
/// the embedding purpose, and the plaintext is not retained.
#[derive(Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbedCredentialPutRequest {
    /// The name of an entry in the operator's embedding-provider registry.
    /// That entry fixes the endpoint, the model, the width and the vector
    /// space; this request chooses none of them.
    pub provider: String,
    /// The provider key. Sealed on arrival and never returned.
    pub api_key: String,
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
impl std::fmt::Debug for EmbedCredentialPutRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbedCredentialPutRequest")
            .field("provider", &self.provider)
            .field("api_key", &"[redacted]")
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EmbedCredentialPutResponse {
    pub provider: String,
    /// The model the registry entry fixes, so a tenant sees what their key
    /// will be billed for.
    pub model: String,
    /// The vector space the key was accepted against.
    pub vector_space: String,
    pub fingerprint: String,
    pub created_at_unix_nanos: u64,
    /// `true` when this displaced an embedding key already registered for
    /// this namespace, so a caller can tell a first registration from a
    /// rotation.
    pub replaced: bool,
    /// How the key fared against the provider at registration. A key is
    /// stored only when the provider did not condemn it, so this is `Ok` when
    /// the key was proven and `Unreachable` when the provider could not be
    /// asked — a tenant seeing `Unreachable` has a credential installed that
    /// nothing has yet verified.
    pub probe: EmbedCredentialProbeOutcome,
}

/// How an embedding credential fared during registration.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbedCredentialProbeOutcome {
    Ok,
    NoCredential,
    Unauthorized,
    ModelUnavailable,
    Unreachable,
}

// ============================================================
// EMBED_CREDENTIAL_GET
// ============================================================

/// `EMBED_CREDENTIAL_GET_REQ`. Reports the embedding credential the
/// authenticated namespace resolves.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbedCredentialGetRequest {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EmbedCredentialGetResponse {
    /// `None` when the namespace has registered no embedding key. Whether
    /// writes still land in that state is the operator's no-credential
    /// policy, not a property of this response.
    pub credential: Option<EmbedCredentialView>,
}

// ============================================================
// EMBED_CREDENTIAL_DELETE
// ============================================================

/// `EMBED_CREDENTIAL_DELETE_REQ`. Removes the authenticated namespace's
/// embedding key.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbedCredentialDeleteRequest {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EmbedCredentialDeleteResponse {
    /// `false` when the namespace had no embedding key installed. Reported
    /// rather than always succeeding, because a caller revoking during an
    /// incident needs to tell "revoked" from "there was nothing there".
    pub existed: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_put_request_carries_no_model_or_dimension_field() {
        // The safety property is structural: a tenant cannot name a model or
        // a width, so no request can ask one shard's index to hold vectors
        // from two models. A field added here would reopen that.
        let req = EmbedCredentialPutRequest {
            provider: "house-openai".into(),
            api_key: "sk-tenant-key".into(),
            act_as: None,
        };
        let encoded = serde_json::to_value(&req).unwrap();
        let fields: Vec<&String> = encoded.as_object().unwrap().keys().collect();
        assert!(
            !fields.iter().any(|f| f.as_str() == "model"),
            "a tenant must not be able to name an embedding model: {fields:?}"
        );
        assert!(
            !fields
                .iter()
                .any(|f| f.as_str() == "dimensions" || f.as_str() == "vector_space"),
            "a tenant must not be able to name a width or a vector space: {fields:?}"
        );
    }

    #[test]
    fn a_put_requests_debug_redacts_the_key() {
        let req = EmbedCredentialPutRequest {
            provider: "house-openai".into(),
            api_key: "sk-must-not-appear".into(),
            act_as: None,
        };
        let rendered = format!("{req:?}");
        assert!(!rendered.contains("sk-must-not-appear"), "{rendered}");
        assert!(rendered.contains("[redacted]"), "{rendered}");
    }
}
