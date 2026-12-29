//! Tenant embedding credentials: the operator's provider registry, the
//! no-credential policy, and the verdict a registration probe reaches.
//!
//! Every write Brain accepts and every semantic read it serves costs one
//! embedding call, so under bring-your-own-key embedding throughput and cost
//! scale with the number of tenants rather than with the operator's own rate
//! limit.
//!
//! # A tenant brings a key, never a model
//!
//! A shard's HNSW indexes hold vectors from exactly one embedding model. The
//! arena binds one embedding-model fingerprint, `writer::submit` refuses a
//! vector produced by any other ahead of the WAL append, and the query path
//! refuses a cue embedded by any other. Those indexes hang off the shard, and
//! a shard hosts many tenants.
//!
//! So a tenant's credential names an entry in the operator's registry, and
//! that entry fixes the endpoint, the model and the width. The vector space
//! is not fixed by the entry and is not declared anywhere: it is measured
//! from the endpoint's own rows when the key is probed. Registration is
//! refused unless the measured space is the one this shard is bound to, and
//! refused when it could not be measured at all. Loosening that gate would
//! mix models in one index, and because the HNSW *edges* were built from
//! cross-model distances the damage reaches every co-tenant, including the
//! ones whose model was right. Only a rebuild repairs it.

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use brain_embed::Dispatcher;
use brain_metadata::llm_credential::LlmCredentialError;
use brain_protocol::ops::embed_credential::EmbedCredentialProbeOutcome;

/// One entry in the operator's embedding-provider registry.
///
/// Everything a tenant's key may not choose lives here, which is why the
/// registration request carries a name and nothing else. Which vector space
/// the entry's endpoint serves is not among them: that is measured from the
/// endpoint's rows at registration, never declared.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbedProvider {
    /// The registry name a credential refers to.
    pub name: String,
    /// Everything a request path is appended to, for the path that has to
    /// POST to this endpoint.
    pub base_url: String,
    /// The model this entry embeds with.
    pub model: String,
    /// The width of the vectors it returns.
    pub dimensions: usize,
}

/// The operator's embedding-provider registry, as the credential tier needs
/// to see it.
///
/// Resolution is `name -> capabilities`, which is the shape the registry
/// already has. [`Self::bound_vector_space`] is the one this shard's arena is
/// bound to — the value a tenant's endpoint must be measured to serve.
pub trait EmbedProviderRegistry: Send + Sync + fmt::Debug {
    /// The entry `name` refers to, or `None` when the operator has not
    /// configured one.
    fn provider(&self, name: &str) -> Option<EmbedProvider>;

    /// Every configured entry name, for naming the alternatives in a
    /// refusal.
    fn provider_names(&self) -> Vec<String>;

    /// The name of the vector space this shard's index holds.
    ///
    /// Measured from the operator endpoint's own rows on the boot that bound
    /// it, and recorded, so it does not move when a kernel or a precision
    /// changes the low bits of an answer.
    fn bound_vector_space(&self) -> String;
}

/// What to do with a write whose tenant has registered no embedding key.
///
/// This is an operator decision because the two settings move who pays, and
/// nothing in the engine can decide that.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NoEmbedCredentialPolicy {
    /// Embed on the operator's own key. The tenant can always write; the
    /// operator pays for the embedding and absorbs the rate limit. The
    /// default, because the alternative makes a deployment that has always
    /// worked start refusing every write the moment this tier is wired.
    #[default]
    FallbackToOperator,
    /// Refuse the write, naming the missing credential. The tenant pays for
    /// every embedding or stores nothing; the operator pays for none of it.
    /// Harsher than the chat tier's equivalent refusal, which only costs the
    /// tenant derivation.
    RefuseWrite,
}

/// Which key an embed will be billed to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmbedBilling {
    /// The tenant's own registered credential, resolved at this scope.
    Tenant {
        provider: String,
        /// The scope the credential was found at: the namespace base means
        /// it was inherited rather than owned by the caller's space.
        space: [u8; 16],
    },
    /// The operator's key, under [`NoEmbedCredentialPolicy::FallbackToOperator`].
    Operator,
}

/// Why tenant embedder resolution failed. Each cause omits credential and
/// endpoint material so it can be reported at the operation boundary.
#[derive(thiserror::Error)]
pub enum TenantEmbedderResolutionError {
    #[error("embedding credential lookup failed")]
    CredentialLookup(#[source] LlmCredentialError),
    #[error("embedding credential could not be opened")]
    CredentialOpen(#[source] LlmCredentialError),
    #[error("embedding credential changed during resolution")]
    CredentialChanged,
    #[error("embedding credential is invalid")]
    InvalidCredential(#[source] std::str::Utf8Error),
    #[error("embedding provider dialect is unsupported")]
    UnsupportedProvider,
    #[error("embedding endpoint is invalid: {0}")]
    InvalidEndpoint(&'static str),
    #[error("embedding transport is unavailable")]
    TransportUnavailable,
    #[error("embedding dispatcher could not be built")]
    DispatcherBuild,
}

impl fmt::Debug for TenantEmbedderResolutionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// Resolves the embedder a tenant's writes and reads should run through.
///
/// Returns a whole dispatcher rather than a key, exactly as the chat tier's
/// resolver returns a client rather than a key: the embedding surface then
/// needs no per-call credential argument, and a key never crosses a layer
/// that does not have to sign with it.
///
/// An implementation must only ever return a dispatcher whose fingerprint
/// matches the shard's bound model. That is what registration's vector-space
/// check establishes, and `writer::submit`'s embedding-model gate is what
/// catches an implementation that breaks the promise.
pub trait TenantEmbedderResolver: Send + Sync + fmt::Debug {
    /// The embedder for `namespace` in `space`, or `None` when the tenant has
    /// registered no embedding credential. Lookup and construction failures
    /// are returned to the caller.
    fn embedder_for(
        &self,
        namespace: &str,
        space: [u8; 16],
    ) -> Result<Option<Arc<dyn Dispatcher>>, TenantEmbedderResolutionError>;
}

/// Future returned by [`EmbedKeyProbe::probe`].
pub type ProbeFuture<'a> = Pin<Box<dyn Future<Output = EmbedProbeResult> + Send + 'a>>;

/// What exercising a candidate key against a provider's endpoint established.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbedProbeResult {
    /// How the provider answered the credential.
    pub outcome: EmbedCredentialProbeOutcome,
    /// The name of the vector space the endpoint's rows live in.
    ///
    /// A probe compares the endpoint's rows against this shard's bound
    /// reference set by cosine and reports the bound name when they are one
    /// space, so an endpoint serving the shard's model at another precision
    /// reports the shard's name rather than one of its own.
    ///
    ///
    /// `None` when nothing was measured — the provider refused the key, did
    /// not answer, or answered unstably. A registration whose vector space
    /// was not measured is refused; no space is assumed on the endpoint's
    /// behalf.
    pub vector_space: Option<String>,
}

/// Exercises a candidate key against a provider's endpoint at registration.
///
/// A probe runs before anything is stored, on a key that may be wrong, so an
/// implementation must survive a provider rejecting it.
pub trait EmbedKeyProbe: Send + Sync + fmt::Debug {
    /// Embed the fixed probe set with `api_key` and report how the provider
    /// answered and which vector space its rows live in.
    fn probe<'a>(&'a self, provider: &'a EmbedProvider, api_key: &'a str) -> ProbeFuture<'a>;
}

/// What a probe's outcome means for the registration.
///
/// The distinction that decides it is between a provider that condemned the
/// key and a provider that merely did not answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyVerdict {
    /// The provider served an embedding with this key. Register it.
    Usable,
    /// The provider condemned the key, or the key cannot reach the model this
    /// entry fixes. Refuse the registration — storing it would mean every
    /// subsequent write fails on a credential the tenant was told was good.
    Refused,
    /// The provider did not answer, or answered in a way that says nothing
    /// about the key: a rate limit, a timeout, a server fault. Register it.
    /// Refusing here would make a tenant's ability to install a perfectly
    /// good key depend on the provider's load at that moment.
    Inconclusive,
}

impl KeyVerdict {
    /// The verdict an outcome carries.
    #[must_use]
    pub const fn of(outcome: EmbedCredentialProbeOutcome) -> Self {
        match outcome {
            EmbedCredentialProbeOutcome::Ok => Self::Usable,
            EmbedCredentialProbeOutcome::Unauthorized
            | EmbedCredentialProbeOutcome::ModelUnavailable => Self::Refused,
            // A probe is run on a key the caller supplied, so there is always
            // a credential to verify; `NoCredential` can only mean the probe
            // could not establish anything.
            EmbedCredentialProbeOutcome::Unreachable
            | EmbedCredentialProbeOutcome::NoCredential => Self::Inconclusive,
        }
    }
}

/// How a provider's HTTP status maps onto a verification outcome.
///
/// Only 401 and 403 condemn a key. A 429 is the provider's rate limit and a
/// 5xx is its own fault; both say nothing about whether the key is good, and
/// treating either as a rejection would refuse a working key because the
/// provider was busy.
#[must_use]
pub const fn probe_outcome_for_status(status: u16) -> EmbedCredentialProbeOutcome {
    match status {
        200..=299 => EmbedCredentialProbeOutcome::Ok,
        401 | 403 => EmbedCredentialProbeOutcome::Unauthorized,
        // A provider reports an unknown or unentitled model as a bad request,
        // which is a different fix than a bad key: the operator's registry
        // entry names something this account cannot reach.
        400 | 404 => EmbedCredentialProbeOutcome::ModelUnavailable,
        _ => EmbedCredentialProbeOutcome::Unreachable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_authentication_refusal_condemns_a_key() {
        assert_eq!(
            KeyVerdict::of(probe_outcome_for_status(401)),
            KeyVerdict::Refused
        );
        assert_eq!(
            KeyVerdict::of(probe_outcome_for_status(403)),
            KeyVerdict::Refused
        );
    }

    #[test]
    fn a_rate_limit_does_not_condemn_a_key() {
        // The failure this prevents: a tenant installs a good key while their
        // provider account is busy and is told the key is bad.
        assert_eq!(
            probe_outcome_for_status(429),
            EmbedCredentialProbeOutcome::Unreachable
        );
        assert_eq!(
            KeyVerdict::of(probe_outcome_for_status(429)),
            KeyVerdict::Inconclusive
        );
    }

    #[test]
    fn a_provider_fault_does_not_condemn_a_key() {
        for status in [500u16, 502, 503, 504] {
            assert_eq!(
                KeyVerdict::of(probe_outcome_for_status(status)),
                KeyVerdict::Inconclusive,
                "status {status} says nothing about the key"
            );
        }
    }

    #[test]
    fn an_unreachable_model_is_refused_rather_than_stored() {
        assert_eq!(
            probe_outcome_for_status(404),
            EmbedCredentialProbeOutcome::ModelUnavailable
        );
        assert_eq!(
            KeyVerdict::of(probe_outcome_for_status(404)),
            KeyVerdict::Refused
        );
    }

    #[test]
    fn a_served_embedding_is_the_only_usable_verdict() {
        assert_eq!(
            KeyVerdict::of(probe_outcome_for_status(200)),
            KeyVerdict::Usable
        );
        for status in [401u16, 403, 404, 429, 500] {
            assert_ne!(
                KeyVerdict::of(probe_outcome_for_status(status)),
                KeyVerdict::Usable,
                "status {status} must not read as a proven key"
            );
        }
    }

    #[test]
    fn the_default_policy_keeps_an_existing_deployment_writing() {
        assert_eq!(
            NoEmbedCredentialPolicy::default(),
            NoEmbedCredentialPolicy::FallbackToOperator
        );
    }
}
