//! # brain-llm
//!
//! LLM transport clients for Brain's LLM extractor tier and supersession
//! judge.
//!
//! ## Module map
//!
//! - [`types`] — provider-agnostic `LlmMessage` / `LlmRequest` /
//!   `LlmResponse` / `LlmRole` / `SystemBlock`.
//! - [`client`] — `LlmClient` trait + `LlmFuture`.
//! - [`egress`] — where a tenant's provider endpoint may be reached: the
//!   address classes every HTTP client in this crate refuses as the
//!   connection is made, and the ranges an operator has widened.
//! - [`error`] — `LlmError` taxonomy.
//! - [`admission`] — the one byte budget derivation runs inside, drawn on by
//!   both provider payloads and the preparation stage that feeds them.
//! - [`inflight`] — what that budget is currently spent on, metered apart by
//!   shape.
//! - [`prep`] — `PrepWorkload` + `prep_bytes`: what a batch's preparation
//!   stage will hold, described in counts and lengths so the estimate does not
//!   drag the pipeline's types into this crate.
//! - [`pricing`] — `ModelPricing`: the published per-model provider rates, and
//!   the one place a billed call becomes a dollar figure.
//! - [`router`] — `ModelRouter` + `Provider` (maps model id → provider).
//! - [`resolver`] — `LlmCredentialResolver` (maps namespace → credential),
//!   plus `CredentialScope` for cache-key isolation. The production
//!   implementation lives in `brain-server`, over Brain's own credential
//!   store; the two resolvers here serve one client to every namespace and
//!   exist for tests and for embedding a hand-built client.
//! - [`embedding`] — `ApiDispatcher` + `OpenAiEmbeddings` + `EmbedEndpoint`: a
//!   `brain_embed::Dispatcher` whose model is served by an OpenAI-compatible
//!   endpoint at an operator-declared host, on the same runtime completions
//!   use. Local CPU embedding stays the default; this is the option an
//!   operator turns on.
//! - [`providers`] — concrete impls (`AnthropicClient`, `OpenAIClient`).
//!   Their HTTP and the hosted embedder's run on one runtime, built at the
//!   width [`brain_core::bounds`] resolved for it and counted against the
//!   shard executors and the other runtime tiers. The module also holds the
//!   bounded pool of endpoint transports every tenant's client is built
//!   over, the per-tenant ceiling each call is held to, and `negotiation` —
//!   what a model will accept, learned from the features it refuses and
//!   remembered per provider and model for the life of the process.

#![allow(
    clippy::module_name_repetitions,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc
)]
#![forbid(unsafe_code)]

pub mod admission;
pub mod client;
mod credential_probe;
pub mod egress;
pub mod embedding;
pub mod error;
pub mod inflight;
pub mod prep;
pub mod pricing;
mod provider_http;
pub mod providers;
pub mod resolver;
pub mod router;
pub mod types;

pub use client::LlmClient;
pub use credential_probe::{probe_chat_credential, ChatProbeDialect, CredentialProbeOutcome};
pub use egress::{EgressDenied, EgressPolicy, EgressResolver};
pub use embedding::{
    probe_endpoint, ApiDispatcher, AuthScheme, CheckedBaseUrl, EmbedEndpoint, EmbedRequestLimits,
    EmbedTransport, EmbeddingProvider, EndpointError, IdentityError, KeyCheck, OpenAiEmbeddings,
    ProbedCapabilities, RequestLimitOverride, ReqwestTransport, SpaceAgreement,
    VectorSpaceIdentity, VectorSpaceReference, IDENTITY_COSINE_FLOOR, IDENTITY_PROBE_INPUTS,
    OPENAI_REQUEST_LIMITS,
};
pub use error::{FailureClass, LlmError};
pub use pricing::ModelPricing;
pub use provider_http::PROVIDER_READ_IDLE;
pub use providers::{AnthropicClient, ClientPool, OpenAIClient, TenantGate, TenantSlot};
pub use resolver::{
    CredentialFuture, CredentialOutcome, CredentialScope, FixedResolver, LlmCredentialResolver,
    ResolvedCredential, RouterResolver,
};
pub use router::{ModelRouter, Provider};
pub use types::{LlmMessage, LlmRequest, LlmResponse, LlmRole};
