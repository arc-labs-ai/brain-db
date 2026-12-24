//! Embedding served over an API.
//!
//! The embedder every deployment runs: a [`brain_embed::Dispatcher`] whose
//! model is served by an OpenAI-compatible endpoint, reached over HTTP on the
//! same runtime this crate's completions already run on.
//!
//! - [`endpoint`] — `EmbedEndpoint`: the one operator-declared endpoint,
//!   checked. It carries where to POST, what to ask for and how the credential
//!   is presented.
//! - [`probe`] — what only a live call can establish about that endpoint,
//!   measured once before the dispatcher is built.
//! - [`dispatcher`] — the `EmbeddingProvider` trait and `ApiDispatcher`,
//!   which owns everything that is the same whoever serves the model.
//! - [`openai`] — the OpenAI-shaped wire protocol. The protocol, not the host:
//!   OpenAI itself, a forwarding proxy, a gateway, vLLM and Ollama all answer
//!   it.
//! - [`request_limits`] — the operator's overrides of what one request may
//!   carry, per endpoint and model.
//! - [`transport`] — the HTTP round trip, behind a trait so the rest can be
//!   driven without a socket.
//!
//! ## The host is configuration
//!
//! No base URL is compiled in. An operator declares exactly one endpoint. A
//! credential is sent only over `https`, or over `http` to the loopback for a
//! local engine, and a redirect is never followed with the credential
//! attached.
//!
//! ## Switching an existing deployment
//!
//! An arena binds its embedding model on first boot and every layer above it
//! enforces that binding: a vector-bearing write whose fingerprint differs is
//! refused ahead of the WAL append, and a query embedded by another model
//! fails the semantic lane. Pointing a deployment that already holds data at a
//! hosted model therefore **refuses every write and fails every semantic
//! query**, by design. Switching needs a fresh data directory or a re-embed.
//!
//! Moving an existing hosted deployment to another host need not be a switch:
//! the new host is probed and, when its rows compare as the same space as the
//! set this deployment bound, the fingerprint does not change; see
//! [`identity::VectorSpaceReference`].

pub mod dispatcher;
pub mod endpoint;
pub mod identity;
pub mod openai;
pub mod probe;
mod provider_message;
pub mod request_limits;
mod tenant;
pub mod transport;

pub use dispatcher::{ApiDispatcher, EmbeddingProvider};
pub use endpoint::{AuthScheme, CheckedBaseUrl, EmbedEndpoint, EndpointError};
pub use identity::{
    IdentityError, SpaceAgreement, VectorSpaceIdentity, VectorSpaceReference,
    IDENTITY_COSINE_FLOOR, IDENTITY_PROBE_INPUTS,
};
pub use openai::{OpenAiEmbeddings, OPENAI_REQUEST_LIMITS};
pub use probe::{
    probe_endpoint, probe_statement_prefix, KeyCheck, ProbedCapabilities, StatementPrefixAgreement,
    StatementPrefixProbeError,
};
pub use provider_message::provider_message;
pub use request_limits::{EmbedRequestLimits, RequestLimitOverride};
pub use tenant::TenantEmbedders;
pub use transport::{EmbedHttpRequest, EmbedHttpResponse, EmbedTransport, ReqwestTransport};
