//! Concrete LLM provider implementations.
//!
//! Each provider implements [`crate::client::LlmClient`] over its
//! native HTTP API. The provider-agnostic request / response shapes
//! live in [`crate::types`]; conversion to and from each provider's
//! wire format lives in this module. The `pool` module holds the process's
//! bounded set of endpoint transports and each tenant's share of them, and
//! `negotiation` holds what each provider's models will accept, learned from
//! what they refuse.

pub mod anthropic;
pub mod negotiation;
pub mod openai;
pub mod pool;
pub(crate) mod runtime;

pub use anthropic::AnthropicClient;
pub use openai::OpenAIClient;
pub use pool::{ClientPool, TenantGate, TenantSlot};
