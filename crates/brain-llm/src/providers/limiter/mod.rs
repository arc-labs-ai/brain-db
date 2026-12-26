//! How many completion calls one provider key may hold at once, learned from
//! the provider's own answers.
//!
//! Providers limit an organization's requests and tokens per window and per
//! model, refuse sharp increases (ramp limits), and publish no concurrency
//! limit; an OpenAI-compatible proxy may publish nothing at all. So no tier is
//! assumed: each key's window grows while calls succeed with headroom, halves
//! on a capacity refusal and on a response whose published remaining requests
//! or tokens are nearly spent, honours the wait and the reset the provider
//! names, and stops a spend-capped key instead of spinning on it. Completion
//! and embedding calls on one credential hold separate windows.
//!
//! - `signal` — [`RateSignal`] and [`Throttle`]: one response's headers and
//!   error body, parsed per provider.
//! - `adaptive` — [`AdaptiveLimit`]: the pure window.
//! - `provider` — [`ProviderLimiter`]: one key's window shared by every shard,
//!   with each tenant's fair share and the bounded wait for a slot.
//! - `registry` — [`Limiters`]: the process's limiters, one per key, and
//!   [`KeyCeilings`]: the operator's ceilings per endpoint and model.
//! - `call` — [`CallAdmission`]: what a client takes before it sends.
//! - `slots` — [`ProviderSlots`]: a scheduler's call slots for one tenant,
//!   sized from the tenant's share of its key's window.
//!
//! Sources: <https://platform.claude.com/docs/en/api/rate-limits>,
//! <https://developers.openai.com/api/docs/guides/rate-limits>.

mod adaptive;
mod call;
mod provider;
mod registry;
mod signal;
mod slots;

pub use adaptive::{
    AdaptiveLimit, Admit, Change, LimitBounds, LimitSnapshot, Ticket, Verdict, DEFAULT_BACKOFF,
    SPEND_CAP_PROBE,
};
pub use call::{estimated_tokens, AdmittedCall, CallAdmission, CallWindow};
pub use provider::{LimitPermit, LimiterLabel, LimiterSummary, ProviderLimiter, WAITERS_PER_SLOT};
pub use registry::{KeyCeilings, Limiters};
pub use signal::{Budget, RateSignal, Throttle};
pub use slots::{ProviderSlot, ProviderSlots};
