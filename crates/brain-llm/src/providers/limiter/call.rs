//! What a completion call takes before it is sent: its tenant's bytes, then a
//! slot in its provider key's window.
//!
//! The tenant's bytes come first, so a call waiting on a shared key holds only
//! its own tenant's memory; the process-wide budget in `crate::admission` is
//! taken after both, so a call waiting on either holds none of what every
//! other tenant draws on.

use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::adaptive::LimitBounds;
use super::provider::{LimitPermit, LimiterLabel, ProviderLimiter};
use super::signal::{RateSignal, Throttle};
use crate::error::LlmError;
use crate::providers::pool::{TenantGate, TenantSlot};
use crate::resolver::CredentialScope;
use crate::types::LlmRequest;

/// How much sooner than the call's own deadline admission gives up, so a call
/// that cannot be admitted is refused as overloaded rather than cut off as a
/// timeout.
const ADMISSION_SLACK: Duration = Duration::from_millis(10);

/// A client's way into its tenant's ceiling and its key's window.
#[derive(Clone, Debug)]
pub struct CallAdmission {
    gate: Arc<TenantGate>,
    limiter: Arc<ProviderLimiter>,
    tenant: CredentialScope,
}

/// A call's current capacity on its key, for schedulers sizing their demand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallWindow {
    /// Calls the key may hold right now; it moves as the provider answers.
    pub window: usize,
    /// Calls the key holds right now, across every tenant and shard.
    pub in_flight: usize,
}

impl CallAdmission {
    #[must_use]
    pub fn new(
        gate: Arc<TenantGate>,
        limiter: Arc<ProviderLimiter>,
        tenant: CredentialScope,
    ) -> Self {
        Self {
            gate,
            limiter,
            tenant,
        }
    }

    /// Admission for a client built outside the pool: its own key window,
    /// never above the gate's call allowance.
    #[must_use]
    pub fn standalone(gate: Arc<TenantGate>, provider: &'static str, model: &str) -> Self {
        let limiter = Arc::new(ProviderLimiter::new(
            LimiterLabel {
                provider,
                model: model.into(),
            },
            LimitBounds::fixed(gate.calls_max()),
        ));
        Self::new(gate, limiter, CredentialScope::HOUSE)
    }

    pub fn gate(&self) -> &Arc<TenantGate> {
        &self.gate
    }

    pub fn limiter(&self) -> &Arc<ProviderLimiter> {
        &self.limiter
    }

    pub fn window(&self) -> CallWindow {
        let summary = self.limiter.summary();
        CallWindow {
            window: summary.limit.window as usize,
            in_flight: summary.limit.in_flight as usize,
        }
    }

    /// Wait until `request` may be sent, holding `bytes` of its tenant's
    /// ceiling and a slot of its key's window.
    pub async fn enter(
        &self,
        request: &LlmRequest,
        bytes: u64,
        tokens: u64,
    ) -> Result<AdmittedCall, LlmError> {
        let deadline = Instant::now()
            .checked_add(request.timeout)
            .map(|at| at.checked_sub(ADMISSION_SLACK).unwrap_or(at));
        let slot = self.gate.enter_call(bytes).await;
        let permit = self.limiter.acquire(self.tenant, tokens, deadline).await?;
        Ok(AdmittedCall {
            _slot: slot,
            permit: Mutex::new(Some(permit)),
            limiter: Arc::clone(&self.limiter),
            tenant: self.tenant,
            tokens,
            deadline,
        })
    }
}

/// A call admitted to send. Gives back its tenant's bytes and its key slot on
/// drop.
#[derive(Debug)]
pub struct AdmittedCall {
    _slot: TenantSlot,
    /// Empty only while a refused call waits to be admitted again.
    permit: Mutex<Option<LimitPermit>>,
    limiter: Arc<ProviderLimiter>,
    tenant: CredentialScope,
    tokens: u64,
    deadline: Option<Instant>,
}

impl AdmittedCall {
    /// The provider answered the call.
    pub fn succeeded(&self, signal: &RateSignal) {
        if let Some(permit) = &*self.permit.lock() {
            permit.succeeded(signal);
        }
    }

    /// The provider refused the call for capacity. Answers when it may be
    /// sent again, or `None` when it must not be.
    pub fn throttled(&self, throttle: Throttle, signal: &RateSignal) -> Option<Instant> {
        match &*self.permit.lock() {
            Some(permit) => permit.throttled(throttle, signal),
            None => throttle.is_retryable().then(Instant::now),
        }
    }

    /// Give the refused call's slot back and wait for a new one, so a resend
    /// is held to the window the refusal shrank and to the pause it set,
    /// instead of joining every other refused call's resend at once.
    pub async fn readmit(&self) -> Result<(), LlmError> {
        drop(self.permit.lock().take());
        let permit = self
            .limiter
            .acquire(self.tenant, self.tokens, self.deadline)
            .await?;
        *self.permit.lock() = Some(permit);
        Ok(())
    }

    /// Whether a resend at `at` still leaves the call time to finish: one
    /// attempt at the key's measured call latency ends by the call's deadline.
    pub fn fits(&self, at: Instant) -> bool {
        let now = Instant::now();
        self.deadline.is_none_or(|deadline| {
            brain_core::deadline::RequestDeadline::at(deadline).admits_attempt(
                now,
                at.saturating_duration_since(now),
                self.expected_latency(),
            )
        })
    }

    /// The key's measured call latency.
    pub fn expected_latency(&self) -> Duration {
        Duration::from_millis(self.limiter.summary().limit.latency_ms)
    }
}

/// The tokens a provider counts a request against before it runs: its input,
/// estimated at four bytes a token, plus `max_tokens` where the provider
/// reserves output up front.
pub fn estimated_tokens(request: &LlmRequest, bytes: u64, counts_max_tokens: bool) -> u64 {
    let output = if counts_max_tokens {
        u64::from(request.max_tokens)
    } else {
        0
    };
    bytes.div_ceil(4) + output
}
