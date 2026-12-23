//! What one provider response says about the caller's remaining capacity.
//!
//! Both providers publish their limits per organization and per model class,
//! and neither publishes a concurrency limit, so capacity is learned from
//! responses rather than assumed from a tier table:
//!
//! - Anthropic: `anthropic-ratelimit-{requests,tokens,input-tokens}-{limit,remaining,reset}`,
//!   resets as RFC 3339 instants; `retry-after` in seconds; a 429 body's
//!   `error.details.error_code` separates `ramp_limit_exceeded` and
//!   `enforced_spend_limit_reached` (which carries no `retry-after`) from a
//!   plain rate limit. <https://platform.claude.com/docs/en/api/rate-limits>
//! - OpenAI: `x-ratelimit-{limit,remaining,reset}-{requests,tokens}`, resets
//!   as durations (`1s`, `6m0s`); `retry-after-ms`, `retry-after`, and
//!   `x-should-retry: false` (stop even when a delay is given); 429 codes
//!   `slow_down`, `rate_limit_exceeded` and the quota family
//!   (`insufficient_quota`, `billing_not_active`, `credit_balance_exhausted`).
//!   <https://developers.openai.com/api/docs/guides/rate-limits>
//!
//! An absent or garbled header yields no signal for that budget; the limiter
//! then learns from 429s alone. An OpenAI-compatible proxy whose headers
//! follow neither shape is handled the same way.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use reqwest::header::HeaderMap;

use crate::provider_http::{retry_after_ms, rfc3339_unix_ms};

/// One published budget: what the window allows, what is left of it, and how
/// long until it is fully replenished, when the provider said.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    limit: u64,
    remaining: u64,
    resets_in: Option<Duration>,
}

impl Budget {
    /// `None` when `remaining` exceeds `limit` or `limit` is zero: neither is a
    /// budget a provider could be enforcing.
    #[must_use]
    pub fn new(limit: u64, remaining: u64, resets_in: Option<Duration>) -> Option<Self> {
        (limit > 0 && remaining <= limit).then_some(Self {
            limit,
            remaining,
            resets_in,
        })
    }

    pub const fn limit(&self) -> u64 {
        self.limit
    }

    pub const fn remaining(&self) -> u64 {
        self.remaining
    }

    pub const fn resets_in(&self) -> Option<Duration> {
        self.resets_in
    }

    /// Less than a tenth of the budget is left: sending faster would spend
    /// the rest and draw a 429.
    pub const fn is_low(&self) -> bool {
        self.remaining.saturating_mul(10) < self.limit
    }
}

/// The capacity facts one response carried.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RateSignal {
    requests: Option<Budget>,
    tokens: Option<Budget>,
    retry_after: Option<Duration>,
    stop_retrying: bool,
}

impl RateSignal {
    /// A signal with the given parts, for callers that learned them some
    /// other way than from headers.
    #[must_use]
    pub const fn new(
        requests: Option<Budget>,
        tokens: Option<Budget>,
        retry_after: Option<Duration>,
        stop_retrying: bool,
    ) -> Self {
        Self {
            requests,
            tokens,
            retry_after,
            stop_retrying,
        }
    }

    /// Read an Anthropic response's headers, measuring reset instants against
    /// `now`.
    #[must_use]
    pub fn anthropic(headers: &HeaderMap, now: SystemTime) -> Self {
        let budget = |kind: &str| {
            let limit = number(headers, &format!("anthropic-ratelimit-{kind}-limit"))?;
            let remaining = number(headers, &format!("anthropic-ratelimit-{kind}-remaining"))?;
            let resets_in = text(headers, &format!("anthropic-ratelimit-{kind}-reset"))
                .and_then(|value| until_instant(value, now));
            Budget::new(limit, remaining, resets_in)
        };
        Self {
            requests: budget("requests"),
            tokens: budget("tokens").or_else(|| budget("input-tokens")),
            retry_after: retry_after(headers, now),
            stop_retrying: stop_retrying(headers),
        }
    }

    /// Read an OpenAI (or OpenAI-compatible) response's headers.
    #[must_use]
    pub fn openai(headers: &HeaderMap, now: SystemTime) -> Self {
        let budget = |kind: &str| {
            let limit = number(headers, &format!("x-ratelimit-limit-{kind}"))?;
            let remaining = number(headers, &format!("x-ratelimit-remaining-{kind}"))?;
            let resets_in =
                text(headers, &format!("x-ratelimit-reset-{kind}")).and_then(go_duration);
            Budget::new(limit, remaining, resets_in)
        };
        Self {
            requests: budget("requests"),
            tokens: budget("tokens"),
            retry_after: retry_after(headers, now),
            stop_retrying: stop_retrying(headers),
        }
    }

    pub const fn requests(&self) -> Option<Budget> {
        self.requests
    }

    pub const fn tokens(&self) -> Option<Budget> {
        self.tokens
    }

    /// Less than a tenth of the published requests or tokens budget is left.
    #[must_use]
    pub fn is_low(&self) -> bool {
        self.requests.is_some_and(|budget| budget.is_low())
            || self.tokens.is_some_and(|budget| budget.is_low())
    }

    /// The wait the provider asked for before the next request.
    pub const fn retry_after(&self) -> Option<Duration> {
        self.retry_after
    }

    /// The provider said not to retry this request, whatever delay it gave.
    pub const fn stop_retrying(&self) -> bool {
        self.stop_retrying
    }
}

/// Why a provider refused a request for capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Throttle {
    /// A rate limit (requests or tokens per window): back off and retry.
    Rate,
    /// Usage grew faster than the provider admits (`ramp_limit_exceeded`,
    /// `slow_down`): back off, then grow more slowly.
    Ramp,
    /// The provider is overloaded (503, 529): send less, retry later.
    Overloaded,
    /// A spend cap or exhausted quota: no retry succeeds until an operator
    /// acts or the billing period turns.
    SpendCap,
    /// The provider said not to retry (`x-should-retry: false`).
    Refused,
}

impl Throttle {
    /// Every kind, in the order summaries count them.
    pub const ALL: [Self; 5] = [
        Self::Rate,
        Self::Ramp,
        Self::Overloaded,
        Self::SpendCap,
        Self::Refused,
    ];

    /// The refusal `status`, `signal` and the response's error body describe,
    /// or `None` when the response is not a capacity refusal.
    ///
    /// A body that is absent, truncated or not JSON classifies by status and
    /// headers alone.
    #[must_use]
    pub fn classify(status: u16, signal: &RateSignal, body: &[u8]) -> Option<Self> {
        let codes = error_codes(body);
        Self::from_codes(
            status,
            signal,
            codes.iter().filter_map(|code| code.as_deref()),
        )
    }

    /// The refusal named by error codes already decoded from the response.
    pub fn from_codes<'a>(
        status: u16,
        signal: &RateSignal,
        codes: impl IntoIterator<Item = &'a str>,
    ) -> Option<Self> {
        if !matches!(status, 429 | 503 | 529) {
            return None;
        }
        let mut ramp = false;
        for code in codes {
            match code {
                "enforced_spend_limit_reached"
                | "insufficient_quota"
                | "billing_not_active"
                | "credit_balance_exhausted" => return Some(Self::SpendCap),
                code if code.contains("spend_limit") => return Some(Self::SpendCap),
                "ramp_limit_exceeded" | "slow_down" => ramp = true,
                _ => {}
            }
        }
        if signal.stop_retrying {
            return Some(Self::Refused);
        }
        Some(match (status, ramp) {
            (429, true) => Self::Ramp,
            (429, false) => Self::Rate,
            _ => Self::Overloaded,
        })
    }

    /// The call may be sent again after a wait.
    pub const fn is_retryable(self) -> bool {
        matches!(self, Self::Rate | Self::Ramp | Self::Overloaded)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rate => "rate",
            Self::Ramp => "ramp",
            Self::Overloaded => "overloaded",
            Self::SpendCap => "spend_cap",
            Self::Refused => "refused",
        }
    }

    pub const fn index(self) -> usize {
        match self {
            Self::Rate => 0,
            Self::Ramp => 1,
            Self::Overloaded => 2,
            Self::SpendCap => 3,
            Self::Refused => 4,
        }
    }
}

/// The error codes a provider error body names: Anthropic's
/// `error.details.error_code` and `error.type`, OpenAI's `error.code` and
/// `error.type`.
fn error_codes(body: &[u8]) -> [Option<String>; 3] {
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(body) else {
        return [None, None, None];
    };
    let error = &value["error"];
    let field = |v: &serde_json::Value| v.as_str().map(str::to_owned);
    [
        field(&error["details"]["error_code"]),
        field(&error["code"]),
        field(&error["type"]),
    ]
}

fn text<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name)?.to_str().ok().map(str::trim)
}

fn number(headers: &HeaderMap, name: &str) -> Option<u64> {
    text(headers, name)?.parse().ok()
}

/// `retry-after-ms` first, then `retry-after`. A zero or garbled value is no
/// wait.
fn retry_after(headers: &HeaderMap, now: SystemTime) -> Option<Duration> {
    if let Some(ms) = number(headers, "retry-after-ms") {
        return (ms > 0).then(|| Duration::from_millis(ms));
    }
    let ms = retry_after_ms(text(headers, "retry-after")?, now);
    (ms > 0).then(|| Duration::from_millis(ms))
}

fn stop_retrying(headers: &HeaderMap) -> bool {
    // protocol-token: provider rate-limit header value or duration unit
    text(headers, "x-should-retry").is_some_and(|value| value.eq_ignore_ascii_case("false"))
}

/// Time from `now` until an RFC 3339 instant; an instant already passed is
/// zero.
fn until_instant(value: &str, now: SystemTime) -> Option<Duration> {
    let at = rfc3339_unix_ms(value)?;
    let now = i64::try_from(now.duration_since(UNIX_EPOCH).ok()?.as_millis()).ok()?;
    Some(Duration::from_millis(
        u64::try_from(at.saturating_sub(now)).unwrap_or(0),
    ))
}

/// A Go-style duration (`6m0s`, `1s`, `20ms`, `1h2m3.5s`), as OpenAI writes
/// its reset headers.
fn go_duration(value: &str) -> Option<Duration> {
    let mut rest = value;
    let mut total = 0f64;
    if rest.is_empty() {
        return None;
    }
    while !rest.is_empty() {
        let digits = rest
            .bytes()
            .take_while(|b| b.is_ascii_digit() || *b == b'.')
            .count();
        if digits == 0 {
            return None;
        }
        let amount: f64 = rest[..digits].parse().ok()?;
        rest = &rest[digits..];
        let unit_len = rest.bytes().take_while(u8::is_ascii_alphabetic).count();
        let scale = match &rest[..unit_len] {
            "h" => 3_600.0, // protocol-token: provider rate-limit header value or duration unit
            "m" => 60.0,    // protocol-token: provider rate-limit header value or duration unit
            "s" => 1.0,     // protocol-token: provider rate-limit header value or duration unit
            "ms" => 1e-3,   // protocol-token: provider rate-limit header value or duration unit
            "us" => 1e-6,   // protocol-token: provider rate-limit header value or duration unit
            "ns" => 1e-9,   // protocol-token: provider rate-limit header value or duration unit
            _ => {
                let micro = rest.strip_prefix('µ')?;
                if !micro.starts_with('s') {
                    return None;
                }
                rest = &micro[1..];
                total += amount * 1e-6;
                continue;
            }
        };
        rest = &rest[unit_len..];
        total += amount * scale;
    }
    Duration::try_from_secs_f64(total).ok()
}

#[cfg(test)]
mod tests;
