//! How many calls one provider key may hold at once, learned from what the
//! provider answers.
//!
//! An AIMD window, as TCP congestion control sizes its send window:
//!
//! - **Additive increase.** While callers want more than the window and the
//!   provider reports headroom (a caller waiting for its tenant's share of the
//!   window is such a want, wherever it waits), each success grows it: by one per success
//!   until the first refusal (slow start), then by one per window's worth of
//!   successes. Growth stops while the window is not being used, so an idle
//!   key never accrues a burst.
//! - **Multiplicative decrease.** A rate, ramp or overload refusal halves the
//!   window, once per episode: refusals of calls admitted before the last
//!   decrease are the same burst and do not halve it again. A success whose
//!   response says less than a tenth of the requests or tokens budget is left
//!   halves it the same way, before the provider has to refuse anything.
//! - **Request guard.** When the provider published that no requests are left
//!   and when they replenish, nothing on the key is admitted until then.
//! - **Pause.** A refusal with a wait (`retry-after`) admits nothing on the key
//!   until it passes. A refusal without one pauses for [`DEFAULT_BACKOFF`].
//! - **Spend cap.** Nothing on the key is admitted for [`SPEND_CAP_PROBE`];
//!   then one call probes whether an operator has lifted it.
//! - **Token guard.** When the provider published remaining tokens and when
//!   they replenish, a call whose estimate exceeds what is left waits for the
//!   replenishment instead of drawing a certain 429.
//!
//! The window stays within `[floor, ceiling]`; the floor is at least one, so a
//! key always makes progress. Pure: every method takes the current instant,
//! and nothing here sleeps, locks or logs.

use std::time::{Duration, Instant};

use super::signal::{Budget, RateSignal, Throttle};

/// The pause a refusal that names no wait imposes. Providers may enforce a
/// per-minute limit per second, so one second is the shortest wait that can
/// see the bucket refill.
pub const DEFAULT_BACKOFF: Duration = Duration::from_secs(1);

/// How long a spend-capped key refuses before one call probes it again.
pub const SPEND_CAP_PROBE: Duration = Duration::from_secs(60);

/// The bounds a window moves within.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LimitBounds {
    floor: u32,
    initial: u32,
    ceiling: u32,
}

impl LimitBounds {
    /// Clamped so `1 <= floor <= initial <= ceiling`.
    #[must_use]
    pub fn new(floor: usize, initial: usize, ceiling: usize) -> Self {
        let clamp = |n: usize| u32::try_from(n).unwrap_or(u32::MAX).max(1);
        let floor = clamp(floor);
        let ceiling = clamp(ceiling).max(floor);
        Self {
            floor,
            initial: clamp(initial).clamp(floor, ceiling),
            ceiling,
        }
    }

    /// A window that never grows past `calls`, for a client built outside the
    /// pool with a fixed call allowance.
    #[must_use]
    pub fn fixed(calls: usize) -> Self {
        Self::new(1, calls, calls)
    }

    pub const fn floor(&self) -> u32 {
        self.floor
    }

    pub const fn initial(&self) -> u32 {
        self.initial
    }

    pub const fn ceiling(&self) -> u32 {
        self.ceiling
    }
}

/// The epoch a call was admitted in. A refusal halves the window only when
/// its call was admitted after the last decrease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticket {
    epoch: u64,
}

/// Whether a call may start now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admit {
    Granted(Ticket),
    /// Wait until the instant, or for a release when `None`.
    Wait(Option<Instant>),
    /// The key is spend-capped until the instant.
    Exhausted(Instant),
}

/// What an outcome changed, for the caller's log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    None,
    Grew { window: u32 },
    Shrunk { window: u32 },
    Paused { until: Instant },
    SpendCapped { until: Instant },
}

/// What a refusal leaves the caller to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Verdict {
    /// When the call may be sent again; `None` when it must not be.
    pub retry_at: Option<Instant>,
    pub change: Change,
    /// This is the first refusal the key has seen.
    pub first: bool,
}

#[derive(Clone, Copy, Debug)]
struct TokenGuard {
    limit: u64,
    left: u64,
    resets_at: Instant,
}

/// A point-in-time view of one window, for metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LimitSnapshot {
    pub window: u32,
    pub in_flight: u32,
    pub throttles: [u64; 5],
    pub paused_ms: u64,
    pub successes: u64,
    pub last_requests_remaining: Option<u64>,
    pub last_tokens_remaining: Option<u64>,
    pub latency_ms: u64,
}

/// One provider key's concurrency window.
#[derive(Debug)]
pub struct AdaptiveLimit {
    bounds: LimitBounds,
    window: u32,
    in_flight: u32,
    slow_start: bool,
    credit: u32,
    /// Callers asked for more than the window since it last shrank, and still
    /// use at least half of it.
    pressed: bool,
    epoch: u64,
    paused_until: Option<Instant>,
    capped_until: Option<Instant>,
    tokens: Option<TokenGuard>,
    latency_ms: u64,
    throttles: [u64; 5],
    paused_ms: u64,
    successes: u64,
    last_requests_remaining: Option<u64>,
    last_tokens_remaining: Option<u64>,
}

impl AdaptiveLimit {
    #[must_use]
    pub fn new(bounds: LimitBounds) -> Self {
        Self {
            bounds,
            window: bounds.initial,
            in_flight: 0,
            slow_start: true,
            credit: 0,
            pressed: false,
            epoch: 0,
            paused_until: None,
            capped_until: None,
            tokens: None,
            latency_ms: 0,
            throttles: [0; 5],
            paused_ms: 0,
            successes: 0,
            last_requests_remaining: None,
            last_tokens_remaining: None,
        }
    }

    pub const fn window(&self) -> u32 {
        self.window
    }

    pub const fn in_flight(&self) -> u32 {
        self.in_flight
    }

    pub const fn bounds(&self) -> LimitBounds {
        self.bounds
    }

    /// The mean of recent successful call durations; zero before the first.
    pub fn expected_latency(&self) -> Duration {
        Duration::from_millis(self.latency_ms)
    }

    /// Admit a call estimated at `tokens`, or say what it waits for.
    /// `room` is false when the caller's tenant already holds its share of
    /// the window: it waits for a release even when the window has room, and
    /// its wait presses the window as a full window's would.
    pub fn try_admit(&mut self, now: Instant, tokens: u64, room: bool) -> Admit {
        if let Some(until) = self.capped_until {
            if now < until {
                return Admit::Exhausted(until);
            }
            // One probe at a time: the cap lifts for this call, and a second
            // refusal re-arms it.
            self.capped_until = None;
        }
        if let Some(until) = self.paused_until {
            if now < until {
                return Admit::Wait(Some(until));
            }
            self.paused_until = None;
        }
        if self.in_flight >= self.window {
            self.pressed = true;
            return Admit::Wait(None);
        }
        if !room {
            self.pressed = true;
            return Admit::Wait(None);
        }
        if let Some(guard) = &mut self.tokens {
            if now >= guard.resets_at {
                self.tokens = None;
            } else if tokens > guard.left && tokens <= guard.limit {
                return Admit::Wait(Some(guard.resets_at));
            } else {
                guard.left = guard.left.saturating_sub(tokens);
            }
        }
        self.in_flight += 1;
        Admit::Granted(Ticket { epoch: self.epoch })
    }

    /// A caller waits for its tenant's share of the window outside the
    /// window's own queue: callers want more than the window holds.
    pub fn press(&mut self) {
        self.pressed = true;
    }

    /// A call admitted under this window ended, whatever its outcome.
    pub fn release(&mut self) {
        self.in_flight = self.in_flight.saturating_sub(1);
    }

    /// A ticket for a retry of a refused call: it belongs to the episode in
    /// force now.
    pub const fn renew(&self) -> Ticket {
        Ticket { epoch: self.epoch }
    }

    /// The provider answered a call admitted with `ticket` that took
    /// `latency`.
    pub fn succeeded(
        &mut self,
        now: Instant,
        ticket: Ticket,
        signal: &RateSignal,
        latency: Duration,
    ) -> Change {
        self.successes += 1;
        self.observe(now, signal);
        let sample = u64::try_from(latency.as_millis()).unwrap_or(u64::MAX);
        self.latency_ms = if self.latency_ms == 0 {
            sample
        } else {
            (self.latency_ms * 7 + sample) / 8
        };
        if signal.is_low() {
            return self.spend_less(now, ticket, signal);
        }
        // Fewer than half the window in use: callers are not asking for more.
        if self.in_flight.saturating_mul(2) < self.window {
            self.pressed = false;
        }
        if !self.pressed || self.window >= self.bounds.ceiling {
            return Change::None;
        }
        if self.slow_start {
            self.window += 1;
        } else {
            self.credit += 1;
            if self.credit < self.window {
                return Change::None;
            }
            self.credit = 0;
            self.window += 1;
        }
        Change::Grew {
            window: self.window,
        }
    }

    /// A response said the key's published budget is nearly spent: halve the
    /// window once per episode, and when no requests are left, admit nothing
    /// until they replenish.
    fn spend_less(&mut self, now: Instant, ticket: Ticket, signal: &RateSignal) -> Change {
        let mut change = Change::None;
        if ticket.epoch == self.epoch {
            change = self.decrease();
        }
        let replenished = signal
            .requests()
            .filter(|budget| budget.remaining() == 0)
            .and_then(|budget| budget.resets_in())
            .filter(|wait| !wait.is_zero())
            .map(|wait| now + wait);
        if let Some(until) = replenished {
            let current = self.paused_until.filter(|at| *at > now).unwrap_or(now);
            if until > current {
                self.paused_ms += millis(until - current);
                self.paused_until = Some(until);
                if change == Change::None {
                    change = Change::Paused { until };
                }
            }
        }
        change
    }

    /// Halve the window and open a new episode.
    fn decrease(&mut self) -> Change {
        self.epoch += 1;
        self.slow_start = false;
        self.credit = 0;
        self.pressed = false;
        self.window = (self.window - self.window / 2).max(self.bounds.floor);
        Change::Shrunk {
            window: self.window,
        }
    }

    /// The provider refused a call admitted with `ticket`.
    pub fn throttled(
        &mut self,
        now: Instant,
        ticket: Ticket,
        throttle: Throttle,
        signal: &RateSignal,
    ) -> Verdict {
        let first = self.throttles.iter().all(|count| *count == 0);
        self.throttles[throttle.index()] += 1;
        self.observe(now, signal);
        match throttle {
            Throttle::SpendCap => {
                let until = now + SPEND_CAP_PROBE;
                self.capped_until = Some(until);
                Verdict {
                    retry_at: None,
                    change: Change::SpendCapped { until },
                    first,
                }
            }
            Throttle::Refused => Verdict {
                retry_at: None,
                change: Change::None,
                first,
            },
            Throttle::Rate | Throttle::Ramp | Throttle::Overloaded => {
                let mut change = Change::None;
                if ticket.epoch == self.epoch {
                    change = self.decrease();
                }
                let wait = match (signal.retry_after(), throttle) {
                    (Some(wait), _) => Some(wait),
                    (None, Throttle::Overloaded) => None,
                    (None, _) => Some(DEFAULT_BACKOFF),
                };
                let retry_at = match wait {
                    Some(wait) => {
                        let until = now + wait;
                        let current = self.paused_until.filter(|at| *at > now).unwrap_or(now);
                        if until > current {
                            self.paused_ms += millis(until - current);
                            self.paused_until = Some(until);
                            if change == Change::None {
                                change = Change::Paused { until };
                            }
                        }
                        self.paused_until.unwrap_or(until)
                    }
                    None => now,
                };
                Verdict {
                    retry_at: Some(retry_at),
                    change,
                    first,
                }
            }
        }
    }

    /// The earliest instant a call held back by a pause or the token guard
    /// may be admitted, when one is in force.
    pub fn next_opening(&self, now: Instant) -> Option<Instant> {
        self.paused_until(now).or_else(|| {
            self.tokens
                .map(|guard| guard.resets_at)
                .filter(|at| *at > now)
        })
    }

    /// The instant the key's pause ends, when one is in force.
    pub fn paused_until(&self, now: Instant) -> Option<Instant> {
        self.paused_until.filter(|until| *until > now)
    }

    pub fn snapshot(&self) -> LimitSnapshot {
        LimitSnapshot {
            window: self.window,
            in_flight: self.in_flight,
            throttles: self.throttles,
            paused_ms: self.paused_ms,
            successes: self.successes,
            last_requests_remaining: self.last_requests_remaining,
            last_tokens_remaining: self.last_tokens_remaining,
            latency_ms: self.latency_ms,
        }
    }

    fn observe(&mut self, now: Instant, signal: &RateSignal) {
        let requests = signal.requests();
        let tokens = signal.tokens();
        self.last_requests_remaining = requests
            .map(|b| b.remaining())
            .or(self.last_requests_remaining);
        self.last_tokens_remaining = tokens.map(|b| b.remaining()).or(self.last_tokens_remaining);
        if let Some(budget) = tokens {
            self.tokens = token_guard(now, budget);
        }
    }
}

fn token_guard(now: Instant, budget: Budget) -> Option<TokenGuard> {
    let resets_in = budget.resets_in().filter(|wait| !wait.is_zero())?;
    Some(TokenGuard {
        limit: budget.limit(),
        left: budget.remaining(),
        resets_at: now + resets_in,
    })
}

fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests;
