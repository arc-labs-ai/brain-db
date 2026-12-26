//! One provider key's shared limiter, and the permit a call holds against it.
//!
//! Every shard's calls on one key draw on one [`ProviderLimiter`], because the
//! provider counts them against one organization. Its state sits behind a
//! mutex held only to decide or record, never across an `.await`.
//!
//! Calls the window cannot admit queue in arrival order. A freed slot is
//! handed to the oldest queued call whose tenant has room, under the lock, so
//! no newcomer takes a slot a waiter is owed and no waiter is woken for a slot
//! it cannot use. A waiter waits on its own hand-off and, while the key is
//! paused or its tokens are spent, on a timer for when that ends; it never
//! blocks an executor thread.
//!
//! Tenants sharing one key are held to a fair share of its window: with `n`
//! tenants holding or awaiting calls, each may hold `ceil(window / n)`. A
//! tenant alone on its key may use the whole window.
//!
//! Waiting is bounded twice: at most [`WAITERS_PER_SLOT`] waiters per slot of
//! the window's ceiling, and never past the caller's deadline. A call that
//! cannot be admitted in time is refused with [`LlmError::Overloaded`] and an
//! honest `retry_after_ms`, rather than holding its caller until the deadline
//! cuts it off unanswered.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use tokio::sync::{oneshot, Notify};

use super::adaptive::{AdaptiveLimit, Admit, Change, LimitBounds, LimitSnapshot, Ticket};
use super::signal::{RateSignal, Throttle};
use crate::error::LlmError;
use crate::resolver::CredentialScope;

/// Waiters one key admits per slot of its ceiling before refusing new calls.
pub const WAITERS_PER_SLOT: usize = 4;

/// What a limiter is reported as: the dialect and the model. Never the
/// credential or the tenant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LimiterLabel {
    pub provider: &'static str,
    pub model: Arc<str>,
}

/// A limiter's state for metrics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LimiterSummary {
    pub label: LimiterLabel,
    pub limit: LimitSnapshot,
    pub waiting: usize,
    pub overloaded: u64,
}

#[derive(Debug, Default)]
struct TenantUse {
    in_flight: u32,
    waiting: u32,
}

/// What a queued call is handed.
#[derive(Debug)]
enum Grant {
    Slot(Ticket),
    Exhausted,
}

#[derive(Debug)]
struct Waiter {
    id: u64,
    tenant: CredentialScope,
    tokens: u64,
    grant: oneshot::Sender<Grant>,
}

#[derive(Debug)]
struct State {
    limit: AdaptiveLimit,
    tenants: HashMap<CredentialScope, TenantUse>,
    queue: VecDeque<Waiter>,
    next_id: u64,
    /// The last pause or token reset waiters were woken to time.
    announced: Option<Instant>,
    overloaded: u64,
}

impl State {
    /// The calls one tenant may hold: an equal share of the window among the
    /// tenants holding or awaiting calls, `tenant` included.
    fn share(&self, tenant: CredentialScope) -> u32 {
        let active = self.tenants.len() + usize::from(!self.tenants.contains_key(&tenant));
        let active = u32::try_from(active).unwrap_or(u32::MAX).max(1);
        self.limit.window().div_ceil(active).max(1)
    }

    fn has_room(&self, tenant: CredentialScope) -> bool {
        self.tenants.get(&tenant).map_or(0, |used| used.in_flight) < self.share(tenant)
    }

    /// Hand free slots to queued calls, oldest first, skipping calls whose
    /// tenant holds its share. Stops at the first call the window itself
    /// holds back: everything behind it waits too.
    ///
    /// `true` when that call waits for a pause or a token reset no waiter has
    /// been told of: the caller wakes the waiters to time it.
    #[must_use]
    fn dispatch(&mut self, now: Instant) -> bool {
        let mut at = 0;
        while at < self.queue.len() {
            let tenant = self.queue[at].tenant;
            if !self.has_room(tenant) {
                at += 1;
                continue;
            }
            let grant = match self.limit.try_admit(now, self.queue[at].tokens, true) {
                Admit::Granted(ticket) => Grant::Slot(ticket),
                Admit::Exhausted(_) => Grant::Exhausted,
                Admit::Wait(Some(opening)) => {
                    let unannounced = self.announced != Some(opening);
                    self.announced = Some(opening);
                    return unannounced;
                }
                Admit::Wait(None) => return false,
            };
            let Some(waiter) = self.queue.remove(at) else {
                return false;
            };
            let used = self.tenants.entry(tenant).or_default();
            used.waiting = used.waiting.saturating_sub(1);
            let granted = matches!(grant, Grant::Slot(_));
            if granted {
                used.in_flight += 1;
            }
            if waiter.grant.send(grant).is_err() && granted {
                self.give_back(tenant);
            }
            self.forget_idle(tenant);
        }
        false
    }

    fn give_back(&mut self, tenant: CredentialScope) {
        self.limit.release();
        if let Some(used) = self.tenants.get_mut(&tenant) {
            used.in_flight = used.in_flight.saturating_sub(1);
        }
        self.forget_idle(tenant);
    }

    /// Take a queued call out of the queue; `false` when it is no longer
    /// queued because it was handed its grant.
    fn dequeue(&mut self, id: u64) -> bool {
        let Some(at) = self.queue.iter().position(|waiter| waiter.id == id) else {
            return false;
        };
        if let Some(waiter) = self.queue.remove(at) {
            if let Some(used) = self.tenants.get_mut(&waiter.tenant) {
                used.waiting = used.waiting.saturating_sub(1);
            }
            self.forget_idle(waiter.tenant);
        }
        true
    }

    fn forget_idle(&mut self, tenant: CredentialScope) {
        if self
            .tenants
            .get(&tenant)
            .is_some_and(|used| used.in_flight == 0 && used.waiting == 0)
        {
            self.tenants.remove(&tenant);
        }
    }

    fn refuse(&mut self, retry: Duration) -> LlmError {
        self.overloaded += 1;
        LlmError::Overloaded {
            retry_after_ms: millis(retry.max(Duration::from_millis(1))),
        }
    }
}

/// One provider key's concurrency window, shared by every shard.
pub struct ProviderLimiter {
    label: LimiterLabel,
    state: Mutex<State>,
    /// Woken when queued calls must time a pause or a token reset.
    opening: Notify,
    waiters_max: usize,
    span: tracing::Span,
}

impl std::fmt::Debug for ProviderLimiter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderLimiter")
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl ProviderLimiter {
    #[must_use]
    pub fn new(label: LimiterLabel, bounds: LimitBounds) -> Self {
        let span = tracing::info_span!(
            "provider_limiter",
            provider = label.provider,
            model = &*label.model
        );
        Self {
            waiters_max: (bounds.ceiling() as usize).saturating_mul(WAITERS_PER_SLOT),
            state: Mutex::new(State {
                limit: AdaptiveLimit::new(bounds),
                tenants: HashMap::new(),
                queue: VecDeque::new(),
                next_id: 0,
                announced: None,
                overloaded: 0,
            }),
            opening: Notify::new(),
            label,
            span,
        }
    }

    /// Wake every waiter to time the opening a dispatch stopped at.
    fn announce(&self, needed: bool) {
        if needed {
            self.opening.notify_waiters();
        }
    }

    pub fn label(&self) -> &LimiterLabel {
        &self.label
    }

    /// Calls the key may hold right now.
    pub fn window(&self) -> usize {
        self.state.lock().limit.window() as usize
    }

    /// Calls `tenant` may hold right now: its share of the window among the
    /// tenants holding or awaiting calls on this key.
    pub fn share_of(&self, tenant: CredentialScope) -> usize {
        self.state.lock().share(tenant) as usize
    }

    /// A caller waits for its tenant's share of this key outside the key's
    /// own queue, as a scheduler's call slots do: the key's callers want more
    /// than its window, so successes grow it.
    pub fn press(&self) {
        self.state.lock().limit.press();
    }

    /// Calls the key holds right now.
    pub fn in_flight(&self) -> usize {
        self.state.lock().limit.in_flight() as usize
    }

    pub fn summary(&self) -> LimiterSummary {
        let state = self.state.lock();
        LimiterSummary {
            label: self.label.clone(),
            limit: state.limit.snapshot(),
            waiting: state.queue.len(),
            overloaded: state.overloaded,
        }
    }

    /// Wait until `tenant` may start a call estimated at `tokens` on this key,
    /// and admit it.
    ///
    /// Refuses with [`LlmError::QuotaExhausted`] while the key is spend-capped,
    /// and with [`LlmError::Overloaded`] when the waiters are full or no
    /// admission can leave the call its expected duration before `deadline`.
    pub async fn acquire(
        self: &Arc<Self>,
        tenant: CredentialScope,
        tokens: u64,
        deadline: Option<Instant>,
    ) -> Result<LimitPermit, LlmError> {
        let now = Instant::now();
        let mut queued = {
            let mut state = self.state.lock();
            let announce = state.dispatch(now);
            let owed = state
                .queue
                .iter()
                .any(|waiter| state.has_room(waiter.tenant));
            let room = state.has_room(tenant) && !owed;
            let until = match state.limit.try_admit(now, tokens, room) {
                Admit::Granted(ticket) => {
                    state.tenants.entry(tenant).or_default().in_flight += 1;
                    drop(state);
                    self.announce(announce);
                    return Ok(self.permit(tenant, ticket));
                }
                Admit::Exhausted(_) => return Err(LlmError::QuotaExhausted),
                Admit::Wait(until) => until,
            };
            let expected = state.limit.expected_latency();
            let latest = deadline.map(|at| at.checked_sub(expected).unwrap_or(now));
            let retry = until.map_or(expected, |at| at.saturating_duration_since(now));
            if latest.is_some_and(|latest| now >= latest || until.is_some_and(|at| at > latest))
                || state.queue.len() >= self.waiters_max
            {
                return Err(state.refuse(retry));
            }
            let id = state.next_id;
            state.next_id += 1;
            let (grant, handed) = oneshot::channel();
            state.queue.push_back(Waiter {
                id,
                tenant,
                tokens,
                grant,
            });
            state.tenants.entry(tenant).or_default().waiting += 1;
            Queued {
                limiter: Arc::clone(self),
                id,
                tenant,
                handed,
                settled: false,
            }
        };
        loop {
            let opened = self.opening.notified();
            let mut opened = std::pin::pin!(opened);
            opened.as_mut().enable();
            let wake = {
                let state = self.state.lock();
                let now = Instant::now();
                let latest = deadline.map(|at| {
                    at.checked_sub(state.limit.expected_latency())
                        .unwrap_or(now)
                });
                match (state.limit.next_opening(now), latest) {
                    (Some(at), Some(latest)) => Some(at.min(latest)),
                    (at, latest) => at.or(latest),
                }
            };
            let timer = async {
                match wake {
                    Some(at) => tokio::time::sleep_until(at.into()).await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                handed = &mut queued.handed => return self.take(tenant, &mut queued, handed),
                () = &mut opened => continue,
                () = timer => {}
            }
            let now = Instant::now();
            let mut state = self.state.lock();
            let announce = state.dispatch(now);
            if let Ok(handed) = queued.handed.try_recv() {
                drop(state);
                self.announce(announce);
                return self.take(tenant, &mut queued, Ok(handed));
            }
            let opening = state.limit.next_opening(now);
            let expected = state.limit.expected_latency();
            let latest = deadline.map(|at| at.checked_sub(expected).unwrap_or(now));
            if latest.is_some_and(|latest| now >= latest || opening.is_some_and(|at| at > latest)) {
                let retry = opening.map_or(expected, |at| at.saturating_duration_since(now));
                state.dequeue(queued.id);
                queued.settled = true;
                let refused = state.refuse(retry);
                drop(state);
                self.announce(announce);
                return Err(refused);
            }
            drop(state);
            self.announce(announce);
        }
    }

    fn take(
        self: &Arc<Self>,
        tenant: CredentialScope,
        queued: &mut Queued,
        handed: Result<Grant, oneshot::error::RecvError>,
    ) -> Result<LimitPermit, LlmError> {
        queued.settled = true;
        match handed {
            Ok(Grant::Slot(ticket)) => Ok(self.permit(tenant, ticket)),
            Ok(Grant::Exhausted) => Err(LlmError::QuotaExhausted),
            Err(_) => Err(self.state.lock().refuse(Duration::ZERO)),
        }
    }

    fn permit(self: &Arc<Self>, tenant: CredentialScope, ticket: Ticket) -> LimitPermit {
        LimitPermit {
            limiter: Arc::clone(self),
            tenant,
            ticket: Mutex::new(ticket),
            started: Instant::now(),
        }
    }

    fn release(&self, tenant: CredentialScope) {
        let announce = {
            let mut state = self.state.lock();
            state.give_back(tenant);
            state.dispatch(Instant::now())
        };
        self.announce(announce);
    }

    fn log(&self, change: Change, throttle: Option<Throttle>, first: bool, window: u32) {
        let _entered = self.span.enter();
        let kind = throttle.map_or("", Throttle::as_str);
        match change {
            Change::SpendCapped { .. } => tracing::info!(
                kind,
                probe_after_ms = millis(super::adaptive::SPEND_CAP_PROBE),
                "provider key spend-capped; calls refused until the probe"
            ),
            _ if first => tracing::info!(kind, window, "provider key throttled for the first time"),
            Change::Grew { window } => tracing::debug!(window, "provider window grew"),
            Change::Shrunk { window } => tracing::debug!(kind, window, "provider window halved"),
            Change::Paused { until } => tracing::debug!(
                kind,
                pause_ms = millis(until.saturating_duration_since(Instant::now())),
                "provider key paused"
            ),
            Change::None => {}
        }
    }
}

/// A queued call's claim on its hand-off. Dropped unsettled — the call was
/// cancelled — it leaves the queue, and a slot it was already handed goes to
/// the next waiter.
struct Queued {
    limiter: Arc<ProviderLimiter>,
    id: u64,
    tenant: CredentialScope,
    handed: oneshot::Receiver<Grant>,
    settled: bool,
}

impl Drop for Queued {
    fn drop(&mut self) {
        if self.settled {
            return;
        }
        let mut state = self.limiter.state.lock();
        if state.dequeue(self.id) {
            return;
        }
        if let Ok(Grant::Slot(_)) = self.handed.try_recv() {
            state.give_back(self.tenant);
            let announce = state.dispatch(Instant::now());
            drop(state);
            self.limiter.announce(announce);
        }
    }
}

/// One call's slot in a key's window. Released on drop, including when the
/// call is cancelled or panics.
pub struct LimitPermit {
    limiter: Arc<ProviderLimiter>,
    tenant: CredentialScope,
    ticket: Mutex<Ticket>,
    started: Instant,
}

impl std::fmt::Debug for LimitPermit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LimitPermit")
            .field("label", &self.limiter.label)
            .finish_non_exhaustive()
    }
}

impl LimitPermit {
    /// The provider answered the call.
    pub fn succeeded(&self, signal: &RateSignal) {
        let now = Instant::now();
        let (change, window, announce) = {
            let mut state = self.limiter.state.lock();
            let ticket = *self.ticket.lock();
            let change = state.limit.succeeded(
                now,
                ticket,
                signal,
                now.saturating_duration_since(self.started),
            );
            let announce = match change {
                Change::Grew { .. } => state.dispatch(now),
                // Queued calls must time a pause the response set.
                Change::Shrunk { .. } | Change::Paused { .. } => {
                    let opening = state.limit.next_opening(now);
                    let fresh =
                        !state.queue.is_empty() && opening.is_some() && state.announced != opening;
                    if fresh {
                        state.announced = opening;
                    }
                    fresh
                }
                Change::None | Change::SpendCapped { .. } => false,
            };
            (change, state.limit.window(), announce)
        };
        self.limiter.announce(announce);
        self.limiter.log(change, None, false, window);
    }

    /// The provider refused the call for capacity. Answers when it may be sent
    /// again under this permit, or `None` when it must not be.
    pub fn throttled(&self, throttle: Throttle, signal: &RateSignal) -> Option<Instant> {
        let now = Instant::now();
        let (verdict, window, announce) = {
            let mut state = self.limiter.state.lock();
            let mut ticket = self.ticket.lock();
            let verdict = state.limit.throttled(now, *ticket, throttle, signal);
            *ticket = state.limit.renew();
            // Queued calls waiting for a release must time the pause instead.
            let opening = state.limit.next_opening(now);
            let announce =
                !state.queue.is_empty() && opening.is_some() && state.announced != opening;
            if announce {
                state.announced = opening;
            }
            (verdict, state.limit.window(), announce)
        };
        self.limiter.announce(announce);
        self.limiter
            .log(verdict.change, Some(throttle), verdict.first, window);
        verdict.retry_at
    }

    pub fn limiter(&self) -> &Arc<ProviderLimiter> {
        &self.limiter
    }
}

impl Drop for LimitPermit {
    fn drop(&mut self) {
        self.limiter.release(self.tenant);
    }
}

fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests;
