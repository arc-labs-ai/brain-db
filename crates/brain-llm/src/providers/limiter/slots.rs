//! A scheduler's provider call slots for one tenant, sized from that tenant's
//! share of its provider key's adaptive window.
//!
//! A scheduler that launches provider calls holds one slot per call it has in
//! flight, so it never queues more calls than the provider will take. How
//! many slots exist is read on every admission: as the key's window grows or
//! halves, so does the count. Until the tenant's first call resolves a key,
//! the slots stand at the window a key starts at.
//!
//! A call waiting for a slot is demand the key's window cannot see on its
//! own, since the call never reaches the key while it waits here. Each wait
//! and each release that leaves a call waiting presses the key, so the window
//! grows from a scheduler's queued work as it does from callers queued at the
//! key itself. A tenant with nothing waiting presses nothing.
//!
//! Executor-agnostic: waiting needs no timer or reactor, only a waker, so a
//! shard executor that is not Tokio can await it. Waiters are admitted in
//! arrival order, one per freed slot; a cancelled wait leaks no slot.

use std::collections::VecDeque;
use std::sync::Arc;

use parking_lot::Mutex;
use tokio::sync::oneshot;

use super::registry::Limiters;
use crate::resolver::CredentialScope;

enum Capacity {
    Fixed(usize),
    Tenant {
        limiters: Arc<Limiters>,
        tenant: CredentialScope,
    },
}

#[derive(Default)]
struct SlotsState {
    held: usize,
    queue: VecDeque<(u64, oneshot::Sender<()>)>,
    next_id: u64,
    closed: bool,
}

/// One tenant's provider call slots.
pub struct ProviderSlots {
    capacity: Capacity,
    state: Mutex<SlotsState>,
}

impl std::fmt::Debug for ProviderSlots {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderSlots")
            .field("capacity", &self.capacity())
            .field("held", &self.state.lock().held)
            .finish_non_exhaustive()
    }
}

impl ProviderSlots {
    /// Slots that never change count, for a scheduler held to a fixed
    /// allowance.
    #[must_use]
    pub fn fixed(slots: usize) -> Self {
        Self::over(Capacity::Fixed(slots.max(1)))
    }

    /// Slots for `tenant`, sized from its share of the window of the key its
    /// clients last resolved in `limiters`.
    #[must_use]
    pub fn for_tenant(limiters: Arc<Limiters>, tenant: CredentialScope) -> Self {
        Self::over(Capacity::Tenant { limiters, tenant })
    }

    fn over(capacity: Capacity) -> Self {
        Self {
            capacity,
            state: Mutex::new(SlotsState::default()),
        }
    }

    /// Slots that exist right now; at least one.
    pub fn capacity(&self) -> usize {
        match &self.capacity {
            Capacity::Fixed(slots) => *slots,
            Capacity::Tenant { limiters, tenant } => limiters.tenant_share(*tenant),
        }
        .max(1)
    }

    /// One micro-batch's width: `configured`, never wider than the slots that
    /// exist right now, so a refusal that halves the key's window narrows the
    /// next micro-batch with it. At least one.
    pub fn fanout(&self, configured: usize) -> usize {
        configured.min(self.capacity()).max(1)
    }

    /// Slots free right now.
    pub fn available(&self) -> usize {
        self.capacity().saturating_sub(self.state.lock().held)
    }

    /// Wait for a slot. `None` once the slots are closed.
    pub async fn admit(&self) -> Option<ProviderSlot<'_>> {
        let (id, handed) = {
            let mut state = self.state.lock();
            if state.closed {
                return None;
            }
            self.dispatch(&mut state);
            if state.queue.is_empty() && state.held < self.capacity() {
                state.held += 1;
                return Some(ProviderSlot { slots: self });
            }
            let id = state.next_id;
            state.next_id += 1;
            let (grant, handed) = oneshot::channel();
            state.queue.push_back((id, grant));
            self.press();
            (id, handed)
        };
        let mut waiting = Waiting {
            slots: self,
            id,
            handed,
            settled: false,
        };
        let granted = (&mut waiting.handed).await.is_ok();
        waiting.settled = true;
        granted.then_some(ProviderSlot { slots: self })
    }

    /// Refuse every waiter and every later admission. Slots already held
    /// stay held until dropped.
    pub fn close(&self) {
        let mut state = self.state.lock();
        state.closed = true;
        state.queue.clear();
    }

    fn release(&self) {
        let mut state = self.state.lock();
        state.held = state.held.saturating_sub(1);
        self.dispatch(&mut state);
        if !state.queue.is_empty() {
            self.press();
        }
    }

    /// A call waits for one of these slots: the tenant wants more than its
    /// share of its key's window.
    fn press(&self) {
        if let Capacity::Tenant { limiters, tenant } = &self.capacity {
            limiters.press_for_tenant(*tenant);
        }
    }

    /// Hand free slots to waiters, oldest first.
    fn dispatch(&self, state: &mut SlotsState) {
        while state.held < self.capacity() {
            let Some((_, grant)) = state.queue.pop_front() else {
                return;
            };
            state.held += 1;
            if grant.send(()).is_err() {
                state.held -= 1;
            }
        }
    }
}

/// A waiter's claim. Dropped unsettled, the wait was cancelled: it leaves the
/// queue, and a slot it was already handed goes to the next waiter.
struct Waiting<'a> {
    slots: &'a ProviderSlots,
    id: u64,
    handed: oneshot::Receiver<()>,
    settled: bool,
}

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        if self.settled {
            return;
        }
        let mut state = self.slots.state.lock();
        if let Some(at) = state.queue.iter().position(|(id, _)| *id == self.id) {
            state.queue.remove(at);
            return;
        }
        if self.handed.try_recv().is_ok() {
            state.held = state.held.saturating_sub(1);
            self.slots.dispatch(&mut state);
        }
    }
}

/// One provider call slot, given back on drop.
pub struct ProviderSlot<'a> {
    slots: &'a ProviderSlots,
}

impl std::fmt::Debug for ProviderSlot<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderSlot").finish_non_exhaustive()
    }
}

impl Drop for ProviderSlot<'_> {
    fn drop(&mut self) {
        self.slots.release();
    }
}

#[cfg(test)]
mod tests;
