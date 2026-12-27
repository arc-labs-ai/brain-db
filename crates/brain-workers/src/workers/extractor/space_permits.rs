//! Permits for one shard's exact-space derivations.
//!
//! Two resources bound in-flight work, and neither is a count of memories or
//! spaces. Bytes are the shard's resident bound: each memory reserves the
//! bytes its derivation state occupies from the shard's share of the
//! machine's derivation budget, from the moment it is loaded until its
//! ordered commit settles, so a large memory takes proportionally more of the
//! budget and a finished result waiting for the memories ahead of it holds
//! bytes only. Provider call slots are the call bound: a tenant's slots are
//! its share of the adaptive window of the provider key its completions
//! resolve to, held only while the memory's derivation calls the provider,
//! so the calls in flight follow what the provider accepts and a result
//! waiting for commit never takes a call away. Neither counts write lanes: a
//! composition writes nothing, and its commit takes a lane of the space's
//! write path when it settles. The scheduler keeps loading queued memories,
//! space after space, while the bytes it holds stay under the same budget.

use std::cell::Cell;

use brain_core::bounds::{MachineBounds, PER_MEMORY_PREP_BYTES};
use brain_core::derivation_timing::{InFlight, Reservation};
use brain_llm::providers::limiter::{ProviderSlot, ProviderSlots};
use tokio::sync::{Semaphore, SemaphorePermit};

use super::CycleDeadline;

/// Bytes are counted on the semaphore in KiB, so a budget of terabytes still
/// fits its `u32` acquisitions.
const BYTE_UNIT: u64 = 1024;

/// The machine capacities an attempt acquires: its tenant's provider call
/// slots, and the shard's resident bytes.
pub struct SpacePermitLimits {
    tenant: TenantSlots,
    bytes: u64,
}

/// How a tenant's provider call slots are sized.
enum TenantSlots {
    /// The tenant's share of its provider key's adaptive window.
    Adaptive,
    /// A fixed count.
    #[cfg(test)]
    Fixed(usize),
}

impl SpacePermitLimits {
    pub fn from_bounds(bounds: &MachineBounds) -> Self {
        Self {
            tenant: TenantSlots::Adaptive,
            bytes: (bounds.derivation_preparation_bytes / BYTE_UNIT).max(1) * BYTE_UNIT,
        }
    }

    /// Bytes the shard's loaded, unsettled memories may hold: the scheduler
    /// loads a further space, or more rows of an open one, while its held
    /// bytes are under this. A space's queue page is loaded whole, so the
    /// holding can pass the budget by at most one page, and a space is always
    /// loaded when nothing is held.
    pub fn resident_bytes(&self) -> u64 {
        self.bytes
    }

    /// Bytes one memory of `text_bytes` holds while resident: its
    /// [`preparation_bytes`], and never more than the whole budget, so a
    /// memory larger than the budget still runs, alone.
    pub fn charge(&self, text_bytes: usize) -> u64 {
        preparation_bytes(text_bytes)
            .div_ceil(BYTE_UNIT)
            .saturating_mul(BYTE_UNIT)
            .min(self.bytes)
    }

    pub fn new_pool(&self, probing: bool) -> SpacePermits {
        SpacePermits::new(self.bytes, probing)
    }

    /// The provider call slots of the namespace named `namespace`.
    pub fn new_tenant(&self, namespace: &str) -> ProviderSlots {
        match self.tenant {
            TenantSlots::Adaptive => brain_llm::providers::pool::namespace_slots(namespace),
            #[cfg(test)]
            TenantSlots::Fixed(slots) => ProviderSlots::fixed(slots),
        }
    }

    /// Every tenant held to `tenant` provider calls, and the shard to
    /// `bytes` resident.
    #[cfg(test)]
    pub fn fixture(tenant: usize, bytes: u64) -> Self {
        Self {
            tenant: TenantSlots::Fixed(tenant),
            bytes: (bytes / BYTE_UNIT).max(1) * BYTE_UNIT,
        }
    }

    /// The machine's limits with every tenant held to `slots` provider calls.
    #[cfg(test)]
    pub fn with_tenant_slots(self, slots: usize) -> Self {
        Self {
            tenant: TenantSlots::Fixed(slots),
            ..self
        }
    }
}

/// Bytes one memory's derivation holds while resident: its text, the prompt
/// that carries it, and the preparation and response state every memory has.
pub fn preparation_bytes(text_bytes: usize) -> u64 {
    PER_MEMORY_PREP_BYTES.saturating_add((text_bytes as u64).saturating_mul(2))
}

/// The shard's admission state and resident bytes for one run.
///
/// The gate is open, admits one attempt at a time while the provider is
/// being probed after throttling, or is closed. It bounds nothing else: an
/// open gate's width is the semaphore's maximum, and the calls in flight are
/// bounded by the tenants' provider slots and the resident bytes.
pub struct SpacePermits {
    gate: Semaphore,
    closed: Semaphore,
    bytes: Semaphore,
    byte_units: u32,
    probing: Cell<bool>,
    calls: Cell<usize>,
    calls_peak: Cell<usize>,
    resident: Cell<usize>,
    peak: Cell<usize>,
}

impl SpacePermits {
    fn new(bytes: u64, probing: bool) -> Self {
        let byte_units = u32::try_from(bytes / BYTE_UNIT)
            .unwrap_or(u32::MAX)
            .clamp(1, Semaphore::MAX_PERMITS as u32);
        Self {
            gate: Semaphore::new(if probing { 1 } else { Semaphore::MAX_PERMITS }),
            closed: Semaphore::new(0),
            bytes: Semaphore::new(byte_units as usize),
            byte_units,
            probing: Cell::new(probing),
            calls: Cell::new(0),
            calls_peak: Cell::new(0),
            resident: Cell::new(0),
            peak: Cell::new(0),
        }
    }

    /// The caller holds its space's admission turn until every permit has
    /// been acquired, so a later LSN never holds bytes the head of its own
    /// ordered commit stream waits for. Bytes come first: an attempt waiting
    /// for a provider call slot already owns the state it will fill, and one
    /// waiting for bytes holds nothing. A reservation larger than the whole
    /// budget takes the whole budget.
    pub async fn acquire_until<'a, 't>(
        &'a self,
        tenant: &'t ProviderSlots,
        bytes: u64,
        deadline: CycleDeadline,
    ) -> Result<AttemptPermits<'a, 't>, AdmissionFailure> {
        if deadline.expired() {
            return Err(AdmissionFailure::Deadline);
        }
        futures_lite::future::or(
            async {
                self.acquire(tenant, bytes)
                    .await
                    .ok_or(AdmissionFailure::Closed)
            },
            async {
                glommio::timer::sleep(deadline.remaining()).await;
                Err(AdmissionFailure::Deadline)
            },
        )
        .await
    }

    async fn acquire<'a, 't>(
        &'a self,
        tenant: &'t ProviderSlots,
        bytes: u64,
    ) -> Option<AttemptPermits<'a, 't>> {
        futures_lite::future::or(self.reserve(tenant, bytes), async {
            let _ = self.closed.acquire().await;
            None
        })
        .await
    }

    async fn reserve<'a, 't>(
        &'a self,
        tenant: &'t ProviderSlots,
        bytes: u64,
    ) -> Option<AttemptPermits<'a, 't>> {
        if self.gate.is_closed() {
            return None;
        }
        let units = u32::try_from(bytes.div_ceil(BYTE_UNIT))
            .unwrap_or(u32::MAX)
            .clamp(1, self.byte_units);
        let reserved = self.bytes.acquire_many(units).await.ok()?;
        let call = self.reserve_call(tenant).await?;
        let resident = self.resident.get() + 1;
        self.resident.set(resident);
        self.peak.set(self.peak.get().max(resident));
        Some(AttemptPermits {
            call,
            memory: PreparationPermit {
                pool: self,
                _bytes: reserved,
                _metric: InFlight::Window.reserve(1),
            },
        })
    }

    async fn reserve_call<'a, 't>(
        &'a self,
        tenant: &'t ProviderSlots,
    ) -> Option<CallPermit<'a, 't>> {
        if self.closed() {
            return None;
        }
        let tenant = tenant.admit().await?;
        let gate = self.gate.acquire().await.ok()?;
        if self.closed() {
            return None;
        }
        let calls = self.calls.get() + 1;
        self.calls.set(calls);
        self.calls_peak.set(self.calls_peak.get().max(calls));
        Some(CallPermit {
            pool: self,
            _tenant: tenant,
            _gate: gate,
        })
    }

    /// A preparation already owns its bytes. Refreshing takes only a call seat.
    pub async fn refresh<T>(
        &self,
        tenant: &ProviderSlots,
        work: impl std::future::Future<Output = T>,
    ) -> Option<T> {
        futures_lite::future::or(
            async {
                let _ = self.closed.acquire().await;
                None
            },
            async {
                let _call = self.reserve_call(tenant).await?;
                Some(work.await)
            },
        )
        .await
    }

    pub fn close_admission(&self) {
        self.gate.close();
        self.closed.close();
    }

    pub fn closed(&self) -> bool {
        self.gate.is_closed()
    }

    pub fn recover(&self) {
        if self.probing.replace(false) && !self.gate.is_closed() {
            self.gate.add_permits(Semaphore::MAX_PERMITS - 1);
        }
    }

    /// The most memories that held resident bytes at once.
    pub fn peak(&self) -> usize {
        self.peak.get()
    }

    /// The most memories that held a provider call slot at once.
    pub fn calls_peak(&self) -> usize {
        self.calls_peak.get()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdmissionFailure {
    Closed,
    Deadline,
}

/// A provider call slot and the admission gate, held while the memory's
/// derivation may call the provider.
struct CallPermit<'a, 't> {
    pool: &'a SpacePermits,
    _tenant: ProviderSlot<'t>,
    _gate: SemaphorePermit<'a>,
}

impl Drop for CallPermit<'_, '_> {
    fn drop(&mut self) {
        self.pool.calls.set(self.pool.calls.get() - 1);
    }
}

pub struct AttemptPermits<'a, 't> {
    call: CallPermit<'a, 't>,
    memory: PreparationPermit<'a>,
}

impl<'a> AttemptPermits<'a, '_> {
    /// A completed preparation gives its call slot back and keeps its bytes
    /// until ordered settlement.
    pub fn prepared(self) -> PreparationPermit<'a> {
        let Self { call, memory } = self;
        drop(call);
        memory
    }
}

pub struct PreparationPermit<'a> {
    pool: &'a SpacePermits,
    _bytes: SemaphorePermit<'a>,
    _metric: Reservation,
}

impl Drop for PreparationPermit<'_> {
    fn drop(&mut self) {
        self.pool.resident.set(self.pool.resident.get() - 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_lite::future::{poll_once, yield_now};
    use futures_util::stream::{FuturesUnordered, StreamExt as _};
    use std::time::{Duration, Instant};

    /// The shard's resident bound is the derivation budget's per-shard bytes;
    /// no memory count caps it, so a machine with more memory holds more.
    #[test]
    fn the_resident_bound_is_the_shards_preparation_bytes() {
        let resolve = |share: u64| {
            brain_core::bounds::resolve(
                &brain_core::bounds::Probe {
                    derivation_share_bytes: Some(share),
                    shards: 4,
                    ..brain_core::bounds::Probe::unconfigured()
                },
                &brain_core::bounds::Overrides::default(),
            )
        };
        for share in [1 << 30, 4 << 30] {
            let bounds = resolve(share);
            let limits = SpacePermitLimits::from_bounds(&bounds);
            assert_eq!(limits.resident_bytes(), bounds.derivation_preparation_bytes);
            assert!(limits.resident_bytes() / PER_MEMORY_PREP_BYTES > 64);
        }
        assert_eq!(
            SpacePermitLimits::from_bounds(&resolve(4 << 30)).resident_bytes(),
            4 * SpacePermitLimits::from_bounds(&resolve(1 << 30)).resident_bytes(),
        );
    }

    /// One shard keeps more than sixty-four provider calls in flight when its
    /// bytes and its tenant's window allow: no memory count gates calls.
    #[test]
    fn calls_in_flight_follow_bytes_and_the_window_not_a_memory_count() {
        glommio::LocalExecutor::default().run(async {
            const CALLS: usize = 200;
            let tenant = ProviderSlots::fixed(CALLS);
            let pool = SpacePermits::new(CALLS as u64 * BYTE_UNIT, false);
            let mut held = Vec::new();
            for _ in 0..CALLS {
                held.push(pool.acquire(&tenant, BYTE_UNIT).await.unwrap());
            }
            assert_eq!(pool.calls_peak(), CALLS);
            assert_eq!(tenant.available(), 0);
            assert_eq!(pool.bytes.available_permits(), 0);
            drop(held);
            assert_eq!(pool.bytes.available_permits(), CALLS);
            assert_eq!(tenant.available(), CALLS);
        });
    }

    /// A result waiting for ordered commit holds its bytes and no call slot:
    /// the next memory takes the slot, and the byte cap blocks admission
    /// until the waiting result's commit releases its bytes.
    #[test]
    fn a_result_awaiting_commit_holds_bytes_only_and_its_commit_frees_admission() {
        glommio::LocalExecutor::default().run(async {
            let tenant = ProviderSlots::fixed(1);
            let pool = SpacePermits::new(2 * BYTE_UNIT, false);
            let first = pool.acquire(&tenant, BYTE_UNIT).await.unwrap();
            assert_eq!(tenant.available(), 0);
            let awaiting_commit = first.prepared();
            assert_eq!(
                (tenant.available(), pool.bytes.available_permits()),
                (1, 1),
                "a prepared result gives its call slot back and keeps its bytes"
            );
            let second = pool.acquire(&tenant, BYTE_UNIT).await.unwrap();
            let _second = second.prepared();
            let mut third = Box::pin(pool.acquire(&tenant, BYTE_UNIT));
            assert!(poll_once(third.as_mut()).await.is_none(), "bytes are spent");
            assert_eq!(tenant.available(), 1, "the byte wait holds no call slot");
            drop(awaiting_commit);
            let third = third.await.unwrap();
            assert_eq!((pool.calls_peak(), pool.peak()), (1, 2));
            drop(third);
        });
    }

    /// A memory's charge grows with its text, so large memories take
    /// proportionally more of the budget and fewer of them are resident; one
    /// larger than the whole budget still runs, alone.
    #[test]
    fn large_memories_take_proportionally_more_of_the_budget() {
        let limits = SpacePermitLimits::fixture(64, 64 * PER_MEMORY_PREP_BYTES);
        let small = limits.charge(1024);
        let large = limits.charge(PER_MEMORY_PREP_BYTES as usize * 4);
        assert_eq!(small, PER_MEMORY_PREP_BYTES + 2048);
        assert_eq!(large, 9 * PER_MEMORY_PREP_BYTES);
        assert_eq!(limits.charge(usize::MAX), limits.resident_bytes());

        glommio::LocalExecutor::default().run(async {
            let tenant = ProviderSlots::fixed(64);
            let pool = limits.new_pool(false);
            let mut held = Vec::new();
            loop {
                let mut next = Box::pin(pool.acquire(&tenant, large));
                match poll_once(next.as_mut()).await {
                    Some(permits) => held.push(permits.unwrap()),
                    None => break,
                }
            }
            assert_eq!(held.len(), 7, "64 minimum memories hold seven of nine each");
            drop(held);
            let mut held = Vec::new();
            loop {
                let mut next = Box::pin(pool.acquire(&tenant, small));
                match poll_once(next.as_mut()).await {
                    Some(permits) => held.push(permits.unwrap()),
                    None => break,
                }
            }
            assert_eq!(held.len(), 62, "64 KiB units hold 62 memories of 66 KiB");
            drop(held);
            let whole = pool.acquire(&tenant, u64::MAX).await.unwrap();
            assert_eq!(pool.bytes.available_permits(), 0);
            drop(whole);
        });
    }

    #[test]
    fn ten_thousand_waiters_respect_every_permit() {
        glommio::LocalExecutor::default().run(async {
            let tenants = [
                ProviderSlots::fixed(2),
                ProviderSlots::fixed(2),
                ProviderSlots::fixed(2),
            ];
            let pool = SpacePermits::new(5 * BYTE_UNIT, false);
            let active = [Cell::new(0), Cell::new(0), Cell::new(0)];
            let prepared = Cell::new(0);
            let peak_prepared = Cell::new(0);
            let completed = Cell::new(0);
            let mut tasks: FuturesUnordered<_> = (0..10_000)
                .map(|index| {
                    let (tenants, pool, active, prepared, peak_prepared, completed) = (
                        &tenants,
                        &pool,
                        &active,
                        &prepared,
                        &peak_prepared,
                        &completed,
                    );
                    async move {
                        let tenant = index % tenants.len();
                        let permits = pool.acquire(&tenants[tenant], BYTE_UNIT).await.unwrap();
                        active[tenant].set(active[tenant].get() + 1);
                        prepared.set(prepared.get() + 1);
                        peak_prepared.set(peak_prepared.get().max(prepared.get()));
                        assert!(active[tenant].get() <= 2);
                        assert!(prepared.get() <= 5);
                        yield_now().await;
                        active[tenant].set(active[tenant].get() - 1);
                        let memory = permits.prepared();
                        yield_now().await;
                        prepared.set(prepared.get() - 1);
                        drop(memory);
                        completed.set(completed.get() + 1);
                    }
                })
                .collect();
            assert_eq!(tasks.len(), 10_000);
            while tasks.next().await.is_some() {}
            assert_eq!(completed.get(), 10_000);
            assert_eq!(pool.peak(), 5);
            assert_eq!(peak_prepared.get(), 5);
            assert!(pool.calls_peak() <= 5);
            assert_eq!(pool.bytes.available_permits(), 5);
            assert_eq!(pool.resident.get(), 0);
            assert_eq!(pool.calls.get(), 0);
            assert!(tenants.iter().all(|tenant| tenant.available() == 2));
        });
    }

    #[test]
    fn closing_admission_wakes_waiters_at_every_exhausted_resource() {
        glommio::LocalExecutor::default().run(async {
            for (index, capacity) in (1..=6).enumerate() {
                let tenant = ProviderSlots::fixed(1);
                let pool = SpacePermits::new(capacity * BYTE_UNIT, index % 3 == 2);
                let memory =
                    (index % 3 == 0).then(|| pool.bytes.try_acquire_many(capacity as u32).unwrap());
                let call = if index % 3 == 1 {
                    tenant.admit().await
                } else {
                    None
                };
                let gate = (index % 3 == 2).then(|| pool.gate.try_acquire().unwrap());
                let mut waiting = std::pin::pin!(pool.acquire(&tenant, BYTE_UNIT));
                assert!(poll_once(waiting.as_mut()).await.is_none());
                pool.close_admission();
                futures_lite::future::or(async { assert!(waiting.await.is_none()) }, async {
                    glommio::timer::sleep(Duration::from_secs(1)).await;
                    panic!("admission close did not wake the waiter");
                })
                .await;
                drop((memory, call, gate));
                assert_eq!(pool.bytes.available_permits(), capacity as usize);
                assert_eq!(tenant.available(), 1);
                assert_eq!((pool.calls.get(), pool.resident.get()), (0, 0));
            }
        });
    }

    #[test]
    fn an_admission_deadline_returns_its_partial_reservation() {
        glommio::LocalExecutor::default().run(async {
            let tenant = ProviderSlots::fixed(1);
            let pool = SpacePermits::new(BYTE_UNIT, false);
            let call = tenant.admit().await.unwrap();
            let deadline = CycleDeadline::new(Instant::now(), Duration::from_millis(100));
            futures_lite::future::or(
                async {
                    let result = pool.acquire_until(&tenant, BYTE_UNIT, deadline).await;
                    assert!(matches!(result, Err(AdmissionFailure::Deadline)));
                },
                async {
                    glommio::timer::sleep(Duration::from_secs(1)).await;
                    panic!("the admission deadline did not wake the waiter");
                },
            )
            .await;
            assert_eq!(pool.bytes.available_permits(), 1);
            drop(call);
            assert!(pool.acquire(&tenant, BYTE_UNIT).await.is_some());
            assert_eq!((pool.calls.get(), pool.resident.get()), (0, 0));
        });
    }

    #[test]
    fn errors_and_cancellation_release_partial_and_complete_acquisitions() {
        glommio::LocalExecutor::default().run(async {
            let tenant = ProviderSlots::fixed(1);
            let pool = SpacePermits::new(BYTE_UNIT, false);
            {
                let probing = SpacePermits::new(BYTE_UNIT, true);
                let _gate = probing.gate.try_acquire().unwrap();
                let mut waiting = Box::pin(probing.acquire(&tenant, BYTE_UNIT));
                assert!(poll_once(waiting.as_mut()).await.is_none());
                assert_eq!(tenant.available(), 0);
                assert_eq!(probing.bytes.available_permits(), 0);
                drop(waiting);
                assert_eq!(tenant.available(), 1);
                assert_eq!(probing.bytes.available_permits(), 1);
            }
            {
                let _memory = pool.bytes.try_acquire().unwrap();
                let mut waiting = Box::pin(pool.acquire(&tenant, BYTE_UNIT));
                assert!(poll_once(waiting.as_mut()).await.is_none());
                assert_eq!(
                    tenant.available(),
                    1,
                    "an attempt waiting for bytes holds no provider permit"
                );
                drop(waiting);
            }

            let failed = async {
                let _permits = pool.acquire(&tenant, BYTE_UNIT).await.unwrap();
                Err::<(), _>("stage failed")
            }
            .await;
            assert!(failed.is_err());
            let mut running = Box::pin(async {
                let _permits = pool.acquire(&tenant, BYTE_UNIT).await.unwrap();
                std::future::pending::<()>().await;
            });
            assert!(poll_once(running.as_mut()).await.is_none());
            assert_eq!(pool.bytes.available_permits(), 0);
            drop(running);
            assert_eq!(pool.bytes.available_permits(), 1);
            assert_eq!(tenant.available(), 1);
            assert_eq!((pool.resident.get(), pool.calls.get()), (0, 0));
        });
    }

    #[test]
    fn throttling_closes_admission_and_probe_success_restores_capacity() {
        glommio::LocalExecutor::default().run(async {
            let tenant = ProviderSlots::fixed(4);
            let pool = SpacePermits::new(3 * BYTE_UNIT, false);
            let running = pool.acquire(&tenant, BYTE_UNIT).await.unwrap();
            pool.close_admission();
            assert!(pool.acquire(&tenant, BYTE_UNIT).await.is_none());
            drop(running);
            assert!(pool.acquire(&tenant, BYTE_UNIT).await.is_none());
            assert_eq!(tenant.available(), 4);
            assert_eq!(pool.bytes.available_permits(), 3);

            let pool = SpacePermits::new(3 * BYTE_UNIT, true);
            let probe = pool.acquire(&tenant, BYTE_UNIT).await.unwrap();
            let mut queued = std::pin::pin!(pool.acquire(&tenant, BYTE_UNIT));
            assert!(poll_once(queued.as_mut()).await.is_none());
            pool.recover();
            pool.recover();
            let second = queued.await.unwrap();
            let third = pool.acquire(&tenant, BYTE_UNIT).await.unwrap();
            assert_eq!(pool.calls_peak(), 3);
            drop((probe, second, third));
            assert_eq!(pool.gate.available_permits(), Semaphore::MAX_PERMITS);
        });
    }
}
