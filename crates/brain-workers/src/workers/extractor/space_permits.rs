//! Permits for one shard's exact-space derivations.
//!
//! What bounds in-flight work is data and external capacity, never a count of
//! memories or spaces: each attempt reserves the bytes its derivation state
//! occupies from the shard's share of the machine's derivation budget, then
//! waits for its tenant's provider call slot and the shard's composition
//! permit. A tenant's slots are its share of the adaptive window of the
//! provider key its completions resolve to, so the calls in flight follow what
//! the provider accepts. The composition permits are the shard's
//! resident-memory bound: the memories whose preparation the machine affords
//! to hold at once, so however far the window grows, the shard never holds
//! more compositions than its memory pays for. Neither counts write lanes: a
//! composition writes nothing, and its commit takes a lane of the space's
//! write path when it settles. The scheduler keeps loading queued memories,
//! space after space, while the memories it holds stay under the same bound,
//! so the provider slots stay busy however the pending work is spread over
//! spaces.

use std::cell::Cell;

use brain_core::bounds::{MachineBounds, PER_MEMORY_PREP_BYTES};
use brain_core::derivation_timing::{InFlight, Reservation};
use brain_llm::providers::limiter::{ProviderSlot, ProviderSlots};
use tokio::sync::{Semaphore, SemaphorePermit};

/// Bytes are counted on the semaphore in KiB, so a budget of terabytes still
/// fits its `u32` acquisitions.
const BYTE_UNIT: u64 = 1024;

/// Machine capacities of the three resources an attempt acquires, and the
/// queued memories the scheduler holds loaded at once.
pub struct SpacePermitLimits {
    tenant: TenantSlots,
    compositions: usize,
    bytes: u64,
    resident_rows: usize,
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
        let resident = bounds.inflight_memories.max(1);
        Self {
            tenant: TenantSlots::Adaptive,
            compositions: resident,
            bytes: bounds.derivation_preparation_bytes,
            resident_rows: resident,
        }
    }

    /// Loaded, unsettled memories under which the scheduler loads a further
    /// space or more rows of an open one: the shard's resident-memory bound.
    /// A space's queue page is loaded whole, so the holding can pass the bound
    /// by at most one page, and a space is always loaded when nothing is held.
    pub fn resident_rows(&self) -> usize {
        self.resident_rows
    }

    /// Compositions the shard runs at once, whatever its tenants' windows
    /// allow.
    #[cfg(test)]
    pub fn compositions(&self) -> usize {
        self.compositions
    }

    pub fn new_pool(&self, probing: bool) -> SpacePermits {
        SpacePermits::new(self.compositions, self.bytes, probing)
    }

    /// The provider call slots of the namespace named `namespace`.
    pub fn new_tenant(&self, namespace: &str) -> ProviderSlots {
        match self.tenant {
            TenantSlots::Adaptive => brain_llm::providers::pool::namespace_slots(namespace),
            #[cfg(test)]
            TenantSlots::Fixed(slots) => ProviderSlots::fixed(slots),
        }
    }

    #[cfg(test)]
    pub fn fixture(tenant: usize, compositions: usize, bytes: u64) -> Self {
        Self {
            tenant: TenantSlots::Fixed(tenant),
            compositions,
            bytes,
            resident_rows: usize::MAX,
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

    #[cfg(test)]
    pub fn with_resident_rows(self, resident_rows: usize) -> Self {
        Self {
            resident_rows,
            ..self
        }
    }
}

/// Bytes one memory's derivation holds while admitted: its text, the prompt
/// that carries it, and the preparation and response state every memory has.
pub fn preparation_bytes(text_bytes: usize) -> u64 {
    PER_MEMORY_PREP_BYTES.saturating_add((text_bytes as u64).saturating_mul(2))
}

pub struct SpacePermits {
    compositions: Semaphore,
    bytes: Semaphore,
    byte_units: u32,
    capacity: usize,
    probing: Cell<bool>,
    resident: Cell<usize>,
    peak: Cell<usize>,
}

impl SpacePermits {
    fn new(capacity: usize, bytes: u64, probing: bool) -> Self {
        let byte_units = u32::try_from(bytes / BYTE_UNIT)
            .unwrap_or(u32::MAX)
            .clamp(1, Semaphore::MAX_PERMITS as u32);
        Self {
            compositions: Semaphore::new(if probing { 1 } else { capacity }),
            bytes: Semaphore::new(byte_units as usize),
            byte_units,
            capacity,
            probing: Cell::new(probing),
            resident: Cell::new(0),
            peak: Cell::new(0),
        }
    }

    /// The caller holds its space's admission turn until all three permits
    /// have been acquired, so a later LSN never holds bytes the head of its
    /// own ordered commit stream waits for. Bytes come first: an attempt
    /// waiting for a provider call slot already owns the state it will fill,
    /// and one waiting for bytes holds nothing. A reservation larger than the
    /// whole budget takes the whole budget.
    pub async fn acquire<'a, 't>(
        &'a self,
        tenant: &'t ProviderSlots,
        bytes: u64,
    ) -> Option<AttemptPermits<'a, 't>> {
        if self.compositions.is_closed() {
            return None;
        }
        let units = u32::try_from(bytes.div_ceil(BYTE_UNIT))
            .unwrap_or(u32::MAX)
            .clamp(1, self.byte_units);
        let reserved = self.bytes.acquire_many(units).await.ok()?;
        let tenant = tenant.admit().await?;
        let composition = self.compositions.acquire().await.ok()?;
        if self.compositions.is_closed() {
            return None;
        }
        let resident = self.resident.get() + 1;
        self.resident.set(resident);
        self.peak.set(self.peak.get().max(resident));
        Some(AttemptPermits {
            tenant,
            composition,
            memory: PreparationPermit {
                pool: self,
                _bytes: reserved,
                _metric: InFlight::Window.reserve(1),
            },
        })
    }

    pub fn close_admission(&self) {
        self.compositions.close();
    }

    pub fn closed(&self) -> bool {
        self.compositions.is_closed()
    }

    /// Attempts admitted and not yet settled, preparing or prepared.
    pub fn resident(&self) -> usize {
        self.resident.get()
    }

    pub fn recover(&self) {
        if self.probing.replace(false) && !self.compositions.is_closed() {
            self.compositions.add_permits(self.capacity - 1);
        }
    }

    pub fn peak(&self) -> usize {
        self.peak.get()
    }
}

pub struct AttemptPermits<'a, 't> {
    tenant: ProviderSlot<'t>,
    composition: SemaphorePermit<'a>,
    memory: PreparationPermit<'a>,
}

impl<'a> AttemptPermits<'a, '_> {
    /// Completed preparations keep their byte charge until ordered settlement.
    pub fn prepared(self) -> PreparationPermit<'a> {
        let Self {
            tenant,
            composition,
            memory,
        } = self;
        drop((tenant, composition));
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

    /// A shard whose namespace's provider window has grown past the WAL
    /// request lane composes up to its resident-memory bound: compositions
    /// write nothing, so the lane never caps them.
    #[test]
    fn compositions_follow_the_resident_memory_bound_not_the_request_lane() {
        let bounds = brain_core::bounds::resolve(
            &brain_core::bounds::Probe {
                derivation_share_bytes: Some(1 << 30),
                shards: 4,
                ..brain_core::bounds::Probe::unconfigured()
            },
            &brain_core::bounds::Overrides::default(),
        );
        let limits = SpacePermitLimits::from_bounds(&bounds);
        assert!(bounds.inflight_memories > bounds.requests_per_shard);
        assert!(bounds.inflight_memories > bounds.llm_fanout);
        assert_eq!(limits.compositions(), bounds.inflight_memories);
        assert_eq!(limits.resident_rows(), bounds.inflight_memories);
    }

    #[test]
    fn ten_thousand_waiters_respect_every_permit() {
        glommio::LocalExecutor::default().run(async {
            let tenants = [
                ProviderSlots::fixed(2),
                ProviderSlots::fixed(2),
                ProviderSlots::fixed(2),
            ];
            let pool = SpacePermits::new(4, 3 * BYTE_UNIT, false);
            let active = [Cell::new(0), Cell::new(0), Cell::new(0)];
            let composing = Cell::new(0);
            let prepared = Cell::new(0);
            let completed = Cell::new(0);
            let mut tasks: FuturesUnordered<_> = (0..10_000)
                .map(|index| {
                    let (tenants, pool, active, composing, prepared, completed) =
                        (&tenants, &pool, &active, &composing, &prepared, &completed);
                    async move {
                        let tenant = index % tenants.len();
                        let permits = pool.acquire(&tenants[tenant], BYTE_UNIT).await.unwrap();
                        active[tenant].set(active[tenant].get() + 1);
                        composing.set(composing.get() + 1);
                        prepared.set(prepared.get() + 1);
                        assert!(active[tenant].get() <= 2);
                        assert!(composing.get() <= 4);
                        assert!(prepared.get() <= 3);
                        yield_now().await;
                        active[tenant].set(active[tenant].get() - 1);
                        composing.set(composing.get() - 1);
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
            assert_eq!(pool.peak(), 3);
            assert_eq!(pool.compositions.available_permits(), 4);
            assert_eq!(pool.bytes.available_permits(), 3);
            assert!(tenants.iter().all(|tenant| tenant.available() == 2));
        });
    }

    #[test]
    fn errors_and_cancellation_release_partial_and_complete_acquisitions() {
        glommio::LocalExecutor::default().run(async {
            let tenant = ProviderSlots::fixed(1);
            let pool = SpacePermits::new(1, BYTE_UNIT, false);
            {
                let _shard = pool.compositions.try_acquire().unwrap();
                let mut waiting = Box::pin(pool.acquire(&tenant, BYTE_UNIT));
                assert!(poll_once(waiting.as_mut()).await.is_none());
                assert_eq!(tenant.available(), 0);
                drop(waiting);
                assert_eq!(tenant.available(), 1);
            }
            {
                let _memory = pool.bytes.try_acquire().unwrap();
                let mut waiting = Box::pin(pool.acquire(&tenant, BYTE_UNIT));
                assert!(poll_once(waiting.as_mut()).await.is_none());
                assert_eq!(
                    (tenant.available(), pool.compositions.available_permits()),
                    (1, 1),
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
            assert_eq!(pool.compositions.available_permits(), 1);
            assert_eq!(tenant.available(), 1);
            assert_eq!(pool.resident.get(), 0);
        });
    }

    #[test]
    fn throttling_closes_admission_and_probe_success_restores_capacity() {
        glommio::LocalExecutor::default().run(async {
            let tenant = ProviderSlots::fixed(4);
            let pool = SpacePermits::new(3, 3 * BYTE_UNIT, false);
            let running = pool.acquire(&tenant, BYTE_UNIT).await.unwrap();
            pool.close_admission();
            assert!(pool.acquire(&tenant, BYTE_UNIT).await.is_none());
            drop(running);
            assert!(pool.acquire(&tenant, BYTE_UNIT).await.is_none());
            assert_eq!(tenant.available(), 4);
            assert_eq!(pool.bytes.available_permits(), 3);

            let pool = SpacePermits::new(3, 3 * BYTE_UNIT, true);
            let probe = pool.acquire(&tenant, BYTE_UNIT).await.unwrap();
            let mut queued = std::pin::pin!(pool.acquire(&tenant, BYTE_UNIT));
            assert!(poll_once(queued.as_mut()).await.is_none());
            pool.recover();
            pool.recover();
            let second = queued.await.unwrap();
            let third = pool.acquire(&tenant, BYTE_UNIT).await.unwrap();
            assert_eq!(pool.compositions.available_permits(), 0);
            drop((probe, second, third));
            assert_eq!(pool.compositions.available_permits(), 3);
        });
    }
}
