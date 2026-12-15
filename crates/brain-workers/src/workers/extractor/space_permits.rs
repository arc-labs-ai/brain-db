//! Permits for one shard's bounded exact-space queue snapshot.

use std::cell::Cell;

use brain_core::bounds::MachineBounds;
use brain_core::derivation_timing::{InFlight, Reservation};
use tokio::sync::{Semaphore, SemaphorePermit};

/// Machine capacities of the three resources an attempt acquires.
pub struct SpacePermitLimits {
    tenant: usize,
    shard: usize,
    memory: usize,
}

impl SpacePermitLimits {
    pub fn from_bounds(bounds: &MachineBounds) -> Self {
        Self {
            tenant: bounds.tenant_llm_calls,
            shard: bounds.llm_fanout.min(bounds.requests_per_shard),
            memory: bounds.derivation_preparation_slots(),
        }
    }

    pub fn new_pool(&self, batch_size: usize, probing: bool) -> SpacePermits {
        SpacePermits::new(self.shard.min(batch_size), self.memory, probing)
    }

    pub fn new_tenant(&self) -> Semaphore {
        Semaphore::new(self.tenant)
    }

    #[cfg(test)]
    pub fn fixture(tenant: usize, shard: usize, memory: usize) -> Self {
        Self {
            tenant,
            shard,
            memory,
        }
    }
}

pub struct SpacePermits {
    shard: Semaphore,
    memory: Semaphore,
    capacity: usize,
    probing: Cell<bool>,
    resident: Cell<usize>,
    peak: Cell<usize>,
}

impl SpacePermits {
    fn new(capacity: usize, memory: usize, probing: bool) -> Self {
        Self {
            shard: Semaphore::new(if probing { 1 } else { capacity }),
            memory: Semaphore::new(memory),
            capacity,
            probing: Cell::new(probing),
            resident: Cell::new(0),
            peak: Cell::new(0),
        }
    }

    /// The caller holds its space's admission turn until all three permits
    /// have been acquired. Later LSNs therefore cannot occupy the memory
    /// needed by the head of their own ordered commit stream.
    pub async fn acquire<'a>(&'a self, tenant: &'a Semaphore) -> Option<AttemptPermits<'a>> {
        if self.shard.is_closed() {
            return None;
        }
        let tenant = tenant.acquire().await.ok()?;
        let shard = self.shard.acquire().await.ok()?;
        let permit = self.memory.acquire().await.ok()?;
        if self.shard.is_closed() {
            return None;
        }
        let resident = self.resident.get() + 1;
        self.resident.set(resident);
        self.peak.set(self.peak.get().max(resident));
        Some(AttemptPermits {
            tenant,
            shard,
            memory: PreparationPermit {
                pool: self,
                _bytes: permit,
                _metric: InFlight::Window.reserve(1),
            },
        })
    }

    pub fn close_admission(&self) {
        self.shard.close();
    }

    pub fn recover(&self) {
        if self.probing.replace(false) && !self.shard.is_closed() {
            self.shard.add_permits(self.capacity - 1);
        }
    }

    pub fn peak(&self) -> usize {
        self.peak.get()
    }
}

pub struct AttemptPermits<'a> {
    tenant: SemaphorePermit<'a>,
    shard: SemaphorePermit<'a>,
    memory: PreparationPermit<'a>,
}

impl<'a> AttemptPermits<'a> {
    /// Completed preparations keep their byte charge until ordered settlement.
    pub fn prepared(self) -> PreparationPermit<'a> {
        let Self {
            tenant,
            shard,
            memory,
        } = self;
        drop((tenant, shard));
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

    #[test]
    fn ten_thousand_waiters_respect_every_permit() {
        glommio::LocalExecutor::default().run(async {
            let tenants = [Semaphore::new(2), Semaphore::new(2), Semaphore::new(2)];
            let pool = SpacePermits::new(4, 3, false);
            let active = [Cell::new(0), Cell::new(0), Cell::new(0)];
            let shard_active = Cell::new(0);
            let prepared = Cell::new(0);
            let completed = Cell::new(0);
            let mut tasks: FuturesUnordered<_> = (0..10_000)
                .map(|index| {
                    let (tenants, pool, active, shard_active, prepared, completed) = (
                        &tenants,
                        &pool,
                        &active,
                        &shard_active,
                        &prepared,
                        &completed,
                    );
                    async move {
                        let tenant = index % tenants.len();
                        let permits = pool.acquire(&tenants[tenant]).await.unwrap();
                        active[tenant].set(active[tenant].get() + 1);
                        shard_active.set(shard_active.get() + 1);
                        prepared.set(prepared.get() + 1);
                        assert!(active[tenant].get() <= 2);
                        assert!(shard_active.get() <= 4);
                        assert!(prepared.get() <= 3);
                        yield_now().await;
                        active[tenant].set(active[tenant].get() - 1);
                        shard_active.set(shard_active.get() - 1);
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
            assert_eq!(pool.shard.available_permits(), 4);
            assert_eq!(pool.memory.available_permits(), 3);
            assert!(tenants.iter().all(|tenant| tenant.available_permits() == 2));
        });
    }

    #[test]
    fn errors_and_cancellation_release_partial_and_complete_acquisitions() {
        glommio::LocalExecutor::default().run(async {
            let tenant = Semaphore::new(1);
            let pool = SpacePermits::new(1, 1, false);
            {
                let _shard = pool.shard.try_acquire().unwrap();
                let mut waiting = Box::pin(pool.acquire(&tenant));
                assert!(poll_once(waiting.as_mut()).await.is_none());
                assert_eq!(tenant.available_permits(), 0);
                drop(waiting);
                assert_eq!(tenant.available_permits(), 1);
            }
            {
                let _memory = pool.memory.try_acquire().unwrap();
                let mut waiting = Box::pin(pool.acquire(&tenant));
                assert!(poll_once(waiting.as_mut()).await.is_none());
                assert_eq!(tenant.available_permits(), 0);
                assert_eq!(pool.shard.available_permits(), 0);
                drop(waiting);
                assert_eq!(tenant.available_permits(), 1);
                assert_eq!(pool.shard.available_permits(), 1);
            }

            let failed = async {
                let _permits = pool.acquire(&tenant).await.unwrap();
                Err::<(), _>("stage failed")
            }
            .await;
            assert!(failed.is_err());
            let mut running = Box::pin(async {
                let _permits = pool.acquire(&tenant).await.unwrap();
                std::future::pending::<()>().await;
            });
            assert!(poll_once(running.as_mut()).await.is_none());
            assert_eq!(pool.memory.available_permits(), 0);
            drop(running);
            assert_eq!(pool.memory.available_permits(), 1);
            assert_eq!(pool.shard.available_permits(), 1);
            assert_eq!(tenant.available_permits(), 1);
            assert_eq!(pool.resident.get(), 0);
        });
    }

    #[test]
    fn throttling_closes_admission_and_probe_success_restores_capacity() {
        glommio::LocalExecutor::default().run(async {
            let tenant = Semaphore::new(4);
            let pool = SpacePermits::new(3, 3, false);
            let running = pool.acquire(&tenant).await.unwrap();
            pool.close_admission();
            assert!(pool.acquire(&tenant).await.is_none());
            drop(running);
            assert!(pool.acquire(&tenant).await.is_none());
            assert_eq!(tenant.available_permits(), 4);
            assert_eq!(pool.memory.available_permits(), 3);

            let pool = SpacePermits::new(3, 3, true);
            let probe = pool.acquire(&tenant).await.unwrap();
            let mut queued = std::pin::pin!(pool.acquire(&tenant));
            assert!(poll_once(queued.as_mut()).await.is_none());
            pool.recover();
            pool.recover();
            let second = queued.await.unwrap();
            let third = pool.acquire(&tenant).await.unwrap();
            assert_eq!(pool.shard.available_permits(), 0);
            drop((probe, second, third));
            assert_eq!(pool.shard.available_permits(), 3);
        });
    }
}
