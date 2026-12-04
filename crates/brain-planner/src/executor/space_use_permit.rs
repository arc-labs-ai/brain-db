//! Exact-generation operation admission. These counters do not authenticate
//! requests or own keys, files, workers or database handles. An operation owner
//! must retain its permit until its actual work and dependent guards finish.

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use brain_storage::SpaceIdentity;

const DRAINING: usize = 1usize << (usize::BITS - 1);
const COUNT_MASK: usize = DRAINING - 1;

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum SpaceUsePermitError {
    #[error("space use capacity must be nonzero and fit the counted state")]
    InvalidCapacity,
    #[error("space use targets a different generation")]
    WrongGeneration,
    #[error("space generation is draining")]
    Draining,
    #[error("space generation operation capacity is exhausted")]
    AtCapacity,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpaceUseState {
    Accepting { active: usize },
    Draining { active: usize },
}

#[derive(Debug)]
struct Shared {
    identity: SpaceIdentity,
    capacity: usize,
    state: AtomicUsize,
}

impl Shared {
    fn state(&self) -> SpaceUseState {
        let state = self.state.load(Ordering::Acquire);
        let active = state & COUNT_MASK;
        if state & DRAINING == 0 {
            SpaceUseState::Accepting { active }
        } else {
            SpaceUseState::Draining { active }
        }
    }

    fn begin_drain(&self) {
        self.state.fetch_or(DRAINING, Ordering::AcqRel);
    }

    fn acquire(
        self: &Arc<Self>,
        identity: SpaceIdentity,
    ) -> Result<SpaceUsePermit, SpaceUsePermitError> {
        if identity != self.identity {
            return Err(SpaceUsePermitError::WrongGeneration);
        }
        let mut observed = self.state.load(Ordering::Acquire);
        loop {
            if observed & DRAINING != 0 {
                return Err(SpaceUsePermitError::Draining);
            }
            if observed >= self.capacity {
                return Err(SpaceUsePermitError::AtCapacity);
            }
            match self.state.compare_exchange_weak(
                observed,
                observed + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Ok(SpaceUsePermit {
                        shared: Arc::clone(self),
                    })
                }
                Err(current) => observed = current,
            }
        }
    }
}

/// The unique drain authority for this gate instance and immutable identity.
#[derive(Debug)]
pub struct SpaceUseGate {
    shared: Arc<Shared>,
}

impl SpaceUseGate {
    pub fn new(identity: SpaceIdentity, capacity: usize) -> Result<Self, SpaceUsePermitError> {
        if capacity == 0 || capacity > COUNT_MASK {
            return Err(SpaceUsePermitError::InvalidCapacity);
        }
        Ok(Self {
            shared: Arc::new(Shared {
                identity,
                capacity,
                state: AtomicUsize::new(0),
            }),
        })
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.shared.identity
    }

    #[must_use]
    pub fn admission(&self) -> SpaceUseAdmission {
        SpaceUseAdmission {
            shared: Arc::clone(&self.shared),
        }
    }

    #[must_use]
    pub fn state(&self) -> SpaceUseState {
        self.shared.state()
    }

    #[must_use]
    pub fn begin_drain(self) -> SpaceUseDrain {
        self.shared.begin_drain();
        SpaceUseDrain {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl Drop for SpaceUseGate {
    fn drop(&mut self) {
        self.shared.begin_drain();
    }
}

/// A clonable admission endpoint, never a counted operation or drain authority.
#[derive(Clone, Debug)]
pub struct SpaceUseAdmission {
    shared: Arc<Shared>,
}

impl SpaceUseAdmission {
    pub fn try_acquire(
        &self,
        identity: SpaceIdentity,
    ) -> Result<SpaceUsePermit, SpaceUsePermitError> {
        self.shared.acquire(identity)
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.shared.identity
    }

    #[must_use]
    pub fn state(&self) -> SpaceUseState {
        self.shared.state()
    }
}

/// A move-only charge. Handoff moves this value; canceling another observer
/// does not release it. Its owner drops it only after the operation finishes.
#[derive(Debug)]
pub struct SpaceUsePermit {
    shared: Arc<Shared>,
}

impl SpaceUsePermit {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.shared.identity
    }
}

impl Drop for SpaceUsePermit {
    fn drop(&mut self) {
        let previous = self.shared.state.fetch_sub(1, Ordering::Release);
        debug_assert!(previous & COUNT_MASK > 0, "a permit owns exactly one count");
    }
}

#[derive(Debug)]
pub struct SpaceUseDrain {
    shared: Arc<Shared>,
}

impl SpaceUseDrain {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.shared.identity
    }

    #[must_use]
    pub fn active(&self) -> usize {
        self.shared.state.load(Ordering::Acquire) & COUNT_MASK
    }

    /// Outstanding work returns this same drain authority for later observation.
    /// Canceling/dropping the observer cannot reopen admission or release work.
    pub fn try_finish(self) -> Result<SpaceUseDrained, Self> {
        if self.active() != 0 {
            return Err(self);
        }
        Ok(SpaceUseDrained {
            shared: self.shared,
        })
    }
}

/// Admission is permanently closed and every accepted permit has dropped.
/// This is use-count evidence, not proof that a database/key owner closed.
#[derive(Debug)]
pub struct SpaceUseDrained {
    shared: Arc<Shared>,
}

impl SpaceUseDrained {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.shared.identity
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::SpaceId;
    use brain_storage::NamespaceUuid;
    use std::sync::{mpsc, Barrier};
    use std::thread;
    use uuid::Uuid;

    fn identity(namespace: u8, space: u8, generation: u8) -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([namespace; 16]),
            SpaceId(Uuid::from_bytes([space; 16])),
            Uuid::from_bytes([generation; 16]),
        )
        .unwrap()
    }

    #[test]
    fn finite_capacity_and_drop_account_for_each_move_only_permit() {
        let id = identity(1, 2, 3);
        let gate = SpaceUseGate::new(id, 2).unwrap();
        let admission = gate.admission();
        let first = admission.try_acquire(id).unwrap();
        let second = admission.try_acquire(id).unwrap();
        assert_eq!(first.identity(), id);
        assert_eq!(gate.state(), SpaceUseState::Accepting { active: 2 });
        assert_eq!(
            admission.try_acquire(id).unwrap_err(),
            SpaceUsePermitError::AtCapacity
        );
        drop(first);
        assert_eq!(gate.state(), SpaceUseState::Accepting { active: 1 });
        let replacement = admission.try_acquire(id).unwrap();
        drop(second);
        drop(replacement);
        assert_eq!(gate.state(), SpaceUseState::Accepting { active: 0 });
    }

    #[test]
    fn zero_and_overflowing_capacity_refuse_before_owner_creation() {
        let id = identity(1, 2, 3);
        for capacity in [0, DRAINING, usize::MAX] {
            assert_eq!(
                SpaceUseGate::new(id, capacity).unwrap_err(),
                SpaceUsePermitError::InvalidCapacity
            );
        }
        let gate = SpaceUseGate::new(id, COUNT_MASK).unwrap();
        let permit = gate.admission().try_acquire(id).unwrap();
        drop(permit);
        assert!(gate.begin_drain().try_finish().is_ok());
    }

    #[test]
    fn sibling_namespace_space_and_stale_incarnation_never_take_a_charge() {
        let id = identity(1, 2, 3);
        let gate = SpaceUseGate::new(id, 1).unwrap();
        let admission = gate.admission();
        for foreign in [identity(4, 2, 3), identity(1, 4, 3), identity(1, 2, 4)] {
            assert_eq!(
                admission.try_acquire(foreign).unwrap_err(),
                SpaceUsePermitError::WrongGeneration
            );
            assert_eq!(gate.state(), SpaceUseState::Accepting { active: 0 });
        }
        drop(admission.try_acquire(id).unwrap());
    }

    #[test]
    fn draining_waits_for_every_accepted_operation_and_refuses_new_ones() {
        let id = identity(1, 2, 3);
        let gate = SpaceUseGate::new(id, 2).unwrap();
        let admission = gate.admission();
        let first = admission.try_acquire(id).unwrap();
        let second = admission.try_acquire(id).unwrap();
        let drain = gate.begin_drain();
        assert_eq!(drain.identity(), id);
        assert_eq!(drain.active(), 2);
        assert_eq!(
            admission.try_acquire(id).unwrap_err(),
            SpaceUsePermitError::Draining
        );
        let drain = drain.try_finish().unwrap_err();
        drop(first);
        let drain = drain.try_finish().unwrap_err();
        assert_eq!(drain.active(), 1);
        drop(second);
        assert_eq!(drain.try_finish().unwrap().identity(), id);
        assert_eq!(admission.state(), SpaceUseState::Draining { active: 0 });
        assert_eq!(
            admission.try_acquire(id).unwrap_err(),
            SpaceUsePermitError::Draining
        );
    }

    #[test]
    fn dropping_gate_or_drain_observer_never_reopens_existing_handles() {
        let id = identity(1, 2, 3);
        let gate = SpaceUseGate::new(id, 1).unwrap();
        let admission = gate.admission();
        let permit = admission.try_acquire(id).unwrap();
        drop(gate);
        assert_eq!(
            admission.try_acquire(id).unwrap_err(),
            SpaceUsePermitError::Draining
        );
        drop(permit);
        assert_eq!(admission.state(), SpaceUseState::Draining { active: 0 });
        let gate = SpaceUseGate::new(id, 1).unwrap();
        let admission = gate.admission();
        let permit = admission.try_acquire(id).unwrap();
        drop(gate.begin_drain());
        assert_eq!(admission.state(), SpaceUseState::Draining { active: 1 });
        drop(permit);
        assert_eq!(
            admission.try_acquire(id).unwrap_err(),
            SpaceUsePermitError::Draining
        );
    }

    #[test]
    fn new_incarnation_has_an_independent_gate_without_rearming_old_handles() {
        let old = identity(1, 2, 3);
        let new = identity(1, 2, 4);
        let old_gate = SpaceUseGate::new(old, 1).unwrap();
        let old_admission = old_gate.admission();
        let drained = old_gate.begin_drain().try_finish().unwrap();
        let new_gate = SpaceUseGate::new(new, 1).unwrap();
        let permit = new_gate.admission().try_acquire(new).unwrap();
        assert_eq!(drained.identity(), old);
        assert_eq!(
            old_admission.try_acquire(old).unwrap_err(),
            SpaceUsePermitError::Draining
        );
        assert_eq!(
            old_admission.try_acquire(new).unwrap_err(),
            SpaceUsePermitError::WrongGeneration
        );
        assert_eq!(new_gate.state(), SpaceUseState::Accepting { active: 1 });
        drop(permit);
    }

    #[test]
    fn cloned_admission_handles_share_capacity_without_cloning_a_permit() {
        let id = identity(1, 2, 3);
        let gate = SpaceUseGate::new(id, 1).unwrap();
        let one = gate.admission();
        let two = one.clone();
        let permit = one.try_acquire(id).unwrap();
        assert_eq!(two.identity(), id);
        assert_eq!(
            two.try_acquire(id).unwrap_err(),
            SpaceUsePermitError::AtCapacity
        );
        drop(one);
        assert_eq!(two.state(), SpaceUseState::Accepting { active: 1 });
        drop(permit);
        drop(two.try_acquire(id).unwrap());
    }

    #[test]
    fn handoff_and_canceled_waiter_keep_worker_owned_permit_counted() {
        let id = identity(1, 2, 3);
        let gate = SpaceUseGate::new(id, 1).unwrap();
        let admission = gate.admission();
        let permit = admission.try_acquire(id).unwrap();
        let (reply, waiter) = mpsc::channel();
        drop(waiter);
        let (started, observed) = mpsc::channel();
        let (release, work) = mpsc::channel();
        let worker = thread::spawn(move || {
            assert!(reply.send(()).is_err());
            assert_eq!(permit.identity(), id);
            started.send(()).unwrap();
            work.recv().unwrap();
            drop(permit);
        });
        observed.recv().unwrap();
        let drain = gate.begin_drain().try_finish().unwrap_err();
        assert_eq!(drain.active(), 1);
        assert_eq!(
            admission.try_acquire(id).unwrap_err(),
            SpaceUsePermitError::Draining
        );
        release.send(()).unwrap();
        worker.join().unwrap();
        assert_eq!(drain.try_finish().unwrap().identity(), id);
    }

    #[test]
    fn concurrent_admit_and_drain_have_one_linearized_outcome() {
        let id = identity(1, 2, 3);
        for _ in 0..64 {
            let gate = SpaceUseGate::new(id, 1).unwrap();
            let admission = gate.admission();
            let later = admission.clone();
            let start = Arc::new(Barrier::new(2));
            let child_start = Arc::clone(&start);
            let worker = thread::spawn(move || {
                child_start.wait();
                admission.try_acquire(id)
            });
            start.wait();
            let drain = gate.begin_drain();
            assert_eq!(
                later.try_acquire(id).unwrap_err(),
                SpaceUsePermitError::Draining
            );
            match worker.join().unwrap() {
                Ok(permit) => {
                    let pending = drain.try_finish().unwrap_err();
                    assert_eq!(pending.active(), 1);
                    drop(permit);
                    assert!(pending.try_finish().is_ok());
                }
                Err(SpaceUsePermitError::Draining) => {
                    assert_eq!(drain.active(), 0);
                    assert!(drain.try_finish().is_ok());
                }
                other => panic!("unexpected admission result {other:?}"),
            }
        }
    }

    #[test]
    fn deterministic_admit_first_and_drain_first_obey_the_same_handshake() {
        let id = identity(1, 2, 3);
        let gate = SpaceUseGate::new(id, 1).unwrap();
        let admission = gate.admission();
        let permit = thread::spawn(move || admission.try_acquire(id).unwrap())
            .join()
            .unwrap();
        let drain = gate.begin_drain().try_finish().unwrap_err();
        assert_eq!(drain.active(), 1);
        drop(permit);
        assert!(drain.try_finish().is_ok());
        let gate = SpaceUseGate::new(id, 1).unwrap();
        let admission = gate.admission();
        let drain = gate.begin_drain();
        assert_eq!(
            thread::spawn(move || admission.try_acquire(id).unwrap_err())
                .join()
                .unwrap(),
            SpaceUsePermitError::Draining
        );
        assert!(drain.try_finish().is_ok());
    }
}
