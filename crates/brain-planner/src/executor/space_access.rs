//! Exact-generation read and write admission. These counters do not
//! authenticate requests or own keys, files, workers or database handles. An
//! operation owner retains its permit until its work and dependent guards finish.

use std::num::NonZeroU64;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use brain_storage::SpaceIdentity;

const DRAINING: usize = 1usize << (usize::BITS - 1);
const WRITER: usize = 1usize << (usize::BITS - 2);
const READER_MASK: usize = WRITER - 1;

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum SpaceAccessError {
    #[error("space read capacity must be nonzero and fit the counted state")]
    InvalidReadCapacity,
    #[error("space access targets a different generation")]
    WrongGeneration,
    #[error("space generation is draining")]
    Draining,
    #[error("space generation read capacity is exhausted")]
    ReadersAtCapacity,
    #[error("space generation already has a writer")]
    WriterHeld,
}

/// How many readers one generation admits at once. Each admitted reader may
/// pin one MVCC snapshot of the generation's records.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpaceReadCapacity(usize);

impl SpaceReadCapacity {
    pub const DEFAULT: Self = Self(64);

    pub fn new(readers: usize) -> Result<Self, SpaceAccessError> {
        if readers == 0 || readers > READER_MASK {
            return Err(SpaceAccessError::InvalidReadCapacity);
        }
        Ok(Self(readers))
    }

    /// The readers that fit `budget_bytes` when each one is charged
    /// `bytes_per_reader`: at least one, at most the counted maximum.
    #[must_use]
    pub fn from_budget(budget_bytes: u64, bytes_per_reader: NonZeroU64) -> Self {
        let readers = (budget_bytes / bytes_per_reader).max(1);
        Self(usize::try_from(readers).map_or(READER_MASK, |readers| readers.min(READER_MASK)))
    }

    #[must_use]
    pub fn get(self) -> usize {
        self.0
    }
}

impl Default for SpaceReadCapacity {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Readers and the single writer are admitted independently: a held write
/// permit never refuses a reader, and held read permits never refuse the
/// writer. Draining refuses both and waits for both.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpaceAccessState {
    Accepting { readers: usize, writer: bool },
    Draining { readers: usize, writer: bool },
}

#[derive(Debug)]
struct AccessShared {
    identity: SpaceIdentity,
    read_capacity: usize,
    state: AtomicUsize,
}

impl AccessShared {
    fn state(&self) -> SpaceAccessState {
        let state = self.state.load(Ordering::Acquire);
        let readers = state & READER_MASK;
        let writer = state & WRITER != 0;
        if state & DRAINING == 0 {
            SpaceAccessState::Accepting { readers, writer }
        } else {
            SpaceAccessState::Draining { readers, writer }
        }
    }

    fn active(&self) -> usize {
        let state = self.state.load(Ordering::Acquire);
        (state & READER_MASK) + usize::from(state & WRITER != 0)
    }

    fn begin_drain(&self) {
        self.state.fetch_or(DRAINING, Ordering::AcqRel);
    }

    fn admit(
        &self,
        identity: SpaceIdentity,
        next: impl Fn(usize) -> Result<usize, SpaceAccessError>,
    ) -> Result<(), SpaceAccessError> {
        if identity != self.identity {
            return Err(SpaceAccessError::WrongGeneration);
        }
        let mut observed = self.state.load(Ordering::Acquire);
        loop {
            if observed & DRAINING != 0 {
                return Err(SpaceAccessError::Draining);
            }
            match self.state.compare_exchange_weak(
                observed,
                next(observed)?,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(()),
                Err(current) => observed = current,
            }
        }
    }
}

/// The unique drain authority for one generation's read and write lanes.
#[derive(Debug)]
pub struct SpaceAccessGate {
    shared: Arc<AccessShared>,
}

impl SpaceAccessGate {
    #[must_use]
    pub fn new(identity: SpaceIdentity, readers: SpaceReadCapacity) -> Self {
        Self {
            shared: Arc::new(AccessShared {
                identity,
                read_capacity: readers.get(),
                state: AtomicUsize::new(0),
            }),
        }
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.shared.identity
    }

    #[must_use]
    pub fn read_capacity(&self) -> SpaceReadCapacity {
        SpaceReadCapacity(self.shared.read_capacity)
    }

    #[must_use]
    pub fn admission(&self) -> SpaceAccessAdmission {
        SpaceAccessAdmission {
            shared: Arc::clone(&self.shared),
        }
    }

    #[must_use]
    pub fn state(&self) -> SpaceAccessState {
        self.shared.state()
    }

    #[must_use]
    pub fn begin_drain(self) -> SpaceAccessDrain {
        self.shared.begin_drain();
        SpaceAccessDrain {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl Drop for SpaceAccessGate {
    fn drop(&mut self) {
        self.shared.begin_drain();
    }
}

/// A clonable admission endpoint for both lanes; never a counted permit.
#[derive(Clone, Debug)]
pub struct SpaceAccessAdmission {
    shared: Arc<AccessShared>,
}

impl SpaceAccessAdmission {
    /// Admit one reader. Refused only when the generation drains or its read
    /// capacity is full; a held write permit has no effect.
    pub fn try_read(&self, identity: SpaceIdentity) -> Result<SpaceReadPermit, SpaceAccessError> {
        let capacity = self.shared.read_capacity;
        self.shared.admit(identity, |state| {
            if state & READER_MASK >= capacity {
                Err(SpaceAccessError::ReadersAtCapacity)
            } else {
                Ok(state + 1)
            }
        })?;
        Ok(SpaceReadPermit {
            shared: Arc::clone(&self.shared),
        })
    }

    /// Admit the generation's only writer. A second writer is refused with
    /// [`SpaceAccessError::WriterHeld`] until the first permit drops; held
    /// read permits have no effect.
    pub fn try_write(&self, identity: SpaceIdentity) -> Result<SpaceWritePermit, SpaceAccessError> {
        self.shared.admit(identity, |state| {
            if state & WRITER != 0 {
                Err(SpaceAccessError::WriterHeld)
            } else {
                Ok(state | WRITER)
            }
        })?;
        Ok(SpaceWritePermit {
            shared: Arc::clone(&self.shared),
        })
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.shared.identity
    }

    #[must_use]
    pub fn state(&self) -> SpaceAccessState {
        self.shared.state()
    }
}

/// One counted reader. Move-only; a handle that shares it shares this one count.
#[derive(Debug)]
pub struct SpaceReadPermit {
    shared: Arc<AccessShared>,
}

impl SpaceReadPermit {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.shared.identity
    }
}

impl Drop for SpaceReadPermit {
    fn drop(&mut self) {
        let previous = self.shared.state.fetch_sub(1, Ordering::Release);
        debug_assert!(previous & READER_MASK > 0, "a read permit owns one count");
    }
}

/// The generation's single writer. Move-only.
#[derive(Debug)]
pub struct SpaceWritePermit {
    shared: Arc<AccessShared>,
}

impl SpaceWritePermit {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.shared.identity
    }
}

impl Drop for SpaceWritePermit {
    fn drop(&mut self) {
        let previous = self.shared.state.fetch_and(!WRITER, Ordering::Release);
        debug_assert!(previous & WRITER != 0, "a write permit owns the writer bit");
    }
}

#[derive(Debug)]
pub struct SpaceAccessDrain {
    shared: Arc<AccessShared>,
}

impl SpaceAccessDrain {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.shared.identity
    }

    /// Outstanding readers plus the writer, if held.
    #[must_use]
    pub fn active(&self) -> usize {
        self.shared.active()
    }

    /// Outstanding permits return this same drain authority.
    pub fn try_finish(self) -> Result<SpaceAccessDrained, Self> {
        if self.active() != 0 {
            return Err(self);
        }
        Ok(SpaceAccessDrained {
            identity: self.shared.identity,
        })
    }
}

/// Both lanes are permanently closed and every admitted permit has dropped.
#[derive(Debug)]
pub struct SpaceAccessDrained {
    identity: SpaceIdentity,
}

impl SpaceAccessDrained {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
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

    fn readers(n: usize) -> SpaceReadCapacity {
        SpaceReadCapacity::new(n).unwrap()
    }

    #[test]
    fn access_readers_proceed_concurrently_while_the_writer_is_held() {
        let id = identity(1, 2, 3);
        let gate = SpaceAccessGate::new(id, readers(8));
        let admission = gate.admission();
        let writer = admission.try_write(id).unwrap();
        let start = Arc::new(Barrier::new(8));
        let workers: Vec<_> = (0..8)
            .map(|_| {
                let admission = admission.clone();
                let start = Arc::clone(&start);
                thread::spawn(move || {
                    let permit = admission.try_read(id).unwrap();
                    start.wait();
                    permit
                })
            })
            .collect();
        let held: Vec<_> = workers.into_iter().map(|w| w.join().unwrap()).collect();
        assert_eq!(
            gate.state(),
            SpaceAccessState::Accepting {
                readers: 8,
                writer: true
            }
        );
        assert_eq!(
            admission.try_read(id).unwrap_err(),
            SpaceAccessError::ReadersAtCapacity
        );
        drop(held);
        drop(writer);
        assert_eq!(
            gate.state(),
            SpaceAccessState::Accepting {
                readers: 0,
                writer: false
            }
        );
    }

    #[test]
    fn access_writer_is_admitted_while_readers_are_held() {
        let id = identity(1, 2, 3);
        let gate = SpaceAccessGate::new(id, readers(4));
        let admission = gate.admission();
        let held: Vec<_> = (0..4).map(|_| admission.try_read(id).unwrap()).collect();
        let writer = admission.try_write(id).unwrap();
        assert_eq!(writer.identity(), id);
        drop(writer);
        drop(held);
    }

    #[test]
    fn access_second_writer_is_refused_until_the_first_drops() {
        let id = identity(1, 2, 3);
        let gate = SpaceAccessGate::new(id, readers(1));
        let admission = gate.admission();
        let first = admission.try_write(id).unwrap();
        let racers: Vec<_> = (0..8)
            .map(|_| {
                let admission = admission.clone();
                thread::spawn(move || admission.try_write(id).map(drop))
            })
            .collect();
        for racer in racers {
            assert_eq!(racer.join().unwrap(), Err(SpaceAccessError::WriterHeld));
        }
        drop(first);
        drop(admission.try_write(id).unwrap());
    }

    #[test]
    fn access_concurrent_writers_admit_exactly_one() {
        let id = identity(1, 2, 3);
        for _ in 0..32 {
            let gate = SpaceAccessGate::new(id, readers(1));
            let start = Arc::new(Barrier::new(4));
            let racers: Vec<_> = (0..4)
                .map(|_| {
                    let admission = gate.admission();
                    let start = Arc::clone(&start);
                    thread::spawn(move || {
                        start.wait();
                        admission.try_write(id)
                    })
                })
                .collect();
            let results: Vec<_> = racers.into_iter().map(|r| r.join().unwrap()).collect();
            assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
            assert!(results
                .iter()
                .filter_map(|r| r.as_ref().err())
                .all(|e| *e == SpaceAccessError::WriterHeld));
        }
    }

    #[test]
    fn access_drain_refuses_both_lanes_and_waits_for_both() {
        let id = identity(1, 2, 3);
        let gate = SpaceAccessGate::new(id, readers(2));
        let admission = gate.admission();
        let reader = admission.try_read(id).unwrap();
        let writer = admission.try_write(id).unwrap();
        let drain = gate.begin_drain();
        assert_eq!(drain.active(), 2);
        assert_eq!(
            admission.try_read(id).unwrap_err(),
            SpaceAccessError::Draining
        );
        assert_eq!(
            admission.try_write(id).unwrap_err(),
            SpaceAccessError::Draining
        );
        let drain = drain.try_finish().unwrap_err();
        drop(writer);
        let drain = drain.try_finish().unwrap_err();
        assert_eq!(drain.active(), 1);
        drop(reader);
        assert_eq!(drain.try_finish().unwrap().identity(), id);
    }

    #[test]
    fn access_refuses_foreign_generations_and_invalid_capacity() {
        let id = identity(1, 2, 3);
        let gate = SpaceAccessGate::new(id, readers(1));
        let admission = gate.admission();
        for foreign in [identity(4, 2, 3), identity(1, 4, 3), identity(1, 2, 4)] {
            assert_eq!(
                admission.try_read(foreign).unwrap_err(),
                SpaceAccessError::WrongGeneration
            );
            assert_eq!(
                admission.try_write(foreign).unwrap_err(),
                SpaceAccessError::WrongGeneration
            );
        }
        for invalid in [0, WRITER, usize::MAX] {
            assert_eq!(
                SpaceReadCapacity::new(invalid).unwrap_err(),
                SpaceAccessError::InvalidReadCapacity
            );
        }
        assert_eq!(
            SpaceReadCapacity::new(READER_MASK).unwrap().get(),
            READER_MASK
        );
        drop(gate);
        assert_eq!(
            admission.try_read(id).unwrap_err(),
            SpaceAccessError::Draining
        );
    }

    #[test]
    fn access_read_capacity_is_sized_from_a_budget() {
        let per = NonZeroU64::new(1 << 20).unwrap();
        assert_eq!(SpaceReadCapacity::from_budget(64 << 20, per).get(), 64);
        assert_eq!(SpaceReadCapacity::from_budget(0, per).get(), 1);
        assert_eq!(
            SpaceReadCapacity::from_budget(u64::MAX, NonZeroU64::MIN).get(),
            usize::try_from(u64::MAX).map_or(READER_MASK, |n| n.min(READER_MASK))
        );
    }

    #[test]
    fn access_handoff_to_a_worker_keeps_the_permit_counted_through_drain() {
        let id = identity(1, 2, 3);
        let gate = SpaceAccessGate::new(id, readers(1));
        let admission = gate.admission();
        let permit = admission.try_write(id).unwrap();
        let (started, observed) = mpsc::channel();
        let (release, work) = mpsc::channel();
        let worker = thread::spawn(move || {
            assert_eq!(permit.identity(), id);
            started.send(()).unwrap();
            work.recv().unwrap();
            drop(permit);
        });
        observed.recv().unwrap();
        let drain = gate.begin_drain().try_finish().unwrap_err();
        assert_eq!(drain.active(), 1);
        assert_eq!(
            admission.try_write(id).unwrap_err(),
            SpaceAccessError::Draining
        );
        release.send(()).unwrap();
        worker.join().unwrap();
        assert_eq!(drain.try_finish().unwrap().identity(), id);
    }

    #[test]
    fn access_dropped_drain_observer_never_reopens_admission() {
        let id = identity(1, 2, 3);
        let gate = SpaceAccessGate::new(id, readers(1));
        let admission = gate.admission();
        let reader = admission.try_read(id).unwrap();
        drop(gate.begin_drain());
        assert_eq!(
            admission.state(),
            SpaceAccessState::Draining {
                readers: 1,
                writer: false
            }
        );
        drop(reader);
        assert_eq!(
            admission.try_read(id).unwrap_err(),
            SpaceAccessError::Draining
        );
        assert_eq!(
            admission.try_write(id).unwrap_err(),
            SpaceAccessError::Draining
        );
    }

    #[test]
    fn access_concurrent_admit_and_drain_have_one_linearized_outcome() {
        let id = identity(1, 2, 3);
        for _ in 0..64 {
            let gate = SpaceAccessGate::new(id, readers(1));
            let admission = gate.admission();
            let later = admission.clone();
            let start = Arc::new(Barrier::new(2));
            let child_start = Arc::clone(&start);
            let worker = thread::spawn(move || {
                child_start.wait();
                admission.try_read(id)
            });
            start.wait();
            let drain = gate.begin_drain();
            assert_eq!(later.try_read(id).unwrap_err(), SpaceAccessError::Draining);
            match worker.join().unwrap() {
                Ok(permit) => {
                    let pending = drain.try_finish().unwrap_err();
                    assert_eq!(pending.active(), 1);
                    drop(permit);
                    assert!(pending.try_finish().is_ok());
                }
                Err(SpaceAccessError::Draining) => {
                    assert_eq!(drain.active(), 0);
                    assert!(drain.try_finish().is_ok());
                }
                other => panic!("unexpected admission result {other:?}"),
            }
        }
    }
}
