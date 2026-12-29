//! Live write timing observations collected by the owner on its blocking lane.

use std::cell::RefCell;
use std::time::Instant;

use brain_core::derivation_timing::{Outcome, Sample, Stage};
use brain_core::MemoryId;
use smallvec::SmallVec;

use super::WriteKey;

#[derive(Clone, Copy)]
pub enum Observation {
    Accepted {
        write: WriteKey,
        memory: MemoryId,
    },
    Terminal {
        write: WriteKey,
        outcome: Outcome,
    },
    Measured {
        memory: MemoryId,
        source_revision: u64,
        stage: Stage,
        sample: Sample,
    },
}

pub type Observations = SmallVec<[Observation; 16]>;

thread_local! {
    static CAPTURE: RefCell<Option<Observations>> = const { RefCell::new(None) };
}

struct Capture;

impl Drop for Capture {
    fn drop(&mut self) {
        CAPTURE.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}

/// The owner publishes terminal observations only after the transaction commits.
pub fn capture<T>(apply: impl FnOnce() -> T) -> (T, Observations) {
    CAPTURE.with(|slot| {
        assert!(slot.replace(Some(Observations::new())).is_none());
    });
    let _capture = Capture;
    let result = apply();
    let observations = CAPTURE.with(|slot| slot.borrow_mut().take().expect("capture installed"));
    (result, observations)
}

pub fn register(observation: Observation) {
    CAPTURE.with(|slot| {
        if let Some(observations) = slot
            .borrow_mut()
            .as_mut()
            .filter(|observations| observations.len() < 4_096)
        {
            observations.push(observation);
        }
    });
}

pub fn measure<T, E>(
    memory: MemoryId,
    source_revision: u64,
    stage: Stage,
    f: impl FnOnce() -> Result<T, E>,
) -> Result<T, E> {
    let started = CAPTURE
        .with(|slot| slot.borrow().is_some())
        .then(Instant::now);
    let result = f();
    if let Some(started) = started {
        register(Observation::Measured {
            memory,
            source_revision,
            stage,
            sample: Sample {
                elapsed: started.elapsed(),
                outcome: if result.is_ok() {
                    Outcome::Success
                } else {
                    Outcome::Failed
                },
            },
        });
    }
    result
}
