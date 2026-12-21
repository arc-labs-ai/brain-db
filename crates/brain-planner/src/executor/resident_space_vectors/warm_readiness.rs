//! Whether a generation's resident vector sets are ready for a recall.
//!
//! A recall reads the statement vectors and the answered questions of the
//! generation it serves. A set that is warm, over capacity or retired is
//! settled: no warm in progress will change what the recall finds. A set
//! that is warming is awaited until its warm ends, and a cold set is warmed
//! for the recall. Both sets are readied at once, so a recall that finds
//! both cold warms them concurrently.

use std::future::Future;

/// Held by a warming set. The set leaving warming drops it, which resolves
/// every [`VectorWarmWait`] taken while it warmed.
pub struct WarmSettle {
    _settled: flume::Sender<()>,
    waits: flume::Receiver<()>,
}

impl WarmSettle {
    pub fn new() -> Self {
        let (settled, waits) = flume::bounded(0);
        Self {
            _settled: settled,
            waits,
        }
    }

    pub fn wait(&self) -> VectorWarmWait {
        VectorWarmWait(self.waits.clone())
    }
}

/// Whether a set's vectors are resident for a reader that needs them.
pub enum VectorSetReadiness {
    /// Nothing is resident and no warm is in progress.
    Cold,
    /// A warm is in progress; the wait resolves when it ends.
    Warming(VectorWarmWait),
    /// Warm, over capacity or retired: no warm in progress will change it.
    Settled,
}

/// Resolves when the warm in progress when it was taken ends: the set
/// published, went over capacity, returned to cold or retired.
pub struct VectorWarmWait(flume::Receiver<()>);

impl VectorWarmWait {
    pub async fn settled(self) {
        // Nothing is sent: the warm ending disconnects the channel.
        match self.0.recv_async().await {
            Ok(()) | Err(flume::RecvError::Disconnected) => {}
        }
    }
}

/// A resident vector set a recall reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentVectorSet {
    Statements,
    AnsweredQuestions,
}

/// Readies both sets concurrently. `readiness` is each set's readiness, or
/// `None` while a change holds it. A settled set is left as it is; a set
/// that is cold or held is handed to `warm`, which warms it if it is still
/// cold and reports its readiness afterwards; a warm in progress, found or
/// reported, is awaited until it ends. The first warm error is returned.
pub async fn ready_vector_sets<E, F>(
    readiness: impl Fn(ResidentVectorSet) -> Option<VectorSetReadiness>,
    warm: impl Fn(ResidentVectorSet) -> F,
) -> Result<(), E>
where
    F: Future<Output = Result<VectorSetReadiness, E>>,
{
    let ready = |set| {
        let found = readiness(set);
        let warm = &warm;
        async move {
            let found = match found {
                Some(VectorSetReadiness::Cold) | None => warm(set).await?,
                Some(found) => found,
            };
            if let VectorSetReadiness::Warming(wait) = found {
                wait.settled().await;
            }
            Ok(())
        }
    };
    futures_lite::future::try_zip(
        ready(ResidentVectorSet::Statements),
        ready(ResidentVectorSet::AnsweredQuestions),
    )
    .await
    .map(|((), ())| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    use futures_lite::future::{block_on, poll_once};

    #[test]
    fn a_recall_finding_both_sets_cold_warms_them_concurrently() {
        let started = RefCell::new(Vec::new());
        let (release, released) = flume::bounded::<()>(0);
        let warm = |set| {
            started.borrow_mut().push(set);
            let released = released.clone();
            async move {
                let _ = released.recv_async().await;
                Ok::<_, ()>(VectorSetReadiness::Settled)
            }
        };
        let mut ready = Box::pin(ready_vector_sets(|_| Some(VectorSetReadiness::Cold), warm));
        assert!(block_on(poll_once(&mut ready)).is_none());
        assert_eq!(
            *started.borrow(),
            [
                ResidentVectorSet::Statements,
                ResidentVectorSet::AnsweredQuestions
            ],
            "both warms start before either ends"
        );
        drop(release);
        assert_eq!(block_on(ready), Ok(()));
    }

    #[test]
    fn a_settled_set_is_not_warmed_and_a_held_set_is() {
        let started = RefCell::new(Vec::new());
        let warm = |set| {
            started.borrow_mut().push(set);
            async { Ok::<_, ()>(VectorSetReadiness::Settled) }
        };
        let readiness = |set| match set {
            ResidentVectorSet::Statements => None,
            ResidentVectorSet::AnsweredQuestions => Some(VectorSetReadiness::Settled),
        };
        assert_eq!(block_on(ready_vector_sets(readiness, warm)), Ok(()));
        assert_eq!(*started.borrow(), [ResidentVectorSet::Statements]);
    }

    #[test]
    fn a_recall_waits_for_a_warm_in_progress_while_it_warms_the_other_set() {
        let settle = RefCell::new(Some(WarmSettle::new()));
        let warmed = RefCell::new(false);
        let readiness = |set| match set {
            ResidentVectorSet::Statements => Some(VectorSetReadiness::Cold),
            ResidentVectorSet::AnsweredQuestions => Some(VectorSetReadiness::Warming(
                settle.borrow().as_ref().expect("warming").wait(),
            )),
        };
        let warm = |_| {
            *warmed.borrow_mut() = true;
            async { Ok::<_, ()>(VectorSetReadiness::Settled) }
        };
        let mut ready = Box::pin(ready_vector_sets(readiness, warm));
        assert!(block_on(poll_once(&mut ready)).is_none());
        assert!(*warmed.borrow(), "the cold set warms during the wait");
        assert!(block_on(poll_once(&mut ready)).is_none());
        drop(settle.borrow_mut().take());
        assert_eq!(block_on(ready), Ok(()));
    }

    #[test]
    fn a_failed_warm_fails_the_readying() {
        let warm = |set| async move {
            match set {
                ResidentVectorSet::Statements => Err("unreadable"),
                ResidentVectorSet::AnsweredQuestions => Ok(VectorSetReadiness::Settled),
            }
        };
        assert_eq!(
            block_on(ready_vector_sets(|_| None, warm)),
            Err("unreadable")
        );
    }
}
