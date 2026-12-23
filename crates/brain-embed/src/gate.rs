//! Whether the operator's embedding endpoint may embed.
//!
//! A deployment's vectors live in one vector space, recorded in its data
//! directory. The endpoint is probed in the background at boot, so a process
//! serves before the probe answers; until then nothing knows whether a vector
//! the endpoint returns belongs beside the stored ones. [`EmbedderGate`] is
//! the one place that decides it, and [`GatedDispatcher`] is how every embed
//! of the operator's dispatcher asks:
//!
//! | state | an embed |
//! |---|---|
//! | [`GateState::Pending`] | waits for the probe to settle |
//! | [`GateState::Verified`] | runs |
//! | [`GateState::Mismatch`] | is refused, naming both spaces |
//! | [`GateState::Unavailable`] | is refused at once, naming the cause |
//!
//! `Verified` and `Mismatch` are final for the life of the process.
//! `Unavailable` moves when a later probe answers.
//!
//! The gate holds its lock only to read or replace the state and to register
//! a waiter, never across an await, and wakes every waiter on a change. It
//! runs on no executor of its own: a Glommio shard, the connection runtime
//! and a blocking thread all wait on it alike.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use parking_lot::Mutex;

use crate::dispatcher::{BatchLimits, Dispatcher, EmbedBatchFuture, EmbedFuture};
use crate::error::EmbedError;

/// What the background probe last established about the operator endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GateState {
    /// The probe has not answered yet.
    Pending,
    /// The endpoint serves the deployment's vector space, `space`.
    Verified { space: String },
    /// The endpoint serves `measured`, not `bound`, the space the
    /// deployment's vectors live in.
    Mismatch { bound: String, measured: String },
    /// The probe could not confirm the space and is retried with backoff.
    Unavailable { cause: String },
}

impl GateState {
    /// The state's name as logs and metrics carry it.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Verified { .. } => "verified",
            Self::Mismatch { .. } => "mismatch",
            Self::Unavailable { .. } => "unavailable",
        }
    }

    /// Whether the state can no longer change in this process.
    #[must_use]
    pub fn is_final(&self) -> bool {
        matches!(self, Self::Verified { .. } | Self::Mismatch { .. })
    }

    /// What an embed asked of the operator endpoint gets in this state, or
    /// `None` while the probe is pending.
    fn admission(&self) -> Option<Result<(), EmbedError>> {
        match self {
            Self::Pending => None,
            Self::Verified { .. } => Some(Ok(())),
            Self::Mismatch { bound, measured } => Some(Err(EmbedError::VectorSpaceMismatch {
                bound: bound.clone(),
                measured: measured.clone(),
            })),
            Self::Unavailable { cause } => Some(Err(EmbedError::EmbedderUnavailable {
                cause: cause.clone(),
            })),
        }
    }
}

/// Why a state change was not applied.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum GateTransitionError {
    /// The gate is already in a final state.
    #[error("the embedder gate is {current} for the life of this process")]
    Final { current: &'static str },
    /// A settled gate cannot go back to pending.
    #[error("a settled embedder gate cannot return to pending")]
    BackToPending,
}

struct Inner {
    state: GateState,
    /// One entry per waiting future, keyed so a re-poll replaces its waker
    /// rather than adding one: the list holds at most one per live waiter.
    waiters: Vec<(u64, Waker)>,
}

/// The single decision whether the operator endpoint may embed. Built once
/// per process and shared by `Arc`.
pub struct EmbedderGate {
    inner: Mutex<Inner>,
    next_waiter: AtomicU64,
}

impl std::fmt::Debug for EmbedderGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbedderGate")
            .field("state", &self.inner.lock().state.label())
            .finish_non_exhaustive()
    }
}

impl EmbedderGate {
    /// A gate whose probe has not answered.
    #[must_use]
    pub fn pending() -> Self {
        Self::with_state(GateState::Pending)
    }

    /// A gate already in `state`.
    #[must_use]
    pub fn with_state(state: GateState) -> Self {
        Self {
            inner: Mutex::new(Inner {
                state,
                waiters: Vec::new(),
            }),
            next_waiter: AtomicU64::new(0),
        }
    }

    /// The current state.
    #[must_use]
    pub fn state(&self) -> GateState {
        self.inner.lock().state.clone()
    }

    /// Move to `state` and wake every waiter.
    ///
    /// # Errors
    /// [`GateTransitionError::Final`] once the gate is verified or
    /// mismatched; [`GateTransitionError::BackToPending`] for `Pending` after
    /// any other state.
    pub fn settle(&self, state: GateState) -> Result<(), GateTransitionError> {
        let waiters = {
            let mut inner = self.inner.lock();
            if inner.state.is_final() {
                return Err(GateTransitionError::Final {
                    current: inner.state.label(),
                });
            }
            if state == GateState::Pending && inner.state != GateState::Pending {
                return Err(GateTransitionError::BackToPending);
            }
            inner.state = state;
            std::mem::take(&mut inner.waiters)
        };
        for (_, waker) in waiters {
            waker.wake();
        }
        Ok(())
    }

    /// Resolves with the first state that is not `Pending`.
    pub fn settled(&self) -> Settled<'_> {
        Settled {
            gate: self,
            key: None,
        }
    }

    /// Resolves with the first state that is not `Pending`, or `None` when
    /// `deadline` resolves first. `deadline` is the caller's own executor
    /// timer, so the gate needs none.
    pub async fn settled_before<D: Future>(&self, deadline: D) -> Option<GateState> {
        let mut settled = std::pin::pin!(self.settled());
        let mut deadline = std::pin::pin!(deadline);
        std::future::poll_fn(|cx| {
            if let Poll::Ready(state) = settled.as_mut().poll(cx) {
                return Poll::Ready(Some(state));
            }
            match deadline.as_mut().poll(cx) {
                Poll::Ready(_) => Poll::Ready(None),
                Poll::Pending => Poll::Pending,
            }
        })
        .await
    }

    /// Whether an embed on the operator endpoint may run now: waits while
    /// the probe is pending, then answers.
    ///
    /// # Errors
    /// [`EmbedError::VectorSpaceMismatch`] and
    /// [`EmbedError::EmbedderUnavailable`].
    pub async fn admit(&self) -> Result<(), EmbedError> {
        if let Some(admission) = self.inner.lock().state.admission() {
            return admission;
        }
        let state = self.settled().await;
        state.admission().unwrap_or(Ok(()))
    }

    fn forget_waiter(&self, key: u64) {
        self.inner.lock().waiters.retain(|(k, _)| *k != key);
    }
}

/// The future [`EmbedderGate::settled`] returns.
pub struct Settled<'a> {
    gate: &'a EmbedderGate,
    key: Option<u64>,
}

impl Future for Settled<'_> {
    type Output = GateState;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<GateState> {
        let gate = self.gate;
        let mut inner = gate.inner.lock();
        if inner.state != GateState::Pending {
            let state = inner.state.clone();
            drop(inner);
            self.key = None;
            return Poll::Ready(state);
        }
        let key = *self
            .key
            .get_or_insert_with(|| gate.next_waiter.fetch_add(1, Ordering::Relaxed));
        match inner.waiters.iter_mut().find(|(k, _)| *k == key) {
            Some((_, waker)) => waker.clone_from(cx.waker()),
            None => inner.waiters.push((key, cx.waker().clone())),
        }
        Poll::Pending
    }
}

impl Drop for Settled<'_> {
    fn drop(&mut self) {
        if let Some(key) = self.key {
            self.gate.forget_waiter(key);
        }
    }
}

/// The operator's dispatcher behind the gate: every embed is admitted by
/// [`EmbedderGate::admit`] first, and every property is the inner
/// dispatcher's, the fingerprint included.
pub struct GatedDispatcher {
    inner: Arc<dyn Dispatcher>,
    gate: Arc<EmbedderGate>,
}

impl GatedDispatcher {
    #[must_use]
    pub fn new(inner: Arc<dyn Dispatcher>, gate: Arc<EmbedderGate>) -> Self {
        Self { inner, gate }
    }

    /// The gate this dispatcher asks.
    #[must_use]
    pub fn gate(&self) -> &Arc<EmbedderGate> {
        &self.gate
    }
}

impl Dispatcher for GatedDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
        Box::pin(async move {
            self.gate.admit().await?;
            self.inner.embed(text).await
        })
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
        Box::pin(async move {
            self.gate.admit().await?;
            self.inner.embed_batch(texts).await
        })
    }

    fn query_prefix(&self) -> &str {
        self.inner.query_prefix()
    }

    fn query_is_symmetric(&self) -> bool {
        self.inner.query_is_symmetric()
    }

    fn embed_query<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
        Box::pin(async move {
            self.gate.admit().await?;
            self.inner.embed_query(text).await
        })
    }

    fn embed_query_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
        Box::pin(async move {
            self.gate.admit().await?;
            self.inner.embed_query_batch(texts).await
        })
    }

    fn max_concurrent_passes(&self) -> usize {
        self.inner.max_concurrent_passes()
    }

    fn occupies_calling_thread(&self) -> bool {
        self.inner.occupies_calling_thread()
    }

    fn batch_limits(&self) -> BatchLimits {
        self.inner.batch_limits()
    }

    fn credential_identity(&self) -> Option<[u8; 16]> {
        self.inner.credential_identity()
    }

    fn fingerprint(&self) -> [u8; 16] {
        self.inner.fingerprint()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use futures_lite::future::block_on;

    use super::*;
    use crate::vector::VECTOR_DIM;

    /// Counts the embeds that reached it.
    #[derive(Default)]
    struct Counting {
        calls: AtomicUsize,
    }

    impl Dispatcher for Counting {
        fn embed<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Ok([0.5; VECTOR_DIM]) })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move { Ok(vec![[0.5; VECTOR_DIM]; texts.len()]) })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [7; 16]
        }
    }

    fn gated(state: GateState) -> (Arc<Counting>, Arc<EmbedderGate>, GatedDispatcher) {
        let inner = Arc::new(Counting::default());
        let gate = Arc::new(EmbedderGate::with_state(state));
        let dispatcher = GatedDispatcher::new(inner.clone(), gate.clone());
        (inner, gate, dispatcher)
    }

    #[test]
    fn a_verified_gate_embeds_and_keeps_the_inner_fingerprint() {
        let (inner, _, dispatcher) = gated(GateState::Verified {
            space: "declared:a".into(),
        });
        block_on(dispatcher.embed("x")).expect("verified embeds");
        block_on(dispatcher.embed_batch(&["x", "y"])).expect("verified embeds");
        assert_eq!(inner.calls.load(Ordering::SeqCst), 2);
        assert_eq!(dispatcher.fingerprint(), [7; 16]);
    }

    #[test]
    fn a_mismatched_gate_refuses_naming_both_spaces_and_never_reaches_the_endpoint() {
        let (inner, _, dispatcher) = gated(GateState::Mismatch {
            bound: "declared:bound".into(),
            measured: "measured:other".into(),
        });
        let error = block_on(dispatcher.embed_query("x")).expect_err("refused");
        let rendered = error.to_string();
        assert!(rendered.contains("declared:bound"), "{rendered}");
        assert!(rendered.contains("measured:other"), "{rendered}");
        assert!(matches!(error, EmbedError::VectorSpaceMismatch { .. }));
        assert!(!error.is_permanent(), "the work stays queued");
        assert_eq!(inner.calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn an_unavailable_gate_refuses_at_once_without_waiting() {
        let (inner, _, dispatcher) = gated(GateState::Unavailable {
            cause: "connect refused".into(),
        });
        let error = block_on(dispatcher.embed_batch(&["x"])).expect_err("refused");
        assert!(matches!(error, EmbedError::EmbedderUnavailable { .. }));
        assert_eq!(inner.calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_pending_embed_waits_and_runs_once_verified() {
        let (inner, gate, dispatcher) = gated(GateState::Pending);
        let dispatcher = Arc::new(dispatcher);
        let waiting = {
            let dispatcher = dispatcher.clone();
            std::thread::spawn(move || block_on(dispatcher.embed("x")).map(|_| ()))
        };
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(!waiting.is_finished(), "a pending gate holds the embed");
        assert_eq!(inner.calls.load(Ordering::SeqCst), 0);
        gate.settle(GateState::Verified {
            space: "declared:a".into(),
        })
        .expect("pending settles");
        waiting
            .join()
            .expect("the waiter")
            .expect("verified embeds");
        assert_eq!(inner.calls.load(Ordering::SeqCst), 1);
        assert!(gate.inner.lock().waiters.is_empty());
    }

    #[test]
    fn a_wait_with_a_deadline_returns_none_and_leaves_no_waiter() {
        let gate = EmbedderGate::pending();
        let state = block_on(gate.settled_before(std::future::ready(())));
        assert_eq!(state, None);
        assert!(gate.inner.lock().waiters.is_empty());
    }

    #[test]
    fn a_final_state_never_moves_and_a_settled_gate_never_returns_to_pending() {
        let gate = EmbedderGate::pending();
        gate.settle(GateState::Unavailable {
            cause: "down".into(),
        })
        .expect("pending → unavailable");
        assert_eq!(
            gate.settle(GateState::Pending),
            Err(GateTransitionError::BackToPending)
        );
        gate.settle(GateState::Verified {
            space: "declared:a".into(),
        })
        .expect("unavailable → verified");
        assert_eq!(
            gate.settle(GateState::Mismatch {
                bound: "a".into(),
                measured: "b".into(),
            }),
            Err(GateTransitionError::Final {
                current: "verified"
            })
        );
    }
}
