//! The hedged query embed a recall waits on.
//!
//! A recall cannot plan or read a row until its cue is a vector, and an
//! embedder reached over the network answers most requests in a narrow band
//! with a long, rare tail. A hedge bounds that tail: when the first request has
//! not answered by the hedge delay, one identical request is sent through the
//! same dispatcher, and whichever answers first with a vector is used.
//!
//! What a hedge guarantees:
//!
//! - at most two requests per cue, the first and one hedge, and never a
//!   third: a failure is not retried, only waited out while the other request
//!   is still open;
//! - the hedge is sent through the dispatcher the first request was, so it
//!   carries the same tenant credential to the same endpoint and is billed to
//!   the same account;
//! - the request that loses is dropped as soon as the winner answers, which
//!   cancels its provider call;
//! - a first request that answers or fails before the delay is the whole
//!   embed: nothing is sent after it;
//! - a dispatcher whose pass runs on the calling thread is never hedged,
//!   because a second pass would double the CPU spent instead of waiting out
//!   a slow peer.
//!
//! Read path only. Write-path embeds go through the shard's batch window in
//! [`crate::embedding`] and are never duplicated.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use brain_embed::{Dispatcher, EmbedError, EmbedFuture, VECTOR_DIM};

/// The hedge delay a deployment runs with when it names none, in
/// milliseconds: about the 90th percentile of a hosted embedder's answer
/// time, so roughly one fresh recall in ten sends a hedge.
pub const DEFAULT_QUERY_EMBED_HEDGE_MS: u64 = 450;

/// The longest hedge delay a deployment may configure, in milliseconds. A
/// delay past a provider's own request timeout never sends a hedge.
pub const MAX_QUERY_EMBED_HEDGE_MS: u64 = 60_000;

/// When a recall's query embed sends its hedge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryEmbedHedge {
    /// Every query embed is one request.
    Off,
    /// A query embed still open after this long sends one hedge.
    After(Duration),
}

/// A hedge delay above [`MAX_QUERY_EMBED_HEDGE_MS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "query embed hedge delay {millis} ms is above the {MAX_QUERY_EMBED_HEDGE_MS} ms limit; \
     use 0 to send no hedge"
)]
pub struct HedgeDelayTooLong {
    pub millis: u64,
}

impl QueryEmbedHedge {
    /// The hedge for a configured delay in milliseconds, where `0` sends no
    /// hedge. A delay above [`MAX_QUERY_EMBED_HEDGE_MS`] is refused.
    pub fn from_millis(millis: u64) -> Result<Self, HedgeDelayTooLong> {
        match millis {
            0 => Ok(Self::Off),
            millis if millis > MAX_QUERY_EMBED_HEDGE_MS => Err(HedgeDelayTooLong { millis }),
            millis => Ok(Self::After(Duration::from_millis(millis))),
        }
    }

    /// The configured delay in milliseconds, `0` when no hedge is sent.
    #[must_use]
    pub fn millis(self) -> u64 {
        match self {
            Self::Off => 0,
            Self::After(delay) => u64::try_from(delay.as_millis()).unwrap_or(u64::MAX),
        }
    }
}

impl Default for QueryEmbedHedge {
    fn default() -> Self {
        Self::After(Duration::from_millis(DEFAULT_QUERY_EMBED_HEDGE_MS))
    }
}

/// What a query embed's hedge did. Discriminants index counter slots in
/// [`crate::QueryMetrics`] and are append-only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HedgeOutcome {
    /// No hedge was sent: hedging is off, the dispatcher runs its pass on the
    /// calling thread, or the first request answered or failed before the
    /// delay.
    #[default]
    NotSent = 0,
    /// A hedge was sent and the first request answered first.
    PrimaryWon = 1,
    /// A hedge was sent and its answer was used.
    HedgeWon = 2,
    /// A hedge was sent and neither request answered with a vector.
    BothFailed = 3,
}

/// Label values of the hedge counter family, indexed by [`HedgeOutcome`].
pub const HEDGE_OUTCOME_LABELS: &[&str] = &["not_sent", "primary_won", "hedge_won", "both_failed"];

impl HedgeOutcome {
    /// This outcome's slot in [`HEDGE_OUTCOME_LABELS`].
    #[must_use]
    pub fn index(self) -> usize {
        self as usize
    }

    #[must_use]
    pub fn label(self) -> &'static str {
        HEDGE_OUTCOME_LABELS[self.index()]
    }

    /// Whether a second request was sent.
    #[must_use]
    pub fn fired(self) -> bool {
        self != Self::NotSent
    }

    /// Whether the vector used came from the hedge.
    #[must_use]
    pub fn hedge_won(self) -> bool {
        self == Self::HedgeWon
    }
}

/// A query embed's vector, or the refusal that ended it, with what its hedge
/// did.
pub struct HedgedEmbed {
    pub result: Result<[f32; VECTOR_DIM], EmbedError>,
    pub outcome: HedgeOutcome,
}

/// Embed a recall's query cue, sending one hedge through `embedder` when the
/// first request is still open after `hedge`'s delay.
///
/// When both requests fail, the first request's error is returned. A pending
/// primary starts the hedge timer on the shard's Glommio executor. A dispatcher
/// whose pass occupies the calling thread is placed exactly as
/// [`crate::embedding::embed_query_reactor_safe`] places it and is never
/// hedged.
pub async fn embed_query_hedged(
    embedder: &Arc<dyn Dispatcher>,
    text: &str,
    hedge: QueryEmbedHedge,
) -> HedgedEmbed {
    let delay = match hedge {
        QueryEmbedHedge::After(delay) if !embedder.occupies_calling_thread() => delay,
        _ => {
            return HedgedEmbed {
                result: crate::embedding::embed_query_reactor_safe(embedder, text).await,
                outcome: HedgeOutcome::NotSent,
            }
        }
    };
    let mut primary = embedder.embed_query(text);
    let mut timer = None;
    let before_delay = std::future::poll_fn(|cx| {
        if let Poll::Ready(result) = primary.as_mut().poll(cx) {
            return Poll::Ready(Some(result));
        }
        let timer = timer.get_or_insert_with(|| glommio::timer::Timer::new(delay));
        match Pin::new(timer).poll(cx) {
            Poll::Ready(_) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    })
    .await;
    if let Some(result) = before_delay {
        return HedgedEmbed {
            result,
            outcome: HedgeOutcome::NotSent,
        };
    }
    Race::new(primary, embedder.embed_query(text)).await
}

/// The first request and its hedge, polled together until one answers with a
/// vector or both have failed. Dropping it drops whichever request is still
/// open.
struct Race<'a> {
    primary: Option<EmbedFuture<'a>>,
    hedge: Option<EmbedFuture<'a>>,
    primary_error: Option<EmbedError>,
    hedge_error: Option<EmbedError>,
}

impl<'a> Race<'a> {
    fn new(primary: EmbedFuture<'a>, hedge: EmbedFuture<'a>) -> Self {
        Self {
            primary: Some(primary),
            hedge: Some(hedge),
            primary_error: None,
            hedge_error: None,
        }
    }
}

impl Future for Race<'_> {
    type Output = HedgedEmbed;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<HedgedEmbed> {
        let race = &mut *self;
        if let Some(Poll::Ready(result)) = race.primary.as_mut().map(|f| f.as_mut().poll(cx)) {
            race.primary = None;
            match result {
                Ok(vector) => {
                    race.hedge = None;
                    return Poll::Ready(HedgedEmbed {
                        result: Ok(vector),
                        outcome: HedgeOutcome::PrimaryWon,
                    });
                }
                Err(error) => race.primary_error = Some(error),
            }
        }
        if let Some(Poll::Ready(result)) = race.hedge.as_mut().map(|f| f.as_mut().poll(cx)) {
            race.hedge = None;
            match result {
                Ok(vector) => {
                    race.primary = None;
                    return Poll::Ready(HedgedEmbed {
                        result: Ok(vector),
                        outcome: HedgeOutcome::HedgeWon,
                    });
                }
                Err(error) => race.hedge_error = Some(error),
            }
        }
        if race.primary.is_some() || race.hedge.is_some() {
            return Poll::Pending;
        }
        let error = race
            .primary_error
            .take()
            .or_else(|| race.hedge_error.take())
            .expect("a finished request without a vector left its error");
        Poll::Ready(HedgedEmbed {
            result: Err(error),
            outcome: HedgeOutcome::BothFailed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    use brain_embed::EmbedBatchFuture;

    /// How one call to [`Scripted`] answers.
    #[derive(Clone, Copy)]
    enum Step {
        /// Answers this vector at once.
        Now(f32),
        /// Answers this vector after this many milliseconds, timed on a
        /// thread of its own.
        After(u64, f32),
        /// Never answers.
        Never,
        /// Fails at once.
        Fail,
        /// Fails after this many milliseconds.
        FailAfter(u64),
    }

    /// A network-shaped embedder that answers its calls in the order its
    /// script names, counts them, and records each one dropped unanswered.
    struct Scripted {
        script: Mutex<Vec<Step>>,
        calls: AtomicUsize,
        dropped_open: Arc<AtomicUsize>,
        occupies: bool,
    }

    impl Scripted {
        fn new(script: &[Step]) -> Arc<Self> {
            Arc::new(Self {
                script: Mutex::new(script.iter().rev().copied().collect()),
                calls: AtomicUsize::new(0),
                dropped_open: Arc::new(AtomicUsize::new(0)),
                occupies: false,
            })
        }

        fn occupying(script: &[Step]) -> Arc<Self> {
            Arc::new(Self {
                script: Mutex::new(script.iter().rev().copied().collect()),
                calls: AtomicUsize::new(0),
                dropped_open: Arc::new(AtomicUsize::new(0)),
                occupies: true,
            })
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }

        fn dropped_open(&self) -> usize {
            self.dropped_open.load(Ordering::SeqCst)
        }
    }

    /// Counts itself into `dropped_open` when dropped before `answered` is set.
    struct OpenGuard {
        answered: bool,
        dropped_open: Arc<AtomicUsize>,
    }

    impl Drop for OpenGuard {
        fn drop(&mut self) {
            if !self.answered {
                self.dropped_open.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    fn vector(value: f32) -> [f32; VECTOR_DIM] {
        [value; VECTOR_DIM]
    }

    fn timed(millis: u64) -> tokio::sync::oneshot::Receiver<()> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(millis));
            // A request dropped before its answer has no receiver left.
            match tx.send(()) {
                Ok(()) | Err(()) => {}
            }
        });
        rx
    }

    impl Dispatcher for Scripted {
        fn embed<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let step = self
                .script
                .lock()
                .unwrap()
                .pop()
                .expect("the script names every call");
            let guard = OpenGuard {
                answered: false,
                dropped_open: Arc::clone(&self.dropped_open),
            };
            Box::pin(async move {
                let mut guard = guard;
                let result = match step {
                    Step::Now(value) => Ok(vector(value)),
                    Step::After(millis, value) => {
                        timed(millis).await.expect("timer thread answers");
                        Ok(vector(value))
                    }
                    Step::Never => std::future::pending().await,
                    Step::Fail => Err(EmbedError::ProviderTimeout {
                        provider: "scripted",
                    }),
                    Step::FailAfter(millis) => {
                        timed(millis).await.expect("timer thread answers");
                        Err(EmbedError::ProviderTimeout {
                            provider: "scripted",
                        })
                    }
                };
                guard.answered = true;
                result
            })
        }

        fn embed_batch<'a>(&'a self, _texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            unreachable!("a query embed is never a batch")
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn occupies_calling_thread(&self) -> bool {
            self.occupies
        }

        fn fingerprint(&self) -> [u8; 16] {
            [7; 16]
        }
    }

    fn run(embedder: &Arc<Scripted>, hedge: QueryEmbedHedge) -> HedgedEmbed {
        let embedder = Arc::clone(embedder);
        glommio::LocalExecutorBuilder::default()
            .name("query-hedge-test")
            .spawn(move || async move {
                let dispatcher: Arc<dyn Dispatcher> = embedder;
                embed_query_hedged(&dispatcher, "cue", hedge).await
            })
            .expect("spawn glommio test executor")
            .join()
            .expect("test executor join")
    }

    fn after(millis: u64) -> QueryEmbedHedge {
        QueryEmbedHedge::from_millis(millis).unwrap()
    }

    #[test]
    fn a_slow_first_request_is_overtaken_by_the_hedge() {
        let embedder = Scripted::new(&[Step::Never, Step::Now(2.0)]);
        let started = std::time::Instant::now();
        let embed = run(&embedder, after(20));
        assert_eq!(embed.outcome, HedgeOutcome::HedgeWon);
        assert_eq!(embed.result.unwrap(), vector(2.0));
        assert_eq!(embedder.calls(), 2);
        assert_eq!(embedder.dropped_open(), 1, "the losing request is dropped");
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn a_hedge_slower_than_the_first_request_is_dropped() {
        let embedder = Scripted::new(&[Step::After(80, 1.0), Step::Never]);
        let embed = run(&embedder, after(20));
        assert_eq!(embed.outcome, HedgeOutcome::PrimaryWon);
        assert_eq!(embed.result.unwrap(), vector(1.0));
        assert_eq!(embedder.calls(), 2);
        assert_eq!(embedder.dropped_open(), 1);
    }

    #[test]
    fn a_fast_first_answer_sends_one_request() {
        let embedder = Scripted::new(&[Step::Now(1.0)]);
        let embed = run(&embedder, after(20));
        assert_eq!(embed.outcome, HedgeOutcome::NotSent);
        assert_eq!(embed.result.unwrap(), vector(1.0));
        assert_eq!(embedder.calls(), 1);
    }

    #[test]
    fn a_first_answer_inside_the_delay_sends_one_request() {
        let embedder = Scripted::new(&[Step::After(10, 1.0)]);
        let embed = run(&embedder, after(2_000));
        assert_eq!(embed.outcome, HedgeOutcome::NotSent);
        assert_eq!(embed.result.unwrap(), vector(1.0));
        assert_eq!(embedder.calls(), 1);
    }

    #[test]
    fn a_zero_delay_sends_one_request_however_slow() {
        let embedder = Scripted::new(&[Step::After(60, 1.0)]);
        let embed = run(&embedder, QueryEmbedHedge::from_millis(0).unwrap());
        assert_eq!(embed.outcome, HedgeOutcome::NotSent);
        assert_eq!(embed.result.unwrap(), vector(1.0));
        assert_eq!(embedder.calls(), 1);
    }

    #[test]
    fn an_embedder_that_occupies_the_thread_is_never_hedged() {
        let embedder = Scripted::occupying(&[Step::After(60, 1.0)]);
        let embed = run(&embedder, after(5));
        assert_eq!(embed.outcome, HedgeOutcome::NotSent);
        assert_eq!(embed.result.unwrap(), vector(1.0));
        assert_eq!(embedder.calls(), 1);
    }

    #[test]
    fn a_failure_before_the_delay_is_not_retried() {
        let embedder = Scripted::new(&[Step::Fail]);
        let embed = run(&embedder, after(20));
        assert_eq!(embed.outcome, HedgeOutcome::NotSent);
        assert!(embed.result.is_err());
        assert_eq!(embedder.calls(), 1);
    }

    #[test]
    fn a_failed_first_request_waits_for_its_hedge() {
        let embedder = Scripted::new(&[Step::FailAfter(40), Step::After(80, 2.0)]);
        let embed = run(&embedder, after(20));
        assert_eq!(embed.outcome, HedgeOutcome::HedgeWon);
        assert_eq!(embed.result.unwrap(), vector(2.0));
        assert_eq!(embedder.calls(), 2);
    }

    #[test]
    fn two_failures_answer_the_first_requests_error_and_send_no_third() {
        let embedder = Scripted::new(&[Step::FailAfter(40), Step::Fail]);
        let embed = run(&embedder, after(20));
        assert_eq!(embed.outcome, HedgeOutcome::BothFailed);
        assert!(matches!(
            embed.result,
            Err(EmbedError::ProviderTimeout {
                provider: "scripted"
            })
        ));
        assert_eq!(embedder.calls(), 2);
    }

    #[test]
    fn the_delay_is_bounded_and_zero_turns_the_hedge_off() {
        assert_eq!(QueryEmbedHedge::from_millis(0), Ok(QueryEmbedHedge::Off));
        assert_eq!(
            QueryEmbedHedge::from_millis(MAX_QUERY_EMBED_HEDGE_MS).map(QueryEmbedHedge::millis),
            Ok(MAX_QUERY_EMBED_HEDGE_MS)
        );
        assert_eq!(
            QueryEmbedHedge::from_millis(MAX_QUERY_EMBED_HEDGE_MS + 1),
            Err(HedgeDelayTooLong {
                millis: MAX_QUERY_EMBED_HEDGE_MS + 1
            })
        );
        assert_eq!(
            QueryEmbedHedge::default().millis(),
            DEFAULT_QUERY_EMBED_HEDGE_MS
        );
    }

    #[test]
    fn outcome_labels_match_discriminants() {
        for outcome in [
            HedgeOutcome::NotSent,
            HedgeOutcome::PrimaryWon,
            HedgeOutcome::HedgeWon,
            HedgeOutcome::BothFailed,
        ] {
            assert_eq!(HEDGE_OUTCOME_LABELS[outcome.index()], outcome.label());
        }
        assert!(!HedgeOutcome::NotSent.fired());
        assert!(HedgeOutcome::PrimaryWon.fired() && !HedgeOutcome::PrimaryWon.hedge_won());
        assert!(HedgeOutcome::HedgeWon.hedge_won());
    }
}
