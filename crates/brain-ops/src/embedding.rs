//! Reactor-safe embedding helpers shared by async operation and worker paths,
//! and the per-dispatcher windows that collect waiting writes on each shard.
//!
//! The window is assembled here rather than behind the dispatcher: the model
//! surface honours a batch its caller already holds and never waits for one to
//! form, and judging which requests can share a pass needs the shard's own
//! view of what is in flight.
//!
//! What every helper guarantees is that the shard's reactor keeps turning for
//! the length of the embed. How it keeps that promise is the embedder's to
//! decide, through `Dispatcher::occupies_calling_thread`:
//!
//! - a pass that occupies the thread polling it — a forward pass on the local
//!   CPU — goes to the shard's blocking pool (`brain_blocking`), inside the
//!   intra-op pool that confines its matmul.
//! - a pass that only waits — a request on a socket — is awaited on the
//!   reactor itself, with no blocking lane taken and no intra-op pool
//!   entered. How many of those a shard may have open at once is the
//!   embedder's `max_concurrent_passes` and nothing to do with the pool's
//!   width.
//!
//! Every helper still belongs on the shard's own thread: the batch window's
//! queue and in-flight count are thread-locals, so they are per-shard only
//! while callers stay on the thread that owns them. Every production caller
//! arrives through a shard's request channel and therefore runs inside that
//! shard's executor. A test that drives them brings its own executor up first
//! — `test_support::run_in_glommio` for a `Send` fixture, or
//! `glommio::LocalExecutor::default().run(..)` to keep a `!Send` fixture on
//! the calling thread.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use brain_embed::usage::{EmbedUsage, EmbedUsageMeter, UsageScope};
use brain_embed::{BatchFailure, Dispatcher, EmbedError, VECTOR_DIM};
use futures_lite::future::block_on;
use tokio::sync::oneshot;

thread_local! {
    /// Candle chooses the matmul split count itself and offers no setter, while
    /// gemm hands the pieces to whichever Rayon pool is current. Both the split
    /// and this pool's width are read from `RAYON_NUM_THREADS`, which the
    /// server settles once at startup from the machine's cores and the number
    /// of shards dividing them. Naming no width here is what lets that one
    /// value reach both: a width set on the builder would narrow the pieces
    /// gemm runs while candle went on cutting the matmul into as many as the
    /// host has cores, and a split wider than the pool running it was the
    /// slowest of the four combinations measured — a p50 of 46.0 ms, against
    /// 20.7 ms when both came from one number, for one shard on ten cores.
    ///
    /// Spreading a single embed across cores is not where a loaded shard's
    /// throughput comes from: a pass confined to one thread does around three
    /// times the work per core that one fanned out across the machine does, so
    /// what a loaded process gets its throughput from is every shard running
    /// its own narrow pass. Collecting the texts already waiting on a shard
    /// into one pass is worth about a third again on top of that, not a
    /// multiple of it.
    ///
    /// The pool is thread-local because `install()` runs the closure on the pool's
    /// workers and blocks the caller. A process-global one-worker pool would funnel
    /// every shard's embeds through one worker and serialize embedding across the
    /// process, while one pool per blocking thread keeps the shards independent.
    /// It is built once per thread and reused: `thread_local!` with a non-const
    /// initializer is lazy and runs once on each thread — which is also why the
    /// variable has to be set before a shard first embeds, since a pool fixes
    /// its width when it is built and never consults the variable again.
    static INTRA_OP_POOL: rayon::ThreadPool = rayon::ThreadPoolBuilder::new()
        .thread_name(|index| format!("brain-embed-intra-{index}"))
        .build()
        .expect("intra-op pool for an embedding blocking thread");
}

/// Report the width of the calling thread's intra-op pool. This is meaningful
/// only on a thread that embeds; calling it builds that thread's pool.
#[must_use]
pub fn intra_op_pool_threads() -> usize {
    INTRA_OP_POOL.with(rayon::ThreadPool::current_num_threads)
}

/// Embed a passage without blocking the calling shard's reactor.
///
/// An embedder whose pass occupies the thread polling it runs on Glommio's
/// blocking pool, inside the intra-op pool: only owned text and the
/// thread-safe dispatcher cross that boundary, and operation contexts stay
/// local to the shard executor. One that only waits is awaited here on the
/// reactor, which takes no blocking lane and holds no shard task back.
///
/// Awaited on a Glommio executor. A caller with no reactor to protect wants
/// `Dispatcher::embed` directly.
pub async fn embed_reactor_safe(
    embedder: &Arc<dyn Dispatcher>,
    text: &str,
) -> Result<[f32; VECTOR_DIM], EmbedError> {
    if !embedder.occupies_calling_thread() {
        return embedder.embed(text).await;
    }
    let embedder = Arc::clone(embedder);
    let text = text.to_owned();
    run_pass_off_reactor(move || block_on(embedder.embed(&text))).await
}

/// Embed a retrieval query without blocking the calling shard's reactor.
/// Query and passage embeddings intentionally retain their asymmetric BGE
/// prefixes.
///
/// Placement follows the embedder, exactly as [`embed_reactor_safe`].
///
/// Awaited on a Glommio executor. A caller with no reactor to protect wants
/// `Dispatcher::embed_query` directly.
pub async fn embed_query_reactor_safe(
    embedder: &Arc<dyn Dispatcher>,
    text: &str,
) -> Result<[f32; VECTOR_DIM], EmbedError> {
    if !embedder.occupies_calling_thread() {
        return embedder.embed_query(text).await;
    }
    let embedder = Arc::clone(embedder);
    let text = text.to_owned();
    run_pass_off_reactor(move || block_on(embedder.embed_query(&text))).await
}

/// Embed a batch of passages as one pass without blocking the calling shard's
/// reactor.
///
/// A pass that runs on the local CPU is compute-bound at the single-thread
/// intra-op width a sharded deployment runs, so every row after the first pays
/// close to full price: thirty-two texts together cost about three quarters of
/// what the same thirty-two cost one at a time. Rows a caller hands over
/// together are worth that margin, not a multiple. A pass served over the
/// network amortises nothing at all — a provider charges the same tokens
/// whether the rows arrive together or apart — and is awaited on the reactor,
/// so holding rows for it buys only latency.
///
/// Only owned text and the thread-safe dispatcher cross into the blocking
/// pool. Awaited on a Glommio executor.
pub async fn embed_batch_reactor_safe(
    embedder: &Arc<dyn Dispatcher>,
    texts: Vec<String>,
) -> Result<Vec<[f32; VECTOR_DIM]>, EmbedError> {
    if !embedder.occupies_calling_thread() {
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        return embedder.embed_batch(&refs).await;
    }
    let embedder = Arc::clone(embedder);
    run_pass_off_reactor(move || {
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        block_on(embedder.embed_batch(&refs))
    })
    .await
}

/// Embed a batch of queries as one pass without blocking the calling shard's
/// reactor.
///
/// The query counterpart of [`embed_batch_reactor_safe`], on the same terms: a
/// provider that runs its model on the calling thread is moved to a blocking
/// lane, and one that reaches its model over the network is awaited on the
/// reactor. An empty batch is answered without reaching the provider. The
/// texts are copied only for a pass that moves to a blocking lane.
pub async fn embed_query_batch_reactor_safe<S: AsRef<str>>(
    embedder: &Arc<dyn Dispatcher>,
    texts: &[S],
) -> Result<Vec<[f32; VECTOR_DIM]>, EmbedError> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    if !embedder.occupies_calling_thread() {
        let refs: Vec<&str> = texts.iter().map(AsRef::as_ref).collect();
        return embedder.embed_query_batch(&refs).await;
    }
    let embedder = Arc::clone(embedder);
    let texts: Vec<String> = texts.iter().map(|text| text.as_ref().to_owned()).collect();
    run_pass_off_reactor(move || {
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        block_on(embedder.embed_query_batch(&refs))
    })
    .await
}

/// Runs one embedding pass on the shard's blocking pool, inside that blocking
/// thread's intra-op pool, and answers its result.
///
/// A pass whose caller stopped waiting before a blocking thread picked it up
/// never runs: a request that timed out or was cancelled while its pass was
/// queued costs the pool nothing. A pass that had already started runs to its
/// end, because a forward pass cannot be interrupted, so the work a shard's
/// abandoned requests leave behind is at most one pass per blocking thread.
async fn run_pass_off_reactor<T, F>(pass: F) -> Result<T, EmbedError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, EmbedError> + Send + 'static,
{
    let waiting = Waiting::default();
    let abandoned = Arc::clone(&waiting.abandoned);
    brain_blocking::spawn(move || {
        if abandoned.load(Ordering::Acquire) {
            return Err(EmbedError::BatchFailed(
                "the caller stopped waiting before the pass started".into(),
            ));
        }
        INTRA_OP_POOL.with(|pool| pool.install(pass))
    })
    .await
}

/// Marks a queued pass abandoned once the future awaiting it is dropped.
#[derive(Default)]
struct Waiting {
    abandoned: Arc<AtomicBool>,
}

impl Drop for Waiting {
    fn drop(&mut self) {
        self.abandoned.store(true, Ordering::Release);
    }
}

/// Upper bound on the texts one request-path batch carries.
///
/// What decides a window's width is the shard's request admission, which
/// follows the WAL group-commit batch budget: only requests already admitted
/// and sitting at the embed step can be collected into one pass. Under the
/// default budget that ceiling is the lower of the two, so a default
/// deployment never reaches this cap; it binds only where the budget is
/// configured to admit more. What it refuses there is coupling rather than
/// round trips: one request is one fate, so a wider batch puts more writes
/// behind one fault, and past the first few rows a single request has no
/// latency left to give back.
const MAX_BATCH_TEXTS: usize = 32;

/// The resolved dispatcher's allocation identifies its egress and billing window.
///
/// Clones of one Arc share a window. Two independently allocated Arcs wrapping
/// one logical dispatcher form two windows, which can cost an extra round trip
/// but never sends a text through another dispatcher. The retained Arc prevents
/// allocation reuse while requests or collector slots still carry this identity.
/// A model fingerprint identifies vector space, not an endpoint or credential.
#[derive(Clone)]
struct DispatcherIdentity(Arc<dyn Dispatcher>);

impl PartialEq for DispatcherIdentity {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for DispatcherIdentity {}

impl Hash for DispatcherIdentity {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (Arc::as_ptr(&self.0) as *const ()).hash(state);
    }
}

/// One requester's row of a batch and its share of the batch's usage.
type SharedRow = ([f32; VECTOR_DIM], Option<EmbedUsage>);

/// A request waiting on its vector.
struct PendingEmbed {
    text: String,
    /// The task that queued this text, parked until its own row comes back.
    respond: oneshot::Sender<Result<SharedRow, EmbedError>>,
    /// Only a collector holding this resolved dispatcher may send this text.
    dispatcher: DispatcherIdentity,
}

thread_local! {
    /// Requests on this shard that have queued a text and not yet been answered.
    ///
    /// Shard-local by construction: one shard is one Glommio `LocalExecutor` is
    /// one thread, so a thread-local queue is a per-shard queue and no handle
    /// has to be threaded through `OpsContext`. Nothing in it is `Send` and
    /// nothing in it crosses a shard boundary. A task that awaits its pass on
    /// the reactor rather than on a blocking lane is resumed on the same
    /// thread it parked on, so it still reaches its own shard's queue.
    ///
    /// Borrowed only for the push and for the drain, never across an await.
    /// Each collector takes only its dispatcher's waiting texts, preserving
    /// arrival order for both those texts and the requests it leaves behind.
    /// A collector stops when its own dispatcher has nothing waiting.
    static EMBED_QUEUE: RefCell<VecDeque<PendingEmbed>> = const { RefCell::new(VecDeque::new()) };

    /// Collector slots held on this shard, counted per resolved dispatcher.
    ///
    /// A request that finds room under the embedder's own
    /// `max_concurrent_passes` collects a
    /// batch: it drains its own requests, runs the pass, and answers everyone
    /// it drained, itself included. A request that finds no room has already
    /// queued its text and only waits, because a collector for that same
    /// dispatcher will drain it when its pass returns. Another tenant's slots
    /// cannot keep this dispatcher from starting its own collector.
    /// That is what makes the window
    /// adaptive without a timer — a batch is exactly what arrived during the
    /// previous pass, so a lone request under no load collects a batch
    /// of one and waits on nothing.
    static EMBED_BATCHES_IN_FLIGHT: RefCell<HashMap<DispatcherIdentity, usize>> =
        RefCell::new(HashMap::new());

    /// Batches run and texts carried on this shard, so a load test can report
    /// the window widths its traffic actually produced.
    static EMBED_WINDOW_STATS: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// Batches run and texts carried on the calling shard since the process
/// started. The ratio is the mean window this shard's load produced: at one
/// text per batch the requests never overlapped and the window bought nothing.
#[must_use]
pub fn embed_window_stats() -> (u64, u64) {
    EMBED_WINDOW_STATS.with(Cell::get)
}

/// Gives a collector's slot back however it leaves its loop.
///
/// Production request tasks are detached and run to completion, so a collector
/// always finishes its loop; the guard is here so that a caller which is
/// dropped mid-pass returns its slot instead of wedging every later write on a
/// count nobody will lower. Requests still queued behind a dropped collector
/// are picked up by the next request for the same dispatcher.
///
/// One collector holds exactly one slot and returns exactly that one, so a
/// dispatcher running several collectors at once settles back to no entry
/// whichever order they leave in. Idle dispatchers retain no slot-map entry.
struct CollectorSlot(DispatcherIdentity);

impl CollectorSlot {
    fn acquire(dispatcher: &DispatcherIdentity, bound: usize) -> Option<Self> {
        EMBED_BATCHES_IN_FLIGHT.with(|counts| {
            let mut counts = counts.borrow_mut();
            let running = counts.entry(dispatcher.clone()).or_insert(0);
            if *running >= bound {
                return None;
            }
            *running = running.saturating_add(1);
            Some(Self(dispatcher.clone()))
        })
    }
}

impl Drop for CollectorSlot {
    fn drop(&mut self) {
        EMBED_BATCHES_IN_FLIGHT.with(|counts| {
            let mut counts = counts.borrow_mut();
            if let Some(running) = counts.get_mut(&self.0) {
                *running = running.saturating_sub(1);
                if *running == 0 {
                    counts.remove(&self.0);
                }
            }
        });
    }
}

/// Embed a passage through its resolved dispatcher's window on this shard.
///
/// The caller queues its text and then either collects the next batch or waits
/// for a batch on the same dispatcher to collect it. Texts waiting for that
/// dispatcher when a slot frees up go through together, so it pays one
/// pass per window instead of one pass per text. An endpoint takes an array of
/// inputs and answers it in one response, so what a window saves is round
/// trips, not the tokens they carry. No caller ever waits for a window to
/// form.
///
/// How many batches one dispatcher may have inside the model at once is the
/// embedder's own answer, because what binds it is a property of the provider:
/// a model that runs on the calling thread is bound by the blocking lanes it
/// occupies, and one reached over the network occupies none. A shard at a
/// network provider's bound therefore has that many collectors for that
/// dispatcher on its reactor at once. Each holds its own slot and drains only
/// requests carrying that dispatcher's identity when its own pass returns.
/// Awaited on a Glommio executor.
pub async fn embed_batched_reactor_safe(
    embedder: &Arc<dyn Dispatcher>,
    text: &str,
    hedge: crate::WriteEmbedHedge,
) -> Result<[f32; VECTOR_DIM], EmbedError> {
    let bound = embedder.max_concurrent_passes();
    if bound == 0 {
        return Err(EmbedError::BatchFailed(
            "embedding dispatcher permits no concurrent passes".into(),
        ));
    }
    let dispatcher = DispatcherIdentity(Arc::clone(embedder));
    let (respond, answer) = oneshot::channel();
    EMBED_QUEUE.with(|queue| {
        queue.borrow_mut().push_back(PendingEmbed {
            text: text.to_owned(),
            respond,
            dispatcher: dispatcher.clone(),
        });
    });
    // Reading the count and raising it with no await in between is what keeps
    // the bound exact: a shard runs one task at a time, so no other request can
    // observe room inside that gap.
    if let Some(_slot) = CollectorSlot::acquire(&dispatcher, bound) {
        run_batches(&dispatcher, hedge).await;
    }
    let (vector, share) = answer.await.unwrap_or_else(|_| {
        Err(EmbedError::BatchFailed(
            "the batch collector went away before answering this request".into(),
        ))
    })?;
    if let Some(share) = share {
        brain_embed::usage::record_in_scope(&share);
    }
    Ok(vector)
}

/// Each requester's share of one batch's usage, in requester order.
fn share_usage(batch: Option<EmbedUsage>, weights: &[u64]) -> Vec<Option<EmbedUsage>> {
    let Some(batch) = batch else {
        return vec![None; weights.len()];
    };
    let tokens = batch
        .prompt_tokens
        .map(|total| brain_embed::usage::apportion(total, weights));
    (0..weights.len())
        .map(|index| {
            Some(EmbedUsage {
                model: Arc::clone(&batch.model),
                calls: batch.calls,
                prompt_tokens: tokens.as_ref().map(|shares| shares[index]),
            })
        })
        .collect()
}

/// Run batches until this dispatcher has nothing waiting on this shard.
///
/// The loop is what lets a window fill. Each pass answers the texts it drained,
/// and the requests that arrived while it was inside the model are already
/// queued when it comes back round, so they form the next batch. Filtering by
/// the retained dispatcher identity guarantees every drained text reaches the
/// endpoint and credential resolved for its request, even when tenants share
/// a model fingerprint. Other dispatchers' requests stay in arrival order.
async fn run_batches(dispatcher: &DispatcherIdentity, hedge: crate::WriteEmbedHedge) {
    loop {
        let batch: Vec<PendingEmbed> = EMBED_QUEUE.with(|queue| {
            let mut queue = queue.borrow_mut();
            let mut batch = Vec::new();
            for _ in 0..queue.len() {
                if let Some(pending) = queue.pop_front() {
                    if batch.len() < MAX_BATCH_TEXTS && pending.dispatcher == *dispatcher {
                        batch.push(pending);
                    } else {
                        queue.push_back(pending);
                    }
                }
            }
            batch
        });
        if batch.is_empty() {
            return;
        }
        EMBED_WINDOW_STATS.with(|stats| {
            let (batches, texts) = stats.get();
            stats.set((
                batches.saturating_add(1),
                texts.saturating_add(batch.len() as u64),
            ));
        });
        let mut texts = Vec::with_capacity(batch.len());
        let mut responders = Vec::with_capacity(batch.len());
        let mut weights = Vec::with_capacity(batch.len());
        for pending in batch {
            weights.push(pending.text.len() as u64);
            texts.push(pending.text);
            responders.push(pending.respond);
        }
        let texts_in_pass = responders.len();
        // The batch's usage is metered apart from the collecting request's
        // own, then shared out: each requester is charged the round trips its
        // text rode in and the batch's input tokens in proportion to its
        // text's length.
        let meter = EmbedUsageMeter::new();
        let pass = UsageScope::new(
            Arc::clone(&meter),
            crate::write_hedge::embed_pass_hedged(&dispatcher.0, texts, hedge),
        )
        .await;
        if pass.outcome.fired() {
            tracing::debug!(
                texts = texts_in_pass,
                outcome = pass.outcome.label(),
                "write embed pass hedged"
            );
        }
        match pass.result {
            Ok(vectors) if vectors.len() == responders.len() => {
                let shares = share_usage(meter.snapshot().into_iter().next(), &weights);
                for ((respond, vector), share) in responders.into_iter().zip(vectors).zip(shares) {
                    // A requester that has gone away has nothing left to
                    // receive its row, which costs the rest of the batch
                    // nothing.
                    let _ = respond.send(Ok((vector, share)));
                }
            }
            Ok(vectors) => {
                // The model returned a different number of rows than the batch
                // had texts, so no row can be matched to a requester with any
                // confidence. Pairing them up by position anyway is precisely
                // the silent corruption this path must never produce, so the
                // whole batch fails instead.
                let detail = format!(
                    "batch of {} texts returned {} vectors",
                    responders.len(),
                    vectors.len()
                );
                for respond in responders {
                    let failure = BatchFailure::Coordinator(detail.clone());
                    // A dropped receiver means that requester stopped waiting.
                    drop(respond.send(Err(EmbedError::BatchFailed(failure))));
                }
            }
            Err(error) => {
                let cause = Arc::new(error);
                for respond in responders {
                    let failure = BatchFailure::Pass(Arc::clone(&cause));
                    // A dropped receiver means that requester stopped waiting.
                    drop(respond.send(Err(EmbedError::BatchFailed(failure))));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WriteEmbedHedge;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    /// Writes the embedded text's length into lane 0, which is enough to tell
    /// the passage path from the query path: the query path arrives carrying
    /// the BGE prefix, so its text is longer.
    struct LengthMarker;

    impl Dispatcher for LengthMarker {
        fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move {
                let mut v = [0.0_f32; VECTOR_DIM];
                v[0] = text.chars().count() as f32;
                Ok(v)
            })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move {
                let mut out = Vec::with_capacity(texts.len());
                for t in texts {
                    out.push(self.embed(t).await?);
                }
                Ok(out)
            })
        }

        fn query_prefix(&self) -> &str {
            brain_embed::BGE_QUERY_PREFIX
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    /// Both helpers complete on an executor, and the query helper keeps the
    /// asymmetric BGE prefix that makes its vector a retrieval query rather
    /// than a stored passage.
    #[test]
    fn both_helpers_embed_on_an_executor() {
        let embedder: Arc<dyn Dispatcher> = Arc::new(LengthMarker);
        let (passage, query) = glommio::LocalExecutor::default().run(async {
            let passage = embed_reactor_safe(&embedder, "cue")
                .await
                .expect("passage embed");
            let query = embed_query_reactor_safe(&embedder, "cue")
                .await
                .expect("query embed");
            (passage, query)
        });
        assert!(passage[0] > 0.0, "the dispatcher saw the passage text");
        assert!(
            query[0] > passage[0],
            "the query path prefixes before embedding",
        );
    }

    /// A CPU-style embedder whose every pass occupies its thread for
    /// `COUNTED_PASS` and counts that it started.
    #[derive(Default)]
    struct CountedPass {
        started: std::sync::atomic::AtomicUsize,
    }

    const COUNTED_PASS: std::time::Duration = std::time::Duration::from_millis(200);

    impl Dispatcher for CountedPass {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move {
                self.started.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(COUNTED_PASS);
                Ok([0.0; VECTOR_DIM])
            })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move {
                self.started.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(COUNTED_PASS);
                Ok(vec![[0.0; VECTOR_DIM]; texts.len()])
            })
        }

        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    /// With every lane the pool may run busy, a query embed whose caller
    /// times out while it waits in the queue never starts its pass; the
    /// passes already running finish and answer their own callers.
    #[test]
    fn a_pass_abandoned_while_queued_never_runs() {
        let counted = Arc::new(CountedPass::default());
        let embedder: Arc<dyn Dispatcher> = counted.clone();
        let lanes = glommio::LocalExecutorBuilder::new(glommio::Placement::Unbound)
            .make()
            .expect("executor")
            .run(async move {
                assert!(brain_blocking::install(brain_blocking::Pool::new(
                    brain_core::bounds::BlockingLanes::for_machine(Some(1), 1),
                    "blk-abandoned",
                ))
                .is_ok());
                let lanes = brain_blocking::stats().expect("installed pool").ceiling;
                let running: Vec<_> = (0..lanes)
                    .map(|_| {
                        let embedder = Arc::clone(&embedder);
                        glommio::spawn_local(async move {
                            embed_query_reactor_safe(&embedder, "running").await
                        })
                    })
                    .collect();
                glommio::timer::sleep(std::time::Duration::from_millis(20)).await;
                let queued = glommio::timer::timeout(std::time::Duration::from_millis(20), async {
                    Ok(embed_query_reactor_safe(&embedder, "queued").await)
                })
                .await;
                assert!(queued.is_err(), "the queued embed outlived its caller");
                for pass in running {
                    pass.await.expect("a running pass answers");
                }
                glommio::timer::sleep(COUNTED_PASS * 2).await;
                lanes
            });
        assert_eq!(
            counted.started.load(Ordering::SeqCst),
            lanes,
            "the abandoned pass ran on the blocking pool"
        );
    }

    /// Writes the trailing serial of the text it embedded into lane 0, so a
    /// caller can tell its own vector from its neighbour's, and records the
    /// width of every batch it was handed.
    struct IdentityBatcher {
        widths: Mutex<Vec<usize>>,
        passes: usize,
    }

    impl IdentityBatcher {
        fn new() -> Arc<Self> {
            Self::with_passes(brain_embed::passes::max_concurrent_passes())
        }

        /// A batcher that reports `passes` as its pass bound, standing in for
        /// a provider whose bound is not this process's blocking-pool width.
        fn with_passes(passes: usize) -> Arc<Self> {
            Arc::new(Self {
                widths: Mutex::new(Vec::new()),
                passes,
            })
        }

        fn widths(&self) -> Vec<usize> {
            self.widths.lock().expect("batch width log").clone()
        }
    }

    impl Dispatcher for IdentityBatcher {
        fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move {
                let serial: f32 = text
                    .rsplit(' ')
                    .next()
                    .and_then(|tail| tail.parse().ok())
                    .ok_or_else(|| EmbedError::ProviderDecode {
                        provider: "serial-marker",
                        detail: format!("text carries no serial: {text}"),
                    })?;
                let mut vector = [0.0_f32; VECTOR_DIM];
                vector[0] = serial;
                Ok(vector)
            })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move {
                self.widths
                    .lock()
                    .expect("batch width log")
                    .push(texts.len());
                let mut out = Vec::with_capacity(texts.len());
                for text in texts {
                    out.push(self.embed(text).await?);
                }
                Ok(out)
            })
        }

        fn query_prefix(&self) -> &str {
            ""
        }
        fn max_concurrent_passes(&self) -> usize {
            self.passes
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    /// A provider that reports one input token per byte of every text in a
    /// round trip, for one model.
    #[derive(Default)]
    struct TokenReporter {
        widest: AtomicUsize,
    }

    impl Dispatcher for TokenReporter {
        fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move {
                let mut rows = self.embed_batch(&[text]).await?;
                Ok(rows.remove(0))
            })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move {
                // Inside the provider long enough for the other requests to
                // queue behind this pass and share the next one.
                self.widest.fetch_max(texts.len(), Ordering::SeqCst);
                futures_lite::future::yield_now().await;
                let tokens = texts.iter().map(|text| text.len() as u64).sum();
                brain_embed::usage::record_round_trip(&Arc::from("reporter-1"), Some(tokens));
                Ok(vec![[0.0_f32; VECTOR_DIM]; texts.len()])
            })
        }

        fn query_prefix(&self) -> &str {
            ""
        }
        fn max_concurrent_passes(&self) -> usize {
            1
        }
        /// A hosted provider: its round trip is awaited on the reactor.
        fn occupies_calling_thread(&self) -> bool {
            false
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    /// Requests that share one provider round trip are each charged their
    /// own text's share of it, never the collecting request the whole batch.
    #[test]
    fn a_shared_batch_charges_each_request_its_own_share_of_the_usage() {
        let reporter = Arc::new(TokenReporter::default());
        let embedder: Arc<dyn Dispatcher> = Arc::clone(&reporter) as Arc<dyn Dispatcher>;
        let texts = ["a", "bb", "cccc", "dddddddd", "eeeeeeeeeeeeeeee"];
        let charged = glommio::LocalExecutor::default().run(async move {
            let mut tasks = Vec::with_capacity(texts.len());
            for text in texts {
                let embedder = Arc::clone(&embedder);
                tasks.push(glommio::spawn_local(async move {
                    let meter = EmbedUsageMeter::new();
                    UsageScope::new(
                        Arc::clone(&meter),
                        embed_batched_reactor_safe(&embedder, text, WriteEmbedHedge::Off),
                    )
                    .await
                    .expect("batched embed");
                    (text.len() as u64, meter.snapshot())
                }));
            }
            let mut charged = Vec::with_capacity(tasks.len());
            for task in tasks {
                charged.push(task.await);
            }
            charged
        });
        assert!(
            reporter.widest.load(Ordering::SeqCst) > 1,
            "the requests shared a round trip"
        );
        for (own_tokens, usage) in charged {
            assert_eq!(usage.len(), 1, "one model was used: {usage:?}");
            assert_eq!(&*usage[0].model, "reporter-1");
            assert_eq!(usage[0].calls, 1);
            assert_eq!(usage[0].prompt_tokens, Some(own_tokens));
        }
    }

    /// Run `requests` simultaneous embeds against a batcher bound to `passes`
    /// and report the width of every batch that ran.
    fn widths_under_bound(passes: usize, requests: usize) -> Vec<usize> {
        let batcher = IdentityBatcher::with_passes(passes);
        let embedder: Arc<dyn Dispatcher> = Arc::clone(&batcher) as Arc<dyn Dispatcher>;
        glommio::LocalExecutor::default().run(async move {
            let mut tasks = Vec::with_capacity(requests);
            for serial in 0..requests {
                let embedder = Arc::clone(&embedder);
                tasks.push(glommio::spawn_local(async move {
                    embed_batched_reactor_safe(
                        &embedder,
                        &format!("passage {serial}"),
                        WriteEmbedHedge::Off,
                    )
                    .await
                    .expect("batched embed")
                }));
            }
            for task in tasks {
                task.await;
            }
        });
        batcher.widths()
    }

    /// The bound is the embedder's to state, not this module's. A provider
    /// allowed more passes runs more of them against the same arrivals, and a
    /// bound compiled in here would answer the same whatever the provider said
    /// — which is wrong for a model reached over the network, where a waiting
    /// request amortises nothing because the pass it waits for occupies no
    /// lane.
    #[test]
    fn the_pass_bound_is_the_embedders_and_not_a_constant() {
        const REQUESTS: usize = 8;
        let narrow = widths_under_bound(1, REQUESTS);
        let wide = widths_under_bound(2, REQUESTS);
        assert_eq!(
            narrow.iter().sum::<usize>(),
            REQUESTS,
            "every text embedded exactly once at bound 1: {narrow:?}",
        );
        assert_eq!(
            wide.iter().sum::<usize>(),
            REQUESTS,
            "every text embedded exactly once at bound 2: {wide:?}",
        );
        assert!(
            wide.len() > narrow.len(),
            "a second admitted pass must run: bound 1 ran {narrow:?}, bound 2 ran {wide:?}",
        );
    }

    /// A provider with room for every arrival makes nobody wait, so no request
    /// ever shares a pass. This is the shape a network provider asks for: its
    /// requests park on sockets, so a batch formed by making one caller wait
    /// for another buys latency and nothing else.
    #[test]
    fn a_bound_above_the_arrivals_never_shares_a_pass() {
        const REQUESTS: usize = 8;
        let widths = widths_under_bound(REQUESTS, REQUESTS);
        assert_eq!(
            widths,
            vec![1; REQUESTS],
            "every request opened its own pass: {widths:?}",
        );
    }

    /// Every requester is answered with the vector for its own text. A batch
    /// that handed requester `j` row `i` would be invisible at the call site —
    /// each memory would store a plausible vector belonging to someone else's
    /// text, and recall would decay with nothing to point at — so this pins the
    /// fan-out rather than only the throughput it buys.
    #[test]
    fn a_batch_answers_each_requester_with_its_own_vector() {
        const REQUESTS: usize = 8;
        let batcher = IdentityBatcher::new();
        let embedder: Arc<dyn Dispatcher> = Arc::clone(&batcher) as Arc<dyn Dispatcher>;
        let answers = glommio::LocalExecutor::default().run(async move {
            let mut tasks = Vec::with_capacity(REQUESTS);
            for serial in 0..REQUESTS {
                let embedder = Arc::clone(&embedder);
                tasks.push(glommio::spawn_local(async move {
                    let vector = embed_batched_reactor_safe(
                        &embedder,
                        &format!("passage {serial}"),
                        WriteEmbedHedge::Off,
                    )
                    .await
                    .expect("batched embed");
                    (serial, vector[0])
                }));
            }
            let mut answers = Vec::with_capacity(REQUESTS);
            for task in tasks {
                answers.push(task.await);
            }
            answers
        });
        for (serial, lane) in answers {
            assert_eq!(
                lane, serial as f32,
                "request {serial} was answered with another request's vector",
            );
        }
        let widths = batcher.widths();
        assert_eq!(
            widths.iter().sum::<usize>(),
            REQUESTS,
            "every text was embedded exactly once: widths {widths:?}",
        );
        assert!(
            widths.iter().any(|width| *width > 1),
            "the requests overlapped into a shared batch: widths {widths:?}",
        );
    }

    /// A write arriving alone does not wait for company. It collects a batch of
    /// one and returns after a single forward pass, which is what keeps an
    /// interactive client's latency where it was before the window existed.
    #[test]
    fn a_lone_request_embeds_without_waiting_for_a_batch() {
        let batcher = IdentityBatcher::new();
        let embedder: Arc<dyn Dispatcher> = Arc::clone(&batcher) as Arc<dyn Dispatcher>;
        let vector = glommio::LocalExecutor::default()
            .run(async move {
                embed_batched_reactor_safe(&embedder, "passage 3", WriteEmbedHedge::Off).await
            })
            .expect("batched embed");
        assert_eq!(vector[0], 3.0);
        assert_eq!(
            batcher.widths(),
            vec![1],
            "one request alone is one batch of one",
        );
    }

    /// Holds the first pass until released so requests can fill its window.
    /// Every dispatcher reports the same vector-space fingerprint while its
    /// endpoint marker and received texts identify where requests were sent.
    struct PausedBatcher {
        batches: Mutex<Vec<Vec<String>>>,
        first_pass: Mutex<Option<oneshot::Receiver<()>>>,
        passes: usize,
        endpoint_marker: f32,
        later_pass_error_status: Option<u16>,
    }

    impl PausedBatcher {
        fn new(passes: usize, endpoint_marker: f32) -> (Arc<Self>, oneshot::Sender<()>) {
            let (release, first_pass) = oneshot::channel();
            (
                Arc::new(Self {
                    batches: Mutex::new(Vec::new()),
                    first_pass: Mutex::new(Some(first_pass)),
                    passes,
                    endpoint_marker,
                    later_pass_error_status: None,
                }),
                release,
            )
        }

        #[must_use]
        fn batches(&self) -> Vec<Vec<String>> {
            self.batches.lock().expect("received texts").clone()
        }

        fn vector(&self, text: &str) -> Result<[f32; VECTOR_DIM], EmbedError> {
            let mut vector = [0.0; VECTOR_DIM];
            vector[0] = serial_of(text)?;
            vector[1] = self.endpoint_marker;
            Ok(vector)
        }
    }

    impl Dispatcher for PausedBatcher {
        fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move { self.vector(text) })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move {
                self.batches
                    .lock()
                    .expect("received texts")
                    .push(texts.iter().map(|text| (*text).to_owned()).collect());
                let first_pass = self.first_pass.lock().expect("first pass gate").take();
                if let Some(released) = first_pass {
                    released
                        .await
                        .map_err(|_| EmbedError::BatchFailed("first pass was cancelled".into()))?;
                } else if let Some(status) = self.later_pass_error_status {
                    return Err(EmbedError::ProviderError {
                        provider: "test",
                        status,
                        message: "service unavailable".into(),
                    });
                }
                texts.iter().map(|text| self.vector(text)).collect()
            })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn max_concurrent_passes(&self) -> usize {
            self.passes
        }

        fn occupies_calling_thread(&self) -> bool {
            false
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    /// Completion must need no new arrival or executor wakeup after release.
    async fn ready_vector<F>(request: &mut F) -> [f32; VECTOR_DIM]
    where
        F: std::future::Future<Output = Result<[f32; VECTOR_DIM], EmbedError>> + Unpin,
    {
        futures_lite::future::poll_once(request)
            .await
            .expect("the request completed without another arrival")
            .expect("the request received its vector")
    }

    #[test]
    fn collectors_send_only_their_dispatchers_texts_and_answer_the_remainder() {
        let (alpha, release_alpha) = PausedBatcher::new(1, 100.0);
        let (bravo, release_bravo) = PausedBatcher::new(1, 200.0);
        let alpha_embedder: Arc<dyn Dispatcher> = alpha.clone();
        let bravo_embedder: Arc<dyn Dispatcher> = bravo.clone();
        assert_eq!(alpha_embedder.fingerprint(), bravo_embedder.fingerprint());

        block_on(async {
            let mut alpha_first = Box::pin(embed_batched_reactor_safe(
                &alpha_embedder,
                "alpha 1",
                WriteEmbedHedge::Off,
            ));
            let mut bravo_first = Box::pin(embed_batched_reactor_safe(
                &bravo_embedder,
                "bravo 11",
                WriteEmbedHedge::Off,
            ));
            assert!(futures_lite::future::poll_once(&mut alpha_first)
                .await
                .is_none());
            assert!(futures_lite::future::poll_once(&mut bravo_first)
                .await
                .is_none());
            assert_eq!(alpha.batches(), vec![vec!["alpha 1"]]);
            assert_eq!(bravo.batches(), vec![vec!["bravo 11"]]);
            EMBED_BATCHES_IN_FLIGHT.with(|counts| {
                let counts = counts.borrow();
                assert_eq!(counts.len(), 2);
                assert_eq!(
                    counts.get(&DispatcherIdentity(alpha_embedder.clone())),
                    Some(&1),
                );
                assert_eq!(
                    counts.get(&DispatcherIdentity(bravo_embedder.clone())),
                    Some(&1),
                );
            });

            let mut alpha_second = Box::pin(embed_batched_reactor_safe(
                &alpha_embedder,
                "alpha 2",
                WriteEmbedHedge::Off,
            ));
            let mut bravo_second = Box::pin(embed_batched_reactor_safe(
                &bravo_embedder,
                "bravo 12",
                WriteEmbedHedge::Off,
            ));
            let mut alpha_third = Box::pin(embed_batched_reactor_safe(
                &alpha_embedder,
                "alpha 3",
                WriteEmbedHedge::Off,
            ));
            let mut bravo_third = Box::pin(embed_batched_reactor_safe(
                &bravo_embedder,
                "bravo 13",
                WriteEmbedHedge::Off,
            ));
            assert!(futures_lite::future::poll_once(&mut alpha_second)
                .await
                .is_none());
            assert!(futures_lite::future::poll_once(&mut bravo_second)
                .await
                .is_none());
            assert!(futures_lite::future::poll_once(&mut alpha_third)
                .await
                .is_none());
            assert!(futures_lite::future::poll_once(&mut bravo_third)
                .await
                .is_none());
            EMBED_QUEUE.with(|queue| {
                let queue = queue.borrow();
                let texts: Vec<&str> = queue.iter().map(|pending| pending.text.as_str()).collect();
                assert_eq!(texts, vec!["alpha 2", "bravo 12", "alpha 3", "bravo 13"]);
            });

            release_alpha.send(()).expect("alpha has a waiting pass");
            let first = ready_vector(&mut alpha_first).await;
            assert_eq!((first[0], first[1]), (1.0, 100.0));
            let second = ready_vector(&mut alpha_second).await;
            assert_eq!((second[0], second[1]), (2.0, 100.0));
            let third = ready_vector(&mut alpha_third).await;
            assert_eq!((third[0], third[1]), (3.0, 100.0));
            assert_eq!(
                alpha.batches(),
                vec![vec!["alpha 1"], vec!["alpha 2", "alpha 3"]],
            );
            assert_eq!(bravo.batches(), vec![vec!["bravo 11"]]);
            EMBED_QUEUE.with(|queue| {
                let queue = queue.borrow();
                let texts: Vec<&str> = queue.iter().map(|pending| pending.text.as_str()).collect();
                assert_eq!(texts, vec!["bravo 12", "bravo 13"]);
            });
            EMBED_BATCHES_IN_FLIGHT.with(|counts| {
                let counts = counts.borrow();
                assert_eq!(counts.len(), 1);
                assert_eq!(
                    counts.get(&DispatcherIdentity(bravo_embedder.clone())),
                    Some(&1),
                );
            });
            assert!(futures_lite::future::poll_once(&mut bravo_second)
                .await
                .is_none());
            assert!(futures_lite::future::poll_once(&mut bravo_third)
                .await
                .is_none());

            release_bravo.send(()).expect("bravo has a waiting pass");
            let first = ready_vector(&mut bravo_first).await;
            assert_eq!((first[0], first[1]), (11.0, 200.0));
            let second = ready_vector(&mut bravo_second).await;
            assert_eq!((second[0], second[1]), (12.0, 200.0));
            let third = ready_vector(&mut bravo_third).await;
            assert_eq!((third[0], third[1]), (13.0, 200.0));
            assert_eq!(
                bravo.batches(),
                vec![vec!["bravo 11"], vec!["bravo 12", "bravo 13"]],
            );
            assert_eq!(
                alpha.batches(),
                vec![vec!["alpha 1"], vec!["alpha 2", "alpha 3"]],
            );
            EMBED_QUEUE.with(|queue| assert!(queue.borrow().is_empty()));
            EMBED_BATCHES_IN_FLIGHT.with(|counts| assert!(counts.borrow().is_empty()));
        });
    }

    #[test]
    fn one_dispatchers_waiting_texts_share_one_pass() {
        const REQUESTS: usize = 8;
        let (batcher, release) = PausedBatcher::new(1, 100.0);
        let embedder: Arc<dyn Dispatcher> = batcher.clone();
        let texts: Vec<String> = (0..REQUESTS)
            .map(|serial| format!("passage {serial}"))
            .collect();

        block_on(async {
            let mut first = Box::pin(embed_batched_reactor_safe(
                &embedder,
                "passage 99",
                WriteEmbedHedge::Off,
            ));
            assert!(futures_lite::future::poll_once(&mut first).await.is_none());
            let mut requests: Vec<_> = texts
                .iter()
                .map(|text| {
                    Box::pin(embed_batched_reactor_safe(
                        &embedder,
                        text,
                        WriteEmbedHedge::Off,
                    ))
                })
                .collect();
            for request in &mut requests {
                assert!(futures_lite::future::poll_once(request).await.is_none());
            }

            release.send(()).expect("the first pass is waiting");
            assert_eq!(ready_vector(&mut first).await[0], 99.0);
            for (serial, request) in requests.iter_mut().enumerate() {
                let vector = ready_vector(request).await;
                assert_eq!((vector[0], vector[1]), (serial as f32, 100.0));
            }
            assert_eq!(
                batcher.batches(),
                vec![vec!["passage 99".to_owned()], texts.clone()],
            );
            EMBED_QUEUE.with(|queue| assert!(queue.borrow().is_empty()));
            EMBED_BATCHES_IN_FLIGHT.with(|counts| assert!(counts.borrow().is_empty()));
        });
    }

    #[test]
    fn a_failed_shared_pass_gives_every_waiter_its_typed_cause() {
        use crate::error::{ErrorCode, OpError};
        use brain_planner::ExecError;
        use futures_lite::future::poll_once;

        let (mut batcher, release) = PausedBatcher::new(1, 100.0);
        Arc::get_mut(&mut batcher)
            .expect("the test owns the dispatcher")
            .later_pass_error_status = Some(503);
        let embedder: Arc<dyn Dispatcher> = batcher.clone();

        block_on(async {
            let mut first = Box::pin(embed_batched_reactor_safe(
                &embedder,
                "passage 99",
                WriteEmbedHedge::Off,
            ));
            assert!(poll_once(&mut first).await.is_none());

            let mut requests = ["passage 1", "passage 2"].map(|text| {
                Box::pin(embed_batched_reactor_safe(
                    &embedder,
                    text,
                    WriteEmbedHedge::Off,
                ))
            });
            for request in &mut requests {
                assert!(poll_once(request).await.is_none());
            }

            release.send(()).expect("the first pass is waiting");
            assert_eq!(ready_vector(&mut first).await[0], 99.0);
            let mut causes = Vec::new();
            for request in &mut requests {
                let failure = poll_once(request)
                    .await
                    .expect("the shared pass completed")
                    .expect_err("the provider refused the shared pass");
                let EmbedError::BatchFailed(BatchFailure::Pass(cause)) = &failure else {
                    panic!("expected a typed shared-pass failure, found {failure:?}");
                };
                assert!(matches!(
                    cause.as_ref(),
                    EmbedError::ProviderError { status: 503, .. }
                ));
                causes.push(Arc::clone(cause));

                let error = OpError::ExecError(ExecError::EmbedFailed(failure));
                assert_eq!(error.error_code(), ErrorCode::Overloaded);
                assert!(error.retry_after_ms().is_some());
            }

            assert!(Arc::ptr_eq(&causes[0], &causes[1]));
            assert_eq!(
                batcher.batches(),
                vec![vec!["passage 99"], vec!["passage 1", "passage 2"]],
            );
            EMBED_QUEUE.with(|queue| assert!(queue.borrow().is_empty()));
            EMBED_BATCHES_IN_FLIGHT.with(|counts| assert!(counts.borrow().is_empty()));
        });
    }

    /// Each request resolves its embedder anew, as ENCODE does. Through a
    /// live cue cache, resolutions for the same namespace, space and provider
    /// share one scoped provider, one batching window and one pass bound.
    #[test]
    fn per_request_scoped_providers_share_one_window() {
        const REQUESTS: usize = 8;
        let space = [1; 16];
        let (batcher, release) = PausedBatcher::new(1, 100.0);
        let inner: Arc<dyn Dispatcher> = batcher.clone();
        let cache = brain_embed::CueCache::new(
            64 * brain_embed::ENTRY_BYTES as u64,
            std::num::NonZeroUsize::MIN,
        )
        .expect("the system random source answers");
        let texts: Vec<String> = (0..REQUESTS)
            .map(|serial| format!("passage {serial}"))
            .collect();

        block_on(async {
            let first_embedder = cache.scoped("acme", space, &inner);
            let mut first = Box::pin(embed_batched_reactor_safe(
                &first_embedder,
                "passage 99",
                WriteEmbedHedge::Off,
            ));
            assert!(futures_lite::future::poll_once(&mut first).await.is_none());
            let embedders: Vec<Arc<dyn Dispatcher>> = texts
                .iter()
                .map(|_| cache.scoped("acme", space, &inner))
                .collect();
            let mut requests: Vec<_> = texts
                .iter()
                .zip(&embedders)
                .map(|(text, embedder)| {
                    Box::pin(embed_batched_reactor_safe(
                        embedder,
                        text,
                        WriteEmbedHedge::Off,
                    ))
                })
                .collect();
            for request in &mut requests {
                assert!(futures_lite::future::poll_once(request).await.is_none());
            }

            release.send(()).expect("the first pass is waiting");
            assert_eq!(ready_vector(&mut first).await[0], 99.0);
            for (serial, request) in requests.iter_mut().enumerate() {
                let vector = ready_vector(request).await;
                assert_eq!((vector[0], vector[1]), (serial as f32, 100.0));
            }
            assert_eq!(
                batcher.batches(),
                vec![vec!["passage 99".to_owned()], texts.clone()],
            );
            EMBED_QUEUE.with(|queue| assert!(queue.borrow().is_empty()));
            EMBED_BATCHES_IN_FLIGHT.with(|counts| assert!(counts.borrow().is_empty()));
        });
    }

    #[test]
    fn a_dispatcher_with_no_passes_refuses_before_queueing() {
        let (batcher, _release) = PausedBatcher::new(0, 100.0);
        let embedder: Arc<dyn Dispatcher> = batcher.clone();
        let refusal = block_on(embed_batched_reactor_safe(
            &embedder,
            "passage 1",
            WriteEmbedHedge::Off,
        ));
        match refusal {
            Err(EmbedError::BatchFailed(BatchFailure::Coordinator(detail))) => {
                assert_eq!(detail, "embedding dispatcher permits no concurrent passes");
            }
            other => panic!("expected a zero-pass refusal, found {other:?}"),
        }
        assert_eq!(batcher.batches(), Vec::<Vec<String>>::new());
        EMBED_QUEUE.with(|queue| assert!(queue.borrow().is_empty()));
        EMBED_BATCHES_IN_FLIGHT.with(|counts| assert!(counts.borrow().is_empty()));
    }

    /// Passes inside a provider at once, the most it ever held, and the
    /// threads they ran on.
    #[derive(Default)]
    struct PassGauge {
        live: AtomicUsize,
        peak: AtomicUsize,
        threads: Mutex<Vec<std::thread::ThreadId>>,
    }

    impl PassGauge {
        fn enter(&self) {
            let live = self.live.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(live, Ordering::SeqCst);
            self.threads
                .lock()
                .expect("pass thread log")
                .push(std::thread::current().id());
        }

        fn leave(&self) {
            self.live.fetch_sub(1, Ordering::SeqCst);
        }

        fn peak(&self) -> usize {
            self.peak.load(Ordering::SeqCst)
        }

        fn threads(&self) -> Vec<std::thread::ThreadId> {
            self.threads.lock().expect("pass thread log").clone()
        }
    }

    /// Serial carried by `passage <n>`, which is the vector lane 0 a requester
    /// must come back with.
    fn serial_of(text: &str) -> Result<f32, EmbedError> {
        text.rsplit(' ')
            .next()
            .and_then(|tail| tail.parse().ok())
            .ok_or_else(|| EmbedError::ProviderDecode {
                provider: "serial-marker",
                detail: format!("text carries no serial: {text}"),
            })
    }

    /// A provider whose pass is uninterruptible work on the thread that polls
    /// it, which is the shape of a forward pass on the local CPU. It says
    /// nothing about thread occupancy, as a CPU provider need not.
    struct OccupyingBatcher {
        passes: usize,
        pass_time: Duration,
        gauge: PassGauge,
    }

    impl OccupyingBatcher {
        fn new(passes: usize, pass_time: Duration) -> Arc<Self> {
            Arc::new(Self {
                passes,
                pass_time,
                gauge: PassGauge::default(),
            })
        }

        fn run_pass(&self) {
            self.gauge.enter();
            std::thread::sleep(self.pass_time);
            self.gauge.leave();
        }
    }

    impl Dispatcher for OccupyingBatcher {
        fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move {
                let serial = serial_of(text)?;
                self.run_pass();
                let mut vector = [0.0_f32; VECTOR_DIM];
                vector[0] = serial;
                Ok(vector)
            })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move {
                let serials: Vec<f32> = texts
                    .iter()
                    .map(|text| serial_of(text))
                    .collect::<Result<_, _>>()?;
                self.run_pass();
                Ok(serials
                    .into_iter()
                    .map(|serial| {
                        let mut vector = [0.0_f32; VECTOR_DIM];
                        vector[0] = serial;
                        vector
                    })
                    .collect())
            })
        }

        fn query_prefix(&self) -> &str {
            ""
        }
        fn max_concurrent_passes(&self) -> usize {
            self.passes
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    /// Delays served off the shard's threads. A request handed over here is
    /// woken when its own delay has elapsed, which is the shape of a round
    /// trip: nothing runs on the thread that is waiting for it.
    ///
    /// Waits are served in the order they were handed over. Every wait is the
    /// same length, so that holds none of them back — by the time the first is
    /// due, every wait taken alongside it is due too.
    struct Wire {
        hand_off: flume::Sender<(Instant, oneshot::Sender<()>)>,
    }

    impl Wire {
        fn new() -> Self {
            let (hand_off, waits) = flume::unbounded::<(Instant, oneshot::Sender<()>)>();
            std::thread::spawn(move || {
                while let Ok((due, wake)) = waits.recv() {
                    if let Some(remaining) = due.checked_duration_since(Instant::now()) {
                        std::thread::sleep(remaining);
                    }
                    let _ = wake.send(());
                }
            });
            Self { hand_off }
        }

        fn after(&self, delay: Duration) -> oneshot::Receiver<()> {
            let (wake, woken) = oneshot::channel();
            self.hand_off
                .send((Instant::now() + delay, wake))
                .expect("the wire outlives the requests waiting on it");
            woken
        }
    }

    /// A provider whose pass is a wait and not work, which is the shape of a
    /// hosted model: the request is handed to the wire and the task parks until
    /// the answer arrives.
    struct WaitingBatcher {
        passes: usize,
        round_trip: Duration,
        wire: Wire,
        gauge: PassGauge,
        widths: Mutex<Vec<usize>>,
    }

    impl WaitingBatcher {
        fn new(passes: usize, round_trip: Duration) -> Arc<Self> {
            Arc::new(Self {
                passes,
                round_trip,
                wire: Wire::new(),
                gauge: PassGauge::default(),
                widths: Mutex::new(Vec::new()),
            })
        }

        fn widths(&self) -> Vec<usize> {
            self.widths.lock().expect("batch width log").clone()
        }

        async fn wait_for_answer(&self) {
            self.gauge.enter();
            let _ = self.wire.after(self.round_trip).await;
            self.gauge.leave();
        }
    }

    impl Dispatcher for WaitingBatcher {
        fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move {
                let serial = serial_of(text)?;
                self.wait_for_answer().await;
                let mut vector = [0.0_f32; VECTOR_DIM];
                vector[0] = serial;
                Ok(vector)
            })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move {
                let serials: Vec<f32> = texts
                    .iter()
                    .map(|text| serial_of(text))
                    .collect::<Result<_, _>>()?;
                self.widths
                    .lock()
                    .expect("batch width log")
                    .push(texts.len());
                self.wait_for_answer().await;
                Ok(serials
                    .into_iter()
                    .map(|serial| {
                        let mut vector = [0.0_f32; VECTOR_DIM];
                        vector[0] = serial;
                        vector
                    })
                    .collect())
            })
        }

        fn query_prefix(&self) -> &str {
            ""
        }
        fn max_concurrent_passes(&self) -> usize {
            self.passes
        }
        fn occupies_calling_thread(&self) -> bool {
            false
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    /// Blocking lanes the measured shard runs, against a bound well above it.
    /// A provider held to the lanes and one held to its own bound are then
    /// different numbers, which is what the pair of tests reads.
    const MEASURED_POOL: usize = 2;
    const MEASURED_BOUND: usize = 8;

    /// What one shard's run of the window reports back.
    struct WindowRun {
        /// Serial queued and lane 0 of the vector it was answered with.
        answers: Vec<(usize, f32)>,
        /// Collector slots the shard was still holding once every request had
        /// been answered.
        in_flight: usize,
        /// The shard's own reactor thread, which the passes either ran on or
        /// were kept off.
        reactor: std::thread::ThreadId,
    }

    /// Drive `requests` simultaneous window embeds on one shard whose blocking
    /// pool is `pool` lanes wide.
    /// Drive `requests` batched embeds on a shard whose blocking pool runs at
    /// most `pool` lanes.
    fn drive_window(embedder: Arc<dyn Dispatcher>, pool: usize, requests: usize) -> WindowRun {
        let lanes = brain_core::bounds::BlockingLanes::for_machine(Some(pool.div_ceil(2)), 1);
        assert_eq!(lanes.ceiling(), pool, "a pool of {pool} lanes at most");
        glommio::LocalExecutorBuilder::new(glommio::Placement::Unbound)
            .spawn(move || async move {
                assert!(
                    brain_blocking::install(brain_blocking::Pool::new(lanes, "blk-window")).is_ok()
                );
                let mut tasks = Vec::with_capacity(requests);
                for serial in 0..requests {
                    let embedder = Arc::clone(&embedder);
                    tasks.push(glommio::spawn_local(async move {
                        let vector = embed_batched_reactor_safe(
                            &embedder,
                            &format!("passage {serial}"),
                            WriteEmbedHedge::Off,
                        )
                        .await
                        .expect("batched embed");
                        (serial, vector[0])
                    }));
                }
                let mut answers = Vec::with_capacity(requests);
                for task in tasks {
                    answers.push(task.await);
                }
                // Read on the reactor thread that ran the collectors, which is
                // the thread whose count it is.
                WindowRun {
                    answers,
                    in_flight: EMBED_BATCHES_IN_FLIGHT.with(|counts| {
                        counts
                            .borrow()
                            .values()
                            .fold(0_usize, |total, count| total.saturating_add(*count))
                    }),
                    reactor: std::thread::current().id(),
                }
            })
            .expect("spawn the measured shard")
            .join()
            .expect("the measured shard joins")
    }

    /// Every answer carries the serial of the text its own requester queued.
    fn assert_each_answer_is_its_own(answers: &[(usize, f32)], requests: usize) {
        assert_eq!(answers.len(), requests);
        for (serial, lane) in answers {
            assert_eq!(
                *lane, *serial as f32,
                "request {serial} was answered with another request's vector",
            );
        }
    }

    /// A pass that occupies the thread polling it is kept off the reactor and
    /// run on a blocking lane, so the lanes bound how many run at once however
    /// high the embedder's own bound is. Admitting more would not run more:
    /// the passes would queue inside the pool, each holding a shard task open
    /// for the wait as well as the pass.
    #[test]
    fn an_occupying_pass_is_held_to_the_blocking_pools_width() {
        let provider = OccupyingBatcher::new(MEASURED_BOUND, Duration::from_millis(20));
        let run = drive_window(
            Arc::clone(&provider) as Arc<dyn Dispatcher>,
            MEASURED_POOL,
            MEASURED_BOUND,
        );
        assert_each_answer_is_its_own(&run.answers, MEASURED_BOUND);
        let threads = provider.gauge.threads();
        assert_eq!(
            threads.len(),
            MEASURED_BOUND,
            "every pass was accounted for"
        );
        assert!(
            threads.iter().all(|thread| *thread != run.reactor),
            "an occupying pass ran on the shard's reactor",
        );
        assert!(
            provider.gauge.peak() <= MEASURED_POOL,
            "an occupying pass ran outside the blocking pool: {} at once against {MEASURED_POOL} lanes",
            provider.gauge.peak(),
        );
        assert_eq!(run.in_flight, 0, "every collector returned its slot");
    }

    /// A pass that only waits is awaited on the reactor itself, so what bounds
    /// it is the embedder's own number and not the blocking pool: a shard
    /// reaches the full bound on a pool narrower than it. This is the
    /// throughput the hosted path exists for — the round trips overlap rather
    /// than queueing behind lanes none of them needed.
    #[test]
    fn a_waiting_pass_reaches_the_embedders_own_bound() {
        let provider = WaitingBatcher::new(MEASURED_BOUND, Duration::from_millis(25));
        let run = drive_window(
            Arc::clone(&provider) as Arc<dyn Dispatcher>,
            MEASURED_POOL,
            MEASURED_BOUND,
        );
        assert_each_answer_is_its_own(&run.answers, MEASURED_BOUND);
        let threads = provider.gauge.threads();
        assert_eq!(
            threads.len(),
            MEASURED_BOUND,
            "every pass was accounted for"
        );
        assert!(
            threads.iter().all(|thread| *thread == run.reactor),
            "a waiting pass was handed to a blocking lane it had no use for",
        );
        assert_eq!(
            provider.gauge.peak(),
            MEASURED_BOUND,
            "waiting passes did not overlap to the embedder's bound: widths {:?}",
            provider.widths(),
        );
        assert_eq!(run.in_flight, 0, "every collector returned its slot");
    }

    /// More arrivals than the bound admits, against a provider whose passes
    /// only wait: the shard runs as many collectors as its bound and the rest
    /// are collected by whichever of them comes back first. Every text is
    /// embedded exactly once and answered to the requester that queued it,
    /// which is what the one queue shared between concurrent collectors has to
    /// guarantee.
    #[test]
    fn concurrent_collectors_share_one_queue_without_losing_a_request() {
        const REQUESTS: usize = 20;
        let provider = WaitingBatcher::new(MEASURED_BOUND, Duration::from_millis(25));
        let run = drive_window(
            Arc::clone(&provider) as Arc<dyn Dispatcher>,
            MEASURED_POOL,
            REQUESTS,
        );
        assert_each_answer_is_its_own(&run.answers, REQUESTS);
        let widths = provider.widths();
        assert_eq!(
            widths.iter().sum::<usize>(),
            REQUESTS,
            "every text was embedded exactly once: widths {widths:?}",
        );
        assert!(
            provider.gauge.peak() <= MEASURED_BOUND,
            "more collectors ran than the bound admits: {} against {MEASURED_BOUND}",
            provider.gauge.peak(),
        );
        assert_eq!(
            run.in_flight, 0,
            "every collector returned its slot: widths {widths:?}",
        );
    }

    /// A pass that only waits never reaches Glommio's blocking pool. No
    /// reactor is up here at all, which is what proves the offload was
    /// skipped: `glommio::executor()` panics where none is set, so each of
    /// these three helpers would die rather than answer.
    #[test]
    fn a_waiting_providers_embeds_never_reach_the_blocking_pool() {
        let embedder: Arc<dyn Dispatcher> =
            WaitingBatcher::new(4, Duration::from_millis(1)) as Arc<dyn Dispatcher>;
        let (passage, query, batch) = futures_lite::future::block_on(async {
            let passage = embed_reactor_safe(&embedder, "passage 1")
                .await
                .expect("passage embed");
            let query = embed_query_reactor_safe(&embedder, "passage 2")
                .await
                .expect("query embed");
            let batch = embed_batch_reactor_safe(&embedder, vec!["passage 3".to_owned()])
                .await
                .expect("batch embed");
            (passage, query, batch)
        });
        assert_eq!(passage[0], 1.0);
        assert_eq!(query[0], 2.0);
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0][0], 3.0);
    }
}
