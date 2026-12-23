//! One memory embedding task runs per shard on the scheduler's worker task
//! queue. It embeds acknowledged memories off the write path: an ENCODE is
//! acknowledged once its record is durable and its row applied, and its
//! memory waits in the generation's embedding queue for this task.
//!
//! Each turn lists the spaces whose memory-vector hint is set and runs up to
//! [`MEMORY_VECTOR_ROUNDS_PER_TURN`] rounds. A round loads at most
//! [`MEMORY_VECTORS_PER_LOAD`] queued memories of every space still draining,
//! embeds them in provider calls shared across spaces, and commits each
//! space's vectors as that space's own record. One provider call carries the
//! memories of spaces of one namespace whose provider embeds under the same
//! credential and model, at most [`MEMORY_VECTOR_CALL_TEXTS`] texts and at
//! most [`MEMORY_VECTOR_CALL_BYTES`] text bytes (a single larger text goes
//! alone); its vectors are routed back to their own (namespace, space).
//! Provider calls run concurrently up to the task's permits; a space has at
//! most one commit in flight, and its rounds run in order.
//!
//! A call the provider refuses for its input ([`EmbedError::is_permanent`])
//! is split in halves until the refused memory stands alone, so it fails only
//! itself: every other memory, of its space or another, is committed. A call
//! that fails for any other reason fails the memories it carried in each of
//! its spaces. A memory that was not embedded stays queued and its space
//! backs off.
//!
//! A turn has a deadline of [`MEMORY_VECTOR_TURN_MS`]. No round starts after
//! it, the owner's lane waits end at it, and a provider call still running at
//! it fails as a provider timeout.

use std::cell::RefCell;
use std::fmt;
use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use brain_core::{MemoryId, NamespaceId, SubjectId, VECTOR_DIM};
use brain_embed::{Dispatcher, EmbedError};
use brain_ops::OpsContext;
use futures_lite::future::or;
use futures_util::{stream::FuturesUnordered, FutureExt, StreamExt};
use glommio::sync::Semaphore;
use tracing::{debug, warn};

use super::space_backoff::{SpaceBackoff, FAULT_BACKOFF_BASE_MS, FAULT_BACKOFF_MAX_MS};
use super::space_derivation::{PortFuture, SpaceDerivationPortError, SpaceDerivationTarget};

/// Queued memories one space loads per round, and so the most vectors one
/// space commits as one record.
pub const MEMORY_VECTORS_PER_LOAD: usize = 32;
/// The most texts one provider call embeds.
pub const MEMORY_VECTOR_CALL_TEXTS: usize = 32;
/// The most text bytes one provider call carries; a single text larger than
/// this is embedded alone.
pub const MEMORY_VECTOR_CALL_BYTES: usize = 256 * 1024;
/// Spaces one turn lists.
pub const MEMORY_VECTOR_TARGETS_PER_TURN: usize = 16;
/// Rounds one turn runs before the task lists spaces again.
pub const MEMORY_VECTOR_ROUNDS_PER_TURN: usize = 16;
/// How long one turn may run: lane waits and provider calls end at it.
pub const MEMORY_VECTOR_TURN_MS: u64 = 120_000;
/// The longest the task sleeps without a wake.
pub const MEMORY_VECTOR_IDLE_MS: u64 = 1_000;

/// One queued memory: its text and the subject whose key seals its vector.
#[derive(Clone, PartialEq, Eq)]
pub struct MemoryEmbedJob {
    memory: MemoryId,
    text: String,
    sealed_under: Option<SubjectId>,
}

impl MemoryEmbedJob {
    pub fn new(memory: MemoryId, text: String, sealed_under: Option<SubjectId>) -> Self {
        Self {
            memory,
            text,
            sealed_under,
        }
    }

    pub fn memory(&self) -> MemoryId {
        self.memory
    }

    /// Tenant payload: never logged.
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn sealed_under(&self) -> Option<SubjectId> {
        self.sealed_under
    }
}

impl fmt::Debug for MemoryEmbedJob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemoryEmbedJob")
            .field("memory", &self.memory)
            .field("text_len", &self.text.len())
            .field("sealed_under", &self.sealed_under)
            .finish()
    }
}

/// The queued memories of one space, with the name of the namespace whose
/// embedder embeds them, and the queued memories that left the space. An
/// empty load means the queue was empty and the owner cleared the hint.
#[derive(Clone, Debug)]
pub struct MemoryEmbedLoad {
    namespace_name: Arc<str>,
    jobs: Vec<MemoryEmbedJob>,
    withdrawn: Vec<MemoryId>,
}

impl MemoryEmbedLoad {
    pub fn new(
        namespace_name: Arc<str>,
        jobs: Vec<MemoryEmbedJob>,
        withdrawn: Vec<MemoryId>,
    ) -> Self {
        Self {
            namespace_name,
            jobs,
            withdrawn,
        }
    }

    pub fn jobs(&self) -> &[MemoryEmbedJob] {
        &self.jobs
    }

    pub fn withdrawn(&self) -> &[MemoryId] {
        &self.withdrawn
    }

    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty() && self.withdrawn.is_empty()
    }
}

/// One embedded memory, to be sealed under `sealed_under`'s key.
#[derive(Clone, Debug, PartialEq)]
pub struct EmbeddedMemory {
    memory: MemoryId,
    sealed_under: Option<SubjectId>,
    vector: Box<[f32; VECTOR_DIM]>,
}

impl EmbeddedMemory {
    pub fn new(
        memory: MemoryId,
        sealed_under: Option<SubjectId>,
        vector: Box<[f32; VECTOR_DIM]>,
    ) -> Self {
        Self {
            memory,
            sealed_under,
            vector,
        }
    }

    pub fn memory(&self) -> MemoryId {
        self.memory
    }

    pub fn sealed_under(&self) -> Option<SubjectId> {
        self.sealed_under
    }

    pub fn vector(&self) -> &[f32; VECTOR_DIM] {
        &self.vector
    }
}

/// The exact-space owner as the memory embedding task sees it.
///
/// - `pending_spaces` lists spaces whose memory-vector hint is set.
/// - `load` answers at most `limit` queued memories of the space.
/// - `commit` stores 1..=[`MEMORY_VECTORS_PER_LOAD`] vectors made by
///   `model_fp`, and settles `withdrawn` without a vector, as one record; it
///   answers how many vectors it stored. An error commits nothing.
///
/// `load` and `commit` give up waiting for the space's lane at `deadline`.
pub trait SpaceMemoryVectorPort {
    fn pending_spaces(&self, limit: NonZeroUsize) -> PortFuture<'_, Vec<SpaceDerivationTarget>>;
    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
        deadline: Instant,
    ) -> PortFuture<'_, MemoryEmbedLoad>;
    fn commit(
        &self,
        target: SpaceDerivationTarget,
        model_fp: [u8; 16],
        vectors: Vec<EmbeddedMemory>,
        withdrawn: Vec<MemoryId>,
        deadline: Instant,
    ) -> PortFuture<'_, usize>;
}

type ProviderFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Arc<dyn Dispatcher>, EmbedError>> + 'a>>;

/// Selects the provider that embeds a space's memories: the embedder of the
/// space's namespace.
pub trait MemoryEmbedder {
    fn provider<'a>(
        &'a self,
        target: SpaceDerivationTarget,
        namespace_name: &'a str,
    ) -> ProviderFuture<'a>;
}

impl MemoryEmbedder for OpsContext {
    fn provider<'a>(
        &'a self,
        target: SpaceDerivationTarget,
        namespace_name: &'a str,
    ) -> ProviderFuture<'a> {
        Box::pin(async move {
            brain_ops::handlers::embed_credential::embedder_for(
                self,
                namespace_name,
                target.space().into(),
                brain_ops::handlers::embed_credential::EmbedUse::Write,
            )
            .await
            .map_err(|error| EmbedError::ProviderTransport {
                provider: "tenant credential resolver",
                detail: error.to_string(),
            })
        })
    }
}

/// What one turn did.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct MemoryVectorReport {
    spaces: usize,
    rounds: usize,
    calls: usize,
    splits: usize,
    batches: usize,
    embedded: usize,
    stored: usize,
    withdrawn: usize,
    drained: usize,
    backing_off: usize,
    queue_full: usize,
    embed_failures: usize,
    faults: usize,
}

impl MemoryVectorReport {
    pub fn stored(&self) -> usize {
        self.stored
    }

    /// Provider calls the turn made.
    pub fn calls(&self) -> usize {
        self.calls
    }

    fn log(&self) {
        if self.spaces == 0 && self.backing_off == 0 {
            return;
        }
        debug!(
            target: "brain_workers::space_memory_vectors",
            spaces = self.spaces,
            rounds = self.rounds,
            calls = self.calls,
            splits = self.splits,
            batches = self.batches,
            embedded = self.embedded,
            stored = self.stored,
            withdrawn = self.withdrawn,
            drained = self.drained,
            backing_off = self.backing_off,
            queue_full = self.queue_full,
            embed_failures = self.embed_failures,
            faults = self.faults,
            "memory vectors turn",
        );
    }
}

/// The provider identity calls are shared under: spaces of one namespace
/// whose provider embeds under one credential and one model.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ProviderKey {
    namespace: NamespaceId,
    credential: Option<[u8; 16]>,
    model: [u8; 16],
}

/// One space's memories in one round, and what became of each.
struct SpaceRound {
    target: SpaceDerivationTarget,
    /// `None` when the round has only withdrawals to settle.
    provider: Option<(ProviderKey, Arc<dyn Dispatcher>)>,
    identities: Vec<(MemoryId, Option<SubjectId>)>,
    vectors: Vec<Option<Box<[f32; VECTOR_DIM]>>>,
    withdrawn: Vec<MemoryId>,
    /// Whether any of its memories failed to embed this round.
    failed: bool,
}

/// How preparing one space's round ended.
enum Prepared {
    /// The queue was found empty.
    Drained,
    /// The owner or the provider selection failed; the space backs off.
    Stopped,
    Ready(SpaceRound, Vec<String>),
}

/// One provider call: texts of one provider key, each tagged with its space
/// (an index into the round's spaces) and its position in that space.
struct ProviderCall {
    provider: Arc<dyn Dispatcher>,
    members: Vec<(usize, usize)>,
    texts: Vec<String>,
}

impl ProviderCall {
    fn split(mut self) -> (Self, Self) {
        let half = self.members.len() / 2;
        let members = self.members.split_off(half);
        let texts = self.texts.split_off(half);
        let rest = Self {
            provider: Arc::clone(&self.provider),
            members,
            texts,
        };
        (self, rest)
    }
}

enum CallOutcome {
    Embedded(Vec<[f32; VECTOR_DIM]>),
    Failed(EmbedError),
    Stopped,
}

/// Pack the round's texts into provider calls: one provider key per call, at
/// most [`MEMORY_VECTOR_CALL_TEXTS`] texts and [`MEMORY_VECTOR_CALL_BYTES`]
/// bytes each, never empty.
fn pack(spaces: &[SpaceRound], texts: Vec<Vec<String>>) -> Vec<ProviderCall> {
    let mut order: Vec<usize> = (0..spaces.len())
        .filter(|&index| spaces[index].provider.is_some())
        .collect();
    order.sort_by_key(|&index| spaces[index].provider.as_ref().map(|(key, _)| *key));
    let mut texts: Vec<Option<Vec<String>>> = texts.into_iter().map(Some).collect();
    let mut calls = Vec::new();
    let mut open: Option<(ProviderKey, ProviderCall, usize)> = None;
    for index in order {
        let Some((key, provider)) = spaces[index].provider.as_ref() else {
            continue;
        };
        let Some(space_texts) = texts[index].take() else {
            continue;
        };
        for (position, text) in space_texts.into_iter().enumerate() {
            let fits = open.as_ref().is_some_and(|(open_key, call, bytes)| {
                open_key == key
                    && call.texts.len() < MEMORY_VECTOR_CALL_TEXTS
                    && bytes.saturating_add(text.len()) <= MEMORY_VECTOR_CALL_BYTES
            });
            if !fits {
                if let Some((_, call, _)) = open.take() {
                    calls.push(call);
                }
                open = Some((
                    *key,
                    ProviderCall {
                        provider: Arc::clone(provider),
                        members: Vec::with_capacity(MEMORY_VECTOR_CALL_TEXTS),
                        texts: Vec::with_capacity(MEMORY_VECTOR_CALL_TEXTS),
                    },
                    0,
                ));
            }
            if let Some((_, call, bytes)) = open.as_mut() {
                *bytes = bytes.saturating_add(text.len());
                call.members.push((index, position));
                call.texts.push(text);
            }
        }
    }
    if let Some((_, call, _)) = open {
        calls.push(call);
    }
    calls
}

/// Embed `texts` as passages in one pass, off the reactor when the provider
/// occupies its calling thread.
async fn embed_texts(
    provider: &Arc<dyn Dispatcher>,
    texts: &[String],
) -> Result<Vec<[f32; VECTOR_DIM]>, EmbedError> {
    if provider.occupies_calling_thread() {
        return brain_ops::embedding::embed_batch_reactor_safe(provider, texts.to_vec()).await;
    }
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    provider.embed_batch(&refs).await
}

pub struct MemoryVectorTask {
    port: Rc<dyn SpaceMemoryVectorPort>,
    embedder: Rc<dyn MemoryEmbedder>,
    permits: Rc<Semaphore>,
    backoff: RefCell<SpaceBackoff>,
}

impl MemoryVectorTask {
    /// `permits` bounds how many provider calls run at once.
    pub fn new(
        port: Rc<dyn SpaceMemoryVectorPort>,
        embedder: Rc<dyn MemoryEmbedder>,
        permits: NonZeroUsize,
    ) -> Self {
        Self {
            port,
            embedder,
            permits: Rc::new(Semaphore::new(permits.get() as u64)),
            backoff: RefCell::new(SpaceBackoff::default()),
        }
    }

    /// Run turns until `stop` fires: each wake, or the idle timer, runs one.
    pub async fn run(self, stop: flume::Receiver<()>, wake: flume::Receiver<()>) {
        let stop = stop.recv_async().shared();
        loop {
            let now = now_unix_nanos();
            let idle = Duration::from_millis(MEMORY_VECTOR_IDLE_MS);
            let delay = self
                .backoff
                .borrow()
                .next_due(now)
                .map_or(idle, |due| Duration::from_nanos(due - now).min(idle));
            let wake_or_timer = async {
                if wake.is_disconnected() {
                    glommio::timer::sleep(delay).await;
                } else {
                    or(glommio::timer::sleep(delay), async {
                        if wake.recv_async().await.is_err() {
                            glommio::timer::sleep(delay).await;
                        }
                    })
                    .await;
                }
            };
            if or(stop.clone().map(|_| true), wake_or_timer.map(|()| false)).await {
                break;
            }
            let report = RefCell::new(MemoryVectorReport::default());
            self.turn(&stop, &report).await;
            report.into_inner().log();
        }
    }

    /// One turn: drain every listed space that is due, round by round.
    pub async fn turn(
        &self,
        stop: &(impl Future<Output = Result<(), flume::RecvError>> + Clone),
        report: &RefCell<MemoryVectorReport>,
    ) {
        const TARGETS: NonZeroUsize = NonZeroUsize::new(MEMORY_VECTOR_TARGETS_PER_TURN).unwrap();
        if !self.backoff.borrow().phase_due(now_unix_nanos()) {
            return;
        }
        let deadline = Instant::now() + Duration::from_millis(MEMORY_VECTOR_TURN_MS);
        let targets = match self.port.pending_spaces(TARGETS).await {
            Ok(targets) => targets,
            Err(error) => {
                self.port_error(None, error, report);
                return;
            }
        };
        let mut active = Vec::with_capacity(targets.len().min(TARGETS.get()));
        for target in targets.into_iter().take(TARGETS.get()) {
            if self.backoff.borrow().space_due(target, now_unix_nanos()) {
                active.push(target);
            } else {
                report.borrow_mut().backing_off += 1;
            }
        }
        report.borrow_mut().spaces = active.len();
        for _ in 0..MEMORY_VECTOR_ROUNDS_PER_TURN {
            if active.is_empty()
                || Instant::now() >= deadline
                || stop.clone().now_or_never().is_some()
            {
                return;
            }
            active = self.round(active, deadline, stop, report).await;
        }
    }

    /// One round over `active`: load, embed in shared calls, commit per
    /// space. Answers the spaces that committed and may hold more.
    async fn round(
        &self,
        active: Vec<SpaceDerivationTarget>,
        deadline: Instant,
        stop: &(impl Future<Output = Result<(), flume::RecvError>> + Clone),
        report: &RefCell<MemoryVectorReport>,
    ) -> Vec<SpaceDerivationTarget> {
        report.borrow_mut().rounds += 1;
        let mut prepared: FuturesUnordered<_> = active
            .into_iter()
            .map(|target| self.prepare(target, deadline, report))
            .collect();
        let mut spaces = Vec::new();
        let mut texts = Vec::new();
        while let Some(outcome) = prepared.next().await {
            if let Prepared::Ready(space, space_texts) = outcome {
                spaces.push(space);
                texts.push(space_texts);
            }
        }
        drop(prepared);
        if !self
            .embed_round(&mut spaces, texts, deadline, stop, report)
            .await
        {
            return Vec::new();
        }
        let mut commits: FuturesUnordered<_> = spaces
            .into_iter()
            .map(|space| self.commit(space, deadline, report))
            .collect();
        let mut next = Vec::new();
        while let Some(continues) = commits.next().await {
            next.extend(continues);
        }
        next
    }

    /// Load the space's next memories and select their provider.
    async fn prepare(
        &self,
        target: SpaceDerivationTarget,
        deadline: Instant,
        report: &RefCell<MemoryVectorReport>,
    ) -> Prepared {
        const LIMIT: NonZeroUsize = NonZeroUsize::new(MEMORY_VECTORS_PER_LOAD).unwrap();
        let load = match self.port.load(target, LIMIT, deadline).await {
            Ok(load) => load,
            Err(error) => {
                self.port_error(Some(target), error, report);
                return Prepared::Stopped;
            }
        };
        if load.is_empty() {
            report.borrow_mut().drained += 1;
            self.backoff.borrow_mut().forget(target);
            return Prepared::Drained;
        }
        let MemoryEmbedLoad {
            namespace_name,
            jobs,
            withdrawn,
        } = load;
        let provider = if jobs.is_empty() {
            None
        } else {
            match self.embedder.provider(target, &namespace_name).await {
                Ok(provider) => {
                    let key = ProviderKey {
                        namespace: target.namespace(),
                        credential: provider.credential_identity(),
                        model: provider.fingerprint(),
                    };
                    Some((key, provider))
                }
                Err(error) => {
                    self.embed_error(target, &error, report);
                    return Prepared::Stopped;
                }
            }
        };
        let mut identities = Vec::with_capacity(jobs.len());
        let texts: Vec<String> = jobs
            .into_iter()
            .map(|job| {
                identities.push((job.memory, job.sealed_under));
                job.text
            })
            .collect();
        let vectors = (0..identities.len()).map(|_| None).collect();
        Prepared::Ready(
            SpaceRound {
                target,
                provider,
                identities,
                vectors,
                withdrawn,
                failed: false,
            },
            texts,
        )
    }

    /// Embed every space's texts in shared provider calls and route each
    /// vector back to its space. Answers `false` when `stop` fired.
    async fn embed_round(
        &self,
        spaces: &mut [SpaceRound],
        texts: Vec<Vec<String>>,
        deadline: Instant,
        stop: &(impl Future<Output = Result<(), flume::RecvError>> + Clone),
        report: &RefCell<MemoryVectorReport>,
    ) -> bool {
        let mut calls: FuturesUnordered<_> = pack(spaces, texts)
            .into_iter()
            .map(|call| self.call(call, deadline, stop.clone(), report))
            .collect();
        while let Some((call, outcome)) = calls.next().await {
            match outcome {
                CallOutcome::Stopped => return false,
                CallOutcome::Embedded(vectors) => {
                    report.borrow_mut().embedded += vectors.len();
                    for (&(space, position), vector) in call.members.iter().zip(vectors) {
                        spaces[space].vectors[position] = Some(Box::new(vector));
                    }
                }
                CallOutcome::Failed(error) if error.is_permanent() && call.members.len() > 1 => {
                    report.borrow_mut().splits += 1;
                    let (head, tail) = call.split();
                    calls.push(self.call(head, deadline, stop.clone(), report));
                    calls.push(self.call(tail, deadline, stop.clone(), report));
                }
                CallOutcome::Failed(error) => {
                    for &(space, _) in &call.members {
                        let space = &mut spaces[space];
                        if !space.failed {
                            space.failed = true;
                            self.embed_error(space.target, &error, report);
                        }
                    }
                }
            }
        }
        true
    }

    /// Run one provider call under a permit, cut at `deadline` or `stop`.
    async fn call(
        &self,
        call: ProviderCall,
        deadline: Instant,
        stop: impl Future<Output = Result<(), flume::RecvError>> + Clone,
        report: &RefCell<MemoryVectorReport>,
    ) -> (ProviderCall, CallOutcome) {
        let Some(permit) = or(
            stop.clone().map(|_| None),
            self.permits.acquire_permit(1).map(Some),
        )
        .await
        else {
            return (call, CallOutcome::Stopped);
        };
        let _permit = permit.expect("memory vector semaphore stays open");
        report.borrow_mut().calls += 1;
        let expected = call.texts.len();
        let remaining = deadline.saturating_duration_since(Instant::now());
        let outcome = {
            let embed = embed_texts(&call.provider, &call.texts).map(|result| match result {
                Ok(vectors) if vectors.len() == expected => CallOutcome::Embedded(vectors),
                Ok(vectors) => CallOutcome::Failed(EmbedError::ProviderRowCountMismatch {
                    provider: "memory-vectors",
                    expected,
                    got: vectors.len(),
                }),
                Err(error) => CallOutcome::Failed(error),
            });
            let timed = or(embed, async {
                glommio::timer::sleep(remaining).await;
                CallOutcome::Failed(EmbedError::ProviderTimeout {
                    provider: "memory-vectors",
                })
            });
            or(stop.map(|_| CallOutcome::Stopped), timed).await
        };
        (call, outcome)
    }

    /// Commit the space's embedded memories and withdrawals as one record.
    /// Answers the space when it may hold more.
    async fn commit(
        &self,
        space: SpaceRound,
        deadline: Instant,
        report: &RefCell<MemoryVectorReport>,
    ) -> Option<SpaceDerivationTarget> {
        let SpaceRound {
            target,
            provider,
            identities,
            vectors,
            withdrawn,
            failed,
        } = space;
        let model_fp = provider.map_or([0; 16], |(key, _)| key.model);
        let vectors: Vec<EmbeddedMemory> = identities
            .into_iter()
            .zip(vectors)
            .filter_map(|((memory, sealed_under), vector)| {
                vector.map(|vector| EmbeddedMemory::new(memory, sealed_under, vector))
            })
            .collect();
        if vectors.is_empty() && withdrawn.is_empty() {
            return None;
        }
        let withdrawn_count = withdrawn.len();
        report.borrow_mut().batches += 1;
        match self
            .port
            .commit(target, model_fp, vectors, withdrawn, deadline)
            .await
        {
            Ok(stored) => {
                let mut report = report.borrow_mut();
                report.stored += stored;
                report.withdrawn += withdrawn_count;
                (!failed).then_some(target)
            }
            Err(error) => {
                self.port_error(Some(target), error, report);
                None
            }
        }
    }

    fn port_error(
        &self,
        target: Option<SpaceDerivationTarget>,
        error: SpaceDerivationPortError,
        report: &RefCell<MemoryVectorReport>,
    ) {
        let now = now_unix_nanos();
        let mut backoff = self.backoff.borrow_mut();
        match (error, target) {
            (SpaceDerivationPortError::SpaceGone, Some(target)) => backoff.forget(target),
            (SpaceDerivationPortError::QueueFull { retry_after_ms }, Some(target)) => {
                backoff.queue_full(target, now, retry_after_ms);
                report.borrow_mut().queue_full += 1;
            }
            (SpaceDerivationPortError::QueueFull { retry_after_ms }, None) => {
                backoff.defer_phase(now, retry_after_ms);
                report.borrow_mut().queue_full += 1;
            }
            (error, Some(target)) => {
                let retry_after_ms = backoff.fault(target, now);
                report.borrow_mut().faults += 1;
                warn!(
                    target: "brain_workers::space_memory_vectors",
                    namespace = target.namespace().raw(),
                    space = %target.space().0,
                    %error,
                    retry_after_ms,
                    "memory vector step failed; the memories stay queued",
                );
            }
            (error, None) => {
                backoff.defer_phase(now, FAULT_BACKOFF_BASE_MS);
                report.borrow_mut().faults += 1;
                warn!(
                    target: "brain_workers::space_memory_vectors",
                    %error,
                    "listing spaces with queued memory vectors failed",
                );
            }
        }
    }

    fn embed_error(
        &self,
        target: SpaceDerivationTarget,
        error: &EmbedError,
        report: &RefCell<MemoryVectorReport>,
    ) {
        let now = now_unix_nanos();
        let permanent = error.is_permanent();
        let retry_after_ms = if permanent || error.is_final_gate_refusal() {
            self.backoff
                .borrow_mut()
                .hold(target, now, FAULT_BACKOFF_MAX_MS)
        } else {
            self.backoff.borrow_mut().fault(target, now)
        };
        report.borrow_mut().embed_failures += 1;
        if error.is_gate_refusal() {
            debug!(
                target: "brain_workers::space_memory_vectors",
                namespace = target.namespace().raw(),
                space = %target.space().0,
                %error,
                retry_after_ms,
                "memory embedding held by the embedder gate; the memories stay queued",
            );
            return;
        }
        warn!(
            target: "brain_workers::space_memory_vectors",
            namespace = target.namespace().raw(),
            space = %target.space().0,
            %error,
            permanent,
            retry_after_ms,
            "memory embedding failed; the memories stay queued and unreachable by meaning",
        );
    }
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
        })
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Mutex;

    use brain_core::SpaceId;

    use super::*;

    /// Embeds `memory <n>` as a vector whose first component is `n`, and
    /// refuses as a client error any batch holding a text marked `refused`.
    #[derive(Default)]
    struct StubProvider {
        batches: Mutex<Vec<Vec<String>>>,
    }

    impl StubProvider {
        fn calls(&self) -> usize {
            self.batches.lock().unwrap().len()
        }

        fn batch_sizes(&self) -> Vec<usize> {
            self.batches.lock().unwrap().iter().map(Vec::len).collect()
        }

        fn batch_bytes(&self) -> Vec<usize> {
            self.batches
                .lock()
                .unwrap()
                .iter()
                .map(|batch| batch.iter().map(String::len).sum())
                .collect()
        }
    }

    impl Dispatcher for StubProvider {
        fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move { unreachable!("memory vectors embed in batches") })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            self.batches
                .lock()
                .unwrap()
                .push(texts.iter().map(|text| (*text).to_owned()).collect());
            Box::pin(async move {
                if texts.iter().any(|text| text.ends_with("refused")) {
                    return Err(EmbedError::ProviderError {
                        provider: "stub",
                        status: 400,
                        message: "input refused".into(),
                    });
                }
                Ok(texts
                    .iter()
                    .map(|text| {
                        let mut vector = [0.0_f32; VECTOR_DIM];
                        vector[0] = memory_number(text) as f32;
                        vector
                    })
                    .collect())
            })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn occupies_calling_thread(&self) -> bool {
            false
        }

        fn fingerprint(&self) -> [u8; 16] {
            [7; 16]
        }
    }

    fn memory_number(text: &str) -> u64 {
        text.split_whitespace()
            .nth(1)
            .and_then(|number| number.parse().ok())
            .expect("stub texts read `memory <n> ...`")
    }

    struct StubEmbedder {
        provider: Arc<StubProvider>,
    }

    impl MemoryEmbedder for StubEmbedder {
        fn provider<'a>(
            &'a self,
            _target: SpaceDerivationTarget,
            _namespace_name: &'a str,
        ) -> ProviderFuture<'a> {
            let provider: Arc<dyn Dispatcher> = self.provider.clone();
            Box::pin(async move { Ok(provider) })
        }
    }

    /// Spaces' embedding queues; a commit removes what it settled.
    #[derive(Default)]
    struct StubOwner {
        queues: RefCell<BTreeMap<SpaceDerivationTarget, Vec<(MemoryId, String)>>>,
        stored: RefCell<BTreeMap<SpaceDerivationTarget, Vec<(MemoryId, f32)>>>,
    }

    impl SpaceMemoryVectorPort for StubOwner {
        fn pending_spaces(
            &self,
            limit: NonZeroUsize,
        ) -> PortFuture<'_, Vec<SpaceDerivationTarget>> {
            let targets = self
                .queues
                .borrow()
                .keys()
                .copied()
                .take(limit.get())
                .collect();
            Box::pin(async move { Ok(targets) })
        }

        fn load(
            &self,
            target: SpaceDerivationTarget,
            limit: NonZeroUsize,
            _deadline: Instant,
        ) -> PortFuture<'_, MemoryEmbedLoad> {
            let jobs = self
                .queues
                .borrow()
                .get(&target)
                .map(|queue| {
                    queue
                        .iter()
                        .take(limit.get())
                        .map(|(memory, text)| MemoryEmbedJob::new(*memory, text.clone(), None))
                        .collect()
                })
                .unwrap_or_default();
            Box::pin(async move { Ok(MemoryEmbedLoad::new(Arc::from("ns"), jobs, Vec::new())) })
        }

        fn commit(
            &self,
            target: SpaceDerivationTarget,
            _model_fp: [u8; 16],
            vectors: Vec<EmbeddedMemory>,
            _withdrawn: Vec<MemoryId>,
            _deadline: Instant,
        ) -> PortFuture<'_, usize> {
            let settled: BTreeSet<MemoryId> = vectors.iter().map(EmbeddedMemory::memory).collect();
            if let Some(queue) = self.queues.borrow_mut().get_mut(&target) {
                queue.retain(|(memory, _)| !settled.contains(memory));
            }
            let count = vectors.len();
            self.stored.borrow_mut().entry(target).or_default().extend(
                vectors
                    .iter()
                    .map(|vector| (vector.memory(), vector.vector()[0])),
            );
            Box::pin(async move { Ok(count) })
        }
    }

    fn target(space: u8) -> SpaceDerivationTarget {
        SpaceDerivationTarget::new(NamespaceId(1), SpaceId::from([space; 16]))
    }

    /// `per_space` memories in each of `spaces` spaces, numbered so every
    /// memory's number is unique; `text` decorates each text.
    fn owner_with(spaces: u8, per_space: u64, text: impl Fn(u64) -> String) -> Rc<StubOwner> {
        let owner = StubOwner::default();
        for space in 0..spaces {
            let queue = (0..per_space)
                .map(|n| {
                    let number = u64::from(space) * 1_000 + n;
                    (MemoryId::pack(1, number, 1), text(number))
                })
                .collect();
            owner.queues.borrow_mut().insert(target(space), queue);
        }
        Rc::new(owner)
    }

    /// Run `turns` turns of a task over `owner` and `provider`.
    async fn drain(owner: Rc<StubOwner>, provider: Arc<StubProvider>, turns: usize) {
        let task = MemoryVectorTask::new(
            owner.clone(),
            Rc::new(StubEmbedder { provider }),
            NonZeroUsize::new(4).unwrap(),
        );
        let (_stop_tx, stop_rx) = flume::bounded::<()>(1);
        let stop = stop_rx.recv_async().shared();
        for _ in 0..turns {
            let report = RefCell::new(MemoryVectorReport::default());
            task.turn(&stop, &report).await;
        }
    }

    fn assert_each_memory_got_its_own_vector(owner: &StubOwner) {
        for stored in owner.stored.borrow().values() {
            for (memory, first) in stored {
                assert_eq!(
                    *first,
                    memory.slot() as f32,
                    "memory {} got another vector",
                    memory.slot()
                );
            }
        }
    }

    #[test]
    fn memories_of_several_spaces_share_one_provider_call_and_each_gets_its_own_vector() {
        brain_ops::test_support::run_in_glommio(|| async {
            let owner = owner_with(3, 5, |n| format!("memory {n}"));
            let provider = Arc::new(StubProvider::default());
            drain(owner.clone(), provider.clone(), 1).await;

            assert_eq!(
                provider.calls(),
                1,
                "three spaces' 15 memories fit one call"
            );
            assert_eq!(provider.batch_sizes(), vec![15]);
            for space in 0..3 {
                let stored = owner.stored.borrow();
                let stored = &stored[&target(space)];
                assert_eq!(stored.len(), 5, "space {space} commits its own memories");
                assert!(stored
                    .iter()
                    .all(|(memory, _)| memory.slot() / 1_000 == u64::from(space)));
            }
            assert_each_memory_got_its_own_vector(&owner);
            assert!(owner.queues.borrow().values().all(Vec::is_empty));
        });
    }

    #[test]
    fn a_refused_memory_fails_alone_and_every_other_space_commits() {
        brain_ops::test_support::run_in_glommio(|| async {
            let refused = 1_003;
            let owner = owner_with(3, 8, |n| {
                if n == refused {
                    format!("memory {n} refused")
                } else {
                    format!("memory {n}")
                }
            });
            let provider = Arc::new(StubProvider::default());
            drain(owner.clone(), provider.clone(), 1).await;

            for space in [0, 2] {
                assert_eq!(owner.stored.borrow()[&target(space)].len(), 8);
                assert!(owner.queues.borrow()[&target(space)].is_empty());
            }
            assert_eq!(
                owner.stored.borrow()[&target(1)].len(),
                7,
                "the refused memory's own space keeps its other memories"
            );
            let left: Vec<u64> = owner.queues.borrow()[&target(1)]
                .iter()
                .map(|(memory, _)| memory.slot())
                .collect();
            assert_eq!(left, vec![refused], "only the refused memory stays queued");
            assert_each_memory_got_its_own_vector(&owner);
            // One shared call, then halving down to the refused memory:
            // 24 → 12 → 6 → 3 → 2 → 1 refused, each with a sibling.
            assert!(provider.calls() <= 1 + 2 * 5, "{} calls", provider.calls());
        });
    }

    #[test]
    fn a_provider_call_carries_at_most_the_text_and_byte_caps() {
        brain_ops::test_support::run_in_glommio(|| async {
            let owner = owner_with(3, 32, |n| format!("memory {n}"));
            let provider = Arc::new(StubProvider::default());
            drain(owner.clone(), provider.clone(), 1).await;
            assert_eq!(provider.batch_sizes(), vec![MEMORY_VECTOR_CALL_TEXTS; 3]);
            assert!(owner.queues.borrow().values().all(Vec::is_empty));

            let third = MEMORY_VECTOR_CALL_BYTES / 3;
            let owner = owner_with(2, 3, |n| {
                let mut text = format!("memory {n} ");
                text.push_str(&"x".repeat(third - text.len()));
                text
            });
            let provider = Arc::new(StubProvider::default());
            drain(owner.clone(), provider.clone(), 1).await;
            assert!(provider
                .batch_bytes()
                .iter()
                .all(|&bytes| bytes <= MEMORY_VECTOR_CALL_BYTES));
            assert_eq!(
                provider.batch_sizes(),
                vec![3, 3],
                "three thirds fill one call"
            );
            assert_each_memory_got_its_own_vector(&owner);

            let owner = owner_with(1, 2, |n| {
                let mut text = format!("memory {n} ");
                text.push_str(&"x".repeat(MEMORY_VECTOR_CALL_BYTES));
                text
            });
            let provider = Arc::new(StubProvider::default());
            drain(owner.clone(), provider.clone(), 1).await;
            assert_eq!(
                provider.batch_sizes(),
                vec![1, 1],
                "a text over the byte cap is embedded alone"
            );
            assert!(owner.queues.borrow().values().all(Vec::is_empty));
        });
    }

    #[test]
    fn ten_spaces_of_a_hundred_memories_fill_calls_across_spaces() {
        brain_ops::test_support::run_in_glommio(|| async {
            let owner = owner_with(10, 100, |n| format!("memory {n}"));
            let provider = Arc::new(StubProvider::default());
            drain(owner.clone(), provider.clone(), 1).await;
            assert!(owner.queues.borrow().values().all(Vec::is_empty));
            assert_each_memory_got_its_own_vector(&owner);
            // Per-space calls take ceil(100 / 32) = 4 calls each, 40 in all.
            // Across spaces: three rounds of ten full calls, then 40 texts
            // in two calls.
            assert_eq!(provider.calls(), 32, "sizes {:?}", provider.batch_sizes());
            assert!(provider
                .batch_sizes()
                .iter()
                .all(|&size| size <= MEMORY_VECTOR_CALL_TEXTS));
        });
    }
}
