//! One memory embedding task runs per shard on the scheduler's worker task
//! queue. It embeds acknowledged memories off the write path: an ENCODE is
//! acknowledged once its record is durable and its row applied, and its
//! memory waits in the generation's embedding queue for this task.
//!
//! Each turn lists the spaces whose memory-vector hint is set, and drains
//! each one in batches of at most [`MEMORY_VECTORS_PER_BATCH`] memories: one
//! provider call per batch, one owner commit per batch. Spaces drain
//! concurrently up to the task's permits; one space's batches run in order,
//! so a space never has two commits in flight. A failed embed commits
//! nothing: the memories stay queued and the space backs off.

use std::cell::RefCell;
use std::fmt;
use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::rc::Rc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use brain_core::{MemoryId, SubjectId, VECTOR_DIM};
use brain_embed::EmbedError;
use brain_ops::OpsContext;
use futures_lite::future::or;
use futures_util::{stream::FuturesUnordered, FutureExt, StreamExt};
use glommio::sync::Semaphore;
use tracing::{debug, warn};

use super::space_backoff::{SpaceBackoff, FAULT_BACKOFF_BASE_MS, FAULT_BACKOFF_MAX_MS};
use super::space_derivation::{PortFuture, SpaceDerivationPortError, SpaceDerivationTarget};

/// Memories one batch embeds in one provider call and commits as one record.
pub const MEMORY_VECTORS_PER_BATCH: usize = 32;
/// Spaces one turn lists.
pub const MEMORY_VECTOR_TARGETS_PER_TURN: usize = 16;
/// Batches one space runs per turn before the task lists spaces again.
pub const MEMORY_VECTOR_BATCHES_PER_SPACE: usize = 16;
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
    namespace_name: std::sync::Arc<str>,
    jobs: Vec<MemoryEmbedJob>,
    withdrawn: Vec<MemoryId>,
}

impl MemoryEmbedLoad {
    pub fn new(
        namespace_name: std::sync::Arc<str>,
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
/// - `commit` stores 1..=[`MEMORY_VECTORS_PER_BATCH`] vectors made by
///   `model_fp`, and settles `withdrawn` without a vector, as one record; it
///   answers how many vectors it stored. An error commits nothing.
pub trait SpaceMemoryVectorPort {
    fn pending_spaces(&self, limit: NonZeroUsize) -> PortFuture<'_, Vec<SpaceDerivationTarget>>;
    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, MemoryEmbedLoad>;
    fn commit(
        &self,
        target: SpaceDerivationTarget,
        model_fp: [u8; 16],
        vectors: Vec<EmbeddedMemory>,
        withdrawn: Vec<MemoryId>,
    ) -> PortFuture<'_, usize>;
}

/// The vectors of one embed call, in input order, and the model that made them.
pub struct EmbeddedTexts {
    model_fp: [u8; 16],
    vectors: Vec<[f32; VECTOR_DIM]>,
}

impl EmbeddedTexts {
    pub fn new(model_fp: [u8; 16], vectors: Vec<[f32; VECTOR_DIM]>) -> Self {
        Self { model_fp, vectors }
    }
}

type EmbedFuture<'a> = Pin<Box<dyn Future<Output = Result<EmbeddedTexts, EmbedError>> + 'a>>;

/// Embeds memory texts on the embedder of the space's namespace.
pub trait MemoryEmbedder {
    fn embed<'a>(
        &'a self,
        target: SpaceDerivationTarget,
        namespace_name: &'a str,
        texts: Vec<String>,
    ) -> EmbedFuture<'a>;
}

impl MemoryEmbedder for OpsContext {
    fn embed<'a>(
        &'a self,
        target: SpaceDerivationTarget,
        namespace_name: &'a str,
        texts: Vec<String>,
    ) -> EmbedFuture<'a> {
        Box::pin(async move {
            let embedder = brain_ops::handlers::embed_credential::embedder_for(
                self,
                namespace_name,
                target.space().into(),
                brain_ops::handlers::embed_credential::EmbedUse::Write,
            )
            .await
            .map_err(|error| EmbedError::ProviderTransport {
                provider: "tenant credential resolver",
                detail: error.to_string(),
            })?;
            let model_fp = embedder.fingerprint();
            let vectors = brain_ops::embedding::embed_batch_reactor_safe(&embedder, texts).await?;
            Ok(EmbeddedTexts { model_fp, vectors })
        })
    }
}

/// What one turn did.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct MemoryVectorReport {
    spaces: usize,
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

    fn log(&self) {
        if self.spaces == 0 && self.backing_off == 0 {
            return;
        }
        debug!(
            target: "brain_workers::space_memory_vectors",
            spaces = self.spaces,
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

/// How one space's batch ended.
enum BatchEnd {
    /// The queue was found empty.
    Drained,
    /// A batch committed; the queue may hold more.
    Committed,
    /// Shutdown, an embed failure or an owner refusal ended the turn.
    Stopped,
}

pub struct MemoryVectorTask {
    port: Rc<dyn SpaceMemoryVectorPort>,
    embedder: Rc<dyn MemoryEmbedder>,
    permits: Rc<Semaphore>,
    backoff: RefCell<SpaceBackoff>,
}

impl MemoryVectorTask {
    /// `permits` bounds how many spaces embed at once.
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

    /// One turn: drain every listed space that is due.
    pub async fn turn(
        &self,
        stop: &(impl Future<Output = Result<(), flume::RecvError>> + Clone),
        report: &RefCell<MemoryVectorReport>,
    ) {
        const TARGETS: NonZeroUsize = NonZeroUsize::new(MEMORY_VECTOR_TARGETS_PER_TURN).unwrap();
        if !self.backoff.borrow().phase_due(now_unix_nanos()) {
            return;
        }
        let targets = match self.port.pending_spaces(TARGETS).await {
            Ok(targets) => targets,
            Err(error) => {
                self.port_error(None, error, report);
                return;
            }
        };
        let mut spaces = FuturesUnordered::new();
        for target in targets.into_iter().take(TARGETS.get()) {
            if !self.backoff.borrow().space_due(target, now_unix_nanos()) {
                report.borrow_mut().backing_off += 1;
                continue;
            }
            spaces.push(self.drain(target, stop.clone(), report));
        }
        while spaces.next().await.is_some() {}
    }

    async fn drain(
        &self,
        target: SpaceDerivationTarget,
        stop: impl Future<Output = Result<(), flume::RecvError>> + Clone,
        report: &RefCell<MemoryVectorReport>,
    ) {
        let Some(permit) = or(
            stop.clone().map(|_| None),
            self.permits.acquire_permit(1).map(Some),
        )
        .await
        else {
            return;
        };
        let _permit = permit.expect("memory vector semaphore stays open");
        report.borrow_mut().spaces += 1;
        for _ in 0..MEMORY_VECTOR_BATCHES_PER_SPACE {
            match self.batch(target, stop.clone(), report).await {
                BatchEnd::Committed => continue,
                BatchEnd::Drained => {
                    report.borrow_mut().drained += 1;
                    self.backoff.borrow_mut().forget(target);
                    return;
                }
                BatchEnd::Stopped => return,
            }
        }
    }

    async fn batch(
        &self,
        target: SpaceDerivationTarget,
        stop: impl Future<Output = Result<(), flume::RecvError>> + Clone,
        report: &RefCell<MemoryVectorReport>,
    ) -> BatchEnd {
        const LIMIT: NonZeroUsize = NonZeroUsize::new(MEMORY_VECTORS_PER_BATCH).unwrap();
        if stop.clone().now_or_never().is_some() {
            return BatchEnd::Stopped;
        }
        let load = match self.port.load(target, LIMIT).await {
            Ok(load) => load,
            Err(error) => {
                self.port_error(Some(target), error, report);
                return BatchEnd::Stopped;
            }
        };
        if load.is_empty() {
            return BatchEnd::Drained;
        }
        let MemoryEmbedLoad {
            namespace_name,
            jobs,
            withdrawn,
        } = load;
        let (model_fp, vectors) = if jobs.is_empty() {
            ([0; 16], Vec::new())
        } else {
            let mut identities = Vec::with_capacity(jobs.len());
            let texts = jobs
                .into_iter()
                .map(|job| {
                    identities.push((job.memory, job.sealed_under));
                    job.text
                })
                .collect();
            let embed = self.embedder.embed(target, &namespace_name, texts);
            let Some(result) = or(stop.clone().map(|_| None), embed.map(Some)).await else {
                return BatchEnd::Stopped;
            };
            let embedded = match result {
                Ok(embedded) if embedded.vectors.len() == identities.len() => embedded,
                Ok(embedded) => {
                    self.embed_error(
                        target,
                        EmbedError::ProviderRowCountMismatch {
                            provider: "memory-vectors",
                            expected: identities.len(),
                            got: embedded.vectors.len(),
                        },
                        report,
                    );
                    return BatchEnd::Stopped;
                }
                Err(error) => {
                    self.embed_error(target, error, report);
                    return BatchEnd::Stopped;
                }
            };
            let vectors: Vec<_> = identities
                .into_iter()
                .zip(embedded.vectors)
                .map(|((memory, sealed_under), vector)| {
                    EmbeddedMemory::new(memory, sealed_under, Box::new(vector))
                })
                .collect();
            report.borrow_mut().embedded += vectors.len();
            (embedded.model_fp, vectors)
        };
        let withdrawn_count = withdrawn.len();
        report.borrow_mut().batches += 1;
        match self.port.commit(target, model_fp, vectors, withdrawn).await {
            Ok(stored) => {
                let mut report = report.borrow_mut();
                report.stored += stored;
                report.withdrawn += withdrawn_count;
                BatchEnd::Committed
            }
            Err(error) => {
                self.port_error(Some(target), error, report);
                BatchEnd::Stopped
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
        error: EmbedError,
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
