//! One statement embedding task runs per shard on the scheduler's worker task
//! queue. It embeds statements, and the classes their entities are tagged
//! with, off the acknowledgement path, owns its permit pool, and never awaits
//! the extractor. A batch's statement and class texts go to the provider in
//! one call.

use std::cell::RefCell;
use std::fmt;
use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use brain_core::{StatementId, SubjectId, VECTOR_DIM};
use brain_embed::EmbedError;
use brain_metadata::EmbeddedClassVector;
use brain_ops::OpsContext;
use futures_lite::future::or;
use futures_util::{stream::FuturesUnordered, FutureExt, StreamExt};
use glommio::sync::Semaphore;
use tracing::{debug, warn};

use super::space_backoff::{SpaceBackoff, FAULT_BACKOFF_BASE_MS, FAULT_BACKOFF_MAX_MS};
use super::space_derivation::{PortFuture, SpaceDerivationPortError, SpaceDerivationTarget};

pub const STATEMENT_VECTOR_TARGETS_PER_TURN: usize = 8;
pub const STATEMENT_VECTOR_WARMS_PER_TURN: usize = 2;
pub const STATEMENT_VECTOR_IDLE_MS: u64 = 1_000;

#[derive(Clone, PartialEq, Eq)]
pub struct StatementEmbedJob {
    id: StatementId,
    token: u64,
    text: String,
    sealed_under: Option<SubjectId>,
}

impl StatementEmbedJob {
    pub fn new(id: StatementId, token: u64, text: String, sealed_under: Option<SubjectId>) -> Self {
        Self {
            id,
            token,
            text,
            sealed_under,
        }
    }

    pub fn id(&self) -> StatementId {
        self.id
    }

    pub fn token(&self) -> u64 {
        self.token
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn sealed_under(&self) -> Option<SubjectId> {
        self.sealed_under
    }
}

impl fmt::Debug for StatementEmbedJob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StatementEmbedJob")
            .field("id", &self.id)
            .field("token", &self.token)
            .field("text_len", &self.text.len())
            .field("sealed_under", &self.sealed_under)
            .finish()
    }
}

#[derive(Clone, Debug)]
pub struct StatementEmbedLoad {
    namespace_name: Arc<str>,
    jobs: Vec<StatementEmbedJob>,
    withdrawn: Vec<(StatementId, u64)>,
    classes: Vec<Box<str>>,
}

impl StatementEmbedLoad {
    pub fn new(
        namespace_name: Arc<str>,
        jobs: Vec<StatementEmbedJob>,
        withdrawn: Vec<(StatementId, u64)>,
    ) -> Self {
        Self {
            namespace_name,
            jobs,
            withdrawn,
            classes: Vec::new(),
        }
    }

    /// This load with the queued class texts to embed beside its statements.
    pub fn with_classes(self, classes: Vec<Box<str>>) -> Self {
        Self { classes, ..self }
    }

    pub fn namespace_name(&self) -> &str {
        &self.namespace_name
    }

    pub fn jobs(&self) -> &[StatementEmbedJob] {
        &self.jobs
    }

    pub fn withdrawn(&self) -> &[(StatementId, u64)] {
        &self.withdrawn
    }

    pub fn classes(&self) -> &[Box<str>] {
        &self.classes
    }

    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty() && self.withdrawn.is_empty() && self.classes.is_empty()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EmbeddedStatement {
    id: StatementId,
    token: u64,
    sealed_under: Option<SubjectId>,
    vector: Box<[f32; VECTOR_DIM]>,
}

impl EmbeddedStatement {
    pub fn new(
        id: StatementId,
        token: u64,
        sealed_under: Option<SubjectId>,
        vector: Box<[f32; VECTOR_DIM]>,
    ) -> Self {
        Self {
            id,
            token,
            sealed_under,
            vector,
        }
    }

    pub fn id(&self) -> StatementId {
        self.id
    }

    pub fn token(&self) -> u64 {
        self.token
    }

    pub fn sealed_under(&self) -> Option<SubjectId> {
        self.sealed_under
    }

    pub fn vector(&self) -> &[f32; VECTOR_DIM] {
        &self.vector
    }
}

pub trait SpaceStatementVectorPort {
    /// Lists up to `limit` spaces with pending statement vector work.
    fn pending_spaces(&self, limit: NonZeroUsize) -> PortFuture<'_, Vec<SpaceDerivationTarget>>;

    /// Loads up to `limit` queued rows. An empty load means the queue was
    /// empty and the owner cleared its hint.
    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, StatementEmbedLoad>;

    /// Commits one batch and returns the number of vectors stored. A batch
    /// containing only `withdrawn` settles those rows without a provider call.
    fn commit(
        &self,
        target: SpaceDerivationTarget,
        model_fp: [u8; 16],
        vectors: Vec<EmbeddedStatement>,
        withdrawn: Vec<(StatementId, u64)>,
    ) -> PortFuture<'_, usize>;

    /// Stores class vectors for classes still queued in the target and
    /// returns the number stored.
    fn commit_classes(
        &self,
        target: SpaceDerivationTarget,
        model_fp: [u8; 16],
        classes: Vec<EmbeddedClassVector>,
    ) -> PortFuture<'_, usize>;

    /// Lists up to `limit` spaces that need their resident vectors warmed.
    fn warm_requests(&self, limit: NonZeroUsize) -> Vec<SpaceDerivationTarget>;

    /// Warms the space's resident statement vectors.
    fn warm(&self, target: SpaceDerivationTarget) -> PortFuture<'_, ()>;
}

struct EmbeddedTexts {
    model_fp: [u8; 16],
    vectors: Vec<[f32; VECTOR_DIM]>,
}

type EmbedFuture<'a> = Pin<Box<dyn Future<Output = Result<EmbeddedTexts, EmbedError>> + 'a>>;

trait StatementEmbedder {
    fn embed<'a>(
        &'a self,
        target: SpaceDerivationTarget,
        namespace_name: &'a str,
        texts: Vec<String>,
    ) -> EmbedFuture<'a>;
}

impl StatementEmbedder for OpsContext {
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
                brain_ops::handlers::embed_credential::EmbedUse::Read,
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

#[derive(Debug, Default, PartialEq, Eq)]
struct StatementVectorReport {
    spaces: usize,
    batches: usize,
    provider_calls: usize,
    embedded: usize,
    stored: usize,
    classes_stored: usize,
    withdrawn: usize,
    warmed: usize,
    drained: usize,
    backing_off: usize,
    queue_full: usize,
    embed_failures: usize,
    faults: usize,
}

impl StatementVectorReport {
    fn log(&self) {
        debug!(
            spaces = self.spaces,
            batches = self.batches,
            provider_calls = self.provider_calls,
            embedded = self.embedded,
            stored = self.stored,
            classes_stored = self.classes_stored,
            withdrawn = self.withdrawn,
            warmed = self.warmed,
            drained = self.drained,
            backing_off = self.backing_off,
            queue_full = self.queue_full,
            embed_failures = self.embed_failures,
            faults = self.faults,
            "statement vectors turn",
        );
    }
}

pub struct StatementVectorTask {
    port: Rc<dyn SpaceStatementVectorPort>,
    ops: Rc<OpsContext>,
    batch_size: NonZeroUsize,
    permits: Rc<Semaphore>,
    backoff: RefCell<SpaceBackoff>,
}

impl StatementVectorTask {
    pub fn new(
        port: Rc<dyn SpaceStatementVectorPort>,
        ops: Rc<OpsContext>,
        batch_size: NonZeroUsize,
        permits: NonZeroUsize,
    ) -> Self {
        Self {
            port,
            ops,
            batch_size,
            permits: Rc::new(Semaphore::new(permits.get() as u64)),
            backoff: RefCell::new(SpaceBackoff::default()),
        }
    }

    pub async fn run(self, stop: flume::Receiver<()>, wake: flume::Receiver<()>) {
        // A single receive broadcasts shutdown to every batch in the turn.
        let stop = stop.recv_async().shared();
        loop {
            let now = now_unix_nanos();
            let idle = Duration::from_millis(STATEMENT_VECTOR_IDLE_MS);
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
            let report = RefCell::new(StatementVectorReport::default());
            self.turn(&stop, &report).await;
            report.into_inner().log();
        }
    }

    async fn turn(
        &self,
        stop: &(impl Future<Output = Result<(), flume::RecvError>> + Clone),
        report: &RefCell<StatementVectorReport>,
    ) {
        if !self.backoff.borrow().phase_due(now_unix_nanos()) {
            return;
        }
        const WARMS: NonZeroUsize = NonZeroUsize::new(STATEMENT_VECTOR_WARMS_PER_TURN).unwrap();
        const TARGETS: NonZeroUsize = NonZeroUsize::new(STATEMENT_VECTOR_TARGETS_PER_TURN).unwrap();
        for target in self.port.warm_requests(WARMS).into_iter().take(WARMS.get()) {
            if stop.clone().now_or_never().is_some() {
                return;
            }
            if self.space_due(target, report) {
                match self.port.warm(target).await {
                    Ok(()) => report.borrow_mut().warmed += 1,
                    Err(error) => self.port_error(Some(target), error, report),
                }
            }
        }
        if stop.clone().now_or_never().is_some() {
            return;
        }
        let targets = match self.port.pending_spaces(TARGETS).await {
            Ok(targets) => targets,
            Err(error) => {
                self.port_error(None, error, report);
                return;
            }
        };
        let mut batches = FuturesUnordered::new();
        for target in targets.into_iter().take(TARGETS.get()) {
            if stop.clone().now_or_never().is_some() {
                break;
            }
            if self.space_due(target, report) {
                batches.push(self.batch(target, stop.clone(), report));
            }
        }
        while batches.next().await.is_some() {}
    }

    fn space_due(
        &self,
        target: SpaceDerivationTarget,
        report: &RefCell<StatementVectorReport>,
    ) -> bool {
        let due = self.backoff.borrow().space_due(target, now_unix_nanos());
        if !due {
            report.borrow_mut().backing_off += 1;
        }
        due
    }

    async fn batch(
        &self,
        target: SpaceDerivationTarget,
        stop: impl Future<Output = Result<(), flume::RecvError>> + Clone,
        report: &RefCell<StatementVectorReport>,
    ) {
        let Some(permit) = or(
            stop.clone().map(|_| None),
            self.permits.acquire_permit(1).map(Some),
        )
        .await
        else {
            return;
        };
        let _permit = permit.expect("statement vector semaphore stays open");
        report.borrow_mut().spaces += 1;
        let load = match self.port.load(target, self.batch_size).await {
            Ok(load) => load,
            Err(error) => {
                self.port_error(Some(target), error, report);
                return;
            }
        };
        if load.is_empty() {
            report.borrow_mut().drained += 1;
            self.backoff.borrow_mut().forget(target);
            return;
        }
        let StatementEmbedLoad {
            namespace_name,
            jobs,
            withdrawn,
            classes,
        } = load;
        let (model_fp, vectors, class_vectors) = if jobs.is_empty() && classes.is_empty() {
            ([0; 16], Vec::new(), Vec::new())
        } else {
            let mut identities = Vec::with_capacity(jobs.len());
            let mut texts = Vec::with_capacity(jobs.len() + classes.len());
            for job in jobs {
                identities.push((job.id, job.token, job.sealed_under));
                texts.push(job.text);
            }
            texts.extend(classes.iter().map(|class| class.to_string()));
            let expected = texts.len();
            let embed = async {
                report.borrow_mut().provider_calls += 1;
                self.ops.embed(target, &namespace_name, texts).await
            };
            let Some(result) = or(stop.clone().map(|_| None), embed.map(Some)).await else {
                return;
            };
            let embedded = match result {
                Ok(embedded) if embedded.vectors.len() == expected => embedded,
                Ok(embedded) => {
                    self.embed_error(
                        target,
                        EmbedError::ProviderRowCountMismatch {
                            provider: "statement-vectors",
                            expected,
                            got: embedded.vectors.len(),
                        },
                        report,
                    );
                    return;
                }
                Err(error) => {
                    self.embed_error(target, error, report);
                    return;
                }
            };
            let mut lanes = embedded.vectors.into_iter();
            let vectors: Vec<_> = identities
                .into_iter()
                .zip(lanes.by_ref())
                .map(|((id, token, sealed_under), vector)| {
                    EmbeddedStatement::new(id, token, sealed_under, Box::new(vector))
                })
                .collect();
            let class_vectors: Vec<_> = classes
                .into_iter()
                .zip(lanes)
                .map(|(class, vector)| EmbeddedClassVector::new(class, Box::new(vector)))
                .collect();
            report.borrow_mut().embedded += vectors.len() + class_vectors.len();
            (embedded.model_fp, vectors, class_vectors)
        };
        if stop.clone().now_or_never().is_some() {
            return;
        }
        if !vectors.is_empty() || !withdrawn.is_empty() {
            let withdrawn_count = withdrawn.len();
            report.borrow_mut().batches += 1;
            match self.port.commit(target, model_fp, vectors, withdrawn).await {
                Ok(stored) => {
                    let mut report = report.borrow_mut();
                    report.stored += stored;
                    report.withdrawn += withdrawn_count;
                }
                Err(error) => {
                    self.port_error(Some(target), error, report);
                    return;
                }
            }
        }
        if !class_vectors.is_empty() {
            if stop.now_or_never().is_some() {
                return;
            }
            match self
                .port
                .commit_classes(target, model_fp, class_vectors)
                .await
            {
                Ok(stored) => report.borrow_mut().classes_stored += stored,
                Err(error) => {
                    self.port_error(Some(target), error, report);
                    return;
                }
            }
        }
        self.backoff.borrow_mut().forget(target);
    }

    fn port_error(
        &self,
        target: Option<SpaceDerivationTarget>,
        error: SpaceDerivationPortError,
        report: &RefCell<StatementVectorReport>,
    ) {
        let now = now_unix_nanos();
        let mut backoff = self.backoff.borrow_mut();
        if let SpaceDerivationPortError::QueueFull { retry_after_ms } = error {
            if let Some(target) = target {
                backoff.queue_full(target, now, retry_after_ms);
            } else {
                backoff.defer_phase(now, retry_after_ms);
            }
            report.borrow_mut().queue_full += 1;
        } else {
            if let Some(target) = target {
                backoff.fault(target, now);
            } else {
                backoff.defer_phase(now, FAULT_BACKOFF_BASE_MS);
            }
            report.borrow_mut().faults += 1;
        }
    }

    fn embed_error(
        &self,
        target: SpaceDerivationTarget,
        error: EmbedError,
        report: &RefCell<StatementVectorReport>,
    ) {
        let now = now_unix_nanos();
        let permanent = error.is_permanent();
        let mut backoff = self.backoff.borrow_mut();
        if error.is_final_gate_refusal() {
            backoff.hold(target, now, FAULT_BACKOFF_MAX_MS);
        } else if permanent {
            let retry_after_ms = backoff.hold(target, now, FAULT_BACKOFF_MAX_MS);
            warn!(
                namespace = target.namespace().raw(),
                space = %target.space().0,
                retry_after_ms,
                "statement vector embedding failed permanently",
            );
        } else {
            backoff.fault(target, now);
        }
        report.borrow_mut().embed_failures += 1;
    }
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
        })
}
