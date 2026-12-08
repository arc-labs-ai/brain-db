//! The exact-space entity-vector phase: embeds the canonical names of the
//! entities queued in each space whose `SpaceWork::EntityVectors` hint is
//! set, and commits the vectors to the space through its owner.
//!
//! The extractor runs the phase after its derivation phase, inside the same
//! cycle deadline. Per space it loads at most [`MAX_ENTITY_VECTORS_PER_COMMIT`]
//! queued entities, embeds their names in one batch, and commits the vectors
//! as one record; it repeats until the queue is found empty, the phase budget
//! or deadline is spent, or the owner or the provider refuses. The owner is
//! never reached while an embed is pending.
//!
//! A failed embed commits nothing: the entities stay queued and the space
//! backs off. Entity vectors are not a write-derive stage, so the phase
//! publishes no stage event.

use std::cell::RefCell;
use std::collections::HashMap;
use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use brain_core::{EntityId, SubjectId, VECTOR_DIM};
use brain_embed::EmbedError;
use tracing::{debug, warn};

use super::space_derivation::{PortFuture, SpaceDerivationPortError, SpaceDerivationTarget};
use crate::context::WorkerContext;

/// Entities one commit carries: the members of one entity-vector record.
pub const MAX_ENTITY_VECTORS_PER_COMMIT: usize = 16;

/// Entities the phase embeds per cycle across all its spaces.
pub const SPACE_ENTITY_EMBEDS_PER_CYCLE: usize = 64;

/// Spaces listed per cycle; the owner lists the resident space first.
pub const SPACE_ENTITY_TARGETS_PER_CYCLE: usize = 2;

/// The most spaces whose backoff the phase remembers.
const ENTITY_BACKOFF_CAPACITY: usize = 4096;

/// The first delay after a transient fault; each further fault doubles it.
const FAULT_BACKOFF_BASE_MS: u32 = 1_000;

/// The longest delay after repeated faults, and the delay after a permanent
/// embed failure.
const FAULT_BACKOFF_MAX_MS: u32 = 60_000;

/// One queued entity: its canonical name as rendered from its earliest
/// surviving mention, and the subject that mention is sealed under.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntityEmbedCandidate {
    entity: EntityId,
    spelling: String,
    sealed_under: Option<SubjectId>,
}

impl EntityEmbedCandidate {
    pub fn new(entity: EntityId, spelling: String, sealed_under: Option<SubjectId>) -> Self {
        Self {
            entity,
            spelling,
            sealed_under,
        }
    }

    pub fn entity(&self) -> EntityId {
        self.entity
    }

    pub fn spelling(&self) -> &str {
        &self.spelling
    }

    pub fn sealed_under(&self) -> Option<SubjectId> {
        self.sealed_under
    }
}

/// The queued entities of one space, with the name of the namespace whose
/// embedding credential embeds them. No candidates means the queue was empty
/// at the read and the space's `EntityVectors` hint is cleared.
#[derive(Clone, Debug)]
pub struct EntityEmbedLoad {
    namespace_name: Arc<str>,
    candidates: Vec<EntityEmbedCandidate>,
}

impl EntityEmbedLoad {
    pub fn new(namespace_name: Arc<str>, candidates: Vec<EntityEmbedCandidate>) -> Self {
        Self {
            namespace_name,
            candidates,
        }
    }

    pub fn namespace_name(&self) -> &str {
        &self.namespace_name
    }

    pub fn candidates(&self) -> &[EntityEmbedCandidate] {
        &self.candidates
    }
}

/// One embedded entity: the vector of `spelling`, its canonical name as
/// loaded, to be sealed under `sealed_under`'s data key, or the space payload
/// key when it is `None`.
#[derive(Clone, Debug, PartialEq)]
pub struct EntityVector {
    entity: EntityId,
    spelling: String,
    sealed_under: Option<SubjectId>,
    vector: Box<[f32; VECTOR_DIM]>,
}

impl EntityVector {
    pub fn new(
        entity: EntityId,
        spelling: String,
        sealed_under: Option<SubjectId>,
        vector: Box<[f32; VECTOR_DIM]>,
    ) -> Self {
        Self {
            entity,
            spelling,
            sealed_under,
            vector,
        }
    }

    pub fn entity(&self) -> EntityId {
        self.entity
    }

    /// The spelling the vector embeds. Tenant payload: never logged.
    pub fn spelling(&self) -> &str {
        &self.spelling
    }

    pub fn sealed_under(&self) -> Option<SubjectId> {
        self.sealed_under
    }

    pub fn vector(&self) -> &[f32; VECTOR_DIM] {
        &self.vector
    }
}

/// The exact-space owner as the entity-vector phase sees it.
///
/// - `pending_spaces` lists spaces whose `SpaceWork::EntityVectors` hint is
///   set.
/// - `load` answers at most `limit` distinct queued entities of the space; an
///   empty answer means the queue was empty and the hint is cleared.
/// - `commit` takes 1..=[`MAX_ENTITY_VECTORS_PER_COMMIT`] distinct entities of
///   one space embedded by the model `model_fp`, seals, appends and applies
///   them as one record, and answers how many vectors it stored. An entity
///   that is gone, merged or tombstoned leaves the queue without a vector. An
///   error commits nothing.
/// - `QueueFull` from any call means the space's write queue is full; the
///   phase does not reach that space again before `retry_after_ms`.
/// - `SpaceGone` means the space no longer exists; its hint goes with it.
pub trait SpaceEntityIndexPort {
    fn pending_spaces(&self, limit: NonZeroUsize) -> PortFuture<'_, Vec<SpaceDerivationTarget>>;
    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, EntityEmbedLoad>;
    fn commit(
        &self,
        target: SpaceDerivationTarget,
        model_fp: [u8; 16],
        vectors: Vec<EntityVector>,
    ) -> PortFuture<'_, usize>;
}

/// The vectors of one embed batch, in input order, and the model that made
/// them.
pub struct EmbeddedSpellings {
    model_fp: [u8; 16],
    vectors: Vec<[f32; VECTOR_DIM]>,
}

type SpellingsFuture<'a> =
    Pin<Box<dyn Future<Output = Result<EmbeddedSpellings, EmbedError>> + 'a>>;

/// Embeds entity names on the credential of the space's namespace.
trait EntityEmbedder {
    fn embed<'a>(
        &'a self,
        target: SpaceDerivationTarget,
        namespace_name: &'a str,
        spellings: Vec<String>,
    ) -> SpellingsFuture<'a>;
}

impl EntityEmbedder for WorkerContext {
    fn embed<'a>(
        &'a self,
        target: SpaceDerivationTarget,
        namespace_name: &'a str,
        spellings: Vec<String>,
    ) -> SpellingsFuture<'a> {
        Box::pin(async move {
            let embedder = brain_ops::handlers::embed_credential::embedder_for(
                &self.ops,
                namespace_name,
                target.space().into(),
            )
            .into_owned();
            let model_fp = embedder.fingerprint();
            let vectors =
                brain_ops::embedding::embed_batch_reactor_safe(&embedder, spellings).await?;
            Ok(EmbeddedSpellings { model_fp, vectors })
        })
    }
}

/// When a space, or the whole phase, may next reach the owner.
///
/// Holds at most [`ENTITY_BACKOFF_CAPACITY`] spaces. A space added at capacity
/// first drops every expired entry, then the entry due soonest.
#[derive(Default)]
struct EntityBackoff {
    phase_due_unix_nanos: u64,
    spaces: HashMap<SpaceDerivationTarget, SpaceDue>,
}

#[derive(Clone, Copy)]
struct SpaceDue {
    at_unix_nanos: u64,
    /// Consecutive transient faults; a full queue neither adds nor resets them.
    faults: u32,
}

impl EntityBackoff {
    fn phase_due(&self, now: u64) -> bool {
        now >= self.phase_due_unix_nanos
    }

    fn defer_phase(&mut self, now: u64, retry_after_ms: u32) {
        self.phase_due_unix_nanos = due_after(now, retry_after_ms);
    }

    fn space_due(&self, target: SpaceDerivationTarget, now: u64) -> bool {
        self.spaces
            .get(&target)
            .is_none_or(|due| due.at_unix_nanos <= now)
    }

    fn queue_full(&mut self, target: SpaceDerivationTarget, now: u64, retry_after_ms: u32) {
        let faults = self.faults(target);
        self.insert(target, due_after(now, retry_after_ms), faults, now);
    }

    /// Records a transient fault and returns the delay it imposes.
    fn fault(&mut self, target: SpaceDerivationTarget, now: u64) -> u32 {
        let faults = self.faults(target).saturating_add(1);
        let widened = u64::from(FAULT_BACKOFF_BASE_MS) << (faults - 1).min(16);
        let delay_ms = u32::try_from(widened.min(u64::from(FAULT_BACKOFF_MAX_MS)))
            .unwrap_or(FAULT_BACKOFF_MAX_MS);
        self.insert(target, due_after(now, delay_ms), faults, now);
        delay_ms
    }

    /// Records a permanent embed failure: the longest delay at once.
    fn permanent(&mut self, target: SpaceDerivationTarget, now: u64) -> u32 {
        let faults = self.faults(target);
        self.insert(target, due_after(now, FAULT_BACKOFF_MAX_MS), faults, now);
        FAULT_BACKOFF_MAX_MS
    }

    fn forget(&mut self, target: SpaceDerivationTarget) {
        self.spaces.remove(&target);
    }

    fn faults(&self, target: SpaceDerivationTarget) -> u32 {
        self.spaces.get(&target).map_or(0, |due| due.faults)
    }

    fn insert(&mut self, target: SpaceDerivationTarget, at: u64, faults: u32, now: u64) {
        if !self.spaces.contains_key(&target) && self.spaces.len() >= ENTITY_BACKOFF_CAPACITY {
            self.spaces.retain(|_, due| due.at_unix_nanos > now);
            if self.spaces.len() >= ENTITY_BACKOFF_CAPACITY {
                let soonest = self
                    .spaces
                    .iter()
                    .min_by_key(|(_, due)| due.at_unix_nanos)
                    .map(|(space, _)| *space);
                if let Some(soonest) = soonest {
                    self.spaces.remove(&soonest);
                }
            }
        }
        self.spaces.insert(
            target,
            SpaceDue {
                at_unix_nanos: at,
                faults,
            },
        );
    }
}

/// `now` plus a delay of at least one millisecond.
fn due_after(now: u64, delay_ms: u32) -> u64 {
    now.saturating_add(u64::from(delay_ms.max(1)).saturating_mul(1_000_000))
}

/// What one phase did.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct SpaceEntityReport {
    /// Spaces the phase reached.
    spaces: usize,
    /// Entities embedded and sent to the owner in a commit it accepted.
    embedded: usize,
    /// Vectors the owner stored.
    stored: usize,
    /// Commit records sent to the owner.
    batches: usize,
    /// Spaces whose queue was found empty.
    drained: usize,
    /// Listed spaces skipped because their backoff had not elapsed.
    backing_off: usize,
    /// Spaces whose write queue was full, and the longest retry hint.
    queue_full: usize,
    max_retry_after_ms: u32,
    /// Spaces whose embed failed, transiently or permanently.
    embed_failures: usize,
    /// Spaces whose owner answered `Refused` or `Unavailable`.
    faults: usize,
}

impl SpaceEntityReport {
    pub fn stored(&self) -> usize {
        self.stored
    }

    pub fn log(&self, phase_ms: u64) {
        if self.spaces == 0 && self.backing_off == 0 && self.queue_full == 0 && self.faults == 0 {
            return;
        }
        debug!(
            target: "brain_workers::space_entity_index",
            spaces = self.spaces,
            embedded = self.embedded,
            stored = self.stored,
            batches = self.batches,
            drained = self.drained,
            backing_off = self.backing_off,
            queue_full = self.queue_full,
            max_retry_after_ms = self.max_retry_after_ms,
            embed_failures = self.embed_failures,
            faults = self.faults,
            phase_ms,
            "space entity vector phase",
        );
    }
}

/// How one space's turn in a phase ended.
enum SpaceEnd {
    /// The queue was found empty.
    Drained,
    /// The phase budget, deadline or shutdown ended the turn.
    Paused,
    Embed(EmbedError),
    Port(SpaceDerivationPortError),
}

/// The entity-vector phase of one extractor: its owner and its backoff.
pub struct SpaceEntityPhase {
    port: Rc<dyn SpaceEntityIndexPort>,
    backoff: RefCell<EntityBackoff>,
}

impl SpaceEntityPhase {
    pub fn new(port: Rc<dyn SpaceEntityIndexPort>) -> Self {
        Self {
            port,
            backoff: RefCell::new(EntityBackoff::default()),
        }
    }

    /// Run one phase on the shard's embedders, stopping when `stop` answers
    /// true.
    pub async fn run(&self, ctx: &WorkerContext, stop: &dyn Fn() -> bool) -> SpaceEntityReport {
        run_space_entity_phase(
            self.port.as_ref(),
            ctx,
            &self.backoff,
            SPACE_ENTITY_EMBEDS_PER_CYCLE,
            now_unix_nanos(),
            stop,
        )
        .await
    }
}

/// Embed and commit the queued entities of at most
/// [`SPACE_ENTITY_TARGETS_PER_CYCLE`] hinted spaces, at most `budget` in all.
///
/// A space whose backoff has not elapsed at `now` is skipped. A full write
/// queue, an owner fault or an embed failure backs off that space only; the
/// phase goes on with the next space. A refused pending-space listing with
/// `QueueFull` holds back the whole phase until its retry hint.
async fn run_space_entity_phase(
    port: &dyn SpaceEntityIndexPort,
    embedder: &dyn EntityEmbedder,
    backoff: &RefCell<EntityBackoff>,
    budget: usize,
    now: u64,
    stop: &dyn Fn() -> bool,
) -> SpaceEntityReport {
    let mut report = SpaceEntityReport::default();
    let Some(targets_limit) = NonZeroUsize::new(SPACE_ENTITY_TARGETS_PER_CYCLE) else {
        return report;
    };
    if budget == 0 || stop() || !backoff.borrow().phase_due(now) {
        return report;
    }
    let targets = match port.pending_spaces(targets_limit).await {
        Ok(targets) => targets,
        Err(SpaceDerivationPortError::QueueFull { retry_after_ms }) => {
            backoff.borrow_mut().defer_phase(now, retry_after_ms);
            report.queue_full += 1;
            report.max_retry_after_ms = retry_after_ms;
            return report;
        }
        Err(error) => {
            warn!(
                target: "brain_workers::space_entity_index",
                %error,
                "listing spaces with pending entity vectors failed; retried next cycle",
            );
            report.faults += 1;
            return report;
        }
    };
    let mut remaining = budget;
    for target in targets.into_iter().take(targets_limit.get()) {
        if stop() || remaining == 0 {
            break;
        }
        if !backoff.borrow().space_due(target, now) {
            report.backing_off += 1;
            continue;
        }
        report.spaces += 1;
        match drain_space(port, embedder, target, &mut remaining, stop, &mut report).await {
            SpaceEnd::Drained => {
                report.drained += 1;
                backoff.borrow_mut().forget(target);
            }
            SpaceEnd::Paused | SpaceEnd::Port(SpaceDerivationPortError::SpaceGone) => {
                backoff.borrow_mut().forget(target)
            }
            SpaceEnd::Port(SpaceDerivationPortError::QueueFull { retry_after_ms }) => {
                backoff.borrow_mut().queue_full(target, now, retry_after_ms);
                report.queue_full += 1;
                report.max_retry_after_ms = report.max_retry_after_ms.max(retry_after_ms);
            }
            SpaceEnd::Port(error) => {
                let delay_ms = backoff.borrow_mut().fault(target, now);
                report.faults += 1;
                warn!(
                    target: "brain_workers::space_entity_index",
                    namespace = target.namespace().raw(),
                    space = %target.space().0,
                    %error,
                    retry_after_ms = delay_ms,
                    "space entity vector step failed; the queue and its hint are kept",
                );
            }
            SpaceEnd::Embed(error) => {
                let permanent = error.is_permanent();
                let delay_ms = if permanent {
                    backoff.borrow_mut().permanent(target, now)
                } else {
                    backoff.borrow_mut().fault(target, now)
                };
                report.embed_failures += 1;
                warn!(
                    target: "brain_workers::space_entity_index",
                    namespace = target.namespace().raw(),
                    space = %target.space().0,
                    %error,
                    permanent,
                    retry_after_ms = delay_ms,
                    "entity name embedding failed; the entities stay queued and unreachable by vector",
                );
            }
        }
    }
    report
}

/// Load, embed and commit one space's queued entities until the queue is
/// found empty or the phase bounds end the turn.
async fn drain_space(
    port: &dyn SpaceEntityIndexPort,
    embedder: &dyn EntityEmbedder,
    target: SpaceDerivationTarget,
    remaining: &mut usize,
    stop: &dyn Fn() -> bool,
    report: &mut SpaceEntityReport,
) -> SpaceEnd {
    loop {
        if stop() {
            return SpaceEnd::Paused;
        }
        let Some(limit) = NonZeroUsize::new((*remaining).min(MAX_ENTITY_VECTORS_PER_COMMIT)) else {
            return SpaceEnd::Paused;
        };
        let mut load = match port.load(target, limit).await {
            Ok(load) => load,
            Err(error) => return SpaceEnd::Port(error),
        };
        if load.candidates.is_empty() {
            return SpaceEnd::Drained;
        }
        load.candidates.truncate(limit.get());
        let spellings = load
            .candidates
            .iter()
            .map(|candidate| candidate.spelling.clone())
            .collect();
        let embedded = match embedder
            .embed(target, &load.namespace_name, spellings)
            .await
        {
            Ok(embedded) => embedded,
            Err(error) => return SpaceEnd::Embed(error),
        };
        if embedded.vectors.len() != load.candidates.len() {
            return SpaceEnd::Embed(EmbedError::ProviderRowCountMismatch {
                provider: "entity-index",
                expected: load.candidates.len(),
                got: embedded.vectors.len(),
            });
        }
        let vectors: Vec<EntityVector> = load
            .candidates
            .into_iter()
            .zip(embedded.vectors)
            .map(|(candidate, vector)| {
                EntityVector::new(
                    candidate.entity,
                    candidate.spelling,
                    candidate.sealed_under,
                    Box::new(vector),
                )
            })
            .collect();
        let count = vectors.len();
        report.batches += 1;
        let stored = match port.commit(target, embedded.model_fp, vectors).await {
            Ok(stored) => stored,
            Err(error) => return SpaceEnd::Port(error),
        };
        *remaining = remaining.saturating_sub(count);
        report.embedded += count;
        report.stored += stored;
    }
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::collections::{HashMap, HashSet, VecDeque};
    use std::num::NonZeroUsize;
    use std::rc::Rc;
    use std::sync::Arc;

    use brain_core::{EntityId, NamespaceId, SpaceId, SubjectId, VECTOR_DIM};
    use brain_embed::EmbedError;
    use futures_lite::future::block_on;

    use super::{
        run_space_entity_phase, EmbeddedSpellings, EntityBackoff, EntityEmbedCandidate,
        EntityEmbedLoad, EntityEmbedder, EntityVector, SpaceEntityIndexPort, SpaceEntityReport,
        SpellingsFuture, ENTITY_BACKOFF_CAPACITY, FAULT_BACKOFF_BASE_MS, FAULT_BACKOFF_MAX_MS,
        MAX_ENTITY_VECTORS_PER_COMMIT,
    };
    use crate::workers::space_derivation::{
        PortFuture, SpaceDerivationPortError, SpaceDerivationTarget,
    };

    const NS: u32 = 7;
    const NOW: u64 = 1_700_000_000_000_000_000;
    const MS: u64 = 1_000_000;
    const MODEL: [u8; 16] = [0xEE; 16];

    fn space_a() -> SpaceDerivationTarget {
        SpaceDerivationTarget::new(NamespaceId::from(NS), SpaceId::from([0x5A; 16]))
    }

    fn space_b() -> SpaceDerivationTarget {
        SpaceDerivationTarget::new(NamespaceId::from(NS), SpaceId::from([0x6B; 16]))
    }

    fn entity(n: u64) -> EntityId {
        let mut bytes = [0u8; 16];
        bytes[8..].copy_from_slice(&n.to_be_bytes());
        EntityId::from_bytes(bytes)
    }

    fn candidates(from: u64, count: u64) -> Vec<EntityEmbedCandidate> {
        (from..from + count)
            .map(|n| {
                let subject = (n % 2 == 0).then(|| SubjectId::from_bytes([n as u8; 16]));
                EntityEmbedCandidate::new(entity(n), format!("entity {n}"), subject)
            })
            .collect()
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Call {
        Pending,
        Load(SpaceDerivationTarget, usize),
        Commit(SpaceDerivationTarget, usize),
    }

    /// An owner holding one embed queue per space. A commit removes its
    /// entities from the queue and records them; an empty load clears the
    /// hint. Scripted errors replace the next commit answers. Every call
    /// made while `embedding` is set is counted.
    struct FakePort {
        queues: RefCell<HashMap<SpaceDerivationTarget, VecDeque<EntityEmbedCandidate>>>,
        hinted: RefCell<Vec<SpaceDerivationTarget>>,
        committed: RefCell<Vec<(SpaceDerivationTarget, [u8; 16], EntityVector)>>,
        pending_errors: RefCell<VecDeque<SpaceDerivationPortError>>,
        commit_errors: RefCell<VecDeque<SpaceDerivationPortError>>,
        calls: RefCell<Vec<Call>>,
        embedding: Rc<Cell<bool>>,
        calls_during_embed: Cell<usize>,
    }

    impl FakePort {
        fn new(
            embedding: Rc<Cell<bool>>,
            queues: Vec<(SpaceDerivationTarget, Vec<EntityEmbedCandidate>)>,
        ) -> Self {
            Self {
                hinted: RefCell::new(queues.iter().map(|(t, _)| *t).collect()),
                queues: RefCell::new(
                    queues
                        .into_iter()
                        .map(|(t, q)| (t, q.into_iter().collect()))
                        .collect(),
                ),
                committed: RefCell::new(Vec::new()),
                pending_errors: RefCell::new(VecDeque::new()),
                commit_errors: RefCell::new(VecDeque::new()),
                calls: RefCell::new(Vec::new()),
                embedding,
                calls_during_embed: Cell::new(0),
            }
        }

        fn record(&self, call: Call) {
            if self.embedding.get() {
                self.calls_during_embed
                    .set(self.calls_during_embed.get() + 1);
            }
            self.calls.borrow_mut().push(call);
        }

        fn take_calls(&self) -> Vec<Call> {
            std::mem::take(&mut *self.calls.borrow_mut())
        }

        fn queued(&self, target: SpaceDerivationTarget) -> usize {
            self.queues.borrow().get(&target).map_or(0, VecDeque::len)
        }

        fn is_hinted(&self, target: SpaceDerivationTarget) -> bool {
            self.hinted.borrow().contains(&target)
        }

        fn committed_entities(&self) -> Vec<EntityId> {
            self.committed
                .borrow()
                .iter()
                .map(|(_, _, v)| v.entity())
                .collect()
        }
    }

    impl SpaceEntityIndexPort for FakePort {
        fn pending_spaces(
            &self,
            limit: NonZeroUsize,
        ) -> PortFuture<'_, Vec<SpaceDerivationTarget>> {
            Box::pin(async move {
                self.record(Call::Pending);
                if let Some(error) = self.pending_errors.borrow_mut().pop_front() {
                    return Err(error);
                }
                Ok(self
                    .hinted
                    .borrow()
                    .iter()
                    .copied()
                    .take(limit.get())
                    .collect())
            })
        }

        fn load(
            &self,
            target: SpaceDerivationTarget,
            limit: NonZeroUsize,
        ) -> PortFuture<'_, EntityEmbedLoad> {
            Box::pin(async move {
                self.record(Call::Load(target, limit.get()));
                let candidates: Vec<EntityEmbedCandidate> = self
                    .queues
                    .borrow()
                    .get(&target)
                    .map(|q| q.iter().take(limit.get()).cloned().collect())
                    .unwrap_or_default();
                if candidates.is_empty() {
                    self.hinted.borrow_mut().retain(|t| *t != target);
                }
                Ok(EntityEmbedLoad::new(Arc::from("acme"), candidates))
            })
        }

        fn commit(
            &self,
            target: SpaceDerivationTarget,
            model_fp: [u8; 16],
            vectors: Vec<EntityVector>,
        ) -> PortFuture<'_, usize> {
            Box::pin(async move {
                self.record(Call::Commit(target, vectors.len()));
                if let Some(error) = self.commit_errors.borrow_mut().pop_front() {
                    return Err(error);
                }
                let done: HashSet<EntityId> = vectors.iter().map(EntityVector::entity).collect();
                if let Some(queue) = self.queues.borrow_mut().get_mut(&target) {
                    queue.retain(|c| !done.contains(&c.entity()));
                }
                let stored = vectors.len();
                self.committed
                    .borrow_mut()
                    .extend(vectors.into_iter().map(|v| (target, model_fp, v)));
                Ok(stored)
            })
        }
    }

    /// An embedder whose every call yields once while `embedding` is set,
    /// and that maps each spelling to a vector holding its length. Scripted
    /// errors replace the next answers.
    struct FakeEmbedder {
        embedding: Rc<Cell<bool>>,
        errors: RefCell<VecDeque<EmbedError>>,
        calls: Cell<usize>,
        namespaces: RefCell<Vec<String>>,
    }

    impl FakeEmbedder {
        fn new(embedding: Rc<Cell<bool>>) -> Self {
            Self {
                embedding,
                errors: RefCell::new(VecDeque::new()),
                calls: Cell::new(0),
                namespaces: RefCell::new(Vec::new()),
            }
        }
    }

    impl EntityEmbedder for FakeEmbedder {
        fn embed<'a>(
            &'a self,
            _target: SpaceDerivationTarget,
            namespace_name: &'a str,
            spellings: Vec<String>,
        ) -> SpellingsFuture<'a> {
            Box::pin(async move {
                self.calls.set(self.calls.get() + 1);
                self.namespaces.borrow_mut().push(namespace_name.to_owned());
                self.embedding.set(true);
                futures_lite::future::yield_now().await;
                self.embedding.set(false);
                if let Some(error) = self.errors.borrow_mut().pop_front() {
                    return Err(error);
                }
                let vectors = spellings
                    .iter()
                    .map(|s| {
                        let mut v = [0.0f32; VECTOR_DIM];
                        v[0] = s.len() as f32;
                        v
                    })
                    .collect();
                Ok(EmbeddedSpellings {
                    model_fp: MODEL,
                    vectors,
                })
            })
        }
    }

    struct Env {
        port: FakePort,
        embedder: FakeEmbedder,
        backoff: RefCell<EntityBackoff>,
    }

    fn env(queues: Vec<(SpaceDerivationTarget, Vec<EntityEmbedCandidate>)>) -> Env {
        let embedding = Rc::new(Cell::new(false));
        Env {
            port: FakePort::new(embedding.clone(), queues),
            embedder: FakeEmbedder::new(embedding),
            backoff: RefCell::new(EntityBackoff::default()),
        }
    }

    fn phase(env: &Env, budget: usize, now: u64) -> SpaceEntityReport {
        block_on(run_space_entity_phase(
            &env.port,
            &env.embedder,
            &env.backoff,
            budget,
            now,
            &|| false,
        ))
    }

    fn transient() -> EmbedError {
        EmbedError::ProviderTimeout { provider: "fake" }
    }

    #[test]
    fn one_phase_commits_every_candidate_once_and_clears_the_hint() {
        let env = env(vec![
            (space_a(), candidates(1, 20)),
            (space_b(), candidates(100, 3)),
        ]);

        let report = phase(&env, 64, NOW);

        let committed = env.port.committed_entities();
        let expected: Vec<EntityId> = (1..21).chain(100..103).map(entity).collect();
        assert_eq!(committed, expected, "each candidate once, in queue order");
        assert_eq!(
            env.port.take_calls(),
            vec![
                Call::Pending,
                Call::Load(space_a(), MAX_ENTITY_VECTORS_PER_COMMIT),
                Call::Commit(space_a(), 16),
                Call::Load(space_a(), MAX_ENTITY_VECTORS_PER_COMMIT),
                Call::Commit(space_a(), 4),
                Call::Load(space_a(), MAX_ENTITY_VECTORS_PER_COMMIT),
                Call::Load(space_b(), MAX_ENTITY_VECTORS_PER_COMMIT),
                Call::Commit(space_b(), 3),
                Call::Load(space_b(), MAX_ENTITY_VECTORS_PER_COMMIT),
            ],
        );
        assert_eq!(
            (
                report.spaces,
                report.embedded,
                report.stored,
                report.batches,
                report.drained
            ),
            (2, 23, 23, 3, 2),
        );
        assert!(!env.port.is_hinted(space_a()) && !env.port.is_hinted(space_b()));
        assert_eq!(env.embedder.calls.get(), 3);
        assert!(env.embedder.namespaces.borrow().iter().all(|n| n == "acme"));

        // Each vector carries its candidate's spelling and seal, its own
        // embedding and the embedding model.
        for (target, model, vector) in env.port.committed.borrow().iter() {
            assert_eq!(*model, MODEL);
            let n = u64::from_be_bytes(vector.entity().to_bytes()[8..].try_into().unwrap());
            assert_eq!(*target, if n >= 100 { space_b() } else { space_a() });
            assert_eq!(vector.spelling(), format!("entity {n}"));
            assert_eq!(
                vector.sealed_under(),
                (n % 2 == 0).then(|| SubjectId::from_bytes([n as u8; 16])),
            );
            assert_eq!(vector.vector()[0], format!("entity {n}").len() as f32);
        }

        // A second phase finds nothing left to do.
        let report = phase(&env, 64, NOW);
        assert_eq!(report, SpaceEntityReport::default());
        assert_eq!(env.port.take_calls(), vec![Call::Pending]);
        assert_eq!(env.port.committed_entities().len(), 23);
    }

    #[test]
    fn no_port_call_happens_while_an_embed_is_pending() {
        let env = env(vec![
            (space_a(), candidates(1, 40)),
            (space_b(), candidates(100, 5)),
        ]);

        let report = phase(&env, 64, NOW);

        assert_eq!(report.stored, 45);
        assert!(env.embedder.calls.get() >= 4);
        assert_eq!(env.port.calls_during_embed.get(), 0);
    }

    #[test]
    fn the_phase_commits_at_most_its_budget() {
        let env = env(vec![
            (space_a(), candidates(1, 500)),
            (space_b(), candidates(1_000, 5)),
        ]);

        let report = phase(&env, 20, NOW);

        assert_eq!(report.stored, 20);
        assert_eq!(env.port.queued(space_a()), 480);
        assert_eq!(env.port.queued(space_b()), 5);
        assert!(env.port.is_hinted(space_a()));
        assert_eq!(
            env.port.take_calls(),
            vec![
                Call::Pending,
                Call::Load(space_a(), 16),
                Call::Commit(space_a(), 16),
                Call::Load(space_a(), 4),
                Call::Commit(space_a(), 4),
            ],
        );
    }

    #[test]
    fn a_transient_embed_failure_commits_nothing_and_backs_off_the_space() {
        let env = env(vec![(space_a(), candidates(1, 3))]);
        env.embedder.errors.borrow_mut().push_back(transient());

        let report = phase(&env, 64, NOW);
        assert_eq!((report.embed_failures, report.stored), (1, 0));
        assert_eq!(
            env.port.take_calls(),
            vec![Call::Pending, Call::Load(space_a(), 16)],
            "a failed embed reaches no commit",
        );
        assert_eq!(env.port.queued(space_a()), 3);
        assert!(env.port.is_hinted(space_a()));

        // Before the backoff has elapsed the space is not loaded or embedded.
        let base = u64::from(FAULT_BACKOFF_BASE_MS) * MS;
        let report = phase(&env, 64, NOW + base - 1);
        assert_eq!(report.backing_off, 1);
        assert_eq!(env.port.take_calls(), vec![Call::Pending]);
        assert_eq!(env.embedder.calls.get(), 1);

        // Once it has, the space drains.
        let report = phase(&env, 64, NOW + base);
        assert_eq!(report.embed_failures, 0, "the error script is spent");
        assert_eq!(report.stored, 3);
        assert!(!env.port.is_hinted(space_a()));
    }

    #[test]
    fn repeated_transient_failures_widen_and_a_permanent_one_waits_longest() {
        let env = env(vec![(space_a(), candidates(1, 3))]);
        env.embedder
            .errors
            .borrow_mut()
            .extend([transient(), transient()]);
        let base = u64::from(FAULT_BACKOFF_BASE_MS) * MS;

        phase(&env, 64, NOW);
        phase(&env, 64, NOW + base);
        env.port.take_calls();
        phase(&env, 64, NOW + base + 2 * base - 1);
        assert_eq!(
            env.port.take_calls(),
            vec![Call::Pending],
            "second delay is 2 s"
        );

        let permanent = EmbedError::ProviderError {
            provider: "fake",
            status: 400,
            message: "too long".into(),
        };
        env.embedder.errors.borrow_mut().push_back(permanent);
        let at = NOW + 3 * base;
        let report = phase(&env, 64, at);
        assert_eq!((report.embed_failures, report.stored), (1, 0));
        env.port.take_calls();
        let max = u64::from(FAULT_BACKOFF_MAX_MS) * MS;
        phase(&env, 64, at + max - 1);
        assert_eq!(env.port.take_calls(), vec![Call::Pending]);
        let report = phase(&env, 64, at + max);
        assert_eq!(report.stored, 3);
    }

    #[test]
    fn a_full_queue_backs_off_that_space_only() {
        let env = env(vec![
            (space_a(), candidates(1, 3)),
            (space_b(), candidates(100, 2)),
        ]);
        env.port
            .commit_errors
            .borrow_mut()
            .push_back(SpaceDerivationPortError::QueueFull {
                retry_after_ms: 500,
            });

        let report = phase(&env, 64, NOW);
        assert_eq!((report.queue_full, report.max_retry_after_ms), (1, 500));
        assert_eq!(env.port.queued(space_a()), 3);
        assert_eq!(env.port.queued(space_b()), 0, "the other space drains");
        env.port.take_calls();

        phase(&env, 64, NOW + 499 * MS);
        assert_eq!(env.port.take_calls(), vec![Call::Pending]);

        let report = phase(&env, 64, NOW + 500 * MS);
        assert_eq!(report.stored, 3);
        assert!(!env.port.is_hinted(space_a()));
    }

    #[test]
    fn a_held_back_listing_and_a_stop_reach_nothing() {
        let env = env(vec![(space_a(), candidates(1, 3))]);
        env.port
            .pending_errors
            .borrow_mut()
            .push_back(SpaceDerivationPortError::QueueFull { retry_after_ms: 50 });

        phase(&env, 64, NOW);
        assert_eq!(env.port.take_calls(), vec![Call::Pending]);
        phase(&env, 64, NOW + 49 * MS);
        phase(&env, 0, NOW + 50 * MS);
        block_on(run_space_entity_phase(
            &env.port,
            &env.embedder,
            &env.backoff,
            64,
            NOW + 50 * MS,
            &|| true,
        ));
        assert!(env.port.take_calls().is_empty());
        assert_eq!(env.embedder.calls.get(), 0);
    }

    #[test]
    fn a_short_embed_answer_commits_nothing() {
        struct Short;
        impl EntityEmbedder for Short {
            fn embed<'a>(
                &'a self,
                _target: SpaceDerivationTarget,
                _namespace_name: &'a str,
                _spellings: Vec<String>,
            ) -> SpellingsFuture<'a> {
                Box::pin(async {
                    Ok(EmbeddedSpellings {
                        model_fp: MODEL,
                        vectors: vec![[0.0; VECTOR_DIM]],
                    })
                })
            }
        }
        let env = env(vec![(space_a(), candidates(1, 3))]);
        let report = block_on(run_space_entity_phase(
            &env.port,
            &Short,
            &env.backoff,
            64,
            NOW,
            &|| false,
        ));
        assert_eq!((report.embed_failures, report.stored), (1, 0));
        assert_eq!(env.port.queued(space_a()), 3);
    }

    #[test]
    fn the_backoff_map_stays_bounded() {
        let mut backoff = EntityBackoff::default();
        for i in 0..(ENTITY_BACKOFF_CAPACITY as u64 + 10) {
            let mut bytes = [0u8; 16];
            bytes[..8].copy_from_slice(&(i + 1).to_be_bytes());
            let target = SpaceDerivationTarget::new(NamespaceId::from(NS), SpaceId::from(bytes));
            backoff.fault(target, NOW);
        }
        assert_eq!(backoff.spaces.len(), ENTITY_BACKOFF_CAPACITY);
    }
}
