//! Bounded dispatch for the shard's classifier jobs.
//!
//! A classifier job is a synchronous call to the extraction worker: the
//! thread that runs it waits on IPC for the whole forward pass. Those waits
//! run on the shard's own classifier lanes, never on its blocking pool, so a
//! storage read or write is never queued behind a classification. Admission
//! is a bounded queue: a job waits for a free lane until its deadline, and is
//! refused only when the deadline passes, when its bytes cannot fit, or while
//! the offload drains.
//!
//! Grouped detections share lanes: each request queues and takes its own
//! admission, and the admission that wins a lane classifies its own request
//! with the queued requests that share its model in one model call
//! ([`GroupedQueue`]). Every grouped request is answered, at the latest by
//! its own admission.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_extractors::classifier::model::{
    ClassifyBudget, ClassifyProgress, GroupedClassifyOutcome, GroupedClassifyRequest,
    CLASSIFIER_FRAME_BYTES,
};
use brain_extractors::classifier::offload::{ClassifiedOutcomeFuture, GroupedClassifiedFuture};
use brain_extractors::{ClassifiedBatchFuture, ClassifierModel, ClassifierOffload, ExtractorError};
use parking_lot::Mutex;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tracing::Instrument;

type OffloadFuture<T> = Pin<Box<dyn Future<Output = Result<T, ExtractorError>> + Send + 'static>>;

type LaneJob = Box<dyn FnOnce() + Send + 'static>;

/// How often a job waiting for a lane checks whether its caller is gone.
const ADMISSION_POLL: Duration = Duration::from_millis(100);

/// Grouped detection requests queued for a lane across every shard's offload.
static GROUPED_QUEUE_DEPTH: AtomicU64 = AtomicU64::new(0);

/// Grouped detection requests waiting for a classifier lane in this process.
#[must_use]
pub fn grouped_queue_depth() -> u64 {
    GROUPED_QUEUE_DEPTH.load(Ordering::Relaxed)
}

/// Runs admitted classifier work on the shard's classifier lanes.
#[derive(Clone, Debug)]
pub struct GlommioClassifierOffload {
    admission: Arc<Mutex<Admission>>,
    active: flume::Receiver<()>,
    /// One token per free lane; a job holds one from admission to its answer.
    seats: flume::Receiver<()>,
    lanes: flume::Sender<LaneJob>,
    grouped: Arc<GroupedQueue>,
    intake: Intake,
}

type GroupedAnswer = Result<GroupedClassifyOutcome, ExtractorError>;

/// Grouped detection requests waiting for a lane, in arrival order.
///
/// A lane that runs a batch takes the request its admission was won for, then
/// the oldest waiting requests that may share its call: the same model, up to
/// the model's batch width and one classifier frame of request bytes. They are
/// classified in one model call. Each request is answered exactly once, at the
/// latest by its own admission: by a batch run under its own admission, by an
/// earlier batch that took it, by its own refused admission, or not at all
/// once its caller has gone.
#[derive(Default)]
struct GroupedQueue {
    jobs: Mutex<VecDeque<GroupedJob>>,
    next_id: AtomicU64,
}

struct GroupedJob {
    id: u64,
    model: Arc<dyn ClassifierModel>,
    request: GroupedClassifyRequest,
    budget: ClassifyBudget,
    reply: flume::Sender<GroupedAnswer>,
    bytes: OwnedSemaphorePermit,
}

impl std::fmt::Debug for GroupedQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GroupedQueue")
            .field("waiting", &self.jobs.lock().len())
            .finish()
    }
}

fn same_model(a: &Arc<dyn ClassifierModel>, b: &Arc<dyn ClassifierModel>) -> bool {
    std::ptr::addr_eq(Arc::as_ptr(a), Arc::as_ptr(b))
}

impl GroupedQueue {
    fn push(
        &self,
        model: Arc<dyn ClassifierModel>,
        request: GroupedClassifyRequest,
        budget: ClassifyBudget,
        reply: flume::Sender<GroupedAnswer>,
        bytes: OwnedSemaphorePermit,
    ) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut jobs = self.jobs.lock();
        jobs.push_back(GroupedJob {
            id,
            model,
            request,
            budget,
            reply,
            bytes,
        });
        GROUPED_QUEUE_DEPTH.fetch_add(1, Ordering::Relaxed);
        id
    }

    fn take(&self, id: u64) -> Option<GroupedJob> {
        let mut jobs = self.jobs.lock();
        let index = jobs.iter().position(|job| job.id == id)?;
        let job = jobs.remove(index)?;
        GROUPED_QUEUE_DEPTH.fetch_sub(1, Ordering::Relaxed);
        Some(job)
    }

    /// The request `own`, while still queued, and the oldest waiting requests
    /// that may share its call. Empty once `own` has left the queue: an
    /// earlier batch answered it or its caller left, and every other queued
    /// request still holds its own admission.
    fn take_batch(&self, own: u64) -> Vec<GroupedJob> {
        let mut jobs = self.jobs.lock();
        let Some(first) = jobs
            .iter()
            .position(|job| job.id == own)
            .and_then(|index| jobs.remove(index))
        else {
            return Vec::new();
        };
        let width = first
            .model
            .batch_width()
            .map_or(1, std::num::NonZeroUsize::get);
        let mut bytes = first.request.reservation_bytes();
        let mut batch = vec![first];
        let mut index = 0;
        while index < jobs.len() && batch.len() < width {
            let job = &jobs[index];
            let fits =
                bytes.saturating_add(job.request.reservation_bytes()) <= CLASSIFIER_FRAME_BYTES;
            if same_model(&job.model, &batch[0].model) && fits {
                bytes += job.request.reservation_bytes();
                batch.extend(jobs.remove(index));
            } else {
                index += 1;
            }
        }
        GROUPED_QUEUE_DEPTH.fetch_sub(batch.len() as u64, Ordering::Relaxed);
        batch
    }

    /// Classify the batch led by the request `own` on the calling lane and
    /// answer every request in it.
    fn run_batch(&self, own: u64) {
        let mut live = Vec::new();
        for mut job in self.take_batch(own) {
            if job.budget.is_spent() {
                let _ = job.reply.send(Ok(job.request.defer()));
            } else {
                live.push(job);
            }
        }
        let Some(first) = live.first() else {
            return;
        };
        let model = Arc::clone(&first.model);
        let deadline = live
            .iter()
            .map(|job| job.request.deadline())
            .max()
            .unwrap_or_else(Instant::now);
        let (mut requests, answers): (Vec<_>, Vec<_>) = live
            .into_iter()
            .map(|job| (job.request, (job.budget, job.reply, job.bytes)))
            .unzip();
        // A lone request runs under its own budget, so its caller's cancel
        // stops the call; a shared batch runs until its latest deadline.
        let budget = match answers.as_slice() {
            [(own, _, _)] => own.clone(),
            _ => ClassifyBudget::new(deadline, Arc::new(AtomicBool::new(false))),
        };
        let outcomes = model.predict_grouped_many(&mut requests, &budget);
        for ((mut request, (budget, reply, _bytes)), outcome) in
            requests.into_iter().zip(answers).zip(outcomes)
        {
            let answer = outcome.and_then(|outcome| {
                if matches!(outcome, GroupedClassifyOutcome::Complete(_)) && budget.is_spent() {
                    return Ok(request.defer());
                }
                request.validate_outcome(&outcome)?;
                Ok(outcome)
            });
            let _ = reply.send(answer);
        }
    }
}

impl Drop for GroupedQueue {
    fn drop(&mut self) {
        GROUPED_QUEUE_DEPTH.fetch_sub(self.jobs.get_mut().len() as u64, Ordering::Relaxed);
    }
}

/// A queued request leaves the queue with its caller.
struct Queued {
    queue: Arc<GroupedQueue>,
    id: u64,
}

impl Queued {
    /// Answer a request whose own admission was refused, unless a batch
    /// already took it.
    fn refuse(&self, error: ExtractorError) {
        if let Some(mut job) = self.queue.take(self.id) {
            let answer = match error {
                ExtractorError::ClassifierUnavailable { .. } => Ok(job.request.defer()),
                error => Err(error),
            };
            let _ = job.reply.send(answer);
        }
    }
}

impl Drop for Queued {
    fn drop(&mut self) {
        drop(self.queue.take(self.id));
    }
}

#[derive(Debug)]
struct Admission {
    open: Option<flume::Sender<()>>,
    seats: flume::Sender<()>,
}

#[derive(Clone, Debug)]
struct Intake {
    bytes: Arc<Semaphore>,
    capacity: usize,
}

impl Intake {
    fn new(capacity: usize) -> Self {
        let capacity = capacity.min(Semaphore::MAX_PERMITS);
        Self {
            bytes: Arc::new(Semaphore::new(capacity)),
            capacity,
        }
    }

    async fn reserve(
        self,
        bytes: usize,
        deadline: Option<Instant>,
        gone: impl Fn() -> bool,
    ) -> Result<OwnedSemaphorePermit, ExtractorError> {
        let bytes = u32::try_from(bytes.max(1))
            .ok()
            .filter(|bytes| *bytes as usize <= self.capacity)
            .ok_or(ExtractorError::ResourceLimit {
                index: 0,
                limit: "classifier offload bytes",
            })?;
        let mut waiting = std::pin::pin!(self.bytes.acquire_many_owned(bytes));
        loop {
            let delay = admission_interval(deadline)?;
            match futures_lite::future::or(async { Some((&mut waiting).await) }, async {
                glommio::timer::sleep(delay).await;
                None
            })
            .await
            {
                Some(Ok(reservation)) => return Ok(reservation),
                Some(Err(_)) => return Err(offload_draining()),
                None if gone() => return Err(offload_abandoned()),
                None => {}
            }
        }
    }
}

struct Seat(flume::Sender<()>);

struct Admitted {
    active: flume::Sender<()>,
    seat: Seat,
}

/// What admission decided for one job.
enum Admit {
    Granted,
    Refused(ExtractorError),
}

impl Drop for Seat {
    fn drop(&mut self) {
        let _ = self.0.try_send(());
    }
}

struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

impl Default for GlommioClassifierOffload {
    fn default() -> Self {
        let bounds = brain_core::bounds::active();
        Self::with_lane_count(bounds.blocking_lanes_min)
    }
}

impl GlommioClassifierOffload {
    /// An offload with `lanes` classifier threads, never more than the
    /// memories a shard derives at once, and the shard's slice of the
    /// derivation budget as its byte ceiling.
    #[must_use]
    pub fn with_lane_count(lanes: usize) -> Self {
        let bounds = brain_core::bounds::active();
        Self::with_lanes(
            lanes.min(bounds.inflight_memories).max(1),
            usize::try_from(bounds.derivation_budget_bytes / bounds.shards as u64)
                .unwrap_or(usize::MAX),
        )
    }

    /// An offload with `lanes` classifier threads of its own and at most
    /// `max_bytes` of admitted input.
    #[must_use]
    pub fn with_lanes(lanes: usize, max_bytes: usize) -> Self {
        let lanes = lanes.max(1);
        let (open, active) = flume::bounded(0);
        let (seat, seats) = flume::bounded(lanes);
        for _ in 0..lanes {
            let _ = seat.try_send(());
        }
        let (jobs, queue) = flume::unbounded::<LaneJob>();
        for lane in 0..lanes {
            let queue = queue.clone();
            std::thread::Builder::new()
                .name(format!("brain-classifier-{lane}"))
                .spawn(move || {
                    while let Ok(job) = queue.recv() {
                        job();
                    }
                })
                .expect("spawn a classifier lane");
        }
        Self {
            admission: Arc::new(Mutex::new(Admission {
                open: Some(open),
                seats: seat,
            })),
            active,
            seats,
            lanes: jobs,
            grouped: Arc::default(),
            intake: Intake::new(max_bytes),
        }
    }

    /// Close admission and wait for all admitted work to finish.
    pub async fn drain(&self) {
        drop(self.admission.lock().open.take());
        self.intake.bytes.close();
        let _ = self.active.recv_async().await;
    }

    /// Take a lane once one is free, or refuse when `deadline` passes first or
    /// the caller has gone (`gone`). Waiting admissions take freed lanes in
    /// the order they started waiting.
    async fn admit(
        admission: Arc<Mutex<Admission>>,
        seats: flume::Receiver<()>,
        deadline: Option<Instant>,
        gone: impl Fn() -> bool,
    ) -> Result<Admitted, ExtractorError> {
        if admission.lock().open.is_none() {
            return Err(offload_draining());
        }
        let waiting = Instant::now();
        let mut seat = std::pin::pin!(seats.recv_async());
        loop {
            let slice = admission_interval(deadline)?;
            let seated = futures_lite::future::or(async { Some((&mut seat).await) }, async {
                glommio::timer::sleep(slice).await;
                None
            })
            .await;
            match seated {
                Some(Ok(())) => {}
                Some(Err(flume::RecvError::Disconnected)) => {
                    return Err(offload_draining());
                }
                None if gone() => {
                    tracing::debug!(
                        target: "brain_workers::classifier_offload",
                        waited_ms = waiting.elapsed().as_millis() as u64,
                        "classifier admission abandoned by its caller",
                    );
                    return Err(offload_abandoned());
                }
                None => continue,
            }
            let admission = admission.lock();
            let seat = Seat(admission.seats.clone());
            let active = admission.open.clone().ok_or_else(offload_draining)?;
            return Ok(Admitted { active, seat });
        }
    }

    /// Queue `run` for a lane: admission waits for a free lane until
    /// `deadline`, then `run(Admit::Granted)` runs on that lane. A refused
    /// admission answers `run(Admit::Refused(_))` on the shard instead.
    fn offload<T: Send + 'static>(
        &self,
        bytes: Option<usize>,
        deadline: Option<Instant>,
        run: impl FnOnce(Admit) -> Result<T, ExtractorError> + Send + 'static,
    ) -> OffloadFuture<T> {
        let (tx, rx) = flume::bounded::<(Result<T, ExtractorError>, Option<Seat>)>(1);
        let admission = Arc::clone(&self.admission);
        let intake = self.intake.clone();
        let seats = self.seats.clone();
        let lanes = self.lanes.clone();
        let span = tracing::Span::current();
        let queue = async move {
            let gone = || tx.is_disconnected();
            let reservation = match bytes {
                Some(bytes) => match intake.reserve(bytes, deadline, gone).await {
                    Ok(reservation) => Some(reservation),
                    Err(error) => {
                        let _ = tx.try_send((run(Admit::Refused(error)), None));
                        return;
                    }
                },
                None => None,
            };
            let admitted = Self::admit(admission, seats, deadline, gone).await;
            match admitted {
                Err(error) => {
                    let _ = tx.try_send((run(Admit::Refused(error)), None));
                }
                Ok(Admitted { active, seat }) => {
                    let job: LaneJob = Box::new(move || {
                        let _reservation = reservation;
                        let classified = span.in_scope(|| run(Admit::Granted));
                        let _ = tx.try_send((classified, Some(seat)));
                        drop(active);
                    });
                    // A job the lanes refuse is dropped, which answers its
                    // caller `offload_ended`.
                    let _ = lanes.send(job);
                }
            }
        };
        glommio::spawn_local(queue.in_current_span()).detach();

        Box::pin(async move {
            let (classified, _seat) = rx.recv_async().await.map_err(|_| {
                unavailable(
                    "offload_ended",
                    "classifier offload ended before returning a result",
                )
            })?;
            classified
        })
    }

    fn offload_batch<T: Send + 'static>(
        &self,
        texts: Vec<String>,
        labels: Vec<String>,
        deadline: Option<Instant>,
        predict: impl FnOnce(&[(&str, &[&str])]) -> Result<T, ExtractorError> + Send + 'static,
    ) -> OffloadFuture<T> {
        let bytes = texts
            .iter()
            .chain(&labels)
            .fold(CLASSIFIER_FRAME_BYTES, |bytes, text| {
                bytes
                    .saturating_add(size_of::<String>())
                    .saturating_add(text.capacity())
            });
        self.offload(Some(bytes), deadline, move |admit| match admit {
            Admit::Refused(error) => Err(error),
            Admit::Granted => {
                let label_refs: Vec<&str> = labels.iter().map(String::as_str).collect();
                let inputs: Vec<(&str, &[&str])> = texts
                    .iter()
                    .map(|text| (text.as_str(), label_refs.as_slice()))
                    .collect();
                predict(&inputs)
            }
        })
    }
}

fn unavailable(code: &'static str, reason: &str) -> ExtractorError {
    ExtractorError::ClassifierUnavailable {
        code,
        reason: reason.into(),
    }
}

fn offload_draining() -> ExtractorError {
    unavailable("offload_draining", "classifier offload is draining")
}

fn offload_abandoned() -> ExtractorError {
    unavailable("offload_abandoned", "the caller left the queue")
}

fn admission_interval(deadline: Option<Instant>) -> Result<Duration, ExtractorError> {
    let remaining = deadline.map_or(ADMISSION_POLL, |at| {
        at.saturating_duration_since(Instant::now())
    });
    if remaining.is_zero() {
        return Err(unavailable(
            "overloaded",
            "classifier admission deadline elapsed",
        ));
    }
    Ok(remaining.min(ADMISSION_POLL))
}

impl ClassifierOffload for GlommioClassifierOffload {
    /// The request queues, then waits for a lane until its deadline. The
    /// admission that wins a lane classifies its own request, with any queued
    /// requests that share its model; the caller's answer comes from whichever
    /// batch took its request. Every request is answered, at the latest by its
    /// own admission: its own batch, its refusal at the deadline, or its
    /// caller leaving.
    fn predict_grouped(
        &self,
        model: Arc<dyn ClassifierModel>,
        mut request: GroupedClassifyRequest,
        cancel: Arc<AtomicBool>,
    ) -> GroupedClassifiedFuture {
        let abandonment = CancelOnDrop(Arc::new(AtomicBool::new(false)));
        let budget = ClassifyBudget::new(request.deadline(), cancel)
            .with_abandonment(Arc::clone(&abandonment.0));
        if budget.is_spent() {
            return Box::pin(std::future::ready(Ok(request.defer())));
        }
        let deadline = request.deadline();
        let offload = self.clone();
        let intake = self.intake.clone();
        let reservation_bytes = request.reservation_bytes();
        let (admit, admitted) = flume::bounded(1);
        glommio::spawn_local(async move {
            let admission = intake
                .reserve(reservation_bytes, Some(deadline), || {
                    admit.is_disconnected()
                })
                .await;
            let _ = admit.try_send(admission);
        })
        .detach();
        Box::pin(async move {
            let _abandonment = abandonment;
            let bytes = match admitted
                .recv_async()
                .await
                .map_err(|_| offload_draining())?
            {
                Ok(bytes) => bytes,
                Err(ExtractorError::ClassifierUnavailable { .. }) => return Ok(request.defer()),
                Err(error) => return Err(error),
            };
            if budget.is_spent() {
                return Ok(request.defer());
            }
            let (reply, answer) = flume::bounded(1);
            let queued = Arc::new(Queued {
                id: offload.grouped.push(model, request, budget, reply, bytes),
                queue: Arc::clone(&offload.grouped),
            });
            let lane = Arc::clone(&queued);
            let seat = offload.offload(None, Some(deadline), move |admit| {
                match admit {
                    Admit::Granted => lane.queue.run_batch(lane.id),
                    Admit::Refused(error) => lane.refuse(error),
                }
                Ok(())
            });
            let ended = async {
                if let Err(error) = seat.await {
                    queued.refuse(error);
                }
                std::future::pending::<GroupedAnswer>().await
            };
            let answered = async {
                answer.recv_async().await.unwrap_or_else(|_| {
                    Err(unavailable(
                        "offload_ended",
                        "classifier offload ended before returning a result",
                    ))
                })
            };
            futures_lite::future::or(answered, ended).await
        })
    }

    fn predict_batch(
        &self,
        model: Arc<dyn ClassifierModel>,
        texts: Vec<String>,
        labels: Vec<String>,
    ) -> ClassifiedBatchFuture {
        self.offload_batch(texts, labels, None, move |inputs| {
            model.predict_batch(inputs)
        })
    }

    fn predict_batch_within(
        &self,
        model: Arc<dyn ClassifierModel>,
        texts: Vec<String>,
        labels: Vec<String>,
        budget: ClassifyBudget,
    ) -> ClassifiedOutcomeFuture {
        let deadline = Some(budget.deadline());
        self.offload_batch(texts, labels, deadline, move |inputs| {
            model.predict_batch_within(inputs, &budget)
        })
    }

    fn predict_batch_resumable_within(
        &self,
        model: Arc<dyn ClassifierModel>,
        texts: Vec<String>,
        labels: Vec<String>,
        progress: Vec<Option<ClassifyProgress>>,
        budget: ClassifyBudget,
    ) -> ClassifiedOutcomeFuture {
        let deadline = Some(budget.deadline());
        self.offload_batch(texts, labels, deadline, move |inputs| {
            model.predict_batch_resumable_within(inputs, &progress, &budget)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use brain_extractors::ClassifiedSpan;
    use futures_lite::future::poll_once;

    use super::*;

    struct BlockedClassifier {
        entered: flume::Sender<()>,
        release: flume::Receiver<()>,
    }

    impl ClassifierModel for BlockedClassifier {
        fn predict(
            &self,
            _text: &str,
            _labels: &[&str],
        ) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
            let _ = self.entered.try_send(());
            let _ = self.release.recv();
            Ok(Vec::new())
        }

        fn version(&self) -> &str {
            "blocked-test-classifier"
        }
    }

    struct ProgressEchoClassifier;

    impl ClassifierModel for ProgressEchoClassifier {
        fn predict(
            &self,
            _text: &str,
            _labels: &[&str],
        ) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
            unreachable!("the resumable test calls the progress port")
        }

        fn predict_batch_resumable_within(
            &self,
            inputs: &[(&str, &[&str])],
            progress: &[Option<ClassifyProgress>],
            _budget: &ClassifyBudget,
        ) -> Result<brain_extractors::classifier::model::ClassifyOutcome, ExtractorError> {
            if inputs.len() != progress.len() {
                return Err(ExtractorError::InferenceFailed {
                    reason: "classifier progress row count does not match inputs".into(),
                });
            }
            Ok(
                brain_extractors::classifier::model::ClassifyOutcome::from_progress_rows(
                    inputs.iter().enumerate().map(|(index, _)| {
                        let state = progress[index].clone().expect("fixture progress row");
                        (state.spans().to_vec(), Some(state))
                    }),
                    0,
                ),
            )
        }

        fn version(&self) -> &str {
            "progress-echo"
        }
    }

    #[test]
    fn drain_waits_for_cancelled_prediction_and_refuses_new_work() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                let offload = GlommioClassifierOffload::default();
                let (entered, running) = flume::bounded(1);
                let (release, blocked) = flume::bounded(0);
                let model: Arc<dyn ClassifierModel> = Arc::new(BlockedClassifier {
                    entered,
                    release: blocked,
                });
                let budget = Duration::from_secs(5);
                let predict = || {
                    offload.predict_batch(
                        model.clone(),
                        vec!["Alice".into()],
                        vec!["Person".into()],
                    )
                };

                let prediction = predict();
                glommio::timer::timeout(budget, async {
                    running.recv_async().await.unwrap();
                    Ok(())
                })
                .await
                .expect("the prediction must enter the blocking pool");
                drop(prediction);

                let mut drain = Box::pin(offload.drain());
                let drain_waited = poll_once(&mut drain).await.is_none();
                let rejected = poll_once(predict()).await;
                drop(release);
                if drain_waited {
                    glommio::timer::timeout(budget, async {
                        drain.await;
                        Ok(())
                    })
                    .await
                    .expect("drain must finish once the blocked prediction completes");
                }
                assert!(drain_waited, "drain returned with an active prediction");
                assert_eq!(
                    rejected,
                    Some(Err(unavailable(
                        "offload_draining",
                        "classifier offload is draining"
                    ))),
                );
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn classifier_offload_progress_round_trips_through_blocking_pool() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                let offload = GlommioClassifierOffload::default();
                let model: Arc<dyn ClassifierModel> = Arc::new(ProgressEchoClassifier);
                let labels = vec!["Person".to_owned()];
                let span = ClassifiedSpan {
                    label: "Person".into(),
                    text: "Alice".into(),
                    char_start: 0,
                    char_end: 5,
                    confidence: 0.9,
                };
                let progress = ClassifyProgress::new(
                    "Alice met Bob",
                    &["Person"],
                    "progress-echo",
                    1,
                    2,
                    vec![span.clone()],
                    false,
                );
                let budget = ClassifyBudget::new(
                    std::time::Instant::now() + Duration::from_secs(5),
                    Arc::new(std::sync::atomic::AtomicBool::new(false)),
                );
                let result = offload
                    .predict_batch_resumable_within(
                        model,
                        vec!["Alice met Bob".into()],
                        labels,
                        vec![Some(progress)],
                        budget,
                    )
                    .await
                    .expect("the offloaded result carries its input progress");
                let returned = result.progress(0).expect("partial row progress");
                assert_eq!(returned.next_label_group(), 1);
                assert_eq!(returned.next_window(), 2);
                assert_eq!(returned.spans(), &[span]);
                assert!(returned.matches("Alice met Bob", &["Person"], "progress-echo"));
            })
            .unwrap()
            .join()
            .unwrap();
    }

    fn person_schema() -> brain_core::nodes::assertion_derivation::AssertionSchema {
        use brain_core::nodes::assertion_derivation::{
            AssertionSchema, DetectionLabel, DetectionLabelGroup, DetectionLabelId, LabelGroupKind,
            SchemaGenerationId, SchemaViewLimits,
        };
        AssertionSchema::new(
            SchemaGenerationId::from_bytes([1; 32]),
            vec![DetectionLabelGroup {
                key: "referents".into(),
                kind: LabelGroupKind::Entity,
                labels: vec![DetectionLabel {
                    id: DetectionLabelId(0),
                    key: "person".into(),
                    prompt: "Person".into(),
                    entity_type: Some(brain_core::EntityTypeId::from(1)),
                }]
                .into(),
            }]
            .into(),
            Box::new([]),
            SchemaViewLimits {
                max_entries: 128,
                max_text_bytes: 8192,
            },
        )
        .unwrap()
    }

    fn grouped_request(
        schema: &brain_core::nodes::assertion_derivation::AssertionSchema,
        id: u128,
        text: &str,
        within: Duration,
    ) -> GroupedClassifyRequest {
        GroupedClassifyRequest::new(
            &brain_extractors::framework::assertion_stages::DetectInput {
                memory_id: brain_core::MemoryId::from_raw(id),
                text,
                schema,
                deadline: Instant::now() + within,
                limits: brain_extractors::framework::assertion_stages::DetectLimits {
                    max_group_windows: 8,
                    max_findings: 16,
                },
            },
            None,
        )
        .unwrap()
    }

    /// Answers each request with one finding spanning its whole text, records
    /// the memories of every model call, and holds its first call until
    /// released.
    struct BatchRecorder {
        calls: parking_lot::Mutex<Vec<Vec<u128>>>,
        entered: flume::Sender<()>,
        release: flume::Receiver<()>,
    }

    impl ClassifierModel for BatchRecorder {
        fn predict(
            &self,
            _text: &str,
            _labels: &[&str],
        ) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
            unreachable!("grouped detection calls predict_grouped_many")
        }

        fn predict_grouped_many(
            &self,
            requests: &mut [GroupedClassifyRequest],
            _budget: &ClassifyBudget,
        ) -> Vec<Result<GroupedClassifyOutcome, ExtractorError>> {
            let first = {
                let mut calls = self.calls.lock();
                calls.push(requests.iter().map(|r| r.memory_id().raw()).collect());
                calls.len() == 1
            };
            if first {
                let _ = self.entered.try_send(());
                let _ = self.release.recv();
            }
            requests
                .iter()
                .map(|request| {
                    let end = u32::try_from(request.text().len()).unwrap();
                    Ok(GroupedClassifyOutcome::Complete(vec![vec![
                        brain_core::nodes::assertion_derivation::DetectedMatch {
                            label: request.groups()[0][0].id,
                            span: brain_core::time::Span::new(0, end).unwrap(),
                            score: 0.9,
                        },
                    ]]))
                })
                .collect()
        }

        fn batch_width(&self) -> Option<std::num::NonZeroUsize> {
            std::num::NonZeroUsize::new(16)
        }

        fn version(&self) -> &str {
            "batch-recorder"
        }
    }

    fn recorder() -> (Arc<BatchRecorder>, flume::Receiver<()>, flume::Sender<()>) {
        let (entered, running) = flume::bounded(1);
        let (release, blocked) = flume::bounded(0);
        let model = Arc::new(BatchRecorder {
            calls: parking_lot::Mutex::new(Vec::new()),
            entered,
            release: blocked,
        });
        (model, running, release)
    }

    fn whole_text_end(outcome: GroupedAnswer) -> u32 {
        match outcome {
            Ok(GroupedClassifyOutcome::Complete(groups)) => groups[0][0].span.end(),
            other => panic!("expected findings, got {other:?}"),
        }
    }

    /// Detections that queue while the lane is busy are classified together
    /// in the next model call, and each caller gets its own findings.
    #[test]
    fn detections_waiting_for_a_lane_share_one_model_call() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                let offload = GlommioClassifierOffload::with_lanes(1, usize::MAX);
                let (model, running, release) = recorder();
                let shared: Arc<dyn ClassifierModel> = model.clone();
                let schema = person_schema();
                let detect = |id: u128, text: &str| {
                    offload.predict_grouped(
                        Arc::clone(&shared),
                        grouped_request(&schema, id, text, Duration::from_secs(10)),
                        Arc::new(AtomicBool::new(false)),
                    )
                };
                let first = glommio::spawn_local(detect(1, "Ada")).detach();
                running.recv_async().await.unwrap();
                let waiting = [(2, "Grace"), (3, "Edsger"), (4, "Barbara")]
                    .map(|(id, text)| glommio::spawn_local(detect(id, text)).detach());
                glommio::timer::sleep(Duration::from_millis(50)).await;
                drop(release);
                assert_eq!(whole_text_end(first.await.unwrap()), 3);
                for (task, text) in waiting.into_iter().zip(["Grace", "Edsger", "Barbara"]) {
                    let end = whole_text_end(task.await.unwrap());
                    assert_eq!(
                        end as usize,
                        text.len(),
                        "{text} got another memory's findings"
                    );
                }
                assert_eq!(*model.calls.lock(), vec![vec![1], vec![2, 3, 4]]);
                assert_eq!(offload.grouped.jobs.lock().len(), 0);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn grouped_intake_waits_for_reserved_bytes_to_be_released() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                let (model, running, release) = recorder();
                let schema = person_schema();
                let request = |id| grouped_request(&schema, id, "Unit", Duration::from_secs(5));
                let offload =
                    GlommioClassifierOffload::with_lanes(1, request(1).reservation_bytes());
                let detect = |id| {
                    offload.predict_grouped(
                        model.clone(),
                        request(id),
                        Arc::new(AtomicBool::new(false)),
                    )
                };
                let first = glommio::spawn_local(detect(1)).detach();
                running.recv_async().await.unwrap();
                let next = glommio::spawn_local(detect(2)).detach();
                glommio::timer::sleep(Duration::from_millis(10)).await;
                assert_eq!(offload.intake.bytes.available_permits(), 0);
                assert!(offload.grouped.jobs.lock().is_empty());
                drop(release);
                assert_eq!(whole_text_end(first.await.unwrap()), 4);
                assert_eq!(whole_text_end(next.await.unwrap()), 4);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    /// A caller that leaves takes its waiting request out of the queue, and a
    /// request whose own admission is refused is answered by that refusal
    /// without disturbing the others.
    #[test]
    fn a_departed_or_refused_detection_leaves_the_queue_and_the_rest_are_classified() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                let offload = GlommioClassifierOffload::with_lanes(1, usize::MAX);
                let (model, running, release) = recorder();
                let shared: Arc<dyn ClassifierModel> = model.clone();
                let schema = person_schema();
                let detect = |id: u128, text: &str, within: Duration| {
                    offload.predict_grouped(
                        Arc::clone(&shared),
                        grouped_request(&schema, id, text, within),
                        Arc::new(AtomicBool::new(false)),
                    )
                };
                let long = Duration::from_secs(10);
                let first = glommio::spawn_local(detect(1, "Ada", long)).detach();
                running.recv_async().await.unwrap();
                let departed = detect(2, "Grace", long);
                let refused =
                    glommio::spawn_local(detect(3, "Edsger", Duration::from_millis(150))).detach();
                let kept = glommio::spawn_local(detect(4, "Barbara", long)).detach();
                glommio::timer::sleep(Duration::from_millis(20)).await;
                drop(departed);
                assert!(matches!(
                    refused.await.unwrap(),
                    Ok(GroupedClassifyOutcome::Deferred(_))
                ));
                drop(release);
                assert_eq!(whole_text_end(first.await.unwrap()), 3);
                assert_eq!(whole_text_end(kept.await.unwrap()), 7);
                assert_eq!(*model.calls.lock(), vec![vec![1], vec![4]]);
                assert_eq!(offload.grouped.jobs.lock().len(), 0);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    /// Classifies one request per model call, each after `call` of work, and
    /// answers it with one finding spanning its whole text.
    struct OnePerCall {
        call: Duration,
    }

    impl ClassifierModel for OnePerCall {
        fn predict(
            &self,
            _text: &str,
            _labels: &[&str],
        ) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
            unreachable!("grouped detection calls predict_grouped_many")
        }

        fn predict_grouped_many(
            &self,
            requests: &mut [GroupedClassifyRequest],
            _budget: &ClassifyBudget,
        ) -> Vec<Result<GroupedClassifyOutcome, ExtractorError>> {
            std::thread::sleep(self.call);
            requests
                .iter()
                .map(|request| {
                    let end = u32::try_from(request.text().len()).unwrap();
                    Ok(GroupedClassifyOutcome::Complete(vec![vec![
                        brain_core::nodes::assertion_derivation::DetectedMatch {
                            label: request.groups()[0][0].id,
                            span: brain_core::time::Span::new(0, end).unwrap(),
                            score: 0.9,
                        },
                    ]]))
                })
                .collect()
        }

        fn version(&self) -> &str {
            "one-per-call"
        }
    }

    /// A lane run classifies the request its admission was won for, even
    /// when an older request waits, and runs nothing once that request has
    /// left the queue.
    #[test]
    fn a_lane_run_classifies_the_request_its_admission_was_won_for() {
        let queue = GroupedQueue::default();
        let model: Arc<dyn ClassifierModel> = Arc::new(OnePerCall {
            call: Duration::ZERO,
        });
        let schema = person_schema();
        let within = Duration::from_secs(10);
        let seats = Arc::new(Semaphore::new(2));
        let push = |id: u128, text: &str| {
            let request = grouped_request(&schema, id, text, within);
            let budget = ClassifyBudget::new(request.deadline(), Arc::new(AtomicBool::new(false)));
            let (reply, answer) = flume::bounded(1);
            (
                queue.push(
                    Arc::clone(&model),
                    request,
                    budget,
                    reply,
                    Arc::clone(&seats).try_acquire_owned().unwrap(),
                ),
                answer,
            )
        };
        let (older, older_answer) = push(1, "Ada");
        let (younger, younger_answer) = push(2, "Grace");

        queue.run_batch(younger);
        assert_eq!(whole_text_end(younger_answer.try_recv().unwrap()), 5);
        assert!(
            older_answer.try_recv().is_err(),
            "the older request still waits"
        );
        assert_eq!(queue.jobs.lock().len(), 1);

        queue.run_batch(younger);
        assert!(
            older_answer.try_recv().is_err(),
            "a spent admission runs nothing"
        );
        assert_eq!(queue.jobs.lock().len(), 1);

        queue.run_batch(older);
        assert_eq!(whole_text_end(older_answer.try_recv().unwrap()), 3);
        assert_eq!(queue.jobs.lock().len(), 0);
    }

    /// Under a backlog deeper than one admission poll, admissions win the one
    /// lane in any order, and every request is still answered before its
    /// deadline with nothing left queued.
    #[test]
    fn every_grouped_detection_is_answered_when_admissions_win_lanes_out_of_arrival_order() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                let offload = Arc::new(GlommioClassifierOffload::with_lanes(1, usize::MAX));
                // One call takes a sixth of an admission poll, so the 200
                // requests below queue several polls deep.
                let model: Arc<dyn ClassifierModel> = Arc::new(OnePerCall {
                    call: ADMISSION_POLL / 6,
                });
                let schema = Arc::new(person_schema());
                let requests: u64 = 200;
                let arrivals = Duration::from_secs(1);
                let deadline = Duration::from_secs(30);
                let mut tasks = Vec::new();
                for i in 0..requests {
                    let (offload, model, schema) = (offload.clone(), model.clone(), schema.clone());
                    // Arrivals scattered over `arrivals` by a multiplicative hash.
                    let at = arrivals.mul_f64(((i * 2_654_435_761) % 1_000_000) as f64 / 1e6);
                    tasks.push(
                        glommio::spawn_local(async move {
                            glommio::timer::sleep(at).await;
                            let answered =
                                glommio::timer::timeout(deadline + Duration::from_secs(2), async {
                                    Ok(offload
                                        .predict_grouped(
                                            model,
                                            grouped_request(
                                                &schema,
                                                u128::from(i) + 1,
                                                "Ada",
                                                deadline,
                                            ),
                                            Arc::new(AtomicBool::new(false)),
                                        )
                                        .await)
                                })
                                .await;
                            (i, answered)
                        })
                        .detach(),
                    );
                }
                let mut unanswered = Vec::new();
                for task in tasks {
                    let (i, answered) = task.await.unwrap();
                    match answered {
                        Ok(answer) => assert_eq!(whole_text_end(answer), 3, "request {i}"),
                        Err(_) => unanswered.push(i),
                    }
                }
                assert!(
                    unanswered.is_empty(),
                    "{} of {requests} requests were never answered: {unanswered:?}",
                    unanswered.len()
                );
                assert_eq!(offload.grouped.jobs.lock().len(), 0);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    struct QuickClassifier;

    impl ClassifierModel for QuickClassifier {
        fn predict(
            &self,
            _text: &str,
            _labels: &[&str],
        ) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
            Ok(Vec::new())
        }

        fn version(&self) -> &str {
            "quick-test-classifier"
        }
    }

    /// A classification waiting on the extraction worker holds a classifier
    /// lane, never a lane of the shard's blocking pool: storage work on a pool
    /// that keeps one lane still runs at once.
    #[test]
    fn storage_work_runs_while_every_classifier_lane_is_busy() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                assert!(brain_blocking::install(brain_blocking::Pool::new(
                    brain_core::bounds::BlockingLanes::for_machine(Some(1), 1),
                    "blk-storage",
                ))
                .is_ok());
                let offload = GlommioClassifierOffload::with_lanes(1, usize::MAX);
                let (entered, running) = flume::bounded(1);
                let (release, blocked) = flume::bounded(0);
                let model: Arc<dyn ClassifierModel> = Arc::new(BlockedClassifier {
                    entered,
                    release: blocked,
                });
                let prediction = glommio::spawn_local(offload.predict_batch(
                    model,
                    vec!["Alice".into()],
                    vec!["Person".into()],
                ))
                .detach();
                running.recv_async().await.unwrap();
                let started = std::time::Instant::now();
                glommio::timer::timeout(Duration::from_secs(2), async {
                    brain_blocking::spawn(|| ()).await;
                    Ok(())
                })
                .await
                .expect("storage work must not wait for the classifier");
                let waited = started.elapsed();
                drop(release);
                prediction.await.expect("joined").expect("classified");
                assert!(waited < Duration::from_millis(200), "waited {waited:?}");
            })
            .unwrap()
            .join()
            .unwrap();
    }

    /// With every lane busy, the next classification waits for a lane and
    /// is classified once one frees, instead of being refused.
    #[test]
    fn a_full_classifier_queues_the_next_job_until_a_lane_frees() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                let offload = GlommioClassifierOffload::with_lanes(1, usize::MAX);
                let (entered, running) = flume::bounded(1);
                let (release, blocked) = flume::bounded(0);
                let blocked_model: Arc<dyn ClassifierModel> = Arc::new(BlockedClassifier {
                    entered,
                    release: blocked,
                });
                let first = glommio::spawn_local(offload.predict_batch(
                    blocked_model,
                    vec!["Alice".into()],
                    vec!["Person".into()],
                ))
                .detach();
                running.recv_async().await.unwrap();
                let quick: Arc<dyn ClassifierModel> = Arc::new(QuickClassifier);
                let budget = ClassifyBudget::new(
                    std::time::Instant::now() + Duration::from_secs(5),
                    Arc::new(AtomicBool::new(false)),
                );
                let mut second = offload.predict_batch_within(
                    quick,
                    vec!["Bob".into()],
                    vec!["Person".into()],
                    budget,
                );
                glommio::timer::sleep(Duration::from_millis(150)).await;
                assert!(
                    poll_once(&mut second).await.is_none(),
                    "the second job waits for the busy lane"
                );
                drop(release);
                first.await.expect("joined").expect("classified");
                glommio::timer::timeout(Duration::from_secs(2), async {
                    second.await.expect("queued job is classified, not refused");
                    Ok(())
                })
                .await
                .expect("the queued job runs once the lane frees");
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
