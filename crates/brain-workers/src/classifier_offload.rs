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
//! admission, and whichever admission wins a lane classifies every queued
//! request that shares its model in one model call ([`GroupedQueue`]).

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
use tracing::Instrument;

type OffloadFuture<T> = Pin<Box<dyn Future<Output = Result<T, ExtractorError>> + Send + 'static>>;

type LaneJob = Box<dyn FnOnce() + Send + 'static>;

/// How often a job waiting for a lane checks whether its caller is gone.
const ADMISSION_POLL: Duration = Duration::from_millis(100);

/// Runs admitted classifier work on the shard's classifier lanes.
#[derive(Debug)]
pub struct GlommioClassifierOffload {
    admission: Arc<Mutex<Admission>>,
    active: flume::Receiver<()>,
    /// One token per free lane; a job holds one from admission to its answer.
    seats: flume::Receiver<()>,
    lanes: flume::Sender<LaneJob>,
    grouped: Arc<GroupedQueue>,
}

type GroupedAnswer = Result<GroupedClassifyOutcome, ExtractorError>;

/// Grouped detection requests waiting for a lane, in arrival order.
///
/// A lane that runs a batch takes the oldest waiting request and every later
/// one that shares its model, up to the model's batch width and one classifier
/// frame of request bytes, and classifies them in one model call. Each request
/// is answered exactly once: by the batch that took it, by its own refused
/// admission, or not at all once its caller has gone.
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
    ) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.jobs.lock().push_back(GroupedJob {
            id,
            model,
            request,
            budget,
            reply,
        });
        id
    }

    fn take(&self, id: u64) -> Option<GroupedJob> {
        let mut jobs = self.jobs.lock();
        let index = jobs.iter().position(|job| job.id == id)?;
        jobs.remove(index)
    }

    /// The oldest waiting request and the later ones that may share its call.
    fn take_batch(&self) -> Vec<GroupedJob> {
        let mut jobs = self.jobs.lock();
        let Some(first) = jobs.pop_front() else {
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
        batch
    }

    /// Classify one batch on the calling lane and answer every request in it.
    fn run_batch(&self) {
        let mut live = Vec::new();
        for mut job in self.take_batch() {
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
            .map(|job| (job.request, (job.budget, job.reply)))
            .unzip();
        // A lone request runs under its own budget, so its caller's cancel
        // stops the call; a shared batch runs until its latest deadline.
        let budget = match answers.as_slice() {
            [(own, _)] => own.clone(),
            _ => ClassifyBudget::new(deadline, Arc::new(AtomicBool::new(false))),
        };
        let outcomes = model.predict_grouped_many(&mut requests, &budget);
        for ((mut request, (budget, reply)), outcome) in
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
    max_bytes: usize,
    bytes: usize,
}

struct Reservation {
    admission: Arc<Mutex<Admission>>,
    bytes: usize,
}

struct Admitted {
    active: flume::Sender<()>,
    reservation: Reservation,
}

/// What admission decided for one job.
enum Admit {
    Granted,
    Refused(ExtractorError),
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut admission = self.admission.lock();
        admission.bytes -= self.bytes;
        let _ = admission.seats.try_send(());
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
                max_bytes,
                bytes: 0,
            })),
            active,
            seats,
            lanes: jobs,
            grouped: Arc::default(),
        }
    }

    /// Close admission and wait for all admitted work to finish.
    pub async fn drain(&self) {
        drop(self.admission.lock().open.take());
        let _ = self.active.recv_async().await;
    }

    /// Take a lane once one is free, or refuse when `deadline` passes first or
    /// the caller has gone (`gone`).
    async fn admit(
        admission: Arc<Mutex<Admission>>,
        seats: flume::Receiver<()>,
        bytes: usize,
        deadline: Option<Instant>,
        gone: impl Fn() -> bool,
    ) -> Result<Admitted, ExtractorError> {
        {
            let admission = admission.lock();
            if admission.open.is_none() {
                return Err(unavailable(
                    "offload_draining",
                    "classifier offload is draining",
                ));
            }
            if bytes > admission.max_bytes {
                return Err(ExtractorError::ResourceLimit {
                    index: 0,
                    limit: "classifier offload bytes",
                });
            }
        }
        loop {
            let slice = match deadline {
                Some(deadline) => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return Err(unavailable(
                            "overloaded",
                            "no classifier lane freed before the deadline",
                        ));
                    }
                    remaining.min(ADMISSION_POLL)
                }
                None => ADMISSION_POLL,
            };
            let seated = futures_lite::future::or(async { seats.recv_async().await.ok() }, async {
                glommio::timer::sleep(slice).await;
                None
            })
            .await;
            if seated.is_none() {
                if gone() {
                    return Err(unavailable(
                        "offload_abandoned",
                        "the caller left the queue",
                    ));
                }
                continue;
            }
            let mut held = admission.lock();
            let Some(active) = held.open.clone() else {
                let _ = held.seats.try_send(());
                return Err(unavailable(
                    "offload_draining",
                    "classifier offload is draining",
                ));
            };
            if bytes > held.max_bytes - held.bytes {
                let _ = held.seats.try_send(());
                return Err(unavailable(
                    "overloaded",
                    "classifier offload bytes are occupied",
                ));
            }
            held.bytes += bytes;
            drop(held);
            return Ok(Admitted {
                active,
                reservation: Reservation {
                    admission: Arc::clone(&admission),
                    bytes,
                },
            });
        }
    }

    /// Queue `run` for a lane: admission waits for a free lane until
    /// `deadline`, then `run(Admit::Granted)` runs on that lane. A refused
    /// admission answers `run(Admit::Refused(_))` on the shard instead.
    fn offload<T: Send + 'static>(
        &self,
        bytes: usize,
        deadline: Option<Instant>,
        run: impl FnOnce(Admit) -> Result<T, ExtractorError> + Send + 'static,
    ) -> OffloadFuture<T> {
        let (tx, rx) = flume::bounded::<(Result<T, ExtractorError>, Option<Reservation>)>(1);
        let admission = Arc::clone(&self.admission);
        let seats = self.seats.clone();
        let lanes = self.lanes.clone();
        let span = tracing::Span::current();
        let queue = async move {
            let watched = tx.clone();
            let admitted = Self::admit(admission, seats, bytes, deadline, move || {
                watched.is_disconnected()
            })
            .await;
            match admitted {
                Err(error) => {
                    let _ = tx.try_send((run(Admit::Refused(error)), None));
                }
                Ok(Admitted {
                    active,
                    reservation,
                }) => {
                    let job: LaneJob = Box::new(move || {
                        let classified = span.in_scope(|| run(Admit::Granted));
                        let _ = tx.try_send((classified, Some(reservation)));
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
            let (classified, _reservation) = rx.recv_async().await.map_err(|_| {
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
        self.offload(bytes, deadline, move |admit| match admit {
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

impl ClassifierOffload for GlommioClassifierOffload {
    /// The request queues, then waits for a lane until its deadline. The
    /// admission that wins a lane runs one batch from the queue, which may or
    /// may not include its own request; the caller's answer comes from
    /// whichever batch took its request.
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
        let bytes = request.reservation_bytes();
        let deadline = request.deadline();
        let (reply, answer) = flume::bounded(1);
        let queued = Arc::new(Queued {
            id: self.grouped.push(model, request, budget, reply),
            queue: Arc::clone(&self.grouped),
        });
        let lane = Arc::clone(&queued);
        let seat = self.offload(bytes, Some(deadline), move |admit| {
            match admit {
                Admit::Granted => lane.queue.run_batch(),
                Admit::Refused(error) => lane.refuse(error),
            }
            Ok(())
        });
        Box::pin(async move {
            let _abandonment = abandonment;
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
