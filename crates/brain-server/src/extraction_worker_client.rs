use std::io::{self, Cursor, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::nodes::assertion_derivation::{DetectedMatch, DetectedSpans, DetectionLabelId};
use brain_core::time::Span as SourceSpan;
use brain_core::MemoryId;
use brain_extractors::classifier::config::ClassifierDetectionConfig;
use brain_extractors::classifier::model::{
    ClassifyBudget, ClassifyOutcome, ClassifyProgress, GroupedClassifyOutcome,
    GroupedClassifyRequest,
};
use brain_extractors::framework::assertion_stages::{DetectInput, StageOutput};
use brain_extractors::{ClassifiedSpan, ClassifierModel, ExtractorError};
use parking_lot::{Condvar, Mutex};
use serde::{Deserialize, Serialize};
use socket2::{Domain, SockAddr, Socket, Type};
use tracing::Instrument;

#[cfg(test)]
mod tests;

use crate::config::ExtractionWorkerConfig;
use crate::metrics::counter::Counter;
use crate::metrics::exposition::{emit_header, emit_histogram, emit_scalar};
use crate::metrics::histogram::Histogram;

use brain_core::extraction_worker::{MAX_BATCH_LABELS, MAX_FRAME, MAX_MEMORY_LABELS};
const LIVENESS_TIMEOUT: Duration = Duration::from_secs(1);
const RESTART_BACKOFF: Duration = Duration::from_millis(250);
const MAX_RESTART_BACKOFF: Duration = Duration::from_secs(8);

fn next_backoff(delay: Duration) -> Duration {
    (delay * 2).clamp(RESTART_BACKOFF, MAX_RESTART_BACKOFF)
}

#[derive(Serialize)]
struct Request<'a> {
    batch_id: u64,
    model: &'a str,
    threshold: f32,
    items: Vec<Input<'a>>,
}

#[derive(Serialize)]
struct TimedRequest<'a> {
    #[serde(flatten)]
    request: &'a Request<'a>,
    timeout_ms: u32,
}

#[derive(Serialize)]
struct Input<'a> {
    #[serde(with = "serde_bytes")]
    memory_id: [u8; 16],
    text: &'a str,
    groups: Vec<LabelGroup<'a>>,
    /// The most findings this memory's answer may carry; never sent.
    #[serde(skip)]
    max_findings: usize,
}

#[derive(Serialize)]
struct LabelGroup<'a> {
    group_id: u16,
    labels: Vec<Label<'a>>,
}

#[derive(Serialize)]
struct Label<'a> {
    label_id: u16,
    prompt: &'a str,
}

impl Input<'_> {
    fn frame_bytes(&self) -> usize {
        self.groups
            .iter()
            .fold(64_usize.saturating_add(self.text.len()), |bytes, group| {
                group
                    .labels
                    .iter()
                    .fold(bytes.saturating_add(32), |bytes, label| {
                        bytes.saturating_add(32).saturating_add(label.prompt.len())
                    })
            })
    }
}

impl<'a> Input<'a> {
    fn new(
        id: MemoryId,
        text: &'a str,
        groups: impl IntoIterator<Item = impl IntoIterator<Item = Label<'a>>>,
    ) -> Result<Self, ExtractorError> {
        let mut remaining = MAX_MEMORY_LABELS;
        let mut input = Self {
            memory_id: id.raw().to_be_bytes(),
            text,
            groups: Vec::new(),
            max_findings: usize::MAX,
        };
        let limit = || ExtractorError::ResourceLimit {
            index: 0,
            limit: "classifier memory labels",
        };
        for group in groups {
            let mut labels = Vec::new();
            for label in group {
                remaining = remaining.checked_sub(1).ok_or_else(limit)?;
                labels.push(label);
            }
            if labels.is_empty() {
                remaining = remaining.checked_sub(1).ok_or_else(limit)?;
            }
            input.groups.push(LabelGroup {
                group_id: input.groups.len() as u16,
                labels,
            });
        }
        Ok(input)
    }

    /// A memory's grouped detection request as one frame item.
    fn grouped(request: &'a GroupedClassifyRequest) -> Result<Self, ExtractorError> {
        let mut input = Self::new(
            request.memory_id(),
            request.text(),
            request.groups().iter().map(|group| {
                group.iter().map(|label| Label {
                    label_id: label.id.0,
                    prompt: &label.prompt,
                })
            }),
        )?;
        input.max_findings = request.max_findings();
        Ok(input)
    }

    fn label_count(&self) -> usize {
        self.groups.iter().map(|group| group.labels.len()).sum()
    }

    fn single_group(
        id: MemoryId,
        text: &'a str,
        prompts: &'a [&'a str],
    ) -> Result<Self, ExtractorError> {
        let labels = prompts.iter().enumerate().map(|(index, prompt)| Label {
            label_id: index as u16,
            prompt,
        });
        Self::new(id, text, (!prompts.is_empty()).then_some(labels))
    }
}

#[cfg_attr(test, derive(Serialize))]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Response {
    batch_id: u64,
    ok: Option<Success>,
    err: Option<Failure>,
}

#[cfg_attr(test, derive(Serialize))]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Success {
    items: Vec<Output>,
}

#[cfg_attr(test, derive(Serialize))]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Output {
    #[serde(with = "serde_bytes")]
    memory_id: [u8; 16],
    groups: Vec<GroupOutput>,
}

#[cfg_attr(test, derive(Serialize))]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GroupOutput {
    group_id: u16,
    #[cfg_attr(test, serde(skip_serializing_if = "Option::is_none"))]
    spans: Option<Vec<Span>>,
    #[cfg_attr(test, serde(skip_serializing_if = "Option::is_none"))]
    err: Option<Failure>,
}

#[cfg_attr(test, derive(Serialize))]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Span {
    start: u32,
    end: u32,
    label_id: u16,
    score: f32,
}

#[cfg_attr(test, derive(Serialize))]
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Code {
    Overloaded,
    Deadline,
    MemoryLimit,
    BadRequest,
    Internal,
    ModelUnavailable,
}

impl Code {
    fn as_str(self) -> &'static str {
        match self {
            Self::Overloaded => "overloaded",
            Self::Deadline => "deadline",
            Self::MemoryLimit => "memory_limit",
            Self::BadRequest => "bad_request",
            Self::Internal => "internal",
            Self::ModelUnavailable => "model_unavailable",
        }
    }
}

#[cfg_attr(test, derive(Serialize))]
#[derive(Deserialize)]
struct Failure {
    code: Code,
    retryable: bool,
    #[serde(rename = "message")]
    _message: String,
}

impl Failure {
    fn into_error(self, subject: &str) -> ExtractorError {
        // Classifier messages cross a process boundary and may contain input text.
        let reason = format!("worker rejected {subject} ({})", self.code.as_str());
        if self.retryable && !matches!(self.code, Code::ModelUnavailable) {
            unavailable(self.code.as_str(), reason)
        } else {
            ExtractorError::InferenceFailed { reason }
        }
    }
}

fn unavailable(code: &'static str, reason: impl Into<String>) -> ExtractorError {
    ExtractorError::ClassifierUnavailable {
        code,
        reason: reason.into(),
    }
}

pub struct ExtractionWorkerMetrics {
    up: AtomicBool,
    unavailable: AtomicBool,
    admission_path: std::sync::OnceLock<PathBuf>,
    admission_snapshot: Mutex<[u64; 12]>,
    active: AtomicUsize,
    starts: Counter,
    restarts: Counter,
    model_load_failures: Counter,
    progress_stalls: Counter,
    batch_splits: Counter,
    batches: Histogram,
}

impl ExtractionWorkerMetrics {
    pub fn new() -> Self {
        Self {
            up: AtomicBool::new(false),
            unavailable: AtomicBool::new(false),
            admission_path: std::sync::OnceLock::new(),
            admission_snapshot: Mutex::default(),
            active: AtomicUsize::new(0),
            starts: Counter::new(),
            restarts: Counter::new(),
            model_load_failures: Counter::new(),
            progress_stalls: Counter::new(),
            batch_splits: Counter::new(),
            batches: Histogram::new_default_ms(),
        }
    }

    fn report_availability(&self, result: &Result<Success, ExchangeError>) {
        match result {
            Err(ExchangeError::Classifier(ExtractorError::ClassifierUnavailable {
                code, ..
            })) => {
                if !self.unavailable.swap(true, Relaxed) {
                    tracing::warn!(code, "extraction worker unavailable");
                }
            }
            Ok(_) => {
                if self.unavailable.swap(false, Relaxed) {
                    tracing::info!("extraction worker recovered");
                }
            }
            Err(_) => {}
        }
    }

    fn refresh_admission(&self) {
        use std::os::unix::fs::FileExt;

        let Some(path) = self.admission_path.get() else {
            return;
        };
        let mut bytes = [0; 96];
        match std::fs::File::open(path).and_then(|file| file.read_exact_at(&mut bytes, 0)) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => return,
            Err(error) => {
                tracing::debug!(%error, "extraction admission metrics unavailable");
                return;
            }
        }
        let mut snapshot = self.admission_snapshot.lock();
        for (index, (word, bytes)) in snapshot
            .iter_mut()
            .zip(bytes.as_chunks::<8>().0)
            .enumerate()
        {
            let value = u64::from_le_bytes(*bytes);
            *word = if index == 0 {
                value
            } else {
                (*word).max(value)
            };
        }
    }

    fn expose_admission(&self, out: &mut String) {
        use std::fmt::Write as _;

        const BOUNDS_MS: [u32; 8] = [1, 5, 25, 100, 500, 1000, 5000, 30_000];
        let words = *self.admission_snapshot.lock();
        let in_flight = if self.active.load(Relaxed) == 0 {
            0
        } else {
            words[0]
        };
        emit_header(
            out,
            "brain_extraction_worker_windows_in_flight",
            "Encoder windows currently running.",
            "gauge",
        );
        emit_scalar(out, "brain_extraction_worker_windows_in_flight", in_flight);
        emit_header(
            out,
            "brain_extraction_worker_window_refusals_total",
            "Windows too large to admit on their own.",
            "counter",
        );
        emit_scalar(
            out,
            "brain_extraction_worker_window_refusals_total",
            words[1],
        );
        emit_header(
            out,
            "brain_extraction_worker_admission_wait_ms",
            "Time a window waited for activation memory and a compute thread.",
            "histogram",
        );
        for (bound, count) in BOUNDS_MS.into_iter().zip(words[4..].iter()) {
            writeln!(
                out,
                "brain_extraction_worker_admission_wait_ms_bucket{{le=\"{bound}\"}} {count}"
            )
            .expect("write to string");
        }
        writeln!(
            out,
            "brain_extraction_worker_admission_wait_ms_bucket{{le=\"+Inf\"}} {}",
            words[2]
        )
        .expect("write to string");
        emit_scalar(
            out,
            "brain_extraction_worker_admission_wait_ms_count",
            words[2],
        );
        writeln!(
            out,
            "brain_extraction_worker_admission_wait_ms_sum {}",
            words[3] as f64 / 1000.0
        )
        .expect("write to string");
    }

    pub fn expose(&self, out: &mut String) {
        self.expose_admission(out);
        emit_header(
            out,
            "brain_extraction_worker_up",
            "Whether the extraction worker has loaded its model and is serving.",
            "gauge",
        );
        emit_scalar(
            out,
            "brain_extraction_worker_up",
            u64::from(self.up.load(Relaxed)),
        );
        emit_header(
            out,
            "brain_extraction_worker_cold_starts_total",
            "Classifier worker process starts.",
            "counter",
        );
        emit_scalar(
            out,
            "brain_extraction_worker_cold_starts_total",
            self.starts.get(),
        );
        emit_header(
            out,
            "brain_extraction_worker_restarts_total",
            "Classifier worker process starts after a fault.",
            "counter",
        );
        emit_scalar(
            out,
            "brain_extraction_worker_restarts_total",
            self.restarts.get(),
        );
        emit_header(
            out,
            "brain_extraction_worker_model_load_failures_total",
            "Classifier batches rejected because the worker model could not load.",
            "counter",
        );
        emit_scalar(
            out,
            "brain_extraction_worker_model_load_failures_total",
            self.model_load_failures.get(),
        );
        emit_header(
            out,
            "brain_extraction_worker_progress_stalls_total",
            "Classifier exchanges that exceeded the idle deadline.",
            "counter",
        );
        emit_scalar(
            out,
            "brain_extraction_worker_progress_stalls_total",
            self.progress_stalls.get(),
        );
        emit_header(
            out,
            "brain_extraction_worker_batch_splits_total",
            "Timed-out classifier batches split before retry.",
            "counter",
        );
        emit_scalar(
            out,
            "brain_extraction_worker_batch_splits_total",
            self.batch_splits.get(),
        );
        emit_header(
            out,
            "brain_extraction_worker_batch_ms",
            "Classifier batch latency in milliseconds.",
            "histogram",
        );
        emit_histogram(out, "brain_extraction_worker_batch_ms", "", &self.batches);
    }
}

struct Worker {
    child: Child,
    generation: u64,
    /// The worker was killed after a failure whose restart is already
    /// scheduled; reaping it schedules nothing further.
    retiring: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RestartCause {
    ProcessFault,
    ModelUnavailable,
}

/// A start refused because the worker is restarting after a failure: the
/// failure's cause and the backoff left before the restart may run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RestartBackoff {
    cause: RestartCause,
    retry_after: Duration,
}

impl RestartBackoff {
    /// A process fault leaves the classifier unavailable; an unavailable
    /// model fails the inference. Both name the backoff left.
    fn into_error(self) -> ExtractorError {
        let retry_after_ms = self.retry_after.as_millis();
        match self.cause {
            RestartCause::ProcessFault => unavailable(
                "internal",
                format!("classifier restarting; retry after {retry_after_ms} ms"),
            ),
            RestartCause::ModelUnavailable => ExtractorError::InferenceFailed {
                reason: format!("worker model restarting; retry after {retry_after_ms} ms"),
            },
        }
    }
}

struct RestartPolicy {
    retry: Option<(Instant, RestartCause)>,
    process_delay: Duration,
    model_delay: Duration,
}

impl Default for RestartPolicy {
    fn default() -> Self {
        Self {
            retry: None,
            process_delay: Duration::ZERO,
            model_delay: RESTART_BACKOFF,
        }
    }
}

impl RestartPolicy {
    fn failed(&mut self, now: Instant, cause: RestartCause) {
        let delay = match cause {
            RestartCause::ProcessFault => &mut self.process_delay,
            RestartCause::ModelUnavailable => &mut self.model_delay,
        };
        self.retry = Some((now + *delay, cause));
        *delay = next_backoff(*delay);
    }

    /// Refuses a start until the scheduled restart is due.
    fn check(&self, now: Instant) -> Result<(), RestartBackoff> {
        match self.retry {
            Some((at, cause)) if now < at => Err(RestartBackoff {
                cause,
                retry_after: at - now,
            }),
            _ => Ok(()),
        }
    }

    fn restarting(&self) -> bool {
        self.retry.is_some()
    }

    fn succeeded(&mut self) {
        *self = Self::default();
    }
}

#[derive(Default)]
struct Process {
    worker: Option<Worker>,
    generation: u64,
    restart: RestartPolicy,
}

impl Process {
    fn record_failure(&mut self, cause: RestartCause) {
        self.restart.failed(Instant::now(), cause);
    }

    /// Kills the current worker after an observed failure and schedules its
    /// restart from this moment.
    fn retire(&mut self, cause: RestartCause) -> io::Result<()> {
        let worker = self.worker.as_mut().expect("current worker generation");
        if !worker.retiring {
            worker.child.kill()?;
            worker.retiring = true;
            self.record_failure(cause);
        }
        Ok(())
    }

    fn refresh(&mut self, metrics: &ExtractionWorkerMetrics) -> io::Result<()> {
        let Some(worker) = self.worker.as_mut() else {
            return Ok(());
        };
        if let Some(status) = worker.child.try_wait()? {
            let retired = worker.retiring;
            self.worker = None;
            metrics.up.store(false, Relaxed);
            if !retired && !status.success() {
                self.record_failure(RestartCause::ProcessFault);
                tracing::warn!(exit_code = status.code(), "extraction worker exited");
            }
        }
        Ok(())
    }

    fn stop(&mut self) {
        if let Some(worker) = self.worker.as_mut() {
            if let Err(error) = worker.child.kill() {
                tracing::debug!(%error, "extraction worker signal failed");
            }
        }
    }
}

struct Inner {
    config: ExtractionWorkerConfig,
    model_identity: String,
    command: Mutex<Command>,
    socket: PathBuf,
    process: Mutex<Process>,
    metrics: Arc<ExtractionWorkerMetrics>,
    next_batch: AtomicU64,
    /// Held while a caller checks for a free exchange seat and while a
    /// leaving exchange announces one, so no announcement is missed.
    seats: Mutex<()>,
    seat_freed: Condvar,
}

impl Drop for Inner {
    fn drop(&mut self) {
        let process = self.process.get_mut();
        process.stop();
        if let Some(worker) = process.worker.as_mut() {
            if let Err(error) = worker.child.wait() {
                tracing::warn!(%error, "extraction worker could not be reaped");
            }
        }
        self.metrics.up.store(false, Relaxed);
    }
}

/// One of the worker's `max_inflight_batches` exchange seats.
struct Admission<'a>(&'a Inner);

impl Drop for Admission<'_> {
    fn drop(&mut self) {
        self.0.metrics.active.fetch_sub(1, Relaxed);
        let _seats = self.0.seats.lock();
        self.0.seat_freed.notify_one();
    }
}

#[derive(Debug)]
enum ExchangeError {
    ProgressStall,
    BatchDeadline,
    Classifier(ExtractorError),
}

impl ExchangeError {
    fn into_error(self) -> ExtractorError {
        match self {
            Self::ProgressStall => unavailable("progress_stall", "classifier made no progress"),
            Self::BatchDeadline => unavailable("batch_deadline", "classifier batch budget elapsed"),
            Self::Classifier(error) => error,
        }
    }
}

impl From<ExtractorError> for ExchangeError {
    fn from(error: ExtractorError) -> Self {
        Self::Classifier(error)
    }
}

impl Inner {
    fn start(&self, deadline: Instant) -> Result<u64, ExtractorError> {
        let internal = |error: io::Error| unavailable("internal", error.to_string());
        let mut process = loop {
            remaining(deadline).map_err(internal)?;
            let mut process = self.process.lock();
            process.refresh(&self.metrics).map_err(internal)?;
            match &process.worker {
                Some(worker) if !worker.retiring => return Ok(worker.generation),
                Some(_) => {
                    drop(process);
                    std::thread::sleep(
                        remaining(deadline)
                            .map_err(internal)?
                            .min(Duration::from_millis(1)),
                    );
                }
                None => break process,
            }
        };
        process
            .restart
            .check(Instant::now())
            .map_err(RestartBackoff::into_error)?;
        let restarting = process.restart.restarting();
        match self.command.lock().spawn() {
            Ok(child) => {
                process.generation = process.generation.wrapping_add(1);
                let generation = process.generation;
                process.worker = Some(Worker {
                    child,
                    generation,
                    retiring: false,
                });
                self.metrics.starts.inc();
                if restarting {
                    self.metrics.restarts.inc();
                }
                Ok(generation)
            }
            Err(error) => {
                process.record_failure(RestartCause::ProcessFault);
                Err(unavailable("internal", error.to_string()))
            }
        }
    }

    fn connect(&self, generation: u64, deadline: Instant) -> io::Result<UnixStream> {
        let address = SockAddr::unix(&self.socket)?;
        loop {
            remaining(deadline)?;
            let socket = Socket::new(Domain::UNIX, Type::STREAM, None)?;
            socket.set_nonblocking(true)?;
            match socket.connect(&address) {
                Ok(()) => {
                    socket.set_nonblocking(false)?;
                    return Ok(socket.into());
                }
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::NotFound
                            | io::ErrorKind::ConnectionRefused
                            | io::ErrorKind::WouldBlock
                    ) =>
                {
                    let mut process = self.process.lock();
                    process.refresh(&self.metrics)?;
                    if !process
                        .worker
                        .as_ref()
                        .is_some_and(|w| w.generation == generation)
                    {
                        return Err(error);
                    }
                    drop(process);
                    std::thread::sleep(remaining(deadline)?.min(Duration::from_millis(10)));
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Take an exchange seat, waiting for one to free until `until`. A
    /// classifier lane is a thread of its own, so it waits here instead of
    /// answering its memory without findings.
    fn admit(&self, until: Instant) -> Option<Admission<'_>> {
        let mut seats = self.seats.lock();
        loop {
            let seated = self
                .metrics
                .active
                .try_update(Relaxed, Relaxed, |active| {
                    (active < self.config.max_inflight_batches.get()).then(|| active + 1)
                })
                .is_ok();
            if seated {
                return Some(Admission(self));
            }
            if self.seat_freed.wait_until(&mut seats, until).timed_out() {
                return None;
            }
        }
    }

    fn exchange(
        &self,
        request: &Request<'_>,
        deadline: Option<Instant>,
    ) -> Result<Success, ExchangeError> {
        let item_budget = u64::from(self.config.batch_item_budget_sec.get());
        let batch_budget =
            Duration::from_secs(item_budget.saturating_mul(request.items.len() as u64));
        let queued_until = Instant::now().checked_add(batch_budget).ok_or_else(|| {
            unavailable("internal", "classifier batch budget exceeds clock range")
        })?;
        let _admission = self
            .admit(deadline.map_or(queued_until, |deadline| deadline.min(queued_until)))
            .ok_or_else(|| {
                unavailable(
                    "overloaded",
                    "no extraction worker exchange freed before the deadline",
                )
            })?;
        let started = Instant::now();
        let batch_deadline = started.checked_add(batch_budget).ok_or_else(|| {
            unavailable("internal", "classifier batch budget exceeds clock range")
        })?;
        let deadline = deadline.map_or(batch_deadline, |deadline| deadline.min(batch_deadline));
        let result = self.exchange_admitted(request, deadline);
        self.metrics.refresh_admission();
        self.metrics.report_availability(&result);
        self.metrics
            .batches
            .observe(started.elapsed().as_secs_f64() * 1000.0);
        result
    }

    fn exchange_admitted(
        &self,
        request: &Request<'_>,
        deadline: Instant,
    ) -> Result<Success, ExchangeError> {
        let timeout_ms = remaining(deadline)
            .map_err(|_| ExchangeError::BatchDeadline)?
            .as_millis()
            .min(u128::from(u32::MAX)) as u32;
        let mut frame = Vec::new();
        ciborium::into_writer(
            &TimedRequest {
                request,
                timeout_ms,
            },
            &mut frame,
        )
        .map_err(|e| ExtractorError::InferenceFailed {
            reason: e.to_string(),
        })?;
        if frame.len() > MAX_FRAME {
            return Err(ExtractorError::InferenceFailed {
                reason: "classifier request exceeds frame limit".into(),
            }
            .into());
        }
        let stall = Duration::from_secs(u64::from(self.config.progress_stall_sec.get()));
        let idle = idle_deadline(deadline, stall);
        let generation = self.start(idle)?;
        let response = self
            .connect(generation, idle)
            .and_then(|stream| transact(stream, &frame, deadline, idle, stall, request.batch_id));
        let expired = response.as_ref().is_err_and(|error| {
            matches!(
                error.kind(),
                io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
            )
        });
        let timeout = expired.then(|| {
            if Instant::now() >= deadline {
                ExchangeError::BatchDeadline
            } else {
                self.metrics.progress_stalls.inc();
                ExchangeError::ProgressStall
            }
        });
        let unresponsive = response.is_err()
            && !matches!(timeout, Some(ExchangeError::BatchDeadline))
            && !self.probe(generation);
        let mut process = self.process.lock();
        if process
            .worker
            .as_ref()
            .is_some_and(|w| w.generation == generation && !w.retiring)
        {
            match &response {
                Ok(Response {
                    ok: Some(_),
                    err: None,
                    ..
                }) => {
                    self.metrics.up.store(true, Relaxed);
                    process.restart.succeeded();
                }
                Ok(Response {
                    ok: None,
                    err:
                        Some(Failure {
                            code: Code::ModelUnavailable,
                            ..
                        }),
                    ..
                }) => {
                    self.metrics.up.store(false, Relaxed);
                    if let Err(error) = process.retire(RestartCause::ModelUnavailable) {
                        tracing::warn!(%error, "extraction worker retirement failed");
                    }
                }
                Ok(_) => {}
                Err(_) if unresponsive => {
                    if let Err(refresh_error) = process.refresh(&self.metrics) {
                        tracing::warn!(error = %refresh_error, "extraction worker status unavailable");
                    }
                    if process.worker.is_some() {
                        self.metrics.up.store(false, Relaxed);
                        match process.retire(RestartCause::ProcessFault) {
                            Ok(()) => tracing::warn!(generation, "extraction worker unresponsive"),
                            Err(error) => {
                                tracing::warn!(generation, %error, "extraction worker retirement failed")
                            }
                        }
                    }
                }
                Err(_) => {}
            }
        }
        let response = response.map_err(|error| {
            timeout.unwrap_or_else(|| unavailable("internal", error.to_string()).into())
        })?;
        match (response.ok, response.err) {
            (Some(ok), None) => Ok(ok),
            (None, Some(error)) => {
                if matches!(error.code, Code::ModelUnavailable) {
                    self.metrics.model_load_failures.inc();
                }
                Err(error.into_error("batch").into())
            }
            _ => Err(unavailable("internal", "invalid classifier response envelope").into()),
        }
    }

    fn probe(&self, generation: u64) -> bool {
        let deadline = Instant::now() + LIVENESS_TIMEOUT;
        let result = self.connect(generation, deadline).and_then(|stream| {
            let mut stream = TimedStream { stream, deadline };
            stream.write_all(&[0; 4])?;
            let mut reply = [0; 4];
            stream.read_exact(&mut reply)?;
            Ok(reply == [0; 4])
        });
        match result {
            Ok(alive) => alive,
            Err(error) => {
                tracing::debug!(%error, generation, "extraction worker liveness probe failed");
                false
            }
        }
    }
}

fn idle_deadline(overall: Instant, stall: Duration) -> Instant {
    overall.min(Instant::now() + stall)
}

fn remaining(deadline: Instant) -> io::Result<Duration> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|duration| !duration.is_zero())
        .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "classifier batch timed out"))
}

struct TimedStream {
    stream: UnixStream,
    deadline: Instant,
}

impl Read for TimedStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.stream
            .set_read_timeout(Some(remaining(self.deadline)?))?;
        self.stream.read(buf)
    }
}

impl Write for TimedStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.stream
            .set_write_timeout(Some(remaining(self.deadline)?))?;
        self.stream.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}

fn transact(
    stream: UnixStream,
    frame: &[u8],
    overall: Instant,
    idle: Instant,
    stall: Duration,
    batch_id: u64,
) -> io::Result<Response> {
    let mut stream = TimedStream {
        stream,
        deadline: idle,
    };
    let length = u32::try_from(frame.len()).map_err(io::Error::other)?;
    stream.write_all(&length.to_be_bytes())?;
    stream.write_all(frame)?;
    let mut header = [0; 4];
    let length = loop {
        stream.read_exact(&mut header)?;
        let length = u32::from_be_bytes(header) as usize;
        if length != 0 {
            break length;
        }
        stream.deadline = idle_deadline(overall, stall);
    };
    if length > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "classifier response exceeds frame limit",
        ));
    }
    let mut bytes = vec![0; length];
    stream.read_exact(&mut bytes)?;
    let mut cursor = Cursor::new(&bytes);
    let response: Response = ciborium::from_reader(&mut cursor)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid classifier response"))?;
    if response.batch_id != batch_id || cursor.position() != length as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "mismatched classifier response",
        ));
    }
    Ok(response)
}

/// Run grouped detection against an already listening worker, retrying overload
/// within the detection deadline and the extraction attempt budget. A worker
/// that sends nothing for `progress_stall` (`[extraction.worker]
/// progress_stall_sec`) has stalled.
pub fn detect_on_socket(
    socket: &Path,
    model: &str,
    input: DetectInput<'_>,
    progress_stall: Duration,
) -> Result<StageOutput<DetectedSpans>, Box<dyn std::error::Error>> {
    // A diagnostic client uses the same grouped request and response checks as
    // the managed worker client. It does not own the worker process.
    let config = ClassifierDetectionConfig::default();
    let grouped = config.request(&input)?;
    let item = Input::new(
        grouped.memory_id(),
        grouped.text(),
        grouped.groups().iter().map(|group| {
            group.iter().map(|label| Label {
                label_id: label.id.0,
                prompt: &label.prompt,
            })
        }),
    )?;
    let deadline = grouped.deadline();
    let mut request = Request {
        batch_id: 1,
        threshold: config.threshold(),
        model,
        items: vec![item],
    };
    let max_attempts = brain_workers::workers::extractor::ExtractorRetryPolicy::default()
        .max_apply_attempts_per_memory;
    let mut delay = RESTART_BACKOFF;
    let mut attempt = 1;
    let findings = loop {
        match detect_socket_attempt(
            socket,
            &request,
            deadline,
            progress_stall,
            grouped.max_findings(),
        ) {
            Err(error)
                if matches!(
                    error.downcast_ref::<ExtractorError>(),
                    Some(ExtractorError::ClassifierUnavailable {
                        code: "overloaded",
                        ..
                    })
                ) && attempt < max_attempts
                    && deadline.saturating_duration_since(Instant::now()) > delay =>
            {
                std::thread::sleep(delay);
                if Instant::now() >= deadline {
                    return Err(error);
                }
                delay = next_backoff(delay);
                attempt += 1;
                request.batch_id += 1;
            }
            result => break result?,
        }
    };
    let findings = findings
        .into_iter()
        .flatten()
        .filter(|finding| finding.score >= config.threshold())
        .collect();
    input
        .complete(findings)
        .map_err(|error| io::Error::other(format!("detect: {error:?}")).into())
}

fn detect_socket_attempt(
    socket: &Path,
    request: &Request<'_>,
    deadline: Instant,
    stall: Duration,
    max_findings: usize,
) -> Result<Vec<Vec<DetectedMatch>>, Box<dyn std::error::Error>> {
    let timeout_ms = remaining(deadline)?.as_millis().min(u128::from(u32::MAX)) as u32;
    let mut frame = Vec::new();
    ciborium::into_writer(
        &TimedRequest {
            request,
            timeout_ms,
        },
        &mut frame,
    )?;
    if frame.len() > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "classifier request exceeds frame limit",
        )
        .into());
    }
    let response = transact(
        UnixStream::connect(socket)?,
        &frame,
        deadline,
        idle_deadline(deadline, stall),
        stall,
        request.batch_id,
    )?;
    let item = &request.items[0];
    let groups = match (response.ok, response.err) {
        (Some(success), None) => match <[Output; 1]>::try_from(success.items) {
            Ok([row]) if row.memory_id == item.memory_id => row.groups,
            _ => {
                return Err(unavailable("internal", "mismatched classifier response memory").into())
            }
        },
        (None, Some(error)) => return Err(error.into_error("batch").into()),
        _ => return Err(unavailable("internal", "invalid classifier response outcome").into()),
    };
    Ok(decode_groups(
        groups,
        item,
        max_findings,
        |finding, _, _| finding,
    )?)
}

pub struct ExtractionWorkerClient {
    inner: Arc<Inner>,
    ids: Vec<MemoryId>,
    threshold: f32,
}

type ClassifyRow<T> = Result<Vec<Vec<T>>, ExtractorError>;

impl ExtractionWorkerClient {
    pub fn new(
        config: ExtractionWorkerConfig,
        data_dir: &Path,
        shards: usize,
        memory_ceiling: Option<u64>,
        metrics: Arc<ExtractionWorkerMetrics>,
        runtime: &tokio::runtime::Handle,
    ) -> io::Result<Self> {
        let memory_limit_mb = match config.memory_limit_mb {
            Some(limit) => limit.get(),
            None => crate::machine::derivation_share_for(memory_ceiling)
                .map(|bytes| (bytes / (1024 * 1024)).max(1))
                .ok_or_else(|| io::Error::other("worker memory ceiling unavailable"))?,
        };
        let binary = std::env::current_exe()?.with_file_name("brain-extraction-worker");
        let mut command = Command::new(binary);
        command
            .env_clear()
            .stdin(Stdio::null())
            .arg("--data-dir")
            .arg(data_dir)
            .arg("--model")
            .arg(&config.model)
            .arg("--idle-timeout-sec")
            .arg(config.idle_timeout_sec.to_string())
            .arg("--threads")
            .arg(config.threads.to_string())
            .arg("--shards")
            .arg(shards.to_string())
            .arg("--batch-max")
            .arg(config.batch_max.to_string())
            .arg("--max-inflight-batches")
            .arg(config.max_inflight_batches.to_string())
            .arg("--memory-limit-mb")
            .arg(memory_limit_mb.to_string());
        metrics
            .admission_path
            .set(data_dir.join("run/extraction-admission.bin"))
            .map_err(|_| io::Error::other("extraction metrics already bound to a worker"))?;
        let inner = Arc::new(Inner {
            model_identity: format!("{}-worker-q8_0", config.model),
            config,
            command: Mutex::new(command),
            socket: data_dir.join("run/extraction.sock"),
            process: Mutex::default(),
            metrics,
            next_batch: AtomicU64::new(1),
            seats: Mutex::new(()),
            seat_freed: Condvar::new(),
        });
        let process = Arc::downgrade(&inner);
        runtime.spawn(
            async move {
                loop {
                    tokio::time::sleep(Duration::from_millis(250)).await;
                    let Some(inner) = process.upgrade() else {
                        break;
                    };
                    if let Some(mut process) = inner.process.try_lock() {
                        if let Err(error) = process.refresh(&inner.metrics) {
                            tracing::warn!(%error, "extraction worker status unavailable");
                        }
                    };
                    if inner.metrics.active.load(Relaxed) != 0 {
                        let metrics = Arc::clone(&inner.metrics);
                        let span = tracing::Span::current();
                        if let Err(error) = tokio::task::spawn_blocking(move || {
                            span.in_scope(|| metrics.refresh_admission());
                        })
                        .await
                        {
                            tracing::debug!(%error, "reading extraction admission metrics failed");
                        }
                    }
                }
            }
            .in_current_span(),
        );
        Ok(Self {
            inner,
            ids: Vec::new(),
            threshold: brain_extractors::classifier::DEFAULT_CLASSIFIER_THRESHOLD,
        })
    }

    fn classify(
        &self,
        inputs: &[(&str, &[&str])],
        budget: Option<&ClassifyBudget>,
    ) -> Result<Vec<ClassifyRow<ClassifiedSpan>>, ExtractorError> {
        if self.ids.len() != inputs.len() {
            return Err(ExtractorError::InferenceFailed {
                reason: "classifier memory IDs are not aligned with the batch".into(),
            });
        }
        let mut rows = Vec::with_capacity(inputs.len());
        let mut pending = self.ids.iter().copied().zip(inputs).peekable();
        let batch_max = self.inner.config.batch_max.get();
        while pending.peek().is_some() {
            if budget.is_some_and(ClassifyBudget::is_spent) {
                break;
            }
            let mut bytes = 128_usize.saturating_add(self.inner.config.model.len());
            let mut label_count = 0;
            let mut items = Vec::new();
            while let Some(&(id, &(text, labels))) = pending.peek() {
                let item = Input::single_group(id, text, labels)?;
                bytes = bytes.saturating_add(item.frame_bytes());
                label_count += labels.len();
                if bytes > MAX_FRAME || label_count > MAX_BATCH_LABELS {
                    break;
                }
                items.push(item);
                pending.next();
                if items.len() == batch_max {
                    break;
                }
            }
            if items.is_empty() {
                return Err(ExtractorError::InferenceFailed {
                    reason: "classifier row exceeds frame limit".into(),
                });
            }
            let request = Request {
                batch_id: self.inner.next_batch.fetch_add(1, Relaxed),
                model: &self.inner.config.model,
                threshold: self.threshold,
                items,
            };
            self.classify_frame(
                request,
                budget.map(ClassifyBudget::deadline),
                classified_span,
                &mut rows,
            )?;
        }
        Ok(rows)
    }

    fn classify_frame<T>(
        &self,
        request: Request<'_>,
        deadline: Option<Instant>,
        materialize: impl Fn(DetectedMatch, &str, &str) -> T,
        rows: &mut Vec<ClassifyRow<T>>,
    ) -> Result<(), ExtractorError> {
        let mut pending = vec![request];
        let mut split = false;
        while let Some(mut request) = pending.pop() {
            let mut response = match self.inner.exchange(&request, deadline) {
                Ok(response) => response.items,
                Err(error @ (ExchangeError::ProgressStall | ExchangeError::BatchDeadline)) => {
                    if request.items.len() == 1 || deadline.is_some_and(|end| Instant::now() >= end)
                    {
                        let error = error.into_error();
                        rows.extend(request.items.iter().map(|_| Err(error.clone())));
                    } else {
                        self.inner.metrics.batch_splits.inc();
                        let right = request.items.split_off(request.items.len() / 2);
                        pending.push(Request {
                            batch_id: self.inner.next_batch.fetch_add(1, Relaxed),
                            items: right,
                            ..request
                        });
                        request.batch_id = self.inner.next_batch.fetch_add(1, Relaxed);
                        pending.push(request);
                        split = true;
                    }
                    continue;
                }
                Err(error) if split => {
                    let error = error.into_error();
                    rows.extend(request.items.iter().map(|_| Err(error.clone())));
                    continue;
                }
                Err(error) => return Err(error.into_error()),
            };

            // Reply rows can arrive in any order. Match each memory ID exactly once.
            response.sort_unstable_by_key(|item| item.memory_id);
            if response.len() != request.items.len()
                || response
                    .windows(2)
                    .any(|pair| pair[0].memory_id == pair[1].memory_id)
            {
                return Err(unavailable("internal", "invalid classifier response rows"));
            }
            for input in request.items {
                let index = response
                    .binary_search_by_key(&input.memory_id, |item| item.memory_id)
                    .map_err(|_| unavailable("internal", "classifier response omitted a memory"))?;
                let groups = std::mem::take(&mut response[index].groups);
                rows.push(decode_groups(
                    groups,
                    &input,
                    input.max_findings,
                    &materialize,
                ));
            }
        }
        Ok(())
    }
}

fn decode_groups<T>(
    mut groups: Vec<GroupOutput>,
    input: &Input<'_>,
    max_findings: usize,
    materialize: impl Fn(DetectedMatch, &str, &str) -> T,
) -> ClassifyRow<T> {
    if groups.len() != input.groups.len() {
        return Err(unavailable(
            "internal",
            "incomplete classifier response groups",
        ));
    }
    groups.sort_unstable_by_key(|group| group.group_id);
    let mut findings = Vec::with_capacity(groups.len());
    let mut remaining = max_findings;
    for (group, expected) in groups.into_iter().zip(&input.groups) {
        if group.group_id != expected.group_id {
            return Err(unavailable(
                "internal",
                "unexpected classifier response group",
            ));
        }
        let spans = match (group.spans, group.err) {
            (Some(spans), None) => spans,
            (None, Some(error)) => return Err(error.into_error("group")),
            _ => return Err(unavailable("internal", "invalid classifier group outcome")),
        };
        remaining = remaining
            .checked_sub(spans.len())
            .ok_or(ExtractorError::ResourceLimit {
                index: 0,
                limit: "classifier findings",
            })?;
        findings.push(
            spans
                .into_iter()
                .map(|span| decode_span(span, input.text, &expected.labels, &materialize))
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    Ok(findings)
}

fn omitted_memory() -> ExtractorError {
    unavailable("internal", "classifier response omitted a memory")
}

fn ungroup(row: ClassifyRow<ClassifiedSpan>) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
    row.map(|mut groups| groups.pop().unwrap_or_default())
}

fn decode_span<T>(
    span: Span,
    text: &str,
    labels: &[Label<'_>],
    materialize: impl Fn(DetectedMatch, &str, &str) -> T,
) -> Result<T, ExtractorError> {
    let invalid = || unavailable("internal", "invalid classifier response span");
    let range = SourceSpan::new(span.start, span.end).map_err(|_| invalid())?;
    let surface = range.slice(text).map_err(|_| invalid())?;
    let label = labels
        .binary_search_by_key(&span.label_id, |label| label.label_id)
        .map_err(|_| invalid())?;
    if !(0.0..=1.0).contains(&span.score) {
        return Err(invalid());
    }
    let finding = DetectedMatch {
        label: DetectionLabelId(span.label_id),
        span: range,
        score: span.score,
    };
    Ok(materialize(finding, surface, labels[label].prompt))
}

fn classified_span(finding: DetectedMatch, surface: &str, prompt: &str) -> ClassifiedSpan {
    ClassifiedSpan {
        label: prompt.to_owned(),
        text: surface.to_owned(),
        char_start: finding.span.start() as usize,
        char_end: finding.span.end() as usize,
        confidence: finding.score,
    }
}

impl ClassifierModel for ExtractionWorkerClient {
    fn predict_grouped(
        &self,
        request: &mut GroupedClassifyRequest,
        budget: &ClassifyBudget,
    ) -> Result<GroupedClassifyOutcome, ExtractorError> {
        self.predict_grouped_many(std::slice::from_mut(request), budget)
            .pop()
            .unwrap_or_else(|| Err(omitted_memory()))
    }

    /// Requests share frames: each frame carries as many memories as
    /// `batch_max`, the frame size and the label ceiling allow, and runs until
    /// the latest deadline among its memories. A frame that fails answers each
    /// of its memories with that failure.
    fn predict_grouped_many(
        &self,
        requests: &mut [GroupedClassifyRequest],
        budget: &ClassifyBudget,
    ) -> Vec<Result<GroupedClassifyOutcome, ExtractorError>> {
        let mut results: Vec<Option<Result<GroupedClassifyOutcome, ExtractorError>>> =
            requests.iter().map(|_| None).collect();
        for (request, result) in requests.iter_mut().zip(&mut results) {
            if budget.is_spent() || Instant::now() >= request.deadline() {
                *result = Some(Ok(request.defer()));
            }
        }
        let mut pending = Vec::with_capacity(requests.len());
        for (index, request) in requests.iter().enumerate() {
            if results[index].is_some() {
                continue;
            }
            match Input::grouped(request) {
                Ok(input) => pending.push((index, input)),
                Err(error) => results[index] = Some(Err(error)),
            }
        }
        let batch_max = self.inner.config.batch_max.get();
        let mut pending = pending.into_iter().peekable();
        while pending.peek().is_some() {
            let mut bytes = 128_usize.saturating_add(self.inner.config.model.len());
            let mut labels = 0;
            let mut indices = Vec::new();
            let mut items = Vec::new();
            while let Some((_, input)) = pending.peek() {
                let next_bytes = bytes.saturating_add(input.frame_bytes());
                let next_labels = labels + input.label_count();
                if !items.is_empty()
                    && (next_bytes > MAX_FRAME
                        || next_labels > MAX_BATCH_LABELS
                        || items.len() == batch_max)
                {
                    break;
                }
                let (index, input) = pending.next().expect("peeked");
                bytes = next_bytes;
                labels = next_labels;
                indices.push(index);
                items.push(input);
            }
            let deadline = indices
                .iter()
                .map(|&index| requests[index].deadline())
                .max()
                .map(|latest| latest.min(budget.deadline()));
            let frame = Request {
                batch_id: self.inner.next_batch.fetch_add(1, Relaxed),
                model: &self.inner.config.model,
                threshold: self.threshold,
                items,
            };
            let mut rows = Vec::with_capacity(indices.len());
            let answered = self.classify_frame(frame, deadline, |finding, _, _| finding, &mut rows);
            match answered {
                Ok(()) if rows.len() == indices.len() => {
                    for (index, row) in indices.into_iter().zip(rows) {
                        results[index] = Some(row.map(GroupedClassifyOutcome::Complete));
                    }
                }
                Ok(()) => {
                    for index in indices {
                        results[index] = Some(Err(omitted_memory()));
                    }
                }
                Err(error) => {
                    for index in indices {
                        results[index] = Some(Err(error.clone()));
                    }
                }
            }
        }
        results
            .into_iter()
            .map(|result| result.unwrap_or_else(|| Err(omitted_memory())))
            .collect()
    }

    fn predict(&self, text: &str, labels: &[&str]) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
        self.predict_batch(&[(text, labels)])
            .map(|mut rows| rows.remove(0))
    }

    fn predict_batch(
        &self,
        inputs: &[(&str, &[&str])],
    ) -> Result<Vec<Vec<ClassifiedSpan>>, ExtractorError> {
        self.classify(inputs, None)?
            .into_iter()
            .map(ungroup)
            .collect()
    }

    fn predict_batch_within(
        &self,
        inputs: &[(&str, &[&str])],
        budget: &ClassifyBudget,
    ) -> Result<ClassifyOutcome, ExtractorError> {
        let mut rows = self
            .classify(inputs, Some(budget))?
            .into_iter()
            .map(ungroup);
        Ok(ClassifyOutcome::from_result_rows(
            inputs.iter().map(|_| rows.next()),
        ))
    }

    fn predict_batch_resumable_within(
        &self,
        inputs: &[(&str, &[&str])],
        _progress: &[Option<ClassifyProgress>],
        budget: &ClassifyBudget,
    ) -> Result<ClassifyOutcome, ExtractorError> {
        self.predict_batch_within(inputs, budget)
    }

    fn batch_width(&self) -> Option<std::num::NonZeroUsize> {
        Some(self.inner.config.batch_max)
    }

    fn for_batch(&self, ids: Vec<MemoryId>, threshold: f32) -> Option<Arc<dyn ClassifierModel>> {
        Some(Arc::new(Self {
            inner: self.inner.clone(),
            ids,
            threshold: threshold.max(self.threshold),
        }))
    }

    fn version(&self) -> &str {
        &self.inner.model_identity
    }
}
