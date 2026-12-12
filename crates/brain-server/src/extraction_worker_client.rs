use std::io::{self, Cursor, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::MemoryId;
use brain_extractors::classifier::model::{ClassifyBudget, ClassifyOutcome, ClassifyProgress};
use brain_extractors::{ClassifiedSpan, ClassifierModel, ExtractorError};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use socket2::{Domain, SockAddr, Socket, Type};
use tracing::Instrument;

#[cfg(test)]
mod tests;

use crate::config::ExtractionWorkerConfig;
use crate::metrics::counter::Counter;
use crate::metrics::exposition::{emit_header, emit_histogram, emit_scalar};
use crate::metrics::histogram::Histogram;

const VERSION: u8 = 2;
const MAX_FRAME: usize = 2 * 1024 * 1024;
const LIVENESS_TIMEOUT: Duration = Duration::from_secs(1);
const RESTART_BACKOFF: Duration = Duration::from_millis(250);
const MAX_RESTART_BACKOFF: Duration = Duration::from_secs(8);

#[derive(Serialize)]
struct Request<'a> {
    v: u8,
    batch_id: u64,
    model: &'a str,
    labels: &'a [&'a str],
    threshold: f32,
    items: Vec<Input<'a>>,
}

#[derive(Serialize)]
struct Input<'a> {
    #[serde(with = "serde_bytes")]
    memory_id: [u8; 16],
    text: &'a str,
}

#[cfg_attr(test, derive(Serialize))]
#[derive(Deserialize)]
struct Response {
    v: u8,
    batch_id: u64,
    ok: Option<Success>,
    err: Option<Failure>,
}

#[cfg_attr(test, derive(Serialize))]
#[derive(Deserialize)]
struct Success {
    items: Vec<Output>,
}

#[cfg_attr(test, derive(Serialize))]
#[derive(Deserialize)]
struct Output {
    #[serde(with = "serde_bytes")]
    memory_id: [u8; 16],
    spans: Option<Vec<Span>>,
    err: Option<Failure>,
}

#[cfg_attr(test, derive(Serialize))]
#[derive(Deserialize)]
struct Span {
    start: u32,
    end: u32,
    label: String,
    score: f32,
}

#[cfg_attr(test, derive(Serialize))]
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Code {
    Overloaded,
    MemoryLimit,
    BadRequest,
    Internal,
    ModelUnavailable,
}

impl Code {
    fn as_str(self) -> &'static str {
        match self {
            Self::Overloaded => "overloaded",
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
    retiring: Option<RestartCause>,
}

#[derive(Clone, Copy)]
enum RestartCause {
    ProcessFault,
    ModelUnavailable,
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
        *delay = (*delay * 2).clamp(RESTART_BACKOFF, MAX_RESTART_BACKOFF);
    }

    fn check(&self, now: Instant) -> Result<(), ExtractorError> {
        match self.retry {
            Some((at, RestartCause::ProcessFault)) if now < at => {
                Err(unavailable("internal", "classifier restart backoff"))
            }
            Some((at, RestartCause::ModelUnavailable)) if now < at => {
                Err(ExtractorError::InferenceFailed {
                    reason: "worker model unavailable during restart backoff".into(),
                })
            }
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

    fn retire(&mut self, cause: RestartCause) -> io::Result<()> {
        let worker = self.worker.as_mut().expect("current worker generation");
        if worker.retiring.is_none() {
            worker.child.kill()?;
            worker.retiring = Some(cause);
        }
        Ok(())
    }

    fn refresh(&mut self, metrics: &ExtractionWorkerMetrics) -> io::Result<()> {
        let Some(worker) = self.worker.as_mut() else {
            return Ok(());
        };
        if let Some(status) = worker.child.try_wait()? {
            let retirement = worker.retiring;
            self.worker = None;
            metrics.up.store(false, Relaxed);
            if let Some(cause) = retirement {
                self.record_failure(cause);
            } else if !status.success() {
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
    version: String,
    command: Mutex<Command>,
    socket: PathBuf,
    process: Mutex<Process>,
    metrics: Arc<ExtractionWorkerMetrics>,
    next_batch: AtomicU64,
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

struct Admission<'a>(&'a AtomicUsize);

impl Drop for Admission<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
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
                Some(worker) if worker.retiring.is_none() => return Ok(worker.generation),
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
        process.restart.check(Instant::now())?;
        let restarting = process.restart.restarting();
        match self.command.lock().spawn() {
            Ok(child) => {
                process.generation = process.generation.wrapping_add(1);
                let generation = process.generation;
                process.worker = Some(Worker {
                    child,
                    generation,
                    retiring: None,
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

    fn exchange(&self, request: &Request<'_>) -> Result<Success, ExchangeError> {
        let _admission = self
            .metrics
            .active
            .try_update(Relaxed, Relaxed, |active| {
                (active < self.config.max_inflight_batches.get()).then(|| active + 1)
            })
            .map(|_| Admission(&self.metrics.active))
            .map_err(|_| unavailable("overloaded", "extraction worker client is busy"))?;
        let started = Instant::now();
        let item_budget = u64::from(self.config.batch_item_budget_sec.get());
        let batch_budget =
            Duration::from_secs(item_budget.saturating_mul(request.items.len() as u64));
        let deadline = started.checked_add(batch_budget).ok_or_else(|| {
            unavailable("internal", "classifier batch budget exceeds clock range")
        })?;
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
        let mut frame = Vec::new();
        ciborium::into_writer(request, &mut frame).map_err(|e| {
            ExtractorError::InferenceFailed {
                reason: e.to_string(),
            }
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
            .is_some_and(|w| w.generation == generation && w.retiring.is_none())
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
    if response.v != VERSION || response.batch_id != batch_id || cursor.position() != length as u64
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "mismatched classifier response",
        ));
    }
    Ok(response)
}

pub struct ExtractionWorkerClient {
    inner: Arc<Inner>,
    ids: Vec<MemoryId>,
    threshold: f32,
}

type ClassifyRow = Result<Vec<ClassifiedSpan>, ExtractorError>;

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
            version: format!("{}-worker-q8_0", config.model),
            config,
            command: Mutex::new(command),
            socket: data_dir.join("run/extraction.sock"),
            process: Mutex::default(),
            metrics,
            next_batch: AtomicU64::new(1),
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
    ) -> Result<Vec<ClassifyRow>, ExtractorError> {
        if self.ids.len() != inputs.len() {
            return Err(ExtractorError::InferenceFailed {
                reason: "classifier memory IDs are not aligned with the batch".into(),
            });
        }
        let mut rows = Vec::with_capacity(inputs.len());
        let mut pending = inputs;
        while let Some((_, labels)) = pending.first() {
            if budget.is_some_and(ClassifyBudget::is_spent) {
                break;
            }
            let count = frame_width(
                pending,
                labels,
                &self.inner.config.model,
                self.inner.config.batch_max.get(),
            )?;
            let (group, rest) = pending.split_at(count);
            let request = Request {
                v: VERSION,
                batch_id: self.inner.next_batch.fetch_add(1, Relaxed),
                model: &self.inner.config.model,
                labels,
                threshold: self.threshold,
                items: group
                    .iter()
                    .enumerate()
                    .map(|(index, (text, _))| Input {
                        memory_id: self.ids[rows.len() + index].raw().to_be_bytes(),
                        text,
                    })
                    .collect(),
            };
            self.classify_group(request, &mut rows)?;
            pending = rest;
        }
        Ok(rows)
    }

    fn classify_group(
        &self,
        request: Request<'_>,
        rows: &mut Vec<ClassifyRow>,
    ) -> Result<(), ExtractorError> {
        let mut pending = vec![request];
        let mut split = false;
        while let Some(mut request) = pending.pop() {
            let mut response = match self.inner.exchange(&request) {
                Ok(response) => response.items,
                Err(error @ (ExchangeError::ProgressStall | ExchangeError::BatchDeadline)) => {
                    if request.items.len() == 1 {
                        rows.push(Err(error.into_error()));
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
                let item = &mut response[index];
                let row = match (item.spans.take(), item.err.take()) {
                    (Some(spans), None) => Ok(spans
                        .into_iter()
                        .map(|span| decode_span(span, input.text, request.labels))
                        .collect::<Result<Vec<_>, _>>()?),
                    (None, Some(error))
                        if matches!(error.code, Code::MemoryLimit) && error.retryable =>
                    {
                        Err(error.into_error("item"))
                    }
                    _ => return Err(unavailable("internal", "invalid classifier item outcome")),
                };
                rows.push(row);
            }
        }
        Ok(())
    }
}

fn frame_width(
    inputs: &[(&str, &[&str])],
    labels: &[&str],
    model: &str,
    limit: usize,
) -> Result<usize, ExtractorError> {
    // Reserve space for the CBOR envelope, string headers, and row IDs.
    let mut bytes = labels
        .iter()
        .fold(128_usize.saturating_add(model.len()), |size, label| {
            size.saturating_add(9).saturating_add(label.len())
        });
    let width = inputs
        .iter()
        .take(limit)
        .take_while(|(text, candidate)| {
            bytes = bytes.saturating_add(64).saturating_add(text.len());
            candidate == &labels && bytes <= MAX_FRAME
        })
        .count();
    if width == 0 {
        return Err(ExtractorError::InferenceFailed {
            reason: "classifier row exceeds frame limit".into(),
        });
    }
    Ok(width)
}

fn decode_span(span: Span, text: &str, labels: &[&str]) -> Result<ClassifiedSpan, ExtractorError> {
    let start = span.start as usize;
    let end = span.end as usize;
    let surface = text.get(start..end).filter(|s| !s.is_empty());
    let Some(surface) = surface
        .filter(|_| labels.contains(&span.label.as_str()) && (0.0..=1.0).contains(&span.score))
    else {
        return Err(unavailable("internal", "invalid classifier response span"));
    };
    Ok(ClassifiedSpan {
        label: span.label,
        text: surface.to_owned(),
        char_start: start,
        char_end: end,
        confidence: span.score,
    })
}

impl ClassifierModel for ExtractionWorkerClient {
    fn predict(&self, text: &str, labels: &[&str]) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
        self.predict_batch(&[(text, labels)])
            .map(|mut rows| rows.remove(0))
    }

    fn predict_batch(
        &self,
        inputs: &[(&str, &[&str])],
    ) -> Result<Vec<Vec<ClassifiedSpan>>, ExtractorError> {
        self.classify(inputs, None)?.into_iter().collect()
    }

    fn predict_batch_within(
        &self,
        inputs: &[(&str, &[&str])],
        budget: &ClassifyBudget,
    ) -> Result<ClassifyOutcome, ExtractorError> {
        let mut rows = self.classify(inputs, Some(budget))?.into_iter();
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
        &self.inner.version
    }
}
