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

const VERSION: u8 = 1;
const MAX_FRAME: usize = 2 * 1024 * 1024;
const BATCH_TIMEOUT: Duration = Duration::from_secs(30);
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
    spans: Vec<Span>,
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
    fn into_error(self) -> ExtractorError {
        // Classifier messages cross a process boundary and may contain input text.
        let reason = format!("worker rejected batch ({})", self.code.as_str());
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
    starts: Counter,
    restarts: Counter,
    model_load_failures: Counter,
    batches: Histogram,
}

impl ExtractionWorkerMetrics {
    pub fn new() -> Self {
        Self {
            up: AtomicBool::new(false),
            starts: Counter::new(),
            restarts: Counter::new(),
            model_load_failures: Counter::new(),
            batches: Histogram::new_default_ms(),
        }
    }

    pub fn expose(&self, out: &mut String) {
        for (name, help, kind, value) in [
            (
                "brain_extraction_worker_up",
                "Whether the extraction worker has loaded its model and is serving.",
                "gauge",
                u64::from(self.up.load(Relaxed)),
            ),
            (
                "brain_extraction_worker_cold_starts_total",
                "Classifier worker process starts.",
                "counter",
                self.starts.get(),
            ),
            (
                "brain_extraction_worker_restarts_total",
                "Classifier worker process starts after a fault.",
                "counter",
                self.restarts.get(),
            ),
            (
                "brain_extraction_worker_model_load_failures_total",
                "Classifier batches rejected because the worker model could not load.",
                "counter",
                self.model_load_failures.get(),
            ),
        ] {
            emit_header(out, name, help, kind);
            emit_scalar(out, name, value);
        }
        let name = "brain_extraction_worker_batch_ms";
        emit_header(
            out,
            name,
            "Classifier batch latency in milliseconds.",
            "histogram",
        );
        emit_histogram(out, name, "", &self.batches);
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
    active: AtomicUsize,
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

    fn exchange(&self, request: &Request<'_>) -> Result<Success, ExtractorError> {
        let _admission = self
            .active
            .try_update(Relaxed, Relaxed, |active| {
                (active < self.config.max_inflight_batches.get()).then(|| active + 1)
            })
            .map(|_| Admission(&self.active))
            .map_err(|_| unavailable("overloaded", "extraction worker client is busy"))?;
        let started = Instant::now();
        let result = self.exchange_admitted(request, started + BATCH_TIMEOUT);
        self.metrics
            .batches
            .observe(started.elapsed().as_secs_f64() * 1000.0);
        result
    }

    fn exchange_admitted(
        &self,
        request: &Request<'_>,
        deadline: Instant,
    ) -> Result<Success, ExtractorError> {
        let mut frame = Vec::new();
        ciborium::into_writer(request, &mut frame).map_err(|e| {
            ExtractorError::InferenceFailed {
                reason: e.to_string(),
            }
        })?;
        if frame.len() > MAX_FRAME {
            return Err(ExtractorError::InferenceFailed {
                reason: "classifier request exceeds frame limit".into(),
            });
        }
        let generation = self.start(deadline)?;
        let response = self
            .connect(generation, deadline)
            .and_then(|stream| transact(stream, &frame, deadline, request.batch_id));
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
                Err(error) => {
                    if let Err(refresh_error) = process.refresh(&self.metrics) {
                        tracing::warn!(error = %refresh_error, "extraction worker status unavailable");
                    }
                    if process.worker.is_some() && error.kind() != io::ErrorKind::BrokenPipe {
                        self.metrics.up.store(false, Relaxed);
                        if let Err(error) = process.retire(RestartCause::ProcessFault) {
                            tracing::warn!(%error, "extraction worker retirement failed");
                        }
                    }
                }
            }
        }
        let response = response.map_err(|e| unavailable("internal", e.to_string()))?;
        match (response.ok, response.err) {
            (Some(ok), None) => Ok(ok),
            (None, Some(error)) => {
                if matches!(error.code, Code::ModelUnavailable) {
                    self.metrics.model_load_failures.inc();
                }
                Err(error.into_error())
            }
            _ => Err(unavailable(
                "internal",
                "invalid classifier response envelope",
            )),
        }
    }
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
    deadline: Instant,
    batch_id: u64,
) -> io::Result<Response> {
    let mut stream = TimedStream { stream, deadline };
    let length = u32::try_from(frame.len()).map_err(io::Error::other)?;
    stream.write_all(&length.to_be_bytes())?;
    stream.write_all(frame)?;
    let mut header = [0; 4];
    stream.read_exact(&mut header)?;
    let length = u32::from_be_bytes(header) as usize;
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

impl ExtractionWorkerClient {
    pub fn new(
        config: ExtractionWorkerConfig,
        data_dir: &Path,
        shards: usize,
        metrics: Arc<ExtractionWorkerMetrics>,
        runtime: &tokio::runtime::Handle,
    ) -> io::Result<Self> {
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
            .arg(config.memory_limit_mb.to_string());
        let inner = Arc::new(Inner {
            version: format!("{}-worker-q8_0", config.model),
            config,
            command: Mutex::new(command),
            socket: data_dir.join("run/extraction.sock"),
            process: Mutex::default(),
            metrics,
            active: AtomicUsize::new(0),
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
    ) -> Result<Vec<Vec<ClassifiedSpan>>, ExtractorError> {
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
            let mut response = self.inner.exchange(&request)?.items;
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
                let spans = std::mem::take(&mut response[index].spans)
                    .into_iter()
                    .map(|span| decode_span(span, input.text, labels))
                    .collect::<Result<Vec<_>, _>>()?;
                rows.push(spans);
            }
            pending = rest;
        }
        Ok(rows)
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
        self.classify(inputs, None)
    }

    fn predict_batch_within(
        &self,
        inputs: &[(&str, &[&str])],
        budget: &ClassifyBudget,
    ) -> Result<ClassifyOutcome, ExtractorError> {
        let mut rows = self.classify(inputs, Some(budget))?.into_iter();
        Ok(ClassifyOutcome::from_rows(
            inputs.iter().map(|_| {
                rows.next()
                    .map_or_else(|| (Vec::new(), false), |spans| (spans, true))
            }),
            0,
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
