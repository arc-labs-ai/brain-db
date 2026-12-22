//! A provider key's window finds a limit it is never told.
//!
//! The stub provider enforces a hidden token-bucket request rate and a ramp
//! rule (a window may exceed the recent peak by one step), refusing the rest
//! with 429s that carry only `retry-after-ms`, as an OpenAI-compatible proxy
//! with unknown limits would. The window must find the limit: throughput near
//! it, far above the fixed per-tenant share, with few refusals.

use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_llm::router::Provider;
use brain_llm::{ClientPool, CredentialScope, EgressPolicy, LlmError, LlmRequest};
use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper::service::service_fn;
use hyper::{Request, Response};
use hyper_util::rt::TokioIo;
use parking_lot::Mutex;
use tokio::net::TcpListener;

const MODEL: &str = "gpt-4.1-mini";
const CHAT_COMPLETION: &str = r#"{"model":"gpt-4.1-mini","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2}}"#;

/// The hidden sustained rate, requests per second.
const HIDDEN_RATE: f64 = 400.0;
/// Requests the bucket holds when full.
const HIDDEN_BURST: f64 = 40.0;
/// The ramp rule: a one-second window may admit at most the recent peak plus
/// this step, and never less than `RAMP_START`.
const RAMP_STEP: u64 = 100;
const RAMP_START: u64 = 100;
/// How long the provider takes to answer an admitted call.
const SERVICE_TIME: Duration = Duration::from_millis(100);
/// The fixed per-tenant share the key's window starts at.
const TENANT_SHARE: usize = 15;
const CALL_CEILING: usize = 128;
const CALLERS: usize = 160;
const RUN: Duration = Duration::from_secs(10);
const WARMUP: Duration = Duration::from_secs(3);

struct Bucket {
    tokens: f64,
    refilled: Instant,
    window_start: Instant,
    window_count: u64,
    peaks: [u64; 3],
}

#[derive(Default)]
struct Counts {
    accepted: AtomicU64,
    rate_refused: AtomicU64,
    ramp_refused: AtomicU64,
}

enum Verdict {
    Admit,
    Rate(Duration),
    /// Refused by the ramp rule until the current window ends.
    Ramp(Duration),
}

impl Bucket {
    fn new(now: Instant) -> Self {
        Self {
            tokens: HIDDEN_BURST,
            refilled: now,
            window_start: now,
            window_count: 0,
            peaks: [0; 3],
        }
    }

    fn judge(&mut self, now: Instant) -> Verdict {
        while now.duration_since(self.window_start) >= Duration::from_secs(1) {
            self.peaks.rotate_right(1);
            self.peaks[0] = self.window_count;
            self.window_count = 0;
            self.window_start += Duration::from_secs(1);
        }
        let elapsed = now.duration_since(self.refilled).as_secs_f64();
        self.tokens = (self.tokens + elapsed * HIDDEN_RATE).min(HIDDEN_BURST);
        self.refilled = now;
        let ramp = self
            .peaks
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .max(RAMP_START)
            + RAMP_STEP;
        if self.window_count >= ramp {
            let window_ends = self.window_start + Duration::from_secs(1);
            return Verdict::Ramp(window_ends.saturating_duration_since(now));
        }
        if self.tokens < 1.0 {
            let wait = (1.0 - self.tokens) / HIDDEN_RATE;
            return Verdict::Rate(Duration::from_secs_f64(wait));
        }
        self.tokens -= 1.0;
        self.window_count += 1;
        Verdict::Admit
    }
}

struct Stub {
    base: String,
    counts: Arc<Counts>,
    listener: tokio::task::JoinHandle<()>,
}

impl Drop for Stub {
    fn drop(&mut self) {
        self.listener.abort();
    }
}

async fn stub() -> Stub {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind stub");
    let base = format!("http://{}", listener.local_addr().expect("stub address"));
    let counts = Arc::new(Counts::default());
    let bucket = Arc::new(Mutex::new(Bucket::new(Instant::now())));
    let seen = Arc::clone(&counts);
    let listener = tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let counts = Arc::clone(&seen);
            let bucket = Arc::clone(&bucket);
            tokio::spawn(async move {
                let service = service_fn(move |request: Request<hyper::body::Incoming>| {
                    let counts = Arc::clone(&counts);
                    let bucket = Arc::clone(&bucket);
                    async move {
                        let _ = request.into_body().collect().await;
                        let verdict = bucket.lock().judge(Instant::now());
                        let response = match verdict {
                            Verdict::Admit => {
                                counts.accepted.fetch_add(1, Ordering::Relaxed);
                                tokio::time::sleep(SERVICE_TIME).await;
                                Response::builder()
                                    .header("content-type", "application/json")
                                    .body(Full::new(Bytes::from_static(CHAT_COMPLETION.as_bytes())))
                            }
                            Verdict::Rate(wait) => {
                                counts.rate_refused.fetch_add(1, Ordering::Relaxed);
                                Response::builder()
                                    .status(429)
                                    .header("content-type", "application/json")
                                    .header("retry-after-ms", wait.as_millis().max(1).to_string())
                                    .body(Full::new(Bytes::from_static(
                                        br#"{"error":{"message":"rate","type":"requests","code":"rate_limit_exceeded"}}"#,
                                    )))
                            }
                            Verdict::Ramp(wait) => {
                                counts.ramp_refused.fetch_add(1, Ordering::Relaxed);
                                Response::builder()
                                    .status(429)
                                    .header("content-type", "application/json")
                                    .header(
                                        "retry-after-ms",
                                        wait.as_millis().max(1).to_string(),
                                    )
                                    .body(Full::new(Bytes::from_static(
                                        br#"{"error":{"message":"slow down","type":"requests","code":"slow_down"}}"#,
                                    )))
                            }
                        };
                        Ok::<_, Infallible>(response.expect("a response"))
                    }
                });
                let _ = hyper::server::conn::http1::Builder::new()
                    .serve_connection(TokioIo::new(stream), service)
                    .await;
            });
        }
    });
    Stub {
        base,
        counts,
        listener,
    }
}

fn percentile(sorted: &[Duration], p: f64) -> Duration {
    if sorted.is_empty() {
        return Duration::ZERO;
    }
    let index = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[index]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_keys_window_finds_a_hidden_rate_limit_and_runs_near_it() {
    brain_llm::egress::configure(EgressPolicy::Development);
    let stub = stub().await;
    let pool = ClientPool::new(8, 64, TENANT_SHARE, 1 << 30, Duration::from_secs(300))
        .with_call_ceiling(CALL_CEILING);
    let client = pool
        .client_for(
            Provider::OpenAi,
            &stub.base,
            MODEL,
            "sk-stub",
            CredentialScope::from_identifier("tenant-1"),
        )
        .expect("a client");

    let started = Instant::now();
    let measured_from = started + WARMUP;
    let ends = started + RUN;
    let latencies = Arc::new(Mutex::new(Vec::new()));
    let measured = Arc::new(AtomicU64::new(0));
    let failures = Arc::new(Mutex::new(Vec::new()));
    let mut callers = tokio::task::JoinSet::new();
    for _ in 0..CALLERS {
        let client = Arc::clone(&client);
        let latencies = Arc::clone(&latencies);
        let measured = Arc::clone(&measured);
        let failures = Arc::clone(&failures);
        callers.spawn(async move {
            while Instant::now() < ends {
                let mut request = LlmRequest::new(MODEL, "hi");
                request.max_tokens = 16;
                request.timeout = Duration::from_secs(10);
                let sent = Instant::now();
                match client.complete(request).await {
                    Ok(_) => {
                        if sent >= measured_from && Instant::now() <= ends {
                            measured.fetch_add(1, Ordering::Relaxed);
                            latencies.lock().push(sent.elapsed());
                        }
                    }
                    Err(error) => {
                        let wait = error.retry_after_ms().unwrap_or(100).max(1);
                        failures.lock().push(match error {
                            LlmError::RateLimit { .. } => "rate_limit",
                            LlmError::Overloaded { .. } => "overloaded",
                            _ => "other",
                        });
                        tokio::time::sleep(Duration::from_millis(wait)).await;
                    }
                }
            }
        });
    }
    while let Some(caller) = callers.join_next().await {
        caller.expect("caller");
    }

    let accepted = stub.counts.accepted.load(Ordering::Relaxed);
    let rate_refused = stub.counts.rate_refused.load(Ordering::Relaxed);
    let ramp_refused = stub.counts.ramp_refused.load(Ordering::Relaxed);
    let sent = accepted + rate_refused + ramp_refused;
    let steady = measured.load(Ordering::Relaxed) as f64 / (RUN - WARMUP).as_secs_f64();
    let mut latencies = latencies.lock().clone();
    latencies.sort();
    let failures = failures.lock().clone();
    let count = |kind: &str| failures.iter().filter(|seen| **seen == kind).count();
    let window = pool
        .limiter_summaries()
        .first()
        .map_or(0, |summary| summary.limit.window);
    println!(
        "MEASURE steady_rps={steady:.1} hidden_rps={HIDDEN_RATE} sent={sent} accepted={accepted} \
         rate_429={rate_refused} ramp_429={ramp_refused} p50_ms={} p95_ms={} \
         caller_rate_limit={} caller_overloaded={} caller_other={} final_window={window}",
        percentile(&latencies, 0.5).as_millis(),
        percentile(&latencies, 0.95).as_millis(),
        count("rate_limit"),
        count("overloaded"),
        count("other"),
    );

    assert_eq!(count("other"), 0, "every failure is a capacity refusal");
    // A window that halves on a refusal and grows one call per round trip
    // averages three quarters of the limit it finds.
    let fixed_share = TENANT_SHARE as f64 / SERVICE_TIME.as_secs_f64();
    assert!(
        steady >= HIDDEN_RATE * 0.65,
        "throughput {steady:.1}/s must run near the hidden {HIDDEN_RATE}/s"
    );
    assert!(
        steady >= fixed_share * 1.6,
        "throughput {steady:.1}/s must run far above the fixed share's {fixed_share}/s"
    );
    let refused = rate_refused + ramp_refused;
    assert!(
        refused * 20 <= sent,
        "refusals stay under 5% of requests: {refused} of {sent}"
    );
}
