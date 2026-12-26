//! A provider key's window finds a limit it is never told.
//!
//! The stub provider enforces a hidden token-bucket request rate and a ramp
//! rule (a window may exceed the recent peak by one step), refusing the rest
//! with 429s that carry only `retry-after-ms`, as an OpenAI-compatible proxy
//! with unknown limits would. The window must find the limit: throughput near
//! it, far above the fixed per-tenant share, with few refusals.
//!
//! A second stub admits a fixed number of calls at once and refuses the rest.
//! Against it, one space's extraction — its queued memories waiting for the
//! tenant's provider call slots — must grow the key's window to its ceiling,
//! never past a configured one, shrink it on refusals, and hold nothing once
//! the space is idle.

use std::convert::Infallible;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_llm::providers::limiter::{KeyCeilings, ProviderSlots};
use brain_llm::router::Provider;
use brain_llm::{ClientPool, CredentialScope, EgressPolicy, LlmClient, LlmError, LlmRequest};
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

/// How long the concurrency-capped stub holds an admitted call.
const CAPPED_SERVICE_TIME: Duration = Duration::from_millis(40);
/// Calls one space's extraction has queued.
const QUEUED: usize = 400;
/// The window a key starts at in the capped-stub tests.
const START: usize = 4;

/// A provider that admits `cap` calls at once and refuses the rest with a
/// 429 naming a short wait, recording the most calls it ever held.
struct CappedStub {
    base: String,
    peak: Arc<AtomicUsize>,
    refused: Arc<AtomicU64>,
    listener: tokio::task::JoinHandle<()>,
}

impl Drop for CappedStub {
    fn drop(&mut self) {
        self.listener.abort();
    }
}

async fn capped_stub(cap: usize) -> CappedStub {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind stub");
    let base = format!("http://{}", listener.local_addr().expect("stub address"));
    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let refused = Arc::new(AtomicU64::new(0));
    let (seen_peak, seen_refused) = (Arc::clone(&peak), Arc::clone(&refused));
    let listener = tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let (active, peak, refused) = (
                Arc::clone(&active),
                Arc::clone(&seen_peak),
                Arc::clone(&seen_refused),
            );
            tokio::spawn(async move {
                let service = service_fn(move |request: Request<hyper::body::Incoming>| {
                    let (active, peak, refused) =
                        (Arc::clone(&active), Arc::clone(&peak), Arc::clone(&refused));
                    async move {
                        let _ = request.into_body().collect().await;
                        let holding = active.fetch_add(1, Ordering::SeqCst) + 1;
                        let response = if holding > cap {
                            refused.fetch_add(1, Ordering::Relaxed);
                            Response::builder()
                                .status(429)
                                .header("content-type", "application/json")
                                .header("retry-after-ms", "20")
                                .body(Full::new(Bytes::from_static(
                                    br#"{"error":{"message":"rate","type":"requests","code":"rate_limit_exceeded"}}"#,
                                )))
                        } else {
                            peak.fetch_max(holding, Ordering::SeqCst);
                            tokio::time::sleep(CAPPED_SERVICE_TIME).await;
                            Response::builder()
                                .header("content-type", "application/json")
                                .body(Full::new(Bytes::from_static(CHAT_COMPLETION.as_bytes())))
                        };
                        active.fetch_sub(1, Ordering::SeqCst);
                        Ok::<_, Infallible>(response.expect("a response"))
                    }
                });
                let _ = hyper::server::conn::http1::Builder::new()
                    .serve_connection(TokioIo::new(stream), service)
                    .await;
            });
        }
    });
    CappedStub {
        base,
        peak,
        refused,
        listener,
    }
}

fn space_tenant() -> CredentialScope {
    CredentialScope::from_identifier("space-tenant")
}

fn extraction_client(
    pool: &ClientPool,
    stub: &CappedStub,
    tenant: CredentialScope,
) -> Arc<dyn LlmClient> {
    pool.client_for(Provider::OpenAi, &stub.base, MODEL, "sk-stub", tenant)
        .expect("a client")
}

/// One space's extraction drains `queued` memories: each waits for one of the
/// tenant's provider call slots, then calls until the provider answers.
async fn drain_one_space(slots: &Arc<ProviderSlots>, client: &Arc<dyn LlmClient>, queued: usize) {
    let mut memories = tokio::task::JoinSet::new();
    for _ in 0..queued {
        let (slots, client) = (Arc::clone(slots), Arc::clone(client));
        memories.spawn(async move {
            let _slot = slots.admit().await.expect("open slots");
            loop {
                let mut request = LlmRequest::new(MODEL, "hi");
                request.max_tokens = 16;
                request.timeout = Duration::from_secs(10);
                match client.complete(request).await {
                    Ok(_) => break,
                    Err(LlmError::RateLimit { .. } | LlmError::Overloaded { .. }) => {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                    Err(error) => panic!("only capacity refusals are expected: {error}"),
                }
            }
        });
    }
    while let Some(memory) = memories.join_next().await {
        memory.expect("memory");
    }
}

fn window(pool: &ClientPool) -> u32 {
    pool.limiter_summaries()
        .first()
        .map_or(0, |summary| summary.limit.window)
}

fn pool_with_ceiling(ceiling: usize) -> ClientPool {
    ClientPool::new(8, 64, START, 1 << 30, Duration::from_secs(300)).with_call_ceiling(ceiling)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_spaces_waiting_extraction_grows_the_window_to_the_ceiling() {
    brain_llm::egress::configure(EgressPolicy::Development);
    let stub = capped_stub(usize::MAX).await;
    let pool = pool_with_ceiling(48);
    let client = extraction_client(&pool, &stub, space_tenant());
    let slots = Arc::new(pool.tenant_slots(space_tenant()));
    drain_one_space(&slots, &client, QUEUED).await;
    assert_eq!(
        window(&pool),
        48,
        "memories waiting for the tenant's slots grow the window from {START} to the ceiling"
    );
    assert_eq!(
        stub.peak.load(Ordering::SeqCst),
        48,
        "the provider sees the whole window in flight, never more"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_space_calling_one_at_a_time_never_grows_the_window() {
    brain_llm::egress::configure(EgressPolicy::Development);
    let stub = capped_stub(usize::MAX).await;
    let pool = pool_with_ceiling(48);
    let client = extraction_client(&pool, &stub, space_tenant());
    let slots = Arc::new(pool.tenant_slots(space_tenant()));
    for _ in 0..40 {
        drain_one_space(&slots, &client, 1).await;
    }
    assert_eq!(
        window(&pool),
        START as u32,
        "a space that never waits for a slot is no demand on the key"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_window_never_exceeds_a_configured_key_ceiling() {
    brain_llm::egress::configure(EgressPolicy::Development);
    let stub = capped_stub(usize::MAX).await;
    let configured = NonZeroU32::new(24).expect("a ceiling");
    let pool = pool_with_ceiling(128)
        .with_key_ceilings(KeyCeilings::default().with(&stub.base, MODEL, configured));
    let client = extraction_client(&pool, &stub, space_tenant());
    let slots = Arc::new(pool.tenant_slots(space_tenant()));
    drain_one_space(&slots, &client, QUEUED).await;
    assert_eq!(pool.call_ceiling(), 128, "the process ceiling is higher");
    assert_eq!(window(&pool), 24, "the key's configured ceiling wins");
    assert!(
        stub.peak.load(Ordering::SeqCst) <= 24,
        "the provider never holds more than the configured ceiling: peak {}",
        stub.peak.load(Ordering::SeqCst)
    );

    let other = capped_stub(usize::MAX).await;
    let above = pool_with_ceiling(16).with_key_ceilings(KeyCeilings::default().with(
        &format!("{}/", other.base),
        MODEL,
        NonZeroU32::new(40).expect("a ceiling"),
    ));
    let client = extraction_client(&above, &other, space_tenant());
    let slots = Arc::new(above.tenant_slots(space_tenant()));
    drain_one_space(&slots, &client, QUEUED).await;
    assert_eq!(
        window(&above),
        40,
        "a configured ceiling above the process's also wins, whatever the trailing slash"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_window_shrinks_when_the_provider_throttles() {
    brain_llm::egress::configure(EgressPolicy::Development);
    let cap = 20;
    let stub = capped_stub(cap).await;
    let pool = pool_with_ceiling(128);
    let client = extraction_client(&pool, &stub, space_tenant());
    let slots = Arc::new(pool.tenant_slots(space_tenant()));
    drain_one_space(&slots, &client, QUEUED * 2).await;
    let summary = pool.limiter_summaries().remove(0);
    let throttles: u64 = summary.limit.throttles.iter().sum();
    assert!(
        stub.refused.load(Ordering::Relaxed) > 0 && throttles > 0,
        "the window grew past the provider's {cap} and was refused"
    );
    assert!(
        summary.limit.window <= 2 * cap as u32,
        "refusals halve the window back toward the provider's {cap}: window {}",
        summary.limit.window
    );
    assert!(
        summary.limit.window < 128,
        "a throttled key never reaches its ceiling"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_idle_space_holds_no_slots() {
    brain_llm::egress::configure(EgressPolicy::Development);
    let stub = capped_stub(usize::MAX).await;
    let pool = pool_with_ceiling(48);
    let client = extraction_client(&pool, &stub, space_tenant());
    let slots = Arc::new(pool.tenant_slots(space_tenant()));
    drain_one_space(&slots, &client, QUEUED).await;

    assert_eq!(
        slots.available(),
        slots.capacity(),
        "no slot outlives its call"
    );
    let summary = pool.limiter_summaries().remove(0);
    assert_eq!(
        summary.limit.in_flight, 0,
        "the key holds no call for an idle space"
    );
    assert_eq!(summary.waiting, 0);

    let neighbour = CredentialScope::from_identifier("neighbour-tenant");
    let _neighbours_client = extraction_client(&pool, &stub, neighbour);
    assert_eq!(
        pool.tenant_slots(neighbour).capacity(),
        summary.limit.window as usize,
        "an idle space takes no share of the key from a tenant beside it"
    );
}
