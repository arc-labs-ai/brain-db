//! Cross-runtime bridge between the per-shard Glommio executor and a
//! Tokio runtime where `reqwest` lives.
//!
//! Only the Ollama backend needs this. Every other model-backed stage goes
//! through a `brain-llm` provider client, which arrives already bridged
//! from the credential resolver.
//!
//! ## Why this exists
//!
//! Every per-shard task runs on a Glommio
//! `LocalExecutor`. Glommio has its own I/O reactor (io_uring) and
//! doesn't share Tokio's. A `reqwest::Response::text().await` polled
//! inside a Glommio task hangs (its waker is never armed by Glommio's
//! event loop). `reqwest::blocking` is the other obvious choice but
//! blocks the entire shard's executor for the duration of the HTTP
//! round-trip — a tail-latency catastrophe at scale.
//!
//! The bridge owns a small multi-thread Tokio runtime (1 worker
//! thread, named `brain-llm`). A `SummarizerBridge::request()` call
//! posts a `BridgeRequest` over a `flume` channel; a worker task on
//! the Tokio side executes the reqwest call and sends the result
//! back over the request's per-call reply channel. flume's
//! `send_async` / `recv_async` are runtime-agnostic, so both ends
//! `.await` cleanly under whichever runtime owns them.
//!
//! The HTTP client is `brain_llm::egress::client()`, so the summarizer reaches
//! only an address the deployment's egress policy permits and never a proxy or
//! a redirect target.

#![cfg(feature = "summarizer-ollama")]

use std::io;
use std::sync::Arc;
use std::time::Duration;

use brain_workers::SummarizerError;
use tracing::debug;

#[cfg(feature = "summarizer-ollama")]
use crate::llm::ollama::OllamaRequest;

/// The cross-runtime bridge handle. Cloneable (the inner state is
/// `Arc`-wrapped). One bridge per server — the consolidation worker's
/// built-in cadence is 300 s, so a single concurrent in-flight LLM
/// call is plenty.
#[derive(Clone)]
pub(crate) struct SummarizerBridge {
    inner: Arc<Inner>,
}

struct Inner {
    tx: flume::Sender<BridgeRequest>,
    /// Hold the runtime so the worker thread stays alive for the
    /// life of the bridge. When the bridge drops, `tx` drops →
    /// worker exits → runtime drops → thread joins.
    _runtime: tokio::runtime::Runtime,
}

pub(crate) enum BridgePayload {
    #[cfg(feature = "summarizer-ollama")]
    Ollama(OllamaRequest),
}

pub(crate) struct BridgeRequest {
    pub payload: BridgePayload,
    pub reply: flume::Sender<Result<String, SummarizerError>>,
}

impl SummarizerBridge {
    pub(crate) fn new(timeout: Duration) -> io::Result<Self> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .thread_name("brain-llm")
            .enable_all()
            .build()?;
        let (tx, rx) = flume::bounded::<BridgeRequest>(64);
        runtime.spawn(worker_loop(rx, timeout));
        Ok(Self {
            inner: Arc::new(Inner {
                tx,
                _runtime: runtime,
            }),
        })
    }

    /// Post a request through the bridge. Returns the response body
    /// (the parsed completion text) or a `SummarizerError`.
    pub(crate) async fn request(&self, payload: BridgePayload) -> Result<String, SummarizerError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.inner
            .tx
            .send_async(BridgeRequest {
                payload,
                reply: reply_tx,
            })
            .await
            .map_err(|_| SummarizerError::Failed("summarizer bridge channel closed".into()))?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| SummarizerError::Failed("summarizer bridge reply channel closed".into()))?
    }
}

async fn worker_loop(rx: flume::Receiver<BridgeRequest>, timeout: Duration) {
    // The summarizer's prompt is a tenant's memory text, so it leaves this
    // process on the same client every credential-bearing request does: each
    // address is judged as the connection is made, no proxy environment
    // variable is read, and no redirect is followed. The loopback an operator
    // runs Ollama on is permitted by default; any other address the operator
    // dials is declared in `[egress]`.
    let client = brain_llm::egress::client();
    while let Ok(req) = rx.recv_async().await {
        let result = match req.payload {
            #[cfg(feature = "summarizer-ollama")]
            BridgePayload::Ollama(call) => {
                crate::llm::ollama::execute(&client, call, timeout).await
            }
        };
        if req.reply.send_async(result).await.is_err() {
            debug!("summarizer bridge reply receiver dropped before result");
        }
    }
    debug!("summarizer bridge worker exiting");
}
