//! What a client and a tenant see when the embedding provider fails.
//!
//! The provider is never reached: a failing provider is a hand-built
//! `EmbedError`, a scripted `TenantEmbedderResolver`, or a scripted
//! `EmbedTransport` under a real `ApiDispatcher` and its key window.
//!
//! - `wire_mapping`: a provider throttle or timeout reaches the client as a
//!   retryable overload carrying the provider's wait, never as an engine
//!   fault.
//! - `read_fallback`: a tenant whose registered embedding key cannot be used
//!   still reads through the operator's embedder, counted against its own
//!   share, while a write in the same state is refused.
//! - `query_hedge`: a recall's query hedge that waits for its key's only slot
//!   is dropped when the first request answers, leaking neither a slot nor a
//!   waiter.

use brain_embed::EmbedError;
use brain_ops::{ErrorCode, OpError};
use brain_planner::ExecError;

/// The key every scripted provider here was given; it must never reach an
/// error.
const KEY: &str = "sk-deep-provider-failures-0123456789";

fn assert_no_key(error: &impl std::fmt::Debug, display: &str) {
    let debug = format!("{error:?}");
    for text in [display, debug.as_str()] {
        assert!(!text.contains(KEY), "the key reached an error: {text}");
    }
}

mod wire_mapping {
    use super::*;

    fn embed_failed(error: EmbedError) -> OpError {
        OpError::ExecError(ExecError::EmbedFailed(error))
    }

    /// Recall (`query_cues.rs`) and encode (`handlers/encode.rs`) wrap an
    /// embed failure the same way, so one mapping answers both.
    #[test]
    fn a_provider_throttle_reaches_the_client_as_an_overload_with_its_wait() {
        let error = embed_failed(EmbedError::ProviderRateLimit {
            provider: "openai",
            retry_after_ms: 3_000,
        });
        assert_eq!(
            error.error_code(),
            ErrorCode::Overloaded,
            "a provider throttle is capacity, not an engine fault"
        );
        assert_eq!(
            error.retry_after_ms(),
            Some(3_000),
            "the client waits what the provider asked"
        );
        assert_no_key(&error, &error.to_string());
    }

    #[test]
    fn a_provider_timeout_reaches_the_client_as_a_retryable_overload() {
        let error = embed_failed(EmbedError::ProviderTimeout { provider: "openai" });
        assert_eq!(error.error_code(), ErrorCode::Overloaded);
        assert!(
            error.retry_after_ms().is_some(),
            "a retryable answer carries a retry hint"
        );
    }

    #[test]
    fn a_vector_space_mismatch_keeps_its_own_code() {
        let error = embed_failed(EmbedError::VectorSpaceMismatch {
            bound: "bound-space".into(),
            measured: "other-space".into(),
        });
        assert_eq!(error.error_code(), ErrorCode::VectorSpaceMismatch);
        assert_eq!(
            error.retry_after_ms(),
            None,
            "a space mismatch is not a wait"
        );
    }

    #[test]
    fn a_provider_error_never_quotes_a_key_it_was_not_given() {
        // The engine adds nothing to the provider's message: what reaches the
        // client is exactly what the embed error carried.
        let error = embed_failed(EmbedError::ProviderAuth { provider: "openai" });
        assert_no_key(&error, &error.to_string());
        assert_eq!(error.retry_after_ms(), None);
    }
}

#[cfg(target_os = "linux")]
mod read_fallback {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use brain_embed::{Dispatcher, VECTOR_DIM};
    use brain_ops::embed_credential::{TenantEmbedderResolutionError, TenantEmbedderResolver};
    use brain_ops::handlers::embed_credential::{embedder_for, EmbedUse};

    const NAMESPACE: &str = "tenant-with-a-broken-key";
    const SPACE: [u8; 16] = [7; 16];

    /// The operator's embedder, counting what it is asked.
    struct Operator {
        calls: Arc<AtomicUsize>,
    }

    impl Dispatcher for Operator {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Box::pin(async { Ok([0.5; VECTOR_DIM]) })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Box::pin(async move { Ok(vec![[0.5; VECTOR_DIM]; texts.len()]) })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    /// Why the tenant's registered key cannot be used.
    #[derive(Clone, Copy, Debug)]
    enum Broken {
        Changed,
        Endpoint,
        Transport,
        Build,
    }

    impl Broken {
        fn error(self) -> TenantEmbedderResolutionError {
            match self {
                Self::Changed => TenantEmbedderResolutionError::CredentialChanged,
                Self::Endpoint => TenantEmbedderResolutionError::InvalidEndpoint("scheme"),
                Self::Transport => TenantEmbedderResolutionError::TransportUnavailable,
                Self::Build => TenantEmbedderResolutionError::DispatcherBuild,
            }
        }
    }

    #[derive(Debug)]
    struct BrokenKey(Broken);

    impl TenantEmbedderResolver for BrokenKey {
        fn embedder_for(
            &self,
            namespace: &str,
            _space: [u8; 16],
        ) -> Result<Option<Arc<dyn Dispatcher>>, TenantEmbedderResolutionError> {
            assert_eq!(namespace, NAMESPACE);
            Err(self.0.error())
        }
    }

    const ALL: [Broken; 4] = [
        Broken::Changed,
        Broken::Endpoint,
        Broken::Transport,
        Broken::Build,
    ];

    #[test]
    fn a_read_whose_tenant_key_cannot_be_used_is_served_by_the_operator() {
        brain_ops::test_support::run_in_glommio(|| async {
            let dir = tempfile::tempdir().expect("a shard root");
            let calls = Arc::new(AtomicUsize::new(0));
            let fixture = brain_ops::test_support::keyed_ops_context_for_tests(
                Arc::new(Operator {
                    calls: Arc::clone(&calls),
                }),
                dir.path(),
            );
            for (n, broken) in ALL.into_iter().enumerate() {
                let ctx = fixture
                    .ctx
                    .clone()
                    .with_tenant_embedder_resolver(Some(Arc::new(BrokenKey(broken))));
                let before = calls.load(Ordering::Relaxed);
                let embedder = embedder_for(&ctx, NAMESPACE, SPACE, EmbedUse::Read)
                    .await
                    .unwrap_or_else(|error| panic!("{broken:?}: a read is never refused: {error}"));
                let cue = format!("cue number {n}");
                embedder
                    .embed_query(&cue)
                    .await
                    .unwrap_or_else(|error| panic!("{broken:?}: {error}"));
                assert_eq!(
                    calls.load(Ordering::Relaxed),
                    before + 1,
                    "{broken:?}: the operator's embedder serves the cue, billed to the operator"
                );
            }
        });
    }

    #[test]
    fn a_write_whose_tenant_key_cannot_be_used_is_refused_as_retryable_storage() {
        brain_ops::test_support::run_in_glommio(|| async {
            let dir = tempfile::tempdir().expect("a shard root");
            let calls = Arc::new(AtomicUsize::new(0));
            let fixture = brain_ops::test_support::keyed_ops_context_for_tests(
                Arc::new(Operator {
                    calls: Arc::clone(&calls),
                }),
                dir.path(),
            );
            for broken in ALL {
                let ctx = fixture
                    .ctx
                    .clone()
                    .with_tenant_embedder_resolver(Some(Arc::new(BrokenKey(broken))));
                let Err(error) = embedder_for(&ctx, NAMESPACE, SPACE, EmbedUse::Write).await else {
                    panic!("{broken:?}: a write is never embedded on the operator's key");
                };
                assert!(
                    matches!(error, OpError::NamespaceStorageUnavailable { .. }),
                    "{broken:?}: {error}"
                );
                assert_eq!(error.error_code(), ErrorCode::InternalError);
                assert_no_key(&error, &error.to_string());
            }
            assert_eq!(
                calls.load(Ordering::Relaxed),
                0,
                "no write reached the operator's embedder"
            );
        });
    }
}

#[cfg(target_os = "linux")]
mod query_hedge {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    use brain_embed::{Dispatcher, VECTOR_DIM};
    use brain_llm::embedding::transport::{EmbedHttpFuture, EmbedHttpRequest, EmbedHttpResponse};
    use brain_llm::providers::limiter::{LimitBounds, LimiterLabel, ProviderLimiter};
    use brain_llm::{
        ApiDispatcher, CredentialScope, EmbedEndpoint, EmbedTransport, OpenAiEmbeddings,
        VectorSpaceReference, IDENTITY_PROBE_INPUTS,
    };
    use brain_ops::{embed_query_hedged, HedgeOutcome, QueryEmbedHedge};

    /// The longest the provider holds the first request waiting for the
    /// hedge to queue, and the longest the test waits for the dropped hedge's
    /// waiter to leave the window. Reaching either bound fails the test: the
    /// first through `SlowProvider::hedge_parked`, the second through the
    /// window's final counts.
    const SETTLE_BOUND: Duration = Duration::from_secs(30);

    fn unit(lane: usize) -> Vec<f32> {
        let mut row = vec![0.0_f32; VECTOR_DIM];
        row[lane] = 1.0;
        row
    }

    /// Answers every request with one unit row from a thread of its own, so
    /// the caller's executor is never blocked. The first request is held
    /// until a second caller waits in `window` for the slot it holds;
    /// `hedge_parked` records that the wait was seen.
    struct SlowProvider {
        requests: AtomicUsize,
        window: Arc<ProviderLimiter>,
        hedge_parked: Arc<AtomicBool>,
    }

    impl EmbedTransport for SlowProvider {
        fn post<'a>(&'a self, request: EmbedHttpRequest) -> EmbedHttpFuture<'a> {
            let first = self.requests.fetch_add(1, Ordering::SeqCst) == 0;
            assert_eq!(
                request.api_key, KEY,
                "the dispatcher sends the key it was given"
            );
            let (answer, answered) = tokio::sync::oneshot::channel();
            let window = Arc::clone(&self.window);
            let hedge_parked = Arc::clone(&self.hedge_parked);
            std::thread::spawn(move || {
                let started = std::time::Instant::now();
                while first && started.elapsed() < SETTLE_BOUND {
                    if window.summary().waiting > 0 {
                        hedge_parked.store(true, Ordering::SeqCst);
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                let body = serde_json::json!({
                    "object": "list",
                    "data": [{"object": "embedding", "index": 0, "embedding": unit(0)}],
                    "model": "stub-embed",
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                })
                .to_string();
                let _ = answer.send(EmbedHttpResponse::new(200, 0, body.into_bytes()));
            });
            Box::pin(async move {
                answered.await.map_err(|_| EmbedError::ProviderTransport {
                    provider: "openai",
                    detail: "the stub dropped its answer".into(),
                })
            })
        }
    }

    #[test]
    fn a_hedge_waiting_for_the_keys_only_slot_is_dropped_without_leaking_it() {
        let window = Arc::new(ProviderLimiter::new(
            LimiterLabel {
                provider: "openai",
                model: Arc::from("stub-embed"),
            },
            LimitBounds::new(1, 1, 1),
        ));
        let transport = Arc::new(SlowProvider {
            requests: AtomicUsize::new(0),
            window: Arc::clone(&window),
            hedge_parked: Arc::new(AtomicBool::new(false)),
        });
        let width = u32::try_from(VECTOR_DIM).expect("the stored width fits a u32");
        let endpoint = EmbedEndpoint::new(
            "stub-openai",
            "https://embed.example/v1",
            "stub-embed",
            width,
        )
        .expect("an https endpoint");
        let rows: Vec<Vec<f32>> = (0..IDENTITY_PROBE_INPUTS.len()).map(unit).collect();
        let identity = VectorSpaceReference::measure(&rows)
            .expect("a measurable space")
            .identity();
        let dispatcher: Arc<dyn Dispatcher> = Arc::new(
            ApiDispatcher::with_transport(
                OpenAiEmbeddings::new(endpoint, KEY).expect("a key"),
                Arc::clone(&transport) as Arc<dyn EmbedTransport>,
                &identity,
            )
            .with_admission(
                Arc::clone(&window),
                CredentialScope::from_identifier("hedged"),
            ),
        );

        let (first, later) = {
            let dispatcher = Arc::clone(&dispatcher);
            let window = Arc::clone(&window);
            brain_ops::test_support::run_in_glommio(move || async move {
                let hedge = QueryEmbedHedge::from_millis(250).expect("a short hedge");
                let first = embed_query_hedged(&dispatcher, "the cue", hedge).await;
                // The dropped hedge leaves the window from the provider
                // runtime, after its admission task is cancelled.
                let started = std::time::Instant::now();
                while (window.summary().waiting, window.in_flight()) != (0, 0)
                    && started.elapsed() < SETTLE_BOUND
                {
                    glommio::timer::sleep(Duration::from_millis(1)).await;
                }
                let later =
                    embed_query_hedged(&dispatcher, "the next cue", QueryEmbedHedge::Off).await;
                ((first.result.is_ok(), first.outcome), later.result.is_ok())
            })
        };

        assert!(
            transport.hedge_parked.load(Ordering::SeqCst),
            "the hedge waited in the window for the slot the first request held"
        );
        assert_eq!(
            first,
            (true, HedgeOutcome::PrimaryWon),
            "the hedge fired, waited for the slot the first request held, and lost"
        );
        assert!(
            later,
            "the slot came back: the next embed on a one-slot key is admitted"
        );
        assert_eq!(
            transport.requests.load(Ordering::SeqCst),
            2,
            "the hedge never reached the provider; only the two answered requests did"
        );
        assert_eq!(window.in_flight(), 0, "no slot outlives its request");
        assert_eq!(window.summary().waiting, 0, "no waiter outlives its hedge");
        assert_eq!(window.window(), 1);
    }
}
