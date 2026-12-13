//! ENCODE admission and preparation for a published space.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits;
use brain_ops::handlers::encode::{PreparedNativeEncode, ValidatedNativeEncode};
use brain_ops::test_support::run_in_glommio;
use brain_ops::{ErrorCode, OpError};
use brain_protocol::EncodeRequest;

// The shared fixture also supplies record seeding for read-path tests.
#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");
}

use published_space::PublishedSpace;

const SPACE: &str = "encode";

struct FixtureDispatcher;

impl Dispatcher for FixtureDispatcher {
    fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async { Ok([0.0; VECTOR_DIM]) })
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn fingerprint(&self) -> [u8; 16] {
        [0xAB; 16]
    }
}

async fn prepare(
    fixture: &PublishedSpace,
    (key, request): ([u8; 16], EncodeRequest),
    resolver: Option<Arc<dyn brain_llm::LlmCredentialResolver>>,
) -> Result<PreparedNativeEncode, OpError> {
    let space = fixture.space(SPACE);
    let caller = fixture.caller(space, bits::FULL).with_operation_key(key);
    let ctx = fixture
        .context_for(space)
        .clone()
        .with_llm_credential_resolver(resolver);
    ValidatedNativeEncode::new(request, &caller, &ctx.planner_ctx)?
        .select(&ctx, fixture.namespace(), fixture.read(space).identity())
        .await
}

fn encode_req(request_id: [u8; 16], text: &str) -> ([u8; 16], EncodeRequest) {
    (
        request_id,
        EncodeRequest {
            speaker: None,
            text: text.into(),
            session_id: 42,
            txn_id: None,
            occurred_at_unix_nanos: None,
            act_as: None,
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        },
    )
}

/// The shard executor must be able to run a second operation while the model
/// call is in flight. A dispatcher that sleeps makes the assertion independent
/// of model speed: inline embedding makes the second operation observe a
/// finished embed, while the blocking-pool path observes it still running.
#[test]
fn same_shard_operation_progresses_during_offloaded_embed() {
    run_in_glommio(|| async {
        struct SlowDispatcher {
            started: Arc<AtomicBool>,
            finished: Arc<AtomicBool>,
        }

        impl Dispatcher for SlowDispatcher {
            fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
                Box::pin(async move {
                    self.started.store(true, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(100));
                    self.finished.store(true, Ordering::SeqCst);
                    Ok([0.0; VECTOR_DIM])
                })
            }

            fn embed_batch<'a>(
                &'a self,
                texts: &'a [&'a str],
            ) -> brain_embed::EmbedBatchFuture<'a> {
                Box::pin(async move {
                    let mut out = Vec::with_capacity(texts.len());
                    for t in texts {
                        out.push(self.embed(t).await?);
                    }
                    Ok(out)
                })
            }

            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0xAD; 16]
            }
        }

        let started = Arc::new(AtomicBool::new(false));
        let finished = Arc::new(AtomicBool::new(false));
        let second_operation_completed = Arc::new(AtomicBool::new(false));
        let embedder: Arc<dyn Dispatcher> = Arc::new(SlowDispatcher {
            started: started.clone(),
            finished: finished.clone(),
        });

        let fixture = PublishedSpace::new(embedder, &[SPACE]);
        let prepared = prepare(&fixture, encode_req([1; 16], "slow cue"), None)
            .await
            .unwrap();
        let embed = prepared.embed();
        let second = async {
            while !started.load(Ordering::SeqCst) {
                glommio::timer::sleep(Duration::from_millis(1)).await;
            }
            second_operation_completed.store(true, Ordering::SeqCst);
            !finished.load(Ordering::SeqCst)
        };
        let (embedded, progressed_while_in_flight) = futures_lite::future::zip(embed, second).await;

        assert!(embedded.is_ok());
        assert!(second_operation_completed.load(Ordering::SeqCst));
        assert!(progressed_while_in_flight);
    });
}

/// Resolver that definitively has no credential for any namespace.
struct NoCredentialResolver;

impl brain_llm::LlmCredentialResolver for NoCredentialResolver {
    fn client_for<'a>(
        &'a self,
        _namespace: &'a str,
        _preferred_model: Option<&'a str>,
    ) -> brain_llm::CredentialFuture<'a> {
        Box::pin(async { brain_llm::CredentialOutcome::Missing })
    }

    fn can_serve(&self, _namespace: &str, _preferred_model: Option<&str>) -> Option<bool> {
        Some(false)
    }

    fn missing_reason(&self, namespace: &str) -> String {
        format!("no provider key registered for {namespace}")
    }
}

/// Resolver that cannot answer without I/O — the cold-cache case.
struct UnknownCredentialResolver;

impl brain_llm::LlmCredentialResolver for UnknownCredentialResolver {
    fn client_for<'a>(
        &'a self,
        _namespace: &'a str,
        _preferred_model: Option<&'a str>,
    ) -> brain_llm::CredentialFuture<'a> {
        Box::pin(async { brain_llm::CredentialOutcome::Unavailable })
    }

    fn can_serve(&self, _namespace: &str, _preferred_model: Option<&str>) -> Option<bool> {
        None
    }
}

#[test]
fn encode_without_an_llm_credential_is_rejected_at_the_door() {
    run_in_glommio(|| async {
        let fixture = PublishedSpace::new(Arc::new(FixtureDispatcher), &[SPACE]);
        let err = prepare(
            &fixture,
            encode_req([9; 16], "ungroundable"),
            Some(Arc::new(NoCredentialResolver)),
        )
        .await
        .err()
        .expect("a namespace with no provider key must not accept writes");

        assert_eq!(err.error_code(), ErrorCode::LlmCredentialMissing);
        assert!(
            err.to_string().contains("no provider key registered"),
            "the error must say what the operator has to fix: {err}"
        );
    });
}

#[test]
fn encode_is_admitted_when_credential_state_is_unknown() {
    run_in_glommio(|| async {
        let fixture = PublishedSpace::new(Arc::new(FixtureDispatcher), &[SPACE]);
        prepare(
            &fixture,
            encode_req([10; 16], "admitted on unknown"),
            Some(Arc::new(UnknownCredentialResolver)),
        )
        .await
        .expect("an unknown credential state must admit the write");
    });
}

#[test]
fn encode_is_admitted_when_no_resolver_is_wired() {
    run_in_glommio(|| async {
        let fixture = PublishedSpace::new(Arc::new(FixtureDispatcher), &[SPACE]);
        prepare(&fixture, encode_req([11; 16], "no resolver wired"), None)
            .await
            .expect("no resolver must admit the write");
    });
}

#[test]
fn encode_blank_text_is_rejected_at_planner() {
    run_in_glommio(|| async {
        let fixture = PublishedSpace::new(Arc::new(FixtureDispatcher), &[SPACE]);
        for blank in ["", " ", "   ", "\t\n", "\u{00a0}"] {
            let err = prepare(&fixture, encode_req([0x61; 16], blank), None)
                .await
                .err()
                .expect("blank text must be rejected upstream of the writer");
            assert_eq!(err.error_code(), ErrorCode::InvalidRequest, "{blank:?}");
            let msg = format!("{err:?}");
            assert!(
                msg.contains("text"),
                "{blank:?}: should name the field, got {msg}"
            );
            assert!(
                msg.contains("non-whitespace"),
                "{blank:?}: should state the rule, got {msg}"
            );
        }
    });
}
