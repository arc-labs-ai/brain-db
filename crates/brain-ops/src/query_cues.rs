//! Query cues for PLAN and REASON: every distinct request text embedded once
//! as a query, off the shard's reactor, under the request's wall budget,
//! before the executor is built. The executor never embeds; it reads these.

use std::time::{Duration, Instant};

use brain_planner::executor::context::{QueryCue, QueryCues};
use brain_planner::ExecError;

use crate::context::OpsContext;
use crate::embedding::{embed_query_batch_reactor_safe, embed_query_reactor_safe};
use crate::error::OpError;
use crate::handlers::embed_credential::{caller_embedder_for, embedder_for, EmbedUse};

/// A request's text cues after embedding them under its wall budget.
pub enum CuePreparation {
    /// Every distinct text has its cue.
    Ready(QueryCues),
    /// The wall budget ran out before the cues were embedded; nothing executes.
    BudgetExhausted,
}

/// Resolves the caller's embedder and embeds each distinct text once as a query.
/// Resolution and embedding share the wall budget, leaving the remaining time
/// for execution. Empty inputs leave the budget untouched.
pub async fn prepare_query_cues(
    ctx: &OpsContext,
    texts: &[&str],
    wall_budget_ms: &mut u32,
) -> Result<CuePreparation, OpError> {
    let deadline = Instant::now() + Duration::from_millis(u64::from(*wall_budget_ms));
    prepare(ctx, None, texts, wall_budget_ms, deadline).await
}

pub async fn prepare_space_query_cues(
    ctx: &OpsContext,
    caller: &crate::RequestCaller,
    texts: &[&str],
    wall_budget_ms: &mut u32,
    deadline: Instant,
) -> Result<CuePreparation, OpError> {
    prepare(ctx, Some(caller), texts, wall_budget_ms, deadline).await
}

async fn prepare(
    ctx: &OpsContext,
    caller: Option<&crate::RequestCaller>,
    texts: &[&str],
    wall_budget_ms: &mut u32,
    deadline: Instant,
) -> Result<CuePreparation, OpError> {
    let mut distinct: Vec<&str> = Vec::with_capacity(texts.len());
    for &text in texts {
        if !distinct.contains(&text) {
            distinct.push(text);
        }
    }
    if distinct.is_empty() {
        return Ok(CuePreparation::Ready(QueryCues::new()));
    }

    let started = Instant::now();
    let wall_budget = Duration::from_millis(u64::from(*wall_budget_ms))
        .min(deadline.saturating_duration_since(started));
    let embedded = glommio::timer::timeout(wall_budget, async {
        let prepared = async {
            let resolved = match caller {
                Some(caller) => {
                    embedder_for(
                        ctx,
                        &caller.namespace,
                        caller.space_id.into(),
                        EmbedUse::Write,
                    )
                    .await
                }
                None => caller_embedder_for(ctx, EmbedUse::Write).await,
            };
            let embedder = match resolved {
                // The operator can serve cues when the tenant has no credential.
                Err(OpError::LlmCredentialMissing { namespace, .. }) => ctx.cue_cache.scoped(
                    &namespace,
                    caller
                        .map_or(ctx.executor.caller_space, |caller| caller.space_id)
                        .into(),
                    &ctx.executor.embedder,
                ),
                resolved => resolved?,
            };
            let vectors = match distinct.as_slice() {
                [text] => embed_query_reactor_safe(&embedder, text)
                    .await
                    .map(|vector| vec![vector]),
                _ => embed_query_batch_reactor_safe(&embedder, &distinct).await,
            };
            let vectors = vectors.map_err(ExecError::EmbedFailed)?;
            Ok::<_, OpError>((embedder.fingerprint(), vectors))
        }
        .await;
        Ok::<_, glommio::GlommioError<()>>(prepared)
    })
    .await;
    let remaining = wall_budget.saturating_sub(started.elapsed());
    *wall_budget_ms = u32::try_from(remaining.as_millis()).unwrap_or(u32::MAX);
    let Ok(prepared) = embedded else {
        *wall_budget_ms = 0;
        return Ok(CuePreparation::BudgetExhausted);
    };
    let (fingerprint, vectors) = prepared?;
    if vectors.len() != distinct.len() {
        return Err(ExecError::QueryCueInvalid {
            reason: format!(
                "embedder returned {} vectors for {} texts",
                vectors.len(),
                distinct.len()
            ),
        }
        .into());
    }

    let mut cues = QueryCues::new();
    for (text, vector) in distinct.into_iter().zip(vectors) {
        cues.insert(
            text.to_owned(),
            QueryCue::new(fingerprint, vector.to_vec())?,
        )?;
    }
    Ok(CuePreparation::Ready(cues))
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::sync::Arc;

    use brain_core::SpaceId;
    use brain_embed::{Dispatcher, EmbedBatchFuture, EmbedError, EmbedFuture, VECTOR_DIM};

    use crate::dispatch::{build_per_request_ctx, RequestCaller};
    use crate::embed_credential::{TenantEmbedderResolutionError, TenantEmbedderResolver};
    use crate::test_support::{keyed_ops_context_for_tests, run_in_glommio};

    const NAMESPACE: &str = "query-cue-tenant";
    const SPACE: [u8; 16] = [7; 16];

    struct FixtureEmbedder(u8);

    impl Dispatcher for FixtureEmbedder {
        fn embed<'a>(&'a self, _: &'a str) -> EmbedFuture<'a> {
            Box::pin(async {
                if self.0 == 0 {
                    return Err(EmbedError::ProviderAuth {
                        provider: "fixture",
                    });
                }
                Ok([f32::from(self.0); VECTOR_DIM])
            })
        }

        fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            panic!("these requests exercise the single query pass")
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn occupies_calling_thread(&self) -> bool {
            false
        }

        fn fingerprint(&self) -> [u8; 16] {
            [self.0; 16]
        }
    }

    #[derive(Debug)]
    struct Resolver {
        delay: Duration,
        selection: Result<Option<u8>, ()>,
    }

    impl TenantEmbedderResolver for Resolver {
        fn embedder_for(
            &self,
            namespace: &str,
            space: [u8; 16],
        ) -> Result<Option<Arc<dyn Dispatcher>>, TenantEmbedderResolutionError> {
            assert_eq!(namespace, NAMESPACE);
            assert_eq!(space, SPACE);
            std::thread::sleep(self.delay);
            self.selection
                .map(|selected| {
                    selected.map(|id| Arc::new(FixtureEmbedder(id)) as Arc<dyn Dispatcher>)
                })
                .map_err(|()| TenantEmbedderResolutionError::TransportUnavailable)
        }
    }

    fn scoped_context(root: &std::path::Path, resolver: Resolver) -> OpsContext {
        let fixture = keyed_ops_context_for_tests(Arc::new(FixtureEmbedder(3)), root);
        let ctx = fixture
            .ctx
            .with_tenant_embedder_resolver(Some(Arc::new(resolver)));
        let caller = RequestCaller::from_scope(
            SpaceId(uuid::Uuid::from_bytes(SPACE)),
            [0; 16],
            [1; 16],
            NAMESPACE.to_owned(),
            0,
        );
        build_per_request_ctx(&caller, &ctx).unwrap().unwrap()
    }

    fn assert_cue(prepared: CuePreparation, id: u8) {
        let CuePreparation::Ready(cues) = prepared else {
            panic!("expected prepared cue");
        };
        let cue = cues.get("release").unwrap();
        assert_eq!(cue.vector(), &[f32::from(id); VECTOR_DIM]);
        assert_eq!(cue.fingerprint(), &[id; 16]);
    }

    #[test]
    fn prepare_query_cues_selects_registered_embedder() {
        run_in_glommio(|| async {
            let root = tempfile::tempdir().unwrap();
            let ctx = scoped_context(
                root.path(),
                Resolver {
                    delay: Duration::from_millis(20),
                    selection: Ok(Some(4)),
                },
            );
            let mut budget = 1_000;
            let prepared = prepare_query_cues(&ctx, &["release"], &mut budget)
                .await
                .unwrap();
            assert_cue(prepared, 4);
            assert!(budget <= 980, "resolution time was not charged");
        });
    }

    #[test]
    fn prepare_query_cues_uses_operator_for_absent_registration() {
        run_in_glommio(|| async {
            let root = tempfile::tempdir().unwrap();
            let ctx = scoped_context(
                root.path(),
                Resolver {
                    delay: Duration::ZERO,
                    selection: Ok(None),
                },
            )
            .with_no_embed_credential_policy(
                crate::embed_credential::NoEmbedCredentialPolicy::RefuseWrite,
            );
            let mut budget = 1_000;
            let prepared = prepare_query_cues(&ctx, &["release"], &mut budget)
                .await
                .unwrap();
            assert_cue(prepared, 3);
        });
    }

    #[test]
    fn prepare_query_cues_deadline_includes_resolution() {
        run_in_glommio(|| async {
            let root = tempfile::tempdir().unwrap();
            let ctx = scoped_context(
                root.path(),
                Resolver {
                    delay: Duration::from_millis(150),
                    selection: Ok(Some(4)),
                },
            );
            let mut budget = 25;
            let prepared = prepare_query_cues(&ctx, &["release"], &mut budget)
                .await
                .unwrap();
            assert!(matches!(prepared, CuePreparation::BudgetExhausted));
            assert_eq!(budget, 0);
        });
    }

    #[test]
    fn prepare_query_cues_propagates_resolver_error() {
        run_in_glommio(|| async {
            let root = tempfile::tempdir().unwrap();
            let ctx = scoped_context(
                root.path(),
                Resolver {
                    delay: Duration::ZERO,
                    selection: Err(()),
                },
            );
            let mut budget = 1_000;
            let prepared = prepare_query_cues(&ctx, &[], &mut budget).await.unwrap();
            let CuePreparation::Ready(cues) = prepared else {
                panic!("empty requests need no embedder");
            };
            assert!(cues.is_empty());
            assert_eq!(budget, 1_000);
            assert!(matches!(
                prepare_query_cues(&ctx, &["release"], &mut budget).await,
                Err(OpError::NamespaceStorageUnavailable { .. })
            ));
        });
    }

    #[test]
    fn prepare_query_cues_propagates_provider_error() {
        run_in_glommio(|| async {
            let root = tempfile::tempdir().unwrap();
            let ctx = scoped_context(
                root.path(),
                Resolver {
                    delay: Duration::ZERO,
                    selection: Ok(Some(0)),
                },
            );
            let mut budget = 1_000;
            assert!(matches!(
                prepare_query_cues(&ctx, &["release"], &mut budget).await,
                Err(OpError::ExecError(ExecError::EmbedFailed(
                    EmbedError::ProviderAuth {
                        provider: "fixture"
                    }
                )))
            ));
        });
    }
}
