//! SPACE_LIST reads the effective caller's namespace catalog.

use brain_protocol::envelope::request::SpaceListRequest;
use brain_protocol::envelope::response::{SpaceListResponse, SpaceView};

use crate::context::OpsContext;
use crate::error::OpError;

use super::limits::SPACE_LIST_MAX_LIMIT;

pub async fn handle_space_list(
    req: SpaceListRequest,
    ctx: &OpsContext,
) -> Result<SpaceListResponse, OpError> {
    let ns = ctx.executor.caller_namespace;
    let rtxn = ctx
        .executor
        .tenant_store()?
        .read_txn()
        .map_err(|e| OpError::Internal(format!("space_list read: {e}")))?;
    let limit = if req.limit == 0 {
        SPACE_LIST_MAX_LIMIT
    } else {
        (req.limit as usize).min(SPACE_LIST_MAX_LIMIT)
    };
    let rows = brain_metadata::space_list(&rtxn, ns.raw(), limit)
        .map_err(|e| OpError::Internal(format!("space_list: {e}")))?;
    let bound_space_id: [u8; 16] = ctx.executor.caller_space.into();
    let bound_space_name = ctx.executor.caller_space_string.clone();
    let spaces = rows
        .into_iter()
        .map(|e| {
            let space = if e.meta.space_string.is_empty() && e.space_id == bound_space_id {
                bound_space_name.clone()
            } else {
                e.meta.space_string
            };
            SpaceView {
                space,
                created_at_unix_nanos: e.meta.created_at_unix_nanos,
                last_active_unix_nanos: e.meta.last_active_unix_nanos,
                memory_count: e.meta.memory_count,
                session_count: e.meta.session_count,
            }
        })
        .collect();
    Ok(SpaceListResponse {
        spaces,
        // Spaces are spread across shards by hash(space), and this handler
        // sees only its own shard, so the listing covers everything exactly
        // when the deployment has one shard.
        // TODO(tenancy): add bounded cross-shard scatter-gather.
        cross_shard_complete: ctx.single_shard_deployment(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::NamespaceId;
    use brain_embed::{Dispatcher, VECTOR_DIM};
    use brain_index::{IndexParams, SharedHnsw};
    use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
    use brain_metadata::MetadataDb;
    use brain_planner::SharedMetadataDb;
    use std::sync::Arc;

    struct MockDispatcher;

    impl Dispatcher for MockDispatcher {
        fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(texts.iter().map(|_| [0.0; VECTOR_DIM]).collect()) })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0xAB; 16]
        }
    }

    /// A shard whose registry already holds the tenants these tests dispatch
    /// as.
    ///
    /// Key material is addressed by the namespace NAME, so a namespace with no
    /// registry row opens keyless: it mints no space key and provisions no
    /// space. `as_caller` and `space_id` name tenant `n` as `ns<n>`, so each
    /// tenant has to hold the id the registry allocated that name.
    fn build_ctx() -> (tempfile::TempDir, OpsContext) {
        let dir = tempfile::tempdir().expect("tempdir");
        let metadata: SharedMetadataDb =
            Arc::new(MetadataDb::open(dir.path().join("meta.redb")).expect("open metadata"));
        {
            let wtxn = metadata.write_txn().expect("registry txn");
            for id in [1u32, 2] {
                assert_eq!(
                    brain_metadata::namespace::namespace_intern_or_get(
                        &wtxn,
                        &format!("ns{id}"),
                        1,
                    )
                    .expect("intern namespace"),
                    brain_core::NamespaceId::from(id),
                    "ns{id} must hold the id these fixtures dispatch under",
                );
            }
            wtxn.commit().expect("registry commit");
        }
        let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).expect("hnsw");
        let stores = crate::test_support::keyed_stores_for_tests(metadata.clone(), dir.path());
        let cleanup = Arc::new(crate::handlers::HypeCleanup::new());
        let writer = Arc::new(crate::RealWriterHandle::new_with_hype_cleanup(
            stores.clone(),
            hnsw_writer,
            cleanup.clone(),
        ));
        let embedder: Arc<dyn Dispatcher> = Arc::new(MockDispatcher);
        let executor = crate::test_support::executor_sharing_stores(
            embedder.clone(),
            shared.clone(),
            stores.clone(),
            writer,
        );
        let (lexical, semantic, graph) =
            crate::test_support::retrievers_for_tests(embedder, shared, stores);
        let ctx = OpsContext::new_with_hype_cleanup(executor, lexical, semantic, graph, cleanup);
        (dir, ctx)
    }

    fn as_caller(ctx: &OpsContext, namespace: u32, space_string: &str) -> OpsContext {
        let mut owned = ctx.clone();
        let space =
            brain_core::SpaceId::derive_from_string(&format!("ns{namespace}"), space_string);
        owned.executor = owned
            .executor
            .with_caller_namespace(brain_core::NamespaceId::from(namespace))
            .with_caller_space(space)
            .with_caller_space_string(space_string.to_string());
        owned
    }

    fn list_req(limit: u32) -> SpaceListRequest {
        SpaceListRequest {
            limit,
            act_as: None,
        }
    }

    fn seed_space(ctx: &OpsContext, namespace: u32, name: &str, label: &str) {
        let id = brain_core::SpaceId::derive_from_string(&format!("ns{namespace}"), name);
        let store = crate::test_support::tenant_store_for(ctx, NamespaceId::from(namespace));
        let write = store.write_txn().expect("catalog write");
        write
            .open_table(SPACES_TABLE)
            .expect("spaces table")
            .insert(
                &space_key(namespace, id.into()),
                &SpaceMetadata::new(1, label.into(), None),
            )
            .expect("seed space row");
        write.commit().expect("commit space row");
    }

    /// Listing returns only spaces owned by the caller's namespace.
    #[tokio::test]
    async fn list_enumerates_only_the_callers_namespace() {
        let (_dir, ctx) = build_ctx();
        seed_space(&ctx, 1, "alpha", "alpha");
        for name in ["beta-one", "beta-two"] {
            seed_space(&ctx, 2, name, name);
        }
        let first = handle_space_list(list_req(0), &as_caller(&ctx, 1, "alpha"))
            .await
            .expect("list namespace 1");
        let mut second: Vec<_> = handle_space_list(list_req(0), &as_caller(&ctx, 2, "ignored"))
            .await
            .expect("list namespace 2")
            .spaces
            .into_iter()
            .map(|row| row.space)
            .collect();
        second.sort();
        assert_eq!(
            first
                .spaces
                .iter()
                .map(|row| row.space.as_str())
                .collect::<Vec<_>>(),
            ["alpha"]
        );
        assert_eq!(second, ["beta-one", "beta-two"]);
    }

    #[tokio::test]
    async fn key_bound_space_name_fills_only_its_blank_registry_label() {
        let (_dir, ctx) = build_ctx();
        let caller = as_caller(&ctx, 1, "known-key-space");
        seed_space(&ctx, 1, "known-key-space", "");
        seed_space(&ctx, 1, "named-sibling", "named-sibling");

        let listed = handle_space_list(list_req(0), &caller)
            .await
            .expect("list caller spaces");
        let labels: Vec<_> = listed.spaces.into_iter().map(|space| space.space).collect();
        assert!(labels.iter().any(|label| label == "known-key-space"));
        assert!(labels.iter().any(|label| label == "named-sibling"));
        assert_eq!(labels.len(), 2);
    }

    /// A smaller explicit limit caps the page, while zero uses the default cap.
    #[tokio::test]
    async fn list_honors_small_limits_and_returns_small_namespaces_in_full() {
        let (_dir, ctx) = build_ctx();
        let ctx = as_caller(&ctx, 1, "one");
        for name in ["one", "two", "three"] {
            seed_space(&ctx, 1, name, name);
        }
        assert_eq!(
            handle_space_list(list_req(2), &ctx)
                .await
                .expect("limited list")
                .spaces
                .len(),
            2
        );
        assert_eq!(
            handle_space_list(list_req(0), &ctx)
                .await
                .expect("default list")
                .spaces
                .len(),
            3
        );
    }

    /// An untouched namespace has a valid empty listing rather than an operation error.
    #[tokio::test]
    async fn list_on_an_untouched_namespace_is_empty_not_an_error() {
        let (_dir, ctx) = build_ctx();
        let response = handle_space_list(list_req(0), &as_caller(&ctx, 2, "none"))
            .await
            .expect("untouched namespace listing");
        assert!(response.spaces.is_empty());
    }
}
