//! SPACE_LIST reads one page of the effective caller's namespace catalog.

use brain_protocol::envelope::request::SpaceListRequest;
use brain_protocol::envelope::response::{SpaceListResponse, SpaceView};
use brain_protocol::SPACE_LIST_MAX_LIMIT;

use crate::context::OpsContext;
use crate::error::OpError;
use crate::handlers::list_page::{page_limit, space_cursor, SpaceFilter};

/// One page of the caller's namespace's spaces, in space id order; with
/// `spaces`, only the named ones.
///
/// # Errors
/// `InvalidField` naming `limit` outside `1..=SPACE_LIST_MAX_LIMIT`,
/// naming a `cursor` that is not a space list cursor, or naming `spaces`
/// that [`SpaceFilter::parse`] refuses; `Internal` when the registry cannot
/// be read.
pub async fn handle_space_list(
    req: SpaceListRequest,
    ctx: &OpsContext,
) -> Result<SpaceListResponse, OpError> {
    let limit = page_limit(req.limit, SPACE_LIST_MAX_LIMIT)?;
    let after = space_cursor(&req.cursor)?.map(<[u8; 16]>::from);
    let filter = SpaceFilter::parse(req.spaces)?;
    let ns = ctx.executor.caller_namespace;
    let rtxn = ctx
        .executor
        .tenant_store()?
        .read_txn()
        .map_err(|e| OpError::Internal(format!("space_list read: {e}")))?;
    let (rows, next) = brain_metadata::space_list(&rtxn, ns.raw(), after, limit)
        .map_err(|e| OpError::Internal(format!("space_list: {e}")))?
        .into_parts();
    let bound_space_id: [u8; 16] = ctx.executor.caller_space.into();
    let bound_space_name = ctx.executor.caller_space_string.clone();
    let spaces = rows
        .into_iter()
        .map(|mut e| {
            let space = if e.meta.space_string.is_empty() && e.space_id == bound_space_id {
                bound_space_name.clone()
            } else {
                std::mem::take(&mut e.meta.space_string)
            };
            (space, e.meta)
        })
        .filter(|(space, _)| filter.as_ref().is_none_or(|filter| filter.contains(space)))
        .map(|(space, meta)| SpaceView {
            space,
            created_at_unix_nanos: meta.created_at_unix_nanos,
            last_active_unix_nanos: meta.last_active_unix_nanos,
            memory_count: meta.memory_count,
            session_count: meta.session_count,
        })
        .collect();
    Ok(SpaceListResponse {
        spaces,
        next_cursor: next.map(Vec::from).unwrap_or_default(),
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
        let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default()).expect("hnsw");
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
            cursor: Vec::new(),
            spaces: Vec::new(),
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
        let first = handle_space_list(list_req(SPACE_LIST_MAX_LIMIT), &as_caller(&ctx, 1, "alpha"))
            .await
            .expect("list namespace 1");
        let mut second: Vec<_> = handle_space_list(
            list_req(SPACE_LIST_MAX_LIMIT),
            &as_caller(&ctx, 2, "ignored"),
        )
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

        let listed = handle_space_list(list_req(SPACE_LIST_MAX_LIMIT), &caller)
            .await
            .expect("list caller spaces");
        let labels: Vec<_> = listed.spaces.into_iter().map(|space| space.space).collect();
        assert!(labels.iter().any(|label| label == "known-key-space"));
        assert!(labels.iter().any(|label| label == "named-sibling"));
        assert_eq!(labels.len(), 2);
    }

    /// A small limit pages the namespace, each page resuming after the last
    /// space of the one before; a limit outside `1..=max` and a cursor that
    /// is not a space id are refused.
    #[tokio::test]
    async fn list_pages_a_namespace_and_refuses_a_bad_limit_or_cursor() {
        let (_dir, ctx) = build_ctx();
        let ctx = as_caller(&ctx, 1, "one");
        for name in ["one", "two", "three"] {
            seed_space(&ctx, 1, name, name);
        }
        let first = handle_space_list(list_req(2), &ctx)
            .await
            .expect("first page");
        assert_eq!(first.spaces.len(), 2);
        assert_eq!(first.next_cursor.len(), 16);
        let mut request = list_req(2);
        request.cursor = first.next_cursor;
        let second = handle_space_list(request, &ctx).await.expect("second page");
        assert_eq!(second.spaces.len(), 1);
        assert!(second.next_cursor.is_empty());
        let mut names: Vec<_> = first
            .spaces
            .into_iter()
            .chain(second.spaces)
            .map(|row| row.space)
            .collect();
        names.sort();
        assert_eq!(names, ["one", "three", "two"]);

        for limit in [0, SPACE_LIST_MAX_LIMIT + 1] {
            let refused = handle_space_list(list_req(limit), &ctx).await.unwrap_err();
            assert!(
                matches!(refused, OpError::InvalidField { ref field, .. } if field == "limit"),
                "{refused:?}"
            );
        }
        let mut request = list_req(2);
        request.cursor = vec![0; 16];
        let refused = handle_space_list(request, &ctx).await.unwrap_err();
        assert!(
            matches!(refused, OpError::InvalidField { ref field, .. } if field == "cursor"),
            "{refused:?}"
        );
    }

    /// `spaces` keeps only the named spaces of the caller's namespace; a
    /// name of no space, or of another namespace's space, is absent.
    #[tokio::test]
    async fn list_with_spaces_keeps_only_the_named_spaces() {
        let (_dir, ctx) = build_ctx();
        let caller = as_caller(&ctx, 1, "one");
        for name in ["one", "two", "three"] {
            seed_space(&ctx, 1, name, name);
        }
        seed_space(&ctx, 2, "foreign", "foreign");
        let mut request = list_req(SPACE_LIST_MAX_LIMIT);
        request.spaces = ["three", "one", "missing", "foreign"]
            .map(String::from)
            .to_vec();
        let mut names: Vec<_> = handle_space_list(request, &caller)
            .await
            .expect("filtered page")
            .spaces
            .into_iter()
            .map(|row| row.space)
            .collect();
        names.sort();
        assert_eq!(names, ["one", "three"]);

        let mut request = list_req(SPACE_LIST_MAX_LIMIT);
        request.spaces = ["one", "one"].map(String::from).to_vec();
        let refused = handle_space_list(request, &caller).await.unwrap_err();
        assert!(
            matches!(refused, OpError::InvalidField { ref field, .. } if field == "spaces"),
            "{refused:?}"
        );
    }

    /// An untouched namespace has a valid empty listing rather than an operation error.
    #[tokio::test]
    async fn list_on_an_untouched_namespace_is_empty_not_an_error() {
        let (_dir, ctx) = build_ctx();
        let response =
            handle_space_list(list_req(SPACE_LIST_MAX_LIMIT), &as_caller(&ctx, 2, "none"))
                .await
                .expect("untouched namespace listing");
        assert!(response.spaces.is_empty());
    }
}
