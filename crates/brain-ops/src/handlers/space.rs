//! SPACE_CREATE / SPACE_LIST / SPACE_DELETE handlers.
//!
//! Scoped to the caller's effective `(namespace, space)` — the dispatch layer
//! has already resolved `act_as` into `ctx.executor.caller_space` /
//! `caller_namespace`, so these handlers never trust client-supplied scope.
//! CREATE/DELETE ride the single `submit(Write)` path (WAL-before-ack, CRC,
//! idempotency-by-RequestId inherited); LIST is a read.

use brain_metadata::registry::keys::keystore_names;
use brain_planner::executor::writer::WriteRefusal;
use brain_protocol::envelope::request::{SpaceCreateRequest, SpaceDeleteRequest, SpaceListRequest};
use brain_protocol::envelope::response::{
    SpaceCreateResponse, SpaceDeleteResponse, SpaceListResponse, SpaceView,
};

use crate::context::OpsContext;
use crate::error::OpError;
use crate::handlers::writer_handle::real_writer_handle;
use crate::write::{Phase, PhaseAck, Write, WriteId};

use super::limits::{check_byte_len, SPACE_LIST_MAX_LIMIT, SPACE_METADATA_MAX_BYTES};
use super::registry_cascade::writer_err;

pub async fn handle_space_create(
    req: SpaceCreateRequest,
    ctx: &OpsContext,
) -> Result<SpaceCreateResponse, OpError> {
    if let Some(metadata) = &req.metadata {
        check_byte_len("metadata", metadata.len(), SPACE_METADATA_MAX_BYTES)?;
    }

    let ns = ctx.executor.caller_namespace;
    let space = ctx.executor.caller_space;
    let store = ctx.executor.tenant_store()?;
    let (key_namespace, key_space) = keystore_names(ctx.executor.caller_scope());
    if store
        .space_keys()
        .space_key_retired(&key_namespace, &key_space)
        .map_err(|error| OpError::NamespaceStorageUnavailable {
            detail: format!("space create key retirement check: {error}"),
        })?
    {
        return Err(OpError::Refused(WriteRefusal::StateConflict(
            "space name was deleted and cannot be re-created".into(),
        )));
    }

    let now = crate::clock::now_unix_nanos();

    let phase = Phase::SpaceCreate {
        created_at_unix_nanos: now,
        space_string: ctx.executor.caller_space_string.clone(),
        metadata: req.metadata,
    };
    let write = build_write(&req.request_id, ctx, phase, b"space_create");
    let writer = real_writer_handle(ctx)?;
    let ack = writer.submit(write).await.map_err(writer_err)?;
    let PhaseAck::SpaceCreated { created } = ack.single_phase() else {
        return Err(OpError::Internal(
            "space create returned an unexpected acknowledgement".into(),
        ));
    };

    // A create answers with the registry's own row, so callers read persisted timestamps and counts.
    let rtxn = store
        .read_txn()
        .map_err(|e| OpError::Internal(format!("space_create read: {e}")))?;
    let meta = brain_metadata::space_get(&rtxn, ns.raw(), space.into())
        .map_err(|e| OpError::Internal(format!("space_get: {e}")))?
        .ok_or_else(|| {
            OpError::Refused(WriteRefusal::StateConflict(
                "space was deleted after this request was first applied".into(),
            ))
        })?;

    Ok(SpaceCreateResponse {
        space: meta.space_string,
        created: *created,
        created_at_unix_nanos: meta.created_at_unix_nanos,
        last_active_unix_nanos: meta.last_active_unix_nanos,
        memory_count: meta.memory_count,
        session_count: meta.session_count,
    })
}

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

pub async fn handle_space_delete(
    req: SpaceDeleteRequest,
    ctx: &OpsContext,
) -> Result<SpaceDeleteResponse, OpError> {
    let now = crate::clock::now_unix_nanos();
    // The registry row is torn down below, so capture the human string
    // from the caller's selector for the echo before it's gone.
    let space_string = ctx.executor.caller_space_string.clone();

    let phase = Phase::SpaceDelete { at_unix_nanos: now };
    let write = build_write(&req.request_id, ctx, phase, b"space_delete");
    let writer = real_writer_handle(ctx)?;
    let ack = writer.submit(write).await.map_err(writer_err)?;
    let (existed, memories_forgotten) = match ack.single_phase() {
        PhaseAck::SpaceDeleted {
            existed,
            memories_purged,
        } => (*existed, *memories_purged),
        _ => {
            return Err(OpError::Internal(
                "space delete returned an unexpected acknowledgement".into(),
            ))
        }
    };

    if existed {
        if let Some(dispatcher) = ctx.memory_text_dispatcher.as_ref() {
            let (ack_tx, ack_rx) = flume::bounded(1);
            dispatcher
                .dispatch(crate::index::text_indexer::MemoryTextOp::PurgeSpace {
                    namespace: ctx.executor.caller_namespace,
                    space: ctx.executor.caller_space,
                    ack: ack_tx,
                })
                .await;
            if ack_rx.recv_async().await.is_err() {
                tracing::warn!(target: "brain_ops::space", "memory text indexer closed during space purge");
            }
        }
        if let Some(dispatcher) = ctx.statement_text_dispatcher.as_ref() {
            let (ack_tx, ack_rx) = flume::bounded(1);
            dispatcher
                .dispatch(crate::index::text_indexer::StatementTextOp::PurgeSpace {
                    namespace: ctx.executor.caller_namespace,
                    space: ctx.executor.caller_space,
                    ack: ack_tx,
                })
                .await;
            if ack_rx.recv_async().await.is_err() {
                tracing::warn!(target: "brain_ops::space", "statement text indexer closed during space purge");
            }
        }
    }

    Ok(SpaceDeleteResponse {
        space: space_string,
        existed,
        memories_forgotten,
    })
}

/// Build a single-phase registry write stamped with the caller's scope +
/// namespace + an idempotency hash over `(domain, request_id, space)`.
fn build_write(request_id: &[u8; 16], ctx: &OpsContext, phase: Phase, domain: &[u8]) -> Write {
    let space = ctx.executor.caller_space;
    let write_id = WriteId::from_request(brain_core::RequestId::from(*request_id), space);
    let mut h = blake3::Hasher::new();
    h.update(domain);
    h.update(request_id);
    h.update(&<[u8; 16]>::from(space));
    let hash: [u8; 32] = *h.finalize().as_bytes();
    Write::single(write_id, space, phase)
        .with_namespace(ctx.executor.caller_namespace)
        .with_request_hash(hash)
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
    use brain_embed::{Dispatcher, VECTOR_DIM};
    use brain_index::{IndexParams, SharedHnsw};
    use brain_metadata::tables::memory::{
        flags, space_timeline_key, MemoryMetadata, MEMORIES_BY_SPACE_TIMELINE_TABLE, MEMORIES_TABLE,
    };
    use brain_metadata::tables::session::{
        session_range_bounds, session_scope_range_bounds, SESSIONS_TABLE, SESSION_BY_SCOPE_TABLE,
    };
    use brain_metadata::tables::space::{space_key, SPACES_TABLE};
    use brain_metadata::MetadataDb;
    use brain_planner::SharedMetadataDb;
    use futures_lite::future::poll_once;
    use redb::ReadableTable;
    use std::sync::Arc;
    use std::time::Duration;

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
    fn build_ctx() -> (tempfile::TempDir, OpsContext, SharedMetadataDb) {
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
        (dir, ctx, metadata)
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

    fn create_req() -> SpaceCreateRequest {
        SpaceCreateRequest {
            metadata: None,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }
    }

    fn delete_req() -> SpaceDeleteRequest {
        SpaceDeleteRequest {
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }
    }

    fn list_req(limit: u32) -> SpaceListRequest {
        SpaceListRequest {
            limit,
            act_as: None,
        }
    }

    /// Read `namespace`'s own store, which is where a space registry row
    /// lands. The shard store holds the namespace registry and nothing a
    /// tenant owns, so asserting against it finds no row however the write
    /// went.
    fn space_row_present(ctx: &OpsContext, namespace: u32, space: [u8; 16]) -> bool {
        let store = tenant_store_of(ctx, namespace);
        let rtxn = store.read_txn().expect("read txn");
        let table = match rtxn.open_table(SPACES_TABLE) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return false,
            Err(error) => panic!("open spaces table: {error}"),
        };
        let hit = table
            .get(&space_key(namespace, space))
            .expect("get space row");
        hit.is_some()
    }

    /// Whether `space` still holds live key material in `namespace`'s own
    /// store.
    ///
    /// A space whose key is destroyed computes no name tag and unwraps no
    /// subject key, so a surviving registry row on its own does not mean the
    /// space survived.
    fn space_key_live(ctx: &OpsContext, namespace: u32, space: [u8; 16]) -> bool {
        let (ns, sp) = brain_metadata::registry::keys::keystore_names(
            brain_metadata::tables::scope::RowScope::from_bytes(namespace, space),
        );
        tenant_store_of(ctx, namespace)
            .space_keys()
            .holds_space_key(&ns, &sp)
    }

    fn session_row_count(ctx: &OpsContext, namespace: u32, space: [u8; 16]) -> usize {
        let store = tenant_store_of(ctx, namespace);
        let rtxn = store.read_txn().expect("read txn");
        let table = match rtxn.open_table(SESSIONS_TABLE) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return 0,
            Err(error) => panic!("open sessions table: {error}"),
        };
        let (start, end) = session_range_bounds(namespace, space);
        table.range(start..=end).expect("range sessions").count()
    }

    fn session_scope_row_count(ctx: &OpsContext, namespace: u32, space: [u8; 16]) -> usize {
        let store = tenant_store_of(ctx, namespace);
        let rtxn = store.read_txn().expect("read txn");
        let table = match rtxn.open_table(SESSION_BY_SCOPE_TABLE) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return 0,
            Err(error) => panic!("open session scope table: {error}"),
        };
        let (start, end) = session_scope_range_bounds(namespace, space);
        table
            .range(start..=end)
            .expect("range session scope")
            .count()
    }

    fn tenant_store_of(ctx: &OpsContext, namespace: u32) -> SharedMetadataDb {
        crate::test_support::tenant_store_for(ctx, brain_core::NamespaceId::from(namespace))
    }

    fn space_id(namespace: u32, space_string: &str) -> [u8; 16] {
        brain_core::SpaceId::derive_from_string(&format!("ns{namespace}"), space_string).into()
    }

    /// A second provision reports the existing row and preserves its original timestamp.
    #[tokio::test]
    async fn create_then_create_again_reports_the_second_as_existing() {
        let (_dir, ctx, _metadata) = build_ctx();
        let ctx = as_caller(&ctx, 1, "alpha");
        let first = handle_space_create(create_req(), &ctx)
            .await
            .expect("first create");
        let second = handle_space_create(create_req(), &ctx)
            .await
            .expect("second create");
        assert!(first.created);
        assert_eq!(first.space, "alpha");
        assert!(!second.created);
        assert_eq!(second.created_at_unix_nanos, first.created_at_unix_nanos);
    }

    /// A successful create reports the timestamps, display string, and counts persisted in its registry row.
    #[tokio::test]
    async fn create_echoes_the_registrys_own_row() {
        let (_dir, ctx, _metadata) = build_ctx();
        let ctx = as_caller(&ctx, 1, "alpha");
        let response = handle_space_create(create_req(), &ctx)
            .await
            .expect("create");
        let store = tenant_store_of(&ctx, 1);
        let rtxn = store.read_txn().expect("read txn");
        let row = brain_metadata::space_get(&rtxn, 1, space_id(1, "alpha"))
            .expect("space get")
            .expect("space row");
        assert_eq!(row.space_string, response.space);
        assert_eq!(row.created_at_unix_nanos, response.created_at_unix_nanos);
        assert_eq!(row.memory_count, response.memory_count);
        assert_eq!(row.session_count, response.session_count);
    }

    /// Listing returns only spaces owned by the caller's namespace.
    #[tokio::test]
    async fn list_enumerates_only_the_callers_namespace() {
        let (_dir, ctx, _metadata) = build_ctx();
        handle_space_create(create_req(), &as_caller(&ctx, 1, "alpha"))
            .await
            .expect("create alpha");
        for name in ["beta-one", "beta-two"] {
            handle_space_create(create_req(), &as_caller(&ctx, 2, name))
                .await
                .expect("create beta space");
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
        let (_dir, ctx, _metadata) = build_ctx();
        let caller = as_caller(&ctx, 1, "known-key-space");
        handle_space_create(create_req(), &caller)
            .await
            .expect("create key-bound space");
        handle_space_create(create_req(), &as_caller(&ctx, 1, "named-sibling"))
            .await
            .expect("create sibling space");

        let store = tenant_store_of(&ctx, 1);
        let wtxn = store.write_txn().expect("space metadata txn");
        let mut spaces = wtxn.open_table(SPACES_TABLE).expect("spaces table");
        let mut row = spaces
            .get_mut(&space_key(1, space_id(1, "known-key-space")))
            .expect("key-bound row")
            .expect("key-bound space exists");
        let mut metadata = row.value();
        metadata.space_string.clear();
        row.insert(&metadata).expect("clear stored display label");
        drop(row);
        drop(spaces);
        wtxn.commit().expect("commit blank display label");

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
        let (_dir, ctx, _metadata) = build_ctx();
        let ctx = as_caller(&ctx, 1, "one");
        for name in ["one", "two", "three"] {
            handle_space_create(create_req(), &as_caller(&ctx, 1, name))
                .await
                .expect("create");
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
        let (_dir, ctx, _metadata) = build_ctx();
        let response = handle_space_list(list_req(0), &as_caller(&ctx, 99, "none"))
            .await
            .expect("untouched namespace listing");
        assert!(response.spaces.is_empty());
    }

    /// Deleting a selector that names no space reports absence and leaves the
    /// caller's own space whole — its registry row AND the key every subject
    /// in it unwraps under.
    ///
    /// Every selector string derives a well-formed space id, so an unknown
    /// space is indistinguishable from a real one until the registry is read.
    /// The delete erases nothing and destroys nothing; the caller's own space
    /// still serves reads and writes afterwards.
    #[tokio::test]
    async fn deleting_an_unknown_space_leaves_the_callers_own_space_key_intact() {
        let (_dir, ctx, _metadata) = build_ctx();
        handle_space_create(create_req(), &as_caller(&ctx, 1, "live"))
            .await
            .expect("create live");
        assert!(space_row_present(&ctx, 1, space_id(1, "live")));
        assert!(space_key_live(&ctx, 1, space_id(1, "live")));

        let response = handle_space_delete(delete_req(), &as_caller(&ctx, 1, "never-provisioned"))
            .await
            .expect("delete unknown");

        assert!(!response.existed);
        assert_eq!(response.memories_forgotten, 0);
        assert_eq!(response.space, "never-provisioned");
        assert!(space_row_present(&ctx, 1, space_id(1, "live")));
        assert!(
            space_key_live(&ctx, 1, space_id(1, "live")),
            "naming a space that does not exist destroyed the caller's own space key",
        );
    }

    /// Deleting a space removes its registry row and every session record and scope index row.
    #[tokio::test]
    async fn delete_removes_the_registry_row_and_every_session_row_under_the_scope() {
        let (_dir, ctx, _metadata) = build_ctx();
        let ctx = as_caller(&ctx, 1, "doomed");
        handle_space_create(create_req(), &ctx)
            .await
            .expect("create");
        {
            let store = tenant_store_of(&ctx, 1);
            let wtxn = store.write_txn().expect("write txn");
            brain_metadata::session_create(
                &wtxn,
                &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                1,
                space_id(1, "doomed"),
                1,
                10,
                None,
            )
            .expect("session 1");
            brain_metadata::session_create(
                &wtxn,
                &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                1,
                space_id(1, "doomed"),
                2,
                20,
                None,
            )
            .expect("session 2");
            wtxn.commit().expect("commit sessions");
        }
        assert!(space_row_present(&ctx, 1, space_id(1, "doomed")));
        assert_eq!(session_row_count(&ctx, 1, space_id(1, "doomed")), 2);
        assert_eq!(session_scope_row_count(&ctx, 1, space_id(1, "doomed")), 2);
        let response = handle_space_delete(delete_req(), &ctx)
            .await
            .expect("delete");
        assert!(response.existed);
        assert!(!space_row_present(&ctx, 1, space_id(1, "doomed")));
        assert_eq!(session_row_count(&ctx, 1, space_id(1, "doomed")), 0);
        assert_eq!(session_scope_row_count(&ctx, 1, space_id(1, "doomed")), 0);
    }

    /// Deleting one space leaves a sibling's registry and session indexes untouched.
    #[tokio::test]
    async fn delete_leaves_a_sibling_spaces_rows_untouched() {
        let (_dir, ctx, _metadata) = build_ctx();
        for name in ["doomed", "keeper"] {
            handle_space_create(create_req(), &as_caller(&ctx, 1, name))
                .await
                .expect("create");
            let store = tenant_store_of(&ctx, 1);
            let wtxn = store.write_txn().expect("write txn");
            brain_metadata::session_create(
                &wtxn,
                &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                1,
                space_id(1, name),
                1,
                10,
                None,
            )
            .expect("session");
            wtxn.commit().expect("commit session");
        }
        handle_space_delete(delete_req(), &as_caller(&ctx, 1, "doomed"))
            .await
            .expect("delete doomed");
        assert!(space_row_present(&ctx, 1, space_id(1, "keeper")));
        assert_eq!(session_row_count(&ctx, 1, space_id(1, "keeper")), 1);
        assert_eq!(session_scope_row_count(&ctx, 1, space_id(1, "keeper")), 1);
    }

    /// A delete erases the space's typed-graph rows, not only its registry
    /// row: an entity and a statement written directly, with no memory to
    /// cascade from, are gone.
    #[tokio::test]
    async fn delete_erases_the_spaces_graph_rows_not_only_its_registry() {
        use brain_core::{
            Entity, EntityId, EntityType, EvidenceRef, ExtractorId, SessionId, Statement,
            StatementId, StatementKind, StatementObject, StatementValue, SubjectRef,
        };
        use brain_metadata::entity::ops::normalize_name;
        use brain_metadata::schema::predicate::predicate_intern;
        use brain_metadata::statement::crud::statement_create;
        use brain_metadata::tables::entity::ENTITIES_TABLE;
        use brain_metadata::tables::scope::{DeclScope, RowScope};
        use brain_metadata::tables::statement::STATEMENTS_TABLE;

        let (_dir, ctx, _metadata) = build_ctx();
        let ctx = as_caller(&ctx, 1, "doomed");
        handle_space_create(create_req(), &ctx)
            .await
            .expect("create");

        let space = space_id(1, "doomed");
        let scope = RowScope::from_bytes(1, space);
        let entity = EntityId::new();
        let statement = StatementId::new();
        {
            let store = tenant_store_of(&ctx, 1);
            let wtxn = store.write_txn().expect("write txn");
            brain_metadata::namespace::namespace_intern_or_get(&wtxn, "ns1", 1)
                .expect("intern namespace");
            let row = Entity::new_active(
                entity,
                EntityType::PERSON_ID,
                "Ada Lovelace".into(),
                normalize_name("Ada Lovelace"),
                1,
            );
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                scope,
                &row,
                Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                SessionId::DEFAULT,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .expect("entity put");
            let predicate = predicate_intern(
                &wtxn,
                DeclScope::space("ns1", space),
                "admires",
                Some(StatementKind::Fact),
                2,
                1,
                "",
                false,
                1,
            )
            .expect("predicate");
            let fact = Statement::new_root(
                statement,
                StatementKind::Fact,
                SubjectRef::Entity(entity),
                predicate,
                StatementObject::Value(StatementValue::Text("the engine".into())),
                brain_core::Polarity::Affirmed,
                brain_core::TrustTier::Asserted,
                brain_core::WriterChannel::first_party(1),
                0.9,
                EvidenceRef::default(),
                ExtractorId::from(0),
                1,
                1,
            );
            statement_create(&wtxn, scope, SessionId::DEFAULT, &fact, 1).expect("statement");
            wtxn.commit().expect("commit seed");
        }

        assert!(
            handle_space_delete(delete_req(), &ctx)
                .await
                .expect("delete")
                .existed
        );

        let store = tenant_store_of(&ctx, 1);
        let rtxn = store.read_txn().expect("read txn");
        assert!(
            rtxn.open_table(ENTITIES_TABLE)
                .expect("entities")
                .get(&entity.to_bytes())
                .expect("get entity")
                .is_none(),
            "a directly-created entity survived the space erase"
        );
        assert!(
            rtxn.open_table(STATEMENTS_TABLE)
                .expect("statements")
                .get(&statement.to_bytes())
                .expect("get statement")
                .is_none(),
            "a directly-created statement survived the space erase"
        );
    }

    fn seed_purge_memories(store: &MetadataDb, space: [u8; 16]) -> [MemoryId; 3] {
        let ids = [500, 501, 502].map(|slot| MemoryId::pack(1, slot, 1));
        let wtxn = store.write_txn().expect("write txn");
        let aids = store.aids().expect("aid cache");
        let aid_txn = aids.write_txn().expect("write aids");
        for (index, &id) in ids.iter().enumerate() {
            let row = MemoryMetadata::new_active(
                id,
                NamespaceId::from(1),
                SpaceId::from(space),
                SessionId::DEFAULT,
                500 + index as u64,
                1,
                None,
                brain_core::TrustTier::Observed,
                MemoryKind::Episodic,
                [0xAB; 16],
                0.5,
                4,
                1,
            );
            wtxn.open_table(MEMORIES_TABLE)
                .expect("memories")
                .insert(&id.to_be_bytes(), &row)
                .expect("memory row");
            wtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
                .expect("timeline")
                .insert(
                    space_timeline_key(1, space, 1, 0, id.to_be_bytes()).as_slice(),
                    &(),
                )
                .expect("timeline row");
            brain_metadata::hype_vector_put(&aid_txn, id, 0, &[0.5; VECTOR_DIM])
                .expect("question vector");
        }
        aid_txn.commit().expect("commit aids");
        wtxn.commit().expect("commit memories");
        ids
    }

    fn purge_memory_present(store: &MetadataDb, id: MemoryId) -> bool {
        store
            .read_txn()
            .expect("read txn")
            .open_table(MEMORIES_TABLE)
            .expect("memories")
            .get(id.to_be_bytes())
            .expect("memory row")
            .is_some()
    }

    #[tokio::test]
    async fn delete_reports_the_memory_count_the_erase_removed() {
        let (_dir, ctx, _metadata) = build_ctx();
        let ctx = as_caller(&ctx, 1, "doomed");
        handle_space_create(create_req(), &ctx)
            .await
            .expect("create");
        let space = space_id(1, "doomed");
        let ids = seed_purge_memories(&tenant_store_of(&ctx, 1), space);

        let response = handle_space_delete(delete_req(), &ctx)
            .await
            .expect("delete");
        assert!(response.existed);
        assert_eq!(response.memories_forgotten, ids.len() as u64);
    }

    #[tokio::test]
    async fn delete_waits_for_held_hype_admission_before_any_apply() {
        let (_dir, ctx, _metadata) = build_ctx();
        let ctx = as_caller(&ctx, 1, "doomed");
        handle_space_create(create_req(), &ctx)
            .await
            .expect("create");
        let space = space_id(1, "doomed");
        let store = tenant_store_of(&ctx, 1);
        let ids = seed_purge_memories(&store, space);
        let aids = store.aids().expect("aid cache");

        let writer = real_writer_handle(&ctx).expect("writer");
        let fence = writer.hype_cleanup().restore_fence().await;
        let mut delete = std::pin::pin!(handle_space_delete(delete_req(), &ctx));
        assert!(poll_once(delete.as_mut()).await.is_none());
        assert!(space_row_present(&ctx, 1, space));
        assert!(space_key_live(&ctx, 1, space));
        for id in ids {
            assert!(purge_memory_present(&store, id));
            assert!(brain_metadata::hype_has_vectors(&aids.read_txn().unwrap(), id).unwrap());
        }

        drop(fence);
        let response = tokio::time::timeout(Duration::from_secs(5), delete)
            .await
            .expect("purge finishes")
            .expect("delete");
        assert!(response.existed);
        assert!(!space_row_present(&ctx, 1, space));
        assert!(!space_key_live(&ctx, 1, space));
        for id in ids {
            assert!(!purge_memory_present(&store, id));
            assert!(!brain_metadata::hype_has_vectors(&aids.read_txn().unwrap(), id).unwrap());
        }
    }

    #[tokio::test]
    async fn delete_reports_aid_storage_failure_without_acknowledging_purge() {
        use brain_metadata::aids::tables::HYPE_QUESTION_VECTORS_TABLE;
        use brain_planner::{ExecError, WriterError};

        let (_dir, ctx, _metadata) = build_ctx();
        let ctx = as_caller(&ctx, 1, "doomed");
        handle_space_create(create_req(), &ctx)
            .await
            .expect("create");
        let space = space_id(1, "doomed");
        let store = tenant_store_of(&ctx, 1);
        let ids = seed_purge_memories(&store, space);
        let aids = store.aids().expect("aid cache");
        let wtxn = aids.write_txn().expect("write aids");
        let inner = wtxn.inner();
        assert!(inner.delete_table(HYPE_QUESTION_VECTORS_TABLE).unwrap());
        let incompatible = redb::TableDefinition::<[u8; 16], [u8; 1]>::new("hype_question_vectors");
        inner
            .open_table(incompatible)
            .unwrap()
            .insert(&[0; 16], &[0])
            .unwrap();
        wtxn.commit().expect("commit incompatible aid schema");

        let error = handle_space_delete(delete_req(), &ctx)
            .await
            .expect_err("purge fails");
        assert!(matches!(
            error,
            OpError::ExecError(ExecError::WriterFailed(WriterError::Internal(message)))
                if message.contains("space_delete") && message.contains("hype vectors")
        ));
        assert!(space_row_present(&ctx, 1, space));
        assert!(!space_key_live(&ctx, 1, space));
        for id in ids {
            assert!(purge_memory_present(&store, id));
        }
    }

    #[tokio::test]
    async fn delete_allows_queued_frame_reclaim_to_pass_while_restore_holds_admission() {
        use crate::handlers::restore::{handle_admin_restore, AdminRestoreOutcome};
        use redb::ReadableTable;

        let (_dir, ctx, _metadata) = build_ctx();
        let ctx = as_caller(&ctx, 1, "doomed");
        handle_space_create(create_req(), &ctx)
            .await
            .expect("create");
        let space = space_id(1, "doomed");
        let store = tenant_store_of(&ctx, 1);
        let [id, ..] = seed_purge_memories(&store, space);
        let wtxn = store.write_txn().expect("write txn");
        {
            let mut table = wtxn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = table.get(id.to_be_bytes()).unwrap().unwrap().value();
            row.flags &= !flags::ACTIVE;
            row.tombstoned_at_unix_nanos = Some(10);
            table.insert(id.to_be_bytes(), row).unwrap();
        }
        wtxn.commit().expect("commit tombstone");

        let writer = real_writer_handle(&ctx).expect("writer");
        let namespace = NamespaceId::from(1);
        let space = SpaceId::from(space);
        let initial_pass = writer.frame_reclaim_pass(namespace, space).await;
        let mut restore = std::pin::pin!(handle_admin_restore(&ctx, id, "ns1", 100, 20));
        assert!(poll_once(restore.as_mut()).await.is_none());
        drop(initial_pass);

        let mut delete = std::pin::pin!(handle_space_delete(delete_req(), &ctx));
        assert!(poll_once(delete.as_mut()).await.is_none());
        let mut reclaim = std::pin::pin!(writer.frame_reclaim_pass(namespace, space));
        let pass = poll_once(reclaim.as_mut())
            .await
            .expect("purge must wait for admission before taking the frame gate");
        let mut queued_reclaim = std::pin::pin!(writer.frame_reclaim_pass(namespace, space));
        assert!(poll_once(queued_reclaim.as_mut()).await.is_none());
        assert!(poll_once(restore.as_mut()).await.is_none());
        assert!(poll_once(delete.as_mut()).await.is_none());
        drop(pass);
        let queued_pass = poll_once(queued_reclaim.as_mut())
            .await
            .expect("queued frame reclaim gets the gate before RESTORE");
        assert!(poll_once(restore.as_mut()).await.is_none());
        drop(queued_pass);

        tokio::time::timeout(Duration::from_secs(5), async {
            assert_eq!(
                restore.await.expect("restore"),
                AdminRestoreOutcome::Restored
            );
            assert!(delete.await.expect("delete").existed);
        })
        .await
        .expect("restore and purge finish after frame reclaim");
    }

    /// Repeating a delete reports that the already-removed space is absent.
    #[tokio::test]
    async fn delete_of_an_already_deleted_space_reports_it_as_absent() {
        let (_dir, ctx, _metadata) = build_ctx();
        let ctx = as_caller(&ctx, 1, "doomed");
        assert!(
            handle_space_create(create_req(), &ctx)
                .await
                .expect("create")
                .created
        );
        assert!(
            handle_space_delete(delete_req(), &ctx)
                .await
                .expect("first delete")
                .existed
        );
        assert!(
            !handle_space_delete(delete_req(), &ctx)
                .await
                .expect("second delete")
                .existed
        );
    }
}
