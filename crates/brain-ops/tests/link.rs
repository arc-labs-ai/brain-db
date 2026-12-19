//! LINK and UNLINK admission against a published space generation.

#[allow(dead_code)]
#[path = "support/published_space.rs"]
mod published_space;

use std::{num::NonZeroU64, sync::Arc};

use brain_core::{EdgeKind, EdgeKindRef, MemoryId, MemoryKind, NodeRef, SessionId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::{
    api_keys::bits::FULL,
    tables::{
        edge::{edge_get, zero_disambiguator},
        memory::{flags, MEMORIES_TABLE},
    },
    SpacePlacements,
};
use brain_ops::{
    dispatch,
    handlers::txn::{begin_scoped, TxnAuthority, TxnStore},
    link::{handle_link, handle_unlink},
    test_support::run_in_glommio,
    ErrorCode, NativeSingleOperation, OpError, OpsContext, RequestCaller,
};
use brain_protocol::envelope::{
    request::{EdgeKindWire, LinkRequest, RequestBody, TxnBeginRequest, UnlinkRequest},
    response::{LinkResponse, ResponseBody, UnlinkResponse},
};
use brain_storage::SpaceGenerationPaths;
use published_space::PublishedSpace;
use redb::ReadableTable;

struct UnusedEmbedder;

impl Dispatcher for UnusedEmbedder {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        panic!("LINK and UNLINK do not embed")
    }

    fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        panic!("LINK and UNLINK do not embed")
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn fingerprint(&self) -> [u8; 16] {
        [0xAB; 16]
    }
}

struct Fixture {
    published: PublishedSpace,
    space: SpaceId,
    source: MemoryId,
    target: MemoryId,
}

impl Fixture {
    fn new() -> Self {
        let published = PublishedSpace::new(Arc::new(UnusedEmbedder), &["links"]);
        let space = published.space("links");
        let seed = |text| {
            published.seed_memory(
                space,
                text,
                MemoryKind::Episodic,
                SessionId(42),
                &[0.0; VECTOR_DIM],
            )
        };
        let source = seed("alpha");
        let target = seed("beta");
        Self {
            published,
            space,
            source,
            target,
        }
    }

    fn caller(&self) -> RequestCaller {
        self.published
            .caller(self.space, FULL)
            .with_session_id([1; 16])
    }

    fn link(&self, target: u128, kind: EdgeKindWire, weight: f32) -> LinkRequest {
        LinkRequest {
            source: self.source.raw(),
            target,
            kind,
            weight,
            txn_id: None,
            act_as: None,
        }
    }

    fn preview(&self, body: RequestBody) -> Result<ResponseBody, OpError> {
        let key = match body {
            RequestBody::Unlink(_) => [20; 16],
            _ => [10; 16],
        };
        let operation =
            NativeSingleOperation::prepare(&self.caller().with_operation_key(key), body)?;
        let forget_grace = self
            .published
            .context_for(self.space)
            .executor
            .stores
            .shared()
            .forget_grace();
        let (response, _) = operation
            .preview(self.published.read(self.space), 1, forget_grace)?
            .into_parts();
        Ok(response)
    }

    fn preview_link(&self, request: LinkRequest) -> LinkResponse {
        let ResponseBody::Link(response) = self.preview(RequestBody::Link(request)).unwrap() else {
            panic!("expected LINK response");
        };
        response
    }

    fn unlink(&self) -> UnlinkRequest {
        UnlinkRequest {
            source: self.source.raw(),
            target: self.target.raw(),
            kind: EdgeKindWire::Caused,
            txn_id: None,
            act_as: None,
        }
    }

    fn preview_unlink(&self) -> UnlinkResponse {
        let ResponseBody::Unlink(response) =
            self.preview(RequestBody::Unlink(self.unlink())).unwrap()
        else {
            panic!("expected UNLINK response");
        };
        response
    }

    fn seed_link(&self) {
        self.published
            .seed_link(self.space, self.source, self.target, EdgeKind::Caused);
    }

    fn tombstone_target(&self) {
        let executor = &self.published.context_for(self.space).executor;
        let catalog = executor.stores.catalog();
        let locator = catalog.lookup(self.published.namespace()).unwrap();
        let tenant = executor.tenant_store().unwrap();
        let placement = SpacePlacements::new(tenant.db(), locator.uuid(), NonZeroU64::MIN)
            .unwrap()
            .lookup(self.space)
            .unwrap()
            .unwrap();
        let paths = SpaceGenerationPaths::new(
            catalog.shard_root(),
            &locator,
            placement.intent().identity(),
        )
        .unwrap();
        let db = redb::Database::open(paths.records()).unwrap();
        let write = db.begin_write().unwrap();
        {
            let mut memories = write.open_table(MEMORIES_TABLE).unwrap();
            let mut row = memories
                .get_mut(self.target.to_be_bytes())
                .unwrap()
                .unwrap();
            let mut value = row.value();
            value.set_flag(flags::ACTIVE, false);
            assert!(value.is_tombstoned());
            row.insert(&value).unwrap();
        }
        write.commit().unwrap();
    }

    fn begin(&self, txn_id: [u8; 16]) -> OpsContext {
        let reader = self.published.read(self.space);
        let caller = self.caller();
        let authority = TxnAuthority::new(
            reader.identity(),
            self.published.namespace(),
            self.space,
            caller.space_string.clone(),
            caller.mention_subject(),
            caller.trust_tier(),
            caller.connection_id,
        )
        .unwrap();
        let store = Arc::new(TxnStore::default());
        begin_scoped(
            TxnBeginRequest {
                txn_id,
                timeout_seconds: 60,
                act_as: None,
            },
            authority.clone(),
            &store,
        )
        .unwrap();
        self.published
            .context_for(self.space)
            .clone()
            .with_txn_store(store)
            .with_transaction_authority(authority)
            .with_transaction_space_reader(reader.clone())
            .unwrap()
    }

    fn assert_no_link(&self) {
        self.published
            .read(self.space)
            .with_scoped_snapshot(
                |error| panic!("read link state: {error}"),
                |txn, _| {
                    assert!(edge_get(
                        txn,
                        NodeRef::Memory(self.source),
                        EdgeKindRef::Builtin(EdgeKind::Caused),
                        NodeRef::Memory(self.target),
                        zero_disambiguator(),
                    )
                    .unwrap()
                    .is_none());
                    let table = txn.open_table(MEMORIES_TABLE).unwrap();
                    for id in [self.source, self.target] {
                        let row = table.get(id.to_be_bytes()).unwrap().unwrap().value();
                        assert_eq!((row.edges_out_count, row.edges_in_count), (0, 0));
                    }
                    Ok::<_, ()>(())
                },
            )
            .unwrap();
    }
}

#[test]
fn link_previews_new_edge() {
    let fix = Fixture::new();
    let response = fix.preview_link(fix.link(fix.target.raw(), EdgeKindWire::Caused, 0.7));
    assert_eq!(response.source, fix.source.raw());
    assert_eq!(response.target, fix.target.raw());
    assert!(!response.already_existed);
    assert!((response.weight - 0.7).abs() < 1e-6);
}

#[test]
fn link_previews_overwrite_as_already_existed() {
    let fix = Fixture::new();
    fix.seed_link();
    let request = fix.link(fix.target.raw(), EdgeKindWire::Caused, 0.9);
    let response = fix.preview_link(request);
    assert!(response.already_existed);
    assert!((response.weight - 0.9).abs() < 1e-6);
}

#[test]
fn link_missing_target_returns_not_found() {
    let fix = Fixture::new();
    let phantom = 0xDEAD_BEEF_DEAD_BEEF_0000_0000_0000_0000;
    let err = fix
        .preview(RequestBody::Link(fix.link(
            phantom,
            EdgeKindWire::Caused,
            0.5,
        )))
        .unwrap_err();
    assert!(matches!(err, OpError::NotFound { .. }));
    assert_eq!(err.error_code(), ErrorCode::MemoryNotFound);
}

#[test]
fn link_to_forgotten_memory_refused_direct() {
    let fix = Fixture::new();
    fix.tombstone_target();
    let err = fix
        .preview(RequestBody::Link(fix.link(
            fix.target.raw(),
            EdgeKindWire::Caused,
            0.5,
        )))
        .unwrap_err();
    assert_eq!(err.error_code(), ErrorCode::InvalidRequest);
    assert!(err.to_string().contains("endpoint is forgotten"));
    fix.assert_no_link();
}

#[test]
fn link_to_forgotten_memory_refused_in_txn() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        fix.tombstone_target();
        let txn_id = [5; 16];
        let ctx = fix.begin(txn_id);
        let mut request = fix.link(fix.target.raw(), EdgeKindWire::Caused, 0.5);
        request.txn_id = Some(txn_id);
        let err = dispatch(
            RequestBody::Link(request),
            fix.caller().with_operation_key([10; 16]),
            &ctx,
        )
        .await
        .unwrap_err();
        assert_eq!(err.error_code(), ErrorCode::InvalidRequest);
        assert!(err.to_string().contains("endpoint is forgotten"));
        fix.assert_no_link();
    });
}

#[test]
fn link_to_other_tenants_memory_returns_not_found() {
    let fix = Fixture::new();
    let foreign_namespace = fix.published.namespace().raw() + 1;
    let target = MemoryId::pack(foreign_namespace, fix.target.slot(), fix.target.version()).raw();
    let err = fix
        .preview(RequestBody::Link(fix.link(
            target,
            EdgeKindWire::Caused,
            0.5,
        )))
        .unwrap_err();
    assert_eq!(err.error_code(), ErrorCode::MemoryNotFound);
    assert!(matches!(
        err,
        OpError::NotFound { what: "memory", detail }
            if detail == format!("LINK target memory {target} not found")
    ));
}

#[test]
fn link_invalid_weight_returns_invalid_request() {
    let fix = Fixture::new();
    let err = fix
        .preview(RequestBody::Link(fix.link(
            fix.target.raw(),
            EdgeKindWire::Caused,
            1.5,
        )))
        .unwrap_err();
    assert_eq!(err.error_code(), ErrorCode::InvalidRequest);
}

#[test]
fn link_contradicts_allows_negative_weight() {
    let fix = Fixture::new();
    let response = fix.preview_link(fix.link(fix.target.raw(), EdgeKindWire::Contradicts, -0.7));
    assert!((response.weight + 0.7).abs() < 1e-6);
}

#[test]
fn unlink_previews_removal_of_existing_edge() {
    let fix = Fixture::new();
    fix.seed_link();
    assert!(fix.preview_unlink().removed);
}

#[test]
fn unlink_non_existent_edge_returns_false_not_error() {
    let fix = Fixture::new();
    assert!(!fix.preview_unlink().removed);
}

#[test]
fn transaction_link_and_unlink_require_an_exact_reader() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn_id = [6; 16];
        let connection_id = [7; 16];
        let caller = fix.caller();
        let authority = TxnAuthority::new(
            fix.published.read(fix.space).identity(),
            fix.published.namespace(),
            fix.space,
            caller.space_string.clone(),
            caller.mention_subject(),
            caller.trust_tier(),
            connection_id,
        )
        .unwrap();
        let store = Arc::new(TxnStore::default());
        begin_scoped(
            TxnBeginRequest {
                txn_id,
                timeout_seconds: 60,
                act_as: None,
            },
            authority.clone(),
            &store,
        )
        .unwrap();
        let ctx = fix
            .published
            .context_for(fix.space)
            .clone()
            .with_txn_store(store)
            .with_caller_connection_id(connection_id)
            .with_transaction_authority(authority);

        let mut link = fix.link(fix.target.raw(), EdgeKindWire::Caused, 0.5);
        link.txn_id = Some(txn_id);
        let mut unlink = fix.unlink();
        unlink.txn_id = Some(txn_id);

        let link_error = handle_link(link, [10; 16], &ctx).await.unwrap_err();
        let unlink_error = handle_unlink(unlink, [20; 16], &ctx).await.unwrap_err();
        assert_eq!(link_error.error_code(), ErrorCode::TxnNotFound);
        assert_eq!(unlink_error.error_code(), ErrorCode::TxnNotFound);
        assert_eq!(
            ctx.with_transaction_buffer(txn_id, |buf| Ok(buf.ops_count()))
                .unwrap(),
            0
        );
        fix.assert_no_link();
    });
}

#[test]
fn transaction_link_and_unlink_require_a_transaction_id() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn_id = [6; 16];
        let ctx = fix.begin(txn_id);
        let link = fix.link(fix.target.raw(), EdgeKindWire::Caused, 0.5);

        let link_error = handle_link(link, [10; 16], &ctx).await.unwrap_err();
        let unlink_error = handle_unlink(fix.unlink(), [20; 16], &ctx)
            .await
            .unwrap_err();
        assert_eq!(link_error.error_code(), ErrorCode::TxnNotFound);
        assert_eq!(unlink_error.error_code(), ErrorCode::TxnNotFound);
        assert_eq!(
            ctx.with_transaction_buffer(txn_id, |buf| Ok(buf.ops_count()))
                .unwrap(),
            0
        );
        fix.assert_no_link();
    });
}

#[test]
fn exact_transaction_link_and_unlink_replay_the_original_preview() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn_id = [6; 16];
        let ctx = fix.begin(txn_id);
        let mut link = fix.link(fix.target.raw(), EdgeKindWire::Caused, 0.5);
        link.txn_id = Some(txn_id);
        let mut unlink = fix.unlink();
        unlink.txn_id = Some(txn_id);

        let first_link = handle_link(link.clone(), [10; 16], &ctx).await.unwrap();
        let replayed_link = handle_link(link, [10; 16], &ctx).await.unwrap();
        assert!(!first_link.already_existed);
        assert!(!replayed_link.already_existed);
        assert_eq!(
            replayed_link.created_at_unix_nanos,
            first_link.created_at_unix_nanos
        );

        assert!(
            handle_unlink(unlink.clone(), [20; 16], &ctx)
                .await
                .unwrap()
                .removed
        );
        assert!(handle_unlink(unlink, [20; 16], &ctx).await.unwrap().removed);
        assert_eq!(
            ctx.with_transaction_buffer(txn_id, |buf| Ok(buf.ops_count()))
                .unwrap(),
            2
        );
        fix.assert_no_link();
    });
}
