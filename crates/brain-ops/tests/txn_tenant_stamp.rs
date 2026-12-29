#![cfg(target_os = "linux")]

use std::sync::Arc;

use brain_core::{EdgeKind, MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits::FULL;
use brain_ops::handlers::encode::ValidatedNativeEncode;
use brain_ops::handlers::txn::{begin_scoped, ScopedCommitClaim, TxnAuthority, TxnBufferOperation};
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, DispatchOutcome, OpError, RequestCaller, TxnStore};
use brain_protocol::envelope::request::{
    EdgeKindWire, EncodeRequest, LinkRequest, RequestBody, TxnBeginRequest, UnlinkRequest,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::WaitMode;

#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");
}

use published_space::PublishedSpace;

const CONN: [u8; 16] = [0xc1; 16];

struct MockDispatcher;

impl Dispatcher for MockDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            let mut v = [0.0f32; VECTOR_DIM];
            for (i, byte) in text.as_bytes().iter().enumerate() {
                v[i % VECTOR_DIM] += f32::from(*byte) / 255.0;
            }
            Ok(v)
        })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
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
        [0xAB; 16]
    }
}

struct Transaction {
    caller: RequestCaller,
    authority: TxnAuthority,
    store: Arc<TxnStore>,
    id: [u8; 16],
}

impl Transaction {
    fn begin(fixture: &PublishedSpace, space: SpaceId, id: [u8; 16]) -> Self {
        let caller = fixture.caller(space, FULL).with_session_id(CONN);
        let authority = TxnAuthority::new(
            fixture.read(space).identity(),
            fixture.namespace(),
            space,
            caller.space_string.clone(),
            caller.mention_subject(),
            caller.trust_tier(),
            caller.connection_id,
        )
        .unwrap();
        let store = Arc::new(TxnStore::new());
        begin_scoped(
            TxnBeginRequest {
                txn_id: id,
                timeout_seconds: 60,
                act_as: None,
            },
            authority.clone(),
            &store,
        )
        .unwrap();
        Self {
            caller,
            authority,
            store,
            id,
        }
    }

    async fn dispatch(
        &self,
        fixture: &PublishedSpace,
        (key, request): ([u8; 16], RequestBody),
    ) -> Result<DispatchOutcome, OpError> {
        let space = self.authority.space();
        let ctx = fixture
            .context_for(space)
            .clone()
            .with_txn_store(self.store.clone())
            .with_caller_connection_id(CONN)
            .with_transaction_authority(self.authority.clone())
            .with_transaction_space_reader(fixture.read(space).clone())?;
        dispatch(request, self.caller.clone().with_operation_key(key), &ctx).await
    }
}

#[test]
fn txn_buffered_memory_is_stamped_with_caller_namespace() {
    run_in_glommio(|| async {
        let embedder = Arc::new(MockDispatcher);
        let fixture = PublishedSpace::new(embedder.clone(), &["acme"]);
        let space = fixture.space("acme");
        let txn = Transaction::begin(&fixture, space, [7; 16]);
        let namespace = fixture.namespace();
        assert_ne!(namespace, NamespaceId::SYSTEM);

        let prepared = ValidatedNativeEncode::new(
            EncodeRequest {
                text: "the acme deployment shipped on friday".into(),
                session_id: 1,
                txn_id: Some(txn.id),
                source_context: None,
                act_as: None,
                wait: WaitMode::Ack,
                allow_duplicates: false,
            },
            &txn.caller.clone().with_operation_key([0x11; 16]),
            &fixture.context_for(space).planner_ctx,
        )
        .unwrap()
        .prepare(
            txn.authority.namespace(),
            txn.authority.identity(),
            embedder,
        )
        .unwrap();
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let vector = prepared
            .embed(brain_ops::WriteEmbedHedge::Off)
            .await
            .unwrap();
        let buffered = prepared
            .into_buffered_encode(memory_id, vector, 100)
            .unwrap();
        assert_eq!(
            txn.store
                .admit_scoped_encode(txn.id, &txn.authority, buffered)
                .unwrap(),
            memory_id
        );

        let ScopedCommitClaim::Claimed { buffer, authority } = txn
            .store
            .claim_scoped_for_commit(txn.id, &txn.authority)
            .unwrap()
        else {
            panic!("expected commit claim");
        };
        assert_eq!(authority.namespace(), namespace);
        let operations = buffer.ordered_operations().unwrap();
        let [TxnBufferOperation::Encode(encode)] = operations.as_slice() else {
            panic!("expected one buffered ENCODE");
        };
        assert_eq!(encode.metadata.namespace_id, namespace.raw());
        assert_ne!(encode.metadata.namespace_id, NamespaceId::SYSTEM.raw());
    });
}

#[test]
fn txn_link_and_unlink_stay_inside_the_owning_space() {
    run_in_glommio(|| async {
        let fixture = PublishedSpace::new(Arc::new(MockDispatcher), &["acme", "sibling"]);
        let space = fixture.space("acme");
        let sibling = fixture.space("sibling");
        let seed = |text| {
            fixture.seed_memory(
                space,
                text,
                MemoryKind::Episodic,
                SessionId::from(1),
                &[0.0; VECTOR_DIM],
            )
        };
        let source = seed("acme alpha");
        let target = seed("acme beta");
        let link = |txn_id, request_id| {
            (
                request_id,
                RequestBody::Link(LinkRequest {
                    source: source.raw(),
                    target: target.raw(),
                    kind: EdgeKindWire::Caused,
                    weight: 0.5,
                    txn_id: Some(txn_id),
                    act_as: None,
                }),
            )
        };
        let unlink = |txn_id, request_id| {
            (
                request_id,
                RequestBody::Unlink(UnlinkRequest {
                    source: source.raw(),
                    target: target.raw(),
                    kind: EdgeKindWire::Caused,
                    txn_id: Some(txn_id),
                    act_as: None,
                }),
            )
        };

        let owner = Transaction::begin(&fixture, space, [2; 16]);
        let linked = owner
            .dispatch(&fixture, link(owner.id, [0x21; 16]))
            .await
            .unwrap();
        let ResponseBody::Link(linked) = single_body(linked) else {
            panic!("expected LINK response");
        };
        assert!(!linked.already_existed);

        let foreign_link = Transaction::begin(&fixture, sibling, [3; 16]);
        let err = foreign_link
            .dispatch(&fixture, link(foreign_link.id, [0x31; 16]))
            .await
            .expect_err("foreign endpoints must read as absent");
        assert!(matches!(err, OpError::NotFound { .. }), "got {err:?}");

        let foreign_unlink = Transaction::begin(&fixture, sibling, [4; 16]);
        let foreign = foreign_unlink
            .dispatch(&fixture, unlink(foreign_unlink.id, [0x41; 16]))
            .await
            .unwrap();
        let ResponseBody::Unlink(foreign) = single_body(foreign) else {
            panic!("expected UNLINK response");
        };
        assert!(!foreign.removed);
        assert!(owner
            .store
            .with_scoped_buffer(owner.id, &owner.authority, |buffer| {
                Ok(buffer
                    .pending_edge(source, EdgeKind::Caused, target)
                    .is_some())
            })
            .unwrap());

        let own = owner
            .dispatch(&fixture, unlink(owner.id, [0x51; 16]))
            .await
            .unwrap();
        let ResponseBody::Unlink(own) = single_body(own) else {
            panic!("expected UNLINK response");
        };
        assert!(own.removed);
        assert!(owner
            .store
            .with_scoped_buffer(owner.id, &owner.authority, |buffer| {
                Ok(buffer.edge_is_unlinked(source, EdgeKind::Caused, target))
            })
            .unwrap());
    });
}
