#![cfg(target_os = "linux")]

use std::sync::Arc;

use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits::STANDARD_SPACE;
use brain_ops::handlers::encode::ValidatedNativeEncode;
use brain_ops::handlers::txn::{
    begin_scoped, ScopedCommitClaim, TxnAuthority, TxnBufferOperation, TxnFinalCommit,
};
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, RequestCaller, TxnStore};
use brain_protocol::envelope::request::{
    EncodeRequest, ForgetMode, ForgetRequest, RequestBody, TxnBeginRequest,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{ActAs, WaitMode};

#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");
}

use published_space::{PublishedSpace, NAMESPACE_NAME};

const CONN: [u8; 16] = [0x5a; 16];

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

fn authority(fixture: &PublishedSpace, space: SpaceId, caller: &RequestCaller) -> TxnAuthority {
    TxnAuthority::new(
        fixture.read(space).identity(),
        fixture.namespace(),
        space,
        caller.space_string.clone(),
        caller.mention_subject(),
        caller.trust_tier(),
        caller.connection_id,
    )
    .unwrap()
}

fn begin(store: &TxnStore, txn_id: [u8; 16], authority: TxnAuthority) {
    begin_scoped(
        TxnBeginRequest {
            txn_id,
            timeout_seconds: 60,
            act_as: Some(ActAs {
                namespace: NAMESPACE_NAME.into(),
                space: "delegated".into(),
                subject: String::new(),
                grant: STANDARD_SPACE,
            }),
        },
        authority,
        store,
    )
    .unwrap();
}

#[test]
fn delegated_forget_is_claimed_and_replayed_under_begin_scope() {
    run_in_glommio(|| async {
        let fixture = PublishedSpace::new(Arc::new(MockDispatcher), &["delegated", "gateway"]);
        let space = fixture.space("delegated");
        let gateway = fixture.space("gateway");
        let caller = fixture
            .caller(space, STANDARD_SPACE)
            .with_session_id(CONN)
            .with_operation_key([0x0f; 16]);
        let connection = fixture
            .caller(gateway, STANDARD_SPACE)
            .with_session_id(CONN);
        let memory_id = fixture.seed_memory(
            space,
            "Acme memory with HyPE question vectors",
            MemoryKind::Episodic,
            SessionId::from(1),
            &[1.0; VECTOR_DIM],
        );
        let store = Arc::new(TxnStore::new());
        let txn_id = [0x08; 16];
        let delegated = authority(&fixture, space, &caller);
        begin(&store, txn_id, delegated.clone());

        let ctx = fixture
            .context_for(space)
            .clone()
            .with_txn_store(store.clone())
            .with_caller_connection_id(CONN)
            .with_transaction_authority(delegated.clone())
            .with_transaction_space_reader(fixture.read(space).clone())
            .unwrap();
        let outcome = dispatch(
            RequestBody::Forget(ForgetRequest {
                memory_id: memory_id.raw(),
                mode: ForgetMode::Soft,
                txn_id: Some(txn_id),
                act_as: None,
            }),
            caller,
            &ctx,
        )
        .await
        .unwrap();
        let ResponseBody::Forget(forgotten) = single_body(outcome) else {
            panic!("expected FORGET response");
        };
        assert_eq!(forgotten.memory_id, memory_id.raw());
        assert!(!forgotten.was_already_forgotten);
        assert!(fixture
            .read(space)
            .memory_get(memory_id)
            .unwrap()
            .unwrap()
            .is_active());

        let pinned = store
            .scoped_authority_for_connection(txn_id, connection.connection_id)
            .unwrap();
        assert_eq!(pinned, delegated);
        let ScopedCommitClaim::Claimed { buffer, authority } =
            store.claim_scoped_for_commit(txn_id, &pinned).unwrap()
        else {
            panic!("expected commit claim");
        };
        assert_eq!(authority, delegated);
        let operations = buffer.ordered_operations().unwrap();
        assert_eq!(operations.len(), 1);
        assert!(matches!(
            operations.as_slice(),
            [TxnBufferOperation::Forget(_)]
        ));
        let final_commit = TxnFinalCommit {
            operations_applied: 1,
            committed_at_unix_nanos: 100,
        };
        store
            .mark_scoped_committed(txn_id, &authority, final_commit)
            .unwrap();
        let ScopedCommitClaim::Replay(replayed) =
            store.claim_scoped_for_commit(txn_id, &pinned).unwrap()
        else {
            panic!("expected commit replay");
        };
        assert_eq!(replayed.txn_id, txn_id);
        assert_eq!(replayed.operations_applied, final_commit.operations_applied);
        assert_eq!(
            replayed.committed_at_unix_nanos,
            final_commit.committed_at_unix_nanos
        );
    });
}

#[test]
fn txn_begun_with_act_as_buffers_encode_under_delegated_identity() {
    run_in_glommio(|| async {
        let embedder = Arc::new(MockDispatcher);
        let fixture = PublishedSpace::new(embedder.clone(), &["delegated", "gateway"]);
        let space = fixture.space("delegated");
        let gateway = fixture.space("gateway");
        let caller = fixture
            .caller(space, STANDARD_SPACE)
            .with_session_id(CONN)
            .with_operation_key([0x0e; 16]);
        let connection = RequestCaller::from_scope(
            gateway,
            [0; 16],
            [0x52; 16],
            "gateway".into(),
            STANDARD_SPACE,
        )
        .with_session_id(CONN);
        let txn_id = [7; 16];
        let store = TxnStore::new();
        let delegated = authority(&fixture, space, &caller);
        begin(&store, txn_id, delegated.clone());

        let pinned = store
            .scoped_authority_for_connection(txn_id, connection.connection_id)
            .unwrap();
        assert_eq!(pinned, delegated);
        let context = fixture.context_for(space);
        let prepared = ValidatedNativeEncode::new(
            EncodeRequest {
                text: "the acme deployment shipped on friday".into(),
                session_id: 1,
                txn_id: Some(txn_id),
                source_context: None,
                act_as: None,
                wait: WaitMode::Ack,
                allow_duplicates: false,
            },
            &caller,
            &context.planner_ctx,
        )
        .unwrap()
        .prepare(pinned.namespace(), pinned.identity(), embedder)
        .unwrap();
        let memory_id = MemoryId::pack(fixture.namespace().raw(), 1, 1);
        let vector = prepared
            .embed(brain_ops::WriteEmbedHedge::Off)
            .await
            .unwrap();
        let buffered = prepared
            .into_buffered_encode(memory_id, vector, 100)
            .unwrap();
        assert_eq!(
            store
                .admit_scoped_encode(txn_id, &pinned, buffered)
                .unwrap(),
            memory_id
        );

        let ScopedCommitClaim::Claimed { buffer, authority } =
            store.claim_scoped_for_commit(txn_id, &pinned).unwrap()
        else {
            panic!("expected commit claim");
        };
        assert_eq!(authority, delegated);
        let operations = buffer.ordered_operations().unwrap();
        let [TxnBufferOperation::Encode(encode)] = operations.as_slice() else {
            panic!("expected one buffered ENCODE");
        };
        assert_eq!(encode.metadata.namespace_id, fixture.namespace().raw());
        assert_eq!(encode.metadata.space_id_bytes, *space.0.as_bytes());
        assert_ne!(encode.metadata.space_id_bytes, *gateway.0.as_bytes());
    });
}
