//! FORGET admission and previews against a published space generation.

use std::sync::Arc;

use redb::ReadableTable;

use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits::FULL;
use brain_ops::forget::handle_forget;
use brain_ops::handlers::txn::{begin_scoped, ScopedCommitClaim, TxnAuthority, TxnBufferOperation};
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, NativeSingleOperation, OpError, OpsContext, RequestCaller, TxnStore};
use brain_protocol::envelope::request::{ForgetMode, ForgetRequest, RequestBody, TxnBeginRequest};
use brain_protocol::envelope::response::{ForgetResponse, ResponseBody};

#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");

    pub fn seed_tombstone(fixture: &PublishedSpace, space: SpaceId, id: MemoryId, hard: bool) {
        use brain_metadata::tables::memory::flags;

        let db = redb::Database::open(fixture.entry(space).paths.records()).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut rows = txn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = rows.get_mut(id.to_be_bytes()).unwrap().unwrap();
            let mut value = row.value();
            value.set_flag(flags::ACTIVE, false);
            value.set_flag(flags::HARD_FORGOTTEN, hard);
            value.tombstoned_at_unix_nanos = Some(2);
            row.insert(&value).unwrap();
        }
        if hard {
            txn.open_table(TEXTS_TABLE)
                .unwrap()
                .remove(id.to_be_bytes())
                .unwrap();
        }
        txn.commit().unwrap();
    }
}

use published_space::{seed_tombstone, PublishedSpace};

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

struct Fixture {
    published: PublishedSpace,
    space: SpaceId,
}

impl Fixture {
    fn new() -> Self {
        let published = PublishedSpace::new(Arc::new(MockDispatcher), &["forget"]);
        let space = published.space("forget");
        Self { published, space }
    }

    fn seed(&self, text: &str) -> MemoryId {
        self.published.seed_memory(
            self.space,
            text,
            MemoryKind::Episodic,
            SessionId::from(42),
            &[0.0; VECTOR_DIM],
        )
    }

    fn caller(&self) -> RequestCaller {
        self.published
            .caller(self.space, FULL)
            .with_session_id([99; 16])
    }

    fn preview(&self, request: ([u8; 16], ForgetRequest)) -> (ForgetResponse, bool) {
        let forget_grace = self
            .published
            .context_for(self.space)
            .executor
            .stores
            .shared()
            .forget_grace();
        let (body, member) = NativeSingleOperation::prepare(
            &self.caller().with_operation_key(request.0),
            RequestBody::Forget(request.1),
        )
        .unwrap()
        .preview(self.published.read(self.space), 3, forget_grace)
        .unwrap()
        .into_parts();
        (forget_response(body), member.is_some())
    }

    fn transaction(&self, txn_id: [u8; 16]) -> (Arc<TxnStore>, TxnAuthority, OpsContext) {
        let caller = self.caller();
        let reader = self.published.read(self.space);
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
        let ctx = self
            .published
            .context()
            .clone()
            .with_txn_store(store.clone())
            .with_caller_connection_id(caller.connection_id)
            .with_transaction_authority(authority.clone())
            .with_transaction_space_reader(reader.clone())
            .unwrap();
        (store, authority, ctx)
    }

    async fn buffer(
        &self,
        ctx: &OpsContext,
        (key, request): ([u8; 16], ForgetRequest),
    ) -> ForgetResponse {
        let outcome = dispatch(
            RequestBody::Forget(request),
            self.caller().with_operation_key(key),
            ctx,
        )
        .await
        .unwrap();
        forget_response(single_body(outcome))
    }

    fn tombstoned_at(&self, id: MemoryId) -> Option<u64> {
        self.published
            .read(self.space)
            .with_scoped_snapshot(
                |error| panic!("could not read generation: {error}"),
                |txn, _| {
                    let table = txn
                        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
                        .unwrap();
                    let row = table.get(id.to_be_bytes()).unwrap().unwrap().value();
                    Ok::<_, std::convert::Infallible>(row.tombstoned_at_unix_nanos)
                },
            )
            .unwrap()
    }

    fn has_stored_text(&self, id: MemoryId) -> bool {
        self.published
            .read(self.space)
            .with_scoped_snapshot(
                |error| panic!("could not read generation: {error}"),
                |txn, _| {
                    let table = txn
                        .open_table(brain_metadata::tables::text::TEXTS_TABLE)
                        .unwrap();
                    let text = table.get(id.to_be_bytes()).unwrap();
                    Ok::<_, std::convert::Infallible>(text.is_some())
                },
            )
            .unwrap()
    }
}

fn forget_response(body: ResponseBody) -> ForgetResponse {
    let ResponseBody::Forget(response) = body else {
        panic!("expected FORGET response, got {body:?}");
    };
    response
}

fn request(
    id: MemoryId,
    tag: u8,
    mode: ForgetMode,
    txn_id: Option<[u8; 16]>,
) -> ([u8; 16], ForgetRequest) {
    (
        [tag; 16],
        ForgetRequest {
            memory_id: id.raw(),
            mode,
            txn_id,
            act_as: None,
        },
    )
}

#[test]
fn forget_previews_tombstone_for_live_memory() {
    let fix = Fixture::new();
    let id = fix.seed("forgetme");
    let (response, has_member) = fix.preview(request(id, 2, ForgetMode::Soft, None));
    assert_eq!(response.memory_id, id.raw());
    assert!(!response.was_already_forgotten);
    assert_eq!(response.edges_removed, 0);
    assert!(has_member);
}

#[test]
fn soft_forget_of_soft_tombstone_returns_flag_and_keeps_text() {
    let fix = Fixture::new();
    let id = fix.seed("twice");
    let live = fix.seed("first forget");
    seed_tombstone(&fix.published, fix.space, id, false);
    let (first, _) = fix.preview(request(live, 11, ForgetMode::Soft, None));
    assert!(!first.was_already_forgotten);
    let (response, has_member) = fix.preview(request(id, 12, ForgetMode::Soft, None));
    assert!(response.was_already_forgotten);
    assert_eq!(response.memory_id, id.raw());
    assert!(fix.has_stored_text(id));
    assert!(!has_member);
}

#[test]
fn hard_forget_of_soft_tombstone_previews_a_member() {
    let fix = Fixture::new();
    let id = fix.seed("erase after soft forget");
    seed_tombstone(&fix.published, fix.space, id, false);
    assert!(fix.has_stored_text(id));
    let (response, has_member) = fix.preview(request(id, 92, ForgetMode::Hard, None));
    assert!(!response.was_already_forgotten);
    assert!(has_member);
}

#[test]
fn hard_forget_of_hard_tombstone_previews_no_member() {
    let fix = Fixture::new();
    let id = fix.seed("forget twice");
    let live = fix.seed("first hard forget");
    seed_tombstone(&fix.published, fix.space, id, true);
    let (first, _) = fix.preview(request(live, 94, ForgetMode::Hard, None));
    assert!(!first.was_already_forgotten);
    let first_tombstone = fix.tombstoned_at(id);
    let (second, has_member) = fix.preview(request(id, 95, ForgetMode::Hard, None));
    assert!(second.was_already_forgotten);
    assert!(!has_member);
    assert_eq!(fix.tombstoned_at(id), first_tombstone);
}

#[test]
fn forget_handler_refuses_without_transaction_id() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let id = fix.seed("standalone belongs to the owner");
        let context = fix.published.context();
        assert!(matches!(
            handle_forget(request(id, 96, ForgetMode::Hard, None).1, [96; 16], context).await,
            Err(OpError::TxnNotFound)
        ));
        assert_eq!(fix.tombstoned_at(id), None);
        assert!(fix.has_stored_text(id));
    });
}

#[test]
fn forget_handler_refuses_without_exact_reader() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let id = fix.seed("must survive missing reader");
        let txn_id = [97; 16];
        let request = request(id, 97, ForgetMode::Hard, Some(txn_id));
        assert!(matches!(
            handle_forget(request.1.clone(), request.0, fix.published.context()).await,
            Err(OpError::TxnNotFound)
        ));

        let (store, authority, _) = fix.transaction(txn_id);
        let context = fix
            .published
            .context()
            .clone()
            .with_txn_store(store.clone())
            .with_caller_connection_id(authority.connection_id())
            .with_transaction_authority(authority.clone());
        assert!(matches!(
            handle_forget(request.1, request.0, &context).await,
            Err(OpError::TxnNotFound)
        ));
        store
            .with_scoped_buffer(txn_id, &authority, |buffer| {
                assert_eq!(buffer.ops_count(), 0);
                assert!(buffer.forgets.is_empty());
                assert!(buffer.tombstoned.is_empty());
                assert!(buffer.request_id_cache.is_empty());
                assert!(buffer.request_hashes.is_empty());
                Ok(())
            })
            .unwrap();
        assert_eq!(fix.tombstoned_at(id), None);
        assert!(fix.has_stored_text(id));
    });
}

#[test]
fn txn_hard_forget_of_soft_tombstone_buffers_one_member() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let id = fix.seed("erase at commit");
        seed_tombstone(&fix.published, fix.space, id, false);
        let txn_id = [98; 16];
        let (store, authority, ctx) = fix.transaction(txn_id);
        let soft = fix
            .buffer(&ctx, request(id, 100, ForgetMode::Soft, Some(txn_id)))
            .await;
        assert!(soft.was_already_forgotten);
        let hard = fix
            .buffer(&ctx, request(id, 101, ForgetMode::Hard, Some(txn_id)))
            .await;
        assert!(!hard.was_already_forgotten);
        assert!(fix.has_stored_text(id));
        let repeat = fix
            .buffer(&ctx, request(id, 102, ForgetMode::Hard, Some(txn_id)))
            .await;
        assert!(repeat.was_already_forgotten);
        let ScopedCommitClaim::Claimed { buffer, .. } =
            store.claim_scoped_for_commit(txn_id, &authority).unwrap()
        else {
            panic!("expected first commit claim");
        };
        let operations = buffer.ordered_operations().unwrap();
        assert_eq!(operations.len(), 1);
        assert!(matches!(operations[0], TxnBufferOperation::Forget(forget)
            if forget.memory_id == id && forget.mode == ForgetMode::Hard));
    })
}

#[test]
fn forget_counts_live_edges_in_direct_and_buffered_previews() {
    run_in_glommio(|| async {
        for transactional in [false, true] {
            let fix = Fixture::new();
            let id = fix.seed("memory to forget");
            let peer = fix.seed("memory to inspect");
            for (source, target, kind) in [
                (id, peer, brain_core::EdgeKind::Caused),
                (peer, id, brain_core::EdgeKind::References),
                (peer, id, brain_core::EdgeKind::Supports),
            ] {
                fix.published.seed_link(fix.space, source, target, kind);
            }
            if transactional {
                let txn_id = [116; 16];
                let (_, _, ctx) = fix.transaction(txn_id);
                let request = request(id, 117, ForgetMode::Soft, Some(txn_id));
                let first = fix.buffer(&ctx, request.clone()).await;
                assert!(!first.was_already_forgotten);
                assert_eq!(first.edges_removed, 3);
                let retry = fix.buffer(&ctx, request).await;
                assert_eq!(retry.edges_removed, first.edges_removed);
                assert!(fix
                    .published
                    .read(fix.space)
                    .memory_get(id)
                    .unwrap()
                    .unwrap()
                    .is_active());
            } else {
                let (first, has_member) = fix.preview(request(id, 117, ForgetMode::Soft, None));
                assert!(!first.was_already_forgotten);
                assert_eq!(first.edges_removed, 3);
                assert!(has_member);
            }
        }
    })
}
