//! What a delegated write does for an end user who has been erased.
//!
//! A subject's rows are sealed under that subject's own data key, and erasure
//! destroys the key: the rows are unreadable forever, backups included. The
//! key tree therefore refuses to wrap a second key into an erased subject's
//! slot — an erased subject is never re-created in its own slot — and this
//! file asserts what that refusal looks like from the dispatch path a hosted
//! gateway drives.
//!
//! Two outcomes, and the difference between them is the whole point:
//!
//! - A subject's **first** delegated write mints that subject's data key.
//!   Nothing provisions it ahead of time: the first seal is the first moment
//!   the key tree hears of the end user.
//! - A delegated write naming an **erased** subject is refused. It does not
//!   mint a second key, and it does not fall back to the delegating
//!   credential: either would hand the erased end user a second life, with
//!   rows nobody asked for and an erasure receipt that no longer describes
//!   what is stored.
//!
//! And one row an erasure must NOT reach: a memory in the namespace's
//! reserved knowledge space. Its content is true for the whole tenant, so it
//! names no subject whoever wrote it and seals under the space-level payload
//! key, which only a space purge destroys.

#![cfg(target_os = "linux")]

use std::sync::Arc;

use brain_core::{SpaceId, SubjectId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::api_keys::bits;
use brain_metadata::registry::keys::InMemorySpaceKeys;
use brain_metadata::tables::entity_mention::{
    MintingFixtureKeys, SubjectDataKeys as _, FIXTURE_SUBJECT,
};
use brain_metadata::MetadataDb;
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, OpsContext, RealWriterHandle, RequestCaller};
use brain_planner::executor::context::{
    NamespaceKeyError, NamespaceKeySources, NamespaceKeys, NamespaceStores,
};
use brain_planner::{ExecutorContext, SharedMetadataDb, WriterHandle};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{EntityCreateRequest, EntityCreateResponse};

/// `Person`, seeded by `MetadataDb::open`.
const PERSON_TYPE_ID: u32 = 1;
const NAMESPACE: &str = "acme";

struct NopDispatcher;

impl Dispatcher for NopDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}

/// Hands every namespace ONE entity key source, so the test keeps a handle on
/// the same key tree the write path seals through and can erase a subject in
/// it. `FixtureKeySources` builds a fresh pair per namespace, which a
/// destruction would never reach.
#[derive(Debug)]
struct SharedEntityKeys(Arc<MintingFixtureKeys>);

impl NamespaceKeySources for SharedEntityKeys {
    fn key_sources(
        &self,
        _namespace: &brain_storage::NamespacePaths,
    ) -> Result<NamespaceKeys, NamespaceKeyError> {
        Ok(NamespaceKeys {
            entity: Arc::clone(&self.0) as Arc<dyn brain_metadata::EntityKeys + Send + Sync>,
            space: Arc::new(InMemorySpaceKeys::new()),
        })
    }
}

struct Fixture {
    _dir: tempfile::TempDir,
    ctx: OpsContext,
    keys: Arc<MintingFixtureKeys>,
    metadata: SharedMetadataDb,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let metadata: SharedMetadataDb =
        Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
    let keys = Arc::new(MintingFixtureKeys::new());
    let stores = NamespaceStores::new(metadata.clone(), dir.path().to_path_buf())
        .with_key_sources(Arc::new(SharedEntityKeys(Arc::clone(&keys))));
    let writer = Arc::new(RealWriterHandle::new(stores.clone(), hnsw_writer));
    let mut executor = ExecutorContext::new(
        Arc::new(NopDispatcher) as Arc<dyn Dispatcher>,
        shared,
        metadata.clone(),
        writer as Arc<dyn WriterHandle>,
    );
    executor.stores = stores;
    let ctx = brain_ops::test_support::ops_context_for_tests(executor, dir.path());
    Fixture {
        _dir: dir,
        ctx,
        keys,
        metadata,
    }
}

/// The service principal a hosted gateway authenticates, acting for one end
/// user. Delegated, so its trust tier is `Observed` and its rows belong to the
/// subject rather than to the credential.
fn gateway_for(subject: SubjectId) -> RequestCaller {
    RequestCaller::from_scope(
        SpaceId::derive_from_string(NAMESPACE, "gateway"),
        [0x6A; 16],
        FIXTURE_SUBJECT.to_bytes(),
        NAMESPACE.into(),
        bits::delegated_permissions(bits::ALL, bits::STANDARD_SPACE),
    )
    .with_space_string("gateway".into())
    .delegated(Some(subject))
}

fn end_user(name: &str) -> SubjectId {
    SubjectId::derive_from_string(
        NAMESPACE,
        SpaceId::derive_from_string(NAMESPACE, "gateway"),
        name,
    )
    .expect("a printable-ASCII subject")
}

async fn create_entity(
    ctx: &OpsContext,
    caller: RequestCaller,
    rid: u8,
    name: &str,
) -> Result<EntityCreateResponse, brain_ops::OpError> {
    let outcome = dispatch(
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: PERSON_TYPE_ID,
            canonical_name: name.to_string(),
            aliases: Vec::new(),
            attributes_blob: Vec::new(),
            session_id: 0,
            request_id: [rid; 16],
            act_as: None,
        }),
        caller,
        ctx,
    )
    .await?;
    match single_body(outcome) {
        ResponseBody::EntityCreate(r) => Ok(r),
        other => panic!("expected an EntityCreate response, got {other:?}"),
    }
}

/// The same service principal, writing into the space its `space_id` names.
fn gateway_in(space: [u8; 16], subject: SubjectId) -> RequestCaller {
    RequestCaller::from_scope(
        SpaceId::from(space),
        [0x6A; 16],
        FIXTURE_SUBJECT.to_bytes(),
        NAMESPACE.into(),
        bits::delegated_permissions(bits::ALL, bits::STANDARD_SPACE),
    )
    .delegated(Some(subject))
}

async fn encode(ctx: &OpsContext, caller: RequestCaller, rid: u8, text: &str) -> u128 {
    use brain_protocol::envelope::request::EncodeRequest;
    use brain_protocol::envelope::response::EncodeResponse;
    let outcome = dispatch(
        RequestBody::Encode(EncodeRequest {
            text: text.into(),
            session_id: 0,
            request_id: [rid; 16],
            txn_id: None,
            occurred_at_unix_nanos: None,
            act_as: None,
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: true,
        }),
        caller,
        ctx,
    )
    .await
    .expect("encode dispatch");
    match single_body(outcome) {
        ResponseBody::Encode(EncodeResponse { memory_id, .. }) => memory_id,
        other => panic!("expected an Encode response, got {other:?}"),
    }
}

/// The subject column a stored memory carries, and whether its text opens.
///
/// `Err` is the refusal a destroyed key produces — a read that returns less
/// is not the same answer as a read that refuses, so the two are kept apart.
fn stored_memory(
    fix: &Fixture,
    namespace: brain_core::NamespaceId,
    id: u128,
) -> (Option<SubjectId>, Result<Option<String>, String>) {
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    let store = brain_ops::test_support::tenant_store_for(&fix.ctx, namespace);
    let rtxn = store.read_txn().expect("read txn");
    let row = rtxn
        .open_table(MEMORIES_TABLE)
        .expect("open MEMORIES_TABLE")
        .get(&brain_core::MemoryId::from_raw(id).to_be_bytes())
        .expect("MEMORIES_TABLE get")
        .map(|g| g.value())
        .expect("the encoded memory must have a row");
    let scope = brain_metadata::RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
    let text = brain_metadata::TextReader::open(&rtxn, store.subject_keys(), scope)
        .expect("open texts")
        .get_string_of_row(&row)
        .map_err(|e| e.to_string());
    (row.subject(), text)
}

/// AN ERASURE DOES NOT REACH THE KNOWLEDGE SPACE.
///
/// A memory in the namespace's reserved knowledge space states what is true
/// for the whole tenant, so it carries no contributing end user whoever wrote
/// it: its subject column is empty and its text seals under the space-level
/// payload key. The same end user's memory in an ordinary space names that
/// end user and dies with their key.
///
/// Both rows here are written by ONE credential acting for ONE end user, so
/// the only thing that can separate their fates is the space the write landed
/// in.
#[test]
fn erasing_an_end_user_leaves_their_knowledge_space_memory_readable() {
    run_in_glommio(|| async {
        let fix = fixture();
        let namespace = {
            let wtxn = fix.metadata.write_txn().expect("write txn");
            let id = brain_metadata::namespace::namespace_intern_or_get(&wtxn, NAMESPACE, 0)
                .expect("intern namespace");
            wtxn.commit().expect("commit");
            id
        };
        let knowledge = brain_metadata::knowledge_space(namespace.raw());
        let priya = end_user("priya");

        let private = encode(
            &fix.ctx,
            gateway_for(priya),
            1,
            "priya's own note about her calendar",
        )
        .await;
        let tenant_wide = encode(
            &fix.ctx,
            gateway_in(knowledge, priya),
            2,
            "the deployment runs in frankfurt",
        )
        .await;

        // The subject column is the whole mechanism: it decides which key
        // seals the payload, and therefore which erasure can reach it.
        let (private_subject, private_text) = stored_memory(&fix, namespace, private);
        let (tenant_subject, tenant_text) = stored_memory(&fix, namespace, tenant_wide);
        assert_eq!(
            private_subject,
            Some(priya),
            "an ordinary-space write names the end user it was made for"
        );
        assert_eq!(
            tenant_subject, None,
            "a knowledge-space write names no subject, whoever wrote it"
        );
        assert_eq!(
            private_text.expect("readable before the erasure"),
            Some("priya's own note about her calendar".into())
        );
        assert_eq!(
            tenant_text.expect("readable before the erasure"),
            Some("the deployment runs in frankfurt".into())
        );

        assert!(fix.keys.destroy_subject(priya), "erasure destroys the key");
        assert!(!fix.keys.holds_subject(priya));

        let (_, private_after) = stored_memory(&fix, namespace, private);
        let (_, tenant_after) = stored_memory(&fix, namespace, tenant_wide);
        assert!(
            private_after.is_err(),
            "the erased end user's own memory must refuse rather than return its text: {:?}",
            private_after,
        );
        assert_eq!(
            tenant_after.expect(
                "a tenant-level fact must survive one end user's erasure, or the knowledge \
                 space guarantees nothing"
            ),
            Some("the deployment runs in frankfurt".into()),
        );
    })
}

/// A subject's first delegated write mints that subject's data key.
///
/// Nothing provisions it in advance — the gateway never announces an end user
/// — so the first seal is where the key tree hears of one. Without this a
/// hosted tenant has no per-subject key at all, and therefore nothing an
/// erasure could destroy.
#[test]
fn a_delegated_writes_first_mention_mints_the_subjects_data_key() {
    run_in_glommio(|| async {
        let fix = fixture();
        let priya = end_user("priya");
        assert!(
            !fix.keys.holds_subject(priya),
            "no key before the end user's first write"
        );

        create_entity(&fix.ctx, gateway_for(priya), 1, "Priya Patel")
            .await
            .expect("a delegated write naming a subject must land");

        assert!(
            fix.keys.holds_subject(priya),
            "the first seal minted the end user's own data key, which is what an erasure \
             destroys"
        );
        assert!(
            !fix.keys.holds_subject(end_user("other")),
            "and only that end user's: a mint is per subject, not per connection"
        );
    })
}

/// A delegated write naming an erased subject is refused.
///
/// The erasure destroyed that subject's data key and published a receipt
/// saying the rows are gone. Minting a second key would make the receipt a
/// lie, and filing the write under the delegating credential instead would
/// put the erased end user's content back under an identity no erasure
/// reaches. So the write fails and nothing is stored.
#[test]
fn a_delegated_write_naming_an_erased_subject_is_refused_not_resurrected() {
    run_in_glommio(|| async {
        let fix = fixture();
        let priya = end_user("priya");
        create_entity(&fix.ctx, gateway_for(priya), 2, "Priya Patel")
            .await
            .expect("the first write lands");

        assert!(fix.keys.destroy_subject(priya), "erasure destroys the key");
        assert!(!fix.keys.holds_subject(priya));

        let err = create_entity(&fix.ctx, gateway_for(priya), 3, "Priya P")
            .await
            .expect_err("a write for an erased end user must be refused");
        assert!(
            err.to_string().contains("key") || err.to_string().contains("subject"),
            "the refusal must name the missing key rather than reading as an ordinary write \
             failure: {err}"
        );
        assert!(
            !fix.keys.holds_subject(priya),
            "and no second key was minted: an erased subject is never re-created in its own slot"
        );

        // Another end user is untouched: an erasure is one subject's, and the
        // service principal carrying it is still writing for everyone else.
        let sam = end_user("sam");
        create_entity(&fix.ctx, gateway_for(sam), 4, "Sam Okafor")
            .await
            .expect("a second end user's write still lands");
        assert!(fix.keys.holds_subject(sam));
    })
}
