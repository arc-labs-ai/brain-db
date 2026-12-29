use std::sync::Arc;

use brain_core::SpaceId;
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::llm_credential::{LlmCredentialAccess, ShardNamespaceDirectory};
use brain_metadata::MetadataDb;
use brain_ops::{dispatch, OpError, OpsContext, RequestCaller};
use brain_planner::SharedMetadataDb;
use brain_protocol::{
    LlmCredentialPutRequest, LlmCredentialVerifyRequest, RequestBody, ResponseBody,
};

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

pub const NS: &str = "acme";
pub const KEY: &str = "sk-test-not-a-real-key";

pub fn build_ctx() -> (tempfile::TempDir, OpsContext, SharedMetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let metadata: SharedMetadataDb =
        Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default()).unwrap();
    let executor = brain_ops::test_support::keyed_executor_for_tests(
        Arc::new(NopDispatcher) as Arc<dyn Dispatcher>,
        shared,
        hnsw_writer,
        metadata.clone(),
        dir.path(),
    );

    // Each namespace's credentials land in that namespace's own directory
    // under the shard root, named through the shard's registry.
    let ring = brain_crypto::load_or_create(dir.path()).expect("sealing key");
    let credentials = Arc::new(LlmCredentialAccess::new(
        Arc::new(ring),
        Arc::new(ShardNamespaceDirectory::new(
            metadata.clone(),
            executor.stores.catalog().clone(),
        )),
    ));

    let ctx = brain_ops::test_support::ops_context_for_tests(executor, dir.path())
        .with_llm_credentials(Some(credentials));
    (dir, ctx, metadata)
}

/// Intern a namespace so the dispatcher's fail-closed namespace gate resolves
/// it, mirroring what key minting does.
pub fn intern(ctx: &OpsContext, metadata: &SharedMetadataDb, name: &str) {
    let wtxn = metadata.write_txn().unwrap();
    let id = brain_metadata::namespace::namespace_intern_or_get(&wtxn, name, 0).unwrap();
    wtxn.commit().unwrap();
    ctx.executor.stores.catalog().admit(id, name).unwrap();
}

/// A caller bound to `namespace`, holding `permissions`, over a connection
/// whose transport protects its contents.
pub fn caller(namespace: &str, permissions: u32) -> RequestCaller {
    RequestCaller::from_scope(
        SpaceId::derive_from_string(namespace, "default"),
        [0u8; 16],
        brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
        namespace.into(),
        permissions,
    )
    .with_confidential_transport()
}

/// A registration naming its own dialect, label and endpoint.
pub fn put_with(kind: &str, provider: &str, base_url: &str, api_key: &str) -> RequestBody {
    RequestBody::LlmCredentialPut(LlmCredentialPutRequest {
        kind: kind.into(),
        provider: provider.into(),
        base_url: base_url.into(),
        model: "gpt-4.1-mini".into(),
        api_key: Some(api_key.into()),
        act_as: None,
    })
}

pub fn verify_body() -> RequestBody {
    RequestBody::LlmCredentialVerify(LlmCredentialVerifyRequest { act_as: None })
}

pub async fn send(
    ctx: &OpsContext,
    caller: RequestCaller,
    body: RequestBody,
) -> Result<ResponseBody, OpError> {
    dispatch(body, caller, ctx)
        .await
        .map(brain_ops::test_support::single_body)
}
