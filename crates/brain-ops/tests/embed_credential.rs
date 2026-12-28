//! EMBED_CREDENTIAL_PUT / GET / DELETE, the registration checks, and the
//! write path's per-write resolution.
//!
//! These go through `dispatch` wherever the control being tested is not in
//! the handler: the permission bit is enforced by the dispatcher and the
//! transport guard reads a field the connection layer stamps onto the caller.
//!
//! The HTTP layer is mocked throughout. No case makes a network call, and no
//! case reads a key from the host.
//!
//! What each case pins:
//!
//! - a tenant may bring a key and may never bring a model: an endpoint
//!   measured into another vector space is refused, naming both, and one
//!   whose space was not measured is refused too
//! - only an authentication refusal condemns a key, but a rate limit still
//!   refuses the registration, because it measures no vector space
//! - a chat credential and an embedding credential coexist at one scope
//! - resolution walks narrowest-first, per purpose
//! - the no-credential policy does what the operator set it to

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use brain_core::SpaceId;
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::api_keys::bits;
use brain_metadata::llm_credential::{
    CredentialWrite, LlmCredentialAccess, ShardNamespaceDirectory,
};
use brain_metadata::tables::llm_credential::CredentialPurpose;
use brain_metadata::tables::scope::{DeclScope, SPACE_BASE};
use brain_metadata::MetadataDb;
use brain_ops::embed_credential::{
    EmbedBilling, EmbedKeyProbe, EmbedProbeResult, EmbedProvider, EmbedProviderRegistry,
    NoEmbedCredentialPolicy, ProbeFuture, TenantEmbedderResolver,
};
use brain_ops::handlers::embed_credential::{
    caller_embedder_for, embed_billing_for_write, embedder_for, EmbedUse,
};
use brain_ops::handlers::encode::ValidatedNativeEncode;
use brain_ops::handlers::recall::ResidentRecall;
use brain_ops::{dispatch, OpError, OpsContext, RequestCaller};
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::ops::embed_credential::EmbedCredentialProbeOutcome;
use brain_protocol::ops::embed_credential::{
    EmbedCredentialDeleteRequest, EmbedCredentialGetRequest, EmbedCredentialPutRequest,
};
use brain_protocol::{LlmCredentialGetRequest, LlmCredentialPutRequest};

#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");
}

use published_space::{PublishedSpace, NAMESPACE_NAME};

const EXACT_SPACE: &str = "embedding";
const NS: &str = "acme";
const KEY: &str = "sk-embed-not-a-real-key";
const HOUSE_SPACE: &str = "measured:00000000000000000000000000000001";
const OTHER_SPACE: &str = "text-embedding-3-large/3072";

// ---------------------------------------------------------------------------
// Doubles
// ---------------------------------------------------------------------------

/// An embedder that reports which instance served a call, so a test can tell
/// the tenant's embedder from the operator's.
struct TaggedDispatcher {
    tag: f32,
    calls: Arc<AtomicUsize>,
}

impl Dispatcher for TaggedDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Box::pin(async move { Ok([self.tag; VECTOR_DIM]) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Box::pin(async move { Ok(vec![[self.tag; VECTOR_DIM]; texts.len()]) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}

/// An operator registry holding one in-space provider and one in a different
/// vector space.
#[derive(Debug)]
struct TestRegistry {
    bound: String,
}

impl TestRegistry {
    fn new() -> Self {
        Self {
            bound: HOUSE_SPACE.to_string(),
        }
    }
}

impl EmbedProviderRegistry for TestRegistry {
    fn provider(&self, name: &str) -> Option<EmbedProvider> {
        match name {
            "house-openai" => Some(EmbedProvider {
                name: "house-openai".into(),
                base_url: "https://house.example/v1".into(),
                model: "text-embedding-3-small".into(),
                dimensions: brain_embed::VECTOR_DIM,
            }),
            "wide-openai" => Some(EmbedProvider {
                name: "wide-openai".into(),
                base_url: "https://wide.example/v1".into(),
                model: "text-embedding-3-large".into(),
                dimensions: 3072,
            }),
            _ => None,
        }
    }

    fn provider_names(&self) -> Vec<String> {
        vec!["house-openai".into(), "wide-openai".into()]
    }

    fn bound_vector_space(&self) -> String {
        self.bound.clone()
    }
}

/// A probe that answers with a fixed outcome and measured space and counts
/// its calls, so a test can assert the probe ran without any HTTP going
/// anywhere.
#[derive(Debug)]
struct ScriptedProbe {
    outcome: EmbedCredentialProbeOutcome,
    vector_space: Option<String>,
    calls: Arc<AtomicUsize>,
}

impl ScriptedProbe {
    fn new(
        outcome: EmbedCredentialProbeOutcome,
        vector_space: Option<&str>,
    ) -> (Arc<Self>, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        (
            Arc::new(Self {
                outcome,
                vector_space: vector_space.map(str::to_owned),
                calls: calls.clone(),
            }),
            calls,
        )
    }
}

impl EmbedKeyProbe for ScriptedProbe {
    fn probe<'a>(&'a self, _: &'a EmbedProvider, _: &'a str) -> ProbeFuture<'a> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let result = EmbedProbeResult {
            outcome: self.outcome,
            vector_space: self.vector_space.clone(),
        };
        Box::pin(async move { result })
    }
}

/// Serves one tagged embedder to every namespace that has a credential.
struct OneTenantEmbedder {
    embedder: Arc<dyn Dispatcher>,
    namespace: String,
}

impl std::fmt::Debug for OneTenantEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OneTenantEmbedder")
            .field("namespace", &self.namespace)
            .finish_non_exhaustive()
    }
}

impl TenantEmbedderResolver for OneTenantEmbedder {
    fn embedder_for(
        &self,
        namespace: &str,
        _space: [u8; 16],
    ) -> Result<
        Option<Arc<dyn Dispatcher>>,
        brain_ops::embed_credential::TenantEmbedderResolutionError,
    > {
        Ok((namespace == self.namespace).then(|| self.embedder.clone()))
    }
}

/// A resolver that reads the credential store before handing out an
/// embedder, which is the work any production resolver has to do: the ladder
/// read is what finds the tenant's key.
struct StoreBackedTenantEmbedder {
    credentials: Arc<LlmCredentialAccess>,
    embedder: Arc<dyn Dispatcher>,
}

impl std::fmt::Debug for StoreBackedTenantEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoreBackedTenantEmbedder")
            .finish_non_exhaustive()
    }
}

impl TenantEmbedderResolver for StoreBackedTenantEmbedder {
    fn embedder_for(
        &self,
        namespace: &str,
        space: [u8; 16],
    ) -> Result<
        Option<Arc<dyn Dispatcher>>,
        brain_ops::embed_credential::TenantEmbedderResolutionError,
    > {
        let status = self
            .credentials
            .resolve(namespace, space, CredentialPurpose::Embedding)
            .map_err(
                brain_ops::embed_credential::TenantEmbedderResolutionError::CredentialLookup,
            )?;
        Ok(status.map(|_| self.embedder.clone()))
    }
}

#[test]
fn store_backed_resolver_propagates_a_namespace_lookup_failure() {
    brain_ops::test_support::run_in_glommio(|| async {
        let fixture = build(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE));
        let tenant_calls = Arc::new(AtomicUsize::new(0));
        let resolver = StoreBackedTenantEmbedder {
            credentials: fixture.credentials.clone(),
            embedder: Arc::new(TaggedDispatcher {
                tag: 1.0,
                calls: tenant_calls.clone(),
            }),
        };
        assert!(matches!(
            resolver.embedder_for("not-registered", fixture.ctx.executor.caller_space.into()),
            Err(
                brain_ops::embed_credential::TenantEmbedderResolutionError::CredentialLookup(
                    brain_metadata::llm_credential::LlmCredentialError::UnknownNamespace(_)
                )
            )
        ));
        assert_eq!(tenant_calls.load(Ordering::SeqCst), 0);
        assert_eq!(fixture.operator_embeds.load(Ordering::SeqCst), 0);
    });
}

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------

struct Fixture {
    ctx: OpsContext,
    credentials: Arc<LlmCredentialAccess>,
    metadata: SharedMetadataDb,
    operator_embeds: Arc<AtomicUsize>,
    _dir: tempfile::TempDir,
}

fn build(probe_outcome: EmbedCredentialProbeOutcome, measured: Option<&str>) -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let metadata: SharedMetadataDb =
        Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
    // The tenant exists on this shard, as it does by the time any handler
    // runs: the dispatcher interns the caller's namespace first, and a
    // namespace the registry does not hold owns no directory to keep a
    // credential in.
    intern(&metadata, NS);
    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default()).unwrap();
    let operator_embeds = Arc::new(AtomicUsize::new(0));
    let executor = brain_ops::test_support::keyed_executor_for_tests(
        Arc::new(TaggedDispatcher {
            tag: 0.0,
            calls: operator_embeds.clone(),
        }) as Arc<dyn Dispatcher>,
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

    let (probe, _) = ScriptedProbe::new(probe_outcome, measured);
    let ctx = brain_ops::test_support::ops_context_for_tests(executor, dir.path())
        .with_llm_credentials(Some(credentials.clone()))
        .with_embed_provider_registry(Some(Arc::new(TestRegistry::new())))
        .with_embed_key_probe(Some(probe));

    Fixture {
        ctx,
        credentials,
        metadata,
        operator_embeds,
        _dir: dir,
    }
}

fn intern(metadata: &SharedMetadataDb, name: &str) {
    let wtxn = metadata.write_txn().unwrap();
    brain_metadata::namespace::namespace_intern_or_get(&wtxn, name, 0).unwrap();
    wtxn.commit().unwrap();
}

fn caller(namespace: &str, permissions: u32) -> RequestCaller {
    RequestCaller::from_scope(
        SpaceId::derive_from_string(namespace, "default"),
        [0u8; 16],
        brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
        namespace.into(),
        permissions,
    )
    .with_confidential_transport()
}

fn put_body(provider: &str, api_key: &str) -> RequestBody {
    RequestBody::EmbedCredentialPut(EmbedCredentialPutRequest {
        provider: provider.into(),
        api_key: api_key.into(),
        act_as: None,
    })
}

fn get_body() -> RequestBody {
    RequestBody::EmbedCredentialGet(EmbedCredentialGetRequest { act_as: None })
}

fn delete_body() -> RequestBody {
    RequestBody::EmbedCredentialDelete(EmbedCredentialDeleteRequest { act_as: None })
}

async fn send(
    ctx: &OpsContext,
    caller: RequestCaller,
    body: RequestBody,
) -> Result<ResponseBody, OpError> {
    dispatch(body, caller, ctx)
        .await
        .map(brain_ops::test_support::single_body)
}

// ---------------------------------------------------------------------------
// The permission bit and the transport
// ---------------------------------------------------------------------------

#[test]
fn every_embed_credential_op_needs_the_llm_credential_bit() {
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE));
        intern(&fix.metadata, NS);

        let without = bits::FULL & !bits::LLM_CREDENTIAL;
        for (label, body) in [
            ("put", put_body("house-openai", KEY)),
            ("get", get_body()),
            ("delete", delete_body()),
        ] {
            let err = send(&fix.ctx, caller(NS, without), body)
                .await
                .expect_err("must be refused");
            assert!(
                matches!(err, OpError::Unauthorized(_)),
                "{label}: expected Unauthorized, got {err:?}"
            );
        }
    });
}

#[test]
fn a_plaintext_embedding_key_is_refused_over_a_cleartext_connection() {
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE));
        intern(&fix.metadata, NS);

        let cleartext = RequestCaller::from_scope(
            SpaceId::derive_from_string(NS, "default"),
            [0u8; 16],
            brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
            NS.into(),
            bits::FULL,
        );
        let err = send(&fix.ctx, cleartext, put_body("house-openai", KEY))
            .await
            .expect_err("a plaintext key must not cross a cleartext connection");
        assert!(matches!(err, OpError::Unauthorized(_)), "{err:?}");
    });
}

// ---------------------------------------------------------------------------
// The two registration checks
// ---------------------------------------------------------------------------

#[test]
fn a_provider_in_another_vector_space_is_refused_naming_both() {
    // The safety-critical check. A shard's HNSW indexes hold vectors from one
    // model and host many tenants, so accepting an endpoint measured into
    // another space would build index edges out of cross-model distances and
    // degrade recall for every co-tenant.
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build(EmbedCredentialProbeOutcome::Ok, Some(OTHER_SPACE));
        intern(&fix.metadata, NS);

        let err = send(
            &fix.ctx,
            caller(NS, bits::FULL),
            put_body("house-openai", KEY),
        )
        .await
        .expect_err("a different vector space must be refused");
        let message = err.to_string();
        assert!(
            message.contains(OTHER_SPACE),
            "the refusal must name the provider's vector space: {message}"
        );
        assert!(
            message.contains(HOUSE_SPACE),
            "the refusal must name the shard's bound vector space: {message}"
        );

        assert!(
            fix.credentials
                .resolve(NS, SPACE_BASE, CredentialPurpose::Embedding)
                .unwrap()
                .is_none(),
            "a refused registration must store nothing"
        );
    });
}

#[test]
fn the_vector_space_check_now_needs_the_provider_to_have_been_called() {
    // The order reversed. The space a tenant's endpoint serves is measured
    // from the rows it returns, so there is no longer a local check that can
    // refuse a wrong-space credential before the endpoint is exercised. A
    // tenant registering a wrong-space key therefore pays one request against
    // their own provider account, and nothing is stored.
    brain_ops::test_support::run_in_glommio(|| async {
        let dir = tempfile::tempdir().unwrap();
        let metadata: SharedMetadataDb =
            Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
        intern(&metadata, NS);
        let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default()).unwrap();
        let executor = brain_ops::test_support::keyed_executor_for_tests(
            Arc::new(TaggedDispatcher {
                tag: 0.0,
                calls: Arc::new(AtomicUsize::new(0)),
            }) as Arc<dyn Dispatcher>,
            shared,
            hnsw_writer,
            metadata.clone(),
            dir.path(),
        );
        let ring = brain_crypto::load_or_create(dir.path()).unwrap();
        let credentials = Arc::new(LlmCredentialAccess::new(
            Arc::new(ring),
            Arc::new(ShardNamespaceDirectory::new(
                metadata.clone(),
                executor.stores.catalog().clone(),
            )),
        ));
        let (probe, probe_calls) =
            ScriptedProbe::new(EmbedCredentialProbeOutcome::Ok, Some(OTHER_SPACE));
        let ctx = brain_ops::test_support::ops_context_for_tests(executor, dir.path())
            .with_llm_credentials(Some(credentials.clone()))
            .with_embed_provider_registry(Some(Arc::new(TestRegistry::new())))
            .with_embed_key_probe(Some(probe));

        send(&ctx, caller(NS, bits::FULL), put_body("house-openai", KEY))
            .await
            .expect_err("a measured space that is not the shard's must be refused");
        assert_eq!(
            probe_calls.load(Ordering::Relaxed),
            1,
            "the space is measured by probing, so the probe must have run",
        );
        assert!(
            credentials
                .resolve(NS, SPACE_BASE, CredentialPurpose::Embedding)
                .unwrap()
                .is_none(),
            "a refused registration must store nothing",
        );
    });
}

/// Two endpoints of equal width are not one vector space. This is the case
/// the old width check could not distinguish and the measured space does.
#[test]
fn equal_width_does_not_make_one_vector_space() {
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build(
            EmbedCredentialProbeOutcome::Ok,
            Some("measured:some-other-384-lane-model"),
        );
        intern(&fix.metadata, NS);

        let err = send(
            &fix.ctx,
            caller(NS, bits::FULL),
            put_body("house-openai", KEY),
        )
        .await
        .expect_err("another 384-lane model is another space");
        assert_eq!(
            fix.ctx
                .embed_provider_registry
                .as_ref()
                .expect("a registry")
                .provider("house-openai")
                .expect("declared")
                .dimensions,
            brain_embed::VECTOR_DIM,
            "the refused endpoint is the same width as the shard's",
        );
        assert!(err.to_string().contains(HOUSE_SPACE), "{err}");
    });
}

#[test]
fn an_unknown_provider_is_refused_naming_the_configured_ones() {
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE));
        intern(&fix.metadata, NS);

        let err = send(&fix.ctx, caller(NS, bits::FULL), put_body("whatever", KEY))
            .await
            .expect_err("an unconfigured provider must be refused");
        let message = err.to_string();
        assert!(message.contains("house-openai"), "{message}");
        assert!(message.contains("wide-openai"), "{message}");
    });
}

#[test]
fn a_key_the_provider_rejected_is_refused_rather_than_stored() {
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build(EmbedCredentialProbeOutcome::Unauthorized, None);
        intern(&fix.metadata, NS);

        let err = send(
            &fix.ctx,
            caller(NS, bits::FULL),
            put_body("house-openai", KEY),
        )
        .await
        .expect_err("a condemned key must not be stored");
        assert!(matches!(err, OpError::InvalidRequest(_)), "{err:?}");
        assert!(
            fix.credentials
                .resolve(NS, SPACE_BASE, CredentialPurpose::Embedding)
                .unwrap()
                .is_none(),
            "a rejected key must leave nothing behind"
        );
    });
}

#[test]
fn a_model_the_key_cannot_reach_is_refused_naming_the_model() {
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build(EmbedCredentialProbeOutcome::ModelUnavailable, None);
        intern(&fix.metadata, NS);

        let err = send(
            &fix.ctx,
            caller(NS, bits::FULL),
            put_body("house-openai", KEY),
        )
        .await
        .expect_err("a key that cannot reach the registry's model must be refused");
        assert!(
            err.to_string().contains("text-embedding-3-small"),
            "the refusal must name the model the tenant cannot reach: {err}"
        );
    });
}

#[test]
fn a_rate_limited_probe_is_refused_because_no_space_was_measured() {
    // A throttle still says nothing about the key, but it also measures no
    // vector space, and a space is never assumed. The tenant retries; the
    // alternative admits an unmeasured endpoint into an index every co-tenant
    // reads.
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build(EmbedCredentialProbeOutcome::Unreachable, None);
        intern(&fix.metadata, NS);

        let err = send(
            &fix.ctx,
            caller(NS, bits::FULL),
            put_body("house-openai", KEY),
        )
        .await
        .expect_err("an unmeasured vector space must be refused");
        let message = err.to_string();
        assert!(message.contains("not measured"), "{message}");
        assert!(
            message.contains(HOUSE_SPACE),
            "the refusal must name the space the shard is bound to: {message}"
        );
        assert!(
            fix.credentials
                .resolve(NS, SPACE_BASE, CredentialPurpose::Embedding)
                .unwrap()
                .is_none(),
            "a refused registration must store nothing"
        );
    });
}

// ---------------------------------------------------------------------------
// Coexistence with the chat credential
// ---------------------------------------------------------------------------

#[test]
fn a_chat_key_and_an_embedding_key_coexist_through_dispatch() {
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE));
        intern(&fix.metadata, NS);

        send(
            &fix.ctx,
            caller(NS, bits::FULL),
            RequestBody::LlmCredentialPut(LlmCredentialPutRequest {
                kind: "anthropic".into(),
                provider: "acme-chat".into(),
                base_url: "https://api.anthropic.com/v1".into(),
                model: "claude-haiku-4-5".into(),
                api_key: Some("sk-chat-not-a-real-key".into()),
                act_as: None,
            }),
        )
        .await
        .expect("chat key registers");

        send(
            &fix.ctx,
            caller(NS, bits::FULL),
            put_body("house-openai", KEY),
        )
        .await
        .expect("embedding key registers");

        let chat = send(
            &fix.ctx,
            caller(NS, bits::FULL),
            RequestBody::LlmCredentialGet(LlmCredentialGetRequest { act_as: None }),
        )
        .await
        .expect("chat read");
        match chat {
            ResponseBody::LlmCredentialGet(r) => {
                let c = r.credential.expect("the chat key must survive");
                assert_eq!(
                    c.kind, "anthropic",
                    "the dialect is the one the registration named"
                );
                assert_eq!(
                    c.provider, "acme-chat",
                    "`provider` is the tenant's own label, not the dialect"
                );
                assert_eq!(c.base_url, "https://api.anthropic.com/v1");
                assert_eq!(c.model, "claude-haiku-4-5");
            }
            other => panic!("expected LlmCredentialGet, got {other:?}"),
        }

        let embed = send(&fix.ctx, caller(NS, bits::FULL), get_body())
            .await
            .expect("embedding read");
        match embed {
            ResponseBody::EmbedCredentialGet(r) => {
                let c = r.credential.expect("the embedding key must be installed");
                assert_eq!(c.provider, "house-openai");
                assert_eq!(c.model, "text-embedding-3-small");
                assert_eq!(c.vector_space, HOUSE_SPACE);
            }
            other => panic!("expected EmbedCredentialGet, got {other:?}"),
        }
    });
}

#[test]
fn revoking_the_embedding_key_leaves_the_chat_key_standing() {
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE));
        intern(&fix.metadata, NS);

        send(
            &fix.ctx,
            caller(NS, bits::FULL),
            RequestBody::LlmCredentialPut(LlmCredentialPutRequest {
                kind: "openai".into(),
                provider: "acme-chat".into(),
                base_url: "https://api.openai.com/v1".into(),
                model: "gpt-4.1-mini".into(),
                api_key: Some("sk-chat-not-a-real-key".into()),
                act_as: None,
            }),
        )
        .await
        .expect("chat key registers");
        send(
            &fix.ctx,
            caller(NS, bits::FULL),
            put_body("house-openai", KEY),
        )
        .await
        .expect("embedding key registers");

        match send(&fix.ctx, caller(NS, bits::FULL), delete_body())
            .await
            .expect("revoke")
        {
            ResponseBody::EmbedCredentialDelete(r) => assert!(r.existed),
            other => panic!("expected EmbedCredentialDelete, got {other:?}"),
        }

        assert!(
            fix.credentials
                .resolve(NS, SPACE_BASE, CredentialPurpose::Chat)
                .unwrap()
                .is_some(),
            "revoking the embedding key must not revoke the chat key"
        );
        assert!(fix
            .credentials
            .resolve(NS, SPACE_BASE, CredentialPurpose::Embedding)
            .unwrap()
            .is_none());
    });
}

#[test]
fn a_read_never_returns_anything_a_key_can_be_rebuilt_from() {
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE));
        intern(&fix.metadata, NS);
        send(
            &fix.ctx,
            caller(NS, bits::FULL),
            put_body("house-openai", KEY),
        )
        .await
        .expect("registers");

        let body = send(&fix.ctx, caller(NS, bits::FULL), get_body())
            .await
            .expect("read");
        let rendered = format!("{body:?}");
        assert!(
            !rendered.contains(KEY),
            "a read rendered the key: {rendered}"
        );
        match body {
            ResponseBody::EmbedCredentialGet(r) => {
                let c = r.credential.unwrap();
                assert!(KEY.ends_with(c.fingerprint.trim_start_matches('…')));
                assert!(c.fingerprint.chars().count() <= 8, "{}", c.fingerprint);
            }
            other => panic!("expected EmbedCredentialGet, got {other:?}"),
        }
    });
}

// ---------------------------------------------------------------------------
// Per-write resolution
// ---------------------------------------------------------------------------

#[test]
fn resolution_prefers_the_spaces_own_row_over_the_namespace_base() {
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE));
        let team = [7u8; 16];

        fix.credentials
            .put(
                DeclScope::base(NS),
                CredentialWrite {
                    purpose: CredentialPurpose::Embedding,
                    kind: brain_metadata::tables::llm_credential::ProviderKind::OpenAi,
                    provider: "house-openai",
                    base_url: "https://house.example/v1",
                    model: "text-embedding-3-small",
                    api_key: "sk-tenant-base",
                },
                1,
            )
            .unwrap();

        assert_eq!(
            embed_billing_for_write(&fix.ctx, NS, team).unwrap(),
            EmbedBilling::Tenant {
                provider: "house-openai".into(),
                space: SPACE_BASE,
            },
            "a space with no row of its own inherits the namespace's"
        );

        fix.credentials
            .put(
                DeclScope::space(NS, team),
                CredentialWrite {
                    purpose: CredentialPurpose::Embedding,
                    kind: brain_metadata::tables::llm_credential::ProviderKind::OpenAi,
                    provider: "house-openai",
                    base_url: "https://house.example/v1",
                    model: "text-embedding-3-small",
                    api_key: "sk-team-own",
                },
                2,
            )
            .unwrap();

        assert_eq!(
            embed_billing_for_write(&fix.ctx, NS, team).unwrap(),
            EmbedBilling::Tenant {
                provider: "house-openai".into(),
                space: team,
            },
            "the space's own row must win"
        );
        assert_eq!(
            embed_billing_for_write(&fix.ctx, NS, [9u8; 16]).unwrap(),
            EmbedBilling::Tenant {
                provider: "house-openai".into(),
                space: SPACE_BASE,
            },
            "a sibling space must not see another space's credential"
        );
    });
}

#[test]
fn the_default_policy_bills_a_credential_free_tenant_to_the_operator() {
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE));
        assert_eq!(
            fix.ctx.no_embed_credential_policy,
            NoEmbedCredentialPolicy::FallbackToOperator
        );
        assert_eq!(
            embed_billing_for_write(&fix.ctx, NS, SPACE_BASE).unwrap(),
            EmbedBilling::Operator,
            "a tenant with no key must still be able to write"
        );
    });
}

#[test]
fn the_refuse_policy_rejects_a_credential_free_write_naming_the_namespace() {
    brain_ops::test_support::run_in_glommio(|| async {
        use brain_ops::ErrorCode;

        let mut fix = build(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE));
        fix.ctx = fix
            .ctx
            .with_no_embed_credential_policy(NoEmbedCredentialPolicy::RefuseWrite);

        let err = embed_billing_for_write(&fix.ctx, NS, SPACE_BASE)
            .expect_err("the operator chose to refuse");
        assert_eq!(err.error_code(), ErrorCode::LlmCredentialMissing);
        assert!(err.to_string().contains(NS), "{err}");
    });
}

#[test]
fn the_refuse_policy_admits_a_write_once_a_credential_is_registered() {
    brain_ops::test_support::run_in_glommio(|| async {
        let mut fix = build(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE));
        fix.credentials
            .put(
                DeclScope::base(NS),
                CredentialWrite {
                    purpose: CredentialPurpose::Embedding,
                    kind: brain_metadata::tables::llm_credential::ProviderKind::OpenAi,
                    provider: "house-openai",
                    base_url: "https://house.example/v1",
                    model: "text-embedding-3-small",
                    api_key: "sk-tenant-base",
                },
                1,
            )
            .unwrap();
        fix.ctx = fix
            .ctx
            .with_no_embed_credential_policy(NoEmbedCredentialPolicy::RefuseWrite);

        assert!(matches!(
            embed_billing_for_write(&fix.ctx, NS, SPACE_BASE).unwrap(),
            EmbedBilling::Tenant { .. }
        ));
    });
}

#[test]
fn a_chat_credential_alone_does_not_satisfy_the_embedding_policy() {
    // The two tiers resolve independently. A tenant who registered a chat key
    // has not registered an embedding key.
    brain_ops::test_support::run_in_glommio(|| async {
        let mut fix = build(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE));
        fix.credentials
            .put(
                DeclScope::base(NS),
                CredentialWrite {
                    purpose: CredentialPurpose::Chat,
                    kind: brain_metadata::tables::llm_credential::ProviderKind::OpenAi,
                    provider: "openai",
                    base_url: "https://example.test/v1",
                    model: "gpt-4.1-mini",
                    api_key: "sk-chat-only",
                },
                1,
            )
            .unwrap();
        fix.ctx = fix
            .ctx
            .with_no_embed_credential_policy(NoEmbedCredentialPolicy::RefuseWrite);

        assert!(
            embed_billing_for_write(&fix.ctx, NS, SPACE_BASE).is_err(),
            "a chat key must not read as an embedding credential"
        );
    });
}

#[test]
fn a_write_runs_through_the_tenants_embedder_when_one_resolves() {
    brain_ops::test_support::run_in_glommio(|| async {
        let mut fix = build(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE));
        let tenant_embeds = Arc::new(AtomicUsize::new(0));
        fix.ctx = fix
            .ctx
            .with_tenant_embedder_resolver(Some(Arc::new(OneTenantEmbedder {
                embedder: Arc::new(TaggedDispatcher {
                    tag: 1.0,
                    calls: tenant_embeds.clone(),
                }),
                namespace: NS.to_string(),
            })));

        let tenant = embedder_for(&fix.ctx, NS, SPACE_BASE, EmbedUse::Write)
            .await
            .unwrap();
        let vector = tenant.embed("anything").await.unwrap();
        assert!(
            (vector[0] - 1.0).abs() < f32::EPSILON,
            "the tenant's embedder must serve the write"
        );
        assert_eq!(tenant_embeds.load(Ordering::Relaxed), 1);
        assert_eq!(
            fix.operator_embeds.load(Ordering::Relaxed),
            0,
            "the operator's embedder must not be called"
        );

        let other = embedder_for(&fix.ctx, "globex", SPACE_BASE, EmbedUse::Write)
            .await
            .unwrap();
        other.embed("anything").await.unwrap();
        assert_eq!(
            fix.operator_embeds.load(Ordering::Relaxed),
            1,
            "a namespace the resolver does not serve falls back to the operator's embedder"
        );
    });
}

#[test]
fn a_write_uses_the_operators_embedder_when_no_resolver_is_wired() {
    // Credential-free deployments and tests wire nothing, and must behave
    // exactly as they did before this tier existed.
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE));
        let e = embedder_for(&fix.ctx, NS, SPACE_BASE, EmbedUse::Write)
            .await
            .unwrap();
        e.embed("anything").await.unwrap();
        assert_eq!(fix.operator_embeds.load(Ordering::Relaxed), 1);
    });
}

async fn encode_in_space(
    fixture: &PublishedSpace,
    ctx: &OpsContext,
    text: &str,
    request_id: [u8; 16],
) -> Result<[f32; VECTOR_DIM], OpError> {
    let space = fixture.space(EXACT_SPACE);
    let caller = fixture.caller(space, bits::FULL);
    let request = brain_protocol::EncodeRequest {
        source_context: None,
        text: text.into(),
        session_id: 42,
        txn_id: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    ValidatedNativeEncode::new(
        request,
        &caller.with_operation_key(request_id),
        &ctx.planner_ctx,
    )?
    .select(ctx, fixture.namespace(), fixture.read(space).identity())
    .await?
    .embed(brain_ops::WriteEmbedHedge::Off)
    .await
}

fn published_operator() -> (PublishedSpace, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let fixture = PublishedSpace::new(
        Arc::new(TaggedDispatcher {
            tag: 0.0,
            calls: calls.clone(),
        }),
        &[EXACT_SPACE],
    );
    (fixture, calls)
}

#[test]
fn encode_refuses_a_credential_free_write_under_the_refuse_policy() {
    brain_ops::test_support::run_in_glommio(|| async {
        use brain_ops::ErrorCode;

        let (fixture, _) = published_operator();
        let ctx = fixture
            .context()
            .clone()
            .with_no_embed_credential_policy(NoEmbedCredentialPolicy::RefuseWrite);

        let err = encode_in_space(&fixture, &ctx, "unbillable", [11; 16])
            .await
            .expect_err("the operator chose to refuse writes without a tenant embedding key");
        assert_eq!(err.error_code(), ErrorCode::LlmCredentialMissing);
        assert!(
            err.to_string().contains("EMBED_CREDENTIAL_PUT"),
            "the refusal must name what the tenant has to do: {err}"
        );
    });
}

#[test]
fn encode_admits_a_credential_free_write_under_the_default_policy() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (fixture, operator_embeds) = published_operator();
        encode_in_space(
            &fixture,
            fixture.context(),
            "billed to the operator",
            [12; 16],
        )
        .await
        .expect("the default policy must keep a credential-free tenant writing");
        assert_eq!(
            operator_embeds.load(Ordering::Relaxed),
            1,
            "the write must have embedded on the operator's key"
        );
    });
}

#[test]
fn per_write_resolution_costs_one_point_read() {
    // The write path takes this lookup before every embed. An embed is tens
    // of milliseconds; this has to be in the microseconds, as the
    // `has_active_schema` point read on the same path is.
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE));
        fix.credentials
            .put(
                DeclScope::base(NS),
                CredentialWrite {
                    purpose: CredentialPurpose::Embedding,
                    kind: brain_metadata::tables::llm_credential::ProviderKind::OpenAi,
                    provider: "house-openai",
                    base_url: "https://house.example/v1",
                    model: "text-embedding-3-small",
                    api_key: "sk-tenant-base",
                },
                1,
            )
            .unwrap();

        // Warm the page cache so the figure is the steady-state cost rather
        // than a first-touch one.
        for _ in 0..100 {
            embed_billing_for_write(&fix.ctx, NS, [7u8; 16]).unwrap();
        }

        const ROUNDS: u32 = 2_000;
        let start = std::time::Instant::now();
        for _ in 0..ROUNDS {
            embed_billing_for_write(&fix.ctx, NS, [7u8; 16]).unwrap();
        }
        let per_call = start.elapsed() / ROUNDS;
        println!("per-write embedding-credential resolution: {per_call:?}");

        assert!(
            per_call < std::time::Duration::from_millis(1),
            "resolution took {per_call:?} per write, which is no longer negligible against an \
             embed; the write path cannot afford it"
        );
    });
}

// ---------------------------------------------------------------------------
// The read path
// ---------------------------------------------------------------------------

/// A RECALL request body, with the cue the only field that varies.
fn recall_body(cue: &str) -> brain_protocol::RecallRequest {
    brain_protocol::RecallRequest {
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 10,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state: Default::default(),
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: false,
        txn_id: None,
        trace: false,
        act_as: None,
        scope: Default::default(),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    }
}

#[test]
fn a_read_embeds_its_cue_on_the_tenants_embedder_when_one_resolves() {
    // The read path's cue is an embedding like any other. Billing it to the
    // operator while the tenant's own writes bill to the tenant is the gap
    // this closes.
    brain_ops::test_support::run_in_glommio(|| async {
        let (fixture, operator_embeds) = published_operator();
        let space = fixture.space(EXACT_SPACE);
        let caller = fixture.caller(space, bits::FULL);
        let tenant_embeds = Arc::new(AtomicUsize::new(0));
        let ctx = fixture
            .context()
            .clone()
            .with_tenant_embedder_resolver(Some(Arc::new(OneTenantEmbedder {
                embedder: Arc::new(TaggedDispatcher {
                    tag: 1.0,
                    calls: tenant_embeds.clone(),
                }),
                namespace: NAMESPACE_NAME.to_string(),
            })));

        ResidentRecall::prepare(recall_body("anything"), &caller, &ctx)
            .await
            .expect("a recall must be served");

        assert!(
            tenant_embeds.load(Ordering::Relaxed) > 0,
            "the cue must embed on the tenant's own embedder"
        );
        assert_eq!(
            operator_embeds.load(Ordering::Relaxed),
            0,
            "the operator's embedder must not serve a tenant that brought a key"
        );
    });
}

#[test]
fn a_read_falls_back_to_the_operator_even_where_a_write_would_be_refused() {
    // `RefuseWrite` is a decision about writes. A read refused for the same
    // reason would deny a tenant the memories it already stored, which turns
    // a billing gap into data loss, so the operator serves the cue.
    brain_ops::test_support::run_in_glommio(|| async {
        let (fixture, operator_embeds) = published_operator();
        let space = fixture.space(EXACT_SPACE);
        let caller = fixture.caller(space, bits::FULL);
        let ctx = fixture
            .context()
            .clone()
            .with_no_embed_credential_policy(NoEmbedCredentialPolicy::RefuseWrite);

        ResidentRecall::prepare(recall_body("anything"), &caller, &ctx)
            .await
            .expect("a credential-free tenant must still be able to read");

        assert!(
            operator_embeds.load(Ordering::Relaxed) > 0,
            "the operator's embedder must serve a read no tenant key can"
        );
    });
}

#[test]
fn per_read_resolution_observes_credential_removal() {
    brain_ops::test_support::run_in_glommio(|| async {
        let mut fix = build(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE));
        let ns_id = {
            let rtxn = fix.metadata.read_txn().unwrap();
            brain_metadata::namespace::namespace_lookup_by_name(&rtxn, NS)
                .unwrap()
                .expect("interned namespace")
        };
        fix.ctx.executor = fix.ctx.executor.with_caller_namespace(ns_id);
        fix.credentials
            .put(
                DeclScope::base(NS),
                CredentialWrite {
                    purpose: CredentialPurpose::Embedding,
                    kind: brain_metadata::tables::llm_credential::ProviderKind::OpenAi,
                    provider: "house-openai",
                    base_url: "https://house.example/v1",
                    model: "text-embedding-3-small",
                    api_key: "sk-tenant-base",
                },
                1,
            )
            .unwrap();

        let tenant_embeds = Arc::new(AtomicUsize::new(0));
        let tenant = Arc::new(TaggedDispatcher {
            tag: 1.0,
            calls: tenant_embeds.clone(),
        });
        fix.ctx =
            fix.ctx
                .with_tenant_embedder_resolver(Some(Arc::new(StoreBackedTenantEmbedder {
                    credentials: fix.credentials.clone(),
                    embedder: tenant,
                })));

        let before = caller_embedder_for(&fix.ctx, EmbedUse::Read).await.unwrap();
        before.embed("credential registered").await.unwrap();
        assert_eq!(tenant_embeds.load(Ordering::Relaxed), 1);
        assert_eq!(fix.operator_embeds.load(Ordering::Relaxed), 0);

        assert!(fix
            .credentials
            .delete(DeclScope::base(NS), CredentialPurpose::Embedding)
            .unwrap());

        let after = caller_embedder_for(&fix.ctx, EmbedUse::Read).await.unwrap();
        after.embed("credential removed").await.unwrap();
        assert_eq!(tenant_embeds.load(Ordering::Relaxed), 1);
        assert_eq!(fix.operator_embeds.load(Ordering::Relaxed), 1);
    });
}

// ---------------------------------------------------------------------------
// The cue cache
// ---------------------------------------------------------------------------

/// A tenant's embedder: names its credential and counts its calls.
struct ByoDispatcher {
    identity: [u8; 16],
    calls: Arc<AtomicUsize>,
}

impl Dispatcher for ByoDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Box::pin(async move { Ok([1.0; VECTOR_DIM]) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Box::pin(async move { Ok(vec![[1.0; VECTOR_DIM]; texts.len()]) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn credential_identity(&self) -> Option<[u8; 16]> {
        Some(self.identity)
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}

/// The fixture with a live cue cache of `entries` rows installed.
fn build_cached(
    outcome: EmbedCredentialProbeOutcome,
    measured: Option<&str>,
    entries: u64,
) -> Fixture {
    let mut fix = build(outcome, measured);
    let cache = brain_embed::CueCache::new(
        entries * brain_embed::ENTRY_BYTES as u64,
        std::num::NonZeroUsize::MIN,
    )
    .expect("the system random source answers");
    fix.ctx = fix.ctx.with_cue_cache(Arc::new(cache));
    fix
}

/// Embed `cue` as a query in `namespace` through the read path's selection.
async fn cue(ctx: &OpsContext, namespace: &str, text: &str) {
    embedder_for(ctx, namespace, SPACE_BASE, EmbedUse::Read)
        .await
        .unwrap()
        .embed_query(text)
        .await
        .expect("the embedder answers");
}

#[test]
fn a_tenant_cue_is_served_from_the_cache_on_the_second_call() {
    // BYO-key cues are billed to the tenant's own account; a repeated cue
    // must not be billed twice.
    brain_ops::test_support::run_in_glommio(|| async {
        let (fixture, operator_embeds) = published_operator();
        let space = fixture.space(EXACT_SPACE);
        let caller = fixture.caller(space, bits::FULL);
        let cache = brain_embed::CueCache::new(
            16 * brain_embed::ENTRY_BYTES as u64,
            std::num::NonZeroUsize::MIN,
        )
        .expect("the system random source answers");
        let tenant_embeds = Arc::new(AtomicUsize::new(0));
        let ctx = fixture
            .context()
            .clone()
            .with_cue_cache(Arc::new(cache))
            .with_tenant_embedder_resolver(Some(Arc::new(OneTenantEmbedder {
                embedder: Arc::new(ByoDispatcher {
                    identity: [7; 16],
                    calls: tenant_embeds.clone(),
                }),
                namespace: NAMESPACE_NAME.to_string(),
            })));

        for _ in 0..2 {
            ResidentRecall::prepare(recall_body("who owns billing"), &caller, &ctx)
                .await
                .expect("a recall must be prepared");
        }
        assert_eq!(
            tenant_embeds.load(Ordering::Relaxed),
            1,
            "the tenant's provider is reached once"
        );
        let byo = ctx.cue_cache.stats().of(brain_embed::CueBilling::Byo);
        assert_eq!((byo.misses, byo.hits, byo.entries), (1, 1, 1));

        // Through RECALL as well: a repeated cue reaches the provider no more.
        ResidentRecall::prepare(recall_body("ship date"), &caller, &ctx)
            .await
            .expect("a recall must be prepared");
        let after_first = tenant_embeds.load(Ordering::Relaxed);
        ResidentRecall::prepare(recall_body("ship date"), &caller, &ctx)
            .await
            .expect("a recall must be prepared");
        assert_eq!(tenant_embeds.load(Ordering::Relaxed), after_first);
        assert_eq!(operator_embeds.load(Ordering::Relaxed), 0);
    });
}

#[test]
fn a_cue_cached_for_one_namespace_is_not_served_to_another() {
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build_cached(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE), 16);
        cue(&fix.ctx, NS, "who owns billing").await;
        cue(&fix.ctx, "globex", "who owns billing").await;
        assert_eq!(
            fix.operator_embeds.load(Ordering::Relaxed),
            2,
            "each namespace pays for its own cue"
        );
        let operator = fix
            .ctx
            .cue_cache
            .stats()
            .of(brain_embed::CueBilling::Operator);
        assert_eq!((operator.misses, operator.hits), (2, 0));
    });
}

#[test]
fn rotation_purges_the_namespaces_cues() {
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build_cached(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE), 16);
        intern(&fix.metadata, NS);
        cue(&fix.ctx, NS, "who owns billing").await;
        cue(&fix.ctx, "globex", "who owns billing").await;
        assert_eq!(fix.ctx.cue_cache.stats().entries(), 2);

        for key in [KEY, "sk-embed-rotated-not-real"] {
            send(
                &fix.ctx,
                caller(NS, bits::FULL),
                put_body("house-openai", key),
            )
            .await
            .expect("the key registers");
            assert_eq!(
                fix.ctx.cue_cache.stats().entries(),
                1,
                "registration leaves only the other namespace's row"
            );
            cue(&fix.ctx, NS, "who owns billing").await;
        }

        // The other namespace's row survived both registrations.
        let before = fix.operator_embeds.load(Ordering::Relaxed);
        cue(&fix.ctx, "globex", "who owns billing").await;
        assert_eq!(fix.operator_embeds.load(Ordering::Relaxed), before);
    });
}

#[test]
fn deletion_purges_the_namespaces_cues() {
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build_cached(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE), 16);
        intern(&fix.metadata, NS);
        send(
            &fix.ctx,
            caller(NS, bits::FULL),
            put_body("house-openai", KEY),
        )
        .await
        .expect("the key registers");
        cue(&fix.ctx, NS, "who owns billing").await;
        cue(&fix.ctx, "globex", "who owns billing").await;
        assert_eq!(fix.ctx.cue_cache.stats().entries(), 2);

        match send(&fix.ctx, caller(NS, bits::FULL), delete_body())
            .await
            .expect("revoke")
        {
            ResponseBody::EmbedCredentialDelete(r) => assert!(r.existed),
            other => panic!("expected EmbedCredentialDelete, got {other:?}"),
        }
        assert_eq!(fix.ctx.cue_cache.stats().entries(), 1);

        let before = fix.operator_embeds.load(Ordering::Relaxed);
        cue(&fix.ctx, NS, "who owns billing").await;
        assert_eq!(
            fix.operator_embeds.load(Ordering::Relaxed),
            before + 1,
            "the revoked namespace's cue is embedded again"
        );
    });
}

#[test]
fn a_refused_registration_purges_nothing() {
    brain_ops::test_support::run_in_glommio(|| async {
        let fix = build_cached(EmbedCredentialProbeOutcome::Unauthorized, None, 16);
        intern(&fix.metadata, NS);
        cue(&fix.ctx, NS, "who owns billing").await;
        send(
            &fix.ctx,
            caller(NS, bits::FULL),
            put_body("house-openai", KEY),
        )
        .await
        .expect_err("a rejected key is refused");
        assert_eq!(
            fix.ctx.cue_cache.stats().entries(),
            1,
            "a refused registration changed no credential, so no cue is purged"
        );
    });
}

#[test]
fn one_namespaces_selections_share_one_scoped_provider() {
    // ENCODE resolves its embedder per request and batches on the answer's
    // allocation: every selection for one namespace and one provider must be
    // that one allocation, or each request opens a window of its own.
    brain_ops::test_support::run_in_glommio(|| async {
        let mut fix = build_cached(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE), 16);
        fix.ctx = fix
            .ctx
            .with_tenant_embedder_resolver(Some(Arc::new(OneTenantEmbedder {
                embedder: Arc::new(ByoDispatcher {
                    identity: [7; 16],
                    calls: Arc::new(AtomicUsize::new(0)),
                }),
                namespace: NS.to_string(),
            })));

        let read = embedder_for(&fix.ctx, NS, SPACE_BASE, EmbedUse::Read)
            .await
            .unwrap();
        assert!(Arc::ptr_eq(
            &read,
            &embedder_for(&fix.ctx, NS, SPACE_BASE, EmbedUse::Read)
                .await
                .unwrap()
        ));
        let write = embedder_for(&fix.ctx, NS, SPACE_BASE, EmbedUse::Write)
            .await
            .expect("the tenant's embedder");
        let again = embedder_for(&fix.ctx, NS, SPACE_BASE, EmbedUse::Write)
            .await
            .expect("the tenant's embedder");
        assert!(
            Arc::ptr_eq(&write, &again),
            "one write provider per namespace"
        );
        assert!(
            Arc::ptr_eq(&read, &write),
            "read and write share the tenant's"
        );

        let operator = embedder_for(&fix.ctx, "globex", SPACE_BASE, EmbedUse::Read)
            .await
            .unwrap();
        assert!(Arc::ptr_eq(
            &operator,
            &embedder_for(&fix.ctx, "globex", SPACE_BASE, EmbedUse::Write)
                .await
                .expect("the operator's embedder"),
        ));
        assert!(!Arc::ptr_eq(&operator, &read), "another provider");
        assert!(
            !Arc::ptr_eq(
                &operator,
                &embedder_for(&fix.ctx, "initech", SPACE_BASE, EmbedUse::Read)
                    .await
                    .unwrap()
            ),
            "another namespace on the same provider"
        );
    });
}

struct ParkedCredentialDirectory {
    inner: ShardNamespaceDirectory,
    namespace: &'static str,
    entered: std::sync::atomic::AtomicBool,
    release: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
}

impl brain_metadata::llm_credential::NamespaceDirectory for ParkedCredentialDirectory {
    fn paths_for(
        &self,
        namespace: &str,
    ) -> Result<
        (
            brain_storage::NamespacePaths,
            Arc<brain_metadata::CheckpointDurability>,
        ),
        brain_metadata::llm_credential::NamespaceDirectoryError,
    > {
        if namespace == self.namespace && !self.entered.swap(true, Ordering::AcqRel) {
            self.release
                .lock()
                .unwrap()
                .recv_timeout(std::time::Duration::from_secs(3))
                .map_err(|error| {
                    brain_metadata::llm_credential::NamespaceDirectoryError::Unavailable(
                        error.to_string(),
                    )
                })?;
        }
        self.inner.paths_for(namespace)
    }
}

#[test]
fn credential_store_ingress_parked_mutation_keeps_sibling_progress_and_revokes_cues() {
    use futures_lite::future::poll_once;
    use futures_lite::FutureExt;
    use std::time::Duration;

    glommio::LocalExecutorBuilder::default()
        .spawn(|| async {
            assert!(brain_blocking::install(brain_blocking::Pool::new(
                brain_core::bounds::BlockingLanes::for_machine(Some(2), 1),
                "blk-credential",
            ))
            .is_ok());
            let mut fixture = build_cached(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE), 16);
            let tenant = fixture.ctx.executor.stores.admit_namespace(NS).unwrap();
            fixture.ctx.executor.stores.get(tenant).unwrap();
            let (release, wait) = std::sync::mpsc::channel();
            let directory = Arc::new(ParkedCredentialDirectory {
                inner: ShardNamespaceDirectory::new(
                    fixture.metadata.clone(),
                    fixture.ctx.executor.stores.catalog().clone(),
                ),
                namespace: NS,
                entered: std::sync::atomic::AtomicBool::new(false),
                release: std::sync::Mutex::new(wait),
            });
            fixture.credentials = Arc::new(LlmCredentialAccess::new(
                Arc::new(brain_crypto::load_or_create(fixture._dir.path()).unwrap()),
                directory.clone(),
            ));
            fixture.ctx = fixture
                .ctx
                .with_llm_credentials(Some(fixture.credentials.clone()));
            cue(&fixture.ctx, NS, "who owns billing").await;
            assert_eq!(fixture.ctx.cue_cache.stats().entries(), 1);

            let mut put = Box::pin(send(
                &fixture.ctx,
                caller(NS, bits::FULL),
                put_body("house-openai", KEY),
            ));
            let step = Duration::from_millis(5);
            let until_parked = async {
                while !directory.entered.load(Ordering::Acquire) {
                    assert!(
                        poll_once(put.as_mut()).await.is_none(),
                        "cold open must park"
                    );
                    glommio::timer::sleep(step).await;
                }
            };
            until_parked
                .or(async {
                    glommio::timer::sleep(Duration::from_secs(2)).await;
                    panic!("credential directory lookup did not park");
                })
                .await;

            for _ in 0..2 {
                let sibling_get = send(&fixture.ctx, caller(NS, bits::FULL), get_body());
                let response = sibling_get
                    .or(async {
                        glommio::timer::sleep(Duration::from_secs(2)).await;
                        panic!("sibling request stalled behind a parked cold open");
                    })
                    .await
                    .unwrap();
                let ResponseBody::EmbedCredentialGet(view) = response else {
                    panic!("sibling request did not return a credential view");
                };
                assert!(view.credential.is_none());
            }
            drop(put);
            release.send(()).unwrap();

            let completed = async {
                loop {
                    let response = send(&fixture.ctx, caller(NS, bits::FULL), get_body())
                        .await
                        .unwrap();
                    let ResponseBody::EmbedCredentialGet(view) = response else {
                        panic!("a follow-up GET did not return a credential view");
                    };
                    if view.credential.is_some() && fixture.ctx.cue_cache.stats().entries() == 0 {
                        break;
                    }
                    glommio::timer::sleep(step).await;
                }
            };
            completed
                .or(async {
                    glommio::timer::sleep(Duration::from_secs(2)).await;
                    panic!("the submitted mutation must commit and revoke cues together");
                })
                .await;
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn credential_store_ingress_budget_refusal_preserves_cues_and_storage() {
    use brain_core::{CacheConsumer, Ceiling, MemoryBudget};
    use std::num::{NonZeroU64, NonZeroUsize};

    brain_ops::test_support::run_in_glommio(|| async {
        let mut fixture = build_cached(EmbedCredentialProbeOutcome::Ok, Some(HOUSE_SPACE), 16);
        let cache_bytes = brain_metadata::llm_credential::LlmCredentialDb::CACHE_BYTES;
        let budget = MemoryBudget::new(Ceiling::Sensed(
            NonZeroU64::new(cache_bytes as u64).unwrap(),
        ));
        let grant = budget
            .reserve(CacheConsumer::LlmCredentialsPageCaches, cache_bytes as u64)
            .unwrap();
        fixture.credentials = Arc::new(
            LlmCredentialAccess::new(
                Arc::new(brain_crypto::load_or_create(fixture._dir.path()).unwrap()),
                Arc::new(ShardNamespaceDirectory::new(
                    fixture.metadata.clone(),
                    fixture.ctx.executor.stores.catalog().clone(),
                )),
            )
            .with_admission(
                budget.clone(),
                NonZeroUsize::new(cache_bytes).unwrap(),
                NonZeroUsize::MIN,
            ),
        );
        fixture.ctx = fixture
            .ctx
            .with_llm_credentials(Some(fixture.credentials.clone()));
        cue(&fixture.ctx, NS, "who owns billing").await;

        for body in [
            put_body("house-openai", KEY),
            get_body(),
            delete_body(),
            RequestBody::LlmCredentialGet(LlmCredentialGetRequest { act_as: None }),
        ] {
            let error = send(&fixture.ctx, caller(NS, bits::FULL), body)
                .await
                .unwrap_err();
            assert_eq!(error.error_code(), brain_ops::error::ErrorCode::Overloaded);
            assert_eq!(error.retry_after_ms(), Some(1000));
            assert_eq!(
                error.to_string(),
                "overloaded: credential store is temporarily unavailable; retry"
            );
        }
        assert_eq!(fixture.ctx.cue_cache.stats().entries(), 1);
        assert_eq!(budget.reserved_bytes(), cache_bytes as u64);
        drop(grant);
        let response = send(&fixture.ctx, caller(NS, bits::FULL), get_body())
            .await
            .unwrap();
        assert!(
            matches!(response, ResponseBody::EmbedCredentialGet(view) if view.credential.is_none())
        );
    });
}

#[test]
fn credential_store_ingress_busy_refusal_uses_the_standard_retry_hint() {
    let error = OpError::from(brain_metadata::llm_credential::LlmCredentialError::StoresBusy);
    assert_eq!(error.error_code(), brain_ops::error::ErrorCode::Overloaded);
    assert_eq!(error.retry_after_ms(), Some(1000));
}

#[test]
fn credential_store_recall_parked_open_keeps_sibling_progress() {
    use brain_core::{Ceiling, MemoryBudget};
    use futures_lite::future::poll_once;
    use futures_lite::FutureExt;
    use std::num::{NonZeroU64, NonZeroUsize};
    use std::time::Duration;
    use tracing::Instrument;

    glommio::LocalExecutorBuilder::default()
        .spawn(|| async {
            assert!(brain_blocking::install(brain_blocking::Pool::new(
                brain_core::bounds::BlockingLanes::for_machine(Some(2), 1),
                "blk-credential",
            ))
            .is_ok());
            for cancel in [false, true] {
                let (fixture, operator_calls) = published_operator();
                let caller = fixture.caller(fixture.space(EXACT_SPACE), bits::FULL);
                let store = &fixture.context().executor.stores;
                store.admit_namespace(NS).unwrap();
                let make_directory = || {
                    ShardNamespaceDirectory::new(store.shared().clone(), store.catalog().clone())
                };
                let root = tempfile::tempdir().unwrap();
                let ring = Arc::new(brain_crypto::load_or_create(root.path()).unwrap());
                LlmCredentialAccess::new(ring.clone(), Arc::new(make_directory()))
                    .put(
                        DeclScope::base(NAMESPACE_NAME),
                        CredentialWrite {
                            purpose: CredentialPurpose::Embedding,
                            kind: brain_metadata::tables::llm_credential::ProviderKind::OpenAi,
                            provider: "house-openai",
                            base_url: "https://house.example/v1",
                            model: "text-embedding-3-small",
                            api_key: "sk-tenant-base",
                        },
                        1,
                    )
                    .unwrap();
                let (release, wait) = std::sync::mpsc::channel();
                let directory = Arc::new(ParkedCredentialDirectory {
                    inner: make_directory(),
                    namespace: NAMESPACE_NAME,
                    entered: std::sync::atomic::AtomicBool::new(false),
                    release: std::sync::Mutex::new(wait),
                });
                let tenant_calls = Arc::new(AtomicUsize::new(0));
                let cache_bytes = brain_metadata::llm_credential::LlmCredentialDb::CACHE_BYTES;
                let budget = MemoryBudget::new(Ceiling::Sensed(
                    NonZeroU64::new(cache_bytes as u64).unwrap(),
                ));
                let credentials = Arc::new(
                    LlmCredentialAccess::new(ring, directory.clone()).with_admission(
                        budget,
                        NonZeroUsize::new(cache_bytes).unwrap(),
                        NonZeroUsize::MIN,
                    ),
                );
                let ctx = fixture
                    .context()
                    .clone()
                    .with_tenant_embedder_resolver(Some(Arc::new(StoreBackedTenantEmbedder {
                        credentials: credentials.clone(),
                        embedder: Arc::new(TaggedDispatcher {
                            tag: 1.0,
                            calls: tenant_calls.clone(),
                        }),
                    })));

                let mut recall = Box::pin(ResidentRecall::prepare(
                    recall_body("who owns billing"),
                    &caller,
                    &ctx,
                ));
                async {
                    while !directory.entered.load(Ordering::Acquire) {
                        assert!(
                            poll_once(recall.as_mut()).await.is_none(),
                            "cold open must park"
                        );
                        glommio::timer::sleep(Duration::from_millis(5)).await;
                    }
                }
                .or(async {
                    glommio::timer::sleep(Duration::from_secs(2)).await;
                    panic!("RECALL did not reach the cold credential open");
                })
                .await;
                let sibling = glommio::spawn_local(async { "sibling completed" }.in_current_span());
                assert_eq!(sibling.await, "sibling completed");
                assert!(
                    poll_once(recall.as_mut()).await.is_none(),
                    "RECALL is still parked"
                );
                assert_eq!(tenant_calls.load(Ordering::Relaxed), 0);
                if cancel {
                    drop(recall);
                    release.send(()).unwrap();
                    ResidentRecall::prepare(recall_body("next cue"), &caller, &ctx)
                        .or(async {
                            glommio::timer::sleep(Duration::from_secs(2)).await;
                            panic!("RECALL after cancellation stalled");
                        })
                        .await
                        .unwrap();
                    async {
                        loop {
                            let credentials = credentials.clone();
                            match brain_ops::dispatch::blocking_storage(move || {
                                credentials.list(NS)
                            })
                            .await
                            {
                                Ok(_) => break,
                                Err(
                                    brain_metadata::llm_credential::LlmCredentialError::StoresBusy,
                                ) => {
                                    glommio::timer::sleep(Duration::from_millis(5)).await;
                                }
                                Err(error) => panic!("opening the sibling store failed: {error}"),
                            }
                        }
                    }
                    .or(async {
                        glommio::timer::sleep(Duration::from_secs(2)).await;
                        panic!("the cancelled RECALL must release its credential slot");
                    })
                    .await;
                } else {
                    release.send(()).unwrap();
                    recall.await.unwrap();
                }
                assert_eq!(tenant_calls.load(Ordering::Relaxed), 1);
                assert_eq!(operator_calls.load(Ordering::Relaxed), 0);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

struct BusyTenantEmbedder {
    credentials: Arc<LlmCredentialAccess>,
}

impl std::fmt::Debug for BusyTenantEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BusyTenantEmbedder").finish_non_exhaustive()
    }
}

impl TenantEmbedderResolver for BusyTenantEmbedder {
    fn embedder_for(
        &self,
        namespace: &str,
        space: [u8; 16],
    ) -> Result<
        Option<Arc<dyn Dispatcher>>,
        brain_ops::embed_credential::TenantEmbedderResolutionError,
    > {
        use brain_metadata::llm_credential::LlmCredentialError;
        use brain_ops::embed_credential::TenantEmbedderResolutionError;
        use std::time::{Duration, Instant};

        let span = tracing::Span::current();
        let deadline = Instant::now() + Duration::from_secs(2);
        let finished = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|threads| {
            let (ready, started) = std::sync::mpsc::channel();
            let finished = &finished;
            let holder = threads.spawn(move || {
                span.in_scope(|| {
                    self.credentials.list(NS).unwrap();
                    ready.send(()).unwrap();
                    while !finished.load(Ordering::Acquire) && Instant::now() < deadline {
                        match self.credentials.list(NS) {
                            Ok(_) | Err(LlmCredentialError::StoresBusy) => {}
                            Err(error) => panic!("listing the competing tenant failed: {error}"),
                        }
                    }
                });
            });
            started.recv().unwrap();
            let refusal = loop {
                match self
                    .credentials
                    .resolve(namespace, space, CredentialPurpose::Embedding)
                {
                    Ok(_) if Instant::now() < deadline => std::thread::yield_now(),
                    Ok(_) => break Ok(None),
                    Err(error) => {
                        break Err(TenantEmbedderResolutionError::CredentialLookup(error))
                    }
                }
            };
            finished.store(true, Ordering::Release);
            holder.join().unwrap();
            assert!(
                matches!(
                    refusal,
                    Err(TenantEmbedderResolutionError::CredentialLookup(
                        LlmCredentialError::StoresBusy
                    ))
                ),
                "the occupied credential slot must refuse admission: {refusal:?}",
                refusal = refusal.as_ref().map(|_| ())
            );
            refusal
        })
    }
}

async fn assert_recall_admission_refusal(usage: EmbedUse) {
    use brain_core::{CacheConsumer, Ceiling, MemoryBudget};
    use std::num::{NonZeroU64, NonZeroUsize};

    let (fixture, operator_calls) = published_operator();
    let caller = fixture.caller(fixture.space(EXACT_SPACE), bits::FULL);
    let store = &fixture.context().executor.stores;
    let cache_bytes = brain_metadata::llm_credential::LlmCredentialDb::CACHE_BYTES;
    let budget = MemoryBudget::new(Ceiling::Sensed(
        NonZeroU64::new(cache_bytes as u64).unwrap(),
    ));
    let _grant = budget
        .reserve(CacheConsumer::LlmCredentialsPageCaches, cache_bytes as u64)
        .unwrap();
    let root = tempfile::tempdir().unwrap();
    let credentials = LlmCredentialAccess::new(
        Arc::new(brain_crypto::load_or_create(root.path()).unwrap()),
        Arc::new(ShardNamespaceDirectory::new(
            store.shared().clone(),
            store.catalog().clone(),
        )),
    )
    .with_admission(
        budget,
        NonZeroUsize::new(cache_bytes).unwrap(),
        NonZeroUsize::MIN,
    );
    store.admit_namespace(NS).unwrap();
    let busy_credentials = LlmCredentialAccess::new(
        Arc::new(brain_crypto::load_or_create(root.path()).unwrap()),
        Arc::new(ShardNamespaceDirectory::new(
            store.shared().clone(),
            store.catalog().clone(),
        )),
    )
    .with_admission(
        MemoryBudget::new(Ceiling::Sensed(
            NonZeroU64::new(cache_bytes as u64 * 2).unwrap(),
        )),
        NonZeroUsize::new(cache_bytes).unwrap(),
        NonZeroUsize::MIN,
    );
    let tenant_calls = Arc::new(AtomicUsize::new(0));
    let budget_resolver = StoreBackedTenantEmbedder {
        credentials: Arc::new(credentials),
        embedder: Arc::new(TaggedDispatcher {
            tag: 1.0,
            calls: tenant_calls.clone(),
        }),
    };

    for resolver in [
        Arc::new(BusyTenantEmbedder {
            credentials: Arc::new(busy_credentials),
        }) as Arc<dyn TenantEmbedderResolver>,
        Arc::new(budget_resolver),
    ] {
        let ctx = fixture
            .context()
            .clone()
            .with_tenant_embedder_resolver(Some(resolver));
        let result = match &usage {
            EmbedUse::Read => {
                ResidentRecall::prepare(recall_body("who owns billing"), &caller, &ctx)
                    .await
                    .map(drop)
            }
            EmbedUse::Write => embedder_for(
                &ctx,
                &caller.namespace,
                caller.space_id.into(),
                EmbedUse::Write,
            )
            .await
            .map(drop),
        };
        let error = result.expect_err("admission must refuse selection");
        assert!(matches!(error, OpError::Overloaded(_)), "{error}");
        assert_eq!(error.retry_after_ms(), Some(1000));
    }
    assert_eq!(operator_calls.load(Ordering::Relaxed), 0);
    assert_eq!(tenant_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn credential_store_recall_full_table_is_overloaded() {
    brain_ops::test_support::run_in_glommio(|| assert_recall_admission_refusal(EmbedUse::Read));
}

#[test]
fn credential_store_recall_write_full_table_is_overloaded() {
    brain_ops::test_support::run_in_glommio(|| assert_recall_admission_refusal(EmbedUse::Write));
}
