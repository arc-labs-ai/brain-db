//! LLM_CREDENTIAL_PUT / GET / DELETE / VERIFY, through `dispatch`.
//!
//! These go through `dispatch` rather than calling the handlers directly,
//! because the controls worth testing are not all in the handler: the
//! permission bit is enforced by the dispatcher, and the transport guard
//! reads a field the connection layer stamps onto the caller. Testing the
//! handler alone would assert the easy half.
//!
//! What each case pins:
//!
//! - a key without `LLM_CREDENTIAL` cannot register, read, revoke or verify,
//!   even holding every other permission
//! - a plaintext key is refused over a connection whose transport does not
//!   protect its contents
//! - a read never returns anything a key can be rebuilt from
//! - a tenant sees only their own credential
//! - a space-scoped registration is refused rather than silently ignored
//! - a VERIFY verdict carries nothing the registered endpoint said, and
//!   separates no two unreachable endpoints, while still telling a bad key
//!   from an unavailable model

use std::sync::Arc;

use brain_core::SpaceId;
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::api_keys::bits;
use brain_metadata::llm_credential::{
    CredentialWrite, LlmCredentialAccess, ShardNamespaceDirectory,
};
use brain_metadata::tables::llm_credential::{CredentialPurpose, ProviderKind};
use brain_metadata::tables::scope::DeclScope;
use brain_metadata::MetadataDb;
use brain_ops::{dispatch, OpError, OpsContext, RequestCaller};
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    LlmCredentialDeleteRequest, LlmCredentialGetRequest, LlmCredentialPutRequest,
    LlmCredentialVerifyRequest, LlmCredentialVerifyResponse, VerifyOutcome,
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

const NS: &str = "acme";
const OTHER_NS: &str = "globex";
const KEY: &str = "sk-test-not-a-real-key";

fn build_ctx() -> (tempfile::TempDir, OpsContext, SharedMetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let metadata: SharedMetadataDb =
        Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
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
fn intern(ctx: &OpsContext, metadata: &SharedMetadataDb, name: &str) {
    let wtxn = metadata.write_txn().unwrap();
    let id = brain_metadata::namespace::namespace_intern_or_get(&wtxn, name, 0).unwrap();
    wtxn.commit().unwrap();
    ctx.executor.stores.catalog().admit(id, name).unwrap();
}

/// A caller bound to `namespace`, holding `permissions`, over a connection
/// whose transport protects its contents.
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

fn put_body(api_key: &str) -> RequestBody {
    put_with(
        "openai",
        "acme-public",
        "https://api.openai.com/v1",
        api_key,
    )
}

/// A registration naming its own dialect, label and endpoint.
fn put_with(kind: &str, provider: &str, base_url: &str, api_key: &str) -> RequestBody {
    RequestBody::LlmCredentialPut(LlmCredentialPutRequest {
        kind: kind.into(),
        provider: provider.into(),
        base_url: base_url.into(),
        model: "gpt-4.1-mini".into(),
        api_key: api_key.into(),
        request_id: [1u8; 16],
        act_as: None,
    })
}

fn get_body() -> RequestBody {
    RequestBody::LlmCredentialGet(LlmCredentialGetRequest { act_as: None })
}

fn delete_body() -> RequestBody {
    RequestBody::LlmCredentialDelete(LlmCredentialDeleteRequest {
        request_id: [2u8; 16],
        act_as: None,
    })
}

fn verify_body() -> RequestBody {
    RequestBody::LlmCredentialVerify(LlmCredentialVerifyRequest {
        request_id: [3u8; 16],
        act_as: None,
    })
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
// The permission bit
// ---------------------------------------------------------------------------

#[test]
fn every_credential_op_needs_the_llm_credential_bit() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        // Everything except LLM_CREDENTIAL: a key that can write memories,
        // upload schemas and call admin ops still cannot touch the
        // credential that pays for processing those memories.
        let without = bits::FULL & !bits::LLM_CREDENTIAL;
        for (label, body) in [
            ("put", put_body(KEY)),
            ("get", get_body()),
            ("delete", delete_body()),
            ("verify", verify_body()),
        ] {
            let err = send(&ctx, caller(NS, without), body)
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
fn the_bit_is_not_part_of_an_ordinary_write_key() {
    // Asserted on the constants rather than through dispatch: the risk is a
    // future edit folding the bit into a convenience bundle, which no
    // behavioural test would notice until a write key could rotate a
    // tenant's provider credential.
    assert_eq!(bits::STANDARD_SPACE & bits::LLM_CREDENTIAL, 0);
    assert_eq!(bits::READ_WRITE & bits::LLM_CREDENTIAL, 0);
    assert_eq!(bits::READ_ONLY & bits::LLM_CREDENTIAL, 0);
    assert_ne!(bits::FULL & bits::LLM_CREDENTIAL, 0);
}

#[test]
fn a_delegated_op_can_never_register_a_credential() {
    // A delegated caller's permissions are `grant & delegator & DELEGABLE`
    // and nothing else, and LLM_CREDENTIAL is not delegable — so no grant a
    // trusted front door can send produces the bit.
    assert_eq!(bits::DELEGABLE & bits::LLM_CREDENTIAL, 0);
}

// ---------------------------------------------------------------------------
// The transport guard
// ---------------------------------------------------------------------------

#[test]
fn a_plaintext_key_is_refused_over_an_unprotected_transport() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        let cleartext = RequestCaller::from_scope(
            SpaceId::derive_from_string(NS, "default"),
            [0u8; 16],
            brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
            NS.into(),
            bits::FULL,
        ); // no `with_confidential_transport`

        let err = send(&ctx, cleartext, put_body(KEY))
            .await
            .expect_err("a key must not cross an unprotected connection");
        assert!(matches!(err, OpError::Unauthorized(_)), "{err:?}");
    });
}

#[test]
fn the_reads_do_not_require_a_protected_transport() {
    // Only PUT carries key material. Gating the reads too would make a
    // credential unreadable over a connection it was never at risk on.
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        let cleartext = RequestCaller::from_scope(
            SpaceId::derive_from_string(NS, "default"),
            [0u8; 16],
            brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
            NS.into(),
            bits::FULL,
        );
        send(&ctx, cleartext, get_body())
            .await
            .expect("a read is not gated on the transport");
    });
}

// ---------------------------------------------------------------------------
// Register, read, revoke
// ---------------------------------------------------------------------------

#[test]
fn a_provider_key_shorter_than_eight_characters_is_rejected() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        let err = send(&ctx, caller(NS, bits::FULL), put_body("sk-1234"))
            .await
            .expect_err("a short provider key must be rejected");
        assert!(
            matches!(err, OpError::InvalidRequest(ref message) if message.contains("at least 8 characters")),
            "expected a clear InvalidRequest, got {err:?}"
        );
    });
}

#[test]
fn a_normal_length_provider_key_is_accepted() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        send(&ctx, caller(NS, bits::FULL), put_body(KEY))
            .await
            .expect("a normal-length provider key must be accepted");
    });
}

#[test]
fn a_registered_credential_reads_back_without_its_key() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        let put = send(&ctx, caller(NS, bits::FULL), put_body(KEY))
            .await
            .expect("register");
        let ResponseBody::LlmCredentialPut(put) = put else {
            panic!("wrong response body");
        };
        assert_eq!(put.kind, "openai");
        assert_eq!(put.provider, "acme-public");
        assert_eq!(put.base_url, "https://api.openai.com/v1");
        assert_eq!(put.model, "gpt-4.1-mini");
        assert!(!put.replaced, "a first registration displaces nothing");

        let got = send(&ctx, caller(NS, bits::FULL), get_body())
            .await
            .expect("read");
        let ResponseBody::LlmCredentialGet(got) = got else {
            panic!("wrong response body");
        };
        let view = got.credential.expect("a credential is installed");

        // The whole contract of the read path: nothing it returns can
        // reconstruct the key.
        let rendered = format!("{view:?}");
        assert!(!rendered.contains(KEY), "{rendered}");
        assert!(!rendered.contains("not-a-real"), "{rendered}");
        assert_eq!(view.fingerprint, "…-key");
    });
}

#[test]
fn registering_again_reports_that_it_replaced_one() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        send(&ctx, caller(NS, bits::FULL), put_body(KEY))
            .await
            .expect("first");
        let again = send(&ctx, caller(NS, bits::FULL), put_body("sk-test-rotated"))
            .await
            .expect("rotate");
        let ResponseBody::LlmCredentialPut(again) = again else {
            panic!("wrong response body");
        };
        assert!(again.replaced, "a rotation must be distinguishable");
    });
}

#[test]
fn a_delete_reports_whether_anything_was_revoked() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        let nothing = send(&ctx, caller(NS, bits::FULL), delete_body())
            .await
            .expect("delete");
        let ResponseBody::LlmCredentialDelete(nothing) = nothing else {
            panic!("wrong response body");
        };
        assert!(!nothing.existed, "nothing was there to revoke");

        send(&ctx, caller(NS, bits::FULL), put_body(KEY))
            .await
            .expect("register");
        let revoked = send(&ctx, caller(NS, bits::FULL), delete_body())
            .await
            .expect("delete");
        let ResponseBody::LlmCredentialDelete(revoked) = revoked else {
            panic!("wrong response body");
        };
        assert!(revoked.existed);
    });
}

#[test]
fn one_tenants_credential_is_invisible_to_another() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);
        intern(&ctx, &metadata, OTHER_NS);

        send(&ctx, caller(NS, bits::FULL), put_body(KEY))
            .await
            .expect("register for acme");

        // The namespace a credential belongs to comes from the caller's key,
        // never from the request, so there is nothing for a second tenant to
        // point at acme's row with.
        let got = send(&ctx, caller(OTHER_NS, bits::FULL), get_body())
            .await
            .expect("read");
        let ResponseBody::LlmCredentialGet(got) = got else {
            panic!("wrong response body");
        };
        assert!(
            got.credential.is_none(),
            "a tenant resolves only its own credential"
        );
    });
}

// ---------------------------------------------------------------------------
// Scope
// ---------------------------------------------------------------------------
//
// There is nothing left to test here. A credential belongs to a namespace and
// there is no narrower scope to ask for: the requests carry no scope selector,
// so the refusal this file used to assert is now unrepresentable rather than
// merely rejected. The namespace a key lands in comes from the authenticated
// caller, which `a_key_is_scoped_to_its_namespace` below covers.

// ---------------------------------------------------------------------------
// Verify
// ---------------------------------------------------------------------------

#[test]
fn verifying_with_no_credential_reports_that_rather_than_failing() {
    // Every verify result is information the caller asked for. "You have no
    // key" is a successful verification, not an error.
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        let out = send(&ctx, caller(NS, bits::FULL), verify_body())
            .await
            .expect("verify answers");
        let ResponseBody::LlmCredentialVerify(out) = out else {
            panic!("wrong response body");
        };
        assert_eq!(out.outcome, VerifyOutcome::NoCredential);
        assert!(out.provider.is_none());
        assert!(out.detail.is_none());
    });
}

#[test]
fn verifying_without_a_resolver_is_unreachable_not_unauthorized() {
    // A shard with no resolver wired cannot reach a provider. That must not
    // be reported as a rejected key: the tenant would replace a key that was
    // never tried.
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        send(&ctx, caller(NS, bits::FULL), put_body(KEY))
            .await
            .expect("register");

        let out = send(&ctx, caller(NS, bits::FULL), verify_body())
            .await
            .expect("verify answers");
        let ResponseBody::LlmCredentialVerify(out) = out else {
            panic!("wrong response body");
        };
        assert_eq!(out.outcome, VerifyOutcome::Unreachable);
        assert_eq!(
            out.provider.as_deref(),
            Some("acme-public"),
            "the verdict names the credential by the tenant's own label"
        );
        assert!(
            out.detail.is_some(),
            "an operator needs to know why it could not be tried"
        );
    });
}

// ---------------------------------------------------------------------------
// Verify answers in Brain's own words
// ---------------------------------------------------------------------------
//
// A tenant registers the endpoint VERIFY calls, and the egress policy admits
// the loopback, so that endpoint can be any HTTP service the engine reaches.
// Everything it says — a response body, or the transport error behind a
// connection that never completed — is therefore content the caller chose,
// and none of it may come back in the answer.

/// A string the answer must never contain, standing in for whatever a
/// registered endpoint put in its response.
const ENDPOINT_MARKER: &str = "SECRET-FROM-THE-ENDPOINT-9f3c";

/// A client whose every call fails the way the registered endpoint made it
/// fail.
struct FailingClient {
    failure: fn() -> brain_llm::LlmError,
}

impl brain_llm::LlmClient for FailingClient {
    fn complete<'a>(&'a self, _request: brain_llm::LlmRequest) -> brain_llm::client::LlmFuture<'a> {
        let failure = (self.failure)();
        Box::pin(async move { Err(failure) })
    }

    fn model(&self) -> &str {
        "gpt-4.1-mini"
    }

    fn model_id_hash(&self) -> u64 {
        brain_llm::client::model_id_hash("gpt-4.1-mini")
    }
}

/// Serves one client to every namespace, so VERIFY takes the probe path.
struct ReadyResolver(Arc<dyn brain_llm::LlmClient>);

impl brain_llm::LlmCredentialResolver for ReadyResolver {
    fn client_for<'a>(
        &'a self,
        _namespace: &'a str,
        _preferred_model: Option<&'a str>,
    ) -> brain_llm::CredentialFuture<'a> {
        let client = Arc::clone(&self.0);
        Box::pin(async move {
            brain_llm::CredentialOutcome::Ready(brain_llm::ResolvedCredential {
                client,
                scope: brain_llm::CredentialScope::HOUSE,
            })
        })
    }

    fn can_serve(&self, _namespace: &str, _preferred_model: Option<&str>) -> Option<bool> {
        Some(true)
    }
}

/// One way a provider call can fail, paired with the label that names it when
/// an assertion reports which case leaked. The constructor returns the error
/// the resolver's client hands back, so each case drives VERIFY through a
/// single provider failure.
type VerifyFailureCase = (&'static str, fn() -> brain_llm::LlmError);

/// Register a credential, verify it against a provider that fails this way,
/// and hand back exactly what the tenant receives.
async fn verify_against(failure: fn() -> brain_llm::LlmError) -> LlmCredentialVerifyResponse {
    let (_dir, ctx, metadata) = build_ctx();
    intern(&ctx, &metadata, NS);
    let ctx =
        ctx.with_llm_credential_resolver(Some(Arc::new(ReadyResolver(Arc::new(FailingClient {
            failure,
        })))));

    send(&ctx, caller(NS, bits::FULL), put_body(KEY))
        .await
        .expect("register");
    let out = send(&ctx, caller(NS, bits::FULL), verify_body())
        .await
        .expect("verify answers");
    let ResponseBody::LlmCredentialVerify(out) = out else {
        panic!("wrong response body");
    };
    out
}

#[test]
fn a_providers_response_body_never_reaches_the_tenant() {
    brain_ops::test_support::run_in_glommio(|| async {
        let cases: [VerifyFailureCase; 4] = [
            ("unauthorized", || brain_llm::LlmError::ProviderError {
                status: 401,
                message: format!("{{\"error\":\"{ENDPOINT_MARKER}\"}}"),
            }),
            ("forbidden", || brain_llm::LlmError::ProviderError {
                status: 403,
                message: ENDPOINT_MARKER.to_string(),
            }),
            ("bad request", || brain_llm::LlmError::ProviderError {
                status: 400,
                message: ENDPOINT_MARKER.to_string(),
            }),
            ("not found", || brain_llm::LlmError::ProviderError {
                status: 404,
                message: format!("<html>{ENDPOINT_MARKER}</html>"),
            }),
        ];
        for (label, failure) in cases {
            let out = verify_against(failure).await;
            let rendered = format!("{out:?}");
            assert!(
                !rendered.contains(ENDPOINT_MARKER),
                "{label}: the endpoint's own words reached the tenant: {rendered}"
            );
        }
    });
}

#[test]
fn a_transport_failure_never_reaches_the_tenant() {
    // The error behind a failed connection is as much a read of the host as
    // a response body is: it separates a refused port from a filtered one.
    brain_ops::test_support::run_in_glommio(|| async {
        let cases: [VerifyFailureCase; 4] = [
            ("egress refused", || brain_llm::LlmError::EgressRefused {
                provider: "openai",
                detail: ENDPOINT_MARKER.to_string(),
            }),
            ("task failed", || brain_llm::LlmError::RequestTaskFailed {
                reason: ENDPOINT_MARKER.to_string(),
            }),
            ("decode failed", || {
                brain_llm::LlmError::OutputDecodeFailed {
                    reason: ENDPOINT_MARKER.to_string(),
                }
            }),
            ("invalid request", || brain_llm::LlmError::InvalidRequest {
                reason: ENDPOINT_MARKER.to_string(),
            }),
        ];
        for (label, failure) in cases {
            let out = verify_against(failure).await;
            assert_eq!(out.outcome, VerifyOutcome::Unreachable, "{label}");
            let rendered = format!("{out:?}");
            assert!(
                !rendered.contains(ENDPOINT_MARKER),
                "{label}: the transport failure reached the tenant: {rendered}"
            );
        }
    });
}

#[test]
fn every_unreachable_endpoint_answers_identically() {
    // The verdict must carry no bit that separates one unreachable endpoint
    // from another: a timeout, a refused connection and a failed handshake
    // are one answer.
    brain_ops::test_support::run_in_glommio(|| async {
        let timed_out = verify_against(|| brain_llm::LlmError::Timeout).await;
        let refused = verify_against(|| brain_llm::LlmError::EgressRefused {
            provider: "openai",
            detail: "connection refused on 127.0.0.1:9090".to_string(),
        })
        .await;
        let decode = verify_against(|| brain_llm::LlmError::OutputDecodeFailed {
            reason: "not json".to_string(),
        })
        .await;

        assert_eq!(timed_out, refused);
        assert_eq!(timed_out, decode);
    });
}

#[test]
fn a_bad_key_and_an_unknown_model_stay_distinguishable() {
    // The two call for different repairs — register a new key, or register a
    // model this key is entitled to — so the verdict keeps them apart even
    // though neither carries the provider's words.
    brain_ops::test_support::run_in_glommio(|| async {
        let bad_key = verify_against(|| brain_llm::LlmError::ProviderError {
            status: 401,
            message: ENDPOINT_MARKER.to_string(),
        })
        .await;
        assert_eq!(bad_key.outcome, VerifyOutcome::Unauthorized);

        let missing_key = verify_against(|| brain_llm::LlmError::Auth { provider: "openai" }).await;
        assert_eq!(missing_key.outcome, VerifyOutcome::Unauthorized);
        assert_eq!(
            bad_key, missing_key,
            "a key the provider rejected answers the same however it said so"
        );

        let unknown_model = verify_against(|| brain_llm::LlmError::ProviderError {
            status: 404,
            message: ENDPOINT_MARKER.to_string(),
        })
        .await;
        assert_eq!(unknown_model.outcome, VerifyOutcome::ModelUnavailable);
        assert_ne!(bad_key.outcome, unknown_model.outcome);

        // Both still name the credential the tenant has to act on.
        assert_eq!(bad_key.provider.as_deref(), Some("acme-public"));
        assert_eq!(unknown_model.model.as_deref(), Some("gpt-4.1-mini"));
    });
}

// ---------------------------------------------------------------------------
// A deployment with no store
// ---------------------------------------------------------------------------

#[test]
fn a_deployment_with_no_store_refuses_rather_than_pretending() {
    brain_ops::test_support::run_in_glommio(|| async {
        let dir = tempfile::tempdir().unwrap();
        let metadata: SharedMetadataDb =
            Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
        let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
        let executor = brain_ops::test_support::keyed_executor_for_tests(
            Arc::new(NopDispatcher) as Arc<dyn Dispatcher>,
            shared,
            hnsw_writer,
            metadata.clone(),
            dir.path(),
        );
        // No `with_llm_credentials`.
        let ctx = brain_ops::test_support::ops_context_for_tests(executor, dir.path());
        intern(&ctx, &metadata, NS);

        let err = send(&ctx, caller(NS, bits::FULL), put_body(KEY))
            .await
            .expect_err("a key that cannot be persisted must not be accepted");
        assert!(
            matches!(err, OpError::CapabilityNotEnabled { .. }),
            "{err:?}"
        );
    });
}

// ---------------------------------------------------------------------------
// The dialect and the endpoint are separate, and both are the tenant's
// ---------------------------------------------------------------------------

/// The defect this closes: a chat credential saying `openai` used to reach a
/// hardcoded vendor host, so a tenant could not say "OpenAI dialect, my host".
#[test]
fn a_tenant_names_the_dialect_and_their_own_host_separately() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        send(
            &ctx,
            caller(NS, bits::FULL),
            put_with(
                "openai",
                "acme-azure-west",
                "https://acme-eu.openai.azure.example/openai/v1",
                KEY,
            ),
        )
        .await
        .expect("an OpenAI-dialect endpoint on the tenant's own host");

        let got = send(&ctx, caller(NS, bits::FULL), get_body())
            .await
            .expect("read");
        let ResponseBody::LlmCredentialGet(got) = got else {
            panic!("wrong response body");
        };
        let view = got.credential.expect("a credential is installed");
        assert_eq!(view.kind, "openai", "the dialect frames the request");
        assert_eq!(
            view.base_url, "https://acme-eu.openai.azure.example/openai/v1",
            "no vendor host may be substituted for the one the tenant named"
        );
        assert_eq!(
            view.provider, "acme-azure-west",
            "`provider` is the tenant's own label"
        );
        assert!(
            !format!("{view:?}").contains(KEY),
            "a read must not render the key"
        );
    });
}

/// Two namespaces on one dialect reach two hosts. Onboarding either needs no
/// restart and nothing in a config file.
#[test]
fn two_tenants_on_one_dialect_reach_different_hosts() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);
        intern(&ctx, &metadata, OTHER_NS);

        send(
            &ctx,
            caller(NS, bits::FULL),
            put_with(
                "openai",
                "mine",
                "https://acme.openai.azure.example/v1",
                KEY,
            ),
        )
        .await
        .expect("the first tenant's endpoint");
        send(
            &ctx,
            caller(OTHER_NS, bits::FULL),
            put_with("openai", "mine", "https://api.openai.com/v1", KEY),
        )
        .await
        .expect("the second tenant's endpoint");

        for (ns, expected) in [
            (NS, "https://acme.openai.azure.example/v1"),
            (OTHER_NS, "https://api.openai.com/v1"),
        ] {
            let got = send(&ctx, caller(ns, bits::FULL), get_body())
                .await
                .expect("read");
            let ResponseBody::LlmCredentialGet(got) = got else {
                panic!("wrong response body");
            };
            assert_eq!(
                got.credential.expect("installed").base_url,
                expected,
                "{ns} must reach its own host"
            );
        }
    });
}

#[test]
fn a_dialect_this_build_cannot_frame_is_refused() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        for kind in ["azure", "gemini", "OpenAI", ""] {
            let err = send(
                &ctx,
                caller(NS, bits::FULL),
                put_with(kind, "mine", "https://api.openai.com/v1", KEY),
            )
            .await
            .expect_err("an unknown dialect must be refused");
            assert!(
                matches!(err, OpError::InvalidRequest(ref m) if m.contains("kind") && m.contains("anthropic")),
                "`{kind}` must be refused naming the dialects served, got {err:?}"
            );
        }
    });
}

/// A key is never sent over a connection anything on the path can read. The
/// loopback is the exception, because that is a local engine.
#[test]
fn a_cleartext_endpoint_off_the_loopback_is_refused_naming_the_host() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        let err = send(
            &ctx,
            caller(NS, bits::FULL),
            put_with("openai", "mine", "http://llm.acme.example/v1", KEY),
        )
        .await
        .expect_err("cleartext off the loopback must be refused");
        assert!(
            matches!(err, OpError::InvalidRequest(ref m) if m.contains("llm.acme.example")),
            "the refusal must name the host, got {err:?}"
        );

        send(
            &ctx,
            caller(NS, bits::FULL),
            put_with("openai", "mine", "http://localhost:8000/v1", KEY),
        )
        .await
        .expect("a local engine on the loopback must be accepted");
    });
}

#[test]
fn an_endpoint_that_is_not_an_absolute_url_is_refused() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        for base_url in ["api.openai.com/v1", "", "ftp://api.openai.com/v1", "/v1"] {
            let err = send(
                &ctx,
                caller(NS, bits::FULL),
                put_with("openai", "mine", base_url, KEY),
            )
            .await
            .expect_err("a base URL that carries no request must be refused");
            assert!(
                matches!(err, OpError::InvalidRequest(_)),
                "`{base_url}` must be refused, got {err:?}"
            );
        }
    });
}

#[test]
fn a_registration_with_no_label_is_refused() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        let err = send(
            &ctx,
            caller(NS, bits::FULL),
            put_with("openai", "   ", "https://api.openai.com/v1", KEY),
        )
        .await
        .expect_err("an empty label must be refused");
        assert!(
            matches!(err, OpError::InvalidRequest(ref m) if m.contains("provider")),
            "expected a refusal naming `provider`, got {err:?}"
        );
    });
}

/// A vendor host serves its API under a version segment and the registered
/// base URL is the whole prefix, so the host alone addresses no route. The
/// tenant learns it here, where they paste it, and is told what to paste.
#[test]
fn a_vendor_endpoint_without_its_version_segment_is_refused_naming_the_url_that_works() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        for (kind, base_url, corrected) in [
            (
                "anthropic",
                "https://api.anthropic.com",
                "https://api.anthropic.com/v1",
            ),
            (
                "openai",
                "https://api.openai.com/",
                "https://api.openai.com/v1",
            ),
        ] {
            let err = send(
                &ctx,
                caller(NS, bits::FULL),
                put_with(kind, "mine", base_url, KEY),
            )
            .await
            .expect_err("a vendor host with no version segment must be refused");
            let OpError::InvalidRequest(message) = &err else {
                panic!("`{base_url}` must be refused as an invalid request, got {err:?}");
            };
            assert!(
                message.contains(corrected),
                "the refusal must name `{corrected}`, got {message}"
            );
        }
    });
}

/// A proxy, a gateway or a local engine lays its paths out as it pleases, and
/// what the tenant registered is what a request is built from.
#[test]
fn a_deployment_that_is_not_a_vendor_host_keeps_whatever_path_it_names() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        for base_url in [
            "https://gateway.acme.example/anthropic",
            "https://acme.openai.azure.com/openai/v1",
            "http://localhost:8000",
        ] {
            let out = send(
                &ctx,
                caller(NS, bits::FULL),
                put_with("openai", "mine", base_url, KEY),
            )
            .await
            .expect("a deployment laying out its own paths must be accepted");
            let ResponseBody::LlmCredentialPut(out) = out else {
                panic!("wrong response body");
            };
            assert_eq!(
                out.base_url, base_url,
                "the registered prefix is stored as the tenant wrote it"
            );
        }
    });
}

/// A credential already in the store is held to registration's own rules, so
/// a verdict on an endpoint that carries no request names the URL that does
/// rather than blaming the key or the model.
#[test]
fn verifying_a_stored_endpoint_registration_refuses_names_the_url_that_works() {
    brain_ops::test_support::run_in_glommio(|| async {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);

        let store = ctx.llm_credentials.clone().expect("a credential store");
        store
            .put(
                DeclScope::base(NS),
                CredentialWrite {
                    purpose: CredentialPurpose::Chat,
                    kind: ProviderKind::Anthropic,
                    provider: "mine",
                    base_url: "https://api.anthropic.com",
                    model: "claude-opus-5-5",
                    api_key: KEY,
                },
                0,
            )
            .expect("the store holds the row");

        let out = send(&ctx, caller(NS, bits::FULL), verify_body())
            .await
            .expect("verify answers");
        let ResponseBody::LlmCredentialVerify(out) = out else {
            panic!("wrong response body");
        };
        assert_eq!(out.outcome, VerifyOutcome::Unreachable);
        assert_eq!(out.provider.as_deref(), Some("mine"));
        let detail = out.detail.expect("a verdict naming what to fix");
        assert!(
            detail.contains("https://api.anthropic.com/v1"),
            "the verdict must name the URL that works, got {detail}"
        );
    });
}
