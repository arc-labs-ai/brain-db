//! LLM_CREDENTIAL_PUT / GET / DELETE / VERIFY handlers.
//!
//! A tenant registers their own provider key here and Brain's extraction and
//! HyPE stages bill to it. A deployment holds no key of its own, so this is
//! the only way a namespace becomes able to run the model derivation stages.
//!
//! # The namespace is the authenticated one
//!
//! Every handler keys off the namespace the caller's API key is bound to, not
//! anything in the request body, so a key can only ever register, read or
//! revoke its own tenant's credential.
//!
//! # A plaintext key only travels a confidential connection
//!
//! Registration is refused unless the connection is TLS, mTLS or loopback.
//! The seal protects the key at rest; refusing the request protects it in
//! flight, and accepting one over cleartext TCP would hand it to anyone on
//! the path — a worse exposure than the one sealing addresses.
//!
//! Registration also refuses an unknown dialect and an endpoint that is not
//! an absolute http(s) URL with a host, or that is http to anything but the
//! loopback.

use brain_metadata::llm_credential::CredentialWrite;
use brain_metadata::llm_credential::LlmCredentialError;
use brain_metadata::tables::llm_credential::{CredentialPurpose, ProviderKind};
use brain_metadata::tables::scope::DeclScope;

// Three of these four handlers take no request payload, and that is the
// contract rather than an omission. Which namespace a credential belongs to
// comes from the authenticated connection: `act_as` is resolved into the
// `RequestCaller` by the auth layer, upstream of dispatch, precisely so a
// handler cannot re-read the selector the client claimed. That leaves GET with
// nothing, and leaves DELETE and VERIFY with only `request_id`, which has no
// consumer here because the credential store is not behind the writer's
// idempotency cache. Only PUT carries values a handler acts on — the provider,
// the model and the key itself.
use brain_protocol::ops::llm_credential::{
    LlmCredentialDeleteResponse, LlmCredentialGetResponse, LlmCredentialPutRequest,
    LlmCredentialPutResponse, LlmCredentialVerifyResponse, LlmCredentialView, VerifyOutcome,
};

use crate::context::OpsContext;
use crate::dispatch::RequestCaller;
use crate::error::OpError;

const MIN_API_KEY_LEN: usize = 8;
/// These handlers serve the chat tier. The embedding tier has its own ops,
/// because a tenant may bring an embedding key but never an embedding model.
const PURPOSE: CredentialPurpose = CredentialPurpose::Chat;

/// Reach the credential store, or explain that this deployment has none.
fn credentials(
    ctx: &OpsContext,
) -> Result<&std::sync::Arc<brain_metadata::llm_credential::LlmCredentialAccess>, OpError> {
    ctx.llm_credentials
        .as_ref()
        .ok_or(OpError::CapabilityNotEnabled {
            capability: "llm_credential_store",
        })
}

fn storage_error(e: LlmCredentialError) -> OpError {
    OpError::Internal(format!("llm credential store: {e}"))
}

/// `LLM_CREDENTIAL_PUT` — register or replace this tenant's provider key.
///
/// # Errors
/// `Unauthorized` over a non-confidential connection; `InvalidRequest` for an
/// an unknown dialect, an invalid endpoint, an empty provider label or model,
/// or a key that is too short; `InvalidRequest` also covers an endpoint that
/// is not an absolute http(s) URL with a host, or that is http to anything but
/// the loopback;
/// `NotYetImplemented` `Internal` on a storage or sealing failure.
pub fn handle_llm_credential_put(
    req: LlmCredentialPutRequest,
    caller: &RequestCaller,
    ctx: &OpsContext,
) -> Result<LlmCredentialPutResponse, OpError> {
    if !caller.transport_confidential {
        return Err(OpError::Unauthorized(
            "registering an LLM provider key requires a TLS, mTLS or loopback connection: \
             the key would otherwise cross the network in cleartext"
                .to_string(),
        ));
    }

    let kind = ProviderKind::from_wire_name(req.kind.trim()).ok_or_else(|| {
        OpError::InvalidRequest(format!(
            "unsupported `kind` `{}`: expected one of openai, anthropic",
            req.kind
        ))
    })?;
    let provider = req.provider.trim();
    if provider.is_empty() {
        return Err(OpError::InvalidRequest(
            "`provider` must not be empty".into(),
        ));
    }
    let base_url = brain_llm::CheckedBaseUrl::new(provider, req.base_url.trim())
        .map_err(|e| OpError::InvalidRequest(e.to_string()))?;
    let model = req.model.trim();
    if model.is_empty() {
        return Err(OpError::InvalidRequest("`model` must not be empty".into()));
    }
    // Eight characters keeps the existing four-character fingerprint from
    // revealing most of an accepted key, while real provider keys and this
    // repository's placeholder fixtures are substantially longer.
    if req.api_key.len() < MIN_API_KEY_LEN {
        return Err(OpError::InvalidRequest(format!(
            "`api_key` must be at least {MIN_API_KEY_LEN} characters long"
        )));
    }
    // Surrounding whitespace on a key is almost always a copy-paste artifact.
    // It would seal verbatim and then fail upstream with an opaque 401 that
    // looks like a wrong key rather than a stray space.
    if req.api_key.trim() != req.api_key {
        return Err(OpError::InvalidRequest(
            "`api_key` has leading or trailing whitespace".into(),
        ));
    }

    let namespace = caller.namespace.as_str();
    let scope = DeclScope::base(namespace);
    let now = now_unix_nanos();

    let (status, replaced) = credentials(ctx)?
        .put(
            scope,
            CredentialWrite {
                purpose: PURPOSE,
                kind,
                provider,
                base_url: base_url.as_str(),
                model,
                api_key: &req.api_key,
            },
            now,
        )
        .map_err(storage_error)?;

    tracing::info!(
        target: "brain_ops::llm_credential",
        namespace,
        kind = %kind.as_str(),
        provider = %status.provider,
        base_url = %status.base_url,
        model = %status.model,
        replaced,
        "registered a tenant LLM provider credential",
    );

    Ok(LlmCredentialPutResponse {
        kind: status.kind.as_str().to_owned(),
        provider: status.provider,
        base_url: status.base_url,
        model: status.model,
        fingerprint: status.fingerprint,
        created_at_unix_nanos: status.created_at_unix_nanos,
        replaced,
    })
}

/// `LLM_CREDENTIAL_GET` — what this tenant has installed.
///
/// # Errors
/// `Internal` on a storage failure.
pub fn handle_llm_credential_get(
    caller: &RequestCaller,
    ctx: &OpsContext,
) -> Result<LlmCredentialGetResponse, OpError> {
    let namespace = caller.namespace.as_str();
    let scope = DeclScope::base(namespace);

    let found = credentials(ctx)?
        .get_exact(scope, PURPOSE)
        .map_err(storage_error)?
        .map(|status| LlmCredentialView {
            kind: status.kind.as_str().to_owned(),
            provider: status.provider,
            base_url: status.base_url,
            model: status.model,
            fingerprint: status.fingerprint,
            created_at_unix_nanos: status.created_at_unix_nanos,
            // Resolution is at the namespace today, so an answer is always
            // the scope's own. This turns true once a space-scoped read can
            // fall back to the tenant's key.
            inherited: false,
        });

    Ok(LlmCredentialGetResponse { credential: found })
}

/// `LLM_CREDENTIAL_DELETE` — revoke this tenant's key.
///
/// # Errors
/// `Internal` on a storage failure.
pub fn handle_llm_credential_delete(
    caller: &RequestCaller,
    ctx: &OpsContext,
) -> Result<LlmCredentialDeleteResponse, OpError> {
    let namespace = caller.namespace.as_str();
    let scope = DeclScope::base(namespace);

    let existed = credentials(ctx)?
        .delete(scope, PURPOSE)
        .map_err(storage_error)?;

    if existed {
        tracing::info!(
            target: "brain_ops::llm_credential",
            namespace,
            "revoked a tenant LLM provider credential",
        );
    }

    Ok(LlmCredentialDeleteResponse { existed })
}

/// `LLM_CREDENTIAL_VERIFY` — exercise the registered key against its provider.
///
/// Reports an outcome rather than failing, because every result here is
/// information the tenant asked for: a rejected key is a successful
/// verification that says the key is bad.
///
/// # Errors
/// `Internal` on a storage failure.
pub async fn handle_llm_credential_verify(
    caller: &RequestCaller,
    ctx: &OpsContext,
) -> Result<LlmCredentialVerifyResponse, OpError> {
    let namespace = caller.namespace.as_str();

    let Some(status) = credentials(ctx)?
        .resolve(
            namespace,
            brain_metadata::tables::scope::SPACE_BASE,
            PURPOSE,
        )
        .map_err(storage_error)?
    else {
        return Ok(LlmCredentialVerifyResponse {
            outcome: VerifyOutcome::NoCredential,
            provider: None,
            model: None,
            detail: None,
        });
    };

    // Verification goes through the same resolver derivation uses, so a pass
    // here means the path extraction will take actually works. Probing the
    // provider independently could pass while derivation still failed.
    let Some(resolver) = ctx.llm_credential_resolver.as_ref() else {
        return Ok(LlmCredentialVerifyResponse {
            outcome: VerifyOutcome::Unreachable,
            provider: Some(status.provider),
            model: Some(status.model),
            detail: Some("this shard has no credential resolver wired".into()),
        });
    };

    let outcome = match resolver.client_for(namespace, Some(&status.model)).await {
        brain_llm::CredentialOutcome::Ready(c) => probe(c.client, &status.model).await,
        brain_llm::CredentialOutcome::Missing => (VerifyOutcome::NoCredential, None),
        brain_llm::CredentialOutcome::Unavailable => (
            VerifyOutcome::Unreachable,
            Some("the credential could not be resolved right now".to_string()),
        ),
    };

    Ok(LlmCredentialVerifyResponse {
        outcome: outcome.0,
        provider: Some(status.provider),
        model: Some(status.model),
        detail: outcome.1,
    })
}

/// Smallest output budget that can still come back as readable content.
///
/// Not 1. A one-token budget is spent before the model emits any text, so the
/// provider answers 200 with an empty content list and the decode fails -- the
/// key and the model are both fine and VERIFY reports a problem anyway. The
/// budget has to clear whatever the model spends before its first visible
/// token, so this is a floor, not a target: the probe stops at the budget
/// either way and the cost difference is a few tokens.
const PROBE_MAX_TOKENS: u32 = 16;

// Enforced here rather than in a test: a budget of 1 makes VERIFY report a
// working credential as broken, and that is a property of the constant, so it
// should fail the build rather than a test run.
const _: () = assert!(
    PROBE_MAX_TOKENS > 1,
    "a one-token probe cannot return text, so VERIFY would misreport a working key"
);

/// The cheapest call that proves a key works: one tiny completion.
async fn probe(
    client: std::sync::Arc<dyn brain_llm::LlmClient>,
    model: &str,
) -> (VerifyOutcome, Option<String>) {
    use brain_llm::{LlmError, LlmRequest};

    let mut request = LlmRequest::new(model.to_string(), "ping");
    request.max_tokens = PROBE_MAX_TOKENS;
    request.timeout = std::time::Duration::from_secs(10);

    match client.complete(request).await {
        Ok(_) => (VerifyOutcome::Ok, None),
        Err(LlmError::Auth { provider }) => (
            VerifyOutcome::Unauthorized,
            Some(format!("provider `{provider}` rejected the key")),
        ),
        Err(LlmError::ProviderError { status, message }) if status == 401 || status == 403 => {
            (VerifyOutcome::Unauthorized, Some(message))
        }
        // A provider reports an unknown or unentitled model as a bad request,
        // which is a different fix for the tenant than a bad key.
        Err(LlmError::ProviderError { status, message }) if status == 404 || status == 400 => {
            (VerifyOutcome::ModelUnavailable, Some(message))
        }
        Err(other) => (VerifyOutcome::Unreachable, Some(other.to_string())),
    }
}

fn now_unix_nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
}
