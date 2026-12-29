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
//! PUT is refused unless the connection is TLS, mTLS or loopback.
//! The seal protects the key at rest; refusing the request protects it in
//! flight, and accepting one over cleartext TCP would hand it to anyone on
//! the path — a worse exposure than the one sealing addresses.
//!
//! # A stored key only goes to the host it was registered for
//!
//! A PUT without a key changes only the model: the dialect, label and
//! canonical Base URL must equal the stored row, checked and written in one
//! store transaction, and the sealed key is retained. Anything else without a
//! key is `LlmCredentialBaseUrlKeyRequired`.
//!
//! # VERIFY answers in Brain's own words
//!
//! VERIFY checks the stored row against its provider under Brain's egress
//! policy and reports one typed outcome. `detail` is drawn from a fixed set,
//! or is the refusal a stored endpoint meets under the current URL rules; the
//! provider's response body and transport error text never reach the caller.

use brain_llm::{probe_chat_credential, ChatProbeDialect, CheckedBaseUrl, CredentialProbeOutcome};
use brain_metadata::llm_credential::{ChatModelUpdate, CredentialWrite};
use brain_metadata::tables::llm_credential::{CredentialPurpose, ProviderKind};
use brain_metadata::tables::scope::DeclScope;

use brain_protocol::ops::llm_credential::{
    LlmCredentialDeleteResponse, LlmCredentialGetResponse, LlmCredentialPutRequest,
    LlmCredentialPutResponse, LlmCredentialVerifyResponse, LlmCredentialView, VerifyOutcome,
};

use crate::context::OpsContext;
use crate::dispatch::{blocking_storage, RequestCaller};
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

/// Register, rotate, or update the model of the namespace's chat credential.
///
/// # Errors
/// Returns `Unauthorized` over a non-confidential connection, `InvalidRequest`
/// for invalid fields or a refused endpoint, and
/// `LlmCredentialBaseUrlKeyRequired` for keyless registration or a mismatched
/// provider identity. Storage and sealing errors propagate.
pub async fn handle_llm_credential_put(
    req: LlmCredentialPutRequest,
    caller: &RequestCaller,
    ctx: &OpsContext,
) -> Result<LlmCredentialPutResponse, OpError> {
    if !caller.transport_confidential {
        return Err(OpError::Unauthorized(
            "updating an LLM provider credential requires a TLS, mTLS or loopback connection"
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
    let base_url = CheckedBaseUrl::new(provider, &req.base_url)
        .map_err(|e| OpError::InvalidRequest(e.to_string()))?;
    let model = req.model.trim();
    if model.is_empty() {
        return Err(OpError::InvalidRequest("`model` must not be empty".into()));
    }
    if let Some(key) = &req.api_key {
        validate_api_key(key)?;
    }

    let namespace = caller.namespace.as_str();
    let store_namespace = namespace.to_owned();
    let store = credentials(ctx)?.clone();
    let (status, replaced) = blocking_storage(move || {
        let provider = req.provider.trim();
        let model = req.model.trim();
        match req.api_key {
            Some(api_key) => store.put(
                DeclScope::base(&store_namespace),
                CredentialWrite {
                    purpose: PURPOSE,
                    kind,
                    provider,
                    base_url: base_url.as_str(),
                    model,
                    api_key: &api_key,
                },
                now_unix_nanos(),
            ),
            None => store
                .update_chat_model(
                    &store_namespace,
                    ChatModelUpdate {
                        kind,
                        provider,
                        base_url: base_url.as_str(),
                        model,
                    },
                )
                .map(|status| (status, true)),
        }
    })
    .await?;

    tracing::info!(
        target: "brain_ops::llm_credential",
        namespace,
        kind = %kind.as_str(),
        provider = %status.provider,
        base_url = %status.base_url,
        model = %status.model,
        replaced,
        "saved a tenant LLM provider credential",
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
/// `Overloaded` if the credential store cannot be admitted; `Internal` on a
/// storage failure.
pub async fn handle_llm_credential_get(
    caller: &RequestCaller,
    ctx: &OpsContext,
) -> Result<LlmCredentialGetResponse, OpError> {
    let namespace = caller.namespace.clone();
    let store = credentials(ctx)?.clone();
    let found = blocking_storage(move || store.get_exact(DeclScope::base(&namespace), PURPOSE))
        .await?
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
/// `Overloaded` if the credential store cannot be admitted; `Internal` on a
/// storage failure.
pub async fn handle_llm_credential_delete(
    caller: &RequestCaller,
    ctx: &OpsContext,
) -> Result<LlmCredentialDeleteResponse, OpError> {
    let namespace = caller.namespace.as_str();
    let store_namespace = namespace.to_owned();
    let store = credentials(ctx)?.clone();
    let existed =
        blocking_storage(move || store.delete(DeclScope::base(&store_namespace), PURPOSE)).await?;

    if existed {
        tracing::info!(
            target: "brain_ops::llm_credential",
            namespace,
            "revoked a tenant LLM provider credential",
        );
    }

    Ok(LlmCredentialDeleteResponse { existed })
}

/// Verify a snapshot of the namespace's stored chat credential.
///
/// # Errors
/// Returns `LlmCredentialMissing` when the namespace has no chat credential.
/// Store admission, reads, and key opening can also fail.
pub async fn handle_llm_credential_verify(
    caller: &RequestCaller,
    ctx: &OpsContext,
) -> Result<LlmCredentialVerifyResponse, OpError> {
    let namespace = caller.namespace.clone();
    let store = credentials(ctx)?.clone();
    let (status, key) = blocking_storage(move || {
        store.open(
            &namespace,
            brain_metadata::tables::scope::SPACE_BASE,
            PURPOSE,
        )
    })
    .await?
    .ok_or_else(|| OpError::LlmCredentialMissing {
        namespace: caller.namespace.clone(),
        detail: "register a chat credential before verifying it".into(),
    })?;

    let base = match CheckedBaseUrl::new(&status.provider, &status.base_url) {
        Ok(base) => base,
        // The refusal names the URL the current rules accept instead.
        Err(refusal) => {
            return Ok(verified(
                caller,
                status,
                CredentialProbeOutcome::RefusedByPolicy,
                Some(refusal.to_string()),
            ))
        }
    };
    let dialect = match status.kind {
        ProviderKind::OpenAi => ChatProbeDialect::OpenAi,
        ProviderKind::Anthropic => ChatProbeDialect::Anthropic,
    };
    let key = std::str::from_utf8(&key)
        .map_err(|_| OpError::Internal("stored provider key is not UTF-8".into()))?;
    let outcome = probe_chat_credential(base, dialect, status.model.clone(), key).await;
    Ok(verified(caller, status, outcome, None))
}

/// The VERIFY answer for `outcome`, with `refusal` as the detail when the
/// stored endpoint was refused before any request.
fn verified(
    caller: &RequestCaller,
    status: brain_metadata::llm_credential::CredentialStatus,
    outcome: CredentialProbeOutcome,
    refusal: Option<String>,
) -> LlmCredentialVerifyResponse {
    tracing::info!(
        target: "brain_ops::llm_credential",
        namespace = %caller.namespace,
        provider = %status.provider,
        model = %status.model,
        outcome = outcome.as_str(),
        "checked a tenant LLM provider credential",
    );
    let (outcome, detail) = match outcome {
        CredentialProbeOutcome::Ok => (VerifyOutcome::Ok, None),
        CredentialProbeOutcome::Unauthorized => (
            VerifyOutcome::Unauthorized,
            Some("the provider rejected the registered key"),
        ),
        CredentialProbeOutcome::NotFound => (
            VerifyOutcome::NotFound,
            Some("the provider endpoint or registered model was not found"),
        ),
        CredentialProbeOutcome::Unreachable => (
            VerifyOutcome::Unreachable,
            Some("the provider endpoint could not be reached or did not accept the check"),
        ),
        CredentialProbeOutcome::RefusedByPolicy => (
            VerifyOutcome::RefusedByPolicy,
            Some("the provider destination or redirect was refused by policy"),
        ),
        CredentialProbeOutcome::TlsError => (
            VerifyOutcome::TlsError,
            Some("the provider TLS connection failed"),
        ),
        CredentialProbeOutcome::Timeout => {
            (VerifyOutcome::Timeout, Some("the provider check timed out"))
        }
        CredentialProbeOutcome::RateLimited => (
            VerifyOutcome::RateLimited,
            Some("the provider rate limited the check"),
        ),
    };
    LlmCredentialVerifyResponse {
        outcome,
        provider: status.provider,
        model: status.model,
        detail: refusal.or_else(|| detail.map(String::from)),
    }
}

fn validate_api_key(key: &str) -> Result<(), OpError> {
    if key.len() < MIN_API_KEY_LEN {
        return Err(OpError::InvalidRequest(format!(
            "`api_key` must be at least {MIN_API_KEY_LEN} characters long"
        )));
    }
    if key.trim() != key {
        return Err(OpError::InvalidRequest(
            "`api_key` has leading or trailing whitespace".into(),
        ));
    }
    Ok(())
}

fn now_unix_nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
}
