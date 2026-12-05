//! EMBED_CREDENTIAL_PUT / GET / DELETE handlers, and the write path's
//! per-write resolution.
//!
//! A tenant registers their own embedding key here and every write and every
//! semantic read bills to it.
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
//! flight.
//!
//! # Registration makes two checks, and both are required
//!
//! The key must work against the named provider's endpoint, and the vector
//! space measured from that endpoint's rows must be the one this shard's
//! index is bound to. The probe runs first because the space is measured by
//! probing: there is nothing local left to check. It is the safety-critical
//! one — see [`crate::embed_credential`] for why a shard holds vectors from
//! exactly one model.
//!
//! A tenant whose endpoint cannot be measured is refused. That costs them a
//! retry; accepting would cost every co-tenant on the shard an index rebuild.
//!
//! An embeddings request is only ever framed in the OpenAI embeddings shape,
//! so an embedding credential's dialect is fixed and is not something a
//! tenant selects.

use brain_metadata::llm_credential::{CredentialStatus, CredentialWrite, LlmCredentialError};
use brain_metadata::tables::llm_credential::{CredentialPurpose, ProviderKind};
use brain_metadata::tables::scope::{DeclScope, SPACE_BASE};
use brain_protocol::ops::embed_credential::{
    EmbedCredentialDeleteResponse, EmbedCredentialGetResponse, EmbedCredentialPutRequest,
    EmbedCredentialPutResponse, EmbedCredentialView,
};
use brain_protocol::ops::llm_credential::VerifyOutcome;

use crate::context::OpsContext;
use crate::dispatch::RequestCaller;
use crate::embed_credential::{
    EmbedBilling, EmbedProbeResult, EmbedProvider, KeyVerdict, NoEmbedCredentialPolicy,
};
use crate::error::OpError;

const MIN_API_KEY_LEN: usize = 8;
const PURPOSE: CredentialPurpose = CredentialPurpose::Embedding;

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
    OpError::Internal(format!("embedding credential store: {e}"))
}

/// The named registry entry, or a refusal that lists what the operator has
/// configured.
fn provider_or_refusal(ctx: &OpsContext, name: &str) -> Result<EmbedProvider, OpError> {
    let registry = ctx
        .embed_provider_registry
        .as_ref()
        .ok_or(OpError::CapabilityNotEnabled {
            capability: "embed_provider_registry",
        })?;

    registry.provider(name).ok_or_else(|| {
        let configured = registry.provider_names();
        OpError::InvalidRequest(if configured.is_empty() {
            format!(
                "unknown embedding provider `{name}`: this deployment has no embedding \
                 providers configured, so there is nothing a tenant key could be registered \
                 against"
            )
        } else {
            format!(
                "unknown embedding provider `{name}`: expected one of {}",
                configured.join(", ")
            )
        })
    })
}

/// Refuse a provider whose measured vector space is not the one this shard
/// holds, and refuse one whose space was not measured at all.
///
/// This is the check that keeps a tenant from bringing their own model. Equal
/// width does not establish one model: two 1024-lane endpoints answer the same
/// request with unrelated vectors, so only a space measured from the rows
/// separates them. The message names both spaces because the fix is the
/// operator's: either the tenant registers against an endpoint in the shard's
/// space, or the data set is re-embedded.
///
/// A space that could not be measured is refused rather than assumed. The
/// tenant retries; the alternative writes another model's vectors into an
/// index every co-tenant reads.
fn refuse_foreign_vector_space(
    ctx: &OpsContext,
    provider: &EmbedProvider,
    measured: Option<&str>,
) -> Result<(), OpError> {
    let bound = ctx
        .embed_provider_registry
        .as_ref()
        .ok_or(OpError::CapabilityNotEnabled {
            capability: "embed_provider_registry",
        })?
        .bound_vector_space();

    let Some(measured) = measured else {
        return Err(OpError::InvalidRequest(format!(
            "embedding provider `{}` did not answer the probe, so the vector space its rows \
             live in was not measured; this shard's index is bound to `{bound}` and a \
             credential whose vector space cannot be measured is refused rather than assumed",
            provider.name
        )));
    };

    if measured == bound {
        return Ok(());
    }

    Err(OpError::InvalidRequest(format!(
        "embedding provider `{}` measures vector space `{measured}` but this shard's index is \
         bound to `{bound}`; vectors from two models are not comparable and the index holds \
         every tenant's, so a credential for a different vector space is refused",
        provider.name
    )))
}

/// `EMBED_CREDENTIAL_PUT` — register or replace this tenant's embedding key.
///
/// # Errors
/// `Unauthorized` over a non-confidential connection; `InvalidRequest` for an
/// unknown provider, a key that is too short, a key the provider rejected, an
/// endpoint measured into another vector space, or one whose vector space was
/// not measured at all; `CapabilityNotEnabled` when no store, no registry or
/// no probe is wired; `Internal` on a storage or sealing failure.
pub async fn handle_embed_credential_put(
    req: EmbedCredentialPutRequest,
    caller: &RequestCaller,
    ctx: &OpsContext,
) -> Result<EmbedCredentialPutResponse, OpError> {
    if !caller.transport_confidential {
        return Err(OpError::Unauthorized(
            "registering an embedding provider key requires a TLS, mTLS or loopback connection: \
             the key would otherwise cross the network in cleartext"
                .to_string(),
        ));
    }

    let provider = provider_or_refusal(ctx, req.provider.trim())?;

    // Eight characters keeps the four-character fingerprint from revealing
    // most of an accepted key, while real provider keys and this repository's
    // placeholder fixtures are substantially longer.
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

    let probed: EmbedProbeResult = ctx
        .embed_key_probe
        .as_ref()
        .ok_or(OpError::CapabilityNotEnabled {
            capability: "embed_key_probe",
        })?
        .probe(&provider, &req.api_key)
        .await;
    let probe = probed.outcome;
    if KeyVerdict::of(probe) == KeyVerdict::Refused {
        return Err(OpError::InvalidRequest(format!(
            "embedding provider `{}` refused this key for model `{}`: {}",
            provider.name,
            provider.model,
            match probe {
                VerifyOutcome::ModelUnavailable =>
                    "the key authenticated but cannot reach that model",
                _ => "the key was rejected",
            }
        )));
    }

    refuse_foreign_vector_space(ctx, &provider, probed.vector_space.as_deref())?;
    let measured_vector_space = probed
        .vector_space
        .expect("invariant: a measured space, or the refusal above returned");

    let namespace = caller.namespace.as_str();
    let scope = DeclScope::base(namespace);

    let (status, replaced) = credentials(ctx)?
        .put(
            scope,
            CredentialWrite {
                purpose: PURPOSE,
                kind: ProviderKind::OpenAi,
                provider: &provider.name,
                base_url: &provider.base_url,
                model: &provider.model,
                api_key: &req.api_key,
            },
            now_unix_nanos(),
        )
        .map_err(storage_error)?;

    tracing::info!(
        target: "brain_ops::embed_credential",
        namespace,
        provider = %status.provider,
        base_url = %status.base_url,
        model = %status.model,
        vector_space = %measured_vector_space,
        probed = ?probe,
        replaced,
        "registered a tenant embedding credential",
    );

    Ok(EmbedCredentialPutResponse {
        provider: status.provider,
        model: status.model,
        vector_space: measured_vector_space,
        fingerprint: status.fingerprint,
        created_at_unix_nanos: status.created_at_unix_nanos,
        replaced,
        probe,
    })
}

/// `EMBED_CREDENTIAL_GET` — what this tenant resolves.
///
/// # Errors
/// `CapabilityNotEnabled` when no store is wired; `Internal` on a storage
/// failure.
pub fn handle_embed_credential_get(
    caller: &RequestCaller,
    ctx: &OpsContext,
) -> Result<EmbedCredentialGetResponse, OpError> {
    let namespace = caller.namespace.as_str();
    let space: [u8; 16] = ctx.executor.caller_space.into();

    let found = credentials(ctx)?
        .resolve(namespace, space, PURPOSE)
        .map_err(storage_error)?
        .map(|status| {
            let inherited = status.space != space;
            // Registration measured this endpoint into the shard's space, so
            // the shard's space is the one a stored credential embeds into.
            let vector_space = ctx
                .embed_provider_registry
                .as_ref()
                .map_or_else(String::new, |r| r.bound_vector_space());
            EmbedCredentialView {
                provider: status.provider,
                model: status.model,
                vector_space,
                fingerprint: status.fingerprint,
                created_at_unix_nanos: status.created_at_unix_nanos,
                inherited,
            }
        });

    Ok(EmbedCredentialGetResponse { credential: found })
}

/// `EMBED_CREDENTIAL_DELETE` — revoke this tenant's embedding key.
///
/// # Errors
/// `CapabilityNotEnabled` when no store is wired; `Internal` on a storage
/// failure.
pub fn handle_embed_credential_delete(
    caller: &RequestCaller,
    ctx: &OpsContext,
) -> Result<EmbedCredentialDeleteResponse, OpError> {
    let namespace = caller.namespace.as_str();
    let existed = credentials(ctx)?
        .delete(DeclScope::base(namespace), PURPOSE)
        .map_err(storage_error)?;

    if existed {
        tracing::info!(
            target: "brain_ops::embed_credential",
            namespace,
            "revoked a tenant embedding credential",
        );
    }

    Ok(EmbedCredentialDeleteResponse { existed })
}

/// The credential a write in `(namespace, space)` resolves, narrowest-first.
///
/// `Ok(None)` means the tenant owns no embedding credential at any scope on
/// the ladder. A storage failure is reported rather than folded into `None`:
/// an unreadable store is not evidence that a tenant has no key, and refusing
/// writes on it would take a whole tenant offline over a local fault.
///
/// # Errors
/// `Internal` on a storage failure.
pub fn resolve_embed_credential(
    ctx: &OpsContext,
    namespace: &str,
    space: [u8; 16],
) -> Result<Option<CredentialStatus>, OpError> {
    let Some(store) = ctx.llm_credentials.as_ref() else {
        return Ok(None);
    };
    store
        .resolve(namespace, space, PURPOSE)
        .map_err(storage_error)
}

/// Which key this write's embed will be billed to, or a refusal.
///
/// One point read on the write path, and only when a credential store is
/// wired. Under [`NoEmbedCredentialPolicy::RefuseWrite`] a tenant with no
/// credential is refused with the same terminal, actionable shape the chat
/// tier uses for a missing key; under the default the operator's key serves
/// the write.
///
/// A storage fault always falls back to the operator's key rather than
/// refusing: the fault says nothing about whether the tenant has a key, and
/// the alternative is a local storage problem taking a tenant's writes down.
///
/// # Errors
/// `LlmCredentialMissing` when the policy refuses writes and the tenant owns
/// no embedding credential.
pub fn embed_billing_for_write(
    ctx: &OpsContext,
    namespace: &str,
    space: [u8; 16],
) -> Result<EmbedBilling, OpError> {
    match resolve_embed_credential(ctx, namespace, space) {
        Ok(Some(status)) => Ok(EmbedBilling::Tenant {
            provider: status.provider,
            space: status.space,
        }),
        Ok(None) => match ctx.no_embed_credential_policy {
            NoEmbedCredentialPolicy::FallbackToOperator => Ok(EmbedBilling::Operator),
            NoEmbedCredentialPolicy::RefuseWrite => Err(OpError::LlmCredentialMissing {
                namespace: namespace.to_string(),
                detail: format!(
                    "namespace {namespace} has registered no embedding credential and this \
                     deployment does not embed on the operator's key; register one with \
                     EMBED_CREDENTIAL_PUT"
                ),
            }),
        },
        Err(e) => {
            tracing::error!(
                target: "brain_ops::embed_credential",
                namespace,
                error = %e,
                "could not read this namespace's embedding credential; embedding on the \
                 operator's key for this write",
            );
            Ok(EmbedBilling::Operator)
        }
    }
}

/// The embedder work on behalf of `(namespace, space)` should run through.
///
/// Falls back to the shard's own embedder when no tenant resolver is wired or
/// the tenant has registered nothing, which is what makes this safe to call
/// unconditionally.
#[must_use]
pub fn embedder_for<'a>(
    ctx: &'a OpsContext,
    namespace: &str,
    space: [u8; 16],
) -> std::borrow::Cow<'a, std::sync::Arc<dyn brain_embed::Dispatcher>> {
    use std::borrow::Cow;
    match ctx.tenant_embedder_resolver.as_ref() {
        Some(r) => match r.embedder_for(namespace, space) {
            Some(d) => Cow::Owned(d),
            None => Cow::Borrowed(&ctx.executor.embedder),
        },
        None => Cow::Borrowed(&ctx.executor.embedder),
    }
}

/// The caller's namespace name, as the credential store keys it.
///
/// An unresolvable id falls back to the system namespace, matching how the
/// extractor worker names namespaces: the two must agree or the write path
/// and derivation would disagree about which tenant a write belongs to.
#[must_use]
pub fn caller_namespace_name(ctx: &OpsContext) -> String {
    let id = ctx.executor.caller_namespace;
    // The name→id registry is shard-level: a tenant's own database holds no
    // registry row, so reading one from there always falls back to the system
    // namespace and silently names every tenant's write as the system's.
    ctx.executor
        .stores
        .shared()
        .read_txn()
        .map_err(brain_metadata::MetadataDbError::from)
        .ok()
        .and_then(|rtxn| {
            brain_metadata::namespace::namespace_name(&rtxn, id)
                .ok()
                .flatten()
        })
        .unwrap_or_else(|| brain_extractors::SYSTEM_NAMESPACE.to_string())
}

/// Refuse a write whose tenant has no embedding credential, when the operator
/// has said to.
///
/// # Errors
/// `LlmCredentialMissing` under [`NoEmbedCredentialPolicy::RefuseWrite`].
pub fn reject_if_no_embed_credential(ctx: &OpsContext) -> Result<(), OpError> {
    if ctx.no_embed_credential_policy == NoEmbedCredentialPolicy::FallbackToOperator {
        // Nothing to establish: every outcome admits the write, so the point
        // read is not taken at all.
        return Ok(());
    }
    let namespace = caller_namespace_name(ctx);
    let space: [u8; 16] = ctx.executor.caller_space.into();
    embed_billing_for_write(ctx, &namespace, space).map(|_| ())
}

/// Whether a resolved credential came from the namespace base rather than the
/// caller's own space.
#[must_use]
pub fn is_inherited(billing: &EmbedBilling) -> bool {
    matches!(billing, EmbedBilling::Tenant { space, .. } if *space == SPACE_BASE)
}

fn now_unix_nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
}
