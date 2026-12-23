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
//!
//! # Every embedder handed out is scoped to its namespace and space
//!
//! The embedders this module selects answer single embeds from the process's
//! cue cache, keyed on the namespace, space and credential the embedder bills
//! to. Registering or revoking a credential invalidates the cache generation
//! before purging the namespace's cues. After the purge, earlier views cannot
//! read or refill cue rows.

use brain_metadata::llm_credential::{CredentialStatus, CredentialWrite, LlmCredentialError};
use brain_metadata::tables::llm_credential::{CredentialPurpose, ProviderKind};
use brain_metadata::tables::scope::{DeclScope, SPACE_BASE};
use brain_protocol::ops::embed_credential::EmbedCredentialProbeOutcome;
use brain_protocol::ops::embed_credential::{
    EmbedCredentialDeleteResponse, EmbedCredentialGetResponse, EmbedCredentialPutRequest,
    EmbedCredentialPutResponse, EmbedCredentialView,
};

use crate::context::OpsContext;
use crate::dispatch::{blocking_storage, RequestCaller};
use crate::embed_credential::{
    EmbedBilling, EmbedProbeResult, EmbedProvider, KeyVerdict, NoEmbedCredentialPolicy,
    TenantEmbedderResolutionError,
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
/// no probe is wired; `Overloaded` if the credential store cannot be admitted;
/// `Internal` on a storage or sealing failure.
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
                EmbedCredentialProbeOutcome::ModelUnavailable =>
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
    let store_namespace = namespace.to_owned();
    let store = credentials(ctx)?.clone();
    let cue_cache = ctx.cue_cache.clone();

    let (status, replaced, purged_cues) = blocking_storage(move || {
        let (status, replaced) = store.put(
            DeclScope::base(&store_namespace),
            CredentialWrite {
                purpose: PURPOSE,
                kind: ProviderKind::OpenAi,
                provider: &provider.name,
                base_url: &provider.base_url,
                model: &provider.model,
                api_key: &req.api_key,
            },
            now_unix_nanos(),
        )?;
        let purged_cues = cue_cache.purge_namespace(&store_namespace);
        Ok::<_, LlmCredentialError>((status, replaced, purged_cues))
    })
    .await?;

    tracing::info!(
        target: "brain_ops::embed_credential",
        namespace,
        provider = %status.provider,
        base_url = %status.base_url,
        model = %status.model,
        vector_space = %measured_vector_space,
        probed = ?probe,
        replaced,
        purged_cues,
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
/// `CapabilityNotEnabled` when no store is wired; `Overloaded` if the credential
/// store cannot be admitted; `Internal` on a storage failure.
pub async fn handle_embed_credential_get(
    caller: &RequestCaller,
    ctx: &OpsContext,
) -> Result<EmbedCredentialGetResponse, OpError> {
    let namespace = caller.namespace.clone();
    let space: [u8; 16] = ctx.executor.caller_space.into();
    let store = credentials(ctx)?.clone();

    let found = blocking_storage(move || store.resolve(&namespace, space, PURPOSE))
        .await?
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
/// `CapabilityNotEnabled` when no store is wired; `Overloaded` if the credential
/// store cannot be admitted; `Internal` on a storage failure.
pub async fn handle_embed_credential_delete(
    caller: &RequestCaller,
    ctx: &OpsContext,
) -> Result<EmbedCredentialDeleteResponse, OpError> {
    let namespace = caller.namespace.as_str();
    let store_namespace = namespace.to_owned();
    let store = credentials(ctx)?.clone();
    let cue_cache = ctx.cue_cache.clone();
    let (existed, purged_cues) = blocking_storage(move || {
        let existed = store.delete(DeclScope::base(&store_namespace), PURPOSE)?;
        let purged_cues = if existed {
            cue_cache.purge_namespace(&store_namespace)
        } else {
            0
        };
        Ok::<_, LlmCredentialError>((existed, purged_cues))
    })
    .await?;

    if existed {
        tracing::info!(
            target: "brain_ops::embed_credential",
            namespace,
            purged_cues,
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
/// `Overloaded` if the credential store cannot be admitted; `Internal` on a
/// storage failure.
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
        .map_err(OpError::from)
}

/// Estimate embedding billing from credential status.
///
/// This advisory lookup retains its operator estimate if storage is
/// unavailable. ENCODE uses [`embedder_for`] to make the actual
/// dispatcher and write-admission decision.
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
            NoEmbedCredentialPolicy::RefuseWrite => Err(missing_embed_credential(namespace)),
        },
        Err(_) => {
            tracing::warn!(
                target: "brain_ops::embed_credential",
                namespace,
                "could not estimate tenant embedding billing from credential status",
            );
            Ok(EmbedBilling::Operator)
        }
    }
}

/// The operator's embedder for extractor neighbour lookup.
/// Cues use the caller's space and the bound name for `id`, when available.
#[must_use]
pub fn operator_embedder_in(
    ctx: &OpsContext,
    id: brain_core::NamespaceId,
) -> std::sync::Arc<dyn brain_embed::Dispatcher> {
    let name = ctx.caller_namespace_name(id);
    scoped(
        ctx,
        name,
        ctx.executor.caller_space.into(),
        &ctx.executor.embedder,
    )
}

/// `dispatcher` answering from the cue cache under `cue_scope`, or
/// `dispatcher` itself when there is no scope to cache under.
fn scoped(
    ctx: &OpsContext,
    cue_scope: Option<&str>,
    space: [u8; 16],
    dispatcher: &std::sync::Arc<dyn brain_embed::Dispatcher>,
) -> std::sync::Arc<dyn brain_embed::Dispatcher> {
    match cue_scope {
        Some(namespace) => ctx.cue_cache.scoped(namespace, space, dispatcher),
        None => std::sync::Arc::clone(dispatcher),
    }
}

/// Credential policy for the operation selecting an embedder.
pub enum EmbedUse {
    Read,
    Write,
}

/// Resolve on the blocking pool and scope the selected dispatcher to the
/// namespace and space. Credential store admission failures are retryable.
pub async fn embedder_for(
    ctx: &OpsContext,
    namespace: &str,
    space: [u8; 16],
    usage: EmbedUse,
) -> Result<std::sync::Arc<dyn brain_embed::Dispatcher>, OpError> {
    let epoch = ctx.cue_cache.epoch(namespace);
    let resolved = if let Some(resolver) = ctx.tenant_embedder_resolver.clone() {
        let scope_namespace = namespace.to_owned();
        blocking_storage(move || resolver.embedder_for(&scope_namespace, space)).await
    } else {
        Ok(None)
    };
    let (dispatcher, operator) = match (resolved, usage) {
        (Ok(Some(dispatcher)), _) => (dispatcher, false),
        (Ok(None), EmbedUse::Write)
            if ctx.no_embed_credential_policy == NoEmbedCredentialPolicy::RefuseWrite =>
        {
            return Err(missing_embed_credential(namespace));
        }
        (Ok(None), _) => (ctx.executor.embedder.clone(), true),
        (
            Err(TenantEmbedderResolutionError::CredentialLookup(
                error @ (LlmCredentialError::StoresBusy | LlmCredentialError::CacheBudget(_)),
            )),
            _,
        ) => return Err(error.into()),
        (Err(error), EmbedUse::Read) => {
            tracing::warn!(
                target: "brain_ops::embed_credential",
                namespace,
                %error,
                "tenant embedding unavailable for read; using shard embedder"
            );
            (ctx.executor.embedder.clone(), true)
        }
        (Err(error), EmbedUse::Write) => {
            tracing::warn!(
                target: "brain_ops::embed_credential",
                namespace,
                %error,
                "tenant embedding unavailable for write"
            );
            return Err(OpError::NamespaceStorageUnavailable {
                detail: error.to_string(),
            });
        }
    };
    // The operator's embedder is shared by every namespace without a key of
    // its own; each of them is held to its fair share of the embedding window.
    let dispatcher = if operator {
        ctx.operator_embeds.for_tenant(
            &dispatcher,
            brain_llm::CredentialScope::from_identifier(namespace),
        )
    } else {
        dispatcher
    };
    Ok(ctx.cue_cache.scoped_at(space, &dispatcher, epoch))
}

/// Resolve the caller's namespace and select its embedder.
pub async fn caller_embedder_for(
    ctx: &OpsContext,
    usage: EmbedUse,
) -> Result<std::sync::Arc<dyn brain_embed::Dispatcher>, OpError> {
    let name = namespace_name_for(ctx).await?;
    embedder_for(ctx, &name, ctx.executor.caller_space.into(), usage).await
}

fn missing_embed_credential(namespace: &str) -> OpError {
    OpError::LlmCredentialMissing {
        namespace: namespace.to_owned(),
        detail: format!(
            "namespace {namespace} has registered no embedding credential and this \
             deployment does not embed on the operator's key; register one with \
             EMBED_CREDENTIAL_PUT"
        ),
    }
}

/// Resolve an internal caller's namespace on the blocking credential path.
async fn namespace_name_for(ctx: &OpsContext) -> Result<std::borrow::Cow<'_, str>, OpError> {
    let id = ctx.executor.caller_namespace;
    if let Some(name) = ctx.caller_namespace_name(id) {
        return Ok(std::borrow::Cow::Borrowed(name));
    }

    let store = ctx.executor.stores.shared().clone();
    let span = tracing::Span::current();
    glommio::executor()
        .spawn_blocking(move || {
            span.in_scope(|| {
                let unavailable = || OpError::NamespaceStorageUnavailable {
                    detail: "embedding namespace name unavailable".into(),
                };
                let read = store.read_txn().map_err(|_| unavailable())?;
                brain_metadata::namespace::namespace_name(&read, id)
                    .map_err(|_| unavailable())?
                    .ok_or_else(unavailable)
            })
        })
        .await
        .map(std::borrow::Cow::Owned)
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
