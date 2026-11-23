//! Resolving a namespace's LLM credential from Brain's own credential store.
//!
//! This is the only way a namespace gets a serving credential. A deployment
//! holds no key of its own: a tenant registers theirs over the wire, Brain
//! seals it, and the model derivation stages resolve it here and bill the
//! tenant's provider account.
//!
//! # A namespace with no key is a degraded namespace, not a broken server
//!
//! Until a tenant registers a key, writes still land and the non-model
//! derivation stages still run. The model stages report
//! [`CredentialOutcome::Missing`] per write, which is terminal and carries a
//! reason the tenant can act on. A storage fault reports
//! [`CredentialOutcome::Unavailable`] instead, so a transient problem is
//! retried rather than recorded as "this tenant has no key".
//!
//! # Rotation needs no invalidation protocol
//!
//! Nothing here holds a client. Each resolve builds one over the transport
//! `brain_llm::providers::pool` holds for that endpoint, and a pooled
//! transport carries no key, so a newly registered key is in force on the
//! next resolve with nothing to invalidate and no window in which a revoked
//! key keeps working.
//!
//! What the pool bounds is the sockets: one connection pool per endpoint
//! rather than one per tenant, capped and evicted, and one tenant's in-flight
//! calls and bytes held to its own share.
//!
//! # A tenant's embeds reach the same pooled endpoint
//!
//! The embedding tier resolves its own credential and asks this module for a
//! transport. One endpoint is one entry whichever shape reaches it, so a
//! tenant's embeds and its derivation calls share that endpoint's sockets and
//! are held to that tenant's own ceiling. A tenant at its ceiling waits
//! inside the request; it is never answered with the operator's key, which
//! would bill a tenant's write to the deployment.

use std::sync::Arc;

use brain_llm::embedding::{AuthScheme, EmbedTransport, ReqwestTransport};
use brain_llm::providers::pool::ClientPool;
use brain_llm::{
    CredentialFuture, CredentialOutcome, CredentialScope, LlmClient, LlmCredentialResolver,
    Provider, ResolvedCredential,
};
use brain_metadata::llm_credential::LlmCredentialAccess;
use brain_metadata::tables::llm_credential::{CredentialPurpose, ProviderKind};
use brain_metadata::tables::scope::SPACE_BASE;

use crate::shard::tenant_embedder::EmbedTransportPool;

use super::llm_bridge::bridge;

/// Resolves each namespace's credential from the shared credential store.
pub struct StoreCredentialResolver {
    credentials: Arc<LlmCredentialAccess>,
    pool: &'static ClientPool,
}

impl std::fmt::Debug for StoreCredentialResolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoreCredentialResolver")
            .field("pooled_transports", &self.pool.pooled_transports())
            .finish_non_exhaustive()
    }
}

/// What a store lookup produced, before a client is built for it.
enum Lookup {
    /// A credential is installed; these are the parts needed to serve it.
    Found {
        kind: ProviderKind,
        base_url: String,
        model: String,
        api_key: String,
    },
    /// The namespace has registered nothing. Terminal.
    Missing,
    /// The store could not answer, or the stored key could not be opened
    /// because the sealing key is no longer loaded. Both are operator
    /// problems that may resolve, so the caller retries.
    Unavailable,
}

impl StoreCredentialResolver {
    /// Resolves against the process-wide provider pool.
    #[must_use]
    pub fn new(credentials: Arc<LlmCredentialAccess>) -> Self {
        Self::over_pool(credentials, brain_llm::providers::pool::global())
    }

    /// Resolves against a given pool, so a caller can serve a namespace from
    /// a pool with caps of its own.
    #[must_use]
    pub fn over_pool(credentials: Arc<LlmCredentialAccess>, pool: &'static ClientPool) -> Self {
        Self { credentials, pool }
    }

    /// Read and open the credential for `namespace`.
    ///
    /// Resolution is at the namespace base. Space-scoped credentials are
    /// storable but are not yet reachable from derivation, which does not
    /// carry the space this far; the registration path refuses that scope
    /// rather than accepting a key that would be ignored here.
    fn lookup(&self, namespace: &str) -> Lookup {
        match self
            .credentials
            .open(namespace, SPACE_BASE, CredentialPurpose::Chat)
        {
            Ok(Some((status, key))) => match String::from_utf8(key.to_vec()) {
                Ok(api_key) => Lookup::Found {
                    kind: status.kind,
                    base_url: status.base_url,
                    model: status.model,
                    api_key,
                },
                // A sealed key that is not valid UTF-8 was never a provider
                // key; serving it would send bytes no provider accepts.
                Err(_) => Lookup::Unavailable,
            },
            Ok(None) => Lookup::Missing,
            Err(e) => {
                tracing::error!(
                    target: "brain_server::credential_resolver",
                    namespace,
                    error = %e,
                    "could not open this namespace's stored LLM credential",
                );
                Lookup::Unavailable
            }
        }
    }

    /// The client for an opened credential, over the pooled transport for its
    /// endpoint and held to this namespace's own share of provider capacity.
    ///
    /// `None` when the stored row names a dialect this build does not frame or
    /// carries a key that cannot sign a request. Neither is servable, and
    /// retrying cannot make either one servable.
    fn client_for_lookup(
        &self,
        namespace: &str,
        kind: ProviderKind,
        base_url: &str,
        model: &str,
        api_key: &str,
    ) -> Option<Arc<dyn LlmClient>> {
        let client = self.pool.client_for(
            Provider::from_name(kind.as_str()),
            base_url,
            model,
            api_key,
            CredentialScope::from_identifier(namespace),
        )?;
        Some(bridge(client))
    }
}

impl LlmCredentialResolver for StoreCredentialResolver {
    fn client_for<'a>(
        &'a self,
        namespace: &'a str,
        _preferred_model: Option<&'a str>,
    ) -> CredentialFuture<'a> {
        // The registered model wins over the caller's preference: it is the
        // only model the tenant's key is known to pay for. An extractor
        // asking for something else would bill a call the key may not cover.
        Box::pin(async move {
            match self.lookup(namespace) {
                Lookup::Found {
                    kind,
                    base_url,
                    model,
                    api_key,
                } => match self.client_for_lookup(namespace, kind, &base_url, &model, &api_key) {
                    Some(client) => CredentialOutcome::Ready(ResolvedCredential {
                        client,
                        scope: CredentialScope::from_identifier(namespace),
                    }),
                    // The row is present but unservable. Terminal: retrying
                    // cannot make this build speak an unknown provider.
                    None => CredentialOutcome::Missing,
                },
                Lookup::Missing => CredentialOutcome::Missing,
                Lookup::Unavailable => CredentialOutcome::Unavailable,
            }
        })
    }

    /// Answers from the store directly rather than from a cache.
    ///
    /// The store is local, so the answer is definitive and a write for a
    /// namespace with no credential is refused at admission with a reason
    /// rather than admitted and failed later in a derivation stage. Only a
    /// storage fault leaves the question open.
    fn can_serve(&self, namespace: &str, _preferred_model: Option<&str>) -> Option<bool> {
        match self.lookup(namespace) {
            Lookup::Found { .. } => Some(true),
            Lookup::Missing => Some(false),
            // A storage fault is not evidence of a missing key, so this stays
            // "unknown" and the caller admits the write.
            Lookup::Unavailable => None,
        }
    }

    fn missing_reason(&self, namespace: &str) -> String {
        format!(
            "namespace `{namespace}` has no LLM provider credential: register one with \
             LLM_CREDENTIAL_PUT before extraction and HyPE can run"
        )
    }
}

/// Serves the embedding tier its transports out of the process's bounded
/// provider pool.
#[derive(Debug)]
pub struct PooledEmbedTransports {
    pool: &'static ClientPool,
}

impl PooledEmbedTransports {
    /// Serves out of the process-wide provider pool.
    #[must_use]
    pub fn new() -> Self {
        Self::over_pool(brain_llm::providers::pool::global())
    }

    /// Serves out of a given pool, so a caller can meter a namespace against
    /// caps of its own.
    #[must_use]
    pub fn over_pool(pool: &'static ClientPool) -> Self {
        Self { pool }
    }
}

impl Default for PooledEmbedTransports {
    fn default() -> Self {
        Self::new()
    }
}

impl EmbedTransportPool for PooledEmbedTransports {
    /// Always serves. An embeddings request is framed in one shape whatever
    /// dialect the credential names, so there is no endpoint this cannot
    /// build a transport for, and a tenant at its ceiling waits inside the
    /// request rather than having its write billed to the operator.
    ///
    /// The dialect stays in the pool's key, so a dialect that frames its own
    /// shape can never be served by an entry built for another.
    fn transport_for(
        &self,
        namespace: &str,
        kind: ProviderKind,
        base_url: &str,
    ) -> Option<Arc<dyn EmbedTransport>> {
        Some(self.pool.embed_transport(
            Provider::from_name(kind.as_str()),
            base_url,
            CredentialScope::from_identifier(namespace),
            |pooled| {
                Arc::new(ReqwestTransport::over(
                    pooled,
                    kind.as_str(),
                    AuthScheme::BEARER,
                ))
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_metadata::llm_credential::{CredentialWrite, LlmCredentialDb};
    use brain_metadata::tables::scope::DeclScope;

    const NS: &str = "acme";
    const NOW: u64 = 1_700_000_000_000_000_000;

    fn resolver(dir: &tempfile::TempDir) -> StoreCredentialResolver {
        let ring = brain_crypto::load_or_create(dir.path()).expect("a sealing key");
        let store = LlmCredentialDb::open(dir.path().join("provider_credentials.redb"))
            .expect("the credential store");
        StoreCredentialResolver::over_pool(
            Arc::new(brain_metadata::llm_credential::LlmCredentialAccess::new(
                store,
                Arc::new(ring),
            )),
            Box::leak(Box::new(ClientPool::new(
                8,
                8,
                4,
                1 << 20,
                std::time::Duration::from_secs(300),
            ))),
        )
    }

    fn register(r: &StoreCredentialResolver, base_url: &str, key: &str) {
        r.credentials
            .put(
                DeclScope::base(NS),
                CredentialWrite {
                    purpose: CredentialPurpose::Chat,
                    kind: ProviderKind::OpenAi,
                    provider: "acme-public",
                    base_url,
                    model: "gpt-4.1-mini",
                    api_key: key,
                },
                NOW,
            )
            .expect("register");
    }

    /// A credential re-pointed at another host must not be served by the
    /// client built for the old one, even when nothing else about it moved.
    #[test]
    fn two_hosts_never_share_a_pooled_transport() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let r = resolver(&dir);

        register(&r, "https://api.openai.com/v1", "sk-tenant");
        let first = r.lookup(NS);
        let Lookup::Found {
            kind,
            base_url,
            model,
            api_key,
        } = first
        else {
            panic!("a credential is installed");
        };
        assert_eq!(base_url, "https://api.openai.com/v1");
        r.client_for_lookup(NS, kind, &base_url, &model, &api_key)
            .expect("a client for the first host");

        // Same namespace, same model, same registration instant: the endpoint
        // is the only thing that moved.
        register(
            &r,
            "https://acme-eu.openai.azure.example/openai/v1",
            "sk-tenant",
        );
        let Lookup::Found {
            kind,
            base_url,
            model,
            api_key,
        } = r.lookup(NS)
        else {
            panic!("the re-pointed credential is installed");
        };
        assert_eq!(base_url, "https://acme-eu.openai.azure.example/openai/v1");
        r.client_for_lookup(NS, kind, &base_url, &model, &api_key)
            .expect("a client for the second host");

        assert_eq!(
            r.pool.pooled_transports(),
            2,
            "one pooled transport per host; sharing one would send a tenant's \
             key to the host they moved off"
        );
    }

    /// Two credentials alike in every cached part but the dialect must not
    /// share a client: the cached one frames requests in the other's shape.
    #[test]
    fn two_dialects_never_share_a_pooled_transport() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let r = resolver(&dir);

        for kind in [ProviderKind::OpenAi, ProviderKind::Anthropic] {
            r.client_for_lookup(
                NS,
                kind,
                "https://llm.acme.example/v1",
                "a-model",
                "sk-tenant",
            )
            .expect("a client per dialect");
        }
        assert_eq!(r.pool.pooled_transports(), 2);
    }

    /// The dialect decides the wire shape, and a stored credential can only
    /// carry one this build frames.
    #[test]
    fn each_dialect_builds_its_own_client() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let r = resolver(&dir);

        for kind in [ProviderKind::OpenAi, ProviderKind::Anthropic] {
            assert!(
                r.client_for_lookup(
                    NS,
                    kind,
                    "https://llm.acme.example/v1",
                    "a-model",
                    "sk-tenant"
                )
                .is_some(),
                "{} must build a client",
                kind.as_str()
            );
        }
    }

    /// An empty stored key cannot sign anything, so no client is built for it.
    #[test]
    fn an_empty_stored_key_builds_no_client() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let r = resolver(&dir);

        assert!(r
            .client_for_lookup(
                NS,
                ProviderKind::OpenAi,
                "https://llm.acme.example/v1",
                "a-model",
                ""
            )
            .is_none());
    }

    /// Two namespaces on one endpoint are one connection pool. A pool per
    /// namespace would be one set of sockets per tenant.
    #[test]
    fn two_namespaces_at_one_endpoint_share_one_pooled_transport() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let r = resolver(&dir);

        for namespace in ["acme", "globex"] {
            r.client_for_lookup(
                namespace,
                ProviderKind::OpenAi,
                "https://llm.acme.example/v1",
                "a-model",
                "sk-tenant",
            )
            .expect("a client per namespace");
        }
        assert_eq!(
            r.pool.pooled_transports(),
            1,
            "one endpoint is one connection pool however many namespaces reach it"
        );
    }

    /// A namespace is held to its own share of provider capacity, so one
    /// tenant's slow endpoint cannot occupy what another tenant's write needs.
    #[test]
    fn each_namespace_is_held_to_its_own_share() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let r = resolver(&dir);

        for namespace in ["acme", "globex"] {
            r.client_for_lookup(
                namespace,
                ProviderKind::OpenAi,
                "https://llm.acme.example/v1",
                "a-model",
                "sk-tenant",
            )
            .expect("a client per namespace");
        }
        assert_eq!(
            r.pool.tenant_gates(),
            2,
            "a share one namespace could spend on another's behalf is no share"
        );
    }

    /// Two namespaces embedding at one endpoint are one set of sockets.
    #[test]
    fn two_namespaces_embedding_at_one_endpoint_share_one_entry() {
        let pool: &'static ClientPool = Box::leak(Box::new(ClientPool::new(
            8,
            8,
            4,
            1 << 20,
            std::time::Duration::from_secs(300),
        )));
        let transports = PooledEmbedTransports::over_pool(pool);
        for namespace in ["acme", "globex"] {
            assert!(
                transports
                    .transport_for(
                        namespace,
                        ProviderKind::OpenAi,
                        "https://embed.acme.example/v1"
                    )
                    .is_some(),
                "an embed transport is always served"
            );
        }
        assert_eq!(
            pool.pooled_transports(),
            1,
            "one endpoint is one connection pool however many namespaces embed at it"
        );
        assert_eq!(
            pool.tenant_gates(),
            2,
            "a share one namespace could spend on another's behalf is no share"
        );
    }

    /// Every dialect a credential can name is served, because an embeddings
    /// request is framed in one shape whatever the dialect.
    #[test]
    fn every_dialect_is_served_an_embed_transport() {
        let pool: &'static ClientPool = Box::leak(Box::new(ClientPool::new(
            8,
            8,
            4,
            1 << 20,
            std::time::Duration::from_secs(300),
        )));
        let transports = PooledEmbedTransports::over_pool(pool);
        for kind in [ProviderKind::OpenAi, ProviderKind::Anthropic] {
            assert!(
                transports
                    .transport_for(NS, kind, "https://embed.acme.example/v1")
                    .is_some(),
                "{} must be served",
                kind.as_str()
            );
        }
        assert_eq!(
            pool.pooled_transports(),
            2,
            "a dialect that frames its own shape must never be served by another's entry"
        );
    }
}
