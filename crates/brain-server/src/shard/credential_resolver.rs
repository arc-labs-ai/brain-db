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

use brain_crypto::KeyRing;
use brain_llm::embedding::{AuthScheme, EmbedTransport, ReqwestTransport};
use brain_llm::providers::pool::{ClientPool, CompletionPurpose};
use brain_llm::{
    CredentialFuture, CredentialOutcome, CredentialScope, LlmClient, LlmCredentialResolver,
    Provider, ResolvedCredential,
};
use brain_metadata::llm_credential::{
    LlmCredentialAccess, LlmCredentialError, NamespaceDirectory, ShardNamespaceDirectory,
};
use brain_metadata::tables::llm_credential::{CredentialPurpose, ProviderKind};
use brain_metadata::tables::scope::SPACE_BASE;
use parking_lot::RwLock;
use tokio::sync::oneshot;
use tracing::Instrument;

use crate::shard::tenant_embedder::EmbedTransportPool;

use super::llm_bridge::bridge;

/// The deployment's credential sealing key, and every shard's view of the
/// namespaces it holds.
///
/// A namespace's credentials live in the directory of the shard that
/// registered them, so there is no one store to ask. Each shard opens its own
/// view here and keeps it; a caller built before the shards — the summarizer
/// — asks every view. A shard holding the namespace in its registry is not
/// thereby the one holding its credential: a namespace-wide read interns the
/// namespace on every shard.
///
/// The sealing key is the deployment's and is held once. It is never written
/// into a namespace's directory: a directory carrying both the sealed rows
/// and the key that opens them is plaintext-equivalent.
pub struct ShardCredentials {
    ring: Arc<KeyRing>,
    published: RwLock<Vec<Arc<LlmCredentialAccess>>>,
    provider_pool: Arc<ClientPool>,
}

/// Prints how many shards have published, never the key.
impl std::fmt::Debug for ShardCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShardCredentials")
            .field("published_shards", &self.published.read().len())
            .finish_non_exhaustive()
    }
}

impl ShardCredentials {
    #[must_use]
    pub fn new(ring: Arc<KeyRing>) -> Self {
        Self::with_provider_pool(
            ring,
            Arc::clone(brain_llm::providers::pool::shared_global()),
        )
    }

    #[must_use]
    pub fn with_provider_pool(ring: Arc<KeyRing>, provider_pool: Arc<ClientPool>) -> Self {
        Self {
            ring,
            published: RwLock::new(Vec::new()),
            provider_pool,
        }
    }

    pub fn provider_pool(&self) -> Arc<ClientPool> {
        Arc::clone(&self.provider_pool)
    }

    /// One shard's view over the namespaces it holds, published so a
    /// deployment-level caller reaches them too.
    ///
    /// `shard` holds the namespace registry and `catalog` holds its published addresses.
    pub fn open_for_shard(
        &self,
        shard: Arc<brain_metadata::MetadataDb>,
        catalog: Arc<brain_storage::NamespaceCatalog>,
    ) -> Arc<LlmCredentialAccess> {
        self.publish(Arc::new(ShardNamespaceDirectory::new(shard, catalog)))
    }

    fn publish(&self, dirs: Arc<dyn NamespaceDirectory>) -> Arc<LlmCredentialAccess> {
        let access = Arc::new(LlmCredentialAccess::new(Arc::clone(&self.ring), dirs));
        self.published.write().push(Arc::clone(&access));
        access
    }

    /// Every shard view published so far. A shard that has not published
    /// holds no namespace this can answer for.
    #[must_use]
    pub fn published(&self) -> Vec<Arc<LlmCredentialAccess>> {
        self.published.read().clone()
    }
}

/// Resolves each namespace's credential from the shard that holds it.
pub struct StoreCredentialResolver {
    credentials: Arc<ShardCredentials>,
}

impl std::fmt::Debug for StoreCredentialResolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoreCredentialResolver")
            .field(
                "pooled_transports",
                &self.credentials.provider_pool.pooled_transports(),
            )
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
    pub fn new(credentials: Arc<ShardCredentials>) -> Self {
        Self { credentials }
    }

    /// Read and open the credential for `namespace`.
    ///
    /// Resolution is at the namespace base. Space-scoped credentials are
    /// storable but are not yet reachable from derivation, which does not
    /// carry the space this far; the registration path refuses that scope
    /// rather than accepting a key that would be ignored here.
    ///
    /// Every published shard is asked, and the first credential found wins.
    /// A shard that registered nothing for the namespace, or does not hold it
    /// at all, says nothing about the others: a namespace-wide read interns a
    /// namespace on every shard, so a shard knowing the name does not hold its
    /// key. The credential is `Missing` only once every shard has answered
    /// that it has none, and `Unavailable` when any shard could not answer —
    /// the key may be behind the shard that could not.
    fn lookup(credentials: Arc<ShardCredentials>, namespace: &str) -> Lookup {
        let mut faulted = false;
        for access in credentials.published() {
            match access.open(namespace, SPACE_BASE, CredentialPurpose::Chat) {
                Ok(Some((status, key))) => {
                    return match String::from_utf8(key.to_vec()) {
                        Ok(api_key) => Lookup::Found {
                            kind: status.kind,
                            base_url: status.base_url,
                            model: status.model,
                            api_key,
                        },
                        // A sealed key that is not valid UTF-8 was never a
                        // provider key; serving it would send bytes no
                        // provider accepts.
                        Err(_) => Lookup::Unavailable,
                    };
                }
                // This shard holds no credential for the namespace, or does not
                // hold the namespace. Another shard may hold the key.
                Ok(None) | Err(LlmCredentialError::UnknownNamespace(_)) => {}
                Err(e) => {
                    tracing::error!(
                        target: "brain_server::credential_resolver",
                        namespace,
                        error = %e,
                        "could not open this namespace's stored LLM credential",
                    );
                    faulted = true;
                }
            }
        }
        if faulted {
            Lookup::Unavailable
        } else {
            Lookup::Missing
        }
    }

    /// Submit a shard-local storage job and return its sendable reply.
    fn start_lookup(&self, namespace: &str) -> oneshot::Receiver<Lookup> {
        let credentials = Arc::clone(&self.credentials);
        let namespace = namespace.to_owned();
        let (reply, result) = oneshot::channel();
        glommio::spawn_local(
            async move {
                let lookup = brain_ops::dispatch::blocking_storage(move || {
                    Self::lookup(credentials, &namespace)
                })
                .await;
                if reply.send(lookup).is_err() {
                    tracing::debug!("credential lookup caller cancelled");
                }
            }
            .in_current_span(),
        )
        .detach();
        result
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
        purpose: CompletionPurpose,
    ) -> Option<Arc<dyn LlmClient>> {
        let client = self.credentials.provider_pool.completion_client_for(
            Provider::from_name(kind.as_str()),
            base_url,
            model,
            api_key,
            CredentialScope::from_identifier(namespace),
            purpose,
        )?;
        Some(bridge(client))
    }

    fn resolve<'a>(
        &'a self,
        namespace: &'a str,
        purpose: CompletionPurpose,
    ) -> CredentialFuture<'a> {
        // The registered model wins over the caller's preference: it is the
        // only model the tenant's key is known to pay for. An extractor
        // asking for something else would bill a call the key may not cover.
        Box::pin(async move {
            let lookup = match self.start_lookup(namespace).await {
                Ok(lookup) => lookup,
                Err(error) => {
                    tracing::error!(
                        target: "brain_server::credential_resolver",
                        namespace,
                        error = %error,
                        "credential lookup task ended without a reply",
                    );
                    return CredentialOutcome::Unavailable;
                }
            };
            match lookup {
                Lookup::Found {
                    kind,
                    base_url,
                    model,
                    api_key,
                } => match self
                    .client_for_lookup(namespace, kind, &base_url, &model, &api_key, purpose)
                {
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
}

impl LlmCredentialResolver for StoreCredentialResolver {
    fn client_for<'a>(
        &'a self,
        namespace: &'a str,
        _preferred_model: Option<&'a str>,
    ) -> CredentialFuture<'a> {
        self.resolve(namespace, CompletionPurpose::General)
    }

    fn client_for_extraction<'a>(
        &'a self,
        namespace: &'a str,
        _preferred_model: Option<&'a str>,
    ) -> CredentialFuture<'a> {
        self.resolve(namespace, CompletionPurpose::Extraction)
    }

    /// Reads the store synchronously. Call this off the reactor.
    ///
    /// The store is local, so the answer is definitive and a write for a
    /// namespace with no credential is refused at admission with a reason
    /// rather than admitted and failed later in a derivation stage. Only a
    /// storage fault leaves the question open.
    fn can_serve(&self, namespace: &str, _preferred_model: Option<&str>) -> Option<bool> {
        match Self::lookup(Arc::clone(&self.credentials), namespace) {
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
    pool: Arc<ClientPool>,
}

impl PooledEmbedTransports {
    /// Serves out of the process-wide provider pool.
    #[must_use]
    pub fn new() -> Self {
        Self::over_pool(Arc::clone(brain_llm::providers::pool::shared_global()))
    }

    /// Serves out of a given pool, so a caller can meter a namespace against
    /// caps of its own.
    #[must_use]
    pub fn over_pool(pool: Arc<ClientPool>) -> Self {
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
pub mod tests {
    use super::*;
    use brain_metadata::llm_credential::{CredentialWrite, NamespaceDirectoryError};
    use brain_metadata::tables::scope::DeclScope;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::time::Duration;

    /// Parks one directory lookup before it can open the credential store.
    #[derive(Debug)]
    pub struct ParkedCredentialDirectory {
        inner: Arc<ShardNamespaceDirectory>,
        namespace: &'static str,
        park_on_call: usize,
        calls: AtomicUsize,
        entered: Sender<()>,
        release: parking_lot::Mutex<Receiver<()>>,
    }

    impl ParkedCredentialDirectory {
        pub fn new(
            inner: Arc<ShardNamespaceDirectory>,
            namespace: &'static str,
            park_on_call: usize,
        ) -> (Arc<Self>, Receiver<()>, Sender<()>) {
            let (entered, wait_for_entry) = mpsc::channel();
            let (release, wait_for_release) = mpsc::channel();
            (
                Arc::new(Self {
                    inner,
                    namespace,
                    park_on_call,
                    calls: AtomicUsize::new(0),
                    entered,
                    release: parking_lot::Mutex::new(wait_for_release),
                }),
                wait_for_entry,
                release,
            )
        }
    }

    impl NamespaceDirectory for ParkedCredentialDirectory {
        fn paths_for(
            &self,
            namespace: &str,
        ) -> Result<
            (
                brain_storage::NamespacePaths,
                Arc<brain_metadata::CheckpointDurability>,
            ),
            NamespaceDirectoryError,
        > {
            let paths = self.inner.paths_for(namespace)?;
            if namespace == self.namespace
                && self.calls.fetch_add(1, Ordering::Relaxed) + 1 == self.park_on_call
            {
                self.entered.send(()).expect("signal the parked open");
                self.release
                    .lock()
                    .recv_timeout(Duration::from_secs(6))
                    .map_err(|error| NamespaceDirectoryError::Unavailable(error.to_string()))?;
            }
            Ok(paths)
        }
    }

    const NS: &str = "acme";
    const NOW: u64 = 1_700_000_000_000_000_000;

    /// A directory whose registry cannot be read: it can say neither that the
    /// namespace exists nor that it does not.
    #[derive(Debug)]
    struct UnreadableRegistry;

    impl brain_metadata::llm_credential::NamespaceDirectory for UnreadableRegistry {
        fn paths_for(
            &self,
            _namespace: &str,
        ) -> Result<
            (
                brain_storage::NamespacePaths,
                Arc<brain_metadata::CheckpointDurability>,
            ),
            brain_metadata::llm_credential::NamespaceDirectoryError,
        > {
            Err(
                brain_metadata::llm_credential::NamespaceDirectoryError::Unavailable(
                    "reading the namespace registry: simulated fault".into(),
                ),
            )
        }
    }

    /// Publish a shard that has interned `NS` and registered nothing for it,
    /// which is what a namespace-wide read leaves on every shard.
    fn publish_empty_shard(credentials: &ShardCredentials, dir: &tempfile::TempDir, name: &str) {
        let shard_root = dir.path().join(name);
        brain_storage::ensure_dirs(&shard_root).expect("the shard directories");
        let shard = Arc::new(
            brain_metadata::MetadataDb::open(shard_root.join("metadata.redb"))
                .expect("the shard store"),
        );
        let wtxn = shard.write_txn().expect("a write transaction");
        brain_metadata::namespace::namespace_intern_or_get(&wtxn, NS, NOW)
            .expect("intern the namespace");
        wtxn.commit().expect("commit");
        let stores = brain_planner::executor::context::NamespaceStores::new(shard, shard_root);
        credentials.open_for_shard(stores.shared().clone(), stores.catalog().clone());
    }

    #[test]
    fn live_credential_directory_uses_the_published_address() {
        let dir = tempfile::tempdir().unwrap();
        let shard =
            Arc::new(brain_metadata::MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
        let txn = shard.write_txn().unwrap();
        let id = brain_metadata::namespace::namespace_intern_or_get(&txn, NS, NOW).unwrap();
        txn.commit().unwrap();
        let stores =
            brain_planner::executor::context::NamespaceStores::new(shard, dir.path().to_path_buf());
        let directory =
            ShardNamespaceDirectory::new(stores.shared().clone(), stores.catalog().clone());
        let expected = stores.catalog().lookup(id).unwrap().uuid();
        std::fs::remove_file(brain_storage::ShardPaths::at(dir.path()).namespace_catalog())
            .unwrap();

        assert_eq!(directory.paths_for(NS).unwrap().0.uuid(), expected);
    }

    fn shard_directory(dir: &tempfile::TempDir) -> Arc<ShardNamespaceDirectory> {
        let shard_root = dir.path().join("0");
        brain_storage::ensure_dirs(&shard_root).expect("the shard directories");
        let shard = Arc::new(
            brain_metadata::MetadataDb::open(shard_root.join("metadata.redb"))
                .expect("the shard store"),
        );
        {
            let wtxn = shard.write_txn().expect("a write transaction");
            for namespace in [NS, "globex"] {
                brain_metadata::namespace::namespace_intern_or_get(&wtxn, namespace, NOW)
                    .expect("intern the namespace");
            }
            wtxn.commit().expect("commit");
        }
        let stores = brain_planner::executor::context::NamespaceStores::new(shard, shard_root);
        Arc::new(ShardNamespaceDirectory::new(
            stores.shared().clone(),
            stores.catalog().clone(),
        ))
    }

    /// A one-shard deployment holding `NS`, with a resolver over it.
    fn resolver(dir: &tempfile::TempDir) -> StoreCredentialResolver {
        let ring = brain_crypto::load_or_create(dir.path()).expect("a sealing key");
        let credentials = Arc::new(ShardCredentials::with_provider_pool(
            Arc::new(ring),
            test_pool(),
        ));
        credentials.publish(shard_directory(dir));
        StoreCredentialResolver::new(credentials)
    }

    fn test_pool() -> Arc<ClientPool> {
        Arc::new(ClientPool::new(8, 8, 4, 1 << 20, Duration::from_secs(300)))
    }

    fn register(r: &StoreCredentialResolver, base_url: &str, key: &str) {
        register_chat(&r.credentials.published()[0], base_url, key);
    }

    fn register_chat(access: &LlmCredentialAccess, base_url: &str, key: &str) {
        access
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

    #[test]
    fn credential_resolver_off_reactor_parked_lookup_keeps_sibling_progress() {
        use futures_lite::FutureExt;

        let dir = tempfile::tempdir().unwrap();
        let directory = shard_directory(&dir);
        let ring = Arc::new(brain_crypto::load_or_create(dir.path()).unwrap());
        register_chat(
            &LlmCredentialAccess::new(Arc::clone(&ring), directory.clone()),
            "https://api.openai.com/v1",
            "sk-tenant",
        );

        let (parked, entered, release) = ParkedCredentialDirectory::new(directory.clone(), NS, 1);
        let credentials = Arc::new(ShardCredentials::new(Arc::clone(&ring)));
        credentials.publish(parked);
        let resolver = StoreCredentialResolver::new(credentials);

        brain_ops::test_support::run_in_glommio(move || async move {
            let sibling = glommio::spawn_local(
                async move {
                    async {
                        loop {
                            match entered.try_recv() {
                                Ok(()) => break,
                                Err(mpsc::TryRecvError::Empty) => {
                                    glommio::timer::sleep(Duration::from_millis(5)).await;
                                }
                                Err(error) => panic!("credential open did not park: {error}"),
                            }
                        }
                    }
                    .or(async {
                        glommio::timer::sleep(Duration::from_secs(2)).await;
                        panic!("sibling did not see the parked credential open");
                    })
                    .await;
                    release
                        .send(())
                        .expect("release the parked credential open");
                }
                .in_current_span(),
            );
            let outcome = resolver.client_for(NS, None).await;
            assert!(
                matches!(outcome, CredentialOutcome::Ready(_)),
                "credential open timed out before the sibling could release it"
            );
            sibling.await;
            drop(resolver);

            assert_busy_lookup_is_unavailable(ring, directory).await;
        });
    }

    async fn assert_busy_lookup_is_unavailable(
        ring: Arc<KeyRing>,
        directory: Arc<ShardNamespaceDirectory>,
    ) {
        use brain_core::{Ceiling, MemoryBudget};
        use brain_metadata::llm_credential::LlmCredentialDb;
        use std::num::{NonZeroU64, NonZeroUsize};
        use std::sync::atomic::AtomicBool;
        use std::time::Instant;

        let capacity = NonZeroUsize::MIN;
        let cache_bytes = NonZeroUsize::new(LlmCredentialDb::CACHE_BYTES).unwrap();
        let budget = MemoryBudget::new(Ceiling::Sensed(
            NonZeroU64::new(cache_bytes.get() as u64).unwrap(),
        ));
        let access = Arc::new(
            LlmCredentialAccess::new(Arc::clone(&ring), directory).with_admission(
                budget,
                cache_bytes,
                capacity,
            ),
        );
        let credentials = Arc::new(ShardCredentials::new(ring));
        credentials.published.write().push(Arc::clone(&access));
        let resolver = StoreCredentialResolver::new(credentials);

        let deadline = Instant::now() + Duration::from_secs(3);
        let finished = Arc::new(AtomicBool::new(false));
        let holder_finished = Arc::clone(&finished);
        let span = tracing::Span::current();
        let holder = std::thread::spawn(move || {
            span.in_scope(|| {
                while !holder_finished.load(Ordering::Acquire) && Instant::now() < deadline {
                    match access.list("globex") {
                        Ok(_) | Err(LlmCredentialError::StoresBusy) => {}
                        Err(error) => panic!("competing credential store failed: {error}"),
                    }
                }
            });
        });
        let outcome = loop {
            let outcome = resolver.client_for(NS, None).await;
            if !matches!(outcome, CredentialOutcome::Ready(_)) || Instant::now() >= deadline {
                break outcome;
            }
        };
        finished.store(true, Ordering::Release);
        brain_ops::dispatch::blocking_storage(move || {
            holder
                .join()
                .expect("competing credential lookup completed");
        })
        .await;
        assert!(matches!(outcome, CredentialOutcome::Unavailable));
        assert!(matches!(
            resolver.client_for(NS, None).await,
            CredentialOutcome::Ready(_)
        ));
    }

    /// A credential re-pointed at another host must not be served by the
    /// client built for the old one, even when nothing else about it moved.
    #[test]
    fn two_hosts_never_share_a_pooled_transport() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let r = resolver(&dir);

        register(&r, "https://api.openai.com/v1", "sk-tenant");
        let first = StoreCredentialResolver::lookup(Arc::clone(&r.credentials), NS);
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
        r.client_for_lookup(
            NS,
            kind,
            &base_url,
            &model,
            &api_key,
            CompletionPurpose::General,
        )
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
        } = StoreCredentialResolver::lookup(Arc::clone(&r.credentials), NS)
        else {
            panic!("the re-pointed credential is installed");
        };
        assert_eq!(base_url, "https://acme-eu.openai.azure.example/openai/v1");
        r.client_for_lookup(
            NS,
            kind,
            &base_url,
            &model,
            &api_key,
            CompletionPurpose::General,
        )
        .expect("a client for the second host");

        assert_eq!(
            r.credentials.provider_pool.pooled_transports(),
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
                CompletionPurpose::General,
            )
            .expect("a client per dialect");
        }
        assert_eq!(r.credentials.provider_pool.pooled_transports(), 2);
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
                    "sk-tenant",
                    CompletionPurpose::General,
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
                "",
                CompletionPurpose::General,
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
                CompletionPurpose::General,
            )
            .expect("a client per namespace");
        }
        assert_eq!(
            r.credentials.provider_pool.pooled_transports(),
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
                CompletionPurpose::General,
            )
            .expect("a client per namespace");
        }
        assert_eq!(
            r.credentials.provider_pool.tenant_gates(),
            2,
            "a share one namespace could spend on another's behalf is no share"
        );
    }

    /// Two namespaces embedding at one endpoint are one set of sockets.
    #[test]
    fn two_namespaces_embedding_at_one_endpoint_share_one_entry() {
        let pool = test_pool();
        let transports = PooledEmbedTransports::over_pool(Arc::clone(&pool));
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
        let pool = test_pool();
        let transports = PooledEmbedTransports::over_pool(Arc::clone(&pool));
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

    /// A shard that knows the namespace and holds no credential for it must
    /// not hide the one registered on another shard.
    #[test]
    fn an_empty_earlier_shard_does_not_hide_the_key_on_a_later_one() {
        let dir = tempfile::tempdir().expect("a directory");
        let r = resolver(&dir);
        // The shard `resolver` published holds the credential; publish an empty
        // one AHEAD of it by rebuilding the published list.
        register(&r, "https://api.acme.example/v1", "sk-acme");
        let holder = r.credentials.published().remove(0);
        r.credentials.published.write().clear();
        publish_empty_shard(&r.credentials, &dir, "1");
        r.credentials.published.write().push(holder);

        assert!(
            matches!(
                StoreCredentialResolver::lookup(Arc::clone(&r.credentials), NS),
                Lookup::Found { .. }
            ),
            "the key registered on the later shard must be found",
        );
    }

    /// A namespace no shard has a credential for is missing.
    #[test]
    fn a_namespace_no_shard_has_a_credential_for_is_missing() {
        let dir = tempfile::tempdir().expect("a directory");
        let r = resolver(&dir);
        publish_empty_shard(&r.credentials, &dir, "1");

        assert!(matches!(
            StoreCredentialResolver::lookup(Arc::clone(&r.credentials), NS),
            Lookup::Missing
        ));
    }

    /// A shard that cannot read its registry may be the one holding the key.
    /// Reading its fault as "unregistered" would reject writes and skip
    /// extraction as though no key existed.
    #[test]
    fn a_shard_that_cannot_answer_makes_the_lookup_unavailable_not_missing() {
        let dir = tempfile::tempdir().expect("a directory");
        let r = resolver(&dir);
        let ring = brain_crypto::load_or_create(dir.path()).expect("a sealing key");
        r.credentials.published.write().insert(
            0,
            Arc::new(LlmCredentialAccess::new(
                Arc::new(ring),
                Arc::new(UnreadableRegistry),
            )),
        );

        assert!(matches!(
            StoreCredentialResolver::lookup(Arc::clone(&r.credentials), NS),
            Lookup::Unavailable
        ));
    }
}
