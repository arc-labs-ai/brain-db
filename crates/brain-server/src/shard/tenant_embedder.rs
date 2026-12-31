//! Resolving a tenant's embedding credential into a shard-bound dispatcher.
//!
//! # Narrowest-first resolution binds the purpose
//!
//! A tenant's embedding key is resolved narrowest-first — the caller's space
//! row, then the namespace base — and opened under the embedding purpose, so a
//! chat credential can never serve an embed.
//!
//! # A tenant's dispatcher reports the shard's own fingerprint
//!
//! A tenant's dispatcher reports the fingerprint the shard's own embedder
//! reports. A write stamps the fingerprint from its selected dispatcher.
//! Registration verifies this shared fingerprint by measuring the vector
//! space from the endpoint's rows against this shard's index.
//!
//! Each per-shard batch carries requests for one resolved dispatcher. A
//! tenant's text is sent only to the endpoint and credential held by that
//! tenant's own dispatcher; requests for another dispatcher cannot join the
//! batch, even when their model fingerprints match.
//!
//! # Absence and faults remain distinct
//!
//! The resolver returns absence only when there is no credential for the
//! requested scope. Callers choose their own absence policy and decide how
//! to handle lookup or construction faults.
//!
//! # A replaced credential leaves nothing behind
//!
//! One dispatcher is held per namespace and credential scope. A resolution
//! that finds a different credential at that scope — re-registered, re-pointed
//! or re-scoped — replaces the held dispatcher, and one that finds no
//! credential drops it, so a revoked key's client does not outlive the
//! revocation.
//!
//! # The dispatcher map is bounded
//!
//! The resolver keeps at most a fixed number of built dispatchers and drops
//! the least recently resolved one to make room, so idle credentials age out.
//! Dropping one releases only the map's `Arc`: a request already holding that
//! dispatcher keeps it until the request ends.
//!
//! # A tenant dispatcher names its credential, never its key
//!
//! Every tenant dispatcher reports a credential identity: a digest of the
//! namespace, the scope, the dialect, the endpoint, the model and the
//! registration instant. A re-registered key at the same endpoint is a new
//! identity, so the cue cache never answers a cue embedded under the old one.
//! The key material is not an input.

use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroUsize;
use std::sync::Arc;

use brain_embed::{Dispatcher, EmbedBatchFuture, EmbedFuture, VECTOR_DIM};
use brain_llm::embedding::{
    ApiDispatcher, EmbedTransport, OpenAiEmbeddings, ReqwestTransport, VectorSpaceIdentity,
};
use brain_llm::{EgressPolicy, EmbedEndpoint, EndpointError};
use brain_metadata::llm_credential::{CredentialStatus, LlmCredentialAccess};
use brain_metadata::tables::llm_credential::{CredentialPurpose, ProviderKind};
use brain_metadata::tables::scope::SPACE_BASE;
use brain_ops::embed_credential::{TenantEmbedderResolutionError, TenantEmbedderResolver};
use parking_lot::Mutex;

/// The seam to the process's shared HTTP client pool.
///
/// `transport_for` answers `None` when the pool will not serve that dialect or
/// endpoint. The client is shared per `(kind, base_url)`, so a thousand tenants
/// on one endpoint hold
/// one connection pool between them. `namespace` is carried so a pool can
/// meter one tenant's in-flight requests and bytes against the rest.
pub trait EmbedTransportPool: Send + Sync + std::fmt::Debug {
    /// Returns the transport for this endpoint, or `None` when the pool will
    /// not serve it.
    fn transport_for(
        &self,
        namespace: &str,
        kind: ProviderKind,
        base_url: &str,
    ) -> Option<Arc<dyn EmbedTransport>>;
}

/// Holds one endpoint transport per `(kind, base_url)`, built on first use and
/// reused, so a thousand tenants on one endpoint hold one connection pool
/// between them. Every transport presents its credential as a bearer token,
/// because an embeddings request is only ever framed in the OpenAI shape. The
/// dialect is still part of the key, so a dialect that frames its own shape
/// can never be served by one of these. What is handed back is that shared
/// transport held to the calling tenant's own embed-slot and byte ceiling. A
/// tenant's write-path embeds take a slot of their own, separate from the
/// slots that tenant's derivation calls take, so one tenant's derivation
/// backlog cannot stall its own acks and no tenant's endpoint can occupy the
/// process. The map holds the endpoint transport, never the gated one.
#[derive(Default)]
pub struct SharedEgressTransports {
    /// The shared endpoint transport keyed by dialect and endpoint; never the
    /// per-tenant transport gated to one tenant's embed-slot and byte ceiling.
    transports: Mutex<HashMap<(ProviderKind, String), Arc<dyn EmbedTransport>>>,
}

/// The dispatcher held for one credential scope, and the credential it was
/// built from. It serves a resolution only while that resolution answers the
/// same credential.
struct HeldDispatcher {
    status: CredentialStatus,
    dispatcher: Arc<dyn Dispatcher>,
}

/// Built tenant dispatchers a shard's resolver keeps. Each entry is one
/// credential's client; a miss costs one sealed key open and a client build,
/// never a provider call.
pub const DEFAULT_TENANT_DISPATCHERS: NonZeroUsize = match NonZeroUsize::new(256) {
    Some(capacity) => capacity,
    None => unreachable!(),
};

/// Held dispatchers bounded to a capacity, the least recently resolved
/// dropped first. Each is named by its namespace and the space its credential
/// row lives at ([`SPACE_BASE`] for the namespace-wide row). Lookup,
/// insertion and removal are `O(log n)` in the capacity, and a lookup or
/// removal by a borrowed namespace allocates nothing.
struct DispatcherLru {
    capacity: NonZeroUsize,
    /// Each namespace's held dispatchers by scope, with the tick each was
    /// last resolved at.
    entries: HashMap<String, HashMap<[u8; 16], (HeldDispatcher, u64)>>,
    /// Every entry's name under its last-resolved tick; the first is the
    /// least recently resolved.
    recency: BTreeMap<u64, (String, [u8; 16])>,
    /// Held dispatchers, every namespace together.
    len: usize,
    clock: u64,
}

impl DispatcherLru {
    fn new(capacity: NonZeroUsize) -> Self {
        Self {
            capacity,
            entries: HashMap::new(),
            recency: BTreeMap::new(),
            len: 0,
            clock: 0,
        }
    }

    const fn len(&self) -> usize {
        self.len
    }

    /// The dispatcher held for `namespace` at `scope`, now the most recently
    /// resolved.
    fn get(&mut self, namespace: &str, scope: [u8; 16]) -> Option<&HeldDispatcher> {
        let (held, used) = self.entries.get_mut(namespace)?.get_mut(&scope)?;
        let name = self
            .recency
            .remove(used)
            .expect("invariant: every entry holds its recency slot");
        self.clock += 1;
        *used = self.clock;
        self.recency.insert(self.clock, name);
        Some(held)
    }

    /// Drop the dispatcher held for `namespace` at `scope`, answering it.
    fn remove(&mut self, namespace: &str, scope: [u8; 16]) -> Option<HeldDispatcher> {
        let scopes = self.entries.get_mut(namespace)?;
        let (held, used) = scopes.remove(&scope)?;
        if scopes.is_empty() {
            self.entries.remove(namespace);
        }
        self.recency.remove(&used);
        self.len -= 1;
        Some(held)
    }

    /// Hold `held` for `namespace` at `scope` as the most recently resolved,
    /// replacing what that name held; answers the dispatcher this displaced,
    /// the replaced one or the least recently resolved one dropped to make
    /// room.
    fn insert(
        &mut self,
        namespace: &str,
        scope: [u8; 16],
        held: HeldDispatcher,
    ) -> Option<HeldDispatcher> {
        if let Some(replaced) = self.remove(namespace, scope) {
            self.push(namespace, scope, held);
            return Some(replaced);
        }
        let evicted = if self.len >= self.capacity.get() {
            self.recency
                .pop_first()
                .and_then(|(_, (oldest, oldest_scope))| {
                    let scopes = self.entries.get_mut(oldest.as_str())?;
                    let dropped = scopes.remove(&oldest_scope);
                    if scopes.is_empty() {
                        self.entries.remove(oldest.as_str());
                    }
                    dropped
                })
                .map(|(dropped, _)| {
                    self.len -= 1;
                    dropped
                })
        } else {
            None
        };
        self.push(namespace, scope, held);
        evicted
    }

    fn push(&mut self, namespace: &str, scope: [u8; 16], held: HeldDispatcher) {
        self.clock += 1;
        self.recency
            .insert(self.clock, (namespace.to_owned(), scope));
        let entry = (held, self.clock);
        if let Some(scopes) = self.entries.get_mut(namespace) {
            scopes.insert(scope, entry);
        } else {
            self.entries
                .insert(namespace.to_owned(), HashMap::from([(scope, entry)]));
        }
        self.len += 1;
    }
}

/// Resolves tenant credentials into dispatchers bound to this shard's embedder.
pub struct StoreTenantEmbedderResolver {
    /// The store that resolves and opens tenant embedding credentials.
    credentials: Arc<LlmCredentialAccess>,
    /// The process-wide pool used to serve tenant embedding endpoints.
    transports: Arc<dyn EmbedTransportPool>,
    /// The vector space this deployment's arena is bound to, as the hosted
    /// embedding fingerprint hashes it.
    bound_identity: VectorSpaceIdentity,
    /// The fingerprint every dispatcher handed out by this resolver reports.
    shard_embedding_model_fp: [u8; 16],
    /// The deployment's egress policy: a dispatcher is built only for an
    /// endpoint it admits.
    egress: EgressPolicy,
    /// At most one dispatcher per namespace and credential scope, bounded.
    dispatchers: Mutex<DispatcherLru>,
}

/// Hosts a tenant's embedder while answering the shard's bound fingerprint.
struct ShardBoundEmbedder {
    /// The tenant's hosted embedding client and transport.
    inner: ApiDispatcher<OpenAiEmbeddings>,
    /// The shard fingerprint stamped onto rows embedded through this client.
    fingerprint: [u8; 16],
    /// The credential this client embeds under, as the cue cache keys it.
    credential_identity: [u8; 16],
}

/// Renders the shared transport cache with a count and never a credential.
impl std::fmt::Debug for SharedEgressTransports {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedEgressTransports")
            .field("cached_transports", &self.transports.lock().len())
            .finish_non_exhaustive()
    }
}

impl SharedEgressTransports {
    /// Creates an empty shared transport cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl EmbedTransportPool for SharedEgressTransports {
    /// Returns the cached or newly built transport for an endpoint.
    fn transport_for(
        &self,
        namespace: &str,
        kind: ProviderKind,
        base_url: &str,
    ) -> Option<Arc<dyn EmbedTransport>> {
        let key = (kind, base_url.to_string());
        let endpoint = {
            let mut transports = self.transports.lock();
            if let Some(found) = transports.get(&key) {
                found.clone()
            } else {
                let built: Arc<dyn EmbedTransport> =
                    Arc::new(ReqwestTransport::new(kind.as_str(), OpenAiEmbeddings::AUTH));
                transports.insert(key, built.clone());
                built
            }
        };
        Some(
            brain_llm::providers::pool::global().limited_embed_transport(
                endpoint,
                brain_llm::CredentialScope::from_identifier(namespace),
            ),
        )
    }
}

/// Renders the dispatcher cache with a count and never a credential.
impl std::fmt::Debug for StoreTenantEmbedderResolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let dispatchers = self.dispatchers.lock();
        f.debug_struct("StoreTenantEmbedderResolver")
            .field("cached_dispatchers", &dispatchers.len())
            .field("dispatcher_capacity", &dispatchers.capacity)
            .finish_non_exhaustive()
    }
}

impl StoreTenantEmbedderResolver {
    /// Creates a resolver bound to the shard's embedding fingerprint and
    /// vector space that keeps at most `dispatcher_capacity` built
    /// dispatchers, and builds a dispatcher only for an endpoint `egress`
    /// admits.
    #[must_use]
    pub fn new(
        credentials: Arc<LlmCredentialAccess>,
        transports: Arc<dyn EmbedTransportPool>,
        bound_identity: VectorSpaceIdentity,
        shard_embedding_model_fp: [u8; 16],
        dispatcher_capacity: NonZeroUsize,
        egress: EgressPolicy,
    ) -> Self {
        Self {
            credentials,
            transports,
            bound_identity,
            shard_embedding_model_fp,
            egress,
            dispatchers: Mutex::new(DispatcherLru::new(dispatcher_capacity)),
        }
    }

    /// Builds a dispatcher according to the credential's provider dialect.
    fn build(
        &self,
        namespace: &str,
        space: [u8; 16],
        status: &CredentialStatus,
    ) -> Result<Arc<dyn Dispatcher>, TenantEmbedderResolutionError> {
        use TenantEmbedderResolutionError as Error;

        if status.kind != ProviderKind::OpenAi {
            return Err(Error::UnsupportedProvider);
        }
        let endpoint = EmbedEndpoint::over(
            self.egress,
            &status.provider,
            &status.base_url,
            &status.model,
            u32::try_from(VECTOR_DIM).expect("the stored width fits a u32"),
        )
        .map_err(redacted_endpoint_error)?;
        let transport = self
            .transports
            .transport_for(namespace, status.kind, &status.base_url)
            .ok_or(Error::TransportUnavailable)?;

        let (opened_status, key) = self
            .credentials
            .open(namespace, space, CredentialPurpose::Embedding)
            .map_err(Error::CredentialOpen)?
            .ok_or(Error::CredentialChanged)?;
        if opened_status != *status {
            return Err(Error::CredentialChanged);
        }
        let api_key = std::str::from_utf8(&key).map_err(Error::InvalidCredential)?;
        let (window, request_limits) = brain_llm::providers::pool::embed_key(
            &status.base_url,
            api_key,
            &status.model,
            brain_llm::OPENAI_REQUEST_LIMITS,
        );
        let provider = OpenAiEmbeddings::new(endpoint, api_key)
            .ok_or(Error::DispatcherBuild)?
            .with_request_limits(request_limits);
        Ok(Arc::new(ShardBoundEmbedder {
            inner: ApiDispatcher::with_transport(provider, transport, &self.bound_identity)
                .with_admission(
                    window,
                    brain_llm::CredentialScope::from_identifier(namespace),
                ),
            fingerprint: self.shard_embedding_model_fp,
            credential_identity: credential_identity(namespace, status),
        }))
    }
}

/// The identity of the credential `status` describes in `namespace`: a digest
/// of where it is registered, what it reaches and when it was registered.
/// Re-registering, re-pointing or re-scoping yields a different identity. The
/// key material and its fingerprint are not inputs.
fn credential_identity(namespace: &str, status: &CredentialStatus) -> [u8; 16] {
    let mut hasher =
        blake3::Hasher::new_derive_key("brain-db tenant embedding credential identity");
    for field in [
        namespace.as_bytes(),
        status.kind.as_str().as_bytes(),
        status.provider.as_bytes(),
        status.base_url.as_bytes(),
        status.model.as_bytes(),
    ] {
        hasher.update(&(field.len() as u64).to_le_bytes());
        hasher.update(field);
    }
    hasher.update(&status.space);
    hasher.update(&status.created_at_unix_nanos.to_le_bytes());
    let digest = hasher.finalize();
    let mut identity = [0u8; 16];
    identity.copy_from_slice(&digest.as_bytes()[..16]);
    identity
}

fn redacted_endpoint_error(error: EndpointError) -> TenantEmbedderResolutionError {
    let reason = match error {
        EndpointError::Policy { .. } => "URL refused by provider egress policy",
        EndpointError::MissingApiVersion { .. } => "missing API version",
        EndpointError::Blank { .. } => "blank required field",
        EndpointError::UnsupportedDimensions { .. } => "unsupported embedding dimensions",
    };
    TenantEmbedderResolutionError::InvalidEndpoint(reason)
}

impl TenantEmbedderResolver for StoreTenantEmbedderResolver {
    /// Returns the embedder for this tenant at this scope. A held dispatcher
    /// for the same credential costs one point read and avoids opening the
    /// sealed key. A resolution drops every held dispatcher it shows to be
    /// superseded: the one at the requested space when a broader row now
    /// answers, both when no row answers, and the held one at the answering
    /// scope when its credential differs.
    fn embedder_for(
        &self,
        namespace: &str,
        space: [u8; 16],
    ) -> Result<Option<Arc<dyn Dispatcher>>, TenantEmbedderResolutionError> {
        let resolved = self
            .credentials
            .resolve(namespace, space, CredentialPurpose::Embedding)
            .map_err(TenantEmbedderResolutionError::CredentialLookup)?;
        let mut superseded = [None, None];
        {
            let mut held = self.dispatchers.lock();
            match &resolved {
                None => {
                    superseded[0] = held.remove(namespace, space);
                    superseded[1] = held.remove(namespace, SPACE_BASE);
                }
                Some(status) => {
                    if status.space != space {
                        superseded[0] = held.remove(namespace, space);
                    }
                    if let Some(found) = held.get(namespace, status.space) {
                        if found.status == *status {
                            return Ok(Some(found.dispatcher.clone()));
                        }
                    }
                    superseded[1] = held.remove(namespace, status.space);
                }
            }
        }
        drop(superseded);
        let Some(status) = resolved else {
            return Ok(None);
        };
        let dispatcher = self.build(namespace, space, &status)?;
        let current = self
            .credentials
            .resolve(namespace, space, CredentialPurpose::Embedding)
            .map_err(TenantEmbedderResolutionError::CredentialLookup)?;
        if current.as_ref() != Some(&status) {
            return Err(TenantEmbedderResolutionError::CredentialChanged);
        }
        let mut held = self.dispatchers.lock();
        if let Some(found) = held.get(namespace, status.space) {
            if found.status == status {
                return Ok(Some(Arc::clone(&found.dispatcher)));
            }
        }
        let displaced = held.insert(
            namespace,
            status.space,
            HeldDispatcher {
                status,
                dispatcher: dispatcher.clone(),
            },
        );
        // The map's reference is released after the lock; a request still
        // holding the displaced dispatcher keeps it alive.
        drop(held);
        drop(displaced);
        Ok(Some(dispatcher))
    }
}

impl Dispatcher for ShardBoundEmbedder {
    /// Embeds text through the tenant's hosted embedder.
    fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
        self.inner.embed(text)
    }

    /// Embeds a batch through the tenant's hosted embedder.
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
        self.inner.embed_batch(texts)
    }

    /// Embeds a query through the tenant's hosted embedder.
    fn embed_query<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
        self.inner.embed_query(text)
    }

    /// Embeds a batch of queries through the tenant's hosted embedder.
    ///
    /// Forwarded rather than defaulted: the default lays the query prefix in
    /// front of each text and sends the batch down the passage path, which
    /// embeds queries as passages for any provider that marks its query side
    /// by a request field instead of by a prefix.
    fn embed_query_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
        self.inner.embed_query_batch(texts)
    }

    /// Returns the tenant embedder's query prefix.
    fn query_prefix(&self) -> &str {
        self.inner.query_prefix()
    }

    /// States whether the tenant embedder's two sides are one vector.
    ///
    /// The tenant's provider answers this, never this wrapper: a wrapper
    /// claiming asymmetry for a symmetric provider keeps two cache rows for
    /// one vector, and claiming symmetry for an asymmetric one serves a
    /// passage vector to a query.
    fn query_is_symmetric(&self) -> bool {
        self.inner.query_is_symmetric()
    }

    /// Returns what one request to the tenant's embedder may carry.
    fn batch_limits(&self) -> brain_embed::BatchLimits {
        self.inner.batch_limits()
    }

    /// Returns the tenant embedder's concurrency limit.
    fn max_concurrent_passes(&self) -> usize {
        self.inner.max_concurrent_passes()
    }

    /// States whether embedding occupies the caller's thread.
    fn occupies_calling_thread(&self) -> bool {
        self.inner.occupies_calling_thread()
    }

    /// Names the tenant credential this client embeds under.
    fn credential_identity(&self) -> Option<[u8; 16]> {
        Some(self.credential_identity)
    }

    /// Returns the shard fingerprint stamped onto vectors from this dispatcher.
    fn fingerprint(&self) -> [u8; 16] {
        self.fingerprint
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;
    use brain_crypto::{generate_kek, KeyRing};
    use brain_embed::CueCache;
    use brain_llm::embedding::transport::{EmbedHttpFuture, EmbedHttpRequest, EmbedHttpResponse};
    use brain_llm::embedding::{VectorSpaceReference, IDENTITY_PROBE_INPUTS};
    use brain_metadata::llm_credential::{CredentialWrite, ShardNamespaceDirectory};
    use brain_metadata::tables::scope::DeclScope;

    const NS: &str = "acme";
    const OTHER_NS: &str = "globex";
    const NOW: u64 = 1_700_000_000_000_000_000;
    const TENANT_SPACE: [u8; 16] = [7; 16];
    const ANOTHER_SPACE: [u8; 16] = [9; 16];
    const SHARD_FP: [u8; 16] = [0xAB; 16];
    const PROVIDER: &str = "acme-embed";
    const BASE_URL: &str = "https://embed.acme.example/v1";
    const OTHER_BASE_URL: &str = "https://embed.globex.example/v1";
    const MODEL: &str = "text-embedding-3-small";

    /// A reference set this deployment could have measured: one distinct unit
    /// row per probe input, at the width Brain stores.
    fn bound_identity() -> VectorSpaceIdentity {
        let rows: Vec<Vec<f32>> = (0..IDENTITY_PROBE_INPUTS.len())
            .map(|row| {
                let mut lanes = vec![0.0_f32; VECTOR_DIM];
                lanes[row] = 1.0;
                lanes
            })
            .collect();
        VectorSpaceReference::measure(&rows)
            .expect("a reference set")
            .identity()
    }

    struct ScriptedTransport {
        seen: Mutex<Vec<(String, String)>>,
    }

    impl std::fmt::Debug for ScriptedTransport {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("ScriptedTransport")
                .field("request_count", &self.seen.lock().len())
                .finish_non_exhaustive()
        }
    }

    impl ScriptedTransport {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                seen: Mutex::new(Vec::new()),
            })
        }

        fn keys(&self) -> Vec<String> {
            self.seen
                .lock()
                .iter()
                .map(|(_, key)| key.clone())
                .collect()
        }

        fn urls(&self) -> Vec<String> {
            self.seen
                .lock()
                .iter()
                .map(|(url, _)| url.clone())
                .collect()
        }
    }

    impl EmbedTransport for ScriptedTransport {
        fn post<'a>(&'a self, request: EmbedHttpRequest) -> EmbedHttpFuture<'a> {
            self.seen.lock().push((request.url, request.api_key));
            Box::pin(async move { Ok(EmbedHttpResponse::new(200, 0, one_row_body())) })
        }
    }

    fn one_row_body() -> Vec<u8> {
        let mut raw = Vec::with_capacity(VECTOR_DIM * 4);
        for lane in 0..VECTOR_DIM {
            raw.extend_from_slice(&(if lane == 0 { 1.0_f32 } else { 0.0 }).to_le_bytes());
        }
        let encoded = base64::engine::general_purpose::STANDARD.encode(raw);
        serde_json::to_vec(&serde_json::json!({
            "data": [{"index": 0, "embedding": encoded}],
        }))
        .expect("a response body")
    }

    #[derive(Debug)]
    struct OnePool(Arc<ScriptedTransport>);

    impl EmbedTransportPool for OnePool {
        fn transport_for(
            &self,
            _namespace: &str,
            _kind: ProviderKind,
            _base_url: &str,
        ) -> Option<Arc<dyn EmbedTransport>> {
            Some(self.0.clone())
        }
    }

    #[derive(Debug)]
    struct NoPool;

    impl EmbedTransportPool for NoPool {
        fn transport_for(
            &self,
            _namespace: &str,
            _kind: ProviderKind,
            _base_url: &str,
        ) -> Option<Arc<dyn EmbedTransport>> {
            None
        }
    }

    /// A one-shard deployment holding `NS` and `OTHER_NS`, and an access
    /// facade over the directories they own. Each namespace's credentials
    /// land in its own directory under `dir`.
    fn directory(dir: &tempfile::TempDir) -> Arc<ShardNamespaceDirectory> {
        let shard = Arc::new(
            brain_metadata::MetadataDb::open(dir.path().join("metadata.redb"))
                .expect("the shard store"),
        );
        {
            let wtxn = shard.write_txn().expect("a write transaction");
            for namespace in [NS, OTHER_NS] {
                brain_metadata::namespace::namespace_intern_or_get(&wtxn, namespace, NOW)
                    .expect("intern the namespace");
            }
            wtxn.commit().expect("commit");
        }
        let stores =
            brain_planner::executor::context::NamespaceStores::new(shard, dir.path().to_path_buf());
        Arc::new(ShardNamespaceDirectory::new(
            stores.shared().clone(),
            stores.catalog().clone(),
        ))
    }

    fn access(dir: &tempfile::TempDir, ring: KeyRing) -> Arc<LlmCredentialAccess> {
        Arc::new(LlmCredentialAccess::new(Arc::new(ring), directory(dir)))
    }

    fn ring() -> KeyRing {
        KeyRing::new(1, generate_kek().expect("a kek").as_ref()).expect("a key ring")
    }

    fn register(
        access: &LlmCredentialAccess,
        scope: DeclScope<'_>,
        purpose: CredentialPurpose,
        base_url: &str,
        api_key: &str,
        at: u64,
    ) {
        access
            .put(
                scope,
                CredentialWrite {
                    purpose,
                    kind: ProviderKind::OpenAi,
                    provider: PROVIDER,
                    base_url,
                    model: MODEL,
                    api_key,
                },
                at,
            )
            .expect("register");
    }

    fn resolver(
        access: Arc<LlmCredentialAccess>,
        transport: &Arc<ScriptedTransport>,
    ) -> StoreTenantEmbedderResolver {
        StoreTenantEmbedderResolver::new(
            access,
            Arc::new(OnePool(transport.clone())),
            bound_identity(),
            SHARD_FP,
            DEFAULT_TENANT_DISPATCHERS,
            EgressPolicy::Hosted,
        )
    }

    fn embed_once(d: &Arc<dyn Dispatcher>) {
        let vector = futures_lite::future::block_on(d.embed("a memory"))
            .expect("the scripted endpoint answers");
        assert_eq!(vector[0], 1.0);
    }

    #[test]
    fn tenant_embedder_unlocked_resolve_lets_other_namespaces_proceed() {
        use crate::shard::credential_resolver::tests::ParkedCredentialDirectory;
        use std::sync::mpsc;
        use std::time::Duration;

        // Park either the initial resolution or the post-build recheck.
        for park_on_call in [1, 3] {
            let dir = tempfile::tempdir().unwrap();
            let directory = directory(&dir);
            let ring = Arc::new(ring());
            {
                let seed = LlmCredentialAccess::new(Arc::clone(&ring), directory.clone());
                for namespace in [NS, OTHER_NS] {
                    register(
                        &seed,
                        DeclScope::base(namespace),
                        CredentialPurpose::Embedding,
                        BASE_URL,
                        "sk-tenant-embedding",
                        NOW,
                    );
                }
            }
            let (parked, entered, release) =
                ParkedCredentialDirectory::new(directory, NS, park_on_call);
            let access = Arc::new(LlmCredentialAccess::new(ring, parked));
            let resolver = resolver(access, &ScriptedTransport::new());
            let held = resolver
                .embedder_for(OTHER_NS, SPACE_BASE)
                .unwrap()
                .unwrap();

            std::thread::scope(|threads| {
                let first = threads.spawn(|| resolver.embedder_for(NS, SPACE_BASE));
                entered
                    .recv_timeout(Duration::from_secs(2))
                    .expect("namespace A must reach its credential lookup");
                let (done, result) = mpsc::channel();
                let resolver = &resolver;
                let sibling = threads.spawn(move || {
                    let dispatcher = resolver.embedder_for(OTHER_NS, SPACE_BASE);
                    done.send(dispatcher)
                        .expect("report namespace B resolution");
                });

                let resolved = result.recv_timeout(Duration::from_secs(2));
                release.send(()).expect("release namespace A lookup");
                assert!(first.join().unwrap().unwrap().is_some());
                sibling.join().unwrap();
                let found = resolved
                    .expect("namespace B stalled behind namespace A's credential lookup")
                    .unwrap()
                    .unwrap();
                assert!(Arc::ptr_eq(&held, &found));
            });
        }
    }

    /// A registered embedding credential at the namespace base serves that tenant's embedder.
    #[test]
    fn a_registered_credential_embeds_on_the_tenants_own_key() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let tenant_access = access(&dir, ring());
        register(
            &tenant_access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-tenant-embedding",
            NOW,
        );
        let transport = ScriptedTransport::new();
        let resolver = resolver(tenant_access, &transport);
        let dispatcher = resolver
            .embedder_for(NS, SPACE_BASE)
            .expect("tenant resolution")
            .expect("the tenant embedder");
        embed_once(&dispatcher);
        assert_eq!(transport.keys(), vec!["sk-tenant-embedding"]);
        assert_eq!(
            transport.urls(),
            vec!["https://embed.acme.example/v1/embeddings"]
        );
    }

    /// Each namespace resolves its own endpoint and its own key. A resolution
    /// that took one tenant's row and another tenant's key would send a
    /// tenant's credential to an endpoint they never registered.
    #[test]
    fn each_namespace_resolves_its_own_endpoint_and_its_own_key() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let access = access(&dir, ring());
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-acme",
            NOW,
        );
        register(
            &access,
            DeclScope::base(OTHER_NS),
            CredentialPurpose::Embedding,
            OTHER_BASE_URL,
            "sk-globex",
            NOW,
        );
        let transport = ScriptedTransport::new();
        let resolver = resolver(access, &transport);
        embed_once(
            &resolver
                .embedder_for(NS, SPACE_BASE)
                .expect("tenant resolution")
                .expect("the first tenant's embedder"),
        );
        embed_once(
            &resolver
                .embedder_for(OTHER_NS, SPACE_BASE)
                .expect("tenant resolution")
                .expect("the second tenant's embedder"),
        );
        assert_eq!(transport.keys(), vec!["sk-acme", "sk-globex"]);
        assert_eq!(
            transport.urls(),
            vec![
                "https://embed.acme.example/v1/embeddings",
                "https://embed.globex.example/v1/embeddings"
            ]
        );
    }

    /// A known namespace with no embedding credential resolves to absence.
    #[test]
    fn a_namespace_with_no_credential_resolves_to_absence() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let tenant_access = access(&dir, ring());
        register(
            &tenant_access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-tenant-embedding",
            NOW,
        );
        let transport = ScriptedTransport::new();
        let tenant = resolver(tenant_access, &transport);
        assert!(tenant.embedder_for(OTHER_NS, SPACE_BASE).unwrap().is_none());

        let empty_dir = tempfile::tempdir().expect("an empty temp dir");
        let empty = resolver(access(&empty_dir, ring()), &transport);
        assert!(empty.embedder_for(NS, SPACE_BASE).unwrap().is_none());
        assert!(transport.keys().is_empty());
    }

    /// A space-scoped embedding credential shadows the namespace-wide credential.
    #[test]
    fn a_space_row_beats_the_namespace_base() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let access = access(&dir, ring());
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-namespace-wide",
            NOW,
        );
        register(
            &access,
            DeclScope::space(NS, TENANT_SPACE),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-space-scoped",
            NOW + 1,
        );
        let transport = ScriptedTransport::new();
        let resolver = resolver(access, &transport);
        embed_once(
            &resolver
                .embedder_for(NS, TENANT_SPACE)
                .expect("tenant resolution")
                .expect("the space embedder"),
        );
        embed_once(
            &resolver
                .embedder_for(NS, ANOTHER_SPACE)
                .expect("tenant resolution")
                .expect("the namespace embedder"),
        );
        assert_eq!(
            transport.keys(),
            vec!["sk-space-scoped", "sk-namespace-wide"]
        );
    }

    /// A chat credential cannot satisfy an embedding-purpose resolution.
    #[test]
    fn a_chat_credential_does_not_satisfy_an_embedding_resolution() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let access = access(&dir, ring());
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Chat,
            BASE_URL,
            "sk-chat-only",
            NOW,
        );
        let transport = ScriptedTransport::new();
        assert!(resolver(access, &transport)
            .embedder_for(NS, SPACE_BASE)
            .unwrap()
            .is_none());
        assert!(transport.keys().is_empty());
    }

    /// A credential sealed by an unrelated key ring produces an open failure.
    #[test]
    fn an_unsealable_row_has_a_typed_open_failure() {
        let dir = tempfile::tempdir().expect("a temp dir");
        {
            let first = access(&dir, ring());
            register(
                &first,
                DeclScope::base(NS),
                CredentialPurpose::Embedding,
                BASE_URL,
                "sk-tenant-embedding",
                NOW,
            );
        }
        let second = access(&dir, ring());
        let transport = ScriptedTransport::new();
        assert!(matches!(
            resolver(second, &transport).embedder_for(NS, SPACE_BASE),
            Err(TenantEmbedderResolutionError::CredentialOpen(_))
        ));
        assert!(transport.keys().is_empty());
    }

    /// A tenant dispatcher reports the shard fingerprint rather than its endpoint's fingerprint.
    #[test]
    fn a_tenant_dispatcher_reports_the_shards_bound_fingerprint() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let access = access(&dir, ring());
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-tenant-embedding",
            NOW,
        );
        let transport = ScriptedTransport::new();
        let resolver = resolver(access, &transport);
        let dispatcher = resolver
            .embedder_for(NS, SPACE_BASE)
            .expect("tenant resolution")
            .expect("the tenant embedder");
        let identity_fp = brain_embed::compute_api_fingerprint(
            bound_identity().as_str(),
            u32::try_from(VECTOR_DIM).expect("the stored width fits a u32"),
            true,
        );
        assert_ne!(identity_fp, SHARD_FP);
        assert_eq!(dispatcher.fingerprint(), SHARD_FP);
    }

    /// A transport pool that declines the endpoint returns a resolution fault.
    #[test]
    fn a_pool_that_serves_no_transport_is_unavailable() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let access = access(&dir, ring());
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-tenant-embedding",
            NOW,
        );
        let resolver = StoreTenantEmbedderResolver::new(
            access,
            Arc::new(NoPool),
            bound_identity(),
            SHARD_FP,
            DEFAULT_TENANT_DISPATCHERS,
            EgressPolicy::Hosted,
        );
        assert!(matches!(
            resolver.embedder_for(NS, SPACE_BASE),
            Err(TenantEmbedderResolutionError::TransportUnavailable)
        ));
    }

    /// Under the hosted egress policy a cleartext public endpoint is not an
    /// endpoint a client may be built for.
    #[test]
    fn an_endpoint_no_credential_may_be_sent_to_is_invalid() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let access = access(&dir, ring());
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            "http://embed.acme.example/v1",
            "sk-tenant-embedding",
            NOW,
        );
        let transport = ScriptedTransport::new();
        assert!(matches!(
            resolver(access, &transport).embedder_for(NS, SPACE_BASE),
            Err(TenantEmbedderResolutionError::InvalidEndpoint(
                "URL refused by provider egress policy"
            ))
        ));
        assert!(transport.keys().is_empty());
    }

    /// The resolver checks endpoints under the policy it was built with: the
    /// development policy admits the cleartext endpoint the hosted one refuses.
    #[test]
    fn a_development_deployment_admits_a_cleartext_endpoint() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let access = access(&dir, ring());
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            "http://embed.acme.example/v1",
            "sk-tenant-embedding",
            NOW,
        );
        let transport = ScriptedTransport::new();
        let resolver = StoreTenantEmbedderResolver::new(
            access,
            Arc::new(OnePool(transport.clone())),
            bound_identity(),
            SHARD_FP,
            DEFAULT_TENANT_DISPATCHERS,
            EgressPolicy::Development,
        );
        assert!(matches!(resolver.embedder_for(NS, SPACE_BASE), Ok(Some(_))));
    }

    fn cached_dispatchers(resolver: &StoreTenantEmbedderResolver) -> String {
        format!("{resolver:?}")
    }

    /// A re-registered key reaches the new key, reports a new credential
    /// identity, and replaces the dispatcher that held the old key.
    #[test]
    fn a_rotation_changes_the_credential_identity_and_drops_the_old_dispatcher() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let access = access(&dir, ring());
        let transport = ScriptedTransport::new();
        let resolver = resolver(access.clone(), &transport);
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-first-key",
            NOW,
        );
        let first = resolver
            .embedder_for(NS, SPACE_BASE)
            .expect("tenant resolution")
            .expect("the first tenant embedder");
        embed_once(&first);
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-second-key",
            NOW + 1,
        );
        let rotated = resolver
            .embedder_for(NS, SPACE_BASE)
            .expect("tenant resolution")
            .expect("the rotated tenant embedder");
        embed_once(&rotated);
        assert_eq!(transport.keys(), vec!["sk-first-key", "sk-second-key"]);

        let (old_id, new_id) = (first.credential_identity(), rotated.credential_identity());
        assert!(
            old_id.is_some() && new_id.is_some(),
            "a tenant names its credential"
        );
        assert_ne!(old_id, new_id, "a rotation is a new credential identity");
        assert!(
            cached_dispatchers(&resolver).contains("cached_dispatchers: 1"),
            "the superseded dispatcher must be dropped: {}",
            cached_dispatchers(&resolver)
        );
        // The same credential resolved again is the same dispatcher.
        let again = resolver.embedder_for(NS, SPACE_BASE).unwrap().unwrap();
        assert!(Arc::ptr_eq(&again, &rotated));
        assert_eq!(again.credential_identity(), new_id);
    }

    /// A revoked credential's dispatcher, which holds the revoked key, is
    /// dropped by the first resolution that finds no credential.
    #[test]
    fn a_deleted_credential_drops_its_dispatcher() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let access = access(&dir, ring());
        let transport = ScriptedTransport::new();
        let resolver = resolver(access.clone(), &transport);
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-tenant-embedding",
            NOW,
        );
        register(
            &access,
            DeclScope::space(NS, TENANT_SPACE),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-space-scoped",
            NOW,
        );
        assert!(resolver.embedder_for(NS, TENANT_SPACE).unwrap().is_some());
        assert!(resolver.embedder_for(NS, SPACE_BASE).unwrap().is_some());
        assert!(cached_dispatchers(&resolver).contains("cached_dispatchers: 2"));

        // The space row goes: its space now resolves the base, and the
        // space's dispatcher is dropped.
        assert!(access
            .delete(
                DeclScope::space(NS, TENANT_SPACE),
                CredentialPurpose::Embedding
            )
            .unwrap());
        assert!(resolver.embedder_for(NS, TENANT_SPACE).unwrap().is_some());
        assert!(cached_dispatchers(&resolver).contains("cached_dispatchers: 1"));

        // The base row goes: nothing resolves and nothing is held.
        assert!(access
            .delete(DeclScope::base(NS), CredentialPurpose::Embedding)
            .unwrap());
        assert!(resolver.embedder_for(NS, TENANT_SPACE).unwrap().is_none());
        assert!(cached_dispatchers(&resolver).contains("cached_dispatchers: 0"));
    }

    /// The identity is a function of where and when the credential was
    /// registered, never of the key: two keys registered alike share one, and
    /// it holds no byte run of the key.
    #[test]
    fn the_credential_identity_never_carries_the_key() {
        let status = |created_at| CredentialStatus {
            purpose: CredentialPurpose::Embedding,
            kind: ProviderKind::OpenAi,
            provider: PROVIDER.to_owned(),
            base_url: BASE_URL.to_owned(),
            model: MODEL.to_owned(),
            fingerprint: "abcd".to_owned(),
            created_at_unix_nanos: created_at,
            space: SPACE_BASE,
        };
        let one = credential_identity(NS, &status(NOW));
        let mut other_fingerprint = status(NOW);
        other_fingerprint.fingerprint = "wxyz".to_owned();
        assert_eq!(
            one,
            credential_identity(NS, &other_fingerprint),
            "the key's fingerprint is not an input"
        );
        assert_ne!(one, credential_identity(NS, &status(NOW + 1)));
        assert_ne!(one, credential_identity(OTHER_NS, &status(NOW)));
        let mut moved = status(NOW);
        moved.base_url = OTHER_BASE_URL.to_owned();
        assert_ne!(one, credential_identity(NS, &moved));
    }

    /// Two spaces inheriting one base row share the dispatcher cached for that resolved scope.
    #[test]
    fn two_spaces_inheriting_the_base_share_one_dispatcher() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let access = access(&dir, ring());
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-tenant-embedding",
            NOW,
        );
        let transport = ScriptedTransport::new();
        let resolver = resolver(access, &transport);
        assert!(resolver.embedder_for(NS, TENANT_SPACE).unwrap().is_some());
        assert!(resolver.embedder_for(NS, ANOTHER_SPACE).unwrap().is_some());
        assert!(format!("{resolver:?}").contains("cached_dispatchers: 1"));
    }

    fn resolver_over(
        access: Arc<LlmCredentialAccess>,
        transport: &Arc<ScriptedTransport>,
        dispatcher_capacity: usize,
    ) -> StoreTenantEmbedderResolver {
        StoreTenantEmbedderResolver::new(
            access,
            Arc::new(OnePool(transport.clone())),
            bound_identity(),
            SHARD_FP,
            NonZeroUsize::new(dispatcher_capacity).expect("a capacity"),
            EgressPolicy::Hosted,
        )
    }

    fn shared_cue_cache() -> Arc<CueCache> {
        Arc::new(
            CueCache::new(
                64 * brain_embed::ENTRY_BYTES as u64,
                NonZeroUsize::new(4).expect("four stripes"),
            )
            .expect("the system random source answers"),
        )
    }

    fn recall_cue(resolver: &StoreTenantEmbedderResolver, cache: &CueCache, namespace: &str) {
        recall_cue_in(resolver, cache, namespace, TENANT_SPACE);
    }

    /// Resolve the tenant's embedder and cue through the cache scoped to the
    /// namespace and space, as a RECALL does.
    fn recall_cue_in(
        resolver: &StoreTenantEmbedderResolver,
        cache: &CueCache,
        namespace: &str,
        space: [u8; 16],
    ) {
        let dispatcher = resolver
            .embedder_for(namespace, space)
            .expect("tenant resolution")
            .expect("the tenant embedder");
        let scoped = cache.scoped(namespace, space, &dispatcher);
        let vector = futures_lite::future::block_on(scoped.embed_query("who owns billing"))
            .expect("the scripted endpoint answers");
        assert_eq!(vector[0], 1.0);
    }

    /// A BYO-key tenant's repeated cue is answered from the cue cache, on
    /// this shard and on any other shard sharing the store.
    #[test]
    fn a_tenants_repeated_cue_is_answered_from_the_cue_cache() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let access = access(&dir, ring());
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-tenant-embedding",
            NOW,
        );
        let transport = ScriptedTransport::new();
        let cue_cache = shared_cue_cache();
        let shard_a = resolver_over(access.clone(), &transport, 4);
        let shard_b = resolver_over(access, &transport, 4);
        recall_cue(&shard_a, &cue_cache, NS);
        recall_cue(&shard_a, &cue_cache, NS);
        recall_cue(&shard_b, &cue_cache, NS);
        assert_eq!(
            transport.keys(),
            vec!["sk-tenant-embedding"],
            "one provider call; the repeats are cache hits",
        );
        assert_eq!(cue_cache.stats().entries(), 1);
    }

    /// Two tenants cueing the same text under credentials registered at the
    /// same instant each reach their own endpoint on their own key: neither
    /// is answered from the other's row.
    #[test]
    fn the_same_cue_under_two_tenants_never_answers_across() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let access = access(&dir, ring());
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-acme",
            NOW,
        );
        register(
            &access,
            DeclScope::base(OTHER_NS),
            CredentialPurpose::Embedding,
            OTHER_BASE_URL,
            "sk-globex",
            NOW,
        );
        let transport = ScriptedTransport::new();
        let cue_cache = shared_cue_cache();
        let resolver = resolver_over(access, &transport, 4);
        recall_cue(&resolver, &cue_cache, NS);
        recall_cue(&resolver, &cue_cache, OTHER_NS);
        recall_cue(&resolver, &cue_cache, NS);
        recall_cue(&resolver, &cue_cache, OTHER_NS);
        assert_eq!(
            transport.keys(),
            vec!["sk-acme", "sk-globex"],
            "each tenant's first cue reaches its own key; repeats hit its own row",
        );
        assert_eq!(
            cue_cache.stats().entries(),
            2,
            "one text, two tenants, two rows"
        );
    }

    /// A rotated credential's first cue misses the rows the previous
    /// credential filled and reaches the new key; its repeat hits.
    #[test]
    fn a_rotated_credential_misses_the_previous_credentials_cues() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let access = access(&dir, ring());
        let transport = ScriptedTransport::new();
        let cue_cache = shared_cue_cache();
        let resolver = resolver_over(access.clone(), &transport, 4);
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-first-key",
            NOW,
        );
        recall_cue(&resolver, &cue_cache, NS);
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-second-key",
            NOW + 1,
        );
        recall_cue(&resolver, &cue_cache, NS);
        recall_cue(&resolver, &cue_cache, NS);
        assert_eq!(transport.keys(), vec!["sk-first-key", "sk-second-key"]);
        assert_eq!(
            cue_cache.stats().entries(),
            2,
            "the old credential's row is never read again"
        );
    }

    /// The dispatcher map holds at most its capacity, dropping the least
    /// recently resolved; a dispatcher a request still holds keeps working
    /// after the map dropped it, and a later resolution builds a fresh one.
    #[test]
    fn map_eviction_keeps_in_flight_dispatchers_alive() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let access = access(&dir, ring());
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-acme",
            NOW,
        );
        register(
            &access,
            DeclScope::base(OTHER_NS),
            CredentialPurpose::Embedding,
            OTHER_BASE_URL,
            "sk-globex",
            NOW,
        );
        let transport = ScriptedTransport::new();
        let resolver = resolver_over(access, &transport, 1);
        let in_flight = resolver
            .embedder_for(NS, SPACE_BASE)
            .expect("tenant resolution")
            .expect("the first tenant's embedder");
        assert_eq!(Arc::strong_count(&in_flight), 2, "the map and the request");

        let other = resolver
            .embedder_for(OTHER_NS, SPACE_BASE)
            .expect("tenant resolution")
            .expect("the second tenant's embedder");
        assert!(format!("{resolver:?}").contains("cached_dispatchers: 1"));
        assert_eq!(
            Arc::strong_count(&in_flight),
            1,
            "eviction released only the map's reference",
        );
        embed_once(&in_flight);
        embed_once(&other);
        assert_eq!(transport.keys(), vec!["sk-acme", "sk-globex"]);

        let rebuilt = resolver
            .embedder_for(NS, SPACE_BASE)
            .expect("tenant resolution")
            .expect("the first tenant's embedder again");
        assert!(
            !Arc::ptr_eq(&rebuilt, &in_flight),
            "an evicted entry is rebuilt"
        );
        assert!(format!("{resolver:?}").contains("cached_dispatchers: 1"));
    }

    /// The least recently resolved dispatcher is the one dropped: resolving
    /// an entry again keeps it over one resolved since.
    #[test]
    fn the_map_drops_the_least_recently_resolved_dispatcher() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let access = access(&dir, ring());
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-acme",
            NOW,
        );
        register(
            &access,
            DeclScope::space(NS, TENANT_SPACE),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-acme-space",
            NOW + 1,
        );
        register(
            &access,
            DeclScope::base(OTHER_NS),
            CredentialPurpose::Embedding,
            OTHER_BASE_URL,
            "sk-globex",
            NOW,
        );
        let transport = ScriptedTransport::new();
        let resolver = resolver_over(access, &transport, 2);
        let base = resolver.embedder_for(NS, SPACE_BASE).unwrap().unwrap();
        let space = resolver.embedder_for(NS, TENANT_SPACE).unwrap().unwrap();
        // Touch the base entry, so the space entry is the oldest.
        let base_again = resolver.embedder_for(NS, SPACE_BASE).unwrap().unwrap();
        assert!(Arc::ptr_eq(&base, &base_again));
        resolver
            .embedder_for(OTHER_NS, SPACE_BASE)
            .unwrap()
            .unwrap();

        let base_kept = resolver.embedder_for(NS, SPACE_BASE).unwrap().unwrap();
        assert!(
            Arc::ptr_eq(&base, &base_kept),
            "the recently resolved entry stays"
        );
        let space_rebuilt = resolver.embedder_for(NS, TENANT_SPACE).unwrap().unwrap();
        assert!(
            !Arc::ptr_eq(&space, &space_rebuilt),
            "the least recently resolved entry was dropped",
        );
    }

    /// A namespace-level and a space-level credential of one tenant,
    /// registered at the same instant on the same endpoint, each fill and
    /// read their own cue rows: the space credential's cue is never answered
    /// from the row the namespace credential filled.
    #[test]
    fn a_space_credential_never_reads_the_namespace_credentials_cues() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let access = access(&dir, ring());
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-namespace-wide",
            NOW,
        );
        register(
            &access,
            DeclScope::space(NS, TENANT_SPACE),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-space-scoped",
            NOW,
        );
        let transport = ScriptedTransport::new();
        let cue_cache = shared_cue_cache();
        let resolver = resolver_over(access, &transport, 4);
        recall_cue_in(&resolver, &cue_cache, NS, ANOTHER_SPACE);
        recall_cue_in(&resolver, &cue_cache, NS, TENANT_SPACE);
        recall_cue_in(&resolver, &cue_cache, NS, ANOTHER_SPACE);
        recall_cue_in(&resolver, &cue_cache, NS, TENANT_SPACE);
        assert_eq!(
            transport.keys(),
            vec!["sk-namespace-wide", "sk-space-scoped"],
            "each credential's first cue reaches its own key; repeats hit its own row",
        );
        assert_eq!(
            cue_cache.stats().entries(),
            2,
            "one text, two credentials, two rows"
        );
    }

    /// The operator's embedder, answering on the operator's key.
    struct OperatorEmbedder {
        calls: std::sync::atomic::AtomicU64,
    }

    impl Dispatcher for OperatorEmbedder {
        fn embed<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
            Box::pin(async move {
                self.calls
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok([0.5; VECTOR_DIM])
            })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(vec![[0.5; VECTOR_DIM]; texts.len()]) })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            SHARD_FP
        }
    }

    /// The operator's embedder and a tenant resolver cache in one store: the
    /// rows both fill are counted against the one budget, and the same text
    /// under the two scopes is two rows, each answered by its own provider.
    #[test]
    fn the_operator_and_a_tenant_resolver_share_one_store() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let access = access(&dir, ring());
        register(
            &access,
            DeclScope::base(NS),
            CredentialPurpose::Embedding,
            BASE_URL,
            "sk-tenant-embedding",
            NOW,
        );
        let transport = ScriptedTransport::new();
        let cue_cache = shared_cue_cache();
        let operator_embedder = Arc::new(OperatorEmbedder {
            calls: std::sync::atomic::AtomicU64::new(0),
        });
        let operator = cue_cache.scoped(
            NS,
            TENANT_SPACE,
            &(operator_embedder.clone() as Arc<dyn Dispatcher>),
        );
        let resolver = resolver_over(access, &transport, 4);

        futures_lite::future::block_on(operator.embed_query("who owns billing"))
            .expect("the operator embeds");
        assert_eq!(cue_cache.stats().entries(), 1);
        recall_cue(&resolver, &cue_cache, NS);
        assert_eq!(
            cue_cache.stats().entries(),
            2,
            "the tenant's row is held in the operator's store",
        );
        futures_lite::future::block_on(operator.embed_query("who owns billing"))
            .expect("the operator embeds");
        recall_cue(&resolver, &cue_cache, NS);
        assert_eq!(
            operator_embedder
                .calls
                .load(std::sync::atomic::Ordering::Relaxed),
            1,
            "the operator's repeat is its own row",
        );
        assert_eq!(transport.keys(), vec!["sk-tenant-embedding"]);
        assert_eq!(cue_cache.stats().entries(), 2);
    }
}
