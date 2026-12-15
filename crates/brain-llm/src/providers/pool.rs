//! Provider adapter and tenant admission state shared by the shard resolvers.
//!
//! Endpoints keep their own adapter entries keyed by wire dialect and URL.
//! Completion and embedding adapters clone the process-wide egress client.
//! The HTTP pool keys sockets by origin and the adapters sign each request
//! with the current credential.
//!
//! The adapter cache drops idle entries and evicts the least recently used
//! entry when full. An adapter eviction leaves established connections in
//! the shared HTTP pool until that pool expires them.
//!
//! What a tenant is held to is explicit: `TenantGate` bounds one tenant's
//! in-flight calls and in-flight bytes. The gate is taken BEFORE the
//! process-wide derivation budget in `crate::admission`, so a tenant waiting
//! on its own ceiling holds none of the budget every other tenant's call draws
//! on.
//!
//! A tenant's derivation calls and its write-path embeds hold SEPARATE call
//! slots. A derivation call is backed by the durable extraction queue, so a
//! parked one defers work; an embed is on the write path with nothing behind
//! it, and an embed parked behind a tenant's own derivation backlog would
//! stall that tenant's acks. The byte ceiling is shared by both, because the
//! memory does not care which shape spent it.
//!
//! An embed takes the tenant's gate and nothing else. Parking an embed on the
//! derivation budget would make a derivation backlog stall every ack.
//!
//! The per-tenant byte ceiling is a share of the ONE derivation budget, not a
//! second budget: every byte still passes `crate::admission`, so no sum over
//! tenants can exceed what the machine was sized for.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::client::LlmClient;
use crate::embedding::transport::{EmbedHttpFuture, EmbedHttpRequest, EmbedTransport};
use crate::providers::anthropic::{AnthropicClient, AnthropicConfig, AnthropicEffort, ModelCaps};
use crate::providers::negotiation::RefusalMemo;
use crate::providers::openai::{OpenAIClient, OpenAiReasoningEffort};
use crate::resolver::CredentialScope;
use crate::router::Provider;

/// Connections one pooled transport keeps warm per host between calls.
pub const IDLE_SOCKETS_PER_TRANSPORT: usize = brain_core::bounds::SOCKETS_PER_PROVIDER_TRANSPORT;

/// Retention of idle endpoint adapters and unheld tenant gates.
pub const TRANSPORT_IDLE_TTL: Duration = Duration::from_secs(300);

/// Permits are kibibytes, so a tenant ceiling of many gibibytes still fits the
/// `u32` that `acquire_many` takes.
const BYTES_PER_PERMIT: u64 = 1024;
const MAX_EXTRACTION_REFUSAL_MODELS: usize = 1024;

/// The idle sockets the whole pool may hold must stay inside half the
/// descriptor soft limit a container ships with; the rest belongs to the
/// shards' data files and io_uring rings.
const _: () = assert!(
    brain_core::bounds::MAX_PROVIDER_TRANSPORTS * IDLE_SOCKETS_PER_TRANSPORT <= 512,
    "the pool's idle sockets must leave the shards their descriptors"
);

/// Identifies one pooled transport: the wire dialect and the endpoint.
type TransportKey = (Provider, String);

/// An endpoint adapter and when a tenant last resolved it.
struct Pooled {
    /// The embeddings transport for this endpoint, built on the first embed
    /// that reaches it and shared by every tenant after.
    embed: Option<Arc<dyn EmbedTransport>>,
    last_used: Instant,
}

/// One tenant's gate, and when a client for that tenant was last built.
struct Registered {
    gate: Arc<TenantGate>,
    last_used: Instant,
}

/// Extraction effort overrides keyed by the exact registered model ID.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct ExtractionProviderSettings {
    anthropic_effort: BTreeMap<String, AnthropicEffort>,
    openai_reasoning_effort: BTreeMap<String, OpenAiReasoningEffort>,
}

impl ExtractionProviderSettings {
    pub fn new(
        anthropic_effort: BTreeMap<String, AnthropicEffort>,
        openai_reasoning_effort: BTreeMap<String, OpenAiReasoningEffort>,
    ) -> Self {
        Self {
            anthropic_effort,
            openai_reasoning_effort,
        }
    }

    pub fn anthropic_effort(&self, model: &str) -> Option<AnthropicEffort> {
        self.anthropic_effort
            .get(model)
            .copied()
            .or_else(|| AnthropicConfig::for_model(model).effort)
    }

    pub fn openai_reasoning_effort(&self, model: &str) -> OpenAiReasoningEffort {
        self.openai_reasoning_effort
            .get(model)
            .copied()
            .unwrap_or_default()
    }

    pub fn anthropic_overrides(&self) -> &BTreeMap<String, AnthropicEffort> {
        &self.anthropic_effort
    }

    pub fn openai_overrides(&self) -> &BTreeMap<String, OpenAiReasoningEffort> {
        &self.openai_reasoning_effort
    }
}

#[derive(Clone, Copy)]
pub enum CompletionPurpose {
    General,
    Extraction,
}

/// The process's provider transports and the tenants drawing on them.
pub struct ClientPool {
    transports: Mutex<HashMap<TransportKey, Pooled>>,
    gates: Mutex<HashMap<CredentialScope, Registered>>,
    transports_max: usize,
    gates_max: usize,
    tenant_calls: usize,
    tenant_budget_bytes: u64,
    idle_ttl: Duration,
    evicted_idle: AtomicU64,
    evicted_for_room: AtomicU64,
    model_caps: Arc<ModelCaps>,
    extraction: ExtractionProviderSettings,
    /// Refusing one effort level does not rule out the level sent by a
    /// general completion on the same model.
    extraction_refusals: Arc<RefusalMemo>,
}

impl std::fmt::Debug for ClientPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClientPool")
            .field("pooled_transports", &self.pooled_transports())
            .field("tenant_gates", &self.tenant_gates())
            .field("transports_max", &self.transports_max)
            .field("tenant_calls", &self.tenant_calls)
            .finish_non_exhaustive()
    }
}

/// The process-wide pool, built on first use at the caps the resolved sizing
/// table carries. The caps are fixed for the life of the process.
pub fn global() -> &'static ClientPool {
    shared_global().as_ref()
}

pub fn shared_global() -> &'static Arc<ClientPool> {
    static POOL: OnceLock<Arc<ClientPool>> = OnceLock::new();
    POOL.get_or_init(|| Arc::new(ClientPool::for_bounds(brain_core::bounds::active())))
}

/// The client for one tenant's resolved credential, from the process-wide
/// pool.
pub fn client_for(
    dialect: Provider,
    base_url: &str,
    model: &str,
    api_key: &str,
    scope: CredentialScope,
) -> Option<Arc<dyn LlmClient>> {
    global().client_for(dialect, base_url, model, api_key, scope)
}

impl ClientPool {
    pub fn for_bounds(bounds: &brain_core::bounds::MachineBounds) -> Self {
        Self::new(
            bounds.provider_transports_max,
            bounds.max_requests_in_flight,
            bounds.tenant_llm_calls,
            bounds.tenant_llm_budget_bytes,
            TRANSPORT_IDLE_TTL,
        )
    }

    #[must_use]
    pub fn with_extraction_settings(mut self, settings: ExtractionProviderSettings) -> Self {
        self.extraction = settings;
        self
    }

    /// A pool holding at most `transports_max` endpoint transports and
    /// `gates_max` idle tenant gates, where one tenant may hold `tenant_calls`
    /// calls and `tenant_budget_bytes` bytes in flight.
    ///
    /// Every count is at least one: a pool that may hold no transport serves no
    /// tenant, and a tenant that may hold no call completes no stage.
    pub fn new(
        transports_max: usize,
        gates_max: usize,
        tenant_calls: usize,
        tenant_budget_bytes: u64,
        idle_ttl: Duration,
    ) -> Self {
        Self {
            transports: Mutex::new(HashMap::new()),
            gates: Mutex::new(HashMap::new()),
            transports_max: transports_max.max(1),
            gates_max: gates_max.max(1),
            tenant_calls: tenant_calls.max(1),
            tenant_budget_bytes,
            idle_ttl,
            evicted_idle: AtomicU64::new(0),
            evicted_for_room: AtomicU64::new(0),
            model_caps: Arc::default(),
            extraction: ExtractionProviderSettings::default(),
            extraction_refusals: Arc::new(RefusalMemo::bounded(MAX_EXTRACTION_REFUSAL_MODELS)),
        }
    }

    /// The client for one tenant's resolved credential.
    ///
    /// The returned client owns its handle on the endpoint's pooled transport
    /// and holds the tenant's gate, so it keeps working after the pool evicts
    /// either. `None` when the key is empty or the dialect is one this build
    /// does not frame: neither is a credential that can be served, and retrying
    /// cannot make it one.
    pub fn client_for(
        &self,
        dialect: Provider,
        base_url: &str,
        model: &str,
        api_key: &str,
        scope: CredentialScope,
    ) -> Option<Arc<dyn LlmClient>> {
        self.completion_client_for(
            dialect,
            base_url,
            model,
            api_key,
            scope,
            CompletionPurpose::General,
        )
    }

    pub fn completion_client_for(
        &self,
        dialect: Provider,
        base_url: &str,
        model: &str,
        api_key: &str,
        scope: CredentialScope,
        purpose: CompletionPurpose,
    ) -> Option<Arc<dyn LlmClient>> {
        let http = self.transport(dialect, base_url);
        let client: Arc<dyn LlmClient> = match dialect {
            Provider::OpenAi => {
                let client = OpenAIClient::over(http, self.gate(scope), model, api_key, base_url)?;
                Arc::new(match purpose {
                    CompletionPurpose::General => client,
                    CompletionPurpose::Extraction => client.with_reasoning_effort(
                        self.extraction.openai_reasoning_effort(model),
                        Arc::clone(&self.extraction_refusals),
                    ),
                })
            }
            Provider::Anthropic => {
                let config = match purpose {
                    CompletionPurpose::General => AnthropicConfig::for_model(model),
                    CompletionPurpose::Extraction => AnthropicConfig {
                        effort: self.extraction.anthropic_effort(model),
                        ..AnthropicConfig::default()
                    },
                };
                Arc::new(AnthropicClient::over_with_model_caps(
                    http,
                    self.gate(scope),
                    model,
                    api_key,
                    base_url,
                    config,
                    Arc::clone(&self.model_caps),
                )?)
            }
            Provider::Unknown => return None,
        };
        Some(client)
    }

    /// Hold an embed transport to one tenant's ceiling.
    ///
    /// The returned transport takes the tenant's embed slot and byte share and
    /// nothing else: a write-path embed never waits on the derivation budget,
    /// so a tenant's derivation backlog cannot stall an ack.
    pub fn limited_embed_transport(
        &self,
        inner: Arc<dyn EmbedTransport>,
        scope: CredentialScope,
    ) -> Arc<dyn EmbedTransport> {
        Arc::new(TenantLimitedEmbed {
            inner,
            gate: self.gate(scope),
        })
    }

    /// Endpoint adapter entries the pool currently holds.
    pub fn pooled_transports(&self) -> usize {
        self.transports.lock().len()
    }

    /// Tenant gates the pool currently holds.
    pub fn tenant_gates(&self) -> usize {
        self.gates.lock().len()
    }

    /// Endpoint adapter entries dropped for exceeding their idle lifetime.
    pub fn evicted_idle(&self) -> u64 {
        self.evicted_idle.load(Ordering::Relaxed)
    }

    /// Endpoint adapter entries dropped to make room for another endpoint.
    pub fn evicted_for_room(&self) -> u64 {
        self.evicted_for_room.load(Ordering::Relaxed)
    }

    /// The most endpoint transports this pool holds.
    pub fn transports_max(&self) -> usize {
        self.transports_max
    }

    /// Calls one tenant may hold in flight.
    pub fn tenant_calls(&self) -> usize {
        self.tenant_calls
    }

    /// Bytes one tenant may hold in flight.
    pub fn tenant_budget_bytes(&self) -> u64 {
        self.tenant_budget_bytes
    }

    /// The pool's entry for one endpoint, swept, capped and touched, with
    /// `pick` reading what the caller needs out of it.
    ///
    /// `pick` runs while the pool is locked, so it does only what reading or
    /// lazily building that endpoint's own handles takes.
    fn with_entry<T>(
        &self,
        dialect: Provider,
        base_url: &str,
        pick: impl FnOnce(&mut Pooled) -> T,
    ) -> T {
        let key: TransportKey = (dialect, base_url.to_string());
        let now = Instant::now();
        let mut held = self.transports.lock();
        let ttl = self.idle_ttl;
        let before = held.len();
        held.retain(|_, pooled| now.saturating_duration_since(pooled.last_used) <= ttl);
        self.evicted_idle
            .fetch_add((before - held.len()) as u64, Ordering::Relaxed);
        if let Some(pooled) = held.get_mut(&key) {
            pooled.last_used = now;
            return pick(pooled);
        }
        while held.len() >= self.transports_max {
            let Some(stale) = held
                .iter()
                .min_by_key(|(_, pooled)| pooled.last_used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            held.remove(&stale);
            self.evicted_for_room.fetch_add(1, Ordering::Relaxed);
        }
        held.insert(
            key,
            Pooled {
                embed: None,
                last_used: now,
            },
        );
        pick(
            held.get_mut(&(dialect, base_url.to_string()))
                .expect("invariant: the entry was just inserted"),
        )
    }

    /// Touch the endpoint entry and return a handle on the process-wide client.
    pub fn transport(&self, dialect: Provider, base_url: &str) -> reqwest::Client {
        self.with_entry(dialect, base_url, |_| ());
        crate::egress::client()
    }

    /// The embeddings transport for one endpoint, held to `scope`'s own
    /// ceiling.
    ///
    /// One transport per endpoint, built by `build` on the first embed that
    /// reaches it and shared by every tenant after, so a thousand tenants on
    /// one endpoint hold one set of sockets. `build` is handed that endpoint's
    /// pooled client.
    ///
    /// Always serves. A tenant at its ceiling waits inside
    /// [`EmbedTransport::post`]; the pool never answers an embed by refusing
    /// it, because a refused embed is one a deployment bills to the operator
    /// rather than to the tenant whose write it is.
    pub fn embed_transport(
        &self,
        dialect: Provider,
        base_url: &str,
        scope: CredentialScope,
        build: impl FnOnce(reqwest::Client) -> Arc<dyn EmbedTransport>,
    ) -> Arc<dyn EmbedTransport> {
        let inner = self.with_entry(dialect, base_url, |pooled| {
            if let Some(held) = &pooled.embed {
                return Arc::clone(held);
            }
            let built = build(crate::egress::client());
            pooled.embed = Some(Arc::clone(&built));
            built
        });
        self.limited_embed_transport(inner, scope)
    }

    /// One tenant's gate, shared by every client and every embed transport
    /// resolved for that tenant.
    ///
    /// A gate a tenant still holds is never dropped, so a tenant's in-flight
    /// accounting cannot be reset underneath it. Only an unheld gate idle past
    /// the ttl is swept, and a tenant holding a gate has a call in flight, which
    /// `crate::admission` already bounds.
    pub fn gate(&self, scope: CredentialScope) -> Arc<TenantGate> {
        let now = Instant::now();
        let mut held = self.gates.lock();
        if let Some(registered) = held.get_mut(&scope) {
            registered.last_used = now;
            return Arc::clone(&registered.gate);
        }
        if held.len() >= self.gates_max {
            let ttl = self.idle_ttl;
            held.retain(|_, registered| {
                Arc::strong_count(&registered.gate) > 1
                    || now.saturating_duration_since(registered.last_used) <= ttl
            });
        }
        let gate = Arc::new(TenantGate::new(self.tenant_calls, self.tenant_budget_bytes));
        held.insert(
            scope,
            Registered {
                gate: Arc::clone(&gate),
                last_used: now,
            },
        );
        gate
    }
}

/// What one tenant may hold against its own provider endpoint: calls in
/// flight, and bytes in flight.
///
/// Both are ceilings on one tenant's share of process-wide capacity. A tenant
/// at either waits for its own calls to finish; it never waits for another
/// tenant's.
#[derive(Debug)]
pub struct TenantGate {
    calls: Arc<Semaphore>,
    embeds: Arc<Semaphore>,
    bytes: Arc<Semaphore>,
    calls_max: usize,
    budget_permits: u32,
    budget_bytes: u64,
}

impl TenantGate {
    /// A gate admitting `calls_max` derivation calls, `calls_max` embeds and
    /// `budget_bytes` bytes at once.
    ///
    /// At least one permit of each: a tenant that may hold neither a call nor
    /// a byte completes no stage.
    pub fn new(calls_max: usize, budget_bytes: u64) -> Self {
        let calls_max = calls_max.max(1);
        let budget_permits = u32::try_from(budget_bytes / BYTES_PER_PERMIT)
            .unwrap_or(u32::MAX)
            .max(1);
        Self {
            calls: Arc::new(Semaphore::new(calls_max)),
            embeds: Arc::new(Semaphore::new(calls_max)),
            bytes: Arc::new(Semaphore::new(budget_permits as usize)),
            calls_max,
            budget_permits,
            budget_bytes,
        }
    }

    /// Wait until this tenant may hold another derivation call of `bytes`, then
    /// admit it.
    pub async fn enter_call(&self, bytes: u64) -> TenantSlot {
        self.enter(&self.calls, bytes).await
    }

    /// Wait until this tenant may hold another write-path embed of `bytes`,
    /// then admit it.
    ///
    /// An embed holds its own slot, so a tenant's derivation backlog cannot
    /// stall that tenant's acks.
    pub async fn enter_embed(&self, bytes: u64) -> TenantSlot {
        self.enter(&self.embeds, bytes).await
    }

    /// The slot is taken before the bytes, in that order for every caller, so
    /// two of one tenant's calls cannot hold what the other waits for. Work
    /// larger than the tenant's whole byte ceiling is admitted alone rather
    /// than waiting for permits that can never all exist.
    async fn enter(&self, slots: &Arc<Semaphore>, bytes: u64) -> TenantSlot {
        let slot = Arc::clone(slots)
            .acquire_owned()
            .await
            .expect("invariant: a tenant gate's slot semaphore is never closed");
        let want = u32::try_from(bytes.div_ceil(BYTES_PER_PERMIT))
            .unwrap_or(u32::MAX)
            .clamp(1, self.budget_permits);
        let held = Arc::clone(&self.bytes)
            .acquire_many_owned(want)
            .await
            .expect("invariant: a tenant gate's byte semaphore is never closed");
        TenantSlot {
            _slot: slot,
            _bytes: held,
        }
    }

    /// Derivation calls this tenant may still start right now.
    pub fn available_calls(&self) -> usize {
        self.calls.available_permits()
    }

    /// Write-path embeds this tenant may still start right now.
    pub fn available_embeds(&self) -> usize {
        self.embeds.available_permits()
    }

    /// Bytes this tenant may still hold right now.
    pub fn available_bytes(&self) -> u64 {
        self.bytes.available_permits() as u64 * BYTES_PER_PERMIT
    }

    /// Calls this tenant may hold at once, per shape.
    pub const fn calls_max(&self) -> usize {
        self.calls_max
    }

    /// Bytes this tenant may hold at once.
    pub const fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }
}

/// One of a tenant's calls, in flight. Releases the slot its shape was
/// admitted against and the tenant's bytes on drop, including when the call is
/// cancelled or panics.
#[derive(Debug)]
pub struct TenantSlot {
    _slot: OwnedSemaphorePermit,
    _bytes: OwnedSemaphorePermit,
}

/// An embed transport held to one tenant's ceiling.
struct TenantLimitedEmbed {
    inner: Arc<dyn EmbedTransport>,
    gate: Arc<TenantGate>,
}

/// Redacts nothing itself: the inner transport's own `Debug` is what renders,
/// and it carries no credential.
impl std::fmt::Debug for TenantLimitedEmbed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TenantLimitedEmbed")
            .field("available_embeds", &self.gate.available_embeds())
            .finish_non_exhaustive()
    }
}

impl EmbedTransport for TenantLimitedEmbed {
    fn post<'a>(&'a self, request: EmbedHttpRequest) -> EmbedHttpFuture<'a> {
        let gate = Arc::clone(&self.gate);
        let inner = Arc::clone(&self.inner);
        let bytes = request.body.len() as u64;
        Box::pin(async move {
            // The embed slot, never the derivation budget: a write-path embed
            // has no durable queue behind it, so parking it on derivation's
            // budget would stall every ack behind a derivation backlog.
            let _slot = gate.enter_embed(bytes).await;
            inner.post(request).await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::transport::EmbedHttpResponse;
    use crate::types::LlmRequest;
    use std::sync::atomic::AtomicUsize;

    use http_body_util::{BodyExt, Full};
    use hyper::body::Bytes;
    use hyper::service::service_fn;
    use hyper::{Request, Response};
    use hyper_util::rt::TokioIo;
    use tokio::net::TcpListener;

    const OPENAI_HOST: &str = "https://api.openai.example/v1";
    const AZURE_HOST: &str = "https://acme-eu.openai.azure.example/openai/v1";
    const MODEL: &str = "gpt-4.1-mini";

    fn tenant(n: u64) -> CredentialScope {
        CredentialScope::from_identifier(&format!("tenant-{n}"))
    }

    /// A pool with caps a test sets, so a cap is exercised rather than
    /// whatever this machine resolved.
    fn pool(transports_max: usize, tenant_calls: usize, budget_bytes: u64) -> ClientPool {
        ClientPool::new(
            transports_max,
            64,
            tenant_calls,
            budget_bytes,
            TRANSPORT_IDLE_TTL,
        )
    }

    /// Long enough that a semaphore handoff would certainly have happened,
    /// short enough to keep the suite quick.
    const PARK: std::time::Duration = std::time::Duration::from_millis(50);

    /// Panics if a request ever reaches it, so a test that must park on the
    /// gate cannot pass by reaching a socket.
    #[derive(Debug)]
    struct Unreached;

    impl EmbedTransport for Unreached {
        fn post<'a>(&'a self, _request: EmbedHttpRequest) -> EmbedHttpFuture<'a> {
            Box::pin(async move { panic!("a gated embed must not reach its transport") })
        }
    }

    #[test]
    fn two_tenants_at_one_endpoint_share_one_transport() {
        let p = pool(8, 4, 1 << 20);
        let _a = p
            .client_for(Provider::OpenAi, OPENAI_HOST, MODEL, "sk-one", tenant(1))
            .expect("a client");
        let _b = p
            .client_for(Provider::OpenAi, OPENAI_HOST, MODEL, "sk-two", tenant(2))
            .expect("a client");
        assert_eq!(
            p.pooled_transports(),
            1,
            "one endpoint is one connection pool however many tenants reach it"
        );
        assert_eq!(p.tenant_gates(), 2);
    }

    #[test]
    fn distinct_endpoints_keep_distinct_adapter_entries() {
        let p = pool(8, 4, 1 << 20);
        let _a = p
            .client_for(Provider::OpenAi, OPENAI_HOST, MODEL, "sk-one", tenant(1))
            .expect("a client");
        let _b = p
            .client_for(Provider::OpenAi, AZURE_HOST, MODEL, "sk-one", tenant(1))
            .expect("a client");
        assert_eq!(
            p.pooled_transports(),
            2,
            "a tenant's key must not be sent to the host they moved off"
        );
        assert_eq!(p.tenant_gates(), 1);
    }

    #[test]
    fn distinct_dialects_keep_distinct_adapter_entries() {
        let p = pool(8, 4, 1 << 20);
        let _a = p
            .client_for(Provider::OpenAi, OPENAI_HOST, MODEL, "sk-one", tenant(1))
            .expect("a client");
        let _b = p
            .client_for(Provider::Anthropic, OPENAI_HOST, MODEL, "sk-one", tenant(1))
            .expect("a client");
        assert_eq!(
            p.pooled_transports(),
            2,
            "a pooled entry framed for one dialect must never serve the other"
        );
    }

    #[test]
    fn the_pool_evicts_rather_than_growing_past_its_cap() {
        let p = pool(2, 4, 1 << 20);
        for endpoint in [OPENAI_HOST, AZURE_HOST, "https://vpc.acme.example/v1"] {
            let _client = p
                .client_for(Provider::OpenAi, endpoint, MODEL, "sk-one", tenant(1))
                .expect("a client");
            assert!(p.pooled_transports() <= 2);
        }
        assert_eq!(p.pooled_transports(), 2);
        assert_eq!(p.evicted_for_room(), 1);
        assert_eq!(p.evicted_idle(), 0);
    }

    #[test]
    fn an_evicted_endpoint_is_rebuilt_on_the_next_request() {
        let p = pool(1, 4, 1 << 20);
        let _a = p
            .client_for(Provider::OpenAi, OPENAI_HOST, MODEL, "sk-one", tenant(1))
            .expect("a client");
        let _b = p
            .client_for(Provider::OpenAi, AZURE_HOST, MODEL, "sk-two", tenant(2))
            .expect("a client");
        let final_client = p.client_for(Provider::OpenAi, OPENAI_HOST, MODEL, "sk-one", tenant(1));
        assert_eq!(p.pooled_transports(), 1);
        assert_eq!(p.evicted_for_room(), 2);
        assert!(final_client.is_some());
    }

    #[test]
    fn a_transport_idle_past_its_ttl_is_dropped() {
        let p = ClientPool::new(8, 64, 4, 1 << 20, Duration::ZERO);
        let _a = p
            .client_for(Provider::OpenAi, OPENAI_HOST, MODEL, "sk-one", tenant(1))
            .expect("a client");
        assert_eq!(p.pooled_transports(), 1);
        std::thread::sleep(Duration::from_millis(5));
        let _b = p
            .client_for(Provider::OpenAi, AZURE_HOST, MODEL, "sk-two", tenant(2))
            .expect("a client");
        assert_eq!(
            p.pooled_transports(),
            1,
            "a tenant that wrote once must not hold a socket"
        );
        assert_eq!(p.evicted_idle(), 1);
        assert_eq!(p.evicted_for_room(), 0);
    }

    #[test]
    fn a_dialect_this_build_does_not_frame_serves_no_client() {
        let p = pool(8, 4, 1 << 20);
        assert!(p
            .client_for(Provider::Unknown, OPENAI_HOST, MODEL, "sk-one", tenant(1))
            .is_none());
    }

    #[test]
    fn an_empty_key_serves_no_client() {
        let p = pool(8, 4, 1 << 20);
        for dialect in [Provider::OpenAi, Provider::Anthropic] {
            assert!(p
                .client_for(dialect, OPENAI_HOST, MODEL, "", tenant(1))
                .is_none());
        }
    }

    #[test]
    fn the_process_pool_runs_at_the_caps_the_resolved_table_carries() {
        assert_eq!(
            global().transports_max(),
            brain_core::bounds::active().provider_transports_max
        );
        assert_eq!(
            global().tenant_calls(),
            brain_core::bounds::active().tenant_llm_calls
        );
        assert_eq!(
            global().tenant_budget_bytes(),
            brain_core::bounds::active().tenant_llm_budget_bytes
        );
    }

    #[tokio::test]
    async fn one_tenant_at_its_call_cap_does_not_block_another() {
        let p = pool(8, 1, 1 << 20);
        let a1 = p
            .client_for(Provider::OpenAi, OPENAI_HOST, MODEL, "sk-one", tenant(1))
            .expect("a client");
        let b1 = p
            .client_for(Provider::OpenAi, OPENAI_HOST, MODEL, "sk-two", tenant(2))
            .expect("a client");
        let ga = p.gate(tenant(1));
        let gb = p.gate(tenant(2));
        let held = ga.enter_call(1024).await;
        assert_eq!(ga.available_calls(), 0);
        // The same tenant's second call must park.
        let parked = tokio::time::timeout(PARK, ga.enter_call(1024)).await;
        assert!(
            parked.is_err(),
            "a tenant at its call cap must park on itself"
        );
        // Another tenant is untouched by it.
        let other = tokio::time::timeout(PARK, gb.enter_call(1024)).await;
        assert!(
            other.is_ok(),
            "one tenant's cap must not hold another tenant's call"
        );
        drop(held);
        let _after = tokio::time::timeout(PARK, ga.enter_call(1024))
            .await
            .expect("the slot is released");
        let _ = (a1, b1);
    }

    #[tokio::test]
    async fn one_tenant_at_its_byte_ceiling_does_not_block_another() {
        let p = pool(8, 8, 8 * 1024);
        let ga = p.gate(tenant(1));
        let gb = p.gate(tenant(2));
        let held = ga.enter_call(8 * 1024).await;
        assert_eq!(ga.available_bytes(), 0);
        let parked = tokio::time::timeout(PARK, ga.enter_call(4 * 1024)).await;
        assert!(
            parked.is_err(),
            "a tenant at its byte ceiling must park on itself"
        );
        let other = tokio::time::timeout(PARK, gb.enter_call(4 * 1024)).await;
        assert!(
            other.is_ok(),
            "one tenant's bytes must not hold another tenant's call"
        );
        drop(held);
        assert_eq!(ga.available_bytes(), ga.budget_bytes());
    }

    #[tokio::test]
    async fn a_call_larger_than_a_tenants_whole_ceiling_runs_alone() {
        let g = TenantGate::new(4, 8 * 1024);
        let held = g.enter_call(1024 * 1024 * 1024).await;
        assert_eq!(
            g.available_bytes(),
            0,
            "it holds the tenant's whole ceiling"
        );
        drop(held);
        assert_eq!(g.available_bytes(), g.budget_bytes());
    }

    #[tokio::test]
    async fn a_tenant_slot_is_released_on_drop() {
        let g = TenantGate::new(2, 64 * 1024);
        let before_calls = g.available_calls();
        let before_bytes = g.available_bytes();
        {
            let _held = g.enter_call(16 * 1024).await;
            assert!(g.available_calls() < before_calls);
            assert!(g.available_bytes() < before_bytes);
        }
        assert_eq!(
            g.available_calls(),
            before_calls,
            "a finished call holds nothing"
        );
        assert_eq!(g.available_bytes(), before_bytes);
    }

    #[test]
    fn a_gate_a_tenant_still_holds_is_never_swept() {
        let p = ClientPool::new(8, 1, 4, 1 << 20, Duration::ZERO);
        let a = p
            .client_for(Provider::OpenAi, OPENAI_HOST, MODEL, "sk-one", tenant(1))
            .expect("a client");
        std::thread::sleep(Duration::from_millis(5));
        // A second tenant at the cap sweeps what it can.
        let _b = p
            .client_for(Provider::OpenAi, AZURE_HOST, MODEL, "sk-two", tenant(2))
            .expect("a client");
        assert_eq!(
            p.tenant_gates(),
            2,
            "a gate a tenant holds carries its in-flight count and must survive the sweep"
        );
        drop(a);
        std::thread::sleep(Duration::from_millis(5));
        let _c = p
            .client_for(Provider::OpenAi, OPENAI_HOST, MODEL, "sk-three", tenant(3))
            .expect("a client");
        assert_eq!(
            p.tenant_gates(),
            2,
            "an unheld gate idle past the ttl is swept to make room"
        );
    }

    /// A derivation call is backed by the durable extraction queue, so parking
    /// one defers work. An embed is on the write path with nothing behind it,
    /// so it holds its own slot and a tenant's full derivation backlog still
    /// acks.
    #[tokio::test]
    async fn a_tenants_derivation_backlog_does_not_hold_its_embed_slot() {
        let g = TenantGate::new(1, 1 << 20);
        let backlog = g.enter_call(1024).await;
        assert_eq!(
            g.available_calls(),
            0,
            "the tenant's derivation slot is spent"
        );
        let parked = tokio::time::timeout(PARK, g.enter_call(1024)).await;
        assert!(parked.is_err(), "a second derivation call must park");
        let embed = tokio::time::timeout(PARK, g.enter_embed(1024)).await;
        assert!(
            embed.is_ok(),
            "an embed must not wait behind a derivation backlog"
        );
        assert_eq!(g.available_embeds(), 0);
        drop(backlog);
        let _next = tokio::time::timeout(PARK, g.enter_call(1024))
            .await
            .expect("the derivation slot is released");
    }

    /// One byte ceiling covers both shapes: the memory a tenant holds does not
    /// care which shape spent it.
    #[tokio::test]
    async fn the_two_shapes_share_one_byte_ceiling() {
        let g = TenantGate::new(4, 8 * 1024);
        let call = g.enter_call(4 * 1024).await;
        let embed = g.enter_embed(4 * 1024).await;
        assert_eq!(g.available_bytes(), 0, "the two shapes share one ceiling");
        let parked = tokio::time::timeout(PARK, g.enter_embed(1024)).await;
        assert!(parked.is_err(), "the ceiling is spent by the pair of them");
        drop(call);
        drop(embed);
        assert_eq!(g.available_bytes(), g.budget_bytes());
    }

    /// The seam a hosted embed reaches the pool through: the returned
    /// transport spends that tenant's embed slot, and no other tenant's.
    #[tokio::test]
    async fn an_embed_transport_is_held_to_its_tenants_ceiling() {
        /// Answers immediately and records what the tenant's gate held while
        /// it was answering, so a transport that was handed back ungated is
        /// visible rather than indistinguishable from a gated one.
        #[derive(Debug)]
        struct WatchesTheGate {
            gate: Arc<TenantGate>,
            embeds_while_running: Arc<AtomicUsize>,
        }

        impl EmbedTransport for WatchesTheGate {
            fn post<'a>(&'a self, _request: EmbedHttpRequest) -> EmbedHttpFuture<'a> {
                let seen = Arc::clone(&self.embeds_while_running);
                let gate = Arc::clone(&self.gate);
                Box::pin(async move {
                    seen.store(gate.available_embeds(), Ordering::Relaxed);
                    Ok(EmbedHttpResponse {
                        status: 200,
                        retry_after_ms: 0,
                        body: b"{\"data\":[]}".to_vec(),
                    })
                })
            }
        }

        let p = pool(8, 1, 1 << 20);
        let gate = p.gate(tenant(1));
        let seen = Arc::new(AtomicUsize::new(usize::MAX));
        let limited = p.limited_embed_transport(
            Arc::new(WatchesTheGate {
                gate: Arc::clone(&gate),
                embeds_while_running: Arc::clone(&seen),
            }),
            tenant(1),
        );
        let answered = limited
            .post(EmbedHttpRequest {
                url: "https://embed.acme.example/v1/embeddings".into(),
                api_key: "sk-one".into(),
                body: b"{}".to_vec(),
                timeout: Duration::from_secs(5),
            })
            .await
            .expect("the gated transport carried the request");
        assert_eq!(answered.status, 200);
        assert_eq!(
            seen.load(Ordering::Relaxed),
            0,
            "the tenant's only embed slot must be held while the request is in \
             flight; a transport handed back ungated spends none"
        );
        assert_eq!(gate.available_embeds(), 1, "a finished embed holds no slot");
    }

    /// The least recently used endpoint is the one dropped. Dropping the most
    /// recently used one would evict the endpoint a tenant is writing to and
    /// keep the one nobody is.
    #[test]
    fn the_pool_drops_the_least_recently_used_endpoint() {
        let p = pool(2, 4, 1 << 20);
        let reach = |endpoint: &str| {
            p.client_for(Provider::OpenAi, endpoint, MODEL, "sk-one", tenant(1))
                .expect("a client");
            // The LRU order is read off the last-used instant, so each reach
            // must land at a distinguishable one.
            std::thread::sleep(std::time::Duration::from_millis(2));
        };

        reach(OPENAI_HOST);
        reach(AZURE_HOST);
        // Reaching the first endpoint again leaves the second the least
        // recently used of the two.
        reach(OPENAI_HOST);
        reach("https://vpc.acme.example/v1");
        assert_eq!(p.evicted_for_room(), 1, "the third endpoint needed room");

        // The endpoint reached most recently must be the one still pooled, so
        // reaching it again costs nothing.
        reach(OPENAI_HOST);
        assert_eq!(
            p.evicted_for_room(),
            1,
            "the endpoint a tenant is still writing to must have been kept"
        );
    }

    const CHAT_COMPLETION: &str = r#"{"model":"gpt-4.1-mini","choices":[{"message":{"role":"assistant","content":"{\"a\":1}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":20}}"#;
    const CHAT_STREAM: &str = concat!(
        r#"data: {"model":"gpt-4.1-mini","choices":[{"delta":{"content":"{\"a\":1}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":20}}"#,
        "\n\ndata: [DONE]\n\n",
    );

    struct ChatServer {
        base: String,
        accepts: Arc<AtomicU64>,
        authorization: Arc<Mutex<Vec<String>>>,
        closed: Arc<tokio::sync::Notify>,
        listener: tokio::task::JoinHandle<()>,
    }

    impl Drop for ChatServer {
        fn drop(&mut self) {
            self.listener.abort();
        }
    }

    async fn chat_server(concurrent_wave: Option<usize>) -> ChatServer {
        crate::egress::enable_test_development();
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock server");
        let addr = listener.local_addr().expect("mock server address");
        let accepts = Arc::new(AtomicU64::new(0));
        let authorization = Arc::new(Mutex::new(Vec::new()));
        let barrier = concurrent_wave.map(|width| Arc::new(tokio::sync::Barrier::new(width)));
        let count = Arc::clone(&accepts);
        let closed = Arc::new(tokio::sync::Notify::new());
        let connections = Arc::clone(&closed);
        let headers = Arc::clone(&authorization);
        let listener = tokio::spawn(async move {
            let mut tasks = tokio::task::JoinSet::new();
            loop {
                let stream = tokio::select! {
                    accepted = listener.accept() => match accepted {
                        Ok((stream, _)) => stream,
                        Err(_) => break,
                    },
                    _ = tasks.join_next(), if !tasks.is_empty() => continue,
                };
                count.fetch_add(1, Ordering::Relaxed);
                let headers = Arc::clone(&headers);
                let barrier = barrier.clone();
                let connections = Arc::clone(&connections);
                tasks.spawn(async move {
                    let io = TokioIo::new(stream);
                    let service = service_fn(move |request: Request<hyper::body::Incoming>| {
                        let headers = Arc::clone(&headers);
                        let barrier = barrier.clone();
                        async move {
                            let (parts, body) = request.into_parts();
                            if let Some(value) = parts.headers.get("authorization") {
                                headers.lock().push(value.to_str().unwrap().to_owned());
                            }
                            let bytes = body.collect().await.unwrap().to_bytes();
                            let request: serde_json::Value =
                                serde_json::from_slice(&bytes).unwrap();
                            let (mime, response) = if request["stream"] == true {
                                ("text/event-stream", CHAT_STREAM)
                            } else {
                                ("application/json", CHAT_COMPLETION)
                            };
                            if let Some(barrier) = barrier {
                                barrier.wait().await;
                            }
                            Ok::<_, std::convert::Infallible>(
                                Response::builder()
                                    .header("content-type", mime)
                                    .body(Full::new(Bytes::from_static(response.as_bytes())))
                                    .unwrap(),
                            )
                        }
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(io, service)
                        .await;
                    connections.notify_one();
                });
            }
        });
        ChatServer {
            base: format!("http://{addr}"),
            accepts,
            authorization,
            closed,
            listener,
        }
    }

    /// Resolved clients retain their shared HTTP handle when an adapter is evicted.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_client_whose_transport_was_evicted_still_completes() {
        let server = chat_server(None).await;
        let base = &server.base;
        let p = pool(1, 4, 1 << 20);
        let client = p
            .client_for(Provider::OpenAi, base, MODEL, "sk-one", tenant(1))
            .expect("a client for the mock endpoint");
        // One slot, so another endpoint evicts this one.
        let _other = p
            .client_for(Provider::OpenAi, AZURE_HOST, MODEL, "sk-two", tenant(2))
            .expect("a client for the second endpoint");
        assert_eq!(p.pooled_transports(), 1);
        assert_eq!(p.evicted_for_room(), 1);
        let answered = client.complete(LlmRequest::new(MODEL, "hi")).await;
        assert!(
            answered.is_ok(),
            "an evicted transport must still carry the call it was resolved for: {answered:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn repeated_completions_reuse_one_connection() {
        let server = chat_server(None).await;
        let p = pool(8, 4, 1 << 20);
        let client = p
            .client_for(Provider::OpenAi, &server.base, MODEL, "sk-one", tenant(1))
            .unwrap();
        for stream in [false, true, false] {
            let observation = crate::client::ProviderCallDiagnostics::timing_only();
            observation.start_timing();
            let mut request = LlmRequest::new(MODEL, "hi");
            if stream {
                request.messages[0].role = crate::LlmRole::CachedUserContext;
            }
            client
                .complete_observed(request, observation.clone())
                .await
                .unwrap();
            assert!(observation.first_byte().is_some());
        }
        assert_eq!(server.accepts.load(Ordering::Relaxed), 1);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_rotated_credential_uses_the_existing_connection_and_its_own_header() {
        let server = chat_server(None).await;
        let p = pool(1, 4, 1 << 20);
        p.client_for(Provider::OpenAi, &server.base, MODEL, "sk-one", tenant(1))
            .unwrap()
            .complete(LlmRequest::new(MODEL, "hi"))
            .await
            .unwrap();
        // Evict the endpoint adapter between calls.
        p.transport(Provider::OpenAi, AZURE_HOST);
        p.client_for(
            Provider::OpenAi,
            &server.base,
            MODEL,
            "sk-rotated",
            tenant(1),
        )
        .unwrap()
        .complete(LlmRequest::new(MODEL, "hi"))
        .await
        .unwrap();
        assert_eq!(server.accepts.load(Ordering::Relaxed), 1);
        assert_eq!(
            *server.authorization.lock(),
            ["Bearer sk-one", "Bearer sk-rotated"]
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn concurrent_credentials_share_the_bounded_idle_pool() {
        let width = IDLE_SOCKETS_PER_TRANSPORT + 1;
        let server = chat_server(Some(width)).await;
        let p = pool(8, width, 1 << 20);
        for wave in 0..2 {
            let mut calls = tokio::task::JoinSet::new();
            for n in 0..width {
                let client = p
                    .client_for(
                        Provider::OpenAi,
                        &server.base,
                        MODEL,
                        &format!("key-{n}"),
                        tenant(n as u64),
                    )
                    .unwrap();
                calls.spawn(async move {
                    let mut request = LlmRequest::new(MODEL, "hi");
                    request.timeout = Duration::from_secs(5);
                    client.complete(request).await.unwrap();
                });
            }
            while let Some(call) = calls.join_next().await {
                call.unwrap();
            }
            assert_eq!(server.accepts.load(Ordering::Relaxed), width as u64 + wave);
            tokio::time::timeout(Duration::from_secs(2), server.closed.notified())
                .await
                .expect("the pool closes the socket above its idle bound");
        }
    }

    /// A resolved client takes the tenant's slot before it sends. A tenant at
    /// its ceiling waits; it never opens a provider call beyond its share.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_resolved_client_takes_the_tenants_slot_before_it_sends() {
        let server = chat_server(None).await;
        let base = &server.base;
        let p = pool(8, 1, 1 << 20);
        let client = p
            .client_for(Provider::OpenAi, base, MODEL, "sk-one", tenant(1))
            .expect("a client");

        // The endpoint answers immediately, so only the gate can hold this
        // call back.
        let held = p.gate(tenant(1)).enter_call(1024).await;
        assert_eq!(p.gate(tenant(1)).available_calls(), 0);
        let mut request = LlmRequest::new(MODEL, "hi");
        request.timeout = PARK;
        let parked = tokio::time::timeout(Duration::from_secs(2), client.complete(request))
            .await
            .expect("the request deadline bounds tenant admission");
        assert!(matches!(parked, Err(crate::error::LlmError::Timeout)));

        drop(held);
        let answered = client.complete(LlmRequest::new(MODEL, "hi")).await;
        assert!(
            answered.is_ok(),
            "the released slot must let the call through: {answered:?}"
        );
    }

    /// An embed and a derivation call to one endpoint are one pooled entry.
    #[test]
    fn an_embed_and_a_call_to_one_endpoint_share_one_entry() {
        let p = pool(8, 4, 1 << 20);
        let _client = p
            .client_for(Provider::OpenAi, OPENAI_HOST, MODEL, "sk-one", tenant(1))
            .expect("a client");
        let _embed = p.embed_transport(Provider::OpenAi, OPENAI_HOST, tenant(1), |_http| {
            Arc::new(Unreached)
        });
        assert_eq!(
            p.pooled_transports(),
            1,
            "the cap counts endpoints, not the shapes sent to them"
        );
    }

    /// The transport is built once per endpoint and every tenant after reuses
    /// it, so a thousand tenants on one endpoint hold one set of sockets.
    #[test]
    fn an_endpoints_embed_transport_is_built_once() {
        let p = pool(8, 4, 1 << 20);
        let built = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        for n in 1..=3 {
            let counter = Arc::clone(&built);
            let _t = p.embed_transport(Provider::OpenAi, OPENAI_HOST, tenant(n), |_http| {
                counter.fetch_add(1, Ordering::Relaxed);
                Arc::new(Unreached)
            });
        }
        assert_eq!(
            built.load(Ordering::Relaxed),
            1,
            "a tenant that follows must reuse the sockets the first one opened"
        );
        assert_eq!(p.tenant_gates(), 3, "each tenant still has its own ceiling");
    }

    /// A tenant at its embed ceiling waits. The pool never answers an embed by
    /// refusing it: a refused embed is one a deployment bills to the operator
    /// rather than to the tenant whose write it is.
    #[tokio::test]
    async fn a_tenant_at_its_embed_ceiling_waits_rather_than_being_refused() {
        let p = pool(8, 1, 1 << 20);
        let limited = p.embed_transport(Provider::OpenAi, OPENAI_HOST, tenant(1), |_http| {
            Arc::new(Unreached)
        });
        let held = p.gate(tenant(1)).enter_embed(1024).await;
        assert_eq!(p.gate(tenant(1)).available_embeds(), 0);

        // The transport is still served, and the request parks on the gate
        // before any socket is reached.
        let parked = tokio::time::timeout(
            PARK,
            limited.post(EmbedHttpRequest {
                url: "https://embed.acme.example/v1/embeddings".into(),
                api_key: "sk-one".into(),
                body: b"{}".to_vec(),
                timeout: Duration::from_secs(5),
            }),
        )
        .await;
        assert!(
            parked.is_err(),
            "a tenant at its embed ceiling must wait, not be refused"
        );
        drop(held);
    }
}
