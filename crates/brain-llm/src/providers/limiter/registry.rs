//! The process's provider-key limiters, one per key.
//!
//! A provider enforces its limits per organization and model, so the key is
//! the dialect, the endpoint, the credential and the model. The credential is
//! held as a digest of the API key, never the key itself, and is never
//! reported.
//!
//! A key's window grows to the ceiling an operator configured for its
//! endpoint and model ([`KeyCeilings`]), and otherwise to the process's own
//! ceiling.
//!
//! Bounded: at the cap, limiters no call holds and idle past the ttl are
//! swept. A limiter a call still holds is never dropped, so its window and its
//! in-flight count cannot be reset underneath that call.

use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroU32;
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use super::adaptive::LimitBounds;
use super::provider::{LimiterLabel, LimiterSummary, ProviderLimiter};
use crate::embedding::EmbedRequestLimits;
use crate::resolver::CredentialScope;
use crate::router::Provider;

/// Which calls a window admits. Completion and embedding calls on one
/// credential hold separate windows, so a write-path embed never waits
/// behind derivation's completions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Lane {
    Completion,
    Embedding,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct LimitKey {
    lane: Lane,
    provider: Provider,
    endpoint: Box<str>,
    credential: [u8; 16],
    model: Box<str>,
}

/// Operator ceilings on provider keys' windows, by endpoint and then model.
///
/// A provider counts calls per organization and model, and only the operator
/// knows the concurrency an endpoint grants. Every key on a listed endpoint
/// and model grows its window to the listed calls at most, above or below the
/// process's own ceiling. An endpoint matches with or without a trailing
/// slash.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(transparent)]
pub struct KeyCeilings(BTreeMap<String, BTreeMap<String, NonZeroU32>>);

impl KeyCeilings {
    /// These ceilings, with keys on `endpoint` and `model` held to `calls`.
    #[must_use]
    pub fn with(mut self, endpoint: &str, model: &str, calls: NonZeroU32) -> Self {
        self.0
            .entry(endpoint.to_owned())
            .or_default()
            .insert(model.to_owned(), calls);
        self
    }

    /// The calls a key on `endpoint` and `model` may hold, when configured.
    #[must_use]
    pub fn calls(&self, endpoint: &str, model: &str) -> Option<NonZeroU32> {
        let endpoint = endpoint.trim_end_matches('/');
        self.0
            .iter()
            .filter(|(listed, _)| listed.trim_end_matches('/') == endpoint)
            .find_map(|(_, models)| models.get(model).copied())
    }

    /// Every configured ceiling as (endpoint, model, calls).
    pub fn entries(&self) -> impl Iterator<Item = (&str, &str, NonZeroU32)> {
        self.0.iter().flat_map(|(endpoint, models)| {
            models
                .iter()
                .map(move |(model, calls)| (endpoint.as_str(), model.as_str(), *calls))
        })
    }

    pub fn is_empty(&self) -> bool {
        self.0.values().all(BTreeMap::is_empty)
    }
}

struct Held {
    limiter: Arc<ProviderLimiter>,
    last_used: Instant,
}

/// Every key's limiter, created on first use at the configured bounds.
pub struct Limiters {
    held: Mutex<HashMap<LimitKey, Held>>,
    /// The key each tenant's clients last resolved, for sizing a scheduler's
    /// slots from the tenant's share of it.
    tenants: Mutex<HashMap<CredentialScope, Weak<ProviderLimiter>>>,
    bounds: LimitBounds,
    ceilings: Mutex<KeyCeilings>,
    /// The operator's overrides of what one embedding request may carry.
    embed_request_limits: Mutex<EmbedRequestLimits>,
    max: usize,
    idle_ttl: Duration,
}

impl Limiters {
    /// The process's registry, built on first use at the given bounds. Every
    /// pool built for the process shares it: a provider counts a key's calls
    /// once, whichever pool sent them.
    pub fn process(bounds: LimitBounds, max: usize, idle_ttl: Duration) -> Arc<Self> {
        static PROCESS: OnceLock<Arc<Limiters>> = OnceLock::new();
        Arc::clone(PROCESS.get_or_init(|| Arc::new(Self::new(bounds, max, idle_ttl))))
    }

    #[must_use]
    pub fn new(bounds: LimitBounds, max: usize, idle_ttl: Duration) -> Self {
        Self {
            held: Mutex::new(HashMap::new()),
            tenants: Mutex::new(HashMap::new()),
            bounds,
            ceilings: Mutex::new(KeyCeilings::default()),
            embed_request_limits: Mutex::new(EmbedRequestLimits::default()),
            max: max.max(1),
            idle_ttl,
        }
    }

    pub const fn bounds(&self) -> LimitBounds {
        self.bounds
    }

    /// Hold the keys resolved from now on to the operator's ceilings.
    pub fn configure_ceilings(&self, ceilings: KeyCeilings) {
        *self.ceilings.lock() = ceilings;
    }

    /// Hold embedding requests resolved from now on to the operator's
    /// per-endpoint and per-model request limits.
    pub fn configure_embed_request_limits(&self, limits: EmbedRequestLimits) {
        *self.embed_request_limits.lock() = limits;
    }

    /// What one embedding request on `endpoint` and `model` may carry: the
    /// provider's `documented` limits, or the operator's override of them.
    pub fn embed_request_limits(
        &self,
        endpoint: &str,
        model: &str,
        documented: brain_embed::BatchLimits,
    ) -> brain_embed::BatchLimits {
        self.embed_request_limits
            .lock()
            .limits(endpoint, model, documented)
    }

    /// The bounds a key on `endpoint` and `model` runs at: the operator's
    /// ceiling for it when one is configured, the process's otherwise.
    pub fn key_bounds(&self, endpoint: &str, model: &str) -> LimitBounds {
        self.ceilings
            .lock()
            .calls(endpoint, model)
            .map_or(self.bounds, |calls| {
                LimitBounds::new(
                    self.bounds.floor() as usize,
                    self.bounds.initial() as usize,
                    calls.get() as usize,
                )
            })
    }

    /// The limiter for one key, shared by every client resolved for it, and
    /// from now the key `tenant`'s scheduler slots are sized from.
    pub fn for_tenant_key(
        &self,
        tenant: CredentialScope,
        provider: Provider,
        endpoint: &str,
        api_key: &str,
        model: &str,
    ) -> Arc<ProviderLimiter> {
        let limiter = self.for_key(provider, endpoint, api_key, model);
        let mut tenants = self.tenants.lock();
        if tenants.len() >= self.max && !tenants.contains_key(&tenant) {
            tenants.retain(|_, held| held.strong_count() > 0);
        }
        tenants.insert(tenant, Arc::downgrade(&limiter));
        limiter
    }

    /// Calls `tenant` may hold: its share of the window of the key its
    /// clients last resolved, or the window a key starts at before any.
    pub fn tenant_share(&self, tenant: CredentialScope) -> usize {
        let limiter = self.tenants.lock().get(&tenant).and_then(Weak::upgrade);
        limiter.map_or(self.bounds.initial() as usize, |limiter| {
            limiter.share_of(tenant)
        })
    }

    /// `tenant` has a call waiting for its share of the key its clients last
    /// resolved. Before any key is resolved there is no window to press.
    pub fn press_for_tenant(&self, tenant: CredentialScope) {
        let limiter = self.tenants.lock().get(&tenant).and_then(Weak::upgrade);
        if let Some(limiter) = limiter {
            limiter.press();
        }
    }

    /// The completion limiter for one key, shared by every client resolved
    /// for it.
    pub fn for_key(
        &self,
        provider: Provider,
        endpoint: &str,
        api_key: &str,
        model: &str,
    ) -> Arc<ProviderLimiter> {
        self.held_key(Lane::Completion, provider, endpoint, api_key, model)
    }

    /// The embedding limiter for one key, shared by every embedder resolved
    /// for it and separate from the key's completion window.
    pub fn for_embed_key(
        &self,
        provider: Provider,
        endpoint: &str,
        api_key: &str,
        model: &str,
    ) -> Arc<ProviderLimiter> {
        self.held_key(Lane::Embedding, provider, endpoint, api_key, model)
    }

    fn held_key(
        &self,
        lane: Lane,
        provider: Provider,
        endpoint: &str,
        api_key: &str,
        model: &str,
    ) -> Arc<ProviderLimiter> {
        let digest = blake3::hash(api_key.as_bytes());
        let mut credential = [0u8; 16];
        credential.copy_from_slice(&digest.as_bytes()[..16]);
        let key = LimitKey {
            lane,
            provider,
            endpoint: endpoint.into(),
            credential,
            model: model.into(),
        };
        let now = Instant::now();
        let mut held = self.held.lock();
        if let Some(entry) = held.get_mut(&key) {
            entry.last_used = now;
            return Arc::clone(&entry.limiter);
        }
        if held.len() >= self.max {
            let ttl = self.idle_ttl;
            held.retain(|_, entry| {
                Arc::strong_count(&entry.limiter) > 1
                    || now.saturating_duration_since(entry.last_used) <= ttl
            });
        }
        let limiter = Arc::new(ProviderLimiter::new(
            LimiterLabel {
                provider: label(provider),
                model: model.into(),
            },
            self.key_bounds(endpoint, model),
        ));
        held.insert(
            key,
            Held {
                limiter: Arc::clone(&limiter),
                last_used: now,
            },
        );
        limiter
    }

    /// Limiters currently held.
    pub fn len(&self) -> usize {
        self.held.lock().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Every held limiter's summary.
    pub fn summaries(&self) -> Vec<LimiterSummary> {
        let limiters: Vec<Arc<ProviderLimiter>> = self
            .held
            .lock()
            .values()
            .map(|entry| Arc::clone(&entry.limiter))
            .collect();
        limiters.iter().map(|limiter| limiter.summary()).collect()
    }
}

fn label(provider: Provider) -> &'static str {
    match provider {
        Provider::Anthropic => crate::router::PROVIDER_ANTHROPIC,
        Provider::OpenAi => crate::router::PROVIDER_OPENAI,
        Provider::Unknown => crate::router::PROVIDER_UNKNOWN,
    }
}
