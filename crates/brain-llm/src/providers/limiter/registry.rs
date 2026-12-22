//! The process's provider-key limiters, one per key.
//!
//! A provider enforces its limits per organization and model, so the key is
//! the dialect, the endpoint, the credential and the model. The credential is
//! held as a digest of the API key, never the key itself, and is never
//! reported.
//!
//! Bounded: at the cap, limiters no call holds and idle past the ttl are
//! swept. A limiter a call still holds is never dropped, so its window and its
//! in-flight count cannot be reset underneath that call.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::adaptive::LimitBounds;
use super::provider::{LimiterLabel, LimiterSummary, ProviderLimiter};
use crate::resolver::CredentialScope;
use crate::router::Provider;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct LimitKey {
    provider: Provider,
    endpoint: Box<str>,
    credential: [u8; 16],
    model: Box<str>,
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
            max: max.max(1),
            idle_ttl,
        }
    }

    pub const fn bounds(&self) -> LimitBounds {
        self.bounds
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

    /// The limiter for one key, shared by every client resolved for it.
    pub fn for_key(
        &self,
        provider: Provider,
        endpoint: &str,
        api_key: &str,
        model: &str,
    ) -> Arc<ProviderLimiter> {
        let digest = blake3::hash(api_key.as_bytes());
        let mut credential = [0u8; 16];
        credential.copy_from_slice(&digest.as_bytes()[..16]);
        let key = LimitKey {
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
            self.bounds,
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
