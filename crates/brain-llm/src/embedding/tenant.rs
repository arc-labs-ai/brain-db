//! The tenant an operator-key embed is counted against.
//!
//! The operator's embedder serves every namespace that registered no
//! embedding key of its own, so they all share its key's embedding window.
//! [`TenantEmbedders`] hands out that embedder as one namespace sees it: each
//! embed made through it is admitted against that namespace's fair share of
//! the window, while the embedder underneath and its fingerprint stay the one
//! the operator configured. One namespace's view is one allocation for as long
//! as any caller holds it, so a cache or a batch keyed on the embedder's
//! allocation sees one embedder per namespace.
//!
//! The tenant travels with the embed's own future and is in force only while
//! that future is polled, on whatever executor polls it. An embed made outside
//! any wrapper is counted against the house share.

use std::cell::Cell;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Weak};
use std::task::{Context, Poll};

use brain_embed::{BatchLimits, Dispatcher, EmbedBatchFuture, EmbedFuture, VECTOR_DIM};
use parking_lot::Mutex;

use crate::resolver::CredentialScope;

thread_local! {
    static CALLER: Cell<Option<CredentialScope>> = const { Cell::new(None) };
}

/// Each tenant's view of a shared embedder.
///
/// Holds only weak handles: a view no caller holds is dropped, and its entry
/// is swept once the map has doubled since the last sweep, so the map stays
/// within twice the views in use.
#[derive(Default)]
pub struct TenantEmbedders {
    held: Mutex<Views>,
}

#[derive(Default)]
struct Views {
    /// Keyed by the shared embedder's allocation and the tenant. A live view
    /// holds its embedder, so the allocation cannot be reused under it.
    views: HashMap<(usize, CredentialScope), Weak<TenantEmbeds>>,
    sweep_at: usize,
}

impl TenantEmbedders {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `inner` as `tenant` sees it: every embed counted against `tenant`'s
    /// share of a shared embedding window. The same allocation for every
    /// call while any caller holds it.
    pub fn for_tenant(
        &self,
        inner: &Arc<dyn Dispatcher>,
        tenant: CredentialScope,
    ) -> Arc<dyn Dispatcher> {
        let key = (Arc::as_ptr(inner).cast::<()>().addr(), tenant);
        let mut held = self.held.lock();
        if let Some(view) = held.views.get(&key).and_then(Weak::upgrade) {
            return view;
        }
        if held.views.len() >= held.sweep_at {
            held.views.retain(|_, view| view.strong_count() > 0);
            held.sweep_at = held.views.len().saturating_mul(2).max(1);
        }
        let view = Arc::new(TenantEmbeds {
            inner: Arc::clone(inner),
            tenant,
        });
        held.views.insert(key, Arc::downgrade(&view));
        view
    }

    /// Views the map holds an entry for, live or not yet swept.
    pub fn len(&self) -> usize {
        self.held.lock().views.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl std::fmt::Debug for TenantEmbedders {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TenantEmbedders")
            .field("views", &self.len())
            .finish()
    }
}

/// The tenant whose embed is being polled on this thread right now, if any.
pub fn caller() -> Option<CredentialScope> {
    CALLER.with(Cell::get)
}

struct TenantEmbeds {
    inner: Arc<dyn Dispatcher>,
    tenant: CredentialScope,
}

/// A future polled with its tenant in force.
struct Scoped<'a, T> {
    tenant: CredentialScope,
    inner: Pin<Box<dyn Future<Output = T> + Send + 'a>>,
}

impl<T> Future for Scoped<'_, T> {
    type Output = T;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<T> {
        let _in_force = InForce::enter(self.tenant);
        self.inner.as_mut().poll(cx)
    }
}

/// Restores the tenant that was in force before, including when the poll
/// panics.
struct InForce(Option<CredentialScope>);

impl InForce {
    fn enter(tenant: CredentialScope) -> Self {
        Self(CALLER.with(|caller| caller.replace(Some(tenant))))
    }
}

impl Drop for InForce {
    fn drop(&mut self) {
        CALLER.with(|caller| caller.set(self.0));
    }
}

impl TenantEmbeds {
    fn scoped<'a, T: 'a>(
        &self,
        inner: Pin<Box<dyn Future<Output = T> + Send + 'a>>,
    ) -> Pin<Box<dyn Future<Output = T> + Send + 'a>> {
        Box::pin(Scoped {
            tenant: self.tenant,
            inner,
        })
    }
}

impl Dispatcher for TenantEmbeds {
    fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
        self.scoped(self.inner.embed(text))
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
        self.scoped(self.inner.embed_batch(texts))
    }

    fn query_prefix(&self) -> &str {
        self.inner.query_prefix()
    }

    fn query_is_symmetric(&self) -> bool {
        self.inner.query_is_symmetric()
    }

    fn embed_query<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
        self.scoped(self.inner.embed_query(text))
    }

    fn cached_query(&self, text: &str) -> Option<[f32; VECTOR_DIM]> {
        self.inner.cached_query(text)
    }

    fn embed_query_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
        self.scoped(self.inner.embed_query_batch(texts))
    }

    fn max_concurrent_passes(&self) -> usize {
        self.inner.max_concurrent_passes()
    }

    fn occupies_calling_thread(&self) -> bool {
        self.inner.occupies_calling_thread()
    }

    fn credential_identity(&self) -> Option<[u8; 16]> {
        self.inner.credential_identity()
    }

    fn batch_limits(&self) -> BatchLimits {
        self.inner.batch_limits()
    }

    fn fingerprint(&self) -> [u8; 16] {
        self.inner.fingerprint()
    }
}

impl std::fmt::Debug for TenantEmbeds {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TenantEmbeds")
            .field("tenant", &self.tenant)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VECTOR: [f32; VECTOR_DIM] = [0.25; VECTOR_DIM];

    struct LocalVectors;

    impl Dispatcher for LocalVectors {
        fn embed<'a>(&'a self, _: &'a str) -> EmbedFuture<'a> {
            panic!("a cache-only query touched the passage embedder")
        }

        fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            panic!("a cache-only query touched the batch embedder")
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn cached_query(&self, text: &str) -> Option<[f32; VECTOR_DIM]> {
            assert!(caller().is_none());
            (text == "cached cue").then_some(VECTOR)
        }

        fn fingerprint(&self) -> [u8; 16] {
            [1; 16]
        }
    }

    #[test]
    fn local_recall_cache_lookup_through_tenant_accounting_does_not_dispatch() {
        let inner: Arc<dyn Dispatcher> = Arc::new(LocalVectors);
        let tenant = CredentialScope::from_identifier("tenant");
        let dispatcher = TenantEmbedders::new().for_tenant(&inner, tenant);
        assert_eq!(dispatcher.cached_query("cached cue"), Some(VECTOR));
        assert!(dispatcher.cached_query("uncached cue").is_none());
        assert_eq!(dispatcher.fingerprint(), inner.fingerprint());
    }
}
