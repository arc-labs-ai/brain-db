//! Dispatch surface for text → vector.
//!
//! A [`Dispatcher`] trait plus a [`CpuDispatcher`] pass-through. There is
//! **no** window-and-batch machinery: the substrate never assembles a
//! batch by waiting for more requests, so each call goes through the
//! model independently.
//!
//! The trait exists so the cache can wrap any `Dispatcher`, and so ops
//! can test against a mock without loading ~130 MiB of BGE-small
//! weights per test.
//!
//! Dispatch is asynchronous. A provider may reach its model over the
//! network, and the boxed `Send` futures mean every provider — local or
//! remote — lives behind the one `Arc<dyn Dispatcher>` a shard holds.
//!
//! Concurrency: `Dispatcher: Send + Sync` and every returned future is
//! `Send`, so a future may be polled on a thread other than the one that
//! created it and many callers may have one in flight at once. The
//! model's weights are shared across all callers via `Arc<Model>`.
//! `CpuDispatcher` owns `Arc<ModelHandle>` so clones are cheap and many
//! shards can share a single loaded model.
//!
//! A provider that runs its model on the calling CPU does all of its work
//! inside the first poll and occupies that thread for the whole forward
//! pass. Callers that must not block — a shard's reactor — poll such a
//! future somewhere blocking is allowed, and
//! [`Dispatcher::occupies_calling_thread`] is how they tell which providers
//! those are. A provider that reaches its model over the network answers
//! `false` and is polled on the reactor itself.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use crate::error::EmbedError;
use crate::model::ModelHandle;
use crate::model::{embed_batch, embed_text, VECTOR_DIM};

/// Future returned by [`Dispatcher::embed`] and [`Dispatcher::embed_query`].
pub type EmbedFuture<'a> =
    Pin<Box<dyn Future<Output = Result<[f32; VECTOR_DIM], EmbedError>> + Send + 'a>>;

/// Future returned by [`Dispatcher::embed_batch`].
pub type EmbedBatchFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Vec<[f32; VECTOR_DIM]>, EmbedError>> + Send + 'a>>;

/// Thread-safe text-to-vector dispatch.
///
/// Object-safe: the methods return `Pin<Box<dyn Future + Send + 'a>>`
/// rather than being declared `async fn`, so local and network-backed
/// providers co-exist behind `Arc<dyn Dispatcher>`.
///
/// `embed_batch` accepts a caller-provided batch. The substrate does
/// **not** assemble batches by waiting for more requests — but it does
/// honour batches the caller already has, because that lets one
/// BertModel forward pass amortise across the rows.
pub trait Dispatcher: Send + Sync {
    /// Embed a *passage* (stored vector). Returns a 384-dim L2-normalised
    /// vector. Use this for ENCODE memory text, entity canonical names,
    /// statement text, and anywhere else the vector goes *into* the index.
    fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a>;

    /// Embed a caller-provided batch in one forward pass.
    ///
    /// Every text is a passage. Returns one vector per input text, in
    /// input order; a provider that cannot return the full set fails the
    /// whole batch rather than returning a short one.
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a>;

    /// What this provider's model requires in front of a retrieval query,
    /// or the empty string when it requires nothing.
    ///
    /// [`Self::embed_query`] concatenates it with the query text — no
    /// separator — before the text reaches the model. A provider that
    /// marks the query side some other way, such as a request field the
    /// text never carries, answers with the empty string and overrides
    /// `embed_query`.
    fn query_prefix(&self) -> &str;

    /// Embed a *query* (lookup vector). Returns a 384-dim L2-normalised
    /// vector carrying this provider's [`Self::query_prefix`]. Use this
    /// for RECALL / PLAN / REASON cues and the retrieval
    /// SemanticRetriever's query embed.
    ///
    /// A query vector and a passage vector for the same surface text are
    /// different vectors whenever the provider treats the two sides
    /// asymmetrically, and the caching dispatcher keeps them in separate
    /// rows whether or not a prefix is what makes them differ.
    fn embed_query<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
        let prefix = self.query_prefix();
        if prefix.is_empty() {
            return self.embed(text);
        }
        let mut prefixed = String::with_capacity(prefix.len() + text.len());
        prefixed.push_str(prefix);
        prefixed.push_str(text);
        Box::pin(async move { self.embed(&prefixed).await })
    }

    /// How many of one shard's batches this provider may have inside its
    /// model at once.
    ///
    /// The shard admits a request to collect a batch while fewer than this
    /// many are running, and makes every further request wait to be collected
    /// by one of them. So this is the knob that decides how wide the batches
    /// get: a lower number forms wider batches, a higher number runs more
    /// batches of fewer rows.
    ///
    /// A provider that runs its model on the calling thread holds a blocking
    /// lane for the whole pass, so its answer is the width of the pool those
    /// lanes come from, which is what [`crate::passes::max_concurrent_passes`]
    /// reports and what this default returns.
    ///
    /// A provider that reaches its model over the network occupies no lane —
    /// its request parks on a socket — and has nothing to amortise by making a
    /// caller wait, so it must override this with the bound that does apply to
    /// it.
    fn max_concurrent_passes(&self) -> usize {
        crate::passes::max_concurrent_passes()
    }

    /// Whether a pass occupies the thread that polls it for its whole
    /// duration.
    ///
    /// `true` — the default — says a pass is uninterruptible work on the
    /// calling thread, as a forward pass on the local CPU is. A caller with a
    /// reactor to protect hands such a future to a blocking lane, so the
    /// lanes are what bound the passes and [`Self::max_concurrent_passes`]
    /// reports their width.
    ///
    /// `false` says a pass is a wait and not work — a request parked on a
    /// socket — and is awaited on the caller's own reactor: no lane is taken,
    /// and the only bound is the one this provider states for itself.
    ///
    /// The two wrong answers do not cost the same. A provider that waits but
    /// answers `true` is merely slower than it could be, because its requests
    /// queue behind lanes they never needed. A provider that occupies the
    /// thread but answers `false` stalls the whole reactor it is awaited on
    /// for the length of every pass — not only its embeds, but every other
    /// request, read and timer that executor is running. A provider overrides
    /// this only when nothing in its pass runs on the calling thread.
    fn occupies_calling_thread(&self) -> bool {
        true
    }

    /// 16-byte BLAKE3-truncated model fingerprint.
    /// Stable for the process lifetime; used by the cache key and
    /// the ENCODE path to stamp stored vectors.
    fn fingerprint(&self) -> [u8; 16];
}

/// Asymmetric-retrieval prefix for `bge-small-en-v1.5` queries, and the
/// value [`CpuDispatcher`] reports as its [`Dispatcher::query_prefix`].
/// Concatenated directly with the query text — no
/// separator. Skipping this prefix degrades short-query recall badly;
/// it's what the upstream model card prescribes.
pub const BGE_QUERY_PREFIX: &str = "Represent this sentence for searching relevant passages: ";

/// CPU dispatcher. Pure pass-through to [`embed_text`] /
/// [`embed_batch`]; no queue, no window.
///
/// The model runs on whichever thread polls the returned future, and
/// holds it for the whole forward pass.
#[derive(Clone)]
pub struct CpuDispatcher {
    model: Arc<ModelHandle>,
}

impl CpuDispatcher {
    /// Wrap a freshly-loaded `ModelHandle` into a dispatcher.
    #[must_use]
    pub fn new(model: ModelHandle) -> Self {
        Self {
            model: Arc::new(model),
        }
    }

    /// Wrap an already-shared `Arc<ModelHandle>`. Useful when one
    /// loaded model serves multiple dispatchers (shards, caches).
    #[must_use]
    pub fn from_arc(model: Arc<ModelHandle>) -> Self {
        Self { model }
    }

    /// Borrow the inner shared handle. Escape hatch for callers that
    /// need raw access to the tokenizer or forward primitives.
    #[must_use]
    pub fn handle(&self) -> &Arc<ModelHandle> {
        &self.model
    }
}

impl Dispatcher for CpuDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
        Box::pin(async move { embed_text(&self.model, text) })
    }

    /// The substrate does not assemble batches itself. Multiple texts
    /// passed here run as one BertModel forward pass, cheaper than N
    /// serial single-text calls even on CPU because matmul amortises
    /// across the rows. "No batching" means no time-window queueing,
    /// not that batches are forbidden.
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
        Box::pin(async move { embed_batch(&self.model, texts) })
    }

    /// The built-in model is a BERT-family retrieval encoder loaded from
    /// the operator's model directory, and the query side of that family
    /// carries the BGE prefix.
    fn query_prefix(&self) -> &str {
        BGE_QUERY_PREFIX
    }

    fn fingerprint(&self) -> [u8; 16] {
        self.model.fingerprint()
    }
}

// Compile-time guard against candle / tokenizers regressing on
// thread-safety. If either crate stops being Send + Sync, the build
// breaks here instead of mysteriously at the call site.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ModelHandle>();
    assert_send_sync::<CpuDispatcher>();
    // Object safety is part of the contract: a shard holds one
    // `Arc<dyn Dispatcher>` whatever provider is behind it.
    assert_send_sync::<Arc<dyn Dispatcher>>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use futures_lite::future::block_on;

    /// A small mock Dispatcher proves the trait is usable without a
    /// real model.
    #[test]
    fn mock_dispatcher_implements_trait() {
        struct Mock {
            fp: [u8; 16],
        }
        impl Dispatcher for Mock {
            fn embed<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
                Box::pin(async { Ok([0.0; VECTOR_DIM]) })
            }
            fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
                Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                self.fp
            }
        }
        let m = Mock { fp: [0x11; 16] };
        let dyn_disp: &dyn Dispatcher = &m;
        assert_eq!(dyn_disp.fingerprint(), [0x11; 16]);
        assert_eq!(
            block_on(dyn_disp.embed_batch(&["a", "b"])).unwrap().len(),
            2
        );
    }

    /// Records every text that reached the model, and reports whatever
    /// query prefix it was built with.
    struct Recorder {
        prefix: &'static str,
        seen: std::sync::Mutex<Vec<String>>,
    }

    impl Recorder {
        fn new(prefix: &'static str) -> Self {
            Self {
                prefix,
                seen: std::sync::Mutex::new(Vec::new()),
            }
        }
        fn seen(&self) -> Vec<String> {
            self.seen.lock().unwrap().clone()
        }
    }

    impl Dispatcher for Recorder {
        fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
            Box::pin(async move {
                self.seen.lock().unwrap().push(text.to_string());
                Ok([0.0; VECTOR_DIM])
            })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
        }
        fn query_prefix(&self) -> &str {
            self.prefix
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    /// `embed_query` must hand the model the provider's own prefix, not
    /// any other provider's: a BGE-family model reached without it
    /// answers short queries badly, and a model reached with one it does
    /// not expect embeds the prefix as content.
    #[test]
    fn embed_query_applies_the_providers_own_prefix() {
        let r = Recorder::new(BGE_QUERY_PREFIX);
        block_on(r.embed("priya works at stripe")).unwrap();
        block_on(r.embed_query("priya works at stripe")).unwrap();
        let seen = r.seen();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0], "priya works at stripe");
        assert_eq!(
            seen[1],
            format!("{BGE_QUERY_PREFIX}priya works at stripe"),
            "the query path must carry this provider's prefix",
        );
    }

    /// A provider that needs no prefix is handed the query text exactly
    /// as the caller wrote it — nothing in the trait prepends a prefix
    /// the provider did not ask for.
    #[test]
    fn a_provider_with_no_prefix_sees_the_query_text_unchanged() {
        let r = Recorder::new("");
        block_on(r.embed_query("priya works at stripe")).unwrap();
        assert_eq!(r.seen(), vec!["priya works at stripe".to_string()]);
    }

    /// A provider that says nothing is taken to occupy the thread that polls
    /// it. The caller then protects its reactor from a pass that never needed
    /// it, which costs that provider throughput; the opposite default would
    /// stall a reactor on every pass of every provider that forgot to answer.
    #[test]
    fn a_provider_that_says_nothing_occupies_the_calling_thread() {
        let r = Recorder::new("");
        let dyn_disp: &dyn Dispatcher = &r;
        assert!(dyn_disp.occupies_calling_thread());
    }

    /// A provider whose pass is a socket wait says so, and says it through
    /// the trait object a shard holds.
    #[test]
    fn a_provider_whose_pass_only_waits_says_so() {
        struct Hosted;
        impl Dispatcher for Hosted {
            fn embed<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
                Box::pin(async { Ok([0.0; VECTOR_DIM]) })
            }
            fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
                Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn occupies_calling_thread(&self) -> bool {
                false
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0; 16]
            }
        }
        let dyn_disp: &dyn Dispatcher = &Hosted;
        assert!(!dyn_disp.occupies_calling_thread());
    }
}
