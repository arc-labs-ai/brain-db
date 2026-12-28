//! Dispatch surface for text → vector.
//!
//! The [`Dispatcher`] trait every embedder implements. There is **no**
//! window-and-batch machinery here: assembling a batch by waiting for more
//! requests needs a shard's own view of what is in flight, which belongs a
//! layer above, so each call made here is dispatched as it arrives.
//!
//! The trait exists so the cache can wrap any `Dispatcher`, and so ops can
//! test against a mock without an embedding endpoint behind it.
//!
//! Dispatch is asynchronous. An embedder reaches its model over the network,
//! and the boxed `Send` futures mean every provider lives behind the one
//! `Arc<dyn Dispatcher>` a shard holds.
//!
//! Concurrency: `Dispatcher: Send + Sync` and every returned future is
//! `Send`, so a future may be polled on a thread other than the one that
//! created it and many callers may have one in flight at once.
//!
//! A provider that runs its model on the calling CPU does all of its work
//! inside the first poll and occupies that thread for the whole pass.
//! Callers that must not block — a shard's reactor — poll such a future
//! somewhere blocking is allowed, and
//! [`Dispatcher::occupies_calling_thread`] is how they tell which providers
//! those are. A provider that reaches its model over the network answers
//! `false` and is polled on the reactor itself.

use std::future::Future;
use std::num::{NonZeroU64, NonZeroUsize};
use std::pin::Pin;
use std::sync::Arc;

use crate::error::EmbedError;
use crate::vector::VECTOR_DIM;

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
/// **not** assemble batches by waiting for more requests at this layer — but
/// it does honour batches the caller already has, because an endpoint takes
/// an array of inputs and answers them in one round trip.
pub trait Dispatcher: Send + Sync {
    /// Embed a *passage* (stored vector). Returns a 1024-dim L2-normalised
    /// vector. Use this for ENCODE memory text, entity canonical names,
    /// statement text, and anywhere else the vector goes *into* the index.
    fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a>;

    /// Embed a caller-provided batch in one pass.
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

    /// Whether one surface text embeds to the SAME vector as a query and as
    /// a passage.
    ///
    /// False unless a provider states otherwise, which is the answer that is
    /// always safe to act on: a caller holding one side may use it as the
    /// other only when this is true. A provider that marks its query side at
    /// all answers false — including one that marks it by a request field
    /// rather than by [`Self::query_prefix`], so an empty prefix does not
    /// imply this and must not be read as implying it.
    fn query_is_symmetric(&self) -> bool {
        false
    }

    /// Embed a *query* (lookup vector). Returns a 1024-dim L2-normalised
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

    /// Look up an existing query embedding in memory without dispatching an
    /// embedding request. Returns `None` when the dispatcher has no eligible row.
    fn cached_query(&self, _text: &str) -> Option<[f32; VECTOR_DIM]> {
        None
    }

    /// Embed a caller-provided batch of *queries* in one pass.
    ///
    /// Every text is a query and reaches the model carrying this provider's
    /// [`Self::query_prefix`], applied here and never by the caller. Returns
    /// one vector per input text in input order; a provider that cannot
    /// return the full set fails the whole batch rather than returning a
    /// short one, so a batch is one fate and a caller that needs a refused
    /// row to cost only itself embeds that row on its own.
    ///
    /// A query vector and a passage vector for the same surface text are
    /// different vectors whenever the provider treats the two sides
    /// asymmetrically.
    fn embed_query_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
        let prefix = self.query_prefix();
        if prefix.is_empty() {
            return self.embed_batch(texts);
        }
        let prefixed: Vec<String> = texts
            .iter()
            .map(|text| {
                let mut owned = String::with_capacity(prefix.len() + text.len());
                owned.push_str(prefix);
                owned.push_str(text);
                owned
            })
            .collect();
        Box::pin(async move {
            let refs: Vec<&str> = prefixed.iter().map(String::as_str).collect();
            self.embed_batch(&refs).await
        })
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

    /// The credential this provider embeds under, as an opaque 16-byte
    /// identity, or `None` for the operator's own credential.
    ///
    /// A vector produced under one tenant's credential is that tenant's
    /// billed work and is never answered to a caller on another credential,
    /// so the cue cache keys on this. A provider holding a tenant credential
    /// answers an identity that changes whenever the credential is replaced.
    /// The identity is never the secret and is never derived from it.
    fn credential_identity(&self) -> Option<[u8; 16]> {
        None
    }

    /// What one request to this provider's model may carry. A caller that
    /// assembles its own batches keeps each one within these limits; a
    /// provider whose model runs in this process states none.
    fn batch_limits(&self) -> BatchLimits {
        BatchLimits::UNBOUNDED
    }

    /// 16-byte BLAKE3-truncated model fingerprint.
    /// Stable for the process lifetime; used by the cache key and
    /// the ENCODE path to stamp stored vectors.
    fn fingerprint(&self) -> [u8; 16];
}

/// The most one embedding request may carry: input texts, and tokens summed
/// across every input.
///
/// No tokenizer runs on this side, so a caller counts a text's bytes against
/// the token limit: every token a model reads covers at least one byte of the
/// text, so texts whose bytes fit the limit fit its tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchLimits {
    inputs: NonZeroUsize,
    tokens: NonZeroU64,
}

impl BatchLimits {
    /// No limit stated by the provider.
    pub const UNBOUNDED: Self = Self {
        inputs: NonZeroUsize::MAX,
        tokens: NonZeroU64::MAX,
    };

    #[must_use]
    pub const fn new(inputs: NonZeroUsize, tokens: NonZeroU64) -> Self {
        Self { inputs, tokens }
    }

    /// The most input texts one request may carry.
    #[must_use]
    pub const fn inputs(self) -> NonZeroUsize {
        self.inputs
    }

    /// The most tokens one request may carry, summed across its inputs.
    #[must_use]
    pub const fn tokens(self) -> NonZeroU64 {
        self.tokens
    }

    /// Whether `texts` more texts of `bytes` in all may join a request already
    /// carrying `held_texts` texts of `held_bytes`.
    #[must_use]
    pub fn admits(self, held_texts: usize, held_bytes: u64, texts: usize, bytes: u64) -> bool {
        held_texts.saturating_add(texts) <= self.inputs.get()
            && held_bytes.saturating_add(bytes) <= self.tokens.get()
    }
}

/// Asymmetric-retrieval prefix the `bge` model family requires in front of a
/// query, and the value a provider serving one of those models reports as its
/// [`Dispatcher::query_prefix`]. Concatenated directly with the query text —
/// no separator.
///
/// It belongs to that family and to no other. A provider serving a model
/// trained symmetrically answers the empty string: handed this prefix, such a
/// model embeds it as content and the cue's vector moves away from the
/// passages it should match. A `bge`-family provider that omits it degrades
/// short-query recall badly.
pub const BGE_QUERY_PREFIX: &str = "Represent this sentence for searching relevant passages: ";

// Object safety is part of the contract: a shard holds one
// `Arc<dyn Dispatcher>` whatever provider is behind it, and every provider's
// futures may be polled from a thread other than the one that made them.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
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

    /// Records every batch that reached the model, and returns a vector
    /// carrying the input's position so a reordered answer is detectable.
    struct BatchRecorder {
        prefix: &'static str,
        batches: std::sync::Mutex<Vec<Vec<String>>>,
    }

    impl BatchRecorder {
        fn new(prefix: &'static str) -> Self {
            Self {
                prefix,
                batches: std::sync::Mutex::new(Vec::new()),
            }
        }
        fn batches(&self) -> Vec<Vec<String>> {
            self.batches.lock().unwrap().clone()
        }
        /// The one batch that reached the model. Panics when the provider saw
        /// no batch or more than one.
        fn only_batch(&self) -> Vec<String> {
            let batches = self.batches();
            assert_eq!(batches.len(), 1, "exactly one batch must reach the model");
            batches.into_iter().next().unwrap()
        }
    }

    /// Marks a vector with the position of the text it answers.
    fn positioned(index: usize) -> [f32; VECTOR_DIM] {
        let mut v = [0.0_f32; VECTOR_DIM];
        v[0] = index as f32 + 1.0;
        v
    }

    impl Dispatcher for BatchRecorder {
        fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
            Box::pin(async move {
                self.batches.lock().unwrap().push(vec![text.to_string()]);
                Ok(positioned(0))
            })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            Box::pin(async move {
                self.batches
                    .lock()
                    .unwrap()
                    .push(texts.iter().map(|t| (*t).to_string()).collect());
                Ok((0..texts.len()).map(positioned).collect())
            })
        }
        fn query_prefix(&self) -> &str {
            self.prefix
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0x5A; 16]
        }
    }

    /// Every text in a query batch reaches the model carrying the provider's
    /// own prefix, exactly once. A batch whose rows reach the model bare
    /// embeds queries into the passage space, and a row carrying the prefix
    /// twice embeds the prefix as content.
    #[test]
    fn a_query_batch_carries_the_prefix_on_every_text() {
        let r = BatchRecorder::new(BGE_QUERY_PREFIX);
        let texts = ["priya works at stripe", "who owns billing", "ship date"];
        let out = block_on(r.embed_query_batch(&texts)).unwrap();

        assert_eq!(out.len(), texts.len(), "one vector per input text");
        let seen = r.only_batch();
        assert_eq!(seen.len(), texts.len());
        for (text, got) in texts.iter().zip(seen.iter()) {
            assert_eq!(
                got,
                &format!("{BGE_QUERY_PREFIX}{text}"),
                "every row must carry this provider's prefix once",
            );
            assert_eq!(
                got.matches(BGE_QUERY_PREFIX).count(),
                1,
                "the prefix must not be applied twice",
            );
        }
    }

    /// A provider that needs no prefix is handed every row exactly as the
    /// caller wrote it: nothing in the trait prepends a marker the provider
    /// did not ask for, and a symmetrically trained model handed one embeds
    /// it as content.
    #[test]
    fn a_query_batch_for_a_provider_with_no_prefix_is_unchanged() {
        let r = BatchRecorder::new("");
        let texts = ["priya works at stripe", "who owns billing"];
        let out = block_on(r.embed_query_batch(&texts)).unwrap();

        assert_eq!(out.len(), texts.len());
        assert_eq!(
            r.only_batch(),
            vec![
                "priya works at stripe".to_string(),
                "who owns billing".to_string(),
            ],
            "no prefix may be added for a provider that reports none",
        );
    }

    /// The answer is in input order. A caller matches a returned vector to
    /// its cue by position and nothing else, so a batch that answers out of
    /// order silently attributes every vector to the wrong cue.
    #[test]
    fn a_query_batch_answers_in_input_order() {
        for prefix in [BGE_QUERY_PREFIX, ""] {
            let r = BatchRecorder::new(prefix);
            let texts = ["first", "second", "third", "fourth"];
            let out = block_on(r.embed_query_batch(&texts)).unwrap();

            assert_eq!(out.len(), 4);
            let order: Vec<f32> = out.iter().map(|v| v[0]).collect();
            assert_eq!(
                order,
                vec![1.0, 2.0, 3.0, 4.0],
                "input order must equal output order",
            );
            // The model saw the rows in that same order.
            assert_eq!(
                r.only_batch(),
                texts
                    .iter()
                    .map(|t| format!("{prefix}{t}"))
                    .collect::<Vec<_>>(),
                "the provider must receive the rows in input order",
            );
        }
    }

    /// An empty query batch reaches the provider as an empty batch and
    /// answers with no vectors. One vector per input text, and there are no
    /// input texts.
    #[test]
    fn an_empty_query_batch_answers_empty() {
        for prefix in [BGE_QUERY_PREFIX, ""] {
            let r = BatchRecorder::new(prefix);
            let out = block_on(r.embed_query_batch(&[])).unwrap();
            assert!(out.is_empty(), "no inputs, no vectors");
            assert_eq!(
                r.only_batch(),
                Vec::<String>::new(),
                "the empty batch reaches the provider empty",
            );
        }
    }

    /// A one-row query batch and a single query embed are the same request.
    /// The batch path is an optimisation, not a second way to mark a query:
    /// a caller that splits a batch must get the vectors it would have got
    /// from the batch.
    #[test]
    fn a_one_row_query_batch_matches_the_single_query_embed() {
        for prefix in [BGE_QUERY_PREFIX, ""] {
            let batched = BatchRecorder::new(prefix);
            let single = BatchRecorder::new(prefix);

            let from_batch = block_on(batched.embed_query_batch(&["priya works at stripe"]))
                .unwrap()
                .remove(0);
            let from_single = block_on(single.embed_query("priya works at stripe")).unwrap();

            assert_eq!(
                from_batch, from_single,
                "one text must embed to the same query vector either way",
            );
            assert_eq!(
                batched.only_batch(),
                single.only_batch(),
                "both paths must hand the model the same text",
            );
        }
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

    /// A provider that names no credential embeds on the operator's, and the
    /// cue cache files its vectors under the operator scope.
    #[test]
    fn a_provider_that_says_nothing_reports_no_credential_identity() {
        let r = Recorder::new("");
        let dyn_disp: &dyn Dispatcher = &r;
        assert_eq!(dyn_disp.credential_identity(), None);
    }
}
