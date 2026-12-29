//! Provider usage of the embedding calls one request makes.
//!
//! A request's embeds pass through caches, credential selection, hedging and
//! a shard's batch collector before they reach a provider, and none of those
//! layers knows which request it serves. The request therefore runs inside a
//! [`UsageScope`]: while the scope is polled, every provider round trip that
//! completes on that thread is recorded in the scope's [`EmbedUsageMeter`].
//!
//! - A round trip polled outside any scope is not recorded.
//! - Scopes nest: the innermost scope being polled receives the record, so a
//!   batch collector serving several requests meters each batch on its own
//!   and hands each request its share with [`EmbedUsageMeter::record_share`].
//! - A cache hit makes no round trip and records nothing.
//! - A provider that reports no token count records the call with no tokens.

use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use parking_lot::Mutex;

/// Most distinct models one request's usage keeps.
pub const MAX_MODELS: usize = 4;

/// The name the last entry takes once models beyond [`MAX_MODELS`] fold into it.
pub const OTHER_MODELS: &str = "other";

/// What one model was asked to embed on behalf of a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbedUsage {
    /// The model id as the provider spells it.
    pub model: Arc<str>,
    /// Provider round trips.
    pub calls: u64,
    /// Input tokens the provider reported; `None` when it reported none for
    /// any of the calls.
    pub prompt_tokens: Option<u64>,
}

/// The usage one request accumulated, per model.
///
/// Uncontended in practice: a request's embeds complete on the thread that
/// polls the request.
#[derive(Debug, Default)]
pub struct EmbedUsageMeter {
    models: Mutex<Vec<EmbedUsage>>,
}

impl EmbedUsageMeter {
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Records `calls` round trips to `model` that spent `prompt_tokens`.
    /// A model beyond [`MAX_MODELS`] distinct ones folds into the last entry,
    /// which is then named [`OTHER_MODELS`].
    pub fn record_share(&self, model: &Arc<str>, calls: u64, prompt_tokens: Option<u64>) {
        let mut models = self.models.lock();
        let found = models.iter().position(|entry| *entry.model == **model);
        let entry = match found {
            Some(index) => &mut models[index],
            None if models.len() < MAX_MODELS => {
                models.push(EmbedUsage {
                    model: Arc::clone(model),
                    calls,
                    prompt_tokens,
                });
                return;
            }
            None => {
                let last = models.last_mut().expect("a full meter has a last entry");
                last.model = Arc::from(OTHER_MODELS);
                last
            }
        };
        entry.calls = entry.calls.saturating_add(calls);
        entry.prompt_tokens = entry
            .prompt_tokens
            .zip(prompt_tokens)
            .map(|(held, added)| held.saturating_add(added));
    }

    /// The usage recorded so far, per model, in first-recorded order.
    #[must_use]
    pub fn snapshot(&self) -> Vec<EmbedUsage> {
        self.models.lock().clone()
    }

    /// Whether nothing was recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.models.lock().is_empty()
    }
}

thread_local! {
    static CURRENT: RefCell<Option<Arc<EmbedUsageMeter>>> = const { RefCell::new(None) };
}

/// Records one provider round trip in the meter of the scope being polled on
/// this thread, if any.
pub fn record_round_trip(model: &Arc<str>, prompt_tokens: Option<u64>) {
    CURRENT.with(|current| {
        if let Some(meter) = current.borrow().as_ref() {
            meter.record_share(model, 1, prompt_tokens);
        }
    });
}

/// Records usage already attributed to this request, such as its share of a
/// batch another request collected, in the meter of the scope being polled.
pub fn record_in_scope(usage: &EmbedUsage) {
    CURRENT.with(|current| {
        if let Some(meter) = current.borrow().as_ref() {
            meter.record_share(&usage.model, usage.calls, usage.prompt_tokens);
        }
    });
}

pin_project_lite::pin_project! {
    /// A future whose embedding round trips are recorded in one meter.
    pub struct UsageScope<F> {
        meter: Arc<EmbedUsageMeter>,
        #[pin]
        inner: F,
    }
}

impl<F> UsageScope<F> {
    pub fn new(meter: Arc<EmbedUsageMeter>, inner: F) -> Self {
        Self { meter, inner }
    }
}

impl<F: Future> Future for UsageScope<F> {
    type Output = F::Output;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<F::Output> {
        let this = self.project();
        let previous = CURRENT.with(|current| current.replace(Some(Arc::clone(this.meter))));
        let _restore = Restore(previous);
        this.inner.poll(cx)
    }
}

/// Puts the enclosing scope's meter back when a poll ends, panics included.
struct Restore(Option<Arc<EmbedUsageMeter>>);

impl Drop for Restore {
    fn drop(&mut self) {
        let previous = self.0.take();
        CURRENT.with(|current| *current.borrow_mut() = previous);
    }
}

/// Splits `total` tokens over parts weighted by `weights`, so the shares sum
/// to `total` exactly. Equal weights split evenly, the remainder going to the
/// earliest parts.
#[must_use]
pub fn apportion(total: u64, weights: &[u64]) -> Vec<u64> {
    if weights.is_empty() {
        return Vec::new();
    }
    let sum: u128 = weights.iter().map(|weight| u128::from(*weight)).sum();
    if sum == 0 {
        let parts = weights.len() as u64;
        return (0..parts)
            .map(|index| total / parts + u64::from(index < total % parts))
            .collect();
    }
    let mut shares: Vec<u64> = weights
        .iter()
        .map(|weight| {
            u64::try_from(u128::from(total) * u128::from(*weight) / sum).unwrap_or(u64::MAX)
        })
        .collect();
    let mut left = total.saturating_sub(shares.iter().sum());
    for share in &mut shares {
        if left == 0 {
            break;
        }
        *share += 1;
        left -= 1;
    }
    shares
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(name: &str) -> Arc<str> {
        Arc::from(name)
    }

    #[test]
    fn a_round_trip_inside_a_scope_is_recorded_and_outside_is_not() {
        let meter = EmbedUsageMeter::new();
        record_round_trip(&model("m"), Some(5));
        let scoped = UsageScope::new(Arc::clone(&meter), async {
            record_round_trip(&model("m"), Some(8))
        });
        futures_lite::future::block_on(scoped);
        record_round_trip(&model("m"), Some(5));
        assert_eq!(
            meter.snapshot(),
            vec![EmbedUsage {
                model: model("m"),
                calls: 1,
                prompt_tokens: Some(8)
            }]
        );
    }

    #[test]
    fn the_innermost_scope_receives_the_record() {
        let outer = EmbedUsageMeter::new();
        let inner = EmbedUsageMeter::new();
        let nested = UsageScope::new(Arc::clone(&inner), async {
            record_round_trip(&model("m"), Some(3));
        });
        futures_lite::future::block_on(UsageScope::new(Arc::clone(&outer), async move {
            nested.await;
            record_round_trip(&model("m"), Some(2));
        }));
        assert_eq!(inner.snapshot()[0].prompt_tokens, Some(3));
        assert_eq!(outer.snapshot()[0].prompt_tokens, Some(2));
    }

    #[test]
    fn an_unreported_token_count_leaves_the_model_unreported() {
        let meter = EmbedUsageMeter::new();
        meter.record_share(&model("m"), 1, Some(4));
        meter.record_share(&model("m"), 1, None);
        assert_eq!(meter.snapshot()[0].calls, 2);
        assert_eq!(meter.snapshot()[0].prompt_tokens, None);
    }

    #[test]
    fn a_fifth_model_folds_into_the_fourth_entry_named_other() {
        let meter = EmbedUsageMeter::new();
        for name in ["a", "b", "c", "d", "e"] {
            meter.record_share(&model(name), 1, Some(2));
        }
        let usage = meter.snapshot();
        assert_eq!(usage.len(), MAX_MODELS);
        assert_eq!(&*usage[3].model, OTHER_MODELS);
        assert_eq!((usage[3].calls, usage[3].prompt_tokens), (2, Some(4)));
    }

    #[test]
    fn apportioned_shares_sum_to_the_batch_total() {
        assert_eq!(apportion(10, &[1, 1, 1]), vec![4, 3, 3]);
        assert_eq!(apportion(9, &[100, 200]), vec![3, 6]);
        assert_eq!(apportion(7, &[0, 0]), vec![4, 3]);
        let shares = apportion(1001, &[13, 17, 19, 23]);
        assert_eq!(shares.iter().sum::<u64>(), 1001);
    }
}
