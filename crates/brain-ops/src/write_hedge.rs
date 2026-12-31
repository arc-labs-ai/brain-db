//! The hedged pass of a shard's write embedding window.
//!
//! Every write's vector comes from one pass of the shard's window
//! ([`crate::embedding`]), so one slow provider answer delays every write
//! batched into that pass. A pass still open after its hedge delay sends one
//! identical pass through the same dispatcher, so it carries the same tenant
//! credential to the same endpoint; [`crate::hedge_race`] states what the race
//! guarantees. An embedding is a pure function of its text, so either answer
//! is the same vector.
//!
//! The delay is observed, not configured: it is the 90th percentile of the
//! last [`SAMPLES`] answered passes of the same size class from the same
//! embedding model on this shard, bounded to [`DELAY_FLOOR`]..=[`DELAY_CAP`].
//! A size class with fewer than [`WARM_SAMPLES`] answered passes takes the
//! delay of the largest warm class below it, and sends no hedge when there is
//! none. A budget earns each pass a configured share of one hedge, so hedges
//! stay within that share of passes and a provider slow for everyone is never
//! sent twice the load. A dispatcher whose pass runs on the calling thread is
//! never hedged.

use std::cell::RefCell;
use std::num::NonZeroU8;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_embed::{Dispatcher, EmbedError, VECTOR_DIM};

use crate::hedge_race::{before_delay, Race};
use crate::query_hedge::HedgeOutcome;

/// The share of write passes that may send a hedge when a deployment names
/// none, in percent.
pub const DEFAULT_WRITE_EMBED_HEDGE_PERCENT: u8 = 10;

/// The largest hedge share a deployment may configure, in percent.
pub const MAX_WRITE_EMBED_HEDGE_PERCENT: u8 = 50;

/// Answered passes kept per size class.
pub const SAMPLES: usize = 64;

/// Answered passes a size class needs before its passes are hedged.
pub const WARM_SAMPLES: usize = 16;

/// The shortest hedge delay: below it a hedge races ordinary answers.
pub const DELAY_FLOOR: Duration = Duration::from_millis(100);

/// The longest hedge delay.
pub const DELAY_CAP: Duration = Duration::from_secs(5);

/// Hedges a model's budget can hold unspent.
const BURST_HEDGES: u32 = 10;

/// Embedding models whose pass latencies one shard keeps.
const MAX_MODELS: usize = 8;

/// Pass sizes 1, 2–3, 4–7, 8–15, 16–31 and 32 or more texts.
const SIZE_CLASSES: usize = 6;

/// One hedge in budget units; a pass earns its percentage of
/// [`HEDGE_COST`] / 100.
const HEDGE_COST: u32 = 1_000;

/// When a write window pass sends its hedge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteEmbedHedge {
    /// Every pass is one request.
    Off,
    /// A pass still open after its observed delay sends one hedge, within
    /// this share of passes, in percent.
    Adaptive(NonZeroU8),
}

/// A hedge share above [`MAX_WRITE_EMBED_HEDGE_PERCENT`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "write embed hedge share {percent}% is above the {MAX_WRITE_EMBED_HEDGE_PERCENT}% limit; \
     use 0 to send no hedge"
)]
pub struct HedgeShareTooHigh {
    pub percent: u8,
}

impl WriteEmbedHedge {
    /// The hedge for a configured share of passes in percent, where `0` sends
    /// no hedge. A share above [`MAX_WRITE_EMBED_HEDGE_PERCENT`] is refused.
    pub fn from_percent(percent: u8) -> Result<Self, HedgeShareTooHigh> {
        match NonZeroU8::new(percent) {
            None => Ok(Self::Off),
            Some(_) if percent > MAX_WRITE_EMBED_HEDGE_PERCENT => {
                Err(HedgeShareTooHigh { percent })
            }
            Some(share) => Ok(Self::Adaptive(share)),
        }
    }

    /// The configured share in percent, `0` when no hedge is sent.
    #[must_use]
    pub fn percent(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::Adaptive(share) => share.get(),
        }
    }
}

impl Default for WriteEmbedHedge {
    fn default() -> Self {
        Self::Adaptive(
            NonZeroU8::new(DEFAULT_WRITE_EMBED_HEDGE_PERCENT)
                .expect("the default share is nonzero"),
        )
    }
}

/// A window pass's vectors, or the refusal that ended it, with what its hedge
/// did. A pass sends no hedge while its size class is cold or the budget is
/// spent.
pub struct HedgedPass {
    pub result: Result<Vec<[f32; VECTOR_DIM]>, EmbedError>,
    pub outcome: HedgeOutcome,
}

/// Embed one window pass, sending one hedge through `embedder` when the pass
/// is still open after the delay this shard has observed for its size.
pub async fn embed_pass_hedged(
    embedder: &Arc<dyn Dispatcher>,
    texts: Vec<String>,
    hedge: WriteEmbedHedge,
) -> HedgedPass {
    let share = match hedge {
        WriteEmbedHedge::Adaptive(share) if !embedder.occupies_calling_thread() => share.get(),
        _ => {
            return HedgedPass {
                result: crate::embedding::embed_batch_reactor_safe(embedder, texts).await,
                outcome: HedgeOutcome::NotSent,
            }
        }
    };
    let model = embedder.fingerprint();
    let count = texts.len();
    let delay = with_clock(model, |clock| {
        clock.earn(share);
        clock.delay(count)
    });
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let started = Instant::now();
    let mut primary = embedder.embed_batch(&refs);
    let (result, outcome) = match delay {
        None => (primary.await, HedgeOutcome::NotSent),
        Some(delay) => match before_delay(&mut primary, delay).await {
            Some(result) => (result, HedgeOutcome::NotSent),
            None if with_clock(model, PassClock::spend) => {
                Race::new(primary, embedder.embed_batch(&refs)).await
            }
            None => (primary.await, HedgeOutcome::NotSent),
        },
    };
    if result.is_ok() {
        let elapsed = started.elapsed();
        with_clock(model, |clock| clock.record(count, elapsed));
    }
    HedgedPass { result, outcome }
}

thread_local! {
    /// This shard's pass clocks, one per embedding model.
    static CLOCKS: RefCell<Clocks> = RefCell::new(Clocks::default());
}

fn with_clock<R>(model: [u8; 16], f: impl FnOnce(&mut PassClock) -> R) -> R {
    CLOCKS.with(|clocks| f(clocks.borrow_mut().get(model)))
}

#[derive(Default)]
struct Clocks {
    clocks: Vec<PassClock>,
    tick: u64,
}

impl Clocks {
    /// The model's clock, replacing the least recently used one when
    /// [`MAX_MODELS`] are already kept.
    fn get(&mut self, model: [u8; 16]) -> &mut PassClock {
        self.tick += 1;
        let index = match self.clocks.iter().position(|clock| clock.model == model) {
            Some(index) => index,
            None if self.clocks.len() < MAX_MODELS => {
                self.clocks.push(PassClock::new(model));
                self.clocks.len() - 1
            }
            None => {
                let index = self
                    .clocks
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, clock)| clock.used)
                    .map_or(0, |(index, _)| index);
                self.clocks[index] = PassClock::new(model);
                index
            }
        };
        let clock = &mut self.clocks[index];
        clock.used = self.tick;
        clock
    }
}

/// One model's answered pass latencies by size class, and its hedge budget.
struct PassClock {
    model: [u8; 16],
    used: u64,
    sizes: [Latencies; SIZE_CLASSES],
    budget: u32,
}

impl PassClock {
    fn new(model: [u8; 16]) -> Self {
        Self {
            model,
            used: 0,
            sizes: [Latencies::default(); SIZE_CLASSES],
            budget: BURST_HEDGES * HEDGE_COST,
        }
    }

    /// The p90 of the pass's size class, or while that class is cold, of the
    /// largest warm class below it: a smaller pass answers no slower, so its
    /// delay hedges no later than the pass's own would.
    fn delay(&self, texts: usize) -> Option<Duration> {
        self.sizes[..=size_class(texts)]
            .iter()
            .rev()
            .find_map(Latencies::p90)
            .map(|delay| delay.clamp(DELAY_FLOOR, DELAY_CAP))
    }

    fn earn(&mut self, share: u8) {
        self.budget =
            (self.budget + u32::from(share) * HEDGE_COST / 100).min(BURST_HEDGES * HEDGE_COST);
    }

    fn spend(&mut self) -> bool {
        let spent = self.budget >= HEDGE_COST;
        if spent {
            self.budget -= HEDGE_COST;
        }
        spent
    }

    fn record(&mut self, texts: usize, elapsed: Duration) {
        self.sizes[size_class(texts)].record(elapsed);
    }
}

fn size_class(texts: usize) -> usize {
    (texts.max(1).ilog2() as usize).min(SIZE_CLASSES - 1)
}

/// The last [`SAMPLES`] answered pass latencies of one size class, in
/// microseconds.
#[derive(Clone, Copy)]
struct Latencies {
    micros: [u32; SAMPLES],
    len: usize,
    next: usize,
}

impl Default for Latencies {
    fn default() -> Self {
        Self {
            micros: [0; SAMPLES],
            len: 0,
            next: 0,
        }
    }
}

impl Latencies {
    fn record(&mut self, elapsed: Duration) {
        self.micros[self.next] = u32::try_from(elapsed.as_micros()).unwrap_or(u32::MAX);
        self.next = (self.next + 1) % SAMPLES;
        self.len = (self.len + 1).min(SAMPLES);
    }

    fn p90(&self) -> Option<Duration> {
        if self.len < WARM_SAMPLES {
            return None;
        }
        let mut samples = self.micros;
        let samples = &mut samples[..self.len];
        let (_, p90, _) = samples.select_nth_unstable(self.len * 9 / 10);
        Some(Duration::from_micros(u64::from(*p90)))
    }
}

#[cfg(test)]
mod tests;
