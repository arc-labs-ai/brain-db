use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use brain_embed::{EmbedBatchFuture, EmbedFuture};

/// How one pass of [`Scripted`] answers.
#[derive(Clone, Copy)]
enum Step {
    /// Answers at once with rows of this value.
    Now(f32),
    /// Answers after this many milliseconds, timed on a thread of its own.
    After(u64, f32),
    /// Never answers.
    Never,
}

/// A network-shaped embedder answering its passes in script order.
struct Scripted {
    script: Mutex<Vec<Step>>,
    calls: AtomicUsize,
    occupies: bool,
}

impl Scripted {
    fn new(script: Vec<Step>) -> Arc<Self> {
        Arc::new(Self {
            script: Mutex::new(script.into_iter().rev().collect()),
            calls: AtomicUsize::new(0),
            occupies: false,
        })
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

fn timed(millis: u64) -> tokio::sync::oneshot::Receiver<()> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(millis));
        match tx.send(()) {
            Ok(()) | Err(()) => {}
        }
    });
    rx
}

impl Dispatcher for Scripted {
    fn embed<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
        unreachable!("a write window pass is a batch")
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let step = self
            .script
            .lock()
            .unwrap()
            .pop()
            .expect("the script names every pass");
        let rows = texts.len();
        Box::pin(async move {
            let value = match step {
                Step::Now(value) => value,
                Step::After(millis, value) => {
                    timed(millis).await.expect("timer thread answers");
                    value
                }
                Step::Never => std::future::pending().await,
            };
            Ok(vec![[value; VECTOR_DIM]; rows])
        })
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn occupies_calling_thread(&self) -> bool {
        self.occupies
    }

    fn fingerprint(&self) -> [u8; 16] {
        [9; 16]
    }
}

/// Run `passes` one after another on one shard executor, each of `texts`
/// texts, and return what each pass's hedge did with its first row's value.
fn run(
    embedder: &Arc<Scripted>,
    hedge: WriteEmbedHedge,
    passes: usize,
    texts: usize,
) -> Vec<(HedgeOutcome, f32, Duration)> {
    let embedder = Arc::clone(embedder);
    glommio::LocalExecutorBuilder::default()
        .name("write-hedge-test")
        .spawn(move || async move {
            let dispatcher: Arc<dyn Dispatcher> = embedder;
            let mut out = Vec::with_capacity(passes);
            for _ in 0..passes {
                let started = Instant::now();
                let pass =
                    embed_pass_hedged(&dispatcher, vec!["text".to_owned(); texts], hedge).await;
                let rows = pass.result.expect("the pass answers");
                assert_eq!(rows.len(), texts);
                out.push((pass.outcome, rows[0][0], started.elapsed()));
            }
            out
        })
        .expect("spawn glommio test executor")
        .join()
        .expect("test executor join")
}

fn warm_then(tail: &[Step]) -> Vec<Step> {
    let mut script = vec![Step::Now(0.0); WARM_SAMPLES];
    script.extend_from_slice(tail);
    script
}

#[test]
fn a_cold_size_class_sends_no_hedge_however_slow_the_pass() {
    let embedder = Scripted::new(vec![Step::After(300, 1.0)]);
    let passes = run(&embedder, WriteEmbedHedge::default(), 1, 4);
    assert_eq!(passes[0].0, HedgeOutcome::NotSent);
    assert_eq!(embedder.calls(), 1);
}

#[test]
fn a_hung_pass_past_its_observed_delay_is_answered_by_the_hedge() {
    let embedder = Scripted::new(warm_then(&[Step::Never, Step::Now(2.0)]));
    let passes = run(&embedder, WriteEmbedHedge::default(), WARM_SAMPLES + 1, 4);
    let (outcome, value, elapsed) = passes[WARM_SAMPLES];
    assert_eq!(outcome, HedgeOutcome::HedgeWon);
    assert_eq!(value, 2.0, "the rows come from the hedge pass");
    assert_eq!(embedder.calls(), WARM_SAMPLES + 2);
    assert!(
        elapsed >= DELAY_FLOOR && elapsed < Duration::from_secs(2),
        "{elapsed:?}"
    );
}

#[test]
fn a_pass_inside_its_observed_delay_sends_no_hedge() {
    let embedder = Scripted::new(warm_then(&[Step::After(20, 1.0)]));
    let passes = run(&embedder, WriteEmbedHedge::default(), WARM_SAMPLES + 1, 4);
    assert_eq!(passes[WARM_SAMPLES].0, HedgeOutcome::NotSent);
    assert_eq!(embedder.calls(), WARM_SAMPLES + 1);
}

#[test]
fn hedges_stop_when_the_share_of_passes_is_spent() {
    // A full budget holds ten hedges and each pass earns a tenth of one.
    let slow = 12;
    let embedder = Scripted::new(warm_then(
        &(0..slow)
            .flat_map(|index| {
                if index < 11 {
                    vec![Step::After(600, 1.0), Step::Now(2.0)]
                } else {
                    vec![Step::After(600, 1.0)]
                }
            })
            .collect::<Vec<_>>(),
    ));
    let passes = run(
        &embedder,
        WriteEmbedHedge::default(),
        WARM_SAMPLES + slow,
        1,
    );
    let hedged = passes
        .iter()
        .filter(|(outcome, _, _)| outcome.fired())
        .count();
    assert_eq!(hedged, 11, "ten held and one earned");
    let (last, value, elapsed) = passes[WARM_SAMPLES + slow - 1];
    assert_eq!(
        last,
        HedgeOutcome::NotSent,
        "a spent budget waits out the pass"
    );
    assert_eq!(value, 1.0);
    assert!(elapsed >= Duration::from_millis(600));
    assert_eq!(embedder.calls(), WARM_SAMPLES + 11 * 2 + 1);
}

#[test]
fn a_dispatcher_on_the_calling_thread_and_a_zero_share_never_hedge() {
    let embedder = Arc::new(Scripted {
        script: Mutex::new(vec![Step::Now(0.0); WARM_SAMPLES + 1]),
        calls: AtomicUsize::new(0),
        occupies: true,
    });
    let passes = run(&embedder, WriteEmbedHedge::default(), WARM_SAMPLES + 1, 1);
    assert!(passes.iter().all(|(outcome, _, _)| !outcome.fired()));

    let embedder = Scripted::new(warm_then(&[Step::After(300, 1.0)]));
    let passes = run(&embedder, WriteEmbedHedge::Off, WARM_SAMPLES + 1, 4);
    assert!(passes.iter().all(|(outcome, _, _)| !outcome.fired()));
    assert_eq!(embedder.calls(), WARM_SAMPLES + 1);
}

#[test]
fn the_delay_is_the_observed_p90_of_the_pass_size_within_its_bounds() {
    let mut clock = PassClock::new([1; 16]);
    for millis in 1..=100 {
        clock.record(1, Duration::from_millis(millis * 10));
    }
    // The last 64 single-text passes took 370..=1000 ms.
    assert_eq!(clock.delay(1), Some(Duration::from_millis(940)));
    assert_eq!(
        clock.delay(8),
        Some(Duration::from_millis(940)),
        "a cold size class takes the largest warm class below it"
    );
    for _ in 0..WARM_SAMPLES {
        clock.record(8, Duration::from_millis(5));
        clock.record(16, Duration::from_secs(30));
    }
    assert_eq!(clock.delay(9), Some(DELAY_FLOOR));
    assert_eq!(clock.delay(20), Some(DELAY_CAP));
    assert_eq!(
        PassClock::new([2; 16]).delay(1),
        None,
        "no warm class sends no hedge"
    );
}

#[test]
fn the_share_is_bounded_and_zero_turns_the_hedge_off() {
    assert_eq!(WriteEmbedHedge::from_percent(0), Ok(WriteEmbedHedge::Off));
    assert_eq!(
        WriteEmbedHedge::from_percent(50).map(WriteEmbedHedge::percent),
        Ok(50)
    );
    assert_eq!(
        WriteEmbedHedge::from_percent(51),
        Err(HedgeShareTooHigh { percent: 51 })
    );
    assert_eq!(
        WriteEmbedHedge::default().percent(),
        DEFAULT_WRITE_EMBED_HEDGE_PERCENT
    );
}
