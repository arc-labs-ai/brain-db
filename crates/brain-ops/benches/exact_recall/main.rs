//! Exact-space RECALL on the production resident path over a seeded generation.
//!
//! Flags: `--rows 1000,10000` (row counts) and `--samples N` (RECALLs per arm).
//! Cargo's own flags (`--bench`) and unknown arguments are ignored.

#[cfg(target_os = "linux")]
mod fixture;
#[cfg(target_os = "linux")]
mod probes;

#[cfg(not(target_os = "linux"))]
fn main() {}

#[cfg(target_os = "linux")]
fn main() {
    linux::run();
}

#[cfg(target_os = "linux")]
mod linux {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use brain_ops::handlers::recall::ResidentRecall;
    use brain_ops::test_support::keyed_ops_context_for_tests;
    use brain_ops::RequestCaller;
    use brain_planner::executor::QueryDeadline;
    use brain_protocol::ops::memory::RecallRequest;

    use crate::fixture::{recall_keys, unit_vector, SeededSpace, CUE};
    use crate::probes::{ArmReport, Latencies, Memory, SyscallTally, ThreadIo, TracedLanes};

    const DEFAULT_ROWS: [u64; 3] = [1_000, 10_000, 100_000];
    const DEFAULT_SAMPLES: usize = 30;
    /// A vectored RECALL above this many rows is refused.
    const SCAN_ROWS: u64 = 4_096;
    /// Cold samples each follow a committed write, so there are fewer of them.
    const COLD_SAMPLES: usize = 5;
    const MAX_RESULTS: u32 = 10;
    const DEADLINE: Duration = Duration::from_secs(300);

    /// Embeds every cue to the same unit vector, or fails to leave RECALL lexical-only.
    struct BenchEmbedder {
        available: bool,
    }

    impl brain_embed::Dispatcher for BenchEmbedder {
        fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
            let available = self.available;
            Box::pin(async move {
                if available {
                    Ok(unit_vector())
                } else {
                    Err(brain_embed::EmbedError::ProviderTimeout {
                        provider: "exact_recall bench",
                    })
                }
            })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async { Ok(vec![unit_vector(); texts.len()]) })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn occupies_calling_thread(&self) -> bool {
            false
        }

        fn fingerprint(&self) -> [u8; 16] {
            [20; 16]
        }
    }

    struct Args {
        rows: Vec<u64>,
        samples: usize,
    }

    fn parse_args() -> Args {
        let mut args = Args {
            rows: DEFAULT_ROWS.to_vec(),
            samples: DEFAULT_SAMPLES,
        };
        let mut iter = std::env::args().skip(1);
        while let Some(flag) = iter.next() {
            match flag.as_str() {
                "--rows" => {
                    let value = iter.next().expect("--rows needs a comma-separated list");
                    args.rows = value
                        .split(',')
                        .map(|rows| rows.trim().parse().expect("--rows must be integers"))
                        .collect();
                }
                "--samples" => {
                    args.samples = iter
                        .next()
                        .and_then(|value| value.parse().ok())
                        .expect("--samples needs an integer");
                }
                _ => {}
            }
        }
        assert!(
            args.samples > 0 && !args.rows.is_empty() && !args.rows.contains(&0),
            "--rows and --samples must be positive"
        );
        args
    }

    fn request(trace: bool) -> RecallRequest {
        RecallRequest {
            cue_text: CUE.into(),
            subject_name: String::new(),
            max_results: MAX_RESULTS,
            confidence_threshold: 0.0,
            session_filter: Some(vec![u64::from(brain_core::SessionId::DEFAULT)]),
            age_bound_unix_nanos: None,
            as_of_record_time_unix_nanos: None,
            kind_filter: None,
            salience_floor: 0.0,
            include_edges: false,
            include_graph: false,
            include_text: true,
            request_id: None,
            txn_id: None,
            trace,
            act_as: None,
            scope: Default::default(),
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
        }
    }

    /// A `key=value` count the lexical lane reported in a traced RECALL.
    fn lexical_count(trace: Option<&brain_protocol::ops::memory::RecallTrace>, key: &str) -> u64 {
        trace
            .and_then(|trace| {
                trace
                    .retrievers
                    .iter()
                    .find(|lane| lane.name == brain_protocol::RetrieverNameWire::Lexical)
            })
            .and_then(|lane| {
                lane.status_detail
                    .split_whitespace()
                    .find_map(|pair| pair.strip_prefix(key)?.strip_prefix('=')?.parse().ok())
            })
            .unwrap_or(0)
    }

    /// What one arm does to the space and the embedder.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        /// Lexical lane only; no write between RECALLs.
        LexicalWarm,
        /// Lexical lane only; the first RECALL after a committed write.
        LexicalCold,
        /// Lexical and semantic lanes.
        Hybrid,
    }

    impl Mode {
        fn name(self) -> &'static str {
            match self {
                Self::LexicalWarm => "lexical-warm",
                Self::LexicalCold => "lexical-cold",
                Self::Hybrid => "hybrid",
            }
        }
    }

    fn context(available: bool) -> (tempfile::TempDir, brain_ops::test_support::KeyedOpsFixture) {
        let root = tempfile::tempdir().unwrap();
        let fixture =
            keyed_ops_context_for_tests(Arc::new(BenchEmbedder { available }), root.path());
        (root, fixture)
    }

    fn caller(space: &SeededSpace) -> RequestCaller {
        RequestCaller::from_scope(
            space.identity().space(),
            [0; 16],
            [1; 16],
            "exact-recall-bench".into(),
            u32::MAX,
        )
    }

    fn recall_once(
        fixture: &brain_ops::test_support::KeyedOpsFixture,
        caller: &RequestCaller,
        reader: &brain_planner::executor::ResidentSpaceRead,
        trace: bool,
    ) -> Result<brain_protocol::ops::memory::RecallResponseFrame, brain_ops::OpError> {
        let prepared = futures_lite::future::block_on(ResidentRecall::prepare(
            request(trace),
            caller,
            &fixture.ctx,
        ))?;
        prepared.execute(
            reader,
            QueryDeadline::new(Instant::now() + DEADLINE, Arc::default()),
            None,
            recall_keys,
        )
    }

    /// One arm: RECALL against `space` once untimed, then `samples` timed times, each answer
    /// asserted non-empty, then one traced RECALL for the lane work. A cold arm commits one
    /// new ENCODE before every RECALL, timed or not. Prints one report line.
    fn run_arm(mode: Mode, space: &SeededSpace, samples: usize) {
        let (_root, fixture) = context(mode == Mode::Hybrid);
        let caller = caller(space);
        let operation = space.acquire();
        let reader = space.read();
        let recall = |trace: bool| {
            if mode == Mode::LexicalCold {
                space.commit_encode(&operation);
            }
            let response = recall_once(&fixture, &caller, &reader, trace).unwrap();
            assert!(
                !response.memories.is_empty(),
                "{} at {} rows returned no hits",
                mode.name(),
                space.rows()
            );
            response
        };

        recall(false);
        let rss_seed_kb = Memory::rss_kb();
        let peak_reset = Memory::reset_peak();
        let mut times = Vec::with_capacity(samples);
        let mut tally = SyscallTally::default();
        for _ in 0..samples {
            if mode == Mode::LexicalCold {
                space.commit_encode(&operation);
            }
            let io_before = ThreadIo::read();
            let started = Instant::now();
            let response = recall_once(&fixture, &caller, &reader, false).unwrap();
            times.push(started.elapsed());
            tally.add(io_before, ThreadIo::read());
            assert!(
                !response.memories.is_empty(),
                "{} at {} rows returned no hits",
                mode.name(),
                space.rows()
            );
        }
        let rss_kb = Memory::rss_kb();
        let peak_kb = peak_reset.then(Memory::peak_kb).flatten();
        let traced = recall(true);
        let lanes = TracedLanes::from_trace(traced.trace.as_deref());
        if mode == Mode::LexicalCold {
            let trace = traced.trace.as_deref();
            assert_eq!(
                lexical_count(trace, "source_rows"),
                0,
                "lexical-cold at {} rows read source rows: RECALL rebuilt postings",
                space.rows()
            );
            assert!(
                lexical_count(trace, "posting_entries") > 0,
                "lexical-cold at {} rows visited no posting entries",
                space.rows()
            );
        }
        let report = ArmReport {
            arm: mode.name(),
            rows: space.rows(),
            cue_rows: space.cue_rows(),
            text_bytes: space.text_bytes(),
            latencies: Latencies::new(times),
            tally,
            rss_seed_kb,
            rss_kb,
            peak_kb,
            lanes,
        };
        println!("{report}");
    }

    /// A vectored RECALL on a space above the scan ceiling must be refused with
    /// `OpError::RecallQuota`; prints one `result=refused` line.
    fn run_refused(space: &SeededSpace) {
        let (_root, fixture) = context(true);
        let caller = caller(space);
        let reader = space.read();
        let outcome = recall_once(&fixture, &caller, &reader, false);
        match outcome {
            Err(brain_ops::OpError::RecallQuota(cause)) => println!(
                "rows={} arm=hybrid-refused result=refused error=RecallQuota cause=\"{cause}\"",
                space.rows()
            ),
            Err(other) => panic!(
                "hybrid at {} rows failed with {other}, expected RecallQuota",
                space.rows()
            ),
            Ok(_) => panic!(
                "hybrid at {} rows was answered, expected RecallQuota",
                space.rows()
            ),
        }
    }

    pub fn run() {
        let args = parse_args();
        for rows in args.rows {
            let lexical = SeededSpace::build(rows, false);
            run_arm(Mode::LexicalWarm, &lexical, args.samples);
            run_arm(Mode::LexicalCold, &lexical, args.samples.min(COLD_SAMPLES));
            if rows > SCAN_ROWS {
                run_refused(&lexical);
            }
            drop(lexical);
            if rows <= SCAN_ROWS {
                let hybrid = SeededSpace::build(rows, true);
                run_arm(Mode::Hybrid, &hybrid, args.samples);
            }
        }
    }
}
