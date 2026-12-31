//! Exact-space RECALL on the production resident path over a seeded generation.
//!
//! Every arm runs at each row count. The lexical and hybrid arms run twice:
//! with the cue term in 4% of rows and in 50% of rows.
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
    use brain_ops::test_support::{
        keyed_ops_context_for_tests, lexical_dirs_for_tests, reindex_memory_lexical_for_tests,
    };
    use brain_ops::RequestCaller;
    use brain_planner::executor::QueryDeadline;
    use brain_protocol::ops::memory::{RecallRequest, RecallResponseFrame, RecallTraceLane};
    use brain_protocol::RetrieverNameWire;

    use crate::fixture::{unit_vector, CueShare, SeededSpace, CUE, SUBJECT_NAME};
    use crate::probes::{ArmReport, Latencies, Memory, SyscallTally, ThreadIo, TracedLanes};

    const DEFAULT_ROWS: [u64; 3] = [1_000, 10_000, 100_000];
    const DEFAULT_SAMPLES: usize = 30;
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
        let mut rows = None;
        let mut samples = None;
        let mut iter = std::env::args().skip(1);
        while let Some(flag) = iter.next() {
            match flag.as_str() {
                "--rows" => {
                    let value = iter.next().expect("--rows needs a comma-separated list");
                    rows = Some(
                        value
                            .split(',')
                            .map(|rows| rows.trim().parse().expect("--rows must be integers"))
                            .collect(),
                    );
                }
                "--samples" => {
                    samples = Some(
                        iter.next()
                            .expect("--samples needs an integer")
                            .parse()
                            .expect("--samples needs an integer"),
                    );
                }
                _ => {}
            }
        }
        let args = Args {
            rows: rows.unwrap_or_else(|| DEFAULT_ROWS.to_vec()),
            samples: samples.unwrap_or(DEFAULT_SAMPLES),
        };
        assert!(
            args.samples > 0 && !args.rows.is_empty() && !args.rows.contains(&0),
            "--rows and --samples must be positive"
        );
        args
    }

    fn request(mode: Mode, trace: bool) -> RecallRequest {
        RecallRequest {
            cue_text: if mode == Mode::Structured {
                format!("{CUE} interest")
            } else {
                CUE.into()
            },
            subject_name: if mode == Mode::Structured {
                SUBJECT_NAME.into()
            } else {
                String::new()
            },
            max_results: MAX_RESULTS,
            confidence_threshold: 0.0,
            session_filter: Some(vec![u64::from(brain_core::SessionId::NONE)]),
            age_bound_unix_nanos: None,
            as_of_record_time_unix_nanos: None,
            kinds: Vec::new(),
            speaker: None,
            entity: None,
            state: brain_protocol::ops::memory::MemoryListStateWire::Current,
            salience_floor: 0.0,
            include_edges: false,
            include_graph: false,
            include_text: true,
            txn_id: None,
            trace,
            act_as: None,
            scope: Default::default(),
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
            event_operator: None,
            time_window: None,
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
        /// Lexical and reverse-index lanes over declared facts.
        Structured,
    }

    impl Mode {
        /// The arm's label; the 50% share is suffixed `-half`.
        fn name(self, share: CueShare) -> &'static str {
            match (self, share) {
                (Self::LexicalWarm, CueShare::Sparse) => "lexical-warm",
                (Self::LexicalWarm, CueShare::Half) => "lexical-warm-half",
                (Self::LexicalCold, CueShare::Sparse) => "lexical-cold",
                (Self::LexicalCold, CueShare::Half) => "lexical-cold-half",
                (Self::Hybrid, CueShare::Sparse) => "hybrid",
                (Self::Hybrid, CueShare::Half) => "hybrid-half",
                (Self::Structured, _) => "structured",
            }
        }
    }

    /// An ops context whose lexical index reads `space`'s generation through
    /// the catalog that names its namespace, rebuilt from the generation's
    /// records so it covers every row committed so far, as a caught-up text
    /// indexer leaves it.
    fn context(
        available: bool,
        space: &SeededSpace,
    ) -> (tempfile::TempDir, brain_ops::test_support::KeyedOpsFixture) {
        let root = tempfile::tempdir().unwrap();
        let mut fixture =
            keyed_ops_context_for_tests(Arc::new(BenchEmbedder { available }), root.path());
        let dirs = lexical_dirs_for_tests(
            Arc::clone(space.catalog()),
            [(space.namespace(), Arc::clone(space.read_keys()))],
        );
        let retriever = reindex_memory_lexical_for_tests(dirs, &space.read(), space.read_keys());
        fixture.ctx = fixture.ctx.with_lexical_retriever(retriever);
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
        space: &SeededSpace,
        reader: &brain_planner::executor::ResidentSpaceRead,
        request: RecallRequest,
    ) -> Result<RecallResponseFrame, brain_ops::OpError> {
        let prepared =
            futures_lite::future::block_on(ResidentRecall::prepare(request, caller, &fixture.ctx))?;
        prepared
            .with_occurrence_names(space.read_keys().clone())
            .execute(
                reader,
                QueryDeadline::new(Instant::now() + DEADLINE, Arc::default()),
                None,
                space.payload_key_loader(),
            )
    }

    /// One arm: RECALL against `space` once untimed, then `samples` timed times, each answer
    /// asserted non-empty, then one traced RECALL for the lane work. A cold arm commits one
    /// new ENCODE before every RECALL, timed or not.
    fn run_arm(mode: Mode, space: &SeededSpace, samples: usize) {
        let (_root, fixture) = context(mode == Mode::Hybrid, space);
        let caller = caller(space);
        let operation = space.write();
        let reader = space.read();
        let recall = |trace: bool| {
            if mode == Mode::LexicalCold {
                space.commit_encode(&operation);
            }
            let response =
                recall_once(&fixture, &caller, space, &reader, request(mode, trace)).unwrap();
            assert!(
                !response.memories.is_empty(),
                "{} at {} rows returned no hits",
                mode.name(space.share()),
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
            let response =
                recall_once(&fixture, &caller, space, &reader, request(mode, false)).unwrap();
            times.push(started.elapsed());
            tally.add(io_before, ThreadIo::read());
            assert!(
                !response.memories.is_empty(),
                "{} at {} rows returned no hits",
                mode.name(space.share()),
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
            arm: mode.name(space.share()),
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
        if mode == Mode::Structured {
            report_reverse_sources(space, &traced);
        }
    }

    fn report_reverse_sources(space: &SeededSpace, frame: &RecallResponseFrame) {
        let trace = frame
            .trace
            .as_ref()
            .unwrap()
            .diagnostics
            .multihop
            .as_ref()
            .unwrap();
        let sources = trace
            .ranks
            .iter()
            .flat_map(|ranks| &ranks.rows)
            .filter(|rank| {
                rank.lane == Some(RecallTraceLane::ReverseIndex) && rank.raw_rank.is_some()
            })
            .map(|rank| rank.memory_id)
            .collect::<Vec<_>>();
        let returned = frame
            .memories
            .iter()
            .filter(|hit| {
                sources.contains(&hit.memory_id)
                    && hit
                        .contributing_retrievers
                        .contains(&RetrieverNameWire::Statement)
                    && !hit.claims.is_empty()
            })
            .count();
        assert!(
            returned > 0,
            "structured recall must return reverse-index evidence"
        );
        println!(
            "rows={} arm=structured reverse_rank_sample={} returned_sampled_witnesses={returned}",
            space.rows(),
            sources.len()
        );
    }

    pub fn run() {
        let args = parse_args();
        for rows in args.rows {
            for share in [CueShare::Sparse, CueShare::Half] {
                let lexical = SeededSpace::build(rows, false, share);
                run_arm(Mode::LexicalWarm, &lexical, args.samples);
                run_arm(Mode::LexicalCold, &lexical, args.samples.min(COLD_SAMPLES));
                drop(lexical);
                let hybrid = SeededSpace::build(rows, true, share);
                run_arm(Mode::Hybrid, &hybrid, args.samples);
                drop(hybrid);
            }
            let structured = SeededSpace::build_structured(rows);
            run_arm(Mode::Structured, &structured, args.samples);
        }
    }
}
