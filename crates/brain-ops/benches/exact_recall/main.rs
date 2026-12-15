//! Exact-space RECALL on the production resident path over a seeded generation.
//!
//! Flags: `--rows 1000,10000` (row counts) and `--samples N` (RECALLs per arm).
//! Use `--subject-recall` for the paired subject-lane benchmark (10,000 rows, 2,000 samples per arm by default).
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
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use brain_ops::handlers::recall::ResidentRecall;
    use brain_ops::subject_recall::{detect_subjects, SubjectRecallLimits};
    use brain_ops::test_support::keyed_ops_context_for_tests;
    use brain_ops::RequestCaller;
    use brain_planner::executor::QueryDeadline;
    use brain_protocol::ops::memory::RecallRequest;

    use crate::fixture::{
        recall_keys, subject_keys, unit_vector, SeededSpace, CUE, FILTER_SESSION, SUBJECT_NAME,
    };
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
        subject_recall: bool,
        rss_child: Option<bool>,
    }

    fn parse_args() -> Args {
        let mut rows = None;
        let mut samples = None;
        let mut subject_recall = false;
        let mut rss_child = None;
        let mut iter = std::env::args().skip(1);
        while let Some(flag) = iter.next() {
            match flag.as_str() {
                "--subject-recall" => subject_recall = true,
                "--subject-rss-enabled" => rss_child = Some(true),
                "--subject-rss-disabled" => rss_child = Some(false),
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
        let subject = subject_recall || rss_child.is_some();
        let args = Args {
            rows: rows.unwrap_or_else(|| {
                if subject {
                    vec![10_000]
                } else {
                    DEFAULT_ROWS.to_vec()
                }
            }),
            samples: samples.unwrap_or(if subject { 2_000 } else { DEFAULT_SAMPLES }),
            subject_recall,
            rss_child,
        };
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
        let operation = space.write();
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

    thread_local! {
        static ALLOCATED: Cell<Option<usize>> = const { Cell::new(None) };
    }

    struct BenchAllocator;

    #[global_allocator]
    static ALLOCATOR: BenchAllocator = BenchAllocator;

    impl BenchAllocator {
        fn record(bytes: usize) {
            ALLOCATED.with(|total| {
                if let Some(previous) = total.get() {
                    total.set(Some(previous + bytes));
                }
            });
        }
    }

    // SAFETY: all operations forward their pointer and layout contracts to System.
    unsafe impl GlobalAlloc for BenchAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            Self::record(layout.size());
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            Self::record(layout.size());
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            Self::record(size);
            unsafe { System.realloc(ptr, layout, size) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[derive(Clone, Copy)]
    enum SubjectArm {
        Disabled,
        Known,
        NoMatch,
        Session,
    }

    impl SubjectArm {
        const ALL: [Self; 4] = [Self::Disabled, Self::Known, Self::NoMatch, Self::Session];

        fn name(self) -> &'static str {
            match self {
                Self::Disabled => "disabled",
                Self::Known => "known",
                Self::NoMatch => "no-match",
                Self::Session => "session",
            }
        }

        fn limits(self) -> SubjectRecallLimits {
            if matches!(self, Self::Disabled) {
                SubjectRecallLimits::new(0, 32, 256, 64, 128).unwrap()
            } else {
                SubjectRecallLimits::default()
            }
        }

        fn cue(self) -> String {
            let name = if matches!(self, Self::NoMatch) {
                "Unknown"
            } else {
                SUBJECT_NAME
            };
            format!(
                "{CUE} from the available records please describe which activities appear across \
                 different conversations and identify any recurring ways people usually spend their \
                 time when talking together about hobbies they enjoy with {name}"
            )
        }
    }

    struct SubjectTrial {
        mode: SubjectArm,
        caller: RequestCaller,
        reader: brain_planner::executor::ResidentSpaceRead,
        lexical: Arc<brain_index::TantivyLexicalRetriever>,
        cue: String,
        keys: Arc<brain_metadata::InMemoryEntityKeys>,
        times: Vec<Duration>,
    }

    impl SubjectTrial {
        fn new(
            mode: SubjectArm,
            space: &SeededSpace,
            lexical: Arc<brain_index::TantivyLexicalRetriever>,
            samples: usize,
        ) -> Self {
            Self {
                mode,
                caller: caller(space),
                reader: space.read(),
                lexical,
                cue: mode.cue(),
                keys: Arc::new(subject_keys()),
                times: Vec::with_capacity(samples),
            }
        }

        fn recall(
            &self,
            fixture: &brain_ops::test_support::KeyedOpsFixture,
            trace: bool,
        ) -> brain_protocol::ops::memory::RecallResponseFrame {
            let request = RecallRequest {
                cue_text: self.cue.clone(),
                session_filter: matches!(self.mode, SubjectArm::Session)
                    .then(|| vec![FILTER_SESSION]),
                ..request(trace)
            };
            let deadline = QueryDeadline::new(Instant::now() + DEADLINE, Arc::default());
            futures_lite::future::block_on(ResidentRecall::prepare(
                request,
                &self.caller,
                &fixture.ctx,
            ))
            .unwrap()
            .with_statement_search(self.lexical.clone())
            .with_subject_recall(
                &self.reader,
                self.keys.clone(),
                self.mode.limits(),
                &deadline,
            )
            .unwrap()
            .execute(&self.reader, deadline, None, |_| Ok(subject_keys()))
            .unwrap()
        }

        fn detection_bytes(&self) -> usize {
            self.reader
                .with_scoped_snapshot(
                    brain_planner::executor::QueryExecutionError::Records,
                    |txn, scope| {
                        ALLOCATED.set(Some(0));
                        let result = detect_subjects(
                            txn,
                            scope,
                            self.keys.as_ref(),
                            "",
                            &self.cue,
                            self.mode.limits(),
                            &|| Ok(()),
                        );
                        let bytes = ALLOCATED.replace(None).expect("allocation counter enabled");
                        std::hint::black_box(result?);
                        Ok(bytes)
                    },
                )
                .unwrap()
        }

        fn report(self, fixture: &brain_ops::test_support::KeyedOpsFixture, rows: u64) {
            let trace = self
                .recall(fixture, true)
                .trace
                .expect("traced subject recall");
            let mut statements = trace
                .retrievers
                .iter()
                .filter(|lane| lane.name == brain_protocol::RetrieverNameWire::Statement);
            let lexical_hits = statements.next().map_or(0, |lane| lane.candidates.len());
            let subject_hits = statements.next().map_or(0, |lane| lane.candidates.len());
            let detection_bytes = self.detection_bytes();
            let latency = Latencies::new(self.times);
            println!("subject_recall rows={rows} arm={} samples={} p50_us={} p99_us={} lexical_hits={lexical_hits} subject_hits={subject_hits} cue_tokens={} detection_bytes={detection_bytes}",
                self.mode.name(), latency.len(), latency.p50_us(), latency.p99_us(),
                self.cue.split_whitespace().count());
        }
    }

    fn run_subject(rows: u64, samples: usize) {
        for flag in ["--subject-rss-disabled", "--subject-rss-enabled"] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([flag, "--rows", &rows.to_string()])
                .status()
                .unwrap();
            assert!(
                status.success(),
                "subject measurement child {flag} failed: {status}"
            );
        }

        let disabled = SeededSpace::build_subject(rows, false, false);
        let enabled = SeededSpace::build_subject(rows, true, false);
        let (_root, fixture) = context(false);
        let without_index = disabled.statement_search();
        let with_index = enabled.statement_search();
        let mut trials = SubjectArm::ALL.map(|mode| {
            let (space, lexical) = if matches!(mode, SubjectArm::Disabled) {
                (&disabled, &without_index)
            } else {
                (&enabled, &with_index)
            };
            SubjectTrial::new(mode, space, lexical.clone(), samples)
        });
        for trial in &trials {
            std::hint::black_box(trial.recall(&fixture, false));
        }
        for round in 0..samples {
            for step in 0..trials.len() {
                let trial = &mut trials[(round + step) % SubjectArm::ALL.len()];
                let start = Instant::now();
                let answer = trial.recall(&fixture, false);
                trial.times.push(start.elapsed());
                std::hint::black_box(answer);
            }
        }
        for trial in trials {
            trial.report(&fixture, rows);
        }
    }

    pub fn run() {
        let args = parse_args();
        for rows in args.rows {
            if let Some(enabled) = args.rss_child {
                SeededSpace::build_subject(rows, enabled, true);
                continue;
            }
            if args.subject_recall {
                run_subject(rows, args.samples);
                continue;
            }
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
