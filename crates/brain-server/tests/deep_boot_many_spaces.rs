//! Boot of a shard that holds many spaces, against one that holds a single
//! space: what a reboot keeps, what it costs, and how much of the held data
//! it touches.
//!
//! Guarantees this file proves, for 25 spaces in 5 namespaces holding one
//! memory each:
//!
//! - **readable** — after a stop and a reboot every space answers its own
//!   one memory on MEMORY_LIST, SPACE_STATE, SPACE_LIST and RECALL, and none
//!   answers a memory of another space.
//! - **bounded** — the reboot completes within a fixed wall-clock budget.
//! - **eager visit** — boot recovery visits every active space generation of
//!   every namespace the shard holds: the `shard ready` event counts one
//!   lexical readiness per created space. This pins today's behaviour. Open
//!   question (CLAUDE.md rule 10, "startup stays bounded as data grows;
//!   incremental and lazy where correctness allows"): whether boot should
//!   leave a space that needs no WAL replay unopened until its first request.
//! - **ratio** (ignored, perf: measure first) — the 25-space shard's
//!   `init_ms` stays within a stated multiple of the 1-space shard's.
//!
//! The in-process harness boots shards, not the binary, so it never logs
//! `brain-server ready` and its `boot_ms`. The per-shard `shard ready` event
//! (`init_ms`, `lexical_memory_ready`, `lexical_empty_generations`) is the
//! boot measure here; it covers WAL recovery, the namespace sweep and lexical
//! recovery, which is where per-space boot work happens.
//!
//! A process-wide tracing layer records every `shard ready` event, so the
//! tests in this file take one lock and boot one shard at a time.

#![cfg(target_os = "linux")]

use brain_server::config;

mod support_derived;
mod support_harness;

/// The deployment, the wire requests and the boot report every test shares.
mod fixture {
    use std::path::Path;
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    use brain_protocol::ops::space_state::{Count, Known};
    use brain_protocol::{
        EncodeRequest, MemoryListDirWire, MemoryListRequest, MemoryListSortWire, RecallRequest,
        RequestBody, ResponseBody, SpaceListRequest, SpaceStateRequest,
    };
    use tracing::field::{Field, Visit};
    use tracing_subscriber::layer::{Context, SubscriberExt};
    use tracing_subscriber::Layer;

    pub use crate::support_derived::{Client, Space};
    pub use crate::support_harness::Server;
    use crate::support_harness::{
        start_with_real_keystore_with_dispatcher_drain_disabled, KeywordDispatcher,
    };

    pub const NAMESPACES: [&str; 5] = [
        "deep-boot-ns-0",
        "deep-boot-ns-1",
        "deep-boot-ns-2",
        "deep-boot-ns-3",
        "deep-boot-ns-4",
    ];
    pub const SPACE_NAMES: [&str; 5] = ["s0", "s1", "s2", "s3", "s4"];
    pub const SOLO: Space = Space::new("deep-boot-solo", "s0");

    pub const SUBJECT: &str = "boot-user";
    pub const CUE: &str = "cobalt";
    const KEYWORDS: &[(&str, usize)] = &[("cobalt", 0)];
    const MODEL: [u8; 16] = [0xb0; 16];

    /// A reboot of a one-shard deployment holding 25 spaces with one memory
    /// each: WAL recovery, the namespace sweep, lexical recovery and the
    /// listeners, with wide margin for a loaded CI machine.
    pub const REBOOT_BUDGET: Duration = Duration::from_secs(30);
    /// How long a read after a reboot may take to see a memory the shard
    /// acknowledged before it stopped.
    const READ_DEADLINE: Duration = Duration::from_secs(20);

    /// The 25 spaces, five per namespace.
    pub fn many() -> Vec<Space> {
        NAMESPACES
            .iter()
            .flat_map(|&ns| SPACE_NAMES.iter().map(move |&name| Space::new(ns, name)))
            .collect()
    }

    /// The text of the one memory `space` holds; names its own space.
    pub fn text_of(space: Space) -> String {
        format!("cobalt boot note of {}/{}", space.namespace, space.name)
    }

    // -----------------------------------------------------------------------
    // The `shard ready` event
    // -----------------------------------------------------------------------

    /// The fields of one `shard ready` event this file reads.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct ShardReady {
        pub init_ms: u64,
        pub lexical_memory_ready: u64,
        pub lexical_empty_generations: u64,
        pub wal_replayed: u64,
    }

    impl ShardReady {
        /// Space generations lexical recovery visited at boot: each is ready
        /// or deferred because it has never held a lexical row.
        pub fn generations_visited(&self) -> u64 {
            self.lexical_memory_ready + self.lexical_empty_generations
        }
    }

    #[derive(Default)]
    struct ReadyVisitor {
        is_ready: bool,
        ready: ShardReady,
    }

    impl Visit for ReadyVisitor {
        fn record_u64(&mut self, field: &Field, value: u64) {
            match field.name() {
                "init_ms" => self.ready.init_ms = value,
                "lexical_memory_ready" => self.ready.lexical_memory_ready = value,
                "lexical_empty_generations" => self.ready.lexical_empty_generations = value,
                "wal_replayed" => self.ready.wal_replayed = value,
                _ => {}
            }
        }

        fn record_i64(&mut self, field: &Field, value: i64) {
            if let Ok(value) = u64::try_from(value) {
                self.record_u64(field, value);
            }
        }

        fn record_str(&mut self, field: &Field, value: &str) {
            if field.name() == "message" && value == "shard ready" {
                self.is_ready = true;
            }
        }

        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" && format!("{value:?}") == "shard ready" {
                self.is_ready = true;
            }
        }
    }

    /// Records every `shard ready` event of the process.
    struct ReadyLayer;

    impl<S: tracing::Subscriber> Layer<S> for ReadyLayer {
        fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
            if *event.metadata().level() != tracing::Level::INFO {
                return;
            }
            let mut visitor = ReadyVisitor::default();
            event.record(&mut visitor);
            if visitor.is_ready {
                readies().lock().expect("ready log").push(visitor.ready);
            }
        }
    }

    fn readies() -> &'static Mutex<Vec<ShardReady>> {
        static READIES: OnceLock<Mutex<Vec<ShardReady>>> = OnceLock::new();
        READIES.get_or_init(|| Mutex::new(Vec::new()))
    }

    fn install_ready_layer() {
        static INSTALL: std::sync::Once = std::sync::Once::new();
        INSTALL.call_once(|| {
            let subscriber = tracing_subscriber::registry().with(ReadyLayer);
            tracing::subscriber::set_global_default(subscriber)
                .expect("this test binary owns the tracing subscriber");
        });
    }

    /// Budget one open namespace store per namespace this file writes and a
    /// resident slot per space, whatever this machine's memory measures: a
    /// smaller budget answers a request for a sixth namespace Overloaded,
    /// which is backpressure and not what these tests prove.
    fn install_bounds() {
        use brain_core::bounds::{install, space_registry_bounds, MachineBounds};

        static INSTALL: std::sync::Once = std::sync::Once::new();
        INSTALL.call_once(|| {
            let defaults = MachineBounds::default();
            let slot = space_registry_bounds(&defaults, defaults.requests_per_shard);
            let namespaces = NAMESPACES.len() + 1;
            let spaces = (NAMESPACES.len() * SPACE_NAMES.len() + 1) as u64;
            let bounds = MachineBounds {
                open_namespace_stores_per_shard: defaults
                    .open_namespace_stores_per_shard
                    .max(namespaces),
                space_records_cache_share_bytes: defaults
                    .space_records_cache_share_bytes
                    .max(spaces * slot.slot_charge_bytes()),
                ..defaults
            };
            assert!(
                install(bounds),
                "install bounds before the first shard starts"
            );
        });
    }

    /// One boot at a time: the ready log is process-wide.
    pub async fn exclusive() -> tokio::sync::MutexGuard<'static, ()> {
        static BOOTS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
        BOOTS.lock().await
    }

    /// One shard on real key material over `data_dir`, embedding every
    /// `cobalt` text on one axis, with the extractor's queues undrained; its
    /// `shard ready` event and the wall time the boot took.
    pub async fn boot(data_dir: &Path) -> (Server, ShardReady, Duration) {
        install_ready_layer();
        install_bounds();
        readies().lock().expect("ready log").clear();
        let started = Instant::now();
        let server = start_with_real_keystore_with_dispatcher_drain_disabled(
            data_dir,
            KeywordDispatcher::new(KEYWORDS, MODEL),
        )
        .await;
        let elapsed = started.elapsed();
        let deadline = Instant::now() + READ_DEADLINE;
        let ready = loop {
            if let Some(ready) = readies().lock().expect("ready log").first().copied() {
                break ready;
            }
            assert!(
                Instant::now() < deadline,
                "the shard never logged `shard ready`"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        assert_eq!(
            readies().lock().expect("ready log").len(),
            1,
            "a one-shard boot logs `shard ready` once"
        );
        (server, ready, elapsed)
    }

    pub async fn connect(server: &Server, spaces: &[Space]) -> Client {
        let mut namespaces: Vec<&str> = spaces.iter().map(|space| space.namespace).collect();
        namespaces.sort_unstable();
        namespaces.dedup();
        Client::connect(server, &namespaces).await
    }

    /// Create every space and write its one memory; wait until each is
    /// embedded. The memory ids, in `spaces` order.
    pub async fn seed(client: &mut Client, spaces: &[Space]) -> Vec<u128> {
        let mut ids = Vec::with_capacity(spaces.len());
        for &space in spaces {
            client.create_space(space, SUBJECT).await;
            let request = RequestBody::Encode(EncodeRequest {
                text: text_of(space).into(),
                session_id: 0,
                txn_id: None,
                source_context: None,
                act_as: space.act_as(SUBJECT),
                wait: brain_protocol::WaitMode::Ack,
                allow_duplicates: false,
            });
            match client.call_admitted(request).await {
                (_, ResponseBody::Encode(encoded)) => ids.push(encoded.memory_id),
                (opcode, body) => panic!("ENCODE into {space:?}: opcode={opcode:#06x} {body:?}"),
            }
        }
        for &space in spaces {
            client.wait_embedded(space, SUBJECT).await;
        }
        ids
    }

    // -----------------------------------------------------------------------
    // Read-backs
    // -----------------------------------------------------------------------

    /// The space's active memories, sorted; every listed row carries the
    /// space's own id.
    pub async fn listed_memories(client: &mut Client, space: Space) -> Vec<u128> {
        let request = RequestBody::MemoryList(MemoryListRequest {
            sort: MemoryListSortWire::Created,
            dir: MemoryListDirWire::Asc,
            limit: 100,
            cursor: Vec::new(),
            kinds: Vec::new(),
            q: None,
            state: Default::default(),
            pipeline: None,
            speaker: None,
            entity: None,
            session: None,
            ids: Vec::new(),
            ingested_from: None,
            ingested_to: None,
            act_as: space.act_as(SUBJECT),
        });
        match client.call(request).await {
            (_, ResponseBody::MemoryList(page)) => {
                assert!(page.next_cursor.is_empty(), "one page lists {space:?}");
                assert!(
                    page.items.iter().all(|item| item.space_id == space.id()),
                    "MEMORY_LIST of {space:?} listed a row of another space: {:?}",
                    page.items
                );
                let mut ids: Vec<u128> = page.items.iter().map(|item| item.memory_id).collect();
                ids.sort_unstable();
                ids
            }
            (opcode, body) => panic!("MEMORY_LIST {space:?}: opcode={opcode:#06x} {body:?}"),
        }
    }

    /// SPACE_STATE's exact memory count, waiting out a statistics rebuild
    /// after a reopen.
    pub async fn counted_memories(client: &mut Client, space: Space) -> u64 {
        let deadline = Instant::now() + READ_DEADLINE;
        loop {
            let request = RequestBody::SpaceState(SpaceStateRequest {
                act_as: space.act_as(SUBJECT),
            });
            let state = match client.call(request).await {
                (_, ResponseBody::SpaceState(state)) => state,
                (opcode, body) => panic!("SPACE_STATE {space:?}: opcode={opcode:#06x} {body:?}"),
            };
            if let Known::Exact { value } = state.counts {
                if let Count::Exact { value: memories } = value.memories {
                    return memories;
                }
            }
            assert!(
                Instant::now() < deadline,
                "SPACE_STATE of {space:?} never became exact: {state:?}"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// SPACE_LIST of `scope`'s namespace: `(space name, memory_count)`, by
    /// name.
    pub async fn listed_spaces(client: &mut Client, scope: Space) -> Vec<(String, u64)> {
        let request = RequestBody::SpaceList(SpaceListRequest {
            limit: 1000,
            cursor: Vec::new(),
            spaces: Vec::new(),
            act_as: scope.act_as(SUBJECT),
        });
        match client.call(request).await {
            (_, ResponseBody::SpaceList(page)) => {
                assert!(page.next_cursor.is_empty(), "one page lists {scope:?}");
                let mut rows: Vec<(String, u64)> = page
                    .spaces
                    .into_iter()
                    .map(|view| (view.space, view.memory_count))
                    .collect();
                rows.sort();
                rows
            }
            (opcode, body) => panic!("SPACE_LIST {scope:?}: opcode={opcode:#06x} {body:?}"),
        }
    }

    /// The memories a `cobalt` recall in `space` returns, sorted.
    async fn recall_once(client: &mut Client, space: Space) -> Vec<u128> {
        let request = RequestBody::Recall(RecallRequest {
            scope: Default::default(),
            trace: false,
            cue_text: CUE.into(),
            subject_name: String::new(),
            max_results: 50,
            confidence_threshold: 0.0,
            session_filter: None,
            age_bound_unix_nanos: None,
            as_of_record_time_unix_nanos: None,
            kinds: Vec::new(),
            speaker: None,
            entity: None,
            state: brain_protocol::ops::memory::MemoryListStateWire::Current,
            salience_floor: 0.0,
            include_edges: false,
            include_graph: false,
            include_text: false,
            txn_id: None,
            act_as: space.act_as(SUBJECT),
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
            event_operator: None,
            time_window: None,
        });
        match client.call(request).await {
            (_, ResponseBody::Recall(answer)) => {
                let mut ids: Vec<u128> = answer
                    .memories
                    .iter()
                    .map(|memory| memory.memory_id)
                    .collect();
                ids.sort_unstable();
                ids.dedup();
                ids
            }
            (opcode, body) => panic!("RECALL in {space:?}: opcode={opcode:#06x} {body:?}"),
        }
    }

    /// A `cobalt` recall in `space` once it returns anything, or the last
    /// (empty) answer at the deadline.
    pub async fn recalled(client: &mut Client, space: Space) -> Vec<u128> {
        let deadline = Instant::now() + READ_DEADLINE;
        loop {
            let ids = recall_once(client, space).await;
            if !ids.is_empty() || Instant::now() >= deadline {
                return ids;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// Every read surface of every space answers exactly its own memory.
    pub async fn assert_each_space_holds_its_memory(
        client: &mut Client,
        spaces: &[Space],
        ids: &[u128],
        when: &str,
    ) {
        for (&space, &id) in spaces.iter().zip(ids) {
            assert_eq!(
                listed_memories(client, space).await,
                vec![id],
                "{when}: MEMORY_LIST of {space:?}"
            );
            assert_eq!(
                counted_memories(client, space).await,
                1,
                "{when}: SPACE_STATE of {space:?}"
            );
            assert_eq!(
                recalled(client, space).await,
                vec![id],
                "{when}: RECALL `{CUE}` in {space:?} returns its own memory and no other"
            );
        }
        let mut namespaces: Vec<&str> = spaces.iter().map(|space| space.namespace).collect();
        namespaces.dedup();
        for namespace in namespaces {
            let expected: Vec<(String, u64)> = spaces
                .iter()
                .filter(|space| space.namespace == namespace)
                .map(|space| (space.name.to_owned(), 1))
                .collect();
            let scope = *spaces
                .iter()
                .find(|space| space.namespace == namespace)
                .expect("the namespace has a space");
            assert_eq!(
                listed_spaces(client, scope).await,
                expected,
                "{when}: SPACE_LIST of {namespace} lists each of its spaces with one memory"
            );
        }
    }

    /// Seed `spaces` on a fresh deployment, stop it, and reboot it: the
    /// rebooted server, its `shard ready` event, its boot wall time and the
    /// memory ids in `spaces` order.
    pub async fn seeded_reboot(
        data_dir: &Path,
        spaces: &[Space],
    ) -> (Server, ShardReady, Duration, Vec<u128>) {
        let (server, _, _) = boot(data_dir).await;
        let mut client = connect(&server, spaces).await;
        let ids = seed(&mut client, spaces).await;
        assert_each_space_holds_its_memory(&mut client, spaces, &ids, "before the reboot").await;
        drop(client);
        server.stop().await;
        let (server, ready, elapsed) = boot(data_dir).await;
        (server, ready, elapsed, ids)
    }
}

use fixture::*;

/// What a reboot of a shard holding 25 spaces keeps, and what it costs.
mod reboot {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn every_space_of_five_namespaces_answers_its_memory_after_a_reboot() {
        let _boot = exclusive().await;
        let data_dir = tempfile::tempdir().expect("isolated data directory");
        let spaces = many();
        assert_eq!(spaces.len(), 25);
        let (server, ready, elapsed, ids) = seeded_reboot(data_dir.path(), &spaces).await;
        eprintln!("25-space reboot: wall {elapsed:?}, {ready:?}");

        assert!(
            elapsed < REBOOT_BUDGET,
            "a reboot holding 25 spaces took {elapsed:?}, over {REBOOT_BUDGET:?}: {ready:?}"
        );
        let mut client = connect(&server, &spaces).await;
        assert_each_space_holds_its_memory(&mut client, &spaces, &ids, "after the reboot").await;
        drop(client);
        server.stop().await;
    }

    /// Pins today's eager boot: lexical recovery visits every active space
    /// generation of every namespace before the shard reports ready. Open
    /// question: whether a space that needs no WAL replay should stay
    /// unopened until its first request (rule 10, bounded startup).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn boot_visits_every_held_space_generation_before_ready() {
        let _boot = exclusive().await;
        let solo_dir = tempfile::tempdir().expect("isolated data directory");
        let (solo, solo_ready, _, _) = seeded_reboot(solo_dir.path(), &[SOLO]).await;
        solo.stop().await;

        let many_dir = tempfile::tempdir().expect("isolated data directory");
        let (many_server, many_ready, _, _) = seeded_reboot(many_dir.path(), &many()).await;
        many_server.stop().await;
        eprintln!("1-space boot: {solo_ready:?}\n25-space boot: {many_ready:?}");

        assert!(
            solo_ready.generations_visited() >= 1,
            "the 1-space boot visits its one space: {solo_ready:?}"
        );
        assert!(
            many_ready.generations_visited() >= 25,
            "the 25-space boot visits every created space: {many_ready:?}"
        );
        assert!(
            many_ready.generations_visited() >= solo_ready.generations_visited() + 24,
            "boot visits grow by one per held space: 1 space {solo_ready:?}, 25 spaces \
             {many_ready:?}"
        );
    }

    /// The 25-space shard's `init_ms` within `RATIO` times the 1-space
    /// shard's, plus `SLACK_MS` so a single-digit 1-space boot does not turn
    /// scheduling noise into a failure.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    #[ignore = "perf: measure first"]
    async fn a_reboot_holding_25_spaces_costs_at_most_a_small_multiple_of_one() {
        const RATIO: u64 = 3;
        const SLACK_MS: u64 = 250;
        let _boot = exclusive().await;
        let solo_dir = tempfile::tempdir().expect("isolated data directory");
        let (solo, solo_ready, solo_wall, _) = seeded_reboot(solo_dir.path(), &[SOLO]).await;
        solo.stop().await;

        let many_dir = tempfile::tempdir().expect("isolated data directory");
        let (many_server, many_ready, many_wall, _) = seeded_reboot(many_dir.path(), &many()).await;
        many_server.stop().await;
        eprintln!(
            "boot cost: 1 space init_ms={} wall={solo_wall:?}; 25 spaces init_ms={} \
             wall={many_wall:?}; ratio {:.2}",
            solo_ready.init_ms,
            many_ready.init_ms,
            many_ready.init_ms as f64 / solo_ready.init_ms.max(1) as f64
        );

        assert!(
            many_ready.init_ms <= RATIO * solo_ready.init_ms + SLACK_MS,
            "25 spaces boot in {} ms, over {RATIO}x the 1-space {} ms + {SLACK_MS} ms",
            many_ready.init_ms,
            solo_ready.init_ms
        );
    }
}
