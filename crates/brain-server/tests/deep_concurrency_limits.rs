//! Concurrency, multi-shard routing and configured limits, read back after
//! every race and every limit.
//!
//! Each test drives a real-keystore shard (or a multi-shard harness) over the
//! wire through service principals, then reads the space back: MEMORY_LIST in
//! each lifecycle state, MEMORY_GET, SPACE_LIST's `memory_count` and, once the
//! server stops, the generation's memory rows and dedup fingerprints on disk.
//! The file proves:
//!
//! - **same_space_writes**: two identical writes at once mint one memory; a
//!   deduplicating write racing a FORGET of its match either binds before the
//!   forget or mints a fresh memory, and never leaves a fingerprint naming a
//!   forgotten row; a SUPERSEDE racing a FORGET of the same memory ends as one
//!   of the two serial orders, never with the replacement lost;
//! - **reads**: concurrent reads past a space's read capacity are answered or
//!   refused busy with a retry hint, never with another error, and leave the
//!   data as it was;
//! - **routing**: an unpinned restart adopts the recorded shard count, a
//!   pinned mismatch is refused without rewriting the record, and every space
//!   of every namespace is served from its own shard after a restart;
//! - **names**: space names that differ by whitespace or Unicode normalisation
//!   are distinct spaces, a name past the byte cap is refused rather than
//!   truncated, and namespace names are checked before they are interned;
//! - **lists**: a visit budget of one still pages every live memory exactly
//!   once and always makes progress;
//! - **frames**: a page whose rows would pass the frame cap is cut short
//!   within it with a cursor, never refused, and paging on from that cursor
//!   lists every memory exactly once.
//!
//! Each module runs alone: `cargo test -p brain-server --test
//! deep_concurrency_limits -- <module>::`.
//!
//! Linux-only because the shard runtime uses Glommio.

#![cfg(target_os = "linux")]

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;
use std::path::Path;

use brain_metadata::tables::fingerprint::FINGERPRINTS_TABLE;
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::MetadataDb;
use brain_protocol::error::MemoryLifecycleReason;
use brain_protocol::*;
use brain_server::config;
use redb::ReadableTable;

mod support_derived;
mod support_harness;

use support_derived::{active_records, Client, Space};

const SUBJECT: &str = "keeper";
const NAMESPACE: &str = "deep_limits";

// ---------------------------------------------------------------------------
// Requests and answers
// ---------------------------------------------------------------------------

fn encode_req(space: Space, text: &str) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: space.act_as(SUBJECT),
        wait: WaitMode::Ack,
        allow_duplicates: false,
    })
}

fn forget_req(space: Space, memory_id: u128, mode: ForgetMode) -> RequestBody {
    RequestBody::Forget(ForgetRequest {
        memory_id,
        mode,
        txn_id: None,
        act_as: space.act_as(SUBJECT),
    })
}

fn supersede_req(space: Space, memory_id: u128, text: &str) -> RequestBody {
    RequestBody::MemorySupersede(MemorySupersedeRequest {
        memory_id,
        text: text.into(),
        session_id: 0,
        source_context: None,
        act_as: space.act_as(SUBJECT),
    })
}

fn list_req(space: Space, state: MemoryListStateWire, limit: u32) -> MemoryListRequest {
    MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Asc,
        limit,
        cursor: Vec::new(),
        kinds: Vec::new(),
        q: None,
        state,
        pipeline: None,
        speaker: None,
        entity: None,
        session: None,
        ids: Vec::new(),
        ingested_from: None,
        ingested_to: None,
        act_as: space.act_as(SUBJECT),
    }
}

fn inspect_req(space: Space, memory_id: u128) -> RequestBody {
    RequestBody::MemoryInspect(MemoryInspectRequest {
        memory_id,
        section_limit: None,
        as_of: None,
        include: Vec::new(),
        act_as: space.act_as(SUBJECT),
        trace: false,
        limit: None,
        cursors: None,
    })
}

fn recall_req(space: Space, cue: &str) -> RequestBody {
    RequestBody::Recall(RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 20,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state: MemoryListStateWire::Current,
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
    })
}

fn expect_encode(body: ResponseBody) -> EncodeResponse {
    match body {
        ResponseBody::Encode(answer) => answer,
        other => panic!("ENCODE: {other:?}"),
    }
}

fn expect_forget(body: ResponseBody) -> ForgetResponse {
    match body {
        ResponseBody::Forget(answer) => answer,
        other => panic!("FORGET: {other:?}"),
    }
}

fn expect_error(body: ResponseBody) -> ErrorResponse {
    match body {
        ResponseBody::Error(error) => error,
        other => panic!("expected a refusal: {other:?}"),
    }
}

fn lifecycle_reason(error: &ErrorResponse) -> Option<MemoryLifecycleReason> {
    error
        .details
        .as_ref()
        .and_then(|details| details.lifecycle_reason)
}

/// `a` and `b` sent together, the first listed first: each frame is written
/// before either answer is read.
async fn race(
    a: &mut Client,
    ra: RequestBody,
    b: &mut Client,
    rb: RequestBody,
    a_first: bool,
) -> (ResponseBody, ResponseBody) {
    if a_first {
        let ((_, x), (_, y)) = tokio::join!(a.call_admitted(ra), b.call_admitted(rb));
        (x, y)
    } else {
        let ((_, y), (_, x)) = tokio::join!(b.call_admitted(rb), a.call_admitted(ra));
        (x, y)
    }
}

/// Every row MEMORY_LIST pages out of `space` in `state`.
async fn list_all(client: &mut Client, space: Space, state: MemoryListStateWire) -> Vec<u128> {
    let mut request = list_req(space, state, 100);
    let mut ids = Vec::new();
    for _ in 0..64 {
        let (_, response) = client
            .call_admitted(RequestBody::MemoryList(request.clone()))
            .await;
        let ResponseBody::MemoryList(page) = response else {
            panic!("MEMORY_LIST {state:?}: {response:?}");
        };
        ids.extend(page.items.iter().map(|item| item.memory_id));
        if page.next_cursor.is_empty() {
            let unique: BTreeSet<u128> = ids.iter().copied().collect();
            assert_eq!(unique.len(), ids.len(), "no row is listed twice: {ids:?}");
            return ids;
        }
        assert_ne!(page.next_cursor, request.cursor, "a cursor advances");
        request.cursor = page.next_cursor;
    }
    panic!("MEMORY_LIST {state:?} did not exhaust");
}

fn set(ids: impl IntoIterator<Item = u128>) -> BTreeSet<u128> {
    ids.into_iter().collect()
}

/// The space's `memory_count` as SPACE_LIST reports it.
async fn memory_count(client: &mut Client, space: Space) -> u64 {
    let (_, response) = client
        .call_admitted(RequestBody::SpaceList(SpaceListRequest {
            limit: 10,
            cursor: Vec::new(),
            spaces: vec![space.name.to_owned()],
            act_as: space.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::SpaceList(listed) = response else {
        panic!("SPACE_LIST: {response:?}");
    };
    assert_eq!(listed.spaces.len(), 1, "{listed:?}");
    listed.spaces[0].memory_count
}

async fn get(
    client: &mut Client,
    space: Space,
    memory_id: u128,
) -> Result<MemoryGetResponse, ErrorResponse> {
    let (_, response) = client
        .call_admitted(RequestBody::MemoryGet(MemoryGetRequest {
            memory_id,
            act_as: space.act_as(SUBJECT),
        }))
        .await;
    match response {
        ResponseBody::MemoryGet(row) => Ok(row),
        ResponseBody::Error(error) => Err(error),
        other => panic!("MEMORY_GET: {other:?}"),
    }
}

fn leak(name: String) -> &'static str {
    Box::leak(name.into_boxed_str())
}

// ---------------------------------------------------------------------------
// Disk reads of a stopped server
// ---------------------------------------------------------------------------

/// The memory rows and dedup fingerprints of a space's active generation.
struct Census {
    rows: BTreeMap<u128, MemoryMetadata>,
    fingerprints: Vec<u128>,
}

impl Census {
    fn read(data: &Path, space: Space) -> Self {
        let (_, records) = active_records(data, space, None);
        let db = MetadataDb::open(&records).expect("open stopped generation records");
        let txn = db.read_txn().expect("read generation records");
        let rows = txn
            .open_table(MEMORIES_TABLE)
            .expect("open memories")
            .iter()
            .expect("scan memories")
            .map(|entry| {
                let (_, row) = entry.expect("read memory row");
                let row = row.value();
                (row.memory_id().raw(), row)
            })
            .collect();
        let fingerprints = match txn.open_table(FINGERPRINTS_TABLE) {
            Ok(table) => table
                .iter()
                .expect("scan fingerprints")
                .map(|entry| entry.expect("read fingerprint").1.value().memory_id().raw())
                .collect(),
            Err(redb::TableError::TableDoesNotExist(_)) => Vec::new(),
            Err(error) => panic!("open fingerprints: {error}"),
        };
        Self { rows, fingerprints }
    }

    fn active(&self) -> BTreeSet<u128> {
        self.rows
            .iter()
            .filter(|(_, row)| row.is_active())
            .map(|(id, _)| *id)
            .collect()
    }

    /// Every fingerprint names a distinct active, current row with content,
    /// and they are exactly the fingerprints of `current`.
    fn assert_fingerprints_name(&self, current: &BTreeSet<u128>) {
        for memory in &self.fingerprints {
            let row = self
                .rows
                .get(memory)
                .unwrap_or_else(|| panic!("fingerprint names no row: {memory}"));
            assert!(
                row.is_active(),
                "fingerprint names a forgotten row: {memory}"
            );
            assert!(!row.is_hard_forgotten(), "{memory}");
            assert!(row.superseded_by().is_none(), "superseded row {memory}");
            assert!(row.content_hash.is_some(), "{memory}");
        }
        assert_eq!(
            set(self.fingerprints.iter().copied()),
            *current,
            "one fingerprint per current memory"
        );
        assert_eq!(self.fingerprints.len(), current.len(), "none twice");
    }
}

// ---------------------------------------------------------------------------
// same_space_writes — races between writes to one space
// ---------------------------------------------------------------------------

mod same_space_writes {
    use super::*;

    const SPACE: Space = Space::new(NAMESPACE, "races");
    const ROUNDS: usize = 4;

    struct Run {
        data: tempfile::TempDir,
        server: support_harness::Server,
        owner: Client,
        left: Client,
        right: Client,
    }

    impl Run {
        async fn start() -> Self {
            let data = tempfile::tempdir().expect("data dir");
            let server = support_harness::start_with_real_keystore(data.path()).await;
            let mut owner = Client::connect(&server, &[NAMESPACE]).await;
            owner.create_space(SPACE, SUBJECT).await;
            let left = Client::connect(&server, &[NAMESPACE]).await;
            let right = Client::connect(&server, &[NAMESPACE]).await;
            Self {
                data,
                server,
                owner,
                left,
                right,
            }
        }

        async fn encode(&mut self, text: &str) -> EncodeResponse {
            expect_encode(self.owner.call_admitted(encode_req(SPACE, text)).await.1)
        }

        /// Stop the server and read the generation back from disk.
        async fn stop(self) -> (tempfile::TempDir, Census) {
            let Self {
                data,
                server,
                owner,
                left,
                right,
            } = self;
            drop((owner, left, right));
            server.stop().await;
            let census = Census::read(data.path(), SPACE);
            (data, census)
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn two_identical_writes_at_once_mint_one_memory() {
        let mut run = Run::start().await;
        let mut minted = BTreeSet::new();
        for round in 0..10 {
            let text = format!("race {round}: the lighthouse keeper logs the evening tide");
            let (left, right) = race(
                &mut run.left,
                encode_req(SPACE, &text),
                &mut run.right,
                encode_req(SPACE, &text),
                round % 2 == 0,
            )
            .await;
            let (left, right) = (expect_encode(left), expect_encode(right));
            assert_eq!(
                left.memory_id, right.memory_id,
                "round {round}: both answers name one memory"
            );
            assert_eq!(
                [left.was_deduplicated, right.was_deduplicated]
                    .iter()
                    .filter(|dedup| **dedup)
                    .count(),
                1,
                "round {round}: exactly one answer is the dedup hit"
            );
            assert!(minted.insert(left.memory_id), "round {round} reused an id");
        }

        let current = list_all(&mut run.owner, SPACE, MemoryListStateWire::Current).await;
        assert_eq!(set(current), minted, "one listed row per text");
        assert_eq!(
            memory_count(&mut run.owner, SPACE).await,
            minted.len() as u64
        );

        let (_data, census) = run.stop().await;
        assert_eq!(census.rows.len(), minted.len(), "one stored row per text");
        assert_eq!(census.active(), minted);
        census.assert_fingerprints_name(&minted);
    }

    async fn dedup_write_racing_forget(mode: ForgetMode) {
        let mut run = Run::start().await;
        let mut survivors = BTreeSet::new();
        let mut forgotten = BTreeSet::new();
        for round in 0..ROUNDS {
            let text = format!("race {round}: the ferry to the island leaves at nine");
            let first = run.encode(&text).await;
            assert!(!first.was_deduplicated);
            let (written, forgot) = race(
                &mut run.left,
                encode_req(SPACE, &text),
                &mut run.right,
                forget_req(SPACE, first.memory_id, mode),
                round % 2 == 0,
            )
            .await;
            let forgot = expect_forget(forgot);
            assert_eq!(forgot.memory_id, first.memory_id);
            assert!(!forgot.was_already_forgotten, "round {round}");
            forgotten.insert(first.memory_id);

            // Bound before the forget, or written after it: never refused.
            let written = expect_encode(written);
            let live = if written.memory_id == first.memory_id {
                assert!(written.was_deduplicated, "round {round}: {written:?}");
                let fresh = run.encode(&text).await;
                assert!(!fresh.was_deduplicated, "round {round}: no current match");
                assert_ne!(fresh.memory_id, first.memory_id);
                fresh.memory_id
            } else {
                assert!(!written.was_deduplicated, "round {round}: {written:?}");
                written.memory_id
            };
            let again = run.encode(&text).await;
            assert!(again.was_deduplicated, "round {round}: {again:?}");
            assert_eq!(again.memory_id, live, "round {round}");
            survivors.insert(live);
        }

        let current = list_all(&mut run.owner, SPACE, MemoryListStateWire::Current).await;
        assert_eq!(set(current), survivors);
        assert_eq!(
            memory_count(&mut run.owner, SPACE).await,
            survivors.len() as u64
        );
        let listed_forgotten =
            set(list_all(&mut run.owner, SPACE, MemoryListStateWire::Forgotten).await);
        assert!(listed_forgotten.is_disjoint(&survivors));
        if mode == ForgetMode::Soft {
            assert_eq!(listed_forgotten, forgotten);
        }

        let (_data, census) = run.stop().await;
        assert_eq!(census.active(), survivors);
        census.assert_fingerprints_name(&survivors);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_dedup_write_racing_a_soft_forget_never_binds_a_forgotten_row() {
        dedup_write_racing_forget(ForgetMode::Soft).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_dedup_write_racing_a_hard_forget_never_binds_a_forgotten_row() {
        dedup_write_racing_forget(ForgetMode::Hard).await;
    }

    async fn supersede_racing_forget(mode: ForgetMode) {
        let mut run = Run::start().await;
        let mut replacements = BTreeSet::new();
        let mut originals = BTreeSet::new();
        for round in 0..ROUNDS {
            let original = run
                .encode(&format!("race {round}: the museum opens on Monday"))
                .await
                .memory_id;
            originals.insert(original);
            let (superseded, forgot) = race(
                &mut run.left,
                supersede_req(
                    SPACE,
                    original,
                    &format!("race {round}: the museum now opens on Tuesday"),
                ),
                &mut run.right,
                forget_req(SPACE, original, mode),
                round % 2 == 0,
            )
            .await;
            let forgot = expect_forget(forgot);
            assert_eq!(forgot.memory_id, original);
            assert!(!forgot.was_already_forgotten, "round {round}");
            match superseded {
                // Supersede, then forget: the replacement survives.
                ResponseBody::MemorySupersede(answer) => {
                    assert_eq!(answer.superseded_id, original);
                    let row = get(&mut run.owner, SPACE, answer.memory_id)
                        .await
                        .expect("the replacement is readable");
                    assert_eq!(row.supersedes, Some(original));
                    assert_eq!(row.memory.lifecycle, MemoryLifecycleWire::Current);
                    replacements.insert(answer.memory_id);
                }
                // Forget, then supersede: refused, nothing written.
                refused => {
                    let error = expect_error(refused);
                    assert_eq!(error.code, ErrorCodeWire::TransactionConflict, "{error:?}");
                    assert_eq!(
                        lifecycle_reason(&error),
                        Some(MemoryLifecycleReason::Forgotten),
                        "{error:?}"
                    );
                }
            }
            match get(&mut run.owner, SPACE, original).await {
                Ok(row) => assert!(
                    matches!(row.memory.lifecycle, MemoryLifecycleWire::Forgotten { .. }),
                    "round {round}: {:?}",
                    row.memory.lifecycle
                ),
                Err(error) => assert_eq!(mode, ForgetMode::Hard, "{error:?}"),
            }
        }

        let current = set(list_all(&mut run.owner, SPACE, MemoryListStateWire::Current).await);
        assert_eq!(
            current, replacements,
            "every replacement survives its forget"
        );
        assert_eq!(
            memory_count(&mut run.owner, SPACE).await,
            replacements.len() as u64
        );

        let (_data, census) = run.stop().await;
        assert_eq!(census.active(), replacements);
        for original in &originals {
            assert!(
                !census.rows[original].is_active(),
                "{original} is forgotten"
            );
        }
        for replacement in &replacements {
            let row = &census.rows[replacement];
            assert!(row.superseded_by().is_none());
            assert!(row
                .supersedes()
                .is_some_and(|of| originals.contains(&of.raw())));
        }
        // A replacement is written with duplicates allowed, so it is never
        // dedup-indexed, and every original's fingerprint left with its
        // forget: the space holds no fingerprint at all.
        census.assert_fingerprints_name(&BTreeSet::new());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_supersede_racing_a_soft_forget_ends_in_one_serial_order() {
        supersede_racing_forget(ForgetMode::Soft).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_supersede_racing_a_hard_forget_ends_in_one_serial_order() {
        supersede_racing_forget(ForgetMode::Hard).await;
    }
}

// ---------------------------------------------------------------------------
// reads — concurrent reads of one space
// ---------------------------------------------------------------------------

mod reads {
    use super::*;

    const SPACE: Space = Space::new(NAMESPACE, "readers");
    const CLIENTS: usize = 24;
    const MEMORIES: usize = 10;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn reads_past_the_read_capacity_are_answered_or_refused_busy_and_leave_data_intact() {
        let data = tempfile::tempdir().expect("data dir");
        let server = support_harness::start_with_real_keystore(data.path()).await;
        let mut owner = Client::connect(&server, &[NAMESPACE]).await;
        owner.create_space(SPACE, SUBJECT).await;
        let mut ids = Vec::new();
        for index in 0..MEMORIES {
            let text = format!("reader probe {index}: the archive holds ledger {index}");
            ids.push(
                expect_encode(owner.call_admitted(encode_req(SPACE, &text)).await.1).memory_id,
            );
        }
        let ids = std::sync::Arc::new(ids);

        let mut clients = Vec::new();
        for _ in 0..CLIENTS {
            clients.push(Client::connect(&server, &[NAMESPACE]).await);
        }
        let mut refused = 0;
        for round in 0..3 {
            let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(CLIENTS));
            let mut tasks = Vec::new();
            for (index, mut client) in clients.drain(..).enumerate() {
                let barrier = std::sync::Arc::clone(&barrier);
                let ids = std::sync::Arc::clone(&ids);
                tasks.push(tokio::spawn(async move {
                    let request = match (index + round) % 3 {
                        0 => inspect_req(SPACE, ids[index % ids.len()]),
                        1 => RequestBody::MemoryList(list_req(
                            SPACE,
                            MemoryListStateWire::Current,
                            100,
                        )),
                        _ => recall_req(SPACE, "archive ledger"),
                    };
                    barrier.wait().await;
                    let (_, body) = client
                        .call_within(request, NonZeroU32::new(30_000).unwrap())
                        .await;
                    (client, body)
                }));
            }
            for task in tasks {
                let (client, body) = task.await.expect("reader task");
                match body {
                    ResponseBody::MemoryInspect(_)
                    | ResponseBody::MemoryList(_)
                    | ResponseBody::Recall(_) => {}
                    ResponseBody::Error(error) => {
                        assert_eq!(error.code, ErrorCodeWire::Overloaded, "{error:?}");
                        assert!(error.retry_after_ms.is_some(), "{error:?}");
                        refused += 1;
                    }
                    other => panic!("unexpected read answer: {other:?}"),
                }
                clients.push(client);
            }
        }
        println!("{refused} of {} concurrent reads refused busy", 3 * CLIENTS);

        let current = list_all(&mut owner, SPACE, MemoryListStateWire::Current).await;
        assert_eq!(set(current), set(ids.iter().copied()));
        assert_eq!(memory_count(&mut owner, SPACE).await, MEMORIES as u64);
        for id in ids.iter() {
            let (_, body) = owner.call_admitted(inspect_req(SPACE, *id)).await;
            assert!(matches!(body, ResponseBody::MemoryInspect(_)), "{body:?}");
        }
        drop((owner, clients));
        server.stop().await;
        let census = Census::read(data.path(), SPACE);
        assert_eq!(census.active(), set(ids.iter().copied()));
        census.assert_fingerprints_name(&set(ids.iter().copied()));
    }
}

// ---------------------------------------------------------------------------
// routing — the recorded shard count and multi-shard restarts
// ---------------------------------------------------------------------------

mod routing {
    use super::*;
    use brain_server::network::routing::hash_namespace_to_shard;
    use brain_server::storage_layout::{admit_space_layout, SpaceLayoutError, LAYOUT_FILE};

    const SHARDS: usize = 4;

    /// The user id every key of [`start_real_shards`] carries; an all-zero
    /// user is the reserved knowledge-base subject.
    const USER: [u8; 16] = [0x11; 16];

    /// `n_shards` shards over `data` on the deployment's real key material,
    /// one keystore shared by every shard as the binary shares it. A shard on
    /// the fixture key sources publishes no space, so SPACE_CREATE needs this.
    async fn start_real_shards(data: &Path, n_shards: usize) -> support_harness::Server {
        use std::sync::Arc;

        use brain_protocol::connection::handshake::{AuthMethod, ServerCapabilities};
        use brain_server::admin::{AdminServer, AdminState};
        use brain_server::network::auth::AuthStore;
        use brain_server::network::connection::{
            ConnectionLimits, ConnectionListener, ConnectionMetrics, ShutdownSignal, Topology,
        };
        use brain_server::network::routing::RoutingTable;
        use brain_server::shard::{spawn_shard, ShardSpawnConfig};

        let keys = Arc::new(
            brain_server::shard::keys::open(
                &config::KeystoreConfig {
                    dir: Some(data.join("keystore")),
                    replica_dir: Some(data.join("destruction-log")),
                    signing_seed: None,
                },
                data,
                None,
            )
            .expect("the deployment's key material opens"),
        );
        let dispatcher = support_harness::stub_dispatcher();
        let mut handles = Vec::with_capacity(n_shards);
        let mut joiners = Vec::with_capacity(n_shards);
        for shard_id in 0..n_shards {
            let spawn = ShardSpawnConfig::new(data, dispatcher.clone())
                .with_key_sources(keys.clone())
                .with_generation_custody(Some(keys.clone()));
            let (handle, joiner) = spawn_shard(shard_id as u16, spawn).expect("spawn shard");
            handles.push(handle);
            joiners.push(Some(joiner));
        }
        let shards = Arc::new(handles.clone());
        let routing = Arc::new(arc_swap::ArcSwap::from_pointee(
            RoutingTable::new(n_shards as u16, std::collections::HashMap::new())
                .expect("routing table"),
        ));
        let request_metrics = Arc::new(brain_server::metrics::request::RequestMetrics::new());
        let auth_store =
            Arc::new(AuthStore::open(data.join("api_keys.redb")).expect("open auth store"));
        let default_space = *uuid::Uuid::now_v7().as_bytes();
        let token = auth_store
            .mint(
                [0u8; 16],
                USER,
                "test".to_owned(),
                default_space,
                brain_metadata::api_keys::bits::FULL,
                Vec::new(),
                0,
            )
            .expect("mint default key")
            .secret_bytes
            .to_vec();
        let topology = Topology {
            boot_nonce: brain_server::shard::BootNonce::from_clock(),
            connection_sequence: Arc::new(std::sync::atomic::AtomicU64::new(1)),
            shards: shards.clone(),
            routing,
            server_caps: Arc::new(ServerCapabilities::streaming_only(
                "brain-server/e2e",
                vec![AuthMethod::Token],
            )),
            request_metrics: request_metrics.clone(),
            auth_store: auth_store.clone(),
        };
        let connections = Arc::new(ConnectionMetrics::default());
        let (trigger, signal) = ShutdownSignal::channel();
        let bound = ConnectionListener::new(
            "127.0.0.1:0".parse().expect("loopback"),
            None,
            topology,
            connections.clone(),
            ConnectionLimits::default(),
            signal.clone(),
        )
        .bind()
        .expect("bind listener");
        let data_plane_addr = bound.local_addr();
        let listener_handle = tokio::spawn(async move { bound.serve().await });
        let admin_state = Arc::new(AdminState::new(
            shards,
            connections,
            Arc::new(config::Config::for_tests()),
            request_metrics,
            auth_store.clone(),
            Some(keys),
        ));
        let bound_admin = AdminServer::new(
            "127.0.0.1:0".parse().expect("loopback"),
            admin_state,
            signal,
        )
        .bind()
        .await
        .expect("bind admin");
        let admin_addr = bound_admin.local_addr();
        let admin_handle = tokio::spawn(async move { bound_admin.serve().await });
        support_harness::Server {
            data_plane_addr,
            admin_addr,
            trigger,
            listener_handle,
            admin_handle,
            handles,
            joiners,
            auth_store,
            token,
            default_space,
            _data_dir: None,
        }
    }

    /// Three namespace names that do not all route to one of `SHARDS` shards.
    fn spread_namespaces() -> [&'static str; 3] {
        let names: Vec<String> = (0..64).map(|index| format!("deep-route-{index}")).collect();
        let shard = |name: &str| hash_namespace_to_shard(name, SHARDS as u16);
        let first = names[0].clone();
        let other = names
            .iter()
            .find(|name| shard(name) != shard(&first))
            .expect("two names route apart")
            .clone();
        let third = names
            .iter()
            .find(|name| **name != first && **name != other)
            .expect("a third name")
            .clone();
        [leak(first), leak(other), leak(third)]
    }

    fn spaces_of(namespace: &'static str) -> [Space; 2] {
        [
            Space::new(namespace, "alpha"),
            Space::new(namespace, "beta"),
        ]
    }

    /// Every namespace the shard registry of shard `shard` has interned, out
    /// of `names`.
    fn interned_on(data: &Path, shard: usize, names: &[&str]) -> BTreeSet<String> {
        let db = MetadataDb::open(data.join(shard.to_string()).join("metadata.redb"))
            .expect("open shard registry");
        let txn = db.read_txn().expect("read shard registry");
        names
            .iter()
            .filter(|name| {
                brain_metadata::namespace::namespace_lookup_by_name(&txn, name)
                    .expect("lookup namespace")
                    .is_some()
            })
            .map(|name| (*name).to_owned())
            .collect()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_unpinned_restart_adopts_the_recorded_shard_count_and_a_pinned_mismatch_is_refused()
    {
        let data = tempfile::tempdir().expect("data dir");
        let first = admit_space_layout(data.path(), Some(SHARDS), || {
            panic!("a pinned count is not derived")
        })
        .expect("a fresh directory records the pinned count");
        assert_eq!(first.shard_count(), SHARDS);
        drop(first);
        let record = std::fs::read(data.path().join(LAYOUT_FILE)).expect("layout record");

        let space = Space::new("deep-layout", "kept");
        let server = start_real_shards(data.path(), SHARDS).await;
        let mut client = Client::connect(&server, &[space.namespace]).await;
        client.create_space(space, SUBJECT).await;
        let kept = expect_encode(
            client
                .call_admitted(encode_req(space, "the recorded layout keeps this memory"))
                .await
                .1,
        )
        .memory_id;
        drop(client);
        server.stop().await;

        let unpinned = admit_space_layout(data.path(), None, || SHARDS + 1)
            .expect("an unpinned boot admits the record");
        assert_eq!(
            unpinned.shard_count(),
            SHARDS,
            "an unpinned boot adopts the recorded count, not this machine's"
        );
        drop(unpinned);
        for pinned in [SHARDS - 1, SHARDS + 1] {
            match admit_space_layout(data.path(), Some(pinned), || panic!("pinned")) {
                Err(SpaceLayoutError::ShardCountMismatch {
                    configured,
                    recorded,
                }) => assert_eq!((configured, recorded), (pinned, SHARDS)),
                other => panic!("a pinned {pinned} against a recorded {SHARDS}: {other:?}"),
            }
        }
        let same = admit_space_layout(data.path(), Some(SHARDS), || panic!("pinned"))
            .expect("the recorded count pinned is admitted");
        assert_eq!(same.shard_count(), SHARDS);
        drop(same);
        assert_eq!(
            std::fs::read(data.path().join(LAYOUT_FILE)).expect("layout record"),
            record,
            "a refusal never rewrites the record"
        );

        let server = start_real_shards(data.path(), SHARDS).await;
        let mut client = Client::connect(&server, &[space.namespace]).await;
        assert_eq!(
            list_all(&mut client, space, MemoryListStateWire::Current).await,
            [kept],
            "the memory is reachable on the adopted layout"
        );
        drop(client);
        server.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn every_space_of_every_namespace_is_served_from_its_own_shard_after_a_restart() {
        let data = tempfile::tempdir().expect("data dir");
        let namespaces = spread_namespaces();
        let mut written: BTreeMap<(&str, &str), BTreeSet<u128>> = BTreeMap::new();
        let mut texts: BTreeMap<(&str, &str, u128), String> = BTreeMap::new();

        let server = start_real_shards(data.path(), SHARDS).await;
        let mut client = Client::connect(&server, &namespaces).await;
        for namespace in namespaces {
            for space in spaces_of(namespace) {
                client.create_space(space, SUBJECT).await;
                for index in 0..2 {
                    let text = format!("{namespace}/{} memory {index}", space.name);
                    let id = expect_encode(client.call_admitted(encode_req(space, &text)).await.1)
                        .memory_id;
                    assert!(
                        written
                            .entry((space.namespace, space.name))
                            .or_default()
                            .insert(id),
                        "ids never collide within {space:?}"
                    );
                    texts.insert((space.namespace, space.name, id), text);
                }
            }
        }
        // A memory id is scoped to its (namespace, space): spaces on
        // different shards may answer the same id, so the read-back below
        // checks each id against the text its own space wrote.
        let all: BTreeSet<u128> = written.values().flatten().copied().collect();
        drop(client);
        server.stop().await;

        for shard in 0..SHARDS {
            let expected: BTreeSet<String> = namespaces
                .iter()
                .filter(|name| usize::from(hash_namespace_to_shard(name, SHARDS as u16)) == shard)
                .map(|name| (*name).to_owned())
                .collect();
            assert_eq!(
                interned_on(data.path(), shard, &namespaces),
                expected,
                "shard {shard} holds exactly the namespaces routed to it"
            );
        }

        let server = start_real_shards(data.path(), SHARDS).await;
        let mut client = Client::connect(&server, &namespaces).await;
        for namespace in namespaces {
            for space in spaces_of(namespace) {
                let listed = set(list_all(&mut client, space, MemoryListStateWire::Current).await);
                assert_eq!(listed, written[&(space.namespace, space.name)], "{space:?}");
                for id in &listed {
                    let row = get(&mut client, space, *id)
                        .await
                        .unwrap_or_else(|error| panic!("{space:?} reads its {id}: {error:?}"));
                    assert_eq!(
                        row.memory.text,
                        texts[&(space.namespace, space.name, *id)],
                        "{space:?} answers its own memory {id}, not another space's"
                    );
                }
                for id in &all {
                    if listed.contains(id) {
                        continue;
                    }
                    assert!(
                        get(&mut client, space, *id).await.is_err(),
                        "{space:?} reads a memory of another space: {id}"
                    );
                }
            }
        }
        drop(client);
        server.stop().await;
    }
}

// ---------------------------------------------------------------------------
// names — space and namespace names at their limits
// ---------------------------------------------------------------------------

mod names {
    use super::*;
    use brain_ops::handlers::limits::SPACE_STRING_MAX_BYTES;

    fn create(space: Space) -> RequestBody {
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: space.act_as(SUBJECT),
            extraction: ExtractionMode::Enabled,
        })
    }

    fn assert_refused_naming(body: ResponseBody, field: &str) -> ErrorResponse {
        let error = expect_error(body);
        assert_eq!(error.code, ErrorCodeWire::InvalidArgument, "{error:?}");
        assert!(
            format!("{error:?}").contains(field),
            "the refusal names {field}: {error:?}"
        );
        error
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn names_that_differ_by_whitespace_or_normalisation_are_distinct_spaces() {
        let at_cap = format!("{}\u{e9}", "a".repeat(SPACE_STRING_MAX_BYTES - 2));
        let names = [
            "a".to_owned(),
            " a".to_owned(),
            "a ".to_owned(),
            "\u{e9}".to_owned(),
            "e\u{301}".to_owned(),
            at_cap.clone(),
        ];
        assert_eq!(at_cap.len(), SPACE_STRING_MAX_BYTES);
        let data = tempfile::tempdir().expect("data dir");
        let server = support_harness::start_with_real_keystore(data.path()).await;
        let mut client = Client::connect(&server, &[NAMESPACE]).await;
        let mut written = Vec::new();
        for (index, name) in names.iter().enumerate() {
            let space = Space::new(NAMESPACE, leak(name.clone()));
            let (_, body) = client.call_admitted(create(space)).await;
            let ResponseBody::SpaceCreate(created) = body else {
                panic!("SPACE_CREATE {name:?}: {body:?}");
            };
            assert!(created.created, "{name:?} is a new space");
            assert_eq!(&created.space, name, "the name is echoed untrimmed");
            let text = format!("name probe {index}: the shelf holds volume {index}");
            let id =
                expect_encode(client.call_admitted(encode_req(space, &text)).await.1).memory_id;
            written.push((space, id));
        }
        for (space, id) in &written {
            assert_eq!(
                list_all(&mut client, *space, MemoryListStateWire::Current).await,
                [*id],
                "{:?} holds only its own memory",
                space.name
            );
            assert_eq!(memory_count(&mut client, *space).await, 1);
        }

        // One byte past the cap, the last character straddling it: refused,
        // never truncated to the 255 bytes that fit.
        let past = format!("{}\u{e9}", "a".repeat(SPACE_STRING_MAX_BYTES - 1));
        assert_eq!(past.len(), SPACE_STRING_MAX_BYTES + 1);
        let (_, body) = client
            .call_admitted(create(Space::new(NAMESPACE, leak(past))))
            .await;
        assert_refused_naming(body, "act_as.space");
        let truncated = Space::new(NAMESPACE, leak("a".repeat(SPACE_STRING_MAX_BYTES - 1)));
        let (_, body) = client
            .call_admitted(encode_req(truncated, "written to a space nobody created"))
            .await;
        expect_error(body);
        drop(client);
        server.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn namespace_names_are_checked_before_they_are_interned() {
        let at_cap = "n".repeat(brain_core::NAMESPACE_NAME_MAX_LEN);
        let past = "n".repeat(brain_core::NAMESPACE_NAME_MAX_LEN + 1);
        let refused = [past.clone(), "Acme".to_owned(), "-lead".to_owned()];
        let mut allowed: Vec<&str> = refused.iter().map(String::as_str).collect();
        allowed.push(&at_cap);
        let data = tempfile::tempdir().expect("data dir");

        let server = support_harness::start_with_real_keystore(data.path()).await;
        let mut client = Client::connect(&server, &allowed).await;
        for name in &refused {
            let space = Space::new(leak(name.clone()), "probe");
            let (_, body) = client.call_admitted(create(space)).await;
            assert_refused_naming(body, "act_as.namespace");
            let (_, body) = client
                .call_admitted(encode_req(space, "refused before routing"))
                .await;
            assert_refused_naming(body, "act_as.namespace");
        }
        let kept = Space::new(leak(at_cap.clone()), "probe");
        client.create_space(kept, SUBJECT).await;
        let id = expect_encode(
            client
                .call_admitted(encode_req(kept, "a namespace at the byte cap"))
                .await
                .1,
        )
        .memory_id;
        drop(client);
        server.stop().await;

        let db = MetadataDb::open(data.path().join("0").join("metadata.redb"))
            .expect("open shard registry");
        let txn = db.read_txn().expect("read shard registry");
        for name in &refused {
            assert!(
                brain_metadata::namespace::namespace_lookup_by_name(&txn, name)
                    .expect("lookup")
                    .is_none(),
                "a refused namespace {name:?} was interned"
            );
        }
        assert!(
            brain_metadata::namespace::namespace_lookup_by_name(&txn, &at_cap)
                .expect("lookup")
                .is_some()
        );
        drop((txn, db));

        let server = support_harness::start_with_real_keystore(data.path()).await;
        let mut client = Client::connect(&server, &[at_cap.as_str()]).await;
        assert_eq!(
            list_all(&mut client, kept, MemoryListStateWire::Current).await,
            [id],
            "a namespace at the cap survives a restart"
        );
        drop(client);
        server.stop().await;
    }
}

// ---------------------------------------------------------------------------
// lists — MEMORY_LIST at the smallest visit budget
// ---------------------------------------------------------------------------

mod lists {
    use super::*;

    const SPACE: Space = Space::new(NAMESPACE, "budget");

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_visit_budget_of_one_pages_every_live_memory_once_and_always_progresses() {
        let data = tempfile::tempdir().expect("data dir");
        let server = support_harness::start_with_real_keystore_from_config(
            data.path(),
            support_harness::stub_dispatcher(),
            |cfg| {
                cfg.memory = toml::from_str("list_visit_budget = 1").expect("memory config");
            },
        )
        .await;
        let mut client = Client::connect(&server, &[NAMESPACE]).await;
        client.create_space(SPACE, SUBJECT).await;
        let mut live = BTreeSet::new();
        for index in 0..10 {
            let text = format!("budget probe {index}: the shelf holds box {index}");
            let id =
                expect_encode(client.call_admitted(encode_req(SPACE, &text)).await.1).memory_id;
            if index % 2 == 0 {
                let (_, body) = client
                    .call_admitted(forget_req(SPACE, id, ForgetMode::Soft))
                    .await;
                expect_forget(body);
            } else {
                live.insert(id);
            }
        }

        for (filter, expected) in [(None, live.clone()), (Some(u64::MAX), BTreeSet::new())] {
            let mut request = MemoryListRequest {
                session: filter,
                ..list_req(SPACE, MemoryListStateWire::Current, 100)
            };
            let mut listed = Vec::new();
            let mut pages = 0;
            loop {
                pages += 1;
                assert!(pages <= 64, "paging with filter {filter:?} never ended");
                let (_, body) = client
                    .call_admitted(RequestBody::MemoryList(request.clone()))
                    .await;
                let ResponseBody::MemoryList(page) = body else {
                    panic!("MEMORY_LIST: {body:?}");
                };
                assert!(page.items.len() <= 1, "one visit lists at most one row");
                listed.extend(page.items.iter().map(|item| item.memory_id));
                if page.next_cursor.is_empty() {
                    break;
                }
                assert_ne!(page.next_cursor, request.cursor, "every page progresses");
                request.cursor = page.next_cursor;
            }
            assert_eq!(
                set(listed.iter().copied()).len(),
                listed.len(),
                "none twice"
            );
            assert_eq!(set(listed), expected, "filter {filter:?}");
        }
        drop(client);
        server.stop().await;
    }
}

// ---------------------------------------------------------------------------
// frames — answers near the frame cap
// ---------------------------------------------------------------------------

mod frames {
    use super::*;
    use brain_planner::planner::encode::MAX_TEXT_BYTES;

    const SPACE: Space = Space::new(NAMESPACE, "frames");
    const MEMORIES: usize = 20;

    fn text_at_cap(index: usize) -> String {
        let mut text = format!("frame probe {index:02}: ");
        while text.len() < MAX_TEXT_BYTES {
            text.push_str("tide ");
        }
        text.truncate(MAX_TEXT_BYTES);
        text
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_page_over_the_frame_cap_is_cut_short_and_every_memory_stays_readable() {
        let data = tempfile::tempdir().expect("data dir");
        let server = support_harness::start_with_real_keystore(data.path()).await;
        let mut client = Client::connect(&server, &[NAMESPACE]).await;
        client.create_space(SPACE, SUBJECT).await;
        let mut ids = BTreeSet::new();
        for index in 0..MEMORIES {
            let text = text_at_cap(index);
            assert_eq!(text.len(), MAX_TEXT_BYTES);
            ids.insert(
                expect_encode(client.call_admitted(encode_req(SPACE, &text)).await.1).memory_id,
            );
        }
        const { assert!(MEMORIES * MAX_TEXT_BYTES > brain_protocol::MAX_PAYLOAD_BYTES) };

        // A page asked for every memory stops within the frame cap and hands
        // back a cursor; the same connection pages on from it.
        let mut request = list_req(SPACE, MemoryListStateWire::Current, MEMORIES as u32);
        let mut listed = Vec::new();
        let mut pages = 0;
        loop {
            let (_, body) = client
                .call_admitted(RequestBody::MemoryList(request.clone()))
                .await;
            let ResponseBody::MemoryList(page) = body else {
                panic!("MEMORY_LIST: {body:?}");
            };
            pages += 1;
            assert!(!page.items.is_empty(), "every page makes progress");
            let page_bytes: usize = page.items.iter().map(|item| item.text.len()).sum();
            assert!(
                page_bytes < brain_protocol::MAX_PAYLOAD_BYTES,
                "a page's texts fit one frame: {page_bytes}"
            );
            for item in &page.items {
                assert_eq!(item.text.len(), MAX_TEXT_BYTES, "the whole text is listed");
            }
            listed.extend(page.items.iter().map(|item| item.memory_id));
            if page.next_cursor.is_empty() {
                break;
            }
            assert!(pages < MEMORIES, "paging ends");
            request.cursor = page.next_cursor;
        }
        assert!(pages > 1, "the first page was cut short of {MEMORIES} rows");
        assert_eq!(listed.len(), MEMORIES, "no row is listed twice");
        assert_eq!(set(listed), ids);
        for id in &ids {
            let row = get(&mut client, SPACE, *id).await.expect("MEMORY_GET");
            assert_eq!(row.text_len as usize, MAX_TEXT_BYTES);
            let (_, body) = client.call_admitted(inspect_req(SPACE, *id)).await;
            assert!(matches!(body, ResponseBody::MemoryInspect(_)), "{body:?}");
        }
        drop(client);
        server.stop().await;
    }
}
