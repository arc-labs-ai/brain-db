//! Guarantees whose proof needs a deterministic seam: a held processing lag,
//! a pinned request clock and a commit held in its Committing window
//! (`brain_server::shard::deterministic_hooks`). Each test drives a
//! real-keystore shard over the wire, then reads the space back: MEMORY_GET
//! and SPACE_STATE at the pinned instant, MEMORY_LIST, and once the server
//! stops, the generation's memory rows and journal on disk.
//!
//! The file proves:
//!
//! - **overload**: a space held above its processing-lag budget refuses an
//!   ENCODE only once the write's deadline passes, as Overloaded with cause
//!   processing lag and the undrained retry ceiling; reads of the same space
//!   keep being answered, a refused write leaves no row anywhere, and the
//!   space admits writes again once its lag falls within budget;
//! - **grace**: RESTORE, MEMORY_GET, a repeated FORGET and SPACE_STATE's
//!   restorable count agree on one restore deadline, the tombstone time plus
//!   `forget_grace`: open at deadline − 1 ns, closed at the deadline and
//!   after it; a zero grace closes the window at the tombstone itself; a
//!   grace shortened across a restart moves every one of those paths to the
//!   new deadline together;
//! - **commit_window**: a commit claimed before its connection drops is
//!   applied whole, the orphan sweep that follows aborts nothing, a new
//!   connection's COMMIT answers the durable receipt and the old
//!   connection's transaction admits no further member.
//!
//! Every test holds [`serial`]: the request clock is process-wide.
//! Run: `cargo test -p brain-server --features deterministic-test-hooks
//! --test deep_server_seams`.
//!
//! Linux-only because the shard runtime uses Glommio.

#![cfg(all(target_os = "linux", feature = "deterministic-test-hooks"))]
// Each test holds the binary-wide serial guard across its awaits; every test
// runs on its own runtime, so a waiting test blocks only its own thread.
#![allow(clippy::await_holding_lock)]

use std::collections::BTreeSet;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use brain_metadata::api_keys::bits;
use brain_metadata::tables::memory::{restore_deadline, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{read_events, MetadataDb, WriteEvent};
use brain_protocol::error::MemoryLifecycleReason;
use brain_protocol::*;
use brain_server::config;
use brain_server::shard::deterministic_hooks::{commit_hold, processing_lag, request_clock};
use redb::ReadableTable;

mod support_derived;
mod support_harness;

use support_derived::{active_records, Client, Space};

const SUBJECT: &str = "keeper";
const NAMESPACE: &str = "deep_seams";
/// The longest any bounded wait in this file lasts.
const WAIT: Duration = Duration::from_secs(30);

// ---------------------------------------------------------------------------
// Serial guard and the pinned clock
// ---------------------------------------------------------------------------

static SERIAL: Mutex<()> = Mutex::new(());

/// The binary-wide guard: one test at a time owns the request clock.
fn serial() -> MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The request clock pinned for as long as this lives.
struct PinnedClock;

impl PinnedClock {
    fn at(unix_nanos: u64) -> Self {
        request_clock::pin(unix_nanos);
        Self
    }

    fn set(&self, unix_nanos: u64) {
        request_clock::pin(unix_nanos);
    }
}

impl Drop for PinnedClock {
    fn drop(&mut self) {
        request_clock::release();
    }
}

fn system_now() -> u64 {
    u64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after the epoch")
            .as_nanos(),
    )
    .expect("clock within u64 nanoseconds")
}

fn shard_root(data: &Path) -> PathBuf {
    data.join("0")
}

// ---------------------------------------------------------------------------
// Requests and answers
// ---------------------------------------------------------------------------

fn encode_req(space: Space, text: &str, txn_id: Option<[u8; 16]>) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id,
        source_context: None,
        act_as: space.act_as(SUBJECT),
        wait: WaitMode::Ack,
        allow_duplicates: false,
    })
}

fn forget_req(space: Space, memory_id: u128) -> RequestBody {
    RequestBody::Forget(ForgetRequest {
        memory_id,
        mode: ForgetMode::Soft,
        txn_id: None,
        act_as: space.act_as(SUBJECT),
    })
}

fn restore_req(space: Space, memory_id: u128) -> RequestBody {
    RequestBody::Restore(RestoreRequest {
        memory_id,
        act_as: space.act_as(SUBJECT),
    })
}

fn get_req(space: Space, memory_id: u128) -> RequestBody {
    RequestBody::MemoryGet(MemoryGetRequest {
        memory_id,
        act_as: space.act_as(SUBJECT),
    })
}

fn list_req(space: Space, state: MemoryListStateWire) -> MemoryListRequest {
    MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Asc,
        limit: 100,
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

fn expect_error(body: ResponseBody) -> ErrorResponse {
    match body {
        ResponseBody::Error(error) => error,
        other => panic!("expected a refusal: {other:?}"),
    }
}

async fn write(client: &mut Client, space: Space, text: &str) -> u128 {
    match client.call_admitted(encode_req(space, text, None)).await {
        (_, ResponseBody::Encode(encoded)) => encoded.memory_id,
        (_, other) => panic!("ENCODE {text:?}: {other:?}"),
    }
}

async fn forget(client: &mut Client, space: Space, memory_id: u128) -> ForgetResponse {
    match client.call_admitted(forget_req(space, memory_id)).await {
        (_, ResponseBody::Forget(forgotten)) => {
            assert_eq!(forgotten.memory_id, memory_id);
            forgotten
        }
        (_, other) => panic!("FORGET {memory_id}: {other:?}"),
    }
}

/// RESTORE's answer: `Ok` with its outcome, or the refusal's lifecycle reason.
async fn restore(
    client: &mut Client,
    space: Space,
    memory_id: u128,
) -> Result<RestoreOutcome, Option<MemoryLifecycleReason>> {
    match client.call_admitted(restore_req(space, memory_id)).await {
        (_, ResponseBody::Restore(answer)) => {
            assert_eq!(answer.memory_id, memory_id);
            Ok(answer.outcome)
        }
        (_, ResponseBody::Error(error)) => {
            assert_eq!(
                error.code,
                ErrorCodeWire::TransactionConflict,
                "a closed window is a lifecycle conflict: {error:?}"
            );
            Err(error.details.and_then(|details| details.lifecycle_reason))
        }
        (_, other) => panic!("RESTORE {memory_id}: {other:?}"),
    }
}

async fn get(
    client: &mut Client,
    space: Space,
    memory_id: u128,
) -> Result<MemoryGetResponse, ErrorResponse> {
    match client.call_admitted(get_req(space, memory_id)).await {
        (_, ResponseBody::MemoryGet(row)) => Ok(row),
        (_, ResponseBody::Error(error)) => Err(error),
        (_, other) => panic!("MEMORY_GET {memory_id}: {other:?}"),
    }
}

/// MEMORY_GET's lifecycle of a readable memory; `None` once it is not found.
async fn lifecycle(
    client: &mut Client,
    space: Space,
    memory_id: u128,
) -> Option<MemoryLifecycleWire> {
    match get(client, space, memory_id).await {
        Ok(row) => Some(row.memory.lifecycle),
        Err(error) => {
            assert_eq!(error.code, ErrorCodeWire::MemoryNotFound, "{error:?}");
            None
        }
    }
}

/// Every row MEMORY_LIST pages out of `space` in `state`.
async fn list_all(client: &mut Client, space: Space, state: MemoryListStateWire) -> BTreeSet<u128> {
    let mut request = list_req(space, state);
    let mut ids = BTreeSet::new();
    for _ in 0..64 {
        let (_, response) = client
            .call_admitted(RequestBody::MemoryList(request.clone()))
            .await;
        let ResponseBody::MemoryList(page) = response else {
            panic!("MEMORY_LIST {state:?}: {response:?}");
        };
        ids.extend(page.items.iter().map(|item| item.memory_id));
        if page.next_cursor.is_empty() {
            return ids;
        }
        request.cursor = page.next_cursor;
    }
    panic!("MEMORY_LIST {state:?} did not exhaust");
}

/// SPACE_STATE's exact counts, once the space's statistics are indexed.
async fn counts(client: &mut Client, space: Space) -> SpaceCounts {
    let until = Instant::now() + WAIT;
    loop {
        let (_, response) = client
            .call_admitted(RequestBody::SpaceState(SpaceStateRequest {
                act_as: space.act_as(SUBJECT),
            }))
            .await;
        let ResponseBody::SpaceState(state) = response else {
            panic!("SPACE_STATE: {response:?}");
        };
        if let Known::Exact { value } = state.counts {
            if matches!(value.forgotten, Count::Exact { .. })
                && matches!(value.memories, Count::Exact { .. })
            {
                return value;
            }
        }
        assert!(Instant::now() < until, "SPACE_STATE never became exact");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

fn exact(count: Count) -> u64 {
    match count {
        Count::Exact { value } => value,
        Count::Unindexed => panic!("count is unindexed"),
    }
}

/// SPACE_STATE's soft-forgotten memories whose restore deadline is after now.
async fn restorable(client: &mut Client, space: Space) -> u64 {
    exact(counts(client, space).await.forgotten)
}

async fn memories(client: &mut Client, space: Space) -> u64 {
    exact(counts(client, space).await.memories)
}

/// Every memory row of the space's active generation, from a stopped server.
fn rows(data: &Path, space: Space) -> Vec<MemoryMetadata> {
    let (_, records) = active_records(data, space, None);
    let db = MetadataDb::open(&records).expect("open stopped generation records");
    let txn = db.read_txn().expect("read generation records");
    let table = txn.open_table(MEMORIES_TABLE).expect("open memories");
    table
        .iter()
        .expect("scan memories")
        .map(|entry| entry.expect("read memory row").1.value())
        .collect()
}

fn row(rows: &[MemoryMetadata], memory_id: u128) -> &MemoryMetadata {
    rows.iter()
        .find(|row| row.memory_id().raw() == memory_id)
        .unwrap_or_else(|| panic!("no row for memory {memory_id}"))
}

async fn wait_for_file(path: &Path) {
    let until = Instant::now() + WAIT;
    while !path.exists() {
        assert!(Instant::now() < until, "{} never appeared", path.display());
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

// ---------------------------------------------------------------------------
// overload — a space held above its processing-lag budget
// ---------------------------------------------------------------------------

mod overload {
    use super::*;

    const SPACE: Space = Space::new(NAMESPACE, "lagging");
    /// How long a write waits for the held space to drain.
    const HOLD_WAIT: Duration = Duration::from_millis(300);
    /// The retry hint of a space whose extraction was never seen draining.
    const UNDRAINED_RETRY_MS: u32 = 60_000;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_space_held_above_its_lag_budget_refuses_writes_at_the_deadline_and_keeps_serving_reads(
    ) {
        let _serial = serial();
        let data = tempfile::tempdir().expect("data dir");
        let server = support_harness::start_with_real_keystore_drain_disabled(data.path()).await;
        let mut client = Client::connect(&server, &[NAMESPACE]).await;
        client.create_space(SPACE, SUBJECT).await;
        let mut seeded = BTreeSet::new();
        for index in 0..6 {
            let text = format!("lag probe {index}: crate {index} sits on shelf {index}");
            seeded.insert(write(&mut client, SPACE, &text).await);
        }
        assert_eq!(seeded.len(), 6);

        let hold = shard_root(data.path()).join(processing_lag::HOLD);
        std::fs::write(&hold, HOLD_WAIT.as_millis().to_string()).expect("hold the lag");
        let refused_texts: Vec<String> = (0..3)
            .map(|index| format!("refused write {index}: pallet {index} left the dock"))
            .collect();
        for text in &refused_texts {
            let started = Instant::now();
            let (_, body) = client
                .call_within(
                    encode_req(SPACE, text, None),
                    NonZeroU32::new(30_000).unwrap(),
                )
                .await;
            let waited = started.elapsed();
            let error = expect_error(body);
            assert_eq!(error.code, ErrorCodeWire::Overloaded, "{error:?}");
            assert!(
                error.message.contains("processing lag"),
                "the refusal names processing lag: {error:?}"
            );
            assert_eq!(
                error.retry_after_ms,
                Some(UNDRAINED_RETRY_MS),
                "a space never seen draining gives the ceiling retry hint: {error:?}"
            );
            assert!(
                waited >= HOLD_WAIT,
                "the writer waited for the space to drain before the refusal ({waited:?})"
            );

            // Reads of the lagging space keep being answered.
            assert_eq!(
                list_all(&mut client, SPACE, MemoryListStateWire::Current).await,
                seeded,
                "a refused write is never listed"
            );
            for memory in &seeded {
                get(&mut client, SPACE, *memory)
                    .await
                    .expect("a stored memory reads back while the space lags");
            }
            let (_, recalled) = client.call(recall_req(SPACE, "pallet dock")).await;
            let ResponseBody::Recall(recalled) = recalled else {
                panic!("RECALL while lagging: {recalled:?}");
            };
            for hit in &recalled.memories {
                assert!(seeded.contains(&hit.memory_id), "recalled {hit:?}");
            }
        }
        assert_eq!(memories(&mut client, SPACE).await, 6);

        std::fs::remove_file(&hold).expect("release the lag");
        let admitted = write(&mut client, SPACE, "after the lag: the dock reopened").await;
        assert!(!seeded.contains(&admitted));
        let mut expected = seeded.clone();
        expected.insert(admitted);
        assert_eq!(
            list_all(&mut client, SPACE, MemoryListStateWire::Current).await,
            expected
        );
        drop(client);
        server.stop().await;

        let stored: BTreeSet<u128> = rows(data.path(), SPACE)
            .iter()
            .map(|row| row.memory_id().raw())
            .collect();
        assert_eq!(stored, expected, "a refused write left no memory row");
    }
}

// ---------------------------------------------------------------------------
// grace — one restore deadline across every path
// ---------------------------------------------------------------------------

mod grace {
    use super::*;

    const SECOND: u64 = 1_000_000_000;
    const HOUR: u64 = 3_600 * SECOND;
    const WEEK: u64 = 7 * 24 * HOUR;

    async fn boot(data: &Path, grace_secs: u64) -> support_harness::Server {
        support_harness::start_with_real_keystore_from_config(
            data,
            support_harness::stub_dispatcher(),
            move |cfg: &mut config::Config| {
                cfg.memory =
                    toml::from_str(&format!("forget_grace = {grace_secs}")).expect("memory config");
                cfg.workers.extractor.drain_per_cycle = 0;
            },
        )
        .await
    }

    /// A repeated FORGET of an already-forgotten memory: the restore window
    /// it reports, without committing anything.
    async fn reported_window(client: &mut Client, space: Space, memory_id: u128) -> Option<u64> {
        let repeated = forget(client, space, memory_id).await;
        assert!(repeated.was_already_forgotten);
        repeated.restore_until
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn every_path_agrees_the_restore_window_closes_exactly_at_the_deadline() {
        const SPACE: Space = Space::new(NAMESPACE, "boundary");
        const GRACE: u64 = 60 * SECOND;
        let _serial = serial();
        let data = tempfile::tempdir().expect("data dir");
        let server = boot(data.path(), GRACE / SECOND).await;
        let mut client = Client::connect(&server, &[NAMESPACE]).await;
        client.create_space(SPACE, SUBJECT).await;
        let before = write(&mut client, SPACE, "The east gate opens at dawn.").await;
        let at = write(&mut client, SPACE, "The west gate opens at noon.").await;
        let after = write(&mut client, SPACE, "The north gate opens at dusk.").await;

        let forgotten_at = system_now();
        let deadline = restore_deadline(forgotten_at, GRACE);
        let clock = PinnedClock::at(forgotten_at);
        for memory in [before, at, after] {
            let forgotten = forget(&mut client, SPACE, memory).await;
            assert!(!forgotten.was_already_forgotten);
            assert_eq!(forgotten.restore_until, Some(deadline), "{memory}");
            assert_eq!(
                lifecycle(&mut client, SPACE, memory).await,
                Some(MemoryLifecycleWire::Forgotten {
                    forgotten_at,
                    restore_until: Some(deadline),
                }),
                "MEMORY_GET projects the same deadline"
            );
        }

        clock.set(deadline - 1);
        assert_eq!(restorable(&mut client, SPACE).await, 3);
        assert_eq!(
            reported_window(&mut client, SPACE, before).await,
            Some(deadline)
        );
        assert_eq!(
            restore(&mut client, SPACE, before).await,
            Ok(RestoreOutcome::Restored),
            "one nanosecond before the deadline the window is open"
        );
        assert_eq!(
            lifecycle(&mut client, SPACE, before).await,
            Some(MemoryLifecycleWire::Current)
        );
        assert_eq!(restorable(&mut client, SPACE).await, 2);
        assert!(lifecycle(&mut client, SPACE, at).await.is_some());

        clock.set(deadline);
        assert_eq!(
            restorable(&mut client, SPACE).await,
            0,
            "at the deadline no tombstone counts as restorable"
        );
        assert_eq!(reported_window(&mut client, SPACE, at).await, None);
        assert_eq!(lifecycle(&mut client, SPACE, at).await, None);
        assert_eq!(
            restore(&mut client, SPACE, at).await,
            Err(Some(MemoryLifecycleReason::RestoreWindowClosed)),
            "at the deadline the window is closed"
        );

        clock.set(deadline + 1);
        assert_eq!(restorable(&mut client, SPACE).await, 0);
        assert_eq!(reported_window(&mut client, SPACE, after).await, None);
        assert_eq!(lifecycle(&mut client, SPACE, after).await, None);
        assert_eq!(
            restore(&mut client, SPACE, after).await,
            Err(Some(MemoryLifecycleReason::RestoreWindowClosed))
        );
        drop(clock);
        drop(client);
        server.stop().await;

        let stored = rows(data.path(), SPACE);
        assert!(row(&stored, before).is_active(), "the restore applied");
        for memory in [at, after] {
            let row = row(&stored, memory);
            assert!(!row.is_active(), "{memory} stays forgotten");
            assert!(!row.is_hard_forgotten(), "{memory}");
            assert_eq!(
                row.tombstoned_at_unix_nanos,
                Some(forgotten_at),
                "the tombstone carries the instant the FORGET was stamped"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_zero_grace_closes_the_restore_window_at_the_tombstone() {
        const SPACE: Space = Space::new(NAMESPACE, "zero");
        let _serial = serial();
        let data = tempfile::tempdir().expect("data dir");
        let server = boot(data.path(), 0).await;
        let mut client = Client::connect(&server, &[NAMESPACE]).await;
        client.create_space(SPACE, SUBJECT).await;
        let kept = write(&mut client, SPACE, "The ledger balances to zero.").await;
        let gone = write(&mut client, SPACE, "The ledger was audited twice.").await;

        let forgotten_at = system_now();
        let clock = PinnedClock::at(forgotten_at);
        let forgotten = forget(&mut client, SPACE, gone).await;
        assert_eq!(
            forgotten.restore_until,
            Some(forgotten_at),
            "a zero grace reports the tombstone itself as the deadline"
        );
        assert_eq!(restorable(&mut client, SPACE).await, 0);
        assert_eq!(lifecycle(&mut client, SPACE, gone).await, None);
        assert_eq!(reported_window(&mut client, SPACE, gone).await, None);
        assert_eq!(
            restore(&mut client, SPACE, gone).await,
            Err(Some(MemoryLifecycleReason::RestoreWindowClosed)),
            "a zero grace FORGET is never restorable"
        );
        assert_eq!(
            lifecycle(&mut client, SPACE, kept).await,
            Some(MemoryLifecycleWire::Current)
        );
        assert_eq!(memories(&mut client, SPACE).await, 1);
        drop(clock);
        drop(client);
        server.stop().await;

        let stored = rows(data.path(), SPACE);
        let row = row(&stored, gone);
        assert!(!row.is_active());
        assert!(
            !row.is_hard_forgotten(),
            "a soft tombstone is kept until reclaimed"
        );
        assert_eq!(row.tombstoned_at_unix_nanos, Some(forgotten_at));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_grace_shortened_across_a_restart_moves_every_path_to_the_new_deadline() {
        const SPACE: Space = Space::new(NAMESPACE, "shortened");
        let _serial = serial();
        let data = tempfile::tempdir().expect("data dir");
        let server = boot(data.path(), WEEK / SECOND).await;
        let mut client = Client::connect(&server, &[NAMESPACE]).await;
        client.create_space(SPACE, SUBJECT).await;
        let first = write(&mut client, SPACE, "The archive moved to vault one.").await;
        let second = write(&mut client, SPACE, "The archive moved to vault two.").await;

        let forgotten_at = system_now();
        let two_hours_on = forgotten_at + 2 * HOUR;
        let clock = PinnedClock::at(forgotten_at);
        for memory in [first, second] {
            let forgotten = forget(&mut client, SPACE, memory).await;
            assert_eq!(forgotten.restore_until, Some(forgotten_at + WEEK));
        }
        clock.set(two_hours_on);
        assert_eq!(
            restorable(&mut client, SPACE).await,
            2,
            "two hours into a week's grace both are restorable"
        );
        assert_eq!(
            reported_window(&mut client, SPACE, first).await,
            Some(forgotten_at + WEEK)
        );
        drop(client);
        server.stop().await;

        let server = boot(data.path(), HOUR / SECOND).await;
        let mut client = Client::connect(&server, &[NAMESPACE]).await;
        let shortened = restore_deadline(forgotten_at, HOUR);
        assert_eq!(
            restorable(&mut client, SPACE).await,
            0,
            "the restorable count follows the shortened grace"
        );
        for memory in [first, second] {
            assert_eq!(
                reported_window(&mut client, SPACE, memory).await,
                None,
                "FORGET reports no window past the shortened deadline {shortened}"
            );
            assert_eq!(
                lifecycle(&mut client, SPACE, memory).await,
                None,
                "MEMORY_GET follows the shortened grace"
            );
            assert_eq!(
                restore(&mut client, SPACE, memory).await,
                Err(Some(MemoryLifecycleReason::RestoreWindowClosed)),
                "RESTORE follows the shortened grace, not the week it was forgotten under"
            );
        }
        clock.set(shortened - 1);
        assert_eq!(
            restorable(&mut client, SPACE).await,
            2,
            "one nanosecond before the shortened deadline both are restorable again"
        );
        assert_eq!(
            reported_window(&mut client, SPACE, second).await,
            Some(shortened)
        );
        drop(clock);
        drop(client);
        server.stop().await;

        let stored = rows(data.path(), SPACE);
        for memory in [first, second] {
            let row = row(&stored, memory);
            assert!(!row.is_active(), "{memory}: no refused RESTORE applied");
            assert_eq!(row.tombstoned_at_unix_nanos, Some(forgotten_at));
        }
    }
}

// ---------------------------------------------------------------------------
// commit_window — a connection lost while its commit is Committing
// ---------------------------------------------------------------------------

mod commit_window {
    use super::*;

    const SPACE: Space = Space::new(NAMESPACE, "committing");
    const MEMBERS: [&str; 3] = [
        "The shipment left the north depot.",
        "The shipment crossed the river.",
        "The shipment reached the south depot.",
    ];
    /// Room for an orphan sweep to run while the commit is held, which it
    /// must not do before the connection's in-flight commit finishes.
    const SWEEP_ROOM: Duration = Duration::from_millis(500);

    fn commit_req(txn_id: [u8; 16]) -> RequestBody {
        RequestBody::TxnCommit(TxnCommitRequest {
            txn_id,
            act_as: None,
        })
    }

    /// Accepted journal events per memory of `members`, from a stopped server.
    fn accepted(data: &Path, members: &BTreeSet<u128>) -> Vec<u128> {
        let (_, records) = active_records(data, SPACE, None);
        let db = MetadataDb::open(&records).expect("open stopped generation records");
        let txn = db.read_txn().expect("read committed journal");
        let mut position = 0;
        let mut seen = Vec::new();
        loop {
            let (missed, events) = read_events(&txn, position, 64)
                .expect("read journal page")
                .into_parts();
            assert!(missed.is_none(), "the fixture journal keeps every event");
            if events.is_empty() {
                return seen;
            }
            for item in events {
                position = item.position();
                if item.event() == WriteEvent::Accepted {
                    if let Some(memory) = item.write().memory_id(&txn).expect("write memory") {
                        if members.contains(&memory.raw()) {
                            seen.push(memory.raw());
                        }
                    }
                }
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_commit_claimed_before_its_connection_drops_applies_whole_and_answers_its_receipt() {
        let _serial = serial();
        let data = tempfile::tempdir().expect("data dir");
        let root = shard_root(data.path());
        let server = support_harness::start_with_real_keystore_drain_disabled(data.path()).await;
        let mut reader = Client::connect(&server, &[NAMESPACE]).await;
        reader.create_space(SPACE, SUBJECT).await;
        let kept = write(&mut reader, SPACE, "The depot ledger opened.").await;

        let txn = *uuid::Uuid::now_v7().as_bytes();
        let mut committer = Client::connect(&server, &[NAMESPACE]).await;
        match committer
            .call_admitted(RequestBody::TxnBegin(TxnBeginRequest {
                txn_id: txn,
                timeout_seconds: 30,
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await
        {
            (_, ResponseBody::TxnBegin(_)) => {}
            (_, other) => panic!("TXN_BEGIN: {other:?}"),
        }
        let mut members = BTreeSet::new();
        for text in MEMBERS {
            match committer
                .call_admitted(encode_req(SPACE, text, Some(txn)))
                .await
            {
                (_, ResponseBody::Encode(encoded)) => members.insert(encoded.memory_id),
                (_, other) => panic!("buffered ENCODE {text:?}: {other:?}"),
            };
        }
        assert_eq!(members.len(), MEMBERS.len());

        std::fs::write(root.join(commit_hold::REQUEST), b"").expect("request a held commit");
        let in_flight = tokio::spawn(async move { committer.call(commit_req(txn)).await });
        wait_for_file(&root.join(commit_hold::HELD)).await;
        in_flight.abort();
        assert!(
            in_flight.await.is_err(),
            "the connection closed before its COMMIT was answered"
        );
        tokio::time::sleep(SWEEP_ROOM).await;
        let swept_while_held = std::fs::read_to_string(root.join(commit_hold::SWEPT)).ok();
        assert!(
            swept_while_held
                .as_deref()
                .is_none_or(|aborted| aborted == "0"),
            "a sweep during the Committing window aborts nothing: {swept_while_held:?}"
        );
        std::fs::write(root.join(commit_hold::RESUME), b"").expect("resume the commit");

        let until = Instant::now() + WAIT;
        for memory in &members {
            while get(&mut reader, SPACE, *memory).await.is_err() {
                assert!(Instant::now() < until, "member {memory} never applied");
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
        wait_for_file(&root.join(commit_hold::SWEPT)).await;
        assert_eq!(
            std::fs::read_to_string(root.join(commit_hold::SWEPT)).expect("sweep record"),
            "0",
            "the dropped connection's sweep found no Active transaction to abort"
        );

        let token = server.mint(NAMESPACE, SPACE.id(), bits::FULL);
        let mut retry = Client::connect_with_token(&server, &token).await;
        match retry.call_admitted(commit_req(txn)).await {
            (_, ResponseBody::TxnCommit(receipt)) => {
                assert_eq!(receipt.txn_id, txn);
                assert_eq!(receipt.operations_applied, MEMBERS.len() as u32);
            }
            (_, other) => panic!("a new connection's COMMIT answers the receipt: {other:?}"),
        }
        let (_, late) = reader
            .call_admitted(encode_req(SPACE, "A late member.", Some(txn)))
            .await;
        assert_eq!(
            expect_error(late).code,
            ErrorCodeWire::TxnNotFound,
            "the committed transaction admits no member from another connection"
        );

        let mut expected = members.clone();
        expected.insert(kept);
        assert_eq!(
            list_all(&mut reader, SPACE, MemoryListStateWire::Current).await,
            expected
        );
        assert_eq!(memories(&mut reader, SPACE).await, expected.len() as u64);
        for memory in &members {
            assert_eq!(
                get(&mut reader, SPACE, *memory)
                    .await
                    .expect("member reads back")
                    .memory
                    .lifecycle,
                MemoryLifecycleWire::Current
            );
        }
        drop(retry);
        drop(reader);
        server.stop().await;

        let stored = rows(data.path(), SPACE);
        for memory in &expected {
            assert!(
                row(&stored, *memory).is_active(),
                "{memory} is stored active"
            );
        }
        assert_eq!(
            stored.len(),
            expected.len(),
            "no row beyond the committed set"
        );
        let mut journal = accepted(data.path(), &members);
        journal.sort_unstable();
        assert_eq!(
            journal,
            members.iter().copied().collect::<Vec<_>>(),
            "the journal holds one Accepted event per committed member"
        );
    }
}
