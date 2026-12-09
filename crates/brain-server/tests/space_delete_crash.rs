//! A SPACE_DELETE interrupted by a crash completes or reverts on the next
//! boot, and the boot is never refused.
//!
//! A delete marks its generation's placement `Retiring`, syncs its
//! `SpaceRetire` record, then erases the generation in a fixed order: destroy
//! its root key (D), remove its repair intent (A), remove its placement (B),
//! remove its files (E), and collect its dead keys (F). The caller is answered
//! only after F.
//!
//! - A crash before the record syncs leaves a delete that was never logged:
//!   the next boot returns the placement to `Active`, and every memory of the
//!   space is still there.
//! - A crash after the record syncs leaves a delete that must finish: the next
//!   boot replays the record, the space is gone, and a sibling space is
//!   untouched.
//!
//! Each crash is a child process of this test binary. A crash-test request
//! file stops its delete at one point, and the child exits there with the
//! delete still unanswered.

#![cfg(all(target_os = "linux", feature = "wal-crash-test-hooks"))]

use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use brain_core::SpaceId;
use brain_metadata::{PlacementState, SpacePlacements};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    ErrorCodeWire, MemoryListDirWire, MemoryListRequest, MemoryListSortWire,
    MemoryListTimeAxisWire, SpaceDeleteRequest, SpaceDeleteResponse,
};
use brain_storage::wal::WalRecordKind;
use brain_storage::{SpaceGenerationPaths, SpaceIdentity};

use brain_server::config;

mod support_derived;
mod support_harness;

use support_derived::{active_records, namespace_paths, Client, Space, POLL_DEADLINE};
use support_harness::start_with_real_keystore_drain_disabled;

const NAMESPACE: &str = "tenant_space_delete_crash";
const TARGET: Space = Space::new(NAMESPACE, "space-doomed");
const SIBLING: Space = Space::new(NAMESPACE, "space-sibling");
const SUBJECT: &str = "end-user-1";

/// The crash point, the data directory and the namespace root of the child.
const CHILD_POINT: &str = "BRAIN_SPACE_DELETE_CRASH_POINT";
const CHILD_DATA_DIR: &str = "BRAIN_SPACE_DELETE_CRASH_DIR";
const CHILD_NAMESPACE_ROOT: &str = "BRAIN_SPACE_DELETE_CRASH_ROOT";
const CHILD_TEST: &str = "space_delete_crash_child";

/// Where a delete stops: the crash-test points of the shard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Crash {
    /// The placement and the slot are `Retiring`; no record is written.
    Marked,
    /// The `SpaceRetire` record is synced; nothing is erased.
    Synced,
    /// D: the generation's root key is destroyed.
    DestroyRoot,
    /// A: the generation's repair intent is removed.
    RepairIntent,
    /// B: the generation's placement row is removed.
    Placement,
    /// E: the generation's files are removed.
    Files,
}

impl Crash {
    fn point(self) -> &'static str {
        match self {
            Self::Marked => "marked",
            Self::Synced => "synced",
            Self::DestroyRoot => "destroy_root",
            Self::RepairIntent => "repair_intent",
            Self::Placement => "placement",
            Self::Files => "files",
        }
    }

    fn logged(self) -> bool {
        self != Self::Marked
    }

    /// Whether the placement row is still `Retiring` after the crash.
    fn placement_retiring(self) -> bool {
        !matches!(self, Self::Placement | Self::Files)
    }

    fn files_remain(self) -> bool {
        self != Self::Files
    }
}

struct KillOnDrop(std::process::Child);

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn space_uuid(space: Space) -> uuid::Uuid {
    uuid::Uuid::from_bytes(space.id())
}

fn crash_request(namespace_root: &Path) -> PathBuf {
    namespace_root.join(format!("retire-crash-{}", space_uuid(TARGET)))
}

fn crash_reached(namespace_root: &Path) -> PathBuf {
    namespace_root.join(format!("retire-crashed-{}", space_uuid(TARGET)))
}

fn delete_request(space: Space) -> RequestBody {
    RequestBody::SpaceDelete(SpaceDeleteRequest {
        request_id: *uuid::Uuid::now_v7().as_bytes(),
        act_as: space.act_as(SUBJECT),
    })
}

async fn delete(svc: &mut Client, space: Space) -> SpaceDeleteResponse {
    match svc.call(delete_request(space)).await {
        (_, ResponseBody::SpaceDelete(response)) => response,
        (opcode, body) => panic!("SPACE_DELETE {space:?} failed: opcode={opcode} {body:?}"),
    }
}

fn list_request(space: Space) -> RequestBody {
    RequestBody::MemoryList(MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Asc,
        limit: 100,
        cursor: Vec::new(),
        kinds: Vec::new(),
        include_tombstoned: false,
        time_axis: MemoryListTimeAxisWire::Created,
        from_unix_nanos: 0,
        to_unix_nanos: 0,
        salience_min: 0.0,
        salience_max: 1.0,
        text_contains: String::new(),
        act_as: space.act_as(SUBJECT),
    })
}

/// The space's active memories, in creation order.
async fn memories(svc: &mut Client, space: Space) -> Vec<u128> {
    match svc.call(list_request(space)).await {
        (_, ResponseBody::MemoryList(page)) => {
            assert!(page.is_final, "one page lists {space:?}");
            page.items.iter().map(|item| item.memory_id).collect()
        }
        (opcode, body) => panic!("MEMORY_LIST {space:?} failed: opcode={opcode} {body:?}"),
    }
}

/// A read of `space` is refused as a space that does not exist.
async fn assert_space_not_found(svc: &mut Client, space: Space) {
    match svc.call(list_request(space)).await {
        (_, ResponseBody::Error(error)) => {
            assert_eq!(
                error.code,
                ErrorCodeWire::InvalidArgument as u16,
                "{error:?}"
            );
            assert!(error.message.starts_with("space not found"), "{error:?}");
        }
        (opcode, body) => panic!("MEMORY_LIST {space:?} answered: opcode={opcode} {body:?}"),
    }
}

/// The shard's `SpaceRetire` records.
fn retire_records(data_dir: &Path) -> usize {
    let shard = data_dir.join("0");
    let shard_uuid = std::fs::read(shard.join("shard.uuid"))
        .expect("read shard identity")
        .try_into()
        .expect("shard identity is sixteen bytes");
    brain_storage::wal::WalReader::open(shard.join("wal"), shard_uuid)
        .expect("open WAL")
        .map(|record| record.expect("decode WAL record"))
        .filter(|record| record.kind == WalRecordKind::SpaceRetire)
        .count()
}

/// The target's placement state on a stopped server: `None` when it has no
/// placement row.
fn target_placement(data_dir: &Path) -> Option<PlacementState> {
    let paths = namespace_paths(data_dir, NAMESPACE, None);
    let control = brain_metadata::MetadataDb::open(paths.metadata_db()).expect("open control");
    SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
        .expect("open space placements")
        .lookup(SpaceId::from(TARGET.id()))
        .expect("read placement")
        .map(|placement| placement.state())
}

fn generation_root(data_dir: &Path, identity: SpaceIdentity) -> PathBuf {
    let paths = namespace_paths(data_dir, NAMESPACE, None);
    SpaceGenerationPaths::new(&data_dir.join("0"), &paths, identity)
        .expect("derive generation paths")
        .root()
        .to_path_buf()
}

/// Run the child over `data_dir` until its delete stops at `crash`.
async fn crash_delete(data_dir: &Path, namespace_root: &Path, crash: Crash) {
    std::fs::write(crash_request(namespace_root), crash.point()).expect("request the crash");
    let mut child = KillOnDrop(
        std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args(["--exact", CHILD_TEST, "--nocapture"])
            .env(CHILD_POINT, crash.point())
            .env(CHILD_DATA_DIR, data_dir)
            .env(CHILD_NAMESPACE_ROOT, namespace_root)
            .spawn()
            .expect("start crashing child"),
    );
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.0.try_wait().expect("poll child") {
            break status;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE * 2,
            "the child's delete never reached {crash:?}"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    assert!(status.success(), "the child exited with {status}");
    assert_eq!(
        std::fs::read_to_string(crash_reached(namespace_root)).ok(),
        Some(crash.point().to_owned()),
        "the delete stopped at {crash:?}"
    );
    assert!(
        !crash_request(namespace_root).exists(),
        "the crash request was consumed"
    );
}

/// The crashing child: deletes the target and exits once the delete stops at
/// the requested point, its caller still unanswered.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn space_delete_crash_child() {
    let Ok(point) = std::env::var(CHILD_POINT) else {
        return;
    };
    let data_dir = PathBuf::from(std::env::var_os(CHILD_DATA_DIR).expect("data directory"));
    let reached = crash_reached(Path::new(
        &std::env::var_os(CHILD_NAMESPACE_ROOT).expect("namespace root"),
    ));
    let server = start_with_real_keystore_drain_disabled(&data_dir).await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    let answered = tokio::spawn(async move { delete(&mut svc, TARGET).await });
    let started = Instant::now();
    while !reached.is_file() {
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "the delete never reached {point}"
        );
        assert!(
            !answered.is_finished(),
            "the delete was answered before reaching {point}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        !answered.is_finished(),
        "a delete stopped at {point} is not answered"
    );
    std::process::exit(0);
}

/// Two spaces with one memory each; the target's generation.
async fn seed(data_dir: &Path) -> (SpaceIdentity, u128, u128) {
    let server = start_with_real_keystore_drain_disabled(data_dir).await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    svc.create_space(TARGET, SUBJECT).await;
    svc.create_space(SIBLING, SUBJECT).await;
    let kept = svc
        .encode(TARGET, SUBJECT, "The invoice from the printer is overdue.")
        .await
        .memory_id;
    let sibling = svc
        .encode(SIBLING, SUBJECT, "Lunch is at noon on Fridays.")
        .await
        .memory_id;
    drop(svc);
    server.stop().await;
    let (identity, _) = active_records(data_dir, TARGET, None);
    (identity, kept, sibling)
}

async fn crash_and_restart(crash: Crash) {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let data_dir = data_dir.path();
    let (doomed, kept, sibling) = seed(data_dir).await;
    let namespace_root = namespace_paths(data_dir, NAMESPACE, None)
        .root()
        .to_path_buf();
    let doomed_root = generation_root(data_dir, doomed);
    assert!(doomed_root.is_dir());

    crash_delete(data_dir, &namespace_root, crash).await;

    // What the crash left on disk.
    assert_eq!(
        retire_records(data_dir),
        usize::from(crash.logged()),
        "a SpaceRetire record is synced iff the delete got past its mark"
    );
    let placement = target_placement(data_dir);
    if crash.placement_retiring() {
        assert!(
            matches!(placement, Some(PlacementState::Retiring { .. })),
            "{placement:?}"
        );
    } else {
        assert!(placement.is_none(), "{placement:?}");
    }
    assert_eq!(doomed_root.is_dir(), crash.files_remain());

    // The next boot is never refused; it completes or reverts the delete.
    let server = start_with_real_keystore_drain_disabled(data_dir).await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    assert_eq!(memories(&mut svc, SIBLING).await, [sibling]);
    if crash.logged() {
        assert_space_not_found(&mut svc, TARGET).await;
        let again = delete(&mut svc, TARGET).await;
        assert_eq!((again.existed, again.memories_forgotten), (false, 0));
        svc.create_space(TARGET, SUBJECT).await;
        assert!(memories(&mut svc, TARGET).await.is_empty());
    } else {
        assert_eq!(
            memories(&mut svc, TARGET).await,
            [kept],
            "an unlogged delete loses nothing"
        );
        let deleted = delete(&mut svc, TARGET).await;
        assert_eq!((deleted.existed, deleted.memories_forgotten), (true, 1));
        assert_space_not_found(&mut svc, TARGET).await;
    }
    drop(svc);
    server.stop().await;

    // Replay wrote no record of its own, and the doomed generation is gone.
    assert_eq!(retire_records(data_dir), 1);
    assert!(
        !doomed_root.exists(),
        "the retired generation's files are gone"
    );
    if crash.logged() {
        let (recreated, _) = active_records(data_dir, TARGET, None);
        assert_ne!(
            recreated.generation(),
            doomed.generation(),
            "a re-created space is a new generation"
        );
    } else {
        assert!(target_placement(data_dir).is_none());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_crash_after_the_mark_reverts_the_delete() {
    crash_and_restart(Crash::Marked).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_crash_after_the_record_sync_completes_the_delete() {
    crash_and_restart(Crash::Synced).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_crash_after_the_root_is_destroyed_completes_the_delete() {
    crash_and_restart(Crash::DestroyRoot).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_crash_after_the_repair_intent_completes_the_delete() {
    crash_and_restart(Crash::RepairIntent).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_crash_after_the_placement_completes_the_delete() {
    crash_and_restart(Crash::Placement).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_crash_after_the_files_completes_the_delete() {
    crash_and_restart(Crash::Files).await;
}
