//! A created space's derived-index records survive a crash between their WAL
//! sync and their apply.
//!
//! A link batch (`0x69`) and an entity-vector batch (`0x6A`) are each
//! committed as one WAL record by the space's write lane. A process that dies
//! after the record syncs and before it applies replays it on the next boot,
//! exactly once: the edges and vectors appear, their queues empty, and no
//! second record is written. The work hints that lead the workers to a space
//! are durable, so work queued before a crash is found again after it.
//!
//! Each crash is a child process of this test binary that stops at the
//! post-sync hook and exits there.

#![cfg(all(target_os = "linux", feature = "wal-crash-test-hooks"))]

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::EdgeKind;
use brain_metadata::SpaceWork;
use brain_protocol::{LifecycleStage, ResolutionOutcomeWire};
use brain_storage::wal::WalRecordKind;

use brain_server::config;

mod support_derived;
mod support_harness;

use brain_server::shard::ShardSpawnConfig;
use support_derived::{
    active_records, calibrate, control_store, declare_fixture_vocabulary, edges_from,
    embed_queue_len, entity_vectors, hint_pending, link_queue_len, only_event, open_copy,
    wal_batches, Client, Space, Subscription, ORTHOGONAL, POLL_DEADLINE, POLL_INTERVAL,
};
use support_harness::{
    start_with_real_keystore_with_dispatcher,
    start_with_real_keystore_with_dispatcher_drain_disabled,
    start_with_real_keystore_with_dispatcher_paused_after_sync, KeywordDispatcher,
};

const NAMESPACE: &str = "tenant_space_derived_replay";
const TARGET: Space = Space::new(NAMESPACE, "space-target");
const SUBJECT: &str = "end-user-1";
const MODEL: [u8; 16] = [0x6A; 16];
const KEYWORDS: &[(&str, usize)] = &[("invoice", 0), ("acme", 1)];
const FIRST: &str = "The invoice from the printer is overdue.";
const SECOND: &str = "The invoice from the printer is still overdue.";
const ACME: &str = "Acme Corporation";
/// Shares Acme's keyword and part of its spelling: found by vector only.
const ACME_VARIANT: &str = "Acme Corp Inc";

/// `<phase>:<data dir>` for the child that crashes after one sync.
const CHILD_ENV: &str = "BRAIN_DERIVED_REPLAY_CHILD";
const CHILD_TEST: &str = "derived_replay_crash_child";
const MARKER: &str = "derived-replay.marker";

fn keyword_dispatcher() -> Arc<KeywordDispatcher> {
    KeywordDispatcher::new(KEYWORDS, MODEL)
}

/// What the crashing child does before its first synced space write stops it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Crash {
    /// ENCODE the second memory into the target, extraction undrained.
    Encode,
    /// Nothing: the memory embedder embeds the queued memories, extraction
    /// undrained.
    MemoryVectors,
    /// Nothing: the link worker links the queued memories, extraction
    /// undrained.
    Links,
    /// Nothing: the extractor's entity phase embeds the queued entities.
    EntityVectors,
}

impl Crash {
    const ALL: [Self; 4] = [
        Self::Encode,
        Self::MemoryVectors,
        Self::Links,
        Self::EntityVectors,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Encode => "encode",
            Self::MemoryVectors => "memory-vectors",
            Self::Links => "links",
            Self::EntityVectors => "entity-vectors",
        }
    }

    fn configure(self) -> fn(ShardSpawnConfig) -> ShardSpawnConfig {
        match self {
            Self::Encode | Self::MemoryVectors | Self::Links => {
                ShardSpawnConfig::with_fixture_extractor_drain_disabled
            }
            Self::EntityVectors => |config| config,
        }
    }
}

struct KillOnDrop(std::process::Child);

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Run the child over `data_dir` until its first synced space write.
async fn crash_after_sync(data_dir: &Path, crash: Crash) {
    let marker = data_dir.join(MARKER);
    let _ = std::fs::remove_file(&marker);
    let mut child = KillOnDrop(
        std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args(["--exact", CHILD_TEST, "--nocapture"])
            .env(
                CHILD_ENV,
                format!("{}:{}", crash.name(), data_dir.display()),
            )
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
            "the child never reached a synced write"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    };
    assert!(status.success(), "the child exited with {status}");
    assert!(marker.is_file(), "the child stopped after a synced write");
}

/// The crashing child: boots paused after the first synced space write, makes
/// that write happen, and exits once it has synced.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn derived_replay_crash_child() {
    let Ok(spec) = std::env::var(CHILD_ENV) else {
        return;
    };
    let (phase, data_dir) = spec.split_once(':').expect("phase:data dir");
    let crash = Crash::ALL
        .into_iter()
        .find(|crash| crash.name() == phase)
        .expect("a known phase");
    let data_dir = Path::new(data_dir);
    let marker = data_dir.join(MARKER);
    let server = start_with_real_keystore_with_dispatcher_paused_after_sync(
        data_dir,
        &marker,
        keyword_dispatcher(),
        crash.configure(),
    )
    .await;
    if crash == Crash::Encode {
        let mut svc = Client::connect(&server, &[NAMESPACE]).await;
        tokio::spawn(async move {
            svc.encode(TARGET, SUBJECT, SECOND).await;
        });
    }
    let started = Instant::now();
    while !marker.is_file() {
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "no space write synced in phase {phase}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    std::process::exit(0);
}

/// Poll copies of the control store until `space`'s `kind` hint is clear:
/// the worker found the queue empty.
async fn wait_hint_cleared(data_dir: &Path, scratch: &Path, kind: SpaceWork) {
    let control = control_store(data_dir, NAMESPACE, Some(scratch));
    let started = Instant::now();
    loop {
        if open_copy(&control, scratch).is_some_and(|db| !hint_pending(&db, TARGET, kind)) {
            return;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "the {kind:?} hint never cleared"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

fn hint_is_pending(data_dir: &Path, kind: SpaceWork) -> bool {
    let control = brain_metadata::MetadataDb::open(control_store(data_dir, NAMESPACE, None))
        .expect("open control store");
    hint_pending(&control, TARGET, kind)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_link_record_synced_before_a_crash_replays_once() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let scratch = tempfile::tempdir().expect("scratch for store copies");

    // The first memory is linked (with nothing) before any crash.
    let a = {
        let server = start_with_real_keystore_with_dispatcher_drain_disabled(
            data_dir.path(),
            keyword_dispatcher(),
        )
        .await;
        let mut svc = Client::connect(&server, &[NAMESPACE]).await;
        svc.create_space(TARGET, SUBJECT).await;
        let mut events = Subscription::open(&server, TARGET).await;
        let a = svc.encode(TARGET, SUBJECT, FIRST).await.memory_id;
        let seen = events.link_events(&[a]).await;
        assert_eq!(only_event(&seen, a, LifecycleStage::AutoEdges).count, 0);
        assert_eq!(only_event(&seen, a, LifecycleStage::TemporalEdges).count, 0);
        drop(svc);
        server.stop().await;
        a
    };
    calibrate(data_dir.path(), &[TARGET], MODEL, ORTHOGONAL);
    assert_eq!(
        wal_batches(data_dir.path(), WalRecordKind::SpaceLink).len(),
        1
    );

    // The second memory's encode syncs and the process dies: its embedding,
    // which queues its link, waits under a hint that survived the crash.
    crash_after_sync(data_dir.path(), Crash::Encode).await;
    assert!(hint_is_pending(data_dir.path(), SpaceWork::MemoryVectors));

    // The next process replays the encode, finds the space by its hint, and
    // dies once the memory's vector record syncs: its link waits under a hint
    // marked before that record.
    crash_after_sync(data_dir.path(), Crash::MemoryVectors).await;
    assert!(hint_is_pending(data_dir.path(), SpaceWork::Links));

    // The next process replays the vector record, finds the space by its
    // hint, and dies once the link record syncs.
    crash_after_sync(data_dir.path(), Crash::Links).await;
    let batches = wal_batches(data_dir.path(), WalRecordKind::SpaceLink);
    assert_eq!(batches.len(), 2, "the second memory's link record synced");
    assert!(batches.values().all(|records| *records == 1));
    let (identity, records) = active_records(data_dir.path(), TARGET, None);
    {
        let db = brain_metadata::MetadataDb::open(&records).expect("open records");
        assert_eq!(link_queue_len(&db), 1, "the synced link was never applied");
        assert!(edges_from(&db, a, EdgeKind::SimilarTo).is_empty());
    }

    // A clean boot replays the link record; the worker then finds nothing
    // left to link and clears the hint.
    let server = start_with_real_keystore_with_dispatcher_drain_disabled(
        data_dir.path(),
        keyword_dispatcher(),
    )
    .await;
    wait_hint_cleared(data_dir.path(), scratch.path(), SpaceWork::Links).await;
    server.stop().await;

    assert_eq!(
        wal_batches(data_dir.path(), WalRecordKind::SpaceLink),
        batches,
        "replay writes no record"
    );
    let db = brain_metadata::MetadataDb::open(&records).expect("open records");
    assert_eq!(link_queue_len(&db), 0);
    let b = {
        let similar = edges_from(&db, a, EdgeKind::SimilarTo);
        assert_eq!(similar.len(), 1, "A and B are similar: {similar:?}");
        similar[0]
    };
    assert_eq!(edges_from(&db, b, EdgeKind::SimilarTo), [a]);
    assert_eq!(edges_from(&db, a, EdgeKind::FollowedBy), [b]);
    let txn = db.read_txn().expect("read records");
    for batch in batches.keys() {
        assert!(
            brain_metadata::read_space_link_receipt(&txn, identity, *batch)
                .expect("read link receipt")
                .is_some(),
            "every synced batch holds its receipt"
        );
    }
    drop(txn);
    drop(db);

    // A further boot replays nothing twice.
    let server = start_with_real_keystore_with_dispatcher_drain_disabled(
        data_dir.path(),
        keyword_dispatcher(),
    )
    .await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    let mut events = Subscription::open(&server, TARGET).await;
    let c = svc
        .encode(TARGET, SUBJECT, "A lunch order.")
        .await
        .memory_id;
    let seen = events.link_events(&[c]).await;
    assert_eq!(only_event(&seen, c, LifecycleStage::AutoEdges).count, 0);
    // C follows B in the session, on whatever topic.
    assert_eq!(only_event(&seen, c, LifecycleStage::TemporalEdges).count, 1);
    drop(svc);
    server.stop().await;
    let db = brain_metadata::MetadataDb::open(&records).expect("open records");
    assert_eq!(edges_from(&db, a, EdgeKind::SimilarTo), [b]);
    assert_eq!(edges_from(&db, b, EdgeKind::SimilarTo), [a]);
    assert_eq!(
        wal_batches(data_dir.path(), WalRecordKind::SpaceLink).len(),
        3,
        "only the new memory's batch was written"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_entity_vector_record_synced_before_a_crash_replays_once() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let scratch = tempfile::tempdir().expect("scratch for store copies");

    // The entity is created while the embedder fails, so it waits for its
    // vector under its hint.
    let (acme, organization) = {
        let dispatcher = keyword_dispatcher();
        dispatcher.set_failing(true);
        let server = start_with_real_keystore_with_dispatcher(data_dir.path(), dispatcher).await;
        let mut svc = Client::connect(&server, &[NAMESPACE]).await;
        svc.create_space(TARGET, SUBJECT).await;
        let organization = declare_fixture_vocabulary(&server, TARGET, SUBJECT)
            .await
            .organization;
        let acme = svc.create_entity(TARGET, SUBJECT, organization, ACME).await;
        drop(svc);
        server.stop().await;
        (acme, organization)
    };
    assert!(hint_is_pending(data_dir.path(), SpaceWork::EntityVectors));

    // The next process finds the entity by its hint, embeds it, and dies once
    // the vector record syncs.
    crash_after_sync(data_dir.path(), Crash::EntityVectors).await;
    let batches = wal_batches(data_dir.path(), WalRecordKind::SpaceEntityVectors);
    assert_eq!(batches.len(), 1, "the vector record synced");
    let (identity, records) = active_records(data_dir.path(), TARGET, None);
    {
        let db = brain_metadata::MetadataDb::open(&records).expect("open records");
        assert_eq!(
            entity_vectors(&db),
            0,
            "the synced vector was never applied"
        );
        assert_eq!(embed_queue_len(&db), 1);
    }
    calibrate(data_dir.path(), &[TARGET], MODEL, ORTHOGONAL);

    // A clean boot replays the record: tier 3 lists the entity by its vector
    // at once, and the entity phase embeds nothing.
    let dispatcher = keyword_dispatcher();
    let server =
        start_with_real_keystore_with_dispatcher(data_dir.path(), dispatcher.clone()).await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    let answer = svc.resolve(TARGET, ACME_VARIANT, organization).await;
    assert_eq!(
        (answer.outcome, answer.tier, answer.candidate_ids),
        (ResolutionOutcomeWire::Ambiguous, 3, vec![acme]),
        "the replayed vector answers"
    );
    wait_hint_cleared(data_dir.path(), scratch.path(), SpaceWork::EntityVectors).await;
    assert!(
        !dispatcher.embedded().iter().any(|text| text.contains(ACME)),
        "the replayed entity is not embedded again"
    );
    drop(svc);
    server.stop().await;

    assert_eq!(
        wal_batches(data_dir.path(), WalRecordKind::SpaceEntityVectors),
        batches,
        "replay writes no record"
    );
    let db = brain_metadata::MetadataDb::open(&records).expect("open records");
    assert_eq!(entity_vectors(&db), 1);
    assert_eq!(embed_queue_len(&db), 0);
    let txn = db.read_txn().expect("read records");
    let batch = *batches.keys().next().expect("one batch");
    assert!(
        brain_metadata::read_space_entity_vectors_receipt(&txn, identity, batch)
            .expect("read vector receipt")
            .is_some()
    );
}
