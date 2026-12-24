#![cfg(target_os = "linux")]

mod support_derived;
mod support_harness;

use std::path::Path;
use std::process::Command;
use std::sync::Mutex;
use std::time::Duration;

use brain_core::MemoryId;
use brain_metadata::space_stats::{purge_space_stats, DerivedReadiness, RedbSpaceStats};
use brain_metadata::{MemoryCounts, MetadataDb, RowScope};
use brain_protocol::shared::primitives::EdgeKindWire;
use brain_protocol::{
    Count, ErrorCodeWire, Known, LinkRequest, MemoryGetRequest, MemoryGetResponse,
    MemoryInspectRequest, MemoryInspectResponse, MemoryInspectSectionName, MemoryKindWire,
    MemoryListDirWire, MemoryListPipelineWire, MemoryListRequest, MemoryListResponseFrame,
    MemoryListSortWire, MemoryListTotalWire, MemoryPipelineStageStateWire, MemoryPipelineStageWire,
    MemoryPipelineWire, MemoryRowCounts, RequestBody, ResponseBody, SpaceStateRequest,
    SpaceStateResponse, UnknownReason,
};
use brain_server::config;
use redb::TableDefinition;
use support_derived::{active_records, Client, Space};
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::Layer;

const SPACE: Space = Space::new("tenant_rebuild_open", "records");
const SUBJECT: &str = "archivist";
const TEXT: &str = "The attested archive opens at dawn.";
const RACING_TEXT: &str = "The archivist recorded an amendment.";
const DEADLINE: Duration = Duration::from_secs(20);
const CHILD_DIR: &str = "BRAIN_MEMORIES_REBUILD_OPEN_CHILD_DIR";
const CHILD_FIRST_ID: &str = "BRAIN_MEMORIES_REBUILD_OPEN_FIRST_ID";
const INTERRUPTED: i32 = 42;
const REBUILDING: UnknownReason = UnknownReason::Rebuilding;

async fn start(data: &Path) -> support_harness::Server {
    support_harness::start_with_real_keystore_from_config(
        data,
        support_harness::stub_dispatcher(),
        |config| {
            config.workers.extractor.drain_per_cycle = 0;
            config.workers.auto_edge.enabled = false;
            config.workers.temporal_edge.enabled = false;
        },
    )
    .await
}

struct ScanGate {
    reached: flume::Receiver<()>,
    resume: flume::Sender<()>,
}

type ScanPause = (flume::Sender<()>, flume::Receiver<()>);

struct ParkFirstScan(Mutex<Option<ScanPause>>);

impl<S: tracing::Subscriber> Layer<S> for ParkFirstScan {
    fn on_enter(&self, _: &tracing::span::Id, _: Context<'_, S>) {
        // StatsScanExecutor enters the submitter's span on its dedicated
        // worker before running the scan (machine/stats_scans.rs:103).
        if !std::thread::current()
            .name()
            .is_some_and(|name| name.starts_with("stats-scan-"))
        {
            return;
        }
        let pause = self.0.lock().expect("scan gate").take();
        if let Some((reached, resume)) = pause {
            reached.send(()).expect("test awaits the scan");
            resume
                .recv_timeout(DEADLINE)
                .expect("test resumes the scan");
        }
    }
}

impl ScanGate {
    fn install() -> Self {
        let (observe, reached) = flume::bounded(1);
        let (resume, pause) = flume::bounded(1);
        let subscriber =
            tracing_subscriber::registry().with(ParkFirstScan(Mutex::new(Some((observe, pause)))));
        tracing::subscriber::set_global_default(subscriber).expect("test owns tracing subscriber");
        Self { reached, resume }
    }

    async fn wait(&self) {
        tokio::time::timeout(DEADLINE, self.reached.recv_async())
            .await
            .expect("space open schedules a rebuild")
            .expect("scan worker reaches the gate");
    }

    fn release(self) {
        self.resume.send(()).expect("scan is parked");
    }
}

fn clear_derived_banks(data: &Path, first: u128) {
    let (identity, records) = active_records(data, SPACE, None);
    let db = MetadataDb::open(records).expect("open stopped generation records");
    let scope = RowScope::from_bytes(MemoryId::from_raw(first).namespace().raw(), SPACE.id());
    let txn = db.write_txn().expect("begin cutover fixture transaction");
    purge_space_stats(&txn, scope).expect("remove census and readiness marker");
    MemoryCounts::purge_memory_counts(&txn, scope, identity).expect("remove graph counts");
    for bank in ["__settlement_pipelines", "__settlement_pipelines_inactive"] {
        txn.delete_table(TableDefinition::<(u64, u32), &[u8]>::new(bank))
            .expect("remove pipeline bank");
    }
    txn.commit().expect("commit cutover fixture");
}

fn assert_unpublished_on_disk(data: &Path, first: u128, rebuild_interrupted: bool) {
    use brain_metadata::space_stats::SpaceStatsHeader;

    let (identity, records) = active_records(data, SPACE, None);
    let db = MetadataDb::open(records).expect("open stopped generation records");
    let scope = RowScope::from_bytes(MemoryId::from_raw(first).namespace().raw(), SPACE.id());
    let txn = db.read_txn().expect("begin records snapshot");
    assert_eq!(
        RedbSpaceStats::new(&txn, scope)
            .derived_readiness(identity.generation())
            .expect("read generation readiness"),
        DerivedReadiness::Unpublished,
    );
    let header = SpaceStatsHeader::read_scoped(&txn, scope).expect("read census header");
    if rebuild_interrupted {
        assert!(header.is_none_or(|header| header.ready_bank().is_none()));
    } else {
        assert!(header.is_none());
    }
}

fn list_request() -> MemoryListRequest {
    MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Desc,
        limit: 25,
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
        act_as: SPACE.act_as(SUBJECT),
    }
}

async fn list_page(client: &mut Client, request: MemoryListRequest) -> MemoryListResponseFrame {
    let (_, response) = client.call(RequestBody::MemoryList(request)).await;
    let ResponseBody::MemoryList(page) = response else {
        panic!("MEMORY_LIST: {response:?}");
    };
    assert!(page.next_cursor.is_empty());
    page
}

async fn list(client: &mut Client) -> MemoryListResponseFrame {
    list_page(client, list_request()).await
}

async fn episodic_total(client: &mut Client) -> MemoryListTotalWire {
    let mut request = list_request();
    request.kinds = vec![MemoryKindWire::Episodic];
    list_page(client, request).await.total
}

async fn detail(client: &mut Client, memory_id: u128) -> MemoryGetResponse {
    let (_, response) = client
        .call(RequestBody::MemoryGet(MemoryGetRequest {
            memory_id,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::MemoryGet(detail) = response else {
        panic!("MEMORY_GET: {response:?}");
    };
    detail
}

/// The detail of `memory_id` once the link worker has settled its edge
/// stages. With auto and temporal edges disabled both settle Skipped; until
/// then the durable pipeline still changes.
async fn detail_with_edges_settled(client: &mut Client, memory_id: u128) -> MemoryGetResponse {
    tokio::time::timeout(DEADLINE, async {
        loop {
            let detail = detail(client, memory_id).await;
            let Known::Exact { value } = &detail.pipeline else {
                panic!("a published space reports an exact pipeline: {detail:?}");
            };
            let edges: Vec<_> = value
                .stages
                .iter()
                .filter(|record| {
                    matches!(
                        record.stage,
                        MemoryPipelineStageWire::AutoEdges | MemoryPipelineStageWire::TemporalEdges
                    )
                })
                .map(|record| record.state)
                .collect();
            assert_eq!(edges.len(), 2, "{detail:?}");
            if edges
                .iter()
                .all(|state| *state == MemoryPipelineStageStateWire::Skipped)
            {
                break detail;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the link worker settles disabled edge stages")
}

async fn inspect(client: &mut Client, memory_id: u128) -> MemoryInspectResponse {
    let (_, response) = client
        .call(RequestBody::MemoryInspect(MemoryInspectRequest {
            memory_id,
            section_limit: None,
            as_of: None,
            include: Vec::new(),
            act_as: SPACE.act_as(SUBJECT),
            trace: false,
            limit: None,
            cursors: None,
        }))
        .await;
    let ResponseBody::MemoryInspect(inspect) = response else {
        panic!("MEMORY_INSPECT: {response:?}");
    };
    *inspect
}

async fn state(client: &mut Client) -> SpaceStateResponse {
    let (_, response) = client
        .call(RequestBody::SpaceState(SpaceStateRequest {
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::SpaceState(state) = response else {
        panic!("SPACE_STATE: {response:?}");
    };
    state
}

async fn assert_rebuilding(client: &mut Client, first: u128, expected_len: usize) {
    let list = list(client).await;
    assert_eq!(list.items.len(), expected_len);
    let row = list
        .items
        .iter()
        .find(|row| row.memory_id == first)
        .expect("attested memory is listed");
    assert_eq!(row.space_id, SPACE.id());
    assert_eq!(row.text, TEXT);
    assert_eq!(
        list.total,
        MemoryListTotalWire::Exact {
            value: expected_len as u64,
        }
    );
    assert_eq!(episodic_total(client).await, MemoryListTotalWire::Unknown);
    for row in list.items {
        assert_eq!(row.counts, Known::Unknown { reason: REBUILDING });
        assert_eq!(
            row.pipeline,
            MemoryPipelineWire::Unknown { reason: REBUILDING }
        );
    }

    let mut request = list_request();
    request.pipeline = Some(MemoryListPipelineWire::Processing);
    let (_, response) = client.call(RequestBody::MemoryList(request)).await;
    let ResponseBody::Error(error) = response else {
        panic!("unindexed pipeline filter must refuse: {response:?}");
    };
    assert_eq!(error.code, ErrorCodeWire::InvalidArgument);
    assert_eq!(
        error.details.and_then(|details| details.field).as_deref(),
        Some("pipeline")
    );

    let detail = detail(client, first).await;
    assert_eq!(detail.memory.memory_id, first);
    assert_eq!(detail.memory.text, TEXT);
    assert_eq!(detail.pipeline, Known::Unknown { reason: REBUILDING });
    assert_eq!(detail.memory.counts, Known::Unknown { reason: REBUILDING });
    assert_eq!(
        detail.memory.pipeline,
        MemoryPipelineWire::Unknown { reason: REBUILDING }
    );

    let anatomy = inspect(client, first).await;
    assert_eq!(anatomy.text, TEXT);
    assert!(!anatomy
        .keywords
        .expect("authoritative text is readable")
        .rows
        .is_empty());
    assert_eq!(anatomy.links.total, None);
    for section in [
        MemoryInspectSectionName::Links,
        MemoryInspectSectionName::Indexing,
    ] {
        assert!(anatomy.pending.contains(&section), "{:?}", anatomy.pending);
    }
    let state = state(client).await;
    assert_eq!(state.counts, Known::Unknown { reason: REBUILDING });
    assert_eq!(state.by_kind, Known::Unknown { reason: REBUILDING });
}

async fn interrupt_with_scan_parked(data: &Path, first: u128) {
    let gate = ScanGate::install();
    let server = start(data).await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    list(&mut client).await;
    gate.wait().await;
    assert_rebuilding(&mut client, first, 10).await;
    std::process::exit(INTERRUPTED);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_rebuild_existing_space_reports_unknown_until_publish() {
    if let Some(path) = std::env::var_os(CHILD_DIR) {
        let first = std::env::var(CHILD_FIRST_ID)
            .expect("child memory id")
            .parse()
            .expect("decimal memory id");
        tokio::time::timeout(
            DEADLINE,
            interrupt_with_scan_parked(Path::new(&path), first),
        )
        .await
        .expect("interrupted generation fixture");
        panic!("interrupted generation child must exit");
    }

    let data = tempfile::tempdir().expect("isolated storage");
    let server = start(data.path()).await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client.create_space(SPACE, SUBJECT).await;
    let first = client.encode(SPACE, SUBJECT, TEXT).await.memory_id;
    let mut ids = vec![first];
    for n in 1..10 {
        let text = format!("Attested archive entry number {n}");
        ids.push(client.encode(SPACE, SUBJECT, &text).await.memory_id);
    }
    let (_, response) = client
        .call(RequestBody::Link(LinkRequest {
            source: first,
            target: ids[1],
            kind: EdgeKindWire::Supports,
            weight: 1.0,
            txn_id: None,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    assert!(matches!(response, ResponseBody::Link(_)), "{response:?}");
    let baseline = detail_with_edges_settled(&mut client, first).await;
    assert!(matches!(baseline.pipeline, Known::Exact { ref value } if !value.stages.is_empty()));
    drop(client);
    server.stop().await;

    clear_derived_banks(data.path(), first);
    assert_unpublished_on_disk(data.path(), first, false);
    let child_dir = data.path().to_owned();
    let span = tracing::Span::current();
    let status = tokio::task::spawn_blocking(move || {
        span.in_scope(|| {
            Command::new(std::env::current_exe().expect("current test binary"))
                .args([
                    "--exact",
                    "memories_rebuild_existing_space_reports_unknown_until_publish",
                    "--nocapture",
                ])
                .env(CHILD_DIR, child_dir)
                .env(CHILD_FIRST_ID, first.to_string())
                .status()
                .expect("run crash fixture")
        })
    })
    .await
    .expect("join crash fixture");
    assert_eq!(
        status.code(),
        Some(INTERRUPTED),
        "child must exit with a scan in progress"
    );
    assert_unpublished_on_disk(data.path(), first, true);

    let gate = ScanGate::install();
    let server = start(data.path()).await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    list(&mut client).await;
    gate.wait().await;
    assert_rebuilding(&mut client, first, 10).await;
    let racing = client.encode(SPACE, SUBJECT, RACING_TEXT).await.memory_id;
    ids.push(racing);
    assert_rebuilding(&mut client, first, 11).await;
    gate.release();

    let (counts, by_kind) = tokio::time::timeout(DEADLINE, async {
        loop {
            let view = state(&mut client).await;
            match (view.counts, view.by_kind) {
                (Known::Exact { value: counts }, Known::Exact { value: by_kind }) => {
                    break (counts, by_kind);
                }
                (Known::Unknown { reason: REBUILDING }, Known::Unknown { reason: REBUILDING }) => {}
                mixed => panic!("census counts and kinds must publish together: {mixed:?}"),
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("resumed rebuild publishes");
    let exact = |value| Count::Exact { value };
    assert_eq!(counts.memories, exact(11));
    assert_eq!(counts.statements, exact(0));
    assert_eq!(counts.forgotten, exact(0));
    assert_eq!(by_kind.episodic, exact(11));
    assert_eq!(by_kind.semantic, exact(0));
    assert_eq!(by_kind.consolidated, exact(0));

    let page = list(&mut client).await;
    assert_eq!(page.total, MemoryListTotalWire::Exact { value: 11 });
    assert_eq!(
        episodic_total(&mut client).await,
        MemoryListTotalWire::Exact { value: 11 }
    );
    let expected_peer = ids[1];
    let mut actual = page
        .items
        .iter()
        .map(|row| row.memory_id)
        .collect::<Vec<_>>();
    actual.sort_unstable();
    ids.sort_unstable();
    assert_eq!(actual, ids);
    for row in &page.items {
        assert_eq!(
            row.counts,
            Known::Exact {
                value: MemoryRowCounts {
                    statements: 0,
                    entities: 0,
                    people: 0,
                    relations: 0,
                    links_in: u64::from(row.memory_id == expected_peer),
                    links_out: u64::from(row.memory_id == first),
                },
            }
        );
        assert!(
            !matches!(row.pipeline, MemoryPipelineWire::Unknown { .. }),
            "{row:?}"
        );
    }

    let published = detail(&mut client, first).await;
    assert_eq!(published.lsn, baseline.lsn);
    assert_eq!(published.pipeline, baseline.pipeline);
    let racing_detail = detail(&mut client, racing).await;
    assert_eq!(racing_detail.memory.text, RACING_TEXT);
    assert!(
        matches!(racing_detail.pipeline, Known::Exact { ref value } if !value.stages.is_empty())
    );

    let anatomy = inspect(&mut client, first).await;
    assert!(!anatomy.pending.contains(&MemoryInspectSectionName::Links));
    assert!(!anatomy
        .pending
        .contains(&MemoryInspectSectionName::Indexing));
    assert_eq!(anatomy.links.total, Some(1));
    assert_eq!(anatomy.links.rows.len(), 1);
    assert_eq!(anatomy.links.rows[0].peer, expected_peer);
    drop(client);
    server.stop().await;
}
