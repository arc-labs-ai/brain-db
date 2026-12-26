#![cfg(target_os = "linux")]

use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use brain_protocol::{
    Count, EdgeDirectionWire, EdgeKindWire, EncodeRequest, Known, LinkRequest, MemoryGetRequest,
    MemoryInspectRequest, MemoryListDirWire, MemoryListPipelineWire, MemoryListRequest,
    MemoryListResponseFrame, MemoryListSortWire, MemoryListStateWire, MemoryListTotalWire,
    MemoryPipelineCauseWire, MemoryPipelineStageStateWire, MemoryPipelineStageWire,
    MemorySimilarRequest, MemorySimilarResponse, RequestBody, ResponseBody, SessionCreateRequest,
    SessionGetRequest, SpaceCreateRequest, SpaceStateRequest, WaitMode,
};
use brain_server::config;
use support_derived::{Client, Space};
use support_harness::{start_with_real_keystore_from_config, KeywordDispatcher};
use tokio::time::timeout;

mod support_derived;
mod support_harness;

const SPARSE: Space = Space::new("tenant_read_profile", "sparse");
const DENSE: Space = Space::new(SPARSE.namespace, "dense");
const SUBJECT: &str = "reader";
const SESSION: u64 = (1 << 53) + 1;
const MAX_PAGE: u32 = 100;
const VISIT_BUDGET: usize = 3;
const SAMPLES: usize = 100;
const DEADLINE: Duration = Duration::from_secs(30);

async fn round_trip(client: &mut Client, request: RequestBody) -> (Duration, ResponseBody) {
    let start = Instant::now();
    let (_, body) = timeout(DEADLINE, client.call(request))
        .await
        .expect("native operation deadline");
    (start.elapsed(), body)
}

fn rss_kib() -> u64 {
    let status = fs::read_to_string("/proc/self/status").expect("read process status");
    let rss = status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .expect("VmRSS present");
    let (amount, unit) = rss.trim().split_once(' ').expect("VmRSS has units");
    assert_eq!(unit.trim(), "kB");
    amount.parse().expect("numeric VmRSS")
}

fn p99_ns(samples: &mut [Duration]) -> u128 {
    samples.sort_unstable();
    samples[(samples.len() * 99).div_ceil(100) - 1].as_nanos()
}

async fn sample(
    client: &mut Client,
    space: Space,
    read: &str,
    request: RequestBody,
) -> ResponseBody {
    let (_, expected) = round_trip(client, request.clone()).await;
    assert!(
        !matches!(expected, ResponseBody::Error(_)),
        "{read}: {expected:?}"
    );
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let (elapsed, body) = round_trip(client, request.clone()).await;
        assert!(!matches!(body, ResponseBody::Error(_)), "{read}: {body:?}");
        assert_eq!(
            std::mem::discriminant(&body),
            std::mem::discriminant(&expected)
        );
        samples.push(elapsed);
    }
    println!(
        "read_profile tier={} read={read} samples={SAMPLES} p99_ns={} rss_kib={}",
        space.name,
        p99_ns(&mut samples),
        rss_kib(),
    );
    expected
}

fn list_request(space: Space) -> MemoryListRequest {
    MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Asc,
        limit: MAX_PAGE,
        cursor: Vec::new(),
        kinds: Vec::new(),
        q: None,
        state: MemoryListStateWire::Current,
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

async fn list(
    client: &mut Client,
    space: Space,
    read: &str,
    request: MemoryListRequest,
) -> MemoryListResponseFrame {
    let body = sample(client, space, read, RequestBody::MemoryList(request)).await;
    let ResponseBody::MemoryList(page) = body else {
        panic!("{read}: {body:?}");
    };
    assert!(page.items.iter().all(|row| row.space_id == space.id()));
    page
}

fn assert_complete(page: &MemoryListResponseFrame, expected: &[u128]) {
    assert_eq!(
        page.items
            .iter()
            .map(|row| row.memory_id)
            .collect::<Vec<_>>(),
        expected,
    );
    assert!(page.next_cursor.is_empty());
    assert_eq!(page.scanned_through, None);
}

async fn stats(client: &mut Client, space: Space, live: usize, forgotten: u64) {
    let body = sample(
        client,
        space,
        "space-state",
        RequestBody::SpaceState(SpaceStateRequest {
            act_as: space.act_as(SUBJECT),
        }),
    )
    .await;
    let ResponseBody::SpaceState(state) = body else {
        panic!("SPACE_STATE: {body:?}");
    };
    let Known::Exact { value } = state.counts else {
        panic!("census unavailable: {:?}", state.counts);
    };
    assert_eq!(value.memories, Count::Exact { value: live as u64 });
    assert_eq!(value.forgotten, Count::Exact { value: forgotten });
}

async fn similar(client: &mut Client, space: Space, seed: u128) -> MemorySimilarResponse {
    let body = sample(
        client,
        space,
        "similar",
        RequestBody::MemorySimilar(MemorySimilarRequest {
            memory_id: seed,
            limit: Some(MAX_PAGE),
            min_score: Some(0.75),
            same_speaker: false,
            act_as: space.act_as(SUBJECT),
        }),
    )
    .await;
    let ResponseBody::MemorySimilar(result) = body else {
        panic!("MEMORY_SIMILAR: {body:?}");
    };
    assert!(result.items.iter().all(|item| {
        item.memory.space_id == space.id() && item.memory.memory_id != seed && item.score >= 0.75
    }));
    result
}

async fn seed(client: &mut Client, space: Space, count: usize) -> Vec<u128> {
    let (_, response) = round_trip(
        client,
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: space.act_as(SUBJECT),
            // The namespace registers no provider key, so an extracting space
            // would report every memory's extraction as failed.
            extraction: brain_protocol::ExtractionMode::Disabled,
        }),
    )
    .await;
    let ResponseBody::SpaceCreate(created) = response else {
        panic!("SPACE_CREATE: {response:?}");
    };
    assert!(created.created);
    assert_eq!(created.space, space.name);
    assert_eq!(created.memory_count, 0);

    let (_, response) = round_trip(
        client,
        RequestBody::SessionCreate(SessionCreateRequest {
            session_id: SESSION,
            title: Some("Catalogue review".into()),
            act_as: space.act_as(SUBJECT),
        }),
    )
    .await;
    assert!(matches!(response, ResponseBody::SessionCreate(created) if created.created));

    let mut ids = Vec::with_capacity(count);
    for index in 0..count {
        let (_, response) = round_trip(
            client,
            RequestBody::Encode(EncodeRequest {
                source_context: Some(support_harness::creator_context(
                    if index < 2 { "archivist" } else { "editor" },
                    &format!("cedar entry {index}"),
                )),
                text: format!("cedar entry {index}"),
                session_id: if index < 2 { SESSION } else { 0 },
                txn_id: None,
                act_as: space.act_as(SUBJECT),
                wait: WaitMode::Ack,
                allow_duplicates: true,
            }),
        )
        .await;
        let ResponseBody::Encode(ack) = response else {
            panic!("ENCODE {index}: {response:?}");
        };
        assert_eq!(ack.space_id, space.id());
        assert!(!ack.was_deduplicated && ack.memory_id != 0);
        ids.push(ack.memory_id);
    }

    let outgoing = ids[1..].iter().map(|&target| (ids[0], target));
    for (source, target) in outgoing.chain([(ids[1], ids[0])]) {
        let (_, response) = round_trip(
            client,
            RequestBody::Link(LinkRequest {
                source,
                target,
                kind: EdgeKindWire::Supports,
                weight: 1.0,
                txn_id: None,
                act_as: space.act_as(SUBJECT),
            }),
        )
        .await;
        assert!(matches!(response, ResponseBody::Link(_)), "{response:?}");
    }
    ids
}

async fn complete_reads(client: &mut Client, space: Space, ids: &[u128]) {
    let all = list_request(space);
    let page = list(client, space, "list-native-max", all.clone()).await;
    assert_complete(&page, ids);
    assert_eq!(
        page.total,
        MemoryListTotalWire::Exact {
            value: ids.len() as u64
        }
    );
    stats(client, space, page.items.len(), 0).await;

    let first = list(
        client,
        space,
        "list-one",
        MemoryListRequest {
            limit: 1,
            ..all.clone()
        },
    )
    .await;
    assert_eq!(first.items.len(), 1);
    assert_eq!(first.items[0].memory_id, ids[0]);
    assert!(!first.next_cursor.is_empty());
    assert_eq!(first.scanned_through, None);
    let rest = list(
        client,
        space,
        "list-resume",
        MemoryListRequest {
            cursor: first.next_cursor,
            ..all.clone()
        },
    )
    .await;
    assert_complete(&rest, &ids[1..]);

    for (name, filter, expected) in [
        (
            "list-speaker",
            MemoryListRequest {
                speaker: Some("archivist".into()),
                ..all.clone()
            },
            &ids[..2],
        ),
        (
            "list-session",
            MemoryListRequest {
                session: Some(SESSION),
                ..all.clone()
            },
            &ids[..2],
        ),
        (
            "list-ids",
            MemoryListRequest {
                ids: vec![ids[1]],
                ..all.clone()
            },
            &ids[1..2],
        ),
        (
            "list-entity-absent",
            MemoryListRequest {
                entity: Some([0xff; 16]),
                ..all.clone()
            },
            &ids[..0],
        ),
        (
            "list-pipeline-zero-match",
            MemoryListRequest {
                pipeline: Some(MemoryListPipelineWire::Failed),
                ..all
            },
            &ids[..0],
        ),
    ] {
        let page = list(client, space, name, filter).await;
        assert_complete(&page, expected);
    }

    let body = sample(
        client,
        space,
        "session-get",
        RequestBody::SessionGet(SessionGetRequest {
            session_id: SESSION,
            act_as: space.act_as(SUBJECT),
        }),
    )
    .await;
    let ResponseBody::SessionGet(session) = body else {
        panic!("SESSION_GET: {body:?}");
    };
    assert_eq!(session.session_id, SESSION);
    assert_eq!(session.title.as_deref(), Some("Catalogue review"));
    assert_eq!(session.memory_count, 2);

    let peers = similar(client, space, ids[0]).await;
    assert!(!peers.incomplete);
    let mut actual = peers
        .items
        .iter()
        .map(|item| item.memory.memory_id)
        .collect::<Vec<_>>();
    actual.sort_unstable();
    let mut expected = ids[1..].to_vec();
    expected.sort_unstable();
    assert_eq!(actual, expected);

    for (label, limit) in [
        ("anatomy-one", 1),
        ("anatomy-fixture-max", ids.len() as u32),
    ] {
        let body = sample(
            client,
            space,
            label,
            RequestBody::MemoryInspect(MemoryInspectRequest {
                memory_id: ids[0],
                section_limit: Some(limit),
                as_of: None,
                include: Vec::new(),
                act_as: space.act_as(SUBJECT),
                trace: false,
                limit: None,
                cursors: None,
            }),
        )
        .await;
        let ResponseBody::MemoryInspect(anatomy) = body else {
            panic!("MEMORY_INSPECT: {body:?}");
        };
        let outgoing = ids.len() - 1;
        assert_eq!(anatomy.memory_id, ids[0]);
        let (returned_outgoing, returned_incoming): (Vec<_>, Vec<_>) = anatomy
            .links
            .rows
            .iter()
            .partition(|edge| edge.direction == EdgeDirectionWire::Outgoing);
        assert_eq!(returned_outgoing.len(), outgoing.min(limit as usize));
        assert_eq!(returned_incoming.len(), 1);
        assert_eq!(returned_incoming[0].peer, ids[1]);
        assert_eq!(anatomy.links.total, Some(ids.len() as u64));
        assert_eq!(anatomy.links.truncated, outgoing > limit as usize);
    }
}

async fn bounded_reads(client: &mut Client, space: Space, ids: &[u128]) {
    let all = list_request(space);
    let prefix = list(client, space, "list-visit-cap", all.clone()).await;
    assert_eq!(
        prefix
            .items
            .iter()
            .map(|row| row.memory_id)
            .collect::<Vec<_>>(),
        &ids[..VISIT_BUDGET],
    );
    assert!(!prefix.next_cursor.is_empty());
    assert_eq!(
        prefix.total,
        MemoryListTotalWire::Exact {
            value: ids.len() as u64
        }
    );
    let boundary = Some(prefix.items[VISIT_BUDGET - 1].ingested_at);
    assert_eq!(prefix.scanned_through, boundary);

    let miss = list(
        client,
        space,
        "pipeline-zero-match-visit-cap",
        MemoryListRequest {
            pipeline: Some(MemoryListPipelineWire::Failed),
            ..all
        },
    )
    .await;
    assert!(miss.items.is_empty());
    assert_eq!(miss.total, MemoryListTotalWire::Unknown);
    assert!(!miss.next_cursor.is_empty());
    assert_eq!(miss.scanned_through, boundary);

    let peers = similar(client, space, ids[0]).await;
    assert!(peers.incomplete);
    assert!(!peers.items.is_empty());
    assert!(peers.items.len() <= VISIT_BUDGET);
    println!(
        "read_profile tier={} timeline_visits={VISIT_BUDGET} similar_hits={} similar_incomplete={}",
        space.name,
        peers.items.len(),
        peers.incomplete,
    );
}

fn seed_terminal_pipeline(path: &Path, space: Space, memory: u128) {
    use brain_metadata::{
        apply_transition, FailureCause, Obligation, ProgressChange, Stage, Transition, WriteKey,
    };

    let (_, path) = support_derived::active_records(path, space, None);
    let db = brain_metadata::MetadataDb::open(path).expect("fixture records");
    let status = brain_metadata::read_status(&db.read_txn().expect("fixture read")).unwrap();
    let lsn = status.accepted_write_lsn() + 1_000;
    let txn = db.write_txn().expect("fixture write");
    let root = WriteKey::new(lsn, 0);
    txn.open_table(redb::TableDefinition::<[u8; 16], (u64, u32)>::new(
        "__space_settlement_memory_writes",
    ))
    .unwrap()
    .insert(memory.to_be_bytes(), (root.lsn(), root.member()))
    .unwrap();
    let extraction = Obligation::new(Stage::Extraction, memory.to_be_bytes(), lsn);
    let lexical = Obligation::new(Stage::LexicalPublication, memory.to_be_bytes(), lsn);
    for (offset, change) in [
        ProgressChange::Accept {
            obligations: vec![extraction, lexical],
        },
        ProgressChange::Skip(lexical),
        ProgressChange::Start(extraction),
        ProgressChange::Fail {
            obligation: extraction,
            cause: FailureCause::PermanentProviderFailure,
        },
    ]
    .into_iter()
    .enumerate()
    {
        let offset = offset as u64;
        apply_transition(
            &txn,
            Transition::new(
                brain_metadata::OperationKey::wal_member(WriteKey::new(lsn + offset, 0)),
                root,
                change,
            )
            .with_event_time(100 + offset),
        )
        .expect("fixture progress");
    }
    txn.commit().expect("commit fixture progress");
}

async fn assert_terminal_pipeline(client: &mut Client, memory: u128) {
    let body = sample(
        client,
        SPARSE,
        "detail-provider-failure",
        RequestBody::MemoryGet(MemoryGetRequest {
            memory_id: memory,
            act_as: SPARSE.act_as(SUBJECT),
        }),
    )
    .await;
    let ResponseBody::MemoryGet(detail) = body else {
        panic!("MEMORY_GET: {body:?}");
    };
    assert_eq!(detail.memory.memory_id, memory);
    let Known::Exact { value } = detail.pipeline else {
        panic!("expected durable pipeline projection");
    };
    assert!(!value.settled);
    assert!(value.stages.iter().any(|stage| {
        stage.stage == MemoryPipelineStageWire::Extraction
            && stage.state
                == MemoryPipelineStageStateWire::Failed {
                    cause: MemoryPipelineCauseWire::PermanentProviderFailure,
                }
    }));
    assert!(value.stages.iter().any(|stage| {
        stage.stage == MemoryPipelineStageWire::LexicalPublication
            && stage.state == MemoryPipelineStageStateWire::Skipped
    }));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_reads_scale_counts_and_latency() {
    let data = tempfile::tempdir().expect("isolated real keystore and store");
    let dispatcher = KeywordDispatcher::new(&[("cedar", 1)], [0x31; 16]);
    let server = start_with_real_keystore_from_config(data.path(), dispatcher.clone(), |cfg| {
        cfg.workers.auto_edge.enabled = false;
        cfg.workers.temporal_edge.enabled = false;
    })
    .await;
    let mut client = Client::connect(&server, &[SPARSE.namespace]).await;
    let sparse = seed(&mut client, SPARSE, 5).await;
    let dense = seed(&mut client, DENSE, 20).await;
    assert_eq!(sparse.len() + dense.len(), 25);

    println!(
        "read_profile source=candidate_working_tree base_commit={} fixture_memories=25 concurrency=1",
        env!("BRAIN_BUILD_COMMIT"),
    );
    let calls_before = dispatcher.calls_matching(|text| text.starts_with("cedar entry "));
    complete_reads(&mut client, SPARSE, &sparse).await;
    complete_reads(&mut client, DENSE, &dense).await;
    let calls_after = dispatcher.calls_matching(|text| text.starts_with("cedar entry "));
    assert_eq!(calls_before, calls_after);
    println!(
        "read_profile seed_text_dispatch_calls_during_reads={}",
        calls_after - calls_before
    );
    let forgotten = dense[dense.len() - 1];
    client.forget(DENSE, SUBJECT, forgotten).await;
    let page = list(&mut client, DENSE, "list-after-forget", list_request(DENSE)).await;
    assert_complete(&page, &dense[..dense.len() - 1]);
    drop(client);
    server.stop().await;
    let terminal = sparse[sparse.len() - 1];
    seed_terminal_pipeline(data.path(), SPARSE, terminal);

    let server =
        support_harness::start_with_real_keystore_from_config(data.path(), dispatcher, |cfg| {
            cfg.memory = toml::from_str("list_visit_budget = 3\nforget_grace = 0")
                .expect("bounded memory reads with expired forget grace");
        })
        .await;
    let mut client = Client::connect(&server, &[SPARSE.namespace]).await;
    let forgotten_page = list(
        &mut client,
        DENSE,
        "forgotten-after-cutoff",
        MemoryListRequest {
            state: MemoryListStateWire::Forgotten,
            ids: vec![forgotten],
            ..list_request(DENSE)
        },
    )
    .await;
    assert_complete(&forgotten_page, &[]);
    stats(&mut client, DENSE, page.items.len(), 0).await;
    assert_terminal_pipeline(&mut client, terminal).await;
    bounded_reads(&mut client, SPARSE, &sparse).await;
    bounded_reads(&mut client, DENSE, &dense[..dense.len() - 1]).await;

    drop(client);
    server.stop().await;
    data.close().expect("remove fixture data");
}
