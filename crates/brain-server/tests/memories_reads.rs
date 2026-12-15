#![cfg(target_os = "linux")]
#![allow(
    clippy::duplicate_mod,
    reason = "standalone list tests and recall fixture support each own their harness module"
)]

#[path = "space_memory_list.rs"]
mod space_memory_list;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_list_tcp_uses_configured_visit_budget() {
    space_memory_list::check_configured_memory_list_budget().await;
}

#[allow(dead_code, unused_imports)]
mod support_304;
mod support_derived;
mod support_exchange;
mod support_harness;
mod support_occurrence;

use brain_protocol::ops::memory::MemoryListStateWire;
use brain_protocol::{EncodeRequest, ErrorCodeWire, MemoryKindWire, RequestBody, ResponseBody};
use brain_server::config;
use support_derived::{Client, Space, Subscription};
use support_occurrence::{SIBLING, SPACE, SUBJECT};

async fn encode_recall_fixture(
    client: &mut Client,
    space: Space,
    speaker: &str,
    text: &str,
) -> u128 {
    let (_, body) = client
        .call(RequestBody::Encode(EncodeRequest {
            speaker: Some(speaker.into()),
            text: text.into(),
            session_id: 0,
            txn_id: None,
            occurred_at_unix_nanos: None,
            act_as: space.act_as(SUBJECT),
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: true,
        }))
        .await;
    let ResponseBody::Encode(encoded) = body else {
        panic!("ENCODE failed: {body:?}");
    };
    encoded.memory_id
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_recall_returns_matched_question() {
    use brain_metadata::tables::memory_artifacts::ArtifactQuestionSource::{Hyde, Turn};
    use brain_protocol::{MatchedQuestion, MatchedQuestionSourceWire};

    let data = tempfile::tempdir().expect("isolated storage");
    let embed = support_harness::KeywordDispatcher::new(&[("cedar", 0), ("pond", 1)], [0x34; 16]);
    let start = || {
        support_harness::start_with_real_keystore_with_dispatcher_drain_disabled(
            data.path(),
            embed.clone(),
        )
    };
    let server = start().await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client.create_space(SPACE, SUBJECT).await;
    let matched = encode_recall_fixture(&mut client, SPACE, "archivist", "cedar catalog").await;
    let direct = encode_recall_fixture(&mut client, SPACE, "archivist", "cedar record").await;
    let stale = encode_recall_fixture(&mut client, SPACE, "archivist", "cedar ledger").await;
    for n in 0..7 {
        encode_recall_fixture(&mut client, SPACE, "archivist", &format!("pond note {n}")).await;
    }

    let request = brain_protocol::RecallRequest {
        act_as: SPACE.act_as(SUBJECT),
        confidence_threshold: 0.75,
        ..support_exchange::request("cedar", 3)
    };
    let baseline = support_exchange::recall(&mut client, request.clone()).await;
    assert_eq!(baseline.len(), 3);
    assert!(baseline.iter().all(|hit| hit.matched_question.is_none()));
    drop(client);
    server.stop().await;

    const QUESTION: &str = "Who catalogued the cedar archive?";
    let cedar = embed.vector_of("cedar");
    let pond = embed.vector_of("pond");
    seed_recall_questions(
        data.path(),
        &[
            (matched, 2, 2, 1, Turn, "Where is the pond?", &pond),
            (matched, 2, 2, 3, Hyde, QUESTION, &cedar),
            (
                matched,
                2,
                2,
                5,
                Turn,
                "Where is the cedar archive?",
                &cedar,
            ),
            (stale, 2, 1, 3, Hyde, "Which ledger records cedar?", &cedar),
        ],
    );

    let server = start().await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    let hits = support_exchange::recall(&mut client, request.clone()).await;
    let assert_same_ranking =
        |actual: &[brain_protocol::MemoryResult], expected: &[brain_protocol::MemoryResult]| {
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(expected) {
                assert_eq!(actual.memory_id, expected.memory_id);
                assert_eq!(actual.similarity_score, expected.similarity_score);
                assert!(
                    (actual.fused_score - expected.fused_score).abs() < 1e-7,
                    "fused score for {} changed from {} to {}",
                    actual.memory_id,
                    expected.fused_score,
                    actual.fused_score,
                );
            }
        };
    assert_same_ranking(&hits, &baseline);
    let expected = MatchedQuestion {
        ordinal: 3,
        source: MatchedQuestionSourceWire::Hyde,
        text: QUESTION.into(),
    };
    for (id, question) in [(matched, Some(&expected)), (direct, None), (stale, None)] {
        let hit = hits
            .iter()
            .find(|hit| hit.memory_id == id)
            .expect("fixture hit");
        assert_eq!(hit.matched_question.as_ref(), question);
    }

    let traced = support_exchange::recall(
        &mut client,
        brain_protocol::RecallRequest {
            trace: true,
            ..request
        },
    )
    .await;
    assert_same_ranking(&traced, &hits);
    for (traced_hit, hit) in traced.iter().zip(&hits) {
        assert_eq!(traced_hit.matched_question, hit.matched_question);
    }
    drop(client);
    server.stop().await;
}

type RecallQuestionFixture<'a> = (
    u128,
    u64,
    u64,
    u8,
    brain_metadata::tables::memory_artifacts::ArtifactQuestionSource,
    &'a str,
    &'a [f32; brain_core::VECTOR_DIM],
);

fn seed_recall_questions(path: &std::path::Path, rows: &[RecallQuestionFixture<'_>]) {
    use brain_core::MemoryId;
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    use brain_metadata::tables::memory_artifacts::ArtifactQuestion;
    use brain_metadata::tables::memory_payload::{put_artifact_questions, MemoryKeying};
    use brain_metadata::{AidsCache, GenerationKeyState, GenerationRootKeys, MetadataDb, RowScope};
    use brain_storage::wal::Lsn;
    use redb::ReadableTable;

    let namespace = support_derived::namespace_paths(path, SPACE.namespace, None);
    let (identity, records) = support_derived::active_records(path, SPACE, None);
    let config = config::KeystoreConfig {
        dir: Some(path.join("keystore")),
        replica_dir: Some(path.join("destruction-log")),
        signing_seed: None,
    };
    let sources = brain_server::shard::keys::open(&config, path, None).unwrap();
    let (_, mut custody, ring) = sources
        .open_generation_custody_existing(&namespace)
        .unwrap()
        .into_parts();
    let root = GenerationRootKeys::new(identity, &mut custody, &ring).unwrap();
    let GenerationKeyState::Live(snapshot) = root.lookup_existing().unwrap() else {
        panic!("fixture generation must have live keys");
    };

    let db = MetadataDb::open(records).unwrap();
    let write = db.write_txn().unwrap();
    let mut artifacts = std::collections::BTreeMap::new();
    for &(id, revision, _, ordinal, source, text, _) in rows {
        artifacts
            .entry((id, revision))
            .or_insert_with(Vec::new)
            .push(ArtifactQuestion {
                ordinal: u32::from(ordinal),
                source,
                text: text.into(),
                answer: None,
            });
    }
    for ((id, revision), questions) in artifacts {
        let id = MemoryId::from_raw(id);
        let row = write
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(id.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        let scope = RowScope::new(id.namespace(), identity.space());
        let keying = MemoryKeying::of_row(scope, &row).unwrap();
        let keys = root
            .replay_payload_key(snapshot.binding(), row.subject())
            .unwrap();
        put_artifact_questions(&write, Some(&keys), &keying, Lsn(revision), questions).unwrap();
    }
    write.commit().unwrap();

    let aids = AidsCache::open(namespace.aids_cache()).unwrap();
    let write = aids.write_txn().unwrap();
    for &(id, _, revision, ordinal, _, _, vector) in rows {
        brain_metadata::hype_vector_put(&write, MemoryId::from_raw(id), revision, ordinal, vector)
            .unwrap();
    }
    write.commit().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_recall_filters_before_rank_cutoff() {
    let data = tempfile::tempdir().expect("isolated storage");
    let (provider, script) = support_occurrence::provider().await;
    let embed =
        support_harness::KeywordDispatcher::new(&[("unmatched-embedding-token", 0)], [0x34; 16]);
    let server = support_harness::start_with_real_keystore_and_provider(
        data.path(),
        embed,
        support_harness::ProviderKey {
            namespace: SPACE.namespace,
            provider: "openai",
            base_url: &provider.base_url,
            model: "fixture-chat",
            api_key: "sk-fixture-recall",
        },
    )
    .await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client.create_space(SPACE, SUBJECT).await;
    client.create_space(SIBLING, SUBJECT).await;

    let mut target_events = Subscription::open(&server, SPACE).await;
    let mut sibling_events = Subscription::open(&server, SIBLING).await;
    let text = "Alice catalogued one inventory entry alongside the other records.";
    let foreign_text = "Alice catalogued the inventory in another space.";
    for text in [text, foreign_text] {
        script.lock().expect("fixture script").insert(
            text.into(),
            support_occurrence::payload(
                &[("Alice", "brain:Person")],
                vec![support_occurrence::record(
                    0,
                    text,
                    "occurrence",
                    &[("actor", "Alice")],
                )],
            ),
        );
    }
    let survivor = encode_recall_fixture(&mut client, SPACE, "archivist", text).await;
    let foreign = encode_recall_fixture(&mut client, SIBLING, "archivist", foreign_text).await;
    target_events.wait_for_extraction(&[survivor]).await;
    sibling_events.wait_for_extraction(&[foreign]).await;
    let entity = support_occurrence::holder(&mut client, SPACE)
        .await
        .to_bytes();
    let (foreign_entity, _) = client.extracted_entity(SIBLING, "Alice").await;
    script.lock().expect("fixture script").insert(
        "inventory".into(),
        support_occurrence::payload(&[], Vec::new()),
    );
    let nearest = encode_recall_fixture(&mut client, SPACE, "editor", "inventory").await;
    for number in 0..7 {
        let text = format!("unrelated note {number}");
        script
            .lock()
            .expect("fixture script")
            .insert(text.clone(), support_occurrence::payload(&[], Vec::new()));
        encode_recall_fixture(&mut client, SPACE, "editor", &text).await;
    }

    let request = brain_protocol::RecallRequest {
        act_as: SPACE.act_as(SUBJECT),
        ..support_exchange::request("inventory", 1)
    };
    let baseline = support_exchange::recall(&mut client, request.clone()).await;
    assert_eq!(baseline.len(), 1);
    assert_eq!(baseline[0].memory_id, nearest);
    for filtered in [
        brain_protocol::RecallRequest {
            speaker: Some("  ARCHIVIST  ".into()),
            ..request.clone()
        },
        brain_protocol::RecallRequest {
            entity: Some(entity),
            ..request.clone()
        },
        brain_protocol::RecallRequest {
            kinds: vec![MemoryKindWire::Episodic],
            speaker: Some("archivist".into()),
            entity: Some(entity),
            ..request.clone()
        },
    ] {
        let hits = support_exchange::recall(&mut client, filtered).await;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].memory_id, survivor);
        assert_eq!(hits[0].space_id, SPACE.id());
        assert_eq!(hits[0].speaker.as_deref(), Some("archivist"));
        assert!(hits[0].fused_score.is_finite() && hits[0].fused_score > 0.0);
    }
    for excluded in [
        brain_protocol::RecallRequest {
            kinds: vec![MemoryKindWire::Consolidated],
            ..request.clone()
        },
        brain_protocol::RecallRequest {
            entity: Some(foreign_entity),
            ..request.clone()
        },
        brain_protocol::RecallRequest {
            entity: Some(entity),
            speaker: Some("editor".into()),
            ..request.clone()
        },
    ] {
        assert!(support_exchange::recall(&mut client, excluded)
            .await
            .is_empty());
    }

    assert!(support_exchange::recall(
        &mut client,
        brain_protocol::RecallRequest {
            state: MemoryListStateWire::Superseded,
            ..request.clone()
        }
    )
    .await
    .is_empty());

    let token = server.mint(
        SPACE.namespace,
        SPACE.id(),
        brain_metadata::api_keys::bits::ENCODE,
    );
    let mut denied = Client::connect_with_token(&server, &token).await;
    let (_, body) = denied
        .call(RequestBody::Recall(brain_protocol::RecallRequest {
            act_as: None,
            speaker: Some(" ".into()),
            ..request.clone()
        }))
        .await;
    let ResponseBody::Error(error) = body else {
        panic!("expected permission refusal, got {body:?}");
    };
    assert_eq!(error.code, ErrorCodeWire::PermissionDenied);
    drop(denied);

    for invalid in [
        brain_protocol::RecallRequest {
            speaker: Some("  ".into()),
            ..request.clone()
        },
        brain_protocol::RecallRequest {
            kinds: vec![MemoryKindWire::Episodic; 65],
            ..request.clone()
        },
    ] {
        let (_, body) = client.call(RequestBody::Recall(invalid)).await;
        let ResponseBody::Error(error) = body else {
            panic!("expected typed refusal, got {body:?}");
        };
        assert_eq!(error.code, ErrorCodeWire::InvalidArgument);
    }

    let forgotten = brain_protocol::RecallRequest {
        state: MemoryListStateWire::Forgotten,
        ..request
    };
    assert!(support_exchange::recall(&mut client, forgotten.clone())
        .await
        .is_empty());
    client.forget(SPACE, SUBJECT, nearest).await;
    let hits = support_exchange::recall(&mut client, forgotten).await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].memory_id, nearest);
    assert_eq!(hits[0].space_id, SPACE.id());

    drop((target_events, sibling_events, client));
    server.stop().await;
}

fn anatomy_request(memory_id: u128) -> brain_protocol::MemoryInspectRequest {
    brain_protocol::MemoryInspectRequest {
        memory_id,
        section_limit: Some(1),
        as_of: None,
        include: Vec::new(),
        act_as: SPACE.act_as(SUBJECT),
    }
}

async fn inspect_fixture(
    client: &mut Client,
    request: brain_protocol::MemoryInspectRequest,
) -> brain_protocol::MemoryInspectResponse {
    let (_, response) = client.call(RequestBody::MemoryInspect(request)).await;
    let ResponseBody::MemoryInspect(inspected) = response else {
        panic!("MEMORY_INSPECT failed: {response:?}");
    };
    inspected
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_inspect_caps_sections_and_honors_as_of() {
    let data = tempfile::tempdir().expect("isolated storage");
    let provider = support_304::Provider::start(false, true).await;
    let server = support_harness::start_with_real_keystore_and_provider(
        data.path(),
        support_harness::KeywordDispatcher::new(&[("cedar", 0)], [0x35; 16]),
        support_harness::ProviderKey {
            namespace: SPACE.namespace,
            provider: "openai",
            base_url: &provider.base_url,
            model: "fixture-chat",
            api_key: "sk-fixture-inspect",
        },
    )
    .await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client.create_space(SPACE, SUBJECT).await;
    let mut events = Subscription::open(&server, SPACE).await;
    let source = "Cedar maple Cedar";
    let memory = encode_recall_fixture(&mut client, SPACE, "archivist", source).await;
    let fact_memory = client
        .encode(SPACE, SUBJECT, support_304::TURN)
        .await
        .memory_id;
    events.wait_for_extraction(&[fact_memory]).await;
    let mut peers = vec![fact_memory];
    for n in 2..10 {
        peers.push(
            encode_recall_fixture(&mut client, SPACE, "archivist", &format!("Entry {n}")).await,
        );
    }
    for (source, target) in [(memory, peers[0]), (memory, peers[1]), (peers[2], memory)] {
        let (_, reply) = client
            .call(RequestBody::Link(brain_protocol::LinkRequest {
                source,
                target,
                kind: brain_protocol::shared::primitives::EdgeKindWire::Supports,
                weight: 1.0,
                txn_id: None,
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        assert!(matches!(reply, ResponseBody::Link(_)), "{reply:?}");
    }
    let fact_request = anatomy_request(fact_memory);
    let extracted = inspect_fixture(&mut client, fact_request.clone()).await;
    assert!(extracted
        .statements
        .unwrap()
        .total
        .is_some_and(|total| total >= 1));
    let at_creation = extracted.exchange.unwrap().rows[0].created_at_unix_nanos;
    let before_extraction = inspect_fixture(
        &mut client,
        brain_protocol::MemoryInspectRequest {
            as_of: Some(at_creation),
            ..fact_request
        },
    )
    .await;
    assert_eq!(before_extraction.statements.unwrap().total, Some(0));

    let request = anatomy_request(memory);
    let current = inspect_fixture(&mut client, request.clone()).await;
    let created = current.exchange.as_ref().unwrap().rows[0].created_at_unix_nanos;
    assert!(current.links.truncated);
    assert_eq!(current.links.rows.len(), 2);
    assert_ne!(
        current.links.rows[0].direction,
        current.links.rows[1].direction
    );
    let full = inspect_fixture(
        &mut client,
        brain_protocol::MemoryInspectRequest {
            section_limit: Some(200),
            ..request.clone()
        },
    )
    .await;
    assert_eq!(current.links.total, full.links.total);
    assert_eq!(full.links.total, Some(full.links.rows.len() as u64));
    assert!(!full.links.truncated);
    let terms = current.keywords.as_ref().unwrap();
    assert_eq!(terms.total, Some(2));
    assert!(terms.truncated);
    assert_eq!(terms.rows.len(), 1);
    assert_eq!(terms.rows[0].term, "cedar");
    assert_eq!(
        terms.rows[0]
            .ranges
            .iter()
            .map(|range| &source[range.start as usize..range.end as usize])
            .collect::<Vec<_>>(),
        ["Cedar", "Cedar"],
    );
    let historical = inspect_fixture(
        &mut client,
        brain_protocol::MemoryInspectRequest {
            as_of: Some(created),
            ..request.clone()
        },
    )
    .await;
    assert_eq!(historical.keywords, current.keywords);
    for (as_of, section_limit, field) in [
        (Some(created - 1), Some(1), "as_of"),
        (Some(u64::MAX), Some(1), "as_of"),
        (None, Some(0), "section_limit"),
        (None, Some(201), "section_limit"),
    ] {
        let (_, response) = client
            .call(RequestBody::MemoryInspect(
                brain_protocol::MemoryInspectRequest {
                    as_of,
                    section_limit,
                    ..request.clone()
                },
            ))
            .await;
        let ResponseBody::Error(error) = response else {
            panic!("invalid {field} must fail: {response:?}");
        };
        assert_eq!(error.code, ErrorCodeWire::InvalidArgument);
        assert_eq!(
            error.details.and_then(|details| details.field).as_deref(),
            Some(field)
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_inspect_returns_pending_and_omits_vector() {
    use brain_protocol::{MemoryInspectInclude, MemoryInspectSectionName};

    let data = tempfile::tempdir().expect("isolated storage");
    let server = support_harness::start_with_real_keystore_drain_disabled(data.path()).await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client.create_space(SPACE, SUBJECT).await;
    let source = "Cedar trees grow beside the trail";
    let memory = encode_recall_fixture(&mut client, SPACE, "archivist", source).await;
    for n in 1..10 {
        encode_recall_fixture(&mut client, SPACE, "archivist", &format!("Trail entry {n}")).await;
    }
    let request = anatomy_request(memory);
    let partial = inspect_fixture(&mut client, request.clone()).await;
    assert_eq!(partial.text, source);
    assert!(partial.artifact.vector.is_empty());
    assert!(partial
        .pending
        .contains(&MemoryInspectSectionName::Statements));
    assert!(partial
        .pending
        .contains(&MemoryInspectSectionName::Questions));
    assert!(!partial
        .pending
        .contains(&MemoryInspectSectionName::Keywords));
    assert_eq!(partial.statements.unwrap().total, Some(0));
    assert_eq!(partial.exchange.unwrap().rows[0].memory_id, memory);

    let included = inspect_fixture(
        &mut client,
        brain_protocol::MemoryInspectRequest {
            include: vec![MemoryInspectInclude::Vector],
            ..request
        },
    )
    .await;
    assert_eq!(included.artifact.vector.len(), brain_core::VECTOR_DIM);
}

const UNCREATED: Space = Space::new("tenant_occurrence", "uncreated");

async fn read_error(
    client: &mut Client,
    request: RequestBody,
    code: ErrorCodeWire,
) -> brain_protocol::ErrorResponse {
    let (_, response) = client.call(request).await;
    let ResponseBody::Error(error) = response else {
        panic!("expected {code:?}, got {response:?}");
    };
    assert_eq!(error.code, code, "{error:?}");
    error
}

async fn without_recall(server: &support_harness::Server) -> Client {
    let token = server.mint(
        SPACE.namespace,
        SPACE.id(),
        brain_metadata::api_keys::bits::ENCODE,
    );
    Client::connect_with_token(server, &token).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_detail_tcp_visibility_and_pipeline() {
    use brain_protocol::{
        Known, MemoryGetRequest, MemoryPipelineCauseWire, MemoryPipelineStageStateWire as State,
        MemoryPipelineStageWire as Stage,
    };
    let data = tempfile::tempdir().expect("isolated storage");
    let start = || {
        support_harness::start_with_real_keystore_from_config(
            data.path(),
            support_harness::stub_dispatcher(),
            |config| config.memory = toml::from_str("forget_grace = 0").unwrap(),
        )
    };
    let server = start().await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client.create_space(SPACE, SUBJECT).await;
    client.create_space(SIBLING, SUBJECT).await;
    let text = "The archive opens at dawn.";
    let memory = client.encode(SPACE, SUBJECT, text).await;
    let expired = client
        .encode(SPACE, SUBJECT, "An expired archive entry")
        .await;
    let foreign = client
        .encode(SIBLING, SUBJECT, "A separate archive entry")
        .await;
    for n in 0..7 {
        client
            .encode(SPACE, SUBJECT, &format!("Archive entry {n}"))
            .await;
    }
    client.forget(SPACE, SUBJECT, expired.memory_id).await;
    drop(client);
    server.stop().await;

    let pipeline_lsn = seed_detail_pipeline(data.path(), memory.memory_id);
    let server = start().await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    let get = |memory_id, act_as| RequestBody::MemoryGet(MemoryGetRequest { memory_id, act_as });
    let (opcode, response) = client
        .call(get(memory.memory_id, SPACE.act_as(SUBJECT)))
        .await;
    assert_eq!(opcode, 0x00ab);
    let ResponseBody::MemoryGet(detail) = response else {
        panic!("expected memory detail: {response:?}");
    };
    assert_eq!(detail.memory.memory_id, memory.memory_id);
    assert_eq!(detail.memory.space_id, SPACE.id());
    assert_eq!(detail.memory.text, text);
    assert_eq!(detail.text_len as usize, text.len());
    assert_eq!(detail.lsn, pipeline_lsn);
    let Known::Exact { value } = detail.pipeline else {
        panic!("expected durable pipeline");
    };
    assert!(!value.settled);
    assert!(value
        .stages
        .iter()
        .any(|stage| stage.stage == Stage::Extraction
            && stage.state
                == State::Failed {
                    cause: MemoryPipelineCauseWire::PermanentProviderFailure
                }
            && stage.at == Some(103)));
    assert!(value
        .stages
        .iter()
        .any(|stage| stage.stage == Stage::LexicalPublication
            && stage.state == State::Skipped
            && stage.at == Some(101)));

    for id in [foreign.memory_id, expired.memory_id, u128::MAX] {
        read_error(
            &mut client,
            get(id, SPACE.act_as(SUBJECT)),
            ErrorCodeWire::MemoryNotFound,
        )
        .await;
    }
    read_error(
        &mut client,
        get(memory.memory_id, UNCREATED.act_as(SUBJECT)),
        ErrorCodeWire::InvalidArgument,
    )
    .await;
    let mut denied = without_recall(&server).await;
    read_error(
        &mut denied,
        get(memory.memory_id, None),
        ErrorCodeWire::PermissionDenied,
    )
    .await;
    drop((client, denied));
    server.stop().await;
}

// Seed terminal stages in the stopped test generation so the TCP read observes
// failure and skip states independently of worker scheduling.
fn seed_detail_pipeline(path: &std::path::Path, memory: u128) -> u64 {
    use brain_metadata::{
        apply_transition, FailureCause, Obligation, ProgressChange, Stage, Transition, WriteKey,
    };

    let (_, path) = support_derived::active_records(path, SPACE, None);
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
            Transition::new(WriteKey::new(lsn + offset, 0), root, change)
                .with_event_time(100 + offset),
        )
        .expect("fixture progress");
    }
    txn.commit().expect("commit fixture progress");
    lsn
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_session_tcp_scope_grant_and_missing() {
    use brain_protocol::{SessionCreateRequest, SessionDeleteRequest, SessionGetRequest};

    let data = tempfile::tempdir().expect("isolated storage");
    let server = support_harness::start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    let session_id = (1 << 53) + 1;
    let get =
        |session_id, act_as| RequestBody::SessionGet(SessionGetRequest { session_id, act_as });
    for (space, title) in [(SPACE, "Local review"), (SIBLING, "Sibling review")] {
        client.create_space(space, SUBJECT).await;
        let (_, response) = client
            .call(RequestBody::SessionCreate(SessionCreateRequest {
                session_id,
                title: Some(title.into()),
                act_as: space.act_as(SUBJECT),
            }))
            .await;
        assert!(matches!(response, ResponseBody::SessionCreate(created) if created.created));
    }
    for (space, title) in [(SPACE, "Local review"), (SIBLING, "Sibling review")] {
        let (opcode, response) = client.call(get(session_id, space.act_as(SUBJECT))).await;
        assert_eq!(opcode, 0x00ac);
        let ResponseBody::SessionGet(view) = response else {
            panic!("expected session view: {response:?}");
        };
        assert_eq!(view.session_id, session_id);
        assert_eq!(view.title.as_deref(), Some(title));
        assert_eq!(view.memory_count, 0);
        assert!(view.created_at_unix_nanos > 0);
        assert!(view.last_active_unix_nanos >= view.created_at_unix_nanos);
    }

    let (_, response) = client
        .call(RequestBody::SessionDelete(SessionDeleteRequest {
            session_id,
            hard: true,
            act_as: SIBLING.act_as(SUBJECT),
        }))
        .await;
    assert!(matches!(response, ResponseBody::SessionDelete(deleted) if deleted.existed));
    for id in [session_id, session_id + 1] {
        read_error(
            &mut client,
            get(id, SIBLING.act_as(SUBJECT)),
            ErrorCodeWire::MemoryNotFound,
        )
        .await;
    }
    read_error(
        &mut client,
        get(session_id, UNCREATED.act_as(SUBJECT)),
        ErrorCodeWire::InvalidArgument,
    )
    .await;
    let mut denied = without_recall(&server).await;
    read_error(
        &mut denied,
        get(session_id, None),
        ErrorCodeWire::PermissionDenied,
    )
    .await;
    drop((client, denied));
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_similar_tcp_scope_and_limit() {
    use brain_protocol::MemorySimilarRequest;

    let data = tempfile::tempdir().expect("isolated storage");
    let embed = support_harness::KeywordDispatcher::new(&[("cedar", 0), ("pond", 1)], [0x34; 16]);
    let server = support_harness::start_with_real_keystore_with_dispatcher_drain_disabled(
        data.path(),
        embed,
    )
    .await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client.create_space(SPACE, SUBJECT).await;
    client.create_space(SIBLING, SUBJECT).await;
    let seed = encode_recall_fixture(&mut client, SPACE, "archivist", "cedar seed").await;
    let peer = encode_recall_fixture(&mut client, SPACE, "archivist", "cedar catalog").await;
    let other_speaker = encode_recall_fixture(&mut client, SPACE, "editor", "cedar garden").await;
    let foreign = encode_recall_fixture(&mut client, SIBLING, "archivist", "cedar sibling").await;
    for n in 0..6 {
        encode_recall_fixture(&mut client, SPACE, "archivist", &format!("pond record {n}")).await;
    }

    let similar = |memory_id, limit, same_speaker, act_as| {
        RequestBody::MemorySimilar(MemorySimilarRequest {
            memory_id,
            limit: Some(limit),
            min_score: Some(0.75),
            same_speaker,
            act_as,
        })
    };
    for (limit, same_speaker, expected) in [
        (1, true, vec![peer]),
        (10, false, vec![peer, other_speaker]),
    ] {
        let (opcode, response) = client
            .call(similar(seed, limit, same_speaker, SPACE.act_as(SUBJECT)))
            .await;
        assert_eq!(opcode, 0x00ad);
        let ResponseBody::MemorySimilar(result) = response else {
            panic!("expected similar memories: {response:?}");
        };
        assert!(!result.incomplete);
        assert!(result
            .items
            .iter()
            .all(|item| item.memory.space_id == SPACE.id() && item.score >= 0.75));
        let mut actual: Vec<_> = result
            .items
            .into_iter()
            .map(|item| item.memory.memory_id)
            .collect();
        actual.sort_unstable();
        let mut expected = expected;
        expected.sort_unstable();
        assert_eq!(actual, expected);
    }
    let (_, response) = client
        .call(similar(seed, 1, false, SPACE.act_as(SUBJECT)))
        .await;
    let ResponseBody::MemorySimilar(limited) = response else {
        panic!("expected a limited similarity result: {response:?}");
    };
    assert_eq!(limited.items.len(), 1);
    assert!([peer, other_speaker].contains(&limited.items[0].memory.memory_id));

    read_error(
        &mut client,
        similar(foreign, 1, false, SPACE.act_as(SUBJECT)),
        ErrorCodeWire::MemoryNotFound,
    )
    .await;
    read_error(
        &mut client,
        similar(seed, 1, false, UNCREATED.act_as(SUBJECT)),
        ErrorCodeWire::InvalidArgument,
    )
    .await;
    let error = read_error(
        &mut client,
        similar(seed, 101, false, SPACE.act_as(SUBJECT)),
        ErrorCodeWire::InvalidArgument,
    )
    .await;
    assert_eq!(
        error.details.and_then(|details| details.field).as_deref(),
        Some("limit")
    );
    let mut denied = without_recall(&server).await;
    read_error(
        &mut denied,
        similar(seed, 101, false, None),
        ErrorCodeWire::PermissionDenied,
    )
    .await;
    drop((client, denied));
    server.stop().await;
}
