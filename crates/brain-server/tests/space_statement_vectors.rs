#![cfg(target_os = "linux")]

use std::path::Path;
use std::time::{Duration, Instant};

use brain_core::StatementId;
use brain_metadata::{statement_vector_pointer, SpaceWork};
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::{request::RequestBody, response::ResponseBody};
use brain_protocol::{
    EvidenceRefWire, Frame, RecallRequest, RecallResponseFrame, RetrieverNameWire,
    StatementCreateRequest, StatementKindWire, StatementObjectWire, StatementRetractRequest,
    StatementSupersedeRequest, StatementValueWire,
};

use brain_server::config;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;

mod support_compose;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_derived::{
    active_records, declare_fixture_vocabulary, declare_schema, memory_bytes, open_copy,
    read_one_frame, table_rows, wait_hint_cleared, Client, Space, Subscription, FLAG_EOS,
    POLL_DEADLINE, POLL_INTERVAL,
};
use support_extraction_provider::Provider;
use support_harness::{KeywordDispatcher, Server};

const SPACE: Space = Space::new("tenant_statement_vectors", "statements");
const SUBJECT: &str = "reader";
const ENTITY: &str = "Mira";
const RECALL_ENTITY: &str = "A. Johnson";
/// Names its entity in a fact with no object, which projects no statement.
const RECALL_MEMORY: &str = "The blue notebook belongs to A. Johnson.";
const TABLE: &str = "__space_statement_vectors";
const PROMPT: Duration = Duration::from_secs(2);

/// Boot with the extraction fixtures, create the space and declare the
/// fixture vocabulary, the initials-form name label and the claim predicate;
/// answers the space's `Person` entity-type id. The provider answers for as
/// long as the returned handle lives.
async fn start(
    data: &Path,
    dispatcher: &std::sync::Arc<KeywordDispatcher>,
) -> (Server, Client, u32, Provider) {
    support_harness::install_multi_namespace_bounds();
    let provider = support_compose::composer().await;
    let server = support_compose::start_with_statement_vectors(
        data,
        &[SPACE.namespace],
        &provider,
        dispatcher.clone(),
        |config| {
            config.statement_vectors.batch_size = 4;
            config.retrieval.query_embed_hedge_ms = 0;
            config.workers.extractor.interval_ms = 50;
        },
    )
    .await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client.create_space(SPACE, SUBJECT).await;
    let person = declare_fixture_vocabulary(&server, SPACE, SUBJECT)
        .await
        .person;
    declare_schema(
        &server,
        SPACE,
        SUBJECT,
        &support_compose::names_schema(SPACE.namespace),
    )
    .await;
    declare_schema(&server, SPACE, SUBJECT, PREDICATES).await;
    (server, client, person, provider)
}

/// The predicate the claims use; a claim of an undeclared predicate is refused.
const PREDICATES: &str = r#"
namespace tenant_statement_vectors
define predicate collects {
    kind: Fact
    object: Value<text>
}
"#;

fn claim(entity: [u8; 16], memory: u128, value: &str) -> StatementCreateRequest {
    StatementCreateRequest {
        kind: StatementKindWire::Fact,
        subject: entity,
        predicate: "tenant_statement_vectors:collects".into(),
        object: StatementObjectWire::Value(StatementValueWire::Text(value.into())),
        confidence: 0.9,
        evidence: EvidenceRefWire::Inline(vec![memory_bytes(memory)]),
        extractor_id: 0,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: 0,
        act_as: SPACE.act_as(SUBJECT),
    }
}

async fn create(client: &mut Client, claim: StatementCreateRequest) -> [u8; 16] {
    let (_, body) = tokio::time::timeout(PROMPT, client.call(RequestBody::StatementCreate(claim)))
        .await
        .expect("STATEMENT_CREATE must answer promptly");
    let ResponseBody::StatementCreate(created) = body else {
        panic!("STATEMENT_CREATE failed: {body:?}");
    };
    created.statement_id
}

async fn retract(server: &Server, id: [u8; 16]) {
    use brain_metadata::api_keys::bits;

    let mut stream = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect currency editor");
    let hello = RequestBody::Hello(HelloPayload {
        client_id: "statement-vector-currency-editor".into(),
        protocol_version: brain_protocol::PROTOCOL_VERSION,
        capabilities: HelloCapabilities { streaming: false },
    });
    let auth = RequestBody::Auth(AuthPayload {
        method: AuthMethod::Token,
        credentials: AuthCredentials::Token(server.mint(
            SPACE.namespace,
            SPACE.id(),
            bits::FULL | bits::RESOLVE,
        )),
    });
    for (request, expected) in [(hello, Opcode::Welcome), (auth, Opcode::AuthOk)] {
        let frame = Frame::new(request.opcode().as_u16(), FLAG_EOS, 0, request.encode());
        stream
            .write_all(&frame.encode())
            .await
            .expect("send handshake");
        assert_eq!(
            read_one_frame(&mut stream).await.header.opcode_u16(),
            expected.as_u16()
        );
    }
    let request = RequestBody::StatementRetract(StatementRetractRequest {
        statement_id: id,
        reason: brain_core::TombstoneReason::UserRequest as u8,
        reason_message: "entered in error".into(),
        act_as: None,
    });
    let frame = Frame::new(
        request.opcode().as_u16(),
        FLAG_EOS,
        1,
        support_harness::operation_payload(&request, None),
    );
    stream
        .write_all(&frame.encode())
        .await
        .expect("send retraction");
    let reply = read_one_frame(&mut stream).await;
    let opcode = Opcode::from_u16(reply.header.opcode_u16()).expect("known response opcode");
    let answer = ResponseBody::decode(opcode, support_harness::operation_response(&reply.payload))
        .expect("decode retraction response");
    assert!(
        matches!(answer, ResponseBody::StatementRetract(_)),
        "{answer:?}"
    );
}

async fn wait_for(mut condition: impl FnMut() -> bool) {
    tokio::time::timeout(POLL_DEADLINE, async {
        while !condition() {
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("fixture did not reach the expected state");
}

async fn wait_vectors(data: &Path, scratch: &Path) {
    wait_hint_cleared(
        data,
        SPACE.namespace,
        SPACE.id(),
        SpaceWork::StatementVectors,
        scratch,
    )
    .await;
}

fn lookup(data: &Path, scratch: &Path, id: [u8; 16]) -> (u64, bool) {
    let (_, records) = active_records(data, SPACE, Some(scratch));
    let db = open_copy(&records, scratch).expect("copy generation records");
    let rows = table_rows(&db, TABLE);
    let txn = db.read_txn().expect("read copied records");
    let present = statement_vector_pointer(&txn, StatementId::from_bytes(id))
        .expect("read statement vector pointer")
        .is_some();
    (rows, present)
}

async fn recall_evidence(server: &Server, client: &mut Client) -> ([u8; 16], u128) {
    let mut events = Subscription::open(server, SPACE).await;
    let evidence = client.encode(SPACE, SUBJECT, RECALL_MEMORY).await.memory_id;
    events.wait_for_extraction(&[evidence]).await;
    let (entity, _) = client.extracted_entity(SPACE, RECALL_ENTITY).await;
    (entity, evidence)
}

async fn recall(client: &mut Client, cue: &str) -> RecallResponseFrame {
    let (_, body) = client
        .call(RequestBody::Recall(RecallRequest {
            scope: Default::default(),
            trace: true,
            cue_text: cue.into(),
            subject_name: String::new(),
            max_results: 10,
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
            include_text: true,
            txn_id: None,
            act_as: SPACE.act_as(SUBJECT),
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
            event_operator: None,
            time_window: None,
        }))
        .await;
    let ResponseBody::Recall(answer) = body else {
        panic!("RECALL failed: {body:?}");
    };
    answer
}

fn matches_claim(answer: &RecallResponseFrame, memory: u128, value: &str) -> bool {
    answer.memories.iter().any(|hit| {
        hit.memory_id == memory
            && hit
                .claims
                .iter()
                .any(|claim| matches!(&claim.value, brain_protocol::ClaimValueWire::Literal { text } if text.ends_with(value)))
    })
}

async fn recall_with_vector_lane(client: &mut Client, cue: &str) -> RecallResponseFrame {
    tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let answer = recall(client, cue).await;
            let statement_lanes = answer
                .trace
                .as_ref()
                .expect("requested RECALL trace")
                .retrievers
                .iter()
                .filter(|lane| lane.name == RetrieverNameWire::Statement)
                .count();
            if statement_lanes == 2 {
                return answer;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("statement-vector lane becomes available")
}

#[tokio::test]
async fn statement_embedding_batches_without_delaying_settlement() {
    let data = tempfile::tempdir().expect("real keystore data");
    let scratch = tempfile::tempdir().expect("store copies");
    let dispatcher = KeywordDispatcher::new(&[("batch", 1)], [0xE1; 16]);
    let (server, mut client, person, _provider) = start(data.path(), &dispatcher).await;
    let entity = client.create_entity(SPACE, SUBJECT, person, ENTITY).await;
    let sentinel_evidence = client
        .encode(SPACE, SUBJECT, "a blue notebook")
        .await
        .memory_id;

    // Occupy the space's worker turn so the ten claims are queued before its next load.
    dispatcher.hold_matching(|text| text.contains("batch"));
    create(
        &mut client,
        claim(entity, sentinel_evidence, "batch sentinel"),
    )
    .await;
    wait_for(|| dispatcher.calls_matching(|text| text.ends_with("batch sentinel")) == 1).await;

    let mut events = Subscription::open(&server, SPACE).await;
    let evidence = tokio::time::timeout(PROMPT, client.encode(SPACE, SUBJECT, "a copper bookmark"))
        .await
        .expect("ENCODE acknowledges while statement embeddings are held")
        .memory_id;
    for index in 0..10 {
        create(
            &mut client,
            claim(entity, evidence, &format!("batch item {index}")),
        )
        .await;
    }
    tokio::time::timeout(PROMPT, events.extraction_completed(&[evidence]))
        .await
        .expect("extraction settles while statement embeddings are held");
    drop(events);

    let permits =
        brain_core::bounds::StatementVectorBounds::for_machine(brain_core::bounds::active())
            .permits()
            .get();
    let held = dispatcher.calls_matching(|text| text.contains("batch"));
    assert!(
        (1..=permits).contains(&held),
        "{held} held calls, {permits} permits"
    );
    dispatcher.release();
    wait_vectors(data.path(), scratch.path()).await;
    assert_eq!(
        dispatcher.calls_matching(|text| text.contains("batch item")),
        3
    );
    drop(client);
    server.stop().await;
}

#[tokio::test]
async fn withdrawn_statement_stays_ineligible_after_embedding_completes() {
    let data = tempfile::tempdir().expect("real keystore data");
    let scratch = tempfile::tempdir().expect("store copies");
    let dispatcher = KeywordDispatcher::new(
        &[
            ("relic", 1),
            ("artifact", 1),
            ("jasper", 2),
            ("gemstone", 2),
            ("topaz", 3),
            ("jewel", 3),
        ],
        [0xE1; 16],
    );
    let (server, mut client, _, _provider) = start(data.path(), &dispatcher).await;
    let (entity, evidence) = recall_evidence(&server, &mut client).await;
    dispatcher.hold_matching(|text| text.ends_with("relic"));
    let retracted = create(&mut client, claim(entity, evidence, "relic")).await;
    wait_for(|| dispatcher.calls_matching(|text| text.ends_with("relic")) == 1).await;
    tokio::time::timeout(PROMPT, retract(&server, retracted))
        .await
        .expect("retraction answers while its embedding is held");
    dispatcher.release();
    wait_vectors(data.path(), scratch.path()).await;
    assert_eq!(lookup(data.path(), scratch.path(), retracted), (0, false));
    assert!(!matches_claim(
        &recall(&mut client, "artifact").await,
        evidence,
        "relic"
    ));

    dispatcher.hold_matching(|text| text.ends_with("jasper"));
    let superseded = create(&mut client, claim(entity, evidence, "jasper")).await;
    wait_for(|| dispatcher.calls_matching(|text| text.ends_with("jasper")) == 1).await;
    let (_, answer) = client
        .call(RequestBody::StatementSupersede(StatementSupersedeRequest {
            old_statement_id: superseded,
            new_statement: claim(entity, evidence, "topaz"),
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::StatementSupersede(replacement) = answer else {
        panic!("STATEMENT_SUPERSEDE failed: {answer:?}");
    };
    dispatcher.release();
    wait_vectors(data.path(), scratch.path()).await;
    assert_eq!(lookup(data.path(), scratch.path(), superseded), (1, false));
    assert_eq!(
        lookup(data.path(), scratch.path(), replacement.new_statement_id),
        (1, true)
    );
    assert!(matches_claim(
        &recall_with_vector_lane(&mut client, "jewel").await,
        evidence,
        "topaz"
    ));
    assert!(!matches_claim(
        &recall(&mut client, "gemstone").await,
        evidence,
        "jasper"
    ));

    drop(client);
    server.stop().await;
}

#[tokio::test]
async fn failed_statement_embedding_is_lexically_available_and_retried() {
    let data = tempfile::tempdir().expect("real keystore data");
    let scratch = tempfile::tempdir().expect("store copies");
    let dispatcher = KeywordDispatcher::new(
        &[("relic", 1), ("artifact", 1), ("baseline", 2)],
        [0xE1; 16],
    );
    let (server, mut client, _, _provider) = start(data.path(), &dispatcher).await;
    let (entity, evidence) = recall_evidence(&server, &mut client).await;

    let statement_text = |text: &str| text == "A. Johnson collects relic";
    dispatcher.fail_texts(&["A. Johnson collects relic"]);
    let id = create(&mut client, claim(entity, evidence, "relic")).await;
    wait_for(|| dispatcher.calls_matching(statement_text) > 0).await;
    let deadline = Instant::now() + POLL_DEADLINE;
    let lexical_hit = loop {
        if matches_claim(&recall(&mut client, "relic").await, evidence, "relic") {
            break true;
        }
        if Instant::now() >= deadline {
            break false;
        }
        tokio::time::sleep(POLL_INTERVAL).await;
    };
    assert_eq!(lookup(data.path(), scratch.path(), id), (0, false));

    dispatcher.set_failing(false);
    wait_vectors(data.path(), scratch.path()).await;
    assert_eq!(lookup(data.path(), scratch.path(), id), (1, true));
    assert!(dispatcher.calls_matching(statement_text) >= 2);

    // The statement allowance needs one candidate for each recall lane.
    let baseline = create(&mut client, claim(entity, evidence, "baseline")).await;
    wait_vectors(data.path(), scratch.path()).await;
    assert_eq!(lookup(data.path(), scratch.path(), baseline), (2, true));
    let semantic_hit = matches_claim(
        &recall_with_vector_lane(&mut client, "artifact").await,
        evidence,
        "relic",
    );

    drop(client);
    server.stop().await;
    assert!(
        lexical_hit && semantic_hit,
        "expected lexical recall during failure and semantic recall after retry; lexical={lexical_hit}, semantic={semantic_hit}"
    );
}
