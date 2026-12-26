#![cfg(target_os = "linux")]

use std::path::Path;
use std::time::Instant;

use brain_core::StatementId;
use brain_metadata::{
    statement_vector_count, statement_vector_pointer, SpaceWork, StatementVectorPointer,
};
use brain_protocol::{
    EvidenceRefWire, RecallRequest, RecallResponseFrame, RecallScopeWire, RequestBody,
    ResponseBody, RetrieverNameWire, StatementCreateRequest, StatementKindWire,
    StatementObjectWire, StatementValueWire,
};

use brain_server::config;

mod support_compose;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_derived::{
    active_records, memory_bytes, open_copy, wait_hint_cleared, Client, Space, Subscription,
    POLL_DEADLINE, POLL_INTERVAL,
};
use support_harness::KeywordDispatcher;

const NAMESPACE: &str = "tenant_statement_vector_restart";
const SPACE: Space = Space::new(NAMESPACE, "restart");
const SUBJECT: &str = "owner";
const MODEL: [u8; 16] = [0xE2; 16];
const KEYWORDS: &[(&str, usize)] = &[
    ("violin", 1),
    ("fiddle", 1),
    ("bicycle", 2),
    ("pedaling", 2),
    ("ocean", 3),
    ("sea", 3),
];

/// Each claim memory names its entity in a fact with no object, which
/// projects no statement: the space's statements are the claims.
struct Claim {
    entity: &'static str,
    memory: &'static str,
    value: &'static str,
    cue: &'static str,
}

const CLAIMS: [Claim; 3] = [
    Claim {
        entity: "A. Johnson",
        memory: "The first notebook belongs to A. Johnson.",
        value: "violin",
        cue: "fiddle",
    },
    Claim {
        entity: "B. Smith",
        memory: "The second journal belongs to B. Smith.",
        value: "bicycle",
        cue: "pedaling",
    },
    Claim {
        entity: "C. Martin",
        memory: "The third archive belongs to C. Martin.",
        value: "ocean",
        cue: "sea",
    },
];

fn is_statement_input(text: &str) -> bool {
    CLAIMS.iter().any(|claim| text.ends_with(claim.value))
}

async fn create_claim(client: &mut Client, claim: &Claim, memory: u128) -> StatementId {
    let (subject, _) = client.extracted_entity(SPACE, claim.entity).await;
    let request = StatementCreateRequest {
        kind: StatementKindWire::Fact,
        subject,
        predicate: format!("{NAMESPACE}:likes"),
        object: StatementObjectWire::Value(StatementValueWire::Text(claim.value.into())),
        confidence: 0.8,
        evidence: EvidenceRefWire::Inline(vec![memory_bytes(memory)]),
        extractor_id: 0,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: 0,
        act_as: SPACE.act_as(SUBJECT),
    };
    let (_, body) = client.call(RequestBody::StatementCreate(request)).await;
    let ResponseBody::StatementCreate(created) = body else {
        panic!("STATEMENT_CREATE failed for {}: {body:?}", claim.value);
    };
    StatementId::from_bytes(created.statement_id)
}

async fn pointers(
    server: &support_harness::Server,
    records: &Path,
    scratch: &Path,
    statements: &[StatementId],
) -> Vec<StatementVectorPointer> {
    server.checkpoint().await;
    let db = open_copy(records, scratch).expect("open a copy of the generation records");
    let txn = db.read_txn().expect("read the generation records");
    assert_eq!(
        statement_vector_count(&txn).expect("count statement vector pointers"),
        statements.len() as u64,
        "one vector pointer per statement"
    );
    statements
        .iter()
        .map(|&id| {
            statement_vector_pointer(&txn, id)
                .expect("read statement vector pointer")
                .expect("statement has a vector pointer")
        })
        .collect()
}

async fn recall(client: &mut Client, cue: &str) -> RecallResponseFrame {
    let request = RecallRequest {
        scope: RecallScopeWire::Space,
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
    };
    let (_, body) = client.call(RequestBody::Recall(request)).await;
    let ResponseBody::Recall(frame) = body else {
        panic!("RECALL failed for {cue:?}: {body:?}");
    };
    frame
}

/// Declare the extraction fixture schema in [`SPACE`], so each claim memory
/// derives its named entity, together with the claim predicate.
async fn declare_extraction(server: &support_harness::Server) {
    let document = format!(
        "{}define predicate likes {{ kind: Fact object: Value<text> }}\n",
        support_compose::names_schema(NAMESPACE)
    );
    support_derived::declare_schema(server, SPACE, SUBJECT, &document).await;
}

/// Encodes every claim memory in [`SPACE`] and creates its claim, then waits
/// until every claim's statement vector is stored. Returns the claim memories
/// and statements in [`CLAIMS`] order.
async fn store_claims(
    server: &support_harness::Server,
    data: &Path,
    scratch: &Path,
) -> (Vec<u128>, Vec<StatementId>) {
    let mut client = Client::connect(server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;
    declare_extraction(server).await;

    let mut events = Subscription::open(server, SPACE).await;
    let mut memories = Vec::with_capacity(CLAIMS.len());
    let mut statements = Vec::with_capacity(CLAIMS.len());
    for claim in &CLAIMS {
        let memory = client.encode(SPACE, SUBJECT, claim.memory).await.memory_id;
        events.wait_for_extraction(&[memory]).await;
        memories.push(memory);
        statements.push(create_claim(&mut client, claim, memory).await);
    }
    drop(events);
    drop(client);
    wait_hint_cleared(
        data,
        NAMESPACE,
        SPACE.id(),
        SpaceWork::StatementVectors,
        scratch,
    )
    .await;
    (memories, statements)
}

/// Whether `frame` recalls `memory` through the statement holding `value`.
fn recalled_through_statement(frame: &RecallResponseFrame, memory: u128, value: &str) -> bool {
    frame.memories.iter().any(|hit| {
        hit.memory_id == memory
            && hit
                .contributing_retrievers
                .contains(&RetrieverNameWire::Statement)
            && hit
                .claims
                .iter()
                .any(|claim| matches!(&claim.value, brain_protocol::ClaimValueWire::Literal { text } if text.contains(value)))
    })
}

fn recalled(frame: &RecallResponseFrame) -> Vec<u128> {
    frame.memories.iter().map(|hit| hit.memory_id).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn statement_vectors_survive_real_keystore_restart() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let writer = KeywordDispatcher::new(KEYWORDS, MODEL);
    let provider = support_compose::composer().await;
    let server = support_compose::start_with_statement_vectors(
        data.path(),
        &[NAMESPACE],
        &provider,
        writer.clone(),
        |_| {},
    )
    .await;
    let (memories, statements) = store_claims(&server, data.path(), scratch.path()).await;
    let (identity, records) = active_records(data.path(), SPACE, Some(scratch.path()));
    let before = pointers(&server, &records, scratch.path(), &statements).await;
    assert!(
        writer.calls_matching(is_statement_input) > 0,
        "fixture must detect statement embed calls"
    );
    server.stop().await;

    let restarted = KeywordDispatcher::new(KEYWORDS, MODEL);
    let server = support_compose::start_with_statement_vectors(
        data.path(),
        &[NAMESPACE],
        &provider,
        restarted.clone(),
        |_| {},
    )
    .await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    let (reopened_identity, reopened_records) =
        active_records(data.path(), SPACE, Some(scratch.path()));
    assert_eq!(reopened_identity, identity);
    assert_eq!(
        pointers(&server, &reopened_records, scratch.path(), &statements).await,
        before,
        "replay preserves every statement vector pointer and token"
    );

    drop(recall(&mut client, "warmup").await);
    for (claim, memory) in CLAIMS.iter().zip(memories) {
        let started = Instant::now();
        loop {
            let frame = recall(&mut client, claim.cue).await;
            if recalled_through_statement(&frame, memory, claim.value) {
                break;
            }
            assert!(
                started.elapsed() < POLL_DEADLINE,
                "cue {:?} should retrieve memory {memory} through statement {:?}: memories={:?}, trace={:?}",
                claim.cue,
                claim.value,
                frame.memories,
                frame.trace
            );
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }
    drop(client);
    server.stop().await;
    assert_eq!(
        restarted.calls_matching(is_statement_input),
        0,
        "restart re-embedded statements"
    );
}

/// The first recall after a restart ranks with the space's statement vectors
/// exactly as the recall after it: a cue that only a claim's statement vector
/// reaches returns the same hits in the same order both times, the claim's
/// memory among them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_first_recall_after_a_restart_ranks_with_the_statement_vectors_like_the_next() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let provider = support_compose::composer().await;
    let start = || {
        support_compose::start_with_statement_vectors(
            data.path(),
            &[NAMESPACE],
            &provider,
            KeywordDispatcher::new(KEYWORDS, MODEL),
            |_| {},
        )
    };
    let server = start().await;
    let (memories, _) = store_claims(&server, data.path(), scratch.path()).await;
    server.stop().await;

    for (claim, memory) in CLAIMS.iter().zip(memories) {
        assert!(
            !claim.memory.contains(claim.cue) && !claim.memory.contains(claim.value),
            "only the claim's statement vector relates {:?} to its memory",
            claim.cue
        );
        let server = start().await;
        let mut client = Client::connect(&server, &[NAMESPACE]).await;
        let first = recall(&mut client, claim.cue).await;
        let second = recall(&mut client, claim.cue).await;
        drop(client);
        server.stop().await;
        assert!(
            recalled_through_statement(&second, memory, claim.value),
            "cue {:?} reaches memory {memory} through statement {:?} once the space is serving: {:?}",
            claim.cue,
            claim.value,
            second.trace
        );
        assert!(
            recalled_through_statement(&first, memory, claim.value),
            "the first recall after a restart ranks with the statement vectors: cue {:?}, trace {:?}",
            claim.cue,
            first.trace
        );
        assert_eq!(recalled(&first), recalled(&second), "cue {:?}", claim.cue);
    }
}
