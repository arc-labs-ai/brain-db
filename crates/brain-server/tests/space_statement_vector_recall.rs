#![cfg(target_os = "linux")]

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use brain_core::bounds::{active, space_registry_bounds};
use brain_core::{StatementId, VECTOR_DIM};
use brain_metadata::{statement_vector_count, SpaceWork};
use brain_planner::executor::{
    quantize, reduce, statement_vector_cue, ResidentStatementVectors, StatementSetState,
    StatementVectorAdmission, StatementVectorRow, StatementVectorWidth, StatementWarmStep,
};
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::{
    EvidenceRefWire, Frame, RecallRequest, RecallResponseFrame, RecallScopeWire, RequestBody,
    ResponseBody, RetrieverNameWire, StatementCreateRequest, StatementKindWire,
    StatementListRequest, StatementObjectWire, StatementRetractRequest, StatementValueWire,
};
use brain_server::config;
use tempfile::TempDir;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;
use tracing::field::{Field, Visit};
use tracing::{Event, Subscriber};
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::Layer;

mod support_compose;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_derived::{
    active_records, memory_bytes, namespace_paths, open_copy, read_one_frame, wait_hint_cleared,
    Client, Space, Subscription, FLAG_EOS, POLL_DEADLINE, POLL_INTERVAL,
};
use support_extraction_provider::Provider;
use support_harness::{KeywordDispatcher, Server};

const SPACE: Space = Space::new("tenant_statement_vector_recall", "claims");
const SUBJECT: &str = "reader";
const ENTITY: &str = "A. Johnson";
const MODEL: [u8; 16] = [0xE3; 16];
const VALUE: &str = "relic";
const CUE: &str = "artifact";
/// Names its entity as the subject of a fact with no object, so the fact
/// projects no statement and the space's statements are the claims a test
/// creates.
const CLAIM_EVIDENCE: &str = "The notebook belongs to A. Johnson.";
const MEMORY: &str = "A. Johnson met B. Smith on 2024-03-01T00:00:00Z.";
const ALLOWANCE: u64 = 7;

static HARNESS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// What the statement-vector worker's turn reports have counted: its turns,
/// the spaces it warmed, and the vectors it stored.
struct WarmCounts {
    turns: AtomicUsize,
    warmed: AtomicUsize,
    stored: tokio::sync::watch::Sender<usize>,
}

impl Default for WarmCounts {
    fn default() -> Self {
        Self {
            turns: AtomicUsize::new(0),
            warmed: AtomicUsize::new(0),
            stored: tokio::sync::watch::Sender::new(0),
        }
    }
}

impl WarmCounts {
    /// Wait until the worker's turns have stored `vectors` vectors in all.
    async fn wait_stored(&self, vectors: usize) {
        let mut stored = self.stored.subscribe();
        tokio::time::timeout(POLL_DEADLINE, stored.wait_for(|&total| total >= vectors))
            .await
            .unwrap_or_else(|_| panic!("the worker never stored {vectors} statement vectors"))
            .expect("the turn observer outlives the wait");
    }
}

struct WarmTurns(Arc<WarmCounts>);

impl<S: Subscriber> Layer<S> for WarmTurns {
    fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
        if event.metadata().target() == "brain_workers::workers::space_statement_vectors" {
            event.record(&mut WarmCount(&self.0));
        }
    }
}

struct WarmCount<'a>(&'a WarmCounts);

impl Visit for WarmCount<'_> {
    fn record_debug(&mut self, _: &Field, _: &dyn std::fmt::Debug) {}

    fn record_u64(&mut self, field: &Field, count: u64) {
        match field.name() {
            "warmed" => {
                self.0.warmed.fetch_add(count as usize, Ordering::Relaxed);
                self.0.turns.fetch_add(1, Ordering::Release);
            }
            "stored" if count > 0 => {
                self.0.stored.send_modify(|total| *total += count as usize);
            }
            _ => {}
        }
    }
}

struct Fixture {
    data: TempDir,
    copies: TempDir,
    dispatcher: Arc<KeywordDispatcher>,
    provider: Provider,
    width: u16,
}

/// A service principal that may also declare the space's schema.
async fn connect(server: &Server) -> Client {
    let token = server.mint_with_may_act(
        "svc",
        SPACE.id(),
        brain_metadata::api_keys::bits::ACT_AS | support_compose::GRANT,
        vec![SPACE.namespace.into()],
    );
    Client::connect_with_token(server, &token).await
}

impl Fixture {
    async fn new(width: u16) -> Self {
        support_harness::install_multi_namespace_bounds();
        Self {
            provider: support_compose::composer().await,
            data: tempfile::tempdir().expect("isolated real-keystore data"),
            copies: tempfile::tempdir().expect("store copies"),
            dispatcher: KeywordDispatcher::new(
                &[
                    (VALUE, 1),
                    (CUE, 1),
                    ("jasper", 2),
                    ("gemstone", 2),
                    ("baseline", 3),
                ],
                MODEL,
            ),
            width,
        }
    }

    async fn boot(&self) -> (Server, Client) {
        let server = support_compose::start_with_statement_vectors(
            self.data.path(),
            &[SPACE.namespace],
            &self.provider,
            self.dispatcher.clone(),
            |cfg| {
                cfg.statement_vectors.width = self.width;
                cfg.retrieval.query_embed_hedge_ms = 0;
                cfg.workers.extractor.interval_ms = 50;
            },
        )
        .await;
        let client = connect(&server).await;
        (server, client)
    }

    /// Create the space with names typed and evidence whose composed fact has
    /// no object, so the space's statements are the claims a test creates.
    async fn create_space(&self) -> (Server, Client, [u8; 16], u128) {
        let (server, mut client) = self.boot().await;
        client.create_space(SPACE, SUBJECT).await;
        let (_, declared) = client
            .call(declare_with_claims(support_compose::names_schema(
                SPACE.namespace,
            )))
            .await;
        support_compose::assert_declared(&declared);
        let mut events = Subscription::open(&server, SPACE).await;
        let encoded = client.encode(SPACE, SUBJECT, CLAIM_EVIDENCE).await;
        events.wait_for_settlement(encoded.lsn).await;
        let evidence = encoded.memory_id;
        let (entity, _) = client.extracted_entity(SPACE, ENTITY).await;
        wait_hint_cleared(
            self.data.path(),
            SPACE.namespace,
            SPACE.id(),
            SpaceWork::EntityVectors,
            self.copies.path(),
        )
        .await;
        (server, client, entity, evidence)
    }

    /// Hold every embedding call, create the claim `value`, and return once
    /// the statement-vector worker has loaded it and entered the held call.
    /// Until the hold is released the worker leaves the space writer to the
    /// test's writes.
    async fn create_held(
        &self,
        client: &mut Client,
        entity: [u8; 16],
        evidence: u128,
        value: &str,
    ) {
        let before = self.dispatcher.calls_matching(|_| true);
        self.dispatcher.hold_matching(|_| true);
        create(client, claim(entity, evidence, value)).await;
        // The embedding call starts after the worker releases the space writer.
        tokio::time::timeout(POLL_DEADLINE, async {
            while self.dispatcher.calls_matching(|_| true) == before {
                tokio::time::sleep(HELD_CALL_POLL).await;
            }
        })
        .await
        .expect("statement vector worker entered the held embedding call");
    }

    async fn create_claims(
        &self,
        client: &mut Client,
        entity: [u8; 16],
        evidence: u128,
        values: impl IntoIterator<Item = impl AsRef<str>>,
    ) {
        let mut values = values.into_iter();
        let first = values.next().expect("claim batch is nonempty");
        self.create_held(client, entity, evidence, first.as_ref())
            .await;
        for value in values {
            create(client, claim(entity, evidence, value.as_ref())).await;
        }
        self.dispatcher.release();
    }

    async fn wait_for_vectors(&self, server: &Server, expected: usize) {
        wait_hint_cleared(
            self.data.path(),
            SPACE.namespace,
            SPACE.id(),
            SpaceWork::StatementVectors,
            self.copies.path(),
        )
        .await;
        let (_, records) = active_records(self.data.path(), SPACE, Some(self.copies.path()));
        server.checkpoint().await;
        let db = open_copy(&records, self.copies.path()).expect("copy generation records");
        let txn = db.read_txn().expect("read copied generation records");
        assert_eq!(
            statement_vector_count(&txn).expect("count durable statement vectors"),
            expected as u64
        );
    }
}

/// The predicate of every claim a test creates.
const CLAIM_PREDICATE: &str = "collects";

/// SCHEMA_UPLOAD into [`SPACE`] of `extraction` with [`CLAIM_PREDICATE`]
/// declared beside it.
fn declare_with_claims(extraction: String) -> RequestBody {
    let mut actor = SPACE.act_as(SUBJECT).expect("exact space");
    actor.grant |= support_compose::GRANT;
    RequestBody::SchemaUpload(brain_protocol::SchemaUploadRequest {
        schema_document: format!(
            "{extraction}define predicate {CLAIM_PREDICATE} {{ kind: Fact object: Value<text> }}\n"
        ),
        dry_run: false,
        act_as: Some(actor),
        scope: brain_protocol::SchemaScope::Space,
    })
}

fn claim(entity: [u8; 16], memory: u128, value: &str) -> StatementCreateRequest {
    StatementCreateRequest {
        kind: StatementKindWire::Fact,
        subject: entity,
        predicate: format!("{}:{CLAIM_PREDICATE}", SPACE.namespace),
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
    let (_, body) = client.call(RequestBody::StatementCreate(claim)).await;
    let ResponseBody::StatementCreate(created) = body else {
        panic!("STATEMENT_CREATE failed: {body:?}");
    };
    created.statement_id
}

/// How often a test checks whether the worker entered a held embedding call.
const HELD_CALL_POLL: std::time::Duration = std::time::Duration::from_millis(5);

/// Claims the statement-vector worker embeds for one space in one turn: the
/// batch size the fixture's configuration leaves in force.
fn claims_per_turn() -> usize {
    config::Config::for_tests().statement_vectors.batch_size
}

/// Connections that seed claims at once.
const SEED_WRITERS: usize = 4;

/// STATEMENT_CREATE of one claim per value, spread over `writers` at once.
/// The writes queue on the space's one lane, so a write the lane refuses
/// before it runs is resent once the lane's retry hint passes. Returns the
/// writers once every claim is created.
async fn create_concurrently(
    writers: Vec<Client>,
    entity: [u8; 16],
    evidence: u128,
    values: impl Iterator<Item = String>,
) -> Vec<Client> {
    let mut shares: Vec<Vec<String>> = vec![Vec::new(); writers.len()];
    for (index, value) in values.enumerate() {
        shares[index % writers.len()].push(value);
    }
    let mut created = tokio::task::JoinSet::new();
    for (mut writer, share) in writers.into_iter().zip(shares) {
        created.spawn(async move {
            for value in share {
                let request = RequestBody::StatementCreate(claim(entity, evidence, &value));
                let (_, body) = writer.call_admitted(request).await;
                assert!(
                    matches!(body, ResponseBody::StatementCreate(_)),
                    "STATEMENT_CREATE failed: {body:?}"
                );
            }
            writer
        });
    }
    created.join_all().await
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

async fn recall(client: &mut Client, cue: &str, subject_name: &str) -> RecallResponseFrame {
    let request = RecallRequest {
        scope: RecallScopeWire::Space,
        trace: true,
        cue_text: cue.into(),
        subject_name: subject_name.into(),
        max_results: ALLOWANCE as u32,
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

fn statement_limits(answer: &RecallResponseFrame) -> Vec<u64> {
    answer
        .trace
        .as_ref()
        .expect("requested RECALL trace")
        .retrievers
        .iter()
        .filter(|lane| lane.name == RetrieverNameWire::Statement)
        .map(|lane| {
            lane.status_detail
                .strip_prefix("limit=")
                .expect("statement allowance in trace")
                .parse()
                .expect("numeric statement allowance")
        })
        .collect()
}

fn cites(answer: &RecallResponseFrame, memory: u128, value: &str) -> bool {
    answer.memories.iter().any(|hit| {
        hit.memory_id == memory
            && hit
                .contributing_retrievers
                .contains(&RetrieverNameWire::Statement)
            && hit
                .claims
                .iter()
                .any(|claim| matches!(&claim.value, brain_protocol::ClaimValueWire::Literal { text } if text.ends_with(value)))
    })
}

async fn wait_for_vector_lane(client: &mut Client, cue: &str, lanes: usize) -> RecallResponseFrame {
    tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let answer = recall(client, cue, "").await;
            if statement_limits(&answer).len() == lanes {
                return answer;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("statement-vector lane becomes available")
}

#[tokio::test]
async fn semantic_statement_recall_reuses_the_cue_embedding() {
    let _harness = HARNESS.lock().await;
    let fixture = Fixture::new(256).await;
    let (server, mut client, entity, evidence) = fixture.create_space().await;
    fixture
        .create_claims(&mut client, entity, evidence, [VALUE, "jasper"])
        .await;
    fixture.wait_for_vectors(&server, 2).await;

    let embedded = fixture.dispatcher.embedded();
    let statement_text = embedded
        .iter()
        .find(|text| text.ends_with(VALUE))
        .expect("dispatcher embedded the statement text");
    assert!(statement_text
        .split(|c: char| !c.is_alphanumeric())
        .all(|token| !token.eq_ignore_ascii_case(CUE)));
    assert_eq!(
        fixture.dispatcher.vector_of(statement_text),
        fixture.dispatcher.vector_of(CUE)
    );
    assert_ne!(
        fixture.dispatcher.vector_of(CLAIM_EVIDENCE),
        fixture.dispatcher.vector_of(CUE)
    );
    let warm = wait_for_vector_lane(&mut client, CUE, 2).await;
    assert!(cites(&warm, evidence, VALUE));

    let before = fixture.dispatcher.calls_matching(|_| true);
    let cue_before = fixture.dispatcher.calls_matching(|text| text == CUE);
    let answer = recall(&mut client, CUE, "").await;
    assert!(cites(&answer, evidence, VALUE));
    assert_eq!(fixture.dispatcher.calls_matching(|_| true) - before, 1);
    assert_eq!(
        fixture.dispatcher.calls_matching(|text| text == CUE) - cue_before,
        1
    );

    drop(client);
    server.stop().await;
}

#[test]
fn statement_vector_probe_has_bounded_scoring_work() {
    let width = StatementVectorWidth::new(256).expect("valid width");
    let cap = NonZeroUsize::new(2_000).expect("nonzero row cap");
    let dispatcher = KeywordDispatcher::new(&[(VALUE, 1), (CUE, 1)], MODEL);
    let vector = quantize(&reduce(&dispatcher.vector_of(VALUE), width).expect("valid vector"));
    let cue = statement_vector_cue(&dispatcher.vector_of(CUE), width).expect("valid cue");
    for size in [200_u64, 2_000] {
        let set = ResidentStatementVectors::cold();
        assert!(matches!(
            set.begin_warm(cap, width, size),
            StatementWarmStep::Continue
        ));
        let rows = (1..=size)
            .map(|id| {
                StatementVectorRow::new(
                    StatementId::from_bytes(u128::from(id).to_be_bytes()),
                    MODEL,
                    vector.clone(),
                )
            })
            .collect();
        assert!(matches!(
            set.absorb_page(rows, true, 1),
            StatementWarmStep::Published { .. }
        ));
        let hits = set.top_k(&cue, MODEL, 3);
        assert_eq!(hits.hits().len(), 3);
        assert_eq!(hits.scanned(), set.scanned_rows());
        assert!((size..=cap.get() as u64).contains(&hits.scanned()));
    }
}

#[tokio::test]
async fn statement_vector_lane_survives_concurrent_statement_writes() {
    let _harness = HARNESS.lock().await;
    let fixture = Fixture::new(256).await;
    let (server, mut reader, entity, evidence) = fixture.create_space().await;
    let mut writer = Client::connect(&server, &[SPACE.namespace]).await;
    fixture
        .create_claims(&mut writer, entity, evidence, [VALUE, "baseline"])
        .await;
    fixture.wait_for_vectors(&server, 2).await;
    assert!(cites(
        &wait_for_vector_lane(&mut reader, CUE, 2).await,
        evidence,
        VALUE
    ));

    let withdrawn = create(&mut writer, claim(entity, evidence, "jasper item 0")).await;
    fixture.wait_for_vectors(&server, 3).await;
    assert!(cites(
        &wait_for_vector_lane(&mut reader, "gemstone", 2).await,
        evidence,
        "jasper item 0"
    ));

    let (retracted, withdrawals) = tokio::sync::watch::channel(0);
    let writes = async {
        retract(&server, withdrawn).await;
        retracted.send_replace(1);
        for index in 1..4 {
            let value = format!("jasper item {index}");
            let statement = create(&mut writer, claim(entity, evidence, &value)).await;
            fixture.wait_for_vectors(&server, 3).await;
            retract(&server, statement).await;
            retracted.send_replace(index + 1);
            fixture.wait_for_vectors(&server, 2).await;
        }
    };
    let reads = async {
        loop {
            let acknowledged = *withdrawals.borrow();
            let answer = recall(&mut reader, "gemstone", "").await;
            for index in 0..acknowledged {
                assert!(!cites(&answer, evidence, &format!("jasper item {index}")));
            }
            if acknowledged == 4 {
                break;
            }
        }
    };
    tokio::time::timeout(POLL_DEADLINE, async { tokio::join!(writes, reads) })
        .await
        .expect("reads and writes both finish");
    fixture.wait_for_vectors(&server, 2).await;
    assert!(cites(
        &wait_for_vector_lane(&mut reader, CUE, 2).await,
        evidence,
        VALUE
    ));

    drop(writer);
    drop(reader);
    server.stop().await;
}

#[tokio::test]
async fn over_capacity_statement_set_drops_the_lane_without_scoring() {
    let _harness = HARNESS.lock().await;
    let warm_turns = Arc::new(WarmCounts::default());
    tracing::subscriber::set_global_default(
        tracing_subscriber::registry().with(WarmTurns(Arc::clone(&warm_turns))),
    )
    .expect("install the statement-vector turn observer");
    let width = VECTOR_DIM as u16;
    let fixture = Fixture::new(width).await;
    let (server, mut client, entity, evidence) = fixture.create_space().await;
    let machine = active();
    let cap = space_registry_bounds(machine, machine.requests_per_shard)
        .slot_store()
        .statement_vector_rows(width);
    let count = cap.get() + 1;
    // The worker embeds one batch per space each turn and backs off from a
    // space whose writer is taken. Each seeding round creates its first claim,
    // lets the worker load it and hold in its embedding call, creates one
    // batch more meanwhile, and releases the call: the woken turn after the
    // commit takes that batch, and the round ends once every claim is stored.
    let mut writers = Vec::with_capacity(SEED_WRITERS);
    for _ in 0..SEED_WRITERS {
        writers.push(connect(&server).await);
    }
    let seeded_before = *warm_turns.stored.borrow();
    let round = 1 + claims_per_turn();
    for start in (0..count).step_by(round) {
        let end = (start + round).min(count);
        fixture
            .create_held(
                &mut writers[0],
                entity,
                evidence,
                &format!("relic item {start}"),
            )
            .await;
        writers = create_concurrently(
            writers,
            entity,
            evidence,
            (start + 1..end).map(|index| format!("relic item {index}")),
        )
        .await;
        fixture.dispatcher.release();
        warm_turns.wait_stored(seeded_before + end).await;
    }
    drop(writers);
    fixture.wait_for_vectors(&server, count).await;

    let set = ResidentStatementVectors::cold();
    let width = StatementVectorWidth::new(width).expect("valid width");
    assert!(matches!(
        set.begin_warm(cap, width, count as u64),
        StatementWarmStep::OverCapacity
    ));
    assert_eq!(set.state(), StatementSetState::OverCapacity);
    let cue = statement_vector_cue(&fixture.dispatcher.vector_of(CUE), width).expect("valid cue");
    for _ in 0..3 {
        assert_eq!(
            set.admission(Some(MODEL)),
            StatementVectorAdmission::NotWarm { warm_wanted: false }
        );
        assert_eq!(set.top_k(&cue, MODEL, 3).scanned(), 0);
    }

    let lexical_cue = "notebook";
    assert_ne!(
        fixture.dispatcher.vector_of(CLAIM_EVIDENCE),
        fixture.dispatcher.vector_of(lexical_cue)
    );
    let first = recall(&mut client, lexical_cue, "").await;
    let whole = statement_limits(&first);
    assert_eq!(whole.len(), 1, "only the lexical statement lane");

    let before = fixture.dispatcher.calls_matching(|_| true);
    for _ in 0..6 {
        let answer = recall(&mut client, lexical_cue, "").await;
        assert_eq!(statement_limits(&answer), whole);
        assert!(
            answer.memories.iter().any(|hit| {
                hit.memory_id == evidence
                    && hit
                        .contributing_retrievers
                        .contains(&RetrieverNameWire::Lexical)
            }),
            "lexical evidence missing: {answer:?}"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
    assert_eq!(fixture.dispatcher.calls_matching(|_| true) - before, 6);
    let last_turn = warm_turns.turns.load(Ordering::Acquire);
    tokio::time::timeout(POLL_DEADLINE, async {
        while warm_turns.turns.load(Ordering::Acquire) <= last_turn {
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("the worker completes a turn after the repeated recalls");
    assert_eq!(
        warm_turns.warmed.load(Ordering::Relaxed),
        0,
        "the first recall settles the set over capacity itself, and no recall asks the worker to warm it"
    );

    drop(client);
    server.stop().await;
}

#[tokio::test]
async fn unadmitted_statement_vector_lane_leaves_lexical_the_whole_allowance() {
    let _harness = HARNESS.lock().await;
    let fixture = Fixture::new(256).await;
    let (server, mut client, entity, evidence) = fixture.create_space().await;
    fixture
        .create_claims(
            &mut client,
            entity,
            evidence,
            (0..ALLOWANCE).map(|index| format!("relic item {index}")),
        )
        .await;
    fixture.wait_for_vectors(&server, ALLOWANCE as usize).await;
    drop(client);
    server.stop().await;

    let (server, mut client) = fixture.boot().await;
    // A cue that cannot be embedded admits no statement vector lane.
    fixture.dispatcher.fail_texts(&[VALUE]);
    let unembedded = recall(&mut client, VALUE, "").await;
    let [whole] = statement_limits(&unembedded)[..] else {
        panic!("the lexical statement lane alone holds the allowance");
    };
    fixture.dispatcher.fail_texts(&[]);
    // Each admitted lane takes a share and the shares spend the whole allowance.
    let embedded = recall(&mut client, VALUE, "").await;
    let shares = statement_limits(&embedded);
    assert_eq!(shares.len(), 2, "{shares:?}");
    assert!(shares.iter().all(|&share| share != 0), "{shares:?}");
    assert_eq!(shares.iter().sum::<u64>(), whole);
    // A subject hint resolves the cue's slots and opens no further lane.
    let with_subject = recall(&mut client, VALUE, ENTITY).await;
    let shares = statement_limits(&with_subject);
    assert_eq!(shares.len(), 2);
    assert!(shares.iter().all(|&share| share != 0), "{shares:?}");
    assert_eq!(shares.iter().sum::<u64>(), whole);
    let trace = with_subject.trace.as_ref().expect("requested trace");
    for lane in trace
        .retrievers
        .iter()
        .filter(|lane| lane.name == RetrieverNameWire::Statement)
    {
        assert_eq!(lane.candidate_count, 1);
        assert_eq!(lane.candidates.len(), 1);
        assert_eq!(lane.candidates[0].item_id, evidence);
    }
    let fusion = trace.fusion.as_ref().expect("fusion trace");
    let source = fusion
        .items
        .iter()
        .find(|item| item.memory_id == evidence)
        .expect("claim source in fusion");
    assert_eq!(
        source
            .lane_scores
            .iter()
            .filter(|(name, _)| *name == RetrieverNameWire::Statement)
            .count(),
        1
    );

    drop(client);
    server.stop().await;
}

/// The instant of the memory's dated fact, 2024-03-01T00:00:00Z.
const EVENT_AT: &str = "1709251200000000000";
/// A cue the composed statement's lexical document answers: its object's name.
const STATEMENT_CUE: &str = "Smith";

/// Boot with the extraction fixtures; the provider answers for as long as the
/// returned handle lives.
async fn boot_lexical(data: &std::path::Path) -> (Server, Client, Provider) {
    support_harness::install_multi_namespace_bounds();
    let dispatcher = KeywordDispatcher::new(&[(MEMORY, 1), (STATEMENT_CUE, 2)], MODEL);
    let provider = support_compose::composer().await;
    let server =
        support_compose::start(data, SPACE.namespace, &provider, dispatcher, |spawn| spawn).await;
    let client = connect(&server).await;
    (server, client, provider)
}

/// Create the space, encode [`MEMORY`] and wait for its extraction, which
/// commits the composed dated fact as a statement citing the memory.
async fn extracted_event(server: &Server, client: &mut Client) -> (u128, [u8; 16]) {
    client.create_space(SPACE, SUBJECT).await;
    let (_, declared) = client
        .call(declare_with_claims(support_compose::schema(
            SPACE.namespace,
        )))
        .await;
    support_compose::assert_declared(&declared);
    let mut events = Subscription::open(server, SPACE).await;
    let memory = client.encode(SPACE, SUBJECT, MEMORY).await.memory_id;
    events.wait_for_extraction(&[memory]).await;
    let evidence = EvidenceRefWire::Inline(vec![memory_bytes(memory)]);
    let request = StatementListRequest {
        subject: [0; 16],
        predicate: String::new(),
        kind: 0,
        min_confidence: 0.0,
        time_range_start_unix_nanos: 0,
        time_range_end_unix_nanos: 0,
        only_current: false,
        include_tombstoned: false,
        limit: 10,
        cursor: Vec::new(),
        act_as: SPACE.act_as(SUBJECT),
    };
    let (_, response) = client.call(RequestBody::StatementList(request)).await;
    let ResponseBody::StatementList(list) = response else {
        panic!("STATEMENT_LIST failed: {response:?}");
    };
    let event =
        list.items
            .iter()
            .find(|row| {
                row.evidence == evidence && row.assertion_times.iter().any(|citation| matches!(
                citation.time, brain_core::nodes::ProjectedAssertionTime::Stated { bounds, .. }
                if matches!(bounds.start(), brain_core::nodes::AssertionTimeBound::Known(
                    brain_core::time::TimePoint::Instant(start)
                ) if start.to_string() == EVENT_AT)
            ))
            })
            .expect("the composed dated fact is a statement citing the memory")
            .statement_id;
    (memory, event)
}

fn promoted(answer: &RecallResponseFrame, memory: u128, statement: [u8; 16]) -> bool {
    answer
        .trace
        .as_ref()
        .expect("requested trace")
        .assembly
        .statement_sourced
        .iter()
        .any(|source| source.memory_id == memory && source.statement_id == statement)
}

async fn wait_for_lexical_promotion(client: &mut Client, memory: u128, statement: [u8; 16]) {
    let started = std::time::Instant::now();
    loop {
        let answer = recall(client, STATEMENT_CUE, "").await;
        assert!(
            started.elapsed() < POLL_DEADLINE || promoted(&answer, memory, statement),
            "the extracted statement promotes its source through lexical recall: {answer:?}"
        );
        if promoted(&answer, memory, statement) {
            assert_eq!(
                statement_limits(&answer).len(),
                1,
                "only the lexical statement lane"
            );
            assert!(answer.memories.iter().any(|hit| {
                hit.memory_id == memory
                    && hit
                        .contributing_retrievers
                        .contains(&RetrieverNameWire::Statement)
            }));
            break;
        }
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

#[tokio::test]
async fn extracted_statement_promotes_its_source_through_lexical_recall() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated data");
    let (server, mut client, _provider) = boot_lexical(data.path()).await;
    let (memory, event) = extracted_event(&server, &mut client).await;
    wait_for_lexical_promotion(&mut client, memory, event).await;
    drop(client);
    server.stop().await;
}

#[tokio::test]
async fn extracted_statement_promotion_survives_a_statement_index_rebuild() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated data");
    let (server, mut client, _provider) = boot_lexical(data.path()).await;
    let (memory, event) = extracted_event(&server, &mut client).await;
    wait_for_lexical_promotion(&mut client, memory, event).await;
    drop(client);
    server.stop().await;

    let (generation, _) = support_derived::active_records(data.path(), SPACE, None);
    let namespace = namespace_paths(data.path(), SPACE.namespace, None);
    let index =
        brain_storage::SpaceGenerationPaths::new(&data.path().join("0"), &namespace, generation)
            .unwrap()
            .derived()
            .join(brain_storage::layout::STATEMENTS_TANTIVY_DIR);
    std::fs::remove_dir_all(&index).expect("discard the derived statement index");

    let (server, mut client, _provider) = boot_lexical(data.path()).await;
    wait_for_lexical_promotion(&mut client, memory, event).await;
    drop(client);
    server.stop().await;
}

#[tokio::test]
async fn retracted_extracted_statement_no_longer_promotes_its_source() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated data");
    let (server, mut client, _provider) = boot_lexical(data.path()).await;
    let (memory, event) = extracted_event(&server, &mut client).await;
    wait_for_lexical_promotion(&mut client, memory, event).await;

    retract(&server, event).await;
    let answer = recall(&mut client, STATEMENT_CUE, "").await;
    assert!(!promoted(&answer, memory, event));
    assert!(!answer.memories.iter().any(|hit| {
        hit.memory_id == memory
            && hit
                .contributing_retrievers
                .contains(&RetrieverNameWire::Statement)
    }));
    drop(client);
    server.stop().await;
}

#[tokio::test]
async fn entity_anchored_lexical_recall_still_renders_the_claim() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated data");
    let (server, mut client, _provider) = boot_lexical(data.path()).await;
    let (memory, _) = extracted_event(&server, &mut client).await;
    let (entity, _) = client.extracted_entity(SPACE, ENTITY).await;
    let statement = create(&mut client, claim(entity, memory, VALUE)).await;
    tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let answer = recall(&mut client, VALUE, "").await;
            if promoted(&answer, memory, statement) {
                assert!(cites(&answer, memory, VALUE));
                break;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("entity claim promotes its source through lexical recall");
    drop(client);
    server.stop().await;
}

const CRASH_RECORDS: &str = "BRAIN_TEST_CRASH_RECORDS";
const RECOVERY_CHILD: &str = "BRAIN_TEST_RECOVERY_CHILD";

fn records_recovery_required(path: &std::path::Path) -> bool {
    use std::io::Read;

    let mut header = [0; 10];
    std::fs::File::open(path)
        .expect("open records header")
        .read_exact(&mut header)
        .expect("read records header");
    assert_eq!(&header[..9], b"redb\x1a\n\xa9\r\n");
    header[9] & 2 != 0
}

#[test]
#[ignore = "subprocess fixture for an unclean records close"]
fn exit_with_dirty_statement_records() {
    let path = std::env::var_os(CRASH_RECORDS).expect("records path from parent");
    let db = redb::Database::builder()
        .open(path)
        .expect("open existing records for the crash fixture");
    let write = db.begin_write().expect("begin a records transaction");
    write
        .open_table(redb::TableDefinition::<u64, u64>::new("crash_fixture"))
        .expect("open crash fixture table")
        .insert(1, 1)
        .expect("write crash fixture row");
    write.commit().expect("commit before exiting");
    std::process::exit(0);
}

fn leave_records_dirty(path: &std::path::Path) {
    let status = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", "exit_with_dirty_statement_records", "--ignored"])
        .env(CRASH_RECORDS, path)
        .status()
        .expect("run records crash fixture");
    assert!(status.success(), "records crash fixture exited {status}");
    assert!(records_recovery_required(path));
    let mut builder = redb::Database::builder();
    builder.set_repair_callback(|repair| repair.abort());
    assert!(matches!(
        builder.open_read_only(path),
        Err(redb::DatabaseError::RepairAborted)
    ));
}

#[tokio::test]
async fn statement_records_repair_on_boot_and_reopen_cleanly() {
    const TEST: &str = "statement_records_repair_on_boot_and_reopen_cleanly";
    if std::env::var_os(RECOVERY_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args(["--exact", TEST, "--nocapture"])
            .env(RECOVERY_CHILD, "1")
            .output()
            .expect("run isolated recovery and capture startup logs");
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 test output");
        assert!(
            output.status.success(),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let events: Vec<serde_json::Value> = stdout
            .lines()
            .filter(|line| line.starts_with('{'))
            .map(|line| serde_json::from_str(line).expect("structured startup event"))
            .collect();
        let warnings: Vec<_> = events
            .iter()
            .filter(|event| event["fields"]["message"] == "space records repaired")
            .collect();
        assert_eq!(warnings.len(), 1, "one repair event for the generation");
        assert_eq!(warnings[0]["level"], "WARN");
        assert_eq!(
            warnings[0]["fields"]["space"],
            brain_core::SpaceId::from(SPACE.id()).0.to_string()
        );
        let counts: Vec<_> = events
            .iter()
            .filter(|event| event["fields"]["message"] == "shard ready")
            .map(|event| event["fields"]["space_records_repaired"].as_u64())
            .collect();
        assert_eq!(counts, [Some(0), Some(1), Some(0)]);
        return;
    }

    tracing::subscriber::set_global_default(
        tracing_subscriber::fmt().with_ansi(false).json().finish(),
    )
    .expect("capture structured startup events");
    let data = tempfile::tempdir().expect("isolated data");
    let (server, mut client, _provider) = boot_lexical(data.path()).await;
    let (memory, statement) = extracted_event(&server, &mut client).await;
    wait_for_lexical_promotion(&mut client, memory, statement).await;
    drop(client);
    server.stop().await;
    let (_, records) = active_records(data.path(), SPACE, None);
    assert!(!records_recovery_required(&records));
    leave_records_dirty(&records);

    for _ in 0..2 {
        let (server, mut client, _provider) = boot_lexical(data.path()).await;
        wait_for_lexical_promotion(&mut client, memory, statement).await;
        drop(client);
        server.stop().await;
        assert!(!records_recovery_required(&records));
    }
}

#[tokio::test]
async fn irreparable_statement_records_leave_sibling_space_serving() {
    let _harness = HARNESS.lock().await;
    let sibling = Space::new(SPACE.namespace, "healthy");
    let data = tempfile::tempdir().expect("isolated data");
    let (server, mut client, _provider) = boot_lexical(data.path()).await;
    client.create_space(SPACE, SUBJECT).await;
    client.create_space(sibling, SUBJECT).await;
    drop(client);
    server.stop().await;

    let (_, records) = active_records(data.path(), SPACE, None);
    leave_records_dirty(&records);
    std::fs::OpenOptions::new()
        .write(true)
        .open(&records)
        .expect("open fixture records for truncation")
        .set_len(10)
        .expect("truncate the dirty generation beyond repair");

    let (server, mut client, _provider) = boot_lexical(data.path()).await;
    let (_, response) = client
        .call(RequestBody::Encode(brain_protocol::EncodeRequest {
            source_context: None,
            text: MEMORY.into(),
            session_id: 0,
            txn_id: None,
            act_as: SPACE.act_as(SUBJECT),
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        }))
        .await;
    // A space whose storage failed its repair check refuses every operation
    // as a permanent fault; its sibling keeps serving.
    assert!(
        matches!(&response, ResponseBody::Error(error)
            if error.code == brain_protocol::ErrorCodeWire::UnrecoverableInternal),
        "{response:?}"
    );
    client.encode(sibling, SUBJECT, MEMORY).await;
    drop(client);
    server.stop().await;
}
