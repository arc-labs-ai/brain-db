#![cfg(target_os = "linux")]

mod support_compose;
mod support_derived;
mod support_exchange;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;
mod support_occurrence;

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

use brain_core::nodes::{
    EventContribution, EventId, EventIdentity, EventInterval, EventParticipant, EventRecord,
    EventRole, EventSourceKey, EventTime, EventTimes, UnresolvedEventTimeReason,
};
use brain_core::truth::claim::WriterChannel;
use brain_core::{EntityId, MemoryId, PredicateId};
use brain_metadata::api_keys::bits;
use brain_metadata::space_stats::OpenStatementRows;
use brain_metadata::{
    event_postings, publish_event, EventLookup, EventPostingStart, EventProjection, MetadataDb,
};
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::connection::stream::ByeRequest;
use brain_protocol::ops::memory::{
    EventIncompleteReasonWire, EventOperandWire, EventOperatorWire, EventPageValueWire,
    EventProjectionWire, EventResultWire, EventValueWire, EventWitnessWire, RecallResponseFrame,
    TraceSpan,
};
use brain_protocol::{
    AnswerShapeWire, ErrorCodeWire, Frame, Opcode, RecallRequest, RequestBody, ResolvedCell,
    ResponseBody, StatementValueWire, WantWire,
};
use brain_server::config;
use redb::ReadableTable;
use serde_bytes::ByteBuf;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;
use tokio::time::Instant;

use support_derived::{Client, Space, Subscription, FLAG_EOS, POLL_DEADLINE};
use support_extraction_provider::Provider;
use support_harness::{KeywordDispatcher, Server};
use support_occurrence::{PREDICATE, SIBLING, SPACE, SUBJECT};

const LEFT: &str = "A. Avery";
const RIGHT: &str = "B. Blair";
const VALUE: EventProjectionWire = EventProjectionWire::Value { schema_type: None };
const EVENT_ID: EventProjectionWire = EventProjectionWire::EventId {};
/// 2023-11-14T22:13:20Z: facts dated one second apart around it.
const WINDOW_START: u64 = 1_700_000_000_000_000_000;
const SECOND: u64 = 1_000_000_000;
/// How long the shard under test keeps an event page resumable after its
/// cursor is issued.
const CURSOR_IDLE: Duration = Duration::from_secs(8);

struct WireClient {
    stream: TcpStream,
    next_stream: u32,
}

impl WireClient {
    async fn connect(server: &Server, token: &[u8]) -> Self {
        let mut client = Self {
            stream: TcpStream::connect(server.data_plane_addr)
                .await
                .expect("connect native client"),
            next_stream: 1,
        };
        client
            .send(
                0,
                RequestBody::Hello(HelloPayload {
                    client_id: "event-operators-test".into(),
                    protocol_version: brain_protocol::PROTOCOL_VERSION,
                    capabilities: HelloCapabilities { streaming: true },
                }),
            )
            .await;
        let welcome = support_derived::read_one_frame(&mut client.stream).await;
        assert_eq!(welcome.header.opcode_u16(), Opcode::Welcome.as_u16());
        client
            .send(
                0,
                RequestBody::Auth(AuthPayload {
                    method: AuthMethod::Token,
                    credentials: AuthCredentials::Token(token.into()),
                }),
            )
            .await;
        let auth = support_derived::read_one_frame(&mut client.stream).await;
        assert_eq!(auth.header.opcode_u16(), Opcode::AuthOk.as_u16());
        client
    }

    async fn send(&mut self, stream_id: u32, request: RequestBody) {
        let frame = support_harness::with_request_envelope(Frame::new(
            request.opcode().as_u16(),
            FLAG_EOS,
            stream_id,
            request.encode(),
        ));
        self.stream.write_all(&frame.encode()).await.expect("send");
    }

    async fn recall(&mut self, request: RecallRequest) -> ResponseBody {
        let stream_id = self.next_stream;
        self.next_stream += 2;
        self.send(stream_id, RequestBody::Recall(request)).await;
        let frame = tokio::time::timeout(
            POLL_DEADLINE,
            support_derived::read_one_frame(&mut self.stream),
        )
        .await
        .expect("terminal RECALL frame");
        assert_eq!(frame.header.stream_id_u32(), stream_id);
        assert_eq!(frame.header.flags_u8(), FLAG_EOS);
        let opcode = Opcode::from_u16(frame.header.opcode_u16()).expect("response opcode");
        assert!(matches!(opcode, Opcode::RecallResp | Opcode::Error));
        ResponseBody::decode(opcode, support_harness::operation_frame_body(&frame))
            .expect("native RECALL response")
    }

    async fn answer(&mut self, request: RecallRequest) -> RecallResponseFrame {
        let body = self.recall(request).await;
        let ResponseBody::Recall(answer) = body else {
            panic!("expected RECALL answer, got {body:?}");
        };
        assert!(answer.is_final);
        answer
    }

    async fn event(&mut self, space: Space, operator: EventOperatorWire) -> EventResultWire {
        let answer = self.answer(event_request(space, operator)).await;
        assert!(answer.memories.is_empty());
        assert!(answer.claims.is_empty());
        assert!(answer.claims_next_cursor.is_empty());
        assert!(answer.cell.is_none());
        answer.event_result.expect("explicit event result")
    }

    async fn refuse(&mut self, request: RecallRequest, code: ErrorCodeWire, case: &str) {
        let body = self.recall(request).await;
        let ResponseBody::Error(error) = body else {
            panic!("{case}: expected refusal, got {body:?}");
        };
        assert_eq!(error.code, code, "{case}: {error:?}");
        assert!(error.details.is_none(), "{case}: {error:?}");
    }

    async fn finish(mut self) {
        self.send(0, RequestBody::Bye(ByeRequest { reason: None }))
            .await;
        let frame = tokio::time::timeout(
            POLL_DEADLINE,
            support_derived::read_one_frame(&mut self.stream),
        )
        .await
        .expect("connection farewell");
        assert_eq!(frame.header.stream_id_u32(), 0);
        assert_eq!(frame.header.opcode_u16(), Opcode::Bye.as_u16());
        assert_eq!(frame.header.flags_u8(), FLAG_EOS);
    }
}

/// The quoted text of lot `number`. Literal values order by their UTF-8 bytes.
fn lot(number: u32) -> String {
    format!("lot {number}")
}

enum Object<'a> {
    /// A numbered lot, stored as its quoted text ([`lot`]).
    Literal(u32),
    /// A detected name, stored as its entity.
    Entity(&'a str),
}

struct EventWriter<'a> {
    client: &'a mut Client,
    events: Subscription,
    script: &'a support_occurrence::Script,
    space: Space,
}

impl<'a> EventWriter<'a> {
    async fn new(
        server: &Server,
        client: &'a mut Client,
        script: &'a support_occurrence::Script,
        space: Space,
    ) -> Self {
        Self {
            client,
            events: Subscription::open(server, space).await,
            script,
            space,
        }
    }

    /// Write `label: actor recorded object.`, its fact dated at the UTC
    /// second `at` when given.
    async fn write(
        &mut self,
        label: &str,
        actor: &str,
        object: Object<'_>,
        at: Option<&str>,
    ) -> EventWitnessWire {
        let object = match object {
            Object::Literal(value) => lot(value),
            Object::Entity(name) => name.to_owned(),
        };
        let text = match at {
            Some(at) => format!("{label}: {actor} recorded {object} at {at}."),
            None => format!("{label}: {actor} recorded {object}."),
        };
        let fact = match at {
            Some(at) => support_occurrence::dated_fact(&text, actor, &object, at),
            None => support_occurrence::fact(&text, actor, &object),
        };
        support_occurrence::script(self.script, &text, vec![fact]);
        let memory =
            support_exchange::encode(self.client, self.space, SUBJECT, 0, &text, None).await;
        self.events.wait_for_extraction(&[memory]).await;
        EventWitnessWire {
            memory_id: memory,
            span: TraceSpan::new(0, text.len().try_into().expect("short source"))
                .expect("source span"),
        }
    }
}

fn seed_over_budget(data: &Path, witness: EventWitnessWire, actor: EntityId) -> PredicateId {
    let (identity, records) = support_derived::active_records(data, SIBLING, None);
    let db = MetadataDb::open(records).expect("stopped fixture generation");
    let seed = {
        let read = db.read_txn().expect("read native seed");
        let page = event_postings(
            &read,
            &EventLookup::Source(MemoryId::from_raw(witness.memory_id)),
            EventProjection::Event,
            None,
            EventPostingStart::First,
            8,
        )
        .expect("read seed posting");
        assert_eq!(page.postings.len(), 1);
        page.postings.into_iter().next().expect("seed event")
    };
    let span = seed
        .witness()
        .check("budget: A. Avery recorded lot 10.")
        .expect("validated seed citation");
    let txn = db.write_txn().expect("event fixture transaction");
    let scope = txn
        .open_statement_rows()
        .expect("seed fact table")
        .get(seed.fact_id().to_bytes())
        .expect("load seed fact")
        .expect("current seed fact")
        .value()
        .scope();
    for candidate in 0..1_024 {
        let source = EventSourceKey::new(span, 2, candidate);
        let event = EventRecord::new(
            EventIdentity::Canonical(EventId::from_source(identity.generation(), source)),
            None,
            seed.predicate(),
            EventTimes::new(
                EventTime::Unresolved {
                    reason: UnresolvedEventTimeReason::Absent,
                },
                None,
                seed.recorded_at_unix_nanos(),
            ),
            vec![EventParticipant::new(actor, EventRole::Actor)],
            vec![EventContribution::new(
                source,
                WriterChannel::first_party(0).source_group(),
                seed.fact_id(),
            )],
        )
        .expect("validated fixture event");
        publish_event(&txn, scope, &event).expect("populate generation event postings");
    }
    txn.commit().expect("seal event scan fixture");
    seed.predicate()
}

fn event_request(space: Space, operator: EventOperatorWire) -> RecallRequest {
    RecallRequest {
        act_as: space.act_as(SUBJECT),
        event_operator: Some(operator),
        time_window: None,
        ..support_exchange::request("", 1)
    }
}

fn operand(actors: impl IntoIterator<Item = EntityId>) -> EventOperandWire {
    EventOperandWire::new(actors, []).expect("exact operand")
}

fn list(
    operand: &EventOperandWire,
    projection: EventProjectionWire,
    page_size: u32,
    cursor: Option<ByteBuf>,
) -> EventOperatorWire {
    EventOperatorWire::List {
        operand: operand.clone(),
        projection,
        cursor,
        page_size: Some(page_size),
    }
}

fn count(operand: &EventOperandWire, projection: EventProjectionWire) -> EventOperatorWire {
    EventOperatorWire::CountDistinct {
        operand: operand.clone(),
        projection,
    }
}

/// The occurrence fixture's shard, with event pages resumable for
/// [`CURSOR_IDLE`].
async fn boot_with_cursor_idle(path: &Path, provider: &Provider) -> (Server, Client) {
    support_harness::install_multi_namespace_bounds();
    let embed = KeywordDispatcher::new(&[("unmatched-embedding-token", 0)], [0x34; 16]);
    let server = support_compose::start(path, SPACE.namespace, provider, embed, |spawn| {
        spawn.with_event_cursor_idle(CURSOR_IDLE)
    })
    .await;
    let client = Client::connect(&server, &[SPACE.namespace]).await;
    (server, client)
}

/// A cursor refused by `case` was refused for what the case changed, not
/// because its lease had already run out.
fn assert_within_lease(issued: Instant, case: &str) {
    let held = issued.elapsed();
    assert!(
        held < CURSOR_IDLE,
        "{case}: the cursor was held {held:?}, past its {CURSOR_IDLE:?} lease"
    );
}

fn page(result: EventResultWire) -> (Vec<EventPageValueWire>, Option<ByteBuf>) {
    let EventResultWire::CompletePage {
        values,
        next_cursor,
    } = result
    else {
        panic!("expected complete page, got {result:?}");
    };
    (values, next_cursor)
}

fn full_page(result: EventResultWire) -> Vec<EventPageValueWire> {
    let (values, cursor) = page(result);
    assert!(cursor.is_none(), "complete enumeration has no continuation");
    values
}

fn sorted_witnesses(witnesses: &[EventWitnessWire]) -> Vec<EventWitnessWire> {
    let mut sorted = witnesses.to_vec();
    sorted.sort_unstable_by_key(|w| (w.memory_id, w.span.start(), w.span.end()));
    sorted
}

#[track_caller]
fn assert_literals(rows: &[EventPageValueWire], expected: &[(&str, &[EventWitnessWire])]) {
    assert_eq!(rows.len(), expected.len(), "{rows:?}");
    for (row, (value, witnesses)) in rows.iter().zip(expected) {
        assert_eq!(
            row.value(),
            &EventValueWire::Scalar {
                value: StatementValueWire::Text((*value).to_owned())
            }
        );
        assert_eq!(
            sorted_witnesses(row.witnesses()),
            sorted_witnesses(witnesses)
        );
    }
}

#[track_caller]
fn assert_same_rows(rows: &[EventPageValueWire], expected: &[EventPageValueWire]) {
    assert_eq!(rows.len(), expected.len());
    for (row, expected) in rows.iter().zip(expected) {
        assert_eq!(row.value(), expected.value());
        assert_eq!(row.witnesses(), expected.witnesses());
    }
}

fn mint(server: &Server) -> brain_server::network::auth::MintedKey {
    server
        .auth_store
        .mint(
            [0; 16],
            [3; 16],
            "event-fixture-service".into(),
            [4; 16],
            bits::ACT_AS | bits::STANDARD_SPACE,
            vec![SPACE.namespace.into()],
            WINDOW_START,
        )
        .expect("mint test credential")
}

async fn check_controls(
    client: &mut WireClient,
    actor: EntityId,
    source: EventWitnessWire,
    operator: &EventOperatorWire,
) {
    let passage = client
        .answer(RecallRequest {
            act_as: SPACE.act_as(SUBJECT),
            ..support_exchange::request("original: A. Avery recorded lot 10", 25)
        })
        .await;
    assert_eq!(passage.shape, AnswerShapeWire::Passages);
    assert!(passage.event_result.is_none());
    assert!(passage.cell.is_none());
    assert!(passage.claims.is_empty());
    assert!(passage
        .memories
        .iter()
        .any(|memory| memory.memory_id == source.memory_id));

    let cell = ResolvedCell {
        subject: actor.to_bytes(),
        predicate: PREDICATE.into(),
    };
    let request = RecallRequest {
        act_as: SPACE.act_as(SUBJECT),
        resolved_cell: Some(cell.clone()),
        want: Some(WantWire::Set),
        ..support_exchange::request("", 25)
    };
    let answer = client.answer(request.clone()).await;
    assert_eq!(answer.shape, AnswerShapeWire::Set);
    assert_eq!(answer.cell, Some(cell));
    assert!(answer.event_result.is_none());
    assert!(answer
        .claims
        .iter()
        .any(|claim| claim.evidence.contains(&source.memory_id)));

    for request in [
        RecallRequest {
            resolved_cell: None,
            event_operator: Some(operator.clone()),
            time_window: None,
            ..request.clone()
        },
        RecallRequest {
            want: None,
            event_operator: Some(operator.clone()),
            time_window: None,
            ..request
        },
    ] {
        client
            .refuse(
                request,
                ErrorCodeWire::InvalidArgument,
                "mixed native RECALL modes",
            )
            .await;
    }
}

#[tokio::test]
async fn event_operators_return_distinct_values_with_evidence() {
    let data = tempfile::tempdir().expect("isolated event storage");
    let (provider, script) = support_occurrence::provider().await;
    let (server, mut writer) = support_occurrence::boot(data.path(), &provider).await;
    support_occurrence::create(&server, &mut writer, SIBLING).await;
    let budget_source = EventWriter::new(&server, &mut writer, &script, SIBLING)
        .await
        .write("budget", LEFT, Object::Literal(10), None)
        .await;
    let budget_actor = EntityId::from_bytes(writer.extracted_entity(SIBLING, LEFT).await.0);
    server.stop().await;
    let budget_predicate = seed_over_budget(data.path(), budget_source, budget_actor);

    let (server, mut writer) = boot_with_cursor_idle(data.path(), &provider).await;
    support_occurrence::create(&server, &mut writer, SPACE).await;
    let credential = mint(&server);
    let mut native = WireClient::connect(&server, &credential.secret_bytes).await;
    let budget = EventOperandWire::new([budget_actor], [budget_predicate]).expect("budget operand");
    for operator in [count(&budget, EVENT_ID), list(&budget, VALUE, 1, None)] {
        assert_eq!(
            native.event(SIBLING, operator).await,
            EventResultWire::Incomplete {
                reason: EventIncompleteReasonWire::WorkBudgetExhausted
            }
        );
    }

    let mut fixture = EventWriter::new(&server, &mut writer, &script, SPACE).await;
    // Literal objects are stored as their quoted text, so values order by
    // their UTF-8 bytes.
    let mut expected: BTreeMap<String, Vec<EventWitnessWire>> = BTreeMap::new();
    for number in (10..=100).step_by(10) {
        let at = match number {
            10 => Some("2023-11-14T22:13:19Z"),
            20 => Some("2023-11-14T22:13:20Z"),
            30 => Some("2023-11-14T22:13:21Z"),
            _ => None,
        };
        let witness = fixture
            .write("original", LEFT, Object::Literal(number), at)
            .await;
        expected.insert(lot(number), vec![witness]);
    }
    let original = expected[&lot(10)][0];
    let second = fixture
        .write("réexamen", LEFT, Object::Literal(10), None)
        .await;
    expected
        .get_mut(&lot(10))
        .expect("first value")
        .push(second);
    let right_ten = fixture
        .write("other", RIGHT, Object::Literal(10), None)
        .await;
    let right_thirty = fixture
        .write("other", RIGHT, Object::Literal(30), None)
        .await;
    fixture
        .write("other", RIGHT, Object::Literal(110), None)
        .await;
    let entity_witness = fixture
        .write("other", RIGHT, Object::Entity("C. Cameron"), None)
        .await;
    let (left_id, _) = fixture.client.extracted_entity(SPACE, LEFT).await;
    let (right_id, _) = fixture.client.extracted_entity(SPACE, RIGHT).await;
    let (entity, entity_type) = fixture.client.extracted_entity(SPACE, "C. Cameron").await;
    let left_id = EntityId::from_bytes(left_id);
    let right = operand([EntityId::from_bytes(right_id)]);
    let missing_id = EntityId::from_bytes([0xf3; 16]);
    let left = operand([left_id, missing_id]);
    let absent = operand([missing_id]);

    let all = list(&left, VALUE, 50, None);
    check_controls(&mut native, left_id, original, &all).await;
    let baseline = full_page(native.event(SPACE, all.clone()).await);
    let expected_rows: Vec<_> = expected
        .iter()
        .map(|(value, witnesses)| (value.as_str(), witnesses.as_slice()))
        .collect();
    assert_literals(&baseline, &expected_rows);
    assert_same_rows(
        &full_page(native.event(SPACE, all.clone()).await),
        &baseline,
    );

    let all_ids = list(&left, EVENT_ID, 50, None);
    let events = full_page(native.event(SPACE, all_ids.clone()).await);
    let mut event_witnesses = Vec::new();
    let mut event_ids = Vec::new();
    for row in &events {
        let EventValueWire::EventId { event_id } = row.value() else {
            panic!("expected an event identity, got {row:?}");
        };
        event_ids.push(*event_id);
        assert_eq!(row.witnesses().len(), 1);
        event_witnesses.extend_from_slice(row.witnesses());
    }
    assert!(event_ids.windows(2).all(|pair| pair[0] < pair[1]));
    let expected_witnesses: Vec<_> = expected.values().flatten().copied().collect();
    assert_eq!(
        sorted_witnesses(&event_witnesses),
        sorted_witnesses(&expected_witnesses)
    );
    assert_same_rows(&full_page(native.event(SPACE, all_ids).await), &events);

    let entity_rows = full_page(
        native
            .event(
                SPACE,
                list(
                    &right,
                    EventProjectionWire::Value {
                        schema_type: Some(entity_type.into()),
                    },
                    50,
                    None,
                ),
            )
            .await,
    );
    assert_eq!(entity_rows.len(), 1);
    assert_eq!(
        entity_rows[0].value(),
        &EventValueWire::Entity {
            entity_id: EntityId::from_bytes(entity).into()
        }
    );
    assert_eq!(entity_rows[0].witnesses(), &[entity_witness]);

    let request = count(&left, VALUE);
    let counted = native.event(SPACE, request.clone()).await;
    let EventResultWire::CompleteCount {
        total,
        witnesses,
        more_witnesses,
    } = &counted
    else {
        panic!("expected exact count, got {counted:?}");
    };
    assert_eq!(*total, 10);
    assert!(*more_witnesses);
    let expected_sample: Vec<_> = expected
        .values()
        .take(8)
        .map(|w| sorted_witnesses(w)[0])
        .collect();
    assert_eq!(witnesses.as_slice(), expected_sample);
    assert_eq!(native.event(SPACE, request).await, counted);

    let right_rows = full_page(native.event(SPACE, list(&right, VALUE, 50, None)).await);
    let EventResultWire::CompleteCount {
        total,
        witnesses,
        more_witnesses,
    } = native.event(SPACE, count(&right, VALUE)).await
    else {
        panic!("expected a complete count within the witness limit");
    };
    assert_eq!(total, 4);
    assert!(!more_witnesses);
    assert_eq!(
        witnesses.as_slice(),
        right_rows
            .iter()
            .map(|row| row.witnesses()[0])
            .collect::<Vec<_>>()
    );

    assert_eq!(
        native.event(SPACE, count(&absent, VALUE)).await,
        EventResultWire::CompleteCount {
            total: 0,
            witnesses: Default::default(),
            more_witnesses: false
        },
    );
    assert!(full_page(native.event(SPACE, list(&absent, VALUE, 50, None)).await).is_empty());

    let intersection = |other: &EventOperandWire, cursor| EventOperatorWire::Intersect {
        operands: vec![left.clone(), other.clone()],
        projection: VALUE,
        cursor,
        page_size: Some(1),
    };
    let (first, cursor) = page(native.event(SPACE, intersection(&right, None)).await);
    assert_literals(&first, &[(&lot(10), &[original, second, right_ten])]);
    let cursor = cursor.expect("second intersection value");
    let second_page = full_page(
        native
            .event(SPACE, intersection(&right, Some(cursor)))
            .await,
    );
    assert_literals(
        &second_page,
        &[(&lot(30), &[expected[&lot(30)][0], right_thirty])],
    );
    assert!(full_page(native.event(SPACE, intersection(&absent, None)).await).is_empty());

    let window = |start, end| EventOperatorWire::TimeWindow {
        operand: left.clone(),
        projection: VALUE,
        interval: EventInterval::new(start, end).expect("nonempty time window"),
        cursor: None,
        page_size: Some(50),
    };
    let middle = full_page(
        native
            .event(SPACE, window(WINDOW_START, WINDOW_START + SECOND))
            .await,
    );
    assert_literals(&middle, &[(&lot(20), &expected[&lot(20)])]);
    let wider = full_page(
        native
            .event(
                SPACE,
                window(WINDOW_START - SECOND, WINDOW_START + 2 * SECOND),
            )
            .await,
    );
    assert_literals(
        &wider,
        &[
            (&lot(10), &[original]),
            (&lot(20), &expected[&lot(20)]),
            (&lot(30), &expected[&lot(30)]),
        ],
    );
    assert!(full_page(
        native
            .event(
                SPACE,
                window(WINDOW_START + 2 * SECOND, WINDOW_START + 3 * SECOND)
            )
            .await
    )
    .is_empty());

    let first_page = list(&left, VALUE, 2, None);
    let (first, cursor) = page(native.event(SPACE, first_page.clone()).await);
    let continuation_issued = Instant::now();
    assert_same_rows(&first, &baseline[..2]);
    let cursor = cursor.expect("list continuation");
    let resume = |cursor| list(&left, VALUE, 50, Some(cursor));

    let fresh_value = fixture
        .write("later", LEFT, Object::Literal(25), None)
        .await;
    let fresh_witness = fixture
        .write("later", LEFT, Object::Literal(30), None)
        .await;
    expected.insert(lot(25), vec![fresh_value]);
    expected
        .get_mut(&lot(30))
        .expect("existing value")
        .push(fresh_witness);
    let current = full_page(native.event(SPACE, all.clone()).await);
    assert_literals(
        &current,
        &expected
            .iter()
            .map(|(value, w)| (value.as_str(), w.as_slice()))
            .collect::<Vec<_>>(),
    );

    let mut tampered = cursor.clone().into_vec();
    *tampered.last_mut().expect("cursor tag") ^= 1;
    native
        .refuse(
            event_request(SPACE, resume(tampered.into())),
            ErrorCodeWire::InvalidArgument,
            "tampered cursor",
        )
        .await;
    native
        .refuse(
            event_request(SIBLING, resume(cursor.clone())),
            ErrorCodeWire::InvalidArgument,
            "foreign space",
        )
        .await;
    native
        .refuse(
            RecallRequest {
                act_as: SPACE.act_as("different-reader"),
                ..event_request(SPACE, resume(cursor.clone()))
            },
            ErrorCodeWire::InvalidArgument,
            "changed effective subject",
        )
        .await;
    let foreign = mint(&server);
    let mut other_client = WireClient::connect(&server, &foreign.secret_bytes).await;
    other_client
        .refuse(
            event_request(SPACE, resume(cursor.clone())),
            ErrorCodeWire::InvalidArgument,
            "foreign credential",
        )
        .await;
    assert_within_lease(continuation_issued, "foreign credential");
    other_client.finish().await;

    let reordered = operand([missing_id, left_id]);
    let continued = full_page(
        native
            .event(SPACE, list(&reordered, VALUE, 50, Some(cursor.clone())))
            .await,
    );
    assert_same_rows(&continued, &baseline[2..]);
    native
        .refuse(
            event_request(SPACE, resume(cursor)),
            ErrorCodeWire::InvalidArgument,
            "consumed cursor",
        )
        .await;
    assert_within_lease(continuation_issued, "consumed cursor");

    let (_, cursor) = page(native.event(SPACE, first_page.clone()).await);
    native
        .refuse(
            event_request(SPACE, list(&right, VALUE, 50, cursor)),
            ErrorCodeWire::InvalidArgument,
            "changed operand",
        )
        .await;

    let (_, cursor) = page(native.event(SPACE, list(&right, VALUE, 2, None)).await);
    let expired = cursor.expect("idle cursor");
    let expires_after = Instant::now() + CURSOR_IDLE;

    let revoked = mint(&server);
    let mut revoked_client = WireClient::connect(&server, &revoked.secret_bytes).await;
    let (_, cursor) = page(revoked_client.event(SPACE, first_page.clone()).await);
    let revoked_issued = Instant::now();
    assert!(server
        .auth_store
        .revoke(&revoked.key_hash)
        .expect("revoke live credential"));
    revoked_client
        .refuse(
            event_request(SPACE, resume(cursor.expect("revoked credential cursor"))),
            ErrorCodeWire::PermissionDenied,
            "revoked credential",
        )
        .await;
    assert_within_lease(revoked_issued, "revoked credential");
    revoked_client.finish().await;

    let (_, cursor) = page(native.event(SPACE, first_page.clone()).await);
    let forget_issued = Instant::now();
    // Values order by their UTF-8 bytes, so the greatest key ("lot 90") is
    // read only after the two-value first page.
    let after_cursor = expected
        .keys()
        .next_back()
        .cloned()
        .expect("a value after the cursor");
    let forgotten = expected
        .remove(&after_cursor)
        .expect("witness after cursor")[0];
    fixture
        .client
        .forget(SPACE, SUBJECT, forgotten.memory_id)
        .await;
    native
        .refuse(
            event_request(SPACE, resume(cursor.expect("cursor before forget"))),
            ErrorCodeWire::InvalidArgument,
            "tombstoned witness",
        )
        .await;
    assert_within_lease(forget_issued, "tombstoned witness");
    let after_forget = full_page(native.event(SPACE, all).await);
    assert_literals(
        &after_forget,
        &expected
            .iter()
            .map(|(value, w)| (value.as_str(), w.as_slice()))
            .collect::<Vec<_>>(),
    );

    tokio::time::sleep_until(expires_after).await;
    native
        .refuse(
            event_request(SPACE, list(&right, VALUE, 50, Some(expired))),
            ErrorCodeWire::InvalidArgument,
            "expired cursor",
        )
        .await;
    let (fresh, cursor) = page(native.event(SPACE, list(&right, VALUE, 2, None)).await);
    assert_same_rows(&fresh, &right_rows[..2]);
    let tail = full_page(native.event(SPACE, list(&right, VALUE, 50, cursor)).await);
    assert_same_rows(&tail, &right_rows[2..]);
    native.finish().await;

    drop(fixture);
    server.stop().await;
}
