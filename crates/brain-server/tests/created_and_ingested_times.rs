#![cfg(target_os = "linux")]

use std::io::Cursor;
use std::time::{SystemTime, UNIX_EPOCH};

use brain_core::nodes::{
    AssertionKind, AssertionTimeBound, AssertionTimeBounds, CreatedAt, EventInterval,
    SegmentSource, SourceContext, SourceContextParts, Zone,
};
use brain_core::time::{Span, TimePoint, TimePrecision, ZoneOffset};
use brain_core::MemoryId;
use brain_metadata::{api_keys::bits, event_time_postings, EventProjection, MetadataDb};
use brain_protocol::envelope::{RequestEnvelope, ResponseEnvelope};
use brain_protocol::ops::assertion_read::{
    AssertionTimeView, CreatedAtView, CreatedAtZoneView, ReferenceBasisView,
};
use brain_protocol::ops::memory::{
    EncodeRequest, EncodeResponse, EncodeVectorDirectRequest, MemoryInspectRequest,
    MemoryListDirWire, MemoryListRequest, MemoryListSortWire,
};
use brain_protocol::{
    ErrorCodeWire, MemoryKindWire, RequestBody, ResponseBody, TxnBeginRequest, TxnCommitRequest,
    WaitMode,
};
use ciborium::value::Value as Cbor;
use serde_json::{json, Value};
use tokio::net::TcpStream;

use brain_server::config;

#[allow(dead_code)]
mod receipt_support;
#[allow(dead_code)]
mod support_assertions;
mod support_derived;
mod support_exchange;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_assertions::{
    assertions, declared_candidate, encode_ack, entity_finding, literal, quote, seed_retry,
    settled, source_events, wait_for_inspect, Script, SPACE,
};
const JAN_1: i128 = 946_684_800_000_000_000;
const DAY: i128 = 86_400_000_000_000;
const SUBJECT: &str = "test-reader";

fn jan_day(day: i128) -> i128 {
    JAN_1 + (day - 1) * DAY
}

fn now() -> u64 {
    u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    )
    .unwrap()
}

fn context(
    text: &str,
    created_at: Option<CreatedAt>,
    segments: Vec<SegmentSource>,
) -> SourceContext {
    SourceContext::new(
        SourceContextParts {
            created_at,
            creator: None,
            submitter: None,
            audience: vec![],
            source: None,
            attachments: vec![],
            lang: None,
            region: None,
            segments,
        },
        text,
    )
    .unwrap()
}

fn encode_request(text: &str, created_at: &CreatedAt, txn_id: Option<[u8; 16]>) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id,
        source_context: Some((&context(text, Some(created_at.clone()), vec![])).into()),
        act_as: SPACE.act_as(SUBJECT),
        wait: WaitMode::Ack,
        allow_duplicates: false,
    })
}

struct NativeClient {
    stream: TcpStream,
    next_stream: u32,
}

impl NativeClient {
    async fn connect(server: &support_harness::Server) -> Self {
        Self {
            stream: receipt_support::connect(server).await,
            next_stream: 3,
        }
    }

    fn stream_id(&mut self) -> u32 {
        let id = self.next_stream;
        self.next_stream += 2;
        id
    }

    async fn call(
        &mut self,
        request: RequestBody,
        key: Option<[u8; 16]>,
    ) -> (ResponseEnvelope, ResponseBody) {
        let id = self.stream_id();
        receipt_support::call(
            &mut self.stream,
            id,
            request,
            RequestEnvelope {
                idempotency_key: key,
                ..Default::default()
            },
        )
        .await
    }

    async fn refuse_client_ingestion_stamp(&mut self, request: &RequestBody) {
        let original = request.encode();
        let mut reader = Cursor::new(original.as_slice());
        let mut body: Cbor = ciborium::from_reader(&mut reader).unwrap();
        let Cbor::Map(fields) = &mut body else {
            panic!("expected a CBOR request map");
        };
        fields.push((Cbor::Text("ingested_at".into()), Cbor::from(1_u64)));
        let mut payload = Vec::new();
        RequestEnvelope::default()
            .encode_into(&mut payload)
            .unwrap();
        ciborium::into_writer(&body, &mut payload).unwrap();
        payload.extend_from_slice(&original[usize::try_from(reader.position()).unwrap()..]);
        let id = self.stream_id();
        let (_, response) =
            receipt_support::raw_call(&mut self.stream, id, request.opcode(), payload).await;
        assert!(
            matches!(&response, ResponseBody::Error(error)
                if error.code == ErrorCodeWire::MalformedPayload
                    && error.message.contains("ingested_at")),
            "{:?} accepted or misclassified the client stamp: {response:?}",
            request.opcode(),
        );
    }
}

fn accepted(body: ResponseBody) -> EncodeResponse {
    match body {
        ResponseBody::Encode(ack) => ack,
        other => panic!("expected native write acknowledgment: {other:?}"),
    }
}

struct ClockRecord {
    text: &'static str,
    id: u128,
    created_at: CreatedAtView,
    ingested_at: u64,
}

async fn read_clocks(
    client: &mut NativeClient,
    sources: &[(&'static str, u128, &CreatedAtView)],
) -> Vec<ClockRecord> {
    let mut records = Vec::new();
    for &(text, id, created_at) in sources {
        let (_, body) = client
            .call(
                RequestBody::MemoryInspect(MemoryInspectRequest {
                    limit: None,
                    cursors: Default::default(),
                    memory_id: id,
                    act_as: SPACE.act_as(SUBJECT),
                    trace: true,
                    section_limit: None,
                    as_of: None,
                    include: Vec::new(),
                }),
                None,
            )
            .await;
        let ResponseBody::MemoryInspect(inspect) = body else {
            panic!("inspect {id}: {body:?}");
        };
        assert_eq!(inspect.text, text);
        let record = inspect.artifact.record.unwrap();
        assert_eq!(
            inspect.source_context.unwrap().created_at.as_ref(),
            Some(created_at)
        );
        assert_eq!(record.created_at.as_ref(), Some(created_at));
        records.push(ClockRecord {
            text,
            id,
            created_at: created_at.clone(),
            ingested_at: record.ingested_at,
        });
    }

    let (_, body) = client
        .call(
            RequestBody::MemoryList(MemoryListRequest {
                sort: MemoryListSortWire::Created,
                dir: MemoryListDirWire::Asc,
                limit: 10,
                cursor: vec![],
                kinds: vec![],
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
            }),
            None,
        )
        .await;
    let ResponseBody::MemoryList(list) = body else {
        panic!("list clocks: {body:?}");
    };
    assert_eq!(list.items.len(), records.len());
    for expected in &records {
        let item = list
            .items
            .iter()
            .find(|row| row.memory_id == expected.id)
            .unwrap();
        assert_eq!(item.created_at.as_ref(), Some(&expected.created_at));
        assert_eq!(item.ingested_at, expected.ingested_at);

        let mut query = support_exchange::request(expected.text, 10);
        query.act_as = SPACE.act_as(SUBJECT);
        let (_, body) = client.call(RequestBody::Recall(query), None).await;
        let ResponseBody::Recall(recall) = body else {
            panic!("recall {}: {body:?}", expected.text);
        };
        let hit = recall
            .memories
            .iter()
            .find(|row| row.memory_id == expected.id)
            .unwrap();
        assert_eq!(hit.created_at.as_ref(), Some(&expected.created_at));
        assert_eq!(hit.ingested_at, expected.ingested_at);
    }
    records
}

#[tokio::test]
async fn created_at_and_ingested_at_are_distinct() {
    const TEXT: &str = "The manuscript reached the archive.";
    const VECTOR: &str = "The calibration run finished.";
    const TXN: &str = "The parcel arrived at the depot.";
    let dir = tempfile::tempdir().unwrap();
    let script = Script::new().await;
    script.set(TEXT, &[], |_| vec![]);
    script.set(TXN, &[], |_| vec![]);
    let (mut server, _, mut events) = script.start(dir.path()).await;
    let token = server.mint_with_may_act(
        "clock-fixture",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | bits::STANDARD_SPACE,
        vec![SPACE.namespace.into()],
    );
    server.token.clone_from(&token);
    let mut client = NativeClient::connect(&server).await;

    let zone = ZoneOffset::from_seconds(7200).unwrap();
    let expected_time = |day| CreatedAtView {
        value: TimePoint::Instant(jan_day(day)),
        precision: TimePrecision::Minute,
        zone: Some(CreatedAtZoneView::Offset(zone)),
    };
    let [archive_time, calibration_time, depot_time] = [1, 2, 3].map(|day| {
        CreatedAt::new(
            TimePoint::Instant(jan_day(day)),
            TimePrecision::Minute,
            Some(Zone::Offset(zone)),
        )
        .unwrap()
    });
    let encode = encode_request(TEXT, &archive_time, None);
    let mut vector = vec![0.0; brain_embed::VECTOR_DIM];
    vector[0] = 1.0;
    let direct = RequestBody::EncodeVectorDirect(EncodeVectorDirectRequest {
        text: VECTOR.into(),
        source_context: Some((&context(VECTOR, Some(calibration_time.clone()), vec![])).into()),
        vector,
        model_fingerprint: [0x34; 16],
        session_id: 0,
        kind: MemoryKindWire::Episodic,
        salience_hint: 0.5,
        edges: vec![],
        txn_id: None,
        deduplicate: true,
        act_as: SPACE.act_as(SUBJECT),
    });
    let txn_id = [3; 16];
    let txn_encode = encode_request(TXN, &depot_time, Some(txn_id));
    let commit = RequestBody::TxnCommit(TxnCommitRequest {
        txn_id,
        act_as: None,
    });
    let encode_key = Some([1; 16]);

    client.refuse_client_ingestion_stamp(&encode).await;
    client.refuse_client_ingestion_stamp(&direct).await;
    let (_, response) = client.call(direct, None).await;
    assert!(
        matches!(&response, ResponseBody::Error(error)
            if error.code == ErrorCodeWire::ExactSpaceUnsupported),
        "{response:?}"
    );
    let before = now();
    let encoded = accepted(client.call(encode.clone(), encode_key).await.1);
    assert!(!encoded.was_deduplicated);
    let (_, response) = client
        .call(
            RequestBody::TxnBegin(TxnBeginRequest {
                txn_id,
                timeout_seconds: 30,
                act_as: SPACE.act_as(SUBJECT),
            }),
            None,
        )
        .await;
    assert!(
        matches!(response, ResponseBody::TxnBegin(_)),
        "{response:?}"
    );
    client.refuse_client_ingestion_stamp(&txn_encode).await;
    let buffered = accepted(client.call(txn_encode, None).await.1);
    let (_, response) = client.call(commit.clone(), None).await;
    let ResponseBody::TxnCommit(committed) = response else {
        panic!("commit: {response:?}");
    };
    assert_eq!(committed.operations_applied, 1);
    let after = now();

    events
        .wait_for_extraction(&[encoded.memory_id, buffered.memory_id])
        .await;
    let sources = [
        (TEXT, encoded.memory_id, &expected_time(1)),
        (TXN, buffered.memory_id, &expected_time(3)),
    ];
    let original = read_clocks(&mut client, &sources).await;
    assert_eq!(original[0].ingested_at, encoded.ingested_at);
    assert!(original[1].ingested_at <= committed.committed_at_unix_nanos);
    for row in &original {
        assert!((before..=after).contains(&row.ingested_at), "{}", row.text);
    }

    let (envelope, response) = client.call(encode, encode_key).await;
    assert!(envelope.receipt.replayed);
    let replay = accepted(response);
    assert_eq!(replay.memory_id, encoded.memory_id);
    assert_eq!(replay.ingested_at, encoded.ingested_at);
    let (_, response) = client.call(commit, None).await;
    assert!(matches!(response, ResponseBody::TxnCommit(replay) if replay == committed));

    drop((client, events));
    server.stop().await;
    let (mut server, _) = script.boot(dir.path()).await;
    server.token = token;
    let mut client = NativeClient::connect(&server).await;
    let recovered = read_clocks(&mut client, &sources).await;
    for (reopened, original) in recovered.iter().zip(&original) {
        assert_eq!(
            reopened.ingested_at, original.ingested_at,
            "{}",
            original.text
        );
    }
    drop(client);
    server.stop().await;
}

const RELATIVE_SOURCE: &str = concat!(
    "Ada moved the pump yesterday. ",
    "Mira carried the motor yesterday. ",
    "Noor transported the crate on January 5."
);
const SEGMENT: &str = "Mira carried the motor yesterday.";
const FACTS: [(&str, &str, &str, &str, &str); 3] = [
    (
        "Ada",
        "moved",
        "pump",
        "Ada moved the pump yesterday.",
        "yesterday",
    ),
    ("Mira", "carried", "motor", SEGMENT, "yesterday"),
    (
        "Noor",
        "transported",
        "crate",
        "Noor transported the crate on January 5.",
        "January 5",
    ),
];

fn utc() -> Zone {
    Zone::Offset(ZoneOffset::from_seconds(0).unwrap())
}

fn source_day(day: i128) -> CreatedAt {
    CreatedAt::new(
        TimePoint::Instant(jan_day(day)),
        TimePrecision::Day,
        Some(utc()),
    )
    .unwrap()
}

fn cited_time(fact: Span, phrase: &str) -> Span {
    let relative = quote(fact.slice(RELATIVE_SOURCE).unwrap(), phrase);
    Span::new(
        fact.start() + relative.start(),
        fact.start() + relative.end(),
    )
    .unwrap()
}

const ABSOLUTE_DAY: &str = "2000-01-05T00:00:00Z/2000-01-05T23:59:59Z";

/// The day before a reference time written as `YYYY-MM-DDThh:mm:ss…`, as the model would resolve "yesterday".
fn day_before(reference: &str) -> String {
    let field = |range: std::ops::Range<usize>| reference[range].parse::<i32>().unwrap();
    let month = time::Month::try_from(u8::try_from(field(5..7)).unwrap()).unwrap();
    let day = u8::try_from(field(8..10)).unwrap();
    let date = time::Date::from_calendar_date(field(0..4), month, day).unwrap();
    date.previous_day().unwrap().to_string()
}

fn clock_candidates(prompt: &Value) -> Vec<Value> {
    assert!(prompt.get("ingested_at").is_none());
    let source = &prompt["source"];
    assert!(source.get("ingested_at").is_none());
    let reference = source["created_at"].as_str().unwrap();
    let (top_time, segment_time) = match source["created_at_basis"].as_str().unwrap() {
        "ingested_at" => {
            assert!(source["segments"].as_array().unwrap().is_empty());
            (day_before(reference), day_before(reference))
        }
        "said_at" => {
            assert_eq!(reference, "2000-01-20T00:00:00+00:00");
            let segments = source["segments"].as_array().unwrap();
            let span = quote(RELATIVE_SOURCE, SEGMENT);
            assert_eq!(segments.len(), 1);
            assert_eq!(segments[0]["span"], json!([span.start(), span.end()]));
            assert_eq!(segments[0]["created_at"], "2000-01-10T00:00:00+00:00");
            ("2000-01-19".to_owned(), "2000-01-09".to_owned())
        }
        basis => panic!("unexpected reference basis {basis}"),
    };
    FACTS
        .iter()
        .zip([top_time, segment_time, ABSOLUTE_DAY.to_owned()])
        .enumerate()
        .map(|(index, (&(mover, movement, patient, fact, phrase), value))| {
            let span = quote(RELATIVE_SOURCE, fact);
            let anchor = if index < 2 {
                json!("one day before source creation")
            } else {
                Value::Null
            };
            let mut row = declared_candidate(
                prompt,
                "assertions:move",
                movement,
                AssertionKind::Event,
                &[
                    ("mover", entity_finding(prompt, mover)),
                    ("movement", literal(RELATIVE_SOURCE, movement)),
                    ("patient", literal(RELATIVE_SOURCE, patient)),
                ],
            );
            row["text"] = json!(fact);
            row["span"] = json!(span);
            row["circumstances"] = json!([{"slot": "time", "value": {"time": {
                "text": phrase, "span": cited_time(span, phrase), "value": value, "precision": "day",
                "zone": {"offset": "+00:00"}, "approximate": false, "anchor": anchor
            }}}]);
            row
        })
        .collect()
}

fn expected_bounds(day_start: i128) -> AssertionTimeBounds {
    let bound = |nanos| AssertionTimeBound::Known(TimePoint::Instant(nanos));
    AssertionTimeBounds::new(bound(day_start), bound(day_start + DAY)).unwrap()
}

/// Each fact's EDTF value and the start of its UTC day: "yesterday" resolves against the
/// covering said-at, or against the recorded ingestion day when the source states none.
fn expected_days(created_at: Option<&CreatedAt>, ingested_at: u64) -> [(String, i128); 3] {
    let absolute = (ABSOLUTE_DAY.to_owned(), jan_day(5));
    if created_at.is_some() {
        return [
            ("2000-01-19".to_owned(), jan_day(19)),
            ("2000-01-09".to_owned(), jan_day(9)),
            absolute,
        ];
    }
    let yesterday = (i128::from(ingested_at) / DAY - 1) * DAY;
    let date = time::OffsetDateTime::from_unix_timestamp_nanos(yesterday)
        .unwrap()
        .date()
        .to_string();
    [(date.clone(), yesterday), (date, yesterday), absolute]
}

fn check_assertion_times(
    response: &brain_protocol::ops::memory::MemoryInspectResponse,
    created_at: Option<&CreatedAt>,
    ingested_at: u64,
) -> Vec<AssertionTimeView> {
    let record = response.artifact.record.as_ref().unwrap();
    assert_eq!(record.created_at, created_at.map(CreatedAtView::from));
    assert_eq!(record.ingested_at, ingested_at);
    let view = assertions(response);
    assert_eq!(view.assertions().len(), FACTS.len());
    let reference = if created_at.is_some() {
        ReferenceBasisView::SaidAt
    } else {
        ReferenceBasisView::IngestedAt
    };
    view.assertions()
        .iter()
        .zip(FACTS)
        .zip(expected_days(created_at, ingested_at))
        .map(|((row, (_, _, _, fact, phrase)), (date, day_start))| {
            let time = row.time().unwrap();
            let span = cited_time(quote(RELATIVE_SOURCE, fact), phrase);
            assert_eq!(time.span, Some(span));
            assert_eq!(
                time.text.as_deref(),
                Some(span.slice(RELATIVE_SOURCE).unwrap())
            );
            assert_eq!(time.value.as_deref(), Some(date.as_str()), "{fact}");
            assert_eq!(time.precision, TimePrecision::Day);
            assert_eq!(time.zone, utc());
            // Only a time the reference positioned names it: "yesterday"
            // does, a fully dated "January 5" names none.
            let explanation = time.explanation.as_ref().unwrap();
            let positioned = (phrase == "yesterday").then_some(reference);
            assert_eq!(explanation.reference, positioned, "{fact}");
            if phrase == "yesterday" {
                assert_eq!(
                    explanation.anchor.as_deref(),
                    Some("one day before source creation")
                );
            }
            assert_eq!(
                time.validate().unwrap().resolve(|_| None),
                expected_bounds(day_start)
            );
            time.clone()
        })
        .collect()
}

#[tokio::test]
async fn relative_times_resolve_against_said_at_else_recorded_ingestion_time() {
    let script = Script::new().await;
    script.set(
        RELATIVE_SOURCE,
        &[("Ada", "person"), ("Mira", "person"), ("Noor", "person")],
        clock_candidates,
    );
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let document = source_day(20);
    let segment = SegmentSource::new(quote(RELATIVE_SOURCE, SEGMENT), Some(source_day(10)), None);
    let source = context(RELATIVE_SOURCE, Some(document.clone()), vec![segment]);
    let mut original = Vec::new();
    for input in [None, None, Some(source)] {
        let created_at = input.as_ref().map(|_| &document);
        let ack = encode_ack(&mut client, RELATIVE_SOURCE, input).await;
        let id = MemoryId::from_raw(ack.memory_id);
        let response = settled(&mut client, &mut events, id).await;
        let times = check_assertion_times(&response, created_at, ack.ingested_at);
        let generation = assertions(&response).assertions()[0]
            .assertion_id
            .generation();
        original.push((id, ack.ingested_at, created_at, generation, times));
    }
    assert_ne!(original[0].0, original[1].0);
    assert_ne!(original[0].1, original[1].1);
    if i128::from(original[0].1) / DAY == i128::from(original[1].1) / DAY {
        assert_eq!(original[0].4, original[1].4);
    }
    server.stop().await;

    let calls = script.calls();
    for (index, (memory, ..)) in original.iter().enumerate() {
        seed_retry(
            dir.path(),
            *memory,
            u64::try_from(jan_day(25 + index as i128)).unwrap(),
        );
    }
    let retry_started = now();
    let (server, mut client) = script.boot(dir.path()).await;
    let mut retried = Vec::new();
    for (memory, ingested_at, created_at, generation, times) in original {
        let response = wait_for_inspect(&mut client, memory, |response| {
            response.assertion_inspect.as_ref().is_some_and(|view| {
                view.assertions()
                    .first()
                    .is_some_and(|row| row.assertion_id.generation().get() > generation.get())
            })
        })
        .await
        .expect("published retry");
        assert_eq!(
            check_assertion_times(&response, created_at, ingested_at),
            times
        );
        retried.push((memory, ingested_at, created_at, response));
    }
    assert_eq!(script.calls(), calls + retried.len());
    server.stop().await;

    let (_, records) = support_derived::active_records(dir.path(), SPACE, None);
    let db = MetadataDb::open(records).unwrap();
    let txn = db.read_txn().unwrap();
    let mut absolute_ids = Vec::new();
    for (memory, ingested_at, created_at, response) in &retried {
        let postings = source_events(&txn, *memory);
        assert_eq!(postings.len(), FACTS.len());
        let days = expected_days(*created_at, *ingested_at);
        for (row, (_, day_start)) in assertions(response).assertions().iter().zip(days) {
            let posting = postings
                .iter()
                .find(|posting| {
                    posting
                        .assertion_time()
                        .unwrap()
                        .assertion_id(*memory)
                        .unwrap()
                        == row.assertion_id
                })
                .unwrap();
            let time = posting
                .assertion_time()
                .unwrap()
                .event_time()
                .unwrap()
                .unwrap();
            assert_eq!(time.bounds, expected_bounds(day_start));
            assert_eq!(time.span, row.time().unwrap().span);
            assert!(posting.recorded_at_unix_nanos() >= retry_started);
            assert!(!posting.allows_source_created_fallback());
            absolute_ids.push(row.assertion_id);
        }
    }
    let window = EventInterval::new(0, u64::MAX).unwrap();
    let indexed = event_time_postings(&txn, EventProjection::Event, window, None, 64).unwrap();
    assert!(indexed.complete);
    let mut indexed_ids: Vec<_> = indexed
        .postings
        .iter()
        .map(|posting| {
            posting
                .assertion_time()
                .unwrap()
                .assertion_id(posting.witness().memory())
                .unwrap()
        })
        .collect();
    indexed_ids.sort_unstable();
    absolute_ids.sort_unstable();
    assert_eq!(indexed_ids, absolute_ids);
}
