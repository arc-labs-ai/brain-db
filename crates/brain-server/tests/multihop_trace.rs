#![cfg(target_os = "linux")]

mod support_derived;
mod support_exchange;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use brain_core::nodes::assertion_derivation::{
    AdmissionDisposition, AdmissionReason, ComposeDisposition, ComposeReason,
};
use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{SourceContext, SourceContextParts};
use brain_metadata::api_keys::bits;
use brain_planner::executor::{RecallTraceSink, TraceLimits, TraceRow};
use brain_protocol::ops::assertion_read::{
    AdmitReceiptView, ComposeReceiptView, DerivationReceiptView, DetectReceiptView, InspectPage,
    InspectReceiptView, ReceiptRows, DERIVATION_RECEIPT_MAX_ROWS,
};
use brain_protocol::{
    AuthCredentials, AuthMethod, AuthPayload, EdgeKindWire, EncodeRequest, EncodeResponse,
    ErrorCodeWire, EvidenceRefWire, Frame, HelloCapabilities, HelloPayload, InspectPostingKey,
    InspectProjection, InspectSieveReason, LinkRequest, MemoryInspectRequest,
    MemoryInspectResponse, MultihopRecallTrace, Opcode, RecallRequest, RecallResponseFrame,
    RecallTraceAdmission, RecallTraceClause, RecallTraceClauseKind, RecallTraceClauseOccurrence,
    RecallTraceCoverageDecision, RecallTraceCoverageRow, RecallTraceDisposition,
    RecallTraceHydration, RecallTraceHydrationOutcome, RecallTraceIdentity, RecallTraceLane,
    RecallTraceLaneBudget, RecallTraceOverlay, RecallTraceRefusal, RecallTraceSlot,
    RecallTraceSlotResolution, RecallTraceStatementBucket, RecallTraceStop, RecallTraceWork,
    RequestBody, RequestEnvelope, ResponseBody, ResponseEnvelope, SchemaScope, SchemaUploadRequest,
    ServerRequestId, SpaceStatusRequest, StatementCreateRequest, StatementKindWire,
    StatementObjectWire, StatementValueWire, TraceCitation, TraceEvidenceId, TracePostingField,
    TraceSection, TraceSpan, TxnAbortRequest, TxnBeginRequest, WaitMode, TRACE_MAX_ENCODED_BYTES,
    TRACE_MAX_LABEL_BYTES, TRACE_MAX_ROW_WITNESSES, TRACE_MAX_SECTION_ROWS,
};
use brain_server::config;
use ciborium::Value;
use serde::Serialize;
use serde_json::{json, Value as JsonValue};
use support_derived::{
    active_records, memory_bytes, read_one_frame, Client, Space, FLAG_EOS, POLL_DEADLINE,
    POLL_INTERVAL,
};
use support_extraction_provider::Provider;
use support_harness::{operation_payload, KeywordDispatcher, ProviderKey, Server};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;

const SPACE: Space = Space::new("tenant_trace", "evidence");
const SIBLING: Space = Space::new("tenant_trace", "sibling");
const SUBJECT: &str = "reader";
const CUE: &str = "inventory";
const PREDICATE: &str = "certifies";
const FACT_CUE: &str = "certifies catalog";
const SOURCE_COUNT: usize = 70;
const INVALID_CANDIDATES: usize = 70;
const TERM_COUNT: usize = 70;
/// The deepest lexical rank the memory-text lane hands fusion: the deepest rank coverage
/// selection reads, one recall's most results.
const LEXICAL_LANE_DEPTH: u64 = brain_planner::query::MAX_RECALL_RESULTS as u64;
const FACT_LOOKUP_BUDGET: u64 = 64;
const NAMES: [&str; 10] = [
    "Ada", "Bruno", "Celia", "Dina", "Ezra", "Freya", "Greta", "Hugo", "Iris", "Jonah",
];

struct WireClient {
    stream: TcpStream,
    next_stream: u32,
}

struct Reply {
    id: ServerRequestId,
    body: ResponseBody,
    wire: Value,
}

impl WireClient {
    async fn connect(server: &Server) -> Self {
        let mut stream = TcpStream::connect(server.data_plane_addr).await.unwrap();
        let token = server.mint_with_may_act(
            "svc",
            *uuid::Uuid::now_v7().as_bytes(),
            bits::ACT_AS | bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD | bits::SCHEMA_ADMIN,
            vec![SPACE.namespace.into()],
        );
        let hello = RequestBody::Hello(HelloPayload {
            client_id: "trace-tester".into(),
            protocol_version: brain_protocol::PROTOCOL_VERSION,
            capabilities: HelloCapabilities { streaming: true },
        });
        let auth = RequestBody::Auth(AuthPayload {
            method: AuthMethod::Token,
            credentials: AuthCredentials::Token(token),
        });
        for (request, expected) in [(hello, Opcode::Welcome), (auth, Opcode::AuthOk)] {
            let frame = Frame::new(request.opcode().as_u16(), FLAG_EOS, 0, request.encode());
            stream.write_all(&frame.encode()).await.unwrap();
            assert_eq!(
                read_one_frame(&mut stream).await.header.opcode_u16(),
                expected.as_u16()
            );
        }
        Self {
            stream,
            next_stream: 1,
        }
    }

    async fn call(&mut self, request: RequestBody) -> Reply {
        self.send(request.opcode(), operation_payload(&request, None))
            .await
    }

    async fn send(&mut self, opcode: Opcode, payload: Vec<u8>) -> Reply {
        let stream = self.next_stream;
        self.next_stream += 2;
        let frame = Frame::new(opcode.as_u16(), FLAG_EOS, stream, payload);
        self.stream.write_all(&frame.encode()).await.unwrap();
        let frame = tokio::time::timeout(POLL_DEADLINE, read_one_frame(&mut self.stream))
            .await
            .expect("native reply");
        assert_eq!(frame.header.stream_id_u32(), stream);
        assert_ne!(frame.header.flags_u8() & FLAG_EOS, 0);
        let opcode = Opcode::from_u16(frame.header.opcode_u16()).unwrap();
        let (envelope, bytes) = ResponseEnvelope::decode_prefix(&frame.payload).unwrap();
        Reply {
            id: envelope.server_request_id,
            body: ResponseBody::decode(opcode, bytes).unwrap(),
            wire: ciborium::from_reader(bytes).unwrap(),
        }
    }
}

fn field<'a>(value: &'a Value, name: &str) -> Option<&'a Value> {
    value
        .as_map()
        .expect("CBOR map")
        .iter()
        .find_map(|(key, value)| (key.as_text() == Some(name)).then_some(value))
}

fn cbor_size(value: &impl Serialize) -> usize {
    let mut bytes = Vec::new();
    ciborium::into_writer(value, &mut bytes).unwrap();
    bytes.len()
}

fn omitted(value: &Value, name: &str) {
    assert!(
        field(value, name).is_none(),
        "CBOR key {name} must be absent"
    );
}

fn encode(space: Space, text: &str, session_id: u64, wait: WaitMode) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        source_context: Some(
            (&SourceContext::new(
                SourceContextParts {
                    created_at: None,
                    creator: Some(SourceIdentity::new("Ada".into()).unwrap()),
                    submitter: None,
                    audience: Vec::new(),
                    source: None,
                    attachments: Vec::new(),
                    lang: None,
                    region: None,
                    segments: Vec::new(),
                },
                text,
            )
            .unwrap())
                .into(),
        ),
        text: text.into(),
        session_id,
        txn_id: None,
        act_as: space.act_as(SUBJECT),
        wait,
        allow_duplicates: false,
    })
}

fn encoded(reply: Reply) -> EncodeResponse {
    let ResponseBody::Encode(response) = reply.body else {
        panic!("expected ENCODE success, got {:?}", reply.body);
    };
    response
}

fn inspect(space: Space, memory_id: u128, trace: bool) -> RequestBody {
    RequestBody::MemoryInspect(MemoryInspectRequest {
        limit: None,
        cursors: Default::default(),
        memory_id,
        act_as: space.act_as(SUBJECT),
        trace,
        section_limit: None,
        as_of: None,
        include: Vec::new(),
    })
}

fn inspected(reply: &Reply) -> &MemoryInspectResponse {
    let ResponseBody::MemoryInspect(response) = &reply.body else {
        panic!("expected MEMORY_INSPECT success, got {:?}", reply.body);
    };
    response
}

fn recall(cue: &str, max_results: u32, trace: bool) -> RecallRequest {
    RecallRequest {
        act_as: SPACE.act_as(SUBJECT),
        trace,
        ..support_exchange::request(cue, max_results)
    }
}

fn recalled(reply: &Reply) -> &RecallResponseFrame {
    let ResponseBody::Recall(response) = &reply.body else {
        panic!("expected RECALL success, got {:?}", reply.body);
    };
    assert!(response.is_final);
    response
}

fn multihop(reply: &Reply) -> &MultihopRecallTrace {
    let trace = recalled(reply).trace.as_ref().expect("opted-in trace");
    let projection = trace
        .diagnostics
        .multihop
        .as_ref()
        .expect("scoped projection");
    assert_eq!(projection.identity.query_id, reply.id);
    let wire = field(&reply.wire, "trace").unwrap();
    let wire = field(field(wire, "diagnostics").unwrap(), "multihop").unwrap();
    assert!(cbor_size(wire) <= TRACE_MAX_ENCODED_BYTES);
    projection
}

fn denied(reply: &Reply, code: ErrorCodeWire) {
    assert!(
        matches!(&reply.body, ResponseBody::Error(error) if error.code == code),
        "{:?}",
        reply.body
    );
    for name in ["trace", "diagnostics", "receipt"] {
        omitted(&reply.wire, name);
    }
}

fn row_overflow<T>(section: &TraceSection<T>, observed: usize) {
    assert_eq!(section.observed, observed as u64);
    assert_eq!(section.rows.len(), TRACE_MAX_SECTION_ROWS);
    assert!(section.truncated);
}

async fn settle(client: &mut Client) {
    tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let (_, body) = client
                .call(RequestBody::SpaceStatus(SpaceStatusRequest {
                    act_as: SPACE.act_as(SUBJECT),
                }))
                .await;
            let ResponseBody::SpaceStatus(status) = body else {
                panic!("SPACE_STATUS failed: {body:?}");
            };
            if status.settled
                && status.statement_indexing_pending == 0
                && status.lexical_publication_pending == 0
            {
                assert_eq!(status.failed_writes, 0, "{status:?}");
                return;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("completed publication");
}

fn assert_receipt_page<T: std::fmt::Debug + PartialEq>(
    page: &InspectPage<T>,
    sample: &ReceiptRows<T>,
) {
    assert_eq!(page.total(), sample.total());
    assert_eq!(page.rows(), &sample.rows()[..page.rows().len()]);
    assert_eq!(page.next().is_some(), page.returned() < page.total());
}

fn assert_receipt_matches_encode(page: &InspectReceiptView, sample: &DerivationReceiptView) {
    assert_eq!(page.schema_generation_id, sample.schema_generation_id);
    let (
        DetectReceiptView::Completed { findings },
        DetectReceiptView::Completed { findings: sampled },
    ) = (&page.detect, &sample.detect)
    else {
        panic!("expected completed detection");
    };
    assert_receipt_page(findings, sampled);
    let (
        ComposeReceiptView::Completed {
            used,
            unused,
            outcomes,
            ..
        },
        ComposeReceiptView::Completed {
            used: sampled_used,
            unused: sampled_unused,
            outcomes: sampled_outcomes,
            ..
        },
    ) = (&page.compose, &sample.compose)
    else {
        panic!("expected completed composition");
    };
    assert_receipt_page(used, sampled_used);
    assert_receipt_page(unused, sampled_unused);
    assert_receipt_page(outcomes, sampled_outcomes);
    let (
        AdmitReceiptView::Completed {
            outcomes,
            downgrades,
            diagnostics,
        },
        AdmitReceiptView::Completed {
            outcomes: sampled_outcomes,
            downgrades: sampled_downgrades,
            diagnostics: sampled_diagnostics,
        },
    ) = (&page.admit, &sample.admit)
    else {
        panic!("expected completed admission");
    };
    assert_receipt_page(outcomes, sampled_outcomes);
    assert_receipt_page(downgrades, sampled_downgrades);
    assert_receipt_page(diagnostics, sampled_diagnostics);
}

fn receipt_sample(receipt: &DerivationReceiptView, source: u128) {
    let DetectReceiptView::Completed { findings } = &receipt.detect else {
        panic!("expected completed detection");
    };
    assert!(findings.total() as usize >= NAMES.len());
    let ComposeReceiptView::Completed {
        outcomes: compose, ..
    } = &receipt.compose
    else {
        panic!("expected completed composition");
    };
    let AdmitReceiptView::Completed {
        outcomes: admit,
        diagnostics,
        ..
    } = &receipt.admit
    else {
        panic!("expected completed admission");
    };
    let repairs: Vec<_> = diagnostics.rows().iter().filter(|row| {
        row.0.kind == brain_core::nodes::assertion_derivation::AdmissionDiagnosticKind::StringifiedFieldRepaired
    }).collect();
    assert_eq!(repairs.len(), 2);
    for repair in repairs {
        assert_eq!(repair.0.ordinal, 1);
        assert_eq!(repair.0.path.unwrap().to_string(), "facts[0].time");
    }
    let total = (INVALID_CANDIDATES + 1) as u32;
    assert_eq!(compose.total(), total);
    assert_eq!(admit.total(), total);
    assert_eq!(compose.returned() as usize, DERIVATION_RECEIPT_MAX_ROWS);
    assert_eq!(admit.returned(), compose.returned());
    for (ordinal, (composed, admitted)) in compose.rows().iter().zip(admit.rows()).enumerate() {
        assert_eq!(
            (composed.ordinal, admitted.ordinal),
            (ordinal as u32 + 1, ordinal as u32 + 1)
        );
        if ordinal == 0 {
            assert_eq!(composed.outcome, ComposeDisposition::Decoded);
            let AdmissionDisposition::Admitted(id) = admitted.disposition else {
                panic!("the occurrence must be admitted");
            };
            assert_eq!(id.memory_id().raw(), source);
            assert_eq!(id.ordinal(), admitted.ordinal);
        } else {
            let refusal = composed.outcome.refusal().unwrap();
            assert_eq!(refusal.reason(), ComposeReason::InvalidSchema);
            assert_eq!(refusal.path().to_string(), format!("facts[{ordinal}]"));
            assert_eq!(
                admitted.disposition,
                AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                    ComposeReason::InvalidSchema
                ))
            );
        }
    }
}

async fn inspect_receipt_and_postings(
    wire: &mut WireClient,
    source: u128,
    text: &str,
    expected_terms: &[String],
) {
    let request = inspect(SPACE, source, false);
    omitted(
        &ciborium::from_reader(request.encode().as_slice()).unwrap(),
        "trace",
    );
    let plain = wire.call(request).await;
    assert_eq!(inspected(&plain).text, text);
    omitted(&plain.wire, "diagnostics");
    omitted(&plain.wire, "assertion_inspect");

    let derived = wire.call(encode(SPACE, text, 1, WaitMode::Derived)).await;
    let encoded = match &derived.body {
        ResponseBody::Encode(encoded) => encoded,
        other => panic!("expected derived ENCODE, got {other:?}"),
    };
    assert!(encoded.was_deduplicated);
    assert_eq!(encoded.memory_id, source);
    let receipt = encoded
        .trace
        .as_ref()
        .unwrap()
        .stages
        .iter()
        .find_map(|stage| stage.artifact.as_ref()?.receipt.as_ref())
        .expect("ENCODE derivation receipt");
    receipt_sample(receipt, source);
    let stages = field(field(&derived.wire, "trace").unwrap(), "stages").unwrap();
    let receipt_wire = stages
        .as_array()
        .unwrap()
        .iter()
        .find_map(|stage| field(stage, "artifact").and_then(|artifact| field(artifact, "receipt")))
        .expect("native ENCODE receipt map");
    assert!(cbor_size(receipt_wire) <= TRACE_MAX_ENCODED_BYTES);

    let traced = wire.call(inspect(SPACE, source, true)).await;
    let view = inspected(&traced);
    assert_eq!(view.text, text);
    let assertion_inspect = view.assertion_inspect.as_ref().expect("scoped assertions");
    let inspect_receipt = assertion_inspect.receipt.as_ref().unwrap();
    assert_receipt_matches_encode(inspect_receipt, receipt);
    assert_eq!(assertion_inspect.assertions.total(), 1);
    assert!(assertion_inspect.assertions.next().is_none());
    assert_eq!(
        assertion_inspect.assertions()[0].schema_generation_id,
        receipt.schema_generation_id
    );
    assert_eq!(view.source_context.as_ref().unwrap().created_at, None);
    let record = view
        .artifact
        .record
        .as_ref()
        .expect("persisted memory record");
    assert_eq!(record.ingested_at, encoded.ingested_at);
    let diagnostics = view
        .diagnostics
        .as_ref()
        .expect("opted-in source diagnostics");
    let diagnostics_wire = field(&traced.wire, "diagnostics").unwrap();
    let artifact_wire = field(&traced.wire, "artifact").unwrap();
    assert!(
        cbor_size(diagnostics_wire)
            + cbor_size(field(&traced.wire, "assertion_inspect").unwrap())
            + field(artifact_wire, "keyword_fields").map_or(0, cbor_size)
            <= TRACE_MAX_ENCODED_BYTES
    );

    let postings = diagnostics.posting_membership.as_ref().unwrap();
    row_overflow(postings, 1 + expected_terms.len());
    assert_eq!(postings.rows[0].key, InspectPostingKey::Speaker);
    assert!(postings.rows[0].present);
    for (row, term) in postings.rows[1..].iter().zip(expected_terms) {
        assert!(row.present, "{row:?}");
        assert_eq!(row.term_frequency, Some(1));
        assert_eq!(
            row.key,
            InspectPostingKey::Term {
                field: TracePostingField::Keyword,
                label: term.clone()
            }
        );
    }
    for row in &postings.rows {
        assert_eq!(row.citation.memory_id, source);
        assert_eq!(
            row.citation.span,
            TraceSpan::new(0, text.len() as u32).unwrap()
        );
    }
    assert!(diagnostics.sieve.as_ref().unwrap().rows.iter().any(|row| {
        row.projection == InspectProjection::PostingMembership
            && row.reason == InspectSieveReason::RowLimit
            && row.count == postings.observed - postings.rows.len() as u64
    }));
    let repeat = wire.call(inspect(SPACE, source, true)).await;
    let repeat = inspected(&repeat);
    assert_eq!(
        repeat
            .assertion_inspect
            .as_ref()
            .and_then(|view| view.receipt.as_ref()),
        Some(inspect_receipt)
    );
    let repeat = repeat.diagnostics.as_ref().unwrap();
    assert_eq!(repeat.posting_membership.as_ref(), Some(postings));
    assert_eq!(repeat.occurrences, diagnostics.occurrences);
}

async fn assert_recall(
    wire: &mut WireClient,
    expected: &BTreeSet<u128>,
    occurrence_source: u128,
    identity: brain_storage::SpaceIdentity,
) {
    let request = RequestBody::Recall(recall(CUE, expected.len() as u32, false));
    let Value::Map(mut fields) = ciborium::from_reader(request.encode().as_slice()).unwrap() else {
        panic!("expected RECALL request map");
    };
    fields.retain(|(key, _)| key.as_text() != Some("trace"));
    let mut payload = Vec::new();
    RequestEnvelope::default()
        .encode_into(&mut payload)
        .unwrap();
    ciborium::into_writer(&Value::Map(fields), &mut payload).unwrap();
    let plain = wire.send(request.opcode(), payload).await;
    omitted(&plain.wire, "trace");
    assert_eq!(
        recalled(&plain)
            .memories
            .iter()
            .map(|hit| hit.memory_id)
            .collect::<BTreeSet<_>>(),
        *expected
    );

    let traced = wire.call(RequestBody::Recall(recall(CUE, 3, true))).await;
    let projection = multihop(&traced);
    assert_eq!(
        projection.identity.namespace_id,
        *identity.namespace().as_bytes()
    );
    assert_eq!(projection.identity.space_id, SPACE.id());
    assert_eq!(
        projection.identity.generation_id,
        *identity.generation().as_bytes()
    );
    assert!(projection.identity.records_frontier >= SOURCE_COUNT as u64);
    assert!(!projection.identity.build_id.is_empty());
    let recall_wire = field(
        field(field(&traced.wire, "trace").unwrap(), "diagnostics").unwrap(),
        "multihop",
    )
    .unwrap();
    omitted(field(recall_wire, "identity").unwrap(), "overlay");

    let hits = recalled(&traced)
        .memories
        .iter()
        .map(|hit| hit.memory_id)
        .collect::<Vec<_>>();
    assert_eq!(hits.len(), 3);
    assert!(hits.iter().all(|id| expected.contains(id)));
    let windows = projection.coverage.as_ref().unwrap();
    row_overflow(windows, expected.len());
    assert_eq!(
        windows
            .rows
            .iter()
            .map(|row| row.memory_id)
            .collect::<BTreeSet<_>>()
            .len(),
        windows.rows.len()
    );
    for (index, row) in windows.rows.iter().enumerate() {
        assert!(expected.contains(&row.memory_id));
        assert_eq!(row.memory_id, row.window_anchor_id);
        if let Some(hit) = hits.get(index) {
            assert_eq!(row.memory_id, *hit);
            assert_eq!(row.decision, RecallTraceCoverageDecision::AddsEvidence);
        } else {
            assert_eq!(row.decision, RecallTraceCoverageDecision::OutsideLimit);
        }
    }
    let hydration = projection.hydration.as_ref().unwrap();
    assert_eq!(hydration.observed, hits.len() as u64);
    assert!(!hydration.truncated);
    assert_eq!(
        hydration
            .rows
            .iter()
            .map(|row| row.window_anchor_id)
            .collect::<Vec<_>>(),
        hits
    );
    assert!(hydration
        .rows
        .iter()
        .all(|row| row.outcome == RecallTraceHydrationOutcome::Returned));
    let lex = projection
        .lanes
        .as_ref()
        .unwrap()
        .rows
        .iter()
        .filter(|row| {
            row.lane == RecallTraceLane::MemoryLexical && row.work == RecallTraceWork::Candidates
        })
        .collect::<Vec<_>>();
    assert!(!lex.is_empty());
    assert_eq!(
        lex.iter().map(|row| row.consumed).sum::<u64>(),
        expected.len() as u64
    );
    assert!(
        lex.iter()
            .all(|row| row.ceiling == LEXICAL_LANE_DEPTH && row.first_stop.is_none()),
        "{lex:?}"
    );
    let ranks = projection.ranks.as_ref().unwrap();
    assert_eq!(ranks.observed, 3 * expected.len() as u64 + 1);
    assert!(ranks.truncated);
    let mut statement_ranks = ranks
        .rows
        .iter()
        .filter(|row| row.lane == Some(RecallTraceLane::StatementLexical));
    assert_eq!(
        statement_ranks
            .next()
            .map(|row| (row.memory_id, row.raw_rank)),
        Some((occurrence_source, Some(1)))
    );
    assert!(statement_ranks.next().is_none());
    assert!(ranks
        .rows
        .iter()
        .all(|row| expected.contains(&row.memory_id)));
    if let Some(dispositions) = &projection.dispositions {
        for row in &dispositions.rows {
            assert!(row.source_memory_id.is_none_or(|id| expected.contains(&id)));
            if let Some(TraceEvidenceId::Memory(id)) = row.evidence {
                assert!(expected.contains(&id));
            }
        }
    }
}

async fn add_facts(
    client: &mut Client,
    entity: [u8; 16],
    source: u128,
    count: std::ops::Range<usize>,
) {
    for number in count {
        let (_, body) = client
            .call(RequestBody::StatementCreate(StatementCreateRequest {
                kind: StatementKindWire::Fact,
                subject: entity,
                predicate: format!("{}:{PREDICATE}", SPACE.namespace),
                object: StatementObjectWire::Value(StatementValueWire::Text(format!(
                    "catalog item {number}"
                ))),
                confidence: 0.9,
                evidence: EvidenceRefWire::Inline(vec![memory_bytes(source)]),
                extractor_id: 0,
                valid_from_unix_nanos: 0,
                valid_to_unix_nanos: 0,
                event_at_unix_nanos: 0,
                schema_version: 0,
                session_id: 1,
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        assert!(matches!(body, ResponseBody::StatementCreate(_)), "{body:?}");
    }
    settle(client).await;
}

async fn statement_stop(
    wire: &mut WireClient,
    source: u128,
    facts: u64,
    stop: Option<RecallTraceStop>,
) {
    let request = RecallRequest {
        subject_name: NAMES[0].into(),
        ..recall(FACT_CUE, 3, true)
    };
    let reply = tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let reply = wire.call(RequestBody::Recall(request.clone())).await;
            let lanes = &multihop(&reply).lanes.as_ref().unwrap().rows;
            if lanes.iter().any(|row| {
                row.lane == RecallTraceLane::StatementLexical
                    && row.statement_bucket == Some(RecallTraceStatementBucket::Facts)
                    && row.work == RecallTraceWork::Candidates
                    && row.consumed == facts
            }) {
                break reply;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("all authored facts are searchable");
    let projection = multihop(&reply);
    assert!(projection.slots.as_ref().unwrap().rows.iter().any(|row| {
        matches!(
            row,
            RecallTraceSlot::Relation {
                resolution: RecallTraceSlotResolution::Resolved { .. }
            }
        )
    }));
    assert_eq!(
        recalled(&reply)
            .memories
            .iter()
            .map(|hit| hit.memory_id)
            .collect::<Vec<_>>(),
        [source]
    );

    let lanes = &projection.lanes.as_ref().unwrap().rows;
    let facts_lane = |work| {
        lanes
            .iter()
            .find(|row| {
                row.lane == RecallTraceLane::StatementLexical
                    && row.statement_bucket == Some(RecallTraceStatementBucket::Facts)
                    && row.work == work
            })
            .expect("executed fact guard")
    };
    assert_eq!(facts_lane(RecallTraceWork::Candidates).consumed, facts);
    assert_eq!(facts_lane(RecallTraceWork::Candidates).first_stop, None);
    let lookup = facts_lane(RecallTraceWork::EvidenceLookups);
    let citations = facts_lane(RecallTraceWork::DecodedCitations);
    assert_eq!(lookup.first_stop, stop);
    assert_eq!(citations.first_stop, None);
    // Each cited fact reads the statement and its assertion projection.
    let lookups_per_fact = 2;
    let expected_lookups = (facts * lookups_per_fact).min(FACT_LOOKUP_BUDGET);
    assert_eq!(lookup.consumed, expected_lookups);
    assert_eq!(citations.consumed, expected_lookups / lookups_per_fact);
    if stop.is_some() {
        assert_eq!(lookup.ceiling, expected_lookups);
        let dispositions = projection.dispositions.as_ref().unwrap();
        assert!(dispositions.observed >= facts);
        assert!(dispositions.truncated);
    } else {
        assert!(lookup.consumed < lookup.ceiling);
    }
}

async fn overlay_identity(wire: &mut WireClient, source: u128, peer: u128) {
    let txn_id = [0x63; 16];
    let request = |space: Space| {
        RequestBody::Recall(RecallRequest {
            txn_id: Some(txn_id),
            act_as: space.act_as(SUBJECT),
            ..recall(CUE, 3, true)
        })
    };
    denied(&wire.call(request(SPACE)).await, ErrorCodeWire::TxnNotFound);
    let begin = wire
        .call(RequestBody::TxnBegin(TxnBeginRequest {
            txn_id,
            timeout_seconds: 30,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    assert!(
        matches!(begin.body, ResponseBody::TxnBegin(_)),
        "{:?}",
        begin.body
    );
    denied(
        &wire.call(request(SIBLING)).await,
        ErrorCodeWire::TxnNotFound,
    );
    for weight in [0.25, 0.5] {
        let link = wire
            .call(RequestBody::Link(LinkRequest {
                source,
                target: peer,
                kind: EdgeKindWire::References,
                weight,
                txn_id: Some(txn_id),
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        assert!(
            matches!(link.body, ResponseBody::Link(_)),
            "{:?}",
            link.body
        );
    }
    let overlay = wire.call(request(SPACE)).await;
    assert_eq!(
        multihop(&overlay).identity.overlay,
        Some(RecallTraceOverlay {
            transaction_id: txn_id,
            frontier: 2
        })
    );
    let aborted = wire
        .call(RequestBody::TxnAbort(TxnAbortRequest {
            txn_id,
            act_as: None,
        }))
        .await;
    assert!(
        matches!(aborted.body, ResponseBody::TxnAbort(response) if response.operations_discarded == 2)
    );
    denied(
        &wire.call(request(SPACE)).await,
        ErrorCodeWire::TransactionTimeout,
    );
}

fn aggregate_trace_budget(identity: &RecallTraceIdentity) {
    let samples = TRACE_MAX_SECTION_ROWS + 3;
    let clauses = (0..samples)
        .map(|index| RecallTraceClause {
            lane: RecallTraceLane::MemoryLexical,
            field: TracePostingField::Body,
            occurrence: RecallTraceClauseOccurrence::Optional,
            kind: RecallTraceClauseKind::Term,
            label: Some(format!(
                "{index:03}{}",
                "x".repeat(TRACE_MAX_LABEL_BYTES - 3)
            )),
        })
        .collect::<Vec<_>>();
    let coverage = (0..samples as u128)
        .map(|index| RecallTraceCoverageRow {
            memory_id: u128::MAX - index,
            window_anchor_id: u128::MAX - index,
            decision: RecallTraceCoverageDecision::AddsEvidence,
            new_evidence: Some(TraceSection {
                observed: TRACE_MAX_ROW_WITNESSES as u64 + 1,
                rows: (0..=TRACE_MAX_ROW_WITNESSES)
                    .map(|witness| TraceEvidenceId::Fact([witness as u8; 16]))
                    .collect(),
                truncated: false,
            }),
        })
        .collect::<Vec<_>>();
    let hydration = (0..samples as u128)
        .map(|index| RecallTraceHydration {
            window_anchor_id: u128::MAX - index,
            outcome: RecallTraceHydrationOutcome::Returned,
            tokens_used: 400,
            witnesses: Some(TraceSection {
                observed: TRACE_MAX_ROW_WITNESSES as u64,
                rows: (0..TRACE_MAX_ROW_WITNESSES)
                    .map(|witness| TraceCitation {
                        memory_id: u128::MAX - index,
                        span: TraceSpan::new(1000 + witness as u32, 1100 + witness as u32).unwrap(),
                    })
                    .collect(),
                truncated: false,
            }),
        })
        .collect::<Vec<_>>();
    let sink = || RecallTraceSink::new(identity.clone(), TraceLimits::default());
    let mut clauses_only = sink();
    clauses
        .iter()
        .cloned()
        .for_each(|row| clauses_only.record(TraceRow::Clause(row)));
    let mut coverage_only = sink();
    coverage
        .iter()
        .cloned()
        .for_each(|row| coverage_only.record(TraceRow::Coverage(row)));
    let mut hydration_only = sink();
    hydration
        .iter()
        .cloned()
        .for_each(|row| hydration_only.record(TraceRow::Hydration(row)));
    let mut independent_sections = clauses_only.finish();
    independent_sections.coverage = coverage_only.finish().coverage;
    independent_sections.hydration = hydration_only.finish().hydration;
    row_overflow(independent_sections.clauses.as_ref().unwrap(), samples);
    row_overflow(independent_sections.coverage.as_ref().unwrap(), samples);
    row_overflow(independent_sections.hydration.as_ref().unwrap(), samples);
    assert!(cbor_size(&independent_sections) > TRACE_MAX_ENCODED_BYTES);
    let witnesses = independent_sections.coverage.as_ref().unwrap().rows[0]
        .new_evidence
        .as_ref()
        .unwrap();
    let supplied = coverage[0].new_evidence.as_ref().unwrap();
    assert_eq!(witnesses.observed, supplied.rows.len() as u64);
    assert_eq!(witnesses.rows, supplied.rows[..TRACE_MAX_ROW_WITNESSES]);
    assert!(witnesses.truncated);

    let before = RecallTraceLaneBudget {
        lane: RecallTraceLane::Coverage,
        statement_bucket: None,
        backend: None,
        lexical_fallback: None,
        work: RecallTraceWork::Windows,
        ceiling: 100,
        consumed: 99,
        first_stop: None,
    };
    let stopped = RecallTraceLaneBudget {
        consumed: 100,
        first_stop: Some(RecallTraceStop::WindowLimit),
        ..before
    };
    let sample = || {
        let mut mixed = sink();
        mixed.record(TraceRow::Lane(before));
        for reason in [RecallTraceRefusal::NotVisible, RecallTraceRefusal::NotLive] {
            mixed.record(TraceRow::Disposition(RecallTraceDisposition {
                lane: RecallTraceLane::ReverseIndex,
                admission: RecallTraceAdmission::Refused { reason },
                count: 2,
                source_memory_id: Some(u128::MAX),
                document_id: Some([0x23; 16]),
                document_kind: None,
                evidence: Some(TraceEvidenceId::Memory(u128::MAX)),
            }));
        }
        clauses
            .iter()
            .cloned()
            .for_each(|row| mixed.record(TraceRow::Clause(row)));
        coverage
            .iter()
            .cloned()
            .for_each(|row| mixed.record(TraceRow::Coverage(row)));
        hydration
            .iter()
            .cloned()
            .for_each(|row| mixed.record(TraceRow::Hydration(row)));
        mixed.record(TraceRow::Lane(stopped));
        mixed.record(TraceRow::Lane(RecallTraceLaneBudget {
            first_stop: Some(RecallTraceStop::Deadline),
            ..stopped
        }));
        mixed.finish()
    };
    let mixed = sample();
    assert_eq!(mixed, sample());
    assert!(cbor_size(&mixed) <= TRACE_MAX_ENCODED_BYTES);
    fn prefix<T: PartialEq + std::fmt::Debug>(mixed: &TraceSection<T>, separate: &TraceSection<T>) {
        assert_eq!(mixed.observed, separate.observed);
        assert!(mixed.truncated);
        assert_eq!(mixed.rows, separate.rows[..mixed.rows.len()]);
    }
    prefix(
        mixed.clauses.as_ref().unwrap(),
        independent_sections.clauses.as_ref().unwrap(),
    );
    prefix(
        mixed.coverage.as_ref().unwrap(),
        independent_sections.coverage.as_ref().unwrap(),
    );
    let hydration = mixed.hydration.as_ref().unwrap();
    prefix(hydration, independent_sections.hydration.as_ref().unwrap());
    assert!(
        hydration.rows.len() < TRACE_MAX_SECTION_ROWS,
        "the shared byte allowance must bind"
    );
    let lanes = mixed.lanes.unwrap();
    assert_eq!(lanes.observed, 3);
    assert_eq!(lanes.rows, [stopped]);
    assert!(!lanes.truncated);
    let refusals = mixed.dispositions.unwrap();
    assert_eq!(refusals.observed, 4);
    assert_eq!(refusals.rows.len(), 2);
    assert!(refusals.rows.iter().all(|row| {
        row.source_memory_id.is_none() && row.document_id.is_none() && row.evidence.is_none()
    }));
}

fn occurrence_candidates(evidence: &str) -> JsonValue {
    let roles: Vec<_> = NAMES
        .iter()
        .map(|name| {
            json!({
                "role": "participant", "quote": name, "description": null,
                "name": name, "kind": "person",
            })
        })
        .collect();
    let mut occurrence = json!({
        "id": null, "quote": evidence,
        "predicate": {"base_form": "review", "definition": "examine the inventory", "symmetric": false},
        "roles": roles, "circumstances": [], "polarity": "positive",
        "modality": "actual", "recurrence": "single", "property": null,
        "time": {"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null},
        "source": {"who": "unknown creator", "relayed_by": null},
        "basis": "stated", "links": [], "value_time": null,
    });
    let time = json!(occurrence["time"].to_string());
    occurrence["time"] = json!(time.to_string());
    let mut assertions = vec![occurrence];
    assertions.extend(std::iter::repeat_n(JsonValue::Null, INVALID_CANDIDATES));
    json!({"assertions": assertions})
}

#[tokio::test]
async fn native_trace_is_bounded_and_opt_in() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().unwrap();
    let copies = tempfile::tempdir().unwrap();
    // Letter-only terms: a word mixing letters and digits would be an
    // identifier, and so a mention of its own.
    let terms = (0..TERM_COUNT)
        .map(|index| {
            let letter = |n: usize| char::from(b'a' + u8::try_from(n % 26).unwrap());
            format!("marker{}{}q", letter(index / 26), letter(index))
        })
        .collect::<Vec<_>>();
    let evidence = format!("{} reviewed the inventory.", NAMES.join(" "));
    let text = format!("{evidence} {}", terms.join(" "));
    let occurrence_calls = Arc::new(AtomicUsize::new(0));
    let provider = Provider::scripted_with_delay(std::time::Duration::from_millis(100), {
        let text = text.clone();
        let evidence = evidence.clone();
        let occurrence_calls = occurrence_calls.clone();
        move |request| {
            if request["messages"].as_array()?.iter().any(|message| {
                serde_json::from_str::<JsonValue>(message["content"].as_str().unwrap_or_default())
                    .is_ok_and(|task| task["target_mentions"].is_array())
            }) {
                return Some(json!({"assertions": []}));
            }
            let prompt = request["messages"]
                .as_array()?
                .iter()
                .rev()
                .filter_map(|message| {
                    serde_json::from_str::<JsonValue>(message["content"].as_str()?).ok()
                })
                .find(|prompt| prompt["sentences"].is_array())?;
            if prompt["text"] != text {
                return Some(json!({"assertions": []}));
            }
            occurrence_calls.fetch_add(1, Ordering::Relaxed);
            Some(occurrence_candidates(&evidence))
        }
    })
    .await;
    let embed = KeywordDispatcher::new(&[(CUE, 0)], [0x34; 16]);
    embed.fail_texts(&[CUE, FACT_CUE]);
    let server = support_harness::start_with_configured_provider(
        data.path(),
        embed,
        ProviderKey {
            namespace: SPACE.namespace,
            provider: "openai",
            base_url: &provider.base_url,
            model: "fixture-chat",
            api_key: "sk-fixture-trace",
        },
        |spawn| {
            spawn.with_fixture_classifier(Arc::new(support_harness::NamedDetections {
                label: "named person",
                names: &NAMES,
            }))
        },
    )
    .await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    let mut wire = WireClient::connect(&server).await;
    for space in [SPACE, SIBLING] {
        client.create_space(space, SUBJECT).await;
    }
    let request = encode(SPACE, &text, 1, WaitMode::Ack);
    omitted(
        &ciborium::from_reader(request.encode().as_slice()).unwrap(),
        "wait",
    );
    let ack = wire.call(request).await;
    omitted(&ack.wire, "trace");
    let source = encoded(ack).memory_id;
    settle(&mut client).await;
    use brain_core::derivation_timing::{Outcome as TimingOutcome, Stage as TimingStage};
    let timings = tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let reply = wire.call(inspect(SPACE, source, true)).await;
            if let Some(timing) = inspected(&reply)
                .diagnostics
                .as_ref()
                .and_then(|diagnostics| diagnostics.derivation_timing.as_ref())
            {
                let has = |stage| timing.stages.iter().any(|row| row.stage == stage);
                if has(TimingStage::AdmitCommit) && has(TimingStage::EndToEnd) {
                    break timing.clone();
                }
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("live source revision carries finished timing");
    for stage in [
        TimingStage::QueueWait,
        TimingStage::Segment,
        TimingStage::Detect,
        TimingStage::HintWait,
        TimingStage::Compose,
        TimingStage::ComposeFirstByte,
        TimingStage::LocateValidate,
        TimingStage::SafetyNet,
        TimingStage::Ground,
        TimingStage::OrderedCommitWait,
        TimingStage::AdmitCommit,
        TimingStage::EntityResolution,
        TimingStage::StatementIndexing,
        TimingStage::LexicalPublication,
        TimingStage::EndToEnd,
    ] {
        let rows: Vec<_> = timings
            .stages
            .iter()
            .filter(|sample| sample.stage == stage)
            .collect();
        assert_eq!(rows.len(), 1, "{}", stage.label());
        if stage == TimingStage::EndToEnd {
            assert_eq!(rows[0].outcome, TimingOutcome::Success);
        }
    }
    assert!(timings.compose_usage.is_some());
    let mut expected = BTreeSet::from([source]);
    for index in 2..=SOURCE_COUNT {
        let request = encode(
            SPACE,
            &format!("inventory entry {index:03}"),
            index as u64,
            WaitMode::Ack,
        );
        expected.insert(encoded(wire.call(request).await).memory_id);
    }
    assert_eq!(expected.len(), SOURCE_COUNT);
    let foreign = encoded(
        wire.call(encode(SIBLING, "inventory foreign", 1, WaitMode::Ack))
            .await,
    )
    .memory_id;
    let forgotten = encoded(
        wire.call(encode(SPACE, "inventory forgotten", 1000, WaitMode::Ack))
            .await,
    )
    .memory_id;
    settle(&mut client).await;
    assert_eq!(occurrence_calls.load(Ordering::Relaxed), 1);
    let accessible = wire.call(inspect(SIBLING, foreign, true)).await;
    assert_eq!(inspected(&accessible).memory_id, foreign);
    let accessible = wire.call(inspect(SPACE, forgotten, true)).await;
    assert_eq!(inspected(&accessible).memory_id, forgotten);
    client.forget(SPACE, SUBJECT, forgotten).await;
    for hidden in [foreign, forgotten] {
        for trace in [false, true] {
            denied(
                &wire.call(inspect(SPACE, hidden, trace)).await,
                ErrorCodeWire::MemoryNotFound,
            );
        }
    }
    let mut expected_terms = brain_index::lexical_terms(&text);
    expected_terms.sort_unstable();
    expected_terms.dedup();
    assert!(terms
        .iter()
        .all(|term| expected_terms.binary_search(term).is_ok()));
    inspect_receipt_and_postings(&mut wire, source, &text, &expected_terms).await;
    let (identity, _) = active_records(data.path(), SPACE, Some(copies.path()));
    assert_recall(&mut wire, &expected, source, identity).await;
    let trace = wire.call(RequestBody::Recall(recall(CUE, 3, true))).await;
    aggregate_trace_budget(&multihop(&trace).identity);

    let mut grant = SPACE.act_as(SUBJECT).unwrap();
    grant.grant |= bits::SCHEMA_UPLOAD | bits::SCHEMA_ADMIN;
    let upload = wire
        .call(RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: format!(
                "namespace {}\ndefine predicate {PREDICATE} {{ kind: Fact object: Value<text> }}\n",
                SPACE.namespace
            ),
            dry_run: false,
            act_as: Some(grant),
            scope: SchemaScope::Space,
        }))
        .await;
    assert!(
        matches!(upload.body, ResponseBody::SchemaUpload(_)),
        "{:?}",
        upload.body
    );
    let (entity, _) = client.extracted_entity(SPACE, NAMES[0]).await;
    add_facts(&mut client, entity, source, 0..1).await;
    statement_stop(&mut wire, source, 1, None).await;
    add_facts(&mut client, entity, source, 1..SOURCE_COUNT).await;
    statement_stop(
        &mut wire,
        source,
        SOURCE_COUNT as u64,
        Some(RecallTraceStop::EvidenceLimit),
    )
    .await;
    overlay_identity(
        &mut wire,
        source,
        *expected.iter().find(|id| **id != source).unwrap(),
    )
    .await;
    let inspection = wire.call(inspect(SPACE, source, true)).await;
    let occurrences = inspected(&inspection)
        .diagnostics
        .as_ref()
        .unwrap()
        .occurrences
        .as_ref()
        .unwrap();
    assert_eq!(occurrences.observed, 1);
    let [occurrence] = occurrences.rows.as_slice() else {
        panic!(
            "expected one occurrence, got {occurrences:?}; omissions: {:?}",
            inspected(&inspection).diagnostics.as_ref().unwrap().sieve
        );
    };
    assert_eq!(occurrence.citation.memory_id, source);
    assert_eq!(
        occurrence.citation.span,
        TraceSpan::new(0, evidence.len() as u32).unwrap()
    );
    let mentions = occurrence.mentions.as_ref().expect("cited participants");
    assert_eq!(mentions.observed, NAMES.len() as u64);
    assert_eq!(mentions.rows.len(), TRACE_MAX_ROW_WITNESSES);
    assert!(mentions.truncated);
    for (mention, name) in mentions.rows.iter().zip(NAMES) {
        assert_eq!(
            &text[mention.span.start() as usize..mention.span.end() as usize],
            name
        );
    }
    server.stop().await;
}
