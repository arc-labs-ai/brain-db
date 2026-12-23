#![cfg(target_os = "linux")]

use std::path::Path;

use brain_core::nodes::statement::EvidenceSpan;
use brain_core::nodes::{
    EventContribution, EventId, EventIdentity, EventParticipant, EventRecord, EventRole,
    EventSourceKey, EventTime, EventTimes, UnresolvedEventTimeReason,
};
use brain_core::{EntityId, MemoryId, PredicateId, SourceGroup, StatementId};
use brain_metadata::api_keys::bits;
use brain_metadata::space_stats::statement_snapshot;
use brain_metadata::{publish_event, MetadataDb};
use brain_protocol::ops::memory::{
    EdgeDirectionWire, MultihopRecallTrace, RecallTrace, RecallTraceAdmission,
    RecallTraceClauseKind, RecallTraceClauseOccurrence, RecallTraceLane, RecallTraceLaneBudget,
    RecallTraceRefusal, RecallTraceSlot, RecallTraceSlotEntity, RecallTraceSlotResolution,
    RecallTraceStatementBucket, RecallTraceStop, RecallTraceWork, TraceEvidenceId,
    TracePostingField, TraceReadBackend,
};
use brain_protocol::{
    EncodeRequest, EvidenceRefWire, RecallRequest, RecallResponseFrame, RecallScopeWire,
    RequestBody, ResponseBody, RetrieverNameWire, SchemaScope, SchemaUploadRequest,
    SessionCreateRequest, StatementCreateRequest, StatementKindWire, StatementObjectWire,
    StatementSupersedeRequest, StatementValueWire, WaitMode,
};
use brain_server::config;
use brain_storage::SpaceIdentity;
use redb::ReadableTable;

mod support_derived;
mod support_harness;

use support_derived::{active_records, memory_bytes, Client, Space, POLL_DEADLINE, POLL_INTERVAL};
use support_harness::{start_with_real_keystore_from_config, KeywordDispatcher, Server};

const SPACE: Space = Space::new("tenant_recall_planning", "routing");
const SUBJECT: &str = "operator";
const ANCHOR: &str = "Orchid";
const ROUTES: &str = "tenant_recall_planning:routes";
const ARCHIVES: &str = "tenant_recall_planning:archives";
const CUE: &str = "routes beacon";
const VISIBLE_SESSION: u64 = 0;
const EXCLUDED_SESSION: u64 = 42;
const SCHEMA: &str = r#"
namespace tenant_recall_planning
define entity_type Person {}
define predicate routes {
    kind: Fact
    object: Any
}
define predicate archives {
    kind: Fact
    object: Any
}
define predicate residence {
    kind: Fact
    object: Any
}
define predicate colleague {
    kind: Fact
    object: Any
}
"#;

async fn boot(path: &Path) -> (Server, Client) {
    support_harness::install_multi_namespace_bounds();
    let dispatcher =
        KeywordDispatcher::new(&[("lexical only", 2), ("routes", 1), ("pulse", 1)], [7; 16]);
    let server = start_with_real_keystore_from_config(path, dispatcher, |cfg| {
        cfg.retrieval.query_embed_hedge_ms = 0;
    })
    .await;
    let client = Client::connect(&server, &[SPACE.namespace]).await;
    (server, client)
}

async fn create_space(server: &Server, client: &mut Client) {
    client.create_space(SPACE, SUBJECT).await;
    let grant = bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD;
    let token = server.mint_with_may_act(
        "svc",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | grant,
        vec![SPACE.namespace.into()],
    );
    let mut schema_client = Client::connect_with_token(server, &token).await;
    let mut selector = SPACE.act_as(SUBJECT).expect("exact space");
    selector.grant = grant;
    let (_, body) = schema_client
        .call(RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: SCHEMA.into(),
            dry_run: false,
            act_as: Some(selector),
            scope: SchemaScope::Space,
        }))
        .await;
    assert!(
        matches!(&body, ResponseBody::SchemaUpload(upload) if upload.validation_errors.is_empty()),
        "{body:?}"
    );
}

async fn create_excluded_session(client: &mut Client) {
    let (_, body) = client
        .call(RequestBody::SessionCreate(SessionCreateRequest {
            session_id: EXCLUDED_SESSION,
            title: None,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    assert!(matches!(body, ResponseBody::SessionCreate(session) if session.created));
}

async fn entity(client: &mut Client, name: &str) -> [u8; 16] {
    client
        .create_entity(SPACE, SUBJECT, support_derived::PERSON, name)
        .await
}

async fn encode(client: &mut Client, text: &str, session_id: u64) -> u128 {
    let (_, body) = client
        .call(RequestBody::Encode(EncodeRequest {
            source_context: None,
            text: text.into(),
            session_id,
            txn_id: None,
            act_as: SPACE.act_as(SUBJECT),
            wait: WaitMode::Ack,
            allow_duplicates: false,
        }))
        .await;
    let ResponseBody::Encode(written) = body else {
        panic!("ENCODE failed: {body:?}");
    };
    written.memory_id
}

fn fact_request(
    subject: [u8; 16],
    predicate: &str,
    object: StatementObjectWire,
    source: u128,
) -> StatementCreateRequest {
    StatementCreateRequest {
        kind: StatementKindWire::Fact,
        subject,
        predicate: predicate.into(),
        object,
        confidence: 0.9,
        evidence: EvidenceRefWire::Inline(vec![memory_bytes(source)]),
        extractor_id: 0,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: VISIBLE_SESSION,
        act_as: SPACE.act_as(SUBJECT),
    }
}

async fn fact(
    client: &mut Client,
    subject: [u8; 16],
    predicate: &str,
    object: StatementObjectWire,
    source: u128,
) -> [u8; 16] {
    let (_, body) = client
        .call(RequestBody::StatementCreate(fact_request(
            subject, predicate, object, source,
        )))
        .await;
    let ResponseBody::StatementCreate(created) = body else {
        panic!("STATEMENT_CREATE failed: {body:?}");
    };
    created.statement_id
}

fn text_value(text: impl Into<String>) -> StatementObjectWire {
    StatementObjectWire::Value(StatementValueWire::Text(text.into()))
}

fn request(cue: &str, top_k: u32, graph: bool) -> RecallRequest {
    RecallRequest {
        scope: RecallScopeWire::Space,
        trace: true,
        cue_text: cue.into(),
        subject_name: ANCHOR.into(),
        max_results: top_k,
        confidence_threshold: 0.9,
        session_filter: Some(vec![VISIBLE_SESSION]),
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state: Default::default(),
        salience_floor: 0.0,
        include_edges: false,
        include_graph: graph,
        include_text: true,
        txn_id: None,
        act_as: SPACE.act_as(SUBJECT),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    }
}

async fn recall(client: &mut Client, request: RecallRequest) -> RecallResponseFrame {
    let (_, body) = client.call(RequestBody::Recall(request)).await;
    let ResponseBody::Recall(answer) = body else {
        panic!("RECALL failed: {body:?}");
    };
    assert!(answer.is_final);
    answer
}

fn trace(answer: &RecallResponseFrame) -> &RecallTrace {
    answer.trace.as_deref().expect("requested trace")
}

fn multihop(answer: &RecallResponseFrame) -> &MultihopRecallTrace {
    trace(answer)
        .diagnostics
        .multihop
        .as_ref()
        .expect("native structured diagnostics")
}

fn assert_plan(answer: &RecallResponseFrame, anchor: [u8; 16]) -> u32 {
    let trace = multihop(answer);
    assert_eq!(trace.identity.space_id, SPACE.id());
    assert_ne!(trace.identity.generation_id, [0; 16]);
    assert!(trace.identity.records_frontier > 0);
    let slots = &trace.slots.as_ref().expect("planned slots").rows;
    assert!(slots.contains(&RecallTraceSlot::Subject {
        operand: 0,
        direction: Some(EdgeDirectionWire::Outgoing),
        resolution: RecallTraceSlotResolution::Resolved {
            value: RecallTraceSlotEntity(anchor),
        },
    }));
    slots
        .iter()
        .find_map(|slot| match slot {
            RecallTraceSlot::Relation {
                resolution: RecallTraceSlotResolution::Resolved { value },
            } => Some(*value),
            _ => None,
        })
        .expect("resolved routes predicate")
}

fn lane_work(answer: &RecallResponseFrame) -> &[RecallTraceLaneBudget] {
    &multihop(answer)
        .lanes
        .as_ref()
        .expect("executed lanes")
        .rows
}

fn raw_candidate(answer: &RecallResponseFrame, lane: RecallTraceLane, source: u128) -> bool {
    multihop(answer)
        .ranks
        .as_ref()
        .expect("rank diagnostics")
        .rows
        .iter()
        .any(|row| row.memory_id == source && row.lane == Some(lane) && row.raw_rank.is_some())
}

fn admitted(
    answer: &RecallResponseFrame,
    lane: RecallTraceLane,
    source: u128,
    evidence: TraceEvidenceId,
) -> bool {
    multihop(answer)
        .dispositions
        .as_ref()
        .expect("evidence dispositions")
        .rows
        .iter()
        .any(|row| {
            row.lane == lane
                && row.admission == RecallTraceAdmission::Admitted
                && row.source_memory_id == Some(source)
                && row.evidence == Some(evidence)
        })
}

fn refused(answer: &RecallResponseFrame, lane: RecallTraceLane, reason: RecallTraceRefusal) -> u64 {
    multihop(answer)
        .dispositions
        .as_ref()
        .expect("evidence dispositions")
        .rows
        .iter()
        .filter(|row| row.lane == lane && row.admission == RecallTraceAdmission::Refused { reason })
        .map(|row| {
            assert!(row.source_memory_id.is_none());
            assert!(row.evidence.is_none());
            row.count
        })
        .sum()
}

fn returned(answer: &RecallResponseFrame, source: u128) -> bool {
    answer.memories.iter().any(|hit| hit.memory_id == source)
}

fn admitted_sources(answer: &RecallResponseFrame, lane: RecallTraceLane) -> Vec<u128> {
    let mut sources: Vec<u128> = multihop(answer)
        .dispositions
        .as_ref()
        .expect("evidence dispositions")
        .rows
        .iter()
        .filter(|row| row.lane == lane && row.admission == RecallTraceAdmission::Admitted)
        .filter_map(|row| row.source_memory_id)
        .collect();
    sources.sort_unstable();
    sources.dedup();
    sources
}

fn assert_unresolved_relation(
    answer: &RecallResponseFrame,
    anchor: [u8; 16],
    relation: RecallTraceSlotResolution<u32>,
) {
    let slots = &multihop(answer).slots.as_ref().expect("planned slots").rows;
    assert!(slots.contains(&RecallTraceSlot::Subject {
        operand: 0,
        direction: None,
        resolution: RecallTraceSlotResolution::Resolved {
            value: RecallTraceSlotEntity(anchor),
        },
    }));
    assert!(slots.contains(&RecallTraceSlot::Relation {
        resolution: relation,
    }));
}

fn assert_relevance_only(answer: &RecallResponseFrame, lane: RecallTraceLane, source: u128) {
    let trace = multihop(answer);
    assert!(
        trace
            .clauses
            .as_ref()
            .expect("trace clauses")
            .rows
            .iter()
            .any(|row| {
                row.lane == lane
                    && row.field == TracePostingField::Predicate
                    && row.kind == RecallTraceClauseKind::Filter
                    && row.occurrence == RecallTraceClauseOccurrence::Optional
                    && row.label.as_deref() == Some("relevance_only")
            }),
        "{lane:?} should report relevance_only for the unresolved predicate"
    );
    let admissions: Vec<_> = trace
        .dispositions
        .as_ref()
        .expect("evidence dispositions")
        .rows
        .iter()
        .filter(|row| row.lane == lane && row.admission == RecallTraceAdmission::Admitted)
        .collect();
    assert!(
        admissions
            .iter()
            .any(|row| row.source_memory_id == Some(source)),
        "{lane:?} should admit source {source:032x}"
    );
    for row in admissions {
        assert!(row.evidence.is_none(), "{row:?}");
        assert!(row.document_id.is_none(), "{row:?}");
        assert!(row.document_kind.is_none(), "{row:?}");
    }
    assert_eq!(refused(answer, lane, RecallTraceRefusal::UnresolvedSlot), 0);
}

#[tokio::test]
async fn unresolved_relation_keeps_statement_relevance_votes() {
    use RecallTraceLane::{MemoryLexical, ReverseIndex, Semantic, StatementLexical};
    const CUE_TERM: &str = "waybill";

    let data = tempfile::tempdir().expect("isolated server");
    let (server, mut client) = boot(data.path()).await;
    create_space(&server, &mut client).await;
    let orchid = entity(&mut client, ANCHOR).await;
    let source = encode(&mut client, "Pulse indicator.", VISIBLE_SESSION).await;
    let claim = fact(&mut client, orchid, ROUTES, text_value(CUE_TERM), source).await;

    let resolved_query = request(&format!("routes {CUE_TERM}"), 10, false);
    tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let answer = recall(&mut client, resolved_query.clone()).await;
            if admitted(
                &answer,
                StatementLexical,
                source,
                TraceEvidenceId::Fact(claim),
            ) {
                break;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("the authored claim is searchable with the declared predicate");

    let answer = recall(&mut client, request(CUE_TERM, 10, false)).await;
    assert_unresolved_relation(&answer, orchid, RecallTraceSlotResolution::Unknown);
    assert_relevance_only(&answer, StatementLexical, source);
    assert!(raw_candidate(&answer, StatementLexical, source));
    for lane in [MemoryLexical, Semantic, ReverseIndex] {
        assert!(!raw_candidate(&answer, lane, source), "{lane:?}");
    }
    let hit = answer
        .memories
        .iter()
        .find(|hit| hit.memory_id == source)
        .expect("the claim relevance vote surfaced its source");
    assert_eq!(hit.contributing_retrievers, [RetrieverNameWire::Statement]);
    assert!(hit.claims.is_empty());
    assert!(trace(&answer).diagnostics.scorer_promotions.is_empty());
    server.stop().await;
}

#[tokio::test]
async fn reverse_only_evidence_reaches_recall() {
    use RecallTraceLane::{MemoryLexical, ReverseIndex, Semantic, StatementLexical};

    let data = tempfile::tempdir().expect("isolated server");
    let (server, mut client) = boot(data.path()).await;
    create_space(&server, &mut client).await;
    create_excluded_session(&mut client).await;
    let orchid = entity(&mut client, ANCHOR).await;
    let hidden = encode(&mut client, "Sealed inventory slip.", EXCLUDED_SESSION).await;
    let reverse = encode(&mut client, "Unsigned dispatch folio.", VISIBLE_SESSION).await;
    let forgotten = encode(&mut client, "Punched cargo manifest.", VISIBLE_SESSION).await;
    let lexical = encode(&mut client, "Lexical only beacon ledger.", VISIBLE_SESSION).await;
    let ann = encode(&mut client, "Pulse indicator.", VISIBLE_SESSION).await;
    let reverse_fact = fact(&mut client, orchid, ROUTES, text_value("granite"), reverse).await;
    let forgotten_fact = fact(&mut client, orchid, ROUTES, text_value("slate"), forgotten).await;
    fact(&mut client, orchid, ROUTES, text_value("quartz"), hidden).await;

    let query = request(CUE, 10, false);
    let before = tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let answer = recall(&mut client, query.clone()).await;
            if raw_candidate(&answer, MemoryLexical, lexical)
                && raw_candidate(&answer, Semantic, ann)
            {
                break answer;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("both base lanes return their controls");

    let predicate = assert_plan(&before, orchid);
    assert!(!raw_candidate(&before, MemoryLexical, ann));
    assert!(!raw_candidate(&before, Semantic, lexical));
    assert!(raw_candidate(&before, ReverseIndex, reverse));
    assert!(admitted(
        &before,
        ReverseIndex,
        reverse,
        TraceEvidenceId::Fact(reverse_fact)
    ));
    assert!(admitted(
        &before,
        ReverseIndex,
        forgotten,
        TraceEvidenceId::Fact(forgotten_fact)
    ));
    for lane in [MemoryLexical, Semantic, StatementLexical] {
        assert!(!raw_candidate(&before, lane, reverse), "{lane:?}");
    }
    let hit = before
        .memories
        .iter()
        .find(|hit| hit.memory_id == reverse)
        .expect("reverse-only hit");
    assert_eq!(hit.text, "Unsigned dispatch folio.");
    assert_eq!(hit.contributing_retrievers, [RetrieverNameWire::Statement]);
    assert!(returned(&before, forgotten));
    assert!(!returned(&before, hidden));
    assert_eq!(
        refused(&before, ReverseIndex, RecallTraceRefusal::NotVisible),
        1
    );

    let visits = lane_work(&before)
        .iter()
        .find(|row| row.lane == ReverseIndex && row.work == RecallTraceWork::PostingVisits)
        .expect("reverse posting work");
    assert!((1..=48).contains(&visits.consumed), "{visits:?}");
    assert!(visits.consumed <= visits.ceiling);
    assert_eq!(visits.backend, Some(TraceReadBackend::NativePostings));
    assert_eq!(visits.first_stop, None);
    let candidates = lane_work(&before)
        .iter()
        .find(|row| row.lane == ReverseIndex && row.work == RecallTraceWork::Candidates)
        .expect("reverse materialization work");
    assert_eq!(
        candidates.consumed, 3,
        "the excluded source also costs work"
    );

    client.forget(SPACE, SUBJECT, forgotten).await;
    let after = recall(&mut client, query).await;
    assert_eq!(assert_plan(&after, orchid), predicate);
    assert_eq!(
        multihop(&after).identity.generation_id,
        multihop(&before).identity.generation_id
    );
    assert!(returned(&after, reverse));
    assert!(!returned(&after, forgotten));
    assert!(!raw_candidate(&after, ReverseIndex, forgotten));
    assert!(!admitted(
        &after,
        ReverseIndex,
        forgotten,
        TraceEvidenceId::Fact(forgotten_fact)
    ));
    assert!(!returned(&after, hidden));
    server.stop().await;
}

fn statement_work(answer: &RecallResponseFrame) -> Vec<RecallTraceLaneBudget> {
    lane_work(answer)
        .iter()
        .filter(|row| row.statement_bucket.is_some())
        .copied()
        .collect()
}

#[tokio::test]
async fn statement_budget_is_independent_of_response_limit() {
    use RecallTraceStatementBucket::{
        Facts, GeneratedQuestions, OccurrenceAndRelationshipDocuments,
    };
    const FACTS_WRITTEN: u64 = 72;

    let data = tempfile::tempdir().expect("isolated server");
    let (server, mut client) = boot(data.path()).await;
    create_space(&server, &mut client).await;
    let orchid = entity(&mut client, ANCHOR).await;
    let source = encode(&mut client, "Beacon freight record.", VISIBLE_SESSION).await;
    encode(&mut client, "Beacon warehouse record.", VISIBLE_SESSION).await;
    for index in 0..FACTS_WRITTEN {
        fact(
            &mut client,
            orchid,
            ROUTES,
            text_value(format!("beacon parcel {index}")),
            source,
        )
        .await;
    }

    let narrow_query = request(CUE, 1, false);
    let wide_query = RecallRequest {
        max_results: 10,
        ..narrow_query.clone()
    };
    let (narrow, wide) = tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let answer = recall(&mut client, narrow_query.clone()).await;
            if statement_work(&answer).iter().any(|row| {
                row.statement_bucket == Some(Facts)
                    && row.work == RecallTraceWork::Candidates
                    && row.consumed == FACTS_WRITTEN
            }) {
                let wide = recall(&mut client, wide_query.clone()).await;
                let narrow_view = &multihop(&answer).identity;
                let wide_view = &multihop(&wide).identity;
                if narrow_view.generation_id == wide_view.generation_id
                    && narrow_view.records_frontier == wide_view.records_frontier
                {
                    break (answer, wide);
                }
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("all authored facts are searchable on the same generation frontier at both limits");

    assert_eq!(assert_plan(&narrow, orchid), assert_plan(&wide, orchid));
    assert_eq!(narrow.memories.len(), 1);
    assert_eq!(wide.memories.len(), 2);

    let work = statement_work(&narrow);
    assert_eq!(work, statement_work(&wide));
    for (bucket, allowance, consumed) in [
        (Facts, 500, FACTS_WRITTEN),
        (OccurrenceAndRelationshipDocuments, 250, 0),
        (GeneratedQuestions, 250, 0),
    ] {
        let rows: Vec<_> = work
            .iter()
            .filter(|row| row.statement_bucket == Some(bucket))
            .collect();
        let allocation = rows
            .iter()
            .find(|row| row.work == RecallTraceWork::Candidates)
            .expect("bucket shortlist");
        assert_eq!(allocation.ceiling, allowance, "{bucket:?}");
        assert_eq!(allocation.consumed, consumed, "{bucket:?}");
        let lookups = rows
            .iter()
            .find(|row| row.work == RecallTraceWork::EvidenceLookups)
            .expect("bucket evidence work");
        let citations = rows
            .iter()
            .find(|row| row.work == RecallTraceWork::DecodedCitations)
            .expect("bucket citation work");
        if bucket == Facts {
            assert_eq!(lookups.consumed, 64);
            assert_eq!(lookups.ceiling, lookups.consumed);
            assert_eq!(lookups.first_stop, Some(RecallTraceStop::EvidenceLimit));
            // Each decoded citation costs the fact's lookup and its assertion read.
            assert_eq!(2 * citations.consumed, lookups.consumed);
        } else {
            assert_eq!(lookups.consumed, 0);
            assert_eq!(citations.consumed, 0);
            assert_eq!(lookups.first_stop, None);
        }
    }
    server.stop().await;
}

struct EventLink<'a> {
    fact: [u8; 16],
    source: u128,
    text: &'a str,
}

fn publish_event_links(
    path: &Path,
    anchor: [u8; 16],
    links: &[EventLink<'_>],
) -> (SpaceIdentity, Vec<EventId>, PredicateId) {
    let (identity, records) = active_records(path, SPACE, None);
    let db = MetadataDb::open(records).expect("open stopped generation");
    let read = db.read_txn().expect("read fixture facts");
    let rows = statement_snapshot(&read).expect("fact snapshot");
    let write = db.write_txn().expect("publish fixture event links");
    let mut events = Vec::new();
    let mut predicates = Vec::new();
    for (candidate, link) in (0..).zip(links) {
        let row = rows
            .get(link.fact)
            .expect("read event fact")
            .expect("authored event fact")
            .value();
        let span = EvidenceSpan::whole(MemoryId::from_raw(link.source), link.text)
            .expect("whole source witness");
        let source = EventSourceKey::new(span, 1, candidate);
        let id = EventId::from_source(identity.generation(), source);
        let predicate = PredicateId::from(row.predicate_id);
        let event = EventRecord::new(
            EventIdentity::Canonical(id),
            None,
            predicate,
            EventTimes::new(
                EventTime::Unresolved {
                    reason: UnresolvedEventTimeReason::Absent,
                },
                None,
                row.extracted_at_unix_nanos,
            ),
            vec![EventParticipant::new(
                EntityId::from_bytes(anchor),
                EventRole::Participant,
            )],
            vec![EventContribution::new(
                source,
                SourceGroup::from_group_id(1),
                StatementId::from_bytes(link.fact),
            )],
        )
        .expect("typed event fixture");
        publish_event(&write, row.scope(), &event).expect("publish typed event postings");
        events.push(id);
        predicates.push(predicate);
    }
    write.commit().expect("commit fixture event postings");
    (identity, events, predicates[0])
}

fn before_weight(answer: &RecallResponseFrame, source: u128) -> f64 {
    trace(answer)
        .diagnostics
        .scores
        .iter()
        .find(|row| row.memory_id == source)
        .expect("pre-weight score for the visible candidate")
        .before_weight
}

fn assert_base_only(answer: &RecallResponseFrame, source: u128) {
    assert!(returned(answer, source), "base candidate {source:032x}");
    let fusion = trace(answer).fusion.as_ref().expect("fusion breakdown");
    let item = fusion
        .items
        .iter()
        .find(|item| item.memory_id == source)
        .expect("base fusion candidate");
    assert!(!item.lane_scores.is_empty());
    assert!(
        item.lane_scores.iter().all(|(lane, _)| {
            matches!(
                lane,
                RetrieverNameWire::Lexical | RetrieverNameWire::Semantic
            )
        }),
        "{item:?}"
    );
}

#[tokio::test]
async fn mismatched_statement_and_graph_votes_contribute_nothing() {
    use RecallTraceLane::{OccurrenceWalk, StatementLexical};
    use RecallTraceRefusal::{MissingEvidence, NotVisible, RelationMismatch, SubjectMismatch};
    const MATCHED: &str = "Beacon matched dispatch.";
    const OTHER_SUBJECT: &str = "Beacon alternate dispatch.";
    const OTHER_RELATION: &str = "Beacon archived dispatch.";
    const INCOMING: &str = "Beacon incoming dispatch.";
    const MIXED: &str = "Beacon consolidated dispatch.";
    const MISSING: &str = "Beacon unattested dispatch.";
    const DENIED: &str = "Beacon restricted dispatch.";

    let data = tempfile::tempdir().expect("isolated server");
    let (server, mut client) = boot(data.path()).await;
    create_space(&server, &mut client).await;
    create_excluded_session(&mut client).await;
    let orchid = entity(&mut client, ANCHOR).await;
    let other = entity(&mut client, "Juniper").await;
    let beacon = entity(&mut client, "Beacon Station").await;
    let matched = encode(&mut client, MATCHED, VISIBLE_SESSION).await;
    let wrong_subject = encode(&mut client, OTHER_SUBJECT, VISIBLE_SESSION).await;
    let wrong_relation = encode(&mut client, OTHER_RELATION, VISIBLE_SESSION).await;
    let wrong_direction = encode(&mut client, INCOMING, VISIBLE_SESSION).await;
    let mixed = encode(&mut client, MIXED, VISIBLE_SESSION).await;
    let missing = encode(&mut client, MISSING, VISIBLE_SESSION).await;
    let denied = encode(&mut client, DENIED, EXCLUDED_SESSION).await;
    let matched_fact = fact(
        &mut client,
        orchid,
        ROUTES,
        StatementObjectWire::EntityRef(beacon),
        matched,
    )
    .await;
    let subject_fact = fact(
        &mut client,
        other,
        ROUTES,
        StatementObjectWire::EntityRef(beacon),
        wrong_subject,
    )
    .await;
    let relation_fact = fact(
        &mut client,
        orchid,
        ARCHIVES,
        StatementObjectWire::EntityRef(beacon),
        wrong_relation,
    )
    .await;
    let direction_fact = fact(
        &mut client,
        beacon,
        ROUTES,
        StatementObjectWire::EntityRef(orchid),
        wrong_direction,
    )
    .await;
    let mixed_subject = fact(
        &mut client,
        orchid,
        ARCHIVES,
        text_value("beacon summary"),
        mixed,
    )
    .await;
    let mixed_relation = fact(
        &mut client,
        other,
        ROUTES,
        text_value("beacon transfer"),
        mixed,
    )
    .await;
    let denied_fact = fact(
        &mut client,
        orchid,
        ROUTES,
        text_value("beacon restricted parcel"),
        denied,
    )
    .await;
    drop(client);
    server.stop().await;

    let (identity, events, predicate) = publish_event_links(
        data.path(),
        orchid,
        &[
            EventLink {
                fact: matched_fact,
                source: matched,
                text: MATCHED,
            },
            EventLink {
                fact: subject_fact,
                source: wrong_subject,
                text: OTHER_SUBJECT,
            },
            EventLink {
                fact: relation_fact,
                source: wrong_relation,
                text: OTHER_RELATION,
            },
            EventLink {
                fact: direction_fact,
                source: wrong_direction,
                text: INCOMING,
            },
            EventLink {
                fact: mixed_subject,
                source: mixed,
                text: MIXED,
            },
            EventLink {
                fact: mixed_relation,
                source: mixed,
                text: MIXED,
            },
            EventLink {
                fact: matched_fact,
                source: missing,
                text: MISSING,
            },
            EventLink {
                fact: denied_fact,
                source: denied,
                text: DENIED,
            },
        ],
    );
    let (server, mut client) = boot(data.path()).await;
    let graph_query = request(CUE, 10, true);
    let with_graph = tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let answer = recall(&mut client, graph_query.clone()).await;
            if statement_work(&answer).iter().any(|row| {
                row.statement_bucket == Some(RecallTraceStatementBucket::Facts)
                    && row.work == RecallTraceWork::Candidates
                    && row.consumed == 7
            }) {
                break answer;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("all seven statement candidates are searchable");
    let without_graph = recall(
        &mut client,
        RecallRequest {
            include_graph: false,
            ..graph_query
        },
    )
    .await;

    assert_eq!(assert_plan(&with_graph, orchid), predicate.raw());
    assert_eq!(assert_plan(&without_graph, orchid), predicate.raw());
    let rejected_sources = [
        wrong_subject,
        wrong_relation,
        wrong_direction,
        mixed,
        missing,
    ];
    for answer in [&with_graph, &without_graph] {
        assert_eq!(
            multihop(answer).identity.generation_id,
            *identity.generation().as_bytes()
        );
        assert!(admitted(
            answer,
            StatementLexical,
            matched,
            TraceEvidenceId::Fact(matched_fact)
        ));
        assert_eq!(refused(answer, StatementLexical, RelationMismatch), 2);
        assert_eq!(refused(answer, StatementLexical, SubjectMismatch), 3);
        assert_eq!(refused(answer, StatementLexical, NotVisible), 1);
        assert!(!returned(answer, denied));
        for source in rejected_sources {
            assert_base_only(answer, source);
        }
    }

    assert!(admitted(
        &with_graph,
        OccurrenceWalk,
        matched,
        TraceEvidenceId::Event(events[0].to_bytes())
    ));
    assert_eq!(
        before_weight(&with_graph, matched).to_bits(),
        before_weight(&without_graph, matched).to_bits(),
        "graph reach adds nothing to a candidate a lane found"
    );
    for source in rejected_sources {
        assert_eq!(
            before_weight(&with_graph, source).to_bits(),
            before_weight(&without_graph, source).to_bits(),
            "graph addend for {source:032x}"
        );
    }
    for (reason, minimum) in [
        (SubjectMismatch, 3),
        (RelationMismatch, 2),
        (MissingEvidence, 1),
        (NotVisible, 1),
    ] {
        assert!(
            refused(&with_graph, OccurrenceWalk, reason) >= minimum,
            "{reason:?}"
        );
    }
    assert!(lane_work(&with_graph)
        .iter()
        .any(|row| row.lane == OccurrenceWalk && row.consumed > 0 && row.consumed <= row.ceiling));
    // Without the graph the walk only selects the promoting assertion of a
    // matched fact: it admits no occurrence vote.
    assert!(multihop(&without_graph)
        .dispositions
        .as_ref()
        .expect("evidence dispositions")
        .rows
        .iter()
        .all(|row| row.lane != OccurrenceWalk || row.admission != RecallTraceAdmission::Admitted));
    assert!(!admitted(
        &without_graph,
        OccurrenceWalk,
        matched,
        TraceEvidenceId::Event(events[0].to_bytes())
    ));

    // "beacon" is in every memory. Alone it is the cue's only evidence: the
    // statement and occurrence lanes admit the matched memory on it, and every
    // memory is a passage candidate.
    let answer = recall(&mut client, request("beacon", 10, true)).await;
    assert_unresolved_relation(&answer, orchid, RecallTraceSlotResolution::Unknown);
    assert_relevance_only(&answer, StatementLexical, matched);
    assert_relevance_only(&answer, OccurrenceWalk, matched);
    assert!(!returned(&answer, denied));
    for source in std::iter::once(matched).chain(rejected_sources) {
        assert!(
            returned(&answer, source),
            "beacon: passage candidate {source:032x}"
        );
    }
    assert!(answer.memories.iter().all(|hit| hit.claims.is_empty()));

    // "routes" and "archives" each name a declared predicate, so the relation
    // slot holds both senses and the anchor is read as their subject: the
    // structured lanes admit exactly the anchor's facts under either sense, and
    // a fact of another subject, the incoming fact, the unattested citation and
    // the hidden memory contribute nothing. "beacon", in every memory, carries
    // no lexical weight: the statement lexical lane admits nothing on it.
    let cue = "routes archives beacon";
    let answer = recall(&mut client, request(cue, 10, true)).await;
    let slots = &multihop(&answer)
        .slots
        .as_ref()
        .expect("planned slots")
        .rows;
    assert!(
        slots.contains(&RecallTraceSlot::Subject {
            operand: 0,
            direction: Some(EdgeDirectionWire::Outgoing),
            resolution: RecallTraceSlotResolution::Resolved {
                value: RecallTraceSlotEntity(orchid),
            },
        }),
        "{slots:?}"
    );
    assert!(
        slots.contains(&RecallTraceSlot::Relation {
            resolution: RecallTraceSlotResolution::Ambiguous { matches: 2 },
        }),
        "{slots:?}"
    );
    assert_eq!(
        answer
            .trace
            .as_ref()
            .expect("requested trace")
            .diagnostics
            .lexical_terms,
        brain_index::lexical_terms("archives")
    );
    assert!(admitted_sources(&answer, StatementLexical).is_empty());
    let mut anchor_facts = vec![matched, wrong_relation, mixed];
    anchor_facts.sort_unstable();
    for lane in [RecallTraceLane::ReverseIndex, OccurrenceWalk] {
        assert_eq!(admitted_sources(&answer, lane), anchor_facts, "{lane:?}");
    }
    assert!(!returned(&answer, denied));
    for source in std::iter::once(matched).chain(rejected_sources) {
        assert_eq!(
            returned(&answer, source),
            anchor_facts.contains(&source),
            "{cue:?}: candidate {source:032x}"
        );
    }
    assert!(answer.memories.iter().all(|hit| hit.claims.is_empty()));
    server.stop().await;
}

/// Read as of an instant before a move was recorded, a recall asking where
/// someone lives ranks the memory that stated the old home first: its
/// residence claim was current at that instant, and the memory reporting the
/// move, recorded later, is absent from every lane and its claim votes for
/// nothing. Read at present, the memory reporting the move ranks above the
/// memory whose claim it superseded.
#[tokio::test]
async fn an_as_of_recall_ranks_by_the_record_as_it_stood_then() {
    const RESIDENCE: &str = "tenant_recall_planning:residence";
    const COLLEAGUE: &str = "tenant_recall_planning:colleague";
    const CUE: &str = "Where does Priya live?";

    let data = tempfile::tempdir().expect("isolated server");
    let (server, mut client) = boot(data.path()).await;
    create_space(&server, &mut client).await;
    let priya = entity(&mut client, "Priya Raman").await;
    let stated = encode(&mut client, "Priya Raman lives in Berlin.", VISIBLE_SESSION).await;
    let neighbour = encode(
        &mut client,
        "Priya Raman lives near Tomasz, her colleague.",
        VISIBLE_SESSION,
    )
    .await;
    for unrelated in [
        "The warehouse robot ships in March.",
        "The book club meets on the first Monday.",
        "Halcyon Robotics opened a new lab.",
        "Tomasz presented the quarterly roadmap.",
    ] {
        encode(&mut client, unrelated, VISIBLE_SESSION).await;
    }
    let berlin = fact(&mut client, priya, RESIDENCE, text_value("Berlin"), stated).await;
    fact(
        &mut client,
        priya,
        COLLEAGUE,
        text_value("Tomasz"),
        neighbour,
    )
    .await;
    client.wait_settled(SPACE, SUBJECT).await;
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    let before_the_move = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after the epoch")
        .as_nanos() as u64;
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;

    let moved = encode(
        &mut client,
        "Priya has moved from Berlin to Amsterdam; she no longer lives in Berlin.",
        VISIBLE_SESSION,
    )
    .await;
    let (_, body) = client
        .call(RequestBody::StatementSupersede(StatementSupersedeRequest {
            old_statement_id: berlin,
            new_statement: fact_request(priya, RESIDENCE, text_value("Amsterdam"), moved),
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::StatementSupersede(superseded) = body else {
        panic!("STATEMENT_SUPERSEDE failed: {body:?}");
    };
    let amsterdam = superseded.new_statement_id;
    client.wait_settled(SPACE, SUBJECT).await;

    let query = RecallRequest {
        subject_name: String::new(),
        confidence_threshold: 0.0,
        ..request(CUE, 6, false)
    };
    let order = |answer: &RecallResponseFrame| {
        answer
            .memories
            .iter()
            .map(|hit| hit.memory_id)
            .collect::<Vec<_>>()
    };

    tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let answer = recall(&mut client, query.clone()).await;
            if [stated, neighbour, moved]
                .into_iter()
                .all(|memory| raw_candidate(&answer, RecallTraceLane::MemoryLexical, memory))
            {
                break;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("the lexical lane indexes every memory");

    let then = recall(
        &mut client,
        RecallRequest {
            as_of_record_time_unix_nanos: Some(before_the_move),
            ..query.clone()
        },
    )
    .await;
    assert_eq!(order(&then).first(), Some(&stated), "{:?}", order(&then));
    assert!(!returned(&then, moved), "{:?}", order(&then));
    assert!(multihop(&then)
        .ranks
        .iter()
        .flat_map(|section| &section.rows)
        .all(|rank| rank.memory_id != moved));
    assert!(multihop(&then)
        .dispositions
        .iter()
        .flat_map(|section| &section.rows)
        .all(|row| row.admission != RecallTraceAdmission::Admitted
            || row.evidence != Some(TraceEvidenceId::Fact(amsterdam))));

    let now = recall(&mut client, query).await;
    let at = |memory: u128| order(&now).iter().position(|id| *id == memory);
    assert!(
        at(moved).expect("the move is recalled") < at(stated).expect("the old home is recalled"),
        "{:?}",
        order(&now)
    );
    server.stop().await;
}
