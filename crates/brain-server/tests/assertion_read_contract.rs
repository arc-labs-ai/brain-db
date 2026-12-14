#![cfg(target_os = "linux")]

mod support_derived;
mod support_exchange;
mod support_harness;

use std::path::Path;

use brain_core::nodes::assertion::{
    Assertion, AssertionParts, AssertionTime, EntityProvenance, FactText, FactType, Modality,
    Polarity, Predicate, SlotRole, SlotValue, Slots,
};
use brain_core::nodes::assertion_derivation::{
    AdmissionDisposition, AdmitReceiptRow, AdmitRows, AssertionId, AssertionSetRows,
    ComposeDisposition, ComposeReceiptRow, ComposeRows, DerivationGeneration, DerivationKey,
    DerivationReceipt, DetectFindings, SchemaGenerationId, StageState,
};
use brain_core::nodes::source_context::SourceContext;
use brain_core::nodes::statement::EvidenceSpan;
use brain_core::nodes::{
    EventContribution, EventId, EventIdentity, EventParticipant, EventRecord, EventRole,
    EventSourceKey, EventTime as RecordEventTime, EventTimes, UnresolvedEventTimeReason,
};
use brain_core::time::{
    Bound, CivilDateTime, EventTime, SourceTime, Span, TimeAnchor, TimeInterval, TimePoint,
    TimePrecision,
};
use brain_core::{
    EntityId, ExtractorId, MemoryId, PredicateId, Relation, RelationId, SessionId, SourceGroup,
    StatementId,
};
use brain_metadata::api_keys::bits;
use brain_metadata::relation::types::relation_type_lookup_by_qname_wtxn;
use brain_metadata::space_stats::statement_snapshot;
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::{
    event_postings, relation_create, DeclScope, EventLookup, EventPosting, EventPostingStart,
    EventPostingTime, EventProjection, GenerationKeyState, GenerationRootKeys, MetadataDb,
    RelationAttribution, RowScope, SpaceAssertionTable,
};
use brain_protocol::ops::assertion_read::PromotedEventTime;
use brain_protocol::ops::graph::GraphEdgeKindWire;
use brain_protocol::ops::memory::{
    MemoryListDirWire, MemoryListSortWire, MemoryListTimeAxisWire, RecallTraceAdmission,
    RecallTraceLane,
};
use brain_protocol::{
    EncodeRequest, EncodeResponse, EvidenceRefWire, GraphFetchRequest, MemoryInspectRequest,
    MemoryListRequest, RelationGetRequest, RelationListFromRequest, RelationListToRequest,
    RelationTraverseRequest, RelationView, RequestBody, ResponseBody, SchemaScope,
    SchemaUploadRequest, SpaceStatusRequest, StatementCreateRequest, StatementKindWire,
    StatementObjectWire, WaitMode,
};
use brain_server::config;
use brain_storage::wal::Lsn;
use redb::ReadableTable;
use support_derived::{
    active_records, namespace_paths, Client, PERSON, POLL_DEADLINE, POLL_INTERVAL,
};
use support_exchange::{exchange, hit, recall, request, SESSION, SPACE, SUBJECT};
use support_harness::Server;

const DISPATCHES: &str = "tenant_exchange:dispatches";
const COMMISSIONED: &str = "tenant_exchange:commissioned";
const SCHEMA: &str = r#"
namespace tenant_exchange
define relation_type dispatches {
    from: Person
    to: Person
    cardinality: many-to-many
}
define predicate dispatches {
    kind: Relation
    subject: Entity<Person>
    object: Entity<Person>
    relation: { relation_type: dispatches from_role: subject to_role: object }
}
define predicate commissioned {
    kind: Fact
    subject: Entity<Person>
    object: Entity<Person>
    fact_types: [Event]
}
"#;

async fn boot(path: &Path) -> (Server, Client) {
    support_harness::install_multi_namespace_bounds();
    support_exchange::boot(path).await
}

async fn install_schema(server: &Server, client: &mut Client) -> SchemaGenerationId {
    client.create_space(SPACE, SUBJECT).await;
    let grant = bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD;
    let token = server.mint_with_may_act(
        "svc",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | grant,
        vec![SPACE.namespace.into()],
    );
    let mut uploader = Client::connect_with_token(server, &token).await;
    let mut selector = SPACE.act_as(SUBJECT).expect("exact space");
    selector.grant = grant;
    let (_, answer) = uploader
        .call(RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: SCHEMA.into(),
            dry_run: false,
            act_as: Some(selector),
            scope: SchemaScope::Space,
        }))
        .await;
    let ResponseBody::SchemaUpload(upload) = answer else {
        panic!("SCHEMA_UPLOAD failed: {answer:?}");
    };
    assert!(upload.validation_errors.is_empty(), "{upload:?}");
    let (_, answer) = client
        .call(RequestBody::SpaceStatus(SpaceStatusRequest {
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::SpaceStatus(status) = answer else {
        panic!("SPACE_STATUS failed: {answer:?}");
    };
    status.schema_rederivation.schema_generation_id()
}

async fn encode(client: &mut Client, text: &str, said_at: Option<SourceTime>) -> EncodeResponse {
    let (_, answer) = client
        .call(RequestBody::Encode(EncodeRequest {
            text: text.into(),
            source_context: said_at.map(|time| {
                SourceContext::new(Some(time), None, None, None, None, Vec::new())
                    .expect("source time")
            }),
            session_id: SESSION,
            txn_id: None,
            act_as: SPACE.act_as(SUBJECT),
            wait: WaitMode::Ack,
            allow_duplicates: false,
        }))
        .await;
    let ResponseBody::Encode(encoded) = answer else {
        panic!("ENCODE failed: {answer:?}");
    };
    encoded
}

const AFFIRMED_ACTUAL: (Polarity, Modality) = (Polarity::Affirmed, Modality::Actual);
const AFFIRMED_HABITUAL: (Polarity, Modality) = (Polarity::Affirmed, Modality::Habitual);
const QUALIFIED_DISPATCHES: [((Polarity, Modality), &str); 6] = [
    (
        AFFIRMED_ACTUAL,
        "Orchid dispatches a relay on this occasion.",
    ),
    (
        AFFIRMED_HABITUAL,
        "Orchid dispatches to Tower on every shift.",
    ),
    (
        (Polarity::Denied, Modality::Actual),
        "Orchid did not dispatch to Station.",
    ),
    (
        (Polarity::Denied, Modality::Scheduled),
        "Orchid is scheduled to stop dispatching to Depot.",
    ),
    (
        (Polarity::Affirmed, Modality::Permitted),
        "Orchid may dispatch to Kit on written notice.",
    ),
    (
        (Polarity::Denied, Modality::Permitted),
        "Orchid may not dispatch to Kit during the first shift.",
    ),
];

struct QualifiedEdge {
    id: [u8; 16],
    source: u128,
    to: [u8; 16],
    qualifiers: (Polarity, Modality),
}

fn fixture_records(path: &Path) -> (brain_storage::SpaceIdentity, MetadataDb) {
    let (identity, records) = active_records(path, SPACE, None);
    (
        identity,
        MetadataDb::open(records).expect("stopped fixture generation"),
    )
}

fn fixture_payload_keys(
    path: &Path,
    identity: brain_storage::SpaceIdentity,
    subject: Option<brain_core::SubjectId>,
) -> impl brain_metadata::SubjectDataKeys {
    let paths = namespace_paths(path, SPACE.namespace, None);
    let config = config::KeystoreConfig {
        dir: Some(path.join("keystore")),
        replica_dir: Some(path.join("destruction-log")),
        signing_seed: None,
    };
    let custody = brain_server::shard::keys::open(&config, path, None).expect("fixture custody");
    let (_, mut keystore, ring) = custody
        .open_generation_custody_existing(&paths)
        .expect("generation custody")
        .into_parts();
    let root = GenerationRootKeys::new(identity, &mut keystore, &ring).expect("generation root");
    let GenerationKeyState::Live(key) = root.lookup_existing().expect("read generation root")
    else {
        panic!("fixture generation has no live root");
    };
    root.replay_payload_key(key.binding(), subject)
        .expect("fixture payload key")
}

fn seed_relations(
    path: &Path,
    from: [u8; 16],
    inputs: &[(u128, [u8; 16], (Polarity, Modality))],
) -> Vec<QualifiedEdge> {
    let (identity, db) = fixture_records(path);
    let txn = db.write_txn().expect("relation fixture transaction");
    let memories = txn.open_table(MEMORIES_TABLE).expect("fixture sources");
    let scope = RowScope::new(
        MemoryId::from_raw(inputs[0].0).namespace(),
        identity.space(),
    );
    let relation_type = relation_type_lookup_by_qname_wtxn(
        &txn,
        DeclScope::space(SPACE.namespace, SPACE.id()),
        "dispatches",
    )
    .expect("lookup relation type")
    .expect("active dispatch relation declaration");
    let mut edges = Vec::new();
    for &(source, to, qualifiers) in inputs {
        let memory = MemoryId::from_raw(source);
        let row = memories
            .get(memory.to_be_bytes())
            .unwrap()
            .expect("relation source")
            .value();
        let subject = row.subject().expect("fixture source subject");
        let keys = fixture_payload_keys(path, identity, Some(subject));
        let relation = Relation {
            polarity: qualifiers.0,
            modality: qualifiers.1,
            ..Relation::new_root(
                RelationId::from_bytes(*uuid::Uuid::now_v7().as_bytes()),
                relation_type.id,
                EntityId::from_bytes(from),
                EntityId::from_bytes(to),
                0.9,
                vec![memory],
                ExtractorId::from(0),
                row.created_at_unix_nanos,
                false,
            )
        };
        let id = relation_create(
            &txn,
            scope,
            &RelationAttribution::Subject {
                subject,
                keys: &keys,
            },
            SessionId(SESSION),
            &relation,
            row.created_at_unix_nanos,
        )
        .expect("publish qualified relation");
        edges.push(QualifiedEdge {
            id: id.to_bytes(),
            source,
            to,
            qualifiers,
        });
    }
    drop(memories);
    txn.commit().expect("commit qualified relations");
    edges
}

fn assert_relation(row: &RelationView, edge: &QualifiedEdge, from: [u8; 16]) {
    assert_eq!(row.relation_id, edge.id);
    assert_eq!(row.relation_type, DISPATCHES);
    assert_eq!((row.from_entity, row.to_entity), (from, edge.to));
    assert_eq!((row.polarity, row.modality), edge.qualifiers);
}

#[tokio::test]
async fn qualified_relations_are_readable_and_only_eligible_edges_vote() {
    let data = tempfile::tempdir().expect("isolated native storage");
    let (server, mut client) = boot(data.path()).await;
    install_schema(&server, &mut client).await;
    let from = client.create_entity(SPACE, SUBJECT, PERSON, "Orchid").await;
    let shared = client.create_entity(SPACE, SUBJECT, PERSON, "Kit").await;
    let mut inputs = Vec::new();
    for ((qualifiers, text), target) in QUALIFIED_DISPATCHES.into_iter().zip([
        Some("Relay"),
        Some("Tower"),
        Some("Station"),
        Some("Depot"),
        None,
        None,
    ]) {
        let to = match target {
            Some(name) => client.create_entity(SPACE, SUBJECT, PERSON, name).await,
            None => shared,
        };
        inputs.push((
            encode(&mut client, text, None).await.memory_id,
            to,
            qualifiers,
        ));
    }
    drop(client);
    server.stop().await;
    let edges = seed_relations(data.path(), from, &inputs);

    let (server, mut client) = boot(data.path()).await;
    for edge in &edges {
        let (_, answer) = client
            .call(RequestBody::RelationGet(RelationGetRequest {
                relation_id: edge.id,
                follow_supersession: false,
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        let ResponseBody::RelationGet(response) = answer else {
            panic!("RELATION_GET failed: {answer:?}");
        };
        assert_relation(&response.relation, edge, from);
    }
    for list in [
        RequestBody::RelationListFrom(RelationListFromRequest {
            from_entity: from,
            relation_type_filter: DISPATCHES.into(),
            time_range_start_unix_nanos: 0,
            time_range_end_unix_nanos: 0,
            include_superseded: false,
            include_tombstoned: false,
            limit: 20,
            cursor: Vec::new(),
            act_as: SPACE.act_as(SUBJECT),
        }),
        RequestBody::RelationListTo(RelationListToRequest {
            to_entity: shared,
            relation_type_filter: DISPATCHES.into(),
            time_range_start_unix_nanos: 0,
            time_range_end_unix_nanos: 0,
            include_superseded: false,
            include_tombstoned: false,
            limit: 20,
            cursor: Vec::new(),
            act_as: SPACE.act_as(SUBJECT),
        }),
    ] {
        let (rows, expected) = match client.call(list).await.1 {
            ResponseBody::RelationListFrom(response) => (response.items, edges.as_slice()),
            ResponseBody::RelationListTo(response) => (response.items, &edges[4..]),
            other => panic!("RELATION_LIST failed: {other:?}"),
        };
        assert_eq!(rows.len(), expected.len());
        for edge in expected {
            let row = rows
                .iter()
                .find(|row| row.relation_id == edge.id)
                .expect("qualified list row");
            assert_relation(row, edge, from);
        }
    }
    let (_, answer) = client
        .call(RequestBody::GraphFetch(GraphFetchRequest {
            limit: 20,
            cursor: Vec::new(),
            include_statements: false,
            include_memories: false,
            include_memory_edges: false,
            include_tombstoned: false,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::GraphFetch(graph) = answer else {
        panic!("GRAPH_FETCH failed: {answer:?}");
    };
    assert!(graph.next_cursor.is_empty());
    let exported: Vec<_> = graph
        .edges
        .iter()
        .filter(|edge| {
            edge.kind == GraphEdgeKindWire::Relation as u8
                && edge.from_id == from
                && edge.label == DISPATCHES
        })
        .map(|edge| (edge.to_id, edge.polarity, edge.modality))
        .collect();
    assert_eq!(exported.len(), edges.len());
    for edge in &edges {
        assert!(exported.contains(&(edge.to, Some(edge.qualifiers.0), Some(edge.qualifiers.1))));
    }

    let (_, answer) = client
        .call(RequestBody::RelationTraverse(RelationTraverseRequest {
            start_entity: from,
            relation_types: vec![DISPATCHES.into()],
            direction: 0,
            max_depth: 1,
            max_nodes: 20,
            time_at_unix_nanos: 0,
            include_superseded: false,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::RelationTraverse(traversal) = answer else {
        panic!("RELATION_TRAVERSE failed: {answer:?}");
    };
    let eligible = &edges[..2];
    let steps: Vec<_> = traversal
        .paths
        .iter()
        .flat_map(|path| &path.steps)
        .collect();
    assert_eq!(steps.len(), eligible.len());
    for edge in eligible {
        let step = steps
            .iter()
            .find(|step| step.relation_id == edge.id)
            .expect("eligible traversal step");
        assert_eq!((step.from, step.to), (from, edge.to));
        assert_eq!((step.polarity, step.modality), edge.qualifiers);
    }

    let mut query = request("dispatches roster", 20);
    query.subject_name = "Orchid".into();
    query.include_graph = true;
    query.trace = true;
    let (_, answer) = client.call(RequestBody::Recall(query)).await;
    let ResponseBody::Recall(response) = answer else {
        panic!("RECALL failed: {answer:?}");
    };
    let diagnostics = response
        .trace
        .as_ref()
        .expect("recall trace")
        .diagnostics
        .multihop
        .as_ref()
        .expect("planner trace")
        .dispositions
        .as_ref()
        .expect("vote dispositions");
    let mut votes: Vec<_> = diagnostics
        .rows
        .iter()
        .filter(|row| {
            row.lane == RecallTraceLane::ReverseIndex
                && row.admission == RecallTraceAdmission::Admitted
        })
        .map(|row| row.source_memory_id.expect("admitted source"))
        .collect();
    votes.sort_unstable();
    let mut expected: Vec<_> = eligible.iter().map(|edge| edge.source).collect();
    expected.sort_unstable();
    assert_eq!(votes, expected);
    drop(client);
    server.stop().await;
}

#[tokio::test]
async fn civil_and_absent_said_at_survive_hit_exchange_and_list() {
    let data = tempfile::tempdir().expect("isolated native storage");
    let (server, mut client) = boot(data.path()).await;
    client.create_space(SPACE, SUBJECT).await;
    let civil = SourceTime::Civil {
        dt: CivilDateTime::new(2022, 11, 11, 0, 6, 0, 0).expect("D29:6 clock"),
        precision: TimePrecision::Minute,
    };
    let first = encode(
        &mut client,
        "I took my turtles to the beach in Tampa yesterday!",
        Some(civil),
    )
    .await
    .memory_id;
    let second = encode(&mut client, "The reply has no source clock.", None)
        .await
        .memory_id;
    for (cue, source, said_at) in [
        ("turtles Tampa", first, Some(civil)),
        ("reply source clock", second, None),
    ] {
        let hits = recall(&mut client, request(cue, 5)).await;
        let row = hit(&hits, source);
        assert_eq!(row.said_at, said_at);
        assert!(row.event_time.is_none());
        exchange(row, &[first, second]);
        assert_eq!(row.exchange[0].said_at, Some(civil));
        assert_eq!(row.exchange[1].said_at, None);
        assert!(row
            .exchange
            .iter()
            .all(|member| member.event_time.is_none()));
    }

    let (_, answer) = client
        .call(RequestBody::MemoryList(MemoryListRequest {
            sort: MemoryListSortWire::Created,
            dir: MemoryListDirWire::Asc,
            limit: 10,
            cursor: Vec::new(),
            kinds: Vec::new(),
            include_tombstoned: false,
            time_axis: MemoryListTimeAxisWire::Created,
            from_unix_nanos: 0,
            to_unix_nanos: 0,
            salience_min: 0.0,
            salience_max: 1.0,
            text_contains: String::new(),
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::MemoryList(list) = answer else {
        panic!("MEMORY_LIST failed: {answer:?}");
    };
    assert_eq!(
        list.items
            .iter()
            .map(|item| (item.memory_id, item.said_at))
            .collect::<Vec<_>>(),
        [(first, Some(civil)), (second, None)]
    );
    drop(client);
    server.stop().await;
}

const EVENT_TURN: &str =
    "Áda commissioned Raven at 10:00; Áda commissioned Heron about an hour later.";
const EVENT_CUE: &str = "commissioned";
const EARLY: u64 = 1_711_965_600_000_000_000;
const HOUR: u64 = 3_600_000_000_000;
const MINUTE: u64 = 60_000_000_000;
const LATE: u64 = EARLY + HOUR;
const EVENT_QUOTES: [&str; 2] = ["10:00", "about an hour later"];
const EVENT_OBJECTS: [&str; 2] = ["Raven", "Heron"];

fn quoted_span(text: &str, quote: &str) -> Span {
    let start = text.find(quote).expect("quoted fixture text");
    Span::new(
        start.try_into().unwrap(),
        (start + quote.len()).try_into().unwrap(),
    )
    .expect("checked byte range")
}

fn interval(from: u64, to: u64) -> TimeInterval {
    TimeInterval::new(
        Bound::Closed(TimePoint::Instant(i128::from(from))),
        Bound::Closed(TimePoint::Instant(i128::from(to))),
    )
    .expect("instant interval")
}

async fn event_fact(
    client: &mut Client,
    source: u128,
    actor: [u8; 16],
    object: [u8; 16],
) -> [u8; 16] {
    let (_, answer) = client
        .call(RequestBody::StatementCreate(StatementCreateRequest {
            kind: StatementKindWire::Fact,
            subject: actor,
            predicate: COMMISSIONED.into(),
            object: StatementObjectWire::EntityRef(object),
            confidence: 0.9,
            evidence: EvidenceRefWire::Inline(vec![source.to_be_bytes()]),
            extractor_id: 0,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            event_at_unix_nanos: 0,
            schema_version: 0,
            session_id: SESSION,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::StatementCreate(fact) = answer else {
        panic!("STATEMENT_CREATE failed: {answer:?}");
    };
    fact.statement_id
}

fn seed_event_assertions(
    path: &Path,
    source: &EncodeResponse,
    actor: EntityId,
    facts: [[u8; 16]; 2],
    objects: [EntityId; 2],
    schema: SchemaGenerationId,
) -> [AssertionId; 2] {
    let (identity, db) = fixture_records(path);
    let read = db.read_txn().expect("event fixture snapshot");
    let memory = MemoryId::from_raw(source.memory_id);
    let source_row = read
        .open_table(MEMORIES_TABLE)
        .unwrap()
        .get(memory.to_be_bytes())
        .unwrap()
        .expect("event source")
        .value();
    let scope = RowScope::new(memory.namespace(), identity.space());
    let key = DerivationKey::new(memory, DerivationGeneration::new(7).unwrap()).unwrap();
    let ordinals = [0, 1];
    let ids = ordinals.map(|ordinal| key.assertion_id(ordinal));
    let cited = EvidenceSpan::whole(memory, EVENT_TURN).expect("native fact citation");
    let evidence = Span::new(cited.start(), cited.end()).unwrap();
    let rows = statement_snapshot(&read).expect("event fact rows");
    let txn = db.write_txn().expect("event fixture transaction");
    let predicates = facts.map(|id| {
        rows.get(id)
            .unwrap()
            .expect("event fact")
            .value()
            .predicate_id
    });
    let times = [
        EventTime::Resolved {
            interval: interval(EARLY, EARLY + MINUTE),
            precision: TimePrecision::Minute,
            approximate: false,
            quote: quoted_span(EVENT_TURN, EVENT_QUOTES[0]),
            anchor: TimeAnchor::Absolute,
        },
        EventTime::Resolved {
            interval: interval(LATE, LATE + HOUR),
            precision: TimePrecision::Hour,
            approximate: true,
            quote: quoted_span(EVENT_TURN, EVENT_QUOTES[1]),
            anchor: TimeAnchor::RelativeTo(0),
        },
    ];
    let assertions = ordinals
        .into_iter()
        .zip(times)
        .zip(predicates)
        .zip(objects.into_iter().zip(EVENT_OBJECTS))
        .map(|(((ordinal, time), predicate), (object, name))| {
            let entity = |id, surface| SlotValue::Entity {
                id,
                provenance: EntityProvenance::Span(quoted_span(EVENT_TURN, surface)),
            };
            let slots = Slots::new(
                vec![
                    (SlotRole::new(0), entity(actor, "Áda")),
                    (SlotRole::new(1), entity(object, name)),
                ],
                Vec::new(),
            )
            .expect("commissioning roles");
            Assertion::new(
                AssertionParts {
                    memory_id: memory,
                    local_id: ordinal,
                    fact_text: FactText::new(vec![evidence]).unwrap(),
                    reporter: None,
                    predicate: Predicate::Declared(PredicateId::from(predicate)),
                    fact_type: FactType::Event,
                    slots,
                    polarity: Polarity::Affirmed,
                    modality: Modality::Actual,
                    time: AssertionTime::new(time, None).unwrap(),
                },
                EVENT_TURN,
            )
            .expect("valid cited assertion")
        })
        .collect();
    let receipt = DerivationReceipt::new(
        StageState::Completed(DetectFindings::new(Vec::new()).unwrap()),
        StageState::Completed(
            ComposeRows::new(
                Vec::new(),
                Vec::new(),
                ordinals
                    .into_iter()
                    .map(|ordinal| ComposeReceiptRow {
                        ordinal,
                        outcome: ComposeDisposition::Decoded,
                    })
                    .collect(),
            )
            .unwrap(),
        ),
        StageState::Completed(
            AdmitRows::new(
                ids.into_iter()
                    .map(|id| AdmitReceiptRow {
                        ordinal: id.ordinal(),
                        disposition: AdmissionDisposition::Admitted(id),
                    })
                    .collect(),
                Vec::new(),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    let set = AssertionSetRows::new(key, source.lsn, schema, assertions, receipt).unwrap();
    for (assertion, fact) in set.rows().zip(facts) {
        let source_key =
            EventSourceKey::new(cited, key.generation().get(), assertion.id().ordinal());
        let Predicate::Declared(predicate) = *assertion.assertion().predicate() else {
            panic!("fixture event predicate must be declared");
        };
        let event = EventRecord::new(
            EventIdentity::Canonical(EventId::from_source(identity.generation(), source_key)),
            None,
            predicate,
            EventTimes::new(
                RecordEventTime::Unresolved {
                    reason: UnresolvedEventTimeReason::Absent,
                },
                None,
                source_row.created_at_unix_nanos,
            ),
            vec![EventParticipant::new(actor, EventRole::Actor)],
            vec![EventContribution::new(
                source_key,
                SourceGroup::from_group_id(1),
                StatementId::from_bytes(fact),
            )],
        )
        .expect("event fixture");
        EventPosting::publish_assertion(&txn, scope, &event, assertion)
            .expect("publish assertion posting");
    }
    let keys = fixture_payload_keys(path, identity, source_row.subject());
    SpaceAssertionTable::for_generation(identity, scope.namespace(), &keys)
        .put(&txn, &set, source_row.subject(), Lsn(source.lsn))
        .expect("store inspectable assertion set");
    txn.commit().expect("commit assertion fixture");

    let read = db.read_txn().expect("persisted posting snapshot");
    let page = event_postings(
        &read,
        &EventLookup::Source(memory),
        EventProjection::Event,
        None,
        EventPostingStart::First,
        8,
    )
    .expect("source event postings");
    assert_eq!(page.postings.len(), 2);
    for (id, expected) in ids.into_iter().zip(times) {
        let packed = page
            .postings
            .iter()
            .filter_map(EventPosting::assertion_time)
            .find(|packed| packed.assertion_id(memory).unwrap() == id)
            .expect("posting for assertion");
        assert_eq!(packed.as_bytes().len(), 56);
        assert_eq!(packed.event_time().unwrap(), Some(expected));
    }
    ids
}

#[test]
fn packed_time_keeps_open_bounds_and_civil_precision() {
    let memory = MemoryId::pack(1, 1, 1);
    let id = DerivationKey::new(memory, DerivationGeneration::new(7).unwrap())
        .unwrap()
        .assertion_id(3);
    let civil = TimePoint::Civil(CivilDateTime::new(2022, 11, 11, 0, 6, 13, 27).unwrap());
    let instant = TimePoint::Instant(-750_000_003);
    for (start, end, anchor) in [
        (
            Bound::Closed(civil),
            Bound::Open,
            TimeAnchor::AfterAssertion(2),
        ),
        (
            Bound::Open,
            Bound::Closed(instant),
            TimeAnchor::BetweenAssertions { start: 1, end: 2 },
        ),
    ] {
        let time = EventTime::Resolved {
            interval: TimeInterval::new(start, end).unwrap(),
            precision: TimePrecision::Nanos,
            approximate: true,
            quote: Span::new(3, 12).unwrap(),
            anchor,
        };
        let packed = EventPostingTime::new(id, time).expect("packed fixture time");
        assert_eq!(packed.as_bytes().len(), 56);
        let decoded =
            EventPostingTime::from_bytes(*packed.as_bytes()).expect("decode compact time");
        assert_eq!(decoded.assertion_id(memory).unwrap(), id);
        assert_eq!(decoded.event_time().unwrap(), Some(time));
    }
    let absent = EventPostingTime::new(id, EventTime::ObservedAt).expect("packed observation");
    assert_eq!(
        EventPostingTime::from_bytes(*absent.as_bytes())
            .unwrap()
            .event_time()
            .unwrap(),
        None
    );
}

#[tokio::test]
async fn event_constrained_recall_promotes_the_matching_assertion_in_hit_and_exchange() {
    let data = tempfile::tempdir().expect("isolated native storage");
    let (server, mut client) = boot(data.path()).await;
    let schema = install_schema(&server, &mut client).await;
    let actor = client.create_entity(SPACE, SUBJECT, PERSON, "Áda").await;
    let raven = client
        .create_entity(SPACE, SUBJECT, PERSON, EVENT_OBJECTS[0])
        .await;
    let heron = client
        .create_entity(SPACE, SUBJECT, PERSON, EVENT_OBJECTS[1])
        .await;
    let said_at = SourceTime::Instant {
        nanos: i128::from(LATE + 2 * HOUR),
        precision: TimePrecision::Minute,
        zone: None,
    };
    let source = encode(&mut client, EVENT_TURN, Some(said_at)).await;
    let neighbour = encode(&mut client, "The relay report is filed.", None)
        .await
        .memory_id;
    let early = event_fact(&mut client, source.memory_id, actor, raven).await;
    let late = event_fact(&mut client, source.memory_id, actor, heron).await;
    drop(client);
    server.stop().await;
    let ids = seed_event_assertions(
        data.path(),
        &source,
        EntityId::from_bytes(actor),
        [early, late],
        [raven, heron].map(EntityId::from_bytes),
        schema,
    );

    let (server, mut client) = boot(data.path()).await;
    let (_, answer) = client
        .call(RequestBody::MemoryInspect(MemoryInspectRequest {
            memory_id: source.memory_id,
            act_as: SPACE.act_as(SUBJECT),
            trace: true,
        }))
        .await;
    let ResponseBody::MemoryInspect(inspected) = answer else {
        panic!("MEMORY_INSPECT failed: {answer:?}");
    };
    assert_eq!(inspected.text, EVENT_TURN);
    let inspection = inspected.assertion_inspect.expect("traced assertion set");
    assert_eq!(
        inspection
            .assertions()
            .iter()
            .map(|row| row.assertion_id)
            .collect::<Vec<_>>(),
        ids
    );
    let winning_assertion = &inspection.assertions()[1];
    let quote_span = quoted_span(EVENT_TURN, EVENT_QUOTES[1]);
    assert_eq!(
        *winning_assertion.time.event_time(),
        EventTime::Resolved {
            interval: interval(LATE, LATE + HOUR),
            precision: TimePrecision::Hour,
            approximate: true,
            quote: quote_span,
            anchor: TimeAnchor::RelativeTo(0),
        }
    );

    let query = brain_protocol::RecallRequest {
        age_bound_unix_nanos: Some(EARLY + MINUTE),
        ..request(EVENT_CUE, 5)
    };
    let hits = tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let hits = recall(&mut client, query.clone()).await;
            if !hits.is_empty() {
                break hits;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("promoted event after lexical publication");
    assert_eq!(hits.len(), 1);
    let row = hit(&hits, source.memory_id);
    assert_eq!(row.said_at, Some(said_at));
    exchange(row, &[source.memory_id, neighbour]);
    let event = row.event_time.as_ref().expect("selected event");
    assert_eq!(event.assertion_id, winning_assertion.assertion_id);
    assert_eq!(event.interval, interval(LATE, LATE + HOUR));
    assert_eq!(event.precision, TimePrecision::Hour);
    assert!(event.approximate);
    assert_eq!(event.quote_span(), quote_span);
    assert_eq!(event.quote(), Some(EVENT_QUOTES[1]));
    assert_eq!(event.anchor, TimeAnchor::RelativeTo(0));
    assert_eq!(row.exchange[0].event_time.as_ref(), Some(event));
    assert_eq!(row.exchange[0].said_at, Some(said_at));
    assert_eq!(row.exchange[1].said_at, None);
    assert!(row.exchange[1].event_time.is_none());

    let hidden = recall(
        &mut client,
        brain_protocol::RecallRequest {
            include_text: false,
            ..query.clone()
        },
    )
    .await;
    let row = hit(&hidden, source.memory_id);
    let hidden_event = row.event_time.as_ref().expect("event with text hidden");
    assert_eq!(
        hidden_event,
        &PromotedEventTime::new(
            event.assertion_id,
            event.interval,
            event.precision,
            event.approximate,
            quote_span,
            event.anchor,
            None,
        )
        .expect("redacted event keeps its provenance")
    );
    assert_eq!(row.exchange[0].event_time.as_ref(), Some(hidden_event));

    assert!(recall(
        &mut client,
        brain_protocol::RecallRequest {
            age_bound_unix_nanos: Some(LATE + HOUR),
            ..query
        }
    )
    .await
    .is_empty());
    drop(client);
    server.stop().await;
}
