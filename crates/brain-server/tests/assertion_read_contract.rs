#![cfg(target_os = "linux")]

mod support_derived;
mod support_exchange;
mod support_harness;

use std::path::Path;

use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnostic, AdmissionDiagnosticKind, AdmissionDisposition, AdmitReceiptRow, AdmitRows,
    AssertionId, AssertionSetRows, ComposeDisposition, ComposeReceiptRow, ComposeRows,
    DerivationGeneration, DerivationKey, DerivationReceipt, DetectFindings, DetectedSpan,
    DetectionLabelId, DowngradeReason, SchemaGenerationId, SlotDowngrade, SpanId, StageState,
    MAX_RECEIPT_LISTED_ROWS,
};
use brain_core::nodes::relation::RelationQualification;
use brain_core::nodes::statement::EvidenceSpan;
use brain_core::nodes::{
    AnchorRelation, Assertion, AssertionKind, AssertionParts, AssertionPredicate, AssertionTime,
    AssertionTimeBound, AssertionTimeBounds, Circumstance, Citation, CitedValue, CreatedAt,
    Fallback, Modality as AssertionModality, Polarity as AssertionPolarity, PredicateResolution,
    Recurrence, Role, SourceContext, SourceContextParts, StructuralSlot, TimeAnchor, Value, Zone,
};
use brain_core::nodes::{
    EventContribution, EventId, EventIdentity, EventParticipant, EventRecord, EventRole,
    EventSourceKey, EventTime as RecordEventTime, EventTimes, UnresolvedEventTimeReason,
};
use brain_core::time::{CivilDateTime, Span, TimePoint, TimePrecision};
use brain_core::{
    EntityId, ExtractorId, MemoryId, PredicateId, Relation, RelationId, SessionId, SourceGroup,
    StatementId,
};
use brain_metadata::api_keys::bits;
use brain_metadata::relation::types::relation_type_lookup_by_qname_wtxn;
use brain_metadata::space_stats::statement_snapshot;
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::tables::relation::{RelationVersion, RELATION_METADATA_TABLE};
use brain_metadata::{
    event_postings, relation_create, DeclScope, EventLookup, EventPosting, EventPostingStart,
    EventPostingTime, EventProjection, GenerationKeyState, GenerationRootKeys, MetadataDb,
    RecordStamp, RelationAttribution, RowScope, SpaceAssertionTable, VersionRead, VersionWriter,
};
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::ops::assertion_read::{
    AdmitReceiptView, AssertionInspectView, AssertionValueView, ComposeReceiptView, CreatedAtView,
    DetectReceiptView, InspectCursor, InspectCursors, InspectPage, ASSERTION_INSPECT_MAX_ROWS,
};
use brain_protocol::ops::graph::GraphEdgeKindWire;
use brain_protocol::ops::memory::{
    MemoryListDirWire, MemoryListSortWire, RecallTraceAdmission, RecallTraceLane, TraceEvidenceId,
};
use brain_protocol::{
    EncodeRequest, EncodeResponse, EntityTypeListRequest, ErrorCodeWire, EvidenceRefWire, Frame,
    GraphFetchRequest, MemoryInspectRequest, MemoryListRequest, Opcode, RelationGetRequest,
    RelationListFromRequest, RelationListToRequest, RelationTraverseRequest, RelationView,
    RequestBody, ResponseBody, SchemaScope, SchemaUploadRequest, SpaceStatusRequest,
    StatementCreateRequest, StatementKindWire, StatementObjectWire, WaitMode,
};
use brain_server::config;
use brain_storage::wal::Lsn;
use ciborium::value::Value as Cbor;
use redb::ReadableTable;
use support_derived::{
    active_records, namespace_paths, read_one_frame, Client, Space, FLAG_EOS, POLL_DEADLINE,
    POLL_INTERVAL,
};
use support_exchange::{exchange, hit, recall, request, SESSION, SPACE, SUBJECT};
use support_harness::Server;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;

const DISPATCHES: &str = "tenant_exchange:dispatches";
const COMMISSIONED: &str = "tenant_exchange:commissioned";
const SCHEMA: &str = r#"
namespace tenant_exchange
define entity_type Person {}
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

async fn install_schema(server: &Server, client: &mut Client) -> (SchemaGenerationId, u32) {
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
    let (_, types) = client
        .call(RequestBody::EntityTypeList(EntityTypeListRequest {
            limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
            cursor: Vec::new(),
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::EntityTypeList(types) = types else {
        panic!("ENTITY_TYPE_LIST failed: {types:?}");
    };
    let person_type = types
        .items
        .iter()
        .find(|item| item.type_qname == "tenant_exchange:Person")
        .expect("declared person type")
        .entity_type_id;
    (
        status.schema_rederivation.schema_generation_id(),
        person_type,
    )
}

async fn encode(client: &mut Client, text: &str, created_at: Option<&CreatedAt>) -> EncodeResponse {
    let (_, answer) = client
        .call(RequestBody::Encode(EncodeRequest {
            text: text.into(),
            source_context: created_at.map(|time| {
                let context = SourceContext::new(
                    SourceContextParts {
                        created_at: Some(time.clone()),
                        creator: None,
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
                .expect("source time");
                (&context).into()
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

const POSITIVE_ACTUAL: RelationQualification = RelationQualification {
    polarity: AssertionPolarity::Positive,
    modality: AssertionModality::Actual,
    recurrence: Recurrence::Single,
};
const QUALIFIED_DISPATCHES: [(RelationQualification, &str); 6] = [
    (
        POSITIVE_ACTUAL,
        "Orchid dispatches a relay on this occasion.",
    ),
    (
        RelationQualification {
            recurrence: Recurrence::Recurring,
            ..POSITIVE_ACTUAL
        },
        "Orchid dispatches to Tower on every shift.",
    ),
    (
        RelationQualification {
            polarity: AssertionPolarity::Negative,
            ..POSITIVE_ACTUAL
        },
        "Orchid did not dispatch to Station.",
    ),
    (
        RelationQualification {
            polarity: AssertionPolarity::Negative,
            modality: AssertionModality::Scheduled,
            ..POSITIVE_ACTUAL
        },
        "Orchid is scheduled to stop dispatching to Depot.",
    ),
    (
        RelationQualification {
            modality: AssertionModality::Permitted,
            ..POSITIVE_ACTUAL
        },
        "Orchid may dispatch to Kit on written notice.",
    ),
    (
        RelationQualification {
            polarity: AssertionPolarity::Negative,
            modality: AssertionModality::Permitted,
            ..POSITIVE_ACTUAL
        },
        "Orchid may not dispatch to Kit during the first shift.",
    ),
];

struct QualifiedEdge {
    id: [u8; 16],
    source: u128,
    to: [u8; 16],
    qualifiers: RelationQualification,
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
    inputs: &[(u128, [u8; 16], RelationQualification)],
) -> Vec<QualifiedEdge> {
    let (identity, db) = fixture_records(path);
    let scope = RowScope::new(
        MemoryId::from_raw(inputs[0].0).namespace(),
        identity.space(),
    );
    let record = {
        let read = db.read_txn().expect("read fixture publication");
        let current = VersionRead::open(&read, scope, None)
            .expect("open fixture versions")
            .record()
            .expect("encoded sources are published");
        let (lsn, ordinal) = current.wal_order();
        let ordinal = ordinal.checked_add(1).expect("fixture member ordinal");
        RecordStamp::new(current.recorded_at(), lsn, ordinal)
    };
    let txn = db.write_txn().expect("relation fixture transaction");
    let memories = txn.open_table(MEMORIES_TABLE).expect("fixture sources");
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
        let relation = Relation::new_root(
            RelationId::from_bytes(*uuid::Uuid::now_v7().as_bytes()),
            relation_type.id,
            EntityId::from_bytes(from),
            EntityId::from_bytes(to),
            0.9,
            vec![memory],
            ExtractorId::from(0),
            row.ingested_at,
            false,
        )
        .with_assertion_qualification(qualifiers)
        .expect("a dispatch is stated, not asked");
        let id = relation_create(
            &txn,
            scope,
            &RelationAttribution::Subject {
                subject,
                keys: &keys,
            },
            SessionId(SESSION),
            &relation,
            row.ingested_at,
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
    {
        let rows = txn
            .open_table(RELATION_METADATA_TABLE)
            .expect("fixture relations");
        let mut versions = VersionWriter::open(&txn, scope).expect("write fixture versions");
        for edge in &edges {
            let row = rows.get(edge.id).unwrap().expect("stored relation").value();
            RelationVersion::publish(&mut versions, record, RelationId::from_bytes(edge.id), row)
                .expect("publish retained relation");
        }
    }
    txn.commit().expect("commit qualified relations");
    edges
}

fn assert_relation(row: &RelationView, edge: &QualifiedEdge, from: [u8; 16]) {
    assert_eq!(row.identity.relation_id, edge.id);
    assert_eq!(row.identity.relation_type, DISPATCHES);
    assert_eq!((row.from_entity, row.to_entity), (from, edge.to));
    assert_eq!(row.polarity, edge.qualifiers.polarity);
    assert_eq!(row.modality, edge.qualifiers.modality);
    assert_eq!(row.recurrence, edge.qualifiers.recurrence);
}

#[tokio::test]
async fn qualified_relations_are_readable_and_only_eligible_edges_vote() {
    let data = tempfile::tempdir().expect("isolated native storage");
    let (server, mut client) = boot(data.path()).await;
    let (_, person_type) = install_schema(&server, &mut client).await;
    let from = client
        .create_entity(SPACE, SUBJECT, person_type, "Orchid")
        .await;
    let shared = client
        .create_entity(SPACE, SUBJECT, person_type, "Kit")
        .await;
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
            Some(name) => {
                client
                    .create_entity(SPACE, SUBJECT, person_type, name)
                    .await
            }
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
            label_filter: String::new(),
            validity: brain_protocol::ValidityFilterWire::Any,
            include_superseded: false,
            include_tombstoned: false,
            limit: 20,
            cursor: Vec::new(),
            act_as: SPACE.act_as(SUBJECT),
        }),
        RequestBody::RelationListTo(RelationListToRequest {
            to_entity: shared,
            relation_type_filter: DISPATCHES.into(),
            label_filter: String::new(),
            validity: brain_protocol::ValidityFilterWire::Any,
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
                .find(|row| row.identity.relation_id == edge.id)
                .expect("qualified list row");
            assert_relation(row, edge, from);
        }
    }
    let (_, answer) = client
        .call(RequestBody::GraphFetch(GraphFetchRequest {
            limit: 500,
            cursor: Vec::new(),
            include_statements: false,
            include_memories: false,
            include_memory_edges: false,
            include_tombstoned: false,
            validity: brain_protocol::ValidityFilterWire::Any,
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
        .map(|edge| (edge.to_id, edge.polarity, edge.modality, edge.recurrence))
        .collect();
    assert_eq!(exported.len(), edges.len());
    for edge in &edges {
        assert!(exported.contains(&(
            edge.to,
            Some(edge.qualifiers.polarity),
            Some(edge.qualifiers.modality),
            Some(edge.qualifiers.recurrence),
        )));
    }

    let (_, answer) = client
        .call(RequestBody::RelationTraverse(RelationTraverseRequest {
            start_entity: from,
            relation_types: vec![DISPATCHES.into()],
            direction: 0,
            max_depth: 1,
            max_nodes: 20,
            labels: Vec::new(),
            validity: brain_protocol::ValidityFilterWire::Any,
            include_superseded: false,
            include_qualified: false,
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
            .find(|step| step.identity.relation_id == edge.id)
            .expect("eligible traversal step");
        assert_eq!((step.from, step.to), (from, edge.to));
        assert_eq!(step.polarity, edge.qualifiers.polarity);
        assert_eq!(step.modality, edge.qualifiers.modality);
        assert_eq!(step.recurrence, edge.qualifiers.recurrence);
    }

    // A cue's relation binds where a stored claim joins it to a bound
    // operand: one claim holds Orchid under the relation, cited by a memory
    // no seeded edge cites.
    let courier = client
        .create_entity(SPACE, SUBJECT, person_type, "Courier")
        .await;
    let claim_source = encode(&mut client, "Orchid dispatches Courier at dawn.", None)
        .await
        .memory_id;
    let (_, answer) = client
        .call(RequestBody::StatementCreate(StatementCreateRequest {
            kind: StatementKindWire::Relation,
            subject: from,
            predicate: DISPATCHES.into(),
            object: StatementObjectWire::EntityRef(courier),
            confidence: 0.9,
            evidence: EvidenceRefWire::Inline(vec![claim_source.to_be_bytes()]),
            extractor_id: 0,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            event_at_unix_nanos: 0,
            schema_version: 0,
            session_id: SESSION,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    assert!(
        matches!(answer, ResponseBody::StatementCreate(_)),
        "STATEMENT_CREATE failed: {answer:?}"
    );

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
    // An edge's vote names its source memory as evidence; a claim's names
    // the claim.
    let mut votes: Vec<_> = diagnostics
        .rows
        .iter()
        .filter(|row| {
            row.lane == RecallTraceLane::ReverseIndex
                && row.admission == RecallTraceAdmission::Admitted
                && matches!(row.evidence, Some(TraceEvidenceId::Memory(_)))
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
async fn civil_and_absent_created_at_survive_hit_exchange_and_list() {
    let data = tempfile::tempdir().expect("isolated native storage");
    let (server, mut client) = boot(data.path()).await;
    client.create_space(SPACE, SUBJECT).await;
    let civil = CreatedAt::new(
        TimePoint::Civil(CivilDateTime::new(2022, 11, 11, 0, 6, 0, 0).unwrap()),
        TimePrecision::Minute,
        None,
    )
    .unwrap();
    let first = encode(
        &mut client,
        "I took my ferrets to the dunes in Velsa yesterday!",
        Some(&civil),
    )
    .await
    .memory_id;
    let second = encode(&mut client, "The reply has no source clock.", None)
        .await
        .memory_id;
    let mut ingestion = Vec::new();
    for (cue, source, created_at, member_index) in [
        ("ferrets Velsa", first, Some(&civil), 0),
        ("reply source clock", second, None, 1),
    ] {
        let hits = recall(&mut client, request(cue, 5)).await;
        let row = hit(&hits, source);
        assert_eq!(row.created_at, created_at.map(CreatedAtView::from));
        assert!(row.promoted_assertion.is_none());
        exchange(row, &[first, second]);
        assert_eq!(row.exchange[0].created_at, Some((&civil).into()));
        assert_eq!(row.exchange[1].created_at, None);
        assert!(row.ingested_at > 0);
        assert_eq!(row.exchange[member_index].ingested_at, row.ingested_at);
        ingestion.push(row.ingested_at);
        assert!(row
            .exchange
            .iter()
            .all(|member| member.promoted_assertion.is_none()));
    }

    let (_, answer) = client
        .call(RequestBody::MemoryList(MemoryListRequest {
            sort: MemoryListSortWire::Created,
            dir: MemoryListDirWire::Asc,
            limit: 10,
            cursor: Vec::new(),
            kinds: Vec::new(),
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
        }))
        .await;
    let ResponseBody::MemoryList(list) = answer else {
        panic!("MEMORY_LIST failed: {answer:?}");
    };
    assert_eq!(
        list.items
            .iter()
            .map(|item| (item.memory_id, item.created_at.clone(), item.ingested_at))
            .collect::<Vec<_>>(),
        [
            (first, Some((&civil).into()), ingestion[0]),
            (second, None, ingestion[1])
        ]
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

fn interval(start: u64, end: u64) -> AssertionTimeBounds {
    AssertionTimeBounds::new(
        AssertionTimeBound::Known(TimePoint::Instant(i128::from(start))),
        AssertionTimeBound::Known(TimePoint::Instant(i128::from(end))),
    )
    .unwrap()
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
    let ordinals = [1, 2];
    let ids = ordinals.map(|ordinal| key.assertion_id(ordinal));
    let cited = EvidenceSpan::whole(memory, EVENT_TURN).expect("native fact citation");
    let evidence = Span::new(cited.start(), cited.end()).unwrap();
    let rows = statement_snapshot(&read).expect("event fact rows");
    let txn = db.statement_write_txn().expect("event fixture transaction");
    let predicates = facts.map(|id| {
        rows.get(id)
            .unwrap()
            .expect("event fact")
            .value()
            .predicate_id
    });
    let times = [interval(EARLY, EARLY + MINUTE), interval(LATE, LATE + HOUR)];
    let assertions = ordinals
        .into_iter()
        .zip(predicates)
        .zip(objects.into_iter().zip(EVENT_OBJECTS))
        .map(|((ordinal, predicate), (object, name))| {
            let entity = |id, surface: &str| CitedValue {
                value: Value::Entity {
                    id,
                    text: Some(surface.into()),
                    open_type: None,
                },
                citation: Citation::Span(quoted_span(EVENT_TURN, surface)),
                schema_role: None,
                reference: None,
            };
            let index = ordinal as usize - 1;
            let quote = EVENT_QUOTES[index];
            let anchor =
                (index == 1).then(|| TimeAnchor::new(ids[0], AnchorRelation::After, None).unwrap());
            let time = AssertionTime::new(
                Some(quote.into()),
                Some(quoted_span(EVENT_TURN, quote)),
                None,
                [TimePrecision::Minute, TimePrecision::Hour][index],
                Zone::Floating,
                index == 1,
                anchor,
            )
            .unwrap();
            Assertion::new(
                AssertionParts {
                    id: ordinal,
                    text: format!("Áda commissioned {name}.").into(),
                    span: evidence,
                    predicate: Some(
                        AssertionPredicate::new(
                            "commission".into(),
                            "put into service".into(),
                            None,
                            None,
                            "en".into(),
                            if index == 0 {
                                PredicateResolution::Open
                            } else {
                                PredicateResolution::Declared(PredicateId::from(predicate))
                            },
                            EVENT_TURN,
                        )
                        .unwrap(),
                    ),
                    kind: AssertionKind::Event,
                    roles: vec![
                        Role::Subject(entity(actor, "Áda")),
                        Role::Object(entity(object, name)),
                    ],
                    circumstances: vec![Circumstance::Time(CitedValue {
                        citation: Citation::Span(quoted_span(EVENT_TURN, quote)),
                        value: Value::Time(Box::new(time)),
                        schema_role: None,
                        reference: None,
                    })],
                    polarity: AssertionPolarity::Positive,
                    modality: AssertionModality::Actual,
                    recurrence: Recurrence::Single,
                    property: None,
                    attribution: Vec::new(),
                    links: Vec::new(),
                    nested: false,
                    schema_generation: schema,
                    fallback: if index == 0 {
                        Fallback::Open
                    } else {
                        Fallback::Declared
                    },
                },
                EVENT_TURN,
            )
            .expect("valid cited assertion")
        })
        .collect();
    let set =
        AssertionSetRows::new(key, source.lsn, schema, assertions, admitted_receipt(&ids)).unwrap();
    for (((assertion, fact), predicate), bounds) in set.rows().zip(facts).zip(predicates).zip(times)
    {
        let source_key =
            EventSourceKey::new(cited, key.generation().get(), assertion.id().ordinal());
        let event = EventRecord::new(
            EventIdentity::Canonical(EventId::from_source(identity.generation(), source_key)),
            None,
            PredicateId::from(predicate),
            EventTimes::new(
                RecordEventTime::Unresolved {
                    reason: UnresolvedEventTimeReason::Absent,
                },
                None,
                source_row.ingested_at,
            ),
            vec![EventParticipant::new(actor, EventRole::Actor)],
            vec![EventContribution::new(
                source_key,
                SourceGroup::from_group_id(1),
                StatementId::from_bytes(fact),
            )],
        )
        .expect("event fixture");
        EventPosting::publish_assertion(
            &txn,
            scope,
            &event,
            assertion,
            EventPostingTime::new(assertion, Some(bounds)).unwrap(),
        )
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
        assert_eq!(packed.as_bytes().len(), 76);
        assert_eq!(packed.event_time().unwrap().unwrap().bounds, expected);
    }
    ids
}

fn admitted_receipt(ids: &[AssertionId]) -> DerivationReceipt {
    DerivationReceipt::new(
        StageState::Completed(DetectFindings::new(Vec::new()).unwrap()),
        StageState::Completed(
            ComposeRows::new(
                Vec::new(),
                Vec::new(),
                ids.iter()
                    .map(|id| ComposeReceiptRow {
                        ordinal: id.ordinal(),
                        outcome: ComposeDisposition::Decoded,
                    })
                    .collect(),
            )
            .unwrap(),
        ),
        StageState::Completed(
            AdmitRows::new(
                ids.iter()
                    .copied()
                    .map(|id| AdmitReceiptRow {
                        ordinal: id.ordinal(),
                        disposition: AdmissionDisposition::Admitted(id),
                    })
                    .collect(),
                Vec::new(),
                Vec::new(),
            )
            .unwrap(),
        ),
    )
    .unwrap()
}

const UNSTRUCTURED_TURN: &str = "The relay report is filed.";

fn seed_inspection_pages(
    path: &Path,
    encoded: &EncodeResponse,
    schema: SchemaGenerationId,
    generation: u64,
) -> Vec<AssertionId> {
    let memory = MemoryId::from_raw(encoded.memory_id);
    let (identity, db) = fixture_records(path);
    let txn = db.statement_write_txn().unwrap();
    let row = txn
        .open_table(MEMORIES_TABLE)
        .unwrap()
        .get(memory.to_be_bytes())
        .unwrap()
        .unwrap()
        .value();
    let key = DerivationKey::new(memory, DerivationGeneration::new(generation).unwrap()).unwrap();
    let ids: Vec<_> = (1..=ASSERTION_INSPECT_MAX_ROWS as u32 + 1)
        .map(|ordinal| key.assertion_id(ordinal))
        .collect();
    let span = quoted_span(UNSTRUCTURED_TURN, UNSTRUCTURED_TURN);
    let assertions = ids
        .iter()
        .map(|id| {
            Assertion::new(
                AssertionParts {
                    id: id.ordinal(),
                    text: UNSTRUCTURED_TURN.into(),
                    span,
                    predicate: None,
                    kind: AssertionKind::State,
                    roles: vec![Role::Content {
                        value: CitedValue {
                            value: Value::Literal(UNSTRUCTURED_TURN.into()),
                            citation: Citation::Span(span),
                            schema_role: None,
                            reference: None,
                        },
                        question: None,
                    }],
                    circumstances: Vec::new(),
                    polarity: AssertionPolarity::Positive,
                    modality: AssertionModality::Actual,
                    recurrence: Recurrence::Single,
                    property: None,
                    attribution: Vec::new(),
                    links: Vec::new(),
                    nested: false,
                    schema_generation: schema,
                    fallback: Fallback::Unstructured { created_at: None },
                },
                UNSTRUCTURED_TURN,
            )
            .unwrap()
        })
        .collect();
    let lsn = encoded.lsn;
    let set =
        AssertionSetRows::new(key, lsn, schema, assertions, paged_receipt(&ids, span)).unwrap();
    let keys = fixture_payload_keys(path, identity, row.subject());
    SpaceAssertionTable::for_generation(identity, memory.namespace(), &keys)
        .put(&txn, &set, row.subject(), Lsn(lsn))
        .expect("store bounded inspection fixture");
    txn.commit().unwrap();
    ids
}

fn paged_receipt(ids: &[AssertionId], span: Span) -> DerivationReceipt {
    let count = ids.len() as u32;
    let findings = (0..count * 2)
        .map(|id| DetectedSpan {
            id: SpanId(id),
            label: DetectionLabelId(id as u16),
            span,
            score: 0.5,
        })
        .collect();
    let compose = ComposeRows::new(
        (0..count).map(SpanId).collect(),
        (count..count * 2).map(SpanId).collect(),
        ids.iter()
            .map(|id| ComposeReceiptRow {
                ordinal: id.ordinal(),
                outcome: ComposeDisposition::Decoded,
            })
            .collect(),
    )
    .unwrap();
    let admit = AdmitRows::new(
        ids.iter()
            .map(|id| AdmitReceiptRow {
                ordinal: id.ordinal(),
                disposition: AdmissionDisposition::Admitted(*id),
            })
            .collect(),
        ids.iter()
            .map(|id| SlotDowngrade {
                ordinal: id.ordinal(),
                slot: StructuralSlot::Object,
                filler: 0,
                reason: DowngradeReason::MissingEntityEvidence,
            })
            .collect(),
        ids.iter()
            .map(|id| AdmissionDiagnostic {
                ordinal: id.ordinal(),
                kind: AdmissionDiagnosticKind::DeclaredValueMismatch,
                path: None,
            })
            .collect(),
    )
    .unwrap();
    DerivationReceipt::new(
        StageState::Completed(DetectFindings::new(findings).unwrap()),
        StageState::Completed(compose),
        StageState::Completed(admit),
    )
    .unwrap()
}

async fn send_native(
    stream: &mut TcpStream,
    stream_id: u32,
    opcode: Opcode,
    payload: Vec<u8>,
) -> Frame {
    let request = Frame::new(opcode.as_u16(), FLAG_EOS, stream_id, payload);
    stream.write_all(&request.encode()).await.unwrap();
    read_one_frame(stream).await
}

async fn connect_native(server: &Server) -> TcpStream {
    let mut stream = TcpStream::connect(server.data_plane_addr).await.unwrap();
    let hello = RequestBody::Hello(HelloPayload {
        client_id: "assertion-read-contract".into(),
        protocol_version: brain_protocol::PROTOCOL_VERSION,
        capabilities: HelloCapabilities { streaming: true },
    });
    stream
        .write_all(&Frame::new(hello.opcode().as_u16(), FLAG_EOS, 0, hello.encode()).encode())
        .await
        .unwrap();
    assert_eq!(
        read_one_frame(&mut stream).await.header.opcode_u16(),
        Opcode::Welcome.as_u16()
    );
    let token = server.mint_with_may_act(
        "svc",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | bits::STANDARD_SPACE,
        vec![SPACE.namespace.into()],
    );
    let auth = RequestBody::Auth(AuthPayload {
        method: AuthMethod::Token,
        credentials: AuthCredentials::Token(token),
    });
    stream
        .write_all(&Frame::new(auth.opcode().as_u16(), FLAG_EOS, 0, auth.encode()).encode())
        .await
        .unwrap();
    assert_eq!(
        read_one_frame(&mut stream).await.header.opcode_u16(),
        Opcode::AuthOk.as_u16()
    );
    stream
}

async fn native_read(
    stream: &mut TcpStream,
    stream_id: u32,
    request: RequestBody,
) -> (Cbor, ResponseBody) {
    let opcode = request.opcode();
    let response = send_native(
        stream,
        stream_id,
        opcode,
        support_harness::operation_payload(&request, None),
    )
    .await;
    let opcode = Opcode::from_u16(response.header.opcode_u16()).expect("response opcode");
    let payload = support_harness::operation_response(&response.payload);
    (
        ciborium::from_reader(payload).unwrap(),
        ResponseBody::decode(opcode, payload).unwrap(),
    )
}

fn field<'a>(value: &'a Cbor, name: &str) -> Option<&'a Cbor> {
    value
        .as_map()
        .expect("native STRUCT")
        .iter()
        .find_map(|(key, value)| (key.as_text() == Some(name)).then_some(value))
}

fn wire_assertion_id(value: &Cbor, id: AssertionId) {
    let mut bytes = Vec::new();
    ciborium::into_writer(&id.memory_id(), &mut bytes).unwrap();
    let expected_memory: Cbor = ciborium::from_reader(bytes.as_slice()).unwrap();
    assert_eq!(field(value, "memory_id"), Some(&expected_memory));
    assert_eq!(
        field(value, "generation"),
        Some(&Cbor::from(id.generation().get()))
    );
    assert_eq!(field(value, "ordinal"), Some(&Cbor::from(id.ordinal())));
}

#[test]
fn packed_time_keeps_open_bounds_and_civil_precision() {
    let memory = MemoryId::pack(1, 1, 1);
    let key = DerivationKey::new(memory, DerivationGeneration::new(7).unwrap()).unwrap();
    let id = key.assertion_id(3);
    let civil = TimePoint::Civil(CivilDateTime::new(2022, 11, 11, 0, 6, 13, 27).unwrap());
    let instant = TimePoint::Instant(-750_000_003);
    let schema = SchemaGenerationId::from_bytes([7; 32]);
    let span = Span::new(0, 4).unwrap();
    for (start, end, relation) in [
        (
            AssertionTimeBound::Known(civil),
            AssertionTimeBound::Open,
            AnchorRelation::After,
        ),
        (
            AssertionTimeBound::Open,
            AssertionTimeBound::Known(instant),
            AnchorRelation::Until,
        ),
        (
            AssertionTimeBound::Unresolved,
            AssertionTimeBound::Unknown,
            AnchorRelation::After,
        ),
    ] {
        let time = AssertionTime::new(
            Some("test".into()),
            Some(span),
            None,
            TimePrecision::Nanos,
            Zone::Floating,
            true,
            Some(TimeAnchor::new(key.assertion_id(2), relation, None).unwrap()),
        )
        .unwrap();
        let make_row = |circumstances| {
            Assertion::new(
                AssertionParts {
                    id: id.ordinal(),
                    text: "test".into(),
                    span,
                    kind: AssertionKind::State,
                    predicate: Some(
                        AssertionPredicate::new(
                            "test".into(),
                            "check behavior".into(),
                            None,
                            None,
                            "en".into(),
                            PredicateResolution::Open,
                            "test",
                        )
                        .unwrap(),
                    ),
                    roles: Vec::new(),
                    circumstances,
                    polarity: AssertionPolarity::Positive,
                    modality: AssertionModality::Actual,
                    recurrence: Recurrence::Single,
                    property: None,
                    attribution: Vec::new(),
                    links: Vec::new(),
                    nested: false,
                    schema_generation: schema,
                    fallback: Fallback::Open,
                },
                "test",
            )
            .unwrap()
        };
        let bounds = AssertionTimeBounds::new(start, end).unwrap();
        for (circumstances, expected) in [
            (
                vec![Circumstance::Time(CitedValue {
                    value: Value::Time(Box::new(time)),
                    citation: Citation::Span(span),
                    schema_role: None,
                    reference: None,
                })],
                Some(bounds),
            ),
            (Vec::new(), None),
        ] {
            let assertion = make_row(circumstances);
            let compose = ComposeRows::new(
                Vec::new(),
                Vec::new(),
                vec![ComposeReceiptRow {
                    ordinal: id.ordinal(),
                    outcome: ComposeDisposition::Decoded,
                }],
            )
            .unwrap();
            let admit = AdmitRows::new(
                vec![AdmitReceiptRow {
                    ordinal: id.ordinal(),
                    disposition: AdmissionDisposition::Admitted(id),
                }],
                Vec::new(),
                Vec::new(),
            )
            .unwrap();
            let receipt = DerivationReceipt::new(
                StageState::Completed(DetectFindings::new(Vec::new()).unwrap()),
                StageState::Completed(compose),
                StageState::Completed(admit),
            )
            .unwrap();
            let set = AssertionSetRows::new(key, 1, schema, vec![assertion], receipt).unwrap();
            let packed = EventPostingTime::new(set.rows().next().unwrap(), expected).unwrap();
            assert_eq!(packed.as_bytes().len(), 76);
            let decoded = EventPostingTime::from_bytes(*packed.as_bytes()).unwrap();
            assert_eq!(decoded.assertion_id(memory).unwrap(), id);
            let decoded = decoded.event_time().unwrap();
            assert_eq!(decoded.map(|time| time.bounds), expected);
            if let Some(time) = decoded {
                assert_eq!(time.precision, TimePrecision::Nanos);
                assert_eq!(time.span, Some(span));
                assert!(time.approximate);
                assert_eq!(time.anchor, Some((2, relation)));
            }
        }
    }
}

#[tokio::test]
async fn native_assertion_read_contract() {
    let data = tempfile::tempdir().expect("isolated native storage");
    let (server, mut client) = boot(data.path()).await;
    let (schema, person_type) = install_schema(&server, &mut client).await;
    let actor = client
        .create_entity(SPACE, SUBJECT, person_type, "Áda")
        .await;
    let raven = client
        .create_entity(SPACE, SUBJECT, person_type, EVENT_OBJECTS[0])
        .await;
    let heron = client
        .create_entity(SPACE, SUBJECT, person_type, EVENT_OBJECTS[1])
        .await;
    let created_at = CreatedAt::new(
        TimePoint::Instant(i128::from(LATE + 2 * HOUR)),
        TimePrecision::Minute,
        None,
    )
    .unwrap();
    let source = encode(&mut client, EVENT_TURN, Some(&created_at)).await;
    let neighbour = encode(&mut client, UNSTRUCTURED_TURN, None).await;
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

    let typed = seed_relations(
        data.path(),
        actor,
        &[
            (source.memory_id, heron, POSITIVE_ACTUAL),
            (source.memory_id, raven, POSITIVE_ACTUAL),
        ],
    );
    let truncated_ids = seed_inspection_pages(data.path(), &neighbour, schema, 7);
    let (server, mut client) = boot(data.path()).await;
    let mut native = connect_native(&server).await;
    let (raw, answer) = native_read(
        &mut native,
        1,
        RequestBody::MemoryInspect(MemoryInspectRequest {
            limit: None,
            cursors: Default::default(),
            memory_id: source.memory_id,
            act_as: SPACE.act_as(SUBJECT),
            trace: true,
            section_limit: None,
            as_of: None,
            include: Vec::new(),
        }),
    )
    .await;
    let ResponseBody::MemoryInspect(inspected) = answer else {
        panic!("MEMORY_INSPECT failed: {answer:?}");
    };
    assert_eq!(inspected.text, EVENT_TURN);
    let record = inspected.artifact.record.expect("inspected memory record");
    assert_eq!(record.created_at, Some((&created_at).into()));
    assert_eq!(record.ingested_at, source.ingested_at);
    let assertion_page = field(field(&raw, "assertion_inspect").unwrap(), "assertions").unwrap();
    let raw_rows = field(assertion_page, "rows").unwrap().as_array().unwrap();
    assert_eq!(raw_rows.len(), 2);
    for (row, id) in raw_rows.iter().zip(ids) {
        wire_assertion_id(field(row, "assertion_id").unwrap(), id);
        assert!(field(row, "roles").unwrap().is_array());
        assert!(field(row, "circumstances").unwrap().is_array());
    }
    let inspection = inspected.assertion_inspect.expect("traced assertion set");
    assert_eq!(
        inspection
            .assertions()
            .iter()
            .map(|row| row.assertion_id)
            .collect::<Vec<_>>(),
        ids
    );
    assert_eq!(inspection.assertions.total(), 2);
    assert!(inspection.assertions.next().is_none());
    let winning_assertion = &inspection.assertions()[1];
    assert_eq!(winning_assertion.schema_generation_id, schema);
    let [subject, object] = winning_assertion.roles() else {
        panic!("expected subject and object");
    };
    assert_eq!(subject.slot, brain_core::nodes::StructuralSlot::Subject);
    assert_eq!(object.slot, brain_core::nodes::StructuralSlot::Object);
    assert!(
        matches!(subject.value, AssertionValueView::Entity { id, .. } if id.to_bytes() == actor)
    );
    assert!(
        matches!(object.value, AssertionValueView::Entity { id, .. } if id.to_bytes() == heron)
    );
    assert_eq!(winning_assertion.text.as_ref(), "Áda commissioned Heron.");
    assert_eq!(
        winning_assertion.span.slice(EVENT_TURN).unwrap(),
        EVENT_TURN
    );
    let quote_span = quoted_span(EVENT_TURN, EVENT_QUOTES[1]);
    let time = winning_assertion.time().unwrap();
    assert_eq!(time.value, None);
    assert_eq!(time.span, Some(quote_span));
    assert_eq!(time.precision, TimePrecision::Hour);
    assert!(time.approximate);
    assert_eq!(time.anchor.as_ref().unwrap().target, ids[0]);

    let selector = SPACE.act_as(SUBJECT);
    let (raw, answer) = native_read(
        &mut native,
        3,
        RequestBody::MemoryInspect(MemoryInspectRequest {
            limit: None,
            cursors: Default::default(),
            memory_id: source.memory_id,
            act_as: selector.clone(),
            trace: false,
            section_limit: None,
            as_of: None,
            include: Vec::new(),
        }),
    )
    .await;
    let ResponseBody::MemoryInspect(plain) = answer else {
        panic!("{answer:?}");
    };
    assert_eq!(plain.memory_id, source.memory_id);
    assert_eq!(plain.text, EVENT_TURN);
    assert!(plain.assertion_inspect.is_none());
    assert!(field(&raw, "assertion_inspect").is_none());

    let (_, answer) = native_read(
        &mut native,
        5,
        RequestBody::MemoryInspect(MemoryInspectRequest {
            limit: None,
            cursors: Default::default(),
            memory_id: neighbour.memory_id,
            act_as: selector.clone(),
            trace: true,
            section_limit: None,
            as_of: None,
            include: Vec::new(),
        }),
    )
    .await;
    let ResponseBody::MemoryInspect(truncated) = answer else {
        panic!("{answer:?}");
    };
    let truncated = truncated
        .assertion_inspect
        .expect("bounded assertion inspection");
    assert!(truncated.assertions.next().is_some());
    assert_eq!(truncated.assertions.total() as usize, truncated_ids.len());
    assert!(!truncated.assertions().is_empty());
    assert!(truncated.assertions().len() <= ASSERTION_INSPECT_MAX_ROWS);
    assert_eq!(
        truncated
            .assertions()
            .iter()
            .map(|row| row.assertion_id)
            .collect::<Vec<_>>(),
        truncated_ids[..truncated.assertions().len()]
    );

    let (raw, answer) = native_read(
        &mut native,
        7,
        RequestBody::MemoryList(MemoryListRequest {
            sort: MemoryListSortWire::Created,
            dir: MemoryListDirWire::Asc,
            limit: 10,
            cursor: Vec::new(),
            kinds: Vec::new(),
            q: None,
            state: Default::default(),
            pipeline: None,
            speaker: None,
            entity: None,
            session: None,
            ids: Vec::new(),
            ingested_from: None,
            ingested_to: None,
            act_as: selector,
        }),
    )
    .await;
    let ResponseBody::MemoryList(list) = answer else {
        panic!("{answer:?}");
    };
    let [first, second] = list.items.as_slice() else {
        panic!("two memories: {:?}", list.items);
    };
    assert_eq!(
        (first.memory_id, first.ingested_at),
        (source.memory_id, source.ingested_at)
    );
    assert_eq!(first.created_at, Some((&created_at).into()));
    assert_eq!(
        (second.memory_id, second.ingested_at),
        (neighbour.memory_id, neighbour.ingested_at)
    );
    assert_eq!(second.created_at, None);
    let rows = field(&raw, "items").unwrap().as_array().unwrap();
    assert!(field(&rows[0], "created_at").is_some());
    assert_eq!(
        field(&rows[0], "ingested_at"),
        Some(&Cbor::from(source.ingested_at))
    );
    assert!(field(&rows[1], "created_at").is_none());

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
    assert_eq!(row.created_at, Some((&created_at).into()));
    assert_eq!(row.ingested_at, record.ingested_at);
    exchange(row, &[source.memory_id, neighbour.memory_id]);
    let event = row.promoted_assertion.as_ref().expect("selected event");
    assert_eq!(event.assertion_id, winning_assertion.assertion_id);
    let time = event.time.as_ref().unwrap();
    assert_eq!(
        AssertionTimeBounds::new(time.start, time.end).unwrap(),
        interval(LATE, LATE + HOUR)
    );
    assert_eq!(time.precision, TimePrecision::Hour);
    assert!(time.approximate);
    assert_eq!(time.span, Some(quote_span));
    assert_eq!(time.text.as_deref(), Some(EVENT_QUOTES[1]));
    assert_eq!(time.anchor.as_ref().unwrap().target, ids[0]);
    assert_eq!(row.exchange[0].promoted_assertion.as_ref(), Some(event));
    assert_eq!(row.exchange[0].created_at, Some((&created_at).into()));
    assert_eq!(row.exchange[0].ingested_at, record.ingested_at);
    assert_eq!(row.exchange[1].created_at, None);
    assert!(row.exchange[1].promoted_assertion.is_none());

    for (stream_id, trace) in [(9, false), (11, true)] {
        let (raw, answer) = native_read(
            &mut native,
            stream_id,
            RequestBody::Recall(brain_protocol::RecallRequest {
                trace,
                ..query.clone()
            }),
        )
        .await;
        let ResponseBody::Recall(answer) = answer else {
            panic!("{answer:?}");
        };
        assert!(answer.is_final);
        assert_eq!(answer.trace.is_some(), trace);
        assert_eq!(field(&raw, "trace").is_some(), trace);
        let promoted = hit(&answer.memories, source.memory_id);
        assert_eq!(promoted.promoted_assertion.as_ref(), Some(event));
        assert_eq!(
            promoted.exchange[0].promoted_assertion.as_ref(),
            Some(event)
        );
        let [row] = field(&raw, "memories")
            .unwrap()
            .as_array()
            .unwrap()
            .as_slice()
        else {
            panic!("{raw:?}");
        };
        let assertion = field(row, "promoted_assertion").unwrap();
        wire_assertion_id(field(assertion, "assertion_id").unwrap(), ids[1]);
        let time = field(assertion, "time").unwrap();
        assert_eq!(
            field(time, "text").and_then(Cbor::as_text),
            Some(EVENT_QUOTES[1])
        );
        let members = field(row, "exchange").unwrap().as_array().unwrap();
        assert_eq!(field(&members[0], "promoted_assertion"), Some(assertion));
        assert!(field(&members[1], "promoted_assertion").is_none());
        assert!(field(&members[1], "created_at").is_none());
    }

    let hidden = recall(
        &mut client,
        brain_protocol::RecallRequest {
            include_text: false,
            ..query.clone()
        },
    )
    .await;
    let row = hit(&hidden, source.memory_id);
    let hidden_event = row
        .promoted_assertion
        .as_ref()
        .expect("event with text hidden");
    let mut expected = event.clone();
    expected.time.as_mut().unwrap().text = None;
    assert_eq!(hidden_event, &expected);
    assert_eq!(
        row.exchange[0].promoted_assertion.as_ref(),
        Some(hidden_event)
    );

    assert!(recall(
        &mut client,
        brain_protocol::RecallRequest {
            age_bound_unix_nanos: Some(LATE + HOUR),
            ..query
        }
    )
    .await
    .is_empty());
    let (raw, answer) = native_read(
        &mut native,
        13,
        RequestBody::RelationListFrom(RelationListFromRequest {
            from_entity: actor,
            relation_type_filter: String::new(),
            label_filter: String::new(),
            validity: brain_protocol::ValidityFilterWire::Any,
            include_superseded: false,
            include_tombstoned: false,
            limit: 10,
            cursor: Vec::new(),
            act_as: SPACE.act_as(SUBJECT),
        }),
    )
    .await;
    let ResponseBody::RelationListFrom(relations) = answer else {
        panic!("{answer:?}");
    };
    assert!(relations.is_final && relations.next_cursor.is_empty());
    assert_eq!(relations.items.len(), 2);
    for edge in &typed {
        let row = relations
            .items
            .iter()
            .find(|row| row.identity.relation_id == edge.id)
            .expect("typed native projection");
        assert_relation(row, edge, actor);
    }
    let rows = field(&raw, "items").unwrap().as_array().unwrap();
    let identity = field(&rows[0], "identity").expect("a relation row is a STRUCT");
    let id = field(identity, "relation_id").unwrap();
    assert!(typed
        .iter()
        .any(|edge| id.as_bytes().map(Vec::as_slice) == Some(edge.id.as_slice())));
    let sources = field(field(identity, "evidence").unwrap(), "sources")
        .unwrap()
        .as_array()
        .unwrap();
    // A relation source names its memory by the packed u128 memory id, as
    // every other memory id on the wire does.
    let mut bytes = Vec::new();
    ciborium::into_writer(&source.memory_id, &mut bytes).unwrap();
    let expected_memory: Cbor = ciborium::from_reader(bytes.as_slice()).unwrap();
    assert_eq!(field(&sources[0], "memory_id"), Some(&expected_memory));

    let query = RelationListFromRequest {
        from_entity: actor,
        relation_type_filter: String::new(),
        label_filter: String::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
        include_superseded: false,
        include_tombstoned: false,
        limit: 1,
        cursor: Vec::new(),
        act_as: SPACE.act_as(SUBJECT),
    };
    let (_, first) = native_read(
        &mut native,
        15,
        RequestBody::RelationListFrom(query.clone()),
    )
    .await;
    let ResponseBody::RelationListFrom(first) = first else {
        panic!("{first:?}");
    };
    assert_eq!(first.items.len(), 1);
    assert_eq!(first.cumulative_count, 1);
    assert!(!first.next_cursor.is_empty());
    let (_, second) = native_read(
        &mut native,
        17,
        RequestBody::RelationListFrom(RelationListFromRequest {
            cursor: first.next_cursor.clone(),
            ..query.clone()
        }),
    )
    .await;
    let ResponseBody::RelationListFrom(second) = second else {
        panic!("{second:?}");
    };
    assert_eq!(second.items.len(), 1);
    assert_ne!(
        second.items[0].identity.relation_id,
        first.items[0].identity.relation_id
    );
    assert_eq!(second.cumulative_count, 1);
    assert!(second.next_cursor.is_empty());
    let (_, refused) = native_read(
        &mut native,
        19,
        RequestBody::RelationListFrom(RelationListFromRequest {
            from_entity: heron,
            cursor: first.next_cursor,
            ..query
        }),
    )
    .await;
    let ResponseBody::Error(refused) = refused else {
        panic!("{refused:?}");
    };
    assert_eq!(refused.code, brain_protocol::ErrorCodeWire::InvalidArgument);

    drop(client);
    server.stop().await;
}

fn inspect_request(
    memory_id: u128,
    space: Space,
    limit: u32,
    cursors: InspectCursors,
) -> MemoryInspectRequest {
    MemoryInspectRequest {
        memory_id,
        act_as: space.act_as(SUBJECT),
        trace: true,
        limit: Some(limit),
        cursors: (!cursors.is_empty()).then(|| Box::new(cursors)),
        section_limit: None,
        as_of: None,
        include: Vec::new(),
    }
}

async fn read_inspect_page(
    client: &mut Client,
    request: MemoryInspectRequest,
) -> AssertionInspectView {
    let (_, response) = client.call(RequestBody::MemoryInspect(request)).await;
    let ResponseBody::MemoryInspect(inspected) = response else {
        panic!("{response:?}");
    };
    inspected.assertion_inspect.expect("settled inspection")
}

/// Collects one page of a collection until its cursor ends; a finished collection
/// is not collected again.
fn collect_page<T>(
    values: &mut Vec<u32>,
    done: &mut bool,
    page: &InspectPage<T>,
    value: impl Fn(&T) -> u32,
) -> Option<InspectCursor> {
    if *done {
        return None;
    }
    assert!((1..=11).contains(&page.rows().len()));
    values.extend(page.rows().iter().map(value));
    assert!(values.len() <= page.total() as usize);
    *done = page.next().is_none();
    page.next()
}

#[tokio::test]
async fn inspect_pages_every_sealed_collection_once_in_ordinal_order() {
    let data = tempfile::tempdir().unwrap();
    let (server, mut client) = boot(data.path()).await;
    let (schema, _) = install_schema(&server, &mut client).await;
    let memory = encode(&mut client, UNSTRUCTURED_TURN, None).await;
    drop(client);
    server.stop().await;
    let ids = seed_inspection_pages(data.path(), &memory, schema, 7);
    let count = ids.len() as u32;
    let (server, mut client) = boot(data.path()).await;

    let mut cursors = InspectCursors::default();
    let [mut assertions, mut findings, mut used, mut unused, mut compose, mut admit, mut downgrades, mut diagnostics] =
        std::array::from_fn(|_| Vec::new());
    let mut done = [false; 8];
    let mut diagnosed_total = None;
    for _ in 0..count * 2 {
        let view = read_inspect_page(
            &mut client,
            inspect_request(memory.memory_id, SPACE, 11, cursors),
        )
        .await;
        assert_eq!(view.assertions.total(), count);
        let receipt = view.receipt.as_ref().unwrap();
        let DetectReceiptView::Completed { findings: detected } = &receipt.detect else {
            panic!("missing detection: {receipt:?}");
        };
        let ComposeReceiptView::Completed {
            used: used_page,
            unused: unused_page,
            outcomes: composed,
            ..
        } = &receipt.compose
        else {
            panic!("missing composition: {receipt:?}");
        };
        let AdmitReceiptView::Completed {
            outcomes: admitted,
            downgrades: downgraded,
            diagnostics: diagnosed,
        } = &receipt.admit
        else {
            panic!("missing admission: {receipt:?}");
        };
        diagnosed_total = Some(diagnosed.total());
        cursors = InspectCursors {
            assertions: collect_page(&mut assertions, &mut done[0], &view.assertions, |row| {
                row.assertion_id.ordinal()
            }),
            detect_findings: collect_page(&mut findings, &mut done[1], detected, |row| row.id),
            compose_used: collect_page(&mut used, &mut done[2], used_page, |row| *row),
            compose_unused: collect_page(&mut unused, &mut done[3], unused_page, |row| *row),
            compose_outcomes: collect_page(&mut compose, &mut done[4], composed, |row| row.ordinal),
            admit_outcomes: collect_page(&mut admit, &mut done[5], admitted, |row| row.ordinal),
            admit_downgrades: collect_page(&mut downgrades, &mut done[6], downgraded, |row| {
                row.ordinal
            }),
            admit_diagnostics: collect_page(&mut diagnostics, &mut done[7], diagnosed, |row| {
                row.0.ordinal
            }),
        };
        if cursors.is_empty() {
            break;
        }
    }
    assert!(cursors.is_empty());
    let ordinals = ids.iter().map(|id| id.ordinal()).collect::<Vec<_>>();
    for (collection, rows) in [
        ("assertions", assertions),
        ("compose outcomes", compose),
        ("admit outcomes", admit),
        ("downgrades", downgrades),
    ] {
        assert_eq!(rows, ordinals, "{collection}");
    }
    // A receipt stores only its first listed rows of admission diagnostics;
    // each of them pages once, in ordinal order.
    assert!(ordinals.len() > MAX_RECEIPT_LISTED_ROWS);
    assert_eq!(diagnostics, ordinals[..MAX_RECEIPT_LISTED_ROWS]);
    assert_eq!(diagnosed_total, Some(count));
    assert_eq!(findings, (0..count * 2).collect::<Vec<_>>());
    assert_eq!(used, (0..count).collect::<Vec<_>>());
    assert_eq!(unused, (count..count * 2).collect::<Vec<_>>());
    drop(client);
    server.stop().await;
}

async fn expect_inspect_error(
    client: &mut Client,
    request: MemoryInspectRequest,
    expected: ErrorCodeWire,
    field: &str,
) {
    let (_, reply) = client.call(RequestBody::MemoryInspect(request)).await;
    let ResponseBody::Error(error) = reply else {
        panic!("{reply:?}");
    };
    assert_eq!(error.code, expected);
    assert_eq!(error.details.unwrap().field.as_deref(), Some(field));
}

#[tokio::test]
async fn inspect_refuses_foreign_swapped_and_stale_cursors_and_clamps_the_limit() {
    const OTHER: Space = Space::new(SPACE.namespace, "other_dialogue");
    let data = tempfile::tempdir().unwrap();
    let (server, mut client) = boot(data.path()).await;
    let (schema, _) = install_schema(&server, &mut client).await;
    let source = encode(&mut client, UNSTRUCTURED_TURN, None).await;
    let neighbour = encode(&mut client, "A different memory in the same space.", None).await;
    client.create_space(OTHER, SUBJECT).await;
    let foreign = support_exchange::encode(
        &mut client,
        OTHER,
        SUBJECT,
        SESSION,
        "Foreign memory.",
        None,
    )
    .await;
    drop(client);
    server.stop().await;
    seed_inspection_pages(data.path(), &source, schema, 7);

    let (server, mut client) = boot(data.path()).await;
    let first = read_inspect_page(
        &mut client,
        inspect_request(source.memory_id, SPACE, u32::MAX, Default::default()),
    )
    .await;
    assert!(first.assertions.rows().len() <= ASSERTION_INSPECT_MAX_ROWS);
    let cursor = first.assertions.next().expect("clamped to a partial page");
    let resume = InspectCursors {
        assertions: Some(cursor),
        ..Default::default()
    };
    for (memory, space) in [(neighbour.memory_id, SPACE), (foreign, OTHER)] {
        expect_inspect_error(
            &mut client,
            inspect_request(memory, space, 1, resume),
            ErrorCodeWire::InvalidInspectCursor,
            "cursors.assertions",
        )
        .await;
    }
    expect_inspect_error(
        &mut client,
        inspect_request(
            source.memory_id,
            SPACE,
            1,
            InspectCursors {
                detect_findings: Some(cursor),
                ..Default::default()
            },
        ),
        ErrorCodeWire::InvalidInspectCursor,
        "cursors.detect_findings",
    )
    .await;
    expect_inspect_error(
        &mut client,
        inspect_request(source.memory_id, SPACE, 0, Default::default()),
        ErrorCodeWire::InvalidArgument,
        "limit",
    )
    .await;

    let mut native = connect_native(&server).await;
    let mut payload = support_harness::operation_payload(
        &RequestBody::MemoryInspect(inspect_request(source.memory_id, SPACE, 1, resume)),
        None,
    );
    // The request ends in the cursor bytes. Corrupt the integrity tag.
    *payload.last_mut().unwrap() ^= 1;
    let reply = send_native(&mut native, 1, Opcode::MemoryInspectReq, payload).await;
    let decoded = ResponseBody::decode(
        Opcode::Error,
        support_harness::operation_response(&reply.payload),
    )
    .unwrap();
    let ResponseBody::Error(error) = decoded else {
        panic!("{decoded:?}");
    };
    assert_eq!(error.code, ErrorCodeWire::MalformedPayload);
    drop(native);
    drop(client);
    server.stop().await;

    seed_inspection_pages(data.path(), &source, schema, 8);
    let (server, mut client) = boot(data.path()).await;
    let fresh = read_inspect_page(
        &mut client,
        inspect_request(source.memory_id, SPACE, 1, Default::default()),
    )
    .await;
    assert_eq!(fresh.assertions()[0].assertion_id.generation().get(), 8);
    expect_inspect_error(
        &mut client,
        inspect_request(source.memory_id, SPACE, 1, resume),
        ErrorCodeWire::StaleInspectCursor,
        "cursors.assertions",
    )
    .await;
    drop(client);
    server.stop().await;
}
