#![cfg(target_os = "linux")]

#[allow(dead_code, unused_imports)]
mod receipt_support;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

#[path = "support_assertions/compose_wire.rs"]
mod compose_wire;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnosticKind, AdmissionDisposition, AdmissionReason, AssertionSetRows,
    ComposeReason, StageState, MAX_DERIVATION_CANDIDATES, MAX_DETECTED_SPANS, MAX_SLOT_DOWNGRADES,
};
use brain_core::nodes::statement::{CanonicalFact, EvidenceSpan};
use brain_core::{MemoryId, PredicateId, SessionId, StatementId, SubjectRef};
use brain_metadata::api_keys::bits;
use brain_metadata::statement::{statement_get, write_statement_rows, StatementOpError};
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::tables::scope::RowScope;
use brain_metadata::tables::statement::{
    STATEMENTS_BY_EVIDENCE_TABLE, STATEMENTS_BY_OBJECT_ENTITY_TABLE,
    STATEMENTS_BY_PREDICATE_ID_TABLE, STATEMENTS_BY_SUBJECT_ID_TABLE,
};
use brain_metadata::tables::SPACE_ASSERTION_SETS_TABLE;
use brain_metadata::{GenerationKeyState, GenerationRootKeys, MetadataDb, SpaceAssertionTable};
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::RequestEnvelope;
use brain_protocol::ops::assertion_read::{
    AdmitReceiptView, AssertionInspectView, ComposeReceiptView, DERIVATION_RECEIPT_MAX_ROWS,
};
use brain_protocol::ops::memory::{trace_encoded_len, InspectPostingKey, TRACE_MAX_ENCODED_BYTES};
use brain_protocol::ops::statement::StatementListResponseFrame;
use brain_protocol::{
    EncodeRequest, EncodeResponse, EntityTypeListRequest, ErrorCodeWire, EvidenceRefWire,
    ForgetMode, ForgetRequest, Frame, LifecycleStage, MemoryInspectRequest, MemoryInspectResponse,
    Opcode, RequestBody, ResponseBody, SchemaScope, SchemaUploadRequest, SpaceStatusRequest,
    StatementCreateRequest, StatementKindWire, StatementListRequest, StatementObjectWire,
    StatementRetractRequest, StatementValueWire, StatementView, WaitMode,
};
use brain_server::config;
use brain_storage::wal::payload::{
    AssertionSetCodecLimits, SpaceDerivationOrigin, SpaceDerivationPayload,
    MAX_DERIVATION_RECORD_BYTES,
};
use brain_storage::wal::{Lsn, WalReader, WalRecordKind};
use brain_storage::SpaceIdentity;
use redb::{ReadableTable, ReadableTableMetadata};
use serde_json::{json, Value};
use support_derived::{active_records, namespace_paths, Client, Space, POLL_DEADLINE};
use support_extraction_provider::Provider;
use support_harness::{KeywordDispatcher, ProviderKey, Server};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;

const SPACE: Space = Space::new("tenant_fact_receipts", "facts");
const OTHER: Space = Space::new(SPACE.namespace, "other");
const OWNER: &str = "reader";
const ACTOR: &str = "célia";
const ENTITY_OBJECT: &str = "jasper";
const QUOTE: &str = "célia approved jasper";
const EXTRACTED: &str = "note: célia approved jasper; archived.";
const AUTHORED: &str = "inventory: café has three labels.";
const LABEL_COUNT: &str = "tenant_fact_receipts:label_count";
const OBSOLETE_LABEL_COUNT: &str = "tenant_fact_receipts:obsolete_label_count";
const DECLARED_APPROVED: &str = "tenant_fact_receipts:approved";
const SCHEMA: &str = r#"
namespace tenant_fact_receipts
define predicate label_count { kind: Fact object: Value<number> }
define predicate obsolete_label_count { kind: Fact object: Value<number> }
define entity_type ReviewParticipant {}
define label_group review_participants {
    kind: Entity
    labels: [review_participant: "named participant in a review" -> ReviewParticipant]
}
define predicate approved {
    kind: Fact
    subject: Entity<ReviewParticipant>
    object: Any
    roles: [subject: required Entity<ReviewParticipant> slot subject, object: required Entity<ReviewParticipant> | text slot object]
    description: "Approve a named participant or a cited item."
}
"#;

fn compose_prompt(request: &Value) -> Option<Value> {
    compose_wire::fixture_prompt(request)
}

fn citation(text: &str, quote: &str) -> Value {
    let start = text.find(quote).expect("quoted fixture text");
    json!({"start": start, "end": start + quote.len()})
}

fn entity_slot(_prompt: &Value, _text: &str, name: &str) -> Value {
    json!({"entity": {"quote": name}})
}

fn composed_fact(prompt: &Value, text: &str, evidence: &str, object: Value) -> Value {
    let predicate = prompt["predicates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|predicate| predicate["key"] == DECLARED_APPROVED)
        .expect("fixture predicate in active schema");
    json!({
        "id": 1,
        "text": evidence,
        "span": citation(text, evidence),
        "kind": predicate["kinds"][0],
        "predicate": {
            "base_form": "approve",
            "definition": predicate["definition"],
            "text": "approved",
            "span": citation(text, "approved"),
            "lang": "en",
            "resolution": {"declared": predicate["id"]}
        },
        "roles": [
            {"slot": "subject", "value": entity_slot(prompt, text, ACTOR)},
            {"slot": "object", "value": object}
        ],
        "circumstances": [],
        "polarity": "positive",
        "modality": "actual",
        "recurrence": "single", "property": null,
        "attribution": [],
        "links": [],
        "nested": false
    })
}

async fn boot(data: &Path, provider: &Provider) -> (Server, Client) {
    support_harness::install_multi_namespace_bounds();
    let dispatcher = KeywordDispatcher::new(
        &[
            ("approved jasper", 0),
            ("café has three labels", 1),
            ("separate inventory", 2),
            ("approved amber", 3),
            ("unlabelled entries", 4),
            ("quiet buffer", 5),
            ("unavailable inventory", 6),
        ],
        [0x57; 16],
    );
    let server = support_harness::start_with_configured_provider(
        data,
        dispatcher,
        ProviderKey {
            namespace: SPACE.namespace,
            provider: "openai",
            base_url: &provider.base_url,
            model: "fixture-chat",
            api_key: "sk-fixture-fact-receipts",
        },
        |spawn| {
            spawn.with_fixture_classifier(Arc::new(support_harness::NamedDetections {
                label: "named participant in a review",
                names: &[ACTOR, ENTITY_OBJECT],
            }))
        },
    )
    .await;
    let client = Client::connect(&server, &[SPACE.namespace]).await;
    (server, client)
}

async fn inspect(client: &mut Client, space: Space, source: u128, trace: bool) -> ResponseBody {
    client
        .call(RequestBody::MemoryInspect(MemoryInspectRequest {
            limit: None,
            cursors: Default::default(),
            memory_id: source,
            act_as: space.act_as(OWNER),
            trace,
            section_limit: None,
            as_of: None,
            include: Vec::new(),
        }))
        .await
        .1
}

async fn inspected(client: &mut Client, source: u128, trace: bool) -> MemoryInspectResponse {
    let response = inspect(client, SPACE, source, trace).await;
    let ResponseBody::MemoryInspect(view) = response else {
        panic!("MEMORY_INSPECT for {source:032x}: {response:?}");
    };
    assert_eq!(view.memory_id, source);
    *view
}

async fn settled_inspection(client: &mut Client, source: u128) -> MemoryInspectResponse {
    tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let view = inspected(client, source, true).await;
            if view
                .assertion_inspect
                .as_ref()
                .is_some_and(|view| view.receipt.is_some())
            {
                return view;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("no terminal extraction receipt for {source:032x}"))
}

async fn page(
    client: &mut Client,
    space: Space,
    subject: [u8; 16],
    predicate: &str,
    cursor: Vec<u8>,
) -> StatementListResponseFrame {
    let (_, response) = client
        .call(RequestBody::StatementList(StatementListRequest {
            subject,
            predicate: predicate.into(),
            kind: 0,
            min_confidence: 0.0,
            time_range_start_unix_nanos: 0,
            time_range_end_unix_nanos: 0,
            only_current: false,
            include_tombstoned: false,
            limit: 1,
            cursor,
            act_as: space.act_as(OWNER),
        }))
        .await;
    let ResponseBody::StatementList(page) = response else {
        panic!("STATEMENT_LIST in {space:?}: {response:?}");
    };
    assert!(page.is_final);
    assert_eq!(page.cumulative_count as usize, page.items.len());
    page
}

fn assert_empty(page: StatementListResponseFrame) {
    assert!(page.items.is_empty(), "{page:?}");
    assert!(page.next_cursor.is_empty(), "{page:?}");
}

async fn two_facts(client: &mut Client, subject: [u8; 16]) -> Vec<StatementView> {
    let mut first = page(client, SPACE, subject, "", Vec::new()).await;
    assert_eq!(first.items.len(), 1);
    assert!(!first.next_cursor.is_empty());
    let second = page(client, SPACE, subject, "", first.next_cursor).await;
    assert_eq!(second.items.len(), 1);
    assert!(second.next_cursor.is_empty(), "{second:?}");
    assert!(first.items[0].statement_id < second.items[0].statement_id);
    first.items.extend(second.items);
    first.items
}

async fn authored_claim(
    client: &mut Client,
    subject: [u8; 16],
    predicate: &str,
    source: u128,
) -> ResponseBody {
    client
        .call(RequestBody::StatementCreate(StatementCreateRequest {
            kind: StatementKindWire::Fact,
            subject,
            predicate: predicate.into(),
            object: StatementObjectWire::Value(StatementValueWire::Integer(3)),
            confidence: 0.9,
            evidence: EvidenceRefWire::Inline(vec![source.to_be_bytes()]),
            extractor_id: 0,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            event_at_unix_nanos: 0,
            schema_version: 0,
            session_id: 0,
            act_as: SPACE.act_as(OWNER),
        }))
        .await
        .1
}

async fn retract(server: &Server, id: [u8; 16]) {
    let token = server.mint(SPACE.namespace, SPACE.id(), bits::FULL | bits::RESOLVE);
    let mut client = Client::connect_with_token(server, &token).await;
    let (_, answer) = client
        .call(RequestBody::StatementRetract(StatementRetractRequest {
            statement_id: id,
            reason: brain_core::TombstoneReason::UserRequest.as_u8(),
            reason_message: "recorded in error".into(),
            act_as: None,
        }))
        .await;
    assert!(
        matches!(answer, ResponseBody::StatementRetract(_)),
        "{answer:?}"
    );
}

async fn hard_forget(client: &mut Client, source: u128) {
    let (_, answer) = client
        .call(RequestBody::Forget(ForgetRequest {
            memory_id: source,
            mode: ForgetMode::Hard,
            txn_id: None,
            act_as: SPACE.act_as(OWNER),
        }))
        .await;
    assert!(matches!(answer, ResponseBody::Forget(_)), "{answer:?}");
}

fn scope(source: &EncodeResponse) -> RowScope {
    RowScope::new(
        MemoryId::from_raw(source.memory_id).namespace(),
        SPACE.id().into(),
    )
}

fn with_keys<T>(
    path: &Path,
    identity: SpaceIdentity,
    apply: impl FnOnce(
        &GenerationRootKeys<'_, std::sync::Arc<brain_crypto::FileReplica>>,
        brain_crypto::GenerationBindingId,
    ) -> T,
) -> T {
    let paths = namespace_paths(path, SPACE.namespace, None);
    let config = brain_server::config::KeystoreConfig {
        dir: Some(path.join("keystore")),
        replica_dir: Some(path.join("destruction-log")),
        signing_seed: None,
    };
    let custody =
        brain_server::shard::keys::open(&config, path, None).expect("open fixture keystore");
    let (_, mut keystore, ring) = custody
        .open_generation_custody_existing(&paths)
        .expect("open fixture generation custody")
        .into_parts();
    let root = GenerationRootKeys::new(identity, &mut keystore, &ring).expect("generation root");
    let GenerationKeyState::Live(key) = root.lookup_existing().expect("look up root") else {
        panic!("fixture generation has no live root");
    };
    apply(&root, key.binding())
}

fn source_subject(txn: &redb::ReadTransaction, source: MemoryId) -> Option<brain_core::SubjectId> {
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .get(source.to_be_bytes())
        .unwrap()
        .expect("encoded source row")
        .value()
        .subject()
}

fn stored_sets(path: &Path, sources: &[(&EncodeResponse, &str)]) -> Vec<(Lsn, AssertionSetRows)> {
    let (identity, records) = active_records(path, SPACE, None);
    let db = MetadataDb::open(records).expect("open stopped generation");
    let txn = db.read_txn().unwrap();
    with_keys(path, identity, |root, binding| {
        sources
            .iter()
            .map(|(source, text)| {
                let id = MemoryId::from_raw(source.memory_id);
                let subject = source_subject(&txn, id);
                let keys = root
                    .replay_payload_key(binding, subject)
                    .expect("existing source key");
                let table = SpaceAssertionTable::new(
                    identity,
                    scope(source).namespace(),
                    &keys,
                    AssertionSetCodecLimits {
                        max_assertions: MAX_DERIVATION_CANDIDATES,
                        max_receipt_rows: 2 * MAX_DETECTED_SPANS
                            + 2 * MAX_DERIVATION_CANDIDATES
                            + MAX_SLOT_DOWNGRADES,
                        max_bytes: MAX_DERIVATION_RECORD_BYTES,
                    },
                );
                let (lsn, set) = table
                    .read(&txn, id, subject, text)
                    .unwrap()
                    .expect("settled assertion set");
                assert_eq!(set.source_revision(), source.lsn);
                assert!(lsn.raw() > source.lsn);
                assert_eq!(set.key().memory_id(), id);
                (lsn, set)
            })
            .collect()
    })
}

#[derive(Debug, PartialEq, Eq)]
struct FactPostings {
    predicate: PredicateId,
    citations: Vec<(MemoryId, u32, u32)>,
    subject: bool,
    predicate_posting: bool,
    object: Option<bool>,
    evidence: bool,
}

fn fact_postings(path: &Path, fact: &StatementView, source: &EncodeResponse) -> FactPostings {
    let (_, path) = active_records(path, SPACE, None);
    let db = MetadataDb::open(path).unwrap();
    let txn = db.read_txn().unwrap();
    let row = brain_metadata::space_stats::statement_snapshot(&txn)
        .unwrap()
        .get(fact.statement_id)
        .unwrap()
        .expect("stored fact")
        .value();
    let owner = scope(source);
    assert_eq!(row.scope(), owner);
    let ns = owner.namespace_id;
    let space = owner.space_id_bytes;
    let id = fact.statement_id;
    let predicate = row.predicate_id;
    let kind = fact.kind.as_storage_byte();
    let object = match fact.object {
        StatementObjectWire::EntityRef(entity) => Some(
            txn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE)
                .unwrap()
                .get((ns, space, entity, predicate, kind, id))
                .unwrap()
                .is_some(),
        ),
        _ => None,
    };
    FactPostings {
        predicate: PredicateId::from(predicate),
        citations: row
            .canonical_citations()
            .map(|span| (span.memory_id(), span.start(), span.end()))
            .collect(),
        subject: txn
            .open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)
            .unwrap()
            .get((ns, space, fact.subject, id))
            .unwrap()
            .is_some(),
        predicate_posting: txn
            .open_table(STATEMENTS_BY_PREDICATE_ID_TABLE)
            .unwrap()
            .get((ns, space, predicate, id))
            .unwrap()
            .is_some(),
        object,
        evidence: txn
            .open_table(STATEMENTS_BY_EVIDENCE_TABLE)
            .unwrap()
            .get((ns, space, source.memory_id.to_be_bytes(), id))
            .unwrap()
            .is_some(),
    }
}

fn assert_fact(
    fact: &StatementView,
    source: &EncodeResponse,
    subject: [u8; 16],
    object: StatementObjectWire,
) {
    assert_eq!(fact.kind, StatementKindWire::Fact);
    assert_eq!(fact.subject, subject);
    assert_ne!(fact.subject, source.memory_id.to_be_bytes());
    assert_eq!(fact.flags & 0b11, 0, "entity subject");
    assert_eq!(fact.object, object);
    assert_eq!(
        fact.evidence,
        EvidenceRefWire::Inline(vec![source.memory_id.to_be_bytes()])
    );
}

fn assert_inspected_posting(
    view: &MemoryInspectResponse,
    predicate: PredicateId,
    range: (u32, u32),
    present: bool,
) {
    let postings = view
        .diagnostics
        .as_ref()
        .expect("traced inspection")
        .posting_membership
        .as_ref()
        .expect("posting membership");
    let visible: Vec<_> = postings
        .rows
        .iter()
        .filter(|row| {
            row.key
                == (InspectPostingKey::Predicate {
                    predicate_id: predicate.raw(),
                })
                && row.present
        })
        .map(|row| {
            assert_eq!(row.citation.memory_id, view.memory_id);
            (row.citation.span.start(), row.citation.span.end())
        })
        .collect();
    if present {
        assert_eq!(visible, [range]);
    } else {
        assert!(visible.is_empty(), "{postings:?}");
    }
}

fn seed_noncanonical_rows(path: &Path, source: &EncodeResponse, authored: [u8; 16]) {
    let (_, records) = active_records(path, SPACE, None);
    let db = MetadataDb::open(records).unwrap();
    let mut uncited = statement_get(&db.read_txn().unwrap(), authored.into())
        .unwrap()
        .unwrap();
    uncited.id = StatementId::from_bytes([0xff; 16]);
    uncited.chain_root = uncited.id;
    let mut memory_subject = uncited.clone();
    memory_subject.id = StatementId::from_bytes([1; 16]);
    memory_subject.chain_root = memory_subject.id;
    memory_subject.subject = SubjectRef::Memory(MemoryId::from_raw(source.memory_id));
    let txn = db.statement_write_txn().unwrap();
    for row in [&uncited, &memory_subject] {
        write_statement_rows(&txn, scope(source), SessionId::NONE, row).unwrap();
    }
    txn.commit().unwrap();
}

fn assert_invalid_utf8_offset(
    path: &Path,
    fact: &StatementView,
    source: &EncodeResponse,
    range: (u32, u32),
) {
    let (identity, records) = active_records(path, SPACE, None);
    let db = MetadataDb::open(records).unwrap();
    let txn = db.read_txn().unwrap();
    let memory = MemoryId::from_raw(source.memory_id);
    let subject = source_subject(&txn, memory);
    let mut statement = statement_get(&txn, fact.statement_id.into())
        .unwrap()
        .unwrap();
    statement.id = StatementId::new();
    let SubjectRef::Entity(entity) = statement.subject else {
        panic!("stored fact has no entity subject");
    };

    let interior = range.0 + 2;
    assert!(!EXTRACTED.is_char_boundary(interior as usize));
    let ascii = "x".repeat(EXTRACTED.len());
    let span = EvidenceSpan::new(memory, &ascii, interior, range.1).unwrap();
    let invalid = CanonicalFact::new(
        entity,
        statement.predicate,
        statement.object.clone(),
        vec![span],
    )
    .unwrap();

    with_keys(path, identity, |root, binding| {
        let keys = root.replay_payload_key(binding, subject).unwrap();
        let txn = db.statement_write_txn().unwrap();
        let error = txn
            .create_canonical_statement(
                scope(source),
                SessionId::NONE,
                &statement,
                &invalid,
                &keys,
                brain_metadata::statement::CanonicalOrder::Arrival { at_unix_nanos: 0 },
            )
            .expect_err("refuse an interior offset against stored UTF-8 text");
        assert!(
            matches!(
                error,
                StatementOpError::InvalidArgument("fact citation must align to UTF-8 boundaries")
            ),
            "{error:?}"
        );
        txn.commit().unwrap();
    });
    assert!(statement_get(&db.read_txn().unwrap(), statement.id)
        .unwrap()
        .is_none());
}

#[tokio::test]
async fn fact_has_entity_subject_and_evidence_span() {
    let data = tempfile::tempdir().expect("isolated fact store");
    let path = data.path();
    let provider = Provider::scripted_with_delay(Duration::from_millis(100), |request| {
        let prompt = compose_prompt(request)?;
        if prompt["utterance"] != EXTRACTED {
            return Some(compose_wire::quote_reply(&prompt, vec![]));
        }
        let object = entity_slot(&prompt, EXTRACTED, ENTITY_OBJECT);
        Some(compose_wire::quote_reply(
            &prompt,
            vec![composed_fact(&prompt, EXTRACTED, QUOTE, object)],
        ))
    })
    .await;
    let (server, mut client) = boot(path, &provider).await;
    client.create_space(SPACE, OWNER).await;
    client.create_space(OTHER, OWNER).await;
    let grant = bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD;
    let token = server.mint_with_may_act(
        "svc",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | grant,
        vec![SPACE.namespace.into()],
    );
    let mut schema_client = Client::connect_with_token(&server, &token).await;
    let mut selector = SPACE.act_as(OWNER).unwrap();
    selector.grant = grant;
    let (_, uploaded) = schema_client
        .call(RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: SCHEMA.into(),
            dry_run: false,
            act_as: Some(selector),
            scope: SchemaScope::Space,
        }))
        .await;
    assert!(
        matches!(uploaded, ResponseBody::SchemaUpload(_)),
        "{uploaded:?}"
    );
    drop(schema_client);
    let (_, types) = client
        .call(RequestBody::EntityTypeList(EntityTypeListRequest {
            limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
            cursor: Vec::new(),
            act_as: SPACE.act_as(OWNER),
        }))
        .await;
    let ResponseBody::EntityTypeList(types) = types else {
        panic!("ENTITY_TYPE_LIST failed: {types:?}");
    };
    let participant_type = types
        .items
        .iter()
        .find(|item| item.type_qname == "tenant_fact_receipts:ReviewParticipant")
        .expect("declared review participant type")
        .entity_type_id;
    let subject = client
        .create_entity(SPACE, OWNER, participant_type, ACTOR)
        .await;
    let object = client
        .create_entity(SPACE, OWNER, participant_type, ENTITY_OBJECT)
        .await;
    let authored_source = client.encode(SPACE, OWNER, AUTHORED).await;
    let foreign = client.encode(OTHER, OWNER, "a separate inventory").await;
    settled_inspection(&mut client, authored_source.memory_id).await;
    assert_empty(page(&mut client, SPACE, subject, "", Vec::new()).await);
    server.stop().await;

    let (_, records) = active_records(path, SPACE, None);
    let checkpoint = path.join("before-facts.redb");
    std::fs::copy(&records, &checkpoint).unwrap();
    let (server, mut client) = boot(path, &provider).await;

    let authored =
        authored_claim(&mut client, subject, LABEL_COUNT, authored_source.memory_id).await;
    let ResponseBody::StatementCreate(authored) = authored else {
        panic!("{authored:?}")
    };
    let refused = authored_claim(&mut client, subject, LABEL_COUNT, foreign.memory_id).await;
    assert!(
        matches!(refused, ResponseBody::Error(ref error)
        if error.code == ErrorCodeWire::InvalidArgument
        && error.details.as_ref().and_then(|details| details.field.as_deref()) == Some("evidence")),
        "{refused:?}"
    );
    let withdrawn = authored_claim(
        &mut client,
        subject,
        OBSOLETE_LABEL_COUNT,
        authored_source.memory_id,
    )
    .await;
    let ResponseBody::StatementCreate(withdrawn) = withdrawn else {
        panic!("{withdrawn:?}")
    };
    retract(&server, withdrawn.statement_id).await;
    server.stop().await;

    seed_noncanonical_rows(path, &authored_source, authored.statement_id);
    let (server, mut client) = boot(path, &provider).await;
    let source = client.encode(SPACE, OWNER, EXTRACTED).await;
    let extracted_inspection = settled_inspection(&mut client, source.memory_id).await;
    assert!(
        !extracted_inspection
            .assertion_inspect
            .as_ref()
            .unwrap()
            .assertions()
            .is_empty(),
        "{extracted_inspection:?}"
    );
    let authored_inspection = inspected(&mut client, authored_source.memory_id, true).await;
    let foreign_view = inspect(&mut client, OTHER, source.memory_id, true).await;
    assert!(
        matches!(foreign_view, ResponseBody::Error(ref error) if error.code == ErrorCodeWire::MemoryNotFound),
        "{foreign_view:?}"
    );
    assert_empty(page(&mut client, OTHER, [0; 16], "", Vec::new()).await);
    let facts = two_facts(&mut client, subject).await;
    assert_eq!(two_facts(&mut client, [0; 16]).await, facts);
    let authored_fact = facts
        .iter()
        .find(|row| row.statement_id == authored.statement_id)
        .unwrap();
    let extracted_fact = facts
        .iter()
        .find(|row| row.statement_id != authored.statement_id)
        .unwrap();
    assert_fact(
        authored_fact,
        &authored_source,
        subject,
        StatementObjectWire::Value(StatementValueWire::Integer(3)),
    );
    assert_fact(
        extracted_fact,
        &source,
        subject,
        StatementObjectWire::EntityRef(object),
    );
    let cell = page(&mut client, SPACE, subject, LABEL_COUNT, Vec::new()).await;
    assert_eq!(cell.items.as_slice(), std::slice::from_ref(authored_fact));
    assert!(
        cell.next_cursor.is_empty(),
        "uncited cell rows do not consume lookahead"
    );
    server.stop().await;

    let start = EXTRACTED.find(QUOTE).unwrap() as u32;
    let span = (start, start + QUOTE.len() as u32);
    assert_eq!(&EXTRACTED[span.0 as usize..span.1 as usize], QUOTE);
    assert!(span.0 > 0 && (span.1 as usize) < EXTRACTED.len());
    let authored_postings = fact_postings(path, authored_fact, &authored_source);
    let extracted_postings = fact_postings(path, extracted_fact, &source);
    for (postings, encoded, range, view) in [
        (
            &authored_postings,
            &authored_source,
            (0, AUTHORED.len() as u32),
            &authored_inspection,
        ),
        (&extracted_postings, &source, span, &extracted_inspection),
    ] {
        assert_eq!(
            postings.citations,
            [(MemoryId::from_raw(encoded.memory_id), range.0, range.1)]
        );
        assert!(postings.predicate_posting && postings.subject && postings.evidence);
        assert_inspected_posting(view, postings.predicate, range, true);
    }
    assert_eq!(extracted_postings.object, Some(true));
    assert_invalid_utf8_offset(path, extracted_fact, &source, span);
    let before = stored_sets(path, &[(&source, EXTRACTED)]);
    let set = &before[0].1;
    let projection = extracted_inspection.assertion_inspect.as_ref().unwrap();
    assert_receipt_projection(projection, set);
    assert_eq!(projection.assertions.total(), 1);
    assert!(projection.assertions.next().is_none());
    let [assertion] = projection.assertions() else {
        panic!("expected the assertion that produced the extracted fact");
    };
    assert_eq!(
        assertion.predicate.as_ref().unwrap().resolution,
        brain_core::nodes::PredicateResolution::Declared(extracted_postings.predicate)
    );
    assert_eq!(assertion.span.slice(EXTRACTED).unwrap(), QUOTE);
    assert_eq!(assertion.text.as_ref(), QUOTE);
    let AdmitReceiptView::Completed { outcomes, .. } = &projection.receipt.as_ref().unwrap().admit
    else {
        panic!("expected completed admission");
    };
    assert_eq!(
        outcomes.rows()[0].disposition,
        AdmissionDisposition::Admitted(assertion.assertion_id)
    );

    let calls = provider.completions();
    std::fs::copy(&checkpoint, &records).expect("restore checkpoint before fact publication");
    let (server, mut client) = boot(path, &provider).await;
    assert_eq!(two_facts(&mut client, subject).await, facts);
    let replayed = settled_inspection(&mut client, source.memory_id).await;
    assert_eq!(
        replayed.assertion_inspect,
        extracted_inspection.assertion_inspect
    );
    assert_inspected_posting(&replayed, extracted_postings.predicate, span, true);
    server.stop().await;
    assert_eq!(
        fact_postings(path, authored_fact, &authored_source),
        authored_postings
    );
    assert_eq!(
        fact_postings(path, extracted_fact, &source),
        extracted_postings
    );
    assert_eq!(stored_sets(path, &[(&source, EXTRACTED)]), before);
    assert_eq!(provider.completions(), calls);

    let (server, mut client) = boot(path, &provider).await;
    retract(&server, extracted_fact.statement_id).await;
    let corrected = inspected(&mut client, source.memory_id, true).await;
    assert_eq!(
        corrected.assertion_inspect,
        extracted_inspection.assertion_inspect
    );
    assert_inspected_posting(&corrected, extracted_postings.predicate, span, false);
    let remaining = page(&mut client, SPACE, subject, "", Vec::new()).await;
    assert_eq!(
        remaining.items.as_slice(),
        std::slice::from_ref(authored_fact)
    );
    assert!(remaining.next_cursor.is_empty());
    hard_forget(&mut client, authored_source.memory_id).await;
    assert_empty(page(&mut client, SPACE, subject, "", Vec::new()).await);
    let forgotten = inspect(&mut client, SPACE, authored_source.memory_id, true).await;
    assert!(
        matches!(forgotten, ResponseBody::Error(ref error) if error.code == ErrorCodeWire::MemoryNotFound),
        "{forgotten:?}"
    );
    server.stop().await;
    let forgotten_postings = fact_postings(path, authored_fact, &authored_source);
    assert!(forgotten_postings.citations.is_empty() && !forgotten_postings.evidence);
    let corrected_postings = fact_postings(path, extracted_fact, &source);
    assert!(corrected_postings.citations.is_empty() && !corrected_postings.evidence);
    assert_eq!(corrected_postings.object, Some(false));
    assert_eq!(stored_sets(path, &[(&source, EXTRACTED)]), before);
}

const MIXED: &str = "note: célia approved amber; it counted inf.";
const OVERSIZED: &str = "a backlog of unlabelled entries";
const EMPTY: &str = "a quiet buffer";
const FAILED: &str = "an unavailable inventory";
const EXTRA_CANDIDATES: usize = 7;

async fn retry_client(server: &Server) -> TcpStream {
    let token = server.mint_with_may_act(
        "service",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | bits::STANDARD_SPACE,
        vec![SPACE.namespace.into()],
    );
    let mut client = TcpStream::connect(server.data_plane_addr).await.unwrap();
    for (request, reply) in [
        (
            RequestBody::Hello(HelloPayload {
                client_id: "fact-receipt-fixture".into(),
                protocol_version: brain_protocol::PROTOCOL_VERSION,
                capabilities: HelloCapabilities { streaming: true },
            }),
            Opcode::Welcome,
        ),
        (
            RequestBody::Auth(AuthPayload {
                method: AuthMethod::Token,
                credentials: AuthCredentials::Token(token),
            }),
            Opcode::AuthOk,
        ),
    ] {
        let frame = Frame::new(
            request.opcode().as_u16(),
            support_derived::FLAG_EOS,
            0,
            request.encode(),
        );
        client.write_all(&frame.encode()).await.unwrap();
        assert_eq!(
            support_derived::read_one_frame(&mut client)
                .await
                .header
                .opcode_u16(),
            reply.as_u16()
        );
    }
    client
}

async fn keyed_encode(client: &mut TcpStream, stream: u32, replayed: bool) -> EncodeResponse {
    let (envelope, response) = receipt_support::call(
        client,
        stream,
        RequestBody::Encode(EncodeRequest {
            source_context: None,
            text: MIXED.into(),
            session_id: 0,
            txn_id: None,
            act_as: SPACE.act_as(OWNER),
            wait: WaitMode::Ack,
            allow_duplicates: false,
        }),
        RequestEnvelope {
            idempotency_key: Some([0x43; 16]),
            ..RequestEnvelope::default()
        },
    )
    .await;
    let ResponseBody::Encode(response) = response else {
        panic!("{response:?}")
    };
    assert_eq!(envelope.receipt.replayed, replayed);
    response
}

fn extraction_wal(path: &Path) -> BTreeMap<MemoryId, Vec<Lsn>> {
    let shard = path.join("0");
    let uuid = std::fs::read(shard.join("shard.uuid"))
        .unwrap()
        .try_into()
        .expect("shard UUID");
    let mut writes = BTreeMap::<_, Vec<_>>::new();
    for record in WalReader::open(shard.join("wal"), uuid).unwrap() {
        let record = record.expect("read WAL record");
        if record.kind == WalRecordKind::SpaceDerivation {
            let payload = SpaceDerivationPayload::decode(&record.payload).expect("derivation WAL");
            for entry in payload.entries() {
                if let SpaceDerivationOrigin::Extraction { memory_id } = entry.origin() {
                    writes.entry(memory_id).or_default().push(record.lsn);
                }
            }
        }
    }
    writes
}

fn assert_receipt_projection(projection: &AssertionInspectView, set: &AssertionSetRows) {
    let view = projection.receipt.as_ref().expect("projected receipt");
    assert_eq!(view.schema_generation_id, set.schema_generation_id());
    assert_eq!(
        projection.assertions.total() as usize,
        set.assertions().len()
    );
    for (projected, stored) in projection.assertions().iter().zip(set.rows()) {
        assert_eq!(projected.assertion_id, stored.id());
        assert_eq!(projected.schema_generation_id, set.schema_generation_id());
    }

    let ComposeReceiptView::Completed {
        outcomes: compose, ..
    } = &view.compose
    else {
        panic!("expected completed composition");
    };
    let AdmitReceiptView::Completed {
        outcomes: admit, ..
    } = &view.admit
    else {
        panic!("expected completed admission");
    };
    let StageState::Completed(stored_compose) = set.receipt().compose() else {
        panic!("expected stored composition");
    };
    let StageState::Completed(stored_admit) = set.receipt().admit() else {
        panic!("expected stored admission");
    };

    assert_eq!(compose.total() as usize, stored_compose.outcomes().len());
    assert_eq!(admit.total() as usize, stored_admit.outcomes().len());
    for (returned, total, has_next) in [
        (
            compose.returned(),
            compose.total(),
            compose.next().is_some(),
        ),
        (admit.returned(), admit.total(), admit.next().is_some()),
    ] {
        assert!(returned as usize <= DERIVATION_RECEIPT_MAX_ROWS);
        assert!(returned > 0 || total == 0);
        assert_eq!(has_next, returned < total);
    }
    for (row, stored) in compose.rows().iter().zip(stored_compose.outcomes()) {
        assert_eq!(
            (row.ordinal, &row.outcome),
            (stored.ordinal, &stored.outcome)
        );
    }
    for (row, stored) in admit.rows().iter().zip(stored_admit.outcomes()) {
        assert_eq!(
            (row.ordinal, row.disposition),
            (stored.ordinal, stored.disposition)
        );
    }
    assert!(trace_encoded_len(projection) <= TRACE_MAX_ENCODED_BYTES);
}

async fn failed_extraction(client: &mut Client, lsn: u64) {
    tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let (_, body) = client
                .call(RequestBody::SpaceStatus(SpaceStatusRequest {
                    act_as: SPACE.act_as(OWNER),
                }))
                .await;
            let ResponseBody::SpaceStatus(status) = body else {
                panic!("SPACE_STATUS: {body:?}");
            };
            if let Some(failure) = status
                .latest_failure
                .filter(|failure| failure.write_lsn == lsn)
            {
                assert_eq!(failure.stage, LifecycleStage::Extraction);
                return;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("terminal extraction failure");
}

#[tokio::test]
async fn extraction_receipt_records_every_dropped_candidate() {
    let data = tempfile::tempdir().expect("isolated receipt store");
    let path = data.path();
    let filler = DERIVATION_RECEIPT_MAX_ROWS + 9;
    assert!(filler + 7 < MAX_DERIVATION_CANDIDATES);
    let provider = Provider::scripted_with_delay(Duration::from_millis(100), move |request| {
        let prompt = compose_prompt(request)?;
        let response = match prompt["utterance"].as_str()? {
            MIXED => {
                let object =
                    json!({"literal": {"citation": citation(MIXED, "amber"), "text": "amber"}});
                let accepted = composed_fact(&prompt, MIXED, "célia approved amber", object);
                let mut missing_role = accepted.clone();
                missing_role["id"] = json!(3);
                missing_role["roles"].as_array_mut().unwrap().pop();
                let mut malformed_quantity = accepted.clone();
                malformed_quantity["id"] = json!(4);
                malformed_quantity["circumstances"] = json!([{
                    "slot": "quantity", "value": {"quantity": null}
                }]);
                let mut invalid_quote = accepted.clone();
                invalid_quote["id"] = json!(5);
                invalid_quote["roles"][0]["value"] =
                    json!({"entity": {"quote": "missing source quote"}});
                let mut candidates = vec![
                    accepted,
                    Value::Null,
                    missing_role,
                    malformed_quantity,
                    invalid_quote,
                ];
                candidates.extend(std::iter::repeat_n(Value::Null, filler));
                let mut reply = compose_wire::quote_reply(&prompt, candidates);
                if prompt["followup"] != true {
                    reply["assertions"][3]["circumstances"] =
                        json!([{"kind": "quantity", "value": null}]);
                }
                reply
            }
            OVERSIZED => compose_wire::quote_reply(
                &prompt,
                vec![Value::Null; MAX_DERIVATION_CANDIDATES + EXTRA_CANDIDATES],
            ),
            FAILED => json!({"unexpected": true}),
            _ => compose_wire::quote_reply(&prompt, vec![]),
        };
        Some(response)
    })
    .await;
    let (server, mut client) = boot(path, &provider).await;
    client.create_space(SPACE, OWNER).await;
    let grant = bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD;
    let token = server.mint_with_may_act(
        "svc",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | grant,
        vec![SPACE.namespace.into()],
    );
    let mut schema_client = Client::connect_with_token(&server, &token).await;
    let mut selector = SPACE.act_as(OWNER).unwrap();
    selector.grant = grant;
    let (_, uploaded) = schema_client
        .call(RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: SCHEMA.into(),
            dry_run: false,
            act_as: Some(selector),
            scope: SchemaScope::Space,
        }))
        .await;
    assert!(
        matches!(uploaded, ResponseBody::SchemaUpload(_)),
        "{uploaded:?}"
    );
    assert_empty(page(&mut client, SPACE, [0; 16], "", Vec::new()).await);
    server.stop().await;

    let (_, records) = active_records(path, SPACE, None);
    let checkpoint = path.join("before-receipts.redb");
    std::fs::copy(&records, &checkpoint).unwrap();
    let (server, mut client) = boot(path, &provider).await;
    let mut writer = retry_client(&server).await;
    let mixed = keyed_encode(&mut writer, 1, false).await;
    let mixed_inspection = settled_inspection(&mut client, mixed.memory_id).await;
    let off = inspected(&mut client, mixed.memory_id, false).await;
    assert!(off.assertion_inspect.is_none() && off.diagnostics.is_none());

    let retried = keyed_encode(&mut writer, 3, true).await;
    assert_eq!(retried.memory_id, mixed.memory_id);
    assert_eq!(retried.lsn, mixed.lsn);
    let mixed_view = mixed_inspection.assertion_inspect.unwrap();
    assert_eq!(
        inspected(&mut client, mixed.memory_id, true)
            .await
            .assertion_inspect
            .as_ref(),
        Some(&mixed_view)
    );

    let oversized = client.encode(SPACE, OWNER, OVERSIZED).await;
    failed_extraction(&mut client, oversized.lsn).await;
    let empty = client.encode(SPACE, OWNER, EMPTY).await;
    let empty_view = settled_inspection(&mut client, empty.memory_id)
        .await
        .assertion_inspect
        .unwrap();
    let failed = client.encode(SPACE, OWNER, FAILED).await;
    failed_extraction(&mut client, failed.lsn).await;
    let mut failures = Vec::new();
    for source in [&oversized, &failed] {
        let output = inspected(&mut client, source.memory_id, true).await;
        let view = output.assertion_inspect.expect("terminal failure receipt");
        assert!(view.assertions().is_empty());
        assert!(matches!(
            view.receipt.as_ref().unwrap().compose,
            ComposeReceiptView::Failed(_)
        ));
        failures.push((source.memory_id, view));
    }
    let sources = [(&mixed, MIXED), (&empty, EMPTY)];
    let facts = page(&mut client, SPACE, [0; 16], "", Vec::new()).await;
    assert_eq!(facts.items.len(), 1, "{mixed_view:?}");
    assert!(facts.next_cursor.is_empty(), "{facts:?}");
    let fact = &facts.items[0];
    let subject = client.extracted_entity(SPACE, ACTOR).await.0;
    assert_fact(
        fact,
        &mixed,
        subject,
        StatementObjectWire::Value(StatementValueWire::Text("amber".into())),
    );
    server.stop().await;

    let stored = stored_sets(path, &sources);
    let mixed_set = &stored[0].1;
    assert_receipt_projection(&mixed_view, mixed_set);
    let mut rows = mixed_set.rows();
    assert_eq!(rows.len(), 2);
    let assertion = rows.next().unwrap();
    let open = rows.next().unwrap();
    assert_eq!(
        open.assertion().fallback(),
        &brain_core::nodes::Fallback::Open
    );
    assert_eq!(open.assertion().text(), assertion.assertion().text());
    assert_eq!(open.assertion().span(), assertion.assertion().span());
    assert_eq!(
        assertion.assertion().predicate().unwrap().resolution(),
        brain_core::nodes::PredicateResolution::Declared(
            fact_postings(path, fact, &mixed).predicate
        )
    );
    let StageState::Completed(composed) = mixed_set.receipt().compose() else {
        panic!("expected stored composition");
    };
    let StageState::Completed(admitted) = mixed_set.receipt().admit() else {
        panic!("expected stored admission");
    };
    assert_eq!(composed.outcomes().len(), filler + 5);
    assert_eq!(admitted.outcomes().len(), filler + 5);
    assert_eq!(
        admitted.outcomes()[0].disposition,
        AdmissionDisposition::Admitted(assertion.id())
    );
    for (index, row) in admitted.outcomes().iter().enumerate() {
        assert_eq!(row.ordinal as usize, index + 1);
    }
    assert_eq!(
        admitted.outcomes()[1..5]
            .iter()
            .map(|row| row.disposition)
            .collect::<Vec<_>>(),
        [
            AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                ComposeReason::InvalidSchema
            )),
            AdmissionDisposition::Admitted(open.id()),
            AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                ComposeReason::InvalidSchema
            )),
            AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                ComposeReason::QuoteNotFound
            )),
        ]
    );
    assert!(admitted.diagnostics().iter().any(|diagnostic| {
        diagnostic.ordinal == open.id().ordinal()
            && diagnostic.kind == AdmissionDiagnosticKind::DeclaredRoleMismatch
    }));
    for (compose, admit) in composed.outcomes()[5..]
        .iter()
        .zip(&admitted.outcomes()[5..])
    {
        assert_eq!(
            compose.outcome.refusal().unwrap().reason(),
            ComposeReason::InvalidSchema
        );
        assert_eq!(
            admit.disposition,
            AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                ComposeReason::InvalidSchema
            ))
        );
    }

    assert_receipt_projection(&empty_view, &stored[1].1);
    assert_eq!(empty_view.assertions.total(), 0);
    let empty_receipt = empty_view.receipt.as_ref().unwrap();
    assert!(
        matches!(&empty_receipt.compose, ComposeReceiptView::Completed { outcomes, .. } if outcomes.total() == 0)
    );
    assert!(
        matches!(&empty_receipt.admit, AdmitReceiptView::Completed { outcomes, .. } if outcomes.total() == 0)
    );

    let calls = provider.calls();
    let wal = extraction_wal(path);
    assert_eq!(wal.len(), sources.len() + failures.len());
    for (source, _) in &failures {
        assert_eq!(wal[&MemoryId::from_raw(*source)].len(), 1);
    }
    for ((source, _), (publication_lsn, _)) in sources.iter().zip(&stored) {
        assert_eq!(
            wal[&MemoryId::from_raw(source.memory_id)],
            [*publication_lsn]
        );
    }
    std::fs::copy(&checkpoint, &records).expect("restore checkpoint before generation receipts");
    let (server, mut client) = boot(path, &provider).await;
    for ((source, _), view) in sources.iter().zip([&mixed_view, &empty_view]) {
        assert_eq!(
            settled_inspection(&mut client, source.memory_id)
                .await
                .assertion_inspect
                .as_ref(),
            Some(view)
        );
    }
    for (source, view) in failures {
        assert_eq!(
            inspected(&mut client, source, true).await.assertion_inspect,
            Some(view)
        );
    }
    let replayed = page(&mut client, SPACE, [0; 16], "", Vec::new()).await;
    assert_eq!(replayed.items, facts.items);
    assert_eq!(replayed.next_cursor, facts.next_cursor);
    server.stop().await;
    assert_eq!(stored_sets(path, &sources), stored);
    assert_eq!(extraction_wal(path), wal);
    assert_eq!(provider.calls(), calls);

    let (server, mut client) = boot(path, &provider).await;
    hard_forget(&mut client, mixed.memory_id).await;
    let forgotten = inspect(&mut client, SPACE, mixed.memory_id, true).await;
    assert!(
        matches!(forgotten, ResponseBody::Error(ref error) if error.code == ErrorCodeWire::MemoryNotFound),
        "{forgotten:?}"
    );
    assert_empty(page(&mut client, SPACE, [0; 16], "", Vec::new()).await);
    server.stop().await;
    let db = MetadataDb::open(records).unwrap();
    assert_eq!(
        db.read_txn()
            .unwrap()
            .open_table(SPACE_ASSERTION_SETS_TABLE)
            .unwrap()
            .len()
            .unwrap(),
        1
    );
    drop(db);
    assert_eq!(stored_sets(path, &sources[1..]), stored[1..]);
    assert!(!fact_postings(path, fact, &mixed).evidence);
}
