#![cfg(target_os = "linux")]

#[allow(dead_code, unused_imports)]
mod receipt_support;
#[allow(dead_code, unused_imports)]
mod support_304;
mod support_derived;
mod support_harness;

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

use brain_core::nodes::statement::{CanonicalFact, EvidenceSpan};
use brain_core::{EntityId, MemoryId, PredicateId, SessionId, StatementId, SubjectRef};
use brain_metadata::api_keys::bits;
use brain_metadata::statement::{statement_get, write_statement_rows, StatementOpError};
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::tables::scope::RowScope;
use brain_metadata::tables::statement::{
    STATEMENTS_BY_EVIDENCE_TABLE, STATEMENTS_BY_OBJECT_ENTITY_TABLE,
    STATEMENTS_BY_PREDICATE_ID_TABLE, STATEMENTS_BY_SUBJECT_ID_TABLE,
};
use brain_metadata::{
    read_extraction_receipt, DerivationCandidateKey, ExtractionAttemptStatus as StoredStatus,
    ExtractionCandidateDisposition as StoredDisposition, ExtractionDropReason as StoredReason,
    ExtractionDropStage as StoredStage, ExtractionOverflow, ExtractionReceipt, ExtractionTarget,
    GenerationKeyState, GenerationRootKeys, MetadataDb, MAX_DERIVATION_CANDIDATES,
};
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::RequestEnvelope;
use brain_protocol::ops::memory::{
    trace_encoded_len, ExtractionAttemptStatus, ExtractionCandidateDisposition,
    ExtractionDropReason, ExtractionReceiptView, ExtractionStage, InspectPostingKey,
    TRACE_MAX_ENCODED_BYTES, TRACE_MAX_SECTION_ROWS,
};
use brain_protocol::ops::statement::StatementListResponseFrame;
use brain_protocol::{
    EncodeRequest, EncodeResponse, ErrorCodeWire, EvidenceRefWire, ForgetMode, ForgetRequest,
    Frame, MemoryInspectRequest, MemoryInspectResponse, Opcode, RequestBody, ResponseBody,
    SchemaScope, SchemaUploadRequest, StatementCreateRequest, StatementKindWire,
    StatementListRequest, StatementObjectWire, StatementRetractRequest, StatementValueWire,
    StatementView, WaitMode,
};
use brain_server::config;
use brain_storage::wal::payload::{SpaceDerivationOrigin, SpaceDerivationPayload};
use brain_storage::wal::{Lsn, WalReader, WalRecordKind};
use brain_storage::SpaceIdentity;
use brain_workers::workers::SpaceDerivationInput;
use redb::ReadableTable;
use serde_json::{json, Value};
use support_304::Provider;
use support_derived::{active_records, namespace_paths, Client, Space, PERSON, POLL_DEADLINE};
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
const APPROVED: &str = "brain:approved";
const LABEL_COUNT: &str = "tenant_fact_receipts:label_count";
const OBSOLETE_LABEL_COUNT: &str = "tenant_fact_receipts:obsolete_label_count";
const DECLARED_APPROVED: &str = "tenant_fact_receipts:approved";
const SCHEMA: &str = r#"
namespace tenant_fact_receipts
define predicate label_count { kind: Fact object: Value<number> }
define predicate obsolete_label_count { kind: Fact object: Value<number> }
define predicate approved { kind: Fact object: Any }
"#;

fn entity(name: &str) -> Value {
    json!({"name": name, "type": "brain:Person", "confidence": 0.99})
}

fn claim(actor: &str, verb: &str, object: &str, predicate: &str) -> Value {
    json!({
        "kind": "fact",
        "predicate": predicate,
        "confidence": 0.98,
        "roles": {"actor": actor, "predicate": verb, "object": object},
    })
}

fn scripted_turn(request: &Value) -> Option<&str> {
    request["messages"]
        .as_array()?
        .iter()
        .rev()
        .find_map(|message| {
            let (_, input) = message["content"]
                .as_str()?
                .rsplit_once("Input text:\n```\n")?;
            input.split_once("\n```").map(|(turn, _)| turn)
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
    let server = support_harness::start_with_real_keystore_and_provider(
        data,
        dispatcher,
        ProviderKey {
            namespace: SPACE.namespace,
            provider: "openai",
            base_url: &provider.base_url,
            model: "fixture-chat",
            api_key: "sk-fixture-fact-receipts",
        },
    )
    .await;
    let client = Client::connect(&server, &[SPACE.namespace]).await;
    (server, client)
}

async fn inspect(client: &mut Client, space: Space, source: u128, trace: bool) -> ResponseBody {
    client
        .call(RequestBody::MemoryInspect(MemoryInspectRequest {
            memory_id: source,
            act_as: space.act_as(OWNER),
            trace,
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
                .artifact
                .receipt
                .as_ref()
                .is_some_and(|receipt| receipt.status != ExtractionAttemptStatus::Pending)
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

fn stored_receipts(path: &Path, sources: &[&EncodeResponse]) -> Vec<ExtractionReceipt> {
    let (identity, records) = active_records(path, SPACE, None);
    let db = MetadataDb::open(records).expect("open stopped generation");
    let txn = db.read_txn().unwrap();
    with_keys(path, identity, |root, binding| {
        sources
            .iter()
            .map(|source| {
                let id = MemoryId::from_raw(source.memory_id);
                let subject = source_subject(&txn, id);
                let keys = root
                    .replay_payload_key(binding, subject)
                    .expect("existing source key");
                let receipt = read_extraction_receipt(
                    &txn,
                    identity,
                    scope(source),
                    id,
                    source.lsn,
                    subject,
                    &keys,
                )
                .expect("read receipt by extraction revision")
                .expect("terminal receipt");
                assert_eq!(receipt.revision(), source.lsn);
                assert!(receipt.operation_lsn().raw() > source.lsn);
                for (key, _) in receipt.candidates() {
                    assert_eq!(key.generation(), identity.generation());
                    assert_eq!(key.source(), id);
                    assert_eq!(key.revision(), source.lsn);
                }
                receipt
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
                .get((ns, space, entity, kind, id))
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
        write_statement_rows(&txn, scope(source), SessionId::DEFAULT, row).unwrap();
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
                SessionId::DEFAULT,
                &statement,
                &invalid,
                &keys,
                0,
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
    let provider = Provider::scripted(|request| {
        (scripted_turn(request)? == EXTRACTED).then(|| {
            let mut fact = claim(ACTOR, "approved", ENTITY_OBJECT, DECLARED_APPROVED);
            fact["object_is_entity"] = json!(true);
            json!({"entities": [entity(ACTOR), entity(ENTITY_OBJECT)], "statements": [fact]})
        })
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
    let subject = client.create_entity(SPACE, OWNER, PERSON, ACTOR).await;
    let object = client
        .create_entity(SPACE, OWNER, PERSON, ENTITY_OBJECT)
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
    let before = stored_receipts(path, &[&source]);
    assert!(before[0].candidates().iter().any(|(_, outcome)| {
        *outcome
            == StoredDisposition::Applied(ExtractionTarget::Fact(
                extracted_fact.statement_id.into(),
            ))
    }));
    let projected = extracted_inspection.artifact.receipt.as_ref().unwrap();
    let sample = projected.candidates.as_ref().unwrap();
    assert_eq!(before[0].status(), StoredStatus::Complete);
    assert_eq!(projected.status, ExtractionAttemptStatus::Complete);
    assert_eq!(sample.observed as usize, before[0].candidates().len());
    assert!(!sample.truncated);
    assert_eq!(
        sample
            .rows
            .iter()
            .map(|row| row.candidate_id)
            .collect::<Vec<_>>(),
        before[0]
            .candidates()
            .iter()
            .map(|(key, _)| key.stable_id())
            .collect::<Vec<_>>()
    );

    let calls = provider.completions();
    std::fs::copy(&checkpoint, &records).expect("restore checkpoint before fact publication");
    let (server, mut client) = boot(path, &provider).await;
    assert_eq!(two_facts(&mut client, subject).await, facts);
    let replayed = settled_inspection(&mut client, source.memory_id).await;
    assert_eq!(
        replayed.artifact.receipt,
        extracted_inspection.artifact.receipt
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
    assert_eq!(stored_receipts(path, &[&source]), before);
    assert_eq!(provider.completions(), calls);

    let (server, mut client) = boot(path, &provider).await;
    retract(&server, extracted_fact.statement_id).await;
    let corrected = inspected(&mut client, source.memory_id, true).await;
    assert_eq!(
        corrected.artifact.receipt,
        extracted_inspection.artifact.receipt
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
    assert_eq!(stored_receipts(path, &[&source]), before);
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
            speaker: None,
            text: MIXED.into(),
            session_id: 0,
            txn_id: None,
            occurred_at_unix_nanos: None,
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

fn candidate_key(
    identity: SpaceIdentity,
    source: &EncodeResponse,
    position: u32,
) -> DerivationCandidateKey {
    SpaceDerivationInput::stale(MemoryId::from_raw(source.memory_id))
        .with_extraction_scope(identity.generation(), source.lsn)
        .provider_candidate_key(position)
}

fn stored_drop(stage: StoredStage, reason: StoredReason) -> StoredDisposition {
    StoredDisposition::Dropped { stage, reason }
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

fn assert_sample(view: &ExtractionReceiptView, receipt: &ExtractionReceipt) {
    let sample = view.candidates.as_ref().expect("sampled candidates");
    assert_eq!(sample.observed as usize, receipt.candidates().len());
    assert!(sample.truncated);
    assert!(!sample.rows.is_empty());
    assert!(sample.rows.len() <= TRACE_MAX_SECTION_ROWS);
    assert!(sample.rows.len() < receipt.candidates().len());
    assert!(trace_encoded_len(view) <= TRACE_MAX_ENCODED_BYTES);
    for (row, (key, _)) in sample.rows.iter().zip(receipt.candidates()) {
        assert_eq!(row.candidate_id, key.stable_id());
    }
}

fn assert_projected_drop(
    view: &ExtractionReceiptView,
    key: DerivationCandidateKey,
    stage: ExtractionStage,
    reason: ExtractionDropReason,
) {
    let sample = view.candidates.as_ref().unwrap();
    assert!(
        sample.rows.iter().any(|row| {
            row.candidate_id == key.stable_id()
                && row.disposition == (ExtractionCandidateDisposition::Dropped { stage, reason })
        }),
        "missing {stage:?}/{reason:?} for {key:?}"
    );
}

#[tokio::test]
async fn extraction_receipt_records_every_dropped_candidate() {
    let data = tempfile::tempdir().expect("isolated receipt store");
    let path = data.path();
    let filler = TRACE_MAX_SECTION_ROWS + 9;
    assert!(filler + 7 < MAX_DERIVATION_CANDIDATES);
    let provider = Provider::scripted(move |request| match scripted_turn(request)? {
        MIXED => {
            let accepted = claim(ACTOR, "approved", "amber", APPROVED);
            let mut no_matching_claim = claim(ACTOR, "approved", "amber", "brain:unrecorded");
            no_matching_claim["retract"] = json!(true);
            let mut statements = vec![
                accepted.clone(),
                accepted,
                claim("it", "counted", "inf", "brain:unresolved"),
                claim(ACTOR, "counted", "inf", "brain:tallied"),
                no_matching_claim,
            ];
            statements.extend(std::iter::repeat_n(Value::Null, filler));
            Some(json!({"entities": [entity(ACTOR), null], "statements": statements}))
        }
        OVERSIZED => Some(
            json!({"entities": vec![Value::Null; MAX_DERIVATION_CANDIDATES + EXTRA_CANDIDATES]}),
        ),
        FAILED => Some(json!({"unexpected": true})),
        _ => None,
    })
    .await;
    let (server, mut client) = boot(path, &provider).await;
    client.create_space(SPACE, OWNER).await;
    assert_empty(page(&mut client, SPACE, [0; 16], "", Vec::new()).await);
    server.stop().await;

    let (identity, records) = active_records(path, SPACE, None);
    let checkpoint = path.join("before-receipts.redb");
    std::fs::copy(&records, &checkpoint).unwrap();
    let (server, mut client) = boot(path, &provider).await;
    let mut writer = retry_client(&server).await;
    let mixed = keyed_encode(&mut writer, 1, false).await;
    let mixed_inspection = settled_inspection(&mut client, mixed.memory_id).await;
    let off = inspected(&mut client, mixed.memory_id, false).await;
    assert!(off.artifact.receipt.is_none() && off.diagnostics.is_none());

    let retried = keyed_encode(&mut writer, 3, true).await;
    assert_eq!(retried.memory_id, mixed.memory_id);
    assert_eq!(retried.lsn, mixed.lsn);
    let mixed_view = mixed_inspection.artifact.receipt.unwrap();
    assert_eq!(
        inspected(&mut client, mixed.memory_id, true)
            .await
            .artifact
            .receipt
            .as_ref(),
        Some(&mixed_view)
    );

    let oversized = client.encode(SPACE, OWNER, OVERSIZED).await;
    let absent = client.encode(SPACE, OWNER, EMPTY).await;
    let failed = client.encode(SPACE, OWNER, FAILED).await;
    let sources = [&mixed, &oversized, &absent, &failed];
    let mut projections = vec![mixed_view];
    for source in &sources[1..] {
        projections.push(
            settled_inspection(&mut client, source.memory_id)
                .await
                .artifact
                .receipt
                .unwrap(),
        );
    }
    let facts = page(&mut client, SPACE, [0; 16], "", Vec::new()).await;
    assert_eq!(facts.items.len(), 1);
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

    let stored = stored_receipts(path, &sources);
    let complete = &stored[0];
    assert_eq!(complete.status(), StoredStatus::Complete);
    assert_eq!(complete.overflow(), ExtractionOverflow::None);
    let StoredDisposition::Applied(ExtractionTarget::Entity(entity_id)) =
        complete.candidates()[0].1
    else {
        panic!(
            "the fixture's named entity was not applied: {:?}",
            complete.candidates()[0]
        );
    };
    assert_eq!(entity_id, EntityId::from_bytes(subject));
    let mut expected = vec![
        StoredDisposition::Applied(ExtractionTarget::Entity(entity_id)),
        stored_drop(StoredStage::Parse, StoredReason::InvalidShape),
        StoredDisposition::Applied(ExtractionTarget::Fact(fact.statement_id.into())),
        stored_drop(StoredStage::Dedup, StoredReason::Duplicate),
        stored_drop(StoredStage::Resolve, StoredReason::UnknownEntity),
        stored_drop(StoredStage::Normalize, StoredReason::InvalidValue),
        stored_drop(StoredStage::Apply, StoredReason::UnknownPredicate),
    ];
    expected.extend(std::iter::repeat_n(
        stored_drop(StoredStage::Parse, StoredReason::InvalidShape),
        filler,
    ));
    let keyed = |source, dispositions: Vec<_>| {
        dispositions
            .into_iter()
            .enumerate()
            .map(|(i, disposition)| (candidate_key(identity, source, i as u32), disposition))
            .collect::<Vec<_>>()
    };
    assert_eq!(complete.candidates(), keyed(&mixed, expected));
    assert_eq!(projections[0].status, ExtractionAttemptStatus::Complete);
    assert_eq!(projections[0].overflow_count, None);
    assert_sample(&projections[0], complete);
    let mut examined = complete.candidates().len() as u64;
    let totals = projections[0]
        .stage_totals
        .as_ref()
        .expect("terminal totals");
    assert_eq!(totals.observed, 5);
    assert!(!totals.truncated);
    assert_eq!(totals.rows.len(), 5);
    for (total, (stage, dropped)) in totals.rows.iter().zip([
        (ExtractionStage::Parse, filler as u64 + 1),
        (ExtractionStage::Resolve, 1),
        (ExtractionStage::Normalize, 1),
        (ExtractionStage::Dedup, 1),
        (ExtractionStage::Apply, 1),
    ]) {
        assert_eq!(
            (total.stage, total.examined, total.dropped),
            (stage, examined, dropped)
        );
        examined -= dropped;
    }
    assert_eq!(
        examined, 2,
        "only the named entity and the fact were applied"
    );
    for (position, stage, reason) in [
        (
            1,
            ExtractionStage::Parse,
            ExtractionDropReason::InvalidShape,
        ),
        (3, ExtractionStage::Dedup, ExtractionDropReason::Duplicate),
        (
            4,
            ExtractionStage::Resolve,
            ExtractionDropReason::UnknownEntity,
        ),
        (
            5,
            ExtractionStage::Normalize,
            ExtractionDropReason::InvalidValue,
        ),
        (
            6,
            ExtractionStage::Apply,
            ExtractionDropReason::UnknownPredicate,
        ),
    ] {
        assert_projected_drop(
            &projections[0],
            candidate_key(identity, &mixed, position),
            stage,
            reason,
        );
    }

    assert_eq!(stored[1].status(), StoredStatus::Complete);
    assert_eq!(
        stored[1].overflow(),
        ExtractionOverflow::Counted(EXTRA_CANDIDATES as u64)
    );
    assert_eq!(
        stored[1].candidates(),
        keyed(
            &oversized,
            vec![
                stored_drop(StoredStage::Parse, StoredReason::InvalidShape);
                MAX_DERIVATION_CANDIDATES
            ]
        )
    );
    assert_eq!(projections[1].status, ExtractionAttemptStatus::Incomplete);
    assert_eq!(projections[1].overflow_count, Some(EXTRA_CANDIDATES as u64));
    assert_sample(&projections[1], &stored[1]);
    let admitted = MAX_DERIVATION_CANDIDATES as u64;
    let overflow_totals = projections[1].stage_totals.as_ref().unwrap();
    assert_eq!(overflow_totals.rows.len(), 1);
    let total = overflow_totals.rows[0];
    assert_eq!(
        (total.stage, total.examined, total.dropped),
        (ExtractionStage::Parse, admitted, admitted)
    );
    assert!(projections[1]
        .candidates
        .as_ref()
        .unwrap()
        .rows
        .iter()
        .all(|row| {
            row.disposition
                == (ExtractionCandidateDisposition::Dropped {
                    stage: ExtractionStage::Parse,
                    reason: ExtractionDropReason::InvalidShape,
                })
        }));

    for (index, status, projected) in [
        (
            2,
            StoredStatus::NoModelOutput,
            ExtractionAttemptStatus::NoModelOutput,
        ),
        (3, StoredStatus::Failed, ExtractionAttemptStatus::Failed),
    ] {
        assert_eq!(stored[index].status(), status);
        assert_eq!(stored[index].overflow(), ExtractionOverflow::None);
        assert!(stored[index].candidates().is_empty());
        assert_eq!(projections[index].status, projected);
        assert_eq!(projections[index].overflow_count, None);
        assert!(projections[index].candidates.is_none());
    }

    let calls = provider.calls();
    let wal = extraction_wal(path);
    assert_eq!(wal.len(), sources.len());
    for (source, receipt) in sources.iter().zip(&stored) {
        assert_eq!(
            wal[&MemoryId::from_raw(source.memory_id)],
            [receipt.operation_lsn()]
        );
    }
    std::fs::copy(&checkpoint, &records).expect("restore checkpoint before generation receipts");
    let (server, mut client) = boot(path, &provider).await;
    for (source, view) in sources.iter().zip(&projections) {
        assert_eq!(
            settled_inspection(&mut client, source.memory_id)
                .await
                .artifact
                .receipt
                .as_ref(),
            Some(view)
        );
    }
    let replayed = page(&mut client, SPACE, [0; 16], "", Vec::new()).await;
    assert_eq!(replayed.items, facts.items);
    assert_eq!(replayed.next_cursor, facts.next_cursor);
    server.stop().await;
    assert_eq!(stored_receipts(path, &sources), stored);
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
        support_derived::table_rows(&db, "__space_extraction_candidate_receipts"),
        3
    );
    drop(db);
    assert_eq!(stored_receipts(path, &sources[1..]), stored[1..]);
    assert!(!fact_postings(path, fact, &mixed).evidence);
}
