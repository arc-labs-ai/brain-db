//! What exact-space GRAPH_FETCH exports and how it pages: one row per node or
//! edge, every fact its own edge with a readable predicate and its state, no
//! entity joined to itself, the validity filter, and `limit` rows per page
//! with no row on two pages. Fixtures span a team chat, a clinic note and a
//! warehouse log.

#![cfg(target_os = "linux")]

use brain_metadata::StatementWriteTransaction;
use std::collections::BTreeSet;
use std::num::NonZeroU64;
use std::sync::Arc;

use brain_core::{
    EdgeKindRef, EntityId, EntityKind, EvidenceRef, ExtractorId, MemoryId, MemoryKind, NodeRef,
    Polarity, SessionId, SpaceId, Statement, StatementId, StatementKind, StatementObject,
    StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits::FULL;
use brain_metadata::entity::ops::{put_assertion_entity, MentionWrite, OPEN_ASSERTION_ENTITY_TYPE};
use brain_metadata::schema::predicate::OpenPredicateName;
use brain_metadata::tables::edge::{
    link, zero_disambiguator, EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE,
};
use brain_metadata::tables::entity_mention::{
    fixture_entity_keys, AttributeIntent, MentionPayload, FIXTURE_SUBJECT,
};
use brain_metadata::tables::memory::{
    memory_scope_index_put, MemoryMetadata, MemoryVersion, MEMORIES_TABLE,
};
use brain_metadata::{InMemoryEntityKeys, RowScope, SpacePlacements};
use brain_ops::{NativeSpaceRead, OpError};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::shared::enums::ClaimStateWire;
use brain_protocol::{
    GraphEdgeKindWire, GraphFetchRequest, GraphFetchResponseFrame, ValidityFilterWire,
};
use brain_storage::SpaceGenerationPaths;

#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");
}

use published_space::PublishedSpace;

struct MockDispatcher;

impl Dispatcher for MockDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            let mut v = [0.0f32; VECTOR_DIM];
            for (i, byte) in text.as_bytes().iter().enumerate() {
                v[i % VECTOR_DIM] += f32::from(*byte) / 255.0;
            }
            Ok(v)
        })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move {
            let mut out = Vec::with_capacity(texts.len());
            for t in texts {
                out.push(self.embed(t).await?);
            }
            Ok(out)
        })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0xAB; 16]
    }
}

const SPACE: &str = "rows";

fn records(fixture: &PublishedSpace, space: SpaceId) -> redb::Database {
    let stores = &fixture.context_for(space).executor.stores;
    let catalog = stores.catalog();
    let locator = catalog.lookup(fixture.namespace()).unwrap();
    let tenant = stores.get(fixture.namespace()).unwrap();
    let placement = SpacePlacements::new(tenant.db(), locator.uuid(), NonZeroU64::MIN)
        .unwrap()
        .lookup(space)
        .unwrap()
        .unwrap();
    let paths = SpaceGenerationPaths::new(
        catalog.shard_root(),
        &locator,
        placement.intent().identity(),
    )
    .unwrap();
    redb::Database::open(paths.records()).unwrap()
}

fn read(fixture: &PublishedSpace, body: RequestBody) -> Result<ResponseBody, OpError> {
    let space = fixture.space(SPACE);
    let request = NativeSpaceRead::prepare(&fixture.caller(space, FULL), body)?;
    let resident = fixture.read(space);
    resident.with_scoped_snapshot(
        |error| OpError::Internal(error.to_string()),
        |txn, scope| request.read(txn, scope, resident.identity(), &fixture_entity_keys()),
    )
}

fn fetch(fixture: &PublishedSpace, req: GraphFetchRequest) -> GraphFetchResponseFrame {
    match read(fixture, RequestBody::GraphFetch(req)).unwrap() {
        ResponseBody::GraphFetch(page) => page,
        other => panic!("expected GraphFetch, got {other:?}"),
    }
}

fn request(limit: u32, cursor: Vec<u8>) -> GraphFetchRequest {
    GraphFetchRequest {
        limit,
        cursor,
        include_statements: true,
        include_memories: true,
        include_memory_edges: true,
        include_tombstoned: false,
        validity: ValidityFilterWire::Any,
        act_as: None,
    }
}

fn seed_entity(
    txn: &redb::WriteTransaction,
    keys: &InMemoryEntityKeys,
    scope: RowScope,
    id: EntityId,
    name: &str,
    kind: &str,
) {
    let mention = MentionWrite {
        subject: Some(FIXTURE_SUBJECT),
        session: SessionId::NONE,
        memory_id: MemoryId::from_raw(1),
        recorded_at_unix_nanos: 1,
        payload: MentionPayload::new(name, AttributeIntent::Set(Vec::new())),
    };
    put_assertion_entity(
        txn,
        keys,
        scope,
        id,
        OPEN_ASSERTION_ENTITY_TYPE,
        EntityKind::new(kind).as_ref(),
        &mention,
    )
    .unwrap();
}

struct Fact<'a> {
    subject: EntityId,
    base_form: &'a str,
    object: StatementObject,
    valid_to: Option<u64>,
}

fn seed_fact(txn: &StatementWriteTransaction, scope: RowScope, fact: Fact<'_>) -> StatementId {
    let name = OpenPredicateName::new(fact.base_form, "a sense");
    let predicate = brain_metadata::schema::predicate::predicate_intern_or_get(
        txn,
        brain_metadata::tables::scope::DeclScope::base(published_space::NAMESPACE_NAME),
        name.as_str(),
        1,
        1,
    )
    .unwrap();
    store(
        txn,
        scope,
        StatementKind::Fact,
        fact.subject,
        predicate,
        fact.object,
        fact.valid_to,
    )
}

/// One claim on a single-valued, stateful predicate: a second value for the
/// same subject disagrees with the first, and the cell is contested.
fn seed_single_valued(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    subject: EntityId,
    name: &str,
    value: &str,
) -> StatementId {
    let predicate = brain_metadata::schema::predicate::predicate_intern(
        txn,
        brain_metadata::tables::scope::DeclScope::base(published_space::NAMESPACE_NAME),
        name,
        Some(StatementKind::Preference),
        2,
        1,
        "",
        true,
        1,
    )
    .unwrap();
    let value = StatementObject::Value(StatementValue::Text(value.into()));
    store(
        txn,
        scope,
        StatementKind::Preference,
        subject,
        predicate,
        value,
        None,
    )
}

fn store(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    kind: StatementKind,
    subject: EntityId,
    predicate: brain_core::PredicateId,
    object: StatementObject,
    valid_to: Option<u64>,
) -> StatementId {
    let mut stmt = Statement::new_root(
        StatementId::new(),
        kind,
        SubjectRef::Entity(subject),
        predicate,
        object,
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.95,
        EvidenceRef::default(),
        ExtractorId::from(0),
        1,
        1,
    );
    stmt.valid_to_unix_nanos = valid_to;
    brain_metadata::statement::crud::statement_create(txn, scope, SessionId::NONE, &stmt, 1)
        .unwrap()
}

/// The ids of a fixture's rows, by role.
struct Seeded {
    fixture: PublishedSpace,
    priya: EntityId,
    clinic: EntityId,
    warehouse: EntityId,
    works_at: StatementId,
    manages: StatementId,
    name_of_self: StatementId,
    contested_dose: StatementId,
    other_dose: StatementId,
    expired: StatementId,
}

fn seed() -> Seeded {
    let fixture = PublishedSpace::new(Arc::new(MockDispatcher), &[SPACE]);
    let space = fixture.space(SPACE);
    let db = records(&fixture, space);
    let txn = StatementWriteTransaction::begin(&db, None).unwrap();
    let scope = RowScope::new(fixture.namespace(), space);
    // One graph member published at the next WAL position: reads see only
    // published versions.
    txn.begin_fixture_graph(scope);
    let keys = fixture_entity_keys();
    let priya = EntityId::from_bytes([1; 16]);
    let clinic = EntityId::from_bytes([2; 16]);
    let warehouse = EntityId::from_bytes([3; 16]);
    seed_entity(&txn, &keys, scope, priya, "Priya", "person");
    seed_entity(
        &txn,
        &keys,
        scope,
        clinic,
        "Northside Clinic",
        "organization",
    );
    seed_entity(&txn, &keys, scope, warehouse, "Warehouse B", "place");
    let entity = |id| StatementObject::Entity(id);
    let text = |s: &str| StatementObject::Value(StatementValue::Text(s.into()));
    let fact = |subject, base_form, object, valid_to| Fact {
        subject,
        base_form,
        object,
        valid_to,
    };
    // Team chat: two facts join one pair of entities.
    let works_at = seed_fact(&txn, scope, fact(priya, "works at", entity(clinic), None));
    let manages = seed_fact(&txn, scope, fact(priya, "manages", entity(clinic), None));
    // A name fact whose object resolved to its own subject.
    let name_of_self = seed_fact(&txn, scope, fact(priya, "name", entity(priya), None));
    // Clinic note: two doses on a single-valued field disagree; both stay
    // visible, each with its contested state.
    let contested_dose = seed_single_valued(&txn, scope, clinic, "dose", "20 mg");
    let other_dose = seed_single_valued(&txn, scope, clinic, "dose", "10 mg");
    // Warehouse log: a reading that stopped holding at t=100.
    let expired = seed_fact(
        &txn,
        scope,
        fact(warehouse, "temperature", text("4 C"), Some(100)),
    );

    for (slot, mentions) in [(1u64, vec![priya, clinic]), (2, vec![warehouse])] {
        let id = MemoryId::pack(fixture.namespace().raw(), slot, 1);
        let row = MemoryMetadata::new_active(
            id,
            fixture.namespace(),
            space,
            SessionId::NONE,
            slot,
            1,
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0xAB; 16],
            1.0,
            4,
            1,
        );
        MemoryVersion::write_head(&txn, &mut txn.open_table(MEMORIES_TABLE).unwrap(), &row)
            .unwrap();
        memory_scope_index_put(
            &txn,
            scope.namespace_id,
            scope.space_id_bytes,
            id.to_be_bytes(),
        )
        .unwrap();
        brain_metadata::tables::memory_payload::put_text_self_scoped(
            &txn,
            Some(&keys),
            id,
            b"note",
        )
        .unwrap();
        for entity in mentions {
            link(
                &mut txn.open_table(EDGES_TABLE).unwrap(),
                &mut txn.open_table(EDGES_REVERSE_TABLE).unwrap(),
                NodeRef::Memory(id),
                EdgeKindRef::Mentions,
                NodeRef::Entity(entity),
                zero_disambiguator(),
                &EdgeData::new(1.0, 0, 0, 1),
            )
            .unwrap();
        }
    }
    txn.commit_fixture_graph(scope, 1, &keys);
    Seeded {
        fixture,
        priya,
        clinic,
        warehouse,
        works_at,
        manages,
        name_of_self,
        contested_dose,
        other_dose,
        expired,
    }
}

fn statement_of(edge: &brain_protocol::GraphEdge) -> Option<[u8; 16]> {
    edge.statement.as_ref().map(|s| s.statement_id)
}

#[test]
fn every_fact_between_one_pair_is_its_own_edge_with_a_readable_predicate() {
    let s = seed();
    let page = fetch(&s.fixture, request(500, Vec::new()));
    let facts: Vec<_> = page
        .edges
        .iter()
        .filter(|e| e.kind == GraphEdgeKindWire::Fact as u8)
        .collect();
    assert_eq!(facts.len(), 2, "{facts:?}");
    for (id, label) in [(s.works_at, "works_at"), (s.manages, "manages")] {
        let edge = facts
            .iter()
            .find(|e| statement_of(e) == Some(id.to_bytes()))
            .expect("one edge per fact");
        assert_eq!(
            (edge.from_id, edge.to_id),
            (s.priya.to_bytes(), s.clinic.to_bytes())
        );
        assert_eq!(edge.label, label, "readable stem, not the digest name");
        let reference = edge.statement.as_ref().unwrap();
        assert!(
            reference.predicate.contains("--"),
            "the registry id stays available"
        );
        assert_eq!(reference.state, ClaimStateWire::Current);
    }
}

#[test]
fn a_fact_whose_object_is_its_subject_is_a_statement_not_a_self_loop() {
    let s = seed();
    let page = fetch(&s.fixture, request(500, Vec::new()));
    assert!(
        page.edges.iter().all(|e| e.from_id != e.to_id),
        "no self-loop"
    );
    let node = page
        .nodes
        .iter()
        .find(|n| n.id == s.name_of_self.to_bytes())
        .expect("the self fact is a statement node");
    assert_eq!(node.label, "name: Priya");
    assert!(page
        .edges
        .iter()
        .any(|e| e.kind == GraphEdgeKindWire::HasStatement as u8
            && e.from_id == s.priya.to_bytes()
            && e.to_id == s.name_of_self.to_bytes()));
}

#[test]
fn contested_claims_are_exported_with_their_state() {
    let s = seed();
    let page = fetch(&s.fixture, request(500, Vec::new()));
    for (id, label) in [
        (s.contested_dose, "dose: 20 mg"),
        (s.other_dose, "dose: 10 mg"),
    ] {
        let dose = page
            .nodes
            .iter()
            .find(|n| n.id == id.to_bytes())
            .expect("a contested value is exported");
        assert_eq!(dose.state, Some(ClaimStateWire::Contested));
        assert_eq!(dose.label, label);
        let edge = page
            .edges
            .iter()
            .find(|e| e.to_id == id.to_bytes())
            .expect("its has_statement edge");
        assert_eq!(
            edge.statement.as_ref().unwrap().state,
            ClaimStateWire::Contested
        );
    }
}

#[test]
fn entity_nodes_carry_their_open_kind() {
    let s = seed();
    let page = fetch(&s.fixture, request(500, Vec::new()));
    for (id, kind) in [
        (s.priya, "person"),
        (s.clinic, "organization"),
        (s.warehouse, "place"),
    ] {
        let node = page.nodes.iter().find(|n| n.id == id.to_bytes()).unwrap();
        assert_eq!(node.entity_kind.as_deref(), Some(kind));
        assert_eq!(
            node.type_qname, None,
            "an open-type entity names no declared type"
        );
    }
}

#[test]
fn a_validity_filter_drops_facts_that_no_longer_hold() {
    let s = seed();
    let all = fetch(&s.fixture, request(500, Vec::new()));
    assert!(all.nodes.iter().any(|n| n.id == s.expired.to_bytes()));
    let mut later = request(500, Vec::new());
    later.validity = ValidityFilterWire::AsOf { at_unix_nanos: 150 };
    let page = fetch(&s.fixture, later);
    assert!(page.nodes.iter().all(|n| n.id != s.expired.to_bytes()));
    assert!(
        page.nodes
            .iter()
            .any(|n| n.id == s.contested_dose.to_bytes()),
        "undated facts hold at every time"
    );

    let mut empty = request(500, Vec::new());
    empty.validity = ValidityFilterWire::Window {
        from_unix_nanos: Some(9),
        to_unix_nanos: Some(9),
    };
    assert!(read(&s.fixture, RequestBody::GraphFetch(empty)).is_err());
}

#[test]
fn pages_hold_at_most_limit_rows_and_no_row_twice() {
    let s = seed();
    let whole = fetch(&s.fixture, request(500, Vec::new()));
    assert!(whole.next_cursor.is_empty());
    let whole_rows = whole.nodes.len() + whole.edges.len();
    for limit in [1u32, 2, 3, 7] {
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let mut cursor = Vec::new();
        for _ in 0..=whole_rows {
            let page = fetch(&s.fixture, request(limit, cursor));
            assert!(page.nodes.len() + page.edges.len() <= limit as usize);
            nodes.extend(page.nodes.iter().map(|n| n.id));
            edges.extend(
                page.edges
                    .iter()
                    .map(|e| (e.from_id, e.to_id, e.kind, statement_of(e))),
            );
            cursor = page.next_cursor;
            if cursor.is_empty() {
                break;
            }
        }
        assert!(cursor.is_empty(), "limit {limit}: paging did not end");
        assert_eq!(
            nodes.len() + edges.len(),
            whole_rows,
            "limit {limit}: a row repeated or was lost"
        );
        let node_set: BTreeSet<_> = nodes.iter().copied().collect();
        assert_eq!(node_set, whole.nodes.iter().map(|n| n.id).collect());
        let edge_set: BTreeSet<_> = edges.iter().copied().collect();
        assert_eq!(
            edge_set.len(),
            edges.len(),
            "limit {limit}: an edge repeated"
        );
    }
}
