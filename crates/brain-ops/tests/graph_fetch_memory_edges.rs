//! Memory-edge projection and cursor semantics for exact-space GRAPH_FETCH.

#![cfg(target_os = "linux")]

use brain_metadata::StatementWriteTransaction;
use std::num::NonZeroU64;
use std::sync::Arc;

use brain_core::{
    EdgeKind, EdgeKindRef, Entity, EntityId, EvidenceRef, ExtractorId, MemoryId, MemoryKind,
    NodeRef, Polarity, SessionId, SpaceId, Statement, StatementId, StatementKind, StatementObject,
    StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits::FULL;
use brain_metadata::entity::ops::{entity_put_named, normalize_name};
use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use brain_metadata::{InMemoryEntityKeys, RowScope, SpacePlacements};
use brain_ops::{NativeSpaceRead, OpError};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_storage::SpaceGenerationPaths;

#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");
}

use published_space::PublishedSpace;

use brain_metadata::tables::edge::{
    link, zero_disambiguator, EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE,
};
use brain_metadata::tables::memory::{MemoryMetadata, MemoryVersion, MEMORIES_TABLE};
use brain_protocol::{GraphEdge, GraphFetchRequest, GraphFetchResponseFrame};
use std::collections::BTreeSet;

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

fn seed_entity(
    txn: &redb::WriteTransaction,
    keys: &InMemoryEntityKeys,
    scope: RowScope,
    id: EntityId,
    name: &str,
) {
    let person =
        brain_metadata::test_support::fixture_entity_type(txn, scope.namespace_id, "Person");
    let entity = Entity::new_active(id, person, name.to_owned(), normalize_name(name), 1);
    entity_put_named(
        txn,
        keys,
        scope,
        &entity,
        Some(FIXTURE_SUBJECT),
        SessionId::NONE,
        MemoryId::from_raw(1),
        1,
    )
    .unwrap();
}

fn seed_statement(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    subject: EntityId,
    text: &str,
) -> StatementId {
    let predicate = brain_metadata::schema::predicate::predicate_intern_or_get(
        txn,
        brain_metadata::tables::scope::DeclScope::base(published_space::NAMESPACE_NAME),
        "role",
        1,
        1,
    )
    .unwrap();
    brain_metadata::statement::crud::statement_create(
        txn,
        scope,
        SessionId::NONE,
        &Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text(text.into())),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.95,
            EvidenceRef::default(),
            ExtractorId::from(0),
            1,
            1,
        ),
        1,
    )
    .unwrap()
}

fn read(
    fixture: &PublishedSpace,
    space: SpaceId,
    body: RequestBody,
) -> Result<ResponseBody, OpError> {
    let request = NativeSpaceRead::prepare(&fixture.caller(space, FULL), body)?;
    let resident = fixture.read(space);
    resident.with_scoped_snapshot(
        |error| OpError::Internal(error.to_string()),
        |txn, scope| request.read(txn, scope, resident.identity(), &fixture_entity_keys()),
    )
}

const SPACE: &str = "deploy";

fn mem(fixture: &PublishedSpace, slot: u64) -> MemoryId {
    MemoryId::pack(fixture.namespace().raw(), slot, 1)
}

fn build_fixture() -> PublishedSpace {
    let fixture = PublishedSpace::new(Arc::new(MockDispatcher), &[SPACE]);
    let space = fixture.space(SPACE);
    let db = records(&fixture, space);
    let txn = brain_metadata::StatementWriteTransaction::begin(&db, None).unwrap();
    let scope = RowScope::new(fixture.namespace(), space);
    // One graph member published at the next WAL position: reads see only
    // published versions.
    txn.begin_fixture_graph(scope);
    let keys = fixture_entity_keys();
    let alpha = EntityId::from_bytes([1; 16]);
    let beta = EntityId::from_bytes([2; 16]);
    for (id, name, role) in [(alpha, "Alpha", "lead"), (beta, "Beta", "ic")] {
        seed_entity(&txn, &keys, scope, id, name);
        seed_statement(&txn, scope, id, role);
    }

    for (slot, text) in [
        (M1, "the deploy pipeline runs on merge"),
        (M2, "the deploy pipeline is triggered by a merge"),
        (M3, "the deploy pipeline was rewritten last quarter"),
        (M4, "beta owns the release checklist"),
        (M5, "an unmentioned note about pipelines"),
    ] {
        let id = mem(&fixture, slot);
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
            text.len() as u32,
            1,
        );
        MemoryVersion::write_head(&txn, &mut txn.open_table(MEMORIES_TABLE).unwrap(), &row)
            .unwrap();
        brain_metadata::tables::memory::memory_scope_index_put(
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
            text.as_bytes(),
        )
        .unwrap();
    }
    for (slot, entity) in [(M1, alpha), (M2, alpha), (M3, alpha), (M4, beta)] {
        link_edge(
            &txn,
            NodeRef::Memory(mem(&fixture, slot)),
            EdgeKindRef::Mentions,
            NodeRef::Entity(entity),
        );
    }
    for (from, kind, to) in [
        (M1, EdgeKind::SimilarTo, M2),
        (M1, EdgeKind::SimilarTo, M5),
        (M2, EdgeKind::FollowedBy, M3),
        (M3, EdgeKind::Caused, M4),
    ] {
        link_edge(
            &txn,
            NodeRef::Memory(mem(&fixture, from)),
            EdgeKindRef::Builtin(kind),
            NodeRef::Memory(mem(&fixture, to)),
        );
    }
    txn.commit_fixture_graph(scope, 1, &keys);
    fixture
}

fn link_edge(txn: &redb::WriteTransaction, from: NodeRef, kind: EdgeKindRef, to: NodeRef) {
    let data = EdgeData::new(
        0.9,
        brain_metadata::tables::edge::origin::AUTO_DERIVED,
        brain_metadata::tables::edge::derived_by::SIMILARITY_WORKER,
        1_700_000_000_000_000_000,
    );
    link(
        &mut txn.open_table(EDGES_TABLE).unwrap(),
        &mut txn.open_table(EDGES_REVERSE_TABLE).unwrap(),
        from,
        kind,
        to,
        zero_disambiguator(),
        &data,
    )
    .unwrap();
}

fn fetch(fix: &PublishedSpace, req: GraphFetchRequest) -> GraphFetchResponseFrame {
    match read(fix, fix.space(SPACE), RequestBody::GraphFetch(req)).unwrap() {
        ResponseBody::GraphFetch(page) => page,
        other => panic!("expected GraphFetch, got {other:?}"),
    }
}

// The five memories. M1..M3 mention Alpha, M4 mentions Beta, M5 mentions
// nothing — it is reachable only as the far endpoint of a memory edge.
const M1: u64 = 1;
const M2: u64 = 2;
const M3: u64 = 3;
const M4: u64 = 4;
const M5: u64 = 5;

// Wire kind bytes under test (mirror `GraphEdgeKindWire`).
const KIND_MENTIONS: u8 = 3;
const KIND_CAUSED: u8 = 4;
const KIND_FOLLOWED_BY: u8 = 5;
const KIND_SIMILAR_TO: u8 = 7;

fn fetch_request(limit: u32, cursor: Vec<u8>, memory_edges: bool) -> GraphFetchRequest {
    GraphFetchRequest {
        limit,
        cursor,
        include_statements: false,
        include_memories: true,
        include_memory_edges: memory_edges,
        include_tombstoned: false,
        validity: brain_protocol::ValidityFilterWire::Any,
        act_as: None,
    }
}

fn edge_set(frame: &GraphFetchResponseFrame) -> BTreeSet<([u8; 16], [u8; 16], u8)> {
    frame
        .edges
        .iter()
        .map(|e| (e.from_id, e.to_id, e.kind))
        .collect()
}

fn node_set(frame: &GraphFetchResponseFrame) -> BTreeSet<[u8; 16]> {
    frame.nodes.iter().map(|n| n.id).collect()
}

fn find(frame: &GraphFetchResponseFrame, kind: u8) -> Vec<&GraphEdge> {
    frame.edges.iter().filter(|e| e.kind == kind).collect()
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

/// With the flag off the export carries only the four typed-graph edge
/// bytes; every memory of the space is still a node.
#[test]
fn flag_off_emits_no_memory_edges() {
    let fix = build_fixture();

    let page = fetch(&fix, fetch_request(500, Vec::new(), false));

    assert!(
        page.edges.iter().all(|e| e.kind <= KIND_MENTIONS),
        "flag off must not emit builtin edge kinds; got {:?}",
        page.edges.iter().map(|e| e.kind).collect::<Vec<_>>()
    );
    assert_eq!(find(&page, KIND_MENTIONS).len(), 4, "the four mentions");
    assert!(
        node_set(&page).contains(&mem(&fix, M5).to_be_bytes()),
        "M5 mentions nothing, yet it is a memory of the space"
    );
}

/// Turning the flag on is purely additive: every node and edge from the
/// flag-off page is still present, byte-for-byte identical.
#[test]
fn flag_on_is_additive_over_flag_off() {
    let fix = build_fixture();

    let off = fetch(&fix, fetch_request(500, Vec::new(), false));
    let on = fetch(&fix, fetch_request(500, Vec::new(), true));

    assert!(edge_set(&off).is_subset(&edge_set(&on)));
    assert!(node_set(&off).is_subset(&node_set(&on)));
    // Restricting the flag-on page to the typed-graph kinds reproduces
    // the flag-off page exactly.
    let on_projections: BTreeSet<_> = edge_set(&on)
        .into_iter()
        .filter(|(_, _, k)| *k <= KIND_MENTIONS)
        .collect();
    assert_eq!(on_projections, edge_set(&off));
    for edge in &off.edges {
        assert!(on.edges.contains(edge), "{edge:?} lost when flag turned on");
    }
}

/// Each builtin kind lands on its own wire byte with its own label, and
/// asymmetric edges keep the stored direction.
#[test]
fn memory_edges_carry_distinguishable_kinds_and_endpoints() {
    let fix = build_fixture();

    let page = fetch(&fix, fetch_request(500, Vec::new(), true));

    let similar = find(&page, KIND_SIMILAR_TO);
    assert_eq!(similar.len(), 2, "M1↔M2 and M1↔M5, once each: {similar:?}");
    for e in &similar {
        assert_eq!(e.label, "similar_to");
    }
    // Symmetric kinds are collapsed onto one id-ordered representative,
    // so the mirrored storage row does not become a second edge.
    let similar_pairs: BTreeSet<_> = similar
        .iter()
        .map(|e| {
            let mut p = [e.from_id, e.to_id];
            p.sort_unstable();
            p
        })
        .collect();
    assert_eq!(similar_pairs.len(), 2);

    let followed = find(&page, KIND_FOLLOWED_BY);
    assert_eq!(followed.len(), 1, "one FollowedBy: {followed:?}");
    assert_eq!(followed[0].from_id, mem(&fix, M2).to_be_bytes());
    assert_eq!(followed[0].to_id, mem(&fix, M3).to_be_bytes());
    assert_eq!(followed[0].label, "followed_by");

    let caused = find(&page, KIND_CAUSED);
    assert_eq!(caused.len(), 1, "one Caused: {caused:?}");
    assert_eq!(caused[0].from_id, mem(&fix, M3).to_be_bytes());
    assert_eq!(caused[0].to_id, mem(&fix, M4).to_be_bytes());
    assert_eq!(caused[0].label, "caused");

    // The kind byte alone separates them — no companion field needed.
    assert_ne!(KIND_SIMILAR_TO, KIND_FOLLOWED_BY);
}

/// An edge to a memory that mentions no entity still ships, and its far
/// endpoint is a labelled node of the export, so nothing dangles.
#[test]
fn far_endpoint_memory_is_emitted_as_a_node() {
    let fix = build_fixture();

    let page = fetch(&fix, fetch_request(500, Vec::new(), true));

    let m5 = mem(&fix, M5).to_be_bytes();
    let node = page
        .nodes
        .iter()
        .find(|n| n.id == m5)
        .expect("M5 must surface as the far endpoint of SimilarTo(M1, M5)");
    assert_eq!(node.kind, 2, "memory node kind");
    assert_eq!(node.label, "an unmentioned note about pipelines");

    // Every edge endpoint resolves to a node of the export.
    let nodes = node_set(&page);
    for e in &page.edges {
        assert!(nodes.contains(&e.from_id), "dangling from_id in {e:?}");
        assert!(nodes.contains(&e.to_id), "dangling to_id in {e:?}");
    }
}

/// Paging one row at a time yields exactly the rows of a single page: none
/// lost, none repeated.
#[test]
fn pagination_loses_no_memory_edges() {
    let fix = build_fixture();

    let whole = fetch(&fix, fetch_request(500, Vec::new(), true));

    let mut edges = BTreeSet::new();
    let mut nodes = BTreeSet::new();
    let mut cursor = Vec::new();
    let mut pages = 0;
    let mut rows = 0;
    loop {
        let page = fetch(&fix, fetch_request(1, cursor.clone(), true));
        assert!(page.nodes.len() + page.edges.len() <= 1);
        rows += page.nodes.len() + page.edges.len();
        edges.extend(edge_set(&page));
        nodes.extend(node_set(&page));
        pages += 1;
        assert!(pages < 64, "cursor failed to terminate");
        if page.next_cursor.is_empty() {
            break;
        }
        cursor = page.next_cursor;
    }

    assert!(pages > 1, "the export must actually paginate");
    assert_eq!(
        rows,
        whole.nodes.len() + whole.edges.len(),
        "a row repeated"
    );
    assert_eq!(edges, edge_set(&whole), "paged edge union differs");
    assert_eq!(nodes, node_set(&whole), "paged node union differs");
}

/// The flag is bound into the cursor, so flipping it mid-scroll is a stale
/// cursor rather than a page from a differently-shaped export.
#[test]
fn cursor_rejects_memory_edge_toggle_mid_scroll() {
    let fix = build_fixture();

    let first = fetch(&fix, fetch_request(1, Vec::new(), true));
    assert!(!first.next_cursor.is_empty(), "expected more pages");

    let resumed = read(
        &fix,
        fix.space(SPACE),
        RequestBody::GraphFetch(fetch_request(1, first.next_cursor.clone(), false)),
    );
    assert!(resumed.is_err(), "toggling the layer must invalidate");

    // Same cursor, same flags, still fine.
    let ok = fetch(&fix, fetch_request(1, first.next_cursor, true));
    assert!(!ok.nodes.is_empty());
}

/// Memory edges hang off memory nodes: asking for them without the layer
/// that emits those nodes is rejected, not silently answered with edges the
/// client cannot place.
#[test]
fn memory_edges_without_memories_is_rejected() {
    let fix = build_fixture();

    let mut req = fetch_request(500, Vec::new(), true);
    req.include_memories = false;
    let out = read(&fix, fix.space(SPACE), RequestBody::GraphFetch(req));
    assert!(
        out.is_err(),
        "include_memory_edges requires include_memories"
    );
}
