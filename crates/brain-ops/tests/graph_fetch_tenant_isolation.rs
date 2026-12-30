//! GRAPH_FETCH scope checks on a published generation.

#![cfg(target_os = "linux")]

use brain_metadata::StatementWriteTransaction;
use std::num::NonZeroU64;
use std::sync::Arc;

use brain_core::{
    Cardinality, EdgeKindRef, EntityId, EntityKind, EvidenceRef, ExtractorId, MemoryId, NodeRef,
    Polarity, Relation, RelationId, SessionId, SpaceId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits::FULL;
use brain_metadata::entity::ops::{put_assertion_entity, MentionWrite, OPEN_ASSERTION_ENTITY_TYPE};
use brain_metadata::tables::entity_mention::{
    fixture_entity_keys, AttributeIntent, MentionPayload, FIXTURE_SUBJECT,
};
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

use brain_protocol::{GraphFetchRequest, GraphFetchResponseFrame};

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
        EntityKind::new("person").as_ref(),
        &mention,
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

/// A transaction whose graph edits in `scope` publish as one WAL member at
/// the next WAL position: reads see only published versions.
fn graph_write(db: &redb::Database, scope: RowScope) -> StatementWriteTransaction {
    let txn = StatementWriteTransaction::begin(db, None).unwrap();
    txn.begin_fixture_graph(scope);
    txn
}

/// Publish `write`'s edits in `scope` as one graph member.
fn publish<T>(
    db: &redb::Database,
    scope: RowScope,
    write: impl FnOnce(&StatementWriteTransaction) -> T,
) -> T {
    let txn = graph_write(db, scope);
    let written = write(&txn);
    txn.commit_fixture_graph(scope, 1, &fixture_entity_keys());
    written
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

fn seed_relation(
    txn: &redb::WriteTransaction,
    scope: RowScope,
    from: EntityId,
    to: EntityId,
) -> RelationId {
    let ty = brain_metadata::relation::types::relation_type_intern(
        txn,
        brain_metadata::tables::scope::DeclScope::base(published_space::NAMESPACE_NAME),
        "knows",
        None,
        None,
        Cardinality::ManyToMany,
        false,
        1,
        "",
        0,
    )
    .unwrap();
    brain_metadata::relation::ops::relation_create(
        txn,
        scope,
        &brain_metadata::tables::relation::RelationAttribution::Unattributed,
        SessionId::NONE,
        &Relation::new_root(
            RelationId::new(),
            ty,
            from,
            to,
            0.9,
            vec![],
            ExtractorId::from(0),
            1,
            false,
        ),
        1,
    )
    .unwrap()
}

fn request() -> GraphFetchRequest {
    GraphFetchRequest {
        limit: 500,
        cursor: Vec::new(),
        include_statements: true,
        include_memories: false,
        include_memory_edges: false,
        include_tombstoned: false,
        validity: brain_protocol::ValidityFilterWire::Any,
        act_as: None,
    }
}

fn fetch(fixture: &PublishedSpace, space: SpaceId) -> GraphFetchResponseFrame {
    match read(fixture, space, RequestBody::GraphFetch(request())).unwrap() {
        ResponseBody::GraphFetch(page) => page,
        other => panic!("expected GraphFetch, got {other:?}"),
    }
}

#[test]
fn graph_fetch_edge_expansion_excludes_foreign_tenant() {
    let fixture = PublishedSpace::new(Arc::new(MockDispatcher), &["export"]);
    let space = fixture.space("export");
    let own = RowScope::new(fixture.namespace(), space);
    let foreign = RowScope::from_bytes(own.namespace_id + 1, own.space_id_bytes);
    let alpha = EntityId::from_bytes([1; 16]);
    let friend = EntityId::from_bytes([2; 16]);
    let beta = EntityId::from_bytes([3; 16]);
    {
        let db = records(&fixture, space);
        let keys = fixture_entity_keys();
        let foreign_relation = publish(&db, foreign, |txn| {
            published_space::register_row_scope(txn, foreign);
            seed_entity(txn, &keys, foreign, beta, "BetaSecret Confidential");
            let foreign_friend = EntityId::from_bytes([4; 16]);
            seed_entity(txn, &keys, foreign, foreign_friend, "Beta Friend");
            seed_relation(txn, foreign, foreign_friend, beta)
        });
        let txn = graph_write(&db, own);
        seed_entity(&txn, &keys, own, alpha, "Alpha Public");
        seed_entity(&txn, &keys, own, friend, "Alpha Friend");
        seed_statement(&txn, own, alpha, "lead");
        seed_relation(&txn, own, alpha, friend);
        let relation_type = brain_metadata::relation::types::relation_type_intern(
            &txn,
            brain_metadata::tables::scope::DeclScope::base(published_space::NAMESPACE_NAME),
            "knows",
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "",
            0,
        )
        .unwrap();
        use brain_metadata::tables::edge::{
            client_edge_data, link, EDGES_REVERSE_TABLE, EDGES_TABLE,
        };
        link(
            &mut txn.open_table(EDGES_TABLE).unwrap(),
            &mut txn.open_table(EDGES_REVERSE_TABLE).unwrap(),
            NodeRef::Entity(alpha),
            EdgeKindRef::Typed(relation_type),
            NodeRef::Entity(beta),
            foreign_relation.to_bytes(),
            &client_edge_data(0.9, 0, 1),
        )
        .unwrap();
        txn.commit_fixture_graph(own, 1, &keys);
    }

    let page = fetch(&fixture, space);
    let [alpha, friend, beta] = [alpha, friend, beta].map(EntityId::to_bytes);
    assert!(page.nodes.iter().any(|node| node.id == alpha));
    assert!(page.nodes.iter().any(|node| node.id == friend));
    assert!(page
        .edges
        .iter()
        .any(|edge| edge.from_id == alpha && edge.to_id == friend));
    assert!(!page.nodes.iter().any(|node| node.id == beta));
    assert!(!page
        .nodes
        .iter()
        .any(|node| node.label == "BetaSecret Confidential"));
    assert!(!page
        .edges
        .iter()
        .any(|edge| edge.from_id == beta || edge.to_id == beta));
}

#[test]
fn graph_fetch_forged_zero_scope_cursor_rejected_and_no_leak() {
    let fixture = PublishedSpace::new(Arc::new(MockDispatcher), &["export"]);
    let space = fixture.space("export");
    let own = RowScope::new(fixture.namespace(), space);
    let foreign = RowScope::from_bytes(own.namespace_id + 1, own.space_id_bytes);
    {
        let db = records(&fixture, space);
        let keys = fixture_entity_keys();
        let alpha = EntityId::from_bytes([1; 16]);
        let beta = EntityId::from_bytes([2; 16]);
        publish(&db, own, |txn| {
            seed_entity(txn, &keys, own, alpha, "Alpha Public");
            seed_statement(txn, own, alpha, "lead");
        });
        publish(&db, foreign, |txn| {
            published_space::register_row_scope(txn, foreign);
            seed_entity(txn, &keys, foreign, beta, "BetaSecret");
            seed_statement(txn, foreign, beta, "BetaSecret Confidential Salary");
        });
    }

    let page = fetch(&fixture, space);
    assert!(page.nodes.iter().any(|node| node.label.contains("lead")));
    assert!(!page
        .nodes
        .iter()
        .any(|node| node.label.contains("Confidential")));
    let mut req = request();
    // Statements enabled, no validity filter, statement phase, and a zeroed
    // scope and key: `[flags][validity(17)][phase][key(58)][part]`.
    req.cursor = vec![0; 1 + 17 + 1 + 58 + 1];
    req.cursor[0] = 1;
    req.cursor[18] = 2;
    let err = read(&fixture, space, RequestBody::GraphFetch(req)).unwrap_err();
    assert!(matches!(err, OpError::InvalidRequest(message)
        if message == "cursor does not belong to the caller's tenant"));
}
