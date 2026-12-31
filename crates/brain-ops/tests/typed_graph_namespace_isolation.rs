//! Exact-space graph reads isolate foreign row scopes and sibling generations.

#![cfg(target_os = "linux")]

use brain_metadata::StatementWriteTransaction;
use std::num::NonZeroU64;
use std::sync::Arc;

use brain_core::nodes::statement::EvidenceEntry;
use brain_core::{
    Cardinality, EntityId, EntityKind, EvidenceRef, ExtractorId, MemoryId, Polarity, Relation,
    RelationId, SessionId, SourceGroup, SpaceId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits::FULL;
use brain_metadata::entity::ops::{put_assertion_entity, MentionWrite, OPEN_ASSERTION_ENTITY_TYPE};
use brain_metadata::tables::entity_mention::{
    fixture_entity_keys, AttributeIntent, MentionPayload, FIXTURE_SUBJECT,
};
use brain_metadata::tables::memory::{MemoryVersion, MEMORIES_TABLE};
use brain_metadata::{InMemoryEntityKeys, RowScope, SpacePlacements};
use brain_ops::{NativeSpaceRead, OpError};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_storage::SpaceGenerationPaths;
use redb::ReadableTable;

#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");
}

use published_space::PublishedSpace;

use brain_protocol::{
    EntityGetRequest, EntityResolveRequest, EntityResolveResponse, RelationListFromRequest,
    RelationListFromResponseFrame, ResolutionOutcomeWire, StatementListRequest,
    StatementListResponseFrame,
};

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

/// Publish `write`'s graph edits in `scope` as one WAL member at the next WAL
/// position, as the shard's writer publishes a graph member; reads see only
/// published versions. A foreign `scope` is registered in the store first.
fn publish<T>(
    db: &redb::Database,
    scope: RowScope,
    foreign: bool,
    write: impl FnOnce(&StatementWriteTransaction) -> T,
) -> T {
    let txn = StatementWriteTransaction::begin(db, None).unwrap();
    if foreign {
        published_space::register_row_scope(&txn, scope);
    }
    txn.begin_fixture_graph(scope);
    let written = write(&txn);
    txn.commit_fixture_graph(scope, 1, &fixture_entity_keys());
    written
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

/// Create one claim about `subject` in `scope`, cited by a resident memory
/// of the same scope. A claim is listed only while it cites a live source.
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
    let source = MemoryId::pack(scope.namespace_id, 900, 1);
    brain_metadata::test_support::write_memory(txn, scope, source).unwrap();
    brain_metadata::test_support::write_memory_text(txn, source, "evidence");
    {
        let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
        let row = memories.get(source.to_be_bytes()).unwrap().unwrap().value();
        MemoryVersion::write_head(txn, &mut memories, &row).unwrap();
    }
    let id = StatementId::new();
    let statement = Statement::new_root(
        id,
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text(text.into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.95,
        EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
            source,
            SourceGroup::from_group_id(1),
            0.95,
            1,
            ExtractorId::default(),
        )]),
        ExtractorId::from(0),
        1,
        1,
    );
    txn.create_authored_fact(
        scope,
        SessionId::NONE,
        &statement,
        &fixture_entity_keys(),
        1,
    )
    .unwrap()
    .stored_id(id)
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

fn resolve_entity(fix: &PublishedSpace, space: SpaceId, name: &str) -> EntityResolveResponse {
    let req = EntityResolveRequest {
        candidate_name: name.to_string(),
        resolution_context: String::new(),
        entity_type_hint: 0,
        allow_create: false,
        act_as: None,
    };
    let outcome =
        read(fix, space, RequestBody::EntityResolve(req)).expect("entity_resolve dispatch");
    match outcome {
        ResponseBody::EntityResolve(r) => r,
        other => panic!("expected EntityResolve response, got {other:?}"),
    }
}

/// `Ok(())` if ENTITY_GET returned the entity; `Err(())` if it was walled
/// off (NotFound). Used to prove a foreign id is never readable.
fn entity_get_visible(fix: &PublishedSpace, space: SpaceId, id: [u8; 16]) -> bool {
    let req = EntityGetRequest {
        entity_id: id,
        act_as: None,
    };
    match read(fix, space, RequestBody::EntityGet(req)) {
        Ok(ResponseBody::EntityGet(_)) => true,
        Err(OpError::NotFound { what: "entity", .. }) => false,
        other => panic!("expected EntityGet or entity NotFound, got {other:?}"),
    }
}

fn list_statement_subjects(
    fix: &PublishedSpace,
    space: SpaceId,
    subject: [u8; 16],
) -> Vec<[u8; 16]> {
    let req = StatementListRequest {
        subject,
        predicate: String::new(),
        kind: 0,
        min_confidence: 0.0,
        time_range_start_unix_nanos: 0,
        time_range_end_unix_nanos: 0,
        only_current: true,
        include_tombstoned: false,
        limit: 100,
        cursor: Vec::new(),
        act_as: None,
    };
    let outcome =
        read(fix, space, RequestBody::StatementList(req)).expect("statement_list dispatch");
    match outcome {
        ResponseBody::StatementList(StatementListResponseFrame { items, .. }) => {
            items.into_iter().map(|s| s.statement_id).collect()
        }
        other => panic!("expected StatementList response, got {other:?}"),
    }
}

fn list_relations_from(fix: &PublishedSpace, space: SpaceId, from: [u8; 16]) -> Vec<[u8; 16]> {
    let req = RelationListFromRequest {
        from_entity: from,
        relation_type_filter: String::new(),
        label_filter: String::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
        include_superseded: false,
        include_tombstoned: false,
        limit: 100,
        cursor: Vec::new(),
        act_as: None,
    };
    let outcome =
        read(fix, space, RequestBody::RelationListFrom(req)).expect("relation_list_from dispatch");
    match outcome {
        ResponseBody::RelationListFrom(RelationListFromResponseFrame { items, .. }) => items
            .into_iter()
            .map(|row| row.identity.relation_id)
            .collect(),
        other => panic!("expected RelationListFrom response, got {other:?}"),
    }
}

const PRIMARY: &str = "chatbot";
const SIBLING: &str = "research";

#[test]
fn entity_name_resolves_within_the_callers_namespace() {
    let fixture = PublishedSpace::new(Arc::new(MockDispatcher), &[PRIMARY, SIBLING]);
    let primary = fixture.space(PRIMARY);
    let sibling = fixture.space(SIBLING);
    let first = EntityId::from_bytes([1; 16]);
    let second = EntityId::from_bytes([2; 16]);
    for (space, own_id, foreign_id) in [(primary, first, second), (sibling, second, first)] {
        let db = records(&fixture, space);
        let keys = fixture_entity_keys();
        let own = RowScope::new(fixture.namespace(), space);
        let foreign = RowScope::from_bytes(own.namespace_id + 1, own.space_id_bytes);
        publish(&db, own, false, |txn| {
            seed_entity(txn, &keys, own, own_id, "Jorr Smith");
        });
        publish(&db, foreign, true, |txn| {
            seed_entity(txn, &keys, foreign, foreign_id, "Jorr Smith");
        });
    }
    let own = resolve_entity(&fixture, primary, "Jorr Smith");
    let other = resolve_entity(&fixture, sibling, "Jorr Smith");
    assert_ne!(first, second);
    assert_eq!(own.outcome, ResolutionOutcomeWire::Resolved);
    assert_eq!(own.resolved_entity, first.to_bytes());
    assert_eq!(other.outcome, ResolutionOutcomeWire::Resolved);
    assert_eq!(other.resolved_entity, second.to_bytes());
    assert_ne!(other.resolved_entity, first.to_bytes());
    assert!(!entity_get_visible(&fixture, sibling, first.to_bytes()));
    assert!(!entity_get_visible(&fixture, primary, second.to_bytes()));
}

#[test]
fn statement_does_not_leak_across_namespaces() {
    let fixture = PublishedSpace::new(Arc::new(MockDispatcher), &[PRIMARY, SIBLING]);
    let primary = fixture.space(PRIMARY);
    let sibling = fixture.space(SIBLING);
    let subject = EntityId::from_bytes([1; 16]);
    let mut own_statement = None;
    for (space, foreign) in [(primary, false), (sibling, true)] {
        let db = records(&fixture, space);
        let own = RowScope::new(fixture.namespace(), space);
        let scope = RowScope::from_bytes(own.namespace_id + u32::from(foreign), own.space_id_bytes);
        let statement = publish(&db, scope, foreign, |txn| {
            seed_entity(txn, &fixture_entity_keys(), scope, subject, "Acme Subject");
            seed_statement(txn, scope, subject, "ceo")
        });
        if !foreign {
            own_statement = Some(statement.to_bytes());
        }
    }

    assert!(
        list_statement_subjects(&fixture, primary, subject.to_bytes())
            .contains(&own_statement.unwrap())
    );
    assert!(list_statement_subjects(&fixture, sibling, subject.to_bytes()).is_empty());
}

#[test]
fn relation_does_not_leak_across_namespaces() {
    let fixture = PublishedSpace::new(Arc::new(MockDispatcher), &[PRIMARY, SIBLING]);
    let primary = fixture.space(PRIMARY);
    let sibling = fixture.space(SIBLING);
    let from = EntityId::from_bytes([1; 16]);
    let to = EntityId::from_bytes([2; 16]);
    let mut own_relation = None;
    for (space, foreign) in [(primary, false), (sibling, true)] {
        let db = records(&fixture, space);
        let own = RowScope::new(fixture.namespace(), space);
        let scope = RowScope::from_bytes(own.namespace_id + u32::from(foreign), own.space_id_bytes);
        let keys = fixture_entity_keys();
        let relation = publish(&db, scope, foreign, |txn| {
            seed_entity(txn, &keys, scope, from, "Acme From");
            seed_entity(txn, &keys, scope, to, "Acme To");
            seed_relation(txn, scope, from, to)
        });
        if !foreign {
            own_relation = Some(relation.to_bytes());
        }
    }

    assert!(
        list_relations_from(&fixture, primary, from.to_bytes()).contains(&own_relation.unwrap())
    );
    assert!(list_relations_from(&fixture, sibling, from.to_bytes()).is_empty());
}

#[test]
fn spaces_isolated_within_one_namespace() {
    let fixture = PublishedSpace::new(Arc::new(MockDispatcher), &[PRIMARY, SIBLING]);
    let primary = fixture.space(PRIMARY);
    let sibling = fixture.space(SIBLING);
    let first = EntityId::from_bytes([1; 16]);
    let second = EntityId::from_bytes([2; 16]);
    let statement = {
        let db = records(&fixture, primary);
        let scope = RowScope::new(fixture.namespace(), primary);
        let statement = publish(&db, scope, false, |txn| {
            seed_entity(txn, &fixture_entity_keys(), scope, first, "Jorr Smith");
            seed_statement(txn, scope, first, "lead")
        });
        statement.to_bytes()
    };
    {
        let db = records(&fixture, sibling);
        let scope = RowScope::new(fixture.namespace(), sibling);
        publish(&db, scope, false, |txn| {
            seed_entity(txn, &fixture_entity_keys(), scope, second, "Jorr Smith");
        });
    }

    assert_ne!(first, second);
    let own = resolve_entity(&fixture, primary, "Jorr Smith");
    let other = resolve_entity(&fixture, sibling, "Jorr Smith");
    assert_eq!(own.resolved_entity, first.to_bytes());
    assert_eq!(other.resolved_entity, second.to_bytes());
    assert_ne!(other.resolved_entity, first.to_bytes());
    assert!(list_statement_subjects(&fixture, primary, first.to_bytes()).contains(&statement));
    assert!(list_statement_subjects(&fixture, sibling, first.to_bytes()).is_empty());
    assert!(!entity_get_visible(&fixture, sibling, first.to_bytes()));
}
