use super::*;
use brain_core::{
    Cardinality, Entity, EntityId, EntityType, ExtractorId, MemoryId, NamespaceId, Relation,
    RelationId, SessionId, SpaceId,
};
use brain_metadata::entity::ops::{entity_put_named, normalize_name};
use brain_metadata::relation::ops::relation_create;
use brain_metadata::relation::types::relation_type_intern;
use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use brain_metadata::tables::relation::RelationAttribution;
use brain_metadata::tables::scope::DeclScope;
use brain_metadata::MetadataDb;
use brain_protocol::{
    GraphNodeKindWire, MemoryInspectRequest, MemoryListDirWire, MemoryListSortWire,
    MemoryListTimeAxisWire, ResolutionOutcomeWire,
};

fn caller(permissions: u32) -> RequestCaller {
    RequestCaller::from_scope(
        SpaceId::from([7u8; 16]),
        [0u8; 16],
        [0u8; 16],
        String::new(),
        permissions,
    )
}

fn get() -> RequestBody {
    RequestBody::StatementGet(StatementGetRequest {
        statement_id: [4; 16],
        follow_supersession: false,
        act_as: None,
    })
}

fn history() -> RequestBody {
    RequestBody::StatementHistory(StatementHistoryRequest {
        anchor_id: [4; 16],
        include_tombstoned: false,
        limit: 10,
        cursor: Vec::new(),
        act_as: None,
    })
}

fn list(limit: u32) -> RequestBody {
    RequestBody::StatementList(StatementListRequest {
        subject: [1; 16],
        predicate: String::new(),
        kind: 0,
        min_confidence: 0.0,
        time_range_start_unix_nanos: 0,
        time_range_end_unix_nanos: 0,
        only_current: false,
        include_tombstoned: false,
        limit,
        cursor: Vec::new(),
        act_as: None,
    })
}

fn memory_list(limit: u32) -> RequestBody {
    RequestBody::MemoryList(MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Desc,
        limit,
        cursor: Vec::new(),
        kinds: Vec::new(),
        include_tombstoned: false,
        time_axis: MemoryListTimeAxisWire::Created,
        from_unix_nanos: 0,
        to_unix_nanos: 0,
        salience_min: 0.0,
        salience_max: 1.0,
        text_contains: String::new(),
        act_as: None,
    })
}

fn entity_get(id: EntityId) -> RequestBody {
    RequestBody::EntityGet(EntityGetRequest {
        entity_id: id.to_bytes(),
        act_as: None,
    })
}

fn entity_list(entity_type_id: u32) -> RequestBody {
    RequestBody::EntityList(EntityListRequest {
        entity_type_id,
        name_prefix: String::new(),
        mention_count_min: 0,
        include_tombstoned: false,
        include_merged: false,
        limit: 10,
        cursor: Vec::new(),
        act_as: None,
    })
}

fn graph_fetch() -> RequestBody {
    RequestBody::GraphFetch(GraphFetchRequest {
        limit: 10,
        cursor: Vec::new(),
        include_statements: false,
        include_memories: false,
        include_memory_edges: false,
        include_tombstoned: false,
        act_as: None,
    })
}

fn relation_list_from(from: EntityId) -> RequestBody {
    RequestBody::RelationListFrom(RelationListFromRequest {
        from_entity: from.to_bytes(),
        relation_type_filter: String::new(),
        time_range_start_unix_nanos: 0,
        time_range_end_unix_nanos: 0,
        include_superseded: false,
        include_tombstoned: false,
        limit: 10,
        cursor: Vec::new(),
        act_as: None,
    })
}

fn entity_resolve(name: &str, entity_type_hint: u32, allow_create: bool) -> RequestBody {
    RequestBody::EntityResolve(EntityResolveRequest {
        candidate_name: name.to_owned(),
        resolution_context: String::new(),
        entity_type_hint,
        allow_create,
        request_id: [9; 16],
        act_as: None,
    })
}

fn prepare(body: RequestBody) -> NativeSpaceRead {
    NativeSpaceRead::prepare(&caller(brain_metadata::api_keys::bits::FULL), body).unwrap()
}

/// The generation's own scope.
fn own_scope() -> RowScope {
    RowScope::new(NamespaceId::from(3u32), SpaceId::from([7u8; 16]))
}

/// A generation holding two named entities of the caller's scope joined by
/// one relation, and one named entity of a sibling space.
struct GraphFixture {
    db: MetadataDb,
    alice: EntityId,
    bob: EntityId,
    foreign: EntityId,
    relation: RelationId,
    _dir: tempfile::TempDir,
}

fn graph_fixture() -> GraphFixture {
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
    let keys = fixture_entity_keys();
    let sibling = RowScope::new(NamespaceId::from(3u32), SpaceId::from([8u8; 16]));
    let alice = EntityId::from_bytes([0xa1; 16]);
    let bob = EntityId::from_bytes([0xb0; 16]);
    let foreign = EntityId::from_bytes([0xf0; 16]);
    let wtxn = db.write_txn().unwrap();
    for (id, name, scope) in [
        (alice, "Alice Johnson", own_scope()),
        (bob, "Bob Smith", own_scope()),
        (foreign, "Carol Jones", sibling),
    ] {
        let entity = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.to_owned(),
            normalize_name(name),
            1,
        );
        entity_put_named(
            &wtxn,
            &keys,
            scope,
            &entity,
            Some(FIXTURE_SUBJECT),
            SessionId::DEFAULT,
            MemoryId::from_raw(1),
            1,
        )
        .unwrap();
    }
    let relation_type = relation_type_intern(
        &wtxn,
        DeclScope::base("test"),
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
    let relation = relation_create(
        &wtxn,
        own_scope(),
        &RelationAttribution::Unattributed,
        SessionId::DEFAULT,
        &Relation::new_root(
            RelationId::new(),
            relation_type,
            alice,
            bob,
            0.9,
            vec![],
            ExtractorId::from(0),
            1,
            false,
        ),
        1,
    )
    .unwrap();
    wtxn.commit().unwrap();
    GraphFixture {
        db,
        alice,
        bob,
        foreign,
        relation,
        _dir: dir,
    }
}

#[test]
fn memory_and_statement_reads_are_served_by_the_exact_generation() {
    assert!(NativeSpaceRead::serves(&memory_list(10)));
    assert!(NativeSpaceRead::serves(&get()));
    assert!(NativeSpaceRead::serves(&history()));
    assert!(NativeSpaceRead::serves(&list(10)));
    assert!(!NativeSpaceRead::serves(&RequestBody::MemoryInspect(
        MemoryInspectRequest {
            memory_id: 1,
            act_as: None,
        }
    )));
    for body in [
        entity_get(EntityId::from_bytes([1; 16])),
        entity_list(1),
        RequestBody::EntityTypeList(EntityTypeListRequest { act_as: None }),
        graph_fetch(),
        RequestBody::RelationGet(RelationGetRequest {
            relation_id: [1; 16],
            follow_supersession: false,
            act_as: None,
        }),
        relation_list_from(EntityId::from_bytes([1; 16])),
        RequestBody::RelationTraverse(RelationTraverseRequest {
            start_entity: [1; 16],
            relation_types: Vec::new(),
            direction: 0,
            max_depth: 2,
            max_nodes: 10,
            time_at_unix_nanos: 0,
            include_superseded: false,
            request_id: [2; 16],
            act_as: None,
        }),
        entity_resolve("Alice", 0, false),
    ] {
        assert!(NativeSpaceRead::serves(&body), "{body:?}");
    }
    assert!(!NativeSpaceRead::serves(&entity_resolve("Alice", 0, true)));
    assert!(!NativeSpaceRead::serves(&RequestBody::StatementTombstone(
        brain_protocol::StatementTombstoneRequest {
            statement_id: [4; 16],
            reason: 0,
            reason_message: String::new(),
            request_id: [3; 16],
            act_as: None,
        }
    )));
}

#[test]
fn statement_read_requires_the_recall_permission() {
    let bits = brain_metadata::api_keys::bits::ENCODE;
    for body in [get(), memory_list(10)] {
        let error = NativeSpaceRead::prepare(&caller(bits), body).unwrap_err();
        assert!(matches!(error, OpError::Unauthorized(_)), "{error:?}");
    }
    let error = NativeSpaceRead::prepare(
        &caller(brain_metadata::api_keys::bits::FULL),
        RequestBody::MemoryInspect(MemoryInspectRequest {
            memory_id: 1,
            act_as: None,
        }),
    )
    .unwrap_err();
    assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");
}

#[test]
fn reads_of_an_empty_generation_find_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::MetadataDb::open(dir.path().join("records.redb")).unwrap();
    let txn = db.read_txn().unwrap();
    let scope = own_scope();
    let keys = fixture_entity_keys();

    for body in [get(), history()] {
        let error = prepare(body).read(&txn, scope, &keys).unwrap_err();
        assert!(matches!(error, OpError::NotFound { .. }), "{error:?}");
    }
    let ResponseBody::StatementList(page) = prepare(list(10)).read(&txn, scope, &keys).unwrap()
    else {
        panic!("a STATEMENT_LIST answers a list page");
    };
    assert!(page.items.is_empty());
    assert!(page.next_cursor.is_empty());

    let error = prepare(list(0)).read(&txn, scope, &keys).unwrap_err();
    assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");

    let ResponseBody::MemoryList(page) = prepare(memory_list(10)).read(&txn, scope, &keys).unwrap()
    else {
        panic!("a MEMORY_LIST answers a list page");
    };
    assert!(page.items.is_empty());
    assert!(page.next_cursor.is_empty());
    let error = prepare(memory_list(0))
        .read(&txn, scope, &keys)
        .unwrap_err();
    assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");
}

#[test]
fn entity_reads_answer_from_the_generation_and_stop_at_its_wall() {
    let fixture = graph_fixture();
    let txn = fixture.db.read_txn().unwrap();
    let keys = fixture_entity_keys();

    let ResponseBody::EntityList(page) = prepare(entity_list(EntityType::PERSON_ID.raw()))
        .read(&txn, own_scope(), &keys)
        .unwrap()
    else {
        panic!("an ENTITY_LIST answers a list page");
    };
    let listed: Vec<_> = page.items.iter().map(|i| i.entity.entity_id).collect();
    assert_eq!(
        listed,
        vec![fixture.alice.to_bytes(), fixture.bob.to_bytes()]
    );

    let ResponseBody::EntityGet(got) = prepare(entity_get(fixture.alice))
        .read(&txn, own_scope(), &keys)
        .unwrap()
    else {
        panic!("an ENTITY_GET answers one entity");
    };
    assert_eq!(got.entity.entity_id, fixture.alice.to_bytes());
    assert_eq!(got.entity.canonical_name.as_deref(), Some("Alice Johnson"));

    let error = prepare(entity_get(fixture.foreign))
        .read(&txn, own_scope(), &keys)
        .unwrap_err();
    assert!(matches!(error, OpError::NotFound { .. }), "{error:?}");
}

#[test]
fn graph_reads_answer_from_the_generation() {
    let fixture = graph_fixture();
    let txn = fixture.db.read_txn().unwrap();
    let keys = fixture_entity_keys();

    let ResponseBody::GraphFetch(page) = prepare(graph_fetch())
        .read(&txn, own_scope(), &keys)
        .unwrap()
    else {
        panic!("a GRAPH_FETCH answers a graph page");
    };
    let mut nodes: Vec<_> = page
        .nodes
        .iter()
        .filter(|n| n.kind == GraphNodeKindWire::Entity as u8)
        .map(|n| (n.id, n.label.clone()))
        .collect();
    nodes.sort();
    assert_eq!(
        nodes,
        vec![
            (fixture.alice.to_bytes(), "Alice Johnson".to_owned()),
            (fixture.bob.to_bytes(), "Bob Smith".to_owned()),
        ]
    );
    assert_eq!(page.edges.len(), 1);
    assert_eq!(
        (page.edges[0].from_id, page.edges[0].to_id),
        (fixture.alice.to_bytes(), fixture.bob.to_bytes())
    );

    let ResponseBody::RelationListFrom(page) = prepare(relation_list_from(fixture.alice))
        .read(&txn, own_scope(), &keys)
        .unwrap()
    else {
        panic!("a RELATION_LIST_FROM answers a list page");
    };
    let listed: Vec<_> = page.items.iter().map(|r| r.relation_id).collect();
    assert_eq!(listed, vec![fixture.relation.to_bytes()]);
}

#[test]
fn a_creating_resolve_is_not_a_space_read() {
    let error = NativeSpaceRead::prepare(
        &caller(brain_metadata::api_keys::bits::FULL),
        entity_resolve("Alice Johnson", EntityType::PERSON_ID.raw(), true),
    )
    .unwrap_err();
    assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");
}

#[test]
fn entity_resolve_answers_from_the_generation_and_stops_at_its_wall() {
    let fixture = graph_fixture();
    let txn = fixture.db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let person = EntityType::PERSON_ID.raw();
    let resolve = |name: &str, hint: u32, scope: RowScope| {
        let ResponseBody::EntityResolve(answer) = prepare(entity_resolve(name, hint, false))
            .read(&txn, scope, &keys)
            .unwrap()
        else {
            panic!("an ENTITY_RESOLVE answers one resolution");
        };
        answer
    };

    for (name, hint, tier) in [
        ("Alice Johnson", 0, 1),
        ("alice johnson", person, 1),
        ("Alice Johnson Q", person, 2),
    ] {
        let answer = resolve(name, hint, own_scope());
        assert_eq!(answer.outcome, ResolutionOutcomeWire::Resolved, "{name}");
        assert_eq!(answer.tier, tier, "{name}");
        assert_eq!(answer.resolved_entity, fixture.alice.to_bytes(), "{name}");
    }

    for hint in [0, person] {
        let answer = resolve("Carol Jones", hint, own_scope());
        assert_eq!(answer.outcome, ResolutionOutcomeWire::NotFound);
        assert_eq!(answer.resolved_entity, [0; 16]);
    }

    let sibling = RowScope::new(NamespaceId::from(3u32), SpaceId::from([8u8; 16]));
    let answer = resolve("Alice Johnson", person, sibling);
    assert_eq!(answer.outcome, ResolutionOutcomeWire::NotFound);
    let answer = resolve("Carol Jones", 0, sibling);
    assert_eq!(answer.outcome, ResolutionOutcomeWire::Resolved);
    assert_eq!(answer.resolved_entity, fixture.foreign.to_bytes());

    let error = prepare(entity_resolve("  ", 0, false))
        .read(&txn, own_scope(), &keys)
        .unwrap_err();
    assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");
}
