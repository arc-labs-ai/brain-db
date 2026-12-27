use super::*;
use crate::test_support::publish_graph_fixture;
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
    ResolutionOutcomeWire,
};
use brain_storage::NamespaceUuid;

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
        q: None,
        state: Default::default(),
        pipeline: None,
        speaker: None,
        entity: None,
        session: None,
        ids: Vec::new(),
        ingested_from: None,
        ingested_to: None,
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
        kind: String::new(),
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
        validity: brain_protocol::ValidityFilterWire::Any,
        act_as: None,
    })
}

fn relation_list_from(from: EntityId) -> RequestBody {
    RequestBody::RelationListFrom(RelationListFromRequest {
        from_entity: from.to_bytes(),
        relation_type_filter: String::new(),
        label_filter: String::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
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

/// A fresh generation store whose namespace declares the fixture entity
/// types, so `Person` is [`EntityType::PERSON_ID`].
fn generation_store(dir: &tempfile::TempDir) -> MetadataDb {
    let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
    let txn = db.write_txn().unwrap();
    brain_metadata::test_support::fixture_entity_types(&txn, own_scope().namespace_id);
    txn.commit().unwrap();
    db
}

fn generation(scope: RowScope, id: u8) -> SpaceIdentity {
    SpaceIdentity::new(
        NamespaceUuid::from_bytes([1; 16]),
        scope.space(),
        uuid::Uuid::from_bytes([id; 16]),
    )
    .unwrap()
}

fn write_owner(db: &MetadataDb, owner: SpaceIdentity) {
    let mut row = [0; 64];
    row[..16].copy_from_slice(owner.namespace().as_bytes());
    row[16..32].copy_from_slice(owner.space().0.as_bytes());
    row[32..48].copy_from_slice(owner.generation().as_bytes());
    let txn = db.write_txn().unwrap();
    txn.open_table(brain_metadata::db::SPACE_RECORDS_OWNER_TABLE)
        .unwrap()
        .insert("generation", row.as_slice())
        .unwrap();
    txn.commit().unwrap();
}

#[test]
fn memory_get_reads_at_the_bound_clock() {
    use brain_core::{MemoryKind, TrustTier};
    use brain_metadata::space_stats::initialize_empty_derived_stats;
    use brain_metadata::tables::memory::{flags, MemoryMetadata, MemoryVersion, MEMORIES_TABLE};
    use brain_metadata::tables::memory_payload::{put_text_keyed, MemoryKeying};
    use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
    use brain_metadata::{RecordStamp, VersionWriter};
    use brain_protocol::ops::memory::MemoryLifecycleWire;
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
    let scope = own_scope();
    let owner = generation(scope, 1);
    let keys = fixture_entity_keys();
    let memory = MemoryId::pack(scope.namespace_id, 1, 1);
    write_owner(&db, owner);

    let txn = db.write_txn().unwrap();
    txn.open_table(SPACES_TABLE)
        .unwrap()
        .insert(
            &space_key(scope.namespace_id, scope.space_id_bytes),
            &SpaceMetadata::new(0, "detail".into(), None),
        )
        .unwrap();
    initialize_empty_derived_stats(&txn, scope, owner).unwrap();
    brain_metadata::initialize_settlement(&txn).unwrap();
    {
        let stamp = RecordStamp::new(20, 1, 0);
        let mut writer = VersionWriter::open(&txn, scope).unwrap();
        let mut rows = txn.open_table(MEMORIES_TABLE).unwrap();
        let text = b"fixture memory";
        for slot in 1..=10 {
            let id = MemoryId::pack(scope.namespace_id, slot, 1);
            let mut row = MemoryMetadata::new_active(
                id,
                scope.namespace(),
                scope.space(),
                SessionId(1),
                slot,
                1,
                None,
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                text.len() as u32,
                11,
            );
            if id == memory {
                row.set_flag(flags::ACTIVE, false);
                row.tombstoned_at_unix_nanos = Some(20);
            }
            let keying = MemoryKeying::of_row(scope, &row).unwrap();
            put_text_keyed(&txn, Some(&keys), &keying, id, text).unwrap();
            rows.insert(id.to_be_bytes(), &row).unwrap();
            MemoryVersion::publish(&mut writer, stamp, &row).unwrap();
        }
    }
    txn.commit().unwrap();

    let snapshot = db.read_txn().unwrap();
    let caller = caller(brain_metadata::api_keys::bits::RECALL);
    let grace = ForgetGrace::new(Duration::from_nanos(10)).unwrap();
    let get = |now| {
        NativeSpaceRead::memory_get(
            &caller,
            MemoryGetRequest {
                memory_id: memory.raw(),
                act_as: None,
            },
        )
        .unwrap()
        .read(&snapshot, scope, owner, &keys, ReadClock::new(now, grace))
    };

    let ResponseBody::MemoryGet(detail) = get(29).unwrap() else {
        panic!("expected MEMORY_GET response");
    };
    assert_eq!(
        detail.memory.lifecycle,
        MemoryLifecycleWire::Forgotten {
            forgotten_at: 20,
            restore_until: Some(30),
        }
    );
    assert!(matches!(
        get(30),
        Err(OpError::NotFound { what: "memory", .. })
    ));
}

#[test]
fn memories_read_row_ports_list_pins_generation() {
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
    let scope = own_scope();
    let owner = generation(scope, 1);
    let keys = fixture_entity_keys();
    let read = |txn: &redb::ReadTransaction, pinned| {
        prepare(memory_list(10)).read_with_namespace_schema(txn, scope, pinned, &keys, |_, _| {
            panic!("MEMORY_LIST uses only the generation snapshot")
        })
    };

    let txn = db.write_txn().unwrap();
    drop(
        txn.open_table(brain_metadata::db::SPACE_RECORDS_OWNER_TABLE)
            .unwrap(),
    );
    txn.commit().unwrap();
    let missing = db.read_txn().unwrap();
    write_owner(&db, owner);
    let snapshot = db.read_txn().unwrap();

    let ResponseBody::MemoryList(page) = read(&snapshot, owner).unwrap() else {
        panic!("MEMORY_LIST returns a page");
    };
    assert!(page.items.is_empty());
    assert!(page.next_cursor.is_empty());
    assert!(matches!(
        read(&snapshot, generation(scope, 2)),
        Err(OpError::NamespaceStorageUnavailable { .. })
    ));
    assert!(matches!(
        read(&missing, owner),
        Err(OpError::NamespaceStorageUnavailable { .. })
    ));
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
    let db = generation_store(&dir);
    let keys = fixture_entity_keys();
    let sibling = RowScope::new(NamespaceId::from(3u32), SpaceId::from([8u8; 16]));
    let alice = EntityId::from_bytes([0xa1; 16]);
    let bob = EntityId::from_bytes([0xb0; 16]);
    let foreign = EntityId::from_bytes([0xf0; 16]);
    let put = |txn: &redb::WriteTransaction, id, name: &str, scope| {
        let entity = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.to_owned(),
            normalize_name(name),
            1,
        );
        entity_put_named(
            txn,
            &keys,
            scope,
            &entity,
            Some(FIXTURE_SUBJECT),
            SessionId::NONE,
            MemoryId::from_raw(1),
            1,
        )
        .unwrap();
    };
    publish_graph_fixture(&db, sibling, 1, |txn| {
        put(txn, foreign, "Carol Jones", sibling);
    });
    let scope = own_scope();
    let relation = publish_graph_fixture(&db, scope, 1, |txn| {
        put(txn, alice, "Alice Johnson", scope);
        put(txn, bob, "Bob Smith", scope);
        let relation_type = relation_type_intern(
            txn,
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
        relation_create(
            txn,
            scope,
            &RelationAttribution::Unattributed,
            SessionId::NONE,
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
        .unwrap()
    });
    GraphFixture {
        db,
        alice,
        bob,
        foreign,
        relation,
        _dir: dir,
    }
}

/// Whether an exact-space caller's `body` is answered as a read of its
/// generation.
fn is_space_read(body: &RequestBody) -> bool {
    matches!(
        crate::NativeRoute::of(body.clone(), SpaceId::from([7u8; 16])),
        crate::NativeRoute::Owner(crate::OwnerRequest::Read(_))
    )
}

#[test]
fn memory_and_statement_reads_are_served_by_the_exact_generation() {
    assert!(is_space_read(&memory_list(10)));
    assert!(is_space_read(&get()));
    assert!(is_space_read(&history()));
    assert!(is_space_read(&list(10)));
    assert!(!is_space_read(&RequestBody::MemoryInspect(
        MemoryInspectRequest {
            limit: None,
            cursors: Default::default(),
            trace: false,
            memory_id: 1,
            section_limit: None,
            as_of: None,
            include: Vec::new(),
            act_as: None,
        }
    )));
    for body in [
        entity_get(EntityId::from_bytes([1; 16])),
        entity_list(1),
        RequestBody::EntityTypeList(EntityTypeListRequest {
            limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
            cursor: Vec::new(),
            act_as: None,
        }),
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
            labels: Vec::new(),
            validity: brain_protocol::ValidityFilterWire::Any,
            include_superseded: false,
            include_qualified: false,
            act_as: None,
        }),
        entity_resolve("Alice", 0, false),
    ] {
        assert!(is_space_read(&body), "{body:?}");
    }
    assert!(!is_space_read(&entity_resolve("Alice", 0, true)));
    assert!(!is_space_read(&RequestBody::StatementTombstone(
        brain_protocol::StatementTombstoneRequest {
            statement_id: [4; 16],
            reason: 0,
            reason_message: String::new(),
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
            limit: None,
            cursors: Default::default(),
            trace: false,
            memory_id: 1,
            section_limit: None,
            as_of: None,
            include: Vec::new(),
            act_as: None,
        }),
    )
    .unwrap_err();
    assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");
}

#[test]
fn reads_of_an_empty_generation_find_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let db = generation_store(&dir);
    let scope = own_scope();
    write_owner(&db, generation(scope, 1));
    let txn = db.read_txn().unwrap();
    let keys = fixture_entity_keys();

    for body in [get(), history()] {
        let error = prepare(body)
            .read(&txn, scope, generation(scope, 1), &keys)
            .unwrap_err();
        assert!(matches!(error, OpError::NotFound { .. }), "{error:?}");
    }
    let ResponseBody::StatementList(page) = prepare(list(10))
        .read(&txn, scope, generation(scope, 1), &keys)
        .unwrap()
    else {
        panic!("a STATEMENT_LIST answers a list page");
    };
    assert!(page.items.is_empty());
    assert!(page.next_cursor.is_empty());

    let error = prepare(list(0))
        .read(&txn, scope, generation(scope, 1), &keys)
        .unwrap_err();
    assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");

    let ResponseBody::MemoryList(page) = prepare(memory_list(10))
        .read(&txn, scope, generation(scope, 1), &keys)
        .unwrap()
    else {
        panic!("a MEMORY_LIST answers a list page");
    };
    assert!(page.items.is_empty());
    assert!(page.next_cursor.is_empty());
    let error = prepare(memory_list(0))
        .read(&txn, scope, generation(scope, 1), &keys)
        .unwrap_err();
    assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");
}

#[test]
fn entity_reads_answer_from_the_generation_and_stop_at_its_wall() {
    let fixture = graph_fixture();
    let txn = fixture.db.read_txn().unwrap();
    let keys = fixture_entity_keys();

    let ResponseBody::EntityList(page) = prepare(entity_list(EntityType::PERSON_ID.raw()))
        .read(&txn, own_scope(), generation(own_scope(), 1), &keys)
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
        .read(&txn, own_scope(), generation(own_scope(), 1), &keys)
        .unwrap()
    else {
        panic!("an ENTITY_GET answers one entity");
    };
    assert_eq!(got.entity.entity_id, fixture.alice.to_bytes());
    assert_eq!(got.entity.canonical_name.as_deref(), Some("Alice Johnson"));

    let error = prepare(entity_get(fixture.foreign))
        .read(&txn, own_scope(), generation(own_scope(), 1), &keys)
        .unwrap_err();
    assert!(matches!(error, OpError::NotFound { .. }), "{error:?}");
}

#[test]
fn graph_reads_answer_from_the_generation() {
    let fixture = graph_fixture();
    let txn = fixture.db.read_txn().unwrap();
    let keys = fixture_entity_keys();

    let ResponseBody::GraphFetch(page) = prepare(graph_fetch())
        .read(&txn, own_scope(), generation(own_scope(), 1), &keys)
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
        .read(&txn, own_scope(), generation(own_scope(), 1), &keys)
        .unwrap()
    else {
        panic!("a RELATION_LIST_FROM answers a list page");
    };
    let listed: Vec<_> = page
        .items
        .iter()
        .map(|row| row.identity.relation_id)
        .collect();
    assert_eq!(listed, vec![fixture.relation.to_bytes()]);
}

/// A relation page names both endpoints from the snapshot that read it, so a
/// caller needs no entity read per row.
#[test]
fn a_relation_page_names_its_endpoints_from_its_own_snapshot() {
    let fixture = graph_fixture();
    let txn = fixture.db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let ResponseBody::RelationListFrom(page) = prepare(relation_list_from(fixture.alice))
        .read(&txn, own_scope(), generation(own_scope(), 1), &keys)
        .unwrap()
    else {
        panic!("a RELATION_LIST_FROM answers a list page");
    };
    let [row] = page.items.as_slice() else {
        panic!("one edge leaves Alice");
    };
    assert_eq!(row.from_caption.name.as_deref(), Some("Alice Johnson"));
    assert_eq!(row.from_caption.kind.as_deref(), None);
    assert_eq!(row.to_caption.name.as_deref(), Some("Bob Smith"));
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
            .read(&txn, scope, generation(scope, 1), &keys)
            .unwrap()
        else {
            panic!("an ENTITY_RESOLVE answers one resolution");
        };
        answer
    };

    for (name, hint) in [("Alice Johnson", 0), ("alice johnson", person)] {
        let answer = resolve(name, hint, own_scope());
        assert_eq!(answer.outcome, ResolutionOutcomeWire::Resolved, "{name}");
        assert_eq!(answer.tier, 1, "{name}");
        assert_eq!(answer.resolved_entity, fixture.alice.to_bytes(), "{name}");
    }
    // A spelling close to a name only lists its entity as a candidate.
    let answer = resolve("Alice Johnson Q", person, own_scope());
    assert_eq!(answer.outcome, ResolutionOutcomeWire::Ambiguous);
    assert_eq!(answer.tier, 2);
    assert_eq!(answer.resolved_entity, [0; 16]);
    assert_eq!(answer.candidate_ids, vec![fixture.alice.to_bytes()]);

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
        .read(&txn, own_scope(), generation(own_scope(), 1), &keys)
        .unwrap_err();
    assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");
}

fn session_list(limit: u32, cursor: Vec<u8>) -> RequestBody {
    RequestBody::SessionList(SessionListRequest {
        limit,
        cursor,
        act_as: None,
    })
}

fn materialize(top_k: u32) -> RequestBody {
    RequestBody::MaterializeProcedural(MaterializeProceduralRequest {
        space_id: [0; 16],
        session_filter: None,
        top_k,
        min_confidence: 0.0,
        categories: Vec::new(),
        act_as: None,
    })
}

#[test]
fn session_list_reads_its_own_scope_one_page_at_a_time() {
    use brain_metadata::registry::keys::InMemorySpaceKeys;
    use brain_protocol::SESSION_LIST_MAX_LIMIT;

    let dir = tempfile::tempdir().unwrap();
    let db = generation_store(&dir);
    let keys = InMemorySpaceKeys::new();
    let wtxn = db.write_txn().unwrap();
    let namespace =
        brain_metadata::namespace::namespace_intern_or_get(&wtxn, "session_fixture", 1).unwrap();
    let scope = RowScope::new(namespace, SpaceId::from([7u8; 16]));
    let sibling = RowScope::new(namespace, SpaceId::from([8u8; 16]));
    for scope in [scope, sibling] {
        brain_metadata::space_create(
            &wtxn,
            &keys,
            scope.namespace_id,
            scope.space_id_bytes,
            String::new(),
            1,
            None,
        )
        .unwrap();
    }
    let max = u64::from(SESSION_LIST_MAX_LIMIT);
    for session in 1..=max + 1 {
        brain_metadata::registry::create_generation_session(&wtxn, scope, session, session, None)
            .unwrap();
    }
    brain_metadata::registry::create_generation_session(&wtxn, sibling, 77, 5, None).unwrap();
    wtxn.commit().unwrap();

    let txn = db.read_txn().unwrap();
    let entity_keys = fixture_entity_keys();
    assert!(is_space_read(&session_list(1, Vec::new())));
    let read = |limit, cursor, scope| {
        prepare(session_list(limit, cursor))
            .read(&txn, scope, generation(scope, 1), &entity_keys)
            .map(|body| {
                let ResponseBody::SessionList(page) = body else {
                    panic!("a SESSION_LIST answers a session page");
                };
                page
            })
    };

    let first = read(SESSION_LIST_MAX_LIMIT, Vec::new(), scope).unwrap();
    assert_eq!(first.space_id, [7u8; 16]);
    assert_eq!(first.sessions.len() as u64, max);
    assert_eq!(first.sessions[0].session_id, max + 1, "newest first");
    let last = read(SESSION_LIST_MAX_LIMIT, first.next_cursor, scope).unwrap();
    assert_eq!(
        last.sessions
            .iter()
            .map(|s| s.session_id)
            .collect::<Vec<_>>(),
        vec![1]
    );
    assert!(last.next_cursor.is_empty(), "the listing ends here");

    for limit in [0, SESSION_LIST_MAX_LIMIT + 1] {
        let refused = read(limit, Vec::new(), scope).unwrap_err();
        assert!(
            matches!(refused, OpError::InvalidField { ref field, .. } if field == "limit"),
            "{refused:?}"
        );
    }
    let refused = read(2, vec![0; 15], scope).unwrap_err();
    assert!(
        matches!(refused, OpError::InvalidField { ref field, .. } if field == "cursor"),
        "{refused:?}"
    );

    let foreign = read(SESSION_LIST_MAX_LIMIT, Vec::new(), sibling).unwrap();
    assert_eq!(foreign.space_id, [8u8; 16]);
    assert_eq!(
        foreign
            .sessions
            .iter()
            .map(|s| s.session_id)
            .collect::<Vec<_>>(),
        vec![77]
    );
}

#[test]
fn materialize_procedural_reads_its_own_scope() {
    let dir = tempfile::tempdir().unwrap();
    let db = generation_store(&dir);
    let txn = db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    assert!(is_space_read(&materialize(0)));
    let ResponseBody::MaterializeProcedural(block) = prepare(materialize(0))
        .read(&txn, own_scope(), generation(own_scope(), 1), &keys)
        .unwrap()
    else {
        panic!("a MATERIALIZE_PROCEDURAL answers a system block");
    };
    assert!(block.statement_ids.is_empty());
    assert_eq!(block.total_candidates, 0);
}

#[test]
fn materialize_procedural_refuses_what_the_namespace_path_refuses() {
    let dir = tempfile::tempdir().unwrap();
    let db = generation_store(&dir);
    let txn = db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let error = prepare(materialize(1_000))
        .read(&txn, own_scope(), generation(own_scope(), 1), &keys)
        .unwrap_err();
    assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");
    let RequestBody::MaterializeProcedural(mut request) = materialize(0) else {
        unreachable!()
    };
    request.session_filter = Some(vec![7]);
    let error = prepare(RequestBody::MaterializeProcedural(request))
        .read(&txn, own_scope(), generation(own_scope(), 1), &keys)
        .unwrap_err();
    assert!(
        matches!(&error, OpError::InvalidRequest(message) if message.contains("session_filter")),
        "{error:?}"
    );
}
fn put_person(db: &MetadataDb, id: EntityId, name: &str, scope: RowScope) {
    publish_graph_fixture(db, scope, 2, |txn| {
        let entity = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.to_owned(),
            normalize_name(name),
            1,
        );
        entity_put_named(
            txn,
            &fixture_entity_keys(),
            scope,
            &entity,
            Some(FIXTURE_SUBJECT),
            SessionId::NONE,
            MemoryId::from_raw(2),
            1,
        )
        .unwrap();
    });
}

fn lexical(
    txn: &redb::ReadTransaction,
    name: &str,
    hint: u32,
) -> brain_protocol::EntityResolveResponse {
    let ResponseBody::EntityResolve(answer) = prepare(entity_resolve(name, hint, false))
        .read(
            txn,
            own_scope(),
            generation(own_scope(), 1),
            &fixture_entity_keys(),
        )
        .unwrap()
    else {
        panic!("an ENTITY_RESOLVE answers one resolution");
    };
    answer
}

/// A space whose arbitrary entity-name pairs all score 0.78: a cosine is
/// related only above it.
fn calibrated() -> brain_core::similarity_calibration::SimilarityCalibration {
    let mut calibration = brain_core::similarity_calibration::SimilarityCalibration::default();
    for draw in 0..brain_core::similarity_calibration::SAMPLE as u64 {
        calibration.observe(0.78, draw);
    }
    calibration
}

fn by_vector(
    txn: &redb::ReadTransaction,
    keys: &dyn EntityKeys,
    name: &str,
    hint: u32,
    hits: &[(EntityId, f32)],
) -> brain_protocol::EntityResolveResponse {
    prepare(entity_resolve(name, hint, false))
        .vector_resolve()
        .expect("a type-hinted resolve has an embedding tier")
        .decide(txn, own_scope(), keys, &calibrated(), hits)
        .unwrap()
}

#[test]
fn only_a_type_hinted_resolve_continues_to_the_vector_tier() {
    let person = EntityType::PERSON_ID.raw();
    assert!(prepare(entity_resolve("Alice", 0, false))
        .vector_resolve()
        .is_none());
    assert!(prepare(entity_get(EntityId::from_bytes([1; 16])))
        .vector_resolve()
        .is_none());

    let tier = prepare(entity_resolve("Alice", person, false))
        .vector_resolve()
        .unwrap();
    let fixture = graph_fixture();
    let txn = fixture.db.read_txn().unwrap();
    assert!(tier.runs_after(&lexical(&txn, "Alice Jonson", person)));
    assert!(!tier.runs_after(&lexical(&txn, "Alice Johnson", person)));
    assert_eq!(tier.embed_text(), "Alice");

    let mut request = EntityResolveRequest {
        candidate_name: "Alice".to_owned(),
        resolution_context: "é".repeat(150),
        entity_type_hint: person,
        allow_create: false,
        act_as: None,
    };
    let text = prepare(RequestBody::EntityResolve(request.clone()))
        .vector_resolve()
        .unwrap()
        .embed_text()
        .into_owned();
    assert_eq!(text, format!("Alice {}", "é".repeat(100)));
    request.entity_type_hint = 0;
    let answer = crate::handlers::entity::entity_resolve_by_vector_in(
        &txn,
        own_scope(),
        &fixture_entity_keys(),
        &request,
        &calibrated(),
        &[(fixture.alice, 0.99)],
    )
    .unwrap();
    assert_eq!(answer.outcome, ResolutionOutcomeWire::NotFound);
}

#[test]
fn a_unique_related_hit_is_listed_never_bound_at_tier_3() {
    let fixture = graph_fixture();
    let txn = fixture.db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let person = EntityType::PERSON_ID.raw();
    assert_eq!(
        lexical(&txn, "Alice Jonson", person).outcome,
        ResolutionOutcomeWire::NotFound
    );

    // Bob shares no trigrams with the candidate, so his hit does not count.
    let answer = by_vector(
        &txn,
        &keys,
        "Alice Jonson",
        person,
        &[(fixture.bob, 0.95), (fixture.alice, 0.9)],
    );
    assert_eq!(answer.outcome, ResolutionOutcomeWire::Ambiguous);
    assert_eq!(answer.tier, 3);
    assert_eq!(answer.confidence, 0.9);
    assert_eq!(answer.resolved_entity, [0; 16]);
    assert_eq!(answer.candidate_ids, vec![fixture.alice.to_bytes()]);
}

#[test]
fn two_related_hits_are_ambiguous_best_first() {
    let fixture = graph_fixture();
    let alicia = EntityId::from_bytes([0xa2; 16]);
    put_person(&fixture.db, alicia, "Alicia Johnston", own_scope());
    let txn = fixture.db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let person = EntityType::PERSON_ID.raw();

    let answer = by_vector(
        &txn,
        &keys,
        "Alice Jonson",
        person,
        &[(fixture.alice, 0.8), (alicia, 0.95), (fixture.alice, 0.79)],
    );
    assert_eq!(answer.outcome, ResolutionOutcomeWire::Ambiguous);
    assert_eq!(answer.tier, 3);
    assert_eq!(answer.confidence, 0.95);
    assert_eq!(answer.resolved_entity, [0; 16]);
    assert_eq!(
        answer.candidate_ids,
        vec![alicia.to_bytes(), fixture.alice.to_bytes()]
    );
}

#[test]
fn a_foreign_type_scope_or_score_is_not_found() {
    let fixture = graph_fixture();
    let txn = fixture.db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let person = EntityType::PERSON_ID.raw();

    for (name, hint, hits) in [
        // Alice is a Person, not the hinted type.
        ("Alice Jonson", person + 1, vec![(fixture.alice, 0.95)]),
        // Carol belongs to the sibling space.
        ("Carol Jone", person, vec![(fixture.foreign, 0.99)]),
        // At or under the calibrated bar.
        ("Alice Jonson", person, vec![(fixture.alice, 0.77)]),
        ("Alice Jonson", person, vec![(fixture.alice, 0.78)]),
        ("Alice Jonson", person, vec![(fixture.alice, f32::NAN)]),
        // No row.
        (
            "Alice Jonson",
            person,
            vec![(EntityId::from_bytes([0xee; 16]), 0.99)],
        ),
        ("Alice Jonson", person, vec![]),
    ] {
        let answer = by_vector(&txn, &keys, name, hint, &hits);
        assert_eq!(
            answer.outcome,
            ResolutionOutcomeWire::NotFound,
            "{name} {hits:?}"
        );
        assert_eq!(answer.resolved_entity, [0; 16]);
        assert_eq!(answer.tier, 0);
    }
}

#[test]
fn the_vector_tier_reads_only_the_nearest_hits() {
    let fixture = graph_fixture();
    let txn = fixture.db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let person = EntityType::PERSON_ID.raw();
    let limit = crate::handlers::entity::ENTITY_RESOLVE_VECTOR_HITS;

    let mut hits = vec![(fixture.alice, 0.9)];
    hits.extend(std::iter::repeat_n((fixture.foreign, 0.99), limit - 1));
    let answer = by_vector(&txn, &keys, "Alice Jonson", person, &hits);
    assert_eq!(answer.candidate_ids, vec![fixture.alice.to_bytes()]);

    hits.push((fixture.foreign, 0.99));
    let answer = by_vector(&txn, &keys, "Alice Jonson", person, &hits);
    assert_eq!(answer.outcome, ResolutionOutcomeWire::NotFound);
}

#[test]
fn an_entity_whose_name_does_not_open_is_not_a_tier_3_answer() {
    let fixture = graph_fixture();
    let txn = fixture.db.read_txn().unwrap();
    let person = EntityType::PERSON_ID.raw();
    // The name-tag key without the subject's data key.
    let erased = brain_metadata::InMemoryEntityKeys::new([0x5A; 32]);

    let answer = by_vector(
        &txn,
        &erased,
        "Alice Jonson",
        person,
        &[(fixture.alice, 0.95)],
    );
    assert_eq!(answer.outcome, ResolutionOutcomeWire::NotFound);
    let answer = by_vector(
        &txn,
        &fixture_entity_keys(),
        "Alice Jonson",
        person,
        &[(fixture.alice, 0.95)],
    );
    assert_eq!(answer.candidate_ids, vec![fixture.alice.to_bytes()]);
}

mod schema;
