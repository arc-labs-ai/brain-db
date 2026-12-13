use super::*;
use crate::entity::merge::{merge_entity, MergeActor};
use crate::entity::ops::{entity_identity_get, entity_tombstone};
use crate::statement::statement_get;

fn fact(id: u8, subject: DerivedNode, predicate: &str, object: DerivedObject) -> DerivedStatement {
    DerivedStatement::new(
        StatementId::from_bytes([id; 16]),
        StatementKind::Fact,
        subject,
        qn(predicate),
        object,
        0.8,
        ExtractorId::from(3),
        false,
        None,
    )
    .unwrap()
}

fn of_kind(id: u8, kind: StatementKind, predicate: &str, object: &str) -> DerivedStatement {
    DerivedStatement::new(
        StatementId::from_bytes([id; 16]),
        kind,
        DerivedNode::Memory,
        qn(predicate),
        DerivedObject::Text(object.into()),
        0.8,
        ExtractorId::from(3),
        false,
        None,
    )
    .unwrap()
}

fn employed_by(id: u8, from: DerivedNode, to: DerivedNode) -> DerivedRelation {
    DerivedRelation::new(
        RelationId::from_bytes([id; 16]),
        qn("acme:employed_by"),
        from,
        to,
        0.6,
        ExtractorId::from(3),
        Vec::new(),
        None,
        None,
    )
    .unwrap()
}

fn stored(db: &crate::MetadataDb, id: u8) -> Option<Statement> {
    statement_get(&db.read_txn().unwrap(), StatementId::from_bytes([id; 16])).unwrap()
}

fn queued(db: &crate::MetadataDb, id: MemoryId) -> bool {
    db.read_txn()
        .unwrap()
        .open_table(EXTRACTION_QUEUE_TABLE)
        .unwrap()
        .get(&id.to_be_bytes())
        .unwrap()
        .is_some()
}

/// Seeds Alice and Alyss by extraction and merges Alyss into Alice.
fn merged_pair(db: &crate::MetadataDb, first: MemoryId) -> (EntityId, EntityId) {
    let seeded = commit(
        db,
        &extraction(
            first,
            DerivedGraph::new(
                vec![
                    entity(0x41, "brain:Person", "Alice"),
                    entity(0x42, "brain:Person", "Alyss"),
                ],
                vec![],
                vec![],
            )
            .unwrap(),
        ),
        10,
    )
    .unwrap();
    let (alice, alyss) = (seeded.entities()[0], seeded.entities()[1]);
    merge_into(db, alice, alyss);
    (alice, alyss)
}

fn merge_into(db: &crate::MetadataDb, survivor: EntityId, merged: EntityId) {
    let wtxn = db.statement_write_txn().unwrap();
    merge_entity(
        &wtxn,
        survivor,
        merged,
        0.9,
        "duplicate".into(),
        MergeActor::Space(scope().space_id_bytes),
        3600,
        AT,
    )
    .unwrap();
    wtxn.commit().unwrap();
}

/// A memory naming a merged entity is extracted onto the survivor: its
/// statements and relations land, and the queue row settles.
#[test]
fn extraction_follows_a_merge_to_the_survivor() {
    let (_dir, db, first) = fixture();
    let (alice, alyss) = merged_pair(&db, first);
    seed_memory(&db, memory(2), Some(SUBJECT));
    let named = DerivedNode::Derived(0);
    let applied = commit(
        &db,
        &extraction(
            memory(2),
            DerivedGraph::new(
                vec![
                    entity(0x43, "brain:Person", "Alyss"),
                    entity(0x44, "brain:Organization", "Acme"),
                    entity(0x46, "brain:Person", "Alison"),
                ],
                vec![fact(
                    0x51,
                    named,
                    "acme:works_at",
                    DerivedObject::Node(DerivedNode::Derived(1)),
                )],
                vec![employed_by(0x61, named, DerivedNode::Derived(1))],
            )
            .unwrap(),
        ),
        11,
    )
    .unwrap();
    assert_eq!(applied.entities()[0], alice);
    assert_eq!(applied.relations().len(), 1);
    let counts = applied.outcome().receipt().counts();
    assert_eq!((counts.statements, counts.dropped), (1, 0));
    assert_eq!(
        stored(&db, 0x51).unwrap().subject,
        SubjectRef::Entity(alice)
    );
    assert!(!queued(&db, memory(2)));

    let alison = applied.entities()[2];
    merge_into(&db, alison, alice);

    // Explicit requests through a merged tag report its stored redirect.
    for (id, ty) in [(0x45, "brain:Person"), (0x47, "brain:Organization")] {
        let refused = commit(
            &db,
            &request(
                DerivedGraph::new(vec![entity(id, ty, "Alyss")], vec![], vec![]).unwrap(),
                1,
            ),
            12,
        );
        assert!(matches!(
            refused,
            Err(SpaceDerivationError::Entity(EntityOpError::Merged { id, into }))
                if id == alyss && into == alice
        ));
    }

    let reused = commit(
        &db,
        &request(
            DerivedGraph::new(vec![entity(0x48, "brain:Person", "Acme")], vec![], vec![]).unwrap(),
            1,
        ),
        12,
    )
    .unwrap();
    assert_eq!(reused.entities(), &[applied.entities()[1]]);

    seed_memory(&db, memory(3), Some(SUBJECT));
    let followed = commit(
        &db,
        &extraction(
            memory(3),
            DerivedGraph::new(vec![entity(0x49, "brain:Person", "Alyss")], vec![], vec![]).unwrap(),
        ),
        13,
    )
    .unwrap();
    assert_eq!(followed.entities(), &[alison]);
    let rtxn = db.read_txn().unwrap();
    for (id, into) in [(alyss, alice), (alice, alison)] {
        assert_eq!(
            entity_identity_get(&rtxn, id)
                .unwrap()
                .unwrap()
                .merged_into(),
            Some(into)
        );
    }
}

/// A merge that ends at a deleted entity leaves that entity out of the
/// memory's extraction: the statements and relations naming it are dropped
/// and counted, and the rest of the record applies.
#[test]
fn extraction_drops_what_names_an_entity_merged_into_a_deleted_one() {
    let (_dir, db, first) = fixture();
    let (alice, _) = merged_pair(&db, first);
    {
        let wtxn = db.write_txn().unwrap();
        entity_tombstone(&wtxn, &keys(), alice).unwrap();
        wtxn.commit().unwrap();
    }
    seed_memory(&db, memory(2), Some(SUBJECT));
    let named = DerivedNode::Derived(0);
    let applied = commit(
        &db,
        &extraction(
            memory(2),
            DerivedGraph::new(
                vec![
                    entity(0x43, "brain:Person", "Alyss"),
                    entity(0x44, "brain:Organization", "Acme"),
                ],
                vec![
                    fact(
                        0x51,
                        named,
                        "acme:works_at",
                        DerivedObject::Node(DerivedNode::Derived(1)),
                    ),
                    fact(
                        0x52,
                        DerivedNode::Derived(1),
                        "acme:employs",
                        DerivedObject::Node(named),
                    ),
                    fact(
                        0x53,
                        DerivedNode::Memory,
                        "acme:mentions",
                        DerivedObject::Text("a meeting".into()),
                    ),
                ],
                vec![employed_by(0x61, named, DerivedNode::Derived(1))],
            )
            .unwrap(),
        ),
        11,
    )
    .unwrap();
    let counts = applied.outcome().receipt().counts();
    assert_eq!(
        (counts.entities, counts.statements, counts.relations),
        (1, 1, 0)
    );
    assert_eq!(counts.dropped, 3);
    assert!(stored(&db, 0x51).is_none());
    assert!(stored(&db, 0x52).is_none());
    assert!(stored(&db, 0x53).is_some());
    assert!(applied.relations().is_empty());
    assert!(!queued(&db, memory(2)));
}

/// In a space whose schema declares a predicate's kind, an extracted
/// statement of another kind is dropped and counted; the rest of the record,
/// including a statement on an undeclared predicate, applies.
#[test]
fn extraction_drops_a_statement_of_an_undeclared_kind() {
    use crate::space_schema::{
        commit_space_schema, PredicateCardinality, PredicateDecl, SpaceSchemaDecls,
        SpaceSchemaMode, SpaceSchemaOrigin, SpaceSchemaRequest,
    };
    let (_dir, db, first) = fixture();
    let mode = SpaceSchemaMode::Merge(
        SpaceSchemaDecls::new(
            Vec::new(),
            vec![PredicateDecl::new(
                crate::space_schema::QualifiedName::new("acme:home_city").unwrap(),
                PredicateCardinality::Multi,
                false,
                Some(StatementKind::Attribute),
            )
            .unwrap()],
            Vec::new(),
        )
        .unwrap(),
    );
    let origin = SpaceSchemaOrigin {
        identity: identity(),
        namespace: NAMESPACE,
        request_id: RequestId::new(),
        request_digest: [1; 32],
        at_unix_nanos: 5,
    };
    let request = SpaceSchemaRequest::new(origin, mode, 1).unwrap();
    commit_space_schema(db.statement_write_txn().unwrap(), &request, Lsn(1)).unwrap();

    let applied = commit(
        &db,
        &extraction(
            first,
            DerivedGraph::new(
                vec![],
                vec![
                    of_kind(0x51, StatementKind::Fact, "acme:home_city", "Lisbon"),
                    of_kind(0x52, StatementKind::Attribute, "acme:home_city", "Porto"),
                    of_kind(0x53, StatementKind::Fact, "acme:likes", "tea"),
                ],
                vec![],
            )
            .unwrap(),
        ),
        10,
    )
    .unwrap();
    let counts = applied.outcome().receipt().counts();
    assert_eq!((counts.statements, counts.dropped), (2, 1));
    assert!(stored(&db, 0x51).is_none());
    assert!(stored(&db, 0x52).is_some());
    assert!(stored(&db, 0x53).is_some());
    assert!(!queued(&db, first));
}
