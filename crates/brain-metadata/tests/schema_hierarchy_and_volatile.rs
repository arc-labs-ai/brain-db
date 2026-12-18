//! The two declared schema inputs §6c's resolution ladder reads: a
//! predicate's `volatile` flag (rung 3) and a relation type's `hierarchy`
//! flag (rung 2), plus the refinement walk the second one feeds.
//!
//! Each test is named for the property it protects, and asserts the
//! mechanism rather than a message: a stored flag, a refused write, a walk
//! that stops where the cap says it stops.

use brain_core::truth::ladder::Refinement;
use brain_core::{
    Entity, EntityId, EntityType, ExtractorId, Relation, RelationId, RelationTypeId, SessionId,
    StatementObject, TrustTier,
};
use brain_metadata::entity::ops::{entity_put_named, normalize_name};
use brain_metadata::relation::types::relation_type_id_by_qname;
use brain_metadata::relation::types::relation_type_intern;
use brain_metadata::schema::apply::SchemaApplyError;
use brain_metadata::schema::hierarchy::{
    hierarchy_edge_closes_cycle, hierarchy_relation_type_ids, relation_type_set_hierarchy,
    DeclaredHierarchy, DeclaredHierarchyW, HierarchyError, HIERARCHY_DEPTH_CAP,
};
use brain_metadata::schema::predicate::{
    predicate_id_by_qname, predicate_is_volatile, predicate_is_volatile_wtxn,
};
use brain_metadata::schema::store::{schema_upload, SchemaStoreError};
use brain_metadata::tables::predicate::{PredicateDefinition, PREDICATES_TABLE};
use brain_metadata::tables::relation_type::{RelationTypeDefinition, RELATION_TYPES_TABLE};
use brain_metadata::tables::scope::SPACE_BASE;
use brain_metadata::RelationAttribution;
use brain_metadata::{relation_create, DeclScope, MetadataDb, RelationOpError, RowScope};
use brain_metadata::{relation_get, statement_get, PredicateQnames, RelationTypeQnames};
use brain_protocol::schema::{parse_schema, validate, ValidatedSchema};
use redb::ReadableTable;

const T0: u64 = 1_700_000_000_000_000_000;

fn scope() -> RowScope {
    RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
}

fn open_db() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("md.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    );
    (dir, db)
}

fn validated(src: &str) -> ValidatedSchema {
    let s = parse_schema(src).expect("parse");
    validate(&s).expect("validate")
}

/// Upload a document at the namespace base, the way `SCHEMA_UPLOAD` does.
fn upload(db: &MetadataDb, src: &str) -> Result<u32, SchemaStoreError> {
    let wtxn = db.write_txn().unwrap();
    let r = schema_upload(&wtxn, &validated(src), SPACE_BASE, T0);
    if r.is_ok() {
        wtxn.commit().unwrap();
    }
    r
}

fn make_entity(db: &MetadataDb, name: &str) -> EntityId {
    make_entity_in(db, scope(), name)
}

fn make_entity_in(db: &MetadataDb, at: RowScope, name: &str) -> EntityId {
    let id = EntityId::new();
    let e = Entity::new_active(
        id,
        EntityType::PERSON_ID,
        name.into(),
        normalize_name(name),
        T0,
    );
    let wtxn = db.write_txn().unwrap();
    entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        at,
        &e,
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        SessionId::DEFAULT,
        brain_core::MemoryId::from_raw(1),
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

/// A permissive relation type: `ManyToMany`, no endpoint constraint, so
/// cardinality supersession and the direction defence never interfere with
/// what these tests are measuring.
fn intern_type(db: &MetadataDb, name: &str) -> RelationTypeId {
    let wtxn = db.write_txn().unwrap();
    let id = relation_type_intern(
        &wtxn,
        DeclScope::base("test"),
        name,
        None,
        None,
        brain_core::Cardinality::ManyToMany,
        false,
        1,
        "",
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

fn flag_hierarchy(
    db: &MetadataDb,
    id: RelationTypeId,
    tier: Option<TrustTier>,
) -> Result<(), HierarchyError> {
    let wtxn = db.write_txn().unwrap();
    let r = relation_type_set_hierarchy(&wtxn, id, tier);
    if r.is_ok() {
        wtxn.commit().unwrap();
    }
    r
}

fn add_edge(
    db: &MetadataDb,
    t: RelationTypeId,
    from: EntityId,
    to: EntityId,
) -> Result<RelationId, RelationOpError> {
    let r = Relation::new_root(
        RelationId::new(),
        t,
        from,
        to,
        0.9,
        vec![],
        ExtractorId::from(0),
        T0,
        false,
    );
    let wtxn = db.write_txn().unwrap();
    let out = relation_create(
        &wtxn,
        scope(),
        &RelationAttribution::Unattributed,
        SessionId::DEFAULT,
        &r,
        T0,
    );
    if out.is_ok() {
        wtxn.commit().unwrap();
    }
    out
}

fn obj(e: EntityId) -> StatementObject {
    StatementObject::Entity(e)
}

/// A `Fact` predicate over entity objects, interned at the namespace base.
fn intern_fact_pred(db: &MetadataDb, name: &str) -> brain_core::PredicateId {
    let wtxn = db.write_txn().unwrap();
    let id = brain_metadata::schema::predicate::predicate_intern(
        &wtxn,
        DeclScope::base("test"),
        name,
        Some(brain_core::StatementKind::Fact),
        /* object: Entity */ 1u8,
        1,
        "",
        false,
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

/// Write one `Fact` claim through the production write path, from the writer
/// channel `key_id`. Returns the id the write resolved to — the incoming
/// claim's own, or the id it folded into.
fn write_fact(
    db: &MetadataDb,
    subject: EntityId,
    predicate: brain_core::PredicateId,
    object: EntityId,
    key_id: u64,
) -> brain_core::StatementId {
    let mut s = brain_core::Statement::new_root(
        brain_core::StatementId::new(),
        brain_core::StatementKind::Fact,
        brain_core::SubjectRef::Entity(subject),
        predicate,
        obj(object),
        brain_core::Polarity::Affirmed,
        TrustTier::Observed,
        brain_core::WriterChannel::first_party(key_id),
        0.9,
        brain_core::EvidenceRef::default(),
        ExtractorId::from(0),
        T0,
        1,
    );
    s.valid_from_unix_nanos = Some(T0);
    let wtxn = db.statement_write_txn().unwrap();
    let id =
        brain_metadata::statement::statement_create(&wtxn, scope(), SessionId::DEFAULT, &s, T0)
            .unwrap();
    wtxn.commit().unwrap();
    id
}

fn assert_statement_survives(db: &MetadataDb, id: brain_core::StatementId, qname: &str) {
    let rtxn = db.read_txn().unwrap();
    let row = statement_get(&rtxn, id)
        .unwrap()
        .expect("statement survives the declaration change");
    let mut predicates = PredicateQnames::new();
    assert_eq!(predicates.resolve(&rtxn, row.predicate), qname);
}

fn assert_relation_survives(db: &MetadataDb, id: RelationId, qname: &str) {
    let rtxn = db.read_txn().unwrap();
    let row = relation_get(&rtxn, id)
        .unwrap()
        .expect("relation survives the declaration change");
    let mut types = RelationTypeQnames::new();
    assert_eq!(types.resolve(&rtxn, row.relation_type), qname);
}

/// A chain `e[0] → e[1] → … → e[n]` of `edges` hierarchy edges. Returns the
/// entity ids in finer-to-coarser order.
fn chain(db: &MetadataDb, t: RelationTypeId, edges: usize) -> Vec<EntityId> {
    let ids: Vec<EntityId> = (0..=edges)
        .map(|i| make_entity(db, &format!("node-{i}")))
        .collect();
    for w in ids.windows(2) {
        add_edge(db, t, w[0], w[1]).expect("chain edge admitted");
    }
    ids
}

// ---------------------------------------------------------------------------
// §6b — `volatile` on the predicate registry.
// ---------------------------------------------------------------------------

/// A predicate declared `volatile` carries the flag on its stored row, and a
/// predicate that does not declare it defaults to false. Rung 3 fires on the
/// stored flag, so the default decides whether a disagreement is an update or
/// a conflict.
#[test]
fn a_predicate_declared_volatile_round_trips_and_the_default_is_false() {
    let (_d, db) = open_db();
    upload(
        &db,
        "
        namespace acme
        define predicate lives_in { kind: Fact object: Value<text> volatile: true }
        define predicate born_in  { kind: Fact object: Value<text> }
        ",
    )
    .expect("upload");

    let wtxn = db.write_txn().unwrap();
    let lives_in = predicate_id_by_qname(&wtxn, DeclScope::base("acme"), "lives_in")
        .unwrap()
        .expect("declared");
    let born_in = predicate_id_by_qname(&wtxn, DeclScope::base("acme"), "born_in")
        .unwrap()
        .expect("declared");
    drop(wtxn);

    // The write path reads the flag inside its own transaction, so both
    // accessors must agree.
    let wtxn = db.write_txn().unwrap();
    assert!(predicate_is_volatile_wtxn(&wtxn, lives_in).unwrap());
    assert!(!predicate_is_volatile_wtxn(&wtxn, born_in).unwrap());
    drop(wtxn);

    let rtxn = db.read_txn().unwrap();
    assert!(
        predicate_is_volatile(&rtxn, lives_in).unwrap(),
        "a declared volatile predicate must store the flag"
    );
    assert!(
        !predicate_is_volatile(&rtxn, born_in).unwrap(),
        "an undeclared predicate is not volatile: it contests rather than overwriting"
    );
}

/// `volatile` is its own declared field and is never inferred from
/// `stateful`. Deriving it would make a stateful predicate whose value cannot
/// change — "was born in" — supersede by recency, retiring a fact that cannot
/// have changed.
#[test]
fn volatile_is_not_derived_from_stateful() {
    let (_d, db) = open_db();
    upload(
        &db,
        "
        namespace acme
        define predicate born_in { kind: Fact object: Value<text> stateful: true }
        ",
    )
    .expect("upload");

    let wtxn = db.write_txn().unwrap();
    let id = predicate_id_by_qname(&wtxn, DeclScope::base("acme"), "born_in")
        .unwrap()
        .expect("declared");
    drop(wtxn);

    let rtxn = db.read_txn().unwrap();
    let row: PredicateDefinition = rtxn
        .open_table(PREDICATES_TABLE)
        .unwrap()
        .get(&id.raw())
        .unwrap()
        .expect("row")
        .value();
    assert!(row.is_stateful, "the declaration is stateful");
    assert!(
        !row.is_volatile,
        "a stateful predicate must not become volatile by inference"
    );
}

/// Re-declaring a predicate without `volatile:` clears the flag, so the
/// active document is the whole truth about volatility rather than the union
/// of every document ever uploaded.
#[test]
fn dropping_the_volatile_keyword_clears_the_flag() {
    let (_d, db) = open_db();
    let with = "
        namespace acme
        define predicate lives_in { kind: Fact object: Value<text> volatile: true }
        ";
    let without = "
        namespace acme
        define predicate lives_in { kind: Fact object: Value<text> }
        ";
    upload(&db, with).expect("upload v1");
    let wtxn = db.write_txn().unwrap();
    let predicate = predicate_id_by_qname(&wtxn, DeclScope::base("acme"), "lives_in")
        .unwrap()
        .expect("declared");
    drop(wtxn);
    let subject = make_entity(&db, "Ada");
    let statement = brain_core::Statement::new_root(
        brain_core::StatementId::new(),
        brain_core::StatementKind::Fact,
        brain_core::SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(brain_core::StatementValue::Text("Berlin".into())),
        brain_core::Polarity::Affirmed,
        TrustTier::Observed,
        brain_core::WriterChannel::first_party(1),
        0.9,
        brain_core::EvidenceRef::default(),
        ExtractorId::from(0),
        T0,
        1,
    );
    let wtxn = db.statement_write_txn().unwrap();
    let sid = brain_metadata::statement::statement_create(
        &wtxn,
        scope(),
        SessionId::DEFAULT,
        &statement,
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    upload(&db, without).expect("upload v2");

    assert_statement_survives(&db, sid, "acme:lives_in");

    let wtxn = db.write_txn().unwrap();
    let id = predicate_id_by_qname(&wtxn, DeclScope::base("acme"), "lives_in")
        .unwrap()
        .expect("declared");
    drop(wtxn);
    let rtxn = db.read_txn().unwrap();
    assert!(!predicate_is_volatile(&rtxn, id).unwrap());
}

// ---------------------------------------------------------------------------
// §6a — `hierarchy` on relation types: the tier gate.
// ---------------------------------------------------------------------------

/// A hierarchy edge decides contradiction for every space in the namespace,
/// so the declaration is refused below `ASSERTED`. The storage gate refuses
/// it too, not only the validator, because the setter is reachable without a
/// validated document.
#[test]
fn a_hierarchy_declared_below_asserted_is_refused() {
    let (_d, db) = open_db();
    let t = intern_type(&db, "within");
    for tier in [TrustTier::Reported, TrustTier::Observed] {
        let err = flag_hierarchy(&db, t, Some(tier)).expect_err("must be refused");
        assert!(
            matches!(err, HierarchyError::TierTooLow { .. }),
            "expected TierTooLow at {tier:?}, got {err}"
        );
    }
    let rtxn = db.read_txn().unwrap();
    assert!(
        hierarchy_relation_type_ids(&rtxn).unwrap().is_empty(),
        "a refused declaration must leave no hierarchy behind"
    );
}

/// `ASSERTED` and `CURATED` are admitted, and the tier is stored rather than
/// collapsed to a bare bit — the edge-admission rule reads which tier the
/// hierarchy was declared at.
#[test]
fn a_hierarchy_at_an_admitted_tier_stores_its_tier() {
    let (_d, db) = open_db();
    for (name, tier) in [
        ("within", TrustTier::Curated),
        ("part_of", TrustTier::Asserted),
    ] {
        let t = intern_type(&db, name);
        let subject = make_entity(&db, &format!("subject-{name}"));
        let finer = make_entity(&db, &format!("finer-{name}"));
        let coarser = make_entity(&db, &format!("coarser-{name}"));
        let predicate = intern_fact_pred(&db, "lives_in");
        let sid = write_fact(&db, subject, predicate, finer, 1);
        let rid = add_edge(&db, t, finer, coarser).expect("ordinary edge admitted");
        flag_hierarchy(&db, t, Some(tier)).expect("admitted");

        assert_statement_survives(&db, sid, "test:lives_in");
        assert_relation_survives(&db, rid, &format!("test:{name}"));
        let rtxn = db.read_txn().unwrap();
        let row: RelationTypeDefinition = rtxn
            .open_table(RELATION_TYPES_TABLE)
            .unwrap()
            .get(&t.raw())
            .unwrap()
            .expect("row")
            .value();
        assert!(row.is_hierarchy());
        assert_eq!(row.hierarchy_tier(), Some(tier));
    }
}

/// The schema keyword reaches the stored row: a document declaring
/// `hierarchy: curated` leaves a flagged relation type, and one that drops
/// the keyword clears it.
#[test]
fn the_hierarchy_keyword_reaches_the_stored_row() {
    let (_d, db) = open_db();
    upload(
        &db,
        "
        namespace acme
        define entity_type Place { attributes {} }
        define relation_type within {
            from: Place
            to: Place
            cardinality: many-to-one
            hierarchy: curated
        }
        ",
    )
    .expect("upload");

    let wtxn = db.write_txn().unwrap();
    let id = relation_type_id_by_qname(&wtxn, DeclScope::base("acme"), "within")
        .unwrap()
        .expect("declared");
    drop(wtxn);
    let rtxn = db.read_txn().unwrap();
    assert_eq!(hierarchy_relation_type_ids(&rtxn).unwrap(), vec![id]);
    let definition: RelationTypeDefinition = rtxn
        .open_table(RELATION_TYPES_TABLE)
        .unwrap()
        .get(&id.raw())
        .unwrap()
        .expect("declared relation type")
        .value();
    let place_type = brain_metadata::tables::relation_type::decode_entity_type_id(
        definition.from_entity_type_id,
    )
    .expect("Place endpoint constraint");
    drop(rtxn);

    let finer = EntityId::new();
    let coarser = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    for (entity, name) in [(finer, "Berlin"), (coarser, "Germany")] {
        let place = Entity::new_active(entity, place_type, name.into(), normalize_name(name), T0);
        entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope(),
            &place,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            T0,
        )
        .unwrap();
    }
    wtxn.commit().unwrap();
    let subject = make_entity(&db, "Ada");
    let predicate = intern_fact_pred(&db, "lives_in");
    let sid = write_fact(&db, subject, predicate, finer, 1);
    let rid = add_edge(&db, id, finer, coarser).expect("hierarchy edge admitted");

    upload(
        &db,
        "
        namespace acme
        define entity_type Place { attributes {} }
        define relation_type within {
            from: Place
            to: Place
            cardinality: many-to-one
        }
        ",
    )
    .expect("upload v2");
    assert_statement_survives(&db, sid, "test:lives_in");
    assert_relation_survives(&db, rid, "acme:within");
    let rtxn = db.read_txn().unwrap();
    assert!(
        hierarchy_relation_type_ids(&rtxn).unwrap().is_empty(),
        "dropping the keyword clears the flag"
    );
}

// ---------------------------------------------------------------------------
// §6a — acyclicity, at both points that can break it.
// ---------------------------------------------------------------------------

/// An edge proposed on a flagged type whose target already reaches its source
/// is refused. A cycle makes everything refine everything.
#[test]
fn an_edge_that_closes_a_cycle_is_refused_at_insertion() {
    let (_d, db) = open_db();
    let t = intern_type(&db, "within");
    flag_hierarchy(&db, t, Some(TrustTier::Curated)).expect("admitted");

    let ids = chain(&db, t, 2); // a → b → c
    let err = add_edge(&db, t, ids[2], ids[0]).expect_err("c -> a closes a cycle");
    assert!(
        matches!(
            err,
            RelationOpError::Hierarchy(HierarchyError::WouldCloseCycle { .. })
        ),
        "expected WouldCloseCycle, got {err}"
    );
}

/// The same edge on a type that is NOT a hierarchy is admitted: an ordinary
/// relation is free to form a cycle, because nothing resolves truth from it.
#[test]
fn a_cycle_on_a_non_hierarchy_type_is_admitted() {
    let (_d, db) = open_db();
    let t = intern_type(&db, "near");
    let ids = chain(&db, t, 2);
    add_edge(&db, t, ids[2], ids[0]).expect("an ordinary edge may close a cycle");
}

/// Flagging a type whose edges already contain a cycle is refused. Checking
/// only at edge proposal lets the edges be built first and the flag applied
/// afterwards, which admits the cycle with no check having ever run.
#[test]
fn flagging_a_type_whose_edges_already_cycle_is_refused() {
    let (_d, db) = open_db();
    let t = intern_type(&db, "within");

    // Built while the type is NOT a hierarchy, so the per-edge check is
    // correctly silent.
    let ids = chain(&db, t, 2);
    add_edge(&db, t, ids[2], ids[0]).expect("admitted: not yet a hierarchy");

    let err = flag_hierarchy(&db, t, Some(TrustTier::Curated)).expect_err("must be refused");
    assert!(
        matches!(err, HierarchyError::AlreadyCyclic { .. }),
        "expected AlreadyCyclic, got {err}"
    );
    let rtxn = db.read_txn().unwrap();
    assert!(hierarchy_relation_type_ids(&rtxn).unwrap().is_empty());
}

/// A cycle longer than the depth cap is still detected, because admission is
/// a reachability test rather than a depth probe. The same pair is beyond the
/// REFINEMENT walk's cap — so a check that reused that cap would admit this
/// edge, and every edge of every longer cycle, one at a time.
#[test]
fn a_cycle_longer_than_the_depth_cap_is_still_detected() {
    let (_d, db) = open_db();
    let t = intern_type(&db, "within");
    flag_hierarchy(&db, t, Some(TrustTier::Curated)).expect("admitted");

    let edges = usize::from(HIERARCHY_DEPTH_CAP) + 1;
    let ids = chain(&db, t, edges);
    let (first, last) = (ids[0], ids[edges]);

    // The depth-capped walk cannot see this far, which is what makes the
    // distinction load-bearing.
    let rtxn = db.read_txn().unwrap();
    let h = DeclaredHierarchy::open(&rtxn, scope()).unwrap();
    assert!(
        !h.entity_refines(first, last).unwrap(),
        "the capped walk must not reach past {HIERARCHY_DEPTH_CAP} edges"
    );
    drop(h);
    drop(rtxn);

    // The unbounded admission test does.
    let wtxn = db.write_txn().unwrap();
    assert!(
        hierarchy_edge_closes_cycle(&wtxn, scope(), t, last, first).unwrap(),
        "admission must be unbounded reachability, not a depth probe"
    );
    drop(wtxn);

    let err = add_edge(&db, t, last, first).expect_err("the long cycle is refused");
    assert!(matches!(
        err,
        RelationOpError::Hierarchy(HierarchyError::WouldCloseCycle { .. })
    ));
}

/// A self-edge is a cycle of length one.
#[test]
fn a_self_edge_on_a_hierarchy_is_refused() {
    let (_d, db) = open_db();
    let t = intern_type(&db, "within");
    flag_hierarchy(&db, t, Some(TrustTier::Curated)).expect("admitted");
    let e = make_entity(&db, "solo");
    let err = add_edge(&db, t, e, e).expect_err("a self-edge closes a cycle");
    assert!(matches!(
        err,
        RelationOpError::Hierarchy(HierarchyError::WouldCloseCycle { .. })
    ));
}

/// Acyclicity holds over the UNION of flagged types, not per type: a cycle
/// assembled from two hierarchy relation types is still a cycle, and the
/// refinement walk would read it.
#[test]
fn a_cycle_across_two_hierarchy_types_is_refused() {
    let (_d, db) = open_db();
    let within = intern_type(&db, "within");
    let part_of = intern_type(&db, "part_of");
    flag_hierarchy(&db, within, Some(TrustTier::Curated)).expect("admitted");
    flag_hierarchy(&db, part_of, Some(TrustTier::Asserted)).expect("admitted");

    let a = make_entity(&db, "a");
    let b = make_entity(&db, "b");
    add_edge(&db, within, a, b).expect("a -> b");
    let err = add_edge(&db, part_of, b, a).expect_err("b -> a closes the cycle");
    assert!(matches!(
        err,
        RelationOpError::Hierarchy(HierarchyError::WouldCloseCycle { .. })
    ));
}

// ---------------------------------------------------------------------------
// §6a — the refinement walk.
// ---------------------------------------------------------------------------

/// The walk finds a coarser ancestor within the cap and does not beyond it.
/// §15's hierarchy depth cap bounds latency on the correction path; a true
/// refinement deeper than the cap is reported as unrelated, which reaches a
/// later rung rather than a wrong answer.
#[test]
fn the_refinement_walk_finds_a_parent_within_the_cap_and_not_beyond() {
    let (_d, db) = open_db();
    let t = intern_type(&db, "within");
    flag_hierarchy(&db, t, Some(TrustTier::Curated)).expect("admitted");

    let cap = usize::from(HIERARCHY_DEPTH_CAP);
    let ids = chain(&db, t, cap + 1);

    let rtxn = db.read_txn().unwrap();
    let h = DeclaredHierarchy::open(&rtxn, scope()).unwrap();

    assert!(
        h.refines(&obj(ids[0]), &obj(ids[1])),
        "one edge up is a refinement"
    );
    assert!(
        h.refines(&obj(ids[0]), &obj(ids[cap])),
        "exactly {cap} edges up is still within the cap"
    );
    assert!(
        !h.refines(&obj(ids[0]), &obj(ids[cap + 1])),
        "one edge past the cap is reported as unrelated"
    );
    assert!(
        !h.refines(&obj(ids[1]), &obj(ids[0])),
        "refinement is directional: the coarser does not refine the finer"
    );
}

/// With no declared hierarchy nothing refines anything, so an absent ontology
/// degrades precision and never correctness: the ladder passes to world time.
#[test]
fn with_no_declared_hierarchy_nothing_refines_anything() {
    let (_d, db) = open_db();
    // Edges exist; no type is flagged.
    let t = intern_type(&db, "within");
    let ids = chain(&db, t, 2);

    let rtxn = db.read_txn().unwrap();
    let h = DeclaredHierarchy::open(&rtxn, scope()).unwrap();
    assert!(h.is_empty());
    assert!(!h.refines(&obj(ids[0]), &obj(ids[1])));
    assert!(!h.refines(&obj(ids[0]), &obj(ids[2])));
}

/// The walk reads only flagged types. An unflagged edge in the middle of a
/// chain breaks it: refinement follows the declared hierarchy, not the graph.
#[test]
fn the_walk_reads_only_flagged_relation_types() {
    let (_d, db) = open_db();
    let within = intern_type(&db, "within");
    let near = intern_type(&db, "near");
    flag_hierarchy(&db, within, Some(TrustTier::Curated)).expect("admitted");

    let a = make_entity(&db, "a");
    let b = make_entity(&db, "b");
    let c = make_entity(&db, "c");
    add_edge(&db, within, a, b).expect("a -> b, hierarchy");
    add_edge(&db, near, b, c).expect("b -> c, ordinary");

    let rtxn = db.read_txn().unwrap();
    let h = DeclaredHierarchy::open(&rtxn, scope()).unwrap();
    assert!(h.refines(&obj(a), &obj(b)));
    assert!(
        !h.refines(&obj(a), &obj(c)),
        "an unflagged edge is not a hierarchy edge"
    );
}

/// The hierarchy's EDGES are per space, and that is the only scope they can
/// have.
///
/// The `hierarchy` flag is namespace-wide, because a relation TYPE is (§6b).
/// Its edges are not: an edge is a relation row and a relation row carries
/// `(namespace, space)`. `EDGES_TABLE` itself carries no scope, so the
/// relation sidecar is the wall, and the walk reads one space's edges.
///
/// The second assertion is why a namespace-wide walk would buy nothing: an
/// entity id is minted PER SPACE, so one name resolves to two distinct ids in
/// two spaces (§3c — an entity lives at space scope and crosses only by
/// `kb_ref`, a column and not a join). Dropping the space comparison would
/// not let one space's "Berlin within Germany" decide the other's truth; it
/// would only admit edges whose endpoint ids no claim in the reading space
/// can ever carry.
#[test]
fn the_walk_does_not_cross_a_space_boundary() {
    let (_d, db) = open_db();
    let t = intern_type(&db, "within");
    flag_hierarchy(&db, t, Some(TrustTier::Curated)).expect("admitted");
    let ids = chain(&db, t, 1);

    let other = RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xCD; 16]);
    let rtxn = db.read_txn().unwrap();
    let here = DeclaredHierarchy::open(&rtxn, scope()).unwrap();
    let there = DeclaredHierarchy::open(&rtxn, other).unwrap();
    assert!(here.refines(&obj(ids[0]), &obj(ids[1])));
    assert!(
        !there.refines(&obj(ids[0]), &obj(ids[1])),
        "another space's hierarchy must not read these edges"
    );
    drop(rtxn);

    // One name, two spaces, two ids.
    let here_berlin = make_entity(&db, "Berlin");
    let there_berlin = make_entity_in(&db, other, "Berlin");
    assert_ne!(
        here_berlin, there_berlin,
        "the same name in two spaces is two entities, so a namespace-wide \
         walk has no shared id to resolve over"
    );
}

/// A literal object never participates in the declared walk. §6a refuses a
/// string ontology outright, and the only refinement it ever offered a
/// literal — interval containment — it then withholds, so there is no second
/// path for a literal to refine by.
#[test]
fn a_literal_object_refines_nothing_through_the_declared_walk() {
    let (_d, db) = open_db();
    let t = intern_type(&db, "within");
    flag_hierarchy(&db, t, Some(TrustTier::Curated)).expect("admitted");
    let ids = chain(&db, t, 1);

    let rtxn = db.read_txn().unwrap();
    let h = DeclaredHierarchy::open(&rtxn, scope()).unwrap();
    let text = StatementObject::Value(brain_core::StatementValue::Text("Germany".into()));
    assert!(!h.refines(&obj(ids[0]), &text));
    assert!(!h.refines(&text, &obj(ids[1])));
}

// ---------------------------------------------------------------------------
// §6c rung 2 on the production write path.
// ---------------------------------------------------------------------------

/// The write path hands the ladder the hierarchy this scope DECLARED, so
/// rung 2 can fire at all.
///
/// Every other rung is closed off on purpose: the tiers are equal (rung 1
/// passes), the two claims come from different writer channels and the
/// predicate is not volatile (rung 3 cannot fire). So the only thing that can
/// move the cell is the declared edge. The control is the same corpus with
/// the `hierarchy` flag cleared: there the coarser claim coexists, which is
/// what a regression that reached the right answer by tier or by recency
/// would also do — and it is a different answer from the one asserted here.
#[test]
fn the_refinement_rung_fires_from_the_declared_hierarchy_on_a_write() {
    let (_d, db) = open_db();
    let t = intern_type(&db, "within");
    flag_hierarchy(&db, t, Some(TrustTier::Curated)).expect("admitted");

    let berlin = make_entity(&db, "Berlin");
    let germany = make_entity(&db, "Germany");
    add_edge(&db, t, berlin, germany).expect("hierarchy edge admitted");

    let who = make_entity(&db, "Ada");
    let pred = intern_fact_pred(&db, "lives_in");

    // The finer claim is on record. The coarser one arrives from another
    // channel at the same tier.
    let fine = write_fact(&db, who, pred, berlin, 1);
    let coarse = write_fact(&db, who, pred, germany, 2);

    assert_eq!(
        coarse, fine,
        "ABSORB: the coarser claim must fold into the finer one on record. \
         Only rung 2 produces a fold here — no other rung can return an id \
         that is not the incoming claim's own"
    );

    let rtxn = db.read_txn().unwrap();
    let cell =
        brain_metadata::statement::statement_cell_read(&rtxn, scope(), who, pred, 0).unwrap();
    assert_eq!(
        cell.claims.iter().map(|s| s.id).collect::<Vec<_>>(),
        vec![fine],
        "and the cell must still hold one claim — the finer one"
    );
}

/// With the `hierarchy` flag cleared the same corpus coexists, so the test
/// above is measuring the declared edge and not the shape of the pair.
#[test]
fn the_same_pair_coexists_when_the_type_is_not_a_hierarchy() {
    let (_d, db) = open_db();
    let t = intern_type(&db, "within");
    // Deliberately NOT flagged.
    let berlin = make_entity(&db, "Berlin");
    let germany = make_entity(&db, "Germany");
    add_edge(&db, t, berlin, germany).expect("ordinary edge admitted");

    let who = make_entity(&db, "Ada");
    let pred = intern_fact_pred(&db, "lives_in");

    let fine = write_fact(&db, who, pred, berlin, 1);
    let coarse = write_fact(&db, who, pred, germany, 2);
    assert_ne!(
        coarse, fine,
        "an undeclared hierarchy must not fold: absence degrades precision, \
         never correctness"
    );

    let rtxn = db.read_txn().unwrap();
    let cell =
        brain_metadata::statement::statement_cell_read(&rtxn, scope(), who, pred, 0).unwrap();
    assert_eq!(cell.claims.len(), 2, "both claims stay in the cell");
    assert_eq!(cell.current(T0 + 1).count(), 2);
}

/// A finer claim arriving against a coarser one on record supersedes it, and
/// rung 2 is the only rung that can do so here.
#[test]
fn a_finer_incoming_claim_supersedes_the_coarser_one_on_record() {
    let (_d, db) = open_db();
    let t = intern_type(&db, "within");
    flag_hierarchy(&db, t, Some(TrustTier::Curated)).expect("admitted");

    let berlin = make_entity(&db, "Berlin");
    let germany = make_entity(&db, "Germany");
    add_edge(&db, t, berlin, germany).expect("hierarchy edge admitted");

    let who = make_entity(&db, "Ada");
    let pred = intern_fact_pred(&db, "lives_in");

    let coarse = write_fact(&db, who, pred, germany, 1);
    let fine = write_fact(&db, who, pred, berlin, 2);
    assert_ne!(fine, coarse, "the finer claim is a row of its own");

    let rtxn = db.read_txn().unwrap();
    let cell =
        brain_metadata::statement::statement_cell_read(&rtxn, scope(), who, pred, 0).unwrap();
    let current: Vec<_> = cell.current(T0 + 1).map(|s| s.id).collect();
    assert_eq!(
        current,
        vec![fine],
        "the coarser claim must be superseded, not left current beside the \
         finer one"
    );
    let was_coarse = cell.claims.iter().find(|s| s.id == coarse).expect("kept");
    assert_eq!(
        was_coarse.currency,
        brain_core::Currency::Superseded,
        "superseded, never deleted — §7's record axis keeps it"
    );
}

// ---------------------------------------------------------------------------
// §6a — interval containment, and why the rung has no input for it.
// ---------------------------------------------------------------------------

/// Only a stated period carries two bounds, and resolution compares it by its
/// single form, never by containment.
///
/// §6a: "a statement's object carries a point (text, integer, float, bool, an
/// instant, or opaque bytes) and **never an interval**, so there is nothing
/// for a point to be inside and the rung has no input." A stated time may name
/// a period (an outage "10:05 to 10:19" → `T10:05/T10:19`); it is the one value
/// with two bounds, and it matches only the same period. The match is
/// exhaustive over `StatementValue`, so another range-valued variant fails to
/// compile here and the gap stays visible.
#[test]
fn only_a_stated_period_has_two_bounds_and_it_matches_only_itself() {
    use brain_core::{StatedTime, StatementValue as V};
    let time = |value: &str| V::Time(StatedTime::parse(value).unwrap());
    for (v, two_bounds) in [
        (V::Text("2019".into()), false),
        (V::Integer(2019), false),
        (V::Float(2019.0), false),
        (V::Bool(true), false),
        (V::UnixNanos(T0), false),
        (V::Blob(vec![1, 2, 3]), false),
        (time("T09:30"), false),
        (time("2026-12-21"), false),
        (time("T10:05/T10:19"), true),
    ] {
        let bounded = match &v {
            V::Text(_)
            | V::Integer(_)
            | V::Float(_)
            | V::Bool(_)
            | V::UnixNanos(_)
            | V::Blob(_) => false,
            V::Time(stated) => stated.is_period(),
        };
        assert_eq!(bounded, two_bounds, "{v:?}");
    }
    let outage = time("T10:05/T10:19");
    assert!(outage.matches(&time("T10:05/T10:19")));
    assert!(
        !time("T10:00/T11:00").matches(&outage),
        "containment is no match"
    );
}

/// Containment answers "no refinement" at every boundary a range comparison
/// would have decided, so no boundary case refines by accident.
///
/// §6a withholds interval containment for literals rather than implementing
/// it, and asks for "a test [that] pins the current answer so the gap stays
/// visible rather than being assumed closed". The four cases are the ones a
/// containment implementation would have to get right: strictly inside,
/// EQUAL BOUNDS, an OPEN END, and the JUST-OUTSIDE case that must not
/// refine. All four answer alike, and they answer `false` — a literal pair
/// falls to world time or to a contest and is never recognised as a
/// narrowing.
#[test]
fn literal_bounds_never_refine_at_any_boundary() {
    use brain_core::StatementValue as V;

    let (_d, db) = open_db();
    let t = intern_type(&db, "within");
    flag_hierarchy(&db, t, Some(TrustTier::Curated)).expect("admitted");
    // A declared, non-empty hierarchy: the walk is live, it simply has no
    // input for these pairs.
    let ids = chain(&db, t, 1);
    let rtxn = db.read_txn().unwrap();
    let h = DeclaredHierarchy::open(&rtxn, scope()).unwrap();
    assert!(
        h.refines(&obj(ids[0]), &obj(ids[1])),
        "the hierarchy must be live, or this test proves nothing"
    );

    let year = T0;
    let march = T0 + 60 * 86_400 * 1_000_000_000;
    let after = T0 + 400 * 86_400 * 1_000_000_000;

    // Each pair is (finer-looking, coarser-looking) under a containment
    // reading of the two instants.
    let cases: [(&str, V, V); 5] = [
        ("strictly inside", V::UnixNanos(march), V::UnixNanos(year)),
        ("equal bounds", V::UnixNanos(year), V::UnixNanos(year)),
        ("just outside", V::UnixNanos(after), V::UnixNanos(year)),
        // An open end is `None` on the claim's window, which never reaches
        // the object at all; the nearest thing an object can carry is a
        // bound with no partner.
        ("open end", V::UnixNanos(year), V::Integer(i64::MAX)),
        ("numeric inside", V::Integer(5), V::Integer(10)),
    ];
    for (name, finer, coarser) in cases {
        let (f, c) = (
            StatementObject::Value(finer),
            StatementObject::Value(coarser),
        );
        assert!(
            !h.refines(&f, &c),
            "{name}: a literal pair must not refine — §6a withholds the rung"
        );
        assert!(
            !h.refines(&c, &f),
            "{name}: and it must not refine in the other direction either"
        );
    }
}

// ---------------------------------------------------------------------------
// The schema path refuses a hostile declaration the same way.
// ---------------------------------------------------------------------------

/// A document whose hierarchy relation type already has a cyclic edge set is
/// refused at upload, so the refusal cannot be reached by declaring the type
/// plainly, building the cycle, then re-declaring it as a hierarchy.
#[test]
fn an_upload_that_would_flag_an_existing_cycle_is_refused() {
    let (_d, db) = open_db();
    let plain = "
        namespace acme
        define relation_type within {
            from: Any
            to: Any
            cardinality: many-to-many
        }
        ";
    upload(&db, plain).expect("upload v1");

    let wtxn = db.write_txn().unwrap();
    let t = relation_type_id_by_qname(&wtxn, DeclScope::base("acme"), "within")
        .unwrap()
        .expect("declared");
    drop(wtxn);

    let ids = chain(&db, t, 2);
    add_edge(&db, t, ids[2], ids[0]).expect("admitted: not yet a hierarchy");

    let as_hierarchy = "
        namespace acme
        define relation_type within {
            from: Any
            to: Any
            cardinality: many-to-many
            hierarchy: curated
        }
        ";
    let err = upload(&db, as_hierarchy).expect_err("the upload must be refused");
    assert!(
        matches!(
            err,
            SchemaStoreError::Apply(SchemaApplyError::Hierarchy(
                HierarchyError::AlreadyCyclic { .. }
            ))
        ),
        "expected an AlreadyCyclic apply failure, got {err}"
    );
}

/// The write-transaction walk agrees with the read-transaction one, and sees a
/// hierarchy declared inside the SAME transaction. That is the whole reason it
/// exists: the statement write path resolves a cell inside the transaction
/// that is writing the claim, and a snapshot taken before the write would let
/// an upload and a statement in one transaction disagree about what refines
/// what.
#[test]
fn the_write_txn_walk_sees_a_hierarchy_declared_in_its_own_transaction() {
    let (_d, db) = open_db();
    let t = intern_type(&db, "within");
    let ids = chain(&db, t, 2);

    let wtxn = db.write_txn().unwrap();
    // Before the declaration lands, nothing refines anything.
    let before = DeclaredHierarchyW::open(&wtxn, scope()).unwrap();
    assert!(before.is_empty());
    assert!(!before.refines(&obj(ids[0]), &obj(ids[1])));
    drop(before);

    relation_type_set_hierarchy(&wtxn, t, Some(TrustTier::Curated)).unwrap();

    let after = DeclaredHierarchyW::open(&wtxn, scope()).unwrap();
    assert!(!after.is_empty());
    assert!(after.refines(&obj(ids[0]), &obj(ids[1])));
    assert!(after.refines(&obj(ids[0]), &obj(ids[2])));
    assert!(!after.refines(&obj(ids[2]), &obj(ids[0])));
    drop(after);
    wtxn.commit().unwrap();

    // And the committed read-transaction walk agrees.
    let rtxn = db.read_txn().unwrap();
    let h = DeclaredHierarchy::open(&rtxn, scope()).unwrap();
    assert!(h.refines(&obj(ids[0]), &obj(ids[2])));
}
