//! Graph and knowledge guarantees of the metadata store, proved against the
//! stored rows rather than the operation's answer.
//!
//! After every merge, unmerge, supersede, retract, resolve, forget and restore
//! these tests read back each affected row: the statement row (subject,
//! version, currency), its by-subject and cell index rows, its supersession
//! history and chain-table keys, the relation sidecar, and the typed edge rows
//! under each endpoint in both directions.
//!
//! - `merge_chain`: unmerging any link of a merge tree, in any order, returns
//!   every statement, relation, index, chain and edge row to the never-merged
//!   state.
//! - `unmerge`: an unmerge never leaves a supersession chain spanning two
//!   subjects and is refused once either side is tombstoned.
//! - `contest`: a withdrawn contestant (retracted or unsupported) closes its
//!   contest and is never resolved back to current.
//! - `relation`: cardinality holds after a merge and for symmetric types in
//!   either id order; a namespace relation never hangs off a tombstoned or
//!   merged endpoint.
//! - `traversal`: `truncated` is exact at the node budget and at the 1000-row
//!   read cap, and the type filter is applied before the cap.
//! - `supersession`: history pages tile a chain exactly across a merge.
//! - `evidence`: a claim at the inline evidence cap survives losing all but
//!   one citation and returns whole when they are restored in any order.
//! - `sets`: an unmerge returns a holder's set members exactly.
//!
//! A test marked `#[ignore = "bug: …"]` asserts the correct behaviour that
//! reading the code says the store does not have yet; each is listed in
//! `.work/findings/367-brain-db-deep-tests-bugs.md`.

use brain_core::{
    Cardinality, Currency, Entity, EntityId, EntityType, EntityTypeId, EvidenceEntry, EvidenceRef,
    ExtractorId, MemoryId, NamespaceId, Polarity, PredicateId, Relation, RelationId,
    RelationTypeId, RequestId, SessionId, SpaceId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_metadata::entity::merge::{merge_entity, unmerge_entity, EntityMergeOpError, MergeActor};
use brain_metadata::tables::edge::{EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE};
use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use brain_metadata::tables::statement::{
    STATEMENTS_BY_CELL_TABLE, STATEMENTS_BY_OBJECT_ENTITY_TABLE, STATEMENTS_BY_SUBJECT_ID_TABLE,
    STATEMENTS_BY_SUBJECT_TABLE, STATEMENT_CHAIN_TABLE,
};
use brain_metadata::test_support::FixtureGraphWrite;
use brain_metadata::{
    entity_get, entity_put_named, entity_tombstone, normalize_name, predicate_intern,
    relation_create, relation_get, relation_list_from, relation_list_to, relation_type_intern,
    statement_cell_read, statement_create, statement_get, statement_history,
    statement_history_page, statement_list, statement_supersede, traverse, DeclScope, MetadataDb,
    RelationAttribution, RelationListFilter, RowScope, StatementListFilter, TraversalConfig,
    TraversalDirection,
};
use redb::ReadableTable;

const T0: u64 = 1_700_000_000_000_000_000;
const SECOND: u64 = 1_000_000_000;
const GRACE_SECS: u64 = 7 * 24 * 60 * 60;

// ---------------------------------------------------------------------------
// Shared fixture: one store, one scope, Person entities, per-slot vocabulary.
// ---------------------------------------------------------------------------

fn scope() -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0x67; 16])
}

fn open_db() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("metadata.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    );
    (dir, db)
}

fn put_entity_in(wtxn: &redb::WriteTransaction, id: EntityId, name: &str) {
    entity_put_named(
        wtxn,
        &fixture_entity_keys(),
        scope(),
        &Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.into(),
            normalize_name(name),
            T0,
        ),
        Some(FIXTURE_SUBJECT),
        SessionId::NONE,
        MemoryId::from_raw(1),
        T0,
    )
    .unwrap();
}

fn put_entity(db: &MetadataDb, name: &str) -> EntityId {
    let id = EntityId::new();
    put_entity_with_id(db, id, name);
    id
}

fn put_entity_with_id(db: &MetadataDb, id: EntityId, name: &str) {
    let wtxn = FixtureGraphWrite::begin(db, scope(), T0);
    put_entity_in(&wtxn, id, name);
    wtxn.publish();
}

/// A Fact predicate with an Entity or Value object; `single` declares it
/// single-valued so two differing claims in one cell meet the ladder.
fn intern_pred(db: &MetadataDb, name: &str, object_kind: u8, single: bool) -> PredicateId {
    let wtxn = db.write_txn().unwrap();
    let id = predicate_intern(
        &wtxn,
        DeclScope::base("test"),
        name,
        Some(StatementKind::Fact),
        object_kind,
        1,
        "",
        single,
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

const OBJECT_ENTITY: u8 = 1;
const OBJECT_VALUE: u8 = 2;

fn intern_rel_type(
    db: &MetadataDb,
    name: &str,
    cardinality: Cardinality,
    symmetric: bool,
) -> RelationTypeId {
    let wtxn = db.write_txn().unwrap();
    let id = relation_type_intern(
        &wtxn,
        DeclScope::base("test"),
        name,
        None,
        None,
        cardinality,
        symmetric,
        1,
        "",
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

fn text(value: &str) -> StatementObject {
    StatementObject::Value(StatementValue::Text(value.into()))
}

fn root_claim(subject: EntityId, predicate: PredicateId, object: StatementObject) -> Statement {
    Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        object,
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::default(),
        ExtractorId::from(0),
        T0,
        1,
    )
}

fn create_claim(db: &MetadataDb, s: &Statement, at: u64) -> StatementId {
    let wtxn = FixtureGraphWrite::begin(db, scope(), at);
    let id = statement_create(&wtxn, scope(), SessionId::NONE, s, at).unwrap();
    wtxn.publish();
    id
}

fn new_relation(rt: RelationTypeId, from: EntityId, to: EntityId, symmetric: bool) -> Relation {
    Relation::new_root(
        RelationId::new(),
        rt,
        from,
        to,
        0.9,
        Vec::new(),
        ExtractorId::from(0),
        T0,
        symmetric,
    )
}

fn create_relation(db: &MetadataDb, r: &Relation) -> RelationId {
    let wtxn = FixtureGraphWrite::begin(db, scope(), T0);
    let id = relation_create(
        &wtxn,
        scope(),
        &RelationAttribution::Unattributed,
        SessionId::NONE,
        r,
        T0,
    )
    .unwrap();
    wtxn.publish();
    id
}

fn try_create_relation(
    db: &MetadataDb,
    r: &Relation,
) -> Result<RelationId, brain_metadata::RelationOpError> {
    let wtxn = FixtureGraphWrite::begin(db, scope(), T0);
    let out = relation_create(
        &wtxn,
        scope(),
        &RelationAttribution::Unattributed,
        SessionId::NONE,
        r,
        T0,
    );
    if out.is_ok() {
        wtxn.publish();
    }
    out
}

fn merge(db: &MetadataDb, survivor: EntityId, merged: EntityId, at: u64) {
    let wtxn = FixtureGraphWrite::begin(db, scope(), at);
    merge_entity(
        &wtxn,
        survivor,
        merged,
        0.99,
        "duplicate".into(),
        MergeActor::Space([1; 16]),
        brain_metadata::entity::merge::MergeAuthority::Reviewer,
        GRACE_SECS,
        at,
    )
    .unwrap();
    wtxn.publish();
}

fn try_unmerge(db: &MetadataDb, merged: EntityId, at: u64) -> Result<EntityId, EntityMergeOpError> {
    let wtxn = FixtureGraphWrite::begin(db, scope(), at);
    let out = unmerge_entity(&wtxn, merged, MergeActor::Space([2; 16]), at);
    if out.is_ok() {
        wtxn.publish();
    }
    out
}

fn unmerge(db: &MetadataDb, merged: EntityId, at: u64) {
    try_unmerge(db, merged, at).unwrap();
}

fn statement(db: &MetadataDb, id: StatementId) -> Statement {
    let rtxn = db.read_txn().unwrap();
    statement_get(&rtxn, id).unwrap().expect("statement row")
}

fn relation(db: &MetadataDb, id: RelationId) -> Relation {
    let rtxn = db.read_txn().unwrap();
    relation_get(&rtxn, id).unwrap().expect("relation row")
}

fn all_relations() -> RelationListFilter {
    RelationListFilter {
        relation_type: None,
        current_only: false,
        limit: 0,
    }
}

fn subject_filter(subject: EntityId) -> StatementListFilter {
    StatementListFilter {
        subject: Some(subject),
        predicate: None,
        kind: None,
        current_only: false,
        min_confidence: None,
        limit: 0,
    }
}

/// Ids of every statement the by-subject index files under `subject`.
fn listed_under(db: &MetadataDb, subject: EntityId) -> Vec<StatementId> {
    let rtxn = db.read_txn().unwrap();
    let mut ids: Vec<StatementId> = statement_list(&rtxn, scope(), &subject_filter(subject))
        .unwrap()
        .into_iter()
        .map(|s| s.id)
        .collect();
    ids.sort_by_key(|id| id.to_bytes());
    ids
}

/// Ids of every claim the cell index files under `(subject, predicate)`.
fn cell_ids(db: &MetadataDb, subject: EntityId, predicate: PredicateId) -> Vec<StatementId> {
    let rtxn = db.read_txn().unwrap();
    let mut ids: Vec<StatementId> = statement_cell_read(&rtxn, scope(), subject, predicate, 0)
        .unwrap()
        .claims
        .into_iter()
        .map(|s| s.id)
        .collect();
    ids.sort_by_key(|id| id.to_bytes());
    ids
}

fn history_ids(db: &MetadataDb, anchor: StatementId) -> Vec<StatementId> {
    let rtxn = db.read_txn().unwrap();
    statement_history(&rtxn, scope(), anchor)
        .unwrap()
        .into_iter()
        .map(|s| s.id)
        .collect()
}

/// `(relation id, from, to)` of every relation the edge rows file under
/// `entity` in one direction.
fn edges_of(
    db: &MetadataDb,
    entity: EntityId,
    outgoing: bool,
) -> Vec<(RelationId, EntityId, EntityId)> {
    let rtxn = db.read_txn().unwrap();
    let rows = if outgoing {
        relation_list_from(&rtxn, scope(), entity, &all_relations()).unwrap()
    } else {
        relation_list_to(&rtxn, scope(), entity, &all_relations()).unwrap()
    };
    let mut out: Vec<_> = rows
        .into_iter()
        .map(|r| (r.id, r.from_entity, r.to_entity))
        .collect();
    out.sort_by_key(|(id, ..)| id.to_bytes());
    out.dedup();
    out
}

fn chain_versions(db: &MetadataDb, root: StatementId) -> Vec<(u32, StatementId)> {
    let s = scope();
    let rtxn = db.read_txn().unwrap();
    let t = rtxn.open_table(STATEMENT_CHAIN_TABLE).unwrap();
    let lo = (s.namespace_id, s.space_id_bytes, root.to_bytes(), 0u32);
    let hi = (s.namespace_id, s.space_id_bytes, root.to_bytes(), u32::MAX);
    t.range(lo..=hi)
        .unwrap()
        .map(|e| {
            let (k, v) = e.unwrap();
            (k.value().3, StatementId::from(v.value()))
        })
        .collect()
}

fn traverse_from(db: &MetadataDb, start: EntityId, depth: u8) -> Vec<EntityId> {
    let rtxn = db.read_txn().unwrap();
    let config = TraversalConfig {
        max_depth: depth,
        current_only: false,
        ..TraversalConfig::default()
    };
    let out = traverse(
        &rtxn,
        scope(),
        start,
        &[],
        TraversalDirection::Both,
        &config,
    )
    .unwrap();
    let mut reached: Vec<EntityId> = out
        .paths
        .iter()
        .filter_map(|p| p.steps.last().map(|s| s.to))
        .collect();
    reached.sort_by_key(|e| e.to_bytes());
    reached
}

// ---------------------------------------------------------------------------
// Whole-store dump of every graph table a merge or unmerge writes.
// ---------------------------------------------------------------------------

type ChainKey = (u32, [u8; 16], [u8; 16], u32);
type SubjectKey = (u32, [u8; 16], [u8; 16], u8, u32, u8, [u8; 16]);
type CellKey = (u32, [u8; 16], [u8; 16], u32, u8, [u8; 16]);
type SubjectIdKey = (u32, [u8; 16], [u8; 16], [u8; 16]);

#[derive(Debug, PartialEq)]
struct TableDump {
    chain: Vec<(ChainKey, [u8; 16])>,
    by_subject: Vec<SubjectKey>,
    by_subject_id: Vec<SubjectIdKey>,
    by_cell: Vec<CellKey>,
    by_object: Vec<CellKey>,
    edges: Vec<(Vec<u8>, EdgeData)>,
    edges_reverse: Vec<(Vec<u8>, EdgeData)>,
}

fn dump_tables(db: &MetadataDb) -> TableDump {
    let rtxn = db.read_txn().unwrap();
    let chain = rtxn
        .open_table(STATEMENT_CHAIN_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|e| {
            let (k, v) = e.unwrap();
            (k.value(), v.value())
        })
        .collect();
    let by_subject = rtxn
        .open_table(STATEMENTS_BY_SUBJECT_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|e| e.unwrap().0.value())
        .collect();
    let by_subject_id = rtxn
        .open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|e| e.unwrap().0.value())
        .collect();
    let by_cell = rtxn
        .open_table(STATEMENTS_BY_CELL_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|e| e.unwrap().0.value())
        .collect();
    let by_object = rtxn
        .open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|e| e.unwrap().0.value())
        .collect();
    let edges = rtxn
        .open_table(EDGES_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|e| {
            let (k, v) = e.unwrap();
            (k.value().to_vec(), v.value())
        })
        .collect();
    let edges_reverse = rtxn
        .open_table(EDGES_REVERSE_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|e| {
            let (k, v) = e.unwrap();
            (k.value().to_vec(), v.value())
        })
        .collect();
    TableDump {
        chain,
        by_subject,
        by_subject_id,
        by_cell,
        by_object,
        edges,
        edges_reverse,
    }
}

/// Everything a reader sees of a graph: the rows, every per-entity index
/// read, every history and every cell, plus the raw tables behind them.
#[derive(Debug, PartialEq)]
struct GraphState {
    statements: Vec<Statement>,
    relations: Vec<Relation>,
    merged_into: Vec<Option<EntityId>>,
    listed: Vec<Vec<StatementId>>,
    cells: Vec<Vec<StatementId>>,
    histories: Vec<Vec<StatementId>>,
    outgoing: Vec<Vec<(RelationId, EntityId, EntityId)>>,
    incoming: Vec<Vec<(RelationId, EntityId, EntityId)>>,
    tables: TableDump,
}

fn graph_state(
    db: &MetadataDb,
    entities: &[EntityId],
    statements: &[(StatementId, EntityId, PredicateId)],
    relations: &[RelationId],
) -> GraphState {
    let rows: Vec<Statement> = statements
        .iter()
        .map(|(id, ..)| statement(db, *id))
        .collect();
    let rels = relations.iter().map(|id| relation(db, *id)).collect();
    let merged_into = {
        let rtxn = db.read_txn().unwrap();
        entities
            .iter()
            .map(|e| {
                entity_get(&rtxn, &fixture_entity_keys(), *e)
                    .unwrap()
                    .unwrap()
                    .merged_into
            })
            .collect()
    };
    GraphState {
        statements: rows,
        relations: rels,
        merged_into,
        listed: entities.iter().map(|e| listed_under(db, *e)).collect(),
        cells: statements
            .iter()
            .map(|(_, subject, pred)| cell_ids(db, *subject, *pred))
            .collect(),
        histories: statements
            .iter()
            .map(|(id, ..)| history_ids(db, *id))
            .collect(),
        outgoing: entities.iter().map(|e| edges_of(db, *e, true)).collect(),
        incoming: entities.iter().map(|e| edges_of(db, *e, false)).collect(),
        tables: dump_tables(db),
    }
}

mod merge_chain {
    //! Unmerging any link of a merge tree, in any order, restores the
    //! never-merged graph row for row.

    use super::*;
    use proptest::prelude::*;

    /// A chain A→B→C (A merged into B, then B into C) with one claim and one
    /// relation on A, and one claim on each of B and C.
    struct Chain {
        db: MetadataDb,
        _dir: tempfile::TempDir,
        a: EntityId,
        b: EntityId,
        c: EntityId,
        x: EntityId,
        claim_a: StatementId,
        claim_b: StatementId,
        claim_c: StatementId,
        pred_a: PredicateId,
        rel_ax: RelationId,
        entities: Vec<EntityId>,
        claims: Vec<(StatementId, EntityId, PredicateId)>,
    }

    fn chain() -> Chain {
        let (dir, db) = open_db();
        let a = put_entity(&db, "Chain A");
        let b = put_entity(&db, "Chain B");
        let c = put_entity(&db, "Chain C");
        let x = put_entity(&db, "Chain X");
        let pred_a = intern_pred(&db, "chain_a_lives_in", OBJECT_VALUE, false);
        let pred_b = intern_pred(&db, "chain_b_lives_in", OBJECT_VALUE, false);
        let pred_c = intern_pred(&db, "chain_c_lives_in", OBJECT_VALUE, false);
        let claim_a = create_claim(&db, &root_claim(a, pred_a, text("Lisbon")), T0);
        let claim_b = create_claim(&db, &root_claim(b, pred_b, text("Porto")), T0);
        let claim_c = create_claim(&db, &root_claim(c, pred_c, text("Faro")), T0);
        let knows = intern_rel_type(&db, "chain_knows", Cardinality::ManyToMany, false);
        let rel_ax = create_relation(&db, &new_relation(knows, a, x, false));
        Chain {
            db,
            _dir: dir,
            a,
            b,
            c,
            x,
            claim_a,
            claim_b,
            claim_c,
            pred_a,
            rel_ax,
            entities: vec![a, b, c, x],
            claims: vec![
                (claim_a, a, pred_a),
                (claim_b, b, pred_b),
                (claim_c, c, pred_c),
            ],
        }
    }

    impl Chain {
        fn state(&self) -> GraphState {
            graph_state(&self.db, &self.entities, &self.claims, &[self.rel_ax])
        }
    }

    /// Unmerging the inner link while B→C stands returns A's claim to A in
    /// every index: the by-subject list, the cell, one chain key and one
    /// history row, with nothing left under C.
    #[test]
    fn unmerging_the_inner_link_returns_its_claims_to_the_merged_entity_in_every_index() {
        let f = chain();
        let never_merged = f.state();
        let version_before = statement(&f.db, f.claim_a).version;
        merge(&f.db, f.b, f.a, T0 + SECOND);
        merge(&f.db, f.c, f.b, T0 + 2 * SECOND);
        assert_eq!(statement(&f.db, f.claim_a).subject, SubjectRef::Entity(f.c));

        unmerge(&f.db, f.a, T0 + 3 * SECOND);

        let row = statement(&f.db, f.claim_a);
        assert_eq!(row.subject, SubjectRef::Entity(f.a));
        assert_eq!(row.version, version_before);
        assert_eq!(listed_under(&f.db, f.a), vec![f.claim_a]);
        assert!(
            !listed_under(&f.db, f.c).contains(&f.claim_a),
            "C's by-subject index still files A's claim"
        );
        assert_eq!(cell_ids(&f.db, f.a, f.pred_a), vec![f.claim_a]);
        assert!(cell_ids(&f.db, f.c, f.pred_a).is_empty());
        assert_eq!(history_ids(&f.db, f.claim_a), vec![f.claim_a]);
        assert_eq!(
            chain_versions(&f.db, f.claim_a),
            vec![(version_before, f.claim_a)]
        );
        // B's own claim is still under C, where B→C put it.
        assert_eq!(statement(&f.db, f.claim_b).subject, SubjectRef::Entity(f.c));
        let mut under_c = vec![f.claim_b, f.claim_c];
        under_c.sort_by_key(|id| id.to_bytes());
        assert_eq!(listed_under(&f.db, f.c), under_c);

        unmerge(&f.db, f.b, T0 + 4 * SECOND);
        assert_eq!(f.state(), never_merged);
    }

    /// Unmerging the inner link while B→C stands moves A's relation edges
    /// back under A with the sidecar, so A reaches X again and C does not.
    #[test]
    fn unmerging_the_inner_link_moves_its_relation_edges_back_with_the_sidecar() {
        let f = chain();
        let never_merged = f.state();
        merge(&f.db, f.b, f.a, T0 + SECOND);
        merge(&f.db, f.c, f.b, T0 + 2 * SECOND);
        assert_eq!(edges_of(&f.db, f.c, true), vec![(f.rel_ax, f.c, f.x)]);

        unmerge(&f.db, f.a, T0 + 3 * SECOND);

        let r = relation(&f.db, f.rel_ax);
        assert_eq!((r.from_entity, r.to_entity), (f.a, f.x));
        assert_eq!(edges_of(&f.db, f.a, true), vec![(f.rel_ax, f.a, f.x)]);
        assert!(
            edges_of(&f.db, f.c, true).is_empty(),
            "edge rows stayed under C"
        );
        assert_eq!(edges_of(&f.db, f.x, false), vec![(f.rel_ax, f.a, f.x)]);
        assert_eq!(traverse_from(&f.db, f.a, 1), vec![f.x]);
        assert!(!traverse_from(&f.db, f.c, 1).contains(&f.x));

        unmerge(&f.db, f.b, T0 + 4 * SECOND);
        assert_eq!(f.state(), never_merged);
    }

    /// Unmerging the outer link first, then the inner one, is the order the
    /// audit trail was written in reverse, and restores every row.
    #[test]
    fn unmerging_a_chain_outer_link_first_restores_the_never_merged_graph() {
        let f = chain();
        let never_merged = f.state();
        merge(&f.db, f.b, f.a, T0 + SECOND);
        merge(&f.db, f.c, f.b, T0 + 2 * SECOND);

        unmerge(&f.db, f.b, T0 + 3 * SECOND);
        // A is still merged into B: its rows sit under B, none under C.
        assert_eq!(statement(&f.db, f.claim_a).subject, SubjectRef::Entity(f.b));
        assert_eq!(listed_under(&f.db, f.c), vec![f.claim_c]);
        assert_eq!(edges_of(&f.db, f.b, true), vec![(f.rel_ax, f.b, f.x)]);
        assert!(edges_of(&f.db, f.c, true).is_empty());

        unmerge(&f.db, f.a, T0 + 4 * SECOND);
        assert_eq!(f.state(), never_merged);
    }

    // -----------------------------------------------------------------
    // Property: random merge forests, unmerged in random orders.
    // -----------------------------------------------------------------

    #[derive(Clone, Debug)]
    struct ForestSpec {
        /// `parent[i]` is the survivor entity `i` merges into; always `> i`,
        /// so merging in index order never names a merged survivor.
        parent: Vec<Option<usize>>,
        /// Per entity, the objects of its claims: `None` a text value,
        /// `Some(j)` entity `j`.
        claims: Vec<Vec<Option<usize>>>,
        /// Per entity, the other endpoint of its one relation.
        relation_to: Vec<usize>,
        /// Sort keys deciding the unmerge order.
        unmerge_keys: Vec<u32>,
    }

    fn forest_spec() -> impl Strategy<Value = ForestSpec> {
        (3usize..=5)
            .prop_flat_map(|n| {
                (
                    Just(n),
                    prop::collection::vec((any::<bool>(), any::<u8>()), n),
                    prop::collection::vec(prop::collection::vec(prop::option::of(0..n), 1..=2), n),
                    prop::collection::vec(1..n, n),
                    prop::collection::vec(any::<u32>(), n),
                )
            })
            .prop_map(|(n, links, claims, rel_off, unmerge_keys)| {
                let mut parent: Vec<Option<usize>> = (0..n)
                    .map(|i| {
                        let (linked, pick) = links[i];
                        (linked && i + 1 < n).then(|| i + 1 + usize::from(pick) % (n - i - 1))
                    })
                    .collect();
                // At most three merge links above any entity.
                let mut hops = vec![0usize; n];
                for i in (0..n).rev() {
                    if let Some(p) = parent[i] {
                        if hops[p] + 1 > 3 {
                            parent[i] = None;
                        } else {
                            hops[i] = hops[p] + 1;
                        }
                    }
                }
                if parent.iter().all(Option::is_none) {
                    parent[0] = Some(1);
                }
                let relation_to = (0..n).map(|i| (i + rel_off[i]) % n).collect();
                ForestSpec {
                    parent,
                    claims,
                    relation_to,
                    unmerge_keys,
                }
            })
    }

    struct Forest {
        db: MetadataDb,
        _dir: tempfile::TempDir,
        entities: Vec<EntityId>,
        claims: Vec<(StatementId, EntityId, PredicateId)>,
        relations: Vec<RelationId>,
    }

    fn build_forest(spec: &ForestSpec) -> Forest {
        let (dir, db) = open_db();
        let entities: Vec<EntityId> = (0..spec.parent.len())
            .map(|i| put_entity(&db, &format!("Forest {i}")))
            .collect();
        let mut claims = Vec::new();
        let mut slot = 0usize;
        for (i, objects) in spec.claims.iter().enumerate() {
            for object in objects {
                let (kind, value) = match object {
                    Some(j) => (OBJECT_ENTITY, StatementObject::Entity(entities[*j])),
                    None => (OBJECT_VALUE, text(&format!("value {slot}"))),
                };
                // One predicate per claim: every claim is its own cell, so no
                // merge re-resolves a cell and only the reroute is exercised.
                let pred = intern_pred(&db, &format!("forest_p{slot}"), kind, false);
                let id = create_claim(&db, &root_claim(entities[i], pred, value), T0);
                claims.push((id, entities[i], pred));
                slot += 1;
            }
        }
        let mut relations = Vec::new();
        for (i, to) in spec.relation_to.iter().enumerate() {
            let symmetric = i % 2 == 1;
            let rt = intern_rel_type(
                &db,
                &format!("forest_r{i}"),
                Cardinality::ManyToMany,
                symmetric,
            );
            relations.push(create_relation(
                &db,
                &new_relation(rt, entities[i], entities[*to], symmetric),
            ));
        }
        Forest {
            db,
            _dir: dir,
            entities,
            claims,
            relations,
        }
    }

    impl Forest {
        fn state(&self) -> GraphState {
            graph_state(&self.db, &self.entities, &self.claims, &self.relations)
        }

        /// Merges every linked entity into its parent, children first.
        fn merge_all(&self, spec: &ForestSpec) -> Vec<usize> {
            let mut merged = Vec::new();
            for (i, p) in spec.parent.iter().enumerate() {
                if let Some(p) = p {
                    merge(
                        &self.db,
                        self.entities[*p],
                        self.entities[i],
                        T0 + (i as u64 + 1) * SECOND,
                    );
                    merged.push(i);
                }
            }
            merged
        }

        fn unmerge_in(&self, order: &[usize]) {
            for (k, i) in order.iter().enumerate() {
                unmerge(&self.db, self.entities[*i], T0 + (100 + k as u64) * SECOND);
            }
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 24, ..ProptestConfig::default() })]

        /// Undoing merges newest first restores the never-merged graph.
        #[test]
        fn unmerging_a_forest_newest_first_restores_every_row(spec in forest_spec()) {
            let f = build_forest(&spec);
            let never_merged = f.state();
            let mut merged = f.merge_all(&spec);
            merged.reverse();
            f.unmerge_in(&merged);
            prop_assert_eq!(f.state(), never_merged);
        }

        /// Undoing merges in any order restores the never-merged graph:
        /// every statement row, by-subject, cell, object and chain row,
        /// history, relation sidecar and edge row in both directions.
        #[test]
        fn unmerging_a_forest_in_any_order_restores_every_row(spec in forest_spec()) {
            let f = build_forest(&spec);
            let never_merged = f.state();
            let mut merged = f.merge_all(&spec);
            merged.sort_by_key(|i| spec.unmerge_keys[*i]);
            f.unmerge_in(&merged);
            prop_assert_eq!(f.state(), never_merged);
        }
    }
}

mod unmerge {
    //! An unmerge never leaves a supersession chain spanning two subjects,
    //! and is refused once either side of the merge is tombstoned.

    use super::*;

    /// A claim moved by a merge and then superseded on the survivor: after
    /// the unmerge no row's successor or chain lives on another subject.
    #[test]
    fn an_unmerge_never_leaves_a_supersession_chain_spanning_two_subjects() {
        let (_dir, db) = open_db();
        let s = put_entity(&db, "Survivor S");
        let m = put_entity(&db, "Merged M");
        let pred = intern_pred(&db, "unmerge_lives_in", OBJECT_VALUE, true);
        let r = create_claim(&db, &root_claim(m, pred, text("Oslo")), T0);
        merge(&db, s, m, T0 + SECOND);
        assert_eq!(statement(&db, r).subject, SubjectRef::Entity(s));

        let winner = root_claim(s, pred, text("Bergen"));
        let w = {
            let wtxn = FixtureGraphWrite::begin(&db, scope(), T0 + 2 * SECOND);
            let id =
                statement_supersede(&wtxn, scope(), SessionId::NONE, r, &winner, T0 + 2 * SECOND)
                    .unwrap();
            wtxn.publish();
            id
        };
        let w_row = statement(&db, w);
        assert_eq!(w_row.supersedes, Some(r));
        assert_eq!(statement(&db, r).superseded_by, Some(w));

        unmerge(&db, m, T0 + 3 * SECOND);

        let r_row = statement(&db, r);
        let w_row = statement(&db, w);
        assert_eq!(r_row.subject, SubjectRef::Entity(m));
        assert_eq!(w_row.subject, SubjectRef::Entity(s));
        for row in [&r_row, &w_row] {
            if let Some(next) = row.superseded_by {
                assert_eq!(
                    statement(&db, next).subject,
                    row.subject,
                    "successor on another subject"
                );
            }
            if let Some(prev) = row.supersedes {
                assert_eq!(
                    statement(&db, prev).subject,
                    row.subject,
                    "predecessor on another subject"
                );
            }
            let subjects: Vec<SubjectRef> = {
                let rtxn = db.read_txn().unwrap();
                statement_history(&rtxn, scope(), row.id)
                    .unwrap()
                    .into_iter()
                    .map(|h| h.subject)
                    .collect()
            };
            assert!(
                subjects.iter().all(|x| *x == row.subject),
                "history spans subjects"
            );
        }
        // Each cell answers from its own subject's claims.
        assert_eq!(cell_ids(&db, m, pred), vec![r]);
        assert_eq!(cell_ids(&db, s, pred), vec![w]);
        let rtxn = db.read_txn().unwrap();
        let m_cell = statement_cell_read(&rtxn, scope(), m, pred, 0).unwrap();
        assert_eq!(
            m_cell.current(T0 + 4 * SECOND).count(),
            1,
            "M's cell has no current claim"
        );
    }

    fn merged_pair() -> (
        tempfile::TempDir,
        MetadataDb,
        EntityId,
        EntityId,
        StatementId,
    ) {
        let (dir, db) = open_db();
        let s = put_entity(&db, "Tomb Survivor");
        let m = put_entity(&db, "Tomb Merged");
        let pred = intern_pred(&db, "tomb_lives_in", OBJECT_VALUE, false);
        let claim = create_claim(&db, &root_claim(m, pred, text("Rome")), T0);
        merge(&db, s, m, T0 + SECOND);
        (dir, db, s, m, claim)
    }

    fn tombstone(db: &MetadataDb, id: EntityId) {
        let wtxn = FixtureGraphWrite::begin(db, scope(), T0);
        entity_tombstone(&wtxn, &fixture_entity_keys(), id).unwrap();
        wtxn.publish();
    }

    /// Statements never go back to an entity tombstoned after the merge.
    #[test]
    fn an_unmerge_is_refused_once_the_merged_entity_is_tombstoned() {
        let (_dir, db, s, m, claim) = merged_pair();
        tombstone(&db, m);
        let err = try_unmerge(&db, m, T0 + 2 * SECOND).unwrap_err();
        assert!(
            matches!(err, EntityMergeOpError::Tombstoned(id) if id == m),
            "{err:?}"
        );
        assert_eq!(statement(&db, claim).subject, SubjectRef::Entity(s));
        assert_eq!(listed_under(&db, s), vec![claim]);
        assert!(listed_under(&db, m).is_empty());
    }

    /// Statements are never taken out of a survivor tombstoned after the merge.
    #[test]
    fn an_unmerge_is_refused_once_the_survivor_is_tombstoned() {
        let (_dir, db, s, m, claim) = merged_pair();
        tombstone(&db, s);
        let err = try_unmerge(&db, m, T0 + 2 * SECOND).unwrap_err();
        assert!(
            matches!(err, EntityMergeOpError::Tombstoned(id) if id == s),
            "{err:?}"
        );
        assert_eq!(statement(&db, claim).subject, SubjectRef::Entity(s));
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, &fixture_entity_keys(), m)
                .unwrap()
                .unwrap()
                .merged_into,
            Some(s)
        );
    }
}

mod supersession {
    //! History pages tile a chain exactly, across a merge that shifts the
    //! chain's versions.

    use super::*;

    /// A two-row chain on M: root `v1` and its successor.
    fn chain_on_merged() -> (
        tempfile::TempDir,
        MetadataDb,
        EntityId,
        EntityId,
        StatementId,
        StatementId,
    ) {
        let (dir, db) = open_db();
        let s = put_entity(&db, "History Survivor");
        let m = put_entity(&db, "History Merged");
        let pred = intern_pred(&db, "history_lives_in", OBJECT_VALUE, true);
        let first = create_claim(&db, &root_claim(m, pred, text("Paris")), T0);
        let second = {
            let wtxn = FixtureGraphWrite::begin(&db, scope(), T0 + SECOND);
            let id = statement_supersede(
                &wtxn,
                scope(),
                SessionId::NONE,
                first,
                &root_claim(m, pred, text("Lyon")),
                T0 + SECOND,
            )
            .unwrap();
            wtxn.publish();
            id
        };
        (dir, db, s, m, first, second)
    }

    /// A merge between two pages neither repeats nor skips a history row.
    #[test]
    fn history_pages_taken_across_a_merge_return_each_row_once() {
        let (_dir, db, s, m, first, second) = chain_on_merged();
        let page_one = {
            let rtxn = db.read_txn().unwrap();
            statement_history_page(&rtxn, scope(), first, None, 1).unwrap()
        };
        assert_eq!(
            page_one.rows.iter().map(|r| r.id).collect::<Vec<_>>(),
            vec![first]
        );
        assert!(page_one.has_more);
        assert_eq!(page_one.total, 2);

        merge(&db, s, m, T0 + 2 * SECOND);

        let page_two = {
            let rtxn = db.read_txn().unwrap();
            statement_history_page(&rtxn, scope(), first, page_one.last_statement_id, 1).unwrap()
        };
        assert_eq!(
            page_two.rows.iter().map(|r| r.id).collect::<Vec<_>>(),
            vec![second]
        );
        assert!(!page_two.has_more);
        assert_eq!(page_two.total, 2);
    }

    /// After a merge the chain is found from its root and from its tip, in
    /// version order, once each, with exactly one chain key per row.
    #[test]
    fn a_merged_chain_is_still_found_whole_from_its_root_and_its_tip() {
        let (_dir, db, s, m, first, second) = chain_on_merged();
        merge(&db, s, m, T0 + 2 * SECOND);

        assert_eq!(history_ids(&db, first), vec![first, second]);
        assert_eq!(history_ids(&db, second), vec![first, second]);
        let keys = chain_versions(&db, first);
        assert_eq!(keys.len(), 2);
        assert_eq!(
            keys.iter().map(|(_, id)| *id).collect::<Vec<_>>(),
            vec![first, second]
        );
        let rows = [statement(&db, first), statement(&db, second)];
        assert_eq!(keys[0].0, rows[0].version);
        assert_eq!(keys[1].0, rows[1].version);
        assert!(rows.iter().all(|r| r.subject == SubjectRef::Entity(s)));
        let page = {
            let rtxn = db.read_txn().unwrap();
            statement_history_page(&rtxn, scope(), first, None, 10).unwrap()
        };
        assert_eq!(page.total, 2);
        assert_eq!(
            page.rows.iter().map(|r| r.id).collect::<Vec<_>>(),
            vec![first, second]
        );
    }
}

mod relation {
    //! Relation cardinality after a merge and for symmetric types, and the
    //! endpoints a namespace relation may hang off.

    use super::*;

    fn current_from(db: &MetadataDb, entity: EntityId, rt: RelationTypeId) -> Vec<Relation> {
        let rtxn = db.read_txn().unwrap();
        relation_list_from(&rtxn, scope(), entity, &all_relations())
            .unwrap()
            .into_iter()
            .filter(|r| r.relation_type == rt && r.is_current(T0 + 100 * SECOND))
            .collect()
    }

    fn current_touching(db: &MetadataDb, entity: EntityId, rt: RelationTypeId) -> Vec<RelationId> {
        let rtxn = db.read_txn().unwrap();
        let mut ids: Vec<RelationId> = relation_list_from(&rtxn, scope(), entity, &all_relations())
            .unwrap()
            .into_iter()
            .chain(relation_list_to(&rtxn, scope(), entity, &all_relations()).unwrap())
            .filter(|r| r.relation_type == rt && r.is_current(T0 + 100 * SECOND))
            .map(|r| r.id)
            .collect();
        ids.sort_by_key(|id| id.to_bytes());
        ids.dedup();
        ids
    }

    /// A merge settles the ManyToOne slot before the next write.
    #[test]
    fn a_many_to_one_relation_can_still_be_updated_after_a_merge_doubled_it() {
        let (_dir, db) = open_db();
        let a = put_entity(&db, "Worker A");
        let b = put_entity(&db, "Worker B");
        let x = put_entity(&db, "Employer X");
        let y = put_entity(&db, "Employer Y");
        let z = put_entity(&db, "Employer Z");
        let works_at = intern_rel_type(&db, "works_at", Cardinality::ManyToOne, false);
        let ax = create_relation(&db, &new_relation(works_at, a, x, false));
        let by = create_relation(&db, &new_relation(works_at, b, y, false));

        merge(&db, a, b, T0 + SECOND);
        let after_merge = current_from(&db, a, works_at);
        assert_eq!(after_merge.len(), 1);
        let holder = after_merge[0].id;
        let loser = match holder {
            id if id == ax => by,
            id if id == by => ax,
            _ => panic!("unexpected slot holder {holder:?}"),
        };
        let settled = relation(&db, loser);
        assert_eq!(settled.from_entity, a);
        assert_eq!(settled.superseded_by, Some(holder));
        assert!(edges_of(&db, b, true).is_empty());

        let az = try_create_relation(&db, &new_relation(works_at, a, z, false))
            .expect("the next works_at from A settles the side");
        let current: Vec<RelationId> = current_from(&db, a, works_at)
            .iter()
            .map(|r| r.id)
            .collect();
        assert_eq!(current, vec![az], "exactly one current works_at from A");
        assert!(!relation(&db, ax).is_current(T0 + 100 * SECOND));
        assert!(!relation(&db, by).is_current(T0 + 100 * SECOND));
    }

    /// A symmetric OneToOne pair is replaced the same way whichever side of
    /// the existing pair the newcomer's id sorts on.
    #[test]
    fn a_symmetric_one_to_one_supersedes_the_old_pair_whatever_the_id_order() {
        for newcomer_sorts_first in [true, false] {
            let (_dir, db) = open_db();
            let mut ids = [EntityId::new(), EntityId::new(), EntityId::new()];
            ids.sort_by_key(|e| e.to_bytes());
            // (newcomer C, shared B, old partner A) in the asked order.
            let (c, b, a) = if newcomer_sorts_first {
                (ids[0], ids[1], ids[2])
            } else {
                (ids[2], ids[1], ids[0])
            };
            put_entity_with_id(&db, a, "Spouse A");
            put_entity_with_id(&db, b, "Spouse B");
            put_entity_with_id(&db, c, "Spouse C");
            let married = intern_rel_type(&db, "married_to", Cardinality::OneToOne, true);
            let ab = create_relation(&db, &new_relation(married, a, b, true));
            assert_eq!(current_touching(&db, b, married), vec![ab]);

            let cb = create_relation(&db, &new_relation(married, c, b, true));

            assert_eq!(
                current_touching(&db, b, married),
                vec![cb],
                "newcomer_sorts_first={newcomer_sorts_first}"
            );
            assert_eq!(current_touching(&db, c, married), vec![cb]);
            assert!(current_touching(&db, a, married).is_empty());
            let old = relation(&db, ab);
            assert_eq!(old.superseded_by, Some(cb));
            let new = relation(&db, cb);
            assert!(new.is_symmetric);
            let (lo, hi) = if c.to_bytes() < b.to_bytes() {
                (c, b)
            } else {
                (b, c)
            };
            assert_eq!(
                (new.from_entity, new.to_entity),
                (lo, hi),
                "stored canonical"
            );
        }
    }

    /// A namespace relation create naming a tombstoned endpoint is refused
    /// and writes no edge.
    #[test]
    fn a_relation_to_a_tombstoned_entity_is_refused_and_writes_nothing() {
        let (_dir, db) = open_db();
        let a = put_entity(&db, "Live A");
        let gone = put_entity(&db, "Gone G");
        {
            let wtxn = FixtureGraphWrite::begin(&db, scope(), T0);
            entity_tombstone(&wtxn, &fixture_entity_keys(), gone).unwrap();
            wtxn.publish();
        }
        let knows = intern_rel_type(&db, "tomb_knows", Cardinality::ManyToMany, false);
        let refused = try_create_relation(&db, &new_relation(knows, a, gone, false));
        assert!(
            matches!(refused, Err(brain_metadata::RelationOpError::UnknownEntity(id)) if id == gone),
            "{refused:?}"
        );
        assert!(edges_of(&db, a, true).is_empty());
        assert!(edges_of(&db, gone, false).is_empty());
    }

    /// A namespace relation create naming a merged endpoint is refused and
    /// writes no edge the survivor's traversal could not see.
    #[test]
    fn a_relation_to_a_merged_entity_is_refused_and_writes_nothing() {
        let (_dir, db) = open_db();
        let a = put_entity(&db, "Live A");
        let s = put_entity(&db, "Survivor S");
        let m = put_entity(&db, "Merged M");
        merge(&db, s, m, T0 + SECOND);
        let knows = intern_rel_type(&db, "merged_knows", Cardinality::ManyToMany, false);
        let refused = try_create_relation(&db, &new_relation(knows, a, m, false));
        assert!(
            matches!(refused, Err(brain_metadata::RelationOpError::UnknownEntity(id)) if id == m),
            "{refused:?}"
        );
        assert!(edges_of(&db, a, true).is_empty());
        assert!(edges_of(&db, m, false).is_empty());
        assert!(edges_of(&db, s, false).is_empty());
    }
}

mod traversal {
    //! `truncated` is exact at the node budget and the read cap; the type
    //! filter applies before the cap.

    use super::*;
    use brain_metadata::DEFAULT_LIST_LIMIT;

    /// A hub with `leaves` outgoing `rt` relations, plus `others` of `other`.
    fn star(
        db: &MetadataDb,
        rt: RelationTypeId,
        leaves: usize,
        other: Option<(RelationTypeId, usize)>,
    ) -> (EntityId, Vec<EntityId>) {
        let hub = EntityId::new();
        let wtxn = FixtureGraphWrite::begin(db, scope(), T0);
        put_entity_in(&wtxn, hub, "Hub");
        let mut reached = Vec::new();
        let mut make = |ty: RelationTypeId, n: usize, tag: &str, keep: bool| {
            for i in 0..n {
                let leaf = EntityId::new();
                put_entity_in(&wtxn, leaf, &format!("{tag} {i}"));
                relation_create(
                    &wtxn,
                    scope(),
                    &RelationAttribution::Unattributed,
                    SessionId::NONE,
                    &new_relation(ty, hub, leaf, false),
                    T0,
                )
                .unwrap();
                if keep {
                    reached.push(leaf);
                }
            }
        };
        if let Some((ty, n)) = other {
            make(ty, n, "Other", false);
        }
        make(rt, leaves, "Leaf", true);
        drop(make);
        wtxn.publish();
        reached.sort_by_key(|e| e.to_bytes());
        (hub, reached)
    }

    fn walk(
        db: &MetadataDb,
        hub: EntityId,
        types: &[RelationTypeId],
        max_nodes: u32,
    ) -> (Vec<EntityId>, bool) {
        let rtxn = db.read_txn().unwrap();
        let config = TraversalConfig {
            max_depth: 1,
            max_nodes,
            ..TraversalConfig::default()
        };
        let out = traverse(
            &rtxn,
            scope(),
            hub,
            types,
            TraversalDirection::Outgoing,
            &config,
        )
        .unwrap();
        let mut reached: Vec<EntityId> = out.paths.iter().map(|p| p.steps[0].to).collect();
        reached.sort_by_key(|e| e.to_bytes());
        (reached, out.truncated)
    }

    #[test]
    fn a_star_one_leaf_past_the_budget_returns_the_budget_and_is_truncated() {
        let (_dir, db) = open_db();
        let rt = intern_rel_type(&db, "leads", Cardinality::ManyToMany, false);
        let (hub, leaves) = star(&db, rt, 6, None);
        let (reached, truncated) = walk(&db, hub, &[], 5);
        assert_eq!(reached.len(), 5);
        assert!(reached.iter().all(|e| leaves.contains(e)));
        assert!(truncated);
    }

    #[test]
    fn a_star_exactly_at_the_budget_returns_every_leaf_and_is_not_truncated() {
        let (_dir, db) = open_db();
        let rt = intern_rel_type(&db, "leads", Cardinality::ManyToMany, false);
        let (hub, leaves) = star(&db, rt, 5, None);
        let (reached, truncated) = walk(&db, hub, &[], 5);
        assert_eq!(reached, leaves);
        assert!(!truncated);
    }

    #[test]
    fn a_hub_with_exactly_the_read_cap_of_edges_is_not_truncated() {
        let (_dir, db) = open_db();
        let rt = intern_rel_type(&db, "leads", Cardinality::ManyToMany, false);
        let (hub, leaves) = star(&db, rt, DEFAULT_LIST_LIMIT, None);
        let (reached, truncated) = walk(&db, hub, &[], brain_metadata::MAX_NODES);
        assert_eq!(reached, leaves);
        assert!(!truncated);
    }

    #[test]
    fn a_hub_one_edge_past_the_read_cap_is_truncated() {
        let (_dir, db) = open_db();
        let rt = intern_rel_type(&db, "leads", Cardinality::ManyToMany, false);
        let (hub, leaves) = star(&db, rt, DEFAULT_LIST_LIMIT + 1, None);
        let (reached, truncated) = walk(&db, hub, &[], brain_metadata::MAX_NODES);
        assert_eq!(reached.len(), DEFAULT_LIST_LIMIT);
        assert!(reached.iter().all(|e| leaves.contains(e)));
        assert!(truncated);
    }

    /// 1500 edges of another type never crowd the filtered type out of the
    /// 1000-row read.
    #[test]
    fn a_type_filter_reaches_every_filtered_edge_behind_more_than_the_cap_of_others() {
        let (_dir, db) = open_db();
        let rt = intern_rel_type(&db, "leads", Cardinality::ManyToMany, false);
        let noise = intern_rel_type(&db, "follows", Cardinality::ManyToMany, false);
        let (hub, leaves) = star(&db, rt, 5, Some((noise, 1500)));
        let (reached, truncated) = walk(&db, hub, &[rt], brain_metadata::MAX_NODES);
        assert_eq!(reached, leaves);
        assert!(!truncated);
    }
}

mod contest {
    //! A withdrawn contestant closes its contest and is never resolved back
    //! to current. Runs in a created space, through the space edit path.

    use super::*;
    use brain_metadata::cascade::{
        cascade_forget_to_statements, cascade_revert_forget, UndoWriteCtx,
    };
    use brain_metadata::schema::predicate::predicate_intern_or_get;
    use brain_metadata::space_edit::{
        commit_space_edit, SpaceEdit, SpaceEditError, SpaceEditOp, SpaceEditOrigin,
    };
    use brain_metadata::statement::statements_contesting;
    use brain_metadata::tables::contradiction::{
        contest_index_key, contradiction_outcome, STATEMENT_CONTRADICTION_AUDIT_TABLE,
    };
    use brain_storage::wal::payload::ClaimWriter;
    use brain_storage::wal::Lsn;
    use brain_storage::{NamespaceUuid, SpaceIdentity};

    const NS: u32 = 7;

    struct Space {
        _dir: tempfile::TempDir,
        db: MetadataDb,
        identity: SpaceIdentity,
        scope: RowScope,
        subject: EntityId,
        predicate: PredicateId,
        lsn: std::cell::Cell<u64>,
    }

    fn space() -> Space {
        let dir = tempfile::tempdir().unwrap();
        let db = brain_metadata::test_support::open_fixture_store(dir.path().join("md.redb"), NS);
        let namespace = NamespaceId::from(NS);
        let space = SpaceId::new();
        let identity =
            SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::now_v7()).unwrap();
        let scope = RowScope::new(namespace, space);
        let subject = EntityId::new();
        let wtxn = db.write_txn().unwrap();
        entity_put_named(
            &wtxn,
            &fixture_entity_keys(),
            scope,
            &Entity::new_active(subject, EntityTypeId(1), "ada".into(), "ada".into(), T0),
            Some(FIXTURE_SUBJECT),
            SessionId::NONE,
            MemoryId::pack(NS, 1, 1),
            T0,
        )
        .unwrap();
        let predicate = predicate_intern_or_get(
            &wtxn,
            DeclScope::space("facts", scope.space_id_bytes),
            "lives_in",
            1,
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        Space {
            _dir: dir,
            db,
            identity,
            scope,
            subject,
            predicate,
            lsn: std::cell::Cell::new(1),
        }
    }

    impl Space {
        /// A claim in the space's one cell, citing its own memory `slot`.
        fn claim(&self, slot: u64, object: &str, polarity: Polarity) -> (StatementId, MemoryId) {
            let memory = MemoryId::pack(NS, slot, 1);
            let wtxn = self.db.statement_write_txn().unwrap();
            brain_metadata::test_support::write_memory(&wtxn, self.scope, memory).unwrap();
            brain_metadata::test_support::write_memory_text(&wtxn, memory, "Ada lives somewhere.");
            let entry = EvidenceEntry::from_parts(
                memory,
                brain_core::SourceGroup::from_group_id(slot),
                0.9,
                T0,
                ExtractorId::default(),
            );
            let mut s = Statement::new_root(
                StatementId::new(),
                StatementKind::Fact,
                SubjectRef::Entity(self.subject),
                self.predicate,
                text(object),
                polarity,
                TrustTier::Observed,
                WriterChannel::first_party(1),
                0.9,
                EvidenceRef::inline_from_slice(&[entry]),
                ExtractorId::default(),
                T0,
                1,
            );
            s.valid_from_unix_nanos = Some(T0);
            let id = statement_create(&wtxn, self.scope, SessionId::NONE, &s, T0).unwrap();
            wtxn.commit().unwrap();
            (id, memory)
        }

        /// X affirmed, Y denied: the ladder voids the cell's currency.
        fn contest(&self) -> ((StatementId, MemoryId), (StatementId, MemoryId)) {
            let x = self.claim(1, "acme", Polarity::Affirmed);
            let y = self.claim(2, "acme", Polarity::Denied);
            assert_eq!(self.row(x.0).currency, Currency::Contested);
            assert_eq!(self.row(y.0).currency, Currency::Contested);
            assert!(self.contest_open());
            (x, y)
        }

        fn edit(&self, op: SpaceEditOp) -> Result<(), SpaceEditError> {
            let lsn = self.lsn.get();
            self.lsn.set(lsn + 1);
            let edit = SpaceEdit::new(
                SpaceEditOrigin {
                    identity: self.identity,
                    namespace: NamespaceId::from(NS),
                    request_id: RequestId::new(),
                    request_digest: [u8::try_from(lsn % 200 + 1).unwrap(); 32],
                    at_unix_nanos: T0 + lsn * SECOND,
                    writer: ClaimWriter::new(2, 7, 9, None, Some([0x44; 16])).unwrap(),
                    subject: Some(FIXTURE_SUBJECT),
                },
                op,
            )
            .unwrap();
            commit_space_edit(
                self.db.statement_write_txn().unwrap(),
                &edit,
                &fixture_entity_keys(),
                Lsn(lsn),
            )
            .map(|_| ())
        }

        fn row(&self, id: StatementId) -> Statement {
            let rtxn = self.db.read_txn().unwrap();
            statement_get(&rtxn, id).unwrap().expect("row")
        }

        fn contest_open(&self) -> bool {
            let rtxn = self.db.read_txn().unwrap();
            let table = rtxn
                .open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)
                .unwrap();
            let row = table
                .get(&contest_index_key(self.scope, self.subject, self.predicate))
                .unwrap()
                .map(|g| g.value());
            row.is_some_and(|r| r.outcome == contradiction_outcome::PENDING)
                && !statements_contesting(&rtxn, self.scope, self.subject, self.predicate)
                    .unwrap()
                    .is_empty()
        }

        fn current_in_cell(&self) -> Vec<StatementId> {
            let rtxn = self.db.read_txn().unwrap();
            statement_cell_read(&rtxn, self.scope, self.subject, self.predicate, 0)
                .unwrap()
                .current(T0 + 1_000 * SECOND)
                .map(|s| s.id)
                .collect()
        }

        fn resolve_to(&self, survivor: StatementId) -> Result<(), SpaceEditError> {
            self.edit(SpaceEditOp::ResolveConflict {
                subject: self.subject,
                predicate: self.predicate,
                survivor,
            })
        }
    }

    /// Resolving a contest to a retracted claim is refused: the claim stays
    /// retracted and the live contestant is not superseded by it.
    #[test]
    fn a_contest_is_never_resolved_to_a_retracted_claim() {
        let f = space();
        let ((x, _), (y, _)) = f.contest();
        f.edit(SpaceEditOp::Retract { id: x }).unwrap();
        let retracted = f.row(x);
        assert!(retracted.tombstoned);
        assert_eq!(retracted.currency, Currency::Retracted);

        assert!(
            f.resolve_to(x).is_err(),
            "resolve to a retracted claim was accepted"
        );

        let x_row = f.row(x);
        assert!(x_row.tombstoned);
        assert_eq!(x_row.currency, Currency::Retracted);
        assert!(!x_row.is_current(T0 + 1_000 * SECOND));
        let y_row = f.row(y);
        assert_ne!(
            y_row.superseded_by,
            Some(x),
            "the live claim lost to a retracted one"
        );
        assert!(!f.current_in_cell().contains(&x));
    }

    /// Retracting one of two contestants closes the contest: the other claim
    /// is the cell's current claim.
    #[test]
    fn retracting_one_of_two_contestants_closes_the_contest_and_leaves_the_other_current() {
        let f = space();
        let ((x, _), (y, _)) = f.contest();
        f.edit(SpaceEditOp::Retract { id: x }).unwrap();

        assert!(
            !f.contest_open(),
            "the contest stayed open with one live member"
        );
        assert_eq!(f.row(y).currency, Currency::Current);
        assert_eq!(f.current_in_cell(), vec![y]);
    }

    /// A resolve naming the live contestant never rewrites the retracted
    /// contestant's currency.
    #[test]
    fn a_resolve_after_a_retraction_keeps_the_retracted_claim_retracted() {
        let f = space();
        let ((x, _), (y, _)) = f.contest();
        f.edit(SpaceEditOp::Retract { id: x }).unwrap();
        // Either the contest already closed (NoOpenContest) or the resolve
        // closes it; in both cases X stays retracted.
        let _ = f.resolve_to(y);

        let x_row = f.row(x);
        assert!(x_row.tombstoned);
        assert_eq!(x_row.currency, Currency::Retracted);
        assert_eq!(f.row(y).currency, Currency::Current);
        assert_eq!(f.current_in_cell(), vec![y]);
    }

    /// A contestant whose only evidence was forgotten is not resolved back
    /// to current, and restoring the memory afterwards never leaves two
    /// current claims in the single-valued cell.
    #[test]
    fn an_unsupported_contestant_is_not_resolved_and_its_restore_leaves_one_current_claim() {
        let f = space();
        let ((x, x_memory), (y, _)) = f.contest();
        {
            let wtxn = f.db.statement_write_txn().unwrap();
            cascade_forget_to_statements(
                &wtxn,
                x_memory,
                256,
                T0 + SECOND,
                Some(UndoWriteCtx {
                    grace_expiry_unix_nanos: T0 + 3_600 * SECOND,
                }),
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let x_row = f.row(x);
        assert!(x_row.tombstoned);
        assert_eq!(x_row.currency, Currency::Unsupported);

        assert!(
            f.resolve_to(x).is_err(),
            "resolve to an unsupported claim was accepted"
        );
        assert_eq!(f.row(x).currency, Currency::Unsupported);

        {
            let wtxn = f.db.statement_write_txn().unwrap();
            cascade_revert_forget(&wtxn, f.scope, x_memory, T0 + 10 * SECOND, 256).unwrap();
            wtxn.commit().unwrap();
        }
        assert!(!f.row(x).tombstoned);
        assert!(
            f.current_in_cell().len() <= 1,
            "two current claims in a single-valued cell"
        );
        let _ = y;
    }
}

mod evidence {
    //! A claim at the inline evidence cap keeps its confidence while it has
    //! any citation and returns whole when the citations are restored.

    use super::*;
    use brain_core::INLINE_EVIDENCE_CAP;
    use brain_metadata::cascade::{
        cascade_forget_to_statements, cascade_revert_forget, UndoWriteCtx,
    };
    use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};

    const CALLER_CONFIDENCE: f32 = 0.9;

    fn memories(db: &MetadataDb, n: usize) -> Vec<MemoryId> {
        let ids: Vec<MemoryId> = (0..n)
            .map(|i| MemoryId::pack(u32::try_from(i + 1).unwrap(), SessionId::NONE.into(), 0))
            .collect();
        let wtxn = db.write_txn().unwrap();
        for memory in &ids {
            let row = MemoryMetadata::new_active(
                *memory,
                scope().namespace(),
                scope().space(),
                SessionId::NONE,
                memory.slot(),
                memory.version(),
                None,
                TrustTier::Observed,
                brain_core::MemoryKind::Episodic,
                [0; 16],
                0.5,
                0,
                T0,
            );
            wtxn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(&memory.to_be_bytes(), &row)
                .unwrap();
            memory_scope_index_put(
                &wtxn,
                scope().namespace_id,
                scope().space_id_bytes,
                memory.to_be_bytes(),
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
        ids
    }

    /// Wire-shaped citations: a memory id and nothing else.
    fn wire_claim(db: &MetadataDb, cited: &[MemoryId]) -> StatementId {
        let subject = put_entity(db, "Cap Holder");
        let pred = intern_pred(db, "cap_knows", OBJECT_VALUE, false);
        let entries: Vec<EvidenceEntry> = cited
            .iter()
            .map(|m| EvidenceEntry {
                memory_id: *m,
                source_group: brain_core::SourceGroup::from_group_id(1),
                confidence_milli: 0,
                timestamp_unix_nanos: 0,
                extractor_id: ExtractorId::from(0),
            })
            .collect();
        let mut s = root_claim(subject, pred, text("asserted over the wire"));
        s.confidence = CALLER_CONFIDENCE;
        s.evidence = EvidenceRef::inline_from_slice(&entries);
        create_claim(db, &s, T0)
    }

    fn cited(row: &Statement) -> Vec<MemoryId> {
        let mut ids: Vec<MemoryId> = match &row.evidence {
            EvidenceRef::Inline(entries) => entries.iter().map(|e| e.memory_id).collect(),
            other => panic!("evidence left the inline list: {other:?}"),
        };
        ids.sort_by_key(|m| m.to_be_bytes());
        ids
    }

    fn forget(db: &MetadataDb, memory: MemoryId, at: u64, soft: bool) {
        let wtxn = db.statement_write_txn().unwrap();
        let undo = soft.then_some(UndoWriteCtx {
            grace_expiry_unix_nanos: T0 + 3_600 * SECOND,
        });
        cascade_forget_to_statements(&wtxn, memory, 256, at, undo).unwrap();
        wtxn.commit().unwrap();
    }

    fn restore(db: &MetadataDb, memory: MemoryId, at: u64) -> u64 {
        let wtxn = db.statement_write_txn().unwrap();
        let out = cascade_revert_forget(&wtxn, scope(), memory, at, 256).unwrap();
        wtxn.commit().unwrap();
        out.statements_reverted
    }

    #[test]
    fn a_claim_at_the_evidence_cap_survives_until_its_last_citation_and_returns_whole() {
        let (_dir, db) = open_db();
        let mems = memories(&db, INLINE_EVIDENCE_CAP);
        let claim = wire_claim(&db, &mems);
        let mut all = mems.clone();
        all.sort_by_key(|m| m.to_be_bytes());
        let row = statement(&db, claim);
        assert_eq!(cited(&row), all, "eight citations stay inline");
        assert_eq!(row.currency, Currency::Current);

        // Forget all but the last, one by one: still current, same confidence.
        for (k, memory) in mems[..INLINE_EVIDENCE_CAP - 1].iter().enumerate() {
            forget(&db, *memory, T0 + (k as u64 + 1) * SECOND, true);
            let row = statement(&db, claim);
            assert_eq!(cited(&row).len(), INLINE_EVIDENCE_CAP - 1 - k);
            assert!(!cited(&row).contains(memory));
            assert_eq!(row.currency, Currency::Current);
            assert!(!row.tombstoned);
            assert!(
                (row.confidence - CALLER_CONFIDENCE).abs() < 1e-6,
                "{}",
                row.confidence
            );
        }

        // The last citation: the claim is unsupported, kept, not current.
        let last = mems[INLINE_EVIDENCE_CAP - 1];
        forget(&db, last, T0 + 20 * SECOND, true);
        let row = statement(&db, claim);
        assert!(row.tombstoned);
        assert_eq!(row.currency, Currency::Unsupported);

        // Restore newest-forgotten first: back to current with every citation.
        let mut at = T0 + 30 * SECOND;
        for memory in mems.iter().rev() {
            assert_eq!(restore(&db, *memory, at), 1);
            at += SECOND;
            let row = statement(&db, claim);
            assert!(!row.tombstoned);
            assert_eq!(row.currency, Currency::Current);
        }
        let row = statement(&db, claim);
        assert_eq!(cited(&row), all);

        // A hard forget drops one citation and leaves nothing to restore.
        forget(&db, mems[0], at, false);
        let row = statement(&db, claim);
        assert_eq!(cited(&row).len(), INLINE_EVIDENCE_CAP - 1);
        assert!(!cited(&row).contains(&mems[0]));
        assert_eq!(row.currency, Currency::Current);
        assert_eq!(restore(&db, mems[0], at + SECOND), 0);
    }

    #[test]
    fn citations_restored_in_any_order_return_the_claim_whole() {
        let (_dir, db) = open_db();
        let mems = memories(&db, 4);
        let claim = wire_claim(&db, &mems);
        for (k, memory) in mems.iter().enumerate() {
            forget(&db, *memory, T0 + (k as u64 + 1) * SECOND, true);
        }
        assert_eq!(statement(&db, claim).currency, Currency::Unsupported);
        // Restore out of forget order: 2, 0, 3, 1.
        for (k, i) in [2usize, 0, 3, 1].iter().enumerate() {
            assert_eq!(restore(&db, mems[*i], T0 + (10 + k as u64) * SECOND), 1);
        }
        let row = statement(&db, claim);
        let mut all = mems.clone();
        all.sort_by_key(|m| m.to_be_bytes());
        assert_eq!(cited(&row), all);
        assert_eq!(row.currency, Currency::Current);
    }

    /// A soft forget of every citation followed by their restore returns the
    /// claim at the confidence its writer set; the undo record holds it.
    #[test]
    fn a_claim_restored_from_empty_evidence_regains_the_callers_confidence() {
        let (_dir, db) = open_db();
        let mems = memories(&db, 2);
        let claim = wire_claim(&db, &mems);
        forget(&db, mems[0], T0 + SECOND, true);
        forget(&db, mems[1], T0 + 2 * SECOND, true);
        assert_eq!(statement(&db, claim).currency, Currency::Unsupported);
        assert_eq!(restore(&db, mems[1], T0 + 3 * SECOND), 1);
        let row = statement(&db, claim);
        assert_eq!(row.currency, Currency::Current);
        assert!(
            (row.confidence - CALLER_CONFIDENCE).abs() < 1e-6,
            "one restored citation: {}",
            row.confidence
        );
        assert_eq!(restore(&db, mems[0], T0 + 4 * SECOND), 1);
        let row = statement(&db, claim);
        assert!(
            (row.confidence - CALLER_CONFIDENCE).abs() < 1e-6,
            "every citation restored: {}",
            row.confidence
        );
    }
}

mod sets {
    //! An unmerge returns a holder's set members exactly.

    use super::*;
    use brain_metadata::schema::predicate::predicate_intern_or_get;
    use brain_metadata::tables::set_members::{set_rows, SetKey, SetMember, SET_MEMBERS_TABLE};

    fn members(db: &MetadataDb, holder: EntityId, key: SetKey) -> Vec<SetMember> {
        let rtxn = db.read_txn().unwrap();
        let table = rtxn.open_table(SET_MEMBERS_TABLE).unwrap();
        let mut out: Vec<SetMember> = set_rows(&table, scope(), holder, key, None, usize::MAX)
            .unwrap()
            .into_iter()
            .map(|row| row.member)
            .collect();
        out.sort();
        out
    }

    fn sorted(mut v: Vec<SetMember>) -> Vec<SetMember> {
        v.sort();
        v
    }

    #[test]
    fn a_holder_side_unmerge_returns_each_holders_set_members_exactly() {
        let (_dir, db) = open_db();
        let h = put_entity(&db, "Team Atlas");
        let h2 = put_entity(&db, "Team Atlas Dup");
        let x = put_entity(&db, "Service X");
        let y = put_entity(&db, "Service Y");
        let own = {
            let wtxn = db.write_txn().unwrap();
            let id = predicate_intern_or_get(&wtxn, DeclScope::base("test"), "own", 0, T0).unwrap();
            wtxn.commit().unwrap();
            id
        };
        create_claim(&db, &root_claim(h, own, StatementObject::Entity(x)), T0);
        create_claim(&db, &root_claim(h2, own, StatementObject::Entity(y)), T0);
        let before_h = members(&db, h, SetKey::Relation(own));
        let before_h2 = members(&db, h2, SetKey::Relation(own));
        assert_eq!(before_h, vec![SetMember::Entity(x)]);
        assert_eq!(before_h2, vec![SetMember::Entity(y)]);
        let before_x_of = members(&db, x, SetKey::RelationOf(own));
        let before_y_of = members(&db, y, SetKey::RelationOf(own));

        merge(&db, h, h2, T0 + SECOND);
        assert_eq!(
            members(&db, h, SetKey::Relation(own)),
            sorted(vec![SetMember::Entity(x), SetMember::Entity(y)])
        );
        assert!(members(&db, h2, SetKey::Relation(own)).is_empty());

        unmerge(&db, h2, T0 + 2 * SECOND);
        assert_eq!(members(&db, h, SetKey::Relation(own)), before_h);
        assert_eq!(members(&db, h2, SetKey::Relation(own)), before_h2);
        assert_eq!(members(&db, x, SetKey::RelationOf(own)), before_x_of);
        assert_eq!(members(&db, y, SetKey::RelationOf(own)), before_y_of);
        assert_eq!(members(&db, h, SetKey::Between(y)), Vec::<SetMember>::new());
        assert_eq!(
            members(&db, h2, SetKey::Between(y)),
            vec![SetMember::Relation(own)]
        );
    }
}
