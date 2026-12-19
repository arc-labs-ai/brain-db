//! Unit tests for `BrainGraphRetriever`.

use brain_metadata::DeclScope;
use std::sync::Arc;

use brain_core::{Cardinality, Relation};
use brain_core::{Entity, EntityId, EntityTypeId, ExtractorId, RelationId, RelationTypeId};
use brain_index::{
    Direction, GraphAnchor, GraphError, GraphQuery, GraphRetriever, GraphRetrieverConfig,
    RankedItemId,
};
use brain_metadata::entity::types::entity_type_intern;
use brain_metadata::relation::ops::relation_create;
use brain_metadata::relation::types::relation_type_intern;
use brain_metadata::MetadataDb;
use brain_planner::executor::context::{NamespaceStorePartition, NamespaceStores};
use tempfile::TempDir;

use super::BrainGraphRetriever;

// ---------------------------------------------------------------------------
// Setup helpers.
// ---------------------------------------------------------------------------

const PERSON_TYPE: &str = "fixture:Person";

fn ensure_person_type(metadata: &MetadataDb) -> EntityTypeId {
    let wtxn = metadata.write_txn().expect("wtxn");
    let id = entity_type_intern(
        &wtxn,
        brain_metadata::TypeScope::base(brain_core::NamespaceId::SYSTEM.raw()),
        PERSON_TYPE,
        Vec::new(),
        0,
    )
    .expect("type intern");
    wtxn.commit().expect("commit");
    id
}

/// The namespace the fixture's caller owns. `__ts()` stamps every seeded row
/// with it, so the rows land in THIS namespace's store — the file a config
/// naming this namespace resolves to.
const CALLER_NAMESPACE: brain_core::NamespaceId = brain_core::NamespaceId::SYSTEM;

/// The space half of the fixture caller's scope.
const CALLER_SPACE: [u8; 16] = [0u8; 16];

/// A config scoped to the fixture's caller. Every walk needs one: a config
/// that names no caller names no store and is refused.
fn caller_config() -> GraphRetrieverConfig {
    GraphRetrieverConfig::for_scope(CALLER_NAMESPACE.raw(), CALLER_SPACE)
}

fn make_retriever(stores: NamespaceStores) -> BrainGraphRetriever {
    BrainGraphRetriever::new(stores)
}

/// The store holding `namespace`'s rows, resolved the same way the retriever
/// resolves it — so a fixture seeds the file the walk will open rather than
/// one no walk reads.
fn store_for(stores: &NamespaceStores, namespace: brain_core::NamespaceId) -> Arc<MetadataDb> {
    stores.get(namespace).expect("namespace store opens")
}

/// A fresh shard: the resolver every walk resolves through, plus the caller
/// namespace's own store for seeding. The shard store is not handed back —
/// no row a fixture seeds belongs in it.
fn fresh_with_metadata() -> (TempDir, NamespaceStores, Arc<MetadataDb>) {
    let dir = TempDir::new().expect("tempdir");
    let shard: Arc<MetadataDb> =
        Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).expect("shard open"));
    let bounds = brain_core::bounds::MachineBounds {
        open_namespace_stores_per_shard: 2,
        ..Default::default()
    };
    let partition =
        NamespaceStorePartition::new(brain_core::MemoryBudget::from_sensed(None), &bounds);
    let stores = NamespaceStores::new(shard, dir.path().to_path_buf()).with_admission(partition);
    let metadata = store_for(&stores, CALLER_NAMESPACE);
    ensure_person_type(&metadata);
    (dir, stores, metadata)
}

fn put_entity(metadata: &Arc<MetadataDb>, name: &str, type_id: EntityTypeId) -> EntityId {
    let id = EntityId::new();
    let entity = Entity::new_active(id, type_id, name.into(), name.to_lowercase(), 0);
    let wtxn = metadata.write_txn().expect("wtxn");
    brain_metadata::entity::ops::entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        __ts(),
        &entity,
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        brain_core::SessionId::DEFAULT,
        brain_core::MemoryId::from_raw(1),
        1,
    )
    .expect("entity_put");
    wtxn.commit().expect("commit");
    id
}

fn intern_relation_type(metadata: &Arc<MetadataDb>, namespace: &str, name: &str) -> RelationTypeId {
    let wtxn = metadata.write_txn().expect("wtxn");
    let id = relation_type_intern(
        &wtxn,
        DeclScope::base(namespace),
        name,
        None,
        None,
        Cardinality::ManyToMany,
        false,
        1,
        "",
        0,
    )
    .expect("rtype");
    wtxn.commit().expect("commit");
    id
}

fn create_relation(
    metadata: &Arc<MetadataDb>,
    relation_type: RelationTypeId,
    from: EntityId,
    to: EntityId,
) -> RelationId {
    let id = RelationId::new();
    let r = Relation::new_root(
        id,
        relation_type,
        from,
        to,
        0.9,
        Vec::new(),
        ExtractorId::from(0),
        0,
        false,
    );
    let wtxn = metadata.write_txn().expect("wtxn");
    let created = relation_create(
        &wtxn,
        __ts(),
        &brain_metadata::tables::relation::RelationAttribution::Unattributed,
        brain_core::SessionId::DEFAULT,
        &r,
        0,
    )
    .expect("relation_create");
    wtxn.commit().expect("commit");
    created
}

fn current_person_type(metadata: &Arc<MetadataDb>) -> EntityTypeId {
    // Person type was already interned by fresh_with_metadata;
    // re-call intern to get its id back.
    let wtxn = metadata.write_txn().expect("wtxn");
    let id = entity_type_intern(
        &wtxn,
        brain_metadata::TypeScope::base(brain_core::NamespaceId::SYSTEM.raw()),
        PERSON_TYPE,
        Vec::new(),
        0,
    )
    .expect("intern");
    wtxn.commit().expect("commit");
    id
}

// ---------------------------------------------------------------------------
// Star.
// ---------------------------------------------------------------------------

#[test]
fn star_depth_1_returns_neighbours() {
    let (_dir, stores, metadata) = fresh_with_metadata();
    let type_id = current_person_type(&metadata);
    let a = put_entity(&metadata, "A", type_id);
    let b = put_entity(&metadata, "B", type_id);
    let rt = intern_relation_type(&metadata, "brain", "knows");
    let _r_ab = create_relation(&metadata, rt, a, b);

    let retriever = make_retriever(stores);
    let result = retriever
        .retrieve(
            &GraphQuery::Star {
                anchor: GraphAnchor::Entity(a),
                depth: 1,
                direction: Direction::Outgoing,
                relation_types: None,
                include_statements: false,
            },
            &caller_config(),
        )
        .expect("retrieve");

    // Should include B (entity) and the relation. Anchor A omitted.
    let mut entity_count = 0;
    let mut relation_count = 0;
    let mut sees_b = false;
    for item in &result {
        match item.id {
            RankedItemId::Entity(id) => {
                entity_count += 1;
                if id == b {
                    sees_b = true;
                }
            }
            RankedItemId::Relation(_) => relation_count += 1,
            _ => {}
        }
    }
    assert_eq!(entity_count, 1, "exactly one entity (B); A omitted");
    assert!(sees_b);
    assert_eq!(relation_count, 1, "the A→B relation");
}

#[test]
fn star_relation_type_filter_narrows() {
    let (_dir, stores, metadata) = fresh_with_metadata();
    let type_id = current_person_type(&metadata);
    let a = put_entity(&metadata, "A", type_id);
    let b = put_entity(&metadata, "B", type_id);
    let c = put_entity(&metadata, "C", type_id);
    let knows = intern_relation_type(&metadata, "brain", "knows");
    let likes = intern_relation_type(&metadata, "brain", "likes");
    create_relation(&metadata, knows, a, b);
    create_relation(&metadata, likes, a, c);

    let retriever = make_retriever(stores);
    let result = retriever
        .retrieve(
            &GraphQuery::Star {
                anchor: GraphAnchor::Entity(a),
                depth: 1,
                direction: Direction::Outgoing,
                relation_types: Some(vec![knows]),
                include_statements: false,
            },
            &caller_config(),
        )
        .expect("retrieve");

    let entities: Vec<EntityId> = result
        .iter()
        .filter_map(|i| match i.id {
            RankedItemId::Entity(id) => Some(id),
            _ => None,
        })
        .collect();
    assert_eq!(entities, vec![b], "only B reachable via `knows`");
}

#[test]
fn star_direction_outgoing_vs_incoming() {
    let (_dir, stores, metadata) = fresh_with_metadata();
    let type_id = current_person_type(&metadata);
    let a = put_entity(&metadata, "A", type_id);
    let b = put_entity(&metadata, "B", type_id);
    let c = put_entity(&metadata, "C", type_id);
    let rt = intern_relation_type(&metadata, "brain", "knows");
    create_relation(&metadata, rt, a, b); // A→B
    create_relation(&metadata, rt, c, a); // C→A

    let retriever = make_retriever(stores);

    let out = retriever
        .retrieve(
            &GraphQuery::Star {
                anchor: GraphAnchor::Entity(a),
                depth: 1,
                direction: Direction::Outgoing,
                relation_types: None,
                include_statements: false,
            },
            &caller_config(),
        )
        .expect("retrieve");
    let out_entities: Vec<EntityId> = out
        .iter()
        .filter_map(|i| match i.id {
            RankedItemId::Entity(id) => Some(id),
            _ => None,
        })
        .collect();
    assert_eq!(out_entities, vec![b], "outgoing reaches B only");

    let inc = retriever
        .retrieve(
            &GraphQuery::Star {
                anchor: GraphAnchor::Entity(a),
                depth: 1,
                direction: Direction::Incoming,
                relation_types: None,
                include_statements: false,
            },
            &caller_config(),
        )
        .expect("retrieve");
    let inc_entities: Vec<EntityId> = inc
        .iter()
        .filter_map(|i| match i.id {
            RankedItemId::Entity(id) => Some(id),
            _ => None,
        })
        .collect();
    assert_eq!(inc_entities, vec![c], "incoming reaches C only");
}

#[test]
fn star_depth_2_reaches_second_hop() {
    let (_dir, stores, metadata) = fresh_with_metadata();
    let type_id = current_person_type(&metadata);
    let a = put_entity(&metadata, "A", type_id);
    let b = put_entity(&metadata, "B", type_id);
    let c = put_entity(&metadata, "C", type_id);
    let rt = intern_relation_type(&metadata, "brain", "knows");
    create_relation(&metadata, rt, a, b);
    create_relation(&metadata, rt, b, c);

    let retriever = make_retriever(stores);
    let result = retriever
        .retrieve(
            &GraphQuery::Star {
                anchor: GraphAnchor::Entity(a),
                depth: 2,
                direction: Direction::Outgoing,
                relation_types: None,
                include_statements: false,
            },
            &caller_config(),
        )
        .expect("retrieve");

    let entities: Vec<EntityId> = result
        .iter()
        .filter_map(|i| match i.id {
            RankedItemId::Entity(id) => Some(id),
            _ => None,
        })
        .collect();
    assert!(entities.contains(&b));
    assert!(entities.contains(&c));
}

// ---------------------------------------------------------------------------
// Path.
// ---------------------------------------------------------------------------

#[test]
fn path_finds_direct_link() {
    let (_dir, stores, metadata) = fresh_with_metadata();
    let type_id = current_person_type(&metadata);
    let a = put_entity(&metadata, "A", type_id);
    let b = put_entity(&metadata, "B", type_id);
    let rt = intern_relation_type(&metadata, "brain", "knows");
    let _r = create_relation(&metadata, rt, a, b);

    let retriever = make_retriever(stores);
    let result = retriever
        .retrieve(
            &GraphQuery::Path {
                from: a,
                to: b,
                max_depth: 3,
            },
            &caller_config(),
        )
        .expect("retrieve");

    // Must include both A and B as entities, plus the relation.
    let entity_ids: Vec<EntityId> = result
        .iter()
        .filter_map(|i| match i.id {
            RankedItemId::Entity(id) => Some(id),
            _ => None,
        })
        .collect();
    assert!(entity_ids.contains(&a));
    assert!(entity_ids.contains(&b));
}

#[test]
fn path_no_path_returns_both_endpoints() {
    let (_dir, stores, metadata) = fresh_with_metadata();
    let type_id = current_person_type(&metadata);
    let a = put_entity(&metadata, "A", type_id);
    let b = put_entity(&metadata, "B", type_id);
    // No relations linking A and B.

    let retriever = make_retriever(stores);
    let result = retriever
        .retrieve(
            &GraphQuery::Path {
                from: a,
                to: b,
                max_depth: 3,
            },
            &caller_config(),
        )
        .expect("retrieve");

    let entity_ids: Vec<EntityId> = result
        .iter()
        .filter_map(|i| match i.id {
            RankedItemId::Entity(id) => Some(id),
            _ => None,
        })
        .collect();
    assert!(entity_ids.contains(&a));
    assert!(entity_ids.contains(&b));
    // Half-credit score.
    for item in &result {
        if matches!(item.id, RankedItemId::Relation(_)) {
            panic!("no-path result should not contain relations");
        }
    }
}

// ---------------------------------------------------------------------------
// Subgraph.
// ---------------------------------------------------------------------------

#[test]
fn subgraph_returns_closed_neighbourhood() {
    let (_dir, stores, metadata) = fresh_with_metadata();
    let type_id = current_person_type(&metadata);
    let a = put_entity(&metadata, "A", type_id);
    let b = put_entity(&metadata, "B", type_id);
    let c = put_entity(&metadata, "C", type_id);
    let rt = intern_relation_type(&metadata, "brain", "knows");
    create_relation(&metadata, rt, a, b);
    create_relation(&metadata, rt, b, c);

    let retriever = make_retriever(stores);
    let result = retriever
        .retrieve(
            &GraphQuery::Subgraph {
                anchor: GraphAnchor::Entity(a),
                depth: 2,
            },
            &caller_config(),
        )
        .expect("retrieve");

    let entity_ids: Vec<EntityId> = result
        .iter()
        .filter_map(|i| match i.id {
            RankedItemId::Entity(id) => Some(id),
            _ => None,
        })
        .collect();
    // Anchor A omitted; B and C in the closed neighbourhood.
    assert!(entity_ids.contains(&b));
    assert!(entity_ids.contains(&c));
    assert!(!entity_ids.contains(&a));
}

// ---------------------------------------------------------------------------
// Caps + errors.
// ---------------------------------------------------------------------------

#[test]
fn max_depth_above_cap_errors() {
    let (_dir, stores, metadata) = fresh_with_metadata();
    let type_id = current_person_type(&metadata);
    let a = put_entity(&metadata, "A", type_id);

    let retriever = make_retriever(stores);
    let err = retriever
        .retrieve(
            &GraphQuery::Star {
                anchor: GraphAnchor::Entity(a),
                depth: 6,
                direction: Direction::Outgoing,
                relation_types: None,
                include_statements: false,
            },
            &caller_config(),
        )
        .expect_err("rejects depth above cap");
    assert!(matches!(err, GraphError::MaxDepthExceeded { got: 6 }));
}

#[test]
fn anchor_not_found_errors() {
    let (_dir, stores, _metadata) = fresh_with_metadata();
    let retriever = make_retriever(stores);
    let random = EntityId::new();

    let err = retriever
        .retrieve(
            &GraphQuery::Star {
                anchor: GraphAnchor::Entity(random),
                depth: 1,
                direction: Direction::Outgoing,
                relation_types: None,
                include_statements: false,
            },
            &caller_config(),
        )
        .expect_err("rejects missing anchor");
    assert!(matches!(err, GraphError::AnchorNotFound(_)));
}

#[test]
fn ranks_are_dense_and_one_based() {
    let (_dir, stores, metadata) = fresh_with_metadata();
    let type_id = current_person_type(&metadata);
    let a = put_entity(&metadata, "A", type_id);
    let b = put_entity(&metadata, "B", type_id);
    let c = put_entity(&metadata, "C", type_id);
    let rt = intern_relation_type(&metadata, "brain", "knows");
    create_relation(&metadata, rt, a, b);
    create_relation(&metadata, rt, a, c);

    let retriever = make_retriever(stores);
    let result = retriever
        .retrieve(
            &GraphQuery::Star {
                anchor: GraphAnchor::Entity(a),
                depth: 1,
                direction: Direction::Outgoing,
                relation_types: None,
                include_statements: false,
            },
            &caller_config(),
        )
        .expect("retrieve");

    for (i, item) in result.iter().enumerate() {
        assert_eq!(item.rank, (i as u32) + 1);
    }
}

// ---------------------------------------------------------------------------
// Memory-anchor mode.
// ---------------------------------------------------------------------------

mod memory_anchor {
    use super::*;

    use brain_core::{EdgeKind, MemoryId, MemoryKind, SessionId, SpaceId};
    use brain_metadata::tables::edge::{
        derived_by, link, origin, zero_disambiguator, EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE,
    };
    use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};

    fn mid(slot: u64) -> MemoryId {
        MemoryId::pack(1, slot, 1)
    }

    /// Insert an active memory row for the anchor existence guard.
    fn put_memory(metadata: &Arc<MetadataDb>, id: MemoryId) {
        let row = MemoryMetadata::new_active(
            id,
            brain_core::NamespaceId::SYSTEM,
            SpaceId::from([0u8; 16]),
            SessionId(0),
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0u8; 16],
            0.5,
            0,
            1_700_000_000_000_000_000,
        );
        let wtxn = metadata.write_txn().expect("wtxn");
        {
            let mut t = wtxn.open_table(MEMORIES_TABLE).expect("open memories");
            t.insert(&id.to_be_bytes(), &row).expect("insert memory");
        }
        wtxn.commit().expect("commit");
    }

    fn link_memories(
        metadata: &Arc<MetadataDb>,
        from: MemoryId,
        kind: EdgeKind,
        to: MemoryId,
        weight: f32,
    ) {
        let data = EdgeData::new(
            weight,
            origin::EXPLICIT,
            derived_by::CLIENT,
            1_700_000_000_000_000_000,
        );
        let wtxn = metadata.write_txn().expect("wtxn");
        {
            let mut out = wtxn.open_table(EDGES_TABLE).expect("out");
            let mut rev = wtxn.open_table(EDGES_REVERSE_TABLE).expect("rev");
            link(
                &mut out,
                &mut rev,
                brain_core::NodeRef::Memory(from),
                brain_core::EdgeKindRef::Builtin(kind),
                brain_core::NodeRef::Memory(to),
                zero_disambiguator(),
                &data,
            )
            .expect("link");
        }
        wtxn.commit().expect("commit");
    }

    #[test]
    fn walk_memory_edges_depth_1_returns_direct_neighbours() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let a = mid(1);
        let b = mid(2);
        let c = mid(3);
        for m in [a, b, c] {
            put_memory(&metadata, m);
        }
        link_memories(&metadata, a, EdgeKind::Caused, b, 0.9);
        link_memories(&metadata, a, EdgeKind::References, c, 0.5);

        let retriever = make_retriever(stores);
        let result = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Memory(a),
                    depth: 1,
                    direction: Direction::Outgoing,
                    relation_types: None,
                    include_statements: false,
                },
                &caller_config(),
            )
            .expect("retrieve");

        let ids: Vec<MemoryId> = result
            .iter()
            .filter_map(|i| match i.id {
                RankedItemId::Memory(m) => Some(m),
                _ => None,
            })
            .collect();
        assert!(ids.contains(&b), "b reachable directly");
        assert!(ids.contains(&c), "c reachable directly");
        assert!(!ids.contains(&a), "anchor itself not emitted");
        // Higher-weight edge ranks first at equal depth.
        assert_eq!(ids[0], b, "0.9-weight Caused edge outranks 0.5 References");
    }

    #[test]
    fn walk_memory_edges_depth_2_reaches_grandchildren() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let a = mid(10);
        let b = mid(11);
        let c = mid(12);
        for m in [a, b, c] {
            put_memory(&metadata, m);
        }
        link_memories(&metadata, a, EdgeKind::Caused, b, 1.0);
        // Relevance-bearing edge (not temporal): the walk traverses
        // SimilarTo/Caused/DerivedFrom, never FollowedBy.
        link_memories(&metadata, b, EdgeKind::DerivedFrom, c, 1.0);

        let retriever = make_retriever(stores);
        let depth_1 = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Memory(a),
                    depth: 1,
                    direction: Direction::Outgoing,
                    relation_types: None,
                    include_statements: false,
                },
                &caller_config(),
            )
            .expect("retrieve depth-1");
        let depth_1_ids: Vec<MemoryId> = depth_1
            .iter()
            .filter_map(|i| match i.id {
                RankedItemId::Memory(m) => Some(m),
                _ => None,
            })
            .collect();
        assert_eq!(depth_1_ids, vec![b], "depth=1 stops at b");

        let depth_2 = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Memory(a),
                    depth: 2,
                    direction: Direction::Outgoing,
                    relation_types: None,
                    include_statements: false,
                },
                &caller_config(),
            )
            .expect("retrieve depth-2");
        let depth_2_ids: Vec<MemoryId> = depth_2
            .iter()
            .filter_map(|i| match i.id {
                RankedItemId::Memory(m) => Some(m),
                _ => None,
            })
            .collect();
        assert!(depth_2_ids.contains(&b));
        assert!(
            depth_2_ids.contains(&c),
            "c reachable at depth 2 via a→b→c, got {depth_2_ids:?}"
        );
        // b at depth 1 outranks c at depth 2 (proximity_score
        // 1/2 vs 1/3 at equal edge weight).
        let b_pos = depth_2_ids.iter().position(|x| *x == b).expect("b present");
        let c_pos = depth_2_ids.iter().position(|x| *x == c).expect("c present");
        assert!(b_pos < c_pos);
    }

    #[test]
    fn walk_excludes_followed_by_temporal_edges() {
        // FollowedBy records session order, not relevance, so the
        // graph walk must never traverse or emit it — otherwise the
        // query-independent session chain floods retrieval.
        let (_dir, stores, metadata) = fresh_with_metadata();
        let a = mid(20);
        let temporal = mid(21);
        let similar = mid(22);
        for m in [a, temporal, similar] {
            put_memory(&metadata, m);
        }
        link_memories(&metadata, a, EdgeKind::FollowedBy, temporal, 1.0);
        link_memories(&metadata, a, EdgeKind::SimilarTo, similar, 1.0);

        let retriever = make_retriever(stores);
        let hits = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Memory(a),
                    depth: 1,
                    direction: Direction::Both,
                    relation_types: None,
                    include_statements: false,
                },
                &caller_config(),
            )
            .expect("retrieve");
        let ids: Vec<MemoryId> = hits
            .iter()
            .filter_map(|i| match i.id {
                RankedItemId::Memory(m) => Some(m),
                _ => None,
            })
            .collect();
        assert!(ids.contains(&similar), "SimilarTo neighbour is retrieved");
        assert!(
            !ids.contains(&temporal),
            "FollowedBy neighbour must be excluded, got {ids:?}"
        );
    }

    #[test]
    fn walk_memory_edges_missing_anchor_errors() {
        let (_dir, stores, _metadata) = fresh_with_metadata();
        let retriever = make_retriever(stores);
        let err = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Memory(mid(99)),
                    depth: 1,
                    direction: Direction::Outgoing,
                    relation_types: None,
                    include_statements: false,
                },
                &caller_config(),
            )
            .expect_err("anchor missing");
        assert!(matches!(err, GraphError::MemoryAnchorNotFound(_)));
    }
}

// ---------------------------------------------------------------------------
// Unified walk — Wave 3a coverage. Exercises the new single-path BFS
// over `NodeRef` directly so regressions in the collapsed dispatch
// surface independently of the trait-level Star/Path/Subgraph tests.
// ---------------------------------------------------------------------------

mod unified_walk {
    use super::*;

    use std::collections::{HashMap, HashSet};

    use brain_core::{EdgeKind, MemoryId, MemoryKind, SessionId, SpaceId};
    use brain_metadata::tables::edge::{
        derived_by, link, origin, zero_disambiguator, EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE,
    };
    use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};

    fn mid(slot: u64) -> MemoryId {
        MemoryId::pack(1, slot, 1)
    }

    fn put_memory(metadata: &Arc<MetadataDb>, id: MemoryId) {
        let row = MemoryMetadata::new_active(
            id,
            brain_core::NamespaceId::SYSTEM,
            SpaceId::from([0u8; 16]),
            SessionId(0),
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0u8; 16],
            0.5,
            0,
            1_700_000_000_000_000_000,
        );
        let wtxn = metadata.write_txn().expect("wtxn");
        {
            let mut t = wtxn.open_table(MEMORIES_TABLE).expect("open memories");
            t.insert(&id.to_be_bytes(), &row).expect("insert memory");
        }
        wtxn.commit().expect("commit");
    }

    fn link_memories(
        metadata: &Arc<MetadataDb>,
        from: MemoryId,
        kind: EdgeKind,
        to: MemoryId,
        weight: f32,
    ) {
        let data = EdgeData::new(
            weight,
            origin::EXPLICIT,
            derived_by::CLIENT,
            1_700_000_000_000_000_000,
        );
        let wtxn = metadata.write_txn().expect("wtxn");
        {
            let mut out = wtxn.open_table(EDGES_TABLE).expect("out");
            let mut rev = wtxn.open_table(EDGES_REVERSE_TABLE).expect("rev");
            link(
                &mut out,
                &mut rev,
                brain_core::NodeRef::Memory(from),
                brain_core::EdgeKindRef::Builtin(kind),
                brain_core::NodeRef::Memory(to),
                zero_disambiguator(),
                &data,
            )
            .expect("link");
        }
        wtxn.commit().expect("commit");
    }

    // -------------------------------------------------------------
    // Memory anchor — exercises Builtin substrate edges.
    // -------------------------------------------------------------

    #[test]
    fn walk_memory_anchor_returns_substrate_neighbours() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let a = mid(101);
        let b = mid(102);
        let c = mid(103);
        for m in [a, b, c] {
            put_memory(&metadata, m);
        }
        link_memories(&metadata, a, EdgeKind::Caused, b, 0.9);
        link_memories(&metadata, a, EdgeKind::References, c, 0.5);

        let retriever = make_retriever(stores);
        let result = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Memory(a),
                    depth: 1,
                    direction: Direction::Outgoing,
                    relation_types: None,
                    include_statements: false,
                },
                &caller_config(),
            )
            .expect("retrieve");

        let ids: Vec<MemoryId> = result
            .iter()
            .filter_map(|i| match i.id {
                RankedItemId::Memory(m) => Some(m),
                _ => None,
            })
            .collect();
        assert!(ids.contains(&b), "b reachable directly");
        assert!(ids.contains(&c), "c reachable directly");
        assert!(!ids.contains(&a), "anchor itself not emitted");
    }

    // -------------------------------------------------------------
    // Entity anchor — exercises typed-graph relations.
    // -------------------------------------------------------------

    #[test]
    fn walk_entity_anchor_returns_typed_relation_neighbours() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let type_id = current_person_type(&metadata);
        let a = put_entity(&metadata, "A", type_id);
        let b = put_entity(&metadata, "B", type_id);
        let rt = intern_relation_type(&metadata, "brain", "knows");
        let rel = create_relation(&metadata, rt, a, b);

        let retriever = make_retriever(stores);
        let result = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Entity(a),
                    depth: 1,
                    direction: Direction::Outgoing,
                    relation_types: None,
                    include_statements: false,
                },
                &caller_config(),
            )
            .expect("retrieve");

        let mut sees_b = false;
        let mut sees_relation = false;
        for item in &result {
            match item.id {
                RankedItemId::Entity(id) if id == b => sees_b = true,
                RankedItemId::Relation(id) if id == rel => sees_relation = true,
                _ => {}
            }
        }
        assert!(sees_b, "neighbour entity emitted");
        assert!(sees_relation, "relation hit emitted alongside neighbour");
    }

    // -------------------------------------------------------------
    // relation_type_filter behaviour.
    // -------------------------------------------------------------

    #[test]
    fn walk_with_relation_type_filter_excludes_substrate_kinds() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let m1 = mid(201);
        let m2 = mid(202);
        for m in [m1, m2] {
            put_memory(&metadata, m);
        }
        link_memories(&metadata, m1, EdgeKind::Caused, m2, 1.0);

        // Filter `Some([knows])` on a memory anchor must yield no
        // hits — substrate edges have no relation type and a
        // non-empty allow-list is an opt-in to typed-only.
        let knows = intern_relation_type(&metadata, "brain", "knows");

        let retriever = make_retriever(stores);
        let result = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Memory(m1),
                    depth: 1,
                    direction: Direction::Outgoing,
                    relation_types: Some(vec![knows]),
                    include_statements: false,
                },
                &caller_config(),
            )
            .expect("retrieve");
        let ids: Vec<MemoryId> = result
            .iter()
            .filter_map(|i| match i.id {
                RankedItemId::Memory(m) => Some(m),
                _ => None,
            })
            .collect();
        assert!(
            ids.is_empty(),
            "typed-relation filter excludes substrate neighbours, got {ids:?}",
        );
    }

    #[test]
    fn walk_with_no_filter_includes_all_kinds() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let type_id = current_person_type(&metadata);

        // Mixed graph: typed relation A_e → B_e plus a substrate
        // edge m1 → m2. Two anchor walks (entity, then memory) with
        // filter = None should each return their respective neighbour.
        let a_e = put_entity(&metadata, "A", type_id);
        let b_e = put_entity(&metadata, "B", type_id);
        let rt = intern_relation_type(&metadata, "brain", "likes");
        create_relation(&metadata, rt, a_e, b_e);

        let m1 = mid(301);
        let m2 = mid(302);
        for m in [m1, m2] {
            put_memory(&metadata, m);
        }
        link_memories(&metadata, m1, EdgeKind::SimilarTo, m2, 0.7);

        let retriever = make_retriever(stores);

        let entity_hits = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Entity(a_e),
                    depth: 1,
                    direction: Direction::Outgoing,
                    relation_types: None,
                    include_statements: false,
                },
                &caller_config(),
            )
            .expect("entity retrieve");
        assert!(entity_hits
            .iter()
            .any(|h| matches!(h.id, RankedItemId::Entity(e) if e == b_e)));

        let memory_hits = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Memory(m1),
                    depth: 1,
                    direction: Direction::Outgoing,
                    relation_types: None,
                    include_statements: false,
                },
                &caller_config(),
            )
            .expect("memory retrieve");
        assert!(memory_hits
            .iter()
            .any(|h| matches!(h.id, RankedItemId::Memory(m) if m == m2)));
    }

    // -------------------------------------------------------------
    // depth = 0 — anchor-only, no emissions.
    // -------------------------------------------------------------

    #[test]
    fn walk_depth_zero_returns_anchor_only() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let m1 = mid(401);
        let m2 = mid(402);
        for m in [m1, m2] {
            put_memory(&metadata, m);
        }
        link_memories(&metadata, m1, EdgeKind::Caused, m2, 1.0);

        let retriever = make_retriever(stores);
        let result = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Memory(m1),
                    depth: 0,
                    direction: Direction::Outgoing,
                    relation_types: None,
                    include_statements: false,
                },
                &caller_config(),
            )
            .expect("retrieve");
        // depth = 0 caps the walk at the anchor; anchor itself is
        // never emitted (hop = 0 is filtered out). The set is empty.
        assert!(
            result.is_empty(),
            "depth=0 produces empty set, got {result:?}",
        );
    }

    // -------------------------------------------------------------
    // Cycle dedup.
    // -------------------------------------------------------------

    #[test]
    fn walk_visited_dedup_prevents_cycles() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let a = mid(501);
        let b = mid(502);
        for m in [a, b] {
            put_memory(&metadata, m);
        }
        // 3-cycle in directed substrate edges: A → B → A.
        link_memories(&metadata, a, EdgeKind::Caused, b, 1.0);
        link_memories(&metadata, b, EdgeKind::Caused, a, 1.0);

        let retriever = make_retriever(stores);
        let result = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Memory(a),
                    depth: 4,
                    direction: Direction::Outgoing,
                    relation_types: None,
                    include_statements: false,
                },
                &caller_config(),
            )
            .expect("retrieve");

        let mut counts: HashMap<MemoryId, usize> = HashMap::new();
        for item in &result {
            if let RankedItemId::Memory(m) = item.id {
                *counts.entry(m).or_insert(0) += 1;
            }
        }
        assert!(
            counts.values().all(|&c| c == 1),
            "no duplicates: {counts:?}"
        );
        assert!(
            !counts.contains_key(&a),
            "anchor never emitted, even via cycle"
        );
        assert_eq!(counts.get(&b).copied().unwrap_or(0), 1, "b emitted once");
    }

    // -------------------------------------------------------------
    // Per-hop branching cap.
    // -------------------------------------------------------------

    #[test]
    fn walk_max_branching_truncates_per_hop() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let a = mid(601);
        put_memory(&metadata, a);
        // 10 outgoing edges from a; cap at 4 should truncate.
        let kids: Vec<MemoryId> = (0..10).map(|i| mid(700 + i)).collect();
        for &k in &kids {
            put_memory(&metadata, k);
            link_memories(&metadata, a, EdgeKind::References, k, 1.0);
        }

        let retriever = make_retriever(stores);
        let config = GraphRetrieverConfig {
            max_branching: 4,
            ..caller_config()
        };
        let result = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Memory(a),
                    depth: 1,
                    direction: Direction::Outgoing,
                    relation_types: None,
                    include_statements: false,
                },
                &config,
            )
            .expect("retrieve");

        let mem_count = result
            .iter()
            .filter(|h| matches!(h.id, RankedItemId::Memory(_)))
            .count();
        assert_eq!(
            mem_count, 4,
            "per-hop cap caps unique neighbours, got {mem_count}",
        );
    }

    // -------------------------------------------------------------
    // Both-direction unions outgoing + incoming.
    // -------------------------------------------------------------

    #[test]
    fn walk_direction_both_unions_outgoing_and_incoming() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let center = mid(801);
        let upstream = mid(802);
        let downstream = mid(803);
        for m in [center, upstream, downstream] {
            put_memory(&metadata, m);
        }
        // upstream → center (Caused is asymmetric so direction matters)
        link_memories(&metadata, upstream, EdgeKind::Caused, center, 1.0);
        // center → downstream
        link_memories(&metadata, center, EdgeKind::Caused, downstream, 1.0);

        let retriever = make_retriever(stores);

        let out_only = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Memory(center),
                    depth: 1,
                    direction: Direction::Outgoing,
                    relation_types: None,
                    include_statements: false,
                },
                &caller_config(),
            )
            .expect("out");
        let out_ids: Vec<MemoryId> = out_only
            .iter()
            .filter_map(|i| match i.id {
                RankedItemId::Memory(m) => Some(m),
                _ => None,
            })
            .collect();
        assert_eq!(
            out_ids,
            vec![downstream],
            "outgoing reaches downstream only"
        );

        let in_only = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Memory(center),
                    depth: 1,
                    direction: Direction::Incoming,
                    relation_types: None,
                    include_statements: false,
                },
                &caller_config(),
            )
            .expect("in");
        let in_ids: Vec<MemoryId> = in_only
            .iter()
            .filter_map(|i| match i.id {
                RankedItemId::Memory(m) => Some(m),
                _ => None,
            })
            .collect();
        assert_eq!(in_ids, vec![upstream], "incoming reaches upstream only");

        let both = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Memory(center),
                    depth: 1,
                    direction: Direction::Both,
                    relation_types: None,
                    include_statements: false,
                },
                &caller_config(),
            )
            .expect("both");
        let both_ids: HashSet<MemoryId> = both
            .iter()
            .filter_map(|i| match i.id {
                RankedItemId::Memory(m) => Some(m),
                _ => None,
            })
            .collect();
        assert!(both_ids.contains(&upstream));
        assert!(both_ids.contains(&downstream));
    }

    // -------------------------------------------------------------
    // Statements pivot — entity nodes only.
    // -------------------------------------------------------------

    #[test]
    fn walk_with_statements_pivot_emits_statement_ids_for_entity_nodes() {
        use brain_core::{EvidenceRef, Statement, StatementKind, StatementObject, SubjectRef};
        use brain_core::{ExtractorId, StatementId};
        use brain_metadata::schema::predicate::predicate_intern;
        use brain_metadata::statement::statement_create;

        let (_dir, stores, metadata) = fresh_with_metadata();
        let type_id = current_person_type(&metadata);
        let alice = put_entity(&metadata, "Alice", type_id);
        let bob = put_entity(&metadata, "Bob", type_id);

        // Intern a predicate then create a single Fact about Alice
        // pointing at Bob — keeps the object an Entity so we don't
        // depend on literal/value plumbing.
        let predicate_id = {
            let wtxn = metadata.write_txn().expect("wtxn");
            let id = predicate_intern(
                &wtxn,
                DeclScope::base("brain"),
                "knows_about",
                None,
                0,
                1,
                "",
                false,
                0,
            )
            .expect("predicate");
            wtxn.commit().expect("commit");
            id
        };
        let stmt_id = StatementId::new();
        let stmt = Statement::new_root(
            stmt_id,
            StatementKind::Fact,
            SubjectRef::Entity(alice),
            predicate_id,
            StatementObject::Entity(bob),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            1_700_000_000_000_000_000,
            1,
        );
        {
            let wtxn = metadata.statement_write_txn().expect("wtxn");
            statement_create(
                &wtxn,
                __ts(),
                brain_core::SessionId::DEFAULT,
                &stmt,
                1_700_000_000_000_000_000,
            )
            .expect("statement_create");
            wtxn.commit().expect("commit");
        }

        let retriever = make_retriever(stores);
        // Subgraph implies include_statements = true.
        let result = retriever
            .retrieve(
                &GraphQuery::Subgraph {
                    anchor: GraphAnchor::Entity(alice),
                    depth: 1,
                },
                &caller_config(),
            )
            .expect("retrieve");

        let saw_statement = result
            .iter()
            .any(|h| matches!(h.id, RankedItemId::Statement(id) if id == stmt_id));
        assert!(
            saw_statement,
            "statement pivot surfaces alice's fact, got {result:?}",
        );
    }
}

// ---------------------------------------------------------------------------
// Property tests — invariants over randomised cyclic graphs.
//
// Cycle-bug regression bait: if `visited.insert(...)` is ever removed or
// reordered, a cycle would emit a node twice or pin it to the wrong hop.
// The walker's contract is that each reachable node appears at most once
// in the result, and never the anchor itself.
// ---------------------------------------------------------------------------

mod property {
    use super::*;

    use std::collections::{HashMap, HashSet, VecDeque};

    use brain_core::{EdgeKind, MemoryId, MemoryKind, SessionId, SpaceId};
    use brain_index::{proximity_score, RankedItemId};
    use brain_metadata::tables::edge::{
        derived_by, link, origin, zero_disambiguator, EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE,
    };
    use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
    use proptest::collection::vec as pvec;
    use proptest::prelude::*;

    fn mid(slot: u64) -> MemoryId {
        MemoryId::pack(1, slot, 1)
    }

    fn put_memory(metadata: &Arc<MetadataDb>, id: MemoryId) {
        let row = MemoryMetadata::new_active(
            id,
            brain_core::NamespaceId::SYSTEM,
            SpaceId::from([0u8; 16]),
            SessionId(0),
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0u8; 16],
            0.5,
            0,
            1_700_000_000_000_000_000,
        );
        let wtxn = metadata.write_txn().expect("wtxn");
        {
            let mut t = wtxn.open_table(MEMORIES_TABLE).expect("open memories");
            t.insert(&id.to_be_bytes(), &row).expect("insert memory");
        }
        wtxn.commit().expect("commit");
    }

    fn link_unique(metadata: &Arc<MetadataDb>, edges: &[(usize, usize)], nodes: &[MemoryId]) {
        // Dedup at construction so the link op never trips on a
        // duplicate key.
        let mut seen: HashSet<(usize, usize)> = HashSet::new();
        let wtxn = metadata.write_txn().expect("wtxn");
        {
            let mut out = wtxn.open_table(EDGES_TABLE).expect("out");
            let mut rev = wtxn.open_table(EDGES_REVERSE_TABLE).expect("rev");
            for &(a, b) in edges {
                if a == b {
                    continue;
                }
                if !seen.insert((a, b)) {
                    continue;
                }
                let data = EdgeData::new(
                    1.0,
                    origin::EXPLICIT,
                    derived_by::CLIENT,
                    1_700_000_000_000_000_000,
                );
                link(
                    &mut out,
                    &mut rev,
                    brain_core::NodeRef::Memory(nodes[a]),
                    brain_core::EdgeKindRef::Builtin(EdgeKind::Caused),
                    brain_core::NodeRef::Memory(nodes[b]),
                    zero_disambiguator(),
                    &data,
                )
                .expect("link");
            }
        }
        wtxn.commit().expect("commit");
    }

    /// Compute the ground-truth minimum hop distance from the anchor
    /// to every reachable node via outgoing edges, with the walk
    /// bounded by `depth`. Mirrors the BFS the production walker
    /// performs — independently reimplemented so a regression in the
    /// production code can't accidentally pass.
    fn shortest_hops(
        anchor_idx: usize,
        n: usize,
        edges: &[(usize, usize)],
        depth: u8,
    ) -> HashMap<usize, u8> {
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut seen: HashSet<(usize, usize)> = HashSet::new();
        for &(a, b) in edges {
            if a == b || a >= n || b >= n {
                continue;
            }
            if seen.insert((a, b)) {
                adj[a].push(b);
            }
        }
        let mut dist: HashMap<usize, u8> = HashMap::new();
        let mut queue: VecDeque<(usize, u8)> = VecDeque::new();
        queue.push_back((anchor_idx, 0));
        dist.insert(anchor_idx, 0);
        while let Some((cur, d)) = queue.pop_front() {
            if d >= depth {
                continue;
            }
            for &nbr in &adj[cur] {
                if let std::collections::hash_map::Entry::Vacant(e) = dist.entry(nbr) {
                    e.insert(d + 1);
                    queue.push_back((nbr, d + 1));
                }
            }
        }
        dist
    }

    proptest! {
        // 32 cases per the plan; cheap fixtures so the whole property
        // runs in well under the per-test budget.
        #![proptest_config(ProptestConfig {
            cases: 32,
            ..ProptestConfig::default()
        })]

        #[test]
        fn walker_emits_each_reachable_node_at_min_depth(
            n in 3usize..=12,
            edge_count in 2usize..=6,
            depth in 1u8..=4,
            edge_pairs in pvec((0usize..12, 0usize..12), 2..=6),
            anchor_pick in 0usize..12,
        ) {
            // Bound the edge index range to the actual node count.
            let edges: Vec<(usize, usize)> = edge_pairs
                .into_iter()
                .take(edge_count)
                .map(|(a, b)| (a % n, b % n))
                .collect();
            let anchor_idx = anchor_pick % n;

            let (_dir, stores, metadata) = fresh_with_metadata();
            // Assign distinct MemoryIds in slot 9000..9000+n so the
            // fixture is reproducible across cases.
            let nodes: Vec<MemoryId> = (0..n).map(|i| mid(9000 + i as u64)).collect();
            for &m in &nodes {
                put_memory(&metadata, m);
            }
            link_unique(&metadata, &edges, &nodes);

            let retriever = make_retriever(stores);
            let result = retriever
                .retrieve(
                    &GraphQuery::Star {
                        anchor: GraphAnchor::Memory(nodes[anchor_idx]),
                        depth,
                        direction: Direction::Outgoing,
                        relation_types: None,
                        include_statements: false,
                    },
                    &caller_config(),
                )
                .expect("retrieve");

            // Build reverse lookup: id → idx.
            let id_to_idx: HashMap<MemoryId, usize> =
                nodes.iter().copied().enumerate().map(|(i, m)| (m, i)).collect();

            // Each emitted memory id is unique.
            let mut seen: HashMap<usize, u32> = HashMap::new();
            for item in &result {
                if let RankedItemId::Memory(m) = item.id {
                    let idx = *id_to_idx.get(&m).expect("emitted unknown id");
                    *seen.entry(idx).or_insert(0) += 1;
                }
            }
            for (idx, count) in &seen {
                prop_assert_eq!(
                    *count, 1,
                    "node {} emitted {} times (cycle dedup broken)",
                    idx, count,
                );
            }

            // Anchor itself never emitted.
            prop_assert!(
                !seen.contains_key(&anchor_idx),
                "anchor must never appear in result",
            );

            // For each emitted node, the score matches the min-hop
            // proximity. The production walker computes
            // `proximity_score(d) * weight`; all our edges carry
            // weight = 1.0 so the comparison collapses to the bare
            // proximity_score.
            let truth = shortest_hops(anchor_idx, n, &edges, depth);
            for item in &result {
                if let RankedItemId::Memory(m) = item.id {
                    let idx = *id_to_idx.get(&m).expect("known id");
                    let min_d = truth.get(&idx).copied().expect(
                        "walker emitted an unreachable node",
                    );
                    // The score must equal proximity_score(min_d).
                    let want = proximity_score(min_d);
                    prop_assert!(
                        (item.score - want).abs() < 1e-5,
                        "score for node {} = {}, want proximity_score({}) = {}",
                        idx, item.score, min_d, want,
                    );
                }
            }

            // Emissions ≤ number of reachable nodes (excluding anchor).
            let reachable: usize = truth.keys().filter(|&&k| k != anchor_idx).count();
            let emitted = seen.len();
            prop_assert!(
                emitted <= reachable,
                "emitted {} > reachable {} (visited dedup broken)",
                emitted, reachable,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Tenant isolation — the anchor and every emitted node must belong to the
// caller's `(namespace, space)` scope. A foreign anchor reads as absent (no
// existence oracle); a foreign neighbour reached over the flat edge table is
// filtered out.
// ---------------------------------------------------------------------------

mod tenant_isolation {
    use super::*;

    use brain_core::{EdgeKind, MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
    use brain_metadata::relation::ops::relation_create;
    use brain_metadata::tables::edge::{
        derived_by, link, origin, zero_disambiguator, EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE,
    };
    use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
    use brain_metadata::RowScope;

    const FOREIGN_NS: u32 = 4242;
    const FOREIGN_SPACE: [u8; 16] = [9u8; 16];

    fn foreign_scope() -> RowScope {
        RowScope::from_bytes(FOREIGN_NS, FOREIGN_SPACE)
    }

    fn put_entity_scoped(
        metadata: &Arc<MetadataDb>,
        scope: RowScope,
        name: &str,
        type_id: EntityTypeId,
    ) -> EntityId {
        let id = EntityId::new();
        let entity =
            brain_core::Entity::new_active(id, type_id, name.into(), name.to_lowercase(), 0);
        let wtxn = metadata.write_txn().expect("wtxn");
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            &entity,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .expect("entity_put");
        wtxn.commit().expect("commit");
        id
    }

    fn create_relation_scoped(
        metadata: &Arc<MetadataDb>,
        scope: RowScope,
        relation_type: RelationTypeId,
        from: EntityId,
        to: EntityId,
    ) -> RelationId {
        let id = RelationId::new();
        let r = Relation::new_root(
            id,
            relation_type,
            from,
            to,
            0.9,
            Vec::new(),
            ExtractorId::from(0),
            0,
            false,
        );
        let wtxn = metadata.write_txn().expect("wtxn");
        let created = relation_create(
            &wtxn,
            scope,
            &brain_metadata::tables::relation::RelationAttribution::Unattributed,
            SessionId::DEFAULT,
            &r,
            0,
        )
        .expect("relation");
        wtxn.commit().expect("commit");
        created
    }

    fn put_memory_scoped(
        metadata: &Arc<MetadataDb>,
        id: MemoryId,
        ns: NamespaceId,
        space: [u8; 16],
    ) {
        let row = MemoryMetadata::new_active(
            id,
            ns,
            SpaceId::from(space),
            SessionId(0),
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0u8; 16],
            0.5,
            0,
            1_700_000_000_000_000_000,
        );
        let wtxn = metadata.write_txn().expect("wtxn");
        {
            let mut t = wtxn.open_table(MEMORIES_TABLE).expect("open memories");
            t.insert(&id.to_be_bytes(), &row).expect("insert memory");
        }
        wtxn.commit().expect("commit");
    }

    fn link_mem(metadata: &Arc<MetadataDb>, from: MemoryId, kind: EdgeKind, to: MemoryId) {
        let data = EdgeData::new(
            1.0,
            origin::EXPLICIT,
            derived_by::CLIENT,
            1_700_000_000_000_000_000,
        );
        let wtxn = metadata.write_txn().expect("wtxn");
        {
            let mut out = wtxn.open_table(EDGES_TABLE).expect("out");
            let mut rev = wtxn.open_table(EDGES_REVERSE_TABLE).expect("rev");
            link(
                &mut out,
                &mut rev,
                brain_core::NodeRef::Memory(from),
                brain_core::EdgeKindRef::Builtin(kind),
                brain_core::NodeRef::Memory(to),
                zero_disambiguator(),
                &data,
            )
            .expect("link");
        }
        wtxn.commit().expect("commit");
    }

    /// A walk anchored on a FOREIGN-tenant entity — even one with real
    /// neighbours — must read exactly like a walk on an id that never
    /// existed: `AnchorNotFound`, no emission. Otherwise QUERY_TRACE /
    /// QUERY_EXPLAIN would be a cross-tenant existence oracle.
    #[test]
    fn foreign_entity_anchor_reads_as_absent_no_oracle() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let type_id = current_person_type(&metadata);

        // A fully-populated foreign subgraph: anchor + neighbour + relation.
        let f = put_entity_scoped(&metadata, foreign_scope(), "Foreign", type_id);
        let f2 = put_entity_scoped(&metadata, foreign_scope(), "ForeignTwo", type_id);
        let rt = intern_relation_type(&metadata, "brain", "knows");
        create_relation_scoped(&metadata, foreign_scope(), rt, f, f2);

        let retriever = make_retriever(stores);

        let foreign_err = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Entity(f),
                    depth: 2,
                    direction: Direction::Both,
                    relation_types: None,
                    include_statements: true,
                },
                &caller_config(),
            )
            .expect_err("foreign anchor must read as not-found");

        // An id that was never created produces the same variant.
        let absent = EntityId::new();
        let absent_err = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Entity(absent),
                    depth: 2,
                    direction: Direction::Both,
                    relation_types: None,
                    include_statements: true,
                },
                &caller_config(),
            )
            .expect_err("absent anchor is not-found");

        assert!(matches!(foreign_err, GraphError::AnchorNotFound(id) if id == f));
        assert!(matches!(absent_err, GraphError::AnchorNotFound(id) if id == absent));
    }

    /// The isolation fix must not regress the common case: a same-tenant
    /// anchor and its in-scope neighbours still resolve.
    #[test]
    fn same_tenant_anchor_and_neighbours_still_returned() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let type_id = current_person_type(&metadata);
        let a = put_entity(&metadata, "A", type_id);
        let b = put_entity(&metadata, "B", type_id);
        let rt = intern_relation_type(&metadata, "brain", "knows");
        let rel = create_relation(&metadata, rt, a, b);

        let retriever = make_retriever(stores);
        let result = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Entity(a),
                    depth: 1,
                    direction: Direction::Outgoing,
                    relation_types: None,
                    include_statements: false,
                },
                &caller_config(),
            )
            .expect("retrieve");
        assert!(result
            .iter()
            .any(|h| matches!(h.id, RankedItemId::Entity(e) if e == b)));
        assert!(result
            .iter()
            .any(|h| matches!(h.id, RankedItemId::Relation(r) if r == rel)));
    }

    /// A `Builtin` neighbour that belongs to another tenant (reached over
    /// the flat, non-scope-keyed edge table) must be filtered — no node
    /// emitted — while the in-scope neighbour still is.
    #[test]
    fn builtin_neighbour_in_foreign_scope_is_filtered() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let a = MemoryId::pack(1, 1, 1);
        let good = MemoryId::pack(1, 2, 1);
        let bad = MemoryId::pack(1, 3, 1);
        put_memory_scoped(&metadata, a, NamespaceId::SYSTEM, [0u8; 16]);
        put_memory_scoped(&metadata, good, NamespaceId::SYSTEM, [0u8; 16]);
        put_memory_scoped(&metadata, bad, NamespaceId::from(FOREIGN_NS), FOREIGN_SPACE);
        link_mem(&metadata, a, EdgeKind::Caused, good);
        link_mem(&metadata, a, EdgeKind::Caused, bad);

        let retriever = make_retriever(stores);
        let result = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Memory(a),
                    depth: 1,
                    direction: Direction::Outgoing,
                    relation_types: None,
                    include_statements: false,
                },
                &caller_config(),
            )
            .expect("retrieve");
        let ids: Vec<MemoryId> = result
            .iter()
            .filter_map(|i| match i.id {
                RankedItemId::Memory(m) => Some(m),
                _ => None,
            })
            .collect();
        assert!(ids.contains(&good), "in-scope neighbour returned");
        assert!(
            !ids.contains(&bad),
            "foreign-tenant neighbour must be filtered, got {ids:?}",
        );
    }

    /// A dense, cyclic intra-tenant subgraph must terminate and return a
    /// bounded result — the walk cannot run unbounded even with a high
    /// branching factor and a tight time budget.
    #[test]
    fn dense_cyclic_walk_terminates_bounded() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let nodes: Vec<MemoryId> = (0..16).map(|i| MemoryId::pack(1, 3000 + i, 1)).collect();
        for &m in &nodes {
            put_memory_scoped(&metadata, m, NamespaceId::SYSTEM, [0u8; 16]);
        }
        // Complete directed graph (every distinct ordered pair) — maximally
        // dense and riddled with cycles.
        for (i, &from) in nodes.iter().enumerate() {
            for (j, &to) in nodes.iter().enumerate() {
                if i != j {
                    link_mem(&metadata, from, EdgeKind::Caused, to);
                }
            }
        }

        let retriever = make_retriever(stores);
        let config = GraphRetrieverConfig {
            max_branching: 10_000,
            timeout_ms: 5,
            ..caller_config()
        };
        let result = retriever
            .retrieve(
                &GraphQuery::Star {
                    anchor: GraphAnchor::Memory(nodes[0]),
                    depth: 5,
                    direction: Direction::Both,
                    relation_types: None,
                    include_statements: false,
                },
                &config,
            )
            .expect("dense walk terminates");

        // Bounded by top_k, and every emitted node is unique (visited dedup
        // held under the density) and never the anchor.
        assert!(result.len() <= config.top_k);
        let mut seen = std::collections::HashSet::new();
        for item in &result {
            if let RankedItemId::Memory(m) = item.id {
                assert!(m != nodes[0], "anchor never emitted");
                assert!(seen.insert(m), "no duplicate emission");
            }
        }
    }
}

fn __ts() -> brain_metadata::RowScope {
    // Match `caller_config()` (system namespace + zero
    // space) so seeded typed-graph rows fall under the scope the walk
    // reads with; these tests exercise graph topology, not isolation.
    brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0u8; 16])
}

// ---------------------------------------------------------------------------
// Namespace-wide read scope — tenant-isolation acceptance gate.
//
// A single shard physically holds multiple spaces, and multiple namespaces.
// Namespace-wide RECALL widens the *space* half of the read scope so a caller
// sees every space it owns WITHIN ITS OWN NAMESPACE — and never a byte of
// another namespace. These tests pin that guarantee at the graph lane, which
// resolves client-supplied anchors against a flat, non-scope-keyed entity
// table (the exact surface where a widened scope could leak if the namespace
// wall were ever relaxed). They exercise `GraphRetrieverConfig.namespace_wide`
// end to end through `BrainGraphRetriever::retrieve`.
// ---------------------------------------------------------------------------

/// Put an entity row under an explicit `(namespace, space)` scope, so a single
/// metadata DB can host several tenants at once.
fn put_entity_scoped(
    metadata: &Arc<MetadataDb>,
    scope: brain_metadata::RowScope,
    name: &str,
    type_id: EntityTypeId,
) -> EntityId {
    let id = EntityId::new();
    let entity = Entity::new_active(id, type_id, name.into(), name.to_lowercase(), 0);
    let wtxn = metadata.write_txn().expect("wtxn");
    brain_metadata::entity::ops::entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope,
        &entity,
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        brain_core::SessionId::DEFAULT,
        brain_core::MemoryId::from_raw(1),
        1,
    )
    .expect("entity_put");
    wtxn.commit().expect("commit");
    id
}

/// Create a relation under an explicit scope. Both endpoints must reside in
/// that same namespace and space.
fn create_relation_scoped(
    metadata: &Arc<MetadataDb>,
    scope: brain_metadata::RowScope,
    relation_type: RelationTypeId,
    from: EntityId,
    to: EntityId,
) -> RelationId {
    let id = RelationId::new();
    let r = Relation::new_root(
        id,
        relation_type,
        from,
        to,
        0.9,
        Vec::new(),
        ExtractorId::from(0),
        0,
        false,
    );
    let wtxn = metadata.write_txn().expect("wtxn");
    let created = relation_create(
        &wtxn,
        scope,
        &brain_metadata::tables::relation::RelationAttribution::Unattributed,
        brain_core::SessionId::DEFAULT,
        &r,
        0,
    )
    .expect("relation_create");
    wtxn.commit().expect("commit");
    created
}

/// A star-anchor graph config for a specific caller scope + read width.
fn anchor_config(caller: brain_metadata::RowScope, namespace_wide: bool) -> GraphRetrieverConfig {
    GraphRetrieverConfig {
        caller_namespace: caller.namespace_id,
        caller_space_bytes: caller.space_id_bytes,
        namespace_wide,
        ..caller_config()
    }
}

fn star_anchor(anchor: EntityId) -> GraphQuery {
    GraphQuery::Star {
        anchor: GraphAnchor::Entity(anchor),
        depth: 1,
        direction: Direction::Both,
        relation_types: None,
        include_statements: false,
    }
}

#[test]
fn namespace_wide_admits_own_spaces_never_foreign_namespace() {
    let (_dir, stores, _system) = fresh_with_metadata();

    // Two spaces of namespace A on the same shard, plus one space of a
    // DIFFERENT namespace B.
    let ns_a = brain_core::NamespaceId::from(100);
    let ns_b = brain_core::NamespaceId::from(200);
    // Every row below is seeded into the CALLER's own store, foreign-namespace
    // decoy included. That is deliberate: the walk resolves its store from the
    // caller's namespace, so a decoy in some other file would prove nothing —
    // only a foreign row sitting in the caller's own store keeps the row-level
    // scope check under test.
    let metadata = store_for(&stores, ns_a);
    let type_id = current_person_type(&metadata);
    let space1 = brain_core::SpaceId::new();
    let space2 = brain_core::SpaceId::new();
    let space3 = brain_core::SpaceId::new();
    let a_scope1 = brain_metadata::RowScope::new(ns_a, space1);
    let a_scope2 = brain_metadata::RowScope::new(ns_a, space2);
    let b_scope3 = brain_metadata::RowScope::new(ns_b, space3);

    let a1 = put_entity_scoped(&metadata, a_scope1, "A-own", type_id);
    let a2 = put_entity_scoped(&metadata, a_scope2, "A-sibling", type_id);
    let b3 = put_entity_scoped(&metadata, b_scope3, "B-foreign", type_id);

    let retriever = make_retriever(stores);
    // Caller authenticates as namespace A, space1.
    let caller = a_scope1;

    // --- Space-scoped (default) ------------------------------------------
    let space_cfg = anchor_config(caller, false);
    // Own space anchor resolves.
    assert!(
        retriever.retrieve(&star_anchor(a1), &space_cfg).is_ok(),
        "own-space anchor must resolve when space-scoped"
    );
    // A sibling space in the SAME namespace is invisible when space-scoped —
    // reported identically to an absent anchor.
    assert!(
        matches!(
            retriever.retrieve(&star_anchor(a2), &space_cfg),
            Err(GraphError::AnchorNotFound(_))
        ),
        "sibling-space anchor must NOT resolve when space-scoped"
    );

    // --- Namespace-wide ---------------------------------------------------
    let ns_cfg = anchor_config(caller, true);
    // Own space still resolves.
    assert!(
        retriever.retrieve(&star_anchor(a1), &ns_cfg).is_ok(),
        "own-space anchor must resolve namespace-wide"
    );
    // A sibling space the caller owns now resolves — the space half relaxed.
    assert!(
        retriever.retrieve(&star_anchor(a2), &ns_cfg).is_ok(),
        "sibling-space anchor MUST resolve namespace-wide"
    );
    // TENANT WALL: a foreign namespace's entity NEVER resolves, in EITHER
    // mode — the namespace half is never relaxed. This is the leak gate.
    assert!(
        matches!(
            retriever.retrieve(&star_anchor(b3), &space_cfg),
            Err(GraphError::AnchorNotFound(_))
        ),
        "foreign-namespace anchor must never resolve (space-scoped)"
    );
    assert!(
        matches!(
            retriever.retrieve(&star_anchor(b3), &ns_cfg),
            Err(GraphError::AnchorNotFound(_))
        ),
        "foreign-namespace anchor must NEVER resolve, even namespace-wide"
    );
}

#[test]
fn namespace_wide_walk_emits_sibling_space_never_foreign_namespace() {
    // Namespace-wide results unite each space's own subgraph. A sibling
    // space's anchor is admitted, while a foreign namespace's anchor is not.
    let (_dir, stores, _system) = fresh_with_metadata();

    let ns_a = brain_core::NamespaceId::from(100);
    let ns_b = brain_core::NamespaceId::from(200);
    // All three subgraphs share the caller's store, so admitting an anchor
    // depends on row scope even when the foreign rows are physically present.
    let metadata = store_for(&stores, ns_a);
    let type_id = current_person_type(&metadata);
    let space1 = brain_core::SpaceId::new();
    let space2 = brain_core::SpaceId::new();
    let space3 = brain_core::SpaceId::new();
    let caller = brain_metadata::RowScope::new(ns_a, space1);
    let sibling = brain_metadata::RowScope::new(ns_a, space2);
    let foreign = brain_metadata::RowScope::new(ns_b, space3);

    let a1 = put_entity_scoped(&metadata, caller, "A1", type_id);
    let a1_neighbour = put_entity_scoped(&metadata, caller, "A1-neighbour", type_id);
    let a2_anchor = put_entity_scoped(&metadata, sibling, "A2-anchor", type_id);
    let a2 = put_entity_scoped(&metadata, sibling, "A2", type_id);
    let b3_anchor = put_entity_scoped(&metadata, foreign, "B3-anchor", type_id);
    let b3 = put_entity_scoped(&metadata, foreign, "B3", type_id);

    // Every relation and both of its endpoints share one exact scope.
    let rt = intern_relation_type(&metadata, "brain", "knows");
    let _e_a1 = create_relation_scoped(&metadata, caller, rt, a1, a1_neighbour);
    let _e_a2 = create_relation_scoped(&metadata, sibling, rt, a2_anchor, a2);
    let _e_b3 = create_relation_scoped(&metadata, foreign, rt, b3_anchor, b3);

    let retriever = make_retriever(stores);
    let config = anchor_config(caller, true);

    let mut result = retriever
        .retrieve(&star_anchor(a1), &config)
        .expect("namespace-wide walk from own-space anchor");
    assert!(result
        .iter()
        .any(|item| matches!(item.id, RankedItemId::Entity(id) if id == a1_neighbour)));
    assert!(matches!(
        retriever.retrieve(&star_anchor(a2_anchor), &anchor_config(caller, false)),
        Err(GraphError::AnchorNotFound(id)) if id == a2_anchor
    ));
    result.extend(
        retriever
            .retrieve(&star_anchor(a2_anchor), &config)
            .expect("namespace-wide walk from sibling-space anchor"),
    );
    assert!(matches!(
        retriever.retrieve(&star_anchor(b3_anchor), &config),
        Err(GraphError::AnchorNotFound(id)) if id == b3_anchor
    ));

    let mut sees_a2 = false;
    let mut sees_b3 = false;
    for item in &result {
        if let RankedItemId::Entity(id) = item.id {
            if id == a2 {
                sees_a2 = true;
            }
            if id == b3 {
                sees_b3 = true;
            }
        }
    }
    assert!(
        sees_a2,
        "namespace-wide walk must emit the sibling-space node"
    );
    assert!(
        !sees_b3,
        "TENANT WALL: namespace-wide walk must NEVER emit a foreign-namespace node"
    );
}
// ---------------------------------------------------------------------------
// Semantic-projection edges.
// ---------------------------------------------------------------------------

mod semantic_projection {
    use super::*;

    use brain_core::{EdgeKind, EntityId, MemoryId, MemoryKind, SessionId, SpaceId};
    use brain_metadata::tables::edge::{
        derived_by, link, origin, zero_disambiguator, EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE,
    };
    use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
    use brain_planner::retrieval::fusion::{fuse_rrf, DEFAULT_K};
    use brain_planner::retrieval::router::{PerRetrieverWeights, Retriever};

    fn mid(slot: u64) -> MemoryId {
        MemoryId::pack(1, slot, 1)
    }

    fn put_memory(metadata: &Arc<MetadataDb>, id: MemoryId) {
        let row = MemoryMetadata::new_active(
            id,
            brain_core::NamespaceId::SYSTEM,
            SpaceId::from([0u8; 16]),
            SessionId(0),
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0u8; 16],
            0.5,
            0,
            1_700_000_000_000_000_000,
        );
        let wtxn = metadata.write_txn().expect("wtxn");
        {
            let mut t = wtxn.open_table(MEMORIES_TABLE).expect("open memories");
            t.insert(&id.to_be_bytes(), &row).expect("insert memory");
        }
        wtxn.commit().expect("commit");
    }

    /// Write one memory->memory edge with an explicit `derived_by` byte, so a
    /// test can distinguish an HNSW-derived edge from the same kind written by
    /// a client.
    fn link_memories_by(
        metadata: &Arc<MetadataDb>,
        from: MemoryId,
        kind: EdgeKind,
        to: MemoryId,
        weight: f32,
        origin_byte: u8,
        derived_by_byte: u8,
    ) {
        let data = EdgeData::new(
            weight,
            origin_byte,
            derived_by_byte,
            1_700_000_000_000_000_000,
        );
        let wtxn = metadata.write_txn().expect("wtxn");
        {
            let mut out = wtxn.open_table(EDGES_TABLE).expect("out");
            let mut rev = wtxn.open_table(EDGES_REVERSE_TABLE).expect("rev");
            link(
                &mut out,
                &mut rev,
                brain_core::NodeRef::Memory(from),
                brain_core::EdgeKindRef::Builtin(kind),
                brain_core::NodeRef::Memory(to),
                zero_disambiguator(),
                &data,
            )
            .expect("link");
        }
        wtxn.commit().expect("commit");
    }

    fn star(anchor: MemoryId, depth: u8) -> GraphQuery {
        GraphQuery::Star {
            anchor: GraphAnchor::Memory(anchor),
            depth,
            direction: Direction::Both,
            relation_types: None,
            include_statements: false,
        }
    }

    fn memory_ids(items: &[brain_index::RankedItem]) -> Vec<MemoryId> {
        items
            .iter()
            .filter_map(|i| match i.id {
                RankedItemId::Memory(m) => Some(m),
                _ => None,
            })
            .collect()
    }

    /// The similarity worker derives `SimilarTo` from the vector index, so a
    /// neighbour reached only over one carries no evidence the semantic
    /// retriever does not already carry. The walk must not emit it.
    #[test]
    fn hnsw_derived_similar_to_neighbour_is_not_emitted() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let a = mid(401);
        let projected = mid(402);
        for m in [a, projected] {
            put_memory(&metadata, m);
        }
        link_memories_by(
            &metadata,
            a,
            EdgeKind::SimilarTo,
            projected,
            0.95,
            origin::AUTO_DERIVED,
            derived_by::SIMILARITY_WORKER,
        );

        let retriever = make_retriever(stores);
        let hits = retriever
            .retrieve(&star(a, 1), &caller_config())
            .expect("retrieve");
        let ids = memory_ids(&hits);
        assert!(
            !ids.contains(&projected),
            "HNSW-derived SimilarTo neighbour must not be a graph candidate, got {ids:?}"
        );
    }

    /// A `SimilarTo` edge a client asserted is independent evidence, not a
    /// restatement of the vector index, and stays traversable.
    #[test]
    fn client_supplied_similar_to_neighbour_is_still_emitted() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let a = mid(411);
        let asserted = mid(412);
        for m in [a, asserted] {
            put_memory(&metadata, m);
        }
        link_memories_by(
            &metadata,
            a,
            EdgeKind::SimilarTo,
            asserted,
            0.95,
            origin::EXPLICIT,
            derived_by::CLIENT,
        );

        let retriever = make_retriever(stores);
        let hits = retriever
            .retrieve(&star(a, 1), &caller_config())
            .expect("retrieve");
        let ids = memory_ids(&hits);
        assert!(
            ids.contains(&asserted),
            "client-asserted SimilarTo neighbour is independent evidence, got {ids:?}"
        );
    }

    /// Causal edges come from extracted causal statements, not from the vector
    /// index, so they remain independent corroboration.
    #[test]
    fn extraction_derived_causal_neighbour_is_still_emitted() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let a = mid(421);
        let caused = mid(422);
        for m in [a, caused] {
            put_memory(&metadata, m);
        }
        link_memories_by(
            &metadata,
            a,
            EdgeKind::Caused,
            caused,
            0.9,
            origin::AUTO_DERIVED,
            derived_by::CAUSAL_WORKER,
        );

        let retriever = make_retriever(stores);
        let hits = retriever
            .retrieve(&star(a, 1), &caller_config())
            .expect("retrieve");
        let ids = memory_ids(&hits);
        assert!(
            ids.contains(&caused),
            "extraction-derived Caused neighbour is independent evidence, got {ids:?}"
        );
    }

    /// A `Mentions` edge reaches extraction evidence and must survive whatever
    /// `derived_by` byte it carries.
    #[test]
    fn extractor_mentions_edge_is_still_emitted() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let a = mid(431);
        put_memory(&metadata, a);
        let type_id = current_person_type(&metadata);
        let entity = put_entity(&metadata, "Mentioned", type_id);

        let data = EdgeData::new(
            1.0,
            origin::AUTO_DERIVED,
            derived_by::SIMILARITY_WORKER,
            1_700_000_000_000_000_000,
        );
        let wtxn = metadata.write_txn().expect("wtxn");
        {
            let mut out = wtxn.open_table(EDGES_TABLE).expect("out");
            let mut rev = wtxn.open_table(EDGES_REVERSE_TABLE).expect("rev");
            link(
                &mut out,
                &mut rev,
                brain_core::NodeRef::Memory(a),
                brain_core::EdgeKindRef::Mentions,
                brain_core::NodeRef::Entity(entity),
                zero_disambiguator(),
                &data,
            )
            .expect("link");
        }
        wtxn.commit().expect("commit");

        let retriever = make_retriever(stores);
        let hits = retriever
            .retrieve(&star(a, 1), &caller_config())
            .expect("retrieve");
        let entities: Vec<EntityId> = hits
            .iter()
            .filter_map(|i| match i.id {
                RankedItemId::Entity(e) => Some(e),
                _ => None,
            })
            .collect();
        assert!(
            entities.contains(&entity),
            "Mentions edge is extraction evidence despite its derived_by byte, got {entities:?}"
        );
    }

    /// A memory reachable only through an HNSW-derived hop is unreachable in
    /// the graph lane, and so is anything behind it: the first link of the
    /// chain is the vector index restating itself.
    #[test]
    fn nothing_behind_an_hnsw_derived_hop_is_reachable() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let a = mid(441);
        let projected = mid(442);
        let behind = mid(443);
        for m in [a, projected, behind] {
            put_memory(&metadata, m);
        }
        link_memories_by(
            &metadata,
            a,
            EdgeKind::SimilarTo,
            projected,
            0.95,
            origin::AUTO_DERIVED,
            derived_by::SIMILARITY_WORKER,
        );
        link_memories_by(
            &metadata,
            projected,
            EdgeKind::Caused,
            behind,
            0.9,
            origin::AUTO_DERIVED,
            derived_by::CAUSAL_WORKER,
        );

        let retriever = make_retriever(stores);
        let hits = retriever
            .retrieve(&star(a, 2), &caller_config())
            .expect("retrieve");
        let ids = memory_ids(&hits);
        assert!(
            !ids.contains(&projected),
            "projected neighbour must not be emitted, got {ids:?}"
        );
        assert!(
            !ids.contains(&behind),
            "the walk must not traverse the projected edge to reach {behind:?}, got {ids:?}"
        );
    }

    /// `SimilarTo` sorts before `References` in the edge table, so without the
    /// skip a near-duplicate hub spends the whole per-hop branching budget on
    /// projections and sheds the memory's genuine edges.
    #[test]
    fn projection_edges_do_not_spend_the_branching_budget() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let a = mid(451);
        let p1 = mid(452);
        let p2 = mid(453);
        let p3 = mid(454);
        let asserted = mid(455);
        for m in [a, p1, p2, p3, asserted] {
            put_memory(&metadata, m);
        }
        for p in [p1, p2, p3] {
            link_memories_by(
                &metadata,
                a,
                EdgeKind::SimilarTo,
                p,
                0.95,
                origin::AUTO_DERIVED,
                derived_by::SIMILARITY_WORKER,
            );
        }
        link_memories_by(
            &metadata,
            a,
            EdgeKind::References,
            asserted,
            0.4,
            origin::EXPLICIT,
            derived_by::CLIENT,
        );

        let config = GraphRetrieverConfig {
            max_branching: 1,
            ..caller_config()
        };
        let retriever = make_retriever(stores);
        let hits = retriever.retrieve(&star(a, 1), &config).expect("retrieve");
        let ids = memory_ids(&hits);
        assert!(
            ids.contains(&asserted),
            "the one branching slot belongs to the client edge, got {ids:?}"
        );
    }

    /// Fusion ranking: the semantic lane already returned the near-duplicate,
    /// so once the graph lane stops voting for it a genuine graph-only hit
    /// outranks it.
    #[test]
    fn fused_order_prefers_independent_evidence_over_a_projection() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let anchor = mid(461);
        let near_duplicate = mid(462);
        let graph_only = mid(463);
        for m in [anchor, near_duplicate, graph_only] {
            put_memory(&metadata, m);
        }
        link_memories_by(
            &metadata,
            anchor,
            EdgeKind::SimilarTo,
            near_duplicate,
            0.98,
            origin::AUTO_DERIVED,
            derived_by::SIMILARITY_WORKER,
        );
        link_memories_by(
            &metadata,
            anchor,
            EdgeKind::References,
            graph_only,
            0.4,
            origin::EXPLICIT,
            derived_by::CLIENT,
        );

        let retriever = make_retriever(stores);
        let graph_lane = retriever
            .retrieve(&star(anchor, 1), &caller_config())
            .expect("retrieve");

        // The semantic lane the graph walk was anchored on: it already found
        // the near-duplicate on its own, and never saw the graph-only hit.
        let semantic_lane = vec![
            brain_index::RankedItem {
                id: RankedItemId::Memory(anchor),
                rank: 1,
                score: 0.9,
                snippet: None,
            },
            brain_index::RankedItem {
                id: RankedItemId::Memory(near_duplicate),
                rank: 2,
                score: 0.88,
                snippet: None,
            },
        ];

        let fused = fuse_rrf(
            &[
                (Retriever::Semantic, semantic_lane),
                (Retriever::Graph, graph_lane),
            ],
            DEFAULT_K,
            &PerRetrieverWeights::default(),
        );

        let position = |needle: MemoryId| {
            fused
                .iter()
                .position(|f| f.id == RankedItemId::Memory(needle))
        };
        let dup_pos = position(near_duplicate).expect("near-duplicate fused");
        let graph_pos = position(graph_only).expect("graph-only hit fused");
        assert!(
            graph_pos < dup_pos,
            "independent graph hit must outrank the projection-only near-duplicate, \
             graph at {graph_pos}, duplicate at {dup_pos}"
        );

        let dup_lanes: Vec<Retriever> = fused[dup_pos]
            .contributing
            .iter()
            .map(|c| c.retriever)
            .collect();
        assert_eq!(
            dup_lanes,
            vec![Retriever::Semantic],
            "the near-duplicate must carry exactly one lane: the semantic signal itself"
        );
    }
}

mod session_scope {
    use super::*;

    use brain_core::{
        EdgeKind, EvidenceRef, ExtractorId, MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId,
        Statement, StatementKind, StatementObject, SubjectRef,
    };
    use brain_metadata::schema::predicate::predicate_intern;
    use brain_metadata::statement::statement_create;
    use brain_metadata::tables::edge::{
        derived_by, link, origin, zero_disambiguator, EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE,
    };
    use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
    use std::collections::HashSet;

    fn entity_with_session(
        metadata: &Arc<MetadataDb>,
        scope: brain_metadata::RowScope,
        session: SessionId,
        name: &str,
        type_id: EntityTypeId,
    ) -> EntityId {
        let id = EntityId::new();
        let entity = Entity::new_active(id, type_id, name.into(), name.to_lowercase(), 0);
        let wtxn = metadata.write_txn().expect("wtxn");
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            &entity,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            session,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .expect("entity_put");
        wtxn.commit().expect("commit");
        id
    }

    fn relation_with_session(
        metadata: &Arc<MetadataDb>,
        scope: brain_metadata::RowScope,
        session: SessionId,
        relation_type: RelationTypeId,
        from: EntityId,
        to: EntityId,
    ) -> RelationId {
        let id = RelationId::new();
        let relation = Relation::new_root(
            id,
            relation_type,
            from,
            to,
            0.9,
            Vec::new(),
            ExtractorId::from(0),
            0,
            false,
        );
        let wtxn = metadata.write_txn().expect("wtxn");
        let created = relation_create(
            &wtxn,
            scope,
            &brain_metadata::tables::relation::RelationAttribution::Unattributed,
            session,
            &relation,
            0,
        )
        .expect("relation_create");
        wtxn.commit().expect("commit");
        created
    }

    fn memory(metadata: &Arc<MetadataDb>, id: MemoryId, session: SessionId) {
        let row = MemoryMetadata::new_active(
            id,
            NamespaceId::SYSTEM,
            SpaceId::from([0u8; 16]),
            session,
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0u8; 16],
            0.5,
            0,
            1_700_000_000_000_000_000,
        );
        let wtxn = metadata.write_txn().expect("wtxn");
        let mut table = wtxn.open_table(MEMORIES_TABLE).expect("memories");
        table
            .insert(&id.to_be_bytes(), &row)
            .expect("insert memory");
        drop(table);
        wtxn.commit().expect("commit");
    }

    fn link_memories(metadata: &Arc<MetadataDb>, from: MemoryId, to: MemoryId) {
        let data = EdgeData::new(
            1.0,
            origin::EXPLICIT,
            derived_by::CLIENT,
            1_700_000_000_000_000_000,
        );
        let wtxn = metadata.write_txn().expect("wtxn");
        let mut out = wtxn.open_table(EDGES_TABLE).expect("edges");
        let mut reverse = wtxn.open_table(EDGES_REVERSE_TABLE).expect("reverse edges");
        link(
            &mut out,
            &mut reverse,
            brain_core::NodeRef::Memory(from),
            brain_core::EdgeKindRef::Builtin(EdgeKind::Caused),
            brain_core::NodeRef::Memory(to),
            zero_disambiguator(),
            &data,
        )
        .expect("link");
        drop(reverse);
        drop(out);
        wtxn.commit().expect("commit");
    }

    fn memory_star(anchor: MemoryId) -> GraphQuery {
        GraphQuery::Star {
            anchor: GraphAnchor::Memory(anchor),
            depth: 1,
            direction: Direction::Both,
            relation_types: None,
            include_statements: false,
        }
    }

    fn entity_ids(items: &[brain_index::RankedItem]) -> HashSet<EntityId> {
        items
            .iter()
            .filter_map(|item| match item.id {
                RankedItemId::Entity(id) => Some(id),
                _ => None,
            })
            .collect()
    }

    fn relation_ids(items: &[brain_index::RankedItem]) -> HashSet<RelationId> {
        items
            .iter()
            .filter_map(|item| match item.id {
                RankedItemId::Relation(id) => Some(id),
                _ => None,
            })
            .collect()
    }

    fn memory_ids(items: &[brain_index::RankedItem]) -> HashSet<MemoryId> {
        items
            .iter()
            .filter_map(|item| match item.id {
                RankedItemId::Memory(id) => Some(id),
                _ => None,
            })
            .collect()
    }

    fn session_config(session: u64) -> GraphRetrieverConfig {
        GraphRetrieverConfig {
            session_ids: vec![session],
            ..caller_config()
        }
    }

    type RelationFixture = (
        TempDir,
        NamespaceStores,
        Arc<MetadataDb>,
        EntityId,
        EntityId,
        EntityId,
        RelationId,
        RelationId,
    );

    fn relation_fixture() -> RelationFixture {
        let (dir, stores, metadata) = fresh_with_metadata();
        let type_id = current_person_type(&metadata);
        let scope = __ts();
        let a = entity_with_session(&metadata, scope, SessionId(5), "A", type_id);
        let b = entity_with_session(&metadata, scope, SessionId(5), "B", type_id);
        let c = entity_with_session(&metadata, scope, SessionId(7), "C", type_id);
        let rt = intern_relation_type(&metadata, "brain", "knows");
        let r_ab = relation_with_session(&metadata, scope, SessionId(5), rt, a, b);
        let r_ac = relation_with_session(&metadata, scope, SessionId(7), rt, a, c);
        (dir, stores, metadata, a, b, c, r_ab, r_ac)
    }

    #[test]
    fn session_scoped_walk_emits_only_in_session_relations_and_their_entities() {
        let (_dir, stores, _metadata, a, b, c, r_ab, r_ac) = relation_fixture();
        let hits = make_retriever(stores)
            .retrieve(&star_anchor(a), &session_config(5))
            .expect("retrieve");
        assert_eq!(relation_ids(&hits), HashSet::from([r_ab]));
        assert_eq!(entity_ids(&hits), HashSet::from([b]));
        assert!(!entity_ids(&hits).contains(&c));
        assert!(!entity_ids(&hits).contains(&a));
        assert!(!relation_ids(&hits).contains(&r_ac));
    }

    #[test]
    fn unscoped_walk_emits_every_session() {
        let (_dir, stores, _metadata, a, b, c, r_ab, r_ac) = relation_fixture();
        let hits = make_retriever(stores)
            .retrieve(&star_anchor(a), &caller_config())
            .expect("retrieve");
        assert_eq!(relation_ids(&hits), HashSet::from([r_ab, r_ac]));
        assert_eq!(entity_ids(&hits), HashSet::from([b, c]));
    }

    #[test]
    fn default_session_narrowing_excludes_session_tagged_rows() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let type_id = current_person_type(&metadata);
        let scope = __ts();
        let a = entity_with_session(&metadata, scope, SessionId(0), "A", type_id);
        let b = entity_with_session(&metadata, scope, SessionId(0), "B", type_id);
        let c = entity_with_session(&metadata, scope, SessionId(7), "C", type_id);
        let rt = intern_relation_type(&metadata, "brain", "knows");
        let r_ab = relation_with_session(&metadata, scope, SessionId(0), rt, a, b);
        let r_ac = relation_with_session(&metadata, scope, SessionId(7), rt, a, c);
        let retriever = make_retriever(stores);
        let zero = retriever
            .retrieve(&star_anchor(a), &session_config(0))
            .expect("zero retrieve");
        assert_eq!(entity_ids(&zero), HashSet::from([b]));
        assert_eq!(relation_ids(&zero), HashSet::from([r_ab]));
        let seven = retriever
            .retrieve(&star_anchor(a), &session_config(7))
            .expect("seven retrieve");
        assert_eq!(entity_ids(&seven), HashSet::from([c]));
        assert_eq!(relation_ids(&seven), HashSet::from([r_ac]));
    }

    #[test]
    fn session_scoped_walk_emits_only_in_session_memories() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let m0 = MemoryId::pack(1, 501, 1);
        let m1 = MemoryId::pack(1, 502, 1);
        let m2 = MemoryId::pack(1, 503, 1);
        memory(&metadata, m0, SessionId(5));
        memory(&metadata, m1, SessionId(5));
        memory(&metadata, m2, SessionId(7));
        link_memories(&metadata, m0, m1);
        link_memories(&metadata, m0, m2);
        let retriever = make_retriever(stores);
        let scoped = retriever
            .retrieve(&memory_star(m0), &session_config(5))
            .expect("scoped retrieve");
        assert_eq!(memory_ids(&scoped), HashSet::from([m1]));
        let all = retriever
            .retrieve(&memory_star(m0), &caller_config())
            .expect("unscoped retrieve");
        assert_eq!(memory_ids(&all), HashSet::from([m1, m2]));
    }

    #[test]
    fn default_session_narrowing_excludes_session_tagged_memories() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let m0 = MemoryId::pack(1, 511, 1);
        let m1 = MemoryId::pack(1, 512, 1);
        let m2 = MemoryId::pack(1, 513, 1);
        memory(&metadata, m0, SessionId(0));
        memory(&metadata, m1, SessionId(0));
        memory(&metadata, m2, SessionId(7));
        link_memories(&metadata, m0, m1);
        link_memories(&metadata, m0, m2);
        let retriever = make_retriever(stores);
        let zero = retriever
            .retrieve(&memory_star(m0), &session_config(0))
            .expect("zero retrieve");
        assert_eq!(memory_ids(&zero), HashSet::from([m1]));
        let seven = retriever
            .retrieve(&memory_star(m0), &session_config(7))
            .expect("seven retrieve");
        assert_eq!(memory_ids(&seven), HashSet::from([m2]));
    }

    fn predicate(metadata: &Arc<MetadataDb>, name: &str) -> brain_core::PredicateId {
        let wtxn = metadata.write_txn().expect("wtxn");
        let id = predicate_intern(
            &wtxn,
            DeclScope::base("brain"),
            name,
            None,
            0,
            1,
            "",
            false,
            0,
        )
        .expect("predicate");
        wtxn.commit().expect("commit");
        id
    }

    fn statement_with_session(
        metadata: &Arc<MetadataDb>,
        subject: EntityId,
        session: SessionId,
        predicate_id: brain_core::PredicateId,
        object: EntityId,
    ) -> brain_core::StatementId {
        let id = brain_core::StatementId::new();
        let statement = Statement::new_root(
            id,
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate_id,
            StatementObject::Entity(object),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            1_700_000_000_000_000_000,
            1,
        );
        let wtxn = metadata.statement_write_txn().expect("wtxn");
        statement_create(
            &wtxn,
            __ts(),
            session,
            &statement,
            1_700_000_000_000_000_000,
        )
        .expect("statement_create");
        wtxn.commit().expect("commit");
        id
    }

    #[test]
    fn session_scoped_statement_pivot_emits_only_in_session_statements() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let type_id = current_person_type(&metadata);
        let alice = put_entity(&metadata, "Alice", type_id);
        let bob = put_entity(&metadata, "Bob", type_id);
        let p5 = predicate(&metadata, "knows");
        let p7 = predicate(&metadata, "likes");
        let s5 = statement_with_session(&metadata, alice, SessionId(5), p5, bob);
        let s7 = statement_with_session(&metadata, alice, SessionId(7), p7, bob);
        let retriever = make_retriever(stores);
        let scoped = retriever
            .retrieve(
                &GraphQuery::Subgraph {
                    anchor: GraphAnchor::Entity(alice),
                    depth: 1,
                },
                &session_config(5),
            )
            .expect("scoped retrieve");
        let scoped_ids: HashSet<_> = scoped
            .iter()
            .filter_map(|item| match item.id {
                RankedItemId::Statement(id) => Some(id),
                _ => None,
            })
            .collect();
        assert_eq!(scoped_ids, HashSet::from([s5]));
        let all = retriever
            .retrieve(
                &GraphQuery::Subgraph {
                    anchor: GraphAnchor::Entity(alice),
                    depth: 1,
                },
                &caller_config(),
            )
            .expect("unscoped retrieve");
        let all_ids: HashSet<_> = all
            .iter()
            .filter_map(|item| match item.id {
                RankedItemId::Statement(id) => Some(id),
                _ => None,
            })
            .collect();
        assert_eq!(all_ids, HashSet::from([s5, s7]));
    }

    #[test]
    fn tenant_wall_holds_with_a_session_narrowing_present() {
        let (_dir, stores, _system) = fresh_with_metadata();
        let ns_a = NamespaceId::from(100);
        let ns_b = NamespaceId::from(200);
        // Both tenants' rows are seeded into the CALLER's store, so the
        // session narrowing and the tenant wall are tested over one file.
        let metadata = store_for(&stores, ns_a);
        let type_id = current_person_type(&metadata);
        let scope_a = brain_metadata::RowScope::new(ns_a, SpaceId::new());
        let scope_b = brain_metadata::RowScope::new(ns_b, SpaceId::new());
        let a1 = put_entity_scoped(&metadata, scope_a, "A1", type_id);
        let a2 = put_entity_scoped(&metadata, scope_a, "A2", type_id);
        let b3 = put_entity_scoped(&metadata, scope_b, "B3", type_id);
        let b4 = put_entity_scoped(&metadata, scope_b, "B4", type_id);
        let rt = intern_relation_type(&metadata, "brain", "knows");
        let r_a1_a2 = relation_with_session(&metadata, scope_a, SessionId(5), rt, a1, a2);
        let _r_b3_b4 = relation_with_session(&metadata, scope_b, SessionId(5), rt, b3, b4);
        let retriever = make_retriever(stores);
        let config = GraphRetrieverConfig {
            session_ids: vec![5],
            ..anchor_config(scope_a, false)
        };
        let hits = retriever
            .retrieve(&star_anchor(a1), &config)
            .expect("retrieve");
        // Both tenants have an in-session subgraph. Only the caller's own
        // relation and neighbour are emitted; the foreign anchor is refused.
        assert_eq!(relation_ids(&hits), HashSet::from([r_a1_a2]));
        assert_eq!(entity_ids(&hits), HashSet::from([a2]));
        assert!(!entity_ids(&hits).contains(&b3));
        assert!(matches!(
            retriever.retrieve(&star_anchor(b3), &config),
            Err(GraphError::AnchorNotFound(_))
        ));
    }

    #[test]
    fn anchor_is_admitted_whatever_its_session() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let m0 = MemoryId::pack(1, 521, 1);
        let m1 = MemoryId::pack(1, 522, 1);
        memory(&metadata, m0, SessionId(7));
        memory(&metadata, m1, SessionId(5));
        link_memories(&metadata, m0, m1);
        let hits = make_retriever(stores)
            .retrieve(&memory_star(m0), &session_config(5))
            .expect("anchor session does not gate retrieval");
        assert_eq!(memory_ids(&hits), HashSet::from([m1]));
    }

    #[test]
    fn path_crosses_only_in_session_relations() {
        let (_dir, stores, metadata) = fresh_with_metadata();
        let type_id = current_person_type(&metadata);
        let scope = __ts();
        let a = entity_with_session(&metadata, scope, SessionId(5), "A", type_id);
        let b = entity_with_session(&metadata, scope, SessionId(5), "B", type_id);
        let c = entity_with_session(&metadata, scope, SessionId(7), "C", type_id);
        let rt = intern_relation_type(&metadata, "brain", "knows");
        let r_ab = relation_with_session(&metadata, scope, SessionId(5), rt, a, b);
        let r_bc = relation_with_session(&metadata, scope, SessionId(7), rt, b, c);
        let retriever = make_retriever(stores);
        let query = GraphQuery::Path {
            from: a,
            to: c,
            max_depth: 3,
        };

        // Session 5 reaches B but never crosses the session-7 relation into C,
        // so the pair is reported disconnected: both endpoints, no relations.
        let scoped = retriever
            .retrieve(&query, &session_config(5))
            .expect("scoped path");
        assert_eq!(relation_ids(&scoped), HashSet::new());
        assert_eq!(entity_ids(&scoped), HashSet::from([a, c]));

        // Unscoped, both relations form the chain.
        let all = retriever
            .retrieve(&query, &caller_config())
            .expect("unscoped path");
        assert_eq!(relation_ids(&all), HashSet::from([r_ab, r_bc]));
        assert_eq!(entity_ids(&all), HashSet::from([a, b, c]));
    }
}

// ---------------------------------------------------------------------------
// Store resolution.
//
// A namespace's rows live in that namespace's own database. These tests pin
// which file a walk opens: the one its config's namespace names, never the
// shard store (which holds no tenant row) and never another namespace's.
// ---------------------------------------------------------------------------

mod store_resolution {
    use super::*;

    use std::collections::HashSet;

    use brain_core::{EdgeKind, MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
    use brain_metadata::tables::edge::{
        derived_by, link, origin, zero_disambiguator, EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE,
    };
    use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};

    fn put_memory_in(store: &Arc<MetadataDb>, id: MemoryId, ns: NamespaceId, space: [u8; 16]) {
        let row = MemoryMetadata::new_active(
            id,
            ns,
            SpaceId::from(space),
            SessionId(0),
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0u8; 16],
            0.5,
            0,
            1_700_000_000_000_000_000,
        );
        let wtxn = store.write_txn().expect("wtxn");
        {
            let mut t = wtxn.open_table(MEMORIES_TABLE).expect("open memories");
            t.insert(&id.to_be_bytes(), &row).expect("insert memory");
        }
        wtxn.commit().expect("commit");
    }

    fn link_in(store: &Arc<MetadataDb>, from: MemoryId, to: MemoryId) {
        let data = EdgeData::new(
            1.0,
            origin::EXPLICIT,
            derived_by::CLIENT,
            1_700_000_000_000_000_000,
        );
        let wtxn = store.write_txn().expect("wtxn");
        {
            let mut out = wtxn.open_table(EDGES_TABLE).expect("out");
            let mut rev = wtxn.open_table(EDGES_REVERSE_TABLE).expect("rev");
            link(
                &mut out,
                &mut rev,
                brain_core::NodeRef::Memory(from),
                brain_core::EdgeKindRef::Builtin(EdgeKind::References),
                brain_core::NodeRef::Memory(to),
                zero_disambiguator(),
                &data,
            )
            .expect("link");
        }
        wtxn.commit().expect("commit");
    }

    fn memory_star(anchor: MemoryId) -> GraphQuery {
        GraphQuery::Star {
            anchor: GraphAnchor::Memory(anchor),
            depth: 1,
            direction: Direction::Both,
            relation_types: None,
            include_statements: false,
        }
    }

    fn memory_hits(hits: &[brain_index::RankedItem]) -> HashSet<MemoryId> {
        hits.iter()
            .filter_map(|h| match h.id {
                RankedItemId::Memory(id) => Some(id),
                _ => None,
            })
            .collect()
    }

    /// The lane returns rows, and it returns the CALLER'S rows: the walk reads
    /// the namespace store the config names, while an identically-scoped decoy
    /// subgraph in the shard store — the file the lane used to be bound to —
    /// contributes nothing.
    #[test]
    fn the_walk_returns_rows_from_the_namespace_store_never_the_shard_store() {
        let (_dir, stores, tenant) = fresh_with_metadata();
        let shard = Arc::clone(stores.shared());

        let anchor = MemoryId::pack(CALLER_NAMESPACE.raw(), 9_001, 1);
        let own = MemoryId::pack(CALLER_NAMESPACE.raw(), 9_002, 1);
        let decoy = MemoryId::pack(CALLER_NAMESPACE.raw(), 9_003, 1);

        // The caller's real subgraph, in the caller's own store.
        put_memory_in(&tenant, anchor, CALLER_NAMESPACE, CALLER_SPACE);
        put_memory_in(&tenant, own, CALLER_NAMESPACE, CALLER_SPACE);
        link_in(&tenant, anchor, own);

        // A decoy subgraph in the shard store, stamped with the SAME scope so
        // nothing but store choice can separate the two.
        put_memory_in(&shard, anchor, CALLER_NAMESPACE, CALLER_SPACE);
        put_memory_in(&shard, decoy, CALLER_NAMESPACE, CALLER_SPACE);
        link_in(&shard, anchor, decoy);

        let hits = make_retriever(stores)
            .retrieve(&memory_star(anchor), &caller_config())
            .expect("the caller's own namespace store resolves");

        assert_eq!(
            memory_hits(&hits),
            HashSet::from([own]),
            "the lane must return the namespace store's row and nothing from the shard store"
        );
    }

    /// A namespace holds its own file: the same walk, run as another tenant,
    /// finds nothing — not a filtered view of the first tenant's rows.
    #[test]
    fn another_namespaces_config_resolves_a_different_store() {
        let (_dir, stores, tenant) = fresh_with_metadata();

        let anchor = MemoryId::pack(CALLER_NAMESPACE.raw(), 9_101, 1);
        let own = MemoryId::pack(CALLER_NAMESPACE.raw(), 9_102, 1);
        put_memory_in(&tenant, anchor, CALLER_NAMESPACE, CALLER_SPACE);
        put_memory_in(&tenant, own, CALLER_NAMESPACE, CALLER_SPACE);
        link_in(&tenant, anchor, own);

        let other_namespace = stores.admit_namespace("other-tenant").unwrap();
        let retriever = make_retriever(stores);
        assert_eq!(
            memory_hits(
                &retriever
                    .retrieve(&memory_star(anchor), &caller_config())
                    .expect("own namespace")
            ),
            HashSet::from([own])
        );

        let other = GraphRetrieverConfig::for_scope(other_namespace.raw(), CALLER_SPACE);
        assert!(
            matches!(
                retriever.retrieve(&memory_star(anchor), &other),
                Err(GraphError::MemoryAnchorNotFound(_))
            ),
            "another tenant's walk resolves its own store, where this anchor does not exist"
        );
    }

    /// A walk that names no namespace names no store. It is refused with the
    /// cause, not answered out of a guess — an entity id is a bare UUID and a
    /// path's endpoints carry no namespace, so there is nothing to guess from.
    #[test]
    fn a_walk_naming_no_namespace_is_refused_with_the_cause() {
        let (_dir, stores, _tenant) = fresh_with_metadata();
        let unscoped = GraphRetrieverConfig::default();
        let err = make_retriever(stores)
            .retrieve(&memory_star(MemoryId::pack(0, 1, 1)), &unscoped)
            .expect_err("an unscoped walk is refused");
        assert!(matches!(err, GraphError::ScopeMissing), "got {err:?}");
    }

    /// The two anchors answer the scope question identically. `MemoryId`
    /// carries its namespace in its top bits and `EntityId` does not, and that
    /// asymmetry is exactly what a partial fix would have exposed: an
    /// unscoped walk must refuse for both, and a scoped walk must resolve for
    /// both.
    #[test]
    fn entity_and_memory_anchors_treat_scope_alike() {
        let (_dir, stores, tenant) = fresh_with_metadata();
        let type_id = current_person_type(&tenant);

        let entity = put_entity(&tenant, "Scoped", type_id);
        let memory = MemoryId::pack(CALLER_NAMESPACE.raw(), 9_201, 1);
        put_memory_in(&tenant, memory, CALLER_NAMESPACE, CALLER_SPACE);

        let entity_star = GraphQuery::Star {
            anchor: GraphAnchor::Entity(entity),
            depth: 1,
            direction: Direction::Both,
            relation_types: None,
            include_statements: false,
        };

        let retriever = make_retriever(stores);
        let unscoped = GraphRetrieverConfig::default();

        for (what, query) in [
            ("entity", entity_star.clone()),
            ("memory", memory_star(memory)),
        ] {
            let err = retriever
                .retrieve(&query, &unscoped)
                .expect_err("an unscoped walk is refused whatever the anchor");
            assert!(
                matches!(err, GraphError::ScopeMissing),
                "{what} anchor: expected ScopeMissing, got {err:?}"
            );
            retriever
                .retrieve(&query, &caller_config())
                .unwrap_or_else(|e| panic!("{what} anchor: a scoped walk resolves, got {e:?}"));
        }
    }

    /// A row of another namespace planted INSIDE the caller's own store is
    /// still walled out. Resolving the store is not the whole of the tenant
    /// wall, and this is what keeps the row-level check from being satisfied
    /// by store choice alone.
    #[test]
    fn a_foreign_row_inside_the_callers_store_is_still_walled_out() {
        let (_dir, stores, tenant) = fresh_with_metadata();

        let anchor = MemoryId::pack(CALLER_NAMESPACE.raw(), 9_301, 1);
        let own = MemoryId::pack(CALLER_NAMESPACE.raw(), 9_302, 1);
        let planted = MemoryId::pack(CALLER_NAMESPACE.raw(), 9_303, 1);

        put_memory_in(&tenant, anchor, CALLER_NAMESPACE, CALLER_SPACE);
        put_memory_in(&tenant, own, CALLER_NAMESPACE, CALLER_SPACE);
        // Same file, same edge table, foreign owner.
        put_memory_in(&tenant, planted, NamespaceId::from(4242), [9u8; 16]);
        link_in(&tenant, anchor, own);
        link_in(&tenant, anchor, planted);

        let hits = make_retriever(stores)
            .retrieve(&memory_star(anchor), &caller_config())
            .expect("own namespace");

        assert_eq!(
            memory_hits(&hits),
            HashSet::from([own]),
            "a foreign-owned row in the caller's own store must not be emitted"
        );
    }

    /// The foreign anchor planted in the caller's own store reads as absent,
    /// so the walk is not an existence oracle for it either.
    #[test]
    fn a_foreign_anchor_inside_the_callers_store_reads_as_absent() {
        let (_dir, stores, tenant) = fresh_with_metadata();

        let planted = MemoryId::pack(CALLER_NAMESPACE.raw(), 9_401, 1);
        put_memory_in(&tenant, planted, NamespaceId::from(4242), [9u8; 16]);

        let err = make_retriever(stores)
            .retrieve(&memory_star(planted), &caller_config())
            .expect_err("a foreign anchor must read as absent");
        assert!(
            matches!(err, GraphError::MemoryAnchorNotFound(_)),
            "got {err:?}"
        );
    }
}
