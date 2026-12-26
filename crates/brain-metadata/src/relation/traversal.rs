//! Relation graph traversal.
//!
//! Iterative BFS bounded by `max_depth` (cap 5) and `max_nodes`, the number
//! of entities reached besides the start, with visited-set cycle detection.
//! The wire `RELATION_TRAVERSE` opcode (`0x0156`) routes through this module.
//!
//! The outcome says whether a bound cut the walk: `max_nodes` reached while
//! another entity was still reachable, or one expansion reading its row cap.
//! Pure read path — no writes, no side effects.

use std::collections::HashSet;

use brain_core::nodes::assertion::{Modality, Polarity};
use brain_core::nodes::relation::OpenRelationLabel;
use brain_core::{EntityId, RelationId, RelationTypeId};

use super::filter::RelationFilter;
use super::ops::{
    relation_list_for_expansion, RelationListFilter, RelationOpError, DEFAULT_LIST_LIMIT,
};
use crate::tables::scope::RowScope;

// ---------------------------------------------------------------------------
// Caps + defaults.
// ---------------------------------------------------------------------------

/// Default max depth.
pub const DEFAULT_MAX_DEPTH: u8 = 3;
/// Hard cap on `max_depth`. Callers passing larger values get
/// clamped server-side.
pub const MAX_DEPTH: u8 = 5;
/// Default cap on entities reached.
pub const DEFAULT_MAX_NODES: u32 = 1_000;
/// Hard cap on `max_nodes`.
pub const MAX_NODES: u32 = 100_000;

// ---------------------------------------------------------------------------
// Direction + config.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraversalDirection {
    Outgoing,
    Incoming,
    Both,
}

/// Which qualified relations a walk follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QualifiedEdges {
    /// Affirmed actual or habitual relations, and affirmed planned or
    /// scheduled ones whose stated start has come by this instant
    /// ([`brain_core::Relation::is_walkable_at`]).
    ComeToPassBy(u64),
    /// Every relation, whatever its polarity and modality; each step
    /// reports its qualification.
    Every,
}

impl QualifiedEdges {
    /// Whether the walk follows a relation of this qualification and start.
    #[must_use]
    pub fn follows(self, polarity: Polarity, modality: Modality, valid_from: Option<u64>) -> bool {
        match self {
            Self::ComeToPassBy(at) => {
                brain_core::Relation::is_walkable_at(polarity, modality, valid_from, at)
            }
            Self::Every => true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TraversalConfig {
    pub max_depth: u8,
    /// Most entities the walk reaches besides the start.
    pub max_nodes: u32,
    pub current_only: bool,
    /// The edges the walk may follow.
    pub filter: RelationFilter,
    /// The qualified relations the walk may follow.
    pub qualified: QualifiedEdges,
}

impl Default for TraversalConfig {
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_MAX_DEPTH,
            max_nodes: DEFAULT_MAX_NODES,
            current_only: true,
            filter: RelationFilter::default(),
            qualified: QualifiedEdges::ComeToPassBy(0),
        }
    }
}

impl TraversalConfig {
    fn clamped_depth(&self) -> u8 {
        self.max_depth.clamp(1, MAX_DEPTH)
    }
    fn clamped_nodes(&self) -> usize {
        self.max_nodes.clamp(1, MAX_NODES) as usize
    }
}

// ---------------------------------------------------------------------------
// Paths.
// ---------------------------------------------------------------------------

/// How a step walked its edge relative to the edge's stored direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepDirection {
    /// From the stored source to the stored target.
    Forward,
    /// From the stored target back to the stored source.
    Reverse,
}

/// One walked edge. `from` is the entity the walk left and `to` the entity
/// it reached.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraversalStep {
    pub relation_id: RelationId,
    pub from: EntityId,
    pub to: EntityId,
    pub direction: StepDirection,
    pub relation_type: RelationTypeId,
    pub open_label: Option<OpenRelationLabel>,
    pub polarity: Polarity,
    pub modality: Modality,
    /// 1-indexed depth from `start`.
    pub depth: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraversalPath {
    pub steps: Vec<TraversalStep>,
}

impl TraversalPath {
    /// The entity the path ends at.
    #[must_use]
    pub fn end(&self) -> Option<EntityId> {
        self.steps.last().map(|step| step.to)
    }
}

/// The paths a walk found, one per entity reached, and whether a bound cut
/// the walk short.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraversalOutcome {
    pub paths: Vec<TraversalPath>,
    pub truncated: bool,
}

// ---------------------------------------------------------------------------
// Public entry-point.
// ---------------------------------------------------------------------------

/// BFS the relation graph starting at `start`. Empty `type_filter`
/// matches any relation type; `config.filter` further limits the edges.
pub fn traverse(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    start: EntityId,
    type_filter: &[RelationTypeId],
    direction: TraversalDirection,
    config: &TraversalConfig,
) -> Result<TraversalOutcome, RelationOpError> {
    let versions = crate::VersionRead::open(rtxn, scope, None)?;
    let max_depth = config.clamped_depth();
    let max_nodes = config.clamped_nodes();

    let mut visited: HashSet<EntityId> = HashSet::new();
    visited.insert(start);

    // (node, partial_path)
    let mut frontier: Vec<(EntityId, Vec<TraversalStep>)> = vec![(start, Vec::new())];
    let mut paths: Vec<TraversalPath> = Vec::new();
    let mut truncated = false;

    for current_depth in 1..=max_depth {
        if frontier.is_empty() {
            break;
        }
        let mut next_frontier: Vec<(EntityId, Vec<TraversalStep>)> = Vec::new();

        for (node, partial) in frontier {
            let expansion = expand(rtxn, &versions, node, type_filter, direction, config)?;
            truncated |= expansion.capped;

            for n in expansion.edges {
                if visited.contains(&n.other) {
                    continue;
                }
                // The budget is spent and another entity is reachable: the
                // walk was cut, and nothing past this point is read.
                if paths.len() == max_nodes {
                    return Ok(TraversalOutcome {
                        paths,
                        truncated: true,
                    });
                }
                visited.insert(n.other);

                let step = TraversalStep {
                    relation_id: n.relation_id,
                    from: node,
                    to: n.other,
                    direction: if n.directed_from == node {
                        StepDirection::Forward
                    } else {
                        StepDirection::Reverse
                    },
                    relation_type: n.relation_type,
                    open_label: n.open_label,
                    polarity: n.polarity,
                    modality: n.modality,
                    depth: current_depth,
                };
                let mut new_path = partial.clone();
                new_path.push(step);
                paths.push(TraversalPath {
                    steps: new_path.clone(),
                });
                next_frontier.push((n.other, new_path));
            }
        }

        frontier = next_frontier;
    }

    Ok(TraversalOutcome { paths, truncated })
}

// ---------------------------------------------------------------------------
// expand — single-hop neighbour enumeration.
// ---------------------------------------------------------------------------

/// A single edge discovered during expansion.
struct Edge {
    relation_id: RelationId,
    relation_type: RelationTypeId,
    open_label: Option<OpenRelationLabel>,
    polarity: Polarity,
    modality: Modality,
    /// The entity on the **other** side of this edge from the
    /// current node. Used for the visited-set check.
    other: EntityId,
    /// The stored source of the edge (canonicalised for symmetric).
    directed_from: EntityId,
}

/// One node's admitted edges, and whether a directional read omitted rows.
struct Expansion {
    edges: Vec<Edge>,
    capped: bool,
}

fn expand(
    rtxn: &redb::ReadTransaction,
    versions: &crate::VersionRead<'_>,
    node: EntityId,
    type_filter: &[RelationTypeId],
    direction: TraversalDirection,
    config: &TraversalConfig,
) -> Result<Expansion, RelationOpError> {
    let filter_set: HashSet<u32> = type_filter.iter().map(|t| t.raw()).collect::<HashSet<_>>();
    let want_type = |t: RelationTypeId| type_filter.is_empty() || filter_set.contains(&t.raw());

    let list_filter = RelationListFilter {
        relation_type: None,
        current_only: config.current_only,
        limit: DEFAULT_LIST_LIMIT,
    };

    // Symmetric relations are dual-indexed under both endpoints in both
    // directions, so one relation can surface twice; dedupe by
    // (relation_id, other).
    let mut out: Vec<Edge> = Vec::new();
    let mut capped = false;
    let mut seen: HashSet<(RelationId, EntityId)> = HashSet::new();

    let direction_outgoing = matches!(
        direction,
        TraversalDirection::Outgoing | TraversalDirection::Both
    );
    let direction_incoming = matches!(
        direction,
        TraversalDirection::Incoming | TraversalDirection::Both
    );

    for (include, outgoing) in [(direction_outgoing, true), (direction_incoming, false)] {
        if !include {
            continue;
        }
        let rows = relation_list_for_expansion(
            rtxn,
            versions,
            node,
            &list_filter,
            outgoing,
            want_type,
            (&config.filter, config.qualified),
        )?;
        capped |= rows.len() > DEFAULT_LIST_LIMIT;
        for r in rows.into_iter().take(DEFAULT_LIST_LIMIT) {
            let (anchor, opposite) = if outgoing {
                (r.from_entity, r.to_entity)
            } else {
                (r.to_entity, r.from_entity)
            };
            let other = if anchor == node {
                opposite
            } else if r.is_symmetric && opposite == node {
                anchor
            } else {
                continue;
            };
            if seen.insert((r.id, other)) {
                out.push(Edge {
                    relation_id: r.id,
                    relation_type: r.relation_type,
                    open_label: r.open_label,
                    polarity: r.polarity,
                    modality: r.modality,
                    other,
                    directed_from: r.from_entity,
                });
            }
        }
    }

    Ok(Expansion { edges: out, capped })
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::entity::ops::{entity_put_named, normalize_name};
    use crate::relation::ops::relation_create;
    use crate::relation::types::relation_type_intern;
    use crate::tables::relation::RelationAttribution;
    use brain_core::{Cardinality, ExtractorId};
    use brain_core::{Entity, EntityType, Relation};
    fn test_scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    #[test]
    fn scoped_lists_and_history_share_the_visibility_predicate() {
        use crate::relation::ops::{relation_list_from_page, relation_tombstone};
        use crate::tables::relation::{RelationVersion, RELATION_METADATA_TABLE};
        use crate::{HistoryRetention, HistorySnapshot, RecordStamp, RowVisibility, VersionWriter};
        use brain_core::nodes::relation::ValidityFilter;
        use brain_core::MemoryId;
        use redb::ReadableTable;

        let (_dir, mut db) = open_db();
        let scope = test_scope();
        let from = make_entity(&mut db, "source");
        let to = make_entity(&mut db, "target");
        let kind = intern_type(&mut db, "connects", Cardinality::ManyToMany, false);
        let id = link(&mut db, kind, from, to, false);
        let publish = |write: &redb::WriteTransaction, at| {
            let row = write
                .open_table(RELATION_METADATA_TABLE)
                .unwrap()
                .get(id.to_bytes())
                .unwrap()
                .unwrap()
                .value();
            let mut writer = VersionWriter::open(write, scope).unwrap();
            RelationVersion::publish(&mut writer, RecordStamp::new(at, at, 0), id, row).unwrap();
        };
        let write = db.write_txn().unwrap();
        crate::space_history::initialize_history(&write).unwrap();
        publish(&write, 10);
        write.commit().unwrap();

        let filter = RelationListFilter {
            relation_type: Some(kind),
            current_only: true,
            limit: 1,
        };
        let config = TraversalConfig {
            current_only: true,
            qualified: QualifiedEdges::Every,
            ..TraversalConfig::default()
        };
        let read = db.read_txn().unwrap();
        assert_eq!(
            relation_list_from_page(&read, scope, from, &filter, false, None, 1)
                .unwrap()
                .rows[0]
                .id,
            id
        );
        assert_eq!(
            traverse(
                &read,
                scope,
                from,
                &[kind],
                TraversalDirection::Outgoing,
                &config
            )
            .unwrap()
            .paths[0]
                .end(),
            Some(to)
        );
        drop(read);

        let write = db.write_txn().unwrap();
        relation_tombstone(&write, id, 20).unwrap();
        publish(&write, 20);
        write.commit().unwrap();

        let read = db.read_txn().unwrap();
        let history = HistorySnapshot::open(&read, HistoryRetention::default(), 20).unwrap();
        let anchor = MemoryId::pack(scope.namespace_id, 1, 1);
        for (at, visible) in [(9, false), (10, true), (19, true), (20, false)] {
            let versions = history.versions_at(scope, anchor, at).unwrap();
            assert_eq!(
                versions
                    .read_relation(id, RowVisibility::Current, ValidityFilter::Any)
                    .unwrap()
                    .is_some(),
                visible
            );
        }
        assert!(history
            .versions_at(scope, anchor, 20)
            .unwrap()
            .read_relation(id, RowVisibility::Retained, ValidityFilter::Any)
            .unwrap()
            .unwrap()
            .is_tombstoned());
        assert!(
            relation_list_from_page(&read, scope, from, &filter, false, None, 1)
                .unwrap()
                .rows
                .is_empty()
        );
        assert!(traverse(
            &read,
            scope,
            from,
            &[kind],
            TraversalDirection::Outgoing,
            &config
        )
        .unwrap()
        .paths
        .is_empty());
        let foreign = RowScope::from_bytes(scope.namespace_id, [0xBC; 16]);
        assert!(
            relation_list_from_page(&read, foreign, from, &filter, false, None, 1)
                .unwrap()
                .rows
                .is_empty()
        );
    }

    fn open_db() -> (tempfile::TempDir, crate::MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("md.redb")).unwrap();
        let txn = db.write_txn().unwrap();
        crate::test_support::fixture_entity_type(&txn, test_scope().namespace_id, "Person");
        txn.commit().unwrap();
        (dir, db)
    }

    fn make_entity(db: &mut crate::MetadataDb, name: &str) -> EntityId {
        let id = EntityId::new();
        let n = normalize_name(name);
        let e = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.into(),
            n,
            1_700_000_000_000_000_000,
        );
        let wtxn = db.write_txn().unwrap();
        entity_put_named(
            &wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            test_scope(),
            &e,
            Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn intern_type(
        db: &mut crate::MetadataDb,
        name: &str,
        cardinality: Cardinality,
        symmetric: bool,
    ) -> RelationTypeId {
        let wtxn = db.write_txn().unwrap();
        let id = relation_type_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            None,
            None,
            cardinality,
            symmetric,
            1,
            "",
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn link(
        db: &mut crate::MetadataDb,
        t: RelationTypeId,
        from: EntityId,
        to: EntityId,
        symmetric: bool,
    ) -> RelationId {
        let r = Relation::new_root(
            RelationId::new(),
            t,
            from,
            to,
            0.9,
            vec![],
            ExtractorId::from(0),
            1_700_000_000_000_000_000,
            symmetric,
        );
        let wtxn = db.write_txn().unwrap();
        let id = relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn link_plan(
        db: &mut crate::MetadataDb,
        t: RelationTypeId,
        (from, to): (EntityId, EntityId),
        modality: Modality,
        starts: Option<u64>,
    ) -> RelationId {
        let mut r = Relation::new_root(
            RelationId::new(),
            t,
            from,
            to,
            0.9,
            vec![],
            ExtractorId::from(0),
            1_700_000_000_000_000_000,
            false,
        );
        r.modality = modality;
        r.valid_from_unix_nanos = starts;
        let wtxn = db.write_txn().unwrap();
        let id = relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn walk_from(
        db: &crate::MetadataDb,
        start: EntityId,
        qualified: QualifiedEdges,
    ) -> Vec<(EntityId, Modality)> {
        let rtxn = db.read_txn().unwrap();
        let config = TraversalConfig {
            qualified,
            ..TraversalConfig::default()
        };
        traverse(
            &rtxn,
            test_scope(),
            start,
            &[],
            TraversalDirection::Outgoing,
            &config,
        )
        .unwrap()
        .paths
        .iter()
        .map(|path| {
            let step = path.steps.last().unwrap();
            (step.to, step.modality)
        })
        .collect()
    }

    #[test]
    fn a_plan_is_walked_once_its_start_has_come_and_only_on_request_before() {
        // Team standup moving rooms, a clinic referral, a shipment's next port.
        let cases = [
            ("team standup", "fourth-floor room", Modality::Scheduled),
            ("Ravi Kumar", "cardiology clinic", Modality::Planned),
            ("container MSCU-7", "Port of Rotterdam", Modality::Scheduled),
        ];
        let starts = 1_800_000_000_000_000_000_u64;
        for (index, (from, to, modality)) in cases.into_iter().enumerate() {
            let (_dir, mut db) = open_db();
            let from = make_entity(&mut db, from);
            let to = make_entity(&mut db, to);
            let undated = make_entity(&mut db, &format!("undated-{index}"));
            let t = intern_type(
                &mut db,
                &format!("plan_{index}"),
                Cardinality::ManyToMany,
                false,
            );
            link_plan(&mut db, t, (from, to), modality, Some(starts));
            link_plan(&mut db, t, (from, undated), modality, None);

            // Before its start the plan is not walked by default.
            assert!(walk_from(&db, from, QualifiedEdges::ComeToPassBy(starts - 1)).is_empty());
            // Once its start has come it is walked, reported with its modality.
            assert_eq!(
                walk_from(&db, from, QualifiedEdges::ComeToPassBy(starts)),
                vec![(to, modality)]
            );
            // Asked for, every plan is walked, dated or not, before its start.
            let mut every = walk_from(&db, from, QualifiedEdges::Every);
            every.sort_by_key(|(id, _)| id.to_bytes());
            let mut want = vec![(to, modality), (undated, modality)];
            want.sort_by_key(|(id, _)| id.to_bytes());
            assert_eq!(every, want);
        }
    }

    // ----- One hop -----

    #[test]
    fn one_hop_outgoing() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "a-1h");
        let b = make_entity(&mut db, "b-1h");
        let t = intern_type(&mut db, "knows_1h", Cardinality::ManyToMany, false);
        link(&mut db, t, a, b, false);

        let rtxn = db.read_txn().unwrap();
        let paths = traverse(
            &rtxn,
            test_scope(),
            a,
            &[],
            TraversalDirection::Outgoing,
            &TraversalConfig::default(),
        )
        .unwrap()
        .paths;
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].steps.len(), 1);
        assert_eq!(paths[0].steps[0].to, b);
        assert_eq!(paths[0].steps[0].depth, 1);
    }

    #[test]
    fn one_hop_incoming() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "a-in");
        let b = make_entity(&mut db, "b-in");
        let t = intern_type(&mut db, "knows_in", Cardinality::ManyToMany, false);
        link(&mut db, t, a, b, false);

        let rtxn = db.read_txn().unwrap();
        let paths = traverse(
            &rtxn,
            test_scope(),
            b,
            &[],
            TraversalDirection::Incoming,
            &TraversalConfig::default(),
        )
        .unwrap()
        .paths;
        assert_eq!(paths.len(), 1);
        // Walk order: the walk left `b` and reached `a` against the stored edge.
        assert_eq!(paths[0].steps[0].from, b);
        assert_eq!(paths[0].steps[0].to, a);
        assert_eq!(paths[0].steps[0].direction, StepDirection::Reverse);
    }

    // ----- Two and three hops -----

    #[test]
    fn outgoing_traversal_returns_paths_at_each_depth_up_to_two_hops() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "a-2h");
        let b = make_entity(&mut db, "b-2h");
        let c = make_entity(&mut db, "c-2h");
        let t = intern_type(&mut db, "knows_2h", Cardinality::ManyToMany, false);
        link(&mut db, t, a, b, false);
        link(&mut db, t, b, c, false);

        let rtxn = db.read_txn().unwrap();
        let paths = traverse(
            &rtxn,
            test_scope(),
            a,
            &[],
            TraversalDirection::Outgoing,
            &TraversalConfig::default(),
        )
        .unwrap()
        .paths;
        // Expect two paths: depth 1 (A→B) and depth 2 (A→B→C).
        assert_eq!(paths.len(), 2);
        let d1 = paths.iter().find(|p| p.steps.len() == 1).unwrap();
        let d2 = paths.iter().find(|p| p.steps.len() == 2).unwrap();
        assert_eq!(d1.steps[0].to, b);
        assert_eq!(d2.steps[1].to, c);
    }

    #[test]
    fn depth_cap_clamps() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "a-cap");
        let b = make_entity(&mut db, "b-cap");
        let t = intern_type(&mut db, "knows_cap", Cardinality::ManyToMany, false);
        link(&mut db, t, a, b, false);

        let rtxn = db.read_txn().unwrap();
        let config = TraversalConfig {
            max_depth: 99,
            max_nodes: 1000,
            current_only: true,
            ..TraversalConfig::default()
        };
        // Should not panic; depth clamped to MAX_DEPTH.
        let paths = traverse(
            &rtxn,
            test_scope(),
            a,
            &[],
            TraversalDirection::Outgoing,
            &config,
        )
        .unwrap()
        .paths;
        assert_eq!(paths.len(), 1);
    }

    // ----- Cycle and self-loop -----

    #[test]
    fn cycle_short_circuits() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "a-cyc");
        let b = make_entity(&mut db, "b-cyc");
        let t = intern_type(&mut db, "knows_cyc", Cardinality::ManyToMany, false);
        link(&mut db, t, a, b, false);
        link(&mut db, t, b, a, false);

        let rtxn = db.read_txn().unwrap();
        let paths = traverse(
            &rtxn,
            test_scope(),
            a,
            &[],
            TraversalDirection::Outgoing,
            &TraversalConfig::default(),
        )
        .unwrap()
        .paths;
        // Visit B at depth 1; B's outgoing → A is suppressed by the
        // visited set. Single path of length 1.
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].steps[0].to, b);
    }

    #[test]
    fn self_loop_visits_once() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "a-self");
        let t = intern_type(&mut db, "knows_self_tr", Cardinality::ManyToMany, false);
        link(&mut db, t, a, a, false);

        let rtxn = db.read_txn().unwrap();
        let paths = traverse(
            &rtxn,
            test_scope(),
            a,
            &[],
            TraversalDirection::Outgoing,
            &TraversalConfig::default(),
        )
        .unwrap()
        .paths;
        // start (a) is pre-inserted in visited; the self-loop's
        // "other" is also a, which is already visited → suppressed.
        // Zero paths.
        assert_eq!(paths.len(), 0);
    }

    // ----- Symmetric -----

    #[test]
    fn symmetric_reachable_from_either_side() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "a-sym-tr");
        let b = make_entity(&mut db, "b-sym-tr");
        let t = intern_type(&mut db, "collaborated_with", Cardinality::ManyToMany, true);
        link(&mut db, t, a, b, true);

        let rtxn = db.read_txn().unwrap();
        let from_a = traverse(
            &rtxn,
            test_scope(),
            a,
            &[],
            TraversalDirection::Outgoing,
            &TraversalConfig::default(),
        )
        .unwrap()
        .paths;
        let from_b = traverse(
            &rtxn,
            test_scope(),
            b,
            &[],
            TraversalDirection::Outgoing,
            &TraversalConfig::default(),
        )
        .unwrap()
        .paths;
        assert_eq!(from_a.len(), 1);
        assert_eq!(from_b.len(), 1);
        assert_eq!(from_a[0].steps[0].depth, 1);
    }

    // ----- Type filter -----

    #[test]
    fn traversal_type_filter_follows_only_requested_relation_type() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "a-tf");
        let b = make_entity(&mut db, "b-tf");
        let c = make_entity(&mut db, "c-tf");
        let knows = intern_type(&mut db, "knows_tf", Cardinality::ManyToMany, false);
        let other = intern_type(&mut db, "other_tf", Cardinality::ManyToMany, false);
        link(&mut db, knows, a, b, false);
        link(&mut db, other, a, c, false);

        let rtxn = db.read_txn().unwrap();
        let paths = traverse(
            &rtxn,
            test_scope(),
            a,
            &[knows],
            TraversalDirection::Outgoing,
            &TraversalConfig::default(),
        )
        .unwrap()
        .paths;
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].steps[0].to, b);
        assert_eq!(paths[0].steps[0].relation_type, knows);
    }

    // ----- current_only -----

    #[test]
    fn current_only_excludes_tombstoned() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "a-co");
        let b = make_entity(&mut db, "b-co");
        let t = intern_type(&mut db, "knows_co", Cardinality::ManyToMany, false);
        let rel_id = link(&mut db, t, a, b, false);

        // Tombstone.
        let wtxn = db.write_txn().unwrap();
        crate::relation::ops::relation_tombstone(&wtxn, rel_id, 1).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let cfg = TraversalConfig {
            max_depth: DEFAULT_MAX_DEPTH,
            max_nodes: 1000,
            current_only: true,
            ..TraversalConfig::default()
        };
        let paths = traverse(
            &rtxn,
            test_scope(),
            a,
            &[],
            TraversalDirection::Outgoing,
            &cfg,
        )
        .unwrap()
        .paths;
        assert!(paths.is_empty(), "tombstoned edge excluded");
    }

    // ----- Direction filter -----

    #[test]
    fn direction_outgoing_excludes_incoming() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "a-dir");
        let b = make_entity(&mut db, "b-dir");
        let c = make_entity(&mut db, "c-dir");
        let t = intern_type(&mut db, "knows_dir", Cardinality::ManyToMany, false);
        link(&mut db, t, a, b, false); // outgoing from a
        link(&mut db, t, c, a, false); // incoming to a

        let rtxn = db.read_txn().unwrap();
        let out = traverse(
            &rtxn,
            test_scope(),
            a,
            &[],
            TraversalDirection::Outgoing,
            &TraversalConfig::default(),
        )
        .unwrap()
        .paths;
        let inc = traverse(
            &rtxn,
            test_scope(),
            a,
            &[],
            TraversalDirection::Incoming,
            &TraversalConfig::default(),
        )
        .unwrap()
        .paths;
        let both = traverse(
            &rtxn,
            test_scope(),
            a,
            &[],
            TraversalDirection::Both,
            &TraversalConfig::default(),
        )
        .unwrap()
        .paths;
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].steps[0].to, b);
        assert_eq!(inc.len(), 1);
        assert_eq!(inc[0].steps[0].from, a);
        assert_eq!(inc[0].steps[0].to, c);
        assert_eq!(inc[0].steps[0].direction, StepDirection::Reverse);
        assert_eq!(out[0].steps[0].direction, StepDirection::Forward);
        assert_eq!(both.len(), 2);
    }

    // ----- Bounds and filters -----

    /// A hub with `n` outgoing edges of one type to fresh entities.
    fn hub(db: &mut crate::MetadataDb, n: usize) -> (EntityId, RelationTypeId) {
        let a = make_entity(db, "hub");
        let t = intern_type(db, "links_hub", Cardinality::ManyToMany, false);
        for i in 0..n {
            let b = make_entity(db, &format!("spoke-{i}"));
            link(db, t, a, b, false);
        }
        (a, t)
    }

    #[test]
    fn a_walk_cut_by_its_node_budget_reports_truncation() {
        let (_dir, mut db) = open_db();
        let (a, _) = hub(&mut db, 3);
        let rtxn = db.read_txn().unwrap();
        let config = |max_nodes| TraversalConfig {
            max_nodes,
            ..TraversalConfig::default()
        };
        let cut = traverse(
            &rtxn,
            test_scope(),
            a,
            &[],
            TraversalDirection::Outgoing,
            &config(2),
        )
        .unwrap();
        assert_eq!(cut.paths.len(), 2);
        assert!(
            cut.truncated,
            "a third entity was reachable past the budget"
        );

        let exact = traverse(
            &rtxn,
            test_scope(),
            a,
            &[],
            TraversalDirection::Outgoing,
            &config(3),
        )
        .unwrap();
        assert_eq!(exact.paths.len(), 3);
        assert!(!exact.truncated, "the budget fits every reachable entity");
    }

    #[test]
    fn a_label_or_validity_filter_limits_the_edges_walked() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "lab-a");
        let b = make_entity(&mut db, "lab-b");
        let c = make_entity(&mut db, "lab-c");
        let t = intern_type(&mut db, "related_lab", Cardinality::ManyToMany, false);
        let labelled = |text: &str, from: Option<u64>, to: Option<u64>, end| {
            let mut r = Relation::new_root(
                RelationId::new(),
                t,
                a,
                end,
                0.9,
                vec![],
                ExtractorId::from(0),
                1_700_000_000_000_000_000,
                false,
            );
            r.open_label = Some(
                brain_core::nodes::relation::OpenRelationLabel::new(text.into(), "sense".into())
                    .unwrap(),
            );
            r.valid_from_unix_nanos = from;
            r.valid_to_unix_nanos = to;
            r
        };
        for r in [
            labelled("split from", None, Some(100), b),
            labelled("ships to", Some(100), None, c),
        ] {
            let wtxn = db.write_txn().unwrap();
            relation_create(
                &wtxn,
                test_scope(),
                &RelationAttribution::Unattributed,
                brain_core::SessionId::NONE,
                &r,
                0,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = db.read_txn().unwrap();
        let walk = |filter| {
            let config = TraversalConfig {
                filter,
                ..TraversalConfig::default()
            };
            traverse(
                &rtxn,
                test_scope(),
                a,
                &[],
                TraversalDirection::Outgoing,
                &config,
            )
            .unwrap()
            .paths
            .iter()
            .filter_map(TraversalPath::end)
            .collect::<Vec<_>>()
        };
        use brain_core::nodes::relation::ValidityFilter;
        assert_eq!(
            walk(RelationFilter::new(ValidityFilter::Any, &["Ships To"])),
            vec![c]
        );
        assert_eq!(
            walk(RelationFilter::new::<&str>(ValidityFilter::AsOf(50), &[])),
            vec![b]
        );
        assert_eq!(
            walk(RelationFilter::new::<&str>(ValidityFilter::AsOf(150), &[])),
            vec![c]
        );
    }

    // -----------------------------------------------------------------
    // Entity fixtures.
    //
    // An entity is created BY a mention: the identity row carries only
    // the name tag, and the spelling is sealed under the writing
    // subject's data key. A fixture needs a key source and a
    // contributing subject even when all it wants is for an entity to
    // exist.
}
