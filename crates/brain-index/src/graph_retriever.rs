//! Graph retriever trait + value types.
//!
//! The production impl (`BrainGraphRetriever`) lives in
//! `brain-ops::ops::graph_retriever` for the same reason as
//! `SemanticRetriever`: it needs `brain-metadata` (which
//! transitively pulls Linux-only `glommio`), and we keep
//! `brain-index` native-buildable on macOS.

use brain_core::{EntityId, MemoryId, NodeRef, RelationTypeId};

/// Default top-k.
pub const DEFAULT_TOP_K: usize = 64;

/// Default per-hop depth.
pub const DEFAULT_DEPTH: u8 = 3;

/// Hard cap on traversal depth.
pub const MAX_DEPTH_HARD_CAP: u8 = 5;

/// Default per-node child cap.
pub const DEFAULT_MAX_BRANCHING: u32 = 200;

/// The graph-retrieval trait. Object-safe; consumers hold an
/// `Arc<dyn GraphRetriever>`.
pub trait GraphRetriever: Send + Sync {
    fn retrieve(
        &self,
        query: &GraphQuery,
        config: &GraphRetrieverConfig,
    ) -> Result<Vec<crate::RankedItem>, GraphError>;
}

/// Dual-mode anchor for graph traversal.
///
/// The graph retriever walks two different physical tables
/// depending on which node it's anchored at:
///
/// - [`GraphAnchor::Entity`] — the typed graph
///   (relations, predicates). Requires a declared schema for
///   useful results; on schemaless deployments this anchor will
///   simply find no entities.
/// - [`GraphAnchor::Memory`] — the substrate memory graph
///   (edges_out / edges_in). Works on every deployment; lights
///   up the retrieval path's graph contribution even without a
///   schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphAnchor {
    Memory(MemoryId),
    Entity(EntityId),
}

impl From<GraphAnchor> for NodeRef {
    fn from(a: GraphAnchor) -> Self {
        match a {
            GraphAnchor::Memory(m) => NodeRef::Memory(m),
            GraphAnchor::Entity(e) => NodeRef::Entity(e),
        }
    }
}

/// Per-query traversal spec.
#[derive(Debug, Clone)]
pub enum GraphQuery {
    /// BFS from `anchor` outward up to `depth`. Anchor may be
    /// either a memory or an entity.
    Star {
        anchor: GraphAnchor,
        depth: u8,
        direction: Direction,
        relation_types: Option<Vec<RelationTypeId>>,
        include_statements: bool,
    },
    /// Find paths from `from` to `to` up to `max_depth`.
    Path {
        from: EntityId,
        to: EntityId,
        max_depth: u8,
    },
    /// Closed k-hop neighbourhood of `anchor`.
    Subgraph { anchor: GraphAnchor, depth: u8 },
}

impl GraphQuery {
    /// Effective depth — accessor used by the planner cost
    /// estimate and the hard-cap check.
    #[must_use]
    pub fn depth(&self) -> u8 {
        match self {
            Self::Star { depth, .. } | Self::Subgraph { depth, .. } => *depth,
            Self::Path { max_depth, .. } => *max_depth,
        }
    }

    /// Anchor (or `from` for `Path`) — used by the router to
    /// resolve `merged_into` redirects on entity anchors. `Path`
    /// is entity-only and wraps its `from` as
    /// `GraphAnchor::Entity`.
    #[must_use]
    pub fn anchor(&self) -> GraphAnchor {
        match self {
            Self::Star { anchor, .. } | Self::Subgraph { anchor, .. } => *anchor,
            Self::Path { from, .. } => GraphAnchor::Entity(*from),
        }
    }
}

/// Direction of relation traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// Follow `from_entity → to_entity` edges only.
    Outgoing,
    /// Follow `to_entity → from_entity` edges only.
    Incoming,
    /// Both directions (symmetric edges + heterogeneous).
    Both,
}

/// Search config.
#[derive(Debug, Clone)]
pub struct GraphRetrieverConfig {
    pub top_k: usize,
    pub max_depth: u8,
    pub max_branching: u32,
    /// The caller's request deadline: the walk stops expanding at it and
    /// ranks what it has. With none, the walk is bounded by its visit budget
    /// alone.
    pub deadline: Option<std::time::Instant>,
    /// The caller's owning namespace (tenant) — the outer half of the
    /// `(namespace, space)` scope. The graph walk reads scoped secondary
    /// indexes (statement-by-subject, relation directional), so the
    /// scope is threaded into every such read; a walk anchored in one
    /// tenant can never traverse into another's typed-graph rows.
    ///
    /// It also **chooses the store the walk reads**: a namespace's rows live
    /// in that namespace's own database, so a walk that cannot name its
    /// namespace has no file to open and is refused rather than served from
    /// the shard store, which holds no tenant row.
    ///
    /// Carried as raw bytes (not `brain_metadata::RowScope`) so
    /// `brain-index` keeps its lean dependency set — `brain-metadata`
    /// is not a dependency here, and the consumer (`brain-ops`) rebuilds
    /// the `RowScope` from these fields at the read boundary.
    ///
    /// [`GraphRetrieverConfig::UNSCOPED`] means no namespace was supplied and
    /// is refused; it is the `Default`, so a config assembled without naming
    /// a caller cannot be mistaken for one scoped to the system namespace.
    /// Read it through [`GraphRetrieverConfig::scope`], never directly.
    pub caller_namespace: u32,
    /// The caller's owning space (app) — the inner half of the scope.
    ///
    /// Has no absent value and needs none: a read that names no space is
    /// expressed by `namespace_wide`, not by an empty space.
    pub caller_space_bytes: [u8; 16],
    /// Read-scope width. `false` (the default) pins the walk to the
    /// caller's single `(namespace, space)`. `true` widens the *space*
    /// half only — the walk admits every space the caller owns within
    /// its own namespace (namespace-wide RECALL). The namespace wall is
    /// **never** relaxed: even namespace-wide, a walk can only ever reach
    /// the caller's own tenant. Carried as a plain `bool` (not
    /// `brain_metadata::ScopeMode`) so `brain-index` keeps its lean
    /// dependency set; `brain-ops` maps it to `ScopeMode` at the read
    /// boundary.
    pub namespace_wide: bool,
    /// Sessions the walk admits. Empty admits every session. Non-empty narrows
    /// the walk to the listed sessions: a memory, a typed relation and a
    /// statement whose session is absent from the list is neither emitted nor
    /// traversed, so a request scoped to one conversation receives a typed
    /// graph built only from that conversation's evidence.
    ///
    /// `SessionId::NONE` (`0`) is an ordinary member — listing it selects
    /// exactly the rows carrying no session. It never means "every session".
    ///
    /// Entity rows carry no per-session identity (the same person appears
    /// across many sessions), so an entity is admitted by the memory that
    /// mentions it or the relation that links it, each gated here. The walk's
    /// anchor is the caller's own declared starting point and is admitted
    /// whatever its session; it is never emitted.
    ///
    /// A narrowing *inside* the `(namespace, space)` scope above, never a
    /// replacement for it: the tenant wall applies first and unconditionally.
    pub session_ids: Vec<u64>,
}

/// The caller's `(namespace, space)` scope, proved present.
///
/// The only way to obtain one is [`GraphRetrieverConfig::scope`], which
/// refuses an unsupplied namespace — so a retriever that takes its store and
/// its row filter from this value cannot be written against a namespace
/// nobody named. Fields are private for that reason: reading
/// `config.caller_namespace` to open a store is the mistake this type exists
/// to prevent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphScope {
    namespace: u32,
    space_bytes: [u8; 16],
}

impl GraphScope {
    /// The namespace whose store holds the rows this walk may read.
    #[must_use]
    pub fn namespace(self) -> u32 {
        self.namespace
    }

    /// The space half of the row-level scope check.
    #[must_use]
    pub fn space_bytes(self) -> [u8; 16] {
        self.space_bytes
    }
}

impl GraphRetrieverConfig {
    /// No namespace supplied. Reserved: namespaces are interned from `1`
    /// upward and `0` is the system namespace, so this value is never a
    /// tenant.
    ///
    /// It exists because the previous `Default` named the *system* namespace,
    /// which is a real namespace with a real store — so a caller that forgot
    /// to supply its scope was served out of a store it had no claim to
    /// instead of being told it had named no tenant.
    pub const UNSCOPED: u32 = u32::MAX;

    /// The caller's scope, or a refusal naming why there is none.
    ///
    /// Supplying it is the caller's job and cannot be inferred: an
    /// `EntityId` is a bare UUIDv7 and a `GraphQuery::Path`'s endpoints carry
    /// no namespace, so there is nothing in a query to recover a namespace
    /// from. Scanning the shard's stores for an id that matches would be a
    /// cross-tenant read with a by-id disguise.
    pub fn scope(&self) -> Result<GraphScope, GraphError> {
        if self.caller_namespace == Self::UNSCOPED {
            return Err(GraphError::ScopeMissing);
        }
        Ok(GraphScope {
            namespace: self.caller_namespace,
            space_bytes: self.caller_space_bytes,
        })
    }

    /// Whether the walk's session narrowing admits `session`. An empty
    /// narrowing admits every session; a non-empty one admits exactly its
    /// listed members, `SessionId::NONE` (`0`) among them.
    #[must_use]
    pub fn admits_session(&self, session: u64) -> bool {
        self.session_ids.is_empty() || self.session_ids.contains(&session)
    }

    /// A config scoped to one `(namespace, space)`, every other knob at its
    /// default. The shortest correct way to build one.
    #[must_use]
    pub fn for_scope(namespace: u32, space_bytes: [u8; 16]) -> Self {
        Self {
            caller_namespace: namespace,
            caller_space_bytes: space_bytes,
            ..Self::default()
        }
    }
}

impl Default for GraphRetrieverConfig {
    fn default() -> Self {
        Self {
            top_k: DEFAULT_TOP_K,
            max_depth: DEFAULT_DEPTH,
            max_branching: DEFAULT_MAX_BRANCHING,
            deadline: None,
            caller_namespace: Self::UNSCOPED,
            caller_space_bytes: [0u8; 16],
            namespace_wide: false,
            session_ids: Vec::new(),
        }
    }
}

/// Error taxonomy.
#[derive(Debug, thiserror::Error)]
pub enum GraphError {
    #[error("anchor entity not found: {0:?}")]
    AnchorNotFound(EntityId),
    /// Memory-anchored graph walk was asked to start from a
    /// `MemoryId` that doesn't exist (or has been tombstoned).
    /// Distinct from `AnchorNotFound` so callers — particularly
    /// the auto router that materialises anchors from semantic
    /// top-K — can tell entity vs memory misses apart.
    #[error("anchor memory not found: {0:?}")]
    MemoryAnchorNotFound(MemoryId),
    #[error("max depth {got} exceeds hard cap {MAX_DEPTH_HARD_CAP}")]
    MaxDepthExceeded { got: u8 },
    /// The config named no caller namespace, so there is no store to open.
    /// Distinct from every anchor and index failure because the fault is in
    /// the caller's own wiring, not in the graph: nothing was read, and
    /// nothing can be until a namespace is supplied.
    #[error(
        "graph retrieval carries no caller namespace: a namespace's rows live in that \
         namespace's own store and an entity id carries no namespace, so the store cannot \
         be chosen"
    )]
    ScopeMissing,
    #[error("index unavailable: {0}")]
    IndexUnavailable(String),
    #[error("query timed out after {0} ms")]
    Timeout(u32),
    #[error("internal: {0}")]
    Internal(String),
}

/// Proximity score: `1 / (hop_distance + 1)`.
#[must_use]
pub fn proximity_score(hop_distance: u8) -> f32 {
    1.0 / (f32::from(hop_distance) + 1.0)
}

/// Validate depth caps. Returns early
/// `MaxDepthExceeded` for any of the three modes.
pub fn validate_depth(query: &GraphQuery, config: &GraphRetrieverConfig) -> Result<(), GraphError> {
    if query.depth() > MAX_DEPTH_HARD_CAP {
        return Err(GraphError::MaxDepthExceeded { got: query.depth() });
    }
    if config.max_depth > MAX_DEPTH_HARD_CAP {
        return Err(GraphError::MaxDepthExceeded {
            got: config.max_depth,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proximity_score_decays_with_distance() {
        assert!((proximity_score(0) - 1.0).abs() < 1e-6);
        assert!((proximity_score(1) - 0.5).abs() < 1e-6);
        assert!((proximity_score(2) - 1.0 / 3.0).abs() < 1e-6);
        assert!((proximity_score(4) - 0.2).abs() < 1e-6);
    }

    #[test]
    fn validate_rejects_depth_above_cap() {
        let q = GraphQuery::Star {
            anchor: GraphAnchor::Entity(EntityId::new()),
            depth: 6,
            direction: Direction::Outgoing,
            relation_types: None,
            include_statements: false,
        };
        let err = validate_depth(&q, &GraphRetrieverConfig::default()).expect_err("rejects");
        assert!(matches!(err, GraphError::MaxDepthExceeded { got: 6 }));
    }

    #[test]
    fn validate_accepts_at_cap() {
        let q = GraphQuery::Star {
            anchor: GraphAnchor::Entity(EntityId::new()),
            depth: 5,
            direction: Direction::Outgoing,
            relation_types: None,
            include_statements: false,
        };
        validate_depth(&q, &GraphRetrieverConfig::default()).expect("at-cap is ok");
    }

    #[test]
    fn anchor_accessor_returns_from_for_path() {
        let from = EntityId::new();
        let to = EntityId::new();
        let q = GraphQuery::Path {
            from,
            to,
            max_depth: 3,
        };
        assert_eq!(q.anchor(), GraphAnchor::Entity(from));
        assert_eq!(q.depth(), 3);
    }

    #[test]
    fn empty_narrowing_admits_every_session() {
        let config = GraphRetrieverConfig::default();
        assert!(config.admits_session(0));
        assert!(config.admits_session(1));
        assert!(config.admits_session(u64::MAX));
    }

    #[test]
    fn default_session_is_a_selectable_member() {
        let zero = GraphRetrieverConfig {
            session_ids: vec![0],
            ..GraphRetrieverConfig::default()
        };
        assert!(zero.admits_session(0));
        assert!(!zero.admits_session(7));

        let seven = GraphRetrieverConfig {
            session_ids: vec![7],
            ..GraphRetrieverConfig::default()
        };
        assert!(seven.admits_session(7));
        assert!(!seven.admits_session(0));
    }

    #[test]
    fn a_config_naming_no_caller_has_no_scope() {
        let err = GraphRetrieverConfig::default()
            .scope()
            .expect_err("an unnamed caller has no store to read");
        assert!(matches!(err, GraphError::ScopeMissing));
    }

    #[test]
    fn the_system_namespace_is_a_scope_not_an_absence() {
        let scope =
            GraphRetrieverConfig::for_scope(brain_core::NamespaceId::SYSTEM.raw(), [0u8; 16])
                .scope()
                .expect("the system namespace is a namespace");
        assert_eq!(scope.namespace(), brain_core::NamespaceId::SYSTEM.raw());
    }

    #[test]
    fn scope_carries_both_halves_verbatim() {
        let space = [7u8; 16];
        let scope = GraphRetrieverConfig::for_scope(4242, space)
            .scope()
            .expect("named");
        assert_eq!(scope.namespace(), 4242);
        assert_eq!(scope.space_bytes(), space);
    }

    #[test]
    fn the_reserved_unscoped_namespace_is_refused_even_when_named() {
        let err = GraphRetrieverConfig::for_scope(GraphRetrieverConfig::UNSCOPED, [0u8; 16])
            .scope()
            .expect_err("the reserved value is not a tenant");
        assert!(matches!(err, GraphError::ScopeMissing));
    }
}
