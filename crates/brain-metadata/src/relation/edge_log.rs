//! The edge log: every derived relation that entered an edge group, keyed by
//! the origin of the write it was derived from.
//!
//! An edge group is one relation type between one pair of entities: the
//! relations a new relation of that type and pair can fold into or requalify.
//! A group's stored rows are the fold of its logged relations in origin
//! order, each at its own derivation time. A relation whose origin sorts after
//! every logged relation of its group settles against the rows as they stand;
//! one that sorts before a logged relation re-folds the group, so the rows end
//! as they would have had the relations arrived in origin order.
//!
//! Only a type relating many to many is logged: a to-one type supersedes
//! across pairs, and its relations settle in arrival order. An operator or
//! authored write settles in arrival order and is not logged. A group holding
//! such a row, or a row of a logged relation that was since tombstoned, is no
//! longer a fold of its log, and a late relation there settles in arrival
//! order.

use brain_core::derivation_order::ClaimOrigin;
use brain_core::{canonical_pair, EntityId, RelationId, RelationTypeId};
use redb::{ReadableTable, TableDefinition, WriteTransaction};

use crate::relation::ops::RelationOpError;
use crate::tables::relation::RelationMetadata;
use crate::tables::scope::RowScope;

/// One key of [`EDGE_LOG_TABLE`]: scope, relation type, the group's pair,
/// the relation's origin in big-endian order, then its relation id.
pub type EdgeLogKey = (
    u32,
    [u8; 16],
    u32,
    [u8; 16],
    [u8; 16],
    [u8; ClaimOrigin::ENCODED_LEN],
    [u8; 16],
);

/// The edge log, ordered by group and then by origin.
#[allow(clippy::type_complexity)] // a redb composite-key tuple
pub const EDGE_LOG_TABLE: TableDefinition<'static, EdgeLogKey, EdgeLogEntry> =
    TableDefinition::new("relation_edge_log");

/// A relation as it entered its group, and where it stands in the group's
/// fold.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EdgeLogEntry {
    /// The relation's row as first written, before any fold changed it.
    pub entered: RelationMetadata,
    /// The derivation time the relation settles at.
    pub at_unix_nanos: u64,
    /// The relation it is a contribution to when the fold folded it; `None`
    /// when it is a row of its own.
    pub folded_into_bytes: Option<[u8; 16]>,
}

crate::impl_redb_rkyv_value!(EdgeLogEntry, "brain_metadata::EdgeLogEntry");

/// How a relation takes its place among the relations of its type and pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelationOrder {
    /// Settles against the relations as they stand and is not logged.
    Arrival { at_unix_nanos: u64 },
    /// A derived relation: settles in the order of the write it was derived
    /// from and enters the edge log.
    Origin {
        claim: ClaimOrigin,
        at_unix_nanos: u64,
    },
}

impl RelationOrder {
    /// The time the relation settles at.
    #[must_use]
    pub const fn at_unix_nanos(&self) -> u64 {
        match self {
            Self::Arrival { at_unix_nanos } | Self::Origin { at_unix_nanos, .. } => *at_unix_nanos,
        }
    }
}

/// One relation type between one pair of entities: the pair in canonical
/// order for a symmetric relation, as written otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdgeGroup {
    relation_type: RelationTypeId,
    from: EntityId,
    to: EntityId,
}

impl EdgeGroup {
    /// The group a relation of `relation_type` from `from` to `to` enters.
    #[must_use]
    pub fn of(
        relation_type: RelationTypeId,
        from: EntityId,
        to: EntityId,
        symmetric: bool,
    ) -> Self {
        let (from, to) = if symmetric {
            canonical_pair(from, to)
        } else {
            (from, to)
        };
        Self {
            relation_type,
            from,
            to,
        }
    }

    #[must_use]
    pub const fn relation_type(&self) -> RelationTypeId {
        self.relation_type
    }

    /// The group's pair.
    #[must_use]
    pub const fn pair(&self) -> (EntityId, EntityId) {
        (self.from, self.to)
    }

    fn bounds(&self, scope: RowScope) -> (EdgeLogKey, EdgeLogKey) {
        let (ns, sp, ty, from, to) = (
            scope.namespace_id,
            scope.space_id_bytes,
            self.relation_type.raw(),
            self.from.to_bytes(),
            self.to.to_bytes(),
        );
        (
            (ns, sp, ty, from, to, [0; 12], [0; 16]),
            (ns, sp, ty, from, to, [0xFF; 12], [0xFF; 16]),
        )
    }
}

/// One logged relation of a group, decoded.
#[derive(Debug, Clone, PartialEq)]
pub struct LoggedRelation {
    pub claim: ClaimOrigin,
    pub id: RelationId,
    pub entry: EdgeLogEntry,
}

impl LoggedRelation {
    #[must_use]
    pub fn folded_into(&self) -> Option<RelationId> {
        self.entry.folded_into_bytes.map(RelationId::from)
    }
}

/// Every key of one scope, for a space purge.
#[must_use]
pub fn edge_log_scope_bounds(scope: RowScope) -> (EdgeLogKey, EdgeLogKey) {
    let (ns, sp) = (scope.namespace_id, scope.space_id_bytes);
    (
        (ns, sp, 0, [0; 16], [0; 16], [0; 12], [0; 16]),
        (
            ns,
            sp,
            u32::MAX,
            [0xFF; 16],
            [0xFF; 16],
            [0xFF; 12],
            [0xFF; 16],
        ),
    )
}

/// Whether the group logs a relation derived from a write after `claim`'s. A
/// relation of the same write never re-folds the group: a write's relations
/// enter in their own order.
pub fn has_later_claim(
    wtxn: &WriteTransaction,
    scope: RowScope,
    group: EdgeGroup,
    claim: ClaimOrigin,
) -> Result<bool, RelationOpError> {
    let (lo, hi) = group.bounds(scope);
    let t = wtxn.open_table(EDGE_LOG_TABLE)?;
    let last = t.range(lo..=hi)?.next_back().transpose()?;
    Ok(last.is_some_and(|(key, _)| {
        ClaimOrigin::from_be_bytes(key.value().5)
            .is_some_and(|logged| logged.origin() > claim.origin())
    }))
}

/// The group's logged relations in origin order.
pub fn group_relations(
    wtxn: &WriteTransaction,
    scope: RowScope,
    group: EdgeGroup,
) -> Result<Vec<LoggedRelation>, RelationOpError> {
    let (lo, hi) = group.bounds(scope);
    let t = wtxn.open_table(EDGE_LOG_TABLE)?;
    let mut out = Vec::new();
    for row in t.range(lo..=hi)? {
        let (key, value) = row?;
        let key = key.value();
        let Some(claim) = ClaimOrigin::from_be_bytes(key.5) else {
            return Err(redb::StorageError::Corrupted("edge log origin is zero".into()).into());
        };
        out.push(LoggedRelation {
            claim,
            id: RelationId::from(key.6),
            entry: value.value(),
        });
    }
    Ok(out)
}

/// Write or rewrite one relation's log entry.
pub fn put(
    wtxn: &WriteTransaction,
    scope: RowScope,
    group: EdgeGroup,
    claim: ClaimOrigin,
    id: RelationId,
    entry: &EdgeLogEntry,
) -> Result<(), RelationOpError> {
    let (lo, _) = group.bounds(scope);
    let key: EdgeLogKey = (
        lo.0,
        lo.1,
        lo.2,
        lo.3,
        lo.4,
        claim.to_be_bytes(),
        id.to_bytes(),
    );
    wtxn.open_table(EDGE_LOG_TABLE)?.insert(&key, entry)?;
    Ok(())
}
