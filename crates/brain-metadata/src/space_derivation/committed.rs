//! The graph objects one derivation committed, in commit order, as the
//! space's live subscribers are told of them.
//!
//! - An entity the derivation created is `EntityCreated`; an entity it only
//!   mentioned was created by an earlier write and is not repeated.
//! - A statement that became its own row is `StatementCreated`, or
//!   `StatementSuperseded` once per claim it displaced. A statement folded
//!   into a claim already on record is evidence, not a new object.
//! - A relation that became its own row is `RelationCreated`, or
//!   `RelationSuperseded` when it replaced a relation. A relation folded into
//!   one already on record is not a new object.
//! - A claim a re-derivation withdrew and retired is `StatementRetracted`.

use brain_core::nodes::Polarity;
use brain_core::{EntityId, EntityTypeId, MemoryId, RelationId, StatementId, StatementKind};

/// One graph object a derivation committed.
#[derive(Clone, Debug, PartialEq)]
pub enum CommittedObject {
    EntityCreated {
        id: EntityId,
        entity_type: EntityTypeId,
        name: String,
    },
    StatementCreated {
        id: StatementId,
        kind: StatementKind,
        subject: EntityId,
        predicate: String,
        confidence: f32,
        polarity: Polarity,
    },
    StatementSuperseded {
        old: StatementId,
        new: StatementId,
        chain_root: StatementId,
    },
    StatementRetracted {
        id: StatementId,
    },
    RelationCreated {
        id: RelationId,
        relation_type: String,
        from: EntityId,
        to: EntityId,
    },
    RelationSuperseded {
        old: RelationId,
        new: RelationId,
    },
}

/// The objects one applied derivation committed for its source memory.
/// Empty for a derivation that was stale, repeated or not applied.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CommittedObjects {
    source: Option<MemoryId>,
    committed_at_unix_nanos: u64,
    objects: Vec<CommittedObject>,
}

impl CommittedObjects {
    /// The objects `objects`, committed at `committed_at_unix_nanos` for the
    /// memory `source` (`None` for a derivation a request authored).
    #[must_use]
    pub fn new(
        source: Option<MemoryId>,
        committed_at_unix_nanos: u64,
        objects: Vec<CommittedObject>,
    ) -> Self {
        Self {
            source,
            committed_at_unix_nanos,
            objects,
        }
    }

    #[must_use]
    pub fn source(&self) -> Option<MemoryId> {
        self.source
    }

    #[must_use]
    pub fn committed_at_unix_nanos(&self) -> u64 {
        self.committed_at_unix_nanos
    }

    #[must_use]
    pub fn objects(&self) -> &[CommittedObject] {
        &self.objects
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }
}
