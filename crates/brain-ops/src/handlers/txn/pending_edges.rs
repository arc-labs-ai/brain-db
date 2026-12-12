//! The edges a transaction leaves after its operations apply in order.
//!
//! Commit replays a transaction's operations in admission order, so the last LINK or UNLINK
//! of an edge identity decides whether the edge exists after commit. A symmetric kind
//! (`EdgeKind::is_symmetric`) names one identity in both directions.

use std::collections::HashMap;

use brain_core::{EdgeKind, MemoryId};

/// The transaction's last word on one edge identity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PendingEdgeState {
    /// The last operation linked the edge with this weight.
    Linked { weight: f32 },
    /// The last operation unlinked the edge.
    Unlinked,
}

/// One edge identity the transaction touched, in the orientation of its last operation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PendingEdge {
    pub source: MemoryId,
    pub kind: EdgeKind,
    pub target: MemoryId,
    pub state: PendingEdgeState,
}

impl PendingEdge {
    /// Directed rows the edge occupies once committed: both orientations for a symmetric kind.
    pub fn rows(&self) -> impl Iterator<Item = (MemoryId, EdgeKind, MemoryId)> {
        let mirror = (self.kind.is_symmetric() && self.source != self.target).then_some((
            self.target,
            self.kind,
            self.source,
        ));
        std::iter::once((self.source, self.kind, self.target)).chain(mirror)
    }

    fn touches(&self, anchor: MemoryId) -> bool {
        self.source == anchor || self.target == anchor
    }
}

type EdgeIdentity = (MemoryId, EdgeKind, MemoryId);

fn identity(source: MemoryId, kind: EdgeKind, target: MemoryId) -> EdgeIdentity {
    if kind.is_symmetric() && target < source {
        (target, kind, source)
    } else {
        (source, kind, target)
    }
}

/// Edge identities in the order the transaction first touched them, each with its last state.
#[derive(Debug, Clone, Default)]
pub struct PendingEdges {
    entries: Vec<PendingEdge>,
    index: HashMap<EdgeIdentity, usize>,
}

impl PendingEdges {
    /// Records an operation on the edge; it replaces any earlier state of the same identity.
    pub fn record(
        &mut self,
        source: MemoryId,
        kind: EdgeKind,
        target: MemoryId,
        state: PendingEdgeState,
    ) {
        let edge = PendingEdge {
            source,
            kind,
            target,
            state,
        };
        match self.index.entry(identity(source, kind, target)) {
            std::collections::hash_map::Entry::Occupied(slot) => self.entries[*slot.get()] = edge,
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(self.entries.len());
                self.entries.push(edge);
            }
        }
    }

    /// The last state of the edge, or `None` when the transaction has not touched it.
    pub fn state(
        &self,
        source: MemoryId,
        kind: EdgeKind,
        target: MemoryId,
    ) -> Option<PendingEdgeState> {
        self.index
            .get(&identity(source, kind, target))
            .map(|&slot| self.entries[slot].state)
    }

    pub fn iter(&self) -> impl Iterator<Item = &PendingEdge> {
        self.entries.iter()
    }

    /// Directed rows incident to `anchor` whose last state satisfies `keep`.
    pub fn rows_at(
        &self,
        anchor: MemoryId,
        keep: fn(PendingEdgeState) -> bool,
    ) -> impl Iterator<Item = (MemoryId, EdgeKind, MemoryId)> + '_ {
        self.entries
            .iter()
            .filter(move |edge| edge.touches(anchor) && keep(edge.state))
            .flat_map(PendingEdge::rows)
    }
}
