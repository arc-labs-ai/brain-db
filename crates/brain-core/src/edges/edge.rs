//! Edge types for the memory graph.

use serde::{Deserialize, Serialize};

use crate::ids::MemoryId;

/// The ten built-in edge kinds.
///
/// Some kinds are inherently asymmetric (`Caused`, `FollowedBy`), some
/// are symmetric (`SimilarTo`, `Contradicts`). The substrate stores all
/// edges directionally; symmetric kinds are stored both ways.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[repr(u8)]
pub enum EdgeKind {
    /// `source` caused `target`.
    Caused = 0,
    /// `source` happened before `target`.
    FollowedBy = 1,
    /// `source` was derived from `target` (e.g. consolidated, summarised).
    /// The consolidation worker links the new memory to each memory it was
    /// built from, so the edge runs from the derived memory to its source.
    DerivedFrom = 2,
    /// Symmetric: `source` and `target` are similar.
    SimilarTo = 3,
    /// Symmetric: `source` and `target` contradict.
    Contradicts = 4,
    /// `source` provides evidence for `target`.
    Supports = 5,
    /// `source` references `target` (citation, link).
    References = 6,
    /// `source` is part of `target`.
    PartOf = 7,
    /// `source` states a newer value of a fact that `target` stated, so
    /// `target`'s value no longer holds.
    Supersedes = 8,
    /// `target` is the next memory of `source`'s thread: the two state events
    /// of the same subject, the same `(subject, predicate)` fact, or the same
    /// relation between the same two entities, and `target`'s fact holds
    /// after `source`'s. A thread spans sessions and time gaps; it says what
    /// the two are about, never that they are neighbours on a timeline
    /// (that is `FollowedBy`).
    ContinuedBy = 9,
}

impl EdgeKind {
    /// Whether this edge kind is stored bidirectionally.
    #[must_use]
    pub const fn is_symmetric(self) -> bool {
        matches!(self, EdgeKind::SimilarTo | EdgeKind::Contradicts)
    }
}

/// A weight validated against its built-in edge kind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeWeight(f32);

impl EdgeWeight {
    pub fn new(weight: f32, kind: EdgeKind) -> Result<Self, InvalidEdgeWeight> {
        let lo = if kind == EdgeKind::Contradicts {
            -1.0
        } else {
            0.0
        };
        let hi = 1.0;
        if !(lo..=hi).contains(&weight) {
            return Err(InvalidEdgeWeight {
                weight,
                kind,
                lo,
                hi,
            });
        }
        Ok(Self(weight))
    }

    #[must_use]
    pub const fn get(self) -> f32 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[error("weight {weight} out of range [{lo}, {hi}] for kind {kind:?}")]
pub struct InvalidEdgeWeight {
    weight: f32,
    kind: EdgeKind,
    lo: f32,
    hi: f32,
}

/// Where an edge came from.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[repr(u8)]
pub enum EdgeOrigin {
    /// Explicitly created by an space (e.g. supplied with `ENCODE_REQ.edges`).
    Explicit = 0,
    /// Auto-derived by the substrate (e.g. similarity edges added at encode time).
    AutoDerived = 1,
}

/// A directed edge between two memories.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Edge {
    pub source: MemoryId,
    pub target: MemoryId,
    pub kind: EdgeKind,
    /// Edge weight in `[-1.0, 1.0]` for contradictions and `[0.0, 1.0]` otherwise.
    pub weight: f32,
    pub origin: EdgeOrigin,
    pub created_at_unix_nanos: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_respect_each_kinds_inclusive_bounds() {
        for (kind, lo) in [
            (EdgeKind::Caused, 0.0),
            (EdgeKind::FollowedBy, 0.0),
            (EdgeKind::DerivedFrom, 0.0),
            (EdgeKind::SimilarTo, 0.0),
            (EdgeKind::Contradicts, -1.0),
            (EdgeKind::Supports, 0.0),
            (EdgeKind::References, 0.0),
            (EdgeKind::PartOf, 0.0),
            (EdgeKind::Supersedes, 0.0),
            (EdgeKind::ContinuedBy, 0.0),
        ] {
            for weight in [lo, 1.0] {
                assert_eq!(EdgeWeight::new(weight, kind).unwrap().get(), weight);
            }
            for weight in [
                lo - f32::EPSILON,
                1.0 + f32::EPSILON,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ] {
                assert!(EdgeWeight::new(weight, kind).is_err(), "{kind:?}: {weight}");
            }
        }
    }

    #[test]
    fn symmetric_edges_are_marked_correctly() {
        assert!(EdgeKind::SimilarTo.is_symmetric());
        assert!(EdgeKind::Contradicts.is_symmetric());
        assert!(!EdgeKind::Caused.is_symmetric());
        assert!(!EdgeKind::FollowedBy.is_symmetric());
        assert!(!EdgeKind::ContinuedBy.is_symmetric());
    }
}
