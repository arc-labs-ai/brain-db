//! One fact, one edge: which relation each labelled edge of one memory
//! projects.
//!
//! A memory states a relation between two entities once, however many of its
//! facts carry it:
//! - **Circumstances.** An edge to the filler of a circumstance (the
//!   `location` slot, or a named qualifier filled by a place) states the
//!   subject's circumstance, not the event that cited it: every fact of the
//!   memory placing the subject in that circumstance projects the one
//!   association in that role ("T-12 read 37.5 C in Warehouse B" and "T-12
//!   read above the threshold in Warehouse B" → one `location` edge). A named
//!   qualifier filled by any other referent is a participant of the fact
//!   ("experiencer", "beneficiary"): its edge states the fact's own sense
//!   like an object's, never the role's name as a relation.
//! - **Bare associations.** A noun-phrase association (the `related_to`
//!   sense, which states no relation) between two entities the memory also
//!   joins by any other edge adds nothing and is not projected ("Sensor T-12
//!   in Warehouse B" beside the reading's location).
//! - **One relation, one qualification.** Edges between the same endpoints
//!   (either order when symmetric) in the same role and polarity that state
//!   the same canonical predicate or the same sense are one relation. It takes
//!   the label and qualification of the fact whose quote holds every other
//!   one's, else of the first actual fact, else of the first fact ("accept 30
//!   days notice instead of 60" permitted, and its inner "instead of 60"
//!   possible → one relation, permitted).
//! - **A verb outranks a circumstance.** A circumstance or association edge
//!   of a pair that a verb edge of the memory joins in the same polarity only
//!   restates that the two are joined and is not projected ("Inês works at
//!   Hospital Santa Maria" beside her shift's `location` there).

use std::collections::HashMap;

use brain_core::ids::{EntityId, PredicateId};
use brain_core::nodes::relation::{GenericRelationSlot, RelationQualification, RelationRole};
use brain_core::nodes::EntityKind;
use brain_core::nodes::Modality as AssertionModality;
use brain_core::time::Span;

/// One labelled edge a memory's fact projects, as the plan reads it.
#[derive(Clone, Debug)]
pub struct LabelledEdge {
    pub from: EntityId,
    pub to: EntityId,
    pub role: RelationRole,
    /// The base form and definition of the fact's sense, normalised.
    pub sense: (String, String),
    /// Whether the sense is the noun-phrase association.
    pub association: bool,
    pub canonical: PredicateId,
    pub symmetric: bool,
    pub qualification: RelationQualification,
    /// The fact's quote.
    pub quote: Span,
    /// Whether the edge links the subject to a circumstance's filler: the
    /// `location` slot, or a named qualifier filled by a place.
    pub circumstance: bool,
}

impl LabelledEdge {
    /// Whether an edge in `role` to a filler of `kind` links the subject to
    /// a circumstance: the `location` slot, or a named qualifier filled by a
    /// place ("ward": Ward 3). A qualifier filled by anything else takes part
    /// in the fact ("experiencer": Nate).
    #[must_use]
    pub fn is_circumstance(role: &RelationRole, kind: Option<&EntityKind>) -> bool {
        match role.slot() {
            GenericRelationSlot::Location => true,
            GenericRelationSlot::Qualifier => kind.is_some_and(EntityKind::is_place),
            _ => false,
        }
    }

    fn is_bare_association(&self) -> bool {
        self.association && !self.circumstance
    }

    /// Whether the edge states its pair's relation by the fact's own sense.
    fn is_verb(&self) -> bool {
        !self.association && !self.circumstance
    }

    fn pair(&self) -> (EntityId, EntityId) {
        (self.from.min(self.to), self.from.max(self.to))
    }

    fn same_relation(&self, other: &Self) -> bool {
        let endpoints = (self.from, self.to) == (other.from, other.to)
            || (self.symmetric
                && other.symmetric
                && (self.from, self.to) == (other.to, other.from));
        endpoints
            && self.role == other.role
            && self.qualification.polarity == other.qualification.polarity
            && (self.canonical == other.canonical || self.sense == other.sense)
    }
}

/// For each edge, in order: `None` when it is not projected, else the edge
/// whose label and qualification it projects (itself when it states them).
#[must_use]
pub fn plan(edges: &[LabelledEdge]) -> Vec<Option<usize>> {
    let mut by_pair: HashMap<(EntityId, EntityId), Vec<usize>> = HashMap::new();
    for (index, edge) in edges.iter().enumerate() {
        by_pair.entry(edge.pair()).or_default().push(index);
    }
    let mut planned: Vec<Option<usize>> = (0..edges.len()).map(Some).collect();
    for members in by_pair.values() {
        let stated = members
            .iter()
            .any(|&index| !edges[index].is_bare_association());
        // A verb edge (neither a circumstance nor an association) states the
        // pair's relation; a circumstance or association edge of the same pair
        // and polarity only restates where or that the two are joined.
        let verb_polarities: Vec<_> = members
            .iter()
            .filter(|&&index| edges[index].is_verb())
            .map(|&index| edges[index].qualification.polarity)
            .collect();
        let restates = |index: usize| {
            (stated && edges[index].is_bare_association())
                || (!edges[index].is_verb()
                    && verb_polarities.contains(&edges[index].qualification.polarity))
        };
        let kept: Vec<usize> = members
            .iter()
            .copied()
            .filter(|&index| !restates(index))
            .collect();
        for &index in members {
            if restates(index) {
                planned[index] = None;
            }
        }
        let mut grouped = vec![false; kept.len()];
        for start in 0..kept.len() {
            if grouped[start] {
                continue;
            }
            let mut group = vec![kept[start]];
            grouped[start] = true;
            for next in start + 1..kept.len() {
                if !grouped[next] && edges[kept[start]].same_relation(&edges[kept[next]]) {
                    grouped[next] = true;
                    group.push(kept[next]);
                }
            }
            let winner = winner(edges, &group);
            for index in group {
                planned[index] = Some(winner);
            }
        }
    }
    planned
}

/// The member whose quote holds every other member's, else the first actual
/// one, else the first; members are in fact order.
fn winner(edges: &[LabelledEdge], group: &[usize]) -> usize {
    let holds =
        |outer: Span, inner: Span| outer.start() <= inner.start() && inner.end() <= outer.end();
    group
        .iter()
        .copied()
        .find(|&candidate| {
            group
                .iter()
                .all(|&other| holds(edges[candidate].quote, edges[other].quote))
        })
        .or_else(|| {
            group.iter().copied().find(|&candidate| {
                edges[candidate].qualification.modality == AssertionModality::Actual
            })
        })
        .unwrap_or(group[0])
}

#[cfg(test)]
mod tests;
