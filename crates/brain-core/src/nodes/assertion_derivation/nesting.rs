use std::collections::BTreeSet;

use crate::nodes::{Modality, Polarity, StructuralSlot};

/// One assertion filling a structural slot of another assertion in the same set.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PropositionLink {
    pub parent: u32,
    pub slot: StructuralSlot,
    pub child: u32,
    /// Whether the parent commits to the child: the parent is a positive, actual fact and
    /// the child, its content, carries a commitment modality ([`Modality::is_commitment`]).
    pub commits: bool,
}

impl PropositionLink {
    /// A link from `parent` (its polarity and modality) to `child` (its modality) through
    /// `slot`.
    ///
    /// - Contract "Acme agreed to renew the contract" → agree (positive, actual) to renewal
    ///   (intended) through content: commits.
    /// - Email "Mia says Acme will renew" → say to renewal (expected) through content: does not.
    /// - Legal filing "If the landlord agrees, the tenant may leave" → condition: does not.
    #[must_use]
    pub const fn new(
        parent: (u32, Polarity, Modality),
        slot: StructuralSlot,
        child: (u32, Modality),
    ) -> Self {
        let (parent, polarity, modality) = parent;
        let commits = matches!(slot, StructuralSlot::Content)
            && matches!(polarity, Polarity::Positive)
            && matches!(modality, Modality::Actual)
            && child.1.is_commitment();
        Self {
            parent,
            slot,
            child: child.0,
            commits,
        }
    }
}

/// The assertions of one set whose content the speaker does not assert on its own.
///
/// `seeds` are nested regardless of links, unless the only reason for one is that a fact
/// commits to it. A proposition filling a suspending slot (content, condition) is nested:
/// what someone says, believes, wants or asks, and when the parent applies. Content a
/// stated fact commits to (an agreement, decision, promise, order or granted permission
/// the parent asserts as having happened) is the source's own claim with its commitment
/// modality, as is a proposition filling any other slot, such as the reason given for a
/// fact the speaker states; each keeps its own assertion unless its parent is nested.
#[must_use]
pub fn nested_ordinals(
    seeds: impl IntoIterator<Item = u32>,
    links: impl IntoIterator<Item = PropositionLink>,
) -> BTreeSet<u32> {
    let links: Vec<PropositionLink> = links.into_iter().collect();
    let committed: BTreeSet<u32> = links
        .iter()
        .filter(|link| link.commits)
        .map(|link| link.child)
        .collect();
    let mut nested: BTreeSet<u32> = seeds
        .into_iter()
        .filter(|seed| !committed.contains(seed))
        .collect();
    let mut inherited = Vec::new();
    for link in links {
        if link.slot.suspends_assertion() && !link.commits {
            nested.insert(link.child);
        } else {
            inherited.push(link);
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        inherited.retain(|link| {
            let inherit = nested.contains(&link.parent);
            if inherit {
                changed |= nested.insert(link.child);
            }
            !inherit
        });
    }
    nested
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link(parent: u32, slot: StructuralSlot, child: u32) -> PropositionLink {
        PropositionLink::new(
            (parent, Polarity::Positive, Modality::Actual),
            slot,
            (child, Modality::Actual),
        )
    }

    fn content(parent: (u32, Polarity, Modality), child: (u32, Modality)) -> PropositionLink {
        PropositionLink::new(parent, StructuralSlot::Content, child)
    }

    #[test]
    fn content_an_asserted_agreement_or_decision_commits_to_stands_with_its_modality() {
        use Modality::{Actual, Intended, Permitted, Required, Scheduled};
        use Polarity::Positive;
        // Contract "Acme agreed to renew" (seeded nested by the composer), legal filing "The
        // landlord agreed to accept 30 days notice", ticket "The team decided to ship on
        // Friday", personal "Mom made me promise to call her".
        let nested = nested_ordinals(
            [2],
            [
                content((1, Positive, Actual), (2, Intended)),
                content((3, Positive, Actual), (4, Permitted)),
                content((5, Positive, Actual), (6, Scheduled)),
                content((7, Positive, Actual), (8, Required)),
            ],
        );
        assert!(nested.is_empty(), "{nested:?}");
    }

    #[test]
    fn reported_hypothetical_denied_or_conditional_content_stays_nested() {
        use Modality::{Actual, Desired, Expected, Intended, Possible};
        use Polarity::{Negative, Positive};
        let nested = nested_ordinals(
            [],
            [
                // Email "Mia says the gate failed": reported as actual.
                content((1, Positive, Actual), (2, Actual)),
                // Chat "Ana hopes to move": a wish.
                content((3, Positive, Actual), (4, Desired)),
                // Contract "Acme did not agree to renew": the agreement is denied.
                content((5, Negative, Actual), (6, Intended)),
                // Ticket "The vendor might agree to extend": the agreement is only possible.
                content((7, Positive, Possible), (8, Intended)),
                // Clinical note "The patient expects to be discharged": a forecast.
                content((9, Positive, Actual), (10, Expected)),
                // Legal filing "If the landlord agrees, the tenant may leave early".
                PropositionLink::new(
                    (11, Positive, Actual),
                    StructuralSlot::Condition,
                    (12, Modality::Permitted),
                ),
            ],
        );
        assert_eq!(nested, BTreeSet::from([2, 4, 6, 8, 10, 12]));
    }

    #[test]
    fn a_commitment_inside_reported_content_stays_nested_with_it() {
        use Modality::{Actual, Intended};
        use Polarity::Positive;
        // Email "Mia says Acme agreed to renew": the agreement is itself only reported.
        let nested = nested_ordinals(
            [],
            [
                content((1, Positive, Actual), (2, Actual)),
                content((2, Positive, Actual), (3, Intended)),
            ],
        );
        assert_eq!(nested, BTreeSet::from([2, 3]));
    }

    #[test]
    fn a_stated_fact_given_as_a_reason_keeps_its_own_assertion() {
        let nested = nested_ordinals([], [link(5, StructuralSlot::Reason, 3)]);
        assert!(nested.is_empty());
    }

    #[test]
    fn reported_believed_and_conditional_content_is_nested() {
        let nested = nested_ordinals(
            [],
            [
                link(1, StructuralSlot::Content, 2),
                link(3, StructuralSlot::Condition, 4),
            ],
        );
        assert_eq!(nested, BTreeSet::from([2, 4]));
    }

    #[test]
    fn a_reason_inside_reported_content_is_nested_with_it() {
        let nested = nested_ordinals(
            [7],
            [
                link(2, StructuralSlot::Reason, 3),
                link(1, StructuralSlot::Content, 2),
                link(7, StructuralSlot::Reason, 8),
            ],
        );
        assert_eq!(nested, BTreeSet::from([2, 3, 7, 8]));
    }
}
