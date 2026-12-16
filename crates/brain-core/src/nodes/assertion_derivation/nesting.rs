use std::collections::BTreeSet;

use crate::nodes::StructuralSlot;

/// One assertion filling a structural slot of another assertion in the same set.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PropositionLink {
    pub parent: u32,
    pub slot: StructuralSlot,
    pub child: u32,
}

/// The assertions of one set whose content the speaker does not assert on its own.
///
/// `seeds` are nested regardless of links. A proposition filling a suspending slot
/// (content, condition) is nested: what someone says, believes, wants or asks, and when
/// the parent applies. A proposition filling any other slot, such as the reason given for
/// a fact the speaker states, keeps its own assertion unless its parent is nested.
#[must_use]
pub fn nested_ordinals(
    seeds: impl IntoIterator<Item = u32>,
    links: impl IntoIterator<Item = PropositionLink>,
) -> BTreeSet<u32> {
    let mut nested: BTreeSet<u32> = seeds.into_iter().collect();
    let mut inherited = Vec::new();
    for link in links {
        if link.slot.suspends_assertion() {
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
        PropositionLink {
            parent,
            slot,
            child,
        }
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
