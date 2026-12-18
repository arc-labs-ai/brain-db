//! Read-set validation of a member's offered cells before it commits.
//!
//! A memory's composition reads the single-valued cells of the referents it
//! names (its known properties) from the snapshot its attempt loaded. Members
//! of one lane compose concurrently and commit in order, so a member that
//! commits earlier can record a cell a later member's composition never saw:
//! an update composed beside the fact it updates files its value under its own
//! wording, and the earlier value stays current.
//!
//! Before a member that states a single-valued property commits, its offer is
//! read again from the snapshot every earlier member has committed into. A
//! cell it was not offered, of a property it states no value of, makes its
//! composition stale: the member is not committed, stays queued, and its next
//! attempt composes against the current cells, where it can cite the cell its
//! fact updates. The composer, not this check, decides whether a fact states
//! the same property as a cell.
//!
//! A memory is recomposed for its offer at most once while the ledger holds
//! it, so a lane whose members keep adding cells to one referent costs each
//! member at most one more composition.
//!
//! - Contract "Acme Corp reduced the renewal to $45,000" composed beside
//!   "Acme Corp renewed at $48,000 per year": the second is offered
//!   `Acme Corp · contract price` once the first commits, and cites it.
//! - Lease "the landlord accepts 30 days notice from this tenant" composed
//!   beside "the tenant must give 60 days notice": offered
//!   `tenant · notice period`.
//! - Sensor "T-14 reads 31 C" beside "T-12 reads 37.5 C": T-14 names no
//!   holder of a T-12 cell, so its offer is unchanged and it commits.

use std::collections::{HashSet, VecDeque};

use brain_core::nodes::assertion_derivation::{CandidateOutcome, ComposedAssertions};
use brain_core::nodes::{KnownProperties, PropertyValues};
use brain_core::{MemoryId, MemoryKind};

use crate::workers::space_derivation::SpaceDerivationTarget;

/// The names of the single-valued properties `composed` states a value of.
fn stated_single_properties(composed: &ComposedAssertions) -> Vec<&str> {
    composed
        .as_slice()
        .iter()
        .filter_map(|row| match &row.outcome {
            CandidateOutcome::Decoded(candidate) => candidate.parts().property.as_ref(),
            CandidateOutcome::Rejected(_) => None,
        })
        .filter(|property| property.values() == PropertyValues::One)
        .map(|property| property.name())
        .collect()
}

/// Whether a composition of a memory of `kind` reads its offer: it states a
/// single-valued property, and the memory is not a summary that only restates
/// its sources.
pub fn reads_offer(kind: MemoryKind, composed: &ComposedAssertions) -> bool {
    kind != MemoryKind::Consolidated && !stated_single_properties(composed).is_empty()
}

/// Whether `current` holds a cell `offered` lacked, of a property `composed`
/// states no single-valued value of. Cells are compared by holder spelling
/// (case-folded) and property name.
pub fn offer_is_stale(
    offered: &KnownProperties,
    current: &KnownProperties,
    composed: &ComposedAssertions,
) -> bool {
    offers_another_property(offered, current, &stated_single_properties(composed))
}

/// Whether `current` holds a cell `offered` lacked, of a property outside
/// `stated`; never when `stated` is empty.
fn offers_another_property(
    offered: &KnownProperties,
    current: &KnownProperties,
    stated: &[&str],
) -> bool {
    if stated.is_empty() {
        return false;
    }
    current.as_slice().iter().any(|cell| {
        let was_offered = offered.as_slice().iter().any(|known| {
            known.property() == cell.property()
                && known.holder().eq_ignore_ascii_case(cell.holder())
        });
        !was_offered && !stated.contains(&cell.property().name())
    })
}

type Key = (SpaceDerivationTarget, MemoryId);

/// The memories already recomposed for a stale offer, oldest first, bounded
/// by its capacity: recording one more evicts the oldest.
pub struct OfferRefreshes {
    capacity: usize,
    order: VecDeque<Key>,
    held: HashSet<Key>,
}

impl OfferRefreshes {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            order: VecDeque::new(),
            held: HashSet::new(),
        }
    }

    /// Whether the memory was already sent back once for its offer.
    pub fn refreshed(&self, target: SpaceDerivationTarget, memory: MemoryId) -> bool {
        self.held.contains(&(target, memory))
    }

    /// Records that the memory goes back for a fresh offer.
    pub fn record(&mut self, target: SpaceDerivationTarget, memory: MemoryId) {
        if self.capacity == 0 || !self.held.insert((target, memory)) {
            return;
        }
        self.order.push_back((target, memory));
        while self.order.len() > self.capacity {
            if let Some(oldest) = self.order.pop_front() {
                self.held.remove(&oldest);
            }
        }
    }

    /// Forgets a memory whose derivation committed.
    pub fn settle(&mut self, target: SpaceDerivationTarget, memory: MemoryId) {
        if self.held.remove(&(target, memory)) {
            self.order.retain(|key| *key != (target, memory));
        }
    }

    /// Forgets every memory of a space that no longer exists.
    pub fn forget_target(&mut self, target: SpaceDerivationTarget) {
        self.order.retain(|(kept, _)| *kept != target);
        self.held.retain(|(kept, _)| *kept != target);
    }
}

#[cfg(test)]
mod tests {
    use brain_core::nodes::KnownProperty;
    use brain_core::{NamespaceId, SpaceId};

    use super::*;

    fn cells(rows: &[(&str, &str, &str)]) -> KnownProperties {
        KnownProperties::new(rows.iter().map(|(holder, property, value)| {
            KnownProperty::new(holder, property, Some(value)).unwrap()
        }))
    }

    /// One domain: the cell an earlier member commits, and the property the
    /// later member states under its own wording.
    const DOMAINS: [(&str, &str, &str, &str); 3] = [
        (
            "Acme Corp",
            "contract price",
            "$48,000 per year",
            "renewal price",
        ),
        ("tenant", "lease notice period", "60 days", "notice period"),
        ("Sensor T-12", "temperature reading", "37.5 C", "reading"),
    ];

    #[test]
    fn a_cell_committed_after_the_offer_of_a_property_the_member_names_otherwise_makes_it_stale() {
        for (holder, property, value, stated) in DOMAINS {
            let current = cells(&[(holder, property, value)]);
            assert!(
                offers_another_property(&KnownProperties::default(), &current, &[stated]),
                "{holder}"
            );
            // The member stated the cell's own property: it already files there.
            assert!(
                !offers_another_property(&KnownProperties::default(), &current, &[property]),
                "{holder}"
            );
            // The member was offered the cell: its composition read it.
            assert!(
                !offers_another_property(&current, &current, &[stated]),
                "{holder}"
            );
            // A new value in an offered cell is the same cell.
            let revalued = cells(&[(&holder.to_uppercase(), property, "another value")]);
            assert!(
                !offers_another_property(&current, &revalued, &[stated]),
                "{holder}"
            );
        }
    }

    #[test]
    fn a_member_stating_no_single_valued_property_never_reads_its_offer() {
        for (holder, property, value, _) in DOMAINS {
            let current = cells(&[(holder, property, value)]);
            assert!(!offers_another_property(
                &KnownProperties::default(),
                &current,
                &[]
            ));
        }
    }

    fn target(space: u8) -> SpaceDerivationTarget {
        SpaceDerivationTarget::new(NamespaceId::from(7), SpaceId::from([space; 16]))
    }

    #[test]
    fn a_memory_is_sent_back_for_its_offer_once_until_it_commits() {
        let mut refreshes = OfferRefreshes::new(4);
        let memory = MemoryId::pack(7, 1, 1);
        assert!(!refreshes.refreshed(target(1), memory));
        refreshes.record(target(1), memory);
        assert!(refreshes.refreshed(target(1), memory));
        assert!(!refreshes.refreshed(target(2), memory), "per space");
        refreshes.settle(target(1), memory);
        assert!(!refreshes.refreshed(target(1), memory));
        refreshes.record(target(2), memory);
        refreshes.forget_target(target(2));
        assert!(!refreshes.refreshed(target(2), memory));
    }

    #[test]
    fn the_refresh_ledger_holds_its_capacity_and_forgets_the_oldest_first() {
        let mut refreshes = OfferRefreshes::new(2);
        let memories: Vec<_> = (1..=3).map(|slot| MemoryId::pack(7, slot, 1)).collect();
        for &memory in &memories {
            refreshes.record(target(1), memory);
        }
        assert!(!refreshes.refreshed(target(1), memories[0]));
        assert!(refreshes.refreshed(target(1), memories[1]));
        assert!(refreshes.refreshed(target(1), memories[2]));
        let mut none = OfferRefreshes::new(0);
        none.record(target(1), memories[0]);
        assert!(!none.refreshed(target(1), memories[0]));
    }
}
