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
//! cell it was not offered, and does not itself state a value of (the same
//! property for a holder of the same name), makes its composition stale: the
//! member is composed once more, with the current cells offered, starting as
//! soon as it is found stale and running while the rest of its batch commits;
//! that composition commits without another check, unless it decodes fewer
//! facts than the first, which then commits. The composer, not this check, decides whether a fact states the
//! same property as a cell. An attempt composes at most twice; nothing is
//! recorded, so the bound holds across restarts and leaves the retry ledger
//! untouched.
//!
//! - Contract "Acme Corp reduced the renewal to $45,000" composed beside
//!   "Acme Corp renewed at $48,000 per year": the second is offered
//!   `Acme Corp · contract price` once the first commits, and cites it.
//! - Lease "the landlord accepts 30 days notice from this tenant" composed
//!   beside "the tenant must give 60 days notice": offered
//!   `tenant · notice period`.
//! - Sensor "T-14 reads 31 C" beside "T-12 reads 37.5 C": T-14 names no
//!   holder of a T-12 cell, so its offer is unchanged and it commits.

use brain_core::nodes::assertion_derivation::{
    CandidateOutcome, CandidateRole, CandidateSlot, ComposedAssertions,
};
use brain_core::nodes::{KnownProperties, PropertyValues, StructuralSlot};
use brain_core::MemoryKind;

/// One single-valued value a composition states: the name its subject role
/// gives the holder, when it gives one, and the property.
struct StatedCell<'a> {
    holder: Option<&'a str>,
    property: &'a str,
}

/// The single-valued property values `composed` states.
fn stated_cells(composed: &ComposedAssertions) -> Vec<StatedCell<'_>> {
    composed
        .as_slice()
        .iter()
        .filter_map(|row| match &row.outcome {
            CandidateOutcome::Decoded(candidate) => Some(candidate),
            CandidateOutcome::Rejected(_) => None,
        })
        .filter_map(|candidate| {
            let property = candidate.parts().property.as_ref()?;
            if property.values() != PropertyValues::One {
                return None;
            }
            let holder = candidate.fields().find_map(|field| match field {
                CandidateRole::Slot {
                    slot: StructuralSlot::Subject,
                    value: CandidateSlot::Entity(entity),
                } => entity.resolved_name(),
                CandidateRole::Slot {
                    slot: StructuralSlot::Subject,
                    value: CandidateSlot::Literal { text, .. },
                } => Some(&**text),
                _ => None,
            });
            Some(StatedCell {
                holder,
                property: property.name(),
            })
        })
        .collect()
}

/// Whether a composition of a memory of `kind` reads its offer: it states a
/// single-valued property, and the memory is not a summary that only restates
/// its sources.
pub fn reads_offer(kind: MemoryKind, composed: &ComposedAssertions) -> bool {
    kind != MemoryKind::Consolidated && !stated_cells(composed).is_empty()
}

/// Whether `current` holds a cell `offered` lacked that `composed` does not
/// already state a value of: the same property for the holder of the same
/// name. Offered cells are compared by holder name and property.
pub fn offer_is_stale(
    offered: &KnownProperties,
    current: &KnownProperties,
    composed: &ComposedAssertions,
) -> bool {
    offers_another_cell(offered, current, &stated_cells(composed))
}

/// Whether `current` holds a cell `offered` lacked and `stated` does not
/// fill; never when `stated` is empty.
fn offers_another_cell(
    offered: &KnownProperties,
    current: &KnownProperties,
    stated: &[StatedCell<'_>],
) -> bool {
    if stated.is_empty() {
        return false;
    }
    current.as_slice().iter().any(|cell| {
        let was_offered = offered.as_slice().iter().any(|known| {
            known.property() == cell.property() && same_name(known.holder(), cell.holder())
        });
        let filled = stated.iter().any(|stated| {
            stated.property == cell.property().name()
                && stated
                    .holder
                    .is_some_and(|holder| same_name(holder, cell.holder()))
        });
        !was_offered && !filled
    })
}

/// Facts a composition decoded.
fn decoded_facts(composed: &ComposedAssertions) -> usize {
    composed
        .as_slice()
        .iter()
        .filter(|row| matches!(row.outcome, CandidateOutcome::Decoded(_)))
        .count()
}

/// Whether a second composition of a memory replaces its first: it decodes
/// at least one fact and no fewer than the first did. A composition that
/// lost facts never replaces one that kept them.
pub fn replaces_first(first: &ComposedAssertions, second: &ComposedAssertions) -> bool {
    second_replaces(decoded_facts(first), decoded_facts(second))
}

fn second_replaces(first: usize, second: usize) -> bool {
    second > 0 && second >= first
}

/// Whether two holder names are the same name: equal once both are
/// lowercased character by character (`char::to_lowercase`).
fn same_name(a: &str, b: &str) -> bool {
    a.chars()
        .flat_map(char::to_lowercase)
        .eq(b.chars().flat_map(char::to_lowercase))
}

#[cfg(test)]
mod tests {
    use brain_core::nodes::KnownProperty;

    use super::*;

    fn cells(rows: &[(&str, &str, &str)]) -> KnownProperties {
        KnownProperties::new(rows.iter().map(|(holder, property, value)| {
            KnownProperty::new(holder, property, Some(value)).unwrap()
        }))
    }

    /// One domain: the cell an earlier member commits, and the cell the later
    /// member states under its own wording (holder, property).
    const DOMAINS: [(&str, &str, &str, (&str, &str)); 3] = [
        (
            "Acme Corp",
            "contract price",
            "$48,000 per year",
            ("Acme Corp", "renewal price"),
        ),
        // The same property under another holder.
        (
            "tenant",
            "notice period",
            "60 days",
            ("landlord", "notice period"),
        ),
        (
            "Sensor T-12",
            "temperature reading",
            "37.5 C",
            ("Sensor T-12", "reading"),
        ),
    ];

    fn stated<'a>(holder: Option<&'a str>, property: &'a str) -> [StatedCell<'a>; 1] {
        [StatedCell { holder, property }]
    }

    #[test]
    fn a_cell_committed_after_the_offer_that_the_member_states_no_value_of_makes_it_stale() {
        for (holder, property, value, (own_holder, own_property)) in DOMAINS {
            let current = cells(&[(holder, property, value)]);
            let none = KnownProperties::default();
            assert!(
                offers_another_cell(&none, &current, &stated(Some(own_holder), own_property)),
                "{holder}"
            );
            // A subject the composition gives no name fills no cell.
            assert!(
                offers_another_cell(&none, &current, &stated(None, property)),
                "{holder}"
            );
            // The member stated the cell itself: it already files there.
            let upper = holder.to_uppercase();
            assert!(
                !offers_another_cell(&none, &current, &stated(Some(&upper), property)),
                "{holder}"
            );
            // The member was offered the cell: its composition read it.
            assert!(
                !offers_another_cell(&current, &current, &stated(Some(own_holder), own_property)),
                "{holder}"
            );
            // A new value in an offered cell is the same cell.
            let revalued = cells(&[(&upper, property, "another value")]);
            assert!(
                !offers_another_cell(&current, &revalued, &stated(Some(own_holder), own_property)),
                "{holder}"
            );
        }
    }

    #[test]
    fn a_member_stating_no_single_valued_property_never_reads_its_offer() {
        for (holder, property, value, _) in DOMAINS {
            let current = cells(&[(holder, property, value)]);
            assert!(!offers_another_cell(
                &KnownProperties::default(),
                &current,
                &[]
            ));
        }
    }

    #[test]
    fn a_second_composition_with_fewer_or_no_facts_never_replaces_the_first() {
        assert!(!second_replaces(3, 0), "an empty second composition");
        assert!(!second_replaces(0, 0), "nothing on either side");
        assert!(
            !second_replaces(3, 2),
            "a second composition that lost a fact"
        );
        assert!(second_replaces(3, 3));
        assert!(second_replaces(2, 3));
        assert!(second_replaces(0, 1));
    }

    #[test]
    fn holder_names_compare_lowercased_beyond_ascii() {
        // Lowercasing leaves "ß" and "SS" different names.
        assert!(!same_name("Lindenstraße", "LINDENSTRASSE"));
        assert!(same_name(
            "Wohnung in der Lindenstraße",
            "WOHNUNG IN DER LINDENSTRAßE"
        ));
        assert!(same_name("Élodie Durand", "élodie durand"));
        assert!(same_name("ÁLVARO NÚÑEZ", "álvaro núñez"));
        assert!(!same_name("Álvaro", "Alvaro"));
        let current = cells(&[("Ärztehaus Süd", "opening time", "08:00")]);
        assert!(!offers_another_cell(
            &KnownProperties::default(),
            &current,
            &stated(Some("ärztehaus süd"), "opening time")
        ));
    }
}
