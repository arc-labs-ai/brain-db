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
//! A composition can also state, change or deny the very value an offered
//! cell holds without citing the cell: a single-valued fact whose subject
//! names the cell's holder (by the memory's spelling or the name the space
//! records) and whose object names the cell's current value, filed under
//! another property. Its memory is composed once more within the same bound,
//! with that cell marked restated in its offer. The composer, not this check,
//! decides whether the fact states the cell's property: a composition still
//! stating the value outside the cell commits as composed and is counted,
//! never merged into the cell by (holder, value) alone, since one holder can
//! hold one value under several properties (born in and living in one city).
//!
//! - Contract "Acme Corp reduced the renewal to $45,000" composed beside
//!   "Acme Corp renewed at $48,000 per year": the second is offered
//!   `Acme Corp · contract price` once the first commits, and cites it.
//! - Lease "the landlord accepts 30 days notice from this tenant" composed
//!   beside "the tenant must give 60 days notice": offered
//!   `tenant · notice period`.
//! - Sensor "T-14 reads 31 C" beside "T-12 reads 37.5 C": T-14 names no
//!   holder of a T-12 cell, so its offer is unchanged and it commits.
//! - Chat "Priya moved from Berlin to Amsterdam; she no longer lives in
//!   Berlin", offered `Priya · place of residence · Berlin`, composed with the
//!   denial of Berlin under `residence`: composed again with the cell marked.

use brain_core::nodes::assertion_derivation::{
    CandidateEntityRef, CandidateOutcome, CandidateRole, CandidateSlot, CandidateSourceRole,
    CitationRef, ComposedAssertions, DetectedSpans,
};
use brain_core::nodes::{KnownProperties, KnownProperty, PropertyValues, StructuralSlot};
use brain_core::MemoryKind;

/// One single-valued value a composition states: the name its subject role
/// gives the holder and the memory's words it cites for the holder, when it
/// gives them, the property, and every name and cited word of its object.
struct StatedCell<'a> {
    holder: Option<&'a str>,
    holder_words: Option<&'a str>,
    property: &'a str,
    value: Vec<&'a str>,
}

impl StatedCell<'_> {
    /// Whether the subject names `cell`'s holder by any of its names.
    fn names_holder_of(&self, cell: &KnownProperty) -> bool {
        self.holder
            .into_iter()
            .chain(self.holder_words)
            .any(|stated| cell.holder_names().any(|name| same_name(stated, name)))
    }

    /// Whether the object names `value`.
    fn states_value(&self, value: &str) -> bool {
        self.value.iter().any(|stated| same_name(stated, value))
    }
}

/// A composed memory's words, the detector findings its roles may cite, and
/// the name its source declares for its creator, the agent a first-person
/// role ("I", "my") refers to.
#[derive(Clone, Copy)]
pub struct MemoryWords<'a> {
    text: &'a str,
    findings: Option<&'a DetectedSpans>,
    creator: Option<&'a str>,
}

impl<'a> MemoryWords<'a> {
    pub const fn new(
        text: &'a str,
        findings: Option<&'a DetectedSpans>,
        creator: Option<&'a str>,
    ) -> Self {
        Self {
            text,
            findings,
            creator,
        }
    }
}

/// The name a role gives its filler and the memory's words it cites. A
/// role referring to the memory's creator is named by the creator's name.
fn slot_names<'a>(
    value: &'a CandidateSlot,
    memory: MemoryWords<'a>,
) -> (Option<&'a str>, Option<&'a str>) {
    let text = memory.text;
    let quoted = |citation: Option<CitationRef>| match citation {
        Some(CitationRef::Text(span)) => span.slice(text).ok(),
        _ => None,
    };
    match value {
        CandidateSlot::Entity(entity) => match entity.reference {
            CandidateEntityRef::Named(named) => {
                (entity.resolved_name(), named.span.slice(text).ok())
            }
            CandidateEntityRef::Finding(id) => (
                entity.resolved_name(),
                memory
                    .findings
                    .and_then(|findings| findings.get(id))
                    .and_then(|finding| finding.span.slice(text).ok()),
            ),
            CandidateEntityRef::Source(CandidateSourceRole::Creator) => {
                (entity.resolved_name().or(memory.creator), memory.creator)
            }
            _ => (entity.resolved_name(), None),
        },
        CandidateSlot::Literal { text: literal, .. } => {
            (Some(&**literal), quoted(value.citation()))
        }
        CandidateSlot::Quantity { .. } => (None, quoted(value.citation())),
        _ => (None, None),
    }
}

/// The single-valued property values `composed` states of `memory`.
fn stated_cells<'a>(
    composed: &'a ComposedAssertions,
    memory: MemoryWords<'a>,
) -> Vec<StatedCell<'a>> {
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
            let mut cell = StatedCell {
                holder: None,
                holder_words: None,
                property: property.name(),
                value: Vec::new(),
            };
            for field in candidate.fields() {
                let CandidateRole::Slot { slot, value } = field else {
                    continue;
                };
                let (name, words) = slot_names(value, memory);
                match slot {
                    StructuralSlot::Subject if cell.holder.is_none() => {
                        cell.holder = name;
                        cell.holder_words = words;
                    }
                    StructuralSlot::Object => cell.value.extend(name.into_iter().chain(words)),
                    _ => {}
                }
            }
            Some(cell)
        })
        .collect()
}

/// Whether a composition of `memory`, a memory of `kind`, reads its offer:
/// it states a single-valued property, and the memory is not a summary that
/// only restates its sources.
pub fn reads_offer(
    kind: MemoryKind,
    composed: &ComposedAssertions,
    memory: MemoryWords<'_>,
) -> bool {
    kind != MemoryKind::Consolidated && !stated_cells(composed, memory).is_empty()
}

/// Whether `current` holds a cell `offered` lacked that `composed` does not
/// already state a value of: the same property for the holder of the same
/// name. Offered cells are compared by holder name and property.
pub fn offer_is_stale(
    offered: &KnownProperties,
    current: &KnownProperties,
    composed: &ComposedAssertions,
    memory: MemoryWords<'_>,
) -> bool {
    offers_another_cell(offered, current, &stated_cells(composed, memory))
}

/// The offered cells whose current value `composed` states or denies for the
/// cell's holder under another property, without citing the cell. A cell
/// offering no value, and a fact stating a value of many, restate nothing.
pub fn uncited_restatements<'o>(
    offered: &'o KnownProperties,
    composed: &ComposedAssertions,
    memory: MemoryWords<'_>,
) -> Vec<&'o KnownProperty> {
    restated_cells(offered, &stated_cells(composed, memory))
}

fn restated_cells<'o>(
    offered: &'o KnownProperties,
    stated: &[StatedCell<'_>],
) -> Vec<&'o KnownProperty> {
    offered
        .as_slice()
        .iter()
        .filter(|cell| {
            let Some(value) = cell.value() else {
                return false;
            };
            stated.iter().any(|stated| {
                stated.property != cell.property().name()
                    && stated.names_holder_of(cell)
                    && stated.states_value(value)
            })
        })
        .collect()
}

/// `current` with each cell of `restated` (the same holder spelling and
/// property) marked restated.
pub fn mark_restated(current: KnownProperties, restated: &[&KnownProperty]) -> KnownProperties {
    current.restating(|cell| {
        restated.iter().any(|known| {
            known.property() == cell.property() && same_name(known.holder(), cell.holder())
        })
    })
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
        [StatedCell {
            holder,
            holder_words: None,
            property,
            value: Vec::new(),
        }]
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

    /// A single-valued fact of `holder` (and the memory's words for it)
    /// stating `value` under `property`.
    fn fact<'a>(
        holder: &'a str,
        words: &'a str,
        property: &'a str,
        value: &'a str,
    ) -> StatedCell<'a> {
        StatedCell {
            holder: Some(holder),
            holder_words: Some(words),
            property,
            value: vec![value, value],
        }
    }

    /// `holder` (recorded as `recorded`) holding the entity `value` of `kind`
    /// under `property`.
    fn entity_cell(
        holder: &str,
        recorded: &str,
        property: &str,
        value: &str,
        kind: &str,
    ) -> KnownProperty {
        KnownProperty::new(holder, property, None)
            .unwrap()
            .with_holder_name(recorded)
            .with_entity_value(value, brain_core::nodes::EntityKind::new(kind))
    }

    fn restated_properties(offered: &KnownProperties, stated: &[StatedCell<'_>]) -> Vec<String> {
        restated_cells(offered, stated)
            .into_iter()
            .map(|cell| cell.property().name().to_owned())
            .collect()
    }

    #[test]
    fn a_fact_denying_an_offered_cells_value_under_another_property_restates_the_cell() {
        let offered = KnownProperties::new([
            entity_cell(
                "Priya",
                "Priya Raman",
                "employer",
                "Halcyon Robotics",
                "organization",
            ),
            entity_cell(
                "Priya",
                "Priya Raman",
                "place of residence",
                "Berlin",
                "place",
            ),
        ]);
        // The live shape: the new residence and the denied old one filed under
        // the composer's own wording, the subject a pronoun it resolved.
        let live = [
            fact("Priya Raman", "Priya", "residence", "Amsterdam"),
            fact("Priya Raman", "she", "residence", "Berlin"),
        ];
        assert_eq!(restated_properties(&offered, &live), ["place of residence"]);
        // The holder named only by the memory's words, or only by the name
        // the space records, is the same holder.
        assert_eq!(
            restated_properties(
                &offered,
                &[fact("P. Raman", "Priya", "residence", "berlin")]
            ),
            ["place of residence"]
        );
        assert_eq!(
            restated_properties(
                &offered,
                &[fact("Priya Raman", "she", "home city", "Berlin")]
            ),
            ["place of residence"]
        );
    }

    #[test]
    fn a_fact_filed_in_the_offered_cell_or_stating_another_value_restates_nothing() {
        let offered = KnownProperties::new([
            entity_cell(
                "Priya",
                "Priya Raman",
                "employer",
                "Halcyon Robotics",
                "organization",
            ),
            entity_cell(
                "Priya",
                "Priya Raman",
                "place of residence",
                "Berlin",
                "place",
            ),
        ]);
        let cited = [
            fact("Priya", "Priya", "place of residence", "Amsterdam"),
            fact("Priya", "she", "place of residence", "Berlin"),
        ];
        assert!(restated_properties(&offered, &cited).is_empty());
        // An unrelated property of the same holder with another value.
        assert!(restated_properties(
            &offered,
            &[fact(
                "Priya Raman",
                "Priya",
                "job title",
                "robotics engineer"
            )]
        )
        .is_empty());
        assert!(restated_properties(
            &offered,
            &[fact("Priya Raman", "Priya", "residence", "Amsterdam")]
        )
        .is_empty());
        // The same value of another holder.
        assert!(restated_properties(
            &offered,
            &[fact("Tomasz Novak", "Tomasz", "residence", "Berlin")]
        )
        .is_empty());
        // A cell whose current claim denies its value holds no value.
        let denied =
            KnownProperties::new(
                [KnownProperty::new("Priya", "place of residence", None).unwrap()],
            );
        assert!(
            restated_properties(&denied, &[fact("Priya", "she", "residence", "Berlin")]).is_empty()
        );
    }

    #[test]
    fn a_literal_cell_value_is_restated_in_each_domain() {
        for (holder, property, value, (own_property, own_value)) in [
            (
                "Acme Corp",
                "contract price",
                "$48,000 per year",
                ("renewal price", "$48,000 per year"),
            ),
            (
                "tenant",
                "notice period",
                "60 days",
                ("required notice", "60 Days"),
            ),
            (
                "Sensor T-12",
                "temperature reading",
                "37.5 C",
                ("reading", "37.5 C"),
            ),
        ] {
            let offered = cells(&[(holder, property, value)]);
            assert_eq!(
                restated_properties(&offered, &[fact(holder, holder, own_property, own_value)]),
                [property],
                "{holder}"
            );
        }
    }

    #[test]
    fn one_value_held_under_two_properties_marks_both_and_merges_neither() {
        // Born in and living in one city: the composer decides which one a
        // denial of the city states; the check only names both.
        let offered = KnownProperties::new([
            entity_cell("Priya", "Priya Raman", "birthplace", "Berlin", "place"),
            entity_cell(
                "Priya",
                "Priya Raman",
                "place of residence",
                "Berlin",
                "place",
            ),
        ]);
        let stated = [fact("Priya Raman", "she", "residence", "Berlin")];
        let restated = restated_cells(&offered, &stated);
        assert_eq!(restated.len(), 2);
        let marked = mark_restated(offered.clone(), &restated[..1]);
        let flags: Vec<bool> = marked
            .as_slice()
            .iter()
            .map(KnownProperty::is_restated)
            .collect();
        assert_eq!(flags, [true, false]);
        assert_eq!(
            mark_restated(offered.clone(), &[]),
            offered,
            "nothing restated marks nothing"
        );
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
