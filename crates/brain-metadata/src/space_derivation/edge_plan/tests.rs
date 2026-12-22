use brain_core::nodes::{Polarity as AssertionPolarity, Recurrence};

use super::*;

const ASSOCIATION: u32 = 1;

fn entity(byte: u8) -> EntityId {
    EntityId::from_bytes([byte; 16])
}

fn span(start: u32, end: u32) -> Span {
    Span::new(start, end).unwrap()
}

fn role(slot: GenericRelationSlot, name: Option<&str>) -> RelationRole {
    RelationRole::new(slot, name.map(Into::into)).unwrap()
}

/// One labelled edge `from → to` stated by a fact whose sense is `base_form`
/// filed under predicate `canonical`.
fn edge(from: u8, to: u8, role: RelationRole, base_form: &str, canonical: u32) -> LabelledEdge {
    let association = canonical == ASSOCIATION;
    LabelledEdge {
        from: entity(from),
        to: entity(to),
        sense: (base_form.into(), "sense".into()),
        association,
        canonical: PredicateId::from(canonical),
        symmetric: role.slot() == GenericRelationSlot::Participant,
        role,
        qualification: RelationQualification {
            polarity: AssertionPolarity::Positive,
            modality: AssertionModality::Actual,
            recurrence: Recurrence::Single,
        },
        quote: span(0, 10),
        circumstance: false,
    }
}

fn circumstance(from: u8, to: u8, name: &str) -> LabelledEdge {
    LabelledEdge {
        circumstance: true,
        ..edge(
            from,
            to,
            role(GenericRelationSlot::Qualifier, Some(name)),
            "related_to",
            ASSOCIATION,
        )
    }
}

fn object() -> RelationRole {
    role(GenericRelationSlot::Object, None)
}

fn with_modality(mut edge: LabelledEdge, modality: AssertionModality, quote: Span) -> LabelledEdge {
    edge.qualification.modality = modality;
    edge.quote = quote;
    edge
}

/// Sensor log "T-12 read 37.5 C in Warehouse B … read above the threshold in
/// Warehouse B", clinic "Kai was examined in Ward 3 … had blood drawn in Ward
/// 3", legal "Ana signed in the Lisbon office … initialled in the Lisbon
/// office": each memory places its subject in one circumstance once.
#[test]
fn every_fact_placing_a_subject_in_one_circumstance_projects_one_edge() {
    for name in ["location", "ward", "office"] {
        let edges = [circumstance(1, 2, name), circumstance(1, 2, name)];
        assert_eq!(plan(&edges), vec![Some(0), Some(0)], "{name}");
    }
    // A different circumstance of the same pair is another relation.
    let edges = [
        circumstance(1, 2, "location"),
        circumstance(1, 2, "incident"),
    ];
    assert_eq!(plan(&edges), vec![Some(0), Some(1)]);
}

/// "Sensor T-12 in Warehouse B" beside the reading's location, "Leah's bakery
/// Rise and Crumb" beside "she works there", "the Northwind Holdings Vega
/// lease" beside "Northwind Holdings signed the Vega lease": the bare
/// association adds nothing once the memory states how the pair relates.
#[test]
fn a_bare_association_beside_a_stated_relation_of_the_same_pair_is_not_projected() {
    let association = |from, to| edge(from, to, object(), "related_to", ASSOCIATION);
    // Sensor: association and location circumstance.
    assert_eq!(
        plan(&[association(1, 2), circumstance(1, 2, "location")]),
        vec![None, Some(1)]
    );
    // Bakery: association and work, stated in the other direction.
    assert_eq!(
        plan(&[association(3, 4), edge(4, 3, object(), "work", 7)]),
        vec![None, Some(1)]
    );
    // Lease: association alone still links the pair.
    assert_eq!(plan(&[association(5, 6)]), vec![Some(0)]);
}

/// Lease "the landlord agreed to accept 30 days notice instead of 60"
/// (permitted, with an inner "instead of 60" read as possible), clinic "the
/// patient may take amlodipine; she takes amlodipine daily", trial "Site 4
/// will enrol patients; Site 4 enrolled patients": one sense between one pair
/// is one relation with one modality.
#[test]
fn one_sense_between_one_pair_is_one_relation_with_one_modality() {
    let origin = role(GenericRelationSlot::Origin, None);
    // The fact whose quote holds the other's states the relation, even when
    // the two file it under different predicates (a stated property).
    let outer = with_modality(
        edge(1, 2, origin.clone(), "accept", 33),
        AssertionModality::Permitted,
        span(20, 80),
    );
    let inner = with_modality(
        edge(1, 2, origin, "accept", 34),
        AssertionModality::Possible,
        span(66, 80),
    );
    assert_eq!(plan(&[inner, outer]), vec![Some(1), Some(1)]);

    // Neither holds the other: the actual fact states it.
    let possible = with_modality(
        edge(3, 4, object(), "take", 9),
        AssertionModality::Possible,
        span(0, 30),
    );
    let actual = with_modality(
        edge(3, 4, object(), "take", 9),
        AssertionModality::Actual,
        span(32, 60),
    );
    assert_eq!(plan(&[possible, actual]), vec![Some(1), Some(1)]);

    // Neither is actual: the first stated.
    let intended = with_modality(
        edge(5, 6, object(), "enrol", 11),
        AssertionModality::Intended,
        span(0, 20),
    );
    let scheduled = with_modality(
        edge(5, 6, object(), "enrol", 11),
        AssertionModality::Scheduled,
        span(22, 40),
    );
    assert_eq!(plan(&[intended, scheduled]), vec![Some(0), Some(0)]);
}

/// Chat "Leah works with Tom … Tom works with Leah" (co-participants), versus
/// org chart "Maria reports to David … David reports to Maria" (directed),
/// and a denial "Ana did not sign the lease … Ana signed the lease".
#[test]
fn only_symmetric_edges_fold_across_directions_and_a_denial_never_folds() {
    let participant = role(GenericRelationSlot::Participant, None);
    assert_eq!(
        plan(&[
            edge(1, 2, participant.clone(), "work", 5),
            edge(2, 1, participant, "work", 5),
        ]),
        vec![Some(0), Some(0)]
    );
    assert_eq!(
        plan(&[
            edge(3, 4, object(), "report to", 6),
            edge(4, 3, object(), "report to", 6),
        ]),
        vec![Some(0), Some(1)]
    );
    let mut denied = edge(5, 6, object(), "sign", 8);
    denied.qualification.polarity = AssertionPolarity::Negative;
    assert_eq!(
        plan(&[denied, edge(5, 6, object(), "sign", 8)]),
        vec![Some(0), Some(1)]
    );
}

/// Ops "Inês works at Hospital de Santa Maria" (location circumstance of the
/// work fact beside "work at" object), schedule "the review moves to room 3B
/// … takes place in room 3B", logistics "pallet damaged at dock 7 … stored at
/// dock 7": a verb edge states the pair's relation, so the circumstance edge
/// of the same pair and polarity is not projected again.
#[test]
fn a_circumstance_beside_a_verb_edge_of_the_same_pair_is_not_projected() {
    for name in ["location", "incident", "organization"] {
        let edges = [circumstance(1, 2, name), edge(1, 2, object(), "work at", 7)];
        assert_eq!(plan(&edges), vec![None, Some(1)], "{name}");
    }
    // Only a circumstance with no verb edge for its pair is projected.
    let edges = [
        circumstance(1, 2, "location"),
        edge(1, 3, object(), "work at", 7),
    ];
    assert_eq!(plan(&edges), vec![Some(0), Some(1)]);
    // A denied verb does not hide an affirmed circumstance.
    let mut denied = edge(1, 2, object(), "return", 7);
    denied.qualification.polarity = AssertionPolarity::Negative;
    let edges = [circumstance(1, 2, "location"), denied];
    assert_eq!(plan(&edges), vec![Some(0), Some(1)]);
}
