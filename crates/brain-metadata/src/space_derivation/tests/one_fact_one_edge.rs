//! One referent, one entity; one fact, one edge; reciprocal predicates read
//! both ways; one start for present-tense claims — as a memory's facts
//! project into the graph.

use super::liveness::{citation, vocabulary, FixtureExtraction};
use super::*;
use crate::tables::relation::relation_from_metadata;
use brain_core::nodes::assertion_derivation::{
    CandidateEntity, CandidateEntityRef, CandidateRole, CandidateSlot, NamedMention,
};
use brain_core::nodes::{Modality, PropertyValues, StateProperty, StructuralSlot};

fn relations(db: &crate::MetadataDb) -> Vec<brain_core::Relation> {
    let read = db.read_txn().unwrap();
    let table = read.open_table(RELATION_METADATA_TABLE).unwrap();
    table
        .iter()
        .unwrap()
        .map(|entry| {
            let (id, row) = entry.unwrap();
            relation_from_metadata(RelationId::from_bytes(id.value()), &row.value())
        })
        .filter(|relation| !relation.tombstoned && relation.superseded_by.is_none())
        .collect()
}

fn subject_role(value: CandidateSlot) -> CandidateRole {
    CandidateRole::Slot {
        slot: StructuralSlot::Subject,
        value,
    }
}

fn object_role(value: CandidateSlot) -> CandidateRole {
    CandidateRole::Slot {
        slot: StructuralSlot::Object,
        value,
    }
}

fn qualifier(label: &str, value: CandidateSlot) -> CandidateRole {
    CandidateRole::Qualifier {
        label: label.into(),
        value,
    }
}

/// One memory, two events at one circumstance, and the noun-phrase
/// association of the same pair.
struct Circumstance {
    text: &'static str,
    subject: (&'static str, &'static str),
    place: (&'static str, &'static str),
    events: [&'static str; 2],
    label: &'static str,
}

/// Sensor log, clinic and legal office: every fact placing the subject at
/// the circumstance, and the association of the pair, are one edge.
#[test]
fn a_memory_placing_its_subject_in_one_circumstance_projects_one_edge() {
    let domains = [
        Circumstance {
            text: "Sensor T-12 in Warehouse B read 37.5 C and rose above the threshold.",
            subject: ("Sensor T-12", "thing"),
            place: ("Warehouse B", "place"),
            events: ["read", "rose"],
            label: "location",
        },
        Circumstance {
            text: "Kai Moreno at Ward 3 was examined and then discharged.",
            subject: ("Kai Moreno", "person"),
            place: ("Ward 3", "place"),
            events: ["examined", "discharged"],
            label: "ward",
        },
        Circumstance {
            text: "Novum Ltd at Lisbon Office signed the lease and paid the deposit.",
            subject: ("Novum Ltd", "organization"),
            place: ("Lisbon Office", "place"),
            events: ["signed", "paid"],
            label: "office",
        },
    ];
    for domain in &domains {
        let (_dir, db, first) = fixture();
        let schema = vocabulary(&db);
        let mut input =
            FixtureExtraction::new(&schema, domain.text, &[domain.subject, domain.place]);
        for event in domain.events {
            let roles = vec![
                subject_role(input.finding(domain.subject.0)),
                qualifier(domain.label, input.finding(domain.place.0)),
            ];
            input.push(AssertionKind::Event, event, roles, Vec::new(), None);
        }
        let roles = vec![
            subject_role(input.finding(domain.subject.0)),
            object_role(input.finding(domain.place.0)),
        ];
        input.push_association(roles);
        input.publish(&db, first, 10);
        let [edge] = relations(&db)
            .try_into()
            .unwrap_or_else(|edges: Vec<_>| panic!("{}: {} edges", domain.label, edges.len()));
        let label = edge.open_label.unwrap();
        assert_eq!(label.text, domain.label);
        assert_eq!(
            label.role.unwrap().slot(),
            GenericRelationSlot::Qualifier,
            "{}",
            domain.label
        );
    }
}

/// Friendship, paired equipment and a business partnership, each stated from
/// one side in one memory and from the other in the next: one relation,
/// readable from both. A directed predicate (reporting line) stays two.
#[test]
fn a_reciprocal_predicate_is_one_relation_stated_from_either_side() {
    let domains = [
        (
            ["Tom is Leah's friend.", "Leah is Tom's friend."],
            "friend",
            ("Tom", "Leah"),
            "person",
        ),
        (
            [
                "Pump P-7 pairs with Pump P-8.",
                "Pump P-8 pairs with Pump P-7.",
            ],
            "pairs",
            ("Pump P-7", "Pump P-8"),
            "thing",
        ),
        (
            [
                "Novum Ltd partners Vega Labs.",
                "Vega Labs partners Novum Ltd.",
            ],
            "partners",
            ("Novum Ltd", "Vega Labs"),
            "organization",
        ),
    ];
    for (texts, surface, (left, right), kind) in domains {
        for symmetric in [true, false] {
            let (_dir, db, first) = fixture();
            seed_memory(&db, memory(2), Some(SUBJECT));
            let schema = vocabulary(&db);
            for (slot, (text, (from, to))) in
                texts.iter().zip([(left, right), (right, left)]).enumerate()
            {
                let input = FixtureExtraction::new(&schema, text, &[(from, kind), (to, kind)]);
                let mut input = if symmetric {
                    input.symmetric_senses()
                } else {
                    input
                };
                input.candidate(AssertionKind::State, surface, &[from, to]);
                let memory_id = if slot == 0 { first } else { memory(2) };
                input.publish(&db, memory_id, 10 + slot as u64);
            }
            let edges = relations(&db);
            if symmetric {
                let [edge] = edges.try_into().unwrap();
                assert!(edge.is_symmetric, "{surface}");
                assert_eq!(edge.evidence, vec![first, memory(2)], "{surface}");
            } else {
                assert_eq!(edges.len(), 2, "{surface}: a directed predicate");
                assert!(edges.iter().all(|edge| !edge.is_symmetric));
            }
        }
    }
}

/// Facilities "Priya manages Warehouse B", HR "Maria Chen leads Acme Corp"
/// and clinic "Ravi Kumar takes Amlodipine", with no time stated: the state
/// holds from the instant it was said, exactly as a stated property value of
/// the same memory does.
#[test]
fn a_present_tense_state_starts_when_it_was_said() {
    const SAID: u64 = 1_765_000_000_123_456_789;
    let domains = [
        (
            "Priya manages Warehouse B.",
            "manages",
            ("Priya", "person"),
            ("Warehouse B", "place"),
        ),
        (
            "Maria Chen leads Acme Corp.",
            "leads",
            ("Maria Chen", "person"),
            ("Acme Corp", "organization"),
        ),
        (
            "Ravi Kumar takes Amlodipine.",
            "takes",
            ("Ravi Kumar", "person"),
            ("Amlodipine", "thing"),
        ),
    ];
    for (text, surface, subject, object) in domains {
        for property in [
            None,
            Some(StateProperty::new(surface, PropertyValues::Many).unwrap()),
        ] {
            let (_dir, db, first) = fixture();
            let schema = vocabulary(&db);
            let mut input = FixtureExtraction::new(&schema, text, &[subject, object]);
            input.ingested_at(SAID);
            let roles = vec![
                subject_role(input.finding(subject.0)),
                object_role(input.finding(object.0)),
            ];
            let stated = property.is_some();
            input.push(AssertionKind::State, surface, roles, Vec::new(), property);
            input.publish(&db, first, 10);
            let [edge] = relations(&db).try_into().unwrap();
            assert_eq!(
                edge.valid_from_unix_nanos,
                Some(SAID),
                "{text} (property: {stated})"
            );
            assert_eq!(edge.valid_to_unix_nanos, None);
        }
    }
}

/// Equipment, aviation and pharmacy: a memory names the referent by its
/// longer name and its bare code; a later memory naming only the code means
/// the same entity.
#[test]
fn a_later_memory_naming_only_the_code_means_the_same_entity() {
    let domains = [
        (
            "Sensor T-12 reads 36.1 C.",
            "Sensor T-12",
            "T-12",
            "T-12 was recalibrated.",
        ),
        (
            "Flight UA-917 lands at 9.",
            "Flight UA-917",
            "UA-917",
            "UA-917 was delayed.",
        ),
        (
            "Lot B12-7 passed release.",
            "Lot B12-7",
            "B12-7",
            "B12-7 was shipped.",
        ),
    ];
    for (first_text, name, code, later_text) in domains {
        let (_dir, db, first) = fixture();
        seed_memory(&db, memory(2), Some(SUBJECT));
        let schema = vocabulary(&db);
        let mut input = FixtureExtraction::new(&schema, first_text, &[(name, "thing")]);
        let CandidateSlot::Entity(mut named) = input.finding(name) else {
            unreachable!()
        };
        named.record_resolved_name(code).unwrap();
        input.push(
            AssertionKind::State,
            first_text.split_whitespace().nth(2).unwrap(),
            vec![subject_role(CandidateSlot::Entity(named))],
            Vec::new(),
            None,
        );
        let (applied, _) = input.publish(&db, first, 10);
        let [entity] = applied.entities() else {
            panic!("{name}: one entity");
        };
        let entity = *entity;

        let mut input = FixtureExtraction::new(&schema, later_text, &[]);
        let mut by_code = CandidateEntity::new(
            CandidateEntityRef::Named(NamedMention {
                span: citation(later_text, code),
                label: None,
            }),
            None,
            false,
        );
        by_code.record_resolved_name(code).unwrap();
        input.push(
            AssertionKind::Event,
            later_text.split_whitespace().nth(2).unwrap(),
            vec![subject_role(CandidateSlot::Entity(by_code))],
            Vec::new(),
            None,
        );
        let (applied, _) = input.publish(&db, memory(2), 11);
        assert_eq!(applied.entities(), [entity], "{code}");
    }
}

/// Contract renewal, a prescription and a trial enrolment, first stated as
/// planned and later as done: one relation whose modality is the later
/// statement's, the earlier kept on record as superseded.
#[test]
fn a_relation_restated_with_another_modality_is_one_relation_with_the_latest_modality() {
    let domains = [
        (
            [
                "Acme Corp plans to renew Contract 7.",
                "Acme Corp did renew Contract 7.",
            ],
            "renew",
            [("Acme Corp", "organization"), ("Contract 7", "thing")],
        ),
        (
            [
                "Ravi Kumar may start Amlodipine.",
                "Ravi Kumar did start Amlodipine.",
            ],
            "start",
            [("Ravi Kumar", "person"), ("Amlodipine", "thing")],
        ),
        (
            ["Site 4 will enrol Cohort A.", "Site 4 did enrol Cohort A."],
            "enrol",
            [("Site 4", "place"), ("Cohort A", "organization")],
        ),
    ];
    for (texts, surface, names) in domains {
        let (_dir, db, first) = fixture();
        seed_memory(&db, memory(2), Some(SUBJECT));
        let schema = vocabulary(&db);
        for (slot, (text, modality)) in texts
            .iter()
            .zip([Modality::Intended, Modality::Actual])
            .enumerate()
        {
            let mut input = FixtureExtraction::new(&schema, text, &names).with_modality(modality);
            input.candidate(AssertionKind::Event, surface, &[names[0].0, names[1].0]);
            let memory_id = if slot == 0 { first } else { memory(2) };
            input.publish(&db, memory_id, 10 + slot as u64);
        }
        let [edge] = relations(&db)
            .try_into()
            .unwrap_or_else(|edges: Vec<_>| panic!("{surface}: {} current edges", edges.len()));
        assert_eq!(
            edge.modality,
            brain_core::nodes::assertion::Modality::Actual,
            "{surface}"
        );
        assert!(
            edge.supersedes.is_some(),
            "{surface}: the plan stays on record"
        );
    }
}

/// Friendship, paired equipment and a partnership: a sealed derivation reads
/// back with each sense's reciprocity as the composer marked it.
#[test]
fn a_sealed_derivation_keeps_whether_each_sense_reads_both_ways() {
    let domains = [
        ("Tom is Leah's friend.", "friend", ["Tom", "Leah"], "person"),
        (
            "Pump P-7 pairs with Pump P-8.",
            "pairs",
            ["Pump P-7", "Pump P-8"],
            "thing",
        ),
        (
            "Novum Ltd partners Vega Labs.",
            "partners",
            ["Novum Ltd", "Vega Labs"],
            "organization",
        ),
    ];
    for (text, surface, names, kind) in domains {
        for symmetric in [true, false] {
            let (_dir, db, first) = fixture();
            let schema = vocabulary(&db);
            let input =
                FixtureExtraction::new(&schema, text, &[(names[0], kind), (names[1], kind)]);
            let mut input = if symmetric {
                input.symmetric_senses()
            } else {
                input
            };
            input.candidate(AssertionKind::State, surface, &names);
            let derivation = input.prepare(&db, first, AT);
            let sealed = derivation.seal_body(&keys()).unwrap();
            let opened = SpaceDerivation::open(
                identity(),
                NAMESPACE,
                derivation.origin(),
                Some(SUBJECT),
                AT,
                DerivationSeal {
                    bytes: &sealed,
                    source_text: Some(text),
                },
                &keys(),
            )
            .unwrap();
            // The sense, reciprocity included, survives the seal.
            assert_eq!(opened, derivation, "{surface}");
        }
    }
}
