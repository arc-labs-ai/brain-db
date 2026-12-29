//! A fact whose subject names several referents ("Priya and Tomasz have a
//! book club call") holds of each of them: every referent files the fact's
//! statement and reaches the fact's participants, so the fact is found from
//! any of them.

use super::liveness::{citation, vocabulary, FixtureExtraction};
use super::own_account::statements;
use super::*;
use crate::tables::relation::relation_from_metadata;
use brain_core::nodes::assertion::Modality as RelationModality;
use brain_core::nodes::assertion_derivation::{
    CandidateRole, CandidateSlot, CitationRef, ProposedTime, ProposedTimeUse,
};
use brain_core::nodes::{AssertionTime, StructuralSlot, Zone};
use brain_core::time::{RecurrenceRule, TimePrecision, ZoneOffset};
use brain_core::{StatedTime, Statement, StatementObject, SubjectRef};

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

fn role(slot: StructuralSlot, value: CandidateSlot) -> CandidateRole {
    CandidateRole::Slot { slot, value }
}

/// The time circumstance "every first Monday of the month" and the like: a
/// repeating time with no value, cited at `quote`.
fn repeating(text: &str, quote: &str, rule: &str) -> CandidateRole {
    let span = citation(text, quote);
    let time = AssertionTime::new(
        Some(quote.into()),
        Some(span),
        None,
        TimePrecision::Unknown,
        Zone::Offset(ZoneOffset::UTC),
        false,
        None,
    )
    .unwrap()
    .with_rule(RecurrenceRule::parse(rule).unwrap())
    .unwrap();
    role(
        StructuralSlot::Time,
        CandidateSlot::Time(Box::new(
            ProposedTime::new(
                time,
                ProposedTimeUse::Standalone,
                Some(CitationRef::Text(span)),
            )
            .unwrap(),
        )),
    )
}

/// The canonical name of every entity, by id.
fn names(db: &crate::MetadataDb) -> impl Fn(EntityId) -> String + '_ {
    move |id| {
        let read = db.read_txn().unwrap();
        crate::entity::ops::entity_get(&read, &keys(), id)
            .unwrap()
            .and_then(|entity| entity.canonical_name)
            .unwrap_or_default()
    }
}

/// Every statement as (subject, object) names.
fn statement_pairs(db: &crate::MetadataDb) -> Vec<(String, String)> {
    let name = names(db);
    let mut pairs: Vec<_> = statements(db)
        .iter()
        .map(|statement| {
            let SubjectRef::Entity(subject) = statement.subject else {
                panic!("an entity subject");
            };
            let object = match &statement.object {
                StatementObject::Entity(id) => name(*id),
                other => format!("{other:?}"),
            };
            (name(subject), object)
        })
        .collect();
    pairs.sort();
    pairs
}

/// Every relation as (from, to) names.
fn relation_pairs(db: &crate::MetadataDb) -> Vec<(String, String)> {
    let name = names(db);
    let mut pairs: Vec<_> = relations(db)
        .iter()
        .map(|relation| (name(relation.from_entity), name(relation.to_entity)))
        .collect();
    pairs.sort();
    pairs
}

fn pairs(want: &[(&str, &str)]) -> Vec<(String, String)> {
    let mut pairs: Vec<_> = want
        .iter()
        .map(|(from, to)| ((*from).to_owned(), (*to).to_owned()))
        .collect();
    pairs.sort();
    pairs
}

/// One event two referents share, with what it is about.
struct Shared {
    text: &'static str,
    verb: &'static str,
    subjects: [(&'static str, &'static str); 2],
    object: (&'static str, &'static str),
}

/// Social calendar, clinic and logistics: each referent of a coordinated
/// subject files the event's statement and reaches what it is about, and the
/// first reaches the second as a participant of the same event.
#[test]
fn a_coordinated_subject_event_links_every_participant() {
    let domains = [
        Shared {
            text: "Priya and Tomasz joined the book club call.",
            verb: "joined",
            subjects: [("Priya", "person"), ("Tomasz", "person")],
            object: ("book club call", "thing"),
        },
        Shared {
            text: "Dr. Imani and Nurse Okafor examined Kai Moreno.",
            verb: "examined",
            subjects: [("Dr. Imani", "person"), ("Nurse Okafor", "person")],
            object: ("Kai Moreno", "person"),
        },
        Shared {
            text: "FreightCo and Rail Nord shipped Lot B12-7.",
            verb: "shipped",
            subjects: [("FreightCo", "organization"), ("Rail Nord", "organization")],
            object: ("Lot B12-7", "thing"),
        },
    ];
    for domain in &domains {
        let (_dir, db, first) = fixture();
        let schema = vocabulary(&db);
        let [left, right] = domain.subjects;
        let mut input = FixtureExtraction::new(&schema, domain.text, &[left, right, domain.object]);
        let roles = vec![
            role(StructuralSlot::Subject, input.finding(left.0)),
            role(StructuralSlot::Subject, input.finding(right.0)),
            role(StructuralSlot::Object, input.finding(domain.object.0)),
        ];
        input.push(AssertionKind::Event, domain.verb, roles, Vec::new(), None);
        input.publish(&db, first, 10);

        let object = domain.object.0;
        assert_eq!(
            statement_pairs(&db),
            pairs(&[(left.0, object), (right.0, object)]),
            "{}",
            domain.text
        );
        assert_eq!(
            relation_pairs(&db),
            pairs(&[(left.0, object), (right.0, object), (left.0, right.0)]),
            "{}",
            domain.text
        );
        let shared: Vec<Statement> = statements(&db);
        assert_eq!(
            shared[0].predicate, shared[1].predicate,
            "{}: one predicate for every participant",
            domain.text
        );
    }
}

/// Book club, physiotherapy and a maintenance window: a recurring activity
/// two referents share is filed for both, each statement keeping the rule it
/// repeats by and each edge reading as habitual.
#[test]
fn a_recurring_shared_activity_links_both_and_keeps_its_rule() {
    let domains = [
        (
            "Priya and Tomasz have a book club call every first Monday of the month.",
            "have",
            [("Priya", "person"), ("Tomasz", "person")],
            ("book club call", "thing"),
            "every first Monday of the month",
            "FREQ=MONTHLY;BYDAY=1MO",
        ),
        (
            "Kai Moreno and Lena Diaz attend physiotherapy every other Wednesday.",
            "attend",
            [("Kai Moreno", "person"), ("Lena Diaz", "person")],
            ("physiotherapy", "thing"),
            "every other Wednesday",
            "FREQ=WEEKLY;INTERVAL=2;BYDAY=WE",
        ),
        (
            "Pump P-7 and Pump P-8 enter the maintenance window on the last Friday of each month.",
            "enter",
            [("Pump P-7", "thing"), ("Pump P-8", "thing")],
            ("maintenance window", "thing"),
            "on the last Friday of each month",
            "FREQ=MONTHLY;BYDAY=-1FR",
        ),
    ];
    for (text, verb, [left, right], object, when, rule) in domains {
        let (_dir, db, first) = fixture();
        let schema = vocabulary(&db);
        let mut input = FixtureExtraction::new(&schema, text, &[left, right, object]).recurring();
        let roles = vec![
            role(StructuralSlot::Subject, input.finding(left.0)),
            role(StructuralSlot::Subject, input.finding(right.0)),
            role(StructuralSlot::Object, input.finding(object.0)),
        ];
        let circumstances = vec![repeating(text, when, rule)];
        input.push(AssertionKind::Event, verb, roles, circumstances, None);
        input.publish(&db, first, 10);

        assert_eq!(
            statement_pairs(&db),
            pairs(&[(left.0, object.0), (right.0, object.0)]),
            "{text}"
        );
        let rule = StatedTime::recurring(&RecurrenceRule::parse(rule).unwrap());
        for statement in statements(&db) {
            assert_eq!(statement.event_time.as_ref(), Some(&rule), "{text}");
        }
        assert_eq!(
            relation_pairs(&db),
            pairs(&[(left.0, object.0), (right.0, object.0), (left.0, right.0)]),
            "{text}"
        );
        assert!(
            relations(&db)
                .iter()
                .all(|edge| edge.modality == RelationModality::Habitual),
            "{text}"
        );
    }
}

/// A marriage, a merger and a handshake stated with no object: each referent
/// of the coordinated subject holds the fact with the other as its value,
/// and the pair is one relation.
#[test]
fn a_coordinated_subject_with_no_object_relates_its_referents() {
    let domains = [
        ("Ana and Kai married.", "married", ["Ana", "Kai"], "person"),
        (
            "Novum Ltd and Vega Labs merged.",
            "merged",
            ["Novum Ltd", "Vega Labs"],
            "organization",
        ),
        (
            "Pump P-7 and Pump P-8 synchronised.",
            "synchronised",
            ["Pump P-7", "Pump P-8"],
            "thing",
        ),
    ];
    for (text, verb, [left, right], kind) in domains {
        let (_dir, db, first) = fixture();
        let schema = vocabulary(&db);
        let mut input = FixtureExtraction::new(&schema, text, &[(left, kind), (right, kind)]);
        let roles = vec![
            role(StructuralSlot::Subject, input.finding(left)),
            role(StructuralSlot::Subject, input.finding(right)),
        ];
        input.push(AssertionKind::Event, verb, roles, Vec::new(), None);
        input.publish(&db, first, 10);

        assert_eq!(
            statement_pairs(&db),
            pairs(&[(left, right), (right, left)]),
            "{text}"
        );
        assert_eq!(relation_pairs(&db), pairs(&[(left, right)]), "{text}");
    }
}

/// Social calendar, clinic and logistics with one referent as subject: one
/// statement and one edge, as before any subject was shared.
#[test]
fn a_single_participant_event_files_one_statement_and_one_edge() {
    let domains = [
        (
            "Priya joined the book club call.",
            "joined",
            ("Priya", "person"),
            ("book club call", "thing"),
        ),
        (
            "Dr. Imani examined Kai Moreno.",
            "examined",
            ("Dr. Imani", "person"),
            ("Kai Moreno", "person"),
        ),
        (
            "FreightCo shipped Lot B12-7.",
            "shipped",
            ("FreightCo", "organization"),
            ("Lot B12-7", "thing"),
        ),
    ];
    for (text, verb, subject, object) in domains {
        let (_dir, db, first) = fixture();
        let schema = vocabulary(&db);
        let mut input = FixtureExtraction::new(&schema, text, &[subject, object]);
        let roles = vec![
            role(StructuralSlot::Subject, input.finding(subject.0)),
            role(StructuralSlot::Object, input.finding(object.0)),
        ];
        input.push(AssertionKind::Event, verb, roles, Vec::new(), None);
        input.publish(&db, first, 10);

        assert_eq!(
            statement_pairs(&db),
            pairs(&[(subject.0, object.0)]),
            "{text}"
        );
        assert_eq!(
            relation_pairs(&db),
            pairs(&[(subject.0, object.0)]),
            "{text}"
        );
    }
}
