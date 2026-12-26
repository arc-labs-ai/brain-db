//! A memory's derived texts are what its derivation states about it beyond
//! its own words: the questions it answers, the classes of the entities its
//! live facts bind and the words of those facts' relations. The names its
//! facts bind are its own words and are not repeated.

use super::liveness::{vocabulary, FixtureExtraction};
use super::*;
use crate::space_derivation::hype::{replace_hype_questions, HypeQuestion};
use crate::tables::statement::{statement_from_metadata, OpenStatementRows};
use brain_core::nodes::assertion_derivation::AnsweredQuestion;
use brain_core::nodes::AssertionKind;

fn bound_object(db: &crate::MetadataDb, memory_id: MemoryId) -> EntityId {
    let read = db.read_txn().unwrap();
    let statements = memory_evidenced_statements(&read, scope(), memory_id).unwrap();
    let rows = read.open_statement_rows().unwrap();
    statements
        .into_iter()
        .filter_map(|id| rows.get(id.to_bytes()).unwrap().map(|row| row.value()))
        .filter_map(|row| statement_from_metadata(&row))
        .find_map(|statement| match statement.object {
            StatementObject::Entity(entity) => Some(entity),
            _ => None,
        })
        .expect("the fact binds its object")
}

#[test]
fn a_memory_derives_its_answered_questions_and_its_facts_class_and_relation_words() {
    for (text, surface, names, class, question) in [
        (
            "Joanna Reyes adopted Rex.",
            "adopted",
            [("Joanna Reyes", "person"), ("Rex", "thing")],
            "pet",
            "Which animal joined the household?",
        ),
        (
            "Dr. Okafor prescribed Amoxil.",
            "prescribed",
            [("Dr. Okafor", "person"), ("Amoxil", "thing")],
            "antibiotic",
            "What treatment began this week?",
        ),
    ] {
        let (_dir, db, memory_id) = fixture();
        let vocabulary = vocabulary(&db);
        let mut input = FixtureExtraction::new(&vocabulary, text, &names);
        input.candidate(AssertionKind::Event, surface, &[names[0].0, names[1].0]);
        input.publish(&db, memory_id, 2);
        let answered = AnsweredQuestion::new(
            question,
            brain_core::time::Span::new(0, text.len() as u32).unwrap(),
        )
        .unwrap();
        let txn = db.write_txn().unwrap();
        replace_hype_questions(
            &txn,
            identity(),
            scope(),
            memory_id,
            text,
            Some(SUBJECT),
            &keys(),
            &[HypeQuestion::new(&answered, None)],
        )
        .unwrap();
        txn.commit().unwrap();

        let object = bound_object(&db, memory_id);
        let txn = db.write_txn().unwrap();
        let tag = ClassEffect {
            entity: object,
            class: class.into(),
        };
        tag_entity_classes(
            &txn,
            scope(),
            std::iter::once(&tag),
            brain_core::derivation_order::OriginKey::new(1).unwrap(),
            AT,
        )
        .unwrap();
        txn.commit().unwrap();

        let read = db.read_txn().unwrap();
        let derived = source_derived_texts(&read, identity(), scope(), &keys(), memory_id)
            .unwrap()
            .into_texts();
        assert!(
            derived.iter().any(|text| text == question),
            "{text}: {derived:?}"
        );
        assert!(
            derived.iter().any(|text| text == class),
            "{text}: {derived:?}"
        );
        assert!(
            derived.iter().any(|text| text.contains(surface)),
            "{text}: the relation's words are derived: {derived:?}"
        );
        for (name, _) in names {
            assert!(
                !derived.iter().any(|text| text == name),
                "{text}: a bound name is the memory's own words: {derived:?}"
            );
        }
    }
}

#[test]
fn a_memory_the_records_do_not_hold_derives_nothing() {
    let (_dir, db, memory_id) = fixture();
    let vocabulary = vocabulary(&db);
    let names = [("Joanna Reyes", "person"), ("Rex", "thing")];
    let mut input = FixtureExtraction::new(&vocabulary, "Joanna Reyes adopted Rex.", &names);
    input.candidate(AssertionKind::Event, "adopted", &["Joanna Reyes", "Rex"]);
    input.publish(&db, memory_id, 2);
    let read = db.read_txn().unwrap();
    assert!(
        !source_derived_texts(&read, identity(), scope(), &keys(), memory_id)
            .unwrap()
            .texts()
            .is_empty()
    );
    let other = MemoryId::pack(NAMESPACE.raw(), 99, 1);
    assert!(
        source_derived_texts(&read, identity(), scope(), &keys(), other)
            .unwrap()
            .texts()
            .is_empty()
    );
}
