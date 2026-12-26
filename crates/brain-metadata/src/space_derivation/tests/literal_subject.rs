//! A fact whose subject is words no entity is bound to files a statement
//! about those words: stored, in the space's lexical and vector text, and
//! returned as the memory's evidence, but never a claim's support. When a
//! later memory binds the same described words to an entity, the statement
//! becomes that entity's claim.

use super::liveness::{vocabulary, FixtureExtraction};
use super::own_account::{cites, statements};
use super::*;
use crate::attribution::{memory_evidence, BoundSubject};
use brain_core::nodes::{AssertionKind, ReferenceLabel};

fn statements_citing(db: &crate::MetadataDb, memory: MemoryId) -> Vec<Statement> {
    statements(db)
        .into_iter()
        .filter(|statement| cites(statement, memory))
        .collect()
}

/// Publishes "The patient's daughter called the ward." with nobody named.
fn daughter_called(db: &crate::MetadataDb, memory: MemoryId) -> SpaceDerivationApplied {
    let vocabulary = vocabulary(db);
    let text = "The patient's daughter called the ward.";
    let mut input = FixtureExtraction::new(&vocabulary, text, &[]);
    input.ingested_at(AT);
    input.candidate(
        AssertionKind::Event,
        "called",
        &["The patient's daughter", "the ward"],
    );
    input.labelled("The patient's daughter", ReferenceLabel::Described);
    commit(db, &input.prepare(db, memory, AT), 10).unwrap()
}

#[test]
fn a_subject_no_entity_is_bound_to_is_stored_and_searchable_but_never_a_claims_support() {
    let (_dir, db, first) = fixture();
    let applied = daughter_called(&db, first);
    let SpaceDerivationOutcome::Applied(receipt) = *applied.outcome() else {
        panic!("the first apply writes rows");
    };
    assert_eq!(
        receipt.counts().claims_unbound,
        0,
        "the fact files a statement, so it is not refused as unbound"
    );

    let [called] = statements_citing(&db, first).try_into().unwrap();
    assert!(matches!(called.subject, SubjectRef::Literal(_)));
    let literal = called.literal_subject.as_ref().expect("the words are kept");
    assert_eq!(literal.words(), "The patient's daughter");
    assert_eq!(literal.label(), Some(ReferenceLabel::Described));
    assert_eq!(
        called.object,
        StatementObject::Value(StatementValue::Text("the ward".into()))
    );

    let documents = applied.into_documents();
    assert!(
        documents.iter().any(|document| document.id == called.id
            && document.subject_name == "The patient's daughter"
            && document.object_text == "the ward"),
        "the lexical document names the subject by its words: {documents:?}"
    );
    let read = db.read_txn().unwrap();
    let embedded = crate::statement::embed_text::render_embed_text(&read, &keys(), &called)
        .expect("a literal subject has embedding text");
    assert!(
        embedded.starts_with("The patient's daughter ") && embedded.ends_with("the ward"),
        "{embedded}"
    );

    let evidence = memory_evidence(
        &read,
        scope(),
        first,
        crate::ReadInstant::at_unix_nanos(AT),
        16,
    )
    .unwrap();
    let [claim] = evidence.claims() else {
        panic!("the statement is the memory's evidence: {evidence:?}");
    };
    assert_eq!(claim.statement(), called.id);
    assert!(
        matches!(claim.subject(), BoundSubject::Unbound(_)),
        "words no entity is bound to support no claim"
    );
    assert_eq!(evidence.bound().count(), 0);
}

#[test]
fn a_later_memory_naming_the_daughter_promotes_the_statement_to_her_entity() {
    let (_dir, db, first) = fixture();
    daughter_called(&db, first);

    let second = memory(2);
    seed_memory(&db, second, Some(SUBJECT));
    let vocabulary = vocabulary(&db);
    let text = "The patient's daughter, Ana Ruiz, signed the consent form.";
    let mut input = FixtureExtraction::new(
        &vocabulary,
        text,
        &[("The patient's daughter", "individual")],
    )
    .with_resolved_subject("Ana Ruiz");
    input.ingested_at(AT + 1);
    input.candidate(
        AssertionKind::Event,
        "signed",
        &["The patient's daughter", "the consent form"],
    );
    input.publish(&db, second, 11);

    let [signed] = statements_citing(&db, second).try_into().unwrap();
    let SubjectRef::Entity(ana) = signed.subject else {
        panic!("the named daughter is an entity: {:?}", signed.subject);
    };
    let [called] = statements_citing(&db, first).try_into().unwrap();
    assert_eq!(called.subject, SubjectRef::Entity(ana));
    assert!(called.literal_subject.is_none());

    let read = db.read_txn().unwrap();
    let evidence = memory_evidence(
        &read,
        scope(),
        first,
        crate::ReadInstant::at_unix_nanos(AT),
        16,
    )
    .unwrap();
    let [claim] = evidence.claims() else {
        panic!("the promoted statement is the memory's evidence: {evidence:?}");
    };
    assert_eq!(claim.bound_entity(), Some(ana));
}

#[test]
fn a_pro_form_subject_stays_literal_when_its_words_are_later_bound() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "He called the ward.";
    let mut input = FixtureExtraction::new(&vocabulary, text, &[]);
    input.ingested_at(AT);
    input.candidate(AssertionKind::Event, "called", &["He", "the ward"]);
    input.labelled("He", ReferenceLabel::ProForm);
    input.publish(&db, first, 10);

    let second = memory(2);
    seed_memory(&db, second, Some(SUBJECT));
    let vocabulary = super::liveness::vocabulary(&db);
    let text = "He, Tomas Berg, signed the consent form.";
    let mut input = FixtureExtraction::new(&vocabulary, text, &[("He", "individual")])
        .with_resolved_subject("Tomas Berg");
    input.ingested_at(AT + 1);
    input.candidate(AssertionKind::Event, "signed", &["He", "the consent form"]);
    input.publish(&db, second, 11);

    let [called] = statements_citing(&db, first).try_into().unwrap();
    assert!(
        matches!(called.subject, SubjectRef::Literal(_)),
        "a pro-form names a different referent in each context"
    );
}

mod property {
    use super::*;
    use crate::attribution::ClaimBinding;
    use proptest::prelude::*;

    fn label() -> impl Strategy<Value = Option<ReferenceLabel>> {
        prop_oneof![
            Just(None),
            Just(Some(ReferenceLabel::Named)),
            Just(Some(ReferenceLabel::Described)),
            Just(Some(ReferenceLabel::ProForm)),
        ]
    }

    /// Words no generated sentence's other words can equal: consonant runs.
    fn words() -> impl Strategy<Value = String> {
        "[b-df-hj-np-tv-z]{4,8}( [b-df-hj-np-tv-z]{4,8}){0,2}"
    }

    fn the_claim(db: &crate::MetadataDb, memory: MemoryId) -> ClaimBinding {
        let read = db.read_txn().unwrap();
        let evidence = memory_evidence(
            &read,
            scope(),
            memory,
            crate::ReadInstant::at_unix_nanos(AT),
            16,
        )
        .unwrap();
        let [claim] = evidence.claims() else {
            panic!("one statement is the memory's evidence: {evidence:?}");
        };
        claim.clone()
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]

        /// Any unbound subject's words file one statement about those words:
        /// not refused as unbound, named by its words in the lexical and the
        /// embedding text, the memory's evidence, and never a claim's
        /// support. A later memory binding the same words, however spelled,
        /// promotes it to the entity exactly when the words are labelled a
        /// name or a description; any other label or other words leave it
        /// literal.
        #[test]
        fn a_literal_subject_is_evidence_never_support_and_is_promoted_only_by_its_words(
            subject in words(),
            label in label(),
            same_words in any::<bool>(),
            shout in any::<bool>(),
        ) {
            let (_dir, db, first) = fixture();
            let vocabulary = vocabulary(&db);
            let text = format!("{subject} called the ward.");
            let mut input = FixtureExtraction::new(&vocabulary, &text, &[]);
            input.ingested_at(AT);
            input.candidate(AssertionKind::Event, "called", &[subject.as_str(), "the ward"]);
            if let Some(label) = label {
                input.labelled(&subject, label);
            }
            let applied = commit(&db, &input.prepare(&db, first, AT), 10).unwrap();
            let SpaceDerivationOutcome::Applied(receipt) = *applied.outcome() else {
                panic!("the first apply writes rows");
            };
            prop_assert_eq!(receipt.counts().claims_unbound, 0);
            let [called] = statements_citing(&db, first).try_into().unwrap();
            prop_assert!(matches!(called.subject, SubjectRef::Literal(_)));
            let literal = called.literal_subject.clone().unwrap();
            prop_assert_eq!(literal.words(), subject.as_str());
            prop_assert_eq!(literal.label(), label);
            let documents = applied.into_documents();
            prop_assert!(documents
                .iter()
                .any(|document| document.id == called.id && document.subject_name == subject));
            {
                let read = db.read_txn().unwrap();
                let embedded =
                    crate::statement::embed_text::render_embed_text(&read, &keys(), &called)
                        .unwrap();
                prop_assert!(embedded.starts_with(&subject));
            }
            let claim = the_claim(&db, first);
            prop_assert_eq!(claim.statement(), called.id);
            prop_assert!(matches!(claim.subject(), BoundSubject::Unbound(_)));

            let bound = match (same_words, shout) {
                (true, true) => subject.to_uppercase(),
                (true, false) => subject.clone(),
                (false, _) => format!("{subject} junior"),
            };
            let second = memory(2);
            seed_memory(&db, second, Some(SUBJECT));
            let vocabulary = super::super::liveness::vocabulary(&db);
            let text = format!("{bound} signed the form.");
            let mut input =
                FixtureExtraction::new(&vocabulary, &text, &[(bound.as_str(), "individual")]);
            input.ingested_at(AT + 1);
            input.candidate(AssertionKind::Event, "signed", &[bound.as_str(), "the form"]);
            input.publish(&db, second, 11);

            let [signed] = statements_citing(&db, second).try_into().unwrap();
            let SubjectRef::Entity(entity) = signed.subject else {
                panic!("the bound words are an entity: {:?}", signed.subject);
            };
            let promoted = same_words
                && matches!(label, Some(ReferenceLabel::Named | ReferenceLabel::Described));
            let [called] = statements_citing(&db, first).try_into().unwrap();
            if promoted {
                prop_assert_eq!(called.subject, SubjectRef::Entity(entity));
                prop_assert!(called.literal_subject.is_none());
                prop_assert_eq!(the_claim(&db, first).bound_entity(), Some(entity));
            } else {
                prop_assert!(matches!(called.subject, SubjectRef::Literal(_)));
                prop_assert_eq!(
                    called.literal_subject.as_ref().map(|literal| literal.words()),
                    Some(subject.as_str())
                );
                prop_assert!(matches!(the_claim(&db, first).subject(), BoundSubject::Unbound(_)));
            }
        }
    }
}
