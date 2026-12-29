//! A fact files a claim only when the source states it and an entity holds
//! it: a fact the composer labels asked files an assertion-qualified edge
//! without a claim or holding. An asserted fact
//! whose subject nobody fills files no claim and is counted as unbound on the
//! memory's derivation receipt. A fact only stated as possible or advised
//! files a modal claim; content the source itself presents as what happened
//! files its claim while content an agent reports files none; every value a
//! fact states for its subject files a claim; and each check that keeps a
//! fact from filing a claim is counted.

use super::liveness::{citation, vocabulary, FixtureExtraction};
use super::own_account::{cites, statements};
use super::*;
use crate::tables::relation::relation_from_metadata;
use brain_core::derivation_timing::{claims_refused_total, ClaimRefusal};
use brain_core::nodes::assertion_derivation::{
    CandidateCitation, CandidateRef, CandidateRole, CandidateSlot, CitationRef,
};
use brain_core::nodes::{Modality, StructuralSlot};
use brain_core::truth::ClaimModality;

/// The receipt and the claims citing the memory after `input` is committed.
fn committed(
    db: &crate::MetadataDb,
    memory_id: MemoryId,
    input: FixtureExtraction<'_>,
) -> (DerivedCounts, usize) {
    let applied = commit(db, &input.prepare(db, memory_id, AT), 9).unwrap();
    let SpaceDerivationOutcome::Applied(receipt) = *applied.outcome() else {
        panic!("the first apply writes rows");
    };
    let claims = statements(db)
        .iter()
        .filter(|statement| cites(statement, memory_id))
        .count();
    (receipt.counts(), claims)
}

/// The current relations of the space.
fn relations(db: &crate::MetadataDb) -> usize {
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
        .count()
}

/// The modalities of the memory's stored assertions, read back.
fn stored_modalities(db: &crate::MetadataDb, memory_id: MemoryId, text: &str) -> Vec<Modality> {
    let rtxn = db.read_txn().unwrap();
    let (_, rows) = SpaceAssertionTable::for_generation(identity(), NAMESPACE, &keys())
        .read(&rtxn, memory_id, Some(SUBJECT), text)
        .unwrap()
        .expect("the memory's assertion set is stored");
    rows.assertions()
        .iter()
        .map(|assertion| assertion.modality())
        .collect()
}

/// Two named referents of a fact, each with its detection label.
type Names = [(&'static str, &'static str); 2];

/// A question in a clinical, a contract and a project record, each written
/// without a question mark: its words alone carry the asking.
const ASKED: [(&str, &str, Names); 3] = [
    (
        "Did Alice Johnson repay Loan 7",
        "repay",
        [("Alice Johnson", "person"), ("Loan 7", "thing")],
    ),
    (
        "Ravi Kumar empezó la Amlodipina",
        "empezó",
        [("Ravi Kumar", "person"), ("Amlodipina", "thing")],
    ),
    (
        "田中さんは契約7を更新しましたか",
        "更新",
        [("田中さん", "person"), ("契約7", "thing")],
    ),
];

#[test]
fn a_fact_labelled_asked_keeps_its_typed_edge_without_filing_a_claim_or_holding() {
    for (text, surface, names) in ASKED {
        let (_dir, db, memory_id) = fixture();
        let vocabulary = vocabulary(&db);
        let mut input =
            FixtureExtraction::new(&vocabulary, text, &names).with_modality(Modality::Asked);
        input.candidate(AssertionKind::Event, surface, &[names[0].0, names[1].0]);
        let (counts, claims) = committed(&db, memory_id, input);
        assert_eq!(claims, 0, "{text}: a question states nothing: {counts:?}");
        assert_eq!(counts.statements, 0, "{text}: {counts:?}");
        assert_eq!(
            counts.claims_unbound, 0,
            "{text}: an asked fact is not unbound"
        );
        assert_eq!(
            relations(&db),
            1,
            "{text}: retain the queried role bindings"
        );
        let txn = db.read_txn().unwrap();
        let table = txn.open_table(RELATION_METADATA_TABLE).unwrap();
        let (edge, row) = table.iter().unwrap().next().unwrap().unwrap();
        let relation = relation_from_metadata(RelationId::from_bytes(edge.value()), &row.value());
        assert_eq!(
            brain_protocol::ops::relation::typed_relation_qualification(
                relation.polarity,
                relation.modality
            )
            .modality,
            Modality::Asked
        );
        assert_eq!(
            stored_modalities(&db, memory_id, text),
            [Modality::Asked],
            "{text}: the asked assertion stays stored"
        );
    }
}

#[test]
fn the_same_fact_labelled_actual_files_its_claim_and_its_edge() {
    for (text, surface, names) in ASKED {
        let (_dir, db, memory_id) = fixture();
        let vocabulary = vocabulary(&db);
        let mut input = FixtureExtraction::new(&vocabulary, text, &names);
        input.candidate(AssertionKind::Event, surface, &[names[0].0, names[1].0]);
        let (counts, claims) = committed(&db, memory_id, input);
        assert!(claims > 0, "{text}: {counts:?}");
        assert_eq!(relations(&db), 1, "{text}");
        assert_eq!(stored_modalities(&db, memory_id, text), [Modality::Actual]);
    }
}

#[test]
fn an_asserted_fact_ending_in_a_question_mark_files_its_claim() {
    for (text, surface, names) in [
        (
            "Neria Lopez filed Report 9 titled Who pays?",
            "filed",
            [("Neria Lopez", "person"), ("Report 9", "thing")],
        ),
        (
            "Acme Corp signed Contract 7 with the clause \"Who pays?\"",
            "signed",
            [("Acme Corp", "organization"), ("Contract 7", "thing")],
        ),
    ] {
        let (_dir, db, memory_id) = fixture();
        let vocabulary = vocabulary(&db);
        let mut input = FixtureExtraction::new(&vocabulary, text, &names);
        input.candidate(AssertionKind::Event, surface, &[names[0].0, names[1].0]);
        let (counts, claims) = committed(&db, memory_id, input);
        assert!(
            claims > 0,
            "{text}: a stated fact files its claim: {counts:?}"
        );
        assert_eq!(relations(&db), 1, "{text}");
    }
}

#[test]
fn an_asserted_fact_with_no_bound_subject_files_no_claim_and_counts_as_unbound() {
    let (_dir, db, memory_id) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Paid the rent, and Alice Johnson repaid the loan.";
    let mut input = FixtureExtraction::new(&vocabulary, text, &[("Alice Johnson", "person")]);
    let rent = input.slot_role(StructuralSlot::Object, "the rent");
    input.push(AssertionKind::Event, "Paid", vec![rent], Vec::new(), None);
    input.candidate(
        AssertionKind::Event,
        "repaid",
        &["Alice Johnson", "the loan"],
    );
    let (counts, claims) = committed(&db, memory_id, input);
    assert_eq!(counts.claims_unbound, 1, "{counts:?}");
    assert_eq!(claims, 1, "only the bound fact files a claim: {counts:?}");
    assert_eq!(counts.statements, 1, "{counts:?}");
}

#[test]
fn a_receipt_keeps_its_unbound_count_when_read_back() {
    let (_dir, db, memory_id) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Paid the rent.";
    let mut input = FixtureExtraction::new(&vocabulary, text, &[]);
    let rent = input.slot_role(StructuralSlot::Object, "the rent");
    input.push(AssertionKind::Event, "Paid", vec![rent], Vec::new(), None);
    let derivation = input.prepare(&db, memory_id, AT);
    commit(&db, &derivation, 9).unwrap();
    let repeated = commit(&db, &derivation, 9).unwrap();
    let SpaceDerivationOutcome::ExactRepeat(receipt) = *repeated.outcome() else {
        panic!(
            "the same record is an exact repeat: {:?}",
            repeated.outcome()
        );
    };
    assert_eq!(receipt.counts().claims_unbound, 1);
}

/// The claims citing the memory, read back.
fn claims_of(db: &crate::MetadataDb, memory_id: MemoryId) -> Vec<Statement> {
    statements(db)
        .into_iter()
        .filter(|statement| cites(statement, memory_id))
        .collect()
}

fn text_of(statement: &Statement) -> Option<&str> {
    match &statement.object {
        StatementObject::Value(StatementValue::Text(text)) => Some(text),
        _ => None,
    }
}

/// Clinical note, project log and household chat: content the source itself
/// presents as what happened inside a frame no agent holds files its own
/// claim, while the same content someone reports stays inside the report,
/// files none and is counted as nested.
#[test]
fn content_a_frame_no_agent_holds_files_its_claim_and_an_agents_report_files_none() {
    for (text, frame, holder, content, told, sense, value) in [
        (
            "It turned out Neria Lopez had a benign biopsy.",
            "turned out",
            None,
            "Neria Lopez had a benign biopsy",
            "Neria Lopez",
            "had",
            "a benign biopsy",
        ),
        (
            "Priya Nair says Neria Lopez had a benign biopsy.",
            "says",
            Some("Priya Nair"),
            "Neria Lopez had a benign biopsy",
            "Neria Lopez",
            "had",
            "a benign biopsy",
        ),
        (
            "Something great happened: Omar Haddad taught a weaving class.",
            "happened",
            None,
            "Omar Haddad taught a weaving class",
            "Omar Haddad",
            "taught",
            "a weaving class",
        ),
    ] {
        let mut names = vec![(told, "person")];
        names.extend(holder.map(|holder| (holder, "person")));
        let (_dir, db, memory_id) = fixture();
        let vocabulary = vocabulary(&db);
        let mut input = FixtureExtraction::new(&vocabulary, text, &names);
        let mut frame_roles: Vec<CandidateRole> = holder
            .map(|holder| input.slot_role(StructuralSlot::Subject, holder))
            .into_iter()
            .collect();
        frame_roles.push(CandidateRole::Content {
            value: CandidateSlot::Assertion {
                target: CandidateRef::Local(2),
                citation: CandidateCitation::Quote(CitationRef::Text(citation(text, content))),
            },
            question: None,
        });
        input.push(AssertionKind::Event, frame, frame_roles, Vec::new(), None);
        let told_roles = vec![
            input.slot_role(StructuralSlot::Subject, told),
            input.slot_role(StructuralSlot::Object, value),
        ];
        input.push(AssertionKind::Event, sense, told_roles, Vec::new(), None);
        let nested_before = claims_refused_total(ClaimRefusal::Nested);
        commit(&db, &input.prepare(&db, memory_id, AT), 9).unwrap();
        let claims = claims_of(&db, memory_id);
        let stored = claims.iter().any(|claim| text_of(claim) == Some(value));
        assert_eq!(stored, holder.is_none(), "{text}: {claims:?}");
        if holder.is_some() {
            assert!(
                claims_refused_total(ClaimRefusal::Nested) > nested_before,
                "{text}: the reported content is counted"
            );
        }
    }
}

/// Clinical note, contract and household chat: a fact only advised or
/// possible files a claim that carries its modality.
#[test]
fn an_advised_or_possible_fact_files_a_claim_carrying_its_modality() {
    for (text, surface, names, modality, claimed) in [
        (
            "Ravi Kumar should start Amlodipina",
            "start",
            [("Ravi Kumar", "person"), ("Amlodipina", "thing")],
            Modality::Recommended,
            ClaimModality::Recommended,
        ),
        (
            "Acme Corp might renew Contract 7",
            "renew",
            [("Acme Corp", "organization"), ("Contract 7", "thing")],
            Modality::Possible,
            ClaimModality::Possible,
        ),
    ] {
        let (_dir, db, memory_id) = fixture();
        let vocabulary = vocabulary(&db);
        let mut input = FixtureExtraction::new(&vocabulary, text, &names).with_modality(modality);
        input.candidate(AssertionKind::Event, surface, &[names[0].0, names[1].0]);
        let (counts, _) = committed(&db, memory_id, input);
        let claims = claims_of(&db, memory_id);
        assert_eq!(claims.len(), 1, "{text}: {counts:?}");
        assert_eq!(claims[0].modality, claimed, "{text}");
        assert!(!claims[0].modality.is_asserted(), "{text}");
    }
}

/// An asserted fact whose subject nobody fills files no claim, so it never
/// supports anything, yet its words stay searchable through the fact's own
/// search document, which names no claim.
#[test]
fn an_unbound_fact_is_searchable_by_its_words_and_supports_no_claim() {
    let (_dir, db, memory_id) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Paid the rent.";
    let mut input = FixtureExtraction::new(&vocabulary, text, &[]);
    let rent = input.slot_role(StructuralSlot::Object, "the rent");
    input.push(AssertionKind::Event, "Paid", vec![rent], Vec::new(), None);
    let unbound_before = claims_refused_total(ClaimRefusal::Unbound);
    let applied = commit(&db, &input.prepare(&db, memory_id, AT), 9).unwrap();
    assert!(claims_of(&db, memory_id).is_empty());
    let document = applied
        .search_documents()
        .iter()
        .find(|document| document.text().contains("the rent"))
        .expect("the fact's words are searchable");
    assert!(document.facts().is_empty(), "no claim supports it");
    assert!(claims_refused_total(ClaimRefusal::Unbound) > unbound_before);
}

/// Contract, clinical and household records: a fact stating an object and a
/// recipient files a claim for each.
#[test]
fn a_fact_with_an_object_and_a_recipient_files_a_claim_for_each() {
    for (text, surface, subject, object, recipient) in [
        (
            "Jivara Rivera submitted Manuscript 4 to Film Contest 9.",
            "submitted",
            "Jivara Rivera",
            "Manuscript 4",
            "Film Contest 9",
        ),
        (
            "Dr. Chen sent Lab Panel 3 to Ravi Kumar.",
            "sent",
            "Dr. Chen",
            "Lab Panel 3",
            "Ravi Kumar",
        ),
    ] {
        let names = [
            (subject, "person"),
            (object, "thing"),
            (recipient, "person"),
        ];
        let (_dir, db, memory_id) = fixture();
        let vocabulary = vocabulary(&db);
        let mut input = FixtureExtraction::new(&vocabulary, text, &names);
        let roles = vec![
            input.slot_role(StructuralSlot::Subject, subject),
            input.slot_role(StructuralSlot::Object, object),
            input.slot_role(StructuralSlot::Recipient, recipient),
        ];
        input.push(AssertionKind::Event, surface, roles, Vec::new(), None);
        let (counts, _) = committed(&db, memory_id, input);
        let claims = claims_of(&db, memory_id);
        assert_eq!(claims.len(), 2, "{text}: {counts:?} {claims:?}");
        assert_eq!(claims[0].subject, claims[1].subject, "{text}");
        assert_eq!(claims[0].predicate, claims[1].predicate, "{text}");
        assert!(
            claims
                .iter()
                .all(|claim| matches!(claim.object, StatementObject::Entity(_))),
            "{text}: {claims:?}"
        );
        assert_ne!(claims[0].object, claims[1].object, "{text}");
    }
}

/// A question and a fact stating no value for its bound subject are each
/// counted by the check that refused them.
#[test]
fn every_refused_fact_is_counted_by_its_check() {
    let (_dir, db, memory_id) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Did Alice Johnson repay Loan 7";
    let names = [("Alice Johnson", "person"), ("Loan 7", "thing")];
    let mut input =
        FixtureExtraction::new(&vocabulary, text, &names).with_modality(Modality::Asked);
    input.candidate(AssertionKind::Event, "repay", &["Alice Johnson", "Loan 7"]);
    let asked_before = claims_refused_total(ClaimRefusal::Asked);
    committed(&db, memory_id, input);
    assert!(claims_refused_total(ClaimRefusal::Asked) > asked_before);

    let (_dir, db, memory_id) = fixture();
    let walked = super::liveness::vocabulary(&db);
    let text = "Velk Walker walked.";
    let mut input = FixtureExtraction::new(&walked, text, &[("Velk Walker", "person")]);
    input.candidate(AssertionKind::Event, "walked", &["Velk Walker"]);
    let valueless_before = claims_refused_total(ClaimRefusal::Valueless);
    let (_, claims) = committed(&db, memory_id, input);
    assert_eq!(claims, 0, "a walk with no value files no claim");
    assert!(claims_refused_total(ClaimRefusal::Valueless) > valueless_before);
}
