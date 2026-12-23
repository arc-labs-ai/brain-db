//! A fact files a claim only when the source states it and an entity holds
//! it: a fact cited from a question asserts nothing, and an asserted fact
//! whose subject nobody fills files no claim and is counted as unbound on
//! the memory's derivation receipt.

use super::liveness::{vocabulary, FixtureExtraction};
use super::own_account::{cites, statements};
use super::*;
use brain_core::nodes::StructuralSlot;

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

#[test]
fn a_fact_cited_from_a_question_files_no_claim() {
    let (_dir, db, memory_id) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Did Alice Johnson repay the loan?";
    let mut input = FixtureExtraction::new(&vocabulary, text, &[("Alice Johnson", "person")]);
    input.candidate(
        AssertionKind::Event,
        "repay",
        &["Alice Johnson", "the loan"],
    );
    let (counts, claims) = committed(&db, memory_id, input);
    assert_eq!(claims, 0, "a question states nothing: {counts:?}");
    assert_eq!(counts.statements, 0, "{counts:?}");
    assert_eq!(counts.claims_unbound, 0, "an asked fact is not unbound");
}

#[test]
fn the_same_fact_stated_files_its_claim() {
    let (_dir, db, memory_id) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Alice Johnson repaid the loan.";
    let mut input = FixtureExtraction::new(&vocabulary, text, &[("Alice Johnson", "person")]);
    input.candidate(
        AssertionKind::Event,
        "repaid",
        &["Alice Johnson", "the loan"],
    );
    let (counts, claims) = committed(&db, memory_id, input);
    assert_eq!(claims, 1, "{counts:?}");
    assert_eq!(counts.claims_unbound, 0, "{counts:?}");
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
