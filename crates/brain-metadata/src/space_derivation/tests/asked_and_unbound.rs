//! A fact files a claim only when the source states it and an entity holds
//! it: a fact the composer labels asked states nothing, so it files no claim,
//! holding or edge while its assertion stays stored, and an asserted fact
//! whose subject nobody fills files no claim and is counted as unbound on the
//! memory's derivation receipt.

use super::liveness::{vocabulary, FixtureExtraction};
use super::own_account::{cites, statements};
use super::*;
use crate::tables::relation::relation_from_metadata;
use brain_core::nodes::{Modality, StructuralSlot};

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
fn a_fact_labelled_asked_files_no_claim_holding_or_edge_and_its_assertion_stays_stored() {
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
        assert_eq!(relations(&db), 0, "{text}: a question links nothing");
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
            "Maria Lopez filed Report 9 titled Who pays?",
            "filed",
            [("Maria Lopez", "person"), ("Report 9", "thing")],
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
