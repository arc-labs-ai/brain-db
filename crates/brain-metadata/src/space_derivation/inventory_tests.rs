use redb::ReadableDatabase;

use super::{InventoryBudget, InventoryMatch, ScopedRecallInventory};
use crate::schema::predicate::{predicate_intern, predicate_intern_open, ObjectConstraint};
use crate::tables::entity_mention::fixture_entity_keys;
use crate::tables::fresh_db;
use crate::tables::scope::RowScope;
use crate::DeclScope;

const SPACE: [u8; 16] = [0xA1; 16];
const OTHER_SPACE: [u8; 16] = [0xB2; 16];
const T0: u64 = 1_700_000_000_000_000_000;
const PROBES: usize = 16_384;

/// Coin one open predicate per base form in `space`.
fn coin(
    db: &redb::Database,
    space: [u8; 16],
    senses: &[(&str, &str)],
) -> Vec<brain_core::PredicateId> {
    let wtxn = db.begin_write().unwrap();
    let ids = senses
        .iter()
        .map(|(base, definition)| {
            predicate_intern_open(&wtxn, space, base, definition, 7, T0).unwrap()
        })
        .collect();
    wtxn.commit().unwrap();
    ids
}

/// `count` distinct coined predicates, none spelled by an ordinary question word.
fn coined_vocabulary(count: usize) -> Vec<(String, String)> {
    (0..count)
        .map(|n| (format!("relate{n} to"), format!("sense {n}")))
        .collect()
}

fn lookup(
    db: &redb::Database,
    spans: &[&str],
) -> (Vec<InventoryMatch<brain_core::PredicateId>>, usize) {
    let rtxn = db.begin_read().unwrap();
    let keys = fixture_entity_keys();
    let admits_mention = |_: Option<_>, _| true;
    let admits_source = |_: &_| true;
    let inventory = ScopedRecallInventory::new(
        &rtxn,
        RowScope::from_bytes(1, SPACE),
        &keys,
        &admits_mention,
        &admits_source,
    );
    let mut budget = InventoryBudget::new(256, PROBES, 128);
    let found = spans
        .iter()
        .map(|span| inventory.lookup_predicates(span, &mut budget).unwrap())
        .collect();
    (found, PROBES - budget.probes_left())
}

#[test]
fn a_relation_lookup_costs_the_same_few_probes_per_span_however_many_predicates_were_coined() {
    let (_dir, db) = fresh_db_in();
    let vocabulary = coined_vocabulary(300);
    let senses: Vec<(&str, &str)> = vocabulary
        .iter()
        .map(|(base, definition)| (base.as_str(), definition.as_str()))
        .collect();
    coin(&db, SPACE, &senses);
    // A 20-word question has 74 spans of at most four words.
    let words = "when did the two of them first talk about the long trip they planned \
                 to take together after the summer";
    let words: Vec<&str> = words.split_whitespace().collect();
    let mut spans = Vec::new();
    for len in 1..=4 {
        for start in 0..=words.len() - len {
            spans.push(words[start..start + len].join(" "));
        }
    }
    let spans: Vec<&str> = spans.iter().map(String::as_str).collect();
    assert_eq!(spans.len(), 74);

    let (found, probes) = lookup(&db, &spans);
    assert!(found.iter().all(|found| *found == InventoryMatch::Unknown));
    // Reading the declared labels once, then a map probe and one empty key
    // range per span; a scan of the coined labels would charge 300 per span.
    assert!(probes <= 16 + 3 * spans.len(), "{probes} probes");
}

#[test]
fn a_coined_predicate_resolves_by_the_stem_its_span_spells() {
    let (_dir, db) = fresh_db_in();
    let [signed, _] = coin(
        &db,
        SPACE,
        &[
            ("sign up for", "enroll in a course or activity"),
            ("bake", "cook by dry heat in an oven"),
        ],
    )[..] else {
        unreachable!()
    };
    let (found, _) = lookup(
        &db,
        &["sign up for", "sign-up for", "sign up", "signing up for"],
    );
    assert_eq!(
        found,
        [
            InventoryMatch::Unique(signed),
            InventoryMatch::Unique(signed),
            InventoryMatch::Unknown,
            InventoryMatch::Unknown,
        ]
    );
}

#[test]
fn two_senses_of_one_stem_leave_the_relation_ambiguous() {
    let (_dir, db) = fresh_db_in();
    let ids = coin(
        &db,
        SPACE,
        &[
            ("move to", "relocate one's home to a place"),
            ("move to", "transfer an object to a place"),
        ],
    );
    let (found, _) = lookup(&db, &["move to"]);
    let mut expected = ids.clone();
    expected.sort_unstable();
    assert_eq!(found, [InventoryMatch::Ambiguous(expected)]);
}

#[test]
fn a_predicate_coined_in_another_space_names_no_relation_here() {
    let (_dir, db) = fresh_db_in();
    coin(
        &db,
        OTHER_SPACE,
        &[("sign up for", "enroll in a course or activity")],
    );
    let (found, _) = lookup(&db, &["sign up for"]);
    assert_eq!(found, [InventoryMatch::Unknown]);
}

#[test]
fn a_declared_predicate_resolves_by_its_folded_label_with_or_without_its_owner() {
    let (_dir, db) = fresh_db_in();
    let wtxn = db.begin_write().unwrap();
    let declared = predicate_intern(
        &wtxn,
        DeclScope::space("facts", SPACE),
        "Co-Founder_of",
        None,
        ObjectConstraint::ANY,
        1,
        "",
        false,
        1,
    )
    .unwrap();
    wtxn.commit().unwrap();
    coin(
        &db,
        SPACE,
        &coined_vocabulary(50)
            .iter()
            .map(|(base, definition)| (base.as_str(), definition.as_str()))
            .collect::<Vec<_>>(),
    );
    let (found, _) = lookup(&db, &["co founder of", "facts:co-founder of", "founder of"]);
    assert_eq!(
        found,
        [
            InventoryMatch::Unique(declared),
            InventoryMatch::Unique(declared),
            InventoryMatch::Unknown,
        ]
    );
}

fn fresh_db_in() -> (tempfile::TempDir, redb::Database) {
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);
    (dir, db)
}
