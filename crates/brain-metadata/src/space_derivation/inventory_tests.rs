use redb::ReadableDatabase;

use super::{
    AnswerTypeCandidate, InventoryBudget, InventoryMatch, LabelFold, ScopedRecallInventory,
};
use crate::entity::types::entity_type_intern;
use crate::schema::predicate::{predicate_intern, predicate_intern_open, ObjectConstraint};
use crate::tables::entity_mention::fixture_entity_keys;
use crate::tables::entity_type::{intern_open_class_type, OpenClassName};
use crate::tables::fresh_db;
use crate::tables::scope::RowScope;
use crate::tables::scope::TypeScope;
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

/// A suffix fold standing in for the space's lexical analyzer: `-ies` and a
/// final `-y` fold to `-i`, then a final `-s` and `-ing` are dropped, so
/// `party`/`parties` fold to `parti` and `painting`/`paint` both to `paint`.
struct SuffixFold;

impl LabelFold for SuffixFold {
    fn analyzer(&self) -> &str {
        "suffix"
    }

    fn fold(&self, label: &str) -> String {
        label
            .split_whitespace()
            .map(|word| {
                let word = match word.strip_suffix("ies") {
                    Some(stem) => format!("{stem}i"),
                    None => word.strip_suffix('s').unwrap_or(word).to_owned(),
                };
                let word = word.strip_suffix("ing").unwrap_or(&word).to_owned();
                match word.strip_suffix('y') {
                    Some(stem) => format!("{stem}i"),
                    None => word,
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// A fold that leaves nothing of any label.
struct EmptyFold;

impl LabelFold for EmptyFold {
    fn analyzer(&self) -> &str {
        "empty"
    }

    fn fold(&self, _label: &str) -> String {
        String::new()
    }
}

/// Open classes coined in `SPACE`, by spelling.
fn classes(db: &redb::Database, names: &[&str]) -> Vec<AnswerTypeCandidate> {
    let wtxn = db.begin_write().unwrap();
    let ids = names
        .iter()
        .map(|name| {
            let class = OpenClassName::parse(name).unwrap();
            let id =
                intern_open_class_type(&wtxn, RowScope::from_bytes(1, SPACE), &class, T0).unwrap();
            AnswerTypeCandidate::EntityType(id)
        })
        .collect();
    wtxn.commit().unwrap();
    ids
}

/// A span's classes as spelled, then folded.
type SpelledAndFolded = (
    InventoryMatch<AnswerTypeCandidate>,
    InventoryMatch<AnswerTypeCandidate>,
);

/// Each span looked up as spelled, then folded by `fold`, in one inventory;
/// and the probes all of them charged.
fn answer_types(
    db: &redb::Database,
    fold: &dyn LabelFold,
    spans: &[&str],
) -> (Vec<SpelledAndFolded>, usize) {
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
        .map(|span| {
            (
                inventory.lookup_answer_types(span, &mut budget).unwrap(),
                inventory
                    .lookup_folded_answer_types(span, fold, &mut budget)
                    .unwrap(),
            )
        })
        .collect();
    (found, PROBES - budget.probes_left())
}

#[test]
fn a_plural_answer_type_names_the_class_it_inflects_when_the_stem_differs_from_the_spelling() {
    let (_dir, db) = fresh_db_in();
    let [party, painting, tournament] = classes(&db, &["party", "painting", "tournament"])[..]
    else {
        unreachable!()
    };
    let (found, _) = answer_types(&db, &SuffixFold, &["parties", "paintings", "tournaments"]);
    assert_eq!(
        found,
        [
            (InventoryMatch::Unknown, InventoryMatch::Unique(party)),
            (InventoryMatch::Unknown, InventoryMatch::Unique(painting)),
            (InventoryMatch::Unknown, InventoryMatch::Unique(tournament)),
        ]
    );
}

#[test]
fn classes_whose_folds_differ_never_bind_each_others_spans() {
    let (_dir, db) = fresh_db_in();
    let [party, part] = classes(&db, &["party", "part"])[..] else {
        unreachable!()
    };
    let (found, _) = answer_types(&db, &SuffixFold, &["parties", "parts", "partings"]);
    assert_eq!(
        found,
        [
            (InventoryMatch::Unknown, InventoryMatch::Unique(party)),
            (InventoryMatch::Unknown, InventoryMatch::Unique(part)),
            (InventoryMatch::Unknown, InventoryMatch::Unique(part)),
        ]
    );
}

#[test]
fn classes_that_fold_alike_are_all_candidates_while_each_spelling_still_names_its_own() {
    let (_dir, db) = fresh_db_in();
    let wtxn = db.begin_write().unwrap();
    let declared = AnswerTypeCandidate::EntityType(
        entity_type_intern(&wtxn, TypeScope::base(1), "Painting", vec![1], T0).unwrap(),
    );
    wtxn.commit().unwrap();
    let [paint] = classes(&db, &["paint"])[..] else {
        unreachable!()
    };
    let mut both = vec![declared, paint];
    both.sort_unstable();
    let (found, _) = answer_types(&db, &SuffixFold, &["painting", "paint", "paintings"]);
    assert_eq!(
        found,
        [
            (
                InventoryMatch::Unique(declared),
                InventoryMatch::Ambiguous(both.clone())
            ),
            (
                InventoryMatch::Unique(paint),
                InventoryMatch::Ambiguous(both.clone())
            ),
            (InventoryMatch::Unknown, InventoryMatch::Ambiguous(both)),
        ]
    );
}

#[test]
fn a_folded_lookup_names_no_class_for_an_owned_span_or_another_spaces_class() {
    let (_dir, db) = fresh_db_in();
    let wtxn = db.begin_write().unwrap();
    let class = OpenClassName::parse("party").unwrap();
    intern_open_class_type(&wtxn, RowScope::from_bytes(1, OTHER_SPACE), &class, T0).unwrap();
    wtxn.commit().unwrap();
    classes(&db, &["tournament"]);
    let (found, _) = answer_types(&db, &SuffixFold, &["parties", "brain:tournaments"]);
    assert!(found
        .iter()
        .all(|(_, folded)| *folded == InventoryMatch::Unknown));
}

#[test]
fn a_fold_that_leaves_nothing_compares_the_spelling() {
    let (_dir, db) = fresh_db_in();
    let [party] = classes(&db, &["party"])[..] else {
        unreachable!()
    };
    let (found, _) = answer_types(&db, &EmptyFold, &["party", "parties"]);
    assert_eq!(
        found,
        [
            (InventoryMatch::Unique(party), InventoryMatch::Unique(party)),
            (InventoryMatch::Unknown, InventoryMatch::Unknown),
        ]
    );
}

#[test]
fn folded_class_labels_are_read_once_per_inventory_however_many_spans_are_looked_up() {
    let (_dir, db) = fresh_db_in();
    let names: Vec<String> = (0..200).map(|n| format!("class{n}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    classes(&db, &names);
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
    inventory
        .lookup_folded_answer_types("class0s", &SuffixFold, &mut budget)
        .unwrap();
    let first = PROBES - budget.probes_left();
    for n in 0..74 {
        let found = inventory
            .lookup_folded_answer_types(&format!("class{n}s"), &SuffixFold, &mut budget)
            .unwrap();
        assert!(matches!(found, InventoryMatch::Unique(_)), "{found:?}");
    }
    let rest = PROBES - budget.probes_left() - first;
    assert!(first > 200, "{first} probes read the labels");
    assert!(rest <= 74, "{rest} probes after the first read");
}

fn folded_lookup(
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
        .map(|span| {
            inventory
                .lookup_folded_predicates(span, &SuffixFold, &mut budget)
                .unwrap()
        })
        .collect();
    (found, PROBES - budget.probes_left())
}

#[test]
fn an_inflected_verb_names_the_coined_predicate_its_base_form_folds_with() {
    let (_dir, db) = fresh_db_in();
    let [study, signed, visit, _] = coin(
        &db,
        SPACE,
        &[
            ("study", "learn a subject"),
            ("sign up for", "enroll in a course or activity"),
            ("visit", "go to see a place or person"),
            ("bake", "cook by dry heat in an oven"),
        ],
    )[..] else {
        unreachable!()
    };
    let (found, _) = folded_lookup(
        &db,
        &[
            "studies",
            "signing up for",
            "visits",
            "bakery",
            "sign up",
            "studio",
        ],
    );
    assert_eq!(
        found,
        [
            InventoryMatch::Unique(study),
            InventoryMatch::Unique(signed),
            InventoryMatch::Unique(visit),
            InventoryMatch::Unknown,
            InventoryMatch::Unknown,
            InventoryMatch::Unknown,
        ]
    );
}

#[test]
fn a_folded_relation_lookup_reads_only_the_predicates_sharing_its_first_letters() {
    let (_dir, db) = fresh_db_in();
    let vocabulary = coined_vocabulary(300);
    let senses: Vec<(&str, &str)> = vocabulary
        .iter()
        .map(|(base, definition)| (base.as_str(), definition.as_str()))
        .collect();
    coin(&db, SPACE, &senses);
    let spans = ["visited", "cooked dinner", "trips", "planned to take"];
    let (found, probes) = folded_lookup(&db, &spans);
    assert!(found.iter().all(|found| *found == InventoryMatch::Unknown));
    // One empty key range per span; a scan of the coined labels would charge
    // 300 per span.
    assert!(probes <= 16 + 4 * spans.len(), "{probes} probes");
}

#[test]
fn a_folded_relation_lookup_names_no_predicate_of_another_space_or_an_owned_span() {
    let (_dir, db) = fresh_db_in();
    coin(
        &db,
        OTHER_SPACE,
        &[("visit", "go to see a place or person")],
    );
    let (found, _) = folded_lookup(&db, &["visits", "brain:visits"]);
    assert_eq!(found, [InventoryMatch::Unknown, InventoryMatch::Unknown]);
}

fn fresh_db_in() -> (tempfile::TempDir, redb::Database) {
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);
    (dir, db)
}
