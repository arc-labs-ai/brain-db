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
    // Reading the declared labels once, then a map probe and two empty key
    // ranges per span, its stem's and its surface's, each opened and stepped
    // once; a scan of the coined labels would charge 300 per span.
    assert!(probes <= 16 + 5 * spans.len(), "{probes} probes");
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

/// A clinical space: Neria was prescribed metformin, Dr Lee treats Neria,
/// Dr Lee has a pager, and the ward holds an infusion pump. Its claims were
/// stated directly.
struct Clinic {
    _dir: tempfile::TempDir,
    db: crate::MetadataDb,
    scope: RowScope,
    neria: brain_core::EntityId,
    lee: brain_core::EntityId,
    ward: brain_core::EntityId,
    pump: brain_core::EntityId,
    drug: brain_core::EntityTypeId,
    prescribe: brain_core::PredicateId,
    treat: brain_core::PredicateId,
    have: brain_core::PredicateId,
}

impl Clinic {
    fn new() -> Self {
        use brain_core::{
            Entity, EntityType, EvidenceRef, ExtractorId, Statement, StatementKind,
            StatementObject, StatementValue, SubjectRef,
        };
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("m.redb"))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(fixture_entity_keys()))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let wtxn = db.statement_write_txn().unwrap();
        let namespace_id = crate::namespace::namespace_intern_or_get(&wtxn, "clinic", T0)
            .unwrap()
            .raw();
        let scope = RowScope::from_bytes(namespace_id, SPACE);
        crate::registry::space_create(
            &wtxn,
            db.space_keys(),
            namespace_id,
            SPACE,
            "ward".into(),
            T0,
            None,
        )
        .unwrap();
        crate::registry::create_generation_session(&wtxn, scope, 1, T0, None).unwrap();
        let drug = entity_type_intern(
            &wtxn,
            TypeScope::space(namespace_id, SPACE),
            "drug",
            vec![1],
            T0,
        )
        .unwrap();
        let entity = |txn: &redb::WriteTransaction, name: &str, class| {
            let id = brain_core::EntityId::new();
            let entity = Entity::new_active(
                id,
                class,
                name.to_owned(),
                crate::entity::ops::normalize_name(name),
                T0,
            );
            crate::entity::ops::entity_put_named(
                txn,
                &fixture_entity_keys(),
                scope,
                &entity,
                Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
                brain_core::SessionId(1),
                brain_core::MemoryId::from_raw(0),
                T0,
            )?;
            Ok::<_, crate::entity::ops::EntityOpError>(id)
        };
        let interned = |name: &str, code: u8| {
            entity_type_intern(
                &wtxn,
                TypeScope::space(namespace_id, SPACE),
                name,
                vec![code],
                T0,
            )
            .unwrap()
        };
        let unit = interned("unit", 2);
        let device = interned("device", 3);
        let (neria, lee, metformin, ward, pump) = wtxn
            .with_graph_versions(scope, crate::entity::ops::EntityOpError::from, |txn| {
                Ok((
                    entity(txn, "Neria", EntityType::PERSON_ID)?,
                    entity(txn, "Dr Lee", EntityType::PERSON_ID)?,
                    entity(txn, "metformin", drug)?,
                    entity(txn, "cardiology ward", unit)?,
                    entity(txn, "infusion pump", device)?,
                ))
            })
            .unwrap();
        let holds = crate::sets::HoldsPredicate::resolve_for_write(&wtxn)
            .unwrap()
            .expect("brain:holds seeded")
            .id();
        let open = |base: &str, definition: &str| {
            predicate_intern_open(&wtxn, SPACE, base, definition, 7, T0).unwrap()
        };
        let prescribe = open("prescribe", "order a medicine for a patient");
        let treat = open("treat", "give medical care to");
        let have = open("have", "possess");
        wtxn.with_statement_versions(|_| {
            for (subject, predicate, object) in [
                (neria, prescribe, StatementObject::Entity(metformin)),
                (lee, treat, StatementObject::Entity(neria)),
                (
                    lee,
                    have,
                    StatementObject::Value(StatementValue::Text("a pager".into())),
                ),
                (ward, holds, StatementObject::Entity(pump)),
            ] {
                let claim = Statement::new_root(
                    brain_core::StatementId::new(),
                    StatementKind::Fact,
                    SubjectRef::Entity(subject),
                    predicate,
                    object,
                    brain_core::Polarity::Affirmed,
                    brain_core::TrustTier::Observed,
                    brain_core::WriterChannel::first_party(1),
                    0.9,
                    EvidenceRef::default(),
                    ExtractorId::from(0),
                    T0,
                    1,
                );
                crate::statement::crud::statement_create(
                    &wtxn,
                    scope,
                    brain_core::SessionId(1),
                    &claim,
                    T0,
                )
                .unwrap();
            }
        });
        wtxn.stage_statement_publication(
            scope,
            brain_storage::wal::Lsn(1),
            0,
            T0,
            Some(&fixture_entity_keys()),
        )
        .unwrap();
        wtxn.commit().unwrap();
        Self {
            _dir: dir,
            db,
            scope,
            neria,
            lee,
            ward,
            pump,
            drug,
            prescribe,
            treat,
            have,
        }
    }

    fn links(
        &self,
        senses: &[brain_core::PredicateId],
        entity: brain_core::EntityId,
    ) -> Vec<super::RelationLink> {
        let rtxn = self.db.read_txn().unwrap();
        let keys = fixture_entity_keys();
        let admits_mention = |_: Option<_>, _| true;
        let admits_source = |_: &_| true;
        let inventory =
            ScopedRecallInventory::new(&rtxn, self.scope, &keys, &admits_mention, &admits_source);
        let mut budget = InventoryBudget::new(256, PROBES, 128);
        inventory
            .lookup_relation_links(
                senses,
                entity,
                crate::ReadInstant::at_unix_nanos(T0),
                &mut budget,
            )
            .unwrap()
    }

    fn holdings(&self, holder: brain_core::EntityId) -> Vec<brain_core::EntityId> {
        let rtxn = self.db.read_txn().unwrap();
        let keys = fixture_entity_keys();
        let admits_mention = |_: Option<_>, _| true;
        let admits_source = |_: &_| true;
        let inventory =
            ScopedRecallInventory::new(&rtxn, self.scope, &keys, &admits_mention, &admits_source);
        let mut budget = InventoryBudget::new(256, PROBES, 128);
        inventory
            .lookup_holdings(holder, crate::ReadInstant::at_unix_nanos(T0), &mut budget)
            .unwrap()
    }
}

#[test]
fn an_entity_holds_only_what_a_live_holds_claim_names_it_holding() {
    let clinic = Clinic::new();
    assert_eq!(clinic.holdings(clinic.ward), [clinic.pump]);
    assert!(
        clinic.holdings(clinic.lee).is_empty(),
        "treating a patient or having a pager is no stored holding"
    );
    assert!(clinic.holdings(clinic.neria).is_empty());
    assert!(
        clinic.holdings(clinic.pump).is_empty(),
        "the held end holds nothing"
    );
}

#[test]
fn a_relation_links_an_entity_only_through_a_claim_stored_at_either_of_its_ends() {
    use super::{LinkEnd, RelationLink, StoredEntityClass, StoredValue};
    let clinic = Clinic::new();
    let links = clinic.links(&[clinic.prescribe, clinic.treat, clinic.have], clinic.neria);
    let mut expected = vec![
        RelationLink::new(
            clinic.prescribe,
            LinkEnd::Subject,
            vec![StoredValue::Entity(StoredEntityClass::new(
                clinic.drug,
                None,
            ))],
        ),
        RelationLink::new(
            clinic.treat,
            LinkEnd::Object,
            vec![StoredValue::Entity(StoredEntityClass::new(
                brain_core::EntityType::PERSON_ID,
                None,
            ))],
        ),
    ];
    expected.sort_by_key(RelationLink::predicate);
    assert_eq!(
        links, expected,
        "`have` is stored, but never with Neria at either end"
    );
    assert!(clinic.links(&[clinic.have], clinic.neria).is_empty());
}

#[test]
fn the_words_a_source_wrote_for_a_predicate_name_it_beside_its_stem() {
    let (_dir, db) = fresh_db_in();
    let [win, make] = coin(
        &db,
        SPACE,
        &[
            ("win", "be victorious in a contest"),
            ("make", "create or prepare"),
        ],
    )[..] else {
        unreachable!()
    };
    let wtxn = db.begin_write().unwrap();
    for (id, base, words) in [
        (win, "win", "won"),
        (win, "win", "Win"),
        (make, "make", "made"),
    ] {
        crate::schema::predicate::predicate_record_surface(&wtxn, SPACE, id, base, words).unwrap();
    }
    wtxn.commit().unwrap();
    {
        let rtxn = db.begin_read().unwrap();
        let surfaces = rtxn
            .open_table(crate::tables::predicate::PREDICATE_SURFACES_TABLE)
            .unwrap();
        assert_eq!(
            redb::ReadableTableMetadata::len(&surfaces).unwrap(),
            2,
            "words that fold to the base form are found by its name"
        );
    }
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
    let other = ScopedRecallInventory::new(
        &rtxn,
        RowScope::from_bytes(1, OTHER_SPACE),
        &keys,
        &admits_mention,
        &admits_source,
    );
    let mut budget = InventoryBudget::new(256, PROBES, 128);
    for (span, expected) in [
        ("won", InventoryMatch::Unique(win)),
        ("Won", InventoryMatch::Unique(win)),
        ("win", InventoryMatch::Unique(win)),
        ("wins", InventoryMatch::Unique(win)),
        ("made", InventoryMatch::Unique(make)),
        ("wan", InventoryMatch::Unknown),
    ] {
        assert_eq!(
            inventory
                .lookup_relations(span, &SuffixFold, &mut budget)
                .unwrap(),
            expected,
            "{span}"
        );
    }
    assert_eq!(
        other
            .lookup_relations("won", &SuffixFold, &mut budget)
            .unwrap(),
        InventoryMatch::Unknown,
        "a surface names a predicate only in the space that wrote it"
    );
}

#[test]
fn property_prefixes_supply_senses_only_when_exact_wording_names_none() {
    let (_dir, db) = fresh_db_in();
    let [exact, property] = coin(
        &db,
        SPACE,
        &[
            ("report", "submit a notice"),
            ("recipient", "responsible party"),
        ],
    )[..] else {
        unreachable!()
    };
    let wtxn = db.begin_write().unwrap();
    crate::schema::predicate::predicate_record_surface(&wtxn, SPACE, exact, "report", "relayed")
        .unwrap();
    for label in ["report to", "notify through", "relayed to"] {
        crate::schema::predicate::predicate_record_property_prefixes(&wtxn, SPACE, property, label)
            .unwrap();
    }
    wtxn.commit().unwrap();

    let rtxn = db.begin_read().unwrap();
    let keys = fixture_entity_keys();
    let admits_mention = |_: Option<_>, _| true;
    let admits_source = |_: &_| true;
    for (space, span, expected) in [
        (SPACE, "report", InventoryMatch::Unique(exact)),
        (SPACE, "relayed", InventoryMatch::Unique(exact)),
        (SPACE, "notify", InventoryMatch::Unique(property)),
        (OTHER_SPACE, "notify", InventoryMatch::Unknown),
    ] {
        let inventory = ScopedRecallInventory::new(
            &rtxn,
            RowScope::from_bytes(1, space),
            &keys,
            &admits_mention,
            &admits_source,
        );
        let mut budget = InventoryBudget::new(256, PROBES, 1);
        assert_eq!(
            inventory
                .lookup_relations(span, &SuffixFold, &mut budget)
                .unwrap(),
            expected
        );
    }
}

#[test]
fn canonical_identity_and_source_admission_follow_the_selected_pin() {
    use std::collections::BTreeSet;

    use brain_core::{Entity, EntityId, EntityType, MemoryId, SessionId};
    use brain_storage::wal::Lsn;

    use crate::entity::merge::{merge_entity, unmerge_entity, MergeActor};
    use crate::entity::ops::{entity_put_named, entity_rename, normalize_name, MentionWrite};
    use crate::query_access::{CursorBudget, EntityBinding, ReadAdmission, ScopedRead};
    use crate::tables::entity_mention::FIXTURE_SUBJECT;
    use crate::{VersionRead, VersionRow};

    let dir = tempfile::tempdir().unwrap();
    let db = crate::MetadataDb::open(dir.path().join("inventory.redb")).unwrap();
    let scope = RowScope::from_bytes(1, SPACE);
    let keys = fixture_entity_keys();
    let source = EntityId::new();
    let survivor = EntityId::new();
    let homonym = EntityId::new();
    let actor = MergeActor::Space(SPACE);
    let seed = db.statement_write_txn().unwrap();
    let person = crate::test_support::fixture_entity_type(&seed, scope.namespace_id, "Person");
    let location = crate::test_support::fixture_entity_type(&seed, scope.namespace_id, "Place");
    seed.with_graph_versions(scope, crate::entity::ops::EntityOpError::from, |txn| {
        for (id, kind, name) in [
            (source, person, "Inlet"),
            (survivor, person, "Outlet"),
            (homonym, location, "Outlet"),
        ] {
            entity_put_named(
                txn,
                &keys,
                scope,
                &Entity::new_active(id, kind, name.into(), normalize_name(name), T0),
                Some(FIXTURE_SUBJECT),
                SessionId::NONE,
                MemoryId::from_raw(0),
                T0,
            )?;
        }
        Ok(())
    })
    .unwrap();
    seed.stage_statement_publication(scope, Lsn(1), 0, T0, Some(&keys))
        .unwrap();
    seed.commit().unwrap();

    let rename = db.statement_write_txn().unwrap();
    rename
        .with_graph_versions(scope, crate::entity::ops::EntityOpError::from, |txn| {
            entity_rename(
                txn,
                &keys,
                source,
                &MentionWrite::named(
                    FIXTURE_SUBJECT,
                    SessionId::NONE,
                    MemoryId::from_raw(0),
                    T0 + 1,
                    "Valve",
                ),
            )
        })
        .unwrap();
    rename
        .stage_statement_publication(scope, Lsn(2), 0, T0 + 1, Some(&keys))
        .unwrap();
    rename.commit().unwrap();

    let merged = db.statement_write_txn().unwrap();
    merged
        .with_graph_versions(
            scope,
            crate::entity::merge::EntityMergeOpError::from,
            |txn| {
                merge_entity(
                    txn,
                    survivor,
                    source,
                    0.9,
                    "same identity".into(),
                    actor,
                    crate::entity::merge::MergeAuthority::Reviewer,
                    1,
                    T0 + 2,
                )
            },
        )
        .unwrap();
    merged
        .stage_statement_publication(scope, Lsn(3), 0, T0 + 2, Some(&keys))
        .unwrap();
    merged.commit().unwrap();

    let undone = db.statement_write_txn().unwrap();
    undone
        .with_graph_versions(
            scope,
            crate::entity::merge::EntityMergeOpError::from,
            |txn| unmerge_entity(txn, source, actor, T0 + 3),
        )
        .unwrap();
    undone
        .stage_statement_publication(scope, Lsn(4), 0, T0 + 3, Some(&keys))
        .unwrap();
    undone.commit().unwrap();

    let read = db.read_txn().unwrap();
    let allowed = ScopedRecallInventory::new(&read, scope, &keys, &|_, _| true, &|_| true);
    let lookup = |inventory: &ScopedRecallInventory<'_>, span, cutoff| {
        inventory
            .lookup_subjects_at_record(span, cutoff, &mut InventoryBudget::new(256, PROBES, 128))
            .unwrap()
    };
    assert_eq!(lookup(&allowed, "Valve", T0), InventoryMatch::Unknown);
    for cutoff in [T0, T0 + 1, T0 + 2, T0 + 3] {
        let InventoryMatch::Ambiguous(ids) = lookup(&allowed, "OUTLET", cutoff) else {
            panic!("a spelling shared across types stays ambiguous");
        };
        assert_eq!(
            ids.into_iter().collect::<BTreeSet<_>>(),
            BTreeSet::from([survivor, homonym])
        );
    }
    assert_eq!(
        lookup(&allowed, "Inlet", T0),
        InventoryMatch::Unique(source)
    );
    assert_eq!(
        lookup(&allowed, "Inlet", T0 + 1),
        InventoryMatch::Unique(source)
    );
    assert_eq!(
        lookup(&allowed, "Inlet", T0 + 2),
        InventoryMatch::Unique(survivor)
    );
    assert_eq!(
        lookup(&allowed, "Inlet", T0 + 3),
        InventoryMatch::Unique(source)
    );

    let before = VersionRead::open(&read, scope, Some(T0)).unwrap();
    let after = VersionRead::open(&read, scope, Some(T0 + 1)).unwrap();
    let entity_type = EntityType::PERSON_ID;
    let name_tag =
        crate::entity::ops::name_tag_of(&keys, crate::TagGeneration::FIRST, entity_type, "Inlet")
            .unwrap();
    let name = VersionRow::EntityName {
        entity_type,
        name_tag,
        entity: source,
    };
    let alias = VersionRow::Alias {
        entity_type,
        name_tag,
        entity: source,
    };
    assert!(before.visible(name, None).unwrap().is_some());
    assert!(before.visible(alias, None).unwrap().is_none());
    assert!(after.visible(name, None).unwrap().is_none());
    assert!(after.visible(alias, None).unwrap().is_some());

    for (cutoff, canonical_id) in [
        (T0, source),
        (T0 + 1, source),
        (T0 + 2, survivor),
        (T0 + 3, source),
    ] {
        let read_pin = ScopedRead::open(
            &read,
            scope,
            Some(cutoff),
            None,
            ReadAdmission::new(&keys, &|_, _| true, &|_| true),
        )
        .unwrap();
        let mut budget = CursorBudget::new(32, PROBES, None);
        let raw = read_pin
            .canonical_entity(source, &mut budget)
            .unwrap()
            .unwrap();
        let canonical = raw.canonical();
        assert_eq!(canonical.key().id(), canonical_id);
        assert_eq!(canonical.key().scope(), scope);
        assert_eq!(canonical.pin(), read_pin.identity());
        assert_eq!(canonical.version().row(), VersionRow::Entity(canonical_id));
        assert_eq!(canonical.row().entity_type(), person);
        let binding = if cutoff == T0 {
            EntityBinding::Name(person, name_tag)
        } else {
            EntityBinding::Alias(person, name_tag)
        };
        assert_eq!(
            allowed
                .lookup_binding_on(
                    &read_pin,
                    binding,
                    &mut InventoryBudget::new(256, PROBES, 128)
                )
                .unwrap(),
            InventoryMatch::Unique(canonical_id),
        );
        assert_eq!(
            allowed
                .lookup_binding_on(&read_pin, binding, &mut InventoryBudget::new(256, 0, 128))
                .unwrap(),
            InventoryMatch::Exhausted,
        );
    }

    let foreign = ScopedRecallInventory::new(
        &read,
        RowScope::from_bytes(1, OTHER_SPACE),
        &keys,
        &|_, _| true,
        &|_| true,
    );
    let denied = ScopedRecallInventory::new(&read, scope, &keys, &|_, _| false, &|_| true);
    assert_eq!(lookup(&foreign, "Inlet", T0 + 2), InventoryMatch::Unknown);
    assert_eq!(lookup(&denied, "Inlet", T0 + 2), InventoryMatch::Unknown);
}
