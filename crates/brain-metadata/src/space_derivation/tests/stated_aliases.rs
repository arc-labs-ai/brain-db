//! A spelling a memory gives an entity on the composer's word alone is a
//! stated spelling: a later memory using it names the same entity, whatever
//! entity type it proposes, while exactly one live entity holds it. Two
//! holders make it name neither and raise a review proposal; a different
//! memory using it promotes it; a name or confirmed alias of it on another
//! entity demotes it for good. Pro-forms, descriptions, generic and deictic
//! words, and over-long words never become spellings at all.

use super::liveness::{citation, vocabulary, FixtureExtraction};
use super::*;
use crate::entity::merge::{merge_entity, unmerge_entity, MergeActor};
use crate::entity::ops::{
    entity_answers_to, entity_get, entity_mention_record, entity_put_named,
    entity_record_resolved_alias, normalize_name, MentionOrder, MentionWrite,
};
use crate::entity::stated_aliases::{stated_holder, StatedHolder};
use crate::schema::declared::ActiveVocabulary;
use crate::tables::entity::{StatedAlias, ENTITIES_TABLE, ENTITY_STATED_ALIASES_TABLE};
use crate::tables::merge_review_queue::{proposal_tier, MERGE_REVIEW_QUEUE_TABLE};
use brain_core::nodes::assertion_derivation::{
    CandidateCitation, CandidateEntity, CandidateEntityRef, CandidateRole, CandidateSlot,
    CitationRef, DetectionLabelId,
};
use brain_core::nodes::entity::AliasEvidence;
use brain_core::nodes::{AssertionKind, ReferenceLabel, RoleIdentity, StructuralSlot};
use brain_core::{Entity, EntityId};
use redb::ReadableTable;

/// One domain's stating memory and later memory: the referent label of the
/// entity's kind, the entity's name and the spelling the first memory
/// states for it, each with the predicate surface and object of its fact,
/// and the later memory's text and fact.
struct Nickname {
    kind: &'static str,
    first: &'static str,
    name: &'static str,
    alias: &'static str,
    named_fact: (&'static str, &'static str),
    alias_fact: (&'static str, &'static str),
    later: &'static str,
    later_fact: (&'static str, &'static str),
}

const NICKNAMES: [Nickname; 3] = [
    Nickname {
        kind: "person",
        first: "Imani Okafor leads cardiology; the ward calls her IO, and IO signs charts.",
        name: "Imani Okafor",
        alias: "IO",
        named_fact: ("leads", "cardiology"),
        alias_fact: ("signs", "charts"),
        later: "IO approved the discharge.",
        later_fact: ("approved", "the discharge"),
    },
    Nickname {
        kind: "organization",
        first: "Lindgren Textiles supplies linen; buyers call them LT, and LT ships weekly.",
        name: "Lindgren Textiles",
        alias: "LT",
        named_fact: ("supplies", "linen"),
        alias_fact: ("ships", "weekly"),
        later: "LT raised prices.",
        later_fact: ("raised", "prices"),
    },
    Nickname {
        kind: "thing",
        first: "Router rtr-07 serves floor two; ops call it Seven, and Seven reboots nightly.",
        name: "rtr-07",
        alias: "Seven",
        named_fact: ("serves", "floor two"),
        alias_fact: ("reboots", "nightly"),
        later: "Seven dropped packets.",
        later_fact: ("dropped", "packets"),
    },
];

/// One fact of a memory: its subject's quoted words, the composer's name
/// for them, the referent label of their kind, the composer's reference
/// label and identity, and the predicate surface and object quote.
struct Fact<'a> {
    quote: &'a str,
    name: &'a str,
    kind: &'a str,
    label: ReferenceLabel,
    identity: RoleIdentity,
    surface: &'a str,
    object: &'a str,
}

impl Nickname {
    /// The first memory's facts: the entity by its name, then by the stated
    /// spelling the composer resolved to that name.
    fn stating(&self, kind: &'static str) -> [Fact<'static>; 2] {
        [
            Fact {
                quote: self.name,
                name: self.name,
                kind,
                label: ReferenceLabel::Named,
                identity: RoleIdentity::Particular,
                surface: self.named_fact.0,
                object: self.named_fact.1,
            },
            Fact {
                quote: self.alias,
                name: self.name,
                kind,
                label: ReferenceLabel::Named,
                identity: RoleIdentity::Particular,
                surface: self.alias_fact.0,
                object: self.alias_fact.1,
            },
        ]
    }

    /// The later memory's fact, naming the referent by the spelling alone.
    fn using(&self, kind: &'static str) -> [Fact<'static>; 1] {
        [Fact {
            quote: self.alias,
            name: self.alias,
            kind,
            label: ReferenceLabel::Named,
            identity: RoleIdentity::Particular,
            surface: self.later_fact.0,
            object: self.later_fact.1,
        }]
    }
}

fn referent_label(vocabulary: &ActiveVocabulary, kind: &str) -> Option<DetectionLabelId> {
    vocabulary
        .detection_labels()
        .groups()
        .iter()
        .flat_map(|group| &group.labels)
        .find(|label| label.key.rsplit(':').next() == Some(kind))
        .map(|label| label.id)
}

fn label_key(vocabulary: &ActiveVocabulary, kind: &str) -> String {
    vocabulary
        .detection_labels()
        .groups()
        .iter()
        .flat_map(|group| &group.labels)
        .find(|label| label.key.rsplit(':').next() == Some(kind))
        .map(|label| String::from(&*label.key))
        .unwrap()
}

/// Publishes `facts` of `text` from `memory_id` at `lsn`, with a detector
/// finding of the referent label `kind` at each `(quote, kind)` of
/// `detected`.
fn publish(
    db: &crate::MetadataDb,
    memory_id: MemoryId,
    lsn: u64,
    text: &str,
    facts: &[Fact<'_>],
    detected: &[(&str, &str)],
) -> SpaceDerivationApplied {
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let vocabulary = vocabulary(db);
    let keys: Vec<(&str, String)> = detected
        .iter()
        .map(|&(quote, kind)| (quote, label_key(&vocabulary, kind)))
        .collect();
    let names: Vec<(&str, &str)> = keys
        .iter()
        .map(|(quote, key)| (*quote, key.as_str()))
        .collect();
    let mut input = FixtureExtraction::new(&vocabulary, text, &names);
    input.ingested_at(AT);
    for fact in facts {
        let mut subject =
            CandidateEntity::named(citation(text, fact.quote), fact.name, None).unwrap();
        if let CandidateEntityRef::Named(mention) = &mut subject.reference {
            mention.label = referent_label(&vocabulary, fact.kind);
        }
        input.push(
            AssertionKind::Event,
            fact.surface,
            vec![
                CandidateRole::Slot {
                    slot: StructuralSlot::Subject,
                    value: CandidateSlot::Entity(subject),
                },
                CandidateRole::Slot {
                    slot: StructuralSlot::Object,
                    value: CandidateSlot::Literal {
                        text: fact.object.into(),
                        citation: CandidateCitation::Quote(CitationRef::Text(citation(
                            text,
                            fact.object,
                        ))),
                    },
                },
            ],
            Vec::new(),
            None,
        );
        input.labelled_as(fact.quote, fact.label, fact.identity);
    }
    input.publish(db, memory_id, lsn).0
}

/// The live entity of the space whose recorded name is `name`.
fn entity_named(db: &crate::MetadataDb, name: &str) -> Option<EntityId> {
    let read = db.read_txn().unwrap();
    let ids: Vec<EntityId> = read
        .open_table(ENTITIES_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|entry| EntityId::from_bytes(entry.unwrap().0.value()))
        .collect();
    ids.into_iter().find(|id| {
        entity_get(&read, &keys(), *id)
            .unwrap()
            .is_some_and(|entity| {
                entity.merged_into.is_none() && entity.canonical_name.as_deref() == Some(name)
            })
    })
}

/// Every stated row of the store.
fn stated_rows(db: &crate::MetadataDb) -> Vec<(EntityId, StatedAlias)> {
    let read = db.read_txn().unwrap();
    let table = match read.open_table(ENTITY_STATED_ALIASES_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Vec::new(),
        Err(error) => panic!("{error}"),
    };
    table
        .iter()
        .unwrap()
        .map(|entry| {
            let (key, value) = entry.unwrap();
            (EntityId::from_bytes(key.value().3), value.value())
        })
        .collect()
}

/// What `spelling` names through stated spellings now.
fn holder(db: &crate::MetadataDb, spelling: &str) -> StatedHolder {
    let txn = db.write_txn().unwrap();
    let found = stated_holder(&txn, &keys(), scope(), spelling).unwrap();
    txn.abort().unwrap();
    found
}

fn answers_to(db: &crate::MetadataDb, entity: EntityId, spelling: &str) -> bool {
    entity_answers_to(&db.read_txn().unwrap(), &keys(), entity, spelling).unwrap()
}

/// The review proposals of the reference tier, as `(source, candidate)`.
fn reference_proposals(db: &crate::MetadataDb) -> Vec<(EntityId, EntityId)> {
    let read = db.read_txn().unwrap();
    let queue = match read.open_table(MERGE_REVIEW_QUEUE_TABLE) {
        Ok(queue) => queue,
        Err(redb::TableError::TableDoesNotExist(_)) => return Vec::new(),
        Err(error) => panic!("{error}"),
    };
    queue
        .iter()
        .unwrap()
        .map(|entry| entry.unwrap().1.value())
        .filter(|proposal| proposal.tier_that_proposed == proposal_tier::REFERENCE)
        .map(|proposal| {
            (
                EntityId::from_bytes(proposal.source_entity),
                EntityId::from_bytes(proposal.candidate_entity),
            )
        })
        .collect()
}

/// A live entity of the fixture type `entity_type` named `name`.
fn put_entity(db: &crate::MetadataDb, entity_type: &str, name: &str) -> EntityId {
    let txn = db.write_txn().unwrap();
    let kind = crate::test_support::fixture_entity_type(&txn, NAMESPACE.raw(), entity_type);
    let id = EntityId::new();
    entity_put_named(
        &txn,
        &keys(),
        scope(),
        &Entity::new_active(id, kind, name.into(), normalize_name(name), AT),
        Some(SUBJECT),
        SessionId(4),
        memory(1),
        AT,
    )
    .unwrap();
    txn.commit().unwrap();
    id
}

/// Records that `memory_id` stated `spelling` for `entity`.
fn state(db: &crate::MetadataDb, entity: EntityId, spelling: &str, memory_id: MemoryId) {
    let txn = db.write_txn().unwrap();
    let mention = MentionWrite::named(SUBJECT, SessionId(4), memory_id, AT + 1, spelling);
    entity_record_resolved_alias(
        &txn,
        &keys(),
        entity,
        AliasEvidence::Stated,
        &mention,
        MentionOrder::Arrival,
    )
    .unwrap();
    txn.commit().unwrap();
}

/// One domain of the store-level checks: the fixture entity type, the
/// entity's name, the spelling stated for it and another entity's name.
struct Holders {
    entity_type: &'static str,
    name: &'static str,
    spelling: &'static str,
    other: &'static str,
}

const HOLDERS: [Holders; 3] = [
    Holders {
        entity_type: "Person",
        name: "Imani Okafor",
        spelling: "IO",
        other: "Ines Ortega",
    },
    Holders {
        entity_type: "Organization",
        name: "Lindgren Textiles",
        spelling: "LT",
        other: "Lakeside Tiles",
    },
    Holders {
        entity_type: "Concept",
        name: "rtr-07",
        spelling: "Seven",
        other: "sw-07",
    },
];

#[test]
fn a_stated_nickname_names_the_same_entity_in_a_later_memory_in_each_domain() {
    for nickname in &NICKNAMES {
        let (_dir, db, _) = fixture();
        publish(
            &db,
            memory(1),
            10,
            nickname.first,
            &nickname.stating(nickname.kind),
            &[],
        );
        let entity = entity_named(&db, nickname.name).unwrap();
        let rows = stated_rows(&db);
        assert!(
            matches!(rows.as_slice(), [(held, row)] if *held == entity && row.binds() && row.memory() == memory(1)),
            "{}: the spelling is stated for the entity: {rows:?}",
            nickname.first
        );
        assert!(
            !answers_to(&db, entity, nickname.alias),
            "{}: a stated spelling is no confirmed alias",
            nickname.first
        );
        assert_eq!(holder(&db, nickname.alias), StatedHolder::One(entity));

        let applied = publish(
            &db,
            memory(2),
            20,
            nickname.later,
            &nickname.using(nickname.kind),
            &[],
        );
        assert_eq!(
            entity_named(&db, nickname.alias),
            None,
            "{}: the later mention minted a new entity",
            nickname.later
        );
        assert!(
            applied.entities().contains(&entity),
            "{}: the later mention binds the stated entity",
            nickname.later
        );
        // A different memory using the spelling for the entity confirms it.
        assert!(
            answers_to(&db, entity, nickname.alias),
            "{}",
            nickname.later
        );
        assert!(stated_rows(&db).is_empty(), "{}", nickname.later);
    }
}

#[test]
fn a_stated_nickname_binds_a_later_mention_that_proposes_another_declared_type() {
    let nickname = &NICKNAMES[0];
    let (_dir, db, _) = fixture();
    publish(
        &db,
        memory(1),
        10,
        nickname.first,
        &nickname.stating("individual"),
        &[],
    );
    let entity = entity_named(&db, nickname.name).unwrap();
    let applied = publish(
        &db,
        memory(2),
        20,
        nickname.later,
        &nickname.using("employer"),
        &[],
    );
    assert_eq!(entity_named(&db, nickname.alias), None);
    assert!(applied.entities().contains(&entity));
}

#[test]
fn a_spelling_stated_for_two_entities_binds_neither_and_is_proposed_for_review() {
    for (domain, nickname) in HOLDERS.iter().zip(&NICKNAMES) {
        let (_dir, db, _) = fixture();
        seed_memory(&db, memory(2), Some(SUBJECT));
        seed_memory(&db, memory(3), Some(SUBJECT));
        let first = put_entity(&db, domain.entity_type, domain.name);
        let second = put_entity(&db, domain.entity_type, domain.other);
        state(&db, first, domain.spelling, memory(2));
        assert_eq!(holder(&db, domain.spelling), StatedHolder::One(first));
        state(&db, second, domain.spelling, memory(3));
        assert_eq!(
            holder(&db, domain.spelling),
            StatedHolder::Several,
            "{}: two holders bind neither",
            domain.spelling
        );
        let pair = if first < second {
            (first, second)
        } else {
            (second, first)
        };
        assert!(
            reference_proposals(&db).contains(&pair),
            "{}: the holders are proposed for review",
            domain.spelling
        );

        let later = nickname.later.replace(nickname.alias, domain.spelling);
        let fact = Fact {
            quote: domain.spelling,
            name: domain.spelling,
            kind: nickname.kind,
            label: ReferenceLabel::Named,
            identity: RoleIdentity::Particular,
            surface: nickname.later_fact.0,
            object: nickname.later_fact.1,
        };
        let applied = publish(&db, memory(4), 30, &later, &[fact], &[]);
        assert!(!applied.entities().contains(&first), "{later}");
        assert!(!applied.entities().contains(&second), "{later}");
        assert_eq!(entity_named(&db, domain.spelling), None, "{later}");
    }
}

#[test]
fn pro_forms_descriptions_generic_and_deictic_words_never_become_spellings() {
    let words: [[&str; 3]; 3] = [
        ["she", "the attending", "a nurse"],
        ["they", "the supplier", "a vendor"],
        ["it", "the router", "a switch"],
    ];
    for (nickname, [pronoun, description, generic]) in NICKNAMES.iter().zip(words) {
        for (quote, label, identity) in [
            (pronoun, ReferenceLabel::ProForm, RoleIdentity::Known),
            (
                description,
                ReferenceLabel::Described,
                RoleIdentity::Particular,
            ),
            (generic, ReferenceLabel::Described, RoleIdentity::Generic),
            (generic, ReferenceLabel::Named, RoleIdentity::Generic),
            ("I", ReferenceLabel::Speaker, RoleIdentity::Known),
        ] {
            let (_dir, db, _) = fixture();
            let text = format!(
                "{quote} {} {}; {} {} {}.",
                nickname.alias_fact.0,
                nickname.alias_fact.1,
                nickname.name,
                nickname.named_fact.0,
                nickname.named_fact.1
            );
            let [named, mut referring] = nickname.stating(nickname.kind);
            referring.quote = quote;
            referring.label = label;
            referring.identity = identity;
            publish(&db, memory(1), 10, &text, &[named, referring], &[]);
            let entity = entity_named(&db, nickname.name).unwrap();
            assert!(stated_rows(&db).is_empty(), "{text}: {label:?}");
            assert!(!answers_to(&db, entity, quote), "{text}: {label:?}");
        }
    }
}

#[test]
fn a_new_referent_the_memory_never_names_takes_no_stated_spelling_while_a_known_one_does() {
    for nickname in &NICKNAMES {
        for (identity, stated) in [
            (RoleIdentity::Particular, false),
            (RoleIdentity::Known, true),
        ] {
            let (_dir, db, _) = fixture();
            let text = format!(
                "{} {} {}.",
                nickname.alias, nickname.alias_fact.0, nickname.alias_fact.1
            );
            let [_, mut referring] = nickname.stating(nickname.kind);
            referring.identity = identity;
            publish(&db, memory(1), 10, &text, &[referring], &[]);
            let entity = entity_named(&db, nickname.name).unwrap();
            let rows = stated_rows(&db);
            assert_eq!(
                rows.iter()
                    .any(|(held, row)| *held == entity && row.binds()),
                stated,
                "{text}: {identity:?}: {rows:?}"
            );
        }
    }
}

#[test]
fn a_distinct_memory_promotes_a_stated_spelling_and_the_same_memory_does_not() {
    for domain in &HOLDERS {
        let (_dir, db, _) = fixture();
        seed_memory(&db, memory(2), Some(SUBJECT));
        seed_memory(&db, memory(3), Some(SUBJECT));
        let entity = put_entity(&db, domain.entity_type, domain.name);
        state(&db, entity, domain.spelling, memory(2));
        state(&db, entity, domain.spelling, memory(2));
        let rows = stated_rows(&db);
        assert!(
            matches!(rows.as_slice(), [(held, row)] if *held == entity && row.binds() && row.memory() == memory(2)),
            "{}: the same memory twice keeps it stated: {rows:?}",
            domain.spelling
        );
        assert!(!answers_to(&db, entity, domain.spelling));

        state(&db, entity, domain.spelling, memory(3));
        assert!(
            stated_rows(&db).is_empty(),
            "{}: a distinct memory promotes it",
            domain.spelling
        );
        assert!(
            answers_to(&db, entity, domain.spelling),
            "{}",
            domain.spelling
        );
    }
}

#[test]
fn a_confirmed_name_on_another_entity_demotes_the_stated_spelling_for_good() {
    for domain in &HOLDERS {
        let (_dir, db, _) = fixture();
        seed_memory(&db, memory(2), Some(SUBJECT));
        seed_memory(&db, memory(3), Some(SUBJECT));
        let entity = put_entity(&db, domain.entity_type, domain.name);
        state(&db, entity, domain.spelling, memory(2));
        assert_eq!(holder(&db, domain.spelling), StatedHolder::One(entity));

        let named = put_entity(&db, domain.entity_type, domain.spelling);
        let rows = stated_rows(&db);
        assert!(
            matches!(rows.as_slice(), [(held, row)] if *held == entity && row.demoted_by() == Some(named) && row.memory() == memory(2)),
            "{}: the stated row is kept, demoted by the named entity: {rows:?}",
            domain.spelling
        );
        assert_eq!(holder(&db, domain.spelling), StatedHolder::Absent);

        // Stating it again from another memory leaves it demoted.
        state(&db, entity, domain.spelling, memory(3));
        assert_eq!(holder(&db, domain.spelling), StatedHolder::Absent);
        assert!(!answers_to(&db, entity, domain.spelling));
        assert!(stated_rows(&db)
            .iter()
            .all(|(_, row)| row.demoted_by() == Some(named)));
    }
}

#[test]
fn a_detector_confirmed_nickname_is_an_alias_as_before() {
    for nickname in &NICKNAMES {
        let (_dir, db, _) = fixture();
        publish(
            &db,
            memory(1),
            10,
            nickname.first,
            &nickname.stating(nickname.kind),
            &[(nickname.alias, nickname.kind)],
        );
        let entity = entity_named(&db, nickname.name).unwrap();
        assert!(
            answers_to(&db, entity, nickname.alias),
            "{}",
            nickname.first
        );
        assert!(stated_rows(&db).is_empty(), "{}", nickname.first);

        let applied = publish(
            &db,
            memory(2),
            20,
            nickname.later,
            &nickname.using(nickname.kind),
            &[],
        );
        assert!(applied.entities().contains(&entity), "{}", nickname.later);
        assert_eq!(entity_named(&db, nickname.alias), None);
    }
}

#[test]
fn words_longer_than_a_name_never_become_a_spelling() {
    let long = [
        "the doctor who covers every single weekend night shift alone",
        "the mill that weaves every bolt we sell in spring",
        "the box in the cold aisle behind the second rack door",
    ];
    for (nickname, words) in NICKNAMES.iter().zip(long) {
        let (_dir, db, _) = fixture();
        let text = format!(
            "{words} {} {}; {} {} {}.",
            nickname.alias_fact.0,
            nickname.alias_fact.1,
            nickname.name,
            nickname.named_fact.0,
            nickname.named_fact.1
        );
        let [named, mut referring] = nickname.stating(nickname.kind);
        referring.quote = words;
        publish(&db, memory(1), 10, &text, &[named, referring], &[]);
        let entity = entity_named(&db, nickname.name).unwrap();
        assert!(stated_rows(&db).is_empty(), "{text}");
        assert!(!answers_to(&db, entity, words), "{text}");
    }
}

#[test]
fn stated_and_demoted_spellings_survive_reopening_the_store() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("records.redb");
    let (binding, demoted, named) = {
        let db = crate::MetadataDb::open(&path).unwrap();
        let txn = db.write_txn().unwrap();
        for name in ["Person", "Organization", "Concept"] {
            crate::test_support::fixture_entity_type(&txn, NAMESPACE.raw(), name);
        }
        txn.commit().unwrap();
        seed_memory(&db, memory(1), Some(SUBJECT));
        seed_memory(&db, memory(2), Some(SUBJECT));
        let [clinical, retail, _] = &HOLDERS;
        let binding = put_entity(&db, clinical.entity_type, clinical.name);
        state(&db, binding, clinical.spelling, memory(2));
        let demoted = put_entity(&db, retail.entity_type, retail.name);
        state(&db, demoted, retail.spelling, memory(2));
        let named = put_entity(&db, retail.entity_type, retail.spelling);
        (binding, demoted, named)
    };
    let db = crate::MetadataDb::open(&path).unwrap();
    let [clinical, retail, _] = &HOLDERS;
    assert_eq!(holder(&db, clinical.spelling), StatedHolder::One(binding));
    assert_eq!(holder(&db, retail.spelling), StatedHolder::Absent);
    let rows = stated_rows(&db);
    assert!(rows
        .iter()
        .any(|(held, row)| *held == binding && row.binds() && row.memory() == memory(2)));
    assert!(rows.iter().any(|(held, row)| *held == demoted
        && row.demoted_by() == Some(named)
        && row.memory() == memory(2)));
}

#[test]
fn merge_and_unmerge_keep_each_spelling_class_with_its_entity() {
    let confirmed = ["Dr. Ortega", "Lakeside", "switch seven"];
    for (domain, alias) in HOLDERS.iter().zip(confirmed) {
        let (_dir, db, _) = fixture();
        seed_memory(&db, memory(2), Some(SUBJECT));
        let merged = put_entity(&db, domain.entity_type, domain.name);
        let survivor = put_entity(&db, domain.entity_type, domain.other);
        let txn = db.write_txn().unwrap();
        entity_mention_record(
            &txn,
            &keys(),
            survivor,
            &MentionWrite::named(SUBJECT, SessionId(4), memory(1), AT + 1, alias),
        )
        .unwrap();
        txn.commit().unwrap();
        state(&db, merged, domain.spelling, memory(2));

        let txn = db.statement_write_txn().unwrap();
        merge_entity(
            &txn,
            survivor,
            merged,
            0.9,
            "same supplier".into(),
            MergeActor::Space(scope().space_id_bytes),
            crate::entity::merge::MergeAuthority::Reviewer,
            3600,
            AT + 2,
        )
        .unwrap();
        txn.commit().unwrap();
        assert_eq!(
            holder(&db, domain.spelling),
            StatedHolder::One(survivor),
            "{}: the merge carries the stated spelling to the survivor",
            domain.spelling
        );
        assert!(answers_to(&db, survivor, alias));

        let txn = db.statement_write_txn().unwrap();
        unmerge_entity(
            &txn,
            merged,
            MergeActor::Space(scope().space_id_bytes),
            AT + 3,
        )
        .unwrap();
        txn.commit().unwrap();
        assert_eq!(
            holder(&db, domain.spelling),
            StatedHolder::One(merged),
            "{}: the unmerge returns the stated spelling",
            domain.spelling
        );
        assert!(answers_to(&db, survivor, alias));
        assert!(!answers_to(&db, merged, alias));
        assert!(stated_rows(&db)
            .iter()
            .all(|(held, row)| *held == merged && row.binds()));
    }
}

#[test]
fn a_confirmed_name_demotes_every_stated_row_a_tag_holds_at_and_past_its_holder_cap() {
    use crate::entity::duplicates::MAX_REFERENCE_HOLDERS;
    for count in [MAX_REFERENCE_HOLDERS, MAX_REFERENCE_HOLDERS + 1] {
        let (_dir, db, _) = fixture();
        seed_memory(&db, memory(2), Some(SUBJECT));
        let first = put_entity(&db, "Person", "Ruth Adeyemi");
        state(&db, first, "Ruthie", memory(2));
        let (key, row) = {
            let read = db.read_txn().unwrap();
            let table = read.open_table(ENTITY_STATED_ALIASES_TABLE).unwrap();
            let (key, row) = table.iter().unwrap().next().unwrap().unwrap();
            (key.value(), row.value())
        };
        // The same spelling stated for more holders, row by row.
        let txn = db.write_txn().unwrap();
        {
            let mut table = txn.open_table(ENTITY_STATED_ALIASES_TABLE).unwrap();
            for _ in 1..count {
                let holder = EntityId::new();
                table
                    .insert((key.0, key.1, key.2, holder.to_bytes()), row.clone())
                    .unwrap();
            }
        }
        txn.commit().unwrap();
        assert_eq!(stated_rows(&db).len(), count);

        let named = put_entity(&db, "Person", "Ruthie");
        let rows = stated_rows(&db);
        assert_eq!(rows.len(), count, "{count}: every row is kept");
        assert!(
            rows.iter().all(|(_, row)| row.demoted_by() == Some(named)),
            "{count}: every stated row is demoted by the named entity: {rows:?}"
        );
    }
}
