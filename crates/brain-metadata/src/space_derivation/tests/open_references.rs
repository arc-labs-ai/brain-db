//! A referring role no identity resolves is kept, never dropped: a described
//! referent binds the one confirmed entity holding its description; a keyed
//! open referent binds the entity its name names; otherwise an open entity
//! holds the fact and waits under the role's key. Identity arriving under
//! that key later merges the open entity into the confirmed one, in the same
//! write; several holders, or more open entities than one survivor absorbs,
//! go to review instead. A role kept without a key stays its words and mints
//! nothing: it counts as an unkeyed reference, never an open one. The
//! space's open, ambiguous and unkeyed counts follow every step.

use super::liveness::{citation, vocabulary, FixtureExtraction};
use super::*;
use crate::entity::descriptions::{description_holder, hold_description, DescriptionHolder};
use crate::entity::merge::{
    merge_entity, open_entity, settle_arrivals, unmerge_entity, LateResolutions, MergeActor,
};
use crate::entity::ops::{
    entity_identity_get, entity_mention_record, entity_put_named, normalize_name,
    put_open_entity_ordered, MentionOrder, MentionWrite,
};
use crate::open_reference::{self, OpenReferenceKey, MAX_LATE_RESOLUTIONS_PER_KEY};
use crate::tables::entity::{
    EntityStanding, OpenIdentity, ENTITIES_TABLE, ENTITY_DESCRIPTION_KEYS_TABLE,
};
use crate::tables::merge_review_queue::{proposal_tier, MERGE_REVIEW_QUEUE_TABLE};
use brain_core::nodes::assertion_derivation::{
    CandidateCitation, CandidateEntity, CandidateEntityRef, CandidateRole, CandidateSlot,
    CitationRef, DescribedReferent, OpenReferent, ReferentKey,
};
use brain_core::nodes::{AssertionKind, ReferenceLabel, RoleIdentity, StructuralSlot};
use brain_core::{Entity, EntityId};
use redb::ReadableTable;
use redb::ReadableTableMetadata;

mod merge_class_verdicts;

/// One domain: the fixture entity type, a confirmed entity's name, a second
/// entity's name, the words a memory refers to the first by, and the
/// description those words carry.
struct Domain {
    entity_type: &'static str,
    name: &'static str,
    other: &'static str,
    words: &'static str,
    description: &'static str,
}

const DOMAINS: [Domain; 3] = [
    Domain {
        entity_type: "Person",
        name: "Ruth Adeyemi",
        other: "Omar Haddad",
        words: "the night nurse",
        description: "night nurse",
    },
    Domain {
        entity_type: "Concept",
        name: "gen-b2",
        other: "gen-c4",
        words: "the standby generator",
        description: "standby generator",
    },
    Domain {
        entity_type: "Organization",
        name: "Harlow Pike LLP",
        other: "Marsh Quill LLP",
        words: "the opposing firm",
        description: "opposing firm",
    },
];

/// A live confirmed entity of the fixture type `entity_type` named `name`.
fn put_entity(db: &crate::MetadataDb, entity_type: &str, name: &str) -> EntityId {
    // The type the active schema declares under that name, the types a
    // derivation resolves names in; an undeclared one is a fixture type.
    let vocabulary = vocabulary(db);
    let declared = vocabulary
        .resolve_entity_type(entity_type)
        .or_else(|| vocabulary.resolve_entity_type(&format!("acme:{entity_type}")));
    let txn = db.write_txn().unwrap();
    let kind = declared.unwrap_or_else(|| {
        crate::test_support::fixture_entity_type(&txn, NAMESPACE.raw(), entity_type)
    });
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

/// Records `spelling` as a confirmed spelling of `entity`.
fn add_spelling(db: &crate::MetadataDb, entity: EntityId, spelling: &str) {
    let txn = db.write_txn().unwrap();
    entity_mention_record(
        &txn,
        &keys(),
        entity,
        &MentionWrite::named(SUBJECT, SessionId(4), memory(1), AT + 1, spelling),
    )
    .unwrap();
    txn.commit().unwrap();
}

fn name_key(name: &str) -> OpenReferenceKey {
    OpenReferenceKey::name(&keys(), crate::TagGeneration::FIRST, name)
        .unwrap()
        .unwrap()
}

fn description_key(description: &str) -> OpenReferenceKey {
    OpenReferenceKey::description(&keys(), crate::TagGeneration::FIRST, description)
        .unwrap()
        .unwrap()
}

/// Holds `entity` under `description`.
fn describe(db: &crate::MetadataDb, entity: EntityId, description: &str) {
    let txn = db.write_txn().unwrap();
    let key = description_key(description);
    hold_description(&txn, scope(), entity, key, key.tag()).unwrap();
    txn.commit().unwrap();
}

/// An open entity cited as `words`, waiting under `identity`'s key of
/// `key_words`, created as admission creates one.
fn opened_entity(
    db: &crate::MetadataDb,
    words: &str,
    identity: OpenIdentity,
    key_words: &str,
    ambiguous_with: &[EntityId],
) -> EntityId {
    let txn = db.statement_write_txn().unwrap();
    let id = EntityId::new();
    put_open_entity_ordered(
        &txn,
        &keys(),
        scope(),
        id,
        identity,
        key_words,
        None,
        &MentionWrite::named(SUBJECT, SessionId(4), memory(1), AT, words),
        MentionOrder::Arrival,
    )
    .unwrap();
    let key = match identity {
        OpenIdentity::Named => name_key(key_words),
        OpenIdentity::Described => {
            let key = description_key(key_words);
            hold_description(&txn, scope(), id, key, key.tag()).unwrap();
            description_key(key_words)
        }
    };
    open_entity(&txn, scope(), id, &[key], ambiguous_with, AT).unwrap();
    txn.commit().unwrap();
    id
}

/// Settles the open entities waiting under `arrivals`.
fn settle(db: &crate::MetadataDb, arrivals: &[OpenReferenceKey]) -> LateResolutions {
    let txn = db.statement_write_txn().unwrap();
    let outcome = settle_arrivals(&txn, scope(), arrivals, AT + 2).unwrap();
    txn.commit().unwrap();
    outcome
}

/// The space's `(open, ambiguous)` reference counts.
fn counts(db: &crate::MetadataDb) -> (u64, u64) {
    let resolution = crate::space_settlement::read_status(&db.read_txn().unwrap())
        .unwrap()
        .resolution();
    (
        resolution.open_references(),
        resolution.ambiguous_references(),
    )
}

/// The space's `(open, ambiguous, unkeyed)` reference counts.
fn all_counts(db: &crate::MetadataDb) -> (u64, u64, u64) {
    let resolution = crate::space_settlement::read_status(&db.read_txn().unwrap())
        .unwrap()
        .resolution();
    (
        resolution.open_references(),
        resolution.ambiguous_references(),
        resolution.unkeyed_references(),
    )
}

fn row(db: &crate::MetadataDb, id: EntityId) -> crate::EntityMetadata {
    entity_identity_get(&db.read_txn().unwrap(), id)
        .unwrap()
        .unwrap()
}

/// The open entities waiting under `key`.
fn waiting(db: &crate::MetadataDb, key: OpenReferenceKey) -> Vec<EntityId> {
    let txn = db.write_txn().unwrap();
    let found = open_reference::matching(&txn, scope(), key, MAX_LATE_RESOLUTIONS_PER_KEY)
        .unwrap()
        .entities()
        .to_vec();
    txn.abort().unwrap();
    found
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

fn entity_count(db: &crate::MetadataDb) -> u64 {
    db.read_txn()
        .unwrap()
        .open_table(ENTITIES_TABLE)
        .unwrap()
        .len()
        .unwrap()
}

fn description_rows(db: &crate::MetadataDb) -> u64 {
    match db
        .read_txn()
        .unwrap()
        .open_table(ENTITY_DESCRIPTION_KEYS_TABLE)
    {
        Ok(table) => table.len().unwrap(),
        Err(redb::TableError::TableDoesNotExist(_)) => 0,
        Err(error) => panic!("{error}"),
    }
}

/// Publishes one fact of `text` whose subject is `subject`, quoted at
/// `quote` and labelled `label` with `identity`, with `verb` and `object`.
#[allow(clippy::too_many_arguments)]
fn publish(
    db: &crate::MetadataDb,
    memory_id: MemoryId,
    lsn: u64,
    text: &str,
    subject: CandidateEntity,
    quote: &str,
    (label, identity): (ReferenceLabel, RoleIdentity),
    (verb, object): (&str, &str),
    opened: Option<&OpenReferent>,
) {
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let vocabulary = vocabulary(db);
    let mut input = FixtureExtraction::new(&vocabulary, text, &[]);
    input.ingested_at(AT);
    input.push(
        AssertionKind::Event,
        verb,
        vec![
            CandidateRole::Slot {
                slot: StructuralSlot::Subject,
                value: CandidateSlot::Entity(subject),
            },
            CandidateRole::Slot {
                slot: StructuralSlot::Object,
                value: CandidateSlot::Literal {
                    text: object.into(),
                    citation: CandidateCitation::Quote(CitationRef::Text(citation(text, object))),
                },
            },
        ],
        Vec::new(),
        None,
    );
    input.labelled_as(quote, label, identity);
    if let Some(referent) = opened {
        input.opened_role(StructuralSlot::Subject, referent);
    }
    input.publish(db, memory_id, lsn);
}

/// A described subject cited at `words` with `description`.
fn described(text: &str, words: &str, description: &str) -> CandidateEntity {
    CandidateEntity::new(
        CandidateEntityRef::Described(
            DescribedReferent::new(
                citation(text, words),
                ReferenceLabel::Described,
                description,
                None,
            )
            .unwrap(),
        ),
        None,
        false,
    )
}

/// The open entity of the space cited by `words`, if any.
fn open_entity_cited(db: &crate::MetadataDb, words: &str) -> Option<EntityId> {
    let read = db.read_txn().unwrap();
    let ids: Vec<EntityId> = read
        .open_table(ENTITIES_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|entry| EntityId::from_bytes(entry.unwrap().0.value()))
        .collect();
    ids.into_iter().find(|id| {
        let open = entity_identity_get(&read, *id)
            .unwrap()
            .is_some_and(|row| row.standing() == EntityStanding::Open);
        open && crate::entity::ops::entity_get(&read, &keys(), *id)
            .unwrap()
            .is_some_and(|entity| entity.canonical_name.as_deref() == Some(words))
    })
}

#[test]
fn a_described_referent_binds_the_one_holder_of_its_description() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let holder = put_entity(&db, domain.entity_type, domain.name);
        describe(&db, holder, domain.description);
        let before = entity_count(&db);
        let text = format!("{} reported a fault.", domain.words);
        publish(
            &db,
            memory(1),
            1,
            &text,
            described(&text, domain.words, domain.description),
            domain.words,
            (ReferenceLabel::Described, RoleIdentity::Particular),
            ("reported", "a fault"),
            None,
        );
        assert_eq!(
            entity_count(&db),
            before,
            "{}: no entity is minted",
            domain.words
        );
        assert_eq!(
            counts(&db),
            (0, 0),
            "{}: nothing is left open",
            domain.words
        );
    }
}

#[test]
fn a_described_referent_with_no_holder_opens_an_entity_named_by_its_words() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let text = format!("{} reported a fault.", domain.words);
        publish(
            &db,
            memory(1),
            1,
            &text,
            described(&text, domain.words, domain.description),
            domain.words,
            (ReferenceLabel::Described, RoleIdentity::Particular),
            ("reported", "a fault"),
            None,
        );
        let open = open_entity_cited(&db, domain.words)
            .unwrap_or_else(|| panic!("{}: an open entity holds the fact", domain.words));
        assert_eq!(
            row(&db, open).entity_type(),
            crate::entity::ops::OPEN_ASSERTION_ENTITY_TYPE
        );
        assert_eq!(
            counts(&db),
            (1, 0),
            "{}: one reference is open",
            domain.words
        );
        assert_eq!(
            waiting(&db, description_key(domain.description)),
            vec![open],
            "{}: it waits under its description",
            domain.words
        );
        assert!(
            waiting(&db, name_key(domain.words)).is_empty(),
            "{}: its words are never a name it waits under",
            domain.words
        );
    }
}

#[test]
fn a_described_referent_two_entities_hold_is_opened_for_review_with_both() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let first = put_entity(&db, domain.entity_type, domain.name);
        let second = put_entity(&db, domain.entity_type, domain.other);
        describe(&db, first, domain.description);
        describe(&db, second, domain.description);
        let text = format!("{} reported a fault.", domain.words);
        publish(
            &db,
            memory(1),
            1,
            &text,
            described(&text, domain.words, domain.description),
            domain.words,
            (ReferenceLabel::Described, RoleIdentity::Particular),
            ("reported", "a fault"),
            None,
        );
        let open = open_entity_cited(&db, domain.words).expect("an open entity holds the fact");
        let mut proposals = reference_proposals(&db);
        proposals.sort();
        let mut expected = vec![(open, first), (open, second)];
        expected.sort();
        assert_eq!(
            proposals, expected,
            "{}: both holders go to review",
            domain.words
        );
        assert_eq!(counts(&db), (1, 1), "{}: open and ambiguous", domain.words);
        assert_eq!(
            row(&db, open).merged_into(),
            None,
            "{}: never guessed",
            domain.words
        );
    }
}

#[test]
fn an_open_named_referent_resolves_by_name_confirmed_alias_or_single_stated_alias() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let entity = put_entity(&db, domain.entity_type, domain.name);
        add_spelling(&db, entity, domain.other);
        let stated = format!("{} desk", domain.name);
        let txn = db.write_txn().unwrap();
        crate::entity::ops::entity_record_resolved_alias(
            &txn,
            &keys(),
            entity,
            brain_core::nodes::entity::AliasEvidence::Stated,
            &MentionWrite::named(SUBJECT, SessionId(4), memory(1), AT + 1, stated.as_str()),
            MentionOrder::Arrival,
        )
        .unwrap();
        txn.commit().unwrap();
        let before = entity_count(&db);
        for (lsn, name) in (1..).zip([domain.name, domain.other, stated.as_str()]) {
            let text = format!("{} signed the order.", domain.words);
            let referent = OpenReferent::new(
                domain.words,
                Some(citation(&text, domain.words)),
                ReferenceLabel::Described,
                Some(ReferentKey::named(name, None).unwrap()),
                None,
            )
            .unwrap();
            publish(
                &db,
                memory(lsn),
                lsn,
                &text,
                CandidateEntity::new(CandidateEntityRef::Open(referent), None, false),
                domain.words,
                (ReferenceLabel::Described, RoleIdentity::Particular),
                ("signed", "the order"),
                None,
            );
            assert_eq!(
                entity_count(&db),
                before,
                "{name}: binds the existing entity"
            );
            assert_eq!(counts(&db), (0, 0), "{name}: nothing is left open");
        }
    }
}

#[test]
fn an_open_named_referent_no_identity_names_opens_and_keeps_its_fact() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let text = format!("{} signed the order.", domain.words);
        let referent = OpenReferent::new(
            domain.words,
            Some(citation(&text, domain.words)),
            ReferenceLabel::Described,
            Some(ReferentKey::named(domain.name, Some(domain.description)).unwrap()),
            None,
        )
        .unwrap();
        publish(
            &db,
            memory(1),
            1,
            &text,
            CandidateEntity::new(CandidateEntityRef::Open(referent), None, false),
            domain.words,
            (ReferenceLabel::Described, RoleIdentity::Particular),
            ("signed", "the order"),
            None,
        );
        let open = open_entity_cited(&db, domain.words).expect("an open entity holds the fact");
        assert_eq!(waiting(&db, name_key(domain.name)), vec![open]);
        assert_eq!(counts(&db), (1, 0));
        assert_eq!(
            description_rows(&db),
            0,
            "{}: an open entity's description is no holder's key",
            domain.words
        );

        let confirmed = put_entity(&db, domain.entity_type, domain.name);
        let outcome = settle(&db, &[name_key(domain.name)]);
        assert_eq!(outcome.merged, vec![(open, confirmed)], "{}", domain.words);
        assert_eq!(counts(&db), (0, 0), "{}: resolved", domain.words);
    }
}

#[test]
fn an_open_role_without_a_key_keeps_its_words_and_mints_nothing() {
    for (text, words, verb, object) in [
        (
            "They approved the transfer.",
            "They",
            "approved",
            "the transfer",
        ),
        ("It overheated twice.", "It", "overheated", "twice"),
        (
            "Someone filed the motion.",
            "Someone",
            "filed",
            "the motion",
        ),
    ] {
        let (_dir, db, _) = fixture();
        let before = entity_count(&db);
        let referent = OpenReferent::new(
            words,
            Some(citation(text, words)),
            ReferenceLabel::ProForm,
            None,
            None,
        )
        .unwrap();
        publish(
            &db,
            memory(1),
            1,
            text,
            CandidateEntity::new(CandidateEntityRef::Open(referent.clone()), None, false),
            words,
            (ReferenceLabel::ProForm, RoleIdentity::Particular),
            (verb, object),
            Some(&referent),
        );
        assert_eq!(entity_count(&db), before, "{words}: no entity is minted");
        assert_eq!(
            all_counts(&db),
            (0, 0, 1),
            "{words}: the words are counted unkeyed, never open"
        );
    }
}

#[test]
fn generic_words_never_hold_a_description_key() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let before = entity_count(&db);
        let text = format!("{} reported a fault.", domain.words);
        publish(
            &db,
            memory(1),
            1,
            &text,
            described(&text, domain.words, domain.description),
            domain.words,
            (ReferenceLabel::Described, RoleIdentity::Generic),
            ("reported", "a fault"),
            None,
        );
        assert_eq!(description_rows(&db), 0, "{}", domain.words);
        assert_eq!(entity_count(&db), before, "{}", domain.words);
        assert_eq!(counts(&db), (0, 0), "{}", domain.words);
    }
}

#[test]
fn a_description_names_only_its_one_confirmed_holder() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let tag = description_key(domain.description).tag();
        let holder = |db: &crate::MetadataDb| {
            let txn = db.write_txn().unwrap();
            let found = description_holder(&txn, scope(), tag).unwrap();
            txn.abort().unwrap();
            found
        };
        assert_eq!(holder(&db), DescriptionHolder::Absent);
        let open = opened_entity(
            &db,
            domain.words,
            OpenIdentity::Described,
            domain.description,
            &[],
        );
        assert_eq!(
            holder(&db),
            DescriptionHolder::Absent,
            "an open holder is none"
        );
        let first = put_entity(&db, domain.entity_type, domain.name);
        describe(&db, first, domain.description);
        assert_eq!(holder(&db), DescriptionHolder::One(first));
        let second = put_entity(&db, domain.entity_type, domain.other);
        describe(&db, second, domain.description);
        let mut both = vec![first, second];
        both.sort();
        assert_eq!(holder(&db), DescriptionHolder::Several(both));
        assert_ne!(open, first);
    }
}

#[test]
fn identity_arriving_for_a_description_merges_one_holder_and_reviews_two() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let open = opened_entity(
            &db,
            domain.words,
            OpenIdentity::Described,
            domain.description,
            &[],
        );
        let first = put_entity(&db, domain.entity_type, domain.name);
        let second = put_entity(&db, domain.entity_type, domain.other);
        describe(&db, first, domain.description);
        describe(&db, second, domain.description);
        let outcome = settle(&db, &[description_key(domain.description)]);
        assert!(outcome.merged.is_empty(), "{}: never guessed", domain.words);
        assert_eq!(outcome.reviewed, vec![open]);
        assert_eq!(counts(&db), (1, 1), "{}: open and ambiguous", domain.words);

        let (_dir, db, _) = fixture();
        let open = opened_entity(
            &db,
            domain.words,
            OpenIdentity::Described,
            domain.description,
            &[],
        );
        let only = put_entity(&db, domain.entity_type, domain.name);
        describe(&db, only, domain.description);
        let outcome = settle(&db, &[description_key(domain.description)]);
        assert_eq!(outcome.merged, vec![(open, only)], "{}", domain.words);
        assert_eq!(counts(&db), (0, 0), "{}", domain.words);
        assert!(waiting(&db, description_key(domain.description)).is_empty());
    }
}

#[test]
fn many_open_references_resolve_when_one_entity_takes_all_their_names() {
    const N: usize = 12;
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let names: Vec<String> = (0..N).map(|i| format!("{} {i}", domain.other)).collect();
        let opens: Vec<EntityId> = names
            .iter()
            .map(|name| opened_entity(&db, domain.words, OpenIdentity::Named, name, &[]))
            .collect();
        assert_eq!(counts(&db), (N as u64, 0));
        let survivor = put_entity(&db, domain.entity_type, domain.name);
        for name in &names {
            add_spelling(&db, survivor, name);
        }
        let keys: Vec<OpenReferenceKey> = names.iter().map(|name| name_key(name)).collect();
        let outcome = settle(&db, &keys);
        let mut merged: Vec<EntityId> = outcome.merged.iter().map(|(open, _)| *open).collect();
        merged.sort();
        let mut expected = opens.clone();
        expected.sort();
        assert_eq!(
            merged, expected,
            "{}: every open entity merges",
            domain.words
        );
        assert!(outcome.merged.iter().all(|(_, into)| *into == survivor));
        assert_eq!(counts(&db), (0, 0), "{}: all resolved", domain.words);
    }
}

#[test]
fn more_open_entities_under_one_key_than_a_survivor_absorbs_go_to_review() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let shared = name_key(domain.name);
        let opens: Vec<EntityId> = (0..=MAX_LATE_RESOLUTIONS_PER_KEY)
            .map(|i| {
                let id = opened_entity(
                    &db,
                    domain.words,
                    OpenIdentity::Named,
                    &format!("{} {i}", domain.other),
                    &[],
                );
                let txn = db.write_txn().unwrap();
                open_reference::register(&txn, scope(), id, &[shared]).unwrap();
                txn.commit().unwrap();
                id
            })
            .collect();
        let survivor = put_entity(&db, domain.entity_type, domain.name);
        let outcome = settle(&db, &[shared]);
        assert!(
            outcome.merged.is_empty(),
            "{}: no blind merge",
            domain.words
        );
        assert_eq!(outcome.reviewed.len(), MAX_LATE_RESOLUTIONS_PER_KEY);
        assert!(outcome.reviewed.iter().all(|id| opens.contains(id)));
        assert_eq!(
            counts(&db),
            (opens.len() as u64, MAX_LATE_RESOLUTIONS_PER_KEY as u64),
            "{}: each reviewed entity is one ambiguity",
            domain.words
        );
        assert!(reference_proposals(&db)
            .iter()
            .all(|(_, candidate)| *candidate == survivor));
    }
}

#[test]
fn unmerging_a_late_merge_reopens_the_reference_and_its_key_never_resolves_it_back() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let open = opened_entity(&db, domain.words, OpenIdentity::Named, domain.name, &[]);
        let survivor = put_entity(&db, domain.entity_type, domain.name);
        let outcome = settle(&db, &[name_key(domain.name)]);
        assert_eq!(outcome.merged, vec![(open, survivor)]);
        assert_eq!(counts(&db), (0, 0));
        assert!(waiting(&db, name_key(domain.name)).is_empty());

        let txn = db.statement_write_txn().unwrap();
        assert_eq!(
            unmerge_entity(&txn, open, MergeActor::System, AT + 3).unwrap(),
            survivor
        );
        txn.commit().unwrap();
        assert_eq!(row(&db, open).merged_into(), None);
        assert_eq!(row(&db, open).standing(), EntityStanding::Open);
        assert_eq!(counts(&db), (1, 0), "{}: open again", domain.words);
        assert_eq!(waiting(&db, name_key(domain.name)), vec![open]);

        let outcome = settle(&db, &[name_key(domain.name)]);
        assert!(outcome.merged.is_empty(), "{}: {outcome:?}", domain.words);
        assert!(outcome.reviewed.is_empty(), "{}: {outcome:?}", domain.words);
        assert_eq!(
            row(&db, open).merged_into(),
            None,
            "{}: the unmerge stands",
            domain.words
        );
        assert_eq!(counts(&db), (1, 0), "{}: still open", domain.words);
        assert!(
            reference_proposals(&db).is_empty(),
            "{}: nothing to review",
            domain.words
        );
    }
}

#[test]
fn merging_an_open_entity_by_hand_resolves_it_whatever_its_type() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let open = opened_entity(&db, domain.words, OpenIdentity::Named, domain.other, &[]);
        let survivor = put_entity(&db, domain.entity_type, domain.name);
        let txn = db.statement_write_txn().unwrap();
        merge_entity(
            &txn,
            survivor,
            open,
            1.0,
            "reviewed".into(),
            MergeActor::System,
            crate::entity::merge::MergeAuthority::Reviewer,
            60,
            AT + 2,
        )
        .unwrap();
        txn.commit().unwrap();
        assert_eq!(row(&db, open).merged_into(), Some(survivor));
        assert_eq!(counts(&db), (0, 0), "{}", domain.words);
        assert!(waiting(&db, name_key(domain.other)).is_empty());
    }
}

/// Holds `entity` under `description` scoped to `anchor`, as memory 2 stated.
fn describe_anchored(
    db: &crate::MetadataDb,
    entity: EntityId,
    description: &str,
    anchor: EntityId,
) {
    let txn = db.write_txn().unwrap();
    crate::entity::descriptions::describe_entity(
        &txn,
        &keys(),
        scope(),
        entity,
        description,
        Some(anchor),
        crate::entity::key_words::StatedBy {
            memory: memory(2),
            subject: Some(SUBJECT),
        },
    )
    .unwrap()
    .expect("a description");
    txn.commit().unwrap();
}

/// Merges `merged` into `survivor` by hand.
fn merge_by_hand(db: &crate::MetadataDb, survivor: EntityId, merged: EntityId) {
    let txn = db.statement_write_txn().unwrap();
    merge_entity(
        &txn,
        survivor,
        merged,
        1.0,
        "reviewed".into(),
        MergeActor::System,
        crate::entity::merge::MergeAuthority::Reviewer,
        60,
        AT + 2,
    )
    .unwrap();
    txn.commit().unwrap();
}

#[test]
fn a_description_anchored_to_a_merged_entity_moves_to_the_survivor_keeping_one_holder() {
    for domain in DOMAINS {
        let (_dir, mut db, _) = fixture();
        db.set_entity_keys(std::sync::Arc::new(keys()));
        let anchored = |anchor: EntityId| {
            OpenReferenceKey::anchored_description(
                &keys(),
                crate::TagGeneration::FIRST,
                domain.description,
                Some(anchor),
            )
            .unwrap()
            .unwrap()
            .tag()
        };
        let holder = |db: &crate::MetadataDb, anchor: EntityId| {
            let txn = db.write_txn().unwrap();
            let found = description_holder(&txn, scope(), anchored(anchor)).unwrap();
            txn.abort().unwrap();
            found
        };
        // "my night nurse", said by a speaker later found to be a duplicate.
        let speaker = put_entity(&db, "Person", "Velk Arun");
        let duplicate = put_entity(&db, "Person", "Velk A.");
        let held = put_entity(&db, domain.entity_type, domain.name);
        describe_anchored(&db, held, domain.description, duplicate);
        assert_eq!(holder(&db, duplicate), DescriptionHolder::One(held));
        assert_eq!(holder(&db, speaker), DescriptionHolder::Absent);

        merge_by_hand(&db, speaker, duplicate);
        assert_eq!(
            holder(&db, speaker),
            DescriptionHolder::One(held),
            "{}: the description now speaks of the survivor's",
            domain.words
        );
        assert_eq!(holder(&db, duplicate), DescriptionHolder::Absent);

        // The survivor already holding another entity under the same
        // description: the re-anchored one makes it ambiguous, never a guess.
        let (_dir, mut db, _) = fixture();
        db.set_entity_keys(std::sync::Arc::new(keys()));
        let speaker = put_entity(&db, "Person", "Velk Arun");
        let duplicate = put_entity(&db, "Person", "Velk A.");
        let held = put_entity(&db, domain.entity_type, domain.name);
        let other = put_entity(&db, domain.entity_type, domain.other);
        describe_anchored(&db, held, domain.description, duplicate);
        describe_anchored(&db, other, domain.description, speaker);
        merge_by_hand(&db, speaker, duplicate);
        let mut both = vec![held, other];
        both.sort();
        assert_eq!(
            holder(&db, speaker),
            DescriptionHolder::Several(both),
            "{}: two holders of one description of the survivor",
            domain.words
        );
    }
}

/// Unmerges `merged` by hand.
fn unmerge_by_hand(db: &crate::MetadataDb, merged: EntityId) {
    let txn = db.statement_write_txn().unwrap();
    unmerge_entity(&txn, merged, MergeActor::System, AT + 3).unwrap();
    txn.commit().unwrap();
}

/// An open entity cited as `words`, waiting under `description` scoped to
/// `anchor`, created as admission creates one.
fn opened_anchored(
    db: &crate::MetadataDb,
    words: &str,
    description: &str,
    anchor: EntityId,
) -> EntityId {
    let txn = db.statement_write_txn().unwrap();
    let id = EntityId::new();
    put_open_entity_ordered(
        &txn,
        &keys(),
        scope(),
        id,
        OpenIdentity::Described,
        description,
        Some(anchor),
        &MentionWrite::named(SUBJECT, SessionId(4), memory(2), AT, words),
        MentionOrder::Arrival,
    )
    .unwrap();
    let (key, _) = crate::entity::descriptions::describe_entity(
        &txn,
        &keys(),
        scope(),
        id,
        description,
        Some(anchor),
        crate::entity::key_words::StatedBy {
            memory: memory(2),
            subject: Some(SUBJECT),
        },
    )
    .unwrap()
    .expect("a description");
    open_entity(&txn, scope(), id, &[key], &[], AT).unwrap();
    txn.commit().unwrap();
    id
}

#[test]
fn unmerging_an_anchor_returns_the_descriptions_its_merge_moved() {
    for domain in DOMAINS {
        let anchored = |anchor: EntityId| {
            OpenReferenceKey::anchored_description(
                &keys(),
                crate::TagGeneration::FIRST,
                domain.description,
                Some(anchor),
            )
            .unwrap()
            .unwrap()
        };
        let holder = |db: &crate::MetadataDb, anchor: EntityId| {
            let txn = db.write_txn().unwrap();
            let found = description_holder(&txn, scope(), anchored(anchor).tag()).unwrap();
            txn.abort().unwrap();
            found
        };
        let (_dir, mut db, _) = fixture();
        db.set_entity_keys(std::sync::Arc::new(keys()));
        let speaker = put_entity(&db, "Person", "Velk Arun");
        let duplicate = put_entity(&db, "Person", "Velk A.");
        let held = put_entity(&db, domain.entity_type, domain.name);
        let other = put_entity(&db, domain.entity_type, domain.other);
        describe_anchored(&db, held, domain.description, duplicate);
        describe_anchored(&db, other, domain.description, speaker);
        merge_by_hand(&db, speaker, duplicate);
        unmerge_by_hand(&db, duplicate);
        assert_eq!(
            holder(&db, duplicate),
            DescriptionHolder::One(held),
            "{}: the description speaks of the unmerged entity's again",
            domain.words
        );
        assert_eq!(
            holder(&db, speaker),
            DescriptionHolder::One(other),
            "{}: the survivor keeps only its own",
            domain.words
        );
    }
}

#[test]
fn an_open_entity_waiting_under_a_merged_anchor_waits_under_the_survivor_until_unmerged() {
    for domain in DOMAINS {
        let anchored = |anchor: EntityId| {
            OpenReferenceKey::anchored_description(
                &keys(),
                crate::TagGeneration::FIRST,
                domain.description,
                Some(anchor),
            )
            .unwrap()
            .unwrap()
        };
        let (_dir, mut db, _) = fixture();
        db.set_entity_keys(std::sync::Arc::new(keys()));
        let speaker = put_entity(&db, "Person", "Velk Arun");
        let duplicate = put_entity(&db, "Person", "Velk A.");
        let open = opened_anchored(&db, domain.words, domain.description, duplicate);
        assert_eq!(waiting(&db, anchored(duplicate)), vec![open]);
        assert_eq!(counts(&db), (1, 0));

        merge_by_hand(&db, speaker, duplicate);
        assert_eq!(
            waiting(&db, anchored(speaker)),
            vec![open],
            "{}: waits under the survivor's description",
            domain.words
        );
        assert!(waiting(&db, anchored(duplicate)).is_empty());
        assert_eq!(counts(&db), (1, 0), "{}: still open", domain.words);

        unmerge_by_hand(&db, duplicate);
        assert_eq!(
            waiting(&db, anchored(duplicate)),
            vec![open],
            "{}: waits under the unmerged entity's description again",
            domain.words
        );
        assert!(waiting(&db, anchored(speaker)).is_empty());
        assert_eq!(counts(&db), (1, 0), "{}: still open", domain.words);

        // The survivor's description already held: the merge resolves the
        // open entity into its holder.
        let (_dir, mut db, _) = fixture();
        db.set_entity_keys(std::sync::Arc::new(keys()));
        let speaker = put_entity(&db, "Person", "Velk Arun");
        let duplicate = put_entity(&db, "Person", "Velk A.");
        let held = put_entity(&db, domain.entity_type, domain.name);
        describe_anchored(&db, held, domain.description, speaker);
        let open = opened_anchored(&db, domain.words, domain.description, duplicate);
        merge_by_hand(&db, speaker, duplicate);
        assert_eq!(
            row(&db, open).merged_into(),
            Some(held),
            "{}: resolved into the survivor's holder",
            domain.words
        );
        assert_eq!(counts(&db), (0, 0), "{}: resolved", domain.words);
    }
}

/// Runs `transition` of the FORGET of `memory_id`.
fn forget(
    db: &crate::MetadataDb,
    memory_id: MemoryId,
    transition: crate::space_forget_cascade::SpaceForgetTransition,
    at: u64,
) {
    let txn = db.statement_write_txn().unwrap();
    crate::space_forget_cascade::apply_space_forget_cascade(
        &txn,
        scope(),
        memory_id,
        transition,
        at,
        crate::cascade::ForgetGrace::DEFAULT,
    )
    .unwrap();
    txn.commit().unwrap();
}

/// Reverts the soft FORGET of `memory_id`.
fn restore(db: &crate::MetadataDb, memory_id: MemoryId, at: u64) {
    let txn = db.statement_write_txn().unwrap();
    crate::space_forget_cascade::revert_space_forget(&txn, scope(), memory_id, at).unwrap();
    txn.commit().unwrap();
}

/// Publishes `text` at `lsn` as `memory_id`, its subject a pro-form kept
/// open as its words with no key.
fn publish_keyless(
    db: &crate::MetadataDb,
    memory_id: MemoryId,
    lsn: u64,
    (text, words, verb, object): (&str, &str, &str, &str),
) {
    let referent = OpenReferent::new(
        words,
        Some(citation(text, words)),
        ReferenceLabel::ProForm,
        None,
        None,
    )
    .unwrap();
    publish(
        db,
        memory_id,
        lsn,
        text,
        CandidateEntity::new(CandidateEntityRef::Open(referent.clone()), None, false),
        words,
        (ReferenceLabel::ProForm, RoleIdentity::Particular),
        (verb, object),
        Some(&referent),
    );
}

#[test]
fn a_keyless_role_is_counted_unkeyed_once_across_republish_and_forget() {
    use crate::space_forget_cascade::SpaceForgetTransition;
    for said in [
        ("She restarted it.", "She", "restarted", "it"),
        ("It overheated twice.", "It", "overheated", "twice"),
        (
            "Someone filed the motion.",
            "Someone",
            "filed",
            "the motion",
        ),
    ] {
        let (_dir, db, _) = fixture();
        publish_keyless(&db, memory(1), 1, said);
        assert_eq!(all_counts(&db), (0, 0, 1), "{}: counted unkeyed", said.0);
        publish_keyless(&db, memory(1), 2, said);
        assert_eq!(
            all_counts(&db),
            (0, 0, 1),
            "{}: republished, counted once",
            said.0
        );
        forget(
            &db,
            memory(1),
            SpaceForgetTransition::SoftFromActive,
            AT + 10,
        );
        assert_eq!(
            all_counts(&db),
            (0, 0, 0),
            "{}: forgotten, withdrawn",
            said.0
        );
        restore(&db, memory(1), AT + 20);
        assert_eq!(
            all_counts(&db),
            (0, 0, 1),
            "{}: restored, counted again",
            said.0
        );
        forget(
            &db,
            memory(1),
            SpaceForgetTransition::HardFromActive,
            AT + 30,
        );
        assert_eq!(all_counts(&db), (0, 0, 0), "{}: forgotten for good", said.0);
        forget(&db, memory(1), SpaceForgetTransition::HardFromSoft, AT + 40);
        assert_eq!(
            all_counts(&db),
            (0, 0, 0),
            "{}: nothing is withdrawn twice",
            said.0
        );
    }
}

#[test]
fn reopening_an_entity_with_no_keys_counts_nothing() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let entity = put_entity(&db, domain.entity_type, domain.name);
        let txn = db.write_txn().unwrap();
        {
            let mut table = txn.open_table(ENTITIES_TABLE).unwrap();
            let row = table.get(&entity.to_bytes()).unwrap().unwrap().value();
            table
                .insert(&entity.to_bytes(), row.opened(OpenIdentity::Described))
                .unwrap();
        }
        open_entity(&txn, scope(), entity, &[], &[], AT).unwrap();
        txn.commit().unwrap();
        assert_eq!(
            counts(&db),
            (0, 0),
            "{}: no key opens nothing",
            domain.words
        );

        let txn = db.statement_write_txn().unwrap();
        crate::entity::merge::settle_open_support(&txn, &row(&db, entity), None, AT).unwrap();
        txn.commit().unwrap();
        assert_eq!(
            counts(&db),
            (0, 0),
            "{}: cited and reopened with no key, never counted",
            domain.words
        );
        forget(
            &db,
            memory(1),
            crate::space_forget_cascade::SpaceForgetTransition::HardFromActive,
            AT + 10,
        );
        assert_eq!(
            counts(&db),
            (0, 0),
            "{}: discarded with no key, never counted",
            domain.words
        );
    }
}

#[test]
fn forgetting_the_last_citing_memory_discards_the_open_reference_and_restore_reopens_it() {
    use crate::space_forget_cascade::SpaceForgetTransition;
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let text = format!("{} reported a fault.", domain.words);
        for (lsn, memory_id) in [(1, memory(1)), (2, memory(2))] {
            publish(
                &db,
                memory_id,
                lsn,
                &text,
                described(&text, domain.words, domain.description),
                domain.words,
                (ReferenceLabel::Described, RoleIdentity::Particular),
                ("reported", "a fault"),
                None,
            );
        }
        assert_eq!(counts(&db), (1, 0), "{}: one open reference", domain.words);
        forget(
            &db,
            memory(1),
            SpaceForgetTransition::SoftFromActive,
            AT + 10,
        );
        assert_eq!(counts(&db), (1, 0), "{}: still cited", domain.words);
        forget(
            &db,
            memory(2),
            SpaceForgetTransition::SoftFromActive,
            AT + 11,
        );
        assert_eq!(counts(&db), (0, 0), "{}: no memory cites it", domain.words);
        restore(&db, memory(2), AT + 20);
        assert_eq!(counts(&db), (1, 0), "{}: open again", domain.words);
    }
}

/// A domain whose confirmed entity is named by the words a description of
/// it carries.
const NAMED_AS_DESCRIBED: [(&str, &str, &str); 3] = [
    ("Person", "the night nurse", "night nurse"),
    ("Concept", "the standby generator", "standby generator"),
    ("Organization", "the opposing firm", "opposing firm"),
];

/// A fixture type other than `entity_type`, for a second entity spelled
/// alike.
fn other_type(entity_type: &str) -> &'static str {
    if entity_type == "Concept" {
        "Person"
    } else {
        "Concept"
    }
}

#[test]
fn a_description_spelling_the_name_of_one_confirmed_entity_binds_it_at_admission() {
    for (entity_type, words, description) in NAMED_AS_DESCRIBED {
        let (_dir, db, _) = fixture();
        let named = put_entity(&db, entity_type, description);
        let before = entity_count(&db);
        let text = format!("{words} reported a fault.");
        publish(
            &db,
            memory(1),
            1,
            &text,
            described(&text, words, description),
            words,
            (ReferenceLabel::Described, RoleIdentity::Particular),
            ("reported", "a fault"),
            None,
        );
        assert_eq!(entity_count(&db), before, "{words}: no entity is minted");
        assert_eq!(counts(&db), (0, 0), "{words}: nothing is left open");
        assert!(
            open_entity_cited(&db, words).is_none(),
            "{words}: the named entity holds the fact: {named:?}"
        );
    }
}

#[test]
fn a_description_spelling_a_name_two_confirmed_entities_hold_is_opened_for_review_with_both() {
    for (entity_type, words, description) in NAMED_AS_DESCRIBED {
        let (_dir, db, _) = fixture();
        let first = put_entity(&db, entity_type, description);
        let second = put_entity(&db, other_type(entity_type), description);
        let text = format!("{words} reported a fault.");
        publish(
            &db,
            memory(1),
            1,
            &text,
            described(&text, words, description),
            words,
            (ReferenceLabel::Described, RoleIdentity::Particular),
            ("reported", "a fault"),
            None,
        );
        let open = open_entity_cited(&db, words).expect("an open entity holds the fact");
        let mut proposals = reference_proposals(&db);
        proposals.sort();
        let mut expected = vec![(open, first), (open, second)];
        expected.sort();
        assert_eq!(proposals, expected, "{words}: both holders go to review");
        assert_eq!(counts(&db), (1, 1), "{words}: open and ambiguous");
    }
}

#[test]
fn a_name_arriving_later_resolves_the_open_entity_its_words_describe() {
    for (entity_type, words, description) in NAMED_AS_DESCRIBED {
        let (_dir, db, _) = fixture();
        let open = opened_entity(&db, words, OpenIdentity::Described, description, &[]);
        assert_eq!(counts(&db), (1, 0), "{words}: one reference is open");
        let named = put_entity(&db, entity_type, description);
        let outcome = settle(&db, &[name_key(description)]);
        assert_eq!(
            outcome.merged,
            vec![(open, named)],
            "{words}: merged into the name"
        );
        assert_eq!(counts(&db), (0, 0), "{words}: the reference is resolved");
        assert_eq!(row(&db, open).merged_into(), Some(named), "{words}");
    }
}

#[test]
fn a_name_two_confirmed_entities_hold_sends_the_open_entity_its_words_describe_to_review() {
    for (entity_type, words, description) in NAMED_AS_DESCRIBED {
        let (_dir, db, _) = fixture();
        let open = opened_entity(&db, words, OpenIdentity::Described, description, &[]);
        let first = put_entity(&db, entity_type, description);
        let second = put_entity(&db, other_type(entity_type), description);
        let outcome = settle(&db, &[name_key(description)]);
        assert!(
            outcome.merged.is_empty(),
            "{words}: nothing is merged blind"
        );
        assert_eq!(outcome.reviewed, vec![open], "{words}");
        let mut proposals = reference_proposals(&db);
        proposals.sort();
        let mut expected = vec![(open, first), (open, second)];
        expected.sort();
        assert_eq!(proposals, expected, "{words}: both holders go to review");
        assert_eq!(row(&db, open).standing(), EntityStanding::Open, "{words}");
    }
}

#[test]
fn a_scoped_description_is_never_resolved_by_a_name_its_words_spell() {
    for (entity_type, words, description) in NAMED_AS_DESCRIBED {
        let (_dir, db, _) = fixture();
        let anchor = put_entity(&db, "Person", "Imani Okafor");
        let txn = db.statement_write_txn().unwrap();
        let open = EntityId::new();
        put_open_entity_ordered(
            &txn,
            &keys(),
            scope(),
            open,
            OpenIdentity::Described,
            description,
            Some(anchor),
            &MentionWrite::named(SUBJECT, SessionId(4), memory(1), AT, words),
            MentionOrder::Arrival,
        )
        .unwrap();
        let key = OpenReferenceKey::anchored_description(
            &keys(),
            crate::TagGeneration::FIRST,
            description,
            Some(anchor),
        )
        .unwrap()
        .unwrap();
        let unanchored = description_key(description).tag();
        hold_description(&txn, scope(), open, key, unanchored).unwrap();
        open_entity(&txn, scope(), open, &[key], &[], AT).unwrap();
        txn.commit().unwrap();
        put_entity(&db, entity_type, description);
        let outcome = settle(&db, &[name_key(description)]);
        assert!(outcome.merged.is_empty(), "{words}: {outcome:?}");
        assert_eq!(row(&db, open).standing(), EntityStanding::Open, "{words}");
    }
}

#[test]
fn a_description_and_the_name_it_spells_in_one_memory_are_one_entity_whichever_comes_first() {
    for ((words, description, name), described_first) in [
        ("The pairs", "boots", "Boots"),
        ("The unit", "generator", "Generator"),
        ("The firm", "harlow", "Harlow"),
    ]
    .into_iter()
    .flat_map(|domain| [(domain, true), (domain, false)])
    {
        let (_dir, db, _) = fixture();
        let text = format!("{words} were returned. {name} arrived late.");
        let text = text.as_str();
        let vocabulary = vocabulary(&db);
        let mut input = FixtureExtraction::new(&vocabulary, text, &[]);
        input.ingested_at(AT);
        let mut named = CandidateEntity::named(citation(text, name), name, None).unwrap();
        if let CandidateEntityRef::Named(mention) = &mut named.reference {
            mention.label = vocabulary
                .detection_labels()
                .groups()
                .iter()
                .flat_map(|group| &group.labels)
                .find(|label| label.key.rsplit(':').next() == Some("thing"))
                .map(|label| label.id);
        }
        let facts = [
            ("returned", described(text, words, description), true),
            ("arrived", named, false),
        ];
        let order: Vec<_> = if described_first {
            facts.into_iter().collect()
        } else {
            facts.into_iter().rev().collect()
        };
        for (verb, subject, is_described) in order {
            input.push(
                AssertionKind::Event,
                verb,
                vec![CandidateRole::Slot {
                    slot: StructuralSlot::Subject,
                    value: CandidateSlot::Entity(subject),
                }],
                Vec::new(),
                None,
            );
            if is_described {
                input.labelled_as(words, ReferenceLabel::Described, RoleIdentity::Particular);
            }
        }
        input.publish(&db, memory(1), 1);
        assert_eq!(
            counts(&db),
            (0, 0),
            "{words}, described first {described_first}: nothing is left open"
        );
        assert!(
            open_entity_cited(&db, words).is_none_or(|open| row(&db, open).merged_into().is_some()),
            "{words}, described first {described_first}: the named entity holds both facts"
        );
    }
}

/// Publishes `memory_id` holding `openings` facts, each with a subject kept
/// open as its words under no key.
fn publish_keyless_openings(db: &crate::MetadataDb, memory_id: MemoryId, lsn: u64, openings: u32) {
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let text: String = (0..openings)
        .map(|index| format!("Q{index:04}x restarted R{index:04}x. "))
        .collect();
    let vocabulary = vocabulary(db);
    let mut input = FixtureExtraction::new(&vocabulary, &text, &[]);
    input.ingested_at(AT);
    input.compose_limits(
        brain_core::nodes::assertion_derivation::MAX_DERIVATION_CANDIDATES,
        usize::MAX,
    );
    for index in 0..openings {
        let words = format!("Q{index:04}x");
        let object = format!("R{index:04}x");
        let referent = OpenReferent::new(
            &words,
            Some(citation(&text, &words)),
            ReferenceLabel::ProForm,
            None,
            None,
        )
        .unwrap();
        input.push(
            AssertionKind::Event,
            &format!("restarted {object}"),
            vec![
                CandidateRole::Slot {
                    slot: StructuralSlot::Subject,
                    value: CandidateSlot::Entity(CandidateEntity::new(
                        CandidateEntityRef::Open(referent.clone()),
                        None,
                        false,
                    )),
                },
                CandidateRole::Slot {
                    slot: StructuralSlot::Object,
                    value: CandidateSlot::Literal {
                        text: object.as_str().into(),
                        citation: CandidateCitation::Quote(CitationRef::Text(citation(
                            &text, &object,
                        ))),
                    },
                },
            ],
            Vec::new(),
            None,
        );
        input.labelled_as(&words, ReferenceLabel::ProForm, RoleIdentity::Particular);
        input.opened_role(StructuralSlot::Subject, &referent);
    }
    input.publish(db, memory_id, lsn);
}

#[test]
fn every_keyless_role_is_counted_unkeyed_past_the_receipts_listed_rows() {
    let (_dir, db, _) = fixture();
    publish_keyless_openings(&db, memory(1), 1, 65);
    assert_eq!(
        all_counts(&db),
        (0, 0, 65),
        "one memory: each role kept as words counted"
    );

    // A space past the counted rows of any one receipt: 4097 openings.
    // Each memory holds one opening more than its receipt lists.
    let per_memory = 65;
    let (_dir, db, _) = fixture();
    let mut left = 4097_u32;
    for lsn in 1_u64.. {
        if left == 0 {
            break;
        }
        let openings = left.min(per_memory);
        publish_keyless_openings(&db, memory(lsn), lsn, openings);
        left -= openings;
    }
    assert_eq!(
        all_counts(&db),
        (0, 0, 4097),
        "the space: each role kept as words counted"
    );
}

/// The pending reference proposals of the space, ordered by their pair.
fn pending_reference_proposals(db: &crate::MetadataDb) -> Vec<brain_core::MergeId> {
    use crate::tables::merge_review_queue::proposal_status;
    let read = db.read_txn().unwrap();
    let queue = match read.open_table(MERGE_REVIEW_QUEUE_TABLE) {
        Ok(queue) => queue,
        Err(redb::TableError::TableDoesNotExist(_)) => return Vec::new(),
        Err(error) => panic!("{error}"),
    };
    let mut found: Vec<_> = queue
        .iter()
        .unwrap()
        .map(|entry| entry.unwrap().1.value())
        .filter(|proposal| {
            proposal.tier_that_proposed == proposal_tier::REFERENCE
                && proposal.status == proposal_status::PENDING
        })
        .map(|proposal| {
            (
                proposal.source_entity,
                proposal.candidate_entity,
                brain_core::MergeId::from_bytes(proposal.proposal_id),
            )
        })
        .collect();
    found.sort();
    found.into_iter().map(|(_, _, id)| id).collect()
}

/// Review rejects the proposal `proposal`.
fn reject(db: &crate::MetadataDb, proposal: brain_core::MergeId, at: u64) {
    let txn = db.write_txn().unwrap();
    crate::entity::review::reject_proposal(&txn, scope(), proposal, at).unwrap();
    txn.commit().unwrap();
}

/// Publishes `domain`'s described subject as `memory_id`, the only memory
/// citing it, and returns the open entity holding it.
fn publish_described(db: &crate::MetadataDb, domain: &Domain, memory_id: MemoryId) -> EntityId {
    let text = format!("{} reported a fault.", domain.words);
    publish(
        db,
        memory_id,
        1,
        &text,
        described(&text, domain.words, domain.description),
        domain.words,
        (ReferenceLabel::Described, RoleIdentity::Particular),
        ("reported", "a fault"),
        None,
    );
    open_entity_cited(db, domain.words)
        .unwrap_or_else(|| panic!("{}: an open entity holds the fact", domain.words))
}

#[test]
fn an_ambiguous_reference_is_settled_by_forget_and_raised_again_by_restore() {
    use crate::space_forget_cascade::SpaceForgetTransition;
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let first = put_entity(&db, domain.entity_type, domain.name);
        let second = put_entity(&db, domain.entity_type, domain.other);
        describe(&db, first, domain.description);
        describe(&db, second, domain.description);
        let open = publish_described(&db, &domain, memory(1));
        assert_eq!(counts(&db), (1, 1), "{}: open and ambiguous", domain.words);
        assert_eq!(pending_reference_proposals(&db).len(), 2);

        forget(
            &db,
            memory(1),
            SpaceForgetTransition::SoftFromActive,
            AT + 10,
        );
        assert_eq!(
            counts(&db),
            (0, 0),
            "{}: a forgotten reference's pending proposals are no live ambiguity",
            domain.words
        );
        restore(&db, memory(1), AT + 20);
        assert_eq!(
            counts(&db),
            (1, 1),
            "{}: restored with its proposals pending, ambiguous again",
            domain.words
        );
        assert_eq!(row(&db, open).merged_into(), None, "{}", domain.words);

        // Review deciding a proposal while the reference is forgotten
        // settles nothing twice; on restore the proposal of the holder review
        // did not reject is still pending, so review, not the restore,
        // decides it.
        forget(
            &db,
            memory(1),
            SpaceForgetTransition::SoftFromActive,
            AT + 30,
        );
        reject(&db, reference_proposal_id(open, first), AT + 31);
        assert_eq!(
            counts(&db),
            (0, 0),
            "{}: decided while forgotten",
            domain.words
        );
        restore(&db, memory(1), AT + 40);
        assert_eq!(
            row(&db, open).merged_into(),
            None,
            "{}: the restore merges it into no holder while review decides",
            domain.words
        );
        assert_eq!(
            counts(&db),
            (1, 1),
            "{}: open, and ambiguous until review decides",
            domain.words
        );
        assert_eq!(
            pending_reference_proposals(&db),
            vec![reference_proposal_id(open, second)],
            "{}: the holder review did not reject stays proposed",
            domain.words
        );

        // Review deciding each proposal while the reference waits.
        let (_dir, db, _) = fixture();
        let first = put_entity(&db, domain.entity_type, domain.name);
        let second = put_entity(&db, domain.entity_type, domain.other);
        describe(&db, first, domain.description);
        describe(&db, second, domain.description);
        let open = publish_described(&db, &domain, memory(1));
        reject(&db, reference_proposal_id(open, first), AT + 31);
        assert_eq!(
            counts(&db),
            (1, 1),
            "{}: one proposal still pending",
            domain.words
        );
        reject(&db, reference_proposal_id(open, second), AT + 41);
        assert_eq!(
            counts(&db),
            (1, 0),
            "{}: last proposal decided",
            domain.words
        );

        forget(
            &db,
            memory(1),
            SpaceForgetTransition::SoftFromActive,
            AT + 50,
        );
        restore(&db, memory(1), AT + 60);
        assert_eq!(
            counts(&db),
            (1, 0),
            "{}: no decided proposal is raised again",
            domain.words
        );
        assert_eq!(row(&db, open).merged_into(), None, "{}", domain.words);
    }
}

#[test]
fn a_restored_open_reference_resolves_against_a_holder_that_arrived_while_it_was_forgotten() {
    use crate::space_forget_cascade::SpaceForgetTransition;
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let open = publish_described(&db, &domain, memory(1));
        assert_eq!(counts(&db), (1, 0), "{}: open", domain.words);
        forget(
            &db,
            memory(1),
            SpaceForgetTransition::SoftFromActive,
            AT + 10,
        );
        assert_eq!(counts(&db), (0, 0), "{}: discarded", domain.words);

        let holder = put_entity(&db, domain.entity_type, domain.name);
        describe(&db, holder, domain.description);
        assert_eq!(
            counts(&db),
            (0, 0),
            "{}: nothing waits for it",
            domain.words
        );

        restore(&db, memory(1), AT + 20);
        assert_eq!(
            row(&db, open).merged_into(),
            Some(holder),
            "{}: the key's single holder resolves it on restore",
            domain.words
        );
        assert_eq!(counts(&db), (0, 0), "{}: resolved, not open", domain.words);
        assert!(
            waiting(&db, description_key(domain.description)).is_empty(),
            "{}: it waits under no key",
            domain.words
        );
    }
}

#[test]
fn a_restored_open_reference_two_holders_arrived_for_goes_to_review() {
    use crate::space_forget_cascade::SpaceForgetTransition;
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let open = publish_described(&db, &domain, memory(1));
        forget(
            &db,
            memory(1),
            SpaceForgetTransition::SoftFromActive,
            AT + 10,
        );
        let first = put_entity(&db, domain.entity_type, domain.name);
        let second = put_entity(&db, domain.entity_type, domain.other);
        describe(&db, first, domain.description);
        describe(&db, second, domain.description);

        restore(&db, memory(1), AT + 20);
        assert_eq!(
            row(&db, open).merged_into(),
            None,
            "{}: never guessed",
            domain.words
        );
        assert_eq!(counts(&db), (1, 1), "{}: open and ambiguous", domain.words);
        assert_eq!(
            pending_reference_proposals(&db).len(),
            2,
            "{}",
            domain.words
        );
    }
}

/// Runs the hard `transition` of the FORGET of `memory_id` and marks its
/// row hard-forgotten, as the hard FORGET's own write does.
fn forget_for_good(
    db: &crate::MetadataDb,
    memory_id: MemoryId,
    transition: crate::space_forget_cascade::SpaceForgetTransition,
    at: u64,
) {
    use crate::tables::memory::{flags, MEMORIES_TABLE};
    forget(db, memory_id, transition, at);
    let txn = db.write_txn().unwrap();
    {
        let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
        let mut row = memories
            .get(memory_id.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        row.set_flag(flags::ACTIVE, false);
        row.set_flag(flags::HARD_FORGOTTEN, true);
        memories.insert(memory_id.to_be_bytes(), row).unwrap();
    }
    txn.commit().unwrap();
}

/// Publishes `domain`'s described subject as each of `memories`, at
/// ascending LSNs, and returns the open entity they all cite.
fn publish_described_by(
    db: &crate::MetadataDb,
    domain: &Domain,
    memories: &[MemoryId],
) -> EntityId {
    let text = format!("{} reported a fault.", domain.words);
    for (lsn, &memory_id) in (1..).zip(memories) {
        publish(
            db,
            memory_id,
            lsn,
            &text,
            described(&text, domain.words, domain.description),
            domain.words,
            (ReferenceLabel::Described, RoleIdentity::Particular),
            ("reported", "a fault"),
            None,
        );
    }
    open_entity_cited(db, domain.words)
        .unwrap_or_else(|| panic!("{}: an open entity holds the fact", domain.words))
}

#[test]
fn an_unmerged_open_entity_is_open_only_while_an_active_memory_cites_it() {
    use crate::space_forget_cascade::SpaceForgetTransition;
    for domain in DOMAINS {
        // Merged by hand into an entity holding none of its keys: unmerged
        // while its only citer is forgotten, it stays discarded until a
        // restore cites it again.
        let (_dir, db, _) = fixture();
        let open = publish_described_by(&db, &domain, &[memory(2)]);
        let survivor = put_entity(&db, domain.entity_type, domain.name);
        merge_by_hand(&db, survivor, open);
        assert_eq!(counts(&db), (0, 0), "{}: resolved by hand", domain.words);
        forget(
            &db,
            memory(2),
            SpaceForgetTransition::SoftFromActive,
            AT + 10,
        );
        unmerge_by_hand(&db, open);
        assert_eq!(row(&db, open).merged_into(), None, "{}", domain.words);
        assert_eq!(
            counts(&db),
            (0, 0),
            "{}: unmerged with no active citer, not open",
            domain.words
        );
        assert!(
            waiting(&db, description_key(domain.description)).is_empty(),
            "{}: waits under no key",
            domain.words
        );
        restore(&db, memory(2), AT + 20);
        assert_eq!(counts(&db), (1, 0), "{}: cited again, open", domain.words);
        assert_eq!(
            waiting(&db, description_key(domain.description)),
            vec![open],
            "{}",
            domain.words
        );
        forget_for_good(
            &db,
            memory(2),
            SpaceForgetTransition::HardFromActive,
            AT + 30,
        );
        assert_eq!(counts(&db), (0, 0), "{}: forgotten for good", domain.words);

        // Late-merged into the key's holder, unmerged while its only citer is
        // forgotten, then that citer is dropped at grace: never counted open.
        let (_dir, db, _) = fixture();
        let open = publish_described_by(&db, &domain, &[memory(2)]);
        let holder = put_entity(&db, domain.entity_type, domain.name);
        describe(&db, holder, domain.description);
        let outcome = settle(&db, &[description_key(domain.description)]);
        assert_eq!(outcome.merged, vec![(open, holder)], "{}", domain.words);
        assert_eq!(counts(&db), (0, 0), "{}: late-resolved", domain.words);
        forget(
            &db,
            memory(2),
            SpaceForgetTransition::SoftFromActive,
            AT + 10,
        );
        unmerge_by_hand(&db, open);
        assert_eq!(
            counts(&db),
            (0, 0),
            "{}: unmerged with no active citer, not open",
            domain.words
        );
        forget_for_good(&db, memory(2), SpaceForgetTransition::HardFromSoft, AT + 20);
        assert_eq!(
            counts(&db),
            (0, 0),
            "{}: its citer dropped at grace, never open",
            domain.words
        );
        assert!(
            waiting(&db, description_key(domain.description)).is_empty(),
            "{}: waits under no key",
            domain.words
        );

        // Unmerged while an active memory cites it: open again at once.
        let (_dir, db, _) = fixture();
        let open = publish_described_by(&db, &domain, &[memory(2)]);
        let holder = put_entity(&db, domain.entity_type, domain.name);
        describe(&db, holder, domain.description);
        settle(&db, &[description_key(domain.description)]);
        unmerge_by_hand(&db, open);
        assert_eq!(
            counts(&db),
            (1, 0),
            "{}: unmerged with an active citer, open",
            domain.words
        );
        assert_eq!(
            waiting(&db, description_key(domain.description)),
            vec![open],
            "{}",
            domain.words
        );
    }
}

#[test]
fn review_proposals_of_an_open_entity_are_dismissed_once_it_cannot_return() {
    use crate::space_forget_cascade::SpaceForgetTransition;
    for domain in DOMAINS {
        let ambiguous = |memories: &[MemoryId]| {
            let (dir, db, _) = fixture();
            let first = put_entity(&db, domain.entity_type, domain.name);
            let second = put_entity(&db, domain.entity_type, domain.other);
            describe(&db, first, domain.description);
            describe(&db, second, domain.description);
            let open = publish_described_by(&db, &domain, memories);
            assert_eq!(counts(&db), (1, 1), "{}: open and ambiguous", domain.words);
            assert_eq!(
                pending_reference_proposals(&db).len(),
                2,
                "{}",
                domain.words
            );
            (dir, db, open, first)
        };

        // Hard forget of the only citer.
        let (_dir, db, _, _) = ambiguous(&[memory(1)]);
        forget_for_good(
            &db,
            memory(1),
            SpaceForgetTransition::HardFromActive,
            AT + 10,
        );
        assert_eq!(counts(&db), (0, 0), "{}", domain.words);
        assert!(
            pending_reference_proposals(&db).is_empty(),
            "{}: nothing can restore it, its proposals are dismissed",
            domain.words
        );

        // A hard forget while a soft-forgotten citer can still restore it
        // keeps them; dropping that citer at grace dismisses them.
        let (_dir, db, _, _) = ambiguous(&[memory(1), memory(2)]);
        forget(
            &db,
            memory(2),
            SpaceForgetTransition::SoftFromActive,
            AT + 10,
        );
        forget_for_good(
            &db,
            memory(1),
            SpaceForgetTransition::HardFromActive,
            AT + 11,
        );
        assert_eq!(counts(&db), (0, 0), "{}: discarded", domain.words);
        assert_eq!(
            pending_reference_proposals(&db).len(),
            2,
            "{}: a restore can still bring it back",
            domain.words
        );
        forget_for_good(&db, memory(2), SpaceForgetTransition::HardFromSoft, AT + 20);
        assert_eq!(counts(&db), (0, 0), "{}", domain.words);
        assert!(
            pending_reference_proposals(&db).is_empty(),
            "{}: its last restorable citer dropped, dismissed",
            domain.words
        );

        // Merged by hand while discarded: resolved, its proposals dismissed.
        let (_dir, db, open, first) = ambiguous(&[memory(1)]);
        forget(
            &db,
            memory(1),
            SpaceForgetTransition::SoftFromActive,
            AT + 10,
        );
        assert_eq!(
            pending_reference_proposals(&db).len(),
            2,
            "{}",
            domain.words
        );
        merge_by_hand(&db, first, open);
        assert_eq!(counts(&db), (0, 0), "{}", domain.words);
        assert!(
            pending_reference_proposals(&db).is_empty(),
            "{}: a discarded entity merged by hand is resolved",
            domain.words
        );

        // Merged by hand while waiting: the ambiguity settles once and its
        // proposals are dismissed.
        let (_dir, db, open, first) = ambiguous(&[memory(1)]);
        merge_by_hand(&db, first, open);
        assert_eq!(counts(&db), (0, 0), "{}", domain.words);
        assert!(
            pending_reference_proposals(&db).is_empty(),
            "{}: a waiting entity merged by hand is resolved",
            domain.words
        );
    }
}

/// Whether review judged `a` and `b` distinct.
fn judged_distinct(db: &crate::MetadataDb, a: EntityId, b: EntityId) -> bool {
    let txn = db.write_txn().unwrap();
    let judged = crate::entity::distinct::judged_distinct(&txn, scope(), a, b).unwrap();
    txn.abort().unwrap();
    judged
}

/// An open entity `domain`'s described subject made, cited by memory 1 and
/// late-merged into the one holder of its description, then unmerged by
/// review while memory 1 is active. Returns `(open, holder)`.
fn unmerged_from_its_holder(db: &crate::MetadataDb, domain: &Domain) -> (EntityId, EntityId) {
    let open = publish_described(db, domain, memory(1));
    let holder = put_entity(db, domain.entity_type, domain.name);
    describe(db, holder, domain.description);
    let outcome = settle(db, &[description_key(domain.description)]);
    assert_eq!(outcome.merged, vec![(open, holder)], "{}", domain.words);
    unmerge_by_hand(db, open);
    assert_eq!(row(db, open).merged_into(), None, "{}", domain.words);
    assert_eq!(counts(db), (1, 0), "{}: open again", domain.words);
    assert!(
        judged_distinct(db, open, holder),
        "{}: the verdict is kept",
        domain.words
    );
    assert!(
        judged_distinct(db, holder, open),
        "{}: either way",
        domain.words
    );
    (open, holder)
}

#[test]
fn an_unmerged_open_entity_stays_open_across_forget_and_restore() {
    use crate::space_forget_cascade::SpaceForgetTransition;
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let (open, holder) = unmerged_from_its_holder(&db, &domain);
        forget(
            &db,
            memory(1),
            SpaceForgetTransition::SoftFromActive,
            AT + 10,
        );
        assert_eq!(counts(&db), (0, 0), "{}: discarded", domain.words);
        restore(&db, memory(1), AT + 20);
        assert_eq!(
            row(&db, open).merged_into(),
            None,
            "{}: restore never merges it back into {holder:?}",
            domain.words
        );
        assert_eq!(
            row(&db, open).standing(),
            EntityStanding::Open,
            "{}",
            domain.words
        );
        assert_eq!(counts(&db), (1, 0), "{}: open, not ambiguous", domain.words);
        assert_eq!(
            waiting(&db, description_key(domain.description)),
            vec![open],
            "{}: waits under its key again",
            domain.words
        );
        assert!(
            reference_proposals(&db).is_empty(),
            "{}: nothing to review",
            domain.words
        );
    }
}

#[test]
fn an_unmerged_open_entity_is_not_merged_back_when_a_new_memory_delivers_its_key() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let (open, holder) = unmerged_from_its_holder(&db, &domain);
        let text = format!("{} reported a fault.", domain.words);
        publish(
            &db,
            memory(2),
            2,
            &text,
            described(&text, domain.words, domain.description),
            domain.words,
            (ReferenceLabel::Described, RoleIdentity::Particular),
            ("reported", "a fault"),
            None,
        );
        let outcome = settle(&db, &[description_key(domain.description)]);
        assert!(outcome.merged.is_empty(), "{}: {outcome:?}", domain.words);
        assert_eq!(
            row(&db, open).merged_into(),
            None,
            "{}: never merged back into {holder:?}",
            domain.words
        );
        assert_eq!(
            row(&db, open).standing(),
            EntityStanding::Open,
            "{}",
            domain.words
        );
        assert_eq!(counts(&db), (1, 0), "{}: still open", domain.words);
    }
}

#[test]
fn an_unmerged_open_entity_resolves_into_a_second_holder_that_arrives() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let (open, holder) = unmerged_from_its_holder(&db, &domain);
        let second = put_entity(&db, domain.entity_type, domain.other);
        describe(&db, second, domain.description);
        let outcome = settle(&db, &[description_key(domain.description)]);
        assert_eq!(
            outcome.merged,
            vec![(open, second)],
            "{}: the one holder it was not judged distinct from",
            domain.words
        );
        assert_ne!(
            row(&db, open).merged_into(),
            Some(holder),
            "{}",
            domain.words
        );
        assert_eq!(counts(&db), (0, 0), "{}: resolved", domain.words);
        assert!(
            reference_proposals(&db).is_empty(),
            "{}: never reviewed",
            domain.words
        );
    }
}

#[test]
fn a_rejected_reference_proposal_keeps_its_holder_out_of_late_resolution() {
    for domain in DOMAINS {
        // Both proposals rejected: the key's arrival leaves it open and
        // raises no proposal again.
        let (_dir, db, _) = fixture();
        let first = put_entity(&db, domain.entity_type, domain.name);
        let second = put_entity(&db, domain.entity_type, domain.other);
        describe(&db, first, domain.description);
        describe(&db, second, domain.description);
        let open = publish_described(&db, &domain, memory(1));
        assert_eq!(counts(&db), (1, 1), "{}: open and ambiguous", domain.words);
        for proposal in pending_reference_proposals(&db) {
            reject(&db, proposal, AT + 5);
        }
        assert_eq!(counts(&db), (1, 0), "{}: decided", domain.words);
        let outcome = settle(&db, &[description_key(domain.description)]);
        assert!(outcome.merged.is_empty(), "{}: {outcome:?}", domain.words);
        assert!(outcome.reviewed.is_empty(), "{}: {outcome:?}", domain.words);
        assert_eq!(row(&db, open).merged_into(), None, "{}", domain.words);
        assert_eq!(
            counts(&db),
            (1, 0),
            "{}: open, never ambiguous again",
            domain.words
        );
        assert!(
            pending_reference_proposals(&db).is_empty(),
            "{}",
            domain.words
        );

        // One proposal rejected: the other is still pending, so the key's
        // arrival merges it into neither holder; review decides.
        let (_dir, db, _) = fixture();
        let first = put_entity(&db, domain.entity_type, domain.name);
        let second = put_entity(&db, domain.entity_type, domain.other);
        describe(&db, first, domain.description);
        describe(&db, second, domain.description);
        let open = publish_described(&db, &domain, memory(1));
        let rejected = reference_proposal_id(open, first);
        reject(&db, rejected, AT + 5);
        assert!(judged_distinct(&db, open, first), "{}", domain.words);
        assert!(!judged_distinct(&db, open, second), "{}", domain.words);
        let outcome = settle(&db, &[description_key(domain.description)]);
        assert!(outcome.merged.is_empty(), "{}: {outcome:?}", domain.words);
        assert_eq!(outcome.reviewed, vec![open], "{}", domain.words);
        assert_eq!(row(&db, open).merged_into(), None, "{}", domain.words);
        assert_eq!(
            counts(&db),
            (1, 1),
            "{}: open, and ambiguous until review decides",
            domain.words
        );
        assert_eq!(
            pending_reference_proposals(&db),
            vec![reference_proposal_id(open, second)],
            "{}: the holder review did not reject stays proposed",
            domain.words
        );
    }
}

/// The id of the reference proposal to merge `source` into `candidate`.
fn reference_proposal_id(source: EntityId, candidate: EntityId) -> brain_core::MergeId {
    brain_core::MergeId::from_bytes(crate::entity::duplicates::reference_proposal_id(
        source, candidate,
    ))
}

#[test]
fn a_merge_by_hand_after_an_unmerge_overrides_and_clears_the_verdict() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let (open, holder) = unmerged_from_its_holder(&db, &domain);
        merge_by_hand(&db, holder, open);
        assert_eq!(
            row(&db, open).merged_into(),
            Some(holder),
            "{}",
            domain.words
        );
        assert_eq!(counts(&db), (0, 0), "{}: resolved by hand", domain.words);
        assert!(
            !judged_distinct(&db, open, holder),
            "{}: cleared",
            domain.words
        );
        assert!(
            !judged_distinct(&db, holder, open),
            "{}: either way",
            domain.words
        );
    }
}

#[test]
fn collecting_an_entity_removes_the_verdicts_naming_it() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let kept = put_entity(&db, domain.entity_type, domain.name);
        let unmerged = put_entity(&db, domain.entity_type, domain.other);
        merge_by_hand(&db, kept, unmerged);
        unmerge_by_hand(&db, unmerged);
        assert!(judged_distinct(&db, unmerged, kept), "{}", domain.words);
        // The subject's key erased: nothing names either entity.
        let erased = InMemoryEntityKeys::new([0x5A; 32]);
        let txn = db.write_txn().unwrap();
        let collected =
            crate::entity::lifecycle::try_collect(&txn, &erased, scope(), unmerged).unwrap();
        txn.commit().unwrap();
        assert_eq!(
            collected,
            crate::entity::lifecycle::Collected::Yes,
            "{}",
            domain.words
        );
        assert!(!judged_distinct(&db, unmerged, kept), "{}", domain.words);
        assert!(
            !judged_distinct(&db, kept, unmerged),
            "{}: either way",
            domain.words
        );
    }
}

#[test]
fn an_unmerge_verdict_survives_reopening_the_store() {
    use crate::space_forget_cascade::SpaceForgetTransition;
    for domain in DOMAINS {
        let (dir, db, _) = fixture();
        let (open, holder) = unmerged_from_its_holder(&db, &domain);
        forget(
            &db,
            memory(1),
            SpaceForgetTransition::SoftFromActive,
            AT + 10,
        );
        drop(db);
        let db = crate::MetadataDb::open(dir.path().join("records.redb")).unwrap();
        assert!(
            judged_distinct(&db, open, holder),
            "{}: persisted",
            domain.words
        );
        restore(&db, memory(1), AT + 20);
        assert_eq!(
            row(&db, open).merged_into(),
            None,
            "{}: reopened and restored, not merged back",
            domain.words
        );
        assert_eq!(counts(&db), (1, 0), "{}", domain.words);
    }
}

#[test]
fn an_automatic_merge_of_an_unmerged_pair_is_refused_and_keeps_the_verdict() {
    use crate::entity::merge::{EntityMergeOpError, MergeAuthority};
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let (open, holder) = unmerged_from_its_holder(&db, &domain);
        let txn = db.statement_write_txn().unwrap();
        let refused = merge_entity(
            &txn,
            holder,
            open,
            1.0,
            "auto".into(),
            MergeActor::System,
            MergeAuthority::Automatic,
            60,
            AT + 5,
        );
        assert!(
            matches!(
                refused,
                Err(EntityMergeOpError::JudgedDistinct { survivor, merged })
                    if survivor == holder && merged == open
            ),
            "{}: {refused:?}",
            domain.words
        );
        txn.commit().unwrap();
        assert_eq!(row(&db, open).merged_into(), None, "{}", domain.words);
        assert!(judged_distinct(&db, open, holder), "{}: kept", domain.words);
        assert_eq!(counts(&db), (1, 0), "{}: still open", domain.words);
    }
}

#[test]
fn no_reference_proposal_is_parked_for_a_pair_review_judged_distinct() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let (open, holder) = unmerged_from_its_holder(&db, &domain);
        let txn = db.write_txn().unwrap();
        for (source, candidate) in [(open, holder), (holder, open)] {
            assert!(
                !crate::entity::duplicates::park_reference_proposal(
                    &txn,
                    scope(),
                    source,
                    candidate,
                    AT + 5
                )
                .unwrap(),
                "{}: never proposed",
                domain.words
            );
        }
        txn.commit().unwrap();
        assert!(reference_proposals(&db).is_empty(), "{}", domain.words);
        assert_eq!(counts(&db), (1, 0), "{}: open, not ambiguous", domain.words);
    }
}
