//! An entity exists only with support: a role of an admitted fact binds it,
//! or the memory's source declares it. A span the detector finds that no
//! role binds is a mention beside the fact's roles (a `referent` qualifier):
//! it binds the entity the space already holds under its words, and creates
//! none, whatever kind it carries. A later memory whose fact names the same
//! thing in a role creates it then. A mention whose words are the very words
//! a role quotes names that role's referent and is supported by it.

use super::liveness::{citation, vocabulary, FixtureExtraction};
use super::*;
use crate::entity::ops::entity_get;
use crate::tables::entity::ENTITIES_TABLE;
use brain_core::nodes::assertion_derivation::{
    AdmissionDisposition, AssertionSetRows, CandidateCitation, CandidateRole, CandidateSlot,
    CitationRef,
};
use brain_core::nodes::{AssertionKind, Role, StructuralSlot, Value};
use brain_core::EntityId;
use redb::ReadableTable;

/// One domain: a memory whose fact quotes a detected name no role binds,
/// that name with its label, and a later memory whose fact names it in a
/// role.
struct Unbound {
    text: &'static str,
    subject: (&'static str, &'static str),
    verb: &'static str,
    object: &'static str,
    detected: (&'static str, &'static str),
    later: &'static str,
    later_verb: &'static str,
    later_object: &'static str,
}

const DOMAINS: [Unbound; 3] = [
    Unbound {
        text: "Tove Arnesen repotted the figs near Calder Greenhouse.",
        subject: ("Tove Arnesen", "person"),
        verb: "repotted",
        object: "the figs",
        detected: ("Calder Greenhouse", "place"),
        later: "Calder Greenhouse lost power overnight.",
        later_verb: "lost",
        later_object: "power",
    },
    Unbound {
        text: "Ravel Instruments shipped the spectrometer with Oskar Lind aboard.",
        subject: ("Ravel Instruments", "organization"),
        verb: "shipped",
        object: "the spectrometer",
        detected: ("Oskar Lind", "person"),
        later: "Oskar Lind signed the customs form.",
        later_verb: "signed",
        later_object: "the customs form",
    },
    Unbound {
        text: "Mirela Costa audited the ledger for Quillon Bank.",
        subject: ("Mirela Costa", "person"),
        verb: "audited",
        object: "the ledger",
        detected: ("Quillon Bank", "organization"),
        later: "Quillon Bank raised its fees.",
        later_verb: "raised",
        later_object: "its fees",
    },
];

fn literal(text: &str, words: &str) -> CandidateSlot {
    CandidateSlot::Literal {
        text: words.into(),
        citation: CandidateCitation::Quote(CitationRef::Text(citation(text, words))),
    }
}

/// The entities of the space, live or not, recorded under `name`.
fn entities_named(db: &crate::MetadataDb, name: &str) -> Vec<EntityId> {
    let read = db.read_txn().unwrap();
    let ids: Vec<EntityId> = read
        .open_table(ENTITIES_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|entry| EntityId::from_bytes(entry.unwrap().0.value()))
        .collect();
    ids.into_iter()
        .filter(|id| {
            entity_get(&read, &keys(), *id)
                .unwrap()
                .is_some_and(|entity| entity.canonical_name.as_deref() == Some(name))
        })
        .collect()
}

fn admitted(rows: &AssertionSetRows) -> bool {
    let StageState::Completed(admission) = rows.receipt().admit() else {
        return false;
    };
    admission
        .outcomes()
        .iter()
        .all(|row| matches!(row.disposition, AdmissionDisposition::Admitted(_)))
}

/// The entity each `referent` qualifier of the memory's facts binds, or
/// `None` where it keeps its words.
fn mentions(rows: &AssertionSetRows) -> Vec<Option<EntityId>> {
    rows.rows()
        .flat_map(|row| row.assertion().roles().to_vec())
        .filter_map(|role| match role {
            Role::Qualifier { label, value } if &*label == "referent" => Some(match value.value {
                Value::Entity { id, .. } => Some(id),
                _ => None,
            }),
            _ => None,
        })
        .collect()
}

impl Unbound {
    /// Publishes the memory with the detected name as a `referent`
    /// qualifier of its fact.
    fn publish_mentioning(
        &self,
        db: &crate::MetadataDb,
        memory_id: MemoryId,
        lsn: u64,
    ) -> AssertionSetRows {
        if memory_id != memory(1) {
            seed_memory(db, memory_id, Some(SUBJECT));
        }
        let vocabulary = vocabulary(db);
        let mut input =
            FixtureExtraction::new(&vocabulary, self.text, &[self.subject, self.detected]);
        let subject = input.slot_role(StructuralSlot::Subject, self.subject.0);
        let referent = CandidateRole::Qualifier {
            label: "referent".into(),
            value: input.finding(self.detected.0),
        };
        input.push(
            AssertionKind::Event,
            self.verb,
            vec![
                subject,
                CandidateRole::Slot {
                    slot: StructuralSlot::Object,
                    value: literal(self.text, self.object),
                },
                referent,
            ],
            Vec::new(),
            None,
        );
        input.publish(db, memory_id, lsn).1
    }

    /// Publishes the later memory, whose fact names the detected name as
    /// its subject.
    fn publish_naming(&self, db: &crate::MetadataDb, memory_id: MemoryId, lsn: u64) {
        seed_memory(db, memory_id, Some(SUBJECT));
        let vocabulary = vocabulary(db);
        let mut input = FixtureExtraction::new(&vocabulary, self.later, &[self.detected]);
        let subject = input.slot_role(StructuralSlot::Subject, self.detected.0);
        input.push(
            AssertionKind::Event,
            self.later_verb,
            vec![
                subject,
                CandidateRole::Slot {
                    slot: StructuralSlot::Object,
                    value: literal(self.later, self.later_object),
                },
            ],
            Vec::new(),
            None,
        );
        let (_, rows) = input.publish(db, memory_id, lsn);
        assert!(admitted(&rows), "{}", self.later);
    }
}

#[test]
fn a_detected_name_no_role_binds_creates_no_entity_though_its_fact_is_kept() {
    for domain in &DOMAINS {
        let (_dir, db, _) = fixture();
        let rows = domain.publish_mentioning(&db, memory(1), 10);
        assert!(admitted(&rows), "{}", domain.text);
        assert_eq!(
            entities_named(&db, domain.subject.0).len(),
            1,
            "{}: the role's referent is an entity",
            domain.text
        );
        assert!(
            entities_named(&db, domain.detected.0).is_empty(),
            "{}: the mention alone creates no entity",
            domain.text
        );
        assert_eq!(mentions(&rows), [None], "{}", domain.text);
    }
}

#[test]
fn a_later_fact_naming_the_mentioned_thing_creates_it_and_later_mentions_bind_it() {
    for domain in &DOMAINS {
        let (_dir, db, _) = fixture();
        domain.publish_mentioning(&db, memory(1), 10);
        assert!(entities_named(&db, domain.detected.0).is_empty());
        domain.publish_naming(&db, memory(2), 20);
        let [entity] = entities_named(&db, domain.detected.0)[..] else {
            panic!("{}: the naming fact creates one entity", domain.later);
        };
        // A mention of a thing the space holds links that entity.
        let rows = domain.publish_mentioning(&db, memory(3), 30);
        assert!(admitted(&rows), "{}", domain.text);
        assert_eq!(mentions(&rows), [Some(entity)], "{}", domain.text);
        assert_eq!(
            entities_named(&db, domain.detected.0),
            [entity],
            "{}: no second entity",
            domain.text
        );
    }
}

#[test]
fn a_mention_binds_the_entity_a_role_of_the_same_memory_creates() {
    // The role names the thing in one fact; a later fact of the same memory
    // only mentions it, and the mention binds that one entity.
    for domain in &DOMAINS {
        let (_dir, db, _) = fixture();
        let vocabulary = vocabulary(&db);
        let text = format!("{} {}", domain.later, domain.text);
        let mut input = FixtureExtraction::new(&vocabulary, &text, &[domain.detected]);
        let named = input.slot_role(StructuralSlot::Subject, domain.detected.0);
        input.push(
            AssertionKind::Event,
            domain.later_verb,
            vec![
                named,
                CandidateRole::Slot {
                    slot: StructuralSlot::Object,
                    value: literal(&text, domain.later_object),
                },
            ],
            Vec::new(),
            None,
        );
        let referent = CandidateRole::Qualifier {
            label: "referent".into(),
            value: input.finding(domain.detected.0),
        };
        input.push(
            AssertionKind::Event,
            domain.verb,
            vec![
                CandidateRole::Slot {
                    slot: StructuralSlot::Object,
                    value: literal(&text, domain.object),
                },
                referent,
            ],
            Vec::new(),
            None,
        );
        let (_, rows) = input.publish(&db, memory(1), 10);
        assert!(admitted(&rows), "{text}");
        let [entity] = entities_named(&db, domain.detected.0)[..] else {
            panic!("{text}: one entity");
        };
        assert_eq!(mentions(&rows), [Some(entity)], "{text}");
    }
}

#[test]
fn a_mention_of_the_very_words_a_role_quotes_names_that_roles_referent() {
    // The role keeps the name as its words; the mention of those words is
    // the role's referent, so the entity exists.
    for domain in &DOMAINS {
        let (_dir, db, _) = fixture();
        let vocabulary = vocabulary(&db);
        let mut input = FixtureExtraction::new(&vocabulary, domain.later, &[domain.detected]);
        let referent = CandidateRole::Qualifier {
            label: "referent".into(),
            value: input.finding(domain.detected.0),
        };
        input.push(
            AssertionKind::Event,
            domain.later_verb,
            vec![
                CandidateRole::Slot {
                    slot: StructuralSlot::Subject,
                    value: literal(domain.later, domain.detected.0),
                },
                CandidateRole::Slot {
                    slot: StructuralSlot::Object,
                    value: literal(domain.later, domain.later_object),
                },
                referent,
            ],
            Vec::new(),
            None,
        );
        let (_, rows) = input.publish(&db, memory(1), 10);
        assert!(admitted(&rows), "{}", domain.later);
        let [entity] = entities_named(&db, domain.detected.0)[..] else {
            panic!("{}: one entity", domain.later);
        };
        assert_eq!(mentions(&rows), [Some(entity)], "{}", domain.later);
    }
}
