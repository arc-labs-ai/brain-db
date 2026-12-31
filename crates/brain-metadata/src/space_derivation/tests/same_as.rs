//! A write may state that two of its references denote one entity: a role's
//! quoted words are another name of the referent a filler of its fact
//! denotes. The words become a stated spelling of the entity that filler
//! bound, under the single-holder and review rules of stated spellings, and
//! open entities waiting under those words resolve to it, in the same write
//! or a later one. Words another entity already holds go to review and merge
//! nothing; a claim whose filler bound no entity is dropped with a typed
//! diagnostic and its fact kept. A pro-form resolves to a referent an
//! earlier fact of the same write introduced, and an open pro-form is never
//! named by its own words.

use super::liveness::{citation, vocabulary, FixtureExtraction};
use super::*;
use crate::entity::ops::{entity_get, entity_put_named, entity_record_resolved_alias};
use crate::entity::ops::{normalize_name, MentionOrder, MentionWrite};
use crate::entity::stated_aliases::{stated_holder, StatedHolder};
use crate::open_reference::{self, OpenReferenceKey, MAX_LATE_RESOLUTIONS_PER_KEY};
use crate::schema::declared::ActiveVocabulary;
use crate::tables::entity::{EntityStanding, ENTITIES_TABLE};
use crate::tables::merge_review_queue::{proposal_tier, MERGE_REVIEW_QUEUE_TABLE};
use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnosticKind, AdmissionDisposition, AssertionSetRows, CandidateCitation,
    CandidateEntity, CandidateEntityRef, CandidateRole, CandidateSlot, CitationRef,
    DetectionLabelId, IdentityTarget, OpenReferent, ReferentKey,
};
use brain_core::nodes::entity::AliasEvidence;
use brain_core::nodes::{AssertionKind, ReferenceLabel, RoleIdentity, StructuralSlot};
use brain_core::{Entity, EntityId};
use redb::ReadableTable;

/// One domain: a named entity, the referent label of its kind and its
/// fixture entity type, the other name a memory states for it, the stating
/// memory with its fact, and a pro-form sentence that follows it.
struct Domain {
    kind: &'static str,
    entity_type: &'static str,
    name: &'static str,
    alias: &'static str,
    stating: &'static str,
    fact: (&'static str, &'static str),
    pro_form: &'static str,
    pro_form_fact: (&'static str, &'static str),
    other: &'static str,
}

const DOMAINS: [Domain; 3] = [
    Domain {
        kind: "person",
        entity_type: "Person",
        name: "Ilsa Brandt",
        alias: "Wren",
        stating: "Ilsa Brandt, whom the ward calls Wren, restocked the cart.",
        fact: ("restocked", "the cart"),
        pro_form: " Later she signed the log.",
        pro_form_fact: ("signed", "the log"),
        other: "Oona Pell",
    },
    Domain {
        kind: "thing",
        entity_type: "Concept",
        name: "rtr-12",
        alias: "Tern",
        stating: "Router rtr-12, which ops call Tern, dropped packets.",
        fact: ("dropped", "packets"),
        pro_form: " Then it rebooted the uplink.",
        pro_form_fact: ("rebooted", "the uplink"),
        other: "sw-31",
    },
    Domain {
        kind: "organization",
        entity_type: "Organization",
        name: "Calder Voss LLP",
        alias: "CV",
        stating: "Calder Voss LLP, known in chambers as CV, filed a motion.",
        fact: ("filed", "a motion"),
        pro_form: " Next they served the notice.",
        pro_form_fact: ("served", "the notice"),
        other: "Marlow Tate LLP",
    },
];

fn referent_label(vocabulary: &ActiveVocabulary, kind: &str) -> Option<DetectionLabelId> {
    vocabulary
        .detection_labels()
        .groups()
        .iter()
        .flat_map(|group| &group.labels)
        .find(|label| label.key.rsplit(':').next() == Some(kind))
        .map(|label| label.id)
}

fn literal(text: &str, words: &str) -> CandidateSlot {
    CandidateSlot::Literal {
        text: words.into(),
        citation: CandidateCitation::Quote(CitationRef::Text(citation(text, words))),
    }
}

impl Domain {
    /// Pushes the stating fact of `text`: the named entity as subject, the
    /// fact's object, and the other name as a qualifier, the role at
    /// index 2.
    fn push_named(
        &self,
        input: &mut FixtureExtraction<'_>,
        vocabulary: &ActiveVocabulary,
        text: &str,
    ) {
        let mut subject =
            CandidateEntity::named(citation(text, self.name), self.name, None).unwrap();
        if let CandidateEntityRef::Named(mention) = &mut subject.reference {
            mention.label = referent_label(vocabulary, self.kind);
        }
        input.push(
            AssertionKind::Event,
            self.fact.0,
            vec![
                CandidateRole::Slot {
                    slot: StructuralSlot::Subject,
                    value: CandidateSlot::Entity(subject),
                },
                CandidateRole::Slot {
                    slot: StructuralSlot::Object,
                    value: literal(text, self.fact.1),
                },
                CandidateRole::Qualifier {
                    label: "called".into(),
                    value: literal(text, self.alias),
                },
            ],
            Vec::new(),
            None,
        );
        input.labelled_as(self.name, ReferenceLabel::Named, RoleIdentity::Particular);
    }

    /// The claim that the other name names the stating fact's subject.
    fn claim(&self, input: &mut FixtureExtraction<'_>, text: &str) {
        input.same_as(
            self.alias,
            IdentityTarget::Cited(CitationRef::Text(citation(text, self.name))),
            2,
        );
    }

    /// Pushes a fact of `text` whose subject is the open referent `words`,
    /// labelled `label` and waiting under the name `key`.
    fn push_open(
        &self,
        input: &mut FixtureExtraction<'_>,
        text: &str,
        words: &str,
        label: ReferenceLabel,
        key: &str,
        (verb, object): (&str, &str),
    ) {
        let referent = OpenReferent::new(
            words,
            Some(citation(text, words)),
            label,
            Some(ReferentKey::named(key, None).unwrap()),
            None,
        )
        .unwrap();
        input.push(
            AssertionKind::Event,
            verb,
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
                    value: literal(text, object),
                },
            ],
            Vec::new(),
            None,
        );
        input.labelled_as(words, label, RoleIdentity::Known);
        input.opened_role(StructuralSlot::Subject, &referent);
    }
}

fn publish(
    db: &crate::MetadataDb,
    memory_id: MemoryId,
    lsn: u64,
    text: &str,
    facts: impl FnOnce(&mut FixtureExtraction<'_>, &ActiveVocabulary),
) -> (SpaceDerivationApplied, AssertionSetRows) {
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let vocabulary = vocabulary(db);
    let mut input = FixtureExtraction::new(&vocabulary, text, &[]);
    input.ingested_at(AT);
    facts(&mut input, &vocabulary);
    input.publish(db, memory_id, lsn)
}

/// The admission outcome of each fact and the diagnostics it logged.
fn admission_of(
    rows: &AssertionSetRows,
) -> (
    Vec<AdmissionDisposition>,
    Vec<(AdmissionDiagnosticKind, String)>,
) {
    let StageState::Completed(admission) = rows.receipt().admit() else {
        panic!("expected a completed admission");
    };
    let mut outcomes: Vec<_> = admission
        .outcomes()
        .iter()
        .map(|row| (row.ordinal, row.disposition))
        .collect();
    outcomes.sort_unstable_by_key(|(ordinal, _)| *ordinal);
    let diagnostics = admission
        .diagnostics()
        .as_slice()
        .iter()
        .map(|row| {
            (
                row.kind,
                row.path.map(|path| path.to_string()).unwrap_or_default(),
            )
        })
        .collect();
    (
        outcomes.into_iter().map(|(_, outcome)| outcome).collect(),
        diagnostics,
    )
}

fn all_admitted(rows: &AssertionSetRows) -> bool {
    admission_of(rows)
        .0
        .iter()
        .all(|outcome| matches!(outcome, AdmissionDisposition::Admitted(_)))
}

/// The live entity of the space whose recorded name is `name`, with its
/// standing.
fn entity_named(db: &crate::MetadataDb, name: &str) -> Option<(EntityId, EntityStanding)> {
    let read = db.read_txn().unwrap();
    let ids: Vec<EntityId> = read
        .open_table(ENTITIES_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|entry| EntityId::from_bytes(entry.unwrap().0.value()))
        .collect();
    ids.into_iter().find_map(|id| {
        let entity = entity_get(&read, &keys(), id).unwrap()?;
        (entity.merged_into.is_none() && entity.canonical_name.as_deref() == Some(name)).then(
            || {
                let standing = crate::entity::ops::entity_identity_get(&read, id)
                    .unwrap()
                    .unwrap()
                    .standing();
                (id, standing)
            },
        )
    })
}

fn merged_into(db: &crate::MetadataDb, id: EntityId) -> Option<EntityId> {
    entity_get(&db.read_txn().unwrap(), &keys(), id)
        .unwrap()
        .unwrap()
        .merged_into
}

fn holder(db: &crate::MetadataDb, spelling: &str) -> StatedHolder {
    let txn = db.write_txn().unwrap();
    let found = stated_holder(&txn, &keys(), scope(), spelling).unwrap();
    txn.abort().unwrap();
    found
}

fn waiting(db: &crate::MetadataDb, name: &str) -> Vec<EntityId> {
    let key = OpenReferenceKey::name(&keys(), crate::TagGeneration::FIRST, name)
        .unwrap()
        .unwrap();
    let txn = db.write_txn().unwrap();
    let found = open_reference::matching(&txn, scope(), key, MAX_LATE_RESOLUTIONS_PER_KEY)
        .unwrap()
        .entities()
        .to_vec();
    txn.abort().unwrap();
    found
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

#[test]
fn words_a_write_states_as_another_name_of_an_entity_resolve_the_open_entity_waiting_under_them() {
    for domain in &DOMAINS {
        let (_dir, db, _) = fixture();
        let earlier = format!("{} closed the ticket.", domain.alias);
        publish(&db, memory(1), 10, &earlier, |input, _| {
            domain.push_open(
                input,
                &earlier,
                domain.alias,
                ReferenceLabel::Described,
                domain.alias,
                ("closed", "the ticket"),
            );
        });
        let [open] = waiting(&db, domain.alias)[..] else {
            panic!("{earlier}: one open entity waits under the words");
        };
        assert_eq!(counts(&db), (1, 0), "{earlier}");

        let (_, rows) = publish(&db, memory(2), 20, domain.stating, |input, vocabulary| {
            domain.push_named(input, vocabulary, domain.stating);
            domain.claim(input, domain.stating);
        });
        assert!(
            all_admitted(&rows),
            "{}: {:?}",
            domain.stating,
            admission_of(&rows)
        );
        assert!(admission_of(&rows).1.is_empty(), "{}", domain.stating);
        let (entity, standing) = entity_named(&db, domain.name).unwrap();
        assert_eq!(standing, EntityStanding::Confirmed, "{}", domain.stating);
        assert_eq!(
            holder(&db, domain.alias),
            StatedHolder::One(entity),
            "{}",
            domain.stating
        );
        assert_eq!(
            merged_into(&db, open),
            Some(entity),
            "{}: the open entity resolves",
            domain.stating
        );
        assert!(waiting(&db, domain.alias).is_empty(), "{}", domain.stating);
        assert_eq!(counts(&db), (0, 0), "{}", domain.stating);

        let later = format!("{} approved the order.", domain.alias);
        let (applied, _) = publish(&db, memory(3), 30, &later, |input, vocabulary| {
            let mut subject =
                CandidateEntity::named(citation(&later, domain.alias), domain.alias, None).unwrap();
            if let CandidateEntityRef::Named(mention) = &mut subject.reference {
                mention.label = referent_label(vocabulary, domain.kind);
            }
            input.push(
                AssertionKind::Event,
                "approved",
                vec![
                    CandidateRole::Slot {
                        slot: StructuralSlot::Subject,
                        value: CandidateSlot::Entity(subject),
                    },
                    CandidateRole::Slot {
                        slot: StructuralSlot::Object,
                        value: literal(&later, "the order"),
                    },
                ],
                Vec::new(),
                None,
            );
            input.labelled_as(
                domain.alias,
                ReferenceLabel::Named,
                RoleIdentity::Particular,
            );
        });
        assert!(
            applied.entities().contains(&entity),
            "{later}: the other name binds the entity"
        );
    }
}

#[test]
fn a_pro_form_waiting_under_a_name_a_later_fact_of_its_write_states_resolves_in_that_write() {
    for domain in &DOMAINS {
        let (_dir, db, _) = fixture();
        let text = format!("{}{}", domain.stating, domain.pro_form);
        let pro_form = domain.pro_form.split_whitespace().nth(1).unwrap();
        let (_, rows) = publish(&db, memory(1), 10, &text, |input, vocabulary| {
            domain.push_named(input, vocabulary, &text);
            domain.claim(input, &text);
            domain.push_open(
                input,
                &text,
                pro_form,
                ReferenceLabel::ProForm,
                domain.alias,
                domain.pro_form_fact,
            );
        });
        assert!(all_admitted(&rows), "{text}: {:?}", admission_of(&rows));
        let (entity, _) = entity_named(&db, domain.name).unwrap();
        assert_eq!(
            holder(&db, domain.alias),
            StatedHolder::One(entity),
            "{text}"
        );
        assert!(
            waiting(&db, domain.alias).is_empty(),
            "{text}: nothing stays open"
        );
        assert_eq!(counts(&db), (0, 0), "{text}");
        assert_eq!(
            entity_named(&db, pro_form),
            None,
            "{text}: no entity is named by the pro-form"
        );
        assert_eq!(
            entity_named(&db, domain.alias),
            None,
            "{text}: the other name is no entity of its own"
        );
    }
}

#[test]
fn words_another_entity_already_holds_go_to_review_and_merge_nothing() {
    for domain in &DOMAINS {
        let (_dir, db, _) = fixture();
        let other = put_entity(&db, domain.entity_type, domain.other);
        let txn = db.write_txn().unwrap();
        entity_record_resolved_alias(
            &txn,
            &keys(),
            other,
            AliasEvidence::Stated,
            &MentionWrite::named(SUBJECT, SessionId(4), memory(1), AT + 1, domain.alias),
            MentionOrder::Arrival,
        )
        .unwrap();
        txn.commit().unwrap();
        assert_eq!(holder(&db, domain.alias), StatedHolder::One(other));

        let (_, rows) = publish(&db, memory(2), 20, domain.stating, |input, vocabulary| {
            domain.push_named(input, vocabulary, domain.stating);
            domain.claim(input, domain.stating);
        });
        assert!(
            all_admitted(&rows),
            "{}: {:?}",
            domain.stating,
            admission_of(&rows)
        );
        let (entity, _) = entity_named(&db, domain.name).unwrap();
        assert_eq!(
            holder(&db, domain.alias),
            StatedHolder::Several,
            "{}",
            domain.stating
        );
        let pair = if entity < other {
            (entity, other)
        } else {
            (other, entity)
        };
        assert!(
            reference_proposals(&db).contains(&pair),
            "{}: the two holders are proposed for review",
            domain.stating
        );
        assert_eq!(merged_into(&db, entity), None, "{}", domain.stating);
        assert_eq!(merged_into(&db, other), None, "{}", domain.stating);
    }
}

#[test]
fn a_claim_whose_filler_bound_no_entity_is_dropped_with_a_typed_reason_and_its_fact_kept() {
    for domain in &DOMAINS {
        // The fact's object and the qualifier holding the other name, both
        // kept as words.
        for target in [domain.fact.1, domain.alias] {
            let (_dir, db, _) = fixture();
            let (_, rows) = publish(&db, memory(1), 10, domain.stating, |input, vocabulary| {
                domain.push_named(input, vocabulary, domain.stating);
                let words = if target == domain.alias {
                    domain.fact.0
                } else {
                    domain.alias
                };
                input.same_as(
                    words,
                    IdentityTarget::Cited(CitationRef::Text(citation(domain.stating, target))),
                    2,
                );
            });
            let (outcomes, diagnostics) = admission_of(&rows);
            assert!(
                all_admitted(&rows),
                "{} {target}: {outcomes:?}",
                domain.stating
            );
            assert_eq!(
                diagnostics,
                [(
                    AdmissionDiagnosticKind::SameAsNoEntity,
                    "facts[0].roles[2].same_as".to_owned()
                )],
                "{} {target}",
                domain.stating
            );
            assert_eq!(
                holder(&db, domain.alias),
                StatedHolder::Absent,
                "{} {target}",
                domain.stating
            );
        }
    }
}

#[test]
fn words_claimed_for_two_different_fillers_keep_the_first_claim_and_drop_the_other_as_malformed() {
    for domain in &DOMAINS {
        let (_dir, db, _) = fixture();
        let (_, rows) = publish(&db, memory(1), 10, domain.stating, |input, vocabulary| {
            domain.push_named(input, vocabulary, domain.stating);
            domain.claim(input, domain.stating);
            // Restating the claim adds nothing.
            domain.claim(input, domain.stating);
            input.same_as(
                domain.alias,
                IdentityTarget::Cited(CitationRef::Text(citation(domain.stating, domain.fact.1))),
                1,
            );
        });
        let (outcomes, diagnostics) = admission_of(&rows);
        assert!(all_admitted(&rows), "{}: {outcomes:?}", domain.stating);
        assert_eq!(
            diagnostics,
            [(
                AdmissionDiagnosticKind::SameAsMalformed,
                "facts[0].roles[1].same_as".to_owned()
            )],
            "{}",
            domain.stating
        );
        let (entity, _) = entity_named(&db, domain.name).unwrap();
        assert_eq!(
            holder(&db, domain.alias),
            StatedHolder::One(entity),
            "{}",
            domain.stating
        );
    }
}

#[test]
fn a_pro_form_binds_the_referent_an_earlier_fact_of_its_write_introduced() {
    for domain in &DOMAINS {
        let (_dir, db, _) = fixture();
        let text = format!("{}{}", domain.stating, domain.pro_form);
        let pro_form = domain.pro_form.split_whitespace().nth(1).unwrap();
        let (applied, rows) = publish(&db, memory(1), 10, &text, |input, vocabulary| {
            domain.push_named(input, vocabulary, &text);
            domain.push_open(
                input,
                &text,
                pro_form,
                ReferenceLabel::ProForm,
                domain.name,
                domain.pro_form_fact,
            );
        });
        assert!(all_admitted(&rows), "{text}: {:?}", admission_of(&rows));
        let (entity, _) = entity_named(&db, domain.name).unwrap();
        assert!(applied.entities().contains(&entity), "{text}");
        assert!(
            waiting(&db, domain.name).is_empty(),
            "{text}: nothing stays open"
        );
        assert_eq!(counts(&db), (0, 0), "{text}");
        assert_eq!(
            entity_named(&db, pro_form),
            None,
            "{text}: no entity is named by the pro-form"
        );
    }
}

#[test]
fn an_open_pro_form_is_displayed_by_its_antecedent_never_by_its_own_words() {
    for domain in &DOMAINS {
        let (_dir, db, _) = fixture();
        let text = domain.pro_form.trim_start();
        let pro_form = text.split_whitespace().nth(1).unwrap();
        let (_, rows) = publish(&db, memory(1), 10, text, |input, _| {
            domain.push_open(
                input,
                text,
                pro_form,
                ReferenceLabel::ProForm,
                domain.alias,
                domain.pro_form_fact,
            );
        });
        assert!(all_admitted(&rows), "{text}: {:?}", admission_of(&rows));
        assert_eq!(entity_named(&db, pro_form), None, "{text}");
        let (open, standing) =
            entity_named(&db, domain.alias).expect("the open entity is named by its antecedent");
        assert_eq!(standing, EntityStanding::Open, "{text}");
        assert_eq!(waiting(&db, domain.alias), vec![open], "{text}");
    }
}
