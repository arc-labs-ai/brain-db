//! Who a memory's words belong to. A speaker's group ("we", "our ward")
//! binds one group entity per speaker and description, and each member
//! holds it; a description a holder scopes ("my boss") is its own key for
//! that holder; a holding is kept whenever its holder is a group, a
//! described or a keyed open referent; a source agent takes the kind its
//! source declares or its evidence agrees on and is never presumed a
//! person. The space's open and ambiguous counts stay exact through review,
//! forget and restore, merge and unmerge, and the descriptions an open
//! entity was given reach the entity it resolves to.

use super::liveness::{citation, vocabulary, FixtureExtraction};
use super::own_account::{cites, statements};
use super::*;
use crate::entity::descriptions::{description_holder, hold_description, DescriptionHolder};
use crate::entity::key_words::{description_tag, keep_words, StatedBy, Words};
use crate::entity::merge::{
    merge_entity, open_entity, settle_arrivals, unmerge_entity, MergeActor,
};
use crate::entity::ops::{
    entity_get, entity_identity_get, entity_mention_record, entity_put_named, normalize_name,
    put_open_entity_ordered, MentionOrder, MentionWrite,
};
use crate::entity::review::update_proposal_status;
use crate::open_reference::{self, OpenReferenceKey, MAX_LATE_RESOLUTIONS_PER_KEY};
use crate::tables::entity::{
    EntityRole, EntityStanding, KeyWordsUse, OpenIdentity, ENTITIES_TABLE,
};
use crate::tables::merge_review_queue::{proposal_status, proposal_tier, MERGE_REVIEW_QUEUE_TABLE};
use brain_core::nodes::assertion_derivation::{
    CandidateCitation, CandidateEntity, CandidateEntityRef, CandidateRole, CandidateSlot,
    CandidateSourceRole, CitationRef, DescribedReferent, GroupMember, GroupReferent, OpenReferent,
    ReferentKey,
};
use brain_core::nodes::{
    AgentKind, AssertionEntityType, AssertionKind, EntityTypeResolution, ReferenceLabel,
    SourceContext, SourceContextParts, SourceIdentity, StructuralSlot, Utterance, UtteranceParts,
};
use brain_core::{Entity, EntityId, MergeId, Statement, StatementObject, SubjectRef};
use redb::ReadableTable;

/// One domain: two speakers, the words one of them uses for a described
/// group it speaks for, that group's description, a second description of
/// another of its groups, and the fact's verb and object.
struct Domain {
    speaker: &'static str,
    other_speaker: &'static str,
    group_words: &'static str,
    description: &'static str,
    other_group_words: &'static str,
    other_description: &'static str,
    verb: &'static str,
    object: &'static str,
}

const DOMAINS: [Domain; 3] = [
    Domain {
        speaker: "Imani Okafor",
        other_speaker: "Tomas Reyes",
        group_words: "our ward",
        description: "ward",
        other_group_words: "our pharmacy",
        other_description: "pharmacy",
        verb: "admitted",
        object: "two patients",
    },
    Domain {
        speaker: "Priya Raman",
        other_speaker: "Lena Dorsey",
        group_words: "our on-call team",
        description: "on-call team",
        other_group_words: "our platform team",
        other_description: "platform team",
        verb: "restarted",
        object: "the router",
    },
    Domain {
        speaker: "Harriet Vance",
        other_speaker: "Kofi Mensah",
        group_words: "our litigation team",
        description: "litigation team",
        other_group_words: "our tax team",
        other_description: "tax team",
        verb: "filed",
        object: "the motion",
    },
];

fn identity_named(name: &str) -> SourceIdentity {
    SourceIdentity::new(name.into()).unwrap()
}

/// A chat turn of `text` by `speaker`, of `kind` when declared, with
/// `listener` the one other participant when there is one.
fn chat(
    text: &str,
    speaker: &str,
    kind: Option<AgentKind>,
    listener: Option<&str>,
) -> SourceContext {
    SourceContext::new(
        SourceContextParts {
            created_at: None,
            creator: Some(identity_named(speaker)),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: Some("en".into()),
            region: None,
            segments: Vec::new(),
        },
        text,
    )
    .unwrap()
    .with_utterance(
        Utterance::new(UtteranceParts {
            creator_kind: kind,
            participants: std::iter::once(speaker)
                .chain(listener)
                .map(identity_named)
                .collect(),
            ..UtteranceParts::default()
        })
        .unwrap(),
    )
}

/// The open type composition proposes every reference to a source agent
/// under.
fn source_agent(role: CandidateSourceRole) -> CandidateEntity {
    let open = AssertionEntityType::new(
        "source agent".into(),
        "agent identified in the memory envelope".into(),
        EntityTypeResolution::Open,
    )
    .ok();
    CandidateEntity::new(CandidateEntityRef::Source(role), open, false)
}

/// The speaker's group cited at `words` in `text`, described as
/// `description`, with `others` beside the speaker.
fn group(
    text: &str,
    words: &str,
    description: Option<&str>,
    others: Vec<GroupMember>,
) -> CandidateEntity {
    CandidateEntity::new(
        CandidateEntityRef::Group(
            GroupReferent::new(
                Some(citation(text, words)),
                ReferenceLabel::SpeakerGroup,
                CandidateSourceRole::Creator,
                description,
                others,
            )
            .unwrap(),
        ),
        None,
        false,
    )
}

/// A described referent cited at `words` in `text` with `description`.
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

/// What one published memory says: its text, its source, its subject, the
/// object quoted after its verb, the holders marked on its fillers and the
/// names a detector found.
struct Said<'a> {
    text: &'a str,
    source: SourceContext,
    subject: CandidateSlot,
    verb: &'a str,
    object: &'a str,
    holders: Vec<(&'a str, &'a str, CandidateEntity)>,
    findings: &'a [(&'a str, &'a str)],
}

fn publish(db: &crate::MetadataDb, memory_id: MemoryId, lsn: u64, said: Said<'_>) {
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let vocabulary = vocabulary(db);
    let mut input =
        FixtureExtraction::new(&vocabulary, said.text, said.findings).with_source(said.source);
    input.ingested_at(AT);
    input.push(
        AssertionKind::Event,
        said.verb,
        vec![
            CandidateRole::Slot {
                slot: StructuralSlot::Subject,
                value: said.subject,
            },
            CandidateRole::Slot {
                slot: StructuralSlot::Object,
                value: CandidateSlot::Literal {
                    text: said.object.into(),
                    citation: CandidateCitation::Quote(CitationRef::Text(citation(
                        said.text,
                        said.object,
                    ))),
                },
            },
        ],
        Vec::new(),
        None,
    );
    for (filler, quote, holder) in said.holders {
        input.held_by_entity(filler, quote, holder);
    }
    input.publish(db, memory_id, lsn);
}

/// Publishes `speaker`'s memory `text`, whose subject is the speaker's
/// group cited at `words` and described as `description`.
#[allow(clippy::too_many_arguments)]
fn publish_group(
    db: &crate::MetadataDb,
    memory_id: MemoryId,
    lsn: u64,
    (speaker, listener): (&str, Option<&str>),
    text: &str,
    (words, description): (&str, Option<&str>),
    others: Vec<GroupMember>,
    (verb, object): (&str, &str),
) {
    publish(
        db,
        memory_id,
        lsn,
        Said {
            text,
            source: chat(text, speaker, Some(AgentKind::Person), listener),
            subject: CandidateSlot::Entity(group(text, words, description, others)),
            verb,
            object,
            holders: Vec::new(),
            findings: &[],
        },
    );
}

fn live_ids(db: &crate::MetadataDb) -> Vec<EntityId> {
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
            entity_identity_get(&read, *id)
                .unwrap()
                .is_some_and(|row| row.merged_into().is_none())
        })
        .collect()
}

fn row(db: &crate::MetadataDb, id: EntityId) -> crate::EntityMetadata {
    entity_identity_get(&db.read_txn().unwrap(), id)
        .unwrap()
        .unwrap()
}

/// Every live speaker's group, with the speaker it speaks for.
fn groups(db: &crate::MetadataDb) -> Vec<(EntityId, EntityId)> {
    let mut found: Vec<(EntityId, EntityId)> = live_ids(db)
        .into_iter()
        .filter_map(|id| match row(db, id).role() {
            EntityRole::SpeakerGroup(speaker) => Some((id, speaker)),
            EntityRole::Plain | EntityRole::SourceAgent => None,
        })
        .collect();
    found.sort();
    found
}

/// The live entity whose recorded name is `name`.
fn entity_named(db: &crate::MetadataDb, name: &str) -> Option<EntityId> {
    let read = db.read_txn().unwrap();
    live_ids(db).into_iter().find(|id| {
        entity_get(&read, &keys(), *id)
            .unwrap()
            .is_some_and(|entity| entity.canonical_name.as_deref() == Some(name))
    })
}

/// The live open entities whose recorded name is `words`.
fn open_entities_cited(db: &crate::MetadataDb, words: &str) -> Vec<EntityId> {
    let read = db.read_txn().unwrap();
    live_ids(db)
        .into_iter()
        .filter(|id| {
            row(db, *id).standing() == EntityStanding::Open
                && entity_get(&read, &keys(), *id)
                    .unwrap()
                    .is_some_and(|entity| entity.canonical_name.as_deref() == Some(words))
        })
        .collect()
}

/// The kind recorded for `id`, if any.
fn kind_of(db: &crate::MetadataDb, id: EntityId) -> Option<String> {
    entity_get(&db.read_txn().unwrap(), &keys(), id)
        .unwrap()
        .and_then(|entity| entity.kind.map(|kind| kind.as_str().to_owned()))
}

/// The statements `memory_id` files.
fn filed_by(db: &crate::MetadataDb, memory_id: MemoryId) -> Vec<Statement> {
    statements(db)
        .into_iter()
        .filter(|statement| cites(statement, memory_id))
        .collect()
}

/// Whether `memory_id` files that `holder` holds the entity `held`.
fn files_holding(
    db: &crate::MetadataDb,
    memory_id: MemoryId,
    holder: EntityId,
    held: EntityId,
) -> bool {
    filed_by(db, memory_id).iter().any(|statement| {
        matches!(statement.subject, SubjectRef::Entity(id) if id == holder)
            && matches!(statement.object, StatementObject::Entity(id) if id == held)
    })
}

/// Whether `memory_id` files a statement whose subject is `entity`.
fn files_about(db: &crate::MetadataDb, memory_id: MemoryId, entity: EntityId) -> bool {
    filed_by(db, memory_id)
        .iter()
        .any(|statement| matches!(statement.subject, SubjectRef::Entity(id) if id == entity))
}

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

/// The pending reference-tier proposals, as `(proposal, source, candidate)`.
fn pending_reference_proposals(db: &crate::MetadataDb) -> Vec<(MergeId, EntityId, EntityId)> {
    let read = db.read_txn().unwrap();
    let queue = match read.open_table(MERGE_REVIEW_QUEUE_TABLE) {
        Ok(queue) => queue,
        Err(redb::TableError::TableDoesNotExist(_)) => return Vec::new(),
        Err(error) => panic!("{error}"),
    };
    let mut found: Vec<(MergeId, EntityId, EntityId)> = queue
        .iter()
        .unwrap()
        .map(|entry| entry.unwrap().1.value())
        .filter(|proposal| {
            proposal.tier_that_proposed == proposal_tier::REFERENCE
                && proposal.status == proposal_status::PENDING
        })
        .map(|proposal| {
            (
                MergeId::from_bytes(proposal.proposal_id),
                EntityId::from_bytes(proposal.source_entity),
                EntityId::from_bytes(proposal.candidate_entity),
            )
        })
        .collect();
    found.sort_by_key(|(_, source, candidate)| (*source, *candidate));
    found
}

/// The holder of the description `words` scoped to `anchor`.
fn holder_of(db: &crate::MetadataDb, words: &str, anchor: Option<EntityId>) -> DescriptionHolder {
    let tag = description_tag(&keys(), crate::TagGeneration::FIRST, words, anchor)
        .unwrap()
        .unwrap();
    let txn = db.write_txn().unwrap();
    let found = description_holder(&txn, scope(), tag).unwrap();
    txn.abort().unwrap();
    found
}

/// An open entity named by `words`, waiting under the name `name` and
/// proposed for review with `ambiguous_with`, created as admission creates
/// one.
fn opened_named(
    db: &crate::MetadataDb,
    words: &str,
    name: &str,
    ambiguous_with: &[EntityId],
) -> EntityId {
    let txn = db.statement_write_txn().unwrap();
    let id = EntityId::new();
    put_open_entity_ordered(
        &txn,
        &keys(),
        scope(),
        id,
        OpenIdentity::Named,
        name,
        None,
        &MentionWrite::named(SUBJECT, SessionId(4), memory(1), AT, words),
        MentionOrder::Arrival,
    )
    .unwrap();
    open_entity(&txn, scope(), id, &[name_key(name)], ambiguous_with, AT).unwrap();
    txn.commit().unwrap();
    id
}

/// Keeps `description` as words `entity` was given, unheld, as a memory
/// describing an open entity keeps it.
fn give_description(db: &crate::MetadataDb, entity: EntityId, description: &str) {
    let txn = db.write_txn().unwrap();
    let tag = description_tag(&keys(), crate::TagGeneration::FIRST, description, None)
        .unwrap()
        .unwrap();
    keep_words(
        &txn,
        &keys(),
        scope(),
        entity,
        KeyWordsUse::DescriptionKey,
        tag,
        Words {
            text: description,
            anchor: None,
            shape: None,
        },
        StatedBy {
            memory: memory(1),
            subject: Some(SUBJECT),
        },
    )
    .unwrap();
    txn.commit().unwrap();
}

#[test]
fn each_speaker_owns_its_described_group_and_repeating_it_binds_the_same_group() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let text = format!("{} {} {}.", domain.group_words, domain.verb, domain.object);
        let words = (domain.group_words, Some(domain.description));
        let said = (domain.verb, domain.object);
        publish_group(
            &db,
            memory(1),
            1,
            (domain.speaker, None),
            &text,
            words,
            Vec::new(),
            said,
        );
        publish_group(
            &db,
            memory(2),
            2,
            (domain.speaker, None),
            &text,
            words,
            Vec::new(),
            said,
        );
        let speaker = entity_named(&db, domain.speaker).expect("the speaker is an entity");
        let found = groups(&db);
        assert_eq!(
            found.len(),
            1,
            "{}: one group for one speaker",
            domain.speaker
        );
        let (one, of) = found[0];
        assert_eq!(
            of, speaker,
            "{}: the group speaks for its speaker",
            domain.speaker
        );
        assert_eq!(
            kind_of(&db, one),
            None,
            "{}: a speaker's group is a group, never an organization",
            domain.speaker
        );
        assert!(files_about(&db, memory(1), one) && files_about(&db, memory(2), one));

        publish_group(
            &db,
            memory(3),
            3,
            (domain.other_speaker, None),
            &text,
            words,
            Vec::new(),
            said,
        );
        let found = groups(&db);
        assert_eq!(
            found.len(),
            2,
            "{}: another speaker's same words are another group",
            domain.other_speaker
        );
        let other = entity_named(&db, domain.other_speaker).expect("the second speaker");
        assert!(found.iter().any(|(_, of)| *of == other));
        assert_eq!(
            holder_of(&db, domain.description, Some(speaker)),
            DescriptionHolder::One(one)
        );
    }
}

#[test]
fn one_speakers_differently_described_groups_are_distinct_and_undescribed_us_is_its_own() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let said = (domain.verb, domain.object);
        let text = format!("{} {} {}.", domain.group_words, domain.verb, domain.object);
        let other_text = format!(
            "{} {} {}.",
            domain.other_group_words, domain.verb, domain.object
        );
        let we_text = format!("we {} {}.", domain.verb, domain.object);
        let speaker = (domain.speaker, None);
        publish_group(
            &db,
            memory(1),
            1,
            speaker,
            &text,
            (domain.group_words, Some(domain.description)),
            Vec::new(),
            said,
        );
        publish_group(
            &db,
            memory(2),
            2,
            speaker,
            &other_text,
            (domain.other_group_words, Some(domain.other_description)),
            Vec::new(),
            said,
        );
        publish_group(
            &db,
            memory(3),
            3,
            speaker,
            &we_text,
            ("we", None),
            Vec::new(),
            said,
        );
        publish_group(
            &db,
            memory(4),
            4,
            speaker,
            &we_text,
            ("we", None),
            Vec::new(),
            said,
        );
        assert_eq!(
            groups(&db).len(),
            3,
            "{}: two descriptions and the undescribed group",
            domain.speaker
        );
    }
}

#[test]
fn us_binds_the_speakers_group_and_every_identified_member_holds_it() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let text = format!("{} told us about {}.", domain.other_speaker, domain.object);
        publish(
            &db,
            memory(1),
            1,
            Said {
                text: &text,
                source: chat(&text, domain.speaker, None, Some(domain.other_speaker)),
                subject: CandidateSlot::Entity(group(
                    &text,
                    "us",
                    None,
                    vec![GroupMember::Agent(CandidateSourceRole::Audience)],
                )),
                verb: "told",
                object: domain.object,
                holders: Vec::new(),
                findings: &[],
            },
        );
        let [(team, of)]: [(EntityId, EntityId); 1] = groups(&db).try_into().unwrap();
        let speaker = entity_named(&db, domain.speaker).expect("the speaker");
        let listener = entity_named(&db, domain.other_speaker).expect("the listener");
        assert_eq!(of, speaker);
        assert!(
            files_holding(&db, memory(1), speaker, team),
            "{}: the speaker holds its group",
            domain.speaker
        );
        assert!(
            files_holding(&db, memory(1), listener, team),
            "{}: the listener it includes holds it too",
            domain.other_speaker
        );
    }
}

#[test]
fn a_cited_offered_group_is_the_group_and_no_speaker_group_is_minted() {
    const OFFERED: [(&str, &str, &str); 3] = [
        ("St. Brigid Clinic", "Imani Okafor", "admitted two patients"),
        ("Northwind Freight", "Priya Raman", "shipped the order"),
        ("Halvorsen Lund LLP", "Harriet Vance", "filed the motion"),
    ];
    for (organization, speaker, rest) in OFFERED {
        let (_dir, db, _) = fixture();
        let (verb, object) = rest.split_once(' ').unwrap();
        let named = format!("{organization} {rest}.");
        let vocabulary = vocabulary(&db);
        let mut input =
            FixtureExtraction::new(&vocabulary, &named, &[(organization, "organization")]);
        input.ingested_at(AT);
        let subject = input.finding(organization);
        input.push(
            AssertionKind::Event,
            verb,
            vec![
                CandidateRole::Slot {
                    slot: StructuralSlot::Subject,
                    value: subject,
                },
                CandidateRole::Slot {
                    slot: StructuralSlot::Object,
                    value: CandidateSlot::Literal {
                        text: object.into(),
                        citation: CandidateCitation::Quote(CitationRef::Text(citation(
                            &named, object,
                        ))),
                    },
                },
            ],
            Vec::new(),
            None,
        );
        input.publish(&db, memory(1), 1);
        let offered = entity_named(&db, organization).expect("the organization is an entity");

        let text = format!("we {rest}.");
        publish_group(
            &db,
            memory(2),
            2,
            (speaker, None),
            &text,
            ("we", None),
            vec![GroupMember::known(organization).unwrap()],
            (verb, object),
        );
        assert!(
            groups(&db).is_empty(),
            "{organization}: no speaker group is minted"
        );
        assert!(
            files_about(&db, memory(2), offered),
            "{organization}: the fact is its"
        );
        let speaker = entity_named(&db, speaker).expect("the speaker");
        assert!(
            files_holding(&db, memory(2), speaker, offered),
            "{organization}: the speaker holds the organization it speaks for"
        );
    }
}

#[test]
fn my_boss_is_one_open_entity_per_speaker() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let text = format!("my boss {} {}.", domain.verb, domain.object);
        let said = |speaker: &'static str| Said {
            text: &text,
            source: chat(&text, speaker, Some(AgentKind::Person), None),
            subject: CandidateSlot::Entity(described(&text, "my boss", "boss")),
            verb: domain.verb,
            object: domain.object,
            holders: vec![("my boss", "my", source_agent(CandidateSourceRole::Creator))],
            findings: &[],
        };
        publish(&db, memory(1), 1, said(domain.speaker));
        publish(&db, memory(2), 2, said(domain.speaker));
        assert_eq!(
            open_entities_cited(&db, "my boss").len(),
            1,
            "{}: one speaker's boss is one entity",
            domain.speaker
        );
        assert_eq!(counts(&db), (1, 0), "{}", domain.speaker);
        publish(&db, memory(3), 3, said(domain.other_speaker));
        let bosses = open_entities_cited(&db, "my boss");
        assert_eq!(
            bosses.len(),
            2,
            "{}: another speaker's boss is another entity",
            domain.other_speaker
        );
        assert_eq!(counts(&db), (2, 0), "{}", domain.other_speaker);
        assert!(
            waiting(&db, description_key("boss")).is_empty(),
            "{}: an anchored description never waits under the bare key",
            domain.speaker
        );
        let first = entity_named(&db, domain.speaker).expect("the first speaker");
        let anchored = OpenReferenceKey::anchored_description(
            &keys(),
            crate::TagGeneration::FIRST,
            "boss",
            Some(first),
        )
        .unwrap()
        .unwrap();
        assert_eq!(waiting(&db, anchored).len(), 1, "{}", domain.speaker);
    }
}

#[test]
fn a_holding_is_stored_when_its_holder_is_a_group_or_an_open_referent() {
    for domain in DOMAINS {
        let (_dir, db, _) = fixture();
        let text = format!("our van {} {}.", domain.verb, domain.object);
        publish(
            &db,
            memory(1),
            1,
            Said {
                text: &text,
                source: chat(&text, domain.speaker, Some(AgentKind::Person), None),
                subject: CandidateSlot::Entity(described(&text, "our van", "van")),
                verb: domain.verb,
                object: domain.object,
                holders: vec![("our van", "our", group(&text, "our", None, Vec::new()))],
                findings: &[],
            },
        );
        let [(team, _)]: [(EntityId, EntityId); 1] = groups(&db).try_into().unwrap();
        assert!(
            files_about(&db, memory(1), team),
            "{}: the group's holding is stored",
            domain.speaker
        );

        let text = format!("my boss's laptop {} {}.", domain.verb, domain.object);
        publish(
            &db,
            memory(2),
            2,
            Said {
                text: &text,
                source: chat(&text, domain.speaker, Some(AgentKind::Person), None),
                subject: CandidateSlot::Entity(described(&text, "my boss's laptop", "laptop")),
                verb: domain.verb,
                object: domain.object,
                holders: vec![
                    (
                        "my boss's laptop",
                        "my boss",
                        described(&text, "my boss", "boss"),
                    ),
                    ("my boss", "my", source_agent(CandidateSourceRole::Creator)),
                ],
                findings: &[],
            },
        );
        let [boss]: [EntityId; 1] = open_entities_cited(&db, "my boss").try_into().unwrap();
        assert!(
            files_about(&db, memory(2), boss),
            "{}: the open boss's holding is stored",
            domain.speaker
        );
    }
}

/// A speaker, its declared kind, the evidence its source carries and the
/// kind its entity is stored with.
type SpeakerKindCase<'a> = (
    &'a str,
    Option<AgentKind>,
    &'a [(&'a str, &'a str)],
    Option<&'a str>,
);

#[test]
fn a_speakers_kind_comes_from_its_declaration_or_evidence_and_is_never_presumed() {
    let cases: [SpeakerKindCase<'_>; 6] = [
        ("Imani Okafor", Some(AgentKind::Person), &[], Some("person")),
        ("pager-bot", Some(AgentKind::Service), &[], Some("service")),
        (
            "Docket Clerk 7",
            Some(AgentKind::Device),
            &[],
            Some("device"),
        ),
        // A detector label spelling the speaker's name is no kind.
        (
            "St. Brigid Clinic",
            None,
            &[("St. Brigid Clinic", "organization")],
            None,
        ),
        (
            "Mara Lindqvist",
            None,
            &[("Mara Lindqvist", "person")],
            None,
        ),
        ("rtr-07", None, &[], None),
    ];
    for (speaker, declared, findings, expected) in cases {
        let (_dir, db, _) = fixture();
        let text = format!("{speaker} confirmed the pickup.");
        publish(
            &db,
            memory(1),
            1,
            Said {
                text: &text,
                source: chat(&text, speaker, declared, None),
                subject: CandidateSlot::Entity(source_agent(CandidateSourceRole::Creator)),
                verb: "confirmed",
                object: "the pickup",
                holders: Vec::new(),
                findings,
            },
        );
        let id = entity_named(&db, speaker).expect("the speaker is an entity");
        assert_eq!(kind_of(&db, id).as_deref(), expected, "{speaker}");
        assert_eq!(
            row(&db, id).role(),
            EntityRole::SourceAgent,
            "{speaker}: marked as an agent of the source"
        );
    }
}

#[test]
fn settling_the_last_pending_review_settles_the_ambiguity() {
    for (entity_type, first_name, second_name, words) in [
        ("Person", "Ruth Adeyemi", "Ruth Okoro", "Ruth"),
        ("Concept", "gen-b2 north", "gen-b2 south", "gen-b2"),
        (
            "Organization",
            "Harlow Pike LLP",
            "Harlow Pike Inc",
            "Harlow Pike",
        ),
    ] {
        let (_dir, db, _) = fixture();
        let first = put_entity(&db, entity_type, first_name);
        let second = put_entity(&db, entity_type, second_name);
        let open = opened_named(&db, words, words, &[first, second]);
        assert_eq!(counts(&db), (1, 1), "{words}: open and ambiguous");
        let proposals = pending_reference_proposals(&db);
        assert_eq!(proposals.len(), 2, "{words}: one proposal per holder");
        let decide = |proposal: MergeId, status: u8| {
            let txn = db.write_txn().unwrap();
            update_proposal_status(&txn, scope(), proposal, status, 0.0, AT + 5).unwrap();
            txn.commit().unwrap();
        };
        decide(proposals[0].0, proposal_status::REJECTED);
        assert_eq!(counts(&db), (1, 1), "{words}: one proposal still pending");
        decide(proposals[1].0, proposal_status::REJECTED);
        assert_eq!(counts(&db), (1, 0), "{words}: review settled the ambiguity");
        decide(proposals[1].0, proposal_status::REJECTED);
        assert_eq!(
            counts(&db),
            (1, 0),
            "{words}: deciding again settles nothing"
        );
        assert_eq!(row(&db, open).standing(), EntityStanding::Open);
    }
}

#[test]
fn merging_an_ambiguous_open_entity_settles_once_and_unmerging_reopens_it_unambiguous() {
    for (entity_type, first_name, second_name, words) in [
        ("Person", "Ruth Adeyemi", "Ruth Okoro", "Ruth"),
        ("Concept", "gen-b2 north", "gen-b2 south", "gen-b2"),
        (
            "Organization",
            "Harlow Pike LLP",
            "Harlow Pike Inc",
            "Harlow Pike",
        ),
    ] {
        let (_dir, db, _) = fixture();
        let first = put_entity(&db, entity_type, first_name);
        let second = put_entity(&db, entity_type, second_name);
        let open = opened_named(&db, words, words, &[first, second]);
        assert_eq!(counts(&db), (1, 1));
        let proposals = pending_reference_proposals(&db);
        assert_eq!(proposals.len(), 2, "{words}: one proposal per holder");
        let txn = db.statement_write_txn().unwrap();
        merge_entity(
            &txn,
            first,
            open,
            1.0,
            "review".into(),
            MergeActor::System,
            crate::entity::merge::MergeAuthority::Reviewer,
            60,
            AT + 3,
        )
        .unwrap();
        txn.commit().unwrap();
        assert_eq!(counts(&db), (0, 0), "{words}: resolved and settled");
        assert!(
            pending_reference_proposals(&db).is_empty(),
            "{words}: a resolved entity's proposals are dismissed"
        );
        // Review stamping the proposal it approved after the merge settles
        // nothing twice.
        let txn = db.write_txn().unwrap();
        update_proposal_status(
            &txn,
            scope(),
            proposals[0].0,
            proposal_status::APPROVED,
            1.0,
            AT + 4,
        )
        .unwrap();
        txn.commit().unwrap();
        assert_eq!(
            counts(&db),
            (0, 0),
            "{words}: closing it settles nothing twice"
        );

        let txn = db.statement_write_txn().unwrap();
        unmerge_entity(&txn, open, MergeActor::System, AT + 5).unwrap();
        txn.commit().unwrap();
        assert_eq!(counts(&db), (1, 0), "{words}: open again, not ambiguous");
        assert_eq!(waiting(&db, name_key(words)), vec![open]);
    }
}

#[test]
fn an_ambiguous_name_opens_the_referent_and_parks_a_proposal_with_each_holder() {
    for (entity_type, first_name, second_name, spelling, words) in [
        ("Person", "Ruth Adeyemi", "Ruth Okoro", "Ruth", "the nurse"),
        (
            "Concept",
            "gen-b2 north",
            "gen-b2 south",
            "the b2 unit",
            "that unit",
        ),
        (
            "Organization",
            "Harlow Pike LLP",
            "Harlow Pike Inc",
            "Harlow",
            "the firm",
        ),
    ] {
        let (_dir, db, _) = fixture();
        let first = put_entity(&db, entity_type, first_name);
        let second = put_entity(&db, entity_type, second_name);
        add_spelling(&db, first, spelling);
        add_spelling(&db, second, spelling);
        let text = format!("{words} signed the order.");
        let referent = OpenReferent::new(
            words,
            Some(citation(&text, words)),
            ReferenceLabel::Described,
            Some(ReferentKey::named(spelling, None).unwrap()),
            None,
        )
        .unwrap();
        publish(
            &db,
            memory(1),
            1,
            Said {
                text: &text,
                source: chat(&text, "Ama Boateng", Some(AgentKind::Person), None),
                subject: CandidateSlot::Entity(CandidateEntity::new(
                    CandidateEntityRef::Open(referent),
                    None,
                    false,
                )),
                verb: "signed",
                object: "the order",
                holders: Vec::new(),
                findings: &[],
            },
        );
        let [open]: [EntityId; 1] = open_entities_cited(&db, words).try_into().unwrap();
        let mut parked: Vec<(EntityId, EntityId)> = pending_reference_proposals(&db)
            .into_iter()
            .map(|(_, source, candidate)| (source, candidate))
            .collect();
        parked.sort();
        let mut expected = vec![(open, first), (open, second)];
        expected.sort();
        assert_eq!(parked, expected, "{spelling}: both holders go to review");
        assert_eq!(counts(&db), (1, 1), "{spelling}: open and ambiguous");
        assert_eq!(waiting(&db, name_key(spelling)), vec![open]);
    }
}

#[test]
fn forgetting_the_last_memory_of_an_open_entity_discards_it_and_restoring_reopens_it() {
    for (words, description) in [
        ("the night nurse", "night nurse"),
        ("the standby generator", "standby generator"),
        ("the opposing firm", "opposing firm"),
    ] {
        let (_dir, db, _) = fixture();
        let text = format!("{words} reported a fault.");
        publish(
            &db,
            memory(1),
            1,
            Said {
                text: &text,
                source: chat(&text, "Ama Boateng", Some(AgentKind::Person), None),
                subject: CandidateSlot::Entity(described(&text, words, description)),
                verb: "reported",
                object: "a fault",
                holders: Vec::new(),
                findings: &[],
            },
        );
        let [open]: [EntityId; 1] = open_entities_cited(&db, words).try_into().unwrap();
        assert_eq!(counts(&db), (1, 0), "{words}");

        let txn = db.statement_write_txn().unwrap();
        crate::space_forget_cascade::apply_space_forget_cascade(
            &txn,
            scope(),
            memory(1),
            crate::space_forget_cascade::SpaceForgetTransition::SoftFromActive,
            AT + 10,
            crate::cascade::ForgetGrace::DEFAULT,
        )
        .unwrap();
        txn.commit().unwrap();
        assert_eq!(counts(&db), (0, 0), "{words}: the reference is discarded");
        assert!(
            waiting(&db, description_key(description)).is_empty(),
            "{words}"
        );

        let txn = db.statement_write_txn().unwrap();
        crate::space_forget_cascade::revert_space_forget(&txn, scope(), memory(1), AT + 20)
            .unwrap();
        txn.commit().unwrap();
        assert_eq!(counts(&db), (1, 0), "{words}: restored and open again");
        assert_eq!(
            waiting(&db, description_key(description)),
            vec![open],
            "{words}"
        );
    }
}

#[test]
fn a_late_merge_hands_the_open_entitys_descriptions_to_the_survivor_unless_another_holds_them() {
    for (entity_type, name, other, description) in [
        ("Person", "Ruth Adeyemi", "Omar Haddad", "night nurse"),
        ("Concept", "gen-b2", "gen-c4", "standby generator"),
        (
            "Organization",
            "Harlow Pike LLP",
            "Marsh Quill LLP",
            "opposing firm",
        ),
    ] {
        let (_dir, db, _) = fixture();
        let open = opened_named(&db, name, name, &[]);
        give_description(&db, open, description);
        assert_eq!(holder_of(&db, description, None), DescriptionHolder::Absent);
        let survivor = put_entity(&db, entity_type, name);
        let txn = db.statement_write_txn().unwrap();
        let outcome = settle_arrivals(&txn, scope(), &[name_key(name)], AT + 2).unwrap();
        txn.commit().unwrap();
        assert_eq!(outcome.merged, vec![(open, survivor)], "{name}");
        assert_eq!(
            holder_of(&db, description, None),
            DescriptionHolder::One(survivor),
            "{name}: the survivor holds the description it was given"
        );
        assert_eq!(counts(&db), (0, 0), "{name}");

        let txn = db.statement_write_txn().unwrap();
        unmerge_entity(&txn, open, MergeActor::System, AT + 3).unwrap();
        txn.commit().unwrap();
        assert_eq!(
            holder_of(&db, description, None),
            DescriptionHolder::Absent,
            "{name}: an unmerge returns the description"
        );
        assert_eq!(counts(&db), (1, 0), "{name}: open again");

        let (_dir, db, _) = fixture();
        let open = opened_named(&db, name, name, &[]);
        give_description(&db, open, description);
        let holder = put_entity(&db, entity_type, other);
        let txn = db.write_txn().unwrap();
        let key = description_key(description);
        hold_description(&txn, scope(), holder, key, key.tag()).unwrap();
        txn.commit().unwrap();
        let survivor = put_entity(&db, entity_type, name);
        let txn = db.statement_write_txn().unwrap();
        settle_arrivals(&txn, scope(), &[name_key(name)], AT + 2).unwrap();
        txn.commit().unwrap();
        assert_eq!(
            holder_of(&db, description, None),
            DescriptionHolder::One(holder),
            "{name}: a description identifies one entity, never two"
        );
        assert_ne!(holder, survivor);
    }
}

/// The admission outcome of each fact of an assertion set, and the
/// diagnostics it logged.
fn admission_of(
    rows: &AssertionSetRows,
) -> (
    Vec<(u32, AdmissionDisposition)>,
    Vec<brain_core::nodes::assertion_derivation::AdmissionDiagnosticKind>,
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
        .map(|row| row.kind)
        .collect();
    (outcomes, diagnostics)
}

#[test]
fn a_speakers_group_under_its_own_label_is_admitted_in_every_slot_and_its_facts_links_resolve() {
    use brain_core::nodes::assertion_derivation::{
        AdmissionDiagnosticKind, CandidateLink, CandidateRef,
    };
    use brain_core::nodes::{LinkKind, Polarity, RoleIdentity};
    // The speaker's group labelled as such, as recipient, subject and
    // participant of a fact another fact of the memory links to.
    for domain in DOMAINS {
        for (slot, position) in [
            (StructuralSlot::Recipient, "recipient"),
            (StructuralSlot::Subject, "subject"),
            (StructuralSlot::Participant, "participant"),
        ] {
            let (_dir, db, first) = fixture();
            let vocabulary = vocabulary(&db);
            let text = format!(
                "{} informed {} that {} {}.",
                domain.other_speaker, domain.group_words, domain.verb, domain.object
            );
            let mut input = FixtureExtraction::new(&vocabulary, &text, &[]).with_source(chat(
                &text,
                domain.speaker,
                Some(AgentKind::Person),
                None,
            ));
            input.ingested_at(AT);
            let group_role = CandidateRole::Slot {
                slot,
                value: CandidateSlot::Entity(group(
                    &text,
                    domain.group_words,
                    Some(domain.description),
                    Vec::new(),
                )),
            };
            let teller = CandidateRole::Slot {
                slot: if slot == StructuralSlot::Subject {
                    StructuralSlot::Participant
                } else {
                    StructuralSlot::Subject
                },
                value: CandidateSlot::Literal {
                    text: domain.other_speaker.into(),
                    citation: CandidateCitation::Quote(CitationRef::Text(citation(
                        &text,
                        domain.other_speaker,
                    ))),
                },
            };
            input.push_stated(
                "informed",
                vec![teller, group_role],
                Polarity::Positive,
                Vec::new(),
            );
            input.labelled_as(
                domain.group_words,
                ReferenceLabel::SpeakerGroup,
                RoleIdentity::Members,
            );
            input.push_stated(
                domain.verb,
                vec![CandidateRole::Slot {
                    slot: StructuralSlot::Object,
                    value: CandidateSlot::Literal {
                        text: domain.object.into(),
                        citation: CandidateCitation::Quote(CitationRef::Text(citation(
                            &text,
                            domain.object,
                        ))),
                    },
                }],
                Polarity::Positive,
                vec![CandidateLink {
                    kind: LinkKind::PartOf,
                    target: CandidateRef::Local(1),
                }],
            );
            let (_, rows) = input.publish(&db, first, 1);
            let (outcomes, diagnostics) = admission_of(&rows);
            assert!(
                outcomes
                    .iter()
                    .all(|(_, outcome)| matches!(outcome, AdmissionDisposition::Admitted(_))),
                "{} as {position}: every fact is admitted: {outcomes:?}",
                domain.group_words
            );
            assert!(
                !diagnostics.contains(&AdmissionDiagnosticKind::InvalidFactLink),
                "{} as {position}: the links resolve: {diagnostics:?}",
                domain.group_words
            );
            let [(_, of)]: [(EntityId, EntityId); 1] = groups(&db).try_into().unwrap();
            assert_eq!(
                Some(of),
                entity_named(&db, domain.speaker),
                "{} as {position}: the speaker's group",
                domain.group_words
            );
        }
    }
}
