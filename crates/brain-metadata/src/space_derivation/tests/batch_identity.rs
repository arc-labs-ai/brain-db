//! Members of one derivation batch resolve names against the rows of the
//! members before them: a name the batch proposes twice names one entity,
//! whatever kind each member declares or extracts for it, and no member is
//! refused for a name another member of the batch created. A one-word name
//! that begins a declared participant's name stays its own entity and leaves
//! the pair for review.

use super::liveness::vocabulary;
use super::*;
use crate::entity::ops::entity_get;
use crate::recovery::memory::seal_encode_source_context;
use brain_core::conflict_key::ConflictKeys;
use brain_core::nodes::assertion_derivation::{
    AssertionCandidate, AssertionCandidateParts, CandidateEntity, CandidateEntityRef,
    CandidateOutcome, CandidatePredicate, CandidateRole, CandidateSlot, CitationRef, ComposeLimits,
    ComposedAssertions, ComposedCandidate, DerivationAttemptContext, DerivationGeneration,
    DerivationKey, DetectedSpans, DetectionLabelId, NamedMention,
};
use brain_core::nodes::{
    AgentKind, AssertionKind, AssertionPredicate, Modality, Polarity, PredicateResolution,
    Recurrence, SourceContext, SourceContextParts, SourceIdentity, StructuralSlot, Utterance,
    UtteranceParts,
};
use brain_core::time::Span;
use brain_core::MergeId;
use std::sync::Arc;

use crate::assertion_ports::AdmissionInput;
use crate::schema::declared::ActiveVocabulary;
use crate::tables::memory_payload::put_text;

fn label(vocabulary: &ActiveVocabulary, key: &str) -> DetectionLabelId {
    vocabulary
        .detection_labels()
        .groups()
        .iter()
        .flat_map(|group| &group.labels)
        .find(|label| label.key.rsplit(':').next() == Some(key))
        .unwrap()
        .id
}

/// The subject role naming `name` in `text`, of `kind`.
fn named(vocabulary: &ActiveVocabulary, text: &str, name: &str, kind: &str) -> CandidateRole {
    let start = text.find(name).unwrap();
    let span = Span::new(start as u32, (start + name.len()) as u32).unwrap();
    let mut entity = CandidateEntity::new(
        CandidateEntityRef::Named(NamedMention {
            span,
            label: Some(label(vocabulary, kind)),
        }),
        None,
        false,
    );
    entity.record_resolved_name(name).unwrap();
    CandidateRole::Slot {
        slot: StructuralSlot::Subject,
        value: CandidateSlot::Entity(entity),
    }
}

fn identity_named(name: &str) -> SourceIdentity {
    SourceIdentity::new(name.into()).unwrap()
}

/// A chat turn by `creator` (of `kind`, when declared) among `participants`.
fn chat(
    text: &str,
    creator: &str,
    kind: Option<AgentKind>,
    participants: &[&str],
) -> SourceContext {
    SourceContext::new(
        SourceContextParts {
            created_at: None,
            creator: Some(identity_named(creator)),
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
            participants: participants
                .iter()
                .map(|name| identity_named(name))
                .collect(),
            ..UtteranceParts::default()
        })
        .unwrap(),
    )
}

/// Seeds memory `slot` with `text` and `context`, and prepares its one fact
/// `verb` over `roles` against the committed rows only.
fn prepared(
    db: &crate::MetadataDb,
    vocabulary: &Arc<ActiveVocabulary>,
    slot: u64,
    text: &str,
    context: Option<SourceContext>,
    roles: Vec<CandidateRole>,
) -> Turn {
    let id = memory(slot);
    if slot != 1 {
        seed_memory(db, id, Some(SUBJECT));
    }
    let txn = db.statement_write_txn().unwrap();
    put_text(&txn, Some(&keys()), scope(), id, text.as_bytes()).unwrap();
    let sealed = seal_encode_source_context(
        Some(&keys()),
        scope(),
        id,
        Some(MemorySubject::new(SUBJECT).unwrap()),
        context.as_ref(),
    )
    .unwrap();
    let mut row = txn
        .open_table(MEMORIES_TABLE)
        .unwrap()
        .get(id.to_be_bytes())
        .unwrap()
        .unwrap()
        .value()
        .with_encoded_at_lsn(1)
        .with_sealed_source_context(sealed);
    row.text_size = text.len() as u32;
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(id.to_be_bytes(), row)
        .unwrap();
    txn.commit().unwrap();
    let assertion = AssertionCandidate::new(AssertionCandidateParts {
        id: 1,
        text: text.into(),
        span: CitationRef::Text(Span::new(0, text.len() as u32).unwrap()),
        predicate: Some(CandidatePredicate {
            sense: AssertionPredicate::new(
                "open".into(),
                "fixture predicate".into(),
                None,
                None,
                "en".into(),
                PredicateResolution::Open,
                text,
            )
            .unwrap(),
            citation: None,
        }),
        kind: AssertionKind::Event,
        roles,
        circumstances: Vec::new(),
        polarity: Polarity::Positive,
        modality: Modality::Actual,
        recurrence: Recurrence::Single,
        property: None,
        attribution: Vec::new(),
        links: Vec::new(),
        nested: false,
        schema_generation: vocabulary.schema().schema_generation_id(),
    })
    .unwrap();
    Turn {
        id,
        text: text.to_owned(),
        attempt: DerivationAttemptContext::new(
            DerivationKey::new(id, DerivationGeneration::new(1).unwrap()).unwrap(),
            1,
            context,
            brain_core::nodes::IngestedAt::from_commit_clock(0),
            Arc::clone(vocabulary.schema()),
        )
        .unwrap(),
        findings: DetectedSpans::new(Vec::new(), vocabulary.detection_labels(), text, 0).unwrap(),
        composed: ComposedAssertions::new(
            vec![ComposedCandidate {
                ordinal: 1,
                outcome: CandidateOutcome::Decoded(assertion),
            }],
            ComposeLimits {
                max_candidates: 4,
                max_roles: 8,
            },
        )
        .unwrap(),
    }
}

/// One member's extraction result, ready to prepare.
struct Turn {
    id: MemoryId,
    text: String,
    attempt: DerivationAttemptContext,
    findings: DetectedSpans,
    composed: ComposedAssertions,
}

impl Turn {
    fn derive(
        &self,
        txn: &StatementWriteTransaction,
        vocabulary: &ActiveVocabulary,
    ) -> Result<(SpaceDerivation, ConflictKeys), SpaceDerivationError> {
        let input = AdmissionInput::new(
            identity(),
            scope(),
            &self.attempt,
            &self.text,
            &self.findings,
            &self.composed,
        )
        .unwrap();
        let prepared = prepare_assertion_set(txn, &keys(), vocabulary, input)?;
        let conflict_keys = result_keys(&prepared, &keys())?;
        Ok((
            {
                let settlement = DerivationSettlement::Assertions(prepared);
                SpaceDerivation::new(
                    identity(),
                    NAMESPACE,
                    DerivationOrigin::Extraction { memory_id: self.id },
                    Some(SUBJECT),
                    SessionId(4),
                    brain_core::derivation_order::DerivationStamp::new(
                        brain_core::derivation_order::OriginKey::new(
                            settlement.source_revision().unwrap_or(1),
                        )
                        .unwrap(),
                        AT,
                    )
                    .unwrap(),
                    settlement,
                )
            }
            .unwrap(),
            conflict_keys,
        ))
    }
}

/// Settles `turns` as the writer settles one batch: every member pending is
/// prepared against the rows committed so far, a member that read a key a
/// pending member before it writes waits, the rest commit once as one record,
/// and the waiting members repeat. Returns each turn's refusal, if any.
fn settle_batch(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    turns: &[Turn],
) -> Vec<Option<String>> {
    let mut outcome = vec![None; turns.len()];
    let mut pending: Vec<usize> = (0..turns.len()).collect();
    let mut lsn = 9;
    while !pending.is_empty() {
        let txn = db.statement_write_txn().unwrap();
        let mut before: Vec<ConflictKeys> = Vec::new();
        let mut members = Vec::new();
        let mut waiting = Vec::new();
        for &index in &pending {
            match turns[index].derive(&txn, vocabulary) {
                Ok((member, keys)) => {
                    if before.iter().any(|earlier| keys.reads_writes_of(earlier)) {
                        waiting.push(index);
                    } else {
                        members.push((index, member));
                    }
                    before.push(keys);
                }
                Err(error) => outcome[index] = Some(error.to_string()),
            }
        }
        drop(txn);
        let derivations: Vec<SpaceDerivation> =
            members.iter().map(|(_, member)| member.clone()).collect();
        if !derivations.is_empty() {
            let applied = commit_space_derivations_settling(
                || Ok::<_, SpaceDerivationError>(db.statement_write_txn().unwrap()),
                &derivations[..],
                &keys(),
                Lsn(lsn),
            )
            .unwrap();
            for ((index, _), applied) in members.iter().zip(applied) {
                if let Err(error) = applied {
                    outcome[*index] = Some(error.to_string());
                }
            }
        }
        lsn += 1;
        pending = waiting;
    }
    outcome
}

/// The live entities whose name is `name`, with their kinds.
fn named_entities(db: &crate::MetadataDb, name: &str) -> Vec<(EntityId, Option<String>)> {
    let read = db.read_txn().unwrap();
    let table = read.open_table(ENTITY_BY_TYPE_TABLE).unwrap();
    let mut found = Vec::new();
    for row in table.iter().unwrap() {
        let (key, _) = row.unwrap();
        let id = EntityId::from(key.value().3);
        let entity = entity_get(&read, &keys(), id).unwrap().unwrap();
        if entity.canonical_name.as_deref() == Some(name) {
            found.push((id, entity.kind.map(|kind| kind.as_str().to_owned())));
        }
    }
    found
}

#[test]
fn a_batch_settles_a_speaker_and_the_same_name_declared_as_another_turns_participant_as_one_entity()
{
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let first = "Paris opens on Monday.";
    let second = "Paris closes on Friday.";
    let turns = [
        prepared(
            &db,
            &vocabulary,
            1,
            first,
            Some(chat(
                first,
                "Jivara",
                Some(AgentKind::Person),
                &["Jivara", "Velk"],
            )),
            vec![named(&vocabulary, first, "Paris", "place")],
        ),
        prepared(
            &db,
            &vocabulary,
            2,
            second,
            Some(chat(
                second,
                "Velk",
                Some(AgentKind::Person),
                &["Jivara", "Velk"],
            )),
            vec![named(&vocabulary, second, "Paris", "place")],
        ),
    ];
    assert_eq!(settle_batch(&db, &vocabulary, &turns), [None, None]);
    let jivara = named_entities(&db, "Jivara");
    assert_eq!(jivara.len(), 1, "{jivara:?}");
    assert_eq!(jivara[0].1.as_deref(), Some("person"));
    assert_eq!(named_entities(&db, "Velk").len(), 1);
    assert_eq!(named_entities(&db, "Paris").len(), 1);
}

#[test]
fn a_name_one_member_extracts_as_a_person_and_the_next_declares_untyped_is_one_entity() {
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let first = "Jivara adopted a puppy.";
    let second = "The park was busy.";
    let turns = [
        prepared(
            &db,
            &vocabulary,
            1,
            first,
            Some(chat(first, "Velk", Some(AgentKind::Person), &["Velk"])),
            vec![named(&vocabulary, first, "Jivara", "person")],
        ),
        prepared(
            &db,
            &vocabulary,
            2,
            second,
            Some(chat(second, "Velk", None, &["Jivara", "Velk"])),
            vec![named(&vocabulary, second, "park", "place")],
        ),
    ];
    assert_eq!(settle_batch(&db, &vocabulary, &turns), [None, None]);
    let jivara = named_entities(&db, "Jivara");
    assert_eq!(jivara.len(), 1, "{jivara:?}");
    assert_eq!(jivara[0].1.as_deref(), Some("person"));
}

#[test]
fn an_organisation_and_a_declared_person_sharing_a_name_in_one_batch_stay_two_entities() {
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let first = "Jordan hired two engineers.";
    let second = "We met for lunch.";
    let turns = [
        prepared(
            &db,
            &vocabulary,
            1,
            first,
            Some(chat(first, "Velk", Some(AgentKind::Person), &["Velk"])),
            vec![named(&vocabulary, first, "Jordan", "organization")],
        ),
        prepared(
            &db,
            &vocabulary,
            2,
            second,
            Some(chat(
                second,
                "Jordan",
                Some(AgentKind::Person),
                &["Jordan", "Velk"],
            )),
            Vec::new(),
        ),
    ];
    assert_eq!(settle_batch(&db, &vocabulary, &turns), [None, None]);
    let mut jordan: Vec<_> = named_entities(&db, "Jordan")
        .into_iter()
        .map(|(_, kind)| kind)
        .collect();
    jordan.sort();
    assert_eq!(
        jordan,
        [Some("organization".to_owned()), Some("person".to_owned())]
    );
}

#[test]
fn a_declared_participant_then_an_extracted_person_of_the_same_name_is_one_entity() {
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let first = "The park was busy.";
    let second = "Jivara adopted a puppy.";
    let turns = [
        prepared(
            &db,
            &vocabulary,
            1,
            first,
            Some(chat(
                first,
                "Velk",
                Some(AgentKind::Person),
                &["Jivara", "Velk"],
            )),
            vec![named(&vocabulary, first, "park", "place")],
        ),
        prepared(
            &db,
            &vocabulary,
            2,
            second,
            Some(chat(second, "Velk", Some(AgentKind::Person), &["Velk"])),
            vec![named(&vocabulary, second, "Jivara", "person")],
        ),
    ];
    assert_eq!(settle_batch(&db, &vocabulary, &turns), [None, None]);
    let jivara = named_entities(&db, "Jivara");
    // An entity created without a kind takes the first kind evidence gives
    // it, in the same batch or later.
    assert_eq!(jivara, [(jivara[0].0, Some("person".to_owned()))]);
}

#[test]
fn one_memory_declaring_a_participant_its_fact_names_as_a_person_registers_one_entity() {
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Jivara adopted a puppy.";
    let turns = [prepared(
        &db,
        &vocabulary,
        1,
        text,
        Some(chat(
            text,
            "Velk",
            Some(AgentKind::Person),
            &["Jivara", "Velk"],
        )),
        vec![named(&vocabulary, text, "Jivara", "person")],
    )];
    assert_eq!(settle_batch(&db, &vocabulary, &turns), [None]);
    let jivara = named_entities(&db, "Jivara");
    assert_eq!(jivara.len(), 1, "{jivara:?}");
    assert_eq!(jivara[0].1.as_deref(), Some("person"));
}

/// The pending reference-tier review proposals of the fixture's space, as
/// `(source, candidate)`.
fn reference_proposals(db: &crate::MetadataDb) -> Vec<(EntityId, EntityId, MergeId)> {
    use crate::entity::review::list_proposals_by_status_in_scope;
    use crate::tables::merge_review_queue::{proposal_status, proposal_tier};
    let read = db.read_txn().unwrap();
    list_proposals_by_status_in_scope(&read, scope(), proposal_status::PENDING, 64)
        .unwrap()
        .into_iter()
        .filter(|proposal| proposal.tier_that_proposed == proposal_tier::REFERENCE)
        .map(|proposal| {
            (
                EntityId::from(proposal.source_entity),
                EntityId::from(proposal.candidate_entity),
                MergeId::from_bytes(proposal.proposal_id),
            )
        })
        .collect()
}

/// A chat turn by Velk thanking `short` while `full` is a declared
/// participant, settled into a fresh space: the short form's entity, the
/// participant's entity and the store.
fn short_form_beside_participant(
    text: &str,
    short: &str,
    full: &str,
) -> (tempfile::TempDir, crate::MetadataDb, EntityId, EntityId) {
    let (dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let turns = [prepared(
        &db,
        &vocabulary,
        1,
        text,
        Some(chat(text, "Velk", Some(AgentKind::Person), &[full, "Velk"])),
        vec![named(&vocabulary, text, short, "person")],
    )];
    assert_eq!(settle_batch(&db, &vocabulary, &turns), [None], "{text}");
    let short_entities = named_entities(&db, short);
    let full_entities = named_entities(&db, full);
    assert_eq!(short_entities.len(), 1, "{text}: {short_entities:?}");
    assert_eq!(full_entities.len(), 1, "{text}: {full_entities:?}");
    (dir, db, short_entities[0].0, full_entities[0].0)
}

#[test]
fn a_short_form_beside_a_declared_participant_stays_its_own_entity_and_raises_one_proposal() {
    // A chat thanking "Dan" while Daniela takes part, and the same in
    // Japanese: spelling alone never merges, and the pair waits for review.
    for (text, short, full) in [
        ("Thanks, Dan!", "Dan", "Daniela"),
        ("健太、ありがとう!", "健太", "健太郎"),
    ] {
        let (_dir, db, short_id, full_id) = short_form_beside_participant(text, short, full);
        assert_ne!(short_id, full_id, "{text}");
        let proposals: Vec<_> = reference_proposals(&db)
            .into_iter()
            .map(|(source, candidate, _)| (source, candidate))
            .collect();
        assert_eq!(proposals, [(short_id, full_id)], "{text}");
    }
}

#[test]
fn a_name_that_is_no_participants_short_form_raises_no_proposal() {
    // "Dana" does not begin "Daniela", and a participant's whole name is no
    // short form of anyone.
    for (text, short, full) in [
        ("Thanks, Dana!", "Dana", "Daniela"),
        ("Thanks, Velk!", "Velk", "Daniela"),
    ] {
        let (dir, db, _) = fixture();
        let vocabulary = vocabulary(&db);
        let turns = [prepared(
            &db,
            &vocabulary,
            1,
            text,
            Some(chat(text, "Velk", Some(AgentKind::Person), &[full, "Velk"])),
            vec![named(&vocabulary, text, short, "person")],
        )];
        assert_eq!(settle_batch(&db, &vocabulary, &turns), [None], "{text}");
        assert!(reference_proposals(&db).is_empty(), "{text}");
        drop(dir);
    }
}

#[test]
fn approving_a_short_form_proposal_merges_the_short_form_into_the_participant() {
    use crate::entity::merge::{merge_entity, MergeActor};
    use crate::entity::review::{proposal_get, update_proposal_status};
    use crate::tables::merge_review_queue::proposal_status;
    for (text, short, full) in [
        ("Thanks, Dan!", "Dan", "Daniela"),
        ("健太、ありがとう!", "健太", "健太郎"),
    ] {
        let (_dir, db, short_id, full_id) = short_form_beside_participant(text, short, full);
        let [(source, candidate, proposal)] = reference_proposals(&db)[..] else {
            panic!("{text}: one proposal");
        };
        // An operator's approval merges the proposal's source into its
        // candidate and stamps the proposal approved, in one transaction.
        let txn = db.statement_write_txn().unwrap();
        merge_entity(
            &txn,
            candidate,
            source,
            1.0,
            "approved".into(),
            MergeActor::System,
            crate::entity::merge::MergeAuthority::Reviewer,
            0,
            AT + 1,
        )
        .unwrap();
        update_proposal_status(
            &txn,
            scope(),
            proposal,
            proposal_status::APPROVED,
            1.0,
            AT + 1,
        )
        .unwrap();
        txn.commit().unwrap();
        let read = db.read_txn().unwrap();
        let merged = crate::entity::ops::entity_identity_get(&read, short_id)
            .unwrap()
            .unwrap();
        assert_eq!(merged.merged_into(), Some(full_id), "{text}");
        assert_eq!(
            proposal_get(&read, scope(), proposal)
                .unwrap()
                .unwrap()
                .status,
            proposal_status::APPROVED,
            "{text}"
        );
        assert!(reference_proposals(&db).is_empty(), "{text}");
    }
}
