//! Members of one derivation batch resolve names against the rows of the
//! members before them: a name the batch proposes twice names one entity,
//! whatever kind each member declares or extracts for it, and no member is
//! refused for a name another member of the batch created.

use super::liveness::vocabulary;
use super::*;
use crate::entity::ops::entity_get;
use crate::recovery::memory::seal_encode_source_context;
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
    ) -> Result<SpaceDerivation, SpaceDerivationError> {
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
        Ok({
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
        .unwrap())
    }
}

/// Prepares and checks `turns` as one batch, then commits the accepted
/// members; returns each turn's refusal, if any.
fn settle_batch(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    turns: &[Turn],
) -> Vec<Option<String>> {
    let checked = prepare_space_derivations_restarting(
        || Ok::<_, SpaceDerivationError>(db.statement_write_txn().unwrap()),
        turns.len(),
        |txn, index| Ok(turns[index].derive(txn, vocabulary)),
        &keys(),
    )
    .unwrap();
    let (accepted, refused) = checked.into_parts();
    let members: Vec<SpaceDerivation> = accepted.into_iter().map(|(_, member)| member).collect();
    if !members.is_empty() {
        commit_space_derivations(
            db.statement_write_txn().unwrap(),
            &members[..],
            &keys(),
            Lsn(9),
        )
        .unwrap();
    }
    let mut outcome = vec![None; turns.len()];
    for (index, error) in refused {
        outcome[index] = Some(error.to_string());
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
                "Joanna",
                Some(AgentKind::Person),
                &["Joanna", "Nate"],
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
                "Nate",
                Some(AgentKind::Person),
                &["Joanna", "Nate"],
            )),
            vec![named(&vocabulary, second, "Paris", "place")],
        ),
    ];
    assert_eq!(settle_batch(&db, &vocabulary, &turns), [None, None]);
    let joanna = named_entities(&db, "Joanna");
    assert_eq!(joanna.len(), 1, "{joanna:?}");
    assert_eq!(joanna[0].1.as_deref(), Some("person"));
    assert_eq!(named_entities(&db, "Nate").len(), 1);
    assert_eq!(named_entities(&db, "Paris").len(), 1);
}

#[test]
fn a_name_one_member_extracts_as_a_person_and_the_next_declares_untyped_is_one_entity() {
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let first = "Joanna adopted a puppy.";
    let second = "The park was busy.";
    let turns = [
        prepared(
            &db,
            &vocabulary,
            1,
            first,
            Some(chat(first, "Nate", Some(AgentKind::Person), &["Nate"])),
            vec![named(&vocabulary, first, "Joanna", "person")],
        ),
        prepared(
            &db,
            &vocabulary,
            2,
            second,
            Some(chat(second, "Nate", None, &["Joanna", "Nate"])),
            vec![named(&vocabulary, second, "park", "place")],
        ),
    ];
    assert_eq!(settle_batch(&db, &vocabulary, &turns), [None, None]);
    let joanna = named_entities(&db, "Joanna");
    assert_eq!(joanna.len(), 1, "{joanna:?}");
    assert_eq!(joanna[0].1.as_deref(), Some("person"));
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
            Some(chat(first, "Nate", Some(AgentKind::Person), &["Nate"])),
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
                &["Jordan", "Nate"],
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
    let second = "Joanna adopted a puppy.";
    let turns = [
        prepared(
            &db,
            &vocabulary,
            1,
            first,
            Some(chat(
                first,
                "Nate",
                Some(AgentKind::Person),
                &["Joanna", "Nate"],
            )),
            vec![named(&vocabulary, first, "park", "place")],
        ),
        prepared(
            &db,
            &vocabulary,
            2,
            second,
            Some(chat(second, "Nate", Some(AgentKind::Person), &["Nate"])),
            vec![named(&vocabulary, second, "Joanna", "person")],
        ),
    ];
    assert_eq!(settle_batch(&db, &vocabulary, &turns), [None, None]);
    let joanna = named_entities(&db, "Joanna");
    // An entity created without a kind takes the first kind evidence gives
    // it, in the same batch or later.
    assert_eq!(joanna, [(joanna[0].0, Some("person".to_owned()))]);
}

#[test]
fn one_memory_declaring_a_participant_its_fact_names_as_a_person_registers_one_entity() {
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Joanna adopted a puppy.";
    let turns = [prepared(
        &db,
        &vocabulary,
        1,
        text,
        Some(chat(
            text,
            "Nate",
            Some(AgentKind::Person),
            &["Joanna", "Nate"],
        )),
        vec![named(&vocabulary, text, "Joanna", "person")],
    )];
    assert_eq!(settle_batch(&db, &vocabulary, &turns), [None]);
    let joanna = named_entities(&db, "Joanna");
    assert_eq!(joanna.len(), 1, "{joanna:?}");
    assert_eq!(joanna[0].1.as_deref(), Some("person"));
}
