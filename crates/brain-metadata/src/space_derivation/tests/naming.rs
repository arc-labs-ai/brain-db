//! A memory naming one referent several ways publishes one entity under the
//! canonical name grounding gave every spelling, with the kind grounding
//! chose; a fact naming that referent states the name as a value, never a
//! statement from the entity to itself.

use super::liveness::vocabulary;
use super::*;
use crate::entity::ops::entity_get;
use crate::statement::statement_get;
use brain_core::nodes::assertion_derivation::{
    AssertionCandidate, AssertionCandidateParts, CandidateEntity, CandidateEntityRef,
    CandidateOutcome, CandidatePredicate, CandidateRole, CandidateSlot, CitationRef, ComposeLimits,
    ComposedAssertions, ComposedCandidate, DerivationAttemptContext, DerivationGeneration,
    DerivationKey, DetectedSpans, DetectionLabelId, NamedMention,
};
use brain_core::nodes::statement::{StatementObject, StatementValue};
use brain_core::nodes::Entity;
use brain_core::nodes::{
    AssertionKind, AssertionPredicate, Modality, Polarity, PredicateResolution, PropertyValues,
    Recurrence, StateProperty, StructuralSlot,
};
use brain_core::time::Span;
use std::sync::Arc;

use crate::assertion_ports::AdmissionInput;
use crate::schema::declared::ActiveVocabulary;
use crate::tables::memory_payload::put_text;

/// One memory naming a referent: the naming fact's subject and object
/// quotes, a later quote of the same referent, the canonical name grounding
/// gave every spelling, and the referent label of its kind.
struct Named {
    text: &'static str,
    naming: &'static str,
    subject: &'static str,
    object: &'static str,
    later: &'static str,
    canonical: &'static str,
    kind: &'static str,
}

const MEMORIES: [Named; 3] = [
    Named {
        text: "Leah's bakery in Denver is called Rise and Crumb; the bakery opens at 7.",
        naming: "is called",
        subject: "Leah's bakery in Denver",
        object: "Rise and Crumb",
        later: "the bakery",
        canonical: "Rise and Crumb",
        kind: "organization",
    },
    Named {
        text: "The probe in bay 4 is tagged Sensor T-12; the probe reads 37.5 C.",
        naming: "is tagged",
        subject: "The probe in bay 4",
        object: "Sensor T-12",
        later: "the probe",
        canonical: "T-12",
        kind: "thing",
    },
    Named {
        text: "The new attending is Dr. Imani; the attending reviewed the scan.",
        naming: "is",
        subject: "The new attending",
        object: "Dr. Imani",
        later: "the attending",
        canonical: "Imani",
        kind: "person",
    },
];

fn span(text: &str, quote: &str) -> Span {
    let start = text.find(quote).unwrap();
    Span::new(
        start.try_into().unwrap(),
        (start + quote.len()).try_into().unwrap(),
    )
    .unwrap()
}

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

/// A slot holding the referent grounding named `canonical`, cited at `quote`.
fn named(text: &str, quote: &str, canonical: &str, label: DetectionLabelId) -> CandidateSlot {
    let mut entity = CandidateEntity::new(
        CandidateEntityRef::Named(NamedMention {
            span: span(text, quote),
            label: Some(label),
        }),
        None,
        false,
    );
    entity.record_resolved_name(canonical).unwrap();
    CandidateSlot::Entity(entity)
}

fn candidate(
    vocabulary: &ActiveVocabulary,
    id: u32,
    memory: &Named,
    surface: &str,
    roles: Vec<CandidateRole>,
    property: Option<StateProperty>,
) -> ComposedCandidate {
    let text = memory.text;
    let assertion = AssertionCandidate::new(AssertionCandidateParts {
        id,
        text: text.into(),
        span: CitationRef::Text(Span::new(0, text.len().try_into().unwrap()).unwrap()),
        predicate: Some(CandidatePredicate {
            sense: AssertionPredicate::new(
                surface.into(),
                "fixture predicate".into(),
                Some(surface.into()),
                Some(span(text, surface)),
                "en".into(),
                PredicateResolution::Open,
                text,
            )
            .unwrap(),
            citation: Some(CitationRef::Text(span(text, surface))),
        }),
        kind: AssertionKind::State,
        roles,
        circumstances: Vec::new(),
        polarity: Polarity::Positive,
        modality: Modality::Actual,
        recurrence: Recurrence::Single,
        property,
        attribution: Vec::new(),
        links: Vec::new(),
        nested: false,
        schema_generation: vocabulary.schema().schema_generation_id(),
    })
    .unwrap();
    ComposedCandidate {
        ordinal: id,
        outcome: CandidateOutcome::Decoded(assertion),
    }
}

/// Publishes `memory` as grounding hands it to admission: the naming fact
/// and a later fact about the same referent, every slot of the referent
/// carrying its canonical name and kind.
fn publish(
    db: &crate::MetadataDb,
    vocabulary: &Arc<ActiveVocabulary>,
    memory: &Named,
) -> SpaceDerivationApplied {
    let text = memory.text;
    let kind = label(vocabulary, memory.kind);
    let slot = |slot, quote| CandidateRole::Slot {
        slot,
        value: named(text, quote, memory.canonical, kind),
    };
    let candidates = vec![
        candidate(
            vocabulary,
            1,
            memory,
            memory.naming,
            vec![
                slot(StructuralSlot::Subject, memory.subject),
                slot(StructuralSlot::Object, memory.object),
            ],
            Some(StateProperty::new("name", PropertyValues::One).unwrap()),
        ),
        candidate(
            vocabulary,
            2,
            memory,
            memory.later,
            vec![slot(StructuralSlot::Subject, memory.later)],
            None,
        ),
    ];
    let txn = db.statement_write_txn().unwrap();
    let id = memory_id();
    put_text(&txn, Some(&keys()), scope(), id, text.as_bytes()).unwrap();
    let row = txn
        .open_table(MEMORIES_TABLE)
        .unwrap()
        .get(id.to_be_bytes())
        .unwrap()
        .unwrap()
        .value();
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(id.to_be_bytes(), row.with_encoded_at_lsn(1))
        .unwrap();
    let attempt = DerivationAttemptContext::new(
        DerivationKey::new(id, DerivationGeneration::new(1).unwrap()).unwrap(),
        1,
        None,
        brain_core::nodes::IngestedAt::from_commit_clock(0),
        Arc::clone(vocabulary.schema()),
    )
    .unwrap();
    let findings = DetectedSpans::new(Vec::new(), vocabulary.detection_labels(), text, 0).unwrap();
    let compose = ComposedAssertions::new(
        candidates,
        ComposeLimits {
            max_candidates: 4,
            max_roles: 8,
        },
    )
    .unwrap();
    let input =
        AdmissionInput::new(identity(), scope(), &attempt, text, &findings, &compose).unwrap();
    let prepared = prepare_assertion_set(&txn, &keys(), vocabulary, input).unwrap();
    let derivation = {
        let settlement = DerivationSettlement::Assertions(prepared);
        SpaceDerivation::new(
            identity(),
            NAMESPACE,
            DerivationOrigin::Extraction { memory_id: id },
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
    .unwrap();
    commit_space_derivation(txn, &derivation, &keys(), Lsn(10)).unwrap()
}

fn memory_id() -> MemoryId {
    memory(1)
}

#[test]
fn a_named_referent_is_one_entity_with_its_proper_name_and_kind_in_each_domain() {
    for named in &MEMORIES {
        let (_dir, db, _) = fixture();
        let vocabulary = vocabulary(&db);
        let applied = publish(&db, &vocabulary, named);

        let read = db.read_txn().unwrap();
        let mut ids = applied.entities().to_vec();
        ids.sort_unstable();
        ids.dedup();
        let entities: Vec<Entity> = ids
            .into_iter()
            .map(|id| entity_get(&read, &keys(), id).unwrap().unwrap())
            .collect();
        let [entity] = entities.as_slice() else {
            panic!("{}: one entity per referent: {entities:?}", named.text);
        };
        assert_eq!(
            entity.canonical_name.as_deref(),
            Some(named.canonical),
            "{}",
            named.text
        );
        assert_eq!(
            entity.kind.as_ref().map(EntityKind::as_str),
            Some(named.kind),
            "{}",
            named.text
        );
        // The descriptions that referred to the referent mention it under
        // its name and never become its spellings.
        for description in [named.subject, named.later] {
            assert!(
                entity.canonical_name.as_deref() != Some(description)
                    && !entity.aliases.iter().any(|alias| alias == description),
                "{}: {description} referred to the entity but became its spelling: {:?}",
                named.text,
                entity.aliases
            );
        }

        let statements: Vec<Statement> = applied
            .into_documents()
            .into_iter()
            .map(|document| statement_get(&read, document.id).unwrap().unwrap())
            .collect();
        let naming: Vec<_> = statements
            .iter()
            .filter(|statement| statement.subject == SubjectRef::Entity(entity.id))
            .map(|statement| &statement.object)
            .collect();
        assert!(
            naming.contains(&&StatementObject::Value(StatementValue::Text(
                named.object.into()
            ))),
            "{}: the naming fact states the name as a value: {naming:?}",
            named.text
        );
        assert!(
            !naming.contains(&&StatementObject::Entity(entity.id)),
            "{}: no statement points the entity at itself: {naming:?}",
            named.text
        );
    }
}
