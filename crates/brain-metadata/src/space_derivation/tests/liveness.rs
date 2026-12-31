use super::*;
use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnosticKind, AdmissionDisposition, AssertionCandidate, AssertionCandidateParts,
    AssertionSetRows, CandidateCitation, CandidateEntity, CandidateEntityRef, CandidateOutcome,
    CandidatePredicate, CandidateRole, CandidateSlot, CitationRef, ComposeLimits,
    ComposedAssertions, ComposedCandidate, DerivationAttemptContext, DerivationGeneration,
    DerivationKey, DetectedMatch, DetectedSpans, NounPhraseArguments, ProposedTime,
    ProposedTimeUse, StageState,
};
use brain_core::nodes::{
    AssertionKind, AssertionPredicate, AssertionTime, Modality, Polarity, PredicateResolution,
    Recurrence, StateProperty, StructuralSlot, Zone,
};
use brain_core::time::{Span, TimePrecision, ZoneOffset};
use brain_protocol::schema::{parse_schema, validator::validate_composed, SchemaItem};
use std::{collections::BTreeMap, sync::Arc};

use crate::assertion_ports::AdmissionInput;
use crate::entity::merge::{merge_entity, MergeActor};
use crate::entity::ops::{entity_identity_get, entity_tombstone};
use crate::entity::types::entity_type_lookup_rtxn;
use crate::relation::types::relation_type_lookup_by_qname;
use crate::schema::apply::apply_schema_definitions;
use crate::schema::declared::{ActiveVocabulary, DeclaredSchemaIds, PredicateMatch};
use crate::schema::predicate::predicate_lookup_by_qname;
use crate::space_schema::{ActiveSchemaSnapshot, SchemaSnapshotLimits, SpaceSchemaDecls};
use crate::system_schema::system_declarations;
use crate::tables::memory_payload::put_text;
use crate::tables::namespace::{NamespaceDefinition, NAMESPACES_TABLE, NAMESPACE_BY_NAME_TABLE};
use crate::tables::statement::statement_from_metadata;

const OVERLAY: &str = r#"
namespace acme

define entity_type Person {}
define entity_type Organization {}
define entity_type Concept {}

define label_group employment_entities {
    kind: Entity
    labels: [individual: "individual" -> acme:Person, employer: "employer" -> acme:Organization]
}

define relation_type employed_by {
    from: acme:Person
    to: acme:Organization
    cardinality: many-to-many
}
define predicate works_at {
    kind: Relation
    subject: Entity<acme:Person>
    object: Entity<acme:Organization>
    relation: { relation_type: employed_by from_role: subject to_role: object }
    fact_types: [Relationship]
}
define predicate employs {
    kind: Fact
    subject: Entity<acme:Organization>
    object: Entity<acme:Person>
}
define predicate mentions {
    kind: Fact
    subject: Entity<acme:Organization>
    object: Value<text>
}
define predicate home_city {
    kind: Attribute
    subject: Entity<acme:Person>
    object: Value<text>
    fact_types: [State]
}
define predicate likes {
    kind: Fact
    subject: Entity<acme:Person>
    object: Value<text>
}
define predicate attended {
    kind: Event
    subject: Entity<acme:Person>
    object: Value<text>
}
"#;

pub fn vocabulary(db: &crate::MetadataDb) -> Arc<ActiveVocabulary> {
    let system = system_declarations().unwrap();
    let overlay = parse_schema(OVERLAY).unwrap();
    let limits = SchemaSnapshotLimits::EMBEDDED;
    let decls = SpaceSchemaDecls::from_schema(
        validate_composed(&overlay, system.schema().as_schema()).unwrap(),
    )
    .unwrap();
    let overlay = decls.to_schema(&overlay.namespace).unwrap();
    let snapshot = ActiveSchemaSnapshot::compose(
        identity(),
        1,
        Arc::clone(system.baseline()),
        Some(&overlay),
        limits,
    )
    .unwrap();
    let txn = db.write_txn().unwrap();
    let namespace = NamespaceDefinition::new(NAMESPACE, overlay.namespace.clone(), AT);
    txn.open_table(NAMESPACES_TABLE)
        .unwrap()
        .insert(NAMESPACE.raw(), &namespace)
        .unwrap();
    txn.open_table(NAMESPACE_BY_NAME_TABLE)
        .unwrap()
        .insert(namespace.name.as_str(), NAMESPACE.raw())
        .unwrap();
    apply_schema_definitions(
        &txn,
        &validate_composed(&overlay, system.schema().as_schema()).unwrap(),
        scope().space_id_bytes,
        1,
        AT,
    )
    .unwrap();
    txn.open_table(crate::MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)
        .unwrap()
        .insert(
            (),
            (
                snapshot.effective_epoch(),
                *snapshot.generation_id().as_bytes(),
            ),
        )
        .unwrap();
    txn.commit().unwrap();

    let txn = db.read_txn().unwrap();
    let mut entities = BTreeMap::new();
    let mut predicates = BTreeMap::new();
    let mut relations = BTreeMap::new();
    for item in snapshot.declarations() {
        match item {
            SchemaItem::EntityType(decl) => {
                let (_, local) = decl.name.split_once(':').unwrap();
                let id = entity_type_lookup_rtxn(
                    &txn,
                    TypeScope::space(scope().namespace_id, scope().space_id_bytes),
                    local,
                )
                .unwrap()
                .unwrap()
                .id();
                entities.insert(decl.name.clone(), id);
            }
            SchemaItem::Predicate(decl) => {
                let (namespace, local) = decl.name.split_once(':').unwrap();
                let decl_scope = DeclScope::space(namespace, scope().space_id_bytes);
                let id = predicate_lookup_by_qname(&txn, decl_scope, local)
                    .unwrap()
                    .unwrap()
                    .id;
                predicates.insert(decl.name.clone(), id);
            }
            SchemaItem::RelationType(decl) => {
                let (namespace, local) = decl.name.split_once(':').unwrap();
                let decl_scope = DeclScope::space(namespace, scope().space_id_bytes);
                let id = relation_type_lookup_by_qname(&txn, decl_scope, local)
                    .unwrap()
                    .unwrap()
                    .id;
                relations.insert(decl.name.clone(), id);
            }
            _ => {}
        }
    }
    snapshot
        .compile_vocabulary(
            &DeclaredSchemaIds::new(entities, predicates, relations),
            limits.view,
        )
        .unwrap()
}

pub fn citation(text: &str, quote: &str) -> Span {
    let start = text.find(quote).unwrap();
    Span::new(
        start.try_into().unwrap(),
        (start + quote.len()).try_into().unwrap(),
    )
    .unwrap()
}

pub struct FixtureExtraction<'a> {
    vocabulary: &'a ActiveVocabulary,
    text: &'a str,
    findings: DetectedSpans,
    candidates: Vec<ComposedCandidate>,
    resolved_subject: Option<&'a str>,
    ingested_at: u64,
    source: Option<brain_core::nodes::SourceContext>,
    symmetric: bool,
    modality: Modality,
    polarity: Polarity,
    recurrence: Recurrence,
    window: u32,
    window_facts: u32,
    limits: ComposeLimits,
}

impl<'a> FixtureExtraction<'a> {
    pub fn new(vocabulary: &'a ActiveVocabulary, text: &'a str, names: &[(&str, &str)]) -> Self {
        let labels = vocabulary.detection_labels();
        let matches = names
            .iter()
            .map(|&(name, key)| DetectedMatch {
                label: labels
                    .groups()
                    .iter()
                    .flat_map(|group| &group.labels)
                    .find(|label| &*label.key == key)
                    .unwrap()
                    .id,
                span: citation(text, name),
                score: 0.9,
            })
            .collect();
        Self {
            vocabulary,
            text,
            findings: DetectedSpans::new(matches, labels, text, names.len()).unwrap(),
            candidates: Vec::new(),
            ingested_at: 0,
            source: None,
            resolved_subject: None,
            symmetric: false,
            modality: Modality::Actual,
            polarity: Polarity::Positive,
            recurrence: Recurrence::Single,
            window: 0,
            window_facts: 0,
            limits: ComposeLimits {
                max_candidates: 4,
                max_roles: 24,
            },
        }
    }

    pub fn with_source(mut self, source: brain_core::nodes::SourceContext) -> Self {
        self.source = Some(source);
        self
    }

    /// Every candidate pushed from now on is a fact of compose window
    /// `window` (the whole-memory follow-up is the window after the last),
    /// numbered as the merged composition numbers it.
    pub fn in_compose_window(&mut self, window: u32) {
        if window != self.window {
            self.window = window;
            self.window_facts = 0;
        }
    }

    /// Records the last pushed candidate as a noun-phrase internal fact over
    /// `arguments`, each quote with whether compose evidence named it.
    pub fn as_noun_phrase(&mut self, arguments: &[(&str, bool)]) {
        let arguments = NounPhraseArguments::new(
            arguments
                .iter()
                .map(|&(quote, named)| (citation(self.text, quote), named)),
        );
        let Some(ComposedCandidate {
            outcome: CandidateOutcome::Decoded(candidate),
            ..
        }) = self.candidates.last_mut()
        else {
            panic!("a noun phrase records a decoded candidate");
        };
        candidate.associate_noun_phrase(arguments);
    }

    /// Labels the words `quote` cites in the last pushed candidate with the
    /// composer's reference `label`: a description declares one particular
    /// individual, any other label a known one.
    pub fn labelled(&mut self, quote: &str, label: brain_core::nodes::ReferenceLabel) {
        let identity = if label == brain_core::nodes::ReferenceLabel::Described {
            brain_core::nodes::RoleIdentity::Particular
        } else {
            brain_core::nodes::RoleIdentity::Known
        };
        self.labelled_as(quote, label, identity);
    }

    /// Labels the words `quote` cites in the last pushed candidate with the
    /// composer's reference `label` and the `identity` it declares.
    pub fn labelled_as(
        &mut self,
        quote: &str,
        label: brain_core::nodes::ReferenceLabel,
        identity: brain_core::nodes::RoleIdentity,
    ) {
        let span = citation(self.text, quote);
        let Some(ComposedCandidate {
            outcome: CandidateOutcome::Decoded(candidate),
            ..
        }) = self.candidates.last_mut()
        else {
            panic!("a reference labels a decoded candidate");
        };
        candidate
            .label_reference(
                brain_core::nodes::assertion_derivation::CandidateReference {
                    span: Some(span),
                    label,
                    agent: None,
                    identity,
                },
            )
            .unwrap();
    }

    /// States on the last pushed candidate that the words `words` cites name
    /// the referent of the filler `target`, by the role at `role` of the
    /// fact.
    pub fn same_as(
        &mut self,
        words: &str,
        target: brain_core::nodes::assertion_derivation::IdentityTarget,
        role: u16,
    ) {
        let words = citation(self.text, words);
        let fact = self.candidates.len() - 1;
        let Some(ComposedCandidate {
            outcome: CandidateOutcome::Decoded(candidate),
            ..
        }) = self.candidates.last_mut()
        else {
            panic!("an identity claim belongs to a decoded candidate");
        };
        let path = format!("facts[{fact}].roles[{role}].same_as")
            .parse()
            .unwrap();
        candidate
            .state_identity(brain_core::nodes::assertion_derivation::CandidateIdentity {
                words,
                target,
                path,
            })
            .unwrap();
    }

    /// Records on the last pushed candidate that its role in `slot` was kept
    /// open as `referent`, as composition records a role it could not place.
    /// Composes up to `max_candidates` facts holding `max_roles` roles in
    /// all.
    pub fn compose_limits(&mut self, max_candidates: usize, max_roles: usize) {
        self.limits = ComposeLimits {
            max_candidates,
            max_roles,
        };
    }

    pub fn opened_role(
        &mut self,
        slot: StructuralSlot,
        referent: &brain_core::nodes::assertion_derivation::OpenReferent,
    ) {
        use brain_core::nodes::assertion_derivation::{
            FactField, FactFieldPath, FactPathSegment, PlacementFailure, RoleOpening,
        };
        let fact = u32::try_from(self.candidates.len() - 1).unwrap();
        let Some(ComposedCandidate {
            outcome: CandidateOutcome::Decoded(candidate),
            ..
        }) = self.candidates.last_mut()
        else {
            panic!("an opening is recorded on a decoded candidate");
        };
        let path = FactFieldPath::new(fact, &[FactPathSegment::Field(FactField::Quote)]).unwrap();
        candidate
            .record_opening(RoleOpening::of(
                path,
                slot,
                referent,
                PlacementFailure::NoIdentity,
            ))
            .unwrap();
    }

    /// Marks the referent quoted at `holder_quote` in the last pushed
    /// candidate as the holder of the filler quoted at `filler`, naming it
    /// `holder_name` with the referent label `holder_kind`.
    pub fn held_by(
        &mut self,
        filler: &str,
        holder_quote: &str,
        holder_name: &str,
        holder_kind: &str,
    ) {
        let mut holder =
            CandidateEntity::named(citation(self.text, holder_quote), holder_name, None).unwrap();
        if let CandidateEntityRef::Named(mention) = &mut holder.reference {
            mention.label = self
                .vocabulary
                .detection_labels()
                .groups()
                .iter()
                .flat_map(|group| &group.labels)
                .find(|label| label.key.rsplit(':').next() == Some(holder_kind))
                .map(|label| label.id);
        }
        let holder = brain_core::nodes::assertion_derivation::CandidateHolder::new(
            citation(self.text, filler),
            citation(self.text, holder_quote),
            holder,
        )
        .unwrap();
        let Some(ComposedCandidate {
            outcome: CandidateOutcome::Decoded(candidate),
            ..
        }) = self.candidates.last_mut()
        else {
            panic!("a holder marks a decoded candidate");
        };
        candidate.hold(holder).unwrap();
    }

    /// Marks `holder`, its words quoted at `holder_quote`, as the holder of
    /// the filler quoted at `filler` in the last pushed candidate.
    pub fn held_by_entity(&mut self, filler: &str, holder_quote: &str, holder: CandidateEntity) {
        let holder = brain_core::nodes::assertion_derivation::CandidateHolder::new(
            citation(self.text, filler),
            citation(self.text, holder_quote),
            holder,
        )
        .unwrap();
        let Some(ComposedCandidate {
            outcome: CandidateOutcome::Decoded(candidate),
            ..
        }) = self.candidates.last_mut()
        else {
            panic!("a holder marks a decoded candidate");
        };
        candidate.hold(holder).unwrap();
    }

    /// Every candidate pushed from now on states its fact with `polarity`.
    pub fn with_polarity(&mut self, polarity: Polarity) {
        self.polarity = polarity;
    }

    /// Every candidate pushed from now on states its fact with `modality`.
    pub fn with_modality(mut self, modality: Modality) -> Self {
        self.modality = modality;
        self
    }

    /// Every candidate pushed from now on states a fact that repeats.
    pub fn recurring(mut self) -> Self {
        self.recurrence = Recurrence::Recurring;
        self
    }

    /// Every candidate pushed from now on reads its predicate as holding the
    /// same with its participants swapped.
    pub fn symmetric_senses(mut self) -> Self {
        self.symmetric = true;
        self
    }

    /// The detector finding at `name`'s first occurrence, cited by a role the
    /// composer gave the finding's own kind.
    pub fn finding(&self, name: &str) -> CandidateSlot {
        let finding = self.finding_at(name);
        CandidateSlot::Entity(CandidateEntity::new(
            CandidateEntityRef::Finding(finding.id),
            self.composed_kind(finding),
            false,
        ))
    }

    /// The detector finding at `name`'s first occurrence, cited by a role the
    /// composer gave no kind: only the detector labels it.
    pub fn detected_only(&self, name: &str) -> CandidateSlot {
        CandidateSlot::Entity(CandidateEntity::new(
            CandidateEntityRef::Finding(self.finding_at(name).id),
            None,
            false,
        ))
    }

    fn finding_at(&self, name: &str) -> &brain_core::nodes::assertion_derivation::DetectedSpan {
        let span = citation(self.text, name);
        self.findings
            .as_slice()
            .iter()
            .find(|finding| finding.span == span)
            .unwrap()
    }

    /// The kind a composer agreeing with the detector proposes for
    /// `finding`: the type its label names.
    fn composed_kind(
        &self,
        finding: &brain_core::nodes::assertion_derivation::DetectedSpan,
    ) -> Option<brain_core::nodes::AssertionEntityType> {
        let label = self.vocabulary.detection_labels().get(finding.label)?;
        brain_core::nodes::AssertionEntityType::new(
            label.key.clone(),
            label.prompt.clone(),
            label.entity_type.map_or(
                brain_core::nodes::EntityTypeResolution::Open,
                brain_core::nodes::EntityTypeResolution::Declared,
            ),
        )
        .ok()
    }

    pub fn with_resolved_subject(mut self, name: &'a str) -> Self {
        self.resolved_subject = Some(name);
        self
    }

    pub fn candidate(&mut self, kind: AssertionKind, surface: &str, values: &[&str]) {
        self.candidate_with_timestamp(kind, surface, values, None);
    }

    pub fn candidate_with_timestamp(
        &mut self,
        kind: AssertionKind,
        surface: &str,
        values: &[&str],
        timestamp: Option<&str>,
    ) {
        self.candidate_with(kind, surface, values, timestamp, None);
    }

    /// An open candidate stating the value its subject holds for `property`.
    /// Records the memory as accepted at `unix_nanos`, the reference its
    /// relative and unstated times resolve against when it has no said-at.
    pub fn ingested_at(&mut self, unix_nanos: u64) {
        self.ingested_at = unix_nanos;
    }

    pub fn stated_value(
        &mut self,
        surface: &str,
        values: &[&str],
        timestamp: Option<&str>,
        property: StateProperty,
    ) {
        self.candidate_with(
            AssertionKind::State,
            surface,
            values,
            timestamp,
            Some(property),
        );
    }

    fn candidate_with(
        &mut self,
        kind: AssertionKind,
        surface: &str,
        values: &[&str],
        timestamp: Option<&str>,
        property: Option<StateProperty>,
    ) {
        let roles = [StructuralSlot::Subject, StructuralSlot::Object]
            .into_iter()
            .zip(values)
            .map(|(slot, quote)| self.slot_role(slot, quote))
            .collect();
        let circumstances = timestamp
            .into_iter()
            .map(|timestamp| {
                let span = citation(self.text, timestamp);
                let time = AssertionTime::new(
                    Some(timestamp.into()),
                    Some(span),
                    Some(timestamp.into()),
                    TimePrecision::Second,
                    Zone::Offset(ZoneOffset::UTC),
                    false,
                    None,
                )
                .unwrap();
                CandidateRole::Slot {
                    slot: StructuralSlot::Time,
                    value: CandidateSlot::Time(Box::new(
                        ProposedTime::new(
                            time,
                            ProposedTimeUse::Standalone,
                            Some(CitationRef::Text(span)),
                        )
                        .unwrap(),
                    )),
                }
            })
            .collect();
        self.push(kind, surface, roles, circumstances, property);
    }

    /// A candidate whose time cites `quote`, read as the calendar `value` at
    /// `precision` with no zone fixing its offset, approximate when the
    /// source says so.
    pub fn dated(
        &mut self,
        (kind, surface, values): (AssertionKind, &str, &[&str]),
        (quote, value, precision): (&str, &str, TimePrecision),
        approximate: bool,
    ) {
        let roles = [StructuralSlot::Subject, StructuralSlot::Object]
            .into_iter()
            .zip(values)
            .map(|(slot, filler)| self.slot_role(slot, filler))
            .collect();
        let span = citation(self.text, quote);
        let time = AssertionTime::new(
            Some(quote.into()),
            Some(span),
            Some(value.into()),
            precision,
            Zone::Floating,
            approximate,
            None,
        )
        .unwrap();
        let circumstances = vec![CandidateRole::Slot {
            slot: StructuralSlot::Time,
            value: CandidateSlot::Time(Box::new(
                ProposedTime::new(
                    time,
                    ProposedTimeUse::Standalone,
                    Some(CitationRef::Text(span)),
                )
                .unwrap(),
            )),
        }];
        self.push(kind, surface, roles, circumstances, None);
    }

    /// The role filling `slot` with `quote`: the finding that spells it, else
    /// a literal cited by it.
    pub fn slot_role(&self, slot: StructuralSlot, quote: &str) -> CandidateRole {
        let span = citation(self.text, quote);
        let value = self
            .findings
            .as_slice()
            .iter()
            .find(|finding| finding.span == span)
            .map_or_else(
                || CandidateSlot::Literal {
                    citation: CandidateCitation::Quote(CitationRef::Text(span)),
                    text: quote.into(),
                },
                |finding| {
                    let mut entity = CandidateEntity::new(
                        CandidateEntityRef::Finding(finding.id),
                        self.composed_kind(finding),
                        false,
                    );
                    if let (StructuralSlot::Subject, Some(name)) = (slot, self.resolved_subject) {
                        entity.record_resolved_name(name).unwrap();
                    }
                    CandidateSlot::Entity(entity)
                },
            );
        CandidateRole::Slot { slot, value }
    }

    /// An open or declared candidate over the whole text, its predicate cited
    /// at `surface`, with the given fillers.
    pub fn push(
        &mut self,
        kind: AssertionKind,
        surface: &str,
        roles: Vec<CandidateRole>,
        circumstances: Vec<CandidateRole>,
        property: Option<StateProperty>,
    ) {
        let span = citation(self.text, surface);
        let resolution = match self.vocabulary.resolve_predicate(surface) {
            PredicateMatch::Declared { definition, .. } => {
                PredicateResolution::Declared(definition.id)
            }
            PredicateMatch::Unresolved => PredicateResolution::Open,
        };
        let predicate = CandidatePredicate {
            sense: AssertionPredicate::new(
                surface.into(),
                "fixture predicate".into(),
                Some(surface.into()),
                Some(span),
                "en".into(),
                resolution,
                self.text,
            )
            .unwrap()
            .with_symmetric(self.symmetric),
            citation: Some(CitationRef::Text(span)),
        };
        self.push_predicate(
            kind,
            predicate,
            roles,
            circumstances,
            property,
            (self.polarity, Vec::new()),
        );
    }

    /// An open candidate with its polarity and its links to earlier or later
    /// candidates of the memory (by 1-based ordinal).
    pub fn push_stated(
        &mut self,
        surface: &str,
        roles: Vec<CandidateRole>,
        polarity: Polarity,
        links: Vec<brain_core::nodes::assertion_derivation::CandidateLink>,
    ) {
        let span = citation(self.text, surface);
        let predicate = CandidatePredicate {
            sense: AssertionPredicate::new(
                surface.into(),
                "fixture predicate".into(),
                Some(surface.into()),
                Some(span),
                "en".into(),
                PredicateResolution::Open,
                self.text,
            )
            .unwrap(),
            citation: Some(CitationRef::Text(span)),
        };
        self.push_predicate(
            AssertionKind::Event,
            predicate,
            roles,
            Vec::new(),
            None,
            (polarity, links),
        );
    }

    /// A noun-phrase association between `roles` over the whole text.
    pub fn push_association(&mut self, roles: Vec<CandidateRole>) {
        let predicate = CandidatePredicate {
            sense: AssertionPredicate::association(),
            citation: None,
        };
        self.push_predicate(
            AssertionKind::State,
            predicate,
            roles,
            Vec::new(),
            None,
            (self.polarity, Vec::new()),
        );
    }

    fn push_predicate(
        &mut self,
        kind: AssertionKind,
        predicate: CandidatePredicate,
        roles: Vec<CandidateRole>,
        circumstances: Vec<CandidateRole>,
        property: Option<StateProperty>,
        (polarity, links): (
            Polarity,
            Vec<brain_core::nodes::assertion_derivation::CandidateLink>,
        ),
    ) {
        self.window_facts += 1;
        let ordinal = self.window * MAX_DERIVATION_CANDIDATES as u32 + self.window_facts;
        let assertion = AssertionCandidate::new(AssertionCandidateParts {
            id: ordinal,
            text: self.text.into(),
            span: CitationRef::Text(Span::new(0, self.text.len().try_into().unwrap()).unwrap()),
            predicate: Some(predicate),
            kind,
            roles,
            circumstances,
            polarity,
            modality: self.modality,
            recurrence: self.recurrence,
            property,
            attribution: Vec::new(),
            links,
            nested: false,
            schema_generation: self.vocabulary.schema().schema_generation_id(),
        })
        .unwrap();
        self.candidates.push(ComposedCandidate {
            ordinal,
            outcome: CandidateOutcome::Decoded(assertion),
        });
    }

    pub fn publish(
        self,
        db: &crate::MetadataDb,
        memory_id: MemoryId,
        lsn: u64,
    ) -> (SpaceDerivationApplied, AssertionSetRows) {
        let txn = db.statement_write_txn().unwrap();
        self.seed_source(&txn, memory_id);
        let (derivation, rows) = self.record(&txn, memory_id, 1, AT);
        let applied = commit_space_derivation(txn, &derivation, &keys(), Lsn(lsn)).unwrap();
        (applied, rows)
    }

    pub fn prepare(self, db: &crate::MetadataDb, memory: MemoryId, at: u64) -> SpaceDerivation {
        self.prepare_with_rows(db, memory, at).0
    }

    /// [`Self::prepare`], with the assertion set and receipt it admitted.
    pub fn prepare_with_rows(
        self,
        db: &crate::MetadataDb,
        memory: MemoryId,
        at: u64,
    ) -> (SpaceDerivation, AssertionSetRows) {
        let txn = db.statement_write_txn().unwrap();
        self.seed_source(&txn, memory);
        let recorded = self.record(&txn, memory, 1, at);
        txn.commit().unwrap();
        recorded
    }

    fn seed_source(&self, txn: &StatementWriteTransaction, memory_id: MemoryId) {
        let keys = keys();
        put_text(txn, Some(&keys), scope(), memory_id, self.text.as_bytes()).unwrap();
        let row = txn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(memory_id.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        let row = if self.source.is_some() {
            MemoryMetadata::new_active(
                memory_id,
                NAMESPACE,
                identity().space(),
                row.session(),
                memory_id.slot(),
                memory_id.version(),
                row.subject()
                    .map(|id| crate::tables::memory::MemorySubject::new(id).unwrap()),
                row.tier().unwrap(),
                row.kind().unwrap(),
                [0; 16],
                0.5,
                self.text.len() as u32,
                row.ingested_at,
            )
        } else {
            row
        };
        let sealed = crate::recovery::memory::seal_encode_source_context(
            Some(&keys),
            scope(),
            memory_id,
            row.subject()
                .map(|id| crate::tables::memory::MemorySubject::new(id).unwrap()),
            self.source.as_ref(),
        )
        .unwrap();
        let row = row
            .with_encoded_at_lsn(1)
            .with_sealed_source_context(sealed)
            .with_said_at(self.source.as_ref());
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(memory_id.to_be_bytes(), row)
            .unwrap();
    }

    pub fn record(
        self,
        txn: &StatementWriteTransaction,
        memory_id: MemoryId,
        generation: u64,
        at: u64,
    ) -> (SpaceDerivation, AssertionSetRows) {
        let attempt = DerivationAttemptContext::new(
            DerivationKey::new(memory_id, DerivationGeneration::new(generation).unwrap()).unwrap(),
            1,
            self.source,
            brain_core::nodes::IngestedAt::from_commit_clock(self.ingested_at),
            Arc::clone(self.vocabulary.schema()),
        )
        .unwrap();
        let compose = ComposedAssertions::new(self.candidates, self.limits).unwrap();
        let input = AdmissionInput::new(
            identity(),
            scope(),
            &attempt,
            self.text,
            &self.findings,
            &compose,
        )
        .unwrap();
        let prepared = prepare_assertion_set(txn, &keys(), self.vocabulary, input).unwrap();
        let rows = prepared.rows().clone();
        assert_eq!(
            rows.schema_generation_id(),
            self.vocabulary.schema().schema_generation_id()
        );
        let derivation = {
            let settlement = DerivationSettlement::Assertions(prepared);
            SpaceDerivation::new(
                identity(),
                NAMESPACE,
                DerivationOrigin::Extraction { memory_id },
                Some(SUBJECT),
                SessionId(4),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    at,
                )
                .unwrap(),
                settlement,
            )
        }
        .unwrap();
        (derivation, rows)
    }
}

fn stored(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    predicate: &str,
) -> Vec<Statement> {
    let PredicateMatch::Declared { definition, .. } = vocabulary.resolve_predicate(predicate)
    else {
        panic!("expected a declared predicate: {predicate}");
    };
    let txn = db.read_txn().unwrap();
    crate::space_stats::statement_snapshot(&txn)
        .unwrap()
        .iter()
        .unwrap()
        .filter_map(|entry| {
            let (_, row) = entry.unwrap();
            let row = row.value();
            (row.predicate_id == definition.id.raw())
                .then(|| statement_from_metadata(&row).unwrap())
        })
        .collect()
}

fn queued(db: &crate::MetadataDb, id: MemoryId) -> bool {
    db.read_txn()
        .unwrap()
        .open_table(EXTRACTION_QUEUE_TABLE)
        .unwrap()
        .get(&id.to_be_bytes())
        .unwrap()
        .is_some()
}

/// Seeds Alice and Alyss by extraction and merges Alyss into Alice.
fn merged_pair(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    first: MemoryId,
) -> (EntityId, EntityId) {
    let mut input = FixtureExtraction::new(
        vocabulary,
        "Alice met Alyss",
        &[("Alice", "individual"), ("Alyss", "individual")],
    );
    input.candidate(AssertionKind::Event, "met", &["Alice", "Alyss"]);
    let (seeded, _) = input.publish(db, first, 10);
    let (alice, alyss) = (seeded.entities()[0], seeded.entities()[1]);
    merge_into(db, alice, alyss);
    (alice, alyss)
}

fn merge_into(db: &crate::MetadataDb, survivor: EntityId, merged: EntityId) {
    let wtxn = db.statement_write_txn().unwrap();
    merge_entity(
        &wtxn,
        survivor,
        merged,
        0.9,
        "duplicate".into(),
        MergeActor::Space(scope().space_id_bytes),
        crate::entity::merge::MergeAuthority::Reviewer,
        3600,
        AT,
    )
    .unwrap();
    wtxn.commit().unwrap();
}

/// A memory naming a merged entity is extracted onto the survivor: its
/// statements and relations land, and the queue row settles.
#[test]
fn extraction_follows_a_merge_to_the_survivor() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let (alice, alyss) = merged_pair(&db, &vocabulary, first);
    seed_memory(&db, memory(2), Some(SUBJECT));
    let mut input = FixtureExtraction::new(
        &vocabulary,
        "Alyss works_at Acme. Alison arrived.",
        &[
            ("Alyss", "individual"),
            ("Acme", "employer"),
            ("Alison", "individual"),
        ],
    );
    input.candidate(AssertionKind::State, "works_at", &["Alyss", "Acme"]);
    input.candidate(AssertionKind::Event, "arrived", &["Alison"]);
    let (applied, _) = input.publish(&db, memory(2), 11);
    assert_eq!(applied.entities()[0], alice);
    // The declared employment edge; the names inside the arrival fact's
    // quote are mentions, not links.
    assert_eq!(applied.relations().len(), 1);
    let counts = applied.outcome().receipt().counts();
    assert_eq!((counts.statements, counts.dropped), (1, 0));
    let statements = stored(&db, &vocabulary, "works_at");
    assert_eq!(statements.len(), 1);
    assert_eq!(statements[0].subject, SubjectRef::Entity(alice));
    assert!(!queued(&db, memory(2)));

    let alison = applied.entities()[2];
    merge_into(&db, alison, alice);

    // Explicit requests through a merged tag report its stored redirect.
    for (id, ty) in [(0x45, "acme:Person"), (0x47, "acme:Organization")] {
        let refused = commit(
            &db,
            &request(
                DerivedGraph::new(vec![entity(id, ty, "Alyss")], vec![], vec![]).unwrap(),
                1,
            ),
            12,
        );
        assert!(matches!(
            refused,
            Err(SpaceDerivationError::Entity(EntityOpError::Merged { id, into }))
                if id == alyss && into == alice
        ));
    }

    let reused = commit(
        &db,
        &request(
            DerivedGraph::new(vec![entity(0x48, "acme:Person", "Acme")], vec![], vec![]).unwrap(),
            1,
        ),
        12,
    )
    .unwrap();
    assert_eq!(reused.entities(), &[applied.entities()[1]]);

    seed_memory(&db, memory(3), Some(SUBJECT));
    let mut input =
        FixtureExtraction::new(&vocabulary, "Alyss arrived.", &[("Alyss", "individual")]);
    input.candidate(AssertionKind::Event, "arrived", &["Alyss"]);
    let (followed, _) = input.publish(&db, memory(3), 13);
    assert_eq!(followed.entities(), &[alison]);
    let rtxn = db.read_txn().unwrap();
    for (id, into) in [(alyss, alice), (alice, alison)] {
        assert_eq!(
            entity_identity_get(&rtxn, id)
                .unwrap()
                .unwrap()
                .merged_into(),
            Some(into)
        );
    }
}

/// A redirect to a deleted entity downgrades each affected role to a literal
/// and omits every projection that names the entity. A downgraded object
/// leaves an open statement with the literal, a downgraded subject a
/// statement about its words; the unaffected statement still applies.
#[test]
fn extraction_drops_what_names_an_entity_merged_into_a_deleted_one() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let (alice, _) = merged_pair(&db, &vocabulary, first);
    {
        let wtxn = db.write_txn().unwrap();
        entity_tombstone(&wtxn, &keys(), alice).unwrap();
        wtxn.commit().unwrap();
    }
    seed_memory(&db, memory(2), Some(SUBJECT));
    let mut input = FixtureExtraction::new(
        &vocabulary,
        "Alyss works_at Acme. Acme employs Alyss. Acme mentions a meeting.",
        &[("Alyss", "individual"), ("Acme", "employer")],
    );
    input.candidate(AssertionKind::State, "works_at", &["Alyss", "Acme"]);
    input.candidate(AssertionKind::State, "employs", &["Acme", "Alyss"]);
    input.candidate(AssertionKind::State, "mentions", &["Acme", "a meeting"]);
    let (applied, rows) = input.publish(&db, memory(2), 11);
    let counts = applied.outcome().receipt().counts();
    assert_eq!(
        (counts.entities, counts.statements, counts.relations),
        (1, 3, 0)
    );
    let StageState::Completed(admission) = rows.receipt().admit() else {
        panic!("expected a completed admission");
    };
    let downgraded: Vec<_> = admission
        .downgrades()
        .iter()
        .map(|row| (row.ordinal, row.slot))
        .collect();
    assert_eq!(
        downgraded,
        [(1, StructuralSlot::Subject), (2, StructuralSlot::Object)]
    );
    for ordinal in [0, 1] {
        assert!(matches!(
            rows.assertions()[ordinal].predicate(),
            Some(predicate) if predicate.resolution() == PredicateResolution::Open
        ));
    }
    assert!(stored(&db, &vocabulary, "works_at").is_empty());
    assert!(stored(&db, &vocabulary, "employs").is_empty());
    assert_eq!(stored(&db, &vocabulary, "mentions").len(), 1);
    assert!(applied.relations().is_empty());
    assert!(!queued(&db, memory(2)));
}

/// A candidate whose kind cannot bind a declared predicate retains its cited open fact.
#[test]
fn extraction_keeps_cited_facts_with_undeclared_predicates_or_incompatible_kinds() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let text =
        "Alice home_city Lisbon. Alice home_city Porto. Alice likes tea. Alice enjoys coffee.";
    let mut input = FixtureExtraction::new(&vocabulary, text, &[("Alice", "individual")]);
    input.candidate(AssertionKind::Event, "home_city", &["Alice", "Lisbon"]);
    input.candidate(AssertionKind::State, "home_city", &["Alice", "Porto"]);
    input.candidate(AssertionKind::State, "likes", &["Alice", "tea"]);
    input.candidate(AssertionKind::State, "enjoys", &["Alice", "coffee"]);
    let (applied, rows) = input.publish(&db, first, 10);
    let counts = applied.outcome().receipt().counts();
    assert_eq!((counts.statements, counts.dropped), (4, 0));
    let StageState::Completed(admission) = rows.receipt().admit() else {
        panic!("expected a completed admission");
    };
    let incompatible = &admission.outcomes()[0];
    assert!(matches!(
        incompatible.disposition,
        AdmissionDisposition::Admitted(_)
    ));
    assert!(admission.diagnostics().iter().any(|diagnostic| {
        diagnostic.ordinal == incompatible.ordinal
            && diagnostic.kind == AdmissionDiagnosticKind::DeclaredRoleMismatch
    }));
    assert_eq!(
        rows.assertions()[0].predicate().unwrap().resolution(),
        PredicateResolution::Open
    );
    let city = stored(&db, &vocabulary, "home_city");
    assert_eq!(city.len(), 1);
    assert_eq!(
        city[0].object,
        StatementObject::Value(StatementValue::Text("Porto".into()))
    );
    assert_eq!(stored(&db, &vocabulary, "likes").len(), 1);
    assert!(matches!(
        rows.assertions().last().unwrap().predicate(),
        Some(predicate) if predicate.resolution() == PredicateResolution::Open && predicate.text() == Some("enjoys")
    ));
    assert!(!queued(&db, first));
}
