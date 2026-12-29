use super::fact_validation::{fact_path, ValidationPath};
use std::cell::OnceCell;
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::num::{NonZeroU32, NonZeroUsize};
use std::pin::Pin;
use std::time::Instant;

use brain_core::derivation_timing::{Attempt, Outcome, Stage};
use brain_core::nodes::assertion_derivation::{
    AssertionCandidate, AssertionPredicateDef, AssertionSchema, CandidateAttributionAgent,
    CandidateEntityRef, CandidateOutcome, CandidatePredicate, CandidateQuantity,
    CandidateQuantityOf, CandidateRef, CandidateSlot, CitationRef, ComposeFailure, ComposeLimits,
    ComposeReason, ComposeRefusal, ComposedAssertions, ComposedCandidate, DerivationAttemptContext,
    DerivationError, DetectFailure, DetectedMatch, DetectedSpan, DetectedSpans, DetectionLabelId,
    DetectionLabels, FactField, FactFieldPath, LabelGroupKind, LinkFailure, RefusalDetail,
    RefusedLink, RefusedWords, SchemaGenerationId, VerifiedCitation, MAX_DERIVATION_CANDIDATES,
};
use brain_core::nodes::{IngestedAt, PredicateResolution, ReferenceTime, SourceContext};
use brain_core::time::Span;
use brain_core::MemoryId;
use brain_llm::client::{ProviderCallDetail, ProviderCallDiagnostics};

#[cfg(test)]
mod deep_compose_window;
mod pipeline;
mod unresolved;
mod windows;
pub use pipeline::{
    compose_windows, extract_assertions, extract_assertions_observed,
    extract_with_settled_detection, ComposeWindowsError, ExtractionObservation, ExtractionPlan,
    MisfiledObject,
};
pub use unresolved::{UnresolvedReference, UnresolvedReferences};
pub use windows::{
    estimate_tokens, sentence_spans, CodePoints, ComposeWindowLimits, DEFAULT_COMPOSE_WINDOW_TOKENS,
};

pub type StageFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

#[derive(Debug, PartialEq)]
pub struct StageOutput<T> {
    schema_generation_id: SchemaGenerationId,
    value: T,
}

impl<T> StageOutput<T> {
    pub fn map_value<U>(self, map: impl FnOnce(T) -> U) -> StageOutput<U> {
        StageOutput {
            schema_generation_id: self.schema_generation_id,
            value: map(self.value),
        }
    }

    #[must_use]
    pub const fn schema_generation_id(&self) -> SchemaGenerationId {
        self.schema_generation_id
    }

    #[must_use]
    pub const fn value(&self) -> &T {
        &self.value
    }

    #[must_use]
    pub fn into_value(self) -> T {
        self.value
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DetectLimits {
    pub max_group_windows: usize,
    pub max_findings: usize,
}

pub struct DetectInput<'a> {
    pub memory_id: MemoryId,
    pub text: &'a str,
    pub schema: &'a AssertionSchema,
    pub deadline: Instant,
    pub limits: DetectLimits,
}

impl DetectInput<'_> {
    #[must_use]
    pub const fn labels(&self) -> &DetectionLabels {
        self.schema.detection_labels()
    }

    pub fn complete(
        self,
        matches: Vec<DetectedMatch>,
    ) -> Result<StageOutput<DetectedSpans>, DetectFailure> {
        let value = DetectedSpans::new(matches, self.labels(), self.text, self.limits.max_findings)
            .map_err(|error| match error {
                DerivationError::Limit { .. } => DetectFailure::LimitExceeded,
                _ => DetectFailure::InvalidOutput,
            })?;
        Ok(StageOutput {
            schema_generation_id: self.schema.schema_generation_id(),
            value,
        })
    }
}

pub trait DetectPort {
    /// A complete batch includes all admitted group windows, even when it finds no spans.
    fn detect<'a>(
        &'a self,
        input: DetectInput<'a>,
    ) -> StageFuture<'a, Result<StageOutput<DetectedSpans>, DetectFailure>>;
}

/// The provenance a memory's derivation reads: its source context and the ingestion time
/// recorded with its write, which supplies the reference time when the source states none.
#[derive(Clone, Copy, Debug)]
pub struct MemoryOrigin<'a> {
    pub source: Option<&'a SourceContext>,
    pub ingested_at: IngestedAt,
    /// The single-valued properties the space records for the referents the
    /// memory names; a composed fact stating a new value of one cites it.
    pub known: &'a brain_core::nodes::KnownProperties,
    /// The open relations the space records for the referents the memory
    /// names; a composed fact stating one of them cites it.
    pub relations: &'a brain_core::nodes::KnownRelations,
    /// The entities the space records that the memory may name; a composed
    /// role naming one of them cites it.
    pub entities: &'a brain_core::nodes::KnownEntities,
    /// The earlier turns of the memory's session, oldest first: context for
    /// the memory's references, never evidence for its facts.
    pub preceding: &'a brain_core::nodes::PrecedingTurns,
}

impl<'a> MemoryOrigin<'a> {
    #[must_use]
    pub const fn of_attempt(attempt: &'a DerivationAttemptContext) -> Self {
        Self {
            source: attempt.source_context(),
            ingested_at: attempt.ingested_at(),
            known: attempt.known_properties(),
            relations: attempt.known_relations(),
            entities: attempt.known_entities(),
            preceding: attempt.preceding_turns(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ComposeStageLimits {
    pub max_document_bytes: usize,
    pub candidates: ComposeLimits,
}

#[derive(Clone, Copy)]
pub struct ComposeInput<'a> {
    text: &'a str,
    origin: MemoryOrigin<'a>,
    findings: &'a DetectedSpans,
    schema: &'a AssertionSchema,
    deadline: Instant,
    limits: ComposeStageLimits,
    window: Option<Span>,
    detection: Option<&'a OnceCell<Result<StageOutput<DetectedSpans>, DetectFailure>>>,
    followup: Option<Followup<'a>>,
    misfiled: &'a [MisfiledObject],
    unresolved: &'a [UnresolvedReference],
    unresolved_record: Option<&'a UnresolvedReferences>,
    planned: Option<&'a [Span]>,
    failure_observer: Option<&'a dyn Fn(ComposeCallFailure)>,
    provider_diagnostics: Option<&'a ProviderCallDiagnostics>,
    observation: Option<ExtractionObservation<'a>>,
}

/// A failed compose window's diagnostic receipt for the caller running the stage.
#[derive(Debug)]
pub struct ComposeCallFailure {
    pub window: usize,
    pub window_count: usize,
    pub elapsed_ms: u64,
    pub reason: ComposeFailure,
    pub provider: ProviderCallDetail,
}

#[derive(Clone, Copy)]
pub struct Followup<'a> {
    pub targets: &'a [DetectedSpan],
    pub prior: &'a [ComposedCandidate],
}

impl<'a> ComposeInput<'a> {
    pub fn new(
        text: &'a str,
        origin: MemoryOrigin<'a>,
        findings: &'a StageOutput<DetectedSpans>,
        schema: &'a AssertionSchema,
        deadline: Instant,
        limits: ComposeStageLimits,
    ) -> Result<Self, ComposeFailure> {
        if findings.schema_generation_id() != schema.schema_generation_id() {
            return Err(ComposeFailure::InvalidOutput);
        }
        Ok(Self {
            text,
            origin,
            findings: findings.value(),
            schema,
            deadline,
            limits,
            window: None,
            detection: None,
            followup: None,
            misfiled: &[],
            unresolved: &[],
            unresolved_record: None,
            planned: None,
            failure_observer: None,
            provider_diagnostics: None,
            observation: None,
        })
    }

    /// The input of a memory composed once more for the roles an earlier
    /// composition left unresolved. It carries no record; a caller that
    /// counts what this composition still leaves unresolved gives it one,
    /// and nothing composes the memory a third time.
    #[must_use]
    pub fn with_unresolved_references(mut self, unresolved: &'a [UnresolvedReference]) -> Self {
        self.unresolved = unresolved;
        self.unresolved_record = None;
        self
    }

    #[must_use]
    pub fn with_failure_observer(mut self, observer: &'a dyn Fn(ComposeCallFailure)) -> Self {
        self.failure_observer = Some(observer);
        self
    }

    pub fn locate_and_validate<T>(
        &self,
        decode: impl FnOnce() -> Result<T, ComposeFailure>,
    ) -> Result<T, ComposeFailure> {
        let timer = self
            .observation
            .map(|observation| observation.timing.start(Stage::LocateValidate));
        // A composer reply is untrusted input: a fault while decoding it
        // fails this window as invalid output and leaves the shard serving.
        let result = brain_core::contain(decode).unwrap_or_else(|fault| {
            tracing::error!(
                site = fault.site().map(ToString::to_string),
                "compose reply decoding panicked; the window fails as invalid output"
            );
            Err(ComposeFailure::InvalidOutput)
        });
        if let Some(timer) = timer {
            timer.finish(pipeline::compose_outcome(&result));
        }
        result
    }

    #[must_use]
    pub const fn provider_diagnostics(&self) -> Option<&ProviderCallDiagnostics> {
        self.provider_diagnostics
    }

    #[must_use]
    pub fn text(&self) -> &'a str {
        self.window.map_or(self.text, |span| {
            span.slice(self.text)
                .expect("window follows sentence boundaries")
        })
    }

    #[must_use]
    pub const fn window_span(&self) -> Option<Span> {
        self.window
    }

    #[must_use]
    pub const fn is_windowed(&self) -> bool {
        self.window.is_some()
    }

    #[must_use]
    pub const fn memory_text(&self) -> &'a str {
        self.text
    }

    #[must_use]
    pub const fn source(&self) -> Option<&'a SourceContext> {
        self.origin.source
    }

    /// The single-valued properties the space records for the referents the
    /// memory names, offered to the composer in order.
    #[must_use]
    pub const fn known_properties(&self) -> &'a brain_core::nodes::KnownProperties {
        self.origin.known
    }

    /// The open relations the space records for the referents the memory
    /// names, offered to the composer in order.
    #[must_use]
    pub const fn known_relations(&self) -> &'a brain_core::nodes::KnownRelations {
        self.origin.relations
    }

    /// The entities the space records that the memory may name, offered to
    /// the composer in order.
    #[must_use]
    pub const fn known_entities(&self) -> &'a brain_core::nodes::KnownEntities {
        self.origin.entities
    }

    /// The earlier turns of the memory's session offered to the composer,
    /// oldest first.
    #[must_use]
    pub const fn preceding_turns(&self) -> &'a brain_core::nodes::PrecedingTurns {
        self.origin.preceding
    }

    /// The time the whole memory's relative expressions resolve against.
    #[must_use]
    pub fn reference_time(&self) -> ReferenceTime {
        ReferenceTime::of_memory(self.origin.source, self.origin.ingested_at)
    }

    /// The time a cited span's relative expressions resolve against.
    #[must_use]
    pub fn reference_time_for(&self, citation: Span) -> Option<ReferenceTime> {
        ReferenceTime::for_citation(self.origin.source, self.origin.ingested_at, citation)
    }

    #[must_use]
    pub fn window_findings(&self) -> &'a [DetectedSpan] {
        let rows = self.findings().as_slice();
        self.window.map_or(rows, |span| {
            let start = rows.partition_point(|hit| hit.span.start() < span.start());
            let end = rows.partition_point(|hit| hit.span.start() < span.end());
            &rows[start..end]
        })
    }

    fn findings(&self) -> &'a DetectedSpans {
        self.detection
            .and_then(OnceCell::get)
            .and_then(|result| result.as_ref().ok())
            .map_or(self.findings, StageOutput::value)
    }

    #[must_use]
    pub const fn followup(&self) -> Option<Followup<'a>> {
        self.followup
    }

    /// The facts an earlier composition of this memory filed with a party or
    /// place as an action's object while a thing their words name filled no
    /// role; empty for a memory's first composition.
    #[must_use]
    pub const fn misfiled_objects(&self) -> &'a [MisfiledObject] {
        self.misfiled
    }

    /// The roles an earlier composition of this memory left standing in for
    /// a referent it named nothing for; empty for a memory's first
    /// composition.
    #[must_use]
    pub const fn unresolved_references(&self) -> &'a [UnresolvedReference] {
        self.unresolved
    }

    /// Records a role this composition cannot place and keeps open, so a
    /// first composition is composed once more asking for its referent; an
    /// input without a record records nothing.
    pub fn record_unresolved(&self, reference: UnresolvedReference) {
        if let Some(record) = self.unresolved_record {
            record.record(reference);
        }
    }

    #[must_use]
    pub fn prior_id(&self, label: &str) -> Option<u32> {
        let id = label.strip_prefix('f')?.parse::<u32>().ok()?;
        self.followup?
            .prior
            .iter()
            .any(|row| row.ordinal == id && matches!(row.outcome, CandidateOutcome::Decoded(_)))
            .then_some(id)
    }

    pub fn verify_citation(
        &self,
        citation: CitationRef,
    ) -> Result<VerifiedCitation<'a>, ComposeReason> {
        citation
            .verify(self.findings(), self.text)
            .map_err(|_| ComposeReason::MalformedCitation)
    }

    pub fn verify_local_citation(
        &self,
        citation: CitationRef,
    ) -> Result<VerifiedCitation<'a>, ComposeReason> {
        let verified = self.verify_citation(citation)?;
        if self
            .window
            .is_some_and(|span| !windows::contains(span, verified.span()))
        {
            return Err(ComposeReason::MalformedCitation);
        }
        Ok(verified)
    }

    #[must_use]
    pub const fn schema(&self) -> &'a AssertionSchema {
        self.schema
    }

    #[must_use]
    pub fn declared_predicate(
        &self,
        base_form: &str,
        definition: &str,
    ) -> Option<&'a AssertionPredicateDef> {
        let mut named = self.schema.predicates().iter().filter(|candidate| {
            candidate
                .key
                .rsplit(':')
                .next()
                .is_some_and(|name| name.eq_ignore_ascii_case(base_form))
                || candidate
                    .aliases
                    .iter()
                    .any(|alias| alias.eq_ignore_ascii_case(base_form))
        });
        if let Some(candidate) = named.next() {
            return named.next().is_none().then_some(candidate);
        }
        let mut definitions = self
            .schema
            .predicates()
            .iter()
            .filter(|candidate| candidate.description.as_deref() == Some(definition));
        let candidate = definitions.next()?;
        definitions.next().is_none().then_some(candidate)
    }

    #[must_use]
    pub const fn deadline(&self) -> Instant {
        self.deadline
    }

    #[must_use]
    pub const fn limits(&self) -> ComposeStageLimits {
        self.limits
    }

    /// The document byte budget applies before candidate decoding.
    pub fn check_document_size(&self, bytes: usize) -> Result<(), ComposeFailure> {
        if bytes > self.limits.max_document_bytes {
            return Err(ComposeFailure::LimitExceeded);
        }
        Ok(())
    }

    pub fn complete(
        self,
        document_bytes: usize,
        mut candidates: Vec<ComposedCandidate>,
    ) -> Result<StageOutput<ComposedAssertions>, ComposeFailure> {
        self.check_document_size(document_bytes)?;
        let limits = self.limits.candidates;
        if candidates.len() > limits.max_candidates.min(MAX_DERIVATION_CANDIDATES) {
            return Err(ComposeFailure::LimitExceeded);
        }
        let mut identities = HashSet::with_capacity(candidates.len());
        let mut duplicates = HashSet::new();
        for row in &candidates {
            if row.ordinal as usize >= MAX_DERIVATION_CANDIDATES {
                return Err(ComposeFailure::InvalidOutput);
            }
            if let CandidateOutcome::Decoded(candidate) = &row.outcome {
                if !identities.insert(candidate.id()) {
                    duplicates.insert(candidate.id());
                }
            }
        }
        for row in &mut candidates {
            if let CandidateOutcome::Decoded(candidate) = &row.outcome {
                let path = fact_path(row.ordinal);
                let result = if duplicates.contains(&candidate.id()) {
                    Err(path.refuse_at(FactField::Id, ComposeReason::DuplicateIdentity))
                } else {
                    self.check_candidate(candidate, path)
                };
                if let Err(reason) = result {
                    row.outcome = CandidateOutcome::Rejected(reason);
                }
            }
        }
        let identities: HashMap<_, _> = candidates
            .iter()
            .filter_map(|row| match &row.outcome {
                CandidateOutcome::Decoded(candidate) => Some((candidate.id(), row.ordinal + 1)),
                CandidateOutcome::Rejected(_) => None,
            })
            .collect();
        for row in &mut candidates {
            row.ordinal += 1;
            if let CandidateOutcome::Decoded(candidate) = &mut row.outcome {
                let id = NonZeroU32::new(row.ordinal).expect("bounded response ordinal");
                candidate.remap(id, |target| match target {
                    CandidateRef::Local(id) => {
                        CandidateRef::Local(identities.get(&id).copied().unwrap_or(u32::MAX))
                    }
                    target => target,
                });
            }
        }
        let value = ComposedAssertions::new(candidates, limits).map_err(|error| match error {
            DerivationError::Limit { .. } => ComposeFailure::LimitExceeded,
            _ => ComposeFailure::InvalidOutput,
        })?;
        Ok(StageOutput {
            schema_generation_id: self.schema.schema_generation_id(),
            value,
        })
    }

    fn check_candidate(
        &self,
        candidate: &AssertionCandidate,
        path: FactFieldPath,
    ) -> Result<(), ComposeRefusal> {
        let parts = candidate.parts();
        if parts.schema_generation != self.schema.schema_generation_id() {
            return Err(path.refuse(ComposeReason::SchemaMismatch));
        }
        self.verify_local_citation(parts.span)
            .map_err(|reason| path.refuse_at(FactField::Quote, reason))?;
        if let Some(predicate) = &parts.predicate {
            self.check_predicate(predicate)
                .map_err(|reason| path.refuse_at(FactField::Predicate, reason))?;
        }
        for (group, fields) in [
            (FactField::Roles, &parts.roles),
            (FactField::Circumstances, &parts.circumstances),
        ] {
            for (index, field) in fields.iter().enumerate() {
                let slot_path = path.field(group)?.item(index)?;
                let value = field.value();
                match value {
                    CandidateSlot::Entity(entity) => self
                        .check_entity(&entity.reference)
                        .map_err(|reason| slot_path.refuse_at(FactField::Quote, reason))?,
                    CandidateSlot::Time(time) => {
                        let malformed = || match path.field(FactField::Time) {
                            Ok(time) => {
                                time.refuse_at(FactField::Quote, ComposeReason::MalformedTime)
                            }
                            Err(refusal) => refusal,
                        };
                        let span = time
                            .citation()
                            .map(|citation| {
                                let verified =
                                    self.verify_citation(citation).map_err(|_| malformed())?;
                                if verified.finding().is_some_and(|finding| {
                                    self.schema.detection_labels().kind(finding.label)
                                        != Some(LabelGroupKind::TimeExpression)
                                }) {
                                    return Err(malformed());
                                }
                                Ok(verified.span())
                            })
                            .transpose()?;
                        if time.value().span() != span
                            || time.value().validate_for_text(self.text).is_err()
                        {
                            return Err(malformed());
                        }
                    }
                    _ => {
                        if let Some(citation) = value.citation() {
                            self.verify_citation(citation)
                                .map_err(|reason| slot_path.refuse_at(FactField::Quote, reason))?;
                        }
                    }
                }
                if let CandidateSlot::Quantity { value, .. } = value {
                    self.check_quantity(value)
                        .map_err(|reason| slot_path.refuse(reason))?;
                }
            }
        }
        for step in &parts.attribution {
            let source = path.field(FactField::Source)?;
            if let Some(span) = step.span {
                self.verify_citation(span)
                    .map_err(|reason| source.refuse(reason))?;
            }
            if let CandidateAttributionAgent::Entity(reference) = &step.agent {
                self.check_entity(reference)
                    .map_err(|reason| source.refuse(reason))?;
            }
        }
        for target in candidate.references() {
            let failure = match target {
                CandidateRef::Local(0) => LinkFailure::NoWindowFact,
                CandidateRef::Carried(id)
                    if !self.followup.is_some_and(|followup| {
                        followup.prior.iter().any(|row| row.ordinal == id)
                    }) =>
                {
                    LinkFailure::NoPriorFact
                }
                _ => continue,
            };
            let relation = parts
                .predicate
                .as_ref()
                .and_then(|predicate| RefusedWords::new(predicate.sense.base_form()));
            return Err(ComposeRefusal::unresolved(
                path.field(FactField::Links)?,
                RefusalDetail::Link(RefusedLink::new(relation, failure)),
            ));
        }
        Ok(())
    }

    /// A finding must be a referent finding; a named or described referent
    /// must cite text of the memory and carry only a referent label, and an
    /// open referent likewise when it cites words.
    fn check_entity(&self, entity: &CandidateEntityRef) -> Result<(), ComposeReason> {
        let referent_label = |label: Option<DetectionLabelId>| {
            if label.is_some_and(|label| {
                self.schema.detection_labels().kind(label) != Some(LabelGroupKind::Entity)
            }) {
                return Err(ComposeReason::MalformedCitation);
            }
            Ok(())
        };
        match entity {
            CandidateEntityRef::Finding(id) => {
                let citation = self.verify_citation(CitationRef::Finding(*id))?;
                if !citation.finding().is_some_and(|finding| {
                    self.schema.detection_labels().kind(finding.label)
                        == Some(LabelGroupKind::Entity)
                }) {
                    return Err(ComposeReason::MalformedCitation);
                }
                Ok(())
            }
            CandidateEntityRef::Named(named) => {
                self.verify_citation(CitationRef::Text(named.span))?;
                referent_label(named.label)
            }
            CandidateEntityRef::Described(described) => {
                self.verify_citation(CitationRef::Text(described.span()))?;
                referent_label(described.kind())
            }
            CandidateEntityRef::Open(open) => {
                if let Some(span) = open.span() {
                    self.verify_citation(CitationRef::Text(span))?;
                }
                referent_label(open.kind())
            }
            CandidateEntityRef::Group(group) => {
                if let Some(span) = group.span() {
                    self.verify_citation(CitationRef::Text(span))?;
                }
                Ok(())
            }
            CandidateEntityRef::Source(_) => Ok(()),
        }
    }

    fn check_predicate(&self, predicate: &CandidatePredicate) -> Result<(), ComposeReason> {
        let sense = &predicate.sense;
        if let PredicateResolution::Declared(id) = sense.resolution() {
            if self.schema.predicate(id).is_none() {
                return Err(ComposeReason::SchemaMismatch);
            }
        }
        let span = predicate
            .citation
            .map(|citation| {
                self.verify_local_citation(citation)
                    .map(VerifiedCitation::span)
            })
            .transpose()?;
        if sense.span() != span || sense.validate_for_text(self.text).is_err() {
            return Err(ComposeReason::MalformedCitation);
        }
        Ok(())
    }

    fn check_quantity(&self, quantity: &CandidateQuantity) -> Result<(), ComposeReason> {
        for citation in quantity.citations() {
            self.verify_citation(citation)?;
        }
        let parts = quantity.parts();
        if let Some(citation) = parts.spans.unit {
            if self.verify_local_citation(citation)?.text() != parts.unit.text.as_ref() {
                return Err(ComposeReason::MalformedQuantity);
            }
        }
        if let Some(CandidateQuantityOf::Entity(entity)) = &parts.of {
            self.check_entity(entity)?;
        }
        Ok(())
    }
}

pub trait ComposePort {
    /// Compose one window. Byte citations and finding IDs address the source memory.
    fn compose<'a>(
        &'a self,
        input: ComposeInput<'a>,
    ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>>;

    /// Windows of one memory this port composes at once, read when the
    /// memory's windows are sent. Every call still waits for its provider's
    /// call window, so this bounds one memory's share, never the provider's.
    fn window_parallelism(&self) -> NonZeroUsize {
        NonZeroUsize::MIN
    }
}
