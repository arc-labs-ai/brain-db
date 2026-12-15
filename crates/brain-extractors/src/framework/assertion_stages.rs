use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::num::NonZeroU32;
use std::pin::Pin;
use std::time::Instant;

use brain_core::nodes::assertion_derivation::{
    AssertionCandidate, AssertionSchema, CandidateAttributionAgent, CandidateEntityRef,
    CandidateOutcome, CandidatePredicate, CandidateQuantity, CandidateQuantityOf, CandidateRef,
    CandidateSlot, CitationRef, ComposeFailure, ComposeLimits, ComposeReason, ComposedAssertions,
    ComposedCandidate, DerivationError, DetectFailure, DetectedMatch, DetectedSpan, DetectedSpans,
    DetectionLabels, LabelGroupKind, SchemaGenerationId, SpanId, TimeRejectionPath,
    VerifiedCitation, MAX_DERIVATION_CANDIDATES,
};
use brain_core::nodes::{AssertionTimeBounds, PredicateResolution, SourceContext};
use brain_core::time::Span;
use brain_core::MemoryId;
use brain_llm::client::{ProviderCallDetail, ProviderCallDiagnostics};

mod windows;
pub use windows::{compose_windows, ComposeWindowLimits, ComposeWindowsError};

const MAX_CARRIED_ENTITIES: usize = 12;
const MAX_CARRIED_TIMES: usize = 8;

pub type StageFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

#[derive(Debug, PartialEq)]
pub struct StageOutput<T> {
    schema_generation_id: SchemaGenerationId,
    value: T,
}

impl<T> StageOutput<T> {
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ComposeStageLimits {
    pub max_document_bytes: usize,
    pub candidates: ComposeLimits,
}

#[derive(Clone, Copy)]
pub struct ComposeInput<'a> {
    text: &'a str,
    source: Option<&'a SourceContext>,
    findings: &'a DetectedSpans,
    schema: &'a AssertionSchema,
    deadline: Instant,
    limits: ComposeStageLimits,
    window: Option<ComposeWindowContext<'a>>,
    failure_observer: Option<&'a dyn Fn(ComposeCallFailure)>,
    provider_diagnostics: Option<&'a ProviderCallDiagnostics>,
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
struct ComposeWindowContext<'a> {
    span: Span,
    findings: &'a [DetectedSpan],
    entities: &'a [DetectedSpan],
    times: &'a [(u32, AssertionTimeBounds)],
}

impl<'a> ComposeInput<'a> {
    pub fn new(
        text: &'a str,
        source: Option<&'a SourceContext>,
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
            source,
            findings: findings.value(),
            schema,
            deadline,
            limits,
            window: None,
            failure_observer: None,
            provider_diagnostics: None,
        })
    }

    #[must_use]
    pub fn with_failure_observer(mut self, observer: &'a dyn Fn(ComposeCallFailure)) -> Self {
        self.failure_observer = Some(observer);
        self
    }

    #[must_use]
    pub const fn provider_diagnostics(&self) -> Option<&ProviderCallDiagnostics> {
        self.provider_diagnostics
    }

    #[must_use]
    pub fn text(&self) -> &'a str {
        self.window.as_ref().map_or(self.text, |window| {
            window
                .span
                .slice(self.text)
                .expect("window follows sentence boundaries")
        })
    }

    /// The offset of the window text in the source's UTF-8 bytes.
    #[must_use]
    pub fn text_start(&self) -> u32 {
        self.window.as_ref().map_or(0, |window| window.span.start())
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
        self.source
    }

    #[must_use]
    pub fn window_findings(&self) -> &'a [DetectedSpan] {
        self.window
            .as_ref()
            .map_or(self.findings.as_slice(), |window| window.findings)
    }

    #[must_use]
    pub fn carried_entities(&self) -> &'a [DetectedSpan] {
        self.window.as_ref().map_or(&[], |window| window.entities)
    }

    #[must_use]
    pub fn carried_times(&self) -> &'a [(u32, AssertionTimeBounds)] {
        self.window.as_ref().map_or(&[], |window| window.times)
    }

    pub fn verify_citation(
        &self,
        citation: CitationRef,
    ) -> Result<VerifiedCitation<'a>, ComposeReason> {
        if let Some(window) = &self.window {
            let visible = match citation {
                CitationRef::Finding(id) => {
                    self.local_finding(id) || window.entities.iter().any(|entity| entity.id == id)
                }
                CitationRef::Text(span) => self.local_span(span),
            };
            if !visible {
                return Err(ComposeReason::MalformedCitation);
            }
        }
        citation
            .verify(self.findings, self.text)
            .map_err(|_| ComposeReason::MalformedCitation)
    }

    pub fn verify_local_citation(
        &self,
        citation: CitationRef,
    ) -> Result<VerifiedCitation<'a>, ComposeReason> {
        let verified = self.verify_citation(citation)?;
        if !self.local_span(verified.span())
            || verified
                .finding()
                .is_some_and(|row| !self.local_finding(row.id))
        {
            return Err(ComposeReason::MalformedCitation);
        }
        Ok(verified)
    }

    fn local_finding(&self, id: SpanId) -> bool {
        self.window_findings()
            .binary_search_by_key(&id, |row| row.id)
            .is_ok()
    }

    fn local_span(&self, span: Span) -> bool {
        self.window.as_ref().is_none_or(|window| {
            span.start() >= window.span.start() && span.end() <= window.span.end()
        })
    }

    #[must_use]
    pub const fn schema(&self) -> &'a AssertionSchema {
        self.schema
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
        self.check_window()?;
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
                let result = if duplicates.contains(&candidate.id()) {
                    Err(ComposeReason::DuplicateIdentity)
                } else {
                    self.check_candidate(candidate)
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

    fn check_window(&self) -> Result<(), ComposeFailure> {
        let Some(window) = &self.window else {
            return Ok(());
        };
        if window.entities.len() > MAX_CARRIED_ENTITIES || window.times.len() > MAX_CARRIED_TIMES {
            return Err(ComposeFailure::LimitExceeded);
        }
        window
            .span
            .slice(self.text)
            .map_err(|_| ComposeFailure::InvalidOutput)?;
        if window.entities.iter().any(|entity| {
            entity.span.end() > window.span.start()
                || self.findings.get(entity.id) != Some(entity)
                || self.schema.detection_labels().kind(entity.label) != Some(LabelGroupKind::Entity)
        }) {
            return Err(ComposeFailure::InvalidOutput);
        }
        Ok(())
    }

    fn check_candidate(&self, candidate: &AssertionCandidate) -> Result<(), ComposeReason> {
        let parts = candidate.parts();
        if parts.schema_generation != self.schema.schema_generation_id() {
            return Err(ComposeReason::SchemaMismatch);
        }
        self.verify_local_citation(parts.span)?;
        if let Some(predicate) = &parts.predicate {
            self.check_predicate(predicate)?;
        }
        for field in candidate.fields() {
            let value = field.value();
            match value {
                CandidateSlot::Entity(entity) => self.check_entity(entity.reference)?,
                CandidateSlot::Time(time) => {
                    let malformed =
                        || ComposeReason::MalformedTimeAt(TimeRejectionPath::for_field("span"));
                    let span = time
                        .citation()
                        .map(|citation| {
                            let verified = self
                                .verify_local_citation(citation)
                                .map_err(|_| malformed())?;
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
                        self.verify_local_citation(citation)?;
                    }
                }
            }
            if let CandidateSlot::Quantity { value, .. } = value {
                self.check_quantity(value)?;
            }
        }
        for step in &parts.attribution {
            if let Some(span) = step.span {
                self.verify_local_citation(span)?;
            }
            if let CandidateAttributionAgent::Entity(reference) = &step.agent {
                self.check_entity(*reference)?;
            }
        }
        for target in candidate.references() {
            match target {
                CandidateRef::Local(0) => return Err(ComposeReason::InvalidReference),
                CandidateRef::Carried(id)
                    if !self
                        .carried_times()
                        .iter()
                        .any(|(carried, _)| *carried == id) =>
                {
                    return Err(ComposeReason::InvalidReference);
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn check_entity(&self, entity: CandidateEntityRef) -> Result<(), ComposeReason> {
        if let CandidateEntityRef::Finding(id) = entity {
            let citation = self.verify_citation(CitationRef::Finding(id))?;
            if !citation.finding().is_some_and(|finding| {
                self.schema.detection_labels().kind(finding.label) == Some(LabelGroupKind::Entity)
            }) {
                return Err(ComposeReason::MalformedCitation);
            }
        }
        Ok(())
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
            self.verify_local_citation(citation)?;
        }
        let parts = quantity.parts();
        if let Some(citation) = parts.spans.unit {
            if self.verify_local_citation(citation)?.text() != parts.unit.text.as_ref() {
                return Err(ComposeReason::MalformedQuantity);
            }
        }
        if let Some(CandidateQuantityOf::Entity(entity)) = &parts.of {
            self.check_entity(*entity)?;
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
}
