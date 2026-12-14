use std::future::Future;
use std::pin::Pin;
use std::time::Instant;

use brain_core::nodes::assertion_derivation::{
    AssertionSchema, CandidateOutcome, CandidatePredicate, ComposeFailure, ComposeLimits,
    ComposeReason, ComposedAssertions, ComposedCandidate, DerivationError, DetectFailure,
    DetectedMatch, DetectedSpans, DetectionLabels, SchemaGenerationId, MAX_DERIVATION_CANDIDATES,
};
use brain_core::nodes::source_context::SourceContext;
use brain_core::MemoryId;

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

pub struct ComposeInput<'a> {
    text: &'a str,
    source: Option<&'a SourceContext>,
    findings: &'a DetectedSpans,
    schema: &'a AssertionSchema,
    deadline: Instant,
    limits: ComposeStageLimits,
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
        })
    }

    #[must_use]
    pub const fn text(&self) -> &'a str {
        self.text
    }

    #[must_use]
    pub const fn source(&self) -> Option<&'a SourceContext> {
        self.source
    }

    #[must_use]
    pub const fn findings(&self) -> &'a DetectedSpans {
        self.findings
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
        for row in &mut candidates {
            if let CandidateOutcome::Decoded(candidate) = &row.outcome {
                if let Err(reason) = self.check_predicate(candidate.predicate()) {
                    row.outcome = CandidateOutcome::Rejected(reason);
                }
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

    fn check_predicate(&self, predicate: CandidatePredicate) -> Result<(), ComposeReason> {
        let surface = match predicate {
            CandidatePredicate::Declared { id, .. } if self.schema.predicate(id).is_none() => {
                return Err(ComposeReason::MalformedCandidate);
            }
            CandidatePredicate::Declared { surface, .. }
            | CandidatePredicate::Unresolved { surface } => surface,
        };
        surface
            .slice(self.text)
            .map_err(|_| ComposeReason::MalformedCitation)?;
        Ok(())
    }
}

pub trait ComposePort {
    /// One compose attempt makes at most one provider request for the memory.
    fn compose<'a>(
        &'a self,
        input: ComposeInput<'a>,
    ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>>;
}
