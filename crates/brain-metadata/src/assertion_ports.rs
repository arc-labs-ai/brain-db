#[path = "space_derivation/admission_graph.rs"]
mod admission_graph;

use brain_core::nodes::assertion::AssertionTime;
use brain_core::nodes::assertion_derivation::{
    AdmissionReason, AssertionSchema, AssertionSetRows, ComposedAssertions, ComposedCandidate,
    DerivationAttemptContext, DerivationError, DerivationGeneration, DerivationKey, DetectedSpans,
    SchemaGenerationId,
};
use brain_core::nodes::source_context::SourceContext;
use brain_core::NamespaceId;
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;

use crate::space_schema::SchemaRebuildTicket;

/// Stage 3 borrows the same source and schema snapshot used by detection and composition.
pub struct AdmissionInput<'a> {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    attempt: &'a DerivationAttemptContext,
    text: &'a str,
    findings: &'a DetectedSpans,
    composed: &'a ComposedAssertions,
}

impl<'a> AdmissionInput<'a> {
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        attempt: &'a DerivationAttemptContext,
        text: &'a str,
        findings: &'a DetectedSpans,
        composed: &'a ComposedAssertions,
    ) -> Result<Self, OwnerRefusal> {
        if namespace.is_system() || attempt.key().memory_id().namespace() != namespace {
            return Err(OwnerRefusal::WrongScope);
        }
        Ok(Self {
            identity,
            namespace,
            attempt,
            text,
            findings,
            composed,
        })
    }

    pub const fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub const fn namespace(&self) -> NamespaceId {
        self.namespace
    }

    pub const fn key(&self) -> DerivationKey {
        self.attempt.key()
    }

    pub const fn source_revision(&self) -> u64 {
        self.attempt.source_revision()
    }

    pub const fn source_context(&self) -> Option<&'a SourceContext> {
        self.attempt.source_context()
    }

    pub fn schema(&self) -> &'a AssertionSchema {
        self.attempt.schema()
    }

    pub const fn text(&self) -> &'a str {
        self.text
    }

    pub const fn findings(&self) -> &'a DetectedSpans {
        self.findings
    }

    pub const fn composed(&self) -> &'a ComposedAssertions {
        self.composed
    }
}

/// A candidate refused during admission cannot supply time to another candidate.
pub fn prepare_candidate_times(
    input: &AdmissionInput<'_>,
    check_admission: impl FnMut(u32, &AssertionTime) -> Result<(), AdmissionReason>,
) -> Vec<(u32, Result<AssertionTime, AdmissionReason>)> {
    admission_graph::ValidatedCandidateGraph::new(
        input.composed().as_slice(),
        input.text(),
        input.findings(),
    )
    .resolve_times(input.source_context(), check_admission)
}

/// Resolve candidate times for compose context. Admission still checks every candidate.
pub fn preview_candidate_times(
    rows: &[ComposedCandidate],
    text: &str,
    findings: &DetectedSpans,
    source: Option<&SourceContext>,
) -> impl DoubleEndedIterator<Item = (u32, brain_core::time::EventTime)> {
    admission_graph::ValidatedCandidateGraph::new(rows, text, findings)
        .resolve_times(source, |_, _| Ok(()))
        .into_iter()
        .filter_map(|(ordinal, time)| {
            let event = *time.ok()?.event_time();
            matches!(event, brain_core::time::EventTime::Resolved { .. })
                .then_some((ordinal, event))
        })
}

/// Encoded resolved entity and projection mutations for one assertion generation.
pub struct PreparedAssertionEffects {
    identity: SpaceIdentity,
    key: DerivationKey,
    source_revision: u64,
    schema_generation_id: SchemaGenerationId,
    encoded: Box<[u8]>,
}

/// A checked publication unit for one exact space and one source revision.
pub struct PreparedAssertionSet {
    rows: AssertionSetRows,
    effects: PreparedAssertionEffects,
    ticket: Option<SchemaRebuildTicket>,
}

impl PreparedAssertionSet {
    pub const fn identity(&self) -> SpaceIdentity {
        self.effects.identity
    }

    pub const fn rows(&self) -> &AssertionSetRows {
        &self.rows
    }

    pub const fn effects(&self) -> &PreparedAssertionEffects {
        &self.effects
    }

    pub const fn ticket(&self) -> Option<&SchemaRebuildTicket> {
        self.ticket.as_ref()
    }

    pub fn into_parts(
        self,
    ) -> (
        AssertionSetRows,
        PreparedAssertionEffects,
        Option<SchemaRebuildTicket>,
    ) {
        (self.rows, self.effects, self.ticket)
    }
}

impl PreparedAssertionEffects {
    pub fn encoded(&self) -> &[u8] {
        &self.encoded
    }
}

pub fn prepare_effects(
    input: &AdmissionInput<'_>,
    encoded: Box<[u8]>,
    max_bytes: usize,
) -> Result<PreparedAssertionEffects, OwnerRefusal> {
    if encoded.len() > max_bytes {
        return Err(OwnerRefusal::EffectsLimit);
    }
    Ok(PreparedAssertionEffects {
        identity: input.identity(),
        key: input.key(),
        source_revision: input.source_revision(),
        schema_generation_id: input.schema().schema_generation_id(),
        encoded,
    })
}

pub fn prepare_set(
    rows: AssertionSetRows,
    effects: PreparedAssertionEffects,
    ticket: Option<SchemaRebuildTicket>,
) -> Result<PreparedAssertionSet, OwnerRefusal> {
    if rows.key() != effects.key
        || rows.source_revision() != effects.source_revision
        || rows.schema_generation_id() != effects.schema_generation_id
    {
        return Err(OwnerRefusal::EffectsMismatch);
    }
    if ticket.as_ref().is_some_and(|ticket| {
        ticket.target() != rows.schema_generation_id()
            || ticket.memory_id() != rows.key().memory_id()
            || ticket.source_revision() != rows.source_revision()
    }) {
        return Err(OwnerRefusal::TicketMismatch);
    }
    Ok(PreparedAssertionSet {
        rows,
        effects,
        ticket,
    })
}

/// Preparation runs against the current owner transaction and its reservation.
pub trait ResolveAdmitPort {
    fn prepare(&self, input: AdmissionInput<'_>) -> Result<PreparedAssertionSet, OwnerRefusal>;
}

/// Replacement checks the live source, active schema, and reservation before
/// writes. A repeat of the active generation returns its committed LSN.
pub trait AssertionStore {
    fn replace(&mut self, set: PreparedAssertionSet) -> Result<ReplaceOutcome, OwnerRefusal>;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReplaceOutcome {
    Published {
        generation: DerivationGeneration,
        lsn: Lsn,
    },
    AlreadyPublished {
        generation: DerivationGeneration,
        lsn: Lsn,
    },
}

#[derive(Debug, thiserror::Error)]
pub enum OwnerRefusal {
    #[error("the derivation does not belong to this exact space")]
    WrongScope,
    #[error("the source memory is no longer active")]
    SourceNotActive,
    #[error("the source revision has changed")]
    StaleSourceRevision,
    #[error("the active schema generation has changed")]
    StaleSchemaGeneration,
    #[error("the derivation generation has been superseded")]
    StaleDerivationGeneration,
    #[error("the derivation reservation is no longer live")]
    ReservationExpired,
    #[error("invalid assertion or receipt rows: {0}")]
    InvalidRows(#[from] DerivationError),
    #[error("resolved projection effects exceed the publication limit")]
    EffectsLimit,
    #[error("resolved projection effects belong to a different assertion set")]
    EffectsMismatch,
    #[error("projection of admitted assertion {ordinal} was refused: {reason:?}")]
    Projection {
        ordinal: u32,
        reason: AdmissionReason,
    },
    #[error("the rebuild ticket belongs to a different assertion set")]
    TicketMismatch,
    #[error("assertion set publication failed: {0}")]
    Publication(#[source] Box<dyn std::error::Error + Send + Sync>),
}
