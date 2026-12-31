use brain_core::conflict_key::ResolutionTrace;
use brain_core::nodes::assertion_derivation::{
    AdmissionReason, AssertionSchema, AssertionSetRows, CandidateOutcome, CandidateSlot,
    ComposedAssertions, ComposedCandidate, DerivationAttemptContext, DerivationError,
    DerivationGeneration, DerivationKey, DetectedSpans, SchemaGenerationId,
};
use brain_core::nodes::{
    AssertionTimeBound, AssertionTimeBounds, CreatedAt, ReferenceTime, SourceContext,
};
use brain_core::time::Span;
use brain_core::NamespaceId;
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;

use crate::space_schema::SchemaRebuildTicket;
use crate::tables::entity_mention::TagGeneration;
use crate::tables::scope::RowScope;

/// Stage 3 borrows the same source and schema snapshot used by detection and composition.
pub struct AdmissionInput<'a> {
    identity: SpaceIdentity,
    scope: RowScope,
    attempt: &'a DerivationAttemptContext,
    text: &'a str,
    findings: &'a DetectedSpans,
    composed: &'a ComposedAssertions,
}

impl<'a> AdmissionInput<'a> {
    pub fn new(
        identity: SpaceIdentity,
        scope: RowScope,
        attempt: &'a DerivationAttemptContext,
        text: &'a str,
        findings: &'a DetectedSpans,
        composed: &'a ComposedAssertions,
    ) -> Result<Self, OwnerRefusal> {
        if scope.space() != identity.space()
            || scope.namespace().is_system()
            || attempt.key().memory_id().namespace() != scope.namespace()
        {
            return Err(OwnerRefusal::WrongScope);
        }
        Ok(Self {
            identity,
            scope,
            attempt,
            text,
            findings,
            composed,
        })
    }

    pub const fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub fn namespace(&self) -> NamespaceId {
        self.scope.namespace()
    }

    pub const fn scope(&self) -> RowScope {
        self.scope
    }

    pub fn verify_owner(
        &self,
        identity: SpaceIdentity,
        scope: RowScope,
        generation: SchemaGenerationId,
    ) -> Result<(), OwnerRefusal> {
        if self.identity != identity || self.scope != scope {
            return Err(OwnerRefusal::WrongScope);
        }
        if self.schema_generation_id() != generation {
            return Err(OwnerRefusal::StaleSchemaGeneration);
        }
        Ok(())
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

    pub fn created_at_for(&self, span: Span) -> Option<&'a CreatedAt> {
        self.source_context()?.created_at_for(span)
    }

    /// The time a cited span's relative expressions resolve against.
    pub fn reference_time_for(&self, span: Span) -> Option<ReferenceTime> {
        self.attempt.reference_time_for(span)
    }

    pub fn schema(&self) -> &'a AssertionSchema {
        self.attempt.schema()
    }

    pub fn schema_generation_id(&self) -> SchemaGenerationId {
        self.attempt.schema_generation_id()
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

/// A normalized time with a valid source citation can be carried into the next compose window.
pub fn preview_candidate_times<'a>(
    rows: &'a [ComposedCandidate],
    text: &'a str,
    findings: &'a DetectedSpans,
) -> impl DoubleEndedIterator<Item = (u32, AssertionTimeBounds)> + 'a {
    rows.iter().filter_map(move |row| {
        let CandidateOutcome::Decoded(candidate) = &row.outcome else {
            return None;
        };
        let time = candidate.parts().circumstances.iter().find_map(|field| {
            let CandidateSlot::Time(time) = field.value() else {
                return None;
            };
            Some(time)
        })?;
        let value = time.value();
        if let Some(citation) = time.citation() {
            if Some(citation.verify(findings, text).ok()?.span()) != value.span() {
                return None;
            }
        }
        value.validate_for_text(text).ok()?;
        let time = value.resolve(|_| None);
        let known = |bound| {
            matches!(
                bound,
                AssertionTimeBound::Known(_) | AssertionTimeBound::Uncertain(_)
            )
        };
        (known(time.start()) || known(time.end())).then_some((row.ordinal, time))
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
    trace: ResolutionTrace,
    /// The tag generation the preparing transaction keyed the space under:
    /// every keyed entry of the preparation is computed under it.
    tag_generation: TagGeneration,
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

    /// What the preparation's resolutions read and staged that an earlier
    /// memory may change, with the identity paths they took other than the
    /// exact name.
    pub const fn resolution_trace(&self) -> &ResolutionTrace {
        &self.trace
    }

    #[must_use]
    pub fn with_resolution_trace(mut self, trace: ResolutionTrace) -> Self {
        self.trace = trace;
        self
    }

    pub const fn ticket(&self) -> Option<&SchemaRebuildTicket> {
        self.ticket.as_ref()
    }

    /// The tag generation the preparation's keyed entries are computed
    /// under.
    pub const fn tag_generation(&self) -> TagGeneration {
        self.tag_generation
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
        schema_generation_id: input.schema_generation_id(),
        encoded,
    })
}

pub fn prepare_set(
    rows: AssertionSetRows,
    effects: PreparedAssertionEffects,
    ticket: Option<SchemaRebuildTicket>,
    tag_generation: TagGeneration,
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
        trace: ResolutionTrace::new(crate::space_derivation::MAX_RESULT_KEYS),
        tag_generation,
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
