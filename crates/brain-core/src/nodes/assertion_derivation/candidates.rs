use thiserror::Error;

use super::{
    check_count, check_window_failures, sort_ordinals, AdmissionDiagnostic, ComposeDisposition,
    ComposeReceiptRow, ComposeRefusal, ComposeRows, ComposeWindowFailure, DerivationError,
    DetectFailure, DetectReceipt, DetectionLabelId, DetectionLabels, LabelGroupKind,
    SchemaGenerationId, StageState, MAX_DERIVATION_CANDIDATES, MAX_DETECTED_SPANS,
};
use super::{AnsweredQuestions, AssertionId, ContrastQuestions, FactFieldPath, ProposedTimeUse};
use crate::nodes::assertion::{MAX_QUANTITIES, MAX_SLOT_SPAN_BYTES};
use crate::nodes::{
    AssertionEntityType, AssertionKind, AssertionPredicate, AssertionTime, AttributionBasis,
    LinkKind, Modality, Polarity, QuantityUnit, QuantityValue, Question, Recurrence, StateProperty,
    StructuralSlot,
};
use crate::time::{Span, SpanError};

const MAX_TEXT_BYTES: usize = 4096;
const MAX_SLOT_FILLERS: usize = 4096;
const MAX_ATTRIBUTION: usize = 16;
const MAX_LINKS: usize = 32;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SpanId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetectedMatch {
    pub label: DetectionLabelId,
    pub span: Span,
    pub score: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetectedSpan {
    pub id: SpanId,
    pub label: DetectionLabelId,
    pub span: Span,
    pub score: f32,
}

fn finding_key(span: Span, label: DetectionLabelId) -> (u32, u32, DetectionLabelId) {
    (span.start(), span.end(), label)
}

/// Canonical receipt rows retain their original label ordinals.
#[derive(Clone, Debug, PartialEq)]
pub struct DetectFindings(Box<[DetectedSpan]>);

impl DetectFindings {
    pub fn new(rows: Vec<DetectedSpan>) -> Result<Self, DerivationError> {
        check_count("findings", rows.len(), MAX_DETECTED_SPANS)?;
        let mut previous = None;
        for (ordinal, row) in (0u32..).zip(&rows) {
            let key = finding_key(row.span, row.label);
            if row.id != SpanId(ordinal) || previous.is_some_and(|previous| previous >= key) {
                return Err(DerivationError::FindingOrder);
            }
            if !(0.0..=1.0).contains(&row.score) {
                return Err(DerivationError::InvalidScore(row.id));
            }
            previous = Some(key);
        }
        Ok(Self(rows.into_boxed_slice()))
    }

    #[must_use]
    pub fn as_slice(&self) -> &[DetectedSpan] {
        &self.0
    }
}

/// Findings grounded in the utterance and its active detection labels.
///
/// A span lying wholly inside a time expression or a quantity is a value, never
/// a referent: an entity-label finding covered by a time-expression or quantity
/// finding is not kept, whatever either score. A referent whose name contains a
/// value keeps its entity reading.
/// - Chat "Standup is at 9:30." with `9:30` scored as a named place and as a
///   date or time expression → only the time-expression finding.
/// - Transaction "The invoice was 420 EUR." with `420 EUR` scored as a named
///   thing and as a quantity → only the quantity finding.
/// - Sensor "Pump P-7 read 7 kPa." with `Pump P-7` a named thing and `7` a
///   quantity → both findings.
#[derive(Clone, Debug, PartialEq)]
pub struct DetectedSpans(DetectFindings, Option<DetectFailure>);

impl DetectedSpans {
    pub fn new(
        mut matches: Vec<DetectedMatch>,
        labels: &DetectionLabels,
        text: &str,
        limit: usize,
    ) -> Result<Self, DerivationError> {
        check_count("matches", matches.len(), limit.min(MAX_DETECTED_SPANS))?;
        matches.sort_unstable_by(|left, right| {
            finding_key(left.span, left.label)
                .cmp(&finding_key(right.span, right.label))
                .then_with(|| right.score.total_cmp(&left.score))
        });
        let mut checked = Vec::with_capacity(matches.len());
        let mut previous = None;
        for DetectedMatch { label, span, score } in matches {
            let id =
                SpanId(u32::try_from(checked.len()).map_err(|_| DerivationError::FindingOrder)?);
            if labels.get(label).is_none() {
                return Err(DerivationError::UnknownLabel(id));
            }
            if !(0.0..=1.0).contains(&score) {
                return Err(DerivationError::InvalidScore(id));
            }
            span.slice(text)
                .map_err(|cause| DerivationError::FindingCitation { id, cause })?;
            let key = finding_key(span, label);
            if previous != Some(key) {
                checked.push(DetectedMatch { label, span, score });
                previous = Some(key);
            }
        }
        let values = ValueSpans::new(&checked, labels);
        let findings: Vec<_> = checked
            .into_iter()
            .filter(|found| {
                labels.kind(found.label) != Some(LabelGroupKind::Entity)
                    || !values.covers(found.span)
            })
            .zip(0u32..)
            .map(
                |(DetectedMatch { label, span, score }, ordinal)| DetectedSpan {
                    id: SpanId(ordinal),
                    label,
                    span,
                    score,
                },
            )
            .collect();
        Ok(Self(DetectFindings(findings.into_boxed_slice()), None))
    }

    #[must_use]
    pub fn as_slice(&self) -> &[DetectedSpan] {
        self.0.as_slice()
    }

    #[must_use]
    pub fn get(&self, id: SpanId) -> Option<&DetectedSpan> {
        self.as_slice().get(id.0 as usize)
    }

    #[must_use]
    pub fn unavailable(self, reason: DetectFailure) -> Self {
        Self(DetectFindings(Box::default()), Some(reason))
    }

    #[must_use]
    pub fn into_receipt(self) -> DetectReceipt {
        match self.1 {
            Some(reason) => StageState::Failed(reason),
            None => StageState::Completed(self.0),
        }
    }

    #[must_use]
    pub fn into_findings(self) -> DetectFindings {
        self.0
    }
}

/// The time-expression and quantity spans of one detection, ordered by start,
/// each paired with the furthest end reached by it or an earlier span.
struct ValueSpans(Vec<(u32, u32)>);

impl ValueSpans {
    fn new(sorted: &[DetectedMatch], labels: &DetectionLabels) -> Self {
        let mut reach = 0;
        Self(
            sorted
                .iter()
                .filter(|found| {
                    matches!(
                        labels.kind(found.label),
                        Some(LabelGroupKind::TimeExpression | LabelGroupKind::Quantity)
                    )
                })
                .map(|found| {
                    reach = reach.max(found.span.end());
                    (found.span.start(), reach)
                })
                .collect(),
        )
    }

    /// Whether some value span starts at or before `span` and ends at or after it.
    fn covers(&self, span: Span) -> bool {
        let before = self.0.partition_point(|&(start, _)| start <= span.start());
        before > 0 && self.0[before - 1].1 >= span.end()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CitationRef {
    Finding(SpanId),
    Text(Span),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
pub enum CitationError {
    #[error("citation refers to unknown finding {0:?}")]
    UnknownFinding(SpanId),
    #[error(transparent)]
    Span(#[from] SpanError),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerifiedCitation<'a> {
    span: Span,
    finding: Option<&'a DetectedSpan>,
    text: &'a str,
}

impl<'a> VerifiedCitation<'a> {
    #[must_use]
    pub const fn span(self) -> Span {
        self.span
    }

    #[must_use]
    pub const fn finding(self) -> Option<&'a DetectedSpan> {
        self.finding
    }

    #[must_use]
    pub const fn text(self) -> &'a str {
        self.text
    }
}

impl CitationRef {
    pub fn verify<'a>(
        self,
        findings: &'a DetectedSpans,
        text: &'a str,
    ) -> Result<VerifiedCitation<'a>, CitationError> {
        let (span, finding) = match self {
            Self::Finding(id) => {
                let finding = findings.get(id).ok_or(CitationError::UnknownFinding(id))?;
                (finding.span, Some(finding))
            }
            Self::Text(span) => (span, None),
        };
        Ok(VerifiedCitation {
            span,
            finding,
            text: span.slice(text)?,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum CandidateRef {
    Local(u32),
    Carried(u32),
    Scoped(AssertionId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CandidateSourceRole {
    Creator,
    /// The one agent the content addresses: the single primary audience
    /// member, else the single other participant.
    Audience,
    Source,
    SegmentCreator,
    /// The organization the creator speaks for.
    Organization,
    /// The declared group the content addresses as its reader.
    AudienceGroup,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CandidateCitation {
    Quote(CitationRef),
    ResolvedQuote(CitationRef),
    Source(CandidateSourceRole),
    Inferred,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CandidatePredicate {
    pub sense: AssertionPredicate,
    pub citation: Option<CitationRef>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CandidateQuantityRef {
    pub assertion: CandidateRef,
    pub ordinal: u16,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CandidateQuantityOf {
    Entity(CandidateEntityRef),
    Role(Box<str>),
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CandidateQuantitySpans {
    pub value: Option<CitationRef>,
    pub unit: Option<CitationRef>,
    pub of: Option<CitationRef>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CandidateQuantity {
    parts: CandidateQuantityParts,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CandidateQuantityParts {
    pub value: QuantityValue,
    pub unit: QuantityUnit,
    pub property: Box<str>,
    pub of: Option<CandidateQuantityOf>,
    pub approximate: bool,
    pub subset_of: Option<CandidateQuantityRef>,
    pub inferred: bool,
    pub derived: bool,
    pub spans: CandidateQuantitySpans,
}

impl CandidateQuantity {
    pub fn new(parts: CandidateQuantityParts) -> Result<Self, ComposeReason> {
        let (low, high) = match &parts.value {
            QuantityValue::Value(value) => (value, value),
            QuantityValue::Range { low, high } => (low, high),
        };
        let ordered = QuantityValue::compare_decimals(low, high).is_ok_and(|order| !order.is_gt());
        if !ordered
            || parts
                .subset_of
                .is_some_and(|reference| usize::from(reference.ordinal) >= MAX_QUANTITIES)
        {
            return Err(ComposeReason::MalformedQuantity);
        }
        Ok(Self { parts })
    }

    #[must_use]
    pub const fn parts(&self) -> &CandidateQuantityParts {
        &self.parts
    }

    pub fn citations(&self) -> impl Iterator<Item = CitationRef> {
        let spans = self.parts.spans;
        [spans.value, spans.unit, spans.of].into_iter().flatten()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CandidateEntityRef {
    Finding(SpanId),
    Source(CandidateSourceRole),
    /// A referent the composer named, cited by a text span: either a role's
    /// quoted words carrying the composer's name for the one identifiable
    /// referent they denote (the entity's spelling is that resolved name), or
    /// an occurrence of a proper name the composer listed (the spelling is the
    /// cited text), with the referent label for its kind when one matches.
    ///
    /// - Chat "Our team standup is at 9:30" → quote `Our team standup`, name `team standup`.
    /// - Clinical note "Patient's lisinopril was stopped" → quote `Patient's lisinopril`,
    ///   name `lisinopril`.
    /// - Ticket "the payments-api connection-pool leak" → listed `payments-api`, kind `thing`.
    Named(NamedMention),
}

/// The text span a composer-named referent cites and the active referent
/// label for the kind the model gave, when one matches.
///
/// - Ticket "the payments-api connection-pool leak" → `span("payments-api"), label=thing`.
/// - Clinical note "Dr. Imani's follow-up plan" → `span("Dr. Imani"), label=person`.
/// - Chat "Our team standup is at 9:30" → `span("Our team standup"), label=None`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct NamedMention {
    pub span: Span,
    pub label: Option<DetectionLabelId>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CandidateEntity {
    pub reference: CandidateEntityRef,
    pub proposed_type: Option<AssertionEntityType>,
    pub unnamed: bool,
    resolved_name: Option<Box<str>>,
}

impl CandidateEntity {
    pub fn new(
        reference: CandidateEntityRef,
        proposed_type: Option<AssertionEntityType>,
        unnamed: bool,
    ) -> Self {
        Self {
            reference,
            proposed_type,
            unnamed,
            resolved_name: None,
        }
    }

    /// A role's quoted words naming one identifiable referent spelled `name`.
    pub fn named(
        quote: Span,
        name: &str,
        proposed_type: Option<AssertionEntityType>,
    ) -> Result<Self, ComposeReason> {
        let mut entity = Self::new(
            CandidateEntityRef::Named(NamedMention {
                span: quote,
                label: None,
            }),
            proposed_type,
            false,
        );
        entity.record_resolved_name(name)?;
        Ok(entity)
    }

    pub fn record_resolved_name(&mut self, name: &str) -> Result<(), ComposeReason> {
        check_text(name, MAX_SLOT_SPAN_BYTES)?;
        self.resolved_name = Some(name.into());
        Ok(())
    }

    #[must_use]
    pub fn resolved_name(&self) -> Option<&str> {
        self.resolved_name.as_deref()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CandidateSlot {
    Entity(CandidateEntity),
    Literal {
        text: Box<str>,
        citation: CandidateCitation,
    },
    Quantity {
        value: Box<CandidateQuantity>,
        citation: CandidateCitation,
    },
    Time(Box<ProposedTime>),
    Assertion {
        target: CandidateRef,
        citation: CandidateCitation,
    },
}

impl CandidateSlot {
    #[must_use]
    pub const fn citation(&self) -> Option<CitationRef> {
        match self {
            Self::Entity(CandidateEntity {
                reference: CandidateEntityRef::Finding(id),
                ..
            }) => Some(CitationRef::Finding(*id)),
            Self::Entity(CandidateEntity {
                reference: CandidateEntityRef::Named(named),
                ..
            }) => Some(CitationRef::Text(named.span)),
            Self::Literal { citation, .. }
            | Self::Quantity { citation, .. }
            | Self::Assertion { citation, .. } => match citation {
                CandidateCitation::Quote(citation) | CandidateCitation::ResolvedQuote(citation) => {
                    Some(*citation)
                }
                CandidateCitation::Source(_) | CandidateCitation::Inferred => None,
            },
            Self::Time(time) => time.citation(),
            Self::Entity(_) => None,
        }
    }

    fn allows(&self, slot: StructuralSlot) -> bool {
        use StructuralSlot::*;

        match self {
            Self::Entity(_) => matches!(
                slot,
                Subject
                    | Object
                    | Recipient
                    | Participant
                    | Origin
                    | Destination
                    | Location
                    | About
                    | Qualifiers
            ),
            Self::Literal { .. } => !matches!(slot, About | Time | Quantity),
            Self::Quantity { .. } => {
                matches!(slot, Object | Origin | Destination | Quantity | Qualifiers)
            }
            Self::Time(_) => matches!(slot, Time | Qualifiers),
            Self::Assertion { .. } => matches!(
                slot,
                Subject | Object | Content | Reason | Condition | Qualifiers
            ),
        }
    }

    fn remap_references(&mut self, map: &impl Fn(CandidateRef) -> CandidateRef) {
        match self {
            Self::Assertion { target, .. } => *target = map(*target),
            Self::Quantity { value, .. } => {
                if let Some(reference) = &mut value.parts.subset_of {
                    reference.assertion = map(reference.assertion);
                }
            }
            Self::Time(time) => time.usage.remap_reference(map),
            Self::Entity(_) | Self::Literal { .. } => {}
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CandidateRole {
    Slot {
        slot: StructuralSlot,
        value: CandidateSlot,
    },
    Content {
        value: CandidateSlot,
        question: Option<Question>,
    },
    Reason {
        value: CandidateSlot,
        purpose: Option<bool>,
    },
    Qualifier {
        label: Box<str>,
        value: CandidateSlot,
    },
}

impl CandidateRole {
    #[must_use]
    pub const fn slot(&self) -> StructuralSlot {
        match self {
            Self::Slot { slot, .. } => *slot,
            Self::Content { .. } => StructuralSlot::Content,
            Self::Reason { .. } => StructuralSlot::Reason,
            Self::Qualifier { .. } => StructuralSlot::Qualifiers,
        }
    }

    #[must_use]
    pub const fn value(&self) -> &CandidateSlot {
        match self {
            Self::Slot { value, .. }
            | Self::Content { value, .. }
            | Self::Reason { value, .. }
            | Self::Qualifier { value, .. } => value,
        }
    }

    fn value_mut(&mut self) -> &mut CandidateSlot {
        match self {
            Self::Slot { value, .. }
            | Self::Content { value, .. }
            | Self::Reason { value, .. }
            | Self::Qualifier { value, .. } => value,
        }
    }

    fn is_proposition(&self) -> bool {
        matches!(self.value(), CandidateSlot::Assertion { .. }) && self.slot().embeds_proposition()
    }

    fn validate(&self) -> Result<(), ComposeReason> {
        if !self.value().allows(self.slot()) {
            return Err(ComposeReason::InvalidSlot);
        }
        match self {
            Self::Slot {
                slot: StructuralSlot::Content | StructuralSlot::Reason | StructuralSlot::Qualifiers,
                ..
            } => Err(ComposeReason::InvalidSlot),
            Self::Qualifier { label, .. } => check_text(label, 256),
            _ => Ok(()),
        }?;
        if let CandidateSlot::Literal { text, .. } = self.value() {
            check_text(text, MAX_SLOT_SPAN_BYTES)?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProposedTime {
    value: AssertionTime,
    usage: ProposedTimeUse,
    citation: Option<CitationRef>,
}

impl ProposedTime {
    pub fn new(
        value: AssertionTime,
        usage: ProposedTimeUse,
        citation: Option<CitationRef>,
    ) -> Result<Self, ComposeReason> {
        if value.anchor().is_some() || value.span().is_some() != citation.is_some() {
            return Err(ComposeReason::MalformedTime);
        }
        Ok(Self {
            value,
            usage,
            citation,
        })
    }

    #[must_use]
    pub const fn value(&self) -> &AssertionTime {
        &self.value
    }

    #[must_use]
    pub const fn usage(&self) -> &ProposedTimeUse {
        &self.usage
    }

    #[must_use]
    pub const fn citation(&self) -> Option<CitationRef> {
        self.citation
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CandidateAttributionAgent {
    Entity(CandidateEntityRef),
    Literal(Box<str>),
    Source(CandidateSourceRole),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CandidateAttribution {
    pub agent: CandidateAttributionAgent,
    pub basis: AttributionBasis,
    pub span: Option<CitationRef>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CandidateLink {
    pub kind: LinkKind,
    pub target: CandidateRef,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum FactLinkKind {
    Ordinary,
    Proposition,
    QuantitySubset,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct FactLinkCitation {
    kind: FactLinkKind,
    target: CandidateRef,
    author: Option<CandidateRef>,
    path: FactFieldPath,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
pub enum ComposeReason {
    #[error("candidate is malformed")]
    MalformedCandidate,
    #[error("citation is malformed")]
    MalformedCitation,
    #[error("source quote was not found")]
    QuoteNotFound,
    #[error("source quote occurs more than once")]
    QuoteAmbiguous,
    #[error("predicate base form or definition is empty")]
    InvalidPredicate,
    #[error("fact source or relay is invalid")]
    InvalidSource,
    #[error("fact does not match the compose schema")]
    InvalidSchema,
    #[error("time expression is malformed")]
    MalformedTime,
    #[error("time expression is malformed at {0}")]
    MalformedTimeAt(FactFieldPath),
    #[error("quantity is malformed")]
    MalformedQuantity,
    #[error("candidate exceeds its limit")]
    LimitExceeded,
    #[error("candidate schema generation does not match the pinned schema")]
    SchemaMismatch,
    #[error("structural slot does not accept this filler")]
    InvalidSlot,
    #[error("candidate refers to context outside the window")]
    InvalidReference,
    #[error("candidate identity is duplicated in this window")]
    DuplicateIdentity,
    #[error("fact restates part of another fact's argument without a predicate of its own")]
    NounPhraseDecomposition,
    /// A derived memory denies values none of its sources deny: a summary
    /// narrating "the rent was lowered from $1,900 to $1,750" may not deny
    /// $1,900, which held until the change.
    #[error("derived fact denies a value no source denies")]
    UnsourcedDenial,
    /// The fact is only the turn's own conversational act (a greeting, thanks,
    /// a question asked, a farewell); the memory keeps the act, no statement
    /// or edge does.
    #[error("fact is the turn's own speech act")]
    SpeechAct,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AssertionCandidate {
    parts: Box<AssertionCandidateParts>,
    reference_paths: Vec<(CandidateRef, FactFieldPath)>,
    replaced_propositions: Vec<(CandidateRef, CandidateRole)>,
    fact_link_paths: Vec<FactLinkCitation>,
    carried_parents: Vec<(u32, FactFieldPath)>,
    explicitly_nested: bool,
    noun_phrase: Option<NounPhraseArguments>,
}

/// The quoted arguments of a noun-phrase internal fact: its whole quote lies
/// inside a quoted argument of another fact of the same memory and has no
/// wording outside its own arguments. Each argument records whether compose
/// evidence (a detected referent, a listed name or a role the composer named)
/// already names a referent inside it.
///
/// The text states no predicate for such a fact, so it is only an association
/// of its arguments. It stands only when two non-overlapping arguments each
/// name a referent; admission confirms the remaining arguments against the
/// names the space already knows.
///
/// - Flight log "Acme flight 12 landed", both names known → `Acme related_to flight 12` stands.
/// - Clinical note "The patient's left knee is swollen" → `patient has left knee` is refused.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NounPhraseArguments(Box<[(Span, bool)]>);

impl NounPhraseArguments {
    #[must_use]
    pub fn new(arguments: impl IntoIterator<Item = (Span, bool)>) -> Self {
        Self(arguments.into_iter().collect())
    }

    /// The argument spans compose evidence did not name.
    pub fn unnamed(&self) -> impl Iterator<Item = Span> + '_ {
        self.0
            .iter()
            .filter_map(|&(span, named)| (!named).then_some(span))
    }

    /// Whether two non-overlapping arguments each name a referent, counting
    /// an argument compose evidence named or one `names` confirms.
    pub fn joins_named_referents(&self, mut names: impl FnMut(Span) -> bool) -> bool {
        let named: Vec<(Span, bool)> = self
            .0
            .iter()
            .map(|&(span, named)| (span, named || names(span)))
            .collect();
        named
            .iter()
            .enumerate()
            .any(|(index, &(left, left_named))| {
                left_named
                    && named[index + 1..].iter().any(|&(right, right_named)| {
                        right_named && !(left.start() < right.end() && right.start() < left.end())
                    })
            })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AssertionCandidateParts {
    pub id: u32,
    pub text: Box<str>,
    pub span: CitationRef,
    pub kind: AssertionKind,
    pub predicate: Option<CandidatePredicate>,
    pub roles: Vec<CandidateRole>,
    pub circumstances: Vec<CandidateRole>,
    pub polarity: Polarity,
    pub modality: Modality,
    pub recurrence: Recurrence,
    /// The property of the subject whose value the object states, if any.
    pub property: Option<StateProperty>,
    pub attribution: Vec<CandidateAttribution>,
    pub links: Vec<CandidateLink>,
    pub nested: bool,
    pub schema_generation: SchemaGenerationId,
}

impl AssertionCandidate {
    pub fn new(parts: AssertionCandidateParts) -> Result<Self, ComposeReason> {
        if parts.id == 0 {
            return Err(ComposeReason::MalformedCandidate);
        }
        check_text(&parts.text, MAX_TEXT_BYTES)?;
        if parts.property.is_some() && parts.predicate.is_none() {
            return Err(ComposeReason::MalformedCandidate);
        }
        if parts.roles.len().saturating_add(parts.circumstances.len()) > MAX_SLOT_FILLERS
            || parts.attribution.len() > MAX_ATTRIBUTION
            || parts.links.len() > MAX_LINKS
        {
            return Err(ComposeReason::LimitExceeded);
        }
        for step in &parts.attribution {
            if let CandidateAttributionAgent::Literal(text) = &step.agent {
                check_text(text, MAX_TEXT_BYTES)?;
            }
        }
        let mut single_slots = [None; 4];
        let mut quantity_count = 0;
        for (is_circumstance, field) in parts
            .roles
            .iter()
            .map(|field| (false, field))
            .chain(parts.circumstances.iter().map(|field| (true, field)))
        {
            let slot = field.slot();
            if is_circumstance
                != matches!(
                    slot,
                    StructuralSlot::Location
                        | StructuralSlot::Time
                        | StructuralSlot::Reason
                        | StructuralSlot::Manner
                        | StructuralSlot::Condition
                        | StructuralSlot::Quantity
                )
                || (parts.predicate.is_some() && slot == StructuralSlot::About)
            {
                return Err(ComposeReason::InvalidSlot);
            }
            field.validate()?;
            if slot.is_single() && !field.is_proposition() {
                if single_slots.contains(&Some(slot)) {
                    return Err(ComposeReason::InvalidSlot);
                }
                let free = single_slots
                    .iter_mut()
                    .find(|slot| slot.is_none())
                    .ok_or(ComposeReason::InvalidSlot)?;
                *free = Some(slot);
            }
            if matches!(field.value(), CandidateSlot::Quantity { .. }) {
                quantity_count += 1;
            }
        }
        if quantity_count > MAX_QUANTITIES {
            return Err(ComposeReason::LimitExceeded);
        }
        Ok(Self {
            explicitly_nested: parts.nested,
            parts: Box::new(parts),
            reference_paths: Vec::new(),
            replaced_propositions: Vec::new(),
            fact_link_paths: Vec::new(),
            carried_parents: Vec::new(),
            noun_phrase: None,
        })
    }

    #[must_use]
    pub const fn parts(&self) -> &AssertionCandidateParts {
        &self.parts
    }

    #[must_use]
    pub const fn id(&self) -> u32 {
        self.parts.id
    }

    pub fn fields(&self) -> impl Iterator<Item = &CandidateRole> {
        self.parts.roles.iter().chain(&self.parts.circumstances)
    }

    #[must_use]
    pub fn filler_count(&self) -> usize {
        self.parts.roles.len() + self.parts.circumstances.len()
    }

    pub fn remap(&mut self, id: std::num::NonZeroU32, map: impl Fn(CandidateRef) -> CandidateRef) {
        self.parts.id = id.get();
        self.remap_references(map);
    }

    pub fn replace_links(&mut self, links: Vec<CandidateLink>) -> Result<(), ComposeReason> {
        if links.len() > MAX_LINKS {
            return Err(ComposeReason::LimitExceeded);
        }
        self.parts.links = links;
        Ok(())
    }

    pub fn replace_grounded_parts(
        &mut self,
        parts: AssertionCandidateParts,
    ) -> Result<(), ComposeReason> {
        self.parts = Self::new(parts)?.parts;
        Ok(())
    }

    /// Records a noun-phrase internal fact as an association of its arguments:
    /// the text states no predicate for it, so its composed predicate and
    /// property give way to [`AssertionPredicate::association`], citing no
    /// wording. Admission keeps it only when its arguments join two named
    /// referents.
    ///
    /// - Chat "Leah's bakery Rise and Crumb opened", composed as `Leah owns Rise and Crumb`
    ///   with property `business owned` → `Leah related_to Rise and Crumb`, no property.
    pub fn associate_noun_phrase(&mut self, arguments: NounPhraseArguments) {
        if let Some(predicate) = &mut self.parts.predicate {
            predicate.sense = AssertionPredicate::association();
            predicate.citation = None;
        }
        self.parts.property = None;
        self.noun_phrase = Some(arguments);
    }

    /// The arguments of a noun-phrase internal fact: an association admission
    /// keeps only when they join two named referents.
    #[must_use]
    pub fn noun_phrase(&self) -> Option<&NounPhraseArguments> {
        self.noun_phrase.as_ref()
    }

    /// Records the fact as denied: it is the value or alternative another
    /// fact of the memory replaces or corrects, so it never stands as a value
    /// its subject holds. Returns whether the fact was affirmed before.
    ///
    /// - Clinical note "Give 5 mg instead of 10 mg", `10 mg` composed affirmed → denied.
    /// - Ticket "Deploy from main, not from the release branch" → the release branch denied.
    pub fn deny(&mut self) -> bool {
        let affirmed = self.parts.polarity == Polarity::Positive;
        self.parts.polarity = Polarity::Negative;
        affirmed
    }

    pub fn mark_nested(&mut self) {
        self.parts.nested = true;
    }

    pub fn explicitly_nested(&self) -> bool {
        self.explicitly_nested
    }

    pub fn cite_carried_parent(&mut self, parent: u32, path: FactFieldPath) {
        self.carried_parents.push((parent, path));
    }

    pub fn carried_parents(&self) -> impl Iterator<Item = (u32, FactFieldPath)> + '_ {
        self.carried_parents.iter().copied()
    }

    pub fn bind_proposition(&mut self, field: CandidateRole) -> Result<(), ComposeReason> {
        field.validate()?;
        let CandidateSlot::Assertion { target, .. } = *field.value() else {
            return Err(ComposeReason::InvalidSlot);
        };
        let slot = field.slot();
        let fields = match slot {
            StructuralSlot::Content => &mut self.parts.roles,
            StructuralSlot::Condition | StructuralSlot::Reason => &mut self.parts.circumstances,
            _ => return Err(ComposeReason::InvalidSlot),
        };
        if fields.contains(&field) {
            return Ok(());
        }
        if fields.contains(&field) {
            return Ok(());
        }
        if let Some(existing) = fields.iter_mut().find(|existing| {
            existing.slot() == slot
                && matches!(existing.value(), CandidateSlot::Literal { .. })
                && existing.value().citation() == field.value().citation()
        }) {
            self.replaced_propositions
                .push((target, std::mem::replace(existing, field)));
            return Ok(());
        }
        if self.filler_count() >= MAX_SLOT_FILLERS {
            return Err(ComposeReason::LimitExceeded);
        }
        match slot {
            StructuralSlot::Content => self.parts.roles.push(field),
            _ => self.parts.circumstances.push(field),
        }
        Ok(())
    }

    pub fn cite_reference(&mut self, target: CandidateRef, path: FactFieldPath) {
        if !self.reference_paths.contains(&(target, path)) {
            self.reference_paths.push((target, path));
        }
    }

    pub fn reference_path(&self, target: CandidateRef) -> Option<FactFieldPath> {
        self.untyped_reference_path(target).or_else(|| {
            self.fact_link_paths.iter().find_map(|citation| {
                (citation.target == target && citation.author.is_none()).then_some(citation.path)
            })
        })
    }

    fn untyped_reference_path(&self, target: CandidateRef) -> Option<FactFieldPath> {
        self.reference_paths
            .iter()
            .find_map(|&(reference, path)| (reference == target).then_some(path))
    }

    pub fn cite_fact_link(
        &mut self,
        kind: FactLinkKind,
        target: CandidateRef,
        path: FactFieldPath,
    ) {
        self.cite_link(FactLinkCitation {
            kind,
            target,
            author: None,
            path,
        });
    }

    pub fn cite_inverse_proposition(&mut self, child: CandidateRef, path: FactFieldPath) {
        self.cite_link(FactLinkCitation {
            kind: FactLinkKind::Proposition,
            target: child,
            author: Some(child),
            path,
        });
    }

    fn cite_link(&mut self, citation: FactLinkCitation) {
        if !self.fact_link_paths.contains(&citation) {
            self.fact_link_paths.push(citation);
        }
    }

    pub fn fact_link_paths(
        &self,
        kind: FactLinkKind,
        target: CandidateRef,
    ) -> impl Iterator<Item = (Option<CandidateRef>, FactFieldPath)> + '_ {
        let mut paths = self
            .fact_link_paths
            .iter()
            .filter_map(move |citation| {
                (citation.kind == kind && citation.target == target)
                    .then_some((citation.author, citation.path))
            })
            .peekable();
        let untyped = if paths.peek().is_none() {
            self.untyped_reference_path(target).map(|path| (None, path))
        } else {
            None
        };
        paths.chain(untyped)
    }

    pub fn fact_link_targets(&self) -> impl Iterator<Item = (FactLinkKind, CandidateRef)> + '_ {
        self.parts
            .links
            .iter()
            .map(|link| (FactLinkKind::Ordinary, link.target))
            .chain(self.fields().filter_map(|field| {
                match field.value() {
                    CandidateSlot::Assertion { target, .. } if field.is_proposition() => {
                        Some((FactLinkKind::Proposition, *target))
                    }
                    CandidateSlot::Quantity { value, .. } => value
                        .parts
                        .subset_of
                        .map(|reference| (FactLinkKind::QuantitySubset, reference.assertion)),
                    _ => None,
                }
            }))
    }

    /// A refused edge preserves the fact and any literal evidence it replaced.
    pub fn discard_fact_link(&mut self, kind: FactLinkKind, target: CandidateRef) {
        match kind {
            FactLinkKind::Ordinary => self.parts.links.retain(|link| link.target != target),
            FactLinkKind::Proposition => {
                for fields in [&mut self.parts.roles, &mut self.parts.circumstances] {
                    fields.retain(|field| !field.is_proposition() || !matches!(
                        field.value(), CandidateSlot::Assertion { target: reference, .. } if *reference == target
                    ));
                }
                let mut replacements = std::mem::take(&mut self.replaced_propositions);
                for (_, field) in replacements.extract_if(.., |(reference, _)| *reference == target)
                {
                    let fields = if field.slot() == StructuralSlot::Content {
                        &mut self.parts.roles
                    } else {
                        &mut self.parts.circumstances
                    };
                    let covering_proposition =
                        fields.iter().find_map(|existing| match existing.value() {
                            CandidateSlot::Assertion { target, .. }
                                if existing.slot() == field.slot()
                                    && existing.value().citation() == field.value().citation() =>
                            {
                                Some(*target)
                            }
                            _ => None,
                        });
                    if let Some(target) = covering_proposition {
                        self.replaced_propositions.push((target, field));
                    } else if !fields.contains(&field) {
                        fields.push(field);
                    }
                }
                replacements.append(&mut self.replaced_propositions);
                self.replaced_propositions = replacements;
            }
            FactLinkKind::QuantitySubset => {
                for field in self
                    .parts
                    .roles
                    .iter_mut()
                    .chain(&mut self.parts.circumstances)
                {
                    if let CandidateSlot::Quantity { value, .. } = field.value_mut() {
                        if value
                            .parts
                            .subset_of
                            .is_some_and(|reference| reference.assertion == target)
                        {
                            value.parts.subset_of = None;
                        }
                    }
                }
            }
        }
    }

    /// An assertion link identifies a quantity only when the fact has a single quantity.
    pub fn bind_quantity_subset(&mut self, total: CandidateRef) -> Result<(), ComposeReason> {
        let mut quantities =
            self.parts
                .circumstances
                .iter_mut()
                .filter_map(|field| match field.value_mut() {
                    CandidateSlot::Quantity { value, .. } => Some(value),
                    _ => None,
                });
        let quantity = quantities.next().ok_or(ComposeReason::MalformedQuantity)?;
        if quantities.next().is_some() {
            return Err(ComposeReason::MalformedQuantity);
        }
        quantity.parts.subset_of = Some(CandidateQuantityRef {
            assertion: total,
            ordinal: 0,
        });
        Ok(())
    }

    pub fn remap_references(&mut self, map: impl Fn(CandidateRef) -> CandidateRef) {
        let parts = self.parts.as_mut();
        for field in parts.roles.iter_mut().chain(&mut parts.circumstances) {
            field.value_mut().remap_references(&map);
        }
        for link in &mut self.parts.links {
            link.target = map(link.target);
        }
        for (target, _) in &mut self.reference_paths {
            *target = map(*target);
        }
        for citation in &mut self.fact_link_paths {
            citation.target = map(citation.target);
            citation.author = citation.author.map(&map);
        }
        for (target, _) in &mut self.replaced_propositions {
            *target = map(*target);
        }
    }

    pub fn references(&self) -> impl Iterator<Item = CandidateRef> + '_ {
        self.parts
            .links
            .iter()
            .map(|link| link.target)
            .chain(self.fields().filter_map(|field| match field.value() {
                CandidateSlot::Assertion { target, .. } => Some(*target),
                CandidateSlot::Quantity { value, .. } => {
                    value.parts.subset_of.map(|reference| reference.assertion)
                }
                CandidateSlot::Time(time) => time.usage.target(),
                _ => None,
            }))
    }

    pub fn citations(&self) -> impl Iterator<Item = CitationRef> + '_ {
        std::iter::once(self.parts.span)
            .chain(
                self.parts
                    .predicate
                    .iter()
                    .filter_map(|predicate| predicate.citation),
            )
            .chain(self.fields().flat_map(|field| {
                let filler = field.value();
                let quantity = match filler {
                    CandidateSlot::Quantity { value, .. } => Some(value),
                    _ => None,
                };
                filler
                    .citation()
                    .into_iter()
                    .chain(quantity.into_iter().flat_map(|value| {
                        let entity = match value.parts.of {
                            Some(CandidateQuantityOf::Entity(CandidateEntityRef::Finding(id))) => {
                                Some(CitationRef::Finding(id))
                            }
                            _ => None,
                        };
                        value.citations().chain(entity)
                    }))
            }))
            .chain(self.parts.attribution.iter().flat_map(|step| {
                let agent = match step.agent {
                    CandidateAttributionAgent::Entity(CandidateEntityRef::Finding(id)) => {
                        Some(CitationRef::Finding(id))
                    }
                    _ => None,
                };
                step.span.into_iter().chain(agent)
            }))
    }
}

fn check_text(text: &str, limit: usize) -> Result<(), ComposeReason> {
    if text.len() > limit {
        return Err(ComposeReason::LimitExceeded);
    }
    if text.trim().is_empty() {
        return Err(ComposeReason::MalformedCandidate);
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
pub enum CandidateOutcome {
    Decoded(AssertionCandidate),
    Rejected(ComposeRefusal),
}

#[derive(Clone, Debug, PartialEq)]
pub struct ComposedCandidate {
    pub ordinal: u32,
    pub outcome: CandidateOutcome,
}

impl ComposedCandidate {
    #[must_use]
    pub const fn receipt_row(&self) -> ComposeReceiptRow {
        let outcome = match self.outcome {
            CandidateOutcome::Decoded(_) => ComposeDisposition::Decoded,
            CandidateOutcome::Rejected(reason) => ComposeDisposition::Refused(reason),
        };
        ComposeReceiptRow {
            ordinal: self.ordinal,
            outcome,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ComposedAssertions {
    candidates: Box<[ComposedCandidate]>,
    window_failures: Box<[ComposeWindowFailure]>,
    diagnostics: Box<[AdmissionDiagnostic]>,
    questions: AnsweredQuestions,
    contrast: ContrastQuestions,
    names: Box<[NamedMention]>,
    deictic: Box<[Span]>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ComposeLimits {
    pub max_candidates: usize,
    pub max_roles: usize,
}

impl ComposedAssertions {
    pub fn new(
        mut outcomes: Vec<ComposedCandidate>,
        limits: ComposeLimits,
    ) -> Result<Self, DerivationError> {
        check_count(
            "composed candidates",
            outcomes.len(),
            limits.max_candidates.min(MAX_DERIVATION_CANDIDATES),
        )?;
        let role_count = outcomes
            .iter()
            .map(|row| match &row.outcome {
                CandidateOutcome::Decoded(candidate) => candidate.filler_count(),
                CandidateOutcome::Rejected(_) => 0,
            })
            .sum();
        check_count("composed roles", role_count, limits.max_roles)?;
        sort_ordinals(&mut outcomes, |row| row.ordinal)?;
        Ok(Self {
            candidates: outcomes.into_boxed_slice(),
            window_failures: Box::default(),
            diagnostics: Box::default(),
            questions: AnsweredQuestions::default(),
            contrast: ContrastQuestions::default(),
            names: Box::default(),
            deictic: Box::default(),
        })
    }

    #[must_use]
    pub fn as_slice(&self) -> &[ComposedCandidate] {
        &self.candidates
    }

    #[must_use]
    pub fn into_candidates(self) -> Box<[ComposedCandidate]> {
        self.candidates
    }

    pub fn with_window_failures(
        mut self,
        failures: Box<[ComposeWindowFailure]>,
    ) -> Result<Self, DerivationError> {
        check_window_failures(&failures)?;
        self.window_failures = failures;
        Ok(self)
    }

    pub fn with_diagnostics(mut self, diagnostics: Box<[AdmissionDiagnostic]>) -> Self {
        self.diagnostics = diagnostics;
        self
    }

    #[must_use]
    pub fn diagnostics(&self) -> &[AdmissionDiagnostic] {
        &self.diagnostics
    }

    /// The questions the memory answers, proposed by the same compose call.
    #[must_use]
    pub fn with_questions(mut self, questions: AnsweredQuestions) -> Self {
        self.questions = questions;
        self
    }

    #[must_use]
    pub fn questions(&self) -> &AnsweredQuestions {
        &self.questions
    }

    /// The questions on subjects the memory does not mention, proposed by
    /// the same compose call.
    #[must_use]
    pub fn with_contrast(mut self, contrast: ContrastQuestions) -> Self {
        self.contrast = contrast;
        self
    }

    #[must_use]
    pub fn contrast(&self) -> &ContrastQuestions {
        &self.contrast
    }

    /// The proper names the same compose call marked, at most
    /// [`MAX_DETECTED_SPANS`] distinct spans in ascending span order.
    #[must_use]
    pub fn with_names(mut self, mut names: Vec<NamedMention>) -> Self {
        names.sort_unstable_by_key(|name| (name.span.start(), name.span.end(), name.label));
        names.dedup_by_key(|name| name.span);
        names.truncate(MAX_DETECTED_SPANS);
        self.names = names.into_boxed_slice();
        self
    }

    #[must_use]
    pub fn names(&self) -> &[NamedMention] {
        &self.names
    }

    /// The quoted spans the same compose call labelled as references to an
    /// agent of the utterance ("I", "you", "we" in any language), at most
    /// [`MAX_DETECTED_SPANS`] distinct spans in ascending order. A detected
    /// span inside one, or spelled the same, is never an entity of its own.
    #[must_use]
    pub fn with_deictic(mut self, mut spans: Vec<Span>) -> Self {
        spans.sort_unstable_by_key(|span| (span.start(), span.end()));
        spans.dedup();
        spans.truncate(MAX_DETECTED_SPANS);
        self.deictic = spans.into_boxed_slice();
        self
    }

    #[must_use]
    pub fn deictic(&self) -> &[Span] {
        &self.deictic
    }

    /// A finding counts as used when a decoded candidate cites its ID.
    pub fn receipt_rows(&self, findings: &DetectedSpans) -> Result<ComposeRows, DerivationError> {
        self.receipt_rows_refusing(findings, &[])
    }

    /// The compose rows with the compose refusals admission confirmed for
    /// decoded rows (a noun-phrase internal fact without two named referents).
    pub fn receipt_rows_refusing(
        &self,
        findings: &DetectedSpans,
        refused: &[(u32, ComposeRefusal)],
    ) -> Result<ComposeRows, DerivationError> {
        let mut used_ids = vec![false; findings.as_slice().len()];
        for row in self.as_slice() {
            if let CandidateOutcome::Decoded(candidate) = &row.outcome {
                for citation in candidate.citations() {
                    if let CitationRef::Finding(id) = citation {
                        if let Some(used) = used_ids.get_mut(id.0 as usize) {
                            *used = true;
                        }
                    }
                }
            }
        }
        let (used, unused) = findings
            .as_slice()
            .iter()
            .map(|finding| finding.id)
            .partition(|id| used_ids[id.0 as usize]);
        ComposeRows::new(
            used,
            unused,
            self.as_slice()
                .iter()
                .map(|row| {
                    let mut receipt = row.receipt_row();
                    if let Some((_, refusal)) =
                        refused.iter().find(|(ordinal, _)| *ordinal == row.ordinal)
                    {
                        receipt.outcome = ComposeDisposition::Refused(*refusal);
                    }
                    receipt
                })
                .collect(),
        )?
        .with_window_failures(self.window_failures.clone())
    }
}
