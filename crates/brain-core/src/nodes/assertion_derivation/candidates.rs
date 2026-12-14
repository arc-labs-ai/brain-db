use thiserror::Error;

use super::{
    check_count, check_window_failures, sort_ordinals, ComposeDisposition, ComposeReceiptRow,
    ComposeRows, ComposeWindowFailure, DerivationError, DetectionLabelId, DetectionLabels,
    MAX_DERIVATION_CANDIDATES, MAX_DETECTED_SPANS,
};
use super::{TimeRejectionPath, MAX_TIME_PROPOSALS};
use crate::nodes::assertion::{
    AssertionError, AssertionLiteral, FactType, Modality, Polarity, Quantity, SlotRole, SourceRole,
    MAX_FACT_TEXT_SPANS, MAX_QUANTITIES,
};
use crate::time::{Span, SpanError, TimeExpression};
use crate::PredicateId;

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
            if !row.score.is_finite() {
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
#[derive(Clone, Debug, PartialEq)]
pub struct DetectedSpans(DetectFindings);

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
        let mut findings = Vec::new();
        let mut previous = None;
        let mut ordinal = 0;
        for DetectedMatch { label, span, score } in matches {
            let id = SpanId(ordinal);
            if labels.get(label).is_none() {
                return Err(DerivationError::UnknownLabel(id));
            }
            if !score.is_finite() {
                return Err(DerivationError::InvalidScore(id));
            }
            span.slice(text)
                .map_err(|cause| DerivationError::FindingCitation { id, cause })?;
            let key = finding_key(span, label);
            if previous != Some(key) {
                findings.push(DetectedSpan {
                    id,
                    label,
                    span,
                    score,
                });
                previous = Some(key);
                ordinal += 1;
            }
        }
        Ok(Self(DetectFindings(findings.into_boxed_slice())))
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
    pub fn into_findings(self) -> DetectFindings {
        self.0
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
    #[error("the structured expression and its citation must quote the same span")]
    MismatchedTimeQuote,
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CandidateQuantity {
    value: f64,
    amount: CitationRef,
    unit: Option<CitationRef>,
    of: Option<CitationRef>,
    approximate: bool,
}

#[derive(Debug, Error)]
pub enum QuantityInputError {
    #[error(transparent)]
    Citation(#[from] CitationError),
    #[error(transparent)]
    Quantity(#[from] AssertionError),
}

impl CandidateQuantity {
    pub fn new(
        value: f64,
        amount: CitationRef,
        unit: Option<CitationRef>,
        of: Option<CitationRef>,
        approximate: bool,
    ) -> Result<Self, ComposeReason> {
        if !value.is_finite() {
            return Err(ComposeReason::MalformedQuantity);
        }
        Ok(Self {
            value,
            amount,
            unit,
            of,
            approximate,
        })
    }

    pub fn verify(
        &self,
        findings: &DetectedSpans,
        text: &str,
    ) -> Result<Quantity, QuantityInputError> {
        let span =
            |citation: CitationRef| citation.verify(findings, text).map(VerifiedCitation::span);
        Ok(Quantity::new(
            self.value,
            span(self.amount)?,
            self.unit.map(span).transpose()?,
            self.of.map(span).transpose()?,
            self.approximate,
        )?)
    }

    pub fn citations(&self) -> impl Iterator<Item = CitationRef> {
        [Some(self.amount), self.unit, self.of]
            .into_iter()
            .flatten()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CandidatePredicate {
    Declared { id: PredicateId, surface: Span },
    Unresolved { surface: Span },
}

#[derive(Clone, Debug, PartialEq)]
pub enum CandidateSlot {
    SpanId(SpanId),
    Literal {
        citation: CitationRef,
        value: AssertionLiteral,
    },
    Unresolved {
        citation: CitationRef,
    },
    SourceRole(SourceRole),
}

impl CandidateSlot {
    #[must_use]
    pub const fn citation(&self) -> Option<CitationRef> {
        match self {
            Self::SpanId(id) => Some(CitationRef::Finding(*id)),
            Self::Literal { citation, .. } | Self::Unresolved { citation } => Some(*citation),
            Self::SourceRole(_) => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CandidateRole {
    pub role: SlotRole,
    pub value: CandidateSlot,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProposedTimeUse {
    Event,
    ValidFrom,
    ValidUntil,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ProposedTime {
    Expression {
        expression: TimeExpression,
        use_as: ProposedTimeUse,
        quote: CitationRef,
    },
    BetweenAssertions {
        start: u32,
        end: u32,
        quote: CitationRef,
    },
    AfterAssertion {
        anchor: u32,
        quote: CitationRef,
    },
    ObservedAsOf,
    Unanchored {
        quote: CitationRef,
    },
}

impl ProposedTime {
    #[must_use]
    pub const fn citation(&self) -> Option<CitationRef> {
        match self {
            Self::Expression { quote, .. }
            | Self::BetweenAssertions { quote, .. }
            | Self::AfterAssertion { quote, .. }
            | Self::Unanchored { quote } => Some(*quote),
            Self::ObservedAsOf => None,
        }
    }

    pub fn verify_quote<'a>(
        &self,
        findings: &'a DetectedSpans,
        text: &'a str,
    ) -> Result<Option<VerifiedCitation<'a>>, CitationError> {
        let Some(citation) = self.citation() else {
            return Ok(None);
        };
        let verified = citation.verify(findings, text)?;
        if let Self::Expression { expression, .. } = self {
            if expression.quote() != verified.span() {
                return Err(CitationError::MismatchedTimeQuote);
            }
        }
        Ok(Some(verified))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
pub enum ComposeReason {
    #[error("candidate is malformed")]
    MalformedCandidate,
    #[error("citation is malformed")]
    MalformedCitation,
    #[error("time expression is malformed")]
    MalformedTime,
    #[error("time expression is malformed at {0}")]
    MalformedTimeAt(TimeRejectionPath),
    #[error("quantity is malformed")]
    MalformedQuantity,
    #[error("candidate exceeds its limit")]
    LimitExceeded,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AssertionCandidate {
    evidence: Box<[CitationRef]>,
    reporter: Option<CandidateSlot>,
    predicate: CandidatePredicate,
    fact_type: FactType,
    roles: Box<[CandidateRole]>,
    quantities: Box<[CandidateQuantity]>,
    polarity: Polarity,
    modality: Modality,
    times: Box<[ProposedTime]>,
}

impl AssertionCandidate {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        evidence: Vec<CitationRef>,
        reporter: Option<CandidateSlot>,
        predicate: CandidatePredicate,
        fact_type: FactType,
        mut roles: Vec<CandidateRole>,
        quantities: Vec<CandidateQuantity>,
        polarity: Polarity,
        modality: Modality,
        times: Vec<ProposedTime>,
    ) -> Result<Self, ComposeReason> {
        if evidence.len() > MAX_FACT_TEXT_SPANS
            || quantities.len() > MAX_QUANTITIES
            || roles.len() > usize::from(u16::MAX) + 1
            || times.len() > MAX_TIME_PROPOSALS
        {
            return Err(ComposeReason::LimitExceeded);
        }
        if evidence.is_empty() {
            return Err(ComposeReason::MalformedCitation);
        }
        roles.sort_unstable_by_key(|role| role.role);
        if roles.windows(2).any(|pair| pair[0].role == pair[1].role) {
            return Err(ComposeReason::MalformedCandidate);
        }
        Ok(Self {
            evidence: evidence.into_boxed_slice(),
            reporter,
            predicate,
            fact_type,
            roles: roles.into_boxed_slice(),
            quantities: quantities.into_boxed_slice(),
            polarity,
            modality,
            times: times.into_boxed_slice(),
        })
    }

    #[must_use]
    pub fn evidence(&self) -> &[CitationRef] {
        &self.evidence
    }

    #[must_use]
    pub const fn reporter(&self) -> Option<&CandidateSlot> {
        self.reporter.as_ref()
    }

    #[must_use]
    pub const fn predicate(&self) -> CandidatePredicate {
        self.predicate
    }

    #[must_use]
    pub const fn fact_type(&self) -> FactType {
        self.fact_type
    }

    #[must_use]
    pub fn roles(&self) -> &[CandidateRole] {
        &self.roles
    }

    #[must_use]
    pub fn quantities(&self) -> &[CandidateQuantity] {
        &self.quantities
    }

    #[must_use]
    pub const fn polarity(&self) -> Polarity {
        self.polarity
    }

    #[must_use]
    pub const fn modality(&self) -> Modality {
        self.modality
    }

    #[must_use]
    pub fn times(&self) -> &[ProposedTime] {
        &self.times
    }

    pub fn remap_time_references(&mut self, map: impl Fn(u32) -> u32) {
        for time in &mut self.times {
            match time {
                ProposedTime::Expression { expression, .. } => {
                    expression.remap_assertion_anchor(&map)
                }
                ProposedTime::BetweenAssertions { start, end, .. } => {
                    *start = map(*start);
                    *end = map(*end);
                }
                ProposedTime::AfterAssertion { anchor, .. } => *anchor = map(*anchor),
                ProposedTime::ObservedAsOf | ProposedTime::Unanchored { .. } => {}
            }
        }
    }

    pub fn citations(&self) -> impl Iterator<Item = CitationRef> + '_ {
        let surface = match self.predicate {
            CandidatePredicate::Declared { surface, .. }
            | CandidatePredicate::Unresolved { surface } => surface,
        };
        self.evidence
            .iter()
            .copied()
            .chain(std::iter::once(CitationRef::Text(surface)))
            .chain(self.reporter.iter().filter_map(CandidateSlot::citation))
            .chain(self.roles.iter().filter_map(|role| role.value.citation()))
            .chain(
                self.quantities
                    .iter()
                    .flat_map(CandidateQuantity::citations),
            )
            .chain(self.times.iter().filter_map(ProposedTime::citation))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum CandidateOutcome {
    Decoded(AssertionCandidate),
    Rejected(ComposeReason),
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
            CandidateOutcome::Rejected(reason) => ComposeDisposition::Rejected(reason),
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
                CandidateOutcome::Decoded(candidate) => candidate.roles().len(),
                CandidateOutcome::Rejected(_) => 0,
            })
            .sum();
        check_count("composed roles", role_count, limits.max_roles)?;
        sort_ordinals(&mut outcomes, |row| row.ordinal)?;
        Ok(Self {
            candidates: outcomes.into_boxed_slice(),
            window_failures: Box::default(),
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

    /// A finding counts as used when a decoded candidate cites its ID.
    pub fn receipt_rows(&self, findings: &DetectedSpans) -> Result<ComposeRows, DerivationError> {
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
                .map(ComposedCandidate::receipt_row)
                .collect(),
        )?
        .with_window_failures(self.window_failures.clone())
    }
}
