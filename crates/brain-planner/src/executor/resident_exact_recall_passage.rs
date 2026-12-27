//! Publish whole required proof bundles through the passage delivery budget.

use brain_metadata::{read_status, ReportedStage};

use crate::executor::coverage_assembly::{CoverageError, PageCost};
use crate::executor::{PageAccessError, PageBinding};
use crate::plan::recall::{BindingOutcome, BoundRecall};
use crate::query::{
    AnswerDelivery, AnswerDisposition, AnswerInsufficiency, AnswerNegativeRule, IdentityType,
    IncompleteCause, InterpretationId, ReadDomain, ReadStatus,
};
use crate::retrieval::filters::read_created_at;

use super::premise::{Contradiction, PremiseState, Unknown};
use super::*;

#[cfg(feature = "proof-test-observer")]
type ProofObserver = dyn Fn(ServerRequestId, &ResidentProofResult<'_, '_, '_, ()>) + Send + Sync;

#[cfg(feature = "proof-test-observer")]
static PROOF_OBSERVER: std::sync::OnceLock<Box<ProofObserver>> = std::sync::OnceLock::new();

/// Observe the original proof execution in the synthetic native-listener test.
#[cfg(feature = "proof-test-observer")]
pub fn install_required_cue_proof_observer(
    observer: impl Fn(ServerRequestId, &ResidentProofResult<'_, '_, '_, ()>) + Send + Sync + 'static,
) -> bool {
    PROOF_OBSERVER.set(Box::new(observer)).is_ok()
}

pub struct RequiredPassages {
    pub hits: Vec<ResidentMemoryHit>,
    pub evidence: RecallEvidence,
    pub premise: PremiseCheck,
    pub complete: bool,
    pub residual: PageCost,
}

impl RequiredPassages {
    #[allow(clippy::too_many_arguments)]
    pub fn read<K: SubjectDataKeys>(
        space: &ResidentSpaceUse,
        (context, snapshot, read): (
            &ExecutionContext<'_>,
            &RecordsPhaseSnapshot<'_>,
            &ResidentRecallRead<'_>,
        ),
        bound: &BoundRecall,
        plan: &PhysicalPlan,
        slots: &RecallSlots,
        inputs: &ExactRecallInputs<'_>,
        (check, accepts, keys): (
            &CandidateCheck<'_>,
            &impl Fn(&MemoryMetadata) -> bool,
            &mut impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
        ),
    ) -> RecallResult<Self> {
        let BindingOutcome::Bound(intent) = bound.outcome() else {
            return Err(QueryExecutionError::InvalidRecallPlan);
        };
        let PhysicalPlan::Unary(hydrate) = plan else {
            return Err(QueryExecutionError::InvalidRecallPlan);
        };
        let PhysicalPlan::Unary(limit) = hydrate.input() else {
            return Err(QueryExecutionError::InvalidRecallPlan);
        };
        let UnaryOperator::Limit(limit) = limit.operator() else {
            return Err(QueryExecutionError::InvalidRecallPlan);
        };
        let salience = (inputs.salience_floor > 0.0)
            .then(|| RecallWeigher::open(read.transaction(), read.scope(), inputs))
            .transpose()?;
        let accepts_filtered_source = |row: &MemoryMetadata| {
            accepts(row)
                && check.admit(|| {
                    if let Some(filter) = inputs.source_time_filter {
                        let keys = inputs
                            .inventory_keys
                            .map(|keys| keys as &dyn SubjectDataKeys);
                        let created = read_created_at(read.transaction(), row, keys)
                            .map_err(ResidentSpaceRecordsError::from)?;
                        if !filter(created.as_ref()) {
                            return Ok(false);
                        }
                    }
                    if let Some(salience) = &salience {
                        return Ok(salience.weigh(row, false)?.is_some());
                    }
                    Ok(true)
                })
        };
        let filtered;
        let read = if inputs.source_time_filter.is_some() || salience.is_some() {
            filtered = space
                .admitted_recall_read(snapshot, inputs, &accepts_filtered_source, read.deadline())?
                .ok_or(QueryExecutionError::InvalidRecallPlan)?;
            &filtered
        } else {
            read
        };
        let grant = context.budget().ceiling();
        let limit = limit
            .get()
            .min(plan.budget().rows() as usize)
            .min(plan.budget().candidates() as usize);
        let bytes = plan.budget().bytes() as usize;
        let cap = PageCost::new(limit, limit, bytes);
        // The continuation remains inside this admitted invocation and borrows its pin.
        let request_id = inputs.trace_identity.map_or(0, |(_, request)| request.0);
        let transaction = inputs.trace_overlay.map(|overlay| {
            let mut identity = [0; 32];
            identity[..overlay.transaction_id.len()].copy_from_slice(&overlay.transaction_id);
            let start = overlay.transaction_id.len();
            let frontier = overlay.frontier.to_be_bytes();
            identity[start..start + frontier.len()].copy_from_slice(&frontier);
            identity
        });
        let bind = |read: &ResidentRecallRead<'_>| {
            PageBinding::new(
                ReadDomain::scoped(context.scope(), read.scoped()),
                inputs.proof_authorization,
                transaction,
                request_id,
            )
            .with_expiry(read.deadline().expires_at())
        };
        let binding = bind(read);
        let coverage = coverage(read);
        let request = ResidentProofRequest::new(
            binding,
            grant,
            cap,
            coverage,
            InterpretationId::new(request_id),
            AnswerNegativeRule::ScopedAbsence,
        )
        .with_source_text(inputs.include_text);
        let result = read.execute_proof_recall::<()>(
            bound,
            request,
            |pin| {
                context.check().map_err(|_| PageAccessError::Revoked)?;
                Ok(bind(pin))
            },
            None,
        );
        #[cfg(feature = "proof-test-observer")]
        if let Some(observer) = PROOF_OBSERVER.get() {
            observer(ServerRequestId(request_id), &result);
        }
        let mut status = proof_status(&result);
        let required = match &result {
            ResidentProofResult::Bound(result) => Some(result.as_ref()),
            _ => None,
        };
        let page = required.and_then(ResidentProofRead::page);
        let complete = page.is_some()
            && required.is_some_and(|result| {
                !result.pending() && result.delivery_insufficiency().is_none()
            });
        let reserved = page.map_or(0, |page| page.used().sources());
        let projected = required.map_or(0, ResidentProofRead::projected_proofs);
        let asked = slots
            .subjects()
            .iter()
            .filter_map(|subject| subject.entity().resolved().copied())
            .collect();
        let mut premise = resident_premise(asked, &result, complete, coverage);
        let mut hits = Vec::with_capacity(reserved);
        let mut evidence = RecallEvidence::default();
        let mut published = complete;
        if let (Some(required), Some(page)) = (required, page) {
            let mut render = || -> RecallResult<_> {
                let weigher = RecallWeigher::open(read.transaction(), read.scope(), inputs)?;
                let mut keys = RecallKeys::new(keys);
                for image in page.sources() {
                    let version = image.version();
                    let id = MemoryId::from_be_bytes(version.id);
                    let mut budget = read.cursor_budget(0, usize::MAX);
                    let (_, row) = read
                        .scoped()
                        .required_source(id, &mut budget)
                        .map_err(ResidentSpaceRecordsError::from)?
                        .filter(|(actual, _)| actual.recorded_from() == version.recorded_from)
                        .ok_or(QueryExecutionError::InvalidRecallPlan)?;
                    let subject_keys = keys.for_subject(context, row.subject())?;
                    let text = if inputs.include_text {
                        let image = image.encoded();
                        let start = image
                            .len()
                            .checked_sub(row.text_size as usize)
                            .ok_or(QueryExecutionError::InvalidRecallPlan)?;
                        std::str::from_utf8(&image[start..])
                            .map_err(|_| QueryExecutionError::InvalidRecallPlan)?
                            .to_owned()
                    } else if !row.sealed_source_context().is_empty() {
                        space
                            .read_text(read.transaction(), &row, subject_keys)?
                            .ok_or(QueryExecutionError::InvalidRecallPlan)?
                    } else {
                        String::new()
                    };
                    let source = row
                        .open_source_context(Some(subject_keys), &text)
                        .map_err(ResidentSpaceRecordsError::from)?;
                    let speaker = source
                        .as_ref()
                        .and_then(SourceContext::creator)
                        .map(|creator| creator.name().to_owned());
                    let created_at = source.as_ref().and_then(SourceContext::created_at).cloned();
                    let attachments = source
                        .as_ref()
                        .map_or_else(Vec::new, |source| source.attachments().to_vec());
                    let weight = weigher
                        .weigh(&row, false)?
                        .ok_or(QueryExecutionError::InvalidRecallPlan)?;
                    hits.push(ResidentMemoryHit {
                        row_source: HitRowSource::Committed,
                        created_at,
                        assertion: None,
                        speaker,
                        attachments,
                        matched_statements: Vec::new(),
                        matched_question: None,
                        statement_supported: false,
                        row,
                        text: if inputs.include_text {
                            text
                        } else {
                            String::new()
                        },
                        ranking: FusedItem {
                            id: RankedItemId::Memory(id),
                            fused_score: 0.0,
                            contributing: Vec::new(),
                            rerank_score: None,
                        },
                        edges: None,
                        weight,
                        exchange: Vec::new(),
                        confidence: 0.0,
                    });
                }
                let witnesses = required
                    .page_proofs()
                    .flat_map(|proof| proof.coordinates().iter().copied())
                    .filter(|witness| {
                        witness.row().kind == IdentityType::Claim && witness.source().is_some()
                    });
                RecallEvidence::required(read, &mut hits, witnesses)
            };
            match render() {
                Ok(required_evidence) => evidence = required_evidence,
                Err(error) => {
                    context.check()?;
                    hits.clear();
                    published = false;
                    status = "passage_projection_stopped";
                    premise = PremiseCheck::of_required(
                        premise.asked().to_vec(),
                        PremiseState::Unknown(Unknown::ReadFault),
                        [],
                    );
                    tracing::debug!(error = %error, "required passage projection stopped");
                }
            }
        }
        let residual = if published {
            PageCost::new(
                limit - reserved,
                limit - reserved,
                bytes - page.expect("complete page").used().bytes(),
            )
        } else {
            PageCost::default()
        };
        tracing::debug!(
            request_id,
            required_branches_declared = intent.answer_requirements().branches().len(),
            coverage_reserved = reserved,
            proof_projected = projected,
            sources_published = hits.len(),
            exhausted_branches = required
                .and_then(ResidentProofRead::execution)
                .map_or(0, |execution| execution.exhausted_branches().len()),
            premise_source = "required",
            status,
            "recall required proof",
        );
        Ok(Self {
            hits,
            evidence,
            premise,
            residual,
            complete: published,
        })
    }
}

fn coverage(read: &ResidentRecallRead<'_>) -> RequiredCoverage {
    if read.record_cutoff().is_some() {
        return RequiredCoverage::HistoryUnavailable;
    }
    let Ok(status) = read_status(read.transaction()) else {
        return RequiredCoverage::Uncovered;
    };
    if [
        ReportedStage::Extraction,
        ReportedStage::EntityResolution,
        ReportedStage::StatementIndexing,
    ]
    .into_iter()
    .any(|stage| status.counts(stage).pending() != 0)
    {
        return RequiredCoverage::Unsettled;
    }
    if status.failed_writes() != 0 {
        return RequiredCoverage::Uncovered;
    }
    // Each reached branch still has to admit its row source and certify exact exhaustion.
    RequiredCoverage::Covered
}

fn resident_premise(
    asked: Vec<EntityId>,
    result: &ResidentProofResult<'_, '_, '_, ()>,
    delivered: bool,
    coverage: RequiredCoverage,
) -> PremiseCheck {
    let unknown = match result.disposition() {
        ResidentProofDisposition::Premise(_, ResidentProofPremise::Uncertain(reason)) => {
            match reason {
                PremiseUncertainty::Incomplete(
                    IncompleteCause::PendingOverlay | IncompleteCause::Unsettled,
                ) => Unknown::ExtractionPending,
                PremiseUncertainty::Fault | PremiseUncertainty::Source => Unknown::ReadFault,
                _ => Unknown::Unresolved,
            }
        }
        _ if coverage == RequiredCoverage::Unsettled => Unknown::ExtractionPending,
        _ => Unknown::Unresolved,
    };
    if delivered {
        if let ResidentProofResult::Bound(read) = result {
            let mut witnesses = Vec::new();
            let mut state = match result.disposition() {
                ResidentProofDisposition::Answer(AnswerDisposition::SupportedAbstention(_)) => {
                    PremiseState::NoEvidence
                }
                _ => PremiseState::Unknown(unknown),
            };
            for (_, verdict) in read.premises() {
                match verdict {
                    ResidentProofPremise::Supported(witness) => {
                        if matches!(state, PremiseState::Unknown(_)) {
                            state = PremiseState::Supported;
                        }
                        witnesses.push(**witness);
                    }
                    ResidentProofPremise::Contradicted(witness) => {
                        state = PremiseState::Contradicted(Contradiction::Denied);
                        witnesses.push(**witness);
                    }
                    ResidentProofPremise::Contested {
                        affirmation,
                        opposition,
                    } => {
                        state = PremiseState::Contested;
                        witnesses.extend([**affirmation, **opposition]);
                    }
                    ResidentProofPremise::Uncertain(_) => {
                        return PremiseCheck::of_required(
                            asked,
                            PremiseState::Unknown(unknown),
                            [],
                        );
                    }
                }
            }
            return PremiseCheck::of_required(asked, state, witnesses);
        }
    }
    PremiseCheck::of_required(asked, PremiseState::Unknown(unknown), [])
}

fn proof_status(result: &ResidentProofResult<'_, '_, '_, ()>) -> &'static str {
    fn read_status_label(status: &ReadStatus) -> &'static str {
        match status {
            ReadStatus::ExhaustedExact(_) => "exhausted_exact",
            ReadStatus::Approximate(_) => "approximate",
            ReadStatus::Incomplete(IncompleteCause::PendingOverlay) => "pending_overlay",
            ReadStatus::Incomplete(IncompleteCause::Unsettled) => "pending_publication",
            ReadStatus::Incomplete(_) => "incomplete",
            ReadStatus::Unbound => "unbound",
            ReadStatus::Ambiguous => "ambiguous",
            ReadStatus::HistoryUnavailable => "history_unavailable",
            ReadStatus::Cancelled => "cancelled",
            ReadStatus::Faulted(_) => "faulted",
        }
    }
    match result.disposition() {
        ResidentProofDisposition::Binding(status) => read_status_label(status),
        ResidentProofDisposition::Answer(AnswerDisposition::Complete(..)) => "complete",
        ResidentProofDisposition::Answer(AnswerDisposition::SupportedAbstention(_)) => {
            "scoped_absence"
        }
        ResidentProofDisposition::Answer(AnswerDisposition::Ambiguous(_)) => "ambiguous_values",
        ResidentProofDisposition::Answer(AnswerDisposition::Insufficient(reason)) => match reason {
            AnswerInsufficiency::Execution(status) => read_status_label(status),
            AnswerInsufficiency::Delivery(AnswerDelivery::Pending) => "delivery_pending",
            AnswerInsufficiency::Delivery(_) => "delivery_stopped",
            AnswerInsufficiency::NoMatch => "no_match",
            AnswerInsufficiency::Resolution(_) => "projection_stopped",
        },
        ResidentProofDisposition::Delivery(CoverageError::Stopped(_)) => "budget_stopped",
        ResidentProofDisposition::Delivery(_) => "delivery_fault",
        ResidentProofDisposition::Premise(..) => "premise_stopped",
    }
}

pub fn trace_discovery(outcome: &BindingOutcome, identity: Option<(&str, ServerRequestId)>) {
    let status = match outcome {
        BindingOutcome::RankedDiscovery => "unbound",
        BindingOutcome::Ambiguous(_) => "ambiguous",
        BindingOutcome::Stopped(_) => "binding_stopped",
        BindingOutcome::Unavailable(
            crate::plan::recall::BindingUnavailable::HistoricalVocabulary,
        ) => "history_unavailable",
        BindingOutcome::Unavailable(_) => "inventory_unavailable",
        BindingOutcome::Bound(_) => return,
    };
    if let Some((_, request)) = identity {
        tracing::debug!(
            request_id = request.0,
            required_branches_declared = 0_u64,
            coverage_reserved = 0_u64,
            proof_projected = 0_u64,
            premise_source = "discovery",
            status,
            "recall required proof",
        );
    }
}
