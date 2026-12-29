//! Typed recall over one resident pin, with mandatory evidence ahead of ranked context.

use std::mem::{size_of, size_of_val};
use std::rc::Rc;
use std::sync::Arc;

use crate::executor::coverage_assembly::{
    execute_resolved_coverage, AssembleCoverage, CoverageAccess, CoverageError,
    CoverageInsufficiency, CoverageKey, CoverageLease, CoverageOutcome, CoveragePage,
    CoverageRequest, Envelope, PageCost, ProofBundle, RankedPool, SourceImage,
};
use crate::executor::{PageAccessError, PageBinding, QueryDeadline, QueryInterrupted};
use crate::plan::recall::{BindingOutcome, BoundRecall, RequiredIntent, SourceRequirement};
use crate::query::{
    read_error, refuse_required_rows, sort_by, source_at_version, validate_scoped_witness,
    AnswerDelivery, AnswerDeliveryFailure, AnswerDisposition, AnswerNegativeRule, AnswerProjector,
    AnswerProof, AnswerResolution, BranchId, FrontierReservation, IdentityType, InterpretationId,
    OperatorBudget, PullError, PulledRow, QueryFault, QueryStop, ReadDeclaration, ReadDomain,
    ReadFailure, ReadGrant, ReadOutcome, ReadStatus, RowConsumption, ScopedAnswerProofSource,
    Scratch, Table, VersionedRow, Witness, WorkBudget,
};

use super::required::binding_refusal;
use super::{
    PremiseUncertainty, PremiseWitness, RequiredCoverage, RequiredPremiseVerdict, RequiredPremises,
    RequiredResidentReadError, ResidentRecallRead,
};

pub type ResidentRankedContext<'read, 'pin, R> = Box<
    dyn FnOnce(
            &&'read ResidentRecallRead<'pin>,
            PageCost,
            &mut WorkBudget,
        ) -> Result<RankedPool<R>, QueryStop>
        + 'read,
>;
pub type ResidentProofPage<R> = CoveragePage<usize, usize, usize, R>;
type Assembly<'read, 'pin, R> = CoverageOutcome<
    &'read ResidentRecallRead<'pin>,
    usize,
    usize,
    usize,
    R,
    ResidentRankedContext<'read, 'pin, R>,
>;

/// Authorization and capacity supplied by the owner of the pinned read admission.
pub struct ResidentProofRequest {
    binding: PageBinding,
    grant: OperatorBudget,
    cap: PageCost,
    coverage: RequiredCoverage,
    interpretation: InterpretationId,
    negative: AnswerNegativeRule,
    include_source_text: bool,
}

impl ResidentProofRequest {
    pub fn new(
        binding: PageBinding,
        grant: OperatorBudget,
        cap: PageCost,
        coverage: RequiredCoverage,
        interpretation: InterpretationId,
        negative: AnswerNegativeRule,
    ) -> Self {
        Self {
            binding,
            grant,
            cap,
            coverage,
            interpretation,
            negative,
            include_source_text: false,
        }
    }

    #[must_use]
    pub fn with_source_text(mut self, include: bool) -> Self {
        self.include_source_text = include;
        self
    }
}

#[derive(Debug)]
pub enum ResidentProofPremise {
    Supported(Box<PremiseWitness>),
    Contradicted(Box<PremiseWitness>),
    Contested {
        affirmation: Box<PremiseWitness>,
        opposition: Box<PremiseWitness>,
    },
    Uncertain(PremiseUncertainty),
}

struct PremiseFinding {
    branch: BranchId,
    verdict: ResidentProofPremise,
    _memory: Option<FrontierReservation>,
}

pub enum ResidentProofDisposition<'a> {
    Answer(AnswerDisposition<'a>),
    Binding(&'a ReadStatus),
    Delivery(&'a CoverageError),
    Premise(BranchId, &'a ResidentProofPremise),
}

pub enum ResidentProofResult<'read, 'pin, 'plan, R> {
    Binding(ReadOutcome),
    Refused(CoverageError),
    Bound(Box<ResidentProofRead<'read, 'pin, 'plan, R>>),
}

impl<R> ResidentProofResult<'_, '_, '_, R> {
    pub fn disposition(&self) -> ResidentProofDisposition<'_> {
        match self {
            Self::Binding(outcome) => ResidentProofDisposition::Binding(outcome.status()),
            Self::Refused(error) => ResidentProofDisposition::Delivery(error),
            Self::Bound(result) => result.disposition(),
        }
    }
}

/// The continuation borrows the original admission. Its owner keeps the admission seat
/// and snapshot alive until it delivers the last page or drops this result.
pub struct ResidentProofRead<'read, 'pin, 'plan, R> {
    intent: &'plan Arc<RequiredIntent>,
    resolution: Option<AnswerResolution<'plan>>,
    premises: Scratch<PremiseFinding>,
    assembly: Assembly<'read, 'pin, R>,
    deadline: QueryDeadline,
}

impl<R> ResidentProofRead<'_, '_, '_, R> {
    pub fn execution(&self) -> Option<&ReadOutcome> {
        match &self.assembly {
            CoverageOutcome::Incomplete(CoverageError::RequiredRead { outcome, .. }) => {
                Some(outcome)
            }
            CoverageOutcome::Incomplete(_) => None,
            _ => self.page().map(CoveragePage::execution),
        }
    }

    /// The current page is the only source of proof payloads until final delivery.
    pub fn page_proofs(&self) -> impl Iterator<Item = &AnswerProof> + '_ {
        let proofs = self
            .resolution
            .as_ref()
            .map_or(&[][..], AnswerResolution::proofs);
        self.page()
            .into_iter()
            .flat_map(CoveragePage::required)
            .map(move |bundle| &proofs[*bundle.payload()])
    }

    pub fn premises(&self) -> impl Iterator<Item = (BranchId, &ResidentProofPremise)> {
        let live = self.live().is_ok();
        let delivered = live && matches!(self.assembly, CoverageOutcome::Final(_));
        let diagnostic = live
            && matches!(
                self.assembly,
                CoverageOutcome::Incomplete(CoverageError::RequiredRead { .. })
            );
        self.premises.iter().filter_map(move |finding| {
            (delivered
                || diagnostic && matches!(finding.verdict, ResidentProofPremise::Uncertain(_)))
            .then_some((finding.branch, &finding.verdict))
        })
    }

    pub fn delivery_insufficiency(&self) -> Option<CoverageInsufficiency> {
        match &self.assembly {
            CoverageOutcome::Insufficient { reason, .. } => Some(*reason),
            _ => None,
        }
    }

    pub fn page(&self) -> Option<&ResidentProofPage<R>> {
        self.live().ok()?;
        match &self.assembly {
            CoverageOutcome::Final(page)
            | CoverageOutcome::Pending { page, .. }
            | CoverageOutcome::Insufficient { page, .. } => Some(page),
            CoverageOutcome::Incomplete(_) => None,
        }
    }

    pub fn projected_proofs(&self) -> usize {
        self.resolution
            .as_ref()
            .map_or(0, |resolution| resolution.proofs().len())
    }

    pub fn pending(&self) -> bool {
        matches!(self.assembly, CoverageOutcome::Pending { .. })
    }

    pub fn disposition(&self) -> ResidentProofDisposition<'_> {
        let delivery = match &self.assembly {
            CoverageOutcome::Final(_) => AnswerDelivery::Complete,
            CoverageOutcome::Pending { .. } => AnswerDelivery::Pending,
            CoverageOutcome::Insufficient { reason, .. } => match reason {
                CoverageInsufficiency::ProofTooWide { .. } => {
                    AnswerDelivery::Failed(AnswerDeliveryFailure::BundleTooWide)
                }
                CoverageInsufficiency::UnmetWitnessRequirement => {
                    AnswerDelivery::Failed(AnswerDeliveryFailure::RequiredSource)
                }
            },
            CoverageOutcome::Incomplete(CoverageError::RequiredRead { outcome, .. }) => {
                return self.resolution.as_ref().map_or_else(
                    || ResidentProofDisposition::Binding(outcome.status()),
                    |resolution| {
                        ResidentProofDisposition::Answer(
                            resolution.disposition_checked(AnswerDelivery::Pending, self.live()),
                        )
                    },
                );
            }
            CoverageOutcome::Incomplete(error) => return ResidentProofDisposition::Delivery(error),
        };
        let resolution = self
            .resolution
            .as_ref()
            .expect("a packed page has a resolution");
        let disposition = resolution.disposition_checked(delivery, self.live());
        if delivery == AnswerDelivery::Complete
            && matches!(
                disposition,
                AnswerDisposition::Complete(..)
                    | AnswerDisposition::SupportedAbstention(_)
                    | AnswerDisposition::Insufficient(crate::query::AnswerInsufficiency::NoMatch)
            )
        {
            for (branch, premise) in self.premises() {
                if !matches!(premise, ResidentProofPremise::Supported(_)) {
                    return ResidentProofDisposition::Premise(branch, premise);
                }
            }
        }
        ResidentProofDisposition::Answer(disposition)
    }

    fn live(&self) -> Result<(), QueryStop> {
        self.deadline.check().map_err(|error| match error {
            QueryInterrupted::Cancelled => QueryStop::Cancelled,
            QueryInterrupted::Deadline(_) => QueryStop::Deadline,
        })
    }
}

impl<'read, 'pin, R> ResidentProofRead<'read, 'pin, '_, R> {
    /// Consume the pending position with the owner's current authorization.
    #[must_use]
    pub fn resume(
        mut self: Box<Self>,
        binding: PageBinding,
        cap: PageCost,
        current_access: impl FnMut(&ResidentRecallRead<'pin>) -> Result<PageBinding, PageAccessError>,
    ) -> Box<Self> {
        if let CoverageOutcome::Pending { page, next } = self.assembly {
            drop(page);
            let request = CoverageRequest::new(self.intent, binding, cap, &self.deadline);
            self.assembly = next.resume(request, PinnedProofAccess(current_access));
        }
        self
    }
}

type RequiredSink<'a> =
    dyn FnMut(BranchId, PulledRow, &mut WorkBudget) -> Result<RowConsumption, ReadFailure> + 'a;

impl<'pin> ResidentRecallRead<'pin> {
    /// Execute a checked interpretation before any optional discovery uses the residual
    /// grant. The admitted read and its custody checks are reused on every page.
    pub fn execute_proof_recall<'read, 'plan, R>(
        &'read self,
        bound: &'plan BoundRecall,
        request: ResidentProofRequest,
        current_access: impl FnMut(&ResidentRecallRead<'pin>) -> Result<PageBinding, PageAccessError>,
        ranked: Option<ResidentRankedContext<'read, 'pin, R>>,
    ) -> ResidentProofResult<'read, 'pin, 'plan, R> {
        self.execute_proof_recall_with_root(
            bound,
            request,
            current_access,
            ranked,
            |intent, declaration, coverage, budget, consume| {
                self.execute_declared_required_claims(
                    intent,
                    declaration,
                    coverage,
                    budget,
                    consume,
                )
            },
        )
    }

    /// Resident row families provide their source while sharing the typed result driver.
    pub fn execute_proof_recall_with_root<'read, 'plan, R>(
        &'read self,
        bound: &'plan BoundRecall,
        request: ResidentProofRequest,
        current_access: impl FnMut(&ResidentRecallRead<'pin>) -> Result<PageBinding, PageAccessError>,
        ranked: Option<ResidentRankedContext<'read, 'pin, R>>,
        execute: impl FnOnce(
            &RequiredIntent,
            ReadDeclaration,
            RequiredCoverage,
            &mut WorkBudget,
            &mut RequiredSink<'_>,
        ) -> ReadOutcome,
    ) -> ResidentProofResult<'read, 'pin, 'plan, R> {
        let ResidentProofRequest {
            binding,
            grant,
            cap,
            coverage,
            interpretation,
            negative,
            include_source_text,
        } = request;
        let deadline = binding.deadline(self.deadline());
        let domain = binding.domain();
        if domain != ReadDomain::scoped(domain.scope(), self.scoped()) {
            return ResidentProofResult::Refused(QueryFault::ScopeMismatch.into());
        }
        let BindingOutcome::Bound(intent) = bound.outcome() else {
            let failure = binding_refusal(bound.outcome()).expect("binding has no exact root");
            let mut budget = match WorkBudget::new(
                grant.rows() as usize,
                grant.candidates() as usize,
                grant.bytes() as usize,
                deadline,
            ) {
                Ok(budget) => budget,
                Err(stop) => return ResidentProofResult::Refused(stop.into()),
            };
            return ResidentProofResult::Binding(refuse_required_rows(
                ReadDeclaration::new(domain, Box::new([])),
                &mut budget,
                failure,
            ));
        };
        let mut resolution = None;
        let mut verdicts = Scratch::default();
        let cut = deadline.expires_at();
        let output = execute_resolved_coverage(
            self,
            CoverageLease::new(cut, grant, size_of::<PageCost>()),
            CoverageRequest::new(intent, binding, cap, &deadline),
            PinnedProofAccess(current_access),
            |read, _, collector, budget| {
                let source = ScopedAnswerProofSource::new(domain.scope(), read.scoped());
                let (mut projector, declaration) =
                    AnswerProjector::new(intent, interpretation, domain, negative, budget)?;
                let mut premises = RequiredPremises::new(read, intent, budget)?;
                let outcome = if bound.record_as_of() == read.record_cutoff() {
                    execute(
                        intent,
                        declaration,
                        coverage,
                        budget,
                        &mut |branch, row, budget| {
                            premises.observe(branch, &row, budget)?;
                            Ok(projector.consume(branch, &row, &source, budget)?)
                        },
                    )
                } else {
                    refuse_required_rows(declaration, budget, ReadFailure::HistoryUnavailable)
                };

                let outcome = Rc::new(outcome);
                let observed = projector.finish_shared(Rc::clone(&outcome), budget);
                let exact = matches!(outcome.status(), ReadStatus::ExhaustedExact(_));
                resolution = Some(observed);
                let observed = resolution
                    .as_ref()
                    .expect("required resolution was recorded");
                if exact {
                    let selected =
                        SelectedSources::new(intent, observed, include_source_text, budget)?;
                    for branch in intent.answer_requirements().branches() {
                        if let Some(verdict) = premises.verdict(branch.id(), &outcome, budget) {
                            if matches!(
                                verdict,
                                RequiredPremiseVerdict::Uncertain(PremiseUncertainty::NoWitness)
                            ) && observed.branch_rows(branch.id()) == Some(0)
                            {
                                continue;
                            }
                            let finding = selected.premise(branch.id(), verdict, budget)?;
                            verdicts.push(finding, budget)?;
                        }
                    }
                    selected.collect(read, observed, collector, budget)?;
                } else {
                    for branch in intent.answer_requirements().branches() {
                        if let Some(RequiredPremiseVerdict::Uncertain(reason)) =
                            premises.verdict(branch.id(), &outcome, budget)
                        {
                            verdicts.push(
                                PremiseFinding {
                                    branch: branch.id(),
                                    verdict: ResidentProofPremise::Uncertain(reason),
                                    _memory: None,
                                },
                                budget,
                            )?;
                        }
                    }
                }
                Ok(outcome)
            },
            ranked,
        );
        ResidentProofResult::Bound(Box::new(ResidentProofRead {
            intent,
            resolution,
            premises: verdicts,
            assembly: output,
            deadline,
        }))
    }
}

struct PinnedProofAccess<A>(A);

impl<'pin, A> CoverageAccess<&ResidentRecallRead<'pin>> for PinnedProofAccess<A>
where
    A: FnMut(&ResidentRecallRead<'pin>) -> Result<PageBinding, PageAccessError>,
{
    fn binding(&mut self, pin: &&ResidentRecallRead<'pin>) -> Result<PageBinding, PageAccessError> {
        (self.0)(pin)
    }

    fn witness(
        &mut self,
        pin: &&ResidentRecallRead<'pin>,
        witness: Witness,
        budget: &mut WorkBudget,
    ) -> Result<(), CoverageError> {
        if witness.row().kind == IdentityType::Memory {
            return self.optional_source(pin, witness.row(), budget);
        }
        Ok(validate_scoped_witness(
            pin.scoped(),
            witness.row().scope,
            witness,
            budget,
        )?)
    }

    fn optional_source(
        &mut self,
        pin: &&ResidentRecallRead<'pin>,
        source: VersionedRow,
        budget: &mut WorkBudget,
    ) -> Result<(), CoverageError> {
        source_at_version(pin.scoped(), source, &mut ReadGrant::new(budget)?)?
            .ok_or(QueryFault::InvalidVersion)?;
        Ok(())
    }
}

struct SelectedSource {
    version: VersionedRow,
    excerpt: bool,
    encoded: Option<SourceImage>,
}

/// Page-local source images are shared across incidences and across retained bundles.
struct SelectedSources {
    sources: Table<SelectedSource>,
    witnesses: Table<Witness>,
}

impl SelectedSources {
    fn new(
        intent: &RequiredIntent,
        resolution: &AnswerResolution<'_>,
        include_source_text: bool,
        budget: &mut WorkBudget,
    ) -> Result<Self, CoverageError> {
        let mut selected = Self {
            sources: Table::default(),
            witnesses: Table::default(),
        };
        let requirements = intent.answer_requirements();
        for proof in resolution.proofs() {
            budget.charge(1)?;
            let branch = requirements
                .branch(proof.branch())
                .ok_or(QueryFault::BranchContract)?;
            for &witness in proof.coordinates() {
                budget.charge(1)?;
                if branch.premise().is_some()
                    && witness_index(&selected.witnesses, witness, budget)?.is_none()
                {
                    let hash = selected.witnesses.hash([witness]);
                    selected.witnesses.insert(hash, witness, budget)?;
                }
                let Some(version) = witness.source() else {
                    continue;
                };
                let occurrence = branch
                    .occurrences()
                    .iter()
                    .find(|item| item.occurrence() == witness.occurrence());
                budget.charge(branch.occurrences().len())?;
                let requirement = occurrence.ok_or(QueryFault::BranchContract)?.source();
                let excerpt =
                    include_source_text || requirement == SourceRequirement::CitingExcerpt;
                let hash = selected.sources.hash([version]);
                if let Some(index) = selected.index(version, hash, budget)? {
                    selected.sources.get_mut(index).excerpt |= excerpt;
                } else {
                    selected.sources.insert(
                        hash,
                        SelectedSource {
                            version,
                            excerpt,
                            encoded: None,
                        },
                        budget,
                    )?;
                }
            }
        }
        Ok(selected)
    }

    fn index(
        &self,
        version: VersionedRow,
        hash: u64,
        budget: &mut WorkBudget,
    ) -> Result<Option<usize>, QueryStop> {
        let mut next = self.sources.head(hash);
        while let Some(index) = self.sources.next(&mut next, hash, budget)? {
            if self.sources.get(index).version == version {
                return Ok(Some(index));
            }
        }
        Ok(None)
    }

    fn premise(
        &self,
        branch: BranchId,
        verdict: RequiredPremiseVerdict<'_>,
        budget: &mut WorkBudget,
    ) -> Result<PremiseFinding, QueryStop> {
        use RequiredPremiseVerdict::{Contested, Contradicted, Supported, Uncertain};
        let mut selected = |witness: &PremiseWitness| {
            Ok::<_, QueryStop>(
                witness_index(&self.witnesses, witness.coordinate(), budget)?.is_some(),
            )
        };
        let (verdict, memory) = match verdict {
            Supported(witness) if selected(witness)? => {
                let memory = budget.reserve(size_of::<PremiseWitness>())?;
                (
                    ResidentProofPremise::Supported(Box::new(*witness)),
                    Some(memory),
                )
            }
            Contradicted(witness) if selected(witness)? => {
                let memory = budget.reserve(size_of::<PremiseWitness>())?;
                (
                    ResidentProofPremise::Contradicted(Box::new(*witness)),
                    Some(memory),
                )
            }
            Contested {
                affirmation,
                opposition,
            } if selected(affirmation)? && selected(opposition)? => {
                let memory = budget.reserve(2 * size_of::<PremiseWitness>())?;
                (
                    ResidentProofPremise::Contested {
                        affirmation: Box::new(*affirmation),
                        opposition: Box::new(*opposition),
                    },
                    Some(memory),
                )
            }
            Uncertain(reason) => (ResidentProofPremise::Uncertain(reason), None),
            _ => (
                ResidentProofPremise::Uncertain(PremiseUncertainty::Source),
                None,
            ),
        };
        Ok(PremiseFinding {
            branch,
            verdict,
            _memory: memory,
        })
    }

    fn collect(
        mut self,
        read: &ResidentRecallRead<'_>,
        resolution: &AnswerResolution<'_>,
        collector: &mut AssembleCoverage<'_, usize, usize, usize>,
        budget: &mut WorkBudget,
    ) -> Result<(), CoverageError> {
        let mut members = resolution
            .member_offsets()
            .iter()
            .copied()
            .enumerate()
            .peekable();
        let mut member = 0;
        let mut versions = Scratch::default();
        let mut images = Scratch::default();
        for (position, proof) in resolution.proofs().iter().enumerate() {
            if let Some((next_member, first)) = members.peek().copied() {
                if first == position {
                    member = next_member;
                    members.next();
                }
            }
            budget.charge(proof.coordinates().len().saturating_add(1))?;
            for version in proof
                .coordinates()
                .iter()
                .filter_map(|witness| witness.source())
            {
                versions.push(version, budget)?;
            }
            sort_by(&mut versions, |left, right| {
                budget.charge(1)?;
                Ok::<_, QueryStop>(
                    (left.id, left.recorded_from).cmp(&(right.id, right.recorded_from)),
                )
            })?;
            let mut previous = None;
            for &version in versions.iter() {
                budget.charge(1)?;
                if previous == Some(version) {
                    continue;
                }
                previous = Some(version);
                let hash = self.sources.hash([version]);
                let index = self
                    .index(version, hash, budget)?
                    .ok_or(QueryFault::SourceContract)?;
                let source = self.sources.get_mut(index);
                if source.encoded.is_none() {
                    source.encoded = Some(encode_source(read, version, source.excerpt, budget)?);
                }
                images.push(
                    source.encoded.as_ref().expect("source was encoded").clone(),
                    budget,
                )?;
            }
            let bytes = proof.delivery_bytes(budget)?;
            let _staging =
                budget.reserve(size_of_val(proof.coordinates()) + size_of_val(&*images))?;
            let bundle = ProofBundle::checked(
                CoverageKey::new(proof.branch(), member),
                position,
                proof.coordinates().into(),
                images.iter().cloned().collect(),
                Envelope::new(bytes, 0, budget, || position)?,
                budget,
            )?;
            collector
                .observe(bundle, budget)
                .map_err(|error| match error {
                    ReadFailure::Stopped(stop) => CoverageError::from(stop),
                    ReadFailure::Faulted(fault) => CoverageError::Fault(fault),
                    _ => CoverageError::from(QueryFault::SourceContract),
                })?;
            versions.clear();
            images.clear();
        }
        Ok(())
    }
}

fn witness_index(
    table: &Table<Witness>,
    witness: Witness,
    budget: &mut WorkBudget,
) -> Result<Option<usize>, QueryStop> {
    let hash = table.hash([witness]);
    let mut offset = table.head(hash);
    while let Some(index) = table.next(&mut offset, hash, budget)? {
        if *table.get(index) == witness {
            return Ok(Some(index));
        }
    }
    Ok(None)
}

fn encode_source(
    read: &ResidentRecallRead<'_>,
    version: VersionedRow,
    excerpt: bool,
    budget: &mut WorkBudget,
) -> Result<SourceImage, PullError> {
    let mut grant = ReadGrant::new(budget)?;
    if version.kind != IdentityType::Memory {
        return Err(QueryFault::InvalidVersion.into());
    }
    let (expected, metadata) = read
        .scoped()
        .required_source(brain_core::MemoryId::from_be_bytes(version.id), &mut grant)
        .map_err(read_error)?
        .filter(|(expected, _)| expected.recorded_from() == version.recorded_from)
        .ok_or(QueryFault::InvalidVersion)?;
    let text = if excerpt {
        Some(
            read.reopen_source_text(expected, &mut grant)
                .map_err(|error| match error {
                    RequiredResidentReadError::Read(error) => read_error(error),
                    _ => QueryFault::SourceRead.into(),
                })?
                .ok_or(QueryFault::InvalidVersion)?,
        )
    } else {
        None
    };
    let _temporary = grant.into_reservation();
    let stamp = version.recorded_from;
    let (wal, ordinal) = stamp.wal_order();
    let said_at = metadata.said_at_unix_nanos();
    let text_bytes = text.as_deref().map_or(&[][..], str::as_bytes);
    // The pinned source frame contains identity, publication, signed source time
    // and a presence tag plus length for the optional UTF-8 text image.
    let bytes = size_of_val(&version.id)
        + size_of_val(&stamp.recorded_at())
        + size_of_val(&wal)
        + size_of_val(&ordinal)
        + size_of::<u8>()
        + size_of_val(said_at.as_slice())
        + size_of::<u8>()
        + size_of::<u64>()
        + text_bytes.len();
    SourceImage::encode(version, bytes, budget, || {
        let mut image = Vec::with_capacity(bytes);
        image.extend_from_slice(&version.id);
        image.extend_from_slice(&stamp.recorded_at().to_be_bytes());
        image.extend_from_slice(&wal.to_be_bytes());
        image.extend_from_slice(&ordinal.to_be_bytes());
        image.push(u8::from(said_at.is_some()));
        if let Some(said_at) = said_at {
            image.extend_from_slice(&said_at.to_be_bytes());
        }
        image.push(u8::from(text.is_some()));
        image.extend_from_slice(&(text_bytes.len() as u64).to_be_bytes());
        image.extend_from_slice(text_bytes);
        image.into_boxed_slice()
    })
}
