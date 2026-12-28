use std::collections::HashMap;
use std::future::poll_fn;
use std::task::Poll;
use std::time::Duration;

use brain_core::derivation_timing::{self, InFlight};
use brain_core::nodes::assertion_derivation::{
    nested_ordinals, AdmissionDiagnostic, AnsweredQuestions, ComposeWindowFailure,
    ContrastQuestions, NamedMention, PropositionLink, FOLLOWUP_COMPOSE_WINDOW, MAX_COMPOSE_WINDOWS,
    MAX_DETECTED_SPANS,
};
use futures_lite::future::or;
use futures_util::stream::{self, StreamExt};
use unicode_normalization::UnicodeNormalization;

use super::{
    windows::{contains, plan},
    *,
};

mod action_roles;
mod floor;
mod ground;
mod identity;

pub use action_roles::MisfiledObject;

use brain_core::nodes::assertion_derivation::COMPOSE_ORDINAL_STRIDE;

#[derive(Debug)]
pub struct ComposeWindowsError {
    reason: ComposeFailure,
    windows: Box<[ComposeWindowFailure]>,
}

impl ComposeWindowsError {
    #[must_use]
    pub const fn reason(&self) -> ComposeFailure {
        self.reason
    }

    #[must_use]
    pub fn into_parts(self) -> (ComposeFailure, Box<[ComposeWindowFailure]>) {
        (self.reason, self.windows)
    }

    /// The composition failed: no window was answered. Its reason is the
    /// first window's that names a fault, else a deferral, else a limit; a
    /// declined follow-up never names it.
    fn all_failed(failures: Vec<ComposeWindowFailure>) -> Self {
        let reason = failures
            .iter()
            .map(|row| row.reason)
            .find(|reason| {
                !matches!(
                    reason,
                    ComposeFailure::LimitExceeded
                        | ComposeFailure::Deferred
                        | ComposeFailure::Declined
                )
            })
            .or_else(|| {
                failures
                    .iter()
                    .any(|row| row.reason == ComposeFailure::Deferred)
                    .then_some(ComposeFailure::Deferred)
            })
            .unwrap_or(ComposeFailure::LimitExceeded);
        Self {
            reason,
            windows: failures.into_boxed_slice(),
        }
    }
}

impl From<ComposeFailure> for ComposeWindowsError {
    fn from(reason: ComposeFailure) -> Self {
        Self {
            reason,
            windows: Box::default(),
        }
    }
}

pub struct ExtractionPlan {
    pub compose: ComposeStageLimits,
    pub windows: ComposeWindowLimits,
    pub timeout: Duration,
}

#[derive(Clone, Copy)]
pub struct ExtractionObservation<'a> {
    pub timing: &'a Attempt,
    pub provider: &'a ProviderCallDiagnostics,
}

pub fn compose_outcome<T>(result: &Result<T, ComposeFailure>) -> Outcome {
    match result {
        Ok(_) => Outcome::Success,
        Err(ComposeFailure::Deferred) => Outcome::Deferred,
        Err(ComposeFailure::Deadline) => Outcome::Deadline,
        Err(_) => Outcome::Failed,
    }
}

fn detect_outcome<T>(result: &Result<T, DetectFailure>) -> Outcome {
    match result {
        Ok(_) => Outcome::Success,
        Err(DetectFailure::Deferred) => Outcome::Deferred,
        Err(DetectFailure::Deadline) => Outcome::Deadline,
        Err(_) => Outcome::Failed,
    }
}

type AttemptOutput = (
    StageOutput<DetectedSpans>,
    Result<StageOutput<ComposedAssertions>, ComposeWindowsError>,
);

/// Detection is polled alongside compose and only settled findings can inform a request.
/// The safety net and grounding wait for detection to settle, by its deadline at the latest.
pub async fn extract_assertions<F: Future<Output = ()>>(
    detector: Option<&dyn DetectPort>,
    detect: DetectInput<'_>,
    composer: &dyn ComposePort,
    origin: MemoryOrigin<'_>,
    settings: ExtractionPlan,
    sleep: impl Fn(Duration) -> F,
) -> Result<AttemptOutput, DetectFailure> {
    extract_assertions_observed(detector, detect, composer, origin, settings, sleep, None).await
}

pub async fn extract_assertions_observed<F: Future<Output = ()>>(
    detector: Option<&dyn DetectPort>,
    detect: DetectInput<'_>,
    composer: &dyn ComposePort,
    origin: MemoryOrigin<'_>,
    settings: ExtractionPlan,
    sleep: impl Fn(Duration) -> F,
    observation: Option<ExtractionObservation<'_>>,
) -> Result<AttemptOutput, DetectFailure> {
    extract(
        detector,
        detect,
        composer,
        origin,
        settings,
        sleep,
        observation,
        false,
    )
    .await
}

/// Compose a publishable derivation after detection, within the same attempt deadline.
pub async fn extract_with_settled_detection<F: Future<Output = ()>>(
    detector: Option<&dyn DetectPort>,
    detect: DetectInput<'_>,
    composer: &dyn ComposePort,
    origin: MemoryOrigin<'_>,
    settings: ExtractionPlan,
    sleep: impl Fn(Duration) -> F,
    observation: Option<ExtractionObservation<'_>>,
) -> Result<AttemptOutput, DetectFailure> {
    extract(
        detector,
        detect,
        composer,
        origin,
        settings,
        sleep,
        observation,
        true,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn extract<F: Future<Output = ()>>(
    detector: Option<&dyn DetectPort>,
    detect: DetectInput<'_>,
    composer: &dyn ComposePort,
    origin: MemoryOrigin<'_>,
    settings: ExtractionPlan,
    sleep: impl Fn(Duration) -> F,
    observation: Option<ExtractionObservation<'_>>,
    require_detection: bool,
) -> Result<AttemptOutput, DetectFailure> {
    let Some(deadline) = Instant::now().checked_add(settings.timeout) else {
        return Err(DetectFailure::LimitExceeded);
    };
    let detect_deadline = detect.deadline.min(deadline);
    let detect = DetectInput {
        deadline: detect_deadline,
        ..detect
    };
    let schema = detect.schema;
    let text = detect.text;
    let fallback = DetectInput {
        memory_id: detect.memory_id,
        text,
        schema,
        deadline,
        limits: detect.limits,
    }
    .complete(Vec::new())?;
    let timer = observation.map(|obs| obs.timing.start(Stage::Segment));
    let planned = plan(text, settings.windows);
    if let Some(timer) = timer {
        timer.finish(compose_outcome(&planned));
    }
    let windows = match planned {
        Ok(windows) => windows,
        Err(reason) => {
            return Ok((
                fallback.map_value(|value| value.unavailable(DetectFailure::LimitExceeded)),
                Err(reason.into()),
            ));
        }
    };
    let settled = OnceCell::new();
    let mut detection = detector.map(|detector| {
        let windows = &windows;
        let sleep = &sleep;
        Box::pin(async move {
            let timer = observation.map(|obs| obs.timing.start(Stage::Detect));
            let result = or(detect_windows(detector, detect, windows), async {
                sleep(detect_deadline.saturating_duration_since(Instant::now())).await;
                Err(DetectFailure::Deadline)
            })
            .await;
            if let Some(timer) = timer {
                timer.finish(detect_outcome(&result));
            }
            result
        })
    });
    if detection.is_none() {
        let _ = settled.set(Err(DetectFailure::Provider));
    }
    if require_detection {
        if let Some(job) = detection.take() {
            let _ = settled.set(Ok(job.await?));
        }
    }
    let output = {
        let input = ComposeInput::new(text, origin, &fallback, schema, deadline, settings.compose)
            .map_err(|_| DetectFailure::InvalidOutput)?;
        let mut compose = std::pin::pin!(compose_windows_until(
            composer,
            ComposeInput {
                detection: Some(&settled),
                planned: Some(&windows),
                observation,
                ..input
            },
            settings.windows,
            deadline,
            &sleep,
        ));
        poll_fn(|cx| {
            if let Some(job) = &mut detection {
                if let Poll::Ready(result) = job.as_mut().poll(cx) {
                    let _ = settled.set(result);
                    detection = None;
                }
            }
            compose.as_mut().poll(cx)
        })
        .await
    };
    drop(detection);
    let findings = match settled.into_inner() {
        Some(Ok(findings)) => findings,
        result => {
            let reason = result
                .and_then(Result::err)
                .unwrap_or(DetectFailure::Deadline);
            fallback.map_value(|findings| findings.unavailable(reason))
        }
    };
    Ok((findings, output))
}

async fn detect_windows(
    detector: &dyn DetectPort,
    input: DetectInput<'_>,
    windows: &[Span],
) -> Result<StageOutput<DetectedSpans>, DetectFailure> {
    if windows.is_empty() {
        return detector.detect(input).await;
    }
    let mut matches = Vec::new();
    let per_window = input.limits.max_group_windows / windows.len();
    for window in windows {
        let text = window
            .slice(input.text)
            .map_err(|_| DetectFailure::InvalidOutput)?;
        let remaining = input.limits.max_findings.saturating_sub(matches.len());
        let detected = detector
            .detect(DetectInput {
                text,
                limits: DetectLimits {
                    max_group_windows: per_window,
                    max_findings: remaining,
                },
                ..input
            })
            .await?;
        if detected.schema_generation_id() != input.schema.schema_generation_id() {
            return Err(DetectFailure::InvalidOutput);
        }
        for hit in detected.value().as_slice() {
            let span = Span::new(
                window.start() + hit.span.start(),
                window.start() + hit.span.end(),
            )
            .map_err(|_| DetectFailure::InvalidOutput)?;
            matches.push(DetectedMatch {
                label: hit.label,
                span,
                score: hit.score,
            });
        }
    }
    input.complete(matches)
}

/// Composes the memory window by window and grounds the facts. A
/// composition that files a party or place as an action's object while a
/// thing its words name fills no role ([`action_roles`]), or that leaves a
/// pro-form naming nothing ([`super::unresolved`]), is composed once more,
/// told which facts have that shape and which roles are unresolved; the
/// second composition commits when it decodes at least one fact and no fewer
/// than the first.
pub async fn compose_windows<F: Future<Output = ()>>(
    composer: &dyn ComposePort,
    input: ComposeInput<'_>,
    limits: ComposeWindowLimits,
    timeout: Duration,
    sleep: impl Fn(Duration) -> F,
) -> Result<StageOutput<ComposedAssertions>, ComposeWindowsError> {
    let deadline = Instant::now()
        .checked_add(timeout)
        .ok_or(ComposeFailure::LimitExceeded)?;
    compose_windows_until(composer, input, limits, deadline, &sleep).await
}

async fn compose_windows_until<F: Future<Output = ()>>(
    composer: &dyn ComposePort,
    input: ComposeInput<'_>,
    limits: ComposeWindowLimits,
    deadline: Instant,
    sleep: &impl Fn(Duration) -> F,
) -> Result<StageOutput<ComposedAssertions>, ComposeWindowsError> {
    let record = UnresolvedReferences::default();
    let first = compose_once(
        composer,
        ComposeInput {
            unresolved_record: Some(&record),
            ..input
        },
        limits,
        deadline,
        sleep,
    )
    .await?;
    let misfiled = action_roles::misfiled_objects(&input, first.value().as_slice());
    let first_count = record.count();
    let unresolved = record.take();
    if misfiled.is_empty() && unresolved.is_empty() {
        return Ok(first);
    }
    let again_record = UnresolvedReferences::default();
    let again = ComposeInput {
        misfiled: &misfiled,
        ..input
    }
    .with_unresolved_references(&unresolved);
    let again = ComposeInput {
        unresolved_record: Some(&again_record),
        ..again
    };
    let second = compose_once(composer, again, limits, deadline, sleep).await;
    let second_commits = second
        .as_ref()
        .is_ok_and(|second| action_roles::replaces(first.value(), second.value()));
    UnresolvedTally::of(first_count, second_commits.then(|| again_record.count())).emit();
    if misfiled.is_empty() {
        return Ok(settle_unresolved(first, second, unresolved.len()));
    }
    Ok(action_roles::settle(&input, first, second))
}

/// What one memory's further composition did with the roles its first
/// composition could not place, counted once per memory against the
/// composition that commits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct UnresolvedTally {
    reasked: usize,
    resolved: usize,
    refused_facts: usize,
}

impl UnresolvedTally {
    /// The tally of a memory whose first composition left `first` roles
    /// unplaced, and whose further composition, when it commits, left
    /// `committed_again`. Every role the committed composition leaves
    /// unplaced refused its fact.
    fn of(first: usize, committed_again: Option<usize>) -> Self {
        Self {
            reasked: first,
            resolved: committed_again.map_or(0, |again| first.saturating_sub(again)),
            refused_facts: committed_again.unwrap_or(first),
        }
    }

    fn emit(self) {
        for (outcome, count) in [
            (derivation_timing::UnresolvedProForm::Reasked, self.reasked),
            (
                derivation_timing::UnresolvedProForm::Resolved,
                self.resolved,
            ),
            (
                derivation_timing::UnresolvedProForm::FactRefused,
                self.refused_facts,
            ),
        ] {
            if count > 0 {
                derivation_timing::unresolved_pro_forms_add(outcome, count as u64);
            }
        }
        if self != Self::default() {
            tracing::debug!(
                target: "brain_extractors::compose_audit",
                reasked = self.reasked,
                resolved = self.resolved,
                refused_facts = self.refused_facts,
                "unresolved pro-forms settled",
            );
        }
    }
}

/// Which composition of a memory composed again for its unresolved
/// references commits: the second when it decodes at least one fact and no
/// fewer than the first, else the first. Either way, a role still unplaced
/// refused its fact when its composition decoded.
fn settle_unresolved<E>(
    first: StageOutput<ComposedAssertions>,
    second: Result<StageOutput<ComposedAssertions>, E>,
    unresolved: usize,
) -> StageOutput<ComposedAssertions> {
    match second
        .ok()
        .filter(|second| action_roles::replaces(first.value(), second.value()))
    {
        Some(second) => {
            tracing::debug!(
                target: "brain_extractors::compose_audit",
                unresolved,
                "a composition with unresolved references was composed again",
            );
            second
        }
        None => {
            tracing::debug!(
                target: "brain_extractors::compose_audit",
                unresolved,
                "a composition with unresolved references was composed again without a usable reply; the first commits",
            );
            first
        }
    }
}

async fn compose_once<F: Future<Output = ()>>(
    composer: &dyn ComposePort,
    input: ComposeInput<'_>,
    limits: ComposeWindowLimits,
    deadline: Instant,
    sleep: &impl Fn(Duration) -> F,
) -> Result<StageOutput<ComposedAssertions>, ComposeWindowsError> {
    if input.is_windowed() {
        return Err(ComposeFailure::InvalidOutput.into());
    }
    let planned;
    let windows = match input.planned {
        Some(windows) => windows,
        None => {
            planned = plan(input.text, limits)?;
            &planned
        }
    };
    let full = Span::new(
        0,
        input
            .text
            .len()
            .try_into()
            .map_err(|_| ComposeFailure::LimitExceeded)?,
    )
    .map_err(|_| ComposeFailure::InvalidOutput)?;
    // Windows are independent: each is composed from the memory and its own
    // span alone, so up to the composer's window parallelism are in flight at
    // once, each through the provider's call window. Requests start without
    // waiting for detection and carry the findings settled when each is sent.
    // Results merge in window order whatever order they answer in, so the
    // composition is the one a sequential pass over the same replies makes.
    let window_count = windows.len().max(1);
    let mut merged = Merged::new(input.limits.candidates);
    let mut completed = 0;
    let units = windows
        .iter()
        .copied()
        .chain(windows.is_empty().then_some(full))
        .enumerate();
    let in_flight = composer.window_parallelism().get().min(window_count);
    let timer = input
        .observation
        .map(|obs| obs.timing.start(Stage::Compose));
    let located_before = input
        .observation
        .map(|obs| obs.timing.sample(Stage::LocateValidate).elapsed);
    let call = |(index, span): (usize, Span)| {
        let unit = ComposeInput {
            window: (window_count > 1).then_some(span),
            ..input
        };
        async move {
            let reply = request(composer, unit, deadline, sleep, index, window_count).await;
            (index, span, reply)
        }
    };
    let mut outcome = Outcome::Skipped;
    // A declined window is answered with no facts: it is recorded, and its
    // memory settles on the windows answered.
    let mut record = |index: usize, span: Span, reply: Result<_, ComposeFailure>| {
        outcome = outcome.max(compose_outcome(&reply));
        match reply.and_then(|output: StageOutput<ComposedAssertions>| {
            merged.add(index as u32, output.into_value())
        }) {
            Ok(()) => completed += 1,
            Err(reason) => {
                if reason == ComposeFailure::Declined {
                    completed += 1;
                }
                merged.failures.push(ComposeWindowFailure {
                    window: index as u32,
                    span,
                    reason,
                });
            }
        }
    };
    if in_flight == 1 {
        for unit in units {
            let (index, span, reply) = call(unit).await;
            record(index, span, reply);
        }
    } else {
        let mut replies = std::pin::pin!(stream::iter(units).map(call).buffered(in_flight));
        while let Some((index, span, reply)) = replies.next().await {
            record(index, span, reply);
        }
    }
    if let (Some(timer), Some(observation), Some(located_before)) =
        (timer, input.observation, located_before)
    {
        let located = observation
            .timing
            .sample(Stage::LocateValidate)
            .elapsed
            .saturating_sub(located_before);
        timer.finish_excluding(outcome, located);
    }
    let can_recover = completed != 0
        || merged.failures.iter().any(|row| {
            matches!(
                row.reason,
                ComposeFailure::InvalidOutput | ComposeFailure::LimitExceeded
            )
        });
    if can_recover {
        // The safety net and grounding read the detector's findings, so they
        // wait for detection to settle, which it does by its own deadline.
        let waiting = input
            .observation
            .map(|obs| obs.timing.start(Stage::HintWait));
        detection_settled(input.detection).await;
        if let Some(waiting) = waiting {
            waiting.finish(Outcome::Success);
        }
        let findings = input.findings();
        let targets = uncovered(
            input.text,
            input.schema.detection_labels(),
            findings,
            &merged.rows,
        );
        if !targets.is_empty() {
            if input.observation.is_some() {
                derivation_timing::safety_net_run();
            }
            let followup = ComposeInput {
                followup: Some(Followup {
                    targets: &targets,
                    prior: &merged.rows,
                }),
                ..input
            };
            let result = request(
                composer,
                followup,
                deadline,
                sleep,
                window_count,
                window_count + 1,
            )
            .await;
            match result.and_then(|output| merged.add(window_count as u32, output.into_value())) {
                Ok(())
                    if merged
                        .rows
                        .iter()
                        .any(|row| matches!(row.outcome, CandidateOutcome::Decoded(_))) =>
                {
                    completed += 1
                }
                Ok(()) => {}
                Err(reason) => merged.failures.push(ComposeWindowFailure {
                    window: FOLLOWUP_COMPOSE_WINDOW,
                    span: full,
                    reason,
                }),
            }
        }
    }
    if completed == 0 {
        return Err(ComposeWindowsError::all_failed(merged.failures));
    }
    if let Err(reason) = merged.bind_carried_parents() {
        return Err(ComposeWindowsError::all_failed(vec![
            ComposeWindowFailure {
                window: FOLLOWUP_COMPOSE_WINDOW,
                span: full,
                reason,
            },
        ]));
    }
    let decoded = || {
        merged.rows.iter().filter_map(|row| match &row.outcome {
            CandidateOutcome::Decoded(candidate) => Some((row.ordinal, candidate)),
            CandidateOutcome::Rejected(_) => None,
        })
    };
    let modality = |ordinal: u32| {
        decoded()
            .find(|&(row, _)| row == ordinal)
            .map(|(_, candidate)| candidate.parts().modality)
    };
    let nested = nested_ordinals(
        decoded()
            .filter(|(_, candidate)| candidate.parts().nested)
            .map(|(ordinal, _)| ordinal),
        decoded().flat_map(|(parent, candidate)| {
            let parts = candidate.parts();
            let parent = (parent, parts.polarity, parts.modality);
            candidate
                .fields()
                .filter_map(move |field| match field.value() {
                    CandidateSlot::Assertion {
                        target: CandidateRef::Local(child),
                        ..
                    } if field.slot().embeds_proposition() => Some(PropositionLink::new(
                        parent,
                        field.slot(),
                        (*child, modality(*child)?),
                    )),
                    _ => None,
                })
        }),
    );
    for row in &mut merged.rows {
        if nested.contains(&row.ordinal) {
            if let CandidateOutcome::Decoded(candidate) = &mut row.outcome {
                candidate.mark_nested();
            }
        }
    }
    let findings = input.findings();
    let grounding = input.observation.map(|obs| obs.timing.start(Stage::Ground));
    let deictic = ground::Deixis::new(input.memory_text(), merged.deictic);
    let mut names: Vec<_> = merged
        .names
        .into_iter()
        .filter(|name| !deictic.covers(name.span))
        .collect();
    names.sort_unstable_by_key(|name| (name.span.start(), name.span.end(), name.label));
    ground::bind(
        &input,
        findings,
        &names,
        &deictic,
        &mut merged.rows,
        merged.limits.max_roles,
    );
    let grounded = ComposedAssertions::new(merged.rows, input.limits.candidates)
        .and_then(|value| value.with_window_failures(merged.failures.into_boxed_slice()))
        .map_err(|_| ComposeFailure::InvalidOutput);
    if let Some(grounding) = grounding {
        grounding.finish(compose_outcome(&grounded));
    }
    Ok(StageOutput {
        schema_generation_id: input.schema.schema_generation_id(),
        value: grounded?
            .with_diagnostics(merged.diagnostics.into_boxed_slice())
            .with_questions(merged.questions)
            .with_contrast(merged.contrast)
            .with_names(names)
            .with_deictic(deictic.into_spans()),
    })
}

/// Ready once `detection` holds its result. The detection future is polled
/// alongside composition by [`extract_assertions_observed`] on the same task,
/// so the wake that settles it also re-polls this wait.
async fn detection_settled(
    detection: Option<&OnceCell<Result<StageOutput<DetectedSpans>, DetectFailure>>>,
) {
    poll_fn(|_| {
        if detection.is_none_or(|cell| cell.get().is_some()) {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;
}

fn uncovered(
    text: &str,
    labels: &DetectionLabels,
    findings: &DetectedSpans,
    rows: &[ComposedCandidate],
) -> Vec<DetectedSpan> {
    let mut citations: Vec<_> = rows
        .iter()
        .filter_map(|row| match &row.outcome {
            CandidateOutcome::Decoded(candidate) => Some(candidate.citations()),
            CandidateOutcome::Rejected(_) => None,
        })
        .flatten()
        .filter_map(|citation| {
            citation
                .verify(findings, text)
                .ok()
                .map(VerifiedCitation::span)
        })
        .collect();
    citations.sort_unstable_by_key(|span| (span.start(), span.end()));
    let mut citations = citations.into_iter().peekable();
    let mut end = 0;
    findings
        .as_slice()
        .iter()
        .filter(|hit| {
            matches!(
                labels.kind(hit.label),
                Some(
                    LabelGroupKind::Entity
                        | LabelGroupKind::TimeExpression
                        | LabelGroupKind::Quantity
                )
            )
        })
        .filter(|hit| {
            while let Some(citation) = citations.next_if(|span| span.start() <= hit.span.start()) {
                end = end.max(citation.end());
            }
            end < hit.span.end()
        })
        .copied()
        .collect()
}

async fn request<F: Future<Output = ()>>(
    composer: &dyn ComposePort,
    input: ComposeInput<'_>,
    deadline: Instant,
    sleep: &impl Fn(Duration) -> F,
    window: usize,
    window_count: usize,
) -> Result<StageOutput<ComposedAssertions>, ComposeFailure> {
    // A window's composition is timed by its batch; the follow-up is its own
    // stage.
    let timer = input
        .observation
        .filter(|_| input.followup.is_some())
        .map(|obs| obs.timing.start(Stage::SafetyNet));
    let located_before = input
        .observation
        .map(|obs| obs.timing.sample(Stage::LocateValidate).elapsed);
    let _compose = input.observation.map(|_| InFlight::Compose.reserve(1));
    let started = Instant::now();
    if started >= deadline {
        if let Some(timer) = timer {
            timer.finish(Outcome::Deadline);
        }
        return Err(ComposeFailure::Deadline);
    }
    let diagnostics = input
        .failure_observer
        .map(|_| ProviderCallDiagnostics::new(input.memory_text()));
    let observed_input = ComposeInput {
        deadline,
        provider_diagnostics: diagnostics.as_ref().or_else(|| {
            input
                .observation
                .filter(|_| input.followup.is_none())
                .map(|obs| obs.provider)
        }),
        ..input
    };
    let generation = input.schema.schema_generation_id();
    let result = or(composer.compose(observed_input), async {
        sleep(deadline.saturating_duration_since(Instant::now())).await;
        Err(ComposeFailure::Deadline)
    })
    .await
    .and_then(|output| {
        if Instant::now() >= deadline {
            return Err(ComposeFailure::Deadline);
        }
        if output.schema_generation_id() != generation {
            return Err(ComposeFailure::InvalidOutput);
        }
        Ok(output)
    });
    if let (Some(timer), Some(observation), Some(located_before)) =
        (timer, input.observation, located_before)
    {
        let located = observation
            .timing
            .sample(Stage::LocateValidate)
            .elapsed
            .saturating_sub(located_before);
        timer.finish_excluding(compose_outcome(&result), located);
    }
    if let (Some(observer), Some(diagnostics), Err(reason)) =
        (input.failure_observer, diagnostics, &result)
    {
        observer(ComposeCallFailure {
            window,
            window_count,
            elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            reason: *reason,
            provider: diagnostics.snapshot(),
        });
    }
    result
}

struct Merged {
    rows: Vec<ComposedCandidate>,
    failures: Vec<ComposeWindowFailure>,
    diagnostics: Vec<AdmissionDiagnostic>,
    by_evidence: HashMap<(u32, u32), Vec<usize>>,
    roles: usize,
    limits: ComposeLimits,
    questions: AnsweredQuestions,
    contrast: ContrastQuestions,
    names: HashSet<NamedMention>,
    deictic: Vec<Span>,
}

impl Merged {
    fn new(limits: ComposeLimits) -> Self {
        Self {
            rows: Vec::new(),
            failures: Vec::new(),
            diagnostics: Vec::new(),
            by_evidence: HashMap::new(),
            roles: 0,
            limits,
            questions: AnsweredQuestions::default(),
            contrast: ContrastQuestions::default(),
            names: HashSet::new(),
            deictic: Vec::new(),
        }
    }

    fn bind_carried_parents(&mut self) -> Result<(), ComposeFailure> {
        use brain_core::nodes::assertion_derivation::{
            AdmissionDiagnosticKind, CandidateCitation, CandidateRole,
        };
        let parents: Vec<_> = self
            .rows
            .iter()
            .filter_map(|row| match &row.outcome {
                CandidateOutcome::Decoded(candidate) => Some(candidate),
                CandidateOutcome::Rejected(_) => None,
            })
            .flat_map(|candidate| {
                candidate
                    .carried_parents()
                    .map(|(parent, path)| (candidate.id(), candidate.parts().span, parent, path))
            })
            .collect();
        for (child, span, parent, path) in parents {
            let bound = self
                .rows
                .binary_search_by_key(&parent, |row| row.ordinal)
                .ok()
                .filter(|_| parent != child)
                .is_some_and(|index| {
                    let CandidateOutcome::Decoded(candidate) = &mut self.rows[index].outcome else {
                        return false;
                    };
                    let target = CandidateRef::Local(child);
                    let count = candidate.filler_count();
                    if candidate
                        .bind_proposition(CandidateRole::Content {
                            value: CandidateSlot::Assertion {
                                target,
                                citation: CandidateCitation::Quote(span),
                            },
                            question: None,
                        })
                        .is_err()
                    {
                        return false;
                    }
                    candidate.cite_inverse_proposition(target, path);
                    self.roles += candidate.filler_count() - count;
                    true
                });
            if !bound {
                self.diagnostics.push(AdmissionDiagnostic {
                    ordinal: child,
                    kind: AdmissionDiagnosticKind::InvalidFactLink,
                    path: Some(path),
                });
            }
        }
        if self.roles > self.limits.max_roles
            || self.diagnostics.len() > brain_core::nodes::assertion_derivation::MAX_SLOT_DOWNGRADES
        {
            return Err(ComposeFailure::LimitExceeded);
        }
        Ok(())
    }

    fn add(&mut self, window: u32, output: ComposedAssertions) -> Result<(), ComposeFailure> {
        if window > MAX_COMPOSE_WINDOWS as u32
            || output
                .as_slice()
                .iter()
                .any(|row| !(1..=COMPOSE_ORDINAL_STRIDE).contains(&row.ordinal))
        {
            return Err(ComposeFailure::InvalidOutput);
        }
        let role_count: usize = output
            .as_slice()
            .iter()
            .map(|row| match &row.outcome {
                CandidateOutcome::Decoded(candidate) => candidate.filler_count(),
                CandidateOutcome::Rejected(_) => 0,
            })
            .sum();
        if self.rows.len() + output.as_slice().len()
            > self.limits.max_candidates.min(MAX_DERIVATION_CANDIDATES)
            || self.roles + role_count > self.limits.max_roles
        {
            return Err(ComposeFailure::LimitExceeded);
        }
        let base = window * COMPOSE_ORDINAL_STRIDE;
        let diagnostics = output.diagnostics().to_vec();
        if self.diagnostics.len() + diagnostics.len()
            > brain_core::nodes::assertion_derivation::MAX_SLOT_DOWNGRADES
        {
            return Err(ComposeFailure::LimitExceeded);
        }
        for question in output.questions().as_slice() {
            self.questions.offer(question.clone());
        }
        for question in output.contrast().as_slice() {
            self.contrast.offer(question);
        }
        for name in output.names() {
            if self.names.len() < MAX_DETECTED_SPANS {
                self.names.insert(*name);
            }
        }
        for span in output.deictic() {
            if self.deictic.len() < MAX_DETECTED_SPANS && !self.deictic.contains(span) {
                self.deictic.push(*span);
            }
        }
        let mut redirects = HashMap::new();
        let mut links = Vec::new();
        for mut row in output.into_candidates().into_vec() {
            row.ordinal += base;
            if let CandidateOutcome::Decoded(candidate) = &mut row.outcome {
                candidate.remap(
                    NonZeroU32::new(row.ordinal).expect("bounded ordinal"),
                    |target| match target {
                        CandidateRef::Local(id) if (1..=COMPOSE_ORDINAL_STRIDE).contains(&id) => {
                            CandidateRef::Local(base + id)
                        }
                        CandidateRef::Carried(id) => CandidateRef::Local(id),
                        target => target,
                    },
                );
                if let CitationRef::Text(span) = candidate.parts().span {
                    let peers = self
                        .by_evidence
                        .entry((span.start(), span.end()))
                        .or_default();
                    let duplicate =
                        peers
                            .iter()
                            .copied()
                            .find(|&index| match &self.rows[index].outcome {
                                CandidateOutcome::Decoded(prior) => same_fact(prior, candidate),
                                CandidateOutcome::Rejected(_) => false,
                            });
                    if let Some(index) = duplicate {
                        redirects.insert(row.ordinal, self.rows[index].ordinal);
                        let path = super::super::fact_validation::fact_path(row.ordinal - base - 1);
                        let more = candidate
                            .parts()
                            .links
                            .iter()
                            .map(|link| (*link, candidate.fact_link_paths(
                                brain_core::nodes::assertion_derivation::FactLinkKind::Ordinary, link.target
                            ).map(|(_, path)| path).collect::<Vec<_>>()))
                            .collect::<Vec<_>>();
                        let parents = candidate.carried_parents().collect::<Vec<_>>();
                        links.push((index, path, more, parents));
                        continue;
                    }
                    peers.push(self.rows.len());
                }
                self.roles += candidate.filler_count();
            }
            self.rows.push(row);
        }
        let redirect = |id| redirects.get(&id).copied().unwrap_or(id);
        for row in self.rows.iter_mut().filter(|row| row.ordinal > base) {
            if let CandidateOutcome::Decoded(candidate) = &mut row.outcome {
                candidate.remap_references(|target| match target {
                    CandidateRef::Local(id) => CandidateRef::Local(redirect(id)),
                    target => target,
                });
            }
        }
        for (index, path, more, parents) in links {
            if let CandidateOutcome::Decoded(candidate) = &mut self.rows[index].outcome {
                for (parent, path) in parents {
                    candidate.cite_carried_parent(parent, path);
                }
                let mut links = candidate.parts().links.clone();
                let mut paths = Vec::new();
                for (mut link, link_paths) in more {
                    if let CandidateRef::Local(id) = link.target {
                        link.target = CandidateRef::Local(redirect(id));
                    }
                    paths.extend(link_paths.into_iter().map(|path| (link.target, path)));
                    if !links.contains(&link) {
                        links.push(link);
                    }
                }
                if candidate.replace_links(links).is_ok() {
                    for (target, path) in paths {
                        candidate.cite_fact_link(
                            brain_core::nodes::assertion_derivation::FactLinkKind::Ordinary,
                            target,
                            path,
                        );
                    }
                } else if self.diagnostics.len() + diagnostics.len()
                    < brain_core::nodes::assertion_derivation::MAX_SLOT_DOWNGRADES
                {
                    self.diagnostics.push(AdmissionDiagnostic {
                        ordinal: candidate.id(),
                        kind: brain_core::nodes::assertion_derivation::AdmissionDiagnosticKind::InvalidFactLink,
                        path: Some(
                            super::super::fact_validation::ValidationPath::field(
                                path,
                                brain_core::nodes::assertion_derivation::FactField::Links,
                            )
                            .unwrap_or(path),
                        ),
                    });
                }
            }
        }
        self.diagnostics
            .extend(diagnostics.into_iter().map(|mut row| {
                row.ordinal = redirect(row.ordinal + base);
                row
            }));
        Ok(())
    }
}

fn same_fact(left: &AssertionCandidate, right: &AssertionCandidate) -> bool {
    let left = left.parts();
    let right = right.parts();
    let same_predicate = match (&left.predicate, &right.predicate) {
        (Some(left), Some(right)) => {
            sense(left.sense.base_form()) == sense(right.sense.base_form())
                && sense(left.sense.definition()) == sense(right.sense.definition())
        }
        (None, None) => true,
        _ => false,
    };
    let same_slots =
        |left: &[brain_core::nodes::assertion_derivation::CandidateRole],
         right: &[brain_core::nodes::assertion_derivation::CandidateRole]| {
            left.len() == right.len()
                && left.iter().all(|field| {
                    left.iter().filter(|item| *item == field).count()
                        == right.iter().filter(|item| *item == field).count()
                })
        };
    same_predicate
        && left.polarity == right.polarity
        && left.modality == right.modality
        && left.recurrence == right.recurrence
        && left.nested == right.nested
        && left.attribution == right.attribution
        && same_slots(&left.roles, &right.roles)
        && same_slots(&left.circumstances, &right.circumstances)
}

/// Whether `name` occurs in `longer` as whole words and `longer` has more.
fn spells_inside(longer: &str, name: &str) -> bool {
    longer.len() > name.len()
        && longer
            .match_indices(name)
            .any(|(at, matched)| brain_core::stands_as_words(longer, at, at + matched.len()))
}

/// One word of a memory: a run of letters and digits, joined by an inner
/// hyphen, underscore or dot ("INC-2041", "payments-api", "v3.8.1"), and
/// whether it opens a sentence (the text's first word, or one after a
/// sentence-ending or clause-ending mark or a line break).
#[derive(Clone, Copy, Debug)]
struct Word<'a> {
    span: Span,
    text: &'a str,
    sentence_start: bool,
}

/// The words of `text`, in order ([`Word`]).
fn words(text: &str) -> impl Iterator<Item = Word<'_>> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let joins = |at: usize| {
        matches!(chars[at].1, '-' | '_' | '.')
            && at > 0
            && chars[at - 1].1.is_alphanumeric()
            && chars
                .get(at + 1)
                .is_some_and(|next| next.1.is_alphanumeric())
    };
    let mut found = Vec::new();
    let mut at = 0;
    let mut sentence_start = true;
    while at < chars.len() {
        let ch = chars[at].1;
        if !ch.is_alphanumeric() {
            if matches!(ch, '.' | ';' | '!' | '?' | ':' | '\n') {
                sentence_start = true;
            }
            at += 1;
            continue;
        }
        let first = at;
        while at < chars.len() && (chars[at].1.is_alphanumeric() || joins(at)) {
            at += 1;
        }
        let start = chars[first].0;
        let end = chars.get(at).map_or(text.len(), |next| next.0);
        if let (Ok(start32), Ok(end32)) = (u32::try_from(start), u32::try_from(end)) {
            if let Ok(span) = Span::new(start32, end32) {
                found.push(Word {
                    span,
                    text: &text[start..end],
                    sentence_start,
                });
            }
        }
        sentence_start = false;
    }
    found.into_iter()
}

/// Whether `words` are one identifier: a single token, trimmed of edge
/// punctuation, that mixes letters and digits in any script ("T-12",
/// "INC-2041", "v3.8.1", "B12-7"). Such a code designates one thing, so a
/// name built around it ("Sensor T-12") and the bare code are one referent.
fn is_identifier(words: &str) -> bool {
    let mut tokens = words.split_whitespace();
    let (Some(token), None) = (tokens.next(), tokens.next()) else {
        return false;
    };
    let token = token.trim_matches(|ch: char| !ch.is_alphanumeric());
    token.chars().any(char::is_alphabetic) && token.chars().any(char::is_numeric)
}

fn sense(text: &str) -> String {
    text.nfc()
        .flat_map(char::to_lowercase)
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod deixis_tests;

#[cfg(test)]
mod window_tests;

#[cfg(test)]
mod unresolved_tests;

#[cfg(test)]
mod unresolved_tally_tests;
