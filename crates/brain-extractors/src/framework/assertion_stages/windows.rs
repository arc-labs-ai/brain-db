use std::collections::{HashMap, VecDeque};
use std::time::Duration;

use brain_core::nodes::assertion_derivation::{
    ComposeWindowFailure, LabelGroupKind, MAX_COMPOSE_WINDOWS,
};
use futures_lite::future::or;
use futures_util::future::join_all;
use unicode_segmentation::UnicodeSegmentation;

use super::*;

const MAX_PARALLEL_WINDOWS: usize = 4;
const MAX_CARRIED_ENTITIES: usize = 12;
const MAX_CARRIED_TIMES: usize = 8;
const ORDINAL_STRIDE: u32 = MAX_DERIVATION_CANDIDATES as u32;
const CARRIED_ID_START: u32 = MAX_COMPOSE_WINDOWS as u32 * ORDINAL_STRIDE;

#[derive(Clone, Copy)]
pub struct ComposeWindowLimits {
    max_chars: usize,
    max_findings: usize,
    parallelism: usize,
}

impl ComposeWindowLimits {
    /// Reserve prompt capacity for the fixed schema, source and carried context.
    #[must_use]
    pub fn for_prompt(input_tokens: usize, parallelism: usize) -> Self {
        Self::new(input_tokens / 4, input_tokens / 160, parallelism)
    }

    #[must_use]
    pub fn new(max_chars: usize, max_findings: usize, parallelism: usize) -> Self {
        Self {
            max_chars: max_chars.max(1),
            max_findings: max_findings.max(1),
            parallelism: parallelism.clamp(1, MAX_PARALLEL_WINDOWS),
        }
    }

    fn fits(self, chars: usize, findings: usize) -> bool {
        chars <= self.max_chars && findings <= self.max_findings
    }
}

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

    fn all_failed(failures: Vec<ComposeWindowFailure>) -> Self {
        let reason = failures
            .iter()
            .map(|row| row.reason)
            .find(|reason| {
                !matches!(
                    reason,
                    ComposeFailure::LimitExceeded | ComposeFailure::Deferred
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

/// Compose one source in bounded groups. Entity findings are available in source order.
/// Resolved times from settled groups can anchor later groups.
pub async fn compose_windows<F: Future<Output = ()>>(
    composer: &dyn ComposePort,
    input: ComposeInput<'_>,
    limits: ComposeWindowLimits,
    timeout: Duration,
    sleep: impl Fn(Duration) -> F,
) -> Result<StageOutput<ComposedAssertions>, ComposeWindowsError> {
    let text = input.text;
    let findings = input.findings.as_slice();
    if input.is_windowed() {
        return Err(ComposeFailure::InvalidOutput.into());
    }
    if limits.fits(text.chars().count(), findings.len()) {
        return request(composer, input, timeout, &sleep)
            .await
            .map_err(Into::into);
    }

    let windows = plan(text, findings, limits)?;
    let mut merged = Merged::new(input.limits.candidates);
    let mut entities = VecDeque::with_capacity(MAX_CARRIED_ENTITIES);
    let mut times = Vec::new();
    let mut next = 0;
    while next < windows.len() {
        // Seed the carry with the first response before launching parallel windows.
        let width = if next == 0 { 1 } else { limits.parallelism };
        let end = (next + width).min(windows.len());
        let group = &windows[next..end];
        let contexts = group
            .iter()
            .map(|window| {
                let local = &findings[window.first..window.end];
                let carried = entities.iter().copied().collect::<Vec<_>>();
                remember_entities(&input, &mut entities, local);
                (local, carried)
            })
            .collect::<Vec<_>>();
        let outputs = join_all(
            group
                .iter()
                .zip(&contexts)
                .map(|(window, (local, carried))| {
                    let sleep = &sleep;
                    let input = &input;
                    let times = &times;
                    async move {
                        if !window.compose {
                            return Err(ComposeFailure::LimitExceeded);
                        }
                        let window = ComposeWindowContext {
                            span: window.span,
                            findings: local,
                            entities: carried,
                            times,
                        };
                        request(
                            composer,
                            ComposeInput {
                                window: Some(window),
                                ..*input
                            },
                            timeout,
                            sleep,
                        )
                        .await
                    }
                }),
        )
        .await;
        let mut refresh_times = false;
        for (index, (window, output)) in (next..).zip(group.iter().zip(outputs)) {
            match output.and_then(|output| merged.add(index as u32, &times, output.into_value())) {
                Ok(has_times) => refresh_times |= has_times,
                Err(reason) => merged.failures.push(ComposeWindowFailure {
                    window: index as u32,
                    span: window.span,
                    reason,
                }),
            }
        }
        if refresh_times && end < windows.len() {
            times = brain_metadata::preview_candidate_times(
                &merged.rows,
                text,
                input.findings,
                input.source,
            )
            .rev()
            .take(MAX_CARRIED_TIMES)
            .map(|(ordinal, event)| (CARRIED_ID_START + ordinal, event))
            .collect();
        }
        next = end;
    }
    if merged.failures.len() == windows.len() {
        return Err(ComposeWindowsError::all_failed(merged.failures));
    }
    Ok(StageOutput {
        schema_generation_id: input.schema.schema_generation_id(),
        value: ComposedAssertions::new(merged.rows, input.limits.candidates)
            .and_then(|value| value.with_window_failures(merged.failures.into_boxed_slice()))
            .map_err(|_| ComposeFailure::InvalidOutput)?,
    })
}

async fn request<F: Future<Output = ()>>(
    composer: &dyn ComposePort,
    mut input: ComposeInput<'_>,
    timeout: Duration,
    sleep: &impl Fn(Duration) -> F,
) -> Result<StageOutput<ComposedAssertions>, ComposeFailure> {
    let deadline = Instant::now()
        .checked_add(timeout)
        .ok_or(ComposeFailure::LimitExceeded)?;
    input.deadline = deadline;
    let generation = input.schema.schema_generation_id();
    let output = or(composer.compose(input), async {
        sleep(deadline.saturating_duration_since(Instant::now())).await;
        Err(ComposeFailure::Deadline)
    })
    .await?;
    if Instant::now() >= deadline {
        return Err(ComposeFailure::Deadline);
    }
    if output.schema_generation_id() != generation {
        return Err(ComposeFailure::InvalidOutput);
    }
    Ok(output)
}

fn remember_entities(
    input: &ComposeInput<'_>,
    entities: &mut VecDeque<DetectedSpan>,
    local: &[DetectedSpan],
) {
    let labels = input.schema.detection_labels();
    for finding in local {
        if labels.kind(finding.label) != Some(LabelGroupKind::Entity) {
            continue;
        }
        let surface = finding.span.slice(input.text).ok();
        if let Some(index) = entities.iter().position(|row| {
            row.label == finding.label && row.span.slice(input.text).ok() == surface
        }) {
            entities.remove(index);
        } else if entities.len() == MAX_CARRIED_ENTITIES {
            entities.pop_front();
        }
        entities.push_back(*finding);
    }
}

struct Window {
    span: Span,
    first: usize,
    end: usize,
    compose: bool,
}

#[derive(Clone, Copy, Default)]
struct SentenceGroup {
    start: usize,
    end: usize,
    chars: usize,
    first_finding: usize,
    end_finding: usize,
}

impl SentenceGroup {
    fn window(self, compose: bool) -> Window {
        Window {
            span: Span::new(self.start as u32, self.end as u32).expect("nonempty group"),
            first: self.first_finding,
            end: self.end_finding,
            compose,
        }
    }
}

fn plan(
    text: &str,
    findings: &[DetectedSpan],
    limits: ComposeWindowLimits,
) -> Result<Vec<Window>, ComposeFailure> {
    u32::try_from(text.len()).map_err(|_| ComposeFailure::LimitExceeded)?;
    let mut windows = Vec::new();
    let mut group = SentenceGroup::default();
    let mut sentence = SentenceGroup::default();
    let mut crossing_end = 0;
    for part in text.split_sentence_bounds() {
        sentence.end += part.len();
        sentence.chars += part.chars().count();
        while let Some(finding) = findings.get(sentence.end_finding) {
            if finding.span.start() as usize >= sentence.end {
                break;
            }
            crossing_end = crossing_end.max(finding.span.end() as usize);
            sentence.end_finding += 1;
        }
        // A finding that straddles sentences belongs to a single group.
        if crossing_end > sentence.end {
            continue;
        }
        if group.end > group.start
            && !limits.fits(
                group.chars + sentence.chars,
                sentence.end_finding - group.first_finding,
            )
        {
            windows.push(group.window(true));
            group = SentenceGroup {
                start: sentence.start,
                first_finding: sentence.first_finding,
                ..Default::default()
            };
        }
        if windows.len() == MAX_COMPOSE_WINDOWS - 1 && sentence.end < text.len() {
            windows.push(
                SentenceGroup {
                    end: text.len(),
                    ..sentence
                }
                .window(false),
            );
            return Ok(windows);
        }
        group.end = sentence.end;
        group.end_finding = sentence.end_finding;
        group.chars += sentence.chars;
        if !limits.fits(group.chars, group.end_finding - group.first_finding) {
            windows.push(group.window(false));
            group = SentenceGroup {
                start: sentence.end,
                end: sentence.end,
                first_finding: sentence.end_finding,
                end_finding: sentence.end_finding,
                chars: 0,
            };
        }
        sentence = SentenceGroup {
            start: sentence.end,
            first_finding: sentence.end_finding,
            chars: 0,
            ..sentence
        };
    }
    if group.end > group.start {
        windows.push(group.window(true));
    }
    if sentence.start != text.len() || sentence.end_finding != findings.len() {
        return Err(ComposeFailure::InvalidOutput);
    }
    Ok(windows)
}

struct Merged {
    rows: Vec<ComposedCandidate>,
    failures: Vec<ComposeWindowFailure>,
    role_count: usize,
    limits: ComposeLimits,
}

impl Merged {
    fn new(limits: ComposeLimits) -> Self {
        Self {
            rows: Vec::new(),
            failures: Vec::new(),
            role_count: 0,
            limits,
        }
    }

    fn add(
        &mut self,
        window: u32,
        times: &[(u32, EventTime)],
        output: ComposedAssertions,
    ) -> Result<bool, ComposeFailure> {
        let base = window * ORDINAL_STRIDE;
        let ordinals = output
            .as_slice()
            .iter()
            .map(|row| row.ordinal)
            .collect::<Vec<_>>();
        if ordinals
            .last()
            .is_some_and(|ordinal| *ordinal >= ORDINAL_STRIDE)
        {
            return Err(ComposeFailure::InvalidOutput);
        }
        let mut staged = output.into_candidates().into_vec();
        for (index, row) in staged.iter_mut().enumerate() {
            row.ordinal = base + index as u32;
            if let CandidateOutcome::Decoded(candidate) = &mut row.outcome {
                candidate.remap_time_references(|id| {
                    if times.iter().any(|(carried, _)| *carried == id) {
                        id - CARRIED_ID_START
                    } else if let Ok(index) = ordinals.binary_search(&id) {
                        base + index as u32
                    } else {
                        u32::MAX
                    }
                });
            }
        }
        // Candidates in distinct windows have disjoint evidence spans.
        let staged = deduplicate(staged);
        let decoded = || {
            staged.iter().filter_map(|row| match &row.outcome {
                CandidateOutcome::Decoded(candidate) => Some(candidate),
                CandidateOutcome::Rejected(_) => None,
            })
        };
        let roles: usize = decoded().map(|candidate| candidate.roles().len()).sum();
        if self.rows.len() + staged.len()
            > self.limits.max_candidates.min(MAX_DERIVATION_CANDIDATES)
            || self.role_count + roles > self.limits.max_roles
        {
            return Err(ComposeFailure::LimitExceeded);
        }
        let has_times = decoded().any(|candidate| !candidate.times().is_empty());
        self.role_count += roles;
        self.rows.extend(staged);
        Ok(has_times)
    }
}

fn deduplicate(mut rows: Vec<ComposedCandidate>) -> Vec<ComposedCandidate> {
    loop {
        let mut unique: Vec<ComposedCandidate> = Vec::with_capacity(rows.len());
        let mut aliases = HashMap::new();
        for row in rows {
            if let CandidateOutcome::Decoded(candidate) = &row.outcome {
                if let Some(previous) = unique.iter().find(|previous| {
                    matches!(&previous.outcome, CandidateOutcome::Decoded(other) if other == candidate)
                }) {
                    aliases.insert(row.ordinal, previous.ordinal);
                    continue;
                }
            }
            unique.push(row);
        }
        if aliases.is_empty() {
            return unique;
        }
        for row in &mut unique {
            if let CandidateOutcome::Decoded(candidate) = &mut row.outcome {
                candidate.remap_time_references(|id| aliases.get(&id).copied().unwrap_or(id));
            }
        }
        rows = unique;
    }
}

#[cfg(test)]
mod tests;
