//! Active-schema classifier detection.

use std::sync::{atomic::AtomicBool, Arc};
use std::time::Instant;

use brain_core::nodes::assertion_derivation::{
    DetectFailure, DetectedMatch, DetectedSpans, MAX_DETECTED_SPANS,
};

use super::config::ClassifierDetectionConfig;
use super::model::{ClassifierModel, GroupedClassifyOutcome};
use super::offload::ClassifierOffload;
use crate::framework::assertion_stages::{DetectInput, DetectPort, StageFuture, StageOutput};
use crate::framework::extractor::ExtractorError;

/// Detects cited spans using the schema pinned to the derivation attempt.
///
/// Every detection goes to the offload with one shared model handle bound to
/// the configured threshold, so the offload can classify concurrent memories
/// in one call.
pub struct ClassifierExtractor {
    model: Arc<dyn ClassifierModel>,
    offload: Arc<dyn ClassifierOffload>,
    config: ClassifierDetectionConfig,
}

impl ClassifierExtractor {
    pub fn new(
        model: Arc<dyn ClassifierModel>,
        offload: Arc<dyn ClassifierOffload>,
        config: ClassifierDetectionConfig,
    ) -> Self {
        let model = model
            .for_batch(Vec::new(), config.threshold())
            .unwrap_or(model);
        Self {
            model,
            offload,
            config,
        }
    }
}

impl DetectPort for ClassifierExtractor {
    fn detect<'a>(
        &'a self,
        input: DetectInput<'a>,
    ) -> StageFuture<'a, Result<StageOutput<DetectedSpans>, DetectFailure>> {
        Box::pin(async move {
            let deadline = input.deadline;
            check_deadline(deadline)?;
            let request = self.config.request(&input).map_err(detect_failure)?;
            if request.groups().is_empty() {
                return input.complete(Vec::new());
            }

            let outcome = self
                .offload
                .predict_grouped(
                    Arc::clone(&self.model),
                    request,
                    Arc::new(AtomicBool::new(false)),
                )
                .await;
            check_deadline(deadline)?;

            let GroupedClassifyOutcome::Complete(groups) = outcome.map_err(detect_failure)? else {
                return Err(DetectFailure::Deferred);
            };
            let matches = checked_matches(&input, groups, self.config.threshold())?;
            let output = input.complete(matches)?;
            check_deadline(deadline)?;
            Ok(output)
        })
    }
}

fn checked_matches(
    input: &DetectInput<'_>,
    groups: Vec<Vec<DetectedMatch>>,
    threshold: f32,
) -> Result<Vec<DetectedMatch>, DetectFailure> {
    let declared = input.labels().groups();
    if groups.len() != declared.len() {
        return Err(DetectFailure::InvalidOutput);
    }
    let max_findings = input.limits.max_findings.min(MAX_DETECTED_SPANS);
    let count = groups.iter().try_fold(0usize, |count, group| {
        count
            .checked_add(group.len())
            .filter(|&count| count <= max_findings)
            .ok_or(DetectFailure::LimitExceeded)
    })?;

    let mut matches = Vec::with_capacity(count);
    for (findings, group) in groups.into_iter().zip(declared) {
        for finding in findings {
            if !(0.0..=1.0).contains(&finding.score)
                || group
                    .labels
                    .binary_search_by_key(&finding.label, |label| label.id)
                    .is_err()
                || finding.span.slice(input.text).is_err()
            {
                return Err(DetectFailure::InvalidOutput);
            }
            if finding.score >= threshold {
                matches.push(finding);
            }
        }
    }
    Ok(matches)
}

fn check_deadline(deadline: Instant) -> Result<(), DetectFailure> {
    if Instant::now() >= deadline {
        return Err(DetectFailure::Deadline);
    }
    Ok(())
}

fn detect_failure(error: ExtractorError) -> DetectFailure {
    match error {
        ExtractorError::ResourceLimit { .. } => DetectFailure::LimitExceeded,
        ExtractorError::OutputDecodeFailed { .. } => DetectFailure::InvalidOutput,
        ExtractorError::ClassifierUnavailable {
            // protocol-token: error code of the classifier sidecar
            code: "deadline" | "batch_deadline",
            ..
        } => DetectFailure::Deadline,
        ExtractorError::ClassifierUnavailable {
            // protocol-token: error code of the classifier sidecar
            code: "overloaded" | "offload_draining",
            ..
        } => DetectFailure::Deferred,
        _ => DetectFailure::Provider,
    }
}
