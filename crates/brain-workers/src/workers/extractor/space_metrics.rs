//! What one exact-space derivation did, recorded on the extractor's metrics.
//!
//! - Each derivation attempt that ran to an end records its tiers: the
//!   detector as the classifier tier (when the space has one) and the
//!   composer as the LLM tier. An attempt that was deferred or cancelled is
//!   not a run and records nothing.
//! - The provider spend an attempt was billed is recorded whether or not its
//!   output commits.
//! - A committed member records the rows it wrote: the entities it created,
//!   its mentions, statements and relations; and one resolver outcome per
//!   distinct entity it mentioned — `create` for an entity it created,
//!   `known` for an entity the space already held.

use brain_core::derivation_timing::{Attempt, Outcome, Stage};
use brain_metadata::{CommittedObject, DerivedCounts};
use brain_ops::{ExtractorItemKind, ExtractorMetrics, ResolverOutcome, TierKind, TierStatus};

/// The tier status a stage outcome reports, or `None` when the stage did
/// not end (deferred or cancelled).
fn tier_status(outcome: Outcome) -> Option<TierStatus> {
    match outcome {
        Outcome::Success => Some(TierStatus::Ran),
        Outcome::Skipped => Some(TierStatus::Skipped),
        Outcome::Failed | Outcome::Deadline => Some(TierStatus::Failed),
        Outcome::Deferred | Outcome::Cancelled => None,
    }
}

/// Records the tiers and the provider spend of one derivation attempt.
pub fn record_attempt(
    metrics: &ExtractorMetrics,
    has_detector: bool,
    timing: &Attempt,
    spent_micro_usd: u64,
) {
    metrics.add_llm_micro_usd(spent_micro_usd);
    let compose = tier_status(timing.sample(Stage::Compose).outcome);
    let Some(compose) = compose else {
        return;
    };
    if has_detector {
        if let Some(detect) = tier_status(timing.sample(Stage::Detect).outcome) {
            metrics.inc_tier_run(TierKind::Classifier, detect);
        }
    }
    metrics.inc_tier_run(TierKind::Llm, compose);
}

/// Records the rows one committed member wrote and how its entities resolved.
pub fn record_committed(
    metrics: &ExtractorMetrics,
    counts: DerivedCounts,
    objects: &[CommittedObject],
) {
    let created = objects
        .iter()
        .filter(|object| matches!(object, CommittedObject::EntityCreated { .. }))
        .count() as u64;
    let mentioned = u64::from(counts.entities);
    metrics.add_items_written(ExtractorItemKind::Entity, created);
    metrics.add_items_written(ExtractorItemKind::Mention, u64::from(counts.mentions));
    metrics.add_items_written(ExtractorItemKind::Statement, u64::from(counts.statements));
    metrics.add_items_written(ExtractorItemKind::Relation, u64::from(counts.relations));
    metrics.add_resolver_outcomes(ResolverOutcome::Create, created.min(mentioned));
    metrics.add_resolver_outcomes(ResolverOutcome::Known, mentioned.saturating_sub(created));
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use brain_core::{EntityId, EntityTypeId};
    use brain_ops::{RESOLVER_OUTCOME_LABELS, TIER_STATUS_LABELS};

    use super::*;

    fn tier_runs(metrics: &ExtractorMetrics, tier: TierKind, status: TierStatus) -> u64 {
        metrics.snapshot().tier_runs_total
            [tier as usize * TIER_STATUS_LABELS.len() + status as usize]
    }

    fn created(n: u8) -> CommittedObject {
        CommittedObject::EntityCreated {
            id: EntityId::from_bytes([n; 16]),
            entity_type: EntityTypeId(1),
            name: format!("entity {n}"),
        }
    }

    #[test]
    fn a_committed_member_counts_the_rows_it_wrote_by_kind() {
        let metrics = ExtractorMetrics::new();
        let counts = DerivedCounts {
            entities: 3,
            mentions: 4,
            statements: 2,
            relations: 1,
            ..DerivedCounts::default()
        };
        record_committed(&metrics, counts, &[created(1), created(2)]);
        record_committed(&metrics, counts, &[]);
        let written = metrics.snapshot().items_written_total;
        assert_eq!(
            written[ExtractorItemKind::Entity as usize],
            2,
            "only created entities are new rows"
        );
        assert_eq!(written[ExtractorItemKind::Mention as usize], 8);
        assert_eq!(written[ExtractorItemKind::Statement as usize], 4);
        assert_eq!(written[ExtractorItemKind::Relation as usize], 2);
        let resolved = metrics.snapshot().resolver_outcome_total;
        assert_eq!(resolved[ResolverOutcome::Create as usize], 2);
        assert_eq!(resolved[ResolverOutcome::Known as usize], 4);
        assert_eq!(
            RESOLVER_OUTCOME_LABELS[ResolverOutcome::Known as usize],
            "known"
        );
    }

    #[test]
    fn a_member_that_derived_nothing_counts_nothing() {
        let metrics = ExtractorMetrics::new();
        record_committed(&metrics, DerivedCounts::default(), &[]);
        let snapshot = metrics.snapshot();
        assert!(snapshot.items_written_total.iter().all(|n| *n == 0));
        assert!(snapshot.resolver_outcome_total.iter().all(|n| *n == 0));
    }

    #[test]
    fn an_attempt_records_its_detector_and_composer_tiers_and_its_spend() {
        let metrics = ExtractorMetrics::new();
        let timing = Attempt::new();
        timing.add(Stage::Detect, Duration::from_millis(3), Outcome::Success);
        timing.add(Stage::Compose, Duration::from_millis(9), Outcome::Failed);
        record_attempt(&metrics, true, &timing, 1_250);
        assert_eq!(
            tier_runs(&metrics, TierKind::Classifier, TierStatus::Ran),
            1
        );
        assert_eq!(tier_runs(&metrics, TierKind::Llm, TierStatus::Failed), 1);
        assert_eq!(metrics.snapshot().llm_micro_usd_spent_total, 1_250);
    }

    #[test]
    fn a_space_without_a_detector_records_no_classifier_run() {
        let metrics = ExtractorMetrics::new();
        let timing = Attempt::new();
        timing.add(Stage::Compose, Duration::from_millis(9), Outcome::Success);
        record_attempt(&metrics, false, &timing, 0);
        let runs = metrics.snapshot().tier_runs_total;
        assert_eq!(tier_runs(&metrics, TierKind::Llm, TierStatus::Ran), 1);
        assert_eq!(runs.iter().sum::<u64>(), 1, "{runs:?}");
    }

    #[test]
    fn a_deferred_attempt_is_no_run_but_its_billed_spend_counts() {
        let metrics = ExtractorMetrics::new();
        let timing = Attempt::new();
        timing.add(Stage::Detect, Duration::from_millis(3), Outcome::Success);
        timing.add(Stage::Compose, Duration::from_millis(9), Outcome::Deferred);
        record_attempt(&metrics, true, &timing, 40);
        let snapshot = metrics.snapshot();
        assert!(snapshot.tier_runs_total.iter().all(|n| *n == 0));
        assert_eq!(snapshot.llm_micro_usd_spent_total, 40);
    }
}
