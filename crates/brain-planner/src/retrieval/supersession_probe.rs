//! Account for stale answers, repairs, regressions, and retrieval misses.

use brain_core::ids::StatementId;

use super::supersession::{Candidate, Resolved};

/// One probe case: a question, and the claim that is actually current.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeCase {
    pub cue: String,
    /// The claim a correct answer returns.
    pub expected: StatementId,
    /// Claims that are stale and must not be returned.
    pub stale: Vec<StatementId>,
}

/// What one case did, before and after resolution.
///
/// Ranks are zero-based. Ranks and stale counts saturate at `u32::MAX`.
/// When the expected claim is absent, stale counts include every stale
/// candidate returned. Removing a reachable expected claim is a regression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaseOutcome {
    /// Rank of the expected claim in the raw lane order, or None if absent.
    pub rank_before: Option<u32>,
    /// Rank after supersession is resolved.
    pub rank_after: Option<u32>,
    /// Stale candidates before the expected claim, or all stale candidates if absent.
    pub stale_above_before: u32,
    /// Stale candidates after resolving, counted up to the expected claim if present.
    pub stale_above_after: u32,
}

impl CaseOutcome {
    /// Whether stale candidates preceded or replaced the expected claim before resolving.
    #[must_use]
    pub fn was_wrong_before(&self) -> bool {
        self.stale_above_before > 0
    }

    /// Whether stale candidates still precede or replace the expected claim.
    #[must_use]
    pub fn is_wrong_after(&self) -> bool {
        self.stale_above_after > 0
    }

    /// Whether resolution removed the stale-ranking defect and retained the expected claim.
    #[must_use]
    pub fn repaired(&self) -> bool {
        self.was_wrong_before() && self.rank_after.is_some() && !self.is_wrong_after()
    }

    /// Whether resolution removed an expected claim that was reachable before.
    #[must_use]
    pub fn regressed(&self) -> bool {
        self.rank_before.is_some() && self.rank_after.is_none()
    }
}

/// Score one case using the supplied raw order and the resolved current order.
///
/// The first occurrence of the expected claim determines its rank. Each stale
/// candidate above it counts once, regardless of duplicate ids in `case.stale`.
/// If the expected claim is absent, every returned stale candidate counts.
#[must_use]
pub fn score(case: &ProbeCase, raw: &[Candidate], resolved: &Resolved) -> CaseOutcome {
    let (rank_before, stale_above_before) = rank_and_stale_above(case, raw);
    let (rank_after, stale_above_after) = rank_and_stale_above(case, &resolved.current);
    CaseOutcome {
        rank_before,
        rank_after,
        stale_above_before,
        stale_above_after,
    }
}

#[must_use]
fn rank_and_stale_above(case: &ProbeCase, claims: &[Candidate]) -> (Option<u32>, u32) {
    let mut rank = 0_u32;
    let mut stale_above = 0_u32;
    for claim in claims {
        if claim.statement == case.expected {
            return (Some(rank), stale_above);
        }
        if case.stale.contains(&claim.statement) {
            stale_above = stale_above.saturating_add(1);
        }
        rank = rank.saturating_add(1);
    }
    (None, stale_above)
}

/// Aggregate counts saturate at `u32::MAX`; regressions remain separate from repairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProbeResult {
    pub cases: u32,
    pub wrong_before: u32,
    pub wrong_after: u32,
    pub repaired: u32,
    pub regressed: u32,
    /// Cases where the expected claim was absent from the raw candidate set.
    /// These are retrieval misses, independently of supersession outcomes.
    pub expected_absent: u32,
    /// Stale candidates returned in raw lanes missing the expected claim.
    pub stale_without_expected_before: u32,
    /// Stale candidates returned in resolved lanes missing the expected claim.
    pub stale_without_expected_after: u32,
}

impl ProbeResult {
    /// Account for one case, retaining every failure category independently.
    pub fn observe(&mut self, outcome: CaseOutcome) {
        self.cases = self.cases.saturating_add(1);
        self.wrong_before = self
            .wrong_before
            .saturating_add(u32::from(outcome.was_wrong_before()));
        self.wrong_after = self
            .wrong_after
            .saturating_add(u32::from(outcome.is_wrong_after()));
        self.repaired = self.repaired.saturating_add(u32::from(outcome.repaired()));
        self.regressed = self
            .regressed
            .saturating_add(u32::from(outcome.regressed()));
        self.expected_absent = self
            .expected_absent
            .saturating_add(u32::from(outcome.rank_before.is_none()));
        if outcome.rank_before.is_none() {
            self.stale_without_expected_before = self
                .stale_without_expected_before
                .saturating_add(outcome.stale_above_before);
        }
        if outcome.rank_after.is_none() {
            self.stale_without_expected_after = self
                .stale_without_expected_after
                .saturating_add(outcome.stale_above_after);
        }
    }

    /// Repairs, regressions, and their signed difference, in that order.
    /// Equal repair and regression counts retain their activity alongside the zero net.
    #[must_use]
    pub fn repair_balance(&self) -> (u32, u32, i64) {
        (
            self.repaired,
            self.regressed,
            i64::from(self.repaired).saturating_sub(i64::from(self.regressed)),
        )
    }

    /// Report every count and the signed net change, including for an empty probe.
    #[must_use]
    pub fn summary(&self) -> String {
        let (repaired, regressed, net_repaired) = self.repair_balance();
        format!(
            "cases={} wrong_before={} wrong_after={} repaired={repaired} regressed={regressed} expected_absent={} stale_without_expected_before={} stale_without_expected_after={} net_repaired={net_repaired}",
            self.cases,
            self.wrong_before,
            self.wrong_after,
            self.expected_absent,
            self.stale_without_expected_before,
            self.stale_without_expected_after,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{score, CaseOutcome, ProbeCase, ProbeResult};
    use crate::retrieval::supersession::{
        resolve, Candidate, Displaced, Resolved, SupersededStatement,
    };
    use brain_core::ids::StatementId;

    fn statement(id: u8) -> StatementId {
        StatementId::from_bytes([id; 16])
    }

    fn claim(id: u8, predecessor: Option<u8>, score: f32) -> Candidate {
        Candidate {
            statement: statement(id),
            supersedes: predecessor.map(|id| SupersededStatement(statement(id))),
            retracted: false,
            event_time_unix_nanos: 0,
            score,
        }
    }

    fn case() -> ProbeCase {
        ProbeCase {
            cue: "Which claim is current?".to_owned(),
            expected: statement(2),
            stale: vec![statement(1)],
        }
    }

    #[test]
    fn supersession_repairs_the_high_scoring_stale_answer() {
        let raw = [claim(1, None, 0.99), claim(2, Some(1), 0.01)];
        let outcome = score(
            &case(),
            &raw,
            &resolve(&raw).expect("the fixture names no supersession cycle"),
        );

        assert_eq!(
            outcome,
            CaseOutcome {
                rank_before: Some(1),
                rank_after: Some(0),
                stale_above_before: 1,
                stale_above_after: 0,
            }
        );
        assert!(outcome.was_wrong_before());
        assert!(!outcome.is_wrong_after());
        assert!(outcome.repaired());
        assert!(!outcome.regressed());
    }

    #[test]
    fn removing_the_first_ranked_expected_claim_is_a_regression() {
        let raw = [claim(2, None, 1.0)];
        let resolved = Resolved {
            current: vec![],
            displaced: vec![(statement(2), Displaced::Retracted)],
        };
        let outcome = score(&case(), &raw, &resolved);
        let mut result = ProbeResult::default();
        result.observe(outcome);

        assert_eq!(outcome.rank_before, Some(0));
        assert_eq!(outcome.rank_after, None);
        assert!(outcome.regressed());
        assert!(!outcome.repaired());
        assert_eq!(result.regressed, 1);
        assert_eq!(result.repaired, 0);
        assert_eq!(result.expected_absent, 0);
    }

    #[test]
    fn already_correct_case_is_neither_repaired_nor_regressed() {
        let raw = [claim(2, Some(1), 1.0), claim(1, None, 0.1)];
        let outcome = score(
            &case(),
            &raw,
            &resolve(&raw).expect("the fixture names no supersession cycle"),
        );

        assert_eq!(
            outcome,
            CaseOutcome {
                rank_before: Some(0),
                rank_after: Some(0),
                stale_above_before: 0,
                stale_above_after: 0,
            }
        );
        assert!(!outcome.was_wrong_before());
        assert!(!outcome.is_wrong_after());
        assert!(!outcome.repaired());
        assert!(!outcome.regressed());
    }

    #[test]
    fn missing_expected_claim_retains_the_stale_candidates_and_retrieval_miss() {
        let probe = ProbeCase {
            stale: vec![statement(1), statement(3)],
            ..case()
        };
        let raw = [claim(1, None, 1.0), claim(3, None, 0.9)];
        let outcome = score(
            &probe,
            &raw,
            &resolve(&raw).expect("the fixture names no supersession cycle"),
        );
        let mut result = ProbeResult::default();
        result.observe(outcome);

        assert_eq!(
            outcome,
            CaseOutcome {
                rank_before: None,
                rank_after: None,
                stale_above_before: 2,
                stale_above_after: 2,
            }
        );
        assert!(outcome.was_wrong_before());
        assert!(outcome.is_wrong_after());
        assert!(!outcome.repaired());
        assert!(!outcome.regressed());
        assert_eq!(
            result,
            ProbeResult {
                cases: 1,
                wrong_before: 1,
                wrong_after: 1,
                expected_absent: 1,
                stale_without_expected_before: 2,
                stale_without_expected_after: 2,
                ..ProbeResult::default()
            }
        );
        assert_eq!(
            result.summary(),
            "cases=1 wrong_before=1 wrong_after=1 repaired=0 regressed=0 expected_absent=1 stale_without_expected_before=2 stale_without_expected_after=2 net_repaired=0",
        );
    }

    #[test]
    fn missing_expected_claim_without_stale_candidates_is_only_a_retrieval_miss() {
        let raw = [claim(9, None, 1.0)];
        let outcome = score(
            &case(),
            &raw,
            &resolve(&raw).expect("the fixture names no supersession cycle"),
        );
        let mut result = ProbeResult::default();
        result.observe(outcome);

        assert_eq!(
            outcome,
            CaseOutcome {
                rank_before: None,
                rank_after: None,
                stale_above_before: 0,
                stale_above_after: 0,
            }
        );
        assert_eq!(
            result,
            ProbeResult {
                cases: 1,
                expected_absent: 1,
                ..ProbeResult::default()
            }
        );
        assert_eq!(result.repair_balance(), (0, 0, 0));
    }

    #[test]
    fn removing_stale_candidates_without_restoring_expected_is_not_a_repair() {
        let raw = [claim(1, None, 1.0)];
        let resolved = Resolved {
            current: vec![],
            displaced: vec![(statement(1), Displaced::Retracted)],
        };
        let outcome = score(&case(), &raw, &resolved);
        let mut result = ProbeResult::default();
        result.observe(outcome);

        assert_eq!(
            outcome,
            CaseOutcome {
                rank_before: None,
                rank_after: None,
                stale_above_before: 1,
                stale_above_after: 0,
            }
        );
        assert!(!outcome.repaired());
        assert_eq!(
            result,
            ProbeResult {
                cases: 1,
                wrong_before: 1,
                expected_absent: 1,
                stale_without_expected_before: 1,
                ..ProbeResult::default()
            }
        );
    }

    #[test]
    fn only_stale_candidates_above_expected_count_in_the_supplied_orders() {
        let case = ProbeCase {
            stale: vec![statement(1), statement(1), statement(3), statement(4)],
            ..case()
        };
        let raw = [
            claim(1, None, 0.1),
            claim(9, None, 0.2),
            claim(3, None, 0.3),
            claim(2, None, 0.4),
            claim(4, None, 0.5),
        ];
        let resolved = Resolved {
            current: vec![raw[1], raw[2], raw[3], raw[4]],
            displaced: vec![],
        };
        let outcome = score(&case, &raw, &resolved);
        let mut result = ProbeResult::default();
        result.observe(outcome);

        assert_eq!(outcome.rank_before, Some(3));
        assert_eq!(outcome.stale_above_before, 2);
        assert_eq!(outcome.rank_after, Some(2));
        assert_eq!(outcome.stale_above_after, 1);
        assert!(outcome.is_wrong_after());
        assert!(!outcome.repaired());
        assert_eq!(result.wrong_before, 1);
        assert_eq!(result.wrong_after, 1);
    }

    #[test]
    fn removing_a_previously_outranked_expected_claim_is_never_a_repair() {
        let raw = [claim(1, None, 1.0), claim(2, None, 0.1)];
        let resolved = Resolved {
            current: vec![raw[0]],
            displaced: vec![(statement(2), Displaced::Retracted)],
        };
        let outcome = score(&case(), &raw, &resolved);

        assert!(outcome.was_wrong_before());
        assert_eq!(outcome.rank_after, None);
        assert_eq!(outcome.stale_above_after, 1);
        assert!(outcome.is_wrong_after());
        assert!(outcome.regressed());
        assert!(!outcome.repaired());
    }

    #[test]
    fn repair_balance_keeps_components_through_cancellation_and_regression() {
        let repaired_raw = [claim(1, None, 1.0), claim(2, Some(1), 0.1)];
        let regressed_raw = [claim(2, None, 1.0)];
        let removed = Resolved {
            current: vec![],
            displaced: vec![(statement(2), Displaced::Retracted)],
        };
        let mut result = ProbeResult::default();
        result.observe(score(
            &case(),
            &repaired_raw,
            &resolve(&repaired_raw).expect("the fixture names no supersession cycle"),
        ));
        assert_eq!(result.repair_balance(), (1, 0, 1));
        result.observe(score(&case(), &regressed_raw, &removed));
        assert_eq!(result.repair_balance(), (1, 1, 0));
        assert_ne!(
            result.repair_balance(),
            ProbeResult::default().repair_balance()
        );
        result.observe(score(&case(), &regressed_raw, &removed));

        assert_eq!(
            result,
            ProbeResult {
                cases: 3,
                wrong_before: 1,
                wrong_after: 0,
                repaired: 1,
                regressed: 2,
                expected_absent: 0,
                stale_without_expected_before: 0,
                stale_without_expected_after: 0,
            }
        );
        assert_eq!(result.repair_balance(), (1, 2, -1));
        assert_eq!(
            result.summary(),
            "cases=3 wrong_before=1 wrong_after=0 repaired=1 regressed=2 expected_absent=0 stale_without_expected_before=0 stale_without_expected_after=0 net_repaired=-1"
        );
    }

    #[test]
    fn empty_probe_has_zero_counts_and_a_defined_summary() {
        let result = ProbeResult::default();

        assert_eq!(
            result,
            ProbeResult {
                cases: 0,
                wrong_before: 0,
                wrong_after: 0,
                repaired: 0,
                regressed: 0,
                expected_absent: 0,
                stale_without_expected_before: 0,
                stale_without_expected_after: 0,
            }
        );
        assert_eq!(result.repair_balance(), (0, 0, 0));
        assert_eq!(
            result.summary(),
            "cases=0 wrong_before=0 wrong_after=0 repaired=0 regressed=0 expected_absent=0 stale_without_expected_before=0 stale_without_expected_after=0 net_repaired=0"
        );
        assert_eq!(
            score(
                &case(),
                &[],
                &resolve(&[]).expect("the fixture names no supersession cycle")
            ),
            CaseOutcome {
                rank_before: None,
                rank_after: None,
                stale_above_before: 0,
                stale_above_after: 0,
            }
        );
    }

    #[test]
    fn repeated_expected_claim_uses_its_first_rank() {
        let raw = [
            claim(2, None, 1.0),
            claim(1, None, 0.9),
            claim(2, None, 0.8),
        ];
        let outcome = score(
            &case(),
            &raw,
            &resolve(&raw).expect("the fixture names no supersession cycle"),
        );

        assert_eq!(outcome.rank_before, Some(0));
        assert_eq!(outcome.rank_after, Some(0));
        assert_eq!(outcome.stale_above_before, 0);
        assert_eq!(outcome.stale_above_after, 0);
    }

    #[test]
    fn aggregate_counts_saturate_instead_of_wrapping() {
        let mut result = ProbeResult {
            cases: u32::MAX.saturating_sub(1),
            wrong_before: u32::MAX.saturating_sub(1),
            wrong_after: u32::MAX.saturating_sub(1),
            repaired: u32::MAX.saturating_sub(1),
            regressed: u32::MAX.saturating_sub(1),
            expected_absent: u32::MAX.saturating_sub(1),
            stale_without_expected_before: u32::MAX.saturating_sub(1),
            stale_without_expected_after: u32::MAX.saturating_sub(1),
        };
        result.observe(CaseOutcome {
            rank_before: None,
            rank_after: None,
            stale_above_before: 2,
            stale_above_after: 2,
        });
        result.observe(CaseOutcome {
            rank_before: Some(1),
            rank_after: Some(0),
            stale_above_before: 1,
            stale_above_after: 0,
        });
        result.observe(CaseOutcome {
            rank_before: Some(0),
            rank_after: None,
            stale_above_before: 0,
            stale_above_after: 0,
        });

        assert_eq!(
            result,
            ProbeResult {
                cases: u32::MAX,
                wrong_before: u32::MAX,
                wrong_after: u32::MAX,
                repaired: u32::MAX,
                regressed: u32::MAX,
                expected_absent: u32::MAX,
                stale_without_expected_before: u32::MAX,
                stale_without_expected_after: u32::MAX,
            }
        );
        assert_eq!(result.repair_balance(), (u32::MAX, u32::MAX, 0));
    }
}
