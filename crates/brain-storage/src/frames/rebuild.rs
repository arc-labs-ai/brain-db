//! Pure rebuild plans over a space's authoritative vectors and sealed rows.
//!
//! Aid question text is recoverable from sealed memory artifacts and statement
//! rows. Rebuilding aid vectors requires an embedder, but no LLM or network.

/// A derived artefact a space rebuilds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Artefact {
    /// Traversal codes over the space's vectors.
    Codes,
    /// Lexical index over memory text.
    MemoryText,
    /// Lexical index over statement text.
    StatementText,
    /// Question-vector pools.
    Aids,
}

/// What rebuilding one artefact costs and needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step {
    pub artefact: Artefact,
    /// Rows the step scans.
    pub rows_to_scan: u64,
    /// Vector frames it opens; zero for an artefact built from rows.
    pub frames_to_open: u64,
    /// Whether the space holds the authoritative inputs for this artefact.
    ///
    /// False prevents declaring a complete rehydration. For aids, true still
    /// requires an embedder to vectorize the recoverable question text.
    pub self_sufficient: bool,
}

/// Order rebuild work to make reads cheap as early as possible.
///
/// Codes precede both lexical indexes; dropped aid pools come last. Each step
/// budgets at most one scan of the space's rows. Only codes open vector frames.
/// HyPE questions are sealed in the Questions section of
/// `ARTIFACT_SECTIONS_TABLE` (keyed by memory id plus section byte), and statement questions
/// are templated from their rows, so all planned steps are self-sufficient.
#[must_use]
pub fn plan(rows: u64, frames: u64, aids_were_dropped: bool) -> Vec<Step> {
    let mut steps = vec![
        Step {
            artefact: Artefact::Codes,
            rows_to_scan: rows,
            frames_to_open: frames,
            self_sufficient: true,
        },
        Step {
            artefact: Artefact::MemoryText,
            rows_to_scan: rows,
            frames_to_open: 0,
            self_sufficient: true,
        },
        Step {
            artefact: Artefact::StatementText,
            rows_to_scan: rows,
            frames_to_open: 0,
            self_sufficient: true,
        },
    ];
    if aids_were_dropped {
        steps.push(Step {
            artefact: Artefact::Aids,
            rows_to_scan: rows,
            frames_to_open: 0,
            self_sufficient: true,
        });
    }
    steps
}

/// Total scan work for admission, saturating at `u64::MAX`.
#[must_use]
pub fn total_rows_to_scan(plan: &[Step]) -> u64 {
    plan.iter()
        .fold(0_u64, |rows, step| rows.saturating_add(step.rows_to_scan))
}

/// Whether every planned artefact has recoverable authoritative inputs.
#[must_use]
pub fn fully_rehydratable(plan: &[Step]) -> bool {
    plan.iter().all(|step| step.self_sufficient)
}

/// What a read may do while a rebuild is incomplete.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DegradedRead {
    /// Codes absent: scan every frame exactly. Correct, and costs the space.
    ExactScanOnly,
    /// Lexical absent: the term lanes contribute nothing.
    NoLexicalLane,
    /// Aid pools absent: paraphrase recall is reduced.
    NoQuestionPools,
}

/// Describe unfinished work in codes, lexical, then question-pool order.
///
/// Either missing lexical index produces one lexical degradation. Artefacts
/// outside the plan and steps scanning zero rows do not degrade a read.
#[must_use]
pub fn degradation(plan: &[Step], done: &[Artefact]) -> Vec<DegradedRead> {
    let pending = |artefact| {
        !done.contains(&artefact)
            && plan
                .iter()
                .any(|step| step.artefact == artefact && step.rows_to_scan != 0)
    };
    let mut degraded = Vec::new();
    if pending(Artefact::Codes) {
        degraded.push(DegradedRead::ExactScanOnly);
    }
    if pending(Artefact::MemoryText) || pending(Artefact::StatementText) {
        degraded.push(DegradedRead::NoLexicalLane);
    }
    if pending(Artefact::Aids) {
        degraded.push(DegradedRead::NoQuestionPools);
    }
    degraded
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_come_first_then_lexical_indexes_then_aids() {
        let steps = plan(37, 5, true);
        let order: Vec<_> = steps.iter().map(|step| step.artefact).collect();
        assert_eq!(
            order,
            vec![
                Artefact::Codes,
                Artefact::MemoryText,
                Artefact::StatementText,
                Artefact::Aids,
            ],
        );
        assert_eq!(steps[0].frames_to_open, 5);
        assert_eq!(steps[1].frames_to_open, 0);
        assert_eq!(steps[2].frames_to_open, 0);
        assert_eq!(steps[3].frames_to_open, 0);
    }

    #[test]
    fn retained_aids_have_no_rebuild_step_or_degradation() {
        let steps = plan(37, 5, false);
        let order: Vec<_> = steps.iter().map(|step| step.artefact).collect();
        assert_eq!(
            order,
            vec![
                Artefact::Codes,
                Artefact::MemoryText,
                Artefact::StatementText
            ],
        );
        assert_eq!(
            degradation(&steps, &[]),
            vec![DegradedRead::ExactScanOnly, DegradedRead::NoLexicalLane],
        );
    }

    #[test]
    fn each_step_scans_at_most_the_space_rows_including_extremes() {
        for rows in [0, 1, 256, u64::MAX] {
            for aids_were_dropped in [false, true] {
                let steps = plan(rows, u64::MAX, aids_were_dropped);
                for step in steps {
                    assert!(step.rows_to_scan <= rows);
                    assert_eq!(step.rows_to_scan, rows);
                    assert_eq!(
                        step.frames_to_open,
                        if step.artefact == Artefact::Codes {
                            u64::MAX
                        } else {
                            0
                        },
                    );
                }
            }
        }
    }

    #[test]
    fn total_scan_work_sums_steps_and_saturates_on_overflow() {
        assert_eq!(total_rows_to_scan(&plan(37, 5, true)), 148);
        assert_eq!(total_rows_to_scan(&plan(37, 5, false)), 111);
        let steps = [
            Step {
                artefact: Artefact::Codes,
                rows_to_scan: 3,
                frames_to_open: 1,
                self_sufficient: true,
            },
            Step {
                artefact: Artefact::MemoryText,
                rows_to_scan: 7,
                frames_to_open: 0,
                self_sufficient: true,
            },
        ];
        assert_eq!(total_rows_to_scan(&steps), 10);
        assert_eq!(total_rows_to_scan(&plan(u64::MAX, 1, true)), u64::MAX);
        assert_eq!(total_rows_to_scan(&[]), 0);
    }

    #[test]
    fn aids_are_self_sufficient_from_sealed_hype_text_and_statement_templates() {
        let steps = plan(37, 5, true);
        assert_eq!(steps[3].artefact, Artefact::Aids);
        assert!(steps[3].self_sufficient);
        assert!(fully_rehydratable(&steps));
        assert!(fully_rehydratable(&plan(37, 5, false)));
        assert!(fully_rehydratable(&[]));
    }

    #[test]
    fn an_aids_step_without_recoverable_inputs_refuses_full_rehydration() {
        let mut steps = plan(37, 5, true);
        assert_eq!(steps[3].artefact, Artefact::Aids);
        steps[3].self_sufficient = false;
        assert!(!fully_rehydratable(&steps));
    }

    #[test]
    fn every_artefact_must_be_self_sufficient_for_full_rehydration() {
        for index in 0..4 {
            let mut steps = plan(37, 5, true);
            steps[index].self_sufficient = false;
            assert!(!fully_rehydratable(&steps), "{:?}", steps[index].artefact);
        }
    }

    #[test]
    fn nothing_done_requires_exact_scans_first_and_one_lexical_degradation() {
        assert_eq!(
            degradation(&plan(37, 5, true), &[]),
            vec![
                DegradedRead::ExactScanOnly,
                DegradedRead::NoLexicalLane,
                DegradedRead::NoQuestionPools,
            ],
        );
    }

    #[test]
    fn completed_codes_remove_exact_scan_degradation() {
        let degraded = degradation(&plan(37, 5, true), &[Artefact::Codes]);
        assert_eq!(
            degraded,
            vec![DegradedRead::NoLexicalLane, DegradedRead::NoQuestionPools],
        );
        assert!(!degraded.contains(&DegradedRead::ExactScanOnly));
    }

    #[test]
    fn either_unfinished_lexical_index_keeps_the_lexical_degradation() {
        let steps = plan(37, 5, true);
        for completed_lexical in [Artefact::MemoryText, Artefact::StatementText] {
            assert_eq!(
                degradation(
                    &steps,
                    &[Artefact::Codes, completed_lexical, Artefact::Aids]
                ),
                vec![DegradedRead::NoLexicalLane],
            );
        }
        assert_eq!(
            degradation(
                &steps,
                &[
                    Artefact::Codes,
                    Artefact::MemoryText,
                    Artefact::StatementText
                ],
            ),
            vec![DegradedRead::NoQuestionPools],
        );
    }

    #[test]
    fn everything_done_has_no_degradation() {
        let steps = plan(37, 5, true);
        let done: Vec<_> = steps.iter().map(|step| step.artefact).collect();
        assert_eq!(degradation(&steps, &done), vec![]);
        assert_eq!(degradation(&[], &[]), vec![]);
        assert_eq!(degradation(&[], &done), vec![]);
    }

    #[test]
    fn empty_space_scans_nothing_and_is_immediately_answerable() {
        for aids_were_dropped in [false, true] {
            let steps = plan(0, 0, aids_were_dropped);
            assert_eq!(steps[0].artefact, Artefact::Codes);
            assert!(steps.iter().all(|step| step.rows_to_scan == 0));
            assert!(steps.iter().all(|step| step.frames_to_open == 0));
            assert_eq!(total_rows_to_scan(&steps), 0);
            assert!(fully_rehydratable(&steps));
            assert_eq!(degradation(&steps, &[]), vec![]);
        }
    }
}
