//! Resolve retrieved claims against the supersession links present in the result set.

use std::collections::{BTreeMap, BTreeSet};

use brain_core::ids::StatementId;

/// The predecessor named by a candidate's supersession link.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SupersededStatement(pub StatementId);

/// One candidate a lane returned, with what the chain says about it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    pub statement: StatementId,
    /// The statement this one replaced, if any.
    pub supersedes: Option<SupersededStatement>,
    /// A retracted claim must never be answered with, even without a successor.
    pub retracted: bool,
    /// When the claim is about, not when it was written.
    pub event_time_unix_nanos: u64,
    /// The lane's own score.
    pub score: f32,
}

/// Why a candidate is not the answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Displaced {
    /// A candidate in this same result set supersedes it.
    SupersededBy(StatementId),
    /// Retracted outright.
    Retracted,
}

/// What survives, and what was set aside and why.
#[derive(Debug, Clone, PartialEq)]
pub struct Resolved {
    /// Current claims, highest score first. Ties break on later event time,
    /// then ascending statement id. Scores use the floating-point total order.
    pub current: Vec<Candidate>,
    /// Claims set aside and their reasons, ordered by statement id. Callers
    /// can surface these when answering what was previously believed.
    pub displaced: Vec<(StatementId, Displaced)>,
}

/// A refusal to resolve corrupt supersession links.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SupersessionError {
    #[error("supersession cycle repeats statement {statement:?}")]
    Cycle { statement: StatementId },
}

/// Keep only the claims nothing in this set replaces.
///
/// Supersession is resolved only within the candidate set. A claim whose
/// successor was not retrieved survives: this set cannot prove that an absent
/// successor exists. A caller requiring that guarantee must widen the lane.
///
/// Retraction takes precedence in the reported reason. A retracted successor
/// still displaces its predecessor; retraction never restores an older claim.
/// When several candidates replace the same claim, the smallest successor id
/// is reported. Any cycle in these links refuses the entire resolution,
/// including cycles involving retracted candidates or competing successors.
pub fn resolve(candidates: &[Candidate]) -> Result<Resolved, SupersessionError> {
    let mut successor_of = BTreeMap::<StatementId, BTreeSet<StatementId>>::new();
    for candidate in candidates {
        if let Some(predecessor) = candidate.supersedes {
            successor_of
                .entry(predecessor.0)
                .or_default()
                .insert(candidate.statement);
        }
    }

    for statement in successor_of.keys() {
        chain_head(*statement, &successor_of)?;
    }

    let mut current = Vec::new();
    let mut displaced = Vec::new();
    for candidate in candidates {
        let reason = if candidate.retracted {
            Some(Displaced::Retracted)
        } else {
            successor_of
                .get(&candidate.statement)
                .and_then(BTreeSet::first)
                .copied()
                .map(Displaced::SupersededBy)
        };
        match reason {
            Some(reason) => displaced.push((candidate.statement, reason)),
            None => current.push(*candidate),
        }
    }

    current.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| right.event_time_unix_nanos.cmp(&left.event_time_unix_nanos))
            .then_with(|| left.statement.cmp(&right.statement))
    });
    displaced.sort_by_key(|(statement, _)| *statement);

    Ok(Resolved { current, displaced })
}

/// Follow the supplied links to a terminal successor.
///
/// Returns the start itself when it has no successor. With competing
/// successors, follows the smallest id at each link. Refuses every reachable
/// cycle, including cycles on branches outside that selected path. Only
/// supplied links are followed; no external claims are retrieved.
pub fn chain_head(
    start: StatementId,
    successor_of: &BTreeMap<StatementId, BTreeSet<StatementId>>,
) -> Result<StatementId, SupersessionError> {
    let mut active = BTreeSet::new();
    let mut completed = BTreeSet::new();
    let mut pending = vec![(start, false)];
    while let Some((statement, leaving)) = pending.pop() {
        if leaving {
            active.remove(&statement);
            completed.insert(statement);
            continue;
        }
        if completed.contains(&statement) {
            continue;
        }
        if !active.insert(statement) {
            return Err(SupersessionError::Cycle { statement });
        }
        pending.push((statement, true));
        if let Some(successors) = successor_of.get(&statement) {
            pending.extend(successors.iter().rev().map(|successor| (*successor, false)));
        }
    }

    let mut statement = start;
    loop {
        match successor_of.get(&statement).and_then(BTreeSet::first) {
            Some(successor) => statement = *successor,
            None => return Ok(statement),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        chain_head, resolve, Candidate, Displaced, SupersededStatement, SupersessionError,
    };
    use brain_core::ids::StatementId;
    use std::collections::{BTreeMap, BTreeSet};

    fn statement(id: u8) -> StatementId {
        StatementId::from_bytes([id; 16])
    }

    fn successors(links: &[(u8, u8)]) -> BTreeMap<StatementId, BTreeSet<StatementId>> {
        let mut successor_of = BTreeMap::<StatementId, BTreeSet<StatementId>>::new();
        for &(predecessor, successor) in links {
            successor_of
                .entry(statement(predecessor))
                .or_default()
                .insert(statement(successor));
        }
        successor_of
    }

    fn claim(id: u8, predecessor: Option<u8>, score: f32, event_time: u64) -> Candidate {
        Candidate {
            statement: statement(id),
            supersedes: predecessor.map(|id| SupersededStatement(statement(id))),
            retracted: false,
            event_time_unix_nanos: event_time,
            score,
        }
    }

    #[test]
    fn low_scoring_successor_displaces_high_scoring_predecessor() {
        let predecessor = claim(1, None, 0.99, 200);
        let successor = claim(2, Some(1), 0.01, 100);

        let resolved = resolve(&[predecessor, successor]).unwrap();

        assert!(predecessor.score > successor.score);
        assert_eq!(resolved.current, vec![successor]);
        assert_eq!(
            resolved.displaced,
            vec![(
                predecessor.statement,
                Displaced::SupersededBy(successor.statement)
            )]
        );
    }

    #[test]
    fn claim_survives_when_its_successor_was_not_retrieved() {
        let predecessor = claim(1, None, 0.9, 100);

        assert_eq!(
            resolve(&[predecessor]).unwrap(),
            super::Resolved {
                current: vec![predecessor],
                displaced: vec![],
            }
        );
    }

    #[test]
    fn chain_head_follows_a_supplied_successor_without_a_candidate_set() {
        let chain = successors(&[(1, 2)]);

        assert_eq!(chain_head(statement(1), &chain), Ok(statement(2)));
    }

    #[test]
    fn retraction_excludes_even_the_highest_scoring_claim() {
        let mut retracted = claim(1, None, f32::INFINITY, 200);
        retracted.retracted = true;
        let current = claim(2, None, 0.1, 100);

        let resolved = resolve(&[retracted, current]).unwrap();

        assert_eq!(resolved.current, vec![current]);
        assert_eq!(
            resolved.displaced,
            vec![(retracted.statement, Displaced::Retracted)]
        );
    }

    #[test]
    fn retracted_successor_does_not_restore_its_predecessor() {
        let predecessor = claim(1, None, 1.0, 100);
        let mut successor = claim(2, Some(1), 0.1, 200);
        successor.retracted = true;

        let resolved = resolve(&[successor, predecessor]).unwrap();

        assert_eq!(resolved.current, vec![]);
        assert_eq!(
            resolved.displaced,
            vec![
                (
                    predecessor.statement,
                    Displaced::SupersededBy(successor.statement)
                ),
                (successor.statement, Displaced::Retracted),
            ]
        );
    }

    #[test]
    fn three_claim_chain_returns_only_the_final_successor() {
        let first = claim(1, None, 0.9, 300);
        let second = claim(2, Some(1), 0.5, 200);
        let third = claim(3, Some(2), 0.1, 100);

        let resolved = resolve(&[second, third, first]).unwrap();

        assert_eq!(resolved.current, vec![third]);
        assert_eq!(
            resolved.displaced,
            vec![
                (first.statement, Displaced::SupersededBy(second.statement)),
                (second.statement, Displaced::SupersededBy(third.statement)),
            ]
        );
    }

    #[test]
    fn chain_head_returns_the_terminal_statement() {
        let chain = successors(&[(1, 2), (2, 3)]);

        assert_eq!(chain_head(statement(1), &chain), Ok(statement(3)));
        assert_eq!(chain_head(statement(3), &chain), Ok(statement(3)));
        assert_eq!(chain_head(statement(4), &BTreeMap::new()), Ok(statement(4)));
    }

    #[test]
    fn chain_head_terminates_and_refuses_a_two_statement_cycle() {
        let chain = successors(&[(1, 2), (2, 1)]);

        assert_eq!(
            chain_head(statement(1), &chain),
            Err(SupersessionError::Cycle {
                statement: statement(1)
            })
        );
        assert_eq!(
            chain_head(statement(2), &chain),
            Err(SupersessionError::Cycle {
                statement: statement(2)
            })
        );
    }

    #[test]
    fn chain_head_refuses_a_self_cycle() {
        let chain = successors(&[(1, 1)]);

        assert_eq!(
            chain_head(statement(1), &chain),
            Err(SupersessionError::Cycle {
                statement: statement(1)
            })
        );
    }

    #[test]
    fn chain_head_refuses_a_cycle_reached_from_outside() {
        let chain = successors(&[(1, 2), (2, 3), (3, 2)]);

        assert_eq!(
            chain_head(statement(1), &chain),
            Err(SupersessionError::Cycle {
                statement: statement(2)
            })
        );
    }

    #[test]
    fn chain_head_checks_competing_branches_and_allows_a_shared_terminal() {
        let chain = successors(&[(1, 2), (1, 3), (2, 4), (3, 4)]);

        assert_eq!(chain_head(statement(1), &chain), Ok(statement(4)));
    }

    #[test]
    fn chain_head_selects_the_smallest_successor_at_each_link() {
        let chain = successors(&[(1, 2), (1, 3), (2, 4)]);

        assert_eq!(chain_head(statement(1), &chain), Ok(statement(4)));
    }

    #[test]
    fn ranking_uses_score_then_event_time_then_statement_id() {
        let highest_score = claim(4, None, 0.9, 0);
        let later_event = claim(3, None, 0.5, 200);
        let smaller_id = claim(1, None, 0.5, 100);
        let larger_id = claim(2, None, 0.5, 100);
        let expected = vec![highest_score, later_event, smaller_id, larger_id];

        assert_eq!(
            resolve(&[larger_id, highest_score, smaller_id, later_event])
                .unwrap()
                .current,
            expected
        );
        assert_eq!(
            resolve(&[later_event, smaller_id, larger_id, highest_score])
                .unwrap()
                .current,
            expected
        );
    }

    #[test]
    fn floating_point_scores_have_a_total_order() {
        let scores = [
            f32::NEG_INFINITY,
            -0.0,
            0.0,
            f32::INFINITY,
            f32::from_bits(0x7fc0_0001),
        ];
        let candidates: Vec<_> = (1_u8..=5)
            .zip(scores)
            .map(|(id, score)| claim(id, None, score, 100))
            .collect();
        let resolved = resolve(&candidates).unwrap();
        let mut reversed = candidates.clone();
        reversed.reverse();
        let reordered = resolve(&reversed).unwrap();
        let expected_bits: Vec<_> = scores.iter().rev().map(|score| score.to_bits()).collect();

        assert_eq!(
            resolved
                .current
                .iter()
                .map(|claim| claim.score.to_bits())
                .collect::<Vec<_>>(),
            expected_bits
        );
        assert_eq!(
            reordered
                .current
                .iter()
                .map(|claim| claim.score.to_bits())
                .collect::<Vec<_>>(),
            expected_bits
        );
        assert_eq!(
            resolved
                .current
                .iter()
                .map(|claim| claim.statement)
                .collect::<Vec<_>>(),
            vec![
                statement(5),
                statement(4),
                statement(3),
                statement(2),
                statement(1)
            ]
        );
    }

    #[test]
    fn competing_successors_report_the_smallest_id_regardless_of_input_order() {
        let predecessor = claim(1, None, 1.0, 100);
        let smaller = claim(2, Some(1), 0.1, 200);
        let larger = claim(3, Some(1), 0.2, 300);
        let resolved = resolve(&[larger, predecessor, smaller]).unwrap();

        assert_eq!(resolved.current, vec![larger, smaller]);
        assert_eq!(
            resolved.displaced,
            vec![(
                predecessor.statement,
                Displaced::SupersededBy(smaller.statement)
            )]
        );
        assert_eq!(resolved, resolve(&[smaller, larger, predecessor]).unwrap());
    }

    #[test]
    fn retraction_is_reported_even_when_the_claim_is_also_superseded() {
        let mut predecessor = claim(1, None, 1.0, 100);
        predecessor.retracted = true;
        let successor = claim(2, Some(1), 0.1, 200);

        let resolved = resolve(&[predecessor, successor]).unwrap();

        assert_eq!(resolved.current, vec![successor]);
        assert_eq!(
            resolved.displaced,
            vec![(predecessor.statement, Displaced::Retracted)]
        );
    }

    #[test]
    fn cyclic_candidates_refuse_resolution() {
        let first = claim(1, Some(2), 0.9, 100);
        let second = claim(2, Some(1), 0.1, 200);

        assert_eq!(
            resolve(&[first, second]),
            Err(SupersessionError::Cycle {
                statement: first.statement
            })
        );
        assert_eq!(
            resolve(&[second, first]),
            Err(SupersessionError::Cycle {
                statement: first.statement
            })
        );
    }

    #[test]
    fn a_competing_terminal_successor_does_not_hide_a_cycle() {
        let first = claim(1, Some(3), 0.9, 100);
        let terminal = claim(2, Some(1), 0.5, 200);
        let cyclic_successor = claim(3, Some(1), 0.1, 300);

        assert_eq!(
            resolve(&[first, terminal, cyclic_successor]),
            Err(SupersessionError::Cycle {
                statement: first.statement
            })
        );
    }

    #[test]
    fn retraction_does_not_hide_a_cycle() {
        let first = claim(1, Some(2), 0.9, 100);
        let mut second = claim(2, Some(1), 0.1, 200);
        second.retracted = true;

        assert_eq!(
            resolve(&[first, second]),
            Err(SupersessionError::Cycle {
                statement: first.statement
            })
        );
    }

    #[test]
    fn empty_candidates_produce_empty_results() {
        let resolved = resolve(&[]).unwrap();

        assert_eq!(resolved.current, vec![]);
        assert_eq!(resolved.displaced, vec![]);
    }
}
