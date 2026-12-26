use std::collections::HashMap;
use std::mem::size_of;

use brain_core::MemoryId;
use brain_index::{RankedItem, RankedItemId};

use crate::query::{PhysicalRowPlan, RankedFusion, RowStream};
use crate::retrieval::fusion::{sort_by_fused_score, FusedItem, RetrieverContribution, DEFAULT_K};
use crate::retrieval::router::Retriever;

use super::identity::{Identity, IdentityDomain};
use super::provenance::Samples;
use super::runner::{value, Engine, Pull};
use super::scratch::Scratch;
use super::{
    FrontierReservation, ProjectedRow, PullError, PulledRow, QueryFault, QueryStop, RowStep,
    WorkBudget,
};

#[derive(Default)]
struct ReciprocalRank(f64);

impl ReciprocalRank {
    fn add(&mut self, k: u32, position: u64) {
        self.0 += 1.0 / (f64::from(k) + position as f64);
    }
}

struct FusionRow {
    first: PulledRow,
    evidence: Samples,
    score: ReciprocalRank,
    last_input: usize,
    _memory: FrontierReservation,
}

pub fn fuse<'a>(
    engine: Engine<'a>,
    plan: &'a PhysicalRowPlan,
    k: u32,
    limit: usize,
    budget: &WorkBudget,
) -> Result<Pull<'a>, PullError> {
    let RowStream::Ranked(identity) = plan.contract().stream() else {
        return Err(QueryFault::InvalidStrategy.into());
    };
    let mut output = None;
    Pull::new(
        move |budget: &mut WorkBudget| {
            if output.is_none() {
                let mut groups: HashMap<Box<[u8]>, FusionRow> = HashMap::new();
                'lanes: for (lane, input) in plan.inputs().iter().enumerate() {
                    let mut input = engine.open(input, budget)?;
                    let mut position = 0;
                    loop {
                        let row = match super::RowPull::pull(&mut input, budget) {
                            Ok(RowStep::Row(row)) => row,
                            Ok(RowStep::Exhausted) => break,
                            Ok(RowStep::Stopped(QueryStop::Rows))
                            | Err(PullError::Stopped(QueryStop::Rows)) => break 'lanes,
                            Ok(RowStep::Stopped(stop)) | Err(PullError::Stopped(stop)) => {
                                return Ok(RowStep::Stopped(stop))
                            }
                            Err(error) => return Err(error),
                        };
                        position += 1;
                        let mut key = Identity::new(IdentityDomain::Rank, budget)?;
                        for &var in identity.iter() {
                            budget.charge(1)?;
                            key.scalar(value(row.row(), var)?, budget)?;
                        }
                        if let Some(entry) = groups.get_mut(key.bytes()) {
                            if entry.last_input != lane {
                                entry.score.add(k, position);
                                entry.last_input = lane;
                            }
                            entry.evidence.add(&row.proof, budget);
                        } else {
                            // One bucket, its key and a vacant slot for hash-table growth.
                            let bytes = 2 * size_of::<(Box<[u8]>, FusionRow)>() + key.bytes().len();
                            let memory = budget.reserve(bytes)?;
                            let mut evidence = Samples::new(budget)?;
                            evidence.add(&row.proof, budget);
                            let mut score = ReciprocalRank::default();
                            score.add(k, position);
                            groups.insert(
                                key.bytes().into(),
                                FusionRow {
                                    first: row,
                                    evidence,
                                    score,
                                    last_input: lane,
                                    _memory: memory,
                                },
                            );
                        }
                    }
                }
                let count = groups.len();
                let comparisons =
                    count.saturating_mul(usize::BITS as usize - count.leading_zeros() as usize);
                budget.charge(comparisons)?;
                let mut sorted = Scratch::default();
                for group in groups {
                    sorted.push(group, budget)?;
                }
                sorted.sort_unstable_by(|(left_key, left), (right_key, right)| {
                    left.score
                        .0
                        .total_cmp(&right.score.0)
                        .then_with(|| right_key.cmp(left_key))
                });
                output = Some((sorted, limit));
            }
            let (sorted, remaining) = output.as_mut().expect("fusion has collected its inputs");
            if *remaining == 0 {
                return Ok(RowStep::Exhausted);
            }
            let Some((_, entry)) = sorted.pop() else {
                return Ok(RowStep::Exhausted);
            };
            *remaining -= 1;
            let mut out = ProjectedRow::new(plan.contract(), budget)?
                .with_proof(entry.evidence.finish(false, budget)?);
            for value in entry.first.row().values() {
                budget.charge(1)?;
                out.push(value)?;
            }
            let mut out = out.copy_identity(entry.first.row().identity())?;
            out.rank_score = Some(entry.score.0);
            Ok(RowStep::Row(out))
        },
        budget,
    )
}

/// Fuses preordered resident lanes in their admitted positions.
pub fn fuse_admitted(
    lanes: &[(Retriever, &[RankedItem])],
    plan: RankedFusion,
    mut check: impl FnMut() -> Result<(), QueryStop>,
) -> Result<Vec<FusedItem>, PullError> {
    let mut groups = HashMap::<RankedItemId, (ReciprocalRank, Vec<RetrieverContribution>)>::new();
    for &(retriever, lane) in lanes {
        for item in lane {
            check()?;
            if groups.len() == plan.candidates() && !groups.contains_key(&item.id) {
                return Err(QueryStop::Rows.into());
            }
            let (score, evidence) = groups.entry(item.id).or_default();
            if retriever == Retriever::Lexical
                && evidence.iter().any(|vote| vote.retriever == retriever)
            {
                continue;
            }
            score.add(plan.smoothing(), u64::from(item.rank));
            evidence.push(RetrieverContribution {
                retriever,
                rank: item.rank,
                raw_score: item.score,
            });
        }
    }
    let mut ranks: Vec<_> = groups
        .into_iter()
        .map(|(id, (score, contributing))| FusedItem {
            id,
            contributing,
            fused_score: score.0,
            rerank_score: None,
        })
        .collect();
    sort_by_fused_score(&mut ranks);
    Ok(ranks)
}

pub struct Reach<T> {
    pub id: MemoryId,
    pub score: f64,
    pub proof: T,
}

pub enum ReachAdmission {
    Annotated,
    Added,
    AtCapacity,
}

/// Admitted reach adds provenance and places new identities below every input rank.
pub fn attach_reach<T>(
    ranks: &mut Vec<FusedItem>,
    mut reached: Vec<Reach<T>>,
    ceiling: usize,
    additional: usize,
    mut observe: impl FnMut(T, ReachAdmission),
) {
    reached.sort_unstable_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.id.cmp(&right.id))
    });
    let found: HashMap<_, _> = ranks
        .iter()
        .enumerate()
        .map(|(at, item)| (item.id, at))
        .collect();
    let fallback = 1.0 / (f64::from(DEFAULT_K) + 1.0);
    let scores = ranks.iter().map(|item| item.fused_score);
    let floor = scores
        .clone()
        .reduce(f64::min)
        .unwrap_or(fallback)
        .next_down();
    let top = scores.reduce(f64::max).unwrap_or(fallback);
    let mut capacity = ceiling.saturating_sub(ranks.len()).min(additional);
    for (position, reach) in reached.into_iter().enumerate() {
        let id = RankedItemId::Memory(reach.id);
        let contribution = RetrieverContribution {
            retriever: Retriever::Graph,
            rank: position as u32 + 1,
            raw_score: reach.score as f32,
        };
        let admission = if let Some(&at) = found.get(&id) {
            ranks[at].contributing.push(contribution);
            ReachAdmission::Annotated
        } else if capacity == 0 {
            ReachAdmission::AtCapacity
        } else {
            capacity -= 1;
            let share = if top > 0.0 {
                (reach.score / top).clamp(0.0, 1.0)
            } else {
                0.0
            };
            ranks.push(FusedItem {
                id,
                fused_score: floor * share,
                contributing: vec![contribution],
                rerank_score: None,
            });
            ReachAdmission::Added
        };
        observe(reach.proof, admission);
    }
    sort_by_fused_score(ranks);
}
