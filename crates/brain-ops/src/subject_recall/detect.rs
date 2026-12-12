use std::cmp::Reverse;
use std::ops::Range;

use brain_core::EntityId;
use brain_metadata::entity::ops::fold_name;
use brain_metadata::entity::subject_names::{
    subject_name_tag, subject_name_tag_normalized, SubjectNames,
};
use brain_metadata::tables::entity_mention::{EntityKeys, NameTag};
use brain_metadata::tables::scope::RowScope;
use brain_planner::executor::QueryExecutionError;

use super::scorer::{records_error, SubjectWork, WorkUnit};
use super::{SubjectRecallLimits, MAX_NAME_WINDOW};
use crate::handlers::limits::ENTITY_NAME_MAX_BYTES;

struct CueWindows {
    folded: String,
    tokens: Vec<Range<usize>>,
    proper: Vec<bool>,
}

impl CueWindows {
    fn fold(cue: &str, limits: SubjectRecallLimits) -> Self {
        let mut joined = String::with_capacity(cue.len());
        let mut proper = Vec::with_capacity(limits.max_cue_tokens());
        for (index, token) in cue
            .split_whitespace()
            .map(|token| token.trim_matches(|ch: char| !ch.is_alphanumeric()))
            .filter(|token| !token.is_empty())
            .take(limits.max_cue_tokens())
            .enumerate()
        {
            if index != 0 {
                joined.push(' ');
            }
            proper.push(index != 0 && token.starts_with(char::is_uppercase));
            joined.push_str(token);
        }
        let folded = fold_name(&joined);
        let mut tokens = Vec::with_capacity(limits.max_cue_tokens());
        let mut start = 0;
        for token in folded.split_terminator(' ') {
            let end = start + token.len();
            tokens.push(start..end);
            start = end + 1;
        }
        debug_assert_eq!(tokens.len(), proper.len());
        Self {
            folded,
            tokens,
            proper,
        }
    }

    fn windows(&self) -> impl Iterator<Item = Window> + '_ {
        (1..=MAX_NAME_WINDOW.min(self.tokens.len()))
            .rev()
            .flat_map(|len| (0..=self.tokens.len() - len).map(move |start| Window { start, len }))
    }

    fn spelling(&self, window: Window) -> &str {
        &self.folded
            [self.tokens[window.start].start..self.tokens[window.start + window.len - 1].end]
    }

    fn proper(&self, window: Window) -> bool {
        self.proper[window.start..window.start + window.len]
            .iter()
            .all(|proper| *proper)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Window {
    start: usize,
    len: usize,
}

impl Window {
    fn mask(self) -> u64 {
        ((1 << self.len) - 1) << self.start
    }
}

pub struct SubjectCandidates {
    candidates: Vec<Candidate>,
    work: SubjectWork,
    cue: Option<CueWindows>,
    hint: String,
}

impl SubjectCandidates {
    pub fn is_empty(&self) -> bool {
        self.candidates.is_empty()
    }

    pub fn len(&self) -> usize {
        self.candidates.len()
    }

    pub fn work(&self) -> SubjectWork {
        self.work
    }

    pub fn entities(&self) -> impl Iterator<Item = EntityId> + '_ {
        self.candidates.iter().map(|candidate| candidate.entity)
    }

    pub fn spelling(&self, entity: EntityId) -> Option<&str> {
        let candidate = self
            .candidates
            .iter()
            .find(|candidate| candidate.entity == entity)?;
        Some(match &self.cue {
            Some(cue) => cue.spelling(candidate.window),
            None => &self.hint,
        })
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    entity: EntityId,
    window: Window,
    proper: bool,
}

impl Candidate {
    fn outranks(&self, other: &Self) -> bool {
        let priority = |candidate: &Self| {
            (
                Reverse(candidate.window.len),
                Reverse(candidate.proper),
                candidate.window.start,
                candidate.entity.to_bytes(),
            )
        };
        priority(self) < priority(other)
    }
}

struct CandidateSet {
    slots: Vec<Candidate>,
    capacity: usize,
}

impl CandidateSet {
    fn offer(&mut self, candidate: Candidate) {
        if let Some(index) = self
            .slots
            .iter()
            .position(|slot| slot.entity == candidate.entity)
        {
            if !candidate.outranks(&self.slots[index]) {
                return;
            }
            self.slots.remove(index);
        } else if self.slots.len() == self.capacity {
            if !self
                .slots
                .last()
                .is_some_and(|last| candidate.outranks(last))
            {
                return;
            }
            self.slots.pop();
        }
        let index = self.slots.partition_point(|slot| slot.outranks(&candidate));
        self.slots.insert(index, candidate);
    }
}

pub fn detect_subjects(
    snapshot: &redb::ReadTransaction,
    scope: RowScope,
    keys: &dyn EntityKeys,
    hint: &str,
    cue: &str,
    limits: SubjectRecallLimits,
    check: &dyn Fn() -> Result<(), QueryExecutionError>,
) -> Result<SubjectCandidates, QueryExecutionError> {
    let mut result = SubjectCandidates {
        candidates: Vec::new(),
        work: SubjectWork::default(),
        cue: None,
        hint: String::new(),
    };
    if !limits.enabled() {
        return Ok(result);
    }
    let capacity = 4 * limits.max_subjects();
    let mut set = CandidateSet {
        capacity,
        slots: Vec::with_capacity(capacity),
    };
    let reserved = SubjectRecallLimits::windows(limits.max_cue_tokens());
    let entry_budget = limits.max_name_probes() - reserved;
    let mut names = None;
    let mut lookup = |tag, window, proper| {
        check()?;
        result.work.charge(WorkUnit::Window);
        if names.is_none() {
            names = Some(SubjectNames::open(snapshot).map_err(records_error)?);
        }
        let take = capacity.min(
            entry_budget
                .saturating_sub(result.work.name_entries() as usize)
                .max(1),
        );
        let mut matched = false;
        for entry in names
            .as_ref()
            .expect("subject names are open")
            .entities(scope, tag)
            .map_err(records_error)?
            .take(take)
        {
            result.work.charge(WorkUnit::NameEntry);
            set.offer(Candidate {
                entity: entry.map_err(records_error)?,
                window,
                proper,
            });
            matched = true;
        }
        Ok::<bool, QueryExecutionError>(matched)
    };

    let hint = hint.trim();
    if !hint.is_empty() {
        if hint.len() <= ENTITY_NAME_MAX_BYTES {
            check()?;
            if let Some(tag) = subject_name_tag(keys, hint).map_err(records_error)? {
                lookup(tag, Window { start: 0, len: 1 }, true)?;
                result.hint = hint.to_owned();
            }
        }
    } else {
        let cue = CueWindows::fold(cue, limits);
        let mut seen: Vec<NameTag> =
            Vec::with_capacity(SubjectRecallLimits::windows(cue.tokens.len()));
        let mut covered = 0;
        let mut matched_this_len = 0;
        let mut len = MAX_NAME_WINDOW;
        for window in cue.windows() {
            if window.len != len {
                covered |= matched_this_len;
                matched_this_len = 0;
                len = window.len;
            }
            let mask = window.mask();
            let spelling = cue.spelling(window);
            if covered & mask == mask || spelling.len() > ENTITY_NAME_MAX_BYTES {
                continue;
            }
            check()?;
            let Some(tag) = subject_name_tag_normalized(keys, spelling).map_err(records_error)?
            else {
                continue;
            };
            if seen.contains(&tag) {
                continue;
            }
            seen.push(tag);
            if lookup(tag, window, cue.proper(window))? {
                matched_this_len |= mask;
            }
        }
        result.cue = Some(cue);
    }
    result.candidates = set.slots;
    Ok(result)
}
