use std::time::Instant;

use brain_core::StatementId;
use redb::StorageError;

use super::{IndexKey, ScopedRead, ScopedReadError, VisibleClaim, VisibleEntity};
use crate::{RecordStamp, VersionRow};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CursorStop {
    Rows,
    Work,
    Deadline,
}

/// Grants cover the seek, physical entries (including lookahead) and row probes.
pub struct CursorBudget {
    rows: usize,
    work: usize,
    deadline: Option<Instant>,
    visited: usize,
    spent: usize,
    lookups: usize,
}

impl CursorBudget {
    #[must_use]
    pub const fn new(rows: usize, work: usize, deadline: Option<Instant>) -> Self {
        Self {
            rows,
            work,
            deadline,
            visited: 0,
            spent: 0,
            lookups: 0,
        }
    }

    #[must_use]
    pub const fn visited(&self) -> usize {
        self.visited
    }

    #[must_use]
    pub const fn lookups(&self) -> usize {
        self.lookups
    }

    #[must_use]
    pub const fn spent(&self) -> usize {
        self.spent
    }

    pub fn charge(&mut self) -> Result<(), ScopedReadError> {
        if self.deadline.is_some_and(|time| Instant::now() >= time) {
            return Err(ScopedReadError::Stopped(CursorStop::Deadline));
        }
        self.work = self
            .work
            .checked_sub(1)
            .ok_or(ScopedReadError::Stopped(CursorStop::Work))?;
        self.spent += 1;
        Ok(())
    }

    pub fn lookup(&mut self) -> Result<(), ScopedReadError> {
        self.charge()?;
        self.lookups += 1;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CandidateRefusal {
    DifferentVersion,
    Invisible,
    NotAdmitted,
}

// Returned rows own their decoded data; the cursor does not allocate a box per row.
#[allow(clippy::large_enum_variant)]
pub enum CursorItem {
    Claim(VisibleClaim),
    Entity(VisibleEntity),
    Refused(CandidateRefusal),
    Exhausted,
    Stopped(CursorStop),
}

#[derive(Clone, Copy)]
pub enum Candidate {
    Claim(StatementId, Option<RecordStamp>),
    Entity(VersionRow),
}

type CandidateResult = Result<Candidate, StorageError>;

pub struct RowCursor<'read, 'pin, I> {
    read: &'read ScopedRead<'pin>,
    key: IndexKey,
    candidates: I,
    finished: Option<CursorStop>,
    exhausted: bool,
}

impl<'pin> ScopedRead<'pin> {
    pub fn cursor(
        &self,
        key: IndexKey,
        budget: &mut CursorBudget,
    ) -> Result<RowCursor<'_, 'pin, impl Iterator<Item = CandidateResult> + '_>, ScopedReadError>
    {
        budget.charge()?;
        let claim_range = self.claim_candidates(key)?;
        let entity_range = self.entity_candidates(key)?;
        let point = match key {
            IndexKey::Claim(id) => Some(Candidate::Claim(id, None)),
            IndexKey::Entity(id) => Some(Candidate::Entity(VersionRow::Entity(id))),
            _ => None,
        };
        let candidates = point
            .into_iter()
            .map(Ok)
            .chain(claim_range)
            .chain(entity_range);
        Ok(RowCursor {
            read: self,
            key,
            candidates,
            finished: None,
            exhausted: false,
        })
    }
}

impl<I: Iterator<Item = CandidateResult>> RowCursor<'_, '_, I> {
    pub fn next(&mut self, budget: &mut CursorBudget) -> Result<CursorItem, ScopedReadError> {
        if let Some(stop) = self.finished {
            return Ok(CursorItem::Stopped(stop));
        }
        if self.exhausted {
            return Ok(CursorItem::Exhausted);
        }
        match self.read_candidate(budget) {
            Err(ScopedReadError::Stopped(stop)) => {
                self.finished = Some(stop);
                Ok(CursorItem::Stopped(stop))
            }
            item => item,
        }
    }

    fn read_candidate(&mut self, budget: &mut CursorBudget) -> Result<CursorItem, ScopedReadError> {
        budget.charge()?;
        let Some(candidate) = self.candidates.next().transpose()? else {
            self.exhausted = true;
            return Ok(CursorItem::Exhausted);
        };
        budget.rows = budget
            .rows
            .checked_sub(1)
            .ok_or(ScopedReadError::Stopped(CursorStop::Rows))?;
        budget.visited += 1;
        match candidate {
            Candidate::Claim(id, version) => self.read.claim(self.key, id, version, budget),
            Candidate::Entity(row) => self.read.entity(self.key, row, budget),
        }
    }
}
