use std::time::Instant;

use brain_core::StatementId;
use redb::StorageError;

use super::{IndexKey, ScopedRead, ScopedReadError, VisibleClaim, VisibleEntity};
use crate::{RecordStamp, VersionRow};

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum CursorStop {
    #[error("query candidate row grant exhausted")]
    Rows,
    #[error("query work grant exhausted")]
    Work,
    #[error("query deadline elapsed")]
    Deadline,
    #[error("query frontier byte grant exhausted")]
    Frontier,
    #[error("query cancelled")]
    Cancelled,
}

/// Work charged before an index seek or an iterator advance.
pub trait ReadWork {
    fn charge_many(&mut self, units: usize) -> Result<(), ScopedReadError>;

    fn charge(&mut self) -> Result<(), ScopedReadError> {
        self.charge_many(1)
    }
}

/// Accounting supplied by the caller of one scoped read.
pub trait ReadBudget: ReadWork {
    type Scratch;

    fn candidate(&mut self) -> Result<(), ScopedReadError>;
    fn reserve_scratch(&mut self, bytes: usize) -> Result<Self::Scratch, ScopedReadError>;

    /// Keep decoded row storage charged through the caller's admission and projection.
    fn retain_bytes(&mut self, bytes: usize) -> Result<(), ScopedReadError>;

    fn lookup(&mut self) -> Result<(), ScopedReadError> {
        self.charge()
    }

    fn evidence_candidate(&mut self) -> Result<(), ScopedReadError> {
        self.charge()
    }
}

/// Grants cover the seek, physical entries (including lookahead) and row probes.
pub struct CursorBudget {
    rows: usize,
    work: usize,
    deadline: Option<Instant>,
    visited: usize,
    spent: usize,
    lookups: usize,
    evidence_candidates: Option<usize>,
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
            evidence_candidates: None,
        }
    }

    #[must_use]
    pub fn with_evidence_candidates(mut self) -> Self {
        self.evidence_candidates = Some(self.rows);
        self
    }

    #[must_use]
    pub fn evidence_visited(&self) -> usize {
        self.evidence_candidates
            .map_or(0, |limit| limit - self.rows)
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
}

impl ReadWork for CursorBudget {
    fn charge_many(&mut self, units: usize) -> Result<(), ScopedReadError> {
        if self.deadline.is_some_and(|time| Instant::now() >= time) {
            return Err(ScopedReadError::Stopped(CursorStop::Deadline));
        }
        self.work = self
            .work
            .checked_sub(units)
            .ok_or(ScopedReadError::Stopped(CursorStop::Work))?;
        self.spent += units;
        Ok(())
    }
}

impl ReadBudget for CursorBudget {
    type Scratch = ();

    fn lookup(&mut self) -> Result<(), ScopedReadError> {
        self.charge()?;
        self.lookups += 1;
        Ok(())
    }

    fn candidate(&mut self) -> Result<(), ScopedReadError> {
        self.rows = self
            .rows
            .checked_sub(1)
            .ok_or(ScopedReadError::Stopped(CursorStop::Rows))?;
        self.visited += 1;
        Ok(())
    }

    fn evidence_candidate(&mut self) -> Result<(), ScopedReadError> {
        self.charge()?;
        if self.evidence_candidates.is_some() {
            self.candidate()?;
        }
        Ok(())
    }

    fn reserve_scratch(&mut self, _bytes: usize) -> Result<Self::Scratch, ScopedReadError> {
        Ok(())
    }

    fn retain_bytes(&mut self, _bytes: usize) -> Result<(), ScopedReadError> {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CandidateRefusal {
    DifferentVersion,
    Invisible,
    NotAdmitted,
    ExcludedSources,
    UnavailableSources,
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
    recorded: bool,
}

impl<'pin> ScopedRead<'pin> {
    pub fn cursor<'read>(
        &'read self,
        key: IndexKey,
        budget: &mut dyn ReadWork,
    ) -> Result<
        RowCursor<'read, 'pin, impl Iterator<Item = CandidateResult> + 'read>,
        ScopedReadError,
    > {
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
            recorded: false,
        })
    }
}

impl<I: Iterator<Item = CandidateResult>> RowCursor<'_, '_, I> {
    pub fn recorded(mut self) -> Self {
        self.recorded = true;
        self
    }

    pub fn next(&mut self, budget: &mut impl ReadBudget) -> Result<CursorItem, ScopedReadError> {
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

    fn read_candidate(
        &mut self,
        budget: &mut impl ReadBudget,
    ) -> Result<CursorItem, ScopedReadError> {
        budget.charge()?;
        let Some(candidate) = self.candidates.next().transpose()? else {
            self.exhausted = true;
            return Ok(CursorItem::Exhausted);
        };
        budget.candidate()?;
        match candidate {
            Candidate::Claim(id, version) if self.recorded => {
                self.read.recorded_claim(self.key, id, version, budget)
            }
            Candidate::Claim(id, version) => self.read.claim(self.key, id, version, budget),
            Candidate::Entity(row) => self.read.entity(self.key, row, budget),
        }
    }
}
