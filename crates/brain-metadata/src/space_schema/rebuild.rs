use std::num::NonZeroU64;

use brain_core::nodes::assertion_derivation::SchemaGenerationId;
use brain_core::MemoryId;
use brain_storage::wal::Lsn;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemaScan {
    Scanning {
        upper: MemoryId,
        cutoff_lsn: Lsn,
        after: Option<MemoryId>,
    },
    Exhausted,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaRebuildState {
    target: SchemaGenerationId,
    scan: SchemaScan,
    examined: u64,
    replaced: u64,
    skipped: u64,
    pending: u64,
    failed: u64,
}

/// A pending source revision. Its stored key includes the exact space owner and target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaRebuildTicket {
    target: SchemaGenerationId,
    memory_id: MemoryId,
    source_revision: NonZeroU64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemaTicketOutcome {
    Replaced,
    Skipped,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SchemaRebuildError {
    #[error("invalid schema rebuild memory id")]
    InvalidMemory,
    #[error("schema rebuild scan requires a WAL cutoff")]
    MissingCutoff,
    #[error("schema rebuild ticket requires a source revision")]
    MissingSourceRevision,
    #[error("schema rebuild target has changed")]
    StaleTarget,
    #[error("schema rebuild scan is exhausted")]
    ScanExhausted,
    #[error("schema rebuild page does not match the current scan bounds and cursor")]
    StaleCursor,
    #[error("schema rebuild cursor must advance within the scan bound")]
    InvalidCursor,
    #[error("schema rebuild counters exceed the examined candidate count")]
    InvalidCounts,
    #[error("schema rebuild counter overflow")]
    CounterOverflow,
    #[error("schema rebuild ticket is no longer pending")]
    TicketNotPending,
}

impl SchemaRebuildState {
    pub fn new(target: SchemaGenerationId, scan: SchemaScan) -> Result<Self, SchemaRebuildError> {
        if matches!(scan, SchemaScan::Scanning { after: Some(_), .. }) {
            return Err(SchemaRebuildError::InvalidCursor);
        }
        Self::from_parts(target, scan, 0, 0, 0, 0, 0)
    }

    pub fn from_parts(
        target: SchemaGenerationId,
        scan: SchemaScan,
        examined: u64,
        replaced: u64,
        skipped: u64,
        pending: u64,
        failed: u64,
    ) -> Result<Self, SchemaRebuildError> {
        if let SchemaScan::Scanning {
            upper,
            cutoff_lsn,
            after,
        } = scan
        {
            validate_memory_id(upper)?;
            if cutoff_lsn == Lsn::ZERO {
                return Err(SchemaRebuildError::MissingCutoff);
            }
            if let Some(after) = after {
                validate_cursor(upper, None, after)?;
            }
        }

        let accounted = replaced
            .checked_add(skipped)
            .and_then(|count| count.checked_add(pending))
            .and_then(|count| count.checked_add(failed))
            .ok_or(SchemaRebuildError::CounterOverflow)?;
        if accounted > examined {
            return Err(SchemaRebuildError::InvalidCounts);
        }

        Ok(Self {
            target,
            scan,
            examined,
            replaced,
            skipped,
            pending,
            failed,
        })
    }

    /// Advances a matching page. `None` for `next_after` exhausts the scan.
    pub fn advance_page(
        &mut self,
        target: SchemaGenerationId,
        expected_scan: SchemaScan,
        next_after: Option<MemoryId>,
        examined: u64,
        queued: u64,
    ) -> Result<(), SchemaRebuildError> {
        if target != self.target {
            return Err(SchemaRebuildError::StaleTarget);
        }
        let SchemaScan::Scanning {
            upper,
            cutoff_lsn,
            after,
        } = self.scan
        else {
            return Err(SchemaRebuildError::ScanExhausted);
        };
        if expected_scan != self.scan {
            return Err(SchemaRebuildError::StaleCursor);
        }
        let scan = if let Some(next) = next_after {
            validate_cursor(upper, after, next)?;
            SchemaScan::Scanning {
                upper,
                cutoff_lsn,
                after: Some(next),
            }
        } else {
            SchemaScan::Exhausted
        };
        if queued > examined {
            return Err(SchemaRebuildError::InvalidCounts);
        }
        let examined = self
            .examined
            .checked_add(examined)
            .ok_or(SchemaRebuildError::CounterOverflow)?;
        let pending = self
            .pending
            .checked_add(queued)
            .ok_or(SchemaRebuildError::CounterOverflow)?;

        self.scan = scan;
        self.examined = examined;
        self.pending = pending;
        Ok(())
    }

    /// Settles a live ticket loaded by its exact owner in the same transaction.
    /// On success the owner must remove that ticket when it persists the counters.
    pub fn settle_ticket(
        &mut self,
        pending_ticket: &mut Option<SchemaRebuildTicket>,
        outcome: SchemaTicketOutcome,
    ) -> Result<(), SchemaRebuildError> {
        let ticket = pending_ticket
            .as_ref()
            .ok_or(SchemaRebuildError::TicketNotPending)?;
        if ticket.target() != self.target {
            return Err(SchemaRebuildError::StaleTarget);
        }
        let pending = self
            .pending
            .checked_sub(1)
            .ok_or(SchemaRebuildError::TicketNotPending)?;
        let settled = match outcome {
            SchemaTicketOutcome::Replaced => &mut self.replaced,
            SchemaTicketOutcome::Skipped => &mut self.skipped,
            SchemaTicketOutcome::Failed => &mut self.failed,
        };
        *settled = settled
            .checked_add(1)
            .ok_or(SchemaRebuildError::CounterOverflow)?;
        self.pending = pending;
        *pending_ticket = None;
        Ok(())
    }

    #[must_use]
    pub const fn target(&self) -> SchemaGenerationId {
        self.target
    }

    #[must_use]
    pub const fn scan(&self) -> SchemaScan {
        self.scan
    }

    #[must_use]
    pub const fn examined(&self) -> u64 {
        self.examined
    }

    #[must_use]
    pub const fn replaced(&self) -> u64 {
        self.replaced
    }

    #[must_use]
    pub const fn skipped(&self) -> u64 {
        self.skipped
    }

    #[must_use]
    pub const fn pending(&self) -> u64 {
        self.pending
    }

    #[must_use]
    pub const fn failed(&self) -> u64 {
        self.failed
    }
}

impl SchemaRebuildTicket {
    pub fn new(
        target: SchemaGenerationId,
        memory_id: MemoryId,
        source_revision: u64,
    ) -> Result<Self, SchemaRebuildError> {
        validate_memory_id(memory_id)?;
        let source_revision =
            NonZeroU64::new(source_revision).ok_or(SchemaRebuildError::MissingSourceRevision)?;
        Ok(Self {
            target,
            memory_id,
            source_revision,
        })
    }

    #[must_use]
    pub const fn target(&self) -> SchemaGenerationId {
        self.target
    }

    #[must_use]
    pub const fn memory_id(&self) -> MemoryId {
        self.memory_id
    }

    #[must_use]
    pub const fn source_revision(&self) -> u64 {
        self.source_revision.get()
    }
}

fn validate_memory_id(memory_id: MemoryId) -> Result<(), SchemaRebuildError> {
    if memory_id == MemoryId::NULL || memory_id.reserved() != 0 {
        return Err(SchemaRebuildError::InvalidMemory);
    }
    Ok(())
}

fn validate_cursor(
    upper: MemoryId,
    after: Option<MemoryId>,
    next: MemoryId,
) -> Result<(), SchemaRebuildError> {
    validate_memory_id(next)?;
    if next.namespace() != upper.namespace() || next > upper || after.is_some_and(|key| next <= key)
    {
        return Err(SchemaRebuildError::InvalidCursor);
    }
    Ok(())
}
