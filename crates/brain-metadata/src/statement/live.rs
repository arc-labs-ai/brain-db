use brain_core::nodes::relation::ValidityInterval;
use brain_core::MemoryId;

use crate::{Snapshot, VersionWindow};

use crate::tables::{memory::MemoryMetadata, scope::RowScope, statement::StatementMetadata};

use super::resolve::currency_byte;

pub fn withdrawn_by_operation(currency: u8) -> bool {
    matches!(
        currency,
        currency_byte::SUPERSEDED | currency_byte::RETRACTED | currency_byte::VOIDED
    )
}

pub fn has_no_withdrawal(statement: &StatementMetadata) -> bool {
    statement.tombstoned == 0
        && statement.superseded_by_bytes.is_none()
        && !withdrawn_by_operation(statement.currency)
}

/// The record-axis instant a read sees claims at: the record as it stands,
/// or as it stood at an as-of instant. At an as-of instant a claim extracted
/// later does not exist yet, and a supersession, retraction, void, tombstone
/// or forget recorded later has not happened yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordView {
    Present,
    AsOf(u64),
}

impl RecordView {
    /// The view of a read with an optional as-of record instant.
    pub fn at(as_of: Option<u64>) -> Self {
        as_of.map_or(Self::Present, Self::AsOf)
    }

    /// Whether the record held `statement` at this view: always at present;
    /// at an as-of instant, only a claim extracted at or before it.
    pub fn holds(self, statement: &StatementMetadata) -> bool {
        match self {
            Self::Present => true,
            Self::AsOf(at) => statement.extracted_at_unix_nanos <= at,
        }
    }

    /// Whether the record ended `statement` only after this view. Such a
    /// claim reads as it stood before its end: unwithdrawn, untombstoned and
    /// open.
    pub fn ended_later(self, statement: &StatementMetadata) -> bool {
        match self {
            Self::Present => false,
            Self::AsOf(at) => record_end(statement).is_some_and(|end| end > at),
        }
    }

    /// Whether an operation — supersession, retraction or void — had
    /// withdrawn `statement` at this view.
    pub fn withdrawn(self, statement: &StatementMetadata) -> bool {
        withdrawn_by_operation(statement.currency) && !self.ended_later(statement)
    }

    /// Whether `statement` stood contested at this view: its cell disputes
    /// its value and no claim there is current. At an as-of instant, only a
    /// contest that began at or before it.
    pub fn contested(self, statement: &StatementMetadata) -> bool {
        statement.tombstoned == 0
            && statement.currency == currency_byte::CONTESTED
            && match self {
                Self::Present => true,
                Self::AsOf(at) => statement.state_since_unix_nanos <= at,
            }
    }
}

/// The record-axis instant the record stopped believing `statement`, or
/// `None` while it still does.
fn record_end(statement: &StatementMetadata) -> Option<u64> {
    if has_no_withdrawal(statement) {
        return None;
    }
    Some(
        statement
            .record_invalidated_at_unix_nanos
            .unwrap_or(statement.state_since_unix_nanos),
    )
}

pub struct StatementEligibility(());

impl StatementEligibility {
    /// Requires a statement in scope, extracted by the effective record time.
    /// It must be invalidated strictly after that time, or, without an invalidation
    /// timestamp, be free of tombstones, supersession, and withdrawal.
    pub fn at(
        statement: &StatementMetadata,
        scope: RowScope,
        effective_record_time: u64,
    ) -> Option<Self> {
        let recorded_until = statement.record_invalidated_at_unix_nanos;
        if statement.scope() != scope || (recorded_until.is_none() && !has_no_withdrawal(statement))
        {
            return None;
        }
        let version = VersionWindow::new(
            statement.extracted_at_unix_nanos,
            recorded_until,
            ValidityInterval::stored(
                statement.valid_from_unix_nanos,
                statement.valid_to_unix_nanos,
            ),
        );
        Snapshot::recorded_at(effective_record_time)
            .sees(version)
            .then_some(Self(()))
    }

    /// Embedding maintenance requires a non-withdrawn statement with exactly one
    /// inline citation in scope and no overflow evidence.
    pub fn for_embedding(
        statement: &StatementMetadata,
        scope: RowScope,
    ) -> Option<(Self, MemoryId)> {
        if statement.scope() != scope
            || !has_no_withdrawal(statement)
            || statement.evidence_overflow_id_bytes.is_some()
        {
            return None;
        }
        let [source] = statement.evidence_inline.as_slice() else {
            return None;
        };
        let memory = MemoryId::from_be_bytes(source.memory_id_bytes);
        (memory.namespace().raw() == scope.namespace_id).then_some((Self(()), memory))
    }

    /// Accepts an active row in scope for the exact cited memory.
    pub fn accepts_source(
        &self,
        source: &MemoryMetadata,
        memory: MemoryId,
        scope: RowScope,
    ) -> bool {
        source.memory_id_bytes == memory.to_be_bytes()
            && source.namespace_id == scope.namespace_id
            && source.space_id_bytes == scope.space_id_bytes
            && source.is_active()
    }
}
