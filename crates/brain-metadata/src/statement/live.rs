use brain_core::MemoryId;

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
        if statement.namespace_id != scope.namespace_id
            || statement.space_id_bytes != scope.space_id_bytes
            || statement.extracted_at_unix_nanos > effective_record_time
        {
            return None;
        }
        let eligible = match statement.record_invalidated_at_unix_nanos {
            Some(invalidated_at) => invalidated_at > effective_record_time,
            None => has_no_withdrawal(statement),
        };
        eligible.then_some(Self(()))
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
