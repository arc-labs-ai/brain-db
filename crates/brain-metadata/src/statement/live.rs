use brain_core::MemoryId;

use crate::tables::{memory::MemoryMetadata, scope::RowScope, statement::StatementMetadata};

use super::resolve::currency_byte;

pub fn withdrawn_by_operation(currency: u8) -> bool {
    matches!(
        currency,
        currency_byte::SUPERSEDED | currency_byte::RETRACTED | currency_byte::VOIDED
    )
}

pub struct StatementEligibility {
    source: MemoryId,
}

impl StatementEligibility {
    pub fn of(statement: &StatementMetadata, scope: RowScope) -> Option<Self> {
        if statement.namespace_id != scope.namespace_id
            || statement.space_id_bytes != scope.space_id_bytes
            || statement.tombstoned != 0
            || statement.superseded_by_bytes.is_some()
            || withdrawn_by_operation(statement.currency)
            || statement.evidence_overflow_id_bytes.is_some()
        {
            return None;
        }
        let [source] = statement.evidence_inline.as_slice() else {
            return None;
        };
        let source = MemoryId::from_be_bytes(source.memory_id_bytes);
        (source.namespace().raw() == scope.namespace_id).then_some(Self { source })
    }

    pub fn source(&self) -> MemoryId {
        self.source
    }
}

pub struct LiveStatement<'a> {
    statement: &'a StatementMetadata,
    source: MemoryMetadata,
}

impl<'a> LiveStatement<'a> {
    /// Resolve a statement using the source loader for the same generation snapshot.
    /// The loader propagates storage and ownership faults.
    pub fn resolve<E>(
        statement: &'a StatementMetadata,
        scope: RowScope,
        load_source: impl FnOnce(MemoryId) -> Result<Option<MemoryMetadata>, E>,
    ) -> Result<Option<Self>, E> {
        let Some(eligible) = StatementEligibility::of(statement, scope) else {
            return Ok(None);
        };
        let Some(source) = load_source(eligible.source())? else {
            return Ok(None);
        };
        Ok((source.memory_id_bytes == eligible.source().to_be_bytes()
            && source.namespace_id == scope.namespace_id
            && source.space_id_bytes == scope.space_id_bytes
            && source.is_active())
        .then_some(Self { statement, source }))
    }

    pub fn statement(&self) -> &'a StatementMetadata {
        self.statement
    }

    pub fn source(&self) -> &MemoryMetadata {
        &self.source
    }
}
