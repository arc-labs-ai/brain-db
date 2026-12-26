//! Typed access over one scoped metadata transaction.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use brain_core::{
    EntityId, EntityTypeId, MemoryId, PredicateId, RelationId, SessionId, StatementId, SubjectId,
};
use redb::{ReadOnlyTable, ReadTransaction, ReadableTable, TableDefinition};

use crate::claim_version_postings::ClaimPostings;
use crate::tables::entity::{EntityMetadata, ENTITIES_TABLE};
use crate::tables::entity_mention::{EntityKeys, NameTag};
use crate::tables::memory::{decode_memory_row, MemoryMetadata, MemoryVersion, RAW_MEMORIES_TABLE};
use crate::tables::relation::{RelationMetadata, RelationVersion};
use crate::tables::statement::StatementVersionError;
use crate::tables::{ArchiveBytes, StoredRowDecodeError};
use crate::{RecordStamp, RowScope, VersionRead, VersionRow, VersionStoreError};

mod claims;
mod cursor;
mod entities;

pub use claims::{ClaimEvidence, VisibleClaim};
pub use cursor::{
    Candidate, CandidateRefusal, CursorBudget, CursorItem, CursorStop, ReadBudget, ReadWork,
    RowCursor,
};
pub use entities::VisibleEntity;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClaimEnd {
    Subject,
    Object,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EntityBinding {
    Name(EntityTypeId, NameTag),
    Alias(EntityTypeId, NameTag),
    SubjectName(NameTag),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IndexKey {
    Claim(StatementId),
    Claims,
    Source(MemoryId),
    Predicate(PredicateId),
    Endpoint {
        end: ClaimEnd,
        entity: EntityId,
        predicate: Option<PredicateId>,
    },
    Entity(EntityId),
    Entities,
    Binding(EntityBinding),
}

#[derive(Debug, thiserror::Error)]
pub enum ScopedReadError {
    #[error(transparent)]
    Table(#[from] redb::TableError),
    #[error(transparent)]
    Storage(#[from] redb::StorageError),
    #[error(transparent)]
    Version(#[from] VersionStoreError),
    #[error(transparent)]
    Row(#[from] StoredRowDecodeError),
    #[error(transparent)]
    Claim(#[from] StatementVersionError),
    #[error(transparent)]
    MentionKey(#[from] crate::tables::entity_mention::MentionKeyError),
    #[error(transparent)]
    Stopped(#[from] CursorStop),
}

/// Current custody and request authorization are applied to all recorded coordinates.
#[derive(Clone, Copy)]
pub struct ReadAdmission<'a> {
    keys: &'a dyn crate::SubjectDataKeys,
    names: Option<&'a dyn EntityKeys>,
    contributor: &'a dyn Fn(Option<SubjectId>, SessionId) -> bool,
    source: &'a dyn Fn(&MemoryMetadata) -> bool,
    evidence_limit: usize,
    excluded: Option<&'a HashSet<MemoryId>>,
}

impl<'a> ReadAdmission<'a> {
    #[must_use]
    pub fn new(
        keys: &'a dyn EntityKeys,
        contributor: &'a dyn Fn(Option<SubjectId>, SessionId) -> bool,
        source: &'a dyn Fn(&MemoryMetadata) -> bool,
    ) -> Self {
        Self {
            keys,
            names: Some(keys),
            contributor,
            source,
            evidence_limit: 0,
            excluded: None,
        }
    }

    pub fn for_payloads(
        keys: &'a dyn crate::SubjectDataKeys,
        contributor: &'a dyn Fn(Option<SubjectId>, SessionId) -> bool,
        source: &'a dyn Fn(&MemoryMetadata) -> bool,
    ) -> Self {
        Self {
            keys,
            names: None,
            contributor,
            source,
            evidence_limit: 0,
            excluded: None,
        }
    }

    /// Keep up to this many admitted evidence references per returned claim.
    #[must_use]
    pub const fn with_evidence_limit(mut self, limit: usize) -> Self {
        self.evidence_limit = limit;
        self
    }

    #[must_use]
    pub fn excluding(mut self, memories: Option<&'a HashSet<MemoryId>>) -> Self {
        self.excluded = memories;
        self
    }

    fn holds_key(self, subject: Option<SubjectId>) -> bool {
        subject.map_or_else(
            || self.keys.holds_space_payload_key(),
            |id| self.keys.holds_subject(id),
        )
    }
}

/// A synchronous read pin. The owner opens and consumes it on the blocking lane.
pub struct ScopedRead<'pin> {
    txn: &'pin ReadTransaction,
    scope: RowScope,
    recorded_at: Option<u64>,
    valid_at: Option<u64>,
    memory: MemoryRead<'pin>,
    admission: ReadAdmission<'pin>,
    claim_postings: ClaimPostings,
    entities: ReadOnlyTable<[u8; 16], ArchiveBytes<EntityMetadata>>,
    source_cache: Option<SourceCache>,
}

impl<'pin> ScopedRead<'pin> {
    pub fn open(
        txn: &'pin ReadTransaction,
        scope: RowScope,
        recorded_at: Option<u64>,
        valid_at: Option<u64>,
        admission: ReadAdmission<'pin>,
    ) -> Result<Self, ScopedReadError> {
        Ok(Self {
            txn,
            scope,
            recorded_at,
            valid_at,
            memory: MemoryRead::open(txn, scope, recorded_at)?,
            admission,
            claim_postings: ClaimPostings::open(txn)?,
            entities: txn.open_table(archive_table(&ENTITIES_TABLE))?,
            source_cache: None,
        })
    }

    #[must_use]
    pub const fn scope(&self) -> RowScope {
        self.scope
    }

    #[must_use]
    pub const fn transaction(&self) -> &'pin ReadTransaction {
        self.txn
    }

    #[must_use]
    pub const fn record(&self) -> Option<RecordStamp> {
        self.memory.versions.record()
    }

    /// Bound cached admission decisions to the calling read's grant.
    #[must_use]
    pub fn with_source_cache(mut self, capacity: usize) -> Self {
        self.source_cache = Some(SourceCache {
            capacity,
            entries: RefCell::default(),
        });
        self
    }

    fn admits_source(
        &self,
        id: MemoryId,
        budget: &mut impl ReadBudget,
    ) -> Result<bool, ScopedReadError> {
        let Some(cache) = &self.source_cache else {
            return Ok(self.source(id, budget)?.is_some());
        };
        if let Some(admits) = cache.entries.borrow().get(&id) {
            return Ok(*admits);
        }
        let admits = self.source(id, budget)?.is_some();
        let mut entries = cache.entries.borrow_mut();
        if entries.len() < cache.capacity {
            entries.insert(id, admits);
        }
        Ok(admits)
    }

    #[must_use]
    pub fn memories(&self) -> &MemoryRead<'pin> {
        &self.memory
    }

    pub fn relation(
        &self,
        id: RelationId,
        budget: &mut CursorBudget,
    ) -> Result<Option<RelationMetadata>, ScopedReadError> {
        budget.lookup()?;
        let Some(image) = self
            .memory
            .versions
            .visible(VersionRow::Relation(id), self.valid_at)?
        else {
            return Ok(None);
        };
        let row = RelationVersion::open(&image)?;
        Ok((self.admission.holds_key(row.asserted_by())
            && (self.admission.contributor)(row.asserted_by(), row.session()))
        .then_some(row))
    }

    /// Sources share the claim's record pin. Custody and exclusions apply at every cutoff.
    pub fn source(
        &self,
        id: MemoryId,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<MemoryMetadata>, ScopedReadError> {
        Ok(self
            .memory
            .source_with_budget(id, false, budget)?
            .filter(|row| {
                let subject = row.subject();
                !self.admission.excluded.is_some_and(|ids| ids.contains(&id))
                    && self.admission.holds_key(subject)
                    && (self.admission.contributor)(subject, SessionId::from(row.session_id))
                    && (self.admission.source)(row)
            }))
    }
}

/// Retained memory selection for a pinned generation, shared by primary and accelerator reads.
pub struct MemoryRead<'pin> {
    scope: RowScope,
    recorded_at: Option<u64>,
    versions: VersionRead<'pin>,
    rows: ReadOnlyTable<[u8; 16], ArchiveBytes<MemoryMetadata>>,
}

impl<'pin> MemoryRead<'pin> {
    pub fn open(
        txn: &'pin ReadTransaction,
        scope: RowScope,
        recorded_at: Option<u64>,
    ) -> Result<Self, ScopedReadError> {
        Ok(Self {
            scope,
            recorded_at,
            versions: VersionRead::open(txn, scope, recorded_at)?,
            rows: txn.open_table(RAW_MEMORIES_TABLE)?,
        })
    }

    pub fn source(
        &self,
        id: MemoryId,
        include_restorable: bool,
    ) -> Result<Option<MemoryMetadata>, ScopedReadError> {
        self.source_with_budget(
            id,
            include_restorable,
            &mut CursorBudget::new(0, usize::MAX, None),
        )
    }

    fn source_with_budget(
        &self,
        id: MemoryId,
        include_restorable: bool,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<MemoryMetadata>, ScopedReadError> {
        if id.namespace() != self.scope.namespace() {
            return Ok(None);
        }
        budget.lookup()?;
        let key = id.to_be_bytes();
        let Some(row) = self.rows.get(key)? else {
            return Ok(None);
        };
        let bytes = row.value();
        // The aligned archive and decoded row can coexist.
        let _current_grant = budget.reserve_scratch(bytes.len().saturating_mul(2))?;
        let current = decode_memory_row(key, bytes)?;
        self.recheck_with_budget(id, &current, include_restorable, budget)
    }

    pub fn recheck(
        &self,
        id: MemoryId,
        current: &MemoryMetadata,
        include_restorable: bool,
    ) -> Result<Option<MemoryMetadata>, ScopedReadError> {
        self.recheck_with_budget(
            id,
            current,
            include_restorable,
            &mut CursorBudget::new(0, usize::MAX, None),
        )
    }

    fn recheck_with_budget(
        &self,
        id: MemoryId,
        current: &MemoryMetadata,
        include_restorable: bool,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<MemoryMetadata>, ScopedReadError> {
        if !self.owns(id, current) || current.is_hard_forgotten() {
            return Ok(None);
        }
        budget.lookup()?;
        let row = VersionRow::Memory(id);
        let image = if include_restorable {
            self.versions.image(row)?
        } else {
            self.versions.visible(row, None)?
        };
        let Some(image) = image else {
            return Ok(None);
        };
        let _version_grant = budget.reserve_scratch(image.payload().len().saturating_mul(2))?;
        let memory = MemoryVersion::decode(&image)?;
        Ok(
            (memory.subject() == current.subject() && !memory.is_hard_forgotten())
                .then_some(memory),
        )
    }

    /// Buffered rows belong only to the transaction's current view and cannot shadow a stored ID.
    pub fn pending(&self, row: &MemoryMetadata) -> Result<bool, ScopedReadError> {
        let id = row.memory_id();
        Ok(self.recorded_at.is_none()
            && self.owns(id, row)
            && row.is_active()
            && self.rows.get(id.to_be_bytes())?.is_none())
    }

    fn owns(&self, id: MemoryId, row: &MemoryMetadata) -> bool {
        id.namespace() == self.scope.namespace()
            && row.memory_id() == id
            && self.scope.owns(row.namespace_id, row.space_id_bytes)
    }
}

struct SourceCache {
    capacity: usize,
    entries: RefCell<HashMap<MemoryId, bool>>,
}

fn archive_table<'a, K: redb::Key + 'static, V: redb::Value + 'static>(
    table: &'a TableDefinition<'_, K, V>,
) -> TableDefinition<'a, K, ArchiveBytes<V>> {
    use redb::TableHandle;

    TableDefinition::new(table.name())
}
