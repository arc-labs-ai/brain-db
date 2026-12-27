//! Typed access over one scoped metadata transaction.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};

use brain_core::nodes::relation::ValidityFilter;
use brain_core::{
    EntityId, EntityTypeId, MemoryId, PredicateId, RelationId, SessionId, Statement, StatementId,
    SubjectId,
};
use redb::{ReadOnlyTable, ReadTransaction, ReadableTable, TableDefinition};

use crate::claim_version_postings::ClaimPostings;
use crate::tables::entity::{EntityMetadata, EntityVersion, ENTITIES_TABLE};
use crate::tables::entity_mention::MentionKeyError;
use crate::tables::entity_mention::{EntityKeys, NameTag};
use crate::tables::memory::{decode_memory_row, MemoryMetadata, MemoryVersion, RAW_MEMORIES_TABLE};
use crate::tables::relation::{RelationMetadata, RelationVersion};
use crate::tables::statement::{StatementVersion, StatementVersionError};
use crate::tables::{ArchiveBytes, StoredRowDecodeError};
use crate::{
    RecordStamp, RowScope, RowVisibility, VersionId, VersionRead, VersionRow, VersionStoreError,
};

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

impl VersionRead<'_> {
    pub fn read_entity(
        &self,
        id: EntityId,
        visibility: RowVisibility,
    ) -> Result<Option<EntityMetadata>, VersionStoreError> {
        self.resolve(VersionRow::Entity(id), visibility, ValidityFilter::Any)?
            .as_ref()
            .map(EntityVersion::open)
            .transpose()
    }

    pub fn read_relation(
        &self,
        id: RelationId,
        visibility: RowVisibility,
        validity: ValidityFilter,
    ) -> Result<Option<RelationMetadata>, VersionStoreError> {
        self.resolve(VersionRow::Relation(id), visibility, validity)?
            .as_ref()
            .map(RelationVersion::open)
            .transpose()
    }

    pub fn read_statement(
        &self,
        id: StatementId,
        visibility: RowVisibility,
        validity: ValidityFilter,
        keys: &dyn crate::SubjectDataKeys,
    ) -> Result<Option<StatementVersion>, ScopedReadError> {
        let Some(image) = self.resolve(VersionRow::Statement(id), visibility, validity)? else {
            return Ok(None);
        };
        open_statement_image(&image, keys)
    }
}

fn open_statement_image(
    image: &crate::VersionImage<'_>,
    keys: &dyn crate::SubjectDataKeys,
) -> Result<Option<StatementVersion>, ScopedReadError> {
    match StatementVersion::open(image, keys) {
        Ok(row) => Ok(Some(row)),
        Err(StatementVersionError::Key(
            MentionKeyError::NoSubjectKey | MentionKeyError::NoSpaceKey,
        )) => Ok(None),
        Err(error) => Err(error.into()),
    }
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

    /// Resolve a posting's witness coordinates after admission on this pin.
    pub fn visible_version(
        &self,
        row: VersionRow,
        budget: &mut impl ReadWork,
    ) -> Result<Option<VersionId>, ScopedReadError> {
        budget.charge()?;
        Ok(self
            .memory
            .versions
            .admitted_header(
                row,
                crate::RowVisibility::Visible,
                brain_core::nodes::relation::ValidityFilter::Any,
            )?
            .map(|header| header.id()))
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

    fn source_admission(
        &self,
        id: MemoryId,
        budget: &mut impl ReadBudget,
    ) -> Result<SourceAdmission, ScopedReadError> {
        if let Some(admission) = self
            .source_cache
            .as_ref()
            .and_then(|cache| cache.entries.borrow().get(&id).copied())
        {
            return Ok(admission);
        }
        let admission = match self.select_source(id, budget)? {
            Ok(_) => SourceAdmission::Admitted,
            Err(refusal) => refusal,
        };
        if let Some(cache) = &self.source_cache {
            let mut entries = cache.entries.borrow_mut();
            if entries.len() < cache.capacity {
                entries.insert(id, admission);
            }
        }
        Ok(admission)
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
        let validity = self
            .valid_at
            .map_or(ValidityFilter::Any, ValidityFilter::AsOf);
        let Some(row) = self
            .memory
            .versions
            .read_relation(id, RowVisibility::Visible, validity)?
        else {
            return Ok(None);
        };
        Ok((self.admission.holds_key(row.asserted_by())
            && (self.admission.contributor)(row.asserted_by(), row.session()))
        .then_some(row))
    }

    /// Find the published claims citing one memory in extraction order, newest first.
    pub fn statements_for_source(
        &self,
        memory: MemoryId,
        limit: usize,
    ) -> Result<(Vec<Statement>, u64), ScopedReadError> {
        let key = IndexKey::Source(memory);
        let mut budget = CursorBudget::new(usize::MAX, usize::MAX, None);
        if self.source(memory, &mut budget)?.is_none() {
            return Ok((Vec::new(), 0));
        }
        let mut newest = BTreeMap::new();
        let mut total = 0u64;
        for candidate in self.claim_candidates(key)? {
            let Candidate::Claim(id, posted) = candidate? else {
                continue;
            };
            // Retention is bounded per row, while the result only retains a page.
            // Each candidate has its own scratch and evidence allowance.
            let mut budget = CursorBudget::new(usize::MAX, usize::MAX, None);
            let CursorItem::Claim(claim) = self.recorded_claim(key, id, posted, &mut budget)?
            else {
                continue;
            };
            total += 1;
            let order = (claim.row().extracted_at_unix_nanos, id.to_bytes());
            if limit > 0
                && (newest.len() < limit
                    || newest
                        .first_key_value()
                        .is_some_and(|(first, _)| order > *first))
            {
                newest.insert(order, claim.statement()?);
                if newest.len() > limit {
                    newest.pop_first();
                }
            }
        }
        Ok((newest.into_values().rev().collect(), total))
    }

    /// Resolve the stored version of a source already admitted at this pin.
    pub fn admitted_source_version(
        &self,
        id: MemoryId,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<VersionId>, ScopedReadError> {
        budget.lookup()?;
        Ok(self
            .memory
            .versions
            .visible(VersionRow::Memory(id), None)?
            .map(|image| image.header().id()))
    }

    /// Sources share the claim's record pin. Custody and exclusions apply at every cutoff.
    pub fn source(
        &self,
        id: MemoryId,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<MemoryMetadata>, ScopedReadError> {
        Ok(self.select_source(id, budget)?.ok())
    }

    fn select_source(
        &self,
        id: MemoryId,
        budget: &mut impl ReadBudget,
    ) -> Result<Result<MemoryMetadata, SourceAdmission>, ScopedReadError> {
        let Some(row) = self.memory.source_with_budget(id, false, budget)? else {
            return Ok(Err(SourceAdmission::Unavailable));
        };
        let subject = row.subject();
        if !self.admission.holds_key(subject)
            || !(self.admission.contributor)(subject, row.session())
            || !(self.admission.source)(&row)
        {
            return Ok(Err(SourceAdmission::Denied));
        }
        if self.admission.excluded.is_some_and(|ids| ids.contains(&id)) {
            return Ok(Err(SourceAdmission::Excluded));
        }
        Ok(Ok(row))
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

#[derive(Clone, Copy)]
enum SourceAdmission {
    Admitted,
    Unavailable,
    Excluded,
    Denied,
}

struct SourceCache {
    capacity: usize,
    entries: RefCell<HashMap<MemoryId, SourceAdmission>>,
}

fn archive_table<'a, K: redb::Key + 'static, V: redb::Value + 'static>(
    table: &'a TableDefinition<'_, K, V>,
) -> TableDefinition<'a, K, ArchiveBytes<V>> {
    use redb::TableHandle;

    TableDefinition::new(table.name())
}
