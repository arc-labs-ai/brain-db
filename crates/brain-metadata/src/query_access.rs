//! Typed access over one scoped metadata transaction.

use std::cell::RefCell;
use std::collections::HashMap;

use brain_core::{
    EntityId, EntityTypeId, MemoryId, PredicateId, SessionId, StatementId, SubjectId,
};
use redb::{ReadOnlyTable, ReadTransaction, ReadableTable};

use crate::claim_version_postings::ClaimPostings;
use crate::tables::entity::{EntityMetadata, ENTITIES_TABLE};
use crate::tables::entity_mention::{EntityKeys, NameTag};
use crate::tables::memory::{MemoryMetadata, MemoryVersion, MEMORIES_TABLE};
use crate::tables::statement::StatementVersionError;
use crate::{RecordStamp, RowScope, VersionRead, VersionRow, VersionStoreError};

mod claims;
mod cursor;
mod entities;

pub use claims::{ClaimEvidence, VisibleClaim};
pub use cursor::{Candidate, CandidateRefusal, CursorBudget, CursorItem, CursorStop, RowCursor};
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
    Claim(#[from] StatementVersionError),
    #[error(transparent)]
    MentionKey(#[from] crate::tables::entity_mention::MentionKeyError),
    #[error("scoped read stopped: {0:?}")]
    Stopped(CursorStop),
}

/// Current custody and request authorization are applied to all recorded coordinates.
#[derive(Clone, Copy)]
pub struct ReadAdmission<'a> {
    keys: &'a dyn EntityKeys,
    contributor: &'a dyn Fn(Option<SubjectId>, SessionId) -> bool,
    source: &'a dyn Fn(&MemoryMetadata) -> bool,
    evidence_limit: usize,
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
            contributor,
            source,
            evidence_limit: 0,
        }
    }

    /// Keep up to this many admitted evidence references per returned claim.
    #[must_use]
    pub const fn with_evidence_limit(mut self, limit: usize) -> Self {
        self.evidence_limit = limit;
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
    versions: VersionRead<'pin>,
    admission: ReadAdmission<'pin>,
    claim_postings: ClaimPostings,
    memories: ReadOnlyTable<[u8; 16], MemoryMetadata>,
    entities: ReadOnlyTable<[u8; 16], EntityMetadata>,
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
            versions: VersionRead::open(txn, scope, recorded_at)?,
            admission,
            claim_postings: ClaimPostings::open(txn)?,
            memories: txn.open_table(MEMORIES_TABLE)?,
            entities: txn.open_table(ENTITIES_TABLE)?,
            source_cache: None,
        })
    }

    #[must_use]
    pub const fn scope(&self) -> RowScope {
        self.scope
    }

    #[must_use]
    pub const fn record(&self) -> Option<RecordStamp> {
        self.versions.record()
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
        budget: &mut CursorBudget,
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

    /// Source membership is checked on the record axis, independently of a claim's
    /// business validity. Current hard erasure and custody apply at every cutoff.
    pub fn source(
        &self,
        id: MemoryId,
        budget: &mut CursorBudget,
    ) -> Result<Option<MemoryMetadata>, ScopedReadError> {
        if id.namespace() != self.scope.namespace() {
            return Ok(None);
        }
        budget.lookup()?;
        let Some(current) = self.memories.get(id.to_be_bytes())?.map(|row| row.value()) else {
            return Ok(None);
        };
        if current.memory_id() != id
            || !self
                .scope
                .owns(current.namespace_id, current.space_id_bytes)
            || current.is_hard_forgotten()
        {
            return Ok(None);
        }
        budget.lookup()?;
        let Some(image) = self.versions.visible(VersionRow::Memory(id), None)? else {
            return Ok(None);
        };
        let memory = MemoryVersion::decode(&image)?;
        let subject = memory.subject();
        Ok((subject == current.subject()
            && self.admission.holds_key(subject)
            && (self.admission.contributor)(subject, SessionId::from(memory.session_id))
            && (self.admission.source)(&memory))
        .then_some(memory))
    }
}

struct SourceCache {
    capacity: usize,
    entries: RefCell<HashMap<MemoryId, bool>>,
}
