//! Typed access over one scoped metadata transaction.

use std::collections::{BTreeMap, HashSet};

use brain_core::nodes::relation::ValidityFilter;
use brain_core::{
    EntityId, EntityTypeId, MemoryId, PredicateId, RelationId, SessionId, Statement, StatementId,
    SubjectId,
};
use brain_storage::SpaceIdentity;
use redb::{ReadOnlyTable, ReadTransaction, ReadableTable, TableDefinition};

use crate::claim_version_postings::ClaimPostings;
use crate::entity::rotation::TagSnapshot;
use crate::tables::entity::{EntityMetadata, EntityVersion, ENTITIES_TABLE};
use crate::tables::entity_mention::MentionKeyError;
use crate::tables::entity_mention::{EntityKeys, NameTag, TagGeneration};
use crate::tables::memory::{decode_memory_row, MemoryMetadata, MemoryVersion, RAW_MEMORIES_TABLE};
use crate::tables::relation::{RelationMetadata, RelationVersion};
use crate::tables::statement::{StatementVersion, StatementVersionError};
use crate::tables::{ArchiveBytes, StoredRowDecodeError};
use crate::{
    OverlayVisibility, ReadCoordinates, RecordStamp, RecordedSelection, RowScope, RowVisibility,
    ValidSelection, VersionId, VersionRead, VersionRow, VersionStoreError,
};

mod claims;
mod cursor;
mod entities;

pub use claims::{CitationCoordinates, CitationVisit, ClaimEvidence, VisibleClaim};
pub use cursor::{
    Candidate, CandidateRefusal, CursorBudget, CursorItem, CursorStop, ReadBudget, ReadWork,
    RowCursor,
};
pub use entities::{CanonicalEntity, CanonicalEntityKey, VisibleEntity};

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
    AssertionRelations,
    AssertionEndpoint {
        end: crate::relation::AssertionEdgeEnd,
        entity: EntityId,
        predicate: Option<PredicateId>,
    },
    Claim(StatementId),
    Claims,
    Source(MemoryId),
    Predicate(PredicateId),
    Endpoint {
        end: ClaimEnd,
        entity: EntityId,
        predicate: Option<PredicateId>,
    },
    /// The claims `entity` stated, under `predicate` when one is given,
    /// whatever their subject and object.
    StatedBy {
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
    Assertion(#[from] Box<crate::AssertionTableError>),
    #[error(transparent)]
    SourceText(#[from] Box<crate::MemoryPayloadError>),
    #[error(transparent)]
    MentionKey(#[from] crate::tables::entity_mention::MentionKeyError),
    #[error(transparent)]
    Mention(#[from] crate::tables::entity_mention::MentionStorageError),
    #[error(transparent)]
    Stopped(#[from] CursorStop),
    #[error("read scope does not own the pinned generation")]
    WrongGeneration,
    #[cfg(target_os = "linux")]
    #[error("read generation could not be checked")]
    Generation(#[source] Box<crate::SpaceRecordsError>),
    #[error("a required citation source has no visible image")]
    MissingSource(MemoryId),
    #[error("mention custody cannot be resolved within a partially selected recorded instant")]
    UnorderedMention,
    #[error("the witness does not designate the image selected by this pin")]
    WitnessMismatch,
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

/// Identity of one admitted read. Clones designate the same pin.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReadPinId(uuid::Uuid);

impl ReadPinId {
    pub const fn opaque_value(&self) -> u128 {
        self.0.as_u128()
    }
}

/// Identifies the selected images of a leased transaction while custody is refreshed.
pub struct RetainedReadPin {
    generation: Option<SpaceIdentity>,
    identity: ReadPinId,
    coordinates: ReadCoordinates,
}

/// A synchronous read pin. The owner opens and consumes it on the blocking lane.
pub struct ScopedRead<'pin> {
    txn: &'pin ReadTransaction,
    generation: Option<SpaceIdentity>,
    identity: ReadPinId,
    memory: MemoryRead<'pin>,
    admission: ReadAdmission<'pin>,
    claim_postings: ClaimPostings,
    entities: ReadOnlyTable<[u8; 16], ArchiveBytes<EntityMetadata>>,
}

impl<'pin> ScopedRead<'pin> {
    pub fn open(
        txn: &'pin ReadTransaction,
        scope: RowScope,
        recorded_at: Option<u64>,
        valid_at: Option<u64>,
        admission: ReadAdmission<'pin>,
    ) -> Result<Self, ScopedReadError> {
        Self::open_at(
            txn,
            scope,
            RecordedSelection::from_cutoff(recorded_at),
            ValidSelection::from_instant(valid_at),
            admission,
        )
    }

    pub fn open_at(
        txn: &'pin ReadTransaction,
        scope: RowScope,
        recorded: RecordedSelection,
        valid: ValidSelection,
        admission: ReadAdmission<'pin>,
    ) -> Result<Self, ScopedReadError> {
        Self::open_with_identity(
            txn,
            scope,
            (recorded, valid),
            admission,
            ReadPinId(uuid::Uuid::new_v4()),
        )
    }

    fn open_with_identity(
        txn: &'pin ReadTransaction,
        scope: RowScope,
        (recorded, valid): (RecordedSelection, ValidSelection),
        admission: ReadAdmission<'pin>,
        identity: ReadPinId,
    ) -> Result<Self, ScopedReadError> {
        #[cfg(target_os = "linux")]
        let generation = crate::PublishedSpaceRecords::read_snapshot_owner(txn)
            .map_err(|error| ScopedReadError::Generation(Box::new(error)))?;
        #[cfg(not(target_os = "linux"))]
        let generation: Option<SpaceIdentity> = None;
        if generation.is_some_and(|owner| owner.space() != scope.space()) {
            return Err(ScopedReadError::WrongGeneration);
        }
        Ok(Self {
            txn,
            generation,
            identity,
            memory: MemoryRead::open_at(txn, scope, recorded, valid)?,
            admission,
            claim_postings: ClaimPostings::open(txn)?,
            entities: txn.open_table(archive_table(&ENTITIES_TABLE))?,
        })
    }

    pub fn retain_pin(&self) -> RetainedReadPin {
        RetainedReadPin {
            generation: self.generation,
            identity: self.identity.clone(),
            coordinates: self.coordinates(),
        }
    }

    /// Reattach current admission to the same scoped records transaction.
    pub fn resume(
        txn: &'pin ReadTransaction,
        retained: &RetainedReadPin,
        admission: ReadAdmission<'pin>,
    ) -> Result<Self, ScopedReadError> {
        let coordinates = retained.coordinates;
        let read = Self::open_with_identity(
            txn,
            coordinates.scope(),
            (coordinates.recorded(), coordinates.validity()),
            admission,
            retained.identity.clone(),
        )?;
        if read.generation != retained.generation || read.coordinates() != coordinates {
            return Err(ScopedReadError::WrongGeneration);
        }
        Ok(read)
    }

    /// The generation this snapshot keys the space's tags under.
    ///
    /// # Errors
    /// Storage errors.
    pub fn tag_generation(&self) -> Result<TagGeneration, redb::TableError> {
        self.txn.tag_generation(self.scope())
    }

    pub const fn scope(&self) -> RowScope {
        self.coordinates().scope()
    }

    #[must_use]
    pub const fn transaction(&self) -> &'pin ReadTransaction {
        self.txn
    }

    #[must_use]
    pub const fn record(&self) -> Option<RecordStamp> {
        self.coordinates().record()
    }

    pub const fn coordinates(&self) -> ReadCoordinates {
        self.memory.versions.coordinates()
    }

    pub const fn identity(&self) -> &ReadPinId {
        &self.identity
    }

    pub const fn generation(&self) -> Option<SpaceIdentity> {
        self.generation
    }

    /// Recheck a posting's witness coordinates on this pin.
    pub fn visible_version(
        &self,
        row: VersionRow,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<VersionId>, ScopedReadError> {
        if let VersionRow::Memory(id) = row {
            return self.admitted_source_version(id, budget);
        }
        budget.lookup()?;
        Ok(self
            .memory
            .versions
            .admitted_header(row, RowVisibility::Visible, ValidityFilter::Any)?
            .map(|header| header.id()))
    }

    #[must_use]
    pub fn memories(&self) -> &MemoryRead<'pin> {
        &self.memory
    }

    pub fn relation(
        &self,
        id: RelationId,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<RelationMetadata>, ScopedReadError> {
        budget.lookup()?;
        let validity = self.coordinates().validity().filter();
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

    /// Resolve the currently admitted source at the selected record coordinate.
    pub fn admitted_source_version(
        &self,
        id: MemoryId,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<VersionId>, ScopedReadError> {
        Ok(self
            .select_source(id, budget)?
            .ok()
            .map(|source| source.version))
    }

    /// Sources share the claim's record pin. Custody and exclusions apply at every cutoff.
    pub fn source(
        &self,
        id: MemoryId,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<MemoryMetadata>, ScopedReadError> {
        Ok(self
            .select_source(id, budget)?
            .ok()
            .map(|source| source.row))
    }

    /// Open source text with the keys of this admission.
    pub fn source_text_reader(&self) -> Result<crate::TextReader<'pin>, crate::MemoryPayloadError> {
        crate::TextReader::open(self.txn, Some(self.admission.keys), self.scope())
    }

    /// Resolve a required source, distinguishing unavailable history from denied custody.
    pub fn required_source(
        &self,
        id: MemoryId,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<(VersionId, MemoryMetadata)>, ScopedReadError> {
        match self.select_source(id, budget)? {
            Ok(source) => Ok(Some((source.version, source.row))),
            Err(SourceRefusal::Unavailable) => Err(ScopedReadError::MissingSource(id)),
            Err(SourceRefusal::Denied | SourceRefusal::Excluded) => Ok(None),
        }
    }

    /// Reopen an exact source image under current admission. A policy denial removes the witness.
    pub fn reopen_source(
        &self,
        expected: VersionId,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<MemoryMetadata>, ScopedReadError> {
        let VersionRow::Memory(id) = expected.row() else {
            return Err(ScopedReadError::WitnessMismatch);
        };
        if expected.scope() != self.scope() {
            return Err(ScopedReadError::WitnessMismatch);
        }
        match self.select_source(id, budget)? {
            Ok(source) if source.version == expected => Ok(Some(source.row)),
            Ok(_) => Err(ScopedReadError::WitnessMismatch),
            Err(SourceRefusal::Unavailable) => Err(ScopedReadError::MissingSource(id)),
            Err(SourceRefusal::Denied | SourceRefusal::Excluded) => Ok(None),
        }
    }

    /// Admit an overlay source only on its owning current read, under the same live policy.
    pub fn pending_source(
        &self,
        row: &MemoryMetadata,
        budget: &mut impl ReadBudget,
    ) -> Result<bool, ScopedReadError> {
        budget.lookup()?;
        Ok(self.memory.pending(row)? && self.source_policy(row).is_ok())
    }

    fn source_policy(&self, row: &MemoryMetadata) -> Result<(), SourceRefusal> {
        let subject = row.subject();
        if !self.admission.holds_key(subject)
            || !(self.admission.contributor)(subject, row.session())
            || !(self.admission.source)(row)
        {
            return Err(SourceRefusal::Denied);
        }
        if self
            .admission
            .excluded
            .is_some_and(|ids| ids.contains(&row.memory_id()))
        {
            return Err(SourceRefusal::Excluded);
        }
        Ok(())
    }

    fn select_source(
        &self,
        id: MemoryId,
        budget: &mut impl ReadBudget,
    ) -> Result<Result<SelectedSource, SourceRefusal>, ScopedReadError> {
        budget.charge()?;
        if self.admission.excluded.is_some_and(|ids| ids.contains(&id)) {
            return Ok(Err(SourceRefusal::Excluded));
        }
        let Some((current, _current_grant)) = self.memory.current(id, budget)? else {
            return Ok(Err(SourceRefusal::Unavailable));
        };
        if !self.memory.owns(id, &current) || !self.admission.holds_key(current.subject()) {
            return Ok(Err(SourceRefusal::Denied));
        }
        if current.is_hard_forgotten() {
            return Ok(Err(SourceRefusal::Excluded));
        }
        match self.memory.selected(id, &current, false, budget)? {
            Ok(source) => Ok(self.source_policy(&source.row).map(|()| source)),
            Err(refusal) => Ok(Err(refusal)),
        }
    }
}

/// Retained memory selection for a pinned generation, shared by primary and accelerator reads.
pub struct MemoryRead<'pin> {
    versions: VersionRead<'pin>,
    rows: ReadOnlyTable<[u8; 16], ArchiveBytes<MemoryMetadata>>,
}

impl<'pin> MemoryRead<'pin> {
    pub fn open(
        txn: &'pin ReadTransaction,
        scope: RowScope,
        recorded_at: Option<u64>,
    ) -> Result<Self, ScopedReadError> {
        Self::open_at(
            txn,
            scope,
            RecordedSelection::from_cutoff(recorded_at),
            ValidSelection::Any,
        )
    }

    fn open_at(
        txn: &'pin ReadTransaction,
        scope: RowScope,
        recorded: RecordedSelection,
        valid: ValidSelection,
    ) -> Result<Self, ScopedReadError> {
        Ok(Self {
            versions: VersionRead::open_at(txn, scope, recorded, valid)?,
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
        let Some((current, _current_grant)) = self.current(id, budget)? else {
            return Ok(None);
        };
        self.recheck_with_budget(id, &current, include_restorable, budget)
    }

    fn current<B: ReadBudget>(
        &self,
        id: MemoryId,
        budget: &mut B,
    ) -> Result<Option<(MemoryMetadata, B::Scratch)>, ScopedReadError> {
        if id.namespace() != self.versions.coordinates().scope().namespace() {
            return Ok(None);
        }
        budget.lookup()?;
        let key = id.to_be_bytes();
        let Some(row) = self.rows.get(key)? else {
            return Ok(None);
        };
        let bytes = row.value();
        // The aligned archive and decoded row can coexist.
        let grant = budget.reserve_scratch(bytes.len().saturating_mul(2))?;
        let current = decode_memory_row(key, bytes)?;
        if current.memory_id() != id {
            return Err(VersionStoreError::Corrupt("source head identity").into());
        }
        Ok(Some((current, grant)))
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
        Ok(self
            .selected(id, current, include_restorable, budget)?
            .ok()
            .map(|source| source.row))
    }

    fn selected(
        &self,
        id: MemoryId,
        current: &MemoryMetadata,
        include_restorable: bool,
        budget: &mut impl ReadBudget,
    ) -> Result<Result<SelectedSource, SourceRefusal>, ScopedReadError> {
        budget.lookup()?;
        let row = VersionRow::Memory(id);
        let Some(image) = self.versions.image(row)? else {
            return Ok(Err(SourceRefusal::Unavailable));
        };
        if !include_restorable
            && !RowVisibility::Visible.admits_header(image.header(), ValidityFilter::Any)
        {
            return Ok(Err(SourceRefusal::Excluded));
        }
        let _version_grant = budget.reserve_scratch(image.payload().len().saturating_mul(2))?;
        let memory = MemoryVersion::decode(&image)?;
        if memory.subject() != current.subject() {
            return Err(VersionStoreError::Corrupt("source image contributor changed").into());
        }
        Ok(if memory.is_hard_forgotten() {
            Err(SourceRefusal::Excluded)
        } else {
            Ok(SelectedSource {
                version: image.header().id(),
                row: memory,
            })
        })
    }

    /// Buffered rows belong only to the transaction's current view and cannot shadow a stored ID.
    pub fn pending(&self, row: &MemoryMetadata) -> Result<bool, ScopedReadError> {
        let id = row.memory_id();
        Ok(
            self.versions.coordinates().overlay() == OverlayVisibility::IncludePending
                && self.owns(id, row)
                && row.is_active()
                && self.rows.get(id.to_be_bytes())?.is_none(),
        )
    }

    fn owns(&self, id: MemoryId, row: &MemoryMetadata) -> bool {
        let scope = self.versions.coordinates().scope();
        id.namespace() == scope.namespace()
            && row.memory_id() == id
            && scope.owns(row.namespace_id, row.space_id_bytes)
    }
}

struct SelectedSource {
    version: VersionId,
    row: MemoryMetadata,
}

enum SourceRefusal {
    Unavailable,
    Excluded,
    Denied,
}

fn archive_table<'a, K: redb::Key + 'static, V: redb::Value + 'static>(
    table: &'a TableDefinition<'_, K, V>,
) -> TableDefinition<'a, K, ArchiveBytes<V>> {
    use redb::TableHandle;

    TableDefinition::new(table.name())
}
