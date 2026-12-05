//! Blocking-only physical record ownership. Caller authentication, placement
//! and crypto leases remain external prerequisites; these handles confer none.

#[path = "resident_space_search.rs"]
mod search;
pub use search::SpaceMemoryQuery;

use std::num::NonZeroUsize;
use std::sync::Arc;

use brain_core::{MemoryId, NamespaceId, VECTOR_DIM};
use brain_metadata::{
    registry::{self, RegistryError},
    tables::edge::{list_memory_edges_from, list_memory_edges_to, EdgeOpError, MemoryEdgePage},
    tables::memory::{MemoryMetadata, MEMORIES_TABLE},
    tables::space::SpaceMetadata,
    ActiveSpaceProvision, ActiveSpaceRequest, ArtifactReader, GenerationKeyError,
    MemoryPayloadError, MetadataDb, MetadataDbError, PublishedSpaceRecords, RowScope,
    SpaceRecordsError, SpaceRegistrationError, SubjectDataKeys, SubjectId, TextReader,
};
use brain_storage::{
    GenerationFileIdentity, NamespaceCatalog, SpaceGenerationPaths, SpaceIdentity,
};
use redb::ReadableTable;

use super::{SpaceUseDrain, SpaceUseGate, SpaceUsePermit, SpaceUsePermitError};

#[derive(Debug, thiserror::Error)]
pub enum ResidentSpaceRecordsError {
    #[error("local namespace locator does not match the published generation")]
    NamespaceLocatorMismatch,
    #[error(transparent)]
    Records(#[from] SpaceRecordsError),
    #[error(transparent)]
    Admission(#[from] SpaceUsePermitError),
    #[error(transparent)]
    Metadata(#[from] MetadataDbError),
    #[error(transparent)]
    Registry(#[from] RegistryError),
    #[error(transparent)]
    Registration(#[from] SpaceRegistrationError),
    #[error("memory batch of {requested} exceeds the configured budget {budget}")]
    MemoryBatchLimit {
        requested: usize,
        budget: NonZeroUsize,
    },
    #[error("memory row identity differs from its storage key")]
    MemoryKeyMismatch,
    #[error("memory row owner differs from the resident generation scope")]
    MemoryOwnerMismatch,
    #[error("memory metadata table: {0}")]
    MemoryTable(#[from] redb::TableError),
    #[error("memory metadata storage: {0}")]
    MemoryStorage(#[from] redb::StorageError),
    #[error(transparent)]
    Payload(#[from] MemoryPayloadError),
    #[error(transparent)]
    Keys(#[from] GenerationKeyError),
    #[error(transparent)]
    Edges(#[from] EdgeOpError),
    #[error("space search exceeds its {resource} budget of {limit}")]
    SearchBudget { resource: &'static str, limit: u64 },
    #[error("space search index: {0}")]
    SearchIndex(String),
}

pub struct ResidentMemoryInspection<A> {
    text: String,
    vector: Option<[f32; VECTOR_DIM]>,
    artifact: Option<A>,
    outgoing: MemoryEdgePage,
    incoming: MemoryEdgePage,
}

impl<A> ResidentMemoryInspection<A> {
    pub fn into_parts(
        self,
    ) -> (
        String,
        Option<[f32; VECTOR_DIM]>,
        Option<A>,
        MemoryEdgePage,
        MemoryEdgePage,
    ) {
        (
            self.text,
            self.vector,
            self.artifact,
            self.outgoing,
            self.incoming,
        )
    }
}

// Declaration order closes the engine before its independent descriptor pin.
struct Records {
    db: MetadataDb,
    pin: PublishedSpaceRecords,
    namespace: NamespaceId,
}

/// Unique resident authority, used only on an owning blocking worker. A future
/// resolver must ensure only one such owner is admitted for each generation.
pub struct ResidentSpaceRecords {
    records: Arc<Records>,
    gate: SpaceUseGate,
}

impl ResidentSpaceRecords {
    pub fn open(
        published: PublishedSpaceRecords,
        namespace: NamespaceId,
        catalog: &NamespaceCatalog,
        cache_bytes: NonZeroUsize,
        operation_capacity: usize,
    ) -> Result<Self, ResidentSpaceRecordsError> {
        let identity = published.identity();
        let locator_matches = catalog.lookup(namespace).is_some_and(|namespace_paths| {
            SpaceGenerationPaths::new(catalog.shard_root(), &namespace_paths, identity)
                .is_ok_and(|paths| published.matches_paths(&paths))
        });
        if !locator_matches {
            return Err(ResidentSpaceRecordsError::NamespaceLocatorMismatch);
        }
        let gate = SpaceUseGate::new(identity, operation_capacity)?;
        let (db, pin) = published.open_clean_pinned(cache_bytes)?;
        Ok(Self {
            records: Arc::new(Records { db, pin, namespace }),
            gate,
        })
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.gate.identity()
    }

    pub fn try_acquire(
        &self,
        identity: SpaceIdentity,
    ) -> Result<ResidentSpaceUse, ResidentSpaceRecordsError> {
        let permit = self.gate.admission().try_acquire(identity)?;
        Ok(ResidentSpaceUse {
            records: Arc::clone(&self.records),
            permit,
        })
    }

    #[must_use]
    pub fn begin_close(self) -> DrainingSpaceRecords {
        DrainingSpaceRecords {
            records: self.records,
            drain: self.gate.begin_drain(),
        }
    }
}

/// Move-only operation ownership, including file lifetime. Keep this on the
/// blocking worker through the real operation even when its observer cancels.
/// The Arc MUST drop before the permit: zero counts then imply no read owner.
pub struct ResidentSpaceUse {
    records: Arc<Records>,
    permit: SpaceUsePermit,
}

impl ResidentSpaceUse {
    /// Return owned active metadata, text and vector under this same counted
    /// generation and one snapshot. Keys must be this owner's live scoped
    /// source; no namespace-store key or path fallback is attempted.
    pub fn memory_content_get(
        &self,
        id: MemoryId,
        keys: &dyn SubjectDataKeys,
    ) -> Result<
        Option<(MemoryMetadata, Option<String>, Option<[f32; VECTOR_DIM]>)>,
        ResidentSpaceRecordsError,
    > {
        if id.namespace() != self.records.namespace {
            return Ok(None);
        }
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let table = txn.open_table(MEMORIES_TABLE)?;
        let Some(row) = self.read_memory_from(&table, id)? else {
            return Ok(None);
        };
        let (text, vector) = self.payloads(&txn, &row, keys)?;
        Ok(Some((row, text, vector)))
    }

    /// Use the row's stored subject to acquire its key inside the same snapshot.
    pub fn inspect_memory<K: SubjectDataKeys, A>(
        &self,
        id: MemoryId,
        edge_limit: NonZeroUsize,
        keys: impl FnOnce(Option<SubjectId>) -> Result<K, GenerationKeyError>,
        parse_artifact: impl FnOnce(&[u8]) -> Option<A>,
    ) -> Result<Option<ResidentMemoryInspection<A>>, ResidentSpaceRecordsError> {
        if id.namespace() != self.records.namespace {
            return Ok(None);
        }
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let table = txn.open_table(MEMORIES_TABLE)?;
        let Some(row) = self.read_memory_from(&table, id)? else {
            return Ok(None);
        };
        let keys = keys(row.subject())?;
        let (text, vector) = self.payloads(&txn, &row, &keys)?;
        let scope = RowScope::new(self.records.namespace, self.identity().space());
        let artifact = ArtifactReader::open(&txn, Some(&keys), scope)?
            .get(id)?
            .and_then(|bytes| parse_artifact(bytes.as_slice()));
        let outgoing = list_memory_edges_from(&txn, id, None, edge_limit.get())?;
        let incoming = list_memory_edges_to(&txn, id, None, edge_limit.get())?;
        self.check_edge_owners(&table, &outgoing)?;
        self.check_edge_owners(&table, &incoming)?;
        Ok(Some(ResidentMemoryInspection {
            text: text.unwrap_or_default(),
            vector,
            artifact,
            outgoing,
            incoming,
        }))
    }

    fn check_edge_owners(
        &self,
        table: &redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
        edges: &MemoryEdgePage,
    ) -> Result<(), ResidentSpaceRecordsError> {
        let scope = RowScope::new(self.records.namespace, self.identity().space());
        for (_, peer, _) in &edges.rows {
            if peer.namespace() != self.records.namespace {
                return Err(ResidentSpaceRecordsError::MemoryOwnerMismatch);
            }
            let peer_row = table
                .get(peer.to_be_bytes())?
                .ok_or(ResidentSpaceRecordsError::MemoryOwnerMismatch)?
                .value();
            if peer_row.memory_id_bytes != peer.to_be_bytes()
                || peer_row.namespace_id != scope.namespace_id
                || peer_row.space_id_bytes != scope.space_id_bytes
            {
                return Err(ResidentSpaceRecordsError::MemoryOwnerMismatch);
            }
        }
        Ok(())
    }

    fn payloads(
        &self,
        txn: &redb::ReadTransaction,
        row: &MemoryMetadata,
        keys: &dyn SubjectDataKeys,
    ) -> Result<(Option<String>, Option<[f32; VECTOR_DIM]>), ResidentSpaceRecordsError> {
        let text = self.read_text(txn, row, keys)?;
        let vector = brain_metadata::memory_frames::read_generation_memory_frame(
            self.records.pin.generation(),
            txn,
            self.records.namespace,
            row,
            keys,
        )?;
        Ok((text, vector))
    }

    fn read_text(
        &self,
        txn: &redb::ReadTransaction,
        row: &MemoryMetadata,
        keys: &dyn SubjectDataKeys,
    ) -> Result<Option<String>, ResidentSpaceRecordsError> {
        let scope = RowScope::new(self.records.namespace, self.identity().space());
        let text = TextReader::open(txn, Some(keys), scope)?.get_string_of_row(row)?;
        if text.as_ref().map_or(0, String::len) != row.text_size as usize {
            return Err(MemoryPayloadError::Unreadable.into());
        }
        Ok(text)
    }

    /// Read active metadata only from this counted generation. A foreign
    /// encoded namespace is absent without opening a transaction or its ID.
    pub fn memory_get(
        &self,
        id: MemoryId,
    ) -> Result<Option<MemoryMetadata>, ResidentSpaceRecordsError> {
        if id.namespace() != self.records.namespace {
            return Ok(None);
        }
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let table = txn.open_table(MEMORIES_TABLE)?;
        self.read_memory_from(&table, id)
    }

    /// The query plan/configuration supplies the ceiling. Check it before
    /// transaction admission or result allocation; preserve order and duplicates
    /// in one metadata snapshot, with no raw MVCC or file guard in the result.
    pub fn memory_hydrate(
        &self,
        ids: &[MemoryId],
        budget: NonZeroUsize,
    ) -> Result<Vec<Option<MemoryMetadata>>, ResidentSpaceRecordsError> {
        if ids.len() > budget.get() {
            return Err(ResidentSpaceRecordsError::MemoryBatchLimit {
                requested: ids.len(),
                budget,
            });
        }
        if ids
            .iter()
            .all(|id| id.namespace() != self.records.namespace)
        {
            return Ok((0..ids.len()).map(|_| None).collect());
        }
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let table = txn.open_table(MEMORIES_TABLE)?;
        let mut rows = Vec::with_capacity(ids.len());
        for id in ids {
            rows.push(self.read_memory_from(&table, *id)?);
        }
        Ok(rows)
    }

    fn read_memory_from(
        &self,
        table: &redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
        id: MemoryId,
    ) -> Result<Option<MemoryMetadata>, ResidentSpaceRecordsError> {
        if id.namespace() != self.records.namespace {
            return Ok(None);
        }
        let row = match table.get(id.to_be_bytes())? {
            Some(value) => value.value(),
            None => return Ok(None),
        };
        if row.memory_id_bytes != id.to_be_bytes() {
            return Err(ResidentSpaceRecordsError::MemoryKeyMismatch);
        }
        let scope = RowScope::new(self.records.namespace, self.identity().space());
        if row.namespace_id != scope.namespace_id || row.space_id_bytes != scope.space_id_bytes {
            return Err(ResidentSpaceRecordsError::MemoryOwnerMismatch);
        }
        Ok(row.is_active().then_some(row))
    }

    /// Hydrate an immutable provisioning decision under this exact counted
    /// resident generation. Caller keeps its placement and key leases current.
    pub fn read_active_creation(
        &self,
        active: ActiveSpaceProvision,
    ) -> Result<(bool, SpaceMetadata), ResidentSpaceRecordsError> {
        let (receipt, row) = self.records.pin.read_active_creation(
            &self.records.db,
            self.records.namespace,
            active.placement(),
        )?;
        let created = match active.request() {
            ActiveSpaceRequest::OriginalRequest => receipt.created(),
            ActiveSpaceRequest::ExistingSpace => false,
        };
        Ok((created, row))
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.permit.identity()
    }

    /// Owns all redb guards locally; the result cannot retain an MVCC/file guard.
    pub fn registry_read(&self) -> Result<Option<SpaceMetadata>, ResidentSpaceRecordsError> {
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        Ok(registry::space_get(
            &txn,
            self.records.namespace.raw(),
            *self.identity().space().0.as_bytes(),
        )?)
    }
}

/// Pending close retains the database and its reservation obligation. Dropping
/// this observer never revokes an accepted use; that use still owns the file.
/// All owners must be dropped on a blocking worker, including cancellation.
pub struct DrainingSpaceRecords {
    records: Arc<Records>,
    drain: SpaceUseDrain,
}

impl DrainingSpaceRecords {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.drain.identity()
    }

    #[must_use]
    pub fn active(&self) -> usize {
        self.drain.active()
    }

    /// A pending result returns this same owner for bounded later observation.
    /// Only a completed result permits the caller to release its reservation.
    pub fn try_close(self) -> Result<ClosedSpaceRecords, Self> {
        if self.drain.active() != 0 {
            return Err(self);
        }
        let Self { records, drain } = self;
        // Admission is closed; operation Arcs drop before their final count.
        let drained = drain.try_finish().expect("closed admission has zero uses");
        let records = match Arc::try_unwrap(records) {
            Ok(records) => records,
            Err(_) => unreachable!("only counted operations share resident records"),
        };
        let closed = ClosedSpaceRecords {
            identity: drained.identity(),
            file_identity: records.pin.file_identity(),
        };
        drop(records); // redb close work finishes before publishing this proof.
        Ok(closed)
    }
}

/// Physical close completed. This is neither placement nor key revocation.
#[derive(Debug)]
pub struct ClosedSpaceRecords {
    identity: SpaceIdentity,
    file_identity: GenerationFileIdentity,
}

impl ClosedSpaceRecords {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    #[must_use]
    pub fn file_identity(&self) -> GenerationFileIdentity {
        self.file_identity
    }
}
