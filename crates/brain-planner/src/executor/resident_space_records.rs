//! Blocking-only physical record ownership. Caller authentication, placement
//! and crypto leases remain external prerequisites; these handles confer none.

#[path = "resident_space_search.rs"]
mod search;
pub use search::SpaceMemoryQuery;

use std::num::NonZeroUsize;
use std::sync::Arc;

use brain_core::{MemoryId, NamespaceId, RequestId, SlotIndex, MAX_SLOT_INDEX, VECTOR_DIM};
use brain_metadata::{
    read_space_encode_receipt,
    registry::{self, RegistryError},
    tables::edge::{list_memory_edges_from, list_memory_edges_to, EdgeOpError, MemoryEdgePage},
    tables::memory::{MemoryMetadata, MEMORIES_TABLE},
    tables::next_lsn::NEXT_LSN_TABLE,
    tables::slot_version::{version_for_next_occupant, SlotVersionError},
    tables::space::SpaceMetadata,
    ActiveSpaceProvision, ActiveSpaceRequest, ArtifactReader, ContentHitRequest,
    GenerationKeyError, MemoryPayloadError, MetadataDb, MetadataDbError, PublishedSpaceRecords,
    RowScope, SpaceEncodeReceipt, SpaceEncodeReceiptError, SpacePlacement, SpaceRecordsError,
    SpaceRegistrationError, SubjectDataKeys, SubjectId, TextReader,
};
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::{
    payload::{SpaceEncodePayload, SpaceTransactionPayload},
    Lsn,
};
use brain_storage::{
    GenerationFileIdentity, NamespaceCatalog, SpaceGenerationPaths, SpaceIdentity,
};
use redb::{ReadableTable, ReadableTableMetadata};

use super::{SpaceUseDrain, SpaceUseGate, SpaceUsePermit, SpaceUsePermitError};

/// Owned metadata, optional text, and optional vector from one resident snapshot.
pub type ResidentMemoryContent = (MemoryMetadata, Option<String>, Option<[f32; VECTOR_DIM]>);

#[derive(Debug, thiserror::Error)]
pub enum ResidentSpaceRecordsError {
    #[error("local namespace locator does not match the published generation")]
    NamespaceLocatorMismatch,
    #[error("space records have an invalid scoped WAL cursor")]
    InvalidWalCursor,
    #[error("space records source LSN {source_lsn} exceeds reconciled WAL LSN {through}")]
    OutsideReconciledWal { source_lsn: u64, through: u64 },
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
    #[error(transparent)]
    EncodeReceipt(#[from] SpaceEncodeReceiptError),
    #[error(transparent)]
    EncodeCommit(#[from] MetadataSinkError),
    #[error(transparent)]
    Schema(#[from] brain_metadata::schema::declared::ExactSchemaReadError),
    #[error("slot {slot} is outside the 48-bit memory identifier range")]
    SlotOutOfRange { slot: SlotIndex },
    #[error("slot {slot} has a zero version in the resident records")]
    ZeroSlotVersion { slot: SlotIndex },
    #[error(transparent)]
    SlotVersion(#[from] SlotVersionError),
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
        Self::open_with(published, namespace, catalog, operation_capacity, |pin| {
            pin.open_clean_pinned(cache_bytes)
        })
    }

    /// The owner has persisted the attested repair intent before this writable open.
    pub fn open_after_wal_reconciliation(
        published: PublishedSpaceRecords,
        namespace: NamespaceId,
        catalog: &NamespaceCatalog,
        cache_bytes: NonZeroUsize,
        operation_capacity: usize,
    ) -> Result<Self, ResidentSpaceRecordsError> {
        Self::open_with(published, namespace, catalog, operation_capacity, |pin| {
            pin.open_for_replay(cache_bytes)
        })
    }

    fn open_with(
        published: PublishedSpaceRecords,
        namespace: NamespaceId,
        catalog: &NamespaceCatalog,
        operation_capacity: usize,
        open: impl FnOnce(
            PublishedSpaceRecords,
        ) -> Result<(MetadataDb, PublishedSpaceRecords), SpaceRecordsError>,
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
        let (db, pin) = open(published)?;
        Ok(Self {
            records: Arc::new(Records { db, pin, namespace }),
            gate,
        })
    }

    pub fn require_resolved_through(&self, through: Lsn) -> Result<(), ResidentSpaceRecordsError> {
        Self::require_engine_resolved_through(&self.records.db, through)
    }

    /// Check the scoped insert frontier under the already-open exact engine.
    pub fn require_engine_resolved_through(
        db: &MetadataDb,
        through: Lsn,
    ) -> Result<(), ResidentSpaceRecordsError> {
        let txn = db.read_txn().map_err(MetadataDbError::from)?;
        let cursor = txn
            .open_table(NEXT_LSN_TABLE)?
            .get(())?
            .map(|value| value.value());
        let source_lsn = match cursor {
            Some(next) if next > 1 => next - 1,
            None if txn.open_table(MEMORIES_TABLE)?.is_empty()? => 0,
            _ => return Err(ResidentSpaceRecordsError::InvalidWalCursor),
        };
        if source_lsn > through.raw() {
            return Err(ResidentSpaceRecordsError::OutsideReconciledWal {
                source_lsn,
                through: through.raw(),
            });
        }
        Ok(())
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
    /// Resolve the identifier for an already reserved shard slot against
    /// this generation's occupancy and version. This check writes no state.
    pub fn memory_id_for_slot(
        &self,
        slot: SlotIndex,
    ) -> Result<MemoryId, ResidentSpaceRecordsError> {
        if slot > MAX_SLOT_INDEX {
            return Err(ResidentSpaceRecordsError::SlotOutOfRange { slot });
        }
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let namespace = self.records.namespace;
        let version = version_for_next_occupant(&txn, namespace, slot)?;
        if version == 0 {
            return Err(ResidentSpaceRecordsError::ZeroSlotVersion { slot });
        }
        Ok(MemoryId::pack(namespace.raw(), slot, version))
    }

    /// Look up the request in this generation's receipt table.
    pub fn encode_receipt(
        &self,
        request_id: RequestId,
    ) -> Result<Option<SpaceEncodeReceipt>, ResidentSpaceRecordsError> {
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        Ok(read_space_encode_receipt(
            &txn,
            self.identity(),
            self.records.namespace,
            request_id,
        )?)
    }

    /// A scoped empty declaration takes precedence over namespace inheritance.
    pub fn declared_schema(
        &self,
        namespace_name: &str,
    ) -> Result<Option<bool>, ResidentSpaceRecordsError> {
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        Ok(brain_metadata::schema::declared::declared_vocabulary_exact(
            &txn,
            brain_metadata::DeclScope::space(namespace_name, self.identity().space().into()),
        )?
        .map(|schema| !schema.is_empty()))
    }

    /// Observe one stored MAC slot without loading or creating key material.
    pub fn content_hit_mac_present(
        &self,
        subject: Option<SubjectId>,
    ) -> Result<bool, ResidentSpaceRecordsError> {
        use brain_metadata::tables::fingerprint::{dedup_mac_key_row, DEDUP_MAC_KEYS_TABLE};
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let table = match txn.open_table(DEDUP_MAC_KEYS_TABLE) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(false),
            Err(error) => return Err(error.into()),
        };
        let present = table
            .get(&dedup_mac_key_row(self.identity().space(), subject))?
            .is_some();
        Ok(present)
    }

    /// Bind a content hit while the generation's counted use and custody remain held.
    pub fn commit_content_hit(
        &self,
        active: SpacePlacement,
        request: &ContentHitRequest,
        has_active_schema: bool,
        keys: Option<&dyn SubjectDataKeys>,
    ) -> Result<Option<SpaceEncodeReceipt>, ResidentSpaceRecordsError> {
        Ok(self.records.pin.commit_content_hit_with_keys(
            &self.records.db,
            self.records.namespace,
            active,
            request,
            has_active_schema,
            keys,
        )?)
    }

    /// Apply a synced ENCODE using the held generation engine and descriptor.
    /// The caller retains lifecycle and exact key custody through the commit.
    pub fn commit_encode(
        &self,
        active: SpacePlacement,
        lsn: Lsn,
        payload: &SpaceEncodePayload,
        keys: &dyn SubjectDataKeys,
    ) -> Result<SpaceEncodeReceipt, ResidentSpaceRecordsError> {
        Ok(self.records.pin.commit_space_encode_with_keys(
            &self.records.db,
            self.records.namespace,
            active,
            lsn,
            payload,
            keys,
        )?)
    }

    /// Apply a synced exact-generation ENCODE group atomically in the held
    /// generation records database.
    pub fn commit_transaction(
        &self,
        active: SpacePlacement,
        lsn: Lsn,
        transaction: &SpaceTransactionPayload,
        keys: Option<&dyn SubjectDataKeys>,
    ) -> Result<Vec<SpaceEncodeReceipt>, ResidentSpaceRecordsError> {
        let receipts = match keys {
            Some(keys) => self.records.pin.commit_space_transaction_with_keys(
                &self.records.db,
                self.records.namespace,
                active,
                lsn,
                transaction,
                keys,
            )?,
            None => self.records.pin.commit_space_transaction_without_keys(
                &self.records.db,
                self.records.namespace,
                active,
                lsn,
                transaction,
            )?,
        };
        Ok(receipts)
    }

    /// Return owned active metadata, text and vector under this same counted
    /// generation and one snapshot. Keys must be this owner's live scoped
    /// source; no namespace-store key or path fallback is attempted.
    pub fn memory_content_get(
        &self,
        id: MemoryId,
        keys: &dyn SubjectDataKeys,
    ) -> Result<Option<ResidentMemoryContent>, ResidentSpaceRecordsError> {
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
            ActiveSpaceRequest::OriginalRequest | ActiveSpaceRequest::ReplayedRequest => {
                receipt.created()
            }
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
