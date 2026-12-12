//! WAL-based recovery driver.
//!
//! [`recover`] is the entry point. The caller supplies:
//!
//! - An already-opened [`ArenaFile`] for the shard.
//! - The WAL directory.
//! - The shard's storage UUID.
//! - A [`RecoverySinks`] implementation: the stores to replay into, one per
//!   namespace plus the shard store (the redb-backed real [`MetadataSink`]
//!   lives in `brain-metadata`; an in-memory [`RoutedInMemorySinks`] is
//!   provided here for tests).
//!
//! ## A record is replayed into the store that owns its namespace
//!
//! Every tenant read resolves through the per-namespace store, and a live write
//! applies to the record's own namespace. A replay that rebuilt those rows into
//! the shard-root store would rebuild them into a file no tenant read consults:
//! the rows would be present, the read would find nothing, and nothing would
//! report an error. So the driver asks each record which namespace owns it and
//! routes the apply to that namespace's store.
//!
//! Routing is by namespace, which is why a record has to name one. Most name it
//! in a `namespace_id` field; the rest carry it in the high 32 bits of their
//! `MemoryId`; an opaque phase body carries it inside the body, which this crate
//! cannot decode, so [`RecoverySinks::phase_body_namespace`] reads it.
//!
//! Where a record carries both, the FIELD routes it and the two need not agree.
//! They are different facts: the field is the tenant that issued the write, the
//! id names the row the write targets. A record naming another tenant's row is
//! exactly the case where they differ on purpose — it routes to the issuer's
//! store, finds no such row there, and is refused by the apply path, which is
//! the refusal the write path already made. Treating the difference as
//! corruption instead would abort a boot over a record the log is required to
//! contain: a replay failure caused by the record's own illegality is a skip,
//! not an error.
//!
//! A namespace this shard does not own is a **refusal**, never a fallback to the
//! shard store. An absent row in the wrong store is indistinguishable from a
//! namespace that simply has no rows yet, and that is exactly the distinction
//! that decides whether a replay overwrites live data.
//!
//! The arena is NOT routed. One arena file per shard, one slot cursor above
//! every slot the shard ever assigned, so a slot index means the same thing in
//! every namespace on the shard.
//!
//! The driver:
//!
//! 1. Opens a [`WalReader`] over `wal_dir`.
//! 2. Iterates records in strict LSN order.
//! 3. Skips records with `lsn <= sink.durable_lsn()`.
//! 4. Maintains a TXN buffer: records between
//!    `TXN_BEGIN` and the matching `TXN_COMMIT` are queued; `COMMIT`
//!    flushes them; `ABORT` or end-of-WAL with no commit discards them.
//! 5. Resolves each applied record's destination, writes the slot's METADATA
//!    to the arena, and calls `sink.apply`. When routing or the sink returns `Held`,
//!    the driver hands the quarantined namespace's record to [`RecoverySinks::hold`]
//!    and counts it in [`RecoveryReport::records_held`]. The hold preserves the record
//!    without applying it to the sink. The arena still reflects the record's effect as
//!    in a full replay, and the tail advances as it does for an applied record.
//! 6. Rebuilds the slot allocator from the post-replay arena.
//!
//! [`replay_held`] applies a namespace's held records when lifting quarantine, in
//! strictly ascending LSN order through the same per-kind dispatch. It bypasses the
//! durable-LSN check and leaves the arena untouched. It refuses out-of-order or duplicate
//! LSNs, shard records, and records for a namespace that still returns `Held`.
//!
//! ## The arena holds no payload
//!
//! An `Encode` record's embedding is SEALED — the encode path seals it before
//! the append — so there is no plaintext vector here to copy, and recovery
//! does not put ciphertext into a fixed-width `f32` slot either. It writes
//! occupancy, the slot version, the embedding-model fingerprint and the
//! timestamps, and nothing else.
//!
//! The same holds for `Consolidate` and `MigrateEmbedding`, whose records do
//! still carry plaintext vectors: the arena is one file inside one snapshot
//! set, so one plaintext vector from any record kind would make the claim
//! false. A replayed memory's embedding is read from the sealed by-id row in
//! the metadata store, which is where every index rebuild reads it.
//!
//! Returns a [`RecoveryReport`] and the rebuilt [`SlotAllocator`].

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use brain_core::{NamespaceId, TxnId};

use crate::arena::allocator::SlotAllocator;
use crate::arena::file::{ArenaFile, ArenaGrowError};
use crate::arena::slot::flags;
use crate::wal::kinds::WalRecordKind;
use crate::wal::payload::{
    ConsolidatePayload, EncodePayload, ForgetMode, ForgetPayload, MigrateEmbeddingPayload,
    PhaseBodyRecord, ReclaimPayload, WalPayload, WalPayloadError,
};
use crate::wal::reader::{DecodeFailure, WalReadError, WalReader};
use crate::wal::record::{WalRecord, FLAG_SUBSCRIBE_EVENT};
use crate::wal::segment::WAL_SEGMENT_HEADER_LEN;

// ---------------------------------------------------------------------------
// MetadataSink trait + in-memory impl.
// ---------------------------------------------------------------------------

/// Boundary between the storage crate and the metadata store
/// (`brain-metadata`).
///
/// The recovery driver feeds every applied record to the sink. The sink
/// is responsible for idempotency — `apply(lsn, timestamp_ns, payload)`
/// may be called more than once with the same `lsn` if recovery re-runs.
pub trait MetadataSink {
    /// The LSN through which the sink's state is durable. Recovery skips
    /// records whose `lsn <= durable_lsn()`. Returns 0 for a fresh sink.
    fn durable_lsn(&self) -> u64;

    /// Apply one record. Must be idempotent on `lsn`.
    ///
    /// `timestamp_ns` is the WAL record's wall-clock timestamp (unix
    /// nanos), threaded through so sinks can populate timestamped
    /// metadata rows (e.g. `CheckpointMeta.completed_at_unix_nanos`)
    /// without buffering record state externally.
    ///
    /// `&self`, because recovery holds a sink per namespace and resolves one
    /// per record from a shared cache of open stores. An exclusive borrow
    /// would make a store reachable through only one record at a time and
    /// put the routing decision back in the caller's hands.
    fn apply(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        payload: &WalPayload,
    ) -> Result<(), MetadataSinkError>;
}

/// Why a record could not be routed to a store.
#[derive(thiserror::Error, Debug, Clone, PartialEq, Eq)]
pub enum SinkRouteError {
    #[error("namespace {0} is quarantined; its record is held")]
    Held(crate::namespace_catalog::NamespaceUuid),

    /// No namespace with this id is registered on this shard. Refused rather
    /// than defaulted: the shard store would accept these rows and no tenant
    /// read would ever see them.
    #[error("no namespace {0} is registered on this shard")]
    UnknownNamespace(u32),

    /// The namespace is registered and its store would not open.
    #[error("the store for namespace {namespace} would not open: {reason}")]
    StoreUnavailable { namespace: u32, reason: String },

    /// A phase body did not yield the namespace it was written under.
    #[error("the phase body of record kind 0x{kind:02X} names no readable namespace: {reason}")]
    UnreadableBody { kind: u8, reason: String },
}

/// The stores recovery replays into.
///
/// One per namespace, plus the shard store for the shard-level records. The
/// implementation owns the open-store cache: redb holds an exclusive lock per
/// file, so a namespace's store must be opened exactly once per process and
/// shared, never reopened per record.
pub trait RecoverySinks {
    /// Keep `record` for `namespace`, in its WAL encoding, until the namespace's
    /// quarantine is lifted. Called in LSN order. Must be idempotent on the record's LSN.
    fn hold(
        &self,
        _namespace: crate::namespace_catalog::NamespaceUuid,
        _record: &WalRecord,
    ) -> Result<(), MetadataSinkError> {
        Err(MetadataSinkError::ScopeMismatch(
            "this recovery holds no record".into(),
        ))
    }

    /// The LSN through which every store on this shard is durable. One number,
    /// not one per store: the checkpoint that publishes it is shard-level and
    /// its `durable_lsn` is the writer's redb-committed watermark across every
    /// store, so a record at or below it is committed wherever it belongs.
    fn durable_lsn(&self) -> u64;

    /// Commit a standalone space ENCODE through its exact generation owner.
    fn apply_space_encode(
        &self,
        _lsn: crate::wal::record::Lsn,
        _record: &crate::wal::payload::SpaceEncodePayload,
    ) -> Result<(), MetadataSinkError> {
        Err(MetadataSinkError::ScopeMismatch(
            "exact space recovery owner is unavailable".into(),
        ))
    }

    /// Commit one atomic exact-generation transaction frame. Generic
    /// namespace sinks must never receive this payload.
    fn apply_space_transaction(
        &self,
        _lsn: crate::wal::record::Lsn,
        _record: &crate::wal::payload::SpaceTransactionPayload,
    ) -> Result<(), MetadataSinkError> {
        Err(MetadataSinkError::ScopeMismatch(
            "exact space transaction recovery owner is unavailable".into(),
        ))
    }

    /// Commit a standalone claim through its exact generation owner.
    fn apply_space_claim(
        &self,
        _lsn: crate::wal::record::Lsn,
        _record: &crate::wal::payload::SpaceClaimPayload,
    ) -> Result<(), MetadataSinkError> {
        Err(MetadataSinkError::ScopeMismatch(
            "exact space claim recovery owner is unavailable".into(),
        ))
    }

    /// Commit one space derivation through its exact generation owner.
    fn apply_space_derivation(
        &self,
        _lsn: crate::wal::record::Lsn,
        _record: &crate::wal::payload::SpaceDerivationPayload,
    ) -> Result<(), MetadataSinkError> {
        Err(MetadataSinkError::ScopeMismatch(
            "exact space derivation recovery owner is unavailable".into(),
        ))
    }

    /// Commit one space edit through its exact generation owner.
    fn apply_space_edit(
        &self,
        _lsn: crate::wal::record::Lsn,
        _record: &crate::wal::payload::SpaceEditPayload,
    ) -> Result<(), MetadataSinkError> {
        Err(MetadataSinkError::ScopeMismatch(
            "exact space edit recovery owner is unavailable".into(),
        ))
    }

    /// Commit one space schema change through its exact generation owner.
    fn apply_space_schema(
        &self,
        _lsn: crate::wal::record::Lsn,
        _record: &crate::wal::payload::SpaceSchemaPayload,
    ) -> Result<(), MetadataSinkError> {
        Err(MetadataSinkError::ScopeMismatch(
            "exact space schema recovery owner is unavailable".into(),
        ))
    }

    /// Commit one batch of space usage feedback through its exact generation owner.
    fn apply_space_usage(
        &self,
        _lsn: crate::wal::record::Lsn,
        _record: &crate::wal::payload::SpaceUsagePayload,
    ) -> Result<(), MetadataSinkError> {
        Err(MetadataSinkError::ScopeMismatch(
            "exact space usage recovery owner is unavailable".into(),
        ))
    }

    /// Commit one consolidation step of a space through its exact generation owner.
    fn apply_space_consolidation(
        &self,
        _lsn: crate::wal::record::Lsn,
        _record: &crate::wal::payload::SpaceConsolidationPayload,
    ) -> Result<(), MetadataSinkError> {
        Err(MetadataSinkError::ScopeMismatch(
            "exact space consolidation recovery owner is unavailable".into(),
        ))
    }

    /// Retire one space generation through its exact owner. The retirement must run to
    /// completion: every step names only that generation and repeats as a no-op.
    fn apply_space_retire(
        &self,
        _lsn: crate::wal::record::Lsn,
        _record: &crate::wal::payload::SpaceRetirePayload,
    ) -> Result<(), MetadataSinkError> {
        Err(MetadataSinkError::ScopeMismatch(
            "exact space retirement recovery owner is unavailable".into(),
        ))
    }

    /// Erase one subject from one space generation through its exact owner. The erasure must run
    /// to completion: every step names only that subject in that generation and repeats as a
    /// no-op.
    fn apply_space_subject_erase(
        &self,
        _lsn: crate::wal::record::Lsn,
        _record: &crate::wal::payload::SpaceSubjectErasePayload,
    ) -> Result<(), MetadataSinkError> {
        Err(MetadataSinkError::ScopeMismatch(
            "exact space subject erasure recovery owner is unavailable".into(),
        ))
    }

    /// Commit one batch of derived memory links through its exact generation owner.
    fn apply_space_link(
        &self,
        _lsn: crate::wal::record::Lsn,
        _record: &crate::wal::payload::SpaceLinkPayload,
    ) -> Result<(), MetadataSinkError> {
        Err(MetadataSinkError::ScopeMismatch(
            "exact space link recovery owner is unavailable".into(),
        ))
    }

    /// Commit one batch of sealed entity vectors through its exact generation owner.
    fn apply_space_entity_vectors(
        &self,
        _lsn: crate::wal::record::Lsn,
        _record: &crate::wal::payload::SpaceEntityVectorsPayload,
    ) -> Result<(), MetadataSinkError> {
        Err(MetadataSinkError::ScopeMismatch(
            "exact space entity vectors recovery owner is unavailable".into(),
        ))
    }

    /// The store that owns `namespace`'s rows — the one a tenant read of that
    /// namespace resolves through.
    ///
    /// # Errors
    /// Refuses a namespace this shard does not own, and refuses a store that
    /// will not open. Never answers with another store.
    fn namespace_sink(
        &self,
        namespace: NamespaceId,
    ) -> Result<Arc<dyn MetadataSink>, SinkRouteError>;

    /// The shard-level store: the checkpoint rows and the LSN watermark a boot
    /// must read before it knows which namespaces exist.
    fn shard_sink(&self) -> Arc<dyn MetadataSink>;

    /// The namespace a phase body was written under.
    ///
    /// The body is opaque to this crate — it is the rkyv encoding of a row
    /// type this crate does not depend on — so the implementation decodes it.
    /// Every phase body carries its namespace in the clear for exactly this
    /// reason.
    ///
    /// # Errors
    /// Refuses a body whose namespace cannot be read, rather than guessing one.
    fn phase_body_namespace(&self, record: &PhaseBodyRecord)
        -> Result<NamespaceId, SinkRouteError>;
}

#[derive(thiserror::Error, Debug, Clone, PartialEq, Eq)]
pub enum MetadataSinkError {
    /// The record belongs to a namespace whose custody is lost. Recovery hands
    /// it to [`RecoverySinks::hold`] and continues.
    #[error("held: namespace {0} is quarantined; its record is held, not applied")]
    Held(crate::namespace_catalog::NamespaceUuid),

    #[error("transient: {0}")]
    Transient(String),
    #[error("corruption: {0}")]
    Corruption(String),
    /// The payload is sealed for another namespace or space. This is not damaged
    /// storage: the record does not belong to the store replaying it. Retrying
    /// under the same scope cannot make it belong, so replay stops.
    #[error("scope mismatch: {0}")]
    ScopeMismatch(String),
    /// The record's namespace keeps its keys in a keystore that will not open,
    /// such as one whose destruction-log replica is missing. This is not damaged
    /// storage and not transient: nothing in that namespace replays until an
    /// operator restores its custody, so replay stops and names the cause.
    #[error("custody unavailable: {0}")]
    CustodyUnavailable(String),
}

/// In-process test sink — records every `(lsn, payload)` pair, deduping
/// by LSN. Useful for unit tests; the real impl lives in `brain-metadata`.
pub struct InMemoryMetadataSink {
    by_lsn: Mutex<BTreeMap<u64, WalPayload>>,
    durable_lsn: AtomicU64,
    /// LSNs whose payload this sink reports as unopenable. The real store does
    /// this per class when a subject's data key is gone: it rebuilds what it
    /// can, leaves out what it cannot re-seal, and names the LSN. Nothing
    /// aborts, because one erased subject must not make a shard unbootable.
    refuse_payload: Mutex<Vec<u64>>,
    /// The LSNs this sink actually refused a payload for, in replay order.
    refused: Mutex<Vec<u64>>,
}

impl InMemoryMetadataSink {
    #[must_use]
    pub fn new() -> Self {
        Self {
            by_lsn: Mutex::new(BTreeMap::new()),
            durable_lsn: AtomicU64::new(0),
            refuse_payload: Mutex::new(Vec::new()),
            refused: Mutex::new(Vec::new()),
        }
    }

    #[must_use]
    pub fn with_durable_lsn(lsn: u64) -> Self {
        Self {
            by_lsn: Mutex::new(BTreeMap::new()),
            durable_lsn: AtomicU64::new(lsn),
            refuse_payload: Mutex::new(Vec::new()),
            refused: Mutex::new(Vec::new()),
        }
    }

    /// Report the payload of the record at `lsn` as unopenable when it
    /// replays. The record still applies; its payload is left out.
    pub fn refuse_payload_at_lsn(&self, lsn: u64) {
        self.refuse_payload
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(lsn);
    }

    /// The LSNs whose payloads this sink refused.
    #[must_use]
    pub fn refused_payloads(&self) -> Vec<u64> {
        self.refused
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub fn set_durable_lsn(&self, lsn: u64) {
        self.durable_lsn.store(lsn, Ordering::Release);
    }

    #[must_use]
    pub fn applied(&self) -> BTreeMap<u64, WalPayload> {
        self.by_lsn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// How many records this sink applied.
    #[must_use]
    pub fn applied_count(&self) -> usize {
        self.by_lsn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }
}

impl Default for InMemoryMetadataSink {
    fn default() -> Self {
        Self::new()
    }
}

impl MetadataSink for InMemoryMetadataSink {
    fn durable_lsn(&self) -> u64 {
        self.durable_lsn.load(Ordering::Acquire)
    }

    fn apply(
        &self,
        lsn: u64,
        _timestamp_ns: u64,
        payload: &WalPayload,
    ) -> Result<(), MetadataSinkError> {
        // A payload that will not open leaves the record out and names the LSN,
        // the way the real store leaves out a class it cannot re-seal. It does
        // not fail the apply: the boot must complete.
        if self
            .refuse_payload
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&lsn)
        {
            self.refused
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(lsn);
            return Ok(());
        }
        // BTreeMap::insert overwrites — idempotent on (lsn, payload).
        self.by_lsn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(lsn, payload.clone());
        // CHECKPOINT_END advances `durable_lsn`. The defensive `fetch_max`
        // guards against out-of-order replay (recovery iterates in LSN
        // order today, but a future caller might not).
        if let WalPayload::CheckpointEnd(p) = payload {
            self.durable_lsn.fetch_max(p.durable_lsn, Ordering::AcqRel);
        }
        Ok(())
    }
}

/// In-process [`RecoverySinks`] over [`InMemoryMetadataSink`]s — one per
/// namespace, plus a shard sink. The test counterpart of the shard's real
/// namespace-store resolver.
///
/// A namespace must be registered with [`Self::with_namespace`] before a record
/// naming it replays. An unregistered namespace is refused, exactly as an
/// unregistered namespace is refused against the real store: the whole point
/// of routing is that a record whose home is unknown does not quietly land
/// somewhere a tenant read will never look.
pub struct RoutedInMemorySinks {
    shard: Arc<InMemoryMetadataSink>,
    by_namespace: Mutex<BTreeMap<u32, Arc<InMemoryMetadataSink>>>,
    /// The namespace of a phase body, keyed by the body bytes the test wrote.
    /// The real implementation decodes the body; a test states the answer.
    phase_body_namespace: Mutex<BTreeMap<Vec<u8>, u32>>,
}

impl RoutedInMemorySinks {
    #[must_use]
    pub fn new() -> Self {
        Self {
            shard: Arc::new(InMemoryMetadataSink::new()),
            by_namespace: Mutex::new(BTreeMap::new()),
            phase_body_namespace: Mutex::new(BTreeMap::new()),
        }
    }

    /// Sinks for one tenant: `namespace` registered, and the shard sink.
    ///
    /// For a fixture whose records all name one namespace and which asserts
    /// WHAT replay applied rather than where. Every OTHER namespace is still
    /// refused, which is the point — this is one registered tenant, not a
    /// store that answers for any id.
    ///
    /// There is deliberately no `impl RecoverySinks for InMemoryMetadataSink`.
    /// A single sink standing in for every namespace AND the shard is the
    /// defect this routing removes, and as a blanket impl it would be the
    /// shape every future test reached for first.
    #[must_use]
    pub fn for_namespace(namespace: u32) -> Self {
        let sinks = Self::new();
        let _ = sinks.with_namespace(namespace);
        sinks
    }

    /// Register `namespace` and return its sink.
    pub fn with_namespace(&self, namespace: u32) -> Arc<InMemoryMetadataSink> {
        let mut map = self
            .by_namespace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(
            map.entry(namespace)
                .or_insert_with(|| Arc::new(InMemoryMetadataSink::new())),
        )
    }

    /// The sink of a namespace already registered, or `None`.
    #[must_use]
    pub fn namespace(&self, namespace: u32) -> Option<Arc<InMemoryMetadataSink>> {
        self.by_namespace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&namespace)
            .map(Arc::clone)
    }

    /// The shard-level sink.
    #[must_use]
    pub fn shard(&self) -> Arc<InMemoryMetadataSink> {
        Arc::clone(&self.shard)
    }

    /// State the namespace a phase body with these exact bytes was written
    /// under. Stands in for decoding the body.
    pub fn with_phase_body(&self, body: Vec<u8>, namespace: u32) {
        self.phase_body_namespace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(body, namespace);
    }

    /// Set the shard-level durable point every store is covered by.
    pub fn set_durable_lsn(&self, lsn: u64) {
        self.shard.set_durable_lsn(lsn);
    }

    /// Every record applied to any sink, keyed by LSN. For assertions about
    /// what replay did at all, as distinct from where it put it.
    #[must_use]
    pub fn applied_everywhere(&self) -> BTreeMap<u64, WalPayload> {
        let mut all = self.shard.applied();
        for sink in self
            .by_namespace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
        {
            all.extend(sink.applied());
        }
        all
    }
}

impl Default for RoutedInMemorySinks {
    fn default() -> Self {
        Self::new()
    }
}

impl RecoverySinks for RoutedInMemorySinks {
    fn durable_lsn(&self) -> u64 {
        self.shard.durable_lsn()
    }

    fn namespace_sink(
        &self,
        namespace: NamespaceId,
    ) -> Result<Arc<dyn MetadataSink>, SinkRouteError> {
        self.namespace(namespace.raw())
            .map(|sink| sink as Arc<dyn MetadataSink>)
            .ok_or(SinkRouteError::UnknownNamespace(namespace.raw()))
    }

    fn shard_sink(&self) -> Arc<dyn MetadataSink> {
        Arc::clone(&self.shard) as Arc<dyn MetadataSink>
    }

    fn phase_body_namespace(
        &self,
        record: &PhaseBodyRecord,
    ) -> Result<NamespaceId, SinkRouteError> {
        self.phase_body_namespace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&record.body)
            .copied()
            .map(NamespaceId::from)
            .ok_or_else(|| SinkRouteError::UnreadableBody {
                kind: record.kind.as_u8(),
                reason: "this fixture was not told which namespace wrote this body".into(),
            })
    }
}

// ---------------------------------------------------------------------------
// Errors + report.
// ---------------------------------------------------------------------------

/// Why a space link or space entity vectors payload did not decode; the variant names the kind.
#[derive(thiserror::Error, Debug)]
pub enum SpaceIndexPayloadError {
    #[error(transparent)]
    Link(#[from] crate::wal::payload::SpaceLinkPayloadError),
    #[error(transparent)]
    EntityVectors(#[from] crate::wal::payload::SpaceEntityVectorsPayloadError),
}

#[derive(thiserror::Error, Debug)]
pub enum RecoveryError {
    #[error("WAL read error: {0}")]
    WalRead(#[from] WalReadError),

    #[error("space ENCODE at LSN {lsn} has an invalid WAL envelope")]
    InvalidSpaceEncodeEnvelope { lsn: u64 },

    #[error("space ENCODE decode error at LSN {lsn}: {source}")]
    SpaceEncodeDecode {
        lsn: u64,
        #[source]
        source: crate::wal::payload::SpaceEncodePayloadError,
    },

    #[error("space transaction at LSN {lsn} has an invalid WAL envelope")]
    InvalidSpaceTransactionEnvelope { lsn: u64 },

    #[error("space transaction decode error at LSN {lsn}: {source}")]
    SpaceTransactionDecode {
        lsn: u64,
        #[source]
        source: crate::wal::payload::SpaceTransactionPayloadError,
    },

    #[error("space claim at LSN {lsn} has an invalid WAL envelope")]
    InvalidSpaceClaimEnvelope { lsn: u64 },

    #[error("space claim decode error at LSN {lsn}: {source}")]
    SpaceClaimDecode {
        lsn: u64,
        #[source]
        source: crate::wal::payload::SpaceClaimPayloadError,
    },

    #[error("space derivation at LSN {lsn} has an invalid WAL envelope")]
    InvalidSpaceDerivationEnvelope { lsn: u64 },

    #[error("space derivation decode error at LSN {lsn}: {source}")]
    SpaceDerivationDecode {
        lsn: u64,
        #[source]
        source: crate::wal::payload::SpaceDerivationPayloadError,
    },

    #[error("space request of kind 0x{kind:02X} at LSN {lsn} has an invalid WAL envelope")]
    InvalidSpaceRequestEnvelope { lsn: u64, kind: u8 },

    #[error("space request of kind 0x{kind:02X} decode error at LSN {lsn}: {source}")]
    SpaceRequestDecode {
        lsn: u64,
        kind: u8,
        #[source]
        source: crate::wal::payload::SpaceRequestPayloadError,
    },

    #[error("space retirement decode error at LSN {lsn}: {source}")]
    SpaceRetireDecode {
        lsn: u64,
        #[source]
        source: crate::wal::payload::SpaceRetirePayloadError,
    },

    #[error("space subject erasure decode error at LSN {lsn}: {source}")]
    SpaceSubjectEraseDecode {
        lsn: u64,
        #[source]
        source: crate::wal::payload::SpaceSubjectErasePayloadError,
    },

    #[error("space index record of kind 0x{kind:02X} at LSN {lsn} has an invalid WAL envelope")]
    InvalidSpaceIndexEnvelope { lsn: u64, kind: u8 },

    #[error("space index record decode error at LSN {lsn}: {source}")]
    SpaceIndexDecode {
        lsn: u64,
        #[source]
        source: SpaceIndexPayloadError,
    },

    #[error("WAL starts at LSN {found}, past the first unresolved LSN {expected}")]
    MissingReplayPrefix { expected: u64, found: u64 },

    #[error("no WAL segments exist for the shard checkpoint at LSN {durable_lsn}")]
    MissingWalAfterCheckpoint { durable_lsn: u64 },

    #[error("WAL resolves through LSN {found}, below the durable checkpoint {durable_lsn}")]
    MissingReplayTail { found: u64, durable_lsn: u64 },

    #[error("checkpoint at LSN {lsn} claims an unresolved prefix through {durable_lsn}")]
    InvalidCheckpointPrefix { lsn: u64, durable_lsn: u64 },

    #[error("payload decode error at LSN {lsn}: {source}")]
    PayloadDecodeError {
        lsn: u64,
        #[source]
        source: WalPayloadError,
    },

    #[error("failed to grow arena to fit slot {idx} at LSN {lsn}: {source}")]
    ArenaGrow {
        idx: u64,
        lsn: u64,
        #[source]
        source: ArenaGrowError,
    },

    #[error("held record at lsn {lsn} does not follow lsn {previous}")]
    HeldOutOfOrder { previous: u64, lsn: u64 },

    #[error("metadata sink rejected record at LSN {lsn}: {source}")]
    SinkError {
        lsn: u64,
        #[source]
        source: MetadataSinkError,
    },

    /// The record could not be routed to the store that owns its rows.
    ///
    /// A refusal, not a skip and not a fallback. Rebuilding the row into the
    /// shard store would make it present in a file no tenant read consults,
    /// and a read of a namespace with no rows yet looks the same — which is
    /// the distinction that decides whether a replay overwrites live data.
    /// Skipping instead would drop an acknowledged write. A boot that stops is
    /// recoverable; a boot that silently disagrees with the log is not.
    #[error(
        "record at LSN {lsn} cannot be routed to the store that owns its rows, so it is \
         refused rather than rebuilt where no tenant read would find it: {source}"
    )]
    Routing {
        lsn: u64,
        #[source]
        source: SinkRouteError,
    },

    #[error(
        "WAL segment {segment_seq} has a durability hole at byte {offset} with \
             {survivor_count} acknowledged record(s) beyond it (first LSN \
             {first_survivor_lsn:?}, cause: {cause}); refusing to discard acknowledged writes — an \
             operator must repair this WAL explicitly"
    )]
    AcknowledgedDataBehindHole {
        segment_seq: u64,
        offset: u64,
        survivor_count: u64,
        first_survivor_lsn: Option<u64>,
        cause: DecodeFailure,
    },

    #[error(
        "transaction {txn_id:?} buffered more records ({buffered}) than its declared \
         expected_record_count ({expected}) without a commit — WAL is corrupt"
    )]
    TxnBufferOverflow {
        txn_id: TxnId,
        buffered: usize,
        expected: u32,
    },

    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveryReport {
    /// Number of records the driver applied (counts records inside a
    /// committed transaction as applied).
    pub records_replayed: u64,
    /// Records of quarantined namespaces handed to [`RecoverySinks::hold`].
    /// These count separately from replayed and skipped records.
    pub records_held: u64,
    /// Records skipped because `lsn <= sink.durable_lsn()`.
    pub records_skipped: u64,
    /// Records discarded by `TXN_ABORT` or a partial transaction at EOL.
    pub records_discarded: u64,
    /// LSN of the next record the WAL should write. After recovery, the
    /// caller resumes appending starting here.
    ///
    /// This is `last_good_lsn + 1` where `last_good_lsn` is the LSN of the
    /// last record in the durable WAL prefix. The prefix includes held records
    /// and excludes discarded transaction members and torn tail records.
    /// New appends reuse the LSNs of the truncated bytes.
    pub next_lsn: u64,
    /// Segment and byte position immediately after the durable WAL prefix.
    /// Reopening truncates uncommitted transaction members or torn bytes
    /// after this position before appending new records.
    /// `None` only when the WAL directory held no segments at all.
    pub tail: Option<WalTail>,
    /// Set when boot cuts the log back at a durability hole: a crash tears a
    /// multi-page batch and the bytes past the hole are never acked to any
    /// client. Operators need the exact extent, so it is reported rather than
    /// merely logged.
    pub hole_discard: Option<WalHoleDiscard>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalTail {
    pub segment_seq: u64,
    pub offset: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalHoleDiscard {
    pub segment_seq: u64,
    /// Byte offset of the hole in that segment.
    pub hole_offset: u64,
    /// Bytes from the recovered tail to the end of the segment file.
    pub discarded_bytes: u64,
    /// First LSN that no longer exists in the log (`next_lsn` after recovery).
    pub first_discarded_lsn: u64,
    /// Highest LSN still recognizable past the hole, when any record there
    /// decoded. The LSNs lost inside the hole itself are unknowable — the
    /// bytes are zeros — so this is a floor, not the full extent.
    pub last_recognizable_lsn: Option<u64>,
    /// Count of well-formed records found past the hole.
    pub recognizable_record_count: u64,
}

// ---------------------------------------------------------------------------
// recover().
// ---------------------------------------------------------------------------

/// Replay every WAL record under `wal_dir` onto `arena` and, per record, onto
/// the store in `sinks` that owns that record's namespace, then rebuild the
/// slot allocator. See the module docs for the full algorithm.
pub fn recover(
    arena: &mut ArenaFile,
    wal_dir: &Path,
    shard_uuid: [u8; 16],
    sinks: &dyn RecoverySinks,
) -> Result<(RecoveryReport, SlotAllocator), RecoveryError> {
    let durable_lsn = sinks.durable_lsn();
    let mut reader = WalReader::open(wal_dir, shard_uuid)?;
    if reader.segments().is_empty() && durable_lsn != 0 {
        return Err(RecoveryError::MissingWalAfterCheckpoint { durable_lsn });
    }
    if let Some(first) = reader.segments().first() {
        let expected = durable_lsn.saturating_add(1);
        if first.starting_lsn > expected {
            return Err(RecoveryError::MissingReplayPrefix {
                expected,
                found: first.starting_lsn,
            });
        }
    }

    let mut records_replayed: u64 = 0;
    let mut records_held: u64 = 0;
    let mut records_skipped: u64 = 0;
    let mut records_discarded: u64 = 0;
    let mut hole_discard: Option<(u64, u64, u64, Option<u64>, u64)> = None;

    // The durably-good, fully-applied tail: the LSN + physical position
    // (segment_seq, end offset) of the last record we're certain is
    // committed and applied. Advances only at a clean boundary — never
    // while a transaction is open — so a dangling `TxnBegin` (+ members)
    // at the end of the WAL leaves the tail pointing *before* the begin.
    // An empty retained segment resumes at its header's starting LSN.
    let mut last_good_lsn = reader
        .segments()
        .first()
        .map_or(0, |segment| segment.starting_lsn.saturating_sub(1));
    let mut good_tail_offset: Option<usize> = None;
    let mut good_tail_segment_seq: Option<u64> = None;

    // TXN state machine.
    let mut active_txn: Option<TxnId> = None;
    let mut active_txn_expected: u32 = 0;
    let mut txn_buffer: Vec<(WalRecord, WalPayload)> = Vec::new();

    while let Some(item) = reader.next() {
        let record = match item {
            Ok(record) => record,
            Err(WalReadError::MidSegmentCorruption {
                segment_seq,
                offset,
                in_active_segment,
                survivors,
                cause,
            }) => {
                // The durability rule is: every byte written before an
                // acknowledged record is durable when its ack is sent. The
                // committer owns the file, append offsets increase strictly,
                // and an ack follows both the full-length write_at and
                // fdatasync; fdatasync flushes the whole file's dirty data.
                // Therefore a record beyond a non-durable hole cannot be
                // acknowledged. Truncating to the last good record preserves
                // every promise made to a client. A hole in a fully-rolled-
                // over segment is an exception because later segments can
                // contain acked records whose fdatasync does not repair this
                // file. A survivor at or below sink.durable_lsn() is also an
                // exception because metadata already durably applies it.
                if !in_active_segment || survivors.first_lsn.is_some_and(|lsn| lsn <= durable_lsn) {
                    return Err(RecoveryError::AcknowledgedDataBehindHole {
                        segment_seq,
                        offset,
                        survivor_count: survivors.count,
                        first_survivor_lsn: survivors.first_lsn,
                        cause,
                    });
                }

                let segment = reader
                    .segments()
                    .iter()
                    .find(|segment| segment.segment_seq == segment_seq)
                    .expect("corruption segment is present in reader metadata");
                let recovered_tail_offset = if good_tail_segment_seq == Some(segment_seq) {
                    good_tail_offset.unwrap_or(WAL_SEGMENT_HEADER_LEN)
                } else {
                    WAL_SEGMENT_HEADER_LEN
                } as u64;
                hole_discard = Some((
                    segment_seq,
                    offset,
                    segment.file_size.saturating_sub(recovered_tail_offset),
                    survivors.last_lsn,
                    survivors.count,
                ));
                break;
            }
            Err(e) => return Err(e.into()),
        };
        let lsn = record.lsn.raw();

        // Records at or below the durable checkpoint are already applied
        // and committed. They are part of the good prefix, so advance the
        // tail; but they can never sit inside an open transaction (the
        // checkpoint boundary is itself a commit boundary), so this is
        // always a clean boundary.
        if lsn <= durable_lsn {
            records_skipped += 1;
            advance_tail(
                &reader,
                lsn,
                &mut last_good_lsn,
                &mut good_tail_offset,
                &mut good_tail_segment_seq,
            );
            continue;
        }

        if let Some(settled) =
            replay_exact_space(sinks, &record, active_txn.is_some(), HeldAnswer::Hold)?
        {
            match settled {
                Settled::Applied => records_replayed += 1,
                Settled::Held => records_held += 1,
            }
            advance_tail(
                &reader,
                lsn,
                &mut last_good_lsn,
                &mut good_tail_offset,
                &mut good_tail_segment_seq,
            );
            continue;
        }

        // Subscribe-replay change-feed events ride the WAL under the same
        // record kinds as the durable write records, distinguished only by
        // this flag. They are not state mutations — the durable record
        // carries the data recovery needs — so skip them here. (Decoding
        // their CBOR body as a typed-graph row would fail outright.) A
        // flagged event outside a transaction is a clean boundary; one
        // buffered inside an open txn is not, so only advance when idle.
        if record.flags & FLAG_SUBSCRIBE_EVENT != 0 {
            records_skipped += 1;
            if active_txn.is_none() {
                advance_tail(
                    &reader,
                    lsn,
                    &mut last_good_lsn,
                    &mut good_tail_offset,
                    &mut good_tail_segment_seq,
                );
            }
            continue;
        }

        let payload = record
            .typed_payload()
            .map_err(|source| RecoveryError::PayloadDecodeError { lsn, source })?;
        if let WalPayload::CheckpointEnd(checkpoint) = &payload {
            if active_txn.is_some() || checkpoint.durable_lsn >= lsn {
                return Err(RecoveryError::InvalidCheckpointPrefix {
                    lsn,
                    durable_lsn: checkpoint.durable_lsn,
                });
            }
        }

        if let Some(current_txn) = active_txn {
            // Inside a transaction.
            match &payload {
                WalPayload::TxnCommit(p) if p.txn_id == current_txn => {
                    txn_buffer.push((record, payload));
                    // Replay the whole batch.
                    let buffered = std::mem::take(&mut txn_buffer);
                    active_txn = None;
                    active_txn_expected = 0;
                    for (b_record, b_payload) in &buffered {
                        match apply(arena, sinks, b_record, b_payload)? {
                            Settled::Applied => records_replayed += 1,
                            Settled::Held => records_held += 1,
                        }
                    }
                    // Commit closes the txn: this is a clean boundary.
                    advance_tail(
                        &reader,
                        lsn,
                        &mut last_good_lsn,
                        &mut good_tail_offset,
                        &mut good_tail_segment_seq,
                    );
                }
                WalPayload::TxnAbort(p) if p.txn_id == current_txn => {
                    records_discarded += txn_buffer.len() as u64;
                    txn_buffer.clear();
                    active_txn = None;
                    active_txn_expected = 0;
                    // Abort closes the txn without applying anything, but
                    // the abort record itself is durably good — the tail
                    // may advance to just past it.
                    advance_tail(
                        &reader,
                        lsn,
                        &mut last_good_lsn,
                        &mut good_tail_offset,
                        &mut good_tail_segment_seq,
                    );
                }
                // A second `TxnBegin` while one is open means the first
                // never committed (dangling). Discard ONLY the first txn's
                // buffered records, then start the new one — a dangling
                // txn must never consume unrelated records.
                WalPayload::TxnBegin(p) => {
                    records_discarded += txn_buffer.len() as u64;
                    txn_buffer.clear();
                    active_txn = Some(p.txn_id);
                    active_txn_expected = p.expected_record_count;
                    txn_buffer.push((record, payload));
                }
                _ => {
                    // Defense-in-depth: bound the buffer by the declared
                    // member count so a corrupt/never-terminated txn can't
                    // buffer unboundedly (OOM). The buffer legitimately
                    // holds begin (1) + expected members; a further member
                    // before commit/abort means the WAL is corrupt.
                    if txn_buffer.len() > active_txn_expected as usize {
                        return Err(RecoveryError::TxnBufferOverflow {
                            txn_id: current_txn,
                            buffered: txn_buffer.len(),
                            expected: active_txn_expected,
                        });
                    }
                    txn_buffer.push((record, payload));
                }
            }
        } else {
            // Normal mode.
            match &payload {
                WalPayload::TxnBegin(p) => {
                    active_txn = Some(p.txn_id);
                    active_txn_expected = p.expected_record_count;
                    txn_buffer.push((record, payload));
                    // Opening a txn is NOT a boundary: the tail stays put
                    // until we see the matching commit.
                }
                _ => {
                    match apply(arena, sinks, &record, &payload)? {
                        Settled::Applied => records_replayed += 1,
                        Settled::Held => records_held += 1,
                    }
                    advance_tail(
                        &reader,
                        lsn,
                        &mut last_good_lsn,
                        &mut good_tail_offset,
                        &mut good_tail_segment_seq,
                    );
                }
            }
        }
    }

    // Partial transaction at end of WAL: discard ONLY its own buffered
    // records. The tail already points before the dangling begin.
    if active_txn.is_some() {
        records_discarded += txn_buffer.len() as u64;
    }

    // Reopen truncates the segment that holds the tail and removes every
    // later segment. New appends then resume at `last_good_lsn + 1`, reusing
    // the truncated LSNs with no gap.
    let tail = match good_tail_segment_seq {
        Some(segment_seq) => Some(WalTail {
            segment_seq,
            offset: good_tail_offset.unwrap_or(WAL_SEGMENT_HEADER_LEN) as u64,
        }),
        None => reader.oldest_segment_seq().map(|segment_seq| WalTail {
            segment_seq,
            offset: WAL_SEGMENT_HEADER_LEN as u64,
        }),
    };
    if last_good_lsn < durable_lsn {
        return Err(RecoveryError::MissingReplayTail {
            found: last_good_lsn,
            durable_lsn,
        });
    }
    let next_lsn = last_good_lsn + 1;
    let hole_discard = hole_discard.map(
        |(
            segment_seq,
            hole_offset,
            discarded_bytes,
            last_recognizable_lsn,
            recognizable_record_count,
        )| {
            let report = WalHoleDiscard {
                segment_seq,
                hole_offset,
                discarded_bytes,
                first_discarded_lsn: next_lsn,
                last_recognizable_lsn,
                recognizable_record_count,
            };
            tracing::warn!(
                segment_seq = report.segment_seq,
                hole_offset = report.hole_offset,
                discarded_bytes = report.discarded_bytes,
                first_discarded_lsn = report.first_discarded_lsn,
                last_recognizable_lsn = ?report.last_recognizable_lsn,
                recognizable_record_count = report.recognizable_record_count,
                "WAL durability hole discarded during recovery"
            );
            report
        },
    );

    let allocator = SlotAllocator::rebuild_from_arena(arena);
    Ok((
        RecoveryReport {
            records_replayed,
            records_held,
            records_skipped,
            records_discarded,
            next_lsn,
            tail,
            hole_discard,
        },
        allocator,
    ))
}

/// Held records replay in LSN order exactly as recovery would have applied them;
/// their arena effect was applied when they were held. A rerun after an
/// interrupted lift is safe because every sink apply is idempotent on its LSN.
pub fn replay_held(sinks: &dyn RecoverySinks, records: &[WalRecord]) -> Result<u64, RecoveryError> {
    let mut previous = None;
    let mut applied = 0;
    for record in records {
        let lsn = record.lsn.raw();
        if let Some(previous) = previous {
            if lsn <= previous {
                return Err(RecoveryError::HeldOutOfOrder { previous, lsn });
            }
        }
        previous = Some(lsn);

        let settled = match replay_exact_space(sinks, record, false, HeldAnswer::Refuse)? {
            Some(settled) => settled,
            None => {
                let payload = record
                    .typed_payload()
                    .map_err(|source| RecoveryError::PayloadDecodeError { lsn, source })?;
                if matches!(home_of(lsn, &payload)?, Home::Shard) {
                    return Err(RecoveryError::SinkError {
                        lsn,
                        source: MetadataSinkError::ScopeMismatch(
                            "a shard record is never held".into(),
                        ),
                    });
                }
                let sink = resolve_sink(sinks, lsn, &payload).map_err(|error| match error {
                    RecoveryError::Routing {
                        lsn,
                        source: SinkRouteError::Held(namespace),
                    } => RecoveryError::SinkError {
                        lsn,
                        source: MetadataSinkError::Held(namespace),
                    },
                    other => other,
                })?;
                settle(
                    sinks,
                    record,
                    sink.apply(lsn, record.timestamp_ns, &payload),
                    HeldAnswer::Refuse,
                )?
            }
        };
        if let Settled::Applied = settled {
            applied += 1;
        }
    }
    Ok(applied)
}

enum Settled {
    Applied,
    Held,
}

/// What settlement does with a sink's `Held` answer.
#[derive(Clone, Copy)]
enum HeldAnswer {
    /// Boot recovery hands the record to [`RecoverySinks::hold`].
    Hold,
    /// Lifting a quarantine returns a sink error for a held answer.
    Refuse,
}

fn settle(
    sinks: &dyn RecoverySinks,
    record: &WalRecord,
    applied: Result<(), MetadataSinkError>,
    held: HeldAnswer,
) -> Result<Settled, RecoveryError> {
    let lsn = record.lsn.raw();
    match applied {
        Ok(()) => Ok(Settled::Applied),
        Err(MetadataSinkError::Held(namespace)) if matches!(held, HeldAnswer::Hold) => {
            sinks
                .hold(namespace, record)
                .map_err(|source| RecoveryError::SinkError { lsn, source })?;
            Ok(Settled::Held)
        }
        Err(source) => Err(RecoveryError::SinkError { lsn, source }),
    }
}

fn replay_exact_space(
    sinks: &dyn RecoverySinks,
    record: &WalRecord,
    in_legacy_txn: bool,
    held: HeldAnswer,
) -> Result<Option<Settled>, RecoveryError> {
    let lsn = record.lsn.raw();
    let applied = match record.kind {
        WalRecordKind::SpaceEncode => {
            use crate::wal::payload::SpaceEncodePayload;

            if in_legacy_txn || record.flags != 0 {
                return Err(RecoveryError::InvalidSpaceEncodeEnvelope { lsn });
            }
            let payload = SpaceEncodePayload::decode(&record.payload)
                .map_err(|source| RecoveryError::SpaceEncodeDecode { lsn, source })?;
            if payload.space_id_lo64() != record.space_id_lo64 {
                return Err(RecoveryError::InvalidSpaceEncodeEnvelope { lsn });
            }
            sinks.apply_space_encode(record.lsn, &payload)
        }
        WalRecordKind::SpaceTransaction => {
            use crate::wal::payload::SpaceTransactionPayload;

            if in_legacy_txn || record.flags != 0 {
                return Err(RecoveryError::InvalidSpaceTransactionEnvelope { lsn });
            }
            let payload = SpaceTransactionPayload::decode(&record.payload)
                .map_err(|source| RecoveryError::SpaceTransactionDecode { lsn, source })?;
            if payload.identity().space().0.as_u128() as u64 != record.space_id_lo64 {
                return Err(RecoveryError::InvalidSpaceTransactionEnvelope { lsn });
            }
            sinks.apply_space_transaction(record.lsn, &payload)
        }
        WalRecordKind::SpaceClaim => {
            use crate::wal::payload::SpaceClaimPayload;

            if in_legacy_txn || record.flags != 0 {
                return Err(RecoveryError::InvalidSpaceClaimEnvelope { lsn });
            }
            let payload = SpaceClaimPayload::decode(&record.payload)
                .map_err(|source| RecoveryError::SpaceClaimDecode { lsn, source })?;
            if payload.identity().space().0.as_u128() as u64 != record.space_id_lo64 {
                return Err(RecoveryError::InvalidSpaceClaimEnvelope { lsn });
            }
            sinks.apply_space_claim(record.lsn, &payload)
        }
        WalRecordKind::SpaceDerivation => {
            use crate::wal::payload::SpaceDerivationPayload;

            if in_legacy_txn || record.flags != 0 {
                return Err(RecoveryError::InvalidSpaceDerivationEnvelope { lsn });
            }
            let payload = SpaceDerivationPayload::decode(&record.payload)
                .map_err(|source| RecoveryError::SpaceDerivationDecode { lsn, source })?;
            if payload.identity().space().0.as_u128() as u64 != record.space_id_lo64 {
                return Err(RecoveryError::InvalidSpaceDerivationEnvelope { lsn });
            }
            sinks.apply_space_derivation(record.lsn, &payload)
        }
        _ => {
            if let Some(settled) = replay_space_request(sinks, record, in_legacy_txn, held)? {
                return Ok(Some(settled));
            }
            return replay_space_index(sinks, record, in_legacy_txn, held);
        }
    };
    settle(sinks, record, applied, held).map(Some)
}

/// Applies a space edit, schema, usage, consolidation, retirement or subject erasure record through
/// its exact generation owner,
/// and returns `None` for any other kind. A record inside a legacy transaction, a flagged record
/// and a frame whose space differs from its payload are refused before any sink is called.
fn replay_space_request(
    sinks: &dyn RecoverySinks,
    record: &WalRecord,
    in_legacy_txn: bool,
    held: HeldAnswer,
) -> Result<Option<Settled>, RecoveryError> {
    let applied = match record.kind {
        WalRecordKind::SpaceEdit => {
            sinks.apply_space_edit(record.lsn, &exact_space_request(record, in_legacy_txn)?)
        }
        WalRecordKind::SpaceSchema => {
            sinks.apply_space_schema(record.lsn, &exact_space_request(record, in_legacy_txn)?)
        }
        WalRecordKind::SpaceUsage => {
            sinks.apply_space_usage(record.lsn, &exact_space_request(record, in_legacy_txn)?)
        }
        WalRecordKind::SpaceConsolidation => sinks
            .apply_space_consolidation(record.lsn, &exact_space_request(record, in_legacy_txn)?),
        WalRecordKind::SpaceRetire => {
            sinks.apply_space_retire(record.lsn, &exact_space_retire(record, in_legacy_txn)?)
        }
        WalRecordKind::SpaceSubjectErase => sinks.apply_space_subject_erase(
            record.lsn,
            &exact_space_subject_erase(record, in_legacy_txn)?,
        ),
        _ => return Ok(None),
    };
    settle(sinks, record, applied, held).map(Some)
}

fn exact_space_request<R: crate::wal::payload::SpaceRequestRecord>(
    record: &WalRecord,
    in_legacy_txn: bool,
) -> Result<crate::wal::payload::SpaceRequestPayload<R>, RecoveryError> {
    use crate::wal::payload::{SpaceRequestPayload, SpaceRequestPayloadError as E};

    let lsn = record.lsn.raw();
    let kind = record.kind.as_u8();
    if in_legacy_txn || record.flags != 0 {
        return Err(RecoveryError::InvalidSpaceRequestEnvelope { lsn, kind });
    }
    SpaceRequestPayload::from_wal_record(record).map_err(|source| match source {
        E::WrongKind(_) | E::Flags(_) | E::SpaceMismatch => {
            RecoveryError::InvalidSpaceRequestEnvelope { lsn, kind }
        }
        source => RecoveryError::SpaceRequestDecode { lsn, kind, source },
    })
}

fn exact_space_retire(
    record: &WalRecord,
    in_legacy_txn: bool,
) -> Result<crate::wal::payload::SpaceRetirePayload, RecoveryError> {
    use crate::wal::payload::{SpaceRetirePayload, SpaceRetirePayloadError as E};

    let lsn = record.lsn.raw();
    let kind = record.kind.as_u8();
    if in_legacy_txn || record.flags != 0 {
        return Err(RecoveryError::InvalidSpaceRequestEnvelope { lsn, kind });
    }
    SpaceRetirePayload::from_wal_record(record).map_err(|source| match source {
        E::WrongKind(_) | E::Flags(_) | E::SpaceMismatch => {
            RecoveryError::InvalidSpaceRequestEnvelope { lsn, kind }
        }
        source => RecoveryError::SpaceRetireDecode { lsn, source },
    })
}

fn exact_space_subject_erase(
    record: &WalRecord,
    in_legacy_txn: bool,
) -> Result<crate::wal::payload::SpaceSubjectErasePayload, RecoveryError> {
    use crate::wal::payload::{SpaceSubjectErasePayload, SpaceSubjectErasePayloadError as E};

    let lsn = record.lsn.raw();
    let kind = record.kind.as_u8();
    if in_legacy_txn || record.flags != 0 {
        return Err(RecoveryError::InvalidSpaceRequestEnvelope { lsn, kind });
    }
    SpaceSubjectErasePayload::from_wal_record(record).map_err(|source| match source {
        E::WrongKind(_) | E::Flags(_) | E::SpaceMismatch => {
            RecoveryError::InvalidSpaceRequestEnvelope { lsn, kind }
        }
        source => RecoveryError::SpaceSubjectEraseDecode { lsn, source },
    })
}

/// Applies a space link or space entity vectors record through its exact generation owner, and
/// returns `None` for any other kind. A record inside a legacy transaction, a flagged record and
/// a frame whose space differs from its payload are refused before any sink is called.
fn replay_space_index(
    sinks: &dyn RecoverySinks,
    record: &WalRecord,
    in_legacy_txn: bool,
    held: HeldAnswer,
) -> Result<Option<Settled>, RecoveryError> {
    use crate::wal::payload::{
        SpaceEntityVectorsPayload, SpaceEntityVectorsPayloadError as V, SpaceLinkPayload,
        SpaceLinkPayloadError as L,
    };

    let lsn = record.lsn.raw();
    let kind = record.kind.as_u8();
    let envelope = || RecoveryError::InvalidSpaceIndexEnvelope { lsn, kind };
    let applied = match record.kind {
        WalRecordKind::SpaceLink => {
            if in_legacy_txn {
                return Err(envelope());
            }
            let payload =
                SpaceLinkPayload::from_wal_record(record).map_err(|source| match source {
                    L::WrongKind(_) | L::Flags(_) | L::SpaceMismatch => envelope(),
                    source => RecoveryError::SpaceIndexDecode {
                        lsn,
                        source: source.into(),
                    },
                })?;
            sinks.apply_space_link(record.lsn, &payload)
        }
        WalRecordKind::SpaceEntityVectors => {
            if in_legacy_txn {
                return Err(envelope());
            }
            let payload =
                SpaceEntityVectorsPayload::from_wal_record(record).map_err(
                    |source| match source {
                        V::WrongKind(_) | V::Flags(_) | V::SpaceMismatch => envelope(),
                        source => RecoveryError::SpaceIndexDecode {
                            lsn,
                            source: source.into(),
                        },
                    },
                )?;
            sinks.apply_space_entity_vectors(record.lsn, &payload)
        }
        _ => return Ok(None),
    };
    settle(sinks, record, applied, held).map(Some)
}

/// Advance the durably-good tail to the record the reader just yielded.
/// Reads the reader's post-decode cursor position so the offset is the byte
/// immediately after the record in its segment file.
fn advance_tail(
    reader: &WalReader,
    lsn: u64,
    last_good_lsn: &mut u64,
    good_tail_offset: &mut Option<usize>,
    good_tail_segment_seq: &mut Option<u64>,
) {
    *last_good_lsn = lsn;
    *good_tail_offset = reader.last_record_end_offset();
    *good_tail_segment_seq = reader.last_record_segment_seq();
}

// ---------------------------------------------------------------------------
// Apply helpers.
// ---------------------------------------------------------------------------

fn apply(
    arena: &mut ArenaFile,
    sinks: &dyn RecoverySinks,
    record: &WalRecord,
    payload: &WalPayload,
) -> Result<Settled, RecoveryError> {
    let lsn = record.lsn.raw();
    // A record changes the arena only after routing acquires its destination or returns
    // Held for its namespace. Recovery writes a held record's arena effect before
    // holding it. All other routing failures leave the arena untouched.
    let sink = match resolve_sink(sinks, lsn, payload) {
        Ok(sink) => sink,
        Err(RecoveryError::Routing {
            source: SinkRouteError::Held(namespace),
            ..
        }) => {
            apply_to_arena(arena, record, payload)?;
            return settle(
                sinks,
                record,
                Err(MetadataSinkError::Held(namespace)),
                HeldAnswer::Hold,
            );
        }
        Err(error) => return Err(error),
    };
    apply_to_arena(arena, record, payload)?;
    settle(
        sinks,
        record,
        sink.apply(lsn, record.timestamp_ns, payload),
        HeldAnswer::Hold,
    )
}

/// Where a record's rows belong, as the record itself states it.
///
/// `Body` is the one case this crate cannot answer: a phase body is the rkyv
/// encoding of a row type this crate does not depend on, so the namespace is
/// read by the caller's [`RecoverySinks::phase_body_namespace`].
enum Home<'a> {
    Namespace(NamespaceId),
    Shard,
    Body(&'a PhaseBodyRecord),
}

/// Read the namespace a record is routed by: the tenant that issued the write.
///
/// The `namespace_id` field is the authority wherever a record carries one,
/// because it is the scope the write path ran under, and that is the store whose
/// rows the issuer is entitled to touch. The namespace packed into a `MemoryId`
/// names the row the record TARGETS, which is a different fact and may name
/// another tenant; it is the routing authority only where the record carries no
/// field of its own.
fn home_of<'a>(lsn: u64, payload: &'a WalPayload) -> Result<Home<'a>, RecoveryError> {
    let _ = lsn;
    match payload {
        // The field: the issuing tenant, even when the id names another
        // tenant's row. That record routes here and is refused by the apply
        // path against the row's own stored scope, which is where the
        // cross-tenant check belongs and already lives.
        WalPayload::Encode(p) => Ok(Home::Namespace(p.namespace_id)),
        WalPayload::Forget(p) => Ok(Home::Namespace(p.namespace_id)),
        WalPayload::RestoreMemory(p) => Ok(Home::Namespace(p.namespace_id)),
        // The field alone: an edge and a relation name node references, not one
        // owning id, so the scope the write ran under is the only statement.
        WalPayload::Link(p) => Ok(Home::Namespace(p.namespace_id)),
        WalPayload::Unlink(p) => Ok(Home::Namespace(p.namespace_id)),
        WalPayload::RelationLink(p) => Ok(Home::Namespace(p.namespace_id)),
        WalPayload::RelationSupersede(p) => Ok(Home::Namespace(p.new.namespace_id)),
        WalPayload::RelationTombstone(p) => Ok(Home::Namespace(p.namespace_id)),
        // The id alone: these records carry no scope field, and the namespace
        // in the id is what makes the row they touch nameable at all.
        WalPayload::Reclaim(p) => Ok(Home::Namespace(p.memory_id.namespace())),
        WalPayload::Consolidate(p) => Ok(Home::Namespace(p.new_memory_id.namespace())),
        WalPayload::UpdateKind(p) => Ok(Home::Namespace(p.memory_id.namespace())),
        WalPayload::UpdateSession(p) => Ok(Home::Namespace(p.memory_id.namespace())),
        WalPayload::MigrateEmbedding(p) => Ok(Home::Namespace(p.memory_id.namespace())),
        // Shard-level state. A checkpoint's durable point covers every store on
        // the shard and a transaction bracket only moves the LSN watermark, so
        // neither belongs to a tenant.
        WalPayload::CheckpointBegin(_)
        | WalPayload::CheckpointEnd(_)
        | WalPayload::TxnBegin(_)
        | WalPayload::TxnCommit(_)
        | WalPayload::TxnAbort(_) => Ok(Home::Shard),
        // Two phase-body kinds carry no tenant row. An `Audit` entry and a
        // `StageCompleted` change-feed notification both reach a sink only to
        // keep the LSN watermark monotonic, and neither names a namespace to
        // route on — so the shard store is where they belong by nature, not by
        // default. (A `StageCompleted` record is normally dropped on its
        // `FLAG_SUBSCRIBE_EVENT` before it ever reaches here; this arm is what
        // makes an unflagged one routable rather than a refusal.)
        WalPayload::PhaseBody(record)
            if matches!(
                record.kind,
                WalRecordKind::Audit | WalRecordKind::StageCompleted
            ) =>
        {
            Ok(Home::Shard)
        }
        // Every other body is a tenant row, and the namespace it was written
        // under is inside the body. This crate does not depend on the row types
        // the body encodes, so the caller reads it.
        WalPayload::PhaseBody(record) => Ok(Home::Body(record)),
    }
}

/// The store this record's rows belong in.
fn resolve_sink(
    sinks: &dyn RecoverySinks,
    lsn: u64,
    payload: &WalPayload,
) -> Result<Arc<dyn MetadataSink>, RecoveryError> {
    let namespace = match home_of(lsn, payload)? {
        Home::Shard => return Ok(sinks.shard_sink()),
        Home::Namespace(namespace) => namespace,
        Home::Body(record) => sinks
            .phase_body_namespace(record)
            .map_err(|source| RecoveryError::Routing { lsn, source })?,
    };
    sinks
        .namespace_sink(namespace)
        .map_err(|source| RecoveryError::Routing { lsn, source })
}

fn apply_to_arena(
    arena: &mut ArenaFile,
    record: &WalRecord,
    payload: &WalPayload,
) -> Result<(), RecoveryError> {
    match payload {
        WalPayload::Encode(p) => write_encoded_slot(arena, record, p),
        WalPayload::Forget(p) => mark_slot_tombstoned(arena, record, p),
        WalPayload::Reclaim(p) => reclaim_slot(arena, record, p),
        WalPayload::Consolidate(p) => write_consolidated_slot(arena, record, p),
        WalPayload::MigrateEmbedding(p) => update_slot_embedding_fingerprint(arena, record, p),
        // Metadata-only or no-op on the arena.
        WalPayload::Link(_)
        | WalPayload::Unlink(_)
        | WalPayload::UpdateKind(_)
        | WalPayload::UpdateSession(_)
        | WalPayload::CheckpointBegin(_)
        | WalPayload::CheckpointEnd(_)
        | WalPayload::TxnBegin(_)
        | WalPayload::TxnCommit(_)
        | WalPayload::TxnAbort(_)
        | WalPayload::RelationLink(_)
        | WalPayload::RelationSupersede(_)
        | WalPayload::RelationTombstone(_)
        // Restore updates the authoritative row in redb. The arena contains
        // no embedding; allocator bookkeeping does not consume tombstones.
        | WalPayload::RestoreMemory(_) => Ok(()),
        // Typed-graph records: the substrate apply-paths ignore these, because
        // typed-graph state is hydrated by its own dedicated sinks.
        WalPayload::PhaseBody(r) => {
            tracing::trace!(
                kind = ?r.kind,
                body_len = r.body.len(),
                lsn = record.lsn.raw(),
                "recovery: skipping opaque-body record (substrate arena unaffected)"
            );
            Ok(())
        }
    }
}

/// Slot METADATA for a replayed ENCODE. No vector: the record's embedding is
/// sealed, and the arena is inside the snapshot set, so a decrypted copy here
/// would put a plaintext payload in every snapshot of every Active space. The
/// embedding's durable home is the sealed by-id row in the metadata store.
fn write_encoded_slot(
    arena: &mut ArenaFile,
    record: &WalRecord,
    p: &EncodePayload,
) -> Result<(), RecoveryError> {
    let lsn = record.lsn.raw();
    let slot_idx = p.memory_id.slot();
    ensure_slot_capacity(arena, slot_idx, lsn)?;

    let slot = arena.slot_mut(slot_idx);
    slot.metadata.slot_version = p.memory_id.version();
    slot.metadata.flags = flags::OCCUPIED;
    slot.metadata.embedding_model_fp_short = p.embedding_model_fp;
    slot.metadata.created_at_unix_nanos = record.timestamp_ns;
    slot.metadata.last_modified_at_unix_nanos = record.timestamp_ns;
    slot.refresh_crc();
    Ok(())
}

fn mark_slot_tombstoned(
    arena: &mut ArenaFile,
    record: &WalRecord,
    p: &ForgetPayload,
) -> Result<(), RecoveryError> {
    let lsn = record.lsn.raw();
    let slot_idx = p.memory_id.slot();
    ensure_slot_capacity(arena, slot_idx, lsn)?;
    let slot = arena.slot_mut(slot_idx);
    slot.set_flag(flags::TOMBSTONED, true);
    slot.metadata.last_modified_at_unix_nanos = record.timestamp_ns;
    // Hard forget sets HARD_FORGOTTEN and nothing more. There is no arena
    // vector left to wipe: no replay path writes one, so the slot's vector
    // bytes are whatever the file was created with. The forgotten embedding
    // lives in the sealed by-id row, which the hard-forget replay in the
    // metadata sink removes.
    if p.mode == ForgetMode::Hard {
        slot.set_flag(flags::HARD_FORGOTTEN, true);
    }
    slot.refresh_crc();
    Ok(())
}

fn reclaim_slot(
    arena: &mut ArenaFile,
    record: &WalRecord,
    p: &ReclaimPayload,
) -> Result<(), RecoveryError> {
    p.validate().map_err(|reason| RecoveryError::SinkError {
        lsn: record.lsn.raw(),
        source: MetadataSinkError::Corruption(reason.into()),
    })?;
    let lsn = record.lsn.raw();
    ensure_slot_capacity(arena, p.slot_id, lsn)?;
    let slot = arena.slot_mut(p.slot_id);
    // A duplicate/older retirement must not clear a later occupant or regress
    // its version, including when replay starts over an existing arena.
    if slot.metadata.slot_version > p.new_version
        || (slot.is_occupied() && slot.metadata.slot_version > p.old_version)
    {
        return Ok(());
    }
    slot.metadata.slot_version = slot.metadata.slot_version.max(p.new_version);
    slot.metadata.flags = 0;
    slot.metadata.last_modified_at_unix_nanos = record.timestamp_ns;
    slot.refresh_crc();
    Ok(())
}

fn write_consolidated_slot(
    arena: &mut ArenaFile,
    record: &WalRecord,
    p: &ConsolidatePayload,
) -> Result<(), RecoveryError> {
    let lsn = record.lsn.raw();
    let slot_idx = p.new_memory_id.slot();
    ensure_slot_capacity(arena, slot_idx, lsn)?;

    // Metadata only. The record's vector stays sealed in redb; there is no
    // embedding region in an arena slot.
    let slot = arena.slot_mut(slot_idx);
    slot.metadata.slot_version = p.new_memory_id.version();
    slot.metadata.flags = flags::OCCUPIED;
    slot.metadata.embedding_model_fp_short = p.embedding_model_fp;
    slot.metadata.created_at_unix_nanos = record.timestamp_ns;
    slot.metadata.last_modified_at_unix_nanos = record.timestamp_ns;
    slot.refresh_crc();
    Ok(())
}

/// A re-embedding changes which model's vector space the slot names, and that
/// fingerprint is metadata. The new vector itself is not copied here, for the
/// same reason an ENCODE's is not.
fn update_slot_embedding_fingerprint(
    arena: &mut ArenaFile,
    record: &WalRecord,
    p: &MigrateEmbeddingPayload,
) -> Result<(), RecoveryError> {
    let lsn = record.lsn.raw();
    let slot_idx = p.memory_id.slot();
    ensure_slot_capacity(arena, slot_idx, lsn)?;
    let slot = arena.slot_mut(slot_idx);
    slot.metadata.embedding_model_fp_short = p.new_fingerprint;
    slot.metadata.last_modified_at_unix_nanos = record.timestamp_ns;
    slot.refresh_crc();
    Ok(())
}

/// Ensure the arena can address `slot_idx`, growing it on demand if not.
///
/// The arena is populated only during recovery (vectors remain sealed in
/// redb during live writes and replay). On the first restart it opens at its
/// small initial capacity and must expand to fit the replayed metadata. Without
/// this a shard that ever wrote more memories than the initial slot count
/// could never recover. Capacity is doubled until `slot_idx` is addressable
/// (amortized: `O(log n)` grows over the run, each an `mremap`), matching the
/// "grows on demand via `ArenaFile::grow_to`" contract the arena was built
/// for.
fn ensure_slot_capacity(
    arena: &mut ArenaFile,
    slot_idx: u64,
    lsn: u64,
) -> Result<(), RecoveryError> {
    let needed = slot_idx.saturating_add(1);
    if needed <= arena.capacity_slots() {
        return Ok(());
    }
    let mut target = arena.capacity_slots().max(1);
    while target < needed {
        target = target.saturating_mul(2);
    }
    arena
        .grow_to(target)
        .map_err(|source| RecoveryError::ArenaGrow {
            idx: slot_idx,
            lsn,
            source,
        })
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

// Tests instantiate `ArenaFile` + `Wal` (full file I/O). Gated out
// under miri.
#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::arena::file::ArenaFile;
    use crate::arena::slot::VECTOR_DIM;
    use crate::wal::kinds::WalRecordKind;
    use crate::wal::payload::{
        EncodePayload, ForgetMode, ForgetPayload, ForgetReason, ReclaimPayload, TxnBeginPayload,
        TxnCommitPayload,
    };
    use crate::wal::record::{Lsn, WalRecord};
    use crate::wal::segment::{WalSegment, WAL_SEGMENT_HEADER_LEN};
    use crate::wal::wal::{Wal, WalConfig};
    use brain_core::{MemoryId, MemoryKind, RequestId, SessionId, SpaceId, TxnId};
    use std::io::{Seek, SeekFrom, Write};
    use std::path::{Path, PathBuf};

    fn uuid(byte: u8) -> [u8; 16] {
        [byte; 16]
    }

    fn aid(byte: u8) -> SpaceId {
        let mut b = [0u8; 16];
        b[15] = byte;
        b.into()
    }

    fn rid(byte: u8) -> RequestId {
        let mut b = [0u8; 16];
        b[15] = byte;
        b.into()
    }

    fn tid(byte: u8) -> TxnId {
        let mut b = [0u8; 16];
        b[15] = byte;
        b.into()
    }

    fn fresh_arena(dir: &tempfile::TempDir, capacity: u64) -> ArenaFile {
        ArenaFile::open(dir.path().join("arena.bin"), uuid(1), capacity).unwrap()
    }

    fn fresh_wal_dir(parent: &tempfile::TempDir) -> PathBuf {
        let p = parent.path().join("wal");
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    /// The tenant every fixture in this module writes under. A real namespace
    /// rather than `SYSTEM`, because routing by namespace is the thing under
    /// test and the system namespace is the one id that would also be present
    /// in a store that held nothing.
    const FIXTURE_NAMESPACE: u32 = 1;

    /// The sinks a replay in this module routes through: one tenant store for
    /// [`FIXTURE_NAMESPACE`] and the shard store.
    ///
    /// Most tests here assert WHAT replay applied rather than where, so
    /// [`Self::applied`] spans every sink. The tests that assert WHERE name
    /// [`Self::tenant`] and [`Self::shard`] separately.
    struct Sinks {
        inner: RoutedInMemorySinks,
        tenant: Arc<InMemoryMetadataSink>,
        unavailable_tenant: bool,
        exact: std::cell::RefCell<Vec<u64>>,
        exact_transactions: std::cell::RefCell<Vec<(u64, usize)>>,
        exact_claims: std::cell::RefCell<Vec<(u64, brain_core::StatementId)>>,
        exact_derivations:
            std::cell::RefCell<Vec<(u64, crate::wal::payload::SpaceDerivationOrigin)>>,
        exact_requests: std::cell::RefCell<Vec<(u64, WalRecordKind, RequestId)>>,
        exact_indexes: std::cell::RefCell<Vec<(u64, WalRecordKind, [u8; 16])>>,
        unresolved: Option<u64>,
    }

    impl Sinks {
        fn new() -> Self {
            let inner = RoutedInMemorySinks::new();
            let tenant = inner.with_namespace(FIXTURE_NAMESPACE);
            Self {
                inner,
                tenant,
                unavailable_tenant: false,
                exact: std::cell::RefCell::new(Vec::new()),
                exact_transactions: std::cell::RefCell::new(Vec::new()),
                exact_claims: std::cell::RefCell::new(Vec::new()),
                exact_derivations: std::cell::RefCell::new(Vec::new()),
                exact_requests: std::cell::RefCell::new(Vec::new()),
                exact_indexes: std::cell::RefCell::new(Vec::new()),
                unresolved: None,
            }
        }

        fn with_unavailable_tenant(self) -> Self {
            Self {
                unavailable_tenant: true,
                ..self
            }
        }

        fn with_durable_lsn(lsn: u64) -> Self {
            let sinks = Self::new();
            sinks.inner.set_durable_lsn(lsn);
            sinks
        }

        /// Every record applied to any sink, keyed by LSN.
        fn applied(&self) -> BTreeMap<u64, WalPayload> {
            self.inner.applied_everywhere()
        }

        /// The store a tenant read of [`FIXTURE_NAMESPACE`] resolves through.
        fn tenant(&self) -> &InMemoryMetadataSink {
            &self.tenant
        }

        /// The shard-level store. Holds the checkpoint rows and the LSN
        /// watermark, and no tenant row.
        fn shard(&self) -> Arc<InMemoryMetadataSink> {
            self.inner.shard()
        }

        /// State the namespace a hand-made phase body was written under.
        ///
        /// The real router decodes the body; this crate does not depend on the
        /// row types a body encodes, so a fixture states the answer instead. A
        /// body nothing states a namespace for is REFUSED rather than defaulted,
        /// which is the behaviour under test, so a test that writes one and
        /// expects it to replay has to register it here.
        fn with_phase_body(&self, body: Vec<u8>, namespace: u32) {
            self.inner.with_phase_body(body, namespace);
        }
    }

    impl RecoverySinks for Sinks {
        fn durable_lsn(&self) -> u64 {
            self.inner.durable_lsn()
        }

        fn apply_space_encode(
            &self,
            lsn: Lsn,
            _record: &crate::wal::payload::SpaceEncodePayload,
        ) -> Result<(), MetadataSinkError> {
            if self.unresolved == Some(lsn.raw()) {
                return Err(MetadataSinkError::ScopeMismatch("unresolved space".into()));
            }
            self.exact.borrow_mut().push(lsn.raw());
            Ok(())
        }

        fn apply_space_transaction(
            &self,
            lsn: Lsn,
            record: &crate::wal::payload::SpaceTransactionPayload,
        ) -> Result<(), MetadataSinkError> {
            if self.unresolved == Some(lsn.raw()) {
                return Err(MetadataSinkError::ScopeMismatch(
                    "unresolved space transaction".into(),
                ));
            }
            self.exact_transactions
                .borrow_mut()
                .push((lsn.raw(), record.operations().len()));
            Ok(())
        }

        fn apply_space_claim(
            &self,
            lsn: Lsn,
            record: &crate::wal::payload::SpaceClaimPayload,
        ) -> Result<(), MetadataSinkError> {
            self.exact_claims
                .borrow_mut()
                .push((lsn.raw(), record.claim().statement_id()));
            Ok(())
        }

        fn apply_space_derivation(
            &self,
            lsn: Lsn,
            record: &crate::wal::payload::SpaceDerivationPayload,
        ) -> Result<(), MetadataSinkError> {
            self.exact_derivations.borrow_mut().extend(
                record
                    .entries()
                    .iter()
                    .map(|entry| (lsn.raw(), entry.origin())),
            );
            Ok(())
        }

        fn apply_space_edit(
            &self,
            lsn: Lsn,
            record: &crate::wal::payload::SpaceEditPayload,
        ) -> Result<(), MetadataSinkError> {
            self.exact_requests.borrow_mut().push((
                lsn.raw(),
                WalRecordKind::SpaceEdit,
                record.request_id(),
            ));
            Ok(())
        }

        fn apply_space_schema(
            &self,
            lsn: Lsn,
            record: &crate::wal::payload::SpaceSchemaPayload,
        ) -> Result<(), MetadataSinkError> {
            self.exact_requests.borrow_mut().push((
                lsn.raw(),
                WalRecordKind::SpaceSchema,
                record.request_id(),
            ));
            Ok(())
        }

        fn apply_space_usage(
            &self,
            lsn: Lsn,
            record: &crate::wal::payload::SpaceUsagePayload,
        ) -> Result<(), MetadataSinkError> {
            self.exact_requests.borrow_mut().push((
                lsn.raw(),
                WalRecordKind::SpaceUsage,
                record.request_id(),
            ));
            Ok(())
        }

        fn apply_space_retire(
            &self,
            lsn: Lsn,
            record: &crate::wal::payload::SpaceRetirePayload,
        ) -> Result<(), MetadataSinkError> {
            self.exact_requests.borrow_mut().push((
                lsn.raw(),
                WalRecordKind::SpaceRetire,
                record.request_id(),
            ));
            Ok(())
        }

        fn apply_space_subject_erase(
            &self,
            lsn: Lsn,
            record: &crate::wal::payload::SpaceSubjectErasePayload,
        ) -> Result<(), MetadataSinkError> {
            self.exact_requests.borrow_mut().push((
                lsn.raw(),
                WalRecordKind::SpaceSubjectErase,
                record.request_id(),
            ));
            Ok(())
        }

        fn apply_space_consolidation(
            &self,
            lsn: Lsn,
            record: &crate::wal::payload::SpaceConsolidationPayload,
        ) -> Result<(), MetadataSinkError> {
            self.exact_requests.borrow_mut().push((
                lsn.raw(),
                WalRecordKind::SpaceConsolidation,
                record.request_id(),
            ));
            Ok(())
        }

        fn apply_space_link(
            &self,
            lsn: Lsn,
            record: &crate::wal::payload::SpaceLinkPayload,
        ) -> Result<(), MetadataSinkError> {
            self.exact_indexes.borrow_mut().push((
                lsn.raw(),
                WalRecordKind::SpaceLink,
                record.batch(),
            ));
            Ok(())
        }

        fn apply_space_entity_vectors(
            &self,
            lsn: Lsn,
            record: &crate::wal::payload::SpaceEntityVectorsPayload,
        ) -> Result<(), MetadataSinkError> {
            self.exact_indexes.borrow_mut().push((
                lsn.raw(),
                WalRecordKind::SpaceEntityVectors,
                record.batch(),
            ));
            Ok(())
        }

        fn namespace_sink(
            &self,
            namespace: NamespaceId,
        ) -> Result<Arc<dyn MetadataSink>, SinkRouteError> {
            if self.unavailable_tenant && namespace.raw() == FIXTURE_NAMESPACE {
                return Err(SinkRouteError::StoreUnavailable {
                    namespace: FIXTURE_NAMESPACE,
                    reason: "fixture store unavailable".into(),
                });
            }
            self.inner.namespace_sink(namespace)
        }

        fn shard_sink(&self) -> Arc<dyn MetadataSink> {
            self.inner.shard_sink()
        }

        fn phase_body_namespace(
            &self,
            record: &PhaseBodyRecord,
        ) -> Result<NamespaceId, SinkRouteError> {
            self.inner.phase_body_namespace(record)
        }
    }

    fn encode_record(slot: u64) -> WalRecord {
        let memory_id = MemoryId::pack(1, slot, 1);
        let p = EncodePayload {
            memory_id,
            request_id: rid(0),
            space_id: aid(0),
            namespace_id: brain_core::NamespaceId::from(FIXTURE_NAMESPACE),
            session_id: SessionId(0),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: [0xAB; 16],
            // Opaque to this crate. The bytes stand in for a seal the encode
            // path made; recovery never looks inside one.
            sealed_text: vec![0xAA; 48],
            text_len: 5,
            sealed_vector: vec![0xBB; VECTOR_DIM * 4 + 16],
            vector_dims: u16::try_from(VECTOR_DIM).expect("VECTOR_DIM fits in u16"),
            edges: vec![],
            request_hash: [0; 32],
            response_payload: vec![],
            deduplicate: false,
            occurred_at_unix_nanos: None,
            created_at_unix_nanos: 1_700_000_000_000_000_000,
            subject: None,
            tier: brain_core::TrustTier::Observed as u8,
            content_hash: None,
        };
        WalRecord::from_typed(
            Lsn(0),
            0,
            1_700_000_000_000_000_000,
            0xCAFE,
            &WalPayload::Encode(p),
        )
    }

    fn exact_encode_record() -> WalRecord {
        let WalPayload::Encode(mut body) = encode_record(9).typed_payload().unwrap() else {
            unreachable!();
        };
        body.space_id = aid(2);
        body.request_hash = [7; 32];
        let identity = crate::SpaceIdentity::new(
            crate::NamespaceUuid::from_bytes(uuid(1)),
            body.space_id,
            uuid::Uuid::from_bytes(uuid(2)),
        )
        .unwrap();
        crate::wal::payload::SpaceEncodePayload::new(identity, rid(8), body)
            .unwrap()
            .wal_record()
    }

    fn exact_transaction_record() -> WalRecord {
        use crate::wal::payload::{SpaceEncodePayload, SpaceTransactionPayload};

        let first_record = exact_encode_record();
        let first = SpaceEncodePayload::decode(&first_record.payload).unwrap();
        let mut second_body = encode_record(10).typed_payload().unwrap();
        let WalPayload::Encode(ref mut body) = second_body else {
            unreachable!();
        };
        body.space_id = aid(2);
        body.request_hash = [9; 32];
        let second = SpaceEncodePayload::new(first.identity(), rid(10), body.clone()).unwrap();
        SpaceTransactionPayload::new(first.identity(), tid(9), vec![first, second])
            .unwrap()
            .wal_record()
    }

    fn exact_claim_record() -> WalRecord {
        let identity = crate::SpaceIdentity::new(
            crate::NamespaceUuid::from_bytes(uuid(1)),
            aid(2),
            uuid::Uuid::from_bytes(uuid(2)),
        )
        .unwrap();
        let claim = crate::wal::payload::SpaceClaim::new(
            brain_core::StatementId::from_bytes(uuid(9)),
            brain_core::StatementKind::Fact,
            [11; 16],
            "ns:predicate".into(),
            brain_core::StatementObject::Value(brain_core::StatementValue::Text("value".into())),
            0.9,
            1,
            1,
            0,
            None,
            None,
            None,
            vec![MemoryId::pack(1, 9, 1)],
            crate::wal::payload::ClaimWriter::new(2, 7, 7, None, None).unwrap(),
        )
        .unwrap();
        crate::wal::payload::SpaceClaimPayload::new(identity, rid(8), [9; 32], 10, claim)
            .unwrap()
            .wal_record()
    }

    fn derivation_origin() -> crate::wal::payload::SpaceDerivationOrigin {
        crate::wal::payload::SpaceDerivationOrigin::Extraction {
            memory_id: MemoryId::pack(FIXTURE_NAMESPACE, 9, 1),
        }
    }

    fn exact_derivation_record() -> WalRecord {
        let identity = crate::SpaceIdentity::new(
            crate::NamespaceUuid::from_bytes(uuid(1)),
            aid(2),
            uuid::Uuid::from_bytes(uuid(2)),
        )
        .unwrap();
        let entry = crate::wal::payload::SpaceDerivationEntry::new(
            derivation_origin(),
            Some([11; 16]),
            vec![0xAA; 32],
        )
        .unwrap();
        crate::wal::payload::SpaceDerivationPayload::new(
            identity,
            brain_core::NamespaceId::from(FIXTURE_NAMESPACE),
            10,
            vec![entry],
        )
        .unwrap()
        .wal_record()
    }

    #[test]
    fn space_derivation_recovery_dispatches_once_to_exact_sink() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        write_via_wal(&wal, vec![exact_derivation_record()]);
        let sinks = Sinks::new();
        let (report, _) = recover(&mut arena, &wal, uuid(1), &sinks).unwrap();
        assert_eq!(
            *sinks.exact_derivations.borrow(),
            [(1, derivation_origin())]
        );
        assert!(sinks.exact_claims.borrow().is_empty());
        assert!(sinks.exact.borrow().is_empty());
        assert!(sinks.applied().is_empty());
        assert_eq!(report.records_replayed, 1);
    }

    #[test]
    fn space_derivation_recovery_default_sink_refuses() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        write_via_wal(&wal, vec![exact_derivation_record()]);
        let sinks = RoutedInMemorySinks::new();
        assert!(matches!(
            recover(&mut arena, &wal, uuid(1), &sinks),
            Err(RecoveryError::SinkError {
                lsn: 1,
                source: MetadataSinkError::ScopeMismatch(_)
            })
        ));
    }

    #[test]
    fn space_derivation_recovery_rejects_identity_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        let mut record = exact_derivation_record();
        record.space_id_lo64 ^= 1;
        write_via_wal(&wal, vec![record]);
        let sinks = Sinks::new();
        assert!(matches!(
            recover(&mut arena, &wal, uuid(1), &sinks),
            Err(RecoveryError::InvalidSpaceDerivationEnvelope { lsn: 1 })
        ));
        assert!(sinks.exact_derivations.borrow().is_empty());
        assert!(sinks.applied().is_empty());
    }

    #[test]
    fn space_derivation_recovery_rejects_flags() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        let mut record = exact_derivation_record();
        record.flags = FLAG_SUBSCRIBE_EVENT;
        write_via_wal(&wal, vec![record]);
        let sinks = Sinks::new();
        assert!(matches!(
            recover(&mut arena, &wal, uuid(1), &sinks),
            Err(RecoveryError::InvalidSpaceDerivationEnvelope { lsn: 1 })
        ));
        assert!(sinks.exact_derivations.borrow().is_empty());
        assert!(sinks.applied().is_empty());
    }

    #[test]
    fn space_derivation_recovery_rejects_legacy_txn_member() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        let begin = WalRecord::from_typed(
            Lsn(1),
            0,
            10,
            0xCAFE,
            &WalPayload::TxnBegin(TxnBeginPayload {
                txn_id: tid(88),
                expected_record_count: 1,
            }),
        );
        let mut derivation = exact_derivation_record();
        derivation.lsn = Lsn(2);
        write_via_segment(&wal, &[begin, derivation]);
        let sinks = Sinks::new();
        assert!(matches!(
            recover(&mut arena, &wal, uuid(1), &sinks),
            Err(RecoveryError::InvalidSpaceDerivationEnvelope { lsn: 2 })
        ));
        assert!(sinks.exact_derivations.borrow().is_empty());
        assert!(sinks.applied().is_empty());
    }

    #[test]
    fn space_derivation_recovery_rejects_undecodable_payload() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        let mut record = exact_derivation_record();
        record.payload = vec![0; 5];
        write_via_wal(&wal, vec![record]);
        let sinks = Sinks::new();
        assert!(matches!(
            recover(&mut arena, &wal, uuid(1), &sinks),
            Err(RecoveryError::SpaceDerivationDecode { lsn: 1, .. })
        ));
        assert!(sinks.exact_derivations.borrow().is_empty());
        assert!(sinks.applied().is_empty());
    }

    const SPACE_REQUEST_KINDS: [WalRecordKind; 6] = [
        WalRecordKind::SpaceEdit,
        WalRecordKind::SpaceSchema,
        WalRecordKind::SpaceUsage,
        WalRecordKind::SpaceConsolidation,
        WalRecordKind::SpaceRetire,
        WalRecordKind::SpaceSubjectErase,
    ];

    /// One space request record of `kind`, request id `rid(request)`.
    fn space_request_record(kind: WalRecordKind, request: u8) -> WalRecord {
        use crate::wal::payload::{
            SpaceConsolidationPayload, SpaceEditPayload, SpaceRetirePayload, SpaceSchemaPayload,
            SpaceSubjectErasePayload, SpaceUsagePayload,
        };
        let identity = crate::SpaceIdentity::new(
            crate::NamespaceUuid::from_bytes(uuid(1)),
            aid(2),
            uuid::Uuid::from_bytes(uuid(2)),
        )
        .unwrap();
        let namespace = brain_core::NamespaceId::from(FIXTURE_NAMESPACE);
        let body = vec![0xBB; 24];
        match kind {
            WalRecordKind::SpaceEdit => {
                SpaceEditPayload::new(identity, namespace, rid(request), 10, body)
                    .unwrap()
                    .wal_record()
            }
            WalRecordKind::SpaceSchema => {
                SpaceSchemaPayload::new(identity, namespace, rid(request), 10, body)
                    .unwrap()
                    .wal_record()
            }
            WalRecordKind::SpaceUsage => {
                SpaceUsagePayload::new(identity, namespace, rid(request), 10, body)
                    .unwrap()
                    .wal_record()
            }
            WalRecordKind::SpaceConsolidation => {
                SpaceConsolidationPayload::new(identity, namespace, rid(request), 10, body)
                    .unwrap()
                    .wal_record()
            }
            WalRecordKind::SpaceRetire => {
                SpaceRetirePayload::new(identity, namespace, rid(request), [0xCC; 32], 10)
                    .unwrap()
                    .wal_record()
            }
            WalRecordKind::SpaceSubjectErase => SpaceSubjectErasePayload::new(
                identity,
                namespace,
                brain_core::SubjectId::from_bytes([0xDD; 16]),
                rid(request),
                10,
                1024,
            )
            .unwrap()
            .wal_record(),
            other => panic!("{other:?} is not a space request kind"),
        }
    }

    fn assert_nothing_applied(sinks: &Sinks) {
        assert!(sinks.exact_indexes.borrow().is_empty());
        assert!(sinks.exact_requests.borrow().is_empty());
        assert!(sinks.exact_derivations.borrow().is_empty());
        assert!(sinks.exact_claims.borrow().is_empty());
        assert!(sinks.exact.borrow().is_empty());
        assert!(sinks.applied().is_empty());
    }

    #[test]
    fn space_request_recovery_dispatches_each_kind_once_to_its_sink() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        write_via_wal(
            &wal,
            vec![
                space_request_record(WalRecordKind::SpaceEdit, 21),
                space_request_record(WalRecordKind::SpaceSchema, 22),
                space_request_record(WalRecordKind::SpaceUsage, 23),
                space_request_record(WalRecordKind::SpaceRetire, 24),
                space_request_record(WalRecordKind::SpaceSubjectErase, 25),
                space_request_record(WalRecordKind::SpaceConsolidation, 26),
            ],
        );
        let sinks = Sinks::new();
        let (report, _) = recover(&mut arena, &wal, uuid(1), &sinks).unwrap();
        assert_eq!(
            *sinks.exact_requests.borrow(),
            [
                (1, WalRecordKind::SpaceEdit, rid(21)),
                (2, WalRecordKind::SpaceSchema, rid(22)),
                (3, WalRecordKind::SpaceUsage, rid(23)),
                (4, WalRecordKind::SpaceRetire, rid(24)),
                (5, WalRecordKind::SpaceSubjectErase, rid(25)),
                (6, WalRecordKind::SpaceConsolidation, rid(26)),
            ]
        );
        assert!(sinks.exact_derivations.borrow().is_empty());
        assert!(sinks.exact_claims.borrow().is_empty());
        assert!(sinks.exact.borrow().is_empty());
        assert!(sinks.applied().is_empty());
        assert_eq!(report.records_replayed, 6);
    }

    #[test]
    fn space_request_recovery_default_sink_refuses() {
        for kind in SPACE_REQUEST_KINDS {
            let dir = tempfile::tempdir().unwrap();
            let wal = fresh_wal_dir(&dir);
            let mut arena = fresh_arena(&dir, 2);
            write_via_wal(&wal, vec![space_request_record(kind, 21)]);
            let sinks = RoutedInMemorySinks::new();
            let result = recover(&mut arena, &wal, uuid(1), &sinks);
            assert!(
                matches!(
                    result,
                    Err(RecoveryError::SinkError {
                        lsn: 1,
                        source: MetadataSinkError::ScopeMismatch(_)
                    })
                ),
                "{kind:?} gave {result:?}"
            );
            assert!(sinks.applied_everywhere().is_empty());
        }
    }

    #[test]
    fn space_request_recovery_rejects_identity_mismatch() {
        for kind in SPACE_REQUEST_KINDS {
            let dir = tempfile::tempdir().unwrap();
            let wal = fresh_wal_dir(&dir);
            let mut arena = fresh_arena(&dir, 2);
            let mut record = space_request_record(kind, 21);
            record.space_id_lo64 ^= 1;
            write_via_wal(&wal, vec![record]);
            let sinks = Sinks::new();
            let result = recover(&mut arena, &wal, uuid(1), &sinks);
            assert!(
                matches!(
                    result,
                    Err(RecoveryError::InvalidSpaceRequestEnvelope { lsn: 1, kind: k })
                        if k == kind.as_u8()
                ),
                "{kind:?} gave {result:?}"
            );
            assert_nothing_applied(&sinks);
        }
    }

    #[test]
    fn space_request_recovery_rejects_flags() {
        for kind in SPACE_REQUEST_KINDS {
            let dir = tempfile::tempdir().unwrap();
            let wal = fresh_wal_dir(&dir);
            let mut arena = fresh_arena(&dir, 2);
            let mut record = space_request_record(kind, 21);
            record.flags = FLAG_SUBSCRIBE_EVENT;
            write_via_wal(&wal, vec![record]);
            let sinks = Sinks::new();
            let result = recover(&mut arena, &wal, uuid(1), &sinks);
            assert!(
                matches!(
                    result,
                    Err(RecoveryError::InvalidSpaceRequestEnvelope { lsn: 1, kind: k })
                        if k == kind.as_u8()
                ),
                "{kind:?} gave {result:?}"
            );
            assert_nothing_applied(&sinks);
        }
    }

    #[test]
    fn space_request_recovery_rejects_legacy_txn_member() {
        for kind in SPACE_REQUEST_KINDS {
            let dir = tempfile::tempdir().unwrap();
            let wal = fresh_wal_dir(&dir);
            let mut arena = fresh_arena(&dir, 2);
            let begin = WalRecord::from_typed(
                Lsn(1),
                0,
                10,
                0xCAFE,
                &WalPayload::TxnBegin(TxnBeginPayload {
                    txn_id: tid(88),
                    expected_record_count: 1,
                }),
            );
            let mut request = space_request_record(kind, 21);
            request.lsn = Lsn(2);
            write_via_segment(&wal, &[begin, request]);
            let sinks = Sinks::new();
            let result = recover(&mut arena, &wal, uuid(1), &sinks);
            assert!(
                matches!(
                    result,
                    Err(RecoveryError::InvalidSpaceRequestEnvelope { lsn: 2, kind: k })
                        if k == kind.as_u8()
                ),
                "{kind:?} gave {result:?}"
            );
            assert_nothing_applied(&sinks);
        }
    }

    #[test]
    fn space_request_recovery_rejects_undecodable_payload() {
        for kind in SPACE_REQUEST_KINDS {
            let dir = tempfile::tempdir().unwrap();
            let wal = fresh_wal_dir(&dir);
            let mut arena = fresh_arena(&dir, 2);
            let mut record = space_request_record(kind, 21);
            record.payload = vec![0; 5];
            write_via_wal(&wal, vec![record]);
            let sinks = Sinks::new();
            let result = recover(&mut arena, &wal, uuid(1), &sinks);
            assert!(
                match kind {
                    WalRecordKind::SpaceRetire => matches!(
                        result,
                        Err(RecoveryError::SpaceRetireDecode {
                            lsn: 1,
                            source: crate::wal::payload::SpaceRetirePayloadError::Truncated,
                        })
                    ),
                    WalRecordKind::SpaceSubjectErase => matches!(
                        result,
                        Err(RecoveryError::SpaceSubjectEraseDecode {
                            lsn: 1,
                            source: crate::wal::payload::SpaceSubjectErasePayloadError::Truncated,
                        })
                    ),
                    _ => matches!(
                        result,
                        Err(RecoveryError::SpaceRequestDecode { lsn: 1, kind: k, .. })
                            if k == kind.as_u8()
                    ),
                },
                "{kind:?} gave {result:?}"
            );
            assert_nothing_applied(&sinks);
        }
    }

    #[test]
    fn space_request_recovery_rejects_another_kinds_payload() {
        // A schema payload framed as an edit: the markers differ, so it never decodes.
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        let mut record = space_request_record(WalRecordKind::SpaceEdit, 21);
        record.payload = space_request_record(WalRecordKind::SpaceSchema, 21).payload;
        write_via_wal(&wal, vec![record]);
        let sinks = Sinks::new();
        assert!(matches!(
            recover(&mut arena, &wal, uuid(1), &sinks),
            Err(RecoveryError::SpaceRequestDecode {
                lsn: 1,
                kind: 0x6B,
                source: crate::wal::payload::SpaceRequestPayloadError::Marker,
            })
        ));
        assert_nothing_applied(&sinks);
    }

    #[test]
    fn space_request_recovery_rejects_a_request_payload_framed_as_a_retirement() {
        // An edit framed as a retirement: the markers differ, so it never retires anything.
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        let mut record = space_request_record(WalRecordKind::SpaceRetire, 21);
        record.payload = space_request_record(WalRecordKind::SpaceEdit, 21).payload;
        write_via_wal(&wal, vec![record]);
        let sinks = Sinks::new();
        assert!(matches!(
            recover(&mut arena, &wal, uuid(1), &sinks),
            Err(RecoveryError::SpaceRetireDecode {
                lsn: 1,
                source: crate::wal::payload::SpaceRetirePayloadError::Marker,
            })
        ));
        assert_nothing_applied(&sinks);
    }

    #[test]
    fn space_request_recovery_rejects_a_retirement_framed_as_a_subject_erasure() {
        // A retirement framed as a subject erasure: the markers differ, so it never erases.
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        let mut record = space_request_record(WalRecordKind::SpaceSubjectErase, 21);
        record.payload = space_request_record(WalRecordKind::SpaceRetire, 21).payload;
        write_via_wal(&wal, vec![record]);
        let sinks = Sinks::new();
        assert!(matches!(
            recover(&mut arena, &wal, uuid(1), &sinks),
            Err(RecoveryError::SpaceSubjectEraseDecode {
                lsn: 1,
                source: crate::wal::payload::SpaceSubjectErasePayloadError::Marker,
            })
        ));
        assert_nothing_applied(&sinks);
    }

    #[test]
    fn space_request_recovery_subject_erasure_at_or_below_durable_lsn_is_not_reapplied() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        write_via_wal(
            &wal,
            vec![
                space_request_record(WalRecordKind::SpaceSubjectErase, 21),
                space_request_record(WalRecordKind::SpaceSubjectErase, 22),
            ],
        );
        let sinks = Sinks::with_durable_lsn(1);
        let (report, _) = recover(&mut arena, &wal, uuid(1), &sinks).unwrap();
        assert_eq!(
            *sinks.exact_requests.borrow(),
            [(2, WalRecordKind::SpaceSubjectErase, rid(22))]
        );
        assert_eq!(report.records_replayed, 1);
        assert_eq!(report.records_skipped, 1);
    }

    #[test]
    fn space_request_recovery_retirement_at_or_below_durable_lsn_is_not_reapplied() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        write_via_wal(
            &wal,
            vec![
                space_request_record(WalRecordKind::SpaceRetire, 21),
                space_request_record(WalRecordKind::SpaceRetire, 22),
            ],
        );
        let sinks = Sinks::with_durable_lsn(1);
        let (report, _) = recover(&mut arena, &wal, uuid(1), &sinks).unwrap();
        assert_eq!(
            *sinks.exact_requests.borrow(),
            [(2, WalRecordKind::SpaceRetire, rid(22))]
        );
        assert_eq!(report.records_replayed, 1);
        assert_eq!(report.records_skipped, 1);
    }

    /// One space index record of `kind`, batch id `uuid(batch)`.
    fn space_index_record(kind: WalRecordKind, batch: u8) -> WalRecord {
        use crate::wal::payload::{SpaceEntityVectorsPayload, SpaceLinkPayload};
        let identity = crate::SpaceIdentity::new(
            crate::NamespaceUuid::from_bytes(uuid(1)),
            aid(2),
            uuid::Uuid::from_bytes(uuid(2)),
        )
        .unwrap();
        let namespace = brain_core::NamespaceId::from(FIXTURE_NAMESPACE);
        let body = vec![0xCC; 24];
        match kind {
            WalRecordKind::SpaceLink => {
                SpaceLinkPayload::new(identity, namespace, uuid(batch), 10, body)
                    .unwrap()
                    .wal_record()
            }
            WalRecordKind::SpaceEntityVectors => {
                SpaceEntityVectorsPayload::new(identity, namespace, uuid(batch), 10, body)
                    .unwrap()
                    .wal_record()
            }
            other => panic!("{other:?} is not a space index kind"),
        }
    }

    fn assert_space_index_dispatched_once(kind: WalRecordKind) {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        let other = match kind {
            WalRecordKind::SpaceLink => WalRecordKind::SpaceEntityVectors,
            _ => WalRecordKind::SpaceLink,
        };
        write_via_wal(
            &wal,
            vec![
                space_index_record(kind, 31),
                space_index_record(other, 32),
                space_index_record(kind, 33),
            ],
        );
        let sinks = Sinks::new();
        let (report, _) = recover(&mut arena, &wal, uuid(1), &sinks).unwrap();
        assert_eq!(
            *sinks.exact_indexes.borrow(),
            [
                (1, kind, uuid(31)),
                (2, other, uuid(32)),
                (3, kind, uuid(33))
            ]
        );
        assert!(sinks.exact_requests.borrow().is_empty());
        assert!(sinks.exact_derivations.borrow().is_empty());
        assert!(sinks.exact_claims.borrow().is_empty());
        assert!(sinks.exact.borrow().is_empty());
        assert!(sinks.applied().is_empty());
        assert_eq!(report.records_replayed, 3);
    }

    fn assert_space_index_default_sink_refuses(kind: WalRecordKind) {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        write_via_wal(&wal, vec![space_index_record(kind, 31)]);
        let sinks = RoutedInMemorySinks::new();
        let result = recover(&mut arena, &wal, uuid(1), &sinks);
        assert!(
            matches!(
                result,
                Err(RecoveryError::SinkError {
                    lsn: 1,
                    source: MetadataSinkError::ScopeMismatch(_)
                })
            ),
            "{kind:?} gave {result:?}"
        );
        assert!(sinks.applied_everywhere().is_empty());
    }

    /// Recovers `records` and asserts an invalid envelope of `kind` at `lsn` with nothing applied.
    fn assert_space_index_envelope_refused(kind: WalRecordKind, lsn: u64, records: &[WalRecord]) {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        write_via_segment(&wal, records);
        let sinks = Sinks::new();
        let result = recover(&mut arena, &wal, uuid(1), &sinks);
        assert!(
            matches!(
                result,
                Err(RecoveryError::InvalidSpaceIndexEnvelope { lsn: l, kind: k })
                    if l == lsn && k == kind.as_u8()
            ),
            "{kind:?} gave {result:?}"
        );
        assert_nothing_applied(&sinks);
    }

    fn assert_space_index_identity_mismatch_refused(kind: WalRecordKind) {
        let mut record = space_index_record(kind, 31);
        record.lsn = Lsn(1);
        record.space_id_lo64 ^= 1;
        assert_space_index_envelope_refused(kind, 1, &[record]);
    }

    fn assert_space_index_flags_refused(kind: WalRecordKind) {
        let mut record = space_index_record(kind, 31);
        record.lsn = Lsn(1);
        record.flags = FLAG_SUBSCRIBE_EVENT;
        assert_space_index_envelope_refused(kind, 1, &[record]);
    }

    fn assert_space_index_legacy_txn_member_refused(kind: WalRecordKind) {
        let begin = WalRecord::from_typed(
            Lsn(1),
            0,
            10,
            0xCAFE,
            &WalPayload::TxnBegin(TxnBeginPayload {
                txn_id: tid(88),
                expected_record_count: 1,
            }),
        );
        let mut record = space_index_record(kind, 31);
        record.lsn = Lsn(2);
        assert_space_index_envelope_refused(kind, 2, &[begin, record]);
    }

    /// The other index kind's payload framed as `kind`: the markers differ, so it never decodes.
    fn assert_space_index_foreign_payload_refused(kind: WalRecordKind) {
        let other = match kind {
            WalRecordKind::SpaceLink => WalRecordKind::SpaceEntityVectors,
            _ => WalRecordKind::SpaceLink,
        };
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        let mut record = space_index_record(kind, 31);
        record.payload = space_index_record(other, 31).payload;
        write_via_wal(&wal, vec![record]);
        let sinks = Sinks::new();
        let result = recover(&mut arena, &wal, uuid(1), &sinks);
        let decoded_as_kind = matches!(
            (&result, kind),
            (
                Err(RecoveryError::SpaceIndexDecode {
                    lsn: 1,
                    source: SpaceIndexPayloadError::Link(
                        crate::wal::payload::SpaceLinkPayloadError::Marker
                    ),
                }),
                WalRecordKind::SpaceLink,
            ) | (
                Err(RecoveryError::SpaceIndexDecode {
                    lsn: 1,
                    source: SpaceIndexPayloadError::EntityVectors(
                        crate::wal::payload::SpaceEntityVectorsPayloadError::Marker,
                    ),
                }),
                WalRecordKind::SpaceEntityVectors,
            )
        );
        assert!(decoded_as_kind, "{kind:?} gave {result:?}");
        assert_nothing_applied(&sinks);
    }

    #[test]
    fn space_link_recovery_dispatches_each_record_once_to_its_sink() {
        assert_space_index_dispatched_once(WalRecordKind::SpaceLink);
    }

    #[test]
    fn space_link_recovery_default_sink_refuses() {
        assert_space_index_default_sink_refuses(WalRecordKind::SpaceLink);
    }

    #[test]
    fn space_link_recovery_rejects_identity_mismatch() {
        assert_space_index_identity_mismatch_refused(WalRecordKind::SpaceLink);
    }

    #[test]
    fn space_link_recovery_rejects_flags() {
        assert_space_index_flags_refused(WalRecordKind::SpaceLink);
    }

    #[test]
    fn space_link_recovery_rejects_legacy_txn_member() {
        assert_space_index_legacy_txn_member_refused(WalRecordKind::SpaceLink);
    }

    #[test]
    fn space_link_recovery_rejects_another_kinds_payload() {
        assert_space_index_foreign_payload_refused(WalRecordKind::SpaceLink);
    }

    #[test]
    fn space_entity_vectors_recovery_dispatches_each_record_once_to_its_sink() {
        assert_space_index_dispatched_once(WalRecordKind::SpaceEntityVectors);
    }

    #[test]
    fn space_entity_vectors_recovery_default_sink_refuses() {
        assert_space_index_default_sink_refuses(WalRecordKind::SpaceEntityVectors);
    }

    #[test]
    fn space_entity_vectors_recovery_rejects_identity_mismatch() {
        assert_space_index_identity_mismatch_refused(WalRecordKind::SpaceEntityVectors);
    }

    #[test]
    fn space_entity_vectors_recovery_rejects_flags() {
        assert_space_index_flags_refused(WalRecordKind::SpaceEntityVectors);
    }

    #[test]
    fn space_entity_vectors_recovery_rejects_legacy_txn_member() {
        assert_space_index_legacy_txn_member_refused(WalRecordKind::SpaceEntityVectors);
    }

    #[test]
    fn space_entity_vectors_recovery_rejects_another_kinds_payload() {
        assert_space_index_foreign_payload_refused(WalRecordKind::SpaceEntityVectors);
    }

    #[test]
    fn space_claim_recovery_dispatches_to_exact_sink() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        write_via_wal(&wal, vec![exact_claim_record()]);
        let sinks = Sinks::new();
        let (report, _) = recover(&mut arena, &wal, uuid(1), &sinks).unwrap();
        assert_eq!(
            *sinks.exact_claims.borrow(),
            [(1, brain_core::StatementId::from_bytes(uuid(9)))]
        );
        assert!(sinks.applied().is_empty());
        assert_eq!(report.records_replayed, 1);
    }

    #[test]
    fn recovery_rejects_space_claim_identity_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        let mut record = exact_claim_record();
        record.space_id_lo64 ^= 1;
        write_via_wal(&wal, vec![record]);
        let sinks = Sinks::new();
        assert!(matches!(
            recover(&mut arena, &wal, uuid(1), &sinks),
            Err(RecoveryError::InvalidSpaceClaimEnvelope { lsn: 1 })
        ));
        assert!(sinks.exact_claims.borrow().is_empty());
        assert!(sinks.applied().is_empty());
    }

    #[test]
    fn recovery_rejects_space_claim_flags() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        let mut record = exact_claim_record();
        record.flags = FLAG_SUBSCRIBE_EVENT;
        write_via_wal(&wal, vec![record]);
        let sinks = Sinks::new();
        assert!(matches!(
            recover(&mut arena, &wal, uuid(1), &sinks),
            Err(RecoveryError::InvalidSpaceClaimEnvelope { lsn: 1 })
        ));
        assert!(sinks.exact_claims.borrow().is_empty());
        assert!(sinks.applied().is_empty());
    }

    #[test]
    fn recovery_rejects_space_claim_inside_legacy_txn() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        let begin = WalRecord::from_typed(
            Lsn(1),
            0,
            10,
            0xCAFE,
            &WalPayload::TxnBegin(TxnBeginPayload {
                txn_id: tid(88),
                expected_record_count: 1,
            }),
        );
        let mut claim = exact_claim_record();
        claim.lsn = Lsn(2);
        write_via_segment(&wal, &[begin, claim]);
        let sinks = Sinks::new();
        assert!(matches!(
            recover(&mut arena, &wal, uuid(1), &sinks),
            Err(RecoveryError::InvalidSpaceClaimEnvelope { lsn: 2 })
        ));
        assert!(sinks.exact_claims.borrow().is_empty());
        assert!(sinks.applied().is_empty());
    }

    #[test]
    fn recovery_rejects_space_claim_undecodable_payload() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        let mut record = exact_claim_record();
        record.payload = vec![0; 5];
        write_via_wal(&wal, vec![record]);
        let sinks = Sinks::new();
        assert!(matches!(
            recover(&mut arena, &wal, uuid(1), &sinks),
            Err(RecoveryError::SpaceClaimDecode { lsn: 1, .. })
        ));
        assert!(sinks.exact_claims.borrow().is_empty());
        assert!(sinks.applied().is_empty());
    }

    #[test]
    fn space_transaction_recovery_dispatches_only_to_exact_sink() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        write_via_wal(&wal, vec![exact_transaction_record()]);
        let sinks = Sinks::new();

        let (report, _) = recover(&mut arena, &wal, uuid(1), &sinks).unwrap();

        assert_eq!(*sinks.exact_transactions.borrow(), [(1, 2)]);
        assert!(sinks.exact.borrow().is_empty());
        assert!(sinks.applied().is_empty());
        assert_eq!(report.records_replayed, 1);
    }

    #[test]
    fn space_transaction_recovery_refuses_bad_envelopes_without_fallback() {
        for bad_record in [
            {
                let mut record = exact_transaction_record();
                record.flags = FLAG_SUBSCRIBE_EVENT;
                record
            },
            {
                let mut record = exact_transaction_record();
                record.space_id_lo64 ^= 1;
                record
            },
        ] {
            let dir = tempfile::tempdir().unwrap();
            let wal = fresh_wal_dir(&dir);
            let mut arena = fresh_arena(&dir, 2);
            write_via_wal(&wal, vec![bad_record]);
            let sinks = Sinks::new();
            assert!(matches!(
                recover(&mut arena, &wal, uuid(1), &sinks),
                Err(RecoveryError::InvalidSpaceTransactionEnvelope { lsn: 1 })
            ));
            assert!(sinks.exact_transactions.borrow().is_empty());
            assert!(sinks.applied().is_empty());
        }
    }

    #[test]
    fn exact_space_recovery_stops_at_the_unresolved_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        write_via_wal(&wal, vec![exact_encode_record(); 3]);
        let refusing = Sinks {
            unresolved: Some(2),
            ..Sinks::new()
        };
        assert!(matches!(
            recover(&mut arena, &wal, uuid(1), &refusing),
            Err(RecoveryError::SinkError { lsn: 2, .. })
        ));
        assert_eq!(*refusing.exact.borrow(), [1]);
        assert_eq!(refusing.durable_lsn(), 0);
        assert_eq!(arena.capacity_slots(), 2);

        let accepting = Sinks::with_durable_lsn(1);
        let (report, _) = recover(&mut arena, &wal, uuid(1), &accepting).unwrap();
        assert_eq!(*accepting.exact.borrow(), [2, 3]);
        assert_eq!(report.next_lsn, 4);
        assert_eq!(report.records_replayed, 2);
        assert_eq!(report.records_skipped, 1);
        assert!(accepting.applied().is_empty());
    }

    #[test]
    fn exact_space_recovery_refuses_a_flagged_or_malformed_record() {
        for flagged in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let wal = fresh_wal_dir(&dir);
            let mut arena = fresh_arena(&dir, 2);
            let mut record = exact_encode_record();
            if flagged {
                record.flags = FLAG_SUBSCRIBE_EVENT;
            } else {
                record.payload.clear();
            }
            write_via_wal(&wal, vec![record, exact_encode_record()]);
            let sinks = Sinks::new();
            let failure = recover(&mut arena, &wal, uuid(1), &sinks).unwrap_err();
            assert!(matches!(
                failure,
                RecoveryError::InvalidSpaceEncodeEnvelope { lsn: 1 }
                    | RecoveryError::SpaceEncodeDecode { lsn: 1, .. }
            ));
            assert!(sinks.exact.borrow().is_empty());
        }
    }

    #[test]
    fn exact_space_recovery_rejects_a_checkpoint_claiming_future_records() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        write_via_wal(
            &wal,
            vec![
                exact_encode_record(),
                checkpoint_end_record(7, 3),
                exact_encode_record(),
            ],
        );
        let sinks = Sinks::new();
        assert!(matches!(
            recover(&mut arena, &wal, uuid(1), &sinks),
            Err(RecoveryError::InvalidCheckpointPrefix {
                lsn: 2,
                durable_lsn: 3
            })
        ));
        assert_eq!(*sinks.exact.borrow(), [1]);
        assert_eq!(sinks.durable_lsn(), 0);
    }

    #[test]
    fn exact_space_recovery_refuses_a_missing_wal_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let wal = fresh_wal_dir(&dir);
        let mut arena = fresh_arena(&dir, 2);
        let sinks = Sinks::with_durable_lsn(1);
        assert!(matches!(
            recover(&mut arena, &wal, uuid(1), &sinks),
            Err(RecoveryError::MissingWalAfterCheckpoint { durable_lsn: 1 })
        ));
        let mut record = exact_encode_record();
        record.lsn = Lsn(3);
        write_segment(&wal, 0, 3, &[record]);
        assert!(matches!(
            recover(&mut arena, &wal, uuid(1), &sinks),
            Err(RecoveryError::MissingReplayPrefix {
                expected: 2,
                found: 3
            })
        ));
        assert!(sinks.exact.borrow().is_empty());
    }

    fn forget_record(slot: u64, version: u32) -> WalRecord {
        let memory_id = MemoryId::pack(1, slot, version);
        let p = ForgetPayload {
            memory_id,
            request_id: rid(0),
            space_id: brain_core::SpaceId::default(),
            namespace_id: brain_core::NamespaceId::from(FIXTURE_NAMESPACE),
            mode: ForgetMode::Soft,
            reason: ForgetReason::ClientRequest,
        };
        WalRecord::from_typed(
            Lsn(0),
            0,
            1_700_000_000_000_000_001,
            0xCAFE,
            &WalPayload::Forget(p),
        )
    }

    fn hard_forget_record(slot: u64, version: u32) -> WalRecord {
        let memory_id = MemoryId::pack(1, slot, version);
        let p = ForgetPayload {
            memory_id,
            request_id: rid(0),
            space_id: brain_core::SpaceId::default(),
            namespace_id: brain_core::NamespaceId::from(FIXTURE_NAMESPACE),
            mode: ForgetMode::Hard,
            reason: ForgetReason::ClientRequest,
        };
        WalRecord::from_typed(
            Lsn(0),
            0,
            1_700_000_000_000_000_001,
            0xCAFE,
            &WalPayload::Forget(p),
        )
    }

    /// An ENCODE record naming an arbitrary namespace, in both of the places a
    /// record states one: the payload's own field and the namespace packed into
    /// the memory id.
    fn encode_record_in_namespace(slot: u64, namespace: u32) -> WalRecord {
        let WalPayload::Encode(mut p) = encode_record(slot).typed_payload().unwrap() else {
            panic!("encode_record builds an Encode payload");
        };
        p.namespace_id = brain_core::NamespaceId::from(namespace);
        p.memory_id = MemoryId::pack(namespace, p.memory_id.slot(), p.memory_id.version());
        WalRecord::from_typed(
            Lsn(0),
            0,
            1_700_000_000_000_000_000,
            0xCAFE,
            &WalPayload::Encode(p),
        )
    }

    /// A CHECKPOINT_END record promising `durable_lsn`.
    fn checkpoint_end_record(checkpoint_id: u64, durable_lsn: u64) -> WalRecord {
        use crate::wal::payload::CheckpointEndPayload;
        WalRecord::from_typed(
            Lsn(0),
            0,
            1_700_000_000_000_000_004,
            0,
            &WalPayload::CheckpointEnd(CheckpointEndPayload {
                checkpoint_id,
                durable_lsn,
                arena_capacity: 16,
            }),
        )
    }

    fn reclaim_record(slot: u64, old_v: u32, new_v: u32) -> WalRecord {
        let p = ReclaimPayload {
            slot_id: slot,
            old_version: old_v,
            new_version: new_v,
            memory_id: brain_core::MemoryId::pack(1, slot, old_v),
            at_unix_nanos: 1_700_000_000_000_000_002,
        };
        WalRecord::from_typed(
            Lsn(0),
            0,
            1_700_000_000_000_000_002,
            0xCAFE,
            &WalPayload::Reclaim(p),
        )
    }

    /// Write records via the full `Wal` (LSN allocation + group commit).
    /// Hosts the async ops on a per-call Glommio executor.
    fn write_via_wal(wal_dir: &Path, records: Vec<WalRecord>) {
        let wal_dir = wal_dir.to_owned();
        crate::wal::segment::glommio_run(move || async move {
            let wal = Wal::create(&wal_dir, uuid(1)).await.unwrap();
            for r in records {
                wal.append(r).await.unwrap();
            }
            wal.shutdown().await.unwrap();
        });
    }

    /// Bypass `Wal` and write records directly into segment 0. Used for
    /// hand-crafted WALs (TXN markers, malformed payloads).
    fn write_via_segment(wal_dir: &Path, records: &[WalRecord]) {
        write_segment(wal_dir, 0, 1, records);
    }

    fn write_segment(wal_dir: &Path, segment_seq: u64, starting_lsn: u64, records: &[WalRecord]) {
        std::fs::create_dir_all(wal_dir).unwrap();
        let seg_path = wal_dir.join(format!("{segment_seq:010}.wal"));
        let records: Vec<WalRecord> = records.to_vec();
        crate::wal::segment::glommio_run(move || async move {
            let mut seg = WalSegment::create_new(&seg_path, segment_seq, starting_lsn, uuid(1))
                .await
                .unwrap();
            for r in &records {
                seg.append_record(r).unwrap();
            }
            seg.flush().await.unwrap();
            seg.close().await.unwrap();
        });
    }

    fn zero_record_bytes(path: &Path, offset: u64, length: usize) {
        let mut file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        file.seek(SeekFrom::Start(offset)).unwrap();
        file.write_all(&vec![0; length]).unwrap();
        file.sync_all().unwrap();
    }

    // ----- Empty cases --------------------------------------------------

    #[test]
    fn empty_wal_recovery_is_noop() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        // Empty WAL dir → WalReader will see 0 segments.
        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        let (report, _alloc) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        assert_eq!(report.records_replayed, 0);
        assert_eq!(report.records_skipped, 0);
        assert_eq!(report.records_discarded, 0);
        assert_eq!(report.next_lsn, 1);
        assert!(sink.applied().is_empty());
    }

    #[test]
    fn all_records_below_durable_lsn_are_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        let mut records = Vec::new();
        for slot in 0..10 {
            let mut r = encode_record(slot);
            r.lsn = Lsn(slot + 1);
            records.push(r);
        }
        write_via_wal(&wal_dir, records);

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::with_durable_lsn(10);
        let (report, _alloc) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        assert_eq!(report.records_replayed, 0);
        assert_eq!(report.records_skipped, 10);
        assert_eq!(report.next_lsn, 11);
        assert!(sink.applied().is_empty());
        let ahead = Sinks::with_durable_lsn(11);
        assert!(matches!(
            recover(&mut arena, &wal_dir, uuid(1), &ahead),
            Err(RecoveryError::MissingReplayTail {
                found: 10,
                durable_lsn: 11
            })
        ));
    }

    /// Clean-shutdown guard: after a graceful close (no torn tail), the
    /// recovered tail offset MUST equal the on-disk size of the active
    /// segment so `open_existing` truncates nothing — otherwise it would
    /// chop acknowledged, committed records and lose data on restart. This
    /// is the deterministic unit-level counterpart to the server's
    /// `acknowledged_writes_survive_graceful_shutdown_and_restart`.
    #[test]
    fn clean_shutdown_tail_offset_equals_file_size_no_truncation() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        let records: Vec<_> = (0..12).map(encode_record).collect();
        write_via_wal(&wal_dir, records);

        let seg_path = wal_dir.join("0000000000.wal");
        let file_size = std::fs::metadata(&seg_path).unwrap().len();

        let mut arena = fresh_arena(&dir, 32);
        let sink = Sinks::new();
        let (report, _alloc) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();

        assert_eq!(report.records_replayed, 12);
        let tail = report.tail.unwrap();
        assert_eq!(tail.segment_seq, 0);
        assert_eq!(
            tail.offset, file_size,
            "clean shutdown must recover a tail at end-of-file; a shorter \
             offset would truncate committed records on reopen"
        );
        assert!(tail.offset > WAL_SEGMENT_HEADER_LEN as u64);

        // And reopening with that offset performs no truncation: the file
        // keeps every byte and all records still read back.
        let wal_dir2 = wal_dir.clone();
        let next_lsn = report.next_lsn;
        let offset = tail;
        crate::wal::segment::glommio_run(move || async move {
            let wal =
                Wal::open_existing(&wal_dir2, uuid(1), next_lsn, offset, WalConfig::default())
                    .await
                    .unwrap();
            wal.shutdown().await.unwrap();
        });
        assert_eq!(
            std::fs::metadata(&seg_path).unwrap().len(),
            file_size,
            "open_existing must not shrink a cleanly-closed segment"
        );
        let reader = WalReader::open(&wal_dir, uuid(1)).unwrap();
        let lsns: Vec<u64> = reader.map(|r| r.unwrap().lsn.raw()).collect();
        assert_eq!(lsns, (1..=12).collect::<Vec<_>>());
    }

    // ----- End-to-end (phase doc done-when) -----------------------------

    #[test]
    fn replay_after_write_matches_writer_state() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        let records: Vec<_> = (0..20).map(encode_record).collect();
        write_via_wal(&wal_dir, records);

        let mut arena = fresh_arena(&dir, 64);
        let sink = Sinks::new();
        let (report, alloc) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        assert_eq!(report.records_replayed, 20);
        assert_eq!(report.records_skipped, 0);
        assert_eq!(report.next_lsn, 21);
        assert_eq!(sink.applied().len(), 20);

        // Every targeted slot is OCCUPIED with version 1; allocator's
        // next_fresh advances past the last slot we wrote (slot 19).
        for slot in 0..20u64 {
            let s = arena.slot(slot);
            assert!(s.is_occupied(), "slot {slot} should be occupied");
            assert_eq!(s.metadata.slot_version, 1);
            assert!(s.is_valid());
        }
        assert!(alloc.next_fresh() >= 20);
    }

    /// A hard FORGET stamps the slot and has no plaintext to wipe.
    ///
    /// The ENCODE record it follows carries a SEALED embedding, and recovery
    /// never copies one into the mapping, so there is no forgotten plaintext
    /// in the arena for a crash to resurrect. What the flags still have to
    /// say is that the memory is gone.
    #[test]
    fn hard_forget_stamps_the_slot_and_the_arena_holds_no_vector() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        write_via_wal(&wal_dir, vec![encode_record(0), hard_forget_record(0, 1)]);

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();

        let s = arena.slot(0);
        assert!(s.is_tombstoned(), "hard forget tombstones the slot");
        assert!(s.is_hard_forgotten(), "HARD_FORGOTTEN flag must be set");
        assert_eq!(core::mem::size_of_val(s), 64, "slot holds metadata only");
        assert!(s.is_valid(), "CRC must be refreshed after the flag write");
    }

    /// A soft FORGET keeps the ROW recoverable during grace; the arena never
    /// held the vector that recovery would have been keeping.
    #[test]
    fn soft_forget_leaves_the_slot_recoverable_and_still_holds_no_vector() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        write_via_wal(&wal_dir, vec![encode_record(0), forget_record(0, 1)]);

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();

        let s = arena.slot(0);
        assert!(s.is_tombstoned());
        assert!(
            !s.is_hard_forgotten(),
            "soft forget must not set HARD_FORGOTTEN"
        );
        assert_eq!(core::mem::size_of_val(s), 64, "slot holds metadata only");
    }

    #[test]
    fn recovery_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        let records: Vec<_> = (0..10).map(encode_record).collect();
        write_via_wal(&wal_dir, records);

        // First pass.
        let mut arena = fresh_arena(&dir, 32);
        let sink = Sinks::new();
        let (report1, alloc1) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        let applied1: Vec<u64> = sink.applied().keys().copied().collect();
        let next_fresh1 = alloc1.next_fresh();
        drop(arena);

        // Second pass on a fresh arena + sink.
        let mut arena = fresh_arena(&dir, 32);
        let sink = Sinks::new();
        let (report2, alloc2) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        let applied2: Vec<u64> = sink.applied().keys().copied().collect();
        let next_fresh2 = alloc2.next_fresh();

        assert_eq!(report1, report2);
        assert_eq!(applied1, applied2);
        assert_eq!(next_fresh1, next_fresh2);
    }

    // ----- Torn tail ----------------------------------------------------

    #[test]
    fn torn_tail_is_tolerated() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        let records: Vec<_> = (0..10).map(encode_record).collect();
        write_via_wal(&wal_dir, records);

        // Truncate the file mid-record-10.
        let seg_path = wal_dir.join("0000000000.wal");
        let current_size = std::fs::metadata(&seg_path).unwrap().len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&seg_path)
            .unwrap()
            .set_len(current_size - 30)
            .unwrap();

        let mut arena = fresh_arena(&dir, 32);
        let sink = Sinks::new();
        let (report, _alloc) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        // Last record was torn; 9 surviving records were applied.
        assert_eq!(report.records_replayed, 9);
        assert_eq!(report.next_lsn, 10);
        assert_eq!(sink.applied().len(), 9);
    }

    // ----- Arena application -------------------------------------------

    /// A replayed ENCODE writes slot METADATA and no payload.
    ///
    /// The allocator rebuild and the slot-version check read exactly what is
    /// asserted here. The embedding is not among it: the record's is sealed,
    /// and the arena sits inside the snapshot set.
    #[test]
    fn encode_writes_slot_metadata_and_no_vector() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        write_via_wal(&wal_dir, vec![encode_record(7)]);

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        let s = arena.slot(7);
        assert!(s.is_valid());
        assert!(s.is_occupied());
        assert_eq!(s.metadata.slot_version, 1);
        assert_eq!(s.metadata.embedding_model_fp_short, [0xAB; 16]);
        assert_eq!(core::mem::size_of_val(s), 64, "slot holds metadata only");
    }

    /// The sealed bytes a record carries do not reach the arena in ANY form.
    ///
    /// A slot is only metadata. Check its bytes against the fixture's sealed
    /// payload marker so replay cannot hide a payload in its metadata fields.
    #[test]
    fn a_replayed_slot_holds_none_of_the_records_sealed_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        write_via_wal(&wal_dir, vec![encode_record(2)]);

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();

        let s = arena.slot(2);
        let as_bytes = bytemuck::bytes_of(s);
        assert_eq!(as_bytes.len(), 64);
        assert!(
            !as_bytes.windows(16).any(|bytes| bytes == [0xBB; 16]),
            "the fixture's sealed payload must not appear in the metadata slot",
        );
    }

    #[test]
    fn forget_sets_tombstoned_bit() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        write_via_wal(&wal_dir, vec![encode_record(3), forget_record(3, 1)]);

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        let s = arena.slot(3);
        // "active but tombstoned" — both bits set.
        assert!(s.is_occupied(), "OCCUPIED stays set through soft FORGET");
        assert!(s.is_tombstoned());
        assert!(s.is_valid());
    }

    #[test]
    fn reclaim_bumps_version_and_clears_flags() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        write_via_wal(
            &wal_dir,
            vec![
                encode_record(5),
                forget_record(5, 1),
                reclaim_record(5, 1, 2),
            ],
        );

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        let s = arena.slot(5);
        assert!(!s.is_occupied());
        assert!(!s.is_tombstoned());
        assert_eq!(s.metadata.slot_version, 2);
        assert!(s.is_valid());
    }

    #[test]
    fn replayed_reclaim_preserves_a_newer_occupant_and_never_lowers_its_version() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = fresh_arena(&dir, 16);
        let slot = arena.slot_mut(5);
        slot.metadata.slot_version = 9;
        slot.metadata.flags = flags::OCCUPIED;
        slot.refresh_crc();
        let record = reclaim_record(5, 1, 2);
        let payload = ReclaimPayload {
            slot_id: 5,
            old_version: 1,
            new_version: 2,
            memory_id: MemoryId::pack(1, 5, 1),
            at_unix_nanos: 1_700_000_000_000_000_002,
        };
        reclaim_slot(&mut arena, &record, &payload).unwrap();
        assert!(arena.slot(5).is_occupied());
        assert_eq!(arena.slot(5).metadata.slot_version, 9);
        assert!(arena.slot(5).is_valid());
    }

    #[test]
    fn malformed_reclaim_is_rejected_before_changing_the_arena() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = fresh_arena(&dir, 16);
        let record = reclaim_record(5, 1, 2);
        let mut payload = ReclaimPayload {
            slot_id: 5,
            old_version: 1,
            new_version: 2,
            memory_id: MemoryId::pack(1, 6, 1),
            at_unix_nanos: 1_700_000_000_000_000_002,
        };
        assert!(reclaim_slot(&mut arena, &record, &payload).is_err());
        payload.memory_id = MemoryId::pack(1, 5, 1);
        payload.new_version = 1;
        assert!(reclaim_slot(&mut arena, &record, &payload).is_err());
        payload.new_version = 2;
        payload.at_unix_nanos = 0;
        assert!(reclaim_slot(&mut arena, &record, &payload).is_err());
        assert_eq!(arena.slot(5).metadata.slot_version, 0);
        assert!(!arena.slot(5).is_occupied());
    }

    // ----- TXN ----------------------------------------------------------

    #[test]
    fn complete_transaction_applies_all_records() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        let txn = tid(42);
        let begin = WalRecord::from_typed(
            Lsn(1),
            0,
            1_700_000_000_000_000_000,
            0xCAFE,
            &WalPayload::TxnBegin(TxnBeginPayload {
                txn_id: txn,
                expected_record_count: 3,
            }),
        );
        let mut r1 = encode_record(1);
        r1.lsn = Lsn(2);
        let mut r2 = encode_record(2);
        r2.lsn = Lsn(3);
        let mut r3 = encode_record(3);
        r3.lsn = Lsn(4);
        let commit = WalRecord::from_typed(
            Lsn(5),
            0,
            1_700_000_000_000_000_000,
            0xCAFE,
            &WalPayload::TxnCommit(TxnCommitPayload { txn_id: txn }),
        );
        write_via_segment(&wal_dir, &[begin, r1, r2, r3, commit]);

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        let (report, _alloc) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        // All 5 records (begin, r1, r2, r3, commit) are "replayed".
        assert_eq!(report.records_replayed, 5);
        assert_eq!(report.records_discarded, 0);
        // The 3 encode records' slots are occupied.
        for slot in 1..=3u64 {
            assert!(
                arena.slot(slot).is_occupied(),
                "slot {slot} should be occupied"
            );
        }
    }

    #[test]
    fn partial_transaction_at_eol_is_discarded() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        let txn = tid(43);
        let begin = WalRecord::from_typed(
            Lsn(1),
            0,
            1_700_000_000_000_000_000,
            0xCAFE,
            &WalPayload::TxnBegin(TxnBeginPayload {
                txn_id: txn,
                expected_record_count: 3,
            }),
        );
        let mut r1 = encode_record(1);
        r1.lsn = Lsn(2);
        let mut r2 = encode_record(2);
        r2.lsn = Lsn(3);
        // No commit/abort.
        write_via_segment(&wal_dir, &[begin, r1, r2]);

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        let (report, _alloc) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        assert_eq!(report.records_replayed, 0);
        assert_eq!(report.records_discarded, 3);
        // The encode records inside the (uncommitted) txn were NOT applied.
        assert!(!arena.slot(1).is_occupied());
        assert!(!arena.slot(2).is_occupied());
        assert!(sink.applied().is_empty());
    }

    // ----- Error paths --------------------------------------------------

    #[test]
    fn out_of_range_slot_grows_arena_to_fit() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        // Encode with slot=9999 against a 16-slot arena. The arena is
        // recovery-only, so this is the first time it's populated; recovery
        // must grow it to fit rather than refuse (a shard that ever wrote
        // more than the initial slot count would otherwise be unrecoverable).
        let mut rec = encode_record(0);
        let WalPayload::Encode(mut payload) = rec.typed_payload().unwrap() else {
            unreachable!()
        };
        payload.memory_id = MemoryId::pack(1, 9999, 1);
        rec = WalRecord::from_typed(
            Lsn(1),
            0,
            rec.timestamp_ns,
            rec.space_id_lo64,
            &WalPayload::Encode(payload),
        );
        write_via_segment(&wal_dir, &[rec]);

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        let (report, _alloc) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();

        assert_eq!(report.records_replayed, 1);
        // Grew by doubling from 16 until slot 9999 (needs capacity ≥ 10000)
        // was addressable: 16 → … → 16384.
        assert!(
            arena.capacity_slots() >= 10000,
            "arena should have grown to fit slot 9999, got {}",
            arena.capacity_slots()
        );
        assert_eq!(arena.capacity_slots(), 16384);
        // The replayed slot is live with the right version.
        let slot = arena.slot(9999);
        assert_eq!(slot.metadata.flags & flags::OCCUPIED, flags::OCCUPIED);
        assert_eq!(slot.metadata.slot_version, 1);
    }

    // ----- typed-graph -----------------------------------------------

    /// Build a opaque-body record with an arbitrary opaque body. Used
    /// by `recovery_skips_graph_records` to interleave typed-graph
    /// frames between substrate ones.
    fn graph_record(kind: WalRecordKind, body: Vec<u8>) -> WalRecord {
        use crate::wal::payload::PhaseBodyRecord;
        WalRecord::from_typed(
            Lsn(0),
            0,
            1_700_000_000_000_000_002,
            0xBEEF,
            &WalPayload::PhaseBody(PhaseBodyRecord::new(
                kind,
                brain_core::SpaceId::default(),
                body,
            )),
        )
    }

    #[test]
    fn recovery_replays_graph_records_without_touching_arena() {
        // A WAL containing substrate + typed-graph + substrate records.
        // Recovery treats the typed-graph frame as a no-op for the
        // substrate apply-paths (arena + substrate sink) but still
        // advances the LSN counter — `records_replayed` includes it.
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        let records = vec![
            encode_record(0),
            graph_record(WalRecordKind::EntityCreate, vec![0xDE, 0xAD, 0xBE, 0xEF]),
            encode_record(1),
            graph_record(WalRecordKind::SchemaUpdate, vec![]),
            graph_record(WalRecordKind::Audit, vec![1, 2, 3, 4, 5]),
            encode_record(2),
        ];
        write_via_wal(&wal_dir, records);

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        // The two tenant bodies name their namespace; the `Audit` body does not
        // and does not need to, because an audit entry carries no tenant row and
        // routes to the shard store by nature.
        sink.with_phase_body(vec![0xDE, 0xAD, 0xBE, 0xEF], FIXTURE_NAMESPACE);
        sink.with_phase_body(Vec::new(), FIXTURE_NAMESPACE);
        let (report, _alloc) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();

        // All 6 records counted as replayed (typed-graph no-ops still
        // advance the LSN watermark).
        assert_eq!(report.records_replayed, 6);
        assert_eq!(report.records_skipped, 0);
        assert_eq!(report.records_discarded, 0);

        // Substrate slots 0/1/2 are populated by the Encode records.
        for slot in 0..3u64 {
            let s = arena.slot(slot);
            assert!(s.is_occupied(), "slot {slot} should be occupied");
            assert_eq!(s.metadata.slot_version, 1);
        }

        // The typed-graph frames passed through the sink (so checkpoint
        // logic sees them) but as opaque payloads.
        let applied = sink.applied();
        let graph_count = applied
            .values()
            .filter(|p| matches!(p, WalPayload::PhaseBody(_)))
            .count();
        assert_eq!(graph_count, 3);
    }

    /// Build a flagged `StageCompleted` notification record the way
    /// `OpsContext::publish_notification` does: opaque-body kind,
    /// `FLAG_SUBSCRIBE_EVENT` set, arbitrary CBOR-shaped body (recovery
    /// never decodes it — the flag alone routes it to skip).
    fn stage_completed_record(body: Vec<u8>) -> WalRecord {
        use crate::wal::payload::PhaseBodyRecord;
        let mut rec = WalRecord::from_typed(
            Lsn(0),
            0,
            1_700_000_000_000_000_003,
            0xF00D,
            &WalPayload::PhaseBody(PhaseBodyRecord::new(
                WalRecordKind::StageCompleted,
                brain_core::SpaceId::default(),
                body,
            )),
        );
        rec.flags = FLAG_SUBSCRIBE_EVENT;
        rec
    }

    #[test]
    fn recovery_skips_flagged_stage_completed_records() {
        // Unlike typed-graph kinds, `StageCompleted` has no separate
        // durable write record at all — the flagged notification record
        // IS the only WAL trace of the event. Recovery must still skip
        // it (it's not state to hydrate into any table): this is the
        // crash-recovery guard mirroring the typed-graph
        // `FLAG_SUBSCRIBE_EVENT` skip precedent
        // (`brain-metadata/tests/recovery_integration.rs`), scoped to
        // this crate's own `InMemoryMetadataSink` harness.
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        // A body that would fail to rkyv-decode as any substrate row —
        // proves recovery never attempts to interpret it, just skips on
        // the flag.
        let cbor_like_body = b"\xa1istage_kindA".to_vec();
        let records = vec![
            encode_record(0),
            stage_completed_record(cbor_like_body),
            encode_record(1),
        ];
        write_via_wal(&wal_dir, records);

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        let (report, _alloc) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();

        assert_eq!(
            report.records_replayed, 2,
            "only the two substrate Encode records replay"
        );
        assert_eq!(
            report.records_skipped, 1,
            "the flagged StageCompleted notification record is skipped, not applied"
        );
        assert_eq!(report.records_discarded, 0);

        // Substrate slots 0/1 populated normally; the flagged record
        // never reached the sink.
        for slot in 0..2u64 {
            let s = arena.slot(slot);
            assert!(s.is_occupied(), "slot {slot} should be occupied");
        }
        let applied = sink.applied();
        assert_eq!(applied.len(), 2, "sink sees only the two Encode records");
        assert!(
            applied.values().all(|p| matches!(p, WalPayload::Encode(_))),
            "no StageCompleted payload reached the sink"
        );
    }

    // ----- Multi-cycle crash consistency (reopen truncates the tail) ----
    //
    // The single-cycle torn-tail / dangling-txn tests above prove one
    // recovery pass. These prove the *reopen boundary*: after recovery
    // computes a tail offset, `Wal::open_existing` must physically truncate
    // the active segment to it so records appended after the reopen land on
    // clean bytes and survive a *second* recovery — with no LSN reuse and no
    // redb/arena divergence.

    fn begin_record(lsn: u64, txn: TxnId, expected: u32) -> WalRecord {
        let mut r = WalRecord::from_typed(
            Lsn(lsn),
            0,
            1_700_000_000_000_000_000,
            0xCAFE,
            &WalPayload::TxnBegin(TxnBeginPayload {
                txn_id: txn,
                expected_record_count: expected,
            }),
        );
        r.lsn = Lsn(lsn);
        r
    }

    #[test]
    fn torn_tail_reopen_truncates_then_second_recovery_keeps_new_records() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);

        // Cycle 1: write 10 records (LSN 1..=10, slots 0..=9) durably.
        let records: Vec<_> = (0..10).map(encode_record).collect();
        write_via_wal(&wal_dir, records);

        // Crash A: tear the tail (partial record 10 / slot 9).
        let seg_path = wal_dir.join("0000000000.wal");
        let torn_size = std::fs::metadata(&seg_path).unwrap().len() - 30;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&seg_path)
            .unwrap()
            .set_len(torn_size)
            .unwrap();

        // Recover #1: 9 good, torn record dropped.
        let mut arena = fresh_arena(&dir, 64);
        let sink = Sinks::new();
        let (report1, _a) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        assert_eq!(report1.records_replayed, 9);
        assert_eq!(report1.next_lsn, 10);
        let tail1 = report1.tail.unwrap();
        assert_eq!(tail1.segment_seq, 0);
        // Tail sits strictly before the torn bytes.
        assert!(tail1.offset < torn_size);
        assert!(tail1.offset >= WAL_SEGMENT_HEADER_LEN as u64);

        // Reopen: open_existing truncates to the recovered tail, then we
        // append 5 NEW records (LSN 10..=14, slots 10..=14) and shut down
        // cleanly.
        let wal_dir2 = wal_dir.clone();
        let next_lsn1 = report1.next_lsn;
        let offset1 = tail1;
        crate::wal::segment::glommio_run(move || async move {
            let wal =
                Wal::open_existing(&wal_dir2, uuid(1), next_lsn1, offset1, WalConfig::default())
                    .await
                    .unwrap();
            for slot in 10..15u64 {
                let lsn = wal.append(encode_record(slot)).await.unwrap();
                assert!(lsn.raw() >= 10, "new appends must not reuse LSNs <10");
            }
            wal.shutdown().await.unwrap();
        });

        // The truncation must have overwritten the torn region, not grown
        // past it: file no longer contains the old torn bytes as garbage.
        // Recover #2 on a fresh arena.
        let mut arena2 = fresh_arena(&dir, 64);
        let sink2 = Sinks::new();
        let (report2, _a2) = recover(&mut arena2, &wal_dir, uuid(1), &sink2).unwrap();

        // BUG 1 regression: all 14 records (9 original + 5 post-reopen)
        // replay. The old code buried the torn bytes and a second recovery
        // stopped at record 9, silently dropping the 5 new records.
        assert_eq!(report2.records_replayed, 14, "post-reopen records lost");
        assert_eq!(report2.next_lsn, 15);

        // No divergence: slots 0..=8 and 10..=14 occupied; the torn slot 9
        // never came back.
        for slot in 0..9u64 {
            assert!(arena2.slot(slot).is_occupied(), "slot {slot} lost");
        }
        assert!(!arena2.slot(9).is_occupied(), "torn slot 9 resurrected");
        for slot in 10..15u64 {
            assert!(arena2.slot(slot).is_occupied(), "new slot {slot} lost");
        }

        // No LSN reuse: contiguous 1..=14 on disk.
        let reader = WalReader::open(&wal_dir, uuid(1)).unwrap();
        let lsns: Vec<u64> = reader.map(|r| r.unwrap().lsn.raw()).collect();
        assert_eq!(lsns, (1..=14).collect::<Vec<_>>());
    }

    #[test]
    fn dangling_txn_reopen_truncates_then_committed_records_survive() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        let txn = tid(77);

        // Cycle 1: one committed encode (LSN 1, slot 0), then a dangling
        // TxnBegin (LSN 2) + 2 members (LSN 3,4) with NO commit — the
        // classic "multi-phase write fsynced, crash before commit" case.
        let mut e0 = encode_record(0);
        e0.lsn = Lsn(1);
        let begin = begin_record(2, txn, 2);
        let mut m1 = encode_record(1);
        m1.lsn = Lsn(3);
        let mut m2 = encode_record(2);
        m2.lsn = Lsn(4);
        write_via_segment(&wal_dir, &[e0, begin, m1, m2]);

        // Recover #1: LSN 1 applied; the dangling txn (begin + 2 members)
        // discarded; tail lands after LSN 1, before the begin.
        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        let (report1, _a) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        assert_eq!(report1.records_replayed, 1);
        assert_eq!(report1.records_discarded, 3);
        assert_eq!(report1.next_lsn, 2, "resume before the dangling begin");
        assert!(arena.slot(0).is_occupied());
        assert!(!arena.slot(1).is_occupied());
        assert!(!arena.slot(2).is_occupied());

        // Reopen: truncate away the dangling prefix, append 2 real
        // committed encodes (LSN 2,3 / slots 1,2), shut down.
        let wal_dir2 = wal_dir.clone();
        let next_lsn1 = report1.next_lsn;
        let offset1 = report1.tail.unwrap();
        crate::wal::segment::glommio_run(move || async move {
            let wal =
                Wal::open_existing(&wal_dir2, uuid(1), next_lsn1, offset1, WalConfig::default())
                    .await
                    .unwrap();
            let l1 = wal.append(encode_record(1)).await.unwrap();
            let l2 = wal.append(encode_record(2)).await.unwrap();
            assert_eq!(
                (l1.raw(), l2.raw()),
                (2, 3),
                "LSNs of dangling txn reused cleanly"
            );
            wal.shutdown().await.unwrap();
        });

        // Recover #2: LSN 1,2,3 → slots 0,1,2. The dangling txn's records
        // are gone (BUG 2 regression: the old code would have buffered the
        // post-reopen committed records into the still-open txn and
        // discarded them at EOL).
        let mut arena2 = fresh_arena(&dir, 16);
        let sink2 = Sinks::new();
        let (report2, _a2) = recover(&mut arena2, &wal_dir, uuid(1), &sink2).unwrap();
        assert_eq!(report2.records_replayed, 3, "committed records lost");
        assert_eq!(report2.records_discarded, 0, "no dangling txn remains");
        assert_eq!(report2.next_lsn, 4);
        for slot in 0..3u64 {
            assert!(arena2.slot(slot).is_occupied(), "slot {slot} lost");
        }
        let reader = WalReader::open(&wal_dir, uuid(1)).unwrap();
        let lsns: Vec<u64> = reader.map(|r| r.unwrap().lsn.raw()).collect();
        assert_eq!(lsns, vec![1, 2, 3]);
    }

    #[test]
    fn hole_in_active_segment_boots_and_reports_the_discard() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        let mut records: Vec<_> = (0..6).map(encode_record).collect();
        for (index, record) in records.iter_mut().enumerate() {
            record.lsn = Lsn((index + 1) as u64);
        }
        let rb = records[0].encoded_len();
        write_via_segment(&wal_dir, &records);
        let segment_path = wal_dir.join("0000000000.wal");
        let hole_offset = WAL_SEGMENT_HEADER_LEN as u64 + 3 * rb as u64;
        zero_record_bytes(&segment_path, hole_offset, rb);

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        let (report, _alloc) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        assert_eq!(report.records_replayed, 3);
        assert_eq!(report.next_lsn, 4);
        assert_eq!(
            report.tail,
            Some(WalTail {
                segment_seq: 0,
                offset: hole_offset,
            })
        );
        let discard = report.hole_discard.unwrap();
        assert_eq!(discard.segment_seq, 0);
        assert_eq!(discard.hole_offset, hole_offset);
        assert_eq!(discard.first_discarded_lsn, 4);
        assert_eq!(discard.last_recognizable_lsn, Some(6));
        assert_eq!(discard.recognizable_record_count, 2);
        assert_eq!(
            discard.discarded_bytes,
            std::fs::metadata(&segment_path).unwrap().len() - hole_offset
        );

        let tail = report.tail.unwrap();
        let wal_dir2 = wal_dir.clone();
        crate::wal::segment::glommio_run(move || async move {
            let wal = Wal::open_existing(
                &wal_dir2,
                uuid(1),
                report.next_lsn,
                tail,
                WalConfig::default(),
            )
            .await
            .unwrap();
            assert_eq!(wal.append(encode_record(3)).await.unwrap(), Lsn(4));
            assert_eq!(wal.append(encode_record(4)).await.unwrap(), Lsn(5));
            wal.shutdown().await.unwrap();
        });

        let mut arena2 = fresh_arena(&dir, 16);
        let sink2 = Sinks::new();
        let (report2, _alloc2) = recover(&mut arena2, &wal_dir, uuid(1), &sink2).unwrap();
        assert_eq!(report2.records_replayed, 5);
        let reader = WalReader::open(&wal_dir, uuid(1)).unwrap();
        let lsns: Vec<_> = reader.map(|record| record.unwrap().lsn.raw()).collect();
        assert_eq!(lsns, (1..=5).collect::<Vec<_>>());
    }

    #[test]
    fn hole_in_rolled_over_segment_refuses_to_discard_acked_writes() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        let mut first: Vec<_> = (0..3).map(encode_record).collect();
        let mut second: Vec<_> = (3..6).map(encode_record).collect();
        for (index, record) in first.iter_mut().enumerate() {
            record.lsn = Lsn((index + 1) as u64);
        }
        for (index, record) in second.iter_mut().enumerate() {
            record.lsn = Lsn((index + 4) as u64);
        }
        let rb = first[0].encoded_len();
        write_segment(&wal_dir, 0, 1, &first);
        write_segment(&wal_dir, 1, 4, &second);
        zero_record_bytes(
            &wal_dir.join("0000000000.wal"),
            WAL_SEGMENT_HEADER_LEN as u64 + rb as u64,
            rb,
        );

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        match recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap_err() {
            RecoveryError::AcknowledgedDataBehindHole { segment_seq, .. } => {
                assert_eq!(segment_seq, 0, "the damaged segment is the rolled-over one");
            }
            other => panic!("expected AcknowledgedDataBehindHole, got {other:?}"),
        }
        // Segment 1 records are acknowledged, but its fdatasync says nothing
        // about segment 0, so the zeros sit under acknowledged data and
        // cutting there would drop writes a client was promised.
    }

    #[test]
    fn hole_below_durable_lsn_in_active_segment_refuses_to_discard() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        let mut records: Vec<_> = (0..6).map(encode_record).collect();
        for (index, record) in records.iter_mut().enumerate() {
            record.lsn = Lsn((index + 1) as u64);
        }
        let rb = records[0].encoded_len();
        write_via_segment(&wal_dir, &records);
        let segment_path = wal_dir.join("0000000000.wal");
        let hole_offset = WAL_SEGMENT_HEADER_LEN as u64 + 3 * rb as u64;
        zero_record_bytes(&segment_path, hole_offset, rb);

        // Records past the hole are at or below the LSN the metadata store
        // already durably applied, so the zeros sit under acknowledged data
        // rather than a torn final batch and the active segment is unsafe to cut.
        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::with_durable_lsn(6);
        match recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap_err() {
            RecoveryError::AcknowledgedDataBehindHole {
                first_survivor_lsn, ..
            } => {
                assert_eq!(first_survivor_lsn, Some(5));
            }
            other => panic!("expected AcknowledgedDataBehindHole, got {other:?}"),
        }
    }

    #[test]
    fn dangling_txn_straddling_rollover_reopens_and_boots() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        let txn = tid(99);
        let mut first_record = encode_record(0);
        first_record.lsn = Lsn(1);
        let begin = begin_record(2, txn, 2);
        let mut member3 = encode_record(1);
        member3.lsn = Lsn(3);
        let mut member4 = encode_record(2);
        member4.lsn = Lsn(4);
        write_segment(&wal_dir, 0, 1, &[first_record.clone(), begin, member3]);
        write_segment(&wal_dir, 1, 4, &[member4]);

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        let (report1, _alloc1) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        assert_eq!(report1.records_replayed, 1);
        assert_eq!(report1.records_discarded, 3);
        assert_eq!(report1.next_lsn, 2);
        let tail = report1.tail.unwrap();
        assert_eq!(tail.segment_seq, 0);
        assert_eq!(
            tail.offset,
            WAL_SEGMENT_HEADER_LEN as u64 + first_record.encoded_len() as u64
        );

        let wal_dir2 = wal_dir.clone();
        let next_lsn = report1.next_lsn;
        crate::wal::segment::glommio_run(move || async move {
            let wal = Wal::open_existing(&wal_dir2, uuid(1), next_lsn, tail, WalConfig::default())
                .await
                .unwrap();
            assert!(!wal_dir2.join("0000000001.wal").exists());
            assert_eq!(wal.append(encode_record(1)).await.unwrap(), Lsn(2));
            assert_eq!(wal.append(encode_record(2)).await.unwrap(), Lsn(3));
            wal.shutdown().await.unwrap();
        });

        let mut arena2 = fresh_arena(&dir, 16);
        let sink2 = Sinks::new();
        let (report2, _alloc2) = recover(&mut arena2, &wal_dir, uuid(1), &sink2).unwrap();
        assert_eq!(report2.records_replayed, 3);
        assert_eq!(report2.records_discarded, 0);
        assert_eq!(report2.next_lsn, 4);
        // Without removing the stale segment, boot resumes below LSNs still
        // physically present and refuses to start at the boundary.
        let reader = WalReader::open(&wal_dir, uuid(1)).unwrap();
        let lsns: Vec<_> = reader.map(|record| record.unwrap().lsn.raw()).collect();
        assert_eq!(lsns, vec![1, 2, 3]);
    }

    #[test]
    fn dangling_txn_buffer_is_bounded_by_expected_count() {
        // A TxnBegin declaring 2 members followed by a flood of members and
        // no commit must halt with TxnBufferOverflow rather than buffering
        // every record to EOL (OOM protection).
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        let txn = tid(88);

        let mut records = vec![begin_record(1, txn, 2)];
        // 6 members, no commit. The bound trips at member #3.
        for i in 0..6u64 {
            let mut m = encode_record(i);
            m.lsn = Lsn(2 + i);
            records.push(m);
        }
        write_via_segment(&wal_dir, &records);

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        let err = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap_err();
        match err {
            RecoveryError::TxnBufferOverflow {
                buffered, expected, ..
            } => {
                assert_eq!(expected, 2);
                // begin (1) + expected members (2) buffered; the next
                // member overflows.
                assert_eq!(buffered, 3);
            }
            other => panic!("expected TxnBufferOverflow, got {other:?}"),
        }
    }

    // ----- Routing: the store a replayed record lands in ------------------

    /// A replayed record lands in the store a tenant read consults.
    ///
    /// This is the property, and it is asserted as a separation: the record's
    /// own namespace sink holds it, and the shard sink does not. Asserting only
    /// the first would pass just as well against a driver that wrote to both,
    /// and a row in the shard store is the defect — present in a file no tenant
    /// read resolves through, indistinguishable from a namespace with no rows.
    #[test]
    fn a_replayed_record_lands_in_the_store_a_tenant_read_consults() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        write_via_wal(&wal_dir, vec![encode_record(0), forget_record(0, 1)]);

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        let (report, _alloc) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        assert_eq!(report.records_replayed, 2);

        let tenant = sink.tenant().applied();
        assert_eq!(
            tenant.len(),
            2,
            "both records belong to the fixture namespace and both are applied to \
             its own store",
        );
        assert!(tenant.values().any(|p| matches!(p, WalPayload::Encode(_))));
        assert!(tenant.values().any(|p| matches!(p, WalPayload::Forget(_))));

        assert!(
            sink.shard().applied().is_empty(),
            "the shard store gains no tenant row; a row there would be present in a file \
             no tenant read resolves through, and an absent row in the right store looks \
             exactly the same",
        );
    }

    /// A checkpoint is shard-level and stays there.
    ///
    /// The other half of the separation above: routing must not push
    /// shard-level state into a tenant's store, where a boot would have to know
    /// which namespaces exist before it could read the durable point that tells
    /// it where to start.
    #[test]
    fn a_checkpoint_record_lands_in_the_shard_store_not_a_tenants() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        write_via_wal(
            &wal_dir,
            vec![encode_record(0), checkpoint_end_record(7, 1)],
        );

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();

        let shard = sink.shard().applied();
        assert_eq!(shard.len(), 1, "the shard store sees the checkpoint alone");
        assert!(matches!(
            shard.values().next().unwrap(),
            WalPayload::CheckpointEnd(_)
        ));
        assert_eq!(
            MetadataSink::durable_lsn(sink.shard().as_ref()),
            1,
            "the durable point every store is covered by advances on the shard sink",
        );

        let tenant = sink.tenant().applied();
        assert_eq!(tenant.len(), 1, "the tenant store sees its encode alone");
        assert!(matches!(
            tenant.values().next().unwrap(),
            WalPayload::Encode(_)
        ));
    }

    /// A record naming an unknown namespace is refused, not defaulted.
    ///
    /// A refused destination leaves existing slots, capacity and both
    /// stores as they were before replay.
    #[test]
    fn a_record_naming_an_unknown_namespace_is_refused_not_defaulted() {
        const INITIAL_CAPACITY: u64 = 16;
        let cases = [
            (0, 404, Sinks::new(), SinkRouteError::UnknownNamespace(404)),
            (
                INITIAL_CAPACITY,
                FIXTURE_NAMESPACE,
                Sinks::new().with_unavailable_tenant(),
                SinkRouteError::StoreUnavailable {
                    namespace: FIXTURE_NAMESPACE,
                    reason: "fixture store unavailable".into(),
                },
            ),
        ];
        for (slot, namespace, sinks, expected) in cases {
            let dir = tempfile::tempdir().unwrap();
            let wal_dir = fresh_wal_dir(&dir);
            write_via_wal(&wal_dir, vec![encode_record_in_namespace(slot, namespace)]);

            let mut arena = fresh_arena(&dir, INITIAL_CAPACITY);
            let arena_path = dir.path().join("arena.bin");
            let original = std::fs::read(&arena_path).unwrap();
            match recover(&mut arena, &wal_dir, uuid(1), &sinks).unwrap_err() {
                RecoveryError::Routing { lsn, source } => {
                    assert_eq!(lsn, 1);
                    assert_eq!(source, expected);
                }
                other => panic!("expected a routing refusal, got {other:?}"),
            }
            assert_eq!(arena.capacity_slots(), INITIAL_CAPACITY);
            assert_eq!(std::fs::read(arena_path).unwrap(), original);
            assert!(sinks.shard().applied().is_empty());
            assert!(sinks.tenant().applied().is_empty());
        }
    }

    /// A record naming another tenant's row routes by its ISSUER and replays.
    ///
    /// The payload field and the id's namespace differ on purpose here: this is
    /// the shape of a cross-tenant mutation. Replay must route it to the store
    /// of the tenant that issued it and let the apply path refuse it against
    /// the row's own scope — the refusal the write path already made. Aborting
    /// the boot instead would take a shard down over a record the log is
    /// required to contain.
    #[test]
    fn a_record_naming_another_tenants_row_routes_by_its_issuer() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        let WalPayload::Encode(mut p) = encode_record(0).typed_payload().unwrap() else {
            panic!("encode_record builds an Encode payload");
        };
        // The id names a row in namespace 9; the field still names the issuing
        // fixture namespace.
        p.memory_id = MemoryId::pack(9, p.memory_id.slot(), p.memory_id.version());
        let record = WalRecord::from_typed(
            Lsn(0),
            0,
            1_700_000_000_000_000_000,
            0xCAFE,
            &WalPayload::Encode(p),
        );
        write_via_wal(&wal_dir, vec![record]);

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        let (report, _alloc) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        assert_eq!(report.records_replayed, 1, "the boot completes");
        assert_eq!(
            sink.tenant().applied().len(),
            1,
            "the record went to the ISSUING tenant's store, not to the store the id names",
        );
        assert!(
            sink.shard().applied().is_empty(),
            "and not to the shard store",
        );
    }

    /// Recovery completes when one record's payload cannot open.
    ///
    /// A payload under a destroyed key is copied, not skipped, and a class the
    /// replay cannot re-seal is left out with a warning. Neither is an abort:
    /// one erased subject must not make a shard unbootable. Here the sink
    /// reports that it could not open one record's payload the way the real
    /// store reports a missing key — as a per-record outcome — and the driver
    /// keeps going and still reports the later records as replayed.
    #[test]
    fn recovery_completes_when_one_records_payload_cannot_open() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(&dir);
        write_via_wal(
            &wal_dir,
            vec![encode_record(0), encode_record(1), encode_record(2)],
        );

        let mut arena = fresh_arena(&dir, 16);
        let sink = Sinks::new();
        // The middle record's payload is the one that will not open.
        sink.tenant().refuse_payload_at_lsn(2);

        let (report, _alloc) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        assert_eq!(
            report.records_replayed, 3,
            "the boot completes: a payload that will not open is one record's \
             outcome, not the shard's",
        );

        let applied = sink.tenant().applied();
        assert_eq!(
            applied.keys().copied().collect::<Vec<_>>(),
            vec![1, 3],
            "the rows either side are rebuilt and the unopenable one is left out, \
             named rather than counted as absent",
        );
        assert_eq!(
            sink.tenant().refused_payloads(),
            vec![2],
            "and the record that could not open is reported, so an operator has the \
             LSN rather than a silent gap",
        );
    }
}
