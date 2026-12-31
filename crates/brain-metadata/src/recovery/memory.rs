//! Recovery apply paths for memory-row WAL payloads.
//!
//! Covers:
//! - [`EncodePayload`] — insert memory + text + idempotency + fingerprint + edges
//! - Grouped [`ForgetPayload`] — tombstone (clear ACTIVE + stamp tombstoned_at),
//!   drop timeline + dedup fingerprint; hard mode also sets HARD_FORGOTTEN
//!   and purges text + artifacts and removes the vector pointer
//! - Grouped [`RestorePayload`] — reactivate a soft-forgotten memory
//!
//! Standalone replay paths own their write transactions and advance the LSN
//! before committing. Grouped lifecycle members use the group transaction,
//! which commits state changes, receipts and history together.
//!
//! ENCODE copies sealed text and opens its WAL embedding to append a sealed frame.
//! Each vector produces one frame and a pointer committed with its memory row.
//! Destroyed subject or space keys skip the vector and pointer; the replayed row
//! then has no vector. The artifact bundle also requires a live key and is skipped
//! when that key is gone. Existing sealed frame bytes remain until compaction.
//!
//! ## The tenant wall on a replayed mutation
//!
//! A FORGET or a RESTORE names a memory by a global id, and the record
//! carries the `(namespace, space)` scope the write ran under. Replay
//! retires or re-activates only a memory that same scope owns: a record
//! naming another tenant's row leaves it exactly as its owner left it, and
//! one naming no row writes nothing. Both are refusals the write path had
//! already made, so replay reproducing them is a skip — one warning, and
//! the boot completes.

use crate::space_history::{
    append_history, HistoryChange, HistoryEvent, HistoryLinkKey, HistoryLinkState,
    HistoryStoreError,
};
use crate::StatementWriteTransaction;
use brain_core::nodes::SourceContext;
use brain_protocol::envelope::response::EncodeStageRecord;
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::payload::{EncodePayload, ForgetMode, ForgetPayload, RestorePayload};
use redb::ReadableTable;
use std::collections::HashMap;
#[cfg(target_os = "linux")]
use std::collections::HashSet;

#[cfg(target_os = "linux")]
use crate::cascade::{CascadeHistory, ForgetGrace};
use crate::space_derivation::remove_memory_write_identity;
#[cfg(target_os = "linux")]
use crate::space_derivation::{admit_memory_write, apply_schema_page};
#[cfg(target_os = "linux")]
use crate::space_session_index::refile_session_memory;
use crate::space_settlement::erase_memory_from_journal;
#[cfg(target_os = "linux")]
use crate::space_txn_receipt::{
    admin_receipt_already_applied, insert_space_admin_receipt, read_space_txn_receipt_for_repair,
    space_txn_receipt_eviction_floor,
};
pub use crate::space_txn_receipt::{
    read_space_admin_receipt, SpaceAdminOperation, SpaceAdminReceiptLookup, SpaceAdminResponse,
};
#[cfg(target_os = "linux")]
use {
    crate::{
        apply_space_derivation_requeue, apply_space_forget_cascade, insert_space_encode_receipt,
        insert_space_txn_receipt, read_space_encode_receipt, revert_space_forget,
        space_derivation::track_lexical_change, DerivationRequeueOutcome, LexicalIndexing,
        LexicalSubject, PendingLexicalChange, PublishedSpaceRecords, SpaceEncodeReceipt,
        SpaceEncodeReceiptInsert, SpaceForgetTransition, SpacePlacement, SpaceTxnReceipt,
        SpaceTxnReceiptInsert, WriteKey,
    },
    brain_core::{MemoryId, NamespaceId, SessionId, SpaceId},
    brain_storage::{
        wal::payload::{
            DerivationRequeueSelector, ForgetReason, SpaceEncodePayload, SpaceTransactionOperation,
            SpaceTransactionOperationPayload, SpaceTransactionPayload,
        },
        wal::Lsn,
        PinnedSpaceGeneration,
    },
};

use crate::db::MetadataDb;
use crate::memory_kind_byte::memory_kind_to_u8;
use crate::space_stats::{record_transition, StatsBudget, StatsImage};
#[cfg(target_os = "linux")]
use crate::statement::evidence::SourceEvidence;
use crate::tables::edge::{self, zero_disambiguator, EDGES_REVERSE_TABLE, EDGES_TABLE};
#[cfg(target_os = "linux")]
use crate::tables::entity_class::GenerationTermSources;
use crate::tables::entity_mention::{SubjectDataKeys, SubjectId};
use crate::tables::fingerprint::{
    dedup_mac, ensure_dedup_mac, fingerprint_key, DedupMac, FingerprintEntry, FINGERPRINTS_TABLE,
};
use crate::tables::idempotency::{response_kind, IdempotencyEntry, IDEMPOTENCY_TABLE};
use crate::tables::lexical_postings;
use crate::tables::memory::{
    flags, memory_scope_index_put, set_timeline_posting, space_timeline_key, MemoryMetadata,
    MemoryVersion, SaidAtKey, MEMORIES_BY_SCOPE_TABLE, MEMORIES_BY_SPACE_TIMELINE_TABLE,
    MEMORIES_TABLE,
};
use crate::tables::memory_artifacts::{ArtifactSection, ArtifactSectionData};
use crate::tables::memory_payload::{
    decode_scoped_wal_payload, encode_sealed_payload, keying_before_the_row, open_source_context,
    remove_artifacts, seal_source_context, ArtifactReader, MemoryKeying, MemoryPayload,
    MemoryPayloadClass, MemoryPayloadError,
};
#[cfg(target_os = "linux")]
use crate::tables::memory_source::{purge_memory_source, MEMORY_SOURCE_TABLE};
use crate::tables::scope::RowScope;
use crate::tables::slot_version::SLOT_VERSIONS_TABLE;
use crate::tables::text::TEXTS_TABLE;
use crate::tables::vector_pointer::memory_vector_pointer_remove;
use crate::SpaceMemoryState;

use super::{edge_payload_to_data, names_another_tenants_row, transient, MemoryReplay};

#[cfg(target_os = "linux")]
impl PublishedSpaceRecords {
    /// Verify the durable redb result of the WAL transactions in a pending
    /// repair range, in LSN order, against the state saved at the range's
    /// ceiling. `effects` is the fold of exactly these transactions.
    ///
    /// `keys_for` supplies the scoped payload key a transaction's surviving
    /// ENCODE is read under.
    pub fn verify_space_range<I, F>(
        &self,
        db: &MetadataDb,
        namespace: NamespaceId,
        effects: &SpaceTransactionEffects,
        transactions: I,
        keys_for: F,
    ) -> Result<(), SpaceRangeRefusal>
    where
        I: IntoIterator<Item = (Lsn, Result<SpaceTransactionPayload, MetadataSinkError>)>,
        F: FnMut(
            &SpaceTransactionPayload,
        ) -> Result<Option<Box<dyn SubjectDataKeys>>, MetadataSinkError>,
    {
        let identity = self.identity();
        let last = effects.last_lsn.unwrap_or(Lsn::ZERO);
        if effects.identity != identity
            || effects.namespace != namespace
            || db.path() != self.generation().records_path()
        {
            return Err(SpaceRangeRefusal::new(
                last,
                MetadataSinkError::ScopeMismatch(
                    "transaction proof does not match the pinned space generation".into(),
                ),
            ));
        }
        let read = db
            .read_txn()
            .map_err(|error| SpaceRangeRefusal::new(last, transient(error)))?;
        verify_space_range_state(
            &read,
            Some(self.generation()),
            effects,
            transactions,
            keys_for,
        )
    }
}

/// A pending repair range that its saved state does not satisfy, and the
/// LSN at which the proof failed.
#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct SpaceRangeRefusal {
    lsn: Lsn,
    source: MetadataSinkError,
}

#[cfg(target_os = "linux")]
impl SpaceRangeRefusal {
    fn new(lsn: Lsn, source: MetadataSinkError) -> Self {
        Self { lsn, source }
    }

    #[must_use]
    pub fn lsn(&self) -> Lsn {
        self.lsn
    }

    #[must_use]
    pub fn into_source(self) -> MetadataSinkError {
        self.source
    }
}

/// The committed redb state a pending repair checks one WAL group against,
/// and the exact generation, owner and keys that group was written under.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
struct TransactionProof<'a> {
    read: &'a redb::ReadTransaction,
    generation: Option<&'a PinnedSpaceGeneration>,
    identity: brain_storage::SpaceIdentity,
    namespace: NamespaceId,
    lsn: Lsn,
    receipt_floor: Option<Lsn>,
    keys: Option<&'a dyn SubjectDataKeys>,
}

/// What the rest of the repair range did to an ENCODE's memory.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
enum EncodeFate {
    Live,
    Forgotten,
    Erased,
}

#[cfg(target_os = "linux")]
impl EncodeFate {
    fn of(forget_state: Option<&(u64, Option<u64>)>) -> Self {
        match forget_state {
            None => Self::Live,
            Some((_, None)) => Self::Forgotten,
            Some((_, Some(_))) => Self::Erased,
        }
    }

    fn forgotten(self) -> bool {
        !matches!(self, Self::Live)
    }

    fn erased(self) -> bool {
        matches!(self, Self::Erased)
    }
}

#[cfg(target_os = "linux")]
#[cfg(test)]
fn verify_space_transaction_state(
    read: &redb::ReadTransaction,
    generation: Option<&PinnedSpaceGeneration>,
    identity: brain_storage::SpaceIdentity,
    namespace: NamespaceId,
    lsn: Lsn,
    transaction: &SpaceTransactionPayload,
    keys: Option<Box<dyn SubjectDataKeys>>,
) -> Result<(), MetadataSinkError> {
    let effects = project_space_transaction(lsn, transaction, identity, namespace)?;
    let mut keys = Some(keys);
    verify_space_range_state(
        read,
        generation,
        &effects,
        [(
            lsn,
            Ok(SpaceTransactionPayload::decode(&transaction.encode_to_bytes()).unwrap()),
        )],
        |_| Ok(keys.take().flatten()),
    )
    .map_err(SpaceRangeRefusal::into_source)
}

/// Verifies receipts and per-ENCODE rows transaction by transaction, then the
/// edges, forgets and fingerprints once, against the state at the ceiling.
#[cfg(target_os = "linux")]
fn verify_space_range_state<I, F>(
    read: &redb::ReadTransaction,
    generation: Option<&PinnedSpaceGeneration>,
    effects: &SpaceTransactionEffects,
    transactions: I,
    mut keys_for: F,
) -> Result<(), SpaceRangeRefusal>
where
    I: IntoIterator<Item = (Lsn, Result<SpaceTransactionPayload, MetadataSinkError>)>,
    F: FnMut(
        &SpaceTransactionPayload,
    ) -> Result<Option<Box<dyn SubjectDataKeys>>, MetadataSinkError>,
{
    let identity = effects.identity;
    let namespace = effects.namespace;
    let receipt_floor = space_txn_receipt_eviction_floor(read).map_err(|error| {
        SpaceRangeRefusal::new(
            effects.last_lsn.unwrap_or(Lsn::ZERO),
            MetadataSinkError::Corruption(error.to_string()),
        )
    })?;
    let mut fingerprints = FingerprintLedger::default();
    let mut last = Lsn::ZERO;
    for (lsn, transaction) in transactions {
        last = lsn;
        let refuse = |source| SpaceRangeRefusal::new(lsn, source);
        let transaction = transaction.map_err(refuse)?;
        let keys = keys_for(&transaction).map_err(refuse)?;
        let keys = keys.as_deref();
        verify_range_transaction(
            TransactionProof {
                read,
                generation,
                identity,
                namespace,
                lsn,
                receipt_floor,
                keys,
            },
            &transaction,
            effects,
            &mut fingerprints,
        )
        .map_err(refuse)?;
    }
    let refuse = |source| SpaceRangeRefusal::new(last, source);
    fingerprints.verify(read).map_err(refuse)?;
    verify_transaction_edges(read, &effects.edges).map_err(refuse)?;
    verify_transaction_forgets(
        read,
        namespace,
        identity,
        &effects.forgotten,
        &effects.forget_idempotency,
        &effects.surviving_encode_payloads,
    )
    .map_err(refuse)?;
    verify_session_listed_forgets(read, namespace, identity, &effects.session_listed)
        .map_err(refuse)?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn verify_range_transaction(
    proof: TransactionProof<'_>,
    transaction: &SpaceTransactionPayload,
    effects: &SpaceTransactionEffects,
    fingerprints: &mut FingerprintLedger,
) -> Result<(), MetadataSinkError> {
    let TransactionProof {
        read,
        generation,
        identity,
        namespace,
        lsn,
        receipt_floor,
        keys,
    } = proof;
    if transaction.identity() != identity || transaction.local_namespace() != namespace {
        return Err(MetadataSinkError::ScopeMismatch(
            "transaction proof effects do not match the exact WAL group".into(),
        ));
    }
    let expected_receipt = SpaceTxnReceipt::from_transaction(identity, lsn, transaction)
        .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
    let receipt = read_space_txn_receipt_for_repair(read, identity, transaction.transaction_id())
        .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
    // A generation keeps its newest receipts only. A transaction below the
    // eviction floor may legitimately have lost its receipt; the proof then
    // rests on its rows, fingerprints, edges and forgets alone, without the
    // payload digest. A receipt that is present must always match exactly.
    let evicted = receipt.is_none() && receipt_floor.is_some_and(|floor| lsn < floor);
    if !evicted && receipt != Some(expected_receipt) {
        return Err(MetadataSinkError::Corruption(
            "pending repair requires the exact committed transaction receipt".into(),
        ));
    }

    for member in transaction.members() {
        match member.payload() {
            SpaceTransactionOperationPayload::Encode(record) => {
                let body = record
                    .body_for(identity, namespace)
                    .map_err(|error| MetadataSinkError::ScopeMismatch(error.to_string()))?;
                let fate = EncodeFate::of(effects.forgotten.get(&body.memory_id));
                let generation = generation.ok_or_else(|| {
                    MetadataSinkError::Corruption(
                        "pending repair ENCODE proof is missing its pinned generation".into(),
                    )
                })?;
                verify_transaction_encode(
                    proof,
                    generation,
                    record,
                    fate,
                    member.expected_predecessor(),
                )?;
            }
            SpaceTransactionOperationPayload::Link(_)
            | SpaceTransactionOperationPayload::Unlink(_)
            | SpaceTransactionOperationPayload::Forget(_)
            | SpaceTransactionOperationPayload::Restore(_)
            | SpaceTransactionOperationPayload::Reclaim(_)
            | SpaceTransactionOperationPayload::Requeue(_)
            | SpaceTransactionOperationPayload::SchemaPage(_)
            | SpaceTransactionOperationPayload::Backfill(_)
            | SpaceTransactionOperationPayload::ForgetSession { .. }
            | SpaceTransactionOperationPayload::CreateSession { .. }
            | SpaceTransactionOperationPayload::DeleteSession { .. } => {}
        }
    }

    fingerprints.fold(read, identity, namespace, lsn, transaction, effects, keys)
}

/// The net effect of WAL transactions folded in LSN order: the last operation
/// on an edge, a memory's lifecycle or a FORGET request wins.
#[cfg(target_os = "linux")]
pub struct SpaceTransactionEffects {
    identity: brain_storage::SpaceIdentity,
    namespace: NamespaceId,
    last_lsn: Option<Lsn>,
    edges: HashMap<edge::EdgeKey, Option<edge::EdgeData>>,
    forgotten: HashMap<MemoryId, (u64, Option<u64>)>,
    forget_idempotency: HashMap<[u8; 16], (MemoryId, u64, Lsn)>,
    surviving_encode_payloads: HashSet<MemoryId>,
    /// The session of each memory encoded in the folded range.
    encoded_sessions: HashMap<MemoryId, SessionId>,
    /// Memories a session FORGET listed whose state before it the range does
    /// not hold, with that FORGET's session. Each one that belongs to that
    /// session in this space is inactive once the range is applied, unless a
    /// later RESTORE names it.
    session_listed: HashMap<MemoryId, SessionId>,
}

#[cfg(target_os = "linux")]
impl SpaceTransactionEffects {
    #[must_use]
    pub fn new(identity: brain_storage::SpaceIdentity, namespace: NamespaceId) -> Self {
        Self {
            identity,
            namespace,
            last_lsn: None,
            edges: HashMap::new(),
            forgotten: HashMap::new(),
            forget_idempotency: HashMap::new(),
            surviving_encode_payloads: HashSet::new(),
            encoded_sessions: HashMap::new(),
            session_listed: HashMap::new(),
        }
    }

    /// Whether the memory's payload outlives every folded operation.
    #[must_use]
    pub fn encode_survives(&self, memory_id: MemoryId) -> bool {
        self.surviving_encode_payloads.contains(&memory_id)
    }

    /// Fold one transaction after every transaction already folded.
    ///
    /// # Errors
    /// Refuses a transaction owned by another space generation, and one whose
    /// LSN does not follow the last folded LSN.
    pub fn fold(
        &mut self,
        lsn: Lsn,
        transaction: &SpaceTransactionPayload,
    ) -> Result<(), MetadataSinkError> {
        let (identity, namespace) = (self.identity, self.namespace);
        if transaction.identity() != identity || transaction.local_namespace() != namespace {
            return Err(MetadataSinkError::ScopeMismatch(
                "space transaction projection has the wrong exact owner".into(),
            ));
        }
        if self.last_lsn.is_some_and(|last| lsn <= last) {
            return Err(MetadataSinkError::ScopeMismatch(
                "space transactions must be folded in increasing LSN order".into(),
            ));
        }
        self.last_lsn = Some(lsn);
        for member in transaction.members() {
            match member.payload() {
                SpaceTransactionOperationPayload::Encode(record) => {
                    let body = record
                        .body_for(identity, namespace)
                        .map_err(|error| MetadataSinkError::ScopeMismatch(error.to_string()))?;
                    self.forgotten.remove(&body.memory_id);
                    self.surviving_encode_payloads.insert(body.memory_id);
                    self.encoded_sessions
                        .insert(body.memory_id, body.session_id);
                    for edge_payload in &body.edges {
                        let data = edge_payload_to_data(edge_payload, body.created_at_unix_nanos);
                        for pair in edge::link_key_pairs(
                            edge_payload.source,
                            edge_payload.kind,
                            edge_payload.target,
                            zero_disambiguator(),
                        ) {
                            self.edges.insert(pair.forward(), Some(data.clone()));
                        }
                    }
                }
                SpaceTransactionOperationPayload::Link(payload) => {
                    let data = edge::client_edge_data(
                        payload.weight,
                        payload.origin as u8,
                        member.timestamp_ns(),
                    );
                    for pair in edge::link_key_pairs(
                        payload.source,
                        payload.edge_kind,
                        payload.target,
                        zero_disambiguator(),
                    ) {
                        self.edges.insert(pair.forward(), Some(data.clone()));
                    }
                }
                SpaceTransactionOperationPayload::Unlink(payload) => {
                    for pair in edge::link_key_pairs(
                        payload.source,
                        payload.edge_kind,
                        payload.target,
                        zero_disambiguator(),
                    ) {
                        self.edges.insert(pair.forward(), None);
                    }
                }
                SpaceTransactionOperationPayload::Forget(payload) => {
                    let transition = ForgetTransition {
                        timestamp_ns: member.timestamp_ns(),
                        mode: payload.mode,
                    };
                    let expected = self
                        .forgotten
                        .entry(payload.memory_id)
                        .or_insert((transition.timestamp_ns, None));
                    expected.0 = transition.timestamp_ns;
                    expected.1 = transition.hard_at(expected.1);
                    if transition.erases_payload() {
                        self.surviving_encode_payloads.remove(&payload.memory_id);
                    }
                    self.forget_idempotency.insert(
                        <[u8; 16]>::from(payload.request_id),
                        (payload.memory_id, transition.timestamp_ns, lsn),
                    );
                }
                SpaceTransactionOperationPayload::Restore(payload) => {
                    // A restore reverses a soft FORGET only; a hard one stays.
                    if matches!(self.forgotten.get(&payload.memory_id), Some((_, None))) {
                        self.forgotten.remove(&payload.memory_id);
                    }
                    self.session_listed.remove(&payload.memory_id);
                }
                SpaceTransactionOperationPayload::ForgetSession {
                    session_id,
                    mode,
                    memories,
                    ..
                } => {
                    let transition = ForgetTransition {
                        timestamp_ns: member.timestamp_ns(),
                        mode: *mode,
                    };
                    for memory_id in memories {
                        let Some(session) = self.encoded_sessions.get(memory_id) else {
                            self.session_listed.insert(*memory_id, *session_id);
                            continue;
                        };
                        // The apply forgets a listed memory only while it is
                        // active in the session.
                        if session != session_id || self.forgotten.contains_key(memory_id) {
                            continue;
                        }
                        self.forgotten.insert(
                            *memory_id,
                            (transition.timestamp_ns, transition.hard_at(None)),
                        );
                        if transition.erases_payload() {
                            self.surviving_encode_payloads.remove(memory_id);
                        }
                    }
                }
                SpaceTransactionOperationPayload::Reclaim(_)
                | SpaceTransactionOperationPayload::Requeue(_)
                | SpaceTransactionOperationPayload::SchemaPage(_)
                | SpaceTransactionOperationPayload::Backfill(_)
                | SpaceTransactionOperationPayload::CreateSession { .. }
                | SpaceTransactionOperationPayload::DeleteSession { .. } => {}
            }
        }
        Ok(())
    }
}

/// The effects of one transaction alone.
#[cfg(target_os = "linux")]
#[cfg(test)]
fn project_space_transaction(
    lsn: Lsn,
    transaction: &SpaceTransactionPayload,
    identity: brain_storage::SpaceIdentity,
    namespace: NamespaceId,
) -> Result<SpaceTransactionEffects, MetadataSinkError> {
    let mut effects = SpaceTransactionEffects::new(identity, namespace);
    effects.fold(lsn, transaction)?;
    Ok(effects)
}

#[cfg(target_os = "linux")]
fn decode_encode_source(
    body: &EncodePayload,
    sealed_source: &[u8],
) -> Result<Option<MemoryPayload>, MetadataSinkError> {
    if sealed_source.is_empty() {
        return Ok(None);
    }
    let scope = RowScope::new(body.namespace_id, body.space_id);
    let source = decode_payload_in_scope(sealed_source, scope)?;
    if matches!(source, MemoryPayload::Subject(_)) != body.subject.is_some() {
        return Err(MetadataSinkError::Corruption(
            "sealed ENCODE source does not match the record's subject".into(),
        ));
    }
    Ok(Some(source))
}

#[cfg(target_os = "linux")]
fn require_encode_source_match(
    stored: Option<MemoryPayload>,
    expected: Option<MemoryPayload>,
) -> Result<(), MetadataSinkError> {
    if stored != expected {
        return Err(MetadataSinkError::Corruption(
            "scoped ENCODE found conflicting memory source attribution".into(),
        ));
    }
    Ok(())
}

/// How a replayed ENCODE meets the memory row it names.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
enum EncodeSourceReplay {
    /// The row is new: the record's attribution is written.
    New,
    /// The row was applied before: its stored attribution equals the record's.
    Repeat,
    /// The row was applied and hard-forgotten since: its attribution is purged.
    Erased,
}

fn slot_version_has_advanced(
    txn: &redb::WriteTransaction,
    memory_id: MemoryId,
) -> Result<bool, MetadataSinkError> {
    let versions = txn.open_table(SLOT_VERSIONS_TABLE).map_err(transient)?;
    crate::tables::slot_version::has_retired(&versions, memory_id).map_err(transient)
}

#[cfg(target_os = "linux")]
fn classify_encode_source_replay(
    txn: &redb::WriteTransaction,
    memory_id: MemoryId,
    validate: impl FnOnce(
        &redb::Table<'_, [u8; 16], MemoryMetadata>,
        &MemoryMetadata,
    ) -> Result<(), MetadataSinkError>,
) -> Result<Option<EncodeSourceReplay>, MetadataSinkError> {
    let rows = txn.open_table(MEMORIES_TABLE).map_err(transient)?;
    let Some(row) = rows.get(memory_id.to_be_bytes()).map_err(transient)? else {
        return Ok(None);
    };
    let row = row.value();
    validate(&rows, &row)?;
    Ok(Some(if row.is_hard_forgotten() {
        EncodeSourceReplay::Erased
    } else {
        EncodeSourceReplay::Repeat
    }))
}

#[cfg(target_os = "linux")]
fn check_encode_source_replay(
    txn: &redb::WriteTransaction,
    memory_id: MemoryId,
    source: Option<MemoryPayload>,
    replay: EncodeSourceReplay,
) -> Result<(), MetadataSinkError> {
    let stored = txn
        .open_table(MEMORY_SOURCE_TABLE)
        .map_err(transient)?
        .get(memory_id.to_be_bytes())
        .map_err(transient)?
        .map(|row| row.value());
    let expected = match replay {
        EncodeSourceReplay::Repeat => source,
        EncodeSourceReplay::New | EncodeSourceReplay::Erased => None,
    };
    require_encode_source_match(stored, expected)
}

#[cfg(target_os = "linux")]
fn write_encode_source(
    txn: &redb::WriteTransaction,
    body: &EncodePayload,
    sealed_source: &[u8],
    keys: &dyn SubjectDataKeys,
) -> Result<(), MetadataSinkError> {
    let source = decode_encode_source(body, sealed_source)?;
    check_encode_source_replay(txn, body.memory_id, None, EncodeSourceReplay::New)?;
    if let Some(source) = source {
        let scope = RowScope::new(body.namespace_id, body.space_id);
        let subject = body
            .subject
            .map(|bytes| crate::tables::memory::MemorySubject::new(SubjectId::from_bytes(bytes)))
            .transpose()
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let keying = keying_before_the_row(scope, body.memory_id, subject)
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let plaintext = crate::tables::memory_payload::open(
            Some(keys),
            &keying,
            MemoryPayloadClass::Source,
            &source,
        )
        .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let mut bytes = plaintext.as_slice();
        ciborium::de::from_reader::<brain_protocol::ops::memory::MemorySourceWire, _>(&mut bytes)
            .map_err(|_| MetadataSinkError::Corruption("invalid ENCODE source attribution".into()))?;
        if !bytes.is_empty() {
            return Err(MetadataSinkError::Corruption(
                "trailing bytes in ENCODE source attribution".into(),
            ));
        }
        txn.open_table(MEMORY_SOURCE_TABLE)
            .map_err(transient)?
            .insert(body.memory_id.to_be_bytes(), source)
            .map_err(transient)?;
    }
    Ok(())
}

fn space_encode_memory_row(
    body: &EncodePayload,
    lsn: u64,
) -> Result<MemoryMetadata, MetadataSinkError> {
    let subject = match body.subject {
        Some(bytes) => Some(
            crate::tables::memory::MemorySubject::new(SubjectId::from_bytes(bytes))
                .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?,
        ),
        None => None,
    };
    let tier = crate::statement::resolve::tier_from_byte(body.tier).ok_or_else(|| {
        MetadataSinkError::Corruption(format!(
            "WAL Encode record carries tier byte {} which is not a trust tier",
            body.tier
        ))
    })?;
    if !body.sealed_source_context.is_empty() {
        let scope = RowScope::new(body.namespace_id, body.space_id);
        let payload = decode_payload_in_scope(&body.sealed_source_context, scope)?;
        if matches!(payload, MemoryPayload::Subject(_)) != subject.is_some() {
            return Err(MetadataSinkError::Corruption(
                "sealed ENCODE source context does not match the record's subject".into(),
            ));
        }
    }
    Ok(MemoryMetadata::new_active(
        body.memory_id,
        body.namespace_id,
        body.space_id,
        body.session_id,
        body.memory_id.slot(),
        body.memory_id.version(),
        subject,
        tier,
        body.kind,
        body.embedding_model_fp,
        body.salience_initial,
        body.text_len,
        body.created_at_unix_nanos,
    )
    .with_encoded_at_lsn(lsn)
    .with_sealed_source_context(body.sealed_source_context.clone()))
}

fn encode_stage_record(
    body: &EncodePayload,
    row: &MemoryMetadata,
    source: Option<&SourceContext>,
) -> EncodeStageRecord {
    EncodeStageRecord {
        memory_id: u128::from_be_bytes(body.memory_id.to_be_bytes()),
        kind: memory_kind_to_u8(body.kind),
        salience: body.salience_initial,
        ingested_at: row.ingested_at,
        created_at: source.and_then(SourceContext::created_at).map(Into::into),
        vector_dim: u32::from(body.vector_dims),
        text_len: body.text_len,
        lsn: row.encoded_at_lsn,
    }
}

fn open_encode_source_context(
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
    sealed: &[u8],
    text: &str,
) -> Result<Option<SourceContext>, MetadataSinkError> {
    if sealed.is_empty() {
        return Ok(None);
    }
    let payload = decode_sealed_payload(sealed).map_err(source_context_error)?;
    open_source_context(keys, keying, &payload, text)
        .map(Some)
        .map_err(source_context_error)
}

fn encode_text(bytes: &[u8], len: u32) -> Result<&str, MetadataSinkError> {
    match std::str::from_utf8(bytes) {
        Ok(text) if text.len() == len as usize => Ok(text),
        _ => Err(MetadataSinkError::Corruption(
            "scoped ENCODE text does not match its recorded UTF-8 byte length".into(),
        )),
    }
}

#[cfg(target_os = "linux")]
fn verify_transaction_encode(
    proof: TransactionProof<'_>,
    generation: &PinnedSpaceGeneration,
    record: &SpaceEncodePayload,
    fate: EncodeFate,
    predecessor: Option<MemoryId>,
) -> Result<(), MetadataSinkError> {
    let TransactionProof {
        read,
        identity,
        namespace,
        lsn,
        keys,
        ..
    } = proof;
    let forgotten = fate.forgotten();
    let erased = fate.erased();
    let body = record
        .body_for(identity, namespace)
        .map_err(|error| MetadataSinkError::ScopeMismatch(error.to_string()))?;
    let mut expected_row = space_encode_memory_row(body, lsn.raw())?;
    expected_row.set_flag(flags::HARD_FORGOTTEN, erased);
    let expected = SpaceEncodeReceipt::from_payload(namespace, lsn, record)
        .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
    let receipt = read_space_encode_receipt(read, identity, namespace, record.native_request_id())
        .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
    let row = read
        .open_table(MEMORIES_TABLE)
        .map_err(transient)?
        .get(body.memory_id.to_be_bytes())
        .map_err(transient)?
        .map(|row| row.value());
    let row_matches = row.as_ref().is_some_and(|row| {
        row.memory_id_bytes == expected_row.memory_id_bytes
            && row.namespace_id == expected_row.namespace_id
            && row.space_id_bytes == expected_row.space_id_bytes
            && row.session_id == expected_row.session_id
            && row.slot_id == expected_row.slot_id
            && row.slot_version == expected_row.slot_version
            && row.subject_bytes == expected_row.subject_bytes
            && row.kind == expected_row.kind
            && row.tier == expected_row.tier
            && row.text_size == expected_row.text_size
            && row.sealed_source_context() == expected_row.sealed_source_context()
            && row.ingested_at == expected_row.ingested_at
            && row.salience_initial == expected_row.salience_initial
            && row.embedding_model_fp == expected_row.embedding_model_fp
            && row.encoded_at_lsn == expected_row.encoded_at_lsn
            && row.supersedes() == predecessor
            && encode_lifecycle_matches(row, forgotten)
    });
    if receipt != Some(expected) {
        return Err(MetadataSinkError::Corruption(
            "pending repair requires the exact committed ENCODE receipt".into(),
        ));
    }
    if !row_matches {
        return Err(MetadataSinkError::Corruption(
            "pending repair requires the exact committed ENCODE row".into(),
        ));
    }
    let row = row.expect("row match checked above");
    let scope = RowScope::new(namespace, identity.space());
    if let Some(predecessor) = predecessor {
        require_successor(
            &read.open_table(MEMORIES_TABLE).map_err(transient)?,
            scope,
            predecessor,
            body.memory_id,
        )?;
    }
    let id = body.memory_id.to_be_bytes();
    let timeline_key = space_timeline_key(
        expected_row.namespace_id,
        expected_row.space_id_bytes,
        expected_row.ingested_at,
        expected_row.session_id,
        expected_row.memory_id_bytes,
    );
    if !forgotten
        && read
            .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
            .map_err(transient)?
            .get(timeline_key.as_slice())
            .map_err(transient)?
            .is_none()
    {
        return Err(MetadataSinkError::Corruption(
            "pending repair requires the committed ENCODE timeline index".into(),
        ));
    }
    if !erased {
        let source = decode_encode_source(body, record.sealed_source())?;
        let stored = read
            .open_table(MEMORY_SOURCE_TABLE)
            .map_err(transient)?
            .get(id)
            .map_err(transient)?
            .map(|row| row.value());
        require_encode_source_match(stored, source)?;
        let key = keys.ok_or_else(|| {
            MetadataSinkError::Corruption(
                "pending repair ENCODE proof is missing its scoped payload key".into(),
            )
        })?;
        let keying = MemoryKeying::of_row(scope, &expected_row)
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let expected_text_payload = decode_payload_in_scope(&body.sealed_text, scope)?;
        let expected_text = crate::tables::memory_payload::open(
            Some(key),
            &keying,
            MemoryPayloadClass::Text,
            &expected_text_payload,
        )
        .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let actual_text = crate::tables::memory_payload::TextReader::open(read, Some(key), scope)
            .and_then(|reader| reader.get(body.memory_id))
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        if actual_text
            .as_deref()
            .is_none_or(|text| text.as_slice() != expected_text.as_slice())
        {
            return Err(MetadataSinkError::Corruption(
                "pending repair requires the exact committed ENCODE text payload".into(),
            ));
        }
        let reader = ArtifactReader::open(read, Some(key), scope)
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let record = reader
            .section(body.memory_id, ArtifactSection::Record, 1)
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let text = encode_text(&expected_text, body.text_len)?;
        let source =
            open_encode_source_context(Some(key), &keying, row.sealed_source_context(), text)?;
        if !matches!(
            record.map(|page| page.data),
            Some(ArtifactSectionData::Record(Some(record)))
                if record == encode_stage_record(body, &row, source.as_ref())
        ) {
            return Err(MetadataSinkError::Corruption(
                "pending repair requires the WAL-derived ENCODE artifact record".into(),
            ));
        }
    }
    let has_memory_index = read
        .open_table(MEMORIES_BY_SCOPE_TABLE)
        .map_err(transient)?
        .get((namespace.raw(), <[u8; 16]>::from(identity.space()), id))
        .map_err(transient)?
        .is_some();
    if !has_memory_index {
        return Err(MetadataSinkError::Corruption(
            "pending repair requires the committed ENCODE scope index".into(),
        ));
    }
    let slot_version = read
        .open_table(SLOT_VERSIONS_TABLE)
        .map_err(transient)?
        .get(&row.slot_id)
        .map_err(transient)?
        .map(|value| value.value());
    if slot_version != Some(expected_row.slot_version) {
        return Err(MetadataSinkError::Corruption(
            "pending repair requires the committed ENCODE slot index".into(),
        ));
    }
    let vector = if erased {
        None
    } else {
        crate::memory_frames::read_generation_memory_frame(
            generation,
            read,
            namespace,
            &row,
            keys.ok_or_else(|| {
                MetadataSinkError::Corruption(
                    "pending repair ENCODE proof is missing its scoped payload key".into(),
                )
            })?,
        )
        .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?
    };
    if !erased {
        let expected_vector = if body.sealed_vector.is_empty() {
            None
        } else {
            if usize::from(body.vector_dims) != brain_core::VECTOR_DIM {
                return Err(MetadataSinkError::Corruption(
                    "pending repair ENCODE vector dimensions differ from this build".into(),
                ));
            }
            let sealed = decode_payload_in_scope(&body.sealed_vector, scope)?;
            let plaintext = crate::tables::memory_payload::open(
                keys,
                &MemoryKeying::of_row(scope, &expected_row)
                    .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?,
                MemoryPayloadClass::Vector,
                &sealed,
            )
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
            if plaintext.len() != brain_core::VECTOR_DIM * 4 {
                return Err(MetadataSinkError::Corruption(
                    "pending repair ENCODE vector has an invalid byte length".into(),
                ));
            }
            let mut lanes = [0.0f32; brain_core::VECTOR_DIM];
            let (lane_bytes, _) = plaintext.as_chunks::<4>();
            for (lane, bytes) in lanes.iter_mut().zip(lane_bytes) {
                *lane = f32::from_le_bytes(*bytes);
            }
            Some(lanes)
        };
        if !vector_lanes_match(vector.as_ref(), expected_vector.as_ref()) {
            return Err(MetadataSinkError::Corruption(
                "pending repair requires the exact committed ENCODE vector".into(),
            ));
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn encode_lifecycle_matches(row: &MemoryMetadata, forgotten: bool) -> bool {
    if forgotten {
        !row.is_active()
    } else {
        row.is_active()
            && !row.is_hard_forgotten()
            && row.tombstoned_at_unix_nanos.is_none()
            && row.forgot_at_unix_nanos.is_none()
    }
}

#[cfg(target_os = "linux")]
fn vector_lanes_match(
    actual: Option<&[f32; brain_core::VECTOR_DIM]>,
    expected: Option<&[f32; brain_core::VECTOR_DIM]>,
) -> bool {
    match (actual, expected) {
        (None, None) => true,
        (Some(actual), Some(expected)) => actual
            .iter()
            .zip(expected)
            .all(|(actual, expected)| actual.to_bits() == expected.to_bits()),
        _ => false,
    }
}

#[cfg(target_os = "linux")]
fn verify_transaction_edges(
    read: &redb::ReadTransaction,
    expected: &HashMap<edge::EdgeKey, Option<edge::EdgeData>>,
) -> Result<(), MetadataSinkError> {
    let edges = read.open_table(EDGES_TABLE).map_err(transient)?;
    let reverse = read.open_table(EDGES_REVERSE_TABLE).map_err(transient)?;
    for (key, expected_data) in expected {
        let forward = edges
            .get(key.encode().as_slice())
            .map_err(transient)?
            .map(|data| data.value());
        let reverse_key = edge::reverse_index_key(*key);
        let reverse_value = reverse
            .get(reverse_key.encode().as_slice())
            .map_err(transient)?
            .map(|data| data.value());
        if forward.as_ref() != expected_data.as_ref()
            || reverse_value.as_ref() != expected_data.as_ref()
        {
            return Err(MetadataSinkError::Corruption(
                "pending repair requires exact committed LINK and UNLINK effects".into(),
            ));
        }
    }
    Ok(())
}

enum EncodeFingerprint {
    Disabled,
    Keyed([u8; 32]),
}

impl EncodeFingerprint {
    fn select(body: &EncodePayload) -> Self {
        body.content_hash.map_or(Self::Disabled, Self::Keyed)
    }
}

struct FingerprintChange {
    key: [u8; 64],
    value: Option<FingerprintEntry>,
    /// The memory a removal is for; the key is left alone when its entry
    /// names another memory.
    forgotten: Option<MemoryId>,
}

impl FingerprintChange {
    fn encode(
        body: &EncodePayload,
        timestamp_ns: u64,
        preimage: &[u8; 32],
        mac: &DedupMac,
    ) -> ([u8; 32], Self) {
        let digest = mac.digest(preimage);
        (digest, Self::insert(body, timestamp_ns, digest))
    }

    fn insert(body: &EncodePayload, timestamp_ns: u64, digest: [u8; 32]) -> Self {
        Self {
            key: fingerprint_key(
                body.space_id,
                body.subject.map(SubjectId::from_bytes),
                &digest,
            ),
            value: Some(FingerprintEntry::new(body.memory_id, timestamp_ns)),
            forgotten: None,
        }
    }

    fn remove(key: [u8; 64], memory_id: MemoryId) -> Self {
        Self {
            key,
            value: None,
            forgotten: Some(memory_id),
        }
    }

    /// Whether forgetting `memory_id` removes the entry now at its key: only
    /// an entry naming that memory, or none, is removed.
    fn removes(current: Option<&FingerprintEntry>, memory_id: MemoryId) -> bool {
        current.is_none_or(|entry| entry.memory_id() == memory_id)
    }

    fn forget(row: &MemoryMetadata) -> Option<Self> {
        row.content_hash.map(|digest| {
            Self::remove(
                fingerprint_key(
                    brain_core::SpaceId::from(row.space_id_bytes),
                    row.subject(),
                    &digest,
                ),
                MemoryId::from_be_bytes(row.memory_id_bytes),
            )
        })
    }

    fn apply(self, write: &redb::WriteTransaction) -> Result<(), MetadataSinkError> {
        let mut table = write.open_table(FINGERPRINTS_TABLE).map_err(transient)?;
        match self.value {
            Some(entry) => {
                table.insert(&self.key, &entry).map_err(transient)?;
            }
            None => {
                let owned = match (table.get(&self.key).map_err(transient)?, self.forgotten) {
                    (Some(current), Some(memory_id)) => {
                        Self::removes(Some(&current.value()), memory_id)
                    }
                    _ => true,
                };
                if owned {
                    table.remove(&self.key).map_err(transient)?;
                }
            }
        }
        Ok(())
    }
}

/// The fingerprint index entries a repair range leaves behind, built across
/// its transactions in LSN order.
#[cfg(target_os = "linux")]
#[derive(Default)]
struct FingerprintLedger {
    superseded: HashSet<MemoryId>,
    memory_keys: HashMap<MemoryId, [u8; 64]>,
    expected: HashMap<[u8; 64], Option<FingerprintEntry>>,
}

#[cfg(target_os = "linux")]
impl FingerprintLedger {
    #[allow(clippy::too_many_arguments)]
    fn fold(
        &mut self,
        read: &redb::ReadTransaction,
        identity: brain_storage::SpaceIdentity,
        namespace: NamespaceId,
        lsn: Lsn,
        transaction: &SpaceTransactionPayload,
        effects: &SpaceTransactionEffects,
        keys: Option<&dyn SubjectDataKeys>,
    ) -> Result<(), MetadataSinkError> {
        let Self {
            superseded,
            memory_keys,
            expected,
        } = self;
        let rows = read.open_table(MEMORIES_TABLE).map_err(transient)?;
        for member in transaction.members() {
            match member.payload() {
                SpaceTransactionOperationPayload::Encode(record) => {
                    if let Some(id) = member.expected_predecessor() {
                        let previous = load_predecessor(
                            &rows,
                            RowScope::new(namespace, identity.space()),
                            id,
                        )?;
                        superseded.insert(id);
                        memory_keys.remove(&id);
                        if let Some(change) = FingerprintChange::forget(&previous) {
                            let current = match expected.get(&change.key) {
                                Some(entry) => *entry,
                                None => final_entry(read, &change.key)?,
                            };
                            if FingerprintChange::removes(current.as_ref(), id) {
                                expected.insert(change.key, None);
                            }
                        }
                    }
                    let body = record
                        .body_for(identity, namespace)
                        .map_err(|error| MetadataSinkError::ScopeMismatch(error.to_string()))?;
                    let row = rows
                        .get(body.memory_id.to_be_bytes())
                        .map_err(transient)?
                        .map(|row| row.value())
                        .ok_or_else(|| {
                            MetadataSinkError::Corruption(
                                "pending repair fingerprint proof requires the ENCODE row".into(),
                            )
                        })?;
                    let preimage = match EncodeFingerprint::select(body) {
                        EncodeFingerprint::Disabled => {
                            if row.content_hash.is_some() {
                                return Err(MetadataSinkError::Corruption(
                                    "an ENCODE with no content hash has a fingerprint back-reference"
                                        .into(),
                                ));
                            }
                            memory_keys.remove(&body.memory_id);
                            continue;
                        }
                        EncodeFingerprint::Keyed(preimage) => preimage,
                    };
                    let erased = effects
                        .forgotten
                        .get(&body.memory_id)
                        .is_some_and(|(_, hard_at)| hard_at.is_some());
                    let change = if erased {
                        let digest = row.content_hash.ok_or_else(|| {
                        MetadataSinkError::Corruption(
                            "hard-erased deduplicated ENCODE is missing its retained fingerprint coordinate".into(),
                        )
                    })?;
                        FingerprintChange::insert(body, body.created_at_unix_nanos, digest)
                    } else {
                        let mac = dedup_mac(
                            read,
                            keys,
                            body.namespace_id.raw(),
                            body.space_id,
                            body.subject.map(SubjectId::from_bytes),
                        )
                        .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?
                        .ok_or_else(|| {
                            MetadataSinkError::Corruption(
                                "pending repair deduplicated ENCODE is missing its scoped MAC key"
                                    .into(),
                            )
                        })?;
                        let (digest, change) = FingerprintChange::encode(
                            body,
                            body.created_at_unix_nanos,
                            &preimage,
                            &mac,
                        );
                        if row.content_hash != Some(digest) {
                            return Err(MetadataSinkError::Corruption(
                                "pending repair requires the keyed ENCODE fingerprint digest"
                                    .into(),
                            ));
                        }
                        change
                    };
                    memory_keys.insert(body.memory_id, change.key);
                    expected.insert(change.key, change.value);
                }
                SpaceTransactionOperationPayload::Forget(payload) => {
                    let key = if let Some(key) = memory_keys.remove(&payload.memory_id) {
                        key
                    } else {
                        let row = rows
                            .get(payload.memory_id.to_be_bytes())
                            .map_err(transient)?
                            .map(|row| row.value());
                        let Some(row) = row else {
                            continue;
                        };
                        if row.namespace_id != namespace.raw()
                            || row.space_id_bytes != <[u8; 16]>::from(identity.space())
                            || row.memory_id_bytes != payload.memory_id.to_be_bytes()
                        {
                            return Err(MetadataSinkError::ScopeMismatch(
                                "pending repair fingerprint FORGET row has the wrong owner".into(),
                            ));
                        }
                        let Some(change) = FingerprintChange::forget(&row) else {
                            continue;
                        };
                        change.key
                    };
                    let current = match expected.get(&key) {
                        Some(entry) => *entry,
                        None => final_entry(read, &key)?,
                    };
                    if FingerprintChange::removes(current.as_ref(), payload.memory_id) {
                        expected.insert(key, None);
                    }
                }
                SpaceTransactionOperationPayload::Restore(payload) => {
                    // A memory whose fingerprint the ledger already holds is
                    // active, and its restore changed nothing. Any restore of
                    // a memory leaves the entry its ENCODE wrote, stamped
                    // with the memory's creation time.
                    if memory_keys.contains_key(&payload.memory_id) {
                        continue;
                    }
                    let row = rows
                        .get(payload.memory_id.to_be_bytes())
                        .map_err(transient)?
                        .map(|row| row.value());
                    let Some(row) = row else {
                        continue;
                    };
                    if row.namespace_id != namespace.raw()
                        || row.space_id_bytes != <[u8; 16]>::from(identity.space())
                        || row.memory_id_bytes != payload.memory_id.to_be_bytes()
                    {
                        return Err(MetadataSinkError::ScopeMismatch(
                            "pending repair fingerprint RESTORE row has the wrong owner".into(),
                        ));
                    }
                    if row.is_hard_forgotten() || superseded.contains(&payload.memory_id) {
                        continue;
                    }
                    if let Some(successor) = row.superseded_by() {
                        let successor = load_predecessor(
                            &rows,
                            RowScope::new(namespace, identity.space()),
                            successor,
                        )?;
                        if successor.encoded_at_lsn < lsn.raw() {
                            continue;
                        }
                    }
                    let Some(digest) = row.content_hash else {
                        continue;
                    };
                    let key = fingerprint_key(
                        brain_core::SpaceId::from(row.space_id_bytes),
                        row.subject(),
                        &digest,
                    );
                    memory_keys.insert(payload.memory_id, key);
                    expected.insert(
                        key,
                        Some(FingerprintEntry::new(payload.memory_id, row.ingested_at)),
                    );
                }
                SpaceTransactionOperationPayload::ForgetSession {
                    session_id,
                    memories,
                    ..
                } => {
                    for memory_id in memories {
                        // The apply forgets only a memory of this space and
                        // session; a forgotten memory's entry is already gone.
                        let row = rows
                            .get(memory_id.to_be_bytes())
                            .map_err(transient)?
                            .map(|row| row.value())
                            .filter(|row| {
                                row.namespace_id == namespace.raw()
                                    && row.space_id_bytes == <[u8; 16]>::from(identity.space())
                                    && row.session_id == session_id.raw()
                            });
                        let Some(row) = row else {
                            continue;
                        };
                        let key = match memory_keys.remove(memory_id) {
                            Some(key) => key,
                            None => match FingerprintChange::forget(&row) {
                                Some(change) => change.key,
                                None => continue,
                            },
                        };
                        let current = match expected.get(&key) {
                            Some(entry) => *entry,
                            None => final_entry(read, &key)?,
                        };
                        if FingerprintChange::removes(current.as_ref(), *memory_id) {
                            expected.insert(key, None);
                        }
                    }
                }
                SpaceTransactionOperationPayload::Link(_)
                | SpaceTransactionOperationPayload::Unlink(_)
                | SpaceTransactionOperationPayload::Reclaim(_)
                | SpaceTransactionOperationPayload::Requeue(_)
                | SpaceTransactionOperationPayload::SchemaPage(_)
                | SpaceTransactionOperationPayload::Backfill(_)
                | SpaceTransactionOperationPayload::CreateSession { .. }
                | SpaceTransactionOperationPayload::DeleteSession { .. } => {}
            }
        }
        Ok(())
    }

    fn verify(self, read: &redb::ReadTransaction) -> Result<(), MetadataSinkError> {
        let expected = self.expected;
        if expected.is_empty() {
            return Ok(());
        }
        let fingerprints = match read.open_table(FINGERPRINTS_TABLE) {
            Ok(table) => Some(table),
            Err(redb::TableError::TableDoesNotExist(_)) => None,
            Err(error) => return Err(transient(error)),
        };
        for (key, expected_entry) in expected {
            let actual = fingerprints
                .as_ref()
                .map(|table| table.get(&key).map_err(transient))
                .transpose()?
                .flatten()
                .map(|entry| entry.value());
            if actual != expected_entry {
                return Err(MetadataSinkError::Corruption(
                    "pending repair requires the ordered final fingerprint index".into(),
                ));
            }
        }
        Ok(())
    }
}

/// The entry the final fingerprint index holds at `key`.
#[cfg(target_os = "linux")]
fn final_entry(
    read: &redb::ReadTransaction,
    key: &[u8; 64],
) -> Result<Option<FingerprintEntry>, MetadataSinkError> {
    let table = match read.open_table(FINGERPRINTS_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(transient(error)),
    };
    let entry = table.get(key).map_err(transient)?;
    Ok(entry.map(|entry| entry.value()))
}

#[cfg(target_os = "linux")]
fn verify_transaction_forgets(
    read: &redb::ReadTransaction,
    namespace: NamespaceId,
    identity: brain_storage::SpaceIdentity,
    expected: &HashMap<MemoryId, (u64, Option<u64>)>,
    expected_idempotency: &HashMap<[u8; 16], (MemoryId, u64, Lsn)>,
    encoded_in_group: &HashSet<MemoryId>,
) -> Result<(), MetadataSinkError> {
    let rows = read.open_table(MEMORIES_TABLE).map_err(transient)?;
    for (memory_id, (timestamp, hard)) in expected {
        let row = rows
            .get(memory_id.to_be_bytes())
            .map_err(transient)?
            .map(|row| row.value());
        let scope_matches = row.as_ref().is_some_and(|row| {
            row.namespace_id == namespace.raw()
                && row.space_id_bytes == <[u8; 16]>::from(identity.space())
        });
        let forgotten = row.as_ref().is_some_and(|row| {
            row.memory_id_bytes == memory_id.to_be_bytes()
                && forget_lifecycle_matches(
                    row,
                    *timestamp,
                    *hard,
                    encoded_in_group.contains(memory_id),
                )
        });
        if !scope_matches || !forgotten {
            return Err(MetadataSinkError::Corruption(
                "pending repair requires the exact committed FORGET effect".into(),
            ));
        }
        let row = row.expect("a matching forgotten row is present");
        let timeline_key = space_timeline_key(
            row.namespace_id,
            row.space_id_bytes,
            row.ingested_at,
            row.session_id,
            row.memory_id_bytes,
        );
        if read
            .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
            .map_err(transient)?
            .get(timeline_key.as_slice())
            .map_err(transient)?
            .is_some()
        {
            return Err(MetadataSinkError::Corruption(
                "pending repair requires the forgotten memory to leave its timeline".into(),
            ));
        }
        if lexical_postings::has_memory_postings(read, *memory_id).map_err(lexical_replay_error)? {
            return Err(MetadataSinkError::Corruption(
                "pending repair requires the forgotten memory to leave its lexical postings".into(),
            ));
        }
        if hard.is_some() {
            let key = memory_id.to_be_bytes();
            if crate::tables::vector_pointer::memory_vector_pointer_get(read, *memory_id)
                .map_err(transient)?
                .is_some()
                || table_has_memory_key(read, TEXTS_TABLE, &key)?
                || ArtifactReader::open(read, None, RowScope::new(namespace, identity.space()))
                    .and_then(|reader| reader.present(*memory_id))
                    .map_err(transient)?
            {
                return Err(MetadataSinkError::Corruption(
                    "pending repair requires hard-FORGET payload erasure".into(),
                ));
            }
        }
    }
    if !expected_idempotency.is_empty() {
        let entries = read.open_table(IDEMPOTENCY_TABLE).map_err(transient)?;
        for (request_id, (memory_id, timestamp, lsn)) in expected_idempotency {
            let expected_entry = forget_idempotency_entry(*memory_id, *timestamp, lsn.raw());
            let actual = entries
                .get(request_id)
                .map_err(transient)?
                .map(|entry| entry.value());
            if actual.as_ref() != Some(&expected_entry) {
                return Err(MetadataSinkError::Corruption(
                    "pending repair requires the committed FORGET idempotency entry".into(),
                ));
            }
        }
    }
    Ok(())
}

/// Every memory a session FORGET listed outside the range's own ENCODEs that
/// belongs to that session in this space is inactive.
#[cfg(target_os = "linux")]
fn verify_session_listed_forgets(
    read: &redb::ReadTransaction,
    namespace: NamespaceId,
    identity: brain_storage::SpaceIdentity,
    listed: &HashMap<MemoryId, SessionId>,
) -> Result<(), MetadataSinkError> {
    if listed.is_empty() {
        return Ok(());
    }
    let rows = read.open_table(MEMORIES_TABLE).map_err(transient)?;
    for (memory_id, session_id) in listed {
        let row = rows
            .get(memory_id.to_be_bytes())
            .map_err(transient)?
            .map(|row| row.value());
        let selected = row.as_ref().is_some_and(|row| {
            row.namespace_id == namespace.raw()
                && row.space_id_bytes == <[u8; 16]>::from(identity.space())
                && row.session_id == session_id.raw()
        });
        if selected
            && (row.is_some_and(|row| row.is_active())
                || lexical_postings::has_memory_postings(read, *memory_id)
                    .map_err(lexical_replay_error)?)
        {
            return Err(MetadataSinkError::Corruption(
                "pending repair requires every listed session FORGET memory to be inactive and unindexed".into(),
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct ForgetTransition {
    timestamp_ns: u64,
    mode: ForgetMode,
}

impl ForgetTransition {
    fn erases_payload(self) -> bool {
        self.mode == ForgetMode::Hard
    }

    fn hard_at(self, prior: Option<u64>) -> Option<u64> {
        if self.erases_payload() {
            Some(self.timestamp_ns)
        } else {
            prior
        }
    }

    fn apply(self, row: &mut MemoryMetadata) {
        row.flags &= !flags::ACTIVE;
        row.tombstoned_at_unix_nanos = Some(self.timestamp_ns);
        if self.erases_payload() {
            row.set_flag(flags::HARD_FORGOTTEN, true);
        }
        row.forgot_at_unix_nanos = self.hard_at(row.forgot_at_unix_nanos);
    }
}

#[cfg(target_os = "linux")]
fn forget_lifecycle_matches(
    row: &MemoryMetadata,
    timestamp_ns: u64,
    hard_at: Option<u64>,
    encoded_in_group: bool,
) -> bool {
    if row.is_active() || row.tombstoned_at_unix_nanos != Some(timestamp_ns) {
        return false;
    }
    let expected_hard_at = if let Some(hard_timestamp_ns) = hard_at {
        ForgetTransition {
            timestamp_ns: hard_timestamp_ns,
            mode: ForgetMode::Hard,
        }
        .hard_at(None)
    } else {
        let inherited = if encoded_in_group {
            None
        } else {
            row.forgot_at_unix_nanos
        };
        if inherited == Some(0) {
            return false;
        }
        ForgetTransition {
            timestamp_ns,
            mode: ForgetMode::Soft,
        }
        .hard_at(inherited)
    };
    row.is_hard_forgotten() == expected_hard_at.is_some()
        && row.forgot_at_unix_nanos == expected_hard_at
}

#[cfg(target_os = "linux")]
fn forget_idempotency_entry(memory_id: MemoryId, timestamp_ns: u64, lsn: u64) -> IdempotencyEntry {
    IdempotencyEntry::new(
        response_kind::FORGET,
        Some(memory_id.to_be_bytes()),
        Vec::new(),
        [0; 32],
        timestamp_ns,
        lsn,
    )
}

#[cfg(target_os = "linux")]
fn table_has_memory_key(
    read: &redb::ReadTransaction,
    definition: redb::TableDefinition<'static, [u8; 16], MemoryPayload>,
    key: &[u8; 16],
) -> Result<bool, MetadataSinkError> {
    match read.open_table(definition) {
        Ok(table) => Ok(table.get(key).map_err(transient)?.is_some()),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(false),
        Err(error) => Err(transient(error)),
    }
}

#[derive(Clone, Copy)]
enum EncodeTarget<'a> {
    Shard(&'a brain_storage::layout::SpacePaths),
    #[cfg(target_os = "linux")]
    Published(
        &'a PinnedSpaceGeneration,
        &'a dyn SubjectDataKeys,
        Option<&'a LexicalIndexing<'a>>,
    ),
}

/// The keys a replayed encode's payloads open under: its space's own, from
/// the store, or the ones the generation's owner holds.
enum EncodeKeys<'a> {
    Store(crate::SpaceEntityKeys),
    #[cfg(target_os = "linux")]
    Held(&'a dyn SubjectDataKeys),
    #[cfg(not(target_os = "linux"))]
    #[allow(dead_code)]
    Held(std::marker::PhantomData<&'a ()>),
}

impl EncodeKeys<'_> {
    fn get(&self) -> &dyn SubjectDataKeys {
        match self {
            Self::Store(keys) => &**keys,
            #[cfg(target_os = "linux")]
            Self::Held(keys) => *keys,
            #[cfg(not(target_os = "linux"))]
            Self::Held(_) => unreachable!("held keys exist only for a published generation"),
        }
    }
}

impl<'a> EncodeTarget<'a> {
    fn requires_live_keys(self) -> bool {
        match self {
            Self::Shard(_) => false,
            #[cfg(target_os = "linux")]
            Self::Published(..) => true,
        }
    }

    fn payload_keys(self, db: &'a MetadataDb, scope: RowScope) -> Option<EncodeKeys<'a>> {
        match self {
            Self::Shard(_) => db.subject_keys(scope).map(EncodeKeys::Store),
            #[cfg(target_os = "linux")]
            Self::Published(_, keys, _) => Some(EncodeKeys::Held(keys)),
        }
    }

    /// Whether this write promises similarity and temporal links: a space
    /// generation does, a shard store does not.
    fn derives_links(self) -> bool {
        match self {
            Self::Shard(_) => false,
            #[cfg(target_os = "linux")]
            Self::Published(..) => true,
        }
    }

    /// The lexical indexing this write maintains; none for a target that
    /// does not index.
    fn lexical(self) -> Option<&'a LexicalIndexing<'a>> {
        match self {
            Self::Shard(_) => None,
            #[cfg(target_os = "linux")]
            Self::Published(_, _, lexical) => lexical,
        }
    }
}

// ---------------------------------------------------------------------------
// The producer's half: sealing a WAL ENCODE record's payloads.
// ---------------------------------------------------------------------------

/// The sealed text and embedding one WAL record carries.
///
/// Built before ENCODE appends the record, so the log holds no plaintext text
/// or embedding. Replay copies the text seal and opens the vector to seal a frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedMemoryPayloads {
    /// The sealed text, as [`encode_sealed_payload`] renders it.
    pub sealed_text: Vec<u8>,
    /// Byte length of the plaintext behind `sealed_text`.
    pub text_len: u32,
    /// The sealed embedding. Empty when the write excluded the vector, which
    /// only ENCODE's optional-include mode does.
    pub sealed_vector: Vec<u8>,
    /// Element count behind `sealed_vector`; `0` when it is empty.
    pub vector_dims: u16,
}

/// A memory's embedding in the plaintext shape the WAL seals: a flat
/// little-endian `f32` run.
///
/// One function, so the producer and replay cannot disagree about the
/// encoding of the bytes under one seal.
#[must_use]
pub fn vector_to_plaintext(vector: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vector.len() * 4);
    for value in vector {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// The sealed payload a WAL record carries.
///
/// # Errors
/// [`MemoryPayloadError::Unreadable`] when the bytes are not a scoped WAL payload
/// — which, inside a CRC-checked WAL record, is corruption and not a wrong
/// key.
pub fn decode_sealed_payload(bytes: &[u8]) -> Result<MemoryPayload, MemoryPayloadError> {
    Ok(decode_scoped_wal_payload(bytes)?.1)
}

/// Refuse another scope's payload before copying or opening it for reconstruction.
fn decode_payload_in_scope(
    bytes: &[u8],
    scope: RowScope,
) -> Result<MemoryPayload, MetadataSinkError> {
    let (stored_scope, payload) = decode_scoped_wal_payload(bytes)
        .map_err(|e| MetadataSinkError::Corruption(format!("sealed WAL payload: {e}")))?;
    if stored_scope != scope {
        return Err(MetadataSinkError::ScopeMismatch(format!(
            "payload sealed for namespace {} space {:02x?}; \
             replay names namespace {} space {:02x?}",
            stored_scope.namespace_id,
            stored_scope.space_id_bytes,
            scope.namespace_id,
            scope.space_id_bytes,
        )));
    }
    Ok(payload)
}

/// Seal source context under the same scope and subject as its utterance.
pub fn seal_encode_source_context(
    keys: Option<&dyn SubjectDataKeys>,
    scope: RowScope,
    memory_id: brain_core::MemoryId,
    subject: Option<crate::tables::memory::MemorySubject>,
    source: Option<&SourceContext>,
) -> Result<Vec<u8>, MemoryPayloadError> {
    let Some(source) = source else {
        return Ok(Vec::new());
    };
    let keying = keying_before_the_row(scope, memory_id, subject)?;
    let sealed = seal_source_context(keys, &keying, source)?;
    Ok(encode_sealed_payload(scope, &sealed))
}

fn source_context_error(error: MemoryPayloadError) -> MetadataSinkError {
    MetadataSinkError::Corruption(format!("sealed ENCODE source context: {error}"))
}

/// Seal one ENCODE's text and embedding for the WAL record that is about to
/// carry them.
///
/// The seal happens at the producer and not in the log, because the log sits
/// above the subject key: a plaintext payload there would outlive the
/// destruction of the key every other copy is protected by. The key is the one
/// the row's subject column names — a subject's data key, or the space-level
/// payload key for a memory that names no contributing end user.
///
/// # Errors
/// [`MemoryPayloadError::NoSubjectKey`] when the named subject's key is
/// absent or destroyed; [`MemoryPayloadError::NoSpaceKey`] when the memory
/// names no subject and the space-level payload key is absent or purged. A
/// record that cannot be sealed is not appended: §9a refuses a guarantee it
/// cannot honour, and the write side of that rule is the same.
pub fn seal_encode_payloads(
    keys: Option<&dyn SubjectDataKeys>,
    scope: RowScope,
    memory_id: brain_core::MemoryId,
    subject: Option<crate::tables::memory::MemorySubject>,
    text: &str,
    vector: &[f32],
) -> Result<SealedMemoryPayloads, MemoryPayloadError> {
    let keying = keying_before_the_row(scope, memory_id, subject)?;
    let sealed_text = encode_sealed_payload(
        scope,
        &crate::tables::memory_payload::seal(
            keys,
            &keying,
            MemoryPayloadClass::Text,
            text.as_bytes(),
        )?,
    );
    let (sealed_vector, vector_dims) = if vector.is_empty() {
        (Vec::new(), 0u16)
    } else {
        let sealed = encode_sealed_payload(
            scope,
            &crate::tables::memory_payload::seal(
                keys,
                &keying,
                MemoryPayloadClass::Vector,
                &vector_to_plaintext(vector),
            )?,
        );
        (
            sealed,
            u16::try_from(vector.len()).map_err(|_| MemoryPayloadError::Unreadable)?,
        )
    };
    Ok(SealedMemoryPayloads {
        sealed_text,
        text_len: u32::try_from(text.len()).unwrap_or(u32::MAX),
        sealed_vector,
        vector_dims,
    })
}

/// Copy the original WAL text seal after checking its subject variant.
fn copy_encode_text(
    wtxn: &redb::WriteTransaction,
    memory_id: brain_core::MemoryId,
    record_names_a_subject: bool,
    payload: MemoryPayload,
) -> Result<(), MetadataSinkError> {
    if matches!(payload, MemoryPayload::Subject(_)) != record_names_a_subject {
        return Err(MetadataSinkError::Corruption(
            "sealed ENCODE text does not match the record's subject".into(),
        ));
    }
    wtxn.open_table(TEXTS_TABLE)
        .map_err(transient)?
        .insert(&memory_id.to_be_bytes(), payload)
        .map_err(transient)?;
    Ok(())
}

#[cfg(target_os = "linux")]
impl PublishedSpaceRecords {
    /// Bind a content hit using the held generation and existing payload keys.
    /// The binding lists the matched memory's stages still outstanding when
    /// the content matched.
    pub fn commit_content_hit_with_keys(
        &self,
        db: &MetadataDb,
        namespace: NamespaceId,
        active: SpacePlacement,
        request: &crate::ContentHitRequest,
        has_active_schema: bool,
        keys: Option<&dyn SubjectDataKeys>,
    ) -> Result<Option<crate::SpaceEncodeReplay>, crate::SpaceEncodeReceiptError> {
        request.require_owner(self.identity(), namespace)?;
        let txn = db.statement_write_txn()?;
        self.require_encode_owner(db, &txn, namespace, active)?;
        use crate::space_encode_receipt::{bind_content_hit_in_txn, ContentHitBinding};
        match bind_content_hit_in_txn(&txn, request, has_active_schema, keys)? {
            ContentHitBinding::Existing(hit) => Ok(Some(hit)),
            ContentHitBinding::Miss => Ok(None),
            ContentHitBinding::Inserted(hit) => {
                txn.commit_durable()?;
                Ok(Some(hit))
            }
        }
    }

    /// Commit a synced ENCODE record on its exact space generation. The
    /// blocking owner retains the paired engine, lifecycle and key custody
    /// through return. Frames are synced before their pointer, memory row,
    /// indexes and receipt commit together in redb.
    pub fn commit_space_encode(
        &self,
        db: &MetadataDb,
        namespace: NamespaceId,
        active: SpacePlacement,
        lsn: Lsn,
        record: &SpaceEncodePayload,
    ) -> Result<SpaceEncodeReceipt, MetadataSinkError> {
        let keys = db
            .subject_keys(RowScope::new(namespace, record.identity().space()))
            .ok_or_else(|| {
                MetadataSinkError::ScopeMismatch(
                    "scoped ENCODE requires an attached payload key source".into(),
                )
            })?;
        self.commit_space_encode_with_keys(db, namespace, active, lsn, record, &*keys)
    }

    /// Commit using keys held by the admitted operation owner. Lexical
    /// postings are not maintained; see [`Self::commit_space_encode_indexed`].
    pub fn commit_space_encode_with_keys(
        &self,
        db: &MetadataDb,
        namespace: NamespaceId,
        active: SpacePlacement,
        lsn: Lsn,
        record: &SpaceEncodePayload,
        keys: &dyn SubjectDataKeys,
    ) -> Result<SpaceEncodeReceipt, MetadataSinkError> {
        self.commit_space_encode_indexed(db, namespace, active, lsn, record, keys, None)
    }

    /// Commit using keys held by the admitted operation owner, filing the
    /// memory's text under `lexical` in the same transaction as its row.
    /// A repeat of an already-committed ENCODE files nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_space_encode_indexed(
        &self,
        db: &MetadataDb,
        namespace: NamespaceId,
        active: SpacePlacement,
        lsn: Lsn,
        record: &SpaceEncodePayload,
        keys: &dyn SubjectDataKeys,
        lexical: Option<&LexicalIndexing<'_>>,
    ) -> Result<SpaceEncodeReceipt, MetadataSinkError> {
        let txn = db.statement_write_txn().map_err(transient)?;
        self.require_encode_owner(db, &txn, namespace, active)?;
        let receipt =
            self.write_space_encode_stored(db, &txn, namespace, lsn, record, keys, lexical)?;
        txn.commit().map_err(transient)?;
        Ok(receipt)
    }

    /// Writes a synced ENCODE as [`Self::write_space_encode`] does and records
    /// the memory's `Stored` history entry at the record's LSN in the same
    /// transaction. A repeat of an already-written ENCODE records nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn write_space_encode_stored(
        &self,
        db: &MetadataDb,
        txn: &StatementWriteTransaction,
        namespace: NamespaceId,
        lsn: Lsn,
        record: &SpaceEncodePayload,
        keys: &dyn SubjectDataKeys,
        lexical: Option<&LexicalIndexing<'_>>,
    ) -> Result<SpaceEncodeReceipt, MetadataSinkError> {
        let receipt = self.write_space_encode(db, txn, namespace, lsn, record, keys, lexical)?;
        append_history(
            txn,
            receipt.memory_id(),
            receipt.ingested_at(),
            lsn.raw(),
            &[memory_history_event(HistoryChange::Stored)],
            db.history_retention(),
        )
        .map_err(history_replay_error)?;
        Ok(receipt)
    }

    /// Writes a synced ENCODE in `txn`, which the caller has proven this
    /// generation owns and commits, and advances the generation's next LSN
    /// past `lsn`. The memory's text is filed under `lexical` with its row. A
    /// repeat of an already-written ENCODE writes nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn write_space_encode(
        &self,
        db: &MetadataDb,
        txn: &StatementWriteTransaction,
        namespace: NamespaceId,
        lsn: Lsn,
        record: &SpaceEncodePayload,
        keys: &dyn SubjectDataKeys,
        lexical: Option<&LexicalIndexing<'_>>,
    ) -> Result<SpaceEncodeReceipt, MetadataSinkError> {
        let identity = self.identity();
        let body = record
            .body_for(identity, namespace)
            .map_err(|error| MetadataSinkError::ScopeMismatch(error.to_string()))?;
        let receipt = SpaceEncodeReceipt::from_payload(namespace, lsn, record)
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let status = insert_space_encode_receipt(txn, identity, namespace, &receipt)
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let existing = classify_encode_source_replay(txn, body.memory_id, |_, row| {
            if row.memory_id_bytes != body.memory_id.to_be_bytes()
                || row.namespace_id != namespace.raw()
                || row.space_id_bytes != <[u8; 16]>::from(identity.space())
                || row.encoded_at_lsn != lsn.raw()
                || row.ingested_at != body.created_at_unix_nanos
            {
                return Err(MetadataSinkError::Corruption(
                    "scoped ENCODE found a conflicting memory row".into(),
                ));
            }
            Ok(())
        })?;
        match (status, existing) {
            (SpaceEncodeReceiptInsert::ExactRepeat, Some(replay)) => {
                let source = decode_encode_source(body, record.sealed_source())?;
                check_encode_source_replay(txn, body.memory_id, source, replay)?;
                return Ok(receipt);
            }
            (SpaceEncodeReceiptInsert::ExactRepeat, None)
                if slot_version_has_advanced(txn, body.memory_id)? =>
            {
                return Ok(receipt);
            }
            (SpaceEncodeReceiptInsert::Inserted, None) => {}
            _ => {
                return Err(MetadataSinkError::Corruption(
                    "scoped ENCODE memory row and committed receipt disagree".into(),
                ))
            }
        }
        let scope = RowScope::new(namespace, identity.space());
        txn.with_graph_versions(scope, transient, |txn| {
            write_encode_source(txn, body, record.sealed_source(), keys)?;
            admit_memory_write(
                txn,
                body.memory_id,
                lsn,
                0,
                body.created_at_unix_nanos,
                body.sealed_vector.is_empty(),
            )
            .map_err(transient)?;
            db.apply_new_encode(
                txn,
                lsn.raw(),
                body.created_at_unix_nanos,
                body,
                EncodeTarget::Published(self.generation(), keys, lexical),
                None,
            )?;
            refile_session_memory(txn, body.memory_id).map_err(transient)?;
            Ok(())
        })?;
        txn.stage_statement_publication(scope, lsn, 0, body.created_at_unix_nanos, Some(keys))
            .map_err(transient)?;
        db.bump_next_lsn_in_txn(txn, lsn.raw())?;
        Ok(receipt)
    }

    /// Commit every member of one synced transaction group under a
    /// single redb write transaction. A failed commit can leave orphan vector
    /// frame bytes, but no row, receipt, pointer, or checkpoint is partially
    /// published.
    pub fn commit_space_transaction_with_keys(
        &self,
        db: &MetadataDb,
        namespace: NamespaceId,
        active: SpacePlacement,
        lsn: Lsn,
        transaction: &SpaceTransactionPayload,
        keys: &dyn SubjectDataKeys,
    ) -> Result<Vec<SpaceEncodeReceipt>, MetadataSinkError> {
        self.commit_space_transaction(db, namespace, active, lsn, transaction, Some(keys), None)
    }

    /// As [`Self::commit_space_transaction_with_keys`], filing postings for
    /// new ENCODE and eligible RESTORE members under `lexical` in the same
    /// transaction as their rows. FORGET and replacement members retire the
    /// affected memory's postings without a term key. A replayed transaction
    /// touches no postings.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_space_transaction_indexed(
        &self,
        db: &MetadataDb,
        namespace: NamespaceId,
        active: SpacePlacement,
        lsn: Lsn,
        transaction: &SpaceTransactionPayload,
        keys: &dyn SubjectDataKeys,
        lexical: Option<&LexicalIndexing<'_>>,
    ) -> Result<Vec<SpaceEncodeReceipt>, MetadataSinkError> {
        self.commit_space_transaction(db, namespace, active, lsn, transaction, Some(keys), lexical)
    }

    /// Commit a transaction that has no ENCODE members without opening or
    /// manufacturing a generation payload key.
    pub fn commit_space_transaction_without_keys(
        &self,
        db: &MetadataDb,
        namespace: NamespaceId,
        active: SpacePlacement,
        lsn: Lsn,
        transaction: &SpaceTransactionPayload,
    ) -> Result<Vec<SpaceEncodeReceipt>, MetadataSinkError> {
        self.commit_space_transaction(db, namespace, active, lsn, transaction, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_space_transaction(
        &self,
        db: &MetadataDb,
        namespace: NamespaceId,
        active: SpacePlacement,
        lsn: Lsn,
        transaction: &SpaceTransactionPayload,
        keys: Option<&dyn SubjectDataKeys>,
        lexical: Option<&LexicalIndexing<'_>>,
    ) -> Result<Vec<SpaceEncodeReceipt>, MetadataSinkError> {
        let txn = db.statement_write_txn().map_err(transient)?;
        self.commit_space_transaction_in(
            db,
            txn,
            namespace,
            active,
            lsn,
            transaction,
            keys,
            lexical,
        )
    }

    /// Commit a generation transaction using the caller's statement write transaction.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_space_transaction_in(
        &self,
        db: &MetadataDb,
        txn: StatementWriteTransaction,
        namespace: NamespaceId,
        active: SpacePlacement,
        lsn: Lsn,
        transaction: &SpaceTransactionPayload,
        keys: Option<&dyn SubjectDataKeys>,
        lexical: Option<&LexicalIndexing<'_>>,
    ) -> Result<Vec<SpaceEncodeReceipt>, MetadataSinkError> {
        let identity = self.identity();
        if transaction.identity() != identity || transaction.local_namespace() != namespace {
            return Err(MetadataSinkError::ScopeMismatch(
                "space transaction belongs to another exact generation or namespace".into(),
            ));
        }
        self.require_encode_owner(db, &txn, namespace, active)?;
        let commit_receipt = SpaceTxnReceipt::from_transaction(identity, lsn, transaction)
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let commit_status = insert_space_txn_receipt(&txn, commit_receipt)
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let scope = RowScope::new(namespace, identity.space());
        let already_published = txn.covers_replayed_phase(scope, lsn).map_err(transient)?;
        let mut receipts = Vec::with_capacity(transaction.operations().len());
        if commit_status == SpaceTxnReceiptInsert::Inserted && !already_published {
            let mut history = HashMap::<MemoryId, Vec<HistoryEvent>>::new();
            for (ordinal, member) in (0u32..).zip(transaction.members()) {
                txn.with_graph_versions(scope, transient, |txn| {
                    match member.payload() {
                        SpaceTransactionOperationPayload::Encode(record) => {
                            let keys = keys.ok_or_else(|| {
                                MetadataSinkError::Corruption(
                                    "space transaction ENCODE is missing generation payload keys"
                                        .into(),
                                )
                            })?;
                            let body = record.body_for(identity, namespace).map_err(|error| {
                                MetadataSinkError::ScopeMismatch(error.to_string())
                            })?;
                            let receipt = SpaceEncodeReceipt::from_payload(namespace, lsn, record)
                                .map_err(|error| {
                                    MetadataSinkError::Corruption(error.to_string())
                                })?;
                            let status =
                                insert_space_encode_receipt(txn, identity, namespace, &receipt)
                                    .map_err(|error| {
                                        MetadataSinkError::Corruption(error.to_string())
                                    })?;
                            let existing =
                                classify_encode_source_replay(txn, body.memory_id, |rows, row| {
                                    if row.memory_id_bytes != body.memory_id.to_be_bytes()
                                        || row.namespace_id != namespace.raw()
                                        || row.space_id_bytes != <[u8; 16]>::from(identity.space())
                                        || row.encoded_at_lsn != lsn.raw()
                                        || row.ingested_at != body.created_at_unix_nanos
                                        || row.supersedes() != member.expected_predecessor()
                                    {
                                        return Err(MetadataSinkError::Corruption(
                                            "space transaction found a conflicting memory row"
                                                .into(),
                                        ));
                                    }
                                    if let Some(predecessor) = member.expected_predecessor() {
                                        require_successor(
                                            rows,
                                            RowScope::new(namespace, identity.space()),
                                            predecessor,
                                            body.memory_id,
                                        )?;
                                    }
                                    Ok(())
                                })?;
                            match (status, existing) {
                                (SpaceEncodeReceiptInsert::ExactRepeat, Some(replay)) => {
                                    let source =
                                        decode_encode_source(body, record.sealed_source())?;
                                    check_encode_source_replay(
                                        txn,
                                        body.memory_id,
                                        source,
                                        replay,
                                    )?;
                                    receipts.push(receipt);
                                }
                                (SpaceEncodeReceiptInsert::ExactRepeat, None)
                                    if slot_version_has_advanced(txn, body.memory_id)? =>
                                {
                                    receipts.push(receipt);
                                }
                                (SpaceEncodeReceiptInsert::Inserted, None) => {
                                    write_encode_source(txn, body, record.sealed_source(), keys)?;
                                    admit_memory_write(
                                        txn,
                                        body.memory_id,
                                        lsn,
                                        ordinal,
                                        body.created_at_unix_nanos,
                                        body.sealed_vector.is_empty(),
                                    )
                                    .map_err(transient)?;
                                    db.apply_new_encode(
                                        txn,
                                        lsn.raw(),
                                        body.created_at_unix_nanos,
                                        body,
                                        EncodeTarget::Published(self.generation(), keys, lexical),
                                        member.expected_predecessor(),
                                    )?;
                                    if let Some(predecessor) = member.expected_predecessor() {
                                        history.entry(predecessor).or_default().push(
                                            HistoryEvent {
                                                change: HistoryChange::Superseded,
                                                by_memory: Some(body.memory_id),
                                                actor: None,
                                            },
                                        );
                                    }
                                    refile_session_memory(txn, body.memory_id)
                                        .map_err(transient)?;
                                    history
                                        .entry(body.memory_id)
                                        .or_default()
                                        .push(memory_history_event(HistoryChange::Stored));
                                    receipts.push(receipt);
                                }
                                _ => {
                                    return Err(MetadataSinkError::Corruption(
                                        "space transaction receipt and memory row disagree".into(),
                                    ));
                                }
                            }
                        }
                        SpaceTransactionOperationPayload::Forget(payload) => {
                            let prior = db.apply_forget_in_txn(
                                txn,
                                lsn.raw(),
                                member.timestamp_ns(),
                                payload,
                            )?;
                            let events = cascade_space_forget(
                                txn,
                                payload,
                                lsn.raw(),
                                prior,
                                member.timestamp_ns(),
                                db.forget_grace(),
                            )?;
                            merge_cascade_history(&mut history, events);
                        }
                        SpaceTransactionOperationPayload::CreateSession {
                            namespace_id,
                            space_id,
                            session_id,
                            title,
                        } => {
                            let at = member.timestamp_ns();
                            let row = crate::registry::create_generation_session(
                                txn,
                                RowScope::new(*namespace_id, *space_id),
                                session_id.raw(),
                                at,
                                title.clone(),
                            )
                            .map_err(transient)?;
                            crate::registry::record_session_create(
                                txn,
                                member.request_id(),
                                member.request_hash(),
                                at,
                                &row,
                            )
                            .map_err(transient)?;
                        }
                        SpaceTransactionOperationPayload::DeleteSession {
                            namespace_id,
                            space_id,
                            session_id,
                            state,
                        } => {
                            crate::registry::record_session_delete(
                                txn,
                                RowScope::new(*namespace_id, *space_id),
                                *session_id,
                                member,
                                *state,
                            )
                            .map_err(transient)?;
                        }
                        SpaceTransactionOperationPayload::ForgetSession {
                            namespace_id,
                            space_id,
                            session_id,
                            mode,
                            memories,
                        } => {
                            SessionForget {
                                namespace_id: *namespace_id,
                                space_id: *space_id,
                                session_id: *session_id,
                                mode: *mode,
                                memories,
                            }
                            .apply(
                                db,
                                txn,
                                lsn.raw(),
                                member,
                                &mut history,
                            )?;
                        }
                        SpaceTransactionOperationPayload::Restore(payload) => {
                            if admin_receipt_already_applied(
                                txn,
                                member.request_id(),
                                SpaceAdminOperation::Restore,
                                member.request_hash(),
                            )
                            .map_err(admin_receipt_error)?
                            {
                                return Ok(());
                            }
                            let restored = MetadataDb::apply_restore_in_txn(
                                txn,
                                lsn.raw(),
                                member.timestamp_ns(),
                                payload,
                                true,
                            )?;
                            refile_session_memory(txn, payload.memory_id).map_err(transient)?;
                            if restored {
                                let scope = restore_scope(payload);
                                history
                                    .entry(payload.memory_id)
                                    .or_default()
                                    .push(memory_history_event(HistoryChange::Restored));
                                let reverted = revert_space_forget(
                                    txn,
                                    scope,
                                    payload.memory_id,
                                    member.timestamp_ns(),
                                )
                                .map_err(|error| {
                                    MetadataSinkError::Corruption(error.to_string())
                                })?;
                                SourceEvidence::restore(
                                    txn,
                                    scope,
                                    payload.memory_id,
                                    member.timestamp_ns(),
                                )
                                .map_err(|error| {
                                    MetadataSinkError::Corruption(error.to_string())
                                })?;
                                track_lexical_change(
                                    txn,
                                    PendingLexicalChange::new(
                                        lsn,
                                        LexicalSubject::Source(payload.memory_id),
                                    ),
                                )
                                .map_err(|error| {
                                    MetadataSinkError::Corruption(error.to_string())
                                })?;
                                crate::space_occurrence::restore_event_source(
                                    txn,
                                    scope,
                                    payload.memory_id,
                                )
                                .map_err(source_cleanup_error)?;
                                merge_cascade_history(&mut history, reverted.history_events);
                            }
                            let response = if restored {
                                Some(SpaceAdminResponse::Restored(payload.memory_id))
                            } else {
                                let rows = txn.open_table(MEMORIES_TABLE).map_err(transient)?;
                                let active = rows
                                    .get(payload.memory_id.to_be_bytes())
                                    .map_err(transient)?
                                    .filter(|row| {
                                        let row = row.value();
                                        RowScope::from_bytes(row.namespace_id, row.space_id_bytes)
                                            == restore_scope(payload)
                                            && row.flags & (flags::ACTIVE | flags::HARD_FORGOTTEN)
                                                == flags::ACTIVE
                                    })
                                    .is_some();
                                active
                                    .then_some(SpaceAdminResponse::AlreadyActive(payload.memory_id))
                            };
                            if let Some(response) = response {
                                insert_space_admin_receipt(
                                    txn,
                                    transaction.transaction_id(),
                                    member.request_id(),
                                    member.request_hash(),
                                    response,
                                )
                                .map_err(admin_receipt_error)?;
                            }
                        }
                        SpaceTransactionOperationPayload::Backfill(payload) => {
                            MetadataDb::apply_backfill(
                                txn,
                                RowScope::new(namespace, identity.space()),
                                payload,
                                member.timestamp_ns(),
                            )
                            .map_err(transient)?;
                        }
                        SpaceTransactionOperationPayload::Reclaim(payload) => {
                            let retirement = payload.retirement();
                            let scope = RowScope::new(namespace, identity.space());
                            if let Some(row) =
                                super::reclaim::reclaim_row(txn, retirement.memory_id)?
                            {
                                if row.namespace_id == scope.namespace_id
                                    && row.space_id_bytes == scope.space_id_bytes
                                    && row.tombstoned_at_unix_nanos
                                        == Some(payload.tombstoned_at_unix_nanos())
                                {
                                    super::reclaim::reclaim_in_txn(
                                        txn,
                                        lsn.raw(),
                                        retirement,
                                        Some(&row),
                                    )?;
                                }
                            }
                        }
                        SpaceTransactionOperationPayload::SchemaPage(page) => {
                            apply_schema_page(txn, page, member.timestamp_ns()).map_err(
                                |error| MetadataSinkError::Corruption(error.to_string()),
                            )?;
                        }
                        SpaceTransactionOperationPayload::Requeue(payload) => {
                            let scope = RowScope::new(namespace, identity.space());
                            match payload.selector {
                                DerivationRequeueSelector::Memory(memory) => {
                                    if admin_receipt_already_applied(
                                        txn,
                                        member.request_id(),
                                        SpaceAdminOperation::Reextract,
                                        member.request_hash(),
                                    )
                                    .map_err(admin_receipt_error)?
                                    {
                                        return Ok(());
                                    }
                                    let outcome = MetadataDb::apply_positioned_reextract(
                                        txn,
                                        scope,
                                        memory,
                                        WriteKey::new(lsn.raw(), ordinal),
                                        member.timestamp_ns(),
                                    )
                                    .map_err(transient)?;
                                    if let DerivationRequeueOutcome::Selected(selected) = outcome {
                                        if let Some(response) = selected
                                            .memory()
                                            .and_then(|outcome| outcome.admin_response(memory))
                                        {
                                            insert_space_admin_receipt(
                                                txn,
                                                transaction.transaction_id(),
                                                member.request_id(),
                                                member.request_hash(),
                                                response,
                                            )
                                            .map_err(admin_receipt_error)?;
                                        }
                                        for queued in selected.newly_queued {
                                            history.entry(queued).or_default().push(
                                                memory_history_event(HistoryChange::Reextracted),
                                            );
                                        }
                                    }
                                }
                                DerivationRequeueSelector::All
                                | DerivationRequeueSelector::CreatedSince { .. } => {
                                    apply_space_derivation_requeue(
                                        txn,
                                        scope,
                                        payload.selector,
                                        member.timestamp_ns(),
                                    )
                                    .map_err(transient)?;
                                }
                            }
                        }
                        SpaceTransactionOperationPayload::Link(payload) => {
                            MetadataDb::apply_space_transaction_link(
                                txn,
                                identity,
                                member.timestamp_ns(),
                                payload,
                                &mut history,
                            )?;
                        }
                        SpaceTransactionOperationPayload::Unlink(payload) => {
                            MetadataDb::apply_space_transaction_unlink(
                                txn,
                                identity,
                                payload,
                                &mut history,
                            )?;
                        }
                    }
                    Ok(())
                })?;
                let store_keys = db.subject_keys(scope);
                txn.stage_statement_publication(
                    scope,
                    lsn,
                    ordinal,
                    transaction.committed_at_unix_nanos(),
                    keys.or(store_keys.as_deref().map(|keys| keys as _)),
                )
                .map_err(transient)?;
            }
            for (memory, events) in history {
                append_history(
                    &txn,
                    memory,
                    transaction.committed_at_unix_nanos(),
                    lsn.raw(),
                    &events,
                    txn.history_retention(),
                )
                .map_err(history_replay_error)?;
            }
        } else {
            for member in transaction.members() {
                if let SpaceTransactionOperationPayload::Encode(record) = member.payload() {
                    let body = record
                        .body_for(identity, namespace)
                        .map_err(|error| MetadataSinkError::ScopeMismatch(error.to_string()))?;
                    match classify_encode_source_replay(&txn, body.memory_id, |_, _| Ok(()))? {
                        Some(replay) => {
                            let source = decode_encode_source(body, record.sealed_source())?;
                            check_encode_source_replay(&txn, body.memory_id, source, replay)?;
                        }
                        None if slot_version_has_advanced(&txn, body.memory_id)? => {}
                        None => {
                            return Err(MetadataSinkError::Corruption(
                                "space transaction receipt and memory row disagree".into(),
                            ));
                        }
                    }
                    let expected = SpaceEncodeReceipt::from_payload(namespace, lsn, record)
                        .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
                    receipts.push(expected);
                }
            }
        }
        db.bump_next_lsn_in_txn(&txn, lsn.raw())?;
        txn.commit().map_err(transient)?;
        Ok(receipts)
    }
}

#[cfg(target_os = "linux")]
fn admin_receipt_error(error: crate::SpaceTxnReceiptError) -> MetadataSinkError {
    match error {
        crate::SpaceTxnReceiptError::Table(_) | crate::SpaceTxnReceiptError::Storage(_) => {
            transient(error)
        }
        _ => MetadataSinkError::Corruption(error.to_string()),
    }
}

#[cfg(target_os = "linux")]
fn merge_cascade_history(
    history: &mut HashMap<MemoryId, Vec<HistoryEvent>>,
    cascade: CascadeHistory,
) {
    for (memory, events) in cascade {
        history.entry(memory).or_default().extend(events);
    }
}

/// One session FORGET member of a space transaction.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
struct SessionForget<'a> {
    namespace_id: NamespaceId,
    space_id: SpaceId,
    session_id: SessionId,
    mode: ForgetMode,
    memories: &'a [MemoryId],
}

#[cfg(target_os = "linux")]
impl SessionForget<'_> {
    /// Forgets each listed memory that is active in `txn` and belongs to the
    /// session in this space, collecting its FORGET and cascade events in
    /// member order. The transaction receipt answers the member request.
    fn apply(
        self,
        db: &MetadataDb,
        txn: &StatementWriteTransaction,
        lsn: u64,
        member: &SpaceTransactionOperation,
        history: &mut HashMap<MemoryId, Vec<HistoryEvent>>,
    ) -> Result<(), MetadataSinkError> {
        let timestamp_ns = member.timestamp_ns();
        for &memory_id in self.memories {
            if !self.selects(txn, memory_id)? {
                continue;
            }
            let forget = ForgetPayload {
                memory_id,
                request_id: member.request_id(),
                space_id: self.space_id,
                namespace_id: self.namespace_id,
                mode: self.mode,
                reason: ForgetReason::ClientRequest,
            };
            let prior = db.forget_memory_in_txn(txn, lsn, timestamp_ns, &forget)?;
            let events =
                cascade_space_forget(txn, &forget, lsn, prior, timestamp_ns, db.forget_grace())?;
            merge_cascade_history(history, events);
        }
        Ok(())
    }

    /// Whether `memory_id` is an active memory of the session in this space.
    fn selects(
        self,
        txn: &redb::WriteTransaction,
        memory_id: MemoryId,
    ) -> Result<bool, MetadataSinkError> {
        let row = txn
            .open_table(MEMORIES_TABLE)
            .map_err(transient)?
            .get(memory_id.to_be_bytes())
            .map_err(transient)?
            .map(|row| row.value());
        Ok(row.is_some_and(|row| {
            row.is_active()
                && row.namespace_id == self.namespace_id.raw()
                && row.space_id_bytes == <[u8; 16]>::from(self.space_id)
                && row.session_id == self.session_id.raw()
        }))
    }
}

/// Files a forgotten memory's session entry by its new state and runs the
/// FORGET cascade in the same transaction, recording at `lsn` the lexical
/// changes it leaves: the memory's statement documents, each fact it
/// tombstoned and each fact whose source list it shortened. Returns history
/// events for the caller to append at the committing WAL position.
#[cfg(target_os = "linux")]
pub fn cascade_space_forget(
    txn: &StatementWriteTransaction,
    payload: &ForgetPayload,
    lsn: u64,
    prior: SpaceMemoryState,
    timestamp_ns: u64,
    grace: ForgetGrace,
) -> Result<CascadeHistory, MetadataSinkError> {
    if prior == SpaceMemoryState::Absent {
        return Ok(CascadeHistory::new());
    }
    let scope = forget_scope(payload);
    let hard = payload.mode == ForgetMode::Hard;
    let source = txn
        .open_table(MEMORIES_TABLE)
        .map_err(transient)?
        .get(payload.memory_id.to_be_bytes())
        .map_err(transient)?
        .map(|row| row.value());
    if !source.is_some_and(|row| {
        row.memory_id_bytes == payload.memory_id.to_be_bytes()
            && row.namespace_id == scope.namespace_id
            && row.space_id_bytes == scope.space_id_bytes
            && !row.is_active()
            && (!hard || row.is_hard_forgotten())
    }) {
        return Err(MetadataSinkError::Corruption(
            "FORGET cascade requires its withdrawn source revision".into(),
        ));
    }
    if prior == SpaceMemoryState::Active || hard {
        SourceEvidence::withdraw(txn, scope, payload.memory_id, hard, timestamp_ns)
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
    }
    refile_session_memory(txn, payload.memory_id).map_err(transient)?;
    if prior == SpaceMemoryState::Active {
        crate::space_exchange::forget(txn, payload.memory_id)?;
    }
    if prior == SpaceMemoryState::Active || hard {
        crate::space_occurrence::forget(txn, payload.memory_id, hard)
            .map_err(source_cleanup_error)?;
    }
    let mut history = CascadeHistory::new();
    if let Some(transition) = SpaceForgetTransition::of(prior, hard) {
        let mut cascade = apply_source_forget(
            txn,
            scope,
            payload.memory_id,
            transition,
            timestamp_ns,
            grace,
        )?;
        let lsn = Lsn(lsn);
        let changes = std::iter::once(LexicalSubject::Source(payload.memory_id)).chain(
            cascade
                .statements_tombstoned
                .iter()
                .chain(&cascade.statements_evidence_dropped)
                .map(|&statement| LexicalSubject::Fact(statement)),
        );
        for subject in changes {
            track_lexical_change(txn, PendingLexicalChange::new(lsn, subject))
                .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        }
        cascade
            .history_events
            .entry(payload.memory_id)
            .or_default()
            .insert(
                0,
                memory_history_event(HistoryChange::Forgotten(payload.mode.into())),
            );
        history = cascade.history_events;
    }
    if hard {
        erase_source_derivation(txn, scope, payload.memory_id)?;
    }
    Ok(history)
}

#[cfg(target_os = "linux")]
/// Source withdrawal settles its rebuild ticket with the projection cascade.
fn apply_source_forget(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    source: MemoryId,
    transition: SpaceForgetTransition,
    timestamp_ns: u64,
    grace: ForgetGrace,
) -> Result<crate::SpaceForgetCascade, MetadataSinkError> {
    apply_space_forget_cascade(txn, scope, source, transition, timestamp_ns, grace)
        .map_err(|error| MetadataSinkError::Corruption(error.to_string()))
}

/// Permanently retire a source and its projections in its owner's mutation.
/// A hard retirement writes no undo, so no grace period applies.
#[cfg(target_os = "linux")]
pub fn purge_source_derivation(
    txn: &StatementWriteTransaction,
    row: &MemoryMetadata,
    timestamp_ns: u64,
) -> Result<(), MetadataSinkError> {
    let scope = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
    let source = row.memory_id();
    let identity = records_generation(txn, scope)?;
    SourceEvidence::withdraw(txn, scope, source, true, timestamp_ns).map_err(transient)?;
    crate::space_occurrence::forget(txn, source, true).map_err(transient)?;
    if identity.is_some() {
        let transition = if row.is_active() {
            SpaceForgetTransition::HardFromActive
        } else {
            SpaceForgetTransition::HardFromSoft
        };
        apply_source_forget(
            txn,
            scope,
            source,
            transition,
            timestamp_ns,
            ForgetGrace::DEFAULT,
        )?;
    }
    erase_source_derivation(txn, scope, source)
}

#[cfg(target_os = "linux")]
fn erase_source_derivation(
    txn: &redb::WriteTransaction,
    scope: RowScope,
    source: MemoryId,
) -> Result<(), MetadataSinkError> {
    crate::erase_derived_search_documents(txn, scope, source).map_err(source_cleanup_error)?;
    crate::space_derivation::discard_failed_derivation_receipt(txn, source)
        .map_err(source_cleanup_error)?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn source_cleanup_error(error: crate::SpaceDerivationError) -> MetadataSinkError {
    match error {
        crate::SpaceDerivationError::Corruption(_) => {
            MetadataSinkError::Corruption(error.to_string())
        }
        other => transient(other),
    }
}

fn lexical_replay_error(error: lexical_postings::LexicalPostingsError) -> MetadataSinkError {
    match error {
        lexical_postings::LexicalPostingsError::Storage(_) => transient(error),
        other => MetadataSinkError::Corruption(other.to_string()),
    }
}

#[cfg(target_os = "linux")]
fn records_generation(
    txn: &redb::WriteTransaction,
    scope: RowScope,
) -> Result<Option<brain_storage::SpaceIdentity>, MetadataSinkError> {
    let Some(identity) = crate::PublishedSpaceRecords::read_records_owner(txn)
        .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?
    else {
        return Ok(None);
    };
    if <[u8; 16]>::from(identity.space()) != scope.space_id_bytes {
        return Err(MetadataSinkError::Corruption(
            "source scope disagrees with records owner".into(),
        ));
    }
    Ok(Some(identity))
}

#[cfg(target_os = "linux")]
pub fn exchange_storage_error(error: impl std::fmt::Display) -> MetadataSinkError {
    transient(error)
}

impl MemoryReplay for MetadataDb {
    fn apply_encode(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &EncodePayload,
    ) -> Result<(), MetadataSinkError> {
        let paths = brain_storage::layout::SpacePaths::at(
            self.path().parent().expect("metadata has a directory"),
            p.space_id,
        );
        self.apply_encode_with_frames(lsn, timestamp_ns, p, &paths)
    }
}

impl MetadataDb {
    /// Replay an ENCODE into its row store and its space's vector frames.
    ///
    /// An existing memory row skips both the metadata writes and the frame append.
    /// Each new vector record seals a one-row frame; live writes may group rows
    /// per frame, and compaction may repack recovered frames. The frame and tip are
    /// synced before its pointer commits in the same transaction as the memory row.
    /// A crash after tip publication but before commit may leave an orphan frame.
    ///
    /// Missing subject or space keys skip the frame and pointer with a warning.
    /// The replayed row then has no vector. Key destruction is erasure's guarantee;
    /// existing sealed frame bytes remain until compaction.
    ///
    /// All frame I/O runs inline. Call during synchronous recovery with exclusive
    /// access to the space's frames; no executor or reactor is required.
    ///
    /// ```no_run
    /// # fn replay(
    /// #     db: &brain_metadata::MetadataDb,
    /// #     paths: &brain_storage::NamespacePaths,
    /// #     payload: &brain_storage::wal::payload::EncodePayload,
    /// # ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
    /// let space_paths = paths.space(payload.space_id);
    /// db.apply_encode_with_frames(1, payload.created_at_unix_nanos, payload, &space_paths)?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    /// Refuses malformed or unopenable payloads except for missing keys, and
    /// propagates storage failures. `paths` must belong to the record's space.
    pub fn apply_encode_with_frames(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &EncodePayload,
        paths: &brain_storage::layout::SpacePaths,
    ) -> Result<(), MetadataSinkError> {
        self.apply_encode_inner(lsn, timestamp_ns, p, paths)
    }

    fn apply_encode_inner(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &EncodePayload,
        frame_paths: &brain_storage::layout::SpacePaths,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db().begin_write().map_err(transient)?;
        let already_applied = {
            let table = wtxn.open_table(MEMORIES_TABLE).map_err(transient)?;
            let existing = table.get(&p.memory_id.to_be_bytes()).map_err(transient)?;
            existing.is_some()
        };
        // Preserve later changes to a committed row, including tombstones.
        if already_applied {
            tracing::warn!(
                target: "brain_metadata::recovery",
                lsn,
                skipped_id = ?p.memory_id,
                "replayed ENCODE already committed; skipping",
            );
        } else {
            self.apply_new_encode(
                &wtxn,
                lsn,
                timestamp_ns,
                p,
                EncodeTarget::Shard(frame_paths),
                None,
            )?;
            append_history(
                &wtxn,
                p.memory_id,
                timestamp_ns,
                lsn,
                &[memory_history_event(HistoryChange::Stored)],
                self.history_retention(),
            )
            .map_err(history_replay_error)?;
        }
        self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    fn apply_new_encode(
        &self,
        wtxn: &redb::WriteTransaction,
        lsn: u64,
        timestamp_ns: u64,
        p: &EncodePayload,
        target: EncodeTarget<'_>,
        expected_predecessor: Option<brain_core::MemoryId>,
    ) -> Result<(), MetadataSinkError> {
        let memory_id = p.memory_id;
        let slot_id = memory_id.slot();
        let slot_version = memory_id.version();
        if slot_version_has_advanced(wtxn, memory_id)? {
            return Err(MetadataSinkError::Corruption(
                "ENCODE source revision predates the recorded slot version".into(),
            ));
        }

        // Stamp the dedup back-reference on the memory row when the
        // originating ENCODE carries a preimage. Forget reads it to evict the
        // matching FINGERPRINTS entry in the same write txn.
        // The owning namespace rides the WAL Encode payload, so recovery
        // rebuilds the row under its real tenant — never the SYSTEM
        // fallback — and cross-tenant isolation survives a restart.
        // The subject and the tier come off the record, never from the
        // engine replaying it: a replay that re-derived either would
        // file the memory under whatever identity is connected now and
        // at whatever tier that identity may write — the two things the
        // record pins precisely so replay cannot decide them (I3).
        let mut mem = space_encode_memory_row(p, lsn)?;
        if let Some(predecessor) = expected_predecessor {
            apply_replacement(wtxn, predecessor, &mut mem)?;
        }
        // The dedup index digest, under the `(space, subject)`
        // partition's own MAC key (§4c r1), minted here when the
        // partition has none — a replay into a fresh store is that
        // partition's first indexed write.
        //
        // Replay rebuilds the row without a fingerprint entry when the
        // ENCODE has no content hash or its partition MAC key was destroyed.
        let held_keys = target.payload_keys(
            self,
            RowScope::from_bytes(p.namespace_id.raw(), p.space_id.into()),
        );
        let payload_keys = held_keys.as_ref().map(EncodeKeys::get);
        let row_subject = mem.subject();
        let fingerprint = match EncodeFingerprint::select(p) {
            EncodeFingerprint::Disabled => None,
            EncodeFingerprint::Keyed(preimage) => match ensure_dedup_mac(
                wtxn,
                payload_keys,
                p.namespace_id.raw(),
                p.space_id,
                row_subject,
            ) {
                Ok(mac) => {
                    let (digest, change) =
                        FingerprintChange::encode(p, mem.ingested_at, &preimage, &mac);
                    mem.content_hash = Some(digest);
                    Some(change)
                }
                Err(error) if target.requires_live_keys() => {
                    return Err(MetadataSinkError::Corruption(error.to_string()));
                }
                Err(e) => {
                    tracing::warn!(
                        target: "brain_metadata::recovery",
                        lsn,
                        memory_id = ?memory_id,
                        refusal = %e,
                        "replayed ENCODE rebuilt its memory row without its dedup \
                         index entry; the partition's key is gone",
                    );
                    None
                }
            },
        };

        let scope = RowScope::from_bytes(p.namespace_id.raw(), p.space_id.into());
        let payload_keying = MemoryKeying::of_row(scope, &mem)
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let sealed_text = decode_payload_in_scope(&p.sealed_text, scope)?;
        let opened_text = if target.requires_live_keys() || !mem.sealed_source_context().is_empty()
        {
            match crate::tables::memory_payload::open(
                payload_keys,
                &payload_keying,
                MemoryPayloadClass::Text,
                &sealed_text,
            ) {
                Ok(text) => Some(text),
                Err(MemoryPayloadError::NoSubjectKey | MemoryPayloadError::NoSpaceKey)
                    if !target.requires_live_keys() =>
                {
                    None
                }
                Err(error) => return Err(MetadataSinkError::Corruption(error.to_string())),
            }
        } else {
            None
        };
        let text = opened_text
            .as_ref()
            .map(|bytes| encode_text(bytes, p.text_len))
            .transpose()?;
        let source = text
            .map(|text| {
                open_encode_source_context(
                    payload_keys,
                    &payload_keying,
                    mem.sealed_source_context(),
                    text,
                )
            })
            .transpose()?
            .flatten();
        let mem = mem.with_said_at(source.as_ref());
        if MemoryVersion::write_head(
            wtxn,
            &mut wtxn.open_table(MEMORIES_TABLE).map_err(transient)?,
            &mem,
        )
        .map_err(transient)?
        {
            return Err(MetadataSinkError::Corruption(
                "new ENCODE found an existing source revision".into(),
            ));
        }
        let _work = record_transition(
            wtxn,
            &StatsBudget::PER_SPACE,
            None,
            Some(StatsImage::of(&mem)),
        )?;

        copy_encode_text(wtxn, memory_id, row_subject.is_some(), sealed_text)?;
        #[cfg(target_os = "linux")]
        if matches!(target, EncodeTarget::Published(..)) {
            GenerationTermSources::touch_memory(wtxn, scope, memory_id).map_err(transient)?;
        }
        if let (Some(lexical), Some(text)) = (target.lexical(), text) {
            lexical_postings::remove_memory(wtxn, memory_id).map_err(lexical_replay_error)?;
            lexical
                .file(
                    wtxn,
                    scope.namespace_id,
                    scope.space(),
                    memory_id,
                    text,
                    source.as_ref(),
                )
                .map_err(lexical_replay_error)?;
        }
        // idempotency — populated from the WAL payload so a retry
        // after restart with the same request_id returns the original
        // response bytes; mismatching params surface as Conflict.
        // Persist the replayed-from LSN so a post-restart retry can
        // chain `subscribe --start-lsn=lsn+1` against the same
        // durable position the original write reached.
        if matches!(target, EncodeTarget::Shard(_)) {
            let entry = IdempotencyEntry::new(
                response_kind::ENCODE,
                Some(memory_id.to_be_bytes()),
                p.response_payload.clone(),
                p.request_hash,
                timestamp_ns,
                lsn,
            );
            let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).map_err(transient)?;
            t.insert(&<[u8; 16]>::from(p.request_id), &entry)
                .map_err(transient)?;
        }

        // Publish the carried fingerprint so a later matching content lookup
        // can resolve this memory.
        if let Some(change) = fingerprint {
            change.apply(wtxn)?;
        }

        // edges
        if !p.edges.is_empty() {
            match target {
                #[cfg(target_os = "linux")]
                EncodeTarget::Published(pin, ..) => {
                    let writer = edge::ScopedEdgeWriter::new(
                        wtxn,
                        RowScope::new(p.namespace_id, p.space_id),
                        pin.identity(),
                    )
                    .map_err(super::edge::scoped_edge_replay_error)?;
                    for e in &p.edges {
                        writer
                            .link(
                                e.source,
                                e.kind,
                                e.target,
                                zero_disambiguator(),
                                &edge_payload_to_data(e, timestamp_ns),
                            )
                            .map_err(super::edge::scoped_edge_replay_error)?;
                    }
                }
                EncodeTarget::Shard(_) => {
                    let mut out = wtxn.open_table(EDGES_TABLE).map_err(transient)?;
                    let mut rev = wtxn.open_table(EDGES_REVERSE_TABLE).map_err(transient)?;
                    for e in &p.edges {
                        let data = edge_payload_to_data(e, timestamp_ns);
                        edge::link(
                            &mut out,
                            &mut rev,
                            e.source,
                            e.kind,
                            e.target,
                            zero_disambiguator(),
                            &data,
                        )
                        .map_err(transient)?;
                    }
                }
            }
        }

        // slot_versions — direct insert with the WAL-recorded version
        // (recovery replays the version verbatim; we don't use the
        // `increment` helper).
        {
            let mut t = wtxn.open_table(SLOT_VERSIONS_TABLE).map_err(transient)?;
            t.insert(&slot_id, &slot_version).map_err(transient)?;
        }

        // The timeline index is the durable predecessor surface for temporal
        // edges. Derive its coordinates from the stored row so encode and
        // forget use the same canonical key even if row construction evolves.
        {
            let key = space_timeline_key(
                mem.namespace_id,
                mem.space_id_bytes,
                mem.ingested_at,
                mem.session_id,
                mem.memory_id_bytes,
            );
            set_timeline_posting(wtxn, &key, true).map_err(transient)?;
        }
        if let Some(said_at) = SaidAtKey::of(&mem) {
            said_at.put(wtxn).map_err(transient)?;
        }

        // The space holds this memory from here until its row is deleted.
        memory_scope_index_put(
            wtxn,
            mem.namespace_id,
            mem.space_id_bytes,
            mem.memory_id_bytes,
        )
        .map_err(transient)?;

        // Shard replay resolves the frame under the current key state before
        // touching the registry, which can provision its space key.
        if matches!(target, EncodeTarget::Shard(_)) {
            self.append_encode_frame(wtxn, lsn, p, &payload_keying, target)?;
        }

        // Replay derives the record from the WAL. A rebuild can retain the
        // memory row when its payload key has been destroyed.
        {
            match crate::tables::memory_payload::put_artifact_sections(
                wtxn,
                payload_keys,
                &payload_keying,
                [ArtifactSectionData::Record(Some(encode_stage_record(
                    p,
                    &mem,
                    source.as_ref(),
                )))],
            ) {
                Ok(()) => {}
                Err(e @ crate::MemoryPayloadError::NoSubjectKey)
                    if !target.requires_live_keys() =>
                {
                    tracing::warn!(
                        target: "brain_metadata::recovery",
                        lsn,
                        memory_id = ?memory_id,
                        refusal = %e,
                        "replayed ENCODE rebuilt its memory row and copied its sealed text \
                         and embedding, but sealed no artifact record; the subject's \
                         key is gone",
                    );
                }
                Err(e @ crate::MemoryPayloadError::NoSpaceKey) if !target.requires_live_keys() => {
                    tracing::warn!(
                        target: "brain_metadata::recovery",
                        lsn,
                        memory_id = ?memory_id,
                        refusal = %e,
                        "replayed ENCODE rebuilt its memory row and copied its sealed text \
                         and embedding, but sealed no artifact record; the \
                         space-level payload key is gone",
                    );
                }
                Err(e) => return Err(MetadataSinkError::Corruption(e.to_string())),
            }
        }

        let extraction = {
            use crate::tables::space::{space_key, SPACES_TABLE};

            let spaces = wtxn.open_table(SPACES_TABLE).map_err(transient)?;
            let key = space_key(p.namespace_id.raw(), p.space_id.into());
            let row = spaces.get(&key).map_err(transient)?;
            row.map_or(brain_protocol::ExtractionMode::Enabled, |row| {
                row.value().extraction
            })
        };
        match extraction {
            brain_protocol::ExtractionMode::Enabled => {
                crate::extraction_queue_enqueue(wtxn, memory_id, timestamp_ns)
                    .map_err(transient)?;
            }
            brain_protocol::ExtractionMode::Disabled => {
                crate::space_derivation::skip_memory_extraction(wtxn, memory_id, timestamp_ns)
                    .map_err(transient)?;
            }
        }
        // A generation write's derived work is a keyed upsert committed in
        // this transaction, so the ack never outlives its work row. A memory
        // written without its vector waits for its embedding, whose record
        // queues its links; one written with its vector queues them now.
        if target.derives_links() {
            if p.sealed_vector.is_empty() {
                crate::memory_embed_enqueue(wtxn, memory_id, timestamp_ns).map_err(transient)?;
            } else {
                crate::link_queue_enqueue(wtxn, memory_id, timestamp_ns).map_err(transient)?;
            }
        }

        // Registry rows are created on first sight, and counts rise only
        // when the memory row comes into being in this transaction.
        // A write into a space whose key a purge destroyed provisions no
        // registry row and completes the boot: the record that purged the
        // space replays at its own, later LSN and takes the rest with it.
        let space_keys = if target.requires_live_keys() {
            &crate::registry::keys::RefuseSpaceKeys
        } else {
            self.space_keys()
        };
        match crate::registry::touch_on_write(
            wtxn,
            space_keys,
            p.namespace_id.raw(),
            p.space_id.into(),
            // The ENCODE WAL payload does not carry the human space
            // string; an implicit space's string is restored from its
            // own SpaceCreate record (if any). The registry is derived,
            // recomputable view state, so an empty string here is a
            // display-only gap the counter-reconcile worker can heal.
            "",
            p.session_id.raw(),
            p.created_at_unix_nanos,
            true,
        ) {
            Ok(()) => {}
            Err(e)
                if !target.requires_live_keys() && super::registry_rejection_is_replayable(&e) =>
            {
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    memory_id = ?memory_id,
                    refusal = %e,
                    "replayed ENCODE names a space whose key was destroyed; \
                     its registry rows are not provisioned",
                );
            }
            Err(e) => {
                return Err(MetadataSinkError::Corruption(format!(
                    "registry touch: {e}"
                )));
            }
        }
        #[cfg(target_os = "linux")]
        if matches!(target, EncodeTarget::Published(..)) {
            crate::space_exchange::append(wtxn, memory_id)?;
        }
        // Publish the frame only after all row and registry changes can stage.
        if target.requires_live_keys() {
            self.append_encode_frame(wtxn, lsn, p, &payload_keying, target)?;
        }
        Ok(())
    }

    fn append_encode_frame(
        &self,
        wtxn: &redb::WriteTransaction,
        lsn: u64,
        p: &EncodePayload,
        keying: &MemoryKeying,
        target: EncodeTarget<'_>,
    ) -> Result<(), MetadataSinkError> {
        if p.sealed_vector.is_empty() {
            return Ok(());
        }
        if p.vector_dims as usize != brain_core::VECTOR_DIM {
            return Err(MetadataSinkError::Corruption(format!(
                "WAL Encode record declares a {}-dimension embedding; this build stores {}",
                p.vector_dims,
                brain_core::VECTOR_DIM
            )));
        }
        let stored = decode_payload_in_scope(
            &p.sealed_vector,
            RowScope::from_bytes(p.namespace_id.raw(), p.space_id.into()),
        )?;
        let held_keys = target.payload_keys(
            self,
            RowScope::from_bytes(p.namespace_id.raw(), p.space_id.into()),
        );
        let plaintext = match crate::tables::memory_payload::open(
            held_keys.as_ref().map(EncodeKeys::get),
            keying,
            MemoryPayloadClass::Vector,
            &stored,
        ) {
            Ok(plaintext) => plaintext,
            Err(e @ (MemoryPayloadError::NoSubjectKey | MemoryPayloadError::NoSpaceKey))
                if !target.requires_live_keys() =>
            {
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    memory_id = ?p.memory_id,
                    refusal = %e,
                    "replayed ENCODE has no vector or pointer; the payload key is gone",
                );
                return Ok(());
            }
            Err(e) => return Err(MetadataSinkError::Corruption(e.to_string())),
        };
        if plaintext.len() != usize::from(p.vector_dims) * 4 {
            return Err(MetadataSinkError::Corruption(format!(
                "WAL Encode vector has {} bytes for {} dimensions",
                plaintext.len(),
                p.vector_dims,
            )));
        }
        let mut vector = [0.0; brain_core::VECTOR_DIM];
        let (lanes, _) = plaintext.as_chunks::<4>();
        for (value, bytes) in vector.iter_mut().zip(lanes) {
            *value = f32::from_le_bytes(*bytes);
        }
        let append = match target {
            EncodeTarget::Shard(paths) => {
                let expected = brain_storage::layout::SpacePaths::at(
                    self.path().parent().expect("metadata has a directory"),
                    p.space_id,
                );
                if paths.root() != expected.root() {
                    return Err(MetadataSinkError::Corruption(
                        "frame paths belong to another store".into(),
                    ));
                }
                crate::memory_frames::append_memory_frame(self, wtxn, p.memory_id, &vector)
            }
            #[cfg(target_os = "linux")]
            EncodeTarget::Published(generation, keys, _) => {
                let paths = generation.frame_paths().map_err(transient)?;
                crate::memory_frames::append_memory_frame_at(
                    wtxn,
                    &paths,
                    RowScope::from_bytes(p.namespace_id.raw(), p.space_id.into()),
                    keys,
                    p.memory_id,
                    &vector,
                )
            }
        };
        match append {
            Ok(()) => {}
            Err(e @ (MemoryPayloadError::NoSubjectKey | MemoryPayloadError::NoSpaceKey))
                if !target.requires_live_keys() =>
            {
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    memory_id = ?p.memory_id,
                    refusal = %e,
                    "replayed vector key was destroyed before sealing; no vector is published",
                );
                return Ok(());
            }
            Err(e) => return Err(transient(e)),
        }
        Ok(())
    }

    /// Tombstones `p`'s memory and records `p`'s request as answered.
    fn apply_forget_in_txn(
        &self,
        wtxn: &redb::WriteTransaction,
        lsn: u64,
        timestamp_ns: u64,
        p: &ForgetPayload,
    ) -> Result<SpaceMemoryState, MetadataSinkError> {
        let prior = self.forget_memory_in_txn(wtxn, lsn, timestamp_ns, p)?;
        let entry = forget_idempotency_entry(p.memory_id, timestamp_ns, lsn);
        let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).map_err(transient)?;
        t.insert(&<[u8; 16]>::from(p.request_id), &entry)
            .map_err(transient)?;
        Ok(prior)
    }

    /// Tombstones `p`'s memory, when the record's scope owns it, and answers
    /// its state before the FORGET. Writes no idempotency entry.
    pub fn forget_memory_in_txn(
        &self,
        wtxn: &redb::WriteTransaction,
        lsn: u64,
        timestamp_ns: u64,
        p: &ForgetPayload,
    ) -> Result<SpaceMemoryState, MetadataSinkError> {
        let key = p.memory_id.to_be_bytes();
        let mut prior = SpaceMemoryState::Absent;
        let transition = ForgetTransition {
            timestamp_ns,
            mode: p.mode,
        };
        let is_hard = transition.erases_payload();

        // Both modes clear ACTIVE, stamp tombstoned_at, and remove the
        // timeline and fingerprint entries. Hard forget also marks
        // HARD_FORGOTTEN and purges text, artifacts, source attribution, and
        // the stored embedding.
        // Capture the timeline/fingerprint coordinates while the row is in
        // hand so the follow-up index deletes run in this same write txn.
        struct RowCoords {
            namespace_id: u32,
            space_id_bytes: [u8; 16],
            ingested_at: u64,
            session_id: u64,
            memory_id_bytes: [u8; 16],
            fingerprint: Option<FingerprintChange>,
            encoded_at_lsn: u64,
            said_at: Option<SaidAtKey>,
            succession: crate::space_link::SuccessionMember,
        }
        let coords: Option<RowCoords> = {
            let mut t = wtxn.open_table(MEMORIES_TABLE).map_err(transient)?;
            let existing = t.get(&key).map_err(transient)?.map(|a| a.value());
            let owner = existing
                .as_ref()
                .map(|mem| RowScope::from_bytes(mem.namespace_id, mem.space_id_bytes));
            if names_another_tenants_row(owner, forget_scope(p)) {
                // A forget naming another tenant's memory is one the
                // write path answered as absent. Replay refuses it the
                // same way: the row stays exactly as its owner left it.
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    skipped_id = ?p.memory_id,
                    space_id = ?p.space_id,
                    namespace_id = p.namespace_id.raw(),
                    hard = is_hard,
                    refusal = "memory belongs to another tenant",
                    "replayed forget refused at write time; skipping",
                );
                None
            } else if let Some(mut mem) = existing {
                if mem.memory_id_bytes != key {
                    return Err(MetadataSinkError::Corruption(
                        "FORGET source does not match its stored row version".into(),
                    ));
                }
                let captured = RowCoords {
                    namespace_id: mem.namespace_id,
                    space_id_bytes: mem.space_id_bytes,
                    ingested_at: mem.ingested_at,
                    session_id: mem.session_id,
                    memory_id_bytes: mem.memory_id_bytes,
                    fingerprint: FingerprintChange::forget(&mem),
                    encoded_at_lsn: mem.encoded_at_lsn,
                    said_at: SaidAtKey::of(&mem),
                    succession: crate::space_link::SuccessionMember::of(&mem),
                };
                let was_active = mem.flags & flags::ACTIVE != 0;
                prior = if was_active {
                    SpaceMemoryState::Active
                } else if mem.flags & flags::HARD_FORGOTTEN != 0 {
                    SpaceMemoryState::HardForgotten
                } else {
                    SpaceMemoryState::SoftForgotten
                };
                let before = StatsImage::of(&mem);
                transition.apply(&mut mem);
                MemoryVersion::write_head(wtxn, &mut t, &mem).map_err(transient)?;
                drop(t);
                record_lifecycle_transition(wtxn, p.memory_id, before, was_active, &mem)?;
                if was_active {
                    crate::registry::tombstone_space_memory(
                        wtxn,
                        mem.namespace_id,
                        mem.space_id_bytes,
                    )
                    .map_err(transient)?;
                    crate::registry::tombstone_session_memory(
                        wtxn,
                        mem.namespace_id,
                        mem.space_id_bytes,
                        mem.session_id,
                    )
                    .map_err(transient)?;
                }
                Some(captured)
            } else {
                // A forget naming no row is one the write path refused:
                // the memory was never encoded. Replay reproduces that
                // refusal; the warning is the operator's only handle on
                // which write produced the record.
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    skipped_id = ?p.memory_id,
                    hard = is_hard,
                    refusal = "memory absent",
                    "replayed forget refused at write time; skipping",
                );
                None
            }
        };

        if let Some(c) = coords {
            // Drop the timeline-index entry — a tombstoned memory must not
            // surface as a temporal predecessor for future encodes.
            {
                let tkey = space_timeline_key(
                    c.namespace_id,
                    c.space_id_bytes,
                    c.ingested_at,
                    c.session_id,
                    c.memory_id_bytes,
                );
                set_timeline_posting(wtxn, &tkey, false).map_err(transient)?;
            }
            if let Some(said_at) = c.said_at {
                said_at.remove(wtxn).map_err(transient)?;
            }
            // Take the memory off its subject's event-time timelines: its
            // succession links go and its predecessor links to its successor.
            {
                let writer = super::edge::records_edge_writer(wtxn, forget_scope(p))?;
                crate::space_link::withdraw_from_succession(
                    wtxn,
                    writer.as_ref(),
                    &c.succession,
                    timestamp_ns,
                )
                .map_err(succession_replay_error)?;
            }

            // Evict the dedup FINGERPRINTS row in the same txn as the
            // tombstone so a re-encode of the same text can't fold into
            // the dead memory. Live apply evicts it for both soft and hard
            // FORGET, so recovery does too.
            if let Some(change) = c.fingerprint {
                change.apply(wtxn)?;
            }

            #[cfg(target_os = "linux")]
            if prior == SpaceMemoryState::Active {
                GenerationTermSources::touch_memory(wtxn, forget_scope(p), p.memory_id)
                    .map_err(transient)?;
            }
            match (p.mode, prior) {
                (ForgetMode::Hard, _) => {
                    lexical_postings::remove_memory(wtxn, p.memory_id)
                        .map_err(lexical_replay_error)?;
                }
                (ForgetMode::Soft, SpaceMemoryState::Active) => {
                    lexical_postings::soft_forget_memory(wtxn, p.memory_id, c.encoded_at_lsn)
                        .map_err(lexical_replay_error)?;
                }
                (ForgetMode::Soft, _) => {}
            }

            // Hard FORGET removes text, artifacts, source attribution, the write identity,
            // and the vector pointer.
            // Sealed frame bytes remain until compaction. Soft FORGET retains
            // the pointer until slot reclamation after grace.
            if is_hard {
                {
                    let mut t = wtxn.open_table(TEXTS_TABLE).map_err(transient)?;
                    let _ = t.remove(&key).map_err(transient)?;
                }
                remove_artifacts(wtxn, p.memory_id).map_err(transient)?;
                purge_memory_source(wtxn, p.memory_id).map_err(transient)?;
                erase_memory_from_journal(wtxn, p.memory_id).map_err(transient)?;
                remove_memory_write_identity(wtxn, p.memory_id).map_err(transient)?;
                memory_vector_pointer_remove(wtxn, p.memory_id).map_err(transient)?;
            }
        }

        Ok(prior)
    }

    fn apply_space_transaction_link(
        transaction: &redb::WriteTransaction,
        identity: brain_storage::SpaceIdentity,
        timestamp_ns: u64,
        payload: &brain_storage::wal::payload::LinkPayload,
        history: &mut HashMap<MemoryId, Vec<HistoryEvent>>,
    ) -> Result<(), MetadataSinkError> {
        let scope = RowScope::from_bytes(payload.namespace_id.raw(), payload.space_id.into());
        if MetadataDb::names_space_transaction_foreign_memory(
            transaction,
            payload.source,
            payload.target,
            scope,
        )? {
            return Ok(());
        }
        let data = crate::tables::edge::client_edge_data(
            payload.weight,
            payload.origin as u8,
            timestamp_ns,
        );
        collect_link_history(
            transaction,
            payload.source,
            payload.target,
            payload.edge_kind,
            false,
            history,
        )?;
        edge::ScopedEdgeWriter::new(transaction, scope, identity)
            .map_err(super::edge::scoped_edge_replay_error)?
            .link(
                payload.source,
                payload.edge_kind,
                payload.target,
                crate::tables::edge::zero_disambiguator(),
                &data,
            )
            .map_err(super::edge::scoped_edge_replay_error)?;
        Ok(())
    }

    fn apply_space_transaction_unlink(
        transaction: &redb::WriteTransaction,
        identity: brain_storage::SpaceIdentity,
        payload: &brain_storage::wal::payload::UnlinkPayload,
        history: &mut HashMap<MemoryId, Vec<HistoryEvent>>,
    ) -> Result<(), MetadataSinkError> {
        let scope = RowScope::from_bytes(payload.namespace_id.raw(), payload.space_id.into());
        if MetadataDb::names_space_transaction_foreign_memory(
            transaction,
            payload.source,
            payload.target,
            scope,
        )? {
            return Ok(());
        }
        collect_link_history(
            transaction,
            payload.source,
            payload.target,
            payload.edge_kind,
            true,
            history,
        )?;
        edge::ScopedEdgeWriter::new(transaction, scope, identity)
            .map_err(super::edge::scoped_edge_replay_error)?
            .unlink(
                payload.source,
                payload.edge_kind,
                payload.target,
                crate::tables::edge::zero_disambiguator(),
            )
            .map_err(super::edge::scoped_edge_replay_error)?;
        Ok(())
    }

    fn names_space_transaction_foreign_memory(
        transaction: &redb::WriteTransaction,
        source: brain_core::NodeRef,
        target: brain_core::NodeRef,
        scope: RowScope,
    ) -> Result<bool, MetadataSinkError> {
        let rows = transaction.open_table(MEMORIES_TABLE).map_err(transient)?;
        for endpoint in [source, target] {
            if let brain_core::NodeRef::Memory(memory_id) = endpoint {
                let owner = rows
                    .get(memory_id.to_be_bytes())
                    .map_err(transient)?
                    .map(|row| {
                        let row = row.value();
                        RowScope::from_bytes(row.namespace_id, row.space_id_bytes)
                    });
                if names_another_tenants_row(owner, scope) {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Re-activate a soft-forgotten memory owned by the record's scope and
    /// return the lexical postings its soft FORGET archived to the corpus.
    /// Queue the restored memory in the same transaction on link-deriving targets.
    /// Returns `true` only when the row went from soft-forgotten to active.
    fn apply_restore_in_txn(
        wtxn: &redb::WriteTransaction,
        lsn: u64,
        timestamp_ns: u64,
        p: &RestorePayload,
        derives_links: bool,
    ) -> Result<bool, MetadataSinkError> {
        let mut restored = false;
        {
            let key = p.memory_id.to_be_bytes();

            // Invert exactly what the soft-FORGET redb end-state produced
            // (see `forget_memory_in_txn`): re-set ACTIVE, drop `tombstoned_at`,
            // re-insert the timeline-index entry, and re-insert the dedup
            // FINGERPRINTS row exactly as the ENCODE wrote it. All of these
            // are idempotent, so a replay or a second restore of the same
            // memory changes nothing.
            //
            // A hard-forgotten row is never the subject of a restore
            // request (hard forget is irreversible and purges the text +
            // artifact), so if we ever see one here we leave it untouched:
            // resurrecting the flags over purged data would be a zombie.
            struct RowCoords {
                namespace_id: u32,
                space_id_bytes: [u8; 16],
                ingested_at: u64,
                session_id: u64,
                memory_id_bytes: [u8; 16],
                subject: Option<crate::tables::entity_mention::SubjectId>,
                content_hash: Option<[u8; 32]>,
                encoded_at_lsn: u64,
                said_at: Option<SaidAtKey>,
            }
            let coords: Option<RowCoords> = {
                let mut t = wtxn.open_table(MEMORIES_TABLE).map_err(transient)?;
                let existing = t.get(&key).map_err(transient)?.map(|a| a.value());
                let owner = existing
                    .as_ref()
                    .map(|mem| RowScope::from_bytes(mem.namespace_id, mem.space_id_bytes));
                match existing {
                    // A restore naming another tenant's memory is one the
                    // write path answered as absent. Replay refuses it the
                    // same way: a forgotten memory stays forgotten unless
                    // its own tenant asked for it back.
                    Some(_) if names_another_tenants_row(owner, restore_scope(p)) => {
                        tracing::warn!(
                            target: "brain_metadata::recovery",
                            lsn,
                            skipped_id = ?p.memory_id,
                            space_id = ?p.space_id,
                            namespace_id = p.namespace_id.raw(),
                            refusal = "memory belongs to another tenant",
                            "replayed restore refused at write time; skipping",
                        );
                        None
                    }
                    Some(mut mem) if mem.flags & flags::HARD_FORGOTTEN == 0 => {
                        if mem.memory_id_bytes != key {
                            return Err(MetadataSinkError::Corruption(
                                "RESTORE source does not match its stored row version".into(),
                            ));
                        }
                        let captured = RowCoords {
                            namespace_id: mem.namespace_id,
                            space_id_bytes: mem.space_id_bytes,
                            ingested_at: mem.ingested_at,
                            session_id: mem.session_id,
                            memory_id_bytes: mem.memory_id_bytes,
                            subject: mem.subject(),
                            content_hash: mem
                                .content_hash
                                .filter(|_| mem.superseded_by().is_none()),
                            encoded_at_lsn: mem.encoded_at_lsn,
                            said_at: SaidAtKey::of(&mem),
                        };
                        let was_active = mem.flags & flags::ACTIVE != 0;
                        restored = !was_active;
                        let before = StatsImage::of(&mem);
                        mem.flags |= flags::ACTIVE;
                        mem.tombstoned_at_unix_nanos = None;
                        MemoryVersion::write_head(wtxn, &mut t, &mem).map_err(transient)?;
                        drop(t);
                        record_lifecycle_transition(wtxn, p.memory_id, before, was_active, &mem)?;
                        if !was_active {
                            crate::registry::restore_space_memory(
                                wtxn,
                                mem.namespace_id,
                                mem.space_id_bytes,
                            )
                            .map_err(transient)?;
                            crate::registry::restore_session_memory(
                                wtxn,
                                mem.namespace_id,
                                mem.space_id_bytes,
                                mem.session_id,
                                mem.ingested_at,
                            )
                            .map_err(transient)?;
                        }
                        Some(captured)
                    }
                    // A hard-forgotten row stays untouched: the restore is a
                    // no-op over purged data, not a refusal.
                    Some(_) => None,
                    None => {
                        // A restore naming no row is one the write path
                        // refused, and replay reproduces the refusal.
                        tracing::warn!(
                            target: "brain_metadata::recovery",
                            lsn,
                            skipped_id = ?p.memory_id,
                            refusal = "memory absent",
                            "replayed restore refused at write time; skipping",
                        );
                        None
                    }
                }
            };

            if let Some(c) = coords {
                if restored {
                    #[cfg(target_os = "linux")]
                    GenerationTermSources::touch_memory(wtxn, restore_scope(p), p.memory_id)
                        .map_err(transient)?;
                    lexical_postings::restore_memory(wtxn, p.memory_id, c.encoded_at_lsn)
                        .map_err(lexical_replay_error)?;
                }
                // Re-insert the timeline-index entry so the restored memory
                // is once again a temporal predecessor for future encodes.
                {
                    let tkey = space_timeline_key(
                        c.namespace_id,
                        c.space_id_bytes,
                        c.ingested_at,
                        c.session_id,
                        c.memory_id_bytes,
                    );
                    set_timeline_posting(wtxn, &tkey, true).map_err(transient)?;
                }
                if let Some(said_at) = c.said_at {
                    said_at.put(wtxn).map_err(transient)?;
                }

                // Restore the dedup FINGERPRINTS row the forget evicted, so a
                // re-encode of the same text once again folds onto this
                // memory. The row is present only when the original ENCODE
                // carried a content hash.
                if let Some(digest) = c.content_hash {
                    let fp_key = fingerprint_key(
                        brain_core::SpaceId::from(c.space_id_bytes),
                        c.subject,
                        &digest,
                    );
                    let entry = FingerprintEntry::new(p.memory_id, c.ingested_at);
                    let mut t = wtxn.open_table(FINGERPRINTS_TABLE).map_err(transient)?;
                    t.insert(&fp_key, &entry).map_err(transient)?;
                }
            }

            // Idempotency entry.
            {
                let entry = IdempotencyEntry::new(
                    response_kind::RESTORE,
                    Some(key),
                    Vec::new(),
                    [0u8; 32],
                    timestamp_ns,
                    lsn,
                );
                let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).map_err(transient)?;
                t.insert(&<[u8; 16]>::from(p.request_id), &entry)
                    .map_err(transient)?;
            }
        }
        if restored && derives_links {
            crate::link_queue_enqueue(wtxn, p.memory_id, timestamp_ns).map_err(transient)?;
        }
        Ok(restored)
    }
}

/// A storage fault stays transient; a malformed succession row or a refused
/// edge write is corruption.
fn succession_replay_error(error: crate::space_link::SpaceLinkError) -> MetadataSinkError {
    use crate::space_link::SpaceLinkError;
    match error {
        SpaceLinkError::Table(cause) => transient(cause),
        SpaceLinkError::Storage(redb::StorageError::Corrupted(detail)) => {
            MetadataSinkError::Corruption(detail)
        }
        SpaceLinkError::Storage(cause) => transient(cause),
        SpaceLinkError::Commit(cause) => transient(cause),
        other => MetadataSinkError::Corruption(other.to_string()),
    }
}

fn record_lifecycle_transition(
    txn: &redb::WriteTransaction,
    memory: brain_core::MemoryId,
    before: StatsImage,
    was_active: bool,
    row: &MemoryMetadata,
) -> Result<(), MetadataSinkError> {
    record_transition(
        txn,
        &StatsBudget::PER_SPACE,
        Some(before),
        Some(StatsImage::of(row)),
    )?;
    let visible = row.is_active();
    if was_active == visible {
        return Ok(());
    }

    let scope = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
    if let Some(writer) = super::edge::records_edge_writer(txn, scope)? {
        writer
            .refresh_memory_link_visibility(memory)
            .map_err(super::edge::scoped_edge_replay_error)?;
    }
    Ok(())
}

/// The `(namespace, space)` scope of the grouped forget member: the scope
/// the write ran under. A forget reaches only the memories that scope owns.
///
/// Both halves are load-bearing. A space id is unique only inside its
/// namespace — the `spaces` registry is keyed on the pair, and the all-zero
/// base space is byte-identical in every namespace — so a space compared
/// alone would let one tenant's forget retire another tenant's memory.
fn forget_scope(p: &ForgetPayload) -> RowScope {
    RowScope::from_bytes(p.namespace_id.raw(), <[u8; 16]>::from(p.space_id))
}

/// The `(namespace, space)` scope of the grouped restore member.
fn restore_scope(p: &RestorePayload) -> RowScope {
    RowScope::from_bytes(p.namespace_id.raw(), <[u8; 16]>::from(p.space_id))
}

fn load_predecessor(
    rows: &impl ReadableTable<[u8; 16], MemoryMetadata>,
    scope: RowScope,
    id: brain_core::MemoryId,
) -> Result<MemoryMetadata, MetadataSinkError> {
    rows.get(id.to_be_bytes())
        .map_err(transient)?
        .map(|row| row.value())
        .filter(|row| {
            row.memory_id() == id
                && row.namespace_id == scope.namespace_id
                && row.space_id_bytes == scope.space_id_bytes
        })
        .ok_or(MetadataSinkError::PredecessorNotFound(id))
}

#[cfg(target_os = "linux")]
fn require_successor(
    rows: &impl ReadableTable<[u8; 16], MemoryMetadata>,
    scope: RowScope,
    predecessor: MemoryId,
    replacement: MemoryId,
) -> Result<(), MetadataSinkError> {
    let previous = load_predecessor(rows, scope, predecessor)?;
    if previous.superseded_by() != Some(replacement) {
        return Err(MetadataSinkError::Corruption(
            "committed ENCODE successor pointer differs from the WAL".into(),
        ));
    }
    Ok(())
}

fn apply_replacement(
    wtxn: &redb::WriteTransaction,
    id: brain_core::MemoryId,
    replacement: &mut MemoryMetadata,
) -> Result<(), MetadataSinkError> {
    let mut rows = wtxn.open_table(MEMORIES_TABLE).map_err(transient)?;
    let scope = RowScope::new(replacement.namespace(), replacement.space_id());
    let mut predecessor = load_predecessor(&rows, scope, id)?;
    let before = StatsImage::of(&predecessor);
    if !predecessor.link_replacement(replacement) {
        return Err(
            if predecessor.is_tombstoned() || predecessor.is_hard_forgotten() {
                MetadataSinkError::PredecessorForgotten(id)
            } else {
                MetadataSinkError::PredecessorConflict(id)
            },
        );
    }
    MemoryVersion::write_head(wtxn, &mut rows, &predecessor).map_err(transient)?;
    drop(rows);
    record_transition(
        wtxn,
        &StatsBudget::PER_SPACE,
        Some(before),
        Some(StatsImage::of(&predecessor)),
    )?;
    if let Some(change) = FingerprintChange::forget(&predecessor) {
        change.apply(wtxn)?;
    }
    #[cfg(target_os = "linux")]
    GenerationTermSources::touch_memory(wtxn, scope, id).map_err(transient)?;
    crate::tables::lexical_postings::remove_memory(wtxn, id)
        .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
    Ok(())
}

fn memory_history_event(change: HistoryChange) -> HistoryEvent {
    HistoryEvent {
        change,
        by_memory: None,
        actor: None,
    }
}

pub fn history_replay_error(error: HistoryStoreError) -> MetadataSinkError {
    match error {
        HistoryStoreError::Table(_) | HistoryStoreError::Storage(_) => transient(error),
        other => MetadataSinkError::Corruption(other.to_string()),
    }
}

/// Captures the state of a logical memory link before its rows are written.
pub fn collect_link_history(
    txn: &redb::WriteTransaction,
    source: brain_core::NodeRef,
    target: brain_core::NodeRef,
    kind: brain_core::EdgeKindRef,
    unlink: bool,
    history: &mut HashMap<MemoryId, Vec<HistoryEvent>>,
) -> Result<(), MetadataSinkError> {
    use brain_core::{EdgeOrigin, NodeRef};

    let (NodeRef::Memory(source_id), NodeRef::Memory(target_id)) = (source, target) else {
        return Ok(());
    };
    let table = txn.open_table(EDGES_TABLE).map_err(transient)?;
    let key = edge::EdgeKey {
        from: source,
        to: target,
        kind,
        disambiguator: zero_disambiguator(),
    };
    let before = table
        .get(key.encode().as_slice())
        .map_err(transient)?
        .map(|value| {
            let data = value.value();
            let origin = match data.origin {
                edge::origin::EXPLICIT => EdgeOrigin::Explicit,
                edge::origin::AUTO_DERIVED => EdgeOrigin::AutoDerived,
                _ => {
                    return Err(MetadataSinkError::Corruption(
                        "invalid memory link origin".into(),
                    ))
                }
            };
            Ok(HistoryLinkState {
                weight: data.weight,
                origin,
                created_at: data.created_at_unix_nanos,
                valid_from: None,
                valid_to: None,
            })
        })
        .transpose()?;
    let link = HistoryLinkKey {
        source: source_id,
        target: target_id,
        kind,
    };
    let change = if unlink {
        let Some(before) = before else { return Ok(()) };
        HistoryChange::Unlinked { link, before }
    } else {
        HistoryChange::Linked { link, before }
    };
    crate::space_link::LinkHistory::record_endpoints(link, change, |memory, event| {
        history.entry(memory).or_default().push(event);
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::entity_mention::InMemoryEntityKeys;
    use crate::tables::vector_pointer::{
        memory_vector_pointer_get, memory_vector_pointer_put, SealedUnder, VectorPointer,
    };
    use brain_core::TxnId;
    use brain_core::{MemoryId, MemoryKind, NamespaceId, RequestId, SessionId, SpaceId};
    use brain_storage::wal::payload::{
        EncodePayload, SpaceEncodePayload, SpaceTransactionOperation, SpaceTransactionPayload,
    };
    use brain_storage::wal::{payload::ForgetReason, Lsn};
    use brain_storage::{NamespaceUuid, SpaceIdentity};

    #[cfg(target_os = "linux")]
    fn assert_replayed_encode_with_missing_row(reclaimed: bool) {
        use crate::space_txn_receipt::MAX_SPACE_TXN_RECEIPTS;
        use brain_storage::wal::payload::ReclaimPayload;

        let namespace = NamespaceId(7);
        let (_root, db, pin, active) = published_link_replay::open_records(0);
        let identity = pin.identity();
        let scope = RowScope::new(namespace, identity.space());
        let keys = InMemoryEntityKeys::new([9; 32]);
        let [standalone_id, member_id] =
            [1, 2].map(|slot| MemoryId::pack(namespace.raw(), slot, 1));
        let encode = |id, request| {
            let sealed = seal_encode_payloads(Some(&keys), scope, id, None, "text", &[]).unwrap();
            let mut body = fingerprint_test_body(id, namespace, identity.space(), request, [0; 32]);
            body.content_hash = None;
            body.sealed_text = sealed.sealed_text;
            body.text_len = sealed.text_len;
            SpaceEncodePayload::new(identity, body.request_id, body).unwrap()
        };
        let record = encode(standalone_id, 14);
        let group = SpaceTransactionPayload::new(
            identity,
            TxnId(uuid::Uuid::from_bytes([17; 16])),
            vec![encode(member_id, 15)],
        )
        .unwrap();
        let apply_record =
            || pin.commit_space_encode_with_keys(&db, namespace, active, Lsn(42), &record, &keys);
        let apply_group = || {
            pin.commit_space_transaction_with_keys(&db, namespace, active, Lsn(43), &group, &keys)
        };
        let committed_record = apply_record().unwrap();
        let committed_group = apply_group().unwrap();

        for (lsn, id) in [(44, standalone_id), (45, member_id)] {
            if reclaimed {
                db.apply_reclaim(
                    lsn,
                    &ReclaimPayload {
                        slot_id: id.slot(),
                        old_version: id.version(),
                        new_version: id.version() + 1,
                        memory_id: id,
                        at_unix_nanos: 100,
                    },
                )
                .unwrap();
            } else {
                let write = db.write_txn().unwrap();
                assert!(write
                    .open_table(MEMORIES_TABLE)
                    .unwrap()
                    .remove(id.to_be_bytes())
                    .unwrap()
                    .is_some());
                write.commit().unwrap();
            }
        }

        let standalone = apply_record();
        let transaction = apply_group();
        if reclaimed {
            assert_eq!(standalone.unwrap(), committed_record);
            assert_eq!(transaction.unwrap(), committed_group);
        } else {
            assert!(
                matches!(standalone, Err(MetadataSinkError::Corruption(message))
                if message == "scoped ENCODE memory row and committed receipt disagree")
            );
            assert!(
                matches!(transaction, Err(MetadataSinkError::Corruption(message))
                if message == "space transaction receipt and memory row disagree")
            );
        }
        let assert_rows_absent = || {
            let read = db.read_txn().unwrap();
            let rows = read.open_table(MEMORIES_TABLE).unwrap();
            for id in [standalone_id, member_id] {
                assert!(rows.get(id.to_be_bytes()).unwrap().is_none());
            }
        };
        assert_rows_absent();

        let write = db.write_txn().unwrap();
        for index in 0..MAX_SPACE_TXN_RECEIPTS {
            let newer = SpaceTxnReceipt::new(
                identity,
                TxnId(uuid::Uuid::from_u128(index as u128 + 1)),
                [0xB2; 32],
                Lsn(46 + index as u64),
                100,
                0,
            )
            .unwrap();
            insert_space_txn_receipt(&write, newer).unwrap();
        }
        write.commit().unwrap();
        assert!(
            read_space_txn_receipt_for_repair(
                &db.read_txn().unwrap(),
                identity,
                group.transaction_id()
            )
            .unwrap()
            .is_none(),
            "the original transaction receipt must be evicted before replay"
        );

        let evicted_transaction = apply_group();
        if reclaimed {
            assert_eq!(evicted_transaction.unwrap(), committed_group);
        } else {
            assert!(
                matches!(evicted_transaction, Err(MetadataSinkError::Corruption(message))
                if message == "space transaction receipt and memory row disagree")
            );
        }
        assert_rows_absent();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn replayed_encode_of_a_reclaimed_memory_is_already_applied() {
        assert_replayed_encode_with_missing_row(true);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn replayed_encode_with_a_missing_row_and_no_reclaim_is_corruption() {
        assert_replayed_encode_with_missing_row(false);
    }

    fn seed_forget(db: &MetadataDb, lsn: u64, at: u64, payload: &ForgetPayload) {
        let txn = db.write_txn().unwrap();
        db.apply_forget_in_txn(&txn, lsn, at, payload).unwrap();
        txn.commit().unwrap();
    }

    fn seed_restore(db: &MetadataDb, lsn: u64, at: u64, payload: &RestorePayload) {
        let txn = db.write_txn().unwrap();
        MetadataDb::apply_restore_in_txn(&txn, lsn, at, payload, false).unwrap();
        txn.commit().unwrap();
    }

    fn repair_forget_fixture() -> (
        tempfile::TempDir,
        MetadataDb,
        MemoryId,
        NamespaceId,
        SpaceIdentity,
        SpaceTransactionPayload,
    ) {
        repair_forget_fixture_with_mode(ForgetMode::Hard)
    }

    fn fingerprint_test_body(
        memory_id: MemoryId,
        namespace: NamespaceId,
        space: SpaceId,
        request: u8,
        content_hash: [u8; 32],
    ) -> EncodePayload {
        EncodePayload {
            sealed_source_context: Vec::new(),
            memory_id,
            request_id: RequestId::from([request; 16]),
            space_id: space,
            namespace_id: namespace,
            session_id: SessionId::from(1),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: [0; 16],
            sealed_text: vec![1],
            text_len: 1,
            sealed_vector: Vec::new(),
            vector_dims: 0,
            edges: Vec::new(),
            request_hash: [request; 32],
            response_payload: Vec::new(),
            content_hash: Some(content_hash),
            created_at_unix_nanos: 10 + u64::from(request),
            subject: None,
            tier: 0,
        }
    }

    fn fingerprint_test_identity() -> (NamespaceId, SpaceId, SpaceIdentity) {
        let namespace = NamespaceId::from(1u32);
        let space = SpaceId::from([1; 16]);
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes([2; 16]),
            space,
            uuid::Uuid::from_bytes([3; 16]),
        )
        .unwrap();
        (namespace, space, identity)
    }

    const ONE_DAY: std::time::Duration = std::time::Duration::from_secs(86_400);

    fn seed_statement_with_evidence(
        db: &MetadataDb,
        scope: RowScope,
        session_id: SessionId,
        subject_id: MemoryId,
        memory_id: MemoryId,
        created_at: u64,
    ) {
        use crate::schema::predicate::predicate_intern;
        use crate::statement::{evidence::pack_evidence_ids, statement_create};
        use crate::tables::scope::DeclScope;
        use brain_core::{
            ExtractorId, Polarity, SourceGroup, Statement, StatementId, StatementKind,
            StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
        };

        let txn = db.statement_write_txn().unwrap();
        let predicate = predicate_intern(
            &txn,
            DeclScope::space("fixture", scope.space_id_bytes),
            "color",
            Some(StatementKind::Fact),
            2,
            0,
            "",
            false,
            created_at,
        )
        .unwrap();
        let evidence = pack_evidence_ids(
            &txn,
            scope,
            vec![memory_id],
            SourceGroup::from_group_id(1),
            0.9,
            created_at,
            ExtractorId::from(0),
        )
        .unwrap();
        let statement = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Memory(subject_id),
            predicate,
            StatementObject::Value(StatementValue::Text("blue".into())),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.9,
            evidence,
            ExtractorId::from(0),
            created_at,
            1,
        );
        statement_create(&txn, scope, session_id, &statement, created_at).unwrap();
        txn.commit().unwrap();
    }

    fn assert_one_day_undo_rows(
        db: &MetadataDb,
        scope: RowScope,
        memory_id: MemoryId,
        forgot_at: u64,
    ) {
        use crate::tables::forget_undo::{forget_undo_memory_bounds, FORGET_UNDO_LOG_TABLE};

        let read = db.read_txn().unwrap();
        let table = read.open_table(FORGET_UNDO_LOG_TABLE).unwrap();
        let (low, high) = forget_undo_memory_bounds(scope, memory_id.to_be_bytes());
        let mut rows = table.range(low..=high).unwrap().peekable();
        assert!(
            rows.peek().is_some(),
            "soft forget replay must journal undo rows"
        );
        for row in rows {
            let (_, undo) = row.unwrap();
            assert_eq!(
                undo.value().grace_expiry_unix_nanos,
                forgot_at + ONE_DAY.as_nanos() as u64
            );
        }
    }

    #[cfg(target_os = "linux")]
    mod published_link_replay {
        use super::*;
        use crate::{
            GenerationKeyState, GenerationRootKeys, SpacePlacements, SpaceProvisionOutcome,
            SpacePublicationContinuation, StagedSpaceRegistration,
        };
        use brain_core::{EdgeKind, EdgeKindRef, EdgeOrigin, NodeRef};
        use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
        use brain_storage::wal::payload::{EdgePayload, LinkPayload, UnlinkPayload};
        use brain_storage::{NamespaceCatalog, SpaceGenerationPaths};
        use std::num::{NonZeroU64, NonZeroUsize};
        use std::sync::Arc;

        const NAMESPACE: NamespaceId = NamespaceId(7);
        const CACHE: NonZeroUsize = NonZeroUsize::new(1024 * 1024).unwrap();
        const KIND: EdgeKindRef = EdgeKindRef::Builtin(EdgeKind::SimilarTo);

        pub fn open_records(
            seeded: u64,
        ) -> (
            tempfile::TempDir,
            MetadataDb,
            PublishedSpaceRecords,
            SpacePlacement,
        ) {
            let root = tempfile::tempdir().unwrap();
            let catalog =
                NamespaceCatalog::reconcile(root.path(), &[(NAMESPACE.raw(), "fixture".into())])
                    .unwrap();
            let paths = catalog.lookup(NAMESPACE).unwrap();
            std::fs::create_dir_all(paths.root()).unwrap();
            let control = MetadataDb::open(paths.metadata_db()).unwrap();
            let limit = NonZeroU64::MIN;
            SpacePlacements::new(control.db(), paths.uuid(), limit)
                .unwrap()
                .initialize()
                .unwrap();
            let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
            let signer = LogSigner::generate().unwrap();
            let mut custody = GenerationKeystore::create(
                &root.path().join("custody"),
                Arc::new(MemoryReplica::new()),
                signer.verifier(),
            )
            .unwrap();
            let active = {
                let mut publication = SpacePublicationContinuation::new(
                    &control,
                    &catalog,
                    NAMESPACE,
                    &mut custody,
                    &ring,
                    CACHE,
                    limit,
                )
                .unwrap();
                let registration = StagedSpaceRegistration::new(
                    paths.uuid(),
                    SpaceId::from([7; 16]),
                    [4; 16],
                    19,
                    "fixture".into(),
                    None,
                )
                .unwrap();
                let SpaceProvisionOutcome::Published(receipt) =
                    publication.provision_first(registration).unwrap()
                else {
                    panic!("fixture must publish its generation");
                };
                publication
                    .active_after_publication(receipt)
                    .unwrap()
                    .placement()
            };
            let identity = active.intent().identity();
            let generation = SpaceGenerationPaths::new(root.path(), &paths, identity).unwrap();
            let GenerationKeyState::Live(snapshot) =
                GenerationRootKeys::new(identity, &mut custody, &ring)
                    .unwrap()
                    .lookup_existing()
                    .unwrap()
            else {
                panic!("published fixture must have a live root");
            };
            let (db, pin) = PublishedSpaceRecords::pin(&generation, active, snapshot)
                .unwrap()
                .open_for_replay(CACHE)
                .unwrap();
            let write = db.statement_write_txn().unwrap();
            for slot in 1..=seeded {
                crate::test_support::write_memory(
                    &write,
                    RowScope::new(NAMESPACE, identity.space()),
                    memory(slot),
                )
                .unwrap();
            }
            write.commit().unwrap();
            (root, db, pin, active)
        }

        fn memory(slot: u64) -> MemoryId {
            MemoryId::pack(NAMESPACE.raw(), slot, 1)
        }

        #[cfg(not(miri))]
        mod generation_term_tests;
        mod reclaim_member_namespace_tests;

        fn reclaim_group(
            identity: SpaceIdentity,
            tombstones: &[(MemoryId, u64)],
        ) -> SpaceTransactionPayload {
            let decision = ForgetGrace::DEFAULT.as_nanos() + 1_000;
            let members = tombstones
                .iter()
                .zip(60u8..)
                .map(|(&(id, tombstoned_at), request)| {
                    SpaceTransactionOperation::reclaim(
                        NAMESPACE,
                        identity.space(),
                        id,
                        tombstoned_at,
                        RequestId::from([request; 16]),
                        [request; 32],
                        decision,
                    )
                    .unwrap()
                })
                .collect();
            SpaceTransactionPayload::new_group(
                identity,
                TxnId(uuid::Uuid::from_bytes([59; 16])),
                decision,
                members,
            )
            .unwrap()
        }

        #[test]
        fn space_reclaim_member_retires_soft_and_hard_tombstones() {
            use crate::tables::slot_version::SLOT_VERSIONS_TABLE;

            let (_root, db, pin, active) = open_records(2);
            let identity = pin.identity();
            let ids = [memory(1), memory(2)];
            let soft =
                fingerprint_test_forget(ids[0], NAMESPACE, identity.space(), 30, ForgetMode::Soft);
            let at = soft.timestamp_ns();
            let hard =
                fingerprint_test_forget(ids[1], NAMESPACE, identity.space(), 31, ForgetMode::Hard);
            let hard_at = hard.timestamp_ns();
            let forget = fingerprint_test_transaction(identity, vec![soft, hard]);
            pin.commit_space_transaction_without_keys(&db, NAMESPACE, active, Lsn(41), &forget)
                .unwrap();

            let record = reclaim_group(identity, &[(ids[0], at), (ids[1], hard_at)]);
            let lsn = Lsn(42);
            let apply = |record| {
                pin.commit_space_transaction_without_keys(&db, NAMESPACE, active, lsn, record)
                    .unwrap();
            };
            let assert_rows_and_versions = |versions: [u32; 2]| {
                let read = db.read_txn().unwrap();
                let rows = read.open_table(MEMORIES_TABLE).unwrap();
                let slots = read.open_table(SLOT_VERSIONS_TABLE).unwrap();
                for (id, version) in ids.into_iter().zip(versions) {
                    assert!(rows.get(id.to_be_bytes()).unwrap().is_none());
                    assert_eq!(slots.get(id.slot()).unwrap().unwrap().value(), version);
                }
            };
            apply(&record);
            assert_rows_and_versions([2, 2]);

            let txn = db.statement_write_txn().unwrap();
            txn.open_table(SLOT_VERSIONS_TABLE)
                .unwrap()
                .insert(ids[0].slot(), 3)
                .unwrap();
            txn.commit().unwrap();
            apply(&SpaceTransactionPayload::decode(&record.encode_to_bytes()).unwrap());
            assert_rows_and_versions([3, 2]);
        }

        #[test]
        fn space_reclaim_member_leaves_a_row_of_another_space() {
            use crate::tables::slot_version::SLOT_VERSIONS_TABLE;

            let (_root, db, pin, active) = open_records(1);
            let identity = pin.identity();
            let id = memory(1);
            let forget =
                fingerprint_test_forget(id, NAMESPACE, identity.space(), 30, ForgetMode::Soft);
            let tombstoned_at = forget.timestamp_ns();
            let forget = fingerprint_test_transaction(identity, vec![forget]);
            pin.commit_space_transaction_without_keys(&db, NAMESPACE, active, Lsn(41), &forget)
                .unwrap();

            let write = db.statement_write_txn().unwrap();
            let expected_row = {
                let mut rows = write.open_table(MEMORIES_TABLE).unwrap();
                let mut row = rows.get(id.to_be_bytes()).unwrap().unwrap().value();
                assert_eq!(row.tombstoned_at_unix_nanos, Some(tombstoned_at));
                record_transition(
                    &write,
                    &StatsBudget::PER_SPACE,
                    Some(StatsImage::of(&row)),
                    None,
                )
                .unwrap();
                row.space_id_bytes = [8; 16];
                record_transition(
                    &write,
                    &StatsBudget::PER_SPACE,
                    None,
                    Some(StatsImage::of(&row)),
                )
                .unwrap();
                rows.insert(id.to_be_bytes(), &row).unwrap();
                row
            };
            write.commit().unwrap();
            let slot_version = || {
                db.read_txn()
                    .unwrap()
                    .open_table(SLOT_VERSIONS_TABLE)
                    .unwrap()
                    .get(id.slot())
                    .unwrap()
                    .map(|version| version.value())
            };
            let expected_slot_version = slot_version();

            let record = reclaim_group(identity, &[(id, tombstoned_at)]);
            pin.commit_space_transaction_without_keys(&db, NAMESPACE, active, Lsn(42), &record)
                .unwrap();

            let read = db.read_txn().unwrap();
            let rows = read.open_table(MEMORIES_TABLE).unwrap();
            assert_eq!(
                rows.get(id.to_be_bytes()).unwrap().map(|row| row.value()),
                Some(expected_row),
                "reclaim must preserve the row from another space"
            );
            assert_eq!(slot_version(), expected_slot_version);
        }

        #[test]
        fn space_reclaim_member_keeps_restored_and_reforgotten_rows() {
            let (_root, db, pin, active) = open_records(2);
            let identity = pin.identity();
            let ids = [memory(1), memory(2)];
            let staged = reclaim_group(identity, &[(ids[0], 130), (ids[1], 131)]);
            let space = identity.space();
            let forget = |id, request| {
                fingerprint_test_forget(id, NAMESPACE, space, request, ForgetMode::Soft)
            };
            let commit = |lsn, transaction_byte, members| {
                let group = SpaceTransactionPayload::new_group(
                    identity,
                    TxnId(uuid::Uuid::from_bytes([transaction_byte; 16])),
                    1_000,
                    members,
                )
                .unwrap();
                pin.commit_space_transaction_without_keys(&db, NAMESPACE, active, Lsn(lsn), &group)
                    .unwrap();
            };
            commit(41, 40, vec![forget(ids[0], 30), forget(ids[1], 31)]);
            let restore = |id, request| {
                SpaceTransactionOperation::restore(
                    RestorePayload {
                        memory_id: id,
                        request_id: RequestId::from([request; 16]),
                        space_id: space,
                        namespace_id: NAMESPACE,
                    },
                    [request; 32],
                    100 + u64::from(request),
                )
                .unwrap()
            };
            commit(
                42,
                41,
                vec![restore(ids[0], 32), restore(ids[1], 33), forget(ids[1], 34)],
            );

            pin.commit_space_transaction_without_keys(&db, NAMESPACE, active, Lsn(43), &staged)
                .unwrap();
            let read = db.read_txn().unwrap();
            let rows = read.open_table(MEMORIES_TABLE).unwrap();
            assert!(rows
                .get(ids[0].to_be_bytes())
                .unwrap()
                .unwrap()
                .value()
                .is_active());
            assert_eq!(
                rows.get(ids[1].to_be_bytes())
                    .unwrap()
                    .unwrap()
                    .value()
                    .tombstoned_at_unix_nanos,
                Some(134)
            );
        }

        fn assert_counts(
            db: &MetadataDb,
            identity: SpaceIdentity,
            ids: [MemoryId; 2],
            expected: u64,
        ) {
            let read = db.read_txn().unwrap();
            let scope = RowScope::new(NAMESPACE, identity.space());
            for id in ids {
                let counts =
                    crate::read_memory_counts(&read, scope, identity, identity, id).unwrap();
                assert_eq!(
                    (counts.links_in(), counts.links_out()),
                    (expected, expected),
                    "{id:?}"
                );
            }
        }

        #[test]
        fn memories_count_links_replay_published_transaction() {
            let (_root, db, pin, active) = open_records(10);
            let identity = pin.identity();
            let ids = [memory(1), memory(2)];
            let [source, target] = ids.map(NodeRef::Memory);
            let link = SpaceTransactionOperation::link(
                LinkPayload {
                    source,
                    target,
                    edge_kind: KIND,
                    weight: 0.5,
                    origin: EdgeOrigin::Explicit,
                    space_id: identity.space(),
                    namespace_id: NAMESPACE,
                },
                RequestId::from([10; 16]),
                [10; 32],
                100,
            )
            .unwrap();
            let unlink = SpaceTransactionOperation::unlink(
                UnlinkPayload {
                    source,
                    target,
                    edge_kind: KIND,
                    edge_seq: 0,
                    space_id: identity.space(),
                    namespace_id: NAMESPACE,
                },
                RequestId::from([11; 16]),
                [11; 32],
                101,
            )
            .unwrap();

            for (tag, lsn, member, expected) in [(12, Lsn(40), link, 1), (13, Lsn(41), unlink, 0)] {
                let transaction = SpaceTransactionPayload::new_group(
                    identity,
                    TxnId(uuid::Uuid::from_bytes([tag; 16])),
                    102,
                    vec![member],
                )
                .unwrap();
                let transaction =
                    SpaceTransactionPayload::decode(&transaction.encode_to_bytes()).unwrap();
                for _ in 0..2 {
                    pin.commit_space_transaction_without_keys(
                        &db,
                        NAMESPACE,
                        active,
                        lsn,
                        &transaction,
                    )
                    .unwrap();
                    assert_counts(&db, identity, ids, expected);
                }
            }
        }

        #[test]
        fn memories_lifecycle_link_visibility_hook_fires_once() {
            check_grouped_link_visibility(false);
        }

        #[test]
        fn memories_lifecycle_link_visibility_failure_rolls_back() {
            check_grouped_link_visibility(true);
        }

        fn check_grouped_link_visibility(inject_failure: bool) {
            const AT: u64 = 1_700_000_000_000_000_010;
            let (_root, db, pin, active) = open_records(10);
            let identity = pin.identity();
            let space_id = identity.space();
            let scope = RowScope::new(NAMESPACE, space_id);
            let [id, peer] = [memory(1), memory(2)];
            let [source, target] = [id, peer].map(NodeRef::Memory);
            let link = SpaceTransactionOperation::link(
                LinkPayload {
                    source,
                    target,
                    edge_kind: KIND,
                    weight: 0.5,
                    origin: EdgeOrigin::Explicit,
                    space_id,
                    namespace_id: NAMESPACE,
                },
                RequestId::from([10; 16]),
                [10; 32],
                AT,
            )
            .unwrap();
            let forget = SpaceTransactionOperation::forget(
                ForgetPayload {
                    memory_id: id,
                    request_id: RequestId::from([11; 16]),
                    space_id,
                    namespace_id: NAMESPACE,
                    mode: ForgetMode::Soft,
                    reason: ForgetReason::ClientRequest,
                },
                [11; 32],
                AT + 1,
            )
            .unwrap();
            let restore = SpaceTransactionOperation::restore(
                RestorePayload {
                    memory_id: id,
                    request_id: RequestId::from([12; 16]),
                    space_id,
                    namespace_id: NAMESPACE,
                },
                [12; 32],
                AT + 2,
            )
            .unwrap();
            let expected_keys: Vec<_> =
                edge::link_key_pairs(source, KIND, target, zero_disambiguator())
                    .map(|pair| pair.forward())
                    .collect();
            let assert_visibility = |visible: bool| {
                let read = db.read_txn().unwrap();
                let memories = read.open_table(MEMORIES_TABLE).unwrap();
                assert_eq!(
                    memories
                        .get(id.to_be_bytes())
                        .unwrap()
                        .unwrap()
                        .value()
                        .is_active(),
                    visible
                );
                for (anchor, other) in [(id, peer), (peer, id)] {
                    let (rows, total, next) = edge::page_inspect_links(
                        &read,
                        scope,
                        identity,
                        anchor,
                        edge::MemoryLinkDirection::Outgoing,
                        None,
                        NonZeroUsize::MIN,
                    )
                    .unwrap()
                    .into_parts();
                    assert_eq!(total, Some(u64::from(visible)));
                    assert!(next.is_none());
                    assert_eq!(
                        rows.iter().map(|(_, peer, _)| *peer).collect::<Vec<_>>(),
                        visible.then_some(other).into_iter().collect::<Vec<_>>()
                    );
                }
            };

            for (tag, member, expected_visibility) in [
                (10, link, None),
                (11, forget, Some(false)),
                (12, restore, Some(true)),
            ] {
                let group = SpaceTransactionPayload::new_group(
                    identity,
                    TxnId(uuid::Uuid::from_bytes([tag; 16])),
                    member.timestamp_ns(),
                    vec![member],
                )
                .unwrap();
                let replay = SpaceTransactionPayload::decode(&group.encode_to_bytes()).unwrap();
                let lsn = Lsn(u64::from(tag) + 30);
                if inject_failure && expected_visibility == Some(false) {
                    let valid = expected_keys
                        .iter()
                        .find(|key| key.from == source)
                        .unwrap()
                        .encode();
                    // The malformed key sorts immediately after the valid incident row.
                    let mut malformed = valid.clone();
                    malformed.push(0);
                    let write = db.statement_write_txn().unwrap();
                    {
                        let mut edges = write.open_table(edge::EDGES_TABLE).unwrap();
                        let data = edges.get(valid.as_slice()).unwrap().unwrap().value();
                        edges.insert(malformed.as_slice(), &data).unwrap();
                    }
                    write.commit().unwrap();
                    let error = pin
                        .commit_space_transaction_without_keys(&db, NAMESPACE, active, lsn, &group)
                        .unwrap_err();
                    assert!(
                        matches!(
                            error,
                            MetadataSinkError::Transient(ref cause) if cause.contains("trailing 1 byte")
                        ),
                        "{error:?}"
                    );
                    assert_visibility(true);
                    let write = db.statement_write_txn().unwrap();
                    assert!(write
                        .open_table(edge::EDGES_TABLE)
                        .unwrap()
                        .remove(malformed.as_slice())
                        .unwrap()
                        .is_some());
                    write.commit().unwrap();
                }
                let apply = |payload| {
                    pin.commit_space_transaction_without_keys(&db, NAMESPACE, active, lsn, payload)
                        .unwrap();
                };
                apply(&group);
                assert_visibility(expected_visibility.unwrap_or(true));
                apply(&replay);
                assert_visibility(expected_visibility.unwrap_or(true));
            }
        }

        #[test]
        fn memories_settlement_producer_encode_accept_time() {
            use crate::space_settlement::{read_pipeline, PipelineStageState, Stage, WriteKey};

            const WRITE_AT: u64 = 1_700_000_000_000_001_000;
            let (_root, db, pin, active) = open_records(8);
            let identity = pin.identity();
            let scope = RowScope::new(NAMESPACE, identity.space());
            let keys = InMemoryEntityKeys::new([9; 32]);
            let encode = |slot, request| {
                let id = memory(slot);
                let sealed =
                    seal_encode_payloads(Some(&keys), scope, id, None, "accept time", &[]).unwrap();
                let mut body =
                    fingerprint_test_body(id, NAMESPACE, identity.space(), request, [0; 32]);
                body.content_hash = None;
                body.sealed_text = sealed.sealed_text;
                body.text_len = sealed.text_len;
                body.created_at_unix_nanos = WRITE_AT;
                SpaceEncodePayload::new(identity, body.request_id, body).unwrap()
            };
            let assert_accepted_at = |id| {
                let read = db.read_txn().unwrap();
                let write = WriteKey::for_memory(&read, id).unwrap().unwrap();
                let pipeline = read_pipeline(&read, write).unwrap().unwrap();
                for stage in [Stage::Extraction, Stage::AutoEdges, Stage::TemporalEdges] {
                    let stage = pipeline.stage(stage).unwrap();
                    assert_eq!(stage.state(), PipelineStageState::Queued);
                    assert_eq!(stage.at_unix_nanos(), Some(WRITE_AT));
                }
            };

            let live = encode(9, 14);
            pin.commit_space_encode_with_keys(&db, NAMESPACE, active, Lsn(42), &live, &keys)
                .unwrap();
            assert_accepted_at(memory(9));

            let group = SpaceTransactionPayload::new_group(
                identity,
                TxnId(uuid::Uuid::from_bytes([17; 16])),
                WRITE_AT + 1,
                vec![SpaceTransactionOperation::encode(encode(10, 15)).unwrap()],
            )
            .unwrap();
            let replay = SpaceTransactionPayload::decode(&group.encode_to_bytes()).unwrap();
            assert_eq!(
                WriteKey::for_memory(&db.read_txn().unwrap(), memory(10)).unwrap(),
                None
            );
            pin.commit_space_transaction_with_keys(&db, NAMESPACE, active, Lsn(43), &replay, &keys)
                .unwrap();
            assert_accepted_at(memory(10));

            let replay = SpaceEncodePayload::decode(&live.encode_to_bytes()).unwrap();
            pin.commit_space_encode_with_keys(&db, NAMESPACE, active, Lsn(42), &replay, &keys)
                .unwrap();
            assert_accepted_at(memory(9));
        }

        #[test]
        fn a_memory_vector_record_settles_embedding_and_queues_links() {
            use crate::space_settlement::{read_pipeline, PipelineStageState, Stage, WriteKey};
            use crate::{
                commit_space_memory_vectors, link_queue, memory_embed_queue, MemoryVectorEntry,
                MemoryVectorSettlement, SpaceEntityVectorsOutcome, SpaceMemoryVectors,
            };

            const AT: u64 = 1_700_000_000_000_002_000;
            let (_root, db, pin, active) = open_records(8);
            let identity = pin.identity();
            let scope = RowScope::new(NAMESPACE, identity.space());
            let keys = InMemoryEntityKeys::new([9; 32]);
            let encode = |slot, request| {
                let id = memory(slot);
                let sealed =
                    seal_encode_payloads(Some(&keys), scope, id, None, "embedded later", &[])
                        .unwrap();
                let mut body =
                    fingerprint_test_body(id, NAMESPACE, identity.space(), request, [0; 32]);
                body.content_hash = None;
                body.sealed_text = sealed.sealed_text;
                body.text_len = sealed.text_len;
                body.created_at_unix_nanos = AT;
                SpaceEncodePayload::new(identity, body.request_id, body).unwrap()
            };
            let embedding = |id| {
                let read = db.read_txn().unwrap();
                let write = WriteKey::for_memory(&read, id).unwrap().unwrap();
                read_pipeline(&read, write)
                    .unwrap()
                    .unwrap()
                    .stage(Stage::Embedding)
                    .map(|stage| stage.state())
            };

            let payload = encode(9, 14);
            assert!(payload.effects().embeds_later());
            pin.commit_space_encode_with_keys(&db, NAMESPACE, active, Lsn(42), &payload, &keys)
                .unwrap();
            {
                let read = db.read_txn().unwrap();
                assert_eq!(memory_embed_queue(&read, 8).unwrap(), [memory(9)]);
                assert!(
                    link_queue(&read, 8).unwrap().is_empty(),
                    "links wait for the vector"
                );
            }
            assert_eq!(embedding(memory(9)), Some(PipelineStageState::Queued));

            let record = SpaceMemoryVectors::new(
                identity,
                NAMESPACE,
                [3; 16],
                AT + 1,
                vec![MemoryVectorEntry::new(
                    memory(9),
                    None,
                    [5; 16],
                    Box::new([0.5; brain_core::VECTOR_DIM]),
                )
                .unwrap()],
            )
            .unwrap();
            let sealed = record.seal(&keys).unwrap();
            let frames = crate::memory_frames::MemoryFrameSink::new(
                pin.generation().frame_paths().unwrap(),
                pin.identity().space(),
            );
            let applied = commit_space_memory_vectors(
                db.statement_write_txn().unwrap(),
                &sealed,
                &keys,
                &frames,
                Lsn(43),
            )
            .unwrap();
            assert_eq!(
                applied.settlements(),
                [(memory(9), MemoryVectorSettlement::Stored)]
            );
            assert_eq!(applied.queued_after(), 0);
            {
                let read = db.read_txn().unwrap();
                assert!(memory_embed_queue(&read, 8).unwrap().is_empty());
                assert_eq!(link_queue(&read, 8).unwrap(), [memory(9)]);
                assert!(
                    crate::tables::vector_pointer::memory_vector_pointer_get(&read, memory(9))
                        .unwrap()
                        .is_some(),
                    "the vector is the memory's frame"
                );
            }
            assert_eq!(embedding(memory(9)), Some(PipelineStageState::Completed));

            // Replaying the same record changes nothing.
            let repeat = commit_space_memory_vectors(
                db.statement_write_txn().unwrap(),
                &sealed,
                &keys,
                &frames,
                Lsn(43),
            )
            .unwrap();
            assert!(matches!(
                repeat.outcome(),
                SpaceEntityVectorsOutcome::ExactRepeat(_)
            ));
            assert_eq!(embedding(memory(9)), Some(PipelineStageState::Completed));

            // A later record for a memory already embedded leaves it untouched.
            let late = SpaceMemoryVectors::new(
                identity,
                NAMESPACE,
                [4; 16],
                AT + 2,
                vec![MemoryVectorEntry::new(
                    memory(9),
                    None,
                    [5; 16],
                    Box::new([0.25; brain_core::VECTOR_DIM]),
                )
                .unwrap()],
            )
            .unwrap()
            .seal(&keys)
            .unwrap();
            let late = commit_space_memory_vectors(
                db.statement_write_txn().unwrap(),
                &late,
                &keys,
                &frames,
                Lsn(44),
            )
            .unwrap();
            assert_eq!(
                late.settlements(),
                [(memory(9), MemoryVectorSettlement::NotQueued)]
            );
            assert_eq!(link_queue(&db.read_txn().unwrap(), 8).unwrap(), [memory(9)]);
        }

        #[test]
        fn a_memory_that_leaves_the_space_before_its_vector_skips_its_link_stages() {
            use crate::space_settlement::{read_pipeline, PipelineStageState, Stage, WriteKey};
            use crate::tables::memory::{flags, MEMORIES_TABLE};
            use crate::{
                commit_space_memory_vectors, link_queue, memory_embed_queue, MemoryVectorEntry,
                MemoryVectorSettlement, SpaceMemoryVectors,
            };

            const AT: u64 = 1_700_000_000_000_003_000;
            let (_root, db, pin, active) = open_records(8);
            let identity = pin.identity();
            let scope = RowScope::new(NAMESPACE, identity.space());
            let keys = InMemoryEntityKeys::new([9; 32]);
            let id = memory(9);
            let sealed =
                seal_encode_payloads(Some(&keys), scope, id, None, "forgotten early", &[]).unwrap();
            let mut body = fingerprint_test_body(id, NAMESPACE, identity.space(), 14, [0; 32]);
            body.content_hash = None;
            body.sealed_text = sealed.sealed_text;
            body.text_len = sealed.text_len;
            body.created_at_unix_nanos = AT;
            let payload = SpaceEncodePayload::new(identity, body.request_id, body).unwrap();
            assert!(payload.effects().embeds_later());
            pin.commit_space_encode_with_keys(&db, NAMESPACE, active, Lsn(42), &payload, &keys)
                .unwrap();
            let stages = || {
                let read = db.read_txn().unwrap();
                let write = WriteKey::for_memory(&read, id).unwrap().unwrap();
                let pipeline = read_pipeline(&read, write).unwrap().unwrap();
                [Stage::Embedding, Stage::AutoEdges, Stage::TemporalEdges]
                    .map(|stage| pipeline.stage(stage).map(|stage| stage.state()))
            };
            assert_eq!(stages(), [Some(PipelineStageState::Queued); 3]);

            // The memory leaves the space while it waits for its vector.
            let txn = db.write_txn().unwrap();
            {
                let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
                let mut row = memories.get(id.to_be_bytes()).unwrap().unwrap().value();
                row.flags &= !flags::ACTIVE;
                memories.insert(id.to_be_bytes(), row).unwrap();
            }
            txn.commit().unwrap();

            let record = SpaceMemoryVectors::new(
                identity,
                NAMESPACE,
                [3; 16],
                AT + 1,
                vec![MemoryVectorEntry::withdrawn(id)],
            )
            .unwrap()
            .seal(&keys)
            .unwrap();
            let frames = crate::memory_frames::MemoryFrameSink::new(
                pin.generation().frame_paths().unwrap(),
                pin.identity().space(),
            );
            let applied = commit_space_memory_vectors(
                db.statement_write_txn().unwrap(),
                &record,
                &keys,
                &frames,
                Lsn(43),
            )
            .unwrap();
            assert_eq!(
                applied.settlements(),
                [(id, MemoryVectorSettlement::Withdrawn)]
            );
            {
                let read = db.read_txn().unwrap();
                assert!(memory_embed_queue(&read, 8).unwrap().is_empty());
                assert!(link_queue(&read, 8).unwrap().is_empty());
            }
            assert_eq!(
                stages(),
                [Some(PipelineStageState::Skipped); 3],
                "no stage of the write waits for links that are never queued"
            );
        }

        #[test]
        fn memories_journal_write_identity() {
            use crate::space_settlement::WriteKey;

            const AT: u64 = 1_700_000_000_000_001_000;
            let (_root, db, pin, active) = open_records(9);
            let identity = pin.identity();
            let keys = InMemoryEntityKeys::new([9; 32]);
            let scope = RowScope::new(NAMESPACE, identity.space());
            let encode = |slot, request| {
                let id = memory(slot);
                let sealed =
                    seal_encode_payloads(Some(&keys), scope, id, None, "write identity", &[])
                        .unwrap();
                let mut body =
                    fingerprint_test_body(id, NAMESPACE, identity.space(), request, [0; 32]);
                body.content_hash = None;
                body.sealed_text = sealed.sealed_text;
                body.text_len = sealed.text_len;
                body.created_at_unix_nanos = AT;
                SpaceEncodePayload::new(identity, body.request_id, body).unwrap()
            };
            let lookup = |lsn, member| {
                WriteKey::new(lsn, member)
                    .memory_id(&db.read_txn().unwrap())
                    .unwrap()
            };
            assert_eq!(lookup(42, 0), None);
            let live = encode(10, 14);
            pin.commit_space_encode_with_keys(&db, NAMESPACE, active, Lsn(42), &live, &keys)
                .unwrap();
            assert_eq!(lookup(42, 0), Some(memory(10)));

            let group = SpaceTransactionPayload::new_group(
                identity,
                TxnId(uuid::Uuid::from_bytes([17; 16])),
                AT,
                vec![
                    SpaceTransactionOperation::encode(encode(11, 15)).unwrap(),
                    SpaceTransactionOperation::encode(encode(12, 16)).unwrap(),
                ],
            )
            .unwrap();
            let replay = SpaceTransactionPayload::decode(&group.encode_to_bytes()).unwrap();
            for _ in 0..2 {
                pin.commit_space_transaction_with_keys(
                    &db,
                    NAMESPACE,
                    active,
                    Lsn(43),
                    &replay,
                    &keys,
                )
                .unwrap();
                assert_eq!(lookup(42, 0), Some(memory(10)));
                assert_eq!(lookup(43, 0), Some(memory(11)));
                assert_eq!(lookup(43, 1), Some(memory(12)));
                assert_eq!(lookup(43, 2), None);
            }

            let forget = ForgetPayload {
                memory_id: memory(12),
                request_id: RequestId::from([18; 16]),
                space_id: identity.space(),
                namespace_id: NAMESPACE,
                mode: ForgetMode::Hard,
                reason: ForgetReason::ClientRequest,
            };
            let transaction = SpaceTransactionPayload::new_group(
                identity,
                TxnId(uuid::Uuid::from_bytes([19; 16])),
                AT + 1,
                vec![SpaceTransactionOperation::forget(forget, [18; 32], AT + 1).unwrap()],
            )
            .unwrap();
            pin.commit_space_transaction_without_keys(
                &db,
                NAMESPACE,
                active,
                Lsn(44),
                &transaction,
            )
            .unwrap();
            assert_eq!(lookup(43, 1), None);
            assert_eq!(lookup(43, 0), Some(memory(11)));
        }

        #[test]
        fn space_link_history_apply_encode_grouped_replay() {
            use crate::space_history::HistorySnapshot;
            const AT: u64 = 1_700_000_000_000_001_000;

            let (_root, db, pin, active) = open_records(10);
            let identity = pin.identity();
            let keys = InMemoryEntityKeys::new([9; 32]);
            let scope = RowScope::new(NAMESPACE, identity.space());
            let encoded = memory(11);
            let target = memory(1);
            let sealed =
                seal_encode_payloads(Some(&keys), scope, encoded, None, "history", &[]).unwrap();
            let mut body = fingerprint_test_body(encoded, NAMESPACE, identity.space(), 14, [0; 32]);
            body.content_hash = None;
            body.sealed_text = sealed.sealed_text;
            body.text_len = sealed.text_len;
            body.created_at_unix_nanos = AT;
            let record = SpaceEncodePayload::new(identity, body.request_id, body).unwrap();
            let [source, to] = [encoded, target].map(NodeRef::Memory);
            let kind = EdgeKindRef::Builtin(EdgeKind::SimilarTo);
            let link = |tag, at, weight| {
                SpaceTransactionOperation::link(
                    LinkPayload {
                        source,
                        target: to,
                        edge_kind: kind,
                        weight,
                        origin: EdgeOrigin::Explicit,
                        space_id: identity.space(),
                        namespace_id: NAMESPACE,
                    },
                    RequestId::from([tag; 16]),
                    [tag; 32],
                    at,
                )
                .unwrap()
            };
            let unlink = SpaceTransactionOperation::unlink(
                UnlinkPayload {
                    source,
                    target: to,
                    edge_kind: kind,
                    edge_seq: 0,
                    space_id: identity.space(),
                    namespace_id: NAMESPACE,
                },
                RequestId::from([17; 16]),
                [17; 32],
                AT + 3,
            )
            .unwrap();
            let group = |tag, members| {
                SpaceTransactionPayload::new_group(
                    identity,
                    TxnId(uuid::Uuid::from_bytes([tag; 16])),
                    AT + 4,
                    members,
                )
                .unwrap()
            };

            for _ in 0..2 {
                pin.commit_space_encode_with_keys(&db, NAMESPACE, active, Lsn(40), &record, &keys)
                    .unwrap();
            }
            let failed = group(
                20,
                vec![
                    link(15, AT + 1, 0.5),
                    SpaceTransactionOperation::encode(record).unwrap(),
                ],
            );
            assert!(matches!(
                pin.commit_space_transaction_with_keys(
                    &db,
                    NAMESPACE,
                    active,
                    Lsn(41),
                    &failed,
                    &keys
                ),
                Err(MetadataSinkError::Corruption(_))
            ));
            {
                let read = db.read_txn().unwrap();
                let history = HistorySnapshot::open(&read, db.history_retention(), AT + 4).unwrap();
                assert!(history
                    .page(target, None, NonZeroUsize::MIN)
                    .unwrap()
                    .items
                    .is_empty());
                assert!(
                    edge::edge_get(&read, source, kind, to, zero_disambiguator())
                        .unwrap()
                        .is_none()
                );
            }
            let good = group(21, vec![link(16, AT + 2, 0.5), unlink]);
            for _ in 0..2 {
                pin.commit_space_transaction_without_keys(&db, NAMESPACE, active, Lsn(41), &good)
                    .unwrap();
            }
            let path = db.path().to_owned();
            drop(db);
            let db = MetadataDb::open(path).unwrap();
            let read = db.read_txn().unwrap();
            let history = HistorySnapshot::open(&read, db.history_retention(), AT + 4).unwrap();
            let page = |memory| {
                history
                    .page(memory, None, NonZeroUsize::new(10).unwrap())
                    .unwrap()
                    .items
            };
            let entries = page(encoded);
            let other = page(target);
            assert_eq!(entries.len(), 3);
            assert_eq!(other.len(), 2);
            assert_eq!(entries[0].position.parts(), (AT, 40, 0));
            assert_eq!(entries[0].event.change, HistoryChange::Stored);
            for (ordinal, entry) in other.iter().enumerate() {
                assert_eq!(entry.position.parts(), (AT + 4, 41, ordinal as u32));
                assert_eq!(entries[ordinal + 1].position, entry.position);
                assert_eq!(entries[ordinal + 1].event.change, entry.event.change);
                assert_eq!(entries[ordinal + 1].event.by_memory, Some(target));
                assert_eq!(entry.event.by_memory, Some(encoded));
            }
            assert!(matches!(
                other[0].event.change,
                HistoryChange::Linked { before: None, .. }
            ));
            assert!(
                matches!(other[1].event.change, HistoryChange::Unlinked { before, .. }
                if before.weight == 0.5 && before.created_at == AT + 2)
            );
        }

        #[test]
        fn memories_backfill_member_replays_once() {
            use brain_storage::wal::{
                payload::{BackfillMode, BackfillPayload},
                record::WalRecord,
            };
            use redb::ReadableTableMetadata;

            use crate::tables::extraction_queue::EXTRACTION_QUEUE_TABLE;
            use crate::tables::extractor_audit::{
                pipeline_status, tier_status, ExtractorItemCounts, ExtractorPipelineAuditEntry,
                EXTRACTOR_PIPELINE_AUDIT_TABLE,
            };
            use crate::tables::worker_checkpoints::{self, CheckpointSubject};

            const AT: u64 = 1_700_000_000_000_001_000;
            let (_root, db, pin, active) = open_records(12);
            let identity = pin.identity();
            let scope = RowScope::new(NAMESPACE, identity.space());
            let id = memory(2);
            let key = id.to_be_bytes();
            let ids = [3, 8];
            let txn = db.statement_write_txn().unwrap();
            let audit = ExtractorPipelineAuditEntry::new(
                id,
                AT - 1,
                pipeline_status::SUCCESS,
                String::new(),
                tier_status::RAN,
                tier_status::RAN,
                tier_status::RAN,
                ExtractorItemCounts::zero(),
                0,
            );
            txn.open_table(EXTRACTOR_PIPELINE_AUDIT_TABLE)
                .unwrap()
                .insert(key, &audit)
                .unwrap();
            txn.commit().unwrap();

            let wal = |tag, mode, at, lsn| {
                let payload =
                    BackfillPayload::new(NAMESPACE, identity.space(), id, ids.to_vec(), mode)
                        .unwrap();
                let member = SpaceTransactionOperation::backfill(
                    payload,
                    RequestId::from([tag; 16]),
                    [tag; 32],
                    at,
                )
                .unwrap();
                let transaction = SpaceTransactionPayload::new_group(
                    identity,
                    TxnId(uuid::Uuid::from_bytes([tag; 16])),
                    at,
                    vec![member],
                )
                .unwrap();
                let mut record = transaction.wal_record();
                record.lsn = Lsn(lsn);
                record
            };
            let replay = |record: &WalRecord| {
                let transaction = SpaceTransactionPayload::decode(&record.payload).unwrap();
                pin.commit_space_transaction_without_keys(
                    &db,
                    NAMESPACE,
                    active,
                    record.lsn,
                    &transaction,
                )
                .unwrap();
            };
            let inspect = |queued, live_time, dry_time| {
                let read = db.read_txn().unwrap();
                let queue = read.open_table(EXTRACTION_QUEUE_TABLE).unwrap();
                assert_eq!(queue.len().unwrap(), u64::from(queued));
                assert_eq!(queue.get(key).unwrap().is_some(), queued);
                let saved_audit = read.open_table(EXTRACTOR_PIPELINE_AUDIT_TABLE).unwrap();
                assert_eq!(saved_audit.get(key).unwrap().unwrap().value(), audit);
                for extractor_id in ids {
                    let subject = CheckpointSubject::MemoryExtractor {
                        memory: key,
                        extractor_id,
                    };
                    for (worker, at) in [("backfill", live_time), ("backfill.dry_run", dry_time)] {
                        let row = worker_checkpoints::get(&read, worker, &subject).unwrap();
                        if let Some(at) = at {
                            let row = row.unwrap();
                            assert!(row.is_completed());
                            assert_eq!(row.started_at_unix_nanos, at);
                            assert_eq!(row.completed_at_unix_nanos, at);
                        } else {
                            assert!(row.is_none());
                        }
                    }
                }
            };
            let preview = |mode| {
                MetadataDb::preview_backfill(
                    &db.read_txn().unwrap(),
                    scope,
                    Some(memory(1)),
                    memory(2),
                    &ids,
                    mode,
                )
                .unwrap()
                .unwrap()
            };
            let dry = wal(1, BackfillMode::DryRun, AT, 41);
            let live = wal(2, BackfillMode::Live, AT + 1, 42);
            inspect(false, None, None);
            assert_eq!(preview(BackfillMode::DryRun).pairs.completed, 2);
            replay(&dry);
            inspect(false, None, Some(AT));
            let visit = preview(BackfillMode::Live);
            assert_eq!(visit.memory_id, id);
            assert!(visit.writes);
            assert_eq!(visit.pairs.completed, 2);

            replay(&live);
            inspect(true, Some(AT + 1), Some(AT));
            replay(&live);
            inspect(true, Some(AT + 1), Some(AT));
            let visit = preview(BackfillMode::Live);
            assert!(!visit.writes);
            assert_eq!(visit.pairs.skipped, 2);
            assert_eq!(visit.pairs.completed, 0);

            // A different record for the same pairs also preserves their checkpoints.
            replay(&wal(3, BackfillMode::Live, AT + 2, 43));
            inspect(true, Some(AT + 1), Some(AT));
        }

        #[test]
        fn memories_keyed_admin_receipt() {
            use crate::space_history::HistorySnapshot;
            use crate::tables::extraction_queue::EXTRACTION_QUEUE_TABLE;
            use brain_storage::wal::payload::DerivationRequeuePayload;

            const AT: u64 = 1_700_000_000_000_001_000;
            let (_root, db, pin, active) = open_records(2);
            let identity = pin.identity();
            let key = |tag| RequestId::from([tag; 16]);
            let restore = |tag, id, hash| {
                SpaceTransactionOperation::restore(
                    RestorePayload {
                        memory_id: id,
                        request_id: key(tag),
                        space_id: identity.space(),
                        namespace_id: NAMESPACE,
                    },
                    [hash; 32],
                    AT + 1,
                )
                .unwrap()
            };
            let reextract = |tag, id| {
                SpaceTransactionOperation::requeue(
                    DerivationRequeuePayload {
                        namespace_id: NAMESPACE,
                        space_id: identity.space(),
                        selector: DerivationRequeueSelector::Memory(id),
                    },
                    key(tag),
                    [tag; 32],
                    AT + 1,
                )
                .unwrap()
            };
            let group = |tag, members| {
                SpaceTransactionPayload::new_group(
                    identity,
                    TxnId(uuid::Uuid::from_bytes([tag; 16])),
                    AT + 2,
                    members,
                )
                .unwrap()
            };
            let apply = |lsn, transaction| {
                pin.commit_space_transaction_without_keys(
                    &db,
                    NAMESPACE,
                    active,
                    Lsn(lsn),
                    transaction,
                )
            };
            let id = memory(1);
            let other = memory(2);
            let forget = ForgetPayload {
                memory_id: id,
                request_id: key(1),
                space_id: identity.space(),
                namespace_id: NAMESPACE,
                mode: ForgetMode::Soft,
                reason: ForgetReason::ClientRequest,
            };
            let transaction = group(
                10,
                vec![
                    SpaceTransactionOperation::forget(forget, [1; 32], AT).unwrap(),
                    restore(2, id, 2),
                    restore(3, id, 3),
                    reextract(4, id),
                    reextract(5, id),
                ],
            );
            let replay = SpaceTransactionPayload::decode(&transaction.encode_to_bytes()).unwrap();

            for transaction in [&transaction, &replay, &replay] {
                apply(42, transaction).unwrap();
                let read = db.read_txn().unwrap();
                for (tag, operation, response) in [
                    (
                        2,
                        SpaceAdminOperation::Restore,
                        SpaceAdminResponse::Restored(id),
                    ),
                    (
                        3,
                        SpaceAdminOperation::Restore,
                        SpaceAdminResponse::AlreadyActive(id),
                    ),
                    (
                        4,
                        SpaceAdminOperation::Reextract,
                        SpaceAdminResponse::Queued {
                            memory_id: id,
                            write_lsn: 42,
                        },
                    ),
                    (
                        5,
                        SpaceAdminOperation::Reextract,
                        SpaceAdminResponse::Queued {
                            memory_id: id,
                            write_lsn: 42,
                        },
                    ),
                ] {
                    assert_eq!(
                        read_space_admin_receipt(&read, key(tag), operation, [tag; 32]).unwrap(),
                        SpaceAdminReceiptLookup::Match(response),
                    );
                }
                let history = HistorySnapshot::open(&read, db.history_retention(), AT + 2).unwrap();
                let events = history
                    .page(id, None, NonZeroUsize::new(10).unwrap())
                    .unwrap()
                    .items;
                assert_eq!(
                    events
                        .iter()
                        .filter(|entry| entry.event.change == HistoryChange::Restored)
                        .count(),
                    1
                );
                assert_eq!(
                    events
                        .iter()
                        .filter(|entry| entry.event.change == HistoryChange::Reextracted)
                        .count(),
                    1
                );
            }

            let refused = group(11, vec![reextract(6, other), restore(2, other, 7)]);
            assert!(matches!(
                apply(43, &refused),
                Err(MetadataSinkError::Corruption(_))
            ));
            let read = db.read_txn().unwrap();
            assert!(read
                .open_table(EXTRACTION_QUEUE_TABLE)
                .unwrap()
                .get(other.to_be_bytes())
                .unwrap()
                .is_none());
            for (tag, operation, hash, expected) in [
                (
                    2,
                    SpaceAdminOperation::Restore,
                    7,
                    SpaceAdminReceiptLookup::Mismatch,
                ),
                (
                    2,
                    SpaceAdminOperation::Reextract,
                    2,
                    SpaceAdminReceiptLookup::Mismatch,
                ),
                (
                    6,
                    SpaceAdminOperation::Reextract,
                    6,
                    SpaceAdminReceiptLookup::Absent,
                ),
            ] {
                assert_eq!(
                    read_space_admin_receipt(&read, key(tag), operation, [hash; 32]).unwrap(),
                    expected
                );
            }
        }

        #[test]
        fn memories_reextract_replay() {
            use crate::space_history::HistorySnapshot;
            use crate::tables::extraction_queue::EXTRACTION_QUEUE_TABLE;
            use brain_storage::wal::payload::DerivationRequeuePayload;

            const AT: u64 = 1_700_000_000_000_001_000;
            let (_root, db, pin, active) = open_records(10);
            let identity = pin.identity();
            let scope = RowScope::new(NAMESPACE, identity.space());
            let forgotten = memory(10);
            let forget = ForgetPayload {
                memory_id: forgotten,
                request_id: RequestId::from([14; 16]),
                space_id: identity.space(),
                namespace_id: NAMESPACE,
                mode: ForgetMode::Soft,
                reason: ForgetReason::ClientRequest,
            };
            let requeue = |tag, selector| {
                SpaceTransactionOperation::requeue(
                    DerivationRequeuePayload {
                        namespace_id: NAMESPACE,
                        space_id: identity.space(),
                        selector,
                    },
                    RequestId::from([tag; 16]),
                    [tag; 32],
                    AT + 1,
                )
                .unwrap()
            };
            let mut members =
                vec![SpaceTransactionOperation::forget(forget, [14; 32], AT).unwrap()];
            members.extend((1..=10u8).map(|slot| {
                requeue(
                    15 + slot,
                    DerivationRequeueSelector::Memory(memory(u64::from(slot))),
                )
            }));
            let transaction = SpaceTransactionPayload::new_group(
                identity,
                TxnId(uuid::Uuid::from_bytes([15; 16])),
                AT + 2,
                members,
            )
            .unwrap();
            let replay = SpaceTransactionPayload::decode(&transaction.encode_to_bytes()).unwrap();

            for transaction in [&transaction, &replay] {
                pin.commit_space_transaction_without_keys(
                    &db,
                    NAMESPACE,
                    active,
                    Lsn(42),
                    transaction,
                )
                .unwrap();
                let read = db.read_txn().unwrap();
                let queue = read.open_table(EXTRACTION_QUEUE_TABLE).unwrap();
                let history = HistorySnapshot::open(&read, db.history_retention(), AT + 2).unwrap();
                for slot in 1..=10 {
                    let id = memory(slot);
                    let queued_at = queue.get(id.to_be_bytes()).unwrap().map(|row| row.value());
                    let events = history
                        .page(id, None, NonZeroUsize::new(10).unwrap())
                        .unwrap()
                        .items;
                    let reextracted: Vec<_> = events
                        .iter()
                        .filter(|entry| entry.event.change == HistoryChange::Reextracted)
                        .collect();
                    if id == forgotten {
                        assert_eq!(queued_at, None);
                        assert!(reextracted.is_empty());
                    } else {
                        assert_eq!(queued_at, Some(AT + 1));
                        assert_eq!(reextracted.len(), 1);
                        assert_eq!(reextracted[0].position.parts(), (AT + 2, 42, 0));
                        let DerivationRequeueOutcome::Selected(selected) =
                            MetadataDb::preview_positioned_reextract(&read, scope, id).unwrap()
                        else {
                            panic!("fixture must hold the queued memory");
                        };
                        assert_eq!(
                            selected.memory().and_then(|outcome| outcome.write_lsn()),
                            Some(42)
                        );
                    }
                }
            }
        }

        #[test]
        fn memories_forget_cascade_replay_uses_store_grace() {
            const FORGOT_AT: u64 = 1_700_000_000_000_000_010;
            let (_root, db, pin, active) = open_records(10);
            let db = db.with_forget_grace(ForgetGrace::new(ONE_DAY).unwrap());
            let identity = pin.identity();
            let scope = RowScope::new(NAMESPACE, identity.space());
            let memory_id = memory(1);
            seed_statement_with_evidence(
                &db,
                scope,
                SessionId::NONE,
                memory(2),
                memory_id,
                FORGOT_AT - 1,
            );

            let forget = ForgetPayload {
                memory_id,
                request_id: RequestId::from([14; 16]),
                space_id: identity.space(),
                namespace_id: NAMESPACE,
                mode: ForgetMode::Soft,
                reason: ForgetReason::ClientRequest,
            };
            let transaction = SpaceTransactionPayload::new_group(
                identity,
                TxnId(uuid::Uuid::from_bytes([15; 16])),
                FORGOT_AT + 1,
                vec![SpaceTransactionOperation::forget(forget, [14; 32], FORGOT_AT).unwrap()],
            )
            .unwrap();
            let transaction =
                SpaceTransactionPayload::decode(&transaction.encode_to_bytes()).unwrap();
            pin.commit_space_transaction_with_keys(
                &db,
                NAMESPACE,
                active,
                Lsn(42),
                &transaction,
                &crate::tables::entity_mention::fixture_entity_keys(),
            )
            .unwrap();

            assert_one_day_undo_rows(&db, scope, memory_id, FORGOT_AT);
        }

        #[test]
        fn memories_history_apply_cascade() {
            use crate::entity::ops::{entity_put_named, normalize_name};
            use crate::relation::{ops::relation_create, types::relation_type_intern};
            use crate::space_history::HistorySnapshot;
            use crate::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
            use crate::tables::{relation::RelationAttribution, scope::DeclScope};
            use brain_core::{
                Cardinality, Entity, EntityId, EntityType, ExtractorId, Relation, RelationId,
            };

            const AT: u64 = 1_700_000_000_000_000_010;
            let (_root, db, pin, active) = open_records(10);
            let identity = pin.identity();
            let scope = RowScope::new(NAMESPACE, identity.space());
            let memory_id = memory(1);
            seed_statement_with_evidence(&db, scope, SessionId::NONE, memory(2), memory_id, AT);
            let write = db.write_txn().unwrap();
            crate::test_support::fixture_entity_types(&write, NAMESPACE.raw());
            let relation_type = relation_type_intern(
                &write,
                DeclScope::space("fixture", scope.space_id_bytes),
                "knows",
                None,
                None,
                Cardinality::ManyToMany,
                false,
                1,
                "",
                AT,
            )
            .unwrap();
            let [from, to] = ["Ada", "Grace"].map(|name| {
                let id = EntityId::new();
                let entity = Entity::new_active(
                    id,
                    EntityType::PERSON_ID,
                    name.into(),
                    normalize_name(name),
                    AT,
                );
                entity_put_named(
                    &write,
                    &fixture_entity_keys(),
                    scope,
                    &entity,
                    Some(FIXTURE_SUBJECT),
                    SessionId::NONE,
                    memory(2),
                    AT,
                )
                .unwrap();
                id
            });
            let relation = Relation::new_root(
                RelationId::new(),
                relation_type,
                from,
                to,
                0.8,
                vec![memory_id],
                ExtractorId::from(0),
                AT,
                false,
            );
            let relation_id = relation_create(
                &write,
                scope,
                &RelationAttribution::Unattributed,
                SessionId::NONE,
                &relation,
                AT,
            )
            .unwrap();
            write.commit().unwrap();

            let forget = SpaceTransactionOperation::forget(
                ForgetPayload {
                    memory_id,
                    request_id: RequestId::from([14; 16]),
                    space_id: identity.space(),
                    namespace_id: NAMESPACE,
                    mode: ForgetMode::Soft,
                    reason: ForgetReason::ClientRequest,
                },
                [14; 32],
                AT + 1,
            )
            .unwrap();
            let restore = SpaceTransactionOperation::restore(
                RestorePayload {
                    memory_id,
                    request_id: RequestId::from([16; 16]),
                    space_id: identity.space(),
                    namespace_id: NAMESPACE,
                },
                [16; 32],
                AT + 2,
            )
            .unwrap();
            let keys = fixture_entity_keys();
            for (position, tag, at, member) in [(42, 15, AT + 1, forget), (43, 17, AT + 2, restore)]
            {
                let group = SpaceTransactionPayload::new_group(
                    identity,
                    TxnId(uuid::Uuid::from_bytes([tag; 16])),
                    at,
                    vec![member],
                )
                .unwrap();
                for _ in 0..2 {
                    pin.commit_space_transaction_with_keys(
                        &db,
                        NAMESPACE,
                        active,
                        Lsn(position),
                        &group,
                        &keys,
                    )
                    .unwrap();
                }
            }

            let path = db.path().to_owned();
            drop(db);
            let db = MetadataDb::open(path).unwrap();
            let read = db.read_txn().unwrap();
            let history = HistorySnapshot::open(&read, db.history_retention(), AT + 2).unwrap();
            let page = history
                .page(memory_id, None, NonZeroUsize::new(20).unwrap())
                .unwrap();
            let forgotten = page
                .items
                .iter()
                .filter(|item| item.position.parts().1 == 42)
                .map(|item| &item.event.change)
                .collect::<Vec<_>>();
            assert!(
                matches!(
                    forgotten.as_slice(),
                    [
                        HistoryChange::Forgotten(_),
                        HistoryChange::FactRetracted(fact),
                        HistoryChange::RelationArchived(archived),
                        HistoryChange::RelationTombstoned(edge),
                    ] if fact.tombstoned_at.is_none()
                        && fact.evidence.len() == 1
                        && archived.id == relation_id.to_bytes()
                        && edge.id == relation_id.to_bytes()
                ),
                "{forgotten:?}"
            );
            let restored = page
                .items
                .iter()
                .filter(|item| item.position.parts().1 == 43)
                .map(|item| &item.event.change)
                .collect::<Vec<_>>();
            assert_eq!(restored.first(), Some(&&HistoryChange::Restored));
            assert_eq!(restored.iter().filter(|change| matches!(
                change,
                HistoryChange::RelationUntombstoned(edge) if edge.id == relation_id.to_bytes()
            )).count(), 1);
            assert!(restored.iter().any(|change| matches!(
                change,
                HistoryChange::EvidenceReadded(crate::space_history::HistoryEvidence::Statement { before, .. })
                    if before.tombstoned_at == Some(AT + 1)
            )));
        }

        #[test]
        fn memories_restore_refiles_lexical_postings() {
            use crate::tables::lexical_postings::{lexical_key, PostingsReader};
            use crate::LexicalAnalyzer;

            struct Words;
            impl LexicalAnalyzer for Words {
                fn fingerprint(&self) -> crate::AnalyzerFingerprint {
                    crate::AnalyzerFingerprint::new([0x12; 32])
                }

                fn terms(&self, text: &str, out: &mut Vec<String>) {
                    out.extend(text.split_whitespace().map(str::to_owned));
                }
            }

            const AT: u64 = 1_700_000_000_000_002_000;
            let (_root, db, pin, active) = open_records(0);
            let identity = pin.identity();
            let scope = RowScope::new(NAMESPACE, identity.space());
            let keys = InMemoryEntityKeys::new([9; 32]);
            let lexical = LexicalIndexing::new(&Words, &keys);
            let target = memory(1);
            let group = |tag, members| {
                let transaction = SpaceTransactionPayload::new_group(
                    identity,
                    TxnId(uuid::Uuid::from_bytes([tag; 16])),
                    AT + u64::from(tag),
                    members,
                )
                .unwrap();
                SpaceTransactionPayload::decode(&transaction.encode_to_bytes()).unwrap()
            };
            let apply = |lsn, transaction: &SpaceTransactionPayload| {
                pin.commit_space_transaction_indexed(
                    &db,
                    NAMESPACE,
                    active,
                    Lsn(lsn),
                    transaction,
                    &keys,
                    Some(&lexical),
                )
                .unwrap();
            };
            let encodes = (1..=10)
                .map(|request| {
                    let id = memory(u64::from(request));
                    let text = if id == target { "cedar cedar" } else { "birch" };
                    let speaker = (id == target).then_some("Ada");
                    let sealed =
                        seal_encode_payloads(Some(&keys), scope, id, None, text, &[]).unwrap();
                    let mut body = fingerprint_test_body(
                        id,
                        NAMESPACE,
                        identity.space(),
                        request,
                        *blake3::hash(text.as_bytes()).as_bytes(),
                    );
                    body.created_at_unix_nanos = AT;
                    body.sealed_text = sealed.sealed_text;
                    body.text_len = sealed.text_len;
                    let source = speaker.map(|name| {
                        brain_core::nodes::SourceContext::new(
                            brain_core::nodes::SourceContextParts {
                                created_at: None,
                                creator: Some(
                                    brain_core::nodes::SourceIdentity::new(name.into()).unwrap(),
                                ),
                                submitter: None,
                                audience: Vec::new(),
                                source: None,
                                attachments: Vec::new(),
                                lang: None,
                                region: None,
                                segments: Vec::new(),
                            },
                            text,
                        )
                        .unwrap()
                    });
                    body.sealed_source_context =
                        seal_encode_source_context(Some(&keys), scope, id, None, source.as_ref())
                            .unwrap();
                    let record = SpaceEncodePayload::new(identity, body.request_id, body).unwrap();
                    SpaceTransactionOperation::encode_replacing(record, None).unwrap()
                })
                .collect();
            let assert_postings = |expected: &[MemoryId], length| {
                let read = db.read_txn().unwrap();
                let key =
                    lexical_key(&read, Some(&keys), NAMESPACE.raw(), identity.space()).unwrap();
                let reader = PostingsReader::open(&read).unwrap();
                let creator = brain_core::nodes::SourceIdentity::new("Ada".into()).unwrap();
                for digest in [
                    key.digest("cedar"),
                    key.speaker_digest(&creator.lookup_name()),
                ] {
                    let ids = reader
                        .memories(&digest)
                        .unwrap()
                        .collect::<Result<Vec<_>, _>>()
                        .unwrap();
                    assert_eq!(ids, expected);
                }
                assert_eq!(
                    reader
                        .corpus(&read)
                        .unwrap()
                        .indexed_length(target)
                        .unwrap(),
                    length
                );
            };

            apply(40, &group(1, encodes));
            assert_postings(&[target], Some(2));
            let forget = SpaceTransactionOperation::forget(
                ForgetPayload {
                    memory_id: target,
                    request_id: RequestId::from([31; 16]),
                    space_id: identity.space(),
                    namespace_id: NAMESPACE,
                    mode: ForgetMode::Soft,
                    reason: ForgetReason::ClientRequest,
                },
                [31; 32],
                AT + 2,
            )
            .unwrap();
            apply(41, &group(2, vec![forget]));
            assert_postings(&[], None);
            let restore = SpaceTransactionOperation::restore(
                RestorePayload {
                    memory_id: target,
                    request_id: RequestId::from([32; 16]),
                    space_id: identity.space(),
                    namespace_id: NAMESPACE,
                },
                [32; 32],
                AT + 3,
            )
            .unwrap();
            let transaction = group(3, vec![restore]);
            for _ in 0..2 {
                apply(42, &transaction);
                assert_postings(&[target], Some(2));
            }
        }

        #[test]
        fn memories_supersede_apply() {
            use crate::space_history::HistorySnapshot;
            use crate::tables::lexical_postings::PostingsReader;
            use crate::LexicalAnalyzer;

            struct Words;
            impl LexicalAnalyzer for Words {
                fn fingerprint(&self) -> crate::AnalyzerFingerprint {
                    crate::AnalyzerFingerprint::new([0x13; 32])
                }

                fn terms(&self, text: &str, out: &mut Vec<String>) {
                    out.extend(text.split_whitespace().map(str::to_owned));
                }
            }

            const AT: u64 = 1_700_000_000_000_002_000;
            let (_root, db, pin, active) = open_records(8);
            let identity = pin.identity();
            let scope = RowScope::new(NAMESPACE, identity.space());
            let keys = InMemoryEntityKeys::new([9; 32]);
            let lexical = LexicalIndexing::new(&Words, &keys);
            let [previous, forgotten, successor, rejected] = [9, 10, 11, 12].map(memory);
            let encode = |id, request, predecessor| {
                let text = if id == forgotten {
                    "forgotten"
                } else {
                    "shared text"
                };
                let sealed = seal_encode_payloads(Some(&keys), scope, id, None, text, &[]).unwrap();
                let mut body = fingerprint_test_body(
                    id,
                    NAMESPACE,
                    identity.space(),
                    request,
                    *blake3::hash(text.as_bytes()).as_bytes(),
                );
                body.created_at_unix_nanos = AT;
                body.sealed_text = sealed.sealed_text;
                body.text_len = sealed.text_len;
                let record = SpaceEncodePayload::new(identity, body.request_id, body).unwrap();
                SpaceTransactionOperation::encode_replacing(record, predecessor).unwrap()
            };
            let group = |tag, members| {
                let transaction = SpaceTransactionPayload::new_group(
                    identity,
                    TxnId(uuid::Uuid::from_bytes([tag; 16])),
                    AT + u64::from(tag),
                    members,
                )
                .unwrap();
                SpaceTransactionPayload::decode(&transaction.encode_to_bytes()).unwrap()
            };
            let apply = |lsn, transaction: &SpaceTransactionPayload| {
                pin.commit_space_transaction_indexed(
                    &db,
                    NAMESPACE,
                    active,
                    Lsn(lsn),
                    transaction,
                    &keys,
                    Some(&lexical),
                )
            };
            let forget = |id, request, at| {
                SpaceTransactionOperation::forget(
                    ForgetPayload {
                        memory_id: id,
                        request_id: RequestId::from([request; 16]),
                        space_id: identity.space(),
                        namespace_id: NAMESPACE,
                        mode: ForgetMode::Soft,
                        reason: ForgetReason::ClientRequest,
                    },
                    [request; 32],
                    at,
                )
                .unwrap()
            };
            let row = |id: MemoryId| {
                db.read_txn()
                    .unwrap()
                    .open_table(MEMORIES_TABLE)
                    .unwrap()
                    .get(id.to_be_bytes())
                    .unwrap()
                    .map(|row| row.value())
            };
            let history = |id| {
                let read = db.read_txn().unwrap();
                HistorySnapshot::open(&read, db.history_retention(), AT + 30)
                    .unwrap()
                    .page(id, None, NonZeroUsize::new(10).unwrap())
                    .unwrap()
                    .items
            };
            let indexed_length = |id| {
                let read = db.read_txn().unwrap();
                PostingsReader::open(&read)
                    .unwrap()
                    .corpus(&read)
                    .unwrap()
                    .indexed_length(id)
                    .unwrap()
            };

            apply(
                40,
                &group(
                    1,
                    vec![encode(previous, 31, None), encode(forgotten, 32, None)],
                ),
            )
            .unwrap();
            apply(41, &group(2, vec![forget(forgotten, 33, AT + 2)])).unwrap();
            let interrupted = group(
                3,
                vec![
                    encode(successor, 34, Some(previous)),
                    encode(rejected, 35, Some(forgotten)),
                ],
            );
            assert!(matches!(
                apply(42, &interrupted),
                Err(MetadataSinkError::PredecessorForgotten(id)) if id == forgotten
            ));
            assert_eq!(row(previous).unwrap().superseded_by(), None);
            assert!(row(successor).is_none());
            assert!(row(rejected).is_none());
            assert_eq!(indexed_length(previous), Some(2));
            assert_eq!(indexed_length(successor), None);
            assert_eq!(history(previous).len(), 1);
            assert!(history(successor).is_empty());
            assert!(history(rejected).is_empty());

            let winner = group(3, vec![encode(successor, 34, Some(previous))]);
            for _ in 0..2 {
                assert_eq!(apply(42, &winner).unwrap()[0].memory_id(), successor);
            }
            let competing = group(4, vec![encode(rejected, 36, Some(previous))]);
            for _ in 0..2 {
                assert!(matches!(
                    apply(43, &competing),
                    Err(MetadataSinkError::PredecessorConflict(id)) if id == previous
                ));
            }
            assert!(row(rejected).is_none());
            assert!(history(rejected).is_empty());
            assert_eq!(row(previous).unwrap().superseded_by(), Some(successor));
            assert_eq!(row(successor).unwrap().supersedes(), Some(previous));
            assert_eq!(indexed_length(previous), None);
            assert_eq!(indexed_length(successor), Some(2));
            assert_eq!(history(successor).len(), 1);
            let events = history(previous);
            assert_eq!(events.len(), 2);
            assert_eq!(events[1].event.change, HistoryChange::Superseded);
            assert_eq!(events[1].event.by_memory, Some(successor));

            apply(43, &group(5, vec![forget(previous, 37, AT + 5)])).unwrap();
            assert!(row(previous).unwrap().is_tombstoned());
            assert_eq!(row(previous).unwrap().superseded_by(), Some(successor));
            let restore = SpaceTransactionOperation::restore(
                RestorePayload {
                    memory_id: previous,
                    namespace_id: NAMESPACE,
                    space_id: identity.space(),
                    request_id: RequestId::from([38; 16]),
                },
                [38; 32],
                AT + 6,
            )
            .unwrap();
            apply(44, &group(6, vec![restore])).unwrap();
            let restored = row(previous).unwrap();
            assert!(restored.is_active());
            assert_eq!(restored.superseded_by(), Some(successor));
            assert_eq!(indexed_length(previous), None);
            let read = db.read_txn().unwrap();
            let key = fingerprint_key(identity.space(), None, &restored.content_hash.unwrap());
            assert_eq!(
                final_entry(&read, &key).unwrap().unwrap().memory_id(),
                successor
            );
            assert_eq!(apply(42, &winner).unwrap()[0].memory_id(), successor);
            let events = history(previous);
            assert_eq!(
                events
                    .iter()
                    .map(|entry| entry.event.change.clone())
                    .collect::<Vec<_>>(),
                [
                    HistoryChange::Stored,
                    HistoryChange::Superseded,
                    HistoryChange::Forgotten(crate::space_history::HistoryForgetMode::Soft),
                    HistoryChange::Restored
                ]
            );
        }

        #[test]
        fn memories_source_erase_on_replay_and_reclaim() {
            use crate::tables::memory_source::put_memory_source;
            use brain_protocol::ops::memory::MemorySourceWire;
            use brain_storage::wal::payload::ReclaimPayload;

            const AT: u64 = 1_700_000_000_000_000_010;
            let (_root, db, pin, active) = open_records(10);
            let identity = pin.identity();
            let scope = RowScope::new(NAMESPACE, identity.space());
            let keys = InMemoryEntityKeys::new([9; 32]);
            let source = MemorySourceWire {
                client_request_id: None,
                key_id: Some([0x47; 16]),
            };
            let [hard, soft] = [memory(1), memory(2)];
            let write = db.statement_write_txn().unwrap();
            for id in [hard, soft] {
                put_memory_source(&write, Some(&keys), scope, id, &source).unwrap();
            }
            write.commit().unwrap();

            let has_source = |id: MemoryId| {
                db.read_txn()
                    .unwrap()
                    .open_table(MEMORY_SOURCE_TABLE)
                    .unwrap()
                    .get(id.to_be_bytes())
                    .unwrap()
                    .is_some()
            };
            assert!(has_source(hard));
            assert!(has_source(soft));

            let forget = |memory_id, mode, request| {
                SpaceTransactionOperation::forget(
                    ForgetPayload {
                        memory_id,
                        request_id: RequestId::from([request; 16]),
                        space_id: identity.space(),
                        namespace_id: NAMESPACE,
                        mode,
                        reason: ForgetReason::ClientRequest,
                    },
                    [request; 32],
                    AT,
                )
                .unwrap()
            };
            let group = SpaceTransactionPayload::new_group(
                identity,
                TxnId(uuid::Uuid::from_bytes([17; 16])),
                AT + 1,
                vec![
                    forget(hard, ForgetMode::Hard, 14),
                    forget(soft, ForgetMode::Soft, 15),
                ],
            )
            .unwrap();
            let group = SpaceTransactionPayload::decode(&group.encode_to_bytes()).unwrap();
            for _ in 0..2 {
                pin.commit_space_transaction_without_keys(&db, NAMESPACE, active, Lsn(42), &group)
                    .unwrap();
                assert!(
                    !has_source(hard),
                    "hard forget must erase source attribution"
                );
                assert!(
                    has_source(soft),
                    "soft forget must retain source attribution"
                );
            }

            let reclaim = ReclaimPayload {
                slot_id: soft.slot(),
                old_version: soft.version(),
                new_version: soft.version() + 1,
                memory_id: soft,
                at_unix_nanos: AT + 2,
            };
            db.apply_reclaim(43, &reclaim).unwrap();
            assert!(!has_source(soft), "reclaim must erase source attribution");
        }

        #[test]
        fn an_encode_files_its_zone_less_said_at_as_the_utc_instant_and_a_forget_drops_it() {
            use crate::tables::memory::{memories_said_between, said_at_instant};
            use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts};
            use brain_core::time::{CivilDateTime, TimePoint, TimePrecision};

            let (_root, db, pin, active) = open_records(8);
            let identity = pin.identity();
            let scope = RowScope::new(NAMESPACE, identity.space());
            let keys = InMemoryEntityKeys::new([9; 32]);
            let civil = CivilDateTime::new(2023, 5, 7, 13, 56, 0, 0).unwrap();
            let said = |id, text: &str, request, created_at: Option<CreatedAt>| {
                let sealed = seal_encode_payloads(Some(&keys), scope, id, None, text, &[]).unwrap();
                let mut body =
                    fingerprint_test_body(id, NAMESPACE, identity.space(), request, [0; 32]);
                body.content_hash = None;
                body.sealed_text = sealed.sealed_text;
                body.text_len = sealed.text_len;
                let source = created_at.map(|created_at| {
                    SourceContext::new(
                        SourceContextParts {
                            created_at: Some(created_at),
                            creator: None,
                            submitter: None,
                            audience: Vec::new(),
                            source: None,
                            attachments: Vec::new(),
                            lang: None,
                            region: None,
                            segments: Vec::new(),
                        },
                        text,
                    )
                    .unwrap()
                });
                body.sealed_source_context =
                    seal_encode_source_context(Some(&keys), scope, id, None, source.as_ref())
                        .unwrap();
                (
                    SpaceEncodePayload::new(identity, body.request_id, body).unwrap(),
                    source,
                )
            };
            let dated = memory(9);
            let zone_less =
                CreatedAt::new(TimePoint::Civil(civil), TimePrecision::Minute, None).unwrap();
            let (record, source) = said(dated, "painted a sunrise", 14, Some(zone_less));
            let stated = i64::try_from(civil.utc_nanos()).unwrap();
            assert_eq!(said_at_instant(source.as_ref().unwrap()), Some(stated));
            pin.commit_space_encode_with_keys(&db, NAMESPACE, active, Lsn(42), &record, &keys)
                .unwrap();
            let (undated_record, _) = said(memory(10), "painted a sunset", 15, None);
            pin.commit_space_encode_with_keys(
                &db,
                NAMESPACE,
                active,
                Lsn(43),
                &undated_record,
                &keys,
            )
            .unwrap();

            let indexed = |db: &MetadataDb| {
                let read = db.read_txn().unwrap();
                let rows = read.open_table(MEMORIES_TABLE).unwrap();
                let row = rows.get(dated.to_be_bytes()).unwrap().unwrap().value();
                let undated = rows.get(memory(10).to_be_bytes()).unwrap().unwrap().value();
                assert_eq!(undated.said_at_unix_nanos(), None);
                let named = memories_said_between(
                    &read,
                    scope,
                    None,
                    None,
                    std::num::NonZeroUsize::new(4).unwrap(),
                )
                .unwrap();
                (row.said_at_unix_nanos(), named.memories().to_vec())
            };
            assert_eq!(indexed(&db), (Some(stated), vec![(dated, stated)]));

            let forget = fingerprint_test_transaction(
                identity,
                vec![fingerprint_test_forget(
                    dated,
                    NAMESPACE,
                    identity.space(),
                    16,
                    ForgetMode::Hard,
                )],
            );
            pin.commit_space_transaction_with_keys(&db, NAMESPACE, active, Lsn(44), &forget, &keys)
                .unwrap();
            assert_eq!(indexed(&db), (None, Vec::new()));
        }

        #[test]
        fn a_replayed_transaction_whose_encode_was_hard_forgotten_since_commits() {
            use crate::tables::memory_source::seal_encode_source;
            use brain_protocol::ops::memory::MemorySourceWire;

            let (_root, db, pin, active) = open_records(8);
            let identity = pin.identity();
            let scope = RowScope::new(NAMESPACE, identity.space());
            let keys = InMemoryEntityKeys::new([9; 32]);
            let ids = [memory(9), memory(10), memory(11)];
            let mut members = Vec::new();
            let mut expected_sources = Vec::new();
            for (id, request) in ids.into_iter().zip(14..=16) {
                let sealed =
                    seal_encode_payloads(Some(&keys), scope, id, None, "text", &[]).unwrap();
                let mut body =
                    fingerprint_test_body(id, NAMESPACE, identity.space(), request, [0; 32]);
                body.content_hash = None;
                body.sealed_text = sealed.sealed_text;
                body.text_len = sealed.text_len;
                let source = MemorySourceWire {
                    client_request_id: None,
                    key_id: Some([request; 16]),
                };
                let sealed_source =
                    seal_encode_source(Some(&keys), scope, id, None, &source).unwrap();
                expected_sources.push(decode_sealed_payload(&sealed_source).unwrap());
                let record = SpaceEncodePayload::new(identity, body.request_id, body)
                    .unwrap()
                    .with_sealed_source(sealed_source)
                    .unwrap();
                members.push(record);
            }
            let lsn = Lsn(42);
            let group = SpaceTransactionPayload::new(
                identity,
                TxnId(uuid::Uuid::from_bytes([17; 16])),
                members,
            )
            .unwrap();
            let committed = pin
                .commit_space_transaction_with_keys(&db, NAMESPACE, active, lsn, &group, &keys)
                .unwrap();
            assert_eq!(committed.len(), 3);

            let forget = fingerprint_test_transaction(
                identity,
                vec![fingerprint_test_forget(
                    ids[1],
                    NAMESPACE,
                    identity.space(),
                    18,
                    ForgetMode::Hard,
                )],
            );
            pin.commit_space_transaction_without_keys(&db, NAMESPACE, active, Lsn(43), &forget)
                .unwrap();

            let assert_replayed = |receipts| {
                assert_eq!(committed, receipts);
                let read = db.read_txn().unwrap();
                let rows = read.open_table(MEMORIES_TABLE).unwrap();
                let sources = read.open_table(MEMORY_SOURCE_TABLE).unwrap();
                for (index, id) in ids.into_iter().enumerate() {
                    let key = id.to_be_bytes();
                    let row = rows.get(key).unwrap().unwrap().value();
                    let source = sources.get(key).unwrap().map(|row| row.value());
                    if index == 1 {
                        assert!(row.is_hard_forgotten());
                        assert!(source.is_none());
                    } else {
                        assert!(!row.is_hard_forgotten());
                        assert_eq!(source.as_ref(), Some(&expected_sources[index]));
                    }
                }
            };
            assert_replayed(
                pin.commit_space_transaction_without_keys(&db, NAMESPACE, active, lsn, &group)
                    .unwrap(),
            );
            assert_replayed(
                pin.commit_space_transaction_with_keys(&db, NAMESPACE, active, lsn, &group, &keys)
                    .unwrap(),
            );

            let write = db.statement_write_txn().unwrap();
            write
                .open_table(MEMORY_SOURCE_TABLE)
                .unwrap()
                .insert(ids[0].to_be_bytes(), expected_sources[2].clone())
                .unwrap();
            write.commit().unwrap();
            assert!(matches!(
                pin.commit_space_transaction_without_keys(&db, NAMESPACE, active, lsn, &group),
                Err(MetadataSinkError::Corruption(reason))
                    if reason == "scoped ENCODE found conflicting memory source attribution"
            ));

            let write = db.statement_write_txn().unwrap();
            {
                let mut sources = write.open_table(MEMORY_SOURCE_TABLE).unwrap();
                sources
                    .insert(ids[0].to_be_bytes(), expected_sources[0].clone())
                    .unwrap();
                sources
                    .insert(ids[1].to_be_bytes(), expected_sources[1].clone())
                    .unwrap();
            }
            write.commit().unwrap();
            assert!(matches!(
                pin.commit_space_transaction_without_keys(&db, NAMESPACE, active, lsn, &group),
                Err(MetadataSinkError::Corruption(reason))
                    if reason == "scoped ENCODE found conflicting memory source attribution"
            ));
        }

        #[test]
        fn memories_source_wal_replay() {
            use crate::tables::memory_source::seal_encode_source;
            use brain_protocol::ops::memory::MemorySourceWire;

            let (_root, db, pin, active) = open_records(8);
            let identity = pin.identity();
            let scope = RowScope::new(NAMESPACE, identity.space());
            let keys = InMemoryEntityKeys::new([9; 32]);
            let source = MemorySourceWire {
                client_request_id: Some("caller-id".to_owned().try_into().unwrap()),
                key_id: Some([0x47; 16]),
            };
            let record = |slot, request| {
                let id = memory(slot);
                let sealed =
                    seal_encode_payloads(Some(&keys), scope, id, None, "text", &[]).unwrap();
                let mut body =
                    fingerprint_test_body(id, NAMESPACE, identity.space(), request, [0; 32]);
                body.content_hash = None;
                body.sealed_text = sealed.sealed_text;
                body.text_len = sealed.text_len;
                SpaceEncodePayload::new(identity, body.request_id, body).unwrap()
            };
            let standalone = record(9, 14)
                .with_sealed_source(
                    seal_encode_source(Some(&keys), scope, memory(9), None, &source).unwrap(),
                )
                .unwrap();
            let member = record(10, 15)
                .with_sealed_source(
                    seal_encode_source(Some(&keys), scope, memory(10), None, &source).unwrap(),
                )
                .unwrap();
            let group = |members| {
                SpaceTransactionPayload::new(
                    identity,
                    TxnId(uuid::Uuid::from_bytes([17; 16])),
                    members,
                )
                .unwrap()
            };
            // A seal bound to a different memory must roll back the entire group.
            let invalid = record(11, 16)
                .with_sealed_source(member.sealed_source().to_vec())
                .unwrap();
            let bad_group = group(vec![member.clone(), invalid]);
            assert!(matches!(
                pin.commit_space_transaction_with_keys(
                    &db,
                    NAMESPACE,
                    active,
                    Lsn(43),
                    &bad_group,
                    &keys
                ),
                Err(MetadataSinkError::Corruption(_))
            ));
            {
                let read = db.read_txn().unwrap();
                let rows = read.open_table(MEMORIES_TABLE).unwrap();
                let sources = read.open_table(MEMORY_SOURCE_TABLE).unwrap();
                for slot in [10, 11] {
                    assert!(rows.get(memory(slot).to_be_bytes()).unwrap().is_none());
                    assert!(sources.get(memory(slot).to_be_bytes()).unwrap().is_none());
                }
            }
            let invalid = standalone.clone().with_sealed_source(vec![0]).unwrap();
            assert!(matches!(
                pin.commit_space_encode_with_keys(&db, NAMESPACE, active, Lsn(42), &invalid, &keys),
                Err(MetadataSinkError::Corruption(_))
            ));
            let group = group(vec![member.clone()]);
            for _ in 0..2 {
                pin.commit_space_encode_with_keys(
                    &db,
                    NAMESPACE,
                    active,
                    Lsn(42),
                    &standalone,
                    &keys,
                )
                .unwrap();
                pin.commit_space_transaction_with_keys(
                    &db,
                    NAMESPACE,
                    active,
                    Lsn(43),
                    &group,
                    &keys,
                )
                .unwrap();
            }
            // A different seal must be refused, even with the same decoded attribution.
            let other = standalone
                .clone()
                .with_sealed_source(
                    seal_encode_source(Some(&keys), scope, memory(9), None, &source).unwrap(),
                )
                .unwrap();
            assert!(matches!(
                pin.commit_space_encode_with_keys(&db, NAMESPACE, active, Lsn(42), &other, &keys),
                Err(MetadataSinkError::Corruption(_))
            ));
            let read = db.read_txn().unwrap();
            let sources = read.open_table(MEMORY_SOURCE_TABLE).unwrap();
            for (slot, record) in [(9, standalone), (10, member)] {
                let id = memory(slot);
                assert_eq!(
                    sources.get(id.to_be_bytes()).unwrap().unwrap().value(),
                    decode_sealed_payload(record.sealed_source()).unwrap(),
                );
                assert_eq!(
                    crate::tables::memory_source::get_memory_source(&read, Some(&keys), scope, id)
                        .unwrap(),
                    Some(source.clone()),
                );
            }
        }

        #[test]
        fn memories_count_links_replay_published_encode() {
            let (_root, db, pin, active) = open_records(9);
            let identity = pin.identity();
            let ids = [memory(10), memory(1)];
            let [source, target] = ids.map(NodeRef::Memory);
            let keys = InMemoryEntityKeys::new([9; 32]);
            let scope = RowScope::new(NAMESPACE, identity.space());
            let sealed =
                seal_encode_payloads(Some(&keys), scope, ids[0], None, "edge", &[]).unwrap();
            let mut body = fingerprint_test_body(ids[0], NAMESPACE, identity.space(), 14, [0; 32]);
            body.content_hash = None;
            body.sealed_text = sealed.sealed_text;
            body.text_len = sealed.text_len;
            body.edges.push(EdgePayload {
                source,
                target,
                kind: KIND,
                weight: 0.5,
                origin: EdgeOrigin::Explicit,
            });
            let record = SpaceEncodePayload::new(identity, body.request_id, body).unwrap();
            let record = SpaceEncodePayload::decode(&record.encode_to_bytes()).unwrap();

            // Published receipts reject inline edges (space_encode_receipt.rs:280).
            let lsn = Lsn(42);
            let result =
                pin.commit_space_encode_with_keys(&db, NAMESPACE, active, lsn, &record, &keys);
            assert!(matches!(
                result,
                Err(MetadataSinkError::Corruption(reason))
                    if reason == "space ENCODE insert receipts require no inline edges or opaque response"
            ));
            let body = record.body_for(identity, NAMESPACE).unwrap();
            let apply = || {
                let write = db.statement_write_txn().unwrap();
                let applied = db.apply_new_encode(
                    &write,
                    lsn.raw(),
                    body.created_at_unix_nanos,
                    body,
                    EncodeTarget::Published(pin.generation(), &keys, None),
                    None,
                );
                if applied.is_ok() {
                    write.commit().unwrap();
                }
                applied
            };
            apply().unwrap();
            assert_counts(&db, identity, ids, 1);
            // A second application of the same ENCODE is refused, so its
            // explicit edge is never counted twice.
            assert!(matches!(
                apply(),
                Err(MetadataSinkError::Corruption(reason))
                    if reason == "new ENCODE found an existing source revision"
            ));
            assert_counts(&db, identity, ids, 1);
        }
    }

    fn seed_fingerprint_test_row(
        db: &MetadataDb,
        body: &EncodePayload,
        keys: &dyn SubjectDataKeys,
    ) -> ([u8; 64], [u8; 32]) {
        let write = db.statement_write_txn().unwrap();
        let mac = ensure_dedup_mac(
            &write,
            Some(keys),
            body.namespace_id.raw(),
            body.space_id,
            body.subject.map(SubjectId::from_bytes),
        )
        .unwrap();
        let (digest, change) = FingerprintChange::encode(
            body,
            body.created_at_unix_nanos,
            &body.content_hash.unwrap(),
            &mac,
        );
        let key = change.key;
        let mut row = space_encode_memory_row(body, body.created_at_unix_nanos).unwrap();
        row.content_hash = Some(digest);
        write
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(body.memory_id.to_be_bytes(), &row)
            .unwrap();
        change.apply(&write).unwrap();
        write.commit().unwrap();
        (key, digest)
    }

    fn fingerprint_test_encode(
        identity: SpaceIdentity,
        body: EncodePayload,
    ) -> SpaceTransactionOperation {
        SpaceTransactionOperation::encode(
            SpaceEncodePayload::new(identity, body.request_id, body).unwrap(),
        )
        .unwrap()
    }

    fn fingerprint_test_forget(
        memory_id: MemoryId,
        namespace: NamespaceId,
        space: SpaceId,
        request: u8,
        mode: ForgetMode,
    ) -> SpaceTransactionOperation {
        SpaceTransactionOperation::forget(
            ForgetPayload {
                memory_id,
                request_id: RequestId::from([request; 16]),
                space_id: space,
                namespace_id: namespace,
                mode,
                reason: ForgetReason::ClientRequest,
            },
            [request; 32],
            100 + u64::from(request),
        )
        .unwrap()
    }

    fn fingerprint_test_transaction(
        identity: SpaceIdentity,
        members: Vec<SpaceTransactionOperation>,
    ) -> SpaceTransactionPayload {
        SpaceTransactionPayload::new_group(
            identity,
            TxnId(uuid::Uuid::from_bytes([21; 16])),
            1_000,
            members,
        )
        .unwrap()
    }

    fn verify_fingerprint_test(
        db: &MetadataDb,
        namespace: NamespaceId,
        identity: SpaceIdentity,
        transaction: &SpaceTransactionPayload,
        keys: Option<&dyn SubjectDataKeys>,
    ) -> Result<(), MetadataSinkError> {
        let effects = project_space_transaction(Lsn(1), transaction, identity, namespace)?;
        let read = db.read_txn().unwrap();
        let mut ledger = FingerprintLedger::default();
        ledger.fold(
            &read,
            identity,
            namespace,
            Lsn(1),
            transaction,
            &effects,
            keys,
        )?;
        ledger.verify(&read)
    }

    const SESSION_NS: NamespaceId = NamespaceId(1);

    fn session_space() -> SpaceId {
        SpaceId::from([1; 16])
    }

    fn session_db() -> (tempfile::TempDir, MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        (dir, db)
    }

    fn seed_session_memory(db: &MetadataDb, space: SpaceId, slot: u64, session: u64) -> MemoryId {
        let memory_id = MemoryId::pack(SESSION_NS.raw(), slot, 1);
        let write = db.statement_write_txn().unwrap();
        crate::test_support::write_memory(&write, RowScope::new(SESSION_NS, space), memory_id)
            .unwrap();
        let (before, after) = {
            let mut rows = write.open_table(MEMORIES_TABLE).unwrap();
            let mut row = rows.get(memory_id.to_be_bytes()).unwrap().unwrap().value();
            let before = StatsImage::of(&row);
            row.session_id = session;
            let after = StatsImage::of(&row);
            rows.insert(memory_id.to_be_bytes(), row).unwrap();
            (before, after)
        };
        let _work =
            record_transition(&write, &StatsBudget::PER_SPACE, Some(before), Some(after)).unwrap();
        refile_session_memory(&write, memory_id).unwrap();
        write.commit().unwrap();
        memory_id
    }

    fn session_forget_member(
        session: u64,
        mode: ForgetMode,
        memories: Vec<MemoryId>,
        request: u8,
    ) -> SpaceTransactionOperation {
        SpaceTransactionOperation::forget_session(
            SESSION_NS,
            session_space(),
            SessionId(session),
            mode,
            memories,
            RequestId::from([request; 16]),
            [request; 32],
            1_700_000_000_000_000_100 + u64::from(request),
        )
        .unwrap()
    }

    fn apply_session_forget(
        db: &MetadataDb,
        lsn: u64,
        member: &SpaceTransactionOperation,
    ) -> Vec<MemoryId> {
        let SpaceTransactionOperationPayload::ForgetSession {
            namespace_id,
            space_id,
            session_id,
            mode,
            memories,
        } = member.payload()
        else {
            panic!("expected a session FORGET member");
        };
        let write = db.statement_write_txn().unwrap();
        let mut history = HashMap::new();
        SessionForget {
            namespace_id: *namespace_id,
            space_id: *space_id,
            session_id: *session_id,
            mode: *mode,
            memories,
        }
        .apply(db, &write, lsn, member, &mut history)
        .unwrap();
        write.commit().unwrap();
        memories
            .iter()
            .copied()
            .filter(|memory| {
                history.get(memory).is_some_and(|events| {
                    events
                        .iter()
                        .any(|event| matches!(event.change, HistoryChange::Forgotten(_)))
                })
            })
            .collect()
    }

    fn session_row(db: &MetadataDb, memory_id: MemoryId) -> MemoryMetadata {
        db.read_txn()
            .unwrap()
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(memory_id.to_be_bytes())
            .unwrap()
            .unwrap()
            .value()
    }

    fn session_index(db: &MetadataDb, session: u64) -> Vec<MemoryId> {
        crate::space_session_index::session_memories_first_n(
            &db.read_txn().unwrap(),
            SessionId(session),
            1_000,
        )
        .unwrap()
    }

    fn stage_session_forget(db: &MetadataDb, session: u64, limit: u16) -> Vec<MemoryId> {
        crate::space_session_index::select_session_forget(
            &db.read_txn().unwrap(),
            SessionId(session),
            limit,
        )
        .unwrap()
    }

    fn restore_session_memory(db: &MetadataDb, memory_id: MemoryId, lsn: u64) -> bool {
        let write = db.statement_write_txn().unwrap();
        let restored = MetadataDb::apply_restore_in_txn(
            &write,
            lsn,
            1_700_000_000_000_000_900,
            &RestorePayload {
                memory_id,
                request_id: RequestId::from([0x77; 16]),
                space_id: session_space(),
                namespace_id: SESSION_NS,
            },
            true,
        )
        .unwrap();
        refile_session_memory(&write, memory_id).unwrap();
        write.commit().unwrap();
        restored
    }

    #[test]
    fn forget_session_replay_forgets_exactly_the_listed_set() {
        let seed = |db: &MetadataDb| {
            let mut session = Vec::new();
            for slot in [4, 2, 5, 1, 3] {
                session.push(seed_session_memory(db, session_space(), slot, 5));
            }
            session.sort();
            (session, seed_session_memory(db, session_space(), 9, 6))
        };
        let (_live_dir, live) = session_db();
        let (_replay_dir, replay) = session_db();
        let (session, other) = seed(&live);
        assert_eq!(seed(&replay), (session.clone(), other));

        let listed = stage_session_forget(&live, 5, 3);
        assert_eq!(listed, session[..3]);
        let member = session_forget_member(5, ForgetMode::Soft, listed.clone(), 0x41);
        // The session gains a memory below every listed one before the
        // record applies, and again before the replay.
        let gained = seed_session_memory(&live, session_space(), 0, 5);
        assert_eq!(seed_session_memory(&replay, session_space(), 0, 5), gained);
        assert_eq!(stage_session_forget(&live, 5, 3)[0], gained);

        assert_eq!(apply_session_forget(&live, 20, &member), listed);
        assert_eq!(apply_session_forget(&replay, 20, &member), listed);
        for memory_id in session.iter().chain([&gained, &other]) {
            assert_eq!(
                session_row(&live, *memory_id),
                session_row(&replay, *memory_id)
            );
        }
        for memory_id in &listed {
            assert!(!session_row(&live, *memory_id).is_active());
        }
        let mut remaining = vec![gained];
        remaining.extend_from_slice(&session[3..]);
        assert_eq!(session_index(&live, 5), remaining);
        assert_eq!(session_index(&replay, 5), remaining);

        let before = session_row(&live, listed[0]);
        assert!(apply_session_forget(&live, 21, &member).is_empty());
        assert_eq!(session_row(&live, listed[0]), before);
        assert_eq!(session_index(&live, 5), remaining);
        assert!(session_row(&live, other).is_active());
        assert_eq!(session_index(&live, 6), vec![other]);
    }

    #[test]
    fn forget_session_soft_is_revertible() {
        let (_dir, db) = session_db();
        let memories = [1, 2].map(|slot| seed_session_memory(&db, session_space(), slot, 5));
        let member = session_forget_member(5, ForgetMode::Soft, memories.to_vec(), 0x43);
        assert_eq!(apply_session_forget(&db, 30, &member), memories);
        for memory_id in memories {
            let row = session_row(&db, memory_id);
            assert!(!row.is_active());
            assert!(!row.is_hard_forgotten());
            assert_eq!(row.tombstoned_at_unix_nanos, Some(member.timestamp_ns()));
            assert_eq!(row.forgot_at_unix_nanos, None);
        }
        assert!(session_index(&db, 5).is_empty());

        assert!(restore_session_memory(&db, memories[0], 31));
        assert!(session_row(&db, memories[0]).is_active());
        assert_eq!(session_index(&db, 5), vec![memories[0]]);
        assert!(!session_row(&db, memories[1]).is_active());
    }

    #[test]
    fn memories_forget_cascade_session_replay_uses_store_grace() {
        let (_dir, db) = session_db();
        let db = db.with_forget_grace(ForgetGrace::new(ONE_DAY).unwrap());
        let space = session_space();
        let scope = RowScope::new(SESSION_NS, space);
        let memory_id = seed_session_memory(&db, space, 1, 5);
        let subject_id = seed_session_memory(&db, space, 2, 5);
        let member = session_forget_member(5, ForgetMode::Soft, vec![memory_id], 0x44);
        let forgot_at = member.timestamp_ns();
        seed_statement_with_evidence(
            &db,
            scope,
            SessionId(5),
            subject_id,
            memory_id,
            forgot_at - 1,
        );

        assert_eq!(apply_session_forget(&db, 30, &member), vec![memory_id]);
        assert_one_day_undo_rows(&db, scope, memory_id, forgot_at);
    }

    /// A session FORGET moves every listed memory's slot from its live
    /// bitmaps to Tombstoned and leaves the rest of the session indexed; a
    /// restore moves one back. The index equals a recount throughout.
    #[test]
    fn forget_session_moves_the_listed_slots_to_tombstoned() {
        use crate::space_stats::{
            reconcile_space_stats, RedbSpaceStats, SpaceStatsHeader, StatsAnswer, StatsDimension,
            StatsProvider, StatsReconcile, SPACE_STATS_TABLE,
        };
        let scope = RowScope::new(SESSION_NS, session_space());
        let cardinality = |db: &MetadataDb, dimension| {
            let read = db.read_txn().unwrap();
            RedbSpaceStats::new(&read, scope)
                .cardinality(dimension)
                .unwrap()
        };
        let matches_recount = |db: &MetadataDb| {
            let write = db.statement_write_txn().unwrap();
            let outcome = reconcile_space_stats(&write, &StatsBudget::PER_SPACE, scope).unwrap();
            write.abort().unwrap();
            outcome == StatsReconcile::Exact
        };
        let (_dir, db) = session_db();
        let write = db.statement_write_txn().unwrap();
        let key = (scope.namespace_id, scope.space_id_bytes, 0xff, 0, 0);
        let ready = SpaceStatsHeader::ready(Default::default());
        write
            .open_table(SPACE_STATS_TABLE)
            .unwrap()
            .insert(key, ready.encode_for(&key).as_slice())
            .unwrap();
        write.commit().unwrap();
        let listed = [1, 2].map(|slot| seed_session_memory(&db, session_space(), slot, 5));
        let kept = seed_session_memory(&db, session_space(), 3, 5);
        assert_eq!(
            cardinality(&db, StatsDimension::Session(5)),
            StatsAnswer::Exact(3)
        );
        assert!(matches_recount(&db));

        let member = session_forget_member(5, ForgetMode::Soft, listed.to_vec(), 0x48);
        assert_eq!(apply_session_forget(&db, 50, &member), listed);
        assert_eq!(
            cardinality(&db, StatsDimension::Session(5)),
            StatsAnswer::Exact(1)
        );
        assert_eq!(
            cardinality(&db, StatsDimension::Tombstoned),
            StatsAnswer::Exact(2)
        );
        let read = db.read_txn().unwrap();
        let StatsAnswer::Exact(tombstoned) = RedbSpaceStats::new(&read, scope)
            .members(StatsDimension::Tombstoned)
            .unwrap()
        else {
            panic!("tombstones are indexed");
        };
        drop(read);
        assert_eq!(
            tombstoned.iter().collect::<Vec<_>>(),
            listed.map(|id| id.slot())
        );
        assert!(session_row(&db, kept).is_active());
        assert!(matches_recount(&db));

        assert!(restore_session_memory(&db, listed[0], 51));
        assert_eq!(
            cardinality(&db, StatsDimension::Session(5)),
            StatsAnswer::Exact(2)
        );
        assert!(matches_recount(&db));
    }

    #[test]
    fn forget_session_hard_is_final() {
        let (_dir, db) = session_db();
        let memory_id = seed_session_memory(&db, session_space(), 1, 5);
        let member = session_forget_member(5, ForgetMode::Hard, vec![memory_id], 0x44);
        assert_eq!(apply_session_forget(&db, 40, &member), vec![memory_id]);
        let row = session_row(&db, memory_id);
        assert!(!row.is_active());
        assert!(row.is_hard_forgotten());
        assert_eq!(row.forgot_at_unix_nanos, Some(member.timestamp_ns()));

        assert!(!restore_session_memory(&db, memory_id, 41));
        assert!(!session_row(&db, memory_id).is_active());
        assert!(session_index(&db, 5).is_empty());
        assert!(apply_session_forget(&db, 42, &member).is_empty());
    }

    #[test]
    fn forget_session_hard_leaves_a_soft_forgotten_listed_memory_as_it_is() {
        let (_dir, db) = session_db();
        let memory_id = seed_session_memory(&db, session_space(), 1, 5);
        let soft = session_forget_member(5, ForgetMode::Soft, vec![memory_id], 0x46);
        assert_eq!(apply_session_forget(&db, 43, &soft), vec![memory_id]);
        let soft_row = session_row(&db, memory_id);
        let hard = session_forget_member(5, ForgetMode::Hard, vec![memory_id], 0x47);
        assert!(apply_session_forget(&db, 44, &hard).is_empty());
        assert_eq!(session_row(&db, memory_id), soft_row);
        assert!(!soft_row.is_hard_forgotten());
    }

    #[test]
    fn forget_session_leaves_other_sessions_and_spaces() {
        let (_dir, db) = session_db();
        let target = seed_session_memory(&db, session_space(), 1, 5);
        let sibling_session = seed_session_memory(&db, session_space(), 2, 6);
        let foreign_space = seed_session_memory(&db, SpaceId::from([2; 16]), 3, 5);
        let absent = MemoryId::pack(SESSION_NS.raw(), 4, 1);
        let sibling_before = session_row(&db, sibling_session);
        let foreign_before = session_row(&db, foreign_space);

        let member = session_forget_member(
            5,
            ForgetMode::Hard,
            vec![target, sibling_session, foreign_space, absent],
            0x45,
        );
        assert_eq!(apply_session_forget(&db, 50, &member), vec![target]);
        assert!(!session_row(&db, target).is_active());
        assert_eq!(session_row(&db, sibling_session), sibling_before);
        assert_eq!(session_row(&db, foreign_space), foreign_before);
        assert_eq!(session_index(&db, 6), vec![sibling_session]);
        let read = db.read_txn().unwrap();
        assert!(read
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(absent.to_be_bytes())
            .unwrap()
            .is_none());
        let idempotency = read.open_table(IDEMPOTENCY_TABLE).unwrap();
        assert!(idempotency
            .get(&<[u8; 16]>::from(member.request_id()))
            .unwrap()
            .is_none());
    }

    #[test]
    fn forget_session_repair_effects_follow_the_listed_memories_exactly() {
        let (namespace, space, identity) = fingerprint_test_identity();
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let unlisted = MemoryId::pack(namespace.raw(), 2, 1);
        let body = fingerprint_test_body(memory_id, namespace, space, 23, [24; 32]);
        let session_forget = |session: SessionId, mode, memories, request: u8| {
            SpaceTransactionOperation::forget_session(
                namespace,
                space,
                session,
                mode,
                memories,
                RequestId::from([request; 16]),
                [request; 32],
                100 + u64::from(request),
            )
            .unwrap()
        };
        let listed =
            |mode, request| session_forget(body.session_id, mode, vec![memory_id], request);
        let effects = |members| {
            let transaction = fingerprint_test_transaction(identity, members);
            project_space_transaction(Lsn(1), &transaction, identity, namespace).unwrap()
        };
        let forgotten = |members| effects(members).forgotten.get(&memory_id).copied();
        let encode = || fingerprint_test_encode(identity, body.clone());

        assert_eq!(
            forgotten(vec![encode(), listed(ForgetMode::Soft, 30)]),
            Some((130, None))
        );
        assert_eq!(
            forgotten(vec![encode(), listed(ForgetMode::Hard, 30)]),
            Some((130, Some(130)))
        );
        // A listed memory that is no longer active is left as it is.
        assert_eq!(
            forgotten(vec![
                encode(),
                listed(ForgetMode::Soft, 30),
                listed(ForgetMode::Hard, 31),
            ]),
            Some((130, None))
        );
        assert_eq!(
            forgotten(vec![
                encode(),
                fingerprint_test_forget(memory_id, namespace, space, 29, ForgetMode::Soft),
                listed(ForgetMode::Hard, 30),
            ]),
            Some((129, None))
        );
        assert_eq!(
            forgotten(vec![
                encode(),
                listed(ForgetMode::Hard, 30),
                fingerprint_test_forget(memory_id, namespace, space, 32, ForgetMode::Soft),
            ]),
            Some((132, Some(130)))
        );
        assert_eq!(
            forgotten(vec![
                encode(),
                listed(ForgetMode::Soft, 30),
                SpaceTransactionOperation::restore(
                    RestorePayload {
                        memory_id,
                        request_id: RequestId::from([31; 16]),
                        space_id: space,
                        namespace_id: namespace,
                    },
                    [31; 32],
                    131,
                )
                .unwrap(),
                listed(ForgetMode::Hard, 32),
            ]),
            Some((132, Some(132)))
        );
        // Another session, or a list without the memory, leaves it live.
        assert_eq!(
            forgotten(vec![
                encode(),
                session_forget(SessionId(9), ForgetMode::Hard, vec![memory_id], 33),
            ]),
            None
        );
        let unlisted_effects = effects(vec![
            encode(),
            session_forget(body.session_id, ForgetMode::Hard, vec![unlisted], 34),
        ]);
        assert_eq!(unlisted_effects.forgotten.get(&memory_id), None);
        assert!(unlisted_effects.encode_survives(memory_id));
        assert_eq!(
            unlisted_effects.session_listed.get(&unlisted),
            Some(&body.session_id)
        );
        assert!(!effects(vec![encode(), listed(ForgetMode::Hard, 35)]).encode_survives(memory_id));
    }

    #[test]
    fn forget_session_repair_requires_listed_memories_outside_the_range_inactive() {
        let (_dir, db) = session_db();
        let target = seed_session_memory(&db, session_space(), 1, 5);
        let sibling = seed_session_memory(&db, session_space(), 2, 6);
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes([2; 16]),
            session_space(),
            uuid::Uuid::from_bytes([3; 16]),
        )
        .unwrap();
        let listed: HashMap<MemoryId, SessionId> =
            [(target, SessionId(5)), (sibling, SessionId(5))]
                .into_iter()
                .collect();
        let session_transaction = |members| {
            SpaceTransactionPayload::new_group(
                identity,
                TxnId(uuid::Uuid::from_bytes([22; 16])),
                1_800_000_000_000_000_000,
                members,
            )
            .unwrap()
        };
        let verify = |db: &MetadataDb| {
            verify_session_listed_forgets(&db.read_txn().unwrap(), SESSION_NS, identity, &listed)
        };
        assert!(matches!(verify(&db), Err(MetadataSinkError::Corruption(_))));
        let member = session_forget_member(5, ForgetMode::Soft, vec![target, sibling], 0x48);
        assert_eq!(apply_session_forget(&db, 60, &member), vec![target]);
        verify(&db).unwrap();
        assert!(session_row(&db, sibling).is_active());

        let mut effects = SpaceTransactionEffects::new(identity, SESSION_NS);
        effects
            .fold(Lsn(2), &session_transaction(vec![member]))
            .unwrap();
        assert_eq!(effects.session_listed, listed);
        let restore = SpaceTransactionOperation::restore(
            RestorePayload {
                memory_id: target,
                request_id: RequestId::from([0x49; 16]),
                space_id: session_space(),
                namespace_id: SESSION_NS,
            },
            [0x49; 32],
            1_700_000_000_000_000_200,
        )
        .unwrap();
        effects
            .fold(Lsn(3), &session_transaction(vec![restore]))
            .unwrap();
        assert_eq!(effects.session_listed.get(&target), None);
    }

    #[test]
    fn forget_session_repair_fingerprints_require_the_removed_entry() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
        let (namespace, space, identity) = fingerprint_test_identity();
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let keys = InMemoryEntityKeys::new([22; 32]);
        let body = fingerprint_test_body(memory_id, namespace, space, 23, [24; 32]);
        let (key, _) = seed_fingerprint_test_row(&db, &body, &keys);
        let session_forget = |session: SessionId, request: u8| {
            SpaceTransactionOperation::forget_session(
                namespace,
                space,
                session,
                ForgetMode::Soft,
                vec![memory_id],
                RequestId::from([request; 16]),
                [request; 32],
                100 + u64::from(request),
            )
            .unwrap()
        };
        let member = session_forget(body.session_id, 34);
        let encode = || fingerprint_test_encode(identity, body.clone());
        let transaction = fingerprint_test_transaction(identity, vec![encode(), member]);
        let other_session = fingerprint_test_transaction(
            identity,
            vec![encode(), session_forget(SessionId(9), 35)],
        );
        {
            let write = db.statement_write_txn().unwrap();
            refile_session_memory(&write, memory_id).unwrap();
            write.commit().unwrap();
        }
        assert!(forget_fingerprint_entry(&db, &key).is_some());
        assert!(matches!(
            verify_fingerprint_test(&db, namespace, identity, &transaction, Some(&keys)),
            Err(MetadataSinkError::Corruption(_))
        ));
        verify_fingerprint_test(&db, namespace, identity, &other_session, Some(&keys)).unwrap();

        assert_eq!(
            apply_session_forget(&db, 2, &transaction.members()[1]),
            vec![memory_id]
        );
        assert_eq!(forget_fingerprint_entry(&db, &key), None);
        verify_fingerprint_test(&db, namespace, identity, &transaction, Some(&keys)).unwrap();
        assert!(matches!(
            verify_fingerprint_test(&db, namespace, identity, &other_session, Some(&keys)),
            Err(MetadataSinkError::Corruption(_))
        ));
    }

    #[test]
    fn space_txn_fingerprint_accepts_keyed_dedup_survivor() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
        let (namespace, space, identity) = fingerprint_test_identity();
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let keys = InMemoryEntityKeys::new([22; 32]);
        let body = fingerprint_test_body(memory_id, namespace, space, 23, [24; 32]);
        seed_fingerprint_test_row(&db, &body, &keys);
        let transaction =
            fingerprint_test_transaction(identity, vec![fingerprint_test_encode(identity, body)]);

        verify_fingerprint_test(&db, namespace, identity, &transaction, Some(&keys)).unwrap();
    }

    #[test]
    fn space_txn_fingerprint_rejects_a_wrong_row_digest() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
        let (namespace, space, identity) = fingerprint_test_identity();
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let keys = InMemoryEntityKeys::new([22; 32]);
        let body = fingerprint_test_body(memory_id, namespace, space, 23, [24; 32]);
        let (_, mut wrong_digest) = seed_fingerprint_test_row(&db, &body, &keys);
        let transaction =
            fingerprint_test_transaction(identity, vec![fingerprint_test_encode(identity, body)]);

        wrong_digest[0] ^= 1;
        let write = db.statement_write_txn().unwrap();
        {
            let mut rows = write.open_table(MEMORIES_TABLE).unwrap();
            let mut row = rows.get(memory_id.to_be_bytes()).unwrap().unwrap().value();
            row.content_hash = Some(wrong_digest);
            rows.insert(memory_id.to_be_bytes(), &row).unwrap();
        }
        write.commit().unwrap();

        let error = verify_fingerprint_test(&db, namespace, identity, &transaction, Some(&keys))
            .unwrap_err();
        assert!(matches!(
            error,
            MetadataSinkError::Corruption(reason)
                if reason == "pending repair requires the keyed ENCODE fingerprint digest"
        ));
    }

    #[test]
    fn space_txn_fingerprint_rejects_a_back_reference_on_a_hashless_encode() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
        let (namespace, space, identity) = fingerprint_test_identity();
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let keys = InMemoryEntityKeys::new([22; 32]);
        let body = fingerprint_test_body(memory_id, namespace, space, 23, [24; 32]);
        seed_fingerprint_test_row(&db, &body, &keys);

        let mut hashless = body.clone();
        hashless.content_hash = None;
        let transaction = fingerprint_test_transaction(
            identity,
            vec![fingerprint_test_encode(identity, hashless)],
        );

        let error = verify_fingerprint_test(&db, namespace, identity, &transaction, Some(&keys))
            .unwrap_err();
        assert!(matches!(
            error,
            MetadataSinkError::Corruption(reason)
                if reason == "an ENCODE with no content hash has a fingerprint back-reference"
        ));
    }

    #[test]
    fn space_txn_fingerprint_rejects_a_wrong_owner() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
        let (namespace, space, identity) = fingerprint_test_identity();
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let keys = InMemoryEntityKeys::new([25; 32]);
        let body = fingerprint_test_body(memory_id, namespace, space, 26, [27; 32]);
        let (key, _) = seed_fingerprint_test_row(&db, &body, &keys);
        let transaction =
            fingerprint_test_transaction(identity, vec![fingerprint_test_encode(identity, body)]);
        let write = db.statement_write_txn().unwrap();
        write
            .open_table(FINGERPRINTS_TABLE)
            .unwrap()
            .insert(
                &key,
                &FingerprintEntry::new(MemoryId::pack(namespace.raw(), 2, 1), 36),
            )
            .unwrap();
        write.commit().unwrap();

        assert!(
            verify_fingerprint_test(&db, namespace, identity, &transaction, Some(&keys)).is_err()
        );
    }

    #[test]
    fn space_txn_fingerprint_refuses_a_missing_mac_without_minting_one() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
        let (namespace, space, identity) = fingerprint_test_identity();
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let keys = InMemoryEntityKeys::new([28; 32]);
        let body = fingerprint_test_body(memory_id, namespace, space, 29, [30; 32]);
        seed_fingerprint_test_row(&db, &body, &keys);
        let transaction =
            fingerprint_test_transaction(identity, vec![fingerprint_test_encode(identity, body)]);
        let mac_key = crate::tables::fingerprint::dedup_mac_key_row(space, None);
        let write = db.statement_write_txn().unwrap();
        write
            .open_table(crate::tables::fingerprint::DEDUP_MAC_KEYS_TABLE)
            .unwrap()
            .remove(&mac_key)
            .unwrap();
        write.commit().unwrap();

        let error = verify_fingerprint_test(&db, namespace, identity, &transaction, Some(&keys))
            .unwrap_err();
        assert!(matches!(
            error,
            MetadataSinkError::Corruption(reason)
                if reason == "pending repair deduplicated ENCODE is missing its scoped MAC key"
        ));
        let read = db.read_txn().unwrap();
        assert!(read
            .open_table(crate::tables::fingerprint::DEDUP_MAC_KEYS_TABLE)
            .unwrap()
            .get(&mac_key)
            .unwrap()
            .is_none());
    }

    #[test]
    fn space_txn_fingerprint_rejects_stale_forgotten_entry() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
        let (namespace, space, identity) = fingerprint_test_identity();
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let keys = InMemoryEntityKeys::new([31; 32]);
        let body = fingerprint_test_body(memory_id, namespace, space, 32, [33; 32]);
        seed_fingerprint_test_row(&db, &body, &keys);
        let transaction = fingerprint_test_transaction(
            identity,
            vec![
                fingerprint_test_encode(identity, body),
                fingerprint_test_forget(memory_id, namespace, space, 34, ForgetMode::Soft),
            ],
        );

        assert!(
            verify_fingerprint_test(&db, namespace, identity, &transaction, Some(&keys)).is_err()
        );
    }

    #[test]
    fn space_txn_fingerprint_hard_erasure_is_key_free() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
        let (namespace, space, identity) = fingerprint_test_identity();
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let keys = InMemoryEntityKeys::new([35; 32]);
        let body = fingerprint_test_body(memory_id, namespace, space, 36, [37; 32]);
        let (key, _) = seed_fingerprint_test_row(&db, &body, &keys);
        let transaction = fingerprint_test_transaction(
            identity,
            vec![
                fingerprint_test_encode(identity, body),
                fingerprint_test_forget(memory_id, namespace, space, 38, ForgetMode::Hard),
            ],
        );
        let write = db.statement_write_txn().unwrap();
        write
            .open_table(FINGERPRINTS_TABLE)
            .unwrap()
            .remove(&key)
            .unwrap();
        write.commit().unwrap();

        verify_fingerprint_test(&db, namespace, identity, &transaction, None).unwrap();
    }

    #[test]
    fn space_txn_fingerprint_accepts_cleanup_when_table_is_absent() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
        let (namespace, space, identity) = fingerprint_test_identity();
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let mut row = MemoryMetadata::new_active(
            memory_id,
            namespace,
            space,
            SessionId::NONE,
            memory_id.slot(),
            memory_id.version(),
            None,
            crate::statement::resolve::tier_from_byte(0).unwrap(),
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            1,
            1,
        );
        row.content_hash = Some([48; 32]);
        let write = db.statement_write_txn().unwrap();
        write
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(memory_id.to_be_bytes(), &row)
            .unwrap();
        write.commit().unwrap();
        let transaction = fingerprint_test_transaction(
            identity,
            vec![fingerprint_test_forget(
                memory_id,
                namespace,
                space,
                49,
                ForgetMode::Soft,
            )],
        );

        verify_fingerprint_test(&db, namespace, identity, &transaction, None).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn an_allow_duplicates_encode_enters_the_fingerprint_index() {
        use crate::registry::keys::InMemorySpaceKeys;
        use crate::tables::fingerprint::dedup_mac;
        use std::sync::Arc;

        let (root, db, pin, _) = published_link_replay::open_records(0);
        let identity = pin.identity();
        let namespace = NamespaceId(7);
        let space = identity.space();
        let scope = RowScope::new(namespace, space);
        let keys = Arc::new(InMemoryEntityKeys::new([39; 32]));
        let preimage = [41; 32];
        let record = |slot, request| {
            let id = MemoryId::pack(namespace.raw(), slot, 1);
            let mut body = fingerprint_test_body(id, namespace, space, request, preimage);
            let sealed =
                seal_encode_payloads(Some(keys.as_ref()), scope, id, None, "text", &[]).unwrap();
            body.sealed_text = sealed.sealed_text;
            body.text_len = sealed.text_len;
            SpaceEncodePayload::new(identity, body.request_id, body).unwrap()
        };
        let apply = |db: &MetadataDb, lsn, record: &SpaceEncodePayload| {
            let write = db.statement_write_txn().unwrap();
            pin.write_space_encode(db, &write, namespace, Lsn(lsn), record, keys.as_ref(), None)
                .unwrap();
            write.commit().unwrap();
        };
        let assert_index = |db: &MetadataDb, record: &SpaceEncodePayload| {
            let body = record.body_for(identity, namespace).unwrap();
            let read = db.read_txn().unwrap();
            let row = read
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(body.memory_id.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            assert!(row.content_hash.is_some(), "ENCODE row needs a fingerprint");
            let digest = dedup_mac(&read, Some(keys.as_ref()), namespace.raw(), space, None)
                .unwrap()
                .unwrap()
                .digest(&preimage);
            assert_eq!(row.content_hash, Some(digest));
            let key = fingerprint_key(space, None, &digest);
            let table = read.open_table(FINGERPRINTS_TABLE).unwrap();
            assert_eq!(
                table.get(&key).unwrap().unwrap().value(),
                FingerprintEntry::new(body.memory_id, body.created_at_unix_nanos),
            );
        };

        let first = record(1, 40);
        apply(&db, 42, &first);
        assert_index(&db, &first);
        let second = record(2, 42);
        apply(&db, 43, &second);
        assert_index(&db, &second);

        let fresh = MetadataDb::open(root.path().join("replay.redb"))
            .unwrap()
            .with_entity_keys(keys.clone())
            .with_space_keys(Arc::new(InMemorySpaceKeys::new()));
        let replay = SpaceEncodePayload::decode(&first.encode_to_bytes()).unwrap();
        let body = replay.body_for(identity, namespace).unwrap();
        fresh
            .apply_encode(42, body.created_at_unix_nanos, body)
            .unwrap();
        assert_index(&fresh, &first);
    }

    #[test]
    fn space_txn_fingerprint_ordered_reuse_selects_later_owner() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
        let (namespace, space, identity) = fingerprint_test_identity();
        let keys = InMemoryEntityKeys::new([39; 32]);
        let first = fingerprint_test_body(
            MemoryId::pack(namespace.raw(), 1, 1),
            namespace,
            space,
            40,
            [41; 32],
        );
        let second = fingerprint_test_body(
            MemoryId::pack(namespace.raw(), 2, 1),
            namespace,
            space,
            42,
            [41; 32],
        );
        let (key, digest) = seed_fingerprint_test_row(&db, &first, &keys);
        let write = db.statement_write_txn().unwrap();
        let row = write
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(first.memory_id.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        FingerprintChange::forget(&row)
            .unwrap()
            .apply(&write)
            .unwrap();
        assert!(write
            .open_table(FINGERPRINTS_TABLE)
            .unwrap()
            .get(&key)
            .unwrap()
            .is_none());
        write.commit().unwrap();

        let (later_key, _) = seed_fingerprint_test_row(&db, &second, &keys);
        assert_eq!(key, later_key);
        let later_entry = FingerprintEntry::new(second.memory_id, second.created_at_unix_nanos);
        let transaction = fingerprint_test_transaction(
            identity,
            vec![
                fingerprint_test_forget(first.memory_id, namespace, space, 43, ForgetMode::Soft),
                fingerprint_test_encode(identity, second),
            ],
        );

        verify_fingerprint_test(&db, namespace, identity, &transaction, Some(&keys)).unwrap();
        let read = db.read_txn().unwrap();
        assert_eq!(
            read.open_table(FINGERPRINTS_TABLE)
                .unwrap()
                .get(&key)
                .unwrap()
                .unwrap()
                .value(),
            later_entry
        );
        drop(read);

        let write = db.statement_write_txn().unwrap();
        FingerprintChange::insert(&first, first.created_at_unix_nanos, digest)
            .apply(&write)
            .unwrap();
        write.commit().unwrap();
        let error = verify_fingerprint_test(&db, namespace, identity, &transaction, Some(&keys))
            .unwrap_err();
        assert!(matches!(
            error,
            MetadataSinkError::Corruption(reason)
                if reason == "pending repair requires the ordered final fingerprint index"
        ));
    }

    #[test]
    fn restore_enqueues_the_memory_for_linking() {
        let (_dir, db) = session_db();
        let txn = db.write_txn().unwrap();
        crate::space_link::materialize_space_link_tables(&txn).unwrap();
        txn.commit().unwrap();
        let space_id = session_space();
        let restored = seed_session_memory(&db, space_id, 1, 5);
        let active = seed_session_memory(&db, space_id, 2, 5);
        let hard = seed_session_memory(&db, space_id, 3, 5);
        let shard = seed_session_memory(&db, space_id, 4, 5);
        let foreign = seed_session_memory(&db, space_id, 5, 5);
        for (memory_id, mode) in [
            (restored, ForgetMode::Soft),
            (hard, ForgetMode::Hard),
            (shard, ForgetMode::Soft),
            (foreign, ForgetMode::Soft),
        ] {
            let slot = memory_id.slot();
            seed_forget(
                &db,
                slot,
                100 + slot,
                &ForgetPayload {
                    memory_id,
                    request_id: RequestId::from([slot as u8; 16]),
                    space_id,
                    namespace_id: SESSION_NS,
                    mode,
                    reason: ForgetReason::ClientRequest,
                },
            );
        }
        let payload = |memory_id, namespace_id: NamespaceId, request| RestorePayload {
            memory_id,
            request_id: RequestId::from([request; 16]),
            space_id,
            namespace_id,
        };
        let apply = |lsn, at, payload: &RestorePayload| {
            let txn = db.write_txn().unwrap();
            let changed = MetadataDb::apply_restore_in_txn(&txn, lsn, at, payload, true).unwrap();
            txn.commit().unwrap();
            changed
        };
        let assert_queue = || {
            let txn = db.read_txn().unwrap();
            assert_eq!(crate::link_queue(&txn, 8).unwrap(), [restored]);
            let table = txn
                .open_table(redb::TableDefinition::<[u8; 16], u64>::new(
                    "__space_link_queue",
                ))
                .unwrap();
            assert_eq!(
                table.get(restored.to_be_bytes()).unwrap().unwrap().value(),
                200
            );
        };

        let record = payload(restored, SESSION_NS, 10);
        assert!(apply(10, 200, &record));
        assert_queue();
        assert!(!apply(10, 200, &record));
        assert!(!apply(11, 201, &payload(restored, SESSION_NS, 11)));
        assert!(!apply(12, 202, &payload(active, SESSION_NS, 12)));
        assert!(!apply(13, 203, &payload(hard, SESSION_NS, 13)));
        assert!(!apply(14, 204, &payload(foreign, NamespaceId(2), 14)));
        seed_restore(&db, 15, 205, &payload(shard, SESSION_NS, 15));
        assert!(session_row(&db, shard).is_active());
        assert!(!session_row(&db, foreign).is_active());
        assert_queue();
    }

    #[test]
    fn space_txn_fingerprint_accepts_racing_restores_of_one_memory() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
        let (namespace, space, identity) = fingerprint_test_identity();
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let keys = InMemoryEntityKeys::new([60; 32]);
        let body = fingerprint_test_body(memory_id, namespace, space, 61, [62; 32]);
        let (key, _) = seed_fingerprint_test_row(&db, &body, &keys);
        let encoded = FingerprintEntry::new(memory_id, body.created_at_unix_nanos);
        let fingerprint = |db: &MetadataDb| {
            db.read_txn()
                .unwrap()
                .open_table(FINGERPRINTS_TABLE)
                .unwrap()
                .get(&key)
                .unwrap()
                .map(|entry| entry.value())
        };
        let forget = ForgetPayload {
            memory_id,
            request_id: RequestId::from([63; 16]),
            space_id: space,
            namespace_id: namespace,
            mode: ForgetMode::Soft,
            reason: ForgetReason::ClientRequest,
        };
        seed_forget(&db, 2, 300, &forget);
        assert_eq!(fingerprint(&db), None);

        // Both restores were admitted while the memory was forgotten; only
        // the first re-activates it.
        let restore = |request: u8, lsn: u64, at: u64| {
            let payload = RestorePayload {
                memory_id,
                request_id: RequestId::from([request; 16]),
                space_id: space,
                namespace_id: namespace,
            };
            seed_restore(&db, lsn, at, &payload);
            SpaceTransactionPayload::new_group(
                identity,
                TxnId(uuid::Uuid::from_bytes([request; 16])),
                at,
                vec![SpaceTransactionOperation::restore(payload, [request; 32], at).unwrap()],
            )
            .unwrap()
        };
        let first = restore(64, 3, 400);
        let second = restore(65, 4, 500);
        assert_eq!(fingerprint(&db), Some(encoded));

        for range in [vec![&first, &second], vec![&second]] {
            let read = db.read_txn().unwrap();
            let mut ledger = FingerprintLedger::default();
            for (offset, transaction) in (3..).zip(range) {
                let effects =
                    project_space_transaction(Lsn(offset), transaction, identity, namespace)
                        .unwrap();
                ledger
                    .fold(
                        &read,
                        identity,
                        namespace,
                        Lsn(offset),
                        transaction,
                        &effects,
                        Some(&keys),
                    )
                    .unwrap();
            }
            ledger.verify(&read).unwrap();
        }
    }

    #[test]
    fn space_txn_fingerprint_rejects_missing_erased_back_reference() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
        let (namespace, space, identity) = fingerprint_test_identity();
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let keys = InMemoryEntityKeys::new([44; 32]);
        let body = fingerprint_test_body(memory_id, namespace, space, 45, [46; 32]);
        seed_fingerprint_test_row(&db, &body, &keys);
        let transaction = fingerprint_test_transaction(
            identity,
            vec![
                fingerprint_test_encode(identity, body),
                fingerprint_test_forget(memory_id, namespace, space, 47, ForgetMode::Hard),
            ],
        );
        let write = db.statement_write_txn().unwrap();
        let mut rows = write.open_table(MEMORIES_TABLE).unwrap();
        let mut row = rows.get(memory_id.to_be_bytes()).unwrap().unwrap().value();
        row.content_hash = None;
        rows.insert(memory_id.to_be_bytes(), &row).unwrap();
        drop(rows);
        write.commit().unwrap();

        assert!(verify_fingerprint_test(&db, namespace, identity, &transaction, None).is_err());
    }

    fn forget_fingerprint_fixture(
        owner_of_key: u8,
    ) -> (
        tempfile::TempDir,
        MetadataDb,
        MemoryId,
        [u8; 64],
        ForgetPayload,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
        let (namespace, space, _) = fingerprint_test_identity();
        let forgotten = MemoryId::pack(namespace.raw(), 1, 1);
        let other = MemoryId::pack(namespace.raw(), 1, 2);
        let keys = InMemoryEntityKeys::new([22; 32]);
        let body = fingerprint_test_body(forgotten, namespace, space, 23, [24; 32]);
        let (key, _) = seed_fingerprint_test_row(&db, &body, &keys);
        let owner = if owner_of_key == 1 { forgotten } else { other };
        let write = db.statement_write_txn().unwrap();
        write
            .open_table(FINGERPRINTS_TABLE)
            .unwrap()
            .insert(&key, &FingerprintEntry::new(owner, 7))
            .unwrap();
        write.commit().unwrap();
        let forget = ForgetPayload {
            memory_id: forgotten,
            request_id: RequestId::from([50; 16]),
            space_id: space,
            namespace_id: namespace,
            mode: ForgetMode::Soft,
            reason: ForgetReason::ClientRequest,
        };
        (dir, db, forgotten, key, forget)
    }

    fn forget_fingerprint_entry(db: &MetadataDb, key: &[u8; 64]) -> Option<FingerprintEntry> {
        let read = db.read_txn().unwrap();
        let table = read.open_table(FINGERPRINTS_TABLE).unwrap();
        let entry = table.get(key).unwrap().map(|entry| entry.value());
        entry
    }

    #[test]
    fn forget_stale_fingerprint_key_stays_with_its_owner() {
        let (_dir, db, _forgotten, key, forget) = forget_fingerprint_fixture(2);
        seed_forget(&db, 2, 1_700_000_000_000_000_001, &forget);
        let entry = forget_fingerprint_entry(&db, &key).expect("another memory's key stays");
        assert_ne!(entry.memory_id(), forget.memory_id);

        let (namespace, space, identity) = fingerprint_test_identity();
        let transaction = fingerprint_test_transaction(
            identity,
            vec![fingerprint_test_forget(
                forget.memory_id,
                namespace,
                space,
                51,
                ForgetMode::Soft,
            )],
        );
        verify_fingerprint_test(&db, namespace, identity, &transaction, None).unwrap();
    }

    #[test]
    fn forget_fingerprint_key_is_removed_for_its_owner() {
        let (_dir, db, _forgotten, key, forget) = forget_fingerprint_fixture(1);
        seed_forget(&db, 2, 1_700_000_000_000_000_001, &forget);
        assert!(forget_fingerprint_entry(&db, &key).is_none());
    }

    #[test]
    fn forget_verify_refuses_absent_target() {
        let (_dir, db, memory_id, namespace, identity, transaction) = repair_forget_fixture();
        let write = db.statement_write_txn().unwrap();
        write
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .remove(memory_id.to_be_bytes())
            .unwrap();
        write.commit().unwrap();
        let error = verify_space_transaction_state(
            &db.read_txn().unwrap(),
            None,
            identity,
            namespace,
            Lsn(2),
            &transaction,
            None,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            MetadataSinkError::Corruption(reason)
                if reason == "pending repair requires the exact committed FORGET effect"
        ));
    }

    #[test]
    fn forget_verify_accepts_already_forgotten_restamp() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
        let (namespace, space, identity) = fingerprint_test_identity();
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let write = db.statement_write_txn().unwrap();
        crate::test_support::write_memory(&write, RowScope::new(namespace, space), memory_id)
            .unwrap();
        write.commit().unwrap();
        let forget = ForgetPayload {
            memory_id,
            request_id: RequestId::from([4; 16]),
            space_id: space,
            namespace_id: namespace,
            mode: ForgetMode::Soft,
            reason: ForgetReason::ClientRequest,
        };
        let earlier = 1_700_000_000_000_000_001;
        let restamp = earlier + 10;
        seed_forget(&db, 2, earlier, &forget);
        seed_forget(&db, 3, restamp, &forget);
        let transaction = SpaceTransactionPayload::new_group(
            identity,
            TxnId(uuid::Uuid::from_bytes([5; 16])),
            restamp + 1,
            vec![SpaceTransactionOperation::forget(forget, [6; 32], restamp).unwrap()],
        )
        .unwrap();
        let receipt = SpaceTxnReceipt::new(
            identity,
            transaction.transaction_id(),
            *blake3::hash(&transaction.encode_to_bytes()).as_bytes(),
            Lsn(3),
            transaction.committed_at_unix_nanos(),
            1,
        )
        .unwrap();
        let write = db.statement_write_txn().unwrap();
        insert_space_txn_receipt(&write, receipt).unwrap();
        write.commit().unwrap();

        verify_space_transaction_state(
            &db.read_txn().unwrap(),
            None,
            identity,
            namespace,
            Lsn(3),
            &transaction,
            None,
        )
        .unwrap();
    }

    fn repair_forget_fixture_with_mode(
        mode: ForgetMode,
    ) -> (
        tempfile::TempDir,
        MetadataDb,
        MemoryId,
        NamespaceId,
        SpaceIdentity,
        SpaceTransactionPayload,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
        let namespace = NamespaceId::from(1u32);
        let space = SpaceId::from([1; 16]);
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes([2; 16]),
            space,
            uuid::Uuid::from_bytes([3; 16]),
        )
        .unwrap();
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let write = db.statement_write_txn().unwrap();
        crate::test_support::write_memory(&write, RowScope::new(namespace, space), memory_id)
            .unwrap();
        write.commit().unwrap();

        let forget = ForgetPayload {
            memory_id,
            request_id: RequestId::from([4; 16]),
            space_id: space,
            namespace_id: namespace,
            mode,
            reason: ForgetReason::ClientRequest,
        };
        let timestamp = 1_700_000_000_000_000_001;
        let transaction = SpaceTransactionPayload::new_group(
            identity,
            TxnId(uuid::Uuid::from_bytes([5; 16])),
            timestamp + 1,
            vec![SpaceTransactionOperation::forget(forget, [6; 32], timestamp).unwrap()],
        )
        .unwrap();
        seed_forget(&db, 2, timestamp, &forget);
        let receipt = SpaceTxnReceipt::new(
            identity,
            transaction.transaction_id(),
            *blake3::hash(&transaction.encode_to_bytes()).as_bytes(),
            Lsn(2),
            transaction.committed_at_unix_nanos(),
            1,
        )
        .unwrap();
        let write = db.statement_write_txn().unwrap();
        insert_space_txn_receipt(&write, receipt).unwrap();
        write.commit().unwrap();

        (dir, db, memory_id, namespace, identity, transaction)
    }

    #[test]
    fn space_txn_repair_proof_accepts_exact_forget_receipt_and_effect() {
        let (_dir, db, _memory_id, namespace, identity, transaction) = repair_forget_fixture();
        verify_space_transaction_state(
            &db.read_txn().unwrap(),
            None,
            identity,
            namespace,
            Lsn(2),
            &transaction,
            None,
        )
        .unwrap();
    }

    #[test]
    fn space_txn_repair_proof_rejects_mismatched_receipt_and_forget_effect() {
        let (_dir, db, _memory_id, namespace, identity, transaction) = repair_forget_fixture();
        let write = db.statement_write_txn().unwrap();
        let wrong = SpaceTxnReceipt::new(
            identity,
            transaction.transaction_id(),
            [0xA5; 32],
            Lsn(2),
            transaction.committed_at_unix_nanos(),
            1,
        )
        .unwrap();
        let receipts: redb::TableDefinition<[u8; 16], &[u8]> =
            redb::TableDefinition::new("__space_txn_receipts");
        write
            .open_table(receipts)
            .unwrap()
            .insert(
                transaction.transaction_id().0.as_bytes(),
                wrong.encode().as_slice(),
            )
            .unwrap();
        write.commit().unwrap();
        let error = verify_space_transaction_state(
            &db.read_txn().unwrap(),
            None,
            identity,
            namespace,
            Lsn(2),
            &transaction,
            None,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            MetadataSinkError::Corruption(reason)
                if reason == "pending repair requires the exact committed transaction receipt"
        ));

        let (_dir, db, memory_id, namespace, identity, transaction) = repair_forget_fixture();
        let write = db.statement_write_txn().unwrap();
        let mut rows = write.open_table(MEMORIES_TABLE).unwrap();
        let mut row = rows.get(memory_id.to_be_bytes()).unwrap().unwrap().value();
        row.flags |= flags::ACTIVE;
        rows.insert(memory_id.to_be_bytes(), row).unwrap();
        drop(rows);
        write.commit().unwrap();
        let error = verify_space_transaction_state(
            &db.read_txn().unwrap(),
            None,
            identity,
            namespace,
            Lsn(2),
            &transaction,
            None,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            MetadataSinkError::Corruption(reason)
                if reason == "pending repair requires the exact committed FORGET effect"
        ));
    }

    fn evict_fixture_receipt(db: &MetadataDb, identity: SpaceIdentity) {
        let write = db.statement_write_txn().unwrap();
        for index in 0..crate::space_txn_receipt::MAX_SPACE_TXN_RECEIPTS as u64 {
            let receipt = SpaceTxnReceipt::new(
                identity,
                TxnId(uuid::Uuid::from_u128(0x1000 + index as u128)),
                [0xB2; 32],
                Lsn(3 + index),
                1,
                1,
            )
            .unwrap();
            insert_space_txn_receipt(&write, receipt).unwrap();
        }
        write.commit().unwrap();
    }

    #[test]
    fn pending_repair_accepts_range_with_evicted_receipt() {
        let (_dir, db, _memory_id, namespace, identity, transaction) = repair_forget_fixture();
        evict_fixture_receipt(&db, identity);
        let read = db.read_txn().unwrap();
        assert_eq!(
            read_space_txn_receipt_for_repair(&read, identity, transaction.transaction_id())
                .unwrap(),
            None
        );
        drop(read);
        verify_space_transaction_state(
            &db.read_txn().unwrap(),
            None,
            identity,
            namespace,
            Lsn(2),
            &transaction,
            None,
        )
        .unwrap();
    }

    #[test]
    fn pending_repair_refuses_evicted_receipt_with_wrong_folded_state() {
        let (_dir, db, memory_id, namespace, identity, transaction) = repair_forget_fixture();
        evict_fixture_receipt(&db, identity);
        let write = db.statement_write_txn().unwrap();
        let mut rows = write.open_table(MEMORIES_TABLE).unwrap();
        let mut row = rows.get(memory_id.to_be_bytes()).unwrap().unwrap().value();
        row.flags |= flags::ACTIVE;
        rows.insert(memory_id.to_be_bytes(), row).unwrap();
        drop(rows);
        write.commit().unwrap();
        let error = verify_space_transaction_state(
            &db.read_txn().unwrap(),
            None,
            identity,
            namespace,
            Lsn(2),
            &transaction,
            None,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            MetadataSinkError::Corruption(reason)
                if reason == "pending repair requires the exact committed FORGET effect"
        ));
    }

    #[test]
    fn pending_repair_refuses_missing_receipt_at_or_above_eviction_floor() {
        let (_dir, db, _memory_id, namespace, identity, transaction) = repair_forget_fixture();
        evict_fixture_receipt(&db, identity);
        let error = verify_space_transaction_state(
            &db.read_txn().unwrap(),
            None,
            identity,
            namespace,
            Lsn(5000),
            &transaction,
            None,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            MetadataSinkError::Corruption(reason)
                if reason == "pending repair requires the exact committed transaction receipt"
        ));
    }

    #[test]
    fn space_txn_repair_proof_rejects_hard_timestamp_on_soft_forget() {
        let (_dir, db, memory_id, namespace, identity, transaction) =
            repair_forget_fixture_with_mode(ForgetMode::Soft);
        verify_space_transaction_state(
            &db.read_txn().unwrap(),
            None,
            identity,
            namespace,
            Lsn(2),
            &transaction,
            None,
        )
        .unwrap();

        let write = db.statement_write_txn().unwrap();
        let mut rows = write.open_table(MEMORIES_TABLE).unwrap();
        let mut row = rows.get(memory_id.to_be_bytes()).unwrap().unwrap().value();
        row.forgot_at_unix_nanos = Some(1_700_000_000_000_000_001);
        rows.insert(memory_id.to_be_bytes(), row).unwrap();
        drop(rows);
        write.commit().unwrap();

        let error = verify_space_transaction_state(
            &db.read_txn().unwrap(),
            None,
            identity,
            namespace,
            Lsn(2),
            &transaction,
            None,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            MetadataSinkError::Corruption(reason)
                if reason == "pending repair requires the exact committed FORGET effect"
        ));
    }

    #[test]
    fn space_txn_repair_proof_preserves_prior_hard_state_after_soft_forget() {
        let (_dir, db, memory_id, namespace, identity, _hard_transaction) = repair_forget_fixture();
        let timestamp = 1_700_000_000_000_000_002;
        let forget = ForgetPayload {
            memory_id,
            request_id: RequestId::from([11; 16]),
            space_id: identity.space(),
            namespace_id: namespace,
            mode: ForgetMode::Soft,
            reason: ForgetReason::ClientRequest,
        };
        let transaction = SpaceTransactionPayload::new_group(
            identity,
            TxnId(uuid::Uuid::from_bytes([12; 16])),
            timestamp + 1,
            vec![SpaceTransactionOperation::forget(forget, [13; 32], timestamp).unwrap()],
        )
        .unwrap();
        seed_forget(&db, 3, timestamp, &forget);
        {
            let read = db.read_txn().unwrap();
            let row = read
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(memory_id.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            assert!(row.is_hard_forgotten());
            assert_eq!(row.forgot_at_unix_nanos, Some(1_700_000_000_000_000_001));
            assert_eq!(row.tombstoned_at_unix_nanos, Some(timestamp));
        }
        let write = db.statement_write_txn().unwrap();
        let receipt = SpaceTxnReceipt::from_transaction(identity, Lsn(3), &transaction).unwrap();
        insert_space_txn_receipt(&write, receipt).unwrap();
        write.commit().unwrap();

        verify_space_transaction_state(
            &db.read_txn().unwrap(),
            None,
            identity,
            namespace,
            Lsn(3),
            &transaction,
            None,
        )
        .unwrap();
    }

    #[test]
    fn space_txn_key_need_respects_hard_forget_member_order() {
        let namespace = NamespaceId::from(1u32);
        let space = SpaceId::from([1; 16]);
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes([2; 16]),
            space,
            uuid::Uuid::from_bytes([3; 16]),
        )
        .unwrap();
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let body = EncodePayload {
            sealed_source_context: Vec::new(),
            memory_id,
            request_id: RequestId::from([7; 16]),
            space_id: space,
            namespace_id: namespace,
            session_id: SessionId::from(1),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: [0; 16],
            sealed_text: vec![1],
            text_len: 1,
            sealed_vector: Vec::new(),
            vector_dims: 0,
            edges: Vec::new(),
            request_hash: [8; 32],
            response_payload: Vec::new(),
            content_hash: None,
            created_at_unix_nanos: 10,
            subject: None,
            tier: 0,
        };
        let encode = SpaceTransactionOperation::encode(
            SpaceEncodePayload::new(identity, RequestId::from([7; 16]), body).unwrap(),
        )
        .unwrap();
        let forget = || {
            SpaceTransactionOperation::forget(
                ForgetPayload {
                    memory_id,
                    request_id: RequestId::from([9; 16]),
                    space_id: space,
                    namespace_id: namespace,
                    mode: ForgetMode::Hard,
                    reason: brain_storage::wal::payload::ForgetReason::ClientRequest,
                },
                [10; 32],
                11,
            )
            .unwrap()
        };
        let transaction = |members| {
            SpaceTransactionPayload::new_group(
                identity,
                TxnId(uuid::Uuid::from_bytes([5; 16])),
                12,
                members,
            )
            .unwrap()
        };

        let forgotten_after_encode = transaction(vec![encode, forget()]);
        assert!(
            !project_space_transaction(Lsn(1), &forgotten_after_encode, identity, namespace)
                .unwrap()
                .encode_survives(memory_id)
        );

        let later_encode = SpaceTransactionOperation::encode(
            SpaceEncodePayload::new(
                identity,
                RequestId::from([7; 16]),
                EncodePayload {
                    sealed_source_context: Vec::new(),
                    memory_id,
                    request_id: RequestId::from([7; 16]),
                    space_id: space,
                    namespace_id: namespace,
                    session_id: SessionId::from(1),
                    kind: MemoryKind::Episodic,
                    salience_initial: 0.5,
                    embedding_model_fp: [0; 16],
                    sealed_text: vec![1],
                    text_len: 1,
                    sealed_vector: Vec::new(),
                    vector_dims: 0,
                    edges: Vec::new(),
                    request_hash: [8; 32],
                    response_payload: Vec::new(),
                    content_hash: None,
                    created_at_unix_nanos: 10,
                    subject: None,
                    tier: 0,
                },
            )
            .unwrap(),
        )
        .unwrap();
        let encode_after_forget = transaction(vec![forget(), later_encode]);
        assert!(
            project_space_transaction(Lsn(1), &encode_after_forget, identity, namespace)
                .unwrap()
                .encode_survives(memory_id)
        );
    }

    #[test]
    fn space_txn_encode_lifecycle_requires_clean_active_state() {
        let namespace = NamespaceId::from(1u32);
        let space = SpaceId::from([1; 16]);
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let mut row = MemoryMetadata::new_active(
            memory_id,
            namespace,
            space,
            SessionId::NONE,
            memory_id.slot(),
            memory_id.version(),
            None,
            crate::statement::resolve::tier_from_byte(0).unwrap(),
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            1,
        );
        assert!(encode_lifecycle_matches(&row, false));

        row.tombstoned_at_unix_nanos = Some(2);
        assert!(!encode_lifecycle_matches(&row, false));
        row.tombstoned_at_unix_nanos = None;

        row.flags |= flags::HARD_FORGOTTEN;
        assert!(!encode_lifecycle_matches(&row, false));
        row.flags &= !flags::HARD_FORGOTTEN;
        row.forgot_at_unix_nanos = Some(3);
        assert!(!encode_lifecycle_matches(&row, false));

        row.flags &= !flags::ACTIVE;
        assert!(encode_lifecycle_matches(&row, true));
    }

    #[test]
    fn space_txn_vector_lanes_compare_persisted_bits() {
        let mut expected = [0.25; brain_core::VECTOR_DIM];
        expected[0] = -0.0;
        let mut resolved = expected;
        assert!(vector_lanes_match(Some(&resolved), Some(&expected)));

        resolved[0] = 0.0;
        assert_eq!(resolved, expected);
        assert!(!vector_lanes_match(Some(&resolved), Some(&expected)));
        assert!(vector_lanes_match(None, None));
        assert!(!vector_lanes_match(None, Some(&expected)));
        assert!(!vector_lanes_match(Some(&resolved), None));
    }

    #[test]
    fn space_txn_vector_proof_compares_resolved_lanes_after_relocation() {
        use crate::memory_frames::{append_memory_frame_at, read_generation_memory_frame};
        use brain_storage::{NamespacePaths, SpaceGenerationPaths, SpacePublicationRecord};

        let dir = tempfile::tempdir().unwrap();
        let (namespace, space, identity) = fingerprint_test_identity();
        let namespace_paths = NamespacePaths::at(dir.path(), identity.namespace());
        let paths = SpaceGenerationPaths::new(dir.path(), &namespace_paths, identity).unwrap();
        std::fs::create_dir_all(paths.staged_vectors()).unwrap();
        std::fs::create_dir_all(paths.root().parent().unwrap()).unwrap();
        std::fs::write(
            paths.staged_publication_record(),
            SpacePublicationRecord::new(identity, brain_storage::GenerationFileIdentity::mint())
                .to_bytes()
                .unwrap(),
        )
        .unwrap();
        let db = MetadataDb::open(paths.staged_records()).unwrap();
        let generation = PinnedSpaceGeneration::open_staged(&paths).unwrap();
        let frames = generation.frame_paths().unwrap();
        let scope = RowScope::new(namespace, space);
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let keys = InMemoryEntityKeys::new([42; 32]);
        let write = db.statement_write_txn().unwrap();
        crate::test_support::write_memory(&write, scope, memory_id).unwrap();
        write.commit().unwrap();

        let mut expected = [0.25; brain_core::VECTOR_DIM];
        expected[0] = -0.0;
        let mut changed = expected;
        changed[0] = 0.0;

        let mut previous_pointer = None;
        for (lanes, matches) in [(&expected, true), (&expected, true), (&changed, false)] {
            let write = db.statement_write_txn().unwrap();
            append_memory_frame_at(&write, &frames, scope, &keys, memory_id, lanes).unwrap();
            write.commit().unwrap();

            let read = db.read_txn().unwrap();
            let pointer = memory_vector_pointer_get(&read, memory_id).unwrap();
            assert!(pointer.is_some());
            assert_ne!(pointer, previous_pointer);
            previous_pointer = pointer;
            let row = read
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(memory_id.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            let resolved = read_generation_memory_frame(&generation, &read, namespace, &row, &keys)
                .unwrap()
                .unwrap();
            assert_eq!(resolved.map(f32::to_bits), lanes.map(f32::to_bits));
            assert_eq!(
                vector_lanes_match(Some(&resolved), Some(&expected)),
                matches
            );
        }
    }

    #[test]
    fn space_txn_in_group_soft_forget_cannot_inherit_hard_state() {
        let namespace = NamespaceId::from(1u32);
        let space = SpaceId::from([1; 16]);
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let mut row = MemoryMetadata::new_active(
            memory_id,
            namespace,
            space,
            SessionId::NONE,
            memory_id.slot(),
            memory_id.version(),
            None,
            crate::statement::resolve::tier_from_byte(0).unwrap(),
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            1,
        );
        row.flags &= !flags::ACTIVE;
        row.tombstoned_at_unix_nanos = Some(2);
        assert!(forget_lifecycle_matches(&row, 2, None, true));

        row.flags |= flags::HARD_FORGOTTEN;
        row.forgot_at_unix_nanos = Some(1);
        assert!(!forget_lifecycle_matches(&row, 2, None, true));
        assert!(forget_lifecycle_matches(&row, 2, None, false));

        row.forgot_at_unix_nanos = Some(0);
        assert!(!forget_lifecycle_matches(&row, 2, None, false));
    }

    #[test]
    fn hard_forget_removes_vector_pointer_and_accepts_its_absence() {
        for has_pointer in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
            let id = MemoryId::pack(1, 1, 1);
            let namespace = NamespaceId::from(1u32);
            let space = SpaceId::from([1; 16]);
            let pointer =
                has_pointer.then(|| VectorPointer::new(1, 0, 0, SealedUnder::Space).unwrap());
            let wtxn = db.write_txn().unwrap();
            crate::test_support::write_memory(&wtxn, RowScope::new(namespace, space), id).unwrap();
            if let Some(pointer) = pointer {
                memory_vector_pointer_put(&wtxn, id, pointer).unwrap();
            }
            wtxn.commit().unwrap();
            assert_eq!(
                memory_vector_pointer_get(&db.read_txn().unwrap(), id).unwrap(),
                pointer,
            );

            seed_forget(
                &db,
                1,
                1_700_000_000_000_000_001,
                &ForgetPayload {
                    memory_id: id,
                    request_id: RequestId::from([1; 16]),
                    space_id: space,
                    namespace_id: namespace,
                    mode: ForgetMode::Hard,
                    reason: ForgetReason::ClientRequest,
                },
            );

            let rtxn = db.read_txn().unwrap();
            assert!(memory_vector_pointer_get(&rtxn, id).unwrap().is_none());
            let row = rtxn
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(&id.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            assert_ne!(row.flags & flags::HARD_FORGOTTEN, 0);
        }
    }
}
