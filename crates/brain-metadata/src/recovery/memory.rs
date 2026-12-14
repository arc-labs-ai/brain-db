//! Recovery apply paths for memory-row WAL payloads.
//!
//! Covers:
//! - [`EncodePayload`] — insert memory + text + idempotency + fingerprint + edges
//! - [`ForgetPayload`] — tombstone (clear ACTIVE + stamp tombstoned_at),
//!   drop timeline + dedup fingerprint; hard mode also sets HARD_FORGOTTEN
//!   and purges text + artifacts and removes the vector pointer
//! - [`UpdateKindPayload`] — change a memory's kind
//! - [`UpdateSessionPayload`] — change a memory's session_id and refile its
//!   timeline entry under the new session
//!
//! Every helper opens its own write txn, applies, calls
//! `MetadataDb::bump_next_lsn_in_txn`, then commits.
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

use crate::StatementWriteTransaction;
use brain_core::nodes::source_context::SourceContext;
use brain_protocol::envelope::response::{EncodeStageArtifact, EncodeStageRecord};
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::payload::{
    EncodePayload, ForgetMode, ForgetPayload, RestorePayload, UpdateKindPayload,
    UpdateSessionPayload,
};
use redb::ReadableTable;
use std::collections::HashMap;
#[cfg(target_os = "linux")]
use std::collections::HashSet;

#[cfg(target_os = "linux")]
use crate::space_derivation::{admit_memory_write, apply_schema_page};
#[cfg(target_os = "linux")]
use crate::space_session_index::refile_session_memory;
#[cfg(target_os = "linux")]
use crate::space_txn_receipt::{
    read_space_txn_receipt_for_repair, space_txn_receipt_eviction_floor,
};
#[cfg(target_os = "linux")]
use {
    crate::{
        apply_space_derivation_requeue, apply_space_forget_cascade, insert_space_encode_receipt,
        insert_space_txn_receipt, read_space_encode_receipt, revert_space_forget, LexicalIndexing,
        PublishedSpaceRecords, SpaceEncodeReceipt, SpaceEncodeReceiptInsert, SpaceForgetTransition,
        SpacePlacement, SpaceTxnReceipt, SpaceTxnReceiptInsert,
    },
    brain_core::{MemoryId, NamespaceId, SessionId, SpaceId},
    brain_storage::{
        wal::payload::{
            ForgetReason, SpaceEncodePayload, SpaceTransactionOperation,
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
use crate::tables::entity_mention::{SubjectDataKeys, SubjectId};
use crate::tables::fingerprint::{
    dedup_mac, ensure_dedup_mac, fingerprint_key, DedupMac, FingerprintEntry, FINGERPRINTS_TABLE,
};
use crate::tables::idempotency::{response_kind, IdempotencyEntry, IDEMPOTENCY_TABLE};
use crate::tables::lexical_postings;
use crate::tables::memory::{
    flags, memory_scope_index_put, space_timeline_key, MemoryMetadata, MEMORIES_BY_SCOPE_TABLE,
    MEMORIES_BY_SPACE_TIMELINE_TABLE, MEMORIES_TABLE,
};
use crate::tables::memory_artifacts::MEMORY_ARTIFACTS_TABLE;
use crate::tables::memory_payload::{
    MemoryKeying, MemoryPayload, MemoryPayloadClass, MemoryPayloadError,
};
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
                verify_transaction_encode(proof, generation, record, fate)?;
            }
            SpaceTransactionOperationPayload::Link(_)
            | SpaceTransactionOperationPayload::Unlink(_)
            | SpaceTransactionOperationPayload::Forget(_)
            | SpaceTransactionOperationPayload::Restore(_)
            | SpaceTransactionOperationPayload::Requeue(_)
            | SpaceTransactionOperationPayload::SchemaPage(_)
            | SpaceTransactionOperationPayload::ForgetSession { .. }
            | SpaceTransactionOperationPayload::CreateSession { .. }
            | SpaceTransactionOperationPayload::DeleteSession { .. } => {}
        }
    }

    fingerprints.fold(read, identity, namespace, transaction, effects, keys)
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
                        member.created_at_unix_nanos(),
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
                        timestamp_ns: member.created_at_unix_nanos(),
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
                        timestamp_ns: member.created_at_unix_nanos(),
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
                SpaceTransactionOperationPayload::Requeue(_)
                | SpaceTransactionOperationPayload::SchemaPage(_)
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
    lsn: u64,
    source: Option<&SourceContext>,
) -> EncodeStageRecord {
    EncodeStageRecord {
        memory_id: u128::from_be_bytes(body.memory_id.to_be_bytes()),
        kind: memory_kind_to_u8(body.kind),
        salience: body.salience_initial,
        created_at_unix_nanos: body.created_at_unix_nanos,
        said_at: source.and_then(SourceContext::said_at).cloned(),
        vector_dim: u32::from(body.vector_dims),
        text_len: body.text_len,
        lsn,
    }
}

#[cfg(target_os = "linux")]
fn verify_transaction_encode(
    proof: TransactionProof<'_>,
    generation: &PinnedSpaceGeneration,
    record: &SpaceEncodePayload,
    fate: EncodeFate,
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
            && row.created_at_unix_nanos == expected_row.created_at_unix_nanos
            && row.salience_initial == expected_row.salience_initial
            && row.embedding_model_fp == expected_row.embedding_model_fp
            && row.encoded_at_lsn == expected_row.encoded_at_lsn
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
    let scope = crate::tables::scope::RowScope::new(namespace, identity.space());
    let id = body.memory_id.to_be_bytes();
    let timeline_key = space_timeline_key(
        expected_row.namespace_id,
        expected_row.space_id_bytes,
        expected_row.created_at_unix_nanos,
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
    if !erased {
        let key = keys.ok_or_else(|| {
            MetadataSinkError::Corruption(
                "pending repair ENCODE proof is missing its scoped payload key".into(),
            )
        })?;
        let artifact = crate::tables::memory_payload::ArtifactReader::open(read, Some(key), scope)
            .and_then(|reader| reader.get(body.memory_id))
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?
            .ok_or_else(|| {
                MetadataSinkError::Corruption(
                    "pending repair requires the committed ENCODE artifact".into(),
                )
            })?;
        let artifact: EncodeStageArtifact = serde_json::from_slice(artifact.as_slice())
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let source = row
            .open_source_context(Some(key))
            .map_err(source_context_error)?;
        if artifact.record.as_ref() != Some(&encode_stage_record(body, lsn.raw(), source.as_ref()))
        {
            return Err(MetadataSinkError::Corruption(
                "pending repair requires the WAL-derived ENCODE artifact record".into(),
            ));
        }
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
    MissingPreimage,
    Keyed([u8; 32]),
}

impl EncodeFingerprint {
    fn select(body: &EncodePayload) -> Self {
        match (body.deduplicate, body.content_hash) {
            (false, _) => Self::Disabled,
            (true, None) => Self::MissingPreimage,
            (true, Some(preimage)) => Self::Keyed(preimage),
        }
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
    memory_keys: HashMap<MemoryId, [u8; 64]>,
    expected: HashMap<[u8; 64], Option<FingerprintEntry>>,
}

#[cfg(target_os = "linux")]
impl FingerprintLedger {
    fn fold(
        &mut self,
        read: &redb::ReadTransaction,
        identity: brain_storage::SpaceIdentity,
        namespace: NamespaceId,
        transaction: &SpaceTransactionPayload,
        effects: &SpaceTransactionEffects,
        keys: Option<&dyn SubjectDataKeys>,
    ) -> Result<(), MetadataSinkError> {
        let Self {
            memory_keys,
            expected,
        } = self;
        let rows = read.open_table(MEMORIES_TABLE).map_err(transient)?;
        for member in transaction.members() {
            match member.payload() {
                SpaceTransactionOperationPayload::Encode(record) => {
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
                                    "non-deduplicated ENCODE has a fingerprint back-reference"
                                        .into(),
                                ));
                            }
                            memory_keys.remove(&body.memory_id);
                            continue;
                        }
                        EncodeFingerprint::MissingPreimage => {
                            return Err(MetadataSinkError::Corruption(
                                "deduplicated ENCODE is missing its WAL content hash".into(),
                            ));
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
                    if row.flags & flags::HARD_FORGOTTEN != 0 {
                        continue;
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
                        Some(FingerprintEntry::new(
                            payload.memory_id,
                            row.created_at_unix_nanos,
                        )),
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
                | SpaceTransactionOperationPayload::Requeue(_)
                | SpaceTransactionOperationPayload::SchemaPage(_)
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
            row.created_at_unix_nanos,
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
                || table_has_memory_key(read, MEMORY_ARTIFACTS_TABLE, &key)?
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

impl<'a> EncodeTarget<'a> {
    fn requires_live_keys(self) -> bool {
        match self {
            Self::Shard(_) => false,
            #[cfg(target_os = "linux")]
            Self::Published(..) => true,
        }
    }

    fn payload_keys(self, db: &'a MetadataDb) -> Option<&'a dyn SubjectDataKeys> {
        match self {
            Self::Shard(_) => db.subject_keys(),
            #[cfg(target_os = "linux")]
            Self::Published(_, keys, _) => Some(keys),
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

/// A WAL payload and the scope its producer sealed it under.
///
/// The scope remains readable when authentication refuses a relocated payload.
/// It must agree with the replayed record before any payload is reconstructed.
/// The ciphertext also authenticates this scope through its associated data.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct ScopedWalPayload {
    namespace_id: u32,
    space_id_bytes: [u8; 16],
    payload: MemoryPayload,
}

/// A sealed payload and its sealing scope as the WAL carries them.
///
/// The WAL layer treats these bytes as opaque and links no cryptographic
/// implementation; this is the one place that renders them, so the producer
/// and replay share an encoding by construction rather than by convention.
#[must_use]
pub fn encode_sealed_payload(scope: RowScope, payload: &MemoryPayload) -> Vec<u8> {
    let stored = ScopedWalPayload {
        namespace_id: scope.namespace_id,
        space_id_bytes: scope.space_id_bytes,
        payload: payload.clone(),
    };
    rkyv::to_bytes::<rkyv::rancor::Error>(&stored)
        .expect("ScopedWalPayload is rkyv-serializable")
        .into_vec()
}

/// The sealed payload a WAL record carries.
///
/// # Errors
/// [`MemoryPayloadError::Unreadable`] when the bytes are not a scoped WAL payload
/// — which, inside a CRC-checked WAL record, is corruption and not a wrong
/// key.
pub fn decode_sealed_payload(bytes: &[u8]) -> Result<MemoryPayload, MemoryPayloadError> {
    Ok(decode_scoped_wal_payload(bytes)?.payload)
}

fn decode_scoped_wal_payload(bytes: &[u8]) -> Result<ScopedWalPayload, MemoryPayloadError> {
    let mut buf = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
    buf.extend_from_slice(bytes);
    rkyv::from_bytes::<ScopedWalPayload, rkyv::rancor::Error>(&buf)
        .map_err(|_| MemoryPayloadError::Unreadable)
}

/// Refuse another scope's payload before copying or opening it for reconstruction.
fn decode_payload_in_scope(
    bytes: &[u8],
    scope: RowScope,
) -> Result<MemoryPayload, MetadataSinkError> {
    let stored = decode_scoped_wal_payload(bytes)
        .map_err(|e| MetadataSinkError::Corruption(format!("sealed WAL payload: {e}")))?;
    if stored.namespace_id != scope.namespace_id || stored.space_id_bytes != scope.space_id_bytes {
        return Err(MetadataSinkError::ScopeMismatch(format!(
            "payload sealed for namespace {} space {:02x?}; \
             replay names namespace {} space {:02x?}",
            stored.namespace_id, stored.space_id_bytes, scope.namespace_id, scope.space_id_bytes,
        )));
    }
    Ok(stored.payload)
}

/// The keying a memory's payloads seal under, before the memory row exists.
///
/// [`MemoryKeying::of_row`] is the one place the associated data is rendered,
/// and it reads exactly four things off a row: the namespace, the space, the
/// memory id and the subject column. So the row this builds carries those
/// four and leaves everything else at a placeholder — the timestamps are
/// deliberately outside the binding, and nothing else reaches it.
///
/// It exists because the encode path seals BEFORE it writes the row, and the
/// seal must bind the row the write is about to commit. A second rendering of
/// the binding here instead would be a second place for it to drift.
fn keying_before_the_row(
    scope: RowScope,
    memory_id: brain_core::MemoryId,
    subject: Option<crate::tables::memory::MemorySubject>,
) -> Result<MemoryKeying, MemoryPayloadError> {
    let row = MemoryMetadata::new_active(
        memory_id,
        brain_core::NamespaceId::from(scope.namespace_id),
        brain_core::SpaceId::from(scope.space_id_bytes),
        brain_core::SessionId(0),
        memory_id.slot(),
        memory_id.version(),
        subject,
        brain_core::TrustTier::Asserted,
        brain_core::MemoryKind::Episodic,
        [0u8; 16],
        0.0,
        0,
        0,
    );
    MemoryKeying::of_row(scope, &row)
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
    let bytes = zeroize::Zeroizing::new(
        serde_json::to_vec(source).map_err(|_| MemoryPayloadError::Unreadable)?,
    );
    let sealed =
        crate::tables::memory_payload::seal(keys, &keying, MemoryPayloadClass::Speaker, &bytes)?;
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
    pub fn commit_content_hit_with_keys(
        &self,
        db: &MetadataDb,
        namespace: NamespaceId,
        active: SpacePlacement,
        request: &crate::ContentHitRequest,
        has_active_schema: bool,
        keys: Option<&dyn SubjectDataKeys>,
    ) -> Result<Option<SpaceEncodeReceipt>, crate::SpaceEncodeReceiptError> {
        request.require_owner(self.identity(), namespace)?;
        let mut txn = db.write_txn()?;
        txn.set_durability(redb::Durability::Immediate)?;
        self.require_encode_owner(db, &txn, namespace, active)?;
        use crate::space_encode_receipt::{bind_content_hit_in_txn, ContentHitBinding};
        match bind_content_hit_in_txn(&txn, request, has_active_schema, keys)? {
            ContentHitBinding::Existing(receipt) => Ok(Some(receipt)),
            ContentHitBinding::Miss => Ok(None),
            ContentHitBinding::Inserted(receipt) => {
                txn.commit()?;
                Ok(Some(receipt))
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
        let keys = db.subject_keys().ok_or_else(|| {
            MetadataSinkError::ScopeMismatch(
                "scoped ENCODE requires an attached payload key source".into(),
            )
        })?;
        self.commit_space_encode_with_keys(db, namespace, active, lsn, record, keys)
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
        let txn = db.write_txn().map_err(transient)?;
        self.require_encode_owner(db, &txn, namespace, active)?;
        let receipt = self.write_space_encode(db, &txn, namespace, lsn, record, keys, lexical)?;
        txn.commit().map_err(transient)?;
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
        txn: &redb::WriteTransaction,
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
        if matches!(
            EncodeFingerprint::select(body),
            EncodeFingerprint::MissingPreimage
        ) {
            return Err(MetadataSinkError::Corruption(
                "scoped ENCODE is missing its content digest".into(),
            ));
        }
        let receipt = SpaceEncodeReceipt::from_payload(namespace, lsn, record)
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let status = insert_space_encode_receipt(txn, identity, namespace, &receipt)
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let row_exists = {
            let rows = txn.open_table(MEMORIES_TABLE).map_err(transient)?;
            let existing = rows.get(body.memory_id.to_be_bytes()).map_err(transient)?;
            if let Some(row) = existing {
                let row = row.value();
                if row.memory_id_bytes != body.memory_id.to_be_bytes()
                    || row.namespace_id != namespace.raw()
                    || row.space_id_bytes != <[u8; 16]>::from(identity.space())
                    || row.encoded_at_lsn != lsn.raw()
                    || row.created_at_unix_nanos != body.created_at_unix_nanos
                {
                    return Err(MetadataSinkError::Corruption(
                        "scoped ENCODE found a conflicting memory row".into(),
                    ));
                }
                true
            } else {
                false
            }
        };
        match (status, row_exists) {
            (SpaceEncodeReceiptInsert::ExactRepeat, true) => return Ok(receipt),
            (SpaceEncodeReceiptInsert::Inserted, false) => {}
            _ => {
                return Err(MetadataSinkError::Corruption(
                    "scoped ENCODE memory row and committed receipt disagree".into(),
                ))
            }
        }
        admit_memory_write(txn, body.memory_id, lsn, 0).map_err(transient)?;
        db.apply_new_encode(
            txn,
            lsn.raw(),
            body.created_at_unix_nanos,
            body,
            EncodeTarget::Published(self.generation(), keys, lexical),
        )?;
        refile_session_memory(txn, body.memory_id).map_err(transient)?;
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

    /// As [`Self::commit_space_transaction_with_keys`], filing each new
    /// ENCODE member's text under `lexical` in the transaction that commits
    /// its row. FORGET members remove their memory's postings whether or not
    /// `lexical` is supplied. A replayed transaction touches no postings.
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
        let identity = self.identity();
        if transaction.identity() != identity || transaction.local_namespace() != namespace {
            return Err(MetadataSinkError::ScopeMismatch(
                "space transaction belongs to another exact generation or namespace".into(),
            ));
        }
        let txn = db.statement_write_txn().map_err(transient)?;
        self.require_encode_owner(db, &txn, namespace, active)?;
        let commit_receipt = SpaceTxnReceipt::from_transaction(identity, lsn, transaction)
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let commit_status = insert_space_txn_receipt(&txn, commit_receipt)
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let mut receipts = Vec::with_capacity(transaction.operations().len());
        if commit_status == SpaceTxnReceiptInsert::Inserted {
            for (ordinal, member) in (0u32..).zip(transaction.members()) {
                match member.payload() {
                    SpaceTransactionOperationPayload::Encode(record) => {
                        let keys = keys.ok_or_else(|| {
                            MetadataSinkError::Corruption(
                                "space transaction ENCODE is missing generation payload keys"
                                    .into(),
                            )
                        })?;
                        let body = record
                            .body_for(identity, namespace)
                            .map_err(|error| MetadataSinkError::ScopeMismatch(error.to_string()))?;
                        if matches!(
                            EncodeFingerprint::select(body),
                            EncodeFingerprint::MissingPreimage
                        ) {
                            return Err(MetadataSinkError::Corruption(
                                "scoped ENCODE is missing its content digest".into(),
                            ));
                        }
                        let receipt = SpaceEncodeReceipt::from_payload(namespace, lsn, record)
                            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
                        let status =
                            insert_space_encode_receipt(&txn, identity, namespace, &receipt)
                                .map_err(|error| {
                                    MetadataSinkError::Corruption(error.to_string())
                                })?;
                        let row_exists = {
                            let rows = txn.open_table(MEMORIES_TABLE).map_err(transient)?;
                            let existing =
                                rows.get(body.memory_id.to_be_bytes()).map_err(transient)?;
                            if let Some(row) = existing {
                                let row = row.value();
                                if row.memory_id_bytes != body.memory_id.to_be_bytes()
                                    || row.namespace_id != namespace.raw()
                                    || row.space_id_bytes != <[u8; 16]>::from(identity.space())
                                    || row.encoded_at_lsn != lsn.raw()
                                    || row.created_at_unix_nanos != body.created_at_unix_nanos
                                {
                                    return Err(MetadataSinkError::Corruption(
                                        "space transaction found a conflicting memory row".into(),
                                    ));
                                }
                                true
                            } else {
                                false
                            }
                        };
                        match (status, row_exists) {
                            (SpaceEncodeReceiptInsert::ExactRepeat, true) => receipts.push(receipt),
                            (SpaceEncodeReceiptInsert::Inserted, false) => {
                                admit_memory_write(&txn, body.memory_id, lsn, ordinal)
                                    .map_err(transient)?;
                                db.apply_new_encode(
                                    &txn,
                                    lsn.raw(),
                                    body.created_at_unix_nanos,
                                    body,
                                    EncodeTarget::Published(self.generation(), keys, lexical),
                                )?;
                                refile_session_memory(&txn, body.memory_id).map_err(transient)?;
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
                            &txn,
                            lsn.raw(),
                            member.created_at_unix_nanos(),
                            payload,
                        )?;
                        cascade_space_forget(&txn, payload, prior, member.created_at_unix_nanos())?;
                    }
                    SpaceTransactionOperationPayload::CreateSession {
                        namespace_id,
                        space_id,
                        session_id,
                        title,
                    } => {
                        let at = member.created_at_unix_nanos();
                        let row = crate::registry::create_generation_session(
                            &txn,
                            RowScope::new(*namespace_id, *space_id),
                            session_id.raw(),
                            at,
                            title.clone(),
                        )
                        .map_err(transient)?;
                        crate::registry::record_session_create(
                            &txn,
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
                            &txn,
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
                        .apply(db, &txn, lsn.raw(), member)?;
                    }
                    SpaceTransactionOperationPayload::Restore(payload) => {
                        let restored = MetadataDb::apply_restore_in_txn(
                            &txn,
                            lsn.raw(),
                            member.created_at_unix_nanos(),
                            payload,
                            true,
                        )?;
                        refile_session_memory(&txn, payload.memory_id).map_err(transient)?;
                        if restored {
                            let scope = restore_scope(payload);
                            revert_space_forget(
                                &txn,
                                scope,
                                payload.memory_id,
                                member.created_at_unix_nanos(),
                            )
                            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
                            SourceEvidence::restore(
                                &txn,
                                scope,
                                payload.memory_id,
                                member.created_at_unix_nanos(),
                            )
                            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
                            crate::space_occurrence::restore_event_source(
                                &txn,
                                scope,
                                payload.memory_id,
                            )
                            .map_err(source_cleanup_error)?;
                        }
                    }
                    SpaceTransactionOperationPayload::Requeue(payload) => {
                        apply_space_derivation_requeue(
                            &txn,
                            RowScope::from_bytes(
                                payload.namespace_id.raw(),
                                <[u8; 16]>::from(payload.space_id),
                            ),
                            payload.selector,
                            member.created_at_unix_nanos(),
                        )
                        .map_err(transient)?;
                    }
                    SpaceTransactionOperationPayload::SchemaPage(page) => {
                        apply_schema_page(&txn, page, member.created_at_unix_nanos())
                            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
                    }
                    SpaceTransactionOperationPayload::Link(payload) => {
                        MetadataDb::apply_space_transaction_link(
                            &txn,
                            member.created_at_unix_nanos(),
                            payload,
                        )?;
                    }
                    SpaceTransactionOperationPayload::Unlink(payload) => {
                        MetadataDb::apply_space_transaction_unlink(&txn, payload)?;
                    }
                }
            }
        } else {
            for member in transaction.members() {
                if let SpaceTransactionOperationPayload::Encode(record) = member.payload() {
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
    /// session in this space, with its FORGET cascade, and answers the
    /// memories it forgot in list order. Any other listed memory is left as
    /// it is. The member's request is answered by the transaction receipt,
    /// not by a per-memory entry.
    fn apply(
        self,
        db: &MetadataDb,
        txn: &StatementWriteTransaction,
        lsn: u64,
        member: &SpaceTransactionOperation,
    ) -> Result<Vec<MemoryId>, MetadataSinkError> {
        let timestamp_ns = member.created_at_unix_nanos();
        let mut forgotten = Vec::with_capacity(self.memories.len());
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
            cascade_space_forget(txn, &forget, prior, timestamp_ns)?;
            forgotten.push(memory_id);
        }
        Ok(forgotten)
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
/// FORGET cascade its transition calls for, in the FORGET's transaction.
#[cfg(target_os = "linux")]
pub fn cascade_space_forget(
    txn: &StatementWriteTransaction,
    payload: &ForgetPayload,
    prior: SpaceMemoryState,
    timestamp_ns: u64,
) -> Result<(), MetadataSinkError> {
    if prior == SpaceMemoryState::Absent {
        return Ok(());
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
    if let Some(transition) = SpaceForgetTransition::of(prior, hard) {
        apply_source_forget(txn, scope, payload.memory_id, transition, timestamp_ns)?;
    }
    if hard {
        erase_source_derivation(txn, scope, payload.memory_id)?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
/// Source withdrawal settles its rebuild ticket with the projection cascade.
fn apply_source_forget(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    source: MemoryId,
    transition: SpaceForgetTransition,
    timestamp_ns: u64,
) -> Result<(), MetadataSinkError> {
    apply_space_forget_cascade(txn, scope, source, transition, timestamp_ns)
        .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
    Ok(())
}

/// Permanently retire a source and its projections in its owner's mutation.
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
        apply_source_forget(txn, scope, source, transition, timestamp_ns)?;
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
    let owners = txn
        .open_table(crate::db::SPACE_RECORDS_OWNER_TABLE)
        .map_err(transient)?;
    let Some(owner) = owners.get("generation").map_err(transient)? else {
        return Ok(None);
    };
    let (fields, tail) = owner.value().as_chunks::<16>();
    let ([namespace, space, generation, _binding], []) = (fields, tail) else {
        return Err(MetadataSinkError::Corruption(
            "invalid records owner".into(),
        ));
    };
    if *space != scope.space_id_bytes {
        return Err(MetadataSinkError::Corruption(
            "source scope disagrees with records owner".into(),
        ));
    }
    brain_storage::SpaceIdentity::new(
        brain_storage::NamespaceUuid::from_bytes(*namespace),
        scope.space(),
        uuid::Uuid::from_bytes(*generation),
    )
    .map(Some)
    .map_err(|error| MetadataSinkError::Corruption(error.to_string()))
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

    /// Tombstone a memory owned by the record's scope and purge its payloads in hard mode.
    ///
    /// Hard mode removes the vector pointer; an absent pointer is a no-op. This does
    /// not reclaim frame bytes: the frame retains the row's sealed vector until
    /// compaction rewrites it. Erasure relies on destroying the sealing key, not
    /// overwriting the frame.
    fn apply_forget(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &ForgetPayload,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db().begin_write().map_err(transient)?;
        self.apply_forget_in_txn(&wtxn, lsn, timestamp_ns, p)?;
        self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    fn apply_restore_memory(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &RestorePayload,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db().begin_write().map_err(transient)?;
        Self::apply_restore_in_txn(&wtxn, lsn, timestamp_ns, p, false)?;
        self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    fn apply_update_kind(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &UpdateKindPayload,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db().begin_write().map_err(transient)?;
        {
            let key = p.memory_id.to_be_bytes();
            {
                let mut t = wtxn.open_table(MEMORIES_TABLE).map_err(transient)?;
                let existing = t.get(&key).map_err(transient)?.map(|a| a.value());
                if let Some(mut mem) = existing {
                    let before = StatsImage::of(&mem);
                    mem.kind = memory_kind_to_u8(p.new_kind);
                    t.insert(&key, &mem).map_err(transient)?;
                    drop(t);
                    let _work = record_transition(
                        &wtxn,
                        &StatsBudget::PER_SPACE,
                        Some(before),
                        Some(StatsImage::of(&mem)),
                    )?;
                }
            }
            // No RequestId in UpdateKindPayload — skip idempotency table.
            let _ = timestamp_ns; // currently unused; reserved for future audit
            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    fn apply_update_session(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &UpdateSessionPayload,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db().begin_write().map_err(transient)?;
        {
            let key = p.memory_id.to_be_bytes();
            // The timeline index files a memory under its session, so moving
            // the session refiles it: the memory holds exactly one timeline
            // entry, under its current session. That keeps the entry on the
            // key a later forget derives from the row, so a forgotten memory
            // leaves the timeline and never surfaces as a temporal
            // predecessor.
            let refile = {
                let mut t = wtxn.open_table(MEMORIES_TABLE).map_err(transient)?;
                let existing = t.get(&key).map_err(transient)?.map(|a| a.value());
                match existing {
                    Some(mut mem) => {
                        let old_key = space_timeline_key(
                            mem.namespace_id,
                            mem.space_id_bytes,
                            mem.created_at_unix_nanos,
                            mem.session_id,
                            mem.memory_id_bytes,
                        );
                        let before = StatsImage::of(&mem);
                        mem.session_id = p.new_session_id.raw();
                        let new_key = space_timeline_key(
                            mem.namespace_id,
                            mem.space_id_bytes,
                            mem.created_at_unix_nanos,
                            mem.session_id,
                            mem.memory_id_bytes,
                        );
                        t.insert(&key, &mem).map_err(transient)?;
                        drop(t);
                        let _work = record_transition(
                            &wtxn,
                            &StatsBudget::PER_SPACE,
                            Some(before),
                            Some(StatsImage::of(&mem)),
                        )?;
                        Some((old_key, new_key))
                    }
                    None => None,
                }
            };
            if let Some((old_key, new_key)) = refile {
                let mut t = wtxn
                    .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
                    .map_err(transient)?;
                let _ = t.remove(old_key.as_slice()).map_err(transient)?;
                t.insert(new_key.as_slice(), ()).map_err(transient)?;
            }
            let _ = timestamp_ns;
            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
        wtxn.commit().map_err(transient)?;
        Ok(())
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
            )?;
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
    ) -> Result<(), MetadataSinkError> {
        let memory_id = p.memory_id;
        let slot_id = memory_id.slot();
        let slot_version = memory_id.version();
        {
            let versions = wtxn.open_table(SLOT_VERSIONS_TABLE).map_err(transient)?;
            if versions
                .get(slot_id)
                .map_err(transient)?
                .is_some_and(|version| version.value() > slot_version)
            {
                return Err(MetadataSinkError::Corruption(
                    "ENCODE source revision predates the recorded slot version".into(),
                ));
            }
        }

        // Stamp the dedup back-reference on the memory row when the
        // originating ENCODE opted in. Forget reads it to evict the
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
        // The dedup index digest, under the `(space, subject)`
        // partition's own MAC key (§4c r1), minted here when the
        // partition has none — a replay into a fresh store is that
        // partition's first indexed write.
        //
        // The BLAKE3 preimage rides the record, because the text in it is
        // sealed and replay cannot compute one. A record that opted in
        // and carries no preimage, and a partition whose MAC key is gone,
        // both rebuild the memory row with no index entry: a digest
        // nothing can recompute is a dedup that stopped deduplicating,
        // and an absent entry says so where a wrong one would not.
        let payload_keys = target.payload_keys(self);
        let row_subject = mem.subject();
        let fingerprint = match EncodeFingerprint::select(p) {
            EncodeFingerprint::Disabled => None,
            EncodeFingerprint::MissingPreimage => {
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    memory_id = ?memory_id,
                    "replayed ENCODE opted into dedup but carries no content hash; \
                     the memory row is rebuilt with no dedup index entry",
                );
                None
            }
            EncodeFingerprint::Keyed(preimage) => match ensure_dedup_mac(
                wtxn,
                payload_keys,
                p.namespace_id.raw(),
                p.space_id,
                row_subject,
            ) {
                Ok(mac) => {
                    let (digest, change) =
                        FingerprintChange::encode(p, timestamp_ns, &preimage, &mac);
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
        let source = match mem.open_source_context(payload_keys) {
            Ok(source) => source,
            Err(MemoryPayloadError::NoSubjectKey | MemoryPayloadError::NoSpaceKey)
                if !target.requires_live_keys() =>
            {
                None
            }
            Err(error) => return Err(source_context_error(error)),
        };
        let sealed_text = decode_payload_in_scope(&p.sealed_text, scope)?;
        let opened_text = if target.requires_live_keys() {
            Some(
                crate::tables::memory_payload::open(
                    payload_keys,
                    &payload_keying,
                    MemoryPayloadClass::Text,
                    &sealed_text,
                )
                .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?,
            )
        } else {
            None
        };
        let text = opened_text
            .as_ref()
            .map(|bytes| match std::str::from_utf8(bytes) {
                Ok(text) if text.len() == p.text_len as usize => Ok(text),
                _ => Err(MetadataSinkError::Corruption(
                    "scoped ENCODE text does not match its recorded UTF-8 byte length".into(),
                )),
            })
            .transpose()?;
        if wtxn
            .open_table(MEMORIES_TABLE)
            .map_err(transient)?
            .insert(&memory_id.to_be_bytes(), &mem)
            .map_err(transient)?
            .is_some()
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
        if let (Some(lexical), Some(text)) = (target.lexical(), text) {
            let speaker = source.as_ref().and_then(SourceContext::speaker);
            lexical_postings::remove_memory(wtxn, memory_id).map_err(lexical_replay_error)?;
            lexical
                .file(
                    wtxn,
                    scope.namespace_id,
                    scope.space(),
                    memory_id,
                    text,
                    speaker.map(|speaker| speaker.name()),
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

        // fingerprints — restore the dedup index for opt-in ENCODEs so a
        // later ENCODE+dedup of the same text by the same subject in the
        // same space collapses onto the existing memory.
        if let Some(change) = fingerprint {
            change.apply(wtxn)?;
        }

        // edges
        if !p.edges.is_empty() {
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
                mem.created_at_unix_nanos,
                mem.session_id,
                mem.memory_id_bytes,
            );
            let mut t = wtxn
                .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
                .map_err(transient)?;
            t.insert(key.as_slice(), ()).map_err(transient)?;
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

        // The recovered artifact records the same write position as the source row.
        {
            let artifact = EncodeStageArtifact {
                record: Some(encode_stage_record(p, lsn, source.as_ref())),
                ..Default::default()
            };
            let json = serde_json::to_string(&artifact).map_err(|e| {
                MetadataSinkError::Corruption(format!("encode artifact serialization: {e}"))
            })?;
            // The bundle is replay's OWN artifact, not a copy of one, so
            // it has to be sealed and therefore needs a key. Two keys,
            // one outcome, and the refusal names which was missing: a
            // subject whose data key is destroyed, or a space whose
            // payload key is purged or was never attached. §2 settles
            // both — "a record whose subject has been erased fails to
            // decrypt on replay, which is the correct outcome rather than
            // an error" — so the memory ROW stands, the bundle is left
            // out, and one warning says so. Every other error is
            // corruption and propagates: one erased subject must not make
            // a shard unbootable.
            match crate::tables::memory_payload::put_artifacts_keyed(
                wtxn,
                payload_keys,
                &payload_keying,
                memory_id,
                json.as_bytes(),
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
                         and embedding, but sealed no write-artifact bundle; the subject's \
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
                         and embedding, but sealed no write-artifact bundle; the \
                         space-level payload key is gone",
                    );
                }
                Err(e) => return Err(MetadataSinkError::Corruption(e.to_string())),
            }
        }

        // This keyed upsert is the source of truth for pending extraction;
        // replaying the same WAL record therefore cannot duplicate work.
        crate::extraction_queue_enqueue(wtxn, memory_id, timestamp_ns).map_err(transient)?;
        // A generation write's link promise is the same kind of keyed upsert,
        // committed in this transaction so the ack never outlives its work row.
        if target.derives_links() {
            crate::link_queue_enqueue(wtxn, memory_id, timestamp_ns).map_err(transient)?;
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
        let plaintext = match crate::tables::memory_payload::open(
            target.payload_keys(self),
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

        // Converge on the exact redb end-state the live tombstone apply
        // produces (crates/brain-ops apply_tombstone_memory), so replay is
        // idempotent and indistinguishable from the live write:
        //
        //   Both modes: clear ACTIVE, stamp tombstoned_at, drop the
        //   timeline-index entry, evict the dedup FINGERPRINTS row.
        //   Hard mode only: additionally set HARD_FORGOTTEN and purge the
        //   text row + write-artifact bundle + stored embedding.
        //
        // The prior implementation set HARD_FORGOTTEN + forgot_at
        // unconditionally and never cleared ACTIVE — a crash before
        // checkpoint replayed the FORGET but left the row ACTIVE, so every
        // is_active()-filtered read resurrected the forgotten memory and
        // the never-stamped tombstoned_at blocked slot reclamation.
        //
        // Capture the timeline/fingerprint coordinates while the row is in
        // hand so the follow-up index deletes run in this same write txn.
        struct RowCoords {
            namespace_id: u32,
            space_id_bytes: [u8; 16],
            created_at_unix_nanos: u64,
            session_id: u64,
            memory_id_bytes: [u8; 16],
            fingerprint: Option<FingerprintChange>,
            encoded_at_lsn: u64,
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
                    created_at_unix_nanos: mem.created_at_unix_nanos,
                    session_id: mem.session_id,
                    memory_id_bytes: mem.memory_id_bytes,
                    fingerprint: FingerprintChange::forget(&mem),
                    encoded_at_lsn: mem.encoded_at_lsn,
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
                t.insert(&key, &mem).map_err(transient)?;
                drop(t);
                let _work = record_transition(
                    wtxn,
                    &StatsBudget::PER_SPACE,
                    Some(before),
                    Some(StatsImage::of(&mem)),
                )?;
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
                let mut t = wtxn
                    .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
                    .map_err(transient)?;
                let tkey = space_timeline_key(
                    c.namespace_id,
                    c.space_id_bytes,
                    c.created_at_unix_nanos,
                    c.session_id,
                    c.memory_id_bytes,
                );
                let _ = t.remove(tkey.as_slice()).map_err(transient)?;
            }

            // Evict the dedup FINGERPRINTS row in the same txn as the
            // tombstone so a re-encode of the same text can't fold into
            // the dead memory. Live apply evicts it for both soft and hard
            // FORGET, so recovery does too.
            if let Some(change) = c.fingerprint {
                change.apply(wtxn)?;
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

            // Hard FORGET removes text, artifacts, and the vector pointer.
            // Sealed frame bytes remain until compaction. Soft FORGET retains
            // the pointer until slot reclamation after grace.
            if is_hard {
                {
                    let mut t = wtxn.open_table(TEXTS_TABLE).map_err(transient)?;
                    let _ = t.remove(&key).map_err(transient)?;
                }
                {
                    let mut t = wtxn.open_table(MEMORY_ARTIFACTS_TABLE).map_err(transient)?;
                    let _ = t.remove(&key).map_err(transient)?;
                }
                memory_vector_pointer_remove(wtxn, p.memory_id).map_err(transient)?;
            }
        }

        Ok(prior)
    }

    fn apply_space_transaction_link(
        transaction: &redb::WriteTransaction,
        timestamp_ns: u64,
        payload: &brain_storage::wal::payload::LinkPayload,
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
        let mut edges = transaction
            .open_table(crate::tables::edge::EDGES_TABLE)
            .map_err(transient)?;
        let mut reverse = transaction
            .open_table(crate::tables::edge::EDGES_REVERSE_TABLE)
            .map_err(transient)?;
        crate::tables::edge::link(
            &mut edges,
            &mut reverse,
            payload.source,
            payload.edge_kind,
            payload.target,
            crate::tables::edge::zero_disambiguator(),
            &data,
        )
        .map_err(transient)?;
        Ok(())
    }

    fn apply_space_transaction_unlink(
        transaction: &redb::WriteTransaction,
        payload: &brain_storage::wal::payload::UnlinkPayload,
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
        let mut edges = transaction
            .open_table(crate::tables::edge::EDGES_TABLE)
            .map_err(transient)?;
        let mut reverse = transaction
            .open_table(crate::tables::edge::EDGES_REVERSE_TABLE)
            .map_err(transient)?;
        crate::tables::edge::unlink(
            &mut edges,
            &mut reverse,
            payload.source,
            payload.edge_kind,
            payload.target,
            crate::tables::edge::zero_disambiguator(),
        )
        .map_err(transient)?;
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

    /// Re-activate a soft-forgotten memory owned by the record's scope.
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
            // (see `apply_forget`): re-set ACTIVE, drop `tombstoned_at`,
            // re-insert the timeline-index entry, and re-insert the dedup
            // FINGERPRINTS row exactly as the ENCODE wrote it. All of these
            // are idempotent, so a replay or a second restore of the same
            // memory changes nothing.
            //
            // A hard-forgotten row is never the subject of a RestoreMemory
            // record (hard forget is irreversible and purges the text +
            // artifact), so if we ever see one here we leave it untouched:
            // resurrecting the flags over purged data would be a zombie.
            struct RowCoords {
                namespace_id: u32,
                space_id_bytes: [u8; 16],
                created_at_unix_nanos: u64,
                session_id: u64,
                memory_id_bytes: [u8; 16],
                subject: Option<crate::tables::entity_mention::SubjectId>,
                content_hash: Option<[u8; 32]>,
                encoded_at_lsn: u64,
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
                            created_at_unix_nanos: mem.created_at_unix_nanos,
                            session_id: mem.session_id,
                            memory_id_bytes: mem.memory_id_bytes,
                            subject: mem.subject(),
                            content_hash: mem.content_hash,
                            encoded_at_lsn: mem.encoded_at_lsn,
                        };
                        let was_active = mem.flags & flags::ACTIVE != 0;
                        restored = !was_active;
                        let before = StatsImage::of(&mem);
                        mem.flags |= flags::ACTIVE;
                        mem.tombstoned_at_unix_nanos = None;
                        t.insert(&key, &mem).map_err(transient)?;
                        drop(t);
                        let _work = record_transition(
                            wtxn,
                            &StatsBudget::PER_SPACE,
                            Some(before),
                            Some(StatsImage::of(&mem)),
                        )?;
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
                                mem.created_at_unix_nanos,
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
                    lexical_postings::restore_memory(wtxn, p.memory_id, c.encoded_at_lsn)
                        .map_err(lexical_replay_error)?;
                }
                // Re-insert the timeline-index entry so the restored memory
                // is once again a temporal predecessor for future encodes.
                {
                    let mut t = wtxn
                        .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
                        .map_err(transient)?;
                    let tkey = space_timeline_key(
                        c.namespace_id,
                        c.space_id_bytes,
                        c.created_at_unix_nanos,
                        c.session_id,
                        c.memory_id_bytes,
                    );
                    t.insert(tkey.as_slice(), ()).map_err(transient)?;
                }

                // Restore the dedup FINGERPRINTS row the forget evicted, so a
                // re-encode of the same text once again folds onto this
                // memory. Only present when the original encode opted in.
                if let Some(digest) = c.content_hash {
                    let fp_key = fingerprint_key(
                        brain_core::SpaceId::from(c.space_id_bytes),
                        c.subject,
                        &digest,
                    );
                    let entry = FingerprintEntry::new(p.memory_id, c.created_at_unix_nanos);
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

/// The tenant a FORGET record was issued by: the `(namespace, space)` scope
/// the write ran under. A forget reaches only the memories that scope owns.
///
/// Both halves are load-bearing. A space id is unique only inside its
/// namespace — the `spaces` registry is keyed on the pair, and the all-zero
/// base space is byte-identical in every namespace — so a space compared
/// alone would let one tenant's forget retire another tenant's memory.
fn forget_scope(p: &ForgetPayload) -> RowScope {
    RowScope::from_bytes(p.namespace_id.raw(), <[u8; 16]>::from(p.space_id))
}

/// The tenant a RESTORE record was issued by, with the same meaning the
/// scope carries on a FORGET.
fn restore_scope(p: &RestorePayload) -> RowScope {
    RowScope::from_bytes(p.namespace_id.raw(), <[u8; 16]>::from(p.space_id))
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
            deduplicate: true,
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
        ledger.fold(&read, identity, namespace, transaction, &effects, keys)?;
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
        let forgotten = SessionForget {
            namespace_id: *namespace_id,
            space_id: *space_id,
            session_id: *session_id,
            mode: *mode,
            memories,
        }
        .apply(db, &write, lsn, member)
        .unwrap();
        write.commit().unwrap();
        forgotten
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
            assert_eq!(
                row.tombstoned_at_unix_nanos,
                Some(member.created_at_unix_nanos())
            );
            assert_eq!(row.forgot_at_unix_nanos, None);
        }
        assert!(session_index(&db, 5).is_empty());

        assert!(restore_session_memory(&db, memories[0], 31));
        assert!(session_row(&db, memories[0]).is_active());
        assert_eq!(session_index(&db, 5), vec![memories[0]]);
        assert!(!session_row(&db, memories[1]).is_active());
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
        assert_eq!(
            row.forgot_at_unix_nanos,
            Some(member.created_at_unix_nanos())
        );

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
            SessionId::DEFAULT,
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
            db.apply_forget(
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
            )
            .unwrap();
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
        db.apply_restore_memory(15, 205, &payload(shard, SESSION_NS, 15))
            .unwrap();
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
        db.apply_forget(2, 300, &forget).unwrap();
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
            db.apply_restore_memory(lsn, at, &payload).unwrap();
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
        db.apply_forget(2, 1_700_000_000_000_000_001, &forget)
            .unwrap();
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
        db.apply_forget(2, 1_700_000_000_000_000_001, &forget)
            .unwrap();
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
        db.apply_forget(2, earlier, &forget).unwrap();
        db.apply_forget(3, restamp, &forget).unwrap();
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
        db.apply_forget(2, timestamp, &forget).unwrap();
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
        db.apply_forget(3, timestamp, &forget).unwrap();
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
            deduplicate: false,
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
                    deduplicate: false,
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
            SessionId::DEFAULT,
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
            SpacePublicationRecord::new(identity).to_bytes().unwrap(),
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
            SessionId::DEFAULT,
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

            db.apply_forget(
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
            )
            .unwrap();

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
