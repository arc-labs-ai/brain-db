//! Memory embeddings, written after the memory's acknowledgement.
//!
//! An ENCODE acknowledges once its record is durable and its row applied; it
//! carries no vector. The memory waits in the generation's memory embedding
//! queue, and its write keeps an open `Embedding` obligation, so the space's
//! settled watermark stays below the write until the vector lands. A memory
//! vector record settles up to [`MAX_MEMORY_VECTORS_PER_RECORD`] queued
//! memories: each stored vector becomes the memory's frame and pointer, the
//! memory leaves the queue, its `Embedding` obligation completes, and its link
//! work is queued, since similarity edges read the vector.
//!
//! Apply re-checks every entry against the generation it is applied to: a
//! memory that is no longer queued is left untouched, and a memory that is no
//! longer active, or whose sealing key is gone, leaves the queue with its
//! obligation skipped. A record applied twice therefore changes nothing the
//! second time, live or in replay.

use super::*;
use crate::memory_frames::MemoryFrameSink;
use crate::space_derivation::{memory_obligation, memory_write_root};
use crate::space_settlement::{
    apply_transition, obligation_is_open, OperationKey, OperationKind, ProgressChange,
    SettlementError, Stage, Transition,
};
use crate::tables::memory::{MemoryVersion, MEMORIES_TABLE};
use crate::StatementWriteTransaction;
use brain_core::MemoryId;
use zeroize::Zeroizing;

/// The body tag of a memory vector record.
pub const MEMORY_BODY_TAG: u8 = 0x4d;
/// The most memories one record settles.
pub const MAX_MEMORY_VECTORS_PER_RECORD: usize = 32;

const QUEUE: TableDefinition<[u8; 16], u64> = TableDefinition::new("__space_memory_embed_queue");
const DIGEST_DOMAIN: &[u8] = b"brain:space-memory-vectors";
const ENTRY_PURPOSE: &str = "brain:space-memory-vector";
const SEALED_VECTOR_BYTES: usize = VECTOR_BYTES + 16;
/// The entry tag of a memory that left the space before it was embedded.
const ENTRY_WITHDRAWN: u8 = 2;

/// Queue `memory` for its embedding, in the transaction that applies its
/// ENCODE. `at` is the write's acceptance time.
pub fn memory_embed_enqueue(
    txn: &WriteTransaction,
    memory: MemoryId,
    at: u64,
) -> Result<(), SpaceEntityVectorsError> {
    txn.open_table(QUEUE)?.insert(memory.to_be_bytes(), at)?;
    Ok(())
}

/// The first `limit` memories waiting for a vector, oldest identifier first.
pub fn memory_embed_queue(
    txn: &ReadTransaction,
    limit: usize,
) -> Result<Vec<MemoryId>, SpaceEntityVectorsError> {
    let table = match txn.open_table(QUEUE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let mut queued = Vec::with_capacity(limit.min(MAX_MEMORY_VECTORS_PER_RECORD));
    for row in table.iter()?.take(limit) {
        queued.push(MemoryId::from_be_bytes(row?.0.value()));
    }
    Ok(queued)
}

/// How many memories wait for a vector.
pub fn memory_embed_queue_len(txn: &ReadTransaction) -> Result<u64, SpaceEntityVectorsError> {
    match txn.open_table(QUEUE) {
        Ok(table) => Ok(table.len()?),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(0),
        Err(error) => Err(error.into()),
    }
}

/// How many memories wait for a vector, inside a write transaction.
pub fn memory_embed_queue_len_in_write(
    txn: &WriteTransaction,
) -> Result<u64, SpaceEntityVectorsError> {
    Ok(txn.open_table(QUEUE)?.len()?)
}

/// Remove `memory` from the queue, as erasure and forget do for a memory that
/// leaves the space; its write's `Embedding` obligation is settled by the
/// caller's own transition.
pub fn memory_embed_dequeue(
    txn: &WriteTransaction,
    memory: MemoryId,
) -> Result<bool, SpaceEntityVectorsError> {
    Ok(txn
        .open_table(QUEUE)?
        .remove(memory.to_be_bytes())?
        .is_some())
}

/// One memory's embedding: the model that made it and the subject whose key
/// seals it (the space payload key when `None`). `vector` is `None` only in a
/// record opened after the sealing key was destroyed.
#[derive(Clone)]
pub struct MemoryVectorEntry {
    memory: MemoryId,
    sealed_under: Option<SubjectId>,
    model: [u8; 16],
    vector: Option<Box<[f32; VECTOR_DIM]>>,
}

impl std::fmt::Debug for MemoryVectorEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryVectorEntry")
            .field("memory", &self.memory)
            .field("model", &self.model)
            .field("sealed_under", &self.sealed_under)
            .finish_non_exhaustive()
    }
}

impl Drop for MemoryVectorEntry {
    fn drop(&mut self) {
        if let Some(vector) = &mut self.vector {
            vector.zeroize();
        }
    }
}

impl MemoryVectorEntry {
    pub fn new(
        memory: MemoryId,
        sealed_under: Option<SubjectId>,
        model: [u8; 16],
        vector: Box<[f32; VECTOR_DIM]>,
    ) -> Result<Self, SpaceEntityVectorsInvalid> {
        if sealed_under.is_some_and(|subject| subject.to_bytes() == [0; 16]) {
            return Err(SpaceEntityVectorsInvalid::NilSubject);
        }
        if vector.iter().any(|value| !value.is_finite()) {
            return Err(SpaceEntityVectorsInvalid::NonFiniteVector);
        }
        Ok(Self {
            memory,
            sealed_under,
            model,
            vector: Some(vector),
        })
    }

    /// A queued memory that is no longer active: it leaves the queue without
    /// a vector.
    pub fn withdrawn(memory: MemoryId) -> Self {
        Self {
            memory,
            sealed_under: None,
            model: [0; 16],
            vector: None,
        }
    }

    pub fn memory(&self) -> MemoryId {
        self.memory
    }

    pub fn model(&self) -> [u8; 16] {
        self.model
    }

    pub fn sealed_under(&self) -> Option<SubjectId> {
        self.sealed_under
    }

    pub fn vector(&self) -> Option<&[f32; VECTOR_DIM]> {
        self.vector.as_deref()
    }
}

/// 1..=[`MAX_MEMORY_VECTORS_PER_RECORD`] distinct memories' embeddings for
/// one generation.
#[derive(Clone, Debug)]
pub struct SpaceMemoryVectors {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    batch: [u8; 16],
    derived_at_unix_nanos: u64,
    entries: Vec<MemoryVectorEntry>,
}

impl SpaceMemoryVectors {
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        batch: [u8; 16],
        derived_at_unix_nanos: u64,
        entries: Vec<MemoryVectorEntry>,
    ) -> Result<Self, SpaceEntityVectorsError> {
        if namespace.is_system() {
            return Err(SpaceEntityVectorsInvalid::SystemNamespace.into());
        }
        if batch == [0; 16] {
            return Err(SpaceEntityVectorsInvalid::NilBatch.into());
        }
        if derived_at_unix_nanos == 0 {
            return Err(SpaceEntityVectorsInvalid::ZeroTime.into());
        }
        if entries.is_empty() {
            return Err(SpaceEntityVectorsInvalid::EmptyBatch.into());
        }
        if entries.len() > MAX_MEMORY_VECTORS_PER_RECORD {
            return Err(SpaceEntityVectorsInvalid::TooManyEntries { len: entries.len() }.into());
        }
        let mut seen = HashSet::with_capacity(entries.len());
        for entry in &entries {
            if !seen.insert(entry.memory()) {
                return Err(SpaceEntityVectorsInvalid::DuplicateMemory(entry.memory()).into());
            }
        }
        Ok(Self {
            identity,
            namespace,
            batch,
            derived_at_unix_nanos,
            entries,
        })
    }

    /// The batch id the owner gives a record of `entries` made at `derived_at`.
    pub fn batch_id(identity: SpaceIdentity, derived_at: u64, entries: &[MemoryId]) -> [u8; 16] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"space-memory-vectors-batch");
        hasher.update(&identity_bytes(identity));
        hasher.update(&derived_at.to_be_bytes());
        for memory in entries {
            hasher.update(&memory.to_be_bytes());
        }
        let mut id = [0; 16];
        id.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
        id
    }

    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }

    pub fn batch(&self) -> [u8; 16] {
        self.batch
    }

    pub fn derived_at_unix_nanos(&self) -> u64 {
        self.derived_at_unix_nanos
    }

    pub fn entries(&self) -> &[MemoryVectorEntry] {
        &self.entries
    }

    /// Seal every vector under its memory's key into the record body.
    pub fn seal(
        &self,
        keys: &dyn SubjectDataKeys,
    ) -> Result<SealedSpaceMemoryVectors, SpaceEntityVectorsError> {
        let per_entry = 16 + 1 + 16 + 16 + 4 + 12 + 4 + SEALED_VECTOR_BYTES;
        let mut body = Vec::with_capacity(2 + self.entries.len() * per_entry);
        body.extend_from_slice(&[MEMORY_BODY_TAG, self.entries.len() as u8]);
        for entry in &self.entries {
            body.extend_from_slice(&entry.memory().to_be_bytes());
            let Some(vector) = entry.vector() else {
                body.push(ENTRY_WITHDRAWN);
                continue;
            };
            put_sealed_under(&mut body, entry.sealed_under());
            body.extend_from_slice(&entry.model());
            let aad = self.entry_aad(entry.memory(), entry.sealed_under(), entry.model());
            let plain = Zeroizing::new(vector_bytes(vector));
            let sealed = match entry.sealed_under() {
                Some(subject) => keys.seal_subject_payload(subject, &aad, &plain),
                None => keys.seal_space_payload(&aad, &plain),
            }
            .map_err(SpaceEntityVectorsError::Seal)?;
            if sealed.ciphertext.len() != SEALED_VECTOR_BYTES {
                return Err(SpaceEntityVectorsInvalid::BodyEncoding.into());
            }
            body.extend_from_slice(&sealed.kek_id.to_be_bytes());
            body.extend_from_slice(&sealed.nonce);
            body.extend_from_slice(&(sealed.ciphertext.len() as u32).to_be_bytes());
            body.extend_from_slice(&sealed.ciphertext);
        }
        Ok(SealedSpaceMemoryVectors {
            record: self.clone(),
            body,
        })
    }

    fn entry_aad(
        &self,
        memory: MemoryId,
        sealed_under: Option<SubjectId>,
        model: [u8; 16],
    ) -> RowAad {
        let mut row = format!(
            "space-memory-vector/{}/{}/{}/",
            self.identity.space().0,
            self.identity.generation(),
            self.namespace.raw(),
        );
        push_hex(&mut row, &self.batch);
        row.push('/');
        push_hex(&mut row, &memory.to_be_bytes());
        row.push('/');
        match sealed_under {
            Some(subject) => push_hex(&mut row, &subject.to_bytes()),
            None => row.push_str(SPACE_KEYED),
        }
        row.push('/');
        push_hex(&mut row, &model);
        RowAad::new(self.identity.namespace().to_string(), row, ENTRY_PURPOSE)
    }
}

/// A memory vector record with its sealed body, as the WAL carries it.
#[derive(Debug)]
pub struct SealedSpaceMemoryVectors {
    record: SpaceMemoryVectors,
    body: Vec<u8>,
}

impl SealedSpaceMemoryVectors {
    /// Open a body read from the WAL. An entry whose key was destroyed opens
    /// without its vector.
    pub fn open(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        batch: [u8; 16],
        derived_at_unix_nanos: u64,
        body: &[u8],
        keys: &dyn SubjectDataKeys,
    ) -> Result<Self, SpaceEntityVectorsError> {
        let bad = || SpaceEntityVectorsError::from(SpaceEntityVectorsInvalid::BodyEncoding);
        let mut reader = Reader::new(body);
        if reader.u8().ok_or_else(bad)? != MEMORY_BODY_TAG {
            return Err(bad());
        }
        let count = usize::from(reader.u8().ok_or_else(bad)?);
        if count > MAX_MEMORY_VECTORS_PER_RECORD {
            return Err(SpaceEntityVectorsInvalid::TooManyEntries { len: count }.into());
        }
        let context = SpaceMemoryVectors {
            identity,
            namespace,
            batch,
            derived_at_unix_nanos,
            entries: Vec::new(),
        };
        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            let memory = MemoryId::from_be_bytes(reader.array().ok_or_else(bad)?);
            let sealed_under = match reader.u8().ok_or_else(bad)? {
                SEALED_SUBJECT => Some(SubjectId::from_bytes(reader.array().ok_or_else(bad)?)),
                SEALED_SPACE => None,
                ENTRY_WITHDRAWN => {
                    entries.push(MemoryVectorEntry::withdrawn(memory));
                    continue;
                }
                _ => return Err(bad()),
            };
            let model: [u8; 16] = reader.array().ok_or_else(bad)?;
            let kek_id = reader.u32().ok_or_else(bad)?;
            let nonce = reader.array().ok_or_else(bad)?;
            let len = reader.u32().ok_or_else(bad)? as usize;
            if len != SEALED_VECTOR_BYTES {
                return Err(bad());
            }
            let ciphertext = reader.take(len).ok_or_else(bad)?.to_vec();
            let secret = SealedSecret {
                kek_id,
                nonce,
                ciphertext,
            };
            let aad = context.entry_aad(memory, sealed_under, model);
            let opened = match sealed_under {
                Some(subject) => keys.open_subject_payload(subject, &aad, &secret),
                None => keys.open_space_payload(&aad, &secret),
            };
            let entry = match opened {
                Ok(plain) => MemoryVectorEntry::new(
                    memory,
                    sealed_under,
                    model,
                    vector_from_bytes(&plain).ok_or_else(bad)?,
                )?,
                Err(MentionKeyError::NoSubjectKey | MentionKeyError::NoSpaceKey) => {
                    MemoryVectorEntry {
                        memory,
                        sealed_under,
                        model,
                        vector: None,
                    }
                }
                Err(_) => return Err(SpaceEntityVectorsError::Unreadable),
            };
            entries.push(entry);
        }
        if !reader.is_empty() {
            return Err(bad());
        }
        let record =
            SpaceMemoryVectors::new(identity, namespace, batch, derived_at_unix_nanos, entries)?;
        Ok(Self {
            record,
            body: body.to_vec(),
        })
    }

    pub fn record(&self) -> &SpaceMemoryVectors {
        &self.record
    }

    pub fn body(&self) -> &[u8] {
        &self.body
    }

    fn digest(&self) -> [u8; 32] {
        let record = self.record();
        let mut hasher = blake3::Hasher::new();
        hasher.update(DIGEST_DOMAIN);
        hasher.update(&identity_bytes(record.identity()));
        hasher.update(&record.namespace().raw().to_be_bytes());
        hasher.update(&record.batch());
        hasher.update(&record.derived_at_unix_nanos().to_be_bytes());
        hasher.update(self.body());
        *hasher.finalize().as_bytes()
    }
}

/// What a record did to one of its memories.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryVectorSettlement {
    /// The vector became the memory's frame; its links are queued.
    Stored,
    /// The memory left the space, or its key is gone: it leaves the queue
    /// without a vector, and its links are never queued.
    Withdrawn,
    /// The memory was not queued (an earlier record settled it).
    NotQueued,
}

/// A record's outcome and each entry's settlement, in record order.
#[derive(Debug)]
pub struct SpaceMemoryVectorsApplied {
    outcome: SpaceEntityVectorsOutcome,
    settlements: Vec<(MemoryId, MemoryVectorSettlement)>,
    queued_after: u64,
}

impl SpaceMemoryVectorsApplied {
    pub fn outcome(&self) -> &SpaceEntityVectorsOutcome {
        &self.outcome
    }

    pub fn settlements(&self) -> &[(MemoryId, MemoryVectorSettlement)] {
        &self.settlements
    }

    /// Memories still waiting for a vector after the record.
    pub fn queued_after(&self) -> u64 {
        self.queued_after
    }

    pub fn stored(&self) -> usize {
        self.settlements
            .iter()
            .filter(|(_, settlement)| *settlement == MemoryVectorSettlement::Stored)
            .count()
    }
}

/// Apply the record in a transaction the caller rolls back, to learn its
/// settlements before its WAL record is appended.
pub fn check_space_memory_vectors(
    txn: &WriteTransaction,
    record: &SealedSpaceMemoryVectors,
) -> Result<SpaceMemoryVectorsApplied, SpaceEntityVectorsError> {
    apply(txn, record, None, CHECK_LSN)
}

/// Apply the record at its synced `lsn` and commit.
pub fn commit_space_memory_vectors(
    txn: StatementWriteTransaction,
    sealed: &SealedSpaceMemoryVectors,
    keys: &dyn SubjectDataKeys,
    frames: &MemoryFrameSink,
    lsn: Lsn,
) -> Result<SpaceMemoryVectorsApplied, SpaceEntityVectorsError> {
    let record = sealed.record();
    let scope = RowScope::new(record.namespace(), record.identity().space());
    let applied = txn.with_graph_versions(scope, SpaceEntityVectorsError::from, |txn| {
        apply(txn, sealed, Some((keys, frames)), lsn)
    })?;
    if matches!(applied.outcome(), SpaceEntityVectorsOutcome::Applied(_)) {
        txn.stage_record_publication(scope, lsn, 0, record.derived_at_unix_nanos())?;
    }
    advance_next_lsn(&txn, lsn)?;
    txn.commit()?;
    Ok(applied)
}

fn apply(
    txn: &WriteTransaction,
    sealed: &SealedSpaceMemoryVectors,
    store: Option<(&dyn SubjectDataKeys, &MemoryFrameSink)>,
    lsn: Lsn,
) -> Result<SpaceMemoryVectorsApplied, SpaceEntityVectorsError> {
    if lsn.raw() == 0 {
        return Err(SpaceEntityVectorsError::MissingLsn);
    }
    let record = sealed.record();
    let digest = sealed.digest();
    let previous = txn
        .open_table(RECEIPTS)?
        .get(record.batch())?
        .map(|row| {
            decode_receipt(
                row.value(),
                record.identity(),
                record.batch(),
                MAX_MEMORY_VECTORS_PER_RECORD,
            )
        })
        .transpose()?;
    if let Some(receipt) = previous {
        if receipt.namespace != record.namespace() {
            return Err(SpaceEntityVectorsCorruption::WrongOwner.into());
        }
        if receipt.digest != digest {
            return Err(SpaceEntityVectorsCorruption::ConflictingRepeat.into());
        }
        return Ok(SpaceMemoryVectorsApplied {
            outcome: SpaceEntityVectorsOutcome::ExactRepeat(receipt),
            settlements: Vec::new(),
            queued_after: memory_embed_queue_len_in_write(txn)?,
        });
    }
    let scope = RowScope::new(record.namespace(), record.identity().space());
    let at = record.derived_at_unix_nanos();
    let mut settlements = Vec::with_capacity(record.entries().len());
    let mut sealed = Vec::with_capacity(record.entries().len());
    for (ordinal, entry) in record.entries().iter().enumerate() {
        let settlement = settle_memory(txn, scope, entry, store, lsn, ordinal as u32, at)?;
        if let (MemoryVectorSettlement::Stored, Some(vector)) = (settlement, entry.vector()) {
            sealed.push((entry.memory(), vector));
        }
        settlements.push((entry.memory(), settlement));
    }
    // The record's stored vectors are sealed together, after every row they
    // belong to has settled in this transaction.
    if let Some((keys, frames)) = store {
        frames
            .append(txn, scope, keys, &sealed)
            .map_err(SpaceEntityVectorsError::MemoryFrame)?;
    }
    let stored = settlements
        .iter()
        .filter(|(_, settlement)| *settlement == MemoryVectorSettlement::Stored)
        .count();
    let receipt = SpaceEntityVectorsReceipt {
        identity: record.identity(),
        namespace: record.namespace(),
        batch: record.batch(),
        digest,
        lsn,
        entries: record.entries().len() as u16,
        stored: stored as u16,
    };
    txn.open_table(RECEIPTS)?
        .insert(record.batch(), encode_receipt(receipt).as_slice())?;
    Ok(SpaceMemoryVectorsApplied {
        outcome: SpaceEntityVectorsOutcome::Applied(receipt),
        settlements,
        queued_after: memory_embed_queue_len_in_write(txn)?,
    })
}

fn settle_memory(
    txn: &WriteTransaction,
    scope: RowScope,
    entry: &MemoryVectorEntry,
    store: Option<(&dyn SubjectDataKeys, &MemoryFrameSink)>,
    lsn: Lsn,
    ordinal: u32,
    at: u64,
) -> Result<MemoryVectorSettlement, SpaceEntityVectorsError> {
    let memory = entry.memory();
    if txn.open_table(QUEUE)?.get(memory.to_be_bytes())?.is_none() {
        return Ok(MemoryVectorSettlement::NotQueued);
    }
    let row = txn
        .open_table(MEMORIES_TABLE)?
        .get(memory.to_be_bytes())?
        .map(|row| row.value());
    let live = row.filter(|row| {
        row.is_active()
            && row.namespace_id == scope.namespace_id
            && row.space_id_bytes == scope.space_id_bytes
    });
    let settlement = match (live, entry.vector()) {
        (Some(mut row), Some(_)) => {
            if store.is_some() {
                if row.embedding_model_fp != entry.model() {
                    row.embedding_model_fp = entry.model();
                    let mut memories = txn.open_table(MEMORIES_TABLE)?;
                    MemoryVersion::write_head(txn, &mut memories, &row)?;
                }
                crate::link_queue_enqueue(txn, memory, at)
                    .map_err(|error| SpaceEntityVectorsError::LinkQueue(Box::new(error)))?;
            }
            MemoryVectorSettlement::Stored
        }
        _ => MemoryVectorSettlement::Withdrawn,
    };
    memory_embed_dequeue(txn, memory)?;
    // A check runs at a placeholder LSN that orders before the write it
    // would settle; only the real apply records the settlement.
    if store.is_some() {
        settle_embedding(txn, memory, lsn, ordinal, at, settlement)?;
    }
    Ok(settlement)
}

/// Complete (stored) or skip (withdrawn) the `Embedding` obligation of the
/// write that admitted `memory`, when it is still open. A withdrawn memory
/// is never queued for links, so its open `AutoEdges` and `TemporalEdges`
/// obligations are skipped with its embedding and its write still settles.
fn settle_embedding(
    txn: &WriteTransaction,
    memory: MemoryId,
    lsn: Lsn,
    ordinal: u32,
    at: u64,
    settlement: MemoryVectorSettlement,
) -> Result<(), SpaceEntityVectorsError> {
    let error = |error: SettlementError| match error {
        SettlementError::Table(error) => SpaceEntityVectorsError::from(error),
        SettlementError::Storage(error) => SpaceEntityVectorsError::from(error),
        other => SpaceEntityVectorsError::Settlement(Box::new(other)),
    };
    let Some(root) = memory_write_root(txn, memory).map_err(error)? else {
        return Ok(());
    };
    let obligation = memory_obligation(root, memory, Stage::Embedding);
    if !obligation_is_open(txn, root, obligation).map_err(error)? {
        return Ok(());
    }
    let start = OperationKey::new(lsn.raw(), OperationKind::MemoryVector, ordinal);
    match settlement {
        MemoryVectorSettlement::Stored => {
            apply_transition(
                txn,
                Transition::new(start, root, ProgressChange::Start(obligation)).with_event_time(at),
            )
            .map_err(error)?;
            apply_transition(
                txn,
                Transition::new(
                    start.step(1),
                    root,
                    ProgressChange::Complete {
                        obligation,
                        count: 1,
                        extracted: None,
                        successors: Vec::new(),
                    },
                )
                .with_event_time(at),
            )
            .map_err(error)
        }
        MemoryVectorSettlement::Withdrawn => {
            apply_transition(
                txn,
                Transition::new(start, root, ProgressChange::Skip(obligation)).with_event_time(at),
            )
            .map_err(error)?;
            for (step, stage) in (1..).zip([Stage::AutoEdges, Stage::TemporalEdges]) {
                let links = memory_obligation(root, memory, stage);
                if obligation_is_open(txn, root, links).map_err(error)? {
                    apply_transition(
                        txn,
                        Transition::new(start.step(step), root, ProgressChange::Skip(links))
                            .with_event_time(at),
                    )
                    .map_err(error)?;
                }
            }
            Ok(())
        }
        MemoryVectorSettlement::NotQueued => apply_transition(
            txn,
            Transition::new(start, root, ProgressChange::Skip(obligation)).with_event_time(at),
        )
        .map_err(error),
    }
}
