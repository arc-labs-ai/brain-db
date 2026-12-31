//! Generation-local statement embedding work and frame pointers.
//!
//! The queue holds tokens and enqueue times. The pointer and placement tables
//! link embedded statements to their frames, and the meta table holds the
//! token counter and vector revision. Settlement may install only the token
//! currently queued for the statement. Replay re-runs maintenance idempotently,
//! keeping at most one queue row and one pointer per statement.

use std::fmt;

use brain_core::{LeadingZeroLanes, MemoryId, StatementId, SubjectId};
#[cfg(target_os = "linux")]
use redb::TableHandle;
use redb::{
    ReadTransaction, ReadableTable, ReadableTableMetadata, StorageError, TableDefinition,
    TableError, WriteTransaction,
};
use zeroize::Zeroize;

use crate::space_entity_vectors::{SpaceEntityVectorsCorruption, SpaceEntityVectorsError};
use crate::space_settlement::{
    apply_transition, obligation_is_open, Obligation, OperationKey, OperationKind, ProgressChange,
    Stage, Transition, WriteKey,
};
use crate::statement::{render_embed_text, StatementEligibility};
use crate::tables::entity_mention::EntityKeys;
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::scope::RowScope;
use crate::tables::statement::{statement_from_metadata, OpenStatementRows, StatementMetadata};
use crate::tables::vector_pointer::mark_reclaim_identity_changed;
#[cfg(target_os = "linux")]
use crate::{db::SPACE_RECORDS_OWNER_TABLE, StatementChange, StatementIndexMaintainer};
use crate::{SealedUnder, VectorPointer};

pub const STATEMENT_EMBED_QUEUE: TableDefinition<[u8; 16], [u8; 16]> =
    TableDefinition::new("__space_statement_embed_queue");
pub const STATEMENT_VECTOR_POINTERS: TableDefinition<[u8; 16], [u8; STATEMENT_POINTER_ROW_LEN]> =
    TableDefinition::new("__space_statement_vectors");
type PlacementKey = (u32, [u8; 16], u64, u64, [u8; 16]);
pub const STATEMENT_VECTOR_PLACEMENTS: TableDefinition<PlacementKey, ()> =
    TableDefinition::new("__space_statement_vector_placements");
pub const STATEMENT_VECTOR_META: TableDefinition<&str, u64> =
    TableDefinition::new("__space_statement_vector_meta");

type VectorToken = ([u8; 16], u64);
type VectorRoot = (VectorToken, u64, u32);
const SETTLEMENT_ROOTS: TableDefinition<VectorRoot, ()> =
    TableDefinition::new("__space_statement_vector_roots");
const RUNNING: TableDefinition<VectorToken, ()> =
    TableDefinition::new("__space_statement_vector_running");
const AWAITING_VISIBILITY: TableDefinition<[u8; 16], u64> =
    TableDefinition::new("__space_statement_vector_awaiting_visibility");
const TRANSITION_SEQUENCE: TableDefinition<u64, u32> =
    TableDefinition::new("__space_statement_vector_transition_sequence");

const NEXT_TOKEN: &str = "next_token";
const REVISION: &str = "revision";
const STATEMENT_SEALED_SPACE: u8 = 0;
const STATEMENT_SEALED_SUBJECT: u8 = 1;
pub const STATEMENT_POINTER_ROW_LEN: usize = crate::VECTOR_POINTER_BYTES + 16 + 17 + 8 + 2;

/// A stored statement vector's frame location, model, sealing subject and
/// token, with its leading zero lanes: whether a resident set can ever hold
/// the vector is decided from this row without reading the vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatementVectorPointer {
    pointer: VectorPointer,
    model: [u8; 16],
    sealed_under: Option<SubjectId>,
    token: u64,
    leading_zeros: LeadingZeroLanes,
}

impl StatementVectorPointer {
    pub fn new(
        pointer: VectorPointer,
        model: [u8; 16],
        sealed_under: Option<SubjectId>,
        token: u64,
        leading_zeros: LeadingZeroLanes,
    ) -> Self {
        Self {
            pointer,
            model,
            sealed_under,
            token,
            leading_zeros,
        }
    }

    pub fn pointer(&self) -> VectorPointer {
        self.pointer
    }

    pub fn model(&self) -> [u8; 16] {
        self.model
    }

    pub fn sealed_under(&self) -> Option<SubjectId> {
        self.sealed_under
    }

    pub fn token(&self) -> u64 {
        self.token
    }

    pub fn leading_zeros(&self) -> LeadingZeroLanes {
        self.leading_zeros
    }

    pub fn encode(&self) -> [u8; STATEMENT_POINTER_ROW_LEN] {
        let mut bytes = [0; STATEMENT_POINTER_ROW_LEN];
        let p = crate::VECTOR_POINTER_BYTES;
        bytes[..p].copy_from_slice(&self.pointer.to_bytes());
        bytes[p..p + 16].copy_from_slice(&self.model);
        bytes[p + 16] = match self.sealed_under {
            Some(subject) => {
                bytes[p + 17..p + 33].copy_from_slice(&subject.to_bytes());
                STATEMENT_SEALED_SUBJECT
            }
            None => STATEMENT_SEALED_SPACE,
        };
        bytes[p + 33..p + 41].copy_from_slice(&self.token.to_be_bytes());
        bytes[p + 41..].copy_from_slice(&self.leading_zeros.get().to_be_bytes());
        bytes
    }

    pub fn decode(
        bytes: &[u8; STATEMENT_POINTER_ROW_LEN],
    ) -> Result<Self, SpaceEntityVectorsError> {
        let p = crate::VECTOR_POINTER_BYTES;
        let mut raw_pointer = [0; crate::VECTOR_POINTER_BYTES];
        raw_pointer.copy_from_slice(&bytes[..p]);
        let pointer = VectorPointer::from_bytes(raw_pointer)?;
        let mut model = [0; 16];
        model.copy_from_slice(&bytes[p..p + 16]);
        let mut subject = [0; 16];
        subject.copy_from_slice(&bytes[p + 17..p + 33]);
        let sealed_under = match (bytes[p + 16], pointer.sealed_under, subject == [0; 16]) {
            (STATEMENT_SEALED_SPACE, SealedUnder::Space, true) => None,
            (STATEMENT_SEALED_SUBJECT, SealedUnder::Subject, false) => {
                Some(SubjectId::from_bytes(subject))
            }
            _ => return Err(SpaceEntityVectorsCorruption::PointerEncoding.into()),
        };
        let mut token = [0; 8];
        token.copy_from_slice(&bytes[p + 33..p + 41]);
        let leading_zeros =
            LeadingZeroLanes::from_stored(u16::from_be_bytes([bytes[p + 41], bytes[p + 42]]))
                .ok_or(SpaceEntityVectorsCorruption::PointerEncoding)?;
        Ok(Self::new(
            pointer,
            model,
            sealed_under,
            u64::from_be_bytes(token),
            leading_zeros,
        ))
    }
}

pub fn materialize_space_statement_vector_tables(txn: &WriteTransaction) -> Result<(), TableError> {
    txn.open_table(STATEMENT_EMBED_QUEUE)?;
    txn.open_table(STATEMENT_VECTOR_POINTERS)?;
    txn.open_table(STATEMENT_VECTOR_PLACEMENTS)?;
    txn.open_table(STATEMENT_VECTOR_META)?;
    txn.open_table(AWAITING_VISIBILITY)?;
    txn.open_table(RUNNING)?;
    crate::space_class_vectors::materialize_space_class_vector_tables(txn)?;
    Ok(())
}

pub fn statement_embed_enqueue(
    txn: &WriteTransaction,
    id: StatementId,
    enqueued_at: u64,
) -> Result<u64, SpaceEntityVectorsError> {
    let token = increment_meta(txn, NEXT_TOKEN)?;
    if let Some(previous) = statement_embed_token(txn, id)? {
        replace_obligation(txn, id, previous, token, enqueued_at)?;
    }
    if let Some(previous) = take_visibility(txn, id)? {
        replace_obligation(txn, id, previous, token, enqueued_at)?;
    }
    let mut row = [0; 16];
    row[..8].copy_from_slice(&token.to_be_bytes());
    row[8..].copy_from_slice(&enqueued_at.to_be_bytes());
    txn.open_table(STATEMENT_EMBED_QUEUE)?
        .insert(id.to_bytes(), row)?;
    Ok(token)
}

fn queue_token(row: [u8; 16]) -> u64 {
    let mut token = [0; 8];
    token.copy_from_slice(&row[..8]);
    u64::from_be_bytes(token)
}

pub fn statement_embed_token(
    txn: &WriteTransaction,
    id: StatementId,
) -> Result<Option<u64>, SpaceEntityVectorsError> {
    Ok(txn
        .open_table(STATEMENT_EMBED_QUEUE)?
        .get(id.to_bytes())?
        .map(|row| queue_token(row.value())))
}

pub fn statement_embed_dequeue(
    txn: &WriteTransaction,
    id: StatementId,
) -> Result<bool, SpaceEntityVectorsError> {
    Ok(txn
        .open_table(STATEMENT_EMBED_QUEUE)?
        .remove(id.to_bytes())?
        .is_some())
}

/// Statement and class embedding work still outstanding in this store: rows
/// queued for the provider and stored statement vectors awaiting visibility.
pub fn statement_embed_queue_len(txn: &ReadTransaction) -> Result<u64, SpaceEntityVectorsError> {
    let queued = txn.open_table(STATEMENT_EMBED_QUEUE)?.len()?;
    let publishing = txn.open_table(AWAITING_VISIBILITY)?.len()?;
    let classes = crate::space_class_vectors::class_embed_queue_len(txn)?;
    queued
        .checked_add(publishing)
        .and_then(|work| work.checked_add(classes))
        .ok_or_else(|| {
            StorageError::Corrupted("statement vector work count overflow".into()).into()
        })
}

pub fn associate_write(
    txn: &WriteTransaction,
    root: WriteKey,
    entry: Obligation,
) -> Result<bool, SpaceEntityVectorsError> {
    let key = (entry.item(), entry.token());
    txn.open_table(SETTLEMENT_ROOTS)?
        .insert((key, root.lsn(), root.member()), ())?;
    Ok(txn.open_table(RUNNING)?.get(key)?.is_some())
}

pub fn start_associated_write(
    txn: &WriteTransaction,
    root: WriteKey,
    entry: Obligation,
    at: u64,
) -> Result<(), SpaceEntityVectorsError> {
    transition(txn, root, ProgressChange::Start(entry), at)
}

fn roots(
    txn: &WriteTransaction,
    key: VectorToken,
) -> Result<Vec<WriteKey>, SpaceEntityVectorsError> {
    let mut roots = Vec::new();
    let associated = txn.open_table(SETTLEMENT_ROOTS)?;
    for row in associated.range((key, 0, 0)..=(key, u64::MAX, u32::MAX))? {
        let (root, _) = row?;
        let (_, lsn, member) = root.value();
        roots.push(WriteKey::new(lsn, member));
    }
    Ok(roots)
}

/// Applies `change` to the vector obligation `root` holds. A write whose
/// extraction family already ended (a stage failure released its vector
/// obligations) no longer holds it, and is no change.
fn transition(
    txn: &WriteTransaction,
    root: WriteKey,
    change: ProgressChange,
    at: u64,
) -> Result<(), SpaceEntityVectorsError> {
    let held = match &change {
        ProgressChange::Start(obligation)
        | ProgressChange::Retry(obligation)
        | ProgressChange::Skip(obligation)
        | ProgressChange::Complete { obligation, .. }
        | ProgressChange::Replace { obligation, .. } => *obligation,
        _ => {
            return Err(StorageError::Corrupted(
                "statement vector maintenance applies only obligation transitions".into(),
            )
            .into())
        }
    };
    if !obligation_is_open(txn, root, held)
        .map_err(|error| StorageError::Corrupted(error.to_string()))?
    {
        return Ok(());
    }
    let mut sequences = txn.open_table(TRANSITION_SEQUENCE)?;
    let next = sequences.get(root.lsn())?.map_or(0, |row| row.value());
    let Some(following) = next.checked_add(1) else {
        return Err(StorageError::Corrupted(
            "statement vector transition sequence exhausted".into(),
        )
        .into());
    };
    let operation =
        OperationKey::new(root.lsn(), OperationKind::StatementVectors, root.member()).step(next);
    apply_transition(
        txn,
        Transition::new(operation, root, change).with_event_time(at),
    )
    .map_err(|error| StorageError::Corrupted(error.to_string()))?;
    sequences.insert(root.lsn(), following)?;
    Ok(())
}

fn operation_time() -> Result<u64, SpaceEntityVectorsError> {
    use std::time::{SystemTime, UNIX_EPOCH};

    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| StorageError::Io(std::io::Error::other(error)))?;
    u64::try_from(elapsed.as_nanos())
        .map_err(|error| StorageError::Io(std::io::Error::other(error)).into())
}

fn obligation(key: VectorToken) -> Obligation {
    Obligation::new(Stage::StatementVectors, key.0, key.1)
}

fn clear_roots(
    txn: &WriteTransaction,
    key: VectorToken,
    roots: &[WriteKey],
) -> Result<(), SpaceEntityVectorsError> {
    let mut associated = txn.open_table(SETTLEMENT_ROOTS)?;
    for root in roots {
        associated.remove((key, root.lsn(), root.member()))?;
    }
    txn.open_table(RUNNING)?.remove(key)?;
    Ok(())
}

fn replace_obligation(
    txn: &WriteTransaction,
    id: StatementId,
    previous: u64,
    replacement: u64,
    at: u64,
) -> Result<(), SpaceEntityVectorsError> {
    let previous = (id.to_bytes(), previous);
    let replacement = (id.to_bytes(), replacement);
    let roots = roots(txn, previous)?;
    for &root in &roots {
        transition(
            txn,
            root,
            ProgressChange::Replace {
                obligation: obligation(previous),
                replacement: obligation(replacement),
            },
            at,
        )?;
    }
    clear_roots(txn, previous, &roots)?;
    let mut associated = txn.open_table(SETTLEMENT_ROOTS)?;
    for root in roots {
        associated.insert((replacement, root.lsn(), root.member()), ())?;
    }
    Ok(())
}

fn start(
    txn: &WriteTransaction,
    key: VectorToken,
    roots: &[WriteKey],
    retry: bool,
    at: u64,
) -> Result<(), SpaceEntityVectorsError> {
    if roots.is_empty() {
        return Ok(());
    }
    let was_running = txn.open_table(RUNNING)?.get(key)?.is_some();
    if was_running && !retry {
        return Ok(());
    }
    for &root in roots {
        if was_running {
            transition(txn, root, ProgressChange::Retry(obligation(key)), at)?;
        }
        transition(txn, root, ProgressChange::Start(obligation(key)), at)?;
    }
    txn.open_table(RUNNING)?.insert(key, ())?;
    Ok(())
}

pub fn finish_obligation(
    txn: &WriteTransaction,
    id: StatementId,
    token: u64,
    count: u64,
) -> Result<(), SpaceEntityVectorsError> {
    let key = (id.to_bytes(), token);
    let roots = roots(txn, key)?;
    if !roots.is_empty() {
        let at = operation_time()?;
        let entry = obligation(key);
        if count == 0 {
            let running = txn.open_table(RUNNING)?.get(key)?.is_some();
            for &root in &roots {
                if running {
                    transition(txn, root, ProgressChange::Retry(entry), at)?;
                }
                transition(txn, root, ProgressChange::Skip(entry), at)?;
            }
        } else {
            start(txn, key, &roots, false, at)?;
            for &root in &roots {
                transition(
                    txn,
                    root,
                    ProgressChange::Complete {
                        obligation: entry,
                        count,
                        extracted: None,
                        successors: Vec::new(),
                    },
                    at,
                )?;
            }
        }
    }
    clear_roots(txn, key, &roots)
}

pub fn record_stored(
    txn: &WriteTransaction,
    id: StatementId,
    token: u64,
) -> Result<(), SpaceEntityVectorsError> {
    let key = (id.to_bytes(), token);
    let roots = roots(txn, key)?;
    if !roots.is_empty() {
        start(txn, key, &roots, false, operation_time()?)?;
        txn.open_table(AWAITING_VISIBILITY)?.insert(key.0, token)?;
    }
    Ok(())
}

fn take_visibility(
    txn: &WriteTransaction,
    id: StatementId,
) -> Result<Option<u64>, SpaceEntityVectorsError> {
    Ok(txn
        .open_table(AWAITING_VISIBILITY)?
        .remove(id.to_bytes())?
        .map(|row| row.value()))
}

pub fn pending_visibility(
    txn: &ReadTransaction,
    id: StatementId,
    token: u64,
) -> Result<Option<u64>, SpaceEntityVectorsError> {
    Ok(txn
        .open_table(AWAITING_VISIBILITY)?
        .get(id.to_bytes())?
        .map(|row| row.value())
        .filter(|pending| *pending == token))
}

pub fn acknowledge_visibility(
    txn: &WriteTransaction,
    id: StatementId,
    token: u64,
) -> Result<(), SpaceEntityVectorsError> {
    let pending = txn
        .open_table(AWAITING_VISIBILITY)?
        .get(id.to_bytes())?
        .map(|row| row.value());
    if pending == Some(token) {
        finish_obligation(txn, id, token, 1)?;
        take_visibility(txn, id)?;
    }
    Ok(())
}

pub fn statement_vector_pointer_drop(
    txn: &WriteTransaction,
    scope: RowScope,
    id: StatementId,
) -> Result<bool, SpaceEntityVectorsError> {
    let key = id.to_bytes();
    let mut pointers = txn.open_table(STATEMENT_VECTOR_POINTERS)?;
    let row = pointers
        .get(key)?
        .map(|row| StatementVectorPointer::decode(&row.value()))
        .transpose()?;
    let Some(row) = row else {
        return Ok(false);
    };
    pointers.remove(key)?;
    drop(pointers);

    let pointer = row.pointer();
    let placement = (
        scope.namespace_id,
        scope.space_id_bytes,
        pointer.segment,
        pointer.frame_offset,
        key,
    );
    if txn
        .open_table(STATEMENT_VECTOR_PLACEMENTS)?
        .remove(placement)?
        .is_none()
    {
        return Err(SpaceEntityVectorsCorruption::PlacementIndex.into());
    }
    mark_reclaim_identity_changed(txn, scope)?;
    Ok(true)
}

pub fn statement_vector_revision(txn: &ReadTransaction) -> Result<u64, SpaceEntityVectorsError> {
    Ok(txn
        .open_table(STATEMENT_VECTOR_META)?
        .get(REVISION)?
        .map_or(0, |row| row.value()))
}

pub fn statement_vector_revision_bump(
    txn: &WriteTransaction,
) -> Result<u64, SpaceEntityVectorsError> {
    increment_meta(txn, REVISION)
}

fn increment_meta(txn: &WriteTransaction, key: &str) -> Result<u64, SpaceEntityVectorsError> {
    let mut meta = txn.open_table(STATEMENT_VECTOR_META)?;
    let before = meta.get(key)?.map_or(0, |row| row.value());
    let next = before.checked_add(1).ok_or_else(|| {
        StorageError::Corrupted(format!("statement vector counter overflow: {key}"))
    })?;
    meta.insert(key, next)?;
    Ok(before)
}

pub fn statement_vector_count(txn: &ReadTransaction) -> Result<u64, SpaceEntityVectorsError> {
    Ok(txn.open_table(STATEMENT_VECTOR_POINTERS)?.len()?)
}

#[derive(Debug)]
pub enum StatementEmbedCandidate {
    Embed(StatementEmbedRequest),
    Withdrawn { id: StatementId, token: u64 },
}

impl StatementEmbedCandidate {
    pub fn has_pending_visibility(txn: &ReadTransaction) -> Result<bool, SpaceEntityVectorsError> {
        Ok(!txn.open_table(AWAITING_VISIBILITY)?.is_empty()?)
    }

    /// Every stored statement vector whose writes still wait for it to
    /// become visible to recall, with the token it was stored under. At most
    /// one row per stored vector.
    pub fn awaiting_visibility(
        txn: &ReadTransaction,
    ) -> Result<Vec<(StatementId, u64)>, SpaceEntityVectorsError> {
        txn.open_table(AWAITING_VISIBILITY)?
            .iter()?
            .map(|row| {
                let (id, token) = row?;
                Ok((StatementId::from_bytes(id.value()), token.value()))
            })
            .collect()
    }

    /// Requeues a page of interrupted provider claims before publishing the generation.
    pub fn recover_claims(
        txn: &WriteTransaction,
        after: Option<([u8; 16], u64)>,
        limit: std::num::NonZeroUsize,
    ) -> Result<Option<([u8; 16], u64)>, SpaceEntityVectorsError> {
        let lower = after.map_or(std::ops::Bound::Unbounded, std::ops::Bound::Excluded);
        let page = txn
            .open_table(RUNNING)?
            .range((lower, std::ops::Bound::Unbounded))?
            .take(limit.get())
            .map(|row| row.map(|(key, _)| key.value()))
            .collect::<Result<Vec<_>, _>>()?;
        let at = operation_time()?;
        for &key in &page {
            let id = StatementId::from_bytes(key.0);
            if statement_embed_token(txn, id)? == Some(key.1) {
                for root in roots(txn, key)? {
                    transition(txn, root, ProgressChange::Retry(obligation(key)), at)?;
                }
                txn.open_table(RUNNING)?.remove(key)?;
            }
        }
        Ok(page.last().copied())
    }

    pub fn claim_batch(
        txn: WriteTransaction,
        candidates: Vec<Self>,
    ) -> Result<Vec<Self>, SpaceEntityVectorsError> {
        let at = operation_time()?;
        let mut claimed = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            let (id, token) = match &candidate {
                Self::Embed(request) => (request.id(), request.token()),
                Self::Withdrawn { id, token } => (*id, *token),
            };
            if statement_embed_token(&txn, id)? == Some(token) {
                let key = (id.to_bytes(), token);
                start(&txn, key, &roots(&txn, key)?, true, at)?;
                claimed.push(candidate);
            }
        }
        txn.commit()?;
        Ok(claimed)
    }
}

pub struct StatementEmbedRequest {
    id: StatementId,
    token: u64,
    text: String,
    sealed_under: Option<SubjectId>,
}

impl StatementEmbedRequest {
    pub fn id(&self) -> StatementId {
        self.id
    }

    pub fn token(&self) -> u64 {
        self.token
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn sealed_under(&self) -> Option<SubjectId> {
        self.sealed_under
    }
}

impl Drop for StatementEmbedRequest {
    fn drop(&mut self) {
        self.text.zeroize();
    }
}

impl fmt::Debug for StatementEmbedRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StatementEmbedRequest")
            .field("id", &self.id)
            .field("token", &self.token)
            .field("sealed_under", &self.sealed_under)
            .finish_non_exhaustive()
    }
}

pub fn statement_embed_queue(
    txn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    limit: usize,
) -> Result<Vec<StatementEmbedCandidate>, SpaceEntityVectorsError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let queued = {
        let queue = txn.open_table(STATEMENT_EMBED_QUEUE)?;
        let mut queued = Vec::new();
        for entry in queue.iter()?.take(limit) {
            let (id, row) = entry?;
            queued.push((StatementId::from(id.value()), queue_token(row.value())));
        }
        queued
    };
    let rows = txn.open_statement_rows()?;
    let memories = txn.open_table(MEMORIES_TABLE)?;
    let mut candidates = Vec::with_capacity(queued.len());
    for (id, token) in queued {
        let (text, sealed_under) = {
            let Some(row) = rows.get(&id.to_bytes())?.map(|row| row.value()) else {
                candidates.push(StatementEmbedCandidate::Withdrawn { id, token });
                continue;
            };
            let Some((eligible, memory)) = StatementEligibility::for_embedding(&row, scope) else {
                candidates.push(StatementEmbedCandidate::Withdrawn { id, token });
                continue;
            };
            let Some(source) = statement_source(&memories, scope, memory)?
                .filter(|source| eligible.accepts_source(source, memory, scope))
            else {
                candidates.push(StatementEmbedCandidate::Withdrawn { id, token });
                continue;
            };
            let Some(statement) = statement_from_metadata(&row) else {
                candidates.push(StatementEmbedCandidate::Withdrawn { id, token });
                continue;
            };
            match render_embed_text(txn, keys, &statement) {
                Ok(text) => (text, source.subject()),
                Err(_) => {
                    candidates.push(StatementEmbedCandidate::Withdrawn { id, token });
                    continue;
                }
            }
        };
        candidates.push(StatementEmbedCandidate::Embed(StatementEmbedRequest {
            id,
            token,
            text,
            sealed_under,
        }));
    }
    Ok(candidates)
}

pub fn statement_source(
    memories: &impl ReadableTable<[u8; 16], MemoryMetadata>,
    scope: RowScope,
    id: MemoryId,
) -> Result<Option<MemoryMetadata>, SpaceEntityVectorsError> {
    if id.namespace().raw() != scope.namespace_id {
        return Ok(None);
    }
    let key = id.to_be_bytes();
    let Some(row) = memories.get(key)?.map(|row| row.value()) else {
        return Ok(None);
    };
    if row.memory_id_bytes != key
        || row.namespace_id != scope.namespace_id
        || row.space_id_bytes != scope.space_id_bytes
    {
        return Err(SpaceEntityVectorsCorruption::WrongOwner.into());
    }
    Ok(Some(row))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StatementEmbedInput {
    kind: u8,
    modality: u8,
    /// The stating entity a modal claim's text names; `None` for an actual
    /// claim, whose text names no stating entity.
    stated_by: Option<[u8; 16]>,
    subject_kind: u8,
    subject_entity_bytes: [u8; 16],
    predicate_id: u32,
    object_discriminant: u8,
    object_blob: Vec<u8>,
}

impl StatementEmbedInput {
    pub fn of(row: &StatementMetadata) -> Self {
        Self {
            kind: row.kind,
            modality: row.modality,
            stated_by: (row.modality
                != crate::statement::resolve::modality_to_byte(brain_core::ClaimModality::Actual))
            .then_some(row.stated_by_bytes)
            .flatten(),
            subject_kind: row.subject_kind,
            subject_entity_bytes: row.subject_entity_bytes,
            predicate_id: row.predicate_id,
            object_discriminant: row.object_discriminant,
            object_blob: row.object_blob.clone(),
        }
    }

    pub fn needs_new_vector(
        before: Option<&StatementMetadata>,
        after: &StatementMetadata,
        scope: RowScope,
    ) -> bool {
        StatementEligibility::for_embedding(after, scope).is_some()
            && before.is_none_or(|before| {
                StatementEligibility::for_embedding(before, scope).is_none()
                    || Self::of(before) != Self::of(after)
            })
    }
}

pub struct StatementVectorMaintainer;

#[cfg(target_os = "linux")]
impl StatementIndexMaintainer for StatementVectorMaintainer {
    fn maintain(
        &self,
        txn: &WriteTransaction,
        change: &StatementChange,
    ) -> Result<(), StorageError> {
        if !txn
            .list_tables()?
            .any(|table| table.name() == SPACE_RECORDS_OWNER_TABLE.name())
        {
            return Ok(());
        }
        let after = change.after();
        let Some(row) = after.or(change.before()) else {
            return Ok(());
        };
        let id = StatementId::from(row.statement_id_bytes);
        let scope = row.scope();
        match after {
            Some(after) if StatementEmbedInput::needs_new_vector(change.before(), after, scope) => {
                statement_vector_pointer_drop(txn, scope, id).map_err(storage)?;
                statement_embed_enqueue(txn, id, after.extracted_at_unix_nanos).map_err(storage)?;
            }
            Some(after) if StatementEligibility::for_embedding(after, scope).is_some() => {}
            _ => {
                if let Some(token) = statement_embed_token(txn, id).map_err(storage)? {
                    statement_embed_dequeue(txn, id).map_err(storage)?;
                    finish_obligation(txn, id, token, 0).map_err(storage)?;
                }
                if let Some(token) = take_visibility(txn, id).map_err(storage)? {
                    finish_obligation(txn, id, token, 0).map_err(storage)?;
                }
                statement_vector_pointer_drop(txn, scope, id).map_err(storage)?;
            }
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn storage(error: SpaceEntityVectorsError) -> StorageError {
    match error {
        SpaceEntityVectorsError::Storage(error)
        | SpaceEntityVectorsError::Table(TableError::Storage(error)) => error,
        error => StorageError::Corrupted(error.to_string()),
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::sync::Arc;

    use brain_core::{
        EvidenceRef, ExtractorId, Polarity, PredicateId, Statement, StatementKind, StatementObject,
        StatementValue, SubjectRef, TrustTier, WriterChannel,
    };
    use redb::{Database, ReadableDatabase};

    use super::*;
    use crate::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
    use crate::tables::statement::{metadata_from_statement, EvidenceEntryRow};
    use crate::{StatementMaintainers, StatementWriteTransaction};

    const SCOPE: RowScope = RowScope {
        namespace_id: 0,
        space_id_bytes: [2; 16],
    };

    fn fixture(owner: bool) -> (tempfile::TempDir, Database, Arc<StatementMaintainers>) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::create(dir.path().join("metadata.redb")).unwrap();
        let txn = db.begin_write().unwrap();
        if owner {
            let mut record = [1; 64];
            record[16..32].copy_from_slice(&SCOPE.space_id_bytes);
            txn.open_table(SPACE_RECORDS_OWNER_TABLE)
                .unwrap()
                .insert("generation", record.as_slice())
                .unwrap();
            txn.open_table(SPACES_TABLE)
                .unwrap()
                .insert(
                    space_key(SCOPE.namespace_id, SCOPE.space_id_bytes),
                    SpaceMetadata::new(1, String::new(), None),
                )
                .unwrap();
        }
        materialize_space_statement_vector_tables(&txn).unwrap();
        txn.commit().unwrap();
        let maintainers = Arc::new(StatementMaintainers::new(
            vec![Arc::new(StatementVectorMaintainer)],
            Vec::new(),
            1,
        ));
        (dir, db, maintainers)
    }

    fn row(object: StatementObject) -> StatementMetadata {
        let memory = MemoryId::from_raw(1);
        let statement = Statement::new_root(
            StatementId::from_bytes([1; 16]),
            StatementKind::Fact,
            SubjectRef::Memory(memory),
            PredicateId::from(1),
            object,
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            1,
            1,
        );
        let mut row = metadata_from_statement(&statement, SCOPE);
        row.evidence_inline.push(EvidenceEntryRow {
            memory_id_bytes: memory.to_be_bytes(),
            source_group_id: 1,
            confidence_milli: 900,
            timestamp_unix_nanos: 1,
            extractor_id: 0,
        });
        row
    }

    fn text(value: &str) -> StatementObject {
        StatementObject::Value(StatementValue::Text(value.into()))
    }

    fn put(txn: &StatementWriteTransaction, row: &StatementMetadata) {
        txn.open_statement_rows_mut()
            .unwrap()
            .put_graph_row(&row.statement_id_bytes, row)
            .unwrap();
    }

    fn seed_pointer(
        txn: &WriteTransaction,
        row: &StatementMetadata,
        token: u64,
    ) -> StatementVectorPointer {
        let pointer = VectorPointer::new(1, 128, 0, SealedUnder::Space).unwrap();
        let stored = StatementVectorPointer::new(
            pointer,
            [3; 16],
            None,
            token,
            LeadingZeroLanes::from_stored(0).unwrap(),
        );
        txn.open_table(STATEMENT_VECTOR_POINTERS)
            .unwrap()
            .insert(row.statement_id_bytes, stored.encode())
            .unwrap();
        txn.open_table(STATEMENT_VECTOR_PLACEMENTS)
            .unwrap()
            .insert(
                (
                    row.namespace_id,
                    row.space_id_bytes,
                    1,
                    128,
                    row.statement_id_bytes,
                ),
                (),
            )
            .unwrap();
        stored
    }

    #[test]
    fn maintainer_ignores_a_namespace_store() {
        let (_dir, db, maintainers) = fixture(false);
        let row = row(text("claim"));
        let txn = StatementWriteTransaction::begin(&db, Some(&maintainers)).unwrap();
        put(&txn, &row);
        txn.commit().unwrap();

        let snapshot = db.begin_read().unwrap();
        assert!(snapshot
            .open_statement_rows()
            .unwrap()
            .get(row.statement_id_bytes)
            .unwrap()
            .is_some());
        assert_eq!(statement_embed_queue_len(&snapshot).unwrap(), 0);
    }

    #[test]
    fn withdrawal_deletes_queue_and_pointer() {
        let (_dir, db, maintainers) = fixture(true);
        let mut row = row(text("claim"));
        let id = StatementId::from_bytes(row.statement_id_bytes);
        let txn = StatementWriteTransaction::begin(&db, Some(&maintainers)).unwrap();
        put(&txn, &row);
        let token = statement_embed_token(&txn, id).unwrap().unwrap();
        seed_pointer(&txn, &row, token);
        txn.commit().unwrap();

        let txn = StatementWriteTransaction::begin(&db, Some(&maintainers)).unwrap();
        row.tombstoned = 1;
        put(&txn, &row);
        txn.commit().unwrap();

        let snapshot = db.begin_read().unwrap();
        assert_eq!(statement_embed_queue_len(&snapshot).unwrap(), 0);
        assert_eq!(statement_vector_count(&snapshot).unwrap(), 0);
        assert!(snapshot
            .open_table(STATEMENT_VECTOR_PLACEMENTS)
            .unwrap()
            .is_empty()
            .unwrap());
    }

    #[test]
    fn input_change_requeues_with_a_fresh_token() {
        let (_dir, db, maintainers) = fixture(true);
        let mut row = row(text("claim"));
        let id = StatementId::from_bytes(row.statement_id_bytes);
        let txn = StatementWriteTransaction::begin(&db, Some(&maintainers)).unwrap();
        put(&txn, &row);
        let token = statement_embed_token(&txn, id).unwrap().unwrap();
        seed_pointer(&txn, &row, token);
        txn.commit().unwrap();

        let txn = StatementWriteTransaction::begin(&db, Some(&maintainers)).unwrap();
        row.predicate_id += 1;
        put(&txn, &row);
        assert_eq!(statement_embed_token(&txn, id).unwrap(), Some(token + 1));
        txn.commit().unwrap();

        let snapshot = db.begin_read().unwrap();
        assert_eq!(statement_embed_queue_len(&snapshot).unwrap(), 1);
        assert_eq!(statement_vector_count(&snapshot).unwrap(), 0);
        assert!(snapshot
            .open_table(STATEMENT_VECTOR_PLACEMENTS)
            .unwrap()
            .is_empty()
            .unwrap());
    }

    #[test]
    fn corrupt_statement_pointer_is_refused() {
        let (_dir, db, _) = fixture(true);
        let row = row(text("claim"));
        let txn = db.begin_write().unwrap();
        let pointer = seed_pointer(&txn, &row, 1);
        let mut bytes = pointer.encode();
        assert_eq!(StatementVectorPointer::decode(&bytes).unwrap(), pointer);
        bytes[crate::VECTOR_POINTER_BYTES + 16] = u8::MAX;
        txn.open_table(STATEMENT_VECTOR_POINTERS)
            .unwrap()
            .insert(row.statement_id_bytes, bytes)
            .unwrap();
        assert!(matches!(
            statement_vector_pointer_drop(
                &txn,
                row.scope(),
                StatementId::from_bytes(row.statement_id_bytes)
            ),
            Err(SpaceEntityVectorsError::Corruption(
                SpaceEntityVectorsCorruption::PointerEncoding
            ))
        ));
        assert_eq!(
            txn.open_table(STATEMENT_VECTOR_POINTERS)
                .unwrap()
                .get(row.statement_id_bytes)
                .unwrap()
                .unwrap()
                .value(),
            bytes
        );
        assert_eq!(
            txn.open_table(STATEMENT_VECTOR_PLACEMENTS)
                .unwrap()
                .len()
                .unwrap(),
            1
        );
    }

    #[test]
    fn stored_statement_pointer_keeps_the_leading_zero_lanes_of_its_vector() {
        let pointer = VectorPointer::new(1, 128, 0, SealedUnder::Space).unwrap();
        let zeros = LeadingZeroLanes::from_stored(brain_core::VECTOR_DIM as u16).unwrap();
        let stored = StatementVectorPointer::new(pointer, [3; 16], None, 7, zeros);
        let decoded = StatementVectorPointer::decode(&stored.encode()).unwrap();
        assert_eq!(decoded, stored);
        assert_eq!(decoded.leading_zeros(), zeros);
    }

    #[test]
    fn statement_pointer_with_more_leading_zero_lanes_than_a_vector_has_is_refused() {
        let pointer = VectorPointer::new(1, 128, 0, SealedUnder::Space).unwrap();
        let zeros = LeadingZeroLanes::from_stored(0).unwrap();
        let mut bytes = StatementVectorPointer::new(pointer, [3; 16], None, 7, zeros).encode();
        let over = brain_core::VECTOR_DIM as u16 + 1;
        bytes[STATEMENT_POINTER_ROW_LEN - 2..].copy_from_slice(&over.to_be_bytes());
        assert!(matches!(
            StatementVectorPointer::decode(&bytes),
            Err(SpaceEntityVectorsError::Corruption(
                SpaceEntityVectorsCorruption::PointerEncoding
            ))
        ));
    }

    #[test]
    fn embed_input_rule_ignores_metadata_only_changes() {
        let before = row(text("claim"));
        let scope = before.scope();
        let changed = |after| StatementEmbedInput::needs_new_vector(Some(&before), &after, scope);
        let mut after = before.clone();
        after.confidence = 0.5;
        after.extracted_at_unix_nanos += 1;
        after.session_id += 1;
        assert!(!changed(after));

        let mut after = before.clone();
        after.subject_entity_bytes = MemoryId::from_raw(2).to_be_bytes();
        assert!(changed(after));
        let mut after = before.clone();
        after.predicate_id += 1;
        assert!(changed(after));
        let mut after = before.clone();
        let object = row(StatementObject::Value(StatementValue::Bool(true)));
        after.object_discriminant = object.object_discriminant;
        after.object_blob = object.object_blob;
        assert!(changed(after));
        let mut after = before.clone();
        after.object_blob = row(text("different claim")).object_blob;
        assert!(changed(after));
        let mut after = before.clone();
        after.modality = after.modality.wrapping_add(1);
        assert!(
            changed(after),
            "the embedding text names a modal claim's modality"
        );
        let actual = crate::statement::resolve::modality_to_byte(brain_core::ClaimModality::Actual);
        let recommended =
            crate::statement::resolve::modality_to_byte(brain_core::ClaimModality::Recommended);
        let mut after = before.clone();
        after.modality = actual;
        let mut stated = after.clone();
        stated.stated_by_bytes = Some([7; 16]);
        assert_eq!(
            StatementEmbedInput::of(&after),
            StatementEmbedInput::of(&stated),
            "an actual claim's text names no stating entity"
        );
        let mut modal = after.clone();
        modal.modality = recommended;
        let mut stated = modal.clone();
        stated.stated_by_bytes = Some([7; 16]);
        assert!(
            StatementEmbedInput::needs_new_vector(Some(&modal), &stated, scope),
            "a modal claim's text names its stating entity"
        );
    }
}
