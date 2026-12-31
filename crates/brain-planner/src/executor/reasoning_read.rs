//! Snapshot and work limits for a reasoning request.

use std::cell::Cell;
use std::ops::Deref;

use brain_core::{EdgeKind, MemoryId, VECTOR_DIM};
use brain_metadata::db::StoreRead;
use brain_metadata::tables::edge::{
    list_memory_edges_from, list_memory_edges_from_checked, list_memory_edges_to,
    list_memory_edges_to_checked,
};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{EntityKeys, GenerationReadKeys, RowScope, SpaceEntityKeys, SubjectDataKeys};
use redb::{ReadTransaction, ReadableTable};

use super::context::QueryCues;
use super::path::search_scoped_memories;
use super::{ExecError, ExecutorContext, QueryDeadline, ResidentSpaceRead, TxnSnapshot};
use crate::plan::common::SessionScope;

const EDGE_ENTRIES: usize = 4096;
const VECTOR_ROWS: usize = 100_000;
const FRAME_CACHE_BYTES: usize = 512 * std::mem::size_of::<(u128, [f32; VECTOR_DIM])>();

pub enum ReasoningRead<'a> {
    /// A tenant store's snapshot, with the entity keys of the one space the
    /// reasoning reads, or `None` when that space has none.
    Namespace(StoreRead, Option<SpaceEntityKeys>),
    Exact(&'a ReadTransaction, &'a GenerationReadKeys),
}

impl Deref for ReasoningRead<'_> {
    type Target = ReadTransaction;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Namespace(txn, _) => txn,
            Self::Exact(txn, _) => txn,
        }
    }
}

impl ReasoningRead<'_> {
    pub fn subject_keys(&self) -> Option<&dyn SubjectDataKeys> {
        match self {
            Self::Namespace(_, keys) => keys.as_deref().map(|keys| keys as &dyn SubjectDataKeys),
            Self::Exact(_, keys) => Some(*keys),
        }
    }

    pub fn entity_keys(&self) -> Option<&dyn EntityKeys> {
        match self {
            Self::Namespace(_, keys) => keys.as_deref().map(|keys| keys as &dyn EntityKeys),
            Self::Exact(_, keys) => Some(*keys),
        }
    }
}

pub type Neighbours = Vec<(EdgeKind, MemoryId, f32)>;

pub trait ReasoningContext {
    fn read(&self) -> Result<ReasoningRead<'_>, ExecError>;
    fn scope(&self) -> RowScope;
    fn overlay(&self) -> Option<&TxnSnapshot>;
    fn is_tombstoned(&self, id: MemoryId) -> bool;
    fn check(&self) -> Result<(), ExecError> {
        Ok(())
    }
    fn admit_edge(&self) -> Result<(), ExecError> {
        Ok(())
    }
    fn exact(&self) -> bool {
        false
    }
    fn query_vector(&self, text: &str) -> Result<[f32; VECTOR_DIM], ExecError>;
    fn vector_for(&self, id: MemoryId) -> Result<Option<[f32; VECTOR_DIM]>, ExecError>;
    fn search(
        &self,
        text: &str,
        sessions: &SessionScope,
        k: usize,
        ef: usize,
    ) -> Result<Vec<(MemoryId, f32)>, ExecError>;

    fn neighbours(
        &self,
        txn: &ReadTransaction,
        node: MemoryId,
        outgoing: bool,
    ) -> Result<Neighbours, ExecError> {
        let page = if self.exact() {
            if outgoing {
                list_memory_edges_from_checked(txn, node, None, 0, read_error, || self.admit_edge())
            } else {
                list_memory_edges_to_checked(txn, node, None, 0, read_error, || self.admit_edge())
            }
        } else if outgoing {
            list_memory_edges_from(txn, node, None, 0).map_err(read_error)
        } else {
            list_memory_edges_to(txn, node, None, 0).map_err(read_error)
        }?;
        Ok(page
            .rows
            .into_iter()
            .map(|(kind, id, data)| (kind, id, data.weight))
            .collect())
    }

    fn allows(
        &self,
        txn: &ReadTransaction,
        id: MemoryId,
        sessions: &SessionScope,
    ) -> Result<bool, ExecError> {
        self.check()?;
        if self
            .overlay()
            .is_some_and(|overlay| overlay.tombstoned.contains(&id))
        {
            return Ok(false);
        }
        let table = txn.open_table(MEMORIES_TABLE).map_err(read_error)?;
        if let Some(row) = table.get(id.to_be_bytes()).map_err(read_error)? {
            let row = row.value();
            let scope = self.scope();
            if row.namespace_id != scope.namespace_id
                || row.space_id_bytes != scope.space_id_bytes
                || !sessions.contains(row.session_id.into())
                || (self.exact() && !row.is_active())
            {
                return Ok(false);
            }
            self.check_payload(&row)?;
            return Ok(true);
        }
        Ok(self
            .overlay()
            .and_then(|overlay| overlay.pending_memories.get(&id))
            .is_some_and(|pending| sessions.contains(pending.session_id)))
    }

    fn check_payload(&self, _row: &MemoryMetadata) -> Result<(), ExecError> {
        Ok(())
    }
}

impl ReasoningContext for ExecutorContext {
    fn read(&self) -> Result<ReasoningRead<'_>, ExecError> {
        let store = self.tenant_store()?;
        let txn = store.read_txn().map_err(read_error)?;
        Ok(ReasoningRead::Namespace(
            txn,
            store.entity_keys(ReasoningContext::scope(self)).ok(),
        ))
    }

    fn scope(&self) -> RowScope {
        self.caller_scope()
    }
    fn overlay(&self) -> Option<&TxnSnapshot> {
        self.txn.as_deref()
    }
    fn is_tombstoned(&self, id: MemoryId) -> bool {
        self.index.is_tombstoned(id)
    }
    fn query_vector(&self, text: &str) -> Result<[f32; VECTOR_DIM], ExecError> {
        self.query_cue(text)
    }
    fn vector_for(&self, id: MemoryId) -> Result<Option<[f32; VECTOR_DIM]>, ExecError> {
        self.semantic_retriever()?
            .vector_for(id)
            .map_err(read_error)
    }

    fn search(
        &self,
        text: &str,
        sessions: &SessionScope,
        k: usize,
        ef: usize,
    ) -> Result<Vec<(MemoryId, f32)>, ExecError> {
        search_scoped_memories(self, text, sessions, k, ef)
    }
}

/// One admitted generation, with a single committed snapshot for the walk and trace.
pub struct ResidentReasoning<'a> {
    records: &'a ResidentSpaceRead,
    txn: &'a ReadTransaction,
    scope: RowScope,
    keys: &'a GenerationReadKeys,
    cues: &'a QueryCues,
    overlay: Option<&'a TxnSnapshot>,
    deadline: &'a QueryDeadline,
    remaining_edges: Cell<usize>,
    remaining_vectors: Cell<usize>,
}

impl ResidentReasoning<'_> {
    pub fn with_snapshot<'a, T, E: From<ExecError>>(
        records: &'a ResidentSpaceRead,
        keys: &'a GenerationReadKeys,
        cues: &'a QueryCues,
        overlay: Option<&'a TxnSnapshot>,
        deadline: &'a QueryDeadline,
        run: impl FnOnce(&ResidentReasoning<'_>) -> Result<T, E>,
    ) -> Result<T, E> {
        if records.identity() != keys.identity() {
            return Err(read_error("reasoning keys belong to a different generation").into());
        }
        records.with_scoped_snapshot(
            |error| read_error(error).into(),
            |txn, scope| {
                let ctx = ResidentReasoning {
                    records,
                    txn,
                    scope,
                    keys,
                    cues,
                    overlay,
                    deadline,
                    remaining_edges: Cell::new(EDGE_ENTRIES),
                    remaining_vectors: Cell::new(VECTOR_ROWS),
                };
                ctx.check()?;
                let answer = run(&ctx)?;
                ctx.check()?;
                Ok(answer)
            },
        )
    }

    pub fn text_reader(&self) -> Result<brain_metadata::TextReader<'_>, ExecError> {
        brain_metadata::TextReader::open(self.txn, Some(self.keys), self.scope).map_err(read_error)
    }

    fn admit(&self, remaining: &Cell<usize>) -> Result<(), ExecError> {
        self.check()?;
        let next = remaining
            .get()
            .checked_sub(1)
            .ok_or(ExecError::ReasoningBudget)?;
        remaining.set(next);
        Ok(())
    }
}

impl ReasoningContext for ResidentReasoning<'_> {
    fn read(&self) -> Result<ReasoningRead<'_>, ExecError> {
        self.check()?;
        Ok(ReasoningRead::Exact(self.txn, self.keys))
    }

    fn scope(&self) -> RowScope {
        self.scope
    }
    fn overlay(&self) -> Option<&TxnSnapshot> {
        self.overlay
    }
    fn is_tombstoned(&self, _id: MemoryId) -> bool {
        false
    }
    fn exact(&self) -> bool {
        true
    }
    fn check(&self) -> Result<(), ExecError> {
        self.deadline
            .check()
            .map_err(ExecError::ReasoningInterrupted)
    }
    fn admit_edge(&self) -> Result<(), ExecError> {
        self.admit(&self.remaining_edges)
    }

    fn check_payload(&self, row: &MemoryMetadata) -> Result<(), ExecError> {
        self.keys.payload_key(row.subject()).map_err(read_error)?;
        Ok(())
    }

    fn query_vector(&self, text: &str) -> Result<[f32; VECTOR_DIM], ExecError> {
        Ok(*self
            .cues
            .get(text)
            .ok_or(ExecError::QueryCueMissing {
                text_bytes: text.len(),
            })?
            .vector())
    }

    fn vector_for(&self, id: MemoryId) -> Result<Option<[f32; VECTOR_DIM]>, ExecError> {
        self.check()?;
        let table = self.txn.open_table(MEMORIES_TABLE).map_err(read_error)?;
        let Some(row) = table.get(id.to_be_bytes()).map_err(read_error)? else {
            return Ok(self
                .overlay
                .and_then(|overlay| overlay.pending_memories.get(&id))
                .map(|row| row.vector));
        };
        let row = row.value();
        if !row.is_active() {
            return Ok(None);
        }
        self.records
            .with_frame_reader(self.txn, FRAME_CACHE_BYTES, |reader| {
                reader.read(&row, self.keys).map_err(read_error)
            })
            .0
    }

    fn search(
        &self,
        text: &str,
        sessions: &SessionScope,
        k: usize,
        _ef: usize,
    ) -> Result<Vec<(MemoryId, f32)>, ExecError> {
        let cue = self.cues.get(text).ok_or(ExecError::QueryCueMissing {
            text_bytes: text.len(),
        })?;
        let table = self.txn.open_table(MEMORIES_TABLE).map_err(read_error)?;
        self.records
            .with_frame_reader(self.txn, FRAME_CACHE_BYTES, |reader| {
                let mut hits = Vec::with_capacity(k + 1);
                for entry in table.iter().map_err(read_error)? {
                    self.admit(&self.remaining_vectors)?;
                    let (_, row) = entry.map_err(read_error)?;
                    let row = row.value();
                    let id = row.memory_id();
                    if !row.is_active()
                        || row.embedding_model_fp != *cue.fingerprint()
                        || !sessions.contains(row.session_id.into())
                        || self
                            .overlay
                            .is_some_and(|overlay| overlay.tombstoned.contains(&id))
                    {
                        continue;
                    }
                    if let Some(vector) = reader.read(&row, self.keys).map_err(read_error)? {
                        if let Some(score) = brain_index::cosine(cue.vector(), &vector) {
                            hits.push((id, score));
                            hits.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                            hits.truncate(k);
                        }
                    }
                }
                Ok(hits)
            })
            .0
    }
}

pub fn read_error(error: impl std::fmt::Display) -> ExecError {
    ExecError::MetadataReadFailed(error.to_string())
}
