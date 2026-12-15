//! One consolidation step of a space generation, committed as one
//! `SpaceConsolidation` record: at most one `Consolidated` memory derived from
//! its sources, and the memories that leave the consolidation queue.
//!
//! A step is applied against the generation as it stands at the record's LSN:
//! - a consolidating step writes its memory only while every source is an
//!   active, unconsolidated `Episodic` memory of the space; otherwise no memory
//!   is written;
//! - every step removes its sources and its settled memories from the queue,
//!   whether or not a memory was written.
//!
//! The rows a step leaves are a function of the state it is applied to and the
//! record alone, so a replay in LSN order leaves the rows the live lane left.
//! The generation records the last LSN at which a step applied; a step at or
//! below it is already applied and writes nothing.

use std::collections::HashMap;

use brain_core::{
    EdgeKind, EdgeKindRef, MemoryId, MemoryKind, NamespaceId, NodeRef, RequestId, SubjectId,
    TrustTier,
};
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::payload::{
    SpaceConsolidationPayload, SpaceEncodePayload, SpaceEncodePayloadError,
    SpaceRequestPayloadError,
};
use brain_storage::{wal::Lsn, SpaceIdentity};
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use super::{active_memory, advance_next_lsn, consolidation_queue_remove, SpaceLinkError};
use crate::recovery::memory::{collect_link_history, history_replay_error};
use crate::space_history::{append_history, HistoryChange, HistoryEvent};
use crate::tables::edge::{
    derived_by, origin as edge_origin, range_bounds, zero_disambiguator, EdgeData, EdgeKey,
    EdgeOpError, ScopedEdgeError, ScopedEdgeWriter, EDGES_REVERSE_TABLE,
};
use crate::tables::memory::{MemoryMetadata, SourceTimeSpan, MEMORIES_TABLE};
use crate::tables::scope::RowScope;
use crate::MemoryCountError;
use crate::StatementWriteTransaction;

/// The fewest sources a consolidated memory derives from.
pub const MIN_CONSOLIDATION_SOURCES: usize = 2;
/// The most sources a consolidated memory derives from.
pub const MAX_CONSOLIDATION_SOURCES: usize = 8;
/// The most memories one step settles besides its sources.
pub const MAX_CONSOLIDATION_SETTLED: usize = 64;
/// The most incoming `DerivedFrom` edges a source check visits per source; a
/// source with more is not fresh.
const INCOMING_READ_CAP: usize = 32;

const APPLIED: TableDefinition<(), u64> = TableDefinition::new("__space_consolidation_applied");

/// Body layout of a `SpaceConsolidation` record:
/// `schema u8 | step u8 | settled count u16 | settled × memory (16, big-endian)`,
/// then for a consolidating step
/// `sources count u8 | sources × memory | memory flag u8 | [length u32 | SpaceEncode payload]`.
const BODY_SCHEMA: u8 = 1;
const STEP_SETTLE: u8 = 0;
const STEP_CONSOLIDATE: u8 = 1;

/// A consolidation step that cannot be built or does not decode.
#[derive(Debug, thiserror::Error)]
pub enum SpaceConsolidationInvalid {
    #[error("consolidation requires a user namespace")]
    SystemNamespace,
    #[error("consolidation time must be nonzero")]
    ZeroTime,
    #[error("consolidation request id must be non-nil")]
    NilRequest,
    #[error("consolidation memory ids must be non-nil and of the step's namespace")]
    ForeignMemory,
    #[error("a consolidation of {len} sources is outside 2..=8")]
    SourceCount { len: usize },
    #[error(
        "a consolidation step settles at most {MAX_CONSOLIDATION_SETTLED} memories, not {len}"
    )]
    TooManySettled { len: usize },
    #[error("a settle-only step settles at least one memory")]
    NothingSettled,
    #[error("consolidation memories are not strictly ascending")]
    Unordered,
    #[error("a source is also a settled memory")]
    SourceSettled,
    #[error("the consolidated memory is not a Consolidated memory of the step's generation, request and sources")]
    Memory,
    #[error("consolidated memory payload: {0}")]
    MemoryPayload(#[from] SpaceEncodePayloadError),
    #[error("consolidation record: {0}")]
    Record(#[from] SpaceRequestPayloadError),
    #[error("consolidation body is truncated")]
    Truncated,
    #[error("consolidation body schema {0} is unknown")]
    Schema(u8),
    #[error("consolidation step tag {0} is unknown")]
    Step(u8),
    #[error("consolidation body has trailing bytes")]
    TrailingBytes,
}

/// A consolidation step's commit failed; nothing was committed.
#[derive(Debug, thiserror::Error)]
pub enum SpaceConsolidationError {
    #[error("invalid consolidation step: {0}")]
    Invalid(#[from] SpaceConsolidationInvalid),
    #[error("consolidation requires the actual WAL sequence number")]
    MissingLsn,
    #[error("the consolidated memory's subject differs from its sources'")]
    SubjectMismatch,
    #[error("the consolidated memory's occurrence time differs from the latest source time")]
    SourceTimeMismatch,
    #[error("the consolidation write omitted its memory row")]
    MissingSummaryRow,
    #[error("a consolidation source carries an unreadable kind or tier")]
    SourceRow,
    #[error("consolidated memory write: {0}")]
    Memory(#[from] MetadataSinkError),
    #[error("consolidation queue: {0}")]
    Queue(#[from] SpaceLinkError),
    #[error("edge operation: {0}")]
    Edge(#[from] EdgeOpError),
    #[error("scoped edge operation: {0}")]
    ScopedEdge(#[from] ScopedEdgeError),
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb commit: {0}")]
    Commit(#[from] redb::CommitError),
}

impl From<SpaceConsolidationError> for MetadataSinkError {
    fn from(error: SpaceConsolidationError) -> Self {
        match error {
            SpaceConsolidationError::Memory(error) => error,
            SpaceConsolidationError::Table(_)
            | SpaceConsolidationError::Storage(_)
            | SpaceConsolidationError::Commit(_)
            | SpaceConsolidationError::ScopedEdge(
                ScopedEdgeError::Edge(EdgeOpError::Table(_) | EdgeOpError::Storage(_))
                | ScopedEdgeError::Counts(MemoryCountError::Table(_) | MemoryCountError::Storage(_)),
            )
            | SpaceConsolidationError::Queue(
                SpaceLinkError::Table(_) | SpaceLinkError::Storage(_) | SpaceLinkError::Commit(_),
            ) => Self::Transient(error.to_string()),
            _ => Self::Corruption(error.to_string()),
        }
    }
}

/// What a step does besides settling its memories.
#[derive(Clone, Debug, PartialEq)]
pub enum ConsolidationStep {
    /// Settles its memories; writes no memory.
    Settle,
    /// Writes `memory`, a `Consolidated` memory carrying no inline edges, and
    /// one `DerivedFrom` edge from it to each source, while every source is
    /// fresh. Without a memory the step writes none.
    Consolidate {
        sources: Vec<MemoryId>,
        memory: Option<Box<SpaceEncodePayload>>,
    },
}

/// One consolidation step of one generation. Its memories belong to its
/// namespace and are strictly ascending; a source is never also settled.
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceConsolidation {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
    at_unix_nanos: u64,
    settled: Vec<MemoryId>,
    step: ConsolidationStep,
}

impl SpaceConsolidation {
    /// A settle-only step for `settled`, in any order; repeats collapse.
    pub fn settle(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        request_id: RequestId,
        at_unix_nanos: u64,
        settled: Vec<MemoryId>,
    ) -> Result<Self, SpaceConsolidationInvalid> {
        Self::new(
            identity,
            namespace,
            request_id,
            at_unix_nanos,
            canonical(settled, &[]),
            ConsolidationStep::Settle,
        )
    }

    /// A consolidating step for `sources` that also settles `settled`, both
    /// in any order; repeats collapse and a source is not also settled.
    /// `memory` is the consolidated memory to write, its id from this
    /// generation's slots and its native request `request_id`.
    pub fn consolidate(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        request_id: RequestId,
        at_unix_nanos: u64,
        sources: Vec<MemoryId>,
        settled: Vec<MemoryId>,
        memory: Option<SpaceEncodePayload>,
    ) -> Result<Self, SpaceConsolidationInvalid> {
        let sources = canonical(sources, &[]);
        let settled = canonical(settled, &sources);
        Self::new(
            identity,
            namespace,
            request_id,
            at_unix_nanos,
            settled,
            ConsolidationStep::Consolidate {
                sources,
                memory: memory.map(Box::new),
            },
        )
    }

    fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        request_id: RequestId,
        at_unix_nanos: u64,
        settled: Vec<MemoryId>,
        step: ConsolidationStep,
    ) -> Result<Self, SpaceConsolidationInvalid> {
        use SpaceConsolidationInvalid as Invalid;
        if namespace.is_system() {
            return Err(Invalid::SystemNamespace);
        }
        if at_unix_nanos == 0 {
            return Err(Invalid::ZeroTime);
        }
        if request_id.0.is_nil() {
            return Err(Invalid::NilRequest);
        }
        if settled.len() > MAX_CONSOLIDATION_SETTLED {
            return Err(Invalid::TooManySettled { len: settled.len() });
        }
        require_ascending(namespace, &settled)?;
        match &step {
            ConsolidationStep::Settle if settled.is_empty() => return Err(Invalid::NothingSettled),
            ConsolidationStep::Settle => {}
            ConsolidationStep::Consolidate { sources, memory } => {
                if !(MIN_CONSOLIDATION_SOURCES..=MAX_CONSOLIDATION_SOURCES).contains(&sources.len())
                {
                    return Err(Invalid::SourceCount { len: sources.len() });
                }
                require_ascending(namespace, sources)?;
                if sources.iter().any(|source| settled.contains(source)) {
                    return Err(Invalid::SourceSettled);
                }
                if let Some(memory) = memory {
                    require_memory(identity, namespace, request_id, sources, &settled, memory)?;
                }
            }
        }
        Ok(Self {
            identity,
            namespace,
            request_id,
            at_unix_nanos,
            settled,
            step,
        })
    }

    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }

    pub fn request_id(&self) -> RequestId {
        self.request_id
    }

    /// The time the step was staged at.
    pub fn at_unix_nanos(&self) -> u64 {
        self.at_unix_nanos
    }

    pub fn step(&self) -> &ConsolidationStep {
        &self.step
    }

    /// The memories the step settles besides its sources.
    pub fn settled(&self) -> &[MemoryId] {
        &self.settled
    }

    /// The step's sources; none for a settle-only step.
    pub fn sources(&self) -> &[MemoryId] {
        match &self.step {
            ConsolidationStep::Settle => &[],
            ConsolidationStep::Consolidate { sources, .. } => sources,
        }
    }

    /// The consolidated memory the step writes when its sources are fresh.
    pub fn memory(&self) -> Option<&SpaceEncodePayload> {
        match &self.step {
            ConsolidationStep::Consolidate {
                memory: Some(memory),
                ..
            } => Some(memory),
            _ => None,
        }
    }

    /// The step as its WAL record.
    pub fn to_record(&self) -> Result<SpaceConsolidationPayload, SpaceConsolidationInvalid> {
        Ok(SpaceConsolidationPayload::new(
            self.identity,
            self.namespace,
            self.request_id,
            self.at_unix_nanos,
            self.encode_body(),
        )?)
    }

    /// The step a WAL record carries.
    pub fn from_record(
        record: &SpaceConsolidationPayload,
    ) -> Result<Self, SpaceConsolidationInvalid> {
        use SpaceConsolidationInvalid as Invalid;
        let mut body = Body(record.body());
        let schema = body.u8()?;
        if schema != BODY_SCHEMA {
            return Err(Invalid::Schema(schema));
        }
        let tag = body.u8()?;
        let settled_len = usize::from(body.u16()?);
        let settled = body.memories(settled_len)?;
        let step = match tag {
            STEP_SETTLE => ConsolidationStep::Settle,
            STEP_CONSOLIDATE => {
                let sources_len = usize::from(body.u8()?);
                let sources = body.memories(sources_len)?;
                let memory = match body.u8()? {
                    0 => None,
                    1 => {
                        let len = body.u32()? as usize;
                        Some(Box::new(SpaceEncodePayload::decode(body.take(len)?)?))
                    }
                    other => return Err(Invalid::Step(other)),
                };
                ConsolidationStep::Consolidate { sources, memory }
            }
            other => return Err(Invalid::Step(other)),
        };
        if !body.0.is_empty() {
            return Err(Invalid::TrailingBytes);
        }
        Self::new(
            record.identity(),
            record.local_namespace(),
            record.request_id(),
            record.at_unix_nanos(),
            settled,
            step,
        )
    }

    fn encode_body(&self) -> Vec<u8> {
        let mut out = vec![BODY_SCHEMA];
        out.push(match self.step {
            ConsolidationStep::Settle => STEP_SETTLE,
            ConsolidationStep::Consolidate { .. } => STEP_CONSOLIDATE,
        });
        // The constructor bounds the settled list to MAX_CONSOLIDATION_SETTLED.
        out.extend_from_slice(&(self.settled.len() as u16).to_le_bytes());
        for memory in &self.settled {
            out.extend_from_slice(&memory.to_be_bytes());
        }
        if let ConsolidationStep::Consolidate { sources, memory } = &self.step {
            // The constructor bounds the sources to MAX_CONSOLIDATION_SOURCES.
            out.push(sources.len() as u8);
            for source in sources {
                out.extend_from_slice(&source.to_be_bytes());
            }
            match memory {
                None => out.push(0),
                Some(memory) => {
                    let bytes = memory.encode_to_bytes();
                    out.push(1);
                    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                    out.extend_from_slice(&bytes);
                }
            }
        }
        out
    }

    fn scope(&self) -> RowScope {
        RowScope::new(self.namespace, self.identity.space())
    }
}

/// Writes one `DerivedFrom` edge from `memory` to each source, stamped as the
/// consolidation worker's at the step's time.
fn link_sources(
    txn: &WriteTransaction,
    step: &SpaceConsolidation,
    memory: MemoryId,
    sources: &[MemoryId],
    history: &mut HashMap<MemoryId, Vec<HistoryEvent>>,
) -> Result<(), SpaceConsolidationError> {
    let writer = ScopedEdgeWriter::new(txn, step.scope(), step.identity())?;
    let data = EdgeData::new(
        1.0,
        edge_origin::AUTO_DERIVED,
        derived_by::CONSOLIDATION_WORKER,
        step.at_unix_nanos(),
    );
    for source in sources {
        let from = NodeRef::Memory(memory);
        let to = NodeRef::Memory(*source);
        let kind = EdgeKindRef::Builtin(EdgeKind::DerivedFrom);
        collect_link_history(txn, from, to, kind, false, history)?;
        writer.link(from, kind, to, zero_disambiguator(), &data)?;
    }
    Ok(())
}

fn canonical(mut memories: Vec<MemoryId>, excluded: &[MemoryId]) -> Vec<MemoryId> {
    memories.sort_unstable();
    memories.dedup();
    memories.retain(|memory| !excluded.contains(memory));
    memories
}

fn require_ascending(
    namespace: NamespaceId,
    memories: &[MemoryId],
) -> Result<(), SpaceConsolidationInvalid> {
    if memories
        .iter()
        .any(|memory| memory.raw() == 0 || memory.namespace() != namespace)
    {
        return Err(SpaceConsolidationInvalid::ForeignMemory);
    }
    if memories.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(SpaceConsolidationInvalid::Unordered);
    }
    Ok(())
}

fn require_memory(
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
    sources: &[MemoryId],
    settled: &[MemoryId],
    memory: &SpaceEncodePayload,
) -> Result<(), SpaceConsolidationInvalid> {
    let body = memory
        .body_for(identity, namespace)
        .map_err(|_| SpaceConsolidationInvalid::Memory)?;
    let id = body.memory_id;
    if memory.native_request_id() != request_id
        || body.kind != MemoryKind::Consolidated
        || sources.contains(&id)
        || settled.contains(&id)
        || !body.edges.is_empty()
        || !body.response_payload.is_empty()
    {
        return Err(SpaceConsolidationInvalid::Memory);
    }
    Ok(())
}

struct Body<'a>(&'a [u8]);

impl<'a> Body<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], SpaceConsolidationInvalid> {
        if self.0.len() < n {
            return Err(SpaceConsolidationInvalid::Truncated);
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }

    fn u8(&mut self) -> Result<u8, SpaceConsolidationInvalid> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, SpaceConsolidationInvalid> {
        let mut bytes = [0; 2];
        bytes.copy_from_slice(self.take(2)?);
        Ok(u16::from_le_bytes(bytes))
    }

    fn u32(&mut self) -> Result<u32, SpaceConsolidationInvalid> {
        let mut bytes = [0; 4];
        bytes.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(bytes))
    }

    fn memories(&mut self, count: usize) -> Result<Vec<MemoryId>, SpaceConsolidationInvalid> {
        let mut out = Vec::with_capacity(count.min(MAX_CONSOLIDATION_SETTLED));
        for _ in 0..count {
            let mut bytes = [0; 16];
            bytes.copy_from_slice(self.take(16)?);
            out.push(MemoryId::from_be_bytes(bytes));
        }
        Ok(out)
    }
}

/// The state of a step's sources in a generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsolidationSources {
    /// Every source is an active, unconsolidated `Episodic` memory of the
    /// space, all of one subject; `tier` is the least tier among them.
    Fresh {
        subject: Option<SubjectId>,
        tier: TrustTier,
        time_span: Option<SourceTimeSpan>,
    },
    /// Every source is derived into this active `Consolidated` memory of the
    /// space, the least such memory id.
    Consolidated(MemoryId),
    /// Neither: a source is gone, not `Episodic`, consolidated elsewhere,
    /// beyond the read bounds, or of another subject.
    Stale,
}

/// The state of `sources` in the generation `txn` holds. Reads each source's
/// row and at most [`INCOMING_READ_CAP`] of its incoming `DerivedFrom` edges.
pub fn check_consolidation_sources(
    txn: &WriteTransaction,
    scope: RowScope,
    sources: &[MemoryId],
) -> Result<ConsolidationSources, SpaceConsolidationError> {
    let memories = txn.open_table(MEMORIES_TABLE)?;
    let reverse = txn.open_table(EDGES_REVERSE_TABLE)?;
    let mut subject = None;
    let mut tier: Option<TrustTier> = None;
    let mut time_span = None;
    let mut fresh = !sources.is_empty();
    let mut common: Option<Vec<MemoryId>> = None;
    for (at, source) in sources.iter().enumerate() {
        let canonicals = derived_into(&memories, &reverse, scope, *source)?;
        common = Some(match common {
            None => canonicals.clone().unwrap_or_default(),
            Some(mut common) => {
                common.retain(|memory| canonicals.as_ref().is_some_and(|c| c.contains(memory)));
                common
            }
        });
        let Some(row) = active_memory(&memories, scope, *source)? else {
            fresh = false;
            continue;
        };
        let kind = row.kind().map_err(|_| SpaceConsolidationError::SourceRow)?;
        let row_tier = row.tier().map_err(|_| SpaceConsolidationError::SourceRow)?;
        if kind != MemoryKind::Episodic || canonicals.as_ref().is_none_or(|c| !c.is_empty()) {
            fresh = false;
        }
        if at == 0 {
            subject = row.subject();
        } else if row.subject() != subject {
            fresh = false;
        }
        tier = Some(tier.map_or(row_tier, |tier| tier.min(row_tier)));
        if let Some(time) = row.occurred_at_unix_nanos {
            time_span = Some(SourceTimeSpan::include(time_span, time));
        }
    }
    if let Some(canonical) = common.and_then(|common| common.into_iter().min()) {
        return Ok(ConsolidationSources::Consolidated(canonical));
    }
    match (fresh, tier) {
        (true, Some(tier)) => Ok(ConsolidationSources::Fresh {
            subject,
            tier,
            time_span,
        }),
        _ => Ok(ConsolidationSources::Stale),
    }
}

/// The active `Consolidated` memories of `scope` that derive from `source`,
/// or `None` when it has more incoming `DerivedFrom` edges than one read
/// visits.
fn derived_into(
    memories: &impl ReadableTable<[u8; 16], MemoryMetadata>,
    reverse: &impl ReadableTable<&'static [u8], EdgeData>,
    scope: RowScope,
    source: MemoryId,
) -> Result<Option<Vec<MemoryId>>, SpaceConsolidationError> {
    let anchor = NodeRef::Memory(source);
    let (lo, hi) = range_bounds(anchor, Some(EdgeKindRef::Builtin(EdgeKind::DerivedFrom)));
    let mut out = Vec::new();
    for (seen, entry) in reverse.range(lo.as_slice()..=hi.as_slice())?.enumerate() {
        if seen == INCOMING_READ_CAP {
            return Ok(None);
        }
        let (key, _) = entry?;
        let key = EdgeKey::decode(key.value()).map_err(EdgeOpError::from)?;
        let (true, NodeRef::Memory(canonical)) = (key.from == anchor, key.to) else {
            continue;
        };
        let consolidated = active_memory(memories, scope, canonical)
            .map_err(SpaceConsolidationError::Queue)?
            .is_some_and(|row| row.kind() == Ok(MemoryKind::Consolidated));
        if consolidated {
            out.push(canonical);
        }
    }
    Ok(Some(out))
}

/// Whether the step's memory was written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryWrite {
    Written,
    /// Left out because its subject's key in the generation is erased; the
    /// erasure that destroyed it sweeps the subject's rows.
    LeftOut,
}

/// What one step did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceConsolidationOutcome {
    /// The consolidated memory derived from the step's sources, written by
    /// this step or by an earlier one.
    Consolidated(MemoryId),
    /// A source was gone or already consolidated elsewhere, or the step
    /// carried no memory to write; no memory was written.
    Stale,
    /// A settle-only step.
    Settled,
}

/// A step's commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsolidationCommitted {
    /// The step applied at this commit; `dequeued` memories left the queue.
    Applied {
        outcome: SpaceConsolidationOutcome,
        dequeued: usize,
    },
    /// A step at this LSN or later already applied; nothing was written.
    AlreadyApplied,
}

/// Applies `step` at `lsn` in `txn` and commits it: decides its outcome on
/// the generation as `txn` holds it, writes its memory through
/// `write_memory` when its sources are fresh, removes its sources and
/// settled memories from the queue, and records `lsn` as the last applied
/// step. A step at or below the last applied LSN commits nothing.
pub fn commit_space_consolidation(
    txn: StatementWriteTransaction,
    step: &SpaceConsolidation,
    lsn: Lsn,
    write_memory: impl FnOnce(
        &WriteTransaction,
        &SpaceEncodePayload,
    ) -> Result<MemoryWrite, SpaceConsolidationError>,
) -> Result<ConsolidationCommitted, SpaceConsolidationError> {
    if lsn.raw() == 0 {
        return Err(SpaceConsolidationError::MissingLsn);
    }
    if consolidation_applied_in(&txn)?.is_some_and(|applied| applied.raw() >= lsn.raw()) {
        return Ok(ConsolidationCommitted::AlreadyApplied);
    }
    let outcome = match step.step() {
        ConsolidationStep::Settle => SpaceConsolidationOutcome::Settled,
        ConsolidationStep::Consolidate { sources, memory } => {
            match (
                check_consolidation_sources(&txn, step.scope(), sources)?,
                memory,
            ) {
                (ConsolidationSources::Consolidated(canonical), _) => {
                    SpaceConsolidationOutcome::Consolidated(canonical)
                }
                (
                    ConsolidationSources::Fresh {
                        subject, time_span, ..
                    },
                    Some(memory),
                ) => {
                    let body = memory
                        .body_for(step.identity(), step.namespace())
                        .map_err(SpaceConsolidationInvalid::from)?;
                    if body.subject.map(SubjectId::from_bytes) != subject {
                        return Err(SpaceConsolidationError::SubjectMismatch);
                    }
                    if body.occurred_at_unix_nanos != time_span.map(SourceTimeSpan::latest) {
                        return Err(SpaceConsolidationError::SourceTimeMismatch);
                    }
                    match write_memory(&txn, memory)? {
                        MemoryWrite::Written => {
                            if let Some(span) = time_span {
                                let mut rows = txn.open_table(MEMORIES_TABLE)?;
                                let key = body.memory_id.to_be_bytes();
                                let row = rows
                                    .get(&key)?
                                    .ok_or(SpaceConsolidationError::MissingSummaryRow)?
                                    .value();
                                rows.insert(&key, row.with_source_time_span(span))?;
                            }
                            let mut history = HashMap::from([(
                                body.memory_id,
                                vec![HistoryEvent {
                                    change: HistoryChange::Stored,
                                    by_memory: None,
                                    actor: None,
                                }],
                            )]);
                            link_sources(&txn, step, body.memory_id, sources, &mut history)?;
                            for (memory, events) in history {
                                append_history(
                                    &txn,
                                    memory,
                                    step.at_unix_nanos(),
                                    lsn.raw(),
                                    &events,
                                    txn.history_retention(),
                                )
                                .map_err(history_replay_error)?;
                            }
                            SpaceConsolidationOutcome::Consolidated(body.memory_id)
                        }
                        MemoryWrite::LeftOut => SpaceConsolidationOutcome::Stale,
                    }
                }
                _ => SpaceConsolidationOutcome::Stale,
            }
        }
    };
    let mut leaving = step.sources().to_vec();
    leaving.extend_from_slice(step.settled());
    let dequeued = consolidation_queue_remove(&txn, &leaving)?;
    txn.open_table(APPLIED)?.insert((), lsn.raw())?;
    advance_next_lsn(&txn, lsn)?;
    txn.commit()?;
    Ok(ConsolidationCommitted::Applied { outcome, dequeued })
}

/// The LSN of the last consolidation step the generation applied.
pub fn consolidation_applied_through(
    txn: &ReadTransaction,
) -> Result<Option<Lsn>, SpaceConsolidationError> {
    let table = match txn.open_table(APPLIED) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let applied = table.get(())?.map(|lsn| Lsn(lsn.value()));
    Ok(applied)
}

fn consolidation_applied_in(
    txn: &WriteTransaction,
) -> Result<Option<Lsn>, SpaceConsolidationError> {
    Ok(txn
        .open_table(APPLIED)?
        .get(())?
        .map(|lsn| Lsn(lsn.value())))
}

#[cfg(target_os = "linux")]
impl crate::PublishedSpaceRecords {
    /// Commits a synced consolidation step in this generation once it is
    /// proven to still own `active`. The step's memory is written under
    /// `keys`, its text filed under `lexical`; `keys` is `None` only when the
    /// memory's subject is erased from the generation, and the memory is then
    /// left out while its sources still leave the queue.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_space_consolidation(
        &self,
        db: &crate::MetadataDb,
        namespace: NamespaceId,
        active: crate::SpacePlacement,
        lsn: Lsn,
        step: &SpaceConsolidation,
        keys: Option<&dyn crate::tables::entity_mention::SubjectDataKeys>,
        lexical: Option<&crate::LexicalIndexing<'_>>,
    ) -> Result<ConsolidationCommitted, MetadataSinkError> {
        if step.identity() != self.identity() || step.namespace() != namespace {
            return Err(MetadataSinkError::ScopeMismatch(
                "consolidation belongs to another exact generation or namespace".into(),
            ));
        }
        let txn = db
            .statement_write_txn()
            .map_err(|error| MetadataSinkError::Transient(error.to_string()))?;
        self.require_encode_owner(db, &txn, namespace, active)?;
        let committed = commit_space_consolidation(txn, step, lsn, |txn, memory| match keys {
            Some(keys) => {
                self.write_space_encode(db, txn, namespace, lsn, memory, keys, lexical)?;
                Ok(MemoryWrite::Written)
            }
            None => Ok(MemoryWrite::LeftOut),
        })?;
        Ok(committed)
    }
}

#[cfg(test)]
mod tests;
