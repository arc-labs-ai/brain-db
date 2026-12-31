//! Committed record changes to each space's lexical indexes.
//!
//! [`LexicalChange`] names every committed change that alters a space's
//! lexical documents, and [`LexicalUpdates`] is the only producer of indexer
//! work. Every write path hands its changes here after its records commit:
//!
//! - the writer, for every phase of every write it commits, through
//!   [`LexicalChange::from_phase`];
//! - the exact-space owner, for every ENCODE and transaction it commits;
//! - the statement handlers and the extractor, for the statements they commit,
//!   and for every statement an exact-space derivation commits.
//!
//! An update never fails or undoes the write it follows. A change the indexer
//! cannot take is logged at WARN with the space it belongs to, and that
//! space's index lags its rows until a rebuild reconstructs it from them.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use brain_core::nodes::SourceContext;
use brain_core::{
    EntityId, MemoryId, MemoryKind, NamespaceId, PredicateId, SessionId, SpaceId, StatementId,
    StatementObject, SubjectRef,
};
use brain_index::{LexicalGenerationIdentity, SpaceAddress};
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::tables::statement::{
    statement_evidence_key, statement_from_metadata, OpenStatementRows,
    STATEMENTS_BY_EVIDENCE_TABLE,
};
use brain_metadata::{
    memory_evidenced_statements, read_evidence_ids, MetadataDb, RowScope, SpaceDerivationError,
};
use redb::{ReadTransaction, ReadableTable};

use super::memory::{MemoryTextDispatcher, MemoryTextOp};
use super::statement::{
    CanonicalFactDocument, ScopedDerivedDocument, StatementPublicationError, StatementTextBatch,
    StatementTextDispatcher, StatementTextOp,
};
use crate::write::{Phase, Write};

/// A committed change to the lexical documents of one space.
#[derive(Debug, Clone, PartialEq)]
pub enum LexicalChange {
    /// A memory's text was written. Its document is replaced with this text
    /// followed by its attachment descriptions.
    MemoryWritten {
        id: MemoryId,
        space: SpaceId,
        text: String,
        speaker: Option<String>,
        described: Vec<String>,
        kind: MemoryKind,
        ingested_at: u64,
        session: u64,
    },
    /// A memory was forgotten. Its document is removed; a hard forget also
    /// purges the memory's text from the index files before the indexer moves on.
    MemoryForgotten {
        id: MemoryId,
        space: SpaceId,
        hard: bool,
    },
    /// A statement was written. Its document is built from the namespace's
    /// records, which name its space, subject and predicate. A statement with
    /// no resolved, named subject has no document.
    StatementWritten {
        namespace: NamespaceId,
        id: StatementId,
    },
    FactIndexed(CanonicalFactDocument),
    DerivedDocumentIndexed(ScopedDerivedDocument),
    DerivedSourceInvalidated {
        space: SpaceAddress,
        source: MemoryId,
    },
}

/// The terms a live fact can give to one memory that evidences it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MemoryFact {
    pub memory: MemoryId,
    pub fact: StatementId,
    pub predicate: PredicateId,
    pub subject: Option<EntityId>,
    pub object: Option<EntityId>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FactContribution {
    Removed(MemoryFact),
    Added(MemoryFact),
}

impl FactContribution {
    #[must_use]
    pub fn memory(self) -> MemoryId {
        match self {
            Self::Removed(fact) | Self::Added(fact) => fact.memory,
        }
    }
}

fn memory_facts(
    txn: &ReadTransaction,
    scope: RowScope,
    touched: &BTreeSet<StatementId>,
) -> Result<BTreeMap<(StatementId, MemoryId), MemoryFact>, SpaceDerivationError> {
    let mut facts = BTreeMap::new();
    if touched.is_empty() {
        return Ok(facts);
    }
    let evidence = match txn.open_table(STATEMENTS_BY_EVIDENCE_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(facts),
        Err(error) => return Err(error.into()),
    };
    let rows = txn.open_statement_rows()?;
    let memories = txn.open_table(MEMORIES_TABLE)?;
    for &fact in touched {
        let Some(row) = rows.get(fact.to_bytes())?.map(|row| row.value()) else {
            continue;
        };
        if row.scope() != scope || !row.contributes_to_memory_document() {
            continue;
        }
        let Some(statement) = statement_from_metadata(&row) else {
            continue;
        };
        let subject = match statement.subject {
            SubjectRef::Entity(entity) => Some(entity),
            _ => None,
        };
        let object = match statement.object {
            StatementObject::Entity(entity) => Some(entity),
            _ => None,
        };
        for memory in read_evidence_ids(txn, scope, &statement.evidence)? {
            let active = memories.get(memory.to_be_bytes())?.is_some_and(|source| {
                let source = source.value();
                source.memory_id_bytes == memory.to_be_bytes()
                    && scope.owns(source.namespace_id, source.space_id_bytes)
                    && source.is_active()
            });
            if active
                && evidence
                    .get(statement_evidence_key(&row, memory.to_be_bytes()))?
                    .is_some()
            {
                facts.insert(
                    (fact, memory),
                    MemoryFact {
                        memory,
                        fact,
                        predicate: statement.predicate,
                        subject,
                        object,
                    },
                );
            }
        }
    }
    Ok(facts)
}

impl LexicalChange {
    /// The change a committed writer phase makes to `space`'s lexical
    /// documents, or `None` when the phase changes none.
    ///
    /// Statement phases answer `None`: a statement's document needs the id
    /// the write assigned it, which the handler that committed the write
    /// publishes as [`LexicalChange::StatementWritten`].
    #[must_use]
    pub fn from_phase(namespace: NamespaceId, space: SpaceId, phase: &Phase) -> Option<Self> {
        match phase {
            Phase::UpsertMemory {
                id,
                text,
                source_context,
                kind,
                session_id,
                ingested_at,
                ..
            } if id.namespace() == namespace => Some(Self::memory_written(
                *id,
                space,
                text.clone(),
                source_context.as_ref(),
                *kind,
                *ingested_at,
                *session_id,
            )),
            _ => None,
        }
    }

    /// The changes every phase of a committed write makes, in phase order.
    #[must_use]
    pub fn of_write(write: &Write) -> Vec<Self> {
        write
            .phases
            .iter()
            .filter_map(|phase| Self::from_phase(write.namespace, write.space_id, phase))
            .collect()
    }

    /// A newly written memory's document: its text, its source's creator as
    /// the speaker and its source's attachment descriptions.
    #[must_use]
    pub fn memory_written(
        id: MemoryId,
        space: SpaceId,
        text: String,
        source: Option<&SourceContext>,
        kind: MemoryKind,
        ingested_at: u64,
        session: SessionId,
    ) -> Self {
        let speaker = source
            .and_then(SourceContext::creator)
            .map(|speaker| speaker.name().to_owned());
        let described = source
            .map(|source| source.described_attachments().map(str::to_owned).collect())
            .unwrap_or_default();
        Self::MemoryWritten {
            id,
            space,
            text,
            speaker,
            described,
            kind,
            ingested_at,
            session: session.raw(),
        }
    }

    /// Remove a forgotten memory's document, purging its indexed text on hard forget.
    #[must_use]
    pub fn memory_forgotten(id: MemoryId, space: SpaceId, hard: bool) -> Self {
        Self::MemoryForgotten { id, space, hard }
    }

    /// The signed changes to the facts each memory evidences, from the
    /// snapshots on either side of one commit. A withdrawn, voided or
    /// superseded fact supplies no words to any memory. Its replacement
    /// supplies words to the memories it cites, and a fact revived by a void
    /// supplies words to its own cited memories again. Unchanged evidence
    /// supplies the same contribution, including on an exact repeat.
    pub fn fact_contributions(
        before: &ReadTransaction,
        after: &ReadTransaction,
        scope: RowScope,
        touched: Vec<StatementId>,
        lifecycle: impl IntoIterator<Item = MemoryId>,
    ) -> Result<Vec<FactContribution>, SpaceDerivationError> {
        let mut touched: BTreeSet<_> = touched.into_iter().collect();
        for id in lifecycle {
            for txn in [before, after] {
                touched.extend(
                    memory_evidenced_statements(txn, scope, id)
                        .map_err(SpaceDerivationError::Settlement)?,
                );
            }
        }
        let before = memory_facts(before, scope, &touched)?;
        let after = memory_facts(after, scope, &touched)?;
        Ok(before
            .iter()
            .filter(|(key, fact)| after.get(key) != Some(*fact))
            .map(|(_, fact)| FactContribution::Removed(*fact))
            .chain(
                after
                    .iter()
                    .filter(|(key, fact)| before.get(key) != Some(*fact))
                    .map(|(_, fact)| FactContribution::Added(*fact)),
            )
            .collect())
    }

    /// Whether the change alters an exact space's statement documents: a
    /// forgotten or restored source, or a fact or derived document
    /// a claim, an edit or a graph write wrote. The write that made it left
    /// the change pending in the space's records.
    #[must_use]
    pub fn changes_statements(&self) -> bool {
        matches!(
            self,
            Self::MemoryForgotten { .. }
                | Self::DerivedSourceInvalidated { .. }
                | Self::FactIndexed(_)
                | Self::DerivedDocumentIndexed(_)
        )
    }

    /// The space whose index the change lands in, when the change names it.
    /// A written statement's space is read from its row.
    fn space(&self) -> Option<SpaceId> {
        match self {
            Self::MemoryWritten { space, .. } | Self::MemoryForgotten { space, .. } => Some(*space),
            Self::FactIndexed(document) => Some(document.address().space()),
            Self::DerivedDocumentIndexed(document) => Some(document.address().space()),
            Self::DerivedSourceInvalidated { space, .. } => Some(space.space()),
            Self::StatementWritten { .. } => None,
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            Self::MemoryWritten { .. } => "memory_written",
            Self::MemoryForgotten { .. } => "memory_forgotten",
            Self::StatementWritten { .. } => "statement_written",
            Self::FactIndexed(_) => "fact_indexed",
            Self::DerivedDocumentIndexed(_) => "derived_document_indexed",
            Self::DerivedSourceInvalidated { .. } => "derived_source_invalidated",
        }
    }
}

/// Why a committed change did not reach its space's index.
#[derive(Debug, thiserror::Error)]
enum Unapplied {
    #[error("the {0} indexer has stopped")]
    IndexerClosed(&'static str),
    #[error("the namespace's records are needed to build the document and none were supplied")]
    NoRecords,
    #[error("the document could not be read from the namespace's records: {0}")]
    Records(String),
}

/// The shard's two lexical indexers, as the write paths see them. A scope
/// with no indexer takes no updates.
#[derive(Clone, Default)]
pub struct LexicalUpdates {
    memory: Option<Arc<MemoryTextDispatcher>>,
    statements: Option<Arc<StatementTextDispatcher>>,
}

impl LexicalUpdates {
    #[must_use]
    pub fn new(
        memory: Option<Arc<MemoryTextDispatcher>>,
        statements: Option<Arc<StatementTextDispatcher>>,
    ) -> Self {
        Self { memory, statements }
    }

    /// Whether memory documents are indexed.
    #[must_use]
    pub fn indexes_memories(&self) -> bool {
        self.memory.is_some()
    }

    /// Whether statement documents are indexed.
    #[must_use]
    pub fn indexes_statements(&self) -> bool {
        self.statements.is_some()
    }

    /// Hand one committed change to its scope's indexer. Awaits while the
    /// indexer's queue is full. `records` is the store of the change's
    /// namespace; changes whose document is read from the records need it.
    #[cfg(test)]
    pub async fn publish(&self, change: LexicalChange, records: Option<&MetadataDb>) {
        self.publish_change(change, records, None).await;
    }

    async fn publish_change(
        &self,
        change: LexicalChange,
        records: Option<&MetadataDb>,
        identity: Option<LexicalGenerationIdentity>,
    ) {
        let space = change.space();
        let kind = change.kind();
        let namespace = match &change {
            LexicalChange::MemoryWritten { id, .. } | LexicalChange::MemoryForgotten { id, .. } => {
                id.namespace()
            }
            LexicalChange::StatementWritten { namespace, .. } => *namespace,
            LexicalChange::FactIndexed(document) => document.address().namespace(),
            LexicalChange::DerivedDocumentIndexed(document) => document.address().namespace(),
            LexicalChange::DerivedSourceInvalidated { space, .. } => space.namespace(),
        };
        if let Err(error) = self.apply(change, records, identity).await {
            tracing::warn!(
                target: "brain_ops::text_indexer",
                namespace = namespace.raw(),
                space = space.map(|space| space.0.to_string()).unwrap_or_default(),
                change = kind,
                %error,
                "committed change not applied to the space's lexical index; a rebuild restores it",
            );
        }
    }

    /// The statement indexer's recovery signal, when statements are indexed.
    pub fn statement_ready(&self) -> Option<&super::StatementIndexerReady> {
        self.statements
            .as_deref()
            .map(super::StatementTextDispatcher::ready)
    }

    pub fn memory_enabled(&self) -> bool {
        self.memory.is_some()
    }

    pub async fn publish_memory_batch(
        &self,
        batch: super::memory::MemoryLexicalBatch,
    ) -> Result<(), super::IndexerClosed> {
        self.memory_op(MemoryTextOp::ApplyBatch(batch))
            .await
            .map_err(|_| super::IndexerClosed)
    }

    /// Publish the applied statement documents and wait until a reader can reload them.
    pub async fn publish_tracked_statements(
        &self,
        namespace: NamespaceId,
        space: SpaceId,
        identity: LexicalGenerationIdentity,
        documents: StatementTextBatch,
    ) -> Result<(), StatementPublicationError> {
        let dispatcher = self
            .statements
            .as_ref()
            .ok_or(StatementPublicationError::Unavailable)?;
        dispatcher
            .publish_tracked_documents(SpaceAddress::new(namespace, space), identity, documents)
            .await
    }

    /// Enqueue the applied statement documents as one tracked publication;
    /// its answer resolves once a reader can reload them.
    pub async fn dispatch_tracked_statements(
        &self,
        namespace: NamespaceId,
        space: SpaceId,
        identity: LexicalGenerationIdentity,
        documents: StatementTextBatch,
    ) -> Result<super::statement::TrackedPublication, StatementPublicationError> {
        let dispatcher = self
            .statements
            .as_ref()
            .ok_or(StatementPublicationError::Unavailable)?;
        dispatcher
            .dispatch_tracked_documents(SpaceAddress::new(namespace, space), identity, documents)
            .await
    }

    /// Read the physical owner alongside the write whose projections will be queued.
    pub fn generation_owner(
        txn: &brain_metadata::StatementWriteTransaction,
        space: SpaceId,
    ) -> Option<LexicalGenerationIdentity> {
        use redb::TableHandle;
        // A store with no owner table has no generation owner, and the probe
        // must not create one: an empty owner table marks the store as a
        // space's records with a missing owner record.
        let table = brain_metadata::db::SPACE_RECORDS_OWNER_TABLE;
        if !txn
            .list_tables()
            .ok()?
            .any(|owned| owned.name() == table.name())
        {
            return None;
        }
        let owners = txn.open_table(table).ok()?;
        let owner = owners.get("generation").ok()??;
        let ([namespace, stored_space, generation, _binding], []) = owner.value().as_chunks::<16>()
        else {
            return None;
        };
        if stored_space != space.0.as_bytes() {
            return None;
        }
        LexicalGenerationIdentity::new(*namespace, *stored_space, *generation).ok()
    }

    pub async fn publish_generation(
        &self,
        identity: LexicalGenerationIdentity,
        changes: impl IntoIterator<Item = LexicalChange>,
        records: Option<&MetadataDb>,
    ) {
        for change in changes {
            self.publish_change(change, records, Some(identity)).await;
        }
    }

    async fn apply(
        &self,
        change: LexicalChange,
        records: Option<&MetadataDb>,
        identity: Option<LexicalGenerationIdentity>,
    ) -> Result<(), Unapplied> {
        let memory_op = |op: MemoryTextOp| {
            self.memory_op(match identity {
                Some(identity) => op.for_generation(identity),
                None => op,
            })
        };
        let statement_op = |op: StatementTextOp| {
            self.statement_op(match identity {
                Some(identity) => op.for_generation(identity),
                None => op,
            })
        };
        match change {
            LexicalChange::MemoryWritten {
                id,
                space,
                text,
                speaker,
                described,
                kind,
                ingested_at,
                session,
            } => {
                memory_op(MemoryTextOp::Upsert {
                    id,
                    text,
                    speaker,
                    described,
                    space,
                    kind,
                    ingested_at,
                    session,
                })
                .await
            }
            LexicalChange::MemoryForgotten { id, space, hard } => {
                let memory = memory_op(MemoryTextOp::Forget { id, space, hard }).await;
                let derived = statement_op(StatementTextOp::DeleteDerivedSource {
                    space: SpaceAddress::new(id.namespace(), space),
                    source: id,
                })
                .await;
                memory.and(derived)
            }
            LexicalChange::StatementWritten { namespace, id } => {
                if self.statements.is_none() {
                    return Ok(());
                }
                let records = records.ok_or(Unapplied::NoRecords)?;
                match super::statement::statement_document(namespace, records, id)
                    .map_err(Unapplied::Records)?
                {
                    Some(op) => statement_op(op).await,
                    None => Ok(()),
                }
            }
            LexicalChange::FactIndexed(document) => {
                statement_op(StatementTextOp::UpsertFact(document)).await
            }
            LexicalChange::DerivedDocumentIndexed(document) => {
                statement_op(StatementTextOp::UpsertDerived(document)).await
            }
            LexicalChange::DerivedSourceInvalidated { space, source } => {
                statement_op(StatementTextOp::DeleteDerivedSource { space, source }).await
            }
        }
    }

    /// Drain both indexer queues through the close barrier for a retiring placement.
    pub async fn close_space(
        &self,
        namespace: NamespaceId,
        space: SpaceId,
    ) -> Result<(), super::IndexerClosed> {
        let (memory_ack, memory_done) = flume::bounded(1);
        let (statement_ack, statement_done) = flume::bounded(1);
        let memory = self
            .memory_op(MemoryTextOp::CloseSpace {
                namespace,
                space,
                ack: memory_ack,
            })
            .await;
        let statements = self
            .statement_op(StatementTextOp::CloseSpace {
                namespace,
                space,
                ack: statement_ack,
            })
            .await;
        if memory.is_ok() && self.memory.is_some() {
            memory_done
                .recv_async()
                .await
                .map_err(|_| super::IndexerClosed)?;
        }
        if statements.is_ok() && self.statements.is_some() {
            statement_done
                .recv_async()
                .await
                .map_err(|_| super::IndexerClosed)?;
        }
        memory.and(statements).map_err(|_| super::IndexerClosed)
    }

    async fn memory_op(&self, op: MemoryTextOp) -> Result<(), Unapplied> {
        match &self.memory {
            Some(dispatcher) => dispatcher
                .dispatch(op)
                .await
                .map_err(|_| Unapplied::IndexerClosed("memory text")),
            None => Ok(()),
        }
    }

    async fn statement_op(&self, op: StatementTextOp) -> Result<(), Unapplied> {
        match &self.statements {
            Some(dispatcher) => dispatcher
                .dispatch(op)
                .await
                .map_err(|_| Unapplied::IndexerClosed("statement text")),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests;
