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
//!   and for every statement an exact-space derivation commits;
//! - HyPE, when it appends a memory's questions to its document.
//!
//! An update never fails or undoes the write it follows. A change the indexer
//! cannot take is logged at WARN with the space it belongs to, and that
//! space's index lags its rows until a rebuild reconstructs it from them.

use std::sync::Arc;

use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, StatementId};
use brain_metadata::{MetadataDb, SpaceStatementDocument};

use super::memory::{MemoryTextDispatcher, MemoryTextOp};
use super::statement::{StatementTextDispatcher, StatementTextOp};
use crate::write::phase::TombstoneMode;
use crate::write::{Phase, TombstoneTarget, Write};

/// A committed change to the lexical documents of one space.
#[derive(Debug, Clone, PartialEq)]
pub enum LexicalChange {
    /// A memory's text was written. Its document is replaced with this text
    /// followed by its HyPE questions.
    MemoryWritten {
        id: MemoryId,
        space: SpaceId,
        text: String,
        speaker: Option<String>,
        questions: Vec<String>,
        kind: MemoryKind,
        created_at_unix_ms: u64,
        session: u64,
    },
    /// A memory was forgotten. Its document is removed; a hard forget also
    /// purges the memory's text from the index files before the indexer moves on.
    MemoryForgotten {
        id: MemoryId,
        space: SpaceId,
        hard: bool,
    },
    /// A memory's indexed fields changed without a new text: it was restored,
    /// or its kind or session changed. Its document is rebuilt from the
    /// namespace's records; a memory that is no longer active has none.
    MemoryRefreshed { id: MemoryId, space: SpaceId },
    /// A statement was written. Its document is built from the namespace's
    /// records, which name its space, subject and predicate. A statement with
    /// no resolved, named subject has no document.
    StatementWritten {
        namespace: NamespaceId,
        id: StatementId,
    },
    /// An exact-space statement was committed with its document already
    /// rendered by the generation that holds it. The document replaces the
    /// statement's document in that space's index.
    StatementIndexed {
        namespace: NamespaceId,
        document: SpaceStatementDocument,
    },
    /// A statement stopped being live. Its document is removed.
    StatementRemoved {
        namespace: NamespaceId,
        space: SpaceId,
        id: StatementId,
    },
    /// A space was deleted. Both of its indexes are closed and their
    /// directories removed before the update returns.
    SpaceErased {
        namespace: NamespaceId,
        space: SpaceId,
    },
}

impl LexicalChange {
    /// The change a committed writer phase makes to `space`'s lexical
    /// documents, or `None` when the phase changes none.
    ///
    /// Statement phases answer `None`: a statement's document needs the id
    /// the write assigned it, which the handler that committed the write
    /// publishes as [`LexicalChange::StatementWritten`] or
    /// [`LexicalChange::StatementRemoved`].
    #[must_use]
    pub fn from_phase(namespace: NamespaceId, space: SpaceId, phase: &Phase) -> Option<Self> {
        match phase {
            Phase::UpsertMemory {
                id,
                text,
                speaker,
                kind,
                session_id,
                created_at_unix_nanos,
                ..
            } => Some(Self::memory_written(
                *id,
                space,
                text.clone(),
                speaker.clone(),
                *kind,
                *created_at_unix_nanos,
                *session_id,
            )),
            Phase::Tombstone {
                target: TombstoneTarget::Memory { id, mode },
                ..
            } => Some(Self::MemoryForgotten {
                id: *id,
                space,
                hard: matches!(mode, TombstoneMode::Hard),
            }),
            Phase::UpdateKind { id, .. } | Phase::UpdateSession { id, .. } => {
                Some(Self::MemoryRefreshed { id: *id, space })
            }
            Phase::SpaceDelete { .. } => Some(Self::SpaceErased { namespace, space }),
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

    /// A newly written memory's document. HyPE questions are generated after
    /// the write and published as a second [`LexicalChange::MemoryWritten`].
    #[must_use]
    pub fn memory_written(
        id: MemoryId,
        space: SpaceId,
        text: String,
        speaker: Option<String>,
        kind: MemoryKind,
        created_at_unix_nanos: u64,
        session: SessionId,
    ) -> Self {
        Self::MemoryWritten {
            id,
            space,
            text,
            speaker,
            questions: Vec::new(),
            kind,
            created_at_unix_ms: created_at_unix_nanos / 1_000_000,
            session: session.raw(),
        }
    }

    /// The space whose index the change lands in, when the change names it.
    /// A written statement's space is read from its row.
    fn space(&self) -> Option<SpaceId> {
        match self {
            Self::MemoryWritten { space, .. }
            | Self::MemoryForgotten { space, .. }
            | Self::MemoryRefreshed { space, .. }
            | Self::StatementRemoved { space, .. }
            | Self::SpaceErased { space, .. } => Some(*space),
            Self::StatementIndexed { document, .. } => Some(document.space),
            Self::StatementWritten { .. } => None,
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            Self::MemoryWritten { .. } => "memory_written",
            Self::MemoryForgotten { .. } => "memory_forgotten",
            Self::MemoryRefreshed { .. } => "memory_refreshed",
            Self::StatementWritten { .. } => "statement_written",
            Self::StatementIndexed { .. } => "statement_indexed",
            Self::StatementRemoved { .. } => "statement_removed",
            Self::SpaceErased { .. } => "space_erased",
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
    pub async fn publish(&self, change: LexicalChange, records: Option<&MetadataDb>) {
        let space = change.space();
        let kind = change.kind();
        let namespace = match &change {
            LexicalChange::MemoryWritten { id, .. }
            | LexicalChange::MemoryForgotten { id, .. }
            | LexicalChange::MemoryRefreshed { id, .. } => id.namespace(),
            LexicalChange::StatementWritten { namespace, .. }
            | LexicalChange::StatementIndexed { namespace, .. }
            | LexicalChange::StatementRemoved { namespace, .. }
            | LexicalChange::SpaceErased { namespace, .. } => *namespace,
        };
        if let Err(error) = self.apply(change, records).await {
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

    /// Publish the applied statement documents and wait until a reader can reload them.
    pub async fn publish_tracked_statements(
        &self,
        namespace: NamespaceId,
        space: SpaceId,
        documents: Vec<SpaceStatementDocument>,
    ) -> Result<(), super::statement::StatementPublicationError> {
        let dispatcher = self
            .statements
            .as_ref()
            .ok_or(super::statement::StatementPublicationError::Unavailable)?;
        dispatcher
            .publish_tracked_documents(brain_index::SpaceAddress::new(namespace, space), documents)
            .await
    }

    /// Hand every change to its indexer, in order.
    pub async fn publish_all(
        &self,
        changes: impl IntoIterator<Item = LexicalChange>,
        records: Option<&MetadataDb>,
    ) {
        for change in changes {
            self.publish(change, records).await;
        }
    }

    async fn apply(
        &self,
        change: LexicalChange,
        records: Option<&MetadataDb>,
    ) -> Result<(), Unapplied> {
        match change {
            LexicalChange::MemoryWritten {
                id,
                space,
                text,
                speaker,
                questions,
                kind,
                created_at_unix_ms,
                session,
            } => {
                self.memory_op(MemoryTextOp::Upsert {
                    id,
                    text,
                    speaker,
                    questions,
                    space,
                    kind,
                    created_at_unix_ms,
                    session,
                })
                .await
            }
            LexicalChange::MemoryForgotten { id, space, hard } => {
                self.memory_op(MemoryTextOp::Forget { id, space, hard })
                    .await
            }
            LexicalChange::MemoryRefreshed { id, space } => {
                if self.memory.is_none() {
                    return Ok(());
                }
                let records = records.ok_or(Unapplied::NoRecords)?;
                let op = super::memory::memory_document(records, id)
                    .map_err(|error| Unapplied::Records(error.to_string()))?
                    .unwrap_or(MemoryTextOp::Forget {
                        id,
                        space,
                        hard: false,
                    });
                self.memory_op(op).await
            }
            LexicalChange::StatementWritten { namespace, id } => {
                if self.statements.is_none() {
                    return Ok(());
                }
                let records = records.ok_or(Unapplied::NoRecords)?;
                match super::statement::statement_document(namespace, records, id)
                    .map_err(Unapplied::Records)?
                {
                    Some(op) => self.statement_op(op).await,
                    None => Ok(()),
                }
            }
            LexicalChange::StatementIndexed {
                namespace,
                document,
            } => {
                self.statement_op(statement_upsert(namespace, document))
                    .await
            }
            LexicalChange::StatementRemoved {
                namespace,
                space,
                id,
            } => {
                self.statement_op(StatementTextOp::Delete {
                    namespace,
                    space,
                    id,
                })
                .await
            }
            LexicalChange::SpaceErased { namespace, space } => {
                let (memory_ack, memory_done) = flume::bounded(1);
                let (statement_ack, statement_done) = flume::bounded(1);
                let memory = self
                    .memory_op(MemoryTextOp::PurgeSpace {
                        namespace,
                        space,
                        ack: memory_ack,
                    })
                    .await;
                let statements = self
                    .statement_op(StatementTextOp::PurgeSpace {
                        namespace,
                        space,
                        ack: statement_ack,
                    })
                    .await;
                if memory.is_ok() && self.memory.is_some() {
                    memory_done
                        .recv_async()
                        .await
                        .map_err(|_| Unapplied::IndexerClosed("memory text"))?;
                }
                if statements.is_ok() && self.statements.is_some() {
                    statement_done
                        .recv_async()
                        .await
                        .map_err(|_| Unapplied::IndexerClosed("statement text"))?;
                }
                memory.and(statements)
            }
        }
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

pub fn statement_upsert(
    namespace: NamespaceId,
    document: SpaceStatementDocument,
) -> StatementTextOp {
    let SpaceStatementDocument {
        space,
        id,
        subject_name,
        predicate_id,
        predicate_name,
        object_text,
        kind,
        confidence,
        extracted_at_unix_ms,
        session_id,
    } = document;
    StatementTextOp::Upsert {
        namespace,
        id,
        subject_canonical_name: subject_name,
        predicate_id,
        predicate_name,
        object_text,
        kind,
        confidence,
        extracted_at_unix_ms,
        space,
        session_id,
    }
}

#[cfg(test)]
mod tests;
