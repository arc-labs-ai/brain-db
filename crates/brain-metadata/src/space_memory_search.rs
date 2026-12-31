//! Membership filters for candidates from an admitted space snapshot.

use brain_core::{EntityId, MemoryId};
use brain_storage::SpaceIdentity;
use redb::ReadTransaction;

use crate::statement::{evidence::EntityEvidenceReader, StatementOpError};
use crate::tables::entity_mention::SubjectDataKeys;
use crate::tables::lexical_postings::{LexicalCandidateFilter, LexicalPostingsError};
use crate::{PublishedSpaceRecords, RowScope, SpaceRecordsError};

/// Normalized lexical and entity constraints common to list and recall.
pub struct MemoryCandidateQuery {
    literal: Option<(Vec<String>, String)>,
    speaker: Option<String>,
    entity: Option<EntityId>,
}

#[derive(Debug, thiserror::Error)]
pub enum MemoryCandidateQueryError {
    #[error("literal query must contain searchable text")]
    EmptyLiteral,
    #[error("speaker must contain a name within the supported length")]
    InvalidSpeaker,
    #[error("literal query exceeds the supported length")]
    LiteralTooLong,
}

impl MemoryCandidateQuery {
    /// The adapter supplies normalized terms and the exact normalized speaker
    /// form of the literal query, when supplied.
    pub fn new(
        mut literal: Option<(Vec<String>, String)>,
        speaker: Option<String>,
        entity: Option<EntityId>,
    ) -> Result<Self, MemoryCandidateQueryError> {
        if let Some((terms, name)) = &mut literal {
            terms.retain(|term| !term.is_empty());
            terms.sort_unstable();
            terms.dedup();
            if terms.is_empty() && name.is_empty() {
                return Err(MemoryCandidateQueryError::EmptyLiteral);
            }
        }
        if speaker.as_ref().is_some_and(String::is_empty) {
            return Err(MemoryCandidateQueryError::InvalidSpeaker);
        }
        Ok(Self {
            literal,
            speaker,
            entity,
        })
    }
}

#[derive(Debug, thiserror::Error)]
pub enum MemoryCandidateReadError {
    #[error("candidate scope differs from the pinned space")]
    Scope,
    #[error(transparent)]
    Records(#[from] SpaceRecordsError),
    #[error(transparent)]
    Lexical(#[from] LexicalPostingsError),
    #[error(transparent)]
    Evidence(#[from] StatementOpError),
}

/// Checks one candidate at a time against the generation's persisted indexes.
/// List and recall charge each invocation to their own candidate budget.
pub struct MemoryCandidateReader {
    lexical: LexicalCandidateFilter,
    evidence: Option<EntityEvidenceReader>,
}

impl MemoryCandidateReader {
    /// `scope` is the admitted row scope associated with `identity`.
    pub fn open(
        txn: &ReadTransaction,
        identity: SpaceIdentity,
        scope: RowScope,
        keys: Option<&dyn SubjectDataKeys>,
        query: &MemoryCandidateQuery,
    ) -> Result<Self, MemoryCandidateReadError> {
        if scope.space() != identity.space() {
            return Err(MemoryCandidateReadError::Scope);
        }
        PublishedSpaceRecords::require_snapshot_owner(txn, identity)?;
        let lexical = LexicalCandidateFilter::open(
            txn,
            scope,
            keys,
            query.literal.as_ref(),
            query.speaker.as_deref(),
        )?;
        let evidence = query
            .entity
            .map(|entity| EntityEvidenceReader::open(txn, scope, entity))
            .transpose()?;
        Ok(Self { lexical, evidence })
    }

    /// Match every active constraint against an already-scoped candidate id.
    pub fn matches(&self, memory: MemoryId) -> Result<bool, MemoryCandidateReadError> {
        if let Some(evidence) = &self.evidence {
            if !evidence.contains(memory)? {
                return Ok(false);
            }
        }
        Ok(self.lexical.matches(memory)?)
    }
}
