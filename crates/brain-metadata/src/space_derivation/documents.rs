use std::collections::HashMap;

use brain_core::nodes::{statement::EvidenceSpan, EventId};
use brain_core::{MemoryId, RelationId, StatementId, SubjectId};
use brain_storage::SpaceIdentity;
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};
use serde::{Deserialize, Serialize};

use super::{
    open_source_row, require_id, require_text, scoped_live_source, seal_source_row,
    DerivationCandidateKey, ExtractionCandidateDisposition, ExtractionTarget, SourceSpan,
    SpaceDerivationCorruption, SpaceDerivationError, SpaceDerivationInvalid, StoredFacts,
    MAX_DERIVED_STATEMENTS,
};
use crate::tables::{entity_mention::SubjectDataKeys, scope::RowScope};

type DocumentKey = (u32, [u8; 16], [u8; 16], [u8; 16]);
const DOCUMENTS: TableDefinition<DocumentKey, &[u8]> =
    TableDefinition::new("__space_derived_search_documents");
const DOCUMENT_PURPOSE: &str = "brain:derived-search-document";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DerivedDocumentKind {
    Occurrence,
    Relationship,
    GeneratedQuestion,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum DerivedDocumentPath {
    Occurrence { event: Option<EventId> },
    Relationship { relation: RelationId },
    GeneratedQuestion,
}

/// Searchable text and its source-local path to evidence.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DerivedSearchDocument {
    id: StatementId,
    source: MemoryId,
    span: SourceSpan,
    path: DerivedDocumentPath,
    facts: Vec<StatementId>,
    text: String,
}

impl DerivedSearchDocument {
    pub fn new(
        id: StatementId,
        evidence: EvidenceSpan,
        path: DerivedDocumentPath,
        facts: Vec<StatementId>,
        text: String,
    ) -> Result<Self, SpaceDerivationInvalid> {
        let document = Self {
            id,
            source: evidence.memory_id(),
            span: SourceSpan::from_evidence(evidence),
            path,
            facts,
            text,
        };
        document.validate()?;
        Ok(document)
    }

    pub fn from_candidate(
        candidate: DerivationCandidateKey,
        evidence: EvidenceSpan,
        path: DerivedDocumentPath,
        facts: Vec<StatementId>,
        text: String,
    ) -> Result<Self, SpaceDerivationInvalid> {
        if candidate.source() != evidence.memory_id() {
            return Err(SpaceDerivationInvalid::ForeignEvidence(
                evidence.memory_id(),
            ));
        }
        let mut hash = blake3::Hasher::new_derive_key("brain:derived-search-document-id");
        hash.update(&candidate.stable_id());
        let mut bytes = [0; 16];
        hash.finalize_xof().fill(&mut bytes);
        Self::new(StatementId::from_bytes(bytes), evidence, path, facts, text)
    }

    pub fn id(&self) -> StatementId {
        self.id
    }

    pub fn source(&self) -> MemoryId {
        self.source
    }

    pub fn span(&self) -> SourceSpan {
        self.span
    }

    pub fn kind(&self) -> DerivedDocumentKind {
        match self.path {
            DerivedDocumentPath::Occurrence { .. } => DerivedDocumentKind::Occurrence,
            DerivedDocumentPath::Relationship { .. } => DerivedDocumentKind::Relationship,
            DerivedDocumentPath::GeneratedQuestion => DerivedDocumentKind::GeneratedQuestion,
        }
    }

    pub fn path(&self) -> DerivedDocumentPath {
        self.path
    }

    pub fn facts(&self) -> &[StatementId] {
        &self.facts
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn validate(&self) -> Result<(), SpaceDerivationInvalid> {
        require_id(self.id.to_bytes())?;
        if self.source.raw() == 0 || self.span.start >= self.span.end {
            return Err(SpaceDerivationInvalid::SourceSpan);
        }
        require_text(&self.text)?;
        if self.kind() == DerivedDocumentKind::GeneratedQuestion
            && (self.text.len() <= 1 || self.text.len() > 256 || !self.text.ends_with('?'))
        {
            return Err(SpaceDerivationInvalid::Question);
        }
        match self.path {
            DerivedDocumentPath::Occurrence { event: Some(id) } => require_id(id.to_bytes())?,
            DerivedDocumentPath::Relationship { relation } => require_id(relation.to_bytes())?,
            _ => {}
        }
        if self.facts.len() > MAX_DERIVED_STATEMENTS {
            return Err(SpaceDerivationInvalid::TooMany {
                what: "document path facts",
                limit: MAX_DERIVED_STATEMENTS,
            });
        }
        for fact in &self.facts {
            require_id(fact.to_bytes())?;
        }
        Ok(())
    }
}

pub fn resolve_document_path(
    document: &DerivedSearchDocument,
    facts: &StoredFacts,
    dispositions: &HashMap<ExtractionTarget, ExtractionCandidateDisposition>,
) -> Option<DerivedSearchDocument> {
    let path = match document.path() {
        DerivedDocumentPath::Occurrence { event: Some(event) } => {
            let ExtractionCandidateDisposition::Applied(ExtractionTarget::Event(event)) =
                *dispositions.get(&ExtractionTarget::Event(event))?
            else {
                return None;
            };
            DerivedDocumentPath::Occurrence { event: Some(event) }
        }
        DerivedDocumentPath::Relationship { relation } => {
            let ExtractionCandidateDisposition::Applied(ExtractionTarget::Relation(relation)) =
                *dispositions.get(&ExtractionTarget::Relation(relation))?
            else {
                return None;
            };
            DerivedDocumentPath::Relationship { relation }
        }
        path => path,
    };
    let mut facts = document
        .facts()
        .iter()
        .map(|id| facts.get(id).map(|(stored, _, _)| *stored))
        .collect::<Option<Vec<_>>>()?;
    facts.sort_unstable();
    facts.dedup();
    let mut document = document.clone();
    document.path = path;
    document.facts = facts;
    Some(document)
}

fn key(scope: RowScope, source: MemoryId, id: [u8; 16]) -> DocumentKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        source.to_be_bytes(),
        id,
    )
}

pub fn publish_document(
    txn: &WriteTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    document: &DerivedSearchDocument,
    subject: Option<SubjectId>,
    keys: &dyn SubjectDataKeys,
) -> Result<(), SpaceDerivationError> {
    let id = document.id().to_bytes();
    let sealed = seal_source_row(
        identity,
        document.source(),
        &id,
        DOCUMENT_PURPOSE,
        subject,
        keys,
        document,
    )?;
    let mut table = txn.open_table(DOCUMENTS)?;
    let key = key(scope, document.source(), id);
    if table.get(key)?.is_some() {
        return Err(SpaceDerivationCorruption::IdTaken.into());
    }
    table.insert(key, sealed.as_slice())?;
    Ok(())
}

/// Loads a document in an authorized source's pinned records view.
pub fn read_derived_search_document(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    source: MemoryId,
    id: StatementId,
    subject: Option<SubjectId>,
    keys: &dyn SubjectDataKeys,
) -> Result<Option<DerivedSearchDocument>, SpaceDerivationError> {
    if identity.space() != scope.space() || !scoped_live_source(txn, scope, source, subject)? {
        return Ok(None);
    }
    let table = match txn.open_table(DOCUMENTS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let raw_id = id.to_bytes();
    let Some(row) = table.get(key(scope, source, raw_id))? else {
        return Ok(None);
    };
    let document: DerivedSearchDocument = open_source_row(
        identity,
        source,
        &raw_id,
        DOCUMENT_PURPOSE,
        subject,
        keys,
        row.value(),
    )?;
    if document.source() != source || document.id() != id || document.validate().is_err() {
        return Err(SpaceDerivationCorruption::BodyEncoding.into());
    }
    Ok(Some(document))
}

/// Document identities for source lifecycle and index invalidation.
pub fn read_space_search_documents(
    txn: &ReadTransaction,
    scope: RowScope,
    source: MemoryId,
) -> Result<Vec<StatementId>, SpaceDerivationError> {
    if source.namespace() != scope.namespace() {
        return Ok(Vec::new());
    }
    let table = match txn.open_table(DOCUMENTS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let range = key(scope, source, [0; 16])..=key(scope, source, [u8::MAX; 16]);
    let mut ids = Vec::new();
    for row in table.range(range)? {
        ids.push(StatementId::from_bytes(row?.0.value().3));
    }
    Ok(ids)
}

/// Erases the source's documents and returns their index identities.
/// List a bounded page of source documents without reading their payloads.
pub fn bounded_source_documents(
    txn: &ReadTransaction,
    scope: RowScope,
    source: MemoryId,
    limit: usize,
) -> Result<(Vec<StatementId>, bool), SpaceDerivationError> {
    let table = match txn.open_table(DOCUMENTS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok((Vec::new(), false)),
        Err(error) => return Err(error.into()),
    };
    let mut rows = table.range(key(scope, source, [0; 16])..=key(scope, source, [255; 16]))?;
    let mut ids = Vec::new();
    for row in (&mut rows).take(limit) {
        ids.push(StatementId::from_bytes(row?.0.value().3));
    }
    let more = rows.next().transpose()?.is_some();
    Ok((ids, more))
}

pub fn erase_derived_search_documents(
    txn: &WriteTransaction,
    scope: RowScope,
    source: MemoryId,
) -> Result<Vec<StatementId>, SpaceDerivationError> {
    if source.namespace() != scope.namespace() {
        return Ok(Vec::new());
    }
    let mut table = txn.open_table(DOCUMENTS)?;
    let range = key(scope, source, [0; 16])..=key(scope, source, [u8::MAX; 16]);
    let mut ids = Vec::new();
    for row in table.extract_if(range, |_, _| true)? {
        ids.push(StatementId::from_bytes(row?.0.value().3));
    }
    Ok(ids)
}
