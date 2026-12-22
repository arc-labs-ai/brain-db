//! Hypothetical-question recall (HyPE) for one exact-space generation.
//!
//! The compose call that derives a memory also proposes up to
//! [`MAX_ANSWERED_QUESTIONS`] questions the memory answers. Each question is a
//! generated-question search document of its source memory (lexically
//! indexed like every derived document) and one row here holding the
//! question's quantized embedding, sealed like the document. Rows are keyed by
//! `(namespace, space, source memory, document id)`, so a source's questions
//! are replaced with its assertion set, erased with its documents when it is
//! forgotten, and dropped with the generation. The derivation record carries
//! the questions, their vectors and the entities each asks about, so WAL
//! replay rebuilds all three. The questions' entity edges live in
//! [`super::hype_graph`].

use brain_core::nodes::assertion_derivation::{
    AnsweredQuestion, MAX_ANSWERED_QUESTIONS, MAX_CONTRAST_QUESTIONS,
};
use brain_core::nodes::statement::EvidenceSpan;
use brain_core::{EntityId, MemoryId, StatementId, SubjectId, VECTOR_DIM};
use brain_storage::SpaceIdentity;
use redb::{
    ReadTransaction, ReadableTable, ReadableTableMetadata, TableDefinition, WriteTransaction,
};
use serde::{Deserialize, Serialize};

use super::documents::{publish_document, withdraw_document};
use super::hype_graph::{check_question_entities, link_question, unlink_source};
use super::{
    open_source_row, seal_source_row, DerivedDocumentPath, DerivedSearchDocument, SourceSpan,
    SpaceDerivationCorruption, SpaceDerivationError, SpaceDerivationInvalid,
};
use crate::tables::{entity_mention::SubjectDataKeys, scope::RowScope};

type HypeKey = (u32, [u8; 16], [u8; 16], [u8; 16]);
const HYPE_QUESTIONS: TableDefinition<HypeKey, &[u8]> =
    TableDefinition::new("__space_hype_questions");
const HYPE_PURPOSE: &str = "brain:hype-question-vector";
const UNSUBJECTED: u8 = 0;
const SUBJECTED: u8 = 1;
/// Narrowest stored vector: the narrowest statement-vector width.
const MIN_VECTOR_WIDTH: usize = 64;

/// A question embedding reduced to the statement-vector width and quantized
/// to INT8 with one scale, under the embedding model that produced it, with
/// the source's contrast questions embedded alike: questions on subjects the
/// source does not mention, which it does not answer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HypeVector {
    model: [u8; 16],
    values: Vec<i8>,
    scale: f32,
    contrast: Vec<ContrastVector>,
}

/// One contrast question's embedding at the question's width and model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ContrastVector {
    values: Vec<i8>,
    scale: f32,
}

impl HypeVector {
    /// Refuses a width outside the statement-vector widths, a negative or
    /// non-finite scale, and more than [`MAX_CONTRAST_QUESTIONS`] contrast
    /// vectors or one of another width or such a scale.
    pub fn new(
        model: [u8; 16],
        values: Vec<i8>,
        scale: f32,
        contrast: Vec<(Vec<i8>, f32)>,
    ) -> Result<Self, SpaceDerivationInvalid> {
        let vector = Self {
            model,
            values,
            scale,
            contrast: contrast
                .into_iter()
                .map(|(values, scale)| ContrastVector { values, scale })
                .collect(),
        };
        vector.validate()?;
        Ok(vector)
    }

    fn validate(&self) -> Result<(), SpaceDerivationInvalid> {
        let scaled = |scale: f32| scale.is_finite() && scale >= 0.0;
        if !(MIN_VECTOR_WIDTH..=VECTOR_DIM).contains(&self.values.len())
            || !scaled(self.scale)
            || self.contrast.len() > MAX_CONTRAST_QUESTIONS
            || !self.contrast.iter().all(|contrast| {
                contrast.values.len() == self.values.len() && scaled(contrast.scale)
            })
        {
            return Err(SpaceDerivationInvalid::Question);
        }
        Ok(())
    }

    /// The source's contrast questions, each as its quantized values and
    /// scale.
    pub fn contrast(&self) -> impl ExactSizeIterator<Item = (&[i8], f32)> {
        self.contrast
            .iter()
            .map(|contrast| (contrast.values.as_slice(), contrast.scale))
    }

    pub fn model(&self) -> [u8; 16] {
        self.model
    }

    pub fn values(&self) -> &[i8] {
        &self.values
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }
}

/// One question a memory answers, the source bytes that answer it, its
/// embedding when one was made and the in-space entities it asks about.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HypeQuestion {
    text: String,
    answer: SourceSpan,
    vector: Option<HypeVector>,
    entities: Vec<EntityId>,
}

impl HypeQuestion {
    pub fn new(question: &AnsweredQuestion, vector: Option<HypeVector>) -> Self {
        let answer = question.answer();
        Self {
            text: question.text().to_owned(),
            answer: SourceSpan::new(answer.start(), answer.end())
                .expect("an answer span is ordered"),
            vector,
            entities: Vec::new(),
        }
    }

    /// The question asking about `entities`: at most
    /// [`super::hype_graph::MAX_QUESTION_ENTITIES`], distinct.
    pub fn with_entities(
        mut self,
        entities: Vec<EntityId>,
    ) -> Result<Self, SpaceDerivationInvalid> {
        check_question_entities(&entities)?;
        self.entities = entities;
        Ok(self)
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    /// The in-space entities the question asks about.
    pub fn entities(&self) -> &[EntityId] {
        &self.entities
    }

    pub fn vector(&self) -> Option<&HypeVector> {
        self.vector.as_ref()
    }

    fn validate(&self) -> Result<(), SpaceDerivationInvalid> {
        let range = self.answer.byte_range();
        let span = brain_core::time::Span::new(range.start, range.end)
            .map_err(|_| SpaceDerivationInvalid::SourceSpan)?;
        AnsweredQuestion::new(&self.text, span).map_err(|_| SpaceDerivationInvalid::Question)?;
        if self.text.trim() != self.text {
            return Err(SpaceDerivationInvalid::Question);
        }
        check_question_entities(&self.entities)?;
        self.vector.as_ref().map_or(Ok(()), HypeVector::validate)
    }

    /// The stored vector row of this question of `source`, when it has a
    /// vector.
    pub fn vector_row(&self, source: MemoryId) -> Option<HypeVectorRow> {
        Some(HypeVectorRow {
            source,
            id: self.document_id(source),
            vector: self.vector.clone()?,
        })
    }

    /// The question's document id: stable for its source and text, so a
    /// replayed or repeated derivation writes the same document.
    fn document_id(&self, source: MemoryId) -> StatementId {
        let mut hash = blake3::Hasher::new_derive_key("brain:hype-question-document");
        hash.update(&source.to_be_bytes());
        hash.update(self.text.as_bytes());
        let mut bytes = [0; 16];
        hash.finalize_xof().fill(&mut bytes);
        StatementId::from_bytes(bytes)
    }
}

/// Encodes a source's questions for its derivation record.
pub fn encode_hype_questions(questions: &[HypeQuestion]) -> Result<Vec<u8>, SpaceDerivationError> {
    serde_json::to_vec(questions).map_err(|_| SpaceDerivationCorruption::BodyEncoding.into())
}

/// Decodes and checks a derivation record's questions: at most
/// [`MAX_ANSWERED_QUESTIONS`], each a valid question with distinct text.
pub fn decode_hype_questions(bytes: &[u8]) -> Result<Vec<HypeQuestion>, SpaceDerivationError> {
    let questions: Vec<HypeQuestion> =
        serde_json::from_slice(bytes).map_err(|_| SpaceDerivationCorruption::BodyEncoding)?;
    check_hype_questions(&questions)?;
    Ok(questions)
}

pub fn check_hype_questions(questions: &[HypeQuestion]) -> Result<(), SpaceDerivationInvalid> {
    if questions.len() > MAX_ANSWERED_QUESTIONS {
        return Err(SpaceDerivationInvalid::TooMany {
            what: "answered questions",
            limit: MAX_ANSWERED_QUESTIONS,
        });
    }
    for (index, question) in questions.iter().enumerate() {
        question.validate()?;
        if questions[..index]
            .iter()
            .any(|prior| prior.text == question.text)
        {
            return Err(SpaceDerivationInvalid::DuplicateId);
        }
    }
    Ok(())
}

#[derive(Serialize, Deserialize)]
struct SealedVector {
    vector: Option<HypeVector>,
}

fn key(scope: RowScope, source: MemoryId, id: StatementId) -> HypeKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        source.to_be_bytes(),
        id.to_bytes(),
    )
}

fn source_range(scope: RowScope, source: MemoryId) -> std::ops::RangeInclusive<HypeKey> {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        source.to_be_bytes(),
        [0; 16],
    )
        ..=(
            scope.namespace_id,
            scope.space_id_bytes,
            source.to_be_bytes(),
            [u8::MAX; 16],
        )
}

/// Replaces the source's questions with `questions`: the prior questions'
/// documents and vectors are withdrawn, then each question is published as a
/// generated-question document answered by `text`, stored with its vector and
/// linked to the entities it asks about. Returns the published documents for lexical indexing.
#[allow(clippy::too_many_arguments)]
pub fn replace_hype_questions(
    txn: &WriteTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    source: MemoryId,
    text: &str,
    subject: Option<SubjectId>,
    keys: &dyn SubjectDataKeys,
    questions: &[HypeQuestion],
) -> Result<Vec<DerivedSearchDocument>, SpaceDerivationError> {
    check_hype_questions(questions)?;
    for prior in erase_hype_questions(txn, scope, source)? {
        match withdraw_document(txn, identity, scope, source, prior, subject, keys) {
            Ok(_)
            | Err(SpaceDerivationError::Corruption(SpaceDerivationCorruption::MissingProjection)) =>
                {}
            Err(error) => return Err(error),
        }
    }
    let mut table = txn.open_table(HYPE_QUESTIONS)?;
    let mut documents = Vec::with_capacity(questions.len());
    for question in questions {
        let id = question.document_id(source);
        let range = question.answer.byte_range();
        let evidence = EvidenceSpan::new(source, text, range.start, range.end)
            .map_err(|_| SpaceDerivationInvalid::SourceSpan)?;
        let document = DerivedSearchDocument::new(
            id,
            evidence,
            DerivedDocumentPath::GeneratedQuestion,
            Vec::new(),
            question.text.clone(),
        )?;
        publish_document(txn, identity, scope, &document, subject, keys)?;
        let sealed = seal_source_row(
            identity,
            source,
            &id.to_bytes(),
            HYPE_PURPOSE,
            subject,
            keys,
            &SealedVector {
                vector: question.vector.clone(),
            },
        )?;
        let mut row = Vec::with_capacity(17 + sealed.len());
        match subject {
            Some(subject) => {
                row.push(SUBJECTED);
                row.extend_from_slice(&subject.to_bytes());
            }
            None => {
                row.push(UNSUBJECTED);
                row.extend_from_slice(&[0; 16]);
            }
        }
        row.extend_from_slice(&sealed);
        table.insert(key(scope, source, id), row.as_slice())?;
        link_question(txn, scope, source, id, &question.entities)?;
        documents.push(document);
    }
    Ok(documents)
}

/// Erases the source's question vector rows and entity edges and returns the
/// questions' document ids.
pub fn erase_hype_questions(
    txn: &WriteTransaction,
    scope: RowScope,
    source: MemoryId,
) -> Result<Vec<StatementId>, SpaceDerivationError> {
    if source.namespace() != scope.namespace() {
        return Ok(Vec::new());
    }
    unlink_source(txn, scope, source)?;
    let mut table = txn.open_table(HYPE_QUESTIONS)?;
    let mut ids = Vec::new();
    for row in table.extract_if(source_range(scope, source), |_, _| true)? {
        ids.push(StatementId::from_bytes(row?.0.value().3));
    }
    Ok(ids)
}

/// One stored question vector and the source memory it recalls.
#[derive(Clone, Debug, PartialEq)]
pub struct HypeVectorRow {
    pub source: MemoryId,
    pub id: StatementId,
    pub vector: HypeVector,
}

/// A page of question vectors in key order and the key after it.
pub struct HypeVectorPage {
    pub rows: Vec<HypeVectorRow>,
    pub next: Option<HypeCursor>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HypeCursor(HypeKey);

/// The source's stored questions as their generated-question documents, in
/// document-id order: at most [`MAX_ANSWERED_QUESTIONS`]. Empty for a source
/// that is not live in the scope or whose subject keys are gone.
pub fn source_hype_questions(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    source: MemoryId,
    subject: Option<SubjectId>,
    keys: &dyn SubjectDataKeys,
) -> Result<Vec<DerivedSearchDocument>, SpaceDerivationError> {
    if source.namespace() != scope.namespace() {
        return Ok(Vec::new());
    }
    let table = match txn.open_table(HYPE_QUESTIONS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let mut questions = Vec::with_capacity(MAX_ANSWERED_QUESTIONS);
    for row in table
        .range(source_range(scope, source))?
        .take(MAX_ANSWERED_QUESTIONS)
    {
        let id = StatementId::from_bytes(row?.0.value().3);
        if let Some(document) =
            super::read_derived_search_document(txn, identity, scope, source, id, subject, keys)?
        {
            questions.push(document);
        }
    }
    Ok(questions)
}

/// One stored question of `source` with its ordinal among the source's
/// questions, the order [`source_hype_questions`] reads them in. `None` when
/// `id` is not a stored question of `source` or its document cannot be read.
pub fn source_hype_question(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    source: MemoryId,
    id: StatementId,
    subject: Option<SubjectId>,
    keys: &dyn SubjectDataKeys,
) -> Result<Option<(u32, DerivedSearchDocument)>, SpaceDerivationError> {
    if source.namespace() != scope.namespace() {
        return Ok(None);
    }
    let table = match txn.open_table(HYPE_QUESTIONS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let wanted = id.to_bytes();
    for (ordinal, row) in (0u32..).zip(
        table
            .range(source_range(scope, source))?
            .take(MAX_ANSWERED_QUESTIONS),
    ) {
        if row?.0.value().3 == wanted {
            let document = super::read_derived_search_document(
                txn, identity, scope, source, id, subject, keys,
            )?;
            return Ok(document.map(|document| (ordinal, document)));
        }
    }
    Ok(None)
}

/// Stored question rows of the generation, with or without a vector.
pub fn hype_question_count(txn: &ReadTransaction) -> Result<u64, SpaceDerivationError> {
    match txn.open_table(HYPE_QUESTIONS) {
        Ok(table) => Ok(table.len()?),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(0),
        Err(error) => Err(error.into()),
    }
}

/// Reads at most `limit` rows of the scope after `after`. Rows without a
/// vector, and rows the keys cannot open, are skipped.
pub fn hype_vector_page(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    keys: &dyn SubjectDataKeys,
    after: Option<HypeCursor>,
    limit: usize,
) -> Result<HypeVectorPage, SpaceDerivationError> {
    let table = match txn.open_table(HYPE_QUESTIONS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => {
            return Ok(HypeVectorPage {
                rows: Vec::new(),
                next: None,
            })
        }
        Err(error) => return Err(error.into()),
    };
    let first = (scope.namespace_id, scope.space_id_bytes, [0; 16], [0; 16]);
    let last = (
        scope.namespace_id,
        scope.space_id_bytes,
        [u8::MAX; 16],
        [u8::MAX; 16],
    );
    let mut range = match after {
        Some(HypeCursor(cursor)) => table.range((
            std::ops::Bound::Excluded(cursor),
            std::ops::Bound::Included(last),
        ))?,
        None => table.range(first..=last)?,
    };
    let mut rows = Vec::new();
    let mut seen = 0;
    let mut next = None;
    for entry in &mut range {
        if seen == limit {
            break;
        }
        let (key, value) = entry?;
        let key = key.value();
        seen += 1;
        next = Some(HypeCursor(key));
        let source = MemoryId::from_be_bytes(key.2);
        let id = StatementId::from_bytes(key.3);
        let value = value.value();
        if value.len() < 17 {
            return Err(SpaceDerivationCorruption::BodyEncoding.into());
        }
        let subject = match value[0] {
            UNSUBJECTED => None,
            SUBJECTED => Some(SubjectId::from_bytes(
                value[1..17].try_into().expect("subject bytes"),
            )),
            _ => return Err(SpaceDerivationCorruption::BodyEncoding.into()),
        };
        let sealed: SealedVector = match open_source_row(
            identity,
            source,
            &id.to_bytes(),
            HYPE_PURPOSE,
            subject,
            keys,
            &value[17..],
        ) {
            Ok(sealed) => sealed,
            Err(SpaceDerivationError::Seal(_)) => continue,
            Err(error) => return Err(error),
        };
        if let Some(vector) = sealed.vector {
            vector.validate()?;
            rows.push(HypeVectorRow { source, id, vector });
        }
    }
    if seen < limit || range.next().transpose()?.is_none() {
        next = None;
    }
    Ok(HypeVectorPage { rows, next })
}
