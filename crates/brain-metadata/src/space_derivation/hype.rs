//! Hypothetical-question recall (HyPE) for one exact-space generation.
//!
//! The compose call that derives a memory also proposes up to
//! [`MAX_ANSWERED_QUESTIONS`] questions the memory answers. Each question is a
//! generated-question search document of its source memory (lexically
//! indexed like every derived document) and one row here holding the
//! question's quantized embedding, sealed like the document. Rows are keyed by
//! `(namespace, space, source memory, document id)`, so a source's questions
//! are replaced with its assertion set, erased with its documents when it is
//! forgotten, and dropped with the generation. The source's contrast
//! questions, shared by every question it answers, are stored once in one
//! sealed row per source beside them. The derivation record carries
//! the questions, their vectors and the entities each asks about, so WAL
//! replay rebuilds all three. The questions' entity edges live in
//! [`super::hype_graph`].

use super::documents::{publish_document, withdraw_document};
use super::hype_graph::{check_question_entities, link_question, unlink_source};
use super::{
    open_source_bytes, put_bytes, put_len, seal_source_bytes, DerivedDocumentPath,
    DerivedSearchDocument, Reader, SourceSpan, SpaceDerivationCorruption, SpaceDerivationError,
    SpaceDerivationInvalid,
};
use crate::tables::{entity_mention::SubjectDataKeys, scope::RowScope};
use crate::StatementWriteTransaction;
use brain_core::nodes::assertion_derivation::{
    AnsweredQuestion, MAX_ANSWERED_QUESTIONS, MAX_CONTRAST_QUESTIONS,
};
use brain_core::nodes::statement::EvidenceSpan;
use brain_core::{EntityId, MemoryId, StatementId, SubjectId, VECTOR_DIM};
use brain_storage::SpaceIdentity;
use redb::{
    ReadTransaction, ReadableTable, ReadableTableMetadata, TableDefinition, WriteTransaction,
};

type HypeKey = (u32, [u8; 16], [u8; 16], [u8; 16]);
const HYPE_QUESTIONS: TableDefinition<HypeKey, &[u8]> =
    TableDefinition::new("__space_hype_questions");
const HYPE_PURPOSE: &str = "brain:hype-question-vector";
type HypeContrastKey = (u32, [u8; 16], [u8; 16]);
const HYPE_CONTRASTS: TableDefinition<HypeContrastKey, &[u8]> =
    TableDefinition::new("__space_hype_contrasts");
const CONTRAST_PURPOSE: &str = "brain:hype-contrast-vectors";
const UNSUBJECTED: u8 = 0;
const SUBJECTED: u8 = 1;
/// Narrowest stored vector: the narrowest statement-vector width.
const MIN_VECTOR_WIDTH: usize = 64;

/// A question embedding reduced to the statement-vector width and quantized
/// to INT8 with one scale, under the embedding model that produced it, with
/// the source's contrast questions embedded alike: questions on subjects the
/// source does not mention, which it does not answer.
///
/// A question is stored as model (16 bytes), width (u16), scale (f32) and one
/// byte per value: 278 bytes at width 256. Its source's contrast questions are
/// stored once per source as width (u16), count (u16) and each contrast
/// question's scale and values, and every question of the source shares them.
#[derive(Clone, Debug, PartialEq)]
pub struct HypeVector {
    model: [u8; 16],
    values: Vec<i8>,
    scale: f32,
    contrast: Vec<ContrastVector>,
}

/// One contrast question's embedding at the question's width and model.
#[derive(Clone, Debug, PartialEq)]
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

    /// Writes the question's own vector; its contrast questions are written
    /// once per source by [`put_contrast`].
    fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.model);
        put_len(out, self.values.len());
        put_quantized(out, &self.values, self.scale);
    }

    /// Reads one question's own vector, carrying no contrast questions.
    fn decode_from(reader: &mut Reader<'_>) -> Result<Self, SpaceDerivationError> {
        let model = reader.array().ok_or_else(corrupt)?;
        let width = reader.len().ok_or_else(corrupt)?;
        if width > VECTOR_DIM {
            return Err(SpaceDerivationInvalid::Question.into());
        }
        let (values, scale) = read_quantized(reader, width)?;
        let vector = Self {
            model,
            values,
            scale,
            contrast: Vec::new(),
        };
        vector.validate()?;
        Ok(vector)
    }

    /// This vector with its source's contrast questions, refused as
    /// [`Self::new`] would refuse them.
    fn with_source_contrast(
        mut self,
        contrast: &[ContrastVector],
    ) -> Result<Self, SpaceDerivationInvalid> {
        self.contrast = contrast.to_vec();
        self.validate()?;
        Ok(self)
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
#[derive(Clone, Debug, PartialEq)]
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

/// Encodes a source's questions for its derivation record: the count, then
/// each question's text, answer span, optional vector and entity ids, then the
/// source's contrast questions once.
pub fn encode_hype_questions(questions: &[HypeQuestion]) -> Vec<u8> {
    let mut out = Vec::new();
    put_len(&mut out, questions.len());
    for question in questions {
        put_bytes(&mut out, question.text.as_bytes());
        let answer = question.answer.byte_range();
        out.extend_from_slice(&answer.start.to_be_bytes());
        out.extend_from_slice(&answer.end.to_be_bytes());
        put_vector(&mut out, question.vector.as_ref());
        put_len(&mut out, question.entities.len());
        for entity in &question.entities {
            out.extend_from_slice(&entity.to_bytes());
        }
    }
    put_contrast(&mut out, source_contrast(questions));
    out
}

/// Decodes and checks a derivation record's questions: at most
/// [`MAX_ANSWERED_QUESTIONS`], each a valid question with distinct text.
pub fn decode_hype_questions(bytes: &[u8]) -> Result<Vec<HypeQuestion>, SpaceDerivationError> {
    let mut reader = Reader::new(bytes);
    let count = reader.len().ok_or_else(corrupt)?;
    if count > MAX_ANSWERED_QUESTIONS {
        return Err(SpaceDerivationInvalid::TooMany {
            what: "answered questions",
            limit: MAX_ANSWERED_QUESTIONS,
        }
        .into());
    }
    let mut questions = Vec::with_capacity(count);
    for _ in 0..count {
        let text = reader.string().ok_or_else(corrupt)?;
        let start = reader.u32().ok_or_else(corrupt)?;
        let end = reader.u32().ok_or_else(corrupt)?;
        let answer = SourceSpan::new(start, end).map_err(|_| SpaceDerivationInvalid::SourceSpan)?;
        let vector = read_vector(&mut reader)?;
        let mut entities = Vec::new();
        for _ in 0..reader.len().ok_or_else(corrupt)? {
            entities.push(EntityId::from_bytes(reader.array().ok_or_else(corrupt)?));
        }
        questions.push(HypeQuestion {
            text,
            answer,
            vector,
            entities,
        });
    }
    let contrast = read_contrast(&mut reader)?;
    if !reader.is_done() {
        return Err(corrupt());
    }
    attach_contrast(&mut questions, &contrast)?;
    check_hype_questions(&questions)?;
    Ok(questions)
}

/// The contrast questions every vector of the source carries: those of its
/// first vector.
fn source_contrast(questions: &[HypeQuestion]) -> &[ContrastVector] {
    questions
        .iter()
        .find_map(|question| question.vector.as_ref())
        .map_or(&[], |vector| vector.contrast.as_slice())
}

fn attach_contrast(
    questions: &mut [HypeQuestion],
    contrast: &[ContrastVector],
) -> Result<(), SpaceDerivationInvalid> {
    for question in questions {
        if let Some(vector) = question.vector.take() {
            question.vector = Some(vector.with_source_contrast(contrast)?);
        }
    }
    Ok(())
}

/// Appends the source's contrast questions: width and count, then each
/// question's scale and values.
fn put_contrast(out: &mut Vec<u8>, contrast: &[ContrastVector]) {
    put_len(out, contrast.first().map_or(0, |first| first.values.len()));
    put_len(out, contrast.len());
    for vector in contrast {
        put_quantized(out, &vector.values, vector.scale);
    }
}

fn read_contrast(reader: &mut Reader<'_>) -> Result<Vec<ContrastVector>, SpaceDerivationError> {
    let width = reader.len().ok_or_else(corrupt)?;
    let count = reader.len().ok_or_else(corrupt)?;
    if width > VECTOR_DIM || count > MAX_CONTRAST_QUESTIONS || (count > 0) != (width > 0) {
        return Err(SpaceDerivationInvalid::Question.into());
    }
    let mut contrast = Vec::with_capacity(count);
    for _ in 0..count {
        let (values, scale) = read_quantized(reader, width)?;
        contrast.push(ContrastVector { values, scale });
    }
    Ok(contrast)
}

/// A source's sealed contrast row plaintext.
pub fn encode_contrast_row(questions: &[HypeQuestion]) -> Vec<u8> {
    let mut out = Vec::new();
    put_contrast(&mut out, source_contrast(questions));
    out
}

fn decode_contrast_row(bytes: &[u8]) -> Result<Vec<ContrastVector>, SpaceDerivationError> {
    let mut reader = Reader::new(bytes);
    let contrast = read_contrast(&mut reader)?;
    if !reader.is_done() {
        return Err(corrupt());
    }
    Ok(contrast)
}

fn corrupt() -> SpaceDerivationError {
    SpaceDerivationCorruption::BodyEncoding.into()
}

fn put_quantized(out: &mut Vec<u8>, values: &[i8], scale: f32) {
    out.extend_from_slice(&scale.to_bits().to_be_bytes());
    out.extend(values.iter().map(|value| value.to_be_bytes()[0]));
}

fn read_quantized(
    reader: &mut Reader<'_>,
    width: usize,
) -> Result<(Vec<i8>, f32), SpaceDerivationError> {
    let scale = reader.f32().ok_or_else(corrupt)?;
    let values = reader
        .take(width)
        .ok_or_else(corrupt)?
        .iter()
        .map(|byte| i8::from_be_bytes([*byte]))
        .collect();
    Ok((values, scale))
}

/// Appends a presence byte and, when present, the vector.
fn put_vector(out: &mut Vec<u8>, vector: Option<&HypeVector>) {
    match vector {
        Some(vector) => {
            out.push(1);
            vector.encode_into(out);
        }
        None => out.push(0),
    }
}

fn read_vector(reader: &mut Reader<'_>) -> Result<Option<HypeVector>, SpaceDerivationError> {
    match reader.u8().ok_or_else(corrupt)? {
        0 => Ok(None),
        1 => HypeVector::decode_from(reader).map(Some),
        _ => Err(corrupt()),
    }
}

/// A question's sealed row plaintext: its optional vector without the
/// source's contrast questions.
pub fn encode_vector_row(vector: Option<&HypeVector>) -> Vec<u8> {
    let mut out = Vec::new();
    put_vector(&mut out, vector);
    out
}

pub fn decode_vector_row(bytes: &[u8]) -> Result<Option<HypeVector>, SpaceDerivationError> {
    let mut reader = Reader::new(bytes);
    let vector = read_vector(&mut reader)?;
    if !reader.is_done() {
        return Err(corrupt());
    }
    Ok(vector)
}

pub fn check_hype_questions(questions: &[HypeQuestion]) -> Result<(), SpaceDerivationInvalid> {
    if questions.len() > MAX_ANSWERED_QUESTIONS {
        return Err(SpaceDerivationInvalid::TooMany {
            what: "answered questions",
            limit: MAX_ANSWERED_QUESTIONS,
        });
    }
    let contrast = source_contrast(questions);
    for (index, question) in questions.iter().enumerate() {
        question.validate()?;
        if questions[..index]
            .iter()
            .any(|prior| prior.text == question.text)
        {
            return Err(SpaceDerivationInvalid::DuplicateId);
        }
        if question
            .vector
            .as_ref()
            .is_some_and(|vector| vector.contrast != contrast)
        {
            return Err(SpaceDerivationInvalid::Question);
        }
    }
    Ok(())
}

fn key(scope: RowScope, source: MemoryId, id: StatementId) -> HypeKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        source.to_be_bytes(),
        id.to_bytes(),
    )
}

fn contrast_key(scope: RowScope, source: MemoryId) -> HypeContrastKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        source.to_be_bytes(),
    )
}

/// The row's subject tag followed by `sealed`.
fn subject_row(subject: Option<SubjectId>, sealed: &[u8]) -> Vec<u8> {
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
    row.extend_from_slice(sealed);
    row
}

/// A stored row's subject and sealed bytes.
fn split_subject_row(value: &[u8]) -> Result<(Option<SubjectId>, &[u8]), SpaceDerivationError> {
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
    Ok((subject, &value[17..]))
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
        let plain = zeroize::Zeroizing::new(encode_vector_row(question.vector.as_ref()));
        let sealed = seal_source_bytes(
            identity,
            source,
            &id.to_bytes(),
            HYPE_PURPOSE,
            subject,
            keys,
            &plain,
        )?;
        let row = subject_row(subject, &sealed);
        table.insert(key(scope, source, id), row.as_slice())?;
        link_question(txn, scope, source, id, &question.entities)?;
        documents.push(document);
    }
    if !source_contrast(questions).is_empty() {
        let plain = zeroize::Zeroizing::new(encode_contrast_row(questions));
        let sealed = seal_source_bytes(
            identity,
            source,
            &source.to_be_bytes(),
            CONTRAST_PURPOSE,
            subject,
            keys,
            &plain,
        )?;
        txn.open_table(HYPE_CONTRASTS)?.insert(
            contrast_key(scope, source),
            subject_row(subject, &sealed).as_slice(),
        )?;
    }
    Ok(documents)
}

/// Replaces the source's questions with `questions` in a records commit
/// ([`replace_hype_questions`]) and files their terms as a term source of
/// that commit: the source's document holds them while it is active.
#[allow(clippy::too_many_arguments)]
pub fn publish_answered_questions(
    txn: &StatementWriteTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    source: MemoryId,
    text: &str,
    subject: Option<SubjectId>,
    keys: &dyn SubjectDataKeys,
    questions: &[HypeQuestion],
) -> Result<Vec<DerivedSearchDocument>, SpaceDerivationError> {
    let documents =
        replace_hype_questions(txn, identity, scope, source, text, subject, keys, questions)?;
    #[cfg(target_os = "linux")]
    txn.file_answered_questions(scope, source, questions.iter().map(HypeQuestion::text))?;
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
    crate::tables::lexical_postings::erase_answered_question_terms(txn, source)?;
    txn.open_table(HYPE_CONTRASTS)?
        .remove(contrast_key(scope, source))?;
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

/// The texts of the source's stored questions in document-id order, whether
/// or not the source is live. A question whose keys are gone is left out.
pub fn stored_hype_question_texts(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    source: MemoryId,
    subject: Option<SubjectId>,
    keys: &dyn SubjectDataKeys,
) -> Result<Vec<String>, SpaceDerivationError> {
    if source.namespace() != scope.namespace() {
        return Ok(Vec::new());
    }
    let table = match txn.open_table(HYPE_QUESTIONS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let mut texts = Vec::with_capacity(MAX_ANSWERED_QUESTIONS);
    for row in table
        .range(source_range(scope, source))?
        .take(MAX_ANSWERED_QUESTIONS)
    {
        let id = StatementId::from_bytes(row?.0.value().3);
        match super::documents::read_stored_search_document(
            txn, identity, scope, source, id, subject, keys,
        ) {
            Ok(Some(document)) => texts.push(document.text().to_owned()),
            Ok(None) | Err(SpaceDerivationError::Seal(_)) => {}
            Err(error) => return Err(error),
        }
    }
    Ok(texts)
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
    let contrasts = match txn.open_table(HYPE_CONTRASTS) {
        Ok(table) => Some(table),
        Err(redb::TableError::TableDoesNotExist(_)) => None,
        Err(error) => return Err(error.into()),
    };
    let mut source_contrast: Option<(MemoryId, Vec<ContrastVector>)> = None;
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
        let (subject, sealed) = split_subject_row(value)?;
        let plain = match open_source_bytes(
            identity,
            source,
            &id.to_bytes(),
            HYPE_PURPOSE,
            subject,
            keys,
            sealed,
        ) {
            Ok(plain) => plain,
            Err(SpaceDerivationError::Seal(_)) => continue,
            Err(error) => return Err(error),
        };
        let Some(vector) = decode_vector_row(&plain)? else {
            continue;
        };
        if source_contrast
            .as_ref()
            .is_none_or(|(held, _)| *held != source)
        {
            let contrast = match &contrasts {
                Some(table) => read_source_contrast(table, identity, scope, source, keys)?,
                None => Vec::new(),
            };
            source_contrast = Some((source, contrast));
        }
        let contrast = source_contrast.as_ref().map_or(&[][..], |(_, held)| held);
        let vector = vector.with_source_contrast(contrast)?;
        rows.push(HypeVectorRow { source, id, vector });
    }
    if seen < limit || range.next().transpose()?.is_none() {
        next = None;
    }
    Ok(HypeVectorPage { rows, next })
}

/// The stored contrast questions of `source`: none when it has no contrast
/// row or its keys cannot open it.
fn read_source_contrast(
    table: &redb::ReadOnlyTable<HypeContrastKey, &[u8]>,
    identity: SpaceIdentity,
    scope: RowScope,
    source: MemoryId,
    keys: &dyn SubjectDataKeys,
) -> Result<Vec<ContrastVector>, SpaceDerivationError> {
    let Some(value) = table.get(contrast_key(scope, source))? else {
        return Ok(Vec::new());
    };
    let (subject, sealed) = split_subject_row(value.value())?;
    match open_source_bytes(
        identity,
        source,
        &source.to_be_bytes(),
        CONTRAST_PURPOSE,
        subject,
        keys,
        sealed,
    ) {
        Ok(plain) => decode_contrast_row(&plain),
        Err(SpaceDerivationError::Seal(_)) => Ok(Vec::new()),
        Err(error) => Err(error),
    }
}

#[cfg(test)]
/// Stored contrast rows of the generation: one per source whose questions
/// carry contrast questions.
pub fn hype_contrast_count(txn: &ReadTransaction) -> Result<u64, SpaceDerivationError> {
    match txn.open_table(HYPE_CONTRASTS) {
        Ok(table) => Ok(table.len()?),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(0),
        Err(error) => Err(error.into()),
    }
}
