//! The unpublished overlay for one statement-index snapshot.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashSet};
use std::sync::{Arc, OnceLock};

use brain_core::{MemoryId, StatementId};
use tantivy::collector::{Collector, SegmentCollector};
use tantivy::directory::RamDirectory;
use tantivy::query::{
    Bm25StatisticsProvider, BooleanQuery, ConstScoreQuery, EnableScoring, Occur, Query, TermQuery,
    Weight,
};
use tantivy::schema::{Field, IndexRecordOption, Schema, Value};
use tantivy::tokenizer::TokenizerManager;
use tantivy::{
    DocAddress, DocId, Document, Index, IndexReader, ReloadPolicy, Searcher, SegmentReader,
    TantivyDocument, TantivyError, Term,
};
use thiserror::Error;

use super::{build_analyzer, statements_schema, BRAIN_TOKENIZER_NAME};
use crate::LexicalGenerationIdentity;

/// The current documents and published subjects they replace in one generation.
/// A shadow with no replacement represents a removal.
#[derive(Default)]
pub struct StatementTail {
    identity: Option<LexicalGenerationIdentity>,
    documents: Option<Arc<[TantivyDocument]>>,
    removed_sources: HashSet<MemoryId>,
    shadowed_facts: HashSet<StatementId>,
    text_bytes: usize,
    searcher: OnceLock<TailSearchIndex>,
}

struct TailSearchIndex {
    schema: Schema,
    searcher: tantivy::Result<Searcher>,
}

#[derive(Debug, Error)]
pub enum StatementTailError {
    #[error("statement tail document {0} has an invalid kind, id or source")]
    InvalidDocument(usize),
    #[error("statement tail document {0} has no shadow for its subject")]
    MissingShadow(usize),
    #[error("statement tail document {0} repeats an indexed id")]
    DuplicateDocument(usize),
}

impl StatementTail {
    /// Accept publication documents only when every replacement shadows its published subject.
    pub fn new(
        identity: LexicalGenerationIdentity,
        documents: Vec<TantivyDocument>,
        removed_sources: HashSet<MemoryId>,
        shadowed_facts: HashSet<StatementId>,
    ) -> Result<Self, StatementTailError> {
        let schema = statements_schema();
        let kind = schema.get_field("document_kind").expect("statement schema");
        let fact = schema.get_field("statement_id").expect("statement schema");
        let derived = schema
            .get_field("derived_document_id")
            .expect("statement schema");
        let source = schema
            .get_field("derived_source")
            .expect("statement schema");
        let mut keys = HashSet::with_capacity(documents.len());
        let mut text_bytes = 0usize;
        for (index, doc) in documents.iter().enumerate() {
            let invalid = || StatementTailError::InvalidDocument(index);
            let document_kind = single_value(doc, kind)
                .and_then(|value| value.as_u64())
                .ok_or_else(invalid)?;
            let (key, shadowed) = match document_kind {
                0 if doc.get_first(derived).is_none() && doc.get_first(source).is_none() => {
                    let id = bytes::<16>(doc, fact).ok_or_else(invalid)?;
                    (
                        id.as_slice(),
                        shadowed_facts.contains(&StatementId::from(*id)),
                    )
                }
                1..=3 if doc.get_first(fact).is_none() => {
                    let id = bytes::<33>(doc, derived).ok_or_else(invalid)?;
                    let source = bytes::<16>(doc, source).ok_or_else(invalid)?;
                    if u64::from(id[0]) != document_kind || &id[1..17] != source {
                        return Err(invalid());
                    }
                    (
                        id.as_slice(),
                        removed_sources.contains(&MemoryId::from_be_bytes(*source)),
                    )
                }
                _ => return Err(invalid()),
            };
            if !shadowed {
                return Err(StatementTailError::MissingShadow(index));
            }
            if !keys.insert(key) {
                return Err(StatementTailError::DuplicateDocument(index));
            }
            for (_, value) in doc.field_values() {
                if let Some(text) = value.as_str() {
                    text_bytes = text_bytes.saturating_add(text.len());
                }
            }
        }
        Ok(Self {
            identity: Some(identity),
            documents: (!documents.is_empty()).then(|| documents.into()),
            removed_sources,
            shadowed_facts,
            text_bytes,
            searcher: OnceLock::new(),
        })
    }

    #[must_use]
    pub const fn identity(&self) -> Option<LexicalGenerationIdentity> {
        self.identity
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.removed_sources.is_empty() && self.shadowed_facts.is_empty()
    }

    #[must_use]
    pub fn shadows_fact(&self, id: StatementId) -> bool {
        self.shadowed_facts.contains(&id)
    }

    fn shadow_query(&self, schema: &Schema) -> ConstScoreQuery {
        let fact = schema.get_field("statement_id").expect("statement schema");
        let source = schema
            .get_field("derived_source")
            .expect("statement schema");
        let terms = self
            .shadowed_facts
            .iter()
            .map(|id| Term::from_field_bytes(fact, &id.to_bytes()))
            .chain(
                self.removed_sources
                    .iter()
                    .map(|id| Term::from_field_bytes(source, &id.to_be_bytes())),
            );
        let clauses = terms
            .map(|term| {
                let query = TermQuery::new(term, IndexRecordOption::Basic);
                (Occur::Should, Box::new(query) as Box<dyn Query>)
            })
            .collect();
        ConstScoreQuery::new(Box::new(BooleanQuery::new(clauses)), 0.0)
    }

    fn searcher(&self, live: Option<&Searcher>) -> tantivy::Result<Option<&Searcher>> {
        let Some(documents) = &self.documents else {
            return Ok(None);
        };
        let index = self.searcher.get_or_init(|| {
            let (schema, tokenizers) = match live {
                Some(live) => (live.schema().clone(), live.index().tokenizers().clone()),
                None => {
                    let tokenizers = TokenizerManager::default();
                    tokenizers.register(BRAIN_TOKENIZER_NAME, build_analyzer());
                    (statements_schema(), tokenizers)
                }
            };
            TailSearchIndex {
                searcher: self.build_searcher(documents, &schema, tokenizers),
                schema,
            }
        });
        if live.is_some_and(|live| live.schema() != &index.schema) {
            return Err(TantivyError::SchemaError(
                "statement tail was opened with a different schema".into(),
            ));
        }
        index.searcher.as_ref().map(Some).map_err(Clone::clone)
    }

    fn build_searcher(
        &self,
        documents: &Arc<[TantivyDocument]>,
        schema: &Schema,
        tokenizers: TokenizerManager,
    ) -> tantivy::Result<Searcher> {
        // The single-segment writer requires one third of its budget to exceed
        // a table of 2^10 entries of at most 16 bytes each.
        let minimum = 3 * (1 << 10) * 16 + 3;
        let budget = self.text_bytes.max(minimum);
        let mut writer = Index::builder()
            .schema(schema.clone())
            .tokenizers(tokenizers)
            .single_segment_index_writer(RamDirectory::create(), budget)?;
        for index in 0..documents.len() {
            writer.add_document(TailDocument {
                documents: Arc::clone(documents),
                index,
            })?;
        }
        let index = writer.finalize()?;
        let reader: IndexReader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;
        Ok(reader.searcher())
    }
}

pub fn statement_query_searcher<'a>(
    live: Option<&'a Searcher>,
    tail: &'a StatementTail,
) -> tantivy::Result<Option<&'a Searcher>> {
    match live {
        Some(live) => Ok(Some(live)),
        None => tail.searcher(None),
    }
}

struct TailDocument {
    documents: Arc<[TantivyDocument]>,
    index: usize,
}

impl Document for TailDocument {
    type Value<'a> = <TantivyDocument as Document>::Value<'a>;
    type FieldsValuesIter<'a> = <TantivyDocument as Document>::FieldsValuesIter<'a>;

    fn iter_fields_and_values(&self) -> Self::FieldsValuesIter<'_> {
        self.documents[self.index].iter_fields_and_values()
    }
}

fn single_value(
    doc: &TantivyDocument,
    field: Field,
) -> Option<tantivy::schema::document::CompactDocValue<'_>> {
    let mut values = doc.get_all(field);
    let value = values.next()?;
    values.next().is_none().then_some(value)
}

fn bytes<const N: usize>(doc: &TantivyDocument, field: Field) -> Option<&[u8; N]> {
    single_value(doc, field)?.as_bytes()?.try_into().ok()
}

pub struct StatementSearch<'a> {
    live: &'a Searcher,
    tail: Option<&'a Searcher>,
    shadows: ConstScoreQuery,
}

impl<'a> StatementSearch<'a> {
    pub fn new(live: &'a Searcher, tail: &'a StatementTail) -> tantivy::Result<Self> {
        Ok(Self {
            live,
            tail: tail.searcher(Some(live))?,
            shadows: tail.shadow_query(live.schema()),
        })
    }

    pub fn search(
        &self,
        query: Box<dyn Query>,
        id: Field,
        limit: usize,
    ) -> tantivy::Result<Vec<(f32, DocAddress, &Searcher)>> {
        let statistics = StatementStatistics::new(self.live, self.tail, &self.shadows)?;
        let published_query = BooleanQuery::new(vec![
            (Occur::Must, query.box_clone()),
            (Occur::MustNot, Box::new(self.shadows.clone())),
        ]);
        let mut hits = self.collect(self.live, &published_query, &statistics, id, limit)?;
        if let Some(tail) = self.tail {
            hits.extend(self.collect(tail, query.as_ref(), &statistics, id, limit)?);
        }
        hits.sort_unstable_by_key(|hit| Reverse(hit.0));
        hits.truncate(limit);
        Ok(hits
            .into_iter()
            .map(|(key, address, searcher)| (key.score, address, searcher))
            .collect())
    }

    fn collect<'b>(
        &self,
        searcher: &'b Searcher,
        query: &dyn Query,
        statistics: &StatementStatistics<'_>,
        id: Field,
        limit: usize,
    ) -> tantivy::Result<Vec<(HitKey, DocAddress, &'b Searcher)>> {
        let hits = searcher.search_with_statistics_provider(
            query,
            &StatementTopDocs {
                searcher,
                id,
                limit,
            },
            statistics,
        )?;
        Ok(hits
            .into_iter()
            .map(|(key, address)| (key, address, searcher))
            .collect())
    }
}

/// BM25 sees the segments that publication leaves before any merge.
/// Deleted documents in surviving segments still contribute to all statistics.
struct StatementStatistics<'a> {
    segments: Vec<&'a SegmentReader>,
    total_docs: u64,
}

impl<'a> StatementStatistics<'a> {
    fn new(
        live: &'a Searcher,
        tail: Option<&'a Searcher>,
        shadows: &dyn Query,
    ) -> tantivy::Result<Self> {
        let shadows = shadows.weight(EnableScoring::disabled_from_searcher(live))?;
        let mut segments = Vec::with_capacity(live.segment_readers().len());
        for segment in live.segment_readers() {
            if shadows.count(segment)? < segment.num_docs() {
                segments.push(segment);
            }
        }
        if let Some(tail) = tail {
            segments.extend(tail.segment_readers());
        }
        let total_docs = segments
            .iter()
            .map(|segment| u64::from(segment.max_doc()))
            .sum();
        Ok(Self {
            segments,
            total_docs,
        })
    }
}

impl Bm25StatisticsProvider for StatementStatistics<'_> {
    fn total_num_tokens(&self, field: Field) -> tantivy::Result<u64> {
        let mut total = 0;
        for segment in &self.segments {
            total += segment.inverted_index(field)?.total_num_tokens();
        }
        Ok(total)
    }

    fn total_num_docs(&self) -> tantivy::Result<u64> {
        Ok(self.total_docs)
    }

    fn doc_freq(&self, term: &Term) -> tantivy::Result<u64> {
        let mut total = 0;
        for segment in &self.segments {
            total += u64::from(segment.inverted_index(term.field())?.doc_freq(term)?);
        }
        Ok(total)
    }
}

#[derive(Clone, Copy)]
struct HitKey {
    score: f32,
    id: [u8; 33],
}

impl Ord for HitKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.id.cmp(&self.id))
    }
}

impl PartialOrd for HitKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for HitKey {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for HitKey {}

struct StatementTopDocs<'a> {
    searcher: &'a Searcher,
    id: Field,
    limit: usize,
}

struct StatementSegmentTopDocs {
    searcher: Searcher,
    id: Field,
    limit: usize,
    segment: u32,
    best: BinaryHeap<Reverse<(HitKey, DocAddress)>>,
    error: Option<TantivyError>,
}

impl Collector for StatementTopDocs<'_> {
    type Fruit = Vec<(HitKey, DocAddress)>;
    type Child = StatementSegmentTopDocs;

    fn for_segment(&self, segment: u32, _: &SegmentReader) -> tantivy::Result<Self::Child> {
        Ok(StatementSegmentTopDocs {
            searcher: self.searcher.clone(),
            id: self.id,
            limit: self.limit,
            segment,
            best: BinaryHeap::new(),
            error: None,
        })
    }

    fn requires_scoring(&self) -> bool {
        true
    }

    fn merge_fruits(
        &self,
        fruits: Vec<<Self::Child as SegmentCollector>::Fruit>,
    ) -> tantivy::Result<Self::Fruit> {
        let mut best = BinaryHeap::new();
        for fruit in fruits {
            for hit in fruit? {
                push_hit(&mut best, self.limit, hit);
            }
        }
        Ok(best.into_iter().map(|Reverse(hit)| hit).collect())
    }

    fn collect_segment(
        &self,
        weight: &dyn Weight,
        ordinal: u32,
        reader: &SegmentReader,
    ) -> tantivy::Result<<Self::Child as SegmentCollector>::Fruit> {
        let mut collector = self.for_segment(ordinal, reader)?;
        weight.for_each_pruning(f32::NEG_INFINITY, reader, &mut |doc, score| {
            if !reader.is_deleted(doc) {
                collector.collect(doc, score);
            }
            if collector.error.is_some() {
                return f32::INFINITY;
            }
            if collector.best.len() == self.limit {
                // Equal scores can still win on id at the shortlist boundary.
                return collector.best.peek().unwrap().0 .0.score.next_down();
            }
            f32::NEG_INFINITY
        })?;
        Ok(collector.harvest())
    }
}

impl SegmentCollector for StatementSegmentTopDocs {
    type Fruit = tantivy::Result<Vec<(HitKey, DocAddress)>>;

    fn collect(&mut self, doc: DocId, score: f32) {
        if !score.is_finite() {
            return;
        }
        let address = DocAddress::new(self.segment, doc);
        let document: TantivyDocument = match self.searcher.doc(address) {
            Ok(doc) => doc,
            Err(error) => {
                self.error = Some(error);
                return;
            }
        };
        let mut id = [0; 33];
        match single_value(&document, self.id).and_then(|value| value.as_bytes()) {
            Some(bytes) if bytes.len() == 16 => id[..16].copy_from_slice(bytes),
            Some(bytes) if bytes.len() == 33 => {
                id[..16].copy_from_slice(&bytes[17..]);
                id[16..].copy_from_slice(&bytes[..17]);
            }
            _ => {
                self.error = Some(TantivyError::InvalidArgument(
                    "invalid statement document id".into(),
                ));
                return;
            }
        }
        push_hit(&mut self.best, self.limit, (HitKey { score, id }, address));
    }

    fn harvest(self) -> Self::Fruit {
        if let Some(error) = self.error {
            return Err(error);
        }
        Ok(self.best.into_iter().map(|Reverse(hit)| hit).collect())
    }
}

fn push_hit(
    best: &mut BinaryHeap<Reverse<(HitKey, DocAddress)>>,
    limit: usize,
    hit: (HitKey, DocAddress),
) {
    if best.len() < limit {
        best.push(Reverse(hit));
    } else if let Some(mut lowest) = best.peek_mut() {
        if hit > lowest.0 {
            *lowest = Reverse(hit);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tail_reuses_its_searcher_and_rejects_a_different_schema() {
        let schema = statements_schema();
        let id = StatementId::from([1; 16]);
        let mut document = TantivyDocument::default();
        document.add_u64(schema.get_field("document_kind").unwrap(), 0);
        document.add_bytes(schema.get_field("statement_id").unwrap(), &id.to_bytes());
        let identity = LexicalGenerationIdentity::new([1; 16], [2; 16], [3; 16]).unwrap();
        let tail =
            StatementTail::new(identity, vec![document], HashSet::new(), [id].into()).unwrap();
        let live = Index::create_in_ram(schema);
        let reader: IndexReader = live.reader().unwrap();
        let searcher = reader.searcher();

        let first = tail.searcher(Some(&searcher)).unwrap().unwrap();
        assert!(std::ptr::eq(
            first,
            tail.searcher(Some(&reader.searcher())).unwrap().unwrap()
        ));

        let other = Index::create_in_ram(Schema::builder().build());
        let reader: IndexReader = other.reader().unwrap();
        assert!(matches!(
            tail.searcher(Some(&reader.searcher())),
            Err(TantivyError::SchemaError(_)),
        ));
    }
}
