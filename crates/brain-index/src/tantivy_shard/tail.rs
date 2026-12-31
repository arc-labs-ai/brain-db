//! The statement documents one records snapshot holds: the documents
//! published when it opened, and the unpublished overlay its pending changes
//! project.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashSet};
use std::sync::{Arc, OnceLock};

use brain_core::{MemoryId, StatementId};
use tantivy::collector::{Collector, SegmentCollector};
use tantivy::directory::RamDirectory;
use tantivy::query::{BooleanQuery, ConstScoreQuery, Occur, Query, QueryClone, TermQuery, Weight};
use tantivy::schema::{Field, IndexRecordOption, Schema, Value};
use tantivy::tokenizer::TokenizerManager;
use tantivy::{
    DocAddress, DocId, Document, Index, IndexReader, ReloadPolicy, Searcher, SegmentReader,
    TantivyDocument, TantivyError, Term,
};
use thiserror::Error;

use super::{build_analyzer, statements_schema, BRAIN_TOKENIZER_NAME};
use crate::LexicalGenerationIdentity;

/// The statement documents published in one generation when a records
/// snapshot opened: every publication acknowledged before it opened, and no
/// commit that began after it. `None` documents when the generation had no
/// statement index.
#[derive(Clone)]
pub struct PublishedStatements {
    identity: LexicalGenerationIdentity,
    searcher: Option<Searcher>,
}

impl PublishedStatements {
    #[must_use]
    pub fn new(identity: LexicalGenerationIdentity, searcher: Option<Searcher>) -> Self {
        Self { identity, searcher }
    }

    #[must_use]
    pub const fn identity(&self) -> LexicalGenerationIdentity {
        self.identity
    }

    #[must_use]
    pub fn searcher(&self) -> Option<&Searcher> {
        self.searcher.as_ref()
    }
}

/// The current documents and published subjects they replace in one generation.
/// A shadow with no replacement represents a removal. A tail is searched only
/// once pinned beside the documents published when its snapshot opened
/// ([`StatementTail::with_published`]).
#[derive(Default)]
pub struct StatementTail {
    identity: Option<LexicalGenerationIdentity>,
    documents: Option<Arc<[TantivyDocument]>>,
    removed_sources: HashSet<MemoryId>,
    shadowed_facts: HashSet<StatementId>,
    text_bytes: usize,
    searcher: OnceLock<TailSearchIndex>,
}

/// A statement tail pinned beside the documents published when the records
/// snapshot it was read from opened: the only input a statement search
/// accepts. Both belong to one generation.
pub struct PinnedStatementTail {
    tail: StatementTail,
    published: PublishedStatements,
}

impl PinnedStatementTail {
    /// The generation the tail and its published documents belong to.
    #[must_use]
    pub const fn identity(&self) -> LexicalGenerationIdentity {
        self.published.identity
    }

    #[must_use]
    pub fn tail(&self) -> &StatementTail {
        &self.tail
    }

    #[must_use]
    pub fn published(&self) -> &PublishedStatements {
        &self.published
    }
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
    #[error("published statements belong to a different generation than the tail")]
    OtherGeneration,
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

    /// Pin this tail beside `published`, the documents published when the
    /// snapshot it was read from opened. A tail of another generation is
    /// refused.
    pub fn with_published(
        self,
        published: PublishedStatements,
    ) -> Result<PinnedStatementTail, StatementTailError> {
        if self
            .identity
            .is_some_and(|identity| identity != published.identity)
        {
            return Err(StatementTailError::OtherGeneration);
        }
        Ok(PinnedStatementTail {
            tail: self,
            published,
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

/// A statement search over the documents one recall's snapshot holds: the
/// published documents the tail does not shadow and the tail's documents.
pub struct StatementSearch<'a> {
    live: Option<&'a Searcher>,
    tail: Option<&'a Searcher>,
    shadows: ConstScoreQuery,
}

impl<'a> StatementSearch<'a> {
    pub fn new(pinned: &'a PinnedStatementTail) -> tantivy::Result<Self> {
        let live = pinned.published.searcher();
        let tail = &pinned.tail;
        let tail_searcher = tail.searcher(live)?;
        let schema = match (live, tail_searcher) {
            (Some(searcher), _) | (None, Some(searcher)) => searcher.schema().clone(),
            (None, None) => statements_schema(),
        };
        Ok(Self {
            live,
            tail: tail_searcher,
            shadows: tail.shadow_query(&schema),
        })
    }

    /// The searcher a query over this search is built against.
    #[must_use]
    pub fn searcher(&self) -> Option<&'a Searcher> {
        self.live.or(self.tail)
    }

    /// The best `limit` documents that hold at least one of `terms` and
    /// match every filter, best first. A document scores the sum, over the
    /// terms it holds, of each term's inverse document frequency among the
    /// search's documents; how often a document repeats a term and how long
    /// it is do not count. Equal scores order by document id. Every score is
    /// a function of the search's documents alone, never of how publication
    /// has laid them out in segments.
    pub fn search(
        &self,
        terms: Vec<Box<dyn Query>>,
        filters: Vec<(Occur, Box<dyn Query>)>,
        id: Field,
        limit: usize,
    ) -> tantivy::Result<Vec<(f32, DocAddress, &Searcher)>> {
        let documents = self.documents()?;
        let mut held = Vec::with_capacity(terms.len());
        for term in terms {
            let frequency = self.count(term.as_ref())?;
            if frequency == 0 {
                continue;
            }
            let weight = inverse_document_frequency(documents, frequency);
            held.push((
                Occur::Should,
                Box::new(ConstScoreQuery::new(term, weight)) as Box<dyn Query>,
            ));
        }
        if held.is_empty() {
            return Ok(Vec::new());
        }
        let mut clauses = vec![(
            Occur::Must,
            Box::new(BooleanQuery::new(held)) as Box<dyn Query>,
        )];
        clauses.extend(filters);
        let query = BooleanQuery::new(clauses);
        let mut hits = Vec::new();
        if let Some(live) = self.live {
            let published = BooleanQuery::new(vec![
                (Occur::Must, query.box_clone()),
                (Occur::MustNot, Box::new(self.shadows.clone())),
            ]);
            hits = collect(live, &published, id, limit)?;
        }
        if let Some(tail) = self.tail {
            hits.extend(collect(tail, &query, id, limit)?);
        }
        hits.sort_unstable_by_key(|hit| Reverse(hit.0));
        hits.truncate(limit);
        Ok(hits
            .into_iter()
            .map(|(key, address, searcher)| (key.score, address, searcher))
            .collect())
    }

    /// How many documents the search answers for: the published documents
    /// that are neither deleted nor shadowed, and the tail's.
    fn documents(&self) -> tantivy::Result<u64> {
        let mut count = 0;
        if let Some(live) = self.live {
            count += live.num_docs() - self.shadows.count(live)? as u64;
        }
        if let Some(tail) = self.tail {
            count += tail.num_docs();
        }
        Ok(count)
    }

    /// How many of the search's documents match `query`.
    fn count(&self, query: &dyn Query) -> tantivy::Result<u64> {
        let mut count = 0;
        if let Some(live) = self.live {
            let published = BooleanQuery::new(vec![
                (Occur::Must, query.box_clone()),
                (Occur::MustNot, Box::new(self.shadows.clone())),
            ]);
            count += published.count(live)? as u64;
        }
        if let Some(tail) = self.tail {
            count += query.count(tail)? as u64;
        }
        Ok(count)
    }
}

/// The BM25 inverse document frequency of a term `frequency` of `documents`
/// documents hold.
fn inverse_document_frequency(documents: u64, frequency: u64) -> f32 {
    let (documents, frequency) = (documents as f64, frequency as f64);
    (1.0 + (documents - frequency + 0.5) / (frequency + 0.5)).ln() as f32
}

fn collect<'b>(
    searcher: &'b Searcher,
    query: &dyn Query,
    id: Field,
    limit: usize,
) -> tantivy::Result<Vec<(HitKey, DocAddress, &'b Searcher)>> {
    let hits = searcher.search(
        query,
        &StatementTopDocs {
            searcher,
            id,
            limit,
        },
    )?;
    Ok(hits
        .into_iter()
        .map(|(key, address)| (key, address, searcher))
        .collect())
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

    fn identity() -> LexicalGenerationIdentity {
        LexicalGenerationIdentity::new([1; 16], [2; 16], [3; 16]).unwrap()
    }

    fn fact(id: u8, text: &str) -> TantivyDocument {
        let schema = statements_schema();
        let mut document = TantivyDocument::default();
        document.add_u64(schema.get_field("document_kind").unwrap(), 0);
        document.add_bytes(schema.get_field("statement_id").unwrap(), &[id; 16]);
        document.add_text(schema.get_field("object_text").unwrap(), text);
        document
    }

    /// Commits each batch as its own segment, deleting the facts in `deleted`
    /// after the last one, with merges off.
    fn published(batches: &[Vec<TantivyDocument>], deleted: &[u8]) -> Searcher {
        let schema = statements_schema();
        let index = Index::create_in_ram(schema.clone());
        let mut writer = index.writer_with_num_threads(1, 15_000_000).unwrap();
        writer.set_merge_policy(Box::new(tantivy::indexer::NoMergePolicy));
        for batch in batches {
            for document in batch {
                writer.add_document(document.clone()).unwrap();
            }
            writer.commit().unwrap();
        }
        let id = schema.get_field("statement_id").unwrap();
        for &deleted in deleted {
            writer.delete_term(Term::from_field_bytes(id, &[deleted; 16]));
        }
        writer.commit().unwrap();
        let reader: IndexReader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()
            .unwrap();
        reader.searcher()
    }

    fn ranked(live: &Searcher, tail: StatementTail) -> Vec<(u32, [u8; 16])> {
        let published = PublishedStatements::new(identity(), Some(live.clone()));
        let pinned = tail.with_published(published).unwrap();
        let search = StatementSearch::new(&pinned).unwrap();
        let schema = live.schema();
        let id = schema.get_field("statement_id").unwrap();
        let parser = tantivy::query::QueryParser::for_index(
            live.index(),
            vec![schema.get_field("object_text").unwrap()],
        );
        let terms = ["harbor", "ferry", "schedule"]
            .map(|term| parser.parse_query(term).unwrap())
            .into();
        search
            .search(terms, Vec::new(), id, 10)
            .unwrap()
            .into_iter()
            .map(|(score, address, searcher)| {
                let document: TantivyDocument = searcher.doc(address).unwrap();
                let bytes = document.get_first(id).unwrap().as_bytes().unwrap();
                (score.to_bits(), bytes.try_into().unwrap())
            })
            .collect()
    }

    /// The same statement documents score and rank the same whether
    /// publication has caught up with them in one segment, or still holds an
    /// outdated version that the tail replaces, a removed document awaiting a
    /// merge and a second segment.
    #[test]
    fn statement_scores_are_a_function_of_the_documents_not_of_publication() {
        let current = [
            fact(1, "harbor ferry schedule for the north pier"),
            fact(2, "harbor ferry"),
            fact(3, "ferry tickets"),
            fact(4, "orchard harvest"),
        ];
        let caught_up = published(&[current.to_vec()], &[]);
        let expected = ranked(&caught_up, StatementTail::default());
        assert_eq!(expected.len(), 3);

        let lagging = published(
            &[
                vec![
                    fact(1, "harbor"),
                    current[1].clone(),
                    fact(5, "ferry ferry harbor schedule schedule"),
                ],
                vec![current[2].clone(), current[3].clone()],
            ],
            &[5],
        );
        let tail = StatementTail::new(
            identity(),
            vec![current[0].clone()],
            HashSet::new(),
            [StatementId::from([1; 16])].into(),
        )
        .unwrap();
        assert_eq!(ranked(&lagging, tail), expected);
    }
}
