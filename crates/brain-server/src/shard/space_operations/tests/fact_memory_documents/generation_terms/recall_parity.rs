use brain_core::nodes::{Attachment, SourceContext, SourceContextParts, SourceIdentity};
use brain_index::tantivy_shard::{
    tokenizer::{lexical_query_terms, lexical_terms},
    LexicalCoverage, LexicalFrontier, SpaceLexical, TantivyLexicalRetriever,
};
use brain_index::{
    LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, RankedItemId, SpaceAddress,
};
use brain_metadata::tables::lexical_postings::{speaker_posting_members, GenerationTermError};
use brain_ops::index::text_indexer::memory::MemoryDocumentFields;
use brain_planner::executor::{RecallSnapshot, ResidentSpaceRecordsError};
use tantivy::schema::Value;

use super::*;

const SPEAKER: &str = "Dorothea Zimmermann";
const CAPTION: &str = "Espectroscopía cromática";
const BODY: &str = "Calibración del detector";

struct Oracle {
    lexical: Arc<SpaceLexical>,
    retriever: TantivyLexicalRetriever,
}

impl Oracle {
    fn new(fixture: &Fixture) -> Self {
        let generation = Arc::new(crate::shard::tantivy_recovery::GenerationLexical::new(
            fixture.stores.clone(),
            Arc::new(CustodyCache::new(Some(fixture.keys.clone()))),
            brain_core::bounds::SlotStoreBounds::for_machine(brain_core::bounds::active()),
        ));
        let indexes = lexical_indexes(generation.dirs());
        let lexical = indexes
            .get(SpaceAddress::new(fixture.namespace, fixture.first.space()))
            .unwrap();
        Self {
            lexical,
            retriever: TantivyLexicalRetriever::new(indexes),
        }
    }

    fn publish(&self, owner: &DocumentOwner, through: u64) -> BTreeSet<(MemoryId, String)> {
        let handle = &self.lexical.memory_text;
        let fields = MemoryDocumentFields::resolve(&handle.index).unwrap();
        let text = handle.index.schema().get_field("text").unwrap();
        let mut writer = handle
            .index
            .writer_with_num_threads(1, brain_ops::index::text_indexer::writer_heap::bytes())
            .unwrap();
        writer.delete_all_documents().unwrap();
        let mut memberships = BTreeSet::new();
        for (memory, published) in owner.live.borrow().iter() {
            let document = fields.document(published);
            let body = document.get_first(text).unwrap().as_str().unwrap();
            memberships.extend(lexical_terms(body).into_iter().map(|term| (*memory, term)));
            writer.add_document(document).unwrap();
        }
        handle
            .commit_memory(&mut writer, LexicalCoverage::Complete(through))
            .unwrap();
        memberships
    }

    fn search(
        &self,
        query: &LexicalQuery,
        documents: usize,
    ) -> (LexicalFrontier, BTreeSet<MemoryId>) {
        let result = self
            .retriever
            .retrieve_memory(
                self.lexical.space,
                self.lexical.identity(),
                query,
                &LexicalRetrieverConfig {
                    top_k: documents + 1,
                    min_score: Some(f32::MIN_POSITIVE),
                    ..Default::default()
                },
            )
            .unwrap();
        let (hits, frontier) = result.into_parts();
        let candidates: BTreeSet<_> = hits
            .iter()
            .map(|hit| match hit.id {
                RankedItemId::Memory(memory) => memory,
                id => panic!("memory search returned {id:?}"),
            })
            .collect();
        assert_eq!(hits.len(), candidates.len(), "one hit per logical document");
        (frontier.unwrap(), candidates)
    }

    fn holders(&self, terms: &[String]) -> Vec<u64> {
        self.retriever
            .memory_term_holders(self.lexical.space, self.lexical.identity(), terms)
            .unwrap()
    }
}

async fn snapshot(
    owner: &DocumentOwner,
    fixture: &Fixture,
) -> RecallSnapshot<brain_metadata::GenerationReadKeys> {
    let published = owner
        .owner
        .published(DocumentOwner::key(fixture), JobClass::Foreground, None)
        .await
        .unwrap();
    published
        .read()
        .unwrap()
        .records()
        .open_recall_snapshot(Arc::clone(published.keys()))
        .unwrap()
}

async fn encode_with_source(owner: &DocumentOwner, fixture: &Fixture, slot: u64) {
    let caller = owner.caller(fixture);
    let mut phase = fixture.memory_phase(fixture.first, &caller, slot, BODY, None);
    let Phase::UpsertMemory { source_context, .. } = &mut phase else {
        unreachable!("a fixture memory phase is an upsert");
    };
    if slot == 1 {
        *source_context = Some(
            SourceContext::new(
                SourceContextParts {
                    creator: Some(SourceIdentity::new(SPEAKER.into()).unwrap()),
                    attachments: vec![Attachment {
                        text: CAPTION.into(),
                        media_type: "image/jpeg".into(),
                    }],
                    created_at: None,
                    submitter: None,
                    audience: Vec::new(),
                    source: None,
                    lang: None,
                    region: None,
                    segments: Vec::new(),
                },
                BODY,
            )
            .unwrap(),
        );
    }
    let request = RequestId::from(caller.operation_key().unwrap());
    let intent = fixture.intent_for_phase(fixture.first, request, slot as u8, phase);
    owner
        .written(owner.owner.clone().persist_encode(caller, intent))
        .await;
}

fn body_query(text: &str) -> LexicalQuery {
    LexicalQuery {
        terms: lexical_query_terms(text),
        ..Default::default()
    }
}

async fn assert_recall_membership(oracle: &Oracle, owner: &DocumentOwner, fixture: &Fixture) {
    let snapshot = snapshot(owner, fixture).await;
    let phase = snapshot.records().phase();
    let applied = phase.frontier().unwrap().applied_lsn();
    let memberships = oracle.publish(owner, applied);
    let documents = owner.live.borrow().len();
    let (frontier, _) = oracle.search(&body_query(BODY), documents);
    let terms = snapshot
        .generation_terms_after_recount(
            frontier,
            memberships
                .iter()
                .map(|(memory, term)| (*memory, term.as_str())),
        )
        .unwrap();
    assert_eq!(terms.through(), Lsn(applied));

    let analyzed: BTreeSet<_> = memberships
        .iter()
        .map(|(_, term)| term.clone())
        .chain(lexical_terms(SPEAKER))
        .chain(lexical_terms(CAPTION))
        .chain(lexical_terms("unlisted"))
        .collect();
    let analyzed: Vec<_> = analyzed.into_iter().collect();
    for (term, holders) in analyzed.iter().zip(oracle.holders(&analyzed)) {
        assert_eq!(terms.document_frequency(term).unwrap(), holders, "{term}");
        let inverted = terms
            .memories(term)
            .unwrap()
            .collect::<Result<BTreeSet<_>, _>>()
            .unwrap();
        let forward: BTreeSet<_> = (1..=MEMORIES)
            .map(|slot| fixture.memory(slot))
            .filter(|&memory| terms.memory_holds(memory, term).unwrap())
            .collect();
        assert_eq!(inverted, forward, "{term}");
        assert_eq!(inverted.len() as u64, holders, "{term}");
    }

    let source = fixture.memory(1);
    let with_source: BTreeSet<_> = owner
        .live
        .borrow()
        .get(&source)
        .map(MemoryDocument::id)
        .into_iter()
        .collect();
    for cue in [
        BODY,
        CAPTION,
        SPEAKER,
        "govern observe",
        "observe cromática",
    ] {
        let (covered, expected) = oracle.search(&body_query(cue), documents);
        assert_eq!(covered, frontier);
        let mut candidates = BTreeSet::new();
        for term in lexical_terms(cue) {
            candidates.extend(
                terms
                    .memories(&term)
                    .unwrap()
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap(),
            );
        }
        assert_eq!(candidates, expected, "{cue}");
        if cue == CAPTION {
            assert_eq!(candidates, with_source);
        }
        if cue == SPEAKER {
            assert!(
                candidates.is_empty(),
                "a speaker name alone is no body match"
            );
        }
    }

    let speaker = brain_index::tantivy_shard::normalize_speaker_name(SPEAKER);
    let (covered, speaker_hits) = oracle.search(
        &LexicalQuery {
            speaker_cue: Some(SPEAKER.into()),
            ..Default::default()
        },
        documents,
    );
    assert_eq!(covered, frontier);
    let scope = phase.scope();
    let keys = lexical_key(
        phase.transaction(),
        Some(snapshot.keys().as_ref()),
        scope.namespace_id,
        scope.space(),
    )
    .unwrap();
    let speakers: BTreeSet<_> = speaker_posting_members(
        phase.transaction(),
        keys.id(),
        keys.speaker_digest(&speaker),
    )
    .unwrap()
    .unwrap()
    .into_iter()
    .collect();
    assert_eq!(speakers, speaker_hits);
    assert_eq!(speakers, with_source);
}

proptest! {
    // Each case runs a full records and Tantivy lifecycle.
    #![proptest_config(ProptestConfig::with_cases(8))]

    #[test]
    fn covered_memory_candidates_and_cue_holders_agree_with_tantivy_through_fact_and_memory_lifecycles(
        first_evidence in 1_u8..(1 << MEMORIES),
        other_evidence in 1_u8..(1 << MEMORIES),
        replacement_evidence in 1_u8..(1 << MEMORIES),
    ) {
        let fixture = Fixture::with_space_schema(&schema());
        run_on_shard(move || async move {
            let owner = DocumentOwner::start(&fixture);
            for slot in 1..=MEMORIES {
                encode_with_source(&owner, &fixture, slot).await;
            }
            let oracle = Oracle::new(&fixture);
            assert_recall_membership(&oracle, &owner, &fixture).await;
            let subject = owner.entity(&fixture, ":Person", "First scientist").await;
            let other = owner.entity(&fixture, ":Person", "Second scientist").await;
            let original = owner.claim(&fixture, subject, "govern", "first object", &memories_of(&fixture, first_evidence)).await;
            let unrelated = owner.claim(&fixture, other, "govern", "second object", &memories_of(&fixture, other_evidence)).await;
            assert_recall_membership(&oracle, &owner, &fixture).await;
            owner.supersede(&fixture, original, subject, "govern", "replacement", &memories_of(&fixture, replacement_evidence)).await;
            assert_recall_membership(&oracle, &owner, &fixture).await;
            owner.retract(&fixture, unrelated).await;
            assert_recall_membership(&oracle, &owner, &fixture).await;
            let memory = fixture.memory(1);
            assert!(matches!(
                owner.written(forget(&owner, &fixture, memory)).await,
                ResponseBody::Forget(result) if !result.was_already_forgotten
            ));
            assert_recall_membership(&oracle, &owner, &fixture).await;
            assert_eq!(
                owner.written(owner.owner.clone().restore_memory(NAMESPACE.into(), fixture.first.space(), memory)).await,
                brain_ops::AdminRestoreOutcome::Restored
            );
            assert_recall_membership(&oracle, &owner, &fixture).await;
            owner.stop().await;
        });
    }
}

#[test]
fn recall_admits_only_a_complete_recount_at_its_pinned_frontier() {
    let fixture = Fixture::with_space_schema(&schema());
    run_on_shard(move || async move {
        let owner = DocumentOwner::start(&fixture);
        encode_with_source(&owner, &fixture, 1).await;
        let oracle = Oracle::new(&fixture);
        let first = snapshot(&owner, &fixture).await;
        let applied = first.records().phase().frontier().unwrap().applied_lsn();
        let memberships = oracle.publish(&owner, applied);
        let (old, _) = oracle.search(&body_query(BODY), 1);
        let recount = || {
            memberships
                .iter()
                .map(|(memory, term)| (*memory, term.as_str()))
        };
        assert!(first.generation_terms_after_recount(old, recount()).is_ok());
        drop(first);

        owner.entity(&fixture, ":Person", "Uncited scientist").await;
        let later = snapshot(&owner, &fixture).await;
        let phase = later.records().phase();
        let applied = phase.frontier().unwrap().applied_lsn();
        assert!(applied > old.through_lsn());
        assert!(matches!(
            later.generation_terms_after_recount(old, recount()),
            Err(ResidentSpaceRecordsError::GenerationTermRecountFrontier)
        ));
        assert_eq!(oracle.publish(&owner, applied), memberships);
        let (current, _) = oracle.search(&body_query(BODY), 1);
        assert!(matches!(
            later.generation_terms_after_recount(current, recount().skip(1)),
            Err(ResidentSpaceRecordsError::GenerationTerms(
                GenerationTermError::RecountMismatch
            ))
        ));
        assert!(later
            .generation_terms_after_recount(current, recount())
            .is_ok());
        drop(later);
        owner.stop().await;
    });
}
