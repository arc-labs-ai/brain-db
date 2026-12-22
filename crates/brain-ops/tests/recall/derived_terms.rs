//! Derived terms through the memory lexical lane: a reply that never names
//! its subject is found by a cue about that subject once its derivation's
//! names are filed beside its text, FORGET leaves none of them behind,
//! refiling replaces them, and a memory without derived terms ranks as its
//! text alone ranks it.

use brain_metadata::tables::lexical_postings::DerivedPostingsReader;
use brain_metadata::{lexical_key, source_derived_texts, LexicalIndexing, SubjectDataKeys};
use brain_planner::executor::ProcessLexicalAnalyzer;

use super::*;

const QUESTION_TURN: &str = "What kind of movie is it?";
const REPLY: &str = "It's a mix of drama and romance!";
const CUE: &str = "What genre is Joanna's first screenplay?";

/// A short exchange about Joanna's first screenplay whose reply never names
/// it, and a memory that names Joanna in its text.
struct Exchange {
    corpus: Corpus,
    reply: MemoryId,
    named: MemoryId,
    joanna: EntityId,
    /// The reply's facts about the screenplay.
    screenplay_facts: [StatementId; 2],
    /// Every memory with its text.
    texts: Vec<(MemoryId, String)>,
}

fn exchange() -> Exchange {
    let corpus = Corpus::new();
    let space = corpus.0.space;
    let mut texts = Vec::new();
    let mut seed = |text: String, session: u64| {
        let id = corpus.seed(&text, session);
        texts.push((id, text));
        id
    };
    seed("Joanna finished her first screenplay last month.".into(), 7);
    seed(QUESTION_TURN.into(), 8);
    let reply = seed(REPLY.into(), 8);
    let named = seed("Joanna went hiking with her dog.".into(), 9);
    seed("Her first hike of the year was short.".into(), 9);
    for index in 0..6 {
        seed(format!("A quiet afternoon at the lake, day {index}."), 10);
    }
    let db = redb::Database::open(corpus.0.paths.records()).unwrap();
    let txn = StatementWriteTransaction::begin(&db, None).unwrap();
    let joanna = corpus.entity(&txn, space, "Joanna", reply);
    let screenplay = corpus.entity(&txn, space, "first screenplay", reply);
    let genre = Corpus::predicate(&txn, corpus.scope(space), "genre");
    let recorded_at = Corpus::source(&txn, reply).ingested_at;
    let mut statement = Corpus::statement(screenplay, genre, reply, "drama", recorded_at, None);
    statement.kind = StatementKind::Attribute;
    let genre_fact = corpus.insert(&txn, &statement, reply);
    let wrote = Corpus::predicate(&txn, corpus.scope(space), "wrote");
    let mut authored = Corpus::statement(joanna, wrote, reply, "", recorded_at, None);
    authored.object = StatementObject::Entity(screenplay);
    let authored = corpus.insert(&txn, &authored, reply);
    txn.commit().unwrap();
    Exchange {
        corpus,
        reply,
        named,
        joanna,
        screenplay_facts: [genre_fact, authored],
        texts,
    }
}

impl Exchange {
    fn keys(&self) -> &Arc<brain_metadata::GenerationReadKeys> {
        self.corpus.0.published.read_keys(self.corpus.0.space)
    }

    /// Publish `memory`'s lexical change: file its derived terms as the
    /// records now state them. Returns the number of distinct terms filed.
    fn publish(&self, memory: MemoryId) -> usize {
        let corpus = &self.corpus;
        let db = redb::Database::open(corpus.0.paths.records()).unwrap();
        let scope = corpus.scope(corpus.0.space);
        let derived = source_derived_texts(
            &redb::ReadableDatabase::begin_read(&db).unwrap(),
            corpus.0.paths.identity(),
            scope,
            self.keys().as_ref(),
            memory,
        )
        .unwrap();
        let analyzer = ProcessLexicalAnalyzer;
        let keys: &dyn SubjectDataKeys = self.keys().as_ref();
        let txn = db.begin_write().unwrap();
        let filed = LexicalIndexing::new(&analyzer, keys)
            .file_derived(&txn, scope.namespace_id, scope.space(), &derived)
            .unwrap();
        txn.commit().unwrap();
        filed
    }

    /// The memories holding `term` among their derived terms.
    fn derived_holders(&self, term: &str) -> Vec<MemoryId> {
        let corpus = &self.corpus;
        let db = redb::Database::open(corpus.0.paths.records()).unwrap();
        let read = redb::ReadableDatabase::begin_read(&db).unwrap();
        let scope = corpus.scope(corpus.0.space);
        let keys: &dyn SubjectDataKeys = self.keys().as_ref();
        let key = lexical_key(&read, Some(keys), scope.namespace_id, scope.space()).unwrap();
        let mut analyzed = Vec::new();
        brain_metadata::LexicalAnalyzer::terms(&ProcessLexicalAnalyzer, term, &mut analyzed);
        let [term] = analyzed.as_slice() else {
            panic!("{term} is one term");
        };
        DerivedPostingsReader::open(&read)
            .unwrap()
            .term_postings(&key.digest(term))
            .unwrap()
            .map(|posting| posting.unwrap().0)
            .collect()
    }

    async fn frame(&self, cue: &str) -> RecallResponseFrame {
        self.corpus
            .recall(
                RecallRequest {
                    max_results: 10,
                    ..request(cue, "")
                },
                None,
            )
            .await
            .unwrap()
    }

    async fn lexical(&self, cue: &str) -> Vec<u128> {
        lane_sources(&self.frame(cue).await, RecallTraceLane::MemoryLexical)
    }

    fn text(&self, memory: u128) -> &str {
        &self
            .texts
            .iter()
            .find(|(id, _)| id.raw() == memory)
            .expect("a seeded memory")
            .1
    }

    /// The memory lexical lane's ranking of `frame`, by text, best first,
    /// leaving out the reply.
    fn lexical_order(&self, frame: &RecallResponseFrame) -> Vec<String> {
        let mut ranked: Vec<(u32, u128)> = multihop(frame)
            .ranks
            .iter()
            .flat_map(|section| &section.rows)
            .filter(|rank| rank.lane == Some(RecallTraceLane::MemoryLexical))
            .filter_map(|rank| Some((rank.raw_rank?, rank.memory_id)))
            .filter(|(_, memory)| *memory != self.reply.raw())
            .collect();
        ranked.sort_unstable();
        ranked
            .into_iter()
            .map(|(_, memory)| self.text(memory).to_owned())
            .collect()
    }

    /// Each returned memory's relevance judgement, by text, leaving out the
    /// reply.
    fn confidences(&self, frame: &RecallResponseFrame) -> Vec<(String, u32)> {
        let mut judged: Vec<(String, u32)> = frame
            .memories
            .iter()
            .filter(|hit| hit.memory_id != self.reply.raw())
            .map(|hit| {
                (
                    self.text(hit.memory_id).to_owned(),
                    hit.confidence.to_bits(),
                )
            })
            .collect();
        judged.sort();
        judged
    }
}

#[test]
fn an_elliptical_reply_is_found_by_a_cue_about_its_subject_once_its_derived_terms_are_filed() {
    run_in_glommio(|| async {
        let unfiled = exchange();
        let before = unfiled.lexical(CUE).await;
        assert!(
            !before.contains(&unfiled.reply.raw()),
            "the reply's own words never name the screenplay"
        );

        let exchange = exchange();
        assert!(exchange.publish(exchange.reply) > 0);
        assert_eq!(exchange.derived_holders("screenplay"), [exchange.reply]);
        assert!(
            exchange.derived_holders("mix").is_empty(),
            "a term the text holds is never derived"
        );

        let after = exchange.lexical(CUE).await;
        assert!(
            after.contains(&exchange.reply.raw()),
            "the reply's bound names match the cue"
        );
    });
}

#[test]
fn a_derived_match_ranks_below_a_memory_whose_text_names_the_same_subject() {
    run_in_glommio(|| async {
        let exchange = exchange();
        exchange.publish(exchange.reply);

        let ranked = exchange.lexical("Joanna").await;
        let position = |memory: MemoryId| {
            ranked
                .iter()
                .position(|id| *id == memory.raw())
                .unwrap_or_else(|| panic!("{memory:?} ranked"))
        };
        assert!(
            position(exchange.named) < position(exchange.reply),
            "a name in the text outranks the same name derived"
        );
    });
}

#[test]
fn forgetting_a_reply_leaves_no_derived_term_of_it_behind() {
    run_in_glommio(|| async {
        let exchange = exchange();
        exchange.publish(exchange.reply);
        assert_eq!(exchange.derived_holders("screenplay"), [exchange.reply]);
        assert_eq!(exchange.derived_holders("joanna"), [exchange.reply]);

        exchange.corpus.hard_forget(exchange.reply);

        for term in ["screenplay", "joanna"] {
            assert!(
                exchange.derived_holders(term).is_empty(),
                "{term} is no longer filed for the forgotten reply"
            );
        }
        assert_eq!(
            exchange.publish(exchange.reply),
            0,
            "a forgotten reply's publication files nothing"
        );
        assert!(!exchange.lexical(CUE).await.contains(&exchange.reply.raw()));
    });
}

#[test]
fn refiling_a_replys_derived_terms_replaces_the_names_its_facts_no_longer_bind() {
    run_in_glommio(|| async {
        let exchange = exchange();
        exchange.publish(exchange.reply);
        assert_eq!(exchange.derived_holders("screenplay"), [exchange.reply]);

        let corpus = &exchange.corpus;
        let space = corpus.0.space;
        let db = redb::Database::open(corpus.0.paths.records()).unwrap();
        let txn = StatementWriteTransaction::begin(&db, None).unwrap();
        for fact in exchange.screenplay_facts {
            statement_retract(&txn, fact, TombstoneReason::Retract, 100).unwrap();
        }
        let novel = corpus.entity(&txn, space, "debut novel", exchange.reply);
        let rewrote = Corpus::predicate(&txn, corpus.scope(space), "rewrote");
        let recorded_at = Corpus::source(&txn, exchange.reply).ingested_at;
        let mut statement = Corpus::statement(
            exchange.joanna,
            rewrote,
            exchange.reply,
            "",
            recorded_at,
            None,
        );
        statement.object = StatementObject::Entity(novel);
        corpus.insert(&txn, &statement, exchange.reply);
        txn.commit().unwrap();
        drop(db);

        exchange.publish(exchange.reply);
        assert_eq!(exchange.derived_holders("novel"), [exchange.reply]);
        assert_eq!(
            exchange.derived_holders("joanna"),
            [exchange.reply],
            "a name the facts still bind stays filed once"
        );
        assert!(
            exchange.derived_holders("screenplay").is_empty(),
            "a name no live fact of the reply binds is no longer filed"
        );
    });
}

#[test]
fn memories_without_derived_terms_rank_and_are_judged_as_their_text_alone_ranks_them() {
    run_in_glommio(|| async {
        let cue = "Joanna first screenplay hiking";
        let unfiled = exchange();
        let filed = exchange();
        assert!(filed.publish(filed.reply) > 0);

        let (without, with) = (unfiled.frame(cue).await, filed.frame(cue).await);
        assert!(
            lane_sources(&with, RecallTraceLane::MemoryLexical).contains(&filed.reply.raw()),
            "the reply's derived terms match the cue"
        );
        let order = unfiled.lexical_order(&without);
        assert!(order.len() >= 3, "the cue matches several texts: {order:?}");
        assert_eq!(
            order,
            filed.lexical_order(&with),
            "another memory's derived terms leave the text-only ranking unchanged"
        );
        let judged = |exchange: &Exchange, frame: &RecallResponseFrame| exchange.confidences(frame);
        let (before, after) = (judged(&unfiled, &without), judged(&filed, &with));
        for (text, confidence) in &before {
            if let Some((_, filed_confidence)) = after.iter().find(|(other, _)| other == text) {
                assert_eq!(confidence, filed_confidence, "{text} is judged by its text");
            }
        }
    });
}
