//! A derivation commit publishes its statements lexically before it is
//! answered, and the space's lane is free again as soon as the statement
//! index commit is visible: the publication never waits for the statement
//! indexer's periodic commit.

use std::time::Instant;

use brain_index::{
    LexicalIndexes, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, LexicalScope,
    RankedItemId, TantivyLexicalRetriever,
};
use brain_ops::index::text_indexer::{
    lexical_indexes, spawn_statement_text_indexer_local, CommitPolicy, LexicalUpdates,
    StatementTextDispatcher,
};
use brain_workers::workers::DerivationMemberOutcome;

use super::derivation::{encode, target};
use super::*;

/// A space owner whose statement documents go to a live statement indexer
/// committing under `policy`.
struct LexicalOwner {
    owner: Arc<SpaceOperations>,
    drain: flume::Receiver<WalAppendMessage>,
    indexes: Arc<LexicalIndexes>,
    shutdown: flume::Sender<()>,
    indexer: glommio::Task<()>,
}

impl LexicalOwner {
    fn start(fixture: &Fixture, policy: CommitPolicy) -> Self {
        let generation_lexical = Arc::new(crate::shard::tantivy_recovery::GenerationLexical::new(
            fixture.stores.clone(),
            Arc::new(CustodyCache::new(Some(fixture.keys.clone()))),
            brain_core::bounds::SlotStoreBounds::for_machine(brain_core::bounds::active()),
        ));
        let indexes = lexical_indexes(generation_lexical.dirs());
        let (dispatcher, documents) = StatementTextDispatcher::channel(16);
        let (shutdown, stopping) = flume::bounded(1);
        let (_control, controls) = flume::bounded(1);
        let indexer = spawn_statement_text_indexer_local(
            Arc::clone(&indexes),
            documents,
            policy,
            stopping,
            controls,
        );
        let lexical = LexicalUpdates::new(None, Some(Arc::new(dispatcher)));
        let (wal, drain) = channel_wal_sink();
        let owner = Arc::new(
            SpaceOperations::new(
                fixture.stores.clone(),
                Some(Arc::clone(&fixture.keys)),
                wal,
                RedbCommittedWatermark::new(),
            )
            .unwrap()
            .with_lexical_updates(lexical),
        );
        Self {
            owner,
            drain,
            indexes,
            shutdown,
            indexer,
        }
    }

    /// Commit the person assertion of `slot`'s memory at `lsn`; the outcome
    /// and the time from the record's durability to the commit's answer.
    async fn commit(
        &self,
        fixture: &Fixture,
        slot: u64,
        lsn: u64,
    ) -> (DerivationMemberOutcome, Duration) {
        let first = target(fixture, fixture.first);
        let member = AssertionFixture::PERSON
            .load(&self.owner, first, fixture.memory(slot))
            .await;
        let commit =
            glommio::spawn_local(self.owner.clone().commit_derivations(first, vec![member]));
        let message = self.drain.recv_async().await.unwrap();
        let durable = Instant::now();
        deliver(message, &self.owner, Lsn(lsn));
        let mut outcomes = commit.await.unwrap();
        let answered = durable.elapsed();
        assert_eq!(outcomes.len(), 1, "{outcomes:?}");
        (outcomes.remove(0), answered)
    }

    /// Statement postings matching the person assertion's object.
    fn statement_hits(&self, fixture: &Fixture) -> Vec<RankedItemId> {
        TantivyLexicalRetriever::new(Arc::clone(&self.indexes))
            .retrieve(
                fixture.namespace,
                &[fixture.first.space()],
                &LexicalQuery {
                    terms: vec!["Google".into()],
                    ..Default::default()
                },
                LexicalScope::StatementText,
                &LexicalRetrieverConfig::default(),
            )
            .unwrap()
            .into_iter()
            .map(|hit| hit.id)
            .collect()
    }

    async fn stop(self) {
        self.shutdown.send(()).unwrap();
        self.indexer.await;
        self.owner.close().await;
    }
}

fn committed_statement(outcome: DerivationMemberOutcome) -> brain_core::StatementId {
    let DerivationMemberOutcome::Committed(committed) = outcome else {
        panic!("the person assertion commits");
    };
    let [document] = committed
        .into_documents()
        .try_into()
        .expect("one statement document");
    document.id
}

/// The statement indexer's periodic commit is far beyond the bound: a
/// derivation commit is answered, with its statement already searchable, as
/// soon as its own publication is committed and visible.
#[test]
fn derivation_commit_is_answered_once_its_statement_is_searchable() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let lexical =
            LexicalOwner::start(&fixture, CommitPolicy::new(256, Duration::from_secs(60)));
        encode(&fixture, &lexical.owner, &lexical.drain, 1, 2).await;
        assert!(lexical.statement_hits(&fixture).is_empty());

        let committed = glommio::timer::timeout(Duration::from_secs(3), async {
            Ok(lexical.commit(&fixture, 1, 3).await)
        })
        .await
        .expect("a derivation commit waited for the statement indexer's periodic commit");
        let statement = committed_statement(committed.0);
        assert_eq!(
            lexical.statement_hits(&fixture),
            vec![RankedItemId::Statement(statement)],
            "the answered statement is searchable"
        );
        lexical.stop().await;
    });
}

/// Deployment commit policy. Each derivation commit holds the space's lane
/// from its record's durability to its answer; the samples are printed for
/// the measurement record and every one stays well under the indexer's
/// periodic commit interval.
#[test]
fn derivation_commit_holds_the_lane_only_for_its_own_publication() {
    const COMMITS: u64 = 6;
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::default();
        let interval = policy.interval;
        let lexical = LexicalOwner::start(&fixture, policy);
        let mut samples = Vec::new();
        let mut statements = Vec::new();
        for slot in 1..=COMMITS {
            encode(&fixture, &lexical.owner, &lexical.drain, slot, slot * 2).await;
            let (outcome, held) = lexical.commit(&fixture, slot, slot * 2 + 1).await;
            statements.push(committed_statement(outcome));
            samples.push(held);
            let hits = lexical.statement_hits(&fixture);
            assert!(
                statements
                    .iter()
                    .all(|statement| hits.contains(&RankedItemId::Statement(*statement))),
                "every answered statement is searchable"
            );
        }
        let mut sorted = samples.clone();
        sorted.sort();
        println!(
            "derivation commit lane hold ms: samples={:?} p50={} max={}",
            samples.iter().map(Duration::as_millis).collect::<Vec<_>>(),
            sorted[sorted.len() / 2].as_millis(),
            sorted[sorted.len() - 1].as_millis(),
        );
        assert!(
            sorted[sorted.len() - 1] < interval / 4,
            "a derivation commit held the lane for {:?}",
            sorted[sorted.len() - 1]
        );
        lexical.stop().await;
    });
}
