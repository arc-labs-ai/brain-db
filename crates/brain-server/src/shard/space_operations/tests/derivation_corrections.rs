//! Extraction self-correction through the derivation port: the duplicate
//! search over a space's published generation, and recall of retracted
//! statements at historical cutoffs.

use std::time::Instant;

use brain_core::{ExtractorId, StatementId, StatementKind, SubjectId};
use brain_index::{
    LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, LexicalScope, RankedItemId,
    TantivyLexicalRetriever,
};
use brain_metadata::entity::FuzzyVerdict;
use brain_metadata::tables::statement::OpenStatementRows;
use brain_metadata::{
    DerivationSettlement, DerivedEntity, DerivedGraph, DerivedNode, DerivedObject,
    DerivedRetraction, DerivedStatement, QualifiedName,
};
use brain_ops::index::text_indexer::{
    lexical_indexes, spawn_statement_text_indexer_local, CommitPolicy, LexicalUpdates,
    StatementTextDispatcher,
};
use brain_protocol::RetrieverNameWire;
use brain_workers::workers::{DerivationMemberOutcome, SpaceDerivationPortError};
use redb::ReadableTable;

use super::derivation::{encode, target};
use super::*;

const SUBJECT: [u8; 16] = [9; 16];

fn person(name: &str) -> DerivedEntity {
    DerivedEntity::new(
        EntityId::new(),
        QualifiedName::parse("brain:Person").unwrap(),
        name.into(),
        Vec::new(),
        0.9,
    )
    .unwrap()
}

fn works_at() -> QualifiedName {
    QualifiedName::parse("test:works_at").unwrap()
}

fn lookup(name: &str) -> (QualifiedName, String) {
    (QualifiedName::parse("brain:Person").unwrap(), name.into())
}

/// Commit one member's settlement at `lsn` and return its outcome.
async fn commit(
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    target: SpaceDerivationTarget,
    member: (MemoryId, DerivationSettlement),
    lsn: u64,
) -> DerivationMemberOutcome {
    let commit = glommio::spawn_local(owner.clone().commit_derivations(
        target,
        vec![with_attempt(member.0, member.1, {
            let key = SlotKey::new(target.namespace(), target.space()).unwrap();
            let (_, read) = owner
                .registry
                .acquire_read(key, owner.wait_until(None), None)
                .await
                .unwrap();
            read.records()
                .memory_get(member.0)
                .unwrap()
                .unwrap()
                .encoded_at_lsn
        })],
    ));
    let message = drain.recv_async().await.unwrap();
    deliver(message, owner, Lsn(lsn));
    let mut outcomes = commit.await.unwrap();
    assert_eq!(outcomes.len(), 1, "{outcomes:?}");
    outcomes.remove(0)
}

/// The search reads the published generation of its own space: an exact
/// name and a same-subject token subset attach to the one entity, an
/// unrelated surface decides nothing, and the sibling space holds nothing.
#[test]
fn candidates_attach_to_the_spaces_own_entity() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        encode(&fixture, &owner, &drain, 1, 1).await;
        let first = target(&fixture, fixture.first);
        let graph = DerivedGraph::new(vec![person("Priya Nair")], Vec::new(), Vec::new()).unwrap();
        let outcome = commit(
            &owner,
            &drain,
            first,
            (fixture.memory(1), DerivationSettlement::Graph(graph)),
            2,
        )
        .await;
        assert!(matches!(outcome, DerivationMemberOutcome::Committed(_)));

        let subject = SubjectId::from_bytes(SUBJECT);
        let lookups = vec![lookup("Priya Nair"), lookup("Priya"), lookup("Zed Quill")];
        let verdicts = owner
            .clone()
            .derivation_candidates(first, subject, lookups.clone())
            .await
            .unwrap();
        let [FuzzyVerdict::Attach(exact), FuzzyVerdict::Attach(subset), FuzzyVerdict::None] =
            verdicts.as_slice()
        else {
            panic!("exact and subset attach, the stranger decides nothing: {verdicts:?}");
        };
        assert_eq!(exact, subset);

        let sibling = target(&fixture, fixture.sibling);
        let verdicts = owner
            .clone()
            .derivation_candidates(sibling, subject, lookups)
            .await
            .unwrap();
        assert_eq!(
            verdicts,
            [FuzzyVerdict::None, FuzzyVerdict::None, FuzzyVerdict::None]
        );

        assert!(matches!(
            owner
                .clone()
                .derivation_candidates(first, subject, Vec::new())
                .await,
            Err(SpaceDerivationPortError::Refused(_))
        ));
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        owner.close().await;
    });
}

#[test]
fn a_retraction_preserves_the_statement_document_for_historical_recall() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let space = fixture.first.space();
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
            CommitPolicy::new(1, Duration::from_secs(60)),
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
        encode(&fixture, &owner, &drain, 1, 1).await;
        encode(&fixture, &owner, &drain, 2, 2).await;
        let first = target(&fixture, fixture.first);

        let claim = StatementId::new();
        let stated = DerivedGraph::new(
            vec![person("Priya Nair")],
            vec![DerivedStatement::new(
                claim,
                StatementKind::Fact,
                DerivedNode::Derived(0),
                works_at(),
                DerivedObject::Text("Google".into()),
                0.9,
                ExtractorId::from(1),
                false,
                None,
            )
            .unwrap()],
            Vec::new(),
        )
        .unwrap();
        let DerivationMemberOutcome::Committed(stated) = commit(
            &owner,
            &drain,
            first,
            (fixture.memory(1), DerivationSettlement::Graph(stated)),
            3,
        )
        .await
        else {
            panic!("the stating member commits");
        };
        assert_eq!(stated.counts().statements, 1);
        let [document] = stated
            .into_documents()
            .try_into()
            .expect("one statement document");
        assert_eq!(document.id, claim);

        let retracting = DerivedGraph::new(vec![person("Priya Nair")], Vec::new(), Vec::new())
            .unwrap()
            .with_retractions(vec![DerivedRetraction::new(
                DerivedNode::Derived(0),
                works_at(),
                DerivedObject::Text("google".into()),
            )
            .unwrap()])
            .unwrap();
        let DerivationMemberOutcome::Committed(retracted) = commit(
            &owner,
            &drain,
            first,
            (fixture.memory(2), DerivationSettlement::Graph(retracting)),
            4,
        )
        .await
        else {
            panic!("the retracting member commits");
        };
        assert_eq!(retracted.counts().retracted, 1);

        let retriever = Arc::new(TantivyLexicalRetriever::new(indexes));
        let postings = retriever
            .retrieve(
                fixture.namespace,
                &[space],
                &LexicalQuery {
                    terms: vec!["Google".into()],
                    ..Default::default()
                },
                LexicalScope::StatementText,
                &LexicalRetrieverConfig::default(),
            )
            .unwrap();
        assert_eq!(
            postings.len(),
            1,
            "retraction retains the statement posting"
        );
        assert_eq!(postings[0].id, RankedItemId::Statement(claim));
        shutdown.send(()).unwrap();
        indexer.await;

        let key = SlotKey::new(fixture.namespace, space).unwrap();
        let read = owner.published(key, None).await.unwrap().read().unwrap();
        let invalidated_at = read
            .records()
            .with_scoped_snapshot(unavailable, |txn, _| {
                let table = txn.open_statement_rows().unwrap();
                let row = table.get(&claim.to_bytes()).unwrap().unwrap().value();
                Ok(row.record_invalidated_at_unix_nanos.unwrap())
            })
            .unwrap();
        drop(read);

        let (index, writer) =
            brain_index::SharedHnsw::new(brain_index::IndexParams::default()).unwrap();
        let writer = Arc::new(brain_ops::RealWriterHandle::new(
            fixture.stores.clone(),
            writer,
        ));
        let executor = brain_planner::ExecutorContext::new(
            Arc::new(NativeFixtureEmbedder::default()),
            index,
            fixture.stores.clone(),
            writer,
        );
        let ctx = brain_ops::test_support::ops_context_for_tests(executor, fixture._root.path())
            .with_lexical_retriever(retriever);
        let caller = fixture.caller(fixture.first, Some(SubjectId::from_bytes(SUBJECT)));
        let mut request = super::isolation::recall_request(None);
        request.cue_text = "Google".into();
        request.as_of_record_time_unix_nanos = Some(invalidated_at - 1);
        let historical = Box::pin(owner.clone().recall(
            caller.clone(),
            request.clone(),
            brain_protocol::envelope::ServerRequestId(1),
            &ctx,
            Instant::now() + Duration::from_secs(3),
            &brain_telemetry::StageClock::start(),
            None,
        ))
        .await
        .unwrap();
        let hit = historical
            .memories
            .iter()
            .find(|hit| hit.memory_id == fixture.memory(1).raw())
            .expect("historical statement recall finds the source memory");
        assert!(hit
            .contributing_retrievers
            .contains(&RetrieverNameWire::Statement));
        assert_eq!(hit.matched_statements.len(), 1);
        assert!(hit.matched_statements[0].text.contains("Google"));

        request.as_of_record_time_unix_nanos = Some(invalidated_at);
        let current = Box::pin(owner.clone().recall(
            caller,
            request,
            brain_protocol::envelope::ServerRequestId(1),
            &ctx,
            Instant::now() + Duration::from_secs(3),
            &brain_telemetry::StageClock::start(),
            None,
        ))
        .await
        .unwrap();
        assert!(current.memories.iter().all(|hit| {
            hit.matched_statements.is_empty()
                && !hit
                    .contributing_retrievers
                    .contains(&RetrieverNameWire::Statement)
        }));
        owner.close().await;
    });
}
