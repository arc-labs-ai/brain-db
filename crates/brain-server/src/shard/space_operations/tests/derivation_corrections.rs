//! Extraction self-correction through the derivation port: the duplicate
//! search over a space's published generation, and the lexical documents a
//! retracting member removes.

use brain_core::{ExtractorId, StatementId, StatementKind, SubjectId};
use brain_metadata::entity::FuzzyVerdict;
use brain_metadata::{
    DerivationSettlement, DerivedEntity, DerivedGraph, DerivedNode, DerivedObject,
    DerivedRetraction, DerivedStatement, QualifiedName,
};
use brain_ops::index::text_indexer::{LexicalUpdates, StatementTextDispatcher, StatementTextOp};
use brain_workers::workers::{DerivationMemberOutcome, SpaceDerivationPortError};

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
    let commit = glommio::spawn_local(owner.clone().commit_derivations(target, vec![member]));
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

/// A member whose retraction tombstones an earlier member's claim removes
/// that claim's document from the space's lexical index.
#[test]
fn a_retraction_removes_the_retracted_statement_document() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (dispatcher, documents) = StatementTextDispatcher::channel(16);
        let (wal, drain) = channel_wal_sink();
        let owner = Arc::new(
            SpaceOperations::new(
                fixture.stores.clone(),
                Some(Arc::clone(&fixture.keys)),
                wal,
                RedbCommittedWatermark::new(),
            )
            .unwrap()
            .with_lexical_updates(LexicalUpdates::new(None, Some(Arc::new(dispatcher)))),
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
        assert!(
            documents.try_recv().is_err(),
            "a stated claim removes nothing"
        );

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
        let removed: Vec<StatementTextOp> = documents.try_iter().collect();
        let [StatementTextOp::Delete {
            namespace,
            space,
            id,
        }] = removed.as_slice()
        else {
            panic!("one document removed: {removed:?}");
        };
        assert_eq!(
            (*namespace, *space, *id),
            (fixture.namespace, fixture.first.space(), claim)
        );
        owner.close().await;
    });
}
