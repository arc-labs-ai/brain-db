//! How the owner answers a batch member its check refuses: a superseded
//! attempt answers stale and reloads, while the other members commit.

use brain_core::nodes::assertion_derivation::{
    DerivationAttemptContext, DerivationGeneration, DerivationKey,
};
use brain_workers::workers::{DerivationMemberOutcome, SpaceDerivationPort as _};

use super::super::adapters::SpaceDerivationAdapter;
use super::derivation::{encode, target};
use super::*;

/// `input`'s attempt holding a derivation generation the owner never
/// reserved for it: a superseded reservation.
fn superseded(input: &SpaceDerivationInput) -> SpaceDerivationInput {
    let active = input.active().unwrap();
    let attempt = active.attempt();
    let key = DerivationKey::new(
        attempt.key().memory_id(),
        DerivationGeneration::new(attempt.key().generation().get() + 1).unwrap(),
    )
    .unwrap();
    let superseded = DerivationAttemptContext::new(
        key,
        attempt.source_revision(),
        attempt.source_context().cloned(),
        attempt.ingested_at(),
        Arc::new(attempt.schema().clone()),
    )
    .unwrap();
    SpaceDerivationInput::new(
        superseded,
        Arc::clone(active.text()),
        NAMESPACE.into(),
        active.session_id(),
        active.kind(),
        active.subject(),
    )
}

#[test]
fn a_superseded_attempt_answers_stale_while_the_rest_of_its_batch_commits() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        for slot in 1..=3 {
            encode(&fixture, &owner, &drain, slot, slot + 1).await;
        }
        let first = target(&fixture, fixture.first);
        let mut members = Vec::new();
        for slot in 1..=3 {
            let mut inputs = owner
                .clone()
                .derivation_tracked_inputs(first, vec![fixture.memory(slot)])
                .await
                .unwrap();
            let input = inputs.pop().unwrap();
            let input = if slot == 1 { superseded(&input) } else { input };
            members.push(AssertionFixture::ORGANIZATION.member(&input));
        }
        let adapter = SpaceDerivationAdapter::new(owner.clone());
        let commit =
            glommio::spawn_local(async move { adapter.commit_batch(first, members).await });

        let message = drain.recv_async().await.unwrap();
        let [record] = message.records.as_slice() else {
            panic!("a derivation batch issues one WAL record");
        };
        let payload =
            brain_storage::wal::payload::SpaceDerivationPayload::decode(&record.payload).unwrap();
        let origins: Vec<_> = payload.entries().iter().map(|e| e.origin()).collect();
        assert_eq!(
            origins,
            [2, 3].map(|slot| {
                brain_storage::wal::payload::SpaceDerivationOrigin::Extraction {
                    memory_id: fixture.memory(slot),
                }
            }),
            "the superseded member is left out of the record"
        );
        deliver(message, &owner, Lsn(5));
        let outcomes = commit
            .await
            .expect("a superseded member never faults its batch");
        match outcomes.as_slice() {
            [DerivationMemberOutcome::Stale, DerivationMemberOutcome::Committed(second), DerivationMemberOutcome::Committed(third)] =>
            {
                assert_eq!(second.counts().statements, 1);
                assert_eq!(third.counts().statements, 1);
            }
            other => panic!("the superseded member reloads and the rest commit: {other:?}"),
        }

        let limit = NonZeroUsize::new(8).unwrap();
        let queued = owner.clone().derivation_inputs(first, limit).await.unwrap();
        let queued: Vec<_> = queued.iter().map(|input| input.memory_id()).collect();
        assert_eq!(
            queued,
            [fixture.memory(1)],
            "only the stale member stays queued"
        );

        let reloaded = AssertionFixture::ORGANIZATION
            .load(&owner, first, fixture.memory(1))
            .await;
        let adapter = SpaceDerivationAdapter::new(owner.clone());
        let commit =
            glommio::spawn_local(async move { adapter.commit_batch(first, vec![reloaded]).await });
        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(6));
        let outcomes = commit.await.unwrap();
        let [DerivationMemberOutcome::Committed(settled)] = outcomes.as_slice() else {
            panic!("the reloaded attempt commits once: {outcomes:?}");
        };
        assert_eq!(settled.counts().statements, 1);
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        assert!(owner
            .clone()
            .derivation_inputs(first, limit)
            .await
            .unwrap()
            .is_empty());
        assert_eq!(owner.watermark.load(), 6);
        owner.close().await;
    });
}
