//! How the owner answers a batch member its check refuses: a superseded
//! attempt answers stale and reloads, while the other members commit.

use brain_core::nodes::assertion_derivation::{
    DerivationAttemptContext, DerivationGeneration, DerivationKey,
};
use brain_workers::workers::{
    DerivationMemberOutcome, SpaceDerivationPort as _, SpaceDerivationPortError,
};

use super::super::adapters::SpaceDerivationAdapter;
use super::derivation::{commit_alone, commit_until_settled, encode, target};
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
        for slot in 1..=4 {
            encode(&fixture, &owner, &drain, slot, slot + 1).await;
        }
        commit_alone(&fixture, &owner, &drain, 4, 6).await;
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
            members.push(AssertionFixture::unrelated(slot).member(&input));
        }
        let (outcomes, _, next) = commit_until_settled(&owner, &drain, first, members, 7).await;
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

        let reloaded = AssertionFixture::unrelated(1)
            .load(&owner, first, fixture.memory(1))
            .await;
        let adapter = SpaceDerivationAdapter::new(owner.clone());
        let commit = glommio::spawn_local(async move {
            adapter
                .commit_batch(
                    first,
                    vec![reloaded],
                    brain_workers::workers::CommitGate::default(),
                )
                .await
        });
        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(next));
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
        assert_eq!(owner.watermark.load(), next);
        owner.close().await;
    });
}

/// A batch arriving once the owner is closing is refused as the owner's
/// shutdown, typed apart from a fault, with every member handed back
/// untaken and its memory still queued.
#[test]
fn a_closing_owner_refuses_a_batch_as_shutdown_and_hands_its_members_back() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        encode(&fixture, &owner, &drain, 1, 2).await;
        let first = target(&fixture, fixture.first);
        let member = AssertionFixture::PERSON
            .load(&owner, first, fixture.memory(1))
            .await;
        owner.clone().close().await;

        let refusal = owner
            .clone()
            .commit_derivations(
                first,
                vec![member],
                brain_workers::workers::CommitGate::default(),
            )
            .await
            .unwrap_err();
        let (error, untaken) = refusal.into_parts();
        assert!(
            matches!(error, SpaceDerivationPortError::OwnerClosing),
            "{error:?}"
        );
        assert_eq!(
            untaken
                .iter()
                .map(|member| member.memory_id())
                .collect::<Vec<_>>(),
            [fixture.memory(1)]
        );
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
    });
}
