use std::num::NonZeroUsize;

use brain_metadata::BuildStep;
use brain_planner::executor::{TermSummaryInstall, TermSummaryState};
use brain_storage::NamespaceUuid;

use super::super::erasure::SpaceSubjectEraseOutcome;
use super::super::term_summary_build::{TermSummaryBuild, TermSummaryBuilds};
use super::derivation::encode;
use super::*;

const ERASED_SUBJECT: SubjectId = SubjectId::from_bytes([0x41; 16]);

async fn encode_as(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    subject: Option<SubjectId>,
    slot: u64,
    text: &str,
) {
    let caller = fixture.caller(fixture.first, subject);
    let request = RequestId::from([slot as u8; 16]);
    let phase = fixture.memory_phase(fixture.first, &caller, slot, text, None);
    let intent = fixture.intent_for_phase(fixture.first, request, slot as u8, phase);
    let task = glommio::spawn_local(owner.clone().persist_encode(caller, intent));
    let message = drain.recv_async().await.unwrap();
    expect_payload(&message, fixture.first);
    deliver(message, owner, Lsn(slot));
    task.await.unwrap();
}

async fn erase(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    lsn: u64,
) {
    let request = RequestId::from([lsn as u8; 16]);
    let task = glommio::spawn_local(owner.clone().erase_space_subject(
        fixture.namespace,
        fixture.first.space(),
        ERASED_SUBJECT,
        request,
    ));
    let message = drain.recv_async().await.unwrap();
    let [record] = message.records.as_slice() else {
        panic!("a subject erasure issues one WAL record");
    };
    assert_eq!(record.kind, WalRecordKind::SpaceSubjectErase);
    deliver(message, owner, Lsn(lsn));
    let SpaceSubjectEraseOutcome::Erased(erasure) = task.await.unwrap() else {
        panic!("the subject erasure did not complete");
    };
    assert_eq!(erasure.memories(), 1);
}

async fn ready(owner: &Arc<SpaceOperations>, read: &SlotRead) {
    // Matches the memory ANN fixture's one-second polling budget.
    for _ in 0..1_000 {
        if read.records().term_summary_state() == TermSummaryState::Ready {
            if let Some(_seat) = owner.admit_term_summary_build(read.records().identity()) {
                return;
            }
        }
        glommio::timer::sleep(Duration::from_millis(1)).await;
    }
    panic!("the term summary build did not settle ready");
}

fn published(fixture: &Fixture, owner: &SpaceOperations) -> (SlotKey, SlotRead) {
    let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
    (key, owner.registry.resident(key).unwrap().read().unwrap())
}

#[test]
fn a_wanted_term_summary_is_built_in_the_background_and_serves_planning() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        encode(&fixture, &owner, &drain, 1, 1).await;
        encode(&fixture, &owner, &drain, 2, 2).await;
        encode_as(&fixture, &owner, &drain, None, 3, "Orchards bear fruit.").await;
        let (key, read) = published(&fixture, &owner);
        planning_builds_settled(&owner, key).await;
        let threads = owner.term_summary_builds.build_threads().len();

        owner.start_term_summary_build(key);
        assert_eq!(
            read.records().term_summary_state(),
            TermSummaryState::Absent
        );
        assert_eq!(owner.term_summary_builds.build_threads().len(), threads);
        assert!(owner
            .admit_term_summary_build(read.records().identity())
            .is_some());
        let before = read.records().planning_stats("Springfield").unwrap();
        assert_eq!(
            read.records().term_summary_state(),
            TermSummaryState::Wanted
        );
        assert_eq!(before.lexical_postings(), Some(3));
        assert_eq!(before.lexical_estimate().current_rows(), None);

        owner.start_term_summary_build(key);
        ready(&owner, &read).await;
        let after = read.records().planning_stats("Springfield").unwrap();
        assert_eq!(after.lexical_postings(), Some(2));
        assert_eq!(after.lexical_estimate().current_rows(), Some(2));
        drop(read);
        owner.close().await;
    });
}

#[test]
fn a_write_between_build_start_and_install_is_covered_by_slack() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        encode(&fixture, &owner, &drain, 1, 1).await;
        let (key, read) = published(&fixture, &owner);
        let records = Arc::clone(owner.registry.resident(key).unwrap().records());
        let build = TermSummaryBuild::for_generation(&owner, key, &records).unwrap();
        read.records().planning_stats("orchards").unwrap();
        let mut job = build.begin().await.unwrap();
        assert_eq!(
            read.records().term_summary_state(),
            TermSummaryState::Building
        );

        encode_as(&fixture, &owner, &drain, None, 2, "Orchards bear fruit.").await;
        loop {
            let (next, step) = build.step(job).await;
            job = next;
            if step.unwrap() == BuildStep::Done {
                break;
            }
        }
        let finished = build.finish(job).await.unwrap();
        assert_eq!(
            build.install(finished).await.unwrap(),
            TermSummaryInstall::Installed
        );
        let estimate = read.records().planning_stats("orchards").unwrap();
        assert!(estimate.lexical_postings().unwrap() >= 1);
        assert!(estimate.lexical_estimate().current_rows().unwrap() >= 1);
        drop(records);
        drop(read);
        owner.close().await;
    });
}

#[test]
fn an_erased_subject_leaves_no_term_count_behind() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        encode_as(
            &fixture,
            &owner,
            &drain,
            Some(ERASED_SUBJECT),
            1,
            "Orchards bear fruit.",
        )
        .await;
        encode(&fixture, &owner, &drain, 2, 2).await;
        let (key, read) = published(&fixture, &owner);
        read.records().planning_stats("orchards").unwrap();
        owner.start_term_summary_build(key);
        ready(&owner, &read).await;
        assert_eq!(
            read.records()
                .planning_stats("orchards")
                .unwrap()
                .lexical_postings(),
            Some(1)
        );

        erase(&fixture, &owner, &drain, 3).await;
        // The summary is rebuilding, or its background rebuild has already
        // counted the space without the erased subject's rows.
        let state = read.records().term_summary_state();
        let rows = read
            .records()
            .planning_stats("orchards")
            .unwrap()
            .lexical_estimate()
            .current_rows();
        assert!(
            matches!(state, TermSummaryState::Wanted | TermSummaryState::Building)
                || rows == Some(0),
            "after the erasure the summary serves {rows:?} orchard rows in state {state:?}"
        );
        ready(&owner, &read).await;

        let after = read.records().planning_stats("orchards").unwrap();
        assert_eq!(read.records().planning_counts().documents(), 1);
        assert_eq!(after.lexical_postings(), Some(0));
        assert_eq!(after.lexical_estimate().current_rows(), Some(0));
        drop(read);
        owner.close().await;
    });
}

#[test]
fn term_summary_builds_never_run_on_the_shard_executor() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let shard_thread = std::thread::current().id();
        let (owner, drain) = fixture.owner();
        encode(&fixture, &owner, &drain, 1, 1).await;
        let (key, read) = published(&fixture, &owner);
        read.records().planning_stats("Springfield").unwrap();
        owner.start_term_summary_build(key);
        ready(&owner, &read).await;

        let threads = owner.term_summary_builds.build_threads();
        // Begin, at least one scan step, finish and install each use a worker.
        assert!(threads.len() >= 4);
        assert!(!threads.contains(&shard_thread));
        drop(read);
        owner.close().await;
    });
}

#[test]
fn a_build_turned_away_at_the_seat_limit_runs_once_a_seat_frees() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        encode(&fixture, &owner, &drain, 1, 1).await;
        encode(&fixture, &owner, &drain, 2, 2).await;
        let (key, read) = published(&fixture, &owner);
        planning_builds_settled(&owner, key).await;
        read.records().planning_stats("Springfield").unwrap();

        let namespace = NamespaceUuid::allocate();
        let seats: Vec<_> = (0..owner.term_summary_builds.limit().get())
            .map(|_| {
                let identity =
                    SpaceIdentity::new(namespace, key.space(), uuid::Uuid::new_v4()).unwrap();
                owner.admit_term_summary_build(identity).unwrap()
            })
            .collect();

        owner.start_term_summary_build(key);
        glommio::timer::sleep(Duration::from_millis(5)).await;
        assert_eq!(
            read.records().term_summary_state(),
            TermSummaryState::Wanted
        );
        assert_eq!(owner.term_summary_builds.pending_len(), 1);

        drop(seats);
        ready(&owner, &read).await;
        assert_eq!(owner.term_summary_builds.pending_len(), 0);
        drop(read);
        owner.close().await;
    });
}

#[test]
fn a_shard_runs_at_most_its_build_limit_at_once_and_one_per_generation() {
    let builds = Arc::new(TermSummaryBuilds::new(NonZeroUsize::MIN));
    let namespace = NamespaceUuid::allocate();
    let space = SpaceId(uuid::Uuid::new_v4());
    let next_generation = || SpaceIdentity::new(namespace, space, uuid::Uuid::new_v4()).unwrap();
    let first = next_generation();
    let seat = builds.admit(first).unwrap();
    assert!(builds.admit(first).is_none());

    let others: Vec<_> = (1..builds.limit().get())
        .map(|_| builds.admit(next_generation()).unwrap())
        .collect();
    let extra = next_generation();
    assert!(builds.admit(extra).is_none());

    drop(seat);
    assert!(builds.admit(extra).is_some());
    drop(others);
    assert!(builds.admit(first).is_some());
}

#[test]
fn pending_builds_hold_each_generation_once_and_never_more_than_the_resident_bound() {
    let builds = Arc::new(TermSummaryBuilds::new(NonZeroUsize::new(2).unwrap()));
    let namespace = NamespaceUuid::allocate();
    let entry = || {
        let space = SpaceId(uuid::Uuid::new_v4());
        let key = SlotKey::new(NamespaceId(1), space).unwrap();
        let identity = SpaceIdentity::new(namespace, space, uuid::Uuid::new_v4()).unwrap();
        (key, identity)
    };
    let (first_key, first) = entry();
    let (second_key, second) = entry();
    let (third_key, third) = entry();

    builds.queue(first_key, first, |_, _| true);
    builds.queue(first_key, first, |_, _| true);
    assert_eq!(builds.pending_len(), 1);
    builds.queue(second_key, second, |_, _| true);
    assert_eq!(builds.pending_len(), 2);
    builds.queue(third_key, third, |_, _| true);
    assert_eq!(builds.pending_len(), 2);
    builds.queue(third_key, third, |_, identity| identity != first);
    assert_eq!(builds.pending_len(), 2);

    let mut seats: Vec<_> = (0..builds.limit().get())
        .map(|_| builds.admit(entry().1).unwrap())
        .collect();
    assert_eq!(builds.take_next(), None);
    drop(seats.pop().unwrap());
    assert_eq!(builds.take_next(), Some(second_key));
    assert_eq!(builds.take_next(), Some(third_key));
    assert_eq!(builds.take_next(), None);
}

#[test]
fn closing_the_owner_waits_for_every_running_planning_build_to_end() {
    use futures_lite::future::poll_once;

    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        encode(&fixture, &owner, &drain, 1, 1).await;
        let (key, read) = published(&fixture, &owner);
        planning_builds_settled(&owner, key).await;
        let running = owner
            .admit_term_summary_build(read.records().identity())
            .unwrap();
        drop(read);

        let mut closing = std::pin::pin!(Arc::clone(&owner).close());
        for _ in 0..64 {
            assert!(
                poll_once(closing.as_mut()).await.is_none(),
                "close returned while a planning build still ran"
            );
            glommio::timer::sleep(Duration::from_millis(1)).await;
        }
        drop(running);
        closing.await;
    });
}
