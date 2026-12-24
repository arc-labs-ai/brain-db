//! SUPERSEDE: the replaced memory stays live under `superseded`, its
//! replacement is current, both count, and every refusal changes nothing.

use brain_protocol::error::MemoryLifecycleReason;
use brain_protocol::*;

use crate::fixture::{
    encode, hard, memory_count, soft, supersede, survives_every_stop, Knobs, Outcome, Refusal, Run,
    SPACE, SUBJECT,
};
use crate::support_harness;

const OPENING: &str = "The museum opens on Monday.";
const REVISED: &str = "The museum now opens on Tuesday.";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn supersede_keeps_both_memories_live_each_under_its_own_state() {
    let mut run = Run::start(Knobs::default()).await;
    run.step(encode(OPENING)).await;
    run.step(encode("The gift shop sells postcards.")).await;
    assert_eq!(run.step(supersede(0, REVISED)).await, Outcome::Stored(2));
    run.assert_census().await;
    assert_eq!(memory_count(run.client()).await, 3);
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn superseding_a_superseded_memory_is_refused_and_changes_nothing() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&[encode(OPENING), supersede(0, REVISED)]).await;
    assert_eq!(
        run.step(supersede(0, "The museum opens on Wednesday."))
            .await,
        Outcome::Refused(Refusal::Lifecycle(MemoryLifecycleReason::AlreadySuperseded))
    );
    run.assert_census().await;
    run.reopen_clean().await;
    assert_eq!(
        run.step(supersede(0, "The museum opens on Thursday."))
            .await,
        Outcome::Refused(Refusal::Lifecycle(MemoryLifecycleReason::AlreadySuperseded))
    );
    run.assert_census().await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn superseding_a_forgotten_memory_is_refused_and_changes_nothing() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&[
        encode(OPENING),
        encode("The café closes early."),
        soft(0),
        hard(1),
    ])
    .await;
    for of in [0, 1] {
        assert_eq!(
            run.step(supersede(of, REVISED)).await,
            Outcome::Refused(Refusal::Lifecycle(MemoryLifecycleReason::Forgotten))
        );
    }
    run.assert_census().await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_chain_of_replacements_lists_one_current_head() {
    let mut run = Run::start(Knobs::default()).await;
    run.step(encode(OPENING)).await;
    for (of, text) in [
        (0, "The museum opens on Tuesday."),
        (1, "The museum opens on Wednesday."),
        (2, "The museum opens on Thursday."),
    ] {
        run.step(supersede(of, text)).await;
        run.assert_census().await;
    }
    run.killed_after(&[supersede(3, "The museum opens on Friday.")])
        .await;
    run.assert_census().await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_superseded_text_encodes_again_as_a_new_memory() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&[encode(OPENING), supersede(0, REVISED)]).await;
    assert_eq!(
        run.step(encode(OPENING)).await,
        Outcome::Stored(2),
        "a replaced memory no longer holds its text in the dedup index"
    );
    assert_eq!(
        run.step(encode(REVISED)).await,
        Outcome::Stored(3),
        "a write naming no creator is distinct content from the creator-written replacement"
    );
    run.assert_census().await;
    run.finish().await;
}

/// Write-pipeline spec §4a: every newly allocated memory, `allow_duplicates`
/// or not, enters the fingerprint index, so the replacement's own text under
/// its own creator and session answers the replacement.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "bug: a supersede replacement is written with allow_duplicates and gets no fingerprint, so its own text and creator encode as a second memory"]
async fn the_replacement_text_under_its_creator_answers_the_replacement() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&[encode(OPENING), supersede(0, REVISED)]).await;
    let replacement = run.id(1);
    let (_, response) = run
        .client()
        .call_admitted(RequestBody::Encode(EncodeRequest {
            text: REVISED.into(),
            session_id: 0,
            txn_id: None,
            source_context: Some(support_harness::creator_context(SUBJECT, REVISED)),
            act_as: SPACE.act_as(SUBJECT),
            wait: WaitMode::Ack,
            allow_duplicates: false,
        }))
        .await;
    let ResponseBody::Encode(encoded) = response else {
        panic!("ENCODE: {response:?}");
    };
    assert!(encoded.was_deduplicated, "{encoded:?}");
    assert_eq!(encoded.memory_id, replacement);
    run.assert_census().await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn supersede_survives_every_stop() {
    survives_every_stop(
        Knobs::default(),
        &[encode(OPENING), encode("The gift shop sells postcards.")],
        &[
            supersede(0, REVISED),
            supersede(2, "The museum opens at ten."),
        ],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forgetting_a_superseded_memory_leaves_the_live_count_once() {
    survives_every_stop(
        Knobs::default(),
        &[encode(OPENING), supersede(0, REVISED)],
        &[soft(0), soft(0), hard(0)],
    )
    .await;
}
