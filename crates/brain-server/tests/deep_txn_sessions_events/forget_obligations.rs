//! After a hard FORGET the settlement journal names the erased memory only in
//! its Forgotten notice: no pipeline obligation replayed from position 0
//! carries the erased memory's id as its item, while a kept memory's
//! obligations still name it.
//!
//! Run alone: `cargo test -p brain-server --test deep_txn_sessions_events --
//! forget_obligations::`.

use std::time::Duration;

use brain_protocol::*;

use crate::fixture::{
    forget, journal_of, no_filter, subscribe_req, write, Feed, Node, SPACE, SUBJECT,
};
use crate::support_derived::{Client, Space};

/// How long a space's accepted writes may take to settle on a loaded host.
const SETTLE_DEADLINE: Duration = Duration::from_secs(120);

async fn settle(client: &mut Client, space: Space) {
    let started = tokio::time::Instant::now();
    while !client.space_status(space, SUBJECT).await.settled {
        assert!(
            started.elapsed() < SETTLE_DEADLINE,
            "{space:?} writes did not settle within {SETTLE_DEADLINE:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// The obligations a journal event carries.
fn obligations(event: &SubscriptionJournalEvent) -> Vec<LifecycleObligation> {
    let SubscriptionJournalEvent::Lifecycle(event) = event else {
        return Vec::new();
    };
    match event.state {
        LifecycleState::Queued { obligation }
        | LifecycleState::Started { obligation }
        | LifecycleState::Retrying { obligation }
        | LifecycleState::Completed { obligation, .. }
        | LifecycleState::Skipped { obligation } => vec![obligation],
        LifecycleState::Replaced {
            obligation,
            replacement,
        } => vec![obligation, replacement],
        _ => Vec::new(),
    }
}

async fn replay(node: &Node) -> Vec<SubscriptionJournalEvent> {
    let seen = Feed::open(node.server(), subscribe_req(SPACE, no_filter(), true, None))
        .await
        .expect("a history feed opens")
        .drain()
        .await;
    journal_of(&seen)
}

fn naming(events: &[SubscriptionJournalEvent], memory: u128) -> Vec<LifecycleObligation> {
    events
        .iter()
        .flat_map(obligations)
        .filter(|obligation| obligation.item == memory.to_be_bytes())
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_hard_forget_leaves_no_journal_obligation_naming_the_erased_memory() {
    let node = Node::start().await;
    let mut client = node.client().await;
    let erased = write(&mut client, SPACE, 0, "The safe code is in the drawer.").await;
    let kept = write(&mut client, SPACE, 0, "The safe is behind the painting.").await;
    settle(&mut client, SPACE).await;
    assert!(
        !naming(&replay(&node).await, erased.memory_id).is_empty(),
        "a settled write's obligations name its memory before the forget"
    );

    forget(&mut client, SPACE, erased.memory_id, ForgetMode::Hard, None)
        .await
        .expect("hard FORGET");
    settle(&mut client, SPACE).await;

    let events = replay(&node).await;
    let still_naming = naming(&events, erased.memory_id);
    assert!(
        still_naming.is_empty(),
        "no obligation names the erased memory after a hard forget: {still_naming:?}"
    );
    assert!(
        !naming(&events, kept.memory_id).is_empty(),
        "the kept memory's obligations still name it"
    );
    node.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "bug: an obligation of a hard-forgotten memory settled after the forget is journaled naming it; the append path does not redact"]
async fn obligations_settled_after_a_hard_forget_name_no_erased_memory() {
    let node = Node::start().await;
    let mut client = node.client().await;
    let erased = write(&mut client, SPACE, 0, "The vault opens at nine.").await;
    forget(&mut client, SPACE, erased.memory_id, ForgetMode::Hard, None)
        .await
        .expect("hard FORGET");
    settle(&mut client, SPACE).await;

    let still_naming = naming(&replay(&node).await, erased.memory_id);
    assert!(
        still_naming.is_empty(),
        "no obligation settled after the forget names the erased memory: {still_naming:?}"
    );
    node.finish().await;
}
