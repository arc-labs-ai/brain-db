//! Sessions: SESSION_GET, SESSION_LIST and MEMORY_LIST agree on a session's
//! memories after transaction writes, supersede and hard forget, before and
//! after a kill; a session recreated after its delete starts empty; and a
//! repeated SESSION_CREATE never rewrites the first incarnation.

use brain_protocol::*;

use crate::fixture::{
    begin, commit, encode, forget, list, restore, session_create, session_delete, session_get,
    session_list, supersede, txn_id, write, Marker, Node, SPACE,
};
use crate::support_derived::Client;
use crate::support_harness::Server;

pub const SESSION_COUNTS: &str = "session-counts";
const SESSION: u64 = 7;

/// A session's `memory_count` on every surface that reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Counts {
    get: Option<u32>,
    list: Option<u32>,
    /// Current plus superseded rows MEMORY_LIST files under the session.
    rows: u32,
}

async fn counts(client: &mut Client, session: u64) -> Counts {
    let get = session_get(client, session)
        .await
        .map(|view| view.memory_count);
    let listed: Vec<SessionView> = session_list(client)
        .await
        .into_iter()
        .filter(|view| view.session_id == session)
        .collect();
    assert!(listed.len() <= 1, "a session is listed once: {listed:?}");
    let mut rows = 0;
    for state in [
        MemoryListStateWire::Current,
        MemoryListStateWire::Superseded,
    ] {
        let items = list(client, state, Some(session)).await;
        for item in &items {
            assert_eq!(item.session_id, session, "{item:?}");
        }
        rows += items.len() as u32;
    }
    Counts {
        get,
        list: listed.first().map(|view| view.memory_count),
        rows,
    }
}

/// The session-count scenario: three ENCODEs committed in one transaction
/// into [`SESSION`], a supersede of the first into the same session, and a
/// hard forget of the second. Writes the counts it then read.
pub async fn session_counts_scenario(server: &Server) -> Marker {
    let mut client = Client::connect(server, &[SPACE.namespace]).await;
    let txn = txn_id();
    begin(&mut client, txn).await.expect("TXN_BEGIN");
    let mut members = Vec::new();
    for text in [
        "The garden club meets Tuesdays.",
        "The garden club dues are ten.",
        "The garden club grows tomatoes.",
    ] {
        members.push(
            encode(&mut client, SPACE, SESSION, text, Some(txn))
                .await
                .expect("buffered ENCODE")
                .memory_id,
        );
    }
    assert_eq!(
        commit(&mut client, txn)
            .await
            .expect("TXN_COMMIT")
            .operations_applied,
        3
    );
    supersede(
        &mut client,
        members[0],
        SESSION,
        "The garden club meets Wednesdays.",
    )
    .await;
    forget(&mut client, SPACE, members[1], ForgetMode::Hard, None)
        .await
        .expect("hard FORGET");
    let read = counts(&mut client, SESSION).await;
    let mut marker = Marker::default();
    marker.put("counts", format!("{read:?}"));
    marker
}

mod counts {
    use super::*;

    /// Three members, one replacement, one hard-forgotten: three live rows.
    const EXPECTED: Counts = Counts {
        get: Some(3),
        list: Some(3),
        rows: 3,
    };

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn session_counts_agree_on_every_surface_after_txn_writes_supersede_and_hard_forget() {
        let mut node = Node::start().await;
        let before = session_counts_scenario(node.server()).await;
        assert_eq!(before.one("counts"), format!("{EXPECTED:?}"));
        node.reopen_clean().await;
        assert_eq!(counts(&mut node.client().await, SESSION).await, EXPECTED);
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn session_counts_agree_on_every_surface_after_a_kill_replays_them() {
        let mut node = Node::start().await;
        let before = node.killed_after(SESSION_COUNTS).await;
        assert_eq!(
            before.one("counts"),
            format!("{EXPECTED:?}"),
            "the killed server read the counts the scenario implies"
        );
        assert_eq!(
            counts(&mut node.client().await, SESSION).await,
            EXPECTED,
            "replay leaves the counts the killed server answered"
        );
        node.reopen_clean().await;
        assert_eq!(counts(&mut node.client().await, SESSION).await, EXPECTED);
        node.finish().await;
    }
}

mod incarnations {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_session_recreated_after_its_delete_starts_empty_and_takes_back_a_restored_memory() {
        let mut node = Node::start().await;
        let mut client = node.client().await;
        let first = session_create(&mut client, SESSION, "first").await;
        assert!(first.created, "{first:?}");
        let mut old = Vec::new();
        for text in ["The book club reads poems.", "The book club meets monthly."] {
            old.push(write(&mut client, SPACE, SESSION, text).await.memory_id);
        }
        let deleted = session_delete(&mut client, SESSION, false).await;
        assert_eq!(
            (deleted.existed, deleted.memories_forgotten),
            (true, 2),
            "{deleted:?}"
        );
        assert_eq!(session_get(&mut client, SESSION).await, None);

        let second = session_create(&mut client, SESSION, "second").await;
        assert!(
            second.created,
            "a deleted session is created anew: {second:?}"
        );
        assert_eq!(second.memory_count, 0, "{second:?}");
        assert!(
            second.created_at_unix_nanos > first.created_at_unix_nanos,
            "the new incarnation has its own creation time: {first:?} then {second:?}"
        );
        let view = session_get(&mut client, SESSION)
            .await
            .expect("SESSION_GET");
        assert_eq!(view.title.as_deref(), Some("second"));
        assert_eq!(view.memory_count, 0);

        let restored = restore(&mut client, old[0]).await;
        assert_eq!(restored.outcome, RestoreOutcome::Restored, "{restored:?}");
        let after = session_get(&mut client, SESSION)
            .await
            .expect("SESSION_GET");
        assert_eq!(
            after.memory_count, 1,
            "the restored memory rejoins: {after:?}"
        );
        assert!(
            after.last_active_unix_nanos >= view.last_active_unix_nanos,
            "last_active never moves back: {view:?} then {after:?}"
        );
        assert_eq!(after.created_at_unix_nanos, second.created_at_unix_nanos);
        assert_eq!(after.title.as_deref(), Some("second"));
        drop(client);

        node.reopen_clean().await;
        let mut client = node.client().await;
        let reopened = session_get(&mut client, SESSION)
            .await
            .expect("SESSION_GET");
        assert_eq!(
            reopened, after,
            "the session row survives a restart unchanged"
        );
        let listed: Vec<SessionView> = session_list(&mut client)
            .await
            .into_iter()
            .filter(|view| view.session_id == SESSION)
            .collect();
        assert_eq!(
            listed,
            std::slice::from_ref(&after),
            "listed once, as SESSION_GET reads it"
        );
        let rows = list(&mut client, MemoryListStateWire::Current, Some(SESSION)).await;
        assert_eq!(
            rows.iter().map(|item| item.memory_id).collect::<Vec<_>>(),
            [old[0]],
            "only the restored memory is current in the session"
        );
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_repeated_session_create_answers_the_first_incarnation_unchanged() {
        let mut node = Node::start().await;
        let mut client = node.client().await;
        let first = session_create(&mut client, SESSION, "kickoff").await;
        assert!(first.created, "{first:?}");
        write(&mut client, SPACE, SESSION, "The kickoff agenda is short.").await;
        let original = session_get(&mut client, SESSION)
            .await
            .expect("SESSION_GET");
        assert_eq!(original.memory_count, 1);
        for title in ["renamed", "renamed again", "kickoff"] {
            let repeat = session_create(&mut client, SESSION, title).await;
            assert!(
                !repeat.created,
                "an existing session is not created: {repeat:?}"
            );
            assert_eq!(repeat.created_at_unix_nanos, first.created_at_unix_nanos);
            assert_eq!(repeat.memory_count, 1, "{repeat:?}");
            assert_eq!(
                session_get(&mut client, SESSION).await.as_ref(),
                Some(&original),
                "a repeated create rewrites nothing"
            );
        }
        drop(client);
        node.reopen_clean().await;
        let mut client = node.client().await;
        assert_eq!(
            session_get(&mut client, SESSION).await,
            Some(original.clone()),
            "replayed repeats rewrite nothing"
        );
        let listed: Vec<SessionView> = session_list(&mut client)
            .await
            .into_iter()
            .filter(|view| view.session_id == SESSION)
            .collect();
        assert_eq!(listed, [original]);
        node.finish().await;
    }
}
