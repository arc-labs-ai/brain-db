#![cfg(target_os = "linux")]

//! MEMORY_SPEAKERS over the native wire: the speakers written into a created
//! space are listed once each, a forgotten speaker leaves the listing, and
//! WAL replay rebuilds the same registry.

mod support_derived;
mod support_exchange;
mod support_harness;

use std::collections::BTreeSet;

use brain_core::nodes::{SourceContext, SourceContextParts, SourceIdentity};
use brain_protocol::{
    EncodeRequest, ForgetMode, ForgetRequest, MemorySpeakersRequest, RequestBody, ResponseBody,
};
use brain_server::config;
use support_derived::{active_records, Client, Space};
use support_exchange::{boot, turn, SESSION, SPACE, SUBJECT};

const ALICE: &str = "Álice Quinn";
const BOB: &str = "Bob Stone";
const CARA: &str = "Cara Diaz";

async fn write_as(client: &mut Client, creator: &str, text: &str) -> u128 {
    let source_context = SourceContext::new(
        SourceContextParts {
            created_at: None,
            creator: Some(SourceIdentity::new(creator.into()).expect("valid creator")),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        text,
    )
    .expect("valid source context");
    let (_, response) = client
        .call(RequestBody::Encode(EncodeRequest {
            source_context: Some((&source_context).into()),
            text: text.into(),
            session_id: SESSION,
            txn_id: None,
            act_as: SPACE.act_as(SUBJECT),
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        }))
        .await;
    let ResponseBody::Encode(response) = response else {
        panic!("ENCODE failed: {response:?}");
    };
    response.memory_id
}

async fn forget(client: &mut Client, memory_id: u128, mode: ForgetMode) {
    let (_, response) = client
        .call(RequestBody::Forget(ForgetRequest {
            memory_id,
            mode,
            txn_id: None,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    assert!(
        matches!(response, ResponseBody::Forget(_)),
        "FORGET failed: {response:?}"
    );
}

async fn speakers_page(
    client: &mut Client,
    space: Space,
    limit: u32,
    cursor: Vec<u8>,
) -> ResponseBody {
    client
        .call(RequestBody::MemorySpeakers(MemorySpeakersRequest {
            limit,
            cursor,
            act_as: space.act_as(SUBJECT),
        }))
        .await
        .1
}

/// Every listed speaker, paging `limit` names at a time, and the number of
/// pages it took.
async fn speakers(client: &mut Client, limit: u32) -> (BTreeSet<String>, usize) {
    let mut listed = BTreeSet::new();
    let mut cursor = Vec::new();
    let mut pages = 0;
    loop {
        let ResponseBody::MemorySpeakers(page) = speakers_page(client, SPACE, limit, cursor).await
        else {
            panic!("MEMORY_SPEAKERS failed");
        };
        pages += 1;
        assert!(page.speakers.len() <= limit as usize);
        for name in page.speakers {
            assert!(listed.insert(name), "a speaker is listed once");
        }
        if page.next_cursor.is_empty() {
            return (listed, pages);
        }
        cursor = page.next_cursor;
    }
}

fn names(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|name| (*name).to_owned()).collect()
}

#[tokio::test]
async fn memory_speakers_lists_written_speakers_and_drops_a_hard_forgotten_one() {
    let data = tempfile::tempdir().expect("isolated speaker data");
    let (server, mut client) = boot(data.path()).await;
    client.create_space(SPACE, SUBJECT).await;
    drop(client);
    server.stop().await;
    let (_, records) = active_records(data.path(), SPACE, None);
    let before = data.path().join("before-speakers.redb");
    std::fs::copy(&records, &before).expect("snapshot empty generation");

    let (server, mut client) = boot(data.path()).await;
    let (listed, pages) = speakers(&mut client, 10).await;
    assert!(listed.is_empty());
    assert_eq!(pages, 1);

    let alice = write_as(&mut client, ALICE, "the launch moved to friday").await;
    let first = write_as(&mut client, BOB, "the budget is approved").await;
    let second = write_as(&mut client, BOB, "hiring starts in march").await;
    write_as(&mut client, CARA, "the office closes at six").await;
    turn(&mut client, "an unattributed note").await;
    assert_eq!(
        speakers(&mut client, 100).await,
        (names(&[ALICE, BOB, CARA]), 1)
    );
    let (listed, pages) = speakers(&mut client, 1).await;
    assert_eq!(listed, names(&[ALICE, BOB, CARA]));
    assert!(pages >= 3);

    // Bob stays while one of his memories is current.
    forget(&mut client, first, ForgetMode::Hard).await;
    assert_eq!(
        speakers(&mut client, 100).await.0,
        names(&[ALICE, BOB, CARA])
    );
    forget(&mut client, second, ForgetMode::Hard).await;
    assert_eq!(speakers(&mut client, 100).await.0, names(&[ALICE, CARA]));
    // A soft-forgotten speaker is hidden.
    forget(&mut client, alice, ForgetMode::Soft).await;
    assert_eq!(speakers(&mut client, 100).await.0, names(&[CARA]));

    for (limit, cursor) in [(0, Vec::new()), (101, Vec::new()), (10, vec![1; 31])] {
        let response = speakers_page(&mut client, SPACE, limit, cursor).await;
        assert!(
            matches!(response, ResponseBody::Error(_)),
            "an invalid page request is refused: {response:?}"
        );
    }
    let never_created = Space::new(SPACE.namespace, "never-created");
    let response = speakers_page(&mut client, never_created, 10, Vec::new()).await;
    assert!(
        matches!(response, ResponseBody::Error(_)),
        "a space never created is refused: {response:?}"
    );
    drop(client);
    server.stop().await;

    std::fs::copy(&before, &records).expect("restore empty generation for WAL replay");
    let (server, mut client) = boot(data.path()).await;
    assert_eq!(speakers(&mut client, 100).await.0, names(&[CARA]));
    drop(client);
    server.stop().await;
}
