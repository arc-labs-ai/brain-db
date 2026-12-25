//! ENCODE: one row per write, identical text collapsing into one memory,
//! and a timeline that pages every row once in key order.

use brain_protocol::*;

use crate::fixture::{
    encode, get, list_all, list_request, memory_count, Knobs, Outcome, Run, SPACE, SUBJECT,
};

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_empty_space_lists_nothing_and_counts_zero_across_every_stop() {
    let mut run = Run::start(Knobs::default()).await;
    run.assert_census().await;
    assert_eq!(memory_count(run.client()).await, 0);
    run.reopen_clean().await;
    run.assert_census().await;
    run.killed_after(&[]).await;
    run.assert_census().await;
    run.killed_after(&[crate::fixture::Op::Checkpoint]).await;
    run.assert_census().await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn each_distinct_encode_is_listed_once_and_counted_once() {
    let mut run = Run::start(Knobs::default()).await;
    for (at, text) in [
        "The harbour lights switch on at dusk.",
        "The ferry leaves from pier four.",
        "Tide tables are posted weekly.",
        "The lighthouse keeper logs every ship.",
        "Fog delays the morning crossing.",
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(run.step(encode(text)).await, Outcome::Stored(at));
        run.assert_census().await;
    }
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn identical_text_collapses_into_the_memory_that_holds_it() {
    let mut run = Run::start(Knobs::default()).await;
    let text = "The archive closes at noon on Fridays.";
    assert_eq!(run.step(encode(text)).await, Outcome::Stored(0));
    assert_eq!(
        run.step(encode("The reading room is on floor two.")).await,
        Outcome::Stored(1)
    );
    for _ in 0..3 {
        assert_eq!(run.step(encode(text)).await, Outcome::Deduplicated(0));
    }
    run.assert_census().await;
    assert_eq!(memory_count(run.client()).await, 2);
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_allow_duplicates_encode_stores_a_new_memory_that_the_next_plain_encode_answers() {
    let mut run = Run::start(Knobs::default()).await;
    let text = "The archive keeps a copy of every survey.";
    assert_eq!(run.step(encode(text)).await, Outcome::Stored(0));

    let first = run.id(0);
    let client = run.client();
    let mut encode_raw = async |allow_duplicates| {
        let (_, response) = client
            .call_admitted(RequestBody::Encode(EncodeRequest {
                text: text.into(),
                session_id: 0,
                txn_id: None,
                source_context: None,
                act_as: SPACE.act_as(SUBJECT),
                wait: WaitMode::Ack,
                allow_duplicates,
            }))
            .await;
        let ResponseBody::Encode(encoded) = response else {
            panic!("ENCODE: {response:?}");
        };
        encoded
    };

    let second = encode_raw(true).await;
    assert!(!second.was_deduplicated, "the first opt-out must allocate");
    assert_ne!(second.memory_id, first);

    let third = encode_raw(true).await;
    assert!(!third.was_deduplicated, "the second opt-out must allocate");
    assert_ne!(third.memory_id, first);
    assert_ne!(third.memory_id, second.memory_id);

    let hit = encode_raw(false).await;
    assert!(hit.was_deduplicated);
    assert_eq!(hit.memory_id, third.memory_id, "the newest allocation wins");
    assert_eq!(memory_count(run.client()).await, 3);
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn identical_text_still_collapses_after_every_stop() {
    let text = "The courier arrives every Tuesday.";
    crate::fixture::survives_every_stop(
        Knobs::default(),
        &[encode(text)],
        &[
            encode(text),
            encode("The depot opens at six."),
            encode(text),
        ],
    )
    .await;

    // After the reopen, the dedup index still names the first memory.
    let mut run = Run::start(Knobs::default()).await;
    run.step(encode(text)).await;
    run.reopen_clean().await;
    assert_eq!(run.step(encode(text)).await, Outcome::Deduplicated(0));
    run.killed_after(&[encode(text)]).await;
    assert_eq!(run.step(encode(text)).await, Outcome::Deduplicated(0));
    run.assert_census().await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_page_of_one_walks_every_memory_once_in_timeline_order() {
    let mut run = Run::start(Knobs::default()).await;
    for at in 0..7 {
        run.step(encode(&format!("Shelf {at} holds the bound ledgers.")))
            .await;
    }
    for reopen in [false, true] {
        if reopen {
            run.reopen_clean().await;
            run.assert_census().await;
        }
        for dir in [MemoryListDirWire::Asc, MemoryListDirWire::Desc] {
            let (whole, _) = list_all(run.client(), MemoryListStateWire::Current, dir, 100).await;
            let (paged, total) = list_all(run.client(), MemoryListStateWire::Current, dir, 1).await;
            assert_eq!(total, MemoryListTotalWire::Exact { value: 7 });
            assert_eq!(
                crate::fixture::ids_of(&paged),
                crate::fixture::ids_of(&whole),
                "{dir:?}: single-row pages walk the same rows as one page"
            );
            let (pairs, _) = list_all(run.client(), MemoryListStateWire::Current, dir, 2).await;
            assert_eq!(
                crate::fixture::ids_of(&pairs),
                crate::fixture::ids_of(&whole)
            );
        }
        let (ascending, _) = list_all(
            run.client(),
            MemoryListStateWire::Current,
            MemoryListDirWire::Asc,
            100,
        )
        .await;
        assert_eq!(
            crate::fixture::ids_of(&ascending),
            run.ids(),
            "ascending creation order is write order"
        );
    }
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_committed_in_one_transaction_list_once_each_with_ties_broken_by_id() {
    let mut run = Run::start(Knobs::default()).await;
    run.step(encode("The vault was sealed before the merge."))
        .await;
    let txn_id = *uuid::Uuid::now_v7().as_bytes();
    let (_, response) = run
        .client()
        .call_admitted(RequestBody::TxnBegin(TxnBeginRequest {
            txn_id,
            timeout_seconds: 30,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    assert!(
        matches!(response, ResponseBody::TxnBegin(_)),
        "{response:?}"
    );
    let texts = [
        "The merge moved crate one.",
        "The merge moved crate two.",
        "The merge moved crate three.",
    ];
    let mut buffered = Vec::new();
    for text in texts {
        let (_, response) = run
            .client()
            .call_admitted(RequestBody::Encode(EncodeRequest {
                text: text.into(),
                session_id: 0,
                txn_id: Some(txn_id),
                source_context: None,
                act_as: SPACE.act_as(SUBJECT),
                wait: WaitMode::Ack,
                allow_duplicates: false,
            }))
            .await;
        let ResponseBody::Encode(encoded) = response else {
            panic!("buffered ENCODE: {response:?}");
        };
        buffered.push(encoded.memory_id);
    }
    let (_, response) = run
        .client()
        .call_admitted(RequestBody::TxnCommit(TxnCommitRequest {
            txn_id,
            act_as: None,
        }))
        .await;
    let ResponseBody::TxnCommit(committed) = response else {
        panic!("TXN_COMMIT: {response:?}");
    };
    assert_eq!(committed.operations_applied, 3);
    for (text, id) in texts.into_iter().zip(buffered) {
        let ingested = get(run.client(), id)
            .await
            .expect("a committed member reads back")
            .memory
            .ingested_at;
        run.adopt_current(text, id, ingested);
    }
    run.assert_census().await;
    run.reopen_clean().await;
    run.assert_census().await;
    run.checkpoint().await;
    run.killed_after(&[]).await;
    run.assert_census().await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_list_filtered_by_the_ids_of_one_memory_reads_one_row() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&[
        encode("The bell tower chimes hourly."),
        encode("The square floods in spring."),
    ])
    .await;
    run.killed_after(&[]).await;
    for id in run.ids() {
        let mut request = list_request(MemoryListStateWire::Current, MemoryListDirWire::Asc, 10);
        request.ids = vec![id];
        let (_, response) = run.client().call(RequestBody::MemoryList(request)).await;
        let ResponseBody::MemoryList(page) = response else {
            panic!("MEMORY_LIST by id: {response:?}");
        };
        assert_eq!(crate::fixture::ids_of(&page.items), [id]);
    }
    run.finish().await;
}
