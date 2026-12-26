//! Transactions: all members or none, nothing from an open transaction
//! survives a stop, every terminal answer is retried to the same receipt,
//! and the transaction boundary is exactly where read-your-writes and
//! deduplication stop.

use brain_protocol::*;

use crate::fixture::{
    abort, assert_absent, begin, commit, encode, forget, get, journal, link, memory_count, naming,
    recall_req, refusal, txn_id, write, Marker, Node, SPACE, SUBJECT,
};
use crate::support_derived::Client;
use crate::support_harness::Server;

pub const OPEN_TXN: &str = "open-txn";
pub const EMPTY_COMMIT: &str = "empty-commit";

pub async fn empty_commit_scenario(server: &Server) -> Marker {
    let mut client = Client::connect(server, &[SPACE.namespace]).await;
    let (_, txn, committed) = receipts::empty_commit(&mut client, txn_id()).await;
    assert_eq!(committed.operations_applied, 0);
    let mut marker = Marker::default();
    marker.put("txn", uuid::Uuid::from_bytes(txn));
    marker
}

/// The texts an open transaction buffers before its server stops.
const OPEN_TEXTS: [&str; 3] = [
    "The draft budget lists three vendors.",
    "The draft budget caps travel.",
    "The draft budget defers hiring.",
];

/// The open-transaction scenario: one committed memory, then a transaction
/// that buffers three ENCODEs, a LINK between two of them and a FORGET of
/// the committed memory, and is never committed.
pub async fn open_txn_scenario(server: &Server) -> Marker {
    let mut client = Client::connect(server, &[SPACE.namespace]).await;
    let mut marker = Marker::default();
    let kept = write(&mut client, SPACE, 0, "The audit closed in March.").await;
    marker.put("kept", kept.memory_id);
    let txn = txn_id();
    marker.put("txn", uuid::Uuid::from_bytes(txn));
    begin(&mut client, txn).await.expect("TXN_BEGIN");
    let mut buffered = Vec::new();
    for text in OPEN_TEXTS {
        let encoded = encode(&mut client, SPACE, 0, text, Some(txn))
            .await
            .expect("buffered ENCODE");
        marker.put("buffered", encoded.memory_id);
        buffered.push(encoded.memory_id);
    }
    link(&mut client, buffered[0], buffered[1], Some(txn))
        .await
        .expect("buffered LINK");
    forget(
        &mut client,
        SPACE,
        kept.memory_id,
        ForgetMode::Soft,
        Some(txn),
    )
    .await
    .expect("buffered FORGET");
    marker
}

/// After the stop, the transaction is unknown and nothing it buffered
/// exists: no row, no count, no journal event, no recall hit; its id opens
/// a fresh, empty transaction.
async fn assert_open_txn_left_nothing(node: &Node, marker: &Marker) {
    let kept = marker.u128("kept");
    let txn = *uuid::Uuid::parse_str(marker.one("txn"))
        .expect("txn id")
        .as_bytes();
    let buffered: Vec<u128> = marker
        .all("buffered")
        .iter()
        .map(|id| id.parse().expect("memory id"))
        .collect();
    let mut client = node.client().await;

    let error = commit(&mut client, txn)
        .await
        .expect_err("COMMIT after a stop");
    assert_eq!(error.code, ErrorCodeWire::TxnNotFound, "{error:?}");
    let error = encode(&mut client, SPACE, 0, "late member", Some(txn))
        .await
        .expect_err("ENCODE in a transaction lost to a stop");
    assert_eq!(error.code, ErrorCodeWire::TxnNotFound, "{error:?}");
    let (_, recalled) = client
        .call(recall_req(SPACE, "draft budget", Some(txn)))
        .await;
    assert_eq!(
        refusal(recalled).code,
        ErrorCodeWire::TxnNotFound,
        "RECALL in a lost transaction"
    );

    for memory in &buffered {
        assert_absent(&mut client, SPACE, *memory).await;
    }
    let row = get(&mut client, SPACE, kept)
        .await
        .expect("the committed memory reads back");
    assert!(
        matches!(row.memory.lifecycle, MemoryLifecycleWire::Current),
        "the buffered FORGET never applied: {row:?}"
    );
    assert_eq!(memory_count(&mut client, SPACE).await, 1);
    let (_, recalled) = client.call(recall_req(SPACE, "draft budget", None)).await;
    let ResponseBody::Recall(recalled) = recalled else {
        panic!("RECALL: {recalled:?}");
    };
    for hit in &recalled.memories {
        assert!(!buffered.contains(&hit.memory_id), "recalled {hit:?}");
    }

    let events = journal(node.server(), SPACE).await;
    for memory in &buffered {
        assert!(
            naming(&events, *memory).is_empty(),
            "the journal names buffered memory {memory}"
        );
    }
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, SubscriptionJournalEvent::Forgotten(_))),
        "the buffered FORGET left a journal event: {events:?}"
    );

    begin(&mut client, txn)
        .await
        .expect("the id opens a fresh transaction");
    let fresh = encode(
        &mut client,
        SPACE,
        0,
        "The final budget is approved.",
        Some(txn),
    )
    .await
    .expect("ENCODE in the fresh transaction");
    let committed = commit(&mut client, txn)
        .await
        .expect("COMMIT the fresh transaction");
    assert_eq!(committed.operations_applied, 1, "only the fresh member");
    get(&mut client, SPACE, fresh.memory_id)
        .await
        .expect("the fresh member reads back");
    assert_eq!(memory_count(&mut client, SPACE).await, 2);
}

mod open {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_open_transaction_leaves_nothing_behind_a_clean_restart() {
        let mut node = Node::start().await;
        let marker = open_txn_scenario(node.server()).await;
        node.reopen_clean().await;
        assert_open_txn_left_nothing(&node, &marker).await;
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_open_transaction_leaves_nothing_behind_a_kill() {
        let mut node = Node::start().await;
        let marker = node.killed_after(OPEN_TXN).await;
        assert_open_txn_left_nothing(&node, &marker).await;
        node.finish().await;
    }
}

mod receipts {
    use super::*;
    use crate::fixture::{commit_as, commit_undelegated, OTHER};

    /// A FORGET of an already-forgotten memory is folded away at commit,
    /// leaving a transaction with no member to persist.
    pub async fn empty_commit(
        client: &mut Client,
        txn: [u8; 16],
    ) -> (u128, [u8; 16], TxnCommitResponse) {
        let memory = write(client, SPACE, 0, "The lease ends in June.").await;
        forget(client, SPACE, memory.memory_id, ForgetMode::Soft, None)
            .await
            .expect("FORGET");
        begin(client, txn).await.expect("TXN_BEGIN");
        forget(client, SPACE, memory.memory_id, ForgetMode::Soft, Some(txn))
            .await
            .expect("buffered FORGET of a forgotten memory");
        let committed = commit(client, txn).await.expect("TXN_COMMIT");
        (memory.memory_id, txn, committed)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_empty_commit_applies_nothing_and_replays_its_answer() {
        let node = Node::start().await;
        let mut client = node.client().await;
        let (memory, txn, committed) = empty_commit(&mut client, txn_id()).await;
        assert_eq!(committed.operations_applied, 0);
        assert_eq!(
            commit(&mut client, txn).await.expect("COMMIT retry"),
            committed,
            "a retry inside the retention answers the same receipt"
        );
        let row = get(&mut client, SPACE, memory).await.expect("MEMORY_GET");
        assert!(
            matches!(row.memory.lifecycle, MemoryLifecycleWire::Forgotten { .. }),
            "{row:?}"
        );
        assert_eq!(memory_count(&mut client, SPACE).await, 0);
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_empty_commit_refuses_its_id_after_a_kill() {
        let mut node = Node::start().await;
        let marker = node.killed_after(EMPTY_COMMIT).await;
        let txn = *uuid::Uuid::parse_str(marker.one("txn"))
            .expect("txn id")
            .as_bytes();
        let error = begin(&mut node.client().await, txn)
            .await
            .expect_err("a committed id is never admitted again");
        assert_eq!(error.code, ErrorCodeWire::InvalidArgument, "{error:?}");
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_empty_commit_answers_its_receipt_and_refuses_its_id_after_a_restart() {
        const SDK_COMMIT_BODY: &[u8] = &[
            0xa2, 0x66, 0x74, 0x78, 0x6e, 0x5f, 0x69, 0x64, 0x50, 0x31, 0x31, 0x31, 0x31, 0x31,
            0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x66, 0x61, 0x63,
            0x74, 0x5f, 0x61, 0x73, 0xa4, 0x69, 0x6e, 0x61, 0x6d, 0x65, 0x73, 0x70, 0x61, 0x63,
            0x65, 0x6f, 0x64, 0x65, 0x65, 0x70, 0x5f, 0x74, 0x78, 0x6e, 0x5f, 0x65, 0x76, 0x65,
            0x6e, 0x74, 0x73, 0x65, 0x73, 0x70, 0x61, 0x63, 0x65, 0x66, 0x6c, 0x65, 0x64, 0x67,
            0x65, 0x72, 0x67, 0x73, 0x75, 0x62, 0x6a, 0x65, 0x63, 0x74, 0x66, 0x6b, 0x65, 0x65,
            0x70, 0x65, 0x72, 0x65, 0x67, 0x72, 0x61, 0x6e, 0x74, 0x0f,
        ];
        let txn = [0x31; 16];
        let mut node = Node::start().await;
        node.create(OTHER).await;
        let (_, _, committed) = empty_commit(&mut node.client().await, txn).await;
        assert_eq!(committed.operations_applied, 0);

        node.reopen_clean().await;
        let mut client = node.client().await;
        let error = commit_as(&mut client, txn, OTHER)
            .await
            .expect_err("another space cannot find the delegated receipt");
        assert_eq!(error.code, ErrorCodeWire::TxnNotFound, "{error:?}");

        let (opcode, recovered) = client
            .call_raw_body(Opcode::TxnCommit, SDK_COMMIT_BODY)
            .await;
        let ResponseBody::TxnCommit(recovered) = recovered else {
            panic!("expected TXN_COMMIT receipt, got {recovered:?}");
        };
        assert_eq!(opcode, Opcode::TxnCommitResp.as_u16());
        assert_eq!(
            recovered, committed,
            "the SDK request recovers the entire committed receipt after restart"
        );
        let error = begin(&mut client, txn)
            .await
            .expect_err("a committed id is never admitted again");
        assert_eq!(error.code, ErrorCodeWire::InvalidArgument, "{error:?}");
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_commit_naming_another_space_finds_no_transaction() {
        let node = Node::start().await;
        node.create(OTHER).await;
        let mut client = node.client().await;
        let txn = txn_id();
        begin(&mut client, txn).await.expect("TXN_BEGIN");
        let memory = encode(&mut client, SPACE, 0, "The kiosk takes cards.", Some(txn))
            .await
            .expect("buffered ENCODE")
            .memory_id;
        let error = commit_as(&mut client, txn, OTHER)
            .await
            .expect_err("another space cannot commit the transaction");
        assert_eq!(error.code, ErrorCodeWire::TxnNotFound, "{error:?}");
        assert_absent(&mut client, SPACE, memory).await;

        let committed = commit(&mut client, txn).await.expect("TXN_COMMIT");
        assert_eq!(committed.operations_applied, 1);
        get(&mut client, SPACE, memory).await.expect("MEMORY_GET");
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_undelegated_commit_after_a_restart_finds_no_transaction() {
        let mut node = Node::start().await;
        let (_, txn, committed) = empty_commit(&mut node.client().await, txn_id()).await;
        node.reopen_clean().await;
        let mut client = node.client().await;
        let error = commit_undelegated(&mut client, txn)
            .await
            .expect_err("the caller's own scope cannot find the delegated receipt");
        assert_eq!(error.code, ErrorCodeWire::TxnNotFound, "{error:?}");
        assert_eq!(commit(&mut client, txn).await, Ok(committed));
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_repeated_abort_answers_the_same_discard_count() {
        let node = Node::start().await;
        let mut client = node.client().await;
        let txn = txn_id();
        begin(&mut client, txn).await.expect("TXN_BEGIN");
        let mut buffered = Vec::new();
        for text in ["The kiosk takes cards.", "The kiosk takes coins."] {
            buffered.push(
                encode(&mut client, SPACE, 0, text, Some(txn))
                    .await
                    .expect("buffered ENCODE")
                    .memory_id,
            );
        }
        let first = abort(&mut client, txn).await.expect("TXN_ABORT");
        assert_eq!(first.operations_discarded, 2);
        assert_eq!(
            abort(&mut client, txn).await,
            Ok(first),
            "a retried abort answers the retained discard count"
        );
        for memory in buffered {
            assert_absent(&mut client, SPACE, memory).await;
        }
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_abort_after_a_commit_is_refused_and_keeps_every_member() {
        let node = Node::start().await;
        let mut client = node.client().await;
        let txn = txn_id();
        begin(&mut client, txn).await.expect("TXN_BEGIN");
        let mut members = Vec::new();
        for text in ["The ferry runs hourly.", "The ferry skips Sundays."] {
            members.push(
                encode(&mut client, SPACE, 0, text, Some(txn))
                    .await
                    .expect("buffered ENCODE")
                    .memory_id,
            );
        }
        let committed = commit(&mut client, txn).await.expect("TXN_COMMIT");
        assert_eq!(committed.operations_applied, 2);
        let error = abort(&mut client, txn)
            .await
            .expect_err("a committed transaction cannot be aborted");
        assert_ne!(error.code, ErrorCodeWire::Internal, "{error:?}");
        for memory in &members {
            get(&mut client, SPACE, *memory)
                .await
                .expect("a committed member survives the refused abort");
        }
        assert_eq!(memory_count(&mut client, SPACE).await, 2);
        assert_eq!(
            commit(&mut client, txn).await,
            Ok(committed),
            "the commit receipt is unchanged by the refused abort"
        );
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_begin_on_a_retained_aborted_id_is_refused() {
        let node = Node::start().await;
        let mut client = node.client().await;
        let txn = txn_id();
        begin(&mut client, txn).await.expect("TXN_BEGIN");
        let discarded = encode(&mut client, SPACE, 0, "The kiln fires at noon.", Some(txn))
            .await
            .expect("buffered ENCODE")
            .memory_id;
        abort(&mut client, txn).await.expect("TXN_ABORT");
        let error = begin(&mut client, txn)
            .await
            .expect_err("BEGIN must refuse a retained aborted ID");
        assert_eq!(error.code, ErrorCodeWire::InvalidArgument, "{error:?}");
        assert_absent(&mut client, SPACE, discarded).await;
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_begin_on_a_retained_expired_id_is_refused() {
        let node = Node::start().await;
        let mut client = node.client().await;
        let txn = txn_id();
        let (_, response) = client
            .call_admitted(RequestBody::TxnBegin(TxnBeginRequest {
                txn_id: txn,
                timeout_seconds: 1,
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        assert!(
            matches!(response, ResponseBody::TxnBegin(_)),
            "{response:?}"
        );

        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
        let expired = encode(&mut client, SPACE, 0, "The kiln fires at noon.", Some(txn))
            .await
            .expect_err("ENCODE must observe expiration");
        assert_eq!(
            expired.code,
            ErrorCodeWire::TransactionTimeout,
            "{expired:?}"
        );

        let error = begin(&mut client, txn)
            .await
            .expect_err("BEGIN must refuse a retained expired ID");
        assert_eq!(error.code, ErrorCodeWire::InvalidArgument, "{error:?}");
        node.finish().await;
    }
}

mod limits {
    use super::*;

    /// Text bytes per member: 20 of them exceed one 16 MiB log record.
    const MEMBER_BYTES: usize = 1_000_000;
    const MEMBERS: usize = 20;

    fn large_text(member: usize) -> String {
        let mut text = format!("Member {member:02} of the oversized transaction. ");
        let filler = "The archive holds one more ledger page. ";
        while text.len() + filler.len() <= MEMBER_BYTES {
            text.push_str(filler);
        }
        text
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_transaction_too_large_for_one_log_record_is_refused_as_too_large_once() {
        let node = Node::start().await;
        let mut client = node.client().await;
        let txn = txn_id();
        begin(&mut client, txn).await.expect("TXN_BEGIN");
        let mut buffered = Vec::new();
        let mut refused = None;
        for member in 0..MEMBERS {
            match encode(&mut client, SPACE, 0, &large_text(member), Some(txn)).await {
                Ok(encoded) => buffered.push(encoded.memory_id),
                Err(error) => {
                    refused = Some(error);
                    break;
                }
            }
        }
        let refused = match refused {
            Some(error) => error,
            None => commit(&mut client, txn)
                .await
                .expect_err("a transaction past one log record cannot commit"),
        };
        assert_eq!(
            refused.code,
            ErrorCodeWire::TransactionTooLarge,
            "the refusal names the cause: {refused:?}"
        );
        let retried = commit(&mut client, txn)
            .await
            .expect_err("a retried commit must replay the size refusal");
        assert_eq!(retried.code, ErrorCodeWire::TransactionTooLarge);
        let append = encode(&mut client, SPACE, 0, "A late ledger page.", Some(txn))
            .await
            .expect_err("the size refusal must close the transaction");
        assert_eq!(
            append.code,
            ErrorCodeWire::TransactionTooLarge,
            "a write into a size-refused transaction names the refusal"
        );
        for memory in buffered {
            assert_absent(&mut client, SPACE, memory).await;
        }
        assert_eq!(memory_count(&mut client, SPACE).await, 0);
        node.finish().await;
    }
}

mod boundary {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn read_your_writes_ends_at_the_commit() {
        let node = Node::start().await;
        let mut client = node.client().await;
        let txn = txn_id();
        begin(&mut client, txn).await.expect("TXN_BEGIN");
        let buffered = encode(&mut client, SPACE, 0, "The quarry opens at six.", Some(txn))
            .await
            .expect("buffered ENCODE");
        assert_eq!(
            (buffered.lsn, buffered.ingested_at),
            (0, 0),
            "a buffered ack has no log position and no ingestion time: {buffered:?}"
        );
        assert_absent(&mut client, SPACE, buffered.memory_id).await;
        assert_eq!(memory_count(&mut client, SPACE).await, 0);

        commit(&mut client, txn).await.expect("TXN_COMMIT");
        let row = get(&mut client, SPACE, buffered.memory_id)
            .await
            .expect("a committed member reads back");
        assert_ne!(row.memory.ingested_at, 0, "{row:?}");
        assert_ne!(row.lsn, 0, "{row:?}");
        assert_eq!(memory_count(&mut client, SPACE).await, 1);
        let (_, recalled) = client.call(recall_req(SPACE, "quarry", Some(txn))).await;
        assert_eq!(
            refusal(recalled).code,
            ErrorCodeWire::TransactionTimeout,
            "a committed transaction serves no more reads"
        );
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn transaction_members_never_deduplicate_while_plain_writes_do() {
        let node = Node::start().await;
        let mut client = node.client().await;
        let outside = write(&mut client, SPACE, 0, "The bakery opens at five.").await;
        let again = write(&mut client, SPACE, 0, "The bakery opens at five.").await;
        assert!(again.was_deduplicated, "{again:?}");
        assert_eq!(again.memory_id, outside.memory_id);

        let txn = txn_id();
        begin(&mut client, txn).await.expect("TXN_BEGIN");
        let mut members = Vec::new();
        for text in [
            "The bakery opens at five.",
            "The bakery closes at two.",
            "The bakery closes at two.",
        ] {
            let encoded = encode(&mut client, SPACE, 0, text, Some(txn))
                .await
                .expect("buffered ENCODE");
            assert!(!encoded.was_deduplicated, "{encoded:?}");
            members.push(encoded.memory_id);
        }
        let committed = commit(&mut client, txn).await.expect("TXN_COMMIT");
        assert_eq!(committed.operations_applied, 3);
        let mut distinct = members.clone();
        distinct.push(outside.memory_id);
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), 4, "three new memories beside the plain one");
        for memory in &members {
            get(&mut client, SPACE, *memory)
                .await
                .expect("every member reads back");
        }
        assert_eq!(memory_count(&mut client, SPACE).await, 4);
        let current = crate::fixture::list(&mut client, MemoryListStateWire::Current, None).await;
        assert_eq!(current.len(), 4, "each memory is listed once");
        node.finish().await;
    }
}
