#![cfg(target_os = "linux")]

#[allow(dead_code, unused_imports)]
mod support_304;
mod support_derived;
mod support_exchange;
mod support_harness;
mod support_occurrence;

use brain_metadata::{occurrence_postings, OccurrenceRole};
use brain_protocol::envelope::request::{TxnBeginRequest, TxnCommitRequest};
use brain_protocol::{EncodeRequest, RequestBody, ResponseBody, SpaceDeleteRequest, WaitMode};
use brain_server::config;
use support_derived::{Subscription, POLL_DEADLINE, POLL_INTERVAL};
use support_occurrence::*;

#[tokio::test]
async fn bounded_occurrence_complements() {
    let data = tempfile::tempdir().expect("isolated storage");
    let (provider, script) = provider().await;
    let (server, mut client) = boot(data.path(), &provider).await;
    client.create_space(SPACE, SUBJECT).await;
    let mut events = Subscription::open(&server, SPACE).await;
    let alice = ("Alice", "brain:Person");
    let mut sources = Vec::new();
    for (text, role) in [
        ("Alice finished the inventory of amber.", "actor"),
        ("Alice filed the inventory entry for cobalt.", "actor"),
        ("Alice catalogued jade.", "actor"),
        ("Bruno catalogued coral on behalf of Alice.", "beneficiary"),
    ] {
        sources.push(u128::from(
            write(
                &mut client,
                &mut events,
                &script,
                SPACE,
                text,
                payload(
                    &[alice],
                    vec![record(0, text, "occurrence", &[(role, "Alice")])],
                ),
            )
            .await,
        ));
    }
    let model_calls = provider.calls();
    assert_eq!(provider.completions(), 4);
    let answer = tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let answer = recall(&mut client, "inventory").await;
            let hits: Vec<_> = answer.memories.iter().map(|hit| hit.memory_id).collect();
            if hits.contains(&sources[0]) && hits.contains(&sources[1]) {
                return answer;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("both direct peers are indexed");
    let hits: Vec<_> = answer.memories.iter().map(|hit| hit.memory_id).collect();
    let trace = answer.trace.expect("requested ranking trace");
    for source in &sources[..2] {
        let hit = answer
            .memories
            .iter()
            .find(|hit| hit.memory_id == *source)
            .expect("lexical seed");
        assert!(hit
            .contributing_retrievers
            .contains(&brain_protocol::RetrieverNameWire::Lexical));
        let score = trace
            .diagnostics
            .scores
            .iter()
            .find(|score| score.memory_id == *source)
            .expect("seed fused score");
        let max_lexical = 1.0 / (f64::from(brain_planner::retrieval::fusion::DEFAULT_K) + 1.0);
        assert!(
            score.before_weight > max_lexical,
            "already-ranked peer received no complement"
        );
    }

    assert!(
        hits.contains(&sources[2]),
        "role-qualified complement: {hits:?}"
    );
    assert!(
        !hits.contains(&sources[3]),
        "an occurrence with a different role is excluded"
    );
    assert_eq!(hits.iter().filter(|id| **id == sources[1]).count(), 1);

    client.forget(SPACE, SUBJECT, sources[3]).await;
    let answer = recall(&mut client, "Which items did Alice catalogue?").await;
    for source in &sources[..3] {
        assert!(
            answer
                .memories
                .iter()
                .any(|hit| hit.memory_id == *source && !hit.text.is_empty()),
            "missing member evidence {source:032x}"
        );
    }
    assert!(answer
        .memories
        .iter()
        .all(|hit| hit.memory_id != sources[3]));
    assert_eq!(
        provider.calls(),
        model_calls,
        "recall issued a chat completion"
    );
    drop(events);
    let (_, deleted) = client
        .call(RequestBody::SpaceDelete(SpaceDeleteRequest {
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    assert!(matches!(deleted, ResponseBody::SpaceDelete(result) if result.existed));
    client.create_space(SPACE, SUBJECT).await;
    let mut replacement_events = Subscription::open(&server, SPACE).await;
    let text = "Alice catalogued obsidian.";
    let fresh = u128::from(
        write(
            &mut client,
            &mut replacement_events,
            &script,
            SPACE,
            text,
            payload(
                &[alice],
                vec![record(0, text, "occurrence", &[("actor", "Alice")])],
            ),
        )
        .await,
    );
    let answer = recall(&mut client, "Which items did Alice catalogue?").await;
    let ids: Vec<_> = answer.memories.iter().map(|hit| hit.memory_id).collect();
    assert_eq!(
        ids,
        [fresh],
        "only the active generation can serve evidence"
    );
    server.stop().await;
}

#[tokio::test]
async fn occurrence_postings_bound() {
    let data = tempfile::tempdir().expect("isolated storage");
    let (provider, script) = provider().await;
    let (server, mut client) = boot(data.path(), &provider).await;
    for space in [SPACE, SIBLING] {
        client.create_space(space, SUBJECT).await;
    }
    let mut holders = Vec::new();
    for (space, size) in [(SPACE, 65), (SIBLING, 129)] {
        let mut events = Subscription::open(&server, space).await;
        let mut sources = Vec::new();
        for number in 0..size {
            let text = if number == 0 {
                "Alice recorded the inventory.".into()
            } else {
                format!("Alice recorded specimen {number}.")
            };
            script.lock().expect("fixture script").insert(
                text.clone(),
                payload(
                    &[("Alice", "brain:Person")],
                    vec![record(0, &text, "occurrence", &[("actor", "Alice")])],
                ),
            );
            sources.push(client.encode(space, SUBJECT, &text).await.memory_id);
        }
        events.wait_for_extraction(&sources).await;
        holders.push(holder(&mut client, space).await);
        let answer = tokio::time::timeout(POLL_DEADLINE, async {
            loop {
                let (_, body) = client
                    .call(RequestBody::Recall(brain_protocol::RecallRequest {
                        act_as: space.act_as(SUBJECT),
                        trace: true,
                        ..support_exchange::request("inventory", 10)
                    }))
                    .await;
                let ResponseBody::Recall(answer) = body else {
                    panic!("RECALL failed: {body:?}");
                };
                if !answer.memories.is_empty() {
                    return answer;
                }
                tokio::time::sleep(POLL_INTERVAL).await;
            }
        })
        .await
        .expect("the direct seed is indexed");
        let ids: Vec<_> = answer.memories.iter().map(|hit| hit.memory_id).collect();
        assert_eq!(ids, [sources[0]], "cutoff must preserve baseline ranking");
        let occurrence = answer.trace.expect("public occurrence trace").occurrence;
        assert_eq!(occurrence.seeds, 1);
        assert_eq!(occurrence.admissions, 0);
        assert!(occurrence.visited > occurrence.admissions);
        assert!(occurrence.cap.is_some());
    }
    server.stop().await;
    for ((space, size), holder) in [(SPACE, 65), (SIBLING, 129)].into_iter().zip(holders) {
        let db = read(data.path(), space);
        let txn = db.read_txn().expect("generation snapshot");
        assert_eq!(
            count(&txn, holder, OccurrenceRole::Actor, None, 64).count,
            Some(size)
        );
        let page =
            occurrence_postings(&txn, holder, OccurrenceRole::Actor, PREDICATE, u64::MAX, 64)
                .expect("bounded role postings");
        assert_eq!(page.visited, 64);
        assert_eq!(page.postings.len(), 64);
        assert!(!page.complete);
    }
}

#[tokio::test]
async fn occurrence_walk_runs_with_large_baseline() {
    let data = tempfile::tempdir().expect("isolated storage");
    let (provider, script) = provider().await;
    let (server, mut client) = boot(data.path(), &provider).await;
    client.create_space(SPACE, SUBJECT).await;
    let mut events = Subscription::open(&server, SPACE).await;
    let alice = ("Alice", "brain:Person");
    let mut sources = Vec::new();
    for (text, role) in [
        ("Alice inventory inventory inventory.", "actor"),
        ("Alice catalogued jade.", "actor"),
        ("Bruno catalogued coral for Alice.", "beneficiary"),
    ] {
        let source = write(
            &mut client,
            &mut events,
            &script,
            SPACE,
            text,
            payload(
                &[alice],
                vec![record(0, text, "occurrence", &[(role, "Alice")])],
            ),
        )
        .await;
        sources.push(source.raw());
    }
    drop(events);
    server.stop().await;

    let (server, mut client) = benchmark_reader(data.path()).await;
    let mut prior_visits = None;
    for decoys in [0..256, 256..320] {
        let baseline = decoys.end + 1;
        for start in decoys.clone().step_by(25) {
            let texts = (start..(start + 25).min(decoys.end))
                .map(|n| format!("inventory unrelated filler {n}"));
            encode_batch(&mut client, texts).await;
        }
        let (_, response) = client
            .call(RequestBody::Recall(brain_protocol::RecallRequest {
                act_as: SPACE.act_as(SUBJECT),
                trace: true,
                ..support_exchange::request(BENCH_CUE, 100)
            }))
            .await;
        let ResponseBody::Recall(answer) = response else {
            panic!("RECALL failed: {response:?}");
        };
        let trace = answer.trace.expect("requested ranking trace");
        let lexical = trace
            .retrievers
            .iter()
            .find(|lane| lane.name == brain_protocol::RetrieverNameWire::Lexical)
            .expect("lexical lane");
        assert!(lexical.candidate_count as usize >= baseline, "{lexical:?}");
        assert_eq!(trace.occurrence.seeds, 1);
        assert_eq!(trace.occurrence.admissions, 1);
        assert_eq!(trace.occurrence.cap, None);
        assert!((2..=64).contains(&trace.occurrence.visited));
        if let Some(prior) = prior_visits {
            assert_eq!(trace.occurrence.visited, prior);
        }
        prior_visits = Some(trace.occurrence.visited);
        assert!(answer
            .memories
            .iter()
            .any(|hit| hit.memory_id == sources[1]));
        assert!(answer
            .memories
            .iter()
            .all(|hit| hit.memory_id != sources[2]));
    }
    server.stop().await;
}

async fn encode_batch(
    client: &mut support_derived::Client,
    texts: impl IntoIterator<Item = String>,
) -> Vec<u128> {
    let txn_id = *uuid::Uuid::now_v7().as_bytes();
    let (_, response) = client
        .call(RequestBody::TxnBegin(TxnBeginRequest {
            txn_id,
            timeout_seconds: 60,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    assert!(
        matches!(response, ResponseBody::TxnBegin(_)),
        "{response:?}"
    );
    let mut sources = Vec::new();
    for text in texts {
        let (_, response) = client
            .call(RequestBody::Encode(EncodeRequest {
                speaker: None,
                text,
                session_id: 0,
                txn_id: Some(txn_id),
                occurred_at_unix_nanos: None,
                act_as: SPACE.act_as(SUBJECT),
                wait: WaitMode::Ack,
                allow_duplicates: false,
            }))
            .await;
        let ResponseBody::Encode(encoded) = response else {
            panic!("fixture ENCODE preview failed: {response:?}");
        };
        sources.push(encoded.memory_id);
    }
    let (_, response) = client
        .call(RequestBody::TxnCommit(TxnCommitRequest { txn_id }))
        .await;
    let ResponseBody::TxnCommit(committed) = response else {
        panic!("fixture TXN_COMMIT failed: {response:?}");
    };
    assert_eq!(committed.operations_applied as usize, sources.len());
    sources
}

const BENCH_CUE: &str = "inventory";

async fn benchmark_reader(
    path: &std::path::Path,
) -> (support_harness::Server, support_derived::Client) {
    let embed = support_harness::KeywordDispatcher::new(&[], [0x34; 16]);
    embed.fail_texts(&[BENCH_CUE]);
    let server =
        support_harness::start_with_real_keystore_with_dispatcher_drain_disabled(path, embed).await;
    let client = support_derived::Client::connect(&server, &[SPACE.namespace]).await;
    (server, client)
}

async fn sample_warm_recall(
    client: &mut support_derived::Client,
    walk: bool,
) -> std::time::Duration {
    use std::time::Instant;

    for _ in 0..100 {
        let answer = recall(client, BENCH_CUE).await;
        assert_eq!(
            answer.memories.len(),
            1,
            "the benchmark cue serves its lexical seed"
        );
        let occurrence = answer
            .trace
            .as_ref()
            .expect("requested ranking trace")
            .occurrence;
        if walk {
            assert!((1..=4).contains(&occurrence.seeds), "{occurrence:?}");
            assert!(occurrence.visited > occurrence.seeds, "{occurrence:?}");
        } else {
            assert_eq!(occurrence, Default::default());
        }
        std::hint::black_box(answer);
    }
    let mut samples = Vec::with_capacity(1_000);
    for _ in 0..1_000 {
        let started = Instant::now();
        std::hint::black_box(recall(client, BENCH_CUE).await);
        samples.push(started.elapsed());
    }
    samples.sort_unstable();
    samples[989]
}

#[tokio::test]
#[ignore = "warm release latency comparison over 10,000 persisted occurrences"]
async fn warm_occurrence_p99_at_10k() {
    use std::time::Duration;

    const RECORDS_PER_TURN: usize = 8;
    const TURNS: usize = 10_000 / RECORDS_PER_TURN;
    let data = tempfile::tempdir().expect("isolated benchmark corpus");
    let (provider, script) = provider().await;
    let (server, mut client) = boot(data.path(), &provider).await;
    client.create_space(SPACE, SUBJECT).await;
    let mut events = Subscription::open(&server, SPACE).await;
    for start in (0..TURNS).step_by(25) {
        let texts = (start..(start + 25).min(TURNS)).map(|turn| {
            let text = if turn == 0 {
                "Alice catalogued eight specimens in the inventory.".into()
            } else {
                format!("Alice catalogued eight specimens in batch {turn}.")
            };
            let records = (0..RECORDS_PER_TURN)
                .map(|id| record(id as u16, &text, "occurrence", &[("actor", "Alice")]))
                .collect();
            script
                .lock()
                .expect("fixture script")
                .insert(text.clone(), payload(&[("Alice", "brain:Person")], records));
            text
        });
        let sources = encode_batch(&mut client, texts).await;
        events.wait_for_extraction(&sources).await;
    }
    let alice = holder(&mut client, SPACE).await;
    server.stop().await;
    assert_eq!(provider.completions(), TURNS);
    println!("published {TURNS} evidence turns for 10,000 occurrences");

    let (server, mut client) = benchmark_reader(data.path()).await;
    let with_walk = sample_warm_recall(&mut client, true).await;
    server.stop().await;

    let db = read(data.path(), SPACE);
    {
        let txn = db.read_txn().expect("measure the published corpus");
        assert_eq!(
            count(&txn, alice, OccurrenceRole::Actor, None, 1).count,
            Some(10_000)
        );
    }
    let txn = db.write_txn().expect("prepare benchmark control");
    // The occurrence walk checks this table before probing any role indexes.
    let headers = redb::TableDefinition::<([u8; 16], u16), &[u8]>::new("occurrence_headers");
    assert!(txn
        .delete_table(headers)
        .expect("disable occurrence walk in benchmark store"));
    txn.commit().expect("publish benchmark control");
    drop(db);

    let (server, mut client) = benchmark_reader(data.path()).await;
    let without_walk = sample_warm_recall(&mut client, false).await;
    server.stop().await;
    assert_eq!(provider.completions(), TURNS);
    let db = read(data.path(), SPACE);
    let txn = db.read_txn().expect("read benchmark control");
    assert!(!brain_metadata::has_occurrence_index(&txn).expect("check benchmark control"));
    let added = with_walk.saturating_sub(without_walk);
    println!("10k warm recall p99 with={with_walk:?} without={without_walk:?} added={added:?}");
    assert!(added <= Duration::from_millis(1));
}
