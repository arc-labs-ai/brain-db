#![cfg(target_os = "linux")]

mod support_derived;
mod support_exchange;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;
mod support_occurrence;

use std::path::Path;

use brain_core::{EntityId, MemoryId};
use brain_metadata::{
    occurrence_peers, occurrence_seeds, OccurrencePeer, OccurrencePosting, OccurrenceRole,
};
use brain_server::config;
use serde_json::json;
use support_derived::{active_records, Subscription};
use support_occurrence::*;

const ALICE: (&str, &str) = ("Alice", "fixture:Person");
const ACTOR: OccurrenceRole = OccurrenceRole::Actor;

fn snapshot(
    path: &Path,
    holder: EntityId,
    source: MemoryId,
) -> (Vec<OccurrencePosting>, Vec<OccurrencePeer>) {
    let db = read(path, SPACE);
    let txn = db.read_txn().expect("generation snapshot");
    let page = count(&txn, holder, ACTOR, None, 64);
    assert!(page.complete);
    assert_eq!(page.count, Some(page.postings.len() as u64));
    for member in &page.postings {
        let seeds = occurrence_seeds(&txn, member.source, 8).expect("member evidence");
        assert!(seeds.iter().any(|seed| seed.local_id == member.local_id
            && seed
                .roles
                .iter()
                .any(|role| role.entity == holder && role.role == ACTOR)));
    }
    let peers = occurrence_peers(&txn, source, 0, 64).expect("cited peers");
    assert!(peers.complete);
    (page.postings, peers.peers)
}

#[tokio::test]
async fn occurrence_identity_and_forget() {
    let path = tempfile::tempdir().expect("isolated storage");
    let (provider, script) = provider().await;
    let (server, mut client) = boot(path.path(), &provider).await;
    client.create_space(SPACE, SUBJECT).await;
    server.stop().await;
    let (_, records) = active_records(path.path(), SPACE, None);
    let checkpoint = path.path().join("before-occurrences.redb");
    std::fs::copy(&records, &checkpoint).expect("checkpoint before publication");

    let (server, mut client) = boot(path.path(), &provider).await;
    let mut events = Subscription::open(&server, SPACE).await;
    let actor = &[("actor", "Alice")];
    let first = "Alice catalogued amber.";
    let second = "Alice catalogued jade.";
    let adjacent = format!("{first} {second}");
    let original = write(
        &mut client,
        &mut events,
        &script,
        SPACE,
        &adjacent,
        payload(
            &[ALICE],
            vec![
                record(0, first, "occurrence", actor),
                record(1, second, "occurrence", actor),
            ],
        ),
    )
    .await;
    let mut reports = Vec::new();
    for (turn, quote) in [
        ("Alice confirmed that same amber entry.", first),
        ("Alice confirmed one of those entries.", adjacent.as_str()),
    ] {
        let mut report = record(0, turn, "occurrence", actor);
        report["link"] = json!({"kind": "same_occurrence", "turn": format!("{:032x}", u128::from(original)), "quote": quote});
        script
            .lock()
            .expect("fixture script")
            .insert(turn.into(), payload(&[ALICE], vec![report]));
        let session = 10 + reports.len() as u64;
        let id = support_exchange::encode(&mut client, SPACE, SUBJECT, session, turn, None).await;
        events.wait_for_extraction(&[id]).await;
        reports.push(MemoryId::from_raw(id));
    }
    let alice = holder(&mut client, SPACE).await;
    let completion_calls = provider.completions();
    server.stop().await;
    let before = snapshot(path.path(), alice, original);
    assert!(before
        .0
        .iter()
        .any(|member| member.identity_source == reports[1]));

    std::fs::copy(&checkpoint, &records).expect("rewind records to force WAL replay");
    let (server, _) = boot(path.path(), &provider).await;
    server.stop().await;
    assert_eq!(snapshot(path.path(), alice, original), before);
    assert_eq!(provider.completions(), completion_calls);

    let (server, mut client) = boot(path.path(), &provider).await;
    client.forget(SPACE, SUBJECT, u128::from(original)).await;
    let answer = recall(&mut client, "Alice catalogued").await;
    assert!(answer
        .memories
        .iter()
        .all(|hit| hit.memory_id != u128::from(original)));
    server.stop().await;
    let (members, peers) = snapshot(path.path(), alice, original);
    assert!(peers.is_empty());
    assert_eq!(members.len(), 2);
    assert!(members
        .iter()
        .all(|member| member.source == member.identity_source));
    let db = read(path.path(), SPACE);
    let txn = db.read_txn().expect("generation after FORGET");
    assert!(occurrence_seeds(&txn, original, 8)
        .expect("forgotten roles")
        .is_empty());
    assert_eq!(before.0.len(), 3);
    assert_eq!(
        before.1,
        [OccurrencePeer {
            source: reports[0],
            local_id: 0
        }]
    );
}

#[tokio::test]
async fn occurrence_counts_as_of() {
    let path = tempfile::tempdir().expect("isolated storage");
    let (provider, script) = provider().await;
    let (server, mut client) = boot(path.path(), &provider).await;
    client.create_space(SPACE, SUBJECT).await;
    client.create_space(SIBLING, SUBJECT).await;
    let mut events = Subscription::open(&server, SPACE).await;
    let mut sibling_events = Subscription::open(&server, SIBLING).await;
    let typed = |who| [ALICE, (who, "fixture:Person"), (who, "fixture:Concept")];
    for (turn, who) in [
        ("Alice catalogues for Bruno.", "Bruno"),
        ("Alice still catalogues for BRUNO.", "BRUNO"),
        ("Alice catalogues for Celia.", "Celia"),
        ("Alice catalogues for Dina.", "Dina"),
    ] {
        let assertion = record(
            0,
            turn,
            "state",
            &[("actor", "Alice"), ("beneficiary", who)],
        );
        write(
            &mut client,
            &mut events,
            &script,
            SPACE,
            turn,
            payload(&typed(who), vec![assertion]),
        )
        .await;
    }
    let turn = "Alice no longer catalogues for Celia.";
    let mut cessation = record(
        0,
        turn,
        "state",
        &[("actor", "Alice"), ("beneficiary", "Celia")],
    );
    cessation["polarity"] = json!("negated");
    write(
        &mut client,
        &mut events,
        &script,
        SPACE,
        turn,
        payload(&typed("Celia"), vec![cessation]),
    )
    .await;
    let turn = "Alice catalogues for Ezra.";
    write(
        &mut client,
        &mut sibling_events,
        &script,
        SIBLING,
        turn,
        payload(
            &typed("Ezra"),
            vec![record(
                0,
                turn,
                "state",
                &[("actor", "Alice"), ("beneficiary", "Ezra")],
            )],
        ),
    )
    .await;
    let calls = provider.completions();
    let retry = client
        .encode(SPACE, SUBJECT, "Alice catalogues for Dina.")
        .await;
    assert!(retry.was_deduplicated);
    let alice = holder(&mut client, SPACE).await;
    let members = [
        EntityId::from_bytes(client.extracted_entity(SPACE, "Bruno").await.0),
        EntityId::from_bytes(client.extracted_entity(SPACE, "Dina").await.0),
    ];
    let sibling = holder(&mut client, SIBLING).await;
    server.stop().await;
    assert_eq!(provider.completions(), calls);

    let db = read(path.path(), SPACE);
    let txn = db.read_txn().expect("generation snapshot");
    let full = count(&txn, alice, ACTOR, None, 64);
    assert!(full.complete);
    assert_eq!(full.count, Some(2));
    assert_eq!(full.postings.len(), 2);
    for entity in members {
        assert!(full
            .postings
            .iter()
            .any(|posting| posting.object == Some(entity)));
    }

    for kind in [None, Some("Person"), Some("Concept")] {
        let cutoff = count(&txn, alice, ACTOR, kind, 1);
        assert_eq!(cutoff.count, Some(2));
        assert_eq!(cutoff.visited, 1);
        assert_eq!(cutoff.postings.len(), 1);
        assert!(!cutoff.complete, "a partial page cannot claim completeness");
    }
    assert_eq!(
        count(&txn, alice, OccurrenceRole::Place, None, 64).count,
        Some(0)
    );
    assert_eq!(
        count(&txn, alice, ACTOR, Some("Organization"), 64).count,
        Some(0)
    );
    assert_eq!(
        brain_metadata::occurrence_distinct(&txn, alice, ACTOR, "brain:borrowed", None, 64)
            .expect("unrelated predicate")
            .count,
        Some(0)
    );
    let db = read(path.path(), SIBLING);
    let txn = db.read_txn().expect("sibling generation snapshot");
    assert_eq!(count(&txn, sibling, ACTOR, None, 64).count, Some(1));
}

#[tokio::test]
async fn occurrence_forget_withdraws_source_roles_and_members() {
    let path = tempfile::tempdir().expect("isolated storage");
    let (provider, script) = provider().await;
    let (server, mut client) = boot(path.path(), &provider).await;
    client.create_space(SPACE, SUBJECT).await;
    let mut events = Subscription::open(&server, SPACE).await;
    let text = "Alice catalogued amber.";
    let source = write(
        &mut client,
        &mut events,
        &script,
        SPACE,
        text,
        payload(
            &[ALICE],
            vec![record(0, text, "occurrence", &[("actor", "Alice")])],
        ),
    )
    .await;
    let alice = holder(&mut client, SPACE).await;
    server.stop().await;
    assert_eq!(snapshot(path.path(), alice, source).0.len(), 1);

    let (server, mut client) = boot(path.path(), &provider).await;
    client.forget(SPACE, SUBJECT, u128::from(source)).await;
    server.stop().await;
    let db = read(path.path(), SPACE);
    let txn = db.read_txn().expect("generation after FORGET");
    assert!(occurrence_seeds(&txn, source, 8)
        .expect("read roles")
        .is_empty());
    let members = count(&txn, alice, ACTOR, None, 64);
    assert_eq!(members.count, Some(0));
    assert!(members.postings.is_empty());
    assert!(members.complete);
    let postings = brain_metadata::occurrence_postings(&txn, alice, ACTOR, PREDICATE, u64::MAX, 64)
        .expect("read role postings");
    assert!(postings.postings.is_empty());
}
