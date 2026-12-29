#![cfg(target_os = "linux")]

mod support_compose;
mod support_derived;
mod support_exchange;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;
mod support_occurrence;

use brain_protocol::{RecallRequest, RequestBody, ResponseBody, SpaceDeleteRequest};
use brain_server::config;
use support_derived::Subscription;
use support_occurrence::*;

const VISITS: usize = 64;

async fn named_recall(
    client: &mut support_derived::Client,
    cue: &str,
    name: &str,
) -> brain_protocol::ops::memory::RecallResponseFrame {
    let (_, response) = client
        .call(RequestBody::Recall(RecallRequest {
            act_as: SPACE.act_as(SUBJECT),
            trace: true,
            include_graph: true,
            subject_name: name.into(),
            ..support_exchange::request(cue, 10)
        }))
        .await;
    let ResponseBody::Recall(answer) = response else {
        panic!("RECALL failed: {response:?}");
    };
    assert!(answer.is_final);
    answer
}

#[tokio::test]
async fn occurrence_walk_admits_only_cue_evidence_within_its_visit_bound() {
    let data = tempfile::tempdir().expect("isolated storage");
    let (provider, script) = provider().await;
    let (server, mut client) = boot(data.path(), &provider).await;
    create(&server, &mut client, SPACE).await;
    let mut events = Subscription::open(&server, SPACE).await;
    let mut sources = Vec::new();
    for (text, subject, object) in [
        (
            "A. Alice finished the inventory of amber.",
            "A. Alice",
            "the inventory of amber",
        ),
        (
            "A. Alice filed the inventory entry for cobalt.",
            "A. Alice",
            "the inventory entry for cobalt",
        ),
        ("A. Alice catalogued jade.", "A. Alice", "jade"),
        (
            "B. Bruno catalogued coral for A. Alice.",
            "B. Bruno",
            "A. Alice",
        ),
        (
            "B. Bruno sorted the inventory of slate.",
            "B. Bruno",
            "the inventory of slate",
        ),
    ] {
        sources.push(u128::from(
            write(
                &mut client,
                &mut events,
                &script,
                SPACE,
                text,
                vec![fact(text, subject, object)],
            )
            .await,
        ));
    }
    let model_calls = provider.calls();

    let mut expected = vec![sources[0], sources[1], sources[4]];
    expected.sort_unstable();
    let answer = named_recall(&mut client, "inventory", "A. Alice").await;
    let hits: Vec<_> = answer.memories.iter().map(|hit| hit.memory_id).collect();
    let mut cue_hits = hits[..expected.len().min(hits.len())].to_vec();
    cue_hits.sort_unstable();
    assert_eq!(
        cue_hits, expected,
        "the cue's evidence ranks first: {hits:?}"
    );
    assert!(
        !hits.contains(&sources[2]),
        "the named participant is never a bridge: {hits:?}"
    );
    let walk = answer.trace.expect("requested trace").occurrence;
    // The unnamed participant of a cue hit bridges to its other occurrence,
    // admitted below every cue hit.
    for hop in &hits[expected.len()..] {
        assert_eq!(*hop, sources[3], "{hits:?}");
        assert!(
            walk.hop
                .paths
                .iter()
                .any(|path| path.target == *hop && path.seed == sources[4] && path.admitted),
            "{walk:?}"
        );
    }
    assert_eq!(walk.admissions, hits.len() - expected.len(), "{walk:?}");
    assert!(walk.seeds >= 1, "{walk:?}");
    assert!(walk.visited <= VISITS, "{walk:?}");
    assert_eq!(walk.cap, None, "{walk:?}");

    // Unnamed, the participant is the hop from the strong hits: the walk
    // admits that participant's other occurrences, and only those.
    let answer = named_recall(&mut client, "inventory", "").await;
    let hits: Vec<_> = answer.memories.iter().map(|hit| hit.memory_id).collect();
    let trace = answer.trace.expect("requested trace");
    assert!(
        expected.iter().all(|cue_hit| hits.contains(cue_hit)),
        "{hits:?}"
    );
    let hops: Vec<_> = hits.iter().filter(|hit| !expected.contains(hit)).collect();
    assert!(!hops.is_empty(), "{hits:?}");
    for hop in &hops {
        assert!([sources[2], sources[3]].contains(hop), "{hits:?}");
        assert!(
            trace.diagnostics.graph_peer_ids.contains(hop),
            "{:?}",
            trace.diagnostics
        );
    }
    assert!(trace.occurrence.visited <= VISITS, "{:?}", trace.occurrence);
    assert_eq!(
        provider.calls(),
        model_calls,
        "recall issued a chat completion"
    );

    client.forget(SPACE, SUBJECT, sources[0]).await;
    let answer = named_recall(&mut client, "inventory", "A. Alice").await;
    assert!(answer
        .memories
        .iter()
        .all(|hit| hit.memory_id != sources[0]));
    assert!(answer
        .memories
        .iter()
        .any(|hit| hit.memory_id == sources[1] && !hit.text.is_empty()));

    drop(events);
    let (_, deleted) = client
        .call(RequestBody::SpaceDelete(SpaceDeleteRequest {
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    assert!(matches!(deleted, ResponseBody::SpaceDelete(result) if result.existed));
    create(&server, &mut client, SPACE).await;
    let mut replacement = Subscription::open(&server, SPACE).await;
    let text = "A. Alice took the inventory of obsidian.";
    let fresh = u128::from(
        write(
            &mut client,
            &mut replacement,
            &script,
            SPACE,
            text,
            vec![fact(text, "A. Alice", "the inventory of obsidian")],
        )
        .await,
    );
    let answer = named_recall(&mut client, "inventory", "A. Alice").await;
    let ids: Vec<_> = answer.memories.iter().map(|hit| hit.memory_id).collect();
    assert_eq!(ids, [fresh], "only the active generation serves evidence");
    server.stop().await;
}

/// A cue that reaches one memory strongly also reaches, through the graph,
/// the other memories about a participant of that memory the cue never names
/// — the second hop of a two-memory question — in every domain, while a
/// memory sharing no participant with the hit is not reached by the walk.
#[tokio::test]
async fn a_strong_hit_admits_the_memories_its_unnamed_participant_bridges_to() {
    let data = tempfile::tempdir().expect("isolated storage");
    let (provider, script) = provider().await;
    let (server, mut client) = boot(data.path(), &provider).await;
    create(&server, &mut client, SPACE).await;
    let mut events = Subscription::open(&server, SPACE).await;
    let domains = [
        (
            "warehouse north manager",
            (
                "K. Priya manages warehouse north.",
                "K. Priya",
                "warehouse north",
            ),
            (
                "K. Priya fixed the payments leak.",
                "K. Priya",
                "the payments leak",
            ),
        ),
        (
            "amlodipine prescriber",
            (
                "R. Okafor prescribed amlodipine.",
                "R. Okafor",
                "amlodipine",
            ),
            ("R. Okafor trained in Lagos.", "R. Okafor", "Lagos"),
        ),
        (
            "apartment twelve tenant",
            (
                "M. Ruiz rents apartment twelve.",
                "M. Ruiz",
                "apartment twelve",
            ),
            ("M. Ruiz paid the deposit.", "M. Ruiz", "the deposit"),
        ),
    ];
    let mut written = Vec::new();
    for (cue, hit, hop) in domains {
        let mut ids = Vec::new();
        for (text, subject, object) in [hit, hop] {
            ids.push(u128::from(
                write(
                    &mut client,
                    &mut events,
                    &script,
                    SPACE,
                    text,
                    vec![fact(text, subject, object)],
                )
                .await,
            ));
        }
        written.push((cue, ids[0], ids[1]));
    }
    let unrelated_text = "T. Osei audited the vault.";
    let unrelated = u128::from(
        write(
            &mut client,
            &mut events,
            &script,
            SPACE,
            unrelated_text,
            vec![fact(unrelated_text, "T. Osei", "the vault")],
        )
        .await,
    );

    for (cue, hit, hop) in written {
        let answer = named_recall(&mut client, cue, "").await;
        let returned: Vec<_> = answer.memories.iter().map(|m| m.memory_id).collect();
        assert!(
            returned.contains(&hit),
            "{cue:?} reaches its hit: {returned:?}"
        );
        assert!(
            returned.contains(&hop),
            "{cue:?} reaches the hit's neighbour: {returned:?}"
        );
        let trace = answer.trace.expect("requested trace");
        assert!(
            trace.diagnostics.graph_seed_ids.contains(&hit),
            "{:?}",
            trace.diagnostics
        );
        assert!(
            trace.diagnostics.graph_peer_ids.contains(&hop),
            "the neighbour is reached by the walk alone: {:?}",
            trace.diagnostics
        );
        assert!(!trace.diagnostics.graph_peer_ids.contains(&unrelated));
        assert!(trace.occurrence.admissions >= 1, "{:?}", trace.occurrence);
        assert!(trace.occurrence.visited <= VISITS, "{:?}", trace.occurrence);
    }
    drop(events);
    server.stop().await;
}
