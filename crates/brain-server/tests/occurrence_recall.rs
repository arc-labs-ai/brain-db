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

    for name in ["", "A. Alice"] {
        let answer = named_recall(&mut client, "inventory", name).await;
        let mut hits: Vec<_> = answer.memories.iter().map(|hit| hit.memory_id).collect();
        hits.sort_unstable();
        let mut expected = vec![sources[0], sources[1], sources[4]];
        expected.sort_unstable();
        assert_eq!(
            hits, expected,
            "a named participant's occurrences without cue evidence stay out ({name:?})"
        );
        let walk = answer.trace.expect("requested trace").occurrence;
        assert_eq!(walk.admissions, 0, "{walk:?}");
        assert!(walk.seeds >= 1, "{walk:?}");
        assert!(walk.visited <= VISITS, "{walk:?}");
        assert_eq!(walk.cap, None, "{walk:?}");
    }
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
