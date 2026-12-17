#![cfg(target_os = "linux")]

mod support_compose;
mod support_derived;
mod support_exchange;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;
mod support_occurrence;

use brain_protocol::shared::enums::RetrieverNameWire;
use brain_server::config;
use support_derived::Subscription;
use support_occurrence::*;

/// A cue that names an entity gets graph-lane candidates: the memories the
/// walk reaches from that entity are reported by the graph lane even when
/// another lane already ranked them, and a memory several facts long does not
/// spend the walk before it follows the entity's neighbours. Three unrelated
/// domains.
#[tokio::test]
async fn a_cue_naming_an_entity_gets_graph_lane_candidates() {
    let data = tempfile::tempdir().expect("isolated storage");
    let (provider, script) = provider().await;
    let (server, mut client) = boot(data.path(), &provider).await;
    create(&server, &mut client, SPACE).await;
    let mut events = Subscription::open(&server, SPACE).await;
    let domains = [
        (
            "What does K. Priya manage?",
            "K. Priya manages warehouse north. K. Priya hired L. Chen. K. Priya audits the dock.",
            [
                ("K. Priya manages warehouse north.", "K. Priya", "warehouse north"),
                ("K. Priya hired L. Chen.", "K. Priya", "L. Chen"),
                ("K. Priya audits the dock.", "K. Priya", "the dock"),
            ],
            ("L. Chen repaired the forklift.", "L. Chen", "the forklift"),
        ),
        (
            "What did R. Okafor prescribe?",
            "R. Okafor prescribed amlodipine. R. Okafor referred S. Mensah. R. Okafor reviewed the chart.",
            [
                ("R. Okafor prescribed amlodipine.", "R. Okafor", "amlodipine"),
                ("R. Okafor referred S. Mensah.", "R. Okafor", "S. Mensah"),
                ("R. Okafor reviewed the chart.", "R. Okafor", "the chart"),
            ],
            ("S. Mensah reported dizziness.", "S. Mensah", "dizziness"),
        ),
        (
            "What does M. Ruiz rent?",
            "M. Ruiz rents apartment twelve. M. Ruiz pays T. Osei. M. Ruiz signed the lease.",
            [
                ("M. Ruiz rents apartment twelve.", "M. Ruiz", "apartment twelve"),
                ("M. Ruiz pays T. Osei.", "M. Ruiz", "T. Osei"),
                ("M. Ruiz signed the lease.", "M. Ruiz", "the lease"),
            ],
            ("T. Osei repainted the hallway.", "T. Osei", "the hallway"),
        ),
    ];
    let mut written = Vec::new();
    for (cue, text, facts, (hop_text, hop_subject, hop_object)) in domains {
        let named = u128::from(
            write(
                &mut client,
                &mut events,
                &script,
                SPACE,
                text,
                facts
                    .iter()
                    .map(|(quote, subject, object)| fact(quote, subject, object))
                    .collect(),
            )
            .await,
        );
        let hop = u128::from(
            write(
                &mut client,
                &mut events,
                &script,
                SPACE,
                hop_text,
                vec![fact(hop_text, hop_subject, hop_object)],
            )
            .await,
        );
        written.push((cue, named, hop));
    }

    for (cue, named, hop) in written {
        let answer = recall(&mut client, cue).await;
        let trace = answer.trace.as_ref().expect("requested trace");
        let graph = trace
            .retrievers
            .iter()
            .find(|lane| lane.name == RetrieverNameWire::Graph)
            .expect("the graph lane ran");
        assert!(
            graph.candidate_count >= 1,
            "{cue:?}: graph lane returned no candidate: {:?} {:?}",
            trace.occurrence,
            trace.diagnostics
        );
        assert!(
            trace.diagnostics.graph_peer_ids.contains(&named),
            "{cue:?}: the memory naming the entity is a graph candidate: {:?}",
            trace.diagnostics
        );
        let hit = answer
            .memories
            .iter()
            .find(|hit| hit.memory_id == named)
            .expect("the memory naming the entity is returned");
        assert!(
            hit.contributing_retrievers
                .contains(&RetrieverNameWire::Graph),
            "{cue:?}: {:?}",
            hit.contributing_retrievers
        );
        assert!(
            answer.memories.iter().any(|hit| hit.memory_id == hop),
            "{cue:?}: the walk follows the named entity's neighbour: {:?}",
            trace.diagnostics
        );
    }
    drop(events);
    server.stop().await;
}
