//! The five-memory ladder end to end, over the composer shapes a live run
//! returned: a person who works somewhere and lives in a city, a colleague
//! met by first name, a recurring call, a dated event presenting a product
//! named after its maker, and a move between cities.
//!
//! Guarantees: every write settles; each referent is one entity of its kind,
//! its first-name mentions merged into it; relations join the people, places
//! and organisation; the move supersedes the earlier residence and closes its
//! edge; the recurrence keeps its rule; the dated event keeps its day; current,
//! history, temporal and multi-hop recalls each find their memory. And the
//! guards: an unrelated question matches nothing, the product stays apart from
//! its maker, the old city is no longer an open residence, a one-hop walk
//! stops at one hop, and a history read never sees the later move.

use std::collections::BTreeSet;

use brain_core::nodes::relation::GenericRelationSlot;
use brain_protocol::ops::memory::RecallRelevanceWire;
use brain_protocol::{ClaimStateWire, EvidenceRefWire, StatementView};

use crate::fixtures::{self, AMSTERDAM, BERLIN, HALCYON, LISBON, MUNICH, PRIYA, ROBOT, TOMASZ};
use crate::harness::{
    is_affirmed, is_current, is_open, object_entity, Direction, Lab, Setup, Written,
};

const WORKS_LIVES: usize = 0;
const COLLEAGUE: usize = 1;
const RECURRING_CALL: usize = 2;
const DATED_EVENT: usize = 3;
const MOVED: usize = 4;

/// The ladder's space with all five memories written in order, each settled.
async fn ladder() -> (Lab, Vec<Written>) {
    let mut lab = Lab::boot(Setup::default().synonyms(&[
        ("live", 1),
        ("reside", 1),
        ("work", 2),
        ("employ", 2),
    ]))
    .await;
    let mut written = Vec::new();
    for (memory, composition) in fixtures::ladder() {
        written.push(lab.write(&memory, &composition).await.settled());
    }
    (lab, written)
}

/// The memories a claim cites as evidence.
fn evidence(statement: &StatementView) -> Vec<u128> {
    let EvidenceRefWire::Inline(memories) = &statement.evidence;
    memories
        .iter()
        .map(|bytes| u128::from_be_bytes(*bytes))
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_ladder_write_settles_with_facts_and_the_space_reports_no_failure() {
    let (mut lab, written) = ladder().await;
    for write in &written {
        let (entities, statements) = write.extracted().expect("an extraction verdict");
        assert!(
            entities + statements > 0,
            "memory {} derived nothing",
            write.memory
        );
        assert!(write.failed_stages().is_empty(), "{:?}", write.events);
    }
    let status = lab.status().await;
    assert!(status.settled, "{status:?}");
    assert_eq!(status.failed_writes, 0, "{status:?}");
    assert!(
        status.settled_through_lsn >= written[MOVED].lsn,
        "{status:?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn each_ladder_referent_is_one_entity_of_its_kind() {
    let (mut lab, _) = ladder().await;
    for (name, kind) in [
        (PRIYA, "person"),
        ("Priya", "person"),
        (TOMASZ, "person"),
        ("Tomasz", "person"),
        (HALCYON, "organization"),
        (BERLIN, "place"),
        (LISBON, "place"),
        (AMSTERDAM, "place"),
        (MUNICH, "place"),
        (ROBOT, "thing"),
    ] {
        let entity = lab.entity(name).await;
        assert_eq!(entity.kind.as_deref(), Some(kind), "{name}: {entity:?}");
    }
    assert_eq!(
        lab.entity("Priya").await.entity_id,
        lab.entity(PRIYA).await.entity_id,
        "the first name names the full-name entity"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn first_name_mentions_across_memories_merge_into_the_full_name_entity() {
    let (mut lab, written) = ladder().await;
    let priya = lab.entity(PRIYA).await.entity_id;
    let cited: BTreeSet<u128> = lab
        .statements()
        .await
        .iter()
        .filter(|claim| claim.subject == priya || object_entity(claim) == Some(priya))
        .flat_map(evidence)
        .collect();
    let mentioned: BTreeSet<u128> = [WORKS_LIVES, COLLEAGUE, RECURRING_CALL, DATED_EVENT, MOVED]
        .iter()
        .map(|index| written[*index].memory)
        .collect();
    assert_eq!(
        cited, mentioned,
        "every memory naming Priya cites the one entity"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn relations_join_the_person_to_her_employer_colleague_and_current_city() {
    let (mut lab, _) = ladder().await;
    let priya = lab.entity(PRIYA).await.entity_id;
    let tomasz = lab.entity(TOMASZ).await.entity_id;
    for (a, b, label) in [
        (priya, lab.entity(HALCYON).await.entity_id, "employer"),
        (priya, tomasz, "colleague"),
        (priya, lab.entity(AMSTERDAM).await.entity_id, "current city"),
        (
            tomasz,
            lab.entity(LISBON).await.entity_id,
            "colleague's city",
        ),
    ] {
        let between = lab.relations_between(a, b).await;
        assert!(
            between
                .iter()
                .any(|relation| is_open(relation) && is_affirmed_relation(relation)),
            "no open affirmed relation joins the {label}: {between:?}"
        );
    }
    lab.stop().await;
}

fn is_affirmed_relation(relation: &brain_protocol::RelationView) -> bool {
    relation.polarity == brain_core::nodes::Polarity::Positive
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_two_hop_walk_reaches_the_colleagues_city_through_the_colleague() {
    let (mut lab, _) = ladder().await;
    let priya = lab.entity(PRIYA).await.entity_id;
    let tomasz = lab.entity(TOMASZ).await.entity_id;
    let lisbon = lab.entity(LISBON).await.entity_id;
    let walk = lab.walk(priya, Direction::Both, 2).await;
    for reached in [
        lab.entity(HALCYON).await.entity_id,
        tomasz,
        lab.entity(AMSTERDAM).await.entity_id,
        lisbon,
    ] {
        assert!(walk.reached().contains(&reached), "{walk:?}");
    }
    assert!(walk.has_path(priya, &[tomasz, lisbon]), "{walk:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_one_hop_walk_does_not_reach_the_colleagues_city() {
    let (mut lab, _) = ladder().await;
    let priya = lab.entity(PRIYA).await.entity_id;
    let lisbon = lab.entity(LISBON).await.entity_id;
    let walk = lab.walk(priya, Direction::Both, 1).await;
    assert!(
        walk.reached().contains(&lab.entity(TOMASZ).await.entity_id),
        "{walk:?}"
    );
    assert!(!walk.reached().contains(&lisbon), "{walk:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_move_supersedes_the_earlier_residence_with_the_new_city() {
    let (mut lab, written) = ladder().await;
    let priya = lab.entity(PRIYA).await.entity_id;
    let berlin = lab.entity(BERLIN).await.entity_id;
    let amsterdam = lab.entity(AMSTERDAM).await.entity_id;
    let earlier: Vec<_> = lab
        .claims_between(priya, berlin)
        .await
        .into_iter()
        .filter(|claim| evidence(claim) == [written[WORKS_LIVES].memory])
        .collect();
    let [earlier] = earlier.as_slice() else {
        panic!("one residence claim from the first memory: {earlier:?}");
    };
    assert_eq!(earlier.state, ClaimStateWire::Superseded, "{earlier:?}");
    let current = lab.claims_between(priya, amsterdam).await;
    let successor = current
        .iter()
        .find(|claim| claim.statement_id == earlier.superseded_by)
        .unwrap_or_else(|| panic!("the earlier residence names its successor: {current:?}"));
    assert!(
        is_current(successor) && is_affirmed(successor),
        "{successor:?}"
    );
    assert_eq!(successor.supersedes, earlier.statement_id);
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn after_the_move_the_old_city_is_no_open_affirmed_residence() {
    let (mut lab, _) = ladder().await;
    let priya = lab.entity(PRIYA).await.entity_id;
    let berlin = lab.entity(BERLIN).await.entity_id;
    for claim in lab.claims_between(priya, berlin).await {
        assert!(
            !(is_current(&claim) && is_affirmed(&claim) && open_window(&claim)),
            "an affirmed residence in the old city is still current and open: {claim:?}"
        );
    }
    // The move's origin edge records where the change started and stays.
    for relation in lab
        .relations_between(priya, berlin)
        .await
        .into_iter()
        .filter(|relation| !is_origin(relation))
    {
        assert!(
            !(is_open(&relation) && is_affirmed_relation(&relation)),
            "an affirmed edge to the old city is still open: {relation:?}"
        );
    }
    lab.stop().await;
}

fn is_origin(relation: &brain_protocol::RelationView) -> bool {
    relation
        .identity
        .open_label
        .as_ref()
        .and_then(|label| label.role.as_ref())
        .is_some_and(|role| role.slot() == GenericRelationSlot::Origin)
}

fn open_window(claim: &StatementView) -> bool {
    matches!(claim.valid_to_unix_nanos, 0 | u64::MAX)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_product_named_after_its_maker_is_not_the_maker() {
    let (mut lab, _) = ladder().await;
    let product = lab.entity(ROBOT).await;
    let maker = lab.entity(HALCYON).await;
    assert_ne!(product.entity_id, maker.entity_id);
    assert_eq!(product.kind.as_deref(), Some("thing"));
    assert_eq!(maker.kind.as_deref(), Some("organization"));
    lab.stop().await;
}

/// The stored time object of the memory's first assertion that carries one.
async fn stored_time(lab: &mut Lab, memory: u128) -> serde_json::Value {
    lab.assertions(memory)
        .await
        .iter()
        .flat_map(|assertion| {
            assertion["circumstances"]
                .as_array()
                .cloned()
                .unwrap_or_default()
        })
        .find_map(|circumstance| {
            (circumstance["slot"] == "time").then(|| circumstance["value"]["time"].clone())
        })
        .expect("a stored time")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_recurring_call_keeps_its_rule_and_is_marked_recurring() {
    let (mut lab, written) = ladder().await;
    let memory = written[RECURRING_CALL].memory;
    let assertions = lab.assertions(memory).await;
    assert!(
        assertions
            .iter()
            .any(|assertion| assertion["recurrence"] == "recurring"),
        "{assertions:?}"
    );
    let time = stored_time(&mut lab, memory).await;
    let rule = time["rule"].as_str().unwrap_or_default();
    assert!(
        rule.contains("FREQ=MONTHLY") && rule.contains("BYDAY=1MO"),
        "{time}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_recurring_call_is_never_stored_as_one_date() {
    let (mut lab, written) = ladder().await;
    let time = stored_time(&mut lab, written[RECURRING_CALL].memory).await;
    let value = time["value"].as_str().unwrap_or_default();
    assert!(
        value.is_empty() || value.contains('/') || value.starts_with('T'),
        "a repetition is dated as one occurrence: {time}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_dated_event_keeps_its_day() {
    let (mut lab, written) = ladder().await;
    let time = stored_time(&mut lab, written[DATED_EVENT].memory).await;
    assert_eq!(time["value"], "2025-03-14", "{time}");
    assert_eq!(time["precision"], "Day", "{time}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn current_state_recall_ranks_the_move_above_the_earlier_residence() {
    let (mut lab, written) = ladder().await;
    let recalled = lab.recall("Where does Priya live now?").await;
    assert_eq!(recalled.relevance(), RecallRelevanceWire::Matched);
    assert!(recalled.degraded().is_none());
    recalled.assert_within(written[MOVED].memory, 3);
    let moved = recalled.rank(written[MOVED].memory);
    let earlier = recalled.rank(written[WORKS_LIVES].memory);
    assert!(
        earlier.is_none_or(|earlier| moved < Some(earlier)),
        "the earlier residence ranks above the move: {:?}",
        recalled.ids()
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn employer_recall_matches_the_memory_naming_where_the_person_works() {
    let (mut lab, written) = ladder().await;
    let recalled = lab.recall("Where does Priya Raman work?").await;
    assert_eq!(recalled.relevance(), RecallRelevanceWire::Matched);
    assert!(recalled.degraded().is_none());
    recalled.assert_within(written[WORKS_LIVES].memory, 3);
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn history_recall_as_of_before_the_move_finds_the_earlier_residence() {
    let (mut lab, written) = ladder().await;
    let recalled = lab
        .recall_as_of("Where does Priya live?", written[DATED_EVENT].ingested_at)
        .await;
    assert_eq!(recalled.relevance(), RecallRelevanceWire::Matched);
    recalled.assert_within(written[WORKS_LIVES].memory, 3);
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn history_recall_as_of_before_the_move_never_returns_the_move() {
    let (mut lab, written) = ladder().await;
    let recalled = lab
        .recall_as_of("Where does Priya live?", written[DATED_EVENT].ingested_at)
        .await;
    recalled.assert_absent(written[MOVED].memory);
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn temporal_recall_finds_the_event_of_the_asked_day() {
    let (mut lab, written) = ladder().await;
    let recalled = lab.recall("What happened on 14 March 2025?").await;
    assert_eq!(recalled.relevance(), RecallRelevanceWire::Matched);
    recalled.assert_within(written[DATED_EVENT].memory, 3);
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn multi_hop_recall_finds_where_the_colleague_lives() {
    let (mut lab, written) = ladder().await;
    let natural = lab.recall("Where does Priya's colleague live?").await;
    assert_eq!(natural.relevance(), RecallRelevanceWire::Matched);
    natural.assert_within(written[COLLEAGUE].memory, 3);

    use crate::harness::{Composition, Fact, Kind, Memory, Role};
    let first = "Node Rhea connects Node Sagan";
    let second = "Node Sagan occupies Sector Vega";
    let composition = Composition::new()
        .fact(
            Fact::new(first, "connect", "provide a connection")
                .subject(Role::named("Node Rhea", Kind::Thing))
                .object(Role::named("Node Sagan", Kind::Thing)),
        )
        .fact(
            Fact::new(second, "occupy", "be positioned within an area")
                .subject(Role::named("Node Sagan", Kind::Thing))
                .object(Role::named("Sector Vega", Kind::Place)),
        )
        .name("Node Rhea", Kind::Thing)
        .name("Node Sagan", Kind::Thing)
        .name("Sector Vega", Kind::Place);
    let source = lab
        .write(&Memory::new(&format!("{first}. {second}.")), &composition)
        .await
        .settled();
    let mut request =
        crate::harness::reads::recall_request(crate::harness::SPACE, "Node Rhea connect occupy");
    request.include_graph = true;
    let recalled = lab.recall_with(request).await;
    let cited_path = recalled.frame.paths.iter().find(|path| {
        path.is_complete()
            && path.edges().len() == 2
            && path.edges().iter().all(|edge| {
                edge.memories
                    .iter()
                    .any(|citation| citation.memory_id == source.memory)
            })
    });
    let trace = recalled.frame.trace.as_ref().expect("recall trace");
    assert!(
        cited_path.is_some(),
        "paths={:?}, walk={:?}, slots={:?}",
        recalled.frame.paths,
        trace.walk,
        trace
            .diagnostics
            .multihop
            .as_ref()
            .and_then(|detail| detail.slots.as_ref()),
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unrelated_question_over_the_ladder_is_no_match() {
    let (mut lab, _) = ladder().await;
    let recalled = lab
        .recall("What is the warranty period of the dishwasher?")
        .await;
    assert_eq!(recalled.relevance(), RecallRelevanceWire::NoMatch);
    assert!(recalled.ids().is_empty(), "{:?}", recalled.ids());
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn property_recall_binds_the_source_predicate_without_changing_the_claim_key() {
    use brain_protocol::ops::memory::PremiseStateWire;

    use crate::harness::{Composition, Fact, Kind, Memory, Role, Values};

    let mut lab = Lab::boot(Setup::default()).await;
    let fact = Fact::new("Valve Alpha feeds into Loop Omega", "feed into", "supply a circuit")
        .with(
            "predicate",
            serde_json::json!({
                "base_form": "feed into", "definition": "supply a circuit", "text": "feeds into", "symmetric": false
            }),
        )
        .subject(Role::named("Valve Alpha", Kind::Thing))
        .object(Role::named("Loop Omega", Kind::Thing))
        .property("supply circuit", Values::One);
    let composition = Composition::new()
        .fact(fact)
        .name("Valve Alpha", Kind::Thing)
        .name("Loop Omega", Kind::Thing);
    let written = lab
        .write(
            &Memory::new("Valve Alpha feeds into Loop Omega."),
            &composition,
        )
        .await
        .settled();
    let valve = lab.entity("Valve Alpha").await.entity_id;
    let circuit = lab.entity("Loop Omega").await.entity_id;
    let statements = lab.claims_between(valve, circuit).await;
    assert_eq!(statements.len(), 1);
    let claim = &statements[0];
    assert!(claim.predicate.contains("supply_circuit"));
    for cue in [
        "What does Valve Alpha feed?",
        "Valve Alpha feeds into what?",
    ] {
        let recalled = lab.recall(cue).await;
        let premise = recalled
            .premise()
            .expect("source wording binds the property");
        assert_eq!(premise.state, PremiseStateWire::Supported, "{cue}");
        assert_eq!(premise.found, [valve], "{cue}");
        assert!(
            premise.claims.iter().any(|evidence| {
                evidence.statement == claim.statement_id && evidence.memory == written.memory
            }),
            "{cue}: {premise:?}"
        );
    }
    let implied = Fact::new(
        "Valve Beta supplies Loop Sigma",
        "prime",
        "prepare a circuit",
    )
    .subject(Role::named("Valve Beta", Kind::Thing))
    .object(Role::named("Loop Sigma", Kind::Thing))
    .property("return circuit", Values::One)
    .inferred();
    let composition = Composition::new()
        .fact(implied)
        .name("Valve Beta", Kind::Thing)
        .name("Loop Sigma", Kind::Thing);
    lab.write(
        &Memory::new("Valve Beta supplies Loop Sigma."),
        &composition,
    )
    .await
    .settled();
    let stored_name = lab.recall("What is Valve Beta's return circuit?").await;
    assert_eq!(
        stored_name.premise().expect("the property is stored").state,
        PremiseStateWire::Supported,
    );
    let unstated_wording = lab.recall("What does Valve Beta prime?").await;
    assert!(
        unstated_wording.premise().is_none(),
        "the source did not write the implied predicate"
    );
    lab.stop().await;
}
