//! Every write stage of a memory runs, lands and is reported.
//!
//! A fact-bearing memory is acknowledged, then embedded, linked (auto and
//! temporal edges), extracted, its entities resolved, its claims indexed, its
//! text published to the lexical index and its claims embedded as statement
//! vectors. The space's stage stream reports each stage's completion and ends
//! the write `Settled`; SPACE_STATUS then reports nothing pending and no
//! failure. A write that derives nothing still settles, a deduplicated write
//! starts no stage, and one space's writes never appear in another's stream,
//! status or graph.

use brain_protocol::ops::subscribe::LifecycleState;
use brain_protocol::LifecycleStage;

use brain_protocol::LifecycleFailureCause;

use crate::harness::{
    Composition, Fact, Kind, Lab, Memory, Reply, Role, Setup, WriteEnd, Written, OTHER,
};

/// A repair shop note: a person, the shop and its city.
const REPAIRS: &str = "Ines Okafor repairs bicycles at Northgate Cycles in Porto.";
/// A sales note: another person, shop and city.
const SALES: &str = "Tomas Berg sells kayaks at Fjord Outfitters in Bergen.";
/// A later repair shop note on the same person, shop and city.
const SCOOTERS: &str = "Ines Okafor repairs scooters at Northgate Cycles in Porto.";
/// A delivery note: a courier and a depot.
const DELIVERY: &str = "Ada Mensah delivers parcels to the Riverside Depot.";
/// A note naming nobody and stating no fact a composer extracts.
const IDLE: &str = "Nothing much happened during the quiet afternoon.";

/// Every stage a fact-bearing memory's write runs.
const ALL_STAGES: [LifecycleStage; 8] = [
    LifecycleStage::Embedding,
    LifecycleStage::AutoEdges,
    LifecycleStage::TemporalEdges,
    LifecycleStage::Extraction,
    LifecycleStage::EntityResolution,
    LifecycleStage::StatementIndexing,
    LifecycleStage::LexicalPublication,
    LifecycleStage::StatementVectors,
];

/// Two facts with three named referents: the repair at the shop and the
/// shop's location.
fn repairs() -> (Memory, Composition) {
    let composition = Composition::new()
        .fact(
            Fact::new(
                "Ines Okafor repairs bicycles at Northgate Cycles",
                "repair",
                "fix broken things",
            )
            .subject(Role::named("Ines Okafor", Kind::Person))
            .object(Role::literal("bicycles"))
            .role(
                "location",
                Role::named("Northgate Cycles", Kind::Organization),
            ),
        )
        .fact(
            Fact::new(
                "Northgate Cycles in Porto",
                "located in",
                "be situated in a place",
            )
            .subject(Role::named("Northgate Cycles", Kind::Organization))
            .object(Role::named("Porto", Kind::Place)),
        )
        .name("Ines Okafor", Kind::Person)
        .name("Northgate Cycles", Kind::Organization)
        .name("Porto", Kind::Place)
        .question("Who repairs bicycles in Porto?", "Ines Okafor");
    (Memory::new(REPAIRS), composition)
}

fn scooters() -> (Memory, Composition) {
    let composition = Composition::new()
        .fact(
            Fact::new(
                "Ines Okafor repairs scooters at Northgate Cycles",
                "repair",
                "fix broken things",
            )
            .subject(Role::named("Ines Okafor", Kind::Person))
            .object(Role::literal("scooters"))
            .role(
                "location",
                Role::named("Northgate Cycles", Kind::Organization),
            ),
        )
        .name("Ines Okafor", Kind::Person)
        .name("Northgate Cycles", Kind::Organization)
        .name("Porto", Kind::Place);
    (Memory::new(SCOOTERS), composition)
}

fn sales() -> (Memory, Composition) {
    let composition = Composition::new()
        .fact(
            Fact::new(
                "Tomas Berg sells kayaks at Fjord Outfitters",
                "sell",
                "offer goods for money",
            )
            .subject(Role::named("Tomas Berg", Kind::Person))
            .object(Role::literal("kayaks"))
            .role(
                "location",
                Role::named("Fjord Outfitters", Kind::Organization),
            ),
        )
        .fact(
            Fact::new(
                "Fjord Outfitters in Bergen",
                "located in",
                "be situated in a place",
            )
            .subject(Role::named("Fjord Outfitters", Kind::Organization))
            .object(Role::named("Bergen", Kind::Place)),
        )
        .name("Tomas Berg", Kind::Person)
        .name("Fjord Outfitters", Kind::Organization)
        .name("Bergen", Kind::Place)
        .question("Who sells kayaks in Bergen?", "Tomas Berg");
    (Memory::new(SALES), composition)
}

fn delivery() -> (Memory, Composition) {
    let composition = Composition::new()
        .fact(
            Fact::new(
                "Ada Mensah delivers parcels to the Riverside Depot",
                "deliver",
                "bring goods to a place",
            )
            .subject(Role::named("Ada Mensah", Kind::Person))
            .object(Role::literal("parcels"))
            .role("destination", Role::named("Riverside Depot", Kind::Place)),
        )
        .name("Ada Mensah", Kind::Person)
        .name("Riverside Depot", Kind::Place);
    (Memory::new(DELIVERY), composition)
}

/// People of the workshop notes, one per note.
const ARTISANS: [&str; 10] = [
    "Lena Ortiz",
    "Marek Novak",
    "Sofia Lindqvist",
    "Kwame Asante",
    "Yuki Tanaka",
    "Priya Raman",
    "Omar Haddad",
    "Clara Weiss",
    "Diego Morales",
    "Hana Kovac",
];
/// What each artisan restores, one per note.
const CRAFTS: [&str; 10] = [
    "lamps", "clocks", "violins", "looms", "kites", "radios", "saddles", "pianos", "canoes",
    "bells",
];

/// The `index`th workshop note: one artisan restoring one craft, a fact
/// naming one person.
fn workshop(index: usize) -> (Memory, Composition) {
    let (artisan, craft) = (ARTISANS[index], CRAFTS[index]);
    let text = format!("{artisan} restores old {craft} in the harbour workshop.");
    let composition = Composition::new()
        .fact(
            Fact::new(
                &format!("{artisan} restores old {craft}"),
                "restore",
                "bring back to good condition",
            )
            .subject(Role::named(artisan, Kind::Person))
            .object(Role::literal(craft)),
        )
        .name(artisan, Kind::Person);
    (Memory::new(text), composition)
}

/// Writes `count` workshop notes at once over `connections` connections:
/// each write settles with the entities of its own note, each is its own
/// memory, and the space settles through the last of them.
async fn writes_issued_together_settle(count: usize, connections: usize) {
    let mut lab = Lab::boot(Setup::default()).await;
    let steps: Vec<_> = (0..count).map(workshop).collect();
    let written = lab.write_together(&steps, connections).await;
    assert_eq!(written.len(), count);
    for write in &written {
        assert_eq!(write.end, WriteEnd::Settled, "{:?}", write.events);
        assert_no_failure(write);
        assert!(
            write.extracted().is_some_and(|(entities, _)| entities > 0),
            "each write derived its own entities: {:?}",
            write.events
        );
    }
    let mut memories: Vec<u128> = written.iter().map(|write| write.memory).collect();
    memories.sort_unstable();
    memories.dedup();
    assert_eq!(memories.len(), count, "each write is its own memory");
    for artisan in &ARTISANS[..count] {
        lab.entity(artisan).await;
    }
    let last = written.iter().map(|write| write.lsn).max().expect("writes");
    let status = lab.status().await;
    assert!(status.settled, "{status:?}");
    assert!(status.settled_through_lsn >= last, "{status:?}");
    assert_eq!(status.lexical_publication_pending, 0, "{status:?}");
    assert_eq!(status.failed_writes, 0, "{status:?}");
    lab.stop().await;
}

/// The count a stage's completion reported for this write, summed over its
/// obligations.
fn completed_count(written: &Written, stage: LifecycleStage) -> u64 {
    written
        .events
        .iter()
        .filter_map(|event| match event.state {
            LifecycleState::Completed {
                obligation, count, ..
            } if obligation.stage == stage => Some(count),
            _ => None,
        })
        .sum()
}

/// Panics unless the write reported no failed stage and did not halt.
fn assert_no_failure(written: &Written) {
    assert!(
        written.failed_stages().is_empty(),
        "a successful write reported a failed stage: {:?}",
        written.events
    );
    assert!(
        !written.events.iter().any(|event| matches!(
            event.state,
            LifecycleState::Halted { .. } | LifecycleState::Failed { .. }
        )),
        "a successful write reported a halt: {:?}",
        written.events
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_fact_bearing_write_completes_and_reports_every_stage() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = repairs();
    let written = lab.write(&memory, &composition).await.settled();
    let completed = written.completed_stages();
    for stage in ALL_STAGES {
        assert!(
            completed.contains(&stage),
            "{stage:?} never completed on the stage stream: {:?}",
            written.events
        );
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn extraction_reports_the_entities_and_claims_it_derived() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = repairs();
    let written = lab.write(&memory, &composition).await.settled();
    let (entities, statements) = written
        .extracted()
        .expect("the extraction completion carries its yield");
    let stored_entities = lab.entities().await;
    let stored_statements = lab.statements().await;
    assert_eq!(
        entities,
        stored_entities.len() as u64,
        "the yield counts the entities the space holds: {stored_entities:?}"
    );
    assert_eq!(
        statements,
        stored_statements.len() as u64,
        "the yield counts the claims the space holds"
    );
    for name in ["Ines Okafor", "Northgate Cycles", "Porto"] {
        lab.entity(name).await;
    }
    assert_eq!(entities, 3, "each named referent is one entity");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_settled_space_reports_nothing_pending_and_no_failure() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = repairs();
    let written = lab.write(&memory, &composition).await.settled();
    let status = lab.status().await;
    assert!(status.settled, "{status:?}");
    assert!(status.settled_through_lsn >= written.lsn, "{status:?}");
    assert!(status.accepted_write_lsn >= written.lsn, "{status:?}");
    assert_eq!(status.failed_writes, 0, "{status:?}");
    assert!(status.first_failure.is_none(), "{status:?}");
    let pending = [
        status.embedding_pending,
        status.extraction_pending,
        status.entity_resolution_pending,
        status.statement_indexing_pending,
        status.lexical_publication_pending,
        status.statement_vectors_queued,
        status.statement_vectors_in_flight,
        status.auto_edges_pending,
        status.temporal_edges_pending,
    ];
    assert!(pending.iter().all(|count| *count == 0), "{status:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn successive_writes_each_settle_and_the_space_settles_through_the_last() {
    let mut lab = Lab::boot(Setup::default()).await;
    let mut last = 0;
    for (memory, composition) in [repairs(), sales(), delivery()] {
        let written = lab.write(&memory, &composition).await.settled();
        assert!(
            written.lsn > last,
            "each write is accepted after the one before"
        );
        assert!(written
            .extracted()
            .is_some_and(|(entities, _)| entities > 0));
        last = written.lsn;
    }
    let status = lab.status().await;
    assert!(status.settled, "{status:?}");
    assert_eq!(status.accepted_write_lsn, last, "{status:?}");
    assert_eq!(status.settled_through_lsn, last, "{status:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn several_writes_issued_together_each_settle_with_their_own_yield() {
    let mut lab = Lab::boot(Setup::default()).await;
    let written = lab.write_all(&[repairs(), sales(), delivery()]).await;
    assert_eq!(written.len(), 3);
    for write in &written {
        assert_eq!(write.end, WriteEnd::Settled, "{:?}", write.events);
        assert!(
            write.extracted().is_some_and(|(entities, _)| entities > 0),
            "each write derived its own entities: {:?}",
            write.events
        );
    }
    let mut memories: Vec<u128> = written.iter().map(|write| write.memory).collect();
    memories.dedup();
    assert_eq!(memories.len(), 3, "each write is its own memory");
    for name in ["Ines Okafor", "Tomas Berg", "Ada Mensah"] {
        lab.entity(name).await;
    }
    let status = lab.status().await;
    assert!(status.settled, "{status:?}");
    assert!(
        written
            .iter()
            .all(|write| status.settled_through_lsn >= write.lsn),
        "{status:?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn five_writes_issued_together_over_several_connections_each_settle() {
    writes_issued_together_settle(5, 3).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ten_writes_issued_together_over_several_connections_each_settle() {
    writes_issued_together_settle(10, 4).await;
}

/// One write of a batch issued together whose extraction the provider
/// refuses halts on its own; every other write of the batch settles, and the
/// space settles through the last write with the one failure reported.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_write_halting_among_writes_issued_together_holds_back_none_of_the_others() {
    let mut lab = Lab::boot(Setup::default().compose_attempts(2)).await;
    const REFUSED: usize = 1;
    let steps: Vec<_> = (0..5)
        .map(|index| {
            let (memory, composition) = workshop(index);
            let reply = if index == REFUSED {
                Reply::Status(400)
            } else {
                composition.reply()
            };
            (memory, reply)
        })
        .collect();
    let written = lab.write_replies_together(steps, 3).await;
    for (index, write) in written.iter().enumerate() {
        if index == REFUSED {
            assert!(
                matches!(
                    write.end,
                    WriteEnd::Halted {
                        stage: LifecycleStage::Extraction,
                        cause: LifecycleFailureCause::PermanentProviderFailure,
                    }
                ),
                "{:?}",
                write.events
            );
        } else {
            assert_eq!(write.end, WriteEnd::Settled, "{:?}", write.events);
            assert_no_failure(write);
        }
    }
    let last = written.iter().map(|write| write.lsn).max().expect("writes");
    let status = lab.status().await;
    assert!(status.settled, "{status:?}");
    assert!(status.settled_through_lsn >= last, "{status:?}");
    assert_eq!(status.failed_writes, 1, "{status:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_memory_following_a_related_one_in_its_session_is_linked_in_time() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (first, first_composition) = repairs();
    let (second, second_composition) = scooters();
    lab.write(&first.session(7), &first_composition)
        .await
        .settled();
    let written = lab
        .write(&second.session(7), &second_composition)
        .await
        .settled();
    assert!(
        completed_count(&written, LifecycleStage::TemporalEdges) > 0,
        "the later related memory of a session follows the earlier: {:?}",
        written.events
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_first_memory_of_a_session_has_no_predecessor_to_link_in_time() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = repairs();
    let written = lab.write(&memory.session(7), &composition).await.settled();
    assert_eq!(
        completed_count(&written, LifecycleStage::TemporalEdges),
        0,
        "a session's first memory links to nothing earlier: {:?}",
        written.events
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn related_memories_of_different_sessions_are_not_linked_in_time() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (first, first_composition) = repairs();
    let (second, second_composition) = scooters();
    lab.write(&first.session(7), &first_composition)
        .await
        .settled();
    let written = lab
        .write(&second.session(8), &second_composition)
        .await
        .settled();
    assert_eq!(
        completed_count(&written, LifecycleStage::TemporalEdges),
        0,
        "a memory of another session is no temporal successor: {:?}",
        written.events
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unrelated_memory_of_the_same_session_is_not_linked_in_time() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (first, first_composition) = repairs();
    let (second, second_composition) = sales();
    lab.write(&first.session(7), &first_composition)
        .await
        .settled();
    let written = lab
        .write(&second.session(7), &second_composition)
        .await
        .settled();
    assert_eq!(
        completed_count(&written, LifecycleStage::TemporalEdges),
        0,
        "a successor on another topic is not linked: {:?}",
        written.events
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_successful_write_reports_no_failed_or_halted_stage() {
    let mut lab = Lab::boot(Setup::default()).await;
    let written = lab.write_all(&[repairs(), sales()]).await;
    for write in &written {
        assert_no_failure(write);
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_memory_with_no_facts_settles_without_deriving_anything() {
    let mut lab = Lab::boot(Setup::default()).await;
    let written = lab
        .write(&Memory::new(IDLE), &Composition::new())
        .await
        .settled();
    assert_no_failure(&written);
    assert_eq!(
        written.extracted().map(|(_, statements)| statements),
        Some(0)
    );
    assert!(lab.entities().await.is_empty(), "no entity from no fact");
    assert!(lab.statements().await.is_empty(), "no claim from no fact");
    let status = lab.status().await;
    assert!(status.settled && status.failed_writes == 0, "{status:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deduplicated_repeat_starts_no_stage_and_adds_no_claim() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = repairs();
    let first = lab.write(&memory, &composition).await.settled();
    let statements = lab.statements().await.len();
    let entities = lab.entities().await.len();
    let repeat = lab.write(&memory, &composition).await;
    assert_eq!(repeat.end, WriteEnd::Deduplicated);
    assert_eq!(repeat.memory, first.memory, "the repeat binds the memory");
    assert!(repeat.events.is_empty(), "{:?}", repeat.events);
    assert_eq!(
        lab.statements().await.len(),
        statements,
        "no duplicate claim"
    );
    assert_eq!(lab.entities().await.len(), entities, "no duplicate entity");
    assert_eq!(
        lab.composer.calls_for(REPAIRS),
        1,
        "the repeat is never composed again"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn another_spaces_write_never_reaches_this_spaces_status_or_graph() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.create_other_space().await;
    let (memory, composition) = repairs();
    let mine = lab.write(&memory, &composition).await.settled();
    let before = lab.status().await;
    let (theirs, their_composition) = sales();
    let other = lab
        .write_in(OTHER, &theirs, &their_composition)
        .await
        .settled();
    assert!(other.lsn > mine.lsn);
    let after = lab.status().await;
    assert_eq!(
        after.accepted_write_lsn, before.accepted_write_lsn,
        "another space's write is not accepted into this space"
    );
    assert!(after.settled && after.failed_writes == 0, "{after:?}");
    assert!(lab.entities_named("Tomas Berg").await.is_empty());
    assert!(lab.entities_named("Fjord Outfitters").await.is_empty());
    assert_eq!(
        lab.entities_in(OTHER).await.len(),
        3,
        "the other space holds its own entities"
    );
    let recalled = lab.recall("Who sells kayaks in Bergen?").await;
    recalled.assert_absent(other.memory);
    lab.stop().await;
}

/// The stage stream's lifecycle stage that ends the stage an ENCODE ack names
/// pending.
fn ending_stage(kind: brain_protocol::StageKind) -> LifecycleStage {
    match kind {
        brain_protocol::StageKind::Embedding => LifecycleStage::Embedding,
        brain_protocol::StageKind::AutoEdge => LifecycleStage::AutoEdges,
        brain_protocol::StageKind::TemporalEdge => LifecycleStage::TemporalEdges,
        brain_protocol::StageKind::Extractor => LifecycleStage::Extraction,
    }
}

/// The terminal events (completed, skipped or failed) the stream delivered
/// for `stage` of this write.
fn terminal_events(written: &Written, stage: LifecycleStage) -> usize {
    written
        .events
        .iter()
        .filter(|event| match event.state {
            LifecycleState::Completed { obligation, .. }
            | LifecycleState::Skipped { obligation } => obligation.stage == stage,
            LifecycleState::Failed { stage: failed, .. } => failed == stage,
            _ => false,
        })
        .count()
}

/// Panics unless the write's `Settled` is its last event and arrives once.
fn assert_settled_last(written: &Written) {
    let settled = written
        .events
        .iter()
        .filter(|event| event.state == LifecycleState::Settled)
        .count();
    assert_eq!(settled, 1, "one Settled per write: {:?}", written.events);
    assert_eq!(
        written.events.last().map(|event| event.state),
        Some(LifecycleState::Settled),
        "no event of a write arrives after it settled: {:?}",
        written.events
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_stage_the_ack_names_pending_ends_exactly_once_before_the_write_settles() {
    let mut lab = Lab::boot(Setup::default()).await;
    for (memory, composition) in [repairs(), (Memory::new(IDLE), Composition::new())] {
        lab.composer.record(&memory.text, composition.reply());
        let acked = lab.encode_in(crate::harness::SPACE, &memory, false).await;
        let pending = acked.pending_stages.clone();
        assert!(
            pending.contains(&brain_protocol::StageKind::Embedding),
            "the memory is embedded after its ack: {pending:?}"
        );
        let written = lab.follow(acked).await.settled();
        for kind in &pending {
            let stage = ending_stage(*kind);
            assert_eq!(
                terminal_events(&written, stage),
                1,
                "{kind:?} named pending in the ack ends once on the stream: {:?}",
                written.events
            );
        }
        assert_settled_last(&written);
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_stage_of_a_settled_write_ends_twice_or_after_it_settled() {
    let mut lab = Lab::boot(Setup::default()).await;
    let written = lab.write_all(&[repairs(), sales(), delivery()]).await;
    for write in &written {
        assert_eq!(write.end, WriteEnd::Settled, "{:?}", write.events);
        for stage in [
            LifecycleStage::Embedding,
            LifecycleStage::AutoEdges,
            LifecycleStage::TemporalEdges,
            LifecycleStage::Extraction,
        ] {
            assert_eq!(
                terminal_events(write, stage),
                1,
                "{stage:?} ends once: {:?}",
                write.events
            );
        }
        assert_settled_last(write);
    }
    lab.stop().await;
}

/// The extractor counter `name{labels}` once it reaches `want`, or its value
/// at the deadline: the worker records a commit just after the stream reports it.
async fn extractor_counter(lab: &Lab, name: &str, labels: &str, want: u64) -> u64 {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let value = lab.metric(name, labels).await;
        if value >= want || tokio::time::Instant::now() >= deadline {
            return value;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn extractor_counters_move_by_what_each_derivation_wrote() {
    const WRITTEN: &str = "brain_extractor_items_written_total";
    const RESOLVED: &str = "brain_extractor_resolver_outcome_total";
    const TIERS: &str = "brain_extractor_tier_runs_total";
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = repairs();
    let first = lab.write(&memory, &composition).await.settled();
    let (entities, statements) = first.extracted().expect("the extraction yield");
    assert_eq!(entities, 3);
    assert_eq!(
        extractor_counter(&lab, WRITTEN, "item_kind=\"entity\"", entities).await,
        entities,
        "each created entity is one written row"
    );
    assert_eq!(
        extractor_counter(&lab, WRITTEN, "item_kind=\"statement\"", statements).await,
        statements
    );
    assert_eq!(
        lab.metric(WRITTEN, "item_kind=\"statement\"").await,
        lab.statements().await.len() as u64,
        "the counter matches the claims the space holds"
    );
    assert_eq!(lab.metric(RESOLVED, "tier=\"create\"").await, entities);
    assert_eq!(lab.metric(RESOLVED, "tier=\"known\"").await, 0);
    assert_eq!(
        extractor_counter(&lab, TIERS, "tier=\"llm\",status=\"ran\"", 1).await,
        1,
        "one composer run per derived memory"
    );

    let (memory, composition) = scooters();
    let second = lab.write(&memory, &composition).await.settled();
    let (mentioned, more) = second.extracted().expect("the extraction yield");
    assert!(mentioned > 0);
    assert_eq!(
        extractor_counter(&lab, RESOLVED, "tier=\"known\"", mentioned).await,
        mentioned,
        "the later memory names entities the space already held"
    );
    assert_eq!(
        lab.metric(WRITTEN, "item_kind=\"entity\"").await,
        entities,
        "naming a held entity writes no entity row"
    );
    assert_eq!(
        extractor_counter(&lab, WRITTEN, "item_kind=\"statement\"", statements + more).await,
        statements + more
    );
    assert_eq!(
        extractor_counter(&lab, TIERS, "tier=\"llm\",status=\"ran\"", 2).await,
        2
    );
    lab.stop().await;
}
