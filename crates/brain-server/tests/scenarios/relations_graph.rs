//! Relations and the graph: the edges composed facts project between
//! entities, and the walks over them.
//!
//! Guarantees: a fact naming two referents projects a relation between their
//! entities carrying the fact's polarity and recurrence; a symmetric fact
//! reads from either side; a walk follows stored direction to the depth it
//! is given, so a multi-hop path (person → colleague → colleague's city) is
//! one walk; a relation's validity ends with the claim it carries when a new
//! value replaces it. The guards: a walk never reaches past its depth, never
//! reaches an entity no relation connects, never crosses into another space;
//! an edge never ends while a current claim still states its value, a move
//! closes only its own holder's edge, and a denied fact is never reported as
//! affirmed.

use brain_core::nodes::relation::GenericRelationSlot;
use brain_core::nodes::{Polarity, Recurrence};
use brain_protocol::{RelationTraverseRequest, RequestBody, ResponseBody, ValidityFilterWire};

use crate::fixtures::{self, AMSTERDAM, BERLIN, HALCYON, LISBON, PRIYA, RESIDENCE, TOMASZ};
use crate::harness::{
    is_open, Composition, Direction, Fact, Kind, Lab, Memory, Role, Setup, Time, Values, OTHER,
};

/// Writes `steps` in order, each until it settles.
async fn write(lab: &mut Lab, steps: Vec<(Memory, Composition)>) {
    for (memory, composition) in steps {
        lab.write(&memory, &composition).await.settled();
    }
}

/// A fact `subject` `base_form` `object` quoting `quote`.
fn pair(quote: &str, base_form: &str, subject: Role, object: Role) -> Fact {
    Fact::new(quote, base_form, base_form)
        .subject(subject)
        .object(object)
}

/// Whether the relation's target is the object of its fact: the value a
/// state holds, as against the origin or destination of a change.
fn holds_as_object(edge: &brain_protocol::RelationView) -> bool {
    edge.identity
        .open_label
        .as_ref()
        .and_then(|label| label.role.as_ref())
        .is_some_and(|role| role.slot() == GenericRelationSlot::Object)
}

/// A memory that names two people with no relation to the ladder's.
fn unconnected() -> (Memory, Composition) {
    let text = "Ingrid Holm audits the Fjordline ferries.";
    let composition = Composition::new()
        .fact(pair(
            "Ingrid Holm audits the Fjordline ferries",
            "audit",
            Role::named("Ingrid Holm", Kind::Person),
            Role::resolved("the Fjordline ferries", "Fjordline", Kind::Organization),
        ))
        .name("Ingrid Holm", Kind::Person)
        .name("Fjordline", Kind::Organization);
    (Memory::new(text), composition)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_two_referent_fact_projects_an_affirmed_relation_between_their_entities() {
    let mut lab = Lab::boot(Setup::default()).await;
    write(&mut lab, vec![fixtures::works_lives()]).await;

    let priya = lab.entity(PRIYA).await.entity_id;
    let halcyon = lab.entity(HALCYON).await.entity_id;
    let edges = lab.relations_between(priya, halcyon).await;
    assert!(
        edges.iter().any(|edge| edge.from_entity == priya
            && edge.to_entity == halcyon
            && edge.polarity == Polarity::Positive
            && edge.recurrence == Recurrence::Single
            && is_open(edge)),
        "an open affirmed relation runs from the subject to the employer: {edges:?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_recurring_shared_event_projects_a_recurring_relation() {
    let mut lab = Lab::boot(Setup::default()).await;
    write(
        &mut lab,
        vec![
            fixtures::works_lives(),
            fixtures::colleague(),
            fixtures::recurring_call(),
        ],
    )
    .await;

    let priya = lab.entity(PRIYA).await.entity_id;
    let tomasz = lab.entity(TOMASZ).await.entity_id;
    let edges = lab.relations_between(priya, tomasz).await;
    assert!(
        edges
            .iter()
            .any(|edge| edge.recurrence == Recurrence::Recurring),
        "the monthly call is a recurring relation: {edges:?}"
    );
    assert!(
        edges
            .iter()
            .any(|edge| edge.recurrence == Recurrence::Single),
        "the one-off meeting stays single: {edges:?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_symmetric_fact_reads_from_either_side() {
    let mut lab = Lab::boot(Setup::default()).await;
    let text = "Ana married Kai in Tartu.";
    let composition = Composition::new()
        .fact(
            pair(
                "Ana married Kai",
                "marry",
                Role::named("Ana", Kind::Person),
                Role::named("Kai", Kind::Person),
            )
            .symmetric(),
        )
        .name("Ana", Kind::Person)
        .name("Kai", Kind::Person)
        .name("Tartu", Kind::Place);
    lab.write(&Memory::new(text), &composition).await.settled();

    let ana = lab.entity("Ana").await.entity_id;
    let kai = lab.entity("Kai").await.entity_id;
    let touches = |edges: &[brain_protocol::RelationView], other: [u8; 16]| {
        edges
            .iter()
            .any(|edge| edge.from_entity == other || edge.to_entity == other)
    };
    assert!(
        touches(&lab.relations_from(ana).await, kai),
        "listed from Ana"
    );
    assert!(
        touches(&lab.relations_from(kai).await, ana),
        "listed from Kai"
    );
    for (start, other) in [(ana, kai), (kai, ana)] {
        assert!(
            lab.walk(start, Direction::Outgoing, 1)
                .await
                .reached()
                .contains(&other),
            "an outgoing walk crosses the symmetric relation from either side"
        );
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_directed_relation_is_walked_forward_from_its_subject_and_back_from_its_target() {
    let mut lab = Lab::boot(Setup::default()).await;
    write(&mut lab, vec![fixtures::works_lives()]).await;

    let priya = lab.entity(PRIYA).await.entity_id;
    let berlin = lab.entity(BERLIN).await.entity_id;
    assert!(lab
        .walk(priya, Direction::Outgoing, 1)
        .await
        .reached()
        .contains(&berlin));
    assert!(lab
        .walk(berlin, Direction::Incoming, 1)
        .await
        .reached()
        .contains(&priya));
    assert!(lab
        .walk(berlin, Direction::Both, 1)
        .await
        .reached()
        .contains(&priya));
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_two_hop_walk_follows_a_person_to_a_colleague_to_the_colleagues_city() {
    let mut lab = Lab::boot(Setup::default()).await;
    write(
        &mut lab,
        vec![fixtures::works_lives(), fixtures::colleague()],
    )
    .await;

    let priya = lab.entity(PRIYA).await.entity_id;
    let tomasz = lab.entity(TOMASZ).await.entity_id;
    let lisbon = lab.entity(LISBON).await.entity_id;
    let walk = lab.walk(priya, Direction::Both, 2).await;
    assert!(
        walk.has_path(priya, &[tomasz, lisbon]),
        "person → colleague → city is one depth-2 walk: {:?}",
        walk.paths(priya)
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_move_closes_the_old_residence_relation_and_keeps_the_new_one_open() {
    let mut lab = Lab::boot(Setup::default()).await;
    write(&mut lab, vec![fixtures::works_lives(), fixtures::moved()]).await;

    let priya = lab.entity(PRIYA).await.entity_id;
    let berlin = lab.entity(BERLIN).await.entity_id;
    let amsterdam = lab.entity(AMSTERDAM).await.entity_id;
    let old: Vec<_> = lab
        .relations_between(priya, berlin)
        .await
        .into_iter()
        .filter(|edge| {
            edge.polarity == Polarity::Positive && edge.to_entity == berlin && holds_as_object(edge)
        })
        .collect();
    assert!(!old.is_empty(), "the old residence relation is kept");
    assert!(
        old.iter().all(|edge| !is_open(edge)),
        "no affirmed relation to the old city stays open: {old:?}"
    );
    let new = lab.relations_between(priya, amsterdam).await;
    assert!(
        new.iter().any(|edge| {
            edge.polarity == Polarity::Positive && holds_as_object(edge) && is_open(edge)
        }),
        "the new residence relation is open: {new:?}"
    );
    lab.stop().await;
}

// ---------------------------------------------------------------------------
// Guards: what a walk or an edge must never do.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_depth_one_walk_does_not_reach_a_second_hop_entity() {
    let mut lab = Lab::boot(Setup::default()).await;
    write(
        &mut lab,
        vec![fixtures::works_lives(), fixtures::colleague()],
    )
    .await;

    let priya = lab.entity(PRIYA).await.entity_id;
    let tomasz = lab.entity(TOMASZ).await.entity_id;
    let lisbon = lab.entity(LISBON).await.entity_id;
    let walk = lab.walk(priya, Direction::Both, 1).await;
    assert!(walk.reached().contains(&tomasz), "the colleague is one hop");
    assert!(
        !walk.reached().contains(&lisbon),
        "the colleague's city is two hops away: {:?}",
        walk.paths(priya)
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_walk_never_reaches_an_entity_no_relation_connects() {
    let mut lab = Lab::boot(Setup::default()).await;
    write(
        &mut lab,
        vec![
            fixtures::works_lives(),
            fixtures::colleague(),
            unconnected(),
        ],
    )
    .await;

    let priya = lab.entity(PRIYA).await.entity_id;
    let ingrid = lab.entity("Ingrid Holm").await.entity_id;
    let fjordline = lab.entity("Fjordline").await.entity_id;
    let reached = lab.walk(priya, Direction::Both, 4).await.reached();
    assert!(
        !reached.contains(&ingrid),
        "an unconnected person is reached"
    );
    assert!(
        !reached.contains(&fjordline),
        "an unconnected organisation is reached"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_walk_in_one_space_never_sees_another_spaces_relations() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.create_other_space().await;
    write(
        &mut lab,
        vec![fixtures::works_lives(), fixtures::colleague()],
    )
    .await;
    let (memory, composition) = unconnected();
    lab.write_in(OTHER, &memory, &composition).await.settled();

    let priya = lab.entity(PRIYA).await.entity_id;
    let space_entities: Vec<_> = lab
        .entities()
        .await
        .iter()
        .map(|entity| entity.entity_id)
        .collect();
    // From another space, the entity of this one is unknown: the walk is
    // refused or reaches nothing.
    let (_, body) = lab
        .client
        .call(RequestBody::RelationTraverse(RelationTraverseRequest {
            start_entity: priya,
            relation_types: Vec::new(),
            labels: Vec::new(),
            direction: Direction::Both as u8,
            max_depth: 2,
            max_nodes: 200,
            validity: ValidityFilterWire::Any,
            include_superseded: false,
            include_qualified: false,
            act_as: OTHER.act_as("scenario-owner"),
        }))
        .await;
    match body {
        ResponseBody::RelationTraverse(frame) => assert!(
            frame.paths.is_empty(),
            "a walk in the other space follows this space's relations: {frame:?}"
        ),
        ResponseBody::Error(_) => {}
        other => panic!("RELATION_TRAVERSE answered {other:?}"),
    }
    // A walk of the other space's own entity reaches only its own entities.
    let ingrid = lab
        .entities_in(OTHER)
        .await
        .into_iter()
        .find(|entity| entity.canonical_name.as_deref() == Some("Ingrid Holm"))
        .expect("the other space holds its person")
        .entity_id;
    let reached = lab
        .walk_in(OTHER, ingrid, Direction::Both, 3)
        .await
        .reached();
    assert!(
        reached
            .iter()
            .all(|entity| !space_entities.contains(entity)),
        "a walk of the other space reached this space's entities: {reached:?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_relation_does_not_end_while_a_current_claim_still_states_its_value() {
    let mut lab = Lab::boot(Setup::default()).await;
    let again = "Priya Raman still lives in Berlin.";
    let composition = Composition::new()
        .fact(
            pair(
                "Priya Raman still lives in Berlin",
                "live in",
                Role::named(PRIYA, Kind::Person),
                Role::named(BERLIN, Kind::Place),
            )
            .property(RESIDENCE, Values::One)
            .at(Time::as_of("2025-05-02")),
        )
        .name(PRIYA, Kind::Person)
        .name(BERLIN, Kind::Place);
    write(
        &mut lab,
        vec![
            fixtures::works_lives(),
            (Memory::new(again).said_on("2025-05-02"), composition),
        ],
    )
    .await;

    let priya = lab.entity(PRIYA).await.entity_id;
    let berlin = lab.entity(BERLIN).await.entity_id;
    let edges: Vec<_> = lab
        .relations_between(priya, berlin)
        .await
        .into_iter()
        .filter(|edge| edge.polarity == Polarity::Positive)
        .collect();
    assert!(
        edges.iter().any(is_open),
        "a repeated affirmation keeps the residence relation open: {edges:?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_move_closes_only_its_own_holders_relation() {
    let mut lab = Lab::boot(Setup::default()).await;
    write(
        &mut lab,
        vec![
            fixtures::works_lives(),
            fixtures::colleague(),
            fixtures::moved(),
        ],
    )
    .await;

    let tomasz = lab.entity(TOMASZ).await.entity_id;
    let lisbon = lab.entity(LISBON).await.entity_id;
    let edges = lab.relations_between(tomasz, lisbon).await;
    assert!(
        edges
            .iter()
            .any(|edge| edge.polarity == Polarity::Positive && is_open(edge)),
        "the colleague's residence stays open when someone else moves: {edges:?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_denied_fact_is_never_reported_as_an_affirmed_relation() {
    let mut lab = Lab::boot(Setup::default()).await;
    let text = "Kai does not own the Red Heron kayak.";
    let composition = Composition::new()
        .fact(
            pair(
                "Kai does not own the Red Heron kayak",
                "own",
                Role::named("Kai", Kind::Person),
                Role::resolved("the Red Heron kayak", "Red Heron", Kind::Thing),
            )
            .negative(),
        )
        .name("Kai", Kind::Person)
        .name("Red Heron", Kind::Thing);
    lab.write(&Memory::new(text), &composition).await.settled();

    let kai = lab.entity("Kai").await.entity_id;
    let kayak = lab.entity("Red Heron").await.entity_id;
    let edges = lab.relations_between(kai, kayak).await;
    assert!(
        edges.iter().all(|edge| edge.polarity == Polarity::Negative),
        "a denial is never an affirmed relation: {edges:?}"
    );
    let walk = lab.walk(kai, Direction::Both, 1).await;
    assert!(
        walk.frame
            .paths
            .iter()
            .flat_map(|path| path.steps.iter())
            .all(|step| step.polarity == Polarity::Negative),
        "a walk reports the denied step as denied: {:?}",
        walk.frame.paths
    );
    lab.stop().await;
}

/// Live LoCoMo conv-42 shape: a fact whose experiencer is its speaker ("It
/// was rich and creamy, my new favourite snack"). The edge between the two
/// entities states the fact, never the role's name; a qualifier a place
/// fills still places its subject under the role's name.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_qualifier_naming_a_participant_states_its_fact_and_a_place_states_its_role() {
    let mut lab = Lab::boot(Setup::default()).await;
    write(
        &mut lab,
        vec![
            (
                Memory::new("Coconut Delight ice cream might be my new favorite snack!")
                    .turn("Nate", "Joanna"),
                Composition::new()
                    .fact(
                        Fact::new(
                            "Coconut Delight ice cream might be my new favorite snack",
                            "be favorite snack",
                            "be the snack one likes most",
                        )
                        .subject(Role::resolved(
                            "Coconut Delight ice cream",
                            "Coconut Delight",
                            Kind::Thing,
                        ))
                        .role(
                            "experiencer",
                            Role::raw(serde_json::json!({"quote": "my", "ref": "speaker"})),
                        )
                        .modality("possible"),
                    )
                    .name("Coconut Delight", Kind::Thing),
            ),
            (
                Memory::new("Kai Moreno at Ward 3 was examined."),
                Composition::new()
                    .fact(
                        Fact::new(
                            "Kai Moreno at Ward 3 was examined",
                            "be examined",
                            "undergo a medical inspection",
                        )
                        .subject(Role::named("Kai Moreno", Kind::Person))
                        .role("ward", Role::named("Ward 3", Kind::Place)),
                    )
                    .name("Kai Moreno", Kind::Person)
                    .name("Ward 3", Kind::Place),
            ),
        ],
    )
    .await;

    let snack = lab.entity("Coconut Delight").await.entity_id;
    let nate = lab.entity("Nate").await.entity_id;
    let edges = lab.relations_between(snack, nate).await;
    assert!(
        !edges.is_empty(),
        "the fact links the snack and its speaker"
    );
    for edge in &edges {
        let label = edge.identity.open_label.as_ref().expect("an open label");
        assert_ne!(label.text, "experiencer", "{edge:?}");
        assert!(label.text.contains("favorite snack"), "{edge:?}");
    }

    let kai = lab.entity("Kai Moreno").await.entity_id;
    let ward = lab.entity("Ward 3").await.entity_id;
    let edges = lab.relations_between(kai, ward).await;
    assert!(
        edges.iter().any(|edge| edge
            .identity
            .open_label
            .as_ref()
            .is_some_and(|label| label.text == "ward")),
        "{edges:?}"
    );
    lab.stop().await;
}
