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
            Role::called("the Fjordline ferries", "Fjordline", Kind::Organization)
                .describe("ferries"),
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
                Role::called("the Red Heron kayak", "Red Heron", Kind::Thing).describe("kayak"),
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

/// A fact whose experiencer is its speaker ("It
/// was crisp and sweet, my usual evening treat"). The edge between the two
/// entities states the fact, never the role's name; a qualifier a place
/// fills still places its subject under the role's name.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_qualifier_naming_a_participant_states_its_fact_and_a_place_states_its_role() {
    let mut lab = Lab::boot(Setup::default()).await;
    write(
        &mut lab,
        vec![
            (
                Memory::new("Caramel Sparkle ice cream could become my usual evening treat!")
                    .turn("Velk", "Jivara"),
                Composition::new()
                    .fact(
                        Fact::new(
                            "Caramel Sparkle ice cream could become my usual evening treat",
                            "be usual treat",
                            "be the snack one likes most",
                        )
                        .subject(
                            Role::called(
                                "Caramel Sparkle ice cream",
                                "Caramel Sparkle",
                                Kind::Thing,
                            )
                            .describe("ice cream"),
                        )
                        .role(
                            "experiencer",
                            Role::raw(serde_json::json!({"quote": "my", "ref": "speaker"})),
                        )
                        .modality("possible"),
                    )
                    .name("Caramel Sparkle", Kind::Thing),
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

    let snack = lab.entity("Caramel Sparkle").await.entity_id;
    let velk = lab.entity("Velk").await.entity_id;
    let edges = lab.relations_between(snack, velk).await;
    assert!(
        !edges.is_empty(),
        "the fact links the snack and its speaker"
    );
    for edge in &edges {
        let label = edge.identity.open_label.as_ref().expect("an open label");
        assert_ne!(label.text, "experiencer", "{edge:?}");
        assert!(label.text.contains("usual treat"), "{edge:?}");
    }

    let kai = lab.entity("Kai Moreno").await.entity_id;
    let ward = lab.entity("Ward 3").await.entity_id;
    let edges = lab.relations_between(kai, ward).await;
    assert!(
        edges.iter().any(|edge| edge
            .identity
            .open_label
            .as_ref()
            .and_then(|label| label.role.as_ref())
            .is_some_and(
                |role| role.slot() == GenericRelationSlot::Qualifier && role.name() == Some("ward")
            )),
        "{edges:?}"
    );
    lab.stop().await;
}

/// Live LongMemEval turn: the user returns boots to a store.
const RETURN_BOOTS: &str = "I need to return some boots to Zara, actually. \
                            I got them on February 5th, but they were too small.";
/// A lab note in another domain: a part goes back to its maker.
const SHIP_ROTOR: &str = "I shipped the cracked rotor back to Kestrel Instruments. \
                          It had arrived bent.";
const RETURN_MISFILED: &str = "brain_derivation_misfiled_object_total";

/// The speaker role of a fact, as a live composer leaves it unquoted.
fn speaker(quote: &str) -> Role {
    Role::raw(serde_json::json!({"quote": quote, "ref": "speaker"}))
}

/// The return turn as composed: `action` is the return fact; the turn then
/// refers back to the boots by "them".
fn return_boots(action: Fact) -> Composition {
    Composition::new()
        .fact(action.modality("required"))
        .fact(
            Fact::new("I got them on February 5th", "get", "obtain an item")
                .subject(speaker("I"))
                .object(Role::pro_form("them", "boots", Kind::Thing)),
        )
        .fact(
            Fact::new("they were too small", "be small", "be of too little size")
                .subject(Role::pro_form("they", "boots", Kind::Thing))
                .object(Role::literal("too small")),
        )
        .name("Zara", Kind::Organization)
        .detected("boots", Kind::Thing)
}

/// The return as the eval run's composer filed it: the store as the object,
/// the boots in no role.
fn return_to_store_as_object() -> Fact {
    Fact::new(
        "I need to return some boots to Zara",
        "return",
        "give merchandise back to the retailer",
    )
    .subject(speaker("I"))
    .object(Role::named("Zara", Kind::Organization))
}

/// The return with the boots as the object and the store as the recipient.
fn return_boots_to_store() -> Fact {
    Fact::new(
        "I need to return some boots to Zara",
        "return",
        "give merchandise back to the retailer",
    )
    .subject(speaker("I"))
    .object(Role::described("some boots", "boots"))
    .role("recipient", Role::named("Zara", Kind::Organization))
}

/// The lab note as composed: `action` is the shipping fact; the note then
/// refers back to the rotor by "It".
fn ship_rotor(action: Fact) -> Composition {
    Composition::new()
        .fact(action)
        .fact(
            Fact::new("It had arrived bent", "arrive", "reach a destination")
                .subject(Role::pro_form("It", "rotor", Kind::Thing)),
        )
        .name("Kestrel Instruments", Kind::Organization)
        .detected("rotor", Kind::Thing)
}

fn ship_to_maker_as_object() -> Fact {
    Fact::new(
        "I shipped the cracked rotor back to Kestrel Instruments",
        "ship",
        "send by carrier",
    )
    .subject(speaker("I"))
    .object(Role::named("Kestrel Instruments", Kind::Organization))
}

fn ship_rotor_to_maker() -> Fact {
    Fact::new(
        "I shipped the cracked rotor back to Kestrel Instruments",
        "ship",
        "send by carrier",
    )
    .subject(speaker("I"))
    .object(Role::described("the cracked rotor", "rotor"))
    .role(
        "recipient",
        Role::named("Kestrel Instruments", Kind::Organization),
    )
}

/// The relations from `from` to `to` holding `to` in `slot`.
fn edges_in(
    edges: &[brain_protocol::RelationView],
    to: [u8; 16],
    slot: GenericRelationSlot,
) -> usize {
    edges
        .iter()
        .filter(|edge| {
            edge.to_entity == to
                && edge
                    .identity
                    .open_label
                    .as_ref()
                    .and_then(|label| label.role.as_ref())
                    .is_some_and(|role| role.slot() == slot)
        })
        .count()
}

/// An action composed onto the party a thing goes to, with the thing its
/// words name in no role, is composed once more with those facts named; the
/// recomposition holding the thing as the object and the party as the
/// recipient commits, in the live shape and in another domain.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_action_composed_onto_the_party_its_thing_goes_to_is_composed_again_with_the_thing_as_object(
) {
    let mut lab = Lab::boot(Setup::default()).await;
    let cases = [
        (
            RETURN_BOOTS,
            return_boots(return_to_store_as_object()),
            return_boots(return_boots_to_store()),
            ("boots", "Zara", "some boots"),
        ),
        (
            SHIP_ROTOR,
            ship_rotor(ship_to_maker_as_object()),
            ship_rotor(ship_rotor_to_maker()),
            ("rotor", "Kestrel Instruments", "rotor"),
        ),
    ];
    let refiled = lab.metric(RETURN_MISFILED, "outcome=\"refiled\"").await;
    for (text, misfiled, refiled_composition, (thing, party, thing_words)) in cases {
        let memory = Memory::new(text).turn("user", "assistant");
        lab.write_composed_in_turn(
            &memory,
            &[misfiled.reply(), refiled_composition.reply()],
            &misfiled,
        )
        .await
        .settled();

        assert_eq!(lab.composer.calls_for(text), 2, "{text}");
        let named = lab.composer.misfiled_for(text);
        assert!(
            named[0].is_null(),
            "the first call names nothing: {named:?}"
        );
        let entry = &named[1][0];
        assert_eq!(entry["object"], party, "{named:?}");
        assert!(
            entry["thing"]
                .as_str()
                .is_some_and(|words| words.contains(thing_words) || thing_words.contains(words)),
            "the second call names the thing no role held: {named:?}"
        );

        let user = lab.entity("user").await.entity_id;
        let thing = lab.entity(thing).await.entity_id;
        let party = lab.entity(party).await.entity_id;
        let to_thing = lab.relations_between(user, thing).await;
        assert!(
            edges_in(&to_thing, thing, GenericRelationSlot::Object) >= 1,
            "the thing is the action's object: {to_thing:#?}"
        );
        let to_party = lab.relations_between(user, party).await;
        assert_eq!(
            edges_in(&to_party, party, GenericRelationSlot::Object),
            0,
            "the party is never the action's object: {to_party:#?}"
        );
        assert_eq!(
            edges_in(&to_party, party, GenericRelationSlot::Recipient),
            1,
            "the party receives the thing: {to_party:#?}"
        );
    }
    assert!(lab.metric(RETURN_MISFILED, "outcome=\"refiled\"").await >= refiled + 2);
    lab.stop().await;
}

/// The composer keeps the party as the object on the second call, or the
/// second call yields nothing: the memory commits as first composed, nothing
/// is re-filed by the database, and the outcome is counted.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_recomposition_that_keeps_the_party_as_object_or_yields_nothing_commits_as_first_composed(
) {
    let mut lab = Lab::boot(Setup::default()).await;
    let still = lab
        .metric(RETURN_MISFILED, "outcome=\"still_misfiled\"")
        .await;
    let unusable = lab
        .metric(RETURN_MISFILED, "outcome=\"retry_unusable\"")
        .await;

    let misfiled = return_boots(return_to_store_as_object());
    let returned = lab
        .write_composed_in_turn(
            &Memory::new(RETURN_BOOTS).turn("user", "assistant"),
            &[misfiled.reply()],
            &misfiled,
        )
        .await
        .settled();
    let shipped = ship_rotor(ship_to_maker_as_object());
    lab.write_composed_in_turn(
        &Memory::new(SHIP_ROTOR).turn("user", "assistant"),
        &[shipped.reply(), Composition::new().reply()],
        &shipped,
    )
    .await
    .settled();

    for (text, party) in [(RETURN_BOOTS, "Zara"), (SHIP_ROTOR, "Kestrel Instruments")] {
        assert_eq!(lab.composer.calls_for(text), 2, "{text}");
        let user = lab.entity("user").await.entity_id;
        let party = lab.entity(party).await.entity_id;
        let edges = lab.relations_between(user, party).await;
        assert_eq!(
            edges_in(&edges, party, GenericRelationSlot::Object),
            1,
            "the first composition commits as composed: {edges:#?}"
        );
        assert_eq!(edges_in(&edges, party, GenericRelationSlot::Recipient), 0);
    }
    assert!(
        lab.metric(RETURN_MISFILED, "outcome=\"still_misfiled\"")
            .await
            > still
    );
    assert!(
        lab.metric(RETURN_MISFILED, "outcome=\"retry_unusable\"")
            .await
            > unusable
    );
    lab.recall("return boots Zara")
        .await
        .assert_within(returned.memory, 1);
    lab.stop().await;
}

/// A place or a person an action acts on itself, a party already filed as
/// where the thing goes, a thing beside a person, and a fact that already
/// states where it goes: none has the shape, so each memory is composed once
/// and keeps its roles.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_place_or_person_the_action_acts_on_itself_is_never_composed_again() {
    let mut lab = Lab::boot(Setup::default()).await;
    let visited = "I visited Zara yesterday but didn't buy anything.";
    let ruvin_destination = "I returned to Ruvin last spring after two years away.";
    let ruvin_object = "I returned to Ruvin this spring.";
    let library = "I still have to bring the two overdue novels back to the Ashford library.";
    let called = "I called Neria about the invoice.";
    let flew = "I flew Lufthansa to Lisbon with my bike.";
    let cases = [
        (
            visited,
            Composition::new()
                .fact(
                    Fact::new(
                        "I visited Zara yesterday",
                        "visit",
                        "go to a place for a short time",
                    )
                    .subject(speaker("I"))
                    .object(Role::named("Zara", Kind::Organization)),
                )
                .name("Zara", Kind::Organization),
            "Zara",
            GenericRelationSlot::Object,
        ),
        (
            ruvin_destination,
            Composition::new()
                .fact(
                    Fact::new(
                        "I returned to Ruvin last spring after two years away",
                        "return",
                        "go back to a place after an absence",
                    )
                    .subject(speaker("I"))
                    .role("destination", Role::named("Ruvin", Kind::Place)),
                )
                .name("Ruvin", Kind::Place),
            "Ruvin",
            GenericRelationSlot::Destination,
        ),
        (
            ruvin_object,
            Composition::new()
                .fact(
                    Fact::new(
                        "I returned to Ruvin this spring",
                        "return",
                        "go back to a place",
                    )
                    .subject(speaker("I"))
                    .object(Role::named("Ruvin", Kind::Place)),
                )
                .name("Ruvin", Kind::Place),
            "Ruvin",
            GenericRelationSlot::Object,
        ),
        (
            library,
            Composition::new()
                .fact(
                    Fact::new(
                        "I still have to bring the two overdue novels back to the Ashford library",
                        "bring back",
                        "return something to a place it came from",
                    )
                    .modality("required")
                    .subject(speaker("I"))
                    .object(Role::literal("the two overdue novels"))
                    .role("destination", Role::named("Ashford library", Kind::Place)),
                )
                .name("Ashford library", Kind::Place)
                .detected("novels", Kind::Thing),
            "Ashford library",
            GenericRelationSlot::Destination,
        ),
        (
            called,
            Composition::new()
                .fact(
                    Fact::new(
                        "I called Neria about the invoice",
                        "call",
                        "telephone someone",
                    )
                    .subject(speaker("I"))
                    .object(Role::named("Neria", Kind::Person)),
                )
                .name("Neria", Kind::Person)
                .detected("invoice", Kind::Thing),
            "Neria",
            GenericRelationSlot::Object,
        ),
        (
            flew,
            Composition::new()
                .fact(
                    Fact::new(
                        "I flew Lufthansa to Lisbon with my bike",
                        "fly",
                        "travel by air",
                    )
                    .subject(speaker("I"))
                    .object(Role::named("Lufthansa", Kind::Organization))
                    .role("destination", Role::named("Lisbon", Kind::Place)),
                )
                .name("Lufthansa", Kind::Organization)
                .name("Lisbon", Kind::Place)
                .detected("bike", Kind::Thing),
            "Lufthansa",
            GenericRelationSlot::Object,
        ),
    ];
    for (text, composition, party, slot) in cases {
        lab.write(&Memory::new(text).turn("user", "assistant"), &composition)
            .await
            .settled();
        assert_eq!(lab.composer.calls_for(text), 1, "{text}");
        assert!(
            lab.composer.misfiled_for(text)[0].is_null(),
            "{text}: nothing is named misfiled"
        );
        let user = lab.entity("user").await.entity_id;
        let party = lab.entity(party).await.entity_id;
        let edges = lab.relations_between(user, party).await;
        assert_eq!(edges_in(&edges, party, slot), 1, "{text}: {edges:#?}");
    }
    lab.stop().await;
}
