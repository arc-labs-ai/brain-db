//! Stored holdings and other people's acts never contradict a premise: a
//! possessor is the data's to say, a holding is many-valued, and a ranking
//! holds no fact about the person the cue names.
//!
//! - "What OS is on Priya's build server?" while two of Tomasz's turns
//!   mark the build server "my build server" and Priya holds no claim about
//!   it: the space stores no holding of Priya's, so the cue names no
//!   possessor and the verdict is the one a space without holdings gives.
//! - Priya restarting the build server, or marking it hers as well, leaves
//!   the verdict exactly as a space without holdings gives it.
//! - "Which service did Priya deploy?" answered only by Tomasz's deploys in
//!   two memories is never contradicted, and when judged unknown names
//!   Tomasz; Priya as the one Tomasz asked to deploy is never contradicted.

use brain_protocol::ops::memory::{PremiseStateWire, PremiseUnknownWire, PremiseWire};

use crate::harness::{Composition, Fact, Kind, Lab, Memory, Recalled, Role, Setup};

const OS_CUE: &str = "What OS is on Priya's build server?";
const DEPLOY_CUE: &str = "Which service did Priya deploy?";

const RESTARTED: &str = "Priya restarted the build server this morning.";
const CHECKLIST: &str = "Priya reviewed the release checklist.";
const RACK: &str = "I moved my build server to rack 4 this morning.";
const DEBIAN: &str = "My build server runs Debian 12.";
const PATCHED: &str = "I patched the kernel on my build server.";
const GREETING: &str = "Hi Tomasz, good to have you back on call!";
const BILLING: &str = "I deployed a service on Friday, the billing service.";
const SEARCH: &str = "I deployed a service on Sunday, the search service.";
const ASKED: &str = "I asked you to deploy a service on Sunday. I deployed the search service.";

fn person(name: &str) -> Role {
    Role::named(name, Kind::Person)
}

fn speaker(quote: &str) -> Role {
    Role::raw(serde_json::json!({"quote": quote, "ref": "speaker"}))
}

/// The build server as `quote` describes it, marked the speaker's by `my`
/// when `marked`.
fn build_server(quote: &str, my: &str, marked: bool) -> Role {
    let role = Role::resolved(quote, "build server", Kind::Thing).class("server");
    if marked {
        role.held_by(my, "speaker", None)
    } else {
        role
    }
}

fn restarted() -> (Memory, Composition) {
    (
        Memory::new(RESTARTED).said_on("2024-03-01"),
        Composition::new()
            .fact(
                Fact::new("Priya restarted the build server", "restart", "start again")
                    .subject(person("Priya"))
                    .object(
                        Role::resolved("the build server", "build server", Kind::Thing)
                            .class("server"),
                    ),
            )
            .name("Priya", Kind::Person)
            .name("build server", Kind::Thing)
            .question("Who restarted the build server?", "Priya")
            .contrast("Which rack holds the database?"),
    )
}

/// Priya reviewing a checklist: she holds no claim about the build server.
fn checklist() -> (Memory, Composition) {
    (
        Memory::new(CHECKLIST).said_on("2024-03-01"),
        Composition::new()
            .fact(
                Fact::new("Priya reviewed the release checklist", "review", "examine")
                    .subject(person("Priya"))
                    .object(Role::literal("the release checklist")),
            )
            .name("Priya", Kind::Person)
            .question("What did Priya review?", "the release checklist")
            .contrast("Which rack holds the database?"),
    )
}

/// Tomasz's turn moving the build server to rack 4.
fn rack(marked: bool) -> (Memory, Composition) {
    (
        Memory::new(RACK)
            .turn("Tomasz", "Priya")
            .said_on("2024-03-02"),
        Composition::new()
            .fact(
                Fact::new("I moved my build server to rack 4", "move", "relocate")
                    .subject(speaker("I"))
                    .object(build_server("my build server", "my", marked)),
            )
            .name("build server", Kind::Thing)
            .question("Where did Tomasz move his build server?", "to rack 4")
            .contrast("Which rack holds the database?"),
    )
}

/// Tomasz's turn on what the build server runs.
fn debian(marked: bool) -> (Memory, Composition) {
    (
        Memory::new(DEBIAN)
            .turn("Tomasz", "Priya")
            .said_on("2024-03-03"),
        Composition::new()
            .fact(
                Fact::new(
                    "My build server runs Debian 12",
                    "run",
                    "execute as its system",
                )
                .subject(build_server("My build server", "My", marked))
                .object(Role::literal("Debian 12")),
            )
            .name("build server", Kind::Thing)
            .question("What does Tomasz's build server run?", "Debian 12")
            .contrast("Which rack holds the database?"),
    )
}

/// Priya's turn patching the build server's kernel.
fn patched(marked: bool) -> (Memory, Composition) {
    (
        Memory::new(PATCHED)
            .turn("Priya", "Tomasz")
            .said_on("2024-03-04"),
        Composition::new()
            .fact(
                Fact::new("I patched the kernel on my build server", "patch", "repair")
                    .subject(speaker("I"))
                    .object(Role::literal("the kernel"))
                    .role("beneficiary", build_server("my build server", "my", marked)),
            )
            .name("build server", Kind::Thing)
            .question("What did Priya patch?", "the kernel")
            .contrast("Which rack holds the database?"),
    )
}

async fn space(writes: Vec<(Memory, Composition)>) -> Lab {
    let mut lab = Lab::boot(Setup::default()).await;
    for (memory, composition) in writes {
        lab.write(&memory, &composition).await.settled();
    }
    lab
}

fn premise<'a>(recalled: &'a Recalled, cue: &str) -> &'a PremiseWire {
    recalled
        .premise()
        .unwrap_or_else(|| panic!("{cue:?} is checked: {:?}", recalled.frame.trace))
}

/// The premise state `OS_CUE` gets over `writes`.
async fn os_verdict(writes: Vec<(Memory, Composition)>) -> Option<PremiseStateWire> {
    let mut lab = space(writes).await;
    let state = lab
        .recall(OS_CUE)
        .await
        .premise()
        .map(|premise| premise.state);
    lab.stop().await;
    state
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_name_the_space_stores_holding_nothing_is_no_possessor_whatever_the_cue_spells() {
    let unmarked = os_verdict(vec![checklist(), rack(false), debian(false)]).await;
    let mut lab = space(vec![checklist(), rack(true), debian(true)]).await;
    let recalled = lab.recall(OS_CUE).await;
    let given = premise(&recalled, OS_CUE);
    assert_eq!(Some(given.state), unmarked, "{given:?}");
    assert_ne!(
        given.unknown,
        Some(PremiseUnknownWire::OtherHolder),
        "{given:?}"
    );
    assert_ne!(given.state, PremiseStateWire::Contradicted, "{given:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_possessor_acting_on_a_thing_another_holds_is_judged_as_without_holdings() {
    let unmarked = os_verdict(vec![restarted(), rack(false), debian(false)]).await;
    assert_eq!(
        unmarked,
        Some(PremiseStateWire::Supported),
        "restarting and moving the build server tell no owner from operator"
    );
    let marked = os_verdict(vec![restarted(), rack(true), debian(true)]).await;
    assert_eq!(marked, unmarked);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_possessor_who_also_holds_the_thing_is_never_excluded_by_another_holding() {
    let unmarked = os_verdict(vec![
        restarted(),
        rack(false),
        debian(false),
        patched(false),
    ])
    .await;
    let both = os_verdict(vec![restarted(), rack(true), debian(true), patched(true)]).await;
    assert_eq!(unmarked, Some(PremiseStateWire::Supported));
    assert_eq!(both, unmarked);
}

/// Tomasz's turn to Priya telling he deployed `service`, quoted `quote`, on
/// `day`.
fn deployed(text: &str, quote: &str, service: &str, day: &'static str) -> (Memory, Composition) {
    (
        Memory::new(text).turn("Tomasz", "Priya").said_on(day),
        Composition::new()
            .fact(
                Fact::new(quote, "deploy", "release to production")
                    .subject(speaker("I"))
                    .object(Role::literal(service)),
            )
            .question("Which service did Tomasz deploy?", service)
            .contrast("Which rack holds the database?"),
    )
}

/// Tomasz's turn asking Priya, the addressee, to deploy a service.
fn asked() -> (Memory, Composition) {
    (
        Memory::new(ASKED)
            .turn("Tomasz", "Priya")
            .said_on("2024-03-06"),
        Composition::new()
            .fact(
                Fact::new("I asked you to deploy a service", "ask", "request")
                    .subject(speaker("I"))
                    .object(Role::raw(
                        serde_json::json!({"quote": "you", "ref": "addressee"}),
                    )),
            )
            .fact(
                Fact::new(
                    "I deployed the search service",
                    "deploy",
                    "release to production",
                )
                .subject(speaker("I"))
                .object(Role::literal("the search service")),
            )
            .question("Which service did Tomasz deploy?", "the search service")
            .contrast("Which rack holds the database?"),
    )
}

/// Priya's greeting to Tomasz: a speech act that states no claim.
fn greeting() -> (Memory, Composition) {
    (
        Memory::new(GREETING)
            .turn("Priya", "Tomasz")
            .said_on("2024-03-01"),
        Composition::new().contrast("Which service did Tomasz deploy?"),
    )
}

/// Priya greeting Tomasz, Tomasz's turn telling the billing service he
/// deployed, then `second`. A first name tells little about a deploy
/// question, as a sentence embedder reads it: the two names share one
/// meaning.
async fn deploys(second: (Memory, Composition)) -> Lab {
    let mut lab = Lab::boot(Setup::default().synonyms(&[("tomasz", 1), ("priya", 1)])).await;
    for (memory, composition) in [
        greeting(),
        deployed(
            BILLING,
            "I deployed a service",
            "the billing service",
            "2024-03-05",
        ),
        second,
    ] {
        lab.write(&memory, &composition).await.settled();
    }
    lab
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn another_person_alone_doing_what_the_cue_asks_never_contradicts_the_named_person() {
    let mut lab = deploys(deployed(
        SEARCH,
        "I deployed a service",
        "the search service",
        "2024-03-06",
    ))
    .await;
    let tomasz = lab.entity("Tomasz").await.entity_id;
    let priya = lab.entity("Priya").await.entity_id;
    let recalled = lab.recall(DEPLOY_CUE).await;
    let given = premise(&recalled, DEPLOY_CUE);
    assert!(given.asked.contains(&priya), "{given:?}");
    assert_ne!(given.state, PremiseStateWire::Contradicted, "{given:?}");
    assert_ne!(given.state, PremiseStateWire::Supported, "{given:?}");
    if given.state == PremiseStateWire::Unknown {
        assert_eq!(
            given.unknown,
            Some(PremiseUnknownWire::OtherHolder),
            "{given:?}"
        );
        assert_eq!(given.found, [tomasz], "{given:?}");
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_named_person_asked_to_act_is_never_contradicted_by_the_one_who_asked() {
    let mut lab = deploys(asked()).await;
    let recalled = lab.recall(DEPLOY_CUE).await;
    if let Some(premise) = recalled.premise() {
        assert_ne!(premise.state, PremiseStateWire::Contradicted, "{premise:?}");
    }
    lab.stop().await;
}
