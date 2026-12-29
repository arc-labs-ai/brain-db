//! The space's resolution counts follow real writes. A fact refused when it
//! is composed, for a role with no cited words, or at admission, for two
//! roles binding one entity from the same words, counts once as refused; a
//! valid write beside them counts nothing. A described role no identity
//! places opens a reference, and identity arriving for it later resolves it.
//! A role kept as its words because it carries no key counts as unkeyed,
//! never as open, and identity arriving for something else leaves it. The
//! counts are exact across a restart and across a replay of the derivations
//! from the write-ahead log, a late resolution and an ambiguous reference
//! among them, and never reach another space, of the same namespace or of
//! another.

#![cfg(target_os = "linux")]

use brain_server::config;

mod support_derived;
mod support_harness;

#[path = "scenarios/harness/mod.rs"]
#[allow(unused_imports)]
mod harness;

use harness::lab::{PausedLab, ELSEWHERE};
use harness::{Composition, Fact, Kind, Lab, Memory, Role, Setup, OTHER, SPACE};

/// `(open, ambiguous, unkeyed, refused)` of a status.
fn counts(status: &brain_protocol::ops::space_state::SpaceStatusResponse) -> (u64, u64, u64, u64) {
    (
        status.open_references,
        status.ambiguous_references,
        status.unkeyed_references,
        status.refused_facts,
    )
}

const UNCITED: &str = "Started warfarin after the scan.";
const SELF_RELATION: &str = "Kessel Ridge drains into the valley after the thaw.";
const VALID: &str = "Omar fixed the pump.";
const UNPLACED: &str = "The standby generator tripped.";
const UNKEYED: &str = "It overheated twice.";
const IDENTITY: &str = "GEN-7, the standby generator, was replaced.";
const FIRST_FIRM: &str = "Harlow Pike LLP, the opposing firm, filed a motion.";
const SECOND_FIRM: &str = "Marsh Quill LLP, the opposing firm, filed a reply.";
const AMBIGUOUS: &str = "The opposing firm missed the deadline.";

/// Clinical: a subject named "Neria Lopez", words the memory spells nowhere.
fn uncited() -> Composition {
    Composition::new().fact(
        Fact::new("Started warfarin after the scan", "start", "begin taking").subject(Role::raw(
            serde_json::json!({"value": "Neria Lopez", "ref": "named", "identity": "known"}),
        )),
    )
}

/// Geography: subject and object both bind Kessel Ridge from the same words.
fn self_relation() -> Composition {
    Composition::new().fact(
        Fact::new(
            "Kessel Ridge drains into the valley after the thaw",
            "drain",
            "flow out into",
        )
        .subject(Role::named("Kessel Ridge", Kind::Place))
        .object(Role::named("Kessel Ridge", Kind::Place)),
    )
}

/// Maintenance: a valid fact.
fn valid() -> Composition {
    Composition::new().fact(
        Fact::new("Omar fixed the pump", "fix", "repair")
            .subject(Role::named("Omar", Kind::Person)),
    )
}

/// Operations: "The standby generator", described and known, which nothing
/// in the space holds yet.
fn unplaced() -> Composition {
    Composition::new().fact(
        Fact::new("The standby generator tripped", "trip", "shut off").subject(Role::described(
            "The standby generator",
            "standby generator",
        )),
    )
}

/// A pro-form nothing names: kept as its words, holding no key.
fn unkeyed() -> Composition {
    Composition::new().fact(
        Fact::new("It overheated twice", "overheat", "become too hot").subject(Role::raw(
            serde_json::json!({"quote": "It", "ref": "pro_form", "identity": "known"}),
        )),
    )
}

/// GEN-7, named and described as the standby generator.
fn identity() -> Composition {
    Composition::new().fact(
        Fact::new(
            "GEN-7, the standby generator, was replaced",
            "replace",
            "put a new one in place",
        )
        .subject(Role::named("GEN-7", Kind::Thing).describe("standby generator")),
    )
}

/// Legal: a firm named `name` and described as the opposing firm, stated
/// in `text`.
fn opposing_firm(text: &str, name: &str) -> Composition {
    Composition::new().fact(
        Fact::new(text.trim_end_matches('.'), "file", "submit to a court")
            .subject(Role::named(name, Kind::Organization).describe("opposing firm")),
    )
}

/// Legal: "The opposing firm", described and known, which two firms hold.
fn ambiguous() -> Composition {
    Composition::new().fact(
        Fact::new(
            "The opposing firm missed the deadline",
            "miss",
            "fail to meet",
        )
        .subject(Role::described("The opposing firm", "opposing firm")),
    )
}

/// The primary space's active records file under the paused lab's data.
fn records(paused: &PausedLab) -> std::path::PathBuf {
    support_derived::active_records(paused.data_path(), SPACE, None).1
}

/// `(open, ambiguous, unkeyed, refused)` as the paused lab's records hold
/// them.
fn stored_counts(paused: &PausedLab) -> (u64, u64, u64, u64) {
    let db = brain_metadata::MetadataDb::open(records(paused)).expect("open the paused records");
    let resolution = brain_metadata::read_status(&db.read_txn().unwrap())
        .expect("read the settlement status")
        .resolution();
    (
        resolution.open_references(),
        resolution.ambiguous_references(),
        resolution.unkeyed_references(),
        resolution.refused_facts(),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn resolution_counts_follow_refusals_openings_and_arriving_identity_exactly() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.create_other_space().await;
    lab.reach_elsewhere(true).await;
    assert_eq!(counts(&lab.status().await), (0, 0, 0, 0));

    lab.write(&Memory::new(UNCITED), &uncited()).await.settled();
    assert_eq!(
        counts(&lab.status().await),
        (0, 0, 0, 1),
        "a role with no cited words refuses its fact once"
    );
    lab.write(&Memory::new(SELF_RELATION), &self_relation())
        .await
        .settled();
    assert_eq!(
        counts(&lab.status().await),
        (0, 0, 0, 2),
        "a self relation is refused once"
    );
    lab.write(&Memory::new(VALID), &valid()).await.settled();
    assert_eq!(
        counts(&lab.status().await),
        (0, 0, 0, 2),
        "a valid write counts nothing"
    );

    lab.write(&Memory::new(UNPLACED), &unplaced())
        .await
        .settled();
    assert_eq!(
        counts(&lab.status().await),
        (1, 0, 0, 2),
        "the unplaced role is open"
    );
    lab.write(&Memory::new(UNKEYED), &unkeyed()).await.settled();
    assert_eq!(
        counts(&lab.status().await),
        (1, 0, 1, 2),
        "the keyless role is unkeyed, never open"
    );
    assert_eq!(
        counts(&lab.status_of(OTHER).await),
        (0, 0, 0, 0),
        "another space counts none of it"
    );
    assert_eq!(
        counts(&lab.status_of(ELSEWHERE).await),
        (0, 0, 0, 0),
        "a space of the same name in another namespace counts none of it"
    );

    let lab = lab.pause().await;
    let mut lab = lab.reopen().await;
    assert_eq!(
        counts(&lab.status().await),
        (1, 0, 1, 2),
        "the counts survive a restart"
    );

    lab.write(&Memory::new(IDENTITY), &identity())
        .await
        .settled();
    assert_eq!(
        counts(&lab.status().await),
        (0, 0, 1, 2),
        "identity arriving resolves the open reference and leaves the unkeyed words"
    );
    assert_eq!(counts(&lab.status_of(OTHER).await), (0, 0, 0, 0));
    lab.reach_elsewhere(false).await;
    assert_eq!(
        counts(&lab.status_of(ELSEWHERE).await),
        (0, 0, 0, 0),
        "nor after a restart"
    );

    let lab = lab.pause().await;
    let mut lab = lab.reopen().await;
    assert_eq!(
        counts(&lab.status().await),
        (0, 0, 1, 2),
        "exact after a second restart"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn replaying_derivations_from_the_log_leaves_every_resolution_count_unchanged() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(&Memory::new(VALID), &valid()).await.settled();
    let paused = lab.pause().await;
    let before_derivations = paused.data_path().join("records-before-derivations.redb");
    std::fs::copy(records(&paused), &before_derivations)
        .expect("snapshot the generation before the derivations");

    let mut lab = paused.reopen().await;
    for (text, composition) in [
        (UNCITED, uncited()),
        (SELF_RELATION, self_relation()),
        (UNPLACED, unplaced()),
        (UNKEYED, unkeyed()),
    ] {
        lab.write(&Memory::new(text), &composition).await.settled();
    }
    assert_eq!(
        counts(&lab.status().await),
        (1, 0, 1, 2),
        "opened, unkeyed and refused"
    );
    lab.write(&Memory::new(IDENTITY), &identity())
        .await
        .settled();
    assert_eq!(
        counts(&lab.status().await),
        (0, 0, 1, 2),
        "identity arriving late resolves the open reference"
    );
    for (text, name) in [
        (FIRST_FIRM, "Harlow Pike LLP"),
        (SECOND_FIRM, "Marsh Quill LLP"),
    ] {
        lab.write(&Memory::new(text), &opposing_firm(text, name))
            .await
            .settled();
    }
    lab.write(&Memory::new(AMBIGUOUS), &ambiguous())
        .await
        .settled();
    let live = lab.status().await;
    assert_eq!(
        counts(&live),
        (1, 1, 1, 2),
        "the reference two firms hold is open and ambiguous"
    );

    let paused = lab.pause().await;
    assert_eq!(stored_counts(&paused), counts(&live), "stored as reported");
    std::fs::copy(&before_derivations, records(&paused))
        .expect("rewind the generation to before the derivations");
    assert_eq!(
        stored_counts(&paused),
        (0, 0, 0, 0),
        "the rewound generation holds none of the derivations"
    );
    let mut lab = paused.reopen().await;
    assert_eq!(
        counts(&lab.status().await),
        counts(&live),
        "the log's derivations replay to the same counts"
    );

    let lab = lab.pause().await;
    let mut lab = lab.reopen().await;
    assert_eq!(
        counts(&lab.status().await),
        counts(&live),
        "a replay over applied derivations moves nothing"
    );
    lab.stop().await;
}
