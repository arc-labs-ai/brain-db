//! A composer or embedder that misbehaves leaves the space consistent and
//! its status honest.
//!
//! The composer's output is input Brain validates, never a guarantee:
//! - an empty document derives nothing and the write settles;
//! - an unreadable document (not JSON, no `assertions`) may read on another
//!   attempt, so it is retried up to the extractor's attempts and then halts
//!   with `RetryExhausted`, reported once on the stage stream and in
//!   SPACE_STATUS, its receipt keeping the unreadable output as the last
//!   failure;
//! - a fact missing a required field, or quoting words the memory does not
//!   hold, is refused alone and derives nothing; a role quoting an absent
//!   name creates no entity;
//! - time words the composer could not resolve keep the fact with an
//!   unresolved time; a value time stated without a value or a rule keeps the
//!   fact without one, and a value time of the wrong shape refuses its fact
//!   alone;
//! - a provider server error is retried up to the extractor's attempts and
//!   then halts with `RetryExhausted`; a refusal halts at once as permanent.
//!
//! Whatever the composer did, the memory itself stays stored and recallable
//! by its own words, the space ends settled with every failure counted, and a
//! later good memory derives normally. With the embedder down, recall answers
//! from the lexical lanes and says it is degraded; once the embedder answers
//! again, recall is whole.

use brain_core::nodes::assertion_derivation::ComposeFailure;
use brain_protocol::ops::subscribe::LifecycleState;
use brain_protocol::{LifecycleFailureCause, LifecycleStage, RecallDegradedWire};
use serde_json::{json, Value};

use crate::harness::{
    Composition, Fact, Kind, Lab, Memory, Reply, Role, Setup, Time, WriteEnd, Written,
};

/// A repair shop note: a person, the shop and its city.
const REPAIRS: &str = "Ines Okafor repairs bicycles at Northgate Cycles in Porto.";
/// The words of [`REPAIRS`] a later reader searches by.
const REPAIRS_CUE: &str = "bicycles Northgate";
/// A sales note written after a failed one.
const SALES: &str = "Tomas Berg sells kayaks at Fjord Outfitters in Bergen.";
/// Extractor attempts in the scenarios whose composer keeps failing.
const ATTEMPTS: u32 = 2;

fn repairs() -> Memory {
    Memory::new(REPAIRS)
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
        .name("Tomas Berg", Kind::Person)
        .name("Fjord Outfitters", Kind::Organization)
        .name("Bergen", Kind::Place);
    (Memory::new(SALES), composition)
}

/// A well-formed repair fact naming the person.
fn repair_fact() -> Fact {
    Fact::new(
        "Ines Okafor repairs bicycles at Northgate Cycles",
        "repair",
        "fix broken things",
    )
    .subject(Role::named("Ines Okafor", Kind::Person))
    .object(Role::literal("bicycles"))
}

/// A document holding `facts` and the names they cite.
fn document(facts: Vec<Value>, names: Value) -> Reply {
    Reply::Document(json!({
        "assertions": facts, "questions": [], "contrast_questions": [], "names": names,
    }))
}

/// Panics unless the space holds no entity and no claim.
async fn assert_nothing_derived(lab: &mut Lab) {
    let entities = lab.entities().await;
    assert!(entities.is_empty(), "entities derived: {entities:?}");
    let statements = lab.statements().await;
    assert!(statements.is_empty(), "claims derived: {statements:?}");
}

/// Panics unless the space ended settled with exactly `failed` failed writes.
async fn assert_settled_with_failures(lab: &mut Lab, written: &Written, failed: u64) {
    let status = lab.status().await;
    assert!(status.settled, "the space is left unsettled: {status:?}");
    assert!(status.settled_through_lsn >= written.lsn, "{status:?}");
    assert_eq!(status.failed_writes, failed, "{status:?}");
}

/// Panics unless the memory is recalled by its own words through the memory
/// lexical lane.
async fn assert_recallable(lab: &mut Lab, written: &Written) {
    let recalled = lab.recall(REPAIRS_CUE).await;
    recalled.assert_within(written.memory, 1);
    assert!(
        recalled.lanes_of(written.memory).contains("MemoryLexical"),
        "the memory's words find it: {:?}",
        recalled.lanes_of(written.memory)
    );
}

/// Panics unless the write halted at extraction for `cause`, with one halt
/// on its stage stream and the failure named in SPACE_STATUS.
async fn assert_halted(lab: &mut Lab, written: &Written, cause: LifecycleFailureCause) {
    assert_eq!(
        written.end,
        WriteEnd::Halted {
            stage: LifecycleStage::Extraction,
            cause,
        },
        "{:?}",
        written.events
    );
    let halts = written
        .events
        .iter()
        .filter(|event| matches!(event.state, LifecycleState::Halted { .. }))
        .count();
    assert_eq!(halts, 1, "one halt per failed write: {:?}", written.events);
    assert_eq!(
        written.extracted(),
        None,
        "a halted extraction yields nothing"
    );
    assert_settled_with_failures(lab, written, 1).await;
    let failure = lab
        .status()
        .await
        .first_failure
        .expect("the failure is reported");
    assert_eq!(failure.write_lsn, written.lsn);
    assert_eq!(failure.stage, LifecycleStage::Extraction);
    assert_eq!(failure.cause, cause);
    assert_eq!(failure.memory_id, Some(written.memory));
}

/// Panics unless composer output that is not a document of the response
/// shape was asked for on every attempt, the write then halted as retries
/// exhausted, and its receipt keeps the unreadable output as the last failure.
async fn assert_unreadable_output_exhausted(lab: &mut Lab, written: &Written) {
    assert_halted(lab, written, LifecycleFailureCause::RetryExhausted).await;
    assert_eq!(
        lab.composer.calls_for(REPAIRS),
        ATTEMPTS as usize,
        "unreadable output is retried up to the extractor's attempts"
    );
    assert_eq!(
        lab.compose_failure(written.memory).await,
        Some(ComposeFailure::InvalidOutput),
        "the receipt keeps the last failure's cause"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_empty_composition_settles_with_nothing_derived() {
    let mut lab = Lab::boot(Setup::default()).await;
    let written = lab
        .write_reply(&repairs(), document(Vec::new(), json!([])))
        .await
        .settled();
    assert_eq!(written.extracted(), Some((0, 0)));
    assert!(written.failed_stages().is_empty(), "{:?}", written.events);
    assert_nothing_derived(&mut lab).await;
    assert_settled_with_failures(&mut lab, &written, 0).await;
    assert_recallable(&mut lab, &written).await;
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unreadable_composer_output_is_retried_then_halts_as_retry_exhausted_keeping_the_cause() {
    let mut lab = Lab::boot(Setup::default().compose_attempts(ATTEMPTS)).await;
    let written = lab
        .write_reply(
            &repairs(),
            Reply::Content("I could not find any facts in this note, sorry!".into()),
        )
        .await;
    assert_unreadable_output_exhausted(&mut lab, &written).await;
    assert_nothing_derived(&mut lab).await;
    assert_recallable(&mut lab, &written).await;
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_provider_server_error_is_retried_then_halts_as_retry_exhausted() {
    let mut lab = Lab::boot(Setup::default().compose_attempts(ATTEMPTS)).await;
    let written = lab.write_reply(&repairs(), Reply::Status(500)).await;
    assert_halted(&mut lab, &written, LifecycleFailureCause::RetryExhausted).await;
    assert_eq!(
        lab.composer.calls_for(REPAIRS),
        ATTEMPTS as usize,
        "a server error is retried up to the extractor's attempts"
    );
    assert_nothing_derived(&mut lab).await;
    assert_recallable(&mut lab, &written).await;
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_provider_refusal_halts_at_once_as_a_permanent_failure() {
    let mut lab = Lab::boot(Setup::default().compose_attempts(ATTEMPTS)).await;
    let written = lab.write_reply(&repairs(), Reply::Status(400)).await;
    assert_halted(
        &mut lab,
        &written,
        LifecycleFailureCause::PermanentProviderFailure,
    )
    .await;
    assert_eq!(
        lab.composer.calls_for(REPAIRS),
        1,
        "a refused call is never retried"
    );
    assert_nothing_derived(&mut lab).await;
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn time_words_without_a_value_keep_the_fact_with_an_unresolved_time() {
    let mut lab = Lab::boot(Setup::default()).await;
    let fact = repair_fact().at(Time::unresolved("in Porto"));
    let written = lab
        .write_reply(
            &repairs(),
            document(
                vec![fact.into_value()],
                json!([{"name": "Ines Okafor", "kind": "person"}]),
            ),
        )
        .await
        .settled();
    assert_eq!(written.extracted(), Some((1, 1)));
    let person = lab.entity("Ines Okafor").await;
    let claims = lab.claims_of(person.entity_id).await;
    assert_eq!(claims.len(), 1, "{claims:?}");
    assert_eq!(
        claims[0].event_at_unix_nanos, None,
        "no instant is invented"
    );
    let assertions = lab.assertions(written.memory).await;
    let time = assertions[0]["circumstances"]
        .as_array()
        .expect("circumstances")
        .iter()
        .find(|circumstance| circumstance["slot"] == "time")
        .map(|circumstance| circumstance["value"]["time"].clone())
        .expect("the fact keeps a time");
    assert!(time["value"].is_null(), "no value is invented: {time}");
    assert_eq!(
        time["text"], "in Porto",
        "the stated words are kept: {time}"
    );
    lab.stop().await;
}

/// Panics unless a later memory in the same space derives normally.
async fn assert_next_write_derives(lab: &mut Lab) {
    let (memory, composition) = sales();
    let written = lab.write(&memory, &composition).await.settled();
    assert_eq!(written.extracted(), Some((2, 1)));
    assert!(written.failed_stages().is_empty(), "{:?}", written.events);
    lab.entity("Tomas Berg").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_value_time_without_a_value_or_rule_keeps_the_fact_and_the_server_serving() {
    let mut lab = Lab::boot(Setup::default()).await;
    let fact = repair_fact().with(
        "value_time",
        json!({"value": null, "precision": "unknown", "quote": null, "rule": null}),
    );
    let written = lab
        .write_reply(
            &repairs(),
            document(
                vec![fact.into_value()],
                json!([{"name": "Ines Okafor", "kind": "person"}]),
            ),
        )
        .await
        .settled();
    assert_eq!(written.extracted(), Some((1, 1)));
    assert!(written.failed_stages().is_empty(), "{:?}", written.events);
    let person = lab.entity("Ines Okafor").await;
    assert_eq!(lab.claims_of(person.entity_id).await.len(), 1);
    assert_settled_with_failures(&mut lab, &written, 0).await;
    assert_recallable(&mut lab, &written).await;
    assert_next_write_derives(&mut lab).await;
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_value_time_of_the_wrong_shape_refuses_its_fact_alone_and_the_space_settles() {
    let mut lab = Lab::boot(Setup::default()).await;
    let fact = repair_fact().with(
        "value_time",
        json!({"value": {"value": {"value": null}}, "precision": ["unknown"], "quote": null, "rule": null}),
    );
    let written = lab
        .write_reply(
            &repairs(),
            document(
                vec![fact.into_value()],
                json!([{"name": "Ines Okafor", "kind": "person"}]),
            ),
        )
        .await
        .settled();
    assert_eq!(written.extracted(), Some((0, 0)));
    assert!(lab.assertions(written.memory).await.is_empty());
    assert_nothing_derived(&mut lab).await;
    assert_settled_with_failures(&mut lab, &written, 0).await;
    assert_recallable(&mut lab, &written).await;
    assert_next_write_derives(&mut lab).await;
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_space_derives_normally_after_a_failed_write() {
    let mut lab = Lab::boot(Setup::default().compose_attempts(ATTEMPTS)).await;
    let failed = lab.write_reply(&repairs(), Reply::Status(500)).await;
    assert!(matches!(failed.end, WriteEnd::Halted { .. }));
    let (memory, composition) = sales();
    let written = lab.write(&memory, &composition).await.settled();
    assert_eq!(written.extracted(), Some((2, 1)));
    lab.entity("Tomas Berg").await;
    lab.entity("Fjord Outfitters").await;
    assert_eq!(lab.statements().await.len(), 1);
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn recall_with_the_embedder_down_answers_degraded_from_the_lexical_lanes() {
    let mut lab = Lab::boot(Setup::default()).await;
    let written = lab
        .write_reply(
            &repairs(),
            document(
                vec![repair_fact().into_value()],
                json!([{"name": "Ines Okafor", "kind": "person"}]),
            ),
        )
        .await
        .settled();
    lab.embedder.set_failing(true);
    let recalled = lab.recall(REPAIRS_CUE).await;
    assert_eq!(
        recalled.degraded(),
        Some(RecallDegradedWire::SemanticUnavailable)
    );
    recalled.assert_within(written.memory, 1);
    let lanes = recalled.lanes_of(written.memory);
    assert!(lanes.contains("MemoryLexical"), "{lanes:?}");
    assert!(
        !lanes.contains("Semantic") && !lanes.contains("StatementVector"),
        "no vector lane answers without the embedder: {lanes:?}"
    );
    lab.embedder.set_failing(false);
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn recall_is_whole_again_once_the_embedder_answers() {
    let mut lab = Lab::boot(Setup::default()).await;
    let written = lab
        .write_reply(
            &repairs(),
            document(
                vec![repair_fact().into_value()],
                json!([{"name": "Ines Okafor", "kind": "person"}]),
            ),
        )
        .await
        .settled();
    lab.embedder.set_failing(true);
    assert!(lab.recall(REPAIRS_CUE).await.degraded().is_some());
    lab.embedder.set_failing(false);
    let recalled = lab.recall(REPAIRS_CUE).await;
    assert_eq!(recalled.degraded(), None, "the embedder answers again");
    assert!(
        recalled.lanes_of(written.memory).contains("Semantic"),
        "{:?}",
        recalled.lanes_of(written.memory)
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_document_without_assertions_is_retried_then_halts_as_retry_exhausted_keeping_the_cause()
{
    let mut lab = Lab::boot(Setup::default().compose_attempts(ATTEMPTS)).await;
    let written = lab
        .write_reply(
            &repairs(),
            Reply::Document(json!({"names": [{"name": "Ines Okafor", "kind": "person"}]})),
        )
        .await;
    assert_unreadable_output_exhausted(&mut lab, &written).await;
    assert_nothing_derived(&mut lab).await;
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_fact_without_roles_is_refused_and_derives_nothing() {
    let mut lab = Lab::boot(Setup::default()).await;
    let written = lab
        .write_reply(
            &repairs(),
            document(
                vec![repair_fact().without("roles").into_value()],
                json!([{"name": "Ines Okafor", "kind": "person"}]),
            ),
        )
        .await
        .settled();
    assert_eq!(written.extracted(), Some((0, 0)));
    assert_nothing_derived(&mut lab).await;
    assert!(lab.assertions(written.memory).await.is_empty());
    assert_settled_with_failures(&mut lab, &written, 0).await;
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_fact_without_a_time_is_refused_and_derives_nothing() {
    let mut lab = Lab::boot(Setup::default()).await;
    let written = lab
        .write_reply(
            &repairs(),
            document(
                vec![repair_fact().without("time").into_value()],
                json!([{"name": "Ines Okafor", "kind": "person"}]),
            ),
        )
        .await
        .settled();
    assert_eq!(written.extracted(), Some((0, 0)));
    assert_nothing_derived(&mut lab).await;
    assert!(lab.assertions(written.memory).await.is_empty());
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_fact_quoting_words_absent_from_the_memory_derives_nothing() {
    let mut lab = Lab::boot(Setup::default()).await;
    let invented = Fact::new(
        "Ines Okafor builds canoes in Lisbon",
        "build",
        "make something",
    )
    .subject(Role::named("Ines Okafor", Kind::Person));
    let written = lab
        .write_reply(
            &repairs(),
            document(
                vec![invented.into_value()],
                json!([{"name": "Ines Okafor", "kind": "person"}]),
            ),
        )
        .await
        .settled();
    assert_eq!(written.extracted(), Some((0, 0)));
    assert_nothing_derived(&mut lab).await;
    assert!(lab.assertions(written.memory).await.is_empty());
    assert_recallable(&mut lab, &written).await;
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_role_quoting_a_name_absent_from_the_memory_creates_no_entity() {
    let mut lab = Lab::boot(Setup::default()).await;
    let misquoted = Fact::new(
        "Ines Okafor repairs bicycles at Northgate Cycles",
        "repair",
        "fix broken things",
    )
    .subject(Role::named("Marta Silva", Kind::Person))
    .object(Role::literal("canoes"));
    lab.write_reply(
        &repairs(),
        document(
            vec![misquoted.into_value()],
            json!([{"name": "Marta Silva", "kind": "person"}]),
        ),
    )
    .await
    .settled();
    assert!(
        lab.entities_named("Marta Silva").await.is_empty(),
        "a name the memory never states is no entity"
    );
    assert_nothing_derived(&mut lab).await;
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_later_good_write_neither_clears_nor_adds_to_an_earlier_failure() {
    let mut lab = Lab::boot(Setup::default().compose_attempts(ATTEMPTS)).await;
    let failed = lab
        .write_reply(&repairs(), Reply::Content("not a document".into()))
        .await;
    assert!(matches!(failed.end, WriteEnd::Halted { .. }));
    let (memory, composition) = sales();
    let written = lab.write(&memory, &composition).await.settled();
    assert!(written.failed_stages().is_empty(), "{:?}", written.events);
    assert_settled_with_failures(&mut lab, &written, 1).await;
    let status = lab.status().await;
    let first = status.first_failure.expect("the failure stays reported");
    assert_eq!(first.memory_id, Some(failed.memory));
    assert_eq!(
        status.latest_failure.map(|failure| failure.memory_id),
        Some(Some(failed.memory)),
        "the good write is no failure"
    );
    lab.stop().await;
}
