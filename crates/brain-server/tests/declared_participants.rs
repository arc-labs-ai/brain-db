#![cfg(target_os = "linux")]

//! The individuals a memory's source context declares as taking part become
//! known entities of the space, so a question naming one resolves to it and
//! the premise check can compare it with the subjects of the answering facts.

use brain_core::nodes::{
    AgentKind, SourceContext, SourceContextParts, SourceIdentity, Utterance, UtteranceParts,
};
use brain_protocol::ops::memory::{
    MemoryListStateWire, PremiseStateWire, RecallRequest, RecallResponseFrame, RecallScopeWire,
};
use brain_protocol::{EntityGetRequest, RequestBody, ResolutionOutcomeWire, ResponseBody};
use brain_server::config;
use serde_json::{json, Value};

#[allow(dead_code)]
mod support_assertions;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

#[path = "support_assertions/quote_fact.rs"]
mod quote_fixture;

use quote_fixture::quote_fact;
use support_assertions::{encode, settled, Script, SPACE, SUBJECT};
use support_derived::Client;

const SIGNED_UP: &str = "I enrolled in a weaving class yesterday, it starts on Monday.";
const SIGN_UP_QUOTE: &str = "I enrolled in a weaving class yesterday";

fn identity(name: &str) -> SourceIdentity {
    SourceIdentity::new(name.into()).unwrap()
}

fn chat(text: &str, creator: &str, kind: AgentKind, participants: &[&str]) -> SourceContext {
    SourceContext::new(
        SourceContextParts {
            created_at: None,
            creator: Some(identity(creator)),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: Some("en".into()),
            region: None,
            segments: Vec::new(),
        },
        text,
    )
    .unwrap()
    .with_utterance(
        Utterance::new(UtteranceParts {
            creator_kind: Some(kind),
            participants: participants.iter().map(|name| identity(name)).collect(),
            ..UtteranceParts::default()
        })
        .unwrap(),
    )
}

/// The creator's own fact: `<creator> sign up for <quoted object>`.
fn creator_fact(quote: &str, creator: &str, object: &str) -> Value {
    let mut fact = quote_fact(quote, "sign up for", creator);
    fact["roles"] = json!([
        {"role": "subject", "value": creator},
        {"role": "object", "quote": object, "description": null}
    ]);
    fact
}

async fn resolved(client: &mut Client, name: &str) -> Option<[u8; 16]> {
    let answer = client.resolve(SPACE, name, 0).await;
    (answer.outcome == ResolutionOutcomeWire::Resolved).then_some(answer.resolved_entity)
}

async fn entity_kind_and_mentions(client: &mut Client, entity: [u8; 16]) -> (Option<String>, u32) {
    let request = RequestBody::EntityGet(EntityGetRequest {
        entity_id: entity,
        act_as: SPACE.act_as("reader"),
    });
    match client.call(request).await {
        (_, ResponseBody::EntityGet(got)) => (got.entity.kind, got.entity.mention_count),
        (opcode, body) => panic!("ENTITY_GET failed: opcode={opcode} {body:?}"),
    }
}

async fn recall(client: &mut Client, cue: &str) -> RecallResponseFrame {
    let request = RecallRequest {
        scope: RecallScopeWire::Space,
        trace: false,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 10,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state: MemoryListStateWire::Current,
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: true,
        txn_id: None,
        act_as: SPACE.act_as(SUBJECT),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    };
    let (_, body) = client.call(RequestBody::Recall(request)).await;
    let ResponseBody::Recall(frame) = body else {
        panic!("RECALL failed for {cue:?}: {body:?}");
    };
    frame
}

#[tokio::test]
async fn a_declared_addressee_is_registered_once_and_merges_with_the_same_name_later() {
    const AGAIN: &str = "I enrolled in a glazing class too.";
    let script = Script::new().await;
    script.set(SIGNED_UP, &[], |_| {
        vec![creator_fact(SIGN_UP_QUOTE, "Veyrana", "a weaving class")]
    });
    script.set(AGAIN, &[], |_| {
        vec![creator_fact(AGAIN, "Veyrana", "a glazing class")]
    });
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;

    assert_eq!(resolved(&mut client, "Coravine").await, None);
    let first = encode(
        &mut client,
        SIGNED_UP,
        Some(chat(
            SIGNED_UP,
            "Veyrana",
            AgentKind::Person,
            &["Veyrana", "Coravine"],
        )),
    )
    .await;
    settled(&mut client, &mut events, first).await;
    let coravine = resolved(&mut client, "Coravine")
        .await
        .expect("the declared addressee is a known entity");
    let veyrana = resolved(&mut client, "Veyrana")
        .await
        .expect("the speaker is a known entity");
    assert_ne!(coravine, veyrana);
    assert_eq!(
        entity_kind_and_mentions(&mut client, coravine).await,
        (None, 1)
    );

    let second = encode(
        &mut client,
        AGAIN,
        Some(chat(
            AGAIN,
            "Veyrana",
            AgentKind::Person,
            &["Coravine", "Veyrana"],
        )),
    )
    .await;
    settled(&mut client, &mut events, second).await;
    assert_eq!(resolved(&mut client, "Coravine").await, Some(coravine));
    assert_eq!(resolved(&mut client, "Veyrana").await, Some(veyrana));
    assert_eq!(entity_kind_and_mentions(&mut client, coravine).await.1, 2);
    server.stop().await;
}

#[tokio::test]
async fn a_participant_named_first_by_a_fact_keeps_that_entity() {
    const PAINTED: &str = "Coravine painted a lake.";
    let script = Script::new().await;
    script.set(PAINTED, &[("Coravine", "person")], |_| {
        let mut fact = quote_fact(PAINTED, "paint", "Velk");
        fact["roles"] = json!([
            {"role": "subject", "quote": "Coravine", "description": null},
            {"role": "object", "quote": "a lake", "description": null}
        ]);
        vec![fact]
    });
    script.set(SIGNED_UP, &[], |_| {
        vec![creator_fact(SIGN_UP_QUOTE, "Veyrana", "a weaving class")]
    });
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;

    let painted = encode(
        &mut client,
        PAINTED,
        Some(chat(PAINTED, "Velk", AgentKind::Person, &[])),
    )
    .await;
    settled(&mut client, &mut events, painted).await;
    let coravine = resolved(&mut client, "Coravine")
        .await
        .expect("the fact's subject is a known entity");

    let signed = encode(
        &mut client,
        SIGNED_UP,
        Some(chat(
            SIGNED_UP,
            "Veyrana",
            AgentKind::Person,
            &["Veyrana", "Coravine"],
        )),
    )
    .await;
    settled(&mut client, &mut events, signed).await;
    assert_eq!(resolved(&mut client, "Coravine").await, Some(coravine));
    assert_eq!(entity_kind_and_mentions(&mut client, coravine).await.1, 2);
    server.stop().await;
}

#[tokio::test]
async fn a_declared_service_creator_is_registered_under_its_kind_and_text_names_are_not() {
    const POSTED: &str = "Invoice 81 was posted for Rosa.";
    let script = Script::new().await;
    script.set(POSTED, &[], |_| {
        let mut fact = quote_fact(POSTED, "post", "Ledger Bot");
        fact["roles"] = json!([{"role": "object", "quote": "Invoice 81", "description": null}]);
        vec![fact]
    });
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;

    let posted = encode(
        &mut client,
        POSTED,
        Some(chat(
            POSTED,
            "Ledger Bot",
            AgentKind::Service,
            &["Ledger Bot"],
        )),
    )
    .await;
    settled(&mut client, &mut events, posted).await;
    let bot = resolved(&mut client, "Ledger Bot")
        .await
        .expect("the declared creator is a known entity");
    assert_eq!(
        entity_kind_and_mentions(&mut client, bot)
            .await
            .0
            .as_deref(),
        Some("service")
    );
    assert_eq!(resolved(&mut client, "Rosa").await, None);
    server.stop().await;
}

/// The premise check judges a cue by the entities it names and the relation
/// or thing its slots place beside them; this harness publishes no statement
/// lane, so a question naming a declared participant and nothing the slots
/// place is not judged, and is never judged supported for a participant
/// holding no claim. The judgement itself is covered by the planner's
/// premise tests and the premise scenarios.
#[tokio::test]
async fn a_question_naming_a_declared_participant_is_never_supported_without_a_claim_and_one_naming_nobody_is_not_judged(
) {
    let script = Script::new().await;
    script.set(SIGNED_UP, &[], |_| {
        vec![creator_fact(SIGN_UP_QUOTE, "Veyrana", "a weaving class")]
    });
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(
        &mut client,
        SIGNED_UP,
        Some(chat(
            SIGNED_UP,
            "Veyrana",
            AgentKind::Person,
            &["Veyrana", "Coravine"],
        )),
    )
    .await;
    settled(&mut client, &mut events, memory).await;
    let coravine = resolved(&mut client, "Coravine").await.unwrap();

    let swapped = recall(&mut client, "What class did Coravine sign up for?").await;
    if let Some(premise) = swapped.premise {
        assert_eq!(premise.asked, [coravine]);
        assert_ne!(premise.state, PremiseStateWire::Supported, "{premise:?}");
        assert!(!premise.found.contains(&coravine), "{premise:?}");
    }

    let nobody = recall(&mut client, "What class did someone sign up for?").await;
    assert_eq!(nobody.premise, None);
    server.stop().await;
}

/// A fact about a thing that names no individual: `<subject> start`.
fn thing_fact(quote: &str, subject: &str) -> Value {
    let mut fact = quote_fact(quote, "start", "");
    fact["source"] = json!({"who": null, "relayed_by": null});
    fact["roles"] = json!([{"role": "subject", "quote": subject, "description": null}]);
    fact
}

/// Two turns of one conversation: the first declares Jivara as its speaker,
/// the second as a participant of Velk's turn. Both derive, and both name the
/// one entity Jivara (batches of turns: `space_derivation::tests::batch_identity`).
#[tokio::test]
async fn a_speaker_and_the_same_name_declared_in_the_next_turn_resolve_to_one_entity() {
    const DANCE: &str = "The dance class starts on Monday.";
    const CHESS: &str = "The chess club starts on Friday.";
    let script = Script::new().await;
    script.set(DANCE, &[], |_| vec![thing_fact(DANCE, "The dance class")]);
    script.set(CHESS, &[], |_| vec![thing_fact(CHESS, "The chess club")]);
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;

    let jivara_turn = encode(
        &mut client,
        DANCE,
        Some(chat(
            DANCE,
            "Jivara",
            AgentKind::Person,
            &["Jivara", "Velk"],
        )),
    )
    .await;
    let velk_turn = encode(
        &mut client,
        CHESS,
        Some(chat(CHESS, "Velk", AgentKind::Person, &["Jivara", "Velk"])),
    )
    .await;
    for memory in [jivara_turn, velk_turn] {
        let response = settled(&mut client, &mut events, memory).await;
        assert_eq!(
            support_assertions::assertions(&response).assertions().len(),
            1,
            "{memory:?} derived its fact: {response:?}"
        );
    }
    let jivara = resolved(&mut client, "Jivara")
        .await
        .expect("the speaker of one turn and participant of the other is one entity");
    assert_eq!(
        entity_kind_and_mentions(&mut client, jivara).await,
        (Some("person".to_owned()), 2)
    );
    assert!(resolved(&mut client, "Velk").await.is_some());
    server.stop().await;
}
