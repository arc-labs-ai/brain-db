//! The utterance a writer declares on ENCODE and the premise a recall reports
//! keep their meaning across the native wire.

use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{AgentKind, SourceContext, SourceContextParts, SourceKind, UtteranceParts};
use brain_protocol::ops::assertion_read::SourceContextView;
use brain_protocol::ops::memory::{PremiseStateWire, PremiseWire};
use ciborium::value::Value;

fn agent(name: &str) -> SourceIdentity {
    SourceIdentity::new(name.into()).unwrap()
}

fn cbor<T: serde::Serialize>(value: &T) -> Vec<u8> {
    let mut bytes = Vec::new();
    ciborium::into_writer(value, &mut bytes).unwrap();
    bytes
}

fn keys(bytes: &[u8]) -> Vec<String> {
    let Value::Map(entries) = ciborium::from_reader::<Value, _>(bytes).unwrap() else {
        panic!("a map");
    };
    entries
        .into_iter()
        .filter_map(|(key, _)| key.into_text().ok())
        .collect()
}

fn view(text: &str) -> SourceContextView {
    let context = SourceContext::new(
        SourceContextParts {
            created_at: None,
            creator: Some(agent("Nate")),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        text,
    )
    .unwrap();
    (&context).into()
}

#[test]
fn a_declared_utterance_reaches_the_validated_source_context() {
    let text = "You won";
    let declared = view(text)
        .with_utterance(UtteranceParts {
            source_kind: Some(SourceKind::ConversationTurn),
            creator_kind: Some(AgentKind::Person),
            participants: vec![agent("Joanna"), agent("Nate")],
            audience_group: None,
            on_behalf_of: None,
            organization: Some(agent("Acme")),
        })
        .unwrap();
    let decoded: SourceContextView = ciborium::from_reader(cbor(&declared).as_slice()).unwrap();
    assert_eq!(decoded, declared);
    let context = decoded.validate(text).unwrap();
    let utterance = context.utterance();
    assert_eq!(utterance.source_kind(), Some(SourceKind::ConversationTurn));
    assert_eq!(utterance.creator_kind(), Some(AgentKind::Person));
    assert_eq!(
        utterance.organization().map(SourceIdentity::name),
        Some("Acme")
    );
    let whole = brain_core::time::Span::new(0, text.len() as u32).unwrap();
    assert_eq!(
        context.addressee(whole).map(SourceIdentity::name),
        Some("Joanna")
    );
}

#[test]
fn an_undeclared_utterance_adds_nothing_to_the_wire() {
    let keys = keys(&cbor(&view("hello")));
    for absent in [
        "source_kind",
        "creator_kind",
        "participants",
        "audience_group",
        "on_behalf_of",
        "organization",
    ] {
        assert!(
            !keys.iter().any(|key| key == absent),
            "{absent} in {keys:?}"
        );
    }
}

#[test]
fn a_source_kind_outside_the_closed_set_is_refused() {
    let mut map = ciborium::from_reader::<Value, _>(cbor(&view("hello")).as_slice()).unwrap();
    let Value::Map(entries) = &mut map else {
        panic!("a map");
    };
    entries.push((
        Value::Text("source_kind".into()),
        Value::Text("diary".into()),
    ));
    let bytes = cbor(&map);
    assert!(ciborium::from_reader::<SourceContextView, _>(bytes.as_slice()).is_err());
}

#[test]
fn a_premise_round_trips_with_its_entity_ids() {
    let premise = PremiseWire {
        state: PremiseStateWire::Contradicted,
        asked: vec![[1; 16]],
        found: vec![[2; 16], [3; 16]],
    };
    let decoded: PremiseWire = ciborium::from_reader(cbor(&premise).as_slice()).unwrap();
    assert_eq!(decoded, premise);
}

#[test]
fn a_contested_premise_is_state_four_on_the_wire() {
    let premise = PremiseWire {
        state: PremiseStateWire::Contested,
        asked: vec![[1; 16]],
        found: vec![[1; 16]],
    };
    let bytes = cbor(&premise);
    let value: ciborium::Value = ciborium::from_reader(bytes.as_slice()).unwrap();
    let state = value
        .as_map()
        .and_then(|map| {
            map.iter()
                .find(|(key, _)| key.as_text() == Some("state"))
                .map(|(_, state)| state.clone())
        })
        .expect("a premise carries its state");
    assert_eq!(state, ciborium::Value::Integer(4.into()));
    let decoded: PremiseWire = ciborium::from_reader(bytes.as_slice()).unwrap();
    assert_eq!(decoded, premise);
}

#[test]
fn the_contested_hit_flag_is_bit_four_beside_stale() {
    use brain_protocol::ops::memory::recall_hit_flags::{CONTESTED, STALE};
    assert_eq!(STALE, 0x8);
    assert_eq!(CONTESTED, 0x10);
}
