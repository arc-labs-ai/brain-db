use brain_protocol::schema::validator::validate_composed;
use brain_protocol::schema::{parse_schema, DetectionLabelGroup, Schema, SchemaItem};

use super::{AgentKinds, HoldingRange};
use crate::space_schema::SpaceSchemaDecls;
use crate::system_schema::system_declarations;

/// A clinic application's schema: its own agent kinds beside a kind that is
/// not one.
const CLINIC: &str = r#"
namespace clinic

define label_group care_team {
    kind: Entity
    labels: [
        clinician: agent "treating clinician",
        service_account: agent "automated service account",
        device: "medical device",
    ]
}
"#;

fn system() -> Schema {
    system_declarations()
        .expect("system schema")
        .schema()
        .as_schema()
        .clone()
}

/// The agent kinds of a space declaring `overlay`, as its stored declarations
/// carry them.
fn with_overlay(overlay: &str) -> AgentKinds {
    let system = system();
    let overlay = parse_schema(overlay).expect("overlay parses");
    let decls =
        SpaceSchemaDecls::from_schema(validate_composed(&overlay, &system).expect("validates"))
            .expect("declarations");
    let mut kinds = AgentKinds::declared(&system);
    kinds.extend(decls.label_groups().map(|(_, group)| group));
    kinds
}

#[test]
fn the_system_schema_declares_that_an_agent_is_held_only_by_an_agent() {
    let system = system();
    let range = HoldingRange::declared(&system, AgentKinds::declared(&system));

    assert!(
        !range.admits(Some("thing"), Some("person")),
        "Writing holds Joanna"
    );
    assert!(!range.admits(Some("place"), Some("organization")));
    assert!(
        range.admits(Some("thing"), Some("thing")),
        "the tart holds raspberries"
    );
    assert!(
        range.admits(Some("person"), Some("person")),
        "Nate holds his sister"
    );
    assert!(range.admits(Some("organization"), Some("person")));
    assert!(range.admits(Some("person"), Some("thing")));
}

#[test]
fn a_side_with_no_recorded_kind_never_violates_the_holding_range() {
    let system = system();
    let range = HoldingRange::declared(&system, AgentKinds::declared(&system));

    assert!(range.admits(None, Some("person")));
    assert!(range.admits(Some("thing"), None));
    assert!(range.admits(None, None));
}

#[test]
fn a_holds_declaration_without_the_agent_range_admits_every_holding() {
    let mut system = system();
    for item in &mut system.items {
        if let SchemaItem::Predicate(predicate) = item {
            predicate.agent_holder = false;
        }
    }
    let range = HoldingRange::declared(&system, AgentKinds::declared(&system));

    assert!(range.admits(Some("thing"), Some("person")));
}

#[test]
fn an_application_schema_declaring_its_own_agent_kinds_is_respected() {
    let system = system();
    let kinds = with_overlay(CLINIC);
    let range = HoldingRange::declared(&system, kinds.clone());

    assert!(kinds.names_agent("clinician"));
    assert!(kinds.names_agent("service_account"));
    assert!(
        kinds.names_agent("clinic:clinician"),
        "a qualified label key is its kind"
    );
    assert!(!kinds.names_agent("device"));
    assert!(!AgentKinds::declared(&system).names_agent("clinician"));

    assert!(
        !range.admits(Some("device"), Some("clinician")),
        "the pump holds Dr. Imani"
    );
    assert!(range.admits(Some("clinician"), Some("service_account")));
    assert!(range.admits(Some("person"), Some("clinician")));
    assert!(range.admits(Some("clinician"), Some("device")));
}

#[test]
fn the_agent_mark_survives_the_stored_encoding_and_the_rendered_schema() {
    let overlay = parse_schema(CLINIC).expect("overlay parses");
    let SchemaItem::DetectionLabelGroup(group) = &overlay.items[0] else {
        panic!("label group expected");
    };
    let stored: DetectionLabelGroup =
        serde_json::from_slice(&serde_json::to_vec(group).unwrap()).unwrap();
    assert_eq!(&stored, group);

    let rendered =
        brain_protocol::schema::render_schema_verified(&overlay).expect("renders as it parses");
    assert!(rendered.contains("clinician: agent \"treating clinician\""));
}

/// The production part of a source file: everything before its test module.
fn production(source: &str) -> &str {
    source.split("#[cfg(test)]").next().unwrap_or(source)
}

#[test]
fn no_kind_name_is_spelled_in_the_holding_range_or_the_agent_lookup() {
    let sources = [
        ("agency.rs", production(include_str!("../agency.rs"))),
        (
            "claim_binding.rs",
            production(include_str!("../claim_binding.rs")),
        ),
        (
            "space_derivation.rs",
            include_str!("../../space_derivation.rs"),
        ),
    ];
    let spelled = [
        "\"person\"",
        "\"organization\"",
        "EntityKind::PERSON",
        "EntityKind::ORGANIZATION",
        "is_organization(",
        "is_agent_kind",
        "non_agent_holds_agent",
    ];
    for (file, source) in sources {
        for word in spelled {
            assert!(!source.contains(word), "{file} spells {word}");
        }
    }
}
