use brain_core::EntityId;
use brain_metadata::EntityStanding;

use super::{NamedEntity, Reach, SubjectBinding};
use crate::plan::recall::SlotResolution;

fn entity(byte: u8) -> EntityId {
    EntityId::from_bytes([byte; 16])
}

fn confirmed(byte: u8) -> NamedEntity {
    NamedEntity::new(entity(byte), EntityStanding::Confirmed)
}

fn open(byte: u8) -> NamedEntity {
    NamedEntity::new(entity(byte), EntityStanding::Open)
}

/// Domains of a subject span reaching an entity: the span, and what the
/// space created the entity from.
const DOMAINS: [(&str, &str); 4] = [
    ("medical", "the new cardiologist"),
    ("software", "the billing worker"),
    ("travel", "our guide in Lisbon"),
    ("spanish", "el casero"),
];

#[test]
fn a_confirmed_entity_decides_however_it_is_reached() {
    for (domain, _) in DOMAINS {
        for reach in [Reach::SoleHolder, Reach::SharedKey, Reach::NoKey] {
            assert!(confirmed(1).decides(reach), "{domain}: {reach:?}");
        }
        let binding = SubjectBinding::of(SlotResolution::Resolved(confirmed(1)));
        assert_eq!(
            binding.deciding(),
            &SlotResolution::Resolved(entity(1)),
            "{domain}"
        );
        assert!(binding.unresolved().is_empty(), "{domain}");
        assert!(!binding.only_unresolved(), "{domain}");
    }
}

#[test]
fn an_open_entity_alone_holding_the_key_reaching_it_decides() {
    // The description key ("the new cardiologist", "el casero"), anchored or
    // not, a name or a stated alias, held by exactly one entity.
    for (domain, span) in DOMAINS {
        assert!(open(2).decides(Reach::SoleHolder), "{domain}: {span}");
        let binding = SubjectBinding::of(SlotResolution::Resolved(open(2)));
        assert_eq!(
            binding.deciding(),
            &SlotResolution::Resolved(entity(2)),
            "{domain}: {span}"
        );
        assert!(binding.unresolved().is_empty(), "{domain}: {span}");
        assert!(!binding.only_unresolved(), "{domain}: {span}");
    }
}

#[test]
fn an_open_entity_reached_through_no_key_is_unresolved() {
    // A claim's subject read with no span naming it, or the span's words
    // alone.
    for (domain, span) in DOMAINS {
        assert!(!open(2).decides(Reach::NoKey), "{domain}: {span}");
    }
}

#[test]
fn open_entities_sharing_the_key_reaching_them_are_unresolved() {
    for (domain, span) in DOMAINS {
        assert!(!open(2).decides(Reach::SharedKey), "{domain}: {span}");
        let several =
            SubjectBinding::of(SlotResolution::Ambiguous(vec![open(2), open(3), open(2)]));
        assert_eq!(several.deciding(), &SlotResolution::Unknown, "{domain}");
        assert_eq!(several.unresolved(), [entity(2), entity(3)], "{domain}");
        assert!(several.only_unresolved(), "{domain}");
    }
}

#[test]
fn a_shared_key_binds_the_confirmed_holders_and_keeps_the_open_ones_unresolved() {
    for (domain, _) in DOMAINS {
        let one = SubjectBinding::of(SlotResolution::Ambiguous(vec![open(2), confirmed(1)]));
        assert_eq!(
            one.deciding(),
            &SlotResolution::Resolved(entity(1)),
            "{domain}"
        );
        assert_eq!(one.unresolved(), [entity(2)], "{domain}");
        assert!(!one.only_unresolved(), "{domain}");

        let several = SubjectBinding::of(SlotResolution::Ambiguous(vec![
            confirmed(1),
            open(2),
            confirmed(4),
        ]));
        assert_eq!(
            several.deciding(),
            &SlotResolution::Ambiguous(vec![entity(1), entity(4)]),
            "{domain}"
        );
        assert_eq!(several.unresolved(), [entity(2)], "{domain}");
    }
}

#[test]
fn a_span_naming_nothing_binds_nothing() {
    let binding = SubjectBinding::of(SlotResolution::Unknown);
    assert_eq!(binding.deciding(), &SlotResolution::Unknown);
    assert!(binding.unresolved().is_empty());
    assert!(!binding.only_unresolved());
}
