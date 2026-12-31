//! Entity resolution over the lexical tiers, read back through the name and
//! alias indexes it decides from.
//!
//! Guarantees this file proves:
//! - A spelling resolves to the entity it names whatever its Unicode
//!   composition (NFC or NFD), letter case or run of spaces, with and without
//!   a type hint, through the canonical name and through an alias.
//! - A rename keeps the displaced spelling resolving as an alias, in any
//!   composition, and moves the identity tag to the new spelling.
//! - A spelling that is an alias of several live entities is ambiguous, and
//!   the answer lists every holder, whether or not the caller names a type.
//!
//! Every test reads the identity-tag and alias-tag rows after each write, so
//! an answer is checked against the rows it should have been decided from.

use brain_core::{EntityId, EntityType, EntityTypeId, MemoryId, NamespaceId, SessionId};
use brain_metadata::entity::ops::{
    entity_get, entity_lookup_by_alias, entity_lookup_by_name_tag, entity_mention_record,
    entity_put, entity_rename, MentionWrite,
};
use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use brain_metadata::test_support::{fixture_entity_type, open_fixture_store, FixtureGraphWrite};
use brain_metadata::{MetadataDb, RowScope};
use brain_ops::handlers::entity::entity_resolve_in;
use brain_protocol::{EntityResolveRequest, EntityResolveResponse, ResolutionOutcomeWire};

/// The operation time every fixture graph write is published at.
const T0: u64 = 1_700_000_000_000_000_000;

/// The untyped resolve's hint: any entity type.
const ANY_TYPE: u32 = 0;

/// A fresh store whose system namespace declares the fixture entity types.
fn fixture_store(dir: &tempfile::TempDir) -> MetadataDb {
    open_fixture_store(dir.path().join("metadata.redb"), NamespaceId::SYSTEM.raw())
}

fn scope() -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0x5C; 16])
}

/// The fixture `Place` type of the system namespace.
fn place_type(db: &MetadataDb) -> EntityTypeId {
    let wtxn = db.write_txn().unwrap();
    let id = fixture_entity_type(&wtxn, NamespaceId::SYSTEM.raw(), "Place");
    wtxn.commit().unwrap();
    id
}

fn mention(memory: u64, spelling: &str) -> MentionWrite {
    MentionWrite::named(
        FIXTURE_SUBJECT,
        SessionId::NONE,
        MemoryId::from_raw(u128::from(memory)),
        memory,
        spelling,
    )
}

/// Puts one entity of `entity_type` named by `spellings[0]`, with the rest
/// of `spellings` recorded as its aliases.
fn put_entity(db: &MetadataDb, entity_type: EntityTypeId, spellings: &[&str]) -> EntityId {
    let keys = fixture_entity_keys();
    let wtxn = FixtureGraphWrite::begin(db, scope(), T0);
    let id = EntityId::new();
    entity_put(
        &wtxn,
        &keys,
        scope(),
        id,
        entity_type,
        &mention(1, spellings[0]),
    )
    .unwrap();
    for (offset, alias) in spellings[1..].iter().enumerate() {
        entity_mention_record(&wtxn, &keys, id, &mention(2 + offset as u64, alias)).unwrap();
    }
    wtxn.publish();
    id
}

fn resolve(db: &MetadataDb, candidate: &str, entity_type_hint: u32) -> EntityResolveResponse {
    let rtxn = db.read_txn().unwrap();
    entity_resolve_in(
        &rtxn,
        scope(),
        &fixture_entity_keys(),
        EntityResolveRequest {
            candidate_name: candidate.into(),
            resolution_context: String::new(),
            entity_type_hint,
            allow_create: false,
            act_as: None,
        },
    )
    .unwrap()
}

/// The entity the identity tag of `(entity_type, spelling)` points at.
fn identity_row(db: &MetadataDb, entity_type: EntityTypeId, spelling: &str) -> Option<EntityId> {
    let rtxn = db.read_txn().unwrap();
    entity_lookup_by_name_tag(
        &rtxn,
        &fixture_entity_keys(),
        scope(),
        entity_type,
        spelling,
    )
    .unwrap()
}

/// Every entity holding the alias tag of `(entity_type, spelling)`, sorted.
fn alias_rows(db: &MetadataDb, entity_type: EntityTypeId, spelling: &str) -> Vec<EntityId> {
    let rtxn = db.read_txn().unwrap();
    let mut ids = entity_lookup_by_alias(
        &rtxn,
        &fixture_entity_keys(),
        scope(),
        entity_type,
        spelling,
    )
    .unwrap();
    ids.sort_by_key(|id| id.to_bytes());
    ids
}

/// The entity row is present, live and not merged away.
fn assert_live(db: &MetadataDb, id: EntityId) {
    let rtxn = db.read_txn().unwrap();
    let entity = entity_get(&rtxn, &fixture_entity_keys(), id)
        .unwrap()
        .expect("entity row present");
    assert_eq!(entity.merged_into, None, "entity {id:?} is not merged");
}

fn assert_resolved(answer: &EntityResolveResponse, expected: EntityId, cue: &str) {
    assert_eq!(answer.outcome, ResolutionOutcomeWire::Resolved, "{cue:?}");
    assert_eq!(answer.resolved_entity, expected.to_bytes(), "{cue:?}");
    assert_eq!(answer.tier, 1, "{cue:?}");
    assert!(answer.candidate_ids.is_empty(), "{cue:?}");
}

fn assert_ambiguous_between(answer: &EntityResolveResponse, expected: &[EntityId], cue: &str) {
    assert_eq!(answer.outcome, ResolutionOutcomeWire::Ambiguous, "{cue:?}");
    assert_eq!(answer.resolved_entity, [0; 16], "{cue:?}");
    let mut listed = answer.candidate_ids.clone();
    listed.sort_unstable();
    let mut wanted: Vec<[u8; 16]> = expected.iter().map(|id| id.to_bytes()).collect();
    wanted.sort_unstable();
    assert_eq!(listed, wanted, "{cue:?} lists every holder exactly once");
}

mod resolve {
    use super::*;

    /// "São Paulo" with the tilde precomposed (NFC).
    const SAO_PAULO_NFC: &str = "S\u{e3}o Paulo";
    /// The same spelling with a combining tilde (NFD).
    const SAO_PAULO_NFD: &str = "Sa\u{303}o Paulo";
    /// "Zürich" with a combining diaeresis (NFD).
    const ZURICH_NFD: &str = "Zu\u{308}rich";
    /// "Züri" with the diaeresis precomposed (NFC).
    const ZURI_NFC: &str = "Z\u{fc}ri";

    #[test]
    fn every_spelling_variant_resolves_through_name_and_alias_with_and_without_a_type() {
        let dir = tempfile::tempdir().unwrap();
        let db = fixture_store(&dir);
        let place = place_type(&db);
        let sao_paulo = put_entity(&db, place, &[SAO_PAULO_NFC, "Sampa"]);
        let zurich = put_entity(&db, place, &[ZURICH_NFD, ZURI_NFC]);
        assert_ne!(
            SAO_PAULO_NFC, SAO_PAULO_NFD,
            "fixture spellings differ in bytes"
        );

        // The rows: one identity tag per entity, reachable from either
        // composition, and each alias tag held by its entity alone.
        assert_live(&db, sao_paulo);
        assert_live(&db, zurich);
        assert_eq!(identity_row(&db, place, SAO_PAULO_NFC), Some(sao_paulo));
        assert_eq!(identity_row(&db, place, SAO_PAULO_NFD), Some(sao_paulo));
        assert_eq!(identity_row(&db, place, "Z\u{fc}rich"), Some(zurich));
        assert_eq!(identity_row(&db, place, ZURICH_NFD), Some(zurich));
        assert_eq!(alias_rows(&db, place, "SAMPA"), vec![sao_paulo]);
        assert_eq!(alias_rows(&db, place, "Zu\u{308}ri"), vec![zurich]);
        assert_eq!(
            identity_row(&db, place, "Sampa"),
            None,
            "an alias is not an identity"
        );

        let cases: &[(&str, EntityId)] = &[
            // Canonical name, stored NFC.
            (SAO_PAULO_NFC, sao_paulo),
            (SAO_PAULO_NFD, sao_paulo),
            ("S\u{c3}O PAULO", sao_paulo),
            ("SA\u{303}O PAULO", sao_paulo),
            ("s\u{e3}o   paulo", sao_paulo),
            ("  Sa\u{303}o \t PAULO  ", sao_paulo),
            // Canonical name, stored NFD.
            ("Z\u{fc}rich", zurich),
            ("Z\u{dc}RICH", zurich),
            ("  zu\u{308}rich ", zurich),
            // Aliases, in the other composition, case and spacing.
            ("SAMPA", sao_paulo),
            ("  sampa ", sao_paulo),
            ("Zu\u{308}ri", zurich),
            ("Z\u{dc}RI", zurich),
        ];
        for (cue, expected) in cases {
            assert_resolved(&resolve(&db, cue, ANY_TYPE), *expected, cue);
            assert_resolved(&resolve(&db, cue, place.raw()), *expected, cue);
        }

        // Resolution read nothing into the rows.
        assert_eq!(identity_row(&db, place, SAO_PAULO_NFD), Some(sao_paulo));
        assert_eq!(alias_rows(&db, place, "sampa"), vec![sao_paulo]);
    }

    #[test]
    fn a_renamed_entitys_old_name_in_nfd_still_resolves_as_its_alias() {
        let dir = tempfile::tempdir().unwrap();
        let db = fixture_store(&dir);
        let place = place_type(&db);
        let sao_paulo = put_entity(&db, place, &[SAO_PAULO_NFC]);
        assert_eq!(identity_row(&db, place, SAO_PAULO_NFD), Some(sao_paulo));
        assert!(alias_rows(&db, place, SAO_PAULO_NFD).is_empty());

        let renamed = "Grande S\u{e3}o Paulo";
        {
            let keys = fixture_entity_keys();
            let wtxn = FixtureGraphWrite::begin(&db, scope(), T0 + 1);
            entity_rename(&wtxn, &keys, sao_paulo, &mention(9, renamed)).unwrap();
            wtxn.publish();
        }

        // The identity tag moved to the new spelling; the old one is now an
        // alias tag of the same entity, reachable from NFD.
        assert_live(&db, sao_paulo);
        assert_eq!(identity_row(&db, place, renamed), Some(sao_paulo));
        assert_eq!(
            identity_row(&db, place, "GRANDE SA\u{303}O PAULO"),
            Some(sao_paulo)
        );
        assert_eq!(identity_row(&db, place, SAO_PAULO_NFC), None);
        assert_eq!(identity_row(&db, place, SAO_PAULO_NFD), None);
        assert_eq!(alias_rows(&db, place, SAO_PAULO_NFD), vec![sao_paulo]);
        assert_eq!(alias_rows(&db, place, SAO_PAULO_NFC), vec![sao_paulo]);

        for cue in [SAO_PAULO_NFD, "SA\u{303}O  PAULO", SAO_PAULO_NFC] {
            assert_resolved(&resolve(&db, cue, ANY_TYPE), sao_paulo, cue);
            assert_resolved(&resolve(&db, cue, place.raw()), sao_paulo, cue);
        }
        for cue in [renamed, "grande sa\u{303}o   paulo"] {
            assert_resolved(&resolve(&db, cue, ANY_TYPE), sao_paulo, cue);
            assert_resolved(&resolve(&db, cue, place.raw()), sao_paulo, cue);
        }
    }

    /// Two people known as "Bob", neither named "Bob".
    fn two_bobs(db: &MetadataDb) -> [EntityId; 2] {
        let person = EntityType::PERSON_ID;
        let smith = put_entity(db, person, &["Robert Smith", "Bob"]);
        let jones = put_entity(db, person, &["Robert Jones", "Bob"]);
        assert_live(db, smith);
        assert_live(db, jones);
        assert_eq!(identity_row(db, person, "Bob"), None, "no one is named Bob");
        let mut both = vec![smith, jones];
        both.sort_by_key(|id| id.to_bytes());
        assert_eq!(alias_rows(db, person, "bob"), both, "both hold the alias");
        [smith, jones]
    }

    #[test]
    fn an_alias_held_by_two_entities_is_ambiguous_between_both_without_a_type() {
        let dir = tempfile::tempdir().unwrap();
        let db = fixture_store(&dir);
        let bobs = two_bobs(&db);

        for cue in ["Bob", "BOB", "  bob "] {
            let answer = resolve(&db, cue, ANY_TYPE);
            assert_ambiguous_between(&answer, &bobs, cue);
            assert_eq!(answer.tier, 1, "{cue:?}");
        }
        assert_eq!(alias_rows(&db, EntityType::PERSON_ID, "Bob").len(), 2);
    }

    #[test]
    fn an_alias_held_by_two_entities_is_ambiguous_between_both_with_their_type() {
        let dir = tempfile::tempdir().unwrap();
        let db = fixture_store(&dir);
        let bobs = two_bobs(&db);

        for cue in ["Bob", "BOB", "  bob "] {
            let answer = resolve(&db, cue, EntityType::PERSON_ID.raw());
            assert_ambiguous_between(&answer, &bobs, cue);
            assert_eq!(answer.tier, 1, "{cue:?}");
        }
        assert_eq!(alias_rows(&db, EntityType::PERSON_ID, "Bob").len(), 2);
    }
}
