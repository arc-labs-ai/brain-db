//! An entity's primary type is a declared or built-in type. An open class only
//! tags entities: naming it as an entity's type is an unknown type, and the
//! class keeps tagging entities of a declared type.

use super::*;
use crate::entity::ops::entity_get;
use crate::entity::types::entity_type_lookup;
use crate::tables::entity_class::ENTITIES_BY_CLASS_TABLE;
use crate::tables::entity_type::{intern_open_class_type, OpenClassName};

fn type_id(db: &crate::MetadataDb, name: &str) -> EntityTypeId {
    let txn = db.write_txn().unwrap();
    let id = entity_type_lookup(
        &txn,
        TypeScope::space(NAMESPACE.raw(), scope().space_id_bytes),
        name,
    )
    .unwrap()
    .unwrap()
    .id();
    txn.abort().unwrap();
    id
}

fn open_class(db: &crate::MetadataDb, class: &str) -> EntityTypeId {
    let txn = db.write_txn().unwrap();
    let id =
        intern_open_class_type(&txn, scope(), &OpenClassName::parse(class).unwrap(), AT).unwrap();
    txn.commit().unwrap();
    id
}

fn one_entity(id: u8, ty: &str, name: &str, request: u8) -> SpaceDerivation {
    request_with_id(
        DerivedGraph::new(vec![entity(id, ty, name)], vec![], vec![]).unwrap(),
        request,
        request,
    )
}

fn primary_type(db: &crate::MetadataDb, id: u8) -> EntityTypeId {
    entity_get(
        &db.read_txn().unwrap(),
        &keys(),
        EntityId::from_bytes([id; 16]),
    )
    .unwrap()
    .unwrap()
    .entity_type
}

#[test]
fn a_declared_type_is_an_entity_primary_type() {
    let (_dir, db, _) = fixture();
    commit(&db, &one_entity(0x45, "acme:Person", "Bob Smith", 0x81), 2).unwrap();
    assert_eq!(primary_type(&db, 0x45), type_id(&db, "Person"));
}

#[test]
fn an_open_class_is_not_an_entity_primary_type_and_still_tags_entities() {
    let (_dir, db, _) = fixture();
    let pet = open_class(&db, "pet");

    assert!(matches!(
        commit(&db, &one_entity(0x46, "acme:pet", "Rex", 0x82), 2),
        Err(SpaceDerivationError::Invalid(SpaceDerivationInvalid::UnknownEntityType(ref t)))
            if t == "acme:pet"
    ));
    assert_eq!(len(&db, crate::tables::entity::ENTITIES_TABLE), 0);

    commit(&db, &one_entity(0x46, "acme:Person", "Rex", 0x83), 3).unwrap();
    let rex = EntityId::from_bytes([0x46; 16]);
    let txn = db.write_txn().unwrap();
    let tag = ClassEffect {
        entity: rex,
        class: "pet".into(),
    };
    tag_entity_classes(
        &txn,
        scope(),
        std::iter::once(&tag),
        brain_core::derivation_order::OriginKey::new(1).unwrap(),
        AT,
    )
    .unwrap();
    txn.commit().unwrap();

    let read = db.read_txn().unwrap();
    let by_class = read.open_table(ENTITIES_BY_CLASS_TABLE).unwrap();
    let key = (
        NAMESPACE.raw(),
        scope().space_id_bytes,
        pet.raw(),
        rex.to_bytes(),
    );
    assert!(by_class.get(&key).unwrap().is_some());
    assert_eq!(primary_type(&db, 0x46), type_id(&db, "Person"));
    let class_row = read
        .open_table(crate::tables::entity_type::ENTITY_TYPES_TABLE)
        .unwrap()
        .get(&pet.raw())
        .unwrap()
        .unwrap()
        .value();
    assert!(!class_row.is_declared());
}

#[test]
fn a_namespace_type_a_space_class_shares_a_name_with_is_the_primary_type() {
    let (_dir, db, _) = fixture();
    let pet = open_class(&db, "pet");
    let txn = db.write_txn().unwrap();
    let declared = crate::test_support::fixture_entity_type(&txn, NAMESPACE.raw(), "pet");
    txn.commit().unwrap();
    assert_ne!(declared, pet);

    commit(&db, &one_entity(0x47, "acme:pet", "Rex", 0x84), 2).unwrap();
    assert_eq!(primary_type(&db, 0x47), declared);
}
