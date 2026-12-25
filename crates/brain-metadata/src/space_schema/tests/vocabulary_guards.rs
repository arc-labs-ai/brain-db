//! Schema activation refuses, before sealing and with the active schema unchanged, a merge
//! that changes an existing declaration and a drop of a relation type a stored relation
//! still uses.

use super::*;

impl Fixture {
    /// Stores one relation of `scope` under the declared relation type `qualified`.
    fn seed_relation(&self, qualified: &str) {
        use crate::tables::relation::{
            metadata_from_relation, RelationAttribution, RELATION_METADATA_TABLE,
        };
        use crate::tables::relation_type::RELATION_TYPES_BY_SCOPE_TABLE;
        use brain_core::{EntityId, ExtractorId, Relation, RelationId, RelationTypeId};

        let wtxn = self.db.statement_write_txn().unwrap();
        let type_id = wtxn
            .open_table(RELATION_TYPES_BY_SCOPE_TABLE)
            .unwrap()
            .get((self.scope.space_id_bytes, qualified))
            .unwrap()
            .expect("the relation type is declared")
            .value();
        let relation = Relation::new_root(
            RelationId::new(),
            RelationTypeId::from(type_id),
            EntityId::new(),
            EntityId::new(),
            0.9,
            vec![],
            ExtractorId::from(0),
            T0,
            false,
        );
        let row = metadata_from_relation(&relation, self.scope, &RelationAttribution::Unattributed)
            .unwrap();
        wtxn.open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .insert(relation.id.to_bytes(), row)
            .unwrap();
        wtxn.commit().unwrap();
    }
}

#[test]
fn prepare_refuses_a_merge_that_changes_a_declaration_before_sealing() {
    let fx = fixture();
    let initial = decls(
        &[],
        vec![predicate("org:role", PredicateCardinality::Single, true)],
    );
    fx.commit(&fx.request(1, SpaceSchemaMode::Merge(initial), 1), 10)
        .unwrap();
    let changed = decls(
        &[],
        vec![predicate("org:role", PredicateCardinality::Single, false)],
    );
    assert_prepare_refused(
        &fx,
        &fx.request(2, SpaceSchemaMode::Merge(changed), 2),
        SpaceSchemaRefusal::DeclarationConflict {
            kind: "predicate",
            name: "org:role".into(),
        },
    );
}

#[test]
fn prepare_refuses_removing_a_relation_type_in_use_before_sealing() {
    let fx = fixture();
    let initial = overlay(
        r#"
namespace org

define entity_type person {}
define relation_type supervises {
    from: person
    to: person
    cardinality: many-to-one
}
"#,
    );
    fx.commit(&fx.request(1, SpaceSchemaMode::Merge(initial), 1), 10)
        .unwrap();
    fx.seed_relation("org:supervises");
    let upload = SpaceSchemaMode::Drop {
        qualified_names: vec![name("org:supervises")],
    };
    assert_prepare_refused(
        &fx,
        &fx.request(2, upload, 2),
        SpaceSchemaRefusal::VocabularyInUse {
            kind: "relation type",
            name: "org:supervises".into(),
        },
    );
}
