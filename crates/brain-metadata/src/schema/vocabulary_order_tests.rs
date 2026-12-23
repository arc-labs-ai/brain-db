//! A space's coined vocabulary — open predicates, stated properties and open
//! classes — is registered by the earliest write that used it, whatever order
//! the uses commit in. Surrogate ids are allocated in commit order and are
//! not compared.

use brain_core::derivation_order::OriginKey;
use brain_core::nodes::{PropertyValues, StateProperty};
use proptest::prelude::*;
use redb::{ReadableDatabase, ReadableTable};

use super::predicate::{predicate_intern_open, predicate_intern_property};
use crate::tables::entity_type::{
    intern_open_class_type, intern_open_class_type_ordered, EntityTypeOrigin, OpenClassName,
    ENTITY_TYPES_TABLE,
};
use crate::tables::predicate::{SchemaOrigin, PREDICATES_TABLE};
use crate::tables::scope::RowScope;

const T0: u64 = 1_700_000_000_000_000_000;
const SPACE: [u8; 16] = [0xA1; 16];

/// One write's use of the space's vocabulary: a property it states with a
/// cardinality, the open sense it states, and the class it names.
#[derive(Clone, Copy, Debug)]
struct Use {
    origin: u64,
    property: &'static str,
    values: PropertyValues,
    class: &'static str,
}

/// How a coined name stands: its registered origin and time, and for a
/// property its cardinality.
type Registration = (u64, u64, Option<(bool, bool)>);

/// Every coined name, by kind and name.
type Vocabulary = Vec<(String, Registration)>;

fn commit(db: &redb::Database, u: &Use) {
    let wtxn = db.begin_write().unwrap();
    let at = T0 + u.origin;
    let property = StateProperty::new(u.property, u.values).unwrap();
    predicate_intern_property(&wtxn, SPACE, &property, u.origin, at).unwrap();
    predicate_intern_open(&wtxn, SPACE, "treat", "to give medical care", u.origin, at).unwrap();
    intern_open_class_type_ordered(
        &wtxn,
        RowScope::from_bytes(1, SPACE),
        &OpenClassName::parse(u.class).unwrap(),
        OriginKey::new(u.origin),
        at,
    )
    .unwrap();
    wtxn.commit().unwrap();
}

fn vocabulary(db: &redb::Database) -> Vocabulary {
    let rtxn = db.begin_read().unwrap();
    let mut out = Vec::new();
    for row in rtxn.open_table(PREDICATES_TABLE).unwrap().iter().unwrap() {
        let row = row.unwrap().1.value();
        let SchemaOrigin::ImplicitFromWrite { first_seen_lsn } = row.origin() else {
            continue;
        };
        out.push((
            format!("predicate {}", row.description),
            (
                first_seen_lsn,
                row.created_at_unix_nanos,
                Some((row.is_stateful, row.is_volatile)),
            ),
        ));
    }
    for row in rtxn.open_table(ENTITY_TYPES_TABLE).unwrap().iter().unwrap() {
        let row = row.unwrap().1.value();
        let EntityTypeOrigin::OpenClass { first_seen_lsn } = row.origin else {
            continue;
        };
        out.push((
            format!("class {}", row.name),
            (first_seen_lsn.unwrap_or(0), row.created_at_unix_nanos, None),
        ));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn settle(uses: &[Use], arrival: &[usize]) -> Vocabulary {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::tables::fresh_db(&dir);
    for &i in arrival {
        commit(&db, &uses[i]);
    }
    vocabulary(&db)
}

fn strict(n: usize) -> Vec<usize> {
    (0..n).collect()
}

#[test]
fn a_dosage_stated_single_valued_first_keeps_that_cardinality_whatever_commits_first() {
    let uses = [
        Use {
            origin: 4,
            property: "daily dosage",
            values: PropertyValues::One,
            class: "anticoagulant",
        },
        Use {
            origin: 9,
            property: "daily dosage",
            values: PropertyValues::Many,
            class: "anticoagulant",
        },
    ];
    let in_order = settle(&uses, &strict(2));
    assert_eq!(settle(&uses, &[1, 0]), in_order);
    let dosage = in_order
        .iter()
        .find(|(name, _)| name == "predicate daily dosage")
        .unwrap();
    assert_eq!(
        dosage.1,
        (4, T0 + 4, Some((true, true))),
        "the earlier write declares one value at a time"
    );
}

#[test]
fn a_class_named_in_two_filings_is_registered_to_the_earlier_filing() {
    let uses = [
        Use {
            origin: 2,
            property: "jurisdiction",
            values: PropertyValues::Many,
            class: "Statute",
        },
        Use {
            origin: 7,
            property: "jurisdiction",
            values: PropertyValues::One,
            class: "statute",
        },
    ];
    let in_order = settle(&uses, &strict(2));
    assert_eq!(settle(&uses, &[1, 0]), in_order);
    let statute = in_order
        .iter()
        .find(|(name, _)| name == "class statute")
        .unwrap();
    assert_eq!(statute.1, (2, T0 + 2, None));
    let jurisdiction = in_order
        .iter()
        .find(|(name, _)| name == "predicate jurisdiction")
        .unwrap();
    assert_eq!(jurisdiction.1 .2, Some((false, false)), "values accumulate");
}

#[test]
fn a_class_interned_with_no_origin_is_registered_to_the_first_derived_write() {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::tables::fresh_db(&dir);
    let wtxn = db.begin_write().unwrap();
    let scope = RowScope::from_bytes(1, SPACE);
    let class = OpenClassName::parse("enzyme").unwrap();
    let id = intern_open_class_type(&wtxn, scope, &class, T0 + 50).unwrap();
    let later = intern_open_class_type_ordered(&wtxn, scope, &class, OriginKey::new(8), T0 + 8);
    let earlier = intern_open_class_type_ordered(&wtxn, scope, &class, OriginKey::new(3), T0 + 3);
    let again = intern_open_class_type(&wtxn, scope, &class, T0 + 60).unwrap();
    assert_eq!((later.unwrap(), earlier.unwrap(), again), (id, id, id));
    wtxn.commit().unwrap();
    let vocabulary = vocabulary(&db);
    let enzyme = vocabulary
        .iter()
        .find(|(name, _)| name == "class enzyme")
        .unwrap();
    assert_eq!(enzyme.1, (3, T0 + 3, None));
}

fn arb_use() -> impl Strategy<Value = Use> {
    (
        prop::sample::select(vec!["dosage", "blood type"]),
        prop::sample::select(vec![PropertyValues::One, PropertyValues::Many]),
        prop::sample::select(vec!["anticoagulant", "statute", "enzyme"]),
    )
        .prop_map(|(property, values, class)| Use {
            origin: 0,
            property,
            values,
            class,
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn any_commit_order_registers_vocabulary_like_write_order(
        (uses, arrival) in prop::collection::vec(arb_use(), 1..6)
            .prop_flat_map(|mut uses| {
                for (i, u) in uses.iter_mut().enumerate() {
                    u.origin = 3 * i as u64 + 2;
                }
                let n = uses.len();
                (Just(uses), Just(strict(n)).prop_shuffle())
            })
    ) {
        let in_order = settle(&uses, &strict(uses.len()));
        let shuffled = settle(&uses, &arrival);
        prop_assert_eq!(shuffled, in_order, "arrival order {:?}", arrival);
    }
}
