//! A move told the way the composer states it: the change with its origin and
//! destination, the destination as the value that holds, the origin denied
//! "no longer", and the origin as the value held before the change, its time
//! citing the change words with no date of its own. The memory's account ends
//! the origin, the destination is the value in force, and every edge that
//! states the origin as held ends with the claims that state it.

use super::liveness::{citation, vocabulary, FixtureExtraction};
use super::own_account::DAY;
use super::own_account::{
    cell, cites, publish_residence, residence, statements, subject_entity, Lives, FIRST_SAID,
    MOVE_SAID, PRIYA_IN_BERLIN,
};
use super::*;
use crate::statement::contest_claims;
use crate::tables::relation::relation_from_metadata;
use brain_core::nodes::assertion::Polarity as EdgePolarity;
use brain_core::nodes::assertion_derivation::{
    CandidateRole, CandidateSlot, CitationRef, ProposedTime, ProposedTimeUse,
};
use brain_core::nodes::relation::GenericRelationSlot;
use brain_core::nodes::{AssertionKind, AssertionTime, Polarity, StructuralSlot, Zone};
use brain_core::time::{TimePrecision, ZoneOffset};
use brain_core::truth::{Currency, Polarity as ClaimPolarity};

const MOVE: &str = "Priya Raman has moved from Berlin to Amsterdam; she no longer lives in Berlin.";

/// The calendar day holding `MOVE_SAID`, the memory's reference instant.
const MOVE_DAY: &str = "2023-10-20";

/// A time circumstance: cited at `quote` when given, valued at `day` when
/// given; `None` for both is a time the composer inferred with no date.
fn time(text: &str, quote: Option<&str>, day: Option<&str>) -> CandidateSlot {
    let span = quote.map(|quote| citation(text, quote));
    let time = AssertionTime::new(
        quote.map(Into::into),
        span,
        day.map(Into::into),
        if day.is_some() {
            TimePrecision::Day
        } else {
            TimePrecision::Unknown
        },
        Zone::Offset(ZoneOffset::UTC),
        false,
        None,
    )
    .unwrap();
    CandidateSlot::Time(Box::new(
        ProposedTime::new(
            time,
            ProposedTimeUse::Standalone,
            span.map(CitationRef::Text),
        )
        .unwrap(),
    ))
}

fn when(value: CandidateSlot) -> CandidateRole {
    CandidateRole::Slot {
        slot: StructuralSlot::Time,
        value,
    }
}

fn qualifier(label: &str, value: CandidateSlot) -> CandidateRole {
    CandidateRole::Qualifier {
        label: label.into(),
        value,
    }
}

/// One fact of the composed move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fact {
    /// The change with its origin and destination roles, its time inferred
    /// with no date.
    Change,
    /// The change naming only where it went, as an object: no origin or
    /// destination role.
    ChangeWithoutRoles,
    /// The destination as the value that holds, as of the reference day, its
    /// time uncited.
    Holds,
    /// The origin denied "no longer", dated the reference day.
    Denied,
    /// The origin as the value held before the change: its time cites "no
    /// longer" and has no date.
    HeldBefore,
}

/// Every fact the composer gave the move live (eval-ladder rung 2, memory
/// five), in its order.
const AS_COMPOSED: [Fact; 4] = [Fact::Change, Fact::Holds, Fact::Denied, Fact::HeldBefore];

/// The move with `facts`, each with the role and time layout the composer
/// gave it live.
fn publish_composed_move(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    memory_id: MemoryId,
    lsn: u64,
    facts: &[Fact],
) {
    seed_memory(db, memory_id, Some(SUBJECT));
    let mut input = FixtureExtraction::new(
        vocabulary,
        MOVE,
        &[
            ("Priya Raman", "person"),
            ("Berlin", "place"),
            ("Amsterdam", "place"),
        ],
    );
    input.ingested_at(MOVE_SAID);
    for &fact in facts {
        let subject = input.slot_role(StructuralSlot::Subject, "Priya Raman");
        let object = |name| input.slot_role(StructuralSlot::Object, name);
        let referent = |name| qualifier("referent", input.finding(name));
        let (kind, surface, roles, times, property, polarity) = match fact {
            Fact::Change => (
                AssertionKind::Event,
                "moved",
                vec![
                    subject,
                    input.slot_role(StructuralSlot::Origin, "Berlin"),
                    input.slot_role(StructuralSlot::Destination, "Amsterdam"),
                    referent("Priya Raman"),
                ],
                vec![when(time(MOVE, None, None))],
                None,
                Polarity::Positive,
            ),
            Fact::ChangeWithoutRoles => (
                AssertionKind::Event,
                "moved",
                vec![subject, object("Amsterdam")],
                vec![when(time(MOVE, None, None))],
                None,
                Polarity::Positive,
            ),
            Fact::Holds => (
                AssertionKind::State,
                "moved",
                vec![
                    subject,
                    object("Amsterdam"),
                    referent("Priya Raman"),
                    referent("Berlin"),
                ],
                vec![when(time(MOVE, None, Some(MOVE_DAY)))],
                Some(residence()),
                Polarity::Positive,
            ),
            Fact::Denied => (
                AssertionKind::Event,
                "lives",
                vec![
                    subject,
                    object("Berlin"),
                    qualifier("qualifier", time(MOVE, Some("no longer"), Some(MOVE_DAY))),
                ],
                vec![when(time(MOVE, Some("no longer"), Some(MOVE_DAY)))],
                Some(residence()),
                Polarity::Negative,
            ),
            Fact::HeldBefore => (
                AssertionKind::Event,
                "lives",
                vec![subject, object("Berlin")],
                vec![when(time(MOVE, Some("no longer"), None))],
                Some(residence()),
                Polarity::Positive,
            ),
        };
        input.with_polarity(polarity);
        input.push(kind, surface, roles, times, property);
    }
    input.publish(db, memory_id, lsn);
}

/// Every edge on record that is neither superseded nor tombstoned.
fn relations(db: &crate::MetadataDb) -> Vec<brain_core::Relation> {
    let read = db.read_txn().unwrap();
    let table = read.open_table(RELATION_METADATA_TABLE).unwrap();
    table
        .iter()
        .unwrap()
        .map(|entry| {
            let (id, row) = entry.unwrap();
            relation_from_metadata(RelationId::from_bytes(id.value()), &row.value())
        })
        .filter(|relation| !relation.tombstoned && relation.superseded_by.is_none())
        .collect()
}

/// The edges that state `object` as the value of `of`'s subject with
/// `polarity`: from the subject to `object` in the object role, each under
/// the sense its own fact used.
fn stating_edges(
    db: &crate::MetadataDb,
    of: &Statement,
    object: EntityId,
    polarity: EdgePolarity,
) -> Vec<brain_core::Relation> {
    relations(db)
        .into_iter()
        .filter(|relation| {
            relation.from_entity == subject_entity(of)
                && relation.to_entity == object
                && relation.polarity == polarity
                && relation.open_label.as_ref().is_some_and(|label| {
                    label.predicate.is_some()
                        && label
                            .role
                            .as_ref()
                            .is_some_and(|role| role.slot() == GenericRelationSlot::Object)
                })
        })
        .collect()
}

/// The edges of `of` itself: those stating its value that its memory
/// projected.
fn own_edges(db: &crate::MetadataDb, of: &Statement) -> Vec<brain_core::Relation> {
    stating_edges(db, of, entity_of(of), EdgePolarity::Affirmed)
        .into_iter()
        .filter(|edge| edge.evidence.contains(&memory(1)))
        .collect()
}

fn entity_of(s: &Statement) -> EntityId {
    match s.object {
        StatementObject::Entity(entity) => entity,
        ref other => panic!("entity object expected: {other:?}"),
    }
}

/// The residence cell after "lives in Berlin" and then the composed move:
/// Amsterdam in force from the move, no Berlin affirmation open, the denial
/// current, no contest.
fn assert_moved(db: &crate::MetadataDb, earlier: &Statement) {
    let rows = cell(db, earlier);
    for row in &rows {
        assert_ne!(row.currency, Currency::Contested, "{row:#?}");
    }
    let amsterdam: Vec<_> = rows.iter().filter(|s| s.object != earlier.object).collect();
    let [amsterdam] = amsterdam.as_slice() else {
        panic!("one Amsterdam claim: {rows:#?}");
    };
    assert_eq!(amsterdam.currency, Currency::Current);
    assert_eq!(amsterdam.valid_from_unix_nanos, Some(MOVE_SAID));
    assert_eq!(amsterdam.valid_to_unix_nanos, None);
    assert_eq!(amsterdam.chain_root, earlier.chain_root);
    for berlin in rows.iter().filter(|s| s.object == earlier.object) {
        if berlin.polarity == ClaimPolarity::Affirmed {
            assert!(
                berlin.valid_to_unix_nanos.is_some_and(|to| to <= MOVE_SAID),
                "an affirmed Berlin claim ended at the move: {berlin:#?}"
            );
        } else {
            assert_eq!(berlin.currency, Currency::Current, "{berlin:#?}");
        }
    }
    let txn = db.write_txn().unwrap();
    let contest =
        contest_claims(&txn, scope(), subject_entity(earlier), earlier.predicate).unwrap();
    assert!(contest.is_empty(), "no contest: {contest:#?}");
}

#[test]
fn a_value_held_before_a_change_ends_though_its_time_cites_only_the_change_words() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let earlier = publish_residence(&db, &vocabulary, first, 10, &PRIYA_IN_BERLIN, FIRST_SAID);
    publish_composed_move(&db, &vocabulary, memory(2), 11, &AS_COMPOSED);
    assert_moved(&db, &earlier);

    let held_before = cell(&db, &earlier)
        .into_iter()
        .find(|s| {
            s.object == earlier.object
                && s.polarity == ClaimPolarity::Affirmed
                && cites(s, memory(2))
        })
        .expect("the value held before the change is on record");
    assert_eq!(held_before.valid_from_unix_nanos, None, "start unstated");
    assert_eq!(held_before.valid_to_unix_nanos, Some(MOVE_SAID));
}

#[test]
fn the_edge_stating_a_value_a_later_memory_ended_ends_with_it() {
    let without_held_before = [Fact::Change, Fact::Holds, Fact::Denied];
    for facts in [&AS_COMPOSED[..], &without_held_before[..]] {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        let earlier = publish_residence(&db, &vocabulary, first, 10, &PRIYA_IN_BERLIN, FIRST_SAID);
        publish_composed_move(&db, &vocabulary, memory(2), 11, facts);
        assert_moved(&db, &earlier);

        let berlin = entity_of(&earlier);
        let own = own_edges(&db, &earlier);
        let [_lived] = own.as_slice() else {
            panic!("{facts:?}: one Berlin edge of the earlier claim: {own:#?}");
        };
        let affirmed = stating_edges(&db, &earlier, berlin, EdgePolarity::Affirmed);
        assert!(
            affirmed
                .iter()
                .all(|edge| edge.valid_to_unix_nanos.is_some_and(|to| to <= MOVE_SAID)),
            "{facts:?}: every Berlin edge ended at the move: {affirmed:#?}"
        );
        let amsterdam = cell(&db, &earlier)
            .into_iter()
            .find(|s| s.object != earlier.object)
            .unwrap();
        let lives = stating_edges(&db, &earlier, entity_of(&amsterdam), EdgePolarity::Affirmed);
        let [lives] = lives.as_slice() else {
            panic!("{facts:?}: one Amsterdam edge: {lives:#?}");
        };
        assert_eq!(lives.valid_to_unix_nanos, None, "{lives:#?}");
        let denied = stating_edges(&db, &earlier, berlin, EdgePolarity::Denied);
        assert!(
            denied.iter().all(|edge| edge.valid_to_unix_nanos.is_none()),
            "the denial's edge stays in force: {denied:#?}"
        );
    }
}

/// A value affirmed again after the move holds again, and so does its edge.
#[test]
fn an_edge_ended_with_its_value_holds_again_when_a_later_memory_affirms_the_value() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let earlier = publish_residence(&db, &vocabulary, first, 10, &PRIYA_IN_BERLIN, FIRST_SAID);
    publish_composed_move(&db, &vocabulary, memory(2), 11, &AS_COMPOSED);
    let berlin = entity_of(&earlier);
    let ended = stating_edges(&db, &earlier, berlin, EdgePolarity::Affirmed);
    assert!(
        ended.iter().all(|edge| edge.valid_to_unix_nanos.is_some()),
        "the Berlin edge ended at the move: {ended:#?}"
    );
    let back = Lives {
        text: "Priya Raman lives in Berlin again.",
        person: "Priya Raman",
        city: "Berlin",
    };
    let returned = publish_residence(&db, &vocabulary, memory(3), 12, &back, AT - 5 * DAY);
    assert_eq!(returned.currency, Currency::Current, "{returned:#?}");

    let edges = stating_edges(&db, &earlier, entity_of(&earlier), EdgePolarity::Affirmed);
    assert!(
        edges.iter().any(|edge| edge.valid_to_unix_nanos.is_none()),
        "the Berlin edge holds again: {edges:#?}"
    );
    assert!(statements(&db)
        .iter()
        .all(|s| s.currency != Currency::Contested));
}

/// The earlier claim's one Berlin edge and whether it is still open.
fn berlin_edge_open(db: &crate::MetadataDb, earlier: &Statement) -> bool {
    let edges = own_edges(db, earlier);
    let [edge] = edges.as_slice() else {
        panic!("one affirmed Berlin edge: {edges:#?}");
    };
    edge.valid_to_unix_nanos.is_none()
}

/// The earlier memory's Berlin claim as it stands now.
fn first_claim(db: &crate::MetadataDb, earlier: &Statement) -> Statement {
    cell(db, earlier)
        .into_iter()
        .find(|s| s.id == earlier.id)
        .unwrap()
}

/// Degraded: the composer returns only the new value. World time orders it
/// after the earlier value, which ends at it, edge and all.
#[test]
fn a_new_value_alone_ends_the_earlier_value_and_its_edge() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let earlier = publish_residence(&db, &vocabulary, first, 10, &PRIYA_IN_BERLIN, FIRST_SAID);
    publish_composed_move(&db, &vocabulary, memory(2), 11, &[Fact::Holds]);
    assert_moved(&db, &earlier);
    assert!(!berlin_edge_open(&db, &earlier));
}

/// Degraded: the composer returns only the denial. The later denial ends the
/// earlier value at its start, edge and all; the denial stands.
#[test]
fn a_denial_alone_ends_the_earlier_value_and_its_edge() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let earlier = publish_residence(&db, &vocabulary, first, 10, &PRIYA_IN_BERLIN, FIRST_SAID);
    publish_composed_move(&db, &vocabulary, memory(2), 11, &[Fact::Denied]);
    let rows = cell(&db, &earlier);
    for row in &rows {
        assert_ne!(row.currency, Currency::Contested, "{row:#?}");
    }
    assert_eq!(
        first_claim(&db, &earlier).valid_to_unix_nanos,
        Some(MOVE_SAID)
    );
    let denial: Vec<_> = rows
        .iter()
        .filter(|s| s.polarity == ClaimPolarity::Denied)
        .collect();
    let [denial] = denial.as_slice() else {
        panic!("one denial: {rows:#?}");
    };
    assert_eq!(denial.currency, Currency::Current);
    assert!(!berlin_edge_open(&db, &earlier));
    let denied = stating_edges(&db, &earlier, entity_of(&earlier), EdgePolarity::Denied);
    assert!(
        !denied.is_empty() && denied.iter().all(|edge| edge.valid_to_unix_nanos.is_none()),
        "{denied:#?}"
    );
}

/// Degraded: the change comes without origin or destination roles. The
/// memory's denial still orders its own account, so the cell ends the same.
#[test]
fn a_change_without_origin_or_destination_still_ends_the_value_its_memory_denies() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let earlier = publish_residence(&db, &vocabulary, first, 10, &PRIYA_IN_BERLIN, FIRST_SAID);
    let facts = [
        Fact::ChangeWithoutRoles,
        Fact::Holds,
        Fact::Denied,
        Fact::HeldBefore,
    ];
    publish_composed_move(&db, &vocabulary, memory(2), 11, &facts);
    assert_moved(&db, &earlier);
    assert!(!berlin_edge_open(&db, &earlier));
}

/// Degraded: neither a change with an origin nor a denial orders the
/// memory's two values for one instant. The cell records the dispute rather
/// than pick one, and the edge of a disputed value stays open.
#[test]
fn values_nothing_in_their_memory_orders_contest_and_keep_their_edges() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let earlier = publish_residence(&db, &vocabulary, first, 10, &PRIYA_IN_BERLIN, FIRST_SAID);
    let facts = [Fact::ChangeWithoutRoles, Fact::Holds, Fact::HeldBefore];
    publish_composed_move(&db, &vocabulary, memory(2), 11, &facts);
    let txn = db.write_txn().unwrap();
    let contest =
        contest_claims(&txn, scope(), subject_entity(&earlier), earlier.predicate).unwrap();
    drop(txn);
    assert!(!contest.is_empty(), "{:#?}", cell(&db, &earlier));
    assert!(
        cell(&db, &earlier)
            .iter()
            .all(|s| s.currency != Currency::Current || s.valid_to_unix_nanos.is_some()),
        "no value is reported as the one in force: {:#?}",
        cell(&db, &earlier)
    );
    assert!(berlin_edge_open(&db, &earlier));
}

/// Degraded: the composer returns nothing about the property. The cell and
/// its edge stay as they were.
#[test]
fn a_memory_stating_nothing_of_the_value_leaves_the_cell_and_its_edge_as_they_were() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let earlier = publish_residence(&db, &vocabulary, first, 10, &PRIYA_IN_BERLIN, FIRST_SAID);
    publish_composed_move(&db, &vocabulary, memory(2), 11, &[]);
    let rows = cell(&db, &earlier);
    let [only] = rows.as_slice() else {
        panic!("the earlier claim alone: {rows:#?}");
    };
    assert_eq!(only.currency, Currency::Current);
    assert_eq!(only.valid_to_unix_nanos, None);
    assert!(berlin_edge_open(&db, &earlier));
}
