//! A later value of a single-valued property a memory states supersedes the
//! earlier value another memory stated, whatever verb stated either; values of
//! a many-valued property accumulate; values stated for one instant contest.

use super::liveness::{vocabulary, FixtureExtraction};
use super::*;
use crate::statement::statement_get;
use brain_core::nodes::{PropertyValues, StateProperty};
use brain_core::truth::Currency;

/// One stated value: the memory text, the predicate surface, the subject and
/// value quotes, and the timestamp quote dating it.
struct Stated {
    text: &'static str,
    surface: &'static str,
    subject: &'static str,
    value: &'static str,
    at: &'static str,
}

/// One domain's pair of values for one property of one subject.
struct Domain {
    label: &'static str,
    property: &'static str,
    earlier: Stated,
    later: Stated,
}

const DOMAINS: [Domain; 3] = [
    Domain {
        label: "thing",
        property: "Temperature  Reading",
        earlier: Stated {
            text: "At 2023-03-01T14:02:00Z Sensor T-12 read 37.5 C.",
            surface: "read",
            subject: "Sensor T-12",
            value: "37.5 C",
            at: "2023-03-01T14:02:00Z",
        },
        later: Stated {
            text: "Recalibrated; at 2023-03-06T09:00:00Z Sensor T-12 now shows 36.1 C.",
            surface: "shows",
            subject: "Sensor T-12",
            value: "36.1 C",
            at: "2023-03-06T09:00:00Z",
        },
    },
    Domain {
        label: "organization",
        property: "annual price",
        earlier: Stated {
            text: "On 2023-03-03T00:00:00Z Acme Corp renewed at $48,000 per year.",
            surface: "renewed",
            subject: "Acme Corp",
            value: "$48,000 per year",
            at: "2023-03-03T00:00:00Z",
        },
        later: Stated {
            text: "On 2023-04-10T00:00:00Z Acme Corp cut the price to $45,000 per year.",
            surface: "cut",
            subject: "Acme Corp",
            value: "$45,000 per year",
            at: "2023-04-10T00:00:00Z",
        },
    },
    Domain {
        label: "person",
        property: "blood pressure",
        earlier: Stated {
            text: "At 2023-02-01T08:00:00Z Ravi Kumar measured 150/95.",
            surface: "measured",
            subject: "Ravi Kumar",
            value: "150/95",
            at: "2023-02-01T08:00:00Z",
        },
        later: Stated {
            text: "At 2023-02-15T08:00:00Z Ravi Kumar dropped to 130/85.",
            surface: "dropped",
            subject: "Ravi Kumar",
            value: "130/85",
            at: "2023-02-15T08:00:00Z",
        },
    },
];

fn property(name: &str, values: PropertyValues) -> StateProperty {
    StateProperty::new(name, values).unwrap()
}

/// Publishes `stated` from `memory_id` at `lsn` and returns the stored id of
/// its property statement.
fn publish(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    memory_id: MemoryId,
    lsn: u64,
    label: &str,
    stated: &Stated,
    property: StateProperty,
) -> StatementId {
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let mut input = FixtureExtraction::new(vocabulary, stated.text, &[(stated.subject, label)]);
    let name = property.name().to_owned();
    input.stated_value(
        stated.surface,
        &[stated.subject, stated.value],
        Some(stated.at),
        property,
    );
    let (applied, _) = input.publish(db, memory_id, lsn);
    let documents = applied.into_documents();
    let [document] = documents.as_slice() else {
        panic!("one property statement per stated value: {documents:?}");
    };
    assert_eq!(document.predicate_name, name);
    assert_eq!(document.object_text, stated.value);
    document.id
}

fn statement(db: &crate::MetadataDb, id: StatementId) -> Statement {
    statement_get(&db.read_txn().unwrap(), id).unwrap().unwrap()
}

/// The history changes `memory` logged, with the memory each names as cause.
fn history(db: &crate::MetadataDb, memory: MemoryId) -> Vec<(HistoryChange, Option<MemoryId>)> {
    let read = db.read_txn().unwrap();
    let snapshot = crate::HistorySnapshot::open(&read, db.history_retention(), AT).unwrap();
    snapshot
        .page(memory, None, std::num::NonZeroUsize::new(100).unwrap())
        .unwrap()
        .items
        .into_iter()
        .map(|entry| (entry.event.change, entry.event.by_memory))
        .collect()
}

/// Unix nanoseconds of a `YYYY-MM-DDTHH:MM:SSZ` timestamp.
fn nanos(timestamp: &str) -> u64 {
    let field = |range: std::ops::Range<usize>| timestamp[range].parse::<i64>().unwrap();
    let (year, month, day) = (field(0..4), field(5..7), field(8..10));
    let (year, month) = if month <= 2 {
        (year - 1, month + 9)
    } else {
        (year, month - 3)
    };
    let era = year.div_euclid(400);
    let of_era = year - era * 400;
    let of_year = (153 * month + 2) / 5 + day - 1;
    let days = era * 146_097 + of_era * 365 + of_era / 4 - of_era / 100 + of_year - 719_468;
    let seconds = days * 86_400 + field(11..13) * 3_600 + field(14..16) * 60 + field(17..19);
    u64::try_from(seconds).unwrap() * 1_000_000_000
}

#[test]
fn a_later_value_of_a_single_valued_property_supersedes_the_earlier_value_in_each_domain() {
    for domain in &DOMAINS {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        let one = || property(domain.property, PropertyValues::One);
        let old = publish(
            &db,
            &vocabulary,
            first,
            10,
            domain.label,
            &domain.earlier,
            one(),
        );
        let new = publish(
            &db,
            &vocabulary,
            memory(2),
            11,
            domain.label,
            &domain.later,
            one(),
        );

        let (old_row, new_row) = (statement(&db, old), statement(&db, new));
        assert_eq!(old_row.subject, new_row.subject, "one subject entity");
        assert_eq!(
            old_row.predicate, new_row.predicate,
            "one property predicate"
        );
        assert_eq!(old_row.kind, new_row.kind);
        assert_eq!(
            old_row.currency,
            Currency::Superseded,
            "{}",
            domain.property
        );
        assert_eq!(old_row.superseded_by, Some(new));
        assert_eq!(
            old_row.valid_from_unix_nanos,
            Some(nanos(domain.earlier.at))
        );
        assert_eq!(old_row.valid_to_unix_nanos, Some(nanos(domain.later.at)));
        assert_eq!(new_row.currency, Currency::Current);
        assert_eq!(new_row.supersedes, Some(old));
        assert_eq!(new_row.chain_root, old_row.chain_root);
        assert_eq!(new_row.valid_to_unix_nanos, None);
        assert_eq!(old_row.predicate, new_row.predicate);

        assert!(history(&db, first).contains(&(
            HistoryChange::FactSuperseded(old.to_bytes()),
            Some(memory(2))
        )));
        assert!(history(&db, memory(2))
            .iter()
            .all(|(change, _)| !matches!(change, HistoryChange::FactSuperseded(_))));
    }
}

#[test]
fn an_earlier_value_arriving_after_a_later_one_is_recorded_already_superseded() {
    let domain = &DOMAINS[1];
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let one = || property(domain.property, PropertyValues::One);
    let later = publish(
        &db,
        &vocabulary,
        first,
        10,
        domain.label,
        &domain.later,
        one(),
    );
    let earlier = publish(
        &db,
        &vocabulary,
        memory(2),
        11,
        domain.label,
        &domain.earlier,
        one(),
    );

    let (later_row, earlier_row) = (statement(&db, later), statement(&db, earlier));
    assert_eq!(later_row.currency, Currency::Current);
    assert_eq!(earlier_row.currency, Currency::Superseded);
    assert_eq!(earlier_row.superseded_by, Some(later));
    assert!(history(&db, memory(2)).contains(&(
        HistoryChange::FactSuperseded(earlier.to_bytes()),
        Some(first)
    )));
}

#[test]
fn different_values_stated_for_one_instant_contest_the_property() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let one = || property("notice period", PropertyValues::One);
    let at = "2023-05-01T00:00:00Z";
    let stated = |text, value| Stated {
        text,
        surface: "requires",
        subject: "Lena Ortiz",
        value,
        at,
    };
    let sixty = publish(
        &db,
        &vocabulary,
        first,
        10,
        "person",
        &stated(
            "At 2023-05-01T00:00:00Z Lena Ortiz requires 60 days.",
            "60 days",
        ),
        one(),
    );
    let thirty = publish(
        &db,
        &vocabulary,
        memory(2),
        11,
        "person",
        &stated(
            "At 2023-05-01T00:00:00Z Lena Ortiz requires 30 days.",
            "30 days",
        ),
        one(),
    );
    for id in [sixty, thirty] {
        let row = statement(&db, id);
        assert_eq!(row.currency, Currency::Contested);
        assert_eq!(row.superseded_by, None);
        assert_eq!(row.valid_to_unix_nanos, None);
    }
    let subject = match statement(&db, sixty).subject {
        SubjectRef::Entity(entity) => entity,
        other => panic!("entity subject expected: {other:?}"),
    };
    let txn = db.write_txn().unwrap();
    let contest =
        crate::statement::contest_claims(&txn, scope(), subject, statement(&db, sixty).predicate)
            .unwrap();
    let mut contested: Vec<_> = contest.iter().map(|claim| claim.id).collect();
    contested.sort_unstable();
    let mut expected = vec![sixty, thirty];
    expected.sort_unstable();
    assert_eq!(contested, expected);
}

#[test]
fn values_of_a_many_valued_property_accumulate() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let many = || property("hobby", PropertyValues::Many);
    let stated = |text, value, at| Stated {
        text,
        surface: "plays",
        subject: "Leah",
        value,
        at,
    };
    let chess = publish(
        &db,
        &vocabulary,
        first,
        10,
        "person",
        &stated(
            "On 2023-01-05T00:00:00Z Leah plays chess.",
            "chess",
            "2023-01-05T00:00:00Z",
        ),
        many(),
    );
    let cello = publish(
        &db,
        &vocabulary,
        memory(2),
        11,
        "person",
        &stated(
            "On 2023-02-05T00:00:00Z Leah plays the cello.",
            "the cello",
            "2023-02-05T00:00:00Z",
        ),
        many(),
    );
    for id in [chess, cello] {
        let row = statement(&db, id);
        assert_eq!(row.currency, Currency::Current);
        assert_eq!((row.superseded_by, row.supersedes), (None, None));
        assert_eq!(row.valid_to_unix_nanos, None);
    }
    assert!(history(&db, first)
        .iter()
        .all(|(change, _)| !matches!(change, HistoryChange::FactSuperseded(_))));
}

/// The rows a supersession leaves, in a form two databases can compare.
type Settled = Vec<(Currency, Option<u64>, Option<u64>, bool, bool)>;

fn settle(domain: &Domain) -> Settled {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let one = || property(domain.property, PropertyValues::One);
    let old = publish(
        &db,
        &vocabulary,
        first,
        10,
        domain.label,
        &domain.earlier,
        one(),
    );
    seed_memory(&db, memory(2), Some(SUBJECT));
    let mut input = FixtureExtraction::new(
        &vocabulary,
        domain.later.text,
        &[(domain.later.subject, domain.label)],
    );
    input.stated_value(
        domain.later.surface,
        &[domain.later.subject, domain.later.value],
        Some(domain.later.at),
        one(),
    );
    let derivation = input.prepare(&db, memory(2), AT);
    let applied = commit(&db, &derivation, 11).unwrap();
    let new = applied.into_documents()[0].id;
    let before = [old, new].map(|id| statement(&db, id));
    let replayed = commit(&db, &derivation, 11).unwrap();
    assert!(
        replayed.into_documents().is_empty(),
        "a replay writes nothing"
    );
    let after = [old, new].map(|id| statement(&db, id));
    assert_eq!(before, after, "a replay leaves the cell as it was");
    after
        .iter()
        .map(|row| {
            (
                row.currency,
                row.valid_from_unix_nanos,
                row.valid_to_unix_nanos,
                row.superseded_by == Some(new),
                row.supersedes == Some(old),
            )
        })
        .collect()
}

#[test]
fn a_supersession_replays_identically() {
    for domain in &DOMAINS {
        let first = settle(domain);
        assert_eq!(first, settle(domain));
        assert_eq!(
            first,
            vec![
                (
                    Currency::Superseded,
                    Some(nanos(domain.earlier.at)),
                    Some(nanos(domain.later.at)),
                    true,
                    false,
                ),
                (
                    Currency::Current,
                    Some(nanos(domain.later.at)),
                    None,
                    false,
                    true,
                ),
            ]
        );
    }
}

/// One start rule for every present-tense standing claim, state or property
/// value: uncited → the said-at instant; a cited start whose calendar unit
/// holds the said-at → the said-at, the finer of the two; any other cited
/// start → that start, open or closed, before or after the said-at.
#[test]
fn a_standing_claim_starts_where_its_cited_time_places_it_else_when_it_was_said() {
    const DAY: u64 = 86_400_000_000_000;
    let (day, said) = (100 * DAY, 100 * DAY + 37_800_000_000_000);
    let unit = |start: u64, length: u64| CitedPeriod {
        start: Some(start),
        start_unit_end: Some(start + length),
    };
    // Facilities "Priya manages Warehouse B", HR "Maria is the procurement
    // lead", clinic "Ravi is on amlodipine": no time cited — said-at.
    assert_eq!(standing_valid_from(None, Some(said)), Some(said));
    // No reference and no cited time: unknown.
    assert_eq!(standing_valid_from(None, None), None);
    for (case, cited, want) in [
        ("as of today", unit(day, DAY), said),
        ("closed from today until Friday", unit(day, DAY), said),
        ("this month's rate", unit(day - 10 * DAY, 30 * DAY), said),
        ("since yesterday", unit(day - DAY, DAY), day - DAY),
        (
            "since Monday, said on Thursday",
            unit(day - 3 * DAY, DAY),
            day - 3 * DAY,
        ),
        (
            "from Monday until Friday",
            unit(day - 3 * DAY, DAY),
            day - 3 * DAY,
        ),
        (
            "starting next Monday",
            unit(day + 4 * DAY, DAY),
            day + 4 * DAY,
        ),
        (
            "as of March 1, year inferred",
            unit(day + 70 * DAY, DAY),
            day + 70 * DAY,
        ),
    ] {
        assert_eq!(
            standing_valid_from(Some(cited), Some(said)),
            Some(want),
            "{case}"
        );
    }
}

/// "Until Friday the pool closes at 18:00", said on Thursday, arrives as
/// two pieces: 18:00 holding from the said-at with no end, and 18:00 from
/// Friday's start to its end. The piece holding now ends where the piece of
/// the same value that continues it ends. Same for a clinic ("Ana takes 5 mg
/// until the 20th") and a warehouse ("dock 3 is closed until Monday"). A
/// different value, a denial, another subject or property, or a piece that
/// starts later than the next day or ended before continues nothing.
#[test]
fn a_value_holding_now_ends_where_its_continuation_ends() {
    const DAY: u64 = 86_400_000_000_000;
    let (said, friday_start, friday_end) =
        (100 * DAY + 15 * 3_600_000_000_000, 101 * DAY, 102 * DAY);
    let text = |value: &str| StatementObject::Value(StatementValue::Text(value.to_owned()));
    let piece = |subject: u8, property: &str, value: &str, affirmed: bool| StatedPiece {
        subject: EntityId::from_bytes([subject; 16]),
        property: property.to_owned(),
        object: text(value),
        affirmed,
    };
    for (subject, property, value, other) in [
        (1, "closing time", "T18:00", "T20:00"),
        (2, "dose", "5 mg", "10 mg"),
        (3, "status", "closed", "open"),
    ] {
        let now = piece(subject, property, value, true);
        let mut ends = StatedEnds::default();
        ends.record(now.clone(), friday_start, friday_end);
        assert_eq!(
            ends.continuation(&now, said),
            Some(friday_end),
            "{property}"
        );

        // The latest-ending continuation wins.
        ends.record(now.clone(), friday_start, friday_end + DAY);
        assert_eq!(
            ends.continuation(&now, said),
            Some(friday_end + DAY),
            "{property}"
        );

        let mut unrelated = StatedEnds::default();
        unrelated.record(
            piece(subject, property, other, true),
            friday_start,
            friday_end,
        );
        unrelated.record(
            piece(subject, property, value, false),
            friday_start,
            friday_end,
        );
        unrelated.record(
            piece(subject + 10, property, value, true),
            friday_start,
            friday_end,
        );
        unrelated.record(
            piece(subject, "opening time", value, true),
            friday_start,
            friday_end,
        );
        unrelated.record(now.clone(), said + 2 * DAY, said + 5 * DAY);
        unrelated.record(now.clone(), said - 3 * DAY, said);
        assert_eq!(unrelated.continuation(&now, said), None, "{property}");
    }
}

#[test]
fn a_sealed_derivation_keeps_the_stated_property() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let stated = &DOMAINS[0].earlier;
    let mut input = FixtureExtraction::new(&vocabulary, stated.text, &[(stated.subject, "thing")]);
    input.stated_value(
        stated.surface,
        &[stated.subject, stated.value],
        Some(stated.at),
        property("temperature reading", PropertyValues::One),
    );
    let derivation = input.prepare(&db, first, AT);
    let sealed = derivation.seal_body(&keys()).unwrap();
    let opened = SpaceDerivation::open(
        identity(),
        NAMESPACE,
        derivation.origin(),
        Some(SUBJECT),
        derivation.stamp(),
        DerivationSeal {
            bytes: &sealed,
            source_text: Some(stated.text),
        },
        &keys(),
    )
    .unwrap();
    assert_eq!(opened, derivation);
}

/// Two memories that state a value without any time and without a said-at:
/// each value holds from its memory's recorded ingestion time, so the later
/// write supersedes the earlier one instead of contesting it.
#[test]
fn an_undated_value_holds_from_its_ingestion_time_and_a_later_write_supersedes_it() {
    // Both writes were accepted before the derivation clock reads them.
    let (earlier, later) = (nanos("2023-11-01T09:00:00Z"), nanos("2023-11-10T10:00:00Z"));
    for domain in &DOMAINS {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        let one = || property(domain.property, PropertyValues::One);
        let mut ids = Vec::new();
        for (memory_id, lsn, stated, ingested) in [
            (first, 10, &domain.earlier, earlier),
            (memory(2), 11, &domain.later, later),
        ] {
            if memory_id != memory(1) {
                seed_memory(&db, memory_id, Some(SUBJECT));
            }
            let mut input =
                FixtureExtraction::new(&vocabulary, stated.text, &[(stated.subject, domain.label)]);
            input.ingested_at(ingested);
            input.stated_value(stated.surface, &[stated.subject, stated.value], None, one());
            let (applied, _) = input.publish(&db, memory_id, lsn);
            ids.push(applied.into_documents()[0].id);
        }
        let (old_row, new_row) = (statement(&db, ids[0]), statement(&db, ids[1]));
        assert_eq!(
            old_row.currency,
            Currency::Superseded,
            "{}: {old_row:#?} {new_row:#?}",
            domain.label
        );
        assert_eq!(old_row.superseded_by, Some(ids[1]));
        assert_eq!(old_row.valid_from_unix_nanos, Some(earlier));
        assert_eq!(old_row.valid_to_unix_nanos, Some(later));
        assert_eq!(new_row.currency, Currency::Current);
        assert_eq!(new_row.valid_from_unix_nanos, Some(later));
    }
}

/// A value that is itself the time its fact cites ("the filing deadline is
/// March 3", "the next dose is due at 14:00 tomorrow", "the renewal date is
/// June 30") never dates its claim: the claim holds from when it was said,
/// not from the deadline, so it is no plan and supersedes the earlier value
/// at once. A sibling fact of the memory dating the same subject's change
/// ("moves ... starting the 21st") lends its start instead.
#[test]
fn a_time_valued_value_never_dates_its_claim() {
    let said = nanos("2026-12-17T15:48:00Z");
    for (label, text, subject, value) in [
        (
            "organization",
            "Park Lane LLP filing deadline is 2027-03-03T00:00:00Z.",
            "Park Lane LLP",
            "2027-03-03T00:00:00Z",
        ),
        (
            "person",
            "Ravi Kumar next dose is due 2026-12-18T14:00:00Z.",
            "Ravi Kumar",
            "2026-12-18T14:00:00Z",
        ),
        (
            "organization",
            "Acme Corp renewal date is now 2027-06-30T00:00:00Z.",
            "Acme Corp",
            "2027-06-30T00:00:00Z",
        ),
    ] {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        let mut input = FixtureExtraction::new(&vocabulary, text, &[(subject, label)]);
        input.ingested_at(said);
        input.stated_value(
            "is",
            &[subject, value],
            Some(value),
            property("due time", PropertyValues::One),
        );
        let (applied, _) = input.publish(&db, first, 10);
        let row = statement(&db, applied.into_documents()[0].id);
        assert_eq!(row.valid_from_unix_nanos, Some(said), "{text}: {row:#?}");
        assert_eq!(row.valid_to_unix_nanos, None, "{text}");
    }

    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Standup Team moves 2026-12-21T00:00:00Z; Standup Team is 2026-12-21T10:00:00Z.";
    let mut input = FixtureExtraction::new(&vocabulary, text, &[("Standup Team", "organization")]);
    input.ingested_at(said);
    input.candidate_with_timestamp(
        AssertionKind::Event,
        "moves",
        &["Standup Team"],
        Some("2026-12-21T00:00:00Z"),
    );
    input.stated_value(
        "is",
        &["Standup Team", "2026-12-21T10:00:00Z"],
        Some("2026-12-21T10:00:00Z"),
        property("start time", PropertyValues::One),
    );
    let (applied, _) = input.publish(&db, first, 10);
    let documents = applied.into_documents();
    let row = documents
        .iter()
        .map(|document| statement(&db, document.id))
        .find(|row| {
            matches!(
                &row.object,
                brain_core::nodes::statement::StatementObject::Value(
                    brain_core::nodes::statement::StatementValue::Text(text)
                ) if text.contains("10:00")
            )
        })
        .expect("the start time statement");
    assert_eq!(
        row.valid_from_unix_nanos,
        Some(nanos("2026-12-21T00:00:00Z")),
        "the sibling's dated start: {row:#?}"
    );
}

/// Publishes `stated` from `memory_id` at `lsn` with `modality`, under
/// `domain`'s single-valued property, and returns the statements it filed.
fn publish_with_modality(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    memory_id: MemoryId,
    lsn: u64,
    domain: &Domain,
    stated: &Stated,
    modality: brain_core::nodes::Modality,
) -> Vec<StatementId> {
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let mut input =
        FixtureExtraction::new(vocabulary, stated.text, &[(stated.subject, domain.label)])
            .with_modality(modality);
    input.stated_value(
        stated.surface,
        &[stated.subject, stated.value],
        Some(stated.at),
        property(domain.property, PropertyValues::One),
    );
    let (applied, _) = input.publish(db, memory_id, lsn);
    applied
        .into_documents()
        .into_iter()
        .map(|document| document.id)
        .collect()
}

#[test]
fn a_value_stated_only_as_possible_files_a_modal_statement_and_leaves_the_stated_value_current() {
    use brain_core::nodes::Modality;
    for domain in &DOMAINS {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        let old = publish_with_modality(
            &db,
            &vocabulary,
            first,
            10,
            domain,
            &domain.earlier,
            Modality::Required,
        );
        let [old] = old.as_slice() else {
            panic!("a required value files its statement: {old:?}");
        };
        for (slot, modality) in [
            Modality::Possible,
            Modality::Expected,
            Modality::Desired,
            Modality::Counterfactual,
            Modality::Recommended,
        ]
        .into_iter()
        .enumerate()
        {
            let filed = publish_with_modality(
                &db,
                &vocabulary,
                memory(2 + slot as u64),
                11 + slot as u64,
                domain,
                &domain.later,
                modality,
            );
            let [modal] = filed.as_slice() else {
                panic!("{modality:?} {}: {filed:?}", domain.property);
            };
            assert_eq!(
                Some(statement(&db, *modal).modality),
                brain_core::truth::ClaimModality::of(modality),
                "{modality:?}"
            );
            assert_eq!(
                statement(&db, *old).currency,
                Currency::Current,
                "{modality:?}"
            );
        }
        let filed = publish_with_modality(
            &db,
            &vocabulary,
            memory(9),
            20,
            domain,
            &domain.later,
            Modality::Permitted,
        );
        let [new] = filed.as_slice() else {
            panic!("a permitted value files its statement: {filed:?}");
        };
        let old_row = statement(&db, *old);
        assert_eq!(
            old_row.currency,
            Currency::Superseded,
            "{}",
            domain.property
        );
        assert_eq!(old_row.superseded_by, Some(*new));
    }
}
