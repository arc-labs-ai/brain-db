//! A consolidated memory restates its sources' claims at their times and
//! never decides a cell against them; a state dated to a period ("as of
//! today") holds from that period on instead of ending with it.

use super::liveness::{citation, vocabulary, FixtureExtraction};
use super::*;
use crate::statement::{contest_claims, read_evidence_ids_w, statement_get};
use crate::tables::edge::{
    derived_by, origin as edge_origin, zero_disambiguator, EdgeData, ScopedEdgeWriter,
};
use crate::tables::relation::relation_from_metadata;
use crate::tables::statement::statement_from_metadata;
use brain_core::nodes::assertion_derivation::{
    CandidateRole, CandidateSlot, CitationRef, ProposedTime, ProposedTimeUse,
};
use brain_core::nodes::{
    AssertionTime, Polarity, PropertyValues, StateProperty, StructuralSlot, Zone,
};
use brain_core::time::TimePrecision;
use brain_core::truth::Currency;

/// One stated value: the memory text, the predicate surface, the subject and
/// value quotes, and the timestamp quote dating it.
struct Stated {
    text: &'static str,
    surface: &'static str,
    value: &'static str,
    at: &'static str,
}

/// A summary's restatement of a value: its predicate surface and value quote.
struct Restated {
    surface: &'static str,
    value: &'static str,
}

/// One domain's update pair for one property of one subject, and a summary
/// of both written later in its own words.
struct Domain {
    label: &'static str,
    subject: &'static str,
    property: &'static str,
    earlier: Stated,
    later: Stated,
    summary: &'static str,
    restated: [Restated; 2],
}

const DOMAINS: [Domain; 3] = [
    Domain {
        label: "thing",
        subject: "Sensor T-12",
        property: "temperature reading",
        earlier: Stated {
            text: "At 2023-03-01T14:02:00Z Sensor T-12 read 37.5 C.",
            surface: "read",
            value: "37.5 C",
            at: "2023-03-01T14:02:00Z",
        },
        later: Stated {
            text: "Recalibrated; at 2023-03-06T09:00:00Z Sensor T-12 now shows 36.1 C.",
            surface: "shows",
            value: "36.1 C",
            at: "2023-03-06T09:00:00Z",
        },
        summary: "Sensor T-12 recorded 37.5 °C and, after recalibration, displays 36.1 °C.",
        restated: [
            Restated {
                surface: "recorded",
                value: "37.5 °C",
            },
            Restated {
                surface: "displays",
                value: "36.1 °C",
            },
        ],
    },
    Domain {
        label: "organization",
        subject: "Acme Corp",
        property: "annual price",
        earlier: Stated {
            text: "On 2023-03-03T00:00:00Z Acme Corp renewed at $48,000 per year.",
            surface: "renewed",
            value: "$48,000 per year",
            at: "2023-03-03T00:00:00Z",
        },
        later: Stated {
            text: "On 2023-04-10T00:00:00Z Acme Corp cut the price to $45,000 per year.",
            surface: "cut",
            value: "$45,000 per year",
            at: "2023-04-10T00:00:00Z",
        },
        summary: "Acme Corp signed for 48,000 per year, later lowered to 45,000 per year.",
        restated: [
            Restated {
                surface: "signed",
                value: "48,000 per year",
            },
            Restated {
                surface: "lowered",
                value: "45,000 per year",
            },
        ],
    },
    Domain {
        label: "person",
        subject: "Ravi Kumar",
        property: "blood pressure",
        earlier: Stated {
            text: "At 2023-02-01T08:00:00Z Ravi Kumar measured 150/95.",
            surface: "measured",
            value: "150/95",
            at: "2023-02-01T08:00:00Z",
        },
        later: Stated {
            text: "At 2023-02-15T08:00:00Z Ravi Kumar dropped to 130/85.",
            surface: "dropped",
            value: "130/85",
            at: "2023-02-15T08:00:00Z",
        },
        summary: "Ravi Kumar had 150 / 95 at first and improved to 130 / 85.",
        restated: [
            Restated {
                surface: "had",
                value: "150 / 95",
            },
            Restated {
                surface: "improved",
                value: "130 / 85",
            },
        ],
    },
];

/// When the summary was ingested: after every source.
const SUMMARY_INGESTED: &str = "2023-06-01T00:00:00Z";

fn one(domain: &Domain) -> StateProperty {
    StateProperty::new(domain.property, PropertyValues::One).unwrap()
}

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
    let (hour, minute, second) = if timestamp.len() > 10 {
        (field(11..13), field(14..16), field(17..19))
    } else {
        (0, 0, 0)
    };
    let seconds = days * 86_400 + hour * 3_600 + minute * 60 + second;
    u64::try_from(seconds).unwrap() * 1_000_000_000
}

/// Publishes one source's stated value and returns its statement's id.
fn publish_source(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    memory_id: MemoryId,
    lsn: u64,
    domain: &Domain,
    stated: &Stated,
) -> StatementId {
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let mut input =
        FixtureExtraction::new(vocabulary, stated.text, &[(domain.subject, domain.label)]);
    input.stated_value(
        stated.surface,
        &[domain.subject, stated.value],
        Some(stated.at),
        one(domain),
    );
    let (applied, _) = input.publish(db, memory_id, lsn);
    applied.into_documents()[0].id
}

/// Writes `memory` as a `Consolidated` memory derived from `sources`.
fn seed_consolidated(db: &crate::MetadataDb, memory_id: MemoryId, sources: &[MemoryId]) {
    let txn = db.write_txn().unwrap();
    {
        let row = MemoryMetadata::new_active(
            memory_id,
            NAMESPACE,
            identity().space(),
            SessionId(4),
            memory_id.slot(),
            memory_id.version(),
            Some(MemorySubject::new(SUBJECT).unwrap()),
            TrustTier::Observed,
            MemoryKind::Consolidated,
            [0; 16],
            0.5,
            0,
            AT,
        );
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(&memory_id.to_be_bytes(), row)
            .unwrap();
    }
    memory_scope_index_put(
        &txn,
        scope().namespace_id,
        scope().space_id_bytes,
        memory_id.to_be_bytes(),
    )
    .unwrap();
    crate::extraction_queue_enqueue(&txn, memory_id, AT).unwrap();
    let writer = ScopedEdgeWriter::new(&txn, scope(), identity()).unwrap();
    let data = EdgeData::new(
        1.0,
        edge_origin::AUTO_DERIVED,
        derived_by::CONSOLIDATION_WORKER,
        AT,
    );
    for source in sources {
        writer
            .link(
                NodeRef::Memory(memory_id),
                EdgeKindRef::Builtin(brain_core::EdgeKind::DerivedFrom),
                NodeRef::Memory(*source),
                zero_disambiguator(),
                &data,
            )
            .unwrap();
    }
    txn.commit().unwrap();
}

/// The summary's derivation: each value it restates, citing no time, with
/// its reference time its ingestion after every source.
fn summary_derivation<'a>(
    db: &crate::MetadataDb,
    vocabulary: &'a ActiveVocabulary,
    domain: &'a Domain,
    restated: &[Restated],
) -> SpaceDerivation {
    seed_consolidated(db, memory(3), &[memory(1), memory(2)]);
    let mut input = FixtureExtraction::new(
        vocabulary,
        domain.summary,
        &[(domain.subject, domain.label)],
    );
    input.ingested_at(nanos(SUMMARY_INGESTED));
    for value in restated {
        input.stated_value(
            value.surface,
            &[domain.subject, value.value],
            None,
            one(domain),
        );
    }
    input.prepare(db, memory(3), AT)
}

fn row(db: &crate::MetadataDb, id: StatementId) -> Statement {
    statement_get(&db.read_txn().unwrap(), id).unwrap().unwrap()
}

fn evidence(db: &crate::MetadataDb, id: StatementId) -> Vec<MemoryId> {
    let txn = db.write_txn().unwrap();
    read_evidence_ids_w(&txn, scope(), &row(db, id).evidence).unwrap()
}

fn subject_of(statement: &Statement) -> EntityId {
    match statement.subject {
        SubjectRef::Entity(entity) => entity,
        other => panic!("entity subject expected: {other:?}"),
    }
}

/// Every statement on record, in id order.
fn statements(db: &crate::MetadataDb) -> Vec<Statement> {
    let read = db.read_txn().unwrap();
    let table = crate::space_stats::statement_snapshot(&read).unwrap();
    table
        .iter()
        .unwrap()
        .map(|entry| statement_from_metadata(&entry.unwrap().1.value()).unwrap())
        .collect()
}

/// Every relation on record, in id order.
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
        .collect()
}

/// The update pair settled, then the summary of both applied.
struct Consolidated {
    _dir: tempfile::TempDir,
    db: crate::MetadataDb,
    earlier: StatementId,
    later: StatementId,
    before: Vec<Statement>,
}

fn consolidate(domain: &Domain, restated: &[Restated]) -> Consolidated {
    let (dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let earlier = publish_source(&db, &vocabulary, first, 10, domain, &domain.earlier);
    let later = publish_source(&db, &vocabulary, memory(2), 11, domain, &domain.later);
    let before = statements(&db);
    let derivation = summary_derivation(&db, &vocabulary, domain, restated);
    commit(&db, &derivation, 12).unwrap();
    Consolidated {
        _dir: dir,
        db,
        earlier,
        later,
        before,
    }
}

#[test]
fn a_summary_of_an_update_keeps_the_newer_source_value_current_and_uncontested() {
    for domain in &DOMAINS {
        let settled = consolidate(domain, &domain.restated);
        let db = &settled.db;
        let (earlier, later) = (row(db, settled.earlier), row(db, settled.later));

        assert_eq!(later.currency, Currency::Current, "{}", domain.property);
        assert_eq!(later.superseded_by, None, "{}", domain.property);
        assert_eq!(later.valid_from_unix_nanos, Some(nanos(domain.later.at)));
        assert_eq!(later.valid_to_unix_nanos, None);
        assert_eq!(
            earlier.currency,
            Currency::Superseded,
            "{}",
            domain.property
        );
        assert_eq!(earlier.superseded_by, Some(settled.later));
        assert_eq!(
            earlier.valid_from_unix_nanos,
            Some(nanos(domain.earlier.at))
        );
        assert_eq!(earlier.valid_to_unix_nanos, Some(nanos(domain.later.at)));

        // The summary is evidence for each value it restates, at the
        // source's time, and adds no claim of its own.
        assert_eq!(evidence(db, settled.earlier), vec![memory(1), memory(3)]);
        assert_eq!(evidence(db, settled.later), vec![memory(2), memory(3)]);
        let after = statements(db);
        assert_eq!(after.len(), settled.before.len(), "{}", domain.property);
        assert!(after.iter().all(|s| s.currency != Currency::Contested));
        let txn = db.write_txn().unwrap();
        assert!(
            contest_claims(&txn, scope(), subject_of(&later), later.predicate)
                .unwrap()
                .is_empty(),
            "{}",
            domain.property
        );
    }
}

/// The memories `memory` is joined to by derived `FollowedBy` edges, as
/// `(from, to)` pairs, in either direction.
fn thread_links(db: &crate::MetadataDb, memory: MemoryId) -> Vec<(MemoryId, MemoryId)> {
    use crate::tables::edge::{range_bounds, EdgeKey, EDGES_REVERSE_TABLE, EDGES_TABLE};
    let read = db.read_txn().unwrap();
    let anchor = NodeRef::Memory(memory);
    let kind = EdgeKindRef::Builtin(brain_core::EdgeKind::FollowedBy);
    let (low, high) = range_bounds(anchor, Some(kind));
    let mut links = Vec::new();
    for (incoming, table) in [(false, EDGES_TABLE), (true, EDGES_REVERSE_TABLE)] {
        let edges = read.open_table(table).unwrap();
        for entry in edges.range(low.as_slice()..=high.as_slice()).unwrap() {
            let (key, _) = entry.unwrap();
            let key = EdgeKey::decode(key.value()).unwrap();
            if let (true, NodeRef::Memory(peer)) = (key.from == anchor, key.to) {
                links.push(if incoming {
                    (peer, memory)
                } else {
                    (memory, peer)
                });
            }
        }
    }
    links
}

#[test]
fn a_summary_is_never_a_member_of_its_sources_thread() {
    for domain in &DOMAINS {
        let settled = consolidate(domain, &domain.restated);
        let db = &settled.db;
        assert!(
            thread_links(db, memory(3)).is_empty(),
            "{}: the summary joins no thread",
            domain.property
        );
        assert_eq!(
            thread_links(db, memory(1)),
            vec![(memory(1), memory(2))],
            "{}: the sources keep their own succession",
            domain.property
        );
    }
}

/// A summary derived from the earlier memory alone that states the later
/// value: none of its sources stated that value, so it is no claim, and the
/// cell keeps the standing its source claims decided.
#[test]
fn a_summary_value_no_source_states_is_not_a_claim() {
    for domain in &DOMAINS {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        let earlier = publish_source(&db, &vocabulary, first, 10, domain, &domain.earlier);
        let later = publish_source(&db, &vocabulary, memory(2), 11, domain, &domain.later);
        let before = statements(&db);
        seed_consolidated(&db, memory(3), &[memory(1)]);
        let mut input = FixtureExtraction::new(
            &vocabulary,
            domain.summary,
            &[(domain.subject, domain.label)],
        );
        input.ingested_at(nanos(SUMMARY_INGESTED));
        let unstated = &domain.restated[1];
        input.stated_value(
            unstated.surface,
            &[domain.subject, unstated.value],
            None,
            one(domain),
        );
        let derivation = input.prepare(&db, memory(3), AT);
        let applied = commit(&db, &derivation, 12).unwrap();
        assert!(applied.into_documents().is_empty(), "{}", domain.property);
        assert_eq!(statements(&db), before, "{}", domain.property);
        assert_eq!(row(&db, later).currency, Currency::Current);
        assert_eq!(row(&db, earlier).currency, Currency::Superseded);
    }
}

/// The rows a consolidation leaves, in a form two databases can compare.
fn settle(domain: &Domain) -> Vec<Statement> {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    publish_source(&db, &vocabulary, first, 10, domain, &domain.earlier);
    publish_source(&db, &vocabulary, memory(2), 11, domain, &domain.later);
    let derivation = summary_derivation(&db, &vocabulary, domain, &domain.restated);
    commit(&db, &derivation, 12).unwrap();
    let applied = statements(&db);
    let replayed = commit(&db, &derivation, 12).unwrap();
    assert!(
        replayed.into_documents().is_empty(),
        "a replay writes nothing"
    );
    assert_eq!(
        statements(&db),
        applied,
        "a replay leaves the cell as it was"
    );
    applied
}

#[test]
fn a_consolidation_replays_identically() {
    for domain in &DOMAINS {
        assert_eq!(settle(domain), settle(domain), "{}", domain.property);
    }
}

/// A state dated to a day, stated in three domains: its validity starts at
/// the day's start and stays open past the next midnight.
#[test]
fn a_state_as_of_a_day_holds_past_that_day() {
    const DAY: &str = "2023-03-06";
    let start = nanos(DAY);

    // Employment: a declared relation between two named referents.
    let (_dir, db, first) = fixture();
    let schema = vocabulary(&db);
    let text = "As of 2023-03-06 Alice Johnson works_at Acme Corporation.";
    let mut input = FixtureExtraction::new(
        &schema,
        text,
        &[
            ("Alice Johnson", "individual"),
            ("Acme Corporation", "employer"),
        ],
    );
    input.candidate_with_timestamp(
        AssertionKind::State,
        "works_at",
        &["Alice Johnson", "Acme Corporation"],
        Some(DAY),
    );
    input.publish(&db, first, 10);
    let [relation] = relations(&db).try_into().unwrap();
    assert_eq!(relation.valid_from_unix_nanos, Some(start));
    assert_eq!(relation.valid_to_unix_nanos, None, "employment");

    // Equipment: an open relation between a named thing and a named place.
    let (_dir, db, first) = fixture();
    let schema = vocabulary(&db);
    let text = "As of 2023-03-06 Sensor T-12 sits in Warehouse B.";
    let mut input = FixtureExtraction::new(
        &schema,
        text,
        &[("Sensor T-12", "thing"), ("Warehouse B", "place")],
    );
    input.candidate_with_timestamp(
        AssertionKind::State,
        "sits",
        &["Sensor T-12", "Warehouse B"],
        Some(DAY),
    );
    input.publish(&db, first, 10);
    let edges = relations(&db);
    assert!(!edges.is_empty(), "equipment projects a relation");
    for edge in edges {
        assert_eq!(edge.valid_from_unix_nanos, Some(start));
        assert_eq!(edge.valid_to_unix_nanos, None, "equipment");
    }

    // Patient record: a declared state with a text value.
    let (_dir, db, first) = fixture();
    let schema = vocabulary(&db);
    let text = "As of 2023-03-06 Ravi Kumar home_city Pune.";
    let mut input = FixtureExtraction::new(&schema, text, &[("Ravi Kumar", "individual")]);
    input.candidate_with_timestamp(
        AssertionKind::State,
        "home_city",
        &["Ravi Kumar", "Pune"],
        Some(DAY),
    );
    input.publish(&db, first, 10);
    let [statement] = statements(&db).try_into().unwrap();
    assert_eq!(statement.valid_from_unix_nanos, Some(start));
    assert_eq!(statement.valid_to_unix_nanos, None, "patient record");
}

#[test]
fn a_state_with_a_stated_end_ends_there() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let span = "2023-03-06/2023-03-10";
    let text = "From 2023-03-06/2023-03-10 Alice Johnson works_at Acme Corporation.";
    let mut input = FixtureExtraction::new(
        &vocabulary,
        text,
        &[
            ("Alice Johnson", "individual"),
            ("Acme Corporation", "employer"),
        ],
    );
    input.candidate_with_timestamp(
        AssertionKind::State,
        "works_at",
        &["Alice Johnson", "Acme Corporation"],
        Some(span),
    );
    input.publish(&db, first, 10);
    let [relation] = relations(&db).try_into().unwrap();
    assert_eq!(relation.valid_from_unix_nanos, Some(nanos("2023-03-06")));
    assert_eq!(relation.valid_to_unix_nanos, Some(nanos("2023-03-11")));
}

/// A period that ends in the day its source was written says the state held
/// then, not that it ended there ("pain since Monday" resolved through the
/// day of writing); the same period written days later ends where it says.
/// A clinical self-report, an employment record and a site status alike.
#[test]
fn a_period_ending_on_the_day_it_was_written_leaves_the_state_open() {
    for (text, surface, names) in [
        (
            "From 2023-03-06/2023-03-10 Alice Johnson works_at Acme Corporation.",
            "works_at",
            [
                ("Alice Johnson", "individual"),
                ("Acme Corporation", "employer"),
            ],
        ),
        (
            "From 2023-03-06/2023-03-10 Ravi Kumar visits Pune Clinic.",
            "visits",
            [("Ravi Kumar", "individual"), ("Pune Clinic", "place")],
        ),
        (
            "From 2023-03-06/2023-03-10 Depot 4 serves Harbor Market.",
            "serves",
            [("Depot 4", "thing"), ("Harbor Market", "place")],
        ),
    ] {
        for (written, ends) in [
            ("2023-03-10T15:00:00", None),
            ("2023-03-20T15:00:00", Some(nanos("2023-03-11"))),
        ] {
            let (_dir, db, first) = fixture();
            let vocabulary = vocabulary(&db);
            let mut input = FixtureExtraction::new(&vocabulary, text, &names);
            input.ingested_at(nanos(written));
            let values: Vec<&str> = names.iter().map(|(name, _)| *name).collect();
            input.candidate_with_timestamp(
                AssertionKind::State,
                surface,
                &values,
                Some("2023-03-06/2023-03-10"),
            );
            input.publish(&db, first, 10);
            let [relation] = relations(&db).try_into().unwrap();
            assert_eq!(
                relation.valid_from_unix_nanos,
                Some(nanos("2023-03-06")),
                "{text}"
            );
            assert_eq!(
                relation.valid_to_unix_nanos, ends,
                "{text} written {written}"
            );
        }
    }
}

/// A summary's relation between the endpoints of a current source relation
/// joins that relation and holds over its validity, not from the time the
/// summary cites; a summary relation no source states is not projected.
#[test]
fn a_summary_relation_holds_from_its_source_relation() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let names = [
        ("Alice Johnson", "individual"),
        ("Acme Corporation", "employer"),
    ];
    let text = "As of 2023-03-06 Alice Johnson works_at Acme Corporation.";
    let mut input = FixtureExtraction::new(&vocabulary, text, &names);
    input.candidate_with_timestamp(
        AssertionKind::State,
        "works_at",
        &["Alice Johnson", "Acme Corporation"],
        Some("2023-03-06"),
    );
    input.publish(&db, first, 10);
    seed_memory(&db, memory(2), Some(SUBJECT));
    seed_consolidated(&db, memory(3), &[memory(1), memory(2)]);
    let summary = "Since 2023-05-20 Alice Johnson works_at Acme Corporation.";
    let mut input = FixtureExtraction::new(&vocabulary, summary, &names);
    input.candidate_with_timestamp(
        AssertionKind::State,
        "works_at",
        &["Alice Johnson", "Acme Corporation"],
        Some("2023-05-20"),
    );
    let derivation = input.prepare(&db, memory(3), AT);
    commit(&db, &derivation, 12).unwrap();
    // The restatement carries the source's validity, so it is the source's
    // edge with the summary as one more contributor.
    let [edge] = relations(&db).try_into().unwrap();
    assert_eq!(edge.valid_from_unix_nanos, Some(nanos("2023-03-06")));
    assert_eq!(edge.valid_to_unix_nanos, None);
    assert_eq!(edge.evidence, vec![memory(1), memory(3)]);

    // Derived only from a memory that states no relation: none is projected.
    seed_consolidated(&db, memory(4), &[memory(2)]);
    let mut input = FixtureExtraction::new(&vocabulary, summary, &names);
    input.candidate_with_timestamp(
        AssertionKind::State,
        "works_at",
        &["Alice Johnson", "Acme Corporation"],
        Some("2023-05-20"),
    );
    let derivation = input.prepare(&db, memory(4), AT);
    commit(&db, &derivation, 13).unwrap();
    let [kept] = relations(&db).try_into().unwrap();
    assert_eq!(kept.evidence, vec![memory(1), memory(3)]);
}

/// A summary that names, beside its sources' subject, a referent none of its
/// sources bound: the summary text, the restated value's surface and quote,
/// and the new name with its referent label.
const NEW_NAMES: [(&str, &str, &str, &str, &str); 3] = [
    (
        "Sensor T-12, serviced by Northwind Labs, displays 36.1 °C.",
        "displays",
        "36.1 °C",
        "Northwind Labs",
        "organization",
    ),
    (
        "Acme Corp, advised by Dana Ruiz, pays 45,000 per year.",
        "pays",
        "45,000 per year",
        "Dana Ruiz",
        "person",
    ),
    (
        "Ravi Kumar, seen at Lakeside Clinic, improved to 130 / 85.",
        "improved",
        "130 / 85",
        "Lakeside Clinic",
        "place",
    ),
];

#[test]
fn a_summary_creates_no_entity_and_refers_only_to_entities_its_sources_bound() {
    for (domain, (summary, surface, value, name, label)) in DOMAINS.iter().zip(NEW_NAMES) {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        publish_source(&db, &vocabulary, first, 10, domain, &domain.earlier);
        let later = publish_source(&db, &vocabulary, memory(2), 11, domain, &domain.later);
        let entities = || {
            db.read_txn()
                .unwrap()
                .open_table(crate::tables::entity::ENTITIES_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count()
        };
        let before = entities();

        seed_consolidated(&db, memory(3), &[memory(1), memory(2)]);
        let mut input = FixtureExtraction::new(
            &vocabulary,
            summary,
            &[(domain.subject, domain.label), (name, label)],
        );
        input.ingested_at(nanos(SUMMARY_INGESTED));
        input.stated_value(surface, &[domain.subject, value], None, one(domain));
        input.candidate(brain_core::nodes::AssertionKind::Event, name, &[name]);
        let derivation = input.prepare(&db, memory(3), AT);
        commit(&db, &derivation, 12).unwrap();

        assert_eq!(
            entities(),
            before,
            "{summary}: the summary created an entity"
        );
        let restating = statements(&db)
            .into_iter()
            .filter(|statement| evidence(&db, statement.id).contains(&memory(3)))
            .collect::<Vec<_>>();
        assert_eq!(
            restating
                .iter()
                .map(|statement| statement.id)
                .collect::<Vec<_>>(),
            [later],
            "{summary}: the summary is evidence only for its sources' claim"
        );
    }
}

/// The admission outcome of each fact of a prepared assertion set.
fn admitted(rows: &AssertionSetRows) -> Vec<(u32, AdmissionDisposition)> {
    let StageState::Completed(admission) = rows.receipt().admit() else {
        panic!("expected a completed admission");
    };
    let mut outcomes: Vec<_> = admission
        .outcomes()
        .iter()
        .map(|row| (row.ordinal, row.disposition))
        .collect();
    outcomes.sort_unstable_by_key(|(ordinal, _)| *ordinal);
    outcomes
}

/// A summary narrating a change over time that denies the earlier value:
/// its sources affirm that value, so the denial is refused, and the earlier
/// value keeps its history as the value that held until the change. The
/// denial is refused the same whether the first window or the whole-memory
/// follow-up composed it.
#[test]
fn a_summary_never_denies_the_earlier_value_of_a_change_its_sources_affirm() {
    for (domain, window) in DOMAINS.iter().flat_map(|domain| [(domain, 0), (domain, 1)]) {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        let earlier = publish_source(&db, &vocabulary, first, 10, domain, &domain.earlier);
        let later = publish_source(&db, &vocabulary, memory(2), 11, domain, &domain.later);
        let before = statements(&db);
        seed_consolidated(&db, memory(3), &[memory(1), memory(2)]);
        let mut input = FixtureExtraction::new(
            &vocabulary,
            domain.summary,
            &[(domain.subject, domain.label)],
        );
        input.ingested_at(nanos(SUMMARY_INGESTED));
        let [old, new] = &domain.restated;
        input.stated_value(new.surface, &[domain.subject, new.value], None, one(domain));
        input.with_polarity(brain_core::nodes::Polarity::Negative);
        input.in_compose_window(window);
        input.stated_value(old.surface, &[domain.subject, old.value], None, one(domain));
        let (derivation, rows) = input.prepare_with_rows(&db, memory(3), AT);

        let denial = if window == 0 {
            2
        } else {
            window * MAX_DERIVATION_CANDIDATES as u32 + 1
        };
        let outcomes = admitted(&rows);
        assert!(
            matches!(outcomes[0], (1, AdmissionDisposition::Admitted(_))),
            "{}: {outcomes:?}",
            domain.property
        );
        let StageState::Completed(compose) = rows.receipt().compose() else {
            panic!("{}: expected a completed compose stage", domain.property);
        };
        let refused = compose
            .outcomes()
            .iter()
            .find(|row| row.ordinal == denial)
            .unwrap();
        let brain_core::nodes::assertion_derivation::ComposeDisposition::Refused(refusal) =
            &refused.outcome
        else {
            panic!("{}: {refused:?}", domain.property);
        };
        assert_eq!(
            refusal.path().to_string(),
            format!(
                "facts[{}].polarity",
                (denial - 1) % MAX_DERIVATION_CANDIDATES as u32
            ),
            "{}: the path addresses the fact in its own window's response",
            domain.property
        );
        assert_eq!(
            outcomes[1],
            (
                denial,
                AdmissionDisposition::Dropped(
                    brain_core::nodes::assertion_derivation::AdmissionReason::ComposeRejected(
                        ComposeReason::UnsourcedDenial
                    )
                )
            ),
            "{}",
            domain.property
        );
        assert_eq!(rows.assertions().len(), 1, "{}", domain.property);

        commit(&db, &derivation, 12).unwrap();
        assert_eq!(statements(&db).len(), before.len(), "{}", domain.property);
        let (earlier, later) = (row(&db, earlier), row(&db, later));
        assert_eq!(later.currency, Currency::Current, "{}", domain.property);
        assert_eq!(
            earlier.currency,
            Currency::Superseded,
            "{}",
            domain.property
        );
        assert_eq!(earlier.valid_to_unix_nanos, Some(nanos(domain.later.at)));
    }
}

/// A value its source rules out ("36.1 C, not 37.5 C") stays denied when a
/// summary restates the denial; only history is protected, never a denial a
/// source made.
#[test]
fn a_summary_keeps_a_denial_its_source_states() {
    let domain = &DOMAINS[0];
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let source = "At 2023-03-06T09:00:00Z Sensor T-12 reads 36.1 C, not 37.5 C.";
    let mut input = FixtureExtraction::new(&vocabulary, source, &[(domain.subject, domain.label)]);
    input.stated_value(
        "reads",
        &[domain.subject, "36.1 C"],
        Some("2023-03-06T09:00:00Z"),
        one(domain),
    );
    input.with_polarity(brain_core::nodes::Polarity::Negative);
    input.stated_value(
        "reads",
        &[domain.subject, "37.5 C"],
        Some("2023-03-06T09:00:00Z"),
        one(domain),
    );
    input.publish(&db, first, 10);
    let denied = statements(&db)
        .into_iter()
        .find(|statement| statement.polarity.is_denied())
        .expect("the source denies 37.5 C");

    seed_consolidated(&db, memory(3), &[first]);
    let summary = "Sensor T-12 shows 36.1 °C and never 37.5 °C.";
    let mut input = FixtureExtraction::new(&vocabulary, summary, &[(domain.subject, domain.label)]);
    input.ingested_at(nanos(SUMMARY_INGESTED));
    input.stated_value("shows", &[domain.subject, "36.1 °C"], None, one(domain));
    input.with_polarity(brain_core::nodes::Polarity::Negative);
    input.stated_value("shows", &[domain.subject, "37.5 °C"], None, one(domain));
    let (derivation, rows) = input.prepare_with_rows(&db, memory(3), AT);

    assert!(
        admitted(&rows)
            .iter()
            .all(|(_, outcome)| matches!(outcome, AdmissionDisposition::Admitted(_))),
        "{:?}",
        admitted(&rows)
    );
    commit(&db, &derivation, 12).unwrap();
    assert_eq!(evidence(&db, denied.id), vec![first, memory(3)]);
}

/// A summary that shortens a source entity's name ("T-12" for "Sensor
/// T-12") binds the one source entity holding its words in order and
/// restates its claim instead of leaving the name unresolved.
#[test]
fn a_summary_binds_a_shortened_name_to_the_one_source_entity_holding_its_words() {
    let domain = &DOMAINS[0];
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    publish_source(&db, &vocabulary, first, 10, domain, &domain.earlier);
    let later = publish_source(&db, &vocabulary, memory(2), 11, domain, &domain.later);
    seed_consolidated(&db, memory(3), &[memory(1), memory(2)]);
    let summary = "T-12 recorded 37.5 °C and, after recalibration, displays 36.1 °C.";
    let mut input = FixtureExtraction::new(&vocabulary, summary, &[("T-12", domain.label)]);
    input.ingested_at(nanos(SUMMARY_INGESTED));
    input.stated_value("displays", &["T-12", "36.1 °C"], None, one(domain));
    let (derivation, rows) = input.prepare_with_rows(&db, memory(3), AT);
    let StageState::Completed(admission) = rows.receipt().admit() else {
        panic!("expected a completed admission");
    };
    assert!(
        admission.downgrades().is_empty(),
        "{:?}",
        admission.downgrades()
    );
    commit(&db, &derivation, 12).unwrap();
    assert_eq!(
        evidence(&db, later),
        vec![memory(2), memory(3)],
        "the summary restates its source's claim"
    );
}

/// A time stated as a fact's value, quoting `quote` of `text`, resolved to `value`.
fn time_value(text: &str, quote: &str, value: &str) -> CandidateRole {
    let span = super::liveness::citation(text, quote);
    let time = AssertionTime::new(
        Some(quote.into()),
        Some(span),
        Some(value.into()),
        TimePrecision::Minute,
        Zone::Floating,
        false,
        None,
    )
    .unwrap();
    CandidateRole::Qualifier {
        label: brain_core::nodes::STATED_TIME_VALUE.into(),
        value: CandidateSlot::Time(Box::new(
            ProposedTime::new(
                time,
                ProposedTimeUse::Standalone,
                Some(CitationRef::Text(span)),
            )
            .unwrap(),
        )),
    }
}

/// A clinic's source rules out a time ("16:30, not 17:00"), which is kept as
/// a denied statement of that time. A summary may restate that denial in any
/// written form of the same time ("17:00:00"), but a time no source denies
/// ("never 18:00") is refused as an unsourced denial.
#[test]
fn a_summary_denies_a_time_value_only_when_a_source_denies_that_time() {
    let subject = "Clinic North";
    let property = || StateProperty::new("last appointment time", PropertyValues::One).unwrap();
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let source = "Clinic North last appointment is 16:30, not 17:00.";
    let mut input = FixtureExtraction::new(&vocabulary, source, &[(subject, "thing")]);
    let held = vec![
        CandidateRole::Slot {
            slot: StructuralSlot::Subject,
            value: input.finding(subject),
        },
        time_value(source, "16:30", "T16:30"),
    ];
    input.push(
        AssertionKind::State,
        "is",
        held,
        Vec::new(),
        Some(property()),
    );
    input.with_polarity(Polarity::Negative);
    let denied = vec![
        CandidateRole::Slot {
            slot: StructuralSlot::Subject,
            value: input.finding(subject),
        },
        time_value(source, "17:00", "T17:00"),
    ];
    input.push(
        AssertionKind::State,
        "is",
        denied,
        Vec::new(),
        Some(property()),
    );
    input.publish(&db, first, 10);
    let denial = statements(&db)
        .into_iter()
        .find(|statement| statement.polarity.is_denied())
        .expect("the source denies 17:00");
    assert_eq!(
        denial.object,
        brain_core::nodes::statement::StatementObject::Value(
            brain_core::nodes::statement::StatementValue::Time(
                brain_core::StatedTime::parse("T17:00").expect("a stated time")
            )
        )
    );

    seed_consolidated(&db, memory(3), &[first]);
    let summary = "Clinic North closes at 16:30, never 17:00:00 and never 18:00.";
    let mut input = FixtureExtraction::new(&vocabulary, summary, &[(subject, "thing")]);
    input.ingested_at(nanos(SUMMARY_INGESTED));
    for (quote, value, polarity) in [
        ("16:30", "T16:30", Polarity::Positive),
        ("17:00:00", "T17:00:00", Polarity::Negative),
        ("18:00", "T18:00", Polarity::Negative),
    ] {
        input.with_polarity(polarity);
        let roles = vec![
            CandidateRole::Slot {
                slot: StructuralSlot::Subject,
                value: input.finding(subject),
            },
            time_value(summary, quote, value),
        ];
        input.push(
            AssertionKind::State,
            "closes",
            roles,
            Vec::new(),
            Some(property()),
        );
    }
    let (_derivation, rows) = input.prepare_with_rows(&db, memory(3), AT);
    let outcomes = admitted(&rows);
    assert!(
        matches!(outcomes[0], (1, AdmissionDisposition::Admitted(_))),
        "{outcomes:?}"
    );
    assert!(
        matches!(outcomes[1], (2, AdmissionDisposition::Admitted(_))),
        "the source denies this time: {outcomes:?}"
    );
    assert_eq!(
        outcomes[2],
        (
            3,
            AdmissionDisposition::Dropped(
                brain_core::nodes::assertion_derivation::AdmissionReason::ComposeRejected(
                    ComposeReason::UnsourcedDenial
                )
            )
        )
    );
}

/// The edge one event projects in a fresh space, stated with `modality` and
/// dated by `day` when one is given.
fn event_edge(
    text: &str,
    surface: &str,
    names: &[(&str, &str)],
    modality: brain_core::nodes::Modality,
    day: Option<&str>,
) -> brain_core::Relation {
    let (_dir, db, first) = fixture();
    let schema = vocabulary(&db);
    let mut input = FixtureExtraction::new(&schema, text, names).with_modality(modality);
    let values: Vec<&str> = names.iter().map(|(name, _)| *name).collect();
    input.candidate_with_timestamp(AssertionKind::Event, surface, &values, day);
    input.publish(&db, first, 10);
    let mut edges = relations(&db);
    assert!(!edges.is_empty(), "{text}: the event projects an edge");
    edges.swap_remove(0)
}

/// A scheduled or intended event dated to a day comes to pass on that day:
/// its edge holds from the day and is walkable from then on, in a meeting,
/// logistics and clinical record alike.
#[test]
fn a_dated_scheduled_event_becomes_walkable_at_its_time() {
    use brain_core::nodes::Modality;
    const DAY: &str = "2026-12-21";
    let start = nanos(DAY);
    for (text, surface, names, modality) in [
        (
            "On 2026-12-21 Team Standup moves Room 4.",
            "moves",
            [("Team Standup", "thing"), ("Room 4", "place")],
            Modality::Scheduled,
        ),
        (
            "On 2026-12-21 Shipment 88 departs Rotterdam.",
            "departs",
            [("Shipment 88", "thing"), ("Rotterdam", "place")],
            Modality::Scheduled,
        ),
        (
            "On 2026-12-21 Ravi Kumar starts Metformin.",
            "starts",
            [("Ravi Kumar", "individual"), ("Metformin", "thing")],
            Modality::Intended,
        ),
    ] {
        let edge = event_edge(text, surface, &names, modality, Some(DAY));
        assert_eq!(edge.valid_from_unix_nanos, Some(start), "{text}");
        assert_eq!(edge.valid_to_unix_nanos, None, "{text}");
        let walkable = |at| {
            brain_core::Relation::is_walkable_at(
                edge.polarity,
                edge.modality,
                edge.valid_from_unix_nanos,
                at,
            )
        };
        assert!(!walkable(start - 1), "{text}: not before its day");
        assert!(walkable(start), "{text}: from its day");
    }
}

/// An event that happened, and a plan with no date, hold no window: the one
/// is dated only by when it happened, the other has not come to pass.
#[test]
fn an_actual_or_undated_event_holds_no_window() {
    use brain_core::nodes::Modality;
    let names = [("Shipment 88", "thing"), ("Rotterdam", "place")];
    let happened = event_edge(
        "On 2026-12-21 Shipment 88 departs Rotterdam.",
        "departs",
        &names,
        Modality::Actual,
        Some("2026-12-21"),
    );
    assert_eq!(happened.valid_from_unix_nanos, None);
    let undated = event_edge(
        "Shipment 88 departs Rotterdam.",
        "departs",
        &names,
        Modality::Scheduled,
        None,
    );
    assert_eq!(undated.valid_from_unix_nanos, None);
}

/// An event's statement keeps the time its source states for it, typed: a
/// dated time also places it on the timeline, and a clock time stated with no
/// date keeps no day, in an incident log, a shipping record and a clinic
/// diary alike.
#[test]
fn an_event_keeps_the_time_its_source_states_and_is_dated_only_by_a_date() {
    use brain_core::nodes::Modality;
    for (text, surface, names, stated, event_at) in [
        (
            "At T10:05 Payments API returned errors.",
            "returned",
            [("Payments API", "thing"), ("errors", "thing")],
            "T10:05",
            None,
        ),
        (
            "On 2026-12-21 Shipment 88 departs Rotterdam.",
            "departs",
            [("Shipment 88", "thing"), ("Rotterdam", "place")],
            "2026-12-21",
            Some(nanos("2026-12-21")),
        ),
        (
            "On 2026-03-03 Ravi Kumar started Metformin.",
            "started",
            [("Ravi Kumar", "individual"), ("Metformin", "thing")],
            "2026-03-03",
            Some(nanos("2026-03-03")),
        ),
    ] {
        let (_dir, db, first) = fixture();
        let schema = vocabulary(&db);
        let mut input =
            FixtureExtraction::new(&schema, text, &names).with_modality(Modality::Actual);
        let values: Vec<&str> = names.iter().map(|(name, _)| *name).collect();
        input.candidate_with_timestamp(AssertionKind::Event, surface, &values, Some(stated));
        input.publish(&db, first, 10);
        let events: Vec<Statement> = statements(&db)
            .into_iter()
            .filter(|statement| statement.kind == StatementKind::Event)
            .collect();
        assert_eq!(events.len(), 1, "{text}");
        assert_eq!(
            events[0].event_time,
            brain_core::StatedTime::parse(stated),
            "{text}"
        );
        assert_eq!(events[0].event_at_unix_nanos, event_at, "{text}");
    }
}

/// Content a subject tells of itself commits as its own claim, while the
/// telling fact keeps its event; content told of someone else files no claim.
/// Clinical intake, a personal note and an ops handover alike.
#[test]
fn a_self_report_commits_its_claim_and_anothers_account_files_none() {
    use brain_core::nodes::assertion_derivation::{CandidateCitation, CandidateRef, CandidateSlot};
    use brain_core::nodes::{Modality, StructuralSlot};
    for (text, teller, verb, content, told, sense, value) in [
        (
            "Ravi Kumar reports chest pain since Tuesday.",
            "Ravi Kumar",
            "reports",
            "chest pain since Tuesday",
            "Ravi Kumar",
            "pain",
            "chest pain",
        ),
        (
            "Ana Lima says Ana Lima moved to Quito.",
            "Ana Lima",
            "says",
            "Ana Lima moved to Quito",
            "Ana Lima",
            "moved",
            "Quito",
        ),
        (
            "Priya Nair says Omar Haddad fixed the leak.",
            "Priya Nair",
            "says",
            "Omar Haddad fixed the leak",
            "Omar Haddad",
            "fixed",
            "the leak",
        ),
    ] {
        let names = [(teller, "individual"), (told, "individual")];
        let (_dir, db, first) = fixture();
        let schema = vocabulary(&db);
        let mut input =
            FixtureExtraction::new(&schema, text, &names[..1 + usize::from(teller != told)])
                .with_modality(Modality::Actual);
        let report = vec![
            input.slot_role(StructuralSlot::Subject, teller),
            CandidateRole::Content {
                value: CandidateSlot::Assertion {
                    target: CandidateRef::Local(2),
                    citation: CandidateCitation::Quote(CitationRef::Text(citation(text, content))),
                },
                question: None,
            },
        ];
        input.push(AssertionKind::Event, verb, report, Vec::new(), None);
        let told_roles = vec![
            input.slot_role(StructuralSlot::Subject, told),
            input.slot_role(StructuralSlot::Object, value),
        ];
        input.push(AssertionKind::Event, sense, told_roles, Vec::new(), None);
        input.publish(&db, first, 10);
        let claims: Vec<String> = statements(&db)
            .iter()
            .filter_map(|statement| match &statement.object {
                StatementObject::Value(StatementValue::Text(text)) => Some(text.clone()),
                StatementObject::Entity(_) => Some("entity".to_owned()),
                _ => None,
            })
            .collect();
        let self_report = teller == told;
        assert_eq!(
            claims
                .iter()
                .any(|claim| claim == value || claim == "entity"),
            self_report,
            "{text}: {claims:?}"
        );
    }
}

#[test]
fn self_reported_nested_claims_with_entity_roles_publish_without_standalone_edges() {
    use brain_core::nodes::assertion_derivation::{CandidateCitation, CandidateRef, CandidateSlot};
    use brain_core::nodes::StructuralSlot;

    let teller = "Unit Alpha";
    for (target, slot) in [
        ("Unit Beta", StructuralSlot::Object),
        ("Unit Gamma", StructuralSlot::Destination),
        ("Unit Delta", StructuralSlot::Recipient),
        ("Unit Epsilon", StructuralSlot::Participant),
        ("Unit Zeta", StructuralSlot::Object),
    ] {
        let content = format!("{teller} linked {target}");
        let text = format!("{teller} reports {content}.");
        let (_dir, db, memory) = fixture();
        let schema = vocabulary(&db);
        let mut input =
            FixtureExtraction::new(&schema, &text, &[(teller, "individual"), (target, "thing")]);
        let report = vec![
            input.slot_role(StructuralSlot::Subject, teller),
            CandidateRole::Content {
                value: CandidateSlot::Assertion {
                    target: CandidateRef::Local(2),
                    citation: CandidateCitation::Quote(CitationRef::Text(citation(
                        &text, &content,
                    ))),
                },
                question: None,
            },
        ];
        let linked = vec![
            input.slot_role(StructuralSlot::Subject, teller),
            input.slot_role(slot, target),
        ];
        input.push(AssertionKind::Event, "reports", report, Vec::new(), None);
        input.push(AssertionKind::Event, "linked", linked, Vec::new(), None);

        let (published, rows) = input.publish(&db, memory, 10);
        assert!(rows.assertions().iter().any(|row| row.nested()));
        assert!(published.relations().is_empty(), "{slot:?}");
        let [claim] = statements(&db)
            .try_into()
            .unwrap_or_else(|rows: Vec<Statement>| {
                panic!("expected one claim, got {}", rows.len())
            });
        assert!(
            matches!(claim.object, StatementObject::Entity(_)),
            "{slot:?}"
        );
    }
}

/// A told fact that cites no time of its own is dated by the time its telling
/// cites: a symptom, a move and a payment told "on 2023-03-06".
#[test]
fn a_self_report_without_its_own_time_is_dated_by_its_telling() {
    use brain_core::nodes::assertion_derivation::{CandidateCitation, CandidateRef, CandidateSlot};
    use brain_core::nodes::{Modality, StructuralSlot};
    for (text, teller, verb, content, sense, value) in [
        (
            "On 2023-03-06 Ravi Kumar reports chest pain.",
            "Ravi Kumar",
            "reports",
            "chest pain",
            "pain",
            "chest pain",
        ),
        (
            "On 2023-03-06 Ana Lima says Ana Lima moved to Quito.",
            "Ana Lima",
            "says",
            "Ana Lima moved to Quito",
            "moved",
            "Quito",
        ),
        (
            "On 2023-03-06 Omar Haddad confirms Omar Haddad paid the rent.",
            "Omar Haddad",
            "confirms",
            "Omar Haddad paid the rent",
            "paid",
            "the rent",
        ),
    ] {
        let names = [(teller, "individual")];
        let (_dir, db, first) = fixture();
        let schema = vocabulary(&db);
        let mut input =
            FixtureExtraction::new(&schema, text, &names).with_modality(Modality::Actual);
        let span = citation(text, "2023-03-06");
        let when = AssertionTime::new(
            Some("2023-03-06".into()),
            Some(span),
            Some("2023-03-06".into()),
            TimePrecision::Day,
            Zone::Offset(brain_core::time::ZoneOffset::UTC),
            false,
            None,
        )
        .unwrap();
        let report = vec![
            input.slot_role(StructuralSlot::Subject, teller),
            CandidateRole::Content {
                value: CandidateSlot::Assertion {
                    target: CandidateRef::Local(2),
                    citation: CandidateCitation::Quote(CitationRef::Text(citation(text, content))),
                },
                question: None,
            },
        ];
        let dated = vec![CandidateRole::Slot {
            slot: StructuralSlot::Time,
            value: CandidateSlot::Time(Box::new(
                ProposedTime::new(
                    when,
                    ProposedTimeUse::Standalone,
                    Some(CitationRef::Text(span)),
                )
                .unwrap(),
            )),
        }];
        input.push(AssertionKind::Event, verb, report, dated, None);
        let told = vec![
            input.slot_role(StructuralSlot::Subject, teller),
            input.slot_role(StructuralSlot::Object, value),
        ];
        input.push(AssertionKind::Event, sense, told, Vec::new(), None);
        input.publish(&db, first, 10);
        let [claim] = statements(&db)
            .try_into()
            .unwrap_or_else(|rows: Vec<Statement>| panic!("{text}: one claim, got {}", rows.len()));
        assert_eq!(
            claim.event_at_unix_nanos,
            Some(nanos("2023-03-06")),
            "{text}"
        );
    }
}
