//! A published assertion set links its memory to the memories it updates
//! (`Supersedes`) and continues (`ContinuedBy`), and the related groups list
//! each related memory once with every anchor it shares.

use super::liveness::{vocabulary, FixtureExtraction};
use super::*;
use crate::space_related::{related_page, RelatedGroup};
use crate::tables::edge::{range_bounds, EdgeKey, EDGES_TABLE};
use brain_core::nodes::{AssertionKind, PropertyValues, StateProperty};
use brain_core::{EdgeKind, EdgeKindRef, NodeRef};

/// The memories `from` links to with a derived `kind` edge.
fn linked(db: &crate::MetadataDb, from: MemoryId, kind: EdgeKind) -> Vec<MemoryId> {
    let read = db.read_txn().unwrap();
    let edges = read.open_table(EDGES_TABLE).unwrap();
    let anchor = NodeRef::Memory(from);
    let (low, high) = range_bounds(anchor, Some(EdgeKindRef::Builtin(kind)));
    edges
        .range(low.as_slice()..=high.as_slice())
        .unwrap()
        .filter_map(|entry| {
            let (key, _) = entry.unwrap();
            let key = EdgeKey::decode(key.value()).unwrap();
            match (key.from == anchor, key.to) {
                (true, NodeRef::Memory(to)) => Some(to),
                _ => None,
            }
        })
        .collect()
}

/// Each related memory of `owner` in `group` with the anchors it shares.
fn related(
    db: &crate::MetadataDb,
    owner: MemoryId,
    group: RelatedGroup,
) -> (u64, bool, Vec<(MemoryId, usize)>) {
    let read = db.read_txn().unwrap();
    let page = related_page(&read, scope(), owner, group, 100, None, |_| {
        Ok::<_, std::convert::Infallible>(true)
    })
    .unwrap();
    let items = page
        .items
        .iter()
        .map(|item| (item.memory, item.via.len()))
        .collect();
    (page.count, page.count_exact, items)
}

fn publish(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    memory_id: MemoryId,
    lsn: u64,
    build: impl FnOnce(&mut FixtureExtraction<'_>),
    text: &str,
    names: &[(&str, &str)],
) {
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let mut input = FixtureExtraction::new(vocabulary, text, names);
    build(&mut input);
    input.publish(db, memory_id, lsn);
}

/// One subject's earlier and later value of one single-valued property.
struct Update {
    label: &'static str,
    subject: &'static str,
    property: &'static str,
    earlier: (&'static str, &'static str, &'static str, &'static str),
    later: (&'static str, &'static str, &'static str, &'static str),
}

/// `(text, surface, value, timestamp)` pairs in three unrelated domains.
const UPDATES: [Update; 3] = [
    Update {
        label: "thing",
        subject: "Sensor T-12",
        property: "temperature reading",
        earlier: (
            "At 2023-03-01T14:02:00Z Sensor T-12 read 37.5 C.",
            "read",
            "37.5 C",
            "2023-03-01T14:02:00Z",
        ),
        later: (
            "At 2023-03-06T09:00:00Z Sensor T-12 now shows 36.1 C.",
            "shows",
            "36.1 C",
            "2023-03-06T09:00:00Z",
        ),
    },
    Update {
        label: "organization",
        subject: "Acme Corp",
        property: "annual price",
        earlier: (
            "On 2023-03-03T00:00:00Z Acme Corp renewed at $48,000 per year.",
            "renewed",
            "$48,000 per year",
            "2023-03-03T00:00:00Z",
        ),
        later: (
            "On 2023-04-10T00:00:00Z Acme Corp cut the price to $45,000 per year.",
            "cut",
            "$45,000 per year",
            "2023-04-10T00:00:00Z",
        ),
    },
    Update {
        label: "person",
        subject: "Ravi Kumar",
        property: "blood pressure",
        earlier: (
            "At 2023-02-01T08:00:00Z Ravi Kumar measured 150/95.",
            "measured",
            "150/95",
            "2023-02-01T08:00:00Z",
        ),
        later: (
            "At 2023-02-15T08:00:00Z Ravi Kumar dropped to 130/85.",
            "dropped",
            "130/85",
            "2023-02-15T08:00:00Z",
        ),
    },
];

fn publish_update(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    memory_id: MemoryId,
    lsn: u64,
    update: &Update,
    (text, surface, value, at): (&str, &str, &str, &str),
) {
    let property = StateProperty::new(update.property, PropertyValues::One).unwrap();
    publish(
        db,
        vocabulary,
        memory_id,
        lsn,
        |input| input.stated_value(surface, &[update.subject, value], Some(at), property),
        text,
        &[(update.subject, update.label)],
    );
}

#[test]
fn an_update_links_the_newer_memory_as_superseding_the_older_in_each_domain() {
    for update in &UPDATES {
        // In arrival order, and with the earlier value arriving second.
        for earlier_first in [true, false] {
            let (_dir, db, first) = fixture();
            let vocabulary = vocabulary(&db);
            let (older, newer) = if earlier_first {
                publish_update(&db, &vocabulary, first, 10, update, update.earlier);
                publish_update(&db, &vocabulary, memory(2), 11, update, update.later);
                (first, memory(2))
            } else {
                publish_update(&db, &vocabulary, first, 10, update, update.later);
                publish_update(&db, &vocabulary, memory(2), 11, update, update.earlier);
                (memory(2), first)
            };
            let case = format!("{} earlier_first={earlier_first}", update.property);
            assert_eq!(linked(&db, newer, EdgeKind::Supersedes), [older], "{case}");
            assert!(
                linked(&db, older, EdgeKind::Supersedes).is_empty(),
                "{case}"
            );
            assert_eq!(
                related(&db, newer, RelatedGroup::Supersedes),
                (1, true, vec![(older, 0)]),
                "{case}"
            );
            assert_eq!(
                related(&db, older, RelatedGroup::SupersededBy),
                (1, true, vec![(newer, 0)]),
                "{case}"
            );
            // The update also continues the subject's thread in time order.
            assert_eq!(linked(&db, older, EdgeKind::ContinuedBy), [newer], "{case}");
            assert!(
                linked(&db, newer, EdgeKind::ContinuedBy).is_empty(),
                "{case}"
            );
        }
    }
}

/// A value scheduled to take over a property at a later start supersedes the
/// earlier memory's value from that start: the newer memory `Supersedes` the
/// older at once, while the earlier value stays current until the start its
/// successor names, in a meeting, a contract and a prescription alike.
#[test]
fn a_scheduled_change_links_the_newer_memory_as_superseding_the_older_in_each_domain() {
    use brain_core::nodes::Modality;
    use brain_core::truth::Currency;
    const START: &str = "2026-12-21T00:00:00Z";
    let start = 1_797_811_200_000_000_000;
    for (subject, label, name, earlier, later) in [
        (
            "Team Standup",
            "thing",
            "start time",
            (
                "At 2023-11-01T09:00:00Z Team Standup starts 09:30.",
                "starts",
                "09:30",
                "2023-11-01T09:00:00Z",
            ),
            (
                "From 2026-12-21T00:00:00Z Team Standup starts 10:00.",
                "starts",
                "10:00",
                START,
            ),
        ),
        (
            "Acme Corp",
            "organization",
            "annual price",
            (
                "On 2023-11-01T09:00:00Z Acme Corp pays $48,000 per year.",
                "pays",
                "$48,000 per year",
                "2023-11-01T09:00:00Z",
            ),
            (
                "From 2026-12-21T00:00:00Z Acme Corp pays $45,000 per year.",
                "pays",
                "$45,000 per year",
                START,
            ),
        ),
        (
            "Ravi Kumar",
            "person",
            "metformin dose",
            (
                "At 2023-11-01T09:00:00Z Ravi Kumar takes 500 mg.",
                "takes",
                "500 mg",
                "2023-11-01T09:00:00Z",
            ),
            (
                "From 2026-12-21T00:00:00Z Ravi Kumar takes 1000 mg.",
                "takes",
                "1000 mg",
                START,
            ),
        ),
    ] {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        let property = || StateProperty::new(name, PropertyValues::One).unwrap();
        let mut ids = Vec::new();
        for (memory_id, lsn, (text, surface, value, at), modality) in [
            (first, 10, earlier, Modality::Actual),
            (memory(2), 11, later, Modality::Scheduled),
        ] {
            if memory_id != memory(1) {
                seed_memory(&db, memory_id, Some(SUBJECT));
            }
            let mut input = FixtureExtraction::new(&vocabulary, text, &[(subject, label)])
                .with_modality(modality);
            input.stated_value(surface, &[subject, value], Some(at), property());
            let (applied, _) = input.publish(&db, memory_id, lsn);
            ids.push(applied.into_documents()[0].id);
        }
        let read = db.read_txn().unwrap();
        let row = |id| crate::statement::statement_get(&read, id).unwrap().unwrap();
        let (old_row, new_row) = (row(ids[0]), row(ids[1]));
        assert_eq!(old_row.predicate, new_row.predicate, "{name}: one cell");
        assert_eq!(
            old_row.currency,
            Currency::Current,
            "{name}: in force until the start"
        );
        assert_eq!(old_row.superseded_by, None, "{name}");
        assert_eq!(old_row.valid_to_unix_nanos, Some(start), "{name}");
        assert_eq!(new_row.currency, Currency::Current, "{name}");
        assert_eq!(new_row.valid_from_unix_nanos, Some(start), "{name}");
        assert_eq!(
            linked(&db, memory(2), EdgeKind::Supersedes),
            [first],
            "{name}"
        );
        assert!(
            linked(&db, first, EdgeKind::Supersedes).is_empty(),
            "{name}"
        );
        assert_eq!(
            related(&db, first, RelatedGroup::SupersededBy),
            (1, true, vec![(memory(2), 0)]),
            "{name}"
        );
    }
}

/// Two updates of one value written after the original, where the earlier
/// update commits last (its composition was redone against the cell the
/// original committed): each value holds from when its memory was written, so
/// the later update stays current whatever order they commit in, the earlier
/// update is recorded already superseded by it, and every link runs from the
/// newer memory to the older one.
#[test]
fn an_earlier_update_committed_after_a_later_one_never_displaces_it() {
    use brain_core::truth::Currency;
    let (t1, t2, t3) = (
        1_699_000_000_000_000_000,
        1_699_000_100_000_000_000,
        1_699_000_200_000_000_000,
    );
    for (subject, label, name, values) in [
        (
            "Acme Corp",
            "organization",
            "annual price",
            ["$48,000 per year", "$46,000 per year", "$45,000 per year"],
        ),
        (
            "Unit 4B",
            "thing",
            "monthly rent",
            ["$2,100", "$2,250", "$2,300"],
        ),
        (
            "Ravi Kumar",
            "person",
            "blood pressure",
            ["150/95", "140/90", "130/85"],
        ),
    ] {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        let property = || StateProperty::new(name, PropertyValues::One).unwrap();
        // Commit order: original, the later update, then the earlier update.
        let mut ids = std::collections::HashMap::new();
        for (memory_id, lsn, value, ingested) in [
            (first, 10, values[0], t1),
            (memory(3), 11, values[2], t3),
            (memory(2), 12, values[1], t2),
        ] {
            if memory_id != memory(1) {
                seed_memory(&db, memory_id, Some(SUBJECT));
            }
            let text = format!("{subject} is at {value}.");
            let mut input = FixtureExtraction::new(&vocabulary, &text, &[(subject, label)]);
            input.ingested_at(ingested);
            input.stated_value("is", &[subject, value], None, property());
            let (applied, _) = input.publish(&db, memory_id, lsn);
            ids.insert(memory_id, applied.into_documents()[0].id);
        }
        let read = db.read_txn().unwrap();
        let row = |memory| {
            crate::statement::statement_get(&read, ids[&memory])
                .unwrap()
                .unwrap()
        };
        let (original, earlier, later) = (row(first), row(memory(2)), row(memory(3)));
        assert_eq!(later.currency, Currency::Current, "{name}");
        assert_eq!(later.valid_from_unix_nanos, Some(t3), "{name}");
        assert_eq!(original.currency, Currency::Superseded, "{name}");
        assert_eq!(original.superseded_by, Some(later.id), "{name}");
        assert_eq!(original.valid_to_unix_nanos, Some(t3), "{name}");
        assert_eq!(earlier.currency, Currency::Superseded, "{name}");
        assert_eq!(earlier.superseded_by, Some(later.id), "{name}");
        assert_eq!(earlier.valid_from_unix_nanos, Some(t2), "{name}");
        let mut newer = linked(&db, memory(3), EdgeKind::Supersedes);
        newer.sort_unstable();
        assert_eq!(newer, [first, memory(2)], "{name}");
        assert!(
            linked(&db, memory(2), EdgeKind::Supersedes).is_empty(),
            "{name}"
        );
    }
}

#[test]
fn forgetting_the_newer_memory_removes_its_supersession_link() {
    let update = &UPDATES[0];
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    publish_update(&db, &vocabulary, first, 10, update, update.earlier);
    publish_update(&db, &vocabulary, memory(2), 11, update, update.later);
    let txn = db.write_txn().unwrap();
    {
        let writer = crate::tables::edge::ScopedEdgeWriter::new(&txn, scope(), identity()).unwrap();
        crate::space_link::unlink_derived_memory_edges(&txn, &writer, &[memory(2)]).unwrap();
    }
    txn.commit().unwrap();
    assert!(linked(&db, memory(2), EdgeKind::Supersedes).is_empty());
    assert_eq!(
        related(&db, first, RelatedGroup::SupersededBy),
        (0, true, vec![])
    );
}

/// Three dated occurrences of one predicate for one subject, and one for an
/// unrelated subject, per domain: `(label, subject, surface, [(text, object,
/// timestamp)], (unrelated text, subject, object))`.
type Incidents = (
    &'static str,
    &'static str,
    &'static str,
    [(&'static str, &'static str, &'static str); 3],
    (&'static str, &'static str, &'static str),
);

const INCIDENTS: [Incidents; 3] = [
    (
        "thing",
        "payments-api",
        "returned",
        [
            (
                "At 2023-05-01T10:05:00Z payments-api returned 502 errors.",
                "502 errors",
                "2023-05-01T10:05:00Z",
            ),
            (
                "At 2023-05-03T08:00:00Z payments-api returned 504 errors.",
                "504 errors",
                "2023-05-03T08:00:00Z",
            ),
            (
                "At 2023-05-09T12:30:00Z payments-api returned 500 errors.",
                "500 errors",
                "2023-05-09T12:30:00Z",
            ),
        ],
        (
            "At 2023-05-02T09:00:00Z search-api returned 502 errors.",
            "search-api",
            "502 errors",
        ),
    ),
    (
        "person",
        "Ravi Kumar",
        "reported",
        [
            (
                "At 2023-02-01T08:00:00Z Ravi Kumar reported chest pain.",
                "chest pain",
                "2023-02-01T08:00:00Z",
            ),
            (
                "At 2023-02-08T08:00:00Z Ravi Kumar reported dizziness.",
                "dizziness",
                "2023-02-08T08:00:00Z",
            ),
            (
                "At 2023-02-20T08:00:00Z Ravi Kumar reported no symptoms.",
                "no symptoms",
                "2023-02-20T08:00:00Z",
            ),
        ],
        (
            "At 2023-02-05T08:00:00Z Lena Ortiz reported chest pain.",
            "Lena Ortiz",
            "chest pain",
        ),
    ),
    (
        "place",
        "Warehouse B",
        "flooded",
        [
            (
                "On 2023-07-01T00:00:00Z Warehouse B flooded in the east aisle.",
                "the east aisle",
                "2023-07-01T00:00:00Z",
            ),
            (
                "On 2023-07-15T00:00:00Z Warehouse B flooded in the loading bay.",
                "the loading bay",
                "2023-07-15T00:00:00Z",
            ),
            (
                "On 2023-08-02T00:00:00Z Warehouse B flooded in the cold room.",
                "the cold room",
                "2023-08-02T00:00:00Z",
            ),
        ],
        (
            "On 2023-07-10T00:00:00Z Depot C flooded in the east aisle.",
            "Depot C",
            "the east aisle",
        ),
    ),
];

#[test]
fn occurrences_of_one_subject_follow_each_other_in_time_order_in_each_domain() {
    for (label, subject, surface, occurrences, (unrelated, other, other_object)) in INCIDENTS {
        let (_dir, db, _) = fixture();
        let vocabulary = vocabulary(&db);
        // Arrival order differs from time order: the latest arrives first.
        let arrivals = [(2, 1), (0, 2), (1, 3)];
        for (index, slot) in arrivals {
            let (text, object, at) = occurrences[index];
            publish(
                &db,
                &vocabulary,
                memory(slot),
                10 + slot,
                |input| {
                    input.candidate_with_timestamp(
                        AssertionKind::Event,
                        surface,
                        &[subject, object],
                        Some(at),
                    )
                },
                text,
                &[(subject, label)],
            );
        }
        publish(
            &db,
            &vocabulary,
            memory(4),
            14,
            |input| {
                input.candidate_with_timestamp(
                    AssertionKind::Event,
                    surface,
                    &[other, other_object],
                    None,
                )
            },
            unrelated,
            &[(other, label)],
        );
        // Time order is occurrence 0 (memory 2), 1 (memory 3), 2 (memory 1).
        let (first, second, third) = (memory(2), memory(3), memory(1));
        assert!(
            linked(&db, first, EdgeKind::ContinuedBy).contains(&second),
            "{subject}"
        );
        assert!(
            linked(&db, second, EdgeKind::ContinuedBy).contains(&third),
            "{subject}"
        );
        for (from, to) in [(second, first), (third, second), (third, first)] {
            assert!(
                !linked(&db, from, EdgeKind::ContinuedBy).contains(&to),
                "{subject}: no edge against time order"
            );
        }
        for slot in 1..=3 {
            assert!(
                !linked(&db, memory(slot), EdgeKind::ContinuedBy).contains(&memory(4)),
                "{subject}: another subject's occurrence is no continuation"
            );
        }
        assert!(
            linked(&db, memory(4), EdgeKind::ContinuedBy).is_empty(),
            "{subject}"
        );
    }
}

/// One subject's dated events in different words, per domain: `(label,
/// subject, [(text, surface, object, timestamp); 2])`. No two events share a
/// predicate or an object, so only the subject's timeline joins them.
type Timeline = (
    &'static str,
    &'static str,
    [(&'static str, &'static str, &'static str, &'static str); 2],
);

const TIMELINES: [Timeline; 3] = [
    (
        "person",
        "Priya",
        [
            (
                "At 2023-05-01T10:20:00Z Priya rolled back to v3.8.1.",
                "rolled back",
                "v3.8.1",
                "2023-05-01T10:20:00Z",
            ),
            (
                "At 2023-05-03T09:00:00Z Priya fixed the connection-pool leak.",
                "fixed",
                "the connection-pool leak",
                "2023-05-03T09:00:00Z",
            ),
        ],
    ),
    (
        "person",
        "Ravi Kumar",
        [
            (
                "At 2023-02-01T08:00:00Z Ravi Kumar started amlodipine.",
                "started",
                "amlodipine",
                "2023-02-01T08:00:00Z",
            ),
            (
                "At 2023-02-15T08:00:00Z Ravi Kumar skipped two doses.",
                "skipped",
                "two doses",
                "2023-02-15T08:00:00Z",
            ),
        ],
    ),
    (
        "thing",
        "container MSCU-7",
        [
            (
                "On 2023-07-01T00:00:00Z container MSCU-7 left Singapore.",
                "left",
                "Singapore",
                "2023-07-01T00:00:00Z",
            ),
            (
                "On 2023-07-20T00:00:00Z container MSCU-7 cleared customs.",
                "cleared",
                "customs",
                "2023-07-20T00:00:00Z",
            ),
        ],
    ),
];

#[test]
fn events_of_one_subject_in_different_words_continue_its_thread_in_each_domain() {
    for (label, subject, events) in TIMELINES {
        let (_dir, db, _) = fixture();
        let vocabulary = vocabulary(&db);
        // The later event arrives first.
        for (slot, (text, surface, object, at)) in [(1, events[1]), (2, events[0])] {
            publish(
                &db,
                &vocabulary,
                memory(slot),
                10 + slot,
                |input| {
                    input.candidate_with_timestamp(
                        AssertionKind::Event,
                        surface,
                        &[subject, object],
                        Some(at),
                    )
                },
                text,
                &[(subject, label)],
            );
        }
        let (earlier, later) = (memory(2), memory(1));
        assert_eq!(
            linked(&db, earlier, EdgeKind::ContinuedBy),
            [later],
            "{subject}"
        );
        assert!(
            linked(&db, later, EdgeKind::ContinuedBy).is_empty(),
            "{subject}"
        );
    }
}

/// The stored edge `from` → `to` of `kind`.
fn edge_data(
    db: &crate::MetadataDb,
    from: MemoryId,
    kind: EdgeKind,
    to: MemoryId,
) -> Option<crate::tables::edge::EdgeData> {
    let key = EdgeKey {
        from: NodeRef::Memory(from),
        kind: EdgeKindRef::Builtin(kind),
        to: NodeRef::Memory(to),
        disambiguator: crate::tables::edge::zero_disambiguator(),
    };
    let read = db.read_txn().unwrap();
    let edges = read.open_table(EDGES_TABLE).unwrap();
    let data = edges
        .get(key.encode().as_slice())
        .unwrap()
        .map(|row| row.value());
    data
}

#[test]
fn a_thread_link_and_a_timeline_link_of_one_pair_keep_both_meanings() {
    use crate::tables::edge::{derived_by, origin, zero_disambiguator, EdgeData};
    for (label, subject, events) in TIMELINES {
        let (_dir, db, _) = fixture();
        let vocabulary = vocabulary(&db);
        let (earlier, later) = (memory(2), memory(1));
        let (text, surface, object, at) = events[1];
        publish(
            &db,
            &vocabulary,
            later,
            11,
            |input| {
                input.candidate_with_timestamp(
                    AssertionKind::Event,
                    surface,
                    &[subject, object],
                    Some(at),
                )
            },
            text,
            &[(subject, label)],
        );
        seed_memory(&db, earlier, Some(SUBJECT));
        // The succession stage already placed the pair on the timeline.
        let timeline = EdgeData::new(0.6, origin::AUTO_DERIVED, derived_by::TEMPORAL_LINKS, AT);
        let txn = db.write_txn().unwrap();
        crate::tables::edge::ScopedEdgeWriter::new(&txn, scope(), identity())
            .unwrap()
            .link(
                NodeRef::Memory(earlier),
                EdgeKindRef::Builtin(EdgeKind::FollowedBy),
                NodeRef::Memory(later),
                zero_disambiguator(),
                &timeline,
            )
            .unwrap();
        txn.commit().unwrap();
        let (text, surface, object, at) = events[0];
        publish(
            &db,
            &vocabulary,
            earlier,
            12,
            |input| {
                input.candidate_with_timestamp(
                    AssertionKind::Event,
                    surface,
                    &[subject, object],
                    Some(at),
                )
            },
            text,
            &[(subject, label)],
        );
        let thread = edge_data(&db, earlier, EdgeKind::ContinuedBy, later)
            .unwrap_or_else(|| panic!("{subject}: the thread link is written"));
        assert_eq!(thread.origin, origin::AUTO_DERIVED, "{subject}");
        assert_eq!(thread.derived_by, derived_by::ASSERTION_LINKS, "{subject}");
        assert_eq!(
            edge_data(&db, earlier, EdgeKind::FollowedBy, later),
            Some(timeline),
            "{subject}: the timeline link stays the succession stage's"
        );
    }
}

/// Two memories relating the same two entities in different words, per
/// domain: `(labels, names, [(text, surface)])`.
/// `((subject label, object label), (subject, object), [(text, surface); 2])`.
type SharedPair = (
    (&'static str, &'static str),
    (&'static str, &'static str),
    [(&'static str, &'static str); 2],
);

const SHARED_PAIRS: [SharedPair; 3] = [
    (
        ("person", "organization"),
        ("Neria Chen", "Acme Corp"),
        [
            ("Neria Chen signed with Acme Corp.", "signed"),
            ("Neria Chen negotiated with Acme Corp.", "negotiated"),
        ],
    ),
    (
        ("person", "thing"),
        ("Priya", "payments-api"),
        [
            ("Priya rolled back payments-api.", "rolled back"),
            ("Priya patched payments-api.", "patched"),
        ],
    ),
    (
        ("person", "person"),
        ("Ravi Kumar", "Dr. Osei"),
        [
            ("Ravi Kumar visited Dr. Osei.", "visited"),
            ("Ravi Kumar called Dr. Osei.", "called"),
        ],
    ),
];

#[test]
fn memories_relating_the_same_two_entities_are_listed_once_in_each_related_group() {
    for ((from_label, to_label), (from, to), memories) in SHARED_PAIRS {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        for (slot, (text, surface)) in (1..).zip(memories) {
            publish(
                &db,
                &vocabulary,
                memory(slot),
                10 + slot,
                |input| input.candidate(AssertionKind::Event, surface, &[from, to]),
                text,
                &[(from, from_label), (to, to_label)],
            );
        }
        let second = memory(2);
        for (owner, peer) in [(first, second), (second, first)] {
            assert_eq!(
                related(&db, owner, RelatedGroup::SharedEntity),
                (1, true, vec![(peer, 2)]),
                "{from}: one row naming both shared entities"
            );
            assert_eq!(
                related(&db, owner, RelatedGroup::SharedRelation),
                (1, true, vec![(peer, 1)]),
                "{from}: relations in different words between the same pair"
            );
        }
    }
}
