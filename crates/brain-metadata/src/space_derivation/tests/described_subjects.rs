//! A memory names the holder of a property by a description ("the patient",
//! "this tenant", "the contract") as often as by a proper name. The composer
//! names the one individual a definite description picks out, and admission
//! binds that name to the entity the space already knows, so a later value of
//! a single-valued property supersedes the earlier one however each memory
//! referred to its subject. A property whose value is a time projects that
//! time, so a new schedule supersedes the old one. A description creates an
//! entity only with a kind; one without ("the renewal", "the deploy", "a
//! discount") stays cited words.

use super::liveness::{citation, vocabulary, FixtureExtraction};
use super::*;
use crate::statement::statement_get;
use brain_core::nodes::assertion_derivation::{
    CandidateCitation, CandidateEntity, CandidateRole, CandidateSlot, CitationRef, ProposedTime,
    ProposedTimeUse,
};
use brain_core::nodes::statement::{StatementObject, StatementValue};
use brain_core::nodes::{
    AssertionKind, AssertionTime, PropertyValues, StateProperty, StructuralSlot, Zone,
};
use brain_core::time::{TimePrecision, ZoneOffset};
use brain_core::truth::Currency;

/// How one memory refers to the holder of the property.
#[derive(Clone, Copy)]
enum Holder {
    /// A detector finding on the holder's name, with its referent label.
    Detected(&'static str, &'static str),
    /// A quoted description the composer names, with the referent label of
    /// its kind.
    Described {
        quote: &'static str,
        name: &'static str,
        kind: &'static str,
    },
}

/// One memory stating one value of the property.
struct Stated {
    text: &'static str,
    surface: &'static str,
    holder: Holder,
    value: &'static str,
    /// The cited timestamp dating the value.
    at: &'static str,
}

struct Domain {
    property: &'static str,
    earlier: Stated,
    later: Stated,
}

/// An earlier memory names the holder or describes it; the later memory only
/// describes it.
const DESCRIBED: [Domain; 3] = [
    Domain {
        property: "blood pressure",
        earlier: Stated {
            text: "At 2023-02-01T08:00:00Z Patient blood pressure measured 150/95.",
            surface: "measured",
            holder: Holder::Detected("Patient", "person"),
            value: "150/95",
            at: "2023-02-01T08:00:00Z",
        },
        later: Stated {
            text: "At 2023-02-15T08:00:00Z the patient's pressure dropped to 130/85.",
            surface: "dropped",
            holder: Holder::Described {
                quote: "the patient",
                name: "patient",
                kind: "person",
            },
            value: "130/85",
            at: "2023-02-15T08:00:00Z",
        },
    },
    Domain {
        property: "notice period",
        earlier: Stated {
            text: "On 2023-05-01T00:00:00Z the tenant must give 60 days notice.",
            surface: "give",
            holder: Holder::Described {
                quote: "the tenant",
                name: "tenant",
                kind: "person",
            },
            value: "60 days",
            at: "2023-05-01T00:00:00Z",
        },
        later: Stated {
            text: "On 2023-06-01T00:00:00Z the landlord let this tenant give 30 days notice.",
            surface: "give",
            holder: Holder::Described {
                quote: "this tenant",
                name: "Tenant",
                kind: "person",
            },
            value: "30 days",
            at: "2023-06-01T00:00:00Z",
        },
    },
    Domain {
        property: "annual price",
        earlier: Stated {
            text: "On 2023-03-03T00:00:00Z the contract was signed at $48,000 per year.",
            surface: "signed",
            holder: Holder::Described {
                quote: "the contract",
                name: "contract",
                kind: "thing",
            },
            value: "$48,000 per year",
            at: "2023-03-03T00:00:00Z",
        },
        later: Stated {
            text: "On 2023-04-10T00:00:00Z Acme cut the contract to $45,000 per year.",
            surface: "cut",
            holder: Holder::Described {
                quote: "the contract",
                name: "contract",
                kind: "thing",
            },
            value: "$45,000 per year",
            at: "2023-04-10T00:00:00Z",
        },
    },
];

/// The referent label whose key is `kind`; `""` names none.
fn referent_label(
    vocabulary: &ActiveVocabulary,
    kind: &str,
) -> Option<brain_core::nodes::assertion_derivation::DetectionLabelId> {
    vocabulary
        .detection_labels()
        .groups()
        .iter()
        .flat_map(|group| &group.labels)
        .find(|label| label.key.rsplit(':').next() == Some(kind))
        .map(|label| label.id)
}

fn property(name: &str) -> StateProperty {
    StateProperty::new(name, PropertyValues::One).unwrap()
}

fn quoted(text: &str, quote: &str) -> CandidateSlot {
    CandidateSlot::Literal {
        text: quote.into(),
        citation: CandidateCitation::Quote(CitationRef::Text(citation(text, quote))),
    }
}

fn time(
    text: &str,
    quote: &str,
    value: &str,
    precision: TimePrecision,
    zone: Zone,
) -> CandidateRole {
    let span = citation(text, quote);
    let time = AssertionTime::new(
        Some(quote.into()),
        Some(span),
        Some(value.into()),
        precision,
        zone,
        false,
        None,
    )
    .unwrap();
    CandidateRole::Slot {
        slot: StructuralSlot::Time,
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

fn subject(vocabulary: &ActiveVocabulary, text: &str, holder: Holder) -> CandidateRole {
    let value = match holder {
        // The fixture turns a quote spelling a finding into that finding's entity.
        Holder::Detected(name, _) => quoted(text, name),
        Holder::Described { quote, name, kind } => {
            let mut entity = CandidateEntity::named(citation(text, quote), name, None).unwrap();
            if let brain_core::nodes::assertion_derivation::CandidateEntityRef::Named(mention) =
                &mut entity.reference
            {
                mention.label = referent_label(vocabulary, kind);
            }
            CandidateSlot::Entity(entity)
        }
    };
    CandidateRole::Slot {
        slot: StructuralSlot::Subject,
        value,
    }
}

/// Publishes `stated` from `memory_id` at `lsn` and returns its property
/// statement's stored id.
fn publish(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    memory_id: MemoryId,
    lsn: u64,
    property_name: &str,
    stated: &Stated,
) -> StatementId {
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let detected: Vec<(&str, &str)> = match stated.holder {
        Holder::Detected(name, label) => vec![(name, label)],
        Holder::Described { .. } => Vec::new(),
    };
    let mut input = FixtureExtraction::new(vocabulary, stated.text, &detected);
    match stated.holder {
        Holder::Detected(name, _) => input.stated_value(
            stated.surface,
            &[name, stated.value],
            Some(stated.at),
            property(property_name),
        ),
        Holder::Described { .. } => input.push(
            AssertionKind::State,
            stated.surface,
            vec![
                subject(vocabulary, stated.text, stated.holder),
                CandidateRole::Slot {
                    slot: StructuralSlot::Object,
                    value: quoted(stated.text, stated.value),
                },
            ],
            vec![time(
                stated.text,
                stated.at,
                stated.at,
                TimePrecision::Second,
                Zone::Offset(ZoneOffset::UTC),
            )],
            Some(property(property_name)),
        ),
    }
    let (applied, _) = input.publish(db, memory_id, lsn);
    let documents = applied.into_documents();
    let [document] = documents.as_slice() else {
        panic!("one property statement per stated value: {documents:?}");
    };
    document.id
}

fn statement(db: &crate::MetadataDb, id: StatementId) -> Statement {
    statement_get(&db.read_txn().unwrap(), id).unwrap().unwrap()
}

#[test]
fn a_later_value_stated_of_a_described_holder_supersedes_the_earlier_value_in_each_domain() {
    for domain in &DESCRIBED {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        let old = publish(
            &db,
            &vocabulary,
            first,
            10,
            domain.property,
            &domain.earlier,
        );
        let new = publish(
            &db,
            &vocabulary,
            memory(2),
            11,
            domain.property,
            &domain.later,
        );

        let (old_row, new_row) = (statement(&db, old), statement(&db, new));
        assert!(
            matches!(old_row.subject, SubjectRef::Entity(_)),
            "{}: the description is an entity subject",
            domain.property
        );
        assert_eq!(
            old_row.subject, new_row.subject,
            "{}: one holder however each memory referred to it",
            domain.property
        );
        assert_eq!(old_row.predicate, new_row.predicate);
        assert_eq!(
            old_row.currency,
            Currency::Superseded,
            "{}",
            domain.property
        );
        assert_eq!(old_row.superseded_by, Some(new));
        assert_eq!(new_row.currency, Currency::Current);
        assert_eq!(new_row.supersedes, Some(old));
    }
}

/// One schedule change: the holder's name, the earlier and later memories and
/// their clock times.
struct Schedule {
    property: &'static str,
    earlier: (&'static str, &'static str, &'static str, &'static str),
    later: (&'static str, &'static str, &'static str, &'static str),
}

const SCHEDULES: [Schedule; 3] = [
    Schedule {
        property: "start time",
        earlier: (
            "Our team standup is at 9:30.",
            "Our team standup",
            "9:30",
            "T09:30",
        ),
        later: (
            "Starting today the team standup is at 10:00.",
            "the team standup",
            "10:00",
            "T10:00",
        ),
    },
    Schedule {
        property: "run time",
        earlier: (
            "The nightly backup runs at 02:00.",
            "The nightly backup",
            "02:00",
            "T02:00",
        ),
        later: (
            "From now on the nightly backup runs at 03:30.",
            "the nightly backup",
            "03:30",
            "T03:30",
        ),
    },
    Schedule {
        property: "dose time",
        earlier: (
            "The evening dose is given at 20:00.",
            "The evening dose",
            "20:00",
            "T20:00",
        ),
        later: (
            "The evening dose is now given at 21:15.",
            "The evening dose",
            "21:15",
            "T21:15",
        ),
    },
];

/// The name every schedule memory gives its holder: the description without
/// its determiner.
fn holder_name(quote: &str) -> &str {
    quote.split_once(' ').map_or(quote, |(_, rest)| rest)
}

fn publish_schedule(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    memory_id: MemoryId,
    lsn: u64,
    ingested_at: u64,
    property_name: &str,
    (text, quote, clock, value): (&'static str, &'static str, &'static str, &'static str),
) -> (StatementId, StatementObject) {
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let mut input = FixtureExtraction::new(vocabulary, text, &[]);
    input.ingested_at(ingested_at);
    let surface = text
        .split_whitespace()
        .find(|word| ["is", "runs"].contains(word))
        .unwrap();
    input.push(
        AssertionKind::State,
        surface,
        vec![subject(
            vocabulary,
            text,
            Holder::Described {
                quote,
                name: holder_name(quote),
                kind: "thing",
            },
        )],
        vec![time(
            text,
            clock,
            value,
            TimePrecision::Minute,
            Zone::Floating,
        )],
        Some(property(property_name)),
    );
    let (applied, _) = input.publish(db, memory_id, lsn);
    let documents = applied.into_documents();
    let [document] = documents.as_slice() else {
        panic!("a time-valued property projects one statement: {documents:?}");
    };
    (document.id, statement(db, document.id).object)
}

#[test]
fn a_property_whose_value_is_a_time_projects_it_and_a_later_time_supersedes_it() {
    const HOUR: u64 = 3_600_000_000_000;
    for schedule in &SCHEDULES {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        let (old, old_value) = publish_schedule(
            &db,
            &vocabulary,
            first,
            10,
            100 * HOUR,
            schedule.property,
            schedule.earlier,
        );
        let (new, new_value) = publish_schedule(
            &db,
            &vocabulary,
            memory(2),
            11,
            200 * HOUR,
            schedule.property,
            schedule.later,
        );
        let time = |value: &str| {
            StatementObject::Value(StatementValue::Time(
                brain_core::StatedTime::parse(value).expect("a stated time"),
            ))
        };
        assert_eq!(old_value, time(schedule.earlier.3), "{}", schedule.property);
        assert_eq!(new_value, time(schedule.later.3), "{}", schedule.property);

        let (old_row, new_row) = (statement(&db, old), statement(&db, new));
        assert_eq!(old_row.subject, new_row.subject, "{}", schedule.property);
        assert_eq!(
            old_row.currency,
            Currency::Superseded,
            "{}",
            schedule.property
        );
        assert_eq!(old_row.superseded_by, Some(new));
        assert_eq!(old_row.valid_from_unix_nanos, Some(100 * HOUR));
        assert_eq!(old_row.valid_to_unix_nanos, Some(200 * HOUR));
        assert_eq!(new_row.currency, Currency::Current);
    }
}

/// A description the composer named with no kind: contract, deployment log,
/// retail note.
const UNTYPED: [(&str, &str, &str, &str, &str); 3] = [
    (
        "On 2023-04-10T00:00:00Z the renewal dropped to $45,000 per year.",
        "the renewal",
        "renewal",
        "$45,000 per year",
        "dropped",
    ),
    (
        "On 2023-04-11T10:05:00Z the deploy took 14 minutes.",
        "the deploy",
        "deploy",
        "14 minutes",
        "took",
    ),
    (
        "On 2023-04-12T00:00:00Z a discount of 10% applied.",
        "a discount",
        "discount",
        "10%",
        "applied",
    ),
];

#[test]
fn a_description_without_a_kind_stays_cited_words_and_creates_no_entity_in_each_domain() {
    for (text, quote, name, value, verb) in UNTYPED {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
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
        let mut input = FixtureExtraction::new(&vocabulary, text, &[]);
        let at = &text[3..23];
        input.push(
            AssertionKind::State,
            verb,
            vec![
                subject(
                    &vocabulary,
                    text,
                    Holder::Described {
                        quote,
                        name,
                        kind: "",
                    },
                ),
                CandidateRole::Slot {
                    slot: StructuralSlot::Object,
                    value: quoted(text, value),
                },
            ],
            vec![time(
                text,
                at,
                at,
                TimePrecision::Second,
                Zone::Offset(ZoneOffset::UTC),
            )],
            Some(property("amount")),
        );
        let (applied, _) = input.publish(&db, first, 10);
        let documents = applied.into_documents();
        let stored = super::own_account::statements(&db);
        assert!(
            !documents.is_empty()
                && documents
                    .iter()
                    .all(|document| stored.iter().any(|statement| {
                        statement.id == document.id
                            && matches!(statement.subject, SubjectRef::Literal(_))
                    })),
            "{text}: a holder kept as cited words files only statements about its words"
        );
        assert_eq!(entities(), before, "{text}: no entity for {name}");
    }
}
