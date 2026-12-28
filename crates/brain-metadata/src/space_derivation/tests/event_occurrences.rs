//! An occurrence is one record however often it is told: a telling of the
//! same sense by the same agent joins an earlier one told in its discourse
//! window, or one stating an overlapping day or finer time; stated times that
//! do not overlap keep tellings apart; and only single actual happenings are
//! counted, a repeating one being open-ended evidence. Fixtures span clinical
//! notes, deploy logs, legal correspondence and chat, in English, Spanish and
//! Japanese.

use super::liveness::{citation, vocabulary, FixtureExtraction};
use super::*;
use crate::space_occurrence::{
    event_postings, forget_event_source, EventLookup, EventPostingStart, EventProjection,
};
use crate::tables::memory::space_timeline_key;
use crate::tables::set_members::{
    member_claims, occurrence_counts, OccurrenceCounts, SetEntry, SetKey, SetMember,
    SET_MEMBERS_TABLE, SET_MEMBER_CLAIMS_TABLE,
};
use brain_core::nodes::assertion_derivation::{
    CandidateCitation, CandidateRef, CandidateRole, CandidateSlot, CitationRef, ProposedTime,
    ProposedTimeUse,
};
use brain_core::nodes::{
    AssertionKind, AssertionTime, EventId, EventRole, Modality, StructuralSlot, Zone,
};
use brain_core::time::{TimePrecision, ZoneOffset};
use brain_core::{MemoryKind, PredicateId, TrustTier};

const MINUTE: u64 = 60_000_000_000;

/// Seeds memory `slot` as a turn of `session` ingested `minutes` after `AT`.
fn turn(db: &crate::MetadataDb, slot: u64, session: u64, minutes: u64) -> MemoryId {
    let id = memory(slot);
    let ingested_at = AT + minutes * MINUTE;
    let txn = db.write_txn().unwrap();
    {
        let row = MemoryMetadata::new_active(
            id,
            NAMESPACE,
            identity().space(),
            SessionId(session),
            id.slot(),
            id.version(),
            Some(crate::tables::memory::MemorySubject::new(SUBJECT).unwrap()),
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            ingested_at,
        );
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(&id.to_be_bytes(), row)
            .unwrap();
        let key = space_timeline_key(
            scope().namespace_id,
            scope().space_id_bytes,
            ingested_at,
            session,
            id.to_be_bytes(),
        );
        crate::tables::memory::set_timeline_posting(&txn, &key, true).unwrap();
    }
    crate::tables::memory::memory_scope_index_put(
        &txn,
        scope().namespace_id,
        scope().space_id_bytes,
        id.to_be_bytes(),
    )
    .unwrap();
    crate::extraction_queue_enqueue(&txn, id, AT).unwrap();
    txn.commit().unwrap();
    id
}

/// Seeds memory `first` and, `apart` turns later in the same session, memory
/// `later`, with filler turns between them that fill the later one's
/// discourse window.
fn turns_apart(db: &crate::MetadataDb, first: u64, later: u64) -> (MemoryId, MemoryId) {
    let earlier = turn(db, first, 4, first);
    for filler in first + 1..later {
        turn(db, filler, 4, filler);
    }
    (earlier, turn(db, later, 4, later))
}

/// One telling: `surface` with `subject` (and `object` when given), with
/// `time` at `precision` when given: stated from the text's words when they
/// spell it, else inferred by the composer with no cited words.
struct Telling<'a> {
    surface: &'a str,
    subject: &'a str,
    object: Option<&'a str>,
    time: Option<(&'a str, TimePrecision)>,
}

const fn told<'a>(surface: &'a str, subject: &'a str, object: Option<&'a str>) -> Telling<'a> {
    Telling {
        surface,
        subject,
        object,
        time: None,
    }
}

const fn dated<'a>(
    surface: &'a str,
    subject: &'a str,
    object: Option<&'a str>,
    time: &'a str,
    precision: TimePrecision,
) -> Telling<'a> {
    Telling {
        surface,
        subject,
        object,
        time: Some((time, precision)),
    }
}

fn push(input: &mut FixtureExtraction<'_>, text: &str, telling: &Telling<'_>) {
    let mut roles = vec![input.slot_role(StructuralSlot::Subject, telling.subject)];
    roles.extend(
        telling
            .object
            .map(|object| input.slot_role(StructuralSlot::Object, object)),
    );
    let circumstances = telling
        .time
        .map(|(value, precision)| {
            let span = text.contains(value).then(|| citation(text, value));
            let time = AssertionTime::new(
                span.map(|_| value.into()),
                span,
                Some(value.into()),
                precision,
                Zone::Offset(ZoneOffset::UTC),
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
                        span.map(CitationRef::Text),
                    )
                    .unwrap(),
                )),
            }
        })
        .into_iter()
        .collect();
    input.push(
        AssertionKind::Event,
        telling.surface,
        roles,
        circumstances,
        None,
    );
}

/// Publishes `text` with its `tellings` as memory `id`, every candidate
/// qualified by `qualify`.
fn publish_with(
    db: &crate::MetadataDb,
    id: MemoryId,
    lsn: u64,
    text: &str,
    names: &[(&str, &str)],
    tellings: &[Telling<'_>],
    qualify: impl FnOnce(FixtureExtraction<'_>) -> FixtureExtraction<'_>,
) {
    let vocabulary = vocabulary(db);
    let mut input = qualify(FixtureExtraction::new(&vocabulary, text, names));
    for telling in tellings {
        push(&mut input, text, telling);
    }
    input.publish(db, id, lsn);
}

fn publish(
    db: &crate::MetadataDb,
    id: MemoryId,
    lsn: u64,
    text: &str,
    names: &[(&str, &str)],
    tellings: &[Telling<'_>],
) {
    publish_with(db, id, lsn, text, names, tellings, |input| input);
}

/// The event witnesses memory `id` posted: occurrence, sense and actors.
fn witnesses(db: &crate::MetadataDb, id: MemoryId) -> Vec<(EventId, PredicateId, Vec<EntityId>)> {
    let read = db.read_txn().unwrap();
    let page = event_postings(
        &read,
        &EventLookup::Source(id),
        EventProjection::Event,
        None,
        EventPostingStart::First,
        64,
    )
    .unwrap();
    page.postings
        .iter()
        .map(|posting| {
            let actors = posting
                .participants()
                .iter()
                .filter(|(_, role)| *role == EventRole::Actor)
                .map(|(entity, _)| *entity)
                .collect();
            (posting.event_id(), posting.predicate(), actors)
        })
        .collect()
}

/// A fact's time is the time its words state, else its memory's day, and the
/// stored time says which of the two it is.
#[test]
fn a_fact_stating_no_time_is_dated_by_its_memorys_day_and_a_stated_time_keeps_its_own_in_each_domain(
) {
    use crate::space_assertion::SpaceAssertionTable;
    use crate::tables::memory_payload::TextReader;
    use brain_core::nodes::TimeBasis;

    // A clinical note and a deploy log, each told untimed and dated.
    for (subject, verb, object, stated) in [
        ("Mara Lind", "starts", "warfarin", None),
        (
            "Mara Lind",
            "starts",
            "warfarin",
            Some(("on 2034-03-02", "2034-03-02")),
        ),
        ("Kestrel", "deploys", "build-7", None),
        (
            "Kestrel",
            "deploys",
            "build-7",
            Some(("on 2034-05-11", "2034-05-11")),
        ),
    ] {
        let (_dir, db, _) = fixture();
        let memory = turn(&db, 2, 4, 1);
        let text = match stated {
            Some((quote, _)) => format!("{subject} {verb} {object} {quote}."),
            None => format!("{subject} {verb} {object}."),
        };
        let vocab = vocabulary(&db);
        let mut input =
            FixtureExtraction::new(&vocab, &text, &[(subject, "person"), (object, "thing")]);
        input.ingested_at(AT + MINUTE);
        let span = stated.map(|(quote, _)| citation(&text, quote));
        let proposed = AssertionTime::new(
            stated.map(|(quote, _)| quote.into()),
            span,
            stated.map(|(_, value)| value.into()),
            if stated.is_some() {
                TimePrecision::Day
            } else {
                TimePrecision::Unknown
            },
            Zone::Offset(ZoneOffset::UTC),
            false,
            None,
        )
        .unwrap();
        let roles = vec![
            input.slot_role(StructuralSlot::Subject, subject),
            input.slot_role(StructuralSlot::Object, object),
        ];
        let time = CandidateRole::Slot {
            slot: StructuralSlot::Time,
            value: CandidateSlot::Time(Box::new(
                ProposedTime::new(
                    proposed,
                    ProposedTimeUse::Standalone,
                    span.map(CitationRef::Text),
                )
                .unwrap(),
            )),
        };
        input.push(AssertionKind::Event, verb, roles, vec![time], None);
        input.publish(&db, memory, 10);

        let read = db.read_txn().unwrap();
        let keys = keys();
        let texts = TextReader::open(&read, Some(&keys), scope()).unwrap();
        let assertions = SpaceAssertionTable::for_generation(identity(), NAMESPACE, &keys);
        let memories = read.open_table(MEMORIES_TABLE).unwrap();
        let source = memories.get(memory.to_be_bytes()).unwrap().unwrap().value();
        let body = texts.get_string_of_row(&source).unwrap().unwrap();
        let page = event_postings(
            &read,
            &EventLookup::Source(memory),
            EventProjection::Event,
            None,
            EventPostingStart::First,
            2,
        )
        .unwrap();
        let [posting] = page.postings.as_slice() else {
            panic!("{text}: one event: {:?}", page.postings);
        };
        let packed = posting.assertion_time().unwrap();
        let id = packed.assertion_id(memory).unwrap();
        let (assertion, _, _) = assertions
            .read_for_occurrence(&read, &source, id, &body)
            .unwrap()
            .unwrap();
        let time = assertion.time().expect("every stored fact has a time");
        match stated {
            Some((quote, value)) => {
                assert_eq!(time.basis(), TimeBasis::Stated, "{text}");
                assert_eq!(time.value(), Some(value), "{text}");
                assert_eq!(time.text(), Some(quote), "{text}");
            }
            None => {
                assert_eq!(time.basis(), TimeBasis::MemoryTime, "{text}");
                assert!(time.value().is_some(), "{text}: dated by its memory");
                assert_eq!(time.precision(), TimePrecision::Day, "{text}");
                assert_eq!(time.text(), None, "{text}: no words of its own");
            }
        }
    }
}

#[test]
fn event_publication_preserves_the_supported_time_interval() {
    use crate::space_assertion::SpaceAssertionTable;
    use crate::space_occurrence::event_time_postings;
    use crate::statement::statement_get;
    use crate::tables::memory_payload::TextReader;
    use brain_core::nodes::{AssertionTimeBound, EventInterval};
    use brain_core::time::{CivilDateTime, TimePoint};
    use AssertionTimeBound::{Known, Uncertain, Unresolved};
    use TimePrecision::{Day, Month, UnknownWithinRange};

    let date = |month, day| {
        TimePoint::Instant(
            CivilDateTime::new(2034, month, day, 0, 0, 0, 0)
                .unwrap()
                .utc_nanos(),
        )
    };
    let cases = [
        (
            "seventh cycle",
            Some("2034-11-07"),
            Day,
            (Known(date(11, 7)), Known(date(11, 8))),
            1,
            "inspects",
            Modality::Actual,
        ),
        (
            "the copper phase",
            Some("2034-10"),
            Month,
            (Known(date(10, 1)), Known(date(11, 1))),
            2,
            "balances",
            Modality::Actual,
        ),
        (
            "from cobalt through rust",
            Some("2034-07/2034-09"),
            UnknownWithinRange,
            (Known(date(7, 1)), Known(date(10, 1))),
            5,
            "calibrates",
            Modality::Actual,
        ),
        (
            "near the silver marker",
            Some("2034-05-11?"),
            Day,
            (Uncertain(date(5, 11)), Uncertain(date(5, 12))),
            3,
            "archives",
            Modality::Actual,
        ),
        (
            "14:20 UTC",
            Some("T14:20Z"),
            TimePrecision::Minute,
            (Unresolved, Unresolved),
            4,
            "scans",
            Modality::Actual,
        ),
        (
            "after the amber signal",
            None,
            TimePrecision::Unknown,
            (Unresolved, Unresolved),
            2,
            "resets",
            Modality::Actual,
        ),
        (
            "reserved yellow phase",
            Some("2034-03"),
            Month,
            (Known(date(3, 1)), Known(date(4, 1))),
            1,
            "allocates",
            Modality::Possible,
        ),
    ];
    for (case, (quote, value, precision, (start, end), fanout, verb, modality)) in
        cases.into_iter().enumerate()
    {
        let (dir, db, _) = fixture();
        let canonical = format!("Révok-{case}");
        let mut sources = Vec::new();
        for ordinal in 1..=fanout {
            let memory = turn(&db, ordinal + 1, 4, ordinal);
            let subject = if ordinal == 1 {
                canonical.clone()
            } else {
                canonical.to_uppercase()
            };
            let object = format!("TJ-{case}-{ordinal}");
            let padding = "·".repeat(ordinal as usize);
            let text = format!("{padding} {subject} {verb} {object}: {quote}.");
            let vocab = vocabulary(&db);
            let mut input =
                FixtureExtraction::new(&vocab, &text, &[(&subject, "person"), (&object, "thing")])
                    .with_modality(modality);
            if ordinal > 1 {
                input = input.with_resolved_subject(&canonical);
            }
            let span = citation(&text, quote);
            let proposed = AssertionTime::new(
                Some(quote.into()),
                Some(span),
                value.map(Into::into),
                precision,
                Zone::Offset(ZoneOffset::UTC),
                false,
                None,
            )
            .unwrap();
            let roles = vec![
                input.slot_role(StructuralSlot::Subject, &subject),
                input.slot_role(StructuralSlot::Object, &object),
            ];
            let time = CandidateRole::Slot {
                slot: StructuralSlot::Time,
                value: CandidateSlot::Time(Box::new(
                    ProposedTime::new(
                        proposed,
                        ProposedTimeUse::Standalone,
                        Some(CitationRef::Text(span)),
                    )
                    .unwrap(),
                )),
            };
            input.push(AssertionKind::Event, verb, roles, vec![time], None);
            input.publish(&db, memory, 10 + ordinal);
            sources.push((memory, text));
        }
        drop(db);
        let db = crate::MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let read = db.read_txn().unwrap();
        let keys = keys();
        let texts = TextReader::open(&read, Some(&keys), scope()).unwrap();
        let assertions = SpaceAssertionTable::for_generation(identity(), NAMESPACE, &keys);
        let memories = read.open_table(MEMORIES_TABLE).unwrap();
        let mut actors = HashSet::new();
        for (memory, text) in &sources {
            let source = memories.get(memory.to_be_bytes()).unwrap().unwrap().value();
            let body = texts.get_string_of_row(&source).unwrap().unwrap();
            assert_eq!(&body, text);
            let page = event_postings(
                &read,
                &EventLookup::Source(*memory),
                EventProjection::Event,
                None,
                EventPostingStart::First,
                fanout as usize + 1,
            )
            .unwrap();
            assert_eq!(
                page.postings.len(),
                usize::from(modality.is_asserted()),
                "{quote}"
            );
            for posting in page.postings {
                let packed = posting.assertion_time().unwrap();
                let projected = packed.event_time().unwrap().unwrap();
                let claim = statement_get(&read, posting.fact_id()).unwrap().unwrap();
                assert_eq!(
                    claim
                        .event_time
                        .as_ref()
                        .map(brain_core::StatedTime::as_str),
                    value,
                    "{quote}"
                );
                assert_eq!(posting.witness().memory(), *memory);
                assert_eq!(projected.bounds.start(), start, "{quote}");
                assert_eq!(projected.bounds.end(), end, "{quote}");
                assert_eq!(projected.precision, precision, "{quote}");
                let id = packed.assertion_id(*memory).unwrap();
                let (assertion, source_time, _) = assertions
                    .read_for_occurrence(&read, &source, id, &body)
                    .unwrap()
                    .unwrap();
                let stated = assertion.time().unwrap();
                assert_eq!(source_time, packed);
                assert_eq!(stated.text(), Some(quote));
                assert_eq!(stated.span(), projected.span);
                assert_eq!(projected.span.unwrap().slice(&body).unwrap(), quote);
                assert_eq!(assertion.modality(), modality);
                if start == Unresolved {
                    assert_eq!(claim.event_at_unix_nanos, None);
                }
                actors.extend(
                    posting
                        .participants()
                        .iter()
                        .filter_map(|&(id, role)| (role == EventRole::Actor).then_some(id)),
                );
            }
        }
        assert_eq!(actors.len(), usize::from(modality.is_asserted()), "{quote}");
        let nanos = |month| match date(month, 1) {
            TimePoint::Instant(value) => u64::try_from(value).unwrap(),
            TimePoint::Civil(_) => unreachable!(),
        };
        let window = EventInterval::new(nanos(1), nanos(12)).unwrap();
        let range = event_time_postings(
            &read,
            EventProjection::Event,
            window,
            None,
            fanout as usize + 1,
        )
        .unwrap();
        let expected = if modality.is_asserted() && matches!((start, end), (Known(_), Known(_))) {
            fanout as usize
        } else {
            0
        };
        assert!(range.complete, "{quote}");
        assert_eq!(range.postings.len(), expected, "{quote}");
    }
}

/// The holder and sense of the first witness memory `id` posted.
fn holder_and_sense(db: &crate::MetadataDb, id: MemoryId) -> (EntityId, PredicateId) {
    let (_, sense, actors) = witnesses(db, id)
        .into_iter()
        .next()
        .expect("the memory posts an event witness");
    (actors[0], sense)
}

fn counts(db: &crate::MetadataDb, holder: EntityId, sense: PredicateId) -> OccurrenceCounts {
    let read = db.read_txn().unwrap();
    let sets = read.open_table(SET_MEMBERS_TABLE).unwrap();
    occurrence_counts(&sets, scope(), holder, SetKey::Occurrences(sense)).unwrap()
}

fn occurrences(db: &crate::MetadataDb, holder: EntityId, sense: PredicateId) -> u32 {
    counts(db, holder, sense).occurrences
}

#[test]
fn a_restated_admission_in_one_note_is_one_occurrence() {
    let (_dir, db, first) = fixture();
    let text =
        "Ana Ruiz was admitted on 2023-03-03 to St Mary. Ana Ruiz was admitted with pneumonia.";
    publish(
        &db,
        first,
        9,
        text,
        &[("Ana Ruiz", "person")],
        &[
            dated(
                "admitted",
                "Ana Ruiz",
                Some("St Mary"),
                "2023-03-03",
                TimePrecision::Day,
            ),
            told("admitted", "Ana Ruiz", Some("pneumonia")),
        ],
    );
    let told = witnesses(&db, first);
    assert_eq!(told.len(), 2, "{told:?}");
    assert_eq!(told[0].0, told[1].0, "both tellings name one occurrence");
    let (holder, sense) = holder_and_sense(&db, first);
    assert_eq!(occurrences(&db, holder, sense), 1);
}

#[test]
fn deploys_failing_at_different_stated_times_are_two_occurrences() {
    let (_dir, db, first) = fixture();
    let text = "payments-api failed at 2023-05-01T14:10:00Z with a timeout. payments-api failed at 2023-05-01T15:30:00Z with a 502.";
    publish(
        &db,
        first,
        9,
        text,
        &[("payments-api", "thing")],
        &[
            dated(
                "failed",
                "payments-api",
                Some("a timeout"),
                "2023-05-01T14:10:00Z",
                TimePrecision::Minute,
            ),
            dated(
                "failed",
                "payments-api",
                Some("a 502"),
                "2023-05-01T15:30:00Z",
                TimePrecision::Minute,
            ),
        ],
    );
    let (holder, sense) = holder_and_sense(&db, first);
    assert_eq!(occurrences(&db, holder, sense), 2);
}

#[test]
fn notices_sent_in_separate_discourse_windows_without_a_shared_date_are_two_occurrences() {
    let (_dir, db, _) = fixture();
    let text = "Acme Corp sent a notice to Vega Ltd.";
    let names = [("Acme Corp", "thing"), ("Vega Ltd", "thing")];
    let (_, later) = turns_apart(&db, 2, 12);
    for id in [memory(2), later] {
        let slot = id.slot();
        publish(
            &db,
            id,
            10 + slot,
            text,
            &names,
            &[told("sent", "Acme Corp", Some("a notice"))],
        );
    }
    let (holder, sense) = holder_and_sense(&db, memory(2));
    let counted = counts(&db, holder, sense);
    assert_eq!(counted.occurrences, 2);
    assert_eq!(
        counted.possibly_restated, 1,
        "the later notice is marked as possibly restated"
    );
}

#[test]
fn an_admission_dated_the_same_day_in_two_notes_is_one_occurrence() {
    let (_dir, db, _) = fixture();
    let names = [("Ana Ruiz", "person")];
    turns_apart(&db, 2, 12);
    for (slot, text) in [
        (2, "Ana Ruiz was admitted on 2023-03-03 to St Mary."),
        (
            12,
            "Discharge summary: Ana Ruiz was admitted on 2023-03-03 with pneumonia.",
        ),
    ] {
        let id = memory(slot);
        let object = if slot == 2 { "St Mary" } else { "pneumonia" };
        publish(
            &db,
            id,
            10 + slot,
            text,
            &names,
            &[dated(
                "admitted",
                "Ana Ruiz",
                Some(object),
                "2023-03-03",
                TimePrecision::Day,
            )],
        );
    }
    let (holder, sense) = holder_and_sense(&db, memory(2));
    assert_eq!(
        witnesses(&db, memory(2))[0].0,
        witnesses(&db, memory(12))[0].0
    );
    assert_eq!(counts(&db, holder, sense).occurrences, 1);
    assert_eq!(counts(&db, holder, sense).possibly_restated, 0);
}

#[test]
fn a_listener_restating_the_win_without_a_date_joins_the_dated_win() {
    let (_dir, db, _) = fixture();
    let names = [("Zu Park", "person")];
    let first = turn(&db, 2, 4, 1);
    publish(
        &db,
        first,
        12,
        "Zu Park won the chess final on 2023-06-04.",
        &names,
        &[dated(
            "won",
            "Zu Park",
            Some("the chess final"),
            "2023-06-04",
            TimePrecision::Day,
        )],
    );
    let second = turn(&db, 3, 4, 2);
    publish(
        &db,
        second,
        13,
        "Congratulations, Zu Park won the chess final!",
        &names,
        &[told("won", "Zu Park", Some("the chess final"))],
    );
    let (holder, sense) = holder_and_sense(&db, first);
    assert_eq!(witnesses(&db, first)[0].0, witnesses(&db, second)[0].0);
    assert_eq!(occurrences(&db, holder, sense), 1);
}

#[test]
fn a_daily_dose_is_open_ended_not_counted() {
    let (_dir, db, first) = fixture();
    publish_with(
        &db,
        first,
        9,
        "Ravi Kumar takes metformin every morning.",
        &[("Ravi Kumar", "person")],
        &[told("takes", "Ravi Kumar", Some("metformin"))],
        |input| input.recurring(),
    );
    let (holder, sense) = holder_and_sense(&db, first);
    let counted = counts(&db, holder, sense);
    assert_eq!(counted.occurrences, 0);
    assert_eq!(counted.open_ended, 1);
}

#[test]
fn a_planned_deploy_is_not_counted_until_it_happens() {
    let (_dir, db, _) = fixture();
    let names = [("payments-api", "thing")];
    for (slot, modality) in [(2, Modality::Intended), (3, Modality::Scheduled)] {
        let id = turn(&db, slot, 4, slot);
        publish_with(
            &db,
            id,
            10 + slot,
            "The team deploys payments-api tonight.",
            &names,
            &[told("deploys", "payments-api", Some("tonight"))],
            |input| input.with_modality(modality),
        );
    }
    let (holder, sense) = holder_and_sense(&db, memory(2));
    assert!(counts(&db, holder, sense).is_empty());
    let done = turn(&db, 4, 4, 4);
    publish(
        &db,
        done,
        14,
        "payments-api deploys at 21:00 went fine.",
        &names,
        &[told("deploys", "payments-api", Some("fine"))],
    );
    assert_eq!(occurrences(&db, holder, sense), 1);
}

#[test]
fn two_patients_admitted_the_same_day_are_two_occurrences() {
    let (_dir, db, first) = fixture();
    let text = "Ana Ruiz was admitted on 2023-03-03. Omar Haddad was admitted on 2023-03-03 too.";
    publish(
        &db,
        first,
        9,
        text,
        &[("Ana Ruiz", "person"), ("Omar Haddad", "person")],
        &[
            dated(
                "admitted",
                "Ana Ruiz",
                None,
                "2023-03-03",
                TimePrecision::Day,
            ),
            dated(
                "admitted",
                "Omar Haddad",
                None,
                "2023-03-03",
                TimePrecision::Day,
            ),
        ],
    );
    let told = witnesses(&db, first);
    assert_eq!(told.len(), 2, "{told:?}");
    assert_ne!(told[0].0, told[1].0);
    for (_, sense, actors) in told {
        assert_eq!(occurrences(&db, actors[0], sense), 1);
    }
}

#[test]
fn forgetting_the_first_report_keeps_the_restated_occurrence() {
    let (_dir, db, _) = fixture();
    let names = [("Ana Ruiz", "person")];
    let first = turn(&db, 2, 4, 1);
    publish(
        &db,
        first,
        12,
        "Ana Ruiz was admitted on 2023-03-03 to St Mary.",
        &names,
        &[dated(
            "admitted",
            "Ana Ruiz",
            Some("St Mary"),
            "2023-03-03",
            TimePrecision::Day,
        )],
    );
    let second = turn(&db, 3, 4, 2);
    publish(
        &db,
        second,
        13,
        "Update: Ana Ruiz was admitted with pneumonia.",
        &names,
        &[told("admitted", "Ana Ruiz", Some("pneumonia"))],
    );
    let (holder, sense) = holder_and_sense(&db, first);
    let event = witnesses(&db, first)[0].0;
    let claims = |db: &crate::MetadataDb| {
        let read = db.read_txn().unwrap();
        let rows = read.open_table(SET_MEMBER_CLAIMS_TABLE).unwrap();
        let entry = SetEntry::new(SetKey::Occurrences(sense), SetMember::Event(event)).unwrap();
        member_claims(&rows, scope(), holder, entry, 8)
            .unwrap()
            .len()
    };
    assert_eq!(
        claims(&db),
        2,
        "each telling's claim supports the occurrence"
    );
    let txn = db.write_txn().unwrap();
    forget_event_source(&txn, first).unwrap();
    txn.commit().unwrap();
    assert_eq!(occurrences(&db, holder, sense), 1);
    assert_eq!(claims(&db), 1);
    assert_eq!(
        witnesses(&db, second)[0].0,
        event,
        "the occurrence keeps its id"
    );
    let txn = db.write_txn().unwrap();
    forget_event_source(&txn, second).unwrap();
    txn.commit().unwrap();
    assert_eq!(occurrences(&db, holder, sense), 0);
}

#[test]
fn spanish_restated_hospital_admission_is_one_occurrence() {
    let (_dir, db, first) = fixture();
    let text = "Lucía Gómez ingresó el 2023-03-03 en el Hospital Clínico. Lucía Gómez ingresó por neumonía.";
    publish(
        &db,
        first,
        9,
        text,
        &[("Lucía Gómez", "person")],
        &[
            dated(
                "ingresó",
                "Lucía Gómez",
                Some("el Hospital Clínico"),
                "2023-03-03",
                TimePrecision::Day,
            ),
            told("ingresó", "Lucía Gómez", Some("neumonía")),
        ],
    );
    let (holder, sense) = holder_and_sense(&db, first);
    assert_eq!(occurrences(&db, holder, sense), 1);
}

#[test]
fn japanese_note_restating_a_deploy_failure_is_one_occurrence() {
    let (_dir, db, _) = fixture();
    let names = [("決済API", "thing")];
    let first = turn(&db, 2, 4, 1);
    publish(
        &db,
        first,
        12,
        "決済APIが2023-05-01T14:10:00Zにタイムアウトで失敗した。",
        &names,
        &[dated(
            "失敗した",
            "決済API",
            Some("タイムアウト"),
            "2023-05-01T14:10:00Z",
            TimePrecision::Minute,
        )],
    );
    let second = turn(&db, 3, 4, 2);
    publish(
        &db,
        second,
        13,
        "再掲：決済APIが障害で失敗した。",
        &names,
        &[told("失敗した", "決済API", Some("障害"))],
    );
    let (holder, sense) = holder_and_sense(&db, first);
    assert_eq!(witnesses(&db, first)[0].0, witnesses(&db, second)[0].0);
    assert_eq!(occurrences(&db, holder, sense), 1);
}

#[test]
fn rederiving_a_memory_keeps_its_occurrence_ids() {
    let (_dir, db, _) = fixture();
    let names = [("Zu Park", "person")];
    let text = "Zu Park won the chess final on 2023-06-04.";
    let first = turn(&db, 2, 4, 1);
    publish(
        &db,
        first,
        12,
        text,
        &names,
        &[dated(
            "won",
            "Zu Park",
            Some("the chess final"),
            "2023-06-04",
            TimePrecision::Day,
        )],
    );
    let second = turn(&db, 3, 4, 2);
    publish(
        &db,
        second,
        13,
        "So Zu Park won the chess final.",
        &names,
        &[told("won", "Zu Park", Some("the chess final"))],
    );
    let event = witnesses(&db, first)[0].0;
    let vocabulary = vocabulary(&db);
    let mut input = FixtureExtraction::new(&vocabulary, text, &names);
    push(
        &mut input,
        text,
        &dated(
            "won",
            "Zu Park",
            Some("the chess final"),
            "2023-06-04",
            TimePrecision::Day,
        ),
    );
    let txn = db.statement_write_txn().unwrap();
    crate::extraction_queue_enqueue(&txn, first, AT).unwrap();
    let (derivation, _) = input.record(&txn, first, 2, AT);
    commit_space_derivation(txn, &derivation, &keys(), Lsn(14)).unwrap();
    assert_eq!(witnesses(&db, first)[0].0, event);
    assert_eq!(witnesses(&db, second)[0].0, event);
    let (holder, sense) = holder_and_sense(&db, first);
    assert_eq!(occurrences(&db, holder, sense), 1);
}

/// Publishes `text`, a frame `frame` holding `content` (fact 2), its holder
/// `holder` when an agent holds the frame.
fn framed(
    db: &crate::MetadataDb,
    id: MemoryId,
    text: &str,
    frame: &str,
    holder: Option<&str>,
    content: &str,
) {
    let vocabulary = vocabulary(db);
    let mut names = vec![("Zu Park", "person")];
    names.extend(holder.map(|holder| (holder, "person")));
    let mut input = FixtureExtraction::new(&vocabulary, text, &names);
    let mut frame_roles: Vec<CandidateRole> = holder
        .map(|holder| input.slot_role(StructuralSlot::Subject, holder))
        .into_iter()
        .collect();
    frame_roles.push(CandidateRole::Content {
        value: CandidateSlot::Assertion {
            target: CandidateRef::Local(2),
            citation: CandidateCitation::Quote(CitationRef::Text(citation(text, content))),
        },
        question: None,
    });
    input.push(AssertionKind::Event, frame, frame_roles, Vec::new(), None);
    push(
        &mut input,
        text,
        &told("won", "Zu Park", Some("the chess final")),
    );
    input.publish(db, id, 9);
}

#[test]
fn a_win_told_inside_an_evaluation_is_an_occurrence() {
    let (_dir, db, first) = fixture();
    framed(
        &db,
        first,
        "Something great happened: Zu Park won the chess final.",
        "happened",
        None,
        "Zu Park won the chess final",
    );
    let won: Vec<_> = witnesses(&db, first)
        .into_iter()
        .filter(|(_, _, actors)| !actors.is_empty())
        .collect();
    assert_eq!(won.len(), 1, "{won:?}");
    assert_eq!(occurrences(&db, won[0].2[0], won[0].1), 1);
}

#[test]
fn a_reported_win_is_not_an_occurrence() {
    let (_dir, db, first) = fixture();
    framed(
        &db,
        first,
        "Priya Nair says Zu Park won the chess final.",
        "says",
        Some("Priya Nair"),
        "Zu Park won the chess final",
    );
    let told = witnesses(&db, first);
    assert!(
        told.len() <= 1,
        "only the say frame may post a witness, never the win it reports: {told:?}"
    );
}

#[test]
fn an_event_with_no_agent_stays_its_own_occurrence() {
    let (_dir, db, first) = fixture();
    let text = "Ana Ruiz was admitted on 2023-03-03. Ana Ruiz was admitted again.";
    let vocabulary = vocabulary(&db);
    let mut input = FixtureExtraction::new(&vocabulary, text, &[("Ana Ruiz", "person")]);
    for _ in 0..2 {
        let roles = vec![input.slot_role(StructuralSlot::Object, "Ana Ruiz")];
        input.push(AssertionKind::Event, "admitted", roles, Vec::new(), None);
    }
    input.publish(&db, first, 9);
    let told = witnesses(&db, first);
    assert!(
        told.iter().all(|(_, _, actors)| actors.is_empty()),
        "{told:?}"
    );
    let mut events: Vec<_> = told.iter().map(|(event, _, _)| *event).collect();
    events.dedup();
    assert_eq!(
        events.len(),
        told.len(),
        "no telling without an agent joins another"
    );
}

#[test]
fn an_occurrence_count_is_one_range_with_its_witnesses() {
    let (_dir, db, first) = fixture();
    let text = "Mia Chen merged the fix on 2023-04-02. Mia Chen merged the fix after review.";
    publish(
        &db,
        first,
        9,
        text,
        &[("Mia Chen", "person")],
        &[
            dated(
                "merged",
                "Mia Chen",
                Some("the fix"),
                "2023-04-02",
                TimePrecision::Day,
            ),
            told("merged", "Mia Chen", Some("review")),
        ],
    );
    let (holder, sense) = holder_and_sense(&db, first);
    let read = db.read_txn().unwrap();
    let sets = read.open_table(SET_MEMBERS_TABLE).unwrap();
    let rows = crate::tables::set_members::set_rows(
        &sets,
        scope(),
        holder,
        SetKey::Occurrences(sense),
        None,
        8,
    )
    .unwrap();
    assert_eq!(rows.len(), 1, "one member row: {rows:?}");
    let SetMember::Event(event) = rows[0].member else {
        panic!("an occurrence member: {rows:?}");
    };
    assert_eq!(rows[0].claims, 2, "each telling's claim supports it");
    let claims = read.open_table(SET_MEMBER_CLAIMS_TABLE).unwrap();
    let entry = SetEntry::new(SetKey::Occurrences(sense), SetMember::Event(event)).unwrap();
    assert_eq!(
        member_claims(&claims, scope(), holder, entry, 8)
            .unwrap()
            .len(),
        2
    );
    assert_eq!(occurrences(&db, holder, sense), 1);
}

/// A set read with no memory dated.
struct Undated;

impl crate::sets::MemoryOccurredTimes for Undated {
    fn occurred_at(
        &mut self,
        _memory: MemoryId,
    ) -> Result<Option<u64>, crate::sets::OccurredTimeError> {
        Ok(None)
    }
}

/// `holder`'s set under one relation span of `sense`.
fn relation_set(
    db: &crate::MetadataDb,
    holder: EntityId,
    sense: PredicateId,
) -> crate::sets::SetView {
    use crate::sets::{RelationSenses, SetQuery, SetReading, SetSpan};
    let span = SetSpan::new(vec![SetReading::Relation(
        RelationSenses::new(&[sense]).unwrap(),
    )])
    .unwrap();
    let read = db.read_txn().unwrap();
    crate::sets::read_set(
        &read,
        scope(),
        &SetQuery::new(holder, vec![span]).unwrap(),
        u64::MAX,
        &mut crate::sets::SetReadBudget::new(None),
        &mut Undated,
    )
    .unwrap()
}

#[test]
fn a_span_of_an_event_sense_counts_occurrences_and_one_of_facts_lists_members_only() {
    let (_dir, db, first) = fixture();
    let text = "Mia Chen merged the fix on 2023-04-02. Mia Chen merged the fix after review. Mia Chen merges docs every week.";
    let active = vocabulary(&db);
    let mut input = FixtureExtraction::new(&active, text, &[("Mia Chen", "person")]);
    push(
        &mut input,
        text,
        &dated(
            "merged",
            "Mia Chen",
            Some("the fix"),
            "2023-04-02",
            TimePrecision::Day,
        ),
    );
    push(
        &mut input,
        text,
        &told("merged", "Mia Chen", Some("review")),
    );
    input.publish(&db, first, 9);
    let (holder, sense) = holder_and_sense(&db, first);
    let view = relation_set(&db, holder, sense);
    assert_eq!(view.total(), 2, "two distinct values were told");
    let counted = view.occurrences()[0].expect("an event sense counts occurrences");
    assert_eq!(counted.occurrences, 1, "however often it was told");

    let (_dir, db, first) = fixture();
    let text = "Mia Chen works at Acme Corporation.";
    let active = vocabulary(&db);
    let mut input = FixtureExtraction::new(
        &active,
        text,
        &[("Mia Chen", "individual"), ("Acme Corporation", "employer")],
    );
    input.candidate(
        AssertionKind::State,
        "works at",
        &["Mia Chen", "Acme Corporation"],
    );
    input.publish(&db, first, 9);
    let claims = super::own_account::statements(&db);
    let claim = claims.first().expect("the fact files a claim");
    let SubjectRef::Entity(holder) = claim.subject else {
        panic!("an entity holds the fact");
    };
    let view = relation_set(&db, holder, claim.predicate);
    assert_eq!(view.total(), 1);
    assert_eq!(
        view.occurrences(),
        [None],
        "a fact sense lists members only"
    );
}

/// Generated streams of tellings in one session: invariants that hold for
/// any data, not for chosen examples.
mod streams {
    use super::*;
    use proptest::prelude::*;
    use std::collections::{BTreeMap, BTreeSet};

    const AGENTS: [&str; 2] = ["Ana Ruiz", "Omar Haddad"];
    const OBJECTS: [&str; 2] = ["the cup", "the final"];

    /// How a telling dates its event.
    #[derive(Clone, Copy, Debug)]
    enum Dated {
        Untimed,
        /// A day, or a minute of it, its words state.
        Stated {
            day: u8,
            minute: Option<u8>,
        },
        /// A day the composer inferred: no words cite it.
        Inferred {
            day: u8,
        },
    }

    #[derive(Clone, Copy, Debug)]
    struct Step {
        agent: usize,
        object: usize,
        dated: Dated,
        /// Filler turns told before this one.
        gap: u64,
    }

    fn dated() -> impl Strategy<Value = Dated> {
        prop_oneof![
            Just(Dated::Untimed),
            (0u8..3, proptest::option::of(0u8..3))
                .prop_map(|(day, minute)| Dated::Stated { day, minute }),
            (0u8..3).prop_map(|day| Dated::Inferred { day }),
        ]
    }

    fn step() -> impl Strategy<Value = Step> {
        (
            0usize..2,
            0usize..2,
            dated(),
            prop_oneof![3 => Just(0u64), 1 => 1u64..9],
        )
            .prop_map(|(agent, object, dated, gap)| Step {
                agent,
                object,
                dated,
                gap,
            })
    }

    fn time_of(dated: Dated) -> Option<(String, TimePrecision)> {
        match dated {
            Dated::Untimed => None,
            Dated::Stated { day, minute: None } | Dated::Inferred { day } => {
                Some((format!("2023-06-1{day}"), TimePrecision::Day))
            }
            Dated::Stated {
                day,
                minute: Some(minute),
            } => Some((
                format!("2023-06-1{day}T10:{minute:02}:00Z"),
                TimePrecision::Minute,
            )),
        }
    }

    /// The stream told so far and the next free turn.
    struct Told {
        _dir: tempfile::TempDir,
        db: crate::MetadataDb,
        memories: Vec<MemoryId>,
        next: u64,
    }

    impl Told {
        fn new() -> Self {
            let (dir, db, _) = fixture();
            Self {
                _dir: dir,
                db,
                memories: Vec::new(),
                next: 2,
            }
        }

        fn tell(&mut self, step: Step) -> MemoryId {
            for _ in 0..step.gap {
                turn(&self.db, self.next, 4, self.next);
                self.next += 1;
            }
            let id = turn(&self.db, self.next, 4, self.next);
            let lsn = 10 + self.next;
            self.next += 1;
            let agent = AGENTS[step.agent];
            let object = OBJECTS[step.object];
            let time = time_of(step.dated);
            let text = match (&time, step.dated) {
                (Some((value, _)), Dated::Stated { .. }) => {
                    format!("{agent} won {object} on {value}.")
                }
                _ => format!("{agent} won {object}."),
            };
            let telling = Telling {
                surface: "won",
                subject: agent,
                object: Some(object),
                time: time
                    .as_ref()
                    .map(|(value, precision)| (value.as_str(), *precision)),
            };
            publish(&self.db, id, lsn, &text, &[(agent, "person")], &[telling]);
            self.memories.push(id);
            id
        }

        /// Every live witness: memory, occurrence, actor, sense and stated
        /// interval.
        fn witnesses(
            &self,
        ) -> Vec<(
            MemoryId,
            EventId,
            EntityId,
            PredicateId,
            Option<StatedInterval>,
        )> {
            let read = self.db.read_txn().unwrap();
            let mut all = Vec::new();
            for &memory in &self.memories {
                let page = event_postings(
                    &read,
                    &EventLookup::Source(memory),
                    EventProjection::Event,
                    None,
                    EventPostingStart::First,
                    64,
                )
                .unwrap();
                for posting in page.postings {
                    let actor = posting
                        .participants()
                        .iter()
                        .find(|(_, role)| *role == EventRole::Actor)
                        .map(|(entity, _)| *entity)
                        .unwrap();
                    let stated = posting.assertion_time().unwrap().stated_interval().unwrap();
                    all.push((
                        memory,
                        posting.event_id(),
                        actor,
                        posting.predicate(),
                        stated,
                    ));
                }
            }
            all
        }

        /// Each holder's counted occurrences, by holder and sense.
        fn counts(&self) -> BTreeMap<(EntityId, PredicateId), OccurrenceCounts> {
            let keys: BTreeSet<_> = self
                .witnesses()
                .into_iter()
                .map(|(_, _, actor, sense, _)| (actor, sense))
                .collect();
            keys.into_iter()
                .map(|(holder, sense)| ((holder, sense), counts(&self.db, holder, sense)))
                .collect()
        }

        fn window(&self, memory: MemoryId) -> Vec<MemoryId> {
            let txn = self.db.write_txn().unwrap();
            let window = crate::space_occurrence::discourse_window(&txn, memory).unwrap();
            txn.abort().unwrap();
            window
        }

        /// The occurrences each holder's live witnesses name.
        fn told_occurrences(&self) -> BTreeMap<(EntityId, PredicateId), BTreeSet<EventId>> {
            let mut told: BTreeMap<_, BTreeSet<_>> = BTreeMap::new();
            for (_, event, actor, sense, _) in self.witnesses() {
                told.entry((actor, sense)).or_default().insert(event);
            }
            told
        }

        fn assert_counts_are_members(&self) {
            for ((holder, sense), events) in self.told_occurrences() {
                let counted = counts(&self.db, holder, sense);
                assert_eq!(counted.occurrences as usize, events.len());
                let read = self.db.read_txn().unwrap();
                let sets = read.open_table(SET_MEMBERS_TABLE).unwrap();
                let rows = crate::tables::set_members::set_rows(
                    &sets,
                    scope(),
                    holder,
                    SetKey::Occurrences(sense),
                    None,
                    usize::MAX,
                )
                .unwrap();
                let members: BTreeSet<EventId> = rows
                    .iter()
                    .filter_map(|row| match row.member {
                        SetMember::Event(event) => Some(event),
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    members, events,
                    "the set's members are the told occurrences"
                );
            }
        }
    }

    use brain_core::nodes::StatedInterval;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]

        #[test]
        fn a_restatement_never_increases_a_count(
            stream in proptest::collection::vec(step(), 1..6),
            gap in 1u64..9,
        ) {
            let mut told = Told::new();
            for step in &stream {
                told.tell(*step);
            }
            let before = told.counts();
            let last = *stream.last().unwrap();
            // Told again at once, or after other turns when it states its day.
            let gap = match last.dated {
                Dated::Stated { .. } => gap,
                Dated::Untimed | Dated::Inferred { .. } => 0,
            };
            told.tell(Step { gap, ..last });
            let after = told.counts();
            for (key, counted) in &after {
                let earlier = before.get(key).copied().unwrap_or_default();
                prop_assert_eq!(counted.occurrences, earlier.occurrences, "{:?}", stream);
            }
        }

        #[test]
        fn distinct_stated_non_overlapping_times_never_join(
            stream in proptest::collection::vec(step(), 2..7),
        ) {
            let mut told = Told::new();
            for step in &stream {
                told.tell(*step);
            }
            let witnesses = told.witnesses();
            for a in &witnesses {
                for b in &witnesses {
                    if let (Some(x), Some(y)) = (a.4, b.4) {
                        if !x.interval().overlaps(&y.interval()) {
                            prop_assert_ne!(a.1, b.1, "{:?}", stream);
                        }
                    }
                }
            }
        }

        #[test]
        fn an_untimed_or_inferred_telling_joins_only_inside_its_window(
            stream in proptest::collection::vec(step(), 2..7),
        ) {
            let mut told = Told::new();
            for step in &stream {
                told.tell(*step);
            }
            let witnesses = told.witnesses();
            for a in &witnesses {
                if a.4.is_some_and(|stated| stated.is_day_or_finer()) {
                    continue;
                }
                let others: Vec<_> = witnesses
                    .iter()
                    .filter(|b| b.1 == a.1 && b.0 != a.0)
                    .collect();
                if others.is_empty() {
                    continue;
                }
                let window = told.window(a.0);
                prop_assert!(
                    others
                        .iter()
                        .any(|b| window.contains(&b.0) || told.window(b.0).contains(&a.0)),
                    "{:?}",
                    stream
                );
            }
        }

        #[test]
        fn a_count_equals_its_members(
            stream in proptest::collection::vec(step(), 1..7),
        ) {
            let mut told = Told::new();
            for step in &stream {
                told.tell(*step);
            }
            told.assert_counts_are_members();
        }

        #[test]
        fn a_withdrawal_decrements_exactly(
            stream in proptest::collection::vec(step(), 2..7),
            forgotten in any::<prop::sample::Index>(),
        ) {
            let mut told = Told::new();
            for step in &stream {
                told.tell(*step);
            }
            let memory = told.memories[forgotten.index(told.memories.len())];
            let txn = told.db.write_txn().unwrap();
            forget_event_source(&txn, memory).unwrap();
            txn.commit().unwrap();
            told.memories.retain(|&kept| kept != memory);
            told.assert_counts_are_members();
        }
    }
}
