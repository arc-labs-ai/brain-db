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
        txn.open_table(crate::tables::memory::MEMORIES_BY_SPACE_TIMELINE_TABLE)
            .unwrap()
            .insert(key.as_slice(), ())
            .unwrap();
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

/// One telling: `surface` with `subject` (and `object` when given), stating
/// `time` at `precision` when given.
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
            let span = citation(text, value);
            let time = AssertionTime::new(
                Some(value.into()),
                Some(span),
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
                        Some(CitationRef::Text(span)),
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
    let names = [("Jo Park", "person")];
    let first = turn(&db, 2, 4, 1);
    publish(
        &db,
        first,
        12,
        "Jo Park won the chess final on 2023-06-04.",
        &names,
        &[dated(
            "won",
            "Jo Park",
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
        "Congratulations, Jo Park won the chess final!",
        &names,
        &[told("won", "Jo Park", Some("the chess final"))],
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
    let names = [("Jo Park", "person")];
    let text = "Jo Park won the chess final on 2023-06-04.";
    let first = turn(&db, 2, 4, 1);
    publish(
        &db,
        first,
        12,
        text,
        &names,
        &[dated(
            "won",
            "Jo Park",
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
        "So Jo Park won the chess final.",
        &names,
        &[told("won", "Jo Park", Some("the chess final"))],
    );
    let event = witnesses(&db, first)[0].0;
    let vocabulary = vocabulary(&db);
    let mut input = FixtureExtraction::new(&vocabulary, text, &names);
    push(
        &mut input,
        text,
        &dated(
            "won",
            "Jo Park",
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
    let mut names = vec![("Jo Park", "person")];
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
        &told("won", "Jo Park", Some("the chess final")),
    );
    input.publish(db, id, 9);
}

#[test]
fn a_win_told_inside_an_evaluation_is_an_occurrence() {
    let (_dir, db, first) = fixture();
    framed(
        &db,
        first,
        "Something great happened: Jo Park won the chess final.",
        "happened",
        None,
        "Jo Park won the chess final",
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
        "Priya Nair says Jo Park won the chess final.",
        "says",
        Some("Priya Nair"),
        "Jo Park won the chess final",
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
