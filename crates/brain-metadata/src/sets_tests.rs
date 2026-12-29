use super::*;
use crate::attribution::{holds_claims, HoldingClaim};
use crate::tables::entity_class::ClassTagWriter;
use brain_core::{
    EvidenceEntry, EvidenceRef, ExtractorId, Polarity, SessionId, SourceGroup, StatementValue,
    SubjectRef, TrustTier, WriterChannel,
};
use std::collections::HashMap;
use std::time::Instant;

const NOW: u64 = 1_700_000_000_000_000_000;
const DAY: u64 = NANOS_PER_DAY;

fn scope() -> RowScope {
    RowScope::from_bytes(7, [0xA1; 16])
}

fn other_space() -> RowScope {
    RowScope::from_bytes(7, [0xB2; 16])
}

fn entity(byte: u8) -> EntityId {
    EntityId::from_bytes([byte; 16])
}

fn memory(slot: u64) -> MemoryId {
    MemoryId::pack(7, slot, 1)
}

fn open() -> (tempfile::TempDir, crate::MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::MetadataDb::open(dir.path().join("sets.redb")).unwrap();
    (dir, db)
}

fn entry(slot: u64, at: u64) -> EvidenceEntry {
    EvidenceEntry {
        memory_id: memory(slot),
        source_group: SourceGroup::from_group_id(1),
        confidence_milli: 900,
        timestamp_unix_nanos: at,
        extractor_id: ExtractorId::from(0),
    }
}

fn cite(memories: &[(u64, u64)]) -> EvidenceRef {
    EvidenceRef::inline(
        memories
            .iter()
            .map(|(slot, at)| entry(*slot, *at))
            .collect(),
    )
}

fn claim(subject: EntityId, predicate: u32, object: StatementObject) -> Statement {
    let mut statement = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        PredicateId::from(predicate),
        object,
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        cite(&[(1, NOW)]),
        ExtractorId::from(0),
        NOW,
        1,
    );
    statement.valid_from_unix_nanos = Some(NOW - DAY);
    statement
}

fn put(db: &crate::MetadataDb, scope: RowScope, statements: &[Statement]) {
    let wtxn = db.statement_write_txn().unwrap();
    for statement in statements {
        crate::statement::write_statement_rows(&wtxn, scope, SessionId::NONE, statement).unwrap();
    }
    wtxn.commit().unwrap();
}

fn tag(db: &crate::MetadataDb, scope: RowScope, entity: EntityId, class: u32) {
    let wtxn = db.write_txn().unwrap();
    ClassTagWriter::open(&wtxn)
        .unwrap()
        .tag(scope, entity, EntityTypeId::from(class))
        .unwrap();
    wtxn.commit().unwrap();
}

fn senses(predicates: &[u32]) -> RelationSenses {
    let senses: Vec<PredicateId> = predicates.iter().copied().map(PredicateId::from).collect();
    RelationSenses::new(&senses).unwrap()
}

fn relation(predicates: &[u32]) -> SetSpan {
    SetSpan::new(vec![SetReading::Relation(senses(predicates))]).unwrap()
}

fn relation_of(predicates: &[u32]) -> SetSpan {
    SetSpan::new(vec![SetReading::RelationOf(senses(predicates))]).unwrap()
}

fn class(id: u32) -> SetSpan {
    SetSpan::new(vec![SetReading::Class(EntityTypeId::from(id))]).unwrap()
}

fn query(holder: EntityId, spans: Vec<SetSpan>) -> SetQuery {
    SetQuery::new(holder, spans).unwrap()
}

/// Memories whose sources name no time.
struct Undated;

impl MemoryOccurredTimes for Undated {
    fn occurred_at(&mut self, _: MemoryId) -> Result<Option<u64>, OccurredTimeError> {
        Ok(None)
    }
}

/// Memories whose sources say when each happened.
struct Happened(HashMap<MemoryId, u64>);

impl MemoryOccurredTimes for Happened {
    fn occurred_at(&mut self, memory: MemoryId) -> Result<Option<u64>, OccurredTimeError> {
        Ok(self.0.get(&memory).copied())
    }
}

fn read(db: &crate::MetadataDb, holder: EntityId, spans: Vec<SetSpan>) -> SetView {
    let rtxn = db.read_txn().unwrap();
    read_set(
        &rtxn,
        scope(),
        &query(holder, spans),
        NOW,
        &mut SetReadBudget::new(None),
        &mut Undated,
    )
    .unwrap()
}

fn entities(view: &SetView) -> Vec<Option<EntityId>> {
    let mut values: Vec<_> = view.members().iter().map(|m| m.value.as_entity()).collect();
    values.sort();
    values
}

#[test]
fn a_relation_set_lists_only_the_holders_affirmed_claims_in_its_space_across_its_senses() {
    let (_dir, db) = open();
    let (velk, jivara) = (entity(1), entity(2));
    let mut denied = claim(velk, 10, StatementObject::Entity(entity(9)));
    denied.polarity = Polarity::Denied;
    put(
        &db,
        scope(),
        &[
            claim(velk, 10, StatementObject::Entity(entity(3))),
            claim(velk, 11, StatementObject::Entity(entity(4))),
            claim(velk, 12, StatementObject::Entity(entity(5))),
            claim(jivara, 10, StatementObject::Entity(entity(6))),
            denied,
        ],
    );
    put(
        &db,
        other_space(),
        &[claim(velk, 10, StatementObject::Entity(entity(7)))],
    );

    let view = read(&db, velk, vec![relation(&[10, 11])]);
    assert_eq!(entities(&view), vec![Some(entity(3)), Some(entity(4))]);
    assert_eq!(view.total(), 2);
    assert!(!view.stopped());
    assert!(view.relaxed().is_empty());
    assert_eq!(view.holder(), velk);
}

#[test]
fn a_member_carries_its_currency_and_a_withdrawn_or_future_claim_is_no_member() {
    let (_dir, db) = open();
    let velk = entity(1);
    let current = claim(velk, 10, StatementObject::Entity(entity(3)));
    let mut ended = claim(velk, 10, StatementObject::Entity(entity(4)));
    ended.valid_to_unix_nanos = Some(NOW - 1);
    let mut superseded = claim(velk, 10, StatementObject::Entity(entity(5)));
    superseded.superseded_by = Some(current.id);
    superseded.currency = Currency::Superseded;
    let mut contested = claim(velk, 10, StatementObject::Entity(entity(6)));
    contested.currency = Currency::Contested;
    let mut retracted = claim(velk, 10, StatementObject::Entity(entity(7)));
    retracted.currency = Currency::Retracted;
    let mut future = claim(velk, 10, StatementObject::Entity(entity(8)));
    future.valid_from_unix_nanos = Some(NOW + DAY);
    let mut intended = claim(velk, 10, StatementObject::Entity(entity(9)));
    intended.modality = ClaimModality::Intended;
    put(
        &db,
        scope(),
        &[
            current.clone(),
            ended.clone(),
            superseded.clone(),
            contested.clone(),
            retracted,
            future,
            intended.clone(),
        ],
    );

    let view = read(&db, velk, vec![relation(&[10])]);
    let of = |id: StatementId| {
        view.members()
            .iter()
            .find(|m| m.statement == id)
            .map(|m| (m.currency, m.modality))
    };
    assert_eq!(view.members().len(), 5);
    assert_eq!(view.total(), 5);
    let actual = ClaimModality::Actual;
    assert_eq!(of(current.id), Some((MemberCurrency::Current, actual)));
    assert_eq!(of(ended.id), Some((MemberCurrency::Ended, actual)));
    assert_eq!(
        of(superseded.id),
        Some((MemberCurrency::Superseded, actual))
    );
    assert_eq!(of(contested.id), Some((MemberCurrency::Contested, actual)));
    assert_eq!(
        of(intended.id),
        Some((MemberCurrency::Current, ClaimModality::Intended))
    );
}

#[test]
fn every_member_is_listed_and_counted_whatever_the_set_size() {
    let (_dir, db) = open();
    let velk = entity(1);
    let claims: Vec<Statement> = (0..200u8)
        .map(|i| {
            claim(
                velk,
                10,
                StatementObject::Entity(entity(i.wrapping_add(20))),
            )
        })
        .filter(|statement| statement.object.as_entity() != Some(velk))
        .collect();
    let expected = claims.len();
    put(&db, scope(), &claims);

    let view = read(&db, velk, vec![relation(&[10])]);
    assert_eq!(view.members().len(), expected);
    assert_eq!(view.total() as usize, expected);
    assert!(!view.stopped());
}

#[test]
fn a_passed_deadline_stops_the_read_before_any_row_and_says_so() {
    let (_dir, db) = open();
    let velk = entity(1);
    put(
        &db,
        scope(),
        &[claim(velk, 10, StatementObject::Entity(entity(3)))],
    );
    let rtxn = db.read_txn().unwrap();
    let mut budget = SetReadBudget::new(Some(Instant::now()));
    let view = read_set(
        &rtxn,
        scope(),
        &query(velk, vec![relation(&[10])]),
        NOW,
        &mut budget,
        &mut Undated,
    )
    .unwrap();
    assert!(view.members().is_empty());
    assert!(view.stopped());
    assert_eq!(budget.rows_read(), 0);
}

fn dated(slot: u64, at_unix_nanos: Option<u64>) -> DatedCitation {
    DatedCitation {
        memory: memory(slot),
        at_unix_nanos,
    }
}

#[test]
fn citations_on_one_day_are_one_occurrence_and_days_apart_are_separate() {
    let mut entries = vec![
        dated(3, Some(NOW + 2 * DAY)),
        dated(1, Some(NOW)),
        dated(6, None),
        dated(2, Some(NOW + 60_000_000_000)),
        dated(5, None),
        dated(4, Some(NOW + 5 * DAY)),
    ];
    let mut seen = Vec::new();
    let total = occurrences_of(&mut entries, None, &mut |o| seen.push(o));
    assert_eq!(total, 5);
    let occurrence = |slot, at_unix_nanos, citations| Occurrence {
        memory: memory(slot),
        at_unix_nanos,
        citations,
    };
    assert_eq!(
        seen,
        vec![
            occurrence(1, Some(NOW), 2),
            occurrence(3, Some(NOW + 2 * DAY), 1),
            occurrence(4, Some(NOW + 5 * DAY), 1),
            occurrence(5, None, 1),
            occurrence(6, None, 1),
        ],
        "each memory naming no time is an undated occurrence of its own, after the dated"
    );

    let mut seen = Vec::new();
    let total = occurrences_of(&mut entries, Some(NOW - DAY), &mut |o| seen.push(o));
    assert_eq!(total, 1);
    assert_eq!(seen, vec![occurrence(1, Some(NOW - DAY), 6)]);

    assert_eq!(occurrences_of(&mut [], None, &mut |_| {}), 0);
}

#[test]
fn an_occurrence_is_dated_by_when_its_memory_happened_not_when_it_was_ingested() {
    let (_dir, db) = open();
    let velk = entity(1);
    let mut hiking = claim(velk, 10, StatementObject::Entity(entity(3)));
    hiking.evidence = cite(&[(1, NOW), (2, NOW + 1), (3, NOW + 2)]);
    put(&db, scope(), &[hiking]);
    let happened = |slot: u64| NOW - 400 * DAY + slot * 7 * DAY;
    let mut sources = Happened((1..=3).map(|slot| (memory(slot), happened(slot))).collect());

    let rtxn = db.read_txn().unwrap();
    let view = read_set(
        &rtxn,
        scope(),
        &query(velk, vec![relation(&[10])]),
        NOW,
        &mut SetReadBudget::new(None),
        &mut sources,
    )
    .unwrap();

    let [member] = view.members() else {
        panic!("one value is one member: {:?}", view.members());
    };
    let told: Vec<(MemoryId, Option<u64>)> = member
        .occurrences
        .iter()
        .map(|occurrence| (occurrence.memory, occurrence.at_unix_nanos))
        .collect();
    assert_eq!(
        told,
        (1..=3)
            .map(|slot| (memory(slot), Some(happened(slot))))
            .collect::<Vec<_>>(),
        "three memories ingested together but told a week apart are three occurrences, \
         each dated by when its memory happened"
    );

    let undated = read(&db, velk, vec![relation(&[10])]);
    assert_eq!(
        undated.members()[0]
            .occurrences
            .iter()
            .map(|occurrence| (occurrence.memory, occurrence.at_unix_nanos))
            .collect::<Vec<_>>(),
        (1..=3).map(|slot| (memory(slot), None)).collect::<Vec<_>>(),
        "a memory whose source names no time is undated, never dated by its ingest"
    );
}

#[test]
fn a_member_with_an_event_time_is_dated_by_the_event_without_reading_when_memories_happened() {
    struct Refuses;
    impl MemoryOccurredTimes for Refuses {
        fn occurred_at(&mut self, memory: MemoryId) -> Result<Option<u64>, OccurredTimeError> {
            panic!("an event's occurrence never dates {memory:?} by its memory")
        }
    }
    let (_dir, db) = open();
    let velk = entity(1);
    let mut won = claim(velk, 10, StatementObject::Entity(entity(3)));
    won.event_at_unix_nanos = Some(NOW - 30 * DAY);
    won.evidence = cite(&[(1, NOW), (2, NOW + DAY)]);
    put(&db, scope(), &[won]);

    let rtxn = db.read_txn().unwrap();
    let view = read_set(
        &rtxn,
        scope(),
        &query(velk, vec![relation(&[10])]),
        NOW,
        &mut SetReadBudget::new(None),
        &mut Refuses,
    )
    .unwrap();
    let occurrences = &view.members()[0].occurrences;
    assert_eq!(occurrences.len(), 1);
    assert_eq!(occurrences[0].at_unix_nanos, Some(NOW - 30 * DAY));
}

#[test]
fn a_member_lists_every_distinct_occurrence() {
    let (_dir, db) = open();
    let velk = entity(1);
    let days: Vec<(u64, u64)> = (0..40u64).map(|d| (d + 1, NOW + d * DAY)).collect();
    let mut many = claim(velk, 10, StatementObject::Entity(entity(3)));
    many.evidence = cite(&days);
    put(&db, scope(), &[many]);
    let mut sources = Happened(days.iter().map(|(slot, at)| (memory(*slot), *at)).collect());

    let rtxn = db.read_txn().unwrap();
    let view = read_set(
        &rtxn,
        scope(),
        &query(velk, vec![relation(&[10])]),
        NOW,
        &mut SetReadBudget::new(None),
        &mut sources,
    )
    .unwrap();
    assert_eq!(view.members()[0].occurrences.len(), 40);
}

#[test]
fn a_class_set_keeps_the_holders_claims_about_entities_of_that_class() {
    const TOURNAMENT: u32 = 900;
    let (_dir, db) = open();
    let (velk, jivara) = (entity(1), entity(2));
    let (tournament_a, tournament_b, dog) = (entity(3), entity(4), entity(5));
    tag(&db, scope(), tournament_a, TOURNAMENT);
    tag(&db, scope(), tournament_b, TOURNAMENT);
    tag(&db, other_space(), dog, TOURNAMENT);
    put(
        &db,
        scope(),
        &[
            claim(velk, 10, StatementObject::Entity(tournament_a)),
            claim(velk, 11, StatementObject::Entity(tournament_b)),
            claim(velk, 12, StatementObject::Entity(dog)),
            claim(
                velk,
                13,
                StatementObject::Value(StatementValue::Text("chess".into())),
            ),
            claim(jivara, 10, StatementObject::Entity(tournament_a)),
        ],
    );
    let view = read(&db, velk, vec![class(TOURNAMENT)]);
    assert_eq!(
        entities(&view),
        vec![Some(tournament_a), Some(tournament_b)]
    );
    assert_eq!(view.total(), 2);
    assert_eq!(read(&db, jivara, vec![class(TOURNAMENT)]).total(), 1);
}

/// The rows a read spends are its members' rows: a holder with two hundred
/// other claims spends exactly what a holder with none does.
#[test]
fn a_class_read_touches_only_its_members_whatever_else_the_holder_has() {
    const GAME: u32 = 901;
    let (_dir, db) = open();
    let (velk, jivara) = (entity(1), entity(2));
    tag(&db, scope(), entity(100), GAME);
    tag(&db, scope(), entity(101), GAME);
    let mut claims = vec![
        claim(velk, 10, StatementObject::Entity(entity(100))),
        claim(jivara, 10, StatementObject::Entity(entity(101))),
    ];
    for i in 0..200u32 {
        let mut bytes = [0x50; 16];
        bytes[12..].copy_from_slice(&i.to_be_bytes());
        claims.push(claim(
            jivara,
            11,
            StatementObject::Entity(EntityId::from_bytes(bytes)),
        ));
    }
    put(&db, scope(), &claims);

    let rtxn = db.read_txn().unwrap();
    let spent = |holder| {
        let mut budget = SetReadBudget::new(None);
        let view = read_set(
            &rtxn,
            scope(),
            &query(holder, vec![class(GAME)]),
            NOW,
            &mut budget,
            &mut Undated,
        )
        .unwrap();
        assert_eq!(view.total(), 1);
        budget.rows_read()
    };
    assert_eq!(spent(velk), spent(jivara));
}

#[test]
fn a_holds_set_and_the_holdings_of_a_thing_read_only_current_holds_claims() {
    let (_dir, db) = open();
    let holds = {
        let rtxn = db.read_txn().unwrap();
        HoldsPredicate::resolve(&rtxn)
            .unwrap()
            .expect("brain:holds seeded")
    };
    let (velk, jivara, ferrets) = (entity(1), entity(2), entity(3));
    let mut held = claim(velk, holds.id().raw(), StatementObject::Entity(ferrets));
    held.evidence = cite(&[(1, NOW), (2, NOW + DAY), (2, NOW + DAY)]);
    let loves = claim(jivara, 10, StatementObject::Entity(ferrets));
    let mut ended = claim(jivara, holds.id().raw(), StatementObject::Entity(ferrets));
    ended.valid_to_unix_nanos = Some(NOW - 1);
    put(&db, scope(), &[held, loves, ended]);

    let view = read(
        &db,
        velk,
        vec![SetSpan::new(vec![SetReading::Holds(holds)]).unwrap()],
    );
    assert_eq!(view.members().len(), 1);
    assert_eq!(view.members()[0].occurrences.len(), 2);

    let rtxn = db.read_txn().unwrap();
    assert_eq!(
        holds_claims(&rtxn, scope(), ferrets, holds, NOW, 16),
        vec![HoldingClaim {
            holder: velk,
            denied: false,
            modality: ClaimModality::Actual,
        }]
    );
    assert!(holds_claims(&rtxn, other_space(), ferrets, holds, NOW, 16).is_empty());
    assert!(holds_claims(&rtxn, scope(), ferrets, holds, NOW, 0).is_empty());
}

#[test]
fn a_thing_the_holder_holds_and_acts_on_is_one_member_with_every_claims_occurrences() {
    const FERRET: u32 = 903;
    let (_dir, db) = open();
    let holds = {
        let rtxn = db.read_txn().unwrap();
        HoldsPredicate::resolve(&rtxn)
            .unwrap()
            .expect("brain:holds seeded")
    };
    let (owner, shell0, shell1) = (entity(1), entity(30), entity(31));
    tag(&db, scope(), shell0, FERRET);
    tag(&db, scope(), shell1, FERRET);
    let mut held0 = claim(owner, holds.id().raw(), StatementObject::Entity(shell0));
    held0.evidence = cite(&[(1, NOW)]);
    let mut fed0 = claim(owner, 10, StatementObject::Entity(shell0));
    fed0.evidence = cite(&[(1, NOW)]);
    let mut held1 = claim(owner, holds.id().raw(), StatementObject::Entity(shell1));
    held1.evidence = cite(&[(3, NOW + DAY)]);
    let mut fed1 = claim(owner, 10, StatementObject::Entity(shell1));
    fed1.evidence = cite(&[(4, NOW + 2 * DAY)]);
    let claims = [held0.id, fed0.id, held1.id, fed1.id];
    put(&db, scope(), &[held0, fed0, held1, fed1]);

    let view = read(&db, owner, vec![class(FERRET)]);
    assert_eq!(view.total(), 2, "two animals, four claims");
    let member = |animal: EntityId| {
        view.members()
            .iter()
            .find(|member| member.value.as_entity() == Some(animal))
            .expect("each animal is a member")
    };
    let (first, second) = (member(shell0), member(shell1));
    let mut grouped = first.claims.clone();
    grouped.sort_unstable();
    let mut expected = vec![claims[0], claims[1]];
    expected.sort_unstable();
    assert_eq!(grouped, expected);
    assert_eq!(first.occurrences.len(), 1, "one memory telling both claims");
    assert_eq!(second.claims.len(), 2);
    assert_eq!(
        second
            .occurrences
            .iter()
            .map(|occurrence| occurrence.memory)
            .collect::<Vec<_>>(),
        [memory(3), memory(4)]
    );
}

#[test]
fn literals_differing_only_in_case_and_spacing_are_one_member() {
    let (_dir, db) = open();
    let velk = entity(1);
    let text = |value: &str| StatementObject::Value(StatementValue::Text(value.into()));
    let mut first = claim(velk, 10, text("Rock  climbing"));
    first.evidence = cite(&[(1, NOW)]);
    let mut second = claim(velk, 10, text("rock climbing"));
    second.evidence = cite(&[(2, NOW + DAY)]);
    put(
        &db,
        scope(),
        &[first, second, claim(velk, 10, text("chess"))],
    );

    let view = read(&db, velk, vec![relation(&[10])]);
    assert_eq!(view.total(), 2);
    let climbing = view
        .members()
        .iter()
        .find(|member| member.claims.len() == 2)
        .expect("both spellings grouped");
    assert_eq!(climbing.occurrences.len(), 2);
}

#[test]
fn two_holders_of_one_value_under_the_same_spans_mark_it_shared() {
    let (_dir, db) = open();
    let (velk, jivara, other) = (entity(1), entity(2), entity(3));
    let (board_game, chess) = (entity(4), entity(5));
    put(
        &db,
        scope(),
        &[
            claim(velk, 10, StatementObject::Entity(board_game)),
            claim(velk, 10, StatementObject::Entity(chess)),
            claim(jivara, 10, StatementObject::Entity(board_game)),
            claim(other, 11, StatementObject::Entity(chess)),
        ],
    );
    let shared = |view: &SetView, value: EntityId| {
        view.members()
            .iter()
            .find(|m| m.value.as_entity() == Some(value))
            .map(|m| m.shared)
    };
    let mut a = read(&db, velk, vec![relation(&[10])]);
    let mut b = read(&db, jivara, vec![relation(&[10])]);
    mark_shared(&mut a, &mut b);
    assert_eq!(shared(&a, board_game), Some(true));
    assert_eq!(shared(&a, chess), Some(false));
    assert_eq!(shared(&b, board_game), Some(true));

    let mut a = read(&db, velk, vec![relation(&[10])]);
    let mut c = read(&db, other, vec![relation(&[11])]);
    mark_shared(&mut a, &mut c);
    assert!(a.members().iter().all(|m| !m.shared));
}

#[test]
fn a_relation_sense_group_is_non_empty_and_distinct_at_any_size() {
    let p = PredicateId::from;
    assert_eq!(RelationSenses::new(&[]), Err(NoSenses));
    assert_eq!(
        RelationSenses::new(&[p(1), p(2), p(1)]).unwrap().senses(),
        &[p(1), p(2)]
    );
    let many: Vec<_> = (0..40).chain(0..40).map(p).collect();
    assert_eq!(RelationSenses::new(&many).unwrap().senses().len(), 40);
    assert_eq!(SetSpan::new(Vec::new()), Err(EmptySetQuery::Span));
    assert_eq!(
        SetQuery::new(entity(1), Vec::new()),
        Err(EmptySetQuery::Query)
    );
}

/// A team owns services in several languages: the services it owns that are
/// Rust services are the members both spans hold.
#[test]
fn spans_conjoin_a_relation_and_a_class_to_their_shared_members() {
    const RUST_SERVICE: u32 = 910;
    const OWN: u32 = 20;
    let (_dir, db) = open();
    let (atlas, orion) = (entity(1), entity(2));
    let (billing, ledger, docs, search) = (entity(10), entity(11), entity(12), entity(13));
    for service in [billing, ledger, search] {
        tag(&db, scope(), service, RUST_SERVICE);
    }
    put(
        &db,
        scope(),
        &[
            claim(atlas, OWN, StatementObject::Entity(billing)),
            claim(atlas, OWN, StatementObject::Entity(ledger)),
            claim(atlas, OWN, StatementObject::Entity(docs)),
            claim(atlas, 21, StatementObject::Entity(search)),
            claim(orion, OWN, StatementObject::Entity(search)),
        ],
    );
    let view = read(&db, atlas, vec![relation(&[OWN]), class(RUST_SERVICE)]);
    assert_eq!(entities(&view), vec![Some(billing), Some(ledger)]);
    assert!(view.relaxed().is_empty());
}

/// When the full conjunction is empty, keep the most spans with any member.
#[test]
fn an_unsatisfiable_span_is_dropped_and_reported_relaxed() {
    const DRUG: u32 = 920;
    const DEVICE: u32 = 921;
    const PRESCRIBE: u32 = 30;
    let (_dir, db) = open();
    let neria = entity(1);
    let (metformin, insulin, pump) = (entity(10), entity(11), entity(12));
    tag(&db, scope(), metformin, DRUG);
    tag(&db, scope(), insulin, DRUG);
    tag(&db, scope(), pump, DEVICE);
    put(
        &db,
        scope(),
        &[
            claim(neria, PRESCRIBE, StatementObject::Entity(metformin)),
            claim(neria, PRESCRIBE, StatementObject::Entity(insulin)),
            claim(neria, 31, StatementObject::Entity(pump)),
        ],
    );
    let view = read(&db, neria, vec![relation(&[PRESCRIBE]), class(DEVICE)]);
    assert_eq!(view.relaxed(), &[0]);
    assert_eq!(entities(&view), vec![Some(pump)]);

    let view = read(
        &db,
        neria,
        vec![class(DEVICE), relation(&[PRESCRIBE]), class(DRUG)],
    );
    assert_eq!(
        view.relaxed(),
        &[0],
        "two of three spans share members, so only one is dropped"
    );
    assert_eq!(entities(&view), vec![Some(metformin), Some(insulin)]);
}

/// Among nonempty subsets of one size, the one with the fewest
/// members is kept: the read stays as close to the full conjunction as the
/// data allows.
#[test]
fn among_equal_relaxations_the_tightest_set_is_kept() {
    const A: u32 = 940;
    const B: u32 = 941;
    let (_dir, db) = open();
    let holder = entity(1);
    for byte in 10..14u8 {
        tag(&db, scope(), entity(byte), A);
    }
    tag(&db, scope(), entity(20), B);
    let mut claims: Vec<Statement> = (10..14u8)
        .chain([20])
        .map(|byte| claim(holder, 40, StatementObject::Entity(entity(byte))))
        .collect();
    claims.push(claim(holder, 41, StatementObject::Entity(entity(30))));
    put(&db, scope(), &claims);
    let view = read(&db, holder, vec![class(A), class(B)]);
    assert_eq!(
        view.relaxed(),
        &[0],
        "B's one member is tighter than A's four"
    );
    assert_eq!(view.total(), 1);
    assert_eq!(entities(&view), vec![Some(entity(20))]);
}

#[test]
fn set_constraint_keeps_all_spans_for_one_matching_member() {
    let (_dir, db) = open();
    let holder = entity(1);
    let (shared, relation_member, class_member) = (entity(10), entity(11), entity(12));
    tag(&db, scope(), shared, 950);
    tag(&db, scope(), class_member, 950);
    put(
        &db,
        scope(),
        &[
            claim(holder, 50, StatementObject::Entity(shared)),
            claim(holder, 50, StatementObject::Entity(relation_member)),
            claim(holder, 51, StatementObject::Entity(class_member)),
        ],
    );
    let view = read(&db, holder, vec![relation(&[50]), class(950)]);
    assert!(!view.stopped());
    assert!(view.relaxed().is_empty());
    assert_eq!(view.total(), 1);
    assert_eq!(entities(&view), vec![Some(shared)]);
}

#[test]
fn set_constraint_keeps_all_spans_when_every_subset_is_empty() {
    let (_dir, db) = open();
    let holder = entity(1);
    put(
        &db,
        scope(),
        &[claim(holder, 52, StatementObject::Entity(entity(10)))],
    );
    let view = read(&db, holder, vec![relation(&[50]), relation(&[51])]);
    assert!(!view.stopped());
    assert!(view.relaxed().is_empty());
    assert_eq!(view.total(), 0);
    assert!(view.members().is_empty());
}

/// The services that depend on a library are its converse set: the subjects
/// of `depends on` claims whose object is the library, read from the
/// library's own range.
#[test]
fn a_holder_in_the_object_role_reads_the_subjects_of_its_claims() {
    const DEPENDS_ON: u32 = 60;
    let (_dir, db) = open();
    let (tokio, serde) = (entity(1), entity(2));
    let (gateway, billing, ledger) = (entity(10), entity(11), entity(12));
    put(
        &db,
        scope(),
        &[
            claim(gateway, DEPENDS_ON, StatementObject::Entity(tokio)),
            claim(billing, DEPENDS_ON, StatementObject::Entity(tokio)),
            claim(ledger, DEPENDS_ON, StatementObject::Entity(serde)),
            claim(tokio, DEPENDS_ON, StatementObject::Entity(serde)),
        ],
    );
    let view = read(&db, tokio, vec![relation_of(&[DEPENDS_ON])]);
    assert_eq!(entities(&view), vec![Some(gateway), Some(billing)]);
    assert!(view.members().iter().all(|m| m.role == MemberRole::Subject));
    let forward = read(&db, tokio, vec![relation(&[DEPENDS_ON])]);
    assert_eq!(entities(&forward), vec![Some(serde)]);
}

/// Guarantees of the set read over generated stores, each checked against a
/// direct evaluation of the claims written.
mod properties {
    use std::collections::BTreeSet;

    use proptest::prelude::*;

    use super::*;

    /// Holders, relations, values and classes small enough to collide often.
    const HOLDERS: std::ops::Range<u8> = 1..4;
    const VALUES: std::ops::Range<u8> = 10..30;
    const RELATIONS: std::ops::Range<u32> = 100..104;
    const CLASSES: std::ops::Range<u32> = 200..203;

    #[derive(Clone, Debug)]
    struct Store {
        claims: Vec<(u8, u32, u8)>,
        tags: Vec<(u8, u32)>,
    }

    fn store() -> impl Strategy<Value = Store> {
        (
            prop::collection::vec((HOLDERS, RELATIONS, VALUES), 0..60),
            prop::collection::vec((VALUES, CLASSES), 0..30),
        )
            .prop_map(|(claims, tags)| Store { claims, tags })
    }

    /// A span as the read takes it and as the oracle evaluates it.
    #[derive(Clone, Debug)]
    enum Span {
        Relation(Vec<u32>),
        Class(u32),
    }

    fn span() -> impl Strategy<Value = Span> {
        prop_oneof![
            prop::collection::btree_set(RELATIONS, 1..3)
                .prop_map(|senses| Span::Relation(senses.into_iter().collect())),
            CLASSES.prop_map(Span::Class),
        ]
    }

    fn spans() -> impl Strategy<Value = Vec<Span>> {
        prop::collection::vec(span(), 1..4)
    }

    fn written(store: &Store) -> (tempfile::TempDir, crate::MetadataDb) {
        let (dir, db) = open();
        let mut seen = BTreeSet::new();
        let claims: Vec<Statement> = store
            .claims
            .iter()
            .filter(|key| seen.insert(**key))
            .map(|(holder, predicate, value)| {
                claim(
                    entity(*holder),
                    *predicate,
                    StatementObject::Entity(entity(*value)),
                )
            })
            .collect();
        for (value, class) in store.tags.iter().collect::<BTreeSet<_>>() {
            tag(&db, scope(), entity(*value), *class);
        }
        put(&db, scope(), &claims);
        (dir, db)
    }

    fn set_span(span: &Span) -> SetSpan {
        match span {
            Span::Relation(senses) => relation(senses),
            Span::Class(id) => class(*id),
        }
    }

    /// The members `holder` has under `span`, evaluated from the claims.
    fn members_of(store: &Store, holder: u8, span: &Span) -> BTreeSet<u8> {
        let tagged: BTreeSet<(u8, u32)> = store.tags.iter().copied().collect();
        store
            .claims
            .iter()
            .filter(|(subject, predicate, value)| {
                *subject == holder
                    && match span {
                        Span::Relation(senses) => senses.contains(predicate),
                        Span::Class(class) => tagged.contains(&(*value, *class)),
                    }
            })
            .map(|(_, _, value)| *value)
            .filter(|value| *value != holder)
            .collect()
    }

    fn conjunction(store: &Store, holder: u8, spans: &[&Span]) -> BTreeSet<u8> {
        let mut sets = spans.iter().map(|span| members_of(store, holder, span));
        let first = sets.next().unwrap_or_default();
        sets.fold(first, |acc, set| acc.intersection(&set).copied().collect())
    }

    /// Maximize the number of conjoined spans with at least one member,
    /// then minimize member count and choose the earliest equal subset.
    fn kept(store: &Store, holder: u8, spans: &[Span]) -> Vec<usize> {
        for size in (1..=spans.len()).rev() {
            let nonempty = subsets(spans.len(), size).into_iter().filter_map(|subset| {
                let picked: Vec<&Span> = subset.iter().map(|&i| &spans[i]).collect();
                let count = conjunction(store, holder, &picked).len();
                (count > 0).then_some((count, subset))
            });
            if let Some((_, subset)) = nonempty.min() {
                return subset;
            }
        }
        (0..spans.len()).collect()
    }

    /// Every `size`-subset of `0..of`, ascending, in lexicographic order.
    fn subsets(of: usize, size: usize) -> Vec<Vec<usize>> {
        if size == 0 {
            return vec![Vec::new()];
        }
        (0..of)
            .flat_map(|first| {
                subsets(of, size - 1)
                    .into_iter()
                    .filter(move |rest| rest.first().is_none_or(|next| *next > first))
                    .map(move |rest| std::iter::once(first).chain(rest).collect())
            })
            .collect()
    }

    fn listed(view: &SetView) -> BTreeSet<u8> {
        view.members()
            .iter()
            .map(|member| member.value.as_entity().unwrap().to_bytes()[0])
            .collect()
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(96))]

        /// The read lists every member of the spans it keeps, counts them
        /// exactly, and reports exactly the spans it dropped, dropping the
        /// fewest that leave any member.
        #[test]
        fn a_set_read_returns_the_least_relaxed_conjunction_exactly(
            store in store(),
            holder in HOLDERS,
            spans in spans(),
        ) {
            let (_dir, db) = written(&store);
            let view = read(&db, entity(holder), spans.iter().map(set_span).collect());

            let kept = kept(&store, holder, &spans);
            let relaxed: Vec<usize> =
                (0..spans.len()).filter(|index| !kept.contains(index)).collect();
            let picked: Vec<&Span> = kept.iter().map(|index| &spans[*index]).collect();
            let expected = conjunction(&store, holder, &picked);

            prop_assert!(!view.stopped());
            prop_assert_eq!(view.relaxed(), relaxed.as_slice());
            prop_assert_eq!(listed(&view), expected.clone());
            prop_assert_eq!(view.total() as usize, expected.len());
            prop_assert_eq!(view.members().len(), expected.len());
        }

        /// A value's converse set is the inverse of the relation sets: the
        /// holders whose relation set lists it.
        #[test]
        fn a_converse_set_lists_exactly_the_holders_whose_relation_set_holds_the_value(
            store in store(),
            value in VALUES,
            senses in prop::collection::btree_set(RELATIONS, 1..3),
        ) {
            let senses: Vec<u32> = senses.into_iter().collect();
            let (_dir, db) = written(&store);
            let converse = read(&db, entity(value), vec![relation_of(&senses)]);
            let mut expected = BTreeSet::new();
            for holder in HOLDERS {
                let forward = read(&db, entity(holder), vec![relation(&senses)]);
                if listed(&forward).contains(&value) {
                    expected.insert(holder);
                }
            }
            prop_assert_eq!(listed(&converse), expected.clone());
            prop_assert_eq!(converse.total() as usize, expected.len());
            prop_assert!(converse.members().iter().all(|m| m.role == MemberRole::Subject));
        }

        /// The rows a relation read touches depend on the holder's own
        /// claims under its senses, never on what other holders or other
        /// relations hold.
        #[test]
        fn a_relation_read_touches_only_the_holders_rows_under_its_senses(
            store in store(),
            noise in prop::collection::vec((HOLDERS, RELATIONS, VALUES), 1..80),
            senses in prop::collection::btree_set(RELATIONS, 1..3),
        ) {
            let holder = HOLDERS.start;
            let senses: Vec<u32> = senses.into_iter().collect();
            let rows = |store: &Store| {
                let (_dir, db) = written(store);
                let rtxn = db.read_txn().unwrap();
                let mut budget = SetReadBudget::new(None);
                let view = read_set(
                    &rtxn,
                    scope(),
                    &query(entity(holder), vec![relation(&senses)]),
                    NOW,
                    &mut budget,
                    &mut Undated,
                )
                .unwrap();
                (listed(&view), budget.rows_read())
            };
            let quiet = rows(&store);
            let mut noisy = store.clone();
            noisy.claims.extend(noise.into_iter().filter(|(subject, predicate, _)| {
                *subject != holder || !senses.contains(predicate)
            }));
            prop_assert_eq!(rows(&noisy), quiet);
        }
    }
}
