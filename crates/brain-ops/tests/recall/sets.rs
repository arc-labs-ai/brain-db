//! A holder's set through RECALL: every member in the spans the cue binds,
//! past the ranked page, with dated occurrences and an exact total, kept in
//! step with supersession, FORGET and entity merges; a span no member
//! satisfies beside the others is relaxed and reported, and the response's
//! byte budget bounds what is listed, never the total.

use brain_core::time::CivilDateTime;
use brain_core::EntityTypeId;
use brain_metadata::entity::merge::{merge_entity, MergeActor};
use brain_protocol::ops::memory::{SetMemberWire, SetView};

use super::*;

const HOLDER: &str = "Velk";
const RIVAL: &str = "Jivara";
const WON: &str = "won";
const WINS: usize = 9;
const DAY: u64 = 86_400_000_000_000;
/// 2026-01-01T00:00:00Z.
const FIRST_DAY: u64 = 1_767_225_600_000_000_000;

/// The open class `label`, interned in `space`.
fn class(corpus: &Corpus, txn: &StatementWriteTransaction, label: &str) -> EntityTypeId {
    intern_open_class_type(
        txn,
        corpus.scope(corpus.0.space),
        &OpenClassName::parse(label).unwrap(),
        1,
    )
    .unwrap()
}

fn tag(corpus: &Corpus, txn: &StatementWriteTransaction, entity: EntityId, class: EntityTypeId) {
    ClassTagWriter::open(txn)
        .unwrap()
        .tag(corpus.scope(corpus.0.space), entity, class)
        .unwrap();
}

/// `holder` won `thing` on `day`, as `source` tells it.
fn win(
    corpus: &Corpus,
    txn: &StatementWriteTransaction,
    (holder, won): (EntityId, PredicateId),
    thing: EntityId,
    source: MemoryId,
    day: u64,
) -> StatementId {
    let recorded_at = Corpus::source(txn, source).ingested_at;
    let mut statement = Corpus::statement(holder, won, source, "", recorded_at, Some(day));
    statement.object = StatementObject::Entity(thing);
    corpus.insert(txn, &statement, source)
}

/// Velk's wins: one tournament per memory, each memory in its own session
/// and each win on its own day; and one tournament Jivara won.
struct Tournaments {
    holder: EntityId,
    sources: Vec<MemoryId>,
    tournaments: Vec<EntityId>,
    rival_source: MemoryId,
}

fn tournaments(corpus: &Corpus) -> Tournaments {
    let space = corpus.0.space;
    let sources: Vec<MemoryId> = (0..WINS)
        .map(|index| {
            corpus.seed(
                &format!("{HOLDER} won the Harbor Open {index} this weekend!"),
                100 + index as u64,
            )
        })
        .collect();
    let rival_source = corpus.seed(&format!("{RIVAL} won the Valley Cup."), 200);
    let db = redb::Database::open(corpus.0.paths.records()).unwrap();
    let txn = corpus.0.graph_txn(&db, corpus.0.space);
    let won = Corpus::predicate(&txn, corpus.scope(space), WON);
    let tournament = class(corpus, &txn, "tournament");
    let holder = corpus.entity(&txn, space, HOLDER, sources[0]);
    let mut tournaments = Vec::new();
    for (index, source) in sources.iter().enumerate() {
        corpus.mention(&txn, holder, *source, HOLDER);
        let thing = corpus.entity(&txn, space, &format!("Harbor Open {index}"), *source);
        tag(corpus, &txn, thing, tournament);
        win(
            corpus,
            &txn,
            (holder, won),
            thing,
            *source,
            FIRST_DAY + index as u64 * DAY,
        );
        tournaments.push(thing);
    }
    let rival = corpus.entity(&txn, space, RIVAL, rival_source);
    let valley = corpus.entity(&txn, space, "Valley Cup", rival_source);
    tag(corpus, &txn, valley, tournament);
    win(corpus, &txn, (rival, won), valley, rival_source, FIRST_DAY);
    corpus.0.publish(txn, corpus.0.space);
    Tournaments {
        holder,
        sources,
        tournaments,
        rival_source,
    }
}

fn how_many_won(max_results: u32) -> RecallRequest {
    RecallRequest {
        max_results,
        ..request(&format!("How many tournaments has {HOLDER} won?"), "")
    }
}

/// The frame's set of `holder` whose kept spans include one reading
/// labelled `label` of `kind`.
fn set_of<'a>(
    frame: &'a RecallResponseFrame,
    holder: EntityId,
    kind: SetReadingKindWire,
    label: &str,
) -> Option<&'a SetView> {
    frame.sets.iter().find(|set| {
        set.holder().id == holder.to_bytes()
            && set.spans().iter().any(|span| {
                !span.relaxed
                    && span
                        .readings
                        .iter()
                        .any(|reading| reading.kind == kind && reading.label == label)
            })
    })
}

/// The words a member's evidence points at: the page hit's text, or its
/// quote.
fn evidence_text<'a>(frame: &'a RecallResponseFrame, member: &'a SetMemberWire) -> &'a str {
    match member.evidence() {
        MemberEvidenceWire::Hit { rank } => &frame.memories[*rank as usize].text,
        MemberEvidenceWire::Quote { text, .. } => text.as_str(),
    }
}

/// The entity ids a set's members are valued by, sorted.
fn member_values(set: &SetView) -> Vec<[u8; 16]> {
    let mut values: Vec<[u8; 16]> = set
        .members()
        .iter()
        .map(|member| match &member.claim().value {
            ClaimValueWire::Entity { entity, .. } => entity.id,
            other => panic!("a win is valued by the tournament: {other:?}"),
        })
        .collect();
    values.sort_unstable();
    values
}

fn sorted_ids(entities: &[EntityId]) -> Vec<[u8; 16]> {
    let mut ids: Vec<[u8; 16]> = entities.iter().map(|entity| entity.to_bytes()).collect();
    ids.sort_unstable();
    ids
}

#[test]
fn how_many_tournaments_a_holder_won_lists_every_win_past_the_page_dated_with_an_exact_total() {
    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let told = tournaments(&corpus);

        let frame = corpus.recall_checked(how_many_won(3), None).await.unwrap();
        assert!(frame.memories.len() <= 3, "the ranked page keeps its size");
        let set = set_of(&frame, told.holder, SetReadingKindWire::Class, "tournament")
            .expect("the plural answer type binds the tournament class for the holder");
        assert!(
            set.spans().iter().all(|span| !span.relaxed),
            "every win is of a tournament, so no span is relaxed"
        );
        assert_eq!(set.holder().name.as_deref(), Some(HOLDER));
        assert_eq!(set.total() as usize, WINS, "the total is exact");
        assert_eq!(set.truncation(), None);
        assert_eq!(member_values(set), sorted_ids(&told.tournaments));
        let mut dated: Vec<(u128, u64)> = Vec::new();
        for member in set.members() {
            assert_eq!(member.claim().currency, ClaimCurrencyWire::Current);
            assert_eq!(member.claim().kind, ClaimKindWire::Event);
            assert_eq!(
                member.occurrences().len(),
                1,
                "one telling is one occurrence"
            );
            let occurrence = &member.occurrences()[0];
            assert_eq!(
                occurrence.at_unix_nanos,
                member.claim().event_at_unix_nanos,
                "an occurrence is dated by the win"
            );
            assert!(evidence_text(&frame, member).contains("Harbor Open"));
            dated.push((
                occurrence.memory_id,
                occurrence.at_unix_nanos.expect("a win is dated"),
            ));
        }
        dated.sort_unstable();
        let mut expected: Vec<(u128, u64)> = told
            .sources
            .iter()
            .enumerate()
            .map(|(index, source)| (source.raw(), FIRST_DAY + index as u64 * DAY))
            .collect();
        expected.sort_unstable();
        assert_eq!(dated, expected, "every win occurred once, on its own day");
        assert!(
            frame
                .sets
                .iter()
                .all(|set| set.holder().id == told.holder.to_bytes()),
            "the other person's wins are never a set of the holder"
        );
        let cited: Vec<u128> = frame
            .sets
            .iter()
            .flat_map(|set| set.members())
            .flat_map(|member| member.occurrences().iter())
            .map(|occurrence| occurrence.memory_id)
            .collect();
        assert!(
            !cited.contains(&told.rival_source.raw()),
            "the other person's win is never a member"
        );
    });
}

/// When the memory at `index` says it was said, as a conversation records it:
/// a calendar time to the minute with no zone, a week apart each, long before
/// any memory was ingested.
fn said_at(index: usize) -> CreatedAt {
    let civil = CivilDateTime::new(2026, 1, 1 + 7 * index as u8, 13, 56, 0, 0).unwrap();
    CreatedAt::new(TimePoint::Civil(civil), TimePrecision::Minute, None).unwrap()
}

/// `said_at(index)` read as UTC.
fn said_at_utc(index: usize) -> u64 {
    FIRST_DAY + index as u64 * 7 * DAY + (13 * 60 + 56) * 60_000_000_000
}

#[test]
fn a_set_occurrence_is_dated_by_when_its_memory_happened_not_when_it_was_ingested() {
    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let space = corpus.0.space;
        // The last telling's memory names no time.
        let tellings = [
            "Harbor Open 0",
            "Harbor Open 1",
            "Harbor Open 2",
            "Harbor Open 0",
            "Harbor Open 1",
        ];
        let undated = tellings.len() - 1;
        let sources: Vec<MemoryId> = tellings
            .iter()
            .enumerate()
            .map(|(index, thing)| {
                corpus.seed(&format!("{HOLDER} won the {thing}!"), 100 + index as u64)
            })
            .collect();
        let db = redb::Database::open(corpus.0.paths.records()).unwrap();
        let txn = corpus.0.graph_txn(&db, corpus.0.space);
        {
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            for (index, source) in sources.iter().enumerate().take(undated) {
                let row = memories.get(source.to_be_bytes()).unwrap().unwrap().value();
                let row = corpus.0.with_created_at(row, Some(said_at(index)));
                MemoryVersion::write_head(&txn, &mut memories, &row).unwrap();
            }
        }
        let won = Corpus::predicate(&txn, corpus.scope(space), WON);
        let tournament = class(&corpus, &txn, "tournament");
        let holder = corpus.entity(&txn, space, HOLDER, sources[0]);
        let mut things: Vec<(&str, EntityId)> = Vec::new();
        let mut ingested = Vec::new();
        for (source, thing) in sources.iter().zip(tellings) {
            corpus.mention(&txn, holder, *source, HOLDER);
            let entity = match things.iter().find(|(name, _)| *name == thing) {
                Some((_, entity)) => *entity,
                None => {
                    let entity = corpus.entity(&txn, space, thing, *source);
                    tag(&corpus, &txn, entity, tournament);
                    things.push((thing, entity));
                    entity
                }
            };
            let recorded_at = Corpus::source(&txn, *source).ingested_at;
            ingested.push(recorded_at);
            let mut statement = Corpus::statement(holder, won, *source, "", recorded_at, None);
            statement.object = StatementObject::Entity(entity);
            corpus.insert(&txn, &statement, *source);
        }
        corpus.0.publish(txn, corpus.0.space);
        drop(db);

        let frame = corpus.recall_checked(how_many_won(2), None).await.unwrap();
        let set = set_of(&frame, holder, SetReadingKindWire::Class, "tournament")
            .expect("the plural answer type binds the tournament class for the holder");
        assert_eq!(set.total(), 3);
        let mut dated: Vec<(u128, Option<u64>)> = set
            .members()
            .iter()
            .flat_map(|member| member.occurrences().iter())
            .map(|occurrence| (occurrence.memory_id, occurrence.at_unix_nanos))
            .collect();
        dated.sort_unstable();
        let mut expected: Vec<(u128, Option<u64>)> = sources
            .iter()
            .enumerate()
            .map(|(index, source)| (source.raw(), (index < undated).then(|| said_at_utc(index))))
            .collect();
        expected.sort_unstable();
        assert_eq!(
            dated, expected,
            "each telling is dated by when its memory was said, read as UTC; the win retold \
             three weeks later is a second occurrence; a memory naming no time is undated"
        );
        assert!(
            dated
                .iter()
                .filter_map(|(_, at)| *at)
                .all(|at| ingested.iter().all(|ingested_at| at != *ingested_at)),
            "no occurrence carries an ingest time"
        );
    });
}

#[test]
fn forgetting_the_memory_that_told_one_win_drops_that_win_from_the_set() {
    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let told = tournaments(&corpus);

        corpus.hard_forget(told.sources[4]);

        let frame = corpus.recall_checked(how_many_won(3), None).await.unwrap();
        let set = set_of(&frame, told.holder, SetReadingKindWire::Class, "tournament")
            .expect("the remaining wins are still a set");
        assert_eq!(set.total() as usize, WINS - 1);
        assert_eq!(set.truncation(), None);
        let mut remaining = told.tournaments.clone();
        remaining.remove(4);
        assert_eq!(member_values(set), sorted_ids(&remaining));
        assert!(set
            .members()
            .iter()
            .flat_map(|member| member.occurrences().iter())
            .all(|occurrence| occurrence.memory_id != told.sources[4].raw()));
    });
}

#[test]
fn a_holders_superseded_value_is_listed_as_superseded_beside_its_current_successor() {
    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let space = corpus.0.space;
        let earlier_source = corpus.seed("Avery North works in receiving.", 1);
        let later_source = corpus.seed("Avery North moved to shipping.", 2);
        let db = redb::Database::open(corpus.0.paths.records()).unwrap();
        let txn = corpus.0.graph_txn(&db, corpus.0.space);
        let assignment = predicate_intern(
            &txn,
            DeclScope::space("facts", corpus.scope(space).space_id_bytes),
            "assignment",
            Some(StatementKind::Fact),
            ObjectConstraint::ANY,
            1,
            "",
            true,
            1,
        )
        .unwrap();
        let holder = corpus.entity(&txn, space, NAME, earlier_source);
        corpus.mention(&txn, holder, later_source, NAME);
        let mut earlier =
            Corpus::statement(holder, assignment, earlier_source, "receiving", 2, None);
        earlier.valid_from_unix_nanos = Some(2);
        let mut later = Corpus::statement(holder, assignment, later_source, "shipping", 4, None);
        later.valid_from_unix_nanos = Some(4);
        corpus.insert(&txn, &earlier, earlier_source);
        corpus.insert(&txn, &later, later_source);
        corpus.0.publish(txn, corpus.0.space);
        drop(db);

        let frame = corpus
            .recall_checked(request("Avery North assignment", ""), None)
            .await
            .unwrap();
        let set = set_of(&frame, holder, SetReadingKindWire::Relation, "assignment")
            .expect("a holder's two values under one relation are a set");
        assert_eq!(set.total(), 2);
        let mut currencies: Vec<(String, ClaimCurrencyWire)> = set
            .members()
            .iter()
            .map(|member| {
                let ClaimValueWire::Literal { text } = &member.claim().value else {
                    panic!("an assignment is a literal");
                };
                (text.clone(), member.claim().currency)
            })
            .collect();
        currencies.sort_by(|left, right| left.0.cmp(&right.0));
        assert_eq!(
            currencies,
            [
                ("receiving".to_owned(), ClaimCurrencyWire::Superseded),
                ("shipping".to_owned(), ClaimCurrencyWire::Current),
            ]
        );
    });
}

/// Velk's tournaments and two championship entities, each the same thing as
/// one of his first two wins; merged into those wins when `merged`.
fn championships(merged: bool) -> (Corpus, Tournaments) {
    let corpus = Corpus::new();
    let told = tournaments(&corpus);
    let space = corpus.0.space;
    let source = corpus.seed("The Harbor Opens are championships too.", 300);
    let db = redb::Database::open(corpus.0.paths.records()).unwrap();
    let txn = corpus.0.graph_txn(&db, space);
    let championship = class(&corpus, &txn, "championship");
    for (index, survivor) in told.tournaments[..2].iter().enumerate() {
        let alias = corpus.entity(&txn, space, &format!("Harbor Championship {index}"), source);
        tag(&corpus, &txn, alias, championship);
        if merged {
            merge_entity(
                &txn,
                *survivor,
                alias,
                0.99,
                "same tournament".into(),
                MergeActor::Space([1; 16]),
                brain_metadata::entity::merge::MergeAuthority::Reviewer,
                3_600,
                corpus.0.ingested_at + DAY,
            )
            .unwrap();
        }
    }
    corpus.0.publish(txn, space);
    drop(db);
    (corpus, told)
}

#[test]
fn merging_an_entity_into_a_holders_win_lists_the_win_under_the_merged_entitys_class() {
    run_in_glommio(|| async {
        let ask = || RecallRequest {
            max_results: 3,
            ..request(&format!("How many championships has {HOLDER} won?"), "")
        };

        let (unmerged, told) = championships(false);
        let before = unmerged.recall_checked(ask(), None).await.unwrap();
        assert!(
            set_of(
                &before,
                told.holder,
                SetReadingKindWire::Class,
                "championship"
            )
            .is_none(),
            "no win of the holder is a championship before the merge, so that span is relaxed"
        );
        let relaxed = set_of(&before, told.holder, SetReadingKindWire::Relation, WON)
            .expect("the wins are still the holder's set");
        assert_eq!(relaxed.total() as usize, WINS);
        assert!(relaxed.spans().iter().any(|span| span.relaxed
            && span
                .readings
                .iter()
                .any(|reading| reading.label == "championship")));

        let (merged, told) = championships(true);
        let after = merged.recall_checked(ask(), None).await.unwrap();
        let set = set_of(
            &after,
            told.holder,
            SetReadingKindWire::Class,
            "championship",
        )
        .expect("the survivors carry the merged entities' class");
        assert_eq!(set.total(), 2, "only the wins that are championships");
        assert_eq!(member_values(set), sorted_ids(&told.tournaments[..2]));
    });
}

#[test]
fn a_holder_with_hundreds_of_values_gets_every_one_with_an_exact_total_and_an_unchanged_page() {
    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let space = corpus.0.space;
        let members = 400;
        let sources: Vec<MemoryId> = (0..4)
            .map(|index| corpus.seed(&format!("He listed interests, part {index}."), 42))
            .collect();
        let db = redb::Database::open(corpus.0.paths.records()).unwrap();
        let txn = corpus.0.graph_txn(&db, corpus.0.space);
        let predicate = Corpus::predicate(&txn, corpus.scope(space), RELATION);
        let holder = corpus.entity(&txn, space, NAME, sources[0]);
        for (index, source) in sources.iter().enumerate() {
            corpus.mention(&txn, holder, *source, NAME);
            for member in (index..members).step_by(sources.len()) {
                corpus.fact(&txn, holder, predicate, *source, &format!("topic {member}"));
            }
        }
        corpus.0.publish(txn, corpus.0.space);
        drop(db);

        let max_results = 3;
        let frame = corpus
            .recall_checked(
                RecallRequest {
                    max_results,
                    ..request(QUESTION, "")
                },
                None,
            )
            .await
            .unwrap();
        let set = set_of(&frame, holder, SetReadingKindWire::Relation, RELATION)
            .expect("a holder's many values are a set");
        assert_eq!(set.truncation(), None);
        assert_eq!(set.total() as usize, members, "the total is exact");
        assert_eq!(set.members().len(), members, "no count caps the listing");

        let ranked: BTreeSet<u128> = multihop(&frame)
            .ranks
            .iter()
            .flat_map(|section| &section.rows)
            .filter(|rank| rank.raw_rank.is_some())
            .map(|rank| rank.memory_id)
            .collect();
        assert!(frame.memories.len() <= max_results as usize);
        assert!(
            frame
                .memories
                .iter()
                .all(|hit| ranked.contains(&hit.memory_id)),
            "every hit is one the lanes ranked; no set occurrence is admitted as a hit"
        );
    });
}

#[test]
fn a_holder_with_several_values_gets_a_set_and_a_holder_with_one_gets_none_in_any_language() {
    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let space = corpus.0.space;
        let drugs = ["Metformin", "Ramipril", "Atorvastatin"];
        let sources: Vec<MemoryId> = drugs
            .iter()
            .map(|drug| corpus.seed(&format!("Frau Weber wurde {drug} verschrieben."), 7))
            .collect();
        let single = corpus.seed("Herr Braun wurde Ibuprofen verschrieben.", 8);
        let db = redb::Database::open(corpus.0.paths.records()).unwrap();
        let txn = corpus.0.graph_txn(&db, corpus.0.space);
        let prescribed = Corpus::predicate(&txn, corpus.scope(space), "verschrieben");
        let weber = corpus.entity(&txn, space, "Frau Weber", sources[0]);
        for (drug, source) in drugs.iter().zip(&sources) {
            corpus.mention(&txn, weber, *source, "Frau Weber");
            corpus.fact(&txn, weber, prescribed, *source, drug);
        }
        let braun = corpus.entity(&txn, space, "Herr Braun", single);
        corpus.mention(&txn, braun, single, "Herr Braun");
        corpus.fact(&txn, braun, prescribed, single, "Ibuprofen");
        corpus.0.publish(txn, corpus.0.space);
        drop(db);

        let frame = corpus
            .recall_checked(
                request("Welche Medikamente wurden Frau Weber verschrieben?", ""),
                None,
            )
            .await
            .unwrap();
        let set = set_of(&frame, weber, SetReadingKindWire::Relation, "verschrieben")
            .expect("a holder's several values under the bound relation are a set");
        assert_eq!(set.total(), 3);
        assert_eq!(set.members().len(), 3);

        let frame = corpus
            .recall_checked(
                request("Welche Medikamente wurden Herr Braun verschrieben?", ""),
                None,
            )
            .await
            .unwrap();
        assert!(
            frame.sets.is_empty(),
            "a holder's one value is an answer, not a set"
        );
    });
}
