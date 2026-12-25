use std::collections::BTreeSet;

use proptest::prelude::*;
use redb::{Database, ReadableDatabase, ReadableMultimapTable};

use super::*;
use crate::space_stats::StatementWriteTransaction;
use crate::tables::lexical_postings::{LexicalTermKey, LEXICAL_KEY_ID_LEN, LEXICAL_TERM_KEY_LEN};

type TermPoint = (MemoryId, TermDigest);
type Deltas = BTreeMap<TermPoint, GenerationTermDelta>;

fn in_memory_db() -> Database {
    Database::builder()
        .create_with_backend(redb::backends::InMemoryBackend::new())
        .unwrap()
}

fn point(memory: u8, term: u8) -> TermPoint {
    let key = LexicalTermKey {
        id: [0; LEXICAL_KEY_ID_LEN],
        material: zeroize::Zeroizing::new([7; LEXICAL_TERM_KEY_LEN]),
    };
    (
        MemoryId::from_raw(u128::from(memory)),
        key.digest(&format!("term{term}")),
    )
}

fn apply(db: &Database, lsn: u64, deltas: &Deltas) -> GenerationTermApply {
    let txn = db.begin_write().unwrap();
    let outcome = apply_generation_term_deltas(&txn, Lsn(lsn), deltas).unwrap();
    txn.commit().unwrap();
    outcome
}

#[derive(Debug, Eq, PartialEq)]
struct Snapshot {
    frontier: Lsn,
    points: BTreeMap<PointKey, PointValue>,
    forward: BTreeSet<PointKey>,
    inverted: BTreeSet<PointKey>,
    frequencies: BTreeMap<TermKey, u64>,
}

impl Snapshot {
    fn read(db: &Database) -> Self {
        let txn = db.begin_read().unwrap();
        let points = txn
            .open_table(POINTS)
            .unwrap()
            .iter()
            .unwrap()
            .map(|row| {
                let (key, value) = row.unwrap();
                (key.value(), value.value())
            })
            .collect();
        let mut forward = BTreeSet::new();
        for row in txn.open_multimap_table(FORWARD).unwrap().iter().unwrap() {
            let (memory, terms) = row.unwrap();
            forward.extend(terms.map(|term| (memory.value(), term.unwrap().value())));
        }
        let mut inverted = BTreeSet::new();
        for row in txn.open_multimap_table(INVERTED).unwrap().iter().unwrap() {
            let (term, memories) = row.unwrap();
            inverted.extend(memories.map(|memory| (memory.unwrap().value(), term.value())));
        }
        let frequencies = txn
            .open_table(FREQUENCIES)
            .unwrap()
            .iter()
            .unwrap()
            .map(|row| {
                let (key, value) = row.unwrap();
                (key.value(), value.value())
            })
            .collect();
        Self {
            frontier: generation_term_frontier(&txn).unwrap(),
            points,
            forward,
            inverted,
            frequencies,
        }
    }

    fn recount(lsn: u64, counts: impl IntoIterator<Item = (TermPoint, PointValue)>) -> Self {
        let mut points = BTreeMap::new();
        let mut frequencies = BTreeMap::new();
        for ((memory, term), counts) in counts {
            if counts != (false, 0) {
                points.insert((memory.to_be_bytes(), *term.as_bytes()), counts);
                *frequencies.entry(*term.as_bytes()).or_insert(0) += 1;
            }
        }
        let memberships: BTreeSet<_> = points.keys().copied().collect();
        Self {
            frontier: Lsn(lsn),
            points,
            forward: memberships.clone(),
            inverted: memberships,
            frequencies,
        }
    }
}

fn count(contributors: &BTreeSet<u8>) -> PointValue {
    // Slot zero is base text. Each other slot represents one distinct fact.
    let base = contributors.contains(&0);
    (base, contributors.len() as u32 - u32::from(base))
}

proptest! {
    #[test]
    fn generation_term_rows_match_a_recount_after_each_apply(
        batches in proptest::collection::vec(
            proptest::collection::vec((1..5_u8, 0..3_u8, 0..5_u8, any::<bool>()), 0..8),
            1..24,
        ),
    ) {
        let db = in_memory_db();
        let mut model: BTreeMap<TermPoint, BTreeSet<u8>> = BTreeMap::new();
        for (batch, edits) in batches.into_iter().enumerate() {
            let lsn = batch as u64 + 1;
            let mut before = BTreeMap::new();
            for (memory, term, contributor, present) in edits {
                let point = point(memory, term);
                let contributors = model.entry(point).or_default();
                before.entry(point).or_insert_with(|| count(contributors));
                if present {
                    contributors.insert(contributor);
                } else {
                    contributors.remove(&contributor);
                }
            }
            let deltas = before.into_iter().map(|(point, (old_base, old_facts))| {
                let (base, facts) = count(&model[&point]);
                let delta = GenerationTermDelta::new(
                    (old_base != base).then_some(base),
                    i64::from(facts) - i64::from(old_facts),
                );
                (point, delta)
            }).collect();
            prop_assert_eq!(apply(&db, lsn, &deltas), GenerationTermApply::Applied);
            prop_assert_eq!(Snapshot::read(&db), Snapshot::recount(lsn, model.iter()
                .map(|(&point, contributors)| (point, count(contributors)))));
        }
    }
}

#[test]
fn replay_of_a_covered_generation_term_frontier_preserves_every_row() {
    let db = in_memory_db();
    assert_eq!(
        generation_term_frontier(&db.begin_read().unwrap()).unwrap(),
        Lsn::ZERO
    );
    let point = point(1, 0);
    let deltas = BTreeMap::from([(point, GenerationTermDelta::new(Some(true), 2))]);
    let frontier = 2;
    assert_eq!(apply(&db, frontier, &deltas), GenerationTermApply::Applied);
    let expected = Snapshot::recount(frontier, [(point, (true, 2))]);
    for already_covered in [frontier, frontier - 1] {
        let outcome = apply(&db, already_covered, &deltas);
        assert_eq!(Snapshot::read(&db), expected);
        assert_eq!(outcome, GenerationTermApply::AlreadyCovered);
    }
}

#[test]
fn generation_term_recovery_matches_the_records_commit_boundary() {
    const CHILD_PATH: &str = "BRAIN_TEST_GENERATION_TERM_CRASH_PATH";
    const CHILD_AFTER_COMMIT: &str = "BRAIN_TEST_GENERATION_TERM_CRASH_AFTER_COMMIT";
    const RECORD: TableDefinition<(), u64> = TableDefinition::new("fixture_records_applied");
    // A distinctive exit status identifies a child that reached the crash boundary.
    const EXIT_AT_BOUNDARY: i32 = 42;
    let old = point(1, 0);
    let added = point(2, 0);
    let deltas = BTreeMap::from([
        (old, GenerationTermDelta::new(None, -1)),
        (added, GenerationTermDelta::new(Some(true), 2)),
    ]);
    let stage = |txn: &WriteTransaction| {
        txn.open_table(RECORD).unwrap().insert((), 2).unwrap();
        apply_generation_term_deltas(txn, Lsn(2), &deltas).unwrap()
    };
    if let Some(path) = std::env::var_os(CHILD_PATH) {
        let db = Database::open(path).unwrap();
        let txn = StatementWriteTransaction::begin(&db, None).unwrap();
        assert_eq!(stage(&txn), GenerationTermApply::Applied);
        if std::env::var_os(CHILD_AFTER_COMMIT).is_some() {
            txn.commit().unwrap();
        }
        std::process::exit(EXIT_AT_BOUNDARY);
    }

    let before = Snapshot::recount(1, [(old, (false, 1))]);
    let after = Snapshot::recount(2, [(added, (true, 2))]);
    for committed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("records.redb");
        {
            let db = Database::create(&path).unwrap();
            let txn = db.begin_write().unwrap();
            txn.open_table(RECORD).unwrap().insert((), 1).unwrap();
            apply_generation_term_deltas(
                &txn,
                Lsn(1),
                &BTreeMap::from([(old, GenerationTermDelta::new(None, 1))]),
            )
            .unwrap();
            txn.commit().unwrap();
        }
        let (_, module) = module_path!().split_once("::").unwrap();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .arg("--exact")
            .arg(format!(
                "{module}::generation_term_recovery_matches_the_records_commit_boundary"
            ))
            .env(CHILD_PATH, &path)
            .env_remove(CHILD_AFTER_COMMIT);
        if committed {
            child.env(CHILD_AFTER_COMMIT, "1");
        }
        assert_eq!(child.status().unwrap().code(), Some(EXIT_AT_BOUNDARY));

        let db = Database::open(&path).unwrap();
        assert_eq!(
            &Snapshot::read(&db),
            if committed { &after } else { &before },
            "reopen after child exit with committed={committed}",
        );
        let read = db.begin_read().unwrap();
        let records_lsn = read
            .open_table(RECORD)
            .unwrap()
            .get(())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(generation_term_frontier(&read).unwrap(), Lsn(records_lsn));
        drop(read);

        let replay = StatementWriteTransaction::begin(&db, None).unwrap();
        let outcome = stage(&replay);
        replay.commit().unwrap();
        assert_eq!(
            outcome,
            if committed {
                GenerationTermApply::AlreadyCovered
            } else {
                GenerationTermApply::Applied
            }
        );
        assert_eq!(Snapshot::read(&db), after);
    }
}

#[test]
fn generation_term_frequency_changes_once_per_memory_union_crossing() {
    let db = in_memory_db();
    let first = point(1, 0);
    let second = point(2, 0);
    // The same term gains two holders, then its first holder moves from base
    // to facts and back before the holders leave.
    let steps = [
        (first, Some(true), 0, 1),
        (second, None, 1, 2),
        (first, None, 2, 2),
        (first, Some(false), 0, 2),
        (first, Some(true), -2, 2),
        (first, Some(false), 0, 1),
        (second, None, -1, 0),
    ];
    let term = first.1.as_bytes();
    for (index, (point, base, facts, holders)) in steps.into_iter().enumerate() {
        let delta = GenerationTermDelta::new(base, facts);
        apply(&db, index as u64 + 1, &BTreeMap::from([(point, delta)]));
        let snapshot = Snapshot::read(&db);
        assert_eq!(
            snapshot.frequencies.get(term).copied(),
            (holders != 0).then_some(holders)
        );
        assert_eq!(snapshot.forward.len() as u64, holders);
        assert_eq!(snapshot.inverted, snapshot.forward);
    }
}

#[test]
fn generation_term_fact_counts_refuse_overflow_and_underflow() {
    let db = in_memory_db();
    let populated = point(1, 0);
    let empty = point(2, 0);
    apply(
        &db,
        1,
        &BTreeMap::from([(
            populated,
            GenerationTermDelta::new(None, i64::from(u32::MAX)),
        )]),
    );
    let snapshot = Snapshot::recount(1, [(populated, (false, u32::MAX))]);
    for (point, facts) in [(populated, 1), (empty, i64::MIN)] {
        let txn = db.begin_write().unwrap();
        let deltas = BTreeMap::from([(point, GenerationTermDelta::new(None, facts))]);
        let result = apply_generation_term_deltas(&txn, Lsn(2), &deltas);
        if facts > 0 {
            assert!(matches!(
                result,
                Err(GenerationTermError::FactCountOverflow)
            ));
        } else {
            assert!(matches!(
                result,
                Err(GenerationTermError::FactCountUnderflow)
            ));
        }
        txn.abort().unwrap();
        assert_eq!(Snapshot::read(&db), snapshot);
    }
}

#[test]
fn generation_term_document_frequency_refuses_overflow_and_underflow() {
    let db = in_memory_db();
    let populated = point(1, 0);
    let empty = point(2, 0);
    apply(
        &db,
        1,
        &BTreeMap::from([(populated, GenerationTermDelta::new(None, 1))]),
    );
    let term = populated.1.as_bytes();
    for (stored, point, facts) in [(u64::MAX, empty, 1), (0, populated, -1)] {
        let txn = db.begin_write().unwrap();
        txn.open_table(FREQUENCIES)
            .unwrap()
            .insert(term, stored)
            .unwrap();
        let deltas = BTreeMap::from([(point, GenerationTermDelta::new(None, facts))]);
        let result = apply_generation_term_deltas(&txn, Lsn(2), &deltas);
        if facts > 0 {
            assert!(matches!(
                result,
                Err(GenerationTermError::DocumentFrequencyOverflow)
            ));
        } else {
            assert!(matches!(
                result,
                Err(GenerationTermError::DocumentFrequencyUnderflow)
            ));
        }
        txn.abort().unwrap();
        assert_eq!(
            Snapshot::read(&db),
            Snapshot::recount(1, [(populated, (false, 1))])
        );
    }
}
