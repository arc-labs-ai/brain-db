//! A single-valued `(subject, predicate)` cell holding two current claims
//! from two supersession chains of equal version: every read surface answers
//! it deterministically, and a write that wins over both continues exactly
//! one of the chains.
//!
//! No public write path leaves a single-valued cell in this state: the
//! ladder contests or supersedes the second claim, and an entity merge
//! re-resolves the cell it re-keys. The state is built here by writing the
//! rows directly with `write_statement_rows`, the row writer every statement
//! write shares, and publishing them as one graph version, so every
//! secondary index (subject, cell, predicate, chain, sets) holds what it
//! would hold for such rows. Every row cites one live
//! memory in its scope, as every row a listing returns must.
//!
//! Each chain is a root at version 1, superseded by a head at version 2; both
//! heads are current. What each section proves, reading the rows back:
//!
//! - `cell_read`: the cell read and the cell-anchored listing return the same
//!   rows in the same order on every read, displaced half first, each half in
//!   statement-id order; both heads are reported current; no contest is
//!   reported.
//! - `by_subject`: the subject listing and the subject keyset pages return
//!   every row exactly once in a stable order, and the current-only listing
//!   returns both heads.
//! - `history`: each chain's history, from its root or its head, is its own
//!   two rows in version order, never the other chain's; keyset pages tile it.
//! - `sets`: the holder's relation set lists four members, each once, with
//!   both heads current and both roots superseded, the same on every read.
//! - `win`: a higher-tier write wins over both heads; it continues the chain
//!   whose head sorts last in the cell (statement-id order), whichever chain
//!   was written first. The other chain ends at a head whose `superseded_by`
//!   names a row outside its own history.

use brain_core::nodes::statement::EvidenceSpan;
use brain_core::{
    Currency, Entity, EntityId, EntityType, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId,
    MemoryKind, Polarity, PredicateId, SessionId, SourceGroup, SpaceId, Statement, StatementId,
    StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
};

use crate::entity::ops::{entity_put_named, normalize_name};
use crate::schema::predicate::predicate_intern;
use crate::sets::{
    read_set, MemberCurrency, MemoryOccurredTimes, OccurredTimeError, RelationSenses, SetQuery,
    SetReadBudget, SetReading, SetSpan, SetView,
};
use crate::statement::{
    statement_cell_read, statement_create_resolved, statement_get, statement_history,
    statement_history_page, statement_list, statement_list_page, statements_contesting,
    write_statement_rows, CellEnding, StatementListFilter, StatementPageExtra,
};
use crate::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use crate::tables::memory::{MemoryMetadata, MemorySubject, MEMORIES_TABLE};
use crate::tables::memory_payload::put_text_self_scoped;
use crate::tables::scope::RowScope;
use crate::MetadataDb;

const T0: u64 = 1_700_000_000_000_000_000;
const DAY: u64 = 86_400_000_000_000;
/// Every read runs here: after every row's record time, inside every open
/// validity window.
const NOW: u64 = T0 + 10 * DAY;
/// How many times each read is repeated to show its answer is stable.
const REPEATS: usize = 3;

fn scope() -> RowScope {
    RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xC5; 16])
}

/// The text of the one live memory every row cites.
const SOURCE_TEXT: &str = "Ada moved";

/// The live, in-scope memory every row cites: a listed row must hold a
/// canonical citation of a live memory in its scope.
fn source_id() -> MemoryId {
    MemoryId::pack(scope().namespace_id, 1, 1)
}

fn put_source(db: &MetadataDb) {
    let wtxn = db.write_txn().unwrap();
    let row = MemoryMetadata::new_active(
        source_id(),
        brain_core::NamespaceId::SYSTEM,
        SpaceId::from(scope().space_id_bytes),
        SessionId::NONE,
        1,
        1,
        Some(MemorySubject::new(FIXTURE_SUBJECT).unwrap()),
        TrustTier::Observed,
        MemoryKind::Episodic,
        [0; 16],
        0.5,
        SOURCE_TEXT.len() as u32,
        T0,
    );
    wtxn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(source_id().to_be_bytes(), row)
        .unwrap();
    put_text_self_scoped(
        &wtxn,
        Some(&fixture_entity_keys()),
        source_id(),
        SOURCE_TEXT.as_bytes(),
    )
    .unwrap();
    wtxn.commit().unwrap();
}

fn sid(byte: u8) -> StatementId {
    StatementId::from_bytes([byte; 16])
}

fn ids(rows: &[Statement]) -> Vec<StatementId> {
    rows.iter().map(|s| s.id).collect()
}

/// Statement ids in byte order, for comparing sets of ids.
fn sorted(mut ids: Vec<StatementId>) -> Vec<StatementId> {
    ids.sort_by_key(|id| id.to_bytes());
    ids
}

/// Which chain's head carries the higher statement id.
#[derive(Clone, Copy)]
enum HigherHead {
    A,
    B,
}

/// One chain: a root at version 1 and the current head at version 2.
#[derive(Clone, Copy)]
struct Chain {
    root: StatementId,
    head: StatementId,
}

struct TwoChains {
    _dir: tempfile::TempDir,
    db: MetadataDb,
    subject: EntityId,
    predicate: PredicateId,
    a: Chain,
    b: Chain,
}

impl TwoChains {
    /// The four rows in statement-id order.
    fn all_by_id(&self) -> Vec<StatementId> {
        sorted(vec![self.a.root, self.a.head, self.b.root, self.b.head])
    }

    /// The cell's displaced half, then its current half, each in id order —
    /// the cell index's key order.
    fn cell_order(&self) -> Vec<StatementId> {
        let mut order = sorted(vec![self.a.root, self.b.root]);
        order.extend(self.heads_by_id());
        order
    }

    fn heads_by_id(&self) -> Vec<StatementId> {
        sorted(vec![self.a.head, self.b.head])
    }
}

/// Build the two-chain cell. Chain A is always written first; `higher`
/// decides which chain's head sorts last by statement id. The roots sort
/// below both heads.
fn two_chains(higher: HigherHead) -> TwoChains {
    let dir = tempfile::tempdir().unwrap();
    let db =
        crate::test_support::open_fixture_store(dir.path().join("md.redb"), scope().namespace_id);
    put_source(&db);
    let subject = EntityId::new();
    {
        let wtxn = db.write_txn().unwrap();
        entity_put_named(
            &wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            scope(),
            &Entity::new_active(
                subject,
                EntityType::PERSON_ID,
                "Ada".into(),
                normalize_name("Ada"),
                T0,
            ),
            Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::NONE,
            MemoryId::from_raw(1),
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
    }
    // A stateful predicate is single-valued.
    let predicate = {
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            "home_city",
            Some(StatementKind::Fact),
            /* object: Value */ 2,
            /* schema_version */ 1,
            "",
            /* stateful */ true,
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    };

    let (a, b) = match higher {
        HigherHead::B => (
            Chain {
                root: sid(0x10),
                head: sid(0x30),
            },
            Chain {
                root: sid(0x20),
                head: sid(0x40),
            },
        ),
        HigherHead::A => (
            Chain {
                root: sid(0x10),
                head: sid(0x40),
            },
            Chain {
                root: sid(0x20),
                head: sid(0x30),
            },
        ),
    };

    let wtxn = crate::test_support::FixtureGraphWrite::begin(&db, scope(), T0);
    wtxn.track_memory(source_id());
    for (chain, old, new) in [(a, "berlin", "lisbon"), (b, "paris", "madrid")] {
        let root = chain_row(subject, predicate, chain, 1, old);
        let head = chain_row(subject, predicate, chain, 2, new);
        write_statement_rows(&wtxn, scope(), SessionId::NONE, &root).unwrap();
        write_statement_rows(&wtxn, scope(), SessionId::NONE, &head).unwrap();
    }
    {
        let mut rows = wtxn.open_statement_rows_mut().unwrap();
        for id in [a.root, a.head, b.root, b.head] {
            let id_bytes = id.to_bytes();
            let mut row = rows.get(id_bytes).unwrap().unwrap().value();
            row.extend_canonical_citations(&[
                EvidenceSpan::whole(source_id(), SOURCE_TEXT).unwrap()
            ]);
            rows.put_graph_row(&id_bytes, &row).unwrap();
        }
    }
    wtxn.publish();

    TwoChains {
        _dir: dir,
        db,
        subject,
        predicate,
        a,
        b,
    }
}

/// Version 1 is the chain's root, superseded by its head; version 2 is the
/// current head.
fn chain_row(
    subject: EntityId,
    predicate: PredicateId,
    chain: Chain,
    version: u32,
    value: &str,
) -> Statement {
    let id = if version == 1 { chain.root } else { chain.head };
    let recorded = T0 + u64::from(version - 1) * DAY;
    let mut s = Statement::new_root(
        id,
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text(value.into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::inline_from_slice(&[EvidenceEntry {
            memory_id: source_id(),
            source_group: SourceGroup::from_group_id(1),
            confidence_milli: 0,
            timestamp_unix_nanos: recorded,
            extractor_id: ExtractorId::default(),
        }]),
        ExtractorId::from(0),
        recorded,
        1,
    );
    s.is_stateful = true;
    s.chain_root = chain.root;
    s.version = version;
    if version == 1 {
        s.superseded_by = Some(chain.head);
        s.currency = Currency::Superseded;
        s.record_invalidated_at_unix_nanos = Some(T0 + DAY);
        s.state_since_unix_nanos = T0 + DAY;
    } else {
        s.supersedes = Some(chain.root);
    }
    s
}

fn load(db: &MetadataDb, id: StatementId) -> Statement {
    let rtxn = db.read_txn().unwrap();
    statement_get(&rtxn, id).unwrap().expect("row on record")
}

/// Memories whose sources name no time.
struct Undated;

impl MemoryOccurredTimes for Undated {
    fn occurred_at(&mut self, _: MemoryId) -> Result<Option<u64>, OccurredTimeError> {
        Ok(None)
    }
}

fn relation_set(db: &MetadataDb, holder: EntityId, predicate: PredicateId) -> SetView {
    let senses = RelationSenses::new(&[predicate]).unwrap();
    let span = SetSpan::new(vec![SetReading::Relation(senses)]).unwrap();
    let query = SetQuery::new(holder, vec![span]).unwrap();
    let rtxn = db.read_txn().unwrap();
    let mut budget = SetReadBudget::new(None);
    read_set(&rtxn, scope(), &query, NOW, &mut budget, &mut Undated).unwrap()
}

/// `(statement, currency)` per member, in the order the read listed them.
fn set_members(view: &SetView) -> Vec<(StatementId, MemberCurrency)> {
    view.members()
        .iter()
        .map(|m| (m.statement, m.currency))
        .collect()
}

fn chain_history(db: &MetadataDb, anchor: StatementId) -> Vec<StatementId> {
    let rtxn = db.read_txn().unwrap();
    ids(&statement_history(&rtxn, scope(), anchor).unwrap())
}

mod cell_read {
    use super::*;

    #[test]
    fn a_cell_with_two_equal_version_current_claims_reads_the_same_rows_in_index_order() {
        let fx = two_chains(HigherHead::B);
        let rtxn = fx.db.read_txn().unwrap();
        let first = statement_cell_read(&rtxn, scope(), fx.subject, fx.predicate, 0).unwrap();
        assert_eq!(ids(&first.claims), fx.cell_order());
        assert_eq!(first.index_rows_visited, 4);
        assert!(!first.truncated);
        assert!(first.exists());
        for _ in 0..REPEATS {
            let again = statement_cell_read(&rtxn, scope(), fx.subject, fx.predicate, 0).unwrap();
            assert_eq!(ids(&again.claims), ids(&first.claims));
        }
    }

    #[test]
    fn both_equal_version_heads_are_reported_current_in_id_order() {
        let fx = two_chains(HigherHead::A);
        let rtxn = fx.db.read_txn().unwrap();
        let read = statement_cell_read(&rtxn, scope(), fx.subject, fx.predicate, 0).unwrap();
        let current: Vec<StatementId> = read.current(NOW).map(|s| s.id).collect();
        assert_eq!(current, fx.heads_by_id());
        for s in read.current(NOW) {
            assert_eq!(s.version, 2);
            assert_eq!(s.currency, Currency::Current);
        }
    }

    #[test]
    fn the_cell_anchored_listing_agrees_with_the_cell_read() {
        let fx = two_chains(HigherHead::B);
        let rtxn = fx.db.read_txn().unwrap();
        let every = StatementListFilter {
            subject: Some(fx.subject),
            predicate: Some(fx.predicate),
            ..Default::default()
        };
        let current_only = StatementListFilter {
            current_only: true,
            ..every.clone()
        };
        for _ in 0..REPEATS {
            assert_eq!(
                ids(&statement_list(&rtxn, scope(), &every).unwrap()),
                fx.cell_order()
            );
            assert_eq!(
                ids(&statement_list(&rtxn, scope(), &current_only).unwrap()),
                fx.heads_by_id()
            );
        }
    }

    #[test]
    fn two_current_claims_written_directly_open_no_contest() {
        let fx = two_chains(HigherHead::B);
        let rtxn = fx.db.read_txn().unwrap();
        assert!(
            statements_contesting(&rtxn, scope(), fx.subject, fx.predicate)
                .unwrap()
                .is_empty()
        );
    }
}

mod by_subject {
    use super::*;

    #[test]
    fn the_subject_listing_returns_every_row_once_in_a_stable_order() {
        let fx = two_chains(HigherHead::A);
        let rtxn = fx.db.read_txn().unwrap();
        let filter = StatementListFilter {
            subject: Some(fx.subject),
            ..Default::default()
        };
        let first = ids(&statement_list(&rtxn, scope(), &filter).unwrap());
        // by_subject keys on (kind, predicate, is_current, id): the displaced
        // half first, then the current half, each in id order.
        assert_eq!(first, fx.cell_order());
        for _ in 0..REPEATS {
            assert_eq!(
                ids(&statement_list(&rtxn, scope(), &filter).unwrap()),
                first
            );
        }
        let current_only = StatementListFilter {
            current_only: true,
            ..filter
        };
        assert_eq!(
            ids(&statement_list(&rtxn, scope(), &current_only).unwrap()),
            fx.heads_by_id()
        );
    }

    #[test]
    fn subject_keyset_pages_of_one_tile_every_row_exactly_once_in_id_order() {
        let fx = two_chains(HigherHead::B);
        let rtxn = fx.db.read_txn().unwrap();
        let filter = StatementListFilter {
            subject: Some(fx.subject),
            ..Default::default()
        };
        let extra = StatementPageExtra::default();
        for _ in 0..REPEATS {
            let mut seen = Vec::new();
            let mut after = None;
            loop {
                let page = statement_list_page(&rtxn, scope(), &filter, &extra, after, 1).unwrap();
                seen.extend(ids(&page.rows));
                if !page.has_more {
                    break;
                }
                after = page.last;
                assert!(seen.len() <= 4, "the pages never end");
            }
            assert_eq!(seen, fx.all_by_id());
        }
    }
}

mod history {
    use super::*;

    #[test]
    fn each_chain_history_is_its_own_two_rows_from_its_root_or_its_head() {
        let fx = two_chains(HigherHead::B);
        for chain in [fx.a, fx.b] {
            let expected = vec![chain.root, chain.head];
            for _ in 0..REPEATS {
                assert_eq!(chain_history(&fx.db, chain.root), expected);
                assert_eq!(chain_history(&fx.db, chain.head), expected);
            }
            let rtxn = fx.db.read_txn().unwrap();
            let versions: Vec<u32> = statement_history(&rtxn, scope(), chain.head)
                .unwrap()
                .iter()
                .map(|s| s.version)
                .collect();
            assert_eq!(versions, vec![1, 2]);
        }
    }

    #[test]
    fn history_pages_of_one_tile_each_chain_and_never_cross_into_the_other() {
        let fx = two_chains(HigherHead::A);
        let rtxn = fx.db.read_txn().unwrap();
        for chain in [fx.a, fx.b] {
            let mut seen = Vec::new();
            let mut after = None;
            loop {
                let page = statement_history_page(&rtxn, scope(), chain.head, after, 1).unwrap();
                assert_eq!(page.total, 2);
                assert_eq!(page.chain_root, chain.root.to_bytes());
                seen.extend(ids(&page.rows));
                if !page.has_more {
                    break;
                }
                after = page.last_statement_id;
                assert!(seen.len() <= 2, "the pages never end");
            }
            assert_eq!(seen, vec![chain.root, chain.head]);
        }
    }
}

mod sets {
    use super::*;

    #[test]
    fn the_holders_relation_set_lists_each_claim_once_with_both_heads_current() {
        let fx = two_chains(HigherHead::B);
        let first = set_members(&relation_set(&fx.db, fx.subject, fx.predicate));
        assert_eq!(first.len(), 4, "four distinct values, one member each");
        let mut current: Vec<StatementId> = first
            .iter()
            .filter(|(_, c)| *c == MemberCurrency::Current)
            .map(|(id, _)| *id)
            .collect();
        current = sorted(current);
        assert_eq!(current, fx.heads_by_id());
        let superseded = sorted(
            first
                .iter()
                .filter(|(_, c)| *c == MemberCurrency::Superseded)
                .map(|(id, _)| *id)
                .collect(),
        );
        assert_eq!(superseded, sorted(vec![fx.a.root, fx.b.root]));
        for _ in 0..REPEATS {
            assert_eq!(
                set_members(&relation_set(&fx.db, fx.subject, fx.predicate)),
                first
            );
        }
    }
}

mod win {
    use super::*;

    /// Write a higher-tier claim that wins over both heads.
    fn win_over_both(fx: &TwoChains) -> (Statement, CellEnding) {
        let at = T0 + 3 * DAY;
        let mut incoming = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(fx.subject),
            fx.predicate,
            StatementObject::Value(StatementValue::Text("rome".into())),
            Polarity::Affirmed,
            TrustTier::Asserted,
            WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            at,
            1,
        );
        incoming.is_stateful = true;
        let wtxn = crate::test_support::FixtureGraphWrite::begin(&fx.db, scope(), at);
        let ending =
            statement_create_resolved(&wtxn, scope(), SessionId::NONE, &incoming, at).unwrap();
        wtxn.publish();
        (incoming, ending)
    }

    /// Today's behaviour (BRN-769): the winner continues the chain whose head
    /// sorts last in the cell, because the cell loads in statement-id order
    /// and a version tie keeps the last maximum. The other chain ends where it
    /// stands: its head names the winner in `superseded_by`, and the winner is
    /// not in that chain's history.
    fn assert_win_continues(fx: &TwoChains, continued: Chain, ended: Chain) {
        let (incoming, ending) = win_over_both(fx);
        let CellEnding::Won {
            superseded,
            chain_root,
        } = ending
        else {
            panic!("a higher-tier claim must win over both heads, got {ending:?}");
        };
        assert_eq!(sorted(superseded), fx.heads_by_id());
        assert_eq!(chain_root, continued.root);

        let winner = load(&fx.db, incoming.id);
        assert_eq!(winner.chain_root, continued.root);
        assert_eq!(winner.version, 3);
        assert_eq!(winner.supersedes, Some(continued.head));
        assert_eq!(winner.currency, Currency::Current);

        for head in [continued.head, ended.head] {
            let row = load(&fx.db, head);
            assert_eq!(row.currency, Currency::Superseded);
            assert_eq!(row.superseded_by, Some(incoming.id));
        }

        assert_eq!(
            chain_history(&fx.db, continued.root),
            vec![continued.root, continued.head, incoming.id]
        );
        assert_eq!(
            chain_history(&fx.db, incoming.id),
            vec![continued.root, continued.head, incoming.id]
        );
        let ended_history = chain_history(&fx.db, ended.root);
        assert_eq!(ended_history, vec![ended.root, ended.head]);
        assert!(
            !ended_history.contains(&incoming.id),
            "the ended chain's head points outside its own history",
        );

        let rtxn = fx.db.read_txn().unwrap();
        let read = statement_cell_read(&rtxn, scope(), fx.subject, fx.predicate, 0).unwrap();
        let current: Vec<StatementId> = read.current(NOW).map(|s| s.id).collect();
        assert_eq!(current, vec![incoming.id], "one answer after the win");
        let current_only = StatementListFilter {
            subject: Some(fx.subject),
            current_only: true,
            ..Default::default()
        };
        assert_eq!(
            ids(&statement_list(&rtxn, scope(), &current_only).unwrap()),
            vec![incoming.id]
        );
        drop(rtxn);

        let members = set_members(&relation_set(&fx.db, fx.subject, fx.predicate));
        assert_eq!(members.len(), 5);
        let current_members: Vec<StatementId> = members
            .iter()
            .filter(|(_, c)| *c == MemberCurrency::Current)
            .map(|(id, _)| *id)
            .collect();
        assert_eq!(current_members, vec![incoming.id]);
    }

    #[test]
    fn a_win_over_two_equal_version_heads_continues_the_chain_whose_head_sorts_last() {
        let fx = two_chains(HigherHead::B);
        let (continued, ended) = (fx.b, fx.a);
        assert_win_continues(&fx, continued, ended);
    }

    #[test]
    fn the_continued_chain_follows_id_order_not_write_order() {
        let fx = two_chains(HigherHead::A);
        let (continued, ended) = (fx.a, fx.b);
        assert_win_continues(&fx, continued, ended);
    }
}
