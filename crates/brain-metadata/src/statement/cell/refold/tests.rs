use brain_core::derivation_order::OriginKey;
use brain_core::{
    Entity, EntityId, EntityType, EvidenceRef, ExtractorId, Polarity, PredicateId, SessionId,
    Statement, StatementId, StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier,
    WriterChannel,
};
use proptest::prelude::*;
use redb::{ReadableTable, ReadableTableMetadata};

use crate::entity::ops::{entity_put_named, normalize_name};
use crate::schema::predicate::predicate_intern;
use crate::statement::cell_log::{cell_claims, CellOrder, CELL_LOG_TABLE};
use crate::statement::crud::statement_create_ordered;
use crate::statement::resolve::CellEnding;
use crate::tables::contradiction::{contest_index_key, STATEMENT_CONTRADICTION_AUDIT_TABLE};
use crate::tables::scope::RowScope;
use crate::tables::statement::{OpenStatementRows, StatementMetadata};

const T0: u64 = 1_700_000_000_000_000_000;
const DAY: u64 = 86_400_000_000_000;
const SUBJECT: [u8; 16] = [0x51; 16];

fn scope() -> RowScope {
    RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
}

/// A store holding one person and one single-valued predicate, the same in
/// every store this module opens.
fn store() -> (tempfile::TempDir, crate::MetadataDb, EntityId, PredicateId) {
    let dir = tempfile::tempdir().unwrap();
    let db =
        crate::test_support::open_fixture_store(dir.path().join("md.redb"), scope().namespace_id);
    let subject = EntityId::from_bytes(SUBJECT);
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
        brain_core::MemoryId::from_raw(1),
        T0,
    )
    .unwrap();
    let predicate = predicate_intern(
        &wtxn,
        crate::tables::scope::DeclScope::base("test"),
        "team",
        Some(StatementKind::Fact),
        2,
        1,
        "",
        true,
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    (dir, db, subject, predicate)
}

fn claim(
    predicate: PredicateId,
    value: &str,
    tier: TrustTier,
    polarity: Polarity,
    valid_from: Option<u64>,
) -> Statement {
    let mut s = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(EntityId::from_bytes(SUBJECT)),
        predicate,
        StatementObject::Value(StatementValue::Text(value.into())),
        polarity,
        tier,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::default(),
        ExtractorId::from(0),
        T0,
        1,
    );
    s.valid_from_unix_nanos = valid_from;
    s
}

/// Apply the claim derived from the write at `origin`, at that write's time.
fn apply(db: &crate::MetadataDb, s: &Statement, origin: u64) -> CellEnding {
    let wtxn = db.statement_write_txn().unwrap();
    let ending = statement_create_ordered(
        &wtxn,
        scope(),
        SessionId::NONE,
        s,
        CellOrder::Origin {
            claim: OriginKey::new(origin).unwrap().claim(0),
            at_unix_nanos: T0 + origin,
            citations: &[],
        },
    )
    .unwrap();
    wtxn.commit().unwrap();
    ending
}

fn row(db: &crate::MetadataDb, id: StatementId) -> Option<StatementMetadata> {
    let rtxn = db.read_txn().unwrap();
    let found = rtxn
        .open_statement_rows()
        .unwrap()
        .get(&id.to_bytes())
        .unwrap()
        .map(|g| g.value());
    found
}

/// The cell's claims in origin order, and its contest row: detection time,
/// audit id and members.
type CellState = (
    Vec<([u8; 16], Standing)>,
    Option<(u64, [u8; 16], Vec<[u8; 16]>)>,
);

/// Where one claim of the cell stands.
#[derive(Debug, PartialEq)]
enum Standing {
    /// Evidence for another claim.
    Folded { into: [u8; 16] },
    /// A row of its own, with every field a verdict writes.
    Row {
        currency: u8,
        superseded_by: Option<[u8; 16]>,
        supersedes: Option<[u8; 16]>,
        chain_root: [u8; 16],
        version: u32,
        valid_to: Option<u64>,
        state_since: u64,
        record_invalidated_at: Option<u64>,
        confidence: u32,
    },
}

/// The cell as its claims and its contest row describe it, claim by claim in
/// origin order.
fn cell(db: &crate::MetadataDb, subject: EntityId, predicate: PredicateId) -> CellState {
    let wtxn = db.statement_write_txn().unwrap();
    let claims = cell_claims(&wtxn, scope(), subject, predicate).unwrap();
    drop(wtxn);
    let standings = claims
        .iter()
        .map(|logged| {
            let id = logged.statement_id();
            let standing = match logged.folded_into() {
                Some(into) => Standing::Folded {
                    into: into.to_bytes(),
                },
                None => {
                    let m = row(db, id).expect("a claim that is not folded has a row");
                    Standing::Row {
                        currency: m.currency,
                        superseded_by: m.superseded_by_bytes,
                        supersedes: m.supersedes_bytes,
                        chain_root: m.chain_root_bytes,
                        version: m.version,
                        valid_to: m.valid_to_unix_nanos,
                        state_since: m.state_since_unix_nanos,
                        record_invalidated_at: m.record_invalidated_at_unix_nanos,
                        confidence: m.confidence.to_bits(),
                    }
                }
            };
            (id.to_bytes(), standing)
        })
        .collect();
    let rtxn = db.read_txn().unwrap();
    let contest = rtxn
        .open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)
        .ok()
        .and_then(|t| {
            t.get(&contest_index_key(scope(), subject, predicate))
                .unwrap()
                .map(|g| g.value())
        })
        .map(|row| {
            (
                row.detected_at_unix_nanos,
                row.audit_id_bytes,
                row.contradicting_statement_ids,
            )
        });
    (standings, contest)
}

/// Apply `claims` (indexed by origin - 1) in `order` and return the cell.
fn settle_in(
    claims: &[Statement],
    order: &[usize],
) -> (tempfile::TempDir, crate::MetadataDb, CellState) {
    let (dir, db, subject, predicate) = store();
    for &i in order {
        assert_eq!(claims[i].predicate, predicate);
        apply(&db, &claims[i], i as u64 + 1);
    }
    let state = cell(&db, subject, predicate);
    (dir, db, state)
}

fn in_order(n: usize) -> Vec<usize> {
    (0..n).collect()
}

fn predicate() -> PredicateId {
    let (_dir, _db, _, predicate) = store();
    predicate
}

#[test]
fn a_later_value_committed_first_is_still_superseded_by_origin_order() {
    let p = predicate();
    let earlier = claim(p, "payments", TrustTier::Observed, Polarity::Affirmed, None);
    let later = claim(
        p,
        "engineering",
        TrustTier::Asserted,
        Polarity::Affirmed,
        Some(T0 + DAY),
    );
    let claims = [earlier.clone(), later.clone()];
    let (_a, _, strict) = settle_in(&claims, &in_order(2));
    let (_b, db, reversed) = settle_in(&claims, &[1, 0]);
    assert_eq!(reversed, strict);

    let displaced = row(&db, earlier.id).unwrap();
    let winner = row(&db, later.id).unwrap();
    assert_eq!(displaced.superseded_by_bytes, Some(later.id.to_bytes()));
    assert_eq!(
        displaced.valid_to_unix_nanos,
        Some(T0 + DAY),
        "the earlier value closes where the later one starts"
    );
    assert_eq!(winner.chain_root_bytes, displaced.chain_root_bytes);
    assert_eq!(winner.version, displaced.version + 1);
    assert_eq!(winner.supersedes_bytes, Some(earlier.id.to_bytes()));
    assert!(winner.is_current() && !displaced.is_current());
}

#[test]
fn a_late_earlier_claim_refolds_a_contested_cell_like_strict_order() {
    let p = predicate();
    let claims = [
        claim(p, "yes", TrustTier::Asserted, Polarity::Affirmed, None),
        claim(p, "yes", TrustTier::Observed, Polarity::Denied, None),
        claim(p, "yes", TrustTier::Observed, Polarity::Affirmed, None),
    ];
    let (_a, _, strict) = settle_in(&claims, &in_order(3));
    let (_b, _, late) = settle_in(&claims, &[1, 2, 0]);
    assert_eq!(late, strict);
    let (_, audit, members) = strict.1.expect("the denial opens a contest");
    assert_eq!(
        members,
        claims.iter().map(|c| c.id.to_bytes()).collect::<Vec<_>>(),
        "the contest names its claims in origin order"
    );
    assert_eq!(
        audit,
        crate::statement::resolve::contest_audit_id(
            EntityId::from_bytes(SUBJECT),
            p,
            claims[1].id,
            T0 + 2,
        )
        .to_bytes(),
        "the contest is the one the denial opened"
    );
}

#[test]
fn a_contest_stays_open_whichever_order_its_claims_arrive() {
    let p = predicate();
    let claims = [
        claim(p, "yes", TrustTier::Asserted, Polarity::Affirmed, None),
        claim(p, "yes", TrustTier::Observed, Polarity::Denied, None),
        claim(p, "no", TrustTier::Curated, Polarity::Affirmed, None),
    ];
    let (_a, _, strict) = settle_in(&claims, &in_order(3));
    for order in [[0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
        let (_b, _, settled) = settle_in(&claims, &order);
        assert_eq!(settled, strict, "arrival order {order:?}");
        assert_eq!(
            settled.1.as_ref().map(|(_, _, members)| members.len()),
            Some(3),
            "every claim stays in the contest"
        );
    }
}

#[test]
fn a_re_assertion_folds_into_the_earliest_origin_whichever_commits_first() {
    let p = predicate();
    let first = claim(p, "payments", TrustTier::Observed, Polarity::Affirmed, None);
    let again = claim(p, "payments", TrustTier::Observed, Polarity::Affirmed, None);
    let claims = [first.clone(), again.clone()];
    let (_a, _, strict) = settle_in(&claims, &in_order(2));
    let (_b, db, reversed) = settle_in(&claims, &[1, 0]);
    assert_eq!(reversed, strict);
    assert_eq!(
        strict.0[1].1,
        Standing::Folded {
            into: first.id.to_bytes()
        }
    );
    assert!(row(&db, first.id).unwrap().is_current());
    let kept = row(&db, again.id).expect("the re-assertion committed first keeps its row");
    assert!(!kept.is_current());
    assert_eq!(kept.superseded_by_bytes, Some(first.id.to_bytes()));

    let rtxn = db.read_txn().unwrap();
    let log = rtxn.open_table(CELL_LOG_TABLE).unwrap();
    assert_eq!(log.len().unwrap(), 2);
    // A logged claim is its key, the claim's statement row as the
    // statements table archives it, and the entry's own fixed fields (the
    // settle time and the claim it folded into): the log never carries more
    // than the row it logs.
    let key_width = <crate::statement::cell_log::CellLogKey as redb::Value>::fixed_width()
        .expect("a cell-log key is fixed width");
    let entry_fields = std::mem::size_of::<crate::statement::cell_log::ArchivedCellLogEntry>()
        - std::mem::size_of::<crate::tables::statement::ArchivedStatementMetadata>();
    for entry in log.iter().unwrap() {
        let (key, value) = entry.unwrap();
        let value = value.value();
        let bytes = <crate::statement::cell_log::CellLogKey as redb::Value>::as_bytes(&key.value())
            .len()
            + <crate::statement::cell_log::CellLogEntry as redb::Value>::as_bytes(&value).len();
        let row = rkyv::to_bytes::<rkyv::rancor::Error>(&value.entered)
            .unwrap()
            .len();
        let bound = key_width + row + entry_fields;
        assert!(
            bytes <= bound,
            "a logged claim takes {bytes} bytes: key {key_width} + row {row} + entry fields {entry_fields} = {bound}"
        );
    }
}

fn arb_claim(p: PredicateId) -> impl Strategy<Value = Statement> {
    (
        prop::sample::select(vec!["payments", "engineering"]),
        prop::sample::select(vec![
            TrustTier::Observed,
            TrustTier::Asserted,
            TrustTier::Curated,
        ]),
        prop::bool::weighted(0.2),
        prop::option::of(0u64..3),
    )
        .prop_map(move |(value, tier, denied, from)| {
            claim(
                p,
                value,
                tier,
                if denied {
                    Polarity::Denied
                } else {
                    Polarity::Affirmed
                },
                from.map(|days| T0 + days * DAY),
            )
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn any_arrival_order_settles_a_cell_like_origin_order(
        (claims, order) in prop::collection::vec(arb_claim(predicate()), 2..6)
            .prop_flat_map(|claims| {
                let n = claims.len();
                (Just(claims), Just(in_order(n)).prop_shuffle())
            })
    ) {
        let (_a, _, strict) = settle_in(&claims, &in_order(claims.len()));
        let (_b, _, shuffled) = settle_in(&claims, &order);
        prop_assert_eq!(shuffled, strict, "arrival order {:?}", order);
    }
}
