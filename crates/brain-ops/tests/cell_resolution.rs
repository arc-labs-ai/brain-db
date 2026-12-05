//! Resolution reads the cell index, never the candidate set.
//!
//! Every test here asserts the MECHANISM rather than the answer, because the
//! answers are reachable by the wrong path and that is the bug this file
//! exists to catch:
//!
//!   - a cell read **addresses** a cell, so it visits one index row per claim
//!     in that cell and not one per claim of the subject. `index_rows_visited`
//!     is measured by the read, and the subject walk is measured beside it so
//!     the contrast is a number and not a comment;
//!   - `EMPTY` names **why**. A cell that never existed and a cell whose
//!     claims are all displaced are different answers, and a test that let
//!     both answer the same way would pass while the distinction §5b exists
//!     for was gone;
//!   - a resolution names the **deciding rung**, so a regression that reaches
//!     the right shape by the wrong route still fails;
//!   - a lapsed lease is **not current** although its stored state still reads
//!     `Current` and the index's `is_current` bit is still set. Time
//!     eligibility is computed at read and never stored (**I7**).

#![cfg(target_os = "linux")]

use redb::ReadableTable;
use std::sync::Arc;

use brain_core::{Currency, EntityId, KindCardinality, PredicateId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::api_keys::bits;
use brain_metadata::statement::resolve::currency_to_byte;
use brain_metadata::tables::contradiction::{
    contradiction_outcome, ContradictionAudit, STATEMENT_CONTRADICTION_AUDIT_TABLE,
};
use brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
use brain_metadata::tables::statement::{StatementMetadata, STATEMENTS_TABLE};
use brain_metadata::{MetadataDb, RowScope, StatementListFilter};
use brain_ops::resolution::{read_declared_cell, resolve_cell};
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, OpsContext, RealWriterHandle, RequestCaller};
use brain_planner::executor::context::FixtureKeySources;
use brain_planner::resolution::{
    DeclaredCell, DisplacingState, EmptyReason, Shape, ShapeOutcome, Want,
};
use brain_planner::{ExecutorContext, SharedMetadataDb, WriterHandle};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    EntityCreateRequest, EntityCreateResponse, EvidenceRefWire, StatementCreateRequest,
    StatementCreateResponse, StatementKindWire, StatementListRequest, StatementObjectWire,
    StatementValueWire,
};

/// `Person`, seeded by `MetadataDb::open`.
const PERSON_TYPE_ID: u32 = 1;
/// The writing subject. `FixtureKeySources` admits this subject and no other,
/// so a mention sealed under any other id is refused exactly as in production.
const TEST_USER: [u8; 16] = FIXTURE_SUBJECT.to_bytes();

/// Well inside the past, so a `valid_to` here has lapsed at any read instant
/// this test can run at.
const LONG_AGO: u64 = 1_000_000_000_000_000_000;
/// Still in the past, and after [`LONG_AGO`].
const A_WHILE_AGO: u64 = 1_400_000_000_000_000_000;
/// Far enough ahead that a claim starting here is a plan at every read
/// instant this test can run at.
const FAR_FUTURE: u64 = 4_000_000_000_000_000_000;

struct NopDispatcher;

impl Dispatcher for NopDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}

struct Fixture {
    _dir: tempfile::TempDir,
    /// The store the write lands in: the caller namespace's own database.
    tenant: SharedMetadataDb,
    ctx: OpsContext,
}

impl Fixture {
    fn scope(&self) -> RowScope {
        RowScope::new(
            self.ctx.executor.caller_namespace,
            self.ctx.executor.caller_space,
        )
    }
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let metadata: SharedMetadataDb =
        Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
    // ONE resolver, shared by the writer and the executor: two over one shard
    // root would each open the same per-namespace file and redb refuses the
    // second open.
    let stores = brain_planner::executor::context::NamespaceStores::new(
        metadata.clone(),
        dir.path().to_path_buf(),
    )
    .with_key_sources(Arc::new(FixtureKeySources));
    let writer = Arc::new(RealWriterHandle::new(stores.clone(), hnsw_writer));
    let executor = ExecutorContext::new(
        Arc::new(NopDispatcher) as Arc<dyn Dispatcher>,
        shared,
        stores,
        writer as Arc<dyn WriterHandle>,
    );
    let tenant = executor.tenant_store().unwrap();
    let ctx = brain_ops::test_support::ops_context_for_tests(executor, dir.path());
    Fixture {
        _dir: dir,
        tenant,
        ctx,
    }
}

fn caller(permissions: u32) -> RequestCaller {
    RequestCaller::from_scope(
        SpaceId::default(),
        [0u8; 16],
        TEST_USER,
        String::new(),
        permissions,
    )
}

async fn create_entity(ctx: &OpsContext, rid: u8, name: &str) -> [u8; 16] {
    let out = dispatch(
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: PERSON_TYPE_ID,
            canonical_name: name.to_string(),
            aliases: Vec::new(),
            attributes_blob: Vec::new(),
            session_id: 0,
            request_id: [rid; 16],
            act_as: None,
        }),
        caller(bits::FULL),
        ctx,
    )
    .await
    .expect("entity_create");
    match single_body(out) {
        ResponseBody::EntityCreate(EntityCreateResponse { entity_id, .. }) => entity_id,
        other => panic!("expected EntityCreate, got {other:?}"),
    }
}

#[allow(clippy::too_many_arguments)]
async fn create_statement(
    ctx: &OpsContext,
    rid: u8,
    subject: [u8; 16],
    predicate: &str,
    kind: StatementKindWire,
    value: &str,
    valid_from: u64,
    valid_to: u64,
) -> [u8; 16] {
    let out = dispatch(
        RequestBody::StatementCreate(StatementCreateRequest {
            kind,
            subject,
            predicate: predicate.to_string(),
            object: StatementObjectWire::Value(StatementValueWire::Text(value.to_string())),
            confidence: 0.9,
            evidence: EvidenceRefWire::Inline(Vec::new()),
            extractor_id: 0,
            valid_from_unix_nanos: valid_from,
            valid_to_unix_nanos: valid_to,
            event_at_unix_nanos: 0,
            schema_version: 0,
            session_id: 0,
            request_id: [rid; 16],
            act_as: None,
        }),
        caller(bits::FULL),
        ctx,
    )
    .await
    .expect("statement_create");
    match single_body(out) {
        ResponseBody::StatementCreate(StatementCreateResponse { statement_id, .. }) => statement_id,
        other => panic!("expected StatementCreate, got {other:?}"),
    }
}

fn read_row(metadata: &SharedMetadataDb, id: [u8; 16]) -> StatementMetadata {
    let rtxn = metadata.read_txn().unwrap();
    let t = rtxn.open_table(STATEMENTS_TABLE).unwrap();
    let guard = t.get(&id).unwrap().expect("row present");
    guard.value()
}

fn write_row(metadata: &SharedMetadataDb, row: &StatementMetadata) {
    let wtxn = metadata.write_txn().unwrap();
    {
        let mut t = wtxn.open_table(STATEMENTS_TABLE).unwrap();
        t.insert(&row.statement_id_bytes, row).unwrap();
    }
    wtxn.commit().unwrap();
}

/// The cell a statement sits in, taken off its own stored row. The caller
/// declares `(subject, predicate)` by id; this is how a test learns the
/// `PredicateId` the qname interned to.
fn cell_of(metadata: &SharedMetadataDb, id: [u8; 16]) -> DeclaredCell {
    let row = read_row(metadata, id);
    DeclaredCell::new(
        EntityId::from(row.subject_entity_bytes),
        PredicateId::from(row.predicate_id),
    )
}

/// Open a contest over `cell` naming `ids`, as §6c's durable contest row.
fn open_contest(
    metadata: &SharedMetadataDb,
    scope: brain_metadata::RowScope,
    cell: DeclaredCell,
    ids: &[[u8; 16]],
) {
    let wtxn = metadata.write_txn().unwrap();
    {
        let mut t = wtxn
            .open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)
            .unwrap();
        // The contest row is scoped: the same cell contested in two spaces is
        // two disagreements, and one key for both would have each close the
        // other.
        t.insert(
            &brain_metadata::tables::contradiction::contest_index_key(
                scope,
                cell.subject,
                cell.predicate,
            ),
            &ContradictionAudit {
                audit_id_bytes: [0xC0; 16],
                subject_bytes: cell.subject.to_bytes(),
                predicate_id: cell.predicate.raw(),
                contradicting_statement_ids: ids.to_vec(),
                detected_at_unix_nanos: A_WHILE_AGO,
                resolved_at_unix_nanos: None,
                outcome: contradiction_outcome::PENDING,
            },
        )
        .unwrap();
    }
    wtxn.commit().unwrap();
}

/// Displace a claim the way a supersession does: the stored state says so and
/// the pointer says so.
fn displace(metadata: &SharedMetadataDb, loser: [u8; 16], winner: [u8; 16]) {
    let mut row = read_row(metadata, loser);
    row.currency = currency_to_byte(Currency::Superseded);
    row.superseded_by_bytes = Some(winner);
    row.is_current = 0;
    write_row(metadata, &row);
}

/// Resolve `cell` for `want`, at `now`.
fn resolve_at(
    fix: &Fixture,
    cell: DeclaredCell,
    want: Want,
    now: u64,
) -> brain_planner::resolution::Answer {
    let rtxn = fix.tenant.read_txn().unwrap();
    let reading = read_declared_cell(&rtxn, fix.scope(), cell).expect("cell read");
    resolve_cell(&reading, want, &[], None, now).expect("resolve")
}

fn now() -> u64 {
    brain_ops::clock::now_unix_nanos()
}

/// A cell read ADDRESSES a cell: it visits one index row per claim in that
/// cell, whatever else the subject has said.
///
/// The subject walk is measured in the same test rather than described,
/// because the two reads return the same row and the only observable
/// difference is how far each one ranged. A key order that put kind above
/// predicate would still answer correctly here and would fail on the count,
/// which is the regression this guards.
#[test]
fn a_cell_read_visits_one_index_row_and_a_subject_walk_visits_one_per_predicate() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "ada").await;
        let lives_in = create_statement(
            &fix.ctx,
            2,
            subject,
            "test:lives_in",
            StatementKindWire::Fact,
            "berlin",
            A_WHILE_AGO,
            0,
        )
        .await;
        create_statement(
            &fix.ctx,
            3,
            subject,
            "test:works_at",
            StatementKindWire::Fact,
            "acme",
            A_WHILE_AGO,
            0,
        )
        .await;
        create_statement(
            &fix.ctx,
            4,
            subject,
            "test:born_in",
            StatementKindWire::Fact,
            "lisbon",
            A_WHILE_AGO,
            0,
        )
        .await;

        let cell = cell_of(&fix.tenant, lives_in);
        let rtxn = fix.tenant.read_txn().unwrap();
        let reading = read_declared_cell(&rtxn, fix.scope(), cell).expect("cell read");

        assert_eq!(
            reading.index_rows_visited, 1,
            "a cell read must range the declared cell's own membership and nothing else"
        );
        assert_eq!(reading.claims.len(), 1, "the cell holds one claim");

        // The same subject, walked instead of addressed. Three predicates,
        // three index rows — which is the cost a declared cell avoids, stated
        // as a measurement.
        let (_rows, access) = brain_metadata::statement::list::statement_list_accessed(
            &rtxn,
            fix.scope(),
            &StatementListFilter {
                subject: Some(cell.subject),
                predicate: None,
                kind: None,
                current_only: false,
                min_confidence: None,
                limit: 0,
            },
        )
        .expect("subject walk");
        assert_eq!(
            access.index,
            brain_metadata::statement::list::ListIndex::Subject
        );
        assert_eq!(
            access.index_rows_visited, 3,
            "the subject walk visits one row per predicate, which is what the cell read does not"
        );
        assert!(
            reading.index_rows_visited < access.index_rows_visited,
            "if these are equal the read is not addressing the cell"
        );
    });
}

/// `EMPTY` is read from the cell index, and it names WHY.
///
/// A cell that never existed carries no state; a cell whose claims are all
/// displaced carries the **I7** state that emptied it. The test fails if both
/// answer the same way, because a caller that cannot tell them apart has lost
/// the only thing `EMPTY` is for.
#[test]
fn empty_distinguishes_a_cell_that_never_existed_from_one_whose_claims_are_displaced() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "ada").await;
        let winner = create_statement(
            &fix.ctx,
            2,
            subject,
            "test:lives_in",
            StatementKindWire::Fact,
            "berlin",
            A_WHILE_AGO,
            0,
        )
        .await;
        let loser = create_statement(
            &fix.ctx,
            3,
            subject,
            "test:lives_in",
            StatementKindWire::Fact,
            "lisbon",
            LONG_AGO,
            0,
        )
        .await;
        // Both claims displaced: the cell exists and holds nothing current.
        displace(&fix.tenant, loser, winner);
        displace(&fix.tenant, winner, loser);

        let emptied = cell_of(&fix.tenant, winner);
        let emptied_answer = resolve_at(&fix, emptied, Want::Singular, now());

        // A cell nothing was ever claimed in. Same subject, a predicate no
        // write touched — so the difference is the cell and not the subject.
        let absent = DeclaredCell::new(emptied.subject, PredicateId::from(u32::MAX));
        let absent_answer = resolve_at(&fix, absent, Want::Singular, now());

        assert_eq!(
            emptied_answer.shape,
            Shape::Empty(EmptyReason::State(Currency::Superseded)),
            "an emptied cell must name the state that emptied it"
        );
        assert_eq!(
            absent_answer.shape,
            Shape::Empty(EmptyReason::NoSuchCell),
            "a cell that never existed must name no state"
        );
        assert_ne!(
            emptied_answer.shape, absent_answer.shape,
            "nothing is known and nothing is current are different answers"
        );
    });
}

/// A lapsed lease is not current although its stored state still says
/// `Current` and the cell index's `is_current` bit is still set.
///
/// Both halves are asserted. Without the stored-state assertion the test
/// would also pass against an implementation that stored a seventh state,
/// which **I7** forbids: time eligibility is computed at read, never stored,
/// and that is why the sweep only materialises what the read already decided.
#[test]
fn a_lapsed_lease_is_not_current_although_its_stored_state_still_says_current() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "ada").await;
        let lease = create_statement(
            &fix.ctx,
            2,
            subject,
            "test:leases",
            StatementKindWire::Fact,
            "flat 3",
            LONG_AGO,
            A_WHILE_AGO,
        )
        .await;

        // The stored row is untouched: believed, not superseded, not
        // tombstoned, and carrying the index's current bit.
        let row = read_row(&fix.tenant, lease);
        assert_eq!(
            brain_metadata::statement::resolve::currency_from_byte(row.currency),
            Some(Currency::Current),
            "the stored state must still read Current — time is not a state"
        );
        assert_eq!(row.is_current, 1, "the index pre-filter bit is still set");
        assert_eq!(row.superseded_by_bytes, None);
        assert!(!row.is_tombstoned());

        let cell = cell_of(&fix.tenant, lease);
        let answer = resolve_at(&fix, cell, Want::Singular, now());

        assert_eq!(
            answer.shape,
            Shape::Empty(EmptyReason::NotInForce),
            "a lapsed lease is EMPTY for TIME, which is neither a state nor a missing cell"
        );
        assert_ne!(answer.shape, Shape::Empty(EmptyReason::NoSuchCell));
        assert_ne!(
            answer.shape,
            Shape::Empty(EmptyReason::State(Currency::Current))
        );

        // Read at an instant inside the lease and the same row is the answer,
        // which is what makes the exclusion above time and not state.
        let in_force = resolve_at(&fix, cell, Want::Singular, LONG_AGO + 1);
        assert!(
            matches!(in_force.shape, Shape::Singular(_)),
            "inside its window the same stored row is the answer: {:?}",
            in_force.shape
        );
    });
}

/// A plan whose time has not arrived is `EMPTY` for time too, and for the
/// same reason: a future `valid_from` is not a state.
#[test]
fn a_future_plan_is_empty_for_time_and_not_for_a_state() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "ada").await;
        let plan = create_statement(
            &fix.ctx,
            2,
            subject,
            "test:will_live_in",
            StatementKindWire::Fact,
            "oslo",
            FAR_FUTURE,
            0,
        )
        .await;
        let cell = cell_of(&fix.tenant, plan);

        assert_eq!(
            resolve_at(&fix, cell, Want::Singular, now()).shape,
            Shape::Empty(EmptyReason::NotInForce),
            "a plan is not current, and no stored state says so"
        );
        assert!(
            matches!(
                resolve_at(&fix, cell, Want::Singular, FAR_FUTURE + 1).shape,
                Shape::Singular(_)
            ),
            "once its window opens the same stored row is the answer"
        );
    });
}

/// A resolution names the rung that decided it, so a regression reaching the
/// right shape by the wrong route still fails.
///
/// Four asks over three cell states. Asserting the shape alone would let an
/// implementation that honoured nothing and displaced everything pass.
#[test]
fn a_resolution_names_the_deciding_rung_and_not_only_the_answer() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "ada").await;
        let live = create_statement(
            &fix.ctx,
            2,
            subject,
            "test:lives_in",
            StatementKindWire::Fact,
            "berlin",
            A_WHILE_AGO,
            0,
        )
        .await;
        let live_cell = cell_of(&fix.tenant, live);

        // Asked SINGULAR, the cell holds one current claim: honoured.
        let a = resolve_at(&fix, live_cell, Want::Singular, now());
        assert!(matches!(a.shape, Shape::Singular(_)));
        assert_eq!(a.reason.outcome, ShapeOutcome::Honoured);
        assert_eq!(a.reason.declared_cell, Some(live_cell));

        // Asked SET on a cell holding one value: a one-element SET, honoured —
        // not an error and not a displacement.
        let b = resolve_at(&fix, live_cell, Want::Set, now());
        assert!(matches!(b.shape, Shape::Set { ref claims, .. } if claims.len() == 1));
        assert_eq!(b.reason.outcome, ShapeOutcome::Honoured);

        // Asked CONTESTED, the cell holds one current claim: displaced, and
        // the displacing state says which.
        let c = resolve_at(&fix, live_cell, Want::Contested, now());
        assert!(matches!(c.shape, Shape::Singular(_)));
        assert_eq!(
            c.reason.outcome,
            ShapeOutcome::Displaced(DisplacingState::OneCurrentClaim),
            "the state that displaced the ask must name itself"
        );

        // Asked SINGULAR on a lapsed claim: displaced by EMPTY, carrying the
        // reason — so the rung is distinguishable from an emptied cell's.
        let lease = create_statement(
            &fix.ctx,
            3,
            subject,
            "test:leases",
            StatementKindWire::Fact,
            "flat 3",
            LONG_AGO,
            A_WHILE_AGO,
        )
        .await;
        let d = resolve_at(&fix, cell_of(&fix.tenant, lease), Want::Singular, now());
        assert_eq!(
            d.reason.outcome,
            ShapeOutcome::Displaced(DisplacingState::Empty(EmptyReason::NotInForce))
        );
    });
}

/// When the contest index and the cell index disagree, the CONTEST wins.
///
/// A live contest row means the ladder already voided the cell's currency, so
/// a cell index still showing a current row is the stale side. The test proves
/// the contest decided it rather than the cell merely being empty: it asserts
/// the cell read still finds a current claim.
#[test]
fn a_live_contest_wins_over_a_cell_index_that_still_shows_a_current_claim() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "ada").await;
        let one = create_statement(
            &fix.ctx,
            2,
            subject,
            "test:born_in",
            StatementKindWire::Fact,
            "berlin",
            A_WHILE_AGO,
            0,
        )
        .await;
        let two = create_statement(
            &fix.ctx,
            3,
            subject,
            "test:born_in",
            StatementKindWire::Fact,
            "lisbon",
            LONG_AGO,
            0,
        )
        .await;
        let cell = cell_of(&fix.tenant, one);
        open_contest(&fix.tenant, fix.scope(), cell, &[one, two]);

        let rtxn = fix.tenant.read_txn().unwrap();
        let reading = read_declared_cell(&rtxn, fix.scope(), cell).expect("cell read");
        assert!(
            reading.current(now()).next().is_some(),
            "the cell index must still show a current claim, or this test proves nothing \
             about which index won"
        );
        assert_eq!(reading.contesting.len(), 2, "the contest names both claims");

        let answer = resolve_cell(&reading, Want::Singular, &[], None, now()).expect("resolve");
        match &answer.shape {
            Shape::Contested(claims) => assert_eq!(
                claims.len(),
                2,
                "both contesting claims are returned; picking one would be rank deciding truth"
            ),
            other => panic!("the contest must win over the cell index, got {other:?}"),
        }
        assert_eq!(
            answer.reason.outcome,
            ShapeOutcome::Displaced(DisplacingState::Contested)
        );
    });
}

/// Arity comes from the KIND's declared cardinality, and `SINGULAR` requires
/// every row in the cell to agree.
///
/// One disagreeing kind makes the cell a `SET` rather than silently taking one
/// row's arity for the whole cell — a cell holding one single-valued and one
/// set-valued claim cannot be reported as holding at most one value.
#[test]
fn one_disagreeing_kind_makes_the_cell_a_set_rather_than_taking_one_rows_arity() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "ada").await;
        // `Attribute` is single-valued, `Fact` is set-valued, and both land in
        // one cell because kind is a row filter and not part of the address.
        create_statement(
            &fix.ctx,
            2,
            subject,
            "test:nickname",
            StatementKindWire::Attribute,
            "addy",
            A_WHILE_AGO,
            0,
        )
        .await;
        let mixed = create_statement(
            &fix.ctx,
            3,
            subject,
            "test:nickname",
            StatementKindWire::Fact,
            "ada l",
            A_WHILE_AGO,
            0,
        )
        .await;
        let cell = cell_of(&fix.tenant, mixed);

        let rtxn = fix.tenant.read_txn().unwrap();
        let reading = read_declared_cell(&rtxn, fix.scope(), cell).expect("cell read");
        assert_eq!(
            reading.claims.len(),
            2,
            "both kinds are in one cell: kind is a row filter, never a key column"
        );
        assert_eq!(
            reading.cardinality,
            Some(KindCardinality::Set),
            "one set-valued row makes the whole cell set-valued"
        );

        let answer = resolve_cell(&reading, Want::Set, &[], None, now()).expect("resolve");
        assert!(
            matches!(answer.shape, Shape::Set { ref claims, .. } if claims.len() == 2),
            "a cell whose kinds disagree reports the set, got {:?}",
            answer.shape
        );
        assert_eq!(answer.reason.cardinality, Some(KindCardinality::Set));
    });
}

/// Two current claims on a single-valued cell are `CONTESTED` over both.
///
/// **I7** says this never occurs. If the index shows it anyway, picking one
/// would be rank deciding truth, so the answer is the disagreement.
#[test]
fn two_current_claims_on_a_single_valued_cell_are_contested_over_both() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "ada").await;
        let first = create_statement(
            &fix.ctx,
            2,
            subject,
            "test:height",
            StatementKindWire::Attribute,
            "170cm",
            A_WHILE_AGO,
            0,
        )
        .await;
        let second = create_statement(
            &fix.ctx,
            3,
            subject,
            "test:height",
            StatementKindWire::Attribute,
            "171cm",
            A_WHILE_AGO,
            0,
        )
        .await;
        // The write path leaves exactly one of these current on a
        // single-valued kind, which is the state I7 guarantees. What is under
        // test is what a READ does when the index shows the state I7 forbids,
        // so both rows are forced current here.
        //
        // §7 writes the winner's `valid_from` onto the loser as its
        // `valid_to`, so the borrowed end goes too — otherwise the loser is
        // excluded for TIME and the test would prove nothing about arity.
        for id in [first, second] {
            let mut row = read_row(&fix.tenant, id);
            row.currency = currency_to_byte(Currency::Current);
            row.is_current = 1;
            row.superseded_by_bytes = None;
            row.record_invalidated_at_unix_nanos = None;
            row.valid_to_unix_nanos = None;
            write_row(&fix.tenant, &row);
        }

        let cell = cell_of(&fix.tenant, second);
        let rtxn = fix.tenant.read_txn().unwrap();
        let reading = read_declared_cell(&rtxn, fix.scope(), cell).expect("cell read");
        assert_eq!(
            reading.cardinality,
            Some(KindCardinality::Single),
            "Attribute is single-valued, so the cell is"
        );
        assert_eq!(
            reading.current(now()).count(),
            2,
            "the forced state is the one I7 forbids, which is the case under test"
        );

        let answer = resolve_cell(&reading, Want::Singular, &[], None, now()).expect("resolve");
        match &answer.shape {
            Shape::Contested(claims) => assert_eq!(claims.len(), 2),
            other => panic!("expected CONTESTED over both, got {other:?}"),
        }
    });
}

/// STATEMENT_LIST declaring a cell reads currency at the read instant, so it
/// does not report a lapsed lease as current.
///
/// The second half measures the gap rather than describing it: the SAME row,
/// listed with no predicate declared, still comes back under `only_current`,
/// because the subject-anchored page walk answers currency from the stored
/// `is_current` bit and that bit does not carry the validity window. The cell
/// read is what closes it, and this is the number that says so.
#[test]
fn a_declared_cell_refuses_to_report_a_lapsed_lease_as_current() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "ada").await;
        create_statement(
            &fix.ctx,
            2,
            subject,
            "test:leases",
            StatementKindWire::Fact,
            "flat 3",
            LONG_AGO,
            A_WHILE_AGO,
        )
        .await;

        let list = |predicate: &str| StatementListRequest {
            subject,
            predicate: predicate.to_string(),
            kind: 0,
            min_confidence: 0.0,
            time_range_start_unix_nanos: 0,
            time_range_end_unix_nanos: 0,
            only_current: true,
            include_tombstoned: false,
            limit: 50,
            cursor: Vec::new(),
            act_as: None,
        };

        let declared = dispatch(
            RequestBody::StatementList(list("test:leases")),
            caller(bits::FULL),
            &fix.ctx,
        )
        .await
        .expect("statement_list with a declared cell");
        let declared = match single_body(declared) {
            ResponseBody::StatementList(f) => f,
            other => panic!("expected StatementList, got {other:?}"),
        };
        assert_eq!(
            declared.items.len(),
            0,
            "a declared cell computes time eligibility at read, so a lapsed lease is not current"
        );

        let walked = dispatch(
            RequestBody::StatementList(list("")),
            caller(bits::FULL),
            &fix.ctx,
        )
        .await
        .expect("statement_list with no predicate declared");
        let walked = match single_body(walked) {
            ResponseBody::StatementList(f) => f,
            other => panic!("expected StatementList, got {other:?}"),
        };
        assert_eq!(
            walked.items.len(),
            1,
            "the subject walk still answers currency from the stored bit — the gap a declared \
             cell closes, measured rather than asserted"
        );
    });
}

// ---------------------------------------------------------------------------
// The wire's supersession and currency properties, each pinned at the rung
// that decides it.
//
// A single-valued cell's chain rests entirely on rung 3 — WORLD TIME. The
// rung decides only when the two claims carry DISTINCT `valid_from` instants
// and the newer one is not in the future; anything else falls through to rung
// 4 and the cell is contested. Two consequences a caller has to know, and
// which these tests state as assertions rather than as prose:
//
//   - two claims written at ONE world instant — including two with no
//     `valid_from` at all, which is what `valid_from_unix_nanos = 0` means on
//     the wire — do not supersede. Breaking that tie by arrival order would
//     let the record axis decide world truth (§7, §6c), and it would discard
//     the newer claim with no contest row for a resolve to act on;
//   - a `valid_from` in the future of the write is a PLAN (§7a), and rung 3
//     answers `Coexist` for one. So a chain BACKDATES the value it replaces;
//     it never post-dates the value replacing it.
// ---------------------------------------------------------------------------

/// The ladder's verdict for two same-cell claims that differ only in
/// `valid_from`. Equal tiers, one writer channel, a non-volatile
/// single-valued predicate — so rung 3 is the first rung that can decide and
/// the verdict names which rung actually did.
fn world_time_verdict(
    incoming_valid_from: Option<u64>,
    current_valid_from: Option<u64>,
    now: u64,
) -> brain_core::Verdict {
    use brain_core::{
        Cardinality, Claim, NoHierarchy, Polarity, PredicateFacts, StatementObject, StatementValue,
        SubjectRef, TrustTier, WriterChannel,
    };
    let subject = SubjectRef::Entity(EntityId::from_bytes([0x7A; 16]));
    let incoming = StatementObject::Value(StatementValue::Text("berlin".into()));
    let current = StatementObject::Value(StatementValue::Text("lisbon".into()));
    // One channel on both sides. A first-party source correcting its own
    // earlier claim is the commonest write in the system, and rung 3 admits it
    // on channel identity without any delegation.
    let channel = WriterChannel::first_party(1);
    let facts = PredicateFacts {
        cardinality: Cardinality::OneToOne,
        volatile: false,
    };
    brain_core::resolve_claims(
        &Claim {
            subject: &subject,
            object: &incoming,
            polarity: Polarity::Affirmed,
            tier: TrustTier::Asserted,
            valid_from: incoming_valid_from,
            writer: channel,
        },
        &Claim {
            subject: &subject,
            object: &current,
            polarity: Polarity::Affirmed,
            tier: TrustTier::Asserted,
            valid_from: current_valid_from,
            writer: channel,
        },
        &facts,
        &NoHierarchy,
        now,
    )
}

/// A single-valued chain supersedes, and **rung 3 is what decides it**: two
/// past instants, the later one winning on world time.
#[test]
fn an_attribute_chain_supersedes_at_the_world_time_rung() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "priya").await;
        let first = create_statement(
            &fix.ctx,
            2,
            subject,
            "test:home_city",
            StatementKindWire::Attribute,
            "lisbon",
            LONG_AGO,
            0,
        )
        .await;
        let second = create_statement(
            &fix.ctx,
            3,
            subject,
            "test:home_city",
            StatementKindWire::Attribute,
            "berlin",
            A_WHILE_AGO,
            0,
        )
        .await;

        // The rung: a later `valid_from` on one channel is rung 3's own
        // decision, so a regression that superseded by arrival order would
        // reach the same stored state and still fail here.
        let verdict = world_time_verdict(Some(A_WHILE_AGO), Some(LONG_AGO), now());
        assert_eq!(
            verdict.rung,
            brain_core::Rung::WorldTime,
            "the later claim must win on WORLD time, not on record order"
        );
        assert_eq!(
            verdict.outcome,
            brain_core::Outcome::Holds(brain_core::Side::Left)
        );

        // And the stored state the rung produces.
        let older = read_row(&fix.tenant, first);
        assert_eq!(
            older.superseded_by_bytes,
            Some(second),
            "the earlier claim is displaced by the later one"
        );
        assert_eq!(older.is_current, 0);
        let newer = read_row(&fix.tenant, second);
        assert_eq!(newer.is_current, 1);
        assert_eq!(
            newer.chain_root_bytes, first,
            "the chain root is inherited from the claim being replaced"
        );

        let answer = resolve_at(&fix, cell_of(&fix.tenant, second), Want::Singular, now());
        match &answer.shape {
            Shape::Singular(s) => assert_eq!(s.id.to_bytes(), second),
            other => panic!("one current claim is SINGULAR, got {other:?}"),
        }
    });
}

/// Two claims at ONE world instant are a contest, decided at rung 4 — and so
/// are two claims carrying no `valid_from` at all, which is what a wire
/// request with `valid_from_unix_nanos = 0` sends.
///
/// This is the property a test that writes twice at one instant and expects a
/// winner gets wrong: there is no ordering to break the tie with, and breaking
/// it by arrival would let the record axis decide world truth and would lose
/// the newer claim with nothing in the conflict count.
#[test]
fn two_claims_at_one_world_instant_contest_at_the_contest_rung() {
    run_in_glommio(|| async move {
        // Equal instants carry no ordering...
        let equal = world_time_verdict(Some(A_WHILE_AGO), Some(A_WHILE_AGO), now());
        assert_eq!(
            equal.rung,
            brain_core::Rung::Contest,
            "an equal valid_from falls through rung 3 to the contest rung"
        );
        assert_eq!(
            equal.outcome,
            brain_core::Outcome::Contested(brain_core::ContestScope::Cell)
        );
        // ...and neither does an undated pair, which is every wire write that
        // leaves `valid_from_unix_nanos` at 0.
        let undated = world_time_verdict(None, None, now());
        assert_eq!(undated.rung, brain_core::Rung::Contest);
        assert_eq!(
            undated.outcome,
            brain_core::Outcome::Contested(brain_core::ContestScope::Cell)
        );
        // One dated against one open-ended carries no ordering either.
        let half_dated = world_time_verdict(Some(A_WHILE_AGO), None, now());
        assert_eq!(half_dated.rung, brain_core::Rung::Contest);

        // End to end: two undated writes leave no row current, so the cell is
        // not SINGULAR and the disagreement is addressable.
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "priya").await;
        let first = create_statement(
            &fix.ctx,
            2,
            subject,
            "test:home_city",
            StatementKindWire::Attribute,
            "lisbon",
            0,
            0,
        )
        .await;
        let second = create_statement(
            &fix.ctx,
            3,
            subject,
            "test:home_city",
            StatementKindWire::Attribute,
            "berlin",
            0,
            0,
        )
        .await;
        assert_eq!(
            read_row(&fix.tenant, first).superseded_by_bytes,
            None,
            "an undated pair does not supersede, so nothing points at the newer claim"
        );
        assert_eq!(read_row(&fix.tenant, first).is_current, 0);
        assert_eq!(read_row(&fix.tenant, second).is_current, 0);
    });
}

/// A `valid_from` in the future of the write is a plan, and rung 3 answers
/// `Coexist` for one — so a chain **backdates the value it replaces** rather
/// than post-dating the value replacing it.
///
/// Post-dating would retire a fact that is true today and leave the cell with
/// no current member, which is why rung 3 refuses to let a plan supersede.
#[test]
fn a_future_valid_from_coexists_so_a_chain_backdates_what_it_replaces() {
    run_in_glommio(|| async move {
        // The rung: the plan check is rung 3's, and it fires before the
        // instant comparison, so a strictly later `valid_from` still does not
        // win when it is in the future.
        let plan = world_time_verdict(Some(FAR_FUTURE), Some(A_WHILE_AGO), now());
        assert_eq!(
            plan.rung,
            brain_core::Rung::WorldTime,
            "the plan check belongs to the world-time rung"
        );
        assert_eq!(
            plan.outcome,
            brain_core::Outcome::Coexist,
            "a plan is stored and both claims stay current; read-time eligibility decides"
        );

        // The working shape is the reverse: the replaced value is backdated
        // and the replacing one sits in the past, which rung 3 decides.
        let chain = world_time_verdict(Some(A_WHILE_AGO), Some(LONG_AGO), now());
        assert_eq!(chain.rung, brain_core::Rung::WorldTime);
        assert_eq!(
            chain.outcome,
            brain_core::Outcome::Holds(brain_core::Side::Left)
        );

        // End to end: a post-dated claim supersedes nothing.
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "priya").await;
        let present = create_statement(
            &fix.ctx,
            2,
            subject,
            "test:home_city",
            StatementKindWire::Attribute,
            "lisbon",
            A_WHILE_AGO,
            0,
        )
        .await;
        let _planned = create_statement(
            &fix.ctx,
            3,
            subject,
            "test:home_city",
            StatementKindWire::Attribute,
            "berlin",
            FAR_FUTURE,
            0,
        )
        .await;
        let today = read_row(&fix.tenant, present);
        assert_eq!(
            today.superseded_by_bytes, None,
            "a plan must not retire the claim that is true today"
        );
        assert_eq!(today.is_current, 1);
    });
}

/// `only_current` over a dated chain returns the latest claim alone — the
/// property a wire list test asserts, and it rests on rung 3 having displaced
/// the earlier claim.
#[test]
fn only_current_over_a_dated_chain_returns_the_latest_claim_alone() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "priya").await;
        let first = create_statement(
            &fix.ctx,
            2,
            subject,
            "test:home_city",
            StatementKindWire::Attribute,
            "lisbon",
            LONG_AGO,
            0,
        )
        .await;
        let second = create_statement(
            &fix.ctx,
            3,
            subject,
            "test:home_city",
            StatementKindWire::Attribute,
            "berlin",
            A_WHILE_AGO,
            0,
        )
        .await;
        // The deciding rung, stated so a list that returned one row because
        // the other was contested away would still fail.
        assert_eq!(
            world_time_verdict(Some(A_WHILE_AGO), Some(LONG_AGO), now()).rung,
            brain_core::Rung::WorldTime
        );
        assert_eq!(read_row(&fix.tenant, first).is_current, 0);

        let out = dispatch(
            RequestBody::StatementList(StatementListRequest {
                subject,
                predicate: "test:home_city".to_string(),
                kind: 0,
                min_confidence: 0.0,
                time_range_start_unix_nanos: 0,
                time_range_end_unix_nanos: 0,
                only_current: true,
                include_tombstoned: false,
                limit: 50,
                cursor: Vec::new(),
                act_as: None,
            }),
            caller(bits::FULL),
            &fix.ctx,
        )
        .await
        .expect("statement_list");
        match single_body(out) {
            ResponseBody::StatementList(r) => {
                assert_eq!(r.items.len(), 1, "only the latest claim is current");
                assert_eq!(r.items[0].statement_id, second);
            }
            other => panic!("expected StatementList, got {other:?}"),
        }
    });
}

/// A three-version chain reads back in version order, rooted at the first
/// claim — the property a wire history test asserts. It exists only because
/// rung 3 displaced each earlier value, so the rung is pinned beside it: a
/// history that returned three rows without any supersession between them
/// would be three independent claims and not a chain.
#[test]
fn history_over_a_dated_chain_is_in_version_order() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "priya").await;
        // Each write backdates its predecessor's replacement rather than
        // post-dating itself: the instants rise and all three are in the past.
        let mut ids = Vec::new();
        for (rid, value, valid_from) in [
            (2u8, "v1", LONG_AGO),
            (3u8, "v2", LONG_AGO + 1_000_000_000),
            (4u8, "v3", A_WHILE_AGO),
        ] {
            ids.push(
                create_statement(
                    &fix.ctx,
                    rid,
                    subject,
                    "test:home_city",
                    StatementKindWire::Attribute,
                    value,
                    valid_from,
                    0,
                )
                .await,
            );
        }

        // The rung that built the chain.
        assert_eq!(
            world_time_verdict(Some(A_WHILE_AGO), Some(LONG_AGO + 1_000_000_000), now()).rung,
            brain_core::Rung::WorldTime
        );
        for (loser, winner) in [(ids[0], ids[1]), (ids[1], ids[2])] {
            assert_eq!(
                read_row(&fix.tenant, loser).superseded_by_bytes,
                Some(winner),
                "each earlier value is displaced by the next"
            );
        }

        let out = dispatch(
            RequestBody::StatementHistory(brain_protocol::StatementHistoryRequest {
                anchor_id: ids[0],
                include_tombstoned: false,
                limit: 100,
                cursor: Vec::new(),
                act_as: None,
            }),
            caller(bits::FULL),
            &fix.ctx,
        )
        .await
        .expect("statement_history");
        match single_body(out) {
            ResponseBody::StatementHistory(r) => {
                assert_eq!(r.items.len(), 3, "three versions: {:?}", r.items.len());
                assert_eq!(r.items[0].statement_id, ids[0]);
                assert_eq!(r.items[1].statement_id, ids[1]);
                assert_eq!(r.items[2].statement_id, ids[2]);
                assert_eq!(r.chain_root, ids[0]);
                assert_eq!(r.total_versions, 3);
            }
            other => panic!("expected StatementHistory, got {other:?}"),
        }
    });
}
