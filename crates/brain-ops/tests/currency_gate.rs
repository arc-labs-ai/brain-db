//! The four operations that move a claim's currency, and the one gate they
//! share.
//!
//! `resolve_conflict`, `retract`, retroactive invalidation (`STATEMENT_VOID`)
//! and `re-tier` each require the `RESOLVE` capability **and** a trust tier at
//! least the highest present in the contest. This file drives the real
//! `dispatch` → handler → writer → apply path and asserts the mechanism, not
//! just the refusal:
//!
//!   - `RESOLVE` is in no bundle, so a `FULL` key is refused all four;
//!   - the tier comparison is taken against the **maximum** over the contest,
//!     so a `Curated` claim is undefeatable from either side of it;
//!   - a void reverts every `valid_to` it caused, and the claim the voided
//!     one had displaced reads as current again.
//!
//! The tier arithmetic itself is unit-tested beside the gate
//! (`handlers::currency`); what is proved here is that the gate is actually
//! wired into each of the four dispatch paths.

#![cfg(target_os = "linux")]

use redb::ReadableTable;
use std::sync::Arc;

use brain_core::{SpaceId, StatementId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::api_keys::bits;
use brain_metadata::statement::resolve::{currency_to_byte, tier_byte};
use brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
use brain_metadata::tables::statement::{
    StatementMetadata, STATEMENTS_BY_SUBJECT_TABLE, STATEMENTS_TABLE,
};
use brain_metadata::MetadataDb;
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, OpError, OpsContext, RealWriterHandle, RequestCaller};
use brain_planner::executor::context::FixtureKeySources;
use brain_planner::{ExecutorContext, SharedMetadataDb, WriterHandle};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    EntityCreateRequest, EntityCreateResponse, EvidenceRefWire, StatementCreateRequest,
    StatementCreateResponse, StatementKindWire, StatementObjectWire,
    StatementResolveConflictRequest, StatementRetierRequest, StatementRetractRequest,
    StatementValueWire, StatementVoidRequest,
};

/// `Person`, seeded by `MetadataDb::open`.
const PERSON_TYPE_ID: u32 = 1;
/// The test caller's credential identity. Non-zero on purpose: an entity's
/// name is stored on a mention under the writing subject's data key, and the
/// all-zero id is the reserved knowledge-base subject that no erasure
/// reaches — so a caller that writes entity names must have a real one.
///
/// It is `FIXTURE_SUBJECT` exactly, because [`FixtureKeySources`] admits that
/// subject and no other: a mention sealed under any other id is refused here
/// as it would be in production.
const TEST_USER: [u8; 16] = FIXTURE_SUBJECT.to_bytes();
/// The predicate every statement here is written on. Qualified, because a
/// write refuses a bare name: a predicate is a declared schema object and
/// `ns:name` is how one is addressed.
const PREDICATE: &str = "test:lives_in";
/// The loser's own interval start.
const T0: u64 = 1_700_000_000_000_000_000;
/// The winner's `valid_from`, which §7 writes onto the loser as its
/// `valid_to`. Reverting exactly this value is what a void owes the cell.
const T1: u64 = 1_800_000_000_000_000_000;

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
    /// The store the write actually lands in: the caller namespace's own
    /// database, not the shard store. Reading the shard store instead finds no
    /// row at all, which is the mistake this field exists to prevent.
    tenant: SharedMetadataDb,
    ctx: OpsContext,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let metadata: SharedMetadataDb =
        Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
    // ONE resolver, shared by the writer and the executor. Two resolvers over
    // one shard root would each open the same per-namespace file, and redb
    // refuses the second open — so a fixture with two never reaches the gate.
    //
    // A keyless store refuses every write, which is correct: the gate under
    // test is reached only by a write that lands. `FixtureKeySources` supplies
    // the in-process pair that makes one land — a fixed name-tag key plus
    // `FIXTURE_SUBJECT`'s data key, which is why `TEST_USER` is that subject.
    // It is weaker than production in one stated respect: every namespace
    // shares that one tag key, so nothing in this file may be read as evidence
    // about cross-namespace tag isolation.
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

/// A first-party (non-delegated) caller, so `trust_tier()` is `Asserted` —
/// the highest any credential reaches today.
fn caller(permissions: u32) -> RequestCaller {
    RequestCaller::from_scope(
        SpaceId::default(),
        [0u8; 16],
        TEST_USER,
        String::new(),
        permissions,
    )
}

/// A delegated caller, so `trust_tier()` is `Observed`: a channel that
/// recorded what was said has not asserted a fact.
fn delegated_caller(permissions: u32) -> RequestCaller {
    caller(permissions).delegated(None)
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

async fn create_statement(
    ctx: &OpsContext,
    rid: u8,
    subject: [u8; 16],
    value: &str,
    valid_from: u64,
) -> [u8; 16] {
    let out = dispatch(
        RequestBody::StatementCreate(StatementCreateRequest {
            kind: StatementKindWire::Fact,
            subject,
            predicate: PREDICATE.to_string(),
            object: StatementObjectWire::Value(StatementValueWire::Text(value.to_string())),
            confidence: 0.9,
            evidence: EvidenceRefWire::Inline(Vec::new()),
            extractor_id: 0,
            valid_from_unix_nanos: valid_from,
            valid_to_unix_nanos: 0,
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

/// Move a row's `by_subject` index entry between the current (`1`) and
/// non-current (`0`) prefixes, mirroring what `retire` / `restore_current`
/// do in brain-metadata.
fn flip_index(metadata: &SharedMetadataDb, row: &StatementMetadata, from: u8, to: u8) {
    let key = |current: u8| {
        (
            row.namespace_id,
            row.space_id_bytes,
            row.subject_entity_bytes,
            row.kind,
            row.predicate_id,
            current,
            row.statement_id_bytes,
        )
    };
    let wtxn = metadata.write_txn().unwrap();
    {
        let mut t = wtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE).unwrap();
        t.remove(&key(from)).unwrap();
        t.insert(&key(to), &row.statement_id_bytes).unwrap();
    }
    wtxn.commit().unwrap();
}

fn set_tier(metadata: &SharedMetadataDb, id: [u8; 16], tier: u8) {
    let mut row = read_row(metadata, id);
    row.tier = tier;
    write_row(metadata, &row);
}

/// Put the cell into the state §7 leaves behind: `winner` is current, and
/// `loser` was beaten by it and carries a `valid_to` taken from the winner's
/// `valid_from`.
fn seed_supersession(metadata: &SharedMetadataDb, winner: [u8; 16], loser: [u8; 16]) {
    let mut w = read_row(metadata, winner);
    if !w.is_current() {
        w.currency = currency_to_byte(brain_core::Currency::Current);
        w.is_current = 1;
        w.superseded_by_bytes = None;
        let was_noncurrent = true;
        write_row(metadata, &w);
        if was_noncurrent {
            flip_index(metadata, &w, 0, 1);
        }
    }

    let mut l = read_row(metadata, loser);
    let was_current = l.is_current();
    l.superseded_by_bytes = Some(winner);
    l.valid_to_unix_nanos = Some(T1);
    l.currency = currency_to_byte(brain_core::Currency::Superseded);
    l.record_invalidated_at_unix_nanos = Some(T1);
    l.is_current = 0;
    write_row(metadata, &l);
    if was_current {
        flip_index(metadata, &l, 1, 0);
    }

    // Precondition, asserted rather than assumed: the test is about undoing
    // exactly this shape.
    let l = read_row(metadata, loser);
    assert_eq!(l.valid_to_unix_nanos, Some(T1));
    assert_eq!(l.superseded_by_bytes, Some(winner));
    assert_eq!(l.is_current, 0);
    assert!(read_row(metadata, winner).is_current());
}

fn unauthorized(err: &OpError) -> &str {
    match err {
        OpError::Unauthorized(m) => m.as_str(),
        other => panic!("expected Unauthorized, got {other:?}"),
    }
}

/// Every currency-moving request, aimed at `target`, in one list so no test
/// can cover three of the four by accident.
fn all_four(target: [u8; 16], rid: u8) -> Vec<(&'static str, RequestBody)> {
    vec![
        (
            "STATEMENT_RETRACT",
            RequestBody::StatementRetract(StatementRetractRequest {
                statement_id: target,
                reason: 2,
                reason_message: "retract".into(),
                request_id: [rid; 16],
                act_as: None,
            }),
        ),
        (
            "STATEMENT_RESOLVE_CONFLICT",
            RequestBody::StatementResolveConflict(StatementResolveConflictRequest {
                survivor_statement_id: target,
                reason_message: "resolve".into(),
                request_id: [rid.wrapping_add(1); 16],
                act_as: None,
            }),
        ),
        (
            "STATEMENT_VOID",
            RequestBody::StatementVoid(StatementVoidRequest {
                statement_id: target,
                reason_message: "void".into(),
                request_id: [rid.wrapping_add(2); 16],
                act_as: None,
            }),
        ),
        (
            "STATEMENT_RETIER",
            RequestBody::StatementRetier(StatementRetierRequest {
                statement_id: target,
                new_tier: tier_byte::REPORTED,
                reason_message: "retier".into(),
                request_id: [rid.wrapping_add(3); 16],
                act_as: None,
            }),
        ),
    ]
}

/// `RESOLVE` is in no bundle, so the most powerful ordinary key — `FULL`,
/// which includes `ADMIN` — cannot run any of the four. That is the point of
/// the bit: a key that can store a memory must not be able to make a
/// higher-tier claim unreportable.
#[test]
fn a_key_without_resolve_is_refused_all_four_operations() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "ada").await;
        let target = create_statement(&fix.ctx, 2, subject, "berlin", T1).await;

        assert_eq!(
            bits::FULL & bits::RESOLVE,
            0,
            "RESOLVE must be in no bundle"
        );

        for (op, body) in all_four(target, 0x30) {
            let err = dispatch(body, caller(bits::FULL), &fix.ctx)
                .await
                .expect_err(op);
            let msg = unauthorized(&err);
            // The refusal names the capability CLASS the dispatch table
            // publishes, which is the convention for every row in it
            // (`ENCODE` is published as `GRAPH_WRITE`). The grantable BIT is
            // `RESOLVE`, so a caller reading this message cannot find a bit by
            // the name it was given — stated here because it is the message's
            // defect and not this test's.
            assert!(
                msg.contains("CURRENCY_MOVE"),
                "{op} must name the missing capability: {msg}"
            );
        }
    });
}

/// The gate is taken against the maximum tier in the contest, so a `Curated`
/// claim is undefeatable whichever side of the contest it sits on: as the
/// operation's own target, and as the row the operation would revert.
#[test]
fn a_tier_below_the_contest_maximum_is_refused_whichever_side_it_argues_for() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "ada").await;
        let winner = create_statement(&fix.ctx, 2, subject, "berlin", T1).await;
        let loser = create_statement(&fix.ctx, 3, subject, "lisbon", T0).await;
        seed_supersession(&fix.tenant, winner, loser);

        // An `Asserted` credential is the highest any key reaches, and it is
        // still below `Curated`.
        let actor = caller(bits::RESOLVE);
        assert_eq!(actor.trust_tier(), brain_core::TrustTier::Asserted);

        // Side one: the Curated claim IS the target.
        set_tier(&fix.tenant, winner, tier_byte::CURATED);
        set_tier(&fix.tenant, loser, tier_byte::OBSERVED);
        for (op, body) in all_four(winner, 0x40) {
            let err = dispatch(body, caller(bits::RESOLVE), &fix.ctx)
                .await
                .expect_err(op);
            let msg = unauthorized(&err);
            assert!(
                msg.contains("Curated") && msg.contains("Asserted"),
                "{op} must name both tiers it compared: {msg}"
            );
        }

        // Side two: the target is Observed and the Curated claim is the one
        // the operation would move — the row the void reverts. Requiring the
        // target's own tier would admit this; requiring the maximum refuses
        // it.
        set_tier(&fix.tenant, winner, tier_byte::OBSERVED);
        set_tier(&fix.tenant, loser, tier_byte::CURATED);
        for (op, body) in all_four(winner, 0x50) {
            let err = dispatch(body, caller(bits::RESOLVE), &fix.ctx)
                .await
                .expect_err(op);
            let msg = unauthorized(&err);
            assert!(
                msg.contains("Curated"),
                "{op} must refuse against the contest's Curated member: {msg}"
            );
        }
    });
}

/// A delegated identity is `Observed` by construction, so it cannot defeat
/// the `Asserted` claim a first-party key wrote — even holding `RESOLVE`.
#[test]
fn a_delegated_identity_cannot_defeat_an_asserted_claim() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "ada").await;
        let target = create_statement(&fix.ctx, 2, subject, "berlin", T1).await;
        set_tier(&fix.tenant, target, tier_byte::ASSERTED);

        let actor = delegated_caller(bits::RESOLVE);
        assert_eq!(actor.trust_tier(), brain_core::TrustTier::Observed);

        let err = dispatch(
            RequestBody::StatementVoid(StatementVoidRequest {
                statement_id: target,
                reason_message: "void".into(),
                request_id: [0x61; 16],
                act_as: None,
            }),
            delegated_caller(bits::RESOLVE),
            &fix.ctx,
        )
        .await
        .expect_err("a delegated Observed identity must not void an Asserted claim");
        let msg = unauthorized(&err);
        assert!(
            msg.contains("Observed") && msg.contains("Asserted"),
            "{msg}"
        );

        // The same request from the first-party key, which is `Asserted`, is
        // admitted — so the refusal above is the tier and not the bit.
        dispatch(
            RequestBody::StatementVoid(StatementVoidRequest {
                statement_id: target,
                reason_message: "void".into(),
                request_id: [0x62; 16],
                act_as: None,
            }),
            caller(bits::RESOLVE),
            &fix.ctx,
        )
        .await
        .expect("an Asserted identity holding RESOLVE may void an Asserted claim");
    });
}

/// §7 sets a beaten row's `valid_to` from the winner's `valid_from`, so
/// voiding the winner must give that end back. Without the revert the loser
/// stays truncated by an interval that never existed and both ends of the
/// cell read as not current.
#[test]
fn a_void_reverts_the_valid_to_it_caused_and_the_displaced_claim_reads_current() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "ada").await;
        let winner = create_statement(&fix.ctx, 2, subject, "berlin", T1).await;
        let loser = create_statement(&fix.ctx, 3, subject, "lisbon", T0).await;
        seed_supersession(&fix.tenant, winner, loser);

        let out = dispatch(
            RequestBody::StatementVoid(StatementVoidRequest {
                statement_id: winner,
                reason_message: "the import double-counted; it was never true".into(),
                request_id: [0x71; 16],
                act_as: None,
            }),
            caller(bits::RESOLVE),
            &fix.ctx,
        )
        .await
        .expect("void dispatch");
        let reverted = match single_body(out) {
            ResponseBody::StatementVoid(r) => {
                assert!(r.voided_at_unix_nanos > 0);
                r.reverted_valid_to_count
            }
            other => panic!("expected StatementVoid, got {other:?}"),
        };
        assert_eq!(reverted, 1, "the one end the void caused must be reverted");

        // The displaced claim is whole again: no borrowed end, no supersessor,
        // and reportable.
        let l = read_row(&fix.tenant, loser);
        assert_eq!(
            l.valid_to_unix_nanos, None,
            "the loser kept a valid_to taken from an interval that never existed"
        );
        assert_eq!(l.superseded_by_bytes, None);
        assert_eq!(
            l.is_current, 1,
            "the surviving claim must read current again"
        );
        assert_eq!(
            brain_metadata::statement::resolve::currency_from_byte(l.currency),
            Some(brain_core::Currency::Current)
        );

        // And the voided claim is excluded from every world-time read: its
        // interval is empty and the row is marked never-valid.
        let w = read_row(&fix.tenant, winner);
        assert_eq!(w.is_current, 0);
        assert_eq!(
            w.valid_to_unix_nanos, w.valid_from_unix_nanos,
            "a voided interval must be empty, not merely ended"
        );
        assert_ne!(
            w.flags & brain_ops::apply::statement::RETROACTIVELY_VOIDED,
            0,
            "a void must carry its own reason code: 'never true' is not 'stopped being true'"
        );
        // The STATE, not only the flag. The live apply and the WAL replay are
        // one implementation precisely so they cannot disagree here; a path
        // that stored `Retracted` would make the same record replay to a
        // different state, and §7a needs "was never true" distinguishable
        // from "stopped being true" for a world-time read to exclude the
        // interval rather than report one that ended.
        assert_eq!(
            brain_metadata::statement::resolve::currency_from_byte(w.currency),
            Some(brain_core::Currency::Voided),
            "a voided claim is Voided; Retracted is a different operation"
        );

        // Idempotency is not silence: a second void of the same row is a
        // conflict, because the revert has already run.
        let err = dispatch(
            RequestBody::StatementVoid(StatementVoidRequest {
                statement_id: winner,
                reason_message: "again".into(),
                request_id: [0x72; 16],
                act_as: None,
            }),
            caller(bits::RESOLVE),
            &fix.ctx,
        )
        .await
        .expect_err("a second void must not re-run the revert");
        assert_eq!(
            err.error_code(),
            brain_ops::error::ErrorCode::StateConflict,
            "a second void is a state conflict, not silence: {err:?}"
        );
    });
}

/// `re-tier` is gated like the other three, not on `ADMIN`, and it may never
/// raise a tier above the acting identity's own ceiling — otherwise it is the
/// upgrade path a tier's immutability exists to close.
#[test]
fn retier_is_gated_on_resolve_and_never_raises_above_the_actors_ceiling() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "ada").await;
        let target = create_statement(&fix.ctx, 2, subject, "berlin", T1).await;
        set_tier(&fix.tenant, target, tier_byte::OBSERVED);

        let retier = |new_tier: u8, rid: u8| {
            RequestBody::StatementRetier(StatementRetierRequest {
                statement_id: target,
                new_tier,
                reason_message: "reviewed".into(),
                request_id: [rid; 16],
                act_as: None,
            })
        };

        // ADMIN is not the gate.
        let err = dispatch(
            retier(tier_byte::ASSERTED, 0x81),
            caller(bits::ADMIN),
            &fix.ctx,
        )
        .await
        .expect_err("ADMIN alone must not re-tier");
        assert!(unauthorized(&err).contains("CURRENCY_MOVE"));

        // Raising above the actor's own ceiling is refused even with RESOLVE.
        let err = dispatch(
            retier(tier_byte::CURATED, 0x82),
            caller(bits::RESOLVE),
            &fix.ctx,
        )
        .await
        .expect_err("a tier is never settable above the acting identity's own");
        let msg = unauthorized(&err);
        assert!(msg.contains("Curated") && msg.contains("Asserted"), "{msg}");

        // Lowering, and raising to the actor's own ceiling, are both allowed.
        let out = dispatch(
            retier(tier_byte::ASSERTED, 0x83),
            caller(bits::RESOLVE),
            &fix.ctx,
        )
        .await
        .expect("re-tier to the actor's own ceiling");
        match single_body(out) {
            ResponseBody::StatementRetier(r) => {
                assert_eq!(r.previous_tier, tier_byte::OBSERVED);
            }
            other => panic!("expected StatementRetier, got {other:?}"),
        }
        assert_eq!(read_row(&fix.tenant, target).tier, tier_byte::ASSERTED);

        let out = dispatch(
            retier(tier_byte::REPORTED, 0x84),
            caller(bits::RESOLVE),
            &fix.ctx,
        )
        .await
        .expect("lowering a tier is always allowed");
        match single_body(out) {
            ResponseBody::StatementRetier(r) => assert_eq!(r.previous_tier, tier_byte::ASSERTED),
            other => panic!("expected StatementRetier, got {other:?}"),
        }
        assert_eq!(read_row(&fix.tenant, target).tier, tier_byte::REPORTED);
    });
}

/// A resolution names the survivor, and the cell comes from the survivor's
/// own row. With no open contest over that cell there is nothing to close,
/// and the engine says so rather than silently superseding the cell.
#[test]
fn resolve_conflict_refuses_a_cell_with_no_open_contest() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "ada").await;
        let target = create_statement(&fix.ctx, 2, subject, "berlin", T1).await;

        let err = dispatch(
            RequestBody::StatementResolveConflict(StatementResolveConflictRequest {
                survivor_statement_id: target,
                reason_message: "resolve".into(),
                request_id: [0x91; 16],
                act_as: None,
            }),
            caller(bits::RESOLVE),
            &fix.ctx,
        )
        .await
        .expect_err("there is no contest to close");
        // Asserted on the WIRE code, which is what a caller sees. The gate
        // refuses inside the writer, so the in-process value is an
        // `ExecError(WriterFailed(NotFound))`; the code it maps to is the
        // contract, and **I5** is a statement about that code.
        assert_eq!(
            err.error_code(),
            brain_ops::error::ErrorCode::NotFound,
            "a cell with no open contest is not_found, got {err:?}"
        );
        assert!(
            format!("{err:?}").contains("contest"),
            "the refusal must say WHAT was not found: {err:?}"
        );
    });
}

/// A foreign or absent statement id is `not_found`, never a code that
/// distinguishes "you may not" from "there is nothing" (**I5**) — and the
/// tier gate therefore cannot be used to probe for ids.
#[test]
fn an_absent_target_is_not_found_before_the_tier_gate_speaks() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let unknown = StatementId::new().to_bytes();
        for (op, body) in all_four(unknown, 0xA0) {
            let err = dispatch(body, caller(bits::RESOLVE), &fix.ctx)
                .await
                .expect_err(op);
            assert_eq!(
                err.error_code(),
                brain_ops::error::ErrorCode::StatementNotFound,
                "{op}: an absent target is not_found before the tier gate speaks, got {err:?}"
            );
        }
    });
}

/// With the bit AND the tier, retract runs — and the response's grace hint is
/// strictly after the retraction, so a caller can tell when the row's
/// metadata is reclaimed.
///
/// The deciding gate is stated beside the result: the SAME request without
/// `RESOLVE` is refused, so a retract that started succeeding for a key that
/// only holds the write bundle fails this test rather than passing it. That is
/// the half a wire test minting `FULL` gets wrong — `RESOLVE` is in no bundle,
/// by design, because excluding a claim removes it from every world-time read.
#[test]
fn retract_needs_resolve_and_then_reports_a_grace_deadline() {
    run_in_glommio(|| async move {
        let fix = fixture();
        let subject = create_entity(&fix.ctx, 1, "ada").await;
        let target = create_statement(&fix.ctx, 2, subject, "berlin", T1).await;

        let retract = |rid: u8| {
            RequestBody::StatementRetract(StatementRetractRequest {
                statement_id: target,
                reason: 4,
                reason_message: "wrong extraction".into(),
                request_id: [rid; 16],
                act_as: None,
            })
        };

        // The gate: the write bundle, and even `FULL`, is refused.
        let err = dispatch(retract(0x50), caller(bits::FULL), &fix.ctx)
            .await
            .expect_err("FULL carries no RESOLVE");
        unauthorized(&err);

        // With the bit, an `Asserted` identity against its own `Asserted`
        // claim is at the contest maximum, so the operation runs.
        let out = dispatch(retract(0x51), caller(bits::FULL | bits::RESOLVE), &fix.ctx)
            .await
            .expect("retract with RESOLVE at the contest maximum");
        match single_body(out) {
            ResponseBody::StatementRetract(r) => {
                assert!(
                    r.retracted_at_unix_nanos > 0,
                    "the retraction is stamped with the instant it happened"
                );
                assert!(
                    r.will_zero_at_unix_nanos > r.retracted_at_unix_nanos,
                    "the grace deadline is after the retraction, not at it: {r:?}"
                );
            }
            other => panic!("expected StatementRetract, got {other:?}"),
        }
    });
}
