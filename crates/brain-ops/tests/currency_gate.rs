//! Permission, trust tier, and state transitions for exact-space currency edits.

#![cfg(target_os = "linux")]

use std::num::NonZeroU64;
use std::sync::Arc;

use redb::{Database, ReadableDatabase, ReadableTable};

use brain_core::{
    Entity, EntityId, EntityType, ExtractorId, MemoryId, MemoryKind, RequestId, SessionId, SpaceId,
    StatementId, StatementKind, StatementObject, StatementValue, SubjectId,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits;
use brain_metadata::entity::ops::{entity_put_named, normalize_name};
use brain_metadata::{commit_space_claim, RowScope, SpaceClaim, SpacePlacements};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_storage::{SpaceGenerationPaths, SpaceIdentity};

#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");
}
use brain_metadata::space_edit::{check_space_edit, commit_space_edit};
use brain_metadata::statement::resolve::{currency_to_byte, tier_byte};
use brain_metadata::tables::statement::{
    OpenStatementRows, StatementMetadata, STATEMENTS_BY_SUBJECT_TABLE,
};
use brain_ops::{edit_refusal, EditTarget, EditView, NativeSpaceEdit, OpError, RequestCaller};
use brain_protocol::{
    StatementResolveConflictRequest, StatementRetierRequest, StatementRetractRequest,
    StatementVoidRequest,
};
use published_space::PublishedSpace;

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
    records: Database,
    identity: SpaceIdentity,
    evidence: MemoryId,
    published: PublishedSpace,
}

impl Fixture {
    fn scope(&self) -> RowScope {
        RowScope::new(self.published.namespace(), self.identity.space())
    }

    fn caller(&self, permissions: u32) -> RequestCaller {
        self.published.caller(self.identity.space(), permissions)
    }

    fn seed_entity(&self, name: &str) -> [u8; 16] {
        let id = EntityId::new();
        let entity = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.into(),
            normalize_name(name),
            1,
        );
        let txn = brain_metadata::StatementWriteTransaction::begin(&self.records, None).unwrap();
        txn.begin_fixture_graph(self.scope());
        entity_put_named(
            &txn,
            self.keys(),
            self.scope(),
            &entity,
            Some(SubjectId::from_bytes(published_space::SUBJECT)),
            SessionId::NONE,
            self.evidence,
            1,
        )
        .unwrap();
        txn.commit_fixture_graph(self.scope(), 1, self.keys());
        id.to_bytes()
    }

    /// The generation's keys, under which every fixture row is sealed and
    /// every read and edit opens it.
    fn keys(&self) -> &brain_metadata::GenerationReadKeys {
        self.published.read_keys(self.identity.space()).as_ref()
    }

    #[allow(clippy::too_many_arguments)]
    fn create_claim(
        &self,
        rid: u8,
        subject: [u8; 16],
        predicate: &str,
        kind: StatementKind,
        value: &str,
        valid_from: u64,
        valid_to: u64,
    ) -> [u8; 16] {
        let (namespace, name) = predicate.split_once(':').unwrap();
        let id = StatementId::new();
        let claim = SpaceClaim::new(
            self.identity,
            self.published.namespace(),
            RequestId::from([rid; 16]),
            [rid; 32],
            id,
            EntityId::from_bytes(subject),
            namespace.into(),
            name.into(),
            kind,
            StatementObject::Value(StatementValue::Text(value.into())),
            0.9,
            vec![self.evidence],
            valid_from,
            (valid_to != 0).then_some(valid_to),
            ExtractorId::from(0),
            SessionId::NONE,
            brain_ops::clock::now_unix_nanos(),
            1,
            self.caller(bits::FULL).claim_writer().unwrap(),
        )
        .unwrap();
        let txn = brain_metadata::StatementWriteTransaction::begin(&self.records, None).unwrap();
        let position = txn.next_fixture_position(self.scope()).unwrap();
        commit_space_claim(txn, &claim, position, self.keys()).unwrap();
        id.to_bytes()
    }
}

/// The predicates the fixture's claims name, declared by the space.
const TEST_PREDICATES: &str = "namespace test
define predicate born_in { kind: Any object: Any }
define predicate height { kind: Any object: Any }
define predicate home_city { kind: Any object: Any }
define predicate leases { kind: Any object: Any }
define predicate lives_in { kind: Any object: Any }
define predicate nickname { kind: Any object: Any }
define predicate will_live_in { kind: Any object: Any }
define predicate works_at { kind: Any object: Any }";

fn fixture() -> Fixture {
    let published = PublishedSpace::for_reasoning(Arc::new(NopDispatcher), &["claims"]);
    let space: SpaceId = published.space("claims");
    let evidence = published.seed_memory(
        space,
        "claim evidence",
        MemoryKind::Episodic,
        SessionId::NONE,
        &[0.0; VECTOR_DIM],
    );
    let stores = &published.context().executor.stores;
    let catalog = stores.catalog();
    let namespace = catalog.lookup(published.namespace()).unwrap();
    let tenant = stores.get(published.namespace()).unwrap();
    let placement = SpacePlacements::new(tenant.db(), namespace.uuid(), NonZeroU64::MIN)
        .unwrap()
        .lookup(space)
        .unwrap()
        .unwrap();
    let identity = placement.intent().identity();
    let paths = SpaceGenerationPaths::new(catalog.shard_root(), &namespace, identity).unwrap();
    let records = Database::open(paths.records()).unwrap();
    brain_metadata::test_support::declare_fixture_entity_types(
        &records,
        published.namespace().raw(),
    );
    published_space::declare_space_schema(
        &records,
        identity,
        published.namespace(),
        TEST_PREDICATES,
    );
    Fixture {
        records,
        identity,
        evidence,
        published,
    }
}

/// Stage, check and commit one edit the way dispatch does, under a fresh
/// operation identity admission binds to each request.
fn edit(fix: &Fixture, body: RequestBody, caller: RequestCaller) -> Result<ResponseBody, OpError> {
    // Every edit is its own admitted operation.
    let caller = caller.with_operation_key(StatementId::new().to_bytes());
    let request = NativeSpaceEdit::prepare(&caller, body)?;
    let edit = request.stage(
        &fix.records.begin_read().unwrap(),
        EditTarget {
            identity: fix.identity,
            namespace: fix.published.namespace(),
            at_unix_nanos: brain_ops::clock::now_unix_nanos(),
        },
    )?;
    let keys = fix.keys();
    {
        let txn = brain_metadata::StatementWriteTransaction::begin(&fix.records, None).unwrap();
        let answer = check_space_edit(&txn, &edit, keys).map_err(edit_refusal)?;
        request.check_answer(&answer)?;
    }
    let txn = brain_metadata::StatementWriteTransaction::begin(&fix.records, None).unwrap();
    let position = txn.next_fixture_position(fix.scope()).unwrap();
    let outcome = commit_space_edit(txn, &edit, keys, position)
        .map_err(edit_refusal)?
        .into_parts()
        .0;
    let snapshot = fix.records.begin_read().unwrap();
    request.response(
        &edit,
        &outcome,
        &EditView {
            snapshot: &snapshot,
            scope: fix.scope(),
            keys,
        },
    )
}

fn read_row(metadata: &Database, id: [u8; 16]) -> StatementMetadata {
    let rtxn = metadata.begin_read().unwrap();
    let t = rtxn.open_statement_rows().unwrap();
    let guard = t.get(&id).unwrap().expect("row present");
    guard.value()
}

/// Store `row` as the statement's next version, published at the next WAL
/// position; reads and edits see only published versions.
fn write_row(fix: &Fixture, row: &StatementMetadata) {
    let wtxn = brain_metadata::StatementWriteTransaction::begin(&fix.records, None).unwrap();
    wtxn.begin_fixture_graph(fix.scope());
    {
        let mut t = wtxn.open_statement_rows_mut().unwrap();
        t.put_graph_row(&row.statement_id_bytes, row).unwrap();
    }
    wtxn.commit_fixture_graph(fix.scope(), T0, fix.keys());
}

/// Move a row's `by_subject` index entry between the current (`1`) and
/// non-current (`0`) prefixes, mirroring what `retire` / `restore_current`
/// do in brain-metadata.
fn flip_index(metadata: &Database, row: &StatementMetadata, from: u8, to: u8) {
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
    let wtxn = metadata.begin_write().unwrap();
    {
        let mut t = wtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE).unwrap();
        t.remove(&key(from)).unwrap();
        t.insert(&key(to), &row.statement_id_bytes).unwrap();
    }
    wtxn.commit().unwrap();
}

fn set_tier(fix: &Fixture, id: [u8; 16], tier: u8) {
    let mut row = read_row(&fix.records, id);
    row.tier = tier;
    write_row(fix, &row);
}

/// Put the cell into the state §7 leaves behind: `winner` is current, and
/// `loser` was beaten by it and carries a `valid_to` taken from the winner's
/// `valid_from`.
fn seed_supersession(fix: &Fixture, winner: [u8; 16], loser: [u8; 16]) {
    let mut w = read_row(&fix.records, winner);
    if !w.is_current() {
        w.currency = currency_to_byte(brain_core::Currency::Current);
        w.is_current = 1;
        w.superseded_by_bytes = None;
        write_row(fix, &w);
        flip_index(&fix.records, &w, 0, 1);
    }

    let mut l = read_row(&fix.records, loser);
    let was_current = l.is_current();
    l.superseded_by_bytes = Some(winner);
    l.close_for_successor(T1);
    l.currency = currency_to_byte(brain_core::Currency::Superseded);
    l.record_invalidated_at_unix_nanos = Some(T1);
    l.is_current = 0;
    write_row(fix, &l);
    if was_current {
        flip_index(&fix.records, &l, 1, 0);
    }

    // Precondition, asserted rather than assumed: the test is about undoing
    // exactly this shape.
    let l = read_row(&fix.records, loser);
    assert_eq!(l.valid_to_unix_nanos, Some(T1));
    assert_eq!(l.superseded_by_bytes, Some(winner));
    assert_eq!(l.is_current, 0);
    assert!(read_row(&fix.records, winner).is_current());
}

fn unauthorized(err: &OpError) -> &str {
    match err {
        OpError::Unauthorized(m) => m.as_str(),
        other => panic!("expected Unauthorized, got {other:?}"),
    }
}

/// Every currency-moving request, aimed at `target`, in one list so no test
/// can cover three of the four by accident.
fn all_four(target: [u8; 16]) -> Vec<(&'static str, RequestBody)> {
    vec![
        (
            "STATEMENT_RETRACT",
            RequestBody::StatementRetract(StatementRetractRequest {
                statement_id: target,
                reason: 2,
                reason_message: "retract".into(),
                act_as: None,
            }),
        ),
        (
            "STATEMENT_RESOLVE_CONFLICT",
            RequestBody::StatementResolveConflict(StatementResolveConflictRequest {
                survivor_statement_id: target,
                reason_message: "resolve".into(),
                act_as: None,
            }),
        ),
        (
            "STATEMENT_VOID",
            RequestBody::StatementVoid(StatementVoidRequest {
                statement_id: target,
                reason_message: "void".into(),
                act_as: None,
            }),
        ),
        (
            "STATEMENT_RETIER",
            RequestBody::StatementRetier(StatementRetierRequest {
                statement_id: target,
                new_tier: tier_byte::REPORTED,
                reason_message: "retier".into(),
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
    let fix = fixture();
    let subject = fix.seed_entity("ada");
    let target = fix.create_claim(2, subject, PREDICATE, StatementKind::Fact, "berlin", T1, 0);

    assert_eq!(
        bits::FULL & bits::RESOLVE,
        0,
        "RESOLVE must be in no bundle"
    );

    for (op, body) in all_four(target) {
        let err = edit(&fix, body, fix.caller(bits::FULL)).expect_err(op);
        let msg = unauthorized(&err);
        assert!(
            msg.contains("CURRENCY_MOVE"),
            "{op} must name the missing capability: {msg}"
        );
    }
}

/// The gate is taken against the maximum tier in the contest, so a `Curated`
/// claim is undefeatable whichever side of the contest it sits on: as the
/// operation's own target, and as the row the operation would revert.
#[test]
fn a_tier_below_the_contest_maximum_is_refused_whichever_side_it_argues_for() {
    let fix = fixture();
    let subject = fix.seed_entity("ada");
    let winner = fix.create_claim(2, subject, PREDICATE, StatementKind::Fact, "berlin", T1, 0);
    let loser = fix.create_claim(3, subject, PREDICATE, StatementKind::Fact, "lisbon", T0, 0);
    seed_supersession(&fix, winner, loser);

    // An `Asserted` credential is the highest any key reaches, and it is
    // still below `Curated`.
    let actor = fix.caller(bits::RESOLVE);
    assert_eq!(actor.trust_tier(), brain_core::TrustTier::Asserted);

    // Side one: the Curated claim IS the target.
    set_tier(&fix, winner, tier_byte::CURATED);
    set_tier(&fix, loser, tier_byte::OBSERVED);
    for (op, body) in all_four(winner) {
        let err = edit(&fix, body, fix.caller(bits::RESOLVE)).expect_err(op);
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
    set_tier(&fix, winner, tier_byte::OBSERVED);
    set_tier(&fix, loser, tier_byte::CURATED);
    for (op, body) in all_four(winner) {
        let err = edit(&fix, body, fix.caller(bits::RESOLVE)).expect_err(op);
        let msg = unauthorized(&err);
        assert!(
            msg.contains("Curated"),
            "{op} must refuse against the contest's Curated member: {msg}"
        );
    }
}

/// A delegated identity is `Observed` by construction, so it cannot defeat
/// the `Asserted` claim a first-party key wrote — even holding `RESOLVE`.
#[test]
fn a_delegated_identity_cannot_defeat_an_asserted_claim() {
    let fix = fixture();
    let subject = fix.seed_entity("ada");
    let target = fix.create_claim(2, subject, PREDICATE, StatementKind::Fact, "berlin", T1, 0);
    set_tier(&fix, target, tier_byte::ASSERTED);

    let actor = fix.caller(bits::RESOLVE).delegated(None);
    assert_eq!(actor.trust_tier(), brain_core::TrustTier::Observed);

    let err = edit(
        &fix,
        RequestBody::StatementVoid(StatementVoidRequest {
            statement_id: target,
            reason_message: "void".into(),
            act_as: None,
        }),
        actor,
    )
    .expect_err("a delegated Observed identity must not void an Asserted claim");
    let msg = unauthorized(&err);
    assert!(
        msg.contains("Observed") && msg.contains("Asserted"),
        "{msg}"
    );

    // The same request from the first-party key, which is `Asserted`, is
    // admitted — so the refusal above is the tier and not the bit.
    edit(
        &fix,
        RequestBody::StatementVoid(StatementVoidRequest {
            statement_id: target,
            reason_message: "void".into(),
            act_as: None,
        }),
        fix.caller(bits::RESOLVE),
    )
    .expect("an Asserted identity holding RESOLVE may void an Asserted claim");
}

/// §7 sets a beaten row's `valid_to` from the winner's `valid_from`, so
/// voiding the winner must give that end back. Without the revert the loser
/// stays truncated by an interval that never existed and both ends of the
/// cell read as not current.
#[test]
fn a_void_reverts_the_valid_to_it_caused_and_the_displaced_claim_reads_current() {
    let fix = fixture();
    let subject = fix.seed_entity("ada");
    let winner = fix.create_claim(2, subject, PREDICATE, StatementKind::Fact, "berlin", T1, 0);
    let loser = fix.create_claim(3, subject, PREDICATE, StatementKind::Fact, "lisbon", T0, 0);
    seed_supersession(&fix, winner, loser);

    let out = edit(
        &fix,
        RequestBody::StatementVoid(StatementVoidRequest {
            statement_id: winner,
            reason_message: "the import double-counted; it was never true".into(),
            act_as: None,
        }),
        fix.caller(bits::RESOLVE),
    )
    .expect("void in the published generation");
    let reverted = match out {
        ResponseBody::StatementVoid(r) => {
            assert!(r.voided_at_unix_nanos > 0);
            r.reverted_valid_to_count
        }
        other => panic!("expected StatementVoid, got {other:?}"),
    };
    assert_eq!(reverted, 1, "the one end the void caused must be reverted");

    // The displaced claim is whole again: no borrowed end, no supersessor,
    // and reportable.
    let l = read_row(&fix.records, loser);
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
    let w = read_row(&fix.records, winner);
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

    let again = edit(
        &fix,
        RequestBody::StatementVoid(StatementVoidRequest {
            statement_id: winner,
            reason_message: "again".into(),
            act_as: None,
        }),
        fix.caller(bits::RESOLVE),
    )
    .expect("an already-voided claim reverts no additional ends");
    let ResponseBody::StatementVoid(again) = again else {
        panic!("expected StatementVoid, got {again:?}");
    };
    assert_eq!(again.reverted_valid_to_count, 0);
    assert_eq!(read_row(&fix.records, loser).valid_to_unix_nanos, None);
}

/// `re-tier` is gated like the other three, not on `ADMIN`, and it may never
/// raise a tier above the acting identity's own ceiling — otherwise it is the
/// upgrade path a tier's immutability exists to close.
#[test]
fn retier_is_gated_on_resolve_and_never_raises_above_the_actors_ceiling() {
    let fix = fixture();
    let subject = fix.seed_entity("ada");
    let target = fix.create_claim(2, subject, PREDICATE, StatementKind::Fact, "berlin", T1, 0);
    set_tier(&fix, target, tier_byte::OBSERVED);

    let retier = |new_tier: u8| {
        RequestBody::StatementRetier(StatementRetierRequest {
            statement_id: target,
            new_tier,
            reason_message: "reviewed".into(),
            act_as: None,
        })
    };

    // ADMIN is not the gate.
    let err = edit(&fix, retier(tier_byte::ASSERTED), fix.caller(bits::ADMIN))
        .expect_err("ADMIN alone must not re-tier");
    assert!(unauthorized(&err).contains("CURRENCY_MOVE"));

    // Raising above the actor's own ceiling is refused even with RESOLVE.
    let err = edit(&fix, retier(tier_byte::CURATED), fix.caller(bits::RESOLVE))
        .expect_err("a tier is never settable above the acting identity's own");
    let msg = unauthorized(&err);
    assert!(msg.contains("Curated") && msg.contains("Asserted"), "{msg}");

    // Lowering, and raising to the actor's own ceiling, are both allowed.
    let out = edit(&fix, retier(tier_byte::ASSERTED), fix.caller(bits::RESOLVE))
        .expect("re-tier to the actor's own ceiling");
    match out {
        ResponseBody::StatementRetier(r) => {
            assert_eq!(r.previous_tier, tier_byte::OBSERVED);
        }
        other => panic!("expected StatementRetier, got {other:?}"),
    }
    assert_eq!(read_row(&fix.records, target).tier, tier_byte::ASSERTED);

    let out = edit(&fix, retier(tier_byte::REPORTED), fix.caller(bits::RESOLVE))
        .expect("lowering a tier is always allowed");
    match out {
        ResponseBody::StatementRetier(r) => assert_eq!(r.previous_tier, tier_byte::ASSERTED),
        other => panic!("expected StatementRetier, got {other:?}"),
    }
    assert_eq!(read_row(&fix.records, target).tier, tier_byte::REPORTED);
}

/// A resolution names the survivor, and the cell comes from the survivor's
/// own row. With no open contest over that cell there is nothing to close,
/// and the engine says so rather than silently superseding the cell.
#[test]
fn resolve_conflict_refuses_a_cell_with_no_open_contest() {
    let fix = fixture();
    let subject = fix.seed_entity("ada");
    let target = fix.create_claim(2, subject, PREDICATE, StatementKind::Fact, "berlin", T1, 0);

    let err = edit(
        &fix,
        RequestBody::StatementResolveConflict(StatementResolveConflictRequest {
            survivor_statement_id: target,
            reason_message: "resolve".into(),
            act_as: None,
        }),
        fix.caller(bits::RESOLVE),
    )
    .expect_err("there is no contest to close");
    assert_eq!(
        err.error_code(),
        brain_ops::error::ErrorCode::NotFound,
        "a cell with no open contest is not_found, got {err:?}"
    );
    assert!(
        format!("{err:?}").contains("contest"),
        "the refusal must say WHAT was not found: {err:?}"
    );
}

/// A foreign or absent statement id is `not_found`, never a code that
/// distinguishes "you may not" from "there is nothing" (**I5**) — and the
/// tier gate therefore cannot be used to probe for ids.
#[test]
fn an_absent_target_is_not_found_before_the_tier_gate_speaks() {
    let fix = fixture();
    let unknown = StatementId::new().to_bytes();
    for (op, body) in all_four(unknown) {
        let err = edit(&fix, body, fix.caller(bits::RESOLVE)).expect_err(op);
        assert_eq!(
            err.error_code(),
            brain_ops::error::ErrorCode::StatementNotFound,
            "{op}: an absent target is not_found before the tier gate speaks, got {err:?}"
        );
    }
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
    let fix = fixture();
    let subject = fix.seed_entity("ada");
    let target = fix.create_claim(2, subject, PREDICATE, StatementKind::Fact, "berlin", T1, 0);

    let retract = || {
        RequestBody::StatementRetract(StatementRetractRequest {
            statement_id: target,
            reason: 4,
            reason_message: "wrong extraction".into(),
            act_as: None,
        })
    };

    // The gate: the write bundle, and even `FULL`, is refused.
    let err = edit(&fix, retract(), fix.caller(bits::FULL)).expect_err("FULL carries no RESOLVE");
    unauthorized(&err);

    // With the bit, an `Asserted` identity against its own `Asserted`
    // claim is at the contest maximum, so the operation runs.
    let out = edit(&fix, retract(), fix.caller(bits::FULL | bits::RESOLVE))
        .expect("retract with RESOLVE at the contest maximum");
    match out {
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
}

#[test]
fn applying_a_void_to_a_contested_claim_restores_the_survivor() {
    use brain_core::{
        Currency, EvidenceEntry, EvidenceRef, Polarity, PredicateId, SourceGroup, Statement,
        SubjectRef, TrustTier, WriterChannel,
    };
    use brain_metadata::statement::resolve::currency_from_byte;
    use brain_ops::apply::statement::apply_void_statement;
    use brain_ops::write::{Phase, PhaseAck, Write, WriteId};

    let fix = fixture();
    let subject = fix.seed_entity("ada");
    let survivor = fix.create_claim(2, subject, PREDICATE, StatementKind::Fact, "berlin", T0, 0);
    let predicate = PredicateId(read_row(&fix.records, survivor).predicate_id);
    let target = StatementId::new();
    let mut denied = Statement::new_root(
        target,
        StatementKind::Fact,
        SubjectRef::Entity(EntityId::from_bytes(subject)),
        predicate,
        StatementObject::Value(StatementValue::Text("berlin".into())),
        Polarity::Denied,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
            fix.evidence,
            SourceGroup::from_group_id(1),
            0.9,
            T0,
            ExtractorId::default(),
        )]),
        ExtractorId::default(),
        T0,
        1,
    );
    denied.valid_from_unix_nanos = Some(T0);
    let txn = brain_metadata::StatementWriteTransaction::begin(&fix.records, None).unwrap();
    brain_metadata::statement_create(&txn, fix.scope(), SessionId::NONE, &denied, T0).unwrap();
    txn.commit().unwrap();
    for id in [survivor, target.to_bytes()] {
        assert_eq!(
            currency_from_byte(read_row(&fix.records, id).currency),
            Some(Currency::Contested)
        );
    }

    let phase = Phase::VoidStatement {
        id: target,
        at_unix_nanos: brain_ops::clock::now_unix_nanos(),
    };
    let write = Write::single(WriteId::new(), fix.identity.space(), phase)
        .with_namespace(fix.published.namespace());
    let txn = brain_metadata::StatementWriteTransaction::begin(&fix.records, None).unwrap();
    assert!(matches!(
        apply_void_statement(&txn, &write.phases[0], &write).unwrap(),
        PhaseAck::StatementVoided { id, reverted_valid_to_count: 0, .. } if id == target
    ));
    txn.commit().unwrap();

    let survivor = read_row(&fix.records, survivor);
    assert_eq!(
        currency_from_byte(survivor.currency),
        Some(Currency::Current)
    );
    assert!(survivor.is_current());
    assert_eq!(
        currency_from_byte(read_row(&fix.records, target.to_bytes()).currency),
        Some(Currency::Voided)
    );
}
