//! Tests for resolution.
//!
//! Each one is named after the property it protects, and asserts the mechanism
//! rather than the outcome: that the shape came from the cell index, that the
//! candidate set reached `evidence_complete` and nothing else, and that a
//! refusal is a refusal rather than a quietly different shape.

use brain_core::{
    Currency, EntityId, EvidenceEntry, EvidenceRef, ExtractorId, KindCardinality, MemoryId,
    Polarity, PredicateId, SessionId, Statement, StatementId, StatementKind, StatementObject,
    StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_index::RankedItemId;

use super::cell::{CellClaim, CellReading, DeclaredCell};
use super::logic::{narrow_evidence, resolve, Resolution, ScalarInput};
use super::shape::{
    DisplacingState, DropReason, EmptyReason, RefusalCause, Shape, ShapeOutcome, Want,
    PASSAGE_LIMIT, PASSAGE_LIMIT_MAX,
};

const NOW: u64 = 1_700_000_000_000_000_000;

// ---------------------------------------------------------------------------
// Fixtures.
// ---------------------------------------------------------------------------

fn subject() -> EntityId {
    EntityId::from_bytes([0x7A; 16])
}

fn predicate() -> PredicateId {
    PredicateId::from(42)
}

fn cell() -> DeclaredCell {
    DeclaredCell::new(subject(), predicate())
}

fn memory(n: u128) -> MemoryId {
    MemoryId::from_raw(n)
}

fn evidence(mem: MemoryId) -> EvidenceRef {
    let entry = EvidenceEntry::from_parts(
        mem,
        brain_core::SourceGroup::from_group_id(1),
        0.9,
        NOW,
        ExtractorId::from(0),
    );
    EvidenceRef::inline_from_slice(&[entry])
}

/// One claim with one evidencing memory. `object` is what the claim asserts, so
/// a test can show the value survived a thinned candidate set unchanged.
fn claim(object: &str, cites: MemoryId) -> CellClaim {
    let id = StatementId::new();
    let statement = Statement::new_root(
        id,
        StatementKind::Attribute,
        SubjectRef::Entity(subject()),
        predicate(),
        StatementObject::Value(StatementValue::Text(object.into())),
        Polarity::Affirmed,
        TrustTier::Asserted,
        WriterChannel::first_party(1),
        0.95,
        evidence(cites),
        ExtractorId::from(0),
        NOW,
        1,
    );
    CellClaim {
        statement,
        cites: vec![cites],
    }
}

/// A cell holding exactly the claims given, read by a cell lookup that visited
/// one index row per claim and nothing else.
fn reading(claims: Vec<CellClaim>, cardinality: KindCardinality) -> CellReading {
    let index_rows_visited = claims.len();
    CellReading {
        cell: cell(),
        claims,
        contesting: Vec::new(),
        cardinality: Some(cardinality),
        index_rows_visited,
        truncated: false,
    }
}

fn object_text(s: &Statement) -> String {
    match &s.object {
        StatementObject::Value(StatementValue::Text(t)) => t.clone(),
        other => panic!("fixture object is text, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// The candidate set is not an input to the value.
// ---------------------------------------------------------------------------

/// A current, high-confidence claim whose evidencing memory no lane returned.
/// `EMPTY` asserts "no current claim", which is the one thing a cell holding a
/// current claim can never answer, however short the candidate set is.
#[test]
fn a_declared_cell_with_no_candidates_reports_its_state_and_never_empty() {
    let r = reading(
        vec![claim("penicillin", memory(1))],
        KindCardinality::Single,
    );
    let answer = resolve(&Resolution::of_cell(Want::Singular, &r, NOW)).expect("not refused");

    match &answer.shape {
        Shape::Singular(s) => assert_eq!(object_text(s), "penicillin"),
        other => panic!("a cell with one current claim is SINGULAR, got {other:?}"),
    }
    assert!(
        !answer.shape.is_empty_shape(),
        "an empty candidate set must never produce EMPTY — EMPTY is read from the cell index"
    );
    assert!(
        !answer.evidence_complete,
        "the cell cites a memory the caller did not receive, so the evidence is short"
    );
    assert!(answer.evidence.is_empty());
    assert_eq!(
        answer.gaps.len(),
        1,
        "the one uncited row is named, so the caller can see what it did not get"
    );
    assert_eq!(answer.gaps[0].item, RankedItemId::Memory(memory(1)));
    assert_eq!(
        answer.reason.outcome,
        ShapeOutcome::Honoured,
        "the requested shape was delivered; only the evidence moved"
    );
}

/// A 30-day window, a confidence floor or any other filter removes the only
/// row that evidences a current claim. The claim is still current.
#[test]
fn a_filter_that_removes_the_only_evidencing_row_does_not_change_the_shape() {
    let r = reading(
        vec![claim("penicillin", memory(1))],
        KindCardinality::Single,
    );
    let drops = [(RankedItemId::Memory(memory(1)), DropReason::Filter)];
    let req = Resolution::of_cell(Want::Singular, &r, NOW).with_upstream_drops(&drops);
    let answer = resolve(&req).expect("not refused");

    match &answer.shape {
        Shape::Singular(s) => assert_eq!(object_text(s), "penicillin"),
        other => panic!("a filter must not move the shape, got {other:?}"),
    }
    assert!(!answer.evidence_complete);
    assert_eq!(
        answer.gaps[0].reason,
        Some(DropReason::Filter),
        "the stage that removed the citation is named, not merely the absence"
    );
}

/// An agent may exclude the row it was handed last turn so the next answer
/// brings something new. The subtraction bounds what is shown; the fact the
/// excluded row evidenced stays asserted.
#[test]
fn an_exclude_of_the_row_returned_last_turn_does_not_deny_the_fact() {
    let r = reading(
        vec![claim("penicillin", memory(1))],
        KindCardinality::Single,
    );
    let candidates = [RankedItemId::Memory(memory(1))];
    let exclude = [RankedItemId::Memory(memory(1))];
    let req = Resolution::of_cell(Want::Singular, &r, NOW)
        .with_candidates(&candidates)
        .with_exclude(&exclude);
    let answer = resolve(&req).expect("not refused");

    match &answer.shape {
        Shape::Singular(s) => assert_eq!(object_text(s), "penicillin"),
        other => panic!("an exclude must not deny the claim, got {other:?}"),
    }
    assert!(!answer.evidence_complete);
    assert_eq!(answer.gaps[0].reason, Some(DropReason::Exclude));
}

/// The budget is a ceiling on what is shown, never on what is true.
#[test]
fn the_budget_shortens_the_evidence_and_leaves_the_shape_alone() {
    let r = reading(
        vec![claim("penicillin", memory(1)), claim("latex", memory(2))],
        KindCardinality::Set,
    );
    let candidates = [
        RankedItemId::Memory(memory(1)),
        RankedItemId::Memory(memory(2)),
    ];
    let req = Resolution::of_cell(Want::Set, &r, NOW)
        .with_candidates(&candidates)
        .with_budget(1);
    let answer = resolve(&req).expect("not refused");

    match &answer.shape {
        Shape::Set { claims, .. } => assert_eq!(claims.len(), 2, "both values are current"),
        other => panic!("the budget must not shrink a SET, got {other:?}"),
    }
    assert_eq!(
        answer.evidence.len(),
        1,
        "the budget bounded what was shown"
    );
    assert!(!answer.evidence_complete);
    assert_eq!(answer.gaps[0].reason, Some(DropReason::Budget));
}

/// Complete evidence is the other half of the claim: when every cited row came
/// back, the answer says so.
#[test]
fn evidence_is_complete_when_every_cited_row_came_back() {
    let r = reading(
        vec![claim("penicillin", memory(1))],
        KindCardinality::Single,
    );
    let candidates = [
        RankedItemId::Memory(memory(1)),
        RankedItemId::Memory(memory(9)),
    ];
    let req = Resolution::of_cell(Want::Singular, &r, NOW).with_candidates(&candidates);
    let answer = resolve(&req).expect("not refused");

    assert!(answer.evidence_complete);
    assert!(answer.gaps.is_empty());
    assert_eq!(
        answer.evidence,
        vec![RankedItemId::Memory(memory(1))],
        "an unrelated candidate is not evidence for this cell"
    );
}

// ---------------------------------------------------------------------------
// EMPTY is read from the index, and says which state emptied the cell.
// ---------------------------------------------------------------------------

#[test]
fn empty_names_the_i7_state_that_emptied_the_cell() {
    for state in [
        Currency::Superseded,
        Currency::Stale,
        Currency::Unsupported,
        Currency::Retracted,
    ] {
        let mut c = claim("penicillin", memory(1));
        c.statement.currency = state;
        let r = reading(vec![c], KindCardinality::Single);
        let answer = resolve(&Resolution::of_cell(Want::Singular, &r, NOW)).expect("not refused");

        assert_eq!(
            answer.shape,
            Shape::Empty(EmptyReason::State(state)),
            "an emptied cell must carry the state that emptied it"
        );
        assert_eq!(
            answer.reason.outcome,
            ShapeOutcome::Displaced(DisplacingState::Empty(EmptyReason::State(state))),
            "the state that refused the requested shape is reported"
        );
    }
}

#[test]
fn a_nonexistent_cell_is_distinguishable_from_an_emptied_one() {
    let absent = CellReading::absent(cell());
    let answer = resolve(&Resolution::of_cell(Want::Singular, &absent, NOW)).expect("not refused");
    assert_eq!(answer.shape, Shape::Empty(EmptyReason::NoSuchCell));
    assert!(!absent.exists());

    let mut c = claim("penicillin", memory(1));
    c.statement.currency = Currency::Retracted;
    let emptied = reading(vec![c], KindCardinality::Single);
    let answer2 =
        resolve(&Resolution::of_cell(Want::Singular, &emptied, NOW)).expect("not refused");
    assert_eq!(
        answer2.shape,
        Shape::Empty(EmptyReason::State(Currency::Retracted))
    );
    assert!(emptied.exists(), "a cell with displaced rows still exists");
    assert_ne!(
        answer.shape, answer2.shape,
        "\"nothing was ever claimed\" and \"the claim was withdrawn\" are different answers"
    );
}

/// A lapsed lease is a stored `Current` row a read declines to report. Time
/// eligibility is not an I7 state, so no I7 state is named for it.
#[test]
fn a_lapsed_claim_empties_the_cell_without_naming_an_i7_state() {
    let mut c = claim("corner office", memory(1));
    c.statement.valid_to_unix_nanos = Some(NOW - 1);
    assert_eq!(c.statement.currency, Currency::Current);
    let r = reading(vec![c], KindCardinality::Single);
    let answer = resolve(&Resolution::of_cell(Want::Singular, &r, NOW)).expect("not refused");
    assert_eq!(answer.shape, Shape::Empty(EmptyReason::NotInForce));
}

/// A row whose stored state still reads `Current` while its own pointer says it
/// was displaced is reported as displaced — never as "Current but unreportable",
/// which names no state at all.
#[test]
fn a_superseded_pointer_is_folded_to_the_superseded_state() {
    let mut c = claim("penicillin", memory(1));
    c.statement.superseded_by = Some(StatementId::new());
    assert_eq!(c.statement.currency, Currency::Current);
    let r = reading(vec![c], KindCardinality::Single);
    let answer = resolve(&Resolution::of_cell(Want::Singular, &r, NOW)).expect("not refused");
    assert_eq!(
        answer.shape,
        Shape::Empty(EmptyReason::State(Currency::Superseded))
    );
}

// ---------------------------------------------------------------------------
// Contest.
// ---------------------------------------------------------------------------

#[test]
fn a_contested_cell_returns_the_contesting_claims_rather_than_a_value() {
    let mut r = reading(Vec::new(), KindCardinality::Single);
    let mut a = claim("penicillin", memory(1));
    let mut b = claim("none", memory(2));
    a.statement.currency = Currency::Contested;
    b.statement.currency = Currency::Contested;
    r.contesting = vec![a, b];

    let answer = resolve(&Resolution::of_cell(Want::Singular, &r, NOW)).expect("not refused");
    match &answer.shape {
        Shape::Contested(claims) => {
            assert_eq!(claims.len(), 2);
            let mut objects: Vec<String> = claims.iter().map(object_text).collect();
            objects.sort();
            assert_eq!(objects, vec!["none".to_string(), "penicillin".to_string()]);
        }
        other => panic!("a contested cell returns its claims, got {other:?}"),
    }
    assert_eq!(
        answer.reason.outcome,
        ShapeOutcome::Displaced(DisplacingState::Contested),
        "asked SINGULAR, state CONTESTED: the state displaces the request and names itself"
    );
}

/// Two current values on a single-valued predicate is the state the write-time
/// ladder prevents. If the index shows it, resolution reports the disagreement
/// instead of letting rank order pick a winner.
#[test]
fn two_current_claims_on_a_single_valued_cell_are_contested_not_picked() {
    let r = reading(
        vec![claim("penicillin", memory(1)), claim("latex", memory(2))],
        KindCardinality::Single,
    );
    let answer = resolve(&Resolution::of_cell(Want::Singular, &r, NOW)).expect("not refused");
    match &answer.shape {
        Shape::Contested(claims) => assert_eq!(claims.len(), 2),
        other => panic!("rank must not break a tie on a single-valued cell, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// The engine never derives a shape.
// ---------------------------------------------------------------------------

#[test]
fn an_omitted_want_yields_passages() {
    let r = reading(
        vec![claim("penicillin", memory(1))],
        KindCardinality::Single,
    );
    let candidates = [
        RankedItemId::Memory(memory(1)),
        RankedItemId::Memory(memory(2)),
    ];
    let mut req = Resolution::of_cell(Want::Singular, &r, NOW).with_candidates(&candidates);
    req.want = None;
    let answer = resolve(&req).expect("not refused");

    match &answer.shape {
        Shape::Passages(ids) => assert_eq!(ids.len(), 2),
        other => panic!("an omitted want resolves to PASSAGES, got {other:?}"),
    }
    assert_eq!(
        answer.reason.outcome,
        ShapeOutcome::NotDeclared,
        "the plan must say the shape was not declared, not that nothing matched"
    );
    assert!(
        answer.reason.declared_cell.is_some(),
        "the declared cell is still reported even though it did not pick the shape"
    );
}

/// An explicit cap REPLACES the default bound rather than being narrowed by it.
///
/// `select` has already applied `max_evidence` and ledgered the overflow as a
/// budget drop by the time the shape bound runs, so taking the smaller of the
/// two would let an unmeasured default overrule a number the caller chose —
/// and that cut would carry no ledger entry, so nothing on the answer could
/// say it happened. A caller asking for 25 of 25 gets 25.
#[test]
fn an_explicit_cap_above_the_default_passage_bound_is_honoured() {
    let candidates: Vec<RankedItemId> = (0..25u128)
        .map(|n| RankedItemId::Memory(memory(n + 1)))
        .collect();
    let absent = CellReading::absent(cell());
    let mut req = Resolution::of_cell(Want::Passages, &absent, NOW);
    req.candidates = &candidates;
    req.max_evidence = Some(25);
    let answer = resolve(&req).expect("not refused");
    match &answer.shape {
        Shape::Passages(ids) => assert_eq!(
            ids.len(),
            25,
            "the caller asked for 25 of 25 and the default bound cut it to {}",
            ids.len()
        ),
        other => panic!("PASSAGES carries the only K, got {other:?}"),
    }
}

/// The ceiling still binds: past the pool's own width a caller is asking for
/// candidates no lane produced.
#[test]
fn the_passage_ceiling_bounds_an_absurd_cap() {
    let candidates: Vec<RankedItemId> = (0..(PASSAGE_LIMIT_MAX as u128 + 50))
        .map(|n| RankedItemId::Memory(memory(n + 1)))
        .collect();
    let absent = CellReading::absent(cell());
    let mut req = Resolution::of_cell(Want::Passages, &absent, NOW);
    req.candidates = &candidates;
    req.max_evidence = Some(1_000);
    let answer = resolve(&req).expect("not refused");
    match &answer.shape {
        Shape::Passages(ids) => assert_eq!(ids.len(), PASSAGE_LIMIT_MAX),
        other => panic!("PASSAGES carries the only K, got {other:?}"),
    }
}

/// `PASSAGES` is the only shape with a bound, and the bound is `passage_limit`
/// rather than any candidate count.
///
/// The bound is also **not a drop**: a pool larger than `passage_limit` is the
/// ordinary case, so reporting the cut as a budget removal would make
/// `evidence_complete` false on almost every answer and leave the field saying
/// nothing. §5b lists what makes it false — a filter, an `exclude`, the budget,
/// the diversity penalty, a declining lane — and the shape's own limit is not
/// in that list.
#[test]
fn the_passage_limit_bounds_passages_and_is_not_an_evidence_gap() {
    let candidates: Vec<RankedItemId> = (0..(PASSAGE_LIMIT as u128 + 3))
        .map(|n| RankedItemId::Memory(memory(n + 1)))
        .collect();
    let absent = CellReading::absent(cell());
    let mut req = Resolution::of_cell(Want::Passages, &absent, NOW);
    req.candidates = &candidates;
    let answer = resolve(&req).expect("not refused");
    match &answer.shape {
        Shape::Passages(ids) => assert_eq!(ids.len(), PASSAGE_LIMIT),
        other => panic!("PASSAGES carries the only K, got {other:?}"),
    }
    assert!(
        answer.gaps.is_empty(),
        "the shape's own bound removed nothing the answer was going to show: {:?}",
        answer.gaps
    );
    assert!(
        answer.evidence_complete,
        "a pool larger than the limit is the common case and must not read as incomplete"
    );
}

/// The other half of the field's meaning: a real removal makes it false, and
/// names the stage that did it. Without this test, truncating the limit
/// quietly could pass by making the field true always.
#[test]
fn a_filter_that_removed_a_passage_makes_the_evidence_incomplete() {
    let candidates = [
        RankedItemId::Memory(memory(1)),
        RankedItemId::Memory(memory(2)),
    ];
    let dropped = [(RankedItemId::Memory(memory(3)), DropReason::Filter)];
    let absent = CellReading::absent(cell());
    let req = Resolution::of_cell(Want::Passages, &absent, NOW)
        .with_candidates(&candidates)
        .with_upstream_drops(&dropped);
    let answer = resolve(&req).expect("not refused");
    match &answer.shape {
        Shape::Passages(ids) => assert_eq!(ids.len(), 2, "the pool is well under the limit"),
        other => panic!("expected PASSAGES, got {other:?}"),
    }
    assert!(
        !answer.evidence_complete,
        "a filter removed a row the caller would otherwise have received"
    );
    assert_eq!(answer.gaps.len(), 1);
    assert_eq!(answer.gaps[0].reason, Some(DropReason::Filter));
}

/// And for a shape that cites a cell: `evidence_complete` is false when a
/// filter took away a row the reported claim cites, with the stage named.
#[test]
fn a_filter_that_removed_a_cited_row_makes_the_evidence_incomplete() {
    let r = reading(
        vec![claim("penicillin", memory(1))],
        KindCardinality::Single,
    );
    // The cited memory is not among the candidates, and the ledger says a
    // filter is why.
    let candidates = [RankedItemId::Memory(memory(9))];
    let dropped = [(RankedItemId::Memory(memory(1)), DropReason::Filter)];
    let req = Resolution::of_cell(Want::Singular, &r, NOW)
        .with_candidates(&candidates)
        .with_upstream_drops(&dropped);
    let answer = resolve(&req).expect("not refused");
    assert!(
        matches!(answer.shape, Shape::Singular(_)),
        "the shape never moves because of a dropped citation, got {:?}",
        answer.shape
    );
    assert!(!answer.evidence_complete);
    assert_eq!(answer.gaps.len(), 1);
    assert_eq!(answer.gaps[0].item, RankedItemId::Memory(memory(1)));
    assert_eq!(answer.gaps[0].reason, Some(DropReason::Filter));
}

/// Nothing in resolution can look at a cue: the request carries no text, no
/// vector and no embedding, so there is no path by which a predicate could be
/// guessed. Matching a cue against predicate embeddings was measured — the
/// memory's own predicate came top-1 3.1% of the time — and removed.
#[test]
fn no_code_path_infers_a_cell_from_a_cue() {
    let sources = [
        include_str!("logic.rs"),
        include_str!("cell.rs"),
        include_str!("shape.rs"),
    ];
    for src in sources {
        let code: String = src
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        for forbidden in [
            "cue_text",
            "embedding",
            "cosine",
            "similarity",
            "fused_score",
            "shape_margin",
        ] {
            assert!(
                !code.contains(forbidden),
                "resolution must not reach for `{forbidden}`: the caller declares the cell"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Honoured, refused, or displaced — never approximated.
// ---------------------------------------------------------------------------

#[test]
fn a_claim_shape_without_a_declared_cell_is_refused_not_approximated() {
    let candidates = [RankedItemId::Memory(memory(1))];
    let req = Resolution {
        want: Some(Want::Singular),
        cell: None,
        candidates: &candidates,
        exclude: &[],
        max_evidence: None,
        upstream_drops: &[],
        scalar: None,
        now_unix_nanos: NOW,
    };
    let refusal = resolve(&req).expect_err("there is no cell to resolve");
    assert_eq!(refusal.asked, Want::Singular);
    assert_eq!(refusal.offered, Want::Passages);
    assert_eq!(refusal.because, RefusalCause::NoCellDeclared);
}

#[test]
fn asking_set_on_a_cell_holding_one_value_yields_a_one_element_set() {
    let r = reading(
        vec![claim("penicillin", memory(1))],
        KindCardinality::Single,
    );
    let answer = resolve(&Resolution::of_cell(Want::Set, &r, NOW)).expect("not refused");
    match &answer.shape {
        Shape::Set { claims, .. } => assert_eq!(claims.len(), 1),
        other => panic!("a one-element SET is not an error, got {other:?}"),
    }
    assert_eq!(answer.reason.outcome, ShapeOutcome::Honoured);
}

#[test]
fn scalar_resolves_over_the_filter_set_and_is_refused_without_one() {
    let r = reading(
        vec![claim("penicillin", memory(1))],
        KindCardinality::Single,
    );

    let mut req = Resolution::of_cell(Want::Scalar, &r, NOW);
    let refusal = resolve(&req).expect_err("no filter set to count over");
    assert_eq!(refusal.because, RefusalCause::UnfilterableCue);
    assert_eq!(refusal.offered, Want::Set);

    req.scalar = Some(ScalarInput {
        count: 7,
        filter: "session in {s1}".into(),
    });
    let answer = resolve(&req).expect("a counted filter set is answerable");
    assert_eq!(
        answer.shape,
        Shape::Scalar {
            count: 7,
            filter: "session in {s1}".into()
        },
        "the count arrives with the filter it was taken over"
    );
    assert!(
        answer.evidence_complete,
        "the count runs over the whole filter set, so no citation can be missing"
    );
}

// ---------------------------------------------------------------------------
// The cell is read by lookup, against the real index.
// ---------------------------------------------------------------------------

mod index {
    use super::*;
    use brain_core::EntityType;
    use brain_core::TombstoneReason;
    use brain_metadata::entity::ops::{entity_put, MentionWrite};
    use brain_metadata::schema::predicate::predicate_intern_or_get;
    use brain_metadata::statement::{statement_create, statement_retract};
    use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use brain_metadata::{
        statement_list_accessed, DeclScope, ListIndex, MetadataDb, RowScope, StatementListFilter,
        StatementWriteTransaction,
    };
    use brain_storage::wal::Lsn;
    use std::sync::atomic::{AtomicU64, Ordering};
    use tempfile::TempDir;

    use crate::resolution::cell::read_cell;

    fn scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xC3; 16])
    }

    fn db(dir: &TempDir) -> MetadataDb {
        MetadataDb::open(dir.path().join("metadata.redb"))
            .expect("open")
            .with_entity_keys(std::sync::Arc::new(fixture_entity_keys()))
    }

    fn put_subject(db: &MetadataDb) -> EntityId {
        let id = EntityId::new();
        let wtxn = db.write_txn().expect("wtxn");
        brain_metadata::test_support::fixture_entity_types(&wtxn, scope().namespace_id);
        entity_put(
            &wtxn,
            &*db.entity_keys(scope()).expect("keys"),
            scope(),
            id,
            EntityType::PERSON_ID,
            &MentionWrite::named(
                FIXTURE_SUBJECT,
                SessionId::NONE,
                memory(1),
                NOW,
                "Priya Patel",
            ),
        )
        .expect("entity_put");
        wtxn.commit().expect("commit");
        id
    }

    /// WAL positions handed to fixture publications. Every store sees a
    /// strictly increasing subsequence, which is all a publication requires.
    static NEXT_LSN: AtomicU64 = AtomicU64::new(1);

    /// Apply one statement write and publish its row images at `at`, as an
    /// applied WAL member is. A read sees only published claims, so a claim
    /// written without this is not in any cell.
    fn publish(db: &MetadataDb, at: u64, apply: impl FnOnce(&StatementWriteTransaction)) {
        let wtxn = db.statement_write_txn().expect("wtxn");
        wtxn.with_statement_versions(apply);
        let lsn = Lsn(NEXT_LSN.fetch_add(1, Ordering::Relaxed));
        wtxn.stage_statement_publication(scope(), lsn, 0, at, Some(&fixture_entity_keys()))
            .expect("publish");
        wtxn.commit().expect("commit");
    }

    fn put_predicate(db: &MetadataDb, name: &str) -> PredicateId {
        let wtxn = db.write_txn().expect("wtxn");
        let id = predicate_intern_or_get(&wtxn, DeclScope::base("brain"), name, 0, 0)
            .expect("predicate");
        wtxn.commit().expect("commit");
        id
    }

    fn write_attribute(
        db: &MetadataDb,
        subject: EntityId,
        predicate: PredicateId,
        object: &str,
        at: u64,
    ) -> StatementId {
        write_windowed(db, subject, predicate, object, at, None)
    }

    /// A claim that is in force only until `valid_to`. Stored `Current`
    /// throughout: the lapse lives in the window and nowhere else.
    fn write_lease(
        db: &MetadataDb,
        subject: EntityId,
        predicate: PredicateId,
        object: &str,
        at: u64,
        valid_to: u64,
    ) -> StatementId {
        write_windowed(db, subject, predicate, object, at, Some(valid_to))
    }

    fn write_windowed(
        db: &MetadataDb,
        subject: EntityId,
        predicate: PredicateId,
        object: &str,
        at: u64,
        valid_to: Option<u64>,
    ) -> StatementId {
        let id = StatementId::new();
        let mut s = Statement::new_root(
            id,
            StatementKind::Attribute,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text(object.into())),
            Polarity::Affirmed,
            TrustTier::Asserted,
            WriterChannel::first_party(1),
            0.95,
            EvidenceRef::default(),
            ExtractorId::from(0),
            at,
            1,
        );
        // The ladder's world-time rung needs a `valid_from` to order two
        // claims from one writer channel. Two rows with none are a contest,
        // not a supersession — which the contest test below depends on.
        s.valid_from_unix_nanos = Some(at);
        s.valid_to_unix_nanos = valid_to;
        publish(db, at, |wtxn| {
            statement_create(wtxn, scope(), SessionId::NONE, &s, at).expect("create");
        });
        id
    }

    /// The read is addressed to one `(subject, predicate)` cell, so it walks
    /// that cell's membership and not the subject's other predicates. Asserted
    /// on the rows the range visited, with four other predicates of the same
    /// subject present to be walked if the read were anchored a column too
    /// high.
    #[test]
    fn a_declared_cell_read_visits_only_its_own_cell() {
        let dir = TempDir::new().expect("tempdir");
        let store = db(&dir);
        let subject = put_subject(&store);
        let predicate = put_predicate(&store, "allergic_to");
        write_attribute(&store, subject, predicate, "penicillin", NOW);
        for (n, other) in ["lives_in", "works_at", "drives", "speaks"]
            .iter()
            .enumerate()
        {
            let p = put_predicate(&store, other);
            write_attribute(&store, subject, p, "something", NOW + n as u64);
        }

        let rtxn = store.read_txn().expect("rtxn");
        let declared = DeclaredCell::new(subject, predicate);
        let r = read_cell(&rtxn, scope(), declared).expect("read_cell");

        assert_eq!(
            r.index_rows_visited, 1,
            "the cell holds one claim, so a cell-addressed read walks one index row"
        );

        // The same bound, proved against the index the metadata layer says it
        // used: a `(subject, predicate)` filter is served by the cell index,
        // and the subject's whole prefix — five rows — is what a read anchored
        // on the subject would have had to walk instead.
        let cell_filter = StatementListFilter {
            subject: Some(subject),
            predicate: Some(predicate),
            limit: 0,
            ..StatementListFilter::default()
        };
        let (_, cell_access) =
            statement_list_accessed(&rtxn, scope(), &cell_filter).expect("cell listing");
        assert_eq!(cell_access.index, ListIndex::Cell);
        assert_eq!(cell_access.index_rows_visited, 1);

        let subject_filter = StatementListFilter {
            subject: Some(subject),
            limit: 0,
            ..StatementListFilter::default()
        };
        let (_, subject_access) =
            statement_list_accessed(&rtxn, scope(), &subject_filter).expect("subject listing");
        assert_eq!(subject_access.index, ListIndex::Subject);
        assert_eq!(
            subject_access.index_rows_visited, 5,
            "the subject carries five claims, four of them in other cells"
        );
        assert!(
            cell_access.index_rows_visited < subject_access.index_rows_visited,
            "a cell read that visited the subject's row count is a subject walk"
        );

        assert!(r.exists());
        assert_eq!(r.current(NOW).count(), 1);
        assert_eq!(r.cardinality, Some(KindCardinality::Single));

        let answer = resolve(&Resolution::of_cell(Want::Singular, &r, NOW)).expect("not refused");
        match &answer.shape {
            Shape::Singular(s) => assert_eq!(object_text(s), "penicillin"),
            other => panic!("expected SINGULAR from the index, got {other:?}"),
        }
    }

    /// The index distinguishes the two emptinesses: a `(subject, predicate)` it
    /// holds no row for, and one whose rows the ladder displaced.
    #[test]
    fn the_index_distinguishes_an_unwritten_cell_from_a_superseded_one() {
        let dir = TempDir::new().expect("tempdir");
        let store = db(&dir);
        let subject = put_subject(&store);
        let written = put_predicate(&store, "lives_in");
        let never_written = put_predicate(&store, "works_at");

        write_attribute(&store, subject, written, "Berlin", NOW);
        write_attribute(&store, subject, written, "Lisbon", NOW + 1);

        let rtxn = store.read_txn().expect("rtxn");

        let live =
            read_cell(&rtxn, scope(), DeclaredCell::new(subject, written)).expect("read_cell");
        assert!(live.exists());
        assert_eq!(
            live.claims.len(),
            2,
            "the displaced row stays in the cell, which is what makes the cell's history readable"
        );
        assert_eq!(
            live.current(NOW + 1).count(),
            1,
            "the write-time ladder already decided which claim is current"
        );

        let absent = read_cell(&rtxn, scope(), DeclaredCell::new(subject, never_written))
            .expect("read_cell");
        assert!(!absent.exists());
        let answer =
            resolve(&Resolution::of_cell(Want::Singular, &absent, NOW + 1)).expect("not refused");
        assert_eq!(answer.shape, Shape::Empty(EmptyReason::NoSuchCell));
    }

    /// A lease whose window has closed is not reported current, and its STORED
    /// state is still `Current` — which is the whole reason currency cannot be
    /// read off the index's `is_current` bit. I7 says time eligibility is never
    /// stored, so the only place the lapse exists is the validity window, and
    /// `EMPTY` names time rather than inventing a state for it.
    #[test]
    fn a_lapsed_lease_is_not_current_while_its_stored_state_still_is() {
        let dir = TempDir::new().expect("tempdir");
        let store = db(&dir);
        let subject = put_subject(&store);
        let predicate = put_predicate(&store, "parking_space");
        let lease_ends = NOW + 1_000;
        write_lease(&store, subject, predicate, "B12", NOW, lease_ends);

        let rtxn = store.read_txn().expect("rtxn");
        let r =
            read_cell(&rtxn, scope(), DeclaredCell::new(subject, predicate)).expect("read_cell");

        assert!(r.exists(), "the claim is still in the cell");
        assert_eq!(r.claims.len(), 1);

        let stored = &r.claims[0].statement;
        assert_eq!(
            stored.currency,
            Currency::Current,
            "the stored state is Current — nothing displaced this claim"
        );
        assert!(!stored.tombstoned);
        assert!(stored.superseded_by.is_none());

        assert_eq!(
            r.current(lease_ends - 1).count(),
            1,
            "inside the window the claim is reportable"
        );
        assert_eq!(
            r.current(lease_ends).count(),
            0,
            "at valid_to the lease has lapsed and no claim is reportable"
        );

        let answer =
            resolve(&Resolution::of_cell(Want::Singular, &r, lease_ends + 1)).expect("not refused");
        assert_eq!(
            answer.shape,
            Shape::Empty(EmptyReason::NotInForce),
            "a lapsed lease is EMPTY naming time, not EMPTY naming an I7 state"
        );
    }

    /// A cell the index has never held and a cell whose every claim the ladder
    /// displaced are different answers. Both report nothing current; only the
    /// first reports that nothing was ever claimed here.
    #[test]
    fn a_nonexistent_cell_is_distinguishable_from_a_fully_displaced_one() {
        let dir = TempDir::new().expect("tempdir");
        let store = db(&dir);
        let subject = put_subject(&store);
        let retracted = put_predicate(&store, "allergic_to");
        let never_written = put_predicate(&store, "works_at");

        let id = write_attribute(&store, subject, retracted, "penicillin", NOW);
        {
            publish(&store, NOW + 1, |wtxn| {
                statement_retract(wtxn, id, TombstoneReason::Retract, NOW + 1).expect("retract");
            });
        }

        let rtxn = store.read_txn().expect("rtxn");

        let displaced =
            read_cell(&rtxn, scope(), DeclaredCell::new(subject, retracted)).expect("read_cell");
        assert!(
            displaced.exists(),
            "a retracted claim stays in the cell, which is what makes the cell's history readable"
        );
        assert_eq!(displaced.current(NOW + 2).count(), 0);
        assert_eq!(
            displaced.index_rows_visited, 1,
            "the displaced row is still the cell's membership"
        );

        let absent = read_cell(&rtxn, scope(), DeclaredCell::new(subject, never_written))
            .expect("read_cell");
        assert!(!absent.exists());
        assert_eq!(absent.index_rows_visited, 0);

        let displaced_answer = resolve(&Resolution::of_cell(Want::Singular, &displaced, NOW + 2))
            .expect("not refused");
        let absent_answer =
            resolve(&Resolution::of_cell(Want::Singular, &absent, NOW + 2)).expect("not refused");
        assert_eq!(
            displaced_answer.shape,
            Shape::Empty(EmptyReason::State(Currency::Retracted)),
            "the cell exists, and EMPTY names the I7 state that emptied it"
        );
        assert_eq!(
            absent_answer.shape,
            Shape::Empty(EmptyReason::NoSuchCell),
            "no row was ever written here, so there is no state to name"
        );
        assert_ne!(displaced_answer.shape, absent_answer.shape);
    }

    /// Two equal-tier claims on a single-valued cell that the world-time rung
    /// cannot order are a contest, and the contest index — not the candidate
    /// set — is what lets the read say so.
    #[test]
    fn a_ladder_contest_is_read_back_as_the_contested_shape() {
        let dir = TempDir::new().expect("tempdir");
        let store = db(&dir);
        let subject = put_subject(&store);
        let predicate = put_predicate(&store, "allergic_to");
        write_unordered_attribute(&store, subject, predicate, "penicillin");
        write_unordered_attribute(&store, subject, predicate, "none");

        let rtxn = store.read_txn().expect("rtxn");
        let r =
            read_cell(&rtxn, scope(), DeclaredCell::new(subject, predicate)).expect("read_cell");

        assert!(r.exists());
        assert_eq!(
            r.current(NOW).count(),
            0,
            "a contested cell has no current claim"
        );
        assert_eq!(
            r.contesting.len(),
            2,
            "the contest index names the claims the cell index can no longer enumerate"
        );

        let answer = resolve(&Resolution::of_cell(Want::Singular, &r, NOW)).expect("not refused");
        match &answer.shape {
            Shape::Contested(claims) => assert_eq!(claims.len(), 2),
            other => panic!("expected CONTESTED from the contest index, got {other:?}"),
        }

        // The cell index alone cannot tell these two apart: both cells exist by
        // its reckoning and neither holds a current claim. The contest index is
        // the only thing that separates a disagreement from an emptying, which
        // is why a contested cell is two reads.
        let emptied = put_predicate(&store, "parking_space");
        let lease_ends = NOW + 1_000;
        write_lease(&store, subject, emptied, "B12", NOW, lease_ends);
        let rtxn = store.read_txn().expect("rtxn");
        let e = read_cell(&rtxn, scope(), DeclaredCell::new(subject, emptied)).expect("read_cell");

        assert!(e.exists() && r.exists(), "both cells exist");
        assert_eq!(e.current(lease_ends).count(), 0);
        assert_eq!(r.current(NOW).count(), 0);
        assert!(
            e.contesting.is_empty(),
            "the emptied cell has no contest row, and that is the whole difference"
        );

        let emptied_answer =
            resolve(&Resolution::of_cell(Want::Singular, &e, lease_ends)).expect("not refused");
        assert_eq!(emptied_answer.shape, Shape::Empty(EmptyReason::NotInForce));
        assert_ne!(emptied_answer.shape, answer.shape);
    }

    /// A claim with no `valid_from`, so the world-time rung cannot order it.
    fn write_unordered_attribute(
        db: &MetadataDb,
        subject: EntityId,
        predicate: PredicateId,
        object: &str,
    ) {
        let s = Statement::new_root(
            StatementId::new(),
            StatementKind::Attribute,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text(object.into())),
            Polarity::Affirmed,
            TrustTier::Asserted,
            WriterChannel::first_party(1),
            0.95,
            EvidenceRef::default(),
            ExtractorId::from(0),
            NOW,
            1,
        );
        publish(db, NOW, |wtxn| {
            statement_create(wtxn, scope(), SessionId::NONE, &s, NOW).expect("create");
        });
    }
}

/// A claim the shape no longer holds contributes neither evidence nor a gap.
#[test]
fn narrowing_a_set_drops_the_evidence_and_gaps_of_removed_claims() {
    let kept = claim("penicillin", memory(1));
    let removed = claim("aspirin", memory(2));
    let kept_id = kept.statement.id;
    let r = reading(vec![kept, removed], KindCardinality::Set);
    let candidates = [RankedItemId::Memory(memory(1))];
    let mut answer = resolve(&Resolution::of_cell(Want::Set, &r, NOW).with_candidates(&candidates))
        .expect("not refused");
    assert!(!answer.evidence_complete);
    assert_eq!(answer.gaps.len(), 1);

    match &mut answer.shape {
        Shape::Set { claims, .. } => claims.retain(|s| s.id == kept_id),
        other => panic!("a set, got {other:?}"),
    }
    narrow_evidence(&mut answer, &r);
    assert!(answer.evidence_complete);
    assert!(answer.gaps.is_empty());
    assert_eq!(answer.evidence, vec![RankedItemId::Memory(memory(1))]);
}

// ---------------------------------------------------------------------------
// A denied value is never a value of the cell.
// ---------------------------------------------------------------------------

fn denied(object: &str, cites: MemoryId) -> CellClaim {
    let mut c = claim(object, cites);
    c.statement.polarity = Polarity::Denied;
    c
}

/// "Our standup is at 9:30, not 9:00": the denial stays current on record
/// beside the value that holds, and the cell answers the held value alone.
#[test]
fn a_denied_value_is_not_an_answer_of_its_cell() {
    let r = reading(
        vec![claim("T09:30", memory(1)), denied("T09:00", memory(1))],
        KindCardinality::Single,
    );
    let answer = resolve(&Resolution::of_cell(Want::Singular, &r, NOW)).expect("not refused");
    match &answer.shape {
        Shape::Singular(s) => assert_eq!(object_text(s), "T09:30"),
        other => panic!("the held value answers the cell, got {other:?}"),
    }
}

/// A cell holding only a denial has no value to answer.
#[test]
fn a_cell_holding_only_denials_answers_empty() {
    let r = reading(vec![denied("lisinopril", memory(2))], KindCardinality::Set);
    let answer = resolve(&Resolution::of_cell(Want::Set, &r, NOW)).expect("not refused");
    assert!(answer.shape.is_empty_shape(), "got {:?}", answer.shape);
}
